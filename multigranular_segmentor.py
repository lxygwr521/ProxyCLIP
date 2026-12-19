"""Opt-in extension. All baseline inference methods come from mc-lan/ProxyCLIP."""
from collections import Counter
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from mmseg.registry import MODELS

from proxyclip_segmentor import ProxyCLIPSegmentation
from proxyclip_multigranular import PATCH, Guidance, PatchGrid, Transport, WindowEvidence, guide, region_residual


@contextmanager
def capture_output(block):
    outputs = []
    handle = block.register_forward_hook(lambda module, args, result: outputs.append(result))
    try:
        yield outputs
    finally:
        handle.remove()


def native_cls(visual, image):
    # Upstream drops CLS after the last native block. Read it before slicing.
    with capture_output(visual.transformer.resblocks[-1]) as outputs:
        visual(image)
    return visual.ln_post(outputs[0][0]) @ visual.proj


def starts(length, crop, stride):
    last = max(0, length - crop)
    return [min(pos, last) for pos in range(0, last + stride, stride)]


@MODELS.register_module()
class MultigranularProxyCLIP(ProxyCLIPSegmentation):
    def __init__(self, use_mg_sg=False, use_uot_ra=False, use_bi_amr=False,
                 mg_cfg=None, uot_cfg=None, bi_cfg=None, sam2_checkpoint=None,
                 sam2_config='configs/sam2.1/sam2.1_hiera_t.yaml',
                 sam2_max_regions=8, sam2_batch_size=4, **kwargs):
        if use_bi_amr and (not sam2_checkpoint or min(sam2_max_regions, sam2_batch_size) < 1):
            raise ValueError('Bi-AMR requires sam2_checkpoint and positive prompt limits')
        if kwargs.get('vfm_model') != 'dino':
            raise ValueError('Multigranular experiments require DINO ViT-B/8')
        super().__init__(**kwargs)
        if not 0 < self.slide_stride <= self.slide_crop:
            raise ValueError('Expected 0 < slide_stride <= slide_crop')
        self.guidance = Guidance(**(mg_cfg or {})) if use_mg_sg else None
        self.transport = Transport(**(uot_cfg or {})) if use_uot_ra else None
        self.background_idx = 0 if self.prob_thd > 0 else None
        self.ablation_stats = Counter()
        self.sam2_refiner = self.bi_amr = None
        if use_bi_amr:
            from proxyclip_refine import BiAMR, SAM2Refiner
            self.sam2_max_regions = sam2_max_regions
            self.sam2_batch_size = sam2_batch_size
            self.bi_amr = BiAMR(**(bi_cfg or {}))
            self.sam2_refiner = SAM2Refiner(sam2_config, sam2_checkpoint)

    def _collect_windows(self, image, meta, evidence):
        h, w = image.shape[-2:]
        crop, stride = self.slide_crop, self.slide_stride
        ys, xs = starts(h, crop, stride), starts(w, crop, stride)
        boxes = iter((y, x, min(y+crop, h), min(x+crop, w)) for y in ys for x in xs)
        counts = image.new_zeros((h, w))
        visual = self.clip.visual
        blocks = visual.transformer.resblocks
        handles = []
        scores = None

        def collect_cls(module, args, tokens):
            nonlocal scores
            cls = visual.ln_post(blocks[-1](tokens)[0]) @ visual.proj
            scores = F.normalize(cls[0].float(), dim=0) @ self.query_features.float().T

        def collect_window(module, args, output):
            # Upstream CLIP.encode_image passes DINO patches as visual's second argument.
            box = next(boxes)
            y, x, bottom, right = box
            pad = self.compute_padsize(bottom-y, right-x, 56)
            evidence.add(box, pad, scores, args[1][0])
            counts[y:bottom, x:right] += 1

        try:
            if evidence.local_sum is not None:
                handles.append(blocks[-2].register_forward_hook(collect_cls))
            handles.append(visual.register_forward_hook(collect_window))
            logits = super().forward_slide(image[None], [meta], stride, crop)[0]
        finally:
            for handle in handles:
                handle.remove()
        if next(boxes, None) is not None or not torch.all(counts > 0):
            raise RuntimeError('Window evidence does not match official sliding windows')
        return logits, counts

    def _semantic_correction(self, img, logits, counts, evidence):
        active = torch.ones_like(self.query_idx, dtype=torch.bool)
        if self.background_idx is not None or self.prob_thd > 0:
            active = self.query_idx != 0
        if self.guidance is not None:
            visual = self.clip.visual
            full = F.interpolate(img.float(), visual.image_size, mode='bicubic',
                                 align_corners=False, antialias=True)
            cls = native_cls(visual, full.half())[0]
            g = F.normalize(cls.float(), dim=0) @ self.query_features.float().T
            local = evidence.local_sum / counts if self.guidance.use_local else None
            logits, scores, weak = guide(logits, active, g, local, evidence.peak_window, self.guidance)
            self.ablation_stats['guided_images'] += 1
            if self.guidance.use_gate:
                self.ablation_stats['penalized_queries'] += int((weak & active).sum())
                active = active & ~weak
        else:
            scores = logits.flatten(1).amax(1)
        if self.transport is not None:
            if not torch.all(evidence.count > 0):
                raise RuntimeError('DINO windows did not cover the image')
            logits = region_residual(logits, evidence.dino_sum / evidence.count, self.query_idx,
                                     self.num_classes, active, scores, self.transport, self.ablation_stats)
        return logits

    @torch.no_grad()
    def predict(self, inputs, data_samples):
        if not (self.guidance or self.transport or self.sam2_refiner):
            return super().predict(inputs, data_samples)
        for i, image in enumerate(inputs):
            meta = (data_samples[i].metainfo if data_samples is not None else
                    dict(ori_shape=image.shape[-2:], img_shape=image.shape[-2:]))
            h, w = meta['img_shape'][:2]
            image = image[:, :h, :w]
            original = tuple(meta['ori_shape'][:2])
            grid = PatchGrid((h, w), tuple((n+7)//8*8 for n in (h, w)), original)
            if self.guidance or self.transport:
                evidence = WindowEvidence(image, grid, self.num_queries,
                                          self.guidance and self.guidance.use_local,
                                          self.transport is not None)
                # Apply corrections before the official final bilinear resizing.
                dense, counts = self._collect_windows(image, dict(meta, ori_shape=(h, w)), evidence)
                dense = self._semantic_correction(image[None], dense, counts, evidence)
                logits = F.interpolate(dense[None], original, mode='bilinear', align_corners=False)[0]
            else:
                logits = super().forward_slide(image[None], [meta], self.slide_stride, self.slide_crop)[0]
                dense = F.interpolate(logits[None], (h, w), mode='bilinear', align_corners=False)[0]
            if self.sam2_refiner is not None:
                coarse = F.avg_pool2d(dense, PATCH, stride=PATCH, ceil_mode=True)
                logits = self.sam2_refiner.refine(logits, coarse, grid, lambda: self._sam2_image(image, meta), self)
            samples = None if data_samples is None else [data_samples[i]]
            result = super().postprocess_result(logits[None], samples)
            if data_samples is None:
                return result
        return data_samples

    def _sam2_image(self, image, meta):
        if meta.get('img_path'):
            from mmcv import imfrombytes
            from mmengine.fileio import get

            return imfrombytes(get(meta['img_path']), channel_order='rgb')
        if tuple(image.shape[-2:]) != tuple(meta['ori_shape'][:2]):
            raise ValueError('SAM2 needs img_path for resized inputs')
        return self.unnorm(image.float()).mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
