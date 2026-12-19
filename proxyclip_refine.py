"""Bidirectional, on-demand SAM2 refinement of official ProxyCLIP predictions."""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from proxyclip_multigranular import PATCH


CONFIDENCE = 0.10


@dataclass(frozen=True)
class BiAMR:
    negative_points: bool = True
    multimask: bool = True
    purity_gate: bool = True
    inner: bool = True
    outer: bool = True
    tau_purity: float = 0.60
    min_iou: float = 0.25
    inner_gain: float = 0.025
    outer_gain: float = 0.015
    ring_patches: int = 1

    def __post_init__(self):
        if self.ring_patches not in (1, 2) or not (self.inner or self.outer):
            raise ValueError('Bi-AMR needs at least one direction and a 1 or 2 patch ring')
        if not (0 <= self.tau_purity <= 1 and 0 <= self.min_iou <= 1):
            raise ValueError('Invalid Bi-AMR purity or overlap threshold')
        if min(self.inner_gain, self.outer_gain) < 0:
            raise ValueError('Bi-AMR gains must be nonnegative')


@dataclass
class Prompt:
    class_id: int
    region: np.ndarray
    boundary: np.ndarray
    xy: np.ndarray
    labels: np.ndarray


def summarize_queries(logits, query_idx, num_classes, scale, threshold, background_idx,
                      chunk_pixels=16384):
    """Compute per-pixel semantic class predictions and top1-top2 probability margins."""
    flat = logits.flatten(1)
    n = flat.shape[1]
    pred = torch.empty(n, dtype=torch.long, device=flat.device)
    margin = torch.empty(n, dtype=torch.float32, device=flat.device)
    for start in range(0, n, chunk_pixels):
        sl = slice(start, start + chunk_pixels)
        queries = flat[:, sl].float()
        classes = queries.new_full((num_classes, queries.shape[1]), -torch.inf)
        classes.scatter_reduce_(0, query_idx[:, None].expand_as(queries), queries,
                                reduce='amax', include_self=True)
        best_values, labels = classes.max(dim=0)
        classes.scatter_(0, labels[None], -torch.inf)
        next_values = classes.amax(dim=0)
        normalizer = (queries * scale).logsumexp(dim=0)
        best_scores = (best_values * scale - normalizer).exp()
        next_scores = (next_values * scale - normalizer).exp()
        pred[sl] = labels
        margin[sl] = best_scores - next_scores
        if background_idx is not None:
            below_threshold = best_scores < threshold
            pred[sl].masked_fill_(below_threshold, background_idx)
            margin[sl].masked_fill_(below_threshold, 0.0)
    return pred.reshape(logits.shape[-2:]), margin.reshape(logits.shape[-2:])


def select_prompts(pred, margin, grid, background_idx, max_regions, negative_points):
    """Select high-priority foreground connected components and sample positive/negative points."""
    candidates = []
    for class_id in np.unique(pred):
        if background_idx is not None and class_id == background_idx:
            continue
        components, count = ndimage.label(pred == class_id)
        for region_id in range(1, count + 1):
            region = components == region_id
            if region.sum() < 4:
                continue
            confident = region & (margin >= CONFIDENCE)
            if not confident.any():
                continue
            boundary = ndimage.binary_dilation(region) & ~ndimage.binary_erosion(region)
            uncertainty = float((1.0 - margin[boundary]).mean())
            priority = uncertainty * float(np.quantile(margin[region], 0.75))
            candidates.append((-priority, int(class_id), int(np.flatnonzero(region)[0]),
                               region, boundary, confident))

    prompts = []
    for _, class_id, _, region, boundary, confident in sorted(candidates, key=lambda c: c[:3])[:max_regions]:
        distance = ndimage.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
        first = np.unravel_index(np.where(confident, distance, -1).argmax(), region.shape)
        positives = [first]
        sites = np.argwhere(confident)
        distances = np.square(sites - first).sum(axis=1)
        if distances.max() >= 4:
            positives.append(tuple(sites[distances.argmax()]))

        negatives = []
        if negative_points:
            outer = ndimage.binary_dilation(region, iterations=2) & ~region
            inner = ndimage.binary_dilation(region) & ~region
            eligible = outer & (pred != class_id) & (margin >= CONFIDENCE)
            sites = sorted(map(tuple, np.argwhere(eligible)),
                           key=lambda p: (not inner[p], -margin[p], p))
            for point in sites:
                if all(sum((a - b) ** 2 for a, b in zip(point, prev)) >= 4 for prev in negatives):
                    negatives.append(point)
                    if len(negatives) == 2:
                        break
        xy = np.asarray([grid.point_xy(*point) for point in positives + negatives], dtype=np.float32)
        labels = np.array([1] * len(positives) + [0] * len(negatives), dtype=np.int32)
        prompts.append(Prompt(class_id, region, boundary, xy, labels))
    return prompts


def decode_prompts(predictor, image, prompts, batch_size, multimask=True):
    """Restore the batch dimension that SAM2 squeezes for single prompts."""
    results = []
    predictor.set_image(image)
    try:
        for count in sorted({len(prompt.labels) for prompt in prompts}):
            group = [prompt for prompt in prompts if len(prompt.labels) == count]
            for start in range(0, len(group), batch_size):
                batch = group[start:start + batch_size]
                masks, quality, _ = predictor.predict(
                    point_coords=np.stack([prompt.xy for prompt in batch]),
                    point_labels=np.stack([prompt.labels for prompt in batch]),
                    multimask_output=multimask,
                )
                masks = masks.reshape(len(batch), -1, *image.shape[:2])
                quality = quality.reshape(len(batch), masks.shape[1])
                results.extend(zip(batch, masks, quality))
    finally:
        predictor.reset_predictor()
    return results


def _select_best_mask(masks_3, qualities_3, coarse_region):
    """Pick the granularity level maximizing IoU(mask, coarse_region) * quality."""
    best_score = -1.0
    best = None
    for idx in range(masks_3.shape[0]):
        q = float(qualities_3[idx])
        if not math.isfinite(q) or q < 0.50:
            continue
        m = torch.as_tensor(masks_3[idx] > 0, device=coarse_region.device)
        if not m.any():
            continue
        union = (m | coarse_region).sum().float().clamp_min(1.0)
        iou = float((m & coarse_region).sum().float() / union)
        score = iou * min(q, 1.0)
        if score > best_score:
            best_score = score
            best = (m, q, iou)
    return best


def bidirectional_fusion(logits, decoded, grid, query_idx, pred, margin, cfg, stats):
    """Use the same unmodified prediction for all proposals and both directions."""
    result = logits.clone()
    radii = [max(1, round(cfg.ring_patches * PATCH * n / m))
             for n, m in zip(grid.original_hw, grid.image_hw)]
    for label in sorted({prompt.class_id for prompt, _, _ in decoded}):
        inside = torch.zeros_like(margin)
        outside = torch.zeros_like(margin)
        target = pred == label
        for prompt, masks, qualities in decoded:
            if prompt.class_id != label:
                continue
            region = grid.region_mask(torch.as_tensor(prompt.region, device=logits.device))
            choice = _select_best_mask(masks, qualities, region)
            if choice is None or choice[2] < cfg.min_iou:
                continue
            mask, quality, _ = choice
            purity = float((mask & target & (margin >= CONFIDENCE)).sum() / mask.sum())
            if cfg.purity_gate and purity < cfg.tau_purity:
                continue
            strength = min(quality, 1.0) * (purity if cfg.purity_gate else 1.0)
            stats['accepted_masks'] += 1
            inside = torch.maximum(inside, mask.float() * strength)
            if cfg.outer:
                # Separable rectangular dilation in original image coordinates.
                ry, rx = radii
                m = F.max_pool2d(mask[None].float(), (1, 2 * rx + 1), 1, (0, rx))
                dilated = F.max_pool2d(m, (2 * ry + 1, 1), 1, (ry, 0))[0].bool()
                ring = dilated & ~mask & target
                outside = torch.maximum(outside, ring.float() * strength)
        # Never suppress pixels covered by a second accepted same-class mask.
        outside.masked_fill_(inside > 0, 0)
        if not cfg.inner:
            inside.zero_()
        stats['inner_pixels'] += int((inside > 0).sum())
        stats['outer_pixels'] += int((outside > 0).sum())
        result[query_idx == label] += (cfg.inner_gain * inside - cfg.outer_gain * outside).to(logits.dtype)
    return result


class SAM2Refiner:
    def __init__(self, config, checkpoint):
        self.config = config
        self.checkpoint = checkpoint
        self.predictor = None

    def _predictor_for(self, device):
        if self.predictor is None:
            try:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
            except ImportError as exc:
                raise ImportError('SAM2 refinement requires the official SAM2 package') from exc
            model = build_sam2(self.config, self.checkpoint, device=device, mode='eval')
            self.predictor = SAM2ImagePredictor(model)
        elif self.predictor.device != device:
            self.predictor.model.to(device)
        return self.predictor

    @torch.no_grad()
    def refine(self, logits, coarse, grid, image_loader, segmentor):
        if segmentor.num_classes < 2:
            return logits
        # ProxyCLIP always uses class 0 as background whenever prob_thd > 0.
        bg_idx = segmentor.background_idx
        if bg_idx is None and segmentor.prob_thd > 0:
            bg_idx = 0

        pred, margin = summarize_queries(
            coarse, segmentor.query_idx, segmentor.num_classes,
            segmentor.logit_scale, segmentor.prob_thd, bg_idx,
        )
        bi = segmentor.bi_amr
        prompts = select_prompts(
            pred.cpu().numpy(), margin.cpu().numpy(), grid, bg_idx,
            segmentor.sam2_max_regions, bi.negative_points,
        )
        segmentor.ablation_stats['prompts'] += len(prompts)
        if not prompts:
            return logits
        image = image_loader()
        if image.shape[:2] != grid.original_hw:
            raise ValueError('SAM2 image size does not match the segmentation output')
        decoded = decode_prompts(self._predictor_for(logits.device), image, prompts,
                                 segmentor.sam2_batch_size, multimask=bi.multimask)
        args = (segmentor.query_idx, segmentor.num_classes, segmentor.logit_scale,
                segmentor.prob_thd, bg_idx)
        pred, margin = summarize_queries(logits, *args)
        result = bidirectional_fusion(logits, decoded, grid, segmentor.query_idx,
                                      pred, margin, bi, segmentor.ablation_stats)
        after, _ = summarize_queries(result, *args)
        segmentor.ablation_stats['changed_pixels'] += int((after != pred).sum())
        return result
