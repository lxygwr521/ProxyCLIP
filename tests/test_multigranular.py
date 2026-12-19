import unittest
from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch

from proxyclip_multigranular import PatchGrid
from proxyclip_multigranular import (Guidance, Transport, WindowEvidence, guide,
                                    region_residual, unbalanced_sinkhorn)
from proxyclip_refine import (BiAMR, Prompt, SAM2Refiner, bidirectional_fusion,
                              select_prompts)


class SemanticTests(unittest.TestCase):
    def test_gate_requires_three_weak_signals_and_skips_background(self):
        logits = torch.zeros(6, 10, 10)
        logits[3, 0, 0] = .40
        foreground = torch.arange(6) >= 2
        g = torch.tensor([.8, .9, .1, .1, .1, .3])
        peak = torch.tensor([.1, .1, .3, .1, .1, .1])
        local = peak[:, None, None].expand_as(logits)
        inputs = (logits, foreground, g, local, peak)
        base = guide(*inputs, Guidance(use_gate=False))[0]
        output = guide(*inputs, Guidance())[0]
        torch.testing.assert_close((base - logits)[foreground].mean(0), torch.zeros(10, 10))
        torch.testing.assert_close(output[:2], logits[:2])
        self.assertEqual((output < base).any(2).any(1).tolist(), [False] * 4 + [True, False])
        global_only = guide(logits, foreground, g, None, None, Guidance(use_local=False))[0]
        self.assertTrue((global_only[2] < output[2]).all())

    def test_unaligned_tail_and_overlapping_windows(self):
        grid = PatchGrid((16, 25), (16, 32), (16, 25))
        ev = WindowEvidence(torch.zeros(3, 16, 25), grid, 2, True, True)
        for x in (0, 9):
            ev.add((0, x, 16, x + 16), (0, 0, 0, 0), torch.tensor([x, -x]), torch.ones(3, 2, 2))
        self.assertTrue((ev.count > 0).all())
        torch.testing.assert_close(ev.local_sum[:, 0, 12], torch.tensor([9., -9.]))
        torch.testing.assert_close(ev.peak_window, torch.tensor([9, 0]))

    def test_uot_relaxes_expensive_rows_and_preserves_aliases(self):
        cost = torch.tensor([[0., .2], [.2, 0.], [1., 1.]])
        plan = unbalanced_sinkhorn(cost, torch.ones(3) / 3, torch.ones(2) / 2, Transport())
        self.assertTrue(torch.isfinite(plan).all())
        self.assertLess(plan[2].sum(), .01 * plan[0].sum())
        self.assertGreater(plan[0, 0], plan[0, 1])
        logits = torch.zeros(4, 8, 16)
        logits[1, :, :8] = .35
        logits[3, :, 8:] = .35
        features = torch.eye(2).reshape(2, 1, 2)
        ids = torch.tensor([0, 1, 1, 2])
        delta = region_residual(logits, features, ids, 3, ids > 0, torch.ones(4),
                                Transport(), Counter()) - logits
        torch.testing.assert_close(delta[0], torch.zeros_like(delta[0]))
        torch.testing.assert_close(delta[1], delta[2])
        self.assertGreater(float(delta[1, 0, 0]), 0)
        self.assertLess(float(delta[1, 0, -1]), 0)

    def test_inner_outer_purity_and_aliases(self):
        grid = PatchGrid((8, 32), (8, 32), (8, 32))
        region = np.array([[False, True, False, False]])
        prompt = Prompt(1, region, region, None, None)
        mask = np.repeat(np.repeat(region, 8, axis=0), 8, axis=1)
        decoded = [(prompt, np.stack([~mask, mask]), np.array([1., .9]))]
        pred = torch.ones(8, 32, dtype=torch.long)
        pred[0, 0] = 0
        logits = torch.zeros(3, 8, 32)
        args = (logits, decoded, grid, torch.tensor([0, 1, 1]), pred)
        result = bidirectional_fusion(*args, torch.ones_like(pred).float(), BiAMR(), Counter())
        self.assertTrue((result[1, :, 8:16] > 0).all())
        self.assertTrue((result[1, :, 16:24] < 0).all())
        self.assertEqual(float(result[1, 0, 0]), 0.)
        self.assertTrue((result[:, :, 24:] == 0).all())
        torch.testing.assert_close(result[1], result[2])
        torch.testing.assert_close(result[0], logits[0])
        rejected = bidirectional_fusion(*args, torch.zeros_like(pred).float(), BiAMR(), Counter())
        torch.testing.assert_close(rejected, logits)
        inner = bidirectional_fusion(*args, torch.ones_like(pred).float(), BiAMR(outer=False), Counter())
        self.assertTrue((inner >= 0).all())
        self.assertFalse(select_prompts(np.ones((1, 4)), np.zeros((1, 4)), grid, None, 8, True))

    def test_official_dispatch_and_configs(self):
        from mmengine.config import Config
        from eval_multigranular import configure
        from proxyclip_segmentor import ProxyCLIPSegmentation
        from multigranular_segmentor import MultigranularProxyCLIP
        from mmseg.registry import MODELS
        for dataset in ('voc20', 'voc21', 'ade20k'):
            for a, b, c in product([False, True], repeat=3):
                cfg = Config.fromfile(f'configs/cfg_{dataset}.py')
                original = cfg.to_dict()
                configure(cfg, {'model.use_mg_sg': a, 'model.use_uot_ra': b, 'model.use_bi_amr': c})
                if not (a or b or c):
                    self.assertEqual(cfg.to_dict(), original)
                    self.assertIs(MODELS.get(cfg.model.type), ProxyCLIPSegmentation)
                else:
                    self.assertIs(MODELS.get(cfg.model.type), MultigranularProxyCLIP)
                    self.assertEqual((cfg.model.use_mg_sg, cfg.model.use_uot_ra, cfg.model.use_bi_amr), (a,b,c))
        for method in ('forward_slide', 'forward_feature', 'postprocess_result'):
            self.assertIs(getattr(MultigranularProxyCLIP, method), getattr(ProxyCLIPSegmentation, method))

    def test_real_pam_parity_and_switches(self):
        from proxyclip_segmentor import ProxyCLIPSegmentation
        from multigranular_segmentor import MultigranularProxyCLIP, native_cls
        from open_clip.transformer import VisionTransformer
        from torch import nn
        # The official segmentor calls half() on images. Use a tiny FP32 ViT
        # and a deterministic DINO test double to run the real PAM even on CPU.
        class Visual(VisionTransformer):
            def forward(self, img, *args):
                return super().forward(img.float(), *args)

        class DINO(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = SimpleNamespace(patch_size=8)
                self.blocks = nn.ModuleList([nn.Module()])
                self.blocks[0].attn = nn.Module()
                self.blocks[0].attn.num_heads = 1
                self.blocks[0].attn.qkv = nn.Linear(4, 12)
                self.register_buffer('tokens', torch.randn(1, 197, 4))

            def get_intermediate_layers(self, image):
                self.blocks[0].attn.qkv(self.tokens)
                return [self.tokens]

        torch.manual_seed(37)
        visual = Visual(112, 16, 16, 2, 2, 2, output_dim=8).eval()
        image = torch.randn(1, 3, 112, 183)
        seg = MultigranularProxyCLIP.__new__(MultigranularProxyCLIP)
        nn.Module.__init__(seg)
        seg.clip = SimpleNamespace(visual=visual, encode_image=lambda img, external_feats, beta, gamma:
                                   visual(img, external_feats, beta, gamma))
        seg.vfm = DINO()
        seg.vfm_model = 'dino'
        seg.norm = seg.unnorm = lambda x: x
        seg.query_idx = torch.arange(3)
        seg.query_features = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
        seg.num_classes = seg.num_queries = 3
        seg.beta, seg.gamma, seg.slide_crop, seg.slide_stride = 1.2, 3, 112, 64
        seg.logit_scale, seg.prob_thd, seg.background_idx = 40, 0., None
        seg.sam2_max_regions, seg.sam2_batch_size = 8, 4
        seg.ablation_stats = Counter()
        grid = PatchGrid((112, 183), (112, 184), (145, 219))
        meta = dict(ori_shape=grid.original_hw, img_shape=grid.image_hw)
        reference = ProxyCLIPSegmentation.forward_slide(seg, image, [meta], 64, 112)[0]
        self.assertTrue(torch.isfinite(reference).all())
        seg.guidance, seg.transport, seg.sam2_refiner = Guidance(alpha=0, use_gate=False), Transport(strength=0), None
        ev = WindowEvidence(image[0], grid, 3, True, True)
        raw, counts = seg._collect_windows(image[0], dict(meta, ori_shape=grid.image_hw), ev)
        dense = seg._semantic_correction(image, raw, counts, ev)
        actual = torch.nn.functional.interpolate(dense[None], grid.original_hw, mode='bilinear', align_corners=False)[0]
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        self.assertTrue((ev.count > 0).all())
        self.assertEqual(len(visual._forward_hooks), 0)
        self.assertEqual(len(visual.transformer.resblocks[-2]._forward_hooks), 0)
        self.assertEqual(len(visual.transformer.resblocks[-1]._forward_hooks), 0)
        self.assertEqual(native_cls(visual, image[:, :, :, :112]).shape, (1, 8))

        class Predictor:
            device = torch.device('cpu')
            def set_image(self, image):
                self.shape = image.shape[:2]
            def predict(self, point_coords, point_labels, multimask_output):
                n = len(point_coords)
                return np.ones((n, 3, *self.shape)), np.ones((n, 3)), None
            def reset_predictor(self):
                pass

        for a, b, c in product([False, True], repeat=3):
            with self.subTest(a=a, b=b, c=c):
                seg.ablation_stats = Counter()
                seg.guidance = Guidance(threshold=-1.) if a else None
                seg.transport = Transport() if b else None
                seg.bi_amr = BiAMR() if c else None
                seg.sam2_refiner = SAM2Refiner(None, None) if c else None
                if c:
                    seg.sam2_refiner.predictor = Predictor()
                result = seg.predict(image, None)
                self.assertEqual(result.shape, (1, 112, 183))
                self.assertEqual(seg.ablation_stats['guided_images'], int(a))
                self.assertEqual(seg.ablation_stats['transport_regions'] > 0, b)
                self.assertEqual(seg.ablation_stats['prompts'] > 0, c)
