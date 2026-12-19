"""Training-free semantic guidance on top of the original window logits."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

PATCH = 8


@dataclass(frozen=True)
class PatchGrid:
    image_hw: tuple
    padded_hw: tuple
    original_hw: tuple

    @property
    def valid_hw(self):
        return tuple(math.ceil(n / PATCH) for n in self.image_hw)

    def _crop_and_resize(self, tensor, mode):
        h, w = self.image_hw
        options = {'align_corners': False} if mode == 'bilinear' else {}
        return F.interpolate(tensor[..., :h, :w], self.original_hw, mode=mode, **options)

    def region_mask(self, region):
        pixels = region.repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)
        return self._crop_and_resize(pixels[None, None].float(), 'nearest')[0, 0].bool()

    def point_xy(self, row, col):
        h, w = self.image_hw
        oh, ow = self.original_hw
        y = min((row + 0.5) * PATCH, h - 0.5) * oh / h
        x = min((col + 0.5) * PATCH, w - 0.5) * ow / w
        return x, y


@dataclass(frozen=True)
class Guidance:
    use_local: bool = True
    use_gate: bool = True
    global_weight: float = 0.5
    alpha: float = 0.20
    beta_global: float = 0.35
    beta_window: float = 0.35
    threshold: float = 0.20
    penalty: float = 0.20

    def __post_init__(self):
        if not 0 <= self.global_weight <= 1 or min(self.alpha, self.penalty) < 0:
            raise ValueError('Invalid MG-SG fusion parameters')
        if min(self.beta_global, self.beta_window) < 0 or self.beta_global + self.beta_window > 1:
            raise ValueError('Invalid MG-SG presence weights')


@dataclass(frozen=True)
class Transport:
    regions: int = 48
    cluster_steps: int = 5
    max_classes: int = 16
    steps: int = 8
    epsilon: float = 0.035
    rho_row: float = 0.06
    rho_col: float = 0.10
    strength: float = 0.015

    def __post_init__(self):
        if min(self.regions, self.cluster_steps, self.steps) < 1 or self.max_classes < 2:
            raise ValueError('Invalid UOT-RA region, step or class count')
        if min(self.epsilon, self.rho_row, self.rho_col) <= 0 or self.strength < 0:
            raise ValueError('Invalid UOT-RA regularization or strength')


def guide(logits, foreground, global_scores, local, peak_window, cfg):
    """Scores are cosine similarities before ProxyCLIP's temperature scaling."""
    g = global_scores.float()
    centered = (g - g[foreground].mean())[:, None, None]
    if cfg.use_local:
        centered = (cfg.global_weight * centered + (1 - cfg.global_weight) *
                    (local - local[foreground].mean(0, keepdim=True)))
    weak = g < cfg.threshold
    evidence = g
    if cfg.use_local:
        flat = logits.flatten(1)
        peaks = flat.topk(math.ceil(flat.shape[1] * 0.01), dim=1).values.mean(1)
        evidence = (cfg.beta_global * g + cfg.beta_window * peak_window +
                    (1 - cfg.beta_global - cfg.beta_window) * peaks)
        weak = weak & (peak_window < cfg.threshold) & (peaks < cfg.threshold)
    bias = cfg.alpha * centered
    if cfg.use_gate:
        deficit = (cfg.threshold - evidence).clamp_min(0) * weak
        bias = bias - cfg.penalty * deficit[:, None, None]
    return logits + bias * foreground[:, None, None], evidence, weak


class WindowEvidence:
    """Collect optional statistics without changing crop origins or window PAM."""
    def __init__(self, image, grid, classes, local, dino):
        self.grid = grid
        self.local_sum = image.new_zeros((classes, *grid.image_hw)) if local else None
        self.peak_window = None
        self.collect_dino = dino
        if dino:
            self.count = image.new_zeros(grid.valid_hw)
            self.dino_sum = None

    def add(self, box, pad, cls_scores, features):
        y, x, bottom, right = box
        if self.local_sum is not None:
            self.local_sum[:, y:bottom, x:right] += cls_scores[:, None, None]
            self.peak_window = (cls_scores if self.peak_window is None else
                                torch.maximum(self.peak_window, cls_scores))
        if not self.collect_dino:
            return
        if self.dino_sum is None:
            self.dino_sum = self.count.new_zeros((features.shape[0], *self.grid.valid_hw))
        # The final window may start between two stride-8 grid lines. Sample
        # DINO at image patch centers, accounting for symmetric crop padding.
        def axis(start, end, limit, offset, size):
            lo = max(0, (start + PATCH // 2 - 1) // PATCH)
            hi = (math.ceil(limit / PATCH) if end == limit else
                  (end + PATCH // 2 - 1) // PATCH)
            centers = (torch.arange(lo, hi, device=features.device).float() + 0.5) * PATCH
            coords = (centers.clamp_max(limit - 0.5) - start + offset) * (2 / (size * PATCH)) - 1
            return slice(lo, hi), coords

        rows, yy = axis(y, bottom, self.grid.image_hw[0], pad[2], features.shape[1])
        cols, xx = axis(x, right, self.grid.image_hw[1], pad[0], features.shape[2])
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        samples = F.grid_sample(features[None].float(), torch.stack((gx, gy), -1)[None],
                                align_corners=False, padding_mode='border')[0]
        self.dino_sum[:, rows, cols] += F.normalize(samples, dim=0)
        self.count[rows, cols] += 1


def cluster(features, cfg):
    """Deterministic spatially regularized spherical K-means on the patch grid."""
    _, h, w = features.shape
    axes = [torch.linspace(-1, 1, n, device=features.device) for n in (h, w)]
    coords = torch.stack(torch.meshgrid(*axes, indexing='ij'), 0)
    vectors = torch.cat((F.normalize(features.float(), dim=0), 0.25 * coords), 0)
    vectors = F.normalize(vectors.flatten(1).T, dim=1)
    k = min(cfg.regions, h * w)
    seeds = ((torch.arange(k, device=features.device) + 0.5) * (h * w / k)).long()
    centers = vectors[seeds]
    for _ in range(cfg.cluster_steps):
        labels = (vectors @ centers.T).argmax(1)
        membership = F.one_hot(labels, k).float().T
        means = F.normalize(membership @ vectors, dim=1)
        centers = torch.where(membership.any(1, keepdim=True), means, centers)
    return labels, membership


def unbalanced_sinkhorn(cost, area, prior, cfg):
    """KL-relaxed row/column marginals with reference measure area x prior."""
    log_a, log_b = area.clamp_min(1e-12).log(), prior.clamp_min(1e-12).log()
    kernel = log_a[:, None] + log_b[None, :] - cost / cfg.epsilon
    v = torch.zeros_like(log_b)
    for _ in range(cfg.steps):
        u = cfg.rho_row / (cfg.rho_row + cfg.epsilon) * (
            log_a - torch.logsumexp(kernel + v[None, :], 1))
        v = cfg.rho_col / (cfg.rho_col + cfg.epsilon) * (
            log_b - torch.logsumexp(kernel + u[:, None], 0))
    return (kernel + u[:, None] + v[None, :]).exp()


def region_residual(logits, features, query_idx, num_classes, active, evidence, cfg, stats):
    """Pool aliases as in the evaluator; return residuals only for active queries."""
    scores = logits.new_full((num_classes,), -torch.inf)
    scores.scatter_reduce_(0, query_idx, evidence.masked_fill(~active, -torch.inf), reduce='amax')
    ids = scores.topk(min(cfg.max_classes, num_classes)).indices
    ids = ids[torch.isfinite(scores[ids])]
    stats['active_classes'] += ids.numel()
    if ids.numel() < 2:
        return logits
    patches = F.avg_pool2d(logits, PATCH, stride=PATCH, ceil_mode=True).flatten(1)
    class_map = patches.new_full((num_classes, patches.shape[1]), -torch.inf)
    class_map.scatter_reduce_(0, query_idx[:, None].expand_as(patches), patches, reduce='amax')
    labels, membership = cluster(features, cfg)
    sizes = membership.sum(1)
    area = sizes / sizes.sum()
    means = (membership @ class_map.T) / sizes.clamp_min(1)[:, None]
    # Absolute similarity floor keeps unsupported regions expensive, even when
    # all foreground classes tie. Do not normalize away low transported mass.
    cost = means.amax(1, keepdim=True).clamp_min(0.20) - means[:, ids]
    prior = (scores[ids] / 0.07).softmax(0)
    plan = unbalanced_sinkhorn(cost, area, prior, cfg)
    mass = plan.sum(1, keepdim=True)
    residual = (plan - mass / ids.numel()) / torch.maximum(area[:, None], mass).clamp_min(1e-12)
    stats['transport_regions'] += int((sizes > 0).sum())
    delta = residual[labels].T.reshape(-1, *features.shape[1:])
    delta = delta.repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2)
    match = query_idx[:, None] == ids[None, :]
    q, c = match.nonzero(as_tuple=True)
    result = logits.clone()
    result[q] += cfg.strength * delta[c, :logits.shape[1], :logits.shape[2]]
    return result
