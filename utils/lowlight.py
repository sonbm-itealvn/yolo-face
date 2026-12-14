"""Low-light synthetic degradation and 50/30/20 domain-weighted sampling utilities."""

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from torch.utils.data import Sampler as _BaseSampler
except ImportError:
    _BaseSampler = object

DOMAIN_TO_POOL = {
    'welllit_wider': 'wider',
    'welllit_coco': 'coco',
    'synth_lowlight': 'wider',
    'real_dark': 'dark',
}


def classify_face_domain(path: str) -> str:
    """Classify an image path into 'wider', 'coco', 'dark', or 'other'."""
    norm = path.replace('\\', '/').lower()
    if 'dark_face' in norm or 'darkface' in norm:
        return 'dark'
    if 'coco' in norm:
        return 'coco'
    if 'wider' in norm:
        return 'wider'
    return 'other'


def build_domain_pools(img_files: Sequence[str]) -> Dict[str, List[int]]:
    """Group dataset indices by source domain name."""
    pools: Dict[str, List[int]] = {'wider': [], 'coco': [], 'dark': [], 'other': []}
    for idx, p in enumerate(img_files):
        pools[classify_face_domain(p)].append(idx)
    return pools


def resolve_mode_weights(pools: Dict[str, List[int]], hyp: Optional[Dict]) -> Dict[str, float]:
    """Resolve active sampling weights for the 50/30/20 (30/20/30/20) schedule."""
    hyp = hyp or {}
    requested = {
        'welllit_wider': float(hyp.get('welllit_wider_share', 0.30)),
        'welllit_coco': float(hyp.get('welllit_coco_share', 0.20)),
        'synth_lowlight': float(hyp.get('synth_wider_share', 0.30)),
        'real_dark': float(hyp.get('real_dark_share', 0.20)),
    }

    active: Dict[str, float] = {}
    for mode, weight in requested.items():
        if weight <= 0.0:
            continue
        pool_key = DOMAIN_TO_POOL[mode]
        if pools.get(pool_key):
            active[mode] = weight

    if not active:
        raise ValueError(
            f'No active domain pools found for lowlight_mix sampling. Pool sizes: '
            f'{{k: len(v) for k, v in pools.items()}}'
        )

    total = sum(active.values())
    return {mode: w / total for mode, w in active.items()}


def _stratified_counts(weights: Dict[str, float], total_samples: int) -> Dict[str, int]:
    """Convert normalized weights to exact integer counts summing to total_samples."""
    modes = list(weights.keys())
    raw = {m: weights[m] * total_samples for m in modes}
    counts = {m: int(math.floor(raw[m])) for m in modes}
    remainder = total_samples - sum(counts.values())
    for m in sorted(modes, key=lambda k: raw[k] - counts[k], reverse=True)[:remainder]:
        counts[m] += 1
    return counts


def generate_mixed_schedule(
    pools: Dict[str, List[int]],
    hyp: Optional[Dict],
    num_samples: int,
    seed: int = 0,
) -> List[Tuple[int, str]]:
    """Build a shuffled list of (dataset_index, mode) pairs matching target ratios."""
    rng = random.Random(seed)
    weights = resolve_mode_weights(pools, hyp)
    counts = _stratified_counts(weights, num_samples)

    pool_cursors: Dict[str, Tuple[List[int], int]] = {}
    for pool_key, idxs in pools.items():
        if idxs:
            shuffled = list(idxs)
            rng.shuffle(shuffled)
            pool_cursors[pool_key] = (shuffled, 0)

    def _next_from_pool(pool_key: str) -> int:
        buf, pos = pool_cursors[pool_key]
        if pos >= len(buf):
            buf = list(buf)
            rng.shuffle(buf)
            pos = 0
        val = buf[pos]
        pool_cursors[pool_key] = (buf, pos + 1)
        return val

    schedule: List[Tuple[int, str]] = []
    for mode, count in counts.items():
        pool_key = DOMAIN_TO_POOL[mode]
        for _ in range(count):
            schedule.append((_next_from_pool(pool_key), mode))

    rng.shuffle(schedule)
    return schedule


def augment_lowlight(img, hyp: Optional[Dict] = None):
    """Apply physics-inspired 10 lux degradation in-place to a BGR uint8 image.

    Simulates low exposure, nonlinear gamma compression, Poisson shot noise,
    Gaussian read noise, mild AWB channel drift, and optional 3x3 motion blur.
    """
    import cv2
    import numpy as np

    hyp = hyp or {}
    exp_min = float(hyp.get('lowlight_exposure_min', 0.08))
    exp_max = float(hyp.get('lowlight_exposure_max', 0.25))
    gam_min = float(hyp.get('lowlight_gamma_min', 1.8))
    gam_max = float(hyp.get('lowlight_gamma_max', 3.0))
    shot_max = float(hyp.get('lowlight_shot_noise_max', 0.025))
    read_max = float(hyp.get('lowlight_read_noise_max', 0.04))
    awb_shift = float(hyp.get('lowlight_awb_shift', 0.15))
    blur_prob = float(hyp.get('lowlight_blur_prob', 0.25))

    img_f = img.astype(np.float32) / 255.0

    # 1. Mild white-balance drift across BGR channels
    if awb_shift > 0:
        gains = np.random.uniform(1.0 - awb_shift, 1.0 + awb_shift, size=(1, 1, 3)).astype(np.float32)
        img_f = np.clip(img_f * gains, 0.0, 1.0)

    # 2. Linear exposure reduction + nonlinear gamma compression
    exposure = random.uniform(exp_min, exp_max)
    gamma = random.uniform(gam_min, gam_max)
    img_f = np.power(np.clip(img_f * exposure, 0.0, 1.0), gamma)

    # 3. Poisson shot noise (photon noise)
    if shot_max > 0:
        alpha = random.uniform(min(0.003, shot_max), shot_max)
        lam = np.clip(img_f, 0.0, 1.0) / alpha
        img_f = np.random.poisson(lam).astype(np.float32) * alpha

    # 4. Gaussian read noise (sensor electronics noise)
    if read_max > 0:
        sigma = random.uniform(min(0.005, read_max), read_max)
        img_f = img_f + np.random.normal(0.0, sigma, size=img_f.shape).astype(np.float32)

    out = np.clip(img_f * 255.0, 0.0, 255.0).astype(np.uint8)

    # 5. Optional mild motion blur for slow-shutter 10 lux capture
    if blur_prob > 0 and random.random() < blur_prob:
        kernel = np.zeros((3, 3), dtype=np.float32)
        if random.random() < 0.5:
            kernel[1, :] = 1.0 / 3.0  # horizontal blur
        else:
            kernel[:, 1] = 1.0 / 3.0  # vertical blur
        out = cv2.filter2D(out, -1, kernel)

    img[:] = out
    return img


class DomainMixSampler(_BaseSampler):
    """PyTorch-compatible sampler yielding (index, mode) pairs with exact domain ratios."""

    def __init__(
        self,
        pools: Dict[str, List[int]],
        hyp: Optional[Dict],
        num_samples: int,
        rank: int = -1,
        world_size: int = 1,
        seed: int = 42,
    ):
        if _BaseSampler is not object:
            try:
                super().__init__()
            except TypeError:
                super().__init__(None)
        self.pools = pools
        self.hyp = hyp or {}
        self.num_samples = int(num_samples)
        self.rank = rank
        self.world_size = max(1, int(world_size))
        self.seed = seed
        self.epoch = 0

        if self.rank != -1:
            self.num_samples_per_rank = int(math.ceil(self.num_samples / self.world_size))
            self.total_size = self.num_samples_per_rank * self.world_size
        else:
            self.num_samples_per_rank = self.num_samples
            self.total_size = self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def build_schedule(self) -> List[Tuple[int, str]]:
        schedule = generate_mixed_schedule(
            self.pools,
            self.hyp,
            self.total_size,
            seed=self.seed + self.epoch,
        )
        if self.rank != -1:
            return schedule[self.rank:self.total_size:self.world_size]
        return schedule

    def __iter__(self):
        return iter(self.build_schedule())

    def __len__(self) -> int:
        return self.num_samples_per_rank
