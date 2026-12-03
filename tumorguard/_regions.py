"""Small shared helpers for region/distance work (used by the uncertainty and evaluation modules)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata


def crop_box(bool_vol: np.ndarray, spacing: np.ndarray, mm: float) -> tuple:
    """Slices around the True voxels of `bool_vol`, padded by ceil(mm/spacing)+1 voxels per axis. None if empty."""
    shape = bool_vol.shape
    idx = [np.flatnonzero(np.count_nonzero(bool_vol, axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
    if any(i.size == 0 for i in idx):
        return None
    pad = [int(np.ceil(mm / spacing[a])) + 1 for a in range(3)]
    return tuple(slice(max(0, int(idx[a][0]) - pad[a]), min(shape[a], int(idx[a][-1]) + 1 + pad[a])) for a in range(3))


def dist_to_mask(mask_c: np.ndarray, spacing) -> np.ndarray:
    """Euclidean distance (mm, per-axis voxel sizes) from every voxel to the nearest True voxel of `mask_c`."""
    return ndi.distance_transform_edt(~mask_c, sampling=spacing)


def dist_to_background(mask_c: np.ndarray, spacing) -> np.ndarray:
    """For True voxels: distance (mm) to the nearest False voxel. The crop's border counts as foreground-bounded
    only if the caller padded the crop (crop_box always pads), so the crop border is background-free."""
    return ndi.distance_transform_edt(mask_c, sampling=spacing)


def auc(pos: np.ndarray, neg: np.ndarray, cap: int, rng) -> float | None:
    """P(pos > neg) + 0.5 P(pos == neg) with average ranks; each group randomly capped at `cap` samples."""
    if pos.size == 0 or neg.size == 0:
        return None
    p = pos if pos.size <= cap else rng.choice(pos, cap, replace=False)
    n = neg if neg.size <= cap else rng.choice(neg, cap, replace=False)
    r = rankdata(np.concatenate([p, n]), method="average")
    return float((r[: p.size].sum() - p.size * (p.size + 1) / 2) / (p.size * n.size))


def region_stats(v: np.ndarray) -> dict:
    n = int(v.size)
    if n == 0:
        return {"n": 0}
    f = v.astype(np.float64, copy=False)
    return {"n": n, "mean": float(f.mean()), "median": float(np.median(f)), "p95": float(np.percentile(f, 95)),
            "max": float(f.max())}
