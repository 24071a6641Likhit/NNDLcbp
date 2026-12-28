"""Anomaly map computation, mask-normalized smoothing, aggregation, and geometry inversion."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F

from .config import ScoringConfig


def compute_level_maps(
    en: list[torch.Tensor],
    de: list[torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    """Return spatial 1 - cosine maps (shallow, deep) as float32 [B, H, W] arrays."""
    if len(en) != 2 or len(de) != 2:
        raise ValueError(f"Expected 2 feature levels (shallow, deep), got {len(en)} / {len(de)}")
    with torch.no_grad():
        m_shallow = (1.0 - F.cosine_similarity(en[0], de[0], dim=1)).clamp(0.0, 2.0)
        m_deep = (1.0 - F.cosine_similarity(en[1], de[1], dim=1)).clamp(0.0, 2.0)
    return m_shallow.cpu().numpy().astype(np.float32), m_deep.cpu().numpy().astype(np.float32)


def mask_normalized_smooth(amap: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian smoothing strictly within valid content without padding leakage.

    Zeros masked/padded pixels before and after smoothing:
        smoothed = G(amap * valid) / max(G(valid), eps)  where valid > 0 else 0
    """
    if sigma <= 0.0:
        return np.where(mask > 0.0, amap, 0.0).astype(np.float32)
    valid = (mask > 0.0).astype(np.float32)
    if not valid.any():
        raise ValueError("Empty valid mask in smoothing")
    num = gaussian_filter(np.where(valid > 0.0, amap, 0.0).astype(np.float32), sigma=sigma, mode="nearest")
    den = gaussian_filter(valid, sigma=sigma, mode="nearest")
    out = np.zeros_like(amap, dtype=np.float32)
    nz = valid > 0.0
    out[nz] = num[nz] / np.maximum(den[nz], 1e-8)
    return out


def aggregate_valid_scores(amap: np.ndarray, cov: np.ndarray, agg: str, min_valid_cov: float = 0.0) -> float:
    """Aggregate valid patch scores deterministically.

    Rounding/ties:
    - Values are sorted descending (`np.sort(...)[::-1]`); ties receive identical values.
    - `max`: largest valid patch score.
    - `top3`: mean of top `min(3, n_valid)` valid patches.
    - `top5`: mean of top `min(5, n_valid)` valid patches.
    - `top2pct`: mean of top `max(1, ceil(0.02 * n_valid))` valid patches.
    """
    valid = cov > min_valid_cov
    vals = amap[valid]
    if vals.size == 0:
        raise ValueError("No valid patches remain for score aggregation")
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite anomaly map values encountered")
    if agg == "max":
        return float(vals.max())
    ordered = np.sort(vals)[::-1]
    if agg == "top3":
        k = min(3, ordered.size)
    elif agg == "top5":
        k = min(5, ordered.size)
    elif agg == "top2pct":
        k = max(1, int(math.ceil(0.02 * ordered.size)))
    else:
        raise ValueError(f"Unknown aggregation mode: {agg}")
    return float(ordered[:k].mean())


def score_maps(
    shallow_maps: np.ndarray,
    deep_maps: np.ndarray,
    cov_masks: np.ndarray,
    cfg: ScoringConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse level maps, optionally smooth with mask normalization, and aggregate scores.

    Returns (fused_maps [N, 18, 18] float32, raw_scores [N] float64).
    """
    ws, wd = cfg.level_weights
    if not math.isclose(ws + wd, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Level weights must sum to 1.0, got {(ws, wd)}")
    N = shallow_maps.shape[0]
    fused = (ws * shallow_maps + wd * deep_maps).astype(np.float32)
    out_maps = np.zeros_like(fused, dtype=np.float32)
    scores = np.zeros((N,), dtype=np.float64)
    for i in range(N):
        valid = (cov_masks[i] > cfg.min_valid_cov).astype(np.float32)
        m_i = mask_normalized_smooth(fused[i], valid, cfg.smooth_sigma)
        out_maps[i] = m_i
        scores[i] = aggregate_valid_scores(m_i, cov_masks[i], cfg.agg, cfg.min_valid_cov)
    return out_maps, scores


def fit_score_normalizer(
    scores: np.ndarray,
    categories: list[str],
    mode: str = "none",
) -> dict[str, dict[str, float]]:
    """Fit per-category score normalization strictly on clean fit records."""
    if mode == "none":
        return {}
    stats: dict[str, dict[str, float]] = {}
    cats = sorted(set(categories))
    cat_arr = np.array(categories)
    for c in cats:
        vals = scores[cat_arr == c]
        if vals.size == 0:
            raise ValueError(f"No fit scores for category {c}")
        if mode == "fit_zscore":
            loc = float(vals.mean())
            scale = float(max(vals.std(ddof=0), 1e-6))
        elif mode == "fit_iqr":
            q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
            loc = float(q50)
            scale = float(max(q75 - q25, vals.std(ddof=0), 1e-6))
        else:
            raise ValueError(f"Unknown normalization mode: {mode}")
        stats[c] = {"loc": loc, "scale": scale, "n": int(vals.size)}
    return stats


def apply_score_normalizer(
    scores: np.ndarray,
    categories: list[str],
    stats: dict[str, dict[str, float]],
    mode: str = "none",
) -> np.ndarray:
    if mode == "none" or not stats:
        return scores.astype(np.float64).copy()
    out = np.empty_like(scores, dtype=np.float64)
    for i, c in enumerate(categories):
        st = stats[c]
        out[i] = (scores[i] - st["loc"]) / st["scale"]
    return out


def upsample_map_252(amap_18: np.ndarray, valid_252: np.ndarray | None = None) -> np.ndarray:
    """Upsample 18x18 patch map smoothly to 252x252; optionally zero out padding."""
    up = cv2.resize(amap_18.astype(np.float32), (252, 252), interpolation=cv2.INTER_LINEAR)
    if valid_252 is not None:
        up = np.where(valid_252 > 0.0, up, 0.0)
    return up.astype(np.float32)


def project_map_to_original(
    amap_18: np.ndarray,
    box: list[int],
    target: list[int],
    orig_width: int,
    orig_height: int,
) -> np.ndarray:
    """Undo resize (252 -> canvas) and letterboxing padding (box crop -> original HxW)."""
    tw, th = target
    x, y, a, b = box
    canvas = cv2.resize(amap_18.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
    cropped = canvas[y : y + b, x : x + a]
    return cv2.resize(cropped, (orig_width, orig_height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def project_mask_roundtrip(
    orig_mask: np.ndarray,
    box: list[int],
    target: list[int],
    work_size: int = 252,
) -> np.ndarray:
    """Forward+inverse nearest-neighbor mask transform matching prepare.py for alignment checks."""
    h, w = orig_mask.shape[:2]
    tw, th = target
    x, y, a, b = box
    m_bin = (orig_mask > 0).astype(np.uint8) * 255
    inner = cv2.resize(m_bin, (a, b), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((th, tw), dtype=np.uint8)
    canvas[y : y + b, x : x + a] = inner
    small = cv2.resize(canvas, (work_size, work_size), interpolation=cv2.INTER_NEAREST)
    back_canvas = cv2.resize(small, (tw, th), interpolation=cv2.INTER_NEAREST)
    back_inner = back_canvas[y : y + b, x : x + a]
    return cv2.resize(back_inner, (w, h), interpolation=cv2.INTER_NEAREST)
