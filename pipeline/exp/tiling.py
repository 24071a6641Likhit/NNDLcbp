"""Selective overlapping 252x252 inference tiles for high-resolution source images.

Uses inference-only, label-free triggers (native resolution threshold and optional
borderline whole-image score trigger) and verifies overlap merging and coordinate
inversion back to original image space.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from .config import RAW_ROOT
from .data import IMAGENET_MEAN, IMAGENET_STD
from .scoring import compute_level_maps, mask_normalized_smooth


def compute_tile_boxes(width: int, height: int, tile_size: int = 252, overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Cover (width, height) completely with overlapping square tiles (no silent drop).

    Each returned box is (x0, y0, w, h) clamped inside original image bounds.
    """
    tw = min(tile_size, width)
    th = min(tile_size, height)
    step_x = max(1, int(round(tw * (1.0 - overlap))))
    step_y = max(1, int(round(th * (1.0 - overlap))))

    def starts(length: int, span: int, step: int) -> list[int]:
        if length <= span:
            return [0]
        pts = list(range(0, length - span + 1, step))
        if pts[-1] != length - span:
            pts.append(length - span)
        return pts

    xs = starts(width, tw, step_x)
    ys = starts(height, th, step_y)
    return [(x, y, tw, th) for y in ys for x in xs]


def compute_scaled_tile_boxes(
    width: int,
    height: int,
    tile_crop: int = 504,
    overlap: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Cover a high-res image (e.g. 1024-1562px) with overlapping square crops (resized to 252px).

    Using crop ~504px -> 252px gives 2x effective magnification over whole-image 252px
    while keeping context wide enough for DINOv2 ViT-S/14 semantics (and only ~6-9 tiles/img).
    """
    side = min(tile_crop, width, height)
    return compute_tile_boxes(width, height, tile_size=side, overlap=overlap)


def _feather_window(size: int = 252) -> np.ndarray:
    w1d = np.hanning(size).astype(np.float32)
    w1d = np.maximum(w1d, 0.15)
    return np.outer(w1d, w1d).astype(np.float32)


def run_tiled_inference_image(
    orig_bgr: np.ndarray,
    net: torch.nn.Module,
    infer_encoder,
    *,
    tile_crop: int = 504,
    overlap: float = 0.25,
    level_weights: tuple[float, float] = (0.5, 0.5),
    smooth_sigma: float = 0.0,
    merge_mode: str = "weighted_mean",
    batch_size: int = 2,
) -> tuple[np.ndarray, float, int]:
    """Run overlapping tiled inference on one original-resolution BGR image.

    Returns (merged_map_orig_hw float32, agg_score_max float, num_tiles int).
    Note: never touches any clean feature cache!
    """
    h, w = orig_bgr.shape[:2]
    boxes = compute_scaled_tile_boxes(w, h, tile_crop=tile_crop, overlap=overlap)
    crops = []
    for x, y, bw, bh in boxes:
        sub = orig_bgr[y : y + bh, x : x + bw]
        rgb = cv2.resize(sub, (252, 252), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        crops.append(norm.transpose(2, 0, 1))

    ws, wd = level_weights
    tile_maps: list[np.ndarray] = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(crops), batch_size):
            batch_np = np.stack(crops[i : i + batch_size]).astype(np.float32)
            xb = torch.from_numpy(batch_np).contiguous()
            feats = infer_encoder(xb)
            en, de = net(feats)
            ms, md = compute_level_maps(en, de)
            fused = ws * ms + wd * md
            for j in range(fused.shape[0]):
                m18 = fused[j]
                if smooth_sigma > 0.0:
                    m18 = mask_normalized_smooth(m18, np.ones_like(m18, dtype=np.float32), smooth_sigma)
                tile_maps.append(cv2.resize(m18, (252, 252), interpolation=cv2.INTER_LINEAR))

    if merge_mode == "max":
        merged = np.full((h, w), -np.inf, dtype=np.float32)
        for (x, y, bw, bh), tm in zip(boxes, tile_maps):
            tm_sz = cv2.resize(tm, (bw, bh), interpolation=cv2.INTER_LINEAR)
            merged[y : y + bh, x : x + bw] = np.maximum(merged[y : y + bh, x : x + bw], tm_sz)
    else:
        acc = np.zeros((h, w), dtype=np.float32)
        wsum = np.zeros((h, w), dtype=np.float32)
        win_base = _feather_window(252)
        for (x, y, bw, bh), tm in zip(boxes, tile_maps):
            tm_sz = cv2.resize(tm, (bw, bh), interpolation=cv2.INTER_LINEAR)
            w_sz = cv2.resize(win_base, (bw, bh), interpolation=cv2.INTER_LINEAR)
            acc[y : y + bh, x : x + bw] += tm_sz * w_sz
            wsum[y : y + bh, x : x + bw] += w_sz
        merged = acc / np.maximum(wsum, 1e-8)

    if not np.isfinite(merged).all():
        raise ValueError("Nonfinite tiled merged anomaly map")
    return merged, float(merged.max()), len(boxes)


def reconstruct_synth_on_original(
    clean_raw_path: str,
    synth_canvas_bgr: np.ndarray,
    box: list[int],
    target: list[int],
) -> np.ndarray:
    """For paired dev evaluation, project synthetic canvas edits back onto native raw resolution.

    Only used for paired synthetic dev diagnostics on validation images.
    """
    orig = cv2.imread(str(RAW_ROOT / clean_raw_path), cv2.IMREAD_COLOR)
    if orig is None:
        raise ValueError(f"Failed to read raw image: {clean_raw_path}")
    oh, ow = orig.shape[:2]
    tw, th = target
    x, y, a, b = box
    inner = synth_canvas_bgr[y : y + b, x : x + a]
    return cv2.resize(inner, (ow, oh), interpolation=cv2.INTER_LINEAR)


def should_trigger_tile(orig_width: int, orig_height: int, whole_score: float, *, min_res: int = 900, score_band: tuple[float, float] | None = None) -> bool:
    """Label-free inference trigger for selective tiling."""
    if max(orig_width, orig_height) < min_res:
        return False
    if score_band is None:
        return True
    lo, hi = score_band
    return lo <= whole_score <= hi
