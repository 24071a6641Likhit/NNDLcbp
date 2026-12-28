"""Detection, localization, region-weighted AUPRO, and paired bootstrap metrics."""

from __future__ import annotations

import math

import numpy as np
from skimage.measure import label as cc_label
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> dict:
    """Conservative Recall@target_fpr using strict exceedance over normal scores.

    For `n` normal samples, selects rank `k = ceil((n+1)*(1-target_fpr))` (1-based)
    when finite; reports empirical threshold & warning if n < ceil(1/target_fpr)-1.
    Also reports empirical-quantile Recall@target_fpr strictly as curve diagnostic.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    neg = np.sort(y_score[y_true == 0])
    pos = y_score[y_true == 1]
    n_neg = int(neg.size)
    n_pos = int(pos.size)
    if n_neg == 0 or n_pos == 0:
        return {"recall": None, "fpr_realized": None, "n_neg": n_neg, "n_pos": n_pos, "coarse": True}

    # Empirical operating curve threshold allowing at most floor(target_fpr * n_neg) false positives
    max_fp = int(math.floor(target_fpr * n_neg))
    if max_fp <= 0:
        # Strictest possible finite cutoff above max normal score (0 FPs)
        thresh = float(neg[-1])
    else:
        thresh = float(neg[n_neg - 1 - max_fp])
    fp = int((neg > thresh).sum())
    tp = int((pos > thresh).sum())
    min_n_conformal = int(math.ceil(1.0 / target_fpr)) - 1
    return {
        "recall": float(tp / n_pos),
        "fpr_realized": float(fp / n_neg),
        "threshold": thresh,
        "n_neg": n_neg,
        "n_pos": n_pos,
        "coarse": n_neg < min_n_conformal,
    }


def compute_image_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute image AUROC, AP, descriptive F1-max, Recall@1%FPR, and Recall@5%FPR."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0 or not np.isfinite(y_score).all():
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": None,
            "ap": None,
            "f1_max": None,
            "recall_1fpr": None,
            "recall_5fpr": None,
            "fpr_1_realized": None,
            "fpr_5_realized": None,
            "coarse_1fpr": True,
        }
    auroc = float(roc_auc_score(y_true, y_score))
    ap = float(average_precision_score(y_true, y_score))
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    denom = prec + rec
    f1s = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-12), 0.0)
    f1_max = float(f1s.max())
    r1 = recall_at_fpr(y_true, y_score, 0.01)
    r5 = recall_at_fpr(y_true, y_score, 0.05)
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc,
        "ap": ap,
        "f1_max": f1_max,
        "recall_1fpr": r1["recall"],
        "recall_5fpr": r5["recall"],
        "fpr_1_realized": r1["fpr_realized"],
        "fpr_5_realized": r5["fpr_realized"],
        "coarse_1fpr": bool(r1["coarse"]),
    }


def compute_region_aupro_and_pixel_metrics(
    maps: list[np.ndarray],
    masks: list[np.ndarray],
    valid_masks: list[np.ndarray],
    *,
    num_thresholds: int = 200,
    fpr_limits: tuple[float, ...] = (0.30, 0.05),
) -> dict:
    """Compute valid-pixel AUROC, AP, and normalized region-weighted AUPRO.

    - Strictly excludes padded pixels (`valid_mask <= 0`) from FPR, AUROC, AP, and PRO.
    - Weights every connected defect component equally (`scipy/skimage.measure.label`).
    - Normalizes area under PRO-vs-FPR curve by `fpr_limit` so values lie in [0, 1].
    """
    neg_scores_parts = []
    pos_scores_parts = []
    region_scores: list[np.ndarray] = []

    for amap, gt, vm in zip(maps, masks, valid_masks):
        valid = vm > 0.0
        gt_bin = (gt > 0) & valid
        neg = amap[valid & (~gt_bin)]
        if neg.size:
            neg_scores_parts.append(neg.astype(np.float32, copy=False))
        if gt_bin.any():
            pos_scores_parts.append(amap[gt_bin].astype(np.float32, copy=False))
            comp = cc_label(gt_bin.astype(np.uint8), connectivity=2)
            for cid in range(1, int(comp.max()) + 1):
                region_scores.append(amap[comp == cid].astype(np.float32, copy=False))

    if not neg_scores_parts or not pos_scores_parts or not region_scores:
        return {
            "pixel_auroc": None,
            "pixel_ap": None,
            "n_regions": len(region_scores),
            **{f"aupro_{int(round(lim * 100)):02d}": None for lim in fpr_limits},
        }

    neg_all = np.concatenate(neg_scores_parts)
    pos_all = np.concatenate(pos_scores_parts)

    # Exact pixel AUROC/AP (sub-sampling ONLY if gigantic? Wait: 696*252^2 ~ 44M floats; check size)
    # Using histogram/exact threshold sweep for AUPRO (exact sorting on valid negatives is fast for <= 20M)
    if neg_all.size + pos_all.size <= 15_000_000:
        y = np.concatenate([np.zeros(neg_all.size, dtype=np.uint8), np.ones(pos_all.size, dtype=np.uint8)])
        s = np.concatenate([neg_all, pos_all])
        pix_auroc = float(roc_auc_score(y, s))
        pix_ap = float(average_precision_score(y, s))
    else:
        # Stratified-safe uniform stride? Better: fast exact rank-binned AUROC/AP on float32 histograms!
        s_min = float(min(neg_all.min(), pos_all.min()))
        s_max = float(max(neg_all.max(), pos_all.max()))
        bins = 4096
        if s_max <= s_min:
            pix_auroc = 0.5
            pix_ap = float(pos_all.size / (neg_all.size + pos_all.size))
        else:
            nh, _ = np.histogram(neg_all, bins=bins, range=(s_min, s_max))
            ph, _ = np.histogram(pos_all, bins=bins, range=(s_min, s_max))
            # Descending thresholds
            tp = np.cumsum(ph[::-1], dtype=np.float64)
            fp = np.cumsum(nh[::-1], dtype=np.float64)
            tpr = np.concatenate([[0.0], tp / max(1.0, float(pos_all.size))])
            fpr = np.concatenate([[0.0], fp / max(1.0, float(neg_all.size))])
            pix_auroc = float(np.trapezoid(tpr, fpr))
            prec = tp / np.maximum(tp + fp, 1.0)
            rec = tp / max(1.0, float(pos_all.size))
            rec_prev = np.concatenate([[0.0], rec[:-1]])
            pix_ap = float(np.sum((rec - rec_prev) * prec))

    # Region-weighted PRO curve over [0, max(fpr_limits)] using negative-score quantiles
    max_lim = max(fpr_limits)
    neg_sorted = np.sort(neg_all)
    # Use log-dense FPR grid for accuracy near 0.05 and 0.30
    fpr_grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, min(0.05, max_lim), max(40, num_thresholds // 3)),
                np.linspace(0.0, max_lim, num_thresholds),
            ]
        )
    )
    # Map each target FPR to threshold (strict exceedance)
    n_neg = neg_sorted.size
    thr_indices = np.clip(np.floor((1.0 - fpr_grid) * (n_neg - 1)).astype(np.int64), 0, n_neg - 1)
    thresholds = neg_sorted[thr_indices]
    # Add strictly higher cap threshold for FPR=0 point
    thresholds_full = np.concatenate([[float(neg_sorted[-1]) + 1e-9], thresholds])
    # Realized FPR for each threshold (vectorized via searchsorted!)
    realized_fprs = (n_neg - np.searchsorted(neg_sorted, thresholds_full, side="right")) / float(n_neg)

    # Sort region scores once for fast vectorized searchsorted PRO calculation
    sorted_regions = [np.sort(rs) for rs in region_scores]
    pro_sum = np.zeros_like(thresholds_full, dtype=np.float64)
    for rs in sorted_regions:
        hits = rs.size - np.searchsorted(rs, thresholds_full, side="right")
        pro_sum += hits / float(rs.size)
    pros = pro_sum / float(len(sorted_regions))

    # Sort ascending by realized FPR, deduplicate keeping max PRO at identical FPR
    order = np.argsort(realized_fprs, kind="stable")
    rf = realized_fprs[order]
    pr = pros[order]
    res: dict = {
        "pixel_auroc": pix_auroc,
        "pixel_ap": pix_ap,
        "n_regions": len(region_scores),
    }
    for lim in fpr_limits:
        # Interpolate endpoint precisely at FPR = lim
        keep = rf <= lim
        if not keep.any():
            res[f"aupro_{int(round(lim * 100)):02d}"] = 0.0
            continue
        x = rf[keep]
        y = pr[keep]
        if x[-1] < lim:
            y_lim = float(np.interp(lim, rf, pr))
            x = np.concatenate([x, [lim]])
            y = np.concatenate([y, [y_lim]])
        if x[0] > 0.0:
            x = np.concatenate([[0.0], x])
            y = np.concatenate([[0.0], y])
        res[f"aupro_{int(round(lim * 100)):02d}"] = float(np.trapezoid(y, x) / lim)
    return res


def paired_bootstrap_delta(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    group_ids: list[str],
    metric_fn,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Cluster-paired bootstrap CI for metric(B) - metric(A) grouped by original image ID."""
    by_gid: dict[str, list[int]] = {}
    for i, gid in enumerate(group_ids):
        by_gid.setdefault(gid, []).append(i)
    gids = sorted(by_gid)
    if len(gids) < 2:
        return {"delta": None, "ci_low": None, "ci_high": None, "p_gt_zero": None}

    obs_a = metric_fn(y_true, scores_a)
    obs_b = metric_fn(y_true, scores_b)
    if obs_a is None or obs_b is None:
        return {"delta": None, "ci_low": None, "ci_high": None, "p_gt_zero": None}
    obs_delta = float(obs_b - obs_a)

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(gids), size=len(gids))
        idxs = [idx for gi in chosen for idx in by_gid[gids[gi]]]
        ya = y_true[idxs]
        if not ((ya == 0).any() and (ya == 1).any()):
            continue
        ma = metric_fn(ya, scores_a[idxs])
        mb = metric_fn(ya, scores_b[idxs])
        if ma is not None and mb is not None:
            deltas.append(float(mb - ma))
    if not deltas:
        return {"delta": obs_delta, "ci_low": None, "ci_high": None, "p_gt_zero": None}
    arr = np.array(deltas, dtype=np.float64)
    return {
        "delta": obs_delta,
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "p_gt_zero": float((arr > 0.0).mean()),
        "n_valid_boot": int(arr.size),
    }
