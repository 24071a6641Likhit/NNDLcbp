"""Conformal calibration, decision logic, and routing diagnostics.

Follows PROJECT_SPECIFICATION.md strictly:
- Rank k = ceil((n+1)*(1-alpha)) with 1-based indexing on ascending normal scores.
- If k > n, high threshold is +inf (automatic rejection disabled -> review-only).
- Strict exceedance (`score > high_thresh`) triggers Reject.
- Auto-pass is disabled by default (`low_thresh = -inf`) — no unvalidated pass cutoff.
- Per-product and pooled policies are computed and reported separately.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_high_threshold(normal_scores: np.ndarray, alpha: float = 0.01) -> dict:
    """Finite-sample conformal threshold under exchangeability."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    vals = np.asarray(normal_scores, dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite calibration scores")
    n = int(vals.size)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n or n == 0:
        return {
            "n": n,
            "alpha": alpha,
            "rank_1based": k,
            "finite": False,
            "high_threshold": None,  # JSON-safe representation of +inf
            "reason": f"Insufficient calibration normals ({n}) for alpha={alpha} (need >= {int(math.ceil(1/alpha))-1})",
        }
    ordered = np.sort(vals)
    return {
        "n": n,
        "alpha": alpha,
        "rank_1based": k,
        "finite": True,
        "high_threshold": float(ordered[k - 1]),
        "reason": "ok",
    }


def decide(
    score: float,
    high_threshold: float | None,
    *,
    low_threshold: float | None = None,
    quality_ok: bool = True,
    route_ok: bool = True,
    detector_ok: bool = True,
) -> tuple[str, str]:
    """Apply PROJECT_SPECIFICATION.md priority decision order.

    Returns (action, reason) where action is one of: "pass", "review", "reject".
    """
    if not detector_ok or not np.isfinite(score):
        return "review", "missing_or_nonfinite_detector"
    if not quality_ok:
        return "review", "poor_capture_quality"
    if not route_ok:
        return "review", "ambiguous_or_unregistered_route"
    if low_threshold is not None and high_threshold is not None and not (low_threshold < high_threshold):
        return "review", "invalid_threshold_order"
    if high_threshold is None:
        return "review", "unavailable_calibration_threshold"
    if score > high_threshold:
        return "reject", "score_exceeds_high_threshold"
    if low_threshold is not None and score <= low_threshold:
        return "pass", "score_within_low_threshold"
    return "review", "intermediate_or_pass_disabled"


def fit_calibration_policy(
    cal_scores: np.ndarray,
    cal_categories: list[str],
    cal_pred_categories: list[str],
    *,
    alpha: float = 0.01,
) -> dict:
    """Fit per-product (using routed category) and separately labeled pooled policies."""
    cats = sorted(set(cal_categories))
    pred_arr = np.array(cal_pred_categories)
    true_arr = np.array(cal_categories)

    per_product: dict[str, dict] = {}
    for c in cats:
        # Eligible calibration normals routed to category c
        elig = cal_scores[pred_arr == c]
        per_product[c] = conformal_high_threshold(elig, alpha=alpha)
        per_product[c]["true_cat_count"] = int((true_arr == c).sum())
        per_product[c]["misrouted_in"] = int(((pred_arr == c) & (true_arr != c)).sum())
        per_product[c]["misrouted_out"] = int(((pred_arr != c) & (true_arr == c)).sum())

    pooled = conformal_high_threshold(cal_scores, alpha=alpha)
    pooled["policy_note"] = (
        "Pooled policy applies to the assumed calibration mixture only; "
        "it carries NO per-class false-rejection guarantee."
    )
    return {
        "alpha": alpha,
        "low_threshold": None,
        "auto_pass_enabled": False,
        "per_product": per_product,
        "pooled": pooled,
        "routing_cal_accuracy": float((pred_arr == true_arr).mean()) if len(true_arr) else None,
        "routing_cal_misroutes": int((pred_arr != true_arr).sum()),
    }


def evaluate_policy_decisions(
    scores: np.ndarray,
    y_true: np.ndarray,
    true_categories: list[str],
    pred_categories: list[str],
    policy: dict,
    *,
    use_pooled: bool = False,
) -> dict:
    """Compute realized recall, false alarms, coverage, and review rate at frozen thresholds."""
    actions = []
    reasons = {}
    pooled_thr = policy["pooled"]["high_threshold"] if policy["pooled"]["finite"] else None
    for i in range(len(scores)):
        if use_pooled:
            thr = pooled_thr
        else:
            entry = policy["per_product"].get(pred_categories[i])
            thr = entry["high_threshold"] if (entry and entry["finite"]) else None
        act, rsn = decide(float(scores[i]), thr, low_threshold=None)
        actions.append(act)
        reasons[rsn] = reasons.get(rsn, 0) + 1

    act_arr = np.array(actions)
    y = np.asarray(y_true, dtype=np.int32)
    is_pos = y == 1
    is_neg = y == 0
    auto = act_arr != "review"
    rejects = act_arr == "reject"
    passes = act_arr == "pass"
    true_arr = np.array(true_categories)
    pred_arr = np.array(pred_categories)

    return {
        "policy_type": "pooled_no_per_class_guarantee" if use_pooled else "per_product_conformal",
        "n_total": int(len(y)),
        "n_pos": int(is_pos.sum()),
        "n_neg": int(is_neg.sum()),
        "auto_coverage": float(auto.mean()) if len(y) else None,
        "review_rate": float((act_arr == "review").mean()) if len(y) else None,
        "reject_rate": float(rejects.mean()) if len(y) else None,
        "realized_defect_recall": float(rejects[is_pos].mean()) if is_pos.any() else None,
        "realized_false_reject_rate": float(rejects[is_neg].mean()) if is_neg.any() else None,
        "realized_false_reject_count": int(rejects[is_neg].sum()),
        "realized_false_pass_count": int(passes[is_pos].sum()),
        "routing_accuracy": float((pred_arr == true_arr).mean()) if len(y) else None,
        "defects_misrouted": int((pred_arr[is_pos] != true_arr[is_pos]).sum()) if is_pos.any() else 0,
        "normals_misrouted": int((pred_arr[is_neg] != true_arr[is_neg]).sum()) if is_neg.any() else 0,
        "reason_counts": reasons,
    }
