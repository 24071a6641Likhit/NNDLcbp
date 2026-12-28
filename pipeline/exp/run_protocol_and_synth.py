"""Phase 0/1: Write predeclared PROTOCOL.json, verify data integrity, build synthetic dev/confirm."""

from __future__ import annotations

import json

from .config import PROTOCOL_PATH, RESULTS_DIR, SYNTH_DIR, write_json_atomic
from .data import verify_known_split_integrity
from .synthetic import DEFECT_TYPES, SYNTH_VERSION, build_or_load_synth_dataset
from .trainer import update_progress


def main() -> None:
    integrity = verify_known_split_integrity()
    print("Known split integrity verified:", json.dumps(integrity, indent=2), flush=True)

    protocol = {
        "protocol_version": "exp-protocol-v1",
        "proxy_disclaimer": (
            "Development and confirmation defect evaluation uses deterministic synthetic defects "
            "generated on copies of clean validation images ONLY. Synthetic results are PROXIES "
            "for ranking candidates and checking regressions — NEVER real defect accuracy."
        ),
        "splits": {
            "fit": 4868,
            "validation": 696,
            "calibration": 1392,
            "test": 2478,
            "excluded": ["14 unseen categories", "KSDD2"],
            "calibration_and_test_policy": "STRICTLY RESERVED until EVAL_LOCK.json is written.",
        },
        "synthetic_dev": {
            "version": SYNTH_VERSION,
            "seed": 42,
            "split_method": "Stratified 50/50 split of original validation IDs into disjoint dev and confirm groups.",
            "defect_types": list(DEFECT_TYPES),
            "defects_per_image": 2,
            "size_strata_252_px": {
                "erased": "area_252 == 0 (excluded from positive metrics, reported in survival rate)",
                "tiny": "1 <= area_252 <= 80",
                "small": "81 <= area_252 <= 300",
                "medium": "area_252 > 300",
            },
        },
        "real_test_strata_predeclared": {
            "tiny": "mask_area / content_box_area <= 0.002",
            "small": "0.002 < mask_area / content_box_area <= 0.01",
            "medium": "mask_area / content_box_area > 0.01",
        },
        "default_training_eval_scoring": {
            "level_weights": [0.5, 0.5],
            "agg": "max",
            "smooth_sigma": 0.0,
            "min_valid_cov": 0.0,
            "norm_mode": "none",
        },
        "budget": {
            "dinomaly_max_time_ratio": 1.20,
            "reference": "Measured full 4-epoch cached compact 2x96 baseline (A) end-to-end wall time on matched warm cache & backend.",
            "tracked_separately": [
                "cold_cache_creation_s",
                "cache_read_s",
                "cache_write_s",
                "train_s",
                "val_s",
                "ckpt_s",
                "eval_s",
                "vae_s",
                "inference_latency_ms",
                "peak_rss_mb",
            ],
        },
        "selection_and_tie_break": {
            "primary_metric": "macro_img_ap on dev synthetic group (equal weight across 19 categories)",
            "safeguards": {
                "max_tiny_small_recall_5fpr_drop_vs_A": 0.02,
                "max_tiny_small_recall_1fpr_drop_vs_A": 0.03,
                "max_macro_aupro_30_drop_vs_A": 0.02,
                "flag_per_category_img_ap_drop_gt": 0.05,
            },
            "tie_break_delta_macro_img_ap": 0.005,
            "tie_break_rule": "Within 0.005 macro_img_ap (or paired bootstrap 95% CI spanning 0), prefer simpler/faster configuration (keep A if tied with A).",
            "confirmation_rule": "Verify selected finalists on disjoint confirm synthetic split before locking for calibration and single-shot test.",
        },
        "calibration_policy": {
            "alpha": 0.01,
            "rule": "rank = ceil((n+1)*(1-alpha)) 1-based on ascending routed calibration normals; strict exceedance for Reject; +inf (review-only) if n < 99.",
            "auto_pass_enabled": False,
            "pooled_policy": "Reported separately with explicit 'no per-class guarantee' label.",
        },
        "screening_subset": {
            "fit_subset": 1200,
            "epochs": 4,
            "seed": 42,
            "note": "Fixed stratified fit subset (~25% of full fit, natural class imbalance preserved in control) for rapid A-E screening before full 4,868-image runs.",
        },
        "experiments_planned": ["A", "B", "C", "D", "E"],
        "optional_toggles_and_fallbacks": ["C_wt", "D_nowt_nobal", "E_3x96", "E_2x128", "E_4x160", "vae_compact2", "vae_mid126"],
    }
    write_json_atomic(PROTOCOL_PATH, protocol)
    write_json_atomic(RESULTS_DIR / "data_integrity.json", integrity)

    synth = build_or_load_synth_dataset(seed=42, force=False)
    print("Synthetic proxy dataset summary:", json.dumps(synth["summary"], indent=2), flush=True)
    update_progress(
        "protocol_and_synth_ready",
        {
            "protocol": str(PROTOCOL_PATH),
            "synth_summary": str(SYNTH_DIR / "summary.json"),
            "erased_count": synth["summary"]["erased_count"],
        },
    )


if __name__ == "__main__":
    main()
