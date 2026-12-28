"""Phase 4/5: Full 4-epoch training, confirmation check, lock, calibration, single-shot test, and export."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import average_precision_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..local_data import LOCAL, accelerate
from ..split_dino import Frozen
from .calibration import evaluate_policy_decisions, fit_calibration_policy
from .config import (
    LOCK_PATH,
    PROTOCOL_PATH,
    RESULTS_DIR,
    RUNS_DIR,
    SYNTH_DIR,
    TEST_MARKER_PATH,
    ExperimentConfig,
    ScoringConfig,
    get_experiment_preset,
    read_json,
    sha256_file,
    write_json_atomic,
)
from .data import load_dino_batch, load_known_manifests
from .eval_runner import (
    assert_test_lock_and_unused,
    evaluate_maps,
    export_compact_dinomaly_openvino,
    extract_maps_for_records,
    load_reserved_records,
    route_records_with_frozen_router,
    save_heatmap_panel,
    write_comparison_csv,
)
from .metrics import paired_bootstrap_delta
from .models import build_dinomaly_encoder
from .run_screen import _strip_arrays, summarize_eval, warm_clean_cache
from .scoring import fit_score_normalizer, score_maps
from .trainer import exclusive_lock, run_experiment, update_progress


def _plot_comparison_bars(rows: list[dict], out_path: Path, title: str) -> None:
    labels = [r["run_id"].replace("full_", "") for r in rows]
    m_ap = [r["macro_img_ap"] or 0.0 for r in rows]
    ts_r5 = [r["ts_r5fpr"] or 0.0 for r in rows]
    aupro = [r["macro_aupro30"] or 0.0 for r in rows]
    ratios = [r["ratio_vs_A"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(labels))
    w = 0.26
    axes[0].bar(x - w, m_ap, w, label="Macro Img AP")
    axes[0].bar(x, ts_r5, w, label="Tiny/Small R@5%FPR")
    axes[0].bar(x + w, aupro, w, label="Macro AUPRO@0.30")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Detection & Localization")
    axes[0].grid(axis="y", alpha=0.3)

    colors = ["#2b8a3e" if r <= 1.20 else "#c92a2a" for r in ratios]
    axes[1].bar(x, ratios, color=colors, width=0.55)
    axes[1].axhline(1.20, color="#c92a2a", linestyle="--", linewidth=1.2, label="1.20x Budget")
    axes[1].axhline(1.00, color="#495057", linestyle=":", linewidth=1.0, label="Baseline A")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Wall Time Ratio vs A")
    axes[1].set_title("Training Wall-Time Budget")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def cmd_train_full(args) -> None:
    with exclusive_lock():
        torch.set_num_threads(6)
        all_rows, manifest_sha = load_known_manifests(("fit", "validation"))
        fit_all = [r for r in all_rows if r["role"] == "fit"]
        val_all = [r for r in all_rows if r["role"] == "validation"]
        synth = read_json(SYNTH_DIR / "manifest.json")
        dev_recs = [r for r in synth["records"] if r["group"] == "dev" and r["survived_252"]]
        confirm_recs = [r for r in synth["records"] if r["group"] == "confirm" and r["survived_252"]]

        encoder = build_dinomaly_encoder()
        sample_x, _ = load_dino_batch(fit_all[:2], 252, verify_sha=True)
        infer_raw, backend = accelerate(Frozen(encoder).eval(), sample_x, "auto")
        shared = (encoder, infer_raw, backend)

        if not args.skip_warm:
            print("Ensuring full 5,564 fit+val FP32 cache is warm...", flush=True)
            cw = warm_clean_cache(fit_all + val_all, manifest_sha, backend, infer_raw)
            write_json_atomic(RESULTS_DIR / "cache_warm_full5564.json", cw)
            print("Full cache warm:", json.dumps(cw), flush=True)

        base_sc = ScoringConfig(level_weights=(0.5, 0.5), agg="max", smooth_sigma=0.0, min_valid_cov=0.0, norm_mode="none")
        specs = []
        for item in args.runs:
            # format: PRESET or PRESET:SEED
            if ":" in item:
                pid, s_str = item.split(":", 1)
                seed = int(s_str)
            else:
                pid, seed = item, args.seed
            specs.append((pid, seed))

        dev_rows = []
        confirm_rows = []
        dev_evals: dict[str, dict] = {}
        confirm_evals: dict[str, dict] = {}
        summaries: dict[str, dict] = {}

        for pid, seed in specs:
            cfg = get_experiment_preset(pid)
            cfg = ExperimentConfig(**{**cfg.__dict__, "seed": seed})
            rid = f"full_{pid}_s{seed}"
            status_p = RUNS_DIR / rid / "status.json"
            if status_p.exists() and read_json(status_p)["status"] == "complete":
                print(f"Reusing completed full run {rid}", flush=True)
                st = read_json(status_p)
            else:
                st = run_experiment(
                    cfg,
                    run_id=rid,
                    fit_subset_ids_override=fit_all,
                    val_subset_ids_override=val_all,
                    epochs_override=args.epochs,
                    use_cache_override=True,
                    allow_cache_write=True,
                    save_all_epochs=True,
                    resume=(RUNS_DIR / rid / "last.pt").exists(),
                    shared_encoder=shared,
                )
            summaries[rid] = st

            # Compare best.pt (min clean val loss) vs all epoch checkpoints on dev!
            ep_ckpts = sorted((RUNS_DIR / rid).glob("epoch_*.pt"))
            ep_scores = []
            for ep_p in ep_ckpts:
                mb_ep = extract_maps_for_records(dev_recs, ep_p, namespace="synth-dev-v1", shared_encoder=shared)
                ev_ep = evaluate_maps(dev_recs, mb_ep, base_sc, compute_pixel=False)
                ep_scores.append(
                    {
                        "ckpt": ep_p.name,
                        "macro_img_ap": round(ev_ep["macro"]["img_ap"], 4),
                        "pooled_r5fpr": round(ev_ep["pooled_image"]["recall_5fpr"], 4),
                        "ts_r5fpr": round(ev_ep["pooled_tiny_small"]["recall_5fpr"], 4),
                    }
                )
            write_json_atomic(RESULTS_DIR / f"{rid}_epoch_dev_check.json", ep_scores)

            # Evaluate best.pt on BOTH dev and disjoint confirm
            best_ckpt = RUNS_DIR / rid / "best.pt"
            mb_dev = extract_maps_for_records(dev_recs, best_ckpt, namespace="synth-dev-v1", shared_encoder=shared)
            ev_dev = evaluate_maps(dev_recs, mb_dev, base_sc, compute_pixel=True, pixel_per_category=True)
            dev_evals[rid] = ev_dev
            write_json_atomic(RESULTS_DIR / f"{rid}_dev_eval.json", _strip_arrays(ev_dev))

            mb_cf = extract_maps_for_records(confirm_recs, best_ckpt, namespace="synth-confirm-v1", shared_encoder=shared)
            ev_cf = evaluate_maps(confirm_recs, mb_cf, base_sc, compute_pixel=True, pixel_per_category=True)
            confirm_evals[rid] = ev_cf
            write_json_atomic(RESULTS_DIR / f"{rid}_confirm_eval.json", _strip_arrays(ev_cf))

            # Save paired heatmap examples on confirm for best_ckpt
            if args.save_heatmaps:
                pos_idx = sorted([i for i, r in enumerate(confirm_recs) if r["label"] == 1], key=lambda i: ev_cf["scores"][i], reverse=True)
                save_heatmap_panel(
                    confirm_recs,
                    ev_cf["fused_18"],
                    ev_cf["scores"],
                    RESULTS_DIR / f"{rid}_confirm_heatmaps.png",
                    title=f"{rid} confirm proxy (NOT real defects): top-3 & bottom-3 defects",
                    indices=pos_idx[:3] + pos_idx[-3:],
                )

        # Reference baseline A (prefer matching seed 42)
        ref_rid = f"full_A_s{args.seed}"
        if ref_rid not in summaries and (RUNS_DIR / ref_rid / "status.json").exists():
            ref_st = read_json(RUNS_DIR / ref_rid / "status.json")
            ref_wall = ref_st["wall_s"]
            ref_dev_ap = read_json(RESULTS_DIR / f"{ref_rid}_dev_eval.json")["macro"]["img_ap"]
            ref_cf_ap = read_json(RESULTS_DIR / f"{ref_rid}_confirm_eval.json")["macro"]["img_ap"]
        else:
            use_r = ref_rid if ref_rid in summaries else next(iter(summaries))
            ref_wall = summaries[use_r]["wall_s"]
            ref_dev_ap = dev_evals[use_r]["macro"]["img_ap"]
            ref_cf_ap = confirm_evals[use_r]["macro"]["img_ap"]

        for rid in summaries:
            dev_rows.append(summarize_eval(dev_evals[rid], summaries[rid], ref_dev_ap, ref_wall))
            confirm_rows.append(summarize_eval(confirm_evals[rid], summaries[rid], ref_cf_ap, ref_wall))

        write_json_atomic(RESULTS_DIR / f"{args.tag}_dev.json", dev_rows)
        write_comparison_csv(dev_rows, RESULTS_DIR / f"{args.tag}_dev.csv")
        write_json_atomic(RESULTS_DIR / f"{args.tag}_confirm.json", confirm_rows)
        write_comparison_csv(confirm_rows, RESULTS_DIR / f"{args.tag}_confirm.csv")
        _plot_comparison_bars(confirm_rows, RESULTS_DIR / f"{args.tag}_confirm_bars.png", f"{args.tag}: Confirm Proxy Comparison (NOT real defects)")

        print(f"\n=== {args.tag} FULL 4-EPOCH DEV & CONFIRM ===")
        for dr, cr in zip(dev_rows, confirm_rows):
            print(
                f"  {dr['run_id']:<18} wall={dr['wall_s']:>6.1f}s ({dr['ratio_vs_A']:.2f}x) "
                f"DEV mAP={dr['macro_img_ap']:.4f} ({dr['delta_macro_ap']:+.4f}) AUPRO30={dr['macro_aupro30']:.4f} | "
                f"CFM mAP={cr['macro_img_ap']:.4f} ({cr['delta_macro_ap']:+.4f}) tsR5={cr['ts_r5fpr']:.4f} AUPRO30={cr['macro_aupro30']:.4f}",
                flush=True,
            )

        # Scoring & fit-only normalization check across all runs in batch (reuses CLEAN training cache for fit!)
        if args.scoring_check:
            from .cache import make_clean_cache
            from .data import load_coverage_batch
            from .scoring import compute_level_maps

            clean_cache = make_clean_cache(
                manifest_sha,
                backend,
                2,
                lambda part: infer_raw(load_dino_batch(part, 252, verify_sha=True)[0]),
                allow_write=False,
            )
            sc_table = []
            fit_cats = [r["category"] for r in fit_all]
            fit_cov = np.stack([load_coverage_batch([r], 252)[0].numpy() for r in fit_all], axis=0)
            for rid in summaries:
                best_ckpt = RUNS_DIR / rid / "best.pt"
                ck = torch.load(best_ckpt, map_location="cpu", weights_only=False)
                m_dict = ck["config"]["experiment"]["model"]
                m_dict = {**m_dict, "head_indices": tuple(m_dict["head_indices"])}
                from .config import ModelConfig
                from .models import build_trainable_model

                net_f = build_trainable_model(ModelConfig(**m_dict), encoder=encoder).eval()
                net_f.load_state_dict(ck["model"], strict=False)
                sh_l, dp_l = [], []
                with torch.no_grad():
                    for i in range(0, len(fit_all), 2):
                        part = fit_all[i : i + 2]
                        feats = clean_cache(part)
                        en, de = net_f(feats)
                        ms, md = compute_level_maps(en, de)
                        sh_l.append(ms)
                        dp_l.append(md)
                mb_fit = {
                    "shallow": np.concatenate(sh_l, axis=0),
                    "deep": np.concatenate(dp_l, axis=0),
                    "cov": fit_cov,
                }
                mb_dev = extract_maps_for_records(dev_recs, best_ckpt, namespace="synth-dev-v1", shared_encoder=shared)
                mb_cf = extract_maps_for_records(confirm_recs, best_ckpt, namespace="synth-confirm-v1", shared_encoder=shared)
                for lw in ((0.5, 0.5), (0.65, 0.35)):
                    for agg in ("max", "top3", "top5", "top2pct"):
                        for sigma in (0.0, 0.8):
                            for nmode in ("none", "fit_zscore"):
                                sc = ScoringConfig(level_weights=lw, agg=agg, smooth_sigma=sigma, norm_mode=nmode)
                                _, f_raw = score_maps(mb_fit["shallow"], mb_fit["deep"], mb_fit["cov"], sc)
                                nstats = fit_score_normalizer(f_raw, fit_cats, nmode)
                                ev_d = evaluate_maps(dev_recs, mb_dev, sc, normalizer_stats=nstats, compute_pixel=False)
                                ev_c = evaluate_maps(confirm_recs, mb_cf, sc, normalizer_stats=nstats, compute_pixel=False)
                                sc_table.append(
                                    {
                                        "run_id": rid,
                                        "w_shallow": lw[0],
                                        "agg": agg,
                                        "sigma": sigma,
                                        "norm": nmode,
                                        "dev_mAP": round(ev_d["macro"]["img_ap"], 4),
                                        "dev_pAP": round(ev_d["pooled_image"]["ap"], 4),
                                        "dev_pR1": round(ev_d["pooled_image"]["recall_1fpr"], 4),
                                        "dev_tsR5": round(ev_d["pooled_tiny_small"]["recall_5fpr"], 4),
                                        "cfm_mAP": round(ev_c["macro"]["img_ap"], 4),
                                        "cfm_pAP": round(ev_c["pooled_image"]["ap"], 4),
                                        "cfm_pR1": round(ev_c["pooled_image"]["recall_1fpr"], 4),
                                        "cfm_tsR5": round(ev_c["pooled_tiny_small"]["recall_5fpr"], 4),
                                    }
                                )
            sc_table.sort(key=lambda x: x["dev_mAP"], reverse=True)
            write_json_atomic(RESULTS_DIR / f"{args.tag}_scoring_norm_check.json", sc_table)
            write_comparison_csv(sc_table, RESULTS_DIR / f"{args.tag}_scoring_norm_check.csv")
            print("\nTop 8 scoring/norm combos (sorted by dev_mAP):")
            for r in sc_table[:8]:
                print(" ", r, flush=True)

        update_progress(f"full_runs_complete_{args.tag}", {"runs": list(summaries)})


def cmd_lock_calibrate_and_test(args) -> None:
    """Write EVAL_LOCK.json, calibrate on 1,392 normals, run SINGLE-SHOT test on 2,478 images."""
    with exclusive_lock():
        torch.set_num_threads(6)
        run_ids: list[str] = args.runs
        assert len(run_ids) >= 1
        scoring_cfg = ScoringConfig(
            level_weights=(args.w_shallow, round(1.0 - args.w_shallow, 6)),
            agg=args.agg,
            smooth_sigma=args.sigma,
            min_valid_cov=0.0,
            norm_mode=args.norm_mode,
        )
        base_scoring = ScoringConfig(level_weights=(0.5, 0.5), agg="max", smooth_sigma=0.0, norm_mode="none")
        router_path = LOCAL / "router" / "router.pt"

        # 1) Create lock file BEFORE accessing calibration or test splits!
        if not LOCK_PATH.exists():
            models_lock = []
            for rid in run_ids:
                ckpt_p = RUNS_DIR / rid / args.ckpt_name
                st = read_json(RUNS_DIR / rid / "status.json")
                models_lock.append(
                    {
                        "run_id": rid,
                        "preset": st["config"]["experiment"]["exp_id"],
                        "arch": st["config"]["experiment"]["model"]["arch"],
                        "ckpt_path": str(ckpt_p),
                        "ckpt_sha256": sha256_file(ckpt_p),
                        "train_wall_s": st["wall_s"],
                        "config": st["config"],
                    }
                )
            lock_payload = {
                "locked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "protocol_sha256": sha256_file(PROTOCOL_PATH),
                "router_path": str(router_path),
                "router_sha256": sha256_file(router_path),
                "scoring_selected": {
                    "level_weights": list(scoring_cfg.level_weights),
                    "agg": scoring_cfg.agg,
                    "smooth_sigma": scoring_cfg.smooth_sigma,
                    "min_valid_cov": scoring_cfg.min_valid_cov,
                    "norm_mode": scoring_cfg.norm_mode,
                },
                "scoring_baseline_raw": {
                    "level_weights": list(base_scoring.level_weights),
                    "agg": base_scoring.agg,
                    "smooth_sigma": base_scoring.smooth_sigma,
                    "norm_mode": base_scoring.norm_mode,
                },
                "calibration_alpha": 0.01,
                "auto_pass_enabled": False,
                "note": "Final predeclared comparison before single-shot test evaluation. No re-tuning after reading test results.",
                "models": models_lock,
            }
            write_json_atomic(LOCK_PATH, lock_payload)
            print("Wrote EVAL_LOCK.json:", LOCK_PATH, flush=True)

        lock = assert_test_lock_and_unused(run_ids)

        # 2) Load reserved calibration and test splits (EXPLICIT single-use!)
        cal_recs = load_reserved_records("calibration")
        test_recs = load_reserved_records("test")
        all_fv_rows, fv_manifest_sha = load_known_manifests(("fit", "validation"))
        all_fit_rows = [r for r in all_fv_rows if r["role"] == "fit"]
        print(f"Loaded fit={len(all_fit_rows)}, calibration={len(cal_recs)}, test={len(test_recs)}", flush=True)

        # Route calibration & test using frozen 10-ref/class router
        print("Running frozen DINOv2 router on calibration & test...", flush=True)
        rt_cal = route_records_with_frozen_router(cal_recs, router_path=router_path, device="auto")
        rt_test = route_records_with_frozen_router(test_recs, router_path=router_path, device="auto")
        print(f"Router cal accuracy: {rt_cal['accuracy']:.4f} ({rt_cal['misroutes']} misroutes)", flush=True)
        print(f"Router test accuracy: {rt_test['accuracy']:.4f} ({rt_test['misroutes']} misroutes)", flush=True)

        encoder = build_dinomaly_encoder()
        sample_x, _ = load_dino_batch(all_fit_rows[:2], 252, verify_sha=False)
        infer_raw, backend = accelerate(Frozen(encoder).eval(), sample_x, "auto")
        shared = (encoder, infer_raw, backend)

        final_results: dict = {
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "lock_sha256": sha256_file(LOCK_PATH),
            "evidence_type": "RESERVED_REAL_TEST_SINGLE_SHOT",
            "n_calibration": len(cal_recs),
            "n_test": len(test_recs),
            "router_cal": {k: v for k, v in rt_cal.items() if k not in ("pred_categories", "top1_sims", "margins")},
            "router_test": {k: v for k, v in rt_test.items() if k not in ("pred_categories", "top1_sims", "margins")},
            "models": {},
            "norm_stats_fit_only": {},
        }

        summary_table = []
        test_scores_by_model: dict[str, np.ndarray] = {}
        cal_true_cats = [r["category"] for r in cal_recs]
        test_true_cats = [r["category"] for r in test_recs]
        test_y = np.array([int(r["label"]) for r in test_recs], dtype=np.int32)
        test_gids = [r["orig_id"] for r in test_recs]

        for m_entry in lock["models"]:
            rid = m_entry["run_id"]
            ckpt_p = Path(m_entry["ckpt_path"])
            print(f"\nEvaluating locked model {rid} on calibration + test...", flush=True)
            mb_cal = extract_maps_for_records(cal_recs, ckpt_p, namespace="real-cal-v1", shared_encoder=shared)
            mb_test = extract_maps_for_records(test_recs, ckpt_p, namespace="real-test-v1", shared_encoder=shared)

            # Fit optional normalizer strictly on clean fit records (reuses clean training cache!)
            nstats = {}
            if scoring_cfg.norm_mode != "none":
                from .cache import make_clean_cache
                from .config import ModelConfig
                from .data import load_coverage_batch
                from .models import build_trainable_model
                from .scoring import compute_level_maps

                clean_cache = make_clean_cache(
                    fv_manifest_sha,
                    backend,
                    2,
                    lambda part: infer_raw(load_dino_batch(part, 252, verify_sha=True)[0]),
                    allow_write=False,
                )
                ck_f = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                md_f = ck_f["config"]["experiment"]["model"]
                md_f = {**md_f, "head_indices": tuple(md_f["head_indices"])}
                net_f = build_trainable_model(ModelConfig(**md_f), encoder=encoder).eval()
                net_f.load_state_dict(ck_f["model"], strict=False)
                sh_l, dp_l = [], []
                with torch.no_grad():
                    for i in range(0, len(all_fit_rows), 2):
                        feats = clean_cache(all_fit_rows[i : i + 2])
                        en, de = net_f(feats)
                        ms, md = compute_level_maps(en, de)
                        sh_l.append(ms)
                        dp_l.append(md)
                fit_cov = np.stack([load_coverage_batch([r], 252)[0].numpy() for r in all_fit_rows], axis=0)
                _, f_raw = score_maps(np.concatenate(sh_l, axis=0), np.concatenate(dp_l, axis=0), fit_cov, scoring_cfg)
                nstats = fit_score_normalizer(f_raw, [r["category"] for r in all_fit_rows], scoring_cfg.norm_mode)
                final_results["norm_stats_fit_only"][rid] = nstats

            # Selected scoring rule on calibration & test
            _, cal_raw = score_maps(mb_cal["shallow"], mb_cal["deep"], mb_cal["cov"], scoring_cfg)
            from .scoring import apply_score_normalizer

            cal_scores = apply_score_normalizer(cal_raw, cal_true_cats, nstats, scoring_cfg.norm_mode)
            cal_scores_routed = apply_score_normalizer(cal_raw, rt_cal["pred_categories"], nstats, scoring_cfg.norm_mode)

            pol_routed = fit_calibration_policy(cal_scores_routed, cal_true_cats, rt_cal["pred_categories"], alpha=0.01)
            pol_oracle = fit_calibration_policy(cal_scores, cal_true_cats, cal_true_cats, alpha=0.01)

            ev_test_sel = evaluate_maps(test_recs, mb_test, scoring_cfg, normalizer_stats=nstats, compute_pixel=True, pixel_per_category=True)
            # Also evaluate baseline raw scoring (0.5/0.5, max, sigma=0, none) to isolate training vs scoring on test!
            ev_test_raw = evaluate_maps(test_recs, mb_test, base_scoring, normalizer_stats={}, compute_pixel=False)

            test_scores_routed = apply_score_normalizer(ev_test_sel["raw_scores"], rt_test["pred_categories"], nstats, scoring_cfg.norm_mode)
            dec_routed_per_prod = evaluate_policy_decisions(test_scores_routed, test_y, test_true_cats, rt_test["pred_categories"], pol_routed, use_pooled=False)
            dec_routed_pooled = evaluate_policy_decisions(test_scores_routed, test_y, test_true_cats, rt_test["pred_categories"], pol_routed, use_pooled=True)
            dec_oracle_per_prod = evaluate_policy_decisions(ev_test_sel["scores"], test_y, test_true_cats, test_true_cats, pol_oracle, use_pooled=False)
            dec_oracle_pooled = evaluate_policy_decisions(ev_test_sel["scores"], test_y, test_true_cats, test_true_cats, pol_oracle, use_pooled=True)

            # PCB missing-component diagnostic (92 VisA PCB missing tags)
            pcb_miss_idx = [i for i, r in enumerate(test_recs) if r["category"].startswith("pcb") and "missing" in r["defect_type"]]
            pcb_ok_idx = [i for i, r in enumerate(test_recs) if r["category"].startswith("pcb") and r["label"] == 0]
            from .metrics import compute_image_metrics

            pcb_miss_m = compute_image_metrics(
                np.concatenate([np.zeros(len(pcb_ok_idx), np.int32), np.ones(len(pcb_miss_idx), np.int32)]),
                np.concatenate([ev_test_sel["scores"][pcb_ok_idx], ev_test_sel["scores"][pcb_miss_idx]]),
            ) if pcb_miss_idx and pcb_ok_idx else None

            # Real test strata breakdown (tiny / small / medium)
            strata_arr = np.array([r["stratum"] for r in test_recs])
            by_stratum = {}
            for st_name in ("tiny", "small", "medium"):
                sm = (test_y == 0) | (strata_arr == st_name)
                if (test_y[sm] == 1).any():
                    by_stratum[st_name] = compute_image_metrics(test_y[sm], ev_test_sel["scores"][sm])

            test_scores_by_model[rid] = ev_test_sel["scores"]
            final_results["models"][rid] = {
                "meta": {k: v for k, v in m_entry.items() if k != "config"},
                "test_selected_scoring": _strip_arrays(ev_test_sel),
                "test_raw_baseline_scoring": _strip_arrays(ev_test_raw),
                "test_by_stratum": by_stratum,
                "test_pcb_missing": pcb_miss_m,
                "calibration_routed": pol_routed,
                "decisions_routed_per_product": dec_routed_per_prod,
                "decisions_routed_pooled_no_guarantee": dec_routed_pooled,
                "decisions_oracle_per_product": dec_oracle_per_prod,
                "decisions_oracle_pooled_no_guarantee": dec_oracle_pooled,
            }

            m = ev_test_sel["macro"]
            p = ev_test_sel["pooled_image"]
            ts = ev_test_sel["pooled_tiny_small"]
            summary_table.append(
                {
                    "run_id": rid,
                    "arch": m_entry["arch"],
                    "train_wall_s": round(m_entry["train_wall_s"], 2),
                    "raw_macro_ap": round(ev_test_raw["macro"]["img_ap"], 4),
                    "macro_img_ap": round(m["img_ap"], 4),
                    "macro_img_auroc": round(m["img_auroc"], 4),
                    "macro_f1_max": round(m["img_f1_max"], 4),
                    "pooled_auroc": round(p["auroc"], 4),
                    "pooled_ap": round(p["ap"], 4),
                    "pooled_r1fpr": round(p["recall_1fpr"], 4),
                    "pooled_r5fpr": round(p["recall_5fpr"], 4),
                    "ts_ap": round(ts["ap"], 4),
                    "ts_r1fpr": round(ts["recall_1fpr"], 4),
                    "macro_pix_auroc": round(m["pixel_auroc"], 4),
                    "macro_pix_ap": round(m["pixel_ap"], 4),
                    "macro_aupro30": round(m["aupro_30"], 4),
                    "macro_aupro05": round(m["aupro_05"], 4),
                    "routed_pp_recall": round(dec_routed_per_prod["realized_defect_recall"], 4),
                    "routed_pp_fpr": round(dec_routed_per_prod["realized_false_reject_rate"], 4),
                    "routed_pp_review": round(dec_routed_per_prod["review_rate"], 4),
                    "routed_pool_recall": round(dec_routed_pooled["realized_defect_recall"], 4),
                    "routed_pool_fpr": round(dec_routed_pooled["realized_false_reject_rate"], 4),
                    "pcb_miss_ap": round(pcb_miss_m["ap"], 4) if pcb_miss_m else None,
                }
            )

            # Save representative real test heatmaps + failures (3 TP, 3 FN lowest defects, 3 FP highest normals)
            pos_idx = sorted([i for i in range(len(test_recs)) if test_y[i] == 1], key=lambda i: ev_test_sel["scores"][i], reverse=True)
            neg_idx = sorted([i for i in range(len(test_recs)) if test_y[i] == 0], key=lambda i: ev_test_sel["scores"][i], reverse=True)
            save_heatmap_panel(
                test_recs,
                ev_test_sel["fused_18"],
                ev_test_sel["scores"],
                RESULTS_DIR / f"FINAL_TEST_{rid}_detected_and_missed.png",
                title=f"RESERVED REAL TEST {rid}: Top-3 defects (TP) & Bottom-3 defects (FN)",
                indices=pos_idx[:3] + pos_idx[-3:],
            )
            save_heatmap_panel(
                test_recs,
                ev_test_sel["fused_18"],
                ev_test_sel["scores"],
                RESULTS_DIR / f"FINAL_TEST_{rid}_top_false_alarms.png",
                title=f"RESERVED REAL TEST {rid}: Top-4 highest-scoring clean normals",
                indices=neg_idx[:4],
            )

        # Paired bootstrap comparisons vs first model (baseline A)
        base_rid = run_ids[0]
        boot = {}
        for rid in run_ids[1:]:
            boot[f"{rid}_vs_{base_rid}_pooled_ap"] = paired_bootstrap_delta(
                test_y,
                test_scores_by_model[base_rid],
                test_scores_by_model[rid],
                test_gids,
                lambda yt, sc: float(average_precision_score(yt, sc)),
                n_boot=500,
                seed=42,
            )
        final_results["paired_bootstrap_vs_first"] = boot
        write_json_atomic(RESULTS_DIR / "FINAL_TEST_RESULTS.json", final_results)
        write_comparison_csv(summary_table, RESULTS_DIR / "FINAL_TEST_SUMMARY.csv")
        write_json_atomic(
            TEST_MARKER_PATH,
            {
                "consumed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "lock_sha256": final_results["lock_sha256"],
                "models": run_ids,
                "n_test": len(test_recs),
            },
        )
        print("\n=== FINAL RESERVED TEST SUMMARY (SINGLE-SHOT) ===")
        for row in summary_table:
            print(" ", row, flush=True)
        print("Bootstrap:", json.dumps(boot, indent=2), flush=True)

        # Export OpenVINO FP32 parity check for each locked model using fixed validation images
        val_all, _ = load_known_manifests(("validation",))
        val_paths = [str(Path("work/v1") / r["image"]) for r in val_all[:6]]
        export_summary = {}
        for m_entry in lock["models"]:
            rid = m_entry["run_id"]
            print(f"Exporting & checking OpenVINO FP32 parity for {rid}...", flush=True)
            par = export_compact_dinomaly_openvino(Path(m_entry["ckpt_path"]), RESULTS_DIR / "exports" / rid, val_paths)
            export_summary[rid] = par
            print(" ", rid, par["devices"], flush=True)
        write_json_atomic(RESULTS_DIR / "FINAL_EXPORT_PARITY.json", export_summary)
        update_progress("final_test_and_export_complete", {"models": run_ids})


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train_full")
    pt.add_argument("--runs", nargs="+", required=True)
    pt.add_argument("--epochs", type=int, default=4)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--tag", default="full4")
    pt.add_argument("--skip-warm", action="store_true")
    pt.add_argument("--scoring-check", action="store_true")
    pt.add_argument("--save-heatmaps", action="store_true")

    pl = sub.add_parser("lock_and_test")
    pl.add_argument("--runs", nargs="+", required=True)
    pl.add_argument("--ckpt-name", default="best.pt")
    pl.add_argument("--w-shallow", type=float, default=0.5)
    pl.add_argument("--agg", default="max")
    pl.add_argument("--sigma", type=float, default=0.0)
    pl.add_argument("--norm-mode", default="none")

    a = p.parse_args()
    if a.cmd == "train_full":
        cmd_train_full(a)
    else:
        cmd_lock_calibrate_and_test(a)


if __name__ == "__main__":
    main()
