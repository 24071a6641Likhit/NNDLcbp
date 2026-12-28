"""Phase 3: Populate clean FP32 cache for screening/full fit, run A-E stratified screening & scoring sweep."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..local_data import accelerate
from ..split_dino import Frozen
from .cache import make_clean_cache
from .config import (
    RESULTS_DIR,
    RUNS_DIR,
    SYNTH_DIR,
    ExperimentConfig,
    ScoringConfig,
    get_experiment_preset,
    read_json,
    write_json_atomic,
)
from .data import load_dino_batch, load_known_manifests, make_stratified_subset
from .eval_runner import evaluate_maps, extract_maps_for_records, save_heatmap_panel, write_comparison_csv
from .metrics import paired_bootstrap_delta
from .models import build_dinomaly_encoder
from .trainer import exclusive_lock, run_experiment, update_progress


def warm_clean_cache(rows: list[dict], manifest_sha: str, backend: str, infer_raw) -> dict:
    """Ensure all `rows` have valid SHA-verified FP32 frozen features in the clean cache."""
    cache = make_clean_cache(
        manifest_sha,
        backend,
        2,
        lambda part: infer_raw(load_dino_batch(part, 252, verify_sha=True)[0]),
        allow_write=True,
    )
    t0 = time.perf_counter()
    for i in range(0, len(rows), 2):
        cache(rows[i : i + 2])
    wall = round(time.perf_counter() - t0, 3)
    return {"wall_s": wall, **cache.stats()}


def summarize_eval(ev: dict, run_summary: dict, a_macro_ap: float | None = None, a_wall: float | None = None) -> dict:
    m = ev["macro"]
    p = ev["pooled_image"]
    ts = ev["pooled_tiny_small"]
    cs = run_summary.get("cache_stats") or {}
    return {
        "run_id": run_summary["config"]["run_id"],
        "preset": run_summary["config"]["experiment"]["exp_id"],
        "arch": run_summary["config"]["experiment"]["model"]["arch"],
        "params": run_summary["config"]["trainable_params"],
        "fit_n": run_summary["config"]["fit_count"],
        "epochs": run_summary["config"]["epochs_effective"],
        "wall_s": round(run_summary["wall_s"], 2),
        "ratio_vs_A": round(run_summary["wall_s"] / a_wall, 3) if a_wall else 1.0,
        "train_s": round(run_summary["train_s"], 2),
        "val_s": round(run_summary["val_s"], 2),
        "cache_hits": cs.get("hits", 0),
        "cache_misses": cs.get("misses", 0),
        "peak_rss_mb": round(run_summary["peak_rss_mb"], 1),
        "clean_val_loss": round(run_summary["history"][-1]["validation"], 4),
        "macro_img_ap": round(m["img_ap"], 4) if m["img_ap"] is not None else None,
        "delta_macro_ap": round(m["img_ap"] - a_macro_ap, 4) if (a_macro_ap is not None and m["img_ap"] is not None) else 0.0,
        "macro_img_auroc": round(m["img_auroc"], 4) if m["img_auroc"] is not None else None,
        "macro_f1_max": round(m["img_f1_max"], 4) if m["img_f1_max"] is not None else None,
        "pooled_r1fpr": round(p["recall_1fpr"], 4) if p["recall_1fpr"] is not None else None,
        "pooled_r5fpr": round(p["recall_5fpr"], 4) if p["recall_5fpr"] is not None else None,
        "ts_ap": round(ts["ap"], 4) if ts["ap"] is not None else None,
        "ts_r1fpr": round(ts["recall_1fpr"], 4) if ts["recall_1fpr"] is not None else None,
        "ts_r5fpr": round(ts["recall_5fpr"], 4) if ts["recall_5fpr"] is not None else None,
        "macro_pix_auroc": round(m["pixel_auroc"], 4) if m["pixel_auroc"] is not None else None,
        "macro_pix_ap": round(m["pixel_ap"], 4) if m["pixel_ap"] is not None else None,
        "macro_aupro30": round(m["aupro_30"], 4) if m["aupro_30"] is not None else None,
        "macro_aupro05": round(m["aupro_05"], 4) if m["aupro_05"] is not None else None,
    }


def _strip_arrays(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k not in ("raw_scores", "scores", "fused_18")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--presets", nargs="+", default=["A", "B", "C", "D", "E"])
    p.add_argument("--fit-subset", type=int, default=1200)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="screen1200")
    p.add_argument("--scoring-sweep-on", default="A")
    p.add_argument("--skip-cache-warm", action="store_true")
    p.add_argument("--warm-all-fit-val", action="store_true")
    a = p.parse_args()

    with exclusive_lock():
        torch.set_num_threads(6)
        all_rows, manifest_sha = load_known_manifests(("fit", "validation"))
        fit_sub = make_stratified_subset(all_rows, "fit", a.fit_subset, seed=a.seed)
        val_all = [r for r in all_rows if r["role"] == "validation"]
        synth = read_json(SYNTH_DIR / "manifest.json")
        dev_recs = [r for r in synth["records"] if r["group"] == "dev" and r["survived_252"]]
        print(f"Loaded {len(dev_recs)} surviving dev proxy records (clean+defective)", flush=True)

        encoder = build_dinomaly_encoder()
        sample_x, _ = load_dino_batch(fit_sub[:2], 252, verify_sha=True)
        infer_raw, backend = accelerate(Frozen(encoder).eval(), sample_x, "auto")
        shared = (encoder, infer_raw, backend)

        if not a.skip_cache_warm:
            warm_rows = (
                [r for r in all_rows if r["role"] in ("fit", "validation")]
                if a.warm_all_fit_val
                else (fit_sub + val_all)
            )
            print(f"Warming clean FP32 cache for {len(warm_rows)} images...", flush=True)
            cw = warm_clean_cache(warm_rows, manifest_sha, backend, infer_raw)
            print("Clean cache warm result:", json.dumps(cw, indent=2), flush=True)
            write_json_atomic(RESULTS_DIR / f"cache_warm_{a.tag}.json", cw)

        base_scoring = ScoringConfig(level_weights=(0.5, 0.5), agg="max", smooth_sigma=0.0, min_valid_cov=0.0, norm_mode="none")
        table_rows = []
        raw_evals: dict[str, dict] = {}
        maps_cache: dict[str, dict] = {}
        summaries: dict[str, dict] = {}

        # Run or load each preset
        for pid in a.presets:
            cfg = get_experiment_preset(pid)
            cfg = ExperimentConfig(**{**cfg.__dict__, "seed": a.seed})
            rid = f"{a.tag}_{pid}_s{a.seed}"
            status_p = RUNS_DIR / rid / "status.json"
            if status_p.exists() and read_json(status_p)["status"] == "complete":
                print(f"Reusing completed run {rid}", flush=True)
                st = read_json(status_p)
            else:
                st = run_experiment(
                    cfg,
                    run_id=rid,
                    fit_subset_ids_override=fit_sub,
                    val_subset_ids_override=val_all,
                    epochs_override=a.epochs,
                    use_cache_override=True,
                    allow_cache_write=True,
                    save_all_epochs=True,
                    resume=(RUNS_DIR / rid / "last.pt").exists(),
                    shared_encoder=shared,
                )
            summaries[pid] = st
            ckpt = RUNS_DIR / rid / "best.pt"
            mb = extract_maps_for_records(dev_recs, ckpt, namespace="synth-dev-v1", shared_encoder=shared)
            maps_cache[pid] = mb
            ev = evaluate_maps(dev_recs, mb, base_scoring, compute_pixel=True, pixel_per_category=True)
            raw_evals[pid] = ev
            write_json_atomic(RESULTS_DIR / f"{rid}_dev_eval.json", _strip_arrays(ev))

        # Build comparison table vs A (or first preset if A absent)
        ref_id = "A" if "A" in summaries else a.presets[0]
        # If A was run previously in same tag, load its summary/eval for delta comparison
        ref_ap = raw_evals[ref_id]["macro"]["img_ap"]
        ref_wall = summaries[ref_id]["wall_s"]
        if ref_id != "A":
            a_status = RUNS_DIR / f"{a.tag}_A_s{a.seed}" / "status.json"
            a_eval_p = RESULTS_DIR / f"{a.tag}_A_s{a.seed}_dev_eval.json"
            if a_status.exists() and a_eval_p.exists():
                ref_wall = read_json(a_status)["wall_s"]
                ref_ap = read_json(a_eval_p)["macro"]["img_ap"]

        for pid in a.presets:
            row = summarize_eval(raw_evals[pid], summaries[pid], ref_ap, ref_wall)
            table_rows.append(row)

        write_json_atomic(RESULTS_DIR / f"{a.tag}_comparison.json", table_rows)
        write_comparison_csv(table_rows, RESULTS_DIR / f"{a.tag}_comparison.csv")
        print(f"\n=== {a.tag} Dev Proxy Comparison (scoring: 0.5/0.5, max, sigma=0) ===")
        for r in table_rows:
            print(
                f"  {r['preset']:<13} arch={r['arch']:<6} wall={r['wall_s']:>6.1f}s ({r['ratio_vs_A']:.2f}x) "
                f"val_loss={r['clean_val_loss']:.4f} mAP={r['macro_img_ap']:.4f} ({r['delta_macro_ap']:+.4f}) "
                f"mAUC={r['macro_img_auroc']:.4f} tsR5={r['ts_r5fpr']:.4f} AUPRO30={r['macro_aupro30']:.4f}",
                flush=True,
            )

        # Paired bootstrap deltas vs A on pooled AP & tiny/small AP
        if "A" in raw_evals:
            from sklearn.metrics import average_precision_score

            y = np.array([int(r["label"]) for r in dev_recs], dtype=np.int32)
            gids = [r["orig_id"] for r in dev_recs]
            boot = {}
            for pid in a.presets:
                if pid == "A":
                    continue
                boot[f"{pid}_vs_A_pooled_ap"] = paired_bootstrap_delta(
                    y,
                    raw_evals["A"]["scores"],
                    raw_evals[pid]["scores"],
                    gids,
                    lambda yt, sc: float(average_precision_score(yt, sc)),
                    n_boot=400,
                    seed=42,
                )
            write_json_atomic(RESULTS_DIR / f"{a.tag}_bootstrap.json", boot)

        # Per-category deltas vs A
        if "A" in raw_evals:
            pc_rows = []
            cats = sorted(raw_evals["A"]["per_category"])
            for c in cats:
                rec = {"category": c, "A_ap": round(raw_evals["A"]["per_category"][c]["ap"], 4)}
                for pid in a.presets:
                    if pid != "A":
                        ap_p = raw_evals[pid]["per_category"][c]["ap"]
                        rec[f"{pid}_ap"] = round(ap_p, 4)
                        rec[f"{pid}_dAP"] = round(ap_p - raw_evals["A"]["per_category"][c]["ap"], 4)
                pc_rows.append(rec)
            write_comparison_csv(pc_rows, RESULTS_DIR / f"{a.tag}_per_category_ap.csv")

        # Scoring-only sweep on specified model (default A) — zero retraining!
        if a.scoring_sweep_on in maps_cache:
            target_mb = maps_cache[a.scoring_sweep_on]
            sweep_rows = []
            for lw in ((0.5, 0.5), (0.65, 0.35)):
                for agg in ("max", "top3", "top5", "top2pct"):
                    for sigma in (0.0, 0.6, 1.0):
                        sc = ScoringConfig(level_weights=lw, agg=agg, smooth_sigma=sigma, min_valid_cov=0.0, norm_mode="none")
                        ev_s = evaluate_maps(dev_recs, target_mb, sc, compute_pixel=False)
                        sweep_rows.append(
                            {
                                "model": a.scoring_sweep_on,
                                "w_shallow": lw[0],
                                "w_deep": lw[1],
                                "agg": agg,
                                "sigma": sigma,
                                "macro_img_ap": round(ev_s["macro"]["img_ap"], 4),
                                "macro_img_auroc": round(ev_s["macro"]["img_auroc"], 4),
                                "pooled_ap": round(ev_s["pooled_image"]["ap"], 4),
                                "pooled_r1fpr": round(ev_s["pooled_image"]["recall_1fpr"], 4),
                                "pooled_r5fpr": round(ev_s["pooled_image"]["recall_5fpr"], 4),
                                "ts_ap": round(ev_s["pooled_tiny_small"]["ap"], 4),
                                "ts_r5fpr": round(ev_s["pooled_tiny_small"]["recall_5fpr"], 4),
                            }
                        )
            sweep_rows.sort(key=lambda x: x["macro_img_ap"], reverse=True)
            write_json_atomic(RESULTS_DIR / f"{a.tag}_scoring_sweep_{a.scoring_sweep_on}.json", sweep_rows)
            write_comparison_csv(sweep_rows, RESULTS_DIR / f"{a.tag}_scoring_sweep_{a.scoring_sweep_on}.csv")
            print(f"\nTop 5 scoring rules on {a.scoring_sweep_on}:")
            for sr in sweep_rows[:5]:
                print(" ", sr, flush=True)

            # Save representative heatmap panel for baseline A (3 detected + 2 missed tiny/small)
            ev_ref = raw_evals[a.scoring_sweep_on]
            pos_idx = [i for i, r in enumerate(dev_recs) if r["label"] == 1]
            pos_idx_sorted = sorted(pos_idx, key=lambda i: ev_ref["scores"][i], reverse=True)
            chosen = pos_idx_sorted[:3] + pos_idx_sorted[-3:]
            save_heatmap_panel(
                dev_recs,
                ev_ref["fused_18"],
                ev_ref["scores"],
                RESULTS_DIR / f"{a.tag}_{a.scoring_sweep_on}_dev_heatmaps.png",
                title=f"{a.tag} {a.scoring_sweep_on} (dev proxy — NOT real defects): 3 highest & 3 lowest scoring defects",
                indices=chosen,
            )

        update_progress(f"screening_complete_{a.tag}", {"presets": a.presets, "backend": backend})


if __name__ == "__main__":
    main()
