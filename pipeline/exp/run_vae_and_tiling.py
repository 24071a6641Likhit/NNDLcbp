"""Secondary experiments: (1) Conv-VAE compact2 vs mid126, (2) Selective overlapping 252px tiling."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..local_data import accelerate
from ..split_dino import Frozen
from .config import RESULTS_DIR, RUNS_DIR, SYNTH_DIR, ModelConfig, ScoringConfig, get_experiment_preset, read_json, write_json_atomic
from .data import load_dino_batch, load_known_manifests, make_stratified_subset, pixel_valid_mask
from .eval_runner import evaluate_maps, extract_maps_for_records, write_comparison_csv
from .metrics import compute_image_metrics
from .models import build_dinomaly_encoder, build_trainable_model
from .scoring import score_maps
from .tiling import reconstruct_synth_on_original, run_tiled_inference_image, should_trigger_tile
from .trainer import exclusive_lock, run_experiment, update_progress


def _eval_vae_on_dev(ckpt_path: Path, dev_recs: list[dict]) -> dict:
    """Evaluate Conv-VAE residual map (L1 error across RGB) on dev proxy images."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_dict = ck["config"]["experiment"]["model"]
    m_dict = {**m_dict, "head_indices": tuple(m_dict["head_indices"])}
    net = build_trainable_model(ModelConfig(**m_dict)).eval()
    net.load_state_dict(ck["model"])
    scores = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(dev_recs), 8):
            part = dev_recs[i : i + 8]
            imgs = []
            vms = []
            for r in part:
                im = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
                rgb = cv2.resize(im, (252, 252), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                imgs.append(rgb)
                vms.append(pixel_valid_mask(r, 252))
            xb = torch.from_numpy(np.stack(imgs)).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
            yb = net(xb)
            err = (xb - yb).abs().mean(dim=1).numpy()  # [B, 252, 252]
            for j in range(len(part)):
                vm = vms[j] > 0.0
                # Use max of 8x8 pooled residual (comparable patch-scale robustness vs pixel noise) & p99
                e_valid = err[j] * vm
                pool = cv2.blur(e_valid, (7, 7))
                scores.append(float((pool * vm).max()))
    elapsed = round(time.perf_counter() - t0, 2)
    y_true = np.array([int(r["label"]) for r in dev_recs], dtype=np.int32)
    sc_arr = np.array(scores, dtype=np.float64)
    cats = np.array([r["category"] for r in dev_recs])
    strata = np.array([r["stratum"] for r in dev_recs])
    per_cat = {c: compute_image_metrics(y_true[cats == c], sc_arr[cats == c]) for c in sorted(set(cats))}
    macro_ap = float(np.mean([v["ap"] for v in per_cat.values() if v["ap"] is not None]))
    macro_auc = float(np.mean([v["auroc"] for v in per_cat.values() if v["auroc"] is not None]))
    ts_m = (y_true == 0) | np.isin(strata, ["tiny", "small"])
    ts = compute_image_metrics(y_true[ts_m], sc_arr[ts_m])
    pooled = compute_image_metrics(y_true, sc_arr)
    return {
        "eval_s": elapsed,
        "macro_img_ap": round(macro_ap, 4),
        "macro_img_auroc": round(macro_auc, 4),
        "pooled_ap": round(pooled["ap"], 4),
        "pooled_r5fpr": round(pooled["recall_5fpr"], 4),
        "ts_ap": round(ts["ap"], 4),
        "ts_r5fpr": round(ts["recall_5fpr"], 4),
        "per_category": per_cat,
    }


def run_vae_comparison(fit_subset: int = 1200, epochs: int = 12, seed: int = 42) -> None:
    all_rows, _ = load_known_manifests(("fit", "validation"))
    fit_sub = make_stratified_subset(all_rows, "fit", fit_subset, seed=seed)
    val_all = [r for r in all_rows if r["role"] == "validation"]
    synth = read_json(SYNTH_DIR / "manifest.json")
    dev_recs = [r for r in synth["records"] if r["group"] == "dev" and r["survived_252"]]

    results = []
    for pid in ("vae_compact2", "vae_mid126"):
        cfg = get_experiment_preset(pid)
        rid = f"vae_cmp_{pid}_n{fit_subset}_e{epochs}_s{seed}"
        st_p = RUNS_DIR / rid / "status.json"
        if st_p.exists() and read_json(st_p)["status"] == "complete":
            st = read_json(st_p)
        else:
            st = run_experiment(
                cfg,
                run_id=rid,
                fit_subset_ids_override=fit_sub,
                val_subset_ids_override=val_all,
                epochs_override=epochs,
                save_all_epochs=False,
                resume=(RUNS_DIR / rid / "last.pt").exists(),
            )
        ev = _eval_vae_on_dev(RUNS_DIR / rid / "best.pt", dev_recs)
        results.append(
            {
                "preset": pid,
                "run_id": rid,
                "params": st["config"]["trainable_params"],
                "fit_n": fit_subset,
                "epochs": epochs,
                "wall_s": round(st["wall_s"], 2),
                "clean_val_loss": round(st["history"][-1]["validation"], 4),
                **{k: ev[k] for k in ("eval_s", "macro_img_ap", "macro_img_auroc", "pooled_ap", "pooled_r5fpr", "ts_ap", "ts_r5fpr")},
            }
        )
        write_json_atomic(RESULTS_DIR / f"{rid}_dev_eval.json", ev)

    ratio = results[1]["wall_s"] / max(results[0]["wall_s"], 1e-6)
    results[0]["ratio_vs_compact2"] = 1.0
    results[1]["ratio_vs_compact2"] = round(ratio, 3)
    write_json_atomic(RESULTS_DIR / "vae_secondary_comparison.json", results)
    write_comparison_csv(results, RESULTS_DIR / "vae_secondary_comparison.csv")
    print("VAE secondary comparison:", json.dumps(results, indent=2), flush=True)


def run_tiling_experiment(ckpt_path: Path, max_per_cat: int = 8) -> None:
    """Compare whole-image 252px vs overlapping 504->252 tiles on high-res PCB/MVTec dev pairs.

    Uses paired dev images (clean + tiny/small defects, including LOW-SCORING cases!).
    Never touches clean cache.
    """
    all_rows, _ = load_known_manifests(("fit", "validation"))
    raw_by_id = {r["id"]: r for r in all_rows}
    synth = read_json(SYNTH_DIR / "manifest.json")
    # Pick high-res categories (VisA PCBs + MVTec cable/screw/transistor) from dev group
    target_cats = ("pcb1", "pcb2", "pcb3", "pcb4", "cable", "screw", "transistor")
    chosen = []
    for c in target_cats:
        clean_c = [r for r in synth["records"] if r["group"] == "dev" and r["category"] == c and r["label"] == 0][:max_per_cat]
        orig_ids = {r["orig_id"] for r in clean_c}
        pos_c = [r for r in synth["records"] if r["group"] == "dev" and r["category"] == c and r["label"] == 1 and r["orig_id"] in orig_ids and r["survived_252"]]
        chosen.extend(clean_c + pos_c)

    print(f"Tiling experiment on {len(chosen)} paired high-res dev images across {target_cats}", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_dict = ck["config"]["experiment"]["model"]
    m_dict = {**m_dict, "head_indices": tuple(m_dict["head_indices"])}
    encoder = build_dinomaly_encoder()
    sample_x, _ = load_dino_batch(all_rows[:2], 252)
    infer_raw, backend = accelerate(Frozen(encoder).eval(), sample_x, "auto")
    net = build_trainable_model(ModelConfig(**m_dict), encoder=encoder).eval()
    net.load_state_dict(ck["model"], strict=False)

    # First run whole-image 252px (no cache)
    mb_whole = extract_maps_for_records(
        chosen, ckpt_path, namespace="tiling-probe", shared_encoder=(encoder, infer_raw, backend), use_eval_cache=False
    )
    sc_cfg = ScoringConfig(level_weights=(0.5, 0.5), agg="max", smooth_sigma=0.0)
    _, whole_scores = score_maps(mb_whole["shallow"], mb_whole["deep"], mb_whole["cov"], sc_cfg)

    # Now run overlapping tiled inference on EVERY selected image (including low-scoring!)
    tiled_scores = []
    tile_counts = []
    tile_times_ms = []
    for r in chosen:
        src = raw_by_id[r["orig_id"]]
        synth_canvas = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
        orig_res = reconstruct_synth_on_original(src["raw"], synth_canvas, r["box"], r["target"])
        t0 = time.perf_counter()
        _, t_score, n_tiles = run_tiled_inference_image(
            orig_res, net, infer_raw, tile_crop=504, overlap=0.25, level_weights=(0.5, 0.5)
        )
        tile_times_ms.append((time.perf_counter() - t0) * 1000.0)
        tiled_scores.append(t_score)
        tile_counts.append(n_tiles)

    y_true = np.array([int(r["label"]) for r in chosen], dtype=np.int32)
    strata = np.array([r["stratum"] for r in chosen])
    ws = whole_scores
    ts = np.array(tiled_scores, dtype=np.float64)
    # Selective trigger: resolution >= 900 AND whole_score inside borderline band [p50_clean, p95_pos] (computed label-free using fixed quantile of whole_scores)
    q35, q85 = np.percentile(ws, [35.0, 85.0])
    sel_scores = ws.copy()
    triggered = 0
    for i, r in enumerate(chosen):
        src = raw_by_id[r["orig_id"]]
        if should_trigger_tile(src["width"], src["height"], float(ws[i]), min_res=900, score_band=(float(q35), float(q85))):
            sel_scores[i] = max(ws[i], ts[i])
            triggered += 1

    m_whole = compute_image_metrics(y_true, ws)
    m_tiled = compute_image_metrics(y_true, ts)
    m_sel = compute_image_metrics(y_true, sel_scores)
    ts_mask = (y_true == 0) | np.isin(strata, ["tiny", "small"])
    out = {
        "ckpt_path": str(ckpt_path),
        "n_images": len(chosen),
        "n_pos": int(y_true.sum()),
        "n_neg": int((y_true == 0).sum()),
        "mean_tiles_per_img": round(float(np.mean(tile_counts)), 2),
        "tile_p50_ms": round(float(np.median(tile_times_ms)), 1),
        "tile_p95_ms": round(float(np.percentile(tile_times_ms, 95)), 1),
        "selective_triggered": triggered,
        "selective_band_q35_q85": [round(float(q35), 4), round(float(q85), 4)],
        "whole_252": m_whole,
        "tiled_always_504to252": m_tiled,
        "selective_max_fusion": m_sel,
        "tiny_small_whole": compute_image_metrics(y_true[ts_mask], ws[ts_mask]),
        "tiny_small_tiled": compute_image_metrics(y_true[ts_mask], ts[ts_mask]),
        "tiny_small_selective": compute_image_metrics(y_true[ts_mask], sel_scores[ts_mask]),
    }
    write_json_atomic(RESULTS_DIR / "tiling_secondary_comparison.json", out)
    print("Tiling secondary comparison:", json.dumps(out, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["vae", "tiling", "both"])
    p.add_argument("--vae-fit", type=int, default=1200)
    p.add_argument("--vae-epochs", type=int, default=12)
    p.add_argument("--ckpt")
    p.add_argument("--max-per-cat", type=int, default=6)
    a = p.parse_args()
    with exclusive_lock():
        if a.mode in ("vae", "both"):
            run_vae_comparison(a.vae_fit, a.vae_epochs)
        if a.mode in ("tiling", "both"):
            if not a.ckpt:
                raise ValueError("--ckpt required for tiling")
            run_tiling_experiment(Path(a.ckpt), a.max_per_cat)
        update_progress(f"secondary_{a.mode}_complete")


if __name__ == "__main__":
    main()
