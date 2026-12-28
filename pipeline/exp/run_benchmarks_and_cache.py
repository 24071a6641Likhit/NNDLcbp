"""Phase 2: Verify FP32 cache, numerical parity (cached vs uncached & tail batch), and matched short timing trials."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import torch

from ..local_data import accelerate
from ..split_dino import Frozen
from .cache import clean_cache_key, make_clean_cache, verify_cache_directory
from .config import LOCAL_DIR, RESULTS_DIR, ExperimentConfig, get_experiment_preset, write_json_atomic
from .data import load_dino_batch, load_known_manifests, make_stratified_subset
from .eval_runner import write_comparison_csv
from .models import build_dinomaly_encoder
from .trainer import exclusive_lock, run_experiment, update_progress


def verify_encoder_and_cache_parity(encoder, infer_raw, backend: str, fit_rows: list[dict], manifest_sha: str) -> dict:
    """Verify:
    1) GPU vs PyTorch CPU FP32 feature error (batch=2)
    2) Padded tail batch (n=1) vs full batch (n=2) feature consistency
    3) Cached vs uncached feature tensor exact equality (0.0 diff)
    """
    sample2, _ = load_dino_batch(fit_rows[:2], 252, verify_sha=True)
    sample1, _ = load_dino_batch(fit_rows[:1], 252, verify_sha=True)
    frozen = Frozen(encoder).eval()
    with torch.no_grad():
        cpu_ref = frozen(sample2)
    out2 = infer_raw(sample2)
    out1 = infer_raw(sample1)
    rel_err_cpu = float((cpu_ref - out2).norm() / cpu_ref.norm().clamp_min(1e-9))
    max_abs_cpu = float((cpu_ref - out2).abs().max())
    tail_diff = float((out2[:, :1] - out1).abs().max())

    # Cache round-trip exactness in temp dir
    with tempfile.TemporaryDirectory() as tmp:
        from .cache import TimedFrozenCache

        tc = TimedFrozenCache(Path(tmp), "parity_key", lambda part: infer_raw(load_dino_batch(part, 252)[0]))
        f_miss = tc(fit_rows[:2])
        f_hit = tc(fit_rows[:2])
        cache_diff = float((f_miss - f_hit).abs().max())

    return {
        "backend": backend,
        "rel_err_vs_cpu_fp32": rel_err_cpu,
        "max_abs_err_vs_cpu_fp32": max_abs_cpu,
        "tail_batch_n1_vs_n2_max_abs": tail_diff,
        "cache_miss_vs_hit_max_abs": cache_diff,
        "clean_cache_key": clean_cache_key(manifest_sha, backend, 2),
    }


def main() -> None:
    with exclusive_lock():
        all_rows, manifest_sha = load_known_manifests(("fit", "validation"))
        fit_rows = [r for r in all_rows if r["role"] == "fit"]
        val_rows = [r for r in all_rows if r["role"] == "validation"]

        # Exact historical 152 fit / 19 val subset (8 and 1 per category)
        def old_subset(pool, n_per_cat):
            res = []
            for c in sorted({r["category"] for r in pool}):
                res.extend([r for r in pool if r["category"] == c][:n_per_cat])
            return res

        fit152 = old_subset(fit_rows, 8)
        val19 = old_subset(val_rows, 1)

        torch.set_num_threads(6)
        encoder = build_dinomaly_encoder()
        sample_x, _ = load_dino_batch(fit152[:2], 252, verify_sha=True)
        infer_raw, backend = accelerate(Frozen(encoder).eval(), sample_x, "auto")
        shared = (encoder, infer_raw, backend)

        parity = verify_encoder_and_cache_parity(encoder, infer_raw, backend, fit152, manifest_sha)
        print("Encoder/cache parity:", json.dumps(parity, indent=2), flush=True)
        write_json_atomic(RESULTS_DIR / "encoder_cache_parity.json", parity)

        # Warm the 152+19 subset cache first (explicit cold pass measurement)
        cache_warm = make_clean_cache(
            manifest_sha,
            backend,
            2,
            lambda part: infer_raw(load_dino_batch(part, 252, verify_sha=True)[0]),
            allow_write=True,
        )
        t_cold = time.perf_counter()
        for rows_g in (fit152, val19):
            for i in range(0, len(rows_g), 2):
                cache_warm(rows_g[i : i + 2])
        cold171_s = round(time.perf_counter() - t_cold, 3)
        cold171_stats = cache_warm.stats()
        print("152+19 cache prep:", cold171_s, "s", cold171_stats, flush=True)

        # Verify cached vs uncached 1-epoch training loss parity on A (152/19)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_a = get_experiment_preset("A")
            s_cached = run_experiment(
                cfg_a,
                run_id="A_chk_cached",
                out_root=Path(tmp),
                fit_subset_ids_override=fit152,
                val_subset_ids_override=val19,
                epochs_override=1,
                use_cache_override=True,
                save_all_epochs=False,
                shared_encoder=shared,
            )
            s_uncached = run_experiment(
                cfg_a,
                run_id="A_chk_uncached",
                out_root=Path(tmp),
                fit_subset_ids_override=fit152,
                val_subset_ids_override=val19,
                epochs_override=1,
                use_cache_override=False,
                save_all_epochs=False,
                shared_encoder=shared,
            )
            cached_vs_uncached = {
                "cached_fit": s_cached["history"][-1]["fit"],
                "uncached_fit": s_uncached["history"][-1]["fit"],
                "cached_val": s_cached["history"][-1]["validation"],
                "uncached_val": s_uncached["history"][-1]["validation"],
                "fit_abs_diff": abs(s_cached["history"][-1]["fit"] - s_uncached["history"][-1]["fit"]),
                "val_abs_diff": abs(s_cached["history"][-1]["validation"] - s_uncached["history"][-1]["validation"]),
                "cached_wall_s": s_cached["wall_s"],
                "uncached_wall_s": s_uncached["wall_s"],
            }
        print("Cached vs uncached A (152/19):", json.dumps(cached_vs_uncached, indent=2), flush=True)
        write_json_atomic(RESULTS_DIR / "cached_vs_uncached_A.json", cached_vs_uncached)

        # Matched reversed-order timing trials on warm cache (152 fit / 19 val, 1 epoch, 2 repeats each)
        presets = ["A", "B", "C", "D", "E", "E_3x96", "E_2x128", "E_4x160"]
        order = presets + list(reversed(presets))
        timing_records = []
        with tempfile.TemporaryDirectory() as tmp:
            for rep_i, pid in enumerate(order):
                cfg = get_experiment_preset(pid)
                st = run_experiment(
                    cfg,
                    run_id=f"{pid}_r{rep_i}",
                    out_root=Path(tmp),
                    fit_subset_ids_override=fit152,
                    val_subset_ids_override=val19,
                    epochs_override=1,
                    use_cache_override=True,
                    allow_cache_write=False,
                    save_all_epochs=False,
                    shared_encoder=shared,
                )
                cs = st["cache_stats"]
                timing_records.append(
                    {
                        "preset": pid,
                        "arch": cfg.model.arch,
                        "params": st["config"]["trainable_params"],
                        "rep_idx": rep_i,
                        "wall_s": st["wall_s"],
                        "train_s": st["train_s"],
                        "val_s": st["val_s"],
                        "ckpt_s": st["ckpt_s"],
                        "cache_read_s": cs["read_s"],
                        "cache_hits": cs["hits"],
                        "cache_misses": cs["misses"],
                        "val_loss": st["history"][-1]["validation"],
                        "peak_rss_mb": st["peak_rss_mb"],
                    }
                )

        # Aggregate means and ratios vs A
        by_p: dict[str, list[dict]] = {}
        for rec in timing_records:
            by_p.setdefault(rec["preset"], []).append(rec)
        a_mean = sum(r["wall_s"] for r in by_p["A"]) / len(by_p["A"])
        summary_rows = []
        for pid in presets:
            rs = by_p[pid]
            mw = sum(r["wall_s"] for r in rs) / len(rs)
            mt = sum(r["train_s"] for r in rs) / len(rs)
            mv = sum(r["val_s"] for r in rs) / len(rs)
            mc = sum(r["cache_read_s"] for r in rs) / len(rs)
            mk = sum(r["ckpt_s"] for r in rs) / len(rs)
            ml = sum(r["val_loss"] for r in rs) / len(rs)
            summary_rows.append(
                {
                    "preset": pid,
                    "arch": rs[0]["arch"],
                    "params": rs[0]["params"],
                    "mean_wall_s": round(mw, 3),
                    "ratio_vs_A": round(mw / a_mean, 3),
                    "mean_train_s": round(mt, 3),
                    "mean_val_s": round(mv, 3),
                    "mean_cache_read_s": round(mc, 3),
                    "mean_ckpt_s": round(mk, 3),
                    "mean_val_loss": round(ml, 4),
                    "max_rss_mb": round(max(r["peak_rss_mb"] for r in rs), 1),
                }
            )
        write_json_atomic(
            RESULTS_DIR / "short_timing_dino_warm.json",
            {
                "note": "152 fit / 19 val, 1 epoch, reversed order, warm FP32 cache, Iris Xe encoder (shared). Correctness & short timing only.",
                "cold_171_cache_s": cold171_s,
                "cold_171_cache_stats": cold171_stats,
                "summary": summary_rows,
                "raw": timing_records,
            },
        )
        write_comparison_csv(summary_rows, RESULTS_DIR / "short_timing_dino_warm.csv")
        print("Short warm timing summary (Dinomaly):")
        for sr in summary_rows:
            print(" ", sr, flush=True)

        # Short reversed-order VAE timing trials (152 fit / 19 val, 1 epoch, 2 repeats each)
        vae_order = ["vae_compact2", "vae_mid126", "vae_mid126", "vae_compact2"]
        vae_records = []
        with tempfile.TemporaryDirectory() as tmp:
            for rep_i, pid in enumerate(vae_order):
                cfg = get_experiment_preset(pid)
                st = run_experiment(
                    cfg,
                    run_id=f"{pid}_r{rep_i}",
                    out_root=Path(tmp),
                    fit_subset_ids_override=fit152,
                    val_subset_ids_override=val19,
                    epochs_override=1,
                    save_all_epochs=False,
                )
                vae_records.append(
                    {
                        "preset": pid,
                        "params": st["config"]["trainable_params"],
                        "wall_s": st["wall_s"],
                        "train_s": st["train_s"],
                        "val_s": st["val_s"],
                        "val_loss": st["history"][-1]["validation"],
                        "peak_rss_mb": st["peak_rss_mb"],
                    }
                )
        vc_mean = sum(r["wall_s"] for r in vae_records if r["preset"] == "vae_compact2") / 2.0
        vm_mean = sum(r["wall_s"] for r in vae_records if r["preset"] == "vae_mid126") / 2.0
        vae_summary = {
            "vae_compact2_mean_wall_s": round(vc_mean, 3),
            "vae_mid126_mean_wall_s": round(vm_mean, 3),
            "mid_vs_compact_ratio": round(vm_mean / vc_mean, 3),
            "raw": vae_records,
        }
        write_json_atomic(RESULTS_DIR / "short_timing_vae.json", vae_summary)
        print("Short VAE timing:", json.dumps(vae_summary, indent=2), flush=True)

        update_progress("short_benchmarks_complete", {"backend": backend, "a_152_mean_wall_s": round(a_mean, 3)})


if __name__ == "__main__":
    main()
