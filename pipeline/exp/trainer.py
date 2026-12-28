"""Resumable single-job experiment trainer for Dinomaly (A-E+) and Conv-VAE profiles."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psutil
import torch
from torch import nn

from ..compact import sparse_ssim_loss
from ..local_data import accelerate
from ..split_dino import Frozen
from ..train import reconstruction
from .cache import make_clean_cache
from .config import (
    EXP_ROOT,
    PAUSE_PATHS,
    PROGRESS_PATH,
    RUNS_DIR,
    WORKER_LOCK_PATH,
    ExperimentConfig,
    code_fingerprint,
    get_experiment_preset,
    read_json,
    sha256_bytes,
    write_json_atomic,
)
from .data import (
    compute_image_weights,
    epoch_indices_and_stats,
    load_coverage_batch,
    load_dino_batch,
    load_known_manifests,
    load_vae_batch,
    make_stratified_subset,
    stream_batches,
)
from .losses import compute_dinomaly_loss
from .models import build_dinomaly_encoder, build_trainable_model, count_trainable_params


@contextmanager
def exclusive_lock():
    WORKER_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with WORKER_LOCK_PATH.open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass


def _pause_requested() -> Path | None:
    for p in PAUSE_PATHS:
        if p.exists():
            return p
    return None


def _save_torch_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def _power_status() -> dict:
    try:
        bat = psutil.sensors_battery()
        if bat is None:
            return {"ac_plugged": None, "percent": None}
        return {"ac_plugged": bool(bat.power_plugged), "percent": float(bat.percent)}
    except Exception:
        return {"ac_plugged": None, "percent": None}


def update_progress(event: str, details: dict | None = None) -> None:
    cur = read_json(PROGRESS_PATH) if PROGRESS_PATH.exists() else {"events": []}
    cur["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    cur["last_event"] = event
    if details:
        cur.setdefault("events", []).append({"ts": cur["updated"], "event": event, **details})
        cur["events"] = cur["events"][-100:]
    write_json_atomic(PROGRESS_PATH, cur)


def run_experiment(
    cfg: ExperimentConfig,
    *,
    run_id: str | None = None,
    out_root: Path = RUNS_DIR,
    fit_subset: int | None = None,
    val_subset: int | None = None,
    fit_subset_ids_override: list[dict] | None = None,
    val_subset_ids_override: list[dict] | None = None,
    epochs_override: int | None = None,
    use_cache_override: bool | None = None,
    allow_cache_write: bool = True,
    save_all_epochs: bool = True,
    resume: bool = False,
    max_new_steps: int | None = None,
    shared_encoder: tuple[nn.Module, object, str] | None = None,
) -> dict:
    """Run or resume one isolated experiment under `out_root / run_id`."""
    t_wall_start = time.perf_counter()
    t_setup_start = t_wall_start
    peak_rss = _rss_mb()

    is_vae = cfg.model.family == "vae"
    epochs = epochs_override if epochs_override is not None else cfg.epochs
    use_cache = (use_cache_override if use_cache_override is not None else cfg.use_cache) and (not is_vae)
    if not is_vae and not (1 <= cfg.batch <= 4):
        raise ValueError(f"Dinomaly batch must be 1..4 on this laptop, got {cfg.batch}")
    if is_vae and cfg.device == "gpu":
        raise ValueError("VAE uses CPU autograd; GPU encoding applies to Dinomaly only.")

    rid = run_id or f"{cfg.exp_id}_s{cfg.seed}" + (f"_n{fit_subset}" if fit_subset else "_full")
    out_dir = out_root / rid
    last_path = out_dir / "last.pt"
    status_path = out_dir / "status.json"

    if status_path.exists() and not resume:
        existing = read_json(status_path)
        if existing.get("status") == "complete":
            raise FileExistsError(f"Run {rid} is already complete at {out_dir}; refusing overwrite.")
    if last_path.exists() and not resume:
        raise FileExistsError(f"Checkpoint {last_path} exists; pass resume=True with identical settings.")
    if resume and not last_path.exists():
        raise FileNotFoundError(f"No checkpoint found to resume at {last_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)

    # Load strictly fit + validation rows only
    all_rows, manifest_sha = load_known_manifests(("fit", "validation"))
    if fit_subset_ids_override is not None:
        fit_rows = list(fit_subset_ids_override)
    elif fit_subset:
        fit_rows = make_stratified_subset(all_rows, "fit", fit_subset, seed=cfg.seed)
    else:
        fit_rows = [r for r in all_rows if r["role"] == "fit"]

    if val_subset_ids_override is not None:
        val_rows = list(val_subset_ids_override)
    elif val_subset:
        val_rows = make_stratified_subset(all_rows, "validation", val_subset, seed=cfg.seed)
    else:
        val_rows = [r for r in all_rows if r["role"] == "validation"]

    # Guarantee zero overlap and clean train-only integrity
    assert not ({r["digest"] for r in fit_rows} & {r["digest"] for r in val_rows})
    fit_ids_sha = sha256_bytes(",".join(sorted(r["id"] for r in fit_rows)).encode())
    val_ids_sha = sha256_bytes(",".join(sorted(r["id"] for r in val_rows)).encode())
    steps_per_epoch = math.ceil(len(fit_rows) / cfg.batch)
    total_steps = epochs * steps_per_epoch
    classes = sorted({r["category"] for r in fit_rows})
    img_weights = compute_image_weights(fit_rows, cfg.loss.image_weight_mode) if not is_vae else {}

    # Build model & frozen encoder backend
    cache_obj = None
    if is_vae:
        net = build_trainable_model(cfg.model).to(memory_format=torch.channels_last)
        backend = "cpu"
        encoder_err = None

        def prepare_fn(part: list[dict]):
            return load_vae_batch(part, cfg.model.size, verify_sha=True)
    else:
        if shared_encoder is not None:
            encoder, infer_raw, backend = shared_encoder
        else:
            encoder = build_dinomaly_encoder()
            sample_x, _ = load_dino_batch(fit_rows[: cfg.batch], cfg.model.size, verify_sha=True)
            infer_raw, backend = accelerate(Frozen(encoder).eval(), sample_x, cfg.device)
        net = build_trainable_model(cfg.model, encoder=encoder)
        encoder_err = None

        def compute_with_masks(part: list[dict]):
            x, cov = load_dino_batch(part, cfg.model.size, verify_sha=True)
            return infer_raw(x), cov

        if use_cache:
            cache_obj = make_clean_cache(
                manifest_sha,
                backend,
                cfg.batch,
                lambda part: infer_raw(load_dino_batch(part, cfg.model.size, verify_sha=True)[0]),
                allow_write=allow_cache_write,
            )

            def prepare_fn(part: list[dict]):
                feats = cache_obj(part)
                cov = load_coverage_batch(part, cfg.model.size)
                return feats, cov
        else:
            prepare_fn = compute_with_masks

    params = [p for p in net.parameters() if p.requires_grad]
    n_trainable = count_trainable_params(net)
    opt = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=True if cfg.fused_adamw else None,
    )
    if is_vae:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    else:
        pct_start = 0.1 if total_steps != 10 else 0.2
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=cfg.lr,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=pct_start,
            cycle_momentum=False,
        )

    run_cfg = {
        "run_id": rid,
        "experiment": cfg.to_dict(),
        "epochs_effective": epochs,
        "use_cache_effective": use_cache,
        "device_backend": backend,
        "manifest_sha": manifest_sha,
        "fit_count": len(fit_rows),
        "val_count": len(val_rows),
        "fit_ids_sha": fit_ids_sha,
        "val_ids_sha": val_ids_sha,
        "classes": classes,
        "trainable_params": n_trainable,
        "cache_key": cache_obj.key_digest if cache_obj else None,
        "code_sha": code_fingerprint(),
        "torch": str(torch.__version__),
        "encoder_err": encoder_err,
        "total_steps": total_steps,
    }

    def state_weights() -> dict[str, torch.Tensor]:
        return {
            k: v
            for k, v in net.state_dict().items()
            if is_vae or not k.startswith("encoder.")
        }

    state: dict[str, Any] = {
        "epoch": 0,
        "offset": 0,
        "step": 0,
        "total_loss": 0.0,
        "hard_frac_sum": 0.0,
        "hard_frac_count": 0,
        "history": [],
        "sampler_history": [],
        "train_s": 0.0,
        "val_s": 0.0,
        "ckpt_s": 0.0,
        "setup_s": 0.0,
        "wall_s": 0.0,
        "best_val_loss": None,
        "best_epoch": None,
        "peak_rss_mb": peak_rss,
        "power_start": _power_status(),
    }

    if resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        saved_cfg = ck["config"]
        # Strict compatibility check — reject any mismatch in architecture, data, loss, sampler, seed, cache, or backend
        check_keys = [
            "experiment",
            "epochs_effective",
            "use_cache_effective",
            "device_backend",
            "manifest_sha",
            "fit_ids_sha",
            "val_ids_sha",
            "classes",
            "trainable_params",
            "cache_key",
            "torch",
        ]
        mismatches = [k for k in check_keys if saved_cfg.get(k) != run_cfg.get(k)]
        if mismatches:
            raise ValueError(f"Incompatible resume for {rid}; mismatched keys: {mismatches}")
        missing, extra = net.load_state_dict(ck["model"], strict=False)
        if extra or any(not k.startswith("encoder.") for k in missing):
            raise ValueError(f"Invalid checkpoint keys: missing={missing}, extra={extra}")
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"])
        del ck

    setup_elapsed = time.perf_counter() - t_setup_start
    state["setup_s"] = round(state["setup_s"] + setup_elapsed, 4)
    base_wall = state["wall_s"]
    first_step_this_call = state["step"]

    def write_status(status: str) -> None:
        nonlocal peak_rss
        peak_rss = max(peak_rss, _rss_mb())
        state["peak_rss_mb"] = round(peak_rss, 2)
        state["wall_s"] = round(base_wall + (time.perf_counter() - t_wall_start), 4)
        progress = state["step"] / max(1, total_steps)
        eta = round(state["wall_s"] * (1.0 / progress - 1.0)) if (progress > 0 and state["epoch"] > 0) else None
        write_json_atomic(
            status_path,
            {
                "status": status,
                "config": run_cfg,
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "resume_cmd": f".venv-app/Scripts/python.exe -m pipeline.exp.trainer {cfg.exp_id} --run-id {rid} --resume",
                "cache_stats": cache_obj.stats() if cache_obj else None,
                "estimate_seconds_left": eta,
                "progress_pct": round(100.0 * progress, 2),
                **state,
            },
        )

    def save_ckpt() -> None:
        t0 = time.perf_counter()
        _save_torch_atomic(
            last_path,
            {
                "config": run_cfg,
                "model": state_weights(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "rng": torch.get_rng_state(),
                "state": state,
            },
        )
        state["ckpt_s"] = round(state["ckpt_s"] + (time.perf_counter() - t0), 4)

    print(
        f"[{rid}] arch={cfg.model.arch} params={n_trainable:,} device={backend} "
        f"cache={use_cache} fit={len(fit_rows)} val={len(val_rows)} epochs={epochs} "
        f"pad={cfg.loss.padding_aware} sampler={cfg.sampler} mining={cfg.loss.mining}",
        flush=True,
    )

    while state["epoch"] < epochs:
        ep = state["epoch"]
        ep_start = time.perf_counter()
        order, sampler_stats = epoch_indices_and_stats(fit_rows, ep, cfg.seed, cfg.sampler)
        remaining_idx = order[state["offset"] :]
        remaining_rows = [fit_rows[i] for i in remaining_idx]

        net.train()
        if not is_vae:
            net.encoder.eval()
        write_status("training")

        t_train_seg = time.perf_counter()
        for part, data in stream_batches(remaining_rows, cfg.batch, prepare_fn):
            opt.zero_grad(set_to_none=True)
            if is_vae:
                x, mask = data[:, :3], data[:, 3:]
                y, kl = net(x)
                rec = sparse_ssim_loss(x, y, mask)
                loss = rec + cfg.loss.kl_weight * kl
                metric_val = rec.detach()
                n = len(x)
                hard_frac = 1.0
            else:
                feats, cov = data
                en, de = net(feats)
                w_batch = (
                    torch.tensor([img_weights[r["id"]] for r in part], dtype=torch.float32)
                    if cfg.loss.image_weight_mode != "uniform"
                    else None
                )
                loss, metric_val, info = compute_dinomaly_loss(
                    en,
                    de,
                    cov,
                    cfg.loss,
                    global_step=state["step"],
                    total_steps=total_steps,
                    is_train=True,
                    image_weights=w_batch,
                )
                n = len(part)
                hard_frac = info["selected_frac"]

            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at epoch {ep+1} step {state['step']}: {loss}")
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
            opt.step()
            if not is_vae:
                sched.step()

            state["total_loss"] += float(metric_val.item()) * n
            state["hard_frac_sum"] += hard_frac
            state["hard_frac_count"] += 1
            state["offset"] += n
            state["step"] += 1
            peak_rss = max(peak_rss, _rss_mb())

            pfile = _pause_requested()
            if pfile is not None or (max_new_steps is not None and state["step"] - first_step_this_call >= max_new_steps):
                state["train_s"] = round(state["train_s"] + (time.perf_counter() - t_train_seg), 4)
                save_ckpt()
                if pfile is not None:
                    pfile.unlink(missing_ok=True)
                write_status("paused")
                print(f"[{rid}] Paused at epoch {ep+1}, step {state['step']}", flush=True)
                return read_json(status_path)

            if state["step"] % 250 == 0:
                state["train_s"] = round(state["train_s"] + (time.perf_counter() - t_train_seg), 4)
                save_ckpt()
                t_train_seg = time.perf_counter()
            if state["step"] == 1 or state["step"] % 200 == 0:
                state["train_s"] = round(state["train_s"] + (time.perf_counter() - t_train_seg), 4)
                write_status("training")
                t_train_seg = time.perf_counter()
                print(
                    f"[{rid}] ep {ep+1}/{epochs} step {state['step']}/{total_steps} "
                    f"({state['offset']}/{len(fit_rows)}) loss={float(metric_val.item()):.4f} "
                    f"hard_frac={hard_frac:.3f} rss={peak_rss:.0f}MB",
                    flush=True,
                )

        state["train_s"] = round(state["train_s"] + (time.perf_counter() - t_train_seg), 4)

        # Validation (strictly no gradient hooks!)
        write_status("validation")
        net.eval()
        t_val_seg = time.perf_counter()
        val_total = 0.0
        val_n = 0
        with torch.no_grad():
            for part, data in stream_batches(val_rows, cfg.batch, prepare_fn):
                if is_vae:
                    x, mask = data[:, :3], data[:, 3:]
                    y = net(x)
                    rec = reconstruction(x, y, mask)
                    v_item = float(rec.item())
                    n = len(x)
                else:
                    feats, cov = data
                    en, de = net(feats)
                    _, metric_val, _ = compute_dinomaly_loss(
                        en,
                        de,
                        cov,
                        cfg.loss,
                        global_step=state["step"],
                        total_steps=total_steps,
                        is_train=False,
                    )
                    v_item = float(metric_val.item())
                    n = len(part)
                val_total += v_item * n
                val_n += n
        state["val_s"] = round(state["val_s"] + (time.perf_counter() - t_val_seg), 4)
        if not math.isfinite(val_total) or val_n != len(val_rows):
            raise ValueError(f"Invalid validation result: total={val_total}, n={val_n}")
        if is_vae:
            sched.step()

        ep_num = ep + 1
        fit_avg = state["total_loss"] / float(len(fit_rows))
        val_avg = val_total / float(val_n)
        hard_mean = state["hard_frac_sum"] / max(1, state["hard_frac_count"])
        ep_row = {
            "epoch": ep_num,
            "fit": fit_avg,
            "validation": val_avg,
            "epoch_wall_s": round(time.perf_counter() - ep_start, 3),
            "hard_selected_frac_mean": round(hard_mean, 4),
            "sampler_unique": sampler_stats["total_unique"],
            "sampler_repeats": sampler_stats["total_repeats"],
        }
        state["history"].append(ep_row)
        state["sampler_history"].append({"epoch": ep_num, **sampler_stats})

        t_ck = time.perf_counter()
        if save_all_epochs:
            _save_torch_atomic(
                out_dir / f"epoch_{ep_num}.pt",
                {"config": run_cfg, "model": state_weights(), "epoch": ep_num, "validation": val_avg},
            )
        if state["best_val_loss"] is None or val_avg < state["best_val_loss"]:
            state["best_val_loss"] = val_avg
            state["best_epoch"] = ep_num
            _save_torch_atomic(
                out_dir / "best.pt",
                {"config": run_cfg, "model": state_weights(), "epoch": ep_num, "validation": val_avg},
            )
        state["ckpt_s"] = round(state["ckpt_s"] + (time.perf_counter() - t_ck), 4)

        state.update(epoch=ep_num, offset=0, total_loss=0.0, hard_frac_sum=0.0, hard_frac_count=0)
        save_ckpt()
        write_json_atomic(
            out_dir / "metrics.json",
            {
                "config": run_cfg,
                "epochs": state["history"],
                "sampler_history": state["sampler_history"],
                "cache_stats": cache_obj.stats() if cache_obj else None,
            },
        )
        print(f"[{rid}] completed {ep_row}", flush=True)

        pfile = _pause_requested()
        if pfile is not None:
            pfile.unlink(missing_ok=True)
            write_status("paused")
            return read_json(status_path)

    state["power_end"] = _power_status()
    write_status("complete")
    summary = read_json(status_path)
    write_json_atomic(
        out_dir / "metrics.json",
        {
            "config": run_cfg,
            "epochs": state["history"],
            "sampler_history": state["sampler_history"],
            "cache_stats": cache_obj.stats() if cache_obj else None,
            "timing": {
                "wall_s": summary["wall_s"],
                "setup_s": summary["setup_s"],
                "train_s": summary["train_s"],
                "val_s": summary["val_s"],
                "ckpt_s": summary["ckpt_s"],
                "peak_rss_mb": summary["peak_rss_mb"],
            },
        },
    )
    gc.collect()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("preset", help="A, B, C, C_wt, D, D_nowt_nobal, E, E_3x96, E_2x128, E_4x160, vae_compact2, vae_mid126")
    p.add_argument("--run-id")
    p.add_argument("--fit-subset", type=int)
    p.add_argument("--val-subset", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "gpu"])
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--steps", type=int)
    p.add_argument("--no-epoch-ckpts", action="store_true")
    a = p.parse_args()

    cfg = get_experiment_preset(a.preset)
    if a.seed is not None:
        cfg = ExperimentConfig(**{**cfg.__dict__, "seed": a.seed})
    if a.device is not None:
        cfg = ExperimentConfig(**{**cfg.__dict__, "device": a.device})
    if a.no_cache:
        cfg = ExperimentConfig(**{**cfg.__dict__, "use_cache": False})

    with exclusive_lock():
        run_experiment(
            cfg,
            run_id=a.run_id,
            fit_subset=a.fit_subset,
            val_subset=a.val_subset,
            epochs_override=a.epochs,
            save_all_epochs=not a.no_epoch_ckpts,
            resume=a.resume,
            max_new_steps=a.steps,
        )


if __name__ == "__main__":
    main()
