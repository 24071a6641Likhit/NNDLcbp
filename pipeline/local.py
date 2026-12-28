"""Single-job local trainer. Run from the project root with python -m pipeline.local."""

import argparse
import json
import math
import os
import time
from contextlib import contextmanager

from .compact import SmallDino, SmallVAE, sparse_ssim_loss
from .dinomaly import build, nn, objective, torch
from .local_data import ASSETS, LOCAL, accelerate, images, records, stream, write
from .split_dino import Frozen, decode
from .train import VAE, reconstruction


@contextmanager
def exclusive():
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / "worker.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save(path, **data):
    tmp = path.with_suffix(".part")
    torch.save(data, tmp)
    tmp.replace(path)


def select(rows, pilot):
    splits = []
    for role in ("fit", "validation"):
        group = [r for r in rows if r["role"] == role]
        if pilot:
            group = [
                next(r for r in group if r["category"] == c)
                for c in sorted({r["category"] for r in group})
            ]
        splits.append(group)
    return splits


def directory(job, compact, pilot):
    suffix = ("-compact2" if job == "vae" else "-compact") if compact else ""
    return LOCAL / (job + suffix + ("-pilot" if pilot else ""))


def run(a):
    vae = a.job == "vae"
    compact = getattr(a, "compact", False)
    size = 256 if vae and not compact else 252
    batch = a.batch or (8 if vae else 2)
    epochs = a.epochs or (2 if a.pilot else 12 if vae else 4)
    if not vae and batch > 4:
        raise ValueError("Use a Dinomaly batch of 1 to 4 on this laptop")
    if vae and a.device == "gpu":
        raise ValueError(
            "VAE uses CPU autograd. GPU encoding is available for Dinomaly."
        )
    out = directory(a.job, compact, a.pilot)
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(42)
    rows, digest = records()
    fit, val = select(rows, a.pilot)
    steps = math.ceil(len(fit) / batch)
    last = out / "last.pt"
    cfg = dict(
        job=a.job,
        pilot=a.pilot,
        seed=42,
        size=size,
        epochs=epochs,
        batch=batch,
        threads=a.threads,
        fit=len(fit),
        validation=len(val),
        manifest=digest,
        classes=sorted({r["category"] for r in fit}),
        torch=str(torch.__version__),
        version=1,
    )
    if compact:
        cfg["profile"] = "compact-v2" if vae else "compact-v1"
    if last.exists() and not a.resume:
        raise ValueError(f"{last} exists. Use --resume with the original settings.")
    if a.resume and not last.exists():
        raise ValueError(f"No checkpoint at {last}")
    if vae:
        net = (SmallVAE() if compact else VAE()).to(memory_format=torch.channels_last)
        backend = "cpu"

        def prepare(part):
            return images(part, size, True)
    else:
        net = build(ASSETS).eval()
        encoder = Frozen(net.encoder).eval()
        sample = images(fit[:batch], size)
        with torch.no_grad():
            torch.testing.assert_close(net(sample), decode(net, encoder(sample)))
        if compact:
            net = SmallDino(net.encoder)
        infer, backend = accelerate(encoder, sample, a.device)

        def prepare(part):
            return infer(images(part, size))

        if getattr(a, "cache", False):
            from .feature_cache import FrozenCache

            prepare = FrozenCache(LOCAL, digest, backend, batch, prepare)

    cfg["device"] = backend
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=0.001,
        weight_decay=0.01 if vae else 1e-4,
        fused=True if compact else None,
    )
    if vae:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=0.001,
            epochs=epochs,
            steps_per_epoch=steps,
            pct_start=0.1 if epochs * steps != 10 else 0.2,
            cycle_momentum=False,
        )
    state = dict(epoch=0, offset=0, step=0, total=0.0, history=[], seconds=0.0)
    if a.resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if cfg != ck["config"]:
            raise ValueError(
                f"Resume requires identical settings and input. Saved {ck['config']}"
            )
        missing, extra = net.load_state_dict(ck["model"], strict=False)
        if extra or any(not k.startswith("encoder.") for k in missing):
            raise ValueError("Invalid checkpoint")
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"])
        del ck

    def weights():
        return {
            k: v
            for k, v in net.state_dict().items()
            if vae or not k.startswith("encoder.")
        }

    start = time.perf_counter()
    base = state["seconds"]
    first = state["step"]

    def report(status):
        state["seconds"] = round(base + time.perf_counter() - start, 3)
        progress = state["step"] / (epochs * steps)
        eta = (
            round(state["seconds"] * (1 / progress - 1))
            if progress and state["epoch"]
            else None
        )
        write(
            out / "status.json",
            dict(
                status=status,
                config=cfg,
                updated=time.time(),
                cache_hits=getattr(prepare, "hits", 0),
                cache_misses=getattr(prepare, "misses", 0),
                total_steps=epochs * steps,
                estimate_seconds_left=eta,
                **state,
            ),
        )

    def checkpoint():
        report("saving")
        save(
            last,
            config=cfg,
            model=weights(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            rng=torch.get_rng_state(),
            state=state,
        )

    def loss(data, train):
        if vae:
            x, mask = data[:, :3], data[:, 3:]
            y, kl = net(x) if train else (net(x), 0)
            rec = (
                sparse_ssim_loss(x, y, mask)
                if compact and train
                else reconstruction(x, y, mask)
            )
            return rec + 0.001 * kl, rec, len(x)
        v = objective(
            *(net(data) if compact else decode(net, data)),
            min(0.9, 0.9 * state["step"] / 1000) if train else None,
        )
        return v, v, data.size(1)

    print(cfg, flush=True)
    while state["epoch"] < epochs:
        order = torch.randperm(
            len(fit), generator=torch.Generator().manual_seed(42 + state["epoch"])
        )
        remaining = [fit[i] for i in order.tolist()[state["offset"] :]]
        net.train()
        if not vae:
            net.encoder.eval()
        report("training")
        for data in stream(remaining, batch, prepare):
            opt.zero_grad(set_to_none=True)
            value, metric, n = loss(data, True)
            if not torch.isfinite(value):
                raise ValueError("Nonfinite loss")
            value.backward()
            nn.utils.clip_grad_norm_(
                params, 5.0 if vae else 0.1, error_if_nonfinite=True
            )
            opt.step()
            if not vae:
                sched.step()
            state["total"] += metric.detach().item() * n
            state["offset"] += n
            state["step"] += 1
            if (LOCAL / "pause").exists() or (
                a.steps and state["step"] - first >= a.steps
            ):
                checkpoint()
                (LOCAL / "pause").unlink(missing_ok=True)
                report("paused")
                print("Paused at step", state["step"], flush=True)
                return
            if state["step"] % 250 == 0:
                checkpoint()
            if state["step"] % 10 == 0 or state["step"] == 1:
                report("training")
                print(
                    "Epoch",
                    state["epoch"] + 1,
                    state["offset"],
                    "/",
                    len(fit),
                    flush=True,
                )
        report("validation")
        net.eval()
        total = 0.0
        with torch.no_grad():
            for data in stream(val, batch, prepare):
                _, v, n = loss(data, False)
                total += v.item() * n
        if not math.isfinite(total):
            raise ValueError("Nonfinite validation")
        if vae:
            sched.step()
        row = dict(
            epoch=state["epoch"] + 1,
            fit=state["total"] / len(fit),
            validation=total / len(val),
        )
        if all(row["validation"] < h["validation"] for h in state["history"]):
            save(out / "best.pt", config=cfg, model=weights(), epoch=row["epoch"])
        state["history"].append(row)
        state.update(epoch=row["epoch"], offset=0, total=0.0)
        checkpoint()
        write(out / "metrics.json", dict(config=cfg, epochs=state["history"]))
        print(row, flush=True)
        if (LOCAL / "pause").exists():
            (LOCAL / "pause").unlink(missing_ok=True)
            report("paused")
            return
    report("complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "job",
        choices=["vae", "dino252", "router", "status", "plan", "pause"],
    )
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument(
        "--pilot", action="store_true", help="one fit and validation image per category"
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Experimental 252px lightweight architectures",
    )
    p.add_argument(
        "--cache",
        action="store_true",
        help="Persist frozen FP32 features on disk for Dinomaly",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--threads", type=int, choices=range(1, 13), default=6)
    p.add_argument("--batch", type=int, choices=range(1, 17))
    p.add_argument("--epochs", type=int)
    p.add_argument("--steps", type=int, help="pause after this many additional updates")
    a = p.parse_args()
    if any(v is not None and v < 1 for v in [a.epochs, a.steps]):
        p.error("Counts must be positive")
    if a.job == "pause":
        LOCAL.mkdir(exist_ok=True, parents=True)
        (LOCAL / "pause").touch()
        print("Pause requested for the next training batch.")
        return
    if a.job == "status":
        router = LOCAL / "router/validation.json"
        if router.exists():
            info = json.loads(router.read_text())
            print(
                "router",
                info["correct"],
                "/",
                info["validation"],
                "known validation images",
            )

        for f in LOCAL.glob("*/status.json"):
            if not f.parent.name.startswith(("vae", "dino252")):
                continue
            s = json.loads(f.read_text())
            print(
                f.parent.name,
                s["status"],
                "epochs completed",
                s["epoch"],
                "step",
                s["step"],
                "of",
                s.get(
                    "total_steps",
                    s["config"]["epochs"]
                    * math.ceil(s["config"]["fit"] / s["config"]["batch"]),
                ),
                "elapsed seconds",
                s["seconds"],
                "estimated seconds left",
                s.get("estimate_seconds_left", "-"),
            )
        return
    with exclusive():
        if a.job == "plan":
            if a.batch or a.epochs or a.device != "auto":
                p.error("Use individual jobs to override batch, epochs or device")
            for job in ("vae", "dino252"):
                out = directory(job, a.compact, a.pilot)
                status = out / "status.json"
                if (
                    status.exists()
                    and (out / "last.pt").exists()
                    and (out / "best.pt").exists()
                ):
                    saved = json.loads(status.read_text())
                    if (
                        saved["status"] == "complete"
                        and saved["config"]["manifest"] == records()[1]
                    ):
                        print("Already complete", out.name)
                        continue
                a.job = job
                a.resume = (out / "last.pt").exists()
                run(a)
                if json.loads(status.read_text())["status"] != "complete":
                    break
        elif a.job == "router":
            from .router import run as route

            route(a.device)
        else:
            run(a)


if __name__ == "__main__":
    main()
