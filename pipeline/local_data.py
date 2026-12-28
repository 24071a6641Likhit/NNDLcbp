"""Read only audited training PNGs. At most one batch is prefetched."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from .prepare import KNOWN, OUT

LOCAL = OUT / "local"
ASSETS = OUT / "uploads" / "dino"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def records():
    raw = (OUT / "uploads/known19/inspectai.json").read_bytes()
    rows = json.loads(raw)
    expected = {}
    for src, cats in KNOWN.items():
        for cat in cats:
            for line in (
                (OUT / "manifests" / f"{src}-{cat}.jsonl").read_text().splitlines()
            ):
                r = json.loads(line)
                if r["role"] in ("fit", "validation"):
                    if (
                        r["official"] != "train"
                        or r["label"]
                        or r["category"] != cat
                        or r["source"] != src
                    ):
                        raise ValueError("Invalid training record")
                    expected[r["id"]] = r
    if len(rows) != 5564 or len({r["digest"] for r in rows}) != 5564:
        raise ValueError("Unexpected input count or duplicate image")
    for row in rows:
        ref = expected.pop(row["id"])
        if any(ref[k] != v for k, v in row.items() if k != "digest"):
            raise ValueError("Manifest mismatch")
        row["image"] = ref["image"]
    if expected or sum(r["role"] == "fit" for r in rows) != 4868:
        raise ValueError("Split mismatch")
    return rows, sha(raw)


def read(row, size, vae=False):
    buf = (OUT / row["image"]).read_bytes()
    if sha(buf) != row["digest"]:
        raise ValueError("PNG changed " + row["id"])
    im = cv2.imdecode(np.frombuffer(buf, np.uint8), 1)
    x, y, w, h = row["box"]
    if vae:
        mask = np.zeros(im.shape[:2], np.uint8)
        mask[y : y + h, x : x + w] = 255
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    return np.dstack((im, mask)) if vae else im


def images(rows, size, vae=False):
    x = torch.from_numpy(np.stack([read(r, size, vae) for r in rows])).float().div_(255)
    if not vae:
        x.sub_(torch.tensor([0.485, 0.456, 0.406])).div_(
            torch.tensor([0.229, 0.224, 0.225])
        )
    return x.permute(0, 3, 1, 2)


def stream(rows, batch, fn):
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(fn, rows[:batch])
        for i in range(0, len(rows), batch):
            value = future.result()
            if i + batch < len(rows):
                future = pool.submit(fn, rows[i + batch : i + 2 * batch])
            yield value


def accelerate(module, sample, device):
    """Static OpenVINO input with padded tail. Return detached CPU features."""
    module.eval()

    def cpu(x):
        with torch.no_grad():
            return module(x.contiguous())

    if device == "cpu":
        return cpu, "cpu"
    try:
        import openvino as ov

        sample = sample.contiguous()
        ir = ov.convert_model(torch.export.export(module, (sample,)))
        gpu = ov.Core().compile_model(
            ir,
            "GPU",
            {
                "INFERENCE_PRECISION_HINT": "f32",
                "PERFORMANCE_HINT": "LATENCY",
                "CACHE_DIR": "ov_cache",
            },
        )

        def infer(x):
            n = len(x)
            if n < len(sample):
                x = torch.cat([x, x[:1].expand(len(sample) - n, -1, -1, -1)])
            out = torch.from_numpy(gpu(x.contiguous().numpy(), share_outputs=False)[0])
            return out[:, :n] if out.ndim == 4 else out[:n]

        ref = cpu(sample)
        err = float((ref - infer(sample)).norm() / ref.norm().clamp_min(1e-9))
        if not 0 <= err < 1e-4:
            raise ValueError(f"GPU feature mismatch {err}")
        print("Iris Xe FP32 relative feature error", err, flush=True)
        return infer, "gpu"
    except Exception as e:
        if device == "gpu":
            raise
        print("Falling back to CPU", repr(e), flush=True)
        return cpu, "cpu"


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)
