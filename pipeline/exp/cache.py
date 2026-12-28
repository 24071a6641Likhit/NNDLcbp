"""Lossless FP32 frozen-feature caches with timing stats and strict key isolation.

Clean training cache reuses `work/v1/local/features/<sha>` with the EXACT key
format from `pipeline/feature_cache.py` so existing cached tensors stay valid.
Evaluation/synthetic/tiled inputs use a completely separate directory (`eval_features`)
keyed on each input image's own rendered content SHA-256 so clean cached features
can NEVER be served for modified, synthetic, or tiled images.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from ..feature_cache import BYTES, SHAPE
from .config import ASSETS_DIR, EVAL_CACHE_DIR, LOCAL_DIR, sha256_bytes


def clean_cache_key(manifest_sha: str, backend: str, batch: int) -> str:
    import openvino as ov

    pipe_dir = Path(__file__).resolve().parents[1]
    key = "|".join(
        [
            manifest_sha,
            backend,
            str(batch),
            str(torch.__version__),
            ov.__version__,
            sha256_bytes((ASSETS_DIR / "dinomaly.pyz").read_bytes()),
            sha256_bytes((ASSETS_DIR / "dinov2_vits14_reg4_pretrain.pth").read_bytes()),
            sha256_bytes((pipe_dir / "split_dino.py").read_bytes()),
            sha256_bytes((pipe_dir / "local_data.py").read_bytes()),
            "252-fp32-v1",
        ]
    )
    return sha256_bytes(key.encode())


def eval_cache_key(namespace: str, backend: str, batch: int) -> str:
    import openvino as ov

    pipe_dir = Path(__file__).resolve().parents[1]
    key = "|".join(
        [
            "EVAL_ONLY",
            namespace,
            backend,
            str(batch),
            str(torch.__version__),
            ov.__version__,
            sha256_bytes((ASSETS_DIR / "dinomaly.pyz").read_bytes()),
            sha256_bytes((ASSETS_DIR / "dinov2_vits14_reg4_pretrain.pth").read_bytes()),
            sha256_bytes((pipe_dir / "split_dino.py").read_bytes()),
            "252-fp32-eval-v1",
        ]
    )
    return sha256_bytes(key.encode())


class TimedFrozenCache:
    """Checksummed FP32 per-image frozen-feature cache with read/write timing counters."""

    def __init__(
        self,
        folder: Path,
        key_digest: str,
        compute_fn: Callable[[list[dict]], torch.Tensor],
        *,
        allow_write: bool = True,
        min_free_bytes: int = 5 * 1024**3,
        digest_field: str = "digest",
    ):
        self.key_digest = key_digest
        self.folder = folder / key_digest
        self.folder.mkdir(parents=True, exist_ok=True)
        self.compute_fn = compute_fn
        self.allow_write = allow_write
        self.min_free_bytes = min_free_bytes
        self.digest_field = digest_field
        self.hits = 0
        self.misses = 0
        self.corrupt_recovered = 0
        self.read_s = 0.0
        self.write_s = 0.0
        self.compute_s = 0.0

    def reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0
        self.corrupt_recovered = 0
        self.read_s = 0.0
        self.write_s = 0.0
        self.compute_s = 0.0

    def stats(self) -> dict:
        return {
            "cache_key": self.key_digest,
            "cache_folder": str(self.folder),
            "hits": self.hits,
            "misses": self.misses,
            "corrupt_recovered": self.corrupt_recovered,
            "read_s": round(self.read_s, 4),
            "write_s": round(self.write_s, 4),
            "compute_s": round(self.compute_s, 4),
        }

    def __call__(self, part: list[dict]) -> torch.Tensor:
        paths = [self.folder / (r[self.digest_field] + ".bin") for r in part]
        t0 = time.perf_counter()
        values = []
        all_ok = True
        for path in paths:
            if not path.is_file():
                all_ok = False
                break
            blob = path.read_bytes()
            if len(blob) != 32 + BYTES:
                self.corrupt_recovered += 1
                all_ok = False
                break
            payload = memoryview(blob)[32:]
            if hashlib.sha256(payload).digest() != blob[:32]:
                self.corrupt_recovered += 1
                all_ok = False
                break
            values.append(np.frombuffer(payload, np.float32).reshape(SHAPE).copy())
        self.read_s += time.perf_counter() - t0

        if all_ok and len(values) == len(part):
            self.hits += len(values)
            return torch.from_numpy(np.stack(values, axis=1))

        self.misses += len(part)
        t1 = time.perf_counter()
        features = self.compute_fn(part)
        self.compute_s += time.perf_counter() - t1

        if self.allow_write and shutil.disk_usage(self.folder).free > self.min_free_bytes:
            t2 = time.perf_counter()
            for path, v in zip(paths, features.unbind(1)):
                buf = v.contiguous().numpy().tobytes()
                if len(buf) != BYTES:
                    raise ValueError(f"Unexpected frozen feature byte length: {len(buf)}")
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as f:
                    f.write(hashlib.sha256(buf).digest())
                    f.write(buf)
                tmp.replace(path)
            self.write_s += time.perf_counter() - t2
        return features


def make_clean_cache(
    manifest_sha: str,
    backend: str,
    batch: int,
    compute_fn: Callable[[list[dict]], torch.Tensor],
    *,
    allow_write: bool = True,
) -> TimedFrozenCache:
    key = clean_cache_key(manifest_sha, backend, batch)
    return TimedFrozenCache(LOCAL_DIR / "features", key, compute_fn, allow_write=allow_write)


def make_eval_cache(
    namespace: str,
    backend: str,
    batch: int,
    compute_fn: Callable[[list[dict]], torch.Tensor],
    *,
    allow_write: bool = True,
) -> TimedFrozenCache:
    key = eval_cache_key(namespace, backend, batch)
    return TimedFrozenCache(EVAL_CACHE_DIR, key, compute_fn, allow_write=allow_write, digest_field="content_sha")


def verify_cache_directory(folder: Path, expected_digests: list[str] | None = None) -> dict:
    files = list(folder.glob("*.bin")) if folder.is_dir() else []
    total_bytes = sum(p.stat().st_size for p in files)
    corrupt = 0
    for p in files:
        blob = p.read_bytes()
        if len(blob) != 32 + BYTES or hashlib.sha256(memoryview(blob)[32:]).digest() != blob[:32]:
            corrupt += 1
    present = {p.stem for p in files}
    missing = len(set(expected_digests) - present) if expected_digests is not None else None
    return {
        "folder": str(folder),
        "file_count": len(files),
        "total_gib": round(total_bytes / (1024**3), 4),
        "corrupt_count": corrupt,
        "missing_expected": missing,
    }
