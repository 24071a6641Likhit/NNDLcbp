"""Lossless FP32 disk cache for deterministic Dinomaly features only."""

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from .local_data import ASSETS, sha

SHAPE = (3, 329, 384)
BYTES = 3 * 329 * 384 * 4


class FrozenCache:
    def __init__(self, root, manifest, backend, batch, compute):
        import openvino as ov

        key = "|".join(
            [
                manifest,
                backend,
                str(batch),
                str(torch.__version__),
                ov.__version__,
                sha((ASSETS / "dinomaly.pyz").read_bytes()),
                sha((ASSETS / "dinov2_vits14_reg4_pretrain.pth").read_bytes()),
                sha(Path(__file__).with_name("split_dino.py").read_bytes()),
                sha(Path(__file__).with_name("local_data.py").read_bytes()),
                "252-fp32-v1",
            ]
        )
        self.folder = root / "features" / sha(key.encode())
        self.folder.mkdir(parents=True, exist_ok=True)
        self.compute = compute
        self.hits = 0
        self.misses = 0

    def __call__(self, part):
        paths = [self.folder / (r["digest"] + ".bin") for r in part]
        values = []
        for path in paths:
            if not path.is_file():
                break
            blob = path.read_bytes()
            payload = memoryview(blob)[32:]
            if len(payload) != BYTES or hashlib.sha256(payload).digest() != blob[:32]:
                break
            values.append(np.frombuffer(payload, np.float32).reshape(SHAPE))
        if len(values) == len(part):
            self.hits += len(values)
            return torch.from_numpy(np.stack(values, axis=1))
        self.misses += len(part)
        features = self.compute(part)
        if shutil.disk_usage(self.folder).free > 5 * 1024**3:
            for path, v in zip(paths, features.unbind(1)):
                buf = v.contiguous().numpy().tobytes()
                if len(buf) != BYTES:
                    raise ValueError("Unexpected frozen feature shape")
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as f:
                    f.write(hashlib.sha256(buf).digest())
                    f.write(buf)
                tmp.replace(path)
        return features
