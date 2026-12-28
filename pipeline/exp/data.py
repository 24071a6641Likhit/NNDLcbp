"""Audited split loading, patch-grid coverage masks, and deterministic balancing samplers."""

from __future__ import annotations

import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import torch

from ..prepare import KNOWN
from .config import DATA_OUT, sha256_bytes

PATCH_SIZE = 14
EXPECTED_COUNTS = {"fit": 4868, "validation": 696, "calibration": 1392, "test": 2478}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_known_manifests(
    roles: tuple[str, ...] = ("fit", "validation"),
    *,
    allow_calibration: bool = False,
    allow_test: bool = False,
) -> tuple[list[dict], str]:
    """Load strictly authorized known-19 manifest records.

    Calibration and test splits require explicit opt-in flags so training and
    screening code cannot accidentally consume reserved splits.
    """
    for r in roles:
        if r not in EXPECTED_COUNTS:
            raise ValueError(f"Unauthorized role for known-19 experiment: {r}")
        if r == "calibration" and not allow_calibration:
            raise PermissionError("Calibration split requires allow_calibration=True")
        if r == "test" and not allow_test:
            raise PermissionError("Test split requires allow_test=True")

    rows: list[dict] = []
    manifest_hash = json.dumps(sorted(roles)).encode()
    parts = [manifest_hash]
    for src, cats in KNOWN.items():
        for cat in cats:
            p = DATA_OUT / "manifests" / f"{src}-{cat}.jsonl"
            raw = p.read_bytes()
            parts.append(raw)
            for line in raw.decode("utf-8").splitlines():
                rec = json.loads(line)
                if rec["role"] in roles:
                    if rec["source"] != src or rec["category"] != cat:
                        raise ValueError(f"Manifest category mismatch: {rec['id']}")
                    if rec["role"] in ("fit", "validation", "calibration"):
                        if rec["official"] != "train" or rec["label"] != 0:
                            raise ValueError(f"Leakage detected in normal role {rec['role']}: {rec['id']}")
                    if rec["role"] == "test" and rec["official"] != "test":
                        raise ValueError(f"Invalid test split flag: {rec['id']}")
                    rows.append(rec)

    if set(roles) == {"fit", "validation"}:
        # Cross-check against the exact known19 upload manifest digest used by local.py
        kraw = (DATA_OUT / "uploads" / "known19" / "inspectai.json").read_bytes()
        krows = json.loads(kraw)
        by_id = {r["id"]: r for r in rows}
        if len(krows) != 5564 or len(by_id) != 5564:
            raise ValueError(f"Unexpected fit+val count: {len(krows)} vs {len(by_id)}")
        for kr in krows:
            ref = by_id[kr["id"]]
            for k in ("category", "source", "role", "box", "target"):
                if ref[k] != kr[k]:
                    raise ValueError(f"Manifest mismatch on {kr['id']}.{k}")
            ref["digest"] = kr["digest"]
        return rows, sha256_bytes(kraw)

    # For calibration / test records, derive content digest from source image hash field
    for r in rows:
        r.setdefault("digest", r["sha256"])
    import hashlib

    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return rows, h.hexdigest()


def verify_known_split_integrity() -> dict:
    """Audit all 4 known splits for counts, uniqueness, hash isolation, and box bounds."""
    rows, digest = load_known_manifests(
        ("fit", "validation", "calibration", "test"),
        allow_calibration=True,
        allow_test=True,
    )
    counts = Counter(r["role"] for r in rows)
    for role, expected in EXPECTED_COUNTS.items():
        if counts[role] != expected:
            raise ValueError(f"Role {role} count {counts[role]} != {expected}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs found in known manifests")
    hashes_by_role: dict[str, set[str]] = {}
    for r in rows:
        hashes_by_role.setdefault(r["role"], set()).add(r["pixel_hash"])
        x, y, a, b = r["box"]
        w, h = r["target"]
        if not (0 <= x < x + a <= w and 0 <= y < y + b <= h):
            raise ValueError(f"Invalid box {r['box']} for target {r['target']} on {r['id']}")
    role_list = list(hashes_by_role)
    for i, r1 in enumerate(role_list):
        for r2 in role_list[i + 1 :]:
            overlap = hashes_by_role[r1] & hashes_by_role[r2]
            if overlap:
                raise ValueError(f"Cross-role pixel_hash overlap between {r1} and {r2}: {len(overlap)}")
    fit_counts = Counter(r["category"] for r in rows if r["role"] == "fit")
    cal_counts = Counter(r["category"] for r in rows if r["role"] == "calibration")
    return {
        "roles": dict(counts),
        "total": len(rows),
        "manifest_all_sha": digest,
        "fit_per_class": dict(sorted(fit_counts.items())),
        "cal_per_class": dict(sorted(cal_counts.items())),
        "imbalance_ratio": round(max(fit_counts.values()) / min(fit_counts.values()), 3),
        "cal_under_99": sorted(c for c, n in cal_counts.items() if n < 99),
    }


def canvas_valid_mask(row: dict) -> np.ndarray:
    """Binary float32 mask in prepared canvas coordinates (H, W) from manifest box."""
    w, h = row["target"]
    x, y, a, b = row["box"]
    m = np.zeros((h, w), dtype=np.float32)
    m[y : y + b, x : x + a] = 1.0
    return m


def pixel_valid_mask(row: dict, size: int = 252) -> np.ndarray:
    """Fractional/binary valid content mask after the same resize to (size, size)."""
    m = canvas_valid_mask(row)
    if m.shape != (size, size):
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)
    return m.astype(np.float32)


def patch_coverage_mask(row: dict, size: int = 252, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """Fractional valid coverage per patch on the (size/patch_size, size/patch_size) grid.

    Applies the exact same INTER_AREA resize used for RGB preparation, then area-averages
    each patch_size x patch_size block so partial boundary patches get exact fractional
    coverage in [0, 1].
    """
    if size % patch_size != 0:
        raise ValueError(f"size {size} must be divisible by patch_size {patch_size}")
    grid = size // patch_size
    m = pixel_valid_mask(row, size=size)
    cov = m.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3))
    cov = np.clip(cov, 0.0, 1.0).astype(np.float32)
    if not (cov > 0.0).any():
        raise ValueError(f"Empty valid patch coverage for {row['id']}")
    return cov


def read_image_and_mask(row: dict, size: int = 252, verify_sha: bool = True, for_vae: bool = False):
    """Read verified cached PNG, resize with INTER_AREA, and derive matching masks."""
    buf = (DATA_OUT / row["image"]).read_bytes()
    if verify_sha and "digest" in row and sha256_bytes(buf) != row["digest"]:
        raise ValueError(f"PNG digest changed for {row['id']}")
    im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Failed to decode {row['image']}")
    im_rgb = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    if for_vae:
        w, h = row["target"]
        x, y, a, b = row["box"]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y : y + b, x : x + a] = 255
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
        return np.dstack((im_rgb, mask))
    cov = patch_coverage_mask(row, size=size)
    return im_rgb, cov


def load_dino_batch(rows: list[dict], size: int = 252, verify_sha: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized RGB tensor [B, 3, size, size] and patch coverage [B, 18, 18]."""
    imgs = []
    covs = []
    for r in rows:
        im_rgb, cov = read_image_and_mask(r, size=size, verify_sha=verify_sha, for_vae=False)
        imgs.append(im_rgb)
        covs.append(cov)
    x = torch.from_numpy(np.stack(imgs)).float().div_(255.0)
    x.sub_(torch.from_numpy(IMAGENET_MEAN)).div_(torch.from_numpy(IMAGENET_STD))
    x = x.permute(0, 3, 1, 2).contiguous()
    m = torch.from_numpy(np.stack(covs)).float().contiguous()
    return x, m


def load_vae_batch(rows: list[dict], size: int = 252, verify_sha: bool = True) -> torch.Tensor:
    """Return [B, 4, size, size] float32 tensor (RGB + nearest-resized binary content mask)."""
    arr = np.stack([read_image_and_mask(r, size=size, verify_sha=verify_sha, for_vae=True) for r in rows])
    return torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2).contiguous()


def load_coverage_batch(rows: list[dict], size: int = 252) -> torch.Tensor:
    """Derive [B, 18, 18] patch coverage masks directly from manifest boxes (no image decode)."""
    return torch.from_numpy(np.stack([patch_coverage_mask(r, size=size) for r in rows])).float().contiguous()


def make_stratified_subset(rows: list[dict], role: str, target_total: int, seed: int = 42) -> list[dict]:
    """Build a fixed stratified subset preserving natural class proportions (min 1/class)."""
    pool = [r for r in rows if r["role"] == role]
    by_cat: dict[str, list[dict]] = {}
    for r in pool:
        by_cat.setdefault(r["category"], []).append(r)
    cats = sorted(by_cat)
    for c in cats:
        by_cat[c].sort(key=lambda r: r["id"])
    n_total = len(pool)
    if target_total >= n_total:
        return [r for c in cats for r in by_cat[c]]

    # Proportional allocation with largest-remainder method and floor of 1 per category
    exact = {c: max(1.0, len(by_cat[c]) * target_total / n_total) for c in cats}
    alloc = {c: min(len(by_cat[c]), max(1, int(math.floor(exact[c])))) for c in cats}
    rem = target_total - sum(alloc.values())
    if rem > 0:
        order = sorted(cats, key=lambda c: exact[c] - math.floor(exact[c]), reverse=True)
        for c in order:
            if rem == 0:
                break
            if alloc[c] < len(by_cat[c]):
                alloc[c] += 1
                rem -= 1
    elif rem < 0:
        order = sorted(cats, key=lambda c: alloc[c], reverse=True)
        for c in order:
            if rem == 0:
                break
            if alloc[c] > 1:
                alloc[c] -= 1
                rem += 1

    import random

    rng = random.Random(f"subset:{seed}:{role}:{target_total}")
    selected: list[dict] = []
    for c in cats:
        items = list(by_cat[c])
        rng.shuffle(items)
        selected.extend(items[: alloc[c]])
    selected.sort(key=lambda r: (r["category"], r["id"]))
    return selected


def epoch_indices_and_stats(
    fit_rows: list[dict],
    epoch: int,
    seed: int,
    sampler: str = "natural",
) -> tuple[list[int], dict]:
    """Deterministic per-epoch sample order matching exact len(fit_rows) draws.

    - natural: exact torch.randperm(len(fit_rows)) with seed + epoch (matches local.py!)
    - sqrt_balanced: category probability proportional to sqrt(n_c), uniform within
      category (shuffled without replacement in full passes for max coverage per epoch),
      exact len(fit_rows) draws total.
    """
    n_total = len(fit_rows)
    if sampler == "natural":
        gen = torch.Generator().manual_seed(seed + epoch)
        idx = torch.randperm(n_total, generator=gen).tolist()
    elif sampler == "sqrt_balanced":
        by_cat: dict[str, list[int]] = {}
        for i, r in enumerate(fit_rows):
            by_cat.setdefault(r["category"], []).append(i)
        cats = sorted(by_cat)
        weights = np.array([math.sqrt(len(by_cat[c])) for c in cats], dtype=np.float64)
        probs = weights / weights.sum()
        # Deterministic largest-remainder integer quotas summing exactly to n_total
        exact = probs * n_total
        quotas = np.floor(exact).astype(int)
        rem = n_total - int(quotas.sum())
        if rem > 0:
            order = np.argsort(-(exact - quotas), kind="stable")
            for k in order[:rem]:
                quotas[k] += 1
        assert int(quotas.sum()) == n_total
        rng = np.random.default_rng(seed + 10007 * (epoch + 1))
        idx = []
        for c, q in zip(cats, quotas.tolist()):
            items = list(by_cat[c])
            # Draw full shuffled passes first so every image is seen before repeats
            taken: list[int] = []
            while len(taken) < q:
                perm = rng.permutation(len(items)).tolist()
                need = q - len(taken)
                taken.extend(items[p] for p in perm[:need])
            idx.extend(taken)
        rng.shuffle(idx)
    else:
        raise ValueError(f"Unknown sampler mode: {sampler}")

    # Compute draw / unique / repeat statistics per category
    per_cat_draws: Counter[str] = Counter()
    per_cat_unique: dict[str, set[int]] = {}
    for i in idx:
        c = fit_rows[i]["category"]
        per_cat_draws[c] += 1
        per_cat_unique.setdefault(c, set()).add(i)
    cats_all = sorted({r["category"] for r in fit_rows})
    per_class_draws = {c: int(per_cat_draws[c]) for c in cats_all}
    per_class_unique = {c: len(per_cat_unique.get(c, set())) for c in cats_all}
    per_class_repeats = {c: per_class_draws[c] - per_class_unique[c] for c in cats_all}
    stats = {
        "sampler": sampler,
        "total_draws": len(idx),
        "total_unique": sum(per_class_unique.values()),
        "total_repeats": sum(per_class_repeats.values()),
        "per_class_draws": per_class_draws,
        "per_class_unique": per_class_unique,
        "per_class_repeats": per_class_repeats,
    }
    return idx, stats


def compute_image_weights(fit_rows: list[dict], mode: str = "uniform") -> dict[str, float]:
    """Return normalized per-image weights keyed by image ID.

    In 'inv_sqrt' mode, image weight is proportional to 1/sqrt(n_c), normalized so the
    weighted average across the full fit set is exactly 1.0 (stable & batch-independent).
    """
    if mode == "uniform":
        return {r["id"]: 1.0 for r in fit_rows}
    if mode == "inv_sqrt":
        counts = Counter(r["category"] for r in fit_rows)
        raw = {r["id"]: 1.0 / math.sqrt(counts[r["category"]]) for r in fit_rows}
        mean_w = sum(raw.values()) / len(raw)
        return {k: v / mean_w for k, v in raw.items()}
    raise ValueError(f"Unknown image_weight_mode: {mode}")


def stream_batches(rows: list[dict], batch_size: int, fn: Callable[[list[dict]], object]) -> Iterator[tuple[list[dict], object]]:
    """Single-batch prefetch iterator yielding (batch_rows, prepared_value)."""
    if not rows:
        return
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(fn, rows[:batch_size])
        for i in range(0, len(rows), batch_size):
            part = rows[i : i + batch_size]
            val = future.result()
            if i + batch_size < len(rows):
                future = pool.submit(fn, rows[i + batch_size : i + 2 * batch_size])
            yield part, val


def save_stream_path(out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / name
