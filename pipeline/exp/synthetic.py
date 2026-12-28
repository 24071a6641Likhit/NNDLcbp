"""Deterministic synthetic proxy defect generator on clean validation images ONLY.

Generates paired clean and defective copies with binary canvas masks, tracks which
defects survive resizing to 252x252, and splits original validation IDs into disjoint
stratified `dev` and `confirm` groups.

ALL SYNTHETIC RESULTS ARE PROXIES ONLY — NEVER PRESENT AS REAL DEFECT ACCURACY.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_OUT, SYNTH_DIR, sha256_bytes, write_json_atomic
from .data import load_known_manifests, patch_coverage_mask

DEFECT_TYPES = ("thin_scratch", "small_spot", "local_texture", "missing_region")
SYNTH_VERSION = "synth-val-proxy-v1"


def _split_dev_confirm(val_rows: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Stratified 50/50 split of validation IDs into disjoint dev and confirm groups."""
    by_cat: dict[str, list[dict]] = {}
    for r in val_rows:
        if r["role"] != "validation" or r["label"] != 0:
            raise ValueError(f"Synthetic generator accepts clean validation rows only: {r['id']}")
        by_cat.setdefault(r["category"], []).append(r)

    dev_rows: list[dict] = []
    confirm_rows: list[dict] = []
    for cat in sorted(by_cat):
        items = sorted(by_cat[cat], key=lambda x: x["id"])
        rng = random.Random(f"synth_split:{seed}:{cat}")
        rng.shuffle(items)
        if len(items) < 4:
            raise ValueError(f"Category {cat} has too few validation images ({len(items)}) for dev/confirm split")
        n_dev = len(items) // 2 if len(items) % 2 == 0 else (len(items) + 1) // 2
        dev_rows.extend(items[:n_dev])
        confirm_rows.extend(items[n_dev:])
    dev_rows.sort(key=lambda x: (x["category"], x["id"]))
    confirm_rows.sort(key=lambda x: (x["category"], x["id"]))
    assert not ({r["id"] for r in dev_rows} & {r["id"] for r in confirm_rows})
    return dev_rows, confirm_rows


def _safe_interior_box(box: list[int], margin_frac: float = 0.14) -> tuple[int, int, int, int]:
    """Return interior rectangle (x0, y0, x1, y1) inside valid box away from borders."""
    x, y, w, h = box
    mx = max(8, int(round(w * margin_frac)))
    my = max(8, int(round(h * margin_frac)))
    if x + mx >= x + w - mx or y + my >= y + h - my:
        mx = max(2, w // 6)
        my = max(2, h // 6)
    return x + mx, y + my, x + w - mx, y + h - my


def _choose_anchor(img_bgr: np.ndarray, interior: tuple[int, int, int, int], rng: np.random.Generator) -> tuple[int, int]:
    """Pick an interior anchor avoiding uniform flat outer background when possible."""
    x0, y0, x1, y1 = interior
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    sub_g = gray[y0:y1, x0:x1]
    sub_e = grad[y0:y1, x0:x1]
    # Sample candidates and bias mildly toward textured / non-trivial object region
    best = None
    best_score = -1.0
    bg_med = float(np.median(gray[y0 : min(y0 + 10, y1), x0:x1]))
    for _ in range(18):
        cx = int(rng.integers(x0, x1))
        cy = int(rng.integers(y0, y1))
        ly, lx = cy - y0, cx - x0
        py0, py1 = max(0, ly - 8), min(sub_g.shape[0], ly + 9)
        px0, px1 = max(0, lx - 8), min(sub_g.shape[1], lx + 9)
        local_std = float(sub_g[py0:py1, px0:px1].std())
        edge_e = float(np.sqrt(sub_e[py0:py1, px0:px1].mean()))
        diff_bg = abs(float(sub_g[py0:py1, px0:px1].mean()) - bg_med)
        score = local_std + 0.35 * edge_e + 0.25 * diff_bg + float(rng.uniform(0, 6.0))
        if score > best_score:
            best_score = score
            best = (cx, cy)
    assert best is not None
    return best


def _render_defect(
    img_bgr: np.ndarray,
    box: list[int],
    defect_type: str,
    size_tier: str,  # "tiny" | "small" | "medium"
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply one deterministic defect inside valid box; return (defective_bgr, mask_u8, meta)."""
    H, W = img_bgr.shape[:2]
    scale = min(box[2], box[3]) / 256.0
    out = img_bgr.copy()
    mask = np.zeros((H, W), dtype=np.uint8)
    interior = _safe_interior_box(box)
    x0, y0, x1, y1 = interior
    cx, cy = _choose_anchor(img_bgr, interior, rng)
    tier_mult = {"tiny": 0.65, "small": 1.0, "medium": 1.65}[size_tier]

    if defect_type == "thin_scratch":
        length = max(14, int(round(rng.uniform(22, 42) * scale * tier_mult)))
        thickness = max(1, int(round({"tiny": 1, "small": 2, "medium": 3}[size_tier] * max(1.0, scale))))
        angle = float(rng.uniform(0, math.pi))
        dx, dy = math.cos(angle) * length * 0.5, math.sin(angle) * length * 0.5
        p1 = (int(np.clip(round(cx - dx), x0, x1 - 1)), int(np.clip(round(cy - dy), y0, y1 - 1)))
        p2 = (int(np.clip(round(cx + dx), x0, x1 - 1)), int(np.clip(round(cy + dy), y0, y1 - 1)))
        # Slight curve midpoint
        bend = float(rng.uniform(-0.18, 0.18)) * length
        mid = (
            int(np.clip(round(cx - math.sin(angle) * bend), x0, x1 - 1)),
            int(np.clip(round(cy + math.cos(angle) * bend), y0, y1 - 1)),
        )
        pts = np.array([p1, mid, p2], dtype=np.int32)
        cv2.polylines(mask, [pts], False, 255, thickness=thickness, lineType=cv2.LINE_AA)
        mask = (mask > 32).astype(np.uint8) * 255
        # High/low contrast scratch relative to local intensity
        local_val = float(out[mask > 0].mean()) if mask.any() else 128.0
        target_val = 235.0 if local_val < 130.0 else 22.0
        alpha = float(rng.uniform(0.75, 0.95))
        color = np.array([target_val, target_val, target_val], dtype=np.float32) + rng.uniform(-12, 12, size=3).astype(np.float32)
        color = np.clip(color, 0, 255)
        m_f = (cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.6) * alpha)[..., None]
        out = np.clip(out.astype(np.float32) * (1.0 - m_f) + color * m_f, 0, 255).astype(np.uint8)
        meta = {"thickness": thickness, "length": length, "contrast_target": round(float(target_val), 1)}

    elif defect_type == "small_spot":
        rx = max(2, int(round(rng.uniform(3.0, 5.5) * scale * tier_mult)))
        ry = max(2, int(round(rx * rng.uniform(0.65, 1.35))))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 255, thickness=-1)
        # Clip strictly to box interior
        clip_m = np.zeros_like(mask)
        clip_m[y0:y1, x0:x1] = 255
        mask = cv2.bitwise_and(mask, clip_m)
        local_mean = out[mask > 0].mean(axis=0) if mask.any() else np.array([128.0, 128.0, 128.0])
        shift_sign = 1.0 if local_mean.mean() < 120.0 else -1.0
        tint = rng.uniform(-18, 18, size=3).astype(np.float32)
        delta = float(rng.uniform(68, 115)) * shift_sign
        color = np.clip(local_mean + delta + tint, 0, 255)
        m_f = (cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.8) * float(rng.uniform(0.8, 0.96)))[..., None]
        out = np.clip(out.astype(np.float32) * (1.0 - m_f) + color * m_f, 0, 255).astype(np.uint8)
        meta = {"rx": rx, "ry": ry, "delta": round(float(delta), 1)}

    elif defect_type == "local_texture":
        half = max(5, int(round(rng.uniform(8, 13) * scale * tier_mult)))
        rx0, rx1 = max(x0, cx - half), min(x1, cx + half)
        ry0, ry1 = max(y0, cy - half), min(y1, cy + half)
        cv2.ellipse(
            mask,
            ((rx0 + rx1) // 2, (ry0 + ry1) // 2),
            (max(3, (rx1 - rx0) // 2), max(3, (ry1 - ry0) // 2)),
            float(rng.uniform(0, 180)),
            0,
            360,
            255,
            thickness=-1,
        )
        # Localized micro-texture perturbation (high-frequency noise + rotated/scrambled patch)
        patch = out[ry0:ry1, rx0:rx1].astype(np.float32)
        mode = int(rng.integers(0, 2))
        if mode == 0:
            # High-frequency grain + slight contrast shift
            noise = rng.normal(0.0, 38.0, size=patch.shape).astype(np.float32)
            # Checkerboard-like micro-pattern smoothed slightly
            yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
            grid_pat = (((xx // 2) + (yy // 2)) % 2 * 2 - 1).astype(np.float32)[..., None] * 26.0
            alt = np.clip(patch + noise + grid_pat, 0, 255)
        else:
            # Flipped/rotated texture block blended smoothly
            alt = np.ascontiguousarray(cv2.flip(patch, -1))
            alt = np.clip(alt * 1.18 - 14.0 + rng.normal(0.0, 18.0, size=patch.shape).astype(np.float32), 0, 255)
        sub_m = (cv2.GaussianBlur(mask[ry0:ry1, rx0:rx1].astype(np.float32) / 255.0, (5, 5), 1.0))[..., None]
        out[ry0:ry1, rx0:rx1] = np.clip(patch * (1.0 - sub_m) + alt * sub_m, 0, 255).astype(np.uint8)
        meta = {"half": half, "mode": "hf_grain" if mode == 0 else "flipped_patch"}

    elif defect_type == "missing_region":
        half = max(5, int(round(rng.uniform(9, 14) * scale * tier_mult)))
        rx0, rx1 = max(x0, cx - half), min(x1, cx + half)
        ry0, ry1 = max(y0, cy - half), min(y1, cy + half)
        # Rotated rectangle approximation of a missing component / chip
        rect = ((cx, cy), (float(max(6, rx1 - rx0)), float(max(6, ry1 - ry0))), float(rng.uniform(-25, 25)))
        poly = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        clip_m = np.zeros_like(mask)
        clip_m[y0:y1, x0:x1] = 255
        mask = cv2.bitwise_and(mask, clip_m)
        # Estimate smooth local background color from an outer ring around the mask
        dil = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        ring = (dil > 0) & (mask == 0)
        if ring.any():
            bg = np.median(out[ring], axis=0).astype(np.float32)
        else:
            bg = np.median(out[y0:y1, x0:x1].reshape(-1, 3), axis=0).astype(np.float32)
        # Inpaint smoothly with TELEA and bias toward flat local background (simulates missing component)
        inpainted = cv2.inpaint(out, mask, 5, cv2.INPAINT_TELEA).astype(np.float32)
        filled = 0.55 * inpainted + 0.45 * bg[None, None, :]
        m_f = (cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.7))[..., None]
        out = np.clip(out.astype(np.float32) * (1.0 - m_f) + filled * m_f, 0, 255).astype(np.uint8)
        meta = {"half": half, "bg_mean": round(float(bg.mean()), 1)}
    else:
        raise ValueError(f"Unknown defect type: {defect_type}")

    # Guarantee mask stays strictly inside the manifest content box
    box_mask = np.zeros_like(mask)
    box_mask[box[1] : box[1] + box[3], box[0] : box[0] + box[2]] = 255
    mask = cv2.bitwise_and(mask, box_mask)
    return out, mask, meta


def _size_stratum(mask_252_area: int) -> str:
    """Predeclared size stratum from surviving 252x252 defect pixel area."""
    if mask_252_area <= 0:
        return "erased"
    if mask_252_area <= 80:
        return "tiny"
    if mask_252_area <= 300:
        return "small"
    return "medium"


def build_or_load_synth_dataset(seed: int = 42, force: bool = False) -> dict:
    """Create deterministic synthetic proxy dataset from clean validation images ONLY.

    Per original validation image:
    - 1 clean entry (label=0)
    - 2 paired defective entries per image covering all 4 defect types evenly across
      the category + 1 tiny/small size focus, so dev/confirm have rich coverage across
      defect types and sizes without blowing up inference time!
      Wait: 696 clean + 696 * 2 = 2,088 images total (dev: 348 clean + 696 defect = 1,044;
      confirm: 348 clean + 696 defect = 1,044). Fast to encode ONCE (~50s GPU) and
      gives ~348 samples per defect type across 19 categories!
    """
    manifest_path = SYNTH_DIR / "manifest.json"
    summary_path = SYNTH_DIR / "summary.json"
    if manifest_path.exists() and summary_path.exists() and not force:
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = SYNTH_DIR / "images"
    msk_dir = SYNTH_DIR / "masks"
    img_dir.mkdir(exist_ok=True)
    msk_dir.mkdir(exist_ok=True)

    all_rows, base_manifest_sha = load_known_manifests(("fit", "validation"))
    val_rows = [r for r in all_rows if r["role"] == "validation"]
    dev_src, confirm_src = _split_dev_confirm(val_rows, seed=seed)

    records: list[dict] = []
    survival_counts: Counter[tuple[str, str]] = Counter()
    total_counts: Counter[tuple[str, str]] = Counter()
    tier_cycle = ("tiny", "small", "medium")

    for group_name, group_rows in (("dev", dev_src), ("confirm", confirm_src)):
        cat_seen: Counter[str] = Counter()
        for src_row in group_rows:
            cat = src_row["category"]
            orig_bytes = (DATA_OUT / src_row["image"]).read_bytes()
            if sha256_bytes(orig_bytes) != src_row["digest"]:
                raise ValueError(f"Validation image SHA changed: {src_row['id']}")
            orig_bgr = cv2.imdecode(np.frombuffer(orig_bytes, np.uint8), cv2.IMREAD_COLOR)
            if orig_bgr is None:
                raise ValueError(f"Decode failed: {src_row['image']}")

            # Clean copy (reference existing verified PNG)
            records.append(
                {
                    "sample_id": f"{group_name}_{src_row['id']}_clean",
                    "orig_id": src_row["id"],
                    "group": group_name,
                    "source": src_row["source"],
                    "category": cat,
                    "label": 0,
                    "defect_type": "clean",
                    "requested_tier": "none",
                    "stratum": "clean",
                    "image_path": str(DATA_OUT / src_row["image"]),
                    "mask_path": "",
                    "content_sha": src_row["digest"],
                    "box": src_row["box"],
                    "target": src_row["target"],
                    "canvas_area": 0,
                    "area_252": 0,
                    "patch_area_18": 0,
                    "survived_252": True,
                }
            )

            # Two distinct defect types per image (rotating across all 4 types)
            idx_c = cat_seen[cat]
            cat_seen[cat] += 1
            chosen_types = (DEFECT_TYPES[(idx_c * 2) % 4], DEFECT_TYPES[(idx_c * 2 + 1) % 4])
            chosen_tiers = (tier_cycle[(idx_c * 2) % 3], tier_cycle[(idx_c * 2 + 1) % 3])
            for slot, (dtype, tier) in enumerate(zip(chosen_types, chosen_tiers)):
                rng = np.random.default_rng(
                    int(sha256_bytes(f"{SYNTH_VERSION}:{seed}:{src_row['id']}:{slot}:{dtype}:{tier}".encode())[:12], 16)
                )
                def_bgr, mask_u8, meta = _render_defect(orig_bgr, src_row["box"], dtype, tier, rng)
                area_canvas = int(cv2.countNonZero(mask_u8))
                m252 = cv2.resize(mask_u8, (252, 252), interpolation=cv2.INTER_NEAREST)
                area_252 = int(cv2.countNonZero(m252))
                # Check 18x18 patch overlap
                m18 = (m252.reshape(18, 14, 18, 14).max(axis=(1, 3)) > 0)
                patch_area_18 = int(m18.sum())
                survived = area_252 > 0
                total_counts[(dtype, tier)] += 1
                if survived:
                    survival_counts[(dtype, tier)] += 1
                stratum = _size_stratum(area_252)

                sid = f"{group_name}_{src_row['id']}_{slot}_{dtype}_{tier}"
                ok_im, im_enc = cv2.imencode(".png", def_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2])
                ok_mk, mk_enc = cv2.imencode(".png", mask_u8, [cv2.IMWRITE_PNG_COMPRESSION, 2])
                if not (ok_im and ok_mk):
                    raise IOError(f"PNG encode failed for {sid}")
                im_bytes = im_enc.tobytes()
                im_path = img_dir / f"{sid}.png"
                mk_path = msk_dir / f"{sid}.png"
                im_path.write_bytes(im_bytes)
                mk_path.write_bytes(mk_enc.tobytes())
                content_sha = sha256_bytes(im_bytes)
                if content_sha == src_row["digest"]:
                    # Ensure defective image never hashes identically to clean source!
                    raise ValueError(f"Synthetic defect produced identical image bytes on {sid}")

                # Sanity check mask stays inside valid patch coverage
                cov = patch_coverage_mask(src_row, size=252)
                if survived and not bool((cov[m18] > 0).any()):
                    raise ValueError(f"Synthetic defect fell outside valid patch coverage on {sid}")

                records.append(
                    {
                        "sample_id": sid,
                        "orig_id": src_row["id"],
                        "group": group_name,
                        "source": src_row["source"],
                        "category": cat,
                        "label": 1,
                        "defect_type": dtype,
                        "requested_tier": tier,
                        "stratum": stratum,
                        "image_path": str(im_path),
                        "mask_path": str(mk_path),
                        "content_sha": content_sha,
                        "box": src_row["box"],
                        "target": src_row["target"],
                        "canvas_area": area_canvas,
                        "area_252": area_252,
                        "patch_area_18": patch_area_18,
                        "survived_252": survived,
                        "meta": meta,
                    }
                )

    summary = {
        "version": SYNTH_VERSION,
        "proxy_notice": "ALL SYNTHETIC RESULTS ARE PROXIES ONLY — GENERATED ON CLEAN VALIDATION COPIES.",
        "seed": seed,
        "base_manifest_sha": base_manifest_sha,
        "dev_clean_count": len(dev_src),
        "confirm_clean_count": len(confirm_src),
        "total_records": len(records),
        "counts_by_group_label": dict(
            Counter(f"{r['group']}_{'pos' if r['label'] else 'neg'}" for r in records)
        ),
        "counts_by_stratum": dict(Counter(r["stratum"] for r in records)),
        "counts_by_type": dict(Counter(r["defect_type"] for r in records)),
        "survival_rate_252": {
            f"{k[0]}_{k[1]}": f"{survival_counts[k]}/{total_counts[k]}"
            for k in sorted(total_counts)
        },
        "erased_count": sum(1 for r in records if r["label"] == 1 and not r["survived_252"]),
        "dev_per_class_clean": dict(sorted(Counter(r["category"] for r in dev_src).items())),
        "confirm_per_class_clean": dict(sorted(Counter(r["category"] for r in confirm_src).items())),
    }
    payload = {"summary": summary, "records": records}
    write_json_atomic(summary_path, summary)
    write_json_atomic(manifest_path, payload)
    return payload
