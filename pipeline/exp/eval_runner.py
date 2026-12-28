"""Evaluation, routing diagnostics, visualization, calibration, and ONNX/OpenVINO export."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from torch.nn import functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..local_data import LOCAL, accelerate
from ..split_dino import Frozen
from .cache import make_eval_cache
from .config import (
    DATA_OUT,
    LOCK_PATH,
    RESULTS_DIR,
    TEST_MARKER_PATH,
    ModelConfig,
    ScoringConfig,
    read_json,
    write_json_atomic,
)
from .data import IMAGENET_MEAN, IMAGENET_STD, load_known_manifests, patch_coverage_mask, pixel_valid_mask
from .metrics import compute_image_metrics, compute_region_aupro_and_pixel_metrics
from .models import build_dinomaly_encoder, build_trainable_model
from .scoring import (
    apply_score_normalizer,
    compute_level_maps,
    fit_score_normalizer,
    score_maps,
    upsample_map_252,
)


def _read_norm_image(path_str: str, size: int = 252) -> np.ndarray:
    im = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Failed to read {path_str}")
    rgb = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    return ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def extract_maps_for_records(
    records: list[dict],
    ckpt_path: Path,
    *,
    namespace: str,
    shared_encoder=None,
    batch_size: int = 2,
    use_eval_cache: bool = True,
) -> dict:
    """Compute raw shallow/deep 18x18 anomaly maps and valid coverage masks for records.

    NEVER touches the clean training cache! Uses an isolated content-SHA-keyed
    eval cache under `work/v1_exp/eval_features/`.
    """
    t0 = time.perf_counter()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_dict = ck["config"]["experiment"]["model"]
    m_dict = {**m_dict, "head_indices": tuple(m_dict["head_indices"])}
    mcfg = ModelConfig(**m_dict)
    size = mcfg.size

    if shared_encoder is not None:
        encoder, infer_raw, backend = shared_encoder
    else:
        encoder = build_dinomaly_encoder()
        sample = torch.from_numpy(np.stack([_read_norm_image(r["image_path"], size) for r in records[:batch_size]])).contiguous()
        infer_raw, backend = accelerate(Frozen(encoder).eval(), sample, "auto")

    net = build_trainable_model(mcfg, encoder=encoder).eval()
    missing, extra = net.load_state_dict(ck["model"], strict=False)
    if extra or any(not k.startswith("encoder.") for k in missing):
        raise ValueError(f"Bad checkpoint {ckpt_path}: missing={missing}, extra={extra}")

    def compute_batch(part: list[dict]) -> torch.Tensor:
        arr = np.stack([_read_norm_image(r["image_path"], size) for r in part]).astype(np.float32)
        return infer_raw(torch.from_numpy(arr).contiguous())

    if use_eval_cache:
        cache = make_eval_cache(namespace, backend, batch_size, compute_batch, allow_write=True)
        get_feats = cache
    else:
        cache = None
        get_feats = compute_batch

    shallow_list = []
    deep_list = []
    cov_list = []
    t_dec = 0.0
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            part = records[i : i + batch_size]
            feats = get_feats(part)
            t1 = time.perf_counter()
            en, de = net(feats)
            ms, md = compute_level_maps(en, de)
            t_dec += time.perf_counter() - t1
            shallow_list.append(ms)
            deep_list.append(md)
            for r in part:
                cov_list.append(patch_coverage_mask(r, size=size))

    return {
        "ckpt_path": str(ckpt_path),
        "arch": mcfg.arch,
        "backend": backend,
        "shallow": np.concatenate(shallow_list, axis=0),
        "deep": np.concatenate(deep_list, axis=0),
        "cov": np.stack(cov_list, axis=0),
        "eval_wall_s": round(time.perf_counter() - t0, 3),
        "decoder_s": round(t_dec, 3),
        "cache_stats": cache.stats() if cache else None,
    }


def route_records_with_frozen_router(
    records: list[dict],
    *,
    router_path: Path = LOCAL / "router" / "router.pt",
    device: str = "auto",
    batch_size: int = 2,
) -> dict:
    """Predict product category and cosine margins using the frozen 10-ref/class router."""
    rk = torch.load(router_path, map_location="cpu", weights_only=False)
    classes: list[str] = rk["classes"]
    centers: torch.Tensor = rk["centers"]  # [19, D]
    encoder = build_dinomaly_encoder()
    sample = torch.from_numpy(np.stack([_read_norm_image(r["image_path"], 252) for r in records[:batch_size]])).contiguous()
    infer_enc, backend = accelerate(encoder.eval(), sample, device)

    preds = []
    top1_sims = []
    margins = []
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            part = records[i : i + batch_size]
            arr = np.stack([_read_norm_image(r["image_path"], 252) for r in part]).astype(np.float32)
            emb = F.normalize(infer_enc(torch.from_numpy(arr).contiguous()), dim=1)
            sims = emb @ centers.T  # [B, 19]
            top2 = torch.topk(sims, 2, dim=1)
            for j in range(len(part)):
                idx = int(top2.indices[j, 0].item())
                s1 = float(top2.values[j, 0].item())
                s2 = float(top2.values[j, 1].item())
                preds.append(classes[idx])
                top1_sims.append(s1)
                margins.append(s1 - s2)
    true_cats = [r["category"] for r in records]
    acc = float(np.mean([p == t for p, t in zip(preds, true_cats)])) if records else None
    return {
        "backend": backend,
        "router_manifest": rk["manifest"],
        "pred_categories": preds,
        "top1_sims": top1_sims,
        "margins": margins,
        "accuracy": acc,
        "misroutes": sum(p != t for p, t in zip(preds, true_cats)),
    }


def evaluate_maps(
    records: list[dict],
    maps_bundle: dict,
    scoring_cfg: ScoringConfig,
    *,
    normalizer_stats: dict | None = None,
    compute_pixel: bool = True,
    pixel_per_category: bool = True,
) -> dict:
    """Compute pooled, macro, per-category, defect-type, and stratum metrics from raw maps."""
    fused_18, raw_scores = score_maps(
        maps_bundle["shallow"],
        maps_bundle["deep"],
        maps_bundle["cov"],
        scoring_cfg,
    )
    cats = [r["category"] for r in records]
    scores = apply_score_normalizer(raw_scores, cats, normalizer_stats or {}, scoring_cfg.norm_mode)
    y_true = np.array([int(r["label"]) for r in records], dtype=np.int32)
    strata = np.array([r.get("stratum", "clean" if r["label"] == 0 else "real") for r in records])
    dtypes = np.array([r.get("defect_type", "clean" if r["label"] == 0 else "real") for r in records])
    cat_arr = np.array(cats)

    pooled_img = compute_image_metrics(y_true, scores)

    # Small/tiny pooled diagnostics (clean + tiny/small positives)
    tiny_small_mask = (y_true == 0) | np.isin(strata, ["tiny", "small"])
    tiny_small_img = compute_image_metrics(y_true[tiny_small_mask], scores[tiny_small_mask])

    by_type = {}
    for dt in sorted(set(dtypes) - {"clean"}):
        m = (y_true == 0) | (dtypes == dt)
        by_type[dt] = compute_image_metrics(y_true[m], scores[m])

    # Pre-load 252 valid & GT masks only when computing pixel metrics
    maps_252 = []
    masks_252 = []
    valids_252 = []
    if compute_pixel:
        for i, r in enumerate(records):
            vm = pixel_valid_mask(r, size=252)
            maps_252.append(upsample_map_252(fused_18[i], vm))
            valids_252.append(vm)
            if r.get("mask_path"):
                mk = cv2.imread(r["mask_path"], cv2.IMREAD_UNCHANGED)
                if mk is None:
                    raise ValueError(f"Missing mask: {r['mask_path']}")
                if mk.ndim == 3:
                    mk = mk[:, :, :3].max(2)
                mk_bin = (mk > 0).astype(np.uint8) * 255
                mk_252 = cv2.resize(mk_bin, (252, 252), interpolation=cv2.INTER_NEAREST)
                masks_252.append(mk_252)
            else:
                masks_252.append(np.zeros((252, 252), dtype=np.uint8))

    per_cat: dict[str, dict] = {}
    for c in sorted(set(cats)):
        idx = np.where(cat_arr == c)[0]
        entry = compute_image_metrics(y_true[idx], scores[idx])
        if compute_pixel and pixel_per_category:
            pm = compute_region_aupro_and_pixel_metrics(
                [maps_252[j] for j in idx],
                [masks_252[j] for j in idx],
                [valids_252[j] for j in idx],
                num_thresholds=120,
            )
            entry.update(pm)
        per_cat[c] = entry

    def _macro(key: str) -> float | None:
        vals = [v[key] for v in per_cat.values() if v.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    macro = {
        "img_auroc": _macro("auroc"),
        "img_ap": _macro("ap"),
        "img_f1_max": _macro("f1_max"),
        "img_recall_1fpr": _macro("recall_1fpr"),
        "img_recall_5fpr": _macro("recall_5fpr"),
        "pixel_auroc": _macro("pixel_auroc") if compute_pixel else None,
        "pixel_ap": _macro("pixel_ap") if compute_pixel else None,
        "aupro_30": _macro("aupro_30") if compute_pixel else None,
        "aupro_05": _macro("aupro_05") if compute_pixel else None,
    }

    pooled_pixel = (
        compute_region_aupro_and_pixel_metrics(maps_252, masks_252, valids_252, num_thresholds=160)
        if compute_pixel and not pixel_per_category
        else None
    )

    return {
        "scoring": {
            "level_weights": list(scoring_cfg.level_weights),
            "agg": scoring_cfg.agg,
            "smooth_sigma": scoring_cfg.smooth_sigma,
            "min_valid_cov": scoring_cfg.min_valid_cov,
            "norm_mode": scoring_cfg.norm_mode,
        },
        "macro": macro,
        "pooled_image": pooled_img,
        "pooled_tiny_small": tiny_small_img,
        "pooled_pixel": pooled_pixel,
        "by_defect_type": by_type,
        "per_category": per_cat,
        "raw_scores": raw_scores,
        "scores": scores,
        "fused_18": fused_18,
    }


def save_heatmap_panel(
    records: list[dict],
    fused_18: np.ndarray,
    scores: np.ndarray,
    out_path: Path,
    *,
    title: str,
    indices: list[int],
) -> None:
    """Save a paired visualization grid: Original | GT Mask | Anomaly Overlay | Raw Map."""
    n = len(indices)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 4, figsize=(11, 2.7 * n), squeeze=False)
    for row_i, idx in enumerate(indices):
        r = records[idx]
        bgr = cv2.imread(r["image_path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(cv2.resize(bgr, (252, 252), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        vm = pixel_valid_mask(r, 252)
        amap = upsample_map_252(fused_18[idx], vm)
        vmax = max(float(amap.max()), 1e-4)
        norm = np.clip(amap / vmax, 0.0, 1.0)
        heat = cv2.cvtColor(cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        overlay = (0.55 * rgb.astype(np.float32) + 0.45 * heat.astype(np.float32)).astype(np.uint8)
        if r.get("mask_path"):
            mk = cv2.imread(r["mask_path"], cv2.IMREAD_UNCHANGED)
            if mk.ndim == 3:
                mk = mk[:, :, :3].max(2)
            mk_252 = cv2.resize((mk > 0).astype(np.uint8) * 255, (252, 252), interpolation=cv2.INTER_NEAREST)
        else:
            mk_252 = np.zeros((252, 252), dtype=np.uint8)

        tag = f"{r['category']} | {'DEF' if r['label'] else 'OK'} ({r.get('defect_type','')}) s={scores[idx]:.3f}"
        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(tag, fontsize=8)
        axes[row_i, 1].imshow(mk_252, cmap="gray", vmin=0, vmax=255)
        axes[row_i, 1].set_title("GT Mask (252)", fontsize=8)
        axes[row_i, 2].imshow(overlay)
        axes[row_i, 2].set_title(f"Overlay (max={vmax:.3f})", fontsize=8)
        axes[row_i, 3].imshow(amap, cmap="inferno", vmin=0.0, vmax=max(vmax, 0.1))
        axes[row_i, 3].set_title("Valid Map (pad=0)", fontsize=8)
        for col in range(4):
            axes[row_i, col].axis("off")

    fig.suptitle(title, fontsize=11, y=0.998)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def export_compact_dinomaly_openvino(ckpt_path: Path, out_dir: Path, sample_img_paths: list[str]) -> dict:
    """Export compact Dinomaly decoder (features -> shallow, deep maps) to ONNX & OpenVINO FP32 IR.

    Also verifies PyTorch vs OpenVINO CPU & Iris Xe parity and warm latency.
    Note: The frozen DINOv2 encoder already exports via `pipeline.local_data.accelerate`.
    """
    import openvino as ov

    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_dict = ck["config"]["experiment"]["model"]
    m_dict = {**m_dict, "head_indices": tuple(m_dict["head_indices"])}
    mcfg = ModelConfig(**m_dict)
    encoder = build_dinomaly_encoder()
    net = build_trainable_model(mcfg, encoder=encoder).eval()
    net.load_state_dict(ck["model"], strict=False)

    # Export decoder-only wrapper taking [3, 1, 329, 384] features via torch.export -> ov.convert_model.
    # Replaces 3-operand torch.einsum in LinearAttention2 on this instance only to avoid
    # OpenVINO 2026.5.1 EinsumDecomposition failure on legacy ONNX opset-17 graphs.
    import types

    from models.vision_transformer import LinearAttention2

    class DecoderExport(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, features):
            en, de = self.core(features)
            return de[0], de[1]

    def _lin_attn_ov_safe(self, x, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.matmul(k.transpose(-2, -1), v)
        z = 1.0 / (q * k.sum(dim=-2, keepdim=True)).sum(dim=-1, keepdim=True)
        out = (torch.matmul(q, kv) * z).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out)), kv

    dec_wrap = DecoderExport(net).eval()
    frozen_enc = Frozen(encoder).eval()
    feat_examples = []
    with torch.no_grad():
        for p in sample_img_paths[:6]:
            xb = torch.from_numpy(_read_norm_image(p, 252)[None]).contiguous()
            feat_examples.append(frozen_enc(xb).contiguous())
        # Reference outputs BEFORE patching LinearAttention2 (verifies mathematical equivalence)
        refs = [dec_wrap(f) for f in feat_examples]

    for m in net.modules():
        if isinstance(m, LinearAttention2):
            m.forward = types.MethodType(_lin_attn_ov_safe, m)

    xml_path = out_dir / "decoder_ov.xml"
    core = ov.Core()
    ir = ov.convert_model(torch.export.export(dec_wrap, (feat_examples[0],)))
    ov.save_model(ir, str(xml_path), compress_to_fp16=False)

    parity: dict = {
        "arch": mcfg.arch,
        "export_method": "torch.export + ov.convert_model (OV-safe matmul LinearAttention2)",
        "n_examples": len(feat_examples),
        "devices": {},
    }
    for dev in ("CPU", "GPU"):
        if dev not in core.available_devices:
            continue
        cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}
        if dev == "GPU":
            cfg["CACHE_DIR"] = "ov_cache"
        compiled = core.compile_model(str(xml_path), dev, cfg)
        compiled([feat_examples[0].numpy()])  # warmup
        errs = []
        times_ms = []
        for i in range(max(20, len(feat_examples))):
            idx = i % len(feat_examples)
            t0 = time.perf_counter()
            res = compiled([feat_examples[idx].numpy()])
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            e0 = float(np.max(np.abs(res[0] - refs[idx][0].numpy())))
            e1 = float(np.max(np.abs(res[1] - refs[idx][1].numpy())))
            errs.append(max(e0, e1))
        parity["devices"][dev] = {
            "decoder_max_abs_err": max(errs),
            "decoder_warm_p50_ms": round(float(np.median(times_ms)), 3),
            "decoder_warm_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "passed_1e3": bool(max(errs) < 1e-3),
        }

    enc_xml = out_dir / "encoder_ov.xml"
    sample_x = torch.from_numpy(_read_norm_image(sample_img_paths[0], 252)[None]).contiguous()
    enc_ir = ov.convert_model(torch.export.export(frozen_enc, (sample_x,)))
    ov.save_model(enc_ir, str(enc_xml), compress_to_fp16=False)
    for dev in ("CPU", "GPU"):
        if dev not in core.available_devices:
            continue
        cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}
        if dev == "GPU":
            cfg["CACHE_DIR"] = "ov_cache"
        enc_c = core.compile_model(str(enc_xml), dev, cfg)
        dec_c = core.compile_model(str(xml_path), dev, cfg)
        x_np = sample_x.numpy()
        _ = dec_c([enc_c([x_np])[0]])
        e2e_ms = []
        for _ in range(15):
            t0 = time.perf_counter()
            f_np = enc_c([x_np])[0]
            _ = dec_c([f_np])
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        parity["devices"][dev]["e2e_warm_p50_ms"] = round(float(np.median(e2e_ms)), 3)
        parity["devices"][dev]["e2e_warm_p95_ms"] = round(float(np.percentile(e2e_ms, 95)), 3)

    write_json_atomic(out_dir / "parity.json", parity)
    return parity


def write_comparison_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def assert_test_lock_and_unused(run_ids: list[str]) -> dict:
    if not LOCK_PATH.exists():
        raise PermissionError(f"Missing {LOCK_PATH}; cannot access reserved test split before locking.")
    lock = read_json(LOCK_PATH)
    locked_ids = [m["run_id"] for m in lock["models"]]
    if set(run_ids) != set(locked_ids):
        raise ValueError(f"Requested test run_ids {run_ids} != locked {locked_ids}")
    if TEST_MARKER_PATH.exists():
        raise PermissionError(f"Reserved test set was ALREADY consumed ({TEST_MARKER_PATH})!")
    return lock


def load_reserved_records(role: str) -> list[dict]:
    """Load calibration or test records formatted identically to synthetic manifest entries."""
    if role == "calibration":
        rows, _ = load_known_manifests(("calibration",), allow_calibration=True)
    elif role == "test":
        rows, _ = load_known_manifests(("test",), allow_test=True)
    else:
        raise ValueError(role)
    formatted = []
    for r in rows:
        formatted.append(
            {
                "sample_id": r["id"],
                "orig_id": r["id"],
                "group": role,
                "source": r["source"],
                "category": r["category"],
                "label": int(r["label"]),
                "defect_type": r["tag"],
                "requested_tier": "real",
                "stratum": "clean" if r["label"] == 0 else _real_size_stratum(r),
                "image_path": str(DATA_OUT / r["image"]),
                "mask_path": str(DATA_OUT / r["mask"]) if r["mask"] else "",
                "content_sha": r["sha256"],
                "box": r["box"],
                "target": r["target"],
                "width": r["width"],
                "height": r["height"],
                "raw": r["raw"],
                "canvas_area": int(r["mask_area"]),
            }
        )
    return formatted


def _real_size_stratum(r: dict) -> str:
    """Predeclared size stratum for real test defects using relative content area (no scores!)."""
    _, _, a, b = r["box"]
    frac = float(r["mask_area"]) / max(1.0, float(a * b))
    if frac <= 0.002:
        return "tiny"
    if frac <= 0.01:
        return "small"
    return "medium"
