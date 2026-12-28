"""Padding-aware cosine losses, per-image hard-patch mining, and image weighting."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .config import LossConfig

EPS = 1e-12


def _weighted_cosine_loss_per_image(
    a: torch.Tensor,
    b: torch.Tensor,
    cov: torch.Tensor,
) -> torch.Tensor:
    """Compute 1 - cosine(sqrt(cov)*a, sqrt(cov)*b) per image with zero-norm guards.

    Mathematically equivalent to flattening sqrt(cov)*a and sqrt(cov)*b and applying
    1 - F.cosine_similarity, while guaranteeing:
    - Exact equivalence to standard flattened cosine when all patches have cov == 1
    - Exact 0 loss contribution and 0 gradient from empty patches (cov == 0)
    - Safe handling of zero norms without NaNs
    """
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError(f"Expected matching 4D tensors, got {a.shape} and {b.shape}")
    B, _, H, W = a.shape
    if cov.shape != (B, H, W):
        raise ValueError(f"Expected coverage shape {(B, H, W)}, got {cov.shape}")
    valid_sum = cov.sum(dim=(1, 2))
    if not bool((valid_sum > 0).all()):
        raise ValueError("Empty valid patch mask encountered in batch")

    w = cov.unsqueeze(1)  # [B, 1, H, W]
    dot = (w * (a * b).sum(dim=1, keepdim=True)).sum(dim=(1, 2, 3))
    na = (w * a.square().sum(dim=1, keepdim=True)).sum(dim=(1, 2, 3))
    nb = (w * b.square().sum(dim=1, keepdim=True)).sum(dim=(1, 2, 3))
    denom = (na * nb).clamp_min(EPS).sqrt()
    cos = (dot / denom).clamp(-1.0, 1.0)
    return 1.0 - cos


def _original_mining_mask(
    distance: torch.Tensor,
    valid: torch.Tensor | None,
    p: float,
) -> tuple[torch.Tensor, float]:
    """Batch-level hard-patch mining matching pipeline/dinomaly.py.

    When `valid` is provided, empty patches are excluded from top-k eligibility and
    always assigned weight 0.0 (never mined and never passing gradient).
    Returns (grad_factor [B, 1, H, W], selected_valid_fraction).
    """
    B, H, W = distance.shape
    if valid is None:
        flat = distance.flatten()
        k = max(1, int(flat.numel() * (1.0 - p)))
        thresh = torch.topk(flat, k).values[-1]
        easy = distance < thresh
        factor = torch.where(easy, 0.1, 1.0).to(distance.dtype)
        frac = float((~easy).float().mean().item())
        return factor.unsqueeze(1), frac

    valid_bool = valid.bool()
    n_valid = int(valid_bool.sum().item())
    if n_valid == 0:
        raise ValueError("Empty valid region in batch mining")
    valid_dists = distance[valid_bool]
    k = max(1, int(n_valid * (1.0 - p)))
    thresh = torch.topk(valid_dists, k).values[-1]
    hard = valid_bool & (distance >= thresh)
    factor = torch.zeros_like(distance)
    factor[valid_bool] = 0.1
    factor[hard] = 1.0
    frac = float(hard.sum().item()) / float(n_valid)
    return factor.unsqueeze(1), frac


def _per_image_mining_mask(
    distance: torch.Tensor,
    valid: torch.Tensor,
    p: float,
    easy_weight: float = 0.1,
) -> tuple[torch.Tensor, float]:
    """Per-image hard-patch selection over valid patches only.

    - Selects hardest k = max(1, int(math.ceil(n_valid * (1 - p))))?
      Wait: use max(1, int(n_valid * (1 - p))) so at p=0 all valid patches are hard,
      and as p grows at least 1 patch per nonempty image remains hard.
    - Ties at the k-th largest distance are ALL included as hard (distance >= thresh),
      guaranteeing deterministic tie handling and >= 1 hard patch per image.
    - Empty patches (not valid) strictly receive gradient factor 0.0.
    """
    B, H, W = distance.shape
    factor = torch.zeros_like(distance)
    total_hard = 0
    total_valid = 0
    for i in range(B):
        v = valid[i].bool()
        nv = int(v.sum().item())
        if nv == 0:
            raise ValueError(f"Empty valid region for image {i} in batch")
        vd = distance[i][v]
        k = max(1, int(round(nv * (1.0 - p)))) if p > 0.0 else nv
        k = min(k, nv)
        thresh = torch.topk(vd, k).values[-1]
        hard_i = v & (distance[i] >= thresh)
        factor[i][v] = easy_weight
        factor[i][hard_i] = 1.0
        total_hard += int(hard_i.sum().item())
        total_valid += nv
    return factor.unsqueeze(1), float(total_hard) / float(total_valid)


def compute_dinomaly_loss(
    en: list[torch.Tensor],
    de: list[torch.Tensor],
    cov: torch.Tensor,
    loss_cfg: LossConfig,
    *,
    global_step: int = 0,
    total_steps: int = 1,
    is_train: bool = False,
    image_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute Dinomaly reconstruction loss with optional padding, weighting, and mining.

    Returns (backward_loss, metric_loss, info_dict).
    Never registers gradient hooks during validation (`is_train=False`).
    """
    if len(en) != len(de) or not en:
        raise ValueError("Encoder/decoder feature lists must be nonempty and equal length")
    B, _, H, W = en[0].shape
    if cov.shape != (B, H, W):
        raise ValueError(f"Coverage shape {cov.shape} != {(B, H, W)}")
    if not torch.isfinite(cov).all() or bool((cov < 0).any()):
        raise ValueError("Invalid negative or nonfinite values in coverage mask")
    if image_weights is not None:
        if image_weights.shape != (B,):
            raise ValueError(f"image_weights shape {image_weights.shape} != {(B,)}")
        w_img = image_weights.to(device=en[0].device, dtype=en[0].dtype)
    else:
        w_img = torch.ones((B,), device=en[0].device, dtype=en[0].dtype)

    use_pad = loss_cfg.padding_aware
    all_valid = bool((cov >= 1.0 - 1e-6).all())
    valid_bool = (cov > loss_cfg.min_patch_cov) if use_pad else None

    if is_train:
        if loss_cfg.mining == "original":
            p = min(0.9, 0.9 * global_step / 1000.0)
        elif loss_cfg.mining == "gradual_per_image":
            ramp = max(1.0, loss_cfg.mining_ramp_frac * float(total_steps))
            p = loss_cfg.mining_max_p * min(1.0, float(global_step) / ramp)
        else:
            raise ValueError(f"Unknown mining mode: {loss_cfg.mining}")
    else:
        p = 0.0

    level_losses = []
    selected_fracs = []
    for a, b in zip(en, de):
        if is_train and b.requires_grad:
            with torch.no_grad():
                dist = 1.0 - F.cosine_similarity(a.detach(), b.detach(), dim=1)
                if loss_cfg.mining == "original":
                    factor, frac = _original_mining_mask(dist, valid_bool, p)
                else:
                    v_use = valid_bool if valid_bool is not None else torch.ones_like(dist, dtype=torch.bool)
                    factor, frac = _per_image_mining_mask(dist, v_use, p, loss_cfg.easy_grad_weight)
            # Single hook application, never double-weighted against cov
            b.register_hook(lambda grad, f=factor: grad * f)
            selected_fracs.append(frac)

        if not use_pad or all_valid:
            # Exact original flattened cosine path for guaranteed equivalence
            per_img = 1.0 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)
        else:
            per_img = _weighted_cosine_loss_per_image(a, b, cov)

        level_losses.append((per_img * w_img).mean())

    loss = sum(level_losses) / len(level_losses)
    info = {
        "mining_p": float(p),
        "selected_frac": float(sum(selected_fracs) / len(selected_fracs)) if selected_fracs else 1.0,
        "all_valid": all_valid,
    }
    return loss, loss.detach(), info
