"""Configurable Dinomaly decoder variants and intermediate Conv-VAE profile."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..compact import SmallDino, SmallVAE
from ..dinomaly import build as build_reference_dinomaly
from ..local_data import ASSETS
from .config import ModelConfig


class ConfigurableDino(nn.Module):
    """Frozen DINOv2 target interface with configurable narrow linear-attention decoder.

    Matches SmallDino's exact target/output contract:
    - Input features: tensor of shape [3, B, 5 + S*S, 384] where:
        features[0] = bottleneck input (mean of layers 2..9)
        features[1] = shallower target (mean of layers 2..5) -> en[0]
        features[2] = deeper target    (mean of layers 6..9) -> en[1]
    - Projection heads attach at `head_indices`:
        head_indices[0] (earliest block, e.g. 0) -> deeper target (en[1])
        head_indices[1] (final block, e.g. 2)    -> shallower target (en[0])
      By prepending (`out.insert(0, ...)`) in forward order, outputs are returned as
      ([en_shallow, en_deep], [de_shallow, de_deep]), matching SmallDino & ViTill!
    """

    def __init__(self, encoder: nn.Module, cfg: ModelConfig):
        super().__init__()
        import sys

        pyz = str(ASSETS / "dinomaly.pyz")
        if pyz not in sys.path:
            sys.path.insert(0, pyz)
        from models.vision_transformer import Block, LinearAttention2, bMlp

        if len(cfg.head_indices) != 2:
            raise ValueError(f"Expected 2 head indices, got {cfg.head_indices}")
        if not (0 <= cfg.head_indices[0] < cfg.head_indices[1] < cfg.decoder_blocks):
            raise ValueError(
                f"Invalid head_indices {cfg.head_indices} for {cfg.decoder_blocks} blocks"
            )
        if cfg.decoder_dim % cfg.num_heads != 0:
            raise ValueError(f"dim {cfg.decoder_dim} not divisible by heads {cfg.num_heads}")

        self.encoder = encoder
        self.cfg = cfg
        self.head_indices = cfg.head_indices
        self.bottleneck = bMlp(
            384,
            cfg.bottleneck_hidden,
            cfg.decoder_dim,
            drop=cfg.dropout,
        )
        self.decoder = nn.ModuleList(
            [
                Block(
                    dim=cfg.decoder_dim,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    qkv_bias=True,
                    attn=LinearAttention2,
                )
                for _ in range(cfg.decoder_blocks)
            ]
        )
        self.heads = nn.ModuleList([nn.Linear(cfg.decoder_dim, 384) for _ in range(2)])
        if cfg.init_mode == "trunc_normal":
            for m in nn.ModuleList([self.bottleneck, self.decoder, self.heads]).modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        elif cfg.init_mode != "default":
            raise ValueError(f"Unknown init_mode: {cfg.init_mode}")

    def forward(self, features: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        x, shallow_t, deep_t = features.unbind(dim=0)
        side = math.isqrt(x.size(1) - 5)
        if side * side + 5 != x.size(1):
            raise ValueError(f"Unexpected token count {x.size(1)}; expected 5 + S^2")

        def grid(v: torch.Tensor) -> torch.Tensor:
            return v[:, 5:].transpose(1, 2).reshape(len(v), 384, side, side).contiguous()

        x = self.bottleneck(x)
        head_map = {blk_idx: h_idx for h_idx, blk_idx in enumerate(self.head_indices)}
        out: list[torch.Tensor] = []
        for i, block in enumerate(self.decoder):
            x = block(x)
            if i in head_map:
                out.insert(0, grid(self.heads[head_map[i]](x)))
        # out = [pred_shallow (from final head), pred_deep (from first head)]
        return [grid(shallow_t), grid(deep_t)], out


class MidVAE(SmallVAE):
    """252px Conv-VAE with 7x7 latent grid, learned reconstruction to 126x126, and 2x upsample.

    Encoder matches SmallVAE (252 -> 63 -> 21 -> 7, 16-channel posterior mean/logvar).
    Decoder reconstructs with learned layers up to 126x126 (7 -> 21 -> 42 -> 126) and
    applies a final 2x bilinear upsample to 252x252.
    """

    def __init__(self):
        nn.Module.__init__(self)
        self.enc = nn.Sequential(
            nn.Conv2d(3, 24, 4, 4),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, 5, 3, 1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, 5, 3, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 32, 1),
        )
        # 7 -> 21 -> 42 -> 126 (PixelShuffle(3)) -> 252 (bilinear 2x)
        self.dec = nn.Sequential(
            nn.Conv2d(16, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Upsample(scale_factor=3, mode="nearest"),  # 21x21
            nn.Conv2d(48, 40, 3, padding=1),
            nn.GroupNorm(8, 40),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 42x42
            nn.Conv2d(40, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 24, 3, padding=1),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
            nn.Conv2d(24, 27, 1),
            nn.PixelShuffle(3),  # 126x126 RGB
            nn.Sigmoid(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 252x252
        )


def build_dinomaly_encoder() -> nn.Module:
    """Load the pinned frozen DINOv2 ViT-S/14 Reg4 encoder (CPU, eval mode)."""
    return build_reference_dinomaly(ASSETS).encoder.eval()


def build_trainable_model(cfg: ModelConfig, encoder: nn.Module | None = None) -> nn.Module:
    if cfg.family == "dinomaly":
        if encoder is None:
            encoder = build_dinomaly_encoder()
        if cfg.arch == "2x96":
            return SmallDino(encoder)
        return ConfigurableDino(encoder, cfg)
    if cfg.family == "vae":
        if cfg.arch == "compact2":
            return SmallVAE()
        if cfg.arch == "mid126":
            return MidVAE()
        raise ValueError(f"Unknown VAE arch: {cfg.arch}")
    raise ValueError(f"Unknown model family: {cfg.family}")


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
