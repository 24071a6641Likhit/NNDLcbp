"""Experimental 252px models. Their weights are separate from reference checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F

from .train import VAE


class SmallVAE(VAE):
    def __init__(self):
        nn.Module.__init__(self)
        # 252 -> 63 -> 21 -> 7. Use a smooth low-resolution decoder.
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
        self.dec = nn.Sequential(
            nn.Conv2d(16, 48, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=3, mode="nearest"),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 27, 1),
            nn.PixelShuffle(3),
            nn.Sigmoid(),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        )


def sparse_ssim_loss(x, y, mask):
    # Full-resolution L1, SSIM at quarter resolution.
    l1 = ((x - y).abs() * mask).sum() / (3 * mask.sum())
    low = F.avg_pool2d(torch.cat([x, y, mask], 1), 4, 4)
    x, y, weight = low[:, :3], low[:, 3:6], low[:, 6:]
    a, b, xx, yy, xy = F.avg_pool2d(
        torch.cat([x, y, x * x, y * y, x * y], 1), 3, 1, 1, count_include_pad=False
    ).chunk(5, 1)
    ssim = ((2 * a * b + 0.0001) * (2 * (xy - a * b) + 0.0009)) / (
        (a * a + b * b + 0.0001) * (xx - a * a + yy - b * b + 0.0009)
    )
    return l1 + 0.35 * ((1 - ssim) * weight).sum() / (3 * weight.sum())


class SmallDino(nn.Module):
    """Same frozen features, two narrow linear-attention blocks and two projection heads."""

    def __init__(self, encoder):
        super().__init__()
        from models.vision_transformer import Block, LinearAttention2, bMlp

        self.encoder = encoder
        self.bottleneck = bMlp(384, 192, 96, drop=0.2)
        self.decoder = nn.ModuleList(
            [
                Block(
                    dim=96,
                    num_heads=3,
                    mlp_ratio=2.0,
                    qkv_bias=True,
                    attn=LinearAttention2,
                )
                for _ in range(2)
            ]
        )
        self.heads = nn.ModuleList([nn.Linear(96, 384) for _ in range(2)])

    def forward(self, features):
        x, a, b = features.unbind()
        x = self.bottleneck(x)

        def grid(v):
            return v[:, 5:].transpose(1, 2).reshape(len(v), 384, 18, 18).contiguous()

        out = []
        for block, head in zip(self.decoder, self.heads):
            x = block(x)
            out.insert(0, grid(head(x)))
        return [grid(a), grid(b)], out
