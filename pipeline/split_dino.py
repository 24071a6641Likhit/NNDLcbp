"""Dinomaly frozen features and differentiable decoder for local execution."""

import math

import torch
from torch import nn


class Frozen(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        layers = []
        for i in range(10):
            x = self.encoder.blocks[i](x)
            if i >= 2:
                layers.append(x)
        return torch.stack(
            [torch.stack(group).mean(0) for group in [layers, layers[:4], layers[4:]]]
        )


def decode(net, features):
    x, a, b = features.unbind()
    side = math.isqrt(x.size(1) - 5)
    for layer in net.bottleneck:
        x = layer(x)
    outputs = []
    for layer in net.decoder:
        x = layer(x, attn_mask=None)
        outputs.insert(0, x)

    def maps(ls):
        return [
            v[:, 5:].transpose(1, 2).reshape(len(v), 384, side, side).contiguous()
            for v in ls
        ]

    return maps([a, b]), maps(
        [net.fuse_feature(outputs[:4]), net.fuse_feature(outputs[4:])]
    )
