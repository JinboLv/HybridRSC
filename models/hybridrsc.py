"""HybridRSC T/S/M/L for 27-class road-surface classification."""
# Copyright (c) 2026 JinboLv
# SPDX-License-Identifier: MIT
import torch
from torch import nn

from .blocks import PatchEmbed, Stage


VARIANTS = {
    "T": (20, (2, 4)),
    "S": (24, (3, 6)),
    "M": (32, (4, 8)),
    "L": (48, (6, 12)),
}


class Backbone(nn.Module):
    def __init__(self, dim, heads, drop_path_rate):
        super().__init__()
        self.patch_embed = PatchEmbed(dim)
        depths = (2, 2, 6, 4)
        rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.levels = nn.ModuleList([
            Stage(dim * 2 ** index, depth, 56 // 2 ** index,
                  heads[max(0, index - 2)], index >= 2, index < 3,
                  rates[sum(depths[:index]):sum(depths[:index + 1])])
            for index, depth in enumerate(depths)
        ])
        self.norm = nn.BatchNorm2d(8 * dim)

    def forward(self, x):
        x = self.patch_embed(x)
        for level in self.levels:
            x = level(x)
        return self.norm(x).mean((2, 3))


class HybridRSC(nn.Module):
    """Create a T, S, M, or L model; forward returns unnormalized class logits."""
    def __init__(self, variant="M", drop_path_rate=0.1):
        super().__init__()
        self.variant = variant.upper()
        if self.variant not in VARIANTS:
            raise ValueError(f"Choose one of {tuple(VARIANTS)}")
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1)")
        dim, heads = VARIANTS[self.variant]
        self.backbone = Backbone(dim, heads, drop_path_rate)
        self.head = nn.Linear(8 * dim, 27)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError("Expected RGB images with shape (B, 3, 224, 224)")
        return self.head(self.backbone(images))
