"""Two-dimensional gated local mixing and multi-head attention."""
# Copyright (c) 2026 JinboLv
# SPDX-License-Identifier: MIT
from torch import nn
from torch.nn import functional as F


class GatedLocalMixer(nn.Module):
    def __init__(self, dim, side):
        super().__init__()
        self.side = side
        hidden = dim * 3 // 4
        self.input = nn.Linear(dim, 2 * hidden)
        self.local = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.output = nn.Linear(hidden, dim)
        nn.init.trunc_normal_(self.local.weight, std=0.02)
        nn.init.zeros_(self.local.bias)

    def forward(self, x):
        gate, value = self.input(x).chunk(2, dim=-1)
        grid = value.transpose(1, 2).reshape(x.shape[0], -1, self.side, self.side)
        value = self.local(grid).flatten(2).transpose(1, 2)
        return self.output(F.gelu(gate) * value)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, length, channels = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, channels // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, length, channels))
