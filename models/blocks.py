"""Residual blocks, embedding, and stages for HybridRSC."""
# Copyright (c) 2026 JinboLv
# SPDX-License-Identifier: MIT
from torch import nn

from .mixers import Attention, GatedLocalMixer


class DropPath(nn.Module):
    def __init__(self, probability=0.0):
        super().__init__()
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0:
            return x
        keep = 1 - self.probability
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask.div_(keep)


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_down = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32, eps=1e-4), nn.ReLU(),
            nn.Conv2d(32, dim, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dim, eps=1e-4), nn.ReLU(),
        )

    def forward(self, x):
        return self.conv_down(x)


class ConvBlock(nn.Module):
    def __init__(self, dim, drop_path):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(dim)
        self.act1 = nn.GELU(approximate="tanh")
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        residual = self.norm2(self.conv2(self.act1(self.norm1(self.conv1(x)))))
        return x + self.drop_path(residual)


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 3 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(3 * dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MixerBlock(nn.Module):
    def __init__(self, dim, side, heads, use_attention, drop_path):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = Attention(dim, heads) if use_attention else GatedLocalMixer(dim, side)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x):
        x = x + self.drop_path(self.mixer(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Sequential(nn.Conv2d(dim, 2 * dim, 3, 2, 1, bias=False))

    def forward(self, x):
        return self.reduction(x)


class Stage(nn.Module):
    def __init__(self, dim, depth, side, heads, deep, downsample, rates):
        super().__init__()
        self.deep = deep
        self.blocks = nn.ModuleList([
            MixerBlock(dim, side, heads, index >= depth // 2, rates[index])
            if deep else ConvBlock(dim, rates[index])
            for index in range(depth)
        ])
        self.downsample = Downsample(dim) if downsample else nn.Identity()

    def forward(self, x):
        if self.deep:
            batch, channels, height, width = x.shape
            x = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        if self.deep:
            x = x.transpose(1, 2).reshape(batch, channels, height, width)
        return self.downsample(x)
