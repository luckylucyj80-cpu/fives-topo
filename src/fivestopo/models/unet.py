"""
经典 U-Net（任务 B2）

4 次下采样，通道 32-64-128-256-512；每层两次 3×3 卷积 + BatchNorm + ReLU。
上采样：双线性插值到跳连特征的尺寸，再用 1×1 卷积把通道数减半，与跳连特征拼接后做两次 3×3 卷积。
插值直接对齐到跳连尺寸，所以输入尺寸不要求是 16 的倍数。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, in_c: int, out_c: int):
        super().__init__(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.reduce = nn.Conv2d(in_c, out_c, 1)
        self.conv = DoubleConv(2 * out_c, out_c)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]
        self.inc = DoubleConv(in_ch, c[0])
        self.downs = nn.ModuleList(DoubleConv(c[i], c[i + 1]) for i in range(4))
        self.ups = nn.ModuleList(Up(c[i + 1], c[i]) for i in reversed(range(4)))
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(F.max_pool2d(skips[-1], 2)))
        x = skips.pop()
        for up in self.ups:
            x = up(x, skips.pop())
        return self.head(x)