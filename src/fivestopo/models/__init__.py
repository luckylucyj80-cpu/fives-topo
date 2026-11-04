"""
模型入口（任务 B2，SPEC 4.4）

build_model(name) 返回 nn.Module：输入 [N,1,H,W]，输出 [N,1,H,W] logits（未 sigmoid）。
unet、frunet 在训练和 eval 模式下都只返回一个 Tensor。
"""
from __future__ import annotations

from torch import nn

from fivestopo.models.frunet import FR_UNet
from fivestopo.models.unet import UNet

MODELS = ("unet", "frunet", "wnet")


def build_model(name: str, in_ch: int = 1, out_ch: int = 1) -> nn.Module:
    if name == "unet":
        return UNet(in_ch=in_ch, out_ch=out_ch, base=32)
    if name == "frunet":
        return FR_UNet(num_classes=out_ch, num_channels=in_ch)
    if name == "wnet":
        raise NotImplementedError("W-Net 为可选项，需要 lwnet-master 的 models/ 源码")
    raise ValueError(f"未知模型 {name!r}，可选 {MODELS}")