"""
损失函数模块

提供：
- DiceLoss: 标准Dice损失
- CenterlineDiceLoss: 拓扑感知的CL-Dice损失
- CombinedLoss: 组合损失 (1-α)·Dice + α·CL-Dice
- build_loss: SPEC 4.4 的训练入口，输入 logits，带 FOV，按整个 batch 计算
"""
import torch
from torch import nn

from .dice import DiceLoss, dice_loss
from .centerline_dice import CenterlineDiceLoss, centerline_dice_loss
from .combined import CombinedLoss, combined_loss

LOSSES = ("dice", "dice_cldice", "skelrecall", "cbdice")


class _LogitLoss(nn.Module):
    """把 logits 转成概率后调用基于概率的损失；接口 loss_fn(logits, target, fov)"""

    def __init__(self, loss: nn.Module):
        super().__init__()
        self.loss = loss

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                fov: torch.Tensor) -> torch.Tensor:
        return self.loss(torch.sigmoid(logits.float()), target, fov)


def build_loss(name: str, alpha: float = 0.5, k: int = 10) -> nn.Module:
    """
    返回 loss_fn(logits [N,1,H,W], target [N,1,H,W] 0/1, fov [N,1,H,W] 0/1) -> 标量
    k 为软骨架迭代次数，只对 dice_cldice 有效。
    """
    if name == "dice":
        inner = DiceLoss(smooth=1.0, batch_dice=True)
    elif name == "dice_cldice":
        inner = CombinedLoss(alpha=alpha, smooth=1.0, skeleton_iterations=k, batch_dice=True)
    elif name in ("skelrecall", "cbdice"):
        raise NotImplementedError(f"{name} 将在 B10 实现")
    else:
        raise ValueError(f"未知损失 {name!r}，可选 {LOSSES}")
    return _LogitLoss(inner)


__all__ = [
    "DiceLoss",
    "dice_loss",
    "CenterlineDiceLoss",
    "centerline_dice_loss",
    "CombinedLoss",
    "combined_loss",
    "build_loss",
]