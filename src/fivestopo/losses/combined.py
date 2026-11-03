"""
组合损失：Dice + Centerline Dice
L = (1 - α) * Dice + α * CL-Dice
"""
import torch
import torch.nn as nn

from .dice import DiceLoss
from .centerline_dice import CenterlineDiceLoss


class CombinedLoss(nn.Module):
    """
    组合损失函数

    Args:
        alpha: CL-Dice的权重，取值 [0, 1]
               alpha=0 时等价于纯Dice Loss
               alpha=1 时等价于纯CL-Dice Loss
        smooth: 平滑项
        skeleton_iterations: 骨架化迭代次数
    """

    def __init__(
            self,
            alpha: float = 0.5,
            smooth: float = 1.0,
            skeleton_iterations: int = 10
    ):
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError(f"alpha必须在[0, 1]范围内，当前值: {alpha}")

        self.alpha = alpha
        self.dice_loss = DiceLoss(smooth=smooth)
        self.cl_dice_loss = CenterlineDiceLoss(
            smooth=smooth,
            skeleton_iterations=skeleton_iterations
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算组合损失

        Args:
            pred: 预测概率图 [B, 1, H, W] 或 [B, H, W]
            target: 真值掩码 [B, 1, H, W] 或 [B, H, W]

        Returns:
            loss: 标量
        """
        dice = self.dice_loss(pred, target)
        cl_dice = self.cl_dice_loss(pred, target)

        return (1 - self.alpha) * dice + self.alpha * cl_dice


def combined_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        alpha: float = 0.5,
        smooth: float = 1.0,
        skeleton_iterations: int = 10
) -> torch.Tensor:
    """函数式接口"""
    loss_fn = CombinedLoss(
        alpha=alpha,
        smooth=smooth,
        skeleton_iterations=skeleton_iterations
    )
    return loss_fn(pred, target)