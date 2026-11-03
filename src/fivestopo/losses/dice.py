"""
标准 Dice Loss
公式：Dice = 2 * |pred ∩ target| / (|pred| + |target|)
Loss = 1 - Dice
"""
import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation

    Args:
        smooth: 平滑项，避免分母为0，默认1.0
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算 Dice Loss

        Args:
            pred: 预测概率图 [B, 1, H, W] 或 [B, H, W]，取值 [0, 1]
            target: 真值掩码 [B, 1, H, W] 或 [B, H, W]，取值 {0, 1}

        Returns:
            loss: 标量 Tensor
        """
        # 统一形状为 [B, H, W]
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if target.dim() == 4:
            target = target.squeeze(1)

        # 确保target是float
        target = target.float()

        # 展平为 [B, H*W]
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)

        # 计算交集和并集
        intersection = (pred * target).sum(dim=1)  # [B]
        pred_sum = pred.sum(dim=1)  # [B]
        target_sum = target.sum(dim=1)  # [B]

        # Dice系数
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)

        # 返回平均loss
        return (1.0 - dice).mean()


def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """
    函数式接口

    Args:
        pred: 预测概率图 [B, 1, H, W] 或 [B, H, W]
        target: 真值掩码 [B, 1, H, W] 或 [B, H, W]
        smooth: 平滑项

    Returns:
        loss: 标量
    """
    loss_fn = DiceLoss(smooth=smooth)
    return loss_fn(pred, target)