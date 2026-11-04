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
        batch_dice: False 时每张图分别计算后取平均；
                    True 时把整个 batch 的像素合在一起计算一次（B3，build_loss 使用）
    """

    def __init__(self, smooth: float = 1.0, batch_dice: bool = False):
        super().__init__()
        self.smooth = smooth
        self.batch_dice = batch_dice

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                fov: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            pred: 预测概率图 [B, 1, H, W] 或 [B, H, W]，取值 [0, 1]
            target: 真值掩码 [B, 1, H, W] 或 [B, H, W]，取值 {0, 1}
            fov: 可选，形状同 target；给出时 FOV 外不计损失

        Returns:
            loss: 标量 Tensor
        """
        # 统一形状为 [B, H, W]
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if target.dim() == 4:
            target = target.squeeze(1)

        # 一律在 float32 下求和，避免混合精度下 float16 溢出
        pred = pred.float()
        target = target.float()

        if fov is not None:
            if fov.dim() == 4:
                fov = fov.squeeze(1)
            fov = fov.float()
            pred = pred * fov
            target = target * fov

        # 展平为 [B, H*W]，batch_dice 时为 [1, B*H*W]
        n = 1 if self.batch_dice else pred.size(0)
        pred = pred.reshape(n, -1)
        target = target.reshape(n, -1)

        # 计算交集和并集
        intersection = (pred * target).sum(dim=1)
        pred_sum = pred.sum(dim=1)
        target_sum = target.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        return (1.0 - dice).mean()


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1.0,
    fov: torch.Tensor | None = None,
) -> torch.Tensor:
    """函数式接口"""
    return DiceLoss(smooth=smooth)(pred, target, fov)