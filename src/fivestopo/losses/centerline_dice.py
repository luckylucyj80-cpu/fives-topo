"""
Centerline Dice Loss (clDice)
参考：Shit et al., clDice - a Novel Topology-Preserving Loss Function
for Tubular Structure Segmentation, CVPR 2021；软骨架实现同官方仓库 jocpae/clDice
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    # 十字形结构元的软腐蚀：最小池化 = -maxpool(-x)
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(mask: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """
    可微软骨架。

    Args:
        mask: [B, H, W] 或 [B, 1, H, W]，取值 [0, 1]
        iterations: 迭代次数 k，应不小于血管最大半径（像素），
                    训练时从 thresholds.json 的 skel_iter_k 读取
    Returns:
        skeleton: 与输入同形状
    """
    squeeze = mask.dim() == 3
    img = mask.unsqueeze(1) if squeeze else mask

    skel = F.relu(img - _soft_open(img))
    for _ in range(iterations):
        img = _soft_erode(img)
        delta = F.relu(img - _soft_open(img))
        skel = skel + F.relu(delta - skel * delta)

    return skel.squeeze(1) if squeeze else skel


class CenterlineDiceLoss(nn.Module):
    """
    loss = 1 - clDice，clDice = 2·Tprec·Tsens / (Tprec + Tsens)。

    Args:
        smooth: 平滑项
        skeleton_iterations: 软骨架迭代次数 k
        batch_dice: False 时逐样本计算后取平均；True 时整个 batch 合在一起计算（B3，build_loss 使用）
    """

    def __init__(self, smooth: float = 1.0, skeleton_iterations: int = 10,
                 batch_dice: bool = False):
        super().__init__()
        self.smooth = smooth
        self.skeleton_iterations = skeleton_iterations
        self.batch_dice = batch_dice

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                fov: torch.Tensor | None = None) -> torch.Tensor:
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if target.dim() == 4:
            target = target.squeeze(1)
        pred = pred.float()
        target = target.float()

        if fov is not None:
            if fov.dim() == 4:
                fov = fov.squeeze(1)
            fov = fov.float()
            pred = pred * fov
            target = target * fov

        skel_pred = soft_skeletonize(pred, self.skeleton_iterations)
        skel_true = soft_skeletonize(target, self.skeleton_iterations)

        n = 1 if self.batch_dice else pred.size(0)
        p = pred.reshape(n, -1)
        t = target.reshape(n, -1)
        sp = skel_pred.reshape(n, -1)
        st = skel_true.reshape(n, -1)

        tprec = ((sp * t).sum(1) + self.smooth) / (sp.sum(1) + self.smooth)
        tsens = ((st * p).sum(1) + self.smooth) / (st.sum(1) + self.smooth)
        cl_dice = 2.0 * tprec * tsens / (tprec + tsens)

        return (1.0 - cl_dice).mean()


def centerline_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1.0,
    skeleton_iterations: int = 10,
    fov: torch.Tensor | None = None,
) -> torch.Tensor:
    """函数式接口"""
    return CenterlineDiceLoss(smooth, skeleton_iterations)(pred, target, fov)