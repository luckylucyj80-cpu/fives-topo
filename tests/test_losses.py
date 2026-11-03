"""
损失函数单元测试
验收标准来自 TASKS_B_model_train.md B2
"""
import pytest
import torch
import numpy as np


class TestDiceLoss:
    """Dice Loss 测试"""

    def test_perfect_prediction(self):
        """完美预测：loss=0"""
        from fivestopo.losses import DiceLoss

        loss_fn = DiceLoss()
        pred = torch.ones(2, 1, 64, 64)
        target = torch.ones(2, 1, 64, 64)

        loss = loss_fn(pred, target)
        assert loss.item() < 1e-6, "完美预测的loss应接近0"

    def test_zero_prediction(self):
        """全0预测：loss=1"""
        from fivestopo.losses import DiceLoss

        loss_fn = DiceLoss()
        pred = torch.zeros(2, 64, 64)
        target = torch.ones(2, 64, 64)

        loss = loss_fn(pred, target)
        assert 0.99 < loss.item() <= 1.0, "全0预测的loss应接近1"

    def test_manual_calculation(self):
        """手动计算验证：误差<1e-6"""
        from fivestopo.losses import DiceLoss

        # 简单的2×2例子
        pred = torch.tensor([[[[0.8, 0.2],
                               [0.6, 0.9]]]], dtype=torch.float32)
        target = torch.tensor([[[[1.0, 0.0],
                                 [1.0, 1.0]]]], dtype=torch.float32)

        # 手动计算
        intersection = 0.8 * 1 + 0.2 * 0 + 0.6 * 1 + 0.9 * 1  # = 2.3
        pred_sum = 0.8 + 0.2 + 0.6 + 0.9  # = 2.5
        target_sum = 1 + 0 + 1 + 1  # = 3
        dice_manual = (2 * 2.3 + 1.0) / (2.5 + 3 + 1.0)  # smooth=1.0
        loss_manual = 1 - dice_manual

        loss_fn = DiceLoss(smooth=1.0)
        loss_auto = loss_fn(pred, target).item()

        assert abs(loss_auto - loss_manual) < 1e-6, \
            f"手动计算{loss_manual:.8f}与自动计算{loss_auto:.8f}误差过大"

    def test_batch_processing(self):
        """批处理：每张图独立计算后平均"""
        from fivestopo.losses import DiceLoss

        loss_fn = DiceLoss()

        # batch=2，第一张完美，第二张全错
        pred = torch.cat([
            torch.ones(1, 32, 32),
            torch.zeros(1, 32, 32)
        ], dim=0)
        target = torch.ones(2, 32, 32)

        loss = loss_fn(pred, target).item()
        # 第一张loss≈0，第二张loss≈1，平均≈0.5
        assert 0.4 < loss < 0.6, f"批处理平均loss应约0.5，实际{loss}"

    def test_shape_flexibility(self):
        """支持[B,H,W]和[B,1,H,W]两种输入"""
        from fivestopo.losses import dice_loss

        pred_3d = torch.rand(4, 64, 64)
        pred_4d = pred_3d.unsqueeze(1)
        target = torch.randint(0, 2, (4, 64, 64)).float()

        loss_3d = dice_loss(pred_3d, target)
        loss_4d = dice_loss(pred_4d, target)

        assert abs(loss_3d.item() - loss_4d.item()) < 1e-5, \
            "3D和4D输入应得到相同结果"


class TestCenterlineDiceLoss:
    """Centerline Dice Loss 测试"""

    def test_perfect_prediction(self):
        """完美预测管状结构：loss=0"""
        from fivestopo.losses import CenterlineDiceLoss

        target = torch.zeros(2, 64, 64)
        target[:, 30:34, 10:54] = 1  # 4 像素粗的横线
        pred = target.clone()

        loss = CenterlineDiceLoss(skeleton_iterations=5)(pred, target)
        assert loss.item() < 1e-6, f"完美预测的CL-Dice loss应为0，实际{loss.item():.6f}"

    def test_missing_thin_vessel(self):
        """漏掉细血管：Dice几乎不变，CL-Dice明显变大"""
        from fivestopo.losses import CenterlineDiceLoss, DiceLoss

        target = torch.zeros(1, 64, 64)
        target[0, 10:26, 4:60] = 1  # 粗血管，16 像素宽
        target[0, 45:47, 4:60] = 1  # 细血管，2 像素宽

        pred = torch.zeros(1, 64, 64)
        pred[0, 10:26, 4:60] = 1  # 只预测出粗血管

        d = DiceLoss()(pred, target).item()
        c = CenterlineDiceLoss(skeleton_iterations=10)(pred, target).item()

        assert d < 0.1, f"细血管像素少，Dice loss应较小，实际{d:.3f}"
        assert c > 2 * d, f"CL-Dice({c:.3f})应明显大于Dice({d:.3f})"

    def test_skeleton_iterations(self):
        """迭代次数可调整"""
        from fivestopo.losses import CenterlineDiceLoss

        pred = torch.rand(2, 64, 64)
        target = torch.randint(0, 2, (2, 64, 64)).float()

        loss_iter5 = CenterlineDiceLoss(skeleton_iterations=5)(pred, target)
        loss_iter15 = CenterlineDiceLoss(skeleton_iterations=15)(pred, target)

        # 两者应该都能运行，结果可能略有不同
        assert 0 <= loss_iter5.item() <= 1
        assert 0 <= loss_iter15.item() <= 1


class TestCombinedLoss:
    """组合损失测试"""

    def test_alpha_range_check(self):
        """alpha必须在[0,1]范围"""
        from fivestopo.losses import CombinedLoss

        with pytest.raises(ValueError, match="alpha必须在"):
            CombinedLoss(alpha=-0.1)

        with pytest.raises(ValueError, match="alpha必须在"):
            CombinedLoss(alpha=1.5)

        # 边界值应该可以
        CombinedLoss(alpha=0.0)
        CombinedLoss(alpha=1.0)

    def test_alpha_zero_equals_dice(self):
        """alpha=0时等价于纯Dice"""
        from fivestopo.losses import CombinedLoss, DiceLoss

        pred = torch.rand(2, 64, 64)
        target = torch.randint(0, 2, (2, 64, 64)).float()

        combined = CombinedLoss(alpha=0.0)
        dice_only = DiceLoss()

        loss_combined = combined(pred, target).item()
        loss_dice = dice_only(pred, target).item()

        assert abs(loss_combined - loss_dice) < 1e-5, \
            "alpha=0时应等于纯Dice Loss"

    def test_alpha_one_equals_cldice(self):
        """alpha=1时等价于纯CL-Dice"""
        from fivestopo.losses import CombinedLoss, CenterlineDiceLoss

        pred = torch.rand(2, 64, 64)
        target = torch.randint(0, 2, (2, 64, 64)).float()

        combined = CombinedLoss(alpha=1.0, skeleton_iterations=10)
        cldice_only = CenterlineDiceLoss(skeleton_iterations=10)

        loss_combined = combined(pred, target).item()
        loss_cldice = cldice_only(pred, target).item()

        assert abs(loss_combined - loss_cldice) < 1e-5, \
            "alpha=1时应等于纯CL-Dice Loss"

    def test_alpha_interpolation(self):
        """中间alpha值：损失介于两者之间"""
        from fivestopo.losses import CombinedLoss, DiceLoss, CenterlineDiceLoss

        pred = torch.rand(3, 64, 64)
        target = torch.randint(0, 2, (3, 64, 64)).float()

        dice_loss_val = DiceLoss()(pred, target).item()
        cldice_loss_val = CenterlineDiceLoss(skeleton_iterations=10)(pred, target).item()

        alpha = 0.3
        combined_loss_val = CombinedLoss(alpha=alpha, skeleton_iterations=10)(pred, target).item()

        # 手动计算
        expected = (1 - alpha) * dice_loss_val + alpha * cldice_loss_val

        assert abs(combined_loss_val - expected) < 1e-4, \
            f"组合损失应为加权和：期望{expected:.6f}，实际{combined_loss_val:.6f}"

    def test_gradient_flow(self):
        """梯度能正常反向传播"""
        from fivestopo.losses import CombinedLoss

        pred = torch.rand(2, 32, 32, requires_grad=True)
        target = torch.randint(0, 2, (2, 32, 32)).float()

        loss_fn = CombinedLoss(alpha=0.5)
        loss = loss_fn(pred, target)
        loss.backward()

        assert pred.grad is not None, "梯度应该存在"
        assert not torch.isnan(pred.grad).any(), "梯度不应包含NaN"
        assert (pred.grad != 0).any(), "梯度不应全为0"


class TestEdgeCases:
    """边界情况测试"""

    def test_empty_mask(self):
        """空掩码：target全0"""
        from fivestopo.losses import dice_loss, centerline_dice_loss

        pred = torch.rand(2, 64, 64)
        target = torch.zeros(2, 64, 64)

        dice = dice_loss(pred, target)
        cl_dice = centerline_dice_loss(pred, target)

        # 应该能运行，不抛异常
        assert 0 <= dice.item() <= 1
        assert 0 <= cl_dice.item() <= 1

    def test_single_pixel(self):
        """只有一个像素的目标"""
        from fivestopo.losses import dice_loss

        target = torch.zeros(1, 64, 64)
        target[0, 32, 32] = 1

        pred = torch.zeros(1, 64, 64)
        pred[0, 32, 32] = 0.8

        loss = dice_loss(pred, target)
        assert 0 <= loss.item() < 0.5, "应该有较小的损失"