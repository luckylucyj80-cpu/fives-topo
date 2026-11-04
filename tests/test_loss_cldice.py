"""B3 验收：build_loss（logits 输入、FOV、整个 batch 求和）"""
import pytest
import torch

from fivestopo.losses import build_loss

BIG = 20.0  # sigmoid(±20) 与 0/1 相差约 2e-9


def _logits(mask: torch.Tensor) -> torch.Tensor:
    return (mask * 2 - 1) * BIG


def _rand_case(seed=0, shape=(2, 1, 64, 64)):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(shape, generator=g)
    target = (torch.rand(shape, generator=g) > 0.7).float()
    return logits, target, torch.ones_like(target)


def test_alpha0_equals_dice():
    logits, target, fov = _rand_case()
    a = build_loss("dice_cldice", alpha=0.0, k=5)(logits, target, fov)
    b = build_loss("dice")(logits, target, fov)
    assert torch.equal(a, b)


def test_cldice_perfect_thin_line():
    t = torch.zeros(1, 1, 64, 64)
    t[..., 30:33, 8:56] = 1  # 3 像素粗的横线
    loss = build_loss("dice_cldice", alpha=1.0, k=5)(_logits(t), t, torch.ones_like(t))
    assert loss.item() < 1e-3


def test_cut_thin_vessel():
    """15 像素宽粗血管 + 3 像素细线（长 108），预测把细线切断 10 像素"""
    t = torch.zeros(1, 1, 128, 128)
    t[..., 20:35, 10:118] = 1
    t[..., 80:83, 10:118] = 1
    p = t.clone()
    p[..., 80:83, 59:69] = 0
    fov = torch.ones_like(t)

    dice = build_loss("dice")
    cl = build_loss("dice_cldice", alpha=1.0, k=10)
    d_rise = (dice(_logits(p), t, fov) - dice(_logits(t), t, fov)).item()
    c_rise = (cl(_logits(p), t, fov) - cl(_logits(t), t, fov)).item()

    assert d_rise < 0.01, d_rise
    assert c_rise > 0.015, c_rise
    assert c_rise >= 2 * d_rise, (d_rise, c_rise)


@pytest.mark.parametrize("name", ["dice", "dice_cldice"])
def test_outside_fov_ignored(name):
    logits, target, _ = _rand_case(shape=(1, 1, 64, 64))
    fov = torch.zeros_like(target)
    fov[..., 8:56, 8:56] = 1
    target = target * fov
    noisy = logits.clone()
    noisy[fov == 0] = 50.0
    fn = build_loss(name, alpha=0.5, k=5)
    assert torch.allclose(fn(logits, target, fov), fn(noisy, target, fov))


def test_dice_sums_over_batch():
    """batch 求和：两张图的 batch 损失等于把两张图横向拼成一张后的损失"""
    logits, target, fov = _rand_case(shape=(2, 1, 32, 32))
    fn = build_loss("dice")
    joined = lambda x: torch.cat([x[0:1], x[1:2]], dim=-1)
    assert torch.allclose(fn(logits, target, fov),
                          fn(joined(logits), joined(target), joined(fov)), atol=1e-6)


def test_gradient_flows():
    logits, target, fov = _rand_case(shape=(2, 1, 32, 32))
    logits.requires_grad_(True)
    build_loss("dice_cldice", alpha=0.5, k=5)(logits, target, fov).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad != 0).any()


@pytest.mark.parametrize("name", ["skelrecall", "cbdice"])
def test_placeholders(name):
    with pytest.raises(NotImplementedError):
        build_loss(name)


def test_unknown_loss():
    with pytest.raises(ValueError):
        build_loss("focal")