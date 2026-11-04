import numpy as np
import pytest
import torch
from torch import nn

from fivestopo.common import io
from fivestopo.data import sample
from fivestopo.infer import predict_image, select_threshold, threshold_grid, write_predictions

H = 160


class ConstModel(nn.Module):
    """恒输出 logit c"""
    def __init__(self, c: float = 0.7):
        super().__init__()
        self.c = c
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.full_like(x, self.c) + 0 * self.dummy


class IdentityModel(nn.Module):
    """logits = 输入；用于检查窗口位置有没有错位"""
    def forward(self, x):
        return x


def _disk_fov(n: int) -> np.ndarray:
    yy, xx = np.mgrid[:n, :n]
    return (yy - n / 2) ** 2 + (xx - n / 2) ** 2 <= (n * 0.45) ** 2


def test_constant_model_no_seams():
    fov = _disk_fov(H)
    img = np.random.default_rng(0).normal(size=(H, H)).astype(np.float32)
    prob = predict_image(ConstModel(0.7), img, fov, patch=64, overlap=0.5,
                         out_size=H, device="cpu")
    expected = 1 / (1 + np.exp(-0.7))
    assert prob.shape == (H, H) and prob.dtype == np.float32
    np.testing.assert_allclose(prob[fov], expected, atol=1e-5)
    assert np.all(prob[~fov] == 0)


def test_identity_model_windows_aligned():
    fov = np.ones((H, H), bool)
    img = np.random.default_rng(1).normal(size=(H, H)).astype(np.float32)
    prob = predict_image(IdentityModel(), img, fov, patch=64, overlap=0.5,
                         out_size=H, device="cpu", batch=3)
    np.testing.assert_allclose(prob, 1 / (1 + np.exp(-img)), atol=1e-5)


def test_upsample_and_fov():
    fov = _disk_fov(H)
    img = np.zeros((H, H), np.float32)
    prob = predict_image(ConstModel(0.0), img, fov, patch=64, out_size=2 * H, device="cpu")
    assert prob.shape == (2 * H, 2 * H)
    assert prob[H, H] == pytest.approx(0.5, abs=1e-5)
    assert prob[0, 0] == 0


def test_small_image_whole_inference():
    n = 50  # 不是 32 的倍数，检查补零与裁剪
    fov = np.ones((n, n), bool)
    img = np.random.default_rng(2).normal(size=(n, n)).astype(np.float32)
    prob = predict_image(IdentityModel(), img, fov, patch=64, out_size=n, device="cpu")
    np.testing.assert_allclose(prob, 1 / (1 + np.exp(-img)), atol=1e-5)


def test_restores_train_mode():
    m = ConstModel()
    m.train()
    predict_image(m, np.zeros((H, H), np.float32), np.ones((H, H), bool),
                  patch=64, out_size=H, device="cpu")
    assert m.training

def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    """GT 内概率 0.62、GT 外 0.38：阈值 0.40–0.60 的 Dice 都是 1，应选 0.40"""
    n = 64
    fov = _disk_fov(n)
    gt = np.zeros((n, n), bool)
    gt[20:28, 8:56] = True
    gt &= fov
    image = np.where(gt, _logit(0.62), _logit(0.38)).astype(np.float32)
    ids = {"val": ["v1", "v2"], "test": ["t1"]}
    monkeypatch.setenv("FIVESTOPO_RESULTS", str(tmp_path))
    monkeypatch.setattr(sample, "list_ids", lambda split: list(ids[split]))
    monkeypatch.setattr(sample, "load_sample", lambda image_id, res: {
        "image": image.copy(), "label": gt.copy(), "fov": fov.copy(), "meta": {}})
    monkeypatch.setattr(sample, "load_label_2048", lambda image_id: (gt.copy(), fov.copy()))
    return tmp_path, ids, fov


def test_write_predictions(fake_run):
    root, ids, fov = fake_run
    stats = write_predictions("fake_unit", IdentityModel(), "r512", patch=64, batch=2, device="cpu")
    run = root / "runs" / "fake_unit"
    for split, names in ids.items():
        for name in names:
            prob = io.read_prob(run / f"pred_{split}" / f"{name}.png")
            assert prob.shape == fov.shape
            assert np.all(prob[~fov] == 0)
    thr = io.read_json(run / "threshold.json")
    assert thr["threshold"] == pytest.approx(0.40)
    assert thr["selected_on"] == "val" and thr["criterion"] == "dice"
    assert len(thr["grid"]) == 19 and thr["grid"][0] == 0.05 and thr["grid"][-1] == 0.95
    assert stats["threshold"] == thr["threshold"]
    assert stats["val_dice"] == pytest.approx(1.0)
    assert stats["infer_sec_per_image"] > 0


def test_threshold_grid_and_select():
    assert threshold_grid() == [round(0.05 * i, 2) for i in range(1, 20)]
    assert select_threshold([[0.5, 0.9, 0.9]], [0.1, 0.2, 0.3]) == 0.2  # 并列取较小


def test_write_predictions_rejects_train():
    with pytest.raises(ValueError):
        write_predictions("x", IdentityModel(), "r512", splits=("train",), device="cpu")