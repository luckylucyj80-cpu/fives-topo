"""B4 训练数据集测试：用合成数据替换 sample 的读取函数，不依赖真实数据"""
import numpy as np
import pytest
import torch

from fivestopo.data import sample
from fivestopo.train import dataset as ds_mod
from fivestopo.train.dataset import PatchDataset, WholeImageDataset

SIZE = 128
EMPTY = "train_999_G"
IDS = {"train": ["train_001_A", "train_002_D", EMPTY], "val": ["train_003_N"]}
KEYS = ("image", "label", "fov")


def _fake_raw(image_id: str, res: str) -> dict:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    fov = (yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2 <= 50 ** 2
    rng = np.random.default_rng(int(image_id.split("_")[1]))
    image = rng.integers(0, 256, (SIZE, SIZE), dtype=np.uint8)
    image[~fov] = 0
    label = np.zeros((SIZE, SIZE), bool)
    if image_id != EMPTY:
        label[62:65, 20:108] = True
        idx = np.arange(30, 98)
        label[idx, idx] = True
        label &= fov
    return {"image": image, "label": label, "fov": fov, "meta": {"image_id": image_id}}


@pytest.fixture
def fake_data(monkeypatch):
    def load_sample(image_id, res):
        raw = _fake_raw(image_id, res)
        raw["image"] = sample.normalize(raw["image"], raw["fov"])
        return raw

    monkeypatch.setattr(sample, "list_ids", lambda split: list(IDS[split]))
    monkeypatch.setattr(sample, "load_raw", _fake_raw)
    monkeypatch.setattr(sample, "load_sample", load_sample)


def _equal(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in KEYS)


def test_center_always_in_fov():
    fov = np.zeros((200, 200), bool)
    fov[150:160, 10:20] = True
    rng = np.random.default_rng(0)
    for _ in range(300):
        y, x = ds_mod._sample_center(fov, rng)
        assert fov[y, x]
    single = np.zeros((50, 50), bool)
    single[7, 41] = True
    assert ds_mod._sample_center(single, rng) == (7, 41)


def test_window_shifted_inside_image():
    assert ds_mod._window(0, 64, 128) == 0
    assert ds_mod._window(127, 64, 128) == 64
    assert ds_mod._window(64, 64, 128) == 32


def test_same_seed_same_samples(fake_data):
    a = PatchDataset("train", "r512", patch=64, samples_per_epoch=8, seed=3)
    b = PatchDataset("train", "r512", patch=64, samples_per_epoch=8, seed=3)
    assert all(_equal(a[i], b[i]) for i in range(8))
    c = PatchDataset("train", "r512", patch=64, samples_per_epoch=8, seed=4)
    assert not all(_equal(a[i], c[i]) for i in range(8))
    a.set_epoch(1)
    assert not all(_equal(a[i], b[i]) for i in range(8))


@pytest.mark.parametrize("patch", [64, SIZE])
def test_augmented_patch_format(fake_data, patch):
    ds = PatchDataset("train", "r512", patch=patch, samples_per_epoch=40, seed=0)
    for i in range(len(ds)):
        s = ds[i]
        for k in KEYS:
            assert s[k].shape == (1, patch, patch) and s[k].dtype == torch.float32
        for k in ("label", "fov"):
            assert set(s[k].unique().tolist()) <= {0.0, 1.0}
        assert (s["image"][s["fov"] == 0] == 0).all()
        assert (s["label"] <= s["fov"]).all()


def test_empty_gt_skipped(fake_data, capsys):
    ds = PatchDataset("train", "r512", patch=64, samples_per_epoch=40, seed=0)
    assert ds.skipped_ids == [EMPTY]
    assert EMPTY in capsys.readouterr().out
    assert all(ds[i]["image_id"] != EMPTY for i in range(len(ds)))
    whole = WholeImageDataset("train", "r512")
    assert EMPTY not in whole.ids


def test_test_split_rejected(fake_data):
    with pytest.raises(ValueError):
        PatchDataset("test", "r512", patch=64)
    with pytest.raises(ValueError):
        WholeImageDataset("test", "r512")


def test_patch_larger_than_image_rejected(fake_data):
    with pytest.raises(ValueError):
        PatchDataset("train", "r512", patch=SIZE * 2)


def test_intensity_lut_identity():
    assert np.array_equal(ds_mod.intensity_lut(0.0, 1.0, 1.0), np.arange(256, dtype=np.uint8))


def test_whole_val_matches_load_sample(fake_data):
    ds = WholeImageDataset("val", "r512")
    s = ds[0]
    ref = sample.load_sample("train_003_N", "r512")
    assert torch.equal(s["image"][0], torch.from_numpy(ref["image"]))
    assert torch.equal(s["label"][0].bool(), torch.from_numpy(ref["label"]))


def test_whole_train_format(fake_data):
    ds = WholeImageDataset("train", "r512", seed=1)
    assert len(ds) == 2
    for i in range(len(ds)):
        s = ds[i]
        assert s["image"].shape == (1, SIZE, SIZE)
        assert set(s["label"].unique().tolist()) <= {0.0, 1.0}