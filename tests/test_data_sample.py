"""测试统一读取接口（任务 A5）；用临时目录造 2 张假图，不依赖真实数据"""
import json

import numpy as np
import pandas as pd
import pytest

from fivestopo.common import io
from fivestopo.data import sample


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    monkeypatch.setenv("FIVESTOPO_DATA", str(tmp_path))
    sample.clear_cache()
    processed = tmp_path / "processed"
    (processed / "splits").mkdir(parents=True)
    ids = ["train_001_A", "test_001_D"]
    pd.DataFrame({
        "image_id": ids, "official_split": ["train", "test"], "n": [1, 1],
        "disease": ["A", "D"], "disease_name": ["AMD", "DR"],
        "q_illum": [1, 0], "q_blur": [1, 1], "q_contrast": [1, 1], "q_sum": [3, 2],
        "raw_image": ["x", "y"], "raw_label": ["x", "y"],
    }).to_csv(processed / "metadata.csv", index=False)
    pd.DataFrame({"image_id": ["train_001_A"]}).to_csv(processed / "splits" / "train.csv", index=False)
    pd.DataFrame({"image_id": []}).to_csv(processed / "splits" / "val.csv", index=False)
    pd.DataFrame({"image_id": ["test_001_D"]}).to_csv(processed / "splits" / "test.csv", index=False)

    rng = np.random.default_rng(0)
    for res, size in (("r2048", 64), ("r512", 16)):
        for i in ids:
            fov = np.zeros((size, size), dtype=bool)
            fov[2:-2, 2:-2] = True
            img = rng.integers(20, 200, (size, size), dtype=np.uint8)
            img[~fov] = 0
            label = np.zeros((size, size), dtype=bool)
            label[size // 2, 3:-3] = True
            io.write_gray(processed / res / "images" / f"{i}.png", img)
            io.write_mask(processed / res / "labels" / f"{i}.png", label)
            io.write_mask(processed / res / "fov" / f"{i}.png", fov)
    yield tmp_path
    sample.clear_cache()


def test_normalize_zscore_inside_fov():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (32, 32), dtype=np.uint8)
    fov = np.zeros((32, 32), dtype=bool)
    fov[4:28, 4:28] = True
    out = sample.normalize(img, fov)
    assert out.dtype == np.float32
    assert abs(out[fov].mean()) < 1e-4 and abs(out[fov].std() - 1) < 1e-3
    assert np.all(out[~fov] == 0)


def test_normalize_empty_fov():
    out = sample.normalize(np.full((8, 8), 7, np.uint8), np.zeros((8, 8), bool))
    assert np.all(out == 0)


def test_normalize_constant_image_is_finite():
    out = sample.normalize(np.full((8, 8), 7, np.uint8), np.ones((8, 8), bool))
    assert np.all(np.isfinite(out))


def test_list_ids(fake_data):
    assert sample.list_ids("train") == ["train_001_A"]
    assert sample.list_ids("val") == []
    with pytest.raises(ValueError):
        sample.list_ids("training")


def test_load_sample_keys_types(fake_data):
    s = sample.load_sample("train_001_A", "r512")
    assert set(s) == {"image", "label", "fov", "meta"}
    assert s["image"].dtype == np.float32 and s["image"].shape == (16, 16)
    assert s["label"].dtype == bool and s["fov"].dtype == bool
    assert np.all(s["image"][~s["fov"]] == 0)
    assert s["meta"]["disease"] == "A" and s["meta"]["q_sum"] == 3
    json.dumps(s["meta"])  # meta 必须能直接 json 序列化


def test_load_raw_is_uint8_and_matches_load_sample(fake_data):
    raw = sample.load_raw("train_001_A", "r512")
    assert set(raw) == {"image", "label", "fov", "meta"}
    assert raw["image"].dtype == np.uint8 and raw["image"].shape == (16, 16)
    assert raw["label"].dtype == bool and raw["fov"].dtype == bool
    s = sample.load_sample("train_001_A", "r512")
    assert np.array_equal(sample.normalize(raw["image"], raw["fov"]), s["image"])
    assert np.array_equal(raw["label"], s["label"]) and raw["meta"] == s["meta"]
    with pytest.raises(ValueError):
        sample.load_raw("train_001_A", "r256")


def test_load_sample_bad_res(fake_data):
    with pytest.raises(ValueError):
        sample.load_sample("train_001_A", "r256")


def test_load_label_2048(fake_data):
    label, fov = sample.load_label_2048("test_001_D")
    assert label.shape == fov.shape == (64, 64)
    assert label.dtype == fov.dtype == bool


def test_unknown_id(fake_data):
    with pytest.raises(KeyError):
        sample.get_meta("train_999_A")


def test_cache_follows_data_root(fake_data, tmp_path_factory, monkeypatch):
    """切换 FIVESTOPO_DATA 后读到的是新目录的数据，不会用旧缓存"""
    assert sample.list_ids("test") == ["test_001_D"]
    other = tmp_path_factory.mktemp("other")
    (other / "processed" / "splits").mkdir(parents=True)
    pd.DataFrame({"image_id": ["test_002_N"]}).to_csv(other / "processed" / "splits" / "test.csv", index=False)
    monkeypatch.setenv("FIVESTOPO_DATA", str(other))
    assert sample.list_ids("test") == ["test_002_N"]
