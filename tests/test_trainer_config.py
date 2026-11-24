import pytest

from fivestopo.common import io
from fivestopo.train.trainer import BASE_CONFIG, make_run_id, merge_config


@pytest.fixture
def base():
    return io.read_yaml(BASE_CONFIG)


def test_run_id_spec_examples(base):
    cfg = merge_config(base, {"model": "unet", "loss": "dice_cldice", "alpha": 0.5, "skel_iter_k": 5, "res": "r1024", "mode": "patch", "seed": 1})
    assert make_run_id(cfg) == "unet_dicecl_a0.5_k5_r1024_patch_s1"
    cfg = merge_config(base, {"model": "unet", "loss": "dice", "res": "r512", "mode": "whole", "seed": 2, "skel_iter_k": 7})
    assert make_run_id(cfg) == "unet_dice_a0_k0_r512_whole_s2"


def test_merge_nested_and_unknown(base):
    cfg = merge_config(base, {"optimizer": {"lr": 3e-4}, "notes": "x"})
    assert cfg["optimizer"] == {"name": "adamw", "lr": 3e-4, "weight_decay": 1e-4}
    assert base["optimizer"]["lr"] == 1e-4  # 不改动 base
    with pytest.raises(KeyError):
        merge_config(base, {"lr": 1e-3})
    with pytest.raises(KeyError):
        merge_config(base, {"optimizer": {"momentum": 0.9}})