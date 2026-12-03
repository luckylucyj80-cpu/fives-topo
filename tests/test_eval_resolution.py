"""测试 A12 分辨率对照实验配置、run_id 兜底解析与对比表汇总（任务 A12 / T15）"""
import pandas as pd
import pytest

from fivestopo.common import io, paths
from fivestopo.data import gt_analysis as gta
from fivestopo.eval import collect as col
from fivestopo.eval import evaluate_run as er
from fivestopo.eval import resolution as res_mod
from fivestopo.train.runall import parse_list
from fivestopo.train.trainer import load_config, make_run_id
from tests.test_eval_evaluate import eval_env  # noqa: F401
from tests.test_eval_validate_run import _make_fake_run, env  # noqa: F401


def test_a12_resolution_configs_match_spec():
    """检查 configs/runs/resolution.txt 含 6 个 r512 整图配置，且文件名等于 make_run_id、k 等于 thresholds.json"""
    list_path = paths.PROJECT_ROOT / "configs" / "runs" / "resolution.txt"
    cfgs = parse_list(list_path)
    assert len(cfgs) == 6

    expected_k = int(io.read_json(gta.thresholds_path())["skel_iter_k"]["r512"]) if gta.thresholds_path().exists() else 4
    run_ids = []
    for cfg_path in cfgs:
        assert cfg_path.exists(), f"缺少配置文件: {cfg_path}"
        cfg = load_config(cfg_path)
        rid = make_run_id(cfg)
        assert rid == cfg_path.stem
        assert cfg["model"] == "unet"
        assert cfg["res"] == "r512"
        assert cfg["mode"] == "whole"
        assert cfg["num_workers"] == 0
        if cfg["loss"] == "dice_cldice":
            assert cfg["alpha"] == pytest.approx(0.3)
            assert cfg["skel_iter_k"] == expected_k
        run_ids.append(rid)

    assert set(run_ids) == {
        "unet_dice_a0_k0_r512_whole_s1",
        "unet_dice_a0_k0_r512_whole_s2",
        "unet_dice_a0_k0_r512_whole_s3",
        f"unet_dicecl_a0.3_k{expected_k}_r512_whole_s1",
        f"unet_dicecl_a0.3_k{expected_k}_r512_whole_s2",
        f"unet_dicecl_a0.3_k{expected_k}_r512_whole_s3",
    }


def test_parse_run_id_meta_and_metrics_only_collect(eval_env):  # noqa: F811
    """当既无 runs/<run_id> 也无 run_registry.csv 时，collect 应能从合规指标文件名解析元数据"""
    assert col.parse_run_id_meta("gt_topology") is None
    assert col.parse_run_id_meta("fake_unet_dice_s1") is None
    assert col.parse_run_id_meta("frangi_r2048")["kind"] == "frangi"
    assert col.parse_run_id_meta("close_r2_from_unet_dice_a0_k0_r2048_patch_s1")["kind"] == "postproc"

    rid = "unet_dicecl_a0.3_k4_r512_whole_s2"
    metrics_dir = eval_env["results"] / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    row_base = {c: 0.9 for c in er.EVAL_COLUMNS[3:]}
    df_test = pd.DataFrame([
        {"image_id": img_id, "split": "test", "threshold": 0.5, **row_base}
        for img_id in eval_env["ids"]["test"]
    ])[er.EVAL_COLUMNS]
    df_test.to_csv(metrics_dir / f"{rid}.csv", index=False)

    path, report = col.collect()
    df = pd.read_csv(path)
    assert report["included"] == [rid]
    assert len(df) == 2
    assert (df["res"] == "r512").all() and (df["mode"] == "whole").all()
    assert (df["alpha"] == 0.3).all() and (df["k"] == 4).all() and (df["seed"] == 2).all()


def test_build_resolution_table_and_report():
    rows = []
    for res, mode, gain in [("r512", "whole", 0.001), ("r2048", "patch", 0.015)]:
        for loss, is_cl in [("dice", False), ("dice_cldice", True)]:
            for seed in (1, 2, 3):
                for img in ("test_001_A", "test_002_D"):
                    base_cl = 0.85 if res == "r512" else 0.90
                    rows.append({
                        "run_id": f"unet_{loss}_{res}_{mode}_s{seed}",
                        "kind": "model",
                        "model": "unet",
                        "loss": loss,
                        "alpha": 0.3 if is_cl else 0.0,
                        "k": (4 if res == "r512" else 11) if is_cl else 0,
                        "res": res,
                        "mode": mode,
                        "seed": seed,
                        "image_id": img,
                        "dice": 0.88 + 0.001 * seed,
                        "cldice": base_cl + (gain if is_cl else 0.0) + 0.001 * seed,
                        "thin_sens": 0.65 + (gain if is_cl else 0.0),
                        "b0_err": 40.0 - (5.0 if is_cl else 0.0),
                        "b1_err": 5.0,
                        "bm_err": 45.0,
                        "ep_diff": 25.0 - (4.0 if is_cl else 0.0),
                    })
    df = pd.DataFrame(rows)
    table = res_mod.build_resolution_table(df, res_main="r2048")
    assert len(table) == 4
    assert list(table["res"]) == ["r512", "r512", "r2048", "r2048"]
    assert (table["n_seeds"] == 3).all()

    gt_ds = pd.DataFrame([
        {"image_id": "a", "res": "r2048", "b0": 4, "ep": 110},
        {"image_id": "a", "res": "r512", "b0": 9, "ep": 70},
    ])
    gt_sum = res_mod.summarize_gt_downsample(gt_ds)
    text = res_mod.format_report(table, gt_sum)
    assert "r512 whole + dice_cldice" in text
    assert "ΔclDice = +1.50pp" in text
    assert "GT 连通域 b0" in text


def test_torch_amp_gradscaler_compat(monkeypatch):
    """验证 PyTorch 2.1/2.2 无 torch.amp.GradScaler 时兼容补丁可正常构造 scaler"""
    import importlib.util
    import torch

    spec = importlib.util.spec_from_file_location("a_run_a12", paths.PROJECT_ROOT / "scripts" / "a_run_a12.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delattr(torch.amp, "GradScaler", raising=False)
    assert not hasattr(torch.amp, "GradScaler")
    mod._ensure_torch_amp_compat()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    assert scaler is not None and not scaler.is_enabled()
