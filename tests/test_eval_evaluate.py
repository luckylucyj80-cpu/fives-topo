"""测试评估与汇总（任务 A9，SPEC 5.2、5.3）；复用 test_eval_validate_run 的临时数据目录"""
import pandas as pd
import pytest

from fivestopo.common import io
from fivestopo.data import gt_analysis as gta
from fivestopo.eval import collect as col
from fivestopo.eval import evaluate_run as er
from fivestopo.eval import fake_runs as fr
from fivestopo.eval import metrics as mt
from tests.test_eval_validate_run import _make_fake_run, env  # noqa: F401  env 是 fixture


@pytest.fixture
def eval_env(env, tmp_path):  # noqa: F811
    """补上 metadata.csv 和 thresholds.json"""
    processed = tmp_path / "data" / "processed"
    ids = env["ids"]["val"] + env["ids"]["test"]
    pd.DataFrame({
        "image_id": ids, "official_split": ["train", "train", "test", "test"], "n": [1, 2, 1, 2],
        "disease": ["A", "D", "A", "D"], "disease_name": ["AMD", "DR", "AMD", "DR"],
        "q_illum": 1, "q_blur": 1, "q_contrast": [1, 0, 1, 0], "q_sum": [3, 2, 3, 2],
        "raw_image": "x", "raw_label": "x",
    }).to_csv(processed / "metadata.csv", index=False)
    io.write_json(gta.thresholds_path(), {"thin_radius_px": {"r2048": 4.0},
                                          "radius_bins_px_r2048": [0, 3, 4, 6, 12.5, 1000]})
    return env


def test_metrics_path():
    assert er.metrics_path("x").name == "x.csv"
    assert er.metrics_path("x", "val").name == "x__val.csv"
    with pytest.raises(ValueError):
        er.metrics_path("x", "train")


def test_evaluate_run_and_resume(eval_env):
    _make_fake_run(eval_env)
    out = er.evaluate_run("fake_unet_dice_s1", workers=1, with_bm=False, progress=False)
    df = pd.read_csv(out)
    assert list(df.columns) == er.EVAL_COLUMNS
    assert df["image_id"].tolist() == eval_env["ids"]["test"]
    assert (df["threshold"] == 0.5).all() and (df["split"] == "test").all()
    # 已有结果时直接返回，不重算
    mtime = out.stat().st_mtime_ns
    assert er.evaluate_run("fake_unet_dice_s1", workers=1, with_bm=False, progress=False) == out
    assert out.stat().st_mtime_ns == mtime
    # 断点续跑：partial 里已有一张，只补算另一张
    out.unlink()
    partial = out.with_name(out.stem + ".partial.csv")
    df.iloc[:1].to_csv(partial, index=False)
    er.evaluate_run("fake_unet_dice_s1", workers=1, with_bm=False, progress=False)
    assert len(pd.read_csv(out)) == 2 and not partial.exists()


def test_evaluate_val_split(eval_env):
    _make_fake_run(eval_env)
    out = er.evaluate_run("fake_unet_dice_s1", split="val", workers=1, with_bm=False, progress=False)
    assert out.name.endswith("__val.csv") and (pd.read_csv(out)["split"] == "val").all()


def test_evaluate_invalid_run_raises(eval_env):
    d = _make_fake_run(eval_env)
    (d / "threshold.json").unlink()
    with pytest.raises(ValueError, match="threshold.json"):
        er.evaluate_run("fake_unet_dice_s1", workers=1, with_bm=False, progress=False)


def test_collect(eval_env):
    _make_fake_run(eval_env)
    _make_fake_run(eval_env, "fake_frunet_dicecl_s2")
    er.evaluate_run("fake_unet_dice_s1", workers=1, with_bm=False, progress=False)

    path, report = col.collect()
    assert report["included"] == [] and len(pd.read_csv(path)) == 0  # 默认排除假 run
    assert list(pd.read_csv(path).columns) == col.ALL_METRICS_COLUMNS

    path, report = col.collect(include_fake=True)
    df = pd.read_csv(path)
    assert list(df.columns) == col.ALL_METRICS_COLUMNS
    assert report["included"] == ["fake_unet_dice_s1"]
    assert report["no_metrics"] == ["fake_frunet_dicecl_s2"]
    assert set(df["disease"]) == {"A", "D"} and (df["model"] == "unet").all() and (df["kind"] == "fake").all()


def test_collect_from_registry_without_run_dir(eval_env):
    """跨机代跑评估时本地没有 results/runs/<run_id>/，应能从 run_registry.csv 补齐元数据并忽略 __val 等文件"""
    d = _make_fake_run(eval_env)
    fake_csv = er.evaluate_run("fake_unet_dice_s1", workers=1, with_bm=False, progress=False)
    # 模拟服务器传回的主实验 test CSV、val CSV 与 gt_topology.csv（无对应 results/runs/ 目录）
    rid = "unet_dicecl_a0.3_k11_r2048_patch_s1"
    metrics_dir = fake_csv.parent
    df_test = pd.read_csv(fake_csv)
    df_test.to_csv(metrics_dir / f"{rid}.csv", index=False)
    df_test.assign(split="val").to_csv(metrics_dir / f"{rid}__val.csv", index=False)
    pd.DataFrame({"image_id": eval_env["ids"]["test"]}).to_csv(metrics_dir / "gt_topology.csv", index=False)
    # 删除本地假 run 目录，只留注册表（含 1 个主实验 + 1 个仅有 val 的扫描 run）
    for p in d.rglob("*"):
        if p.is_file():
            p.unlink()
    for p in sorted(d.rglob("*"), reverse=True):
        p.rmdir()
    d.rmdir()
    fake_csv.unlink()

    qc_dir = metrics_dir.parent / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"run_id": rid, "model": "unet", "loss": "dice_cldice", "alpha": 0.3, "k": 11,
         "res": "r2048", "mode": "patch", "seed": 1, "status": "done"},
        {"run_id": "unet_dicecl_a0.5_k13_r2048_patch_s1", "model": "unet", "loss": "dice_cldice",
         "alpha": 0.5, "k": 13, "res": "r2048", "mode": "patch", "seed": 1, "status": "done"},
    ]).to_csv(qc_dir / "run_registry.csv", index=False)

    path, report = col.collect()
    df = pd.read_csv(path)
    assert list(df.columns) == col.ALL_METRICS_COLUMNS
    assert report["included"] == [rid]
    assert report["no_metrics"] == []
    assert len(df) == 2
    assert (df["kind"] == "model").all()
    assert (df["model"] == "unet").all() and (df["loss"] == "dice_cldice").all()
    assert (df["alpha"] == 0.3).all() and (df["k"] == 11).all() and (df["seed"] == 1).all()


def test_all_metrics_columns_match_spec():
    spec = ("run_id, kind, model, loss, alpha, k, res, mode, seed, image_id, disease, q_illum, q_blur, "
            "q_contrast, q_sum, dice, sens, spec, cldice, b0_pred, b0_gt, b0_err, b1_pred, b1_gt, b1_err, "
            "bm_err, ep_pred, ep_gt, ep_diff, thin_sens, rec_bin1, rec_bin2, rec_bin3, rec_bin4, rec_bin5")
    assert col.ALL_METRICS_COLUMNS == [c.strip() for c in spec.split(",")]
    assert mt.METRIC_COLUMNS == col.ALL_METRICS_COLUMNS[15:]
    assert fr.PERFECT_ID == "fake_perfect"
