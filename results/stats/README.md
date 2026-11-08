# results/stats/

本目录由成员 C 的 `scripts/c_stats.py` 生成（SPEC 6.2），统计方法见 `docs/PREREGISTRATION.md` 第 6 节，
实现见 `src/fivestopo/stats/models.py`。

生成命令：

```bash
python scripts/c_stats.py                                  # 用默认筛选
python scripts/c_stats.py --res r2048 --alpha 0.5 --k 13    # 指定 RES_MAIN 与选定超参数
python scripts/c_stats.py --input results/all_metrics.csv   # 换输入
```

输入是 A 的 `results/all_metrics.csv`（SPEC 5.3）。

---

## 文件清单

| 文件 | 内容 | 生成函数 |
|---|---|---|
| `mixed_<metric>.csv` ×7 | 混合效应模型系数：`term, coef, ci_low, ci_high, p` | `models.fit_mixed` |
| `contrast_main.csv` | 主对比（dice_cldice − dice）：bootstrap CI、Wilcoxon、Holm | `models.build_contrasts` |
| `contrast_struct.csv` | 结构对比（frunet − unet），两种损失各做一遍 | `models.build_structural_contrasts` |
| `h1_test.csv` | H1 检验：`|损失效应| − |结构效应|` 的 bootstrap CI | `models.h1_test` |
| `disease_quality.csv` | 疾病系数在「加入质量协变量」前后的对比 | `models.disease_quality` |
| `seed_variability.csv` | 各配置的指标均值 ± 种子间标准差（C9 的 table1 用） | `models.seed_variability` |
| `resolution.csv` | 分辨率 × 损失的交互项（r512 整图 vs RES_MAIN patch） | `models.resolution_analysis` |
| `success_check.md` | 对照预注册第 5 节的成功标准逐条判定 | 脚本内生成 |

统计模型：

```
metric ~ C(model, Treatment('unet')) * C(loss, Treatment('dice'))
         + C(disease, Treatment('N')) + q_illum + q_blur + q_contrast
groups = image_id, reml=True
```

误差类指标（`b0_err`/`b1_err`/`bm_err`/`ep_diff`）在 H1 检验中先取负号统一成「越大越好」。

---

## ⚠️ 当前数据状态（2026-11-08）

主实验只完成了 **1/12** 组（`unet_dice_a0_k0_r2048_patch_s1`），
以下文件因此**部分或全部为空，属于数据条件不足，不是代码错误**。等 12 组齐后重跑 `c_stats.py` 即可。

| 文件 | 状态 | 原因 |
|---|---|---|
| `contrast_main.csv` | 8 行的 `mean_diff` **全为 NaN**（`n=0`） | 需要 `dice` 与 `dice_cldice` **成对**出现才能算逐图差值；现在只有 `dice` |
| `h1_test.csv` | 7 行的 `loss_effect` **全为 NaN** | 同上，需要 4 个配置（2 模型 × 2 损失）齐全 |
| `resolution.csv` | **0 行** | 需要 r512/whole 组（A 的 A12 负责），目前不存在 |
| `mixed_bm_err.csv` | 只有表头 | `bm_err` 全为 NaN（Betti matching 未安装） |
| `seed_variability.csv` | 1 行，`n_seeds=1` | 每个配置目前只有 1 个种子 |
| `success_check.md` | 判定为「未通过」 | 缺对比数据，无法判定 |

反过来，**已经可信**的是：

- `mixed_cldice.csv` / `mixed_dice.csv` / `mixed_ep_diff.csv` / `mixed_thin_sens.csv` /
  `mixed_b0_err.csv` / `mixed_b1_err.csv`：各 8 行，协变量齐全
- `disease_quality.csv`：6 行，`model` 列的 `_mixed` 后缀表示用混合模型拟合
- `contrast_struct.csv`：15 行（但只有 unet 侧有数据，frunet 侧为空）

---

## 两处需要说明的实现选择

### 1. `disease_quality` 用混合模型，不是 OLS

`df_img` 是 `(model, loss, image_id)` 粒度，同一张图在 12 组齐了以后会有
**4 行**（2 模型 × 2 损失），属于重复测量。

用普通 OLS 会把同一张图当 4 个独立样本，**标准误被低估、p 值偏小**。
所以改用 `mixedlm(groups=image_id)`，并在 `model` 列标注 `_mixed` 后缀以示区别。

### 2. `seed_variability` 只吃真 run

`seed_variability` 的输入必须是 `kind == "model"` 的表。
如果把联调用的假 run（`kind == "fake"`）混进来，数值会虚高：
假 run 的 clDice 约 0.99，真 run 只有 0.90。
`c_stats.py` 里显式过滤 `df[df["kind"] == "model"]`，并有单元测试守着。

---

## 复现与校验

```bash
# 只看统计部分
python -m pytest -q tests/test_stats_bootstrap.py tests/test_stats_models.py

# 重跑全部统计（约 10 秒）
python scripts/c_stats.py
```

### 成功标准阈值与 Holm 校正范围

两者都可以在命令行覆盖，默认值与 `docs/PREREGISTRATION.md` 第 5 节一致：

```bash
python scripts/c_stats.py \
    --cldice-gain-min 0.02 \      # clDice 平均提升下限
    --dice-drop-max 0.005 \       # Dice 平均下降上限
    --holm-scope global           # global | within_model | none
```

| `--holm-scope` | 含义 | 检验数 |
|---|---|---|
| `global`（默认） | 指标族 × 全部模型统一校正，对应 C2 任务书第 4 步 | 7 指标 × 2 模型 = **14** |
| `within_model` | 每个模型内部单独校正 | 7 |
| `none` | 不校正，`holm_p` 等于原始 p | — |

阈值常量的默认值在 `src/fivestopo/stats/models.py` 顶部：

```python
CLDICE_GAIN_MIN = 0.02    # clDice 平均提升下限
DICE_DROP_MAX   = 0.005   # Dice 平均下降上限
```

改预注册的判定标准时，**`PREREGISTRATION.md` 第 5 节和这两个常量要一起改**（或每次用命令行参数覆盖，
`success_check.md` 第一行会打印实际使用的判据，便于核对）。
