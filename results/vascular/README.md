# results/vascular/

本目录由成员 C 的 `scripts/c_vascular.py` 生成（SPEC 6.1），
实现见 `src/fivestopo/clinical/vascular.py`。

生成命令：

```bash
python scripts/c_vascular.py --gt                            # GT 自身的参数
python scripts/c_vascular.py --run <run_id>                  # 某个 run 的预测参数
python scripts/c_vascular.py --gt --run <run_id>             # 两者都算
```

只算**测试集**（200 张），每张图一行。

---

## 文件

| 文件 | 内容 |
|---|---|
| `gt.csv` | 200 张测试图的 **GT** 参数 |
| `<run_id>.csv` | 该 run 在测试集上的参数：概率图按 `run/threshold.json` 二值化后计算 |

列（与 SPEC 6.1 一致）：

| 列 | 定义 |
|---|---|
| `fd` | 盒计数分形维数：边长 2,4,…,256 的方格计数非空方格数 N(s)，对 log N 与 log(1/s) 一次拟合的斜率 |
| `density` | \|P ∩ F\| / \|F\| |
| `n_branch` | 骨架中 8 邻域邻居 ≥3 的像素，按 8 邻域合并成团后的团数 |
| `n_end` | 骨架端点数（复用 `fivestopo.eval.topology.endpoints`） |
| `tortuosity` | **当前全为空**，见下 |

---

## ⚠️ `tortuosity` 列为空是预期行为

SPEC 6.1 把 `tortuosity` 标为**可选**（「不做时填空」）。当前实现默认返回 `nan`：

```python
def tortuosity(skel, min_len=20, use_skan=False) -> float:
    # use_skan=False 时直接返回 nan
```

**原因**：用 `skan` 计算弯曲度需要加载它的原生扩展，而该扩展在本项目的 pytest
进程内与 `torch` / MKL 冲突，会导致测试收集期崩溃（同一个问题也影响过 C3 的测试）。

**如果要正式产出弯曲度**，在**独立进程**里显式开启即可，不用改代码：

```python
from fivestopo.clinical.vascular import tortuosity
from fivestopo.eval import topology as topo
from fivestopo.data import sample

label, fov = sample.load_label_2048("test_001_A")
print(tortuosity(topo.skeleton(label & fov), min_len=20, use_skan=True))
```

C9 的 `fig5_vascular_agreement.png` 只画 `fd`、`density`、`n_branch` 三个参数，
不依赖 `tortuosity`，所以当前留空不影响任何图表。

---

## 当前结果（2026-11-08，`unet_dice_a0_k0_r2048_patch_s1`）

测试集 200 张，GT 与预测的对比：

| 参数 | GT 均值 | 预测均值 | 平均差 | 绝对差中位数 | 与 GT 的 Pearson r |
|---|---|---|---|---|---|
| `fd` | 1.4757 | 1.4583 | −0.0174 | 0.0091 | **0.848** |
| `density` | 0.0947 | 0.0937 | −0.0010 | 0.0039 | **0.983** |
| `n_branch` | 153.51 | 85.38 | **−68.13** | 63.50 | 0.708 |
| `n_end` | 113.55 | 127.99 | +14.44 | 24.50 | 0.687 |

**怎么读**：

- **`fd` 和 `density` 几乎完美**：平均差 0.017 / 0.001，相关性 0.85 / 0.98。
  说明下游临床可用的稳定参数在这个模型上已经可靠。
  这与 BACKGROUND.md 里「分形维数、血管密度在不同分割间较稳定（ICC 约 0.94）」一致。
- **`n_branch` 严重低估**（85 vs 154，少了 44%）：这和 `rec_bin1 = 0.586`
  （最细一档血管召回）是同一件事——细血管没检出，分支自然就数不到。
  这正是 clDice 要改善的目标。
- **`n_end` 偏高**（128 vs 114）：预测比 GT 多出短碎枝，与 `ep_diff = +14.4` 吻合。

> ⚠️ 上述数字来自**单个种子、单个配置**，且主实验只完成 1/12 组。
> 正式的组间对比（dice vs dice_clDice 的 ICC、Bland-Altman）要等 12 组齐后再做（C8）。

---

## 复现与校验

```bash
python -m pytest -q tests/test_clinical_vascular.py    # 9 个单元测试，约 8 秒
```

单元测试覆盖（全部用合成图，不依赖真实数据）：

- 一条直线的 `fd` ≈ 1，填满的方块 ≈ 2
- `density` 只统计 FOV 内
- Y 形骨架：`n_branch = 1`、`n_end = 3`
- 空输入返回 `nan`

**自检技巧**：`python scripts/c_vascular.py --run fake_perfect` 得到的参数应与
`gt.csv` **完全一致**（因为 `fake_perfect` 的概率图就等于 GT），可用来验证
二值化与阈值读取没有出错。
