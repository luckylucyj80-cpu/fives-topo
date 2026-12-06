# 报告数字清单

> 由 `scripts/c_report_numbers.py` 自动生成。每个数字后面标注来源文件。

## 一、数据基础

| 项 | 值 | 来源 |
|---|---|---|
| 图像总数 | 800 | `data/processed/metadata.csv` |
| 疾病分布 | A 200、D 200、G 200、N 200 | 同上 |
| train 集 | 540 | `data/processed/splits/train.csv` |
| val 集 | 60 | `data/processed/splits/val.csv` |
| test 集 | 200 | `data/processed/splits/test.csv` |
| FOV 面积比例 | 均值 0.756（0.718–0.785） | `results/qc/fov_stats.csv` |
| FOV 检查通过 | 800 / 800 | `results/qc/fov_stats.csv` |
| GT 落在 FOV 外 | 中位 0.0005、最大 0.0034 | `results/qc/fov_stats.csv` |

## 二、GT 拓扑（本课题的核心证据）

| 指标 | 值 | 来源 |
|---|---|---|
| b0（连通域数）中位数 | 4 | `results/metrics/gt_topology.csv` |
| b0 均值 | 4.62 | 同上 |
| 只有一整块的图 | 82 / 800 | 同上 |
| b0 最大值 | 41 | 同上 |
| b1（环数）中位数 | 19 | 同上 |
| ep（端点数）中位数 | 113 | 同上 |
| 面积<50px 碎片总数 | 51 | 同上 |

**降采样对 GT 拓扑的影响**（`results/qc/downsample_topology.csv`）

| 分辨率 | b0 均值 | b0 中位 | ep 中位 |
|---|---|---|---|
| r2048 | 4.62 | 4 | 113 |
| r1024 | 4.14 | 3 | 74 |
| r512 | 9.45 | 7 | 70 |

r512 的连通域数比 r2048 **变多**的图：**633 / 800**
r1024 的连通域数比 r2048 变多的图：34 / 800

**阈值文件**（`data/processed/thresholds.json`）：thin_radius_px.r2048 = 4.2426，skel_iter_k.r2048 = 13

## 三、主实验结果（测试集 200 张）

| 配置 | Dice | clDice | thin_sens | 来源 |
|---|---|---|---|---|
| frunet+dice | 85.67±0.06 | 86.45±0.06 | 65.51±0.10 | `results/stats/seed_variability.csv` |
| frunet+dice_cldice | 85.44±0.08 | 87.35±0.06 | 69.55±0.34 | `results/stats/seed_variability.csv` |
| unet+dice | 89.55±0.03 | 90.02±0.06 | 72.23±0.25 | `results/stats/seed_variability.csv` |
| unet+dice_cldice | 89.35±0.04 | 90.19±0.07 | 72.13±0.30 | `results/stats/seed_variability.csv` |

## 四、主对比（逐图配对，bootstrap 1000 次，Holm 校正）

| 模型 | 指标 | 差值 | 95% CI | Holm p | 来源 |
|---|---|---|---|---|---|
| frunet | cldice | +0.00898 | [+0.00809, +0.00996] | 2.19e-33 | `results/stats/contrast_main.csv` |
| frunet | dice | -0.00228 | [-0.00332, -0.00108] | 1.23e-08 | `results/stats/contrast_main.csv` |
| frunet | b0_err | +21.56830 | [+20.35820, +22.75000] | 2.01e-33 | `results/stats/contrast_main.csv` |
| frunet | b1_err | -0.54667 | [-0.70837, -0.39492] | 1.23e-08 | `results/stats/contrast_main.csv` |
| frunet | ep_diff | +38.58670 | [+36.42750, +40.73330] | 2.01e-33 | `results/stats/contrast_main.csv` |
| frunet | thin_sens | +0.04043 | [+0.03855, +0.04242] | 2.01e-33 | `results/stats/contrast_main.csv` |
| unet | cldice | +0.00169 | [+0.00126, +0.00213] | 1.65e-17 | `results/stats/contrast_main.csv` |
| unet | dice | -0.00207 | [-0.00247, -0.00169] | 2.23e-27 | `results/stats/contrast_main.csv` |
| unet | b0_err | +3.18167 | [+2.58162, +3.74862] | 4.46e-18 | `results/stats/contrast_main.csv` |
| unet | b1_err | +0.15333 | [-0.01333, +0.30171] | 0.312 | `results/stats/contrast_main.csv` |
| unet | ep_diff | +4.77167 | [+3.43146, +6.06517] | 3.74e-12 | `results/stats/contrast_main.csv` |
| unet | thin_sens | -0.00102 | [-0.00219, +0.00011] | 0.405 | `results/stats/contrast_main.csv` |

## 五、成功标准判定

> 标准（预注册第 5 节）：clDice 平均提升 ≥ 0.02 **且** 95% CI 下限 > 0，同时 Dice 平均下降 ≤ 0.005

| 模型 | clDice 提升 | CI 下限 | Dice 下降 | 判定 |
|---|---|---|---|---|
| unet | +0.00169 | +0.00126 | +0.00207 | **未通过** |
| frunet | +0.00898 | +0.00809 | +0.00228 | **未通过** |

来源：`results/stats/contrast_main.csv`、`results/stats/success_check.md`

## 六、按疾病分组的 clDice 收益

| 模型 | 疾病 | n | ΔclDice | 95% CI | p |
|---|---|---|---|---|---|
| frunet | AMD | 50 | +0.60 pp | [+0.48, +0.74] | 8.88e-15 |
| frunet | DR | 50 | +0.79 pp | [+0.64, +0.94] | 3.38e-14 |
| frunet | 青光眼 | 50 | +1.17 pp | [+0.93, +1.44] | 1.78e-15 |
| frunet | 正常 | 50 | +1.03 pp | [+0.84, +1.21] | 1.78e-15 |
| unet | AMD | 50 | +0.14 pp | [+0.09, +0.19] | 3.01e-06 |
| unet | DR | 50 | +0.23 pp | [+0.14, +0.33] | 5.31e-09 |
| unet | 青光眼 | 50 | +0.13 pp | [+0.00, +0.27] | 0.0181 |
| unet | 正常 | 50 | +0.17 pp | [+0.13, +0.21] | 5.32e-10 |

来源：`results/stats/gain_by_disease.csv`

## 七、按图像质量分层的 clDice 收益

| 模型 | 分层 | n | ΔclDice | 95% CI |
|---|---|---|---|---|
| frunet | good | 133 | +0.67 pp | [+0.60, +0.74] |
| frunet | poor | 67 | +1.35 pp | [+1.16, +1.57] |
| unet | good | 133 | +0.15 pp | [+0.12, +0.18] |
| unet | poor | 67 | +0.21 pp | [+0.09, +0.34] |

来源：`results/stats/gain_by_quality.csv`

## 八、疾病效应：加质量协变量前后

| 拟合 | 项 | 系数 | 95% CI | p |
|---|---|---|---|---|
| no_quality_mixed | AMD | +0.0039 | [-0.0391, +0.0469] | 0.859 |
| no_quality_mixed | DR | -0.0213 | [-0.0643, +0.0217] | 0.331 |
| no_quality_mixed | 青光眼 | -0.0909 | [-0.1339, -0.0479] | 3.43e-05 |
| with_quality_mixed | AMD | +0.0042 | [-0.0257, +0.0340] | 0.785 |
| with_quality_mixed | DR | -0.0030 | [-0.0338, +0.0278] | 0.848 |
| with_quality_mixed | 青光眼 | +0.0026 | [-0.0288, +0.0341] | 0.87 |

来源：`results/stats/disease_quality.csv`

## 九、GT 碎片化程度与 clDice 收益的相关

| 变量 | Spearman rho | p | n |
|---|---|---|---|
| b0_gt | -0.109 | 0.124 | 200 |
| n_small_frag | +0.051 | 0.470 | 200 |

来源：`results/stats/gain_vs_gt_fragmentation.csv`

## 十、H1 检验（损失效应 vs 结构效应）

| 指标 | 损失效应 | 结构效应 | 差值 | 95% CI |
|---|---|---|---|---|
| cldice | 0.0053 | 0.0320 | -0.0267 | [-0.0332, -0.0219] |
| dice | 0.0037 | 0.0389 | -0.0352 | [-0.0414, -0.0305] |
| b0_err | 12.3833 | 34.9117 | -22.5283 | [-24.3350, -20.8462] |
| b1_err | 0.6217 | 3.0500 | -2.4283 | [-2.7284, -2.1233] |
| bm_err | 12.3692 | 36.2842 | -23.9150 | [-25.6600, -22.2483] |
| ep_diff | 21.8675 | 65.9458 | -44.0783 | [-47.9984, -40.3445] |
| thin_sens | 0.0198 | 0.0522 | -0.0324 | [-0.0388, -0.0265] |

来源：`results/stats/h1_test.csv`

## 十一、分辨率 × 损失交互（H3）

| 指标 | 项 | 系数 | 95% CI | p |
|---|---|---|---|---|
| cldice | C(loss, Treatment('dice'))[T.dice_cldice] | +0.0024 | [+0.0004, +0.0045] | 0.0219 |
| cldice | hi_res | -0.0051 | [-0.0072, -0.0030] | 1.55e-06 |
| cldice | C(loss, Treatment('dice'))[T.dice_cldice]:hi_res | -0.0007 | [-0.0037, +0.0022] | 0.619 |
| ep_diff | C(loss, Treatment('dice'))[T.dice_cldice] | -46.2700 | [-49.2695, -43.2705] | 8.54e-201 |
| ep_diff | hi_res | -14.2300 | [-17.2295, -11.2305] | 1.43e-20 |
| ep_diff | C(loss, Treatment('dice'))[T.dice_cldice]:hi_res | +51.0417 | [+46.7997, +55.2837] | 5.74e-123 |
| thin_sens | C(loss, Treatment('dice'))[T.dice_cldice] | +0.0060 | [-0.0006, +0.0126] | 0.074 |
| thin_sens | hi_res | +0.0236 | [+0.0170, +0.0302] | 2.26e-12 |
| thin_sens | C(loss, Treatment('dice'))[T.dice_cldice]:hi_res | -0.0070 | [-0.0163, +0.0023] | 0.139 |

来源：`results/stats/resolution.csv`

## 十二、血管参数一致性（ICC(2,1)）

| 配置 | 参数 | ICC | 95% CI |
|---|---|---|---|
| unet+dice | fd | +0.651 | [+0.520, +0.740] |
| unet+dice | density | +0.974 | [+0.970, +0.980] |
| unet+dice | n_branch | +0.319 | [-0.090, +0.660] |
| unet+dice | n_end | +0.661 | [+0.520, +0.760] |
| unet+dicecl | fd | +0.668 | [+0.540, +0.760] |
| unet+dicecl | density | +0.973 | [+0.960, +0.980] |
| unet+dicecl | n_branch | +0.293 | [-0.090, +0.630] |
| unet+dicecl | n_end | +0.610 | [+0.380, +0.750] |
| frunet+dice | fd | +0.481 | [+0.270, +0.630] |
| frunet+dice | density | +0.944 | [+0.910, +0.960] |
| frunet+dice | n_branch | +0.259 | [-0.080, +0.590] |
| frunet+dice | n_end | +0.275 | [-0.090, +0.570] |
| frunet+dicecl | fd | +0.506 | [+0.340, +0.630] |
| frunet+dicecl | density | +0.948 | [+0.930, +0.960] |
| frunet+dicecl | n_branch | +0.056 | [-0.050, +0.180] |
| frunet+dicecl | n_end | +0.148 | [-0.070, +0.420] |

来源：`results/stats/vascular_icc.csv`

## 十三、血管参数误差配对比较

| 模型 | 参数 | clDice 误差 | dice 误差 | 更接近 GT | p |
|---|---|---|---|---|---|
| unet | fd | 0.01996 | 0.02022 | dice_cldice | 0.872 |
| unet | density | 0.00504 | 0.00493 | dice | 4.14e-05 |
| unet | n_branch | 70.66670 | 68.35670 | dice | 3.34e-11 |
| unet | n_end | 26.96670 | 24.77500 | dice | 0.000274 |
| frunet | fd | 0.03399 | 0.03717 | dice_cldice | 9.01e-11 |
| frunet | density | 0.00741 | 0.00733 | dice | 0.292 |
| frunet | n_branch | 434.44300 | 75.01830 | dice | 1.36e-30 |
| frunet | n_end | 99.94000 | 61.81670 | dice | 1.51e-34 |

来源：`results/stats/vascular_error_contrast.csv`

## 十四、失败案例分类

- 失败案例总数：126（来自 13 张图）
- 类型分布：漏断 120、桥接 6

| 类型 | 标签 | 数量 | 比例 |
|---|---|---|---|
| bridge | unlabeled_vessel | 6 | 100.0% |
| missing | crossing | 12 | 10.0% |
| missing | lesion | 2 | 1.7% |
| missing | poor_quality | 45 | 37.5% |
| missing | thin_low_contrast | 61 | 50.8% |

来源：`results/failure/cases.csv`、`results/failure/labels_C.csv`、`results/stats/failure_summary.csv`

## 十五、图表清单

| 文件 | 内容 |
|---|---|
| `results/figures/fig2_resolution.png` | 分辨率 × 损失（H3） |
| `results/figures/fig3_radius_recall.png` | 按血管半径分档的召回率 |
| `results/figures/fig4_disease_quality.png` | 疾病与质量对 clDice 收益的影响 |
| `results/figures/fig5_vascular_agreement.png` | 血管参数 Bland-Altman |
| `results/figures/fig6_failure_cases.png` | 漏断与桥接典型案例 |
| `results/figures/figS1_radius_hist.png` | 血管半径直方图（A6 产出） |
| `results/figures/table1_main.csv` | 主表 |
