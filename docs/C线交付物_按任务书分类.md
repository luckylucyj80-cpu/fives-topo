# C 线交付物：按任务书分类

> 依据：`docs/TASKS_C_analysis_clinical.md`（C1–C10）与 `docs/TASK_BOARD.md`（T20–T28）
> 分支 `C/b9-integration-v2`｜21 个提交｜**95 个改动文件**｜未推送

**按任务的文件分布**（同一文件可能跨任务，下按主归属计）：

| 任务 | 文件数 |
|---|---|
| C7 正式统计 | 21 |
| C6 失败分析 | 17 |
| C8 血管参数一致性 | 15 |
| 其他（共有文件、工具脚本） | 14 |
| C9 图表 | 9 |
| C5 后处理对照 | 6 |
| **T28 答辩 PPT**（不进 git） | **0** |
| C10 报告 | 3 |
| C2 统计流水线 | 3 |
| C1 预注册 | 1 |
| C4 Frangi | 1 |
| **合计** | **95** |

---

## 总览：任务 ↔ 交付物 ↔ 提交

| 任务 | 编号 | 交付物 | 提交 |
|---|---|---|---|
| 预注册文档 | **C1** / T02 | `docs/PREREGISTRATION.md` | `376b3ed` |
| 统计流水线 | **C2** / T22 | `src/fivestopo/stats/models.py`、`scripts/c_stats.py` | `0a675d0` `983e50a` `11acd1d` |
| 血管参数 | **C3** / T24 | `scripts/c_vascular.py`（B 的 run 数据已备） | — |
| Frangi 基线 | **C4** | `results/metrics/frangi_r2048.csv` | `983e50a` |
| 后处理对照 | **C5** / T16 | `src/.../baselines/postproc.py`、`scripts/c_postproc.py`、3 个 close_r1 CSV | `aaedc6e` `62a9677` |
| 失败样本分析 | **C6** / T20 | 14 个文件（见下） | `c8edb60` `589a9f4` `212e1c7` `0c46191` `e7b1172` |
| 正式统计 | **C7** / T22+23 | 21 个 stats CSV | `0a675d0` `11acd1d` |
| 血管参数一致性 | **C8** / T24+25 | `clinical/agreement.py`、`c_vascular_agreement.py`、3 个 vascular_* CSV、11 个血管 CSV | `e421c42` `62a9677` |
| 图表 | **C9** / T26 | 5 张图 + `table1_main.csv` + `c_figures.py` | `95e80df` `e7b1172` |
| 报告统稿 | **C10** / T27 | `docs/REPORT.md`、`docs/REPORT_NUMBERS.md`、`c_report_numbers.py` | `ae7000e` `11acd1d` |
| **答辩准备** | **T28** | **PPT 全套（9 个文件，见第七节）** | `99b235e` `d065c45` `e65f28c` `3f27a81` |

---

## 一、C1 预注册文档（T02）

| 文件 | 说明 |
|---|---|
| `docs/PREREGISTRATION.md` | 研究问题 Q1–Q3、假设 H1–H4、20 个指标、成功标准（clDice ≥0.02 且 CI 下限 >0，Dice 降 ≤0.005）、α=0.3 / k=11,13、第 8 节 3 条偏离、第 10 节实测结果 |

**关键内容**：预注册在正式评估**之前**完成，固定了成功标准，避免事后调整。

---

## 二、C2 统计流水线（T22）

### 代码

| 文件 | 功能 |
|---|---|
| `src/fivestopo/stats/models.py` | 统计核心：α/k 过滤、配对 bootstrap、Wilcoxon+Holm、混合效应模型、分辨率分析、增益分层、ICC 输入准备 |
| `scripts/c_stats.py` | 流水线主入口（`--res` / `--alpha` / `--k`） |
| `tests/test_stats_c7_groups.py` | 分组筛选的单元测试 |

### 这批提交修的两个 bug

1. **`--alpha` 把 Dice 基线臂筛掉** → 配对对比全 NaN，不报错
2. **`aggregate_metrics` / `seed_variability` 丢 `res`/`mode`** → 分辨率分析恒空、table1 从 89.55 掉到 88.98

---

## 三、C3 血管参数（T24）

| 文件 | 说明 |
|---|---|
| `scripts/c_vascular.py` | 计算 `fd` / `density` / `n_branch` / `n_end`（`tortuosity` 因 skan 冲突未实现） |

**注**：本批提交里没有 `c_vascular.py` 本身（它在前序提交已在库）。本批新增的是它算出的 **11 个 CSV**（见第六节 C8）。

---

## 四、C4 Frangi 基线

| 文件 | 内容 |
|---|---|
| `results/metrics/frangi_r2048.csv` | Frangi 传统滤波的逐图指标 |

**结果**：Dice 22.69%、clDice 19.40%、b0_err 24,438、thin_sens 0.4813

**说明**：该文件在早前一次 rebase 时丢失，本批重新评估补回，数字与历史记录逐位一致。

---

## 五、C5 后处理对照（T16）

### 代码

| 文件 | 功能 |
|---|---|
| `src/fivestopo/baselines/postproc.py` | 闭运算、半径选择 |
| `scripts/c_postproc.py` | 对 3 个 unet+dice run 做 r=1..5 的闭运算 |
| `tests/test_baseline_postproc.py` | 单元测试 |

### 产出

| 文件 | 内容 |
|---|---|
| `results/metrics/close_r1_from_unet_dice_a0_k0_r2048_patch_s1.csv` | seed 1 闭运算后指标 |
| `results/metrics/close_r1_from_unet_dice_a0_k0_r2048_patch_s2.csv` | seed 2 |
| `results/metrics/close_r1_from_unet_dice_a0_k0_r2048_patch_s3.csv` | seed 3 |

**结论**：闭运算对 clDice 的改变是 **+0.00003**（≈不变），端点差 12.06→11.14。
**后处理替代不了损失函数。**

---

## 六、C6 失败样本分析（T20）

这是文件最多、协作最复杂的一项。

### 6.1 脚本（8 个）

| 脚本 | 功能 |
|---|---|
| `c_failure_cases.py` | 从 4 个配置各取 clDice 最差 10 张，提取漏断与桥接案例 |
| `c_cluster_cases.py` | 126 案例 → 71 个独立位置归并 |
| `c_make_locator.py` | 生成定位图（标出位置在原图上的坐标） |
| `c_make_overview.py` | 生成总览图（定位图 + 三面板网格） |
| `c_case_features.py` | 客观特征：血管半径、局部对比度、到分叉点距离、质量分 |
| `c_prepare_labels.py` | 生成标注模板 |
| `c_label_cases.py` | 按规则给标签 |
| `c_review_labels.py` | 复核用 |
| **`c_arbitrate_labels.py`** | **两人分歧仲裁，生成 labels_final** |
| `c_failure_summary.py` | 失败比例 + Cohen's kappa |

### 6.2 数据与标注（12 个）

| 文件 | 内容 |
|---|---|
| `cases.csv` | 126 个案例清单（case_id / run_id / image_id / type / y / x / length_px） |
| `clusters.csv` | 71 个独立位置 |
| `features.csv` | 每个位置的特征表 |
| `labels_C.csv` | **C 的标注**（AI 辅助） |
| `labels_A.csv` | **A 的独立标注**（含 note 列） |
| `labels_final.csv` | **仲裁定稿**（含 label_A / label_C / label_final / dice / arbitration） |
| `labels_C_METHOD.md` | C 的判据说明 |
| `labels_A_METHOD.md` | **A 的判据 + GT 几何错位发现** |
| `REVIEW_GUIDE.md` | 通用判据 |
| `annotate_sheet.csv` / `review_sheet.csv` / `labels_C_review.csv` | 标注过程记录 |

### 6.3 协作文档（2 个）

| 文件 | 内容 |
|---|---|
| `A11_给A的说明.md` | C 给 A 的操作说明（材料清单、怎么读图、标签定义） |
| `C_回复A的7个问题.md` | 逐条核实 A 提出的 7 个问题 |

### 6.4 数据集缺陷记录（2 个）

| 文件 | 内容 |
|---|---|
| `results/qc/gt_misalignment.csv` | **已废弃**的扫描结果（原图 black-hat 方法），保留供追溯 |
| `results/qc/gt_misalignment_DEPRECATED.md` | 废弃说明 + 正确方法指引 |

### 6.5 核心结论

| 项 | 结果 |
|---|---|
| 归并 | 126 案例 → 71 独立位置（33 处只被 1 个配置选中，5 处被全部 4 个选中） |
| 定稿分布 | `poor_quality` 75、`thin_low_contrast` 29、`crossing` 8、`other` 6、`lesion` 2 |
| 桥接 | 6 例全部来自 `test_023_A` 的 **GT 几何错位**，不是模型臆造 |
| kappa | 全部 126 例 **0.439**、漏断 120 例 **0.382**、桥接组**无定义** |
| 仲裁 | 采纳 A 36 处、C 11 处（按客观规则：Dice 阈值、血管半径、预注册细血管阈值） |

**最重要的发现**：`test_023_A` 的 GT 与原图存在 **3–15 px 几何错位**（像小角度旋转）。
校正后 Dice 70.6 → 90.1。该图官方质量评分是**满分**，说明质量分不能反映标注几何。

---

## 七、C7 正式统计与疾病/质量拆分（T22 + T23）

### 21 个统计表

**主分析（5 个）**

| 文件 | 内容 |
|---|---|
| `contrast_main.csv` | 配对差值：clDice−Dice，2 模型 × 7 指标，含 95% CI 与 p |
| `contrast_struct.csv` | 结构对比（U-Net vs FR-UNet） |
| `h1_test.csv` | H1 检验：损失效应 vs 结构效应 |
| `seed_variability.csv` | 每个配置 3 种子的均值±标准差 |
| `success_check.md` | 成功标准判定 |

**混合效应模型（7 个）**

`mixed_dice.csv`、`mixed_cldice.csv`、`mixed_b0_err.csv`、`mixed_b1_err.csv`、`mixed_bm_err.csv`、`mixed_ep_diff.csv`、`mixed_thin_sens.csv`

**分辨率对照（1 个）**

`resolution.csv` — 6 个指标的 res×loss 交互项

**疾病与质量（4 个）**

| 文件 | 内容 |
|---|---|
| `disease_quality.csv` | 控制质量前后的疾病系数对比（青光眼 −0.0909 → +0.0026） |
| `gain_by_disease.csv` | 按疾病分组的 clDice 收益 |
| `gain_by_quality.csv` | 按图像质量分层的收益 |
| `gain_vs_gt_fragmentation.csv` | GT 碎片化程度与收益的相关性 |

**本批修正的关键结论**

`resolution_analysis` 原先只分析 `cldice/ep_diff/thin_sens`，**漏了 `b0_err`**。
补上后：**b0_err 交互项 +28.13（p=9e-136）**，而 clDice 交互项 −0.0007（p=0.62）。

→ **H3 从「推翻」改为「部分推翻」**：clDice 在 r2048 下增加碎片（30.87→34.05），在 r512 下大幅抑制（38.67→13.72）。

---

## 八、C8 血管参数一致性（T24 + T25）

### 代码

| 文件 | 功能 |
|---|---|
| `src/fivestopo/clinical/agreement.py` | ICC(2,1)、Bland-Altman、误差配对比较 |
| `scripts/c_vascular_agreement.py` | 一致性分析主入口 |
| `tests/test_clinical_agreement.py` | 单元测试 |

### 一致性三表

| 文件 | 内容 |
|---|---|
| `vascular_icc.csv` | ICC(2,1)，4 配置 × 4 参数 |
| `vascular_ba.csv` | Bland-Altman（偏差与一致性界限） |
| `vascular_error_contrast.csv` | \|clDice−GT\| vs \|dice−GT\| 的配对 Wilcoxon |

### 11 个血管参数 CSV

| 配置 | 种子 |
|---|---|
| unet + dice | s2、s3 |
| unet + dice_cldice | s1、s2、s3 |
| frunet + dice | s1、s2、s3 |
| frunet + dice_cldice | s1、s2、s3 |

**核心结论**

| 参数 | ICC 范围 | 可用性 |
|---|---|---|
| density | 0.945–0.974 | ✅ 可靠 |
| fd | 0.481–0.668 | 🟡 中等 |
| n_end | 0.148–0.661 | ❌ 不可用 |
| n_branch | 0.056–0.319 | ❌ 不可用 |

**`frunet_dicecl` 的 n_branch 异常**：中位 632（其他配置约 80，GT 154）。
已排查：阈值从 0.05 扫到 0.60，n_branch 只变 7% → **不是阈值问题**，
是该模型的骨架**毛刺化**（周长/面积比 0.191 vs 其他 0.168–0.170）。

---

## 九、C9 图表（T26）

### 代码

| 文件 | 功能 |
|---|---|
| `scripts/c_figures.py` | 生成全部图表 |
| `src/fivestopo/viz/overlays.py` | 三面板案例图合成 |
| `tests/test_viz_figures.py` / `test_viz_overlays.py` | 单元测试 |

### 图表（6 个文件）

| 文件 | 内容 | 对应报告 |
|---|---|---|
| `fig2_resolution.png` | 分辨率 × 损失（4 指标 + 交互项） | §4.3（H3） |
| `fig3_radius_recall.png` | 按血管半径分档的召回率 | §4.2 |
| `fig4_disease_quality.png` | 疾病与质量对收益的影响 | §4.4（Q2） |
| `fig5_vascular_agreement.png` | Bland-Altman 六宫格 | §4.6（Q3） |
| `fig6_failure_cases.png` | 漏断与桥接典型案例 | §4.8 |
| `table1_main.csv` | 主表 | §4.1 |

**注**：`figS1_radius_hist.png` 本批未改动（已在 origin/main）。

**fig2 的重画**：原版只有 clDice/ep_diff/thin_sens 三个面板，**漏了 b0_err**——
而它是四组差异最大的指标。重画后加 b0_err 面板，交互项从 1 列改为 2 列。

---

## 十、C10 报告统稿（T27）

| 文件 | 内容 |
|---|---|
| `docs/REPORT.md` | **项目报告**，8,512 汉字 / 26,331 字符，6 章 + 3 附录 |
| `docs/REPORT_NUMBERS.md` | 数字清单，每个数字标注来源文件 |
| `scripts/c_report_numbers.py` | 自动生成数字清单 |

### 报告结构

```
摘要
1 引言（对前人工作的两点质疑）
2 数据（含 GT 拓扑分析）
3 方法（2×2×3 设计、统计方法）
4 结果（Q1–Q3，9 个子节）
5 讨论（H1–H4 检验、临床意义、14 条局限）
6 结论
附录 A 可复现路径 / B 图表清单 / C 分工说明
```

### 核心结论

1. clDice 有效但远未达预注册门槛（+0.17 / +0.90 pp vs 门槛 2 pp）
2. 结构与损失强交互（FR-UNet 收益是 U-Net 的 5.3 倍）
3. **分辨率交互依指标而异**（clDice 上不显著，b0_err 上极显著）
4. 控制质量后青光眼疾病效应消失（−0.091 → +0.003）
5. 下游只有 density 可靠
6. GT 的断裂与几何错位是评价拓扑方法的根本限制

**H1–H4：1 个支持、1 个部分推翻、2 个推翻。**

---

## 十一、T28 答辩准备（PPT 全套）

### 11.1 产生的文件（9 个）

| # | 文件 | 位置 | 说明 |
|---|---|---|---|
| 1 | `期末汇报_第8组.pptx` | `docs/` | C 的初稿（15 页，基于官方模板） |
| 2 | `期末汇报_第8组_A修改版.pptx` | 仓库外 | A 的修改版（16 页，重写全部讲稿） |
| 3 | **`期末汇报_第8组_定稿.pptx`** | **`docs/`** | **最终定稿（16 页，交付物）** |
| 4 | `期末汇报_A修改说明.md` | 仓库外 | A 的逐页修改说明 |
| 5 | `期末汇报_C修改说明.md` | `docs/` | C 的逐页修改说明（供 B 接手） |
| 6 | `build_ppt.py` | `scripts/` | C 从模板生成 PPT 的脚本 |
| 7 | `c_finalize_ppt.py` | `scripts/` | C 在 A 版基础上定稿的脚本 |
| 8 | `期末汇报_交接给B_20261206.zip` | 仓库外 | 给 B 的交接包（3.82 MB） |
| 9 | `期末汇报_A修改版_素材.zip` | 仓库外 | A 的素材（F1–F4 新图 + 分析脚本） |

### 11.2 **全部不进 git**（按组内决定，2026-12-06）

T28 的所有产物**都不纳入版本控制**，提交 `68248a8` 已把它们移出索引
（`git rm --cached`，本地文件完好），并在 `.gitignore` 加了忽略规则。

| # | 文件 | 位置 | 大小 | 说明 |
|---|---|---|---|---|
| 1 | `期末汇报_第8组.pptx` | `docs/` | 1.22 MB | C 的初稿（15 页） |
| 2 | `期末汇报_第8组_定稿.pptx` | `docs/` | 1.95 MB | **最终交付**（16 页） |
| 3 | `期末汇报_C修改说明.md` | `docs/` | 9 KB | C 的逐页修改说明（供 B） |
| 4 | `build_ppt.py` | `scripts/` | 26.6 KB | C 从模板生成 PPT 的脚本 |
| 5 | `c_finalize_ppt.py` | `scripts/` | 8.2 KB | C 在 A 版基础上定稿的脚本 |
| 6 | `PPT_CONTENT.md` | `docs/` | 24.3 KB | 11 月中期汇报逐页草稿（此前一直未跟踪） |
| 7 | `期末汇报_第8组_A修改版.pptx` | 仓库外 | 1.95 MB | A 的修改版 |
| 8 | `期末汇报_A修改说明.md` | 仓库外 | 9.6 KB | A 的逐页修改说明 |
| 9 | `期末汇报_A修改版_素材.zip` | 仓库外 | 1.2 MB | A 的素材（F1–F4 新图 + 脚本） |
| 10 | `期末汇报_交接给B_20261206.zip` | 仓库外 | 3.82 MB | 给 B 的交接包 |

### 11.3 `.gitignore` 规则

```gitignore
# 答辩 PPT 相关的一切都不进 Git（按组内决定，2026-12-06）
docs/期末汇报_*.pptx
docs/期末汇报_*.md
docs/PPT_CONTENT.md
scripts/*_ppt.py
scripts/build_ppt.py
```

### 11.4 PPT 的交付方式

不走 git，走**打包**：

```
期末汇报_交接给B_20261206.zip  (3.82 MB)
├── README_给B.md
├── 1_待修改的PPT/期末汇报_第8组_定稿.pptx
├── 2_修改说明/（A 的 + C 的）
├── 3_历史版本/期末汇报_第8组_A修改版.pptx
├── 4_脚本/c_finalize_ppt.py
└── 5_数据依据/（labels_final.csv + failure_summary.csv）
```

### 11.5 对仓库的影响

- **体积减少约 3.2 MB**（两个 pptx 占主要部分）
- 后续 PPT 迭代不再产生 git 记录
- PPT 的历史版本只能靠本地文件和 zip 包追溯，**不在版本库里**

### 11.6 PPT 的演进过程

| 阶段 | 页数 | 谁做的 | 主要内容 |
|---|---|---|---|
| 初稿 | 15 | C | 基于官方模板逐页填写，含 6 处【待补】标记 |
| A 修改版 | 16 | A | 扩页、重写全部讲稿、修正 C 的多处错误 |
| **定稿** | **16** | **C** | 在 A 版上做 3 页局部修改，填入 kappa 与定稿分布 |

### 11.7 定稿的最终状态

| 项 | 值 |
|---|---|
| 页数 | 16 |
| 大小 | 2.00 MB |
| 占位符残留 | **0 处** |
| 讲稿 | 每页都有，第 1 页含时间分配，第 16 页含 7 个答辩问答 |
| 封面 | 第 8 组 / **第 1 批** / **童立** / **2026.12.07** |

### 11.8 定稿的 16 页结构

| 页 | 标题 | 内容来源 |
|---|---|---|
| 1 | 封面 | — |
| 2 | 一页看懂本项目 | C 的数据（90.02 / +0.90 / 200 / 3） |
| 3 | 临床问题与项目意义 | C（含 fig3 召回曲线） |
| 4 | 相关工作与本项目的定位 | A |
| 5 | 数据集与实验设置 | A |
| 6 | 方法总览 | **B**（6 步流水线图） |
| 7 | 关键技术细节 | **B**（clDice 组合损失 + 高分辨率策略，含 fig2） |
| 8 | 主要结果 | **B 训练 + C 统计**（4 配置 × 5 指标，含 F2 配对差图） |
| 9 | 疾病与图像质量 | **C**（含 fig4 + 两张结论卡） |
| 10 | 分辨率 × 损失（A12） | **A**（含 F3） |
| 11 | 血管参数与消融 | **C**（含 fig5 BA 图 + 消融表） |
| 12 | 错误分析（A11 双人标注） | **C + A**（含 F4） |
| 13 | 临床价值与落地可行性 | C |
| 14 | 局限性与未来工作 | 全员（6 条局限） |
| 15 | 组内分工与收获 | 全员 |
| 16 | 致谢 | — |

### 11.9 待 B 处理的两件事（已写进 PPT 局限与交接包）

1. **FR-UNet + Dice 阈值卡在网格下限 0.05** — 需在 val 上扫 0.01–0.05 复查
2. **FR-UNet 整体偏低**（Dice 85.67 vs 文献 90.2）— 需确认收敛性与学习率

---

## 十二、其他支撑文件

| 文件 | 归入 | 说明 |
|---|---|---|
| `docs/SPEC.md` | 共有文件 | 本批加了 4 条变更记录（2 条 A、2 条 C） |
| `results/all_metrics.csv` | 共有 | 4400 行 / 22 run / 35 列，本轮重新汇总（含 frangi 与 postproc） |
| `.gitignore` | 共有 | 新增忽略 `results/failure/locator/` 与 `overview/`（标注辅助图，约 8 MB，可重建） |
| `c_evaluate_serial.py` | 工具 | 串行评估（沙箱不支持多进程，替代 ProcessPoolExecutor） |
| `docs/待提交内容汇总.md` | 整理文档 | 交付前规模与内容汇总 |
| `docs/C线交付物_按任务书分类.md` | 本文件 | 按任务书重新分类 |

### C6 的 9 个脚本（原先漏列）

| 脚本 | 功能 |
|---|---|
| `c_failure_cases.py` | 提取失败案例（4 配置各取 clDice 最差 10 张） |
| `c_cluster_cases.py` | 126 案例 → 71 位置归并 |
| `c_make_locator.py` | 定位图 |
| `c_make_overview.py` | 总览图 |
| `c_case_features.py` | 客观特征表 |
| `c_prepare_labels.py` | 标注模板 |
| `c_label_cases.py` | 按规则打标签 |
| `c_review_labels.py` | 复核 |
| `c_failure_summary.py` | 比例 + kappa |

---

## 十三、待补缺口

| 项 | 任务 | 状态 |
|---|---|---|
| 外部验证 + 人类上限 | **A10 / T21** | ❌ 未做（A 负责） |
| 第三种损失 | T17 (B10) | ❌ 未做（可选，建议明确「不做」） |
| 疾病差异用 GT vs 预测比较 | T25 (C8 可选) | ❌ 未做 |
| FR-UNet 阈值复查 | — | ⏳ 待 B |
| 推理测试环境 | — | ❌ 未记录 |
