# 成员 C 任务书 · 分析与临床

> 先读 `AGENTS.md` 和 `docs/SPEC.md`。本文件中的路径、列名、签名都来自 SPEC，冲突时以 SPEC 为准。
> 你拥有的目录：`src/fivestopo/baselines/`、`clinical/`、`stats/`、`viz/`、`scripts/c_*.py`、对应的 `tests/`。

## 你在整个项目里的位置
- 你是**下游**：把 A 的指标和 B 的预测变成结论、图表和报告。
- 训练要很久，你不用等：A 的**假预测**（J2）一出来，你就能把全部分析流水线写完，真结果出来后重跑即可。
- 你还负责两个对照基线（Frangi、后处理），它们的输出也是 run 目录，格式见 SPEC 4.3。

| 任务 | T 编号 | 检查点 | 依赖 |
|---|---|---|---|
| C1 预注册文档 | T02 | J2 前定稿 | A6（阈值）、B8（α、k） |
| C2 统计流水线 | T22 | J2 | A7、A9 |
| C3 血管参数 | T24 | J2 | A5、A7 |
| C4 Frangi 基线 | T16 | J4 | A5 |
| C5 后处理对照 | T16 | J4 | B9 的 unet+dice |
| C6 失败样本分析 | T20 | J4 | B9、A8 |
| C7 正式统计与疾病 / 质量拆分 | T22、T23 | J4 | A9 |
| C8 血管参数一致性（正式） | T24、T25 | J4 | C3、B9 |
| C9 图表 | T26 | J5 | C7、C8、A6 |
| C10 报告统稿 | T27 | J5 | 全部 |

---

## C1 预注册文档

**目标**：`docs/PREREGISTRATION.md`，在主实验开始前定稿并发给老师。

**必须写清楚的内容**
1. 研究问题 Q1–Q3 和分辨率附加问题（抄 SPEC 0.1）。
2. 假设：
   - H1：在细血管连通性指标（cldice、ep_diff、thin_sens）上，损失的主效应大于结构的主效应。
   - H2：控制图像质量后，clDice 的收益在四类疾病间没有显著差异（只报趋势）。
   - H3：分辨率 × 损失有交互，clDice 在高分辨率下收益更大。
   - H4：拓扑损失让 n_branch 和 fd 更接近 GT（ICC 更高、绝对误差更小）。
3. 主指标 cldice；次要指标见 SPEC 5.1；细血管阈值、k、α 的具体数值（来自 A6、B8）。
4. 成功标准：每个模型 cldice 平均提升 ≥ 0.02 且 95% CI 下限 > 0，同时 Dice 平均下降不超过 0.005。
5. 统计方法（C2 写的内容）。
6. **结果 → 解读对照表**：

| 情形 | 判定条件 | 结论写法 |
|---|---|---|
| 好 | 达到成功标准，且 ep_diff、thin_sens 同向改善 | 拓扑损失在高分辨率下有效，前人低估了它 |
| 中等 | cldice 提升但未达 0.02，或只在部分指标上显著 | 收益小但稳定，细血管连通性主要受分辨率和图像质量限制 |
| 差 | cldice 无显著提升 | 结合 GT 拓扑分析和失败分析解释原因 |
| 特殊 | cldice 提升但 b0_err 变差 | 检查 C6 中"桥接"类案例，讨论 GT 本身断裂对评价的影响 |

```text
给 AI 的提示：
读 AGENTS.md、docs/SPEC.md 和 TASKS_C 的 C1。根据这些内容起草 docs/PREREGISTRATION.md，
结构按 C1 列出的 6 点。数值暂时空着的地方用【待填：来源任务编号】标出。语言简洁，给老师看。
```

---

## C2 统计流水线（先在假数据上写完）

**目标**：`scripts/c_stats.py` 读 `results/all_metrics.csv`，产出 SPEC 6.2 的全部表格。

**措施**（`src/fivestopo/stats/`）
1. **筛选主实验数据**：`kind=="model"`、`mode=="patch"`、`res==RES_MAIN`、alpha 和 k 为选定值。
2. **种子平均**：对每个 (model, loss, image_id) 把 3 个种子的指标取平均，得到 `df_img`。种子间波动另算：每个 run 先对图像求平均，再求每个配置的均值 ± 标准差，用于结果表。
3. **混合效应模型**（statsmodels）：
   ```python
   smf.mixedlm(
       f"{metric} ~ C(model, Treatment('unet')) * C(loss, Treatment('dice'))"
       " + C(disease, Treatment('N')) + q_illum + q_blur + q_contrast",
       data=df_img, groups=df_img["image_id"]).fit(reml=True)
   ```
   每个指标输出 `results/stats/mixed_<metric>.csv`。
4. **主对比**（每个模型分别做）：逐图配对差值 `dice_cldice − dice`；按图像有放回 bootstrap 1000 次（种子 2024）取 2.5% 和 97.5% 分位作 CI；Wilcoxon 符号秩检验；对指标族 [cldice, dice, b0_err, b1_err, bm_err, ep_diff, thin_sens] × 2 个模型统一做 Holm 校正 → `contrast_main.csv`。
5. **结构对比**同样做一遍：`frunet − unet`，分别在两种损失下。
6. **H1 检验**：统一成"改善方向"（误差类指标取负号），损失效应 = 两个模型上 (dicecl − dice) 的平均，结构效应 = 两种损失上 (frunet − unet) 的平均；对 |损失效应| − |结构效应| 做 bootstrap CI。
7. **成功标准判定**：按 C1 的成功标准逐条写 `success_check.md`。
8. **分辨率分析**：取 unet × {dice, dice_cldice} × {r512 整图, RES_MAIN patch}，同样用混合模型，重点看 `res × loss` 交互项。

**验收**
- 在 A 的 12 个假 run 上（`all_metrics.csv --include-fake`）全部跑通，并能检出假数据里人为设定的"dicecl 断点更少"。
- 单元测试：用一个已知差值的合成表，bootstrap CI 能覆盖真值。

```text
给 AI 的提示：
读 SPEC 第 5.3、6.2 节和 TASKS_C 的 C2。在 src/fivestopo/stats/ 实现上述 8 步，scripts/c_stats.py 调用。
先用 results/all_metrics.csv（含假 run）开发。函数要能处理"某些配置还没有结果"的情况（跳过并打印提示）。
```

---

## C3 血管参数（先在假数据上写完）

**目标**：`results/vascular/<run_id>.csv` 和 `results/vascular/gt.csv`（SPEC 6.1）。

**措施**（`src/fivestopo/clinical/vascular.py`）
```python
def fractal_dimension(mask: np.ndarray, fov: np.ndarray, sizes=(2,4,8,16,32,64,128,256)) -> float
def vessel_density(mask: np.ndarray, fov: np.ndarray) -> float
def branch_points(skel: np.ndarray) -> int        # 邻居 ≥3 的像素按 8 邻域合并成团后计数
def tortuosity(skel: np.ndarray, min_len: int = 20) -> float   # 可选，用 skan；没做就返回 nan
def vascular_params(mask, fov) -> dict            # 键：fd, density, n_branch, n_end, tortuosity
```
- 骨架和端点用 A 的 `fivestopo.eval.topology.skeleton` 和 `endpoints`，不要重写。
- 预测图二值化用 run 目录里的 `threshold.json` 和 A 的 `binarize`。
- `scripts/c_vascular.py --run <run_id>` 或 `--gt`；只算测试集。

**验收（tests/test_clinical_vascular.py）**
- 一条直线的分形维数接近 1，填满的方块接近 2。
- 一个"Y"形骨架：n_branch = 1、n_end = 3。

```text
给 AI 的提示：
读 SPEC 第 6.1 节和 TASKS_C 的 C3。实现 vascular.py 和 scripts/c_vascular.py，
骨架、端点、二值化调用 A 的 fivestopo.eval.topology / metrics。先写两个合成测试。
```

---

## C4 Frangi 基线

**目标**：run 目录 `results/runs/frangi_r2048/`，格式符合 SPEC 4.3。

**措施**（`src/fivestopo/baselines/frangi.py`）
1. 输入用 `data/processed/r2048/images`（绿通道 + CLAHE，血管是暗的）。
2. `skimage.filters.frangi(img, sigmas=range(1, 9), black_ridges=True)`。
3. 响应除以 FOV 内的 99.5 分位数，裁剪到 [0,1] 作为"概率"；FOV 外置 0。
4. 阈值按 SPEC 4.3 的规则在验证集上选。
5. 写 `run_meta.json`（`kind="frangi"`），用 `a_check_run.py` 检查后交给 A 评估。

```text
给 AI 的提示：
读 SPEC 第 4.3 节和 TASKS_C 的 C4。实现 baselines/frangi.py 和 scripts/c_frangi.py，
数据用 fivestopo.data.sample 读取，输出目录严格按 SPEC 4.3，最后运行 scripts/a_check_run.py 自查。
```

---

## C5 后处理对照

**目标**：回答"不改损失、只做形态学闭运算，能否达到 clDice 的连通性"。

**措施**（`src/fivestopo/baselines/postproc.py`）
1. 对主实验的 3 个 `unet + dice` run：用其阈值二值化后，做半径 r ∈ {1, 2, 3, 4, 5} 的圆盘闭运算。
2. **在验证集上**选 cldice 最高的 r（相同则取较小的 r）。
3. 结果存为新的 run：`close_r{r}_from_<源 run_id>`，`pred_val/` 和 `pred_test/` 都要写，概率图存 0/255，`threshold.json` 阈值 0.5、`criterion="fixed_binary"`，`kind="postproc"`。
4. 用 `scripts/a_check_run.py` 自查后交给 A 评估。

---

## C6 失败样本分析

**目标**：把断裂和"多连"归类，回答"是模型的问题还是 GT 的问题"。

**措施**（`src/fivestopo/viz/overlays.py`，脚本 `scripts/c_failure_cases.py --run <run_id>`）
1. 对主实验每个配置的种子 1，取测试集 cldice 最差的 10 张图。
2. 找两类候选：
   - **漏断**：S(G) ∧ ¬dilate(P, 1) 的连通片段，长度 ≥ 15 像素；
   - **桥接**：P ∧ ¬dilate(G, 2) 的连通片段，长度 ≥ 15 像素，且同时接触 G 的两个不同连通域。
3. 每张图每类取最长的 3 个，以其中心裁 160×160：原图、GT、预测叠加（GT 绿、预测红、重叠黄）拼成一张，存 `results/failure/cases/<case_id>.png`，并写 `results/failure/cases.csv`：`case_id, run_id, image_id, type, y, x, length_px`。
4. 分类标签：
   - 漏断：`thin_low_contrast`（细且对比度低）、`lesion`（病灶遮挡）、`poor_quality`（整体质量差）、`crossing`（血管交叉处）、`other`
   - 桥接：`unlabeled_vessel`（确实是血管，GT 漏标）、`false_bridge`（不是血管）、`unsure`
5. 你和 A **各自独立**填 `results/failure/labels_C.csv`、`labels_A.csv`，算 Cohen's kappa，再讨论分歧得到 `labels_final.csv`。
6. 统计每个配置下各类别的比例 → `results/stats/failure_summary.csv`。

**这一步的意义**：如果大量"桥接"被判为 `unlabeled_vessel`，就直接证明 GT 本身断裂会低估拓扑方法，这是报告讨论部分的核心论据。

---

## C7 正式统计与疾病 / 质量拆分

**措施**
1. 主实验全部完成（J4）后，A 重新生成 `all_metrics.csv`，你重跑 C2。
2. **疾病与质量拆分** → `disease_quality.csv`：
   - 模型一：`metric ~ C(disease) + C(model)*C(loss)`（不含质量项）；
   - 模型二：加入 `q_illum + q_blur + q_contrast`；
   - 对比两个模型里疾病系数的大小和显著性。
3. 每类疾病分别算 clDice 收益（dicecl − dice）的均值和 bootstrap CI；每类只有约 50 张，只描述趋势。
4. 按质量分层（q_sum = 3 为"好"，< 3 为"差"）重复第 3 步。
5. 结合 A6 的 `gt_topology.csv`：检查 GT 碎片数多的图像，clDice 收益是否更小（Spearman 相关）。

---

## C8 血管参数一致性（正式）

**措施**
1. 对 GT 和所有主实验 run 跑 C3。
2. 每个配置先对 3 个种子的参数取平均，再与 GT 比较：
   - ICC(2,1)：`pingouin.intraclass_corr`，取 `ICC2` 一行；
   - Bland-Altman：平均差和 95% 一致性界限；
   - 配对比较 `|参数_dicecl − GT|` 与 `|参数_dice − GT|`，用 Wilcoxon 检验。
3. 输出 `vascular_icc.csv`、`vascular_error_contrast.csv`。
4. （可选，T25）分别用 GT 和预测图的参数比较四类疾病（Kruskal-Wallis，报告 η²），看"疾病间差异"的结论是否一致。

---

## C9 图表

统一风格：matplotlib，300 dpi，中文字体用思源黑体或微软雅黑；配色固定为 **Dice 灰色、Dice+clDice 青色**，**U-Net 实线、FR-UNet 虚线**。所有图由 `scripts/c_figures.py` 一次生成。

| 文件 | 内容 |
|---|---|
| `table1_main.csv` | 每个配置一行：dice、cldice、b0_err、bm_err、ep_diff、thin_sens 的均值 ± 种子间标准差，参数量，单图推理时间；另加 Frangi、后处理、人类上限（DRIVE） |
| `fig2_resolution.png` | 横轴分辨率（r512 整图 / 主分辨率 patch），分组柱状图对比两种损失；三个子图：cldice、ep_diff、thin_sens |
| `fig3_radius_recall.png` | 横轴血管半径档（rec_bin1–5），纵轴召回率；4 个主配置实线 / 虚线，r512 两条另用浅色，误差棒为种子间标准差 |
| `fig4_disease_quality.png` | a：四类疾病的 cldice 收益及 CI；b：按质量好 / 差分层；c：疾病系数加质量项前后的森林图 |
| `fig5_vascular_agreement.png` | fd、density、n_branch 三个参数的 Bland-Altman 图，对比 dice 和 dice_cldice |
| `fig6_failure_cases.png` | 漏断和桥接各 3 个典型案例 |
| `figS1_radius_hist.png` | A6 生成，直接引用 |

---

## C10 报告统稿

**分工方式（2026-11-02 组内确认）**：按章节分写。A 写数据、GT 拓扑分析、评估指标、分辨率对照；B 写模型、训练设置、主实验结果；C 写引言、统计方法、疾病与质量分析、血管参数、失败分析、讨论，并负责统稿，把三部分的术语、图号、引用统一起来。

**结构建议**（10 页以内）：引言（问题与前人工作的局限）→ 数据（FIVES、GT 拓扑分析）→ 方法（2×2 设计、分辨率对照、指标、统计，附预注册）→ 结果（按 Q1–Q3）→ 讨论（与 Fadugba 2024 对比、GT 断裂的影响、临床意义）→ 局限（GT 断裂、病人可能跨集合、亚组样本少、单中心亚洲人群）→ 分工说明。

报告里的每个数字都要能对应到 `results/` 下的某个文件。
