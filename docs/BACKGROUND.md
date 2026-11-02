# 课题背景：为什么改方案、依据是什么

> 本文件说明阶段二方案（PPT）为什么要调整、新方案的研究问题、和原方案的区别，以及可能得到的结论。
> 技术细节见 `docs/SPEC.md`，任务见 `docs/TASK_BOARD.md`。

## 1. 一句话结论
PPT 的 2×2 大框架可以保留，但有四处必须改：**研究问题已被前人做过一半**、**W-Net 在 FIVES 上不是强基线**、**FIVES 的标注本身就有断点**、**疾病效应和图像质量混在一起**。

## 2. 查到的事实

| PPT 的设计 | 查到的事实 | 判断 |
|---|---|---|
| 研究问题 | Fadugba 等 2024 年（Berens 课题组）已在 FIVES 官方划分上比较了 U-Net、FR-UNet、W-Net 等 5 个模型 × 4 种损失（含 clDice），结论是损失和结构的影响都很小。但他们把 2048 原图缩到 512 训练，只用 Dice 和 MCC 评价，没测任何拓扑指标 | 必须重新定位 |
| W-Net 作强基线 | 同一研究中 FIVES 测试集 Dice：W-Net 85.7，U-Net 90.2，FR-UNet 90.4；W-Net 对图像质量和跨数据集变化也最敏感 | 换基线 |
| FIVES 标注"偏保守" | FIVES 原文：每张图两人标注，只保留两人都标了的像素；标注员被要求不要为了连续而补画。所以 GT 本身就有断点，而 clDice 的拓扑保证以 GT 拓扑正确为前提 | 必须处理 |
| 四类疾病亚组 | 基准研究发现图像质量的影响远大于疾病。FIVES 中光照质量合格率：青光眼 53.5%，正常 89%；青光眼组血管像素也最少 | 必须控制质量 |
| SCS-Net 无代码 | 有第三方实现 imed_vision（Apache-2.0），含 SFA、AFF 和多层侧输出监督，没人验证过能否达到论文水平 | 改用 FR-UNet |
| 训练分辨率 | 从 2048 原图裁 512 patch 比基准研究的整图缩放更好；但测试时需要整图滑窗推理 | 保留，补推理 |
| FOV 掩码 | FIVES 只提供原图、标注和质量评分表，没有 FOV 掩码 | 自己生成 |
| 病人泄漏 | 800 张图来自 573 人，每只眼最多一张；官方划分没有提按病人划分 | 写入局限 |
| 损失与指标 | cbDice（MICCAI 2024）指出 Dice+clDice 偏向粗血管；Skeleton Recall（ECCV 2024）开销比拓扑损失低 90% 以上；Betti matching（ICML 2023）比只数 Betti-0 更可靠 | 指标升级 |
| 下游血管参数 | 分形维数、血管密度在不同分割间较稳定（ICC 约 0.94）；弯曲度对分割的小变化很敏感 | 只用稳定参数 |

说明："缩到 512 后细血管基本消失或断开"是推断，要用分辨率对照实验（T15）来证实。

## 3. 新的研究问题
> 以往的 FIVES 基准研究把图像缩到 512、只看 Dice，结论是"损失函数不重要"。我们在接近原生的高分辨率下、用拓扑指标重新检验：拓扑损失能否减少细血管断裂？控制图像质量后，这种效果在不同疾病之间是否一致？它能否让下游血管参数更准确？

## 4. 和原方案的区别

**目标**

| | 原方案（PPT） | 新方案 |
|---|---|---|
| 核心问题 | 结构（SCS-Net vs W-Net）和损失（clDice）各自能减少多少细血管断裂 | 前人在低分辨率、只看 Dice 下得出"损失不重要"，在高分辨率、用拓扑指标看还成立吗 |
| 疾病亚组 | clDice 的收益在有病灶的组是否更大 | 先排除图像质量的干扰，再看疾病之间有没有差别 |
| 临床意义 | 不做下游任务 | 看分形维数、血管密度、分支点数是否更接近 GT |
| 成功的含义 | clDice 提升 ≥ 0.02 | 不论有没有提升，都能讲清原因 |

**过程**

| 环节 | 原方案 | 新方案 |
|---|---|---|
| 基线 | W-Net | U-Net |
| 结构对照 | SCS-Net | FR-UNet |
| 分辨率 | 512 patch，没考虑推理 | 高分辨率 patch + 滑窗推理，另加 512 与高分辨率对比 |
| 标注 | 默认 GT 正确 | 先分析 GT 自身有多少断点 |
| 拓扑指标 | Betti-0 | Betti matching + 骨架断点数 + 按血管粗细分档 |
| 统计 | 逐对 Wilcoxon | 混合效应模型，图像质量作协变量 |
| 新增 | 无 | 下游血管参数一致性 |

## 5. 可能得到的结论（实验前的预判）

| 问题 | 最可能 | 也可能 | 怎么解读 |
|---|---|---|---|
| clDice 能否减少断裂 | clDice 指标提升，Dice 基本不变，断点小幅减少 | clDice 提升但与 GT 比的 Betti 误差没改善 | 后者说明 GT 本身断裂会低估拓扑方法，结合 GT 拓扑分析讨论 |
| 分辨率是否重要 | 高分辨率下细血管召回率明显更高（最有把握） | 高分辨率下 clDice 收益仍很小 | 前者说明前人结论部分源于低分辨率；后者是在更严格条件下复核了前人结论 |
| 结构 vs 损失 | 两者对 Dice 影响都小，拓扑指标上损失略重要 | FR-UNet 在高分辨率下对细血管明显更好 | 后者说明结构要和分辨率搭配 |
| 疾病间是否一致 | DR、青光眼较差，但加入质量后差距缩小；亚组只能报趋势 | — | 影响分割的主要是图像质量而非疾病 |
| 下游参数 | 分形维数、密度各组都接近 GT；分支点数最可能体现 clDice 的好处 | 都没明显差别 | 后者说明常用参数上拓扑改进的临床收益有限 |

| 整体情形 | 结论写法 |
|---|---|
| 好 | 前人低估了拓扑损失；分辨率和拓扑损失对临床参数测量都有意义 |
| 中等（最可能） | 细血管连通性主要受分辨率和图像质量限制，拓扑损失是锦上添花 |
| 差 | 结合 GT 断点分析，解释标注方式和评价方法如何限制拓扑方法 |

这张对照表要在跑实验前写进预注册文档（C1），避免被质疑"看了结果再找说法"。

## 6. 参考资料
- FIVES 原文：Jin et al., *Scientific Data* 2022. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9352679/
- FIVES 基准研究：Fadugba et al., arXiv 2406.14994. https://arxiv.org/pdf/2406.14994 ；代码 https://github.com/berenslab/Retinal-Vessel-Segmentation-Benchmark （无许可证，只作参考）
- SCS-Net 第三方实现：https://github.com/Qsingle/imed_vision
- FR-UNet：https://github.com/lseventeen/FR-UNet
- clDice：Shit et al., CVPR 2021（本地 `clDice-master`）
- Skeleton Recall Loss：Kirchhoff et al., ECCV 2024. https://arxiv.org/pdf/2404.03010
- cbDice：Shi et al., MICCAI 2024. https://papers.miccai.org/miccai-2024/129-Paper0458.html
- soft skeleton 的局限：Menten et al., ICCV 2023
- Betti matching：Stucki et al., ICML 2023. https://github.com/nstucki/Betti-matching
- 血管参数稳定性：AutoMorph 相关研究 https://pmc.ncbi.nlm.nih.gov/articles/PMC11572755
