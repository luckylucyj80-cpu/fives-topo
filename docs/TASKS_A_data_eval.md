# 成员 A 任务书 · 数据与评估

> 先读 `AGENTS.md` 和 `docs/SPEC.md`。本文件中的路径、列名、签名都来自 SPEC，冲突时以 SPEC 为准。
> 你拥有的目录：`src/fivestopo/data/`、`src/fivestopo/eval/`、`scripts/a_*.py`、对应的 `tests/`。

## 你在整个项目里的位置
- 你是**上游**：B 训练要用你的数据和 `load_sample()`；C 统计要用你的 `all_metrics.csv`。
- 你也是**质检员**：所有 run 都要通过你的 `validate_run_dir()` 和评估脚本才算数。
- 先做 A1–A6（数据，检查点 J1），再做 A7–A9（假预测和评估，检查点 J2、J3）。

| 任务 | T 编号 | 检查点 | 被谁等着 |
|---|---|---|---|
| A1 元数据 | T03 | J1 | 全员 |
| A2 FOV 掩码 | T04 | J1 | B、C |
| A3 数据划分 | T05 | J1 | 全员 |
| A4 预处理与多分辨率 | T06 | J1 | B |
| A5 统一读取接口 | T06 | J1 | B、C |
| A6 GT 拓扑与阈值 | T07 | J1 | B（k）、你自己（细血管阈值）、C |
| A7 假预测生成 | — | J2 | C |
| A8 指标库 | T18、T19 | J2 | 你自己、C、B（选模型时用 cldice） |
| A9 评估、格式检查与汇总 | T18 | J2、J3 | C |
| A10 外部验证与人类上限 | T21 | J4 | C |
| A11 失败分析第二评分员 | T20 | J4 | C |
| A12 分辨率对照实验 | T15 | J4 | C |

---

## A1 下载 FIVES 并生成元数据

**目标**：得到 `data/processed/metadata.csv`（SPEC 3.3）。

**已核实的数据事实（2026-11-03，孙炳杰本地数据）**
- 目录：`train/Original`、`train/Ground truth`、`test/Original`、`test/Ground truth`、`Quality Assessment.xlsx`，与 SPEC 3.1 一致。
- `train/Original` 里多了一个 Windows 缩略图缓存 `Thumbs.db`。**只匹配 `*.png`**，不要按文件个数断言。
- 每类图像数：训练集 A/D/G/N 各 150，测试集各 50。
- 全部 1600 张都是 2048×2048、8 位。原图都是 RGB。标注大多是三通道相同的 RGB（只有 0 和 255），有 10 张是 RGBA（train 的 107–111_A、261_D、316_G、404_G，test 的 28_A、29_A），但 alpha 全为 255，`common.io.read_mask` 读出来是对的。
- 质量表两个 sheet `Train`（600 行）、`Test`（200 行），表头为 `Disease, Number, IC, Blur, LC`：`IC` = 光照与色彩 → `q_illum`，`Blur` → `q_blur`，`LC` = 低对比度 → `q_contrast`，取值 0/1。`Disease` 是字母 A/D/G/N。
- 表中"序号 + 疾病"与文件名完全一致（0 处不符）；三项合格数合计 644 / 669 / 765，与 FIVES 原文表 3 吻合。
- 本地数据通过目录链接（junction）放在 `data/raw/FIVES`，实际文件在 D 盘。代码只通过 `paths.raw_fives_dir()` 访问，不要写死 D 盘路径。

**措施**
1. 手动从 figshare（doi 10.6084/m9.figshare.19688169）下载，解压到 `data/raw/FIVES/`。
2. `src/fivestopo/data/metadata.py`：
   - 扫描 `train/` 和 `test/` 下的原图和标注文件夹。文件夹名可能是 `Ground truth` 或 `Ground Truth`，要兼容。
   - 从文件名 `n_X.png` 解析序号和疾病字母，生成 `image_id`（SPEC 3.2）。
   - 读 `Quality Assessment.xlsx` 的 `Train`、`Test` 两个 sheet（需要 `openpyxl`）。FIVES 原文说列依次是：疾病、序号、光照与色彩、模糊、低对比度。**先打印每个 sheet 的前 5 行，按实际表头映射列，不要猜。**
   - 用"集合 + 序号"把质量分合并到每张图；如果表里的疾病和文件名后缀不一致，报错并列出冲突项。
3. `scripts/a_prepare_data.py --step metadata` 调用它。

**验收**
- 共 800 行，训练 600、测试 200；`image_id` 无重复。
- 打印每个集合的"疾病 × q_sum"计数表，存到 `results/qc/metadata_counts.csv`（提交）。
- 测试集每类是不是 50 张，以实际为准写进 `results/qc/metadata_counts.csv`，不要假设。
- 所有原图都是 2048×2048；如有例外，列出来并在群里说明。

```text
给 AI 的提示：
你在 fives-topo 仓库工作。先读 AGENTS.md、docs/SPEC.md 第 3.1–3.3 节、docs/TASKS_A_data_eval.md 的 A1。
实现 src/fivestopo/data/metadata.py 和 scripts/a_prepare_data.py 的 --step metadata。
先写一段代码打印 Quality Assessment.xlsx 每个 sheet 的前 5 行和列名给我看，确认列含义后再写合并逻辑。
读写文件用 fivestopo.common.io 和 fivestopo.common.paths。完成后告诉我输出路径和计数表。
```

---

## A2 FOV 掩码

**目标**：每张图一个视野掩码，2048×2048，存 `data/processed/r2048/fov/<image_id>.png`。

**措施**（`src/fivestopo/data/fov.py`）
```python
def make_fov(rgb: np.ndarray, erode_px: int = 5) -> np.ndarray   # bool [H,W]
```
1. 红通道 > 5（FIVES 背景是纯黑，红通道 ≤ 4）。
2. 保留最大连通域（顺带去掉左上角烧录的汉字），填洞，用半径 `erode_px` 的圆盘腐蚀。
3. 面积比例不在 [0.6, 0.9] 时，在质检表的 `area_ok` 列标出。

**为什么不用 Otsu（2026-11-03 核实）**：最初按 Otsu 实现，结果 411 张进了问题清单。很多图中心亮、边缘暗，Otsu 把亮的中心和暗的边缘分开，FOV 只剩正常面积的一半左右，GT 血管最多 45% 落在 FOV 外。在全部 800 张图上比较了红通道 > 5 / > 10、RGB 最大值 > 10 / > 20，"红通道 > 5"最稳：FOV 面积都在 0.72–0.79 之间。

**图像边框上的 GT（2026-11-03 逐张核实，见 `results/qc/gt_border_check.csv`）**：有 120 张图的 GT 落在图像最外 3 行/列内，分两类：
- **标注瑕疵，27 张**：在纯黑背景上沿图像边缘画了直线（如 train_038–041_A 的顶边、test_068_D 的四周），共约 4.4 万像素。它们在 FOV 外，记在 `gt_border_artifact_px` 列；A4 存标注时与 FOV 求交去掉。
- **真血管，93 张**：眼底被图像边框截断，血管一直延伸到画面边缘（主要是训练集正常组 475–600 号，126 张里有 97 张贴边）。它们在 FOV 内，FOV 保留。

质检时这两类都不计入"GT 在 FOV 外的比例"；`gt_border_px` 列是两类之和。

**验收**
- 自动检查：每张图 GT 血管像素落在 FOV 外的比例 < 0.5%（不计图像边框上 3 像素内的标注瑕疵）；超出的、或面积比例异常的列入 `results/qc/fov_issues.csv`。全部图像的质检数据在 `results/qc/fov_stats.csv`。
- **实际结果**：800 张全部通过，问题清单为 0；外溢比例中位数 0.05%，最大 0.34%。
- 人工检查：随机 20 张 + 最暗的 20 张（按红通道均值），把 FOV 边界画在原图上，存到 `results/qc/fov/`（不提交图片，只在群里发几张）。
- 单元测试：合成一个 256×256 的亮圆盘 + 噪声，`make_fov` 的结果与圆盘的 IoU > 0.95。

```text
给 AI 的提示：
读 AGENTS.md、docs/SPEC.md 第 3.5 节、TASKS_A 的 A2。实现 src/fivestopo/data/fov.py 的 make_fov，
写 tests/test_data_fov.py（合成圆盘测试），并在 scripts/a_prepare_data.py 加 --step fov，
同时输出 results/qc/fov_issues.csv 和抽查叠加图。不要改 SPEC 规定的参数。
```

---

## A3 数据划分

**目标**：`data/processed/splits/{train,val,test}.csv`（SPEC 3.4）。

**措施**（`src/fivestopo/data/splits.py`）
1. `test` = 官方测试集全部 200 张。
2. 官方训练集 600 张按"疾病 × q_sum"分层，每层抽 10%（按最大余数法凑满 60 张），随机种子 2024 → `val`；其余 540 张 → `train`。实现时分两级：先按疾病分名额（各 15 张），再在每类疾病内按 q_sum 分配，保证每类疾病正好 15 张。
3. 不用 sklearn，用 numpy 的 `default_rng(2024)` 实现。输出按 image_id 排序，与 metadata 的行顺序无关。

**验收**
- 三个集合不重叠、合计 800。
- 输出各集合的"疾病 × q_sum"分布到 `results/qc/split_distribution.csv`（提交）。
- **三人各自运行后，三个 csv 的 md5 完全一致**（检查点 J1 的一部分）。

**实际结果（2026-11-03）**：train 540、val 60（每类疾病 15）、test 200，重跑结果逐字节相同。比对用 md5：

| 文件 | md5 |
|---|---|
| `metadata.csv` | `c272385c419d771d8346ea94a2bab3aa` |
| `splits/train.csv` | `e67c3a30170383337681c604c7f60af8` |
| `splits/val.csv` | `30177478798ad2dde44d4e4c034cc28a` |
| `splits/test.csv` | `3e3be3e46e991de781541cc3c2a27cfc` |

```text
给 AI 的提示：
读 SPEC 第 3.4 节和 TASKS_A 的 A3。实现 splits.py 和 a_prepare_data.py --step splits。
要求结果完全可复现：同样的 metadata.csv 必须得到同样的划分。写单元测试验证分层比例和不重叠。
```

---

## A4 预处理与多分辨率版本

**目标**：生成 `data/processed/{r2048,r1024,r512}/{images,labels,fov}/`（SPEC 3.5）。

**措施**（`src/fivestopo/data/preprocess.py`）
```python
def preprocess_image(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray       # uint8，绿通道 + CLAHE，FOV 外为 0
def resize_image(img: np.ndarray, size: int) -> np.ndarray                 # INTER_AREA
def resize_mask(mask: np.ndarray, size: int) -> np.ndarray                 # float + INTER_AREA + >=0.5
```
1. 严格按 SPEC 3.5 的步骤和参数，不得改动。
2. 脚本支持断点续跑：已存在的文件跳过，`--overwrite` 时重做；可选 `--workers` 多进程。
3. **额外产出（为分辨率论点服务）**：对每张图在三个分辨率下计算 GT 的连通域数和骨架端点数，存 `results/qc/downsample_topology.csv`：`image_id, res, b0, ep`。这能直接说明"缩小分辨率会把细血管打断"。

**验收**
- 三个分辨率各 800 × 3 个文件，尺寸正确。
- 单元测试：一条 2 像素宽的斜线，`resize_mask` 缩到一半后仍然连通。
- 在群里发 `downsample_topology.csv` 的汇总：三个分辨率下 GT 连通域数的中位数。

**实测更正（2026-11-03）**：原先以为"面积插值不会打断细血管、最近邻会"。实测：2 像素及以上的线两种方法缩小一半都保持连通；1 像素宽的斜线两种方法都会断（面积插值 12–36 段，最近邻 35–36 段）。面积插值的真正优点是结果不依赖像素位置（落在奇数行的 1 像素水平线，最近邻整条消失，面积插值保留），并且保留的血管宽度更真实。测试按实测结果编写。

**实际结果（2026-11-03）**：三个分辨率各 800 × 3 个文件。标注与 FOV 求交共去掉 209,880 像素：其中 43,919 是边框瑕疵，其余 165,961 是 FOV 向内腐蚀 5 像素后边缘带里的血管末端，占全部 GT 血管像素的 0.067%。

| 分辨率 | GT 连通域数（均值 / 中位数） | 骨架端点数中位数 |
|---|---|---|
| r2048 | 4.62 / 4 | 113 |
| r1024 | 4.14 / 3 | 74 |
| r512 | **9.45 / 7** | 70 |

- 缩到 512 后，633/800 张图的 GT 连通域变多，中位数多 2 个、90 分位多 11 个：**细血管在 512 下被打断**，直接支持分辨率对照实验的论点。
- 缩到 1024 只有 34 张变多，连通域反而略少（细小碎片在缩小时消失或并入），说明 1024 基本保住了 GT 的拓扑，是主实验分辨率的合理候选。
- 注意：2048 下 GT 骨架的端点数比 1024 多很多，主要来自粗血管骨架化时产生的短分叉（毛刺），而不是断点。A8 计算 `ep_diff` 时要考虑去毛刺，或改用其他断点指标。

```text
给 AI 的提示：
读 SPEC 第 3.5 节和 TASKS_A 的 A4。实现 preprocess.py 和 a_prepare_data.py --step preprocess。
参数必须与 SPEC 完全一致（CLAHE clip 2.0、8×8；缩放用 INTER_AREA；掩码先转 float 再阈值 0.5）。
另外生成 results/qc/downsample_topology.csv。写一个"细斜线缩放后仍连通"的单元测试。
```

---

## A5 统一读取接口

**目标**：实现 SPEC 3.6 的 `list_ids`、`load_sample`、`load_label_2048`、`normalize`。B 的训练和推理、C 的基线都依赖它。

**措施**（`src/fivestopo/data/sample.py`）
- 签名、返回值的键名、dtype 必须与 SPEC 3.6 一致。
- `normalize`：FOV 内 z-score，FOV 外为 0。
- 不在模块导入时读任何文件；读 metadata 时用 `functools.lru_cache`。

**验收**
- 单元测试：`normalize` 后 FOV 内均值约 0、标准差约 1，FOV 外全 0。
- 在 J1 时，B 用 `load_sample("train_001_A", "r1024")` 读出三个数组并画出来，确认无误。

**实际结果（2026-11-03）**：9 个单元测试通过。真实数据上 r2048 / r1024 / r512 单张读取约 0.09 / 0.03 / 0.01 秒，FOV 内均值 0、标准差 1。标注、FOV 与图像叠加检查对齐（含最暗的 train_416_G）。缓存以数据目录为键，切换 `FIVESTOPO_DATA` 后会自动读新目录；数据重新生成后调用 `sample.clear_cache()`。

**J1 组员自查（一条命令）**：按顺序运行 `--step metadata`、`fov`、`splits`、`preprocess`、`gt`（每次只能写一个 `--step`），再运行

```bash
python scripts/a_prepare_data.py --step check
```

它会核对 metadata 和三个划分文件的 md5 是否与孙炳杰的一致、三种分辨率的 7200 个文件是否齐全且尺寸正确，并用 `load_sample` 实际读取一次。最后显示"全部通过"即可。

```text
给 AI 的提示：
读 SPEC 第 3.6 节。严格按签名实现 src/fivestopo/data/sample.py，写 tests/test_data_sample.py
（用临时目录造 2 张假图，不依赖真实数据）。B 会直接调用这些函数，任何签名变化都必须先改 SPEC。
```

---

## A6 GT 拓扑分析与阈值文件

**目标**：`data/processed/thresholds.json`（SPEC 3.7）和 `results/metrics/gt_topology.csv`（SPEC 5.4）。

**措施**（`src/fivestopo/data/gt_analysis.py`，可调用你在 A8 写的拓扑函数）
1. 对每张 GT（r2048）：骨架、欧氏距离变换、骨架上的半径、连通域数、环数、端点数、面积 < 50 像素的碎片数。
2. **半径分位数只用官方训练集（600 张）**；测试集只做描述统计，不参与阈值计算。
3. 按 SPEC 3.7 计算 `thin_radius_px`、`radius_bins_px_r2048`、`skel_iter_k`。`radius_bins_px_r2048` 默认用 `[0, p10, p33, p50, p95, 1000]` 再取 0.5 的整数倍，保证每档样本量不太少。
4. 画半径直方图，按疾病分色，存 `results/figures/figS1_radius_hist.png`。
5. 把每张 GT 的骨架、半径图缓存到 `data/processed/gt_cache/<image_id>.npz`，评估时复用以提速。

**验收**
- `thresholds.json` 字段齐全；`gt_topology.csv` 800 行。
- 在群里报告：每类疾病 GT 的连通域数中位数、碎片数中位数。这是"GT 本身有断点"的直接证据。
- 把 `thin_radius_px` 和 `skel_iter_k` 的值通知 B 和 C，并由 C 写进预注册文档。

```text
给 AI 的提示：
读 SPEC 第 3.7、5.1、5.4 节和 TASKS_A 的 A6。实现 gt_analysis.py 和 a_prepare_data.py --step gt。
半径分位数只能用 official_split == "train" 的图像。拓扑函数从 src/fivestopo/eval/topology.py 导入（A8 实现）；
如果 A8 还没写，先在 topology.py 里实现 skeleton_radius、betti0、betti1、endpoints 四个函数和测试。
```

**实际结果（2026-11-03，`python scripts/a_prepare_data.py --step gt`，6 进程约 2 分钟）**

`thresholds.json`（md5 `5bf459d73c1a6de2ec103f5fa3da4367`，已加入 `--step check`）：

| 字段 | r2048 | r1024 | r512 |
|---|---|---|---|
| 半径分位数 | p10 2.83、p33 4.24、p50 5.83、p95 12.73、p99 16.49 | | |
| `thin_radius_px` | 4.24 | 2.12 | 1.06 |
| `skel_iter_k` | 13 | 7 | 4 |
| `radius_bins_px_r2048` | [0, 3, 4, 6, 12.5, 1000]，训练集骨架像素占比 14.9% / 13.7% / 24.3% / 41.4% / 5.7% | | |

- FIVES 的标注比 SPEC 里的示例数字粗很多：骨架半径中位数约 6 像素（血管宽约 11 像素）。`skel_iter_k` 需大于最粗血管的半径，所以比默认的 10 大。
- 半径分档约定为**左开右闭**（`bins[i] < r <= bins[i+1]`），与 `thin_sens` 的 `R <= thin_radius_px` 一致；A8 用 `gt_analysis.radius_bin_index` 计算 `rec_bin1…5`。
- 骨架缓存 `data/processed/gt_cache/` 共 800 个 npz，约 99 MB（键 `skel`、`radius`）。

`gt_topology.csv` 按疾病的中位数（800 张）：

| 疾病 | 连通域 b0 | 环 b1 | 端点 ep | 小碎片 | 血管像素 |
|---|---|---|---|---|---|
| AMD | 3 | 31 | 98.5 | 0 | 316 810 |
| DR | 4 | 32 | 106 | 0 | 304 410 |
| 青光眼 | 4 | 38 | 111 | 0 | 292 066 |
| 正常 | 5 | 36 | 130.5 | 0 | 373 567 |

- **GT 本身是断开的**：b0 中位数 4，只有 82 张是一整块；最多的 train_277_D 有 41 块。但小于 50 像素的碎片几乎没有（800 张里共 51 个，分布在 41 张图上），断开的多是较大的血管段，不是零星噪点。
- **两张图的 GT 完全为空**：`train_447_G`、`train_448_G`。原始标注文件就是全黑，原图极暗（质量三项都是 0），都在 train 划分里。训练时排除（见下）。
- **GT 中的"环"大多是标注里的小针孔**：抽查 40 张，37% 的环面积小于 5 像素，中位面积 494 像素。b1 会被这些针孔抬高；A8 计算 b1_err 时 GT 和预测用同一定义，影响相互抵消一部分，但写报告时要说明。

**决定（2026-11-03，三人同意）**：`train_447_G`、`train_448_G` 不参与训练。做法是 B 的训练数据集跳过血管像素为 0 的图（已写进 TASKS_B 的 B4），不改 splits，md5 不变。两张图都在 train 划分，不影响验证集和测试集的评估。

---

## A7 假预测生成（让 C 不用等训练）

**目标**：造出与真 run 格式完全一致的"假预测"，让评估、统计、血管参数流水线在训练结束前就能打通。

**措施**（`src/fivestopo/eval/fake_runs.py`，脚本 `scripts/a_make_fake_runs.py`）
1. 生成 12 个假 run，模仿主实验的 2×2×3：`fake_{unet|frunet}_{dice|dicecl}_s{1,2,3}`。
2. 每张 val、test 图：从 GT 出发，在骨架上随机取若干点，用半径 4 的圆盘擦掉造成断点，再高斯模糊（σ=1）作为概率图。断点数：unet+dice 80、unet+dicecl 50、frunet+dice 70、frunet+dicecl 45，每个种子随机波动 ±10。
3. 另加 `fake_perfect`（概率 = GT），用于检查指标是否满分。
4. `run_meta.json` 按 SPEC 4.3 填写，`kind="fake"`、`is_fake=true`；`threshold.json` 的阈值固定 0.5、`criterion="fixed"`。

**验收**
- 所有假 run 通过 `validate_run_dir`。
- `fake_perfect` 的 dice、cldice 都是 1，各类误差为 0。
- 有意设计的效果能被统计出来：dicecl 组的 `ep_diff` 明显小于 dice 组。

```text
给 AI 的提示：
读 SPEC 第 4.3 节和 TASKS_A 的 A7。实现 fake_runs.py 和 scripts/a_make_fake_runs.py，
输出目录格式必须与 SPEC 4.3 完全一致（概率图 2048×2048 uint8、run_meta.json、threshold.json）。
这些 run 只用于联调，is_fake 必须为 true。
```

**实际结果（2026-11-03，`python scripts/a_make_fake_runs.py --workers 6`，约 2 分钟）**
- 13 个假 run（12 个 + `fake_perfect`），每个含 val 60 张、test 200 张概率图，共 3380 张；全部通过 `validate_run_dir`。
- `run_meta.json`：`kind="fake"`、`is_fake=true`、`res="r1024"`、`mode="patch"`，dicecl 组 `alpha=0.5`、`k=7`（thresholds.json 的 r1024 值），dice 组 `alpha=0`、`k=0`；`threshold.json` 为 `{"threshold": 0.5, "selected_on": null, "criterion": "fixed", "grid": null}`。
- 与原计划的一处不同：断点**只取在骨架半径 ≤ 4 的位置**。A6 发现 FIVES 血管较粗（半径中位数约 6），半径 4 的圆盘落在粗血管上切不断；限制位置后每个断点都真正切断血管。
- 随机数由 `run_id` 和 `image_id` 决定（crc32），重跑结果完全相同。
- 抽查 40 张 test（临时脚本，A8 完成后用正式指标复核）：

| run | Dice | b0 误差 | 端点差 ep_diff |
|---|---|---|---|
| fake_perfect | 1.0000 | 0 | 0 |
| fake_unet_dice_s1 | 0.9925 | 58.0 | 101.7 |
| fake_unet_dicecl_s1 | 0.9952 | 35.3 | 46.3 |
| fake_frunet_dice_s1 | 0.9940 | 46.8 | 73.0 |
| fake_frunet_dicecl_s1 | 0.9953 | 34.7 | 47.8 |

  设计的效果能被测出来：dicecl 组的端点差约是 dice 组的一半，而 Dice 只差 0.003，恰好模拟了"Dice 看不出、拓扑指标看得出"的情形。
- 同时实现了 A9 的一部分：`fivestopo.eval.evaluate_run.validate_run_dir` 和 `scripts/a_check_run.py --run X` / `--all`，B、C 现在就可以用它自查 run 目录。

---

## A8 指标库

**目标**：实现 SPEC 5.1 的全部指标，作为全项目唯一的指标实现。

**措施**（`src/fivestopo/eval/metrics.py` 和 `topology.py`）
```python
# topology.py
def skeleton(mask: np.ndarray) -> np.ndarray                       # bool
def skeleton_radius(gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]  # (skel bool, radius float32；非骨架处为 0)
def betti0(mask: np.ndarray) -> int                                 # 8 邻域
def betti1(mask: np.ndarray) -> int                                 # 对 ~mask 的 4 邻域连通域数 - 1
def endpoints(skel: np.ndarray) -> int
def betti_matching_error(pred: np.ndarray, gt: np.ndarray) -> float # 失败时返回 nan 并记日志

# metrics.py
def binarize(prob: np.ndarray, threshold: float, fov: np.ndarray) -> np.ndarray
def dice(p, g) -> float;  sens(p, g) -> float;  spec(p, g, fov) -> float
def cldice(p, g) -> float                       # S(P) 为空时返回 0
def thin_sensitivity(p, skel_g, radius_g, thr) -> float
def recall_by_radius(p, skel_g, radius_g, bins) -> list[float]
def compute_all(prob, threshold, gt, fov, thresholds_cfg, gt_cache=None) -> dict
    # 键名与 SPEC 5.1 的列名完全一致
```
- 所有函数输入都先与 FOV 求交（`compute_all` 里统一做）。
- 分母为 0 时：dice、cldice 返回 0；sens、thin_sensitivity 返回 nan。
- Betti matching：用 GitHub 上的 nstucki/Betti-matching。先读它的 README 学会调用；先在一张 2048 图上计时，超过 30 秒就改为 4×4 分块计算后相加，并写进 `results/metrics/README.md`。Windows 装不上就只在 Linux 服务器上算。
- 速度目标：不含 Betti matching 时，单张图全部指标 < 10 秒（使用 `gt_cache`）。

**验收（tests/test_eval_metrics.py，用 64×64 合成图）**
- 一条完整的 5 像素粗横线：与自身比较 dice=cldice=1，所有误差为 0。
- 把它从中间切断：b0_pred=2、b0_gt=1、ep_diff=+2、cldice < 1。
- 一个空心圆环：betti1 = 1。
- 粗线（半径 4）加细线（半径 1）：thin_sensitivity 只对细线敏感。

```text
给 AI 的提示：
读 SPEC 第 5.1 节和 TASKS_A 的 A8。在 src/fivestopo/eval/topology.py 和 metrics.py 实现所列函数，
定义必须与 SPEC 5.1 逐字对应。先写 tests/test_eval_metrics.py 里列出的四个合成测试，再实现函数。
Betti matching 单独封装，装不上时返回 nan，不能让整个评估失败。
```

**实际结果（2026-11-03）**
- `metrics.py` 按 SPEC 5.1 实现全部 20 列（`METRIC_COLUMNS`），`compute_all` 新增可选参数 `with_bm=True`（不影响 SPEC 里的签名）。10 个合成测试通过，含任务书要求的四个。
- 速度：用 `gt_cache` 时，真实 2048 图单张全部指标约 **0.17 秒**（远低于 10 秒的目标）。
- Betti matching：已从源码编译安装（Windows + VS2022，安装步骤见 `results/metrics/README.md`）。按库的示例 notebook 核对了调用方式，并用合成图验证：与自身比较为 0、切断一处为 1、对角线算一个连通域（前景 8 邻域，与 b0 一致）。整张 2048 图约 3–5 秒，不需要分块。
- `rec_bin` 分档按左开右闭，与 `thin_sens` 的 `R <= thr` 一致（`gt_analysis.radius_bin_index`）。

**两个定义问题（在 20 张 test 图和假 run 上测量，需三人决定是否改 SPEC 5.1）**

| 问题 | 测量结果 | 建议 |
|---|---|---|
| 环数 b1 被 GT 里的小针孔抬高 | GT 环数中位数 35.5，填掉面积 < 10 像素的孔后为 21。假预测经过模糊，针孔被填平，于是 b1_err 中位数约 23，填孔后约 5。真模型同样不会画出这些针孔 | **改**：计算 b1 前，P 和 G 都填掉面积 < 10 像素的孔。否则 b1_err 主要反映标注针孔，而不是模型 |
| 端点数 ep 被骨架毛刺抬高 | GT 端点中位数 113.5，剪掉短于 10 像素的末端分支后 69.5（约 39% 是毛刺）。但剪枝也会剪掉断点留下的短残端：假 run 上 dice 与 dicecl 组的 ep_diff 差距从 111 对 52.5 缩小到 96 对 62 | **暂不改**：毛刺在 P 和 G 上都有，相减后大部分抵消。等 J3 第一个真 run 出来，再看真实预测的毛刺是否明显多于 GT |

**决定（2026-11-03，三人同意）**：b1 采纳填孔，已改 SPEC 5.1 和代码（`topology.fill_small_holes`，阈值 `HOLE_FILL_PX = 10`），bm_err 同样先填孔；`gt_topology.csv` 已重新生成（GT 环数中位数从 31–38 降到 14–23.5）。补充证据：185 张 GT 中 33% 的"环"只有 1 像素、47% 小于 5 像素，而 36% 大于 1000 像素，两者之间很少，10 像素落在空档里。ep 暂不改，等 J3。

---

## A9 评估、格式检查与汇总

**目标**：一条命令评估一个 run；一条命令汇总所有 run。

**措施**
1. `src/fivestopo/eval/evaluate_run.py`：
   - `validate_run_dir(run_id) -> list[str]`：检查 SPEC 4.3 的每一条（文件是否齐全、尺寸是否 2048、val 和 test 是否完整、run_meta 字段、status）。
   - `evaluate_run(run_id, split="test", workers=4) -> Path`：读 `threshold.json`，逐图 `compute_all`，写 `results/metrics/<run_id>.csv`（val 时写 `<run_id>__val.csv`）。
2. `src/fivestopo/eval/collect.py`：合并成 `results/all_metrics.csv`（SPEC 5.3），默认排除假 run，`--include-fake` 时包含。
3. 脚本：`scripts/a_check_run.py --run X`、`scripts/a_evaluate.py --run X [--split test] [--overwrite]`、`scripts/a_evaluate.py --all`（评估所有 status=done 且还没有指标的 run）、`scripts/a_collect.py`。

**验收**
- J2：在 12 个假 run 上全部跑通，`all_metrics.csv --include-fake` 列名与 SPEC 5.3 一致。
- J3：B 的第一个真 run 交过来后，**不改任何代码**就能评估。

```text
给 AI 的提示：
读 SPEC 第 4.3、5.2、5.3 节和 TASKS_A 的 A9。实现 evaluate_run.py、collect.py 和四个脚本。
validate_run_dir 要把每个问题写成一句中文说明，方便 B、C 自查。评估支持多进程和断点续跑。
```

**实际结果（2026-11-03，J2 的 A 部分完成）**
- `evaluate_run.py`：`validate_run_dir`（A7 时已完成）+ `evaluate_run`。先检查 run 目录，不合格就报出全部问题、不评估；每算完一张图追加到 `<输出>.partial.csv`，中断后重跑会从断点继续。
- `collect.py`：合并所有 status=done 的 run，列名与 SPEC 5.3 逐字一致（有单元测试核对）；默认排除假 run。
- 脚本：`a_evaluate.py --run X [--split val] [--overwrite] [--no-bm]`、`a_evaluate.py --all`、`a_collect.py [--include-fake]`。
- 速度：4 进程、含 Betti matching，一个 run 的 200 张测试图约 4.5 分钟。`--no-bm` 快得多。**内存**：本机 16 GB，4 进程正常；同时再跑别的重任务会报"页面文件太小"，评估时不要并行跑其他数据处理。
- 13 个假 run 全部评估完，指标 CSV 已提交（`results/metrics/fake_*.csv`），C 不用再花 1 小时重算。`fake_perfect` 所有指标满分、误差为 0。
- 设计的效果都能测出来（测试集 200 张的平均值）：

| 组 | Dice | clDice | b0_err | b1_err | bm_err | ep_diff | thin_sens |
|---|---|---|---|---|---|---|---|
| unet + dice（3 种子） | 0.993 | 0.983 | 55.4 | 5.4 | 62.1 | 99.5 | 0.881 |
| unet + dicecl | 0.996 | 0.989 | 32.3 | 4.3 | 37.8 | 45.4 | 0.920 |
| frunet + dice | 0.994 | 0.985 | 46.2 | 5.1 | 52.5 | 78.3 | 0.897 |
| frunet + dicecl | 0.995 | 0.988 | 34.3 | 4.4 | 39.9 | 49.7 | 0.917 |

**C 做 J2 的步骤**：`git pull` → `python scripts/a_make_fake_runs.py`（约 2 分钟，生成概率图和 run_meta；需要先跑完 `a_prepare_data.py` 的五步）→ `python scripts/a_collect.py --include-fake`，得到 2600 行的 `results/all_metrics.csv`。因为假预测完全由 run_id 和 image_id 决定，重新生成的概率图与评估时一致。

---

## A10 外部验证与人类上限（★ 深入，工作量小）

**措施**
1. 下载 DRIVE（测试集含第二位标注者）和 CHASE_DB1，按 A2、A4 的方法生成 FOV 和预处理图。
2. 尺度对齐：测出 FIVES 在主实验分辨率下的 FOV 直径，把外部图像缩放到相同直径后推理（调用 B 的 `build_model`、`predict_image`），再把预测缩回原尺寸评估。
3. 指标写 `results/metrics/<run_id>__drive.csv`、`__chase.csv`。
4. **人类上限**：DRIVE 测试集上用第二位标注者对第一位计算全部指标，写 `results/metrics/human_drive.csv`。

```text
给 AI 的提示：
读 TASKS_A 的 A10。外部数据只做测试、不训练。复用 A2/A4 的函数和 A8 的 compute_all，
推理调用 fivestopo.models.build_model 和 fivestopo.infer.predict_image。
```

---

## A11 失败分析第二评分员
C 会生成失败案例截图和 `cases.csv`。你独立给每个案例分类，填 `results/failure/labels_A.csv`，**不要看 C 的分类**。之后两人讨论分歧。

---

## A12 分辨率对照实验（★ 深入，2026-11-02 由 B 转来）

**目标**：检验"前人把图缩到 512 训练，掩盖了拓扑损失的作用"这一推断。这是全课题最有说服力的一张图（C9 的 `fig2_resolution.png`）。

**前提**：B 的训练脚本（B5）、推理（B6）已完成，`WholeImageDataset` 和 `mode: whole` 可用；B7 已定下主实验分辨率 `RES_MAIN`；你能使用训练用的 4090。

**措施**
1. 你**不改 B 的代码**，只在 `configs/runs/` 下新增 6 个实验配置：unet × {dice, dice_cldice} × 种子 {1, 2, 3}，`res: r512`、`mode: whole`。α 和 k 用 B8 选定的值，k 取 `thresholds.json` 中 `skel_iter_k.r512`。
2. 用 B 的 `scripts/b_run_all.py --list configs/runs/resolution.txt` 依次训练。预测会自动上采样到 2048。
3. 用你的 `a_evaluate.py` 评估，和主实验中 unet 的 6 个 run 放在一起比较。
4. 结合 A4 产出的 `results/qc/downsample_topology.csv`：GT 本身在 512 下断了多少，模型在 512 下又断了多少，两者对照着解释。
5. 先自己出一张对比表发群里，正式统计（`res × loss` 交互项）和成图由 C 完成。

**验收**
- 6 个 run 全部 status=done，通过 `a_check_run.py`，指标已进 `all_metrics.csv`。
- 群里发出对比表：两种分辨率 × 两种损失下的 cldice、ep_diff、thin_sens 均值 ± 种子间标准差。

```text
给 AI 的提示：
读 AGENTS.md、SPEC 第 0.3、4.2 节和 TASKS_A 的 A12。在 configs/runs/ 下按 SPEC 4.2 的命名生成 6 个 r512 整图模式的配置
（只写与 base.yaml 不同的字段），并生成清单 configs/runs/resolution.txt。不要修改 src/fivestopo/ 下 B 的任何代码。
再写 scripts/a_resolution_table.py，从 all_metrics.csv 生成分辨率 × 损失的对比表。
```
