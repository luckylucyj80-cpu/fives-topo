# SPEC — 总体设计与接口契约

> 本文件是三人和各自 AI 的"共同语言"。文件路径、格式、列名、函数签名以本文件为准。
> 修改本文件需要三人同意，并在文末"变更记录"里登记。

---

## 0. 一页概览

### 0.1 研究问题
在 FIVES 上，以高分辨率训练时：
- **Q1** 拓扑损失（Dice+clDice）相比 Dice，能否减少细血管断裂？结构（U-Net vs FR-UNet）的作用有多大？
- **Q2** 控制图像质量后，Q1 的效果在正常 / DR / 青光眼 / AMD 之间是否一致？
- **Q3** 拓扑改善能否让分形维数、血管密度、分支点数更接近 GT？
- **附** 把训练分辨率降到 512（前人设定）后，上述差异是否被掩盖？

### 0.2 整体流水线

```mermaid
flowchart LR
  subgraph A[成员 A · 数据与评估]
    A1[原始 FIVES] --> A2[元数据 + 划分]
    A2 --> A3[FOV 掩码 + 预处理<br/>r2048 / r1024 / r512]
    A3 --> A4[GT 拓扑分析<br/>thresholds.json]
    E1[评估脚本] --> E2[results/metrics/*.csv]
    E2 --> E3[汇总 all_metrics.csv]
  end
  subgraph B[成员 B · 模型与训练]
    B1[训练框架] --> B2[训练 run]
    B2 --> B3[滑窗推理<br/>pred_val / pred_test]
  end
  subgraph C[成员 C · 分析与临床]
    C0[Frangi / 后处理基线] --> B3
    C1[统计分析] --> C3[图表 + 报告]
    C2[血管参数一致性] --> C3
    C4[失败样本分析] --> C3
  end
  A3 --> B1
  A4 --> B1
  B3 --> E1
  A4 --> E1
  E3 --> C1
  B3 --> C2
  B3 --> C4
```

**三个关键接缝**（最容易出问题的地方，必须严格按契约）：
1. A → B：处理后的数据目录和 `load_sample()`（第 3 节）
2. B → A、C：每个 run 的预测目录格式（第 4 节）
3. A → C：`all_metrics.csv` 的列（第 5 节）

### 0.3 实验矩阵

| 组别 | 模型 | 损失 | 分辨率 | 种子 | 次数 | 负责 |
|---|---|---|---|---|---|---|
| 主实验 | unet、frunet | dice、dice_cldice | `RES_MAIN`（r1024 或 r2048，由 B 试跑后三人决定） | 1、2、3 | 12 | B |
| α 扫描 | unet、frunet | dice_cldice，α ∈ {0.3, 0.5, 0.7} | RES_MAIN | 1 | 6 | B |
| k 扫描 | unet | dice_cldice，k 取 3 档 | RES_MAIN | 1 | 3 | B |
| 分辨率对照 | unet | dice、dice_cldice | r512 整图输入 | 1、2、3 | 6 | A（用 B 的训练脚本） |
| 传统方法 | frangi | — | r2048 | — | 1 | C |
| 后处理对照 | 主实验 unet+dice 的输出做闭运算 | — | — | 1、2、3 | 3 | C |
| 可选 | unet | skelrecall 或 cbdice | RES_MAIN | 1、2、3 | 3 | B |

扫描只看验证集。扫描得到的 α、k 用于主实验；如果扫描结果和默认值不同，主实验用扫描值。

---

## 1. 目录结构

```
fives-topo/
├── AGENTS.md / CLAUDE.md / README.md
├── requirements.txt
├── configs/
│   ├── base.yaml                  # 所有训练的默认值（B 维护）
│   └── runs/                      # 每个实验一个 yaml，只写与 base 不同的字段
├── docs/                          # 规范文档
├── src/fivestopo/
│   ├── common/   (B)  io.py  paths.py  seed.py
│   ├── data/     (A)  metadata.py  fov.py  preprocess.py  splits.py  gt_analysis.py  sample.py
│   ├── eval/     (A)  metrics.py  topology.py  evaluate_run.py  collect.py  fake_runs.py
│   ├── models/   (B)  __init__.py(build_model)  unet.py  frunet.py  wnet.py
│   ├── losses/   (B)  __init__.py(build_loss)  dice.py  cldice.py  soft_skeleton.py
│   ├── train/    (B)  dataset.py  trainer.py
│   ├── infer.py  (B)
│   ├── baselines/(C)  frangi.py  postproc.py
│   ├── clinical/ (C)  vascular.py
│   ├── stats/    (C)  models.py  bootstrap.py
│   └── viz/      (C)  figures.py  overlays.py
├── scripts/      a_*.py (A)   b_*.py (B)   c_*.py (C)
├── tests/
├── data/                          # 不提交
│   ├── raw/FIVES/                 # 原始下载解压后放这里
│   └── processed/                 # 由 A 的脚本生成
└── results/
    ├── runs/<run_id>/             # 不提交（预测图、权重）
    ├── metrics/<run_id>.csv       # 提交
    ├── all_metrics.csv            # 提交
    ├── vascular/<run_id>.csv      # 提交
    ├── stats/                     # 提交
    ├── figures/                   # 提交
    ├── qc/                        # 质检输出：CSV 提交，图片不提交
    └── failure/                   # 失败样本分析：cases.csv 和标注表提交，截图不提交
```

数据和结果根目录默认在仓库内，可用环境变量覆盖：`FIVESTOPO_DATA`（替代 `data/`）、`FIVESTOPO_RESULTS`（替代 `results/`）。在训练服务器上通常要设这两个变量。

---

## 2. 通用约定

| 项 | 约定 |
|---|---|
| Python | 3.10；PyTorch 2.x（按机器的 CUDA 版本安装） |
| 图像数组 | numpy `[H, W]`；灰度 `uint8`；掩码 `bool`；概率 `float32 ∈ [0,1]` |
| 张量 | `[N, C, H, W]`，`float32`；模型输出为 logits |
| PNG | 一律 8 位单通道；掩码存 0/255；概率存 `round(p*255)` |
| 坐标 | 行 `y`、列 `x`；`[y, x]` 索引 |
| 连通性 | 前景（血管）用 8 邻域；背景用 4 邻域 |
| 随机种子 | `set_seed(seed)` 同时设 python、numpy、torch、cuda |
| 评估分辨率 | **所有指标都在 2048×2048、FOV 内计算**，不论训练分辨率 |

### 2.1 `common/` 公共模块（B 在第一次提交中完成，其他人直接用）

```python
# src/fivestopo/common/paths.py
PROJECT_ROOT: Path
def data_root() -> Path            # 环境变量 FIVESTOPO_DATA，否则 PROJECT_ROOT/"data"
def results_root() -> Path         # 环境变量 FIVESTOPO_RESULTS，否则 PROJECT_ROOT/"results"
def raw_fives_dir() -> Path        # data_root()/"raw"/"FIVES"
def processed_dir(res: str | None = None) -> Path
    # res=None → data_root()/"processed"；res="r1024" → data_root()/"processed"/"r1024"
def run_dir(run_id: str) -> Path   # results_root()/"runs"/run_id

# src/fivestopo/common/io.py
def read_gray(path) -> np.ndarray          # uint8 [H,W]；彩色图自动取灰度
def read_rgb(path) -> np.ndarray           # uint8 [H,W,3]，RGB 顺序
def read_mask(path) -> np.ndarray          # bool [H,W]；像素 > 127 为 True
def read_prob(path) -> np.ndarray          # float32 [H,W] = uint8 / 255
def write_gray(path, arr: np.ndarray)      # 自动建目录
def write_mask(path, mask: np.ndarray)     # True→255, False→0
def write_prob(path, prob: np.ndarray)     # clip 到 [0,1] 后 round(p*255)
def read_json(path) -> dict / write_json(path, obj)
def read_yaml(path) -> dict

# src/fivestopo/common/seed.py
def set_seed(seed: int) -> None
```

---

## 3. 数据契约（A 生成，B、C 使用）

### 3.1 原始数据
从 figshare 下载 FIVES（doi: 10.6084/m9.figshare.19688169），解压到 `data/raw/FIVES/`，预期结构：

```
data/raw/FIVES/
├── train/Original/*.png        # 600 张
├── train/Ground truth/*.png    # 600 张（文件夹名以实际为准，代码里要兼容大小写）
├── test/Original/*.png         # 200 张
├── test/Ground truth/*.png
└── Quality Assessment.xlsx     # 两个 sheet：Train、Test
```

文件名形如 `12_D.png`：`n` 是该集合内的序号，后缀 A=AMD、D=DR、G=青光眼、N=正常。**训练集和测试集的序号会重复**，所以必须用下面的 `image_id`。

### 3.2 `image_id`
`{split}_{n:03d}_{cls}`，例如 `train_012_D`、`test_007_N`。所有文件、CSV、字典的键都用它。

### 3.3 `data/processed/metadata.csv`

| 列 | 类型 | 说明 |
|---|---|---|
| image_id | str | 见 3.2 |
| official_split | str | `train` / `test` |
| n | int | 原文件名里的序号 |
| disease | str | `A` / `D` / `G` / `N` |
| disease_name | str | `AMD` / `DR` / `Glaucoma` / `Normal` |
| q_illum | int | 光照与色彩，1=合格，0=不合格 |
| q_blur | int | 模糊，1=合格 |
| q_contrast | int | 对比度，1=合格 |
| q_sum | int | 三项之和，0–3 |
| raw_image | str | 原图相对 `data_root()` 的路径 |
| raw_label | str | 标注相对 `data_root()` 的路径 |

### 3.4 `data/processed/splits/{train,val,test}.csv`
只有一列 `image_id`。`test` = 官方测试集 200 张；`val` = 从官方训练集按"疾病 × q_sum"分层抽取的 60 张（种子 2024）；`train` = 其余 540 张。

### 3.5 处理后的图像

```
data/processed/r2048/images/<image_id>.png   # uint8，预处理后的单通道图
data/processed/r2048/labels/<image_id>.png   # 0/255
data/processed/r2048/fov/<image_id>.png      # 0/255
data/processed/r1024/...  （同上，1024×1024）
data/processed/r512/...   （同上，512×512）
```

**预处理步骤（固定，不许改参数）**
1. 读 RGB 原图，取**绿通道**。
2. CLAHE：`clipLimit=2.0`，`tileGridSize=(8, 8)`。
3. FOV 外像素置 0。
4. 存为 `r2048/images`。
5. 缩放到 1024、512：图像用 `cv2.INTER_AREA`；标注和 FOV 先转 float 用 `INTER_AREA` 缩放，再以 `>= 0.5` 二值化。**不要用最近邻**：它的结果取决于像素恰好落在哪一行/列，例如位于奇数行的 1 像素细线缩小一半后会整条消失。但要知道，任何插值方法缩小后，1 像素宽的斜向血管都会断成多段（实测：GT 缩到 512 后连通域数均值从 4.6 升到 9.5），这正是分辨率对照实验要说明的问题。

**FOV 掩码**：红通道 > 5 → 保留最大连通域 → 填洞 → 用半径 5 的圆盘向内腐蚀。（不用 Otsu：在中心亮、边缘暗的图上它会把 FOV 切掉近一半，见 TASKS_A 的 A2。）

**标注一律与 FOV 求交后存盘**：`r2048/labels` = GT ∧ FOV。FIVES 有 27 张标注在纯黑背景上沿图像边缘画了线（标注瑕疵，约 4.4 万像素），这一步会把它们去掉。另有 93 张眼底贴到图像边缘（主要是训练集正常组 475–600 号），边框处的 GT 是真血管，FOV 会保留。

**归一化**（在读取时做，不存盘）：FOV 内做 z-score，`x = (img - mean_fov) / (std_fov + 1e-6)`，FOV 外置 0。

### 3.6 统一读取接口（A 提供，B 训练和推理都用它）

```python
# src/fivestopo/data/sample.py
RESOLUTIONS = ("r2048", "r1024", "r512")

def list_ids(split: str) -> list[str]
    # split ∈ {"train","val","test"}；读 splits/<split>.csv

def load_sample(image_id: str, res: str) -> dict
    # 返回 {"image": float32 [H,W] 已归一化,
    #       "label": bool [H,W],
    #       "fov":   bool [H,W],
    #       "meta":  dict（metadata.csv 中该行）}

def load_raw(image_id: str, res: str) -> dict
    # 与 load_sample 相同，但 "image" 是未归一化的 uint8 [H,W]；
    # 训练时先在 uint8 上做亮度、对比度、gamma 增广，再调用 normalize

def load_label_2048(image_id: str) -> tuple[np.ndarray, np.ndarray]
    # 返回 (label bool, fov bool)，2048×2048；评估专用

def normalize(img_uint8: np.ndarray, fov: np.ndarray) -> np.ndarray
    # 3.5 节的 z-score
```

### 3.7 `data/processed/thresholds.json`（A 由训练集 GT 计算，B、A 使用）

```json
{
  "computed_on": "train",
  "radius_percentiles_r2048": {"p10": 1.0, "p33": 2.0, "p50": 2.8, "p95": 7.5, "p99": 9.0},
  "thin_radius_px": {"r2048": 2.0, "r1024": 1.0, "r512": 0.5},
  "radius_bins_px_r2048": [0, 1.5, 2.5, 3.5, 5.0, 1000],
  "skel_iter_k": {"r2048": 10, "r1024": 5, "r512": 3}
}
```
（数字只是示例格式，真实值由 A 的 A6 任务算出。）

- 半径 = GT 的欧氏距离变换在 GT 骨架像素上的取值，**只用训练集**。
- `thin_radius_px.r2048` = 33 分位数；其他分辨率按比例缩小。
- `skel_iter_k.r2048` = 95 分位数向上取整；其他分辨率按比例缩小后向上取整，最少为 3。
- 这个文件出来前，B 用 `configs/base.yaml` 里的默认 k=10 先跑通。

---

## 4. 训练与预测契约（B 生成，A、C 使用）

### 4.1 配置文件
`configs/base.yaml` 给出默认值（见仓库文件）。`configs/runs/<run_id>.yaml` 只写不同的字段。训练脚本把两者合并后，存一份完整配置到 run 目录。

### 4.2 `run_id` 命名
`{model}_{loss}_a{alpha}_k{k}_{res}_{mode}_s{seed}`

例：`unet_dicecl_a0.5_k5_r1024_patch_s1`、`unet_dice_a0_k0_r512_whole_s2`

- `model` ∈ `unet` / `frunet` / `wnet`
- `loss` 缩写：`dice`、`dicecl`、`skelrec`、`cbdice`
- `alpha`：Dice 损失写 `a0`；`k`：不用骨架的损失写 `k0`
- `mode` ∈ `patch` / `whole`

基线和假数据的 run_id：`frangi_r2048`、`close_r{radius}_from_<源run_id>`、`fake_<描述>`。

### 4.3 run 目录（**最重要的接缝**）

```
results/runs/<run_id>/
├── run_meta.json        # 必须有，见下
├── config.yaml          # 合并后的完整配置（基线可省略）
├── train_log.csv        # epoch, train_loss, val_dice, val_cldice, lr, seconds（基线可省略）
├── best.pt              # 最佳权重（基线没有）
├── threshold.json       # {"threshold": 0.45, "selected_on": "val", "criterion": "dice", "grid": [0.05, ..., 0.95]}
├── pred_val/<image_id>.png    # 概率图，2048×2048，uint8
└── pred_test/<image_id>.png   # 概率图，2048×2048，uint8
```

`run_meta.json`：
```json
{
  "run_id": "unet_dicecl_a0.5_k5_r1024_patch_s1",
  "kind": "model",
  "model": "unet", "loss": "dice_cldice", "alpha": 0.5, "k": 5,
  "res": "r1024", "mode": "patch", "seed": 1,
  "is_fake": false,
  "git_commit": "abc1234",
  "created_at": "2026-11-20T15:30:00",
  "status": "done",
  "n_params": 7760000,
  "infer_sec_per_image": 1.8,
  "notes": ""
}
```
`kind` ∈ `model` / `frangi` / `postproc` / `fake`。不适用的字段填 `null`。`status` ∈ `running` / `done` / `failed`，只有 `done` 的 run 会被评估和汇总。`n_params` 是模型参数量，`infer_sec_per_image` 是测试集上单张图推理（含滑窗和上采样）的平均秒数，用于结果表。

A 提供格式检查函数 `fivestopo.eval.evaluate_run.validate_run_dir(run_id) -> list[str]`（返回问题列表，空列表表示合格）。B 和 C 交付任何 run 之前都要先跑一遍 `python scripts/a_check_run.py --run <run_id>`。

**硬性要求**
- 预测图**一律是 2048×2048 的概率图**。低分辨率训练的模型，推理后用双线性插值上采样到 2048 再存。
- 二值化阈值**只在验证集上选**：网格 0.05–0.95、步长 0.05，取验证集平均 Dice 最高的值，写入 `threshold.json`。评估时用这个阈值。
- FOV 外的概率置 0。
- 必须包含 val 和 test 两个集合的全部图像。

### 4.4 公开接口（B 提供）

```python
# src/fivestopo/models/__init__.py
def build_model(name: str, in_ch: int = 1, out_ch: int = 1) -> torch.nn.Module
    # 训练模式下 forward 可返回 Tensor 或 list[Tensor]（深监督 / W-Net 辅助输出，最后一个是主输出）
    # eval 模式下 forward 只返回主输出 Tensor [N,1,H,W] logits

# src/fivestopo/losses/__init__.py
def build_loss(name: str, alpha: float = 0.5, k: int = 10) -> Callable
    # 返回 loss_fn(logits [N,1,H,W], target [N,1,H,W] 0/1, fov [N,1,H,W] 0/1) -> 标量 Tensor
    # name ∈ {"dice", "dice_cldice", "skelrecall", "cbdice"}

# src/fivestopo/infer.py
def predict_image(model, image: np.ndarray, fov: np.ndarray,
                  patch: int = 512, overlap: float = 0.5,
                  out_size: int = 2048, device: str = "cuda") -> np.ndarray
    # image: float32 [H,W] 已归一化（训练分辨率）；返回 float32 [2048,2048] 概率，FOV 外为 0

def write_predictions(run_id: str, model, res: str, splits=("val", "test")) -> None
    # 对 val、test 全部图像推理，按 4.3 写入 pred_val/、pred_test/，然后选阈值写 threshold.json
```

---

## 5. 评估契约（A 生成，C 使用）

### 5.1 指标定义（在 2048×2048、FOV 内计算）
记 `F` = FOV，`G` = GT ∧ F，`P` = (prob ≥ threshold) ∧ F，`S(·)` = `skimage.morphology.skeletonize`。

| 列名 | 定义 |
|---|---|
| dice | 2·\|P∩G\| / (\|P\|+\|G\|) |
| sens | \|P∩G\| / \|G\| |
| spec | \|¬P∩¬G∩F\| / \|¬G∩F\| |
| cldice | Tprec = \|S(P)∩G\|/\|S(P)\|，Tsens = \|S(G)∩P\|/\|S(G)\|，cldice = 2·Tprec·Tsens/(Tprec+Tsens) |
| b0_pred, b0_gt | P、G 的 8 邻域连通域个数 |
| b0_err | \|b0_pred − b0_gt\| |
| b1_pred, b1_gt | 环的个数：先把 P（或 G）中面积 < 10 像素的孔填上（孔 = 不与图像外部背景相连的 4 邻域背景连通域），再对整张图的 ¬P（FOV 外算背景）求 4 邻域连通域个数再减 1。填孔是因为 GT 里约一半的"环"是 1–5 像素的标注针孔（见 TASKS_A 的 A8） |
| b1_err | \|b1_pred − b1_gt\| |
| bm_err | Betti matching 误差（0 维 + 1 维）：P、G 两张图中没有空间对应特征的连通域和环的总数。用 nstucki/Betti-Matching-3D 计算，输入与 b1 相同的填孔后的 P、G，前景 8 邻域、背景 4 邻域（与 b0、b1 一致）。整张 2048 图约 3–5 秒，不分块。安装和调用方式见 `results/metrics/README.md` |
| ep_pred, ep_gt | 骨架端点数（骨架像素中 8 邻域恰有 1 个邻居的点） |
| ep_diff | ep_pred − ep_gt（带符号；越大说明断点越多） |
| thin_sens | 设 R = G 的欧氏距离变换，T = S(G) 中 R ≤ thin_radius_px.r2048 的像素；thin_sens = \|T∩P\| / \|T\| |
| rec_bin1 … rec_bin5 | 按 `radius_bins_px_r2048` 把 S(G) 分 5 档，每档被 P 覆盖的比例 |

### 5.2 `results/metrics/<run_id>.csv`
每张图一行，列：`image_id, split, threshold,` 加上 5.1 的全部列。`split` 只能是 `test`（最终评估）或 `val`（调参用，文件名改为 `<run_id>__val.csv`）。

### 5.3 `results/all_metrics.csv`（A 的 `collect.py` 生成，C 的输入）
把所有非假数据 run 的 `results/metrics/<run_id>.csv`（test）合并，再拼上 `run_meta.json` 和 `metadata.csv` 的字段：

```
run_id, kind, model, loss, alpha, k, res, mode, seed,
image_id, disease, q_illum, q_blur, q_contrast, q_sum,
dice, sens, spec, cldice, b0_pred, b0_gt, b0_err, b1_pred, b1_gt, b1_err, bm_err,
ep_pred, ep_gt, ep_diff, thin_sens, rec_bin1, rec_bin2, rec_bin3, rec_bin4, rec_bin5
```
`is_fake=true` 的 run 默认排除；`--include-fake` 时包含，用于联调。

### 5.4 GT 自身拓扑：`results/metrics/gt_topology.csv`（A 生成）
每张图一行：`image_id, split, disease, q_sum, b0_gt, b1_gt, ep_gt, n_small_frag, vessel_px, fov_px, r_p50, r_p95`。`n_small_frag` = 面积 < 50 像素的连通域个数。`b1_gt` 与 5.1 相同，先填掉面积 < 10 像素的孔。

---

## 6. 分析与临床契约（C 生成）

### 6.1 `results/vascular/<run_id>.csv` 和 `results/vascular/gt.csv`
每张测试图一行：`image_id, fd, density, n_branch, n_end, tortuosity`

| 列 | 定义 |
|---|---|
| fd | 盒计数分形维数：对 P（FOV 内）用边长 2, 4, …, 256 的方格计数非空方格数 N(s)，对 log N 与 log(1/s) 线性拟合的斜率 |
| density | \|P\| / \|F\| |
| n_branch | S(P) 中 8 邻域邻居 ≥ 3 的像素，按 8 邻域合并成团后的团数 |
| n_end | S(P) 的端点数 |
| tortuosity | 可选：用 skan 拆分骨架，长度 > 20 像素的分支取"路径长度/端点直线距离"的平均；不做时填空 |

### 6.2 统计输出 `results/stats/`

| 文件 | 内容 |
|---|---|
| `mixed_<metric>.csv` | 混合效应模型系数：`term, coef, ci_low, ci_high, p` |
| `contrast_main.csv` | 每个模型、每个指标的主对比（dice_cldice − dice）：`model, metric, mean_diff, ci_low, ci_high, wilcoxon_p, holm_p` |
| `disease_quality.csv` | 加入 / 不加质量项时的疾病系数对比 |
| `vascular_icc.csv` | `run_group, param, icc, ci_low, ci_high` |
| `success_check.md` | 对照预注册成功标准的逐条判断 |

### 6.3 图 `results/figures/`
`fig2_resolution.png`、`fig3_radius_recall.png`、`fig4_disease_quality.png`、`fig5_vascular_agreement.png`、`fig6_failure_cases.png`、`table1_main.csv`。图 1（流程图）手工画。

---

## 7. 跨成员调用一览

| 调用方 | 被调用 | 接口 |
|---|---|---|
| B 训练 / 推理 | A | `list_ids`、`load_sample`、`load_raw`、`normalize`、`thresholds.json` |
| A 评估 | B | run 目录格式（4.3），不直接调用 B 的代码 |
| A 外部验证 | B | `build_model`、`predict_image` |
| C 基线 | A | `list_ids`、`load_sample`、`load_label_2048`；输出按 4.3 写 run 目录 |
| C 统计 | A | `all_metrics.csv`、`gt_topology.csv` |
| C 血管参数 | A、B | `load_label_2048`、run 目录的 `pred_test/` 和 `threshold.json` |
| 所有人 | B | `common/` 的 `paths`、`io`、`seed` |

---

## 8. 联调检查点

每个检查点通过后再进入下一阶段。检查点由负责人在群里发"已通过 + 截图或输出"。

| 检查点 | 内容 | 通过标准 | 负责 |
|---|---|---|---|
| **J0** 仓库就绪 | 目录、`common/`、`requirements.txt`、`pytest` 能跑 | 三人都能 clone、装环境、`pytest -q` 通过 | B |
| **J1** 数据就绪 | `metadata.csv`、splits、r2048/r1024/r512、`thresholds.json`、`load_sample` | B 能用 `load_sample` 读出任意一张图；三人本地生成的 metadata 和 splits 完全一致（`python scripts/a_prepare_data.py --step check` 显示"全部通过"） | A |
| **J2** 假预测打通 | A 用 `fake_runs.py` 生成 2–3 个假 run；A 的评估和汇总在假 run 上跑通；C 的统计和血管参数脚本在假 run 上跑通 | `all_metrics.csv --include-fake` 生成；C 产出一份假数据统计表 | A、C |
| **J3** 第一个真 run | B 的 U-Net + Dice 试跑完成，按 4.3 写出预测 | A 的评估脚本对它直接跑通，不改任何代码 | B、A |
| **J4** 主实验完成 | 12 个主 run + 扫描 + 分辨率对照 + 基线 | `all_metrics.csv` 包含全部 run；C 的统计全部重跑 | 全员 |
| **J5** 交付 | 图表、报告、答辩 | 报告里每个数字都能由脚本复现 | 全员 |

**为什么要有 J2**：B 训练需要时间，A 和 C 不能干等。A 先用 GT 加扰动造出"假预测"，格式和真预测完全一样，A 和 C 用它把自己的流水线写完。真预测出来后只需重跑。

---

## 9. 不要做的事
- 不在测试集上选阈值、α、k、epoch、后处理半径。
- 不用最近邻插值缩放标注。
- 不做弹性形变增广（会人为制造血管断裂）。
- 不改变 2048 评估分辨率。
- 不把假 run 的结果写进报告。
- 不在 SPEC 之外自创文件格式。

---

## 变更记录
| 日期 | 改了什么 | 谁提议 | 三人同意 |
|---|---|---|---|
| 2026-11-02 | 初版 | — | — |
| 2026-11-02 | 分辨率对照改由 A 负责；A 可在 `configs/runs/` 新增自己负责的实验配置 | 孙炳杰 | 是 |
| 2026-11-03 | 3.5 节 FOV 改用"红通道 > 5"代替 Otsu；标注存盘前与 FOV 求交。接口和文件格式不变，只影响 A 生成的数据 | 孙炳杰 | 是 |
| 2026-11-03 | 5.1 节 b1 计算前填掉面积 < 10 像素的孔；bm_err 写明实现方式（与 b0、b1 同样的邻域约定和填孔），不再分块 | 孙炳杰 | 是 |
| 2026-11-03 | 3.6 节新增 `load_raw`（返回未归一化的 uint8 图像），解决 B4"只用 load_sample"与"在 uint8 上增广"的冲突；现有接口不变 | 沈煜楠 | 是 |
| 2026-11-06 | 定 RES_MAIN = r2048，skel_iter_k = 13（取自 A 的 thresholds.json）。依据 results/qc/compute_budget.csv：B8 加 B9 合计约 104 h，r1024 约 93 h。训练按 512 patch、每 epoch 2000 个样本，每轮耗时与分辨率基本无关，差别只来自验证。实验用 GPU 2（GPU 4 被其他任务占用）。| 2026-11-27 | B8 定 α 与 k：unet α=0.3、k=11，frunet α=0.3、k=13（frunet 沿用 k0=13）。依据 val 60 张的配对比较：unet α=0.3 相对 α=0 的 ΔDice −0.21pp / ΔclDice +0.08pp，unet k=11 相对 k0=13 的 ΔDice −0.23pp / ΔclDice +0.40pp，frunet α=0.3 的 ΔDice −0.28pp / ΔclDice +0.76pp；选取规则为 val clDice 最大且 val Dice 不低于参照臂 0.5pp（α 参照 α=0 臂，k 参照 k0 臂）。两个 run 的最优阈值落在网格边界（0.05/0.95），网格外核查 Dice 曲线已平（≤0.06pp），阈值网格不变。B9 的 dice_cldice 臂使用上述 α/k | 沈煜楠 | 同意 |
| 2026-12-01 | 6.2 节 α、k 的筛选口径：B8 选定值按模型不同（unet α=0.3/k=11、frunet α=0.3/k=13），`StatsConfig.alpha` / `.k` 由「标量」扩展为支持标量 / 集合 / {模型: 值} 三种写法；并明确 **α、k 只作用于 clDice 臂，Dice 基线臂（α=0、k=0）始终保留**，否则配对对比缺少参照臂。表结构与列名不变 | 陈俊涛 | 待确认 |
| 2026-12-01 | 4.2 节补充后处理基线的判定口径澄清（C5）：`P ∧ ¬dilate(G,2)` 的候选片段按定义已距 GT ≥ 3 像素，无法「接触」GT；「同时接触 G 的两个不同连通域」实现为「片段邻域内出现的 GT 连通域编号 ≥ 2」。仅影响 C6 案例筛选，不改任何接口与文件格式 | 陈俊涛 | 待确认 |
