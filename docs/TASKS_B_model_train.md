# 成员 B 任务书 · 模型与训练

> 先读 `AGENTS.md` 和 `docs/SPEC.md`。本文件中的路径、列名、签名都来自 SPEC，冲突时以 SPEC 为准。
> 你拥有的目录：`src/fivestopo/common/`、`models/`、`losses/`、`train/`、`infer.py`、`scripts/b_*.py`、`configs/`、对应的 `tests/`。

## 你在整个项目里的位置
- 你先搭好仓库（J0），然后在 A 的数据就绪（J1）后开始训练。
- 你的产出是 **run 目录**（SPEC 4.3），A 和 C 只认这个格式。交付任何 run 之前，先跑 `python scripts/a_check_run.py --run <run_id>`。
- 训练耗时最长，所以 B1–B6 要尽早完成，B7 试跑结果决定主实验分辨率。

| 任务 | T 编号 | 检查点 | 被谁等着 |
|---|---|---|---|
| B1 仓库、环境、common | T01 | J0 | 全员 |
| B2 模型接入 | T11 | J3 | — |
| B3 损失函数 | T09 | J3 | — |
| B4 训练数据集 | T08 | J3 | — |
| B5 训练器 | T08 | J3 | — |
| B6 推理与阈值选择 | T10 | J3 | A、C |
| B7 试跑与算力估计 | T12 | J3 | 全员（决定分辨率） |
| B8 α 与 k 扫描 | T14 | J4 | — |
| B9 主实验 | T13 | J4 | A、C |
| B10 第三种损失（可选） | T17 | J4 | — |

---

## B1 仓库、环境与公共模块

**目标**：三人都能 clone、装环境、跑通 `pytest`（J0）。

**措施**
1. 仓库已建在 GitHub：https://github.com/luckylucyj80-cpu/fives-topo（私有）。确认另外两人都已被邀请为协作者，能 clone 和推送。
2. 按 SPEC 第 1 节建空目录和 `__init__.py`；`pyproject.toml` 让 `src/fivestopo` 可以 `pip install -e .` 安装。
3. 实现 SPEC 2.1 的 `common/paths.py`、`common/io.py`、`common/seed.py`，并写测试。
4. 写清楚两份安装说明放进 README：本地 Windows（只装 CPU 版 torch，用于写代码和小测试）、训练服务器 Linux（4090，CUDA 版 torch）。
5. 确定训练机器：谁的 4090、怎么登录、数据放哪里（设置 `FIVESTOPO_DATA`、`FIVESTOPO_RESULTS`）、结果怎么同步给 A 和 C（建议网盘或共享盘同步 `results/runs/`，指标 CSV 走 Git）。

**验收**
- 另外两人在自己电脑上 `pip install -r requirements.txt && pip install -e . && pytest -q` 通过。
- `io.py` 测试：写入再读出的掩码、概率图与原数组一致（概率误差 ≤ 1/255）。

```text
给 AI 的提示：
你在 fives-topo 仓库工作。先读 AGENTS.md、docs/SPEC.md 第 1、2 节、docs/TASKS_B_model_train.md 的 B1。
按 SPEC 建目录结构和 pyproject.toml（src 布局，包名 fivestopo），实现 common/paths.py、io.py、seed.py
及测试。读写 PNG 用 opencv，注意 Windows 中文路径要用 cv2.imdecode/imencode 方式读写。
```

---

## B2 模型接入

**目标**：`build_model("unet" | "frunet" | "wnet")`，接口见 SPEC 4.4。

**措施**
1. **U-Net**（`models/unet.py`）：经典 4 次下采样，基础通道 32（32-64-128-256-512），每层两次 3×3 卷积 + BatchNorm + ReLU，上采样用双线性插值 + 卷积，输入 1 通道，输出 1 通道 logits。
2. **FR-UNet**（`models/frunet.py`）：从官方仓库 lseventeen/FR-UNet 复制模型定义，文件头注明来源和许可证。
   - 检查它最后是否已经做了 sigmoid，有的话去掉，保证输出 logits。
   - 检查它是否有深监督多输出：训练模式返回 list（主输出放最后），eval 模式只返回主输出。
   - 输入通道设为 1。
3. **W-Net**（可选，`models/wnet.py`）：从本地 `lwnet-master` 的 `models/` 复制（MIT 许可），同样遵守上述输出约定。
4. 在每个模型上测：参数量、512×512 patch 前向的显存和耗时，记录到 `results/qc/model_profile.csv`（提交）。

**验收（tests/test_model_build.py）**
- 每个模型对 `[2,1,256,256]` 输入，eval 模式输出 `[2,1,256,256]`；训练模式输出 Tensor 或 list，最后一个形状相同。
- 输出不在 [0,1] 范围内也正常（说明是 logits）。

```text
给 AI 的提示：
读 SPEC 第 4.4 节和 TASKS_B 的 B2。实现 src/fivestopo/models/ 下的 build_model 和三个模型。
FR-UNet 先去 https://github.com/lseventeen/FR-UNet 读模型源码，复制时保留出处，去掉内部 sigmoid，
统一训练/推理两种模式的返回值。写形状测试，并输出参数量和显存表。
```

---

## B3 损失函数

**目标**：`build_loss(name, alpha, k)`，接口见 SPEC 4.4。

**措施**
1. `losses/dice.py`：soft Dice，只在 FOV 内计算（`prob*fov`、`target*fov`），按整个 batch 求和后计算，`smooth=1`。
2. `losses/soft_skeleton.py`、`losses/cldice.py`：从本地 `clDice-master/cldice_loss/pytorch/` 复制并修改：
   - 输入先对 logits 做 **sigmoid**；
   - 注意原代码的参数顺序是 `(y_true, y_pred)`，统一封装成 `loss_fn(logits, target, fov)`；
   - 原代码把 `SoftSkeletonize(num_iter=10)` 写死了，**改成用参数 k**；
   - 组合为 `(1 − α)·Dice + α·clDice`。
3. 模型返回 list 时，对每个输出分别算损失后取平均。这个逻辑放在训练器里，不放在损失函数里。
4. `skelrecall`、`cbdice` 先写成抛出 `NotImplementedError` 的占位，B10 再实现。

**验收（tests/test_loss_cldice.py）**
- `alpha=0` 时 `dice_cldice` 与 `dice` 结果完全相等。
- 只有一条 3 像素粗的线作为 target、预测与 target 相同时，clDice 损失接近 0。
- target 由一条 15 像素宽的粗血管加一条 3 像素细线组成，预测把细线切断 10 像素：Dice 损失上升 < 0.01，clDice 损失上升 > 0.015，且 clDice 的上升至少是 Dice 的 2 倍（手算约 0.008 对 0.026）。
  - 为什么不用单独一条细线：3 像素线上切掉 10 列，体积和骨架都减少约 9%，两种损失上升幅度几乎相同（线长 108 时约 0.049 对 0.050）。只有图中还有粗血管、细血管只占体积一小部分时两者才拉开差距，这正是 FIVES 上的实际情况。（2026-11-04 沈煜楠提出，A 用模拟核对过）
- 梯度能回传（`loss.backward()` 后 logits 有非零梯度）。

```text
给 AI 的提示：
读 SPEC 第 4.4 节和 TASKS_B 的 B3。基于本地 ../clDice-master(1)/clDice-master/cldice_loss/pytorch/ 的代码，
在 src/fivestopo/losses/ 实现 build_loss。必须修复三点：先 sigmoid、参数顺序、迭代次数 k 可配置。
先写验收里列出的测试（含粗血管 + 细线的用例），再写实现。
```

---

## B4 训练数据集

**目标**：`train/dataset.py` 中的 `PatchDataset` 和 `WholeImageDataset`。

**措施**
1. 数据全部通过 A 的 `list_ids`、`load_raw`（训练集）和 `load_sample`（验证集）读取，不直接读文件。
2. **跳过 GT 为空的图像**：标注里没有任何血管像素的图不参与训练（目前是 `train_447_G`、`train_448_G`，原始标注就是全黑，三人已同意排除）。用条件 `label.any()` 判断，不要把编号写死；启动时打印跳过了哪些图。
3. 启动时用 `load_raw` 把训练集图像以 `uint8` 读入内存（r2048 约 2.2 GB，可接受）。取样时先在 uint8 上做亮度、对比度、gamma 增广，再用 `fivestopo.data.sample.normalize(img, fov)` 归一化（FOV 内 z-score）。
4. `PatchDataset(split, res, patch=512, samples_per_epoch=2000, augment=True, seed=...)`：
   - 每次在 FOV 内随机选一个中心点，裁出 patch（贴边时把窗口平移回图内，不做填充）。
   - 返回 `{"image": [1,P,P], "label": [1,P,P], "fov": [1,P,P]}`，都是 float32。
5. 增广（只对训练集）：水平和垂直翻转、90° 旋转、±15° 小角度旋转（图像双线性，标注和 FOV 先转 float 线性插值再阈值 0.5）、亮度 ±10、对比度 ×[0.9, 1.1]、gamma [0.8, 1.2]。**不做弹性形变。**
6. `WholeImageDataset(split, res="r512")`：整图输入，用于分辨率对照实验。

**验收**
- 单元测试：取样中心一定在 FOV 内；同一种子两次取样结果相同；增广后标注仍是 0/1；GT 为空的图会被跳过。
- 保存 16 个增广后的 patch 拼图到 `results/qc/patches.png`，在群里发出来检查。

```text
给 AI 的提示：
读 SPEC 第 3.5、3.6 节和 TASKS_B 的 B4。实现 src/fivestopo/train/dataset.py。
数据只能通过 fivestopo.data.sample 的 list_ids/load_raw/load_sample 获取；增广在 uint8 上做，最后调用 normalize。跳过 label 全为 0 的训练图像。增广按任务书列出的种类和范围，不得加入弹性形变。
```

---

## B5 训练器

**目标**：`python scripts/b_train.py --config configs/runs/<name>.yaml` 完成训练 → 预测 → 阈值选择，产出完整 run 目录。

**措施**（`train/trainer.py`）
1. 合并 `configs/base.yaml` 和实验 yaml，按 SPEC 4.2 生成 `run_id`，建 run 目录，先写 `run_meta.json`（`status="running"`）和完整 `config.yaml`。
2. AdamW（lr 1e-4、weight decay 1e-4）、余弦退火 + 2 个 epoch 预热、混合精度、梯度裁剪 1.0。
3. 每 `val_every` 个 epoch：用 `predict_image` 对验证集整图推理（在训练分辨率下，`out_size` 设为训练分辨率以省时间），用 A 的 `fivestopo.eval.metrics.dice` 和 `cldice` 计算验证集平均值（阈值 0.5），按 `select_metric`（默认 val_cldice）保存 `best.pt`。
4. 每个 epoch 写一行 `train_log.csv`：`epoch, train_loss, val_dice, val_cldice, lr, seconds`（未验证的 epoch 后两列留空）。
5. 训练结束后加载 `best.pt`，调用 `write_predictions`（B6），把 `status` 改为 `done`，写入 `n_params`、`infer_sec_per_image`、`git_commit`。异常退出时 `status="failed"`。
6. 支持 `--resume`：从最后保存的 checkpoint 继续。

**验收**
- 用 r512、2 个 epoch、`samples_per_epoch=16` 的极小配置在 CPU 上能跑完全流程（冒烟测试，可放进 `tests/test_train_smoke.py`，标记为慢测试）。
- 产出的 run 目录通过 `a_check_run.py`。

```text
给 AI 的提示：
读 SPEC 第 4 节和 TASKS_B 的 B5。实现 trainer.py 和 scripts/b_train.py。
验证集指标必须调用 fivestopo.eval.metrics 的 dice 和 cldice（A 实现），不要自己再写一份。
测试集在训练过程中一律不能读取。最后用 scripts/a_check_run.py 检查输出格式。
```

---

## B6 推理与阈值选择

**目标**：`predict_image`、`write_predictions`（SPEC 4.4），输出符合 SPEC 4.3。

**措施**（`src/fivestopo/infer.py`）
1. 滑窗：窗口 512、重叠 50%，用二维高斯权重融合（窗口中心权重高、边缘低），按 `infer.batch` 批量推理。
2. 图像小于窗口时直接整图推理。
3. sigmoid 得概率；低于 2048 的结果用双线性插值上采样到 `out_size`；FOV 外置 0。
4. `write_predictions`：对 val、test 全部图像推理并写 PNG；然后在 val 上按网格 0.05–0.95（步长 0.05）选平均 Dice 最高的阈值，写 `threshold.json`。这一步在 2048 分辨率、用 A 的 `dice` 函数计算。
5. 记录测试集每张图的平均推理时间。

**验收**
- 单元测试：一个"恒输出常数"的假模型，滑窗融合后的概率图在 FOV 内处处相等（说明没有拼接缝）。
- 第一个真 run 的预测图抽 3 张在群里发出来，肉眼确认无拼接痕迹。

```text
给 AI 的提示：
读 SPEC 第 4.3、4.4 节和 TASKS_B 的 B6。实现 src/fivestopo/infer.py。高斯加权滑窗，
上采样到 2048 再写 PNG，阈值只在验证集上选。用常数模型写拼接缝测试。
```

---

## B7 试跑与算力估计

**目标**：拿到第一个真 run（J3），并定下主实验分辨率。

**措施**
1. 用 `unet + dice`、种子 1，分别在 r1024 和 r2048 上各跑 3 个 epoch，记录每 epoch 时间和峰值显存。
2. 估算全部实验总时长（SPEC 0.3 的实验矩阵），填 `results/qc/compute_budget.csv`：`res, model, sec_per_epoch, epochs, runs, total_hours`。
3. 三人商量决定 `RES_MAIN`：总时长在可用时间内就选 r2048，否则 r1024。结果写进 SPEC 变更记录和 `configs/base.yaml`。
4. 用选定分辨率把 `unet + dice` 种子 1 完整跑完，交给 A 评估（J3）。

```text
给 AI 的提示：
读 TASKS_B 的 B7。写一个脚本对给定配置只跑 N 个 epoch 并记录耗时和 torch.cuda.max_memory_allocated，
汇总成 results/qc/compute_budget.csv。不要修改训练逻辑本身。
```

---

## B8 α 与 k 扫描

**措施**
1. 等 A 的 `thresholds.json` 出来，取 `skel_iter_k[RES_MAIN]` 作为 k0，k 扫描值为 {k0−2, k0, k0+3}（最少为 3）。
2. α 扫描：unet、frunet × α ∈ {0.3, 0.5, 0.7}，种子 1，k=k0。
3. k 扫描：unet，α=0.5，种子 1。
4. **只看验证集**：用 `a_evaluate.py --split val` 评估，比较 val clDice 和 val Dice，选 val clDice 最高、且 val Dice 不比 α=0 低 0.5 个百分点以上的组合。
5. 把选定的 α、k 写进 SPEC 变更记录，并通知 C 写进预注册文档。

---

## B9 主实验

**措施**
1. 在 `configs/runs/` 下为每个实验写 yaml（SPEC 0.3 的实验矩阵），文件名就是 run_id。
2. 写 `scripts/b_run_all.py --list configs/runs/main.txt`：按清单顺序依次训练，已完成（status=done）的跳过，失败的记录后继续下一个。这个脚本 A 做分辨率对照（A12）时也会用。
3. 主实验：unet、frunet × dice、dice_cldice × 种子 1、2、3。
4. 分辨率对照已转给 A（A12）。你只需保证 `WholeImageDataset` 和 `mode: whole` 能正常训练和推理，并告诉 A 怎么使用训练机器。
5. 每完成一批，同步 `results/runs/` 给 A，并在群里报告哪些 run 已完成。

**验收**
- 全部 run 的 status 为 done，且通过 `a_check_run.py`。
- 实验登记表完整：run_id、开始和结束时间、机器、备注（中途出过什么问题）。

---

## B10 第三种损失（可选）

**措施**：选 Skeleton Recall（MIC-DKFZ/Skeleton-Recall）或 cbDice（PengchengShi1220/cbDice）之一，读官方代码，按 `loss_fn(logits, target, fov)` 封装进 `build_loss`；unet × 种子 1、2、3。
