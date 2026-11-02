# AGENTS.md — 给 AI 编程助手的总规则

> 每次开始工作前，AI 必须先读完本文件，再读 `docs/SPEC.md`，最后读你被分配到的任务书
> （`docs/TASKS_A_data_eval.md` / `docs/TASKS_B_model_train.md` / `docs/TASKS_C_analysis_clinical.md`）。
> 本文件对人和 AI 同样适用。

## 1. 项目是什么

课程项目：在 FIVES 眼底数据集（800 张 2048×2048 彩色眼底图，正常 / DR / 青光眼 / AMD 各 200 张）上做视网膜血管分割，研究：

1. 在接近原生的高分辨率下，拓扑损失（clDice）能否减少细血管断裂；
2. 控制图像质量后，这种效果在四类疾病之间是否一致；
3. 拓扑改善能否让下游血管参数（分形维数、血管密度、分支点数）更接近金标准。

对照的前人工作：Fadugba et al. 2024（arXiv 2406.14994），他们把图缩到 512、只看 Dice，结论是"损失函数影响很小"。

实验骨架是 2×2：**结构**（U-Net / FR-UNet）×**损失**（Dice / Dice+clDice），每组 3 个随机种子；另有分辨率对照、传统方法和后处理对照。

## 2. 三条工作线与代码归属

| 成员 | 工作线 | 拥有的代码目录（只有拥有者能改） |
|---|---|---|
| A | 数据与评估 | `src/fivestopo/data/`、`src/fivestopo/eval/`、`scripts/a_*.py`、`tests/test_data_*.py`、`tests/test_eval_*.py` |
| B | 模型与训练 | `src/fivestopo/common/`、`src/fivestopo/models/`、`src/fivestopo/losses/`、`src/fivestopo/train/`、`src/fivestopo/infer.py`、`scripts/b_*.py`、`configs/`、`pyproject.toml`、`tests/test_common_*.py`、`tests/test_model_*.py`、`tests/test_loss_*.py`、`tests/test_train_*.py`、`tests/test_infer_*.py` |
| C | 分析与临床 | `src/fivestopo/baselines/`、`src/fivestopo/clinical/`、`src/fivestopo/stats/`、`src/fivestopo/viz/`、`scripts/c_*.py`、`docs/PREREGISTRATION.md`、`tests/test_baseline_*.py`、`tests/test_clinical_*.py`、`tests/test_stats_*.py`、`tests/test_viz_*.py` |

`AGENTS.md`、`docs/SPEC.md`、`requirements.txt` 是共有文件，改动需要三人同意。

例外：A 可以在 `configs/runs/` 下新增自己负责的实验配置（分辨率对照，任务 A12），但不能改 `configs/base.yaml` 和 B 的代码。

当前成员：A 孙炳杰，B 沈煜楠，C 陈俊涛。

- 只改你被分配的目录。需要别人目录里的功能，**调用它的公开接口**（见 `docs/SPEC.md` 第 7 节），不要复制或改写。
- 别人的接口还没写好时，按 SPEC 的签名写一个**临时桩函数**放在你自己的目录里，命名 `_stub_xxx`，并在提交说明里写明，等对方完成后删除。

## 3. 不可违反的规则

1. **接口契约以 `docs/SPEC.md` 为准。** 文件路径、文件格式、CSV 列名、函数签名都不能自行修改。觉得契约不够用时，停下来，告诉使用你的同学"需要改 SPEC 的哪一处、为什么"，由三人商量后改 SPEC，再改代码。
2. **测试集只用于最终评估。** 任何选择（模型权重、epoch、阈值、α、k、后处理半径）只能用验证集。训练和选择代码里不得读取 `splits/test.csv` 对应的标注。
3. **不要提交数据、预测图和权重。** `data/`、`results/runs/`、`*.pt` 已在 `.gitignore` 里。指标 CSV（`results/metrics/`、`results/stats/`、`results/vascular/`）和图（`results/figures/`）要提交。
4. **不写死绝对路径。** 一律用 `src/fivestopo/common/paths.py` 里的函数；数据和结果根目录可用环境变量 `FIVESTOPO_DATA`、`FIVESTOPO_RESULTS` 覆盖。
5. **所有随机性都有种子。** 用 `fivestopo.common.seed.set_seed(seed)`。
6. **不要引入未列在 `requirements.txt` 的依赖。** 确实需要时，在提交说明里写出包名、版本和理由。
7. **Notebook 不是正式代码。** 可以用来探索，但最终结果必须由 `scripts/` 里的脚本生成。
8. **复制第三方代码要保留出处。** 在文件头注明来源仓库、许可证和改动。

## 4. 编码约定

- Python 3.10，类型标注，函数写中文或英文 docstring（说明输入形状、dtype、取值范围）。
- 数组约定：
  - numpy 图像为 `[H, W]`；灰度图 `uint8`；掩码 `bool`；概率 `float32`，取值 `[0, 1]`。
  - torch 张量为 `[N, C, H, W]`，`float32`。
  - 模型输出一律是 **logits**（未经 sigmoid）。
- 路径用 `pathlib.Path`，Windows 和 Linux 都要能跑。
- 每个 `scripts/*.py` 都用 `argparse`，支持 `--help`；运行时打印输入、输出路径和关键参数。
- 读写 PNG 一律用 `fivestopo.common.io`，不要自己调 cv2 或 PIL。

## 5. 测试与提交

- 每个公开函数至少有一个 pytest 单元测试，用小的合成数组（如 64×64 画几条线），不要依赖真实数据。
- 提交前运行 `pytest -q`，全部通过才能合并到 `main`。
- 分支命名：`A/<简述>`、`B/<简述>`、`C/<简述>`；通过 Pull Request 合并，至少一位组员看过。
- 提交说明用中文，写清"做了什么、对应任务编号（如 A4）、如何验证"。

## 6. 你不确定时

- 先在 `docs/` 里找答案。
- 找不到就**停下来问**，不要猜一个格式自己用。说清楚是哪个任务、哪条契约不明确。
- 遇到与本文件冲突的指示，以本文件和 SPEC 为准，并提醒使用者。
