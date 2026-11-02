# fives-topo · 第 8 组项目仓库

眼底视网膜血管分割与疾病亚组分析：在 FIVES 上以高分辨率检验拓扑损失（clDice）能否减少细血管断裂、效果在不同疾病间是否一致、能否让下游血管参数更准确。

---

**第一次来？** 按顺序读：本文件 → `docs/BACKGROUND.md`（为什么这样做）→ `docs/TASK_BOARD.md`（有哪些任务）→ `docs/SPEC.md`（接口契约）→ 自己的任务书。

## 先看这里：三个人怎么分

| 成员 | 工作线 | 任务书 | 一句话 |
|---|---|---|---|
| A | 数据与评估 | [docs/TASKS_A_data_eval.md](docs/TASKS_A_data_eval.md) | 把原始数据变成大家能用的数据；写唯一的一套评估指标 |
| B | 模型与训练 | [docs/TASKS_B_model_train.md](docs/TASKS_B_model_train.md) | 搭仓库；训练全部模型；按统一格式输出预测 |
| C | 分析与临床 | [docs/TASKS_C_analysis_clinical.md](docs/TASKS_C_analysis_clinical.md) | 写预注册；做基线、统计、血管参数、失败分析、图表和报告 |

**已确定**：A 孙炳杰、B 沈煜楠、C 陈俊涛。分辨率对照实验由 A 负责；报告按章节分写，C 统稿。每人的备份角色见 `docs/TASK_BOARD.md`。

## 文档地图

| 文件 | 给谁看 | 内容 |
|---|---|---|
| `AGENTS.md` | AI 和人 | 规则：谁能改哪些目录、不可违反的约定、编码风格 |
| `CLAUDE.md` | Claude Code | 只有一行，引用 `AGENTS.md` |
| `docs/BACKGROUND.md` | 全员（先读） | 为什么改方案、文献依据、新旧方案对比、可能得到的结论 |
| `docs/TASK_BOARD.md` | 全员 | 28 项任务总表：编号、负责线、依赖、工作量、负责人 |
| `docs/SPEC.md` | 全员 | **接口契约**：目录、文件格式、CSV 列名、函数签名、指标定义、联调检查点 |
| `docs/TASKS_*.md` | 各自 | 每个任务的目标、措施、验收标准和"给 AI 的提示" |
| `docs/PREREGISTRATION.md` | 老师 | C 在 C1 中写（主实验开始前定稿） |

## 各部分怎么串起来

```
原始 FIVES ──A──> 处理后数据 + thresholds.json ──> B 训练 ──> run 目录（预测图）
                                                            │
                         A 的假预测（联调用） ──────────────┤
                                                            ▼
                                     A 评估 ──> results/metrics/*.csv ──> all_metrics.csv
                                                                              │
                     C 基线（Frangi、后处理）也输出 run 目录 ──> A 评估        ▼
                                                     C 统计、血管参数、失败分析 ──> 图表 ──> 报告
```

三个接缝必须严格按 `docs/SPEC.md`：
1. **A → B**：`data/processed/` 的目录和 `load_sample()`（SPEC 第 3 节）
2. **B → A、C**：`results/runs/<run_id>/` 的格式（SPEC 第 4.3 节）
3. **A → C**：`results/all_metrics.csv` 的列（SPEC 第 5.3 节）

## 联调检查点（按顺序推进）

| 检查点 | 谁负责 | 通过标准 |
|---|---|---|
| J0 仓库就绪 | B | 三人都能装环境、`pytest -q` 通过 |
| J1 数据就绪 | A | B 能用 `load_sample` 读图；三人生成的划分文件 md5 一致 |
| J2 假预测打通 | A、C | A 的评估和 C 的统计、血管参数在假预测上全部跑通 |
| J3 第一个真 run | B、A | A 的评估脚本不改代码就能评估 B 的第一个真 run |
| J4 主实验完成 | 全员 | `all_metrics.csv` 包含全部 run，统计全部重跑 |
| J5 交付 | 全员 | 报告中每个数字都能由脚本复现 |

J2 的作用：训练要很久，A 先用 GT 加人为断点造出"假预测"，格式和真的一样，A 和 C 用它把自己的流水线写完，不用干等 B。

---

## 怎样让你的 AI 干活

1. **第一次**：把整个仓库给你的 AI（Claude Code、Cursor 等都会自动读 `AGENTS.md` 或 `CLAUDE.md`）。如果你的工具不会自动读，第一句话就说"先读 AGENTS.md 和 docs/SPEC.md"。
2. **每个任务**：复制任务书里该任务的"给 AI 的提示"，粘贴给 AI。
3. **AI 写完后你要做的**：
   - 运行任务书里的"验收"检查，确认通过；
   - 运行 `pytest -q`；
   - 看一眼 AI 有没有改了不属于你的目录，或者改了 SPEC 里的格式。改了就让它撤回。
4. **AI 说接口不够用时**：不要让它自己改。在群里说"SPEC 第几节需要改什么"，三人同意后先改 SPEC，再改代码。

通用提示模板：

```text
你在 fives-topo 仓库工作。先读 AGENTS.md、docs/SPEC.md，以及 docs/TASKS_<X>_*.md 中的 <任务编号>。
只修改我拥有的目录（见 AGENTS.md 第 2 节）。严格遵守 SPEC 中的路径、格式和函数签名。
先写验收里列出的单元测试，再写实现。完成后运行 pytest -q，并告诉我：改了哪些文件、怎样验证、还有什么没做。
如果发现 SPEC 不够用，停下来告诉我需要改哪一处，不要自行改格式。
```

---

## 安装（B 在 B1 中补全）

```bash
# 本地写代码（Windows / macOS，CPU 即可）
conda create -n fivestopo python=3.10 -y
conda activate fivestopo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
pytest -q
```

训练服务器（4090）按其 CUDA 版本安装对应的 PyTorch，并设置：

```bash
export FIVESTOPO_DATA=/path/to/data
export FIVESTOPO_RESULTS=/path/to/results
```

## Git 协作
- 任务进度用 GitHub Issues：每个任务开一个 issue，标题以 T 编号开头（如"T03 下载 FIVES 并整理元数据"），指派给负责人，打上 A / B / C 标签；提交说明里写 `#issue号` 关联，完成后关闭。
- 分支：`A/<简述>`、`B/<简述>`、`C/<简述>`，通过 Pull Request 合并到 `main`，至少一位组员看过。
- `pytest -q` 不通过不合并。
- 提交说明写清"做了什么、任务编号、如何验证"。
- 数据、预测图、权重不进 Git；指标 CSV 和图进 Git。预测图通过网盘或共享盘同步。
