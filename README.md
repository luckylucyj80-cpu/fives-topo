# fives-topo：高分辨率眼底血管分割中的拓扑损失

在 FIVES 眼底数据集（800 张 2048×2048 彩色眼底图）上，用接近原生的分辨率训练分割网络，检验拓扑损失 clDice 能不能减少细血管断裂，并进一步追问两件事：这种效果在不同疾病之间是否一致，能不能让下游的血管参数更可靠。

深圳大学《人工智能的临床应用实践》课程项目，第 8 组：孙炳杰、沈煜楠、陈俊涛。

![按血管半径分档的召回率](results/figures/fig3_radius_recall.png)

*越细的血管越容易漏。在 FR-UNet 上，加入 clDice 后最细几档的召回率提高最明显；U-Net 本身已较高，变化很小。*

## 这个项目做了什么

- **完整的对照设计。** 2 种结构（U-Net、FR-UNet）× 2 种损失（Dice、Dice+clDice）× 3 个随机种子，共 12 组主实验；另有 6 组 512 分辨率对照、α 与 k 扫描、Frangi 传统方法和形态学后处理对照。
- **先定标准，再看结果。** 研究问题、假设、统计方法和成功标准在主实验之前写入[预注册文档](docs/PREREGISTRATION.md)，后来的偏离逐条登记。
- **不只看 Dice。** 所有模型统一在 2048×2048 的视野内评估，除重叠度外，还计算中心线、连通域、环、骨架端点、细血管召回和血管参数。
- **结果可以复算。** 每张图的指标、统计表和图都在 `results/` 里，不下载数据也能重跑统计。

## 主要结果

测试集 200 张，3 个种子的均值 ± 标准差：

| 配置 | Dice (%) | clDice (%) | 细血管敏感度 (%) | 连通域数误差 ↓ |
|---|---|---|---|---|
| U-Net + Dice | 89.55 ± 0.03 | 90.02 ± 0.06 | 72.23 ± 0.25 | 30.87 ± 0.88 |
| U-Net + Dice+clDice | 89.35 ± 0.04 | 90.19 ± 0.07 | 72.13 ± 0.30 | 34.05 ± 2.44 |
| FR-UNet + Dice | 85.67 ± 0.06 | 86.45 ± 0.06 | 65.51 ± 0.10 | 56.59 ± 2.45 |
| FR-UNet + Dice+clDice | 85.44 ± 0.08 | 87.35 ± 0.06 | 69.55 ± 0.34 | 78.15 ± 4.90 |

数据来源：[results/figures/table1_main.csv](results/figures/table1_main.csv)

1. **clDice 的提升稳定但幅度小。** U-Net 提高 0.17 个百分点，FR-UNet 提高 0.90 个百分点，统计上都显著，但没有达到我们预先设定的 2 个百分点。
2. **收益与网络结构有关。** FR-UNet 的细血管敏感度提高 4.04 个百分点，U-Net 几乎不变。
3. **分辨率会改变结论的方向。** 在 512 下，clDice 把连通域数误差从 38.67 降到 13.72；在 2048 下反而从 30.87 升到 34.05。只在低分辨率上评价拓扑损失，可能得出不同的判断。
4. **青光眼图像分割较差，主要与图像质量有关。** 控制光照、模糊和对比度评分后，青光眼组与正常组的差异不再显著（P = 0.87）。
5. **血管参数里只有血管密度可靠。** 它与金标准的一致性较高（ICC 0.94–0.97），分支点数和端点数还不能直接使用。

预注册的四条假设中，H1、H3、H4 没有得到支持，H2 只描述趋势。我们如实保留了这些结果，完整分析与局限见[项目报告](docs/REPORT.md)。本项目未做外部验证，结果只用于教学与研究，不能用于临床诊断。

## 仓库结构

```
fives-topo/
├── configs/            base.yaml 是默认超参数，runs/ 里每组实验一个 yaml，*.txt 是批量训练清单
├── src/fivestopo/      核心代码
│   ├── data/           元数据、视野掩膜、划分、预处理
│   ├── models/ losses/ U-Net、FR-UNet，Dice、clDice
│   ├── train/ infer.py 训练、滑窗推理、阈值选择
│   ├── eval/           分割与拓扑指标
│   ├── baselines/      Frangi、形态学后处理
│   └── stats/ clinical/ viz/   统计、血管参数、绘图
├── scripts/            命令行入口：a_ 数据与评估，b_ 训练，c_ 统计与图表
├── tests/              单元测试（用合成数据，不需要下载 FIVES）
├── results/            指标、统计表、图、训练日志
└── docs/               报告、预注册、接口约定、任务书
```

## 1. 安装

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/luckylucyj80-cpu/fives-topo.git
cd fives-topo
conda create -n fivestopo python=3.10 -y
conda activate fivestopo

# PyTorch 按机器选一种：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # 只有 CPU
# 有 NVIDIA 显卡时，按 https://pytorch.org/get-started/locally/ 选择对应 CUDA 版本

pip install -r requirements.txt
pip install -e .
pytest -q
```

- Windows 下 `test_train_runall.py::test_parse_list` 会失败：它检查的是 Linux 绝对路径写法，不影响使用。
- `bm_err`（Betti matching 误差）需要另外编译一个库，步骤见 [results/metrics/README.md](results/metrics/README.md)。不装也能运行，该指标留空。

数据和结果默认放在仓库的 `data/` 和 `results/`。要放到别处时设置环境变量：

```bash
export FIVESTOPO_DATA=/path/to/data          # Windows PowerShell：$env:FIVESTOPO_DATA = "D:\data"
export FIVESTOPO_RESULTS=/path/to/results
```

## 2. 下载数据

仓库不包含 FIVES 数据集，请从原作者的页面下载（约 1.8 GB，rar 压缩包），使用时遵守原作者的要求：

- 数据：<https://doi.org/10.6084/m9.figshare.19688169>
- 论文：Jin et al., *Scientific Data*, 2022，<https://doi.org/10.1038/s41597-022-01564-3>

解压后整理成下面的结构：

```
data/raw/FIVES/
├── train/Original/         600 张 png
├── train/Ground truth/     600 张 png
├── test/Original/          200 张 png
├── test/Ground truth/      200 张 png
└── Quality Assessment.xlsx
```

**权重**未随仓库提供，可按第 4 节的命令重新训练得到。

## 3. 预处理与划分

按顺序运行：

```bash
python scripts/a_prepare_data.py --step metadata     # 读取疾病类别和质量评分
python scripts/a_prepare_data.py --step fov          # 视野掩膜
python scripts/a_prepare_data.py --step splits       # 训练 / 验证 / 测试划分
python scripts/a_prepare_data.py --step preprocess   # 绿通道 + CLAHE，生成 2048 / 1024 / 512 三种分辨率
python scripts/a_prepare_data.py --step gt           # 标注的骨架、血管半径和阈值
python scripts/a_prepare_data.py --step check        # 核对文件数量、尺寸和 md5
```

**划分方式**：测试集沿用官方的 200 张；从官方训练集的 600 张里，按“疾病 × 质量总分”分层抽 60 张作验证集（种子 2024），其余 540 张作训练集。其中 `train_447_G`、`train_448_G` 的原始标注全黑，训练时自动跳过，实际训练用图 538 张。阈值和超参数只在验证集上选。

最后一步显示“全部通过”，说明数据与我们使用的一致。

## 4. 训练与推理

```bash
# 训练一组
python scripts/b_train.py --config configs/runs/unet_dicecl_a0.3_k11_r2048_patch_s1.yaml

# 中断后继续
python scripts/b_train.py --config configs/runs/unet_dicecl_a0.3_k11_r2048_patch_s1.yaml --resume

# 批量训练，加 --dry-run 只看计划
python scripts/b_run_all.py --list configs/runs/main.txt      # 12 组主实验
python scripts/b_run_all.py --list configs/runs/b8.txt        # α、k 扫描
python scripts/a_run_a12.py --workers 8                       # 6 组 512 对照，训练后自动评估
```

推理不需要单独的命令：训练结束后会自动载入验证集最优权重，对验证集和测试集做滑窗推理，并在验证集上选好二值化阈值。输出在 `results/runs/<run_id>/`：

| 文件 | 内容 |
|---|---|
| `best.pt`、`last.pt` | 验证集最优权重、最后一轮权重 |
| `pred_val/`、`pred_test/` | 概率图 |
| `threshold.json` | 验证集上选出的阈值 |
| `config.yaml`、`run_meta.json`、`train_log.csv` | 完整配置、运行信息、训练曲线 |

在 RTX 4090 / A6000 上，2048 分辨率的 U-Net 每组约 1.1–2.6 小时，FR-UNet 约 4.6–5.1 小时。

## 5. 评测

```bash
python scripts/a_check_run.py --run <run_id>                # 检查输出是否完整
python scripts/a_evaluate.py --run <run_id>                 # 测试集指标
python scripts/a_evaluate.py --run <run_id> --split val     # 验证集指标
python scripts/a_collect.py                                 # 汇总成 results/all_metrics.csv
```

加 `--no-bm` 可以跳过最慢的 Betti matching 误差。`a_collect.py` 会读取 `results/runs/` 里的运行信息；没有这些目录时不要运行它，直接用仓库里的 `results/all_metrics.csv`。

两组对照方法：

```bash
python scripts/c_frangi.py --workers 4                                # Frangi 滤波
python scripts/c_postproc.py --run unet_dice_a0_k0_r2048_patch_s1     # 形态学闭运算
```

## 6. 复现统计表和图

下面的命令只用仓库里已有的 CSV，**不需要下载数据，也不需要显卡**，几分钟内可以跑完：

```bash
python scripts/c_stats.py --res r2048            # 混合效应模型、bootstrap 置信区间、Holm 校正
python scripts/a_resolution_table.py             # 分辨率 × 损失对比表
python scripts/c_vascular_agreement.py           # 血管参数一致性
python scripts/c_failure_summary.py              # 失败案例分类汇总
python scripts/c_figures.py --only table1 fig2 fig3 fig4 fig5
```

图 6（失败案例）要用到眼底图和预测图。请先完成第 2–4 步，再运行：

```bash
python scripts/c_failure_cases.py --run unet_dice_a0_k0_r2048_patch_s1 unet_dicecl_a0.3_k11_r2048_patch_s1 frunet_dice_a0_k0_r2048_patch_s1 frunet_dicecl_a0.3_k13_r2048_patch_s1
python scripts/c_figures.py --only fig6
```

> 没有数据时不要运行 `--only fig6`，也不要省略 `--only`，否则仓库里的图 6 会被一张空白图覆盖。

| 图表 | 内容 |
|---|---|
| [table1_main.csv](results/figures/table1_main.csv) | 主表 |
| [fig2_resolution.png](results/figures/fig2_resolution.png) | 分辨率 × 损失 |
| [fig3_radius_recall.png](results/figures/fig3_radius_recall.png) | 按血管半径分档的召回率 |
| [fig4_disease_quality.png](results/figures/fig4_disease_quality.png) | 疾病、图像质量与 clDice 收益 |
| [fig5_vascular_agreement.png](results/figures/fig5_vascular_agreement.png) | 血管参数 Bland-Altman 图 |
| [fig6_failure_cases.png](results/figures/fig6_failure_cases.png) | 失败案例 |
| [figS1_radius_hist.png](results/figures/figS1_radius_hist.png) | 血管半径分布 |

图中文字使用微软雅黑，其他系统需要自行安装中文字体。

![失败案例](results/figures/fig6_failure_cases.png)

## 成员与分工

| 成员 | 负责内容 |
|---|---|
| 孙炳杰（组长） | 数据整理、视野掩膜、划分与预处理、指标与评估、分辨率对照实验 |
| 沈煜楠 | 模型与损失函数、训练与推理、α / k 扫描、12 组主实验 |
| 陈俊涛 | 预注册、统计分析、血管参数、对照方法、失败案例分析、图表与报告统稿 |

更多资料：[研究背景](docs/BACKGROUND.md)、[接口约定](docs/SPEC.md)、[组内协作说明](docs/COLLABORATION.md)。

## AI 工具使用说明

本项目由三名成员主导完成。研究问题、实验方案、成功标准、超参数的取舍、实验的运行，以及结果的解读和结论，都由成员讨论决定并负责。

代码由成员参与编写，并由成员负责运行、检查和修改。AI 编程助手只作为辅助工具，用于协助编写和调试代码、整理文档，以及为失败案例的分类标签起稿，标签经人工复核后使用。

## 参考与致谢

- FIVES 数据集：Jin et al., *Scientific Data*, 2022
- FIVES 基准研究：Fadugba et al., [arXiv:2406.14994](https://arxiv.org/abs/2406.14994)
- FR-UNet：Liu et al., *IEEE JBHI*, 2022，代码改自 [lseventeen/FR-UNet](https://github.com/lseventeen/FR-UNet)（MIT）
- clDice：Shit et al., CVPR 2021
- Betti matching：Stucki et al., ICML 2023，使用 [nstucki/Betti-Matching-3D](https://github.com/nstucki/Betti-Matching-3D)

## 许可证

代码以 [MIT 许可证](LICENSE)发布。`src/fivestopo/models/frunet.py` 改自 FR-UNet，保留原作者的 MIT 声明。FIVES 数据集不在本许可证范围内，版权归原作者。
