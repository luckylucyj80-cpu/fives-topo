# results/metrics/

本目录由成员 A 的评估脚本生成（SPEC 第 5 节），指标定义见 `docs/SPEC.md` 5.1，实现见 `src/fivestopo/eval/metrics.py`。

| 文件 | 内容 | 生成命令 |
|---|---|---|
| `<run_id>.csv` | 一个 run 在测试集上每张图的指标 | `python scripts/a_evaluate.py --run <run_id>` |
| `<run_id>__val.csv` | 同上，验证集（只用于调参） | `python scripts/a_evaluate.py --run <run_id> --split val` |
| `gt_topology.csv` | GT 自身的拓扑（SPEC 5.4） | `python scripts/a_prepare_data.py --step gt` |

汇总表 `results/all_metrics.csv` 由 `python scripts/a_collect.py` 生成（默认不含假 run，加 `--include-fake` 才包含）。

## 两处需要在报告里说明的定义

1. **b1（环数）和 bm_err 先填小孔**：计算前把 P、G 中面积 < 10 像素的孔填上。抽查 185 张 GT，33% 的"环"是 1 像素的孔，47% 小于 5 像素，而真正的血管环多数大于 1000 像素。这些针孔是标注瑕疵；不填的话，b1_err 主要反映模型有没有画出针孔，且因为取绝对值，多画假环的模型反而可能显得更好。（2026-11-03 三人同意，SPEC 变更记录）
2. **bm_err 的邻域约定**与 b0、b1 一致：前景 8 邻域、背景 4 邻域。整张 2048 图直接计算，约 3–5 秒，不分块。

## Betti matching（bm_err）的安装

`bm_err` 依赖 [nstucki/Betti-Matching-3D](https://github.com/nstucki/Betti-Matching-3D)（MIT 许可），需要从源码编译出 Python 模块 `betti_matching`。没装时 `bm_err` 为空（nan），其他指标照常计算。

本项目使用的版本：commit `db623be`。

### Windows（已在孙炳杰的电脑上验证，2026-11-03）

需要 Visual Studio 2022（含"使用 C++ 的桌面开发"，自带 CMake 和 Ninja）。在项目虚拟环境里先装 `pybind11`：

```bash
.venv\Scripts\python -m pip install pybind11
```

然后在任意不含中文的目录里克隆源码，用"x64 Native Tools Command Prompt for VS 2022"执行：

```bat
git clone https://github.com/nstucki/Betti-Matching-3D.git
cd Betti-Matching-3D
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DPython_EXECUTABLE=<项目路径>\.venv\Scripts\python.exe ^
  -Dpybind11_DIR=<上一步 python -c "import pybind11; print(pybind11.get_cmake_dir())" 的输出> ^
  -DCMAKE_CXX_FLAGS="/DWIN32 /D_WINDOWS /GR /EHsc /permissive- /utf-8"
cmake --build build --target betti_matching
copy build\betti_matching.cp311-win_amd64.pyd <项目路径>\.venv\Lib\site-packages\
```

`/permissive-` 必须加：源码的预处理指令里用了 `and`、`not`，MSVC 默认不认，会报 `static_assert failed` 等错误。

### Linux 服务器（按同样步骤，尚未实际验证）

```bash
git clone https://github.com/nstucki/Betti-Matching-3D.git && cd Betti-Matching-3D
python -m pip install pybind11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE=$(which python) \
  -Dpybind11_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake --build build --target betti_matching -j
cp build/betti_matching*.so $(python -c "import site; print(site.getsitepackages()[0])")/
```

### 装好后自查

```bash
python -m pytest -q tests/test_eval_metrics.py
```

`test_betti_matching_synthetic` 和 `test_betti_matching_uses_8_connectivity_and_border` 两个测试应显示通过（没装库时这两个会被跳过）。

### 调用方式（已核对）

库按下水平集过滤、像素为顶点。`fivestopo.eval.topology.betti_matching_error` 直接传入前景 = 1、背景 = 0 的数组并四周补一圈 0：背景先出现（4 邻域），0 维特征对应血管的环，1 维特征对应血管的连通域（8 邻域）。二值图上匹配上的特征代价为 0，误差 = `sum(num_unmatched_input1) + sum(num_unmatched_input2)`。
