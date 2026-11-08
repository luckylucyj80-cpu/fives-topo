# 成功标准判定（对照 docs/PREREGISTRATION.md 第 5 节）

标准：clDice 平均提升 ≥ **0.02** 且 95% CI 下限 > 0，同时 Dice 平均下降 ≤ **0.005**。

Holm 校正范围：`global`；bootstrap 1000 次，种子 2024。

⚠️ 当前数据无法判定（缺少 clDice/Dice 配对对比，可能主实验配置未齐）。
- **unet**：未通过；clDice 提升 +nan (CI 下限 +nan)，Dice 下降 +nan；提升达标=False，Dice 达标=False

> 假 run 结果一律不进报告；此处仅用于验证流水线能算出判定。
