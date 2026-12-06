# 成功标准判定（对照 docs/PREREGISTRATION.md 第 5 节）

标准：clDice 平均提升 ≥ **0.02** 且 95% CI 下限 > 0，同时 Dice 平均下降 ≤ **0.005**。

Holm 校正范围：`global`；bootstrap 1000 次，种子 2024。

- **frunet**：未通过；clDice 提升 +0.00898 (CI 下限 +0.00809)，Dice 下降 +0.00228；提升达标=False，Dice 达标=True
- **unet**：未通过；clDice 提升 +0.00169 (CI 下限 +0.00126)，Dice 下降 +0.00207；提升达标=False，Dice 达标=True

> 本次判定全部基于真 run 的测试集指标，可直接引用。
