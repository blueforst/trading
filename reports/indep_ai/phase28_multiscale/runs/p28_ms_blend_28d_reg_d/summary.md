# p28_ms_blend_28d_reg_d — 阶段二十八 Track 3 零重训格（融合预测 `p28_ms_blend_28d_ablation` + D 路径 resize_fraction 0.5 + Regime defensive）

- 来源融合运行的组级预测：`p28_ms_blend_28d_ablation`（24H 标签）；规则来源：`configs/indep_ai/p28_ms_blend_28d_ablation.yaml`
- 窗口：2021-03-01 ~ 2026-05-31（1918 天，21 折）；主计分档 0.0800%
- 执行档：开仓 0.0020 / 平仓 0.0004 / 死区 0.03；DefiLlama 滞后 1 天；调仓日历 decision_stride_days = 1（相位 0 时）

| 集成组 | 净夏普（0.0800%） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| g1 | 1.6248 | 22.53% | -12.05% | 64.1× | 1.4126 | 0.6266 |
| g2 | 1.5607 | 21.51% | -13.33% | 63.0× | 1.3563 | 0.8579 |
| g3 | 1.1023 | 14.54% | -13.33% | 49.2× | 0.9083 | 0.6975 |

- 成交之后的全账户事后敞口观测（`execution_watch`）只观测、不补成交；逐组统计见 `summary.json`。

- 每格只跑一次、零调参；本文件只描述，判定见 `reports/indep_ai/phase28_multiscale/trigger.json` 与横向对比报告。
