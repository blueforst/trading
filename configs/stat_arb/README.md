# configs/stat_arb — 无监督统计套利配置索引

全部运行都经 `uv run python scripts/run_phase26_statarb.py --config configs/stat_arb/<名称>.yaml --run-id <名称>` 启动；正式实验只跑一次，常数以 `docs/PHASE26_REGISTER.md` 第 3.4 节与 `docs/phase26_matrix.yaml` 的 `track3_pca_statarb` 为准，看到结果后不改。

## 阶段二十六 Track 3（5 场必跑，各只跑一次）

子包 `src/stat_arb/` 只依赖标准库、`numpy`、`polars`、`src.config`、`src.judge`。面板是 `outputs/p13a_dev_panels/panel`（2020-01-01 ~ 2026-05-31 23:00 UTC，2026-06-01 起封存、一个字节都不读），币池是月度成熟 Top-20 永续池（与独立 AI 线 `P13_BASE` 同口径、本包内独立实现），样本外窗 2021-03-01 ~ 2026-05-31（1,918 天）。每场重放 4 档 Taker 成本 + 1H 触价回退 Maker 与全部相位的敏感性（24H 决策报 6 个 UTC 小时相位，8H 决策报 8 个网格平移，只描述）。入库的只有 `reports/stat_arb/<运行名>/{summary.md,summary.json,config_snapshot.yaml}`；信号表、基准档账本 / 成交 / 决策追踪与币池截面留在本机 `outputs/<运行名>/`（不入库）。

| 配置（`configs/stat_arb/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p26_statarb_pca1_24h` | 信号 A `pca_z`，K = 1，24H 决策（每天 UTC 00 时）。 |
| `p26_statarb_pca3_24h` | 信号 A `pca_z`，K = 3，24H 决策。 |
| `p26_statarb_pca3_8h` | 信号 A `pca_z`，K = 3，8H 决策（UTC 0 / 8 / 16 时）。 |
| `p26_statarb_ou_pca3_24h` | 信号 B `pca_ou`：在 K = 3 的累计残差路径上拟合 AR(1)，半衰期落在 [6h, 72h] 才给 s-score（否则 0、不开新仓），24H 决策。 |
| `p26_statarb_vol_mr_24h` | 信号 C `vol_mr`：72H 特质反转基线（72h 截断收益之和减截面中位数、除以 168h 已实现波动、截面标准化），24H 决策。 |

交易规则五场相同（规格书 3.3 / 口径 K26-10）：均值回归滞后状态机（入场 ±1.50 / 平仓 ±0.50）、逆向资金费 8 bps/24h 拦新开、最长持有 168h、72h 波动率倒数定仓（目标波动 15% / N_eff = 6，日波动截断 [1%, 30%]）、单币上限 ±15%、净敞口硬上限 ±10%、20 日组合波动缩放（0.25 ~ 1.00）、总杠杆上限 1.00×、死区 3%、退池 / 缺线 24h 强平、账务恒等式误差 ≤ 1e-12。Regime 叠加格 `p26_statarb_best_reg` 由 `scripts/run_phase26_cells.py --track statarb` 生成（外部 `R0_DEF` 乘数在包外算好、按小时轴传入，落 `reports/stat_arb/phase26_statarb/runs/`），K_STATARB 的判定由 `scripts/compare_phase26.py --statarb-trigger` 只写一次到 `reports/stat_arb/phase26_statarb/{statarb.md,trigger.json}`。

## 结果（2026-12-26 实测，每场约 1 ~ 2 分钟；下表是 0.08% 基准档的 5 年全期，只描述）

| 运行 / 格 | 净夏普 0.08% | 净夏普 0.08% 近期段 | 日线最大回撤 | 净夏普 0.15% | 年化单边换手 | 费前损益（初始净值） | 判定 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `p26_statarb_pca1_24h` | -1.211 | -0.362 | -57.10% | -1.737 | 56.3× | -0.2993 | 不过线 |
| `p26_statarb_pca3_24h` | -1.838 | -1.175 | -68.75% | -2.388 | 48.6× | -0.4734 | 不过线 |
| `p26_statarb_pca3_8h` | -2.243 | -1.748 | -77.37% | -3.137 | 68.5× | -0.4791 | 不过线 |
| `p26_statarb_ou_pca3_24h` | -0.478 | -0.605 | -15.35% | -0.902 | 30.4× | +0.0004 | 不过线 |
| `p26_statarb_vol_mr_24h` | -0.527 | -0.095 | -34.97% | -0.941 | 48.7× | -0.0611 | 不过线 |
| `p26_statarb_best_reg`（来源 `p26_statarb_ou_pca3_24h` + R0_DEF） | -0.446 | -0.535 | -13.86% | -0.864 | 28.5× | — | 不过线 |

**`K_STATARB` 不过线（0 / 6）**：六个候选都只在换手与两条相关性上过线（与 `REGIME_D` 的相关系数绝对值 0.046 ~ 0.081、与 `p23_ref_t3_dev` 0.004 ~ 0.083），5 年净夏普、近期净夏普、回撤与 0.15% 档四条全部不过；168h 残差均值回归在这个开发窗里费前损益为负（或约等于 0），条件联合运行 `p26_q3_statarb` / `p26_q3_full` 不跑、Q_v3 不挂统计套利腿。
