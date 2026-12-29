# Phase 31A 事前登记：《研究纲领 v3.0》并行侦察——现役 AI 收益来源归因、遗漏信息残差审计与四类独立新盈利机制零调参盲筛

> 登记时间：2026-12-29（开工前，先于任何业务代码、回放与统计）｜基线提交：`fd5bf35`（`origin/main`，Phase 29 `feat/p29-cross-market-orthogonal` @ `e897bae` 的 `--no-ff` 合并提交）
> ｜分支：`feat/p31a-alpha-attrib-and-new-pillars`｜工作树：独立 worktree `E:\E_workspace\trading_p31a`（与正在收尾的 Phase 30 主检出完全隔离）
> 登记依据：研发团队随任务下达的三份原件逐字入库——`docs/PHASE31A_TASK_SPEC.md`（v1.0 纯 CPU 并行侦察版）、`docs/phase31a_matrix.yaml`（版本 `1.0-cpu-parallel-scout`）、`docs/PHASE31A_README_GLM_PROMPT.md`。
> 本文件把任务书、参数矩阵、锁定公式、16 个探针、8 个候选常数与硬准入门槛 `K_NEW_PILLAR31A` 逐项抄录进仓库，并单列工程侧为落地而取的口径（K31A-*）；开工后只在文末「追加记录」里补记，不改写上面的登记项。

## 0. 并行隔离与红线

- **独立 worktree**：`git worktree add ../trading_p31a -b feat/p31a-alpha-attrib-and-new-pillars origin/main`（`origin/main = fd5bf35`，已含 Phase 29 `Q_v3`）；本会话一切编辑、运行、提交、推送只在 `E:\E_workspace\trading_p31a` 内。
- **100% 纯 CPU、≤ 4 线程**：所有 Python / pytest 命令带 `CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`。
- **只读共享面板、写入严格隔离**：`--outputs-root` 指向主仓 `E:\E_workspace\trading\outputs` 只读既有面板与 `p23_*` / `p28_*` 预测；新产物只写 `<outputs-root>/p31a_*`，严禁写入 `p30_*` 或 `_gate1/p30.json`。
- **100% 增量文件**：只新增 `src/alpha_lab/`、`scripts/run_phase31a_*.py`、`scripts/compare_phase31a.py`、`configs/alpha_lab/`、`reports/alpha_lab/`、`tests/test_phase31a_*.py`、`docs/PHASE31A_*`；**不修改任何既有 `src/*`、`tests/*`、`AGENTS.md`、`PROGRESS.md`**。
- **AST 隔离**：`src/alpha_lab/` 绝不导入 `src.data_ext`、`src.paper`，源码中不出现 `basis_ls` / `stat_arb` / `macro_timing` 字样；`src/alpha_lab/pillars_*.py` 不导入 `src.indep_ai`。
- **封存红线**：封存盲测集（`2026-06-01+`）与前瞻封存区（`2026-12-01+`）100% 零字节读取；所有面板加载断言 `max(timestamp) < 2026-06-01`。零外网下载。零调参，每个新支柱候选只跑一次。

## 1. 统一窗口与参照

- 开发验证窗：`2021-03-01 00:00 ~ 2026-05-31 23:00 UTC`（**1,918 天**，46,032 小时）；早期段 `2021-03-01 ~ 2023-11-30`，近期段 `2023-12-01 ~ 2026-05-31`。
- 只读面板：`outputs/p13a_dev_panels/panel`（667 合约，2020-01 ~ 2026-05）、`outputs/p13a_dev_panels/aux_panel`、`outputs/p25_dev_carry_5y_panels/panel`（5 年，2020-07 ~ 2026-05）、`outputs/p25_dev_carry_5y_panels/metrics_panel`、`outputs/p23_dev_batch2_panel/{market_1h,per_symbol_1h}.parquet`、`outputs/p29_dev_batch3_panel/macro_1h.parquet`。
- 相关性参照（均为基准 `0.0800%` 档日收益，2021-03-01 ~ 2026-05-31，1,918 天）：
  - `p29_q3_best_5y`：`reports/joint/p29_q3_best_5y/summary.json` 的 `groups.<g>.levels["0.0800%"].daily.{dates,returns}`（三个集成组）；
  - `REGIME_D`：`reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json` 的 `groups.<g>.levels["0.0800%"].{daily_dates,daily_returns}`；
  - `p26_t3_5y`：`reports/portfolio/p26_t3_5y/summary.json` 登记 + `outputs/p26_t3_5y/daily_nav.csv` 的 `portfolio_0.0008` 列（日净值转日收益，首日前值 1.0）。

## 2. Track 1 · AI 收益来源归因与 16 探针残差审计

### 2.1 审计对象（只读已落盘组级预测 / 账本，基准 0.08% 档，三个集成组取中位）

| 代号 | 运行 / 格 | 预测目录 | 账本 |
|---|---|---|---|
| `LGBM_28` | `p23_lgbm_base_v2` | `outputs/p23_lgbm_base_v2/predictions_g{1,2,3}.parquet` | `ledger_base_g*` / `fills_base_g*` |
| `MLP_28` | `p23_mlp_base_v2` | `outputs/p23_mlp_base_v2/predictions_g{1,2,3}.parquet` | 同上 |
| `BL_28_R1` | `p23_blend_base_v2_r1` | `outputs/p23_blend_base_v2_r1/predictions_g{1,2,3}.parquet` | 同上 |
| `REGIME_D` | `p23_blend_best_regime_d` | `outputs/p23_blend_base_v2_r1/predictions_g{1,2,3}.parquet` | `outputs/p23_cells/p23_blend_best_regime_d/ledger_g{1,2,3}.csv` |
| `MH_7030` | `p28_mh_24_168_7030` | `outputs/p28_mh_24_168_7030/predictions_g{1,2,3}.parquet` | `outputs/p28_mh_cells/p28_mh_24_168_7030/ledger_g{1,2,3}.csv` |

另支持 `--extra-run <run_id>`（如 Phase 30 落地后的 `p30_mlp_film_ctx`）作 1 分钟补扫。

### 2.2 解剖 A：盈利行为与交易账本拆解（`BL_28_R1`、`REGIME_D`、`MH_7030`；三集成组取中位）

1. **多空腿拆解**：逐笔成交按平仓了结的已实现价差 PnL 归到多 / 空腿（开仓方向判定：qty_delta > 0 为多腿买入、< 0 为空腿卖出；逐币 FIFO 或平均成本同引擎口径——账本按平均成本法 `_apply_fill`），拆出多头 / 空头的已实现价差 PnL、资金费净额、手续费、净 PnL、占比、胜率（逐币净损益 > 0 占比）与盈亏比（盈利合计 / 亏损绝对值合计）；逐小时按持仓符号把该小时 `price_pnl` / `funding_pnl` / `fees` 归腿（与引擎账本完全一致）。加总恒等式：多腿净 PnL + 空腿净 PnL ≡ 账本总净损益（`price_pnl + funding_pnl − fees + unrealized_end`，期末未平仓按多头 / 空头符号归腿）。
2. **持仓生命周期收益曲线**：按单币连续同向持仓天数（持仓段内从建仓 / 反手日的第 1 天起计数，一天按 24h 计，`day = floor(已持有小时 / 24) + 1`）切片 `Day 1`（`[1,1]`）、`Day 2–3`（`[2,3]`）、`Day 4–7`（`[4,7]`）、`Day 8+`（`[8, 9999]`）：每段日均边际 PnL（该段小时净损益合计 ÷ 该段持仓小时数）、总净利占比、平均换手贡献（该段成交名义 ÷ 全部成交名义）。逐小时净损益 = 该小时 `Δprice_pnl + Δfunding_pnl − Δfees`（含期末浮动归到最后一个持仓小时所属段？工程口径 K31A-2：用逐币累计 PnL 的快照差 —— 每小时该币 `realized + funding − fees + qty×(last_price−avg_cost)` 的逐小时差分，逐币加总 = 总权益变化；持仓段之外的平仓小时把该小时已实现损益 + 费用归到平仓该币当时持有的段）。
3. **市值 / 流动性层级归因**：按当月 Top-20 交易池的因果 30D ADV 排名（每月初用 `month_start − 1h` 之前 720 小时成交额 / 720 × 24；与 `src.indep_ai.universe` 同一口径由本包独立实现）分 Tier 1（Rank 1–5）、Tier 2（Rank 6–12）、Tier 3（Rank 13–20）：各层平均名义敞口占比（每小时 Σ|qty×close| ÷ 总毛名义）、多空净利贡献、总净利占比。
4. **市场状态归因**：按当日（UTC 日）BTC 24h 收益（当日 23:00 收盘 / 前日 23:00 收盘 − 1）与全池广度（Top-20 当月池成员当日上涨占比）划 6 个状态：`大涨日`（BTC > +2.5%）、`温和上涨`（+1% ~ +2.5%）、`横盘震荡`（|BTC| ≤ 1%）、`温和下跌`（−2.5% ~ −1%）、`暴跌日`（BTC < −2.5%）、以及重叠单列的 `V型逼空反转日`（前 7 日 BTC 累计 < −5% 且当日 Top-20 上涨占比 ≥ 75%）。报告各状态天数、日均收益（bps，组合日收益均值）、累计 PnL 贡献（该状态日收益复利累计 − 1 或日收益求和 × 份额，口径 K31A-4：报告日收益求和（算术贡献）与按状态划分的累计复利两种，主表给日收益求和与占总收益份额）。

### 2.3 解剖 B：28 维 5 大行为族归因

行为族与列（与 `TABLE_FEATURES` 28 列互斥且穷尽）：

| 族 | 列 |
|---|---|
| `F_MOM_REV` | `ret_4h`, `ret_12h`, `ret_24h`, `ret_72h`, `ret_168h`, `pos_in_168h` |
| `F_VOL_RANGE` | `vol_12h`, `vol_24h`, `vol_72h`, `vol_168h`, `mom_vol_24h`, `mom_vol_72h`, `mom_vol_168h`, `hl_mean_12h`, `hl_mean_24h`, `hl_mean_168h` |
| `F_FUNDING` | `fund_sum_24h`, `fund_sum_72h`, `fund_sum_168h`, `fund_last_nonzero` |
| `F_VOLUME` | `qvol_rel_4h`, `qvol_rel_24h`, `qvol_rel_24h_std` |
| `F_ORDERFLOW` | `taker_imb_4h`, `taker_imb_12h`, `taker_imb_24h`, `taker_imb_72h`, `taker_imb_168h` |

- 特征表按 `p13a_dev_panels/panel` 用与 `src.indep_ai.dataset.window_features` 相同的定义独立重算（`[t−168h, t−1h]` 窗口、有效槽位尾部统计），只取 UTC 00:00 的决策时点与预测行对齐（每 4H 输出的预测取 00:00 那行）。
- 对 `p23_lgbm_base_v2`、`p23_mlp_base_v2`、`BL_28_R1`、`MH_7030` 的样本外横截面去均值预测 $\hat{s}_{i,t}$：
  1. **信号成分解释度**：28 个单特征与 5 个行为族（族因子 = 族内列截面去均值后按列标准化再等权平均）对 $\hat{s}_{i,t}$ 的逐截面 Spearman 均值（带方向）与全期 / 早期 / 近期增量 $R^2$（Drop-one-group $\Delta R^2$：去掉某族后岭回归（$λ=10^{-2}$）解释度的下降）；
  2. **线性暴露 PnL vs 非线性交互 PnL 拆解**：每个决策日把实际持仓权重 $w_{i,t}$（由逐小时账本重建的 UTC 00:00 盯市权重 $q_{i,t} \times close_{i,t} / E_t$，或预测行对齐的权重重建；口径 K31A-6：用账本的逐币持仓快照重建）对 5 个行为族截面标准化因子做岭回归投影（$λ=10^{-2}$，无截距，权重已截面去均值），得 $\hat{w} = \sum_g \beta_g f_g$；逐日把持仓收益按 $w$ 的投影拆成五族各自驱动的税前 PnL（$\sum_i \hat{w}_{g,i} \cdot y^{\text{res}}_{i,t}$ 或真实逐小时税前损益，口径 K31A-6：以该日预测标签的截面对齐收益 $y^{\text{res}}_{i,t}$ 计）与残差 $\sum_i (w_i - \hat{w}_i) y^{\text{res}}_{i,t}$ 为纯非线性 / 交叉交互 PnL；报各族的线性暴露 PnL 占比、剩余非线性占比与 5 个族 $\beta$ 的均值符号（一眼看出模型是顺势还是反转、是不是靠资金费拥挤）。

### 2.4 解剖 C：16 探针遗漏信息残差扫描

**残差定义**（UTC 00:00 截面，双口径）：

1. **标准化残差** $e^{(z)}_{i,t} = z_t(y^{\text{res}}_{i,t}) - \rho^{\text{hist}}_t \cdot z_t(\hat{s}_{i,t})$：$y^{\text{res}}_{i,t}$ 为同时点池内截面去均值 24H 含资金费收益（`y_true` 减去同时点均值），$z_t$ 为同时点截面 Z-score（均值 0、标准差 1，至少 2 个成员）；$\rho^{\text{hist}}_t$ 为仅用严格早于 `t` 的已完成历史折（预测文件 `fold` 列 < 当前折，取已完成折的截面 Spearman 均值）的截面相关性均值，冷启动折（第 0 折）用 `0.10`。
2. **最惨 10% 错单日残差**：取 `BL_28_R1` 与 `REGIME_D` 各自 0.08% 档三组中位日收益最差 10%（`ceil(0.10 × 1918) = 192` 个交易日），对该 192 日子的残差专门报告探针 RankIC；另取两者交集 / 并集的说明（口径 K31A-8：分别报告，不合并）。

**16 个严格因果探针**（全部只用 `≤ t` 已闭合 K 线，`t` 为 UTC 00:00 决策时点，窗口 `[t − N, t − 1]`）：

| 族 | 探针 | 定义（窗口 `[t−N, t−1]`，`r_1h` 为相邻有效收盘对数收益） |
|---|---|---|
| G1 | `path_efficiency_24h` | `|ret_24h| / (Σ_{1..24}|r_1h| + 1e-8)`（`ret_24h` 与 28 维同源） |
| G1 | `path_upper_wick_24h` | `(max_high_24h − close_t) / (max_high_24h − min_low_24h + 1e-8)`，`close_t` 为 `t−1h` 收盘 |
| G1 | `path_lower_wick_24h` | `(close_t − min_low_24h) / (max_high_24h − min_low_24h + 1e-8)` |
| G1 | `path_skew_24h` | 过去 24 根有效 1H 对数收益的样本偏度（`n < 3` 或 σ = 0 记 NaN；有偏 `m3 / s^3` 或调整 Fisher-Pearson？口径 K31A-9：`√n(n−1)/(n−2) × Σ((r−r̄)/s)^3 / n` 的样本偏度） |
| G1 | `path_vol_accel_24h` | `log(clip(mean(qvol 最近 6H) / mean(qvol 前 18H), 0.1, 10.0))` |
| G2 | `xlag_btc_beta_resid_24h` | `ret_24h(i) − β_btc_168h(i) · ret_24h(BTC)` |
| G2 | `xlag_btc_lead4h_gap` | `β_btc_168h(i) · ret_4h(BTC) − ret_4h(i)` |
| G2 | `xlag_eth_lead4h_gap` | `β_eth_168h(i) · ret_4h(ETH) − ret_4h(i)` |
| G2 | `xlag_corr_btc_168h` | 过去 168H 个币与 BTC 1H 对数收益的 Pearson 相关 |
| G3 | `oi_chg_24h` | 过去 24H OI 变化率 `oi[t−1] / oi[t−25] − 1` 截断 `±0.50`（`aux_panel` 的 `m5_oi_close`，小时末快照） |
| G3 | `oi_chg_168h` | 过去 168H OI 变化率截断 `±1.00` |
| G3 | `oi_price_div_24h` | `sign(ret_24h) · oi_chg_24h` |
| G3 | `ls_top_pos_chg_24h` | 大户多空持仓比 24H 变化 `m5_top_ls_pos_close[t−1]/m5_top_ls_pos_close[t−25] − 1`，截断 `±0.50` |
| G4 | `basis_24h_mean` | 过去 24H 永续−指数基差均值（`aux_panel.premium_close`），截断 `±0.05` |
| G4 | `basis_72h_z` | 过去 72H 基差的滚动 Z-score（`(prem_t − mean72) / std72`），截断 `±5.0` |
| G4 | `beta_x_dvol_chg_24h` | `β_btc_168h(i) · btc_dvol_chg_24h`（`p23_dev_batch2_panel/market_1h.parquet` 的 `btc_dvol_chg_24h`，取 `t − 1h` 已闭合值） |

其中 `β_btc_168h` / `β_eth_168h` 为过去 168H 个币对 BTC / ETH 的 1H 对数收益滚动 OLS 斜率（截断 `[0.2, 2.5]`，至少 152 个有效共同收益），`ret_kh` 与 28 维 `ret_kh` 同一定义。

**每个探针报告**：全期 / 早期 / 近期覆盖率；对原始 24H 残差收益 $y^{\text{res}}$ 的全期 / 早期 / 近期 RankIC、ICIR（`mean/std`，逐日为截面 Spearman）与 t-stat（ICIR × √n）；对 `BL_28_R1` 与 `MH_7030` 标准化残差 $e^{(z)}$ 的全期 / 早期 / 近期 RankIC、ICIR、t-stat、双时代符号一致（早期与近期 RankIC 同号）；对最惨 10% 错单日残差的 RankIC；与 `BL_28_R1` 预测的截面 Spearman 均值 `|ρ|`（逐日截面相关后取均值再取绝对值？口径 K31A-10：逐日截面 Spearman 的均值，记 `mean_rho` 与 `|mean_rho|`）。

**Phase 31B 架构决策矩阵**：按 G1 / G2 / G3 / G4 汇总：族内最强探针 `|ICIR|`（对 `BL_28_R1` 残差）、早期 / 近期符号一致率（族内同号探针数 / 有值探针数）、最惨 10% 错单日最佳 RankIC、与 `BL_28_R1` 预测 `|ρ|`；按最强探针 `|ICIR|` 排序并输出「遗漏最大的真信息在哪一族」的机械排位。

## 3. Track 2 · 四类新独立盈利机制 × 8 候选 5 年零调参盲筛

### 3.1 统一回测底座（`src/alpha_lab/pillars_engine.py`）

- 窗口 `2021-03-01 00:00 ~ 2026-05-31 23:00 UTC`（1,918 天，46,032 小时）；只读 `outputs/p25_dev_carry_5y_panels/panel`（2020-07-01 起）及 Batch 2 / Batch 3 面板，断言 `max(timestamp) < 2026-06-01`。
- 账本模型与既有纯规则子包同一口径（分支隔离独立实现）：
  - 逐小时事件顺序：0. 月初刷新币池 → 1. 决策点（按策略的时钟小时）→ 2. 开盘成交（缺线顺延，连续 24H 缺线按最后有效 close 强平并计 Taker）→ 3. 资金费结算（结算小时结束时仍持仓：`funding_pnl = −qty × close_t × funding_rate_t`）→ 4. 盯市与缺线保护 → 5. 记一行账本；
  - 初始权益 1.0；目标名义 = 目标权重 × 决策权益；成交价 = 该小时 `open`（缺线合约顺延至下一根有效 `open`，仍按原目标名义）；成交名义 = 数量变动 × 成交价，计单边费用；
  - 5 档成本：四档 Taker `0.05% / 0.08% / 0.10% / 0.15%`（基准 0.08%）+ `maker` 档（1H 触价回退：买入 `low < open` 严格击穿按 `open` + 0.03% 成交，否则按该小时 `close` + 0.08% Taker 回退；卖出 `high > open` 同理；缺线强平一律 Taker；四档 Taker 不受影响）；
  - 账务恒等式：`E_end − E0 = Σ price_pnl + Σ funding_pnl − Σ fees + unrealized_end`，每条账本误差 `≤ 1e-13`（超出即报错）；
  - 6 相位敏感性：基准档在 6 个 UTC 时点（0 / 4 / 8 / 12 / 16 / 20，或日频策略 0 / 2 / 4 / 6 / 8 / 10 按同一小时轴平移信号重算；口径 K31A-14：接受任意 1H 小时轴的 6 个等距相位，信号按相位重算，判定只用相位 0）。
- 绩效：日权益 = 每日 23:00 权益；日收益首日前值 1.0；年化 / 夏普 / 最大回撤 / 卡玛 / 胜率走 `src.judge.metrics.performance_metrics(returns, 365)`；分段指标（早期 / 近期）按段起点重新基化；年化单边换手 = `Σ traded / E0 / years`（years = n_days / 365）；账本另报 Maker 成交率与回退统计。

### 3.2 八个锁定候选（`configs/alpha_lab/p31a_*.yaml`，每场只跑一次）

**N1 · 领涨-滞后扩散**（`clock_hours: 4`；月度 Top-20 剔除 BTC / ETH 后的 Rank 3–20 为候选池）
- 触发：刚闭合 4H 窗口 `|r_4h(BTC)| > 1.5 × σ_4h(BTC)`，`σ_4h` 为前 168H（42 根 4H 收益）的样本标准差（窗口 `[t−168h, t)` 的 4H 收益）。
- 信号：有效二线币（至少 152 个有效 1H 共同收益）的 168H 滚动 `β_i`（截断 `[0.2, 2.5]`）、`gap_i = β_i · r_4h(BTC) − r_4h(i)`；有效币 ≥ 8 才交易；按 `gap_i` 取 Top-3 / Bottom-3（按 4H 时钟 `t` 的 `[t−4h, t)` 已闭合 4H 收益）。
- 仓位：单币按 20D 实现波动率反比定仓（`w_i ∝ 1/σ_i20d`，权重归一化后多空各 50% 美元中性、总杠杆 ≤ 0.80、目标组合年化波动 10%：用 `target_vol_ann / σ_port` 缩放，`σ_port` 用前 20 个已闭合日收益估计，至少 15 天，缩放截断 `[0.25, 1.00]` 口径 K31A-15；单币基础权重 `min(0.80/6, target/sqrt(365)/(σ_day×sqrt(6)))` 与 AI 线同构？口径 K31A-15 锁定为：每腿基础权重 = `target_vol_ann / sqrt(365) / (σ_day_i × sqrt(N_eff))`，`N_eff = 6`，`σ_day_i = clip(前 20D 已实现日波动, 0.01, 0.30)`，组合总杠杆 ≤ `max_gross_leverage`，另乘组合级因果波动缩放 `clip(target / (σ_port × sqrt(365)), 0.25, 1.00)`，不足 15 天取 1.0）。
- 持有：固定 8H（2 根 4H K 线）到期平仓（`open` 到期平）；中途再次触发刷新（重新选币并重置到期时间）；无新触发但持仓未到期保持；到期后的下一个 4H 时钟若再触发重新建仓。
- 方向：`p31a_n1_leadlag_catchup` 做多 `gap_i` 最高 Top-3 + 做空 Bottom-3；`p31a_n1_leadlag_overreact` 相反。

**N2 · 8H 资金费结算微结构**（月度 Top-20；结算小时 UTC 0 / 8 / 16）
- `p31a_n2_settle_post_rev`：在 `T_settle` 结算小时结束瞬间，筛选 `|funding_rate(T_settle)| ≥ 0.0005` 的极端合约（最多取极端正费率 Top-3 与极端负费率 Top-3）：极端正费率（多头付息、空头拥挤）→ 做多；极端负费率 → 做空。于 `T_settle + 1h` 开盘建仓，固定持有 4H 至 `T_settle + 5h` 开盘平仓（不跨结算点：结算在 0/8/16，`T+1` 到 `T+5` 在 1..5、9..13、17..21，不跨 8/16/0）。定仓同 N1 波动反比单币基础权重 + 组合缩放，总杠杆 ≤ 0.80、目标波动 10%。
- `p31a_n2_settle_pre_drift`：在 `T_settle − 4h` 仅用已闭合的过去 24H（`[T−28h, T−4h]` 内已闭合的 8H 结算小时）资金费均值 `f_prev`（与溢价同号确认——口径 K31A-16：`sign(f_prev) == sign(premium_close[t−1])` 时才入池；无溢价数据时只看 `f_prev`），筛 `|f_prev| ≥ 0.0004` 极端币（正 / 负各 Top-3），做空极端正费率 / 做多极端负费率，于 `T_settle` 开盘前平仓（持有 3H：`T_settle − 4h` 开盘建仓，`T_settle − 1h` 开盘平仓，不跨结算点）。
- **严格因果铁律**：`T_settle` 的结算费率在 `T_settle` 小时结束时才公布，`pre_drift` 绝不读取 `T_settle` 或之后的费率；`post_rev` 只在 `T_settle + 1h` 才读 `T_settle` 的已公布费率。单测篡改 `≥ T_settle`（对 pre）与 `≥ T_settle+1h`（对 post）检验零变化。

**N3 · 波动率压缩突破 / 隐波风险溢价**（BTC、ETH 永续，日频 00:00 UTC 决策）
- `p31a_n3_vol_squeeze_bo`：7D 实现波动率（过去 7 个 UTC 日已闭合日对数收益的样本标准差 × √365，或 168 根 1H？口径 K31A-17：用 7 个已闭合 UTC 日线收盘对数收益的样本标准差 × √365）在 365D 因果滚动窗（严格早于当日，至少 90 个有效值）内的经验分位 `≤ 0.25`；且当日收盘（`t−1h` 23:00 close）突破过去 20D 最高 / 最低收盘价（`close > max(close[t−20d..t−1d])` 做多；`< min` 做空）；入场后 `2.5 × ATR_20d` 追踪止损（持仓期间最高 / 最低收盘回撤超过）或反向突破（收盘穿回相反方向 20D 通道）平仓；双币等风险（波动率反比）定仓，单币上限 `0.50×`、目标组合波动 12%，总杠杆上限 1.00。
- `p31a_n3_iv_rv_prem`：读 `p23_dev_batch2_panel/market_1h.parquet` 的 `btc_iv_rv_spread`（Deribit DVOL − 7D 实现波动，小时值取 `t−1h`）的 365D 因果滚动分位 `p_ivr`（严格早于当日）；`p_ivr ≥ 0.60` 且 `close > MA_30d` → 满额做多 BTC / ETH 等波组合（目标波动 12%）；`0.30 ≤ p_ivr < 0.60` → 半仓 `0.5×`；`p_ivr < 0.30` → 空仓 `0.0×`；滞后带宽 `±0.05` 防抖（上穿 0.60 + 0.05 才切满仓、下穿 0.30 − 0.05 才切空仓；口径 K31A-18：状态机：`p_ivr ≥ full_min + band` → 满、`p_ivr < flat_max − band` → 0、否则保持上一状态，中间 0.30..0.60 若由 0 上穿 0.30 + band 进半仓、由满下穿 0.60 − band 进半仓）。多头组合（只做多）单币权重 = `min(0.50, (target/sqrt(365))/(σ_day_i × sqrt(2))) × 状态乘数`（目标 12%、N_eff=2、单币上限 0.50），总杠杆 ≤ 1.00。

**N4 · BTC vs 山寨篮子跨层级轮动**（Beta-Neutral，日频 00:00 UTC）
- 每月初构建等权山寨篮子 `ALT`：当月成熟 Top-11 剔除 BTC 的 10 只（`alt_basket_n: 10`，取当月池 ADV 排名前 11 中剔除 BTC 后的 10 只；每日篮子收益 = 成员等权日收益，成员月内不变）。
- 每日用过去 30D 日收益滚动 β：`β_t = clip(Cov(r_ALT, r_BTC)/Var(r_BTC), 0.50, 2.00)`（至少 15 个共同日）；构建对冲组合：做多 1 单位 ALT 同时做空 β_t 单位 BTC（或反之），按该对冲价差过去 30D 日收益波动率定仓至目标年化波动 12%（总名义杠杆上限 1.50×；口径 K31A-19：对冲价差日收益 `r_spread = r_ALT − β_t × r_BTC`（β 用截至 t−1 的 30D 估计）；组合日波动 σ_spread × √365、缩放因子 `min(max_gross_leverage / (1 + β), clip(target/(σ_spread×√365), 0.25, 1.00) × ... )`——锁定为：先算 `scale = clip(target_vol_ann / (σ_spread × √365), 0.25, 1.00)`，腿权重 `w_ALT = ±scale`、`w_BTC = ∓β_t × scale`，若 `|w_ALT| + |w_BTC| > max_gross_leverage` 再等比缩到上限）。
- `p31a_n4_btc_alt_dvol`：`C_t = 0.5 × pct_365d(eth_btc_dvol_spread) + 0.5 × pct_365d(alt_fund_7d − btc_fund_7d)`（`eth_btc_dvol_spread` 来自 `p29_dev_batch3_panel/macro_1h.parquet`，取 `t−1h` 已闭合值；`alt_fund_7d` = 篮子成员过去 7D 有效资金费之和的均值、`btc_fund_7d` 同法；两类百分位均 365D 严格先前；分位缺失该半项记 0.5 或整体 NaN 则保持上一状态，口径 K31A-20：任一缺失 → `C_t = NaN`，持有原状态）；`C_t ≥ 0.65` → 做多 BTC / 做空 ALT 篮子（持有至 `C_t < 0.50` 退出）；`C_t ≤ 0.35` → 做多 ALT / 做空 BTC（持有至 `C_t > 0.50` 退出）。
- `p31a_n4_btc_alt_mom`：`S_t = Σ_{21d}(r_ALT − β_t × r_BTC) / (σ_spread30d × √21)`（β_t 用截至 t−1 的 30D 滚动估计，逐日或固定？口径 K31A-21：逐日用当日 `β_t` 算价差，σ 用过去 30D 价差日收益标准差）；`S_t ≥ +0.50` → 做多 ALT / 做空 BTC（`S_t < 0.0` 退出）；`S_t ≤ −0.50` → 做多 BTC / 做空 ALT（`S_t > 0.0` 退出）。

### 3.3 硬准入门槛 `K_NEW_PILLAR31A`（机械判定，写入 `trigger.{json,md}`）

1. 5 年全期（1,918 天）基准 0.08% 档净夏普 `≥ 0.85`；0.15% 压力档 `≥ 0.65`；1H 触价 Maker `≥ 0.90`；
2. 双时代全正：早期段 `0.08% ≥ 0.50` 且近期段 `0.08% ≥ 0.70`；
3. 5 年日线最大回撤 `≤ 18.0%`（`max_drawdown >= -0.18`）；年化单边换手 `≤ 60.0×`；
4. 严格机制正交：5 年逐日收益对 `p29_q3_best_5y`、`REGIME_D`、`p26_t3_5y` 的 `|ρ|` 全部 `≤ 0.25`（口径 K31A-22：对三组参照各自三集成组配对相关取中位、再取 |·|；`p26_t3_5y` 单序列；三条都取基准 0.08% 档）；
5. 工程底线：恒等式误差 `≤ 1e-13`、未来篡改零变化、最晚日期 `≤ 2026-05-31`。

`trigger.json` 逐候选给出各 check 的值 / 阈值 / 通过，算 `n_passed` / `passed`，`New_pillar_best` = 全部通过者里基准档净夏普最高者（同分取登记顺序靠前）。

## 4. 工程口径（K31A-*）

| 编号 | 口径 |
|---|---|
| K31A-1 | 本轮所有路径通过 `--outputs-root` 传入；新产物（若有）只写 `<outputs-root>/p31a_*`；正式落盘报告在 `reports/alpha_lab/`，不写 `outputs/` 亦可（纯只读回测）。 |
| K31A-2 | 生命周期归因的逐小时净损益：逐币每小时 `equity_mark = realized + funding − fees + qty×(last_price − avg_cost)`（按逐小时账本重建持仓状态），逐币逐小时差分加总 = 总权益小时变化；每小时的盈亏归到该币当时持仓段（跨段的小时按平仓前一段归属；开仓小时归新段；无持仓小时记空仓不入表）。 |
| K31A-3 | 由逐小时账本 / 成交重建逐币持仓：成交在小时 `time` 的 `open` 成交，数量累加 `qty_delta`；按 `price` 更新平均成本（与引擎 `_apply_fill` 相同的平均成本法：同向加仓加权、减仓只了结减仓部分、反手全了结）；盯市用该小时 `close`（缺线沿用最后有效 close）。验证重建的逐币权益差与账本权益一致到 1e-9。 |
| K31A-4 | 市场状态归因：组合日收益 = 当日 23:00 权益 / 前日 23:00 权益 − 1（首日前值 1.0）；状态由当日 BTC 24h 收益（当日 23:00 / 前日 23:00 − 1，BTC 日线取自 p13a 面板；当日或前日缺线记 NaN 不归入五状态）与当日 Top-20 上涨占比（当日 23:00 对前日 23:00 的池成员涨跌占比，仅 V 型日需要）；V 型日：`前 7 日 BTC 累计收益 < −5%` 且 `当日 Top-20 上涨占比 ≥ 75%`。各状态报告天数、日均收益（bps）、累计贡献 = 该状态日收益之和 × 10000 bps 与占全部日收益之和的比例。 |
| K31A-5 | 28 维特征重算与 `src.indep_ai.dataset.window_features` 同一定义（窗口 `[t−168h, t−1h]`、有效槽位、ddof=1、`mom_eps=1e-6`、`pos_eps=1e-8`、`qvol_rel` 是窗口均值对数成交额的超额）；`src/alpha_lab/` 不 import `src.indep_ai`，独立实现；单测（`tests/test_phase31a_attrib.py`，测试文件允许 import `src.indep_ai`）用合成数据逐列对照 `window_features` 最大绝对差 ≤ 1e-12。 |
| K31A-6 | 行为族投影：作用在 $w_{i,t}$ 与 5 个族因子（族内列先做截面去均值 + 截面标准差（ddof=0）标准化再等权平均，缺失列记 0 并重归一有效列数）上；岭回归 $λ=10^{-2}$ 无截距；PnL 拆解用同时点的 $y^{\text{res}}_{i,t}$（`y_true` 截面去均值）与 $w_{i,t}$（UTC 00:00 账本重建的盯市权重；权重与预测对齐的 00:00 截面只含当时池内有预测行的币，按同一批币对齐）。 |
| K31A-7 | 标准化残差 $\rho^{\text{hist}}_t$：对每个折 k（`fold` 列），用 `fold < k` 的已完成折全部日截面 Spearman（预测 $\hat{s}$ 对 $y^{\text{res}}$ 的逐日 Spearman）的均值——严格早于当前折的日期；第 0 折用 0.10；折内有预测行的每一天用同一 $\rho^{\text{hist}}_k$。 |
| K31A-8 | 最惨 10% 错单日：对 `BL_28_R1` 与 `REGIME_D` 各取 0.08% 档三组日收益的中位数序列，最差 `n = max(1, ceil(0.10 × 1918)) = 192` 天（按日收益升序取前 192，去重）；分别对两个目标集合报告探针的横截面 RankIC 均值。 |
| K31A-9 | `path_skew_24h`：24 个 1H 对数收益（`[t−24h, t−1h]` 内相邻有效收盘）的样本偏度，要求 ≥ 23 个有效收益；公式 `n/((n−1)(n−2)) Σ((r−r̄)/s)^3`（s 为 ddof=1 样本标准差）；σ = 0 记 NaN。 |
| K31A-10 | 探针与预测相关度：逐日截面 Spearman 的均值（`mean_rho`），主表报 `|mean_rho|`；另报逐日绝对值的均值 `mean_abs_rho`。 |
| K31A-11 | 探针 ICIR = 逐日截面 RankIC 序列的 `mean/std(ddof=1)`，t-stat = `ICIR × sqrt(n)`（与 `src.judge.metrics.ic_summary` 同式）；至少 20 个有效日才报值，否则记 None。 |
| K31A-12 | 双时代符号一致：早期（`2021-03-01 ~ 2023-11-30`）与近期（`2023-12-01 ~ 2026-05-31`）的 RankIC 均非 NaN 且同号。 |
| K31A-13 | 新支柱引擎的 `--outputs-root` 面板读取使用 `polars.scan_parquet` 按月分区、只读 `[start, end]` 窗口行；入口断言面板 `max(timestamp) < 2026-06-01`。 |
| K31A-14 | 6 相位敏感性（沿用阶段二十五口径 K25-4 对非日频策略的记法）：相位集合 `0 / 4 / 8 / 12 / 16 / 20` UTC。日频策略（N3 / N4）每个相位都重放：决策时点 = 每天该相位小时，信号只读截至该时点之前已闭合的 K 线（窗口右端 `t − 1h`）；4H 时钟（N1）的六个相位都是 4H 整点边界（`p mod 4 == 0`），按该相位网格重放一遍，六个相位如实记相同值；8H 结算事件（N2）的事件时钟固定在 `0 / 8 / 16`，相位表相位 0 记主档、其余五个记 `not_applicable`（不造伪值）。判定只用相位 0。 |
| K31A-15 | N1 / N2 定仓：单币基础权重 `w_base_i = target_vol_ann / sqrt(365) / (σ_day_i × sqrt(N_eff))`（`N_eff = 6`），`σ_day_i = clip(过去 24h 已实现 1H 对数收益波动 × √24, 0.01, 0.30)`；多空两侧各自权重归一化后缩到相同总权重（多空等权、美元中性），总杠杆 ≤ `max_gross_leverage`，再乘组合级因果波动缩放 `s_vol = clip(target_vol_ann / (σ_port × √365), 0.25, 1.00)`（σ_port 为策略自身前 20 个已闭合日收益的样本标准差 × √365，至少 15 天，否则 1.0）。 |
| K31A-16 | N2 pre_drift 的 `f_prev`：窗口 `[T − 28h, T − 4h]` 内最近三个已发生的 8H 结算小时（`T−24h`、`T−16h`、`T−8h`）的有效 `funding_rate` 之和 ÷ 3（即 8H 结算费率均值）；`sign(f_prev) == sign(premium_close[t−1])` 时才入池。 |
| K31A-17 | N3 squeeze 的 7D RV：过去 7 个已闭合 UTC 日（`t−7d ~ t−1d` 的 8 个日收盘点）对数日收益的样本标准差 × √365；20D 最高 / 最低收盘 = 过去 20 个已闭合日（`t−20d ~ t−1d`）的日收盘最高 / 最低；ATR_20d = 过去 20 个完整已闭合 UTC 自然日的真实波幅 `max(high−low, |high−前收|, |low−前收|)` 的均值；日线由 1H K 线按日聚合（当日 23:00 那根有效才算已闭合），前收是前一个闭合日的日收盘。 |
| K31A-18 | N3 iv_rv 状态机：初始空仓；`p_ivr ≥ 0.65`（0.60 + 0.05）且 `close > MA_30d` → 满仓（`close ≤ MA_30d` 时满仓降到半仓）；`p_ivr ≤ 0.25`（0.30 − 0.05）→ 空仓；半仓在 `p_ivr ≥ 0.65` 且 `close > MA_30d` 时进满仓、`≤ 0.25` 清仓；其余情况维持原状态（`0.30..0.60` 中间带不切换状态）；满额 = 等波多头组合（`target_vol_ann = 0.12`，`N_eff = 2`，单币上限 0.50），半仓乘 0.5。 |
| K31A-19 | N4 对冲定仓：`scale = clip(target_vol_ann / (σ_spread_30d × √365), 0.25, 1.00)`（σ_spread 为过去 30 个已闭合日价差收益 `r_ALT − β_t×r_BTC` 的样本标准差 × √365，至少 15 天；β_t 用截至 t−1 的 30D 日收益 OLS 估计，截断 [0.50, 2.00]）；腿权重 `w_ALT = ±scale`，`w_BTC = ∓β_t × scale`；总杠杆 > `max_gross_leverage` 时等比缩到上限；信号空仓时目标全 0。 |
| K31A-20 | N4 dvol 拥挤得分：`pct_365d` 与 `R0_DEF` 同式（本包独立实现：同一 UTC 决策小时(0)的日度序列上，第 d 天只看 `y[d−365:d]` 严格早于 d 的 365 个值，有限观测的 `(#小于 + 0.5×#等于)/n`，`n < 90` 记 NaN）；`eth_btc_dvol_spread` 取 `macro_1h.parquet` 在 `t−1h` 的已闭合值按日取样（每日 23:00 的值），`alt_fund_7d` / `btc_fund_7d` 取篮子成员 / BTC 过去 7 个已闭合日（168h）有效资金费之和；任一组成分位 NaN → `C_t = NaN`，维持上一状态。 |
| K31A-21 | N4 mom 的 `S_t = Σ_{k=1..21}(r_ALT,t−k − β_t × r_BTC,t−k) / (σ_spread_30d × √21)`，β_t 为截至 t−1 的 30D OLS 斜率（clip [0.50, 2.00]，对 21 个历史日统一用当日的 β_t），σ_spread_30d 为过去 30 个已闭合日用当日 β_t 算的价差收益样本标准差 × √365。 |
| K31A-22 | 正交性 `|ρ|`：候选基准 0.08% 档日收益序列对 `p29_q3_best_5y` / `REGIME_D` 各按集成组同代号配对逐日对齐后取 Pearson 相关绝对值、三组取中位数；对 `p26_t3_5y` 单序列（`daily_nav.csv` 的 `portfolio_0.0008` 列转日收益）取 Pearson 绝对值。参照缺失或日期向量不一致即报错。 |
| K31A-23 | 触发判定阈值：`K_NEW_PILLAR31A` 全部 11 项逐候选检查；`trigger.json` 记录 `thresholds`、`runs.<id>.checks.<key> = {value, op, threshold, passed}`、`n_passed`（0..11）、`passed`（全过）、`new_pillar_best`。 |
| K31A-24 | 报告 GFM：全部 `.md` 用 `assert_gfm_tables` 口径（表头 `|ρ|` 写 `\|ρ\|`、表前空行、表头分隔行格数一致）。 |
| K31A-25 | 单测：`tests/test_phase31a_attrib.py`（16 探针篡改 `≥ t` 零变化、账本拆解加总 = 总净利、封存断言）、`tests/test_phase31a_pillars.py`（8 策略篡改未来零变化、N2 时序边界、恒等式 ≤ 1e-13、触价 Maker）、`tests/test_phase31a_isolation.py`（src/alpha_lab AST 隔离双向、禁 data_ext / paper、GFM 表逐表、全部新 JSON ≤ 2026-05-31）。 |

## 5. 交付清单

1. `reports/alpha_lab/phase31a_scout/attrib.{json,md}`、`residuals.{json,md}`、`report.{json,md}`；
2. `reports/alpha_lab/phase31a_pillars/runs/<id>/summary.{json,md}`（8 场）与 `trigger.{json,md}`；
3. `src/alpha_lab/`（`__init__.py`、`attribution.py`、`residuals.py`、`pillars_engine.py`、`pillars_strategies.py`、`compare_p31a.py`）、`scripts/run_phase31a_attrib.py`、`scripts/run_phase31a_pillars.py`、`scripts/compare_phase31a.py`、`configs/alpha_lab/p31a_*.yaml`、`tests/test_phase31a_*.py`；
4. 快跑：`uv run pytest tests/test_phase31a_*.py tests/test_data_ext_isolation.py tests/test_phase9_indep_ai.py -q` 与 `ruff check src/alpha_lab scripts/run_phase31a_*.py scripts/compare_phase31a.py tests/test_phase31a_*.py`（零告警）；不跑全量回归、不合并 `main`。

## 追加记录

### 追加 1（2026-12-29 · 开工与执行记录）

- **环境**：独立 worktree `E:\E_workspace\trading_p31a`（分支 `feat/p31a-alpha-attrib-and-new-pillars`，起点 `origin/main = fd5bf35`）；所有命令带 `CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`；零 GPU、零外网下载；只读主仓 `outputs/` 下的 5 年面板与 `p23_*` / `p28_*` 历史预测，明细只写到 `outputs/p31a_pillars/`（8 场 × `ledger.parquet` + `fills.parquet`，合计 8.5 MB），未触碰 `p30_*` 与 `_gate1/p30.json`。
- **Step 1（Track 1，提交 `e316a36`）**：`src/alpha_lab/attribution.py`（独立重算 28 维特征与月度 Top-20 币池，与 `src.indep_ai` 锁定实现逐位一致——合成数据最大绝对差 0 / 0；账本从入库 fills 重建，与入库账本逐小时权益最大绝对差 ≤ 1.8e-14，恒等式误差 ≤ 4.6e-16，多空腿加总误差 ≤ 1.6e-15）、`src/alpha_lab/residuals.py`（16 个严格因果探针 + 标准化残差 + 最惨 10% 错单日 192 天）、`scripts/run_phase31a_attrib.py`、`tests/test_phase31a_attrib.py`（17 条）。落盘 `reports/alpha_lab/phase31a_scout/attrib.{json,md}`、`residuals.{json,md}`。关键结果：三个审计对象多空腿净利占比中位 多 24.6% / 空 75.4%（`BL_28_R1` 14.3% / 85.7%）；层级 Tier 1/2/3 中位 8.5% / 37.0% / 55.2%；`BL_28_R1` 线性暴露 PnL 58.9%、纯非线性 41.1%；16 探针中按残留 |ICIR| 排位第一为 G2 `xlag_corr_btc_168h`（|ICIR| 0.119，全期 RankIC +0.0343，早期 +0.0477 / 近期 +0.0194，符号一致 4/4，最惨 10% 错单日 BL_28_R1 −0.1619 / REGIME_D −0.1790，|ρ| 预测 0.502），其后 G4 `basis_72h_z` 0.093、G1 `path_lower_wick_24h` 0.060、G3 `oi_chg_168h` 0.059。
- **Step 2（Track 2，提交 `eeacd89`）**：`src/alpha_lab/pillars_engine.py`（逐小时账本、实际资金费、4 档 Taker + 1H 触价回退 Maker、缺线 24H 强平、恒等式断言 ≤ 1e-13、6 相位）、`src/alpha_lab/pillars_strategies.py`（N1–N4 八候选）、`scripts/run_phase31a_pillars.py`、`configs/alpha_lab/p31a_*.yaml`（8 份）、`tests/test_phase31a_pillars.py`（22 条：8 策略篡改未来零变化、N2 费率结算时序防泄漏、平均成本法、缺线 24H 强平、触价回退 Maker、6 相位、落盘复算）。8 场各只跑一次（墙钟合计约 306 秒），全部通过恒等式断言（最大误差 6.647e-15）；**`K_NEW_PILLAR31A` 0 / 8 通过、`New_pillar_best = None`**。逐候选基准档 0.08% 净夏普 / 单边换手 / 通过项数：`p31a_n1_leadlag_catchup` −2.768 / 79.0× / 4，`p31a_n1_leadlag_overreact` −2.003 / 85.8× / 4，`p31a_n2_settle_post_rev` −1.358 / 53.9× / 5，`p31a_n2_settle_pre_drift` −1.636 / 66.5× / 4，`p31a_n3_vol_squeeze_bo` 0.129 / 5.9× / 4，`p31a_n3_iv_rv_prem` 0.730 / 5.6× / 6（近期 1.015、早期 0.462、最大回撤 −19.2%、|ρ| 对 T3_5y 0.274 超过 0.25 门槛），`p31a_n4_btc_alt_dvol` −0.496 / 13.8× / 5，`p31a_n4_btc_alt_mom` 0.284 / 36.6× / 5。八场的严格机制正交性均成立（对 `p29_q3_best_5y` 与 `REGIME_D` 的三组中位 |ρ| 均 ≤ 0.181），但无一候选在收益 / 回撤 / 换手 / 相关性上同时达标。
- **Track 2 工程口径（K31A-15 的落地注记，已与研发团队口径对齐：登记见 `docs/PHASE31A_REGISTER.md` 第 3.2 节 N2 与 K31A-15）**：`_side_neutral` 在两侧都有腿时把两侧总权重归一化到相同（美元中性），只有单侧极端合约时保留该侧权重（总杠杆仍受 `max_gross_leverage` 约束）——5 年 5,754 个结算小时里 N2 大多数事件只有单边极端费率，若严格要求双侧都有腿则 N2 几乎不交易；该口径在 `pillars_strategies.py` 与 `tests/test_phase31a_pillars.py` 的 N2 用例中固定，未作任何调参。
- **Step 3（Track 3，本追加所在提交）**：`src/alpha_lab/compare_p31a.py` + `scripts/compare_phase31a.py` → `reports/alpha_lab/phase31a_scout/report.{json,md}`（四节：① 解剖 A/B 摘要、② 16 探针残差审计与 Phase 31B 决策矩阵、③ 8 候选盲筛主表 + 逐集成组正交相关矩阵 + 未过线项、④ 封存零越界核验）；`tests/test_phase31a_isolation.py`（18 条：`src/alpha_lab` 单向 AST 隔离、`pillars_*` 不导入 `src.indep_ai`、源码无 `basis_ls` / `stat_arb` / `macro_timing` 字样、双向隔离（其他 `src/` 不提及 / 不导入 `alpha_lab`）、三个入口脚本依赖边界、全部 12 份新 `.md` 过 `assert_gfm_tables`、全部 12 份新 JSON 日期扫描最晚 ≤ 2026-05-31（除 `sealed_from` 元数据）、`report.json` 与上游一致且可由 `build_report` 逐字节复现）。
- **验证**：`CUDA_VISIBLE_DEVICES="" POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run pytest tests/test_phase31a_*.py tests/test_data_ext_isolation.py tests/test_phase9_indep_ai.py -q` → **159 passed, 29 skipped**（skip 为无 torch / catboost 与按封存红线不读的纯规则参照 / 阶段九入库产物）；`delay` 类慢用例另单独跑通（`tests/test_phase31a_isolation.py -m slow` 1 passed；`tests/test_phase9_indep_ai.py -k "indep_ai_names_no_other_branch_path..."` 7 passed）；`ruff check src/alpha_lab scripts/run_phase31a_*.py scripts/compare_phase31a.py tests/test_phase31a_*.py` 零告警。
- **红线**：封存盲测集（`2026-06-01+`）与实盘前瞻封存区（`2026-12-01+`）零字节读取；零外网下载；只新增文件，未改任何既有 `src/*`、`tests/*`、`AGENTS.md`、`PROGRESS.md`；**未合并 `main`**。
