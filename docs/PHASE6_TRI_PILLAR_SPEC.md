# PHASE6_TRI_PILLAR_SPEC.md — 阶段六：支柱 C（OI 爆仓出清与拥挤反转）+ 统一账户三支柱组合规格书

> **版本**：v1.0（锁定研究规格，2026-12-12）
> **基线提交**：`5dc2417`（阶段五验收通过，`464 passed`，锁定底座零改动）
> **硬纪律**：本规格书所有数据口径、特征公式、阈值常数、仓位与止损参数全部在跑样本外前锁定；**严禁看到 OOS 结果后调参重跑或追加实验**；跑完即收工并如实汇报。

---

## 1. 阶段六立项动机与核心假说

阶段五（`5dc2417`）在剔除 `MYX` 次新币幻觉后，清晰揭示了双支柱（成熟币 CTA + 期现套利 Carry）的结构性边界：

1. **成熟币 4H CTA（`C1`）真实夏普约 `0.67`**（回撤 `-14.53%`，2024/2025/2026 均正收益），单靠趋势跟随难以触及 Gate 3（净夏普 ≥ 1.5）；
2. **期现套利（`Y1`）在 2024 牛市表现极稳**（`+6.77%`，回撤 `-0.12%`，夏普 `5.58`，且 `P1` 全程保证金警戒 0 次、减半 0 次），但在 **2025–2026 低费率周期几乎空仓**（Top-15 7 日年化费率中位数从 `19.6% / 9.8%` 跌至 `3.4% / 2.4%`，2025 年 0 次入场）；
3. **破局路径（引入正交第三支柱：支柱 C）**：在 2025 震荡市与 2026 熊市中，趋势 CTA 容易被插针反复打止损、正费率 Carry 长期空仓，但加密衍生品市场最频繁发生的却是**杠杆多头连环爆仓出清后的急速均值回归（Liquidation Flush Reversal）**与**极端追多过热后的拥挤回调（Crowded Blow-Off Exhaustion）**。
4. **数据源选择（免费、无幸存者偏差、可全量复现）**：接入 Binance Vision 公开历史归档的 U 本位永续合约 **5 分钟 `metrics` 数据**（含 `sum_open_interest`、`sum_open_interest_value`、大户多空比、全账户多空比、主动买卖量比），下采样为严格因果的 **1H 面板 `data/metrics_panel/`**，在**统一账户共享保证金池**中与支柱 A（成熟币 CTA `C1`）及支柱 B（期现套利 `Y1`）组成**三支柱正交组合（`T1 / T2`）**。

---

## 2. 支柱 C 数据底座：Binance Vision 永续 `metrics` 1H 面板

### 2.1 数据来源与下载范围（防百万次请求爆炸）

- **官方归档路径**：
  `https://data.binance.vision/data/futures/um/daily/metrics/{RAW_SYMBOL}/{RAW_SYMBOL}-metrics-YYYY-MM-DD.zip`
  - 其中 `{RAW_SYMBOL}` 为去斜杠后缀的永续代码（如 `BTCUSDT`、`1000PEPEUSDT`）。
  - 注意：`metrics` 在 Binance Vision **仅有日度归档（daily）**，无月度归档。
- **因果候选币池裁剪（控制下载规模）**：
  - 全市场 671 个合约 × 1,491 天 ≈ 100 万次请求，工程上完全不必要且易触发限流。
  - 支柱 C 只交易**高流动性成熟主流币**。`scripts/build_metrics.py` 首先扫描本地已有的 `data/panel/`（2022-11 ~ 2026-11 共 49 个自然月），取每个月内 **30 日 ADV 排名前 30 且上市满 180 天**（或全期累计 ADV 前 60）的合约并集作为下载列表（预计约 **55 ~ 75 个合约**），时间范围覆盖 `2022-11-01 ~ 2026-11-30`（且自动跳过各合约上线前 / 下架后无数据的日期，利用 S3 前缀列举或 `data/panel/` 各合约的首末时间裁剪）。
  - 断点续传：写 `data/metrics_raw/metrics_status.json`，默认 8 并发（与 `configs/spot.yaml` 一致，防 SSL 限流），支持 `--proxy` 参数。

### 2.2 关键防泄露与 `2026-06-25` 时间戳变更处理（硬性要求）

Binance Vision 的 UM futures `metrics` CSV 包含以下列：
`create_time, symbol, sum_open_interest, sum_open_interest_value, count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio`

> **已知官方数据陷阱（必须显式防护）**：
> 根据 `binance/binance-public-data#491`，Binance 在 **2026-06-25** 静默更改了 `metrics` 的 `create_time` 语义（从 **区间结束时间 end-of-period** 改为 **区间开始时间 start-of-period**），导致跨日文件出现重复的 `00:00:00` 标签以及 5 分钟偏移。

**本规格书锁定以下严格防泄露下采样规则**（将 5m `metrics` 聚合为 1H 面板，每根 1H K 线的 `timestamp = H:00:00 UTC` 表示 `[H:00, H+1:00)` 小时）：

1. **去重**：按 `(symbol, create_time)` 去重（若同一 `create_time` 跨日重复出现，保留数值有效且靠后者，或排序后 `keep="last"`）。
2. **严格剔除整点上界（Anti-Leakage Window）**：
   - 对于目标小时 `H:00:00 UTC`，**只允许使用 `create_time` 严格落在 `[H:00:00, H:55:00]`（即 `minute <= 55` 且属于该小时 `H`）的 5m 样本**；**绝不使用 `(H+1):00:00` 的样本归入小时 `H`**。
   - 如此一来，无论 `create_time` 是区间开始还是区间结束，小时 `H` 聚合出的所有指标都在 `H+1:00:00` 决策时刻之前 **100% 已发生、零未来信息泄露**。
3. **聚合方式**：
   - `oi_contracts`（`sum_open_interest`，币本位持仓量，剔除价格涨跌干扰）：取 `[H:00, H:55]` 内**最后一个非空有效值**（`> 0`）。
   - `oi_value_usd`（`sum_open_interest_value`，U 本位持仓名义价值）：取 `[H:00, H:55]` 内**最后一个非空有效值**（`> 0`）。
   - `top_ls_acc_ratio`（`count_toptrader_long_short_ratio`）：最后一个非空有效值。
   - `top_ls_pos_ratio`（`sum_toptrader_long_short_ratio`）：最后一个非空有效值。
   - `all_ls_acc_ratio`（`count_long_short_ratio`）：最后一个非空有效值。
   - `taker_ls_vol_ratio`（`sum_taker_long_short_vol_ratio`）：`[H:00, H:55]` 内有效值的**算术均值**。
   - `n_samples_5m`（`UInt16`）：该小时有效 5m 样本条数（正常为 `11` 或 `12`）。

### 2.3 面板落盘与体检报告

- 按月分区落盘至 `data/metrics_panel/year=YYYY/month=MM/part.parquet`，`timestamp` 强制锁定为 `Datetime("ms", "UTC")`（与 `data/panel/` 逐位对齐，避免 DuckDB 微秒陷阱）。
- 体检脚本输出 `reports/health/metrics_health/metrics_health.md` 与 `.json`（入库），记录总行数、合约数、时间范围、整体缺线率、重复键（必须为 0）、`2026-06-25` 前后跨日衔接检查、以及缺线率最高的 15 个合约。

---

## 3. 支柱 C 策略规格：OI 爆仓出清与拥挤反转（`src/oi_rev/`）

### 3.1 因果月度币池（`src/oi_rev/universe.py`）

每月 1 日 `00:00 UTC` 仅使用 `[month_start - 30d, month_start - 1h]` 历史数据刷新：
1. **上市成熟度**：永续面板累计有效 1H K 线 `>= 4,320` 根（满 180 天，彻底杜绝 `MYX` 类次新币）；
2. **流动性**：30 日日均成交额 `ADV >= 5,000 万 USDT`；
3. **K 线质量**：30 日 1H K 线缺线率 `<= 5%`；
4. **Metrics 质量**：30 日 1H `metrics`（`oi_contracts > 0`）缺线率 `<= 10%`；
5. 按 30 日 ADV 降序取 **Top 20**（`top_n = 20`）。掉出币池的已持仓不强平，只禁止当月新开仓。

### 3.2 4H 因果特征计算（`src/oi_rev/signals.py`）

将 1H 永续 K 线与 1H `metrics` 按 `(timestamp, symbol)` 左连接后，按 `00/04/08/12/16/20 UTC` 严格因果聚合为 4H 柱（每根 4H 柱的 `oi_contracts`、`top_ls_pos_ratio`、`all_ls_acc_ratio` 取该 4H 窗口内最后一根有效 1H 值；若缺失则不触发信号，严禁前向填充超过 1 根 4H 柱）：

1. **价格偏离度（4H）**：
   - `ema_20`：4H `close` 的 20 周期 EMA；
   - `atr_20`：4H 20 周期 Wilder/SMA ATR，`atr_pct = atr_20 / close`；
   - `dist_ema20_atr = (close - ema_20) / atr_20`。
2. **币本位 OI 变化率（剔除币价涨跌本身的影响）**：
   - `oi_chg_12h = oi_contracts_t / oi_contracts_{t-3} - 1`（3 根 4H 柱 = 12 小时）；
   - `oi_chg_24h = oi_contracts_t / oi_contracts_{t-6} - 1`（6 根 4H 柱 = 24 小时）；
   - `oi_chg_12h_z`：`oi_chg_12h` 相对过去 60 根 4H 柱（10 天）的滚动 Z-score（分母加 `1e-9`）。
3. **微观资金费率与主动盘口**：
   - `funding_pct_rank_180`：过去 180 根 4H 柱（30 天）滚动资金费率分位（与 CTA 口径一致）；
   - `delta_ratio = 2 * (taker_buy_quote_vol / quote_vol) - 1`（4H 主动买卖失衡）。
4. **企稳/反转形态确认（防接飞刀）**：
   - **下影线吸收或阳线收回（做多企稳）**：`stabilize_long = (close > open) OR ((min(open, close) - low) / max(high - low, 1e-12) >= 0.40)`；
   - **上影线滞涨或阴线回落（做空确认）**：`stabilize_short = (close < open) OR ((high - max(open, close)) / max(high - low, 1e-12) >= 0.40)`。

### 3.3 入场规则（两套明确经济机制，全部常数锁定）

在每个 4H 决策点 `t`（读取刚收盘的 4H 柱，若触发则在下一根 1H `open` 成交），仅对当月 Top-20 币池内、当前空仓且不在同向冷静期的合约检查：

- **机制 A — 多头爆仓出清反转（Long Liquidation Flush Reversal）**：
  同时满足以下 4 条即做多：
  1. **超跌偏离**：`dist_ema20_atr <= -1.80`；
  2. **杠杆强制出清**：`oi_chg_12h <= -0.05`（12 小时内币本位持仓量骤降 ≥ 5%）**且** `oi_chg_12h_z <= -1.50`；
  3. **多头拥挤已释放**：`funding_pct_rank_180 <= 0.40`（避免在多头仍极度拥挤时接飞刀）；
  4. **企稳确认**：`stabilize_long == True`（或 `delta_ratio > -0.05` 且 `stabilize_long` 成立——锁定直接使用 `stabilize_long == True`）。

- **机制 B — 拥挤追多过热回调（Crowded Blow-Off Short Reversal）**（仅在 `allow_short = true` 即 `O1 / T1` 启用）：
  同时满足以下 4 条即做空：
  1. **超买急拉**：`dist_ema20_atr >= +2.00`；
  2. **杠杆拥挤激增**：`oi_chg_24h >= +0.08`（24 小时内币本位 OI 暴增 ≥ 8%）；
  3. **极端正费率拥挤**：`funding_pct_rank_180 >= 0.85` **且** 最近一次 8H 结算 `funding_rate > 0.0001`（年化 > ~11%）；
  4. **动能衰竭确认**：`stabilize_short == True` **且** `delta_ratio < 0.0`（主动卖盘出现）。

> 若同一 4H 决策点有多个合约同时触发且超过 `max_positions = 6` 上限，按 `|dist_ema20_atr|` 降序优先分配。

### 3.4 离场、风控与定仓（均值回归专用，全部常数锁定）

1. **均值回归止盈（Mean-Reversion TP）**：4H 收盘检查，多单 `close >= ema_20` 或空单 `close <= ema_20`，下一根 1H `open` 平仓（常规调仓费率）。
2. **时间止损（Time Stop）**：最大持仓 `max_hold_bars_4h = 18`（72 小时 / 3 天）。持仓满 18 根 4H 柱仍未回归均线，说明趋势延续而非假摔，立即在下一根 1H `open` 平仓（常规调仓费率）。
3. **硬止损（Hard Stop-Loss）**：开仓时锁定固定止损距离 `stop_k_atr = 2.5`（多单 `entry_price - 2.5 * atr_20`，空单 `entry_price + 2.5 * atr_20`），按 1H `low / high` 逐小时检查，跳空按更差开盘价成交（紧急 Taker 费率）。
4. **止损冷静期**：触发硬止损后，同币同向冷静 `cooldown_bars_4h = 6`（24 小时），防止连续崩盘时反复接刀。
5. **缺线强平**：连续缺失超过 12 根 1H K 线按最后有效收盘价强平（与 CTA 一致）。
6. **定仓与杠杆约束**：
   - 单笔风险预算 `risk_per_trade = 0.006`（0.6% 权益）：`raw_w = min(risk_per_trade / (stop_k_atr * atr_pct), max_single_weight)`，其中 `max_single_weight = 0.15`；
   - 因果组合波动率缩放 `s_vol(t)`：`target_vol = 0.12`，滚动 20 日已实现波动率计算（与 CTA 口径一致，范围 `[0.5, 1.5]`）；
   - 最多同时持有 `max_positions = 6`；
   - 总名义杠杆上限 `max_gross_leverage`：单支柱 `O1 / O2` 取 **`0.90`**；三支柱统一账户 `T1 / T2` 取 **`0.60`**。

---

## 4. 统一账户三支柱组合账本（`src/portfolio/tri_pillar.py`）

在阶段五 `UnifiedAccount` 的基础上扩展为**三支柱共享现金与保证金池**（严禁事后收益率线性相加）：

$$\text{Total\_Equity}_t = \text{USDT\_Cash}_t + \text{Spot\_Market\_Value}_t + \text{Perp\_UPnL}_{\text{Carry},t} + \text{Perp\_UPnL}_{\text{CTA},t} + \text{Perp\_UPnL}_{\text{OIRev},t}$$
$$\text{Futures\_Equity}_t = \text{USDT\_Cash}_t + \text{Perp\_UPnL}_{\text{All},t}$$

- **三支柱配额锁定（`T1 / T2`）**：
  1. **支柱 A（CTA `C1` 成熟币离散）**：`max_gross_leverage = 0.90`（相比双支柱 `1.0` 略降 10%，为支柱 C 留足保证金空间），其余常数与 `C1` 逐字相同；
  2. **支柱 B（Carry `Y1` Delta 中性）**：`max_carry_positions = 5 × 0.09 = 45%` 现货上限，其余常数与 `P1` 逐字相同；
  3. **支柱 C（OI Reversion `O1` 或 `O2`）**：`max_gross_leverage = 0.60`，其余常数与 `O1 / O2` 逐字相同；
- **账户级保证金硬闸门（与阶段五完全一致）**：
  - 全账户全部永续合约总名义敞口（$|\text{Carry 空头}| + |\text{CTA 总名义}| + |\text{OI\_Rev 总名义}|$）在任意决策点不得超过 `2.2 × Futures_Equity_t`（超出部分仅缩减/跳过新增加仓，绝不强平 Carry）；
  - 盘后保证金率 `Futures_Equity_t / Perp_Gross_Notional_t < 0.30` 时，下一小时开盘减半 Carry 配对回笼 USDT；
- **保守独立计费**：即使三条腿在同一小时对同一币种开出相反方向（例如 CTA 做空 BTC 的同时 OI_Rev 抄底做多 BTC），三本子账本仍**各自全额收取手续费**，绝不做撮合省费美化；
- **严格归因恒等式**：全账户逐小时净值变化 = CTA 损益 + Carry 损益 + OI_Rev 损益（浮点误差 `< 1e-12`，单元测试锁定）。

---

## 5. 阶段六锁定实验矩阵（4 场受控实验 + 阶段五对照）

全部实验共享同一 3 年样本外窗口（`2023-12-01 00:00 ~ 2026-11-30 23:00 UTC`，1,096 天），全部跑完四档成本压力测试（永续 `0.05% / 0.08% / 0.10% / 0.15%`，Carry 现货 `1.25×`）+ 小资金 Maker 专项档（常规永续 `0.03%` / 现货 `0.075%`，紧急止损 `0.08%` / `0.10%`），全部扣除真实资金费率。

| 实验 | `run_id` | 构成 | 核心验证问题 |
| :--- | :--- | :--- | :--- |
| **O1** | `p6_oirev_o1_baseline` | 单支柱 **OI 反转（多空双向）** | 爆仓出清多 + 拥挤过热空，在 2025–2026 震荡/熊市是否有独立正 Alpha？ |
| **O2** | `p6_oirev_o2_long_only` | 单支柱 **OI 反转（纯多头爆仓出清）** | 剔除做空腿后，纯接爆仓出清多单的夏普与回撤是否更稳？ |
| **T1** | `p6_port_t1_tri_pillar_o1` | 统一账户 **三支柱**：`Carry(45%) + CTA C1(0.9x) + OI_Rev O1(0.6x)` | 三支柱日收益 3×3 相关系数是否接近 0？2025–2026 能否补齐收益缺口？ |
| **T2** | `p6_port_t2_tri_pillar_o2` | 统一账户 **三支柱**：`Carry(45%) + CTA C1(0.9x) + OI_Rev O2(0.6x)` | 去掉 OI 空头腿的三支柱组合能否冲击 Gate 3（净夏普 ≥ 1.5、回撤 ≤ 20%）？ |

### 验收门槛
- **Gate 1**：`uv run pytest -q` 全绿（含防泄露扰动测试、`2026-06-25` 时间戳边界测试、AST 分支隔离测试）+ 活跃代码 `uvx ruff check --select F,E9,B` 零告警。
- **Gate 3（实盘候选门槛，判定对象为 `T1 / T2` 基准成本档 `0.08%`）**：3 年样本外 **净夏普 ≥ 1.5** 且 **最大回撤 ≤ 20%**（单支柱 `O1 / O2` 另检已平仓笔数与单币集中度）。
