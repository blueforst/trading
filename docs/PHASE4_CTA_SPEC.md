# PHASE4_CTA_SPEC.md — 阶段四（路线 B2：Top 10 主流币多周期趋势跟随 CTA 第一阶段基线规格书）

> **版本**：v4.0（Phase 4 — Stage 1 纯规则 CTA 基线）
> **基线提交**：`blueforst/trading` commit `a65be8d`（487 passed）
> **战略决策**：经 11 场严格受控实验（LightGBM + Crypto-STF，含 Phase 3 v2），24H 山寨币横截面多空路线（路线 A）已证实存在结构性天花板（最优净夏普 0.36–0.41，远低于 Gate 3），现正式归档路线 A，切入**路线 B2：高流动性主流币多周期趋势跟随 CTA**。
> **铁律**：本阶段为**零机器学习、零搜参的纯规则基线**，全部常数均按行业先验事前锁定；**严禁**改动 `src/judge/`、`src/dl/`、`src/factors/`、`src/models/` 及原有 487 条测试；严禁在看到样本外结果后自由调参重跑。

---

## 0. 模块边界、评估窗口与验收口径

- **独立模块**：所有新代码放入 `src/cta/`（入口 `scripts/run_phase4_cta.py`，对比脚本 `scripts/compare_cta.py` 或扩展 `scripts/compare_runs.py`），复用 `src/data/panel_builder.py`、`src/judge/universe.py` 与 `src/config.py`，**零改动**锁定裁判层与前三阶段代码。
- **评估窗口（与 Phase 1–3 OOS 完全同窗）**：
  - 面板读取：`2022-11-01` ~ `2026-11-30 23:00 UTC`（其中 `2022-11-01 ~ 2023-11-30` 仅用于指标与 30 日 ADV 预热，不计入绩效）；
  - **样本外绩效窗口（OOS）**：`2023-12-01 00:00 UTC` ~ `2026-11-30 23:00 UTC`（整 3 年）。
- **验收门槛**：
  - **Gate 1**：全量单元测试（原有 487 条 + 新增 `tests/test_phase4_cta.py` 防泄露与撮合账务测试）100% 通过，`ruff` 零告警；
  - **Gate 3（基准成本档：单边 0.08% + 真实资金费）**：3 年 OOS **Net Sharpe ≥ 1.5**、**最大回撤 MDD ≤ 20%**（注：纯规则 Stage 1 基线若能达到 Net Sharpe ≥ 1.0 且逻辑稳健，即可立项进入 Stage 2 宏观/波动率状态过滤；无论是否达标均须原样汇报并停机等待验收）。

---

## 1. 动态 Top 10 主流币池（零幸存者偏差）

为避免 4H 频繁切换导致币池边界闪烁，可新开仓的主流币池按**自然月**刷新：

1. 在每个自然月 1 日 `00:00 UTC`（记作 `month_start`），严格仅使用 `timestamp <= month_start - 1h` 的 1H 历史面板（复用 `src/judge/universe.py::add_symbol_history` 与 `add_universe_mask` 口径）：
   - 累计上市 K 线数 `n_bars_cum >= 720`（≥ 30 天）；
   - 剔除稳定币（沿用 `DEFAULT_STABLECOIN_BASES`）；
   - 过去 168 小时缺失率 `<= 5%` 且末根 K 线 `close > 0, quote_volume > 0`；
   - 过去 30 天（720 根 1H）滚动日均成交额 `adv_usd >= 100,000,000` USDT（1 亿 USDT）；
   - 按 `adv_usd` 降序取 **Top 10**（若当月满足条件的合约不足 10 个，按实际数量取用）。
2. **已持仓处理**：若某合约在月初掉出 Top 10，已持有的仓位**不强行平仓**，继续按原有移动止损与趋势退出规则自然离场，仅禁止该月对该合约新开仓。

---

## 2. 严格因果 4H 聚合与趋势信号（`src/cta/signals.py`）

### 2.1 4H K 线聚合与时间约定
- 将 1H 面板按 UTC 整点聚合为 4H K 线：`[00:00, 04:00)`、`[04:00, 08:00)`、…、`[20:00, 24:00)`。
- 聚合规则：`open = first(open)`，`high = max(high)`，`low = min(low)`，`close = last(close)`，`quote_volume = sum(quote_volume)`，`n_bars = count()`。仅保留至少包含 3 根有效 1H K 线的 4H 柱（缺线严重时跳过更新）。
- **绝对防前视时间约定**：
  - 区间 `[T, T+4h)` 的 4H 柱在 `T+4h` 时刻闭合（即 `timestamp = T+4h` 的 1H K 线开盘瞬间才可见）；
  - 在 `T+4h` 产生的任何开仓或主动平仓信号，**严格按 `timestamp = T+4h` 那根 1H K 线的 `open` 成交**（若该 1H K 线缺失则顺延至下一根有效 1H `open` 或跳过开仓）。

### 2.2 趋势指标（逐合约严格向后计算）
1. **波动率与 ATR**：
   - 4H 对数收益率：$r_t = \ln(C_t / C_{t-1})$；
   - 4H 滚动实现波动率：$\sigma_t^{\text{4H}} = \operatorname{std}(r_{t-59..t}, \text{ddof}=1)$（窗口 `60` 根 4H = 10 天，满 60 根才有效）；
   - 真实波幅：$\text{TR}_t = \max(H_t - L_t,\; |H_t - C_{t-1}|,\; |L_t - C_{t-1}|)$；
   - `ATR_14`：过去 `14` 根 4H 的 `TR` 简单均值（满 14 根才有效）。
2. **多尺度时间序列动量（TSMOM）**：
   对短/中/长三个周期 $L \in \{18, 60, 180\}$（对应 3 天 / 10 天 / 30 天）：
   $$m_t^{(L)} = \tanh\!\left(\frac{\ln(C_t / C_{t-L})}{\max(\sigma_t^{\text{4H}}, 10^{-8}) \cdot \sqrt{L}}\right), \qquad S_t = \frac{1}{3}\left(m_t^{(18)} + m_t^{(60)} + m_t^{(180)}\right)$$
   当任一 $m_t^{(L)}$ 缺失时，$S_t$ 为 null（不产生信号）。
3. **Donchian 通道（严格不含当前柱）**：
   - $H_{20}(t) = \max(H_{t-20}, \dots, H_{t-1})$（过去 20 根已闭合 4H 柱的最高价，约 3.3 天）；
   - $L_{20}(t) = \min(L_{t-20}, \dots, L_{t-1})$（过去 20 根已闭合 4H 柱的最低价）。

### 2.3 开仓、移动止损与退出规则（事前锁定）
- **开多条件**（当前对该币空仓，且在当月 Top 10 池内）：
  $$C_t > H_{20}(t) \quad \text{且} \quad S_t > +0.25$$
- **开空条件**（当前对该币空仓，且在当月 Top 10 池内，且配置 `allow_short = true`）：
  $$C_t < L_{20}(t) \quad \text{且} \quad S_t < -0.25$$
- **吊灯移动止损（Chandelier Trailing Stop，锁定 $k_{\text{atr}} = 3.0$）**：
  - 开多成交后，初始止损线 $P_{\text{stop}} = P_{\text{entry}} - 3.0 \cdot \text{ATR}_{14}(t_{\text{sig}})$，并记录入场以来的最高价 $H_{\max} = P_{\text{entry}}$；
  - 之后每根 4H 柱闭合时，更新 $H_{\max} \leftarrow \max(H_{\max}, H_t)$，并**只上移、绝不下移**更新止损线：
    $$P_{\text{stop}} \leftarrow \max\!\left(P_{\text{stop}},\; H_{\max} - 3.0 \cdot \text{ATR}_{14}(t)\right)$$
  - 开空完全对称：初始止损线 $P_{\text{stop}} = P_{\text{entry}} + 3.0 \cdot \text{ATR}_{14}(t_{\text{sig}})$，每根 4H 闭合更新 $L_{\min} \leftarrow \min(L_{\min}, L_t)$，**只下移、绝不上移**：
    $$P_{\text{stop}} \leftarrow \min\!\left(P_{\text{stop}},\; L_{\min} + 3.0 \cdot \text{ATR}_{14}(t)\right)$$
- **趋势衰减主动平仓**：
  - 持多期间，若某根 4H 柱闭合时 $S_t < 0.0$，在下一根 1H `open` 主动平仓；
  - 持空期间，若某根 4H 柱闭合时 $S_t > 0.0$，在下一根 1H `open` 主动平仓。
- **资金费率防拥挤减仓（可选，由 `funding_crowd_guard: bool` 控制）**：
  - 取严格截至信号闭合时刻之前最近一次非零结算的资金费率 `funding_last`（复用一期口径，零前视）：
  - 开新多时若 `funding_last > +0.0005`（+0.05% / 8H），初始目标仓位乘以 `0.5`；
  - 开新空时若 `funding_last < -0.0003`（-0.03% / 8H），初始目标仓位乘以 `0.5`。

---

## 3. 仓位定额与逐小时事件驱动回测引擎（`src/cta/backtester.py`）

### 3.1 ATR 等风险定仓与杠杆约束
- 单笔风险预算：`risk_per_trade = 0.008`（触发初始止损约亏损当前账户净值的 `0.8%`）；
- 单币名义权重上限：`max_coin_weight = 0.25`（25% 净值）；
- 组合总名义杠杆上限：`max_gross_leverage = 1.50`（1.5× 净值）；
- 新开仓目标名义权重（乘以防拥挤系数 `crowd_mult ∈ {0.5, 1.0}` 后）：
  $$w_{\text{target}} = \min\!\left(\frac{\text{risk\_per\_trade}}{k_{\text{atr}} \cdot \text{ATR}_{14} / C_t} \cdot \text{crowd\_mult},\; \text{max\_coin\_weight}\right)$$
- 同一时刻有多个币触发新开仓时，按**当月 ADV 降序**（流动性优先，保证确定性）依次分配剩余杠杆额度 `avail = max_gross_leverage - current_gross_leverage`；若 `avail < 0.05` 则跳过该笔开仓，否则取 `min(w_target, avail)`。

### 3.2 逐小时精确撮合与资金费率账本
引擎在 OOS 窗口内按 **1H 整点网格逐小时推进**（初始净值 $E_0 = 1.0$）：
1. **开盘事件（`t` 时刻 1H `open`）**：
   - 先执行在上一根 4H 柱闭合时排队的**主动平仓**，再执行**新开仓**（均为 `open` 价成交，按成交名义价值扣除单边手续费+滑点 `fee_one_way`）；
   - 成交后按 `qty = notional / exec_price` 锁定持仓合约数量（带方向 `side ∈ {+1, -1}`）。
2. **盘中移动止损检查（`t` 时刻 1H 柱内）**：
   - 仅对**在 `t` 时刻有效持仓**的合约（含刚在 `t` 开盘新开仓者，但仅当该 1H 柱内确实触及初始止损）：
     - 持多：若 `low <= P_stop`，立即平仓，**保守成交价** `exec_price = min(open, P_stop)`（跳空低开按更差的 `open` 成交）；
     - 持空：若 `high >= P_stop`，立即平仓，**保守成交价** `exec_price = max(open, P_stop)`（跳空高开按更差的 `open` 成交）。
   - 止损成交同样按成交名义价值扣除单边 `fee_one_way`。
3. **资金费率结算（`t` 时刻）**：
   - 若该合约在 `t` 时刻结束时仍持仓（未在该小时盘中止损），且该 1H K 线的 `funding_rate` 非空非零，则资金费损益为：
     $$\text{funding\_pnl} = -\text{side} \cdot (\text{qty} \cdot \text{close}_t) \cdot \text{funding\_rate}_t$$
     （即正资金费率下：多头 `side=+1` 付息、空头 `side=-1` 收息；负资金费率反之）。
4. **逐小时盯市净值（Mark-to-Market）**：
   - 每小时末按各持仓当前 `close` 实时更新浮动盈亏与净值 $E_t$，并聚合出**日净值序列（UTC 每日 23:00）**用于计算年化收益、年化夏普（$\sqrt{365}$）、Calmar、最大回撤与 `realized_btc_beta`。
5. **异常缺线/下架保护**：
   - 若持仓合约连续 24 小时无有效 K 线，按最后有效 `close` 强制平仓并扣 `fee_one_way`，记入交易日志 `exit_reason = "delisted_or_stale"`。

---

## 4. 受控基线实验矩阵（3 场实验，CPU 秒级跑完，零搜参）

| 实验 ID | 配置文件 | 关键设置 | 验证问题 |
| :--- | :--- | :--- | :--- |
| **P4-Run1** | `configs/p4_cta_long_short.yaml` | `allow_short: true`, `funding_crowd_guard: false` | Top 10 主流币多空双向趋势 CTA 纯规则基线 |
| **P4-Run2** | `configs/p4_cta_long_only.yaml` | `allow_short: false`, `funding_crowd_guard: false` | 剥离空头腿：纯多头 vs 多空双向，检验熊市/震荡期空头腿是否正贡献 |
| **P4-Run3** | `configs/p4_cta_ls_fguard.yaml` | `allow_short: true`, `funding_crowd_guard: true` | 验证资金费率防拥挤减半仓的独立增益 |

### 统一参照基准与对比报告（`reports/phase4_cta_baseline/comparison.md` & `.json`）
对比报告须同台列出 **P4-Run1 / P4-Run2 / P4-Run3**，外加两项历史参照：
- **BTC Buy & Hold（1× 持有 BTC/USDT:USDT 永续，含真实资金费与首尾各一次 0.08% 成本）**；
- **Phase 1 最优 Exp E（`p1v2_expE_net_24h_ema`，从已有 `reports/` 读取，不重跑）**。

必报指标（基准成本档 0.08% + 0.05%/0.08%/0.10%/0.15% 四档压力测试）：
1. 净年化、净夏普、Calmar、最大回撤（MDD）、`realized_btc_beta` 与 BTC 日收益相关系数；
2. 交易统计：总交易笔数、月均换手/单边成交额倍数、胜率、盈亏比（Avg Win / Avg Loss）、平均持仓小时数、止损出场占比 vs 趋势衰减出场占比；
3. 多空分腿拆解：多头腿累计价格 PnL / 资金费率收支 / 胜率，空头腿累计价格 PnL / 资金费率收支 / 胜率；
4. 分年度净值倍数（`2023-12`、`2024`、`2025`、`2026-01~11`、全期）；
5. 标的贡献拆解：前 10 个交易最频繁主流币各自的总交易次数与累计净 PnL（验证收益是否集中在单一妖币，还是在 BTC/ETH/SOL/BNB 等主流币上普遍有效）。

---

## 5. 强制单元测试与防泄露闸门（`tests/test_phase4_cta.py`）

1. **零前视防泄露测试**：篡改某时刻 $T$ 之后的所有 1H K 线价格与资金费率，断言 $T$ 及之前的动态 Top 10 池、4H 信号（$S_t, H_{20}, L_{20}, \text{ATR}_{14}$）、交易记录、止损线与净值序列逐位不变。
2. **跳空止损保守成交测试**：构造 `open < P_stop`（多单跳空跌穿止损）与 `open > P_stop`（空单跳空涨穿止损）用例，断言成交价严格等于 `open` 而非 `P_stop`。
3. **吊灯止损单调性测试**：验证多单持仓期间 $P_{\text{stop}}$ 非递减、空单持仓期间 $P_{\text{stop}}$ 非递增。
4. **资金费率方向与账务闭环测试**：手算单笔多单/空单（含开平仓手续费 + 资金费结算），与引擎输出净值在 `1e-10` 精度内一致。
5. **杠杆上限与月度币池隔离测试**：验证总名义杠杆绝不超过 `max_gross_leverage`，掉出 Top 10 的已持仓不被强平、但禁止新开仓。
6. **回归保护**：`uv run pytest -q` 原有 487 条测试 + 本阶段新增测试全绿；`uvx ruff check --select F,E9,B` 新增文件零告警。
