# PHASE5_DUAL_PILLAR_SPEC.md — 阶段五：成熟主流币连续缓冲带 CTA + 期现资金费率套利（Carry）双支柱组合规格书

- **基线提交**：`845a088`（Phase 4 Stage 2 完成，`383 passed`）
- **立项背景与核心结论（来自 Stage 2 账本审计）**：
  1. **单一 4H 突破 CTA 的物理上限已探明**：`R2` 表面净夏普 `0.98`、总收益 `+101.12%`、最大回撤 `-16.23%`，但其中 `58%` 净利来自单笔仅上市 80 天的次新逼空币 `MYX`；剔除该 8 天后净夏普为 `0.54`（`A2` 为 `0.64`）。30 天上市门槛过松，且离散二元突破+窄止损仍有 `95%` 止损离场率。
  2. **账户 80% 资金常年闲置**：`R2` 平均盯市杠杆仅 `0.21×`（`A2` 仅 `0.14×`），大量保证金在牛市高正费率期白白闲置。
  3. **破局路径（冲刺 Gate 3：净夏普 ≥ 1.5、最大回撤 ≤ 20%）**：不再对单一突破策略做局部调参，升级为**统一账户资金池下的双支柱正交组合**——**支柱 A（180 天成熟主流币 + Carver 连续趋势预测与 `±15%` 惰性缓冲带 CTA）** + **支柱 B（Delta 中性现货多头 + 1× 永续空头资金费率套利 Carry）**。

---

## 1. 架构边界与免费现货数据接入（零改动锁定底座）

- **严禁修改锁定的共享底座**：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py` 保持逐行不动。
- **研发团队批准的架构扩展**（同步更新 `AGENTS.md` 第 2 节表格）：
  - `src/cta/`：分支一（离散突破 CTA 与连续缓冲带 CTA）；
  - `src/meta_ai/`：分支二（Stage 2 AI Meta-Labeling，本轮保持不动、回归全绿）；
  - `src/carry/`：新增独立模块（现货 1H 数据接入与面板构建 + Delta 中性期现资金费率套利单支柱引擎）；
  - `src/portfolio/`：新增统一账户多支柱组合账本与阶段五横向对比模块。

### 1.1 免费 Binance Spot 1H 面板构建（`src/carry/spot_data.py` + `scripts/build_spot.py` + `configs/spot.yaml`）

1. **按需候选现货发现（快速且无幸存者偏差）**：
   - 扫描现有永续面板 `data/panel`（`2022-11-01 ~ 2026-11-30`），找出历史上**任意时刻** 30 天滚动日均成交额 `ADV_30d >= 20,000,000` USDT 的全部永续合约（这是后续 `$50M` / `$100M` 因果币池门槛的严格超集，约 100~140 个合约，避免全量下载上千个僵尸现货对）。
   - 对每个永续合约 `BASE/USDT:USDT`，生成候选归档现货符号：
     - `BASEUSDT`（对应 `BASE/USDT`）；
     - 若 `BASE` 以 `"1000000"` 或 `"1000"` 开头，额外加入去掉前缀后的 `RAW_BASEUSDT`（对应 `RAW_BASE/USDT`，如 `1000PEPE/USDT:USDT` → `PEPE/USDT`）。
   - 与 `data.binance.vision` 的 `data/spot/monthly/klines/` 归档目录取交集。
2. **下载与分区面板**：
   - 复用 `kline_data.storage.binance_vision.BinanceVisionDownloader`（`market="spot"`, `interval="1h"`, `include_mark_price=False`, `include_funding_rate=False`），原始文件存入 `data/kline_spot/`，按月分区构建 `data/spot_panel/YYYY/MM/data.parquet`（列：`timestamp, spot_symbol, open, high, low, close, volume, quote_volume, count, taker_buy_volume, taker_buy_quote_volume`，UTC 毫秒时间戳）。
   - 输出体检汇总 `reports/health/spot_health/spot_health.md` / `.json`。
3. **永续—现货配对与乘数映射规则（严格因果校验）**：
   - 优先匹配同名 `BASE/USDT`（乘数 $M = 1$）；若不存在且 `BASE` 带 `1000` / `1000000` 前缀，则匹配去前缀 `RAW_BASE/USDT`（乘数 $M = 1000$ 或 $10^6$）。
   - 在每个月初币池刷新时刻 $t_m$（仅用 `timestamp <= t_m - 1h` 的过去 168 小时数据），计算价格比值中位数 $\text{median}(P_{\text{perp}} / (M \cdot P_{\text{spot}}))$：必须落在 **`[0.85, 1.15]`** 内，且过去 168 小时现货与永续缺线率均 `<= 5%`，否则当月剔除配对（彻底杜绝同名异币错配）。

---

## 2. 支柱 A 升级：成熟主流币池 + 连续预测缓冲带 CTA（`src/cta/`）

所有新增参数默认保持旧值（`mode: "discrete"`, `min_list_bars: 720`），确保 Stage 1 与 Stage 2 全部历史测试与结果逐字节不变。

### 2.1 成熟主流币池门槛（剔除次新逼空妖币）

- 在 Phase 5 全部 CTA 配置中，将 `universe.min_list_bars` 从 `720`（30 天）提升至 **`4320`（180 天）**，其余不变（`min_adv_usd = 100,000,000`，`top_n = 10`，合格合约按 30D ADV 降序取前 10）。

### 2.2 连续趋势预测 + 惰性缓冲带模式（`rules.mode: "continuous"`）

当 `rules.mode == "continuous"` 时，在每个 4H 柱闭合决策点 $t$（执行仍在下一根有效 1H `open`）：

1. **连续趋势预测值 $f_{i,t} \in [-1, +1]$**：
   - 取多尺度 TSMOM 合成得分 $S_{i,t}$（`tsmom_lookbacks: [30, 90, 240]`），过死区与线性斜坡：
     $$f^{\text{raw}}_{i,t} = \text{sign}(S_{i,t}) \cdot \text{clip}\!\left(\frac{|S_{i,t}| - 0.15}{0.60},\; 0.0,\; 1.0\right)$$
   - **微观结构与效率软阻尼（不搞一刀切清仓）**：
     - 效率阻尼：$g_{\text{er}} = \text{clip}(\text{er}_{20,t} / 0.25,\; 0.40,\; 1.0)$（若 `er_20` 缺失取 `0.40`）；
     - 资金费率拥挤阻尼：若 ($f^{\text{raw}} > 0$ 且 $\text{funding\_last}_t > +0.0005$) 或 ($f^{\text{raw}} < 0$ 且 $\text{funding\_last}_t < -0.0003$)，取 $g_{\text{fund}} = 0.50$，否则 $1.0$；
     - 合成预测：$f_{i,t} = f^{\text{raw}}_{i,t} \cdot g_{\text{er}} \cdot g_{\text{fund}}$（若 `allow_short=false` 则负值置 0）。
   - 若合约当月已掉出 Top 10 币池，目标预测强制收缩：不许新开或同向加仓（若当前无仓位则 $f_{i,t}=0$；若有仓位且 $f_{i,t}$ 同向，目标绝对权重不高于当前绝对权重，趋势衰减或反向时正常减仓/平仓）。
2. **连续波动率定仓**：
   - 单币年化波动率 $\sigma_{i,\text{ann},t} = \sigma_{i,4\text{H},t} \cdot \sqrt{6 \times 365}$。
   - 设单币满信度年化波动预算 `continuous.coin_vol_target = 0.06`（6%），结合组合波动率缩放因子 $s_{\text{vol}}(t)$（与 Stage 2 完全同口径，`vol_target_ann = 0.18`）：
     $$w^{\text{target}}_{i,t} = \text{clip}\!\left(\frac{0.06}{\max(\sigma_{i,\text{ann},t},\; 0.15)} \cdot f_{i,t},\; -w_{\max},\; +w_{\max}\right) \cdot s_{\text{vol}}(t)$$
     其中单币上限 $w_{\max} = 0.25$；若 $\sum_i |w^{\text{target}}_{i,t}| > L_{\max} \cdot s_{\text{vol}}(t)$（$L_{\max} = \text{max\_gross\_leverage}$），按比例同乘缩放至上限。
3. **`±15%` 惰性缓冲带（No-Trade Buffer Zone，核心降换手机制）**：
   - 记当前盯市权重 $w^{\text{cur}}_{i,t} = \text{side} \cdot \text{qty}_i \cdot C_{i,t} / E_{\text{dec}}$：
     - 若 $|w^{\text{target}}_{i,t}| < 0.02$：目标置为 `0.0`（清理碎仓）；若当前已持仓（$|w^{\text{cur}}_{i,t}| > 0$），排队在下一小时 `open` 全部平仓；
     - 否则计算偏差 $|\Delta w| = |w^{\text{target}}_{i,t} - w^{\text{cur}}_{i,t}|$，**仅当**
       $$|\Delta w| > \max\!\left(0.15 \cdot |w^{\text{target}}_{i,t}|,\; 0.025\right)$$
       时才生成调仓指令，在下一根 1H `open` 按差额增减持仓（并仅对实际成交的 $|\Delta \text{notional}|$ 收取单边摩擦费）；未超缓冲带则**一股不动**。
4. **灾难保护宽止损（`continuous.disaster_k_atr = 6.0`）**：
   - 仅设 `6.0 \times ATR_14` 吊灯灾难止损线防极端闪崩，每小时盘中检查；一旦触发，按保守跳空价全平并进入同向冷静期 `cooldown_bars = 6`（24 小时）。

---

## 3. 支柱 B：Delta 中性期现资金费率套利引擎（`src/carry/`）

### 3.1 月度合格套利池（每个自然月 1 日 00:00 UTC 严格因果刷新）

满足以下全部条件的配对按 $\min(\text{ADV}_{\text{perp},30\text{d}}, \text{ADV}_{\text{spot},30\text{d}})$ 降序取 **Top 15**：
1. 永续合约上市满 **180 天**（`min_list_bars = 4320`），非稳定币；
2. 过去 30 天永续日均成交额 `>= 50,000,000` USDT **且** 现货日均成交额 `>= 20,000,000` USDT；
3. 过去 168 小时永续与现货缺线率均 `<= 5%`，且配对价格比中位数 $\in [0.85, 1.15]$。

### 3.2 因果套利信号与强惰性进出规则（每 8H 在 `00:00 / 08:00 / 16:00 UTC` 评估，下一根 1H `open` 成交）

为兼容 8H、4H 与 1H 不同结算频率的永续合约，直接按**滚动小时窗口内实际发生的 `funding_rate` 之和**折算年化费率收益：
- 7 天年化费率：$\text{ann\_fund}_{7\text{d},t} = \left(\sum_{\tau \in (t-168\text{h}, t]} \text{funding\_rate}_\tau\right) \times \frac{365}{7}$
- 3 天年化费率：$\text{ann\_fund}_{3\text{d},t} = \left(\sum_{\tau \in (t-72\text{h}, t]} \text{funding\_rate}_\tau\right) \times \frac{365}{3}$
- 期现基差率：$\text{basis}_t = \frac{C_{\text{perp},t} - M \cdot C_{\text{spot},t}}{M \cdot C_{\text{spot},t}}$

**进出与持仓规则（锁定常数，零搜参）**：
1. **开仓条件**（当前未持有该配对、在当月 Top 15 套利池内、且剩余现货配额充足）：
   - $\text{ann\_fund}_{7\text{d},t} \ge +0.15$（过去 7 天年化 $\ge 15%$）**且** $\text{ann\_fund}_{3\text{d},t} \ge +0.15$（近 3 天仍强劲）**且** $\text{basis}_t \ge -0.0010$（基差不深贴水）。
   - 若多个配对同时满足，按 $\text{ann\_fund}_{7\text{d},t}$ 降序分配，最多同时持有 `max_carry_positions = 5` 个配对，单配对目标现货权重 `pair_spot_weight`（单支柱 `Y1` 取 `0.12`，最高占用 `60%` 现货资金；双支柱组合 `P1/P2` 取 `0.09`，最高占用 `45%` 现货资金）。
2. **平仓条件**（强滞回防频繁换手，开套利一进一出需付 **4 条腿手续费**！）：
   - 常规退出：持仓满 `min_hold_hours = 72` 小时后，若 **$\text{ann\_fund}_{3\text{d},t} < 0.0$**（3 天累计转负）**或** **$\text{ann\_fund}_{7\text{d},t} < +0.05$**（7 天年化跌破 5%），在下一根 1H `open` 同步平掉现货多头与永续空头；
   - 紧急风控退出（不受 72 小时限制）：$|\text{basis}_t| > 0.03$（期现脱锚超 3%）或连续 24 小时任一端缺线。
3. **精确 1:1 币数对冲与四腿诚实计费**：
   - 在成交小时开盘：目标单腿金额 $N = w_{\text{spot}} \cdot E_{\text{dec}}$；
   - **现货腿**：买入 $Q_{\text{spot}} = N / P_{\text{spot,open}}$，**从账户现金实打实扣减买币本金 $N$ 及现货手续费 $N \cdot \text{fee}_{\text{spot}}$**；
   - **永续腿**：做空 $Q_{\text{perp}} = Q_{\text{spot}} / M$ 张（底层币数严格 1:1 对冲，零方向性敞口），空头初始名义额 $N_{\text{perp}} = Q_{\text{perp}} \cdot P_{\text{perp,open}}$，扣永续手续费 $N_{\text{perp}} \cdot \text{fee}_{\text{perp}}$；
   - **费率比例锁定**：在四档压力测试（永续单边 `0.05% / 0.08% / 0.10% / 0.15%`）中，现货单边费率固定为 $\text{fee}_{\text{spot}} = 1.25 \times \text{fee}_{\text{perp}}$（即基准档对应币安 VIP0 现货 `0.10%` + 永续 `0.08%`，一进一出四腿合计约 `0.36%` 成本全部如实扣除！）；
   - **资金费入账**：每逢结算小时，空头套利仓入账 $+Q_{\text{perp}} \cdot C_{\text{perp},t} \cdot \text{funding\_rate}_t$（正费率收钱，负费率付钱）。

---

## 4. 统一账户双支柱组合账本（`src/portfolio/dual_pillar.py`）

**严禁把两条策略的日收益率做拍脑袋线性相加**！必须在**同一个初始净值 $E_0 = 1.0$ 的共享现金与保证金池**里逐小时联合回放：

- **统一资产负债表恒等式**：
  $$\text{Total\_Equity}_t = \text{USDT\_Cash}_t + \text{Spot\_Market\_Value}_t + \text{Perp\_Unrealized\_PnL}_t$$
  其中可用于担保全部永续合约（Carry 空头腿 + CTA 多空腿）的可用期货保证金权益为：
  $$\text{Futures\_Equity}_t = \text{USDT\_Cash}_t + \text{Perp\_Unrealized\_PnL}_t$$
- **资金与保证金硬约束（防隐性爆仓）**：
  1. Carry 现货总配置上限 `max_total_spot_weight = 0.45`（最多 5 个币 × `9%` = `45%` 现金买成现货，天然保留 `≥55%` 现金留在期货保证金池）；
  2. CTA 总分配名义杠杆上限 `cta_max_gross_leverage = 1.0`；
  3. **账户级期货保证金安全闸门**：任意决策点，账户全部永续合约总名义敞口（$|\text{Carry 空头名义}| + |\text{CTA 总名义}|$）不得超过 `2.2 × Futures_Equity_t`（新开仓超出部分自动缩减或跳过）；若某小时盘后因币价暴涨导致 Carry 空头浮亏、使 `Futures_Equity_t / Perp_Gross_Notional_t < 0.30`（保证金率低于 30% 警戒线），下一小时开盘自动按比例减半全部 Carry 配对（卖出 50% 现货回笼 USDT 现金补充期货保证金，模拟实盘现货划转补保证金）。
- **保守独立计费**：即使 Carry 做空 BTC 永续的同时 CTA 做多 BTC 永续，两笔子账本仍**各自全额收取手续费**，不做撮合省费美化。

---

## 5. 受控实验矩阵（5 场）与验收标准

全部样本外窗口严格统一为 **`2023-12-01 00:00 ~ 2026-11-30 23:00 UTC`**（3 年，1096 天）：

| 实验代号 | run_id | 策略构成 | 核心检验问题 |
| :--- | :--- | :--- | :--- |
| **C1** | `p5_cta_c1_mature_r2` | 离散 CTA `R2` + **180 天成熟币池** | 剔除 `MYX` 等次新妖币后，离散 `R2` 的真实底色是多少？ |
| **C2** | `p5_cta_c2_continuous` | **连续预测 + `±15%` 缓冲带 CTA** + 180 天成熟币池 | 连续缓冲带能否相比 `C1` 进一步压低止损磨损、平滑曲线？ |
| **Y1** | `p5_carry_y1_baseline` | 单支柱 **Delta 中性期现费率套利**（上限 `5×12%=60%`） | 四腿实盘扣费 + 真实基差下，纯套利底仓的独立夏普与回撤表现？ |
| **P1** | `p5_port_p1_carry_c1` | **统一账户双支柱**：`Carry (45%)` + `离散成熟 CTA C1` | 闲置保证金盘活后，双支柱能否在 2024 牛 / 2025 震荡 / 2026 熊全周期互补？ |
| **P2** | `p5_port_p2_carry_c2` | **统一账户双支柱**：`Carry (45%)` + `连续缓冲 CTA C2` | 连续 CTA + 期现套利的终极形态能否正面突破 Gate 3（夏普 ≥ 1.5，回撤 ≤ 20%）？ |

### 横向对比输出（`scripts/compare_phase5.py` → `reports/portfolio/phase5_dual_pillar/comparison.md` & `.json`）

汇总 `R2`（Stage 2 对照）、`C1`、`C2`、`Y1`、`P1`、`P2` 与 `BTC 买入持有`：
1. 核心 OOS 绩效表（含两支柱在 `P1/P2` 中的独立收益归因、资金费净收入、四腿总手续费、平均现货占用率、最低期货保证金率 `min_futures_margin_ratio`、两支柱日收益相关系数 $\rho_{\text{CTA, Carry}}$）；
2. 四档成本压力测试表（永续 `0.05% / 0.08% / 0.10% / 0.15%`，现货联动 `1.25×`）+ **小资金 Maker 调仓专项档**（常规调仓永续 `0.03%` / 现货 `0.075%`，紧急止损仍按 `0.08%` Taker）；
3. 分年度净值倍数表（`2023-12 / 2024 / 2025 / 2026-01~11`）與单笔/单币最大利润集中度审计（最大单币贡献占比）；
4. **Gate 3 正式判定**：基准成本档（永续 `0.08%` / 现货 `0.10%`）下净夏普 $\ge 1.5$ 且最大回撤 $\le 20\%$。
