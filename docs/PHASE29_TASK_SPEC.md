# Phase 29 任务规格书（15 小时跨市场正交支柱旗舰版 v1.0）· Batch 3 全新外部跨市场数据源、纯规则宏观/衍生品择时支柱 `src/macro_timing/`、跨体制组合杠铃与双窗 `Q_v3` 大考

- **文档状态**：研发团队正式预登记规格书（v1.0 · 15 小时旗舰版，2026-12-28）
- **前置合并**：先将已全票验收通过的 Phase 28（`feat/p28-multiscale-native` @ `325dce8`）合入 `main` 并推送 `origin/main`，再从最新 `main` 切出 `feat/p29-cross-market-orthogonal`
- **数据红线（铁律）**：**绝对封存** `2026-06-01` 起全部数据（盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+` **一个字节不读**）。全部新旧面板与 Batch 3 下载数据物理止于 **`2026-05-31 23:00 UTC`**，入盘前强制 `assert_before_seal` 丢弃 `≥ 2026-06-01` 的一切记录！
- **锁定目录（0 改动红线）**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **战略转向（彻底跳出 1H OHLCV 红海）**：Phase 23–28 已把 Top-20 1H OHLCV 特征、模型深度、周期与经典保证金边界全部摸清，本轮**零重复任何已证伪路线**（不堆 OHLCV 特征、不扩 MLP、不碰统计套利 / 中市值 / 4H–8H / `CS_BASIS` / ETF 流），**100% 聚焦跨数据维度的全新正交外部数据源、全新纯规则 BTC/ETH 宏观衍生品支柱与跨体制组合再平衡**！
- **15 小时执行节奏**：全纯 CPU + 稳健限速网络采集，总规划墙钟 **~10.6 小时**（15 小时预算内留足 **~4.4 小时** 缓冲应对外部接口延迟）。**每完一轨立即提交并 push 到 `origin/feat/p29-cross-market-orthogonal`**，全程自治跑完，无需中途停机等确认。

---

## 0. 背景、Phase 28 研发终审裁定与本轮四个核心问题

Phase 28 通过严格的消融矩阵给出了独立 AI 线的最终边界：`p28_mh_24_168_7030`（70% 24H + 30% 168H 信号层零重训融合）以 `1.708 / 0.15% 1.532 / Maker 1.835 / 极差 0.079 / 换手 52.0×` 成为新独立 AI 冠军，而 14 维长周期 OHLCV 特征与 `55k` 参数扩容被证实会增加方差/稀释 28 维核心信噪比。与此同时，现役联合账户冠军 **`Q_v2`**（近期 `2.309 / -11.73%`，5 年 `1.996 / +415.33% / -12.64%`，容量 `673,551 U`）存在两大结构性空白：
1. **外部跨市场维度的巨大空白**：Phase 22-A（Batch 2）仅引入了 Deribit DVOL + Coinbase + DefiLlama 稳定币这 3 个外部宏观维度，就促成了 `Q1_GUARD (1.75) → Q_v2 (2.31)` 的飞跃；但**全球 TradFi 流动性（VIX / 美债利率 / 美元 DXY / 高收益信用利差 / 纳指）**、**Binance 季度交割合约期限结构曲线（Contango / Backwardation 斜率）**、**Deribit vs Binance 跨所机构资金费剪刀差**、**链上全网 DeFi TVL & DEX 现货活动** 迄今完全未接入！
2. **组合内缺失“低换手高容量 BTC/ETH 宏观衍生品方向择时支柱”与“跨体制组合杠铃”**：`Q_v2` 的 AI 与 Carry 几乎零 BTC Beta，唯一方向腿是容易在震荡期磨损的 4H CTA；而 Phase 24 与 Phase 26 跨 5 年两轮牛熊独立验证了「**低 $R_t$ 期 CTA 强、高 $R_t$ 期 AI+Carry 强、DVOL 飙升期 OI_Rev 强**」的宏观杠铃结构，尚未在纯规则组合层做零搜参验证。

**研发团队对 Phase 28 登记全部待确认事项的书面裁定（Step 0 落档）**：
1. 批准将 `feat/p28-multiscale-native`（`325dce8`）合入 `main`；
2. 全部认可 `K28-1 ~ K28-17` 及追加 1–3 口径（含多周期主键对齐不核对跨度各异的 `y_true`、`head_24h` 门控权重 `[1, 0, 0]` 登记）；
3. 认可 `dsr.scan_dev_runs` 延续只扫 `reports/indep_ai/` 一级目录的既有口径，不回改历史试验池。

**Phase 29 围绕四个全新跨市场正交问题展开（零搜参、全开关默认关闭）**：
- **Q1（Track 1 · Batch 3 全新免费外部跨市场数据采集与因果审计）**：零 API Key 采集 4 大全新 5 年跨市场数据源（FRED TradFi 宏观 / Binance CM 季度交割期限结构 / Deribit 机构永续资金费 / DefiLlama TVL & DEX），验证覆盖率、零未来泄漏（`max(available_time − t) ≤ 0`）及对既有 28 维 + Batch 2 的正交性。
- **Q2（Track 2 · 全新纯规则正交支柱 D `src/macro_timing/`）**：仅用外部宏观流动性、期权波动率、季度交割基差曲线与跨所资金费驱动 BTC/ETH 永续择时（零 ML、零搜参、极低换手 ≤ `30×`、超高流动性），在 **完整 5 年（1,918 天）** 能否跑出与 `REGIME_D` 和 `T3_ASVOL` 双低相关（`|ρ| ≤ 0.35`）的正交收益？
- **Q3（Track 3 · 跨体制组合层杠铃 + TradFi 宏观压力防御）**：零自由参数验证「CTA 镜像防御 $m_{\text{cta}} = \text{clip}(1.50 - R_t, 0.50, 1.00)$」「OI_Rev 波动冲击门控」「全新未看过的 TradFi 宏观压力闸」，看能否在 **早晚两个独立时代（21–23 与 23–26）双双提升 `T3_ASVOL`**？
- **Q4（Track 4 · Batch 3 宏观升级 AI 线 + 5 支柱双窗 `Q_v3` 联合大考与容量审计）**：检验升级版跨市场 Regime `R1_B3` 与 Batch 3 校准树 `p29_lgbm_b3_24h`，并将过线的新支柱 / 杠铃 / `R1_B3` 接入 Classic 联合统一账户，在 **近期 913 天 + 完整 5 年 1,918 天 + 触价 Maker + `1k ~ 1M USDT` 容量审计** 上正面挑战 `Q_v2`！

---

## 1. Track 1 · Batch 3 全新跨市场正交数据源采集与因果审计（`src/data_ext/batch3.py`，~2.5–3.5 小时）

### 1.1 四大零 API Key 公开数据源（严格封存 `< 2026-06-01`，沿用 `batch2.py` 断点续传与原子落盘规范）
落盘根 `data_ext/batch3/`（原始快照 `raw/` + `_state.sqlite` + 规范化长表，**不入库**），并发上限遵守 `configs/data_ext.yaml`（`workers ≤ 4`），下载与重建两步分离，每步硬断言 `assert_before_seal`（任何 `≥ 2026-06-01` 记录在内存截断丢弃，绝不落盘）：

1. **源 1 · 全球 TradFi 宏观日频（`fred_macro_1d`）**：
   - 端点：`https://fred.stlouisfed.org/graph/fredgraph.csv?id={SERIES}`（美联储官方公开 CSV，零 Key，限速 `2 req/s`）；
   - 6 条核心序列（`2019-01-01 ~ 2026-05-31`，2019 起预热 365d 分位）：`VIXCLS`（CBOE VIX）、`DGS10`（10Y 美债）、`DGS2`（2Y 美债）、`DTWEXBGS`（广义美元指数）、`BAMLH0A0HYM2`（美国高收益信用利差 HY OAS）、`NASDAQCOM`（纳斯达克综合指数）；
   - **严格因果滞后（铁律）**：美股/美债日频数据存在跨时区收盘与 FRED 次日发布延迟，正式口径统一施加 **`T − 2` 个自然日因果滞后**（即 `available_time = obs_date + 2 days 00:00 UTC`，周末/节假日严格仅前向沿用已发布的过去观测，绝不插值未来；另留 `T − 3` 滞后对照列作敏感性检验）；
   - 派生列：`vix_level`、`vix_chg_20d`、`dxy_chg_30d`、`hy_oas_level`、`hy_oas_chg_30d`、`us10y_chg_30d`、`us_curve_10y_2y`（`DGS10 − DGS2`）、`nasdaq_ret_30d`。

2. **源 2 · Binance 币本位季度交割合约期限结构曲线（`binance_cm_quarterly_1h`）**：
   - 端点：直接复用 `src/data_ext/vision.py` 的 S3 `LIST_ENDPOINT` 与 `CDN_ORIGIN` 列举 `data/futures/cm/monthly/klines/` 下全部匹配 `^(BTCUSD|ETHUSD)_\d{6}$` 的季度交割合约 1H 月度归档（`2020-09 ~ 2026-05-31`，含所有已到期合约，零幸存者偏差！），加同路径 `BTCUSD_PERP` / `ETHUSD_PERP` 或直接用已入库的现货/永续指数价作为基准 `S_t`，带 `.CHECKSUM` / CRC32 校验；
   - **严格因果期限曲线公式（`available_time = open_time + 1h`）**：每个小时仅取剩余到期天数 **`DTE = (expiry_utc − close_time) / 24h ∈ [14.0, 180.0]`** 的有效合约（避开交割最后两周基差收敛噪音），按到期日升序取最近合约为 `front`、次近合约为 `next`，计算年化基差：
     $$\text{basis\_ann}(t) = \left(\frac{F_t}{S_t} - 1\right) \cdot \frac{365}{\text{DTE}_t}$$
   - 派生列（截断 `±1.50` 防极端插针）：`btc_q_front_basis_ann`、`btc_q_next_basis_ann`、`btc_term_slope`（`next − front`）、`eth_q_front_basis_ann`、`eth_btc_basis_spread`（`eth_front − btc_front`）。

3. **源 3 · Deribit 机构永续小时资金费（`deribit_perp_funding_1h`）**：
   - 端点：`https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name={BTC-PERPETUAL|ETH-PERPETUAL}&start_timestamp={ms}&end_timestamp={ms}`（零 Key，每页 720h，限速 `4 req/s`，同 Batch 2 已验证畅通的 Deribit 域名）；
   - **严格因果（`available_time = timestamp`）**：聚合过去 24h / 168h 的 `interest_1h` 与 Binance 同期资金费率之和做差，派生 **跨所机构-零售资金费剪刀差**：`deribit_binance_btc_fund_spread_24h`、`deribit_binance_btc_fund_spread_7d`、`deribit_binance_eth_fund_spread_7d`。

4. **源 4 · DefiLlama 链上全网 TVL、生态轮动与 DEX 现货活动（`defillama_onchain_1d`）**：
   - 端点（全部免费 `https://api.llama.fi`，零 Key）：`/v2/historicalChainTvl`（全网 TVL）、`/v2/historicalChainTvl/Ethereum`、`/v2/historicalChainTvl/Solana`、`/overview/dexs?excludeTotalDataChart=false&excludeTotalDataChartBreakdown=true`（全网日度 DEX 现货成交量）；
   - **严格因果（`available_time = snap_date + 1d 00:00 UTC`，另留 `T−2` 对照列）**：派生 `defi_tvl_chg_30d`、`sol_eth_tvl_ratio_chg_30d`、`dex_vol_chg_30d`（7 日均量相对 30 日前 7 日均量的对数变化，防单日尖峰）。

- **弹性降级铁律（绝不因单一外网故障卡死整轮）**：四源独立拉取并记录状态；若某单一免费接口经重试仍不可达或返回 403/429，将该源标 `UNAVAILABLE`、对应列记 NaN 并带 `*_avail` 掩码，**其余源与下游全部轨道正常自动推进**（所有合成得分按 `n_active ≥ 2` 因果均值计算）。
- **唯一导出入口**：由全仓库唯一允许导入 `src.data_ext` 的 `src/joint/data_ext_adapter.py::build_p29_dev_batch3_panel` 导出只读合并面板 **`outputs/p29_dev_batch3_panel/macro_1h.parquet`**（合并 Batch 2 市场级列 + Batch 3 全部新列，时间轴 `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`，硬断言 `max(timestamp) < DEV_SEALED_FROM`），并产出只读审计报告 **`reports/data_ext/batch3_audit.{md,json}`**（涵盖覆盖率、全时点 `max(available_time − t) ≤ 0` 因果证明、对 28 维与 Batch 2 特征的 Spearman 正交矩阵，以及对 BTC 7d/30d 收益和既有四支柱日收益的只读三分位体检）。

---

## 2. Track 2 · 全新独立纯规则正交支柱 D：`src/macro_timing/`（零 ML、零搜参、5 年全史，~2.0 小时 CPU）

### 2.1 架构与交易规则（严守 AST 隔离、全锁定常数）
- 新建独立纯规则子包 **`src/macro_timing/`**（`__init__.py`、`signals.py`、`backtester.py`、`pipeline.py`、`report.py`）：只依赖标准库、`numpy`、`polars`、`src.config`、`src.judge`（**严禁导入或出现 `src.joint` / `src.data_ext` 字面量，含 docstring 与注释！**）。`src/joint/` 单向导入 `src.macro_timing`（同步登记 `JOINT_ALLOWED`）。
- **交易标的与面板**：只交易流动性最高、容量近乎无限的 **`BTC/USDT:USDT` 与 `ETH/USDT:USDT`** 永续合约（读 `outputs/p13a_dev_panels/panel` 与只读外部面板 `outputs/p29_dev_batch3_panel/macro_1h.parquet`，硬断言 `max(timestamp) < DEV_SEALED_FROM`）；
- **统一账户与定仓（零搜参）**：每日 00:00 UTC 决策（另报 6 个 UTC 相位敏感性与 FRED `T−2 vs T−3` 滞后敏感性）；20 日（480h）已实现波动率倒数定仓、BTC/ETH 各占一半风险预算、**目标组合年化波动 `12%`**、单币权重上限 `±0.60`、总杠杆上限 `1.00×`、同向防抖死区 `0.05`、缺线 24h 强平、完整结算真实资金费率、输出 5 档成本 + **1H 触价回退 Maker**、逐小时账务恒等式误差 ≤ `1e-12`。

### 2.2 预登记 4 场 5 年全史回测（`2021-03-01 ~ 2026-05-31`，1,918 天）
所有外部指标全部采用与 `R0_DEF` 完全一致的 **零自由参数 365 日因果滚动经验百分位**（窗口 `[t-365d, t-1d]`，最少 90 个观测，有效指标 `< 2` 取中性 `0.50`）：

1. **`p29_macro_liq_ls`（全球+链上流动性宏观多空支柱）**：
   - 合成流动性分 $M_t \in [0, 1]$ = 等权平均 6 个带符号因果百分位：`stable_mcap_chg_30d (+)`、`defi_tvl_chg_30d (+)`、`cb_btc_prem_z_168h (+)`、`dxy_chg_30d (−)`、`vix_chg_20d (−)`、`nasdaq_ret_30d (+)`；
   - 滞后状态机：$M_t \ge 0.60$ 持多 BTC+ETH、$M_t \le 0.35$ 持空 BTC+ETH、持多跌破 `0.45` 平仓、持空升破 `0.55` 平仓。
2. **`p29_macro_liq_lo`（全球+链上流动性多头/空仓择时对照）**：
   - 同上 $M_t$，严格 **Long-Only / Cash**：$M_t \ge 0.55$ 持多 BTC+ETH、$M_t \le 0.45$ 平至空仓（规避加密牛市空头逼空尾部，吃牛市波段、空仓躲熊市）。
3. **`p29_macro_deriv_curve`（期权波动率 + 季度交割期限结构 + 跨所资金费衍生品支柱）**：
   - 合成加密机构衍生品分 $D_t \in [0, 1]$ = 等权平均 4 项因果分位：`btc_iv_rv_spread (+)`、`btc_q_front_basis_ann` 的温和健康变换 `min(pct, 1.0 − 5.0 × max(0.0, pct − 0.90))`（正基差利多但极端过热 >90% 分位主动降分防见顶）、`eth_btc_dvol_spread (−)`、`deribit_binance_btc_fund_spread_7d (+)`；
   - 同滞后状态机（`≥ 0.60` 多、`≤ 0.35` 空、`0.45 / 0.55` 平）。
4. **`p29_macro_hybrid_trend`（跨资产宏观流动性过滤 + BTC/ETH 30d/90d 长周期趋势支柱）**：
   - 各自计算 BTC / ETH 的长周期时间序列动量得分 $T_{t,s} = \frac{1}{2}\tanh(r_{30\text{d}} / (\sigma_{30\text{d}} + 10^{-8})) + \frac{1}{2}\tanh(r_{90\text{d}} / (\sigma_{90\text{d}} + 10^{-8}))$（与 4H 短线 CTA 周期正交）；
   - **宏观门控规则**：$T_{t,s} \ge 0.20$ 且 $M_t \ge 0.45$ 开多；$T_{t,s} \le -0.20$ 且 $M_t \le 0.55$ 开空；动量翻零（多 `< 0.0` / 空 `> 0.0`）或触发 `3.0 × ATR_20d` 日线追踪止损即平仓。

### 2.3 独立准入门槛（`K_MACRO29`，五条全满足；多者过线取 5 年 `0.08%` 净夏普最高者为 **`Macro_best`**）
1. 5 年全期（`2021-03 ~ 2026-05`）`0.08%` 净夏普 **≥ `0.90`**；
2. 近期段（`2023-12 ~ 2026-05`）`0.08%` 净夏普 **≥ `0.80`**；
3. 5 年日线最大回撤 **≤ `18.0%`** 且 `0.15%` 压力档 5 年净夏普 **≥ `0.75`**；
4. 年化单边换手 **≤ `30.0×`**；
5. 与现役 `REGIME_D`（21 折全窗）和 `p26_t3_5y`（5 年全窗）日收益相关性 **双双 `|ρ| ≤ 0.35`**。

---

## 3. Track 3 · 跨体制组合层杠铃 + TradFi 宏观防御（纯规则、零搜参、5 年双时代验证，~1.5 小时 CPU）

严格在 `src/portfolio/` 与 `src/cta/` / `src/oi_rev/` 新增**默认关闭**的零参数体制开关（全关逐字节复现 `p26_t3_5y` 与历史全部组合运行），在已落盘的 5 年纯开发面板 `outputs/p25_dev_carry_5y_panels`（`2021-03-01 ~ 2026-05-31`，1,918 天）上跑 **4 场零搜参 5 年对照**：

| 运行 ID | 改动规则（默认全关、零自由参数） | 第一性原理机制 |
|---|---|---|
| `p29_t3_barbell_cta` | CTA 叠加与 AI 严格镜像的防御缩放 $m_{\text{cta}} = \text{clip}(1.50 - R_t, 0.50, 1.00)$（乘在 CTA 仓位缩放上，上限仍为 `1.00×` 不加杠杆） | 高 $R_t$ 震荡期缩 CTA 避磨损、低 $R_t$ 趋势期给满 CTA |
| `p29_t3_barbell_oi` | OI_Rev 新开仓增加波动冲击门控：`btc_dvol_chg_24h` 365 日因果分位 `≥ 0.33`（缺失时中性放行）才允许开新仓（平仓/止损不受限） | 清算反抽仅在波动放大期存在真强平盘，平静期拦假信号 |
| `p29_t3_barbell_both` | 同时启用上述 CTA 镜像缩放 + OI_Rev 波动门控 | 完整跨体制三支柱杠铃 |
| `p29_t3_tradfi_guard` | 用 Batch 3 **从未看过一眼**的 TradFi 压力综合分 $S^{\text{tradfi}}_t = \text{mean}(\text{pct}(-\text{VIX}), \text{pct}(-\text{HY\_OAS}), \text{pct}(-\text{DXY}_{30\text{d}}))$ 对 CTA+OI 做防御缩放 $\text{clip}(0.50 + S^{\text{tradfi}}_t, 0.50, 1.00)$ | 严格样本外检验全球 TradFi 恐慌对加密规则腿的预警价值 |

### 跨双时代准入门槛（`K_BARBELL29`，必须早晚双时代同涨防过拟合；多者过线取 5 年 `0.08%` 净夏普最高者为 **`Barbell_best`**）
相对 5 年基线 `p26_t3_5y`（早期 `0.723`、近期 `1.344`、5 年全期 `1.025`、MDD `-13.94%`）：
1. **早期段（`2021-03 ~ 2023-11`）** `0.08%` 净夏普 **严格 > `0.723`**；
2. **近期段（`2023-12 ~ 2026-05`）** `0.08%` 净夏普 **严格 > `1.344`**；
3. **5 年全期** `0.08%` 净夏普 **≥ `1.10`**（提升 ≥ `+0.075`）且 `0.15%` 压力档 **> `0.869`**；
4. **5 年日线最大回撤浅于 `-13.94%`**（或卡玛提升 ≥ `+0.15` 且 MDD ≤ `14.0%`）。

---

## 4. Track 4 · Batch 3 跨市场升级 AI 线 + 5 支柱双窗 `Q_v3` 联合大考与容量审计（纯 CPU，~2.5 小时）

### 4.1 Track 4A · Batch 3 外部宏观升级 AI 线（~45 分钟 CPU）
1. **零重训宏观 Regime 升级 `R1_B3`**：在既有 `R0_DEF`（Pack M 4 指标）基础上，追加 4 个 Batch 3 跨市场核心指标——`vix_level (−)`、`dxy_chg_30d (−)`、`btc_term_slope (+)`、`defi_tvl_chg_30d (+)`（共 8 指标，沿用完全相同的 365 日因果滚动经验百分位均值 `R_b3` 与防御式 `clip(0.50 + R_b3, 0.50, 1.00)`，零调参！）：
   - **`p29_ai_r1b3_24h`**（复用 `outputs/p23_blend_base_v2_r1` + D `0.5×` + `R1_B3`，直面 `REGIME_D` `1.644`）；
   - **`p29_ai_r1b3_mh7030`**（复用 Phase 28 新独立 AI 冠军 `outputs/p28_mh_24_168_7030` + D `0.5×` + `R1_B3`，直面 `1.708`）。
2. **跨市场校准树对照**：**`p29_lgbm_b3_24h`**（28 维核心 + Pack P 3 维 + Pack M 5 维 + Batch 3 上述 4 维核心跨市场列 = 40 维，纯 CPU ~14 分钟，对比 Phase 23 `p23_lgbm_pm` `1.574`）。
- **AI 宏观升级准入门槛（`K_AI29`）**：① 21 折 `0.08%` 净夏普 **> `1.644`**（且严格高于其对应的 `R0_DEF` 版本，即 `r1b3_24h > 1.644` 或 `r1b3_mh7030 > 1.708`）；② `0.15% ≥ 1.47`、近 10 折 `≥ 2.00`、换手 `≤ 60×`、极差 `≤ 0.25`、`|ρ|(T3) ≤ 0.15`；过线最优者记 **`AI29_best`**。

### 4.2 Track 4B · Classic 双窗 `Q_v3` 多支柱联合统一账户大考（严格串行，`spot_collateral_ratio: 0.0`）
- **联合层最小扩展（默认关闭、全关零回归）**：仅当 `K_MACRO29` 过线时在 `src/joint/quad_pillar.py` 接入可选的第 5 支柱 **`macro_leg`**（共享同一现金池、`2.2×` 保证金上限、`all_perp_deleverage`、跨支柱内部轧差与 1H 触价回退 Maker，预算缩放 `0.50×` = 目标年化波动 `6%`、杠杆上限 `0.50×`）；同步扩展归因恒等式校验与单测。
- **严格条件运行矩阵（近期 913 天对照 `p24_q_regd_10_net`，5 年 1,918 天对照 `p26_q_v2_5y`）**：
  1. **`p29_q3_macro`**（若 `K_MACRO29` 过线）：`Q_v2` 挂载第 5 支柱 `macro_leg = Macro_best`（`0.50×` 预算）；
  2. **`p29_q3_barbell`**（若 `K_BARBELL29` 过线）：`Q_v2` 规则腿换用 `Barbell_best`；
  3. **`p29_q3_r1b3`**（若 `K_AI29` 过线）：`Q_v2` 的 AI 腿换用 `AI29_best`（`1.00×`）；
  4. **`p29_q3_full`**（若 ≥ 2 项过线）：全部过线升级模块合体；
  5. **`p29_q3_best_mk`**（若上述任一近期 `Q_v3` 存在）：胜出 `Q_v3` 的 1H 触价回退 Maker 核验；
  6. **`p29_q3_best_5y`**（若上述任一近期 `Q_v3` 存在）：胜出 `Q_v3` 在 **完整 5 年（`2021-03 ~ 2026-05`，1,918 天）+ `bar_touch_fallback`** 硬碰 `p26_q_v2_5y`（含 519 / LUNA / FTX 崩盘切片 + 配对 Bootstrap！）。
- **Track 4C 必跑容量审计**：对晋级 `Q_v3`（五条门禁全过；否则回落 `p24_q_regd_10_net`）执行 `1k / 10k / 100k / 500k / 1M USDT` 平方根冲击容量审计（`reports/joint/phase29_cross_market_orthogonal/capacity_audit.{md,json}`）。

### 4.3 `Q_v3` 五条晋级门禁（纯开发窗、Classic 口径、绝不解封 `2026-06-01+`）
1. 近期 913 天 `0.08%` 跨组中位净夏普 **> `2.309`** 且年化收益 **≥ `42.68%`**；
2. 近期日线最大回撤 **浅于 `-11.73%`**（或卡玛提升 **≥ `+0.30`** 且回撤 ≤ `12.0%`）；
3. 近期 `0.15%` 档 **≥ `2.041`** 且 1H 触价 Maker 档 **≥ `2.375`**；
4. 完整 5 年全期 `0.08%` 净夏普 **≥ `1.996`** 且早期段（`21-03~23-11`）不退步超过 `0.05`（≥ `1.528`）；
5. 最低保证金率 **≥ `35%`**、近期降杠杆触发 **≤ `6` 次**、游离 HEAD Gate 1 v4 干净通过且封存零越界。

---

## 5. 全景横向对比、锁同步与一次性游离 HEAD Gate 1 v4（~1.8 小时）

1. 横向对比 `src/joint/compare_p29.py` + `scripts/compare_phase29.py` → `reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}`：首页直答 **Q1 ~ Q4**，完整披露 Batch 3 数据覆盖与正交性摘要、Track 2 4 场 BTC/ETH 宏观支柱 5 年成绩与相关性矩阵、Track 3 跨双时代杠铃对照、Track 4A `R1_B3` 对 `R0_DEF` 配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间）、双窗 `Q_v3 − Q_v2` 归因与最新 `dsr_audit`。
2. **必同步既有锁**：`dsr.PHASES` 追加 `("p29_", "阶段二十九")`、`tests/test_phase12a_quad_and_tcn.py` 同步 `JOINT_MODULES` / `JOINT_ALLOWED`（含 `src.macro_timing`）/ `P29_JOINT_CONFIGS`、`tests/test_phase16_cost_training.py` 同步 `p29_`、配置索引 `configs/*/README.md` 同步；**所有入库复现用例一律直接写标准装饰器 `@pytest.mark.historical` 并申请 `production_rule_sources` 夹具**。
3. **一次性游离 HEAD Gate 1 v4**：先提交全部 `src/`、`tests/`、`configs/` → 游离 HEAD 干净检出跑 1 次 Gate 1 v4（`outputs/_gate1/p29.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）→ 用该记录生成正式 `comparison.{md,json}` 与 `capacity_audit.{md,json}` → 游离 HEAD 跑全量档 → 补 `docs/PHASE29_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p29-cross-market-orthogonal`。
