# Phase 29 事前登记：Batch 3 跨市场正交数据、纯规则宏观 / 衍生品择时支柱 `src/macro_timing/`、跨体制组合杠铃与双窗 `Q_v3`

> 登记时间：2026-12-28（开工前，先于任何业务代码、采集、训练与回放）｜基线提交：`c5d833a`
> （`main`，Phase 28 `feat/p28-multiscale-native` @ `325dce8` 的 `--no-ff` 合并提交；合并前 `main`、`origin/main` 与合并基都是 `c09cd39`，
> 合并提交的树与 `325dce8` 逐字节相同）｜分支：`feat/p29-cross-market-orthogonal`。
> 设计依据：研发团队随任务下达的《Phase 29 任务规格书》（v1.0 · 15 小时旗舰版，原件入库为 `docs/PHASE29_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase29_matrix.yaml`（原件入库为 `docs/phase29_matrix.yaml`，版本 `1.0-15h`）与执行指令 `PHASE29_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE29_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、过线判据与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、两个预测源与三套面板的存在性与主键核对、Batch 2 采集 / 发布机制与
> Regime 接线点的阅读、本机状态检查），没有下载任何一个 Batch 3 字节、没有训练、没有回放、没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-28）

- **合并**：按任务书「前置合并」把 `feat/p28-multiscale-native`（`325dce8`，研发团队终审验收全票通过）以 `--no-ff` 合入 `main`，
  合并提交 `c5d833a`（合并后断言 `HEAD^{tree}` 与 `325dce8^{tree}` 相同），推送 `origin/main`（`origin/main = c5d833a`）；合并提交的树与
  Phase 28 收工时在游离检出 `48870f1` 的树上跑过全量档的代码只差收口文档（`325dce8` 只改 `AGENTS.md` / `PROGRESS.md` / 登记追加 3），
  所以不另跑合并后的全量档。随后从 `c5d833a` 切出 `feat/p29-cross-market-orthogonal`。
- **工作副本**：本轮直接在主检出 `E:\E_workspace\trading` 上工作，不另建 worktree（理由同阶段二十五 ~ 二十八登记）。开工时 `ListSessions` 里
  只有本会话在活动（Phase 28 的会话 idle、其余同仓会话均 idle），没有在跑的 python 进程，计划任务列表里没有本仓库相关的残留任务，
  显卡上只有桌面进程（约 1.7 GB）。本轮零 GPU 训练。每次长任务（测试档、正式实验）前后记录 `HEAD` 与工作树状态作校验。
- **登记之前的只读核对**（任务书第 0 节与矩阵引用的数字对入库文件逐项核对；0.08% 档均为跨集成组中位数）：
  - `p28_mh_24_168_7030`（`reports/indep_ai/phase28_mh/runs/p28_mh_24_168_7030/summary.json`，多周期预测源）：`0.08%` 档净夏普
    `g1 / g2 / g3 = 1.6806 / 1.7081 / 1.7594`，中位 `1.7081`、种子组极差 `0.079`；`0.15%` 档 `1.5317`；Maker `1.8351`；年化单边换手 `52.0×`。
    任务书引用 `1.708 / 1.532 / 1.835 / 0.079 / 52.0×` 逐项一致。
  - `REGIME_D`（`reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json`）：`0.08%` 档 `1.4835 / 1.6655 / 1.6438`，
    中位 `1.6438`、极差 `0.182`；`0.15%` 档 `1.4624`；换手 `55.7×`。任务书引用 `1.644` 一致。
  - `p23_blend_base_v2_r1`（24H 预测源）：`0.08%` 档中位 `1.5524`、`0.15%` 档 `1.2957`、换手 `64.4×`。`p23_lgbm_pm`：`0.08%` 档
    `1.7588 / 1.5741 / 1.3093`，中位 `1.5741`、极差 `0.449`、换手 `64.3×`；配置 `entry 0.0020 / exit 0.0004`、`batch2_feature_groups: [pack_p, pack_m]`。
    任务书引用 `1.574` 一致。
  - 两个预测源的组级预测 `outputs/<运行名>/predictions_g{1,2,3}.parquet` 都在：每组 `229,724` 行，列
    `timestamp / symbol / fold / y_true / y_hat / sigma_day`。
  - `p24_q_regd_10_net`（`Q_v2` 近期 913 天）：`0.08%` 档净夏普中位 `2.31`（`2.24 / 2.48`）、净年化 `42.68%`、日线最大回撤 `-11.73%`、
    `0.15%` 档 `2.04`；`p24_q_regd_10_net_mk` 的触价回退 Maker 档 `2.38`（任务书 `2.375`）。`p26_q_v2_5y`（5 年）：`0.08%` 档 `2.00`、
    净年化 `36.62%`、净收益 `+415.33%`、日线最大回撤 `-12.64%`。早期段 / 近期段 `1.578 / 2.414`、容量上限 `673,551 U` 与阶段二十七 / 二十八
    登记第 0.1 节的核对相同（本轮未改写）。
  - `p26_t3_5y`（`reports/portfolio/p26_t3_5y/`）：`0.08%` 档夏普 `1.03`、总收益 `+98.49%`、最大回撤 `-13.94%`；`0.15%` 档 `0.87`。早期段 /
    近期段 `0.723 / 1.344` 与阶段二十六登记的核对相同。
  - 三套面板都在：`outputs/p13a_dev_panels/{panel,aux_panel}`、`outputs/p25_dev_carry_5y_panels/{panel,spot_panel,metrics_panel}`、
    `outputs/p23_dev_batch2_panel/market_1h.parquet`（`56,232` 行 = `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`，7 列）。
  - 本机：16 逻辑核、66 GB 内存、RTX 3060 6 GB；空闲。

### 0.2 研发团队对 Phase 28 的验收与裁定（执行指令开头一段，照录）

研发团队已完成对 Phase 28（`feat/p28-multiscale-native` @ `325dce8`）的终审验收，结果 **全票通过**（10.6 小时一气呵成、一次性游离 HEAD Gate 1 v4
干净通过），并对你 `PHASE28_REGISTER.md` 全部待确认事项作出正式书面裁定：

1. 批准将 `feat/p28-multiscale-native`（`325dce8`）合入 `main`；
2. 全部认可 `K28-1 ~ K28-17` 及追加 1–3 口径（含多周期主键对齐不核对跨度各异的 `y_true`、`head_24h` 门控权重 `[1, 0, 0]` 定义）；
3. 认可 `dsr.scan_dev_runs` 延续只扫 `reports/indep_ai/` 一级目录的既有口径，不回改历史试验池。

## 1. 背景与基线事实

- **独立 AI 线冠军**：`p28_mh_24_168_7030`（70% 24H + 30% 168H 信号层零重训融合）`1.708 / 0.15% 1.532 / Maker 1.835 / 极差 0.079 / 换手 52.0×`；
  14 维长周期 OHLCV 特征与 `55k` 参数扩容在阶段二十八被证实增加方差 / 稀释 28 维核心信噪比。
- **联合账户冠军**：`Q_v2`（`p24_q_regd_10_net` 近期 `2.309 / -11.73%`；`p26_q_v2_5y` 5 年 `1.996 / +415.33% / -12.64%`；容量 `673,551 U`）。
- **外部跨市场维度的空白**：Phase 22-A（Batch 2）只引入了 Deribit DVOL + Coinbase + DefiLlama 稳定币三个外部维度；全球 TradFi 流动性
  （VIX / 美债利率 / 美元 / 高收益信用利差 / 纳指）、Binance 币本位季度交割合约期限结构、Deribit 对 Binance 的跨所资金费剪刀差、链上全网
  DeFi TVL 与 DEX 现货活动都还没有接入。
- **组合内的空白**：`Q_v2` 的 AI 与 Carry 几乎零 BTC Beta，唯一方向腿是 4H CTA；阶段二十四与二十六的分支柱体检显示低 `R_t` 期 CTA 强、
  高 `R_t` 期 AI + Carry 强（近期窗三分位夏普 `3.819 / 1.380 / 0.298`，5 年窗 `1.370 / 0.972 / 0.900`），尚未在纯规则组合层做零搜参验证。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - Batch 2 的采集 / 发布机制 `src/data_ext/batch2.py`（断点续传、带证据的发布日志、覆盖缩减与丢键拒发布、读回闸门、显式恢复 / 清理）
    按数据集名硬编码，Batch 3 的数据集不能直接套用——落地方式见 K29-2。
  - 市场级面板导出 `src/joint/data_ext_adapter.py::build_p23_dev_batch2_panel`（先做发布完整性核验、落盘前后封存断言、读回核对）。
  - R0_DEF 的独立实现 `src/portfolio/regime.py` 与 `src/indep_ai/batch2_features.py`（365 日因果经验百分位、`n < 90` 不参与、`< 2` 取中性）。
  - 统一账户的 Regime 叠加 `src/portfolio/tri_pillar.py` / `tri_pipeline.py`（`regime_overlay`：引擎只把新开仓目标权重乘 `m_t`）。
  - 零重训格运行器 `src/indep_ai/cells.py`（`Cell27` / `Cell28` 的 D + Regime 覆写口径）与 `window.batch2_feature_groups` 的解析（`pipeline.load_params`）。
  - 联合层 `src/joint/quad_pillar.py` / `quad_p24.py` / `quad_p27.py`（腿、预算键、`extra_ai_legs`、阶段标签）。

## 2. 红线与铁律

- **盲测集绝对封存**：`2026-06-01 00:00 UTC` 起的全部数据（封存盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+`）一个字节不读、
  一个字节不落盘；Batch 3 四个外部接口响应里 `≥ 2026-06-01` 的记录在内存里丢弃、经 `assert_before_seal` 之后才落盘；全部面板物理止于
  `2026-05-31 23:00 UTC`；`blind_test_unseal: false`。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、
  `configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **AST 字面量红线**：`src/macro_timing/`、`src/indep_ai/`、`src/portfolio/`、`src/carry/`、`src/stat_arb/` 的任何文件（含 docstring 与注释）不出现
  `src.joint` / `src.data_ext` 字面量；全仓库仍然只有 `src/joint/data_ext_adapter.py` 允许导入 `src.data_ext`；下层令牌锁（`outputs/` 等）照旧。
- **默认关闭、零回归**：全部新开关（`cta_inverse_r_scale` / `oi_dvol_gate_min_pct` / `tradfi_guard`、`trading.regime_scale_mode: r1_b3_defensive`、
  `window.batch2_feature_groups` 的 `b3_core`、联合层 `macro_leg`）代码缺省关闭 / `None` / `false`，全关时 Phase 9 ~ 28 的已入库结果逐位零回归。
- **零调参、各只跑一次**：每场正式实验（采集、回测、格、训练、联合运行、审计）只跑一次；看到任何结果之后不改阈值、不换种子、不追加未登记的
  实验。条件触发的运行未达触发条件**严禁补跑**，达触发条件**必须跑齐**。
- **绝不重复已证伪路线**：不堆 OHLCV 特征、不扩 MLP、不碰统计套利 / 中市值 / 4H–8H / `CS_BASIS` / ETF 流。
- **资源红线**：联合运行一律串行（至多 1 个联合进程）；同一数据源并发 ≤ `configs/data_ext.yaml` 的 `workers`（≤ 4）；每完一轨立即提交并推送
  `origin/feat/p29-cross-market-orthogonal`。
- **Classic 主晋级公平**：全部 `Q_v3` 竞争与晋级门禁 `spot_collateral_ratio: 0.0`。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。

## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存、窗口与通用常数（`phase29_matrix.yaml` 的 `seal_policy` / `runtime_budget`）

| 项 | 取值 |
| :--- | :--- |
| 开发池右端 | `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00`；全部轨道零读取 |
| 纯规则 5 年窗 | `2021-03-01 ~ 2026-05-31`（1,918 天）；早期段 `2021-03-01 ~ 2023-11-30`、近期段 `2023-12-01 ~ 2026-05-31` |
| AI 线窗口 | 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，`strict_v2`，9 种子 3 组（与阶段二十三 `p23_lgbm_pm` 同一套） |
| 联合账户窗口 | 近期 `2023-12-01 ~ 2026-05-31`（913 天）；完整 5 年 `2021-03-01 ~ 2026-05-31`（1,918 天） |
| 成本档 | 纯规则与联合账户：基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`；另报 1H 触价回退 Maker 档。AI 线：`0.08%` 基准、`0.15%` 压力、Maker |
| 工期 | 15 小时预算、规划墙钟约 10.6 小时（纯 CPU + 限速网络采集）；必跑 GPU 训练 0 场；联合进程至多 1 个并发；下载并发 ≤ 4；每轨收口即推送 |
| 配对 Bootstrap | 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间 |

### 3.2 Track 1 · Batch 3 四大免费跨市场数据源（规格书第 1 节）

| 源 | 端点 | 窗口 | 因果滞后 | 派生列 |
| :--- | :--- | :--- | :--- | :--- |
| 源 1 `fred_macro_1d` | `fredgraph.csv?id=` 六条序列 `VIXCLS / DGS10 / DGS2 / DTWEXBGS / BAMLH0A0HYM2 / NASDAQCOM` | `2019-01-01 ~ 2026-05-31` | 正式 `T−2` 自然日（`available_time = obs_date + 2d 00:00 UTC`），另留 `T−3` 对照列 | `vix_level`、`vix_chg_20d`、`dxy_chg_30d`、`hy_oas_level`、`hy_oas_chg_30d`、`us10y_chg_30d`、`us_curve_10y_2y`（`DGS10 − DGS2`）、`nasdaq_ret_30d` |
| 源 2 `binance_cm_quarterly_1h` | S3 `data/futures/cm/monthly/klines/` 的 `^(BTCUSD\|ETHUSD)_\d{6}$` 月度归档（`.CHECKSUM` 核对） | `2020-09 ~ 2026-05-31 23:00` | `available_time = open_time + 1h`（已闭合 K 线） | `btc_q_front_basis_ann`、`btc_q_next_basis_ann`、`btc_term_slope`（`next − front`）、`eth_q_front_basis_ann`、`eth_btc_basis_spread`；`DTE = (expiry_utc − close_time) / 24h ∈ [14.0, 180.0]`，`basis_ann = (F / S − 1) × 365 / DTE`，截断 `±1.50` |
| 源 3 `deribit_perp_funding_1h` | Deribit `public/get_funding_rate_history`，`BTC-PERPETUAL / ETH-PERPETUAL` | `2020-01-01 ~ 2026-05-31 23:00` | `available_time = timestamp` | `deribit_binance_btc_fund_spread_24h`、`deribit_binance_btc_fund_spread_7d`、`deribit_binance_eth_fund_spread_7d`（Deribit `interest_1h` 之和 − Binance 同期已结算资金费之和） |
| 源 4 `defillama_onchain_1d` | `api.llama.fi`：`/v2/historicalChainTvl`、`/v2/historicalChainTvl/Ethereum`、`/v2/historicalChainTvl/Solana`、`/overview/dexs?excludeTotalDataChart=false&excludeTotalDataChartBreakdown=true` | `2020-01-01 ~ 2026-05-31` | 正式 `T−1`（`available_time = snap_date + 1d 00:00 UTC`），另留 `T−2` 对照列 | `defi_tvl_chg_30d`、`sol_eth_tvl_ratio_chg_30d`、`dex_vol_chg_30d`（7 日均量相对 30 日前 7 日均量的对数变化） |

限速：FRED `2 req/s`、Deribit `4 req/s`、DefiLlama `2 req/s`；季合约归档沿用 `configs/data_ext.yaml` 的 Binance 设置。
导出面板 `outputs/p29_dev_batch3_panel/macro_1h.parquet`（合并 Batch 2 市场级列 + Batch 3 全部新列，时间轴 `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`，
硬断言 `max(timestamp) < DEV_SEALED_FROM`）；审计报告 `reports/data_ext/batch3_audit.{md,json}`。

### 3.3 Track 2 · 纯规则正交支柱 D `src/macro_timing/`（规格书第 2 节）

- 标的 `BTC/USDT:USDT`、`ETH/USDT:USDT` 永续；每日 `00:00 UTC` 决策（另报 6 个 UTC 相位与 FRED `T−2` 对 `T−3` 滞后敏感性）；20 日（480h）已实现
  波动率倒数定仓、BTC / ETH 各占一半风险预算、目标组合年化波动 `12%`、单币权重上限 `±0.60`、总杠杆上限 `1.00×`、同向防抖死区 `0.05`、缺线 24h
  强平、真实资金费结算、5 档成本 + 1H 触价回退 Maker、逐小时账务恒等式误差 ≤ `1e-12`。
- 全部外部指标采用与 `R0_DEF` 完全一致的零自由参数 **365 日因果滚动经验百分位**（窗口 `[t − 365d, t − 1d]`，最少 `90` 个观测，有效指标 `< 2`
  取中性 `0.50`）。
- 四场（矩阵 `track2_macro_timing_pillar.mandatory_runs`）：

| 运行 | 合成得分与规则 |
| :--- | :--- |
| `p29_macro_liq_ls` | `M_t` = 等权平均 6 个带符号因果分位：`stable_mcap_chg_30d (+)`、`defi_tvl_chg_30d (+)`、`cb_btc_prem_z_168h (+)`、`dxy_chg_30d (−)`、`vix_chg_20d (−)`、`nasdaq_ret_30d (+)`；`≥ 0.60` 持多 BTC+ETH，`≤ 0.35` 持空，持多跌破 `0.45` 平仓，持空升破 `0.55` 平仓 |
| `p29_macro_liq_lo` | 同 `M_t`，Long-Only / Cash：`≥ 0.55` 持多，`≤ 0.45` 平至空仓 |
| `p29_macro_deriv_curve` | `D_t` = 等权平均 4 项因果分位：`btc_iv_rv_spread (+)`、`btc_q_front_basis_ann` 的温和变换 `min(pct, 1.0 − 5.0 × max(0, pct − 0.90))`、`eth_btc_dvol_spread (−)`、`deribit_binance_btc_fund_spread_7d (+)`；状态机同 `liq_ls` |
| `p29_macro_hybrid_trend` | `T_{t,s} = ½ tanh(r_30d / (σ_30d + 1e−8)) + ½ tanh(r_90d / (σ_90d + 1e−8))`；`T ≥ 0.20` 且 `M_t ≥ 0.45` 开多，`T ≤ −0.20` 且 `M_t ≤ 0.55` 开空；动量翻零（多 `< 0.0` / 空 `> 0.0`）或 `3.0 × ATR_20d` 日线追踪止损即平仓 |

- **`K_MACRO29`（五条全满足；多者过线取 5 年 `0.08%` 净夏普最高者为 `Macro_best`）**：① 5 年 `0.08%` 净夏普 `≥ 0.90`；② 近期段 `≥ 0.80`；
  ③ 5 年日线最大回撤 `≤ 18.0%` 且 `0.15%` 档 `≥ 0.75`；④ 年化单边换手 `≤ 30.0×`；⑤ 与 `REGIME_D`（21 折全窗）和 `p26_t3_5y`（5 年全窗）日收益
  相关性双双 `|ρ| ≤ 0.35`。

### 3.4 Track 3 · 跨双时代组合杠铃 + TradFi 压力防御（规格书第 3 节）

| 运行 | 默认全关的零参数开关 |
| :--- | :--- |
| `p29_t3_barbell_cta` | `cta_inverse_r_scale`：`m_cta = clip(1.50 − R_t, 0.50, 1.00)` 乘在 CTA 仓位缩放上，上限仍为 `1.00×` |
| `p29_t3_barbell_oi` | `oi_dvol_gate_min_pct = 0.33`：`btc_dvol_chg_24h` 的 365 日因果分位 `≥ 0.33` 才允许 OI_Rev 开新仓（缺失时中性放行；平仓 / 止损不受限） |
| `p29_t3_barbell_both` | 同时启用上述两项 |
| `p29_t3_tradfi_guard` | `S_tradfi = mean(pct(−VIX), pct(−HY_OAS), pct(−DXY_30d))`，`clip(0.50 + S_tradfi, 0.50, 1.00)` 对 CTA + OI_Rev 做防御缩放 |

- **`K_BARBELL29`（相对 5 年基线 `p26_t3_5y`；必须早晚双时代同涨；多者过线取 5 年 `0.08%` 净夏普最高者为 `Barbell_best`）**：
  ① 早期段 `0.08%` 净夏普严格 `> 0.723`；② 近期段严格 `> 1.344`；③ 5 年 `≥ 1.10` 且 `0.15%` 档 `> 0.869`；④ 5 年日线最大回撤浅于 `-13.94%`
  （或卡玛提升 `≥ +0.15` 且回撤 `≤ 14.0%`）。

### 3.5 Track 4 · Batch 3 升级 AI 线、双窗 `Q_v3` 与容量审计（规格书第 4 节）

- **Track 4A**：`R1_B3` = `R0_DEF` 的 4 指标 + `vix_level (−)`、`dxy_chg_30d (−)`、`btc_term_slope (+)`、`defi_tvl_chg_30d (+)` 共 8 指标的 365 日因果分位
  均值 `R_b3`，防御式 `clip(0.50 + R_b3, 0.50, 1.00)`；两个零重训格 `p29_ai_r1b3_24h`（`outputs/p23_blend_base_v2_r1` + D `0.5×` + `R1_B3`，对照
  `REGIME_D 1.644`）、`p29_ai_r1b3_mh7030`（`outputs/p28_mh_24_168_7030` + D `0.5×` + `R1_B3`，对照 `1.708`）；一场 CPU 训练 `p29_lgbm_b3_24h`
  （`28d + pack_p(3) + pack_m(5) + b3_core(4) = 40d`，`hold 24 / purge 24`，`entry 0.0020 / exit 0.0004`，对照 `p23_lgbm_pm 1.574`）。
- **`K_AI29`**：① 21 折 `0.08%` 净夏普 `> 1.644` 且严格高于其对应的 `R0_DEF` 版本（`r1b3_24h > 1.644` 或 `r1b3_mh7030 > 1.708`）；② `0.15% ≥ 1.47`；
  ③ 近 10 折 `≥ 2.00`；④ 换手 `≤ 60×`；⑤ 种子组极差 `≤ 0.25`；⑥ 与 `T3` 的 `|ρ| ≤ 0.15`。过线最优者记 `AI29_best`。
- **Track 4B（Classic，`spot_collateral_ratio: 0.0`）**：`p29_q3_macro`（`K_MACRO29` 过线：第 5 支柱 `macro_leg = Macro_best`，预算 `0.50×`）、
  `p29_q3_barbell`（`K_BARBELL29` 过线：规则腿换用 `Barbell_best`）、`p29_q3_r1b3`（`K_AI29` 过线：AI 腿换用 `AI29_best`，`1.00×`）、
  `p29_q3_full`（≥ 2 项过线：合体）、`p29_q3_best_mk`（任一近期 `Q_v3` 存在：胜出者的 1H 触价回退 Maker 核验）、`p29_q3_best_5y`
  （胜出者的完整 5 年窗 + `bar_touch_fallback`）。`macro_leg` 只在 `K_MACRO29` 过线时才接入 `src/joint/quad_pillar.py`（默认关闭；共享同一现金池、
  `2.2×` 保证金上限、`all_perp_deleverage`、跨支柱内部轧差与 1H 触价回退 Maker，预算缩放 `0.50×` = 目标年化波动 `6%`、杠杆上限 `0.50×`）。
- **`Q_v3` 五条晋级门禁（纯开发窗、Classic 口径）**：① 近期 913 天 `0.08%` 跨组中位净夏普 `> 2.309` 且年化 `≥ 42.68%`；② 近期日线最大回撤浅于
  `-11.73%`（或卡玛提升 `≥ +0.30` 且回撤 `≤ 12.0%`）；③ 近期 `0.15%` 档 `≥ 2.041` 且触价 Maker 档 `≥ 2.375`；④ 5 年 `0.08%` 净夏普 `≥ 1.996` 且早期段
  不退步超过 `0.05`（`≥ 1.528`）；⑤ 最低保证金率 `≥ 35%`、近期降杠杆触发 `≤ 6` 次、游离 HEAD Gate 1 v4 干净通过且封存零越界。
- **Track 4C 容量审计**：对晋级 `Q_v3`（五条全过；否则回落 `p24_q_regd_10_net`）做 `1k / 10k / 100k / 500k / 1M USDT` 平方根冲击
  （`0.50 × σ_1h × sqrt(p)`）审计，可接受净夏普衰减上限 `0.15` → `reports/joint/phase29_cross_market_orthogonal/capacity_audit.{md,json}`。

## 4. 实验矩阵与工程口径

### 4.1 矩阵

Track 1 的 `track1_batch3_external_data.sources`、Track 2 的 `track2_macro_timing_pillar.{trading_params,mandatory_runs,pass_gate_k_macro29}`、
Track 3 的 `track3_cross_regime_barbell.{mandatory_runs,pass_gate_k_barbell29}`、Track 4 的 `track4_ai_and_joint_q_v3.{r1_b3_indicators,track4a_ai_runs,
pass_gate_k_ai29,track4b_joint_conditional_runs,track4c_capacity_audit}` 与 `promotion_gates_q_v3_dev_only` 逐项见第 3.2 ~ 3.5 节的表。触发判定的
机械结果分别写 `reports/macro_timing/phase29_macro/trigger.json`、`reports/portfolio/phase29_barbell/trigger.json`、
`reports/indep_ai/phase29_b3/trigger.json`。

### 4.2 工程口径（工程侧为落地而取，任务包没有写明或写法有出入；请研发团队确认）

- **K29-1 工作副本**：主检出直接工作（第 0.1 节）。
- **K29-2 Batch 3 采集与发布层的落地方式**：新模块 `src/data_ext/batch3.py` **复用** `batch2.py` 里与数据集无关的叶子——采集单元 / 结果、断点续传
  下载（状态不是 `ok` / `missing` 才请求、原始快照原子写、失败记 `failed` 不中断其余单元、`SealBreach` 整组结束时抛出）、分页切分、封存断言、
  退避重试的 HTTP 客户端、SQLite 状态库、原子写、发布锁、发布日志读写、内容证据的规范键与摘要、暂存目录的改名 / 删除；**数据集相关的发布层**
  （独立暂存目录整体重建 → 先登记逐文件内容证据再两次改名 → 提交后按证据自动删除旧版；覆盖缩减 / 丢上一版已有的键即拒发布；读回只过只读闸门、
  不完整就拒绝；显式的恢复与清理）按「每个数据集一份落地规格（唯一键、Schema、时间列、分区规则、状态库键 ↔ 采集单元、原始页解析器）」表驱动地
  移植进 `batch3.py`，口径与 Batch 2 第三轮独立验收后的版本相同；**`batch2.py` 零改动**（它的发布层按数据集名硬编码，直接套用要改它的登记表）。
  落盘根 `data_ext/batch3/`：自己的 `_state.sqlite`、`_manifest/`、`raw/`、四个数据集目录及各自的发布日志与暂存区，不入库。CLI
  `scripts/data_ext/ingest_batch3.py`（`--sources all|fred|cm|deribit|defillama`、`--proxy`、`--smoke-test`、`--check-raw`、`--check-publication`、
  `--recover-publication`、`--cleanup-publication`）。发布被拒 → 退出码 1、上一版原样保留。
- **K29-3 源 1 FRED**：请求带 `cosd=2019-01-01&coed=2026-05-31`；CSV 两列 `DATE,<SERIES>`；FRED 的缺值记号 `.` 记 NaN；响应里 `observation_date ≥
  2026-06-01` 的行在内存里丢弃后才落盘（任务书铁律 1）；`available_time = obs_date + 2 个自然日 00:00 UTC`（正式）与 `available_time_lag3 =
  obs_date + 3 个自然日`（敏感性对照）；每条序列一个采集单元（键 `<SERIES>/all`，状态 `ok` 后续跑不再请求）。周末 / 节假日不插值：使用侧按
  `available_time ≤ t` 取最近一条已发布观测（as-of）。派生列：`vix_chg_20d = VIX_t / VIX_{t−20 观测} − 1`（按观测序号回看 20 个观测；不足记 NaN）、
  `dxy_chg_30d` / `hy_oas_chg_30d` / `us10y_chg_30d` 同法（30 个观测）、`nasdaq_ret_30d` 同法、`us_curve_10y_2y = DGS10 − DGS2`（同一观测日）。
  回看按「观测序号」而不是自然日（FRED 的日频序列只在交易日有观测，按自然日回看会跨过整段节假日）。
- **K29-4 源 2 Binance CM 季度合约**：S3 列举与下载复用 `src/data_ext/vision.py` 的列举端点与 CDN（与 Batch 2 源 1 同一通道），季度合约
  `^(BTCUSD|ETHUSD)_\d{6}$` 的全部自然月归档；基准 `S_t` 取任务书两个可选基准里的第一个——同路径的永续 `BTCUSD_PERP` / `ETHUSD_PERP` 归档
  （同一数据源、同样与桶里的 `.CHECKSUM` 核对 sha256）；到期时刻 = 合约代码里的交割日 `08:00 UTC`（Binance COIN-M 季度合约的交割时刻）；
  每个 (合约, 自然月) 一个单元（404 记 `missing`）。每个小时只用 `DTE ∈ [14.0, 180.0]` 的有效合约，按到期日升序取最近合约为 `front`、次近为
  `next`；`basis_ann = clip((F_close / S_close − 1) × 365 / DTE, −1.50, +1.50)`（同小时的永续收盘作 `S_close`）；`btc_term_slope = next − front`、
  `eth_btc_basis_spread = eth_front − btc_front`。审计另报永续收盘对开发面板 `BTC/USDT:USDT` 收盘的比值中位数（只描述）。
- **K29-5 源 3 Deribit 资金费**：`public/get_funding_rate_history`，每页 720 小时（闭区间，与 Batch 2 的 `hourly_pages` 同一切页函数）、两端都含；
  响应字段名以接口实测为准、写进追加记录（任务书称 `interest_1h`）；`available_time = timestamp`。Binance 侧取开发面板里 `BTC/USDT:USDT` /
  `ETH/USDT:USDT` 的 8 小时结算资金费率，`[t − 24h, t)` / `[t − 168h, t)` 内已结算费率之和；剪刀差 = Deribit 之和 − Binance 之和。
- **K29-6 源 4 DefiLlama**：四个端点各一个采集单元（键 `<名>/all`）；响应里 `date ≥ 2026-06-01` 的行在内存里丢弃后才落盘；
  `available_time = snap_date + 1 个自然日 00:00 UTC`（正式）与 `+ 2 个自然日`（敏感性对照列）。`dex_vol_chg_30d = log(mean(最近 7 日) /
  mean(30 日前的 7 日))`；`sol_eth_tvl_ratio_chg_30d = (SOL / ETH)_{t} / (SOL / ETH)_{t−30d} − 1`；`defi_tvl_chg_30d = TVL_t / TVL_{t−30d} − 1`
  （不足 30 日记 NaN）。
- **K29-7 弹性降级**：四源独立拉取并记录状态。某源全部单元重试耗尽 / `403` / `429` → 采集状态「免费渠道不可获得」并在汇总里标 `UNAVAILABLE`；
  面板导出对「免费渠道不可获得」的源跳过发布核验（没有正式目录不是「不完整」）并把它对应的全部列记 NaN、`<列名>_avail = 0`，其余已落盘源照常做
  发布完整性核验；所有合成得分按 `n_active ≥ 2` 取因果均值。单源里个别单元 `missing` / `failed` 如实记「已部分下载」，不阻塞其余源与后续轨道。
  四个源全部不可获得时面板导出报错退出，Track 2 / 3 的 `tradfi_guard` / Track 4A 如实记「无法执行、未跑」，不补算。
- **K29-8 面板导出与审计**：`src/joint/data_ext_adapter.py::build_p29_dev_batch3_panel(data_ext, out_dir)`：时间轴 `2020-01-01 00:00 ~
  2026-05-31 23:00 UTC`（56,232 小时，与 Batch 2 市场级面板同一轴）；每一列在时点 `t` 的值只用 `available_time ≤ t` 的记录（小时频源取
  `[t − 1h, t)` 已闭合 K 线；日频源按滞后后的可用日 as-of）；合并 Batch 2 市场级面板的 7 列（`outputs/p23_dev_batch2_panel/market_1h.parquet`，
  只读）；落盘前后断言 `max(timestamp) < DEV_SEALED_FROM`，读回的行数与列与落盘前一致；`out_dir` 不得是数据目录或受保护的面板目录。审计
  `scripts/data_ext/audit_batch3.py`（`--gate-1` / `--repo-root`，封存或因果断言失败即退出码 2、不写报告）→ `reports/data_ext/batch3_audit.{md,json}`：
  逐源覆盖率与质量、全时点 `max(available_time − t) ≤ 0` 因果证明、对 28 维同源特征与 Batch 2 候选的 Spearman 正交矩阵（调用
  `batch2_reference` 的逐位复刻定义）、对 BTC 7d / 30d 收益与既有四条策略基准档日收益的只读三分位体检。
- **K29-9 `src/macro_timing/` 的结构**：`__init__.py` / `signals.py` / `backtester.py` / `pipeline.py` / `report.py`；只依赖标准库、`numpy`、`polars`、
  `src.config`、`src.judge`。365 日因果经验百分位与 `R0_DEF` 同一算式（`[t − 365d, t − 1d]`、`p = (#小于 + 0.5 × #等于) / n`、`n < 90` 该指标不参与、
  有效指标 `< 2` 取中性 `0.50`），在 `signals.py` 独立复刻，单测对照 `src/portfolio/regime.py` 的同名函数最大绝对差 0。
- **K29-10 决策时点的取数**：每日 `phase:00 UTC`（正式 `00:00`，另报 `04 / 08 / 12 / 16 / 20`）；市场级指标取 Batch 3 面板里 `timestamp = t` 的那一行
  （该行只含 `available_time ≤ t` 的信息）；BTC / ETH 永续 1H K 线与资金费取 `outputs/p13a_dev_panels/panel`（只读，读入硬断言封存）；决策后的
  成交在 `t` 的开盘价（与 5 年纯规则腿同一口径）。
- **K29-11 账户与定仓**：初始权益 `1.0`（与 `p26_t3_5y` 同）；`σ_s` = 决策时点前 480 小时 1H 对数收益的年化波动（样本标准差 × `√8760`，不足 480
  个有效收益记 NaN → 该币不开新仓、已有持仓按原权重持有）；每个币的风险预算 = 目标组合年化波动 `12%` 的一半，`|w_s| = min(0.60, 0.06 / σ_s)`，
  方向由状态机给；两腿名义之和超过 `1.00` 时等比缩到 `1.00`；同向调仓死区 `0.05`（新旧目标同号且差的绝对值 `< 0.05` → 不调仓，持仓顺延）；
  缺线 24 小时强平；资金费按面板的真实费率逐结算期收支；逐小时盯市，账务恒等式误差 ≤ `1e-12`；5 档成本单边 `[0.05, 0.08, 0.10, 0.15]%` +
  1H 触价回退 Maker（常规 `0.03%`、紧急 `0.08%`，与 5 年纯规则腿同一 Maker 档）。年化单边换手 = 成交名义合计 / 初始权益 / 年数。窗口
  `2021-03-01 ~ 2026-05-31`，窗口之前的 480 小时只用于预热。
- **K29-12 四场的状态机与门控**：逐字按规格书 2.2；`p29_macro_liq_lo` 与 `p29_macro_hybrid_trend` 的 `M_t` 与 `p29_macro_liq_ls` 同一组 6 指标；
  `σ_30d / σ_90d` = 对应窗口内日对数收益的样本标准差（`r_30d / r_90d` 是同一窗口的累计对数收益）；`ATR_20d` = 最近 20 个完整自然日的真实波幅
  （`max(high − low, |high − 前收|, |low − 前收|)` 之和的均值，按日聚合）；追踪止损在每个整点用最近一根已闭合小时 K 线的收盘对持仓期间的最高 /
  最低收盘判定（比只在日度决策时检查更保守），触发即在下一小时开盘平仓。
- **K29-13 Track 2 的落盘与触发**：每场 `reports/macro_timing/phase29_macro/runs/<运行>/{config_snapshot.yaml,summary.json,summary.md}`；汇总含
  5 档 + Maker、6 相位、FRED `T−2`（正式）/ `T−3` 两套滞后、早期 / 近期 / 全期、换手、与 `REGIME_D`（按集成组代号配对的 21 折全窗日收益 Pearson，
  三个配对取中位数）和 `p26_t3_5y` 的相关性；`trigger.json` 机械判定 `K_MACRO29` 五条，多者过线取 5 年 `0.08%` 净夏普最高者为 `Macro_best`。
- **K29-14 Track 3 的三个开关**全部默认关闭，接线点与阶段二十四的 `regime_overlay` 相同：统一账户层算出逐小时乘数交给引擎，引擎只把**新开仓的目标
  权重**乘上去（平仓 / 止损 / 已有持仓不受限）；全关时 `p26_t3_5y` 的汇总逐字节复现（单测 + 一次零回归重放）。`cta_inverse_r_scale` 的 `R_t` =
  `R0_DEF` 的合成得分（Batch 2 市场级面板、DefiLlama `T−1`）；`oi_dvol_gate_min_pct` 读同一面板的 `btc_dvol_chg_24h` 365 日因果分位，缺失
  （DVOL 自 `2021-03-24` 起、或历史不足 90 日）时中性放行；`tradfi_guard` 读 Batch 3 面板的 `vix_level / hy_oas_level / dxy_chg_30d`（`n < 90`
  不参与、有效 `< 2` 取 `0.50`）。面板路径由配置给定：前两个复用 `portfolio.regime_market_panel`，`tradfi_guard` 另读
  `portfolio.batch3_market_panel`。
- **K29-15 Track 3 的四场** = `configs/portfolio/p26_t3_5y.yaml` 只改运行名与对应开关，面板 `outputs/p25_dev_carry_5y_panels`、窗
  `2021-03-01 ~ 2026-05-31`；落盘 `reports/portfolio/phase29_barbell/runs/<运行>/`；早期段 / 近期段按 3.1 节切；`trigger.json` 机械判定
  `K_BARBELL29`（卡玛 = 年化 ÷ 最大回撤的绝对值）。
- **K29-16 Track 4A 的 `R1_B3` 与 `b3_core`**：新模块 `src/indep_ai/batch3_features.py`（只读 Batch 3 面板，读入硬断言封存）；
  `trading.regime_scale_mode: r1_b3_defensive`（新取值，缺省仍是关闭）= 8 指标因果分位均值 `R_b3`、`clip(0.50 + R_b3, 0.50, 1.00)`，插入点与
  `defensive` 相同（`map_targets` 内与 `vol_scale` 同一步）；`window.batch2_feature_groups` 追加组名 `b3_core`（4 列 = `vix_level / dxy_chg_30d /
  btc_term_slope / defi_tvl_chg_30d`，按样本决策时点 `t` 取面板 `timestamp = t` 的行，追加在既有表格特征之后、走 `TableScaler`）。
- **K29-17 Track 4A 的两个零重训格**沿用阶段二十七 / 二十八的 D + Regime 覆写口径（`Cell29`）：规则 = 预测来源入库时的 `trading` 段 +
  `trading.resize_fraction: 0.5` + `trading.regime_scale_mode: r1_b3_defensive`；5 档成本 × 6 相位全量重放；落盘 `reports/indep_ai/phase29_b3/runs/<格>/`，
  逐单明细 `outputs/p29_b3_cells/<格>/`（不入库）。
- **K29-18 `p29_lgbm_b3_24h` 的配置** = `configs/indep_ai/p23_lgbm_pm.yaml` 只改 `run.name` 与 `batch2_feature_groups: [pack_p, pack_m, b3_core]`
  （40 维）；`entry 0.0020 / exit 0.0004`、`hold 24 / purge 24`、9 种子 3 组、`run.fold_cache: true` 都已是 `p23_lgbm_pm` 的值（核对过）；纯 CPU，
  `scripts/run_phase9_indep_ai.py --config configs/indep_ai/p29_lgbm_b3_24h.yaml`，落盘 `reports/indep_ai/p29_lgbm_b3_24h/`。
- **K29-19 `K_AI29` 的取数**：候选 = 两个格 + 一场训练（3 个）。① 跨集成组中位 `0.08%` 净夏普 `> 1.644` 且严格高于各自的对照（`p29_ai_r1b3_24h`
  对 `REGIME_D` 的 `1.6438`、`p29_ai_r1b3_mh7030` 对 `p28_mh_24_168_7030` 的 `1.7081`、`p29_lgbm_b3_24h` 对 `p23_lgbm_pm` 的 `1.5741`——训练场没有
  Regime 版本，它的对照是同一骨架的 36 维场）；② `0.15%` 档中位 `≥ 1.47`；③ 近 10 折（`2023-12-01 ~ 2026-05-31` 的日收益净夏普，跨组中位）
  `≥ 2.00`；④ 年化单边换手（按初始权益归一化、跨组中位）`≤ 60×`；⑤ 种子组极差（三组 `0.08%` 档 `max − min`；格的三个集成组账本同法）
  `≤ 0.25`；⑥ 与 `p23_ref_t3_dev` 的 `|ρ| ≤ 0.15`（与阶段二十三第五项同一函数；T3 缺证时不可判定、不算通过）。`AI29_best` = 过线者里 `0.08%`
  中位最高者（同分取登记顺序靠前）。
- **K29-20 Track 4B 的机械触发**：`K_MACRO29` 过线 → 实现默认关闭的 `macro_leg` 并跑 `p29_q3_macro`；`K_BARBELL29` 过线 → `p29_q3_barbell`
  （`Q_v2` 的规则腿换用 `Barbell_best` 的开关组合）；`K_AI29` 过线 → `p29_q3_r1b3`（AI 腿换用 `AI29_best`：格 → 组级预测 + 格的覆写键；训练场 →
  `outputs/<运行名>/predictions_g*.parquet`）；过线 ≥ 2 项 → `p29_q3_full`；存在任一近期窗 `Q_v3` → `p29_q3_best_mk` 与 `p29_q3_best_5y`
  （`best_p29_q3_recent` = 全部已跑的近期窗场（不含 `_mk` / `_5y` 衍生场）里 `0.08%` 档跨组中位净夏普最高的一场）。未触发的不补跑。全部 Classic
  `spot_collateral_ratio: 0.0`、`internal_netting: true`、`all_perp_deleverage`，严格串行。
- **K29-21 晋级门禁与容量审计的取数**：与阶段二十八 K28-15 逐项相同（中位集成组账块的降杠杆触发与最低保证金率；卡玛 = 年化 ÷ 日线最大回撤的
  绝对值；④ 只对跑过 5 年窗的候选判定；容量审计取 `0.08%` 档净夏普居中的集成组、全部成交腿计入、平方根冲击 `0.50 × σ_1h × sqrt(p)`）；
  审计对象 = 五条全过的 `Q_v3`，否则回落 `p24_q_regd_10_net`。
- **K29-22 `stage` 标签与路径**：运行名以 `p29_` 开头的汇总一律标阶段二十九；`dsr.PHASES` 追加 `("p29_", "阶段二十九")`；`dsr.scan_dev_runs` 的扫描口径
  不变（只扫 `reports/indep_ai/` 一级目录：两个格在 `phase29_b3/runs/` 子目录、不进试验池，横向对比报告如实注明）；Phase 29 产出的汇总 / 判定 JSON
  里的仓内路径写成相对仓根的 POSIX 路径。
- **K29-23 横向对比模块**：`src/joint/compare_p29.py` + `scripts/compare_phase29.py`（任务书指定联合层）；`JOINT_MODULES` / `JOINT_ALLOWED`
  （含 `src.macro_timing`）/ `P29_JOINT_CONFIGS` 同步。

## 5. 触发规则、预登记晋级门禁与停止条件

- 条件触发只看三份 `trigger.json` 的机械判定：`Macro_best` 存在 → `p29_q3_macro`；`Barbell_best` 存在 → `p29_q3_barbell`；`AI29_best` 存在 →
  `p29_q3_r1b3`；过线 ≥ 2 项 → `p29_q3_full`；存在任一近期窗 `Q_v3` → `p29_q3_best_mk` 与 `p29_q3_best_5y`。未触发的不补跑，触发了的必须跑齐。
- 停止条件：外网源不可达按 K29-7 降级、不阻塞；联合运行全程串行；单场 CPU 训练 / 回测没有额外止损（预算见 3.1）。
- 晋级判定只按第 3.5 节的五条门禁在横向对比报告里给出，单场汇总只描述；不触发盲测解封。

## 6. 交付清单与报告位置

| 产物 | 位置 |
| :--- | :--- |
| Batch 3 采集（不入库） | `data_ext/batch3/`（原始快照、状态库、四个数据集、清单与采集汇总） |
| Batch 3 开发面板（不入库） | `outputs/p29_dev_batch3_panel/macro_1h.parquet` |
| Batch 3 因果审计 | `reports/data_ext/batch3_audit.{md,json}` |
| Track 2 四场回测与触发判定 | `reports/macro_timing/phase29_macro/{runs/<运行>/,trigger.json}` |
| Track 3 四场对照与触发判定 | `reports/portfolio/phase29_barbell/{runs/<运行>/,trigger.json}` |
| Track 4A 两个格、一场训练与触发判定 | `reports/indep_ai/phase29_b3/{runs/<格>/,trigger.json}`、`reports/indep_ai/p29_lgbm_b3_24h/` |
| Track 4B 条件运行（只含触发的场） | `reports/joint/p29_q3_{macro,barbell,r1b3,full,best_mk,best_5y}/` |
| Track 4C | `reports/joint/phase29_cross_market_orthogonal/capacity_audit.{md,json}` |
| 横向对比 | `reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}`（`scripts/compare_phase29.py`） |
| DSR 历史体检 | `reports/indep_ai/dsr_audit/summary.{md,json}`（重生成） |
| Gate 1 记录 | `outputs/_gate1/p29.json`（格式 v4，游离 HEAD 干净检出，0 fail / 0 error / 0 skip） |

## 7. 测试与 Gate 1

- 新增用例：`tests/test_phase29_batch3.py`（封存线 `SealBreach` 拒收、各源因果滞后 `max(available_time − t) ≤ 0`、季度合约 `DTE` 筛选与年化基差
  解析验算、单源不可用优雅降级、带证据的发布 / 拒发布 / 读回闸门、AST 隔离）、`tests/test_phase29_macro_timing.py`（零未来泄漏 `0.0`、365 日因果分位
  对照、温和基差上限变换、追踪止损与账务恒等式 ≤ `1e-12`、AST 隔离）、`tests/test_phase29_barbell.py`（全关逐字节零回归、零未来泄漏 `0.0`、高 / 低分位
  行为断言）、`tests/test_phase29_b3_ai.py`（`R1_B3` 的零泄漏与全关零回归、`b3_core` 的对齐与零泄漏、`Cell29` 的覆写键、触发判定）、
  `tests/test_phase29_compare.py`（横向对比：伪造入库树上的每条判定分支 + 入库复现用例，直接写 `@pytest.mark.historical` 并申请
  `production_rule_sources` 夹具）。
- 同步的登记册：`dsr.PHASES`（及其尾部断言）、`JOINT_MODULES` / `JOINT_ALLOWED` / `P29_JOINT_CONFIGS`、`COST_AWARE_PREFIXES` 与 `p29_` 的显式清单、
  `INDEP_MODULES`（新增 `batch3_features.py` / `compare` 所在层按 K29-23）、配置索引 `configs/*/README.md`。
- 收口顺序：先提交全部 `src/`、`tests/`、`configs/`（含配置索引）→ 游离 HEAD 干净检出上一次性跑 Gate 1 v4（`outputs/_gate1/p29.json`）→
  用该记录生成正式横向对比与容量审计 → 入库复现用例 → 全量档 → 补记本登记、`AGENTS.md`、`PROGRESS.md` 并推送。

## 追加记录

### 追加 1（2026-12-28 12:08 ~ 13:05；Step 0 之后 Track 1 的落盘事实；写于 Track 2 任何一场回测启动之前）

- **接口实测（只读、零落盘，2026-12-28 12:30 前后）**：FRED `fredgraph.csv` 的表头是 `observation_date,<序列>`（不是 `DATE`），`cosd` / `coed` 生效，
  请求窗口内没有封存线之后的行；Deribit `get_funding_rate_history` 的 `result` 直接是行列表（不是 `{"data": […]}`），每行
  `{timestamp, index_price, interest_8h, interest_1h, prev_index_price}`，时间戳在整点、两端都含、720 小时一页实测不截断（2020-02 的 696 小时
  请求返回 696 行）——任务书称 `interest_1h`，与实测字段名一致；DefiLlama 两个 `historicalChainTvl` 端点是 `[{date: 纪元秒, tvl}]`（全网自
  2017-09-26 起），`overview/dexs` 的日度图在 `totalDataChart: [[纪元秒, 成交量], …]`，其余 17 个键都是「当前」统计量（封存之后的信息）——
  `dex_vol` 的原始快照只留截断后的 `{"totalDataChart": […]}`；S3 `data/futures/cm/monthly/klines/` 下 272 个合约目录里匹配季度正则的 52 个
  （`BTCUSD_200925` ~ `ETHUSD_261225`，2020-09 起）+ 永续 `BTCUSD_PERP` / `ETHUSD_PERP`，永续归档延伸到 2026-11——计划只取 `2020-09 ~ 2026-05`
  的月份（单测断言封存线之后的月份一个都不取）。
- **Deribit 时间戳的含义**：首行在请求起点的下一个整点（`01:00`），带 `prev_index_price`（前一小时）与 `index_price`（本小时），即 ``timestamp``
  是该小时资金**已经发生**的时刻，与登记的 `available_time = timestamp` 一致。
- **K29-2 的落地**：`src/data_ext/batch3.py`（1,400 行）复用 `batch2.py` 的 30 余个与数据集无关的叶子；数据集相关的发布层按
  `Landing`（唯一键 / Schema / 时间列 / 分组列 / 原始快照路径规则 / 解析器）表驱动移植，`batch2.py` 零改动。四个数据集的落地规格都是
  「每组一个 Parquet、按唯一键去重保留最后一条、按时间列升序」：FRED 每序列一个文件、COIN-M 每合约一个文件、Deribit 每品种一个文件、
  DefiLlama 每端点一个文件。测试里查出并修掉两处实现缺陷：`cm` 的状态库键逆推原始路径的规则与计划不一致（`Landing.raw_of`，否则
  `--check-raw` 与「依据可信原始页」的核验找不到文件）、`_window_sum` 与网格下标没有对齐（168 小时窗少 168 个槽位）。
- **采集结果（2026-12-28 12:38 ~ 12:44，经本机代理，共 336 秒）**：四源全部「已完整下载并验证」、全部发布且可研究，`complete = usable = True`、
  `degraded = []`。FRED 6 个单元 `9,949` 行（`2019-01-02 ~ 2026-05-31`）；COIN-M `474` 个归档全部 `ok` 且与 `.CHECKSUM` 核对一致、`308,627` 行
  （`2020-09-01 00:00 ~ 2026-05-31 23:00`，50 个季度合约 + 2 个永续）；Deribit `158` 页 `112,302` 行（`2020-01-01 01:00 ~ 2026-05-31 23:00`）；
  DefiLlama 4 个单元 `12,727` 行（TVL 自 2014-02-17 起、DEX 量自 2014-02-17 起，到 `2026-05-31`）。`--check-raw` 四源健康、`--check-publication`
  四源都是验证过的完整版本（依据 `journal`）。逐单元清单 `_manifest/{fred,cm,funding,defillama}.parquet` = `6 / 474 / 158 / 4` 行。
- **导出面板 `outputs/p29_dev_batch3_panel/macro_1h.parquet`**：`56,232` 行 × `52` 列（`timestamp` + Batch 2 市场级 8 列 + Batch 3 列 43 个），
  `5.4 MiB`；逐列因果证明 `max(available_time − t) = 0` 毫秒（38 个派生列全部有证明），四个 as-of 水平列（`vix_level / hy_oas_level /
  defi_tvl_level / dex_vol_level`）各 200 条边界抽样通过、`join_asof` 独立重算最大绝对差 0；重算的 Batch 2 A 类 4 列与阶段二十三面板逐值相同。
  导出审计入库副本 `reports/joint/phase29_cross_market_orthogonal/batch3_export_audit.json`。用时约 5 秒。
- **与登记写法有出入的两处（请研发团队确认）**：
  1. 可得掩码按**源**记而不是按列：`fred_avail / cm_avail / funding_avail / defillama_avail` 四个常量列（可得 `1.0`、不可获得 `0.0`），不是 K29-7
     写的逐列 `<列名>_avail`（信息等价，面板少约 40 列）。
  2. 规格书 `M_t` 的 `cb_btc_prem_z_168h` 与 `D_t` 的 `eth_btc_dvol_spread` 是 Batch 2 的市场级特征，但阶段二十三的 `market_1h.parquet` 没有
     导出这两列；本轮按同一套 Batch 2 函数重算并入（K29-8 已登记 `cb_btc_prem_z_168h`，`eth_btc_dvol_spread` 同理）。
- **数据事实（只读审计 `reports/data_ext/batch3_audit.{md,json}`，Gate 1 结论在收口时随 Gate 记录重生成）**：
  - FRED 的 `BAMLH0A0HYM2`（高收益信用利差）接口只提供 `2023-12-26` 起的观测（`638` 个），`hy_oas_level / hy_oas_chg_30d` 在开发窗的有限值
    占比 `37.8% / 36.0%`；其余 FRED 列自 `2020-01-01` 起全覆盖。`tradfi_guard` 的 `S_tradfi` 在该指标攒够 90 个观测（约 `2024-06`）之前只有
    VIX 与 DXY 两个指标参与（`n_active = 2`，仍 ≥ 2）。
  - 季度合约期限结构自 `2020-09-01 01:00` 起：`front` 基差有限值占比 `89.4%`（缺的 10.6% 几乎全是 `2020-09` 之前的历史），`next` / 期限斜率
    `72.9%`（至多两个 `DTE ≤ 180` 的合约）；`btc_q_front_basis_ann` 中位 `6.4%`、范围 `-16% ~ +56%`，`btc_term_slope` 均值 `+0.07%`。
  - Deribit 资金费剪刀差有限值占比 `99.7% ~ 99.95%`；`sol_eth_tvl_ratio_chg_30d` 自 `2021-04-17`（Solana TVL 起点）起 `79.9%`。
  - 正交性（21 折窗逐日 Spearman，对 BTC 的 28 维同源特征）：`btc_q_front_basis_ann` 与 `fund_sum_168h` 的 `|ρ|` 最高（`0.674`，永续资金费
    本身是基差的代理），`defi_tvl_chg_30d` 对 `fund_sum_72h` `0.599`、对 `stable_mcap_chg_30d` `0.411`，`us_curve_10y_2y` 对 `stable_mcap_chg_30d_lag2d`
    `0.635`；`us10y_chg_30d`（`0.071`）、`dxy_chg_30d`（`0.216`）、`vix_chg_20d`（`0.171`）、`eth_btc_dvol_spread`（`0.213`）、`eth_btc_basis_spread`
    （`0.221`）最正交。
- **测试**：`tests/test_phase29_batch3.py` 13 个用例（矩阵锁定、封存拒收、逐列因果与截断不变性、期限结构与资金费剪刀差手算验算、弹性降级、
  导出审计的因果闸门、格汇总的读入闸门、冒烟世界的带证据发布 / 读回闸门 / 覆盖缩减拒发布 / 只读核对、CLI 冒烟、AST 隔离），4.9 秒；
  `tests/test_data_ext_isolation.py` 与联合层模块集合锁 41 个用例通过。Ruff 在本轮新增文件上零告警。
- **本机时钟**：Step 0 开工 12:08（UTC+8），Track 1 收口 13:05，累计约 57 分钟（规划 2.5 ~ 3.5 小时）。

### 追加 2（2026-12-28 13:05 ~ 13:35；Track 2 的工程口径与落盘事实；口径写于正式回测启动之前，结果写于落盘之后）

- **工程口径（实现时定下的解释，均早于任何一场正式回测；请研发团队确认）**：
  - **K29-24 滞后状态机「平仓只平不开」**：持多跌破 `long_exit` / 持空升破 `short_exit` 的那个决策点只把状态置回空仓，下一个决策日按空仓规则重新判断
    （不做直接反手，四场 `n_reverse_fills` 都是 0）。
  - **K29-25 状态与持仓分开记**：状态机状态是账户级（`liq_long_short` / `liq_long_only` / `deriv_long_short`）或逐合约（`hybrid_macro_trend`，各自的 `T`）的方向，
    只随合成得分（与趋势得分）演进；持仓是账本事实。`σ` 缺失只决定该合约那一刻不开新仓、已有持仓按原账面权重持有；追踪止损 / 缺线强平把状态置回空仓，
    之后按原规则重新判断（hybrid 的止损后常在下一个决策日再开仓）。
  - **K29-26 追踪止损的判定细节**：`ATR_20d` 的「完整自然日」= 该日 23:00 那根 K 线有效（日线聚合当日全部有效 K 线）；开发面板里 BTC / ETH 只有
    `2024-10-28` 一天缺 1 根（23 / 24）；第 0 天没有前收，`ATR` 从面板第 21 天起有值；开仓不需要 `ATR`（缺失时只是不判定止损）；止损在每个整点用
    `close_{t−1}` 判定、在该小时开盘成交，与决策点同小时时止损指令覆盖决策指令；反手 / 新开仓时最高 / 最低收盘重新起算。
  - **K29-27 百分位的方向乘在原始值上**（与 `R0_DEF` 同一处理：负向指标 = 1 − 原分位），不是乘在分位上。单测对照 `src/portfolio/regime.py` 的
    `_rolling_percentile` 最大绝对差 0（含 NaN 位置）时查出并修掉两处实现缺陷：方向乘在了分位上、滚动窗口多含了当天（第一版 `sliding_window_view`
    的补齐少一位）——当时只跑过合成冒烟，没有任何正式回测。
  - **K29-28 相关性参照的来源**：`REGIME_D` 读入库汇总 `reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json`
    （读入闸门：汇总自带 `window` 是 21 折开发窗、非冒烟、基准档 `0.0800%`、日期严格递增，三个集成组）；`p26_t3_5y` 的日收益读不入库的
    `outputs/p26_t3_5y/daily_nav.csv` 的 `portfolio_0.0008` 列（首日基值 1.0；重算夏普与入库汇总 `metrics.sharpe` 核对到 `1e-6`，`1.025`）；文件不在时
    第 ⑤ 条记缺证、按不通过处理。两份文件的 SHA-256 写进 `trigger.json`。
  - **K29-29 落盘细节**：正式命令跑了两次——第一次落盘后读报告发现两处显示口径（面板右端把排他终点写成 `2026-06-01 00:00`；基准档那行的
    「Maker 成交 0」其实是基准档的数），修正后重落一次；两次四场汇总去掉 `elapsed_sec` 与 `window.panel_end` 后逐字节相同（已逐场核对）。
    相关性里的 `n_days` 第一版误写成布尔计数（显示 1），修正为对齐天数 `1,918` 后用 `--trigger-only` 重出触发判定（不重跑回测）。
- **落盘**：`reports/macro_timing/phase29_macro/runs/<运行>/{config_snapshot.yaml,summary.json,summary.md}` 与 `trigger.{json,md}`；明细
  `outputs/<运行>/{ledger_base,fills_base,trace_base,signals_base}.csv`（不入库）。每场约 8 秒（5 档 + 6 相位 + T−3 共 11 条账本），账务恒等式误差
  最大 `9.4e-15`；四场的缺线顺延 / 缺线强平都是 0；决策时点目标总敞口最大 `0.590`（上限 `1.00`），盯市总敞口最大 `0.588`。
- **信号事实**：`M_t` 的 6 个指标里 `cb_btc_prem_z_168h` 在 186 个决策日缺失（`n_active = 5`，其余 2,066 天 6 个；开发窗前 90 天不足 90 个观测记中性 0.50），
  合成得分 p10 / p50 / p90 = `0.284 / 0.497 / 0.705`；`D_t` 在 DVOL 攒够 90 个观测前只有 `btc_q_front_basis_ann` 一个指标（238 天 `n_active = 1` → 中性）、
  之后 4 个（1,800 天），p10 / p50 / p90 = `0.269 / 0.500 / 0.676`。BTC 的 480h 年化波动 p10 / p50 / p90 = `0.323 / 0.524 / 0.811`，所以单腿权重中位约
  `0.11`、两腿合计约 `0.23`——持仓时平均总敞口 `0.18 ~ 0.27`。
- **结果（`K_MACRO29` 不过线：0 / 4；`Macro_best` = 无）**。三元组 = 5 年 `0.08%` 档跨窗净夏普 / 年化单边换手 / 日线最大回撤：

  | 运行 | 0.08% 夏普 | 近期 / 早期 | 累计 | 回撤 | 0.15% 档 | Maker | 换手 | \|ρ\| REGIME_D / T3 | 通过 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `p29_macro_liq_ls` | 0.620 | 1.160 / 0.141 | +41.65% | -13.50% | 0.604 | 0.636 | 4.6× | 0.081 / 0.193 | 3 / 5 |
  | `p29_macro_liq_lo` | 0.527 | 1.049 / 0.013 | +23.33% | -15.34% | 0.497 | 0.548 | 3.8× | 0.018 / 0.194 | 3 / 5 |
  | `p29_macro_deriv_curve` | 0.187 | 0.331 / 0.058 | +8.01% | -20.47% | 0.159 | 0.207 | 4.7× | 0.030 / 0.178 | 2 / 5 |
  | `p29_macro_hybrid_trend` | 0.373 | 0.729 / 0.024 | +18.56% | -15.10% | 0.326 | 0.405 | 7.3× | 0.096 / 0.287 | 2 / 5 |

  - `liq_ls` / `liq_lo` 过 ② 近期、④ 换手、⑤ 相关性，差 ① 5 年夏普（0.620 / 0.527 < 0.90）与 ③ 的 `0.15%` 档（0.604 / 0.497 < 0.75；回撤 13.5% / 15.3% 本身
    过线）；`deriv_curve` / `hybrid_trend` 另差 ② 近期（0.331 / 0.729），`deriv_curve` 回撤 -20.47% 也不过。四场收益都集中在近期段（`liq_ls` 近期 +37.9% 对
    早期 +2.7%；`liq_lo` +24.0% 对 -0.6%），与 Batch 2 的体制类特征同一时代分布。
  - 6 相位（基准档夏普）：`liq_ls` 0.379（08:00）~ 0.702（20:00）、`liq_lo` 0.386（16:00）~ 0.553（12:00）、`deriv_curve` 0.187（00:00）~ 0.343（12:00）、
    `hybrid_trend` 0.260（12:00）~ 0.455（16:00）——正式相位都不是最佳相位。FRED `T−3` 对 `T−2`：`liq_ls` 0.586 对 0.620、`liq_lo` 0.506 对 0.527、
    `hybrid_trend` 0.512 对 0.373（`deriv_curve` 不含 FRED 指标，逐位相同）。
  - 损益拆解（基准档，初始净值 1.0）：`liq_ls` 价格 +0.456 / 资金费 -0.020 / 手续费 0.019；`liq_lo` +0.309 / -0.060 / 0.016；`deriv_curve` +0.128 / -0.028 /
    0.020；`hybrid_trend` +0.283 / -0.060 / 0.031（93 次止损）。`liq_ls` 持仓小时占比 83.4%、最长连续持仓 4,032 小时、最长连续空仓 720 小时；
    `liq_lo` 42.1%、最长连续空仓 4,176 小时。
- **测试**：`tests/test_phase29_macro_timing.py` 41 个用例（AST 隔离与模块 / 矩阵锁定、百分位与 `R0_DEF` 逐位一致 + 零未来泄漏 + 平手手算、温和变换与合成得分、
  状态机 24 个边界、定仓 / 杠杆上限 / 死区 / σ 缺失、趋势 / 波动 / ATR 手算、资金费 / 费用 / 恒等式 / Maker 触价、追踪止损、缺线强平、信号表前缀不变性、
  负向指标 = 1 − 分位、封存拒收、`run_one` 11 条账本恒等式、`K_MACRO29` 机械判定与缺证按不通过、参照读入闸门、CLI 冒烟），9.1 秒。
- **结论**：`K_MACRO29` 不过线 → Track 4B 的 `p29_q3_macro` 与 `macro_leg` 不接入、不跑。

### 追加 3（2026-12-28 13:40 ~ 14:45；Track 3 的工程口径与落盘事实；口径写于正式回测启动之前，结果写于落盘之后）
- **工程口径（请研发团队确认）**
  - **K29-30 按支柱逐项相乘**：三个开关与 Phase 24 的 `regime_overlay` 共用同一张乘数表（`src/portfolio/regime.py` 的 `RegimeOverlay(pillar_multipliers=…,
    component_scales=…)`，`multiplier_for(pillar, i)` = 该支柱全部组件乘数的乘积；CTA 与 OI_Rev 引擎的 `_regime_factor` 探针改读它）。三个开关全关时
    Phase 24 的 `regime_overlay` 路径逐字节不变（`tests/test_phase29_barbell.py` 在合成面板上对照 Phase 24 的构造与逐支柱乘数）。
  - **K29-31 门控为 0 只拦新开仓**：`oi_dvol_gate_min_pct` 未放行时 OI_Rev 引擎的乘数为 0，只拦新开仓（计入 `regime_blocked_entries`，汇总里记
    `regime_overlay.barbell.n_blocked_zero`），平仓 / 止损 / 退池不受限；`cta_inverse_r_scale` 与 `tradfi_guard` 的乘数下限是 0.50，不会为 0。
  - **K29-32 得分与分位的口径**：`oi_dvol_gate_min_pct` 比较 `btc_dvol_chg_24h` **原值**的 365 日因果经验分位（不带符号，与 R0_DEF 的百分位同一算式
    `[d − 365, d − 1]`、`n ≥ 90`）；分位缺失（历史不足）中性放行。`tradfi_guard` 的 `S_tradfi = mean(pct(−VIX), pct(−HY_OAS), pct(−DXY_30d))`，HY_OAS 在
    Batch 3 面板里自 2024-06 起才有记录（之前 `n_active = 2`，有效指标 < 2 才取中性 0.50，所以此前是两个指标的均值）；`cta_inverse_r_scale` 的 `R_t` 与
    `R0_DEF` 同一合成得分（4 个 Batch 2 市场级指标），只是公式换成 `clip(1.50 − R_t, 0.50, 1.00)`。
  - **K29-33 `K_BARBELL29` ④ 的卡玛**：卡玛 = 年化收益 ÷ |日线最大回撤|，两者都由 `src.judge.metrics.performance_metrics(returns, 365)` 在该段的日收益
    上计算（与 `compare_p26` 的 `t3_daily` / `rule_view` 同一口径）；基线 `p26_t3_5y` 的登记值（0.723 / 1.344 / 0.869 / 0.1394 / 卡玛 1.000）由它的
    `daily_nav.csv` 现读重算，对不上（偏差 > 1e-3）即报错、不出判定；四条全满足才过线，平手按不过线；多者过线取 5 年 `0.08%` 档净夏普最高者。
  - **K29-34 入库目录与首次启动的事故**：四份配置的 `run.reports_dir` 是 `reports/portfolio/phase29_barbell/runs`，触发文件在上一级。首次启动
    （14:01）四场回测各自只跑一次并落盘，但触发步骤按 `<reports-dir>/<运行>/` 找快照（退出码 2）；修正脚本（`RUNS_SUBDIR`）后用 `--trigger-only`
    补算判定（14:23），**没有重跑任何回测**；新增回归用例锁住 `runs/` 子目录的路径解析（平铺布局必须退出码 2）。
- **零回归（全关）**：三个开关全关时重放 `p26_t3_5y`，11 个明细 CSV 与入库版本逐字节相同，汇总只差 `run_id / created_at / elapsed_sec`，配置快照只差
  `reports_dir / run_id`。
- **落盘**：`reports/portfolio/phase29_barbell/runs/<运行>/{config_snapshot.yaml,summary.json,summary.md}` 与 `trigger.{json,md}`；明细
  `outputs/<运行>/`（不入库）。每场约 305 ~ 319 秒；账务恒等式与归因误差 ≤ 1e-13；四场保证金减半都是 10 次、最低保证金率 0.285 / 0.297 / 0.285 / 0.297
  （基线 0.297），缺线强平 0。
- **开关事实**：`cta_inverse_r_scale` 在 11,508 个回放小时上的乘数均值 0.926、p10 / p50 / p90 = 0.768 / 0.992 / 1.00、贴上限 48.4%，CTA 新开仓被缩放 1,152 笔
  （`both` 场同）；`oi_dvol_gate_min_pct = 0.33`：分位 ≥ 0.33 的小时占 71.1%，OI_Rev 新开仓放行 285 笔、拦下 57 笔（`both` 场 285 / 57）；`tradfi_guard`：
  `S_tradfi` 的 `n_active` 均值 2.415，乘数均值 0.928、p10 / p50 = 0.730 / 1.00，CTA 1,151 笔、OI_Rev 321 笔被缩放（没有为 0 的小时），Batch 3 面板身份
  `macro_1h.parquet` SHA-256 `003cde07…1602c`、561,345 字节。
- **结果（`K_BARBELL29` 过线：2 / 4；`Barbell_best` = `p29_t3_barbell_both`）**。三元组 = 5 年 `0.08%` 档夏普 / 累计 / 日线最大回撤：

  | 运行 | 早期 | 近期 | 5 年 | 回撤 / 卡玛 | 0.15% 档 | Maker | 通过 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `p26_t3_5y`（基线） | 0.723 / +27.27% | 1.344 / +55.96% | 1.025 / +98.49% | -13.94% / 1.000 | 0.869 | 1.098 | — |
  | `p29_t3_barbell_cta` | 0.707 / +25.89% | 1.408 / +57.98% | 1.048 / +98.87% | -14.16% / 0.987 | 0.894 | 1.121 | 1 / 4（差 ① 早期、③ 5 年、④） |
  | `p29_t3_barbell_oi` | 0.833 / +32.37% | 1.466 / +61.66% | 1.140 / +113.99% | -12.65% / 1.232 | 0.984 | 1.211 | **4 / 4** |
  | `p29_t3_barbell_both` | 0.832 / +31.52% | 1.542 / +64.19% | 1.176 / +115.95% | -12.61% / 1.251 | 1.024 | 1.248 | **4 / 4** |
  | `p29_t3_tradfi_guard` | 0.752 / +27.18% | 1.360 / +55.78% | 1.053 / +98.12% | -13.55% / 1.025 | 0.888 | 1.126 | 3 / 4（差 ③ 5 年） |

  - 支柱累计净损益（基准档，初始净值单位）：基线 CTA 54.27 / Carry 28.10 / OI_Rev 12.77；`cta` 52.21 / 27.97 / 15.34；`oi` 55.27 / 28.72 / 26.38；
    `both` 53.91 / 28.65 / 29.75；`tradfi` 50.53 / 28.06 / 16.16。改善主要来自 OI_Rev 腿——DVOL 门控把 304 笔 OI_Rev 交易拦成 282 笔，OI_Rev 净损益
    +12.77 → +26.38（新开仓拦下 57 笔，已平仓 304 → 282 笔）；再叠加 CTA 倒数定仓后 OI_Rev +29.75、CTA 53.91 对 `oi` 场的 55.27（-1.36）；`cta` 单独一场
    早期段 0.707 < 基线 0.723、回撤 -14.16% 深于基线，所以不过线。
  - `tradfi_guard` 早期 0.752 / 近期 1.360 都过，5 年 1.053 ≥ 1.10 未过、卡玛 +0.025 < 0.15；它的 TradFi 乘数在 2024-06 之前只是 VIX 与 DXY 两个指标。
- **测试**：`tests/test_phase29_barbell.py` 16 个用例（矩阵与配置锁定、三个公式手算与未来扰动不变、逐支柱相乘与 Phase 24 路径、引擎拦单 / 缩放计数、
  全关时汇总与快照无新键、汇总块、Batch 3 封存拒收、AST 隔离、`K_BARBELL29` 机械判定与基线核对、NAV 读取、触发步骤路径解析、CLI 冒烟），约 53 秒
  （含冒烟）；`tests/test_phase24_rule_regime.py` / `tests/test_phase6_tri_pillar.py` 同步锁定新公式与第 13 个组合层模块。
- **结论**：`K_BARBELL29` 过线 → Track 4B 的条件运行 `p29_q3_barbell`（`barbell: barbell_best`）触发；是否把三个开关设为代码默认留研发团队裁定
  （代码默认仍全部关闭）。

### 追加 4（2026-12-28 14:45 ~ 16:15；Track 4A 的工程口径与落盘事实；由接替会话执行并提交（`b885ed8`），本会话逐项复核后补记——口径条目写于落盘之后）
- **工程口径（请研发团队确认）**
  - **K29-35 `b3_core` 的登记位置**：组名登记在 `src/indep_ai/batch2_features.py`（`PACK_B3 = "b3_core"`、`B3_CORE` 四列、`GROUPS` / `GROUP_LABELS` / `ALLOWED_GROUPS` 追加三组前缀
    `[pack_p, pack_m, b3_core]`），面板的读取与拼接住在 `src/indep_ai/batch3_features.py`（`load_macro` 读入硬断言 `max(timestamp) < DEV_SEALED_FROM`、时刻唯一且
    1H 整点；`attach` 按样本决策时点 `t` 取 `timestamp = t` 的行；列序 = `batch2_names`，`b3_core` 排在 Pack P / M 之后）。折缓存指纹在组里声明了 `b3_core` 时并入
    `batch3_features.py` 的源码与宏面板的身份（字节数 + SHA-256）；复用签名多一个 `batch3_panel` 键，融合核对按前缀忽略它。
  - **K29-36 `R1_B3` 的登记与取值**：`trading.regime_scale_mode` 的新取值 `r1_b3_defensive`（`REGIME_B3`，代号 `R1_B3`），公式与 `defensive` 同一张表里的
    `(0.50, 1.00, 0.50, 1.00)`，得分换成 8 指标；`regime_score` / `regime_scale` 多一个 `indicators` 参数（缺省仍是 R0_DEF 的四个），`regime_scale` 对
    `r1_b3_defensive` 拒绝不带 8 指标清单的调用；零重训格的序列经 `batch3_features.regime_scale_b3`（Batch 2 市场级表按 `timestamp` 左连接 Batch 3 宏面板，
    没有宏记录的小时那 4 个指标不参与）。汇总与快照：训练场 / 格的 `regime.rule` 按模式取原文（R0_DEF / R0_SYM 的文本逐字节不变），格另登记 `indicators`
    与两份面板的身份。`run.name` 以 `p29_` 开头的运行抬头标阶段二十九（前缀优先于开关标签）。
  - **K29-37 零重训格的规则来源**：两个格的规则来源都是 `configs/indep_ai/p23_blend_base_v2_r1.yaml`（`p28_mh_24_168_7030` 是不带配置的融合场，它入库时的
    trading 段也出自这份配置），另把覆写键（`regime_scale_mode` / `regime_defillama_lag` / `resize_fraction` / `execution_watch`）之外的规则与预测来源目录里入库的
    `config_snapshot.yaml` 逐键核对（26 项，对不上即拒绝），核对结果登记在汇总的 `rules_source_check`。
  - **K29-38 `K_AI29` 的机械判定**：① 的对照读已入库汇总现算的 0.08% 档跨组中位净夏普，候选须严格高于它且 > 1.644；⑥ 与阶段二十八的 ⑤ 同一算式
    （`p28_abs_corr_vs_t3`，参照经登记册核验后读入，缺证不可判定、不算通过）；`AI29_best` 同分取登记顺序靠前；落盘的 `trigger.json` 在横向对比里按落盘汇总
    重算并逐项核对。
- **面板与序列事实**：真实开发面板上 `b3_core` 四列的样本覆盖率 99.8%（`btc_term_slope` 80.7%，COIN-M 季度期限结构自有记录起），抽样核对拼接值等于宏面板
  `timestamp = t` 的行；`R1_B3` 序列 8 个指标全部有效的时点自 2021-07-04 08:00 UTC 起（R0_DEF 的 4 个自 2020-03-31 起），21 折回放窗上系数均值 0.943、
  最小 0.520、贴上限 51.6%、平均有效指标 7.70；与 `R0_DEF` 得分的相关 0.76。
- **落盘**：训练场 `reports/indep_ai/p29_lgbm_b3_24h/`（21 折 × 9 种子只跑一次，CPU 404.8 秒；`n_features` 40）；两个格 `reports/indep_ai/phase29_b3/runs/<格>/`
  （各约 174 秒，明细 `outputs/p29_b3_cells/`，不入库）；`trigger.{json,md}`；`reports/indep_ai/dsr_audit/summary.{md,json}` 重生成（试验池 117 场、`n_raw` 351、
  `N_eff` 3.1433）。
- **结果（`K_AI29` 六项全过 0 / 3；`AI29_best` = 无）**：

  | 候选 | 0.08% 中位 | 对照 0.08% | 差 [90% 区间] | 0.15% | 近 10 折 | 换手 | 极差 | \|ρ\| T3 / REGIME_D | 未过 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | `p29_ai_r1b3_24h`（格） | 1.5457 | `REGIME_D` 1.6438 | -0.098 [-0.171, +0.075] | 1.3492 | 1.8785 | 55.1× | 0.0557 | 0.066 / 0.993 | ①②③ |
  | `p29_ai_r1b3_mh7030`（格） | 1.6700 | `p28_mh_24_168_7030` 1.7081 | -0.038 [-0.138, +0.045] | 1.4758 | 1.8574 | 53.2× | 0.1542 | 0.072 / 0.883 | ①（严格高于对照）③ |
  | `p29_lgbm_b3_24h`（训练场） | 1.0248 | `p23_lgbm_pm` 1.5741 | -0.549 [-0.798, -0.128]（稳定退步） | 0.8143 | 1.7391 | 51.6× | 0.4290 | 0.117 / 0.673 | ①②③⑤ |

  - 两个 R1_B3 格对各自的 R0_DEF 对照都是证据不足的负向差：8 指标得分与 R0_DEF 高度同向（`p29_ai_r1b3_24h` 对 `REGIME_D` 的日收益 |ρ| 0.993），
    换手与极差都过线，差的是 ③ 近 10 折（1.879 / 1.857 < 2.00）与 0.15% 档。
  - `b3_core` 四列加进 LightGBM 后，RankIC 几乎不变（0.0905 对 `p23_lgbm_pm` 的 0.0917）而扣费后净夏普 1.574 → 1.025、种子组极差 0.449 → 0.429、三个集成组
    1.450 / 1.021 / 1.025——与阶段二十八「14 维聚合特征扣费后没有净增益」同一方向，且幅度更大（只描述，不调参）。
- **测试**：`tests/test_phase29_b3_ai.py` 15 个用例（矩阵登记 / 封存拒收 / 拼接 / 与 R0_DEF 得分的关系 / 零未来泄漏 / 配置只差特征组 / 开关关闭时的拒绝与快照不变 /
  8 指标强制 / 两个格的登记 / `K_AI29` 的四种判定情形 / 落盘触发判定的复现（历史层））；`INDEP_MODULES`（两处）与 `__init__` 登记 `batch3_features.py`。
- **结论**：`K_AI29` 不过线 → Track 4B 的 `p29_q3_r1b3` 不触发、不实现。

### 追加 5（2026-12-28 16:15 ~ 17:25；Track 4B / 4C 的工程口径与三场条件联合运行的落盘事实；由接替会话执行、未提交，本会话复核后补记并提交——**口径条目写于三场联合运行落盘之后**，与追加 1 ~ 3「口径先于运行」的次序不同，如实说明）
- **工程口径（请研发团队确认）**
  - **K29-39 联合层的接线**：`src/joint/quad_pipeline.py` 把规则腿的体制叠加包（`tri_pipeline.build_regime_overlay`，三个杠铃开关全关时为 `None`）经
    `quad_level` / `replay_tiers` / `stress_replays` 传给 `quad_pillar.run_quad` 的 `regime_overlay`（阶段二十四已为外部体制乘数预留的同一入口，按支柱相乘）；
    汇总只在打开时多一个 `regime_overlay` 块（取中位集成组的基准档），配置快照只在打开时把三个开关写进 `resolved.portfolio`——全关时与阶段二十八
    逐字节相同（`tests/test_phase29_compare.py` 的联合冒烟：全关没有这个键、全开有登记块与快照键）。`run_id` 以 `p29_` 开头的联合运行记阶段二十九。
  - **K29-40 条件场的机械生成**（`src/joint/compare_p29.py` 的 `plan_state29` / `config29` / `make_config29`，入口 `scripts/run_phase29_track4.py`）：
    触发清单 = 三份 `trigger.json` 的三个胜出者各一场（`Macro_best` → `p29_q3_macro`、`Barbell_best` → `p29_q3_barbell`、`AI29_best` → `p29_q3_r1b3`），过线 ≥ 2 项加
    `p29_q3_full`，存在任一近期窗 Classic `Q_v3` 加 `p29_q3_best_mk` 与 `p29_q3_best_5y`（胜出者 = 已落盘近期窗 Classic 场里 0.08% 档跨组中位净夏普最高者，
    同分取登记顺序靠前）。`p29_q3_barbell` = 近期窗模板 `p24_q_regd_10_net.yaml` + `portfolio` 的三个开关取自 `Barbell_best` 那一场（AI 腿原样 = `REGIME_D`）；
    `p29_q3_best_mk` = 胜出场只换 `cost.maker_fill_model: bar_touch_fallback`；`p29_q3_best_5y` = 胜出场的 AI 段与规则 + `p26_q_v2_5y.yaml` 的 `data` /
    `panel_variant` / 折 + 触价回退 Maker。未触发的 `p29_q3_macro` / `p29_q3_r1b3` / `p29_q3_full` 不实现（`macro_leg` 因 `K_MACRO29` 不过线没有接入）、不生成。
  - **K29-41 运行方式**：与阶段二十七 / 二十八相同——`scripts/run_phase12a_quad.py --config … --run-id … --no-stress`，串行、各只跑一次、全部 Classic。
  - **K29-42 `best_p29_q3_recent` 的取法**：只看 `CLASSIC_RECENT` 四场里已落盘的（不含 `_mk` / `_5y`），本阶段只有 `p29_q3_barbell` 一场。
- **触发清单**：`K_MACRO29` 0 / 4、`K_BARBELL29` 2 / 4、`K_AI29` 0 / 3 → 触发 `p29_q3_barbell`、`p29_q3_best_mk`、`p29_q3_best_5y`，三场全部落盘、没有未触发的目录。
- **落盘**：`reports/joint/<运行>/{config_snapshot.yaml,summary.json,summary.md}`；三场各约 234 / 233 / 501 秒（近期窗两场各 913 天、5 年窗 1,918 天），账务与归因
  恒等式误差 0。`p29_q3_barbell` 的开关事实（近期窗）：CTA 新开仓被缩放 584 笔、OI_Rev 放行 164 笔、DVOL 门控拦下 41 笔，CTA 倒数定仓乘数均值 0.913、最小 0.519；
  `p29_q3_best_5y`（5 年窗）：1,168 / 289 / 58。
- **结果（0.08% 档跨组中位净夏普；括号内为对 Q_v2 基线的配对 Bootstrap 90% 区间）**：

  | 运行 | 窗口 | 净夏普 | 年化 | 回撤 | 0.15% 档 | Maker | 最低保证金率 | 降杠杆 |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `p24_q_regd_10_net`（Q_v2 基线） | 近期 | 2.3087 | 42.68% | -11.73% | 2.0407 | 2.4596（理想） | 38.11% | 3 |
  | `p29_q3_barbell` | 近期 | 2.4431（+0.134 [-0.002, +0.374]，证据不足） | 43.37% | -11.57% | 2.2354（+0.195 [+0.022, +0.417]，稳定改善） | 2.5806（理想；+0.121 [-0.013, +0.356]） | 37.63% | 3 |
  | `p29_q3_best_mk` | 近期 | 与上行四个 Taker 档逐位相同 | | | | 2.5170（触价；对基线 `_mk` +0.142 [+0.003, +0.373]，稳定改善） | | |
  | `p26_q_v2_5y`（Q_v2 基线） | 5 年 | 1.9959 | +415.33% 累计 | -12.64% | 1.7259 | 2.1003（触价） | 37.80% | |
  | `p29_q3_best_5y` | 5 年 | 2.0910（+0.095 [-0.001, +0.178]，证据不足；早期段 +0.008 [-0.070, +0.075]、近期段 +0.189 [+0.032, +0.372]，稳定改善） | +444.95% 累计 | -12.67% | 1.8012（+0.075 [-0.019, +0.155]） | 2.1865（触价；+0.086 [-0.002, +0.174]） | 37.32% | |

  - 5 年窗早期段 1.587 对基线 1.578（下限 1.528）、近期段 2.603 对 2.414。四支柱归因（中位集成组、基准档、初始净值单位）：近期窗 OI_Rev 腿 +0.245 对基线
    +0.198、CTA 腿 +0.183 对 +0.200、AI 腿 +0.964 对 +0.971、Carry +0.070 对 +0.062；5 年窗 OI_Rev +0.314 对 +0.143、CTA +0.899 对 +0.877、AI +2.911 对 +2.822、
    Carry +0.323 对 +0.309——改善仍主要来自被 DVOL 门控与倒数定仓改写的 OI_Rev 腿（与 Track 3 的纯规则对照一致），AI 腿在联合账户里几乎不变。
  - `p29_q3_best_5y` 的最低保证金率 0.3732 对基线 0.3780、保证金减半 40 次对 45 次；两个 5 年窗场都用 1H 触价回退 Maker。
- **五条晋级门禁与容量审计**：在横向对比里随 Gate 1 记录判定（追加 6）；干跑（Gate 1 = unknown）下 `p29_q3_barbell` ① ~ ④ 全过、⑤ 只差 Gate 1 记录。
- **测试**：`tests/test_phase29_compare.py`（登记 / 真值表 / 配置生成 / 合成汇总的登记核对 / 联合冒烟 / 落盘复现，历史层只在全量档运行）；`JOINT_MODULES` /
  `P29_JOINT_CONFIGS` 与 `dsr.PHASES` 尾部断言同步。
### 追加 6（2026-12-28 17:25 ~ 21:10；Step 5 收口：第一份 Gate 1 记录与正式报告的通读、呈现修正、重出的 Gate 1 记录、正式横向对比与容量审计、Batch 3 审计重生成、全量档；写于全部落盘之后）
- **工程口径（请研发团队确认）**
  - **K29-43 收口次序**：Gate 1 v4 记录的消费端要求「当前提交 = 记录所在提交、工作树干净」，所以会改动入库文件的 Batch 3 审计重生成排在正式横向对比
    之后；为了让入库复现用例在 HEAD 已前进的全量档上仍逐字节复现，横向对比只引用 Batch 3 审计的数据事实（面板身份、窗口、因果证明、正交性、覆盖、
    发布检查、三分位），不引用它的 `gate_1` / `gate_1_note`——带依据重生成前后除这两个键外逐值相同（先在仓库外的目录里预演过）。
  - **K29-44 容量审计对象**：五条门禁全过的 `Q_v3` 里近期窗 0.08% 档跨组中位净夏普最高的一场（本阶段只有 `p29_q3_barbell`）；模型、五档与插值沿用
    阶段二十六的 `compare_p26.capacity_audit`（平方根冲击 `0.50 × σ_1h × sqrt(p)`、净夏普衰减 ≤ 0.15 算无衰减、相邻两档按资金的常用对数线性插值）。
  - **K29-45 第七项观察门槛的试验池**：`dsr.scan_dev_runs(until="阶段二十九")` 只计本阶段及更早入库的运行（117 场、`n_raw` 351、`N_eff` 3.1433）；
    Track 4A 的两个零重训格在 `phase29_b3/runs/` 子目录、不进试验池（研发团队裁决 4 认可的既有口径），只有一场训练 `p29_lgbm_b3_24h` 进池。
  - **K29-46 正交性摘要的排名范围**（第一份正式报告通读后补的口径）：横向对比首页与 Track 1 一节的「对 28 维同源特征的最大 |Spearman|」只在
    Batch 3 的 30 个候选特征列里排名；重算进宏面板的两个 Batch 2 市场级列（`cb_btc_prem_z_168h` / `eth_btc_dvol_spread`）、数据层登记的 9 个诊断列与
    4 个可得掩码列共 15 列只作参照、另起一行说明——诊断列 `binance_btc_fund_24h` 就是 28 维里的 `fund_sum_24h`，对它必然是 1.000。
- **第一份 Gate 1 记录与报告的作废**：`52e42d5` 的干净检出上先跑出一份官方范围记录（2888 passed、0 failed、0 error、0 skipped，Ruff ok，18:54:57 ~
  19:26:28），并用它生成了正式报告；通读发现四处呈现缺陷，报告没有提交、记录作废（副本留在仓库外），修正代码后提交 `9087b23` 重出：
  1. 三张表的表头里有未转义的 `|ρ|`——GFM 只拿未转义的竖线做单元格边界，表头 17 格对分隔行 13 格的表在 GitHub 上渲染不成表（既有的
     `assert_tables_well_formed` 只认 `| ---` 开头的分隔行、按原始竖线数，这类 `|:---|` 风格的表它整个跳过）。同类表在阶段二十七（4 张）/ 二十八
     （1 张）已入库的报告里也有，属既有问题，本轮不改历史报告、在此记下。
  2. Track 3 与 Track 4A 两张表紧贴上一条列表项、中间没有空行。
  3. 首页 Q1 的正交性「前三」机械取了全表前三，把诊断列 `binance_btc_fund_24h`（1.000）排到第一，读起来像 Batch 3 与旧特征完全共线（见 K29-46）。
  4. 同一场 `p29_q3_barbell` 的「最低保证金率」表里是跨组中位 37.72%、门禁 ⑤ 一行是中位集成组账块 37.63%（口径 K27-13），两处都没写明是哪个
     口径——现在分别标注；追加 5 表里 `p29_q3_barbell` 那一格写的 37.63% 是门禁 ⑤ 的口径、基线 38.11% 是跨组中位，以横向对比报告为准。
  - 同一轮修掉接替会话的 Track 4A 落盘复现用例的会话依赖：它读真实 T3 参照却没有申请 `production_rule_sources` 夹具，同一会话里只要有模块在
    收集期导入 `compare_p9` 就读成缺证（单跑通过、整场失败）；补夹具与 `needs_rule_sources("p23_ref_t3_dev")`。
  - 两份触发报告（`reports/macro_timing/phase29_macro/trigger.md`、`reports/indep_ai/phase29_b3/trigger.md`）的表头同样有未转义的 `|ρ|`，转义后只重出
    `.md`，两份 `trigger.json` 逐字节未变。
- **重出的 Gate 1 记录**：`outputs/_gate1/p29.json`（格式 v4）在 `9087b23` 的干净检出上实际跑出：2890 passed、0 failed、0 error、0 skipped，pytest 31 分 07 秒
  （1866.64 秒；计划任务 BelowNormal 优先级；应收 / 实跑测试 ID 逐条对账）；Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`）。
- **正式横向对比与容量审计**（由上述记录在同一次构建里生成，`reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}` 与
  `capacity_audit.{md,json}`，约 41 秒）：
  - 封存核验零越界（15 / 15 份输入、190 条日收益序列，最晚的末日 `2026-05-31`）；落盘的三份 `trigger.json` 对重算逐项一致；独立 AI 线三个候选的登记核对
    全部通过（账务恒等式最大误差 1.05e-13）；联合运行四支柱恒等式最大误差 1.05e-13、轧差恒等式 8.13e-14；任务书引用值（2.309 / 42.68% / -11.73% / 2.041 /
    2.375 / 1.996 / 1.578）对重算全部一致。
  - 三个触发判定：`K_MACRO29` 0 / 4、`K_BARBELL29` 2 / 4（`Barbell_best` = `p29_t3_barbell_both`）、`K_AI29` 0 / 3；触发清单 = 已落盘 = `p29_q3_barbell` /
    `p29_q3_best_mk` / `p29_q3_best_5y`，没有未触发的目录。
  - 独立 AI 线三个登记对照（基准档净夏普差 [90% 区间]）：`p29_ai_r1b3_24h − p23_blend_best_regime_d` -0.098 [-0.171, +0.075]、
    `p29_ai_r1b3_mh7030 − p28_mh_24_168_7030` -0.038 [-0.138, +0.045]、`p29_lgbm_b3_24h − p23_lgbm_pm` -0.549 [-0.798, -0.128]（稳定退步）；0.15% 档
    -0.113 / -0.056 / -0.503，Maker 档 -0.075 / -0.038 / -0.573。
  - `Q_v3` 五条晋级门禁：`p29_q3_barbell` 5 / 5——① 2.4431 / 43.37%；② 回撤 -11.57%、卡玛 3.747（基线 3.639）；③ 0.15% 档 2.2354、触价 Maker 2.5170；
    ④ 5 年全期 2.0910 / 早期段 1.5866（下限 1.5283）；⑤ 最低保证金率 37.63%（跨组中位 37.72%）、降杠杆 3 次、Gate 1 passed、封存零越界。只描述，不触发
    盲测解封。配对 Bootstrap：近期窗对 `p24_q_regd_10_net` +0.134 [-0.002, +0.374]（证据不足；0.15% 档 +0.195 [+0.022, +0.417] 稳定改善、理想 Maker 档
    +0.121 [-0.013, +0.356]），`p29_q3_best_mk` 的触价 Maker 2.5170 对基线触价场 2.3750 +0.142 [+0.003, +0.373]（稳定改善；四个 Taker 档与胜出候选逐位
    相同）；5 年窗 `p29_q3_best_5y` 对 `p26_q_v2_5y` 全期 +0.095 [-0.001, +0.178]、早期段 +0.008 [-0.070, +0.075]、近期段 +0.189 [+0.032, +0.372]（稳定
    改善）；5 年累计 +444.95% 对 +415.33%、回撤 -12.67% 对 -12.64%，崩盘切片 519 / LUNA / FTX 净夏普 -0.571 / -3.747 / -13.078 对 -0.315 / -3.184 / -13.442。
  - 四支柱归因（中位集成组、基准档、初始净值单位）：近期窗 OI_Rev 腿 +0.245 对基线 +0.198、CTA 腿 +0.183 对 +0.200、AI 腿 +0.964 对 +0.971、Carry
    +0.070 对 +0.062，手续费 0.1663 对 0.1739、资金费净额 +0.0232 对 +0.0161；5 年窗 OI_Rev +0.314 对 +0.143、CTA +0.899 对 +0.877、AI +2.911 对 +2.822、
    Carry +0.323 对 +0.309——改善仍主要来自被 DVOL 门控改写的 OI_Rev 腿。
  - 容量审计（K29-44）：对象 `p29_q3_barbell`（g3 组基准档 3,765 笔成交、名义 207.09；AI 腿 2,269 / CTA 1,106 / Carry 永续与现货腿各 45 / OI_Rev 300；
    成交额与 σ 齐全 3,763 笔、名义占比 99.9681%），零冲击净夏普 2.443，各档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.128 / 1M 0.181，
    **容量上限 668,758 U**（对回落到 `p24_q_regd_10_net` 的 673,551 U）。
  - 第七项观察门槛（K29-45）：进池的 `p29_lgbm_b3_24h` 中位集成组 `DSR(N_eff)` 0.9414 < 0.95、三个集成组全过 0 / 1（g1 0.9944 过线、g2 0.9394、g3 0.9414）、
    `DSR(N_raw)` 0.4246；期望最大夏普（年化）按 `n_raw` 1.1087 / 按 `n_eff` 0.3339。
- **Batch 3 审计重生成**：`scripts/data_ext/audit_batch3.py --gate-1 passed --gate-1-note "<依据>"`，`reports/data_ext/batch3_audit.{md,json}` 除 `gate_1` /
  `gate_1_note` 外逐值不变（K29-43）。
- **提交**：`9087b23`（呈现修正与测试，Gate 1 记录所在的提交）；`b1936cb`（由 Gate 1 记录生成的正式横向对比、容量审计与 Batch 3 审计重生成；入库复现用例与
  全量档在它的干净检出上跑出）；最后一个提交是收口文档（本节、`AGENTS.md` 阶段二十九段落与 `PROGRESS.md`）。
- **测试**：`tests/test_phase29_compare.py` 17 个用例（新增：GFM 表结构检查对三种坏表的拒绝、正交性排名只覆盖候选列并与数据层常量对账；入库复现用例
  另对报告与三份触发报告逐表检查）；`tests/test_phase5_carry.py` 新增 `assert_gfm_tables`（`assert_tables_well_formed` 原样保留——阶段二十七 / 二十八的
  已入库报告靠它复现，口径不能变）；`tests/test_phase29_macro_timing.py` / `tests/test_phase29_b3_ai.py` 的触发判定用例各加一条表结构断言。日常档
  2153 passed, 20 skipped（113 秒；skipped 都是登记到 `2026-11-30` 的越窗纯规则参照，按封存红线不读取）；全量档：2,907 passed, 107 skipped，35 分 13 秒。
- **勘误**：提交 `4cd2e4a`（Track 2）的提交说明里「0.08% 档 1.5 年外全期夏普 0.620」是笔误，应为「5 年窗全期净夏普 0.620」（登记追加 2 与 `trigger.md`
  都是对的）；提交说明已推送，不改写历史。
