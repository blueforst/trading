# Phase 22-A 任务规格书：`data_ext` Batch 2 免费正交数据源采集与 21 折 IC 体检

## 1. 研发团队对 Phase 21（`4531df890b`）的正式裁决

1. **批准合入 `feat/p21-grad-balance`（`4531df890b`）到 `main`**：
   - `--workers 3` 多进程按 seed 切片并行在 CPU/CUDA 合成面板与真实开发面板上均通过**逐位一致**（`max abs diff = 0`）验证，将单场训练从 ~3.2 小时压至 `52 ~ 56` 分钟（~3.2× 提速），锁定区 0 改动，`1,844 passed`。
2. **科学证伪结论（为什么本轮立即切换数据扩维）**：
   - 降低 `lambda_gross`（`0.10 → 0.05 / 0.03`）已把 `‖∇gross‖/‖∇pred‖` 精准压回 `[1.37×, 2.42×]`、裁剪率压至 `0.0% ~ 1.8%`，但种子组极差并未随比值收敛，且在同一份冻结预测上切换 `db03 → db06` 竟使极差反向剧烈摆动（`G5F3` `0.109 → 0.526`、`G3F2` `0.579 → 0.131`）。
   - 更核心的是：在相同 28 维 OHLCV + 资金费特征上累计 70 场运行（210 条账本）后，`n_eff` 仍停留在 `2.8049`（第一特征值占 `59.25%`），所有损失/执行变体都落在 `1.15 ~ 1.41` 的同一条夏普平台期（16 组配对 Bootstrap 全部跨 0）。
   - **裁定**：停止在当前 28 维特征上继续网格搜索 `λ / deadband`；进入原定路线图的**分支 B — `data_ext Batch 2` 免费全历史正交数据扩维**。
3. **对 GLM 在 `PROGRESS.md` 中 5 条待办的逐项裁定**：
   - **(1) 种子组极差**：暂不单独做早停轮次只读排查，将其视为 3 种子小组 + 离散门槛状态机在 28 维低信噪比面板上的固有方差；先通过 Batch 2 提升信号信噪比。
   - **(2) 统一 P0 执行基线**：继续维持代码默认 `false`（保历史复现锁），所有新实验配置显式开启。
   - **(3) `--workers 3`**：正式定为后续正式训练的标准启动方式（代码默认仍 `1`；单场内存峰值 ~24 GB，本机 64 GB RAM 下逐场顺序运行）。
   - **(4) `G5F3` / `G3F3` / `G3F3-db06`**：均不另立补充网格对照（注：`G3F3-db06` 以 `1.356` 夏普、`40.6×` 换手、`-9.67%` MDD、`0.15%` 压力档 `1.187`、`DSR(N_eff)=0.9941 (3/3)` 拿到双参照 5/6，记为 28 维面板的参考锚点，等待 Batch 2 特征加成后再冲击 6/6）。
   - **(5) 第 8 节口径说明**：全部确认。

## 2. Batch 2 四类零成本全历史数据源规格

全部数据源经研发团队 2026-12-20 实测确认**零费用、免 API Key、可覆盖 2020–2026 开发窗**（已排除 `bookDepth` 2023-01 起、`bookTicker` 2024-04 停更、OKX 2021 缺失、Bybit 地理屏蔽等陷阱）：

### 源 1：Binance UM `premiumIndexKlines`（1H，逐币种全截面）
- **端点**：`https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/<SYMBOL>/1h/<SYMBOL>-1h-YYYY-MM.zip`
- **范围**：`2020-01` ~ `2026-05`（覆盖开发窗 `outputs/p13a_dev_panels/panel` 中所有出现过的永续合约；月度 ZIP 极快，约 20~60 个历史 Top-20 币种 × 77 个月）。
- **金融含义**：逐币种 1H 永续溢价指数（Mark vs Spot Index 基差）的 OHLC。与 8H 离散资金费不同，1H 溢价指数是连续高频的期现失衡信号，提供真正的**逐币种横截面正交 Alpha**。
- **因果规则**：决策时点 `t` 只能读取 `close_time <= t`（即 `[t - 1h, t)` 已闭合 K 线）。

### 源 2：Coinbase Exchange 1H Candles（美资现货溢价）
- **端点**：`https://api.exchange.coinbase.com/products/<PRODUCT>/candles?granularity=3600&start=<ISO>&end=<ISO>`
- **标的**：`BTC-USD`、`ETH-USD`（`2020-07-01` ~ `2026-05-31 23:00 UTC`，每批最多 300 根 1H K 线，约 175 次分页请求/币种，建议 0.2~0.3s 间隔防 429）。
- **金融含义**：Coinbase USD 现货 vs Binance USDT 现货/永续的 1H 价差（`Coinbase Premium Index`）与美资成交量占比变化，刻画美国机构净买入/抛压（与 Binance 离岸散户盘正交）。
- **因果规则**：严格取 `[t - 1h, t)` 已闭合 K 线。

### 源 3：DefiLlama 全市场稳定币供应（链上宏观流动性）
- **端点**：`https://stablecoins.llama.fi/stablecoincharts/all`
- **范围**：`2020-01-01` ~ `2026-05-31`（日频，单次 JSON 请求，零分页）。
- **金融含义**：全市场稳定币总市值（USDT + USDC + DAI 等）的 7 日 / 30 日净增发率，直接度量链上增量资金进出（尤其区分 `2022-12 ~ 2023-11` 低波枯水期与 `2024+` 增量期）。
- **因果规则（严禁未来函数）**：DefiLlama 日频时间戳为当日 UTC 00:00 快照或日终聚合，**一律强制滞后 1 个完整自然日**——小时时点 `t`（UTC）只能读取 `snap_date <= (t.date() - 1 day)` 的最新值，绝不允许当日 00:00 就使用当日收盘市值。

### 源 4：Deribit 1H DVOL（期权市场隐含波动率）
- **端点**：`https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=<BTC|ETH>&resolution=3600&start_timestamp=<ms>&end_timestamp=<ms>`
- **范围**：`2021-03-24 00:00 UTC` ~ `2026-05-31 23:00 UTC`（Deribit 官方历史起点为 `2021-03-24`，此前保留 `NaN` + 显式可用掩码 `dvol_avail`，绝不前向回填！分页支持每次返回最多 1,000 条，`continuation` 游标续拉）。
- **金融含义**：BTC / ETH 30 天期权隐含波动率（DVOL）及其与 7D/30D 已实现波动率之差（`IV - RV` 波动率风险溢价），以及 `ETH_DVOL - BTC_DVOL`（山寨风险偏好温度计）。
- **因果规则**：严格取 `[t - 1h, t)` 已闭合小时 DVOL。

## 3. 审计报告与 21 折 IC 体检要求（`reports/data_ext/batch2_audit.{md,json}`）

1. **封存与隔离铁律**：
   - `audit_batch2.py` 严格只读 `2020-01-01 ~ 2026-05-31 23:00 UTC`，代码断言 `max(timestamp) < 2026-06-01`。
   - `src/indep_ai/` 本轮**零修改**（保持 `tests/test_data_ext_isolation.py` 与既有 1,844 项测试 100% 绿灯）。
2. **四大审计模块**：
   - **覆盖率与质量表**：四类源的真实起止时间、小时覆盖率、最大连续缺口、异常值比例、文件体积。
   - **因果对齐证明**：抽样展示边界时点（如 `2024-01-02 00:00 UTC`）对应的各源原始时间戳，证明全部严格 `<= t - 1h`（日频源严格 `<= T - 1d`）。
   - **正交性体检**：计算 `batch2_sources.yaml` 中全部候选特征与现有 28 维特征（从 `outputs/p13a_dev_panels/panel` 重建或直接抽样计算基础 OHLCV+funding 通道）的 Spearman 相关系数，输出每个候选特征的 `max |corr|` 与最相关旧特征名。
   - **21 折开发窗 IC / Regime 体检**（只描述、不筛参、不训练）：
     - 逐币种特征（`premiumIndexKlines` 衍生特征）：按 21 折（`2021-03 ~ 2026-05`）每 24H 截面计算对 `ret_24h_res` 的横截面 Rank IC（全期均值、ICIR、Newey-West / 逐日 t-stat、三时代分拆含 `2022-12~2023-11` 低波期、近 10 折均值）。
     - 市场级特征（Coinbase 溢价、DefiLlama 稳定币增速、Deribit DVOL & IV-RV）：统计其与未来 24H 市场截面收益离散度（Top-20 截面 std）、BTC 24H 波动率、以及与 `G3F3-db06` / `T2-db06` 基准档日收益的条件分位表现（高/中/低三分位），判断哪类宏观/期权/链上状态真正区分策略盈亏环境。
