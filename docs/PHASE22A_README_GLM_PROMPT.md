# Phase 22-A · GLM 执行指令（可直接复制给 GLM）

请严格按以下顺序执行，全程不得触碰锁定区（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`），不得读取或导出 `2026-06-01` 起的封存盲测集与 `2026-12-01` 起的实盘前瞻区数据进开发审计，保持 `src/indep_ai/` 与 `src/data_ext/` 双向 AST 隔离：

## Step 0：合并 `feat/p21-grad-balance` 到 `main`
1. 研发团队已审毕 `origin/feat/p21-grad-balance`（`4531df890b`），批准合入 `main`。
2. 切回 `main`，用 `--no-ff` 合入 `origin/feat/p21-grad-balance`（`4531df890b`），跑快速回归 `uv run pytest -m "not slow" -q` 与 `uvx ruff check`，确认无误后 `git push origin main`。
3. 从新 `main` 切出新分支 `feat/p22a-data-ext-batch2`。

## Step 1：开工前落盘事前登记
1. 完整阅读本任务包中的 `PHASE22A_TASK_SPEC.md` 与 `batch2_sources.yaml`。
2. 先落盘 `docs/PHASE22A_REGISTER.md`，逐项抄录研发团队对 Phase 21 的裁决（含 5 条待办回复）、Batch 2 四类免费全历史数据源规格、因果对齐防泄露规则、覆盖率与 IC 体检口径；开工后只在文末追加。

## Step 2：实现 `data_ext` Batch 2 采集与落盘底座（零 API Key、断点续传、支持 `--proxy`）
1. 在 `src/data_ext/` 下新增独立子模块（或 `batch2.py` / `batch2_audit.py`，不破坏现有 `data_ext` 任何行为与测试），复用现有 `http.py` / `vision.py` / `state.py` 风格，新增入口 `scripts/data_ext/ingest_batch2.py`（支持 `--proxy http://127.0.0.1:7897`、`--smoke-test`、`--sources all|premium|coinbase|defillama|deribit`、断点续传、≤ 4 并发）。
2. 四个免费公开数据源全部落盘到 `data_ext/batch2/`（不入库，`.gitignore` 覆盖）：
   - **① Binance UM `premiumIndexKlines`（1H，逐币种，2020-01 ~ 2026-05）**：`https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/<SYMBOL>/1h/`，覆盖开发窗 Top-20 历史币池中全部出现过的永续合约（先从 `outputs/p13a_dev_panels/panel` 读取出现过的 symbol 清单，只拉这些合约，大幅省时）。
   - **② Coinbase Exchange 1H K 线（`BTC-USD`、`ETH-USD`，2020-07 ~ 2026-05）**：`https://api.exchange.coinbase.com/products/<PRODUCT>/candles?granularity=3600&start=...&end=...`（每批最多 300 根 K 线，带限速与断点续传）。
   - **③ DefiLlama 稳定币全市场日度市值（2020-01 ~ 2026-05）**：`https://stablecoins.llama.fi/stablecoincharts/all`（单次 JSON 请求）。
   - **④ Deribit 1H DVOL 隐含波动率（`BTC`、`ETH`，2021-03-24 ~ 2026-05）**：`https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=<CCY>&resolution=3600&start_timestamp=...&end_timestamp=...`（分页断点续传）。
3. 先跑 `--smoke-test`（离线 mock，零外网）通过后，再后台执行正式采集（如海外源超时使用 `--proxy http://127.0.0.1:7897`）。

## Step 3：只读开发窗质量审计 + 正交性与 21 折 IC 体检（零模型训练）
1. 新增 `scripts/data_ext/audit_batch2.py` → 产出入库报告 `reports/data_ext/batch2_audit.{md,json}`：
   - 严格封存截断：仅对齐 `2020-01-01 ~ 2026-05-31 23:00 UTC`，代码断言 `max(timestamp) < 2026-06-01`（不碰封存盲测集一个字节）。
   - 严格因果对齐核查：日频 DefiLlama 必须滞后至已闭合的 `T-1` UTC 日收（`t` 时刻只能看 `date <= (t - 1 day)` 的收盘值），小时频源严格取 `[t - 1h]` 已闭合 K 线。
   - 输出：(a) 各源起止时间、覆盖率、最长缺口、异常值统计；(b) 预登记衍生特征（见 `batch2_sources.yaml`）与现有 28 维特征的最大 `|corr|`（正交性验证）；(c) 逐币种特征对 `ret_24h_res` 的 21 折滚动截面 Rank IC（全期 / 三时代含 `2022-12~2023-11` 低波期 / 近 10 折）及 t-stat；(d) 市场级特征的 Regime 分位统计（与 `T2` / `C0-seq` 收益状态及截面离散度的相关性，只描述不调参）。
2. **本轮不做任何模型训练**，只交付干净数据底座 + 审计体检报告，供研发团队裁定 Phase 22-B 纳入哪些特征进主面板。

## Step 4：单测、Gate 1 与推送
1. 新增 `tests/test_data_ext_batch2.py`（覆盖解析器、因果滞后防泄露、封存截断断言、离线 `--smoke-test`、与 `src/indep_ai/` 的 AST 隔离）。
2. 同步更新 `AGENTS.md`、`PROGRESS.md`。
3. 跑全量 `uv run pytest -q`（0 failed）、快速回归 `uv run pytest -m "not slow" -q` 与 `uvx ruff check`（除锁定区既有项外 0 报错）。
4. 提交并执行 `git push -u origin feat/p22a-data-ext-batch2`。
