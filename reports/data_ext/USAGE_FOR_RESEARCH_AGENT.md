# data_ext 数据使用说明（面向研究 Agent）

> 生成时间：2026-12-14T06:28:30+00:00（UTC）。本文件里的每一段代码都按顺序在同一个进程里实际跑过（见 ``tests/test_data_ext_quality.py``）。

## 0. 一分钟了解

* 落盘位置 ``data_ext/``（不入库）；下载窗口 2020-01-01 ~ 2026-12-13，窗口末尾里归档还没发布的当月数据来自 REST 快照。全部 UTC。
* 已完整下载并验证：um_klines_1h、spot_klines_1h、um_mark_price_1h、um_premium_index_1h、um_index_price_1h、um_funding_rate、metrics_5m。
* 永续 683 个（含已下架）、现货 477 个；已下架合约全部保留，**没有幸存者偏差**。
* 读取入口 ``src/data_ext/reader.py`` 只读、不改写任何文件；返回 Polars 长表。
* **只能依赖共享底座**：按 AGENTS.md，策略分支（``src/cta`` / ``src/meta_ai`` / ``src/carry`` / ``src/oi_rev`` / ``src/indep_ai``）不得导入 ``src/data_ext``。要用这批数据，请先由研发团队决定是否把它并入共享底座 ``src/data/``，或在研究脚本里直接调用读取入口。

## 1. 代码示例

下面 6 段代码按顺序执行（后面的段落用到前面定义的 ``reader`` / ``registry`` / ``bars`` / ``pl``）。

### 只读入口与标的注册表

```python
from src.data_ext.reader import DataExtReader

reader = DataExtReader("data_ext")      # 只读；默认最多 4 线程、8 GB 内存上限
print(reader.available)                 # 磁盘上有分区的数据集
registry = reader.registry()            # 标的注册表：永续 + 现货
```

### 1H K 线：取窗、严格因果

```python
from datetime import datetime, timezone

import polars as pl

bars = reader.klines("um_klines_1h", start="2024-01-01", end="2024-01-31", symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"])
print(bars.columns)                     # open_time / close_time / available_time / OHLCV / … / source

# 严格因果：只要在该时刻已经收盘的 K 线（available_time <= as_of）
cutoff = datetime(2024, 1, 1, 8, tzinfo=timezone.utc)
known = reader.klines("um_klines_1h", start="2024-01-01", as_of=cutoff, symbols=["BTC/USDT:USDT"])
assert known.filter(pl.col("available_time") > cutoff).height == 0
```

### 冻结占位行与回补行

```python
traded = bars.filter(pl.col("volume") > 0)     # 去掉已下架合约的冻结占位行（成交量 0、价格不变）

archive_only = reader.klines("um_premium_index_1h", start="2026-06-01", end="2026-06-30", include_backfill=False)
with_backfill = reader.klines("um_premium_index_1h", start="2026-06-01", end="2026-06-30")
print(with_backfill["source"].value_counts())   # monthly / rest / rest_backfill
```

### 资金费率

```python
events = reader.funding(start="2024-01-01", end="2024-12-31", symbols=["BTC/USDT:USDT"])
print(events.columns)   # calc_time, funding_rate, interval_inferred_h, interval_segment_h, anomalies, mark_price_rest, …
changes = reader.funding_table("funding_changes")      # 周期变化：symbol, prev_interval_h, interval_h, effective_from
anomalies = reader.funding_table("funding_anomalies")  # 逐条异常：symbol, calc_time, type, detail
```

### metrics

```python
hourly = reader.metrics_hourly(start="2024-01-01", end="2024-01-31", symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"])
print(hourly.columns)   # timestamp, symbol, oi_contracts, oi_value_usd, top_ls_acc_ratio, …, n_samples_5m

raw = reader.metrics_5m(start="2024-01-01", end="2024-01-01", symbols=["BTC/USDT:USDT"])   # 原始 5 分钟行，未去重
```

### 生命周期与质检表

```python
quality = "data_ext/binance/_manifest/quality"
lifecycle = pl.read_parquet(f"{quality}/symbol_lifecycle.parquet")        # 上市 / 下架 / 最后有效时间
gaps = pl.read_parquet(f"{quality}/um_premium_index_1h_gaps.parquet")     # 逐标的缺口明细
status = registry.select("symbol", "exchange_status", "spot_symbol", "spot_multiplier")
```

## 2. 时间语义与对齐注意事项（务必逐条对照）

### 2.1 K 线

* ``open_time`` 是开盘时间，``available_time = open_time + 1h`` 是这根 K 线收盘、数据真正可用的时刻。在 ``open_time`` 时刻的决策只能用 ``available_time <= open_time`` 的行；直接用 ``as_of=`` 最不容易出错。``close_time`` 是归档发布的收盘时间，原样保留：UM 的四个序列恒为开盘 + 1 小时 − 1 毫秒；**现货在停牌 / 故障前后的最后一根会提前收盘**（``close_time`` 是最后一笔成交的时刻，质量报告 2.2 列出了全部小时），这些小时的成交量与可用时间要单独看待。
* ``open_time`` 与主仓库现有 ``data/panel`` 的 ``timestamp`` 是同一个时刻：核心窗内两边共同 13,917,317 个键，OHLCV 逐列不一致 0 行。现有面板的 ``funding_rate`` 列挂在**结算时刻所在的那根 K 线**上，它的非零值 data_ext 都能复现。但该列只来自月度归档，有 723 个小时 data_ext 记录了非零结算而它是 0（现有面板漏记，见质量报告第 9 节）。
* ``source`` 列：``monthly`` = 月度归档；``rest`` = 当月尾部（K 线）或 REST 独有的结算（资金费率）；``rest_backfill`` = 归档空洞的 REST 定点回补。三者取值口径一致（缺口两端、重叠结算都核对过），但**当月尾部会随快照更新**，月度归档发布后以归档为准重建。
* **已下架合约的冻结占位行**：下架后归档仍按小时发布「价格不变、成交量为 0」的行，可持续数年。永续成交价里这样的行占 9.12%。做筛选 / 估值前先过滤 ``volume > 0``；标记价、溢价指数、指数价格没有成交量，用 ``symbol_lifecycle`` 表的 ``*_last_valid`` 截断尾部。
* 现货与永续的对应：注册表 ``spot_symbol`` / ``spot_multiplier``。``1000PEPE`` 永续的价格是现货 ``PEPE`` 的 **1000 倍**、数量是现货的 1/1000，不可直接比较；价格比一律按主线公式 ``perp_close / (multiplier × spot_close)``（``src/carry/universe.py``）计算，约等于 1 才说明配对正确（方向写反会得到 10^6）。
* 溢价指数是有符号的（围绕 0 波动）；归档有整段空洞，空洞里的行来自 REST 回补，带 ``source`` 标注。
* 同名符号可能被新资产复用（如现货 ``LUNA/USDT``、指数价格 ``LUNAUSDT``），或面值单位变更：质检表里 ``suspect_unit_change_or_symbol_reuse`` 为真的标的，使用前必须逐个核对，做收益时要在 discontinuity 处截断。

### 2.2 资金费率

* ``calc_time`` 是毫秒级的实际结算时刻（带毫秒抖动，原样保留），结算费率到这一刻才确定；跨过结算时刻持有的仓位按 ``费率 × 结算标记价 × 持仓`` 结算。``mark_price_rest`` 是 REST 给出的结算时刻标记价（2023-10-31 起才有，更早为空）。
* **不要假设 8 小时**：683 个合约里有 590 次结算周期变化，按合约最近一段确认周期分布为 1 小时 11 个、2 小时 2 个、4 小时 509 个、8 小时 161 个。用 ``interval_segment_h``（所在确认段的周期）或 ``prev_gap_ms``，不要写死每天 3 次。
* ``funding_interval_hours_published`` 是归档文件公布的周期，可能在周期变更后滞后；``interval_inferred_h`` 才是相邻两次结算的实际差值。``anomalies`` 列带逐条标注（漏结算、离整点、公布值不符等），只标注不修改，请按需过滤。
* 历史上的费率上下限（cap / floor）变更记录没有免费来源；``fundingInfo`` 快照只是当前规则。

### 2.3 metrics

* 请用 ``reader.metrics_hourly()``：严格照搬锁定的因果聚合（小时 H 只用 ``[H:00, H:55]`` 的样本，去重规则同现有面板），列名与现有 ``data/metrics_panel`` 一致，并在 ``H+1:00`` 之前零泄露。取窗两端只会返回窗口完整的小时。
* 真实数据核对：data_ext 自己下载的归档经它聚合后，对现有 ``data/metrics_panel`` 逐键逐列核对——现有面板 207 个合约、2022-11-01 00:00 ~ 2026-11-30 23:00 的范围内，两边都有的 5,152,617 行里不一致 36,812 行，仅现有面板有 0 行、仅 data_ext 有 569 行——**不一致**（质量报告第 7、8 节）。需要与已入库结果逐字节可比的研究继续用现有面板；其余研究可以直接用读取入口，但 2026-06-19 ~ 2026-06-30 这一段有一部分小时的 1H 取值与现有面板不同（差一个 5 分钟快照）。
* **Binance 会事后重写历史归档**：metrics 的日度归档里有 450,830 个（76.8%）在数据日 2 天之后还被修改过（2023-06-16 ~ 2026-12-12），主仓库现有面板的一部分就是这样对不上的。data_ext 落盘的是下载当时的版本；``ingest.py`` 每次都会报出「本地下载之后又被重写」的归档数，默认不重下，``--refresh-updated`` 才换成桶里的新版本——那会改变历史取值，先经研发团队确认。
* 原始 5 分钟行 ``create_time`` 是归档标签，两种口径并存（多数文件 ``00:00 ~ 23:55`` 记区间开始，少数合约 ``00:05 ~ 次日 00:00`` 记区间结束），Binance 在 2026-06-25 前后还整体改过一次，**不能当成精确的可用时刻**。``metrics_5m()`` 不去重：同一个日度文件里同一个 ``(symbol, create_time)`` 可能出现两次（2020 ~ 2021 年的文件里常见）。分区按标签所在月存放，按 ``year= / month=`` 目录直读也不会漏掉月初的行。
* 1H 聚合有信息损失（主动买卖比的小时内方差约九成被抹平，持仓量小时内波动中位数见质量报告）；需要更细粒度时直接用 5 分钟行并自行去重。

### 2.4 样本外纪律

* 2026-11-30（最后一个完整自然月）及之前的数据与主仓库现有面板重叠（K 线与资金费率自 2022-11-01 起）；其中样本外窗口 2023-12-01 ~ 2026-11-30 是 AGENTS.md 所说的「历史研究对照窗」，不是未见样本外的证据。
* 2026-12-01 起的数据（归档与 REST 快照）是真正的新增前向数据：按 AGENTS.md，假说的最终裁决要留给 2026-12 之后的前向数据，**不要拿它调参、选阈值或挑种子**。

## 3. 不要做的事

* 不要改写 ``data_ext/`` 下的任何文件；读取入口是只读的，质检与报告也都只读。
* 不要用全历史的均值 / 标准差做标准化；横截面统计量只在单一时间戳内计算。
* 不要用 ``open_time`` 时刻的收盘价成交；不要把缺失当成 0（缺线不补行，``null`` 就是「交易所没发布」）。
* 不要绕过 ``src/data_ext`` 直接读原始 zip：时间戳单位（毫秒 / 微秒）、表头有无、空字符串都要经解析层归一。
* 不要在 ``configs/data_ext.yaml`` 里写任何策略参数；它只有数据接入、资源上限、时间范围与路径。

## 4. 文件布局

```
data_ext/binance/
  um_klines_1h/            year=YYYY/month=MM/<SYMBOL>.parquet   清洗后分区（zstd）
    raw/<SYMBOL>/*.zip       原始月度归档（未改动）
    raw/rest/<UTC 时间戳>/   当月尾部的 REST 原始响应 + snapshot.json
    raw/rest_backfill/<UTC 时间戳>/  归档空洞回补的 REST 原始响应（每个标的一个 JSON）
    rest_backfill.parquet    归档空洞的 REST 回补行（source = 'rest_backfill'）
  spot_klines_1h/ um_mark_price_1h/ um_premium_index_1h/ um_index_price_1h/   同上
  um_funding_rate/         funding_rate.parquet + funding_intervals / funding_changes / funding_anomalies
    raw/rest/<UTC 时间戳>/   REST 全历史结算记录（每个标的一个 JSON）+ snapshot.json；raw/rules/ 是 fundingInfo 规则快照
  metrics_5m/              year=YYYY/month=MM/<SYMBOL>.parquet   create_time 落在该月的行（按标签所在月分区）
  _manifest/               symbols.parquet（注册表）、<dataset>.parquet（归档清单）、各步骤汇总 JSON、quality/（质检表）、discover / audit 日志
  _state.sqlite            下载状态（断点续传的依据）
  _logs/                   ingest / build / tail / report 日志
```

## 5. 命令速查

```bash
uv run --extra ingest python scripts/data_ext/discover.py --proxy http://127.0.0.1:7897
uv run --extra ingest python scripts/data_ext/ingest.py   --proxy http://127.0.0.1:7897 [--datasets um_klines_1h …] [--symbols BTCUSDT …] [--verify] [--refresh-updated]
uv run --extra ingest python scripts/data_ext/tail.py     --proxy http://127.0.0.1:7897 [--skip-funding]
uv run --extra ingest python scripts/data_ext/build.py    [--datasets …] [--symbols …] [--force]
uv run --extra ingest python scripts/data_ext/report.py   --proxy http://127.0.0.1:7897 [--no-metrics] [--no-backfill]
uv run --extra ingest python scripts/data_ext/audit.py    --main-repo-root .          # 现有 metrics_panel 对主仓库原始归档的审计
```

``--extra ingest`` 与主仓库的数据构建是同一套环境（不另装依赖；``data_ext`` 本身只用到 polars / duckdb，不需要 torch）。代理只通过 ``--proxy`` 或 ``network.proxy`` 传入，不写死；海外源直连可用时不传 ``--proxy``。

