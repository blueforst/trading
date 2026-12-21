# Phase 22-A 事前登记：`data_ext` Batch 2 免费正交数据源采集与 21 折 IC 体检

> 登记时间：2026-12-21（开工前，先于采集代码、任何数据落盘与任何审计计算）｜基线提交：`d76907d80f7d5ab34b329feeb99fa901e0ada962`
> （`feat/p21-grad-balance` 的 `4531df890b` 以 `--no-ff` 并入后的 `main`，树与 `4531df890b` 逐字节相同）｜分支：`feat/p22a-data-ext-batch2`。
> 设计依据：研发团队随任务下达的《Phase 22-A 任务规格书》（原件入库为 `docs/PHASE22A_TASK_SPEC.md`）、事前登记的源与候选特征清单
> `batch2_sources.yaml`（原件入库为 `docs/phase22a_batch2_sources.yaml`）与执行指令 `README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE22A_README_GLM_PROMPT.md`；两份文件名只加了阶段前缀，内容逐字不改）。
> 本文件把研发团队的裁决、数据源规格、因果规则与工程侧取的口径先登记进仓库；开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过端点结构探测（三份任务书列明的四个端点各取一小段开发窗内的响应，核对字段、起止边界与分页上限），
> 没有计算、也没有看过任何一个候选特征、相关系数或 IC。

## 0. 研发团队的正式裁决（任务书第 1 节，开工前已生效）

1. **批准合入 `feat/p21-grad-balance`（`4531df890b`）到 `main`**：`--workers 3` 多进程按 seed 切片并行在 CPU / CUDA 合成面板与真实开发面板上
   都通过逐位一致（`max abs diff = 0`）验证，单场训练从约 3.2 小时压到 `52 ~ 56` 分钟（约 3.2× 提速），锁定区 0 改动，`1,844 passed`。
   Step 0 已执行：`--no-ff` 合并提交 `d76907d`（树与 `4531df890b` 逐字节相同），快速回归 `uv run pytest -m "not slow" -q` 1293 passed /
   552 deselected（89.11 秒），`uvx ruff check` 只剩锁定裁判层 `src/judge/` 既有的 6 条 B905，已推送 `origin/main`。
2. **科学证伪结论（本轮切换到数据扩维的理由）**：
   - 降低 `lambda_gross`（`0.10 → 0.05 / 0.03`）把 `‖∇gross‖/‖∇pred‖` 压回 `[1.37×, 2.42×]`、裁剪率压到 `0.0% ~ 1.8%`，但种子组极差没有随比值收敛，
     而且在同一份冻结预测上切换 `db03 → db06` 使极差反向剧烈摆动（`G5F3` `0.109 → 0.526`、`G3F2` `0.579 → 0.131`）。
   - 在相同的 28 维 OHLCV + 资金费特征上累计 70 场运行（210 条账本）之后 `n_eff` 仍是 `2.8049`（第一特征值占 59.25%），全部损失 / 执行变体
     都落在 `1.15 ~ 1.41` 的同一条夏普平台期（16 组配对 Bootstrap 全部跨 0）。
   - **裁定**：停止在当前 28 维特征上继续网格搜索 `λ / deadband`；进入原定路线图的**分支 B — `data_ext Batch 2` 免费全历史正交数据扩维**。
3. **对上一轮 `PROGRESS.md` 里 5 条待办的逐项裁定**：
   - **(1) 种子组极差**：暂不单独做早停轮次只读排查；视为 3 种子小组 + 离散门槛状态机在 28 维低信噪比面板上的固有方差，先通过 Batch 2
     提升信号信噪比。
   - **(2) 统一 P0 执行基线**：代码默认继续维持 `false`（保历史复现锁），所有新实验配置显式开启。
   - **(3) `--workers 3`**：正式定为后续正式训练的标准启动方式（代码默认仍是 `1`；单场内存峰值约 24 GB，本机 64 GB RAM 下逐场顺序运行）。
   - **(4) `G5F3` / `G3F3` / `G3F3-db06`**：都不另立补充网格对照。`G3F3-db06` 以 `1.356` 夏普、`40.6×` 换手、`-9.67%` MDD、`0.15%` 压力档
     `1.187`、`DSR(N_eff) = 0.9941 (3/3)` 拿到双参照 5 / 6，记为 **28 维面板的参考锚点**，等 Batch 2 特征加成后再冲击 6 / 6。
   - **(5) 阶段二十一登记第 8 节的口径说明**：全部确认。

## 1. 背景与基线事实（开工前对入库文件逐项核实）

- 任务书第 1 节引用的数字对 `reports/indep_ai/dsr_audit/summary.json`、`reports/indep_ai/p21_g03_f03_db06/summary.json` 与
  `reports/indep_ai/phase21_grad_balance/comparison.json` 核对：试验池 70 场、`n_raw` 210、`n_eff` 2.804879、`sr_var_daily` 3.056254e-04，
  第一特征值占比 0.592594（任务书写 59.25%，四舍五入是 59.26%）；`G3F3-db06` 基准档跨组中位净夏普 1.355899、最大回撤中位 -9.6741%、
  `0.1500%` 档 1.187136、年化单边换手 213.11 ÷ (1918 / 365.25) = 40.57×、`DSR(N_eff)` 0.994116（g1 / g2 / g3 = 0.9961 / 0.9615 / 0.9941，
  三组全过）。全部一致。
- **开发面板**（`outputs/p13a_dev_panels/panel`，只读）：2020-01-01 00:00 ~ 2026-05-31 23:00 UTC，77 个月度分区、12,468,006 行、**667 个标的**、
  **17,502 个 (标的, 自然月) 组合**。任务书对源 1 的规模估计「约 20 ~ 60 个历史 Top-20 币种」偏小：面板铺的是出现过的全部标的
  （月度训练池的并集），执行指令要求「先从面板读取出现过的 symbol 清单，只拉这些合约」，所以源 1 按 17,502 个归档全量拉取。
- **Batch 1 已经落过同一份溢价指数**：`data_ext/binance/um_premium_index_1h/`（全市场 684 个标的目录，21,294 个状态为 ok 的归档，
  `.CHECKSUM` 核对按 2% 抽样），开发面板的 `aux_panel` 也已带 `premium_close / premium_high / premium_low`。本轮的处理见第 3.3 节：
  Batch 2 仍按任务书在 `data_ext/batch2/` 下独立落盘开发窗子集，每个归档都与桶里的 `.CHECKSUM` 核对，并在审计里与 `aux_panel` 交叉核对。

## 2. 红线与铁律

- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **`src/indep_ai/` 本轮零修改**（代码、配置与已入库汇总都不动）；审计需要的 28 维特征、月度 Top-20 币池、24H 标签与截面残差在 `src/data_ext/`
  内按锁定定义逐位复刻（第 5.1 节），由测试对照原实现证明逐位一致，不靠跨包 import。
- **双向 AST 隔离不变**：`src/data_ext/` 与 `scripts/data_ext/` 只 import `src.data_ext` 与共享底座（`tests/test_data_ext_isolation.py`）；
  审计只以文件方式只读开发面板与已入库汇总，不 import 任何策略分支。
- **封存**：`2026-06-01 00:00 UTC` 起是封存盲测集，`2026-12-01` 起是实盘前瞻封存区。采集与审计都只落在 `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`，
  每一处落盘与读入都断言 `max(timestamp) < 2026-06-01 00:00 UTC`；封存线之后的数据不落盘、不读入、不进任何统计。
- **零训练、零调参、不筛选**：本轮不训练任何模型，不算任何策略绩效的提名或晋级；审计只描述。看到任何数字之后不改窗口、阈值、样本口径或分位口径，
  不追加未登记的候选特征。
- **资源红线沿用数据扩展底座**：同一数据源并发 ≤ 4、CPU 线程 ≤ 4、数据盘剩余低于 100 GB 或 20% 自动暂停；代理只经命令行 `--proxy` 传入。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收。**

## 3. 数据源规格与采集口径

### 3.1 时间语义与因果对齐（四个源统一）

- 小时频源（源 1 / 2 / 4）每一行记 K 线的**开盘时刻** `open_time`（UTC 整点）与**可用时刻** `available_time = open_time + 1h`（该 K 线闭合的时刻）。
  决策时点 `t` 只读满足 `available_time <= t` 的最新一根，也就是 `[t - 1h, t)` 及更早的已闭合 K 线；缺线时取更早的最新一根，不后向填充。
- 日频源（源 3）每一行记快照日 `snap_date`（UTC 自然日，响应里的时间戳全部落在 00:00 UTC）与
  `available_time = snap_date + 1 个自然日`（00:00 UTC）。决策时点 `t` 只读满足 `available_time <= t` 的最新一行，等价于任务书的
  `snap_date <= (t.date() - 1 day)`：当日 00:00 的快照要到次日 00:00 才可用，强制滞后 1 个完整自然日。
- Deribit 的历史起点是 `2021-03-24 00:00 UTC`：此前的全部 DVOL 候选特征保持 `NaN`，另带显式可用掩码 `dvol_avail`，**绝不前向回填**。
- Binance 一侧的参照价：`binance_btc_close` / `binance_eth_close` 取 Binance **现货** `BTCUSDT` / `ETHUSDT` 1H K 线（Batch 1 已入库的
  `spot_klines_1h`，经 `DataExtReader.klines(..., as_of=t)` 只读），与 Coinbase 同一根 `[t - 1h, t)` 已闭合 K 线的收盘价对齐；任一侧缺线记 `NaN`。

### 3.2 四个源、分页与限速（开工前探测到的事实一并登记）

| 源 | 端点 | 请求窗口（闭区间，含两端） | 单次上限与分页 | 预期范围 | 本机连通 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 源 1 `binance_um_premium_1h` | `https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/<SYMBOL>/1h/<SYMBOL>-1h-YYYY-MM.zip` | 一个 (标的, 自然月) 一个归档 | 每个归档另取同名 `.CHECKSUM` 核对 sha256 | `2020-01` ~ `2026-05`，开发面板的 17,502 个 (标的, 月) | 直连 |
| 源 2 `coinbase_spot_1h` | `https://api.exchange.coinbase.com/products/<PRODUCT>/candles?granularity=3600&start=<ISO>&end=<ISO>` | `[a, a + 299h]`，下一页 `a += 300h` | 每次最多 300 根 → 每个标的 174 次请求 | `2020-07-01 00:00` ~ `2026-05-31 23:00`，`BTC-USD` / `ETH-USD` | 直连失败（WinError 10051），经 `--proxy http://127.0.0.1:7897` |
| 源 3 `defillama_stablecoins_1d` | `https://stablecoins.llama.fi/stablecoincharts/all` | 单次请求，零分页 | 响应是 2017-11-29 至今的逐日列表 | 落盘只留 `snap_date <= 2026-05-31` | 经 `--proxy` |
| 源 4 `deribit_dvol_1h` | `https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=<CCY>&resolution=3600&start_timestamp=<ms>&end_timestamp=<ms>` | `[a, a + 720h]`，下一页 `a += 721h` | 单页最多 1,000 条；721 条 < 上限，响应若带 `continuation` 即报错，不静默接受截断页 → 每个币种 64 次请求 | `2021-03-24 00:00` ~ `2026-05-31 23:00`，`BTC` / `ETH` | 直连失败，经 `--proxy` |

- 源 2 的响应行是 `[time, low, high, open, close, volume]`（`time` = 该小时桶起点的纪元秒，最新在前），落盘统一为 `open / high / low / close / volume`。
- 源 3 的取值字段是 `totalCirculatingUSD.peggedUSD`（美元计价的全部 USD 锚定稳定币流通量）；`totalCirculating.peggedUSD`（币本位数量）另存一列备查。
- 源 4 的响应行是 `[timestamp_ms, open, high, low, close]`；DVOL 以百分数点报出（55.3 = 55.3%），特征里统一除以 100。
- 限速：归档源沿用配置的 `rate_per_sec`（30 / 秒），REST 源每个请求间隔 0.25 秒（任务书建议 0.2 ~ 0.3 秒防 429）；三个 REST 源各用独立的并发闸门，
  同一数据源在途请求不超过 `--workers`（硬上限 4）。退避、熔断与重试沿用 `src/data_ext/http.py`。

### 3.3 源 1 的落盘方式（Batch 1 已有同一份归档）

Batch 1 的 `um_premium_index_1h` 是全市场全历史（到 2026-12-13）、`.CHECKSUM` 只按 2% 抽样核对；本轮不在 Batch 1 的目录里增删任何文件。
Batch 2 按任务书把开发窗子集**独立重落**到 `data_ext/batch2/`：17,502 个归档逐个从桶里重新下载，每个都与桶里的 `.CHECKSUM` 核对 sha256
（100% 核对，强于 Batch 1 的抽样口径）；桶里没有该月归档（GET 404）记 `missing`，是确定结果而不是失败。审计另把 Batch 2 的溢价收盘 / 最高 / 最低
与开发面板 `aux_panel` 的同名列逐行交叉核对（第 5.6 节），用来确认「重落的归档 == 已入库实验一直在用的那份溢价」。

### 3.4 落盘布局（`data_ext/batch2/`，不入库，`/data_ext/` 已在 `.gitignore` 与 `.git/info/exclude`）

```
data_ext/batch2/
  _state.sqlite                                   # 断点续传的状态表（dataset, key, status, size, n_rows, sha256, error）
  _logs/ingest_batch2.log
  _manifest/<source>.parquet                      # 逐归档 / 逐页清单
  _manifest/batch2_ingest_summary.json            # 各源的状态、计数、起止时刻、体积
  raw/binance_um_premium_1h/<SYMBOL>/<SYMBOL>-1h-YYYY-MM.zip
  raw/coinbase_spot_1h/<PRODUCT>/<start>_<end>.json      # 每次请求的原始响应
  raw/deribit_dvol_1h/<CCY>/<start>_<end>.json           # 每次请求的原始响应
  raw/defillama_stablecoins_1d/<UTC 戳>/stablecoincharts_all.json   # 内存里截断之后的列表（只含 snap_date <= 2026-05-31）
  binance_um_premium_1h/year=YYYY/month=MM/data.parquet    # symbol, open_time, close_time, available_time, open, high, low, close
  coinbase_spot_1h/<PRODUCT>.parquet                        # product, open_time, close_time, available_time, open, high, low, close, volume
  deribit_dvol_1h/<CCY>.parquet                              # currency, open_time, close_time, available_time, open, high, low, close
  defillama_stablecoins_1d/data.parquet                     # snap_date, available_time, total_circulating_usd_pegged_usd, total_circulating_pegged_usd
```

`symbol` 用归档目录名（`BTCUSDT`），与开发面板统一符号（`BTC/USDT:USDT`）的映射取自 Batch 1 的注册表 `data_ext/binance/_manifest/symbols.parquet`。

### 3.5 封存处理（四个源各自的硬约束）

- 源 1 只请求 `2020-01` ~ `2026-05` 的月度归档；转换后断言 `max(open_time) < 2026-06-01 00:00 UTC`。
- 源 2 / 源 4 的请求窗口右端是 `2026-05-31 23:00 UTC`（闭区间），接口不会返回封存线之后的 K 线；落盘前再断言 `max(open_time) < 2026-06-01 00:00 UTC`。
- 源 3 的单次响应包含封存线之后的行：采集器在内存里**只比较日期字段**，先丢弃 `snap_date > 2026-05-31` 的行（这些行的数值不读、不解析），
  再落盘；持久化的原始快照就是截断后的列表。断言 `max(snap_date) <= 2026-05-31`。

### 3.6 断点续传、冒烟与状态词汇

- **断点续传**：每个归档 / 每页请求成功即写状态表与原始快照；中断后原命令重跑只补状态不是 `ok` 的单元，已成功的单元不重新请求。
  既有数据扩展底座的状态表（`src/data_ext/state.py`）只用于 Batch 2 自己的 `_state.sqlite`，不打开、不改写 Batch 1 的 `_state.sqlite`。
- **`--smoke-test`**：离线 mock（注入的 `fetch`，零外网请求）走完整条「请求 → 解析 → 封存断言 → 落盘 → 读回」链路，只写临时目录，不写 `data_ext/`、
  不写 `reports/`；mock 响应里故意夹带封存线之后的行与缺线，用来验证截断与断言。
- **`--sources all|premium|coinbase|defillama|deribit`**：缺省全部；按 premium → coinbase → defillama → deribit 的顺序处理。
- **状态词汇**（每个源六选一，沿用数据扩展底座的既定词汇）：已完整下载并验证（全部单元都已了结为 `ok` 或 `missing`，`ok` 的全部核对通过）/
  已部分下载 / 正在下载 / 仅完成接口验证 / 免费渠道不可获得 / 按计划暂缓。接口可访问不得写成已完整下载。

## 4. 候选特征口径（16 个；名字与公式来自登记的 `batch2_sources.yaml`，这里只补工程口径）

记号：决策时点 `t`（UTC 整点）；`b` 是该源在 `t` 的 as-of K 线（`available_time <= t` 的最新一根）；「最近 W 个槽位」是以 `b` 的开盘时刻结尾的小时网格上的
W 个连续槽位，缺线槽位不参与。滚动统计的有效槽位下限取 `ceil(2W / 3)`（24 → 16，168 → 112），不足记 `NaN`；标准差 ddof = 1；`1e-8` 来自 yaml。

| 候选特征 | 源 | 取值口径 |
| :--- | :--- | :--- |
| `prem_close_1h` | 源 1 | `b` 的溢价指数收盘价 |
| `prem_mean_24h` | 源 1 | 最近 24 个槽位溢价收盘价的均值 |
| `prem_z_168h` | 源 1 | (收盘价 − 最近 168 槽均值) / (最近 168 槽样本标准差 + 1e-8) |
| `prem_chg_24h` | 源 1 | 最近 24 槽均值 − 再往前 24 槽均值（两段各需 ≥ 16 个有效槽位） |
| `prem_range_24h` | 源 1 | 最近 24 槽 (最高 − 最低) 的均值 |
| `cb_btc_prem_1h` | 源 2 | (Coinbase `BTC-USD` 收盘 − Binance 现货 `BTCUSDT` 收盘) / Binance 收盘，同一 as-of 小时 |
| `cb_btc_prem_z_168h` | 源 2 | `cb_btc_prem_1h` 的 (x − 168 槽均值) / (168 槽样本标准差 + 1e-8) |
| `cb_eth_prem_z_168h` | 源 2 | 同上，Coinbase `ETH-USD` 对 Binance 现货 `ETHUSDT` |
| `cb_btc_vol_share_24h` | 源 2 | 最近 24 槽 Coinbase `BTC-USD` 成交额（USD）之和 ÷ (Coinbase 之和 + Binance 现货 `BTCUSDT` 成交额之和)；两侧都有效的槽位不足 16 个记 `NaN` |
| `stable_mcap_chg_7d` | 源 3 | S[D] / S[D − 7 个自然日] − 1，D 是 as-of 快照日，S 是 `totalCirculatingUSD.peggedUSD` |
| `stable_mcap_chg_30d` | 源 3 | S[D] / S[D − 30 个自然日] − 1 |
| `stable_mcap_accel` | 源 3 | `stable_mcap_chg_7d` − `stable_mcap_chg_30d` / 4.2857 |
| `btc_dvol_level` | 源 4 | `b` 的 BTC DVOL 收盘 / 100 |
| `btc_dvol_chg_24h` | 源 4 | (`b` 的收盘 − 开盘时刻早 24h 的那一根的收盘) / 100 |
| `btc_iv_rv_spread` | 源 4 | `btc_dvol_level` − `btc_rv_7d_ann`；`btc_rv_7d_ann` = 开发面板 BTC 永续 1H 对数收益在最近 168 槽的样本标准差 × √(24 × 365) |
| `eth_btc_dvol_spread` | 源 4 | (ETH DVOL 收盘 − BTC DVOL 收盘) / 100，同一 as-of 小时 |

任一输入缺失时特征记 `NaN`，不插值、不回填；Deribit 的 4 个特征在 `2021-03-24 00:00 UTC` 之前恒为 `NaN`。

## 5. 审计口径（`reports/data_ext/batch2_audit.{md,json}`；只描述，不筛参、不训练、不提名）

### 5.1 参照复刻（AST 隔离下的唯一办法）

审计要用的「现有 28 维特征、月度成熟 Top-20 币池、24H 含资金费标签与截面残差」在 `src/data_ext/batch2_audit.py` 内按锁定定义**逐位复刻**
（`p13a_base` 的常数：币池 4,320 / 720 / 5,000 万 / Top-20 / 168 / 0.05，窗口 168 根、有效 ≥ 152 根且 `t − 1h` 有效，各通道预截断，`cs_residual` 去均值）。
`tests/test_data_ext_batch2.py` 在合成面板上把复刻与 `src.indep_ai.dataset` / `src.indep_ai.universe` 的原实现逐项对照，要求最大绝对差为 0。

### 5.2 决策时点与截面（正交性与 IC 体检共用同一份样本）

- 决策时点：每天 **00:00 UTC** 一次（主回测的 `trading.decision_hours: 24` 时钟），`2021-03-01 ~ 2026-05-31`，共 1,918 天。
- 截面成员：该月因果 Top-20 币池成员里入窗资格成立的样本（窗口内有效 K 线 ≥ 152 根且 `t − 1h` 有效）。
- 标签 `ret_24h_res`：`y = open[t + 24h] / open[t] − 1 − Σ 资金费[t, t+24h)` 在同一时点内对全部有效标签去均值（与独立 AI 线的 `cs_residual` 同一口径）。

### 5.3 (a) 覆盖率与质量表

逐源：预期窗口、实际起止时刻、行数、覆盖率（小时频源 = 行数 ÷ 预期窗口内的小时槽位总数；逐币种的源 1 = 开发面板 12,468,006 行里配上溢价 K 线的占比）、
最大连续缺口（以预期槽位计）、时间戳重复 / 乱序数、异常值比例（相邻两根收盘价之差的稳健 z = |Δ − median(Δ)| / (1.4826 × MAD(Δ) + 1e-12) > 10 的占比，
以及收盘价非有限或非正的占比）、原始快照与 Parquet 的体积、采集状态（六选一）。预期窗口取第 3.2 节的范围。

### 5.4 (b) 因果对齐证明

- 边界时点抽样：`2021-03-01 00:00`、`2021-03-24 00:00`、`2024-01-02 00:00`、`2024-01-02 07:00`、`2024-01-02 23:00`、`2026-05-31 23:00` UTC。
  逐 (时点, 源) 列出被采用的原始记录时间戳、它的 `available_time`、滞后量 `t − available_time`，以及第一根**没有**被采用的记录（`available_time > t`）。
- 全局断言：审计用到的每一个决策时点上，四个源都有 `max(available_time − t) ≤ 0`；另报滞后量的最小 / 中位 / 最大（小时）。

### 5.5 (c) 正交性体检

在 5.2 的样本上把 (时点, 合约) 对汇总，逐个候选特征对 28 维特征的每一维算 Spearman 秩相关（并列取平均名次）。每个候选报 `max |ρ|`、最相关的旧特征名与
有效样本数；16 × 28 的完整矩阵进 JSON。不设阈值、不做筛选。

### 5.6 与开发面板 `aux_panel` 的交叉核对

开发面板的行与 Batch 2 溢价 K 线按 (统一符号, `open_time = timestamp`) 对齐：两侧行数、任一侧缺失的行数、`close / high / low` 的最大绝对差与 Spearman。

### 5.7 (d-逐币种) 21 折截面 Rank IC

- 每个日度截面：`prem_*` 对 `ret_24h_res` 的 Spearman 秩相关，成员取特征与标签都有限的样本，不足 5 个成员的时点对该特征跳过。
- 每个特征报：有效天数 N、均值、标准差（ddof = 1）、ICIR = 均值 / 标准差、逐日 t-stat = ICIR × √N、Newey-West t-stat（Bartlett 权重，滞后 7 天）、
  IC > 0 的天数占比。
- 三时代：A `2021-03 ~ 2022-11`（7 折）/ B `2022-12 ~ 2023-11`（4 折，低波枯水期）/ C `2023-12 ~ 2026-05`（10 折 = 近 10 折），三段恰好铺满 21 折；
  另逐折报均值 IC（21 个）与近 10 折均值。

### 5.8 (d-市场级) Regime 分位统计

- 每个日度决策时点上，8 个市场级特征（因果对齐后）分别对以下三个对象算 Spearman：未来 24H 截面收益离散度（当期币池内 `y` 的截面标准差，ddof = 1）、
  未来 24H BTC 波动率（BTC 永续 1H 对数收益在 `[t, t + 24h]` 上的标准差 × √24）、策略基准档日净收益。
- 策略名单（两份任务书的并集，四条）：`G3F3-db06` = `p21_g03_f03_db06`、`T2-db06` = `p20_t2_db06`（任务书第 3 节），`T2` = `p20_t2_c2_f06`、
  `C0-seq` = `p16_c0_seq`（执行指令 Step 3 (d)）。日收益取入库汇总里基准档 `0.0800%` 的逐日序列：入库日收益按 UTC 自然日盖戳，
  D 日的收益覆盖 `[D 00:00, D + 1 00:00)`，与 `t = D 00:00` 的特征配对。
- 条件三分位：按特征在该策略全部日期上的 1/3 与 2/3 分位切低 / 中 / 高三档（分位边界用全窗样本，只作描述，不是可交易的切分），
  每档报天数、日均收益（bps）、日胜率、年化夏普（× √365）、累计收益、最大回撤；逐集成组计算后取 3 组中位。
- 读入闸门：先读 `config_snapshot.yaml` 认定 21 折开发窗（`n_folds = 21`、`oos_start = 2021-03-01`、`oos_end = data.end = 2026-05-31`、
  `sealed_from = 2026-06-01`）才打开 `summary.json`，打开后断言基准档是 `0.0800%`、全部日期落在 `2021-03-01 ~ 2026-05-31`；认定不了的汇总一个字节都不打开。

## 6. 交付清单与报告位置

- 事前登记：本文件；原件：`docs/PHASE22A_TASK_SPEC.md`、`docs/phase22a_batch2_sources.yaml`、`docs/PHASE22A_README_GLM_PROMPT.md`。
- 采集：`src/data_ext/batch2.py` + `scripts/data_ext/ingest_batch2.py`（`--proxy`、`--smoke-test`、`--sources`、`--workers`、`--root`；断点续传）。
- 审计：`src/data_ext/batch2_audit.py` + `scripts/data_ext/audit_batch2.py`（只读；`--root`、`--reports-dir`、`--gate-1` 如实告知 pytest 与 Ruff 的结论）
  → `reports/data_ext/batch2_audit.md` 与 `reports/data_ext/batch2_audit.json`（两份都小于 2 MB，只有 `.md` / `.json` 进 `reports/data_ext/`）。
- 测试：`tests/test_data_ext_batch2.py`（解析器、因果滞后防泄露、封存截断断言、离线 `--smoke-test`、与 `src/indep_ai/` 的 AST 隔离、
  参照复刻对原实现逐位一致、常数对登记 yaml 逐项一致）。
- `AGENTS.md` 阶段二十二-A 段与架构表一行、`PROGRESS.md` 收工记录。

## 7. 停止条件

- 任何一处封存断言失败（落盘或读入的数据出现 `2026-06-01 00:00 UTC` 及之后的记录）→ 立即停止，不写审计报告，保留诊断。
- 锁定区或 `src/indep_ai/` 出现任何改动、AST 隔离测试失败 → 停止并回退。
- 某个源重试耗尽仍不可达 → 该源如实记「免费渠道不可获得」或「已部分下载」，其余源照常；审计如实报告缺口，不补算、不估算。
- 审计的因果对齐全局断言失败 → 停止并报告。

## 追加记录

（开工后在此追加，不改写上面的登记项。）

### 2026-12-21 · 追加 1：采集与工程事实（审计结果见追加 2；凡与上文登记项不同的地方都标「口径说明，请研发团队确认」）

1. **模块布局与第 6 节交付清单的差别（口径说明，请研发团队确认）**：审计代码落成四个模块——`src/data_ext/batch2.py`（采集）、`batch2_reference.py`（第 5.1 节的逐位复刻，单独成模块以便测试对照原实现）、`batch2_audit.py`（因果对齐、候选特征、覆盖率、交叉核对）与 `batch2_stats.py`（Rank IC、正交性、Regime 统计与报告渲染）。`src/indep_ai/` 零改动，AST 隔离不变；`src/data_ext/` 既有模块只在 `state.py` 里新增一个与 `set_etag` 同构的 `set_checksum_verified`（追加 3 的复核补记用），其余零改动。
2. **`_OLD` 映射**：开发面板里同名复用断层之前的标的记作 `<BASE>_OLD/USDT:USDT`（如 `LUNA_OLD/USDT:USDT`），Batch 1 注册表 `symbols.parquet` 里没有这一行。采集器与审计都按去掉 `_OLD` 的归档目录名（`LUNAUSDT`）取归档；审计的 (归档目录名, 自然月) → 统一符号映射只认开发面板实际出现过的组合。
3. **源 2 的请求数**：每个标的 173 次请求（第 3.2 节写 174 次）——2020-07-01 00:00 ~ 2026-05-31 23:00 共 51,864 个小时槽位，每页 300 根 → 173 页（末页 64 根），两个标的合计 346 个采集单元，全部 `ok`。源 4 每个币种 64 页（45,480 槽位 → 63 个 721 小时整页 + 1 页），两个币种 128 个单元，与登记一致，全部 `ok`。
4. **源 3 的截断细节**：响应是单个 JSON 列表，采集器把整个 JSON 解码后只比较每行的日期字段，`snap_date > 2026-05-31` 的行在内存里丢弃、数值不进任何表；持久化的原始快照就是截断后的列表（3,106 行，2017-11-29 ~ 2026-05-31，开发窗之前的历史一并保留）。第 3.5 节「这些行的数值不读、不解析」应读作「不解析进任何表」——JSON 文本必然整体解码，工程上无法只解码一半（口径说明，请研发团队确认）。
5. **DefiLlama `available_time` 的 Int32 溢出与重建**：三个 REST 源首次落盘后，单测抓到一处缺陷——`available_time = snap_date × 86,400,000 + 86,400,000` 在 Int32 上溢出（落盘值落在 1969 ~ 1970 年），已改为 Int64 计算；三个 REST 源在修正后的代码上重跑（状态表里全部单元已了结，零网络请求，只从原始快照重建 Parquet）。
6. **`ResourceWarning: unclosed <ssl.SSLSocket>`**：每个 REST 源结束时，`HttpClient` 的 keep-alive 连接在解释器回收时报告未关闭套接字（"Exception ignored in"，不影响退出码与落盘），与 Batch 1 的 `ingest.py` 相同，来自既有 `src/data_ext/http.py`；本轮不改既有模块，如实记录。
7. **失败单元不阻塞构建**：某个单元重试耗尽记 `failed` 时，其余单元照常落盘、该源记「已部分下载」，失败示例（前 5 条）进汇总的 `errors`；冒烟里用坏 `.CHECKSUM` 与 404 各验证了一条。
8. **采集耗时（2026-12-21）**：三个 REST 源（经 `--proxy http://127.0.0.1:7897`，4 并发，REST 每请求间隔 0.25 秒）合计 205 秒——Coinbase 346 页 142 秒、DefiLlama 1 次 2 秒、Deribit 128 页 61 秒；源 1 直连，17,502 个归档 × 2 次请求（归档 + `.CHECKSUM`）约 3.07 个归档 / 秒，约 95 分钟（后台）。离线冒烟只写当前目录的 `outputs/_p22a_smoke/`。
9. **市场级特征的个数**：第 5.8 节写「8 个市场级特征」，按 `batch2_sources.yaml` 的 scope（`market_btc_eth` 4 + `market_onchain` 3 + `market_options` 4）应是 11 个；逐币种 5 个（`scope: per_symbol_dev_universe`），合计 16 个与第 4 节一致。审计按 5 + 11 做。
10. **源 1 的「取值非正」口径（口径说明，请研发团队确认）**：第 5.3 节把「收盘价非有限或非正」计为坏值；溢价指数可以为负或为零，源 1 只计缺失 / 非有限，其余三个源照登记计非正。
11. **逐单元清单**：第 3.4 节的 `_manifest/<source>.parquet` 在每次采集结束时从状态表导出（key / status / size / n_rows / sha256 / checksum_verified / error），随 `_manifest/batch2_ingest_summary.json` 一起累积。
12. **条件三分位的常数特征**：市场级特征在某个集成组上恒定（分位边界切不开）或有效天数不足 90 时不切，该组的三分位记空、渲染为「—」（合成世界里 Coinbase 成交额占比与 ETH−BTC DVOL 差就是常数）。

### 2026-12-21 · 追加 2：正式采集结果与只读审计摘要（`reports/data_ext/batch2_audit.{md,json}`；只描述、不筛选、不提名）

1. **采集结果**：源 1 的 17,502 个归档里 17,500 个 `ok`、2 个 `missing`（桶里没有 `AIGENSYNUSDT-1h-2026-04.zip` 与 `JUPUSDT-1h-2024-01.zip`，GET 404；开发面板对应 34 + 6 = 40 行）、0 个 `failed`，12,488,770 行，直连 5,847 秒（约 97 分钟）；源 2 346 / 0 / 0，103,728 行；源 3 1 / 0 / 0，3,106 行；源 4 128 / 0 / 0，90,960 行。四类源的状态都是「已完整下载并验证」。
2. **`.CHECKSUM` 核对结果的补记**：首轮正式采集在每个归档下载时都执行了核对（核对不过的归档不可能记 `ok`），但状态记录没有把核对结果写进 `checksum_verified` 列（清单里恒为 false）。已修正（核对结果随状态记录写入），并新增只核对的 `--verify-checksums`（重新取桶里的 `.CHECKSUM` 与状态表里的 sha256 比对，一致才补记；不下载、不重建、不改任何落盘数据；不一致的只报告——Binance 会事后重写归档，换版本须研发团队确认）；复核结果见追加 3。
3. **审计口径下的样本**：1,918 个决策日（每天 00:00 UTC）、币池样本 38,360 行（每天恰好 20 个成员）、入窗资格成立 38,289 行、带残差标签 38,264 行；最后一个决策日没有前向 24H 标签。
4. **(a) 覆盖率与质量**：源 1 配上开发面板 12,468,006 行里的 12,439,449 行（99.8%）。没配上的 28,557 行 = 40 行（桶里没有归档的两个月）+ 28,517 行（归档里没有该小时的 K 线）；后一部分里 27,696 行 `aux_panel` 的溢价列却有值，逐行对回 Batch 1 的 `um_premium_index_1h`：**全部是 `rest_backfill`**（归档空洞的 REST 定点回补），没有一行是 `monthly`——没有发现桶里的月度归档在 Batch 1 下载之后被重写。两边都有值的 12,439,449 行 close / high / low 最大绝对差 0、Spearman 1；Batch 2 有而 `aux_panel` 没有的行为 0。另有两点如实记录：Batch 2 只重落月度归档，所以比已入库实验实际用的溢价（归档 + REST 回补）少这 27,696 行，缺口集中在 2026-05（`CFG` / `EDGE` 各 672 行等）；Batch 2 落盘里有 49,321 行在面板里没有同一 (标的, 小时) 的 K 线（面板按因果 `volume > 0` 过滤过）。源 1 最大连续缺口 21,537 小时（`CVC/USDT:USDT`；在 [标的, 小时] 稠密网格上计，含标的不在面板里的月份）。其余三源在各自预期窗口内都是 100% 覆盖、无缺口。四个源都没有重复行、乱序行或非有限值；稳健 z > 10 的跳变占比：源 1 0.660%（最大的是 `CHESS/USDT:USDT` 2026-02-06 08:00，z = 2,068）、源 2 0.517% / 0.469%、源 3 1.452%（2020-04-03，z = 154）、源 4 0.858% / 1.064%（BTC 2021-05-17 06:00，z = 117）。
5. **(b) 因果对齐证明**：边界时点抽样（6 个时点 × 4 个源，BTC 一侧）与全局核对（7 条序列、全部决策时点 / 样本行）的 `max(available_time − t)` 都是 0；小时频源在整点决策上的滞后都是 0 小时（源 1 因缺线最多滞后 205 小时），DefiLlama 在 00:00 决策上滞后 24 小时、在 07:00 / 23:00 上滞后 7 / 23 小时；Deribit 的第一根可用记录是 2021-03-24 01:00，有 DVOL 的决策日占 98.7%。
6. **(c) 正交性**（候选对 28 维同源特征的最大 |Spearman|，括号里是最相关的旧特征）：`prem_mean_24h` 0.878（`fund_sum_24h`）、`prem_range_24h` 0.78（`hl_mean_24h`）、`prem_close_1h` 0.61（`fund_sum_24h`）、`btc_dvol_level` 0.41（`hl_mean_168h`）、`stable_mcap_chg_30d` 0.37 / `stable_mcap_chg_7d` 0.35（`fund_sum_168h`）、`cb_btc_prem_1h` 0.26、`cb_eth_prem_z_168h` 0.26、`cb_btc_prem_z_168h` 0.24、`eth_btc_dvol_spread` 0.22、`btc_iv_rv_spread` 0.21、`prem_z_168h` 0.20、`btc_dvol_chg_24h` 0.17、`prem_chg_24h` 0.16、`stable_mcap_accel` 0.15、`cb_btc_vol_share_24h` 0.14。报告另列出每个候选最像的旧特征自身的全期截面 Rank IC（与 (c′) 同一口径）：`hl_mean_24h` -0.104、`vol_168h` -0.101、`hl_mean_168h` -0.100、`fund_sum_24h` -0.028、`ret_72h` -0.028、`taker_imb_168h` +0.026、`fund_sum_72h` / `fund_sum_168h` -0.026 / -0.022、`mom_vol_72h` / `mom_vol_168h` -0.021 / -0.010、`ret_24h` -0.021、`pos_in_168h` -0.001。
7. **(c′) 逐币种 21 折截面 Rank IC**（对 `ret_24h_res`；全期 / 2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05，括号里是全期 Newey-West t）：`prem_range_24h` -0.093 / -0.095 / -0.090 / -0.092（-13.7；IC > 0 占 39.5%；21 折全部为负）；`prem_close_1h` -0.026 / -0.056 / -0.023 / -0.006（-4.6）；`prem_mean_24h` -0.024 / -0.052 / -0.014 / -0.008（-3.9）；`prem_z_168h` -0.019 / -0.035 / -0.032 / -0.003（-3.2）；`prem_chg_24h` -0.011 / -0.024 / -0.030 / +0.007（-1.9）。
8. **(d) 市场级 Regime**（11 个特征；只描述）：对未来 24H BTC 波动率 / 截面离散度的 Spearman 最大的是 `btc_dvol_level` 0.553 / 0.203、`stable_mcap_chg_30d` 0.251 / 0.171、`stable_mcap_chg_7d` 0.205 / 0.190、`btc_dvol_chg_24h` 0.147 / 0.083；对四条策略基准档日收益的 Spearman 都在 ±0.052 以内（绝对值最大的是 `btc_dvol_chg_24h` 对 `T2` 0.052）。全窗三分位的日均值（bps，高档对低档）：`G3F3-db06` 上 `btc_iv_rv_spread` 7.5 对 1.9、`stable_mcap_chg_30d` 6.9 对 2.7、`btc_dvol_chg_24h` 7.0 对 4.1、`cb_eth_prem_z_168h` 0.9 对 4.4；`T2` 上 `btc_dvol_chg_24h` 10.3 对 2.3、`stable_mcap_chg_30d` 8.8 对 3.5、`cb_btc_vol_share_24h` 1.7 对 7.1；`T2-db06` 上 `btc_iv_rv_spread` 7.4 对 1.1、`stable_mcap_chg_30d` 7.4 对 1.5、`cb_btc_vol_share_24h` 1.0 对 5.6；`C0-seq` 上 `btc_iv_rv_spread` 6.5 对 2.6、`btc_dvol_chg_24h` 7.5 对 4.6。三分位边界用全窗样本，不是可交易的切分；策略日收益与特征的同期 Spearman 很低，档间均值差来自 1,900 天上的小偏移。
9. **留给研发团队裁定**（审计只描述）：哪些特征进入 Phase 22-B 的主面板；DefiLlama 是否再追加发布缓冲（响应里核对不了聚合延迟）；源 1 并入主面板时用「月度归档」还是「归档 + Batch 1 的 REST 回补」（后者才是已入库实验实际用的那份溢价）；追加 1 里与登记口径的几处出入。

### 2026-12-21 · 追加 3：`.CHECKSUM` 复核、顺手修正与 Gate 1

1. **`.CHECKSUM` 复核**（`scripts/data_ext/ingest_batch2.py --sources premium --verify-checksums`，直连、4 并发，2,705 秒）：17,500 个已 `ok` 的归档逐个重新取桶里的 `.CHECKSUM` 与状态表里的 sha256 比对——17,500 一致、0 不一致、0 取不到；状态表与 `_manifest/premium.parquet` 的 `checksum_verified` 全部补记为 true，`batch2_ingest_summary.json` 的源 1 摘要带 `n_checksum_verified = 17,500` 与 `checksum_reverify`。这也顺带确认了：从正式采集（13:12 ~ 14:50 UTC）到复核结束，桶里的这批归档没有被重写。
2. **审计报告里的补充列**（首次通读真实数据后加的，都是只读描述，不改任何口径）：各源稳健 z 最大的跳变明细；面板里没配上溢价 K 线的行按 (标的, 月) 归因，并把 `aux_panel` 独有的行对回 Batch 1 的行来源（全部是 `rest_backfill`）；正交性表里最像的旧特征自身的全期截面 Rank IC（与 (c′) 同一口径）；边界时点抽样里「此前无记录」时也报出第一根可用记录。
3. **顺手修正**：`reports/indep_ai/dsr_audit/summary.{md,json}` 重生成——Phase 21 的对比目录 `reports/indep_ai/phase21_grad_balance/` 在上一轮 DSR 体检之后才出现，落盘复现用例 `tests/test_dsr.py::test_landed_dsr_report_is_reproduced_from_the_landed_runs` 在 `main`（`d76907d`）上本来就对不上（本分支第一遍全量测试里唯一的失败项，与本分支改动无关）；重生成后只多了这一条「未纳入」记录，10 条策略的数字不变。
4. **Gate 1**：`uv run pytest -q` 第一遍 → 1,871 passed、1 failed（2,226.55 秒）——唯一失败是 `tests/test_dsr.py::test_landed_dsr_report_is_reproduced_from_the_landed_runs`，原因是 `main` 上入库的 DSR 体检报告落后一个目录（见「顺手修正」），与本分支改动无关，重生成后修正；修正后 `uv run pytest -q` → **1872 passed**（2,148.79 秒，0 failed）；快速回归 `uv run pytest -m "not slow" -q` → **1,319 passed, 553 deselected**（87.15 秒 ≤ 90 秒）；`uvx ruff check` → 只剩锁定区 `src/judge/` 既有 6 条 B905。新增 `tests/test_data_ext_batch2.py`（21 个用例：常数与登记 yaml 逐项一致、封存断言只收封存线之前的记录（4 例）、分页闭区间首尾相接、溢价 / Coinbase / Deribit 解析器、DefiLlama 落盘前按日期截断、as-of 下标指向最后一根已闭合 K 线、溢价特征只用已闭合 K 线、DefiLlama 特征滞后一个完整自然日、参照复刻对 `src.indep_ai` 原实现逐位一致（最大绝对差 0）、新模块的 AST 隔离、离线 `--smoke-test` 走完整条链路、状态词汇与断点续跑（含 `.CHECKSUM` 复核补记）、封存行拒绝落盘、失败单元不阻塞其余单元、策略汇总先过配置快照闸门、统计助手、以及一个 `slow` 端到端用例——合成世界里埋两个已知方向的信号（d − 1 日 23:00 的溢价 → d 日的截面残差收益、d 日 as-of 的 DVOL → d 日的策略收益），走完「落盘 → 审计 → 报告 → 入口脚本」后 IC > 0.3、Spearman > 0.4，落盘数据里混进一行封存线之后的记录即退出码 2、不写报告）。审计报告以 `--gate-1 passed` 生成（`reports/data_ext/batch2_audit.md` 25 KB、`.json` 209 KB）。

<!-- APPEND-MARKER -->
