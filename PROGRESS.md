# PROGRESS.md — 研发进度日志

> 每次完成子任务 / 里程碑 / 收工前追加记录。记录内容：完成模块、测试结果、关键样本外指标、下一步待办。
> 裁判层（`src/judge/`、`tests/test_anti_leakage.py`）在一期验收后锁定，后续因子/模型迭代不得修改。

## 0. 环境与运行命令

- 运行环境：Windows 原生，Python 3.12（由 `uv` 管理，见 `.python-version`），包与虚拟环境由 `uv` 管理（`.venv/`，不入库）。
- 外部数据依赖：已打补丁的 [`kline_data`](https://github.com/blueforst/kline_data)（`BinanceVisionDownloader`），作为可选依赖 `ingest` 安装，仅在 `src/data/ingest.py` 中惰性导入。

```bash
uv sync --extra ingest                                                   # 安装依赖
uv run pytest -q                                                         # 全量测试
uv run --extra ingest python scripts/build_panel.py --ingest             # 拉取 UM 1H 数据并构建按月分区面板
uv run python scripts/run_phase1.py --config configs/phase1_baseline.yaml --offset-hours 0 4   # 滚动基线
```

## 1. 里程碑状态

| 里程碑 | 内容 | 状态 |
| :--- | :--- | :--- |
| M0 | 仓库骨架初始化（文档归位、.gitignore、pyproject、uv 环境） | 已完成 |
| M1 | 数据接入与全市场面板构建（`src/data/`） | 已完成 |
| M2 | 锁定裁判层与防泄露测试套件（`src/judge/`） | 已完成 |
| M3 | 18 个一期种子因子与防泄露闸门（`src/factors/`） | 已完成 |
| M4 | LightGBM 滚动基线与端到端脚本（`src/models/`、`src/pipeline.py`、`scripts/run_phase1.py`） | 已完成（代码与冒烟测试）；真实基线结果见 2026-12-10 的“真实数据滚动基线”记录 |

## 2. 收工记录

（按时间倒序追加）

### 2026-12-10 — M4 LightGBM 滚动基线与端到端脚本

- 完成模块（实验层）：
  - `src/models/base.py`：统一接口 `fit(X, y, group=, timestamps=)` / `predict(X)` / `feature_importance()`。
  - `src/models/lgbm_ranker.py`：LightGBM 包装，`huber`（默认，规格书 5.1 的保守正则化）/ `regression` / `lambdarank` 三种目标。固定 300 轮；或按**训练窗尾部 10% 的截面**早停（`early_stopping_rounds > 0`，必须传 `timestamps`），接口上没有任何测试窗入口。LightGBM 的行采样需要 `subsample_freq > 0` 才生效，固定为 1；LambdaRank 的相关度由标签按组内平均秩映射到 0..30 级。
  - `src/pipeline.py`：端到端编排——面板 → 逐合约历史 + 18 因子 → 每个调仓相位的样本（币池 ∩ 调仓截面，`U_t` 内截面标准化）→ Purged Walk-Forward → 样本外预测 → Top-K 多空组合 → 裁判层账本 → 指标、验收判定与报告。
  - `scripts/run_phase1.py`：`--config`、`--offset-hours 0 4`、`--smoke-test`（合成面板，不需要本地数据）、`--run-id`、`--no-save`。终端输出“样本外表现 / 收益拆解 / 五组分层 / 成本压力测试 / 验收门槛”五张表；输出重定向时按 220 列排版，终端编码不了的字符用 `?` 代替而不是崩溃。
  - `configs/phase1_baseline.yaml`：新增 `data.eval_start: "2022-12-01"`（评估起点；`data.start: "2022-11-01"` 是含 30 天预热的数据起点），缺省等于 `start`。
- 每次运行的产物（`outputs/<run_id>/`，不入库）：`config_snapshot.yaml`（原始配置 + 解析后的全部参数 + 验收判定）、`summary.json` / `summary.md`，以及每个相位目录 `offset_<h>/` 下的 `oos_predictions.parquet`、`ledger.csv`、`nav.csv`（四档成本净值）、`portfolio_weights.csv`、`portfolio_log.csv`、`folds.csv`、`feature_importance.csv`、`quantile_returns.csv`、`quantile_summary.csv`、`stress_test.csv`。
- 收益拆解（AGENTS.md 铁律 5）：报告把“标的收益（不含费）→ 扣资金费率后 → 再扣摩擦成本后”三项分别列出年化收益与夏普，并给出逐期简单加总的资金费率净收支与摩擦成本。
- **裁判层在验收前的增量**（均为新增的可选参数 / 函数，不改变既有口径与既有测试的期望值）：
  - `labels.rebalance_timeline(start, end, freq_hours, offset_hours)`、`labels.exec_price_expr(mode)`；
  - `backtester.run_backtest(..., timeline=None)`：显式给出调仓时间轴时，时间轴上没有任何样本的截面（如 2024-10-28 20:00 UTC 的停摆小时）按“不调仓、延续持仓、换手 0、该期持仓损益按 0 计”处理；缺省行为与此前完全一致。
- 测试（`uv run pytest -q` → 172 passed，18s；`ruff check --select F,E9,B` 无告警）：
  - `tests/test_models.py`（29 项）：三种目标学到植入信号；同种子确定性；行采样确实生效；非有限标签被丢弃；早停只切训练窗尾部、按“截面”而非行数切分、缺 `timestamps` 报错；相关度标签的单调性、并列取平均秩、乱序报错；错误路径与非法参数。
  - `tests/test_phase1_smoke.py`（32 项，合成面板 40 合约 × 200 天，不联网、不读本地面板）：样本只落在调仓截面的可交易币池上；因子在每个截面内均值为 0；折的隔离期与相邻性；样本外预测恰好覆盖每个测试截面一次；账本逐期严格等于“标的收益 − 资金费率 − 成本 × 换手”；组合美元中性、只持有可执行合约、首期持有分数最高 / 最低的各 10 个；成本越高夏普越低；落盘文件齐全且 `summary.json` 的 RankIC / 夏普 / 回撤能从落盘的预测与账本独立复算；**整条链路的防泄露扰动**（随机篡改 6 月 1 日之后的全部价格、成交量、成交笔数与资金费率：此前的样本逐列、此前测试月的样本外预测与训练轮数逐元素不变，之后的确实改变）；非法配置逐项报错；真实命令行入口 `--smoke-test`。
  - `tests/test_judge_accounting.py` 新增显式时间轴的账本算例；`tests/test_factors.py` 新增配置里 `names: all` / 单个因子名为字符串的回归（此前被当作字符序列拆成 `['a','l','l']`，端到端首跑时暴露）。
- **口径确认点（规格书未写明、由工程侧实现，请研发团队确认）**：
  1. **评估区间**：样本只取 `data.eval_start`（2022-12-01）之后的调仓截面，之前的数据只作币池 / 波动率指标的预热；首个样本外测试月 = 2023-12。评估终点为上一个完整自然月（2026-11-30 23:00 UTC），再往前让出一个标签区间（`t+1+H`），保证末尾截面有完整的平仓价与持仓期资金费率。
  2. **“趋势一致”的操作化定义**：`offset=0` 与 `offset=4` 的样本外日收益（按 UTC 自然日、各取基准成本档净值）相关系数 > 0。规格书只说“趋势一致”，这个阈值是工程侧的暂定口径，请研发团队确认或替换。
  3. **空截面的持仓损益**：可交易池为空的截面上，延续的持仓在那一期按 0 收益计（缺少行情），下一截面按漂移权重计算换手。真实数据里只出现一次（2024-10-28 20:00 UTC，offset=4）。
  4. **早停的验证切片**（默认未启用，`early_stopping_rounds: 0`）：取训练窗时间上最后 10% 的截面，这部分样本不参与训练。
  5. **Huber 的 `alpha`**：规格书未给，默认 1.0（标签已 RankNorm 到 `(-1, 1)`，残差超过 1 才转线性段），配置键 `model.params.huber_delta`。这是按规格书字面取的缺省值，未在任何数据上调整。

### 2026-12-10 — M3 18 个一期种子因子与防泄露闸门

- 完成模块（实验层 `src/factors/`）：
  - `phase1_seed.py`：规格书第 4 节的 18 个因子，全部为纯 Polars 表达式、按合约向后滚动（A 动量 6 个、B 波动率与形态 4 个、C 主动买卖 4 个、D 资金费率 4 个）。残差动量把 BTC 的 1H / 24H 收益按时间戳左连接后再排序，保证逐合约窗口的时间顺序。
  - `registry.py`：因子注册表（名称 / 分组 / 说明，`compute_factors(panel, names=...)`）与截面预处理 `cross_sectional_transform`（单个时间戳内部：MAD 去极值 → Rank-ZScore → 缺失填 0）。
- 测试：
  - `tests/test_anti_leakage.py`（强制闸门）：40 合约 × 100 天合成面板，随机篡改截断时刻及之后的全部 OHLCV / 成交笔数 / 资金费率，断言之前所有行的 18 个因子（3 个随机种子 × 4 个截断点）以及调仓截面上的截面预处理结果（offset 0 与 4）**逐元素完全一致、误差为 0**；另含“前缀不变性”检查（只给 t 及之前的数据结果相同）和正向对照（之后的值确实被改动）。
  - `tests/test_factors.py`：18 个因子逐个与独立的 numpy 参考实现对照；预热期 null 位置；无穷值置 null；截面预处理的手工算例。
  - `uv run pytest -q` → 109 passed。
- **口径确认点（请研发团队确认）**：
  1. **窗口按“最近 N 根 K 线”**：面板不补缺线行，`shift(k)` / `rolling(w)` 作用在该合约最近 N 根实际 K 线上；实测缺线率 0.01%，与“最近 N 小时”只在个别合约的个别小时有差别。裁判层的缺线统计与成交价对齐则是时间精确的。
  2. **MAD = 0 时不截断**：超过半数样本取值相同时（如资金费率按 0.01% 取整后大量并列），“中位数 ± 3 倍 MAD”会把整列压成同一个值，故此时跳过截断；`mad_scale` 默认 1.0（字面的 3 倍 MAD）。
  3. **Rank-ZScore 用总体标准差**（ddof=0），全部并列时取 0。
  4. **无穷值按缺失处理**（如零成交合约的 `log(0/0)`），标准化后填 0。

### 2026-12-10 — 预热月回补

- 面板起点提前到 2022-11-01（上市时长与 30 日成交额窗口各需 30 天历史）。用新的“回补历史”逻辑增量补拉：669 个合约、243,800 行、351 秒、0 失败；面板重建为 14,042,693 行。
- 复核：2022-12 起每月可交易合约中位数 56–60 个；仅预热月（2022-11）与 2024-10-28 20:00 UTC 的停摆小时为 0。

### 2026-12-10 — M2 锁定裁判层

- 完成模块（`src/judge/`，口径见 `docs/PHASE1_SPEC.md` 第 3 节）：
  - `universe.py`：动态可交易币池。逐合约后视的累计 K 线数、30 日滚动日均成交额；缺线数按时间精确统计（`(t-168h, t]` 内实际 K 线数，面板不补行）；稳定币剔除；价格与成交额有效性；截面内按 `adv` 排名前 60。
  - `labels.py`：`t+1` 开盘建仓、`t+1+H` 开盘平仓的执行收益率 `r`（按时间戳精确对齐，建仓/平仓 K 线缺失则为 null）；持仓期 `(t+1, t+1+H]` 内的累计资金费率 `F`；波动率缩放量 `sigma_vol`；训练目标 `y = RankNorm_{[-1,1]}((r - median) / max(sigma, eps))`。
  - `splitter.py`：按自然月滚动的 Purged Walk-Forward（12 月训练 / 24h 隔离 / 1 月测试 / 步进 1 月），并显式剔除标签区间右端不早于测试窗起点的训练样本。
  - `portfolio.py`：Top-10 / Bottom-10 Dollar-Neutral（±0.5），`enter_k=10 / exit_k=15` 换手抑制缓冲，`equal` 与 `inv_vol`（单币上限 10%）两种加权。
  - `backtester.py`：`PnL_t = Σ w_{t-1} r_{t-1} - Σ w_{t-1} F_{t-1} - c Σ|w_t - w_drift_{t-1}|` 的逐期账本与净值，自动给出 0.05% / 0.08% / 0.10% / 0.15% 四档压力测试。
  - `metrics.py`：RankIC、ICIR、5 组分层收益与多空价差、年化收益、夏普、索提诺、最大回撤、换手率。
- 测试：`tests/test_judge_accounting.py`（资金费率方向、持仓期资金费率窗口、漂移权重、换手与扣费、账本逐行与净值、压力测试线性性、缓冲与权重上限）、`tests/test_judge_rules.py`（币池四条规则与边界、时间精确缺线、标签手工核对、切分与 Purge、指标）。期望值均由独立的手工算术给出。`uv run pytest -q` → 89 passed。
- 真实数据验证（1393 万行面板）：读取 3.5s，逐合约历史 1.7s，波动率 1.0s，每个 offset 的币池 + 标签约 2s；可交易池中位数 55–59 个、上限 60；单因子 RankIC 量级正常（1H 反转 −0.026、7 日动量 +0.011），无异常偏大值。
- **口径确认点（规格书未写明、由工程侧按字面实现，请研发团队确认）**：
  1. **调仓相位**：信号 K 线 `t` 的开盘时刻满足 `hour % 8 == offset_hours`（offset=0 → 信号 K 线 00/08/16 UTC，成交在 01/09/17 UTC 的开盘）；持仓周期内恰含一次资金费率结算。
  2. **流动性排名**：`adv` 排名在该截面全部合约中进行（含随后被稳定币/缺线规则剔除者），再做交集，与规格书四条规则逐一 AND 的字面一致。
  3. **RankNorm**：`y = 2 (rank - 0.5) / n - 1`（平均秩，取值 `(-1, 1)`，截面均值恒为 0）。
  4. **不调仓规则**：可交易且可执行的合约不足 20 个时（如 2024-10-28 20:00 UTC 的全市场停摆小时，恰为 offset=4 的调仓时点），该截面不调仓、按漂移权重延续持仓、换手记 0。
  5. **账本细节**：建仓/平仓 K 线缺失的合约不建仓；延续持仓期间收益缺失按 0 计；最后一期损益在期末入账且不计清仓成本。
  6. **数据起点**：面板从 2022-11-01 起（比首个训练窗早一个月预热，否则首月币池为空）；资金费率只有月度归档，故数据终点取上一个完整自然月。

### 2026-12-10 — M1 全量数据与真实面板

- 全量下载：688 个 USDT 永续合约中发现 671 个在区间内有归档并全部下载成功（0 失败），13,932,569 行，用时 30 分钟，原始存储 1.2 GB。
- 面板：`data/panel`，49 个月度分区，617 MB，构建耗时 23 秒；体检报告见 `outputs/panel_health/`。
- 体检结论：整体缺线率 0.0095%，无合约缺线超过 5%（最高 TLM 2.0%）；无无效价格；零成交 K 线 153 万行，其中 130 万行是 148 个已下架合约的僵尸 K 线；非零资金费率 251 万条；当月（2026-12）资金费率恒为 0（月度归档未发布）。
- 修补：`ingest` 断点续传新增“回补历史”——配置起点提前时只补拉更早的区间（原有逻辑只补增量）。

### 2026-12-10 — M1 数据接入与全市场面板构建

- 完成模块：
  - `src/data/ingest.py`：对接 `kline_data.BinanceVisionDownloader`（惰性导入），拉取 UM `1h` K 线并带 `quote_volume / count / taker_buy_* / mark_close / funding_rate`。合约发现支持 `exchange`（`fapi/v1/exchangeInfo`，在架含结算中）、`vision`（`data.binance.vision` 归档桶目录列举，含已下架）、`union`（默认，并按交易所目录剔除 `TRADIFI_PERPETUAL` 等非目标合约类型）；也支持配置直接给出合约列表。先用归档桶列举裁剪每个合约的下载区间（`kline_data` 对无数据月份会逐日回退探测，不裁剪会产生数十万无效请求）；按合约多线程下载；`data/kline/ingest_status.json` 记录断点，重跑只增量补拉。
  - `src/data/panel_builder.py` + `scripts/build_panel.py`：DuckDB 读取单币按月 Parquet（从路径推导合约符号）→ Polars 规范化 Schema、去重、按 `(timestamp, symbol)` 排序 → 写 `data/panel/year=YYYY/month=M/data.parquet`；`read_panel()` 带时间过滤读取；体检报告（币种数、时间跨度、缺线率、非零资金费率条数、僵尸 K 线、按月覆盖）输出到 `outputs/panel_health/`。
  - `src/data/synthetic.py`：合成面板生成器（供单测与冒烟使用）；`src/config.py`：YAML 配置加载。
  - `configs/phase1_baseline.yaml`：阶段一全量参数配置。
- 测试：`tests/test_data_ingest.py`、`tests/test_data_panel.py`，`uv run pytest -q` → 37 passed（离线，不访问网络）。
- 真实验证：`BTC/ETH/AGIX/BLUR` 4 个合约 × 36 个月实下载成功；全量发现 688 个 USDT 永续合约（在架 653、仅存于归档的已下架 29、尚无月度归档的新合约 6）。
- 真实数据发现（影响后续裁判层设计）：
  1. 合约下架后 Binance 仍持续输出“价格冻结、成交额为 0”的小时线（如 AGIX 自 2024-06-25 起）→ 由币池的“价格与成交额有效”规则排除；因子计算需防 `log(0)` / 除零。
  2. 存在全市场零成交的停摆小时（如 2024-10-28 20:00 UTC，恰为 `offset=4` 的调仓时点）→ 组合层需要“可交易池不足时不调仓、延续持仓”的规则。
  3. 资金费率只有月度归档，当月资金费率恒为 0 → 训练/回测数据终点取“上一个完整自然月”（配置 `data.end: null`）。
  4. DuckDB 默认会话时区为本机时区，读取带 UTC 标记的时间列再做过滤会偏移 8 小时 → 连接统一 `SET TimeZone='UTC'`，并有回归测试。
- 下一步：等待全量下载完成后构建真实面板；M2 裁判层。

### 2026-12-10 — M0 仓库骨架初始化

- 完成：任务包文档归位（`AGENTS.md` 根目录，`PHASE1_SPEC.md` / `TASK_BRIEF.md` 入 `docs/`，与任务包逐字节一致）；`.gitignore`（`/data/`、`/outputs/`、`/logs/`、`*.parquet`、`*.csv`、`*.pkl`、`*.pt`、`*.h5`、`.env`、`.venv/`、`__pycache__/`、`*.egg-info/` 等，目录规则均锚定到仓库根以免误伤 `src/data/`）；`pyproject.toml`（uv 格式，`kline_data` 作为可选依赖 `ingest`，以 git 依赖锁定到 `blueforst/kline_data@main`）；`uv.lock`；`.python-version`（3.12）。
- 环境：本机无系统 Python，`uv 0.13.13` 经 winget 用户级安装；Python 3.12.16 由 `uv python install` 托管（`%APPDATA%\uv\python`），项目虚拟环境 `.venv/`（不入库）。`uv sync --extra ingest` 解析并安装 113 个包（Polars 2.2.0 / DuckDB 2.0.1 / LightGBM 4.7.0 / pandas 3.1.2 / numpy 2.5.5 / scikit-learn 1.10.0）。
- 验证：`import kline_data` 正常（首次导入约 39s，因该库顶层聚合导入 ccxt/fastapi/talib 等）；用 `BinanceVisionDownloader.download_klines` 实测下载 `BTC/USDT:USDT` UM 1H（2026-10-28 ~ 2026-11-03）145 行，含 `quote_volume / count / taker_buy_* / mark_close / funding_rate`，资金费率仅在 00/08/16 UTC 整点非零。
- 测试：本里程碑尚无测试文件（`pytest -q` 报 no tests ran），M1 起补齐。
- 网络备注：`data.binance.vision` 与 PyPI 直连可达；Binance 合约 REST（`fapi.binance.com`，用于自动发现合约列表）需经本机代理 `127.0.0.1:7897`。
- 下一步：M1 数据接入与面板构建。
