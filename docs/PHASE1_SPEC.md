# PHASE1_SPEC.md — 阶段一研发规格书（永续合约横截面多空基线）

本规格书定义 **阶段一（Phase 1）** 的全部数学口径、数据结构、模块接口与验收门槛。本阶段 100% 在本地 6800H + 64GB RAM 运行，目标是在不消耗 Colab 额度的前提下，建成可信的“不可篡改裁判层”并跑出第一条诚实的 18 因子 `LightGBM` 样本外基线。

---

## 1. 目标仓库目录结构

```text
crypto_xs_quant/
├── AGENTS.md                     # Coding Agent 开发铁律与 Git 收工规范
├── PROGRESS.md                   # 每次收工更新的研发进度日志
├── pyproject.toml                # uv / Python 3.10+ 依赖配置
├── .gitignore                    # 屏蔽 data/、outputs/、*.parquet、.env 等
├── configs/
│   └── phase1_baseline.yaml      # 阶段一全量参数配置
├── docs/
│   ├── PHASE1_SPEC.md            # 本规格书
│   └── TASK_BRIEF.md             # 阶段一启动任务书
├── src/
│   ├── data/
│   │   ├── ingest.py             # 调用 kline_data.BinanceVisionDownloader 批量拉取 UM 合约 1H 数据
│   │   └── panel_builder.py      # 用 Polars 将单币 Parquet 拼装为按月分区全市场宽表
│   ├── judge/                    # 【锁定裁判层】验收后禁止随意修改
│   │   ├── universe.py           # 动态可交易币池过滤器
│   │   ├── labels.py             # 执行延迟 + 截面相对化波动率缩放标签
│   │   ├── splitter.py           # Purged Walk-Forward 滚动切分器
│   │   ├── portfolio.py          # Top-K 多空权重、Buffer 换手抑制、单币上限与波动率加权
│   │   ├── backtester.py         # 含资金费率、漂移权重与滑点的精确账本
│   │   └── metrics.py            # RankIC、ICIR、分层单调性、夏普、最大回撤、换手率
│   ├── factors/                  # 【实验层】
│   │   ├── registry.py           # 因子注册表与截面预处理（MAD 去极值 + Rank-ZScore）
│   │   └── phase1_seed.py        # 18 个一期正交种子因子（纯 Polars 表达式）
│   └── models/                   # 【实验层】
│       ├── base.py               # 统一模型接口 (fit / predict)
│       └── lgbm_ranker.py        # LightGBM 回归 / Huber / LambdaRank 基线模型
├── scripts/
│   ├── build_panel.py            # 一键构建全市场面板 Parquet
│   └── run_phase1.py             # 一键跑通滚动训练、回测与三档成本压力测试
└── tests/
    ├── test_anti_leakage.py      # 【强制】未来数据扰动防泄露测试
    ├── test_judge_accounting.py  # 资金费率、漂移权重与扣费账本单元测试
    └── test_phase1_smoke.py      # 合成数据端到端冒烟测试
```

---

## 2. 底层数据与面板拼接规范

### 2.1 输入数据来源
- 复用本地已打补丁的 `kline_data` 库中的 `BinanceVisionDownloader`，拉取 **Binance U 本位永续合约（`market='um'`）** 过去 3–4 年的 **1H** 数据（含 `include_mark_price=True`、`include_funding_rate=True`）。
- 覆盖标的：应尽量纳入过去 3–4 年内所有在 Binance UM Futures 上线过的 USDT 永续合约（包括曾活跃后下架的合约），消除幸存者偏差。

### 2.2 统一全市场面板 Schema（Polars Parquet）
`panel_builder.py` 将各单币目录合并为按 `(year, month)` 分区、按 `(timestamp, symbol)` 排序的宽表，必须包含以下列：

| 列名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `timestamp` | `Datetime(ms, UTC)` | 1H K 线开盘时间（UTC 整点） |
| `symbol` | `Categorical` / `Utf8` | 统一合约符号（如 `BTC/USDT:USDT`） |
| `open`, `high`, `low`, `close` | `Float64` | 1H 合约 OHLC |
| `volume` | `Float64` | 基础资产成交量 |
| `quote_volume` | `Float64` | USDT 成交额（用于流动性过滤与 VWAP） |
| `count` | `Int64` | 成交笔数 |
| `taker_buy_volume` | `Float64` | 主动买入成交量 |
| `taker_buy_quote_volume` | `Float64` | 主动买入成交额 |
| `mark_close` | `Float64` | 标记价格收盘价 |
| `funding_rate` | `Float64` | 当期结算资金费率（非结算小时为 `0.0`） |

---

## 3. 裁判层核心数学规范（`src/judge/`）

### 3.1 调仓频率与时间偏移
- 主力调仓周期：**8H**，对齐 UTC `00:00 / 08:00 / 16:00`（与资金费率结算对齐）。
- 鲁棒性复测偏移：回测脚本必须支持一键切换偏移 `offset_hours = 4`（即 UTC `04:00 / 12:00 / 20:00`），用于检验策略是否过拟合单一整点。

### 3.2 动态可交易币池（`universe.py`）
在每个调仓截面 $t$，仅使用 $\le t$ 的历史数据独立生成布尔掩码 `tradable`：
1. **上市时长**：该合约截至 $t$ 已累计至少 `30 * 24 = 720` 小时历史记录；
2. **稳定币剔除**：剔除基础资产为稳定币的合约（如 `USDC`, `FDUSD`, `TUSD`, `USDP`, `DAI`, `BUSD`, `EUR` 等）；
3. **缺线过滤**：过去 7 天（168 小时）内缺失 K 线不超过 5%，且 $t$ 时刻价格与成交额有效（$>0$ 且非 NaN）；
4. **流动性排名**：计算过去 30 天（720 小时）滚动日均成交额 `adv_30d = sum(quote_volume over 720h) / 30`，保留 `adv_30d >= 20_000_000`（2,000 万 USDT）且在该截面按 `adv_30d` 排名前 **60** 的合约。

### 3.3 防泄露标签定义（`labels.py`）
- 信号生成时刻：$t$ 时刻 1H K 线收盘（即该 1H Bar 结束后）。
- 建仓成交价：$P^{\text{exec}}_{i, t+1}$，默认取 $t+1$ 时刻 1H K 线的 `open`（并支持配置项切换为更保守的 $t+1$ 时刻 `vwap = quote_volume / volume`）。
- 持有 $H = 8$ 小时后的平仓价：$P^{\text{exec}}_{i, t+1+H}$。
- 单期执行收益率：
  $$r_{i, t} = \frac{P^{\text{exec}}_{i, t+1+H}}{P^{\text{exec}}_{i, t+1}} - 1$$
- 训练目标（仅用于模型训练，回测核算永远使用真实 $r_{i, t}$）：
  $$y_{i, t} = \text{RankNorm}_{[-1, 1]}\left(\frac{r_{i, t} - \text{median}_{j \in U_t}(r_{j, t})}{\max(\sigma_{i, t}^{(168h)}, \epsilon)}\right)$$
  其中 $U_t$ 为 $t$ 时刻可交易币池，$\sigma_{i, t}^{(168h)}$ 为截至 $t$ 时刻的 7 天 1H 对数收益率标准差。

### 3.4 隔离期滚动切分（`splitter.py`）
- **Purged Walk-Forward**：
  - 训练窗口长度：`12 个月`（支持配置调整）
  - 隔离期（Embargo）：`24 小时`（严格 $\ge H$，剔除训练窗口尾部与测试窗口首部之间任何标签跨界样本）
  - 测试窗口长度：`1 个月`
  - 步进方式：每次向前滚动 `1 个月`，最终拼接所有测试窗口的样本外预测结果（OOS Predictions）。

### 3.5 组合构建与回测账本（`portfolio.py` & `backtester.py`）
- **多空选币**：在 $U_t$ 中按预测分数降序排名，做多前 $K = 10$，做空后 $K = 10$，保持 **Dollar-Neutral（多头总权重 $+0.5$，空头总权重 $-0.5$，总名义杠杆 $1.0\times$）**。
- **换手抑制缓冲（Buffer）**：默认开启 `enter_k = 10, exit_k = 15`（进入前 10 才开多，跌出前 15 才平多；空头对称）。
- **权重模式**：支持 `equal`（等权，一期验证首选）和 `inv_vol`（按 $1 / \sigma_{i,t}^{(168h)}$ 加权，并施加单币绝对权重上限 $|w_i| \le 0.10$）。
- **单期净收益公式**：
  $$\text{PnL}_t = \sum_{i} w_{i, t-1} \cdot r_{i, t} - \sum_{i} w_{i, t-1} \cdot F_{i, t} - c \cdot \sum_{i} \left|w_{i, t} - w^{\text{drift}}_{i, t-1}\right|$$
  - $F_{i, t}$ 为持仓周期 $(t+1, t+1+H]$ 内结算的累计资金费率（多头 $w > 0, F > 0$ 时付息，空头收息）；
  - $w^{\text{drift}}_{i, t-1} = \frac{w_{i, t-1}(1 + r_{i, t})}{1 + \sum_j w_{j, t-1} r_{j, t}}$ 为价格波动漂移后的实际权重；
  - 单边综合摩擦成本 $c$ 基准设为 **0.0008（0.08%）**，并在运行结束时自动输出 **0.05% / 0.08% / 0.10% / 0.15%** 四档成本压力测试表。

---

## 4. 一期 18 个正交种子因子规格（`src/factors/phase1_seed.py`）

所有因子均基于 1H 面板严格向后滚动计算（使用 Polars 窗口表达式），随后在每个调仓截面 $t$ 的 $U_t$ 内部执行 **MAD 去极值（3 倍 MAD） + Rank-ZScore 标准化**（缺失值在标准化后填 `0.0`）：

### A. 量价动量与相对强弱（6 个）
1. `ret_4h`：$\ln(C_t / C_{t-4})$
2. `ret_12h`：$\ln(C_t / C_{t-12})$
3. `ret_24h`：$\ln(C_t / C_{t-24})$
4. `ret_72h`：$\ln(C_t / C_{t-72})$
5. `ret_168h`：$\ln(C_t / C_{t-168})$
6. `res_mom_24h`：过去 24h 相对 BTC 永续合约的残差超额收益 $r_{i,24h} - \hat{\beta}_{i,168h} \cdot r_{\text{BTC},24h}$（$\hat{\beta}$ 基于过去 168h 1H 收益滚动估算）

### B. 波动率与形态结构（4 个）
7. `vol_24h`：过去 24h 1H 对数收益率标准差
8. `vol_168h`：过去 168h 1H 对数收益率标准差
9. `vol_ratio_24_168`：`vol_24h / (vol_168h + 1e-8)`
10. `wick_asym_8h`：过去 8h 滚动平均上下影线不对称度 $\frac{(H - \max(O, C)) - (\min(O, C) - L)}{H - L + 10^{-8}}$

### C. 主动买卖微观结构（4 个）
11. `taker_buy_ratio_8h`：`taker_buy_quote_volume / (quote_volume + 1e-8)` 的过去 8h 均值
12. `taker_buy_ratio_24h`：同上的过去 24h 均值
13. `net_taker_flow_24h`：过去 24h 累计主动净买入额占比 $\frac{\sum (2 \cdot \text{taker\_buy\_quote\_volume} - \text{quote\_volume})}{\sum \text{quote\_volume} + 10^{-8}}$
14. `avg_trade_size_chg_24h`：单笔平均成交额 `quote_volume / (count + 1)` 过去 8h 均值相对过去 72h 均值的对数变化率

### D. 资金费率衍生品特征（4 个）
15. `funding_last`：截至 $t$ 最近一次非零结算的资金费率（前向填充 `ffill`）
16. `funding_sum_72h`：过去 72h 累计资金费率之和
17. `funding_sum_168h`：过去 168h 累计资金费率之和
18. `funding_zscore_30d`：`funding_last` 相对过去 30 天（720h）滚动均值与标准差的 Z-Score

---

## 5. 一期基线模型与硬性验收门槛

### 5.1 LightGBM 基线配置（`src/models/lgbm_ranker.py`）
- 优先使用 `objective: huber`（抑制山寨币离群值）的保守正则化配置：`learning_rate=0.03`, `num_leaves=15`, `min_child_samples=100`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`, `n_estimators=300`（固定或按训练窗内尾部时间切分早停，绝不用测试窗早停）。

### 5.2 阶段一验收标准（全部满足才进入阶段二）
1. **防泄露单元测试 100% 通过**（`tests/test_anti_leakage.py` 与 `tests/test_judge_accounting.py` 全绿）。
2. **信号质量**：全历史滚动样本外平均 **RankIC $\ge 0.025$**，5 组分层多空收益单调递增。
3. **策略净值**：扣除 **0.08% 单边成本 + 真实资金费率** 后，样本外年化夏普 **$\ge 1.5$**、最大回撤 **$\le 20\%$**，且在 `offset=0` 与 `offset=4` 两个 8H 偏移上均保持正夏普且趋势一致。
