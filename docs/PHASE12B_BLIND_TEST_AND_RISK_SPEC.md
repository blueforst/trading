# PHASE12B_BLIND_TEST_AND_RISK_SPEC.md — Phase 12-B 终极历史盲测、实盘风控补丁与延迟压测规格书

- **阶段定位**：Phase 12-B（证伪过拟合 + 修补实盘级风控 + 首段前向观测）
- **主分支基准提交**：`10e047ae`（Phase 12-A，`1023 passed`）
- **数据底座来源**：`feat/data-ext` 分支（`src/data_ext/` + 本地 `data_ext/`，覆盖 `2020-01-01 ~ 2026-12-13 UTC`，Batch 1 全部 7 个数据集已验证）
- **核心原则**：**绝对零调参、零事后挑参、先立及格线再开箱**。所有旧窗（`2023-12 ~ 2026-11`）代码与金标准保持零回归；所有新开关默认关闭。

---

## 0. 前置条件与分支隔离约束

1. **分支合并 / 数据接入**：
   - 先将 `feat/data-ext` 合并到当前工作分支（或确保 `src/data_ext/`、本地 `data_ext/` 与 `main` 的 Phase 12-A 代码共存且 `uv run pytest -q` 全绿）。
   - **严格保持五分支 AST 隔离**：`src/cta/`、`src/carry/`、`src/meta_ai/`、`src/oi_rev/`、`src/indep_ai/` **严禁**导入 `src/data_ext/`；所有对接 `data_ext/` 的适配代码必须放在顶层编排层 `src/joint/` 或独立脚本 `scripts/` 中。
   - **严禁覆盖锁死底座**：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py` 以及本地已有 `data/` 目录一律只读、不得修改。

---

## 1. `data_ext` → 回测面板只读适配器（`src/joint/data_ext_adapter.py`）

为使现有回测引擎（CTA / Carry / OI_Rev / Indep_AI / QuadAccount）零修改地跑在 `2020-01 ~ 2026-12` 扩展数据上，新增只读导出脚本 `scripts/build_p12b_ext_panels.py`（调用 `src/joint/data_ext_adapter.py`），将 `data_ext/` 导出到 **`outputs/data_ext_panels_2020_2026/`**（不入库、不覆盖 `data/`），包含与 `data/panel`、`data/spot_panel`、`data/metrics_panel` 完全同构的三套 Parquet 面板。

### 1.1 必须强制执行的三项数据洁净防护

依据 `reports/data_ext/DATA_QUALITY_REPORT.md` 暴露的历史数据陷阱，适配器必须实现并记录逐项统计：

1. **已下架合约「僵尸冻结行」剔除**：
   - 永续成交 K 线 `um_klines_1h` 中，`open_time > last_traded_open_time`（来自 `data_ext/binance/_manifest/quality/symbol_lifecycle.parquet`）的尾部冻结占位行（`volume == 0`、OHLC 恒定，全库占 9.12%，如 `FTT/USDT:USDT`、`RAY/USDT:USDT`、`BTCST/USDT:USDT`）**全部剔除**，不写入导出面板。
   - 同理，对应 `mark_close` 仅按有效永续 K 线左连接，不引入已下架后的僵尸行。
2. **同名复用 / 面值跳变断层防护**：
   - 针对 `DATA_QUALITY_REPORT.md` 标出的 `suspect_unit_change_or_symbol_reuse` 标的（现货 `LUNA/USDT`、`COCOS/USDT` 等相邻两根收盘价变动超过 10 倍的断层）：
   - 适配器必须在导出日志中明示所有单小时跳变 `> 5×`（即 `close_t / close_{t-1} > 5` 或 `< 0.2`）的 `(symbol, open_time)` 记录；
   - 对已知的现货同名资产复用断层（`LUNA/USDT` 2022-05 重启、`COCOS/USDT` 换币），在断层发生时刻将复用前后的现货序列拆分为独立标的标识（例如 `LUNA_OLD/USDT` 与 `LUNA/USDT`），防止 Carry 腿或收益率计算跨断层产生虚假暴涨/暴跌；严禁静默前向/后向填充。
3. **资金费率对齐与重叠窗自检**：
   - `um_funding_rate` 按 `calc_time` 向下取整到所在 UTC 小时（与 `data/panel` 现有口径一致：结算时刻落在同一小时），合并到永续 1H 面板的 `funding_rate` 列（非结算小时填 `0.0`）。
   - `metrics` 1H 面板严格调用 `DataExtReader.metrics_hourly()`（锁定的严格因果 `[H:00, H:55]` 聚合，零未来泄露）。
   - **重叠窗强制核验**：导出完成后，脚本自动核对 `2022-11-01 ~ 2026-11-30` 重叠窗内导出面板与原 `data/panel` 的 OHLCV 与 `mark_close` 一致性（要求 0 偏差，资金费仅允许存在已证实的 REST 补齐项），并将核验报告落盘到 `reports/joint/phase12b_blind_and_risk/adapter_audit.json`。

---

## 2. 实验块 1：实盘风控补丁与执行延迟压测（历史研究对照窗 `2023-12-01 ~ 2026-11-30`）

本块全部在原 `data/` 面板（历史研究对照窗）上运行，用于**验证 Phase 12-A 审计发现的 3 个工程问题**，严禁借机调参。

### 2.1 `Q1` 参数同步修正（`Q1_VFIX`）
- 配置文件：`configs/joint/p12b_quad_q1_vfix.yaml`
- 相对 `p12a_quad_q1_ai06.yaml` 的唯一改动：将 `ai.trading.portfolio_vol_target_ann` 从 `0.15` 同步缩放为 **`0.09`**（与 `target_vol_ann`、`max_gross_leverage`、`max_single_weight`、`net_exposure_cap` 的 `0.60×` 保持一致）。
- 诊断指标：对比 `Q1_VFIX` 与 `Q1` 的 `s_vol_ai` 触发比例、最小/中位 `s_vol_ai`、净夏普、日线/小时 MDD。

### 2.2 盘后全永续腿保证金警戒升级（`Q1_GUARD` / `Q2_GUARD`）
- 在 `QuadAccount`（`src/joint/quad_pillar.py`）新增默认关闭开关：
  - `account.margin_guard_mode`: 默认 `"carry_only"`（保持与 Phase 12-A 逐位一致、零回归）；新增可选模式 **`"all_perp_deleverage"`**。
  - `account.deleverage_trigger_leverage`: 默认 `2.50`（当盘后 `margin_ratio < margin_ratio_floor (0.30)` **或** 盘后 `perp_gross_notional / futures_equity > 2.50` 时触发）。
  - `account.deleverage_target_leverage`: 默认 `2.00`（下一小时 `on_open_reduce` 时，将**全部四条永续腿——Carry 配对 + CTA + OI_Rev + AI**——按统一系数 `f = min(1.0, target_lev * futures_equity / perp_gross_notional)` 等比减仓至目标安全杠杆 `2.0×`，对应保证金率回到 `≥ 40%` 区间）。
  - 费用口径：触发主动降杠杆的减仓统一按**紧急 Taker 费率**（永续 `0.08%` / 现货 `0.10%`，压力档随成本档同步）计费，绝不按 Maker 计费。
- 配置文件：`configs/joint/p12b_quad_q1_guard.yaml`（基于 `Q1_VFIX` 开启 `all_perp_deleverage`）、`configs/joint/p12b_quad_q2_guard.yaml`（基于 `Q2` 开启 `all_perp_deleverage`）。
- 验收要求：
  - `margin_guard_mode: carry_only` 时与原 `Q1 / Q2` 逐位一致（`0.00e+00` 偏差）；
  - `all_perp_deleverage` 下资产负债表误差 `≤ 1e-12`，四腿归因误差 `≤ 1e-12`；
  - 报告盘后 `max_perp_gross_over_futures_equity`（原 `3.39× / 3.38×`）、`min_margin_ratio`、触发次数、额外手续费与夏普/MDD 变化。

### 2.3 AI 腿延迟 1 小时成交压测（`Q1_LAG1H` / `Q2_LAG1H`，只读诊断）
- 在 `AiLeg` 新增默认关闭参数 `execution_delay_hours: int = 0`（默认 `0` 即原 `00:00 open`；设为 `1` 时，决策仍在 `00:00 UTC` 用 `[t-168h, t-1h]` 做出，但排队指令最早在 `01:00 UTC` 的 `on_open_reduce / on_open_increase` 按 **`01:00 open`** 成交）。
- 对 `Q1` 与 `Q2` 各跑一次 `execution_delay_hours = 1` 的 0.08% 基准对照，核查收益是否依赖 `00:00 UTC` 整点微结构与资金费相位。

---

## 3. 实验块 2：2020–2022 早期历史「零调参终极盲测」（核心判决）

这是本阶段最高价值任务：在**从未看过、从未调过参的早期大周期数据**上，一次性检验策略是否过拟合。

### 3.1 事前锁定的时间窗口与滚动折切分
- **数据面板**：`outputs/data_ext_panels_2020_2026/`（严格只读）。
- **面板读取起点**：`2020-01-01 00:00 UTC`（给币池 180 天上市门槛、30 天 ADV 与指标预热留足空间；`metrics_5m` 自 `2020-09-01` 起可用，预热 4 个月至 `2020-12-31`）。
- **盲测主绩效窗（Blind OOS Window）**：**`2021-01-01 00:00 ~ 2023-11-30 23:00 UTC`**（共 35 个月 / 1,064 天，恰好无缝衔接原研究对照窗起点 `2023-12-01`）。
  - 同时必须在报告中拆出两个子窗单独汇报，避免混为一谈：
    1. **纯老周期子窗**：`2021-01-01 ~ 2022-11-30`（23 个月：2021 超级牛市 + 519 闪崩 + LUNA 归零 + FTX 暴雷）；
    2. **2023 深熊过渡子窗**：`2022-12-01 ~ 2023-11-30`（12 个月：低波动深熊市）。
- **AI 腿严格 Purged 滚动重训（零超参改动）**：
  - `fit_start: "2020-07-01"`（预留前 6 个月给币池 `min_list_bars=4320` 上市预热）；
  - `oos_start: "2021-01-01"`，`oos_end: "2023-11-30 23:00:00"`；
  - `test_months: 3`，共 12 折（最后一折 `2023-10-01 ~ 2023-11-30` 为 2 个月，与 `build_folds` 兼容或按 `n_folds=12` 截断至 `oos_end`）；
  - `val_days: 30`，`purge_hours: 24`；
  - 9 个原定种子分组不变（`g1: [42,1042,2042]`、`g2: [1024,2024,3024]`、`g3: [2026,3026,4026]`）；
  - 模型架构（LightGBM Huber `cs_residual`）、特征、交易映射（`cs_demean`、`mtm`、`8 bps` 资金费过滤等）**全部逐字冻结，禁止改动任何一个数字**。

### 3.2 参测候选名单（锁死 5 个，只跑一次）
1. `B_T3`：`T3_ASVOL`（纯规则三支柱，原锁定配置）
2. `B_A3`：`A3`（独立 AI 线，3 组集成 + `8 bps` 过滤，原锁定配置）
3. `B_Q1`：`Q1_VFIX`（四支柱 `0.60× AI`，`carry_only` 原保证金口径）
4. `B_Q1G`：`Q1_GUARD`（四支柱 `0.60× AI`，开启 `all_perp_deleverage`）
5. `B_Q2G`：`Q2_GUARD`（四支柱 `1.00× AI`，开启 `all_perp_deleverage`）
- 以上 5 个候选全部执行完整 5 档成本独立重放（`0.05% / 0.08% 基准 / 0.10% / 0.15% / Maker`）。

### 3.3 事前锁死的盲测判决标准（禁止事后修改）
以 **0.08% 基准成本**、`2021-01-01 ~ 2023-11-30` 全盲测窗为准：

| 级别 | 判定条件 | 含义与后续决策 |
| :--- | :--- | :--- |
| **一票否决（Survival Fail）** | 任一组合出现爆仓（`equity ≤ 0`）、日线 MDD `> 25%`、`GUARD` 模式最低保证金率 `< 25%`、或账务恒等式误差 `> 1e-10` | 风控或策略结构存在致命缺陷，严禁进入实盘 |
| **强通过（Strong Pass）** | 满足生存底线，且四支柱中位净夏普 **`≥ 1.00`**、高于单跑 `B_T3`、且 AI 与规则腿日收益相关性 `|ρ| < 0.30` | 证伪「纯过拟合」假设，四支柱底层逻辑跨周期成立，可进入前向模拟盘 + Batch 2 正交特征扩充 |
| **条件通过（Conditional Pass）** | 满足生存底线，四支柱中位净夏普在 **`0.60 ~ 1.00`** 之间 | 具备一定真实 Alpha 但在老周期有衰减，需分析亏损来源并下调杠杆后小规模模拟盘观察 |
| **证伪失败（Alpha Fail）** | 四支柱中位净夏普 **`< 0.60`** 或 `B_A3` 盲测净收益 `≤ 0` | `2023-12 ~ 2026-11` 存在显著研究者过拟合或体制依赖，必须停止堆叠当前特征，转向新信息源 |

### 3.4 三大历史极端崩盘切片体检（必须逐段列出）
对 5 个候选在以下 3 个真实历史崩盘窗口单独输出净值变动、窗口内最大回撤、最低期货保证金率、最高盘后杠杆与四腿 PnL：
1. **519 闪崩**：`2021-05-12 00:00 ~ 2021-05-25 23:00 UTC`
2. **LUNA / UST 归零**：`2022-05-07 00:00 ~ 2022-05-18 23:00 UTC`
3. **FTX 暴雷**：`2022-11-06 00:00 ~ 2022-11-16 23:00 UTC`

---

## 4. 实验块 3：`2026-12-01 ~ 2026-12-12` 首段真实前向观测（Forward Check）

- 严格遵守 `USAGE_FOR_RESEARCH_AGENT.md` 第 2.4 节样本外纪律：**只做只读观测与记录，绝不用于任何调参或选型**。
- 复用 Phase 11 / 12-A 最后一折（测试段 `2026-09 ~ 2026-11`）已冻结的 9 个模型权重（或直接在原 `2023-12 ~ 2026-11` 之后用相同规则延续推理至 `2026-12-12 23:00 UTC`，对齐 `metrics_5m` 最新完整日），在 `outputs/data_ext_panels_2020_2026/` 上跑出 `T3_ASVOL`、`Q1_GUARD`、`Q2_GUARD` 的首段 12 天前向净值与成交明细，作为后续前向模拟盘的第 0 期基线。

---

## 5. 质量门禁（Gate 1）与单测要求

新增 `tests/test_phase12b_blind_and_risk.py`，至少覆盖：
1. `data_ext_adapter` 僵尸冻结行剔除验证 + 同名复用断层拆分验证 + 严格因果验证（无未来泄露）；
2. `margin_guard_mode: carry_only` 与 Phase 12-A 原账本逐位一致（`0.00e+00` 偏差）；
3. `margin_guard_mode: all_perp_deleverage` 在合成暴跌行情下能将盘后杠杆拉回目标 `2.0×`、资产负债表与归因恒等式误差 `≤ 1e-12`、紧急降杠杆按 Taker 费率计费；
4. `execution_delay_hours: 1` 在合成行情下严格在 `01:00 open` 成交且不读 `00:00` 当根收盘价；
5. AST 隔离断言：`src/cta`、`src/carry`、`src/meta_ai`、`src/oi_rev`、`src/indep_ai` 依然零互相导入、零导入 `src/data_ext` 和 `src/joint`。
6. 全量 `uv run pytest -q` 零失败 + 活跃代码 `uvx ruff check --select F,E9,B` 零告警。
