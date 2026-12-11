# TASK_BRIEF_PHASE5.md — 阶段五（成熟主流币连续 CTA + 期现资金费率套利双支柱组合）工程任务书

- **适用基线提交**：`845a088`（Phase 4 Stage 2 完成，`383 passed`）
- **配套规格书**：同包 `PHASE5_DUAL_PILLAR_SPEC.md`（请与本任务书一并原样归位至 `docs/`）
- **核心工程红线**：
  1. **零改动锁定底座**：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py` 以及 `src/meta_ai/` 一律保持原样不动；原有 383 条测试必须 100% 继续通过。
  2. **分支隔离**：更新 `AGENTS.md` 第 2 节表格登记新增的 `src/carry/` 与 `src/portfolio/`；`src/cta/`、`src/carry/`、`src/meta_ai/` 彼此之间**严禁互相导入**，`src/portfolio/` 作为顶层组合账本层可调用 `src/cta/` 与 `src/carry/`（须加 AST 静态测试锁定）。
  3. **诚实资金与四腿扣费**：严禁将两条策略的日收益率做离线线性加权冒充组合；必须在同一份初始现金 `E0 = 1.0` 账本中扣减现货全额买币现金、四腿手续费、真实期现基差盈亏与期货保证金安全闸门。
  4. **零搜参、零事后调参**：5 场受控实验（`C1`、`C2`、`Y1`、`P1`、`P2`）全部常数事前锁定，跑完并生成对比报告即收工。

## 1. 开发清单

### 1.1 免费现货 1H 面板接入（`src/carry/spot_data.py` + `scripts/build_spot.py` + `configs/spot.yaml`）
- 从 `data/panel` 扫描历史任意时刻 30D ADV `>= 20,000,000` USDT 的永续合约集合，推导候选现货符号（含 `1000*` / `1000000*` 去前缀映射），列举 `data.binance.vision` 的 `spot` 月度归档并调用 `BinanceVisionDownloader(..., market="spot", include_mark_price=False, include_funding_rate=False)` 下载至 `data/kline_spot/`，构建按月分区 `data/spot_panel/`。
- 输出 `reports/health/spot_health/spot_health.md` 与 `spot_health.json`。
- 支持离线合成现货面板生成函数（供 `--smoke-test` 与单元测试无需网络秒级运行）。

### 1.2 支柱 A 扩展：连续预测 + 缓冲带 CTA（`src/cta/`）
- 在 `RuleParams`（或新增 `ContinuousParams`）中增加 `mode: str = "discrete"`（可选 `"discrete" | "continuous"`）、`coin_vol_target: float = 0.06`、`buffer_rel: float = 0.15`、`buffer_abs: float = 0.025`、`min_target_weight: float = 0.02`、`disaster_k_atr: float = 6.0`。
- 默认 `mode="discrete"` 时，Stage 1 与 Stage 2 行为逐字节不变。
- 新增配置：`configs/cta/p5_cta_c1_mature_r2.yaml`、`configs/cta/p5_cta_c2_continuous.yaml`。

### 1.3 支柱 B：Delta 中性期现套利引擎（`src/carry/`）
- `src/carry/universe.py`：每个自然月 1 日 00:00 UTC 因果筛选成熟配对池（永续上市满 4320 小时、永续 30D ADV `>= 50M`、现货 30D ADV `>= 20M`、双端 168h 缺线率 `<= 5%`、7 天价格比中位数 `∈ [0.85, 1.15]`），取 Top 15。
- `src/carry/signals.py`：逐小时计算 168h / 72h 累计实际资金费率折算年化收益 `ann_fund_7d` / `ann_fund_3d` 与期现基差 `basis_pct`，每 8H（`00/08/16 UTC`）产出开平仓决策。
- `src/carry/backtester.py` & `pipeline.py` & `scripts/run_phase5_carry.py`（支持 `--smoke-test`）：实现 1:1 底层币数对冲、现货全额现金扣减、四腿计费（`fee_spot = 1.25 * fee_perp`）、真实资金费结算、期货保证金警戒线自动减半补现，汇总写入 `reports/carry/<run_id>/`。
- 新增配置：`configs/carry/p5_carry_y1_baseline.yaml`。

### 1.4 统一账户双支柱组合与对比（`src/portfolio/`）
- `src/portfolio/dual_pillar.py` & `scripts/run_phase5_portfolio.py`（支持 `--smoke-test`）：在单一账户（`Total_Equity = USDT_Cash + Spot_MV + Perp_UPnL`）中逐小时联合运行 Carry 与 CTA，执行 `2.2×` 期货保证金上限与 `<30%` 保证金率自动减仓划转保护，以及四档压力测试 + 小资金 Maker 调仓专项档（常规调仓永续 `0.03%` / 现货 `0.075%`，止损/紧急平仓 `0.08%` / `0.10%`），汇总写入 `reports/portfolio/<run_id>/`。
- 新增配置：`configs/portfolio/p5_port_p1_carry_c1.yaml`、`configs/portfolio/p5_port_p2_carry_c2.yaml`。
- `src/portfolio/compare_p5.py` & `scripts/compare_phase5.py`：生成 `reports/portfolio/phase5_dual_pillar/comparison.md` 与 `comparison.json`（含两支柱相关性、归因、单币最大利润集中度审计、保证金安全边际与 Gate 3 判定）。

## 2. 单元测试要求（新增 `tests/test_phase5_carry.py`、`tests/test_phase5_cta_cont.py`、`tests/test_phase5_portfolio.py`）

1. **零前视扰动测试**：在 3 个截断点同时篡改未来的永续行情、现货行情与资金费率，断言此前 Carry 币池、信号、连续 CTA 调仓、双支柱组合现金/持仓/净值逐位不变。
2. **1:1 币数对冲与 `1000*` 乘数闭环手算测试**：构造 `1000PEPE` 暴涨 `+500%` 与暴跌 `-80%` 的合成用例，验证方向性价格损益严格抵消为 `0`，净损益精确等于 `基差变化 + 资金费净额 − 四腿手续费`（误差 `< 1e-12`）。
3. **统一账户现金与无免费杠杆恒等式**：逐小时断言 `Total_Equity == USDT_Cash + Spot_MV + Perp_UPnL`、`Spot_MV` 买币资金已从 `USDT_Cash` 实扣、以及暴涨行情下期货保证金警戒减仓逻辑正确触发且永不穿仓（`Futures_Equity > 0`）。
4. **连续 CTA 惰性缓冲带与 Stage 1/2 回归测试**：断言偏差在缓冲带内时零交易零扣费；断言 `mode="discrete"` 下 Stage 1/2 结果逐字节不变；AST 扫描确认 `cta` / `carry` / `meta_ai` 互无跨分支导入。

## 3. 执行顺序与收工清单

1. 先运行 `uv run --extra ingest python scripts/build_spot.py --ingest` 拉取候选主流现货 1H 数据并构建 `data/spot_panel/`（确认 `spot_health.md` 无异常）。
2. 完成代码与测试，确保 `uv run pytest -q` 全绿、活跃代码 `ruff` 零告警，跑通全部 `--smoke-test`。
3. 依次运行 `C1`、`C2`、`Y1`、`P1`、`P2` 共 5 场正式实验及 `scripts/compare_phase5.py`。
4. 在 `PROGRESS.md` 如实记录 5 场指标、单币集中度审计（核对 `C1/C2` 剔除次新币后最大单币占比是否回归健康）、两支柱日收益相关性、最低期货保证金率与 Maker 档表现；确认 `outputs/` 与 `data/` 未入库，提交单个清晰 commit 并推送后收工。
