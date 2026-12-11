# TASK_BRIEF_PHASE6.md — 阶段六工程实施与验收任务书（交接给 GLM）

> **基线提交**：`5dc2417`（`464 passed`）
> **核心铁律**：
> 1. 严禁修改锁定共享底座：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py`；
> 2. 严禁修改已有策略分支的默认行为：`src/cta/`、`src/meta_ai/` 保持零改动；`src/carry/` 若补充停牌腿保守定价开关（`suspended_perp_pricing`），必须默认保持阶段五原口径（确保 `Y1 / P1 / P2` 逐元素无回归）；
> 3. **严格分支隔离（AST 测试锁定）**：`src/cta/`、`src/carry/`、`src/meta_ai/`、`src/oi_rev/` 四个策略分支之间**严禁互相 import**，仅允许 `src/portfolio/` 调用 `cta`、`carry`、`oi_rev`；
> 4. **零事后调参**：所有常数严格按 `PHASE6_TRI_PILLAR_SPEC.md` 锁定值实现；跑完 4 场实验与横向对比后立刻收工，不得看到 OOS 结果后改参数重跑。

---

## 1. 需要新增与更新的文件清单

### A. 支柱 C 数据与策略模块（全新目录 `src/oi_rev/`）
- `configs/metrics.yaml`：Binance Vision 永续 `metrics` 下载与 1H 聚合配置（默认并发 8、日期 `2022-11-01 ~ 2026-11-30`、因果 Top-30 成熟币候选集）。
- `scripts/build_metrics.py`：CLI 入口，支持 `--ingest`、`--proxy`、`--smoke-test`，输出 `data/metrics_panel/year=YYYY/month=MM/part.parquet` 与体检报告 `reports/health/metrics_health/metrics_health.{md,json}`。
- `src/oi_rev/__init__.py`
- `src/oi_rev/metrics_data.py`：下载（带断点续传 `metrics_status.json`、自动按面板首末月裁剪）、去重、严格 `[H:00, H:55]` 防泄露 1H 聚合、体检汇总。
- `src/oi_rev/universe.py`：因果月度 Top-20 成熟币池（上市满 180 天 + ADV ≥ 5,000 万 + K 线缺线 ≤ 5% + metrics 缺线 ≤ 10%）。
- `src/oi_rev/signals.py`：4H 聚合与特征（`dist_ema20_atr`、`oi_chg_12h`、`oi_chg_24h`、`oi_chg_12h_z`、`funding_pct_rank_180`、`delta_ratio`、`stabilize_long`、`stabilize_short`）。
- `src/oi_rev/backtester.py`：支柱 C 独立引擎（支持独立运行与挂载到统一账户钩子；支持 TP 回归 EMA20、72h 时间止损、2.5×ATR 硬止损、冷静期、缺线强平、s_vol 缩放）。
- `src/oi_rev/pipeline.py` + `scripts/run_phase6_oirev.py`：单支柱编排（含 `--smoke-test`、`--run-id`、四档压力测试 + Maker 专项档、多空分腿诊断、利润集中度审计、报告落盘 `reports/oi_rev/<run_id>/`）。

### B. 统一账户三支柱组合层（扩展 `src/portfolio/`）
- `src/portfolio/tri_pillar.py`：共享现金与保证金池的三支柱逐小时联合回放引擎（资产负债表恒等式 + 三支柱归因恒等式误差 `< 1e-12` + 3×3 日收益相关系数矩阵）。
- `src/portfolio/pipeline.py`（或新增 `tri_pipeline.py`）+ `scripts/run_phase6_tri_pillar.py`：支持 `--smoke-test`、`--run-id`，输出 `reports/portfolio/<run_id>/`。
- `src/portfolio/compare_p6.py` + `scripts/compare_phase6.py`：只读入库 `reports/` 汇总，输出 `reports/portfolio/phase6_tri_pillar/comparison.{md,json}`，横向对比 `C1 / Y1 / P1 / O1 / O2 / T1 / T2 + BTC 买入持有`。

### C. 锁定配置文件（4 份）
- `configs/oi_rev/p6_oirev_o1_baseline.yaml`
- `configs/oi_rev/p6_oirev_o2_long_only.yaml`
- `configs/portfolio/p6_port_t1_tri_pillar_o1.yaml`
- `configs/portfolio/p6_port_t2_tri_pillar_o2.yaml`

### D. 单元测试（2 份新文件）
- `tests/test_phase6_oi.py`：
  1. `2026-06-25` 跨日重复 `00:00` 去重与 `[H:00, H:55]` 严格截断测试（注入 `H+1:00` 极端值，验证小时 `H` 聚合结果逐位不变）；
  2. 毫秒时间戳精度锁定（防 DuckDB 微秒回归）；
  3. 4H 特征与入场条件手算校验（机制 A 爆仓出清多 + 机制 B 拥挤过热空）；
  4. 三种出场（回归 EMA20 止盈、72h 时间止损、2.5×ATR 硬止损含跳空）与冷静期测试；
  5. 3 个截断点的未来扰动防泄露测试（误差为 0）；
  6. 命令行 `--smoke-test` 冒烟测试。
- `tests/test_phase6_tri_pillar.py`：
  1. 三支柱资产负债表恒等式与归因恒等式（误差 `< 1e-12`）；
  2. 禁用 `oi_rev` 时与阶段五 `P1` 逐位一致；
  3. 同币反向开仓时三本账本独立全额扣费验证；
  4. `2.2×` 账户级保证金上限与 `< 30%` 保证金警戒仅减半 Carry 验证；
  5. 3 个截断点的未来扰动防泄露测试；
  6. AST 分支隔离测试更新（强制 `cta / carry / meta_ai / oi_rev` 四者互不导入）。

---

## 2. 执行步骤与收工交付要求

1. **文档归位**：将 `PHASE6_TRI_PILLAR_SPEC.md` 与 `TASK_BRIEF_PHASE6.md` 原样复制到 `docs/` 目录入库。
2. **先写代码与测试，确保 `--smoke-test` 与 `uv run pytest -q` 全绿**，再运行 `scripts/build_metrics.py --ingest` 拉取真实 `metrics` 数据并生成 `reports/health/metrics_health/`。
3. **一次性跑完 4 场锁定实验**（`O1`、`O2`、`T1`、`T2`）与 `scripts/compare_phase6.py`。
4. **回归检查**：确认 `uv run pytest -q` 全部通过、`uvx ruff check --select F,E9,B` 活跃代码 0 告警。
5. **更新 `PROGRESS.md`、`AGENTS.md`、`README.md`**，在 `PROGRESS.md` 的阶段六收工记录里重点汇报以下三项：
   - **(a) `metrics` 面板体检摘要**：实际覆盖合约数、总行数、缺线率，以及 `2026-06-25` 前后跨日衔接是否零异常；
   - **(b) 支柱 C 独立质量（`O1` vs `O2`）**：总交易笔数、胜率、盈亏比、三种离场占比（EMA20 止盈 / 72h 时间止损 / 2.5×ATR 硬止损）、多空分腿净损益、单币集中度、以及 **2025 与 2026 分年度表现**；
   - **(c) 三支柱统一账户协同诊断（`T1 / T2` vs `P1`）**：完整 `3×3` 日收益相关系数矩阵（`CTA / Carry / OI_Rev`）、分年度三支柱贡献拆解、全程最低期货保证金率与警戒次数、四档成本 + Maker 档敏感性，以及正式 Gate 3 判定。
6. 提交 Git commit，将最新仓库打包交回研发团队验收。
