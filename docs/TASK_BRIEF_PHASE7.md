# TASK_BRIEF_PHASE7.md — 阶段七工程实施与验收任务书（交接给 GLM）

> **基线提交**：`f118351`（`551 passed`）
> **数据前提**：本阶段**不下载任何新数据**，直接复用本地已校验的 `data/panel/`、`data/spot_panel/`、`data/metrics_panel/`。
> **核心铁律**：
> 1. 严禁修改锁定共享底座：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py` 以及 `src/meta_ai/`；
> 2. 所有新增功能开关（`short_btc_regime_gate`、`suspended_perp_pricing`、`s_vol_source`）必须默认关闭/保持原值，确保阶段四/五/六已入库实验（`C1 / Y1 / P1 / O2 / T2`）逐元素零回归；
> 3. 严格保持 AST 四分支隔离（`cta / carry / meta_ai / oi_rev` 互不导入，仅 `portfolio` 编排三支柱）；
> 4. **零事后调参**：严格按 `PHASE7_RISK_PARITY_SPEC.md` 锁定常数一次性跑完 5 场实验与横向对比，跑完即收工并如实汇报。

---

## 1. 需要修改与新增的文件清单

### A. 三处精准增强（向后兼容，默认关闭）
1. **支柱 A（`src/cta/`）**：
   - `signals.py` / `backtester.py`：支持可选规则 `rules.short_btc_regime_gate: bool = False` 与 `rules.short_btc_ema_bars: int = 120`；严格因果计算 `BTC/USDT:USDT` 4H `close` 的 `EMA(120)`，门控开启时仅在刚闭合 4H 柱 `btc_close < btc_ema_slow` 时允许新开空单（已有空单不受影响）。
2. **支柱 B（`src/carry/`）**：
   - `backtester.py`：支持可选口径 `suspended_perp_pricing: "last_close" | "basis_anchored"`（默认 `"last_close"`）；开启 `"basis_anchored"` 时，停牌永续腿按 `spot_price * M * (1 + last_valid_basis)` 估值与强平；顺手订正 `src/carry/universe.py` 里「名次非空即成员」的注释措辞（不改逻辑）。
3. **三支柱组合层（`src/portfolio/`）**：
   - `tri_pillar.py`：支持 `s_vol_source: "account" | "pillar"`（默认 `"account"`）；在 `"pillar"` 模式下，分别追踪 `CTA` 与 `OI_Rev` 的每日归因收益率序列 `pillar_daily_pnl / prev_day_total_equity`，独立计算各自的因果 `s_vol(t)` 供对应引擎定仓（并在明细中落盘 `cta_vol_scale_history.csv` 与 `oi_vol_scale_history.csv` 便于审计）。
   - `compare_p7.py` + `scripts/compare_phase7.py`：只读入库 `reports/` 汇总，输出 `reports/portfolio/phase7_risk_parity/comparison.{md,json}`，横向对比 `C1 / C3 / Y1 / Y2 / O2 / P1 / T2 / T3 / T4 / T5 + BTC 买入持有`。

### B. 5 份锁定配置文件
- `configs/cta/p7_cta_c3_asym_short.yaml`
- `configs/carry/p7_carry_y2_broad.yaml`
- `configs/portfolio/p7_port_t3_rp_base.yaml`
- `configs/portfolio/p7_port_t4_rp_full.yaml`
- `configs/portfolio/p7_port_t5_rp_long_cta.yaml`

### C. 单元测试（1 份新文件 `tests/test_phase7_rp.py`）
覆盖以下必测项：
1. `short_btc_regime_gate` 手算与防泄露测试（BTC 在 EMA120 上方拦截新空单、下方放行、已有空单不强平；默认关闭时与 `C1` 逐位一致）；
2. `suspended_perp_pricing="basis_anchored"` 停牌永续腿估值与强平手算测试（默认 `"last_close"` 与 `Y1` 逐位一致）；
3. `s_vol_source="pillar"` 独立波动率定仓测试（验证高波动 CTA 不会压低低波动 OI 腿的 `s_vol`；资产负债表与三支柱归因恒等式误差 `< 1e-12`；默认 `"account"` 与 `T2` 逐位一致）；
4. 3 个截断点的未来扰动防泄露测试（覆盖 `C3 / Y2 / T4`，误差为 0）；
5. 5 份配置与基线的差异锁定测试 + 命令行 `--smoke-test` 冒烟 + AST 四分支隔离复核。

---

## 2. 执行步骤与收工汇报要求

1. 将 `PHASE7_RISK_PARITY_SPEC.md` 与 `TASK_BRIEF_PHASE7.md` 原样复制到 `docs/` 入库。
2. 先完成代码、配置与 `tests/test_phase7_rp.py`，确认 `uv run pytest -q` 全绿、`uvx ruff check --select F,E9,B` 活跃代码 0 告警、所有 `--smoke-test` 通过。
3. 一次性跑完 5 场锁定实验（`C3`、`Y2`、`T3`、`T4`、`T5`）与 `scripts/compare_phase7.py`。
4. 更新 `PROGRESS.md`、`README.md`，在 `PROGRESS.md` 的阶段七收工记录中重点汇报四项：
   - **(a) 单支柱升级验收（`C3` vs `C1`、`Y2` vs `Y1`）**：`C3` 空头笔数/胜率/净损益变化；`Y2` 2025–2026 开仓次数、平均持仓天数、平均现货占用率、资金费收入 vs 四腿总手续费；
   - **(b) 纯风险平价边际贡献（`T3` vs `T2`）**：改为独立 `s_vol` 后，CTA 与 OI_Rev 各自的平均 `s_vol`、平均权重、波动贡献占比、净夏普与最大回撤变化；
   - **(c) 完整三支柱对比（`T4` vs `T5` vs `T2`）**：全期与分年度（特别是 2025 震荡与 2026 熊市）三支柱贡献拆解、`3×3` 日收益相关系数矩阵、最低期货保证金率与警戒/减半次数、单币集中度；
   - **(d) 正式 Gate 3 判定（仅认基准档 `0.08%`）**与四档成本压力测试。
5. 提交 Git commit，将最新仓库打包交回研发团队验收。
