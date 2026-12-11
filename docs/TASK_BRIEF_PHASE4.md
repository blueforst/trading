# TASK_BRIEF_PHASE4.md — 阶段四（路线 B2：Top 10 主流币趋势 CTA 第一阶段基线）执行任务书

> **收件人**：Coding Agent（GLM）
> **基线**：`blueforst/trading` commit `a65be8d`（阶段三 v2 收工，487 passed）
> **战略说明**：研发团队已正式归档路线 A（24H 山寨横截面多空，不再对 `portfolio_pnl` 或 `P3.5-Run1` 做后续微调），正式启动 **Phase 4（路线 B2：Top 10 主流币多周期趋势跟随 CTA 第一阶段纯规则基线）**。
> **算力说明**：本阶段全部为纯规则与事件驱动回测（无 GPU 训练），在本地 CPU 上预计数分钟内即可跑完全套 3 场实验与测试。

---

## 执行步骤清单

### Step 1：文档归位与模块隔离确认
1. 将 `PHASE4_CTA_SPEC.md` 与 `TASK_BRIEF_PHASE4.md` 放入仓库 `docs/` 目录。
2. 严守隔离红线：**不修改** `src/judge/`、`src/dl/`、`src/factors/`、`src/models/` 及原有测试文件。

### Step 2：实现 `src/cta/` 核心引擎
按 `docs/PHASE4_CTA_SPEC.md` 第 1–3 节实施：
1. `src/cta/universe.py`：月度动态 Top 10 主流币池（严格使用 `<= month_start - 1h` 历史，复用 `src/judge/universe.py` 的上市时长、稳定币剔除、缺线率与 30 日 ADV 口径，`min_adv_usd = 100_000_000`，`top_n = 10`）。
2. `src/cta/signals.py`：严格因果 4H 聚合、`ATR_14`、多尺度 TSMOM（18 / 60 / 180 根 4H）、Donchian 20 通道（不含当前柱）、以及严格截至信号时刻的 `funding_last` 拼接。
3. `src/cta/backtester.py`：逐小时事件驱动账本（ATR 等风险定仓、吊灯移动止损、跳空止损保守成交、精确 8H 资金费结算、四档费率压测、下架/缺线兜底、以及 BTC Buy & Hold 参照曲线计算）。
4. `src/cta/pipeline.py` & `scripts/run_phase4_cta.py`：YAML 配置加载、单场运行汇总写入 `reports/<run_id>/`（`summary.md` / `summary.json` / `config_snapshot.yaml`），明细（逐笔交易表、日净值曲线）写入 `outputs/<run_id>/`（不入库）；支持 `--smoke-test`（合成面板快速冒烟）。

### Step 3：编写并跑通防泄露与撮合测试
按 `docs/PHASE4_CTA_SPEC.md` 第 5 节编写 `tests/test_phase4_cta.py`：
1. 覆盖零前视防泄露、跳空止损保守成交、吊灯止损单调性、资金费率符号与手算账务闭环、杠杆上限与月度币池隔离、`--smoke-test` 全链路测试。
2. 运行 `uv run pytest -q` 确认原有 487 条 + 新增测试 100% 全绿。

### Step 4：运行三场受控基线实验并生成对比报告
按 `docs/PHASE4_CTA_SPEC.md` 第 4 节新建 3 份锁定配置文件并依次运行（**严禁**私自调整任何阈值或参数）：
1. `configs/p4_cta_long_short.yaml` → `reports/p4_cta_long_short/`
2. `configs/p4_cta_long_only.yaml` → `reports/p4_cta_long_only/`
3. `configs/p4_cta_ls_fguard.yaml` → `reports/p4_cta_ls_fguard/`
4. 生成横向对比报告 `reports/phase4_cta_baseline/comparison.md` 与 `comparison.json`（同台对比三场 CTA、BTC Buy & Hold 参照、以及一期最优 Exp E，包含四档费率压测、交易统计、多空分腿、分年度净值、Top 10 主流币逐币贡献拆解）。

### Step 5：收工检查与 Git 推送（强制）
1. 运行全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B`（新增文件零告警）。
2. 确认 `outputs/` 未被追踪入库，`reports/` 下仅含轻量汇总文件。
3. 在 `PROGRESS.md` 顶部追加阶段四收工记录（标注路线 A 正式归档 + 阶段四三场 CTA 核心指标、分年度净值、多空分腿与逐币贡献摘要），Conventional Commits 提交并 `git push`，然后停机等待研发团队验收。
