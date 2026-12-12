# TASK_BRIEF_PHASE9.md — 阶段九 GLM 施工任务书

**主规范**：`docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md`（原样归位至 `docs/`）  
**基线提交**：`e060c306`（`728 passed`）  
**核心原则**：零新数据下载、零搜参、五分支严格隔离、每组正式实验只跑一次、跑完即收工并提交推送。

---

## 一、交付物清单

### 1. 文档与配置
- 将 `PHASE9_INDEP_AI_AND_CTRL_SPEC.md` 与 `TASK_BRIEF_PHASE9.md` 原样归位到 `docs/`。
- `pyproject.toml`：新增可选依赖组 `indep_ai = ["catboost>=1.2", "torch>=2.2"]`（更新 `uv.lock`）。
- Part A 配置：`configs/portfolio/p9_ctrl_t3_acct_svol.yaml`（相对 `p7_port_t3_rp_base.yaml` 仅改 `run.name` 与 `portfolio.s_vol_source: account`）。
- Part B 配置（`configs/indep_ai/`）：
  - `p9_ai_b1_ridge.yaml`
  - `p9_ai_b2_lgbm.yaml`
  - `p9_ai_b3_catboost.yaml`
  - `p9_ai_n1_tcn30k.yaml`
  - `p9_ai_n2_tcn100k.yaml`
  - `p9_ai_n3_tcn300k.yaml`

### 2. 代码模块（严格五分支隔离）
- **Part A**：不改动任何 `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/portfolio/tri_pillar.py` 代码，直接用现有 `scripts/run_phase6_tri_pillar.py` 运行 `p9_ctrl_t3_acct_svol`。
- **Part B（全新独立包 `src/indep_ai/`）**：
  - `src/indep_ai/__init__.py`
  - `src/indep_ai/universe.py`：月度成熟 Top-20 严格因果筛选。
  - `src/indep_ai/dataset.py`：4H 决策时钟、168h 因果 6 通道序列张量 + 28 维同源表格特征、24H 含资金费持有收益标签、12 折严格 Purged 切分与样本盘点统计。
  - `src/indep_ai/models_tree.py`：`B1`（Ridge）、`B2`（LightGBM）、`B3`（CatBoost，惰性导入）及折内因果预处理。
  - `src/indep_ai/models_tcn.py`：严格因果扩张残差 `CausalTCN`（`torch` 惰性导入，`C = 30 / 56 / 96` 对应约 3万 / 10万 / 30万参数，Channel LayerNorm，HuberLoss + AdamW + CosineAnnealingLR + 早停与每轮曲线记录）。
  - `src/indep_ai/backtester.py`：成本感知滞后死区 4H 交易映射 + 逐小时净仓位与资金费账本 + 5 档成本完整重放 + 6 相位日频敏感性重放。
  - `src/indep_ai/report.py`：单场与样本盘点报告渲染（含 P0-05「历史研究对照窗」抬头标注、3 种子中位/区间汇总、逐折 `best_epoch` 诊断）。
  - `src/indep_ai/pipeline.py`：端到端流水线（支持 `--smoke-test`）。
  - `src/indep_ai/compare_p9.py`：只读已入库汇总，输出两张主报告：
    1. `reports/portfolio/phase9_rule_2x2/comparison.md` & `.json`（`T2 / T2_PSVOL / T3_ASVOL / T3` 完整 2×2 归因与交互项）。
    2. `reports/indep_ai/phase9_ai_round1/comparison.md` & `.json`（B1–B3 + N1–N3 汇总对照、Block Bootstrap 夏普差、与 `T3` 相关性/亏损日表现、预登记结论）。

### 3. 入口脚本（`scripts/`）
- `scripts/run_phase9_sample_inventory.py`（支持 `--smoke-test`）：先出 12 折样本盘点并落盘 `reports/indep_ai/phase9_sample_inventory/sample_inventory.md/.json`。
- `scripts/run_phase9_indep_ai.py`（支持 `--config`、`--run-id`、`--smoke-test`、`--no-reports`）：运行单个 AI 模型配置（3 固定种子，明细写 `outputs/<run_id>/`，汇总写 `reports/indep_ai/<run_id>/`）。
- `scripts/compare_phase9.py`（只读入库汇总，不重跑、不调参）：生成 Part A 2×2 归因报告与 Part B 首轮 6 模型横向对照报告。

### 4. 测试套件（`tests/test_phase9_indep_ai.py`）
必须覆盖并全部通过：
1. **五分支 AST 隔离**：更新/补充隔离校验，断言 `src/indep_ai/` 仅依赖共享底座（`src/data/`、`src/judge/`、`src/config.py`），绝不导入 `cta`、`carry`、`oi_rev`、`meta_ai`、`portfolio`；反向亦然。
2. **严格因果与未来扰动测试（误差 = 0）**：
   - 在 3 个截断点篡改 $t$ 及之后的全部价格、成交量、资金费率，断言 $t$ 时刻生成的 6 通道序列张量、28 维表格特征、月度 Top-20 币池、以及 `CausalTCN` 前向输出与未篡改前**逐元素完全一致**。
   - 断言折内标准化统计量 $(\mu, \sigma)$ 仅由拟合段决定，修改验证段或测试段数值时 $(\mu, \sigma)$ 误差为 `0`。
3. **12 折 Purged 边界测试**：断言每折 `max(fit_t) + 24h <= min(val_t)`、`max(val_t) + 24h <= min(test_t)`，且同一时间戳的币种不跨分区拆分。
4. **TCN 参数量与因果卷积单元测试**：断言 `C=30 / 56 / 96` 的可训练参数量分别落在 `[25_000, 35_000]`、`[90_000, 115_000]`、`[270_000, 330_000]`；单步因果手算核对无右侧未来泄露。
5. **成本感知交易映射与账本恒等式测试**：手算开仓/持仓/反手/平仓/防抖死区/退池强平/杠杆缩放/多空资金费符号；验证 `期末净值 - 初始净值 == Σ价格PnL + Σ资金费 - Σ费用 + 未实现盈亏`（误差 `< 1e-12`）。
6. **配置与窗口标注测试**：`p9_ctrl_t3_acct_svol.yaml` 与 `p7_port_t3_rp_base.yaml` 仅差 2 个键；6 份 AI 配置无 `macro` 段、无绝对路径、无密钥；正式汇总 Markdown 抬头含「历史研究对照窗」标注，冒烟不写 `reports/`。
7. **全量无回归**：`tests/test_anti_leakage.py` 及阶段四～八全部 728 条原有测试零修改、全绿；`uvx ruff check --select F,E9,B` 活跃代码零告警。

---

## 二、标准执行顺序（严禁跳步或反复跑正式实验）
1. **环境安装与骨架测试**：执行 `uv sync --extra indep_ai`，完成全部代码与 `tests/test_phase9_indep_ai.py`，先跑通 `uv run pytest -q`、Ruff 检查与所有 `--smoke-test`（先在本地 3060 6G / CPU 验证单折 TCN 耗时与显存安全）。
2. **Part A 正式运行（约 3 分钟）**：
   ```bash
   uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p9_ctrl_t3_acct_svol.yaml --run-id p9_ctrl_t3_acct_svol
   ```
3. **Part B 样本盘点（正式）**：
   ```bash
   uv run python scripts/run_phase9_sample_inventory.py
   ```
4. **Part B 六组模型正式运行（各只跑一次）**：
   - `B1` (`p9_ai_b1_ridge`) → `B2` (`p9_ai_b2_lgbm`) → `B3` (`p9_ai_b3_catboost`)
   - `N1` (`p9_ai_n1_tcn30k`) → `N2` (`p9_ai_n2_tcn100k`) → `N3` (`p9_ai_n3_tcn300k`)
   - *显存/耗时保护*：若本地 3060 6G 运行 N3 显存吃紧，仅允许降低 `eval_batch_size`（不改变训练 `batch_size = 256`，可用梯度累积如 `micro_batch=128 × accum=2` 保持数学等价）并在日志如实记录。
5. **横向对比与入库校验**：
   ```bash
   uv run python scripts/compare_phase9.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
   ```
6. **收工前提交与推送**：更新 `AGENTS.md`（登记第 5 独立分支 `src/indep_ai/`）、`README.md` 与 `PROGRESS.md`（倒序置顶），核对 `.gitignore` 防误传大文件（`outputs/`、`*.pt`、`*.parquet`、`*.csv`），`git commit` 并 `git push`。

---

## 三、收工汇报必须回答的 5 个问题
1. **Part A 2×2 完整归因**：`T3_ASVOL` 的净夏普/年化/日线与小时 MDD 是多少？`s_vol_source: pillar` 与 T3 定仓参数的交互项是大还是小？
2. **12 折真实样本盘点**：首折与末折的实际拟合窗口数、独立 4H 截面数分别是多少？与路线图 v2.0 估算上限（21,960）差距来自哪一项？
3. **B1–B3 vs N1–N3 首轮对照**：6 组模型在 0.08% 基准档与 0.10% 压力档的中位净夏普、种子区间、换手率、日线/小时 MDD 分别是多少？哪一组最强？
4. **过拟合与容量诊断**：N1 / N2 / N3 各自实际参数量、每折 `best_epoch` 分布（是否再次出现「第 1 轮最优」）及 6 相位日频敏感性表现如何？
5. **与 `T3` 的独立性与互补性**：各 AI 模型与 `T3` 的日收益相关系数、在 `T3` 亏损日/2024 Q2 回撤期的同期表现如何？按预登记规则，下一轮应优先做 AI 3（多任务）、AI 4（补 2019–2020 历史 / 扩 Top-100 训练池）还是 AI 5（扩容）？
