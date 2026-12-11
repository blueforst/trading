# TASK_BRIEF.md — 给 GLM Coding Agent 的阶段一启动任务书

欢迎接手 `crypto_xs_quant`（Binance U 本位永续合约横截面多空量化系统）的 **阶段一（Phase 1）工程开发**。
本任务包内包含三份文件：`TASK_BRIEF.md`（本文件）、`AGENTS.md`（工程铁律与 Git 提交规范）、`PHASE1_SPEC.md`（数学口径与架构规格书）。

---

## 第一步：仓库初始化与文档归位（请最先执行）

1. 检查当前工作区是否已绑定远程 GitHub 仓库（`git remote -v`）；如尚未初始化 Git，请执行 `git init -b main`。
2. 将本任务包中的文档归位到以下标准路径：
   - `AGENTS.md` 放在**仓库根目录**（若当前工具为 Claude Code，可同步保留一份内容一致的 `CLAUDE.md` 或软链）。
   - `PHASE1_SPEC.md` 与 `TASK_BRIEF.md` 放入 `docs/` 目录。
3. 创建完整的 `.gitignore`（务必屏蔽 `data/`、`outputs/`、`logs/`、`*.parquet`、`*.csv`、`*.pkl`、`*.pt`、`.env`、`.venv/`、`__pycache__/`、`*.egg-info/`）、`pyproject.toml`（使用 `uv` 兼容格式，依赖 `polars`、`duckdb`、`pyarrow`、`lightgbm`、`scikit-learn`、`numpy`、`pandas`、`pyyaml`、`pytest`、`rich`）以及初始 `PROGRESS.md`。
4. **阅读并严格遵守 `AGENTS.md` 全部条款**，完成仓库骨架初始化后做第一次 `git commit` 并推送至 GitHub。

---

## 第二步：按顺序推进阶段一的四个开发里程碑

请严格按以下顺序分步开发，**每完成一个里程碑，必须跑通对应单元测试并按 `AGENTS.md` 第 5 节执行 `git commit && git push`**：

### Milestone 1：数据接入与全市场面板构建（`src/data/`）
- 实现 `src/data/ingest.py`：对接本地已打补丁的 `kline_data` 库（`BinanceVisionDownloader`），支持通过配置文件指定合约列表（或从 Binance 交易所元数据自动发现 U 本位 USDT 永续合约列表）、起止时间与 `1h` 周期，拉取含 `quote_volume`、`count`、`taker_buy_volume`、`taker_buy_quote_volume`、`mark_close`、`funding_rate` 的数据。
- 实现 `src/data/panel_builder.py` 与 `scripts/build_panel.py`：用 Polars 将各单币 Parquet 拼装成按月分区、按 `(timestamp, symbol)` 排序的统一宽表，并输出基础数据体检报告（币种数、时间跨度、缺线率、非零资金费率条数）。

### Milestone 2：锁定的裁判层与防泄露测试套件（`src/judge/` + `tests/`）
- 严格按照 `docs/PHASE1_SPEC.md` 第 3 节实现：
  - `universe.py`（动态 Top 60 + 日均成交额 $\ge \$20\text{M}$ + 上线满 30 天 + 剔除稳定币与高缺线标的）
  - `labels.py`（$t+1$ 执行延迟收益率 + 截面中位数扣除 + 7d 波动率缩放 + 截面 RankNorm）
  - `splitter.py`（12 月训练 + 24h 隔离期 + 1 月滚动测试的 Purged Walk-Forward）
  - `portfolio.py`（Top 10 / Bottom 10 Dollar-Neutral、Buffer 换手抑制、等权与波动率倒数加权 + 10% 单币上限）
  - `backtester.py`（精确扣除资金费率与基于 $w^{\text{drift}}$ 的双边手续费/滑点，自动输出 0.05%/0.08%/0.10%/0.15% 四档压力测试）
  - `metrics.py`（RankIC、ICIR、5 组分层收益、年化收益、夏普、最大回撤、平均单期换手率）
- 编写 `tests/test_judge_accounting.py` 验证资金费率方向（多头付正费率、空头收正费率）、漂移权重与扣费公式的数值精确性。

### Milestone 3：18 个一期种子因子与防泄露闸门（`src/factors/` + `tests/test_anti_leakage.py`）
- 严格按照 `docs/PHASE1_SPEC.md` 第 4 节，用纯 Polars 表达式实现全部 18 个正交种子因子及截面预处理（MAD 去极值 + Rank-ZScore）。
- 编写并跑通 `tests/test_anti_leakage.py`：构造多币种合成面板，随机篡改任意截断时刻 $t+1$ 及之后的全部 OHLCV 与资金费率，断言 $t$ 时刻及之前所有 18 个因子值与未篡改前**逐元素完全一致（误差为 0）**。

### Milestone 4：LightGBM 滚动基线与端到端脚本（`src/models/` + `scripts/run_phase1.py`）
- 实现 `src/models/lgbm_ranker.py` 与 `scripts/run_phase1.py`，由 `configs/phase1_baseline.yaml` 驱动完整流程（同时支持 `--offset-hours 0` 与 `--offset-hours 4` 复测）。
- 编写 `tests/test_phase1_smoke.py`：在无需外网下载数据的前提下，用合成数据跑通“面板 -> 18 因子 -> 滚动训练 -> 回测账本 -> 指标汇总”完整链路并全部通过。

---

## 最终交付检查清单（收工前自检）

- [ ] `pytest -q` 全部通过（含 `test_anti_leakage.py`、`test_judge_accounting.py`、`test_phase1_smoke.py`）
- [ ] `configs/phase1_baseline.yaml` 与 `scripts/run_phase1.py` 可一键运行并输出清晰的终端摘要与 `outputs/<run_id>/` 报告
- [ ] `PROGRESS.md` 已记录全部完成项与运行命令
- [ ] `.gitignore` 生效，无大文件或敏感信息被追踪，全部代码已 `git commit` 并推送至已绑定的 GitHub 仓库
