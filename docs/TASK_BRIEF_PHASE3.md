# TASK_BRIEF_PHASE3.md — 阶段三（Crypto-STF 时空多任务深度模型）执行任务书

> **收件人**：Coding Agent（GLM）
> **前置指令**：取消此前未完成的双线任务包，确保工作区回到干净的 `phase1_v2` 基线状态（commit `66c9fba`），然后直接按本任务书与 `PHASE3_STF_SPEC.md` 实施阶段三。
> **硬件说明**：本地主力机为 **AMD 6800H + 64GB RAM + RTX 3060 6GB**（支持 `--smoke-test` 与全量 Stage 2 本地运行）；代码同时保持零硬编码路径以无缝兼容 Colab L4。

---

## 执行步骤清单

### Step 1：清理与文档归位
- 若本地存在此前双线任务包的未提交草稿文件，先清理干净，保持基线状态整洁。
- 将 `PHASE3_STF_SPEC.md` 与 `TASK_BRIEF_PHASE3.md` 放入 `docs/` 目录。

### Step 2：锁层 2 个小 Bug 修复与报告增强
按 `docs/PHASE3_STF_SPEC.md` 第 0 节实施：
1. 修复 `src/judge/portfolio.py` 的 `cap_weights()` 全部触顶封顶与 `src/judge/backtester.py` 的 `turnover()` 确定性排序，补单元测试。
2. 在报告汇总中新增 `realized_btc_beta`（样本外组合日收益对 BTC 日收益回归 Beta）与五组分层中位数年化收益。
3. 运行 `uv run pytest -q` 确认原有 253 条测试及新增测试全绿。

### Step 3：宏观数据接入与防泄露测试
按 `docs/PHASE3_STF_SPEC.md` 第 1 节实施：
1. 在 `pyproject.toml` 新增可选依赖 `dl`（`yfinance`、`torch` 等，注意 Windows 下配置 PyTorch CUDA 源以便使用本地 RTX 3060 GPU）。
2. 实现 `src/data/macro.py` 与 `scripts/build_macro.py`，拉取 `QQQ`、`DX-Y.NYB`、`^VIX` 日线（`2022-08-01` 起），严格按 `D 22:00:00 UTC` 生效规则对齐，落盘 `data/macro/macro_daily.parquet` 并将体检汇总写入 `reports/macro_health/`。
3. 编写并跑通 `tests/test_macro_alignment.py`。

### Step 4：实现 Phase 3 时空多任务模型与本地 3060 冒烟 / 防泄露闸门
按 `docs/PHASE3_STF_SPEC.md` 第 2–4、6 节实施：
1. 新建 `src/dl/` 模块：`dataset.py`（10 通道因果序列 + 64GB 内存零拷贝切片 + 季度扩展滚动切分 + 72h 隔离 + 指数时间衰减）、`model.py`（PatchTST + FiLM 宏观调制 + Cross-Sectional Attention + 多任务头）、`losses.py`（NegPearsonIC + Huber）、`pretrain.py`（Stage 1 按折 Masked Patch 预训练）、`train.py`（AMP + 梯度累积 + `--resume` 断点续训 + 裁判层对接）。
2. 新建入口 `scripts/run_phase3.py` 及两份锁定配置：`configs/p3_stf_s2_only.yaml`、`configs/p3_stf_pretrain_s1s2.yaml`。
3. 编写并跑通 `tests/test_phase3_model.py` 与 `tests/test_phase3_anti_leakage.py`；在本地 RTX 3060 6GB 上运行 `uv run python scripts/run_phase3.py --smoke-test` 验证显存与全链路无误。

### Step 5：正式运行两场受控实验并生成对比报告
1. **先跑 Run 1（`p3_stf_s2_only`，本地 3060 约 1~1.5 小时）**：
   - 运行 12 折全量 OOS（`2023-12-01` ~ `2026-11-30`，评估 `offsets=[0, 12]`），汇总写入 `reports/p3_stf_s2_only/`。
   - 建议在此节点先做一次 `git commit && git push` 留档（确保 Run 1 成果安全入库）。
2. **再跑 Run 2（`p3_stf_pretrain_s1s2`）**：
   - 若本地耗时较长，利用 `--resume` 支持稳定跑完（或如显存/耗时遇阻，在 `PROGRESS.md` 如实说明单折耗时并保留可直接上 Colab L4 运行的命令，不私自缩减模型或调参），汇总写入 `reports/p3_stf_pretrain_s1s2/`。
3. **生成横向对比报告**：
   - 扩展 `scripts/compare_runs.py`（或新增对比模式），输出 `reports/phase3_stf_ablation/comparison.md` 与 `comparison.json`，将 `phase1_baseline_v1`、`p1v2_expE_net_24h_ema`、`p3_stf_s2_only`、`p3_stf_pretrain_s1s2` 同台对比。

### Step 6：收工检查与 Git 推送（强制）
1. 运行全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B`（新增与改动文件零告警）。
2. 确认 `data/macro/`、`outputs/`、`*.pt` 均被 `.gitignore` 忽略，`reports/` 下只有轻量汇总文件。
3. 在 `PROGRESS.md` 顶部追加阶段三收工记录（含显存峰值、单折/全量耗时、四组核心指标与分年度对比表），Conventional Commits 提交并 `git push`，然后停机等待研发团队验收。
