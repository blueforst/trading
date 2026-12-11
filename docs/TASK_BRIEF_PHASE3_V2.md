# TASK_BRIEF_PHASE3_V2.md — 阶段三 v2（路线 A：收益结构重构与空头风控消融）执行任务书

> **收件人**：Coding Agent（GLM）
> **基线**：`blueforst/trading` commit `e70ac6e`（阶段三 v1 收工提交，413 passed）
> **硬件说明**：本地主力机 **AMD 6800H + 64GB RAM + RTX 3060 6GB**。由于本阶段将 `train_stride_hours` 从 `2` 调整为 `6`（每折截面向下采样 3×），单场 12 折全量训练预计仅需 **15–25 分钟**，全部实验均可在本地 3060 一次跑完。

---

## 执行步骤清单

### Step 1：文档归位
- 将 `PHASE3_V2_SPEC.md` 与 `TASK_BRIEF_PHASE3_V2.md` 放入仓库 `docs/` 目录。

### Step 2：修复锁定裁判层 `cap_weights()` Bug 与扩展可选空头风控
按 `docs/PHASE3_V2_SPEC.md` 第 0 节与第 2 节实施：
1. 修复 `src/judge/portfolio.py::cap_weights()` 的多币逐轮触顶 water-filling Bug，在 `tests/test_judge_fixes.py` 补测。
2. 在 `src/judge/portfolio.py::PortfolioParams` 中新增默认关闭的因果参数 `short_max_vol_rank: float | None = None` 与 `short_rank_skip: int = 0`（默认行为与原版逐字节一致）。
3. 确认 `src/phase3.py` 在启用 `short_min_funding` 时正确拼接严格截至 $t$ 的 `funding_last` 列（复用 `src/pipeline.py` 口径，零前视泄露）。
4. 运行 `uv run pytest -q` 确认原有 413 条测试全绿。

### Step 3：实现非对称目标、可微组合 PnL 损失与验证集 Sharpe 早停
按 `docs/PHASE3_V2_SPEC.md` 第 1 节实施：
1. `src/dl/dataset.py`：在 `SampleParams` 新增 `target_transform: str = "rank_norm"`，实现 `"vol_scaled_net"`（非对称截断 `[-5.0, +10.0]`）；在 `PanelDataset.gather()` 返回字典新增 `net_ret_24h`。
2. `src/dl/losses.py`：在 `LossParams` 新增 `mode: str = "ic_huber"` 及 `pnl_tau / pnl_var_weight / pnl_downside_weight / pnl_ret_clip`，实现 `"portfolio_pnl"`（逐截面可加、与微批次梯度累积严格等价）。
3. `src/dl/train.py`：在 `TrainParams` 新增 `val_metric: str = "rank_ic"`，实现 `"ls_net_sharpe"` 验证集早停与最优 checkpoint 选择；训练日志与折汇总同时保留 `valid_rank_ic`。
4. `src/phase3.py` / `scripts/run_phase3.py`：接入新配置键（纳入 `fingerprint`），并支持 `--reuse-predictions <dir>` 以便 Run 3 及空头诊断直接复用 Run 2 的 OOS 预测，无需重复训练。
5. 编写并跑通 `tests/test_phase3_v2.py`（含梯度累积等价性、下行非对称性、防泄露与空头保护单测），运行 `--smoke-test` 验证全链路无误。

### Step 4：运行三场受控消融实验 + 空头毒区轻量诊断
按 `docs/PHASE3_V2_SPEC.md` 第 3 节新建 3 份配置文件并依次执行（**严禁**私自修改锁定超参）：
1. **P3.5-Run1**：`configs/p35_stf_volscaled.yaml` → `reports/p35_stf_volscaled/`
   - 跑完后建议先核对 `best_epoch` 分布，确认 1-Epoch 瞬时过拟合是否缓解。
2. **P3.5-Run2**：`configs/p35_stf_pnl_loss.yaml` → `reports/p35_stf_pnl_loss/`
3. **P3.5-Run3**：`configs/p35_stf_pnl_guarded.yaml`（复用 Run 2 OOS 预测）→ `reports/p35_stf_pnl_guarded/`
4. **横向对比与空头毒区诊断报告**：
   - 生成 `reports/phase3_v2_ablation/comparison.md` 与 `comparison.json`，同台对比 `p1v2_expE_net_24h_ema`、`p3_stf_s2_only`、`p3_stf_pretrain_s1s2`、`p35_stf_volscaled`、`p35_stf_pnl_loss`、`p35_stf_pnl_guarded`；
   - 在 `comparison.md` 末尾附上基于 Run 2 OOS 预测的 4 组空头毒区重放对照表（`skip=0/5` × `无保护/双保护`）。

### Step 5：收工检查与 Git 推送（强制）
1. 运行全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B`（新增与改动文件零告警）。
2. 确认 `outputs/`、`*.pt`、`data/` 均未被追踪入库，`reports/` 下只有轻量汇总文件。
3. 在 `PROGRESS.md` 顶部追加阶段三 v2 收工记录（含显存峰值、单场耗时、各折 `best_epoch` 分布、六组核心指标、G1 均值 vs 中位数变化与空头毒区诊断表），Conventional Commits 提交并 `git push`，然后停机等待研发团队验收。
