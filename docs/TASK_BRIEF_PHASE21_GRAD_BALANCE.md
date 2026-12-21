# Phase 21 · GLM 执行指令（可直接复制给 GLM）

请严格按以下顺序执行，全程不得触碰锁定区（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`），不得读取 `2026-06-01` 起的封存盲测集与 `2026-12-01` 起的实盘前瞻区一个字节，全部正式实验只跑一次、零调参：

## Step 0：合并 `feat/eval-dsr` 到 `main`
1. 研发团队已审毕 `origin/feat/eval-dsr`（`a8599ffe11`），批准合入 `main`。
2. 切回 `main`，用 `--no-ff` 合入 `origin/feat/eval-dsr`（`a8599ffe11`），跑快速回归 `uv run pytest -m "not slow" -q` 与 `uvx ruff check`，确认无误后 `git push origin main`。
3. 从新 `main` 切出新分支 `feat/p21-grad-balance`。

## Step 1：开工前落盘事前登记
1. 完整阅读本任务包中的 `PHASE21_TASK_SPEC.md` 与 `phase21_matrix.yaml`。
2. 在编写业务代码与启动任何训练之前，先落盘 `docs/PHASE21_REGISTER.md`，逐项抄录研发团队的裁决、实验矩阵（4 场训练 + 4 场 `db06` 零重训交叉重放）、梯度平衡预期、配对 Bootstrap 对照清单、G2 六项核心门槛 + 第七项观察门槛 `DSR(N_eff) >= 0.95` 与红线；开工后只在文末追加，严禁改写事前锁定常数。

## Step 2：P0 工程提速（可选多进程 `--workers`，默认 `1`）
1. 在 `scripts/run_phase9_indep_ai.py` 与 `src/indep_ai/pipeline.py` 中新增可选的 `--workers N` 参数（默认 `1`，不改任何 YAML schema 或默认行为）。
2. 当 `workers > 1` 且模型为非复用训练路径时，按 **seed 切片**（例如 9 个种子分给 `N = 3` 个子进程，每进程独立跑 3 个种子 × 21 折）使用 `ProcessPoolExecutor` 并行执行训练，通过 `FoldCache` 写入互不重叠的 `seed<seed>_fold<fold>.npz`，主进程汇总后再按原顺序执行集成与回测。
3. 严禁修改训练数学与随机数序列：`--workers 3` 与 `--workers 1` 必须在同种子同折上**逐位一致**（写单测验证，Windows `spawn` 兼容，单进程 VRAM ~112MB，3 进程合计 < 450MB）。
4. 先在真实开发面板上做 1 组 2 种子静默干跑 + `--workers` 逐位一致验证通过后，再启动正式实验。

## Step 3：正式实验（4 场训练 + 4 场零重训 `db06` 重放，全部零调参、各只跑一次）
1. 在 `configs/indep_ai/` 下按 `phase21_matrix.yaml` 新增 8 份配置（全部显式开启统一 P0 执行基线四开关与 `run.fold_cache: true`；代码默认值保持 `false`）。
2. Stage 1（4 场训练，可用 `--workers 3` 加速）：
   - `p21_g05_f03`（`λ_g = 0.05, λ_f = 0.30`）
   - `p21_g05_f05`（`λ_g = 0.05, λ_f = 0.50`）
   - `p21_g03_f02`（`λ_g = 0.03, λ_f = 0.20`）
   - `p21_g03_f03`（`λ_g = 0.03, λ_f = 0.30`）
3. Stage 2（4 场零重训交叉重放，`--reuse-preds` 复用对应 Stage 1 预测，执行档 `entry = 0.0030 / exit = 0.0006 / db = 0.06`）：
   - `p21_g05_f03_db06`、`p21_g05_f05_db06`、`p21_g03_f02_db06`、`p21_g03_f03_db06`

## Step 4：横向对比与 DSR 联动体检
1. 新增 `src/indep_ai/compare_p21.py` 与 `scripts/compare_phase21.py`，输出 `reports/indep_ai/phase21_grad_balance/comparison.{md,json}`：
   - 完整对照 Phase 20 锚点（`T2`、`T2-db06`、`T3`）与双参照（`p13a_base` + P0 重放 `p18_or_g2_0`）；
   - 梯度诊断对比表（`‖∇gross‖/‖∇pred‖`、`‖∇fee‖/‖∇pred‖`、余弦相似度 vs 种子组极差 `seed_range`）；
   - 16 组事前登记配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）；
   - G2 六项核心门槛（双参照并列）+ 第七项观察门槛 `DSR(N_eff) >= 0.95`（调用 `src/indep_ai/dsr.py`，同步输出 `DSR(N_raw)`、偏度、Pearson 峰度）+ 6 相位下限 + 3 时代切片 + 0.15% 压力 / Maker 档 + `|ρ|` vs `T3_ASVOL`。
2. 重新运行 `uv run python scripts/audit_dsr_history.py` 更新 `reports/indep_ai/dsr_audit/summary.{md,json}`（若测试锁定旧文件则只在 `compare_p21` 中调用 `dsr` 动态计算，保持历史审计可复现，具体见 `PHASE21_TASK_SPEC.md` 第 5 节）。

## Step 5：Gate 1 收工与推送
1. 新增 `tests/test_phase21_grad_balance.py`（含 `--workers` 逐位一致、配置登记、AST 隔离、对比脚本测试）并同步更新 `INDEP_MODULES`、`AGENTS.md`、`PROGRESS.md`。
2. 跑全量 `uv run pytest -q`（0 failed）、快速回归 `uv run pytest -m "not slow" -q` 与 `uvx ruff check`（除锁定区既有项外 0 报错）。
3. 提交并执行 `git push -u origin feat/p21-grad-balance`。
