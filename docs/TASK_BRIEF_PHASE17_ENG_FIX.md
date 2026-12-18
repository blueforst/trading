# TASK_BRIEF_PHASE17_ENG_FIX — GLM 工程化专项修复任务书

> **前置状态**：`ad633dc4`（Phase 16 完成，1518 passed）。
> **核心规格书**：`docs/PHASE17_ENG_FIX_SPEC.md`。
> **本轮范围**：**纯工程化底层修复 + 零重训死区 Bug 验证（不启动任何新模型训练）**。

---

## 执行步骤（按 Step 1 → 5 顺序推进）

### Step 1：先跑耗时画像（1 分钟）
```bash
uv run pytest --durations=30 -q
```
记录最慢的 30 个用例，作为 Step 4 打 `@pytest.mark.slow` 标记的实测依据。

### Step 2：修复两个 P0 回测/账务核心 Bug + 零重训验证（约 15 分钟）
1. **`src/indep_ai/backtester.py`**：
   - 在 `TradingRules`（放在 `no_reversal` 之前）新增 `deadband_post_scale: bool = False`，按规格书 修复 1 补齐 `_phase10_decision` 缩放后死区逻辑与校验。
   - 按规格书 修复 2 修复 `position_episodes` 的 `1e-13` 浮点残渣问题（`EXIT_KINDS` 强制清零 + `1e-12` 容差清零）。
2. **`src/indep_ai/cost_aware.py`**：
   - 按规格书 修复 6 为 `lambda_fee == 0.0 and lambda_gross == 0.0` 增加严格等价的快速路径。
3. 新增单元测试 `tests/test_phase17_eng_fix.py` 覆盖以上三项并跑通：
   ```bash
   uv run pytest tests/test_phase17_eng_fix.py -q
   ```
4. 新增 4 份零重训配置 `configs/indep_ai/p17_db_{g2_0,m0,m2,c0_seq}.yaml`（仅改 `run.name` 与开启 `trading.deadband_post_scale: true`），执行零重训回放（约 10 分钟）：
   ```bash
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p17_db_g2_0.yaml --reuse-preds outputs/p13a_base
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p17_db_m0.yaml --reuse-preds outputs/p14_g2_p
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p17_db_m2.yaml --reuse-preds outputs/p15_m2_mlp_384
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p17_db_c0_seq.yaml --reuse-preds outputs/p16_c0_seq
   ```
5. 产出 `reports/indep_ai/phase17_eng_fix/deadband_fix_verification.{md,json}`（含修复前后换手归因对比、机械自磨损归零校验、4 组绩效与 6 项 G2 门槛对照）。

### Step 3：拆解 `compare_p9.py` 巨型文件（6,727 行 → 模块化）
1. 抽出公共加载、完整性校验、循环区块 Bootstrap、G2 六项门槛判定与表格格式化到 `src/indep_ai/eval_common.py`。
2. `compare_p9.py` 保留全部原符号 re-export，确保零破坏；`compare_p16.py` 改为引用 `eval_common.py`。
3. 同步更新 `src/indep_ai/` 模块锁与 AST 隔离测试。

### Step 4：消除 `E:\E_workspace\trading` 硬编码路径 + `pytest` 快/慢分层
1. 新运行写入 `config_snapshot.yaml` 时对仓内路径做 POSIX 相对路径化；对既有 30 个历史快照复现测试增加 `<REPO_ROOT>` 归一化，确保在任意路径 / `git worktree` 下 0 失败。
2. 在 `pyproject.toml` 注册 `slow` marker，按 Step 1 实测清单为慢速端到端/历史复现用例加 `@pytest.mark.slow`，验证：
   ```bash
   uv run pytest -m "not slow" -q
   ```
   确认快速回归 `<= 90 秒` 且全绿。

### Step 5：补齐文档、全量 Gate 1 验收与提交
1. 补写 `docs/PHASE16_COST_AWARE_ARCHIVE.md`（消除 Phase 16 规格书悬空引用），精简维护 `PROGRESS.md` 与 `README.md`（登记双层测试命令）。
2. 在非默认路径（临时 worktree 或校验脚本）验证 30 个历史快照复现用例通过。
3. 执行全量 Gate 1：
   ```bash
   uv run pytest -q
   uv run ruff check src/indep_ai scripts tests
   ```
4. 确认锁定文件无任何改动、封存区 0 读取后提交入库。
