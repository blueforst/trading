# TASK_BRIEF_PHASE18 — GLM 执行任务书（新训练范式 + 72H 周期）

> **前置状态**：`d78aad7c`（Phase 17-ENG 全绿，1558 passed / 0 warnings / 快速回归 42.6s）。
> **核心规格书**：`docs/PHASE18_CS_PARADIGM_AND_72H_SPEC.md`。
> **红线**：严禁触碰 `2026-06-01+` 封存数据；严禁修改锁定文件；严禁往 `pipeline.py` / `compare_p9.py` 堆砌新训练或对比代码。

---

## 执行步骤（Step 1 → 4 顺序推进）

### Step 1：模块实现与快速单测（日常回归用 `-m "not slow"`）
1. **`src/indep_ai/backtester.py`**：新增默认关闭的 `decision_stride_days: int = 1` 与 `decision_day_phase: int = 0`（放在 `deadband_post_scale` 之前），补齐多日步长逻辑与 `day_phase_sensitivity` 输出。
2. **`src/indep_ai/dataset.py` / `folds.py`**：补齐 `purge_hours >= max(hold_hours, LABEL_WINDOW_HOURS)` 因果隔离硬断言。
3. **新增 `src/indep_ai/models_cs.py`**：实现置换等变跨币种注意力模型 `mlp_cs_attn`（28→96→1层4头截面注意力→64→5头，支持 padding mask，~45k 参数）。
4. **新增 `src/indep_ai/train_cs.py`**：实现 20 日顺序时间块 + 波动率倒数加权 Huber + 风险调整截面 Pearson IC 损失（`lambda_ic = 0.10`）训练器，仅在 `pipeline.py` 加轻量路由调用；同步更新 `src/indep_ai/` 模块集合锁与双向 AST 隔离测试。
5. **新增 `tests/test_phase18_cs_paradigm.py`**，覆盖：
   - `decision_stride_days=3` 锚定与非决策日资金费/强平正常；
   - `hold_hours=72` + `purge_hours=24` 抛 `ValueError`，`purge_hours=72` 零泄漏；
   - `mlp_cs_attn` 置换等变性（`< 1e-6`）、padding 隔离性（`< 1e-6`）与未来扰动零泄露；
   - 波动率加权 Huber 与截面 IC 损失梯度正确、与 `M0` 兼容、`fold_cache` 指纹含新模块源码。
6. 跑快速回归确认绿灯：
   ```bash
   uv run pytest tests/test_phase18_cs_paradigm.py -q
   uv run pytest -m "not slow" -q
   ```

### Step 2：冒烟验证 + 4 场正式实验（RTX 3060 顺序独占，约 1.5 ~ 2.5 小时）
1. 新增 4 份配置（全部开启 `deadband_post_scale: true` 与 `fold_cache: true`）：
   - `configs/indep_ai/p18_a_vol_cs.yaml`
   - `configs/indep_ai/p18_b_cs_attn.yaml`
   - `configs/indep_ai/p18_c_p72_m0.yaml`
   - `configs/indep_ai/p18_d_p72_cs_attn.yaml`
2. 先跑合成面板冒烟：
   ```bash
   uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p18_a_vol_cs.yaml
   uv run python scripts/run_phase9_indep_ai.py --smoke-test --config configs/indep_ai/p18_d_p72_cs_attn.yaml
   ```
3. 顺序执行 4 场正式训练与回放（各只跑一次、零调参）：
   ```bash
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p18_a_vol_cs.yaml
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p18_b_cs_attn.yaml
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p18_c_p72_m0.yaml
   uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p18_d_p72_cs_attn.yaml
   ```

### Step 3：独立横向对比与 6/6 门槛裁决
1. 新增 `src/indep_ai/compare_p18.py`（复用 `eval_common.py`）与 `scripts/compare_phase18.py`，新增 `tests/test_phase18_compare.py`（含伪造入库树与落盘复现测试）。
2. 生成 `reports/indep_ai/phase18_cs_paradigm/comparison.{md,json}`（含 4 场全窗/近期/Maker/5 档成本、换手归因、3 日相位敏感性、5 组配对 Bootstrap 与 G2 六项门槛打分）。

### Step 4：Gate 1 全量验收与入库收口
1. 更新 `configs/indep_ai/README.md`、`PROGRESS.md`、`README.md`。
2. 执行全量 Gate 1（确认 0 failed / 0 skipped / 0 warnings，Ruff 活跃代码 0 告警）：
   ```bash
   uv run pytest -q
   uvx ruff check
   ```
3. 确认锁定文件与封存区零触碰后提交入库。
