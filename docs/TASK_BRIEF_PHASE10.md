# TASK_BRIEF_PHASE10.md — 阶段十 GLM 施工任务书

**主规范**：`docs/PHASE10_AI_R15_SPEC.md`（原样归位至 `docs/`）  
**基线提交**：`dd8f1803`（`813 passed`）  
**核心原则**：零新数据下载、零搜参、5 个新开关全部默认关闭、阶段九全部 6 场实验与 813 条既有测试零回归、每场正式实验只跑一次、跑完即收工提交推送。

---

## 一、交付物清单

### 1. 文档与配置
- 将 `PHASE10_AI_R15_SPEC.md` 与 `TASK_BRIEF_PHASE10.md` 原样归位到 `docs/`。
- 在 `configs/indep_ai/` 新增 7 份锁定配置（除 `run.name`、`model`、`window.label_mode` 与新增的 5 个映射开关外，与阶段九配置逐键一致）：
  - Group M（`label_mode: absolute` + 5 项映射修复）：
    - `p10_ai_m_b1_ridge.yaml`
    - `p10_ai_m_b2_lgbm.yaml`
    - `p10_ai_m_b3_catboost.yaml`
    - `p10_ai_m_n2_tcn100k.yaml`
  - Group R（`label_mode: cs_residual` + 5 项映射修复）：
    - `p10_ai_r_b2_lgbm.yaml`
    - `p10_ai_r_b3_catboost.yaml`
    - `p10_ai_r_n2_tcn100k.yaml`

### 2. 代码改动（仅限 `src/indep_ai/` 与新脚本，其余分支一行不改）
- `src/indep_ai/dataset.py`：支持 `window.label_mode: absolute | cs_residual`（默认 `absolute`）；`cs_residual` 严格在单时间戳当月 Top-20 有效标签成员内去均值（`|S_t| >= 2`）。
- `src/indep_ai/backtester.py`：支持 4 个默认关闭开关——`signal_mode: raw | cs_demean`、`weight_state_mode: target | mtm`、`net_exposure_cap: float | null`、`portfolio_vol_target_ann: float | null`（含 `portfolio_vol_lookback_days` / `min_days` / `scale_min` / `scale_max`），严格按规格书第 1.5 节顺序执行。
- `src/indep_ai/pipeline.py` & `scripts/run_phase9_indep_ai.py`：支持可选参数 `--reuse-preds <dir>`（严格校验 6 段配置与源快照逐键一致及预测完整性，并在 `summary.json` 登记 `reused_predictions_from`）。
- `src/indep_ai/compare_p10.py` & `scripts/compare_phase10.py`：只读已入库汇总与本地逐日净值，输出 `reports/indep_ai/phase10_ai_r15/comparison.md` & `.json`（含 Group M vs 阶段九、Group R vs Group M、三条预登记裁决、Block Bootstrap 夏普差、与 `T3_ASVOL` / `T3` 的相关性及 50/50 只读诊断）。

### 3. 测试套件（`tests/test_phase10_ai_r15.py`）
必须覆盖并全部通过：
1. **默认关闭零回归**：默认参数下 `dataset.py` 与 `backtester.py` 行为与阶段九逐位一致；阶段九 6 份配置与 813 条原有测试全绿、零修改。
2. **严格因果与未来扰动（误差 = 0）**：
   - `cs_residual` 标签在 3 个截断点篡改未来数据后，截断点之前样本的残差标签误差为 `0`；验证单时间戳均值严格为 `0`。
   - `cs_demean`、`mtm`、`net_exposure_cap`、`portfolio_vol_target_ann` 在 3 个截断点篡改未来数据后，截断点之前的目标权重与权益逐位不变。
3. **4 项映射开关手算单元测试**：
   - `cs_demean` 去均值后单时点预测均值为 0；`|V_t| < 2` 时顺延不发新指令；
   - `net_exposure_cap = 0.20` 仅缩重侧不缩轻侧、不翻转符号、约束后 `|L - S| <= 0.20`；
   - `portfolio_vol_target_ann = 0.15` 仅用截至前一日闭合日收益计算 `s_vol`、不足 15 天取 `1.0`、正确截断 `[0.25, 1.0]`；
   - `mtm` 模式下价格漂移后状态机读入真实盯市权重，且总杠杆缩放后实际目标盯市杠杆 `<= 1.00`；账本恒等式误差 `< 1e-12`。
4. **`--reuse-preds` 校验测试**：配置完全一致时成功复用且与完整重跑结果逐位相同；修改 `label_mode` 或 `model` 任一键时立即报错拒绝。
5. **AST 五分支隔离 & 7 份配置锁定 & 窗口标注测试**：确认 `src/indep_ai/` 隔离未破坏、7 份配置无 `macro`/密钥/绝对路径、正式报告带 P0-05「历史研究对照窗」抬头、冒烟不写 `reports/`。

---

## 二、标准执行顺序（预计总耗时约 1.5 小时）

1. 完成代码、配置与 `tests/test_phase10_ai_r15.py`，先跑通 `uv run pytest -q`、Ruff 零告警与 `--smoke-test`（含 `cs_residual` 与 5 项映射开关全开冒烟）。
2. **Group M 正式运行（约 6 分钟）**：
   - `M_B1` / `M_B2` / `M_B3`（直接跑或 `--reuse-preds outputs/p9_ai_b*` 均可，建议直接跑或核验一致）；
   - `M_N2`：使用 `--reuse-preds outputs/p9_ai_n2_tcn100k`（严格校验配置一致，省去 83 分钟重复 GPU 训练；若本地缺少该目录则完整重跑）。
3. **Group R 正式运行（约 88 分钟）**：
   - `R_B2`（CPU ~1.5 分钟）→ `R_B3`（CPU ~2 分钟）→ `R_N2`（本地 RTX 3060 6GB ~83 分钟）。
4. **横向对比与入库校验**：
   ```bash
   uv run python scripts/compare_phase10.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
   ```
5. **收工前提交与推送**：更新 `AGENTS.md`（登记阶段十 5 个默认关闭开关与 `compare_phase10.py`）、`README.md` 与 `PROGRESS.md`（倒序置顶），核对 `.gitignore`，`git commit` 并 `git push`。

---

## 三、收工汇报必须回答的 4 个问题

1. **映射修复是否治好了 TCN 与树模型？** `M_N2` 相对 `N2`（`-0.76`）净夏普、年化波动、BTC Beta、`max_mtm_leverage` 分别怎么变？`M_B3` 相对 `B3`（`0.64` / `-38.3%`）在 `0.08%` 和 `0.10%` 档的夏普、换手与日线/小时 MDD 分别怎么变？
2. **残差标签（Group R）相对绝对标签（Group M）有没有增量？** `R_B2 / R_B3 / R_N2` 各自相对 `M_B2 / M_B3 / M_N2` 的净夏普差与 90% 区块重采样区间是多少？
3. **预登记有效基线是否成立？** 7 场中有哪几场全部通过「0.08% 夏普 ≥ 0.50、0.10% 夏普 > 0 且日线 MDD ≤ 25%、2/3 种子为正、6 相位全正、波动 ≤ 22%」？
4. **与现役纯规则最优基准 `T3_ASVOL`（`1.26`）的互补性如何？** 最强 AI 模型与 `T3_ASVOL` 的日收益相关系数、`T3_ASVOL` 亏损日/回撤期同期表现，以及 50/50 只读等波动拼合诊断结果是多少？
