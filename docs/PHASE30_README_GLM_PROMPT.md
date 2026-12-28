# Phase 30 执行指令（直接发给 GLM · 15 小时架构优先旗舰版）

请按以下指令自主、完整地执行 **Phase 30（研究纲领 v3.0 架构重构第一弹：外审缺陷清零 + Debt-5 慢入快出 + Debt-4 月度滚动与指数衰减 + Debt-1/2 体制内化 FiLM MLP）**。所有设计依据与锁死常数见随任务附带的四份原件：`RESEARCH_CHARTER_V3.md`、`PHASE30_TASK_SPEC.md`、`phase30_matrix.yaml` 与本指令。

---

## 硬性红线（全程不得违背任何一条）

1. **盲测集绝对封存**：`2026-06-01 ~ 2026-11-30` 与 `2026-12-01+` 前瞻封存区 **100% 零字节读取**；不碰 `src/paper/` 与模拟盘账本，不接触任何密钥。
2. **零新增外部数据源**：依据 `RESEARCH_CHARTER_V3.md`，本轮严格禁止任何外网下载或新数据源接入，全部只读既有本地面板（`outputs/p13a_dev_panels/`、`outputs/p23_dev_t3_panels/`、`outputs/p25_dev_carry_5y_panels/` 与既有 Batch 2 面板）。
3. **锁定区与零回归**：`src/judge/`、`src/paper/`、`data/` 与全部历史已入库报告零改动；所有新开关默认关闭（`None / False`），全关时历史结果逐字节复现；每场正式训练与回测只跑一次、零调参。
4. **GPU 安全与串行纪律**：本机 RTX 3060 6GB，**两场 GPU 训练（Track 2B 的 `p30_mlp_adapt` 与 Track 3 的 `p30_mlp_film_ctx`）必须严格串行**，均使用 `--workers 3` 且打开 `fold_cache: true`；每完成一场立即 `git commit` + `git push` 落盘，防止中途断电/额度中断丢进度。
5. **不自动合并 `main`**：完成后推送分支 `feat/p30-arch-v3-adaptation-exec`，等待研发团队验收。

---

## 执行步骤（Step 0 → Step 5，严格按序推进）

### Step 0：合入 Phase 29 + 纲领与事前登记入库 + 修复外审缺陷 `D01–D03`（预计 ~0.5h）
1. 在干净的 `main` 上以 `--no-ff` 合入已验收的 `origin/feat/p29-cross-market-orthogonal`（`e897bae`），确认合并后工作树与 `e897bae` 逐字节一致。
2. 基于新 `main` 开分支 `feat/p30-arch-v3-adaptation-exec`。
3. 将四份原件逐字入库至 `docs/RESEARCH_CHARTER_V3.md`、`docs/PHASE30_TASK_SPEC.md`、`docs/phase30_matrix.yaml`、`docs/PHASE30_README_GLM_PROMPT.md`；在任何业务代码修改前，落盘事前登记 `docs/PHASE30_REGISTER.md`（第 0 节照录 `PHASE30_TASK_SPEC.md` 第 0 节的 Phase 29 研发团队正式裁定、全部锁定公式/窗口/门槛与工程口径；开工后只允许在文末「追加」）。
4. 同步 `dsr.PHASES`（追加 `("p30_", "阶段三十")`）与 `COST_AWARE_PREFIXES`（追加 `"p30_"`）。
5. **一次性修复外审缺陷 `D01` 与 `D02`**（详见 `PHASE30_TASK_SPEC.md` 第 2.1 节），编写 `tests/test_phase30_defects.py`（含 D01 三指标最小点分属 1/2/3 轮的报告文案测试、D02 上午 `0.2`/下午 `0.8` 合成反例测试 `cross_sectional_std_mean == 0.0` / `temporal_mean_std == 0.3`，且断言旧配置选轮与历史复现逐位不变）。提交并推送。

### Track 0B：Phase 28 2×2 零重训交叉融合结案（预计 ~0.2h CPU）
1. 核对本地 `outputs/` 中 Phase 28 四场源预测（`p28_base_lgbm_p168`、`p28_ms_lgbm_24h`、`p28_ms_mlp_28d_ablation`、`p28_ms_mlp_gate`）的日期/币种/折号/种子组，零重训补跑两格交叉组合：
   - `p30_diag_lgbm28_mlp42_reg_d`
   - `p30_diag_lgbm42_mlp28_reg_d`
   落盘至 `reports/indep_ai/phase30_diag/runs/<id>/`（子目录不进 DSR 池），核验对角线两项（`1.5607` / `1.2826`）一致。提交并推送。

### Track 1：清偿 Debt-5 — 不对称执行状态机「慢入快出」（预计 ~0.4h CPU）
1. 在 `src/indep_ai/backtester.py` 新增两个默认 `None` 的开关：`trading.resize_reduce_fraction` 与 `trading.open_fraction`（与 `phase_budget` 互斥，`_decision_plan` 与 `_phase10_decision` 共用同一纯函数 `_adjust_order_weight`，`CLOSE` / `FLIP` 保持 `1.0`；`counts` 增记 `resize_add` / `resize_reduce`）。
2. 编写 `tests/test_phase30_exec.py`（零回归、加仓慢/减仓快/开仓慢/平仓与反手一步到位、保守订单复核一致性、恒等式误差 ≤ `1e-13`）。
3. 零重训运行四格（`p30_exec_asym_resize_24h`、`p30_exec_sifo_24h`、`p30_exec_asym_resize_mh`、`p30_exec_sifo_mh`），落盘 `reports/indep_ai/phase30_exec/runs/<id>/` 并机械输出 `reports/indep_ai/phase30_exec/trigger.{json,md}`（按 `K_EXEC30`，并用 `assert_gfm_tables` 校验 `.md`）。提交并推送。

### Track 2：清偿 Debt-4 — 非平稳适应架构（月度 63 折 + 540 天指数衰减）（预计 ~1.3h CPU + ~5.4h GPU）
1. 实现默认 `None` 开关 `folds.time_decay_half_life_days`（因果归一化公式见规格书 4.1，拟合段生效、验证段恒为 `1.0`；LightGBM 传 `sample_weight`；`cost_aware.py` 对 `L_pred` 逐行加权且对块交易项 `λ_f f - λ_g g` 乘以块均值权重 `w_chunk_mean`；`fold_cache` 指纹纳入 `time_decay_half_life_days` 与 `test_months / n_folds`）。
2. 编写 `tests/test_phase30_adapt.py`（63 折铺满 `2021-03 ~ 2026-05`、权重严格因果且均值 = 1.0、`half_life=None` 逐位零回归、LGBM 与 cost_aware MLP 冒烟测试）。
3. **Stage 2A（CPU）**：逐一生成并运行三场 LightGBM 配置（`p30_lgbm_m63_eq`、`p30_lgbm_q21_hl540`、`p30_lgbm_m63_hl540`），各只跑一次；按 `phase30_matrix.yaml` 的 `stage2b_selection_rule` 机械选出 `Adapt_mode` 并写入 `reports/indep_ai/phase30_adapt/stage2a_select.json`。提交并推送。
4. **Stage 2B（GPU，`--workers 3` 串行）**：按 `Adapt_mode` 生成并运行 1 场 9.6k 成本感知 MLP `p30_mlp_adapt`（`fold_cache: true`，若 63 折注意耗时护栏按实际新完成折外推，不误杀！）；随后零重训合成 `p30_blend_adapt_r1`（50/50 融合同折日历的 LGBM + MLP）、跑 `p30_adapt_reg_d`（以及若 `K_EXEC30` 24H 过线则加跑 `p30_adapt_exec_reg_d`），机械输出 `reports/indep_ai/phase30_adapt/trigger.{json,md}`（`K_ADAPT30`）。提交并推送。

### Track 3：清偿 Debt-1 / Debt-2 前哨 — `mlp_film_ctx`（10,501 参数，预计 ~2.0h GPU）
1. 新增 `src/indep_ai/models_film_ctx.py`（`model.kind: mlp_film_ctx`，严格闭式 10,501 参数：5 维内生因果市场上下文 `c_t` 仅在拟合段 z-score 截断 ±5、`cs_alpha[96]` 全零初始化、`film: Linear(5 -> 128)` 全零初始化、`0.5 * tanh(...)` 有界调制），按既有 `cs_attn` 的 `section_ids` 路径接入 `cost_aware.py`（**完整支持 6 相位训练与 `select_by_trade: true`**！），在 `summary.json` 记录 `film_ctx` 诊断统计。
2. 编写 `tests/test_phase30_film_ctx.py`（精确参数量 `10,501` 断言、零初始化与 `MlpMultitask` 输出差 `< 1e-6`、截面内行置换与跨批不变性、`c_t` 严格因果无未来泄漏、cost_aware 6 相位冒烟测试）。
3. **GPU 串行运行（`--workers 3`，`fold_cache: true`）**：运行 `p30_mlp_film_ctx`（21 折 × 9 种子）；随后零重训与 `p23_lgbm_base_v2` 合成 `p30_blend_film_raw`（无外部体制），并运行 `p30_blend_film_d_only`（有路径 D、无 `R0_DEF`）与 `p30_blend_film_reg_d`（路径 D + `R0_DEF`），机械输出 `reports/indep_ai/phase30_film/trigger.{json,md}`（`K_FILM30`）。提交并推送。

### Track 4：以 `Q_v3` 为基准的条件双窗联合大考 `Q_v4` + 容量审计 + 横向对比（预计 ~0.8h CPU）
1. 编写 `src/joint/compare_p30.py` 与 `scripts/run_phase30_track4.py` / `scripts/compare_phase30.py`：
   - 机械读取三份 `trigger.json`（并与重算逐项核对），严格按 `phase30_matrix.yaml` 条件生成并串行运行被触发的 Classic `Q_v4` 场次（基于 `Q_v3 = p29_q3_barbell` 的规则杠铃开关 `cta_inverse_r_scale: true, oi_dvol_gate_min_pct: 0.33`；未触发绝不补跑；若联合层需要透传 AI 腿的新执行开关 `open_fraction / resize_reduce_fraction`，按默认关闭接线并写零回归单测）；
   - 重生成 DSR 历史体检（含 `p30_` 4–5 场新训练运行，不含子目录格）；
   - 横向对比报告 `reports/joint/phase30_arch_v3_adaptation_exec/comparison.{md,json}` **强制置顶呈现《研究纲领 v3.0》四大物理行为体检表**：① M1/M2/M3 老化斜率表、② 五大历史反转拐点收益表、③ 全 6 UTC 时点中位/最差稳健表（配 3 集成组 RankIC）、④ `mlp_film_ctx` 内部表征分化与跨家族相关矩阵，其后接 P28 2×2 归因、Track 1–4 门禁、配对 Bootstrap、容量审计与封存零越界核验。
2. 编写 `tests/test_phase30_compare.py`（登记核对、真值表、物理体检口径、联合冒烟、GFM 表格质量 `assert_gfm_tables` 对所有 Phase 30 `.md` 逐表断言、落盘复现用例），并同步模块锁与配置 README 索引。提交代码最终版本并推送。

### Step 5：Gate 1 v4 游离检出 + 正式报告 + 全量测试 + 收口文档（预计 ~1.4h CPU）
1. **Ruff 清零**（除锁定区 `src/judge/` 既有 6 条 B905 外零告警），在最终代码提交的**游离 HEAD 干净检出**上实际跑出 `outputs/_gate1/p30.json`（格式 v4，`0 failed / 0 error / 0 skipped`，必测范围含 `tests/test_phase30_*.py`）。
2. 用该 `outputs/_gate1/p30.json` 在同一次构建里生成正式 `comparison.{md,json}` 与 `capacity_audit.{md,json}`，**通读确认无任何 GFM 断表、口径错标或数字出入**（若发现呈现问题须改代码、作废旧记录并重跑 Gate 1 v4，绝不带病交付），提交并推送。
3. 在最终报告提交的游离检出上跑通**全量档测试**（含全部 historical 复现用例），记录通过数、跳过数与耗时。
4. 更新 `docs/PHASE30_REGISTER.md` 文末追加、`AGENTS.md` 阶段三十段落与 `PROGRESS.md`（里程碑表格行 + 收工记录，RankIC 按 D03 明确标清 3 集成组中位，且列出留待研发团队裁定的工程口径），提交并推送 `feat/p30-arch-v3-adaptation-exec`（**不合并 `main`**），汇报收工。
