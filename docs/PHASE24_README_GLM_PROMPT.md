# 给 GLM 的 Phase 24 夜间自治执行指令

研发团队已完成对 Phase 23（`feat/p23-batch2-orthogonal-alpha` @ `3f1b383`）的终审验收，结果 **全部通过**，包括对你 `PHASE23_REGISTER.md` 追加 4 中全部「请研发团队确认」事项的书面放行（批准训练期剥离 `execution_watch`、批准 `batch2_features.py` 文档串改写与全部口径说明）。

本轮（Phase 24）已按 **8 小时夜间无人值守窗口（预计实跑 5.5 ~ 6.5 小时）** 精控工作量：全轮仅有 **1 场轻量单时点 GPU 训练（约 60–90 分钟）**，其余全部是纯 CPU 零重训回放。所有口径已在 `PHASE24_TASK_SPEC.md` 与 `phase24_matrix.yaml` 中事前锁死，**请按顺序一次性自治跑完并推送，无需中途停机等确认**。

---

## 执行红线（任何一步不得突破）

1. **盲测集绝对封存**：`2026-06-01` 起的数据（盲测集与实盘前瞻区）一个字节不读，全部面板物理止于 `2026-05-31 23:00 UTC`。
2. **锁定区 0 改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
3. **AST 隔离防踩坑**：严禁在 `src/indep_ai/` 或 `src/portfolio/` 的任何文件（**含 docstring 与注释！**）中出现 `src.joint` 或 `src.data_ext` 字面量；`TradingRules` 新增任何字段严禁打乱既有测试锁定的旧字段相对位置。
4. **默认关闭、零回归**：所有 Phase 24 新开关缺省关闭，全关时 Phase 9–23 与 Phase 12-A / 12-B 逐位零回归。
5. **不调参**：每场正式实验只跑一次，全部超参数与触发门槛严格照 `PHASE24_TASK_SPEC.md` 与 `phase24_matrix.yaml` 执行。

---

## 逐步自治执行顺序

### Step 0 · 收口 Phase 23 并建分支（~15 分钟）
1. 将 `feat/p23-batch2-orthogonal-alpha`（`3f1b383`）合入 `main` 并推送 `origin/main`。
2. 从最新 `main` 切出新分支 `feat/p24-joint-v2-and-cs-attn`。
3. 落盘 `docs/PHASE24_REGISTER.md`（预登记本轮原件摘要、口径与各轨启动命令，之后每步直接追加，不阻塞开跑）。

### Step 1 · Track 0 工程提速止血（~20 分钟）
1. 在 `src/indep_ai/cost_aware.py` 的 `fit_predict_cost_aware` 中把内部训练/验证回放用的 `rules` 剥离 `execution_watch=False`（`pipeline.py` 最终评估保持 `True`）。
2. 编写并通过 `tests/test_phase24_speedup.py`（断言 `execution_watch=True/False` 下 `fit_predict_cost_aware` 产出逐位相同，且最终 OOS 评估的 `execution_watch_coverage` 完整），小步提交。

### Step 2 · Track 1A 资金级 50/50 内部轧差融合（~40 分钟，纯 CPU）
1. 实现 `src/indep_ai/capital_blend.py`（双腿各 50% 风险预算、独立状态机与波动缩放、开盘同小时内部轧差净额成交、支持 `1,000 U` 离散与 `R0_DEF`，账务恒等式误差 ≤ `1e-12`），写单测验证。
2. 依次运行 `phase24_matrix.yaml` 中 `track1a_capital_blend` 的 6 格（`p24_cap_28_a` / `p24_cap_b2_a` / `p24_cap_b2_d` / `p24_cap_b2_reg_d` / `k1000_u5` / `k1000_u10`），记录结果并判定是否触发 Track 3 条件格 `p24_q_capb2_10_net`，提交。

### Step 3 · Track 1B 横截面注意力 `mlp_cs_attn`（~110 分钟，本轮唯一 GPU 任务）
1. 新建 `src/indep_ai/models_cs_attn.py`：严格按规格书第 3.1 节实现手写确定性 `math` 多头注意力（$28 \to 64 \to \text{MHA}(4\text{h}) \to \text{FFN}(96) \to 5\text{ heads}$，精确 `31,781` 参数，强校验参数量闭式）。
2. 接入 `pipeline.py`（`fold_code_modules` 注册 `models_cs_attn.py`）、`dsr.PHASES` 追加 `("p24_", "阶段二十四")`、`tests/test_phase16_cost_training.py` 追加 `p24_` 登记。
3. 编写并通过 `tests/test_phase24_cs_attn.py`（置换等变 `<1e-5`、跨时刻零泄漏 `0.0`、padding 无关 `0.0`、确定性复现）。
4. 跑正式 GPU 实验 `p24_mlp_cs_attn`（`strict_v2`、28 维、单时点 `utc00` 成本感知、`--workers 3`、`fold_cache: true`，预计 60–80 分钟）；完赛后跑 2 场纯 CPU 零重训衍生对照（`p24_blend_lgbm_csattn` + `p24_blend_csattn_reg_d`），更新 `reports/indep_ai/dsr_audit/` 并提交。
   - **超时保护**：若 `p24_mlp_cs_attn` 跑完前 2 折推算总墙钟超过 2.5 小时（极小概率），立即检查是否存在非预期的逐行循环而非 3D 截面批前向；如修后仍超 3 小时，可在保留已落盘折缓存的前提下暂缓本轨，优先确保 Track 2 / Track 3 / Gate 1 在 8 小时内完整交付。

### Step 4 · Track 2 纯规则 `T3_ASVOL` 外部体制体检（~40 分钟，纯 CPU）
1. 产出只读因果三分位审计 `reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}`。
2. 在 `src/portfolio/` 新增零搜参 `regime_scale_mode` + `regime_targets`（默认关闭，不导入 `src.indep_ai` / `src.joint` / `src.data_ext`，单测断言与 `batch2_features.regime_scale` 最大差 `0.0`）。
3. 跑 `p24_t3_reg_cta` 与 `p24_t3_reg_dir`（纯开发窗 `p23_dev_t3_panels`），判定是否触发 Track 3 条件格 `p24_q_t3reg_regd_10_net`，提交。

### Step 5 · Track 3 联合统一账户 `Q_v2`（~95 分钟，纯 CPU）
1. 升级 `src/joint/quad_pillar.py` 与 `src/joint/quad_pipeline.py`：
   - `AiLeg` 对接 Phase 18–23 规则与组级预测读取（SHA-256 校验）；
   - 新增默认关闭的 `carry.account.internal_netting`（保守公式 $2 Q_{\text{match}} P \min(\bar{r}^+, \bar{r}^-)$，恒等式 ≤ `1e-13`）；
   - 新增默认关闭的 `cost.maker_fill_model: bar_touch_fallback`（`low < open` / `high > open` 严格击穿走 Maker，否则 `close` + Taker 费，披露成交率与滑点）。
2. 同步 `tests/test_phase12a_quad_and_tcn.py`（登记新增模块与 `P24_JOINT_CONFIGS`），编写并通过 `tests/test_phase24_joint_v2.py`。
3. 在纯开发窗（`2023-12 ~ 2026-05`）跑完 6 场必跑联合运行（`p24_q_base_a3`、`p24_q_bl28_06`、`p24_q_regd_06`、`p24_q_regd_10`、`p24_q_regd_10_net`、`p24_q_regd_10_net_mk`）及命中的条件运行，提交。

### Step 6 · 一次性 Gate 1 v4、汇总报告与收尾（~75 分钟）
1. 补齐 `scripts/compare_phase24.py`、全套配置索引（`configs/indep_ai/README.md`、`configs/joint/README.md`、`configs/portfolio/README.md`）与 `tests/test_phase24_compare.py`（入库复现用例务必申请 `production_rule_sources` 夹具！）。
2. **先提交全部代码、测试与配置**，确认工作区彻底干净后，一次性运行 Gate 1 v4（`outputs/_gate1/p24.json`），要求官方范围 0 failed / 0 error / 0 skip、Ruff 仅锁定区 6 条既有 B905。
3. 用正式 Gate 1 记录生成 `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，更新 `docs/PHASE24_REGISTER.md`、`AGENTS.md`、`PROGRESS.md` 并提交。
4. 跑一次全量档测试确认入库复现用例通过，推送 `origin/feat/p24-joint-v2-and-cs-attn`。
