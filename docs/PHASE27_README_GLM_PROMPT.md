# 给 GLM 的 Phase 27 8 小时精准破局自治执行指令（v1.0）

研发团队已完成对 Phase 26（`feat/p26-slow-statarb-carry` @ `fea659b`）的终审验收，结果 **全票通过**，并对你 `PHASE26_REGISTER.md` 全部待确认事项作出正式书面裁定：
1. 批准将 `feat/p26-slow-statarb-carry`（`fea659b`）合入 `main`；
2. 全部认可 `K26-1 ~ K26-16`（含 `K26-5` 多进程进度外推修正、`K26-12` 按矩阵在 `p26_q_v2_5y` 开触价 Maker）；
3. 正式批准 **`K26-17`**（轧差恒等式上限 `NETTING_TOL × max(1, hours / 21912) × max(1, end_equity / 3)`，近期窗不变、零盈亏影响）；
4. 确认追加 7 的 `book_check`：Phase 26 规格书引用近期 `0.15%` 为 `2.05` 确为我方进位笔误（基线真实重算 `2.0407`），不改 Phase 26 结论；Phase 27 门禁已严格对齐真实重算值（`2.041` / `2.375`）。

本轮（Phase 27 · **8 小时预算，实际规划墙钟 ~5.9 小时，留足 ~2.1 小时安全缓冲**）直击 Phase 26 挖出的两座金矿（168H 量纲修复 + 336H 周期探顶、无挤出机会型 Carry 10%）并冲击双周期 AI `Q_v3`。**每完一轨立即提交并 push 到 `origin/feat/p27-slow-scale-and-horizon`**。所有口径已在 `PHASE27_TASK_SPEC.md` 与 `phase27_matrix.yaml` 中事前锁死，**请全程自治跑完，无需中途停机等确认**。

---

## 执行红线与防踩坑铁律

1. **封存与锁定区零越界**：绝不读 `2026-06-01+` 一个字节；锁定目录（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）**0 改动**；`src/indep_ai/`、`src/carry/`、`src/portfolio/`、`src/stat_arb/` 严禁出现 `src.joint` 或 `src.data_ext` 字面量（含 docstring / 注释）。
2. **Gate 1 静态清单一次性通过（吸取 P26 教训！）**：新增全部入库复现用例**务必直接写标准装饰器 `@pytest.mark.historical`**（严禁用自定义包装函数！）并申请 `production_rule_sources` 夹具，在**游离 HEAD 干净检出**上一次性跑通 Gate 1 v4 与全量套。
3. **内存与 GPU 护栏**：所有 Track 3 / Track 4 联合运行**一律串行**（最多 1 联合进程，彻底杜绝 64 GB OOM）；GPU 守卫采用修正后的进度公式（新完成标记 ≥ `18` 个时，`墙钟 × (189 − 启动前已缓存) / 新完成 > 2.5h` 才止损），训练期间显卡不并行跑别的任务。
4. **严格零回归与 Classic 主晋级公平**：全部新开关（`pred_ema_halflife_days`、`idle_*`、`spot_collateral_ratio`）默认关闭/0.0，全关逐字节复现历史结果；`spot_collateral_ratio: 0.75` **只允许**用于只读参考 `p27_q3_carry_pm75_ro`，所有主 `Q_v3` 竞争必须严格 `spot_collateral_ratio: 0.0`。

---

## 逐步自治执行顺序（每步提交 + 推送远端）

### Step 0 · 合入 Phase 26 并建分支（~10 分钟）
1. 将 `feat/p26-slow-statarb-carry`（`fea659b`）合入 `main` 并推送 `origin/main`。
2. 从最新 `main` 切出 `feat/p27-slow-scale-and-horizon`，落盘 `docs/PHASE27_REGISTER.md`（登记规格书 v1.0、参数矩阵与 Phase 26 研发裁定），同步 `p27_` 至 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`，提交并 push。

### Step 1 · Track 1 零重训量纲修复：8 格释放 `168H / 72H` 慢周期（纯 CPU，~40 分钟）
1. 在 `src/indep_ai/backtester.py`（及 `AiLeg`、`TradingRules`）新增默认关闭开关 `trading.pred_ema_halflife_days`（逐币严格因果 EMA，$\alpha = 1 - 2^{-\Delta d / H}$，缺席 > 7 天重置，EMA 在 `cs_demean / cs_zscore` 之前）；写并跑通 `tests/test_phase27_slow_scale.py`（零未来泄漏 `0.0`、全关逐字节零回归、`AiLeg` 与独立 AI 线逐位一致）。
2. 在 `src/indep_ai/cells.py` 新增 `Cell27` 与 `scripts/run_phase27_cells.py`（支持覆写 `signal_mode` / `entry_thresh` / `exit_thresh` / `pred_ema_halflife_days` / `resize_fraction` / `regime_scale_mode`）。
3. 跑完 Track 1 全部 **8 个零重训量纲修复格**（复用已落盘 `outputs/p26_h168_blend_28`、`outputs/p26_h168_lgbm_pm`、`outputs/p26_h72_blend_28`），提交并 push。

### Step 2 · Track 2 量纲对齐 `168H` MLP + `336H` 周期探顶（GPU ~2.65 小时 + CPU ~50 分钟）
1. 先跑 2 场 `336H` 纯 CPU LightGBM（`p27_h336_lgbm_28`、`p27_h336_lgbm_pm`，`hold: 336 / clip: 0.60 / purge: 336 / entry: 0.0075 / exit: 0.0015`，各 ~10m），提交并 push。
2. 依次跑 2 场单时点 `utc00` GPU 成本感知 MLP（各 `--workers 3`, `fold_cache: true`, 带修正版 2.5h 进度守卫）：
   - `p27_h168_mlp_scaled`（`entry: 0.0053 / exit: 0.0011 / surrogate_tau: 0.0011`，~80m GPU）；
   - `p27_h336_mlp_28`（`hold: 336 / clip: 0.60 / purge: 336 / entry: 0.0075 / exit: 0.0015 / surrogate_tau: 0.0015`，~80m GPU）。
3. 跑 2 场零重训融合（`p27_h168_blend_scaled` = `p26_h168_lgbm_28 + p27_h168_mlp_scaled`、`p27_h336_blend_28` = `p27_h336_lgbm_28 + p27_h336_mlp_28`）与 4 个 Track 2 零重训格（`p27_h168_blend_scaled_reg_d`、`p27_h168_blend_scaled_ema3`、`p27_h336_blend_reg_d`、`p27_h336_blend_z100_d`）。
4. 对 Track 1 + Track 2 共 18 个候选统一按 `K_SLOW27` 写出 `reports/indep_ai/phase27_slow/trigger.json`，更新 `dsr_audit`，提交并 push。

### Step 3 · Track 3 闲置保证金机会型 Carry 10% + 统一保证金只读参考（纯 CPU，~45 分钟）
1. 在 `src/carry/backtester.py` 新增默认全 `None` 的机会型副档键（`idle_entry_ann_fund / idle_exit_ann_fund_7d / idle_max_perp_leverage / idle_max_spot_weight`，依赖账户协议 `current_perp_leverage()`，仅在开盘前已持永续杠杆 ≤ `1.00` 且现货占用 < `27%` 时放行 `10%–15%` 机会型开仓）；在 `src/joint/quad_pillar.py` 新增默认 `0.0` 的 `spot_collateral_ratio`。编写并通过 `tests/test_phase27_carry_idle.py`（全关零回归、高杠杆时拦截机会型开仓、低杠杆时放行、账务恒等式检验）。
2. 串行跑 3 场联合运行：`p27_q3_carry_idle`（近期 913d，Classic）、`p27_q3_carry_idle_5y`（5 年 1,918d，Classic + 触价 Maker）、`p27_q3_carry_pm75_ro`（近期 913d，`spot_collateral_ratio: 0.75`，标明只读参考）。按 `K_CARRY_IDLE` 写出 `reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json`，提交并 push。

### Step 4 · Track 4 双周期异构 AI `Q_v3` 双窗联合大考与容量审计（纯 CPU，~60 分钟）
1. 按 `K_SLOW27` 与 `K_CARRY_IDLE` 机械触发结果**串行**跑命中的 `p27_q3_dual_ai_05`（`1.00× + 0.50×`）、`p27_q3_dual_ai_075`（`0.75× + 0.50×`）、`p27_q3_full`（若双过线）、`p27_q3_best_mk`（触价 Maker）与 `p27_q3_best_5y`（完整 5 年 + 触价 Maker；若胜出者恰是 `p27_q3_carry_idle` 则直接复用 `p27_q3_carry_idle_5y`）。
2. 对晋级 `Q_v3`（没有则回落 `p24_q_regd_10_net`）输出 `reports/joint/phase27_slow_scale_and_horizon/capacity_audit.{md,json}`，提交并 push。

### Step 5 · 横向对比、同步锁与一次性游离 HEAD Gate 1 v4（~70 分钟）
1. 实现 `src/joint/compare_p27.py` + `scripts/compare_phase27.py` + `tests/test_phase27_compare.py`（直接写 `@pytest.mark.historical` + `production_rule_sources` 夹具），同步 `JOINT_MODULES` / `P27_JOINT_CONFIGS` 与全部 `configs/*/README.md`。
2. **先提交全部代码、配置与测试**，切换到 **游离 HEAD 干净检出**，一次性跑 Gate 1 v4（`outputs/_gate1/p27.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）。
3. 用正式 Gate 1 记录生成 `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}`（含 4H → 336H 周期定律总表、配对 Bootstrap 与 `dsr_audit`），在游离 HEAD 上跑全量档测试确认全部通过，补完 `docs/PHASE27_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p27-slow-scale-and-horizon`。
