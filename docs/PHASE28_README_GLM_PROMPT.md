# 给 GLM 的 Phase 28 15 小时旗舰自治执行指令（v1.0）

研发团队已完成对 Phase 27（`feat/p27-slow-scale-and-horizon` @ `f647218`）的终审验收，结果 **全票通过**（一次性游离 HEAD Gate 1 v4 干净通过、执行墙钟精准贴合规划），并对你 `PHASE27_REGISTER.md` 全部待确认事项作出正式书面裁定：
1. 批准将 `feat/p27-slow-scale-and-horizon`（`f647218`）合入 `main`；
2. 全部认可 `K27-1 ~ K27-15`（含追加 1 分块续跑月份退役修复、`IDLE_COUNT_KEYS` 计数口径与 `quad_p27.py` 拆解）；
3. 确认周期定律里 168H RankIC 的差异系单组中位（`0.1464`）与三组中位（`0.1475`）之别，以三组中位重算为准；
4. 认可 `dsr.scan_dev_runs` 保持只扫 `reports/indep_ai/` 一级目录的既有口径，并认可联合层 `data.source` 保持现有落盘顺序、报告渲染相对路径。

本轮（Phase 28 · **15 小时旗舰预算，实际规划墙钟 ~11.6 小时，留足 ~3.4 小时安全缓冲**）全面打通「**零重训信号层大小周期融合**」+「**14 维 14d/30d/60d 跨尺度长周期特征**」+「**适度扩容 ~55k 参数原生多尺度多头网络 `mlp_multiscale`**」（含完整 3 场 GPU 严格消融矩阵 + 跨家族异构融合 + 双窗 `Q_v3` 大考）。**每完一轨及每完 1 场 GPU 训练立即提交并 push 到 `origin/feat/p28-multiscale-native`**。所有口径已在 `PHASE28_TASK_SPEC.md` 与 `phase28_matrix.yaml` 事前锁死，**请全程自治跑完，无需中途停机等确认**。

---

## 执行红线与防踩坑铁律

1. **封存与锁定区零越界**：绝不读 `2026-06-01+` 一个字节；锁定目录（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）**0 改动**；`src/indep_ai/`、`src/carry/`、`src/portfolio/`、`src/stat_arb/` 严禁出现 `src.joint` 或 `src.data_ext` 字面量（含 docstring / 注释）。
2. **多周期零泄漏红线**：`mlp_multiscale` 同时监督 `[24H, 72H, 168H]` 三个周期头，**必须**将 `folds.purge_hours` 设为 `168` 并在 `train_schedule.label_reach` 中纳入多周期最大跨度 `168h`（确保 `fit` 样本 `t + 168h < val_start`、`val` 样本 `t + 168h < test_start`），且由单测强断言改动未来 K 线影响严格为 `0.0`！
3. **内存、GPU 与 Gate 1 护栏**：
   - GPU 三场训练严格串行（训练期间显卡不并行跑别的任务），`--workers 3`、`fold_cache: true`，单场进度守卫上限设为 **`3.0` 小时**（新完成标记 ≥ `18` 个时外推），每完 1 场立刻提交并 push；
   - Track 4 联合运行**严格串行**（最多 1 联合进程，Classic `spot_collateral_ratio: 0.0`）；
   - 新增入库复现用例**全部直接写标准 `@pytest.mark.historical` 装饰器** + `production_rule_sources` 夹具，在**游离 HEAD 干净检出**上一次性通过 Gate 1 v4 与全量套。

---

## 逐步自治执行顺序（每步提交 + 推送远端）

### Step 0 · 合入 Phase 27 并建分支（~10 分钟）
1. 将 `feat/p27-slow-scale-and-horizon`（`f647218`）以 `--no-ff` 合入 `main` 并推送 `origin/main`。
2. 从最新 `main` 切出 `feat/p28-multiscale-native`，落盘 `docs/PHASE28_REGISTER.md`（登记规格书 v1.0、参数矩阵与 Phase 27 研发裁定），同步 `p28_` 至 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`，提交并 push。

### Step 1 · Track 1 零重训信号层大小周期结合（纯 CPU，~55 分钟）
1. 实现 `src/indep_ai/multi_horizon.py`（`weighted` 单时点截面标准化融合并乘回 24H 截面标准差 + `macro_gate` 非对称大周期方向门控只拦新开/反手不拦平仓）与 `scripts/run_phase28_mh_blend.py`，对 `weighted` 候选一并落盘标准组级预测到 `outputs/<id>/`。编写并通过 `tests/test_phase28_mh.py`（主键严格对齐、零未来泄漏 `0.0`、量纲守恒、全关零回归）。
2. 跑完 Track 1 全部 **6 个零重训大小周期结合方案**（`p28_mh_24_168_eq`、`p28_mh_24_168_7030`、`p28_mh_24_168_336`、`p28_mh_24_gate168`、`p28_mh_24_gate336`、`p28_mh_24_168_z100`，全部套 `D + R0_DEF`，5 档成本 × 6 相位），提交并 push。

### Step 2 · Track 2 14 维跨尺度长周期特征 + 4 场纯 CPU LightGBM（纯 CPU，~75 分钟）
1. 实现 `src/indep_ai/multiscale_features.py`（严格因果 14 维 `14d/30d/60d` 特征，只读 `world.dense`、`window.multiscale_features: false` 默认关闭，`"multiscale"` 追加至 `BLEND_IGNORED_PREFIXES`，零改动 `dataset.py`）；编写并通过零泄漏 `0.0` 与全关逐字节零回归单测。
2. 跑完 4 场纯 CPU LightGBM（21 折 × 9 种子，各 ~14m，均配 `purge_hours: 168`）：`p28_base_lgbm_p168`、`p28_ms_lgbm_24h`、`p28_ms_lgbm_24h_pm`、`p28_ms_lgbm_168h`，提交并 push。

### Step 3 · Track 3 适度扩容（~55k）原生多尺度多头网络 `mlp_multiscale`（GPU ~5.75h + CPU ~1.25h）
1. 实现 `src/indep_ai/models_multiscale.py`（Pre-LN 瓶颈残差主干 `160 → Res(96) → 96`、`head_ret [24,72,168]` + `head_risk [4]`、`head_24h` vs `scale_gate` 凸门控、闭式参数量断言 `55,143 / 55,434 / 53,194`），接入 `cost_aware.py`、`train_schedule.py`（`label_reach` 纳入 `168h`！）与 `pipeline.py`（记录 `scale_gate` 样本外平均门控权重 `[g24, g72, g168]`）。编写并通过 `tests/test_phase28_multiscale.py`（参数量闭式、零未来泄漏 `0.0`、`scale_gate` 凸性与梯度流通、全关零回归）。提交并 push。
2. 依次串行跑 3 场单时点 `utc00` GPU 训练（各 `--workers 3`, `fold_cache: true`, 进度守卫 `3.0h`，**每完 1 场立即提交并 push**）：
   - GPU 场 1：`p28_ms_mlp_24h`（42d, `55,143`, `head_24h`，~115m）；
   - GPU 场 2：`p28_ms_mlp_gate`（42d, `55,434`, `scale_gate`，~115m）；
   - GPU 场 3：`p28_ms_mlp_28d_ablation`（28d, `53,194`, `scale_gate`，~115m）。
3. 跑完 3 场跨家族 50/50 融合（`p28_ms_blend_24h`、`p28_ms_blend_gate`、`p28_ms_blend_28d_ablation`）与 3 个 `D + R0_DEF` 格（`p28_ms_blend_24h_reg_d`、`p28_ms_blend_gate_reg_d`、`p28_ms_blend_28d_reg_d`）。
4. 对 Track 1 / 2 / 3 全部候选统一按 `K_AI28`（主替换）与 `K_AI28_AUX`（正交并行）写出 `reports/indep_ai/phase28_multiscale/trigger.json`，更新 `dsr_audit`，提交并 push。

### Step 4 · Track 4 双窗 `Q_v3` 联合大考与容量审计（纯 CPU，~75 分钟，严格串行）
1. 严格按 `trigger.json` 机械结果串行跑命中的 Classic（`spot_collateral_ratio: 0.0`）联合运行：`p28_q3_mh_replace` / `p28_q3_ms_replace` / `p28_q3_ms_aux`、`p28_q3_best_mk`（1H 触价 Maker）与 `p28_q3_best_5y`（完整 5 年 1,918 天 + 触价 Maker，含 519 / LUNA / FTX 崩盘切片）。
2. 对晋级 `Q_v3`（五条门禁全过；否则回落 `p24_q_regd_10_net`）输出 `reports/joint/phase28_multiscale_native/capacity_audit.{md,json}`，提交并 push。

### Step 5 · 全景横向对比、锁同步与一次性游离 HEAD Gate 1 v4（~85 分钟）
1. 实现 `src/joint/compare_p28.py` + `scripts/compare_phase28.py` + `tests/test_phase28_compare.py`（直接写 `@pytest.mark.historical` + `production_rule_sources` 夹具），同步 `JOINT_MODULES` / `P28_JOINT_CONFIGS` 与全部 `configs/*/README.md`。
2. **先提交全部代码、配置与测试**，切换到 **游离 HEAD 干净检出**，一次性跑 Gate 1 v4（`outputs/_gate1/p28.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）。
3. 用正式 Gate 1 记录生成 `reports/joint/phase28_multiscale_native/comparison.{md,json}`（含四组配对 Bootstrap 消融对照、`scale_gate` 权重分布与最新 `dsr_audit`），在游离 HEAD 上跑全量档测试确认全部通过，补完 `docs/PHASE28_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p28-multiscale-native`。
