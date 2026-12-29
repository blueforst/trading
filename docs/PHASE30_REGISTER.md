# Phase 30 事前登记：《研究纲领 v3.0》架构重构第一弹——外审缺陷清零、Debt-5 慢入快出、Debt-4 月度滚动与指数衰减、Debt-1 / 2 前哨 FiLM MLP

> 登记时间：2026-12-28（开工前，先于任何业务代码、训练与回放）｜基线提交：`fd5bf35`
> （`main`，Phase 29 `feat/p29-cross-market-orthogonal` @ `e897bae` 的 `--no-ff` 合并提交；合并前 `main`、`origin/main` 与合并基都是
> `c5d833a`，合并提交的树与 `e897bae` 逐字节相同）｜分支：`feat/p30-arch-v3-adaptation-exec`。
> 设计依据：研发团队随任务下达的《RESEARCH_CHARTER_V3.md》（研究纲领 v3.0，原件入库为 `docs/RESEARCH_CHARTER_V3.md`）、《Phase 30 任务规格书》
> （v1.0 · 15 小时架构优先旗舰版，原件入库为 `docs/PHASE30_TASK_SPEC.md`）、事前登记的实验矩阵 `phase30_matrix.yaml`（原件入库为
> `docs/phase30_matrix.yaml`，版本 `1.0-15h-arch-v3`）与执行指令 `PHASE30_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE30_README_GLM_PROMPT.md`；四份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、过线判据与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务包引用数字对入库汇总的核对、四个 Phase 28 预测源与各预测源目录的存在性核对、既有实现的阅读
> ——回测器的路径 D、成本感知训练的时间块路径、折缓存指纹、格运行器——以及本机状态检查），没有训练、没有回放、没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-28）

- **合并**：按执行指令 Step 0 第 1 条把 `feat/p29-cross-market-orthogonal`（`e897bae`，研发团队验收通过）以 `--no-ff` 合入 `main`，
  合并提交 `fd5bf35`（合并后断言 `HEAD^{tree}` 与 `e897bae^{tree}` 相同：`58ec54db…`），推送 `origin/main`（`origin/main = fd5bf35`）；
  合并提交的树与 Phase 29 收工提交逐字节相同，不另跑合并后的全量档。随后从 `fd5bf35` 切出 `feat/p30-arch-v3-adaptation-exec`。
- **工作副本**：本轮直接在主检出 `E:\E_workspace\trading` 上工作，不另建 worktree（理由同阶段二十五 ~ 二十九登记）。开工时 `ListSessions` 里
  只有本会话在活动，没有在跑的 python 进程。每次长任务（测试档、正式实验）前后记录 `HEAD` 与工作树状态作校验。
- **登记之前的只读核对**（任务包第 0 节、第 1 节与矩阵 `incumbent_references` 引用的数字对入库文件逐项核对；0.08% 档净夏普均为跨集成组
  中位数；脚本 `E:\E_workspace\_scratch\p30\verify_refs.py`，只读）：
  - `p29_q3_barbell`（`reports/joint/p29_q3_barbell/summary.json`，近期窗 `2023-12-01 ~ 2026-05-31`，913 天）：`gate_3.median_sharpe = 2.4431`、
    `median_max_drawdown = -0.1157`；中位集成组 `g3` 自己的年化 `43.37%`、卡玛 `4.147`、总收益 `+146.22%`；0.15% 档跨组中位 `2.2354`。
    矩阵 `sharpe_08 2.4431 / ann_return_08 0.4337 / max_drawdown_08 -0.1157 / calmar_08 3.747 / sharpe_15 2.2354` 逐项一致（卡玛 `3.747` 是
    `0.4337 / 0.1157` 的商）。`p29_q3_best_mk` 的触价回退 Maker 档跨组中位 `2.5170`（一致）。`p29_q3_best_5y`（1,918 天）：
    `gate_3.median_sharpe = 2.0910`、中位组 `g2` 总收益 `+444.95%`、`median_max_drawdown = -0.1267`（一致）；早期段 `1.5866` / 近期段 `2.6025` /
    最低保证金率 `0.3763` / 降杠杆 `3` 次 / 容量上限 `668,758 U` 与阶段二十九横向对比报告相同（本轮未改写）。
  - `REGIME_D`（`reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json`）：`0.08%` 档 `g1 / g2 / g3 = 1.4835 /
    1.6655 / 1.6438`，中位 `1.6438`、极差 `0.182`；`0.15%` 档 `1.4624`（矩阵引用 `1.4618`，差 `0.0006`，见口径 K30-1）；年化单边换手 `55.7×`。
  - `p28_mh_24_168_7030`（`reports/indep_ai/phase28_mh/runs/p28_mh_24_168_7030/summary.json`）：`1.6806 / 1.7081 / 1.7594`，中位 `1.7081`、极差
    `0.079`；`0.15%` 档 `1.5317`；换手 `52.0×`。
  - `p23_blend_base_v2_r1`（`BL_28_R1`）：`0.08%` 档中位 `1.5524`（`1.5524 / 1.4977 / 1.6141`）；`p23_lgbm_base_v2`：中位 `1.2479`、极差 `0.361`；
    `p23_mlp_base_v2`：中位 `1.2441`、极差 `0.099`。
  - Phase 28 的 2×2 对角线：`p28_ms_blend_28d_reg_d`（`reports/indep_ai/phase28_multiscale/runs/…`）`0.08%` 档中位 `1.5607`；
    `p28_ms_blend_gate_reg_d` `1.2826`。矩阵 `diagonal_checks` 逐项一致。
  - 四个 Phase 28 预测源 `outputs/{p28_base_lgbm_p168, p28_ms_lgbm_24h, p28_ms_mlp_28d_ablation, p28_ms_mlp_gate}/predictions_g{1,2,3}.parquet`
    都在；`outputs/{p23_blend_base_v2_r1, p28_mh_24_168_7030, p23_lgbm_base_v2, p23_mlp_base_v2}/` 同样齐全；`reports/portfolio/p23_ref_t3_dev/` 在。
    四个源的 `folds.purge_hours` 都是 168、`window.hold_hours` 都是 24（`p168` 指隔离带），所以 Track 0B 的两个交叉融合走既有
    `--blend-preds` 闸（面板 / 币池 / 切分 / 窗口 / 种子逐键一致；模型、Batch 2 / 3 特征组与跨尺度特征按既有口径允许不同）不需要任何例外。
  - **六时点与季度内老化的统计口径**（任务包没有写出算式；工程侧从矩阵引用值反推、并用入库日收益逐位复现，见口径 K30-1）：
    `six_phase_median_08` = 六个相位各自「三个集成组净夏普的中位数」这六个数的中位数；`six_phase_min_08` = 同一组六个数的最小值；
    `m1_m2_m3_sharpe` = 三个集成组的日收益先逐日平均成一条序列、再在自然月桶 `M1 ∈ {3, 6, 9, 12}` / `M2 ∈ {4, 7, 10, 1}` /
    `M3 ∈ {5, 8, 11, 2}` 上算年化夏普（样本标准差、`√365`）。复现值：`REGIME_D` `1.1760 / 0.9589` 与 `2.3759 / 1.5028 / 1.1999`；
    `p28_mh_24_168_7030` `1.2952 / 1.0129` 与 `2.8440 / 1.6531 / 1.0044`；`p23_lgbm_base_v2` `1.1825` 与 `1.7365 / 1.1465 / 0.7411`
    （规格书 4.2 节引用 `1.183` 与 `1.736 → 0.741`）；`p23_mlp_base_v2` `1.1904`（矩阵引用 `1.191`，差 `0.0006`）。

### 0.2 研发团队对 Phase 29 的验收与裁定（规格书第 0 节，照录）

1. **晋级 `Q_v3`**：`p29_q3_barbell` / `p29_q3_best_5y`（`T3_ASVOL` + `cta_inverse_r_scale: true` + `oi_dvol_gate_min_pct: 0.33` + `1.00× REGIME_D` +
   跨支柱内部轧差 + 全永续保证金警戒）五条门禁 5 / 5 全过，正式晋级为开发池现役联合统一账户总冠军 **`Q_v3`**（近期 913 天 0.08% `2.4431` /
   年化 `43.37%` / 回撤 `-11.57%` / 0.15% `2.2354` / 触价 Maker `2.5170`；5 年 1,918 天 0.08% `2.0910` / 累计 `+444.95%` / 回撤 `-12.67%` /
   早期 `1.5866` / 近期 `2.6025`；容量上限 `668,758 U`）。三个杠铃开关在代码中继续保持默认关闭。
2. **核准口径 `K29-1 ~ K29-46`**：全部工程口径与 `4cd2e4a` 提交说明笔误勘误核准；保留 `assert_gfm_tables` 与旧 `assert_tables_well_formed` 共存。
3. **永久封顶外部数据源**：Track 2（`src/macro_timing/` `0 / 4`）、Track 4A（`R1_B3` 与 `p29_lgbm_b3_24h` `0 / 3`）及 `tradfi_guard` 归档不留用；
   依据 `RESEARCH_CHARTER_V3.md` 不再立项 Batch 4。
4. **外审缺陷 `D01–D03` 裁定**：`PHASE28_MULTISCALE_DEFECTS.md` 核验全部属实（不影响历史预测或账本），正式纳入本轮 Step 0 / Track 0B 清零。

## 1. 背景与基线事实

- **纲领**：《研究纲领 v3.0》自本轮起强制执行——架构合理性第一、回测只作证伪仪；外部数据源扩张在 Batch 3 封顶（本轮零外网下载、零新数据源，
  只读既有本地面板 `outputs/p13a_dev_panels/` 等）；封存盲测集与实盘前瞻区零字节读取；新开关默认关闭、关闭时历史逐字节零回归；Gate 1 v4
  游离 HEAD 干净检出验收。
- **五项架构债**（纲领第二节）：Debt-1 模型盲 + 外层慢水龙头、Debt-2 单币孤岛打分、Debt-3 拍扁的手工切片与写死 `70/30`、Debt-4 90 天静态
  冻结 + 无限等权扩展窗、Debt-5 对称半步调仓。本轮清偿 Debt-4 / Debt-5，并以 `mlp_film_ctx` 做 Debt-1 / Debt-2 的前哨；Debt-3 留作 Phase 31。
- **现役参照**：独立 AI 线 24H `REGIME_D`（`p23_blend_best_regime_d`：`1.6438 / 0.15% 1.4618 / 六时点中位 1.176 / 最差 0.959 / M1 → M3
  2.376 → 1.200`）；多周期 `p28_mh_24_168_7030`（`1.7081 / 1.5317 / 1.295 / 1.013 / 2.844 → 1.004`）；两条单腿 `p23_lgbm_base_v2` /
  `p23_mlp_base_v2` 与裸融合 `p23_blend_base_v2_r1`（`1.552`）；纯规则相关性参照 `p23_ref_t3_dev`；联合账户 `Q_v3`（0.1 节的数字）。
- **既有实现的对齐**（规格书 3.1 节「先精确对齐」）：路径 D（`trading.resize_fraction`）只作用于同向 `RESIZE`（状态机给出的 `resize` 与出了
  防抖死区的 `hold` / `kept` 都记 `resize`），加仓与减仓对称缩放；`open` / `close`（`exit`）/ `flip`（`reverse`）一步到位；B 路径
  （`phase_budget`）与 D 互斥。成本感知 MLP 的训练损失在 20 天时间块上「一块一步」，交易项 `λ_f f − λ_g g` 由可导账本逐块精确回放。

## 2. 红线与铁律

1. **封存**：`2026-06-01 ~ 2026-11-30` 盲测集与 `2026-12-01+` 前瞻封存区 100% 零字节读取；所有新 JSON 的最晚日期 `≤ 2026-05-31`；不碰 `src/paper/`
   与模拟盘账本，不接触任何密钥。
2. **零新增外部数据源**：不下载、不接入；只读既有本地面板。
3. **锁定区与零回归**：`src/judge/`、`src/paper/`、`data/` 与全部历史已入库报告零改动；全部新开关默认关闭（`None / False`），关闭时历史结果逐字节复现。
4. **只跑一次、零调参**：每场正式训练与回测只跑一次；全部常数只来自本登记；条件触发的运行不触发绝不补跑。
5. **GPU 串行纪律**：RTX 3060 6 GB；`p30_mlp_adapt` 与 `p30_mlp_film_ctx` 两场 GPU 训练严格串行，均 `--workers 3` 且 `fold_cache: true`；每完成一场
   立即提交并推送。
6. **单层单变量**：每项对照只改一层（纲领第四节第 1 条）；物理行为体检先于绩效（第 3 条）；参数克制（第 4 条，`mlp_film_ctx` 恰 `10,501` 参数）。
7. **不自动合并 `main`**：完成后推送 `feat/p30-arch-v3-adaptation-exec`，等研发团队验收。

## 3. 事前锁定的公式与常数（逐项抄录规格书与矩阵）

### 3.1 封存、窗口与通用常数（矩阵 `seal_boundary` / `physical_diagnostics`）

- 开发窗右端 `2026-05-31 23:00:00`；盲测封存起点 `2026-06-01`；前瞻封存起点 `2026-12-01`；`new_external_data_allowed: false`。
- 配对 Bootstrap：10 天循环区块、10,000 次、种子 `20261215`、90% 区间（与前几个阶段相同）。
- 季度内老化桶：`M1 = {3, 6, 9, 12}`、`M2 = {4, 7, 10, 1}`、`M3 = {5, 8, 11, 2}`（自然月）。
- 五大历史反转拐点窗口（两端含）：`TOP_69K 2021-11-10 ~ 2021-12-20`、`CRASH_LUNA 2022-05-05 ~ 2022-06-18`、`VSQ_2301 2023-01-01 ~ 2023-02-15`、
  `VSQ_2310 2023-10-15 ~ 2023-12-05`、`VSQ_2408 2024-08-05 ~ 2024-09-20`。
- 报告必备列：`sharpe_08_utc00`、`six_phase_median_08`、`six_phase_min_08`、`rank_ic_3group_median`。

### 3.2 Step 0 · 外审缺陷 `D01–D03`（规格书 2.1 节）

- **D01**（`src/indep_ai/report.py`）：`model.kind == mlp_multiscale` 且 `fusion_mode == scale_gate` 时，训练曲线小节明确标明「早停依据 = 24H / 72H /
  168H 三头验证 Huber 的算术平均（`val_loss`）」，表格与注记分别标清「24H 主头损失」与「融合输出对 24H 损失（`mix_huber`）」，不再套用「损失与
  早停盯的是同一份 24H 目标」的旧文案；其余单头 / `mlp_multitask` / `mlp_film_ctx` / `head_24h` 保持原有准确表述。验收：3 轮伪造训练历史，
  三头均值 / 24H 主头 / 融合输出的最小点分别落在第 1 / 2 / 3 轮，报告文案与实际保存的最佳轮 `val_loss` 精确一致，旧配置选轮逻辑逐位不变。
- **D02**（`src/indep_ai/cost_aware.py` / `pipeline.py`）：`multiscale.gate_weights` 写入时保留既有 `mean` 与 `std`（`std` = 该折全部测试样本
  （时间 × 币种）的标准差，准确注明），新增 `cross_sectional_std_mean`（先在每个决策时点上跨有效币种算权重总体标准差，单币截面记 NaN 跳过，
  再对有效时点取算术平均）与 `temporal_mean_std`（先算每个决策时点上的截面均值，再算该均值序列跨时间的总体标准差）。验收反例：上午全部
  `0.2`、下午全部 `0.8`、等量样本 → `cross_sectional_std_mean == 0.0`、`temporal_mean_std == 0.3`、`std == 0.3`（容差 `1e-12`）。不修改历史已入库的
  `reports/joint/phase28_multiscale_native/comparison.md`。
- **D03**（`compare_p30.py` 与 `PROGRESS.md`）：独立 AI 线主表的 RankIC 一律标明 **3 集成组中位**（9 种子单模中位另开独立列、绝不混排），并强制并列
  「UTC 00:00 主指标 + 全 6 UTC 时点中位 / 最差时点」。

### 3.3 Track 0B · Phase 28 2×2 零重训交叉融合结案（规格书 2.2 节；纯诊断，不进 DSR 试验池）

- `p30_diag_lgbm28_mlp42_reg_d`：`p28_base_lgbm_p168`（28 维） × `p28_ms_mlp_gate`（42 维）。
- `p30_diag_lgbm42_mlp28_reg_d`：`p28_ms_lgbm_24h`（42 维） × `p28_ms_mlp_28d_ablation`（28 维）。
- 融合 50 / 50（每个决策时点两侧各做截面 Z-score）、路径 D `0.5×`、`R0_DEF`、成本与执行规则与对角线 `p28_ms_blend_28d_reg_d`（`1.5607`）/
  `p28_ms_blend_gate_reg_d`（`1.2826`）逐键相同；落盘 `reports/indep_ai/phase30_diag/runs/<cell_id>/`。横向对比表报告 2×2 矩阵（UTC 00:00 与全 6 时点
  中位）、两列主效应 `Δ_LGBM`、两行主效应 `Δ_MLP` 与交互项 `(42,42) − (42,28) − (28,42) + (28,28)` 及其 Bootstrap 90% 区间。

### 3.4 Track 1 · 清偿 Debt-5：不对称执行状态机「慢入快出」（规格书 3.1 / 3.2 节；`src/indep_ai/backtester.py`，全部默认关闭）

- **`trading.resize_reduce_fraction: float | None = None`**（`(0, 1]`，依赖阶段十映射）：仅当动作标签 `RESIZE`（同向调仓，`held != 0` 且
  `sign(weight) == sign(held)`）且 `abs(weight) < abs(held)`（减仓）时生效：目标权重 = `held + resize_reduce_fraction × (weight − held)`；为 `None`
  时沿用 `resize_fraction`（逐位不变）；加仓继续沿用 `resize_fraction`。
- **`trading.open_fraction: float | None = None`**（`(0, 1]`，依赖阶段十映射）：仅当动作标签 `OPEN`（空仓新开，`held == 0` 且 `weight != 0`）时
  生效：目标权重 = `open_fraction × weight`；`CLOSE` 与 `FLIP` 保持 `1.0`，绝不减速。与 `phase_budget` 互斥；`_decision_plan`（含订单复核核算）与
  `_phase10_decision` 共用同一纯函数 `_adjust_order_weight(rules, label, weight, held)`，账务恒等式误差 `≤ 1e-13`；`counts` 新增 `resize_add` /
  `resize_reduce`（只记录）。
- 四格零重训（复用已落盘组级预测 + `R0_DEF`，`resize_fraction = 0.50`、`resize_reduce_fraction = 1.00`）：

| 格 ID | 预测源 | `open_fraction` | 研究问题 |
| :--- | :--- | :---: | :--- |
| `p30_exec_asym_resize_24h` | `p23_blend_base_v2_r1` | `null`（1.0） | 24H 上仅把减仓改为快出是否改善拐点？ |
| `p30_exec_sifo_24h` | `p23_blend_base_v2_r1` | `0.50` | 24H 上完整「慢入（开 / 加 0.5×）快出（减 / 平 / 反 1.0×）」 |
| `p30_exec_asym_resize_mh` | `p28_mh_24_168_7030` | `null`（1.0） | 70/30 多周期上仅把减仓改为快出 |
| `p30_exec_sifo_mh` | `p28_mh_24_168_7030` | `0.50` | 70/30 多周期上完整「慢入快出」 |

- **触发门禁 `K_EXEC30`**（24H 格对照 `p23_blend_best_regime_d`；MH 格对照 `p28_mh_24_168_7030`）：
  1. 五大反转窗口累计净收益之和**严格高于**对照，且全期日线最大回撤不深于对照 `+ 0.50%`（`max_drawdown_worse_tol: 0.0050`）；
  2. 「UTC 00 0.08% ≥ 对照」**或**「全 6 时点中位 ≥ 对照 + `0.03` 且 UTC 00 退步 ≤ `0.02`」；
  3. 0.15% 压力档 ≥ 对照 − `0.01`，年化单边换手 `≤ 60.0×`，种子组极差 `≤ 0.25`。
  多格过线取 **24H 组内全 6 时点中位最高者**为 `Exec_best`；仅 MH 组过线时记 `Exec_best` 但 `K_EXEC30_24h_passed = false`。

### 3.5 Track 2 · 清偿 Debt-4：月度 63 折 + 540 天指数时间衰减（规格书 4.1 ~ 4.3 节；全部默认关闭，零新增特征，28 维 + `fit_start 2020-07-01`）

- **月度滚动切分**：复用 `dataset.build_folds`，`folds.test_months: 1`、`n_folds: 63`、`val_days: 30`、`purge_hours: 24`，铺满 `2021-03-01 ~
  2026-05-31 23:00:00`（63 个自然月），保留 `2020-07-01` 起的全部历史样本。
- **`folds.time_decay_half_life_days: float | None = None`**（仅 `> 0` 时启用；与 `universe.train_tier_weights` 互斥）。拟合段样本权重
  `w_raw = 2^(−Δt / H)`，`Δt = (fold.fit_end − t_i) / 86400 s ≥ 0`（断言 `max(t_i) ≤ fit_end`），`w = w_raw / mean_fit(w_raw)`（均值严格 = 1.0）；
  **验证段永远等权 1.0**。LightGBM：`sample_weight = w_fit`、`eval_weight = None`。成本感知 MLP：`L_pred`（主头 + 4 个辅助头的有效样本）
  `= Σ(w_i × loss_i) / Σ(w_i)`；块交易项 `λ_f f − λ_g g` 乘以该 20 天块内拟合样本的均值权重 `w_chunk_mean`；开关为 `None` 时既有算式逐位不变。
  `fold_cache` 指纹纳入 `time_decay_half_life_days` 与 `test_months / n_folds`。
- **Stage 2A**（CPU，每场 9 种子，基准参照 `p23_lgbm_base_v2`；只动 `folds` 的更新频率与半衰期）：`p30_lgbm_m63_eq`（`1 / 63`，`null`）、
  `p30_lgbm_q21_hl540`（`3 / 21`，`540.0`）、`p30_lgbm_m63_hl540`（`1 / 63`，`540.0`）。
- **Stage 2B 选型规则（事前锁死）**：按全 6 UTC 时点中位净夏普（0.08% 档，三组中位）取最高者 `Adapt_mode ∈ {m63_eq, q21_hl540, m63_hl540}`；若
  `m63_eq` 与 `m63_hl540` 差值 `< 0.01` 且均不劣于 `q21_hl540`，取更简洁的 `m63_eq`；写入 `reports/indep_ai/phase30_adapt/stage2a_select.json`。
  只训练 1 场成本感知 9.6k MLP `p30_mlp_adapt`（`= p23_mlp_base_v2.yaml` 只改运行名与 `folds` 的三个键；28 维、9.6k 参数、`λ_f = 0.30 / λ_g = 0.03`、
  六相位训练与 `select_by_trade: true`、`fold_cache: true`、`--workers 3`）。
- **零重训融合与格**：`p30_blend_adapt_r1`（同折日历 `p30_lgbm_<Adapt_mode>` + `p30_mlp_adapt` 的 50 / 50 融合，对照 `BL_28_R1` `1.552`）、
  `p30_adapt_reg_d`（路径 D `0.5×` + `R0_DEF`，对照 `REGIME_D` `1.6438`）；`K_EXEC30` 有 24H 格过线时另跑 `p30_adapt_exec_reg_d`。
- **触发门禁 `K_ADAPT30`**（对照 `p23_blend_best_regime_d`）：
  1. 季末 M3 夏普相对 `REGIME_D`（`1.200`）提升 `≥ +0.15`（或 `M1 − M3` 老化落差收窄 `≥ 25%`），且五大反转窗口累计收益之和严格高于 `REGIME_D`；
  2. 全 6 时点中位（0.08%）严格高于 `1.176`，且最差时点 `≥ 0.95`；
  3. UTC 00 0.08% `≥ 1.644`、0.15% `≥ 1.46`、换手 `≤ 65.0×`、种子组极差 `≤ 0.25`、`|ρ|` vs `p23_ref_t3_dev` `≤ 0.15`。

### 3.6 Track 3 · 清偿 Debt-1 / Debt-2 前哨：体制内化 FiLM × 跨币种截面上下文 MLP（规格书 5.1 / 5.2 节；`src/indep_ai/models_film_ctx.py`，`model.kind: mlp_film_ctx`）

- **单变量对照**：固定 21 折、28 维输入、`strict_v2` 24H 隔离带、`cost_aware`（`λ_f = 0.30, λ_g = 0.03`）、六相位训练与 `select_by_trade: true`，与
  `p23_mlp_base_v2`（`9,637` 参数）唯一改动是隐层里零初始化的两项机制。
- **5 维内生因果市场上下文 `c_t`**（零新增外部数据；原始未标准化 `TABLE_FEATURES` 在同一决策时刻 `t` 的全部有效 Top-20 合约上即时计算）：
  `mkt_ret_24h_mean` = 截面有效 `ret_24h` 均值；`mkt_ret_168h_mean` = 截面有效 `ret_168h` 均值；`mkt_vol_ratio` = 截面有效 `vol_24h` 均值 ÷
  （`vol_168h` 均值 + `1e-8`）；`mkt_breadth_24h` = 截面有效 `ret_24h > 0` 的占比 `∈ [0, 1]`；`mkt_cs_disp_24h` = 截面有效 `ret_24h` 的总体标准差
  （`< 2` 币记 `0.0`）。折内标准化：仅用 `fit` 段逐维 `(mean, std)` 做 z-score、截断 `±5.0`，NaN 置 `0.0`。
- **网络 `MlpFilmCtx`（闭式参数量 = `10,501`）**：`h1 = GELU(LN1(Linear(28 → 96)(x)))`；跨币种截面上下文残差 `mu_s = section_mean(h1, sections)`、
  `h1 = Dropout(h1 + tanh(cs_alpha) × (h1 − mu_s))`，`cs_alpha [96]` 全零初始化（+96）；`h2 = GELU(LN2(Linear(96 → 64)(h1)))`；FiLM
  `gamma, beta = Linear(5 → 128)(c_t).chunk(2, −1)`，权重与偏置全零初始化（+768），`h2 = Dropout((1 + 0.5 × tanh(gamma)) × h2 + 0.5 × tanh(beta))`；
  输出头与 `MlpMultitask` 完全相同的 5 个 `Linear(64 → 1)`。构网断言 `trainable_params == 10501`；零初始化 + 同主干权重在 `eval` 模式下与
  `MlpMultitask(x)` 输出差 `< 1e-6`；同截面内行乱序与跨截面对齐不变性。`c_t` 跨币共享，同截面 std 恒为 0。
- **物理诊断（`summary.json` 的 `film_ctx`，纯观测）**：每折测试段 `abs(tanh(cs_alpha))` 的均值 / 最大值；`gamma` / `beta` 在测试段按市场上下文
  （高波动突变 vs 低波动、V 反广度 `> 0.7` vs `< 0.3`）的均值 / 标准差分化。
- **运行与对照**：1 场 GPU 训练 `p30_mlp_film_ctx`（21 折 × 9 种子，`--workers 3`，`fold_cache: true`）；与 `p23_lgbm_base_v2` 50 / 50 零重训融合
  `p30_blend_film_raw`（不加 `R0_DEF`，对照 `BL_28_R1` `1.552`）；格 `p30_blend_film_d_only`（路径 D `0.5×`、无 `R0_DEF`）与 `p30_blend_film_reg_d`
  （路径 D `0.5×` + `R0_DEF`，对照 `REGIME_D` `1.6438`）。
- **触发门禁 `K_FILM30`**：① 单模纯净胜出：`p30_mlp_film_ctx` 六时点中位 `> 1.191`（`p23_mlp_base_v2`）**或**五大反转窗口累计收益严格优于
  `p23_mlp_base_v2`；② 融合达标（`reg_d` 或 `d_only` 任一满足）：UTC 00 0.08% `≥ 1.644` 且六时点中位 `≥ 1.20`、0.15% `≥ 1.46`、换手 `≤ 60.0×`、
  种子组极差 `≤ 0.25`、`|ρ|` vs `p23_ref_t3_dev` `≤ 0.15`。

### 3.7 Track 4 · 以 `Q_v3` 为基准的条件双窗联合大考 `Q_v4` + 容量审计（规格书第 7 节）

- 基准：近期 `p29_q3_barbell`（`2.4431 / 43.37% / −11.57% / 0.15% 2.2354 / 触价 Maker 2.5170 / 最低保证金率 37.63% / 降杠杆 3 次`）、5 年
  `p29_q3_best_5y`（`2.0910 / +444.95% / −12.67% / 早期 1.5866 / 近期 2.6025`）。全部 Classic `spot_collateral_ratio: 0.0`，保留 `Q_v3` 的规则杠铃
  开关 `cta_inverse_r_scale: true, oi_dvol_gate_min_pct: 0.33`，`tradfi_guard: false`。
- 条件触发（机械判定、不触发绝不补跑）：`K_EXEC30_24h_passed` → `p30_q4_exec`；`K_ADAPT30_passed` → `p30_q4_adapt`；`K_FILM30_passed` →
  `p30_q4_film`；`≥ 2` 条过线 → `p30_q4_combo`（过线项叠加；`Adapt` 与 `Film` 同过线时只组合 `Exec + 最高夏普 AI 预测`，不临时重训）；近期窗
  `0.08%` 中位净夏普最高的一场 `best_p30_q4` → 补跑 `p30_q4_best_mk`（1H 触价 Maker）与 `p30_q4_best_5y`（5 年窗）；0 条触发则全部跳过，容量审计
  回落 `p29_q3_barbell`。
- **五条晋级门禁**：① 近期 0.08% 中位 `> 2.4431` 且年化 `≥ 43.37%`；② 近期最大回撤浅于 `−11.57%`（或卡玛提升 `≥ +0.25` 且最大回撤 `≤ 12.0%`）；
  ③ 近期 0.15% `≥ 2.2354` 且触价 Maker `≥ 2.5170`；④ 5 年 0.08% `≥ 2.0910` 且早期段 `≥ 1.537`（`gate4_early_min: 1.5366`）且五大反转窗口合计优于
  `Q_v3`；⑤ 最低保证金率 `≥ 35%`、降杠杆 `≤ 6` 次、游离 HEAD Gate 1 v4 干净通过、封存核验零越界。**只描述、不触发盲测解封。**

## 4. 实验矩阵与工程口径

### 4.1 矩阵

- Step 0：D01 / D02 / D03 三项缺陷清零 + `tests/test_phase30_defects.py`；`dsr.PHASES` 追加 `("p30_", "阶段三十")`、`COST_AWARE_PREFIXES` 追加 `"p30_"`。
- Track 0B：2 格交叉融合（不进 DSR 池）；Track 1：4 格 + `trigger.{json,md}`（不进 DSR 池）；Track 2：3 场 LGBM + 1 场 MLP + 1 场融合 +
  1 ~ 2 格 + `trigger.{json,md}`；Track 3：1 场 MLP + 1 场融合 + 2 格 + `trigger.{json,md}`；Track 4：0 ~ 6 场联合运行 + DSR 历史体检重生成 +
  横向对比与容量审计；Step 5：Ruff 清零、Gate 1 v4 记录 `outputs/_gate1/p30.json`（必测范围 `tests/test_phase30_*.py`）、正式报告、全量档、收口文档。
- 预算：`budget_hours: 15.0`、`planned_wall_hours: 12.0`（实际耗时的事实见口径 K30-11 与文末追加）。

### 4.2 工程口径（工程侧为落地而取，任务包没有写明或写法有出入；请研发团队确认）

- **K30-1（六时点与季度内老化的算式）**：`six_phase_median` = 六个相位各自「三个集成组净夏普的中位数」的中位数，`six_phase_min` = 同一组六个数的
  最小值（「最差时点」按跨组中位判定）；`M1 / M2 / M3` = 三个集成组基准档日收益先逐日平均成一条序列、再在自然月桶上算年化夏普（样本标准差、
  `√365`），`M1 − M3` 为老化落差。该算式对矩阵引用值逐位复现（0.1 节）。两处 `0.0006` 的出入如实记录：`REGIME_D` 0.15% 档矩阵 `1.4618`、入库
  `1.4624`；`p23_mlp_base_v2` 六时点中位矩阵 `1.191`、入库 `1.1904`——门禁一律按本算式现算（`utc00_15 ≥ 1.46`、`> 1.191` 两个门槛离这两个数
  都足够远，出入不影响任何判定）。
- **K30-2（五大反转窗口的读数）**：每个窗口的累计净收益 = 基准档（联合层为 Taker 0.08% 档总账户）日收益在 `[起日, 止日]`（两端含）上的复合
  `Π(1 + r_d) − 1`；「五窗之和」= 五个窗口累计收益的算术和（三个集成组各算一条，报告跨组中位数；判定用跨组中位数严格大于对照）；联合层另报
  每个窗口内的最大回撤深度（窗口内净值 / 窗口内运行最高 − 1 的最小值）。
- **K30-3（Track 0B 的落盘位置）**：两个交叉融合先按既有 `--blend-preds` 路径各落一场零重训融合运行（`run.reports_dir:
  reports/indep_ai/phase30_diag/blends`，汇总带两个源的 SHA-256 登记），再以与对角线格逐键相同的规则重放两格；`dsr.scan_dev_runs` 只扫
  `reports/indep_ai/` 的一级目录，`phase30_diag` 没有 `summary.json`，融合运行与格都不进试验池（矩阵 `enters_dsr_pool: false`）。
- **K30-4（Track 1 的实现口径）**：`_adjust_order_weight` 对 `OPEN` 只在 `held == 0.0`（账面权重恰为 0）时乘 `open_fraction`；`resize_reduce_fraction`
  只在 `resize_fraction` 给出时可用（它细分 D 路径的减仓；没有 D 时报错），两个新键都与 `phase_budget` 互斥；`resize_add` / `resize_reduce`
  在**发出指令**时计数（与 `n_orders` 同一处），且只在任一新键打开时出现——关闭时 `counts` 逐字节不变；账本汇总另记 `phase30_exec` 块（开关
  打开时才有）。B 路径的引擎（`capital_blend.py`）不支持这两个键：给出即报错，不静默忽略；`_partial_resize` 原样留给它。
- **K30-5（Track 1 的对照与 Exec_best）**：对照格的五大窗口之和、回撤、六时点与换手全部读入库汇总、不重跑；换手 = 三个集成组年化单边换手的
  中位数；种子组极差 = 三个集成组基准档净夏普 `max − min`；`Exec_best` = 过线的 24H 格里六时点中位最高者（同分取登记顺序靠前）。
- **K30-6（`folds.time_decay_half_life_days` 的接线）**：开关是 `dataset.FoldParams` 的字段；`Δt` 以样本的决策时刻（样本表 `hour_idx` 对应的
  面板时刻）对 `fold.fit_end`（含）之差按 86400 s 折成天数；权重只在拟合段定义并断言全部有限、`> 0`、均值 `= 1.0`（`1e-12`）；验证段与测试段
  恒为 1.0。关闭（`None`）时该键不计入折缓存指纹、`--reuse-preds` / `--blend-preds` 的复用签名与配置快照的 `folds` 段——已入库运行的指纹与
  签名逐位不变（与前几个阶段的开关同一惯例）。只定义在 `lgbm` 与带 `cost_aware` 块的 MLP（`mlp_multitask` / `mlp_film_ctx`）上，其余模型类别
  给出即报错；与 `universe.train_tier_weights` 互斥。MLP 的早停验证损失不加权（规格书 4.1 节）。
- **K30-7（交易项的块均值权重）**：`w_chunk_mean` = 该 20 天时间块全部拟合样本（`item.index` 那些行）权重的算术平均；`L_pred` 的主头与每个辅助头
  都按各自有效样本加权（`Σ(w × loss) / Σ(w)`）；逐折登记另带权重的最小 / 最大 / 块均值的最小 / 最大（只描述）。开关关闭时走原有算式，逐位不变。
- **K30-8（Stage 2A 选型）**：`stage2a_select.json` 记三场的六时点中位（K30-1）、选中的 `Adapt_mode` 与规则分支（`m63_eq` 优先的并列规则）；
  三场里任何一场未落盘即拒绝选型。
- **K30-9（折缓存指纹的作废范围）**：成本感知运行的指纹计入 `cost_aware.py` / `backtester.py` / `models_mlp.py` / `dataset.py` 的源码，Step 0 的
  D01 / D02 修复与本轮训练路径上的改动都会让阶段十六 ~ 二十九成本感知运行的按折标记在下次启动时按设计退役（Phase 24 Track 0 时研发团队
  已预批同类退役；本轮不续跑任何已入库运行）。
- **K30-10（训练路径代码的定稿次序）**：两场 GPU 训练的训练路径代码（Track 2 的时间衰减、Track 3 的 `mlp_film_ctx`、D01 / D02）在第一场 GPU
  训练启动前全部定稿、测试并提交；实验次序（2A → 2B → Track 3）不变，只是 Track 3 的模块先于 2B 的启动入库。理由：指纹计入的模块在链条
  中途改动，一旦运行中断就只能从零续跑。
- **K30-11（耗时的事实依据）**：任务包估 Track 2B `~5.4h`（63 折）/ `~1.8h`（21 折）、Track 3 `~2.0h`；本机实测（阶段二十三）同骨架六相位成本感知
  MLP 21 折 × 9 种子每场 `8.6 ~ 9.0h`，阶段二十四 Track 0 又把训练内回放的 `execution_watch` 剥掉（回放耗时 `−29.8%`），所以 21 折每场预计
  `≈ 6.5 ~ 7h`，63 折的拟合行数约 3 倍、预计 `≈ 20h`。这不是调参决定，只是把 15 小时预算读清楚；启动时按首批完成的折外推 ETA 并如实汇报。
- **K30-12（`mlp_film_ctx` 的实现口径）**：截面号沿用 `cs_attn.section_ids`（同一决策时点的入池合约是一个截面，训练块 / 交易项 / 验证窗的
  决策行都是整截面，`section_mean` 用 `index_add_` 实现、不补零）；`c_t` 的五个量只在截面内有效（有限）的行上算，截面里一个有效行都没有时
  五维全 NaN → 标准化后置 0；折内标准化的 `(mean, std)` 逐维在拟合段全部行上估计（每个样本行等权）；零初始化的两个新增参数不消耗随机数流，
  同一种子下主干与输出头的初始权重和 M0 逐位相同、第一轮的 Dropout 掩码也相同。诊断分组：**高波动突变 := 原始 `mkt_vol_ratio ≥ 1.0`、低波动
  := `< 1.0`**（24H 已实现波动高于 168H 即视为突变，不另设参数），广度 `> 0.7` / `< 0.3` 按规格书；每个截面先对 128 维取均值得到 `gamma_s` /
  `beta_s`，组内报告截面均值与时序标准差（总体），同截面 std 记 0.0。
- **K30-13（Track 2B / Track 3 的融合运行与格）**：`p30_blend_adapt_r1` / `p30_blend_film_raw` 按既有 `--blend-preds` 路径落在
  `reports/indep_ai/<运行名>/`（与阶段二十三 / 二十八的融合运行同一位置），格落在 `reports/indep_ai/phase30_{adapt,film}/runs/<格>/`（不进试验池）；
  `Adapt_best` = `p30_adapt_exec_reg_d`（若跑且过线）否则 `p30_adapt_reg_d`；`Film_best` = 过线格里 UTC 00 0.08% 档净夏普较高的一格（同分取 `reg_d`）。
- **K30-14（Q_v4 的 AI 腿替换口径）**：`Q_v3` 的 AI 腿 = `p23_blend_base_v2_r1` 的组级预测 + 路径 D `0.5×` + `R0_DEF`（`1.00×`）。`p30_q4_exec` 只在
  这条腿上打开 `Exec_best` 的两个键；`p30_q4_adapt` / `p30_q4_film` 把组级预测换成 `p30_blend_adapt_r1` / `p30_blend_film_raw` 的（同样套 D + `R0_DEF`）；
  `p30_q4_combo` = `Exec_best`（若过线）+ `Adapt` / `Film` 里 UTC 00 0.08% 档净夏普较高的那条 AI 预测；联合层为 AI 腿透传两个新执行键的接线默认
  关闭并带零回归单测。三份 `trigger.json` 由横向对比模块重算并逐项核对后才生成配置。
- **K30-15（D03 的落点）**：`compare_p30.py` 的全部独立 AI 线主表：RankIC 列头写「3 集成组中位」，UTC 00:00 / 六时点中位 / 最差时点三列并列；
  `PROGRESS.md` 里程碑行照此标注。
- **K30-16（D01 / D02 对已入库文件的影响）**：D01 的准确文案只对**新渲染**的 `mlp_multiscale` + `scale_gate` 汇总生效——已入库的阶段二十八
  `summary.md` 原样不动、仍逐字节复现（文案切换以汇总里新带的登记键为条件，见 Step 0 追加）；D02 的两个拆分子键只出现在新的多尺度运行里，
  阶段二十八已入库汇总与对比报告不改写，本轮横向对比按准确口径标注其 `std`。
- **K30-17（DSR 试验池）**：`scan_dev_runs` 只认 21 折开发窗的快照，本轮两场 63 折 LGBM（以及 `Adapt_mode` 为月度折时的 `p30_mlp_adapt` 与其融合）
  按既有规则记为跳过、不进试验池；本轮横向对比声明 `POOL_UNTIL = "阶段三十"`。
- **K30-18（容量审计）**：沿用阶段二十六 ~ 二十九的口径（`g3` 组基准档成交、平方根冲击 `0.50 × σ_1h × sqrt(p)`、净夏普衰减 `0.10` 为上限）；
  审计对象 = 近期窗 `0.08%` 中位净夏普最高的 Q_v4 运行，没有触发的运行时回落 `p29_q3_barbell`。

## 5. 触发规则、预登记晋级门禁与停止条件

- 三个 AI 线门禁（`K_EXEC30` / `K_ADAPT30` / `K_FILM30`）与 `Q_v4` 的五条晋级门禁全部按 3.4 ~ 3.7 节的常数机械判定，判定函数各有逐分支单测；
  未触发的运行绝不补跑；`Q_v4` 只描述、不触发盲测解封。
- 停止条件：任一场正式训练或回放出现账务恒等式误差 `> 1e-8`、封存断言失败或输入闸拒绝，立即停止并在文末追加里如实记录，不带病续跑。

## 6. 交付清单与报告位置

- 登记 `docs/PHASE30_REGISTER.md`（本文件）；测试 `tests/test_phase30_defects.py` / `test_phase30_exec.py` / `test_phase30_adapt.py` /
  `test_phase30_film_ctx.py` / `test_phase30_compare.py`；模块 `src/indep_ai/models_film_ctx.py`、`src/joint/compare_p30.py`；入口
  `scripts/run_phase30_track4.py` / `scripts/compare_phase30.py`（及各轨的格 / 触发入口脚本）。
- 格与触发：`reports/indep_ai/phase30_{diag,exec,adapt,film}/`；训练 / 融合运行 `reports/indep_ai/p30_*/`；联合运行 `reports/joint/p30_q4_*/`
  （配置 `configs/joint/p30_q4_*.yaml`）；横向对比与容量审计 `reports/joint/phase30_arch_v3_adaptation_exec/comparison.{md,json}`、
  `capacity_audit.{md,json}`；Gate 记录 `outputs/_gate1/p30.json`。
- 收口文档：本登记文末追加、`AGENTS.md` 阶段三十段落、`PROGRESS.md` 里程碑行与收工记录。

## 7. 测试与 Gate 1

- 日常档（`-m "not slow"`）、Gate 1 范围（`-m "not historical"`，含全部 `slow` 的登记锁）、全量档（含 `historical` 复现用例）各跑一次并记录通过数 /
  跳过数 / 耗时；Ruff 除锁定区 `src/judge/` 既有 6 条 B905 外零告警。
- Gate 1 v4 记录在最终代码提交的游离 HEAD 干净检出上跑出（`0 failed / 0 error / 0 skipped`），正式报告由同一条记录生成；`assert_gfm_tables`
  对 Phase 30 全部 `.md`（含三份触发报告）逐表断言。

## 追加记录

<!-- PART4 -->

### 追加 1 · Step 0 的 D01 / D02 清零与 Track 0B / Track 1 的落盘（2026-12-28 ~ 29）

- **D01 / D02**（提交 `59f4b41`，`tests/test_phase30_defects.py` 6 例）：D01 的训练曲线小节以汇总里新带的登记键 `training_curves.early_stopping`
  为条件切换文案（阶段二十八已入库的三场 `scale_gate` 汇总 `summary.md` 仍逐字节复现，口径 K30-16）；D02 新增 `cross_sectional_std_mean` /
  `temporal_mean_std`（外审反例 0.0 / 0.3，容差 1e-12），跨种子 × 折的汇总只在新登记齐全时出现。
- **Track 0B**（纯诊断，不进 DSR 试验池）：两场交叉融合按既有 `--blend-preds` 路径落在 `reports/indep_ai/phase30_diag/blends/`
  （`p30_diag_blend_lgbm28_mlp42` = `p28_base_lgbm_p168` + `p28_ms_mlp_gate`；`p30_diag_blend_lgbm42_mlp28` = `p28_ms_lgbm_24h` +
  `p28_ms_mlp_28d_ablation`），两个交叉格 `reports/indep_ai/phase30_diag/runs/`，只读核对 `diag_check.{json,md}`。对角线两项与矩阵引用逐位一致
  （`p28_ms_blend_28d_reg_d` 1.5607、`p28_ms_blend_gate_reg_d` 1.2826），交叉格与对角线格的规则逐键相同。2×2（UTC 00 0.08% / 六时点中位 / 五窗之和 /
  日线最大回撤 / 换手 / 极差）：28×28（对角）1.5607 / 1.1589 / -0.2808 / -13.33% / 63.0× / 0.522；28×42（交叉）1.3438 / 1.1663 / -0.2591 / -12.98% /
  54.3× / 0.379；42×28（交叉）1.3018 / 1.0930 / -0.2394 / -15.75% / 48.6× / 0.076；42×42（对角）1.2826 / 1.2281 / -0.1788 / -15.66% / 52.9× / 0.403。
  两个交叉格的 UTC 00 读数都落在两个对角之间（主效应 / 交互项的配对 Bootstrap 在横向对比里算）。落盘时修掉两处工程缺陷（都不涉及任何数值）：
  诊断格的预测源名少写了 `blend_`（格起跑前即被拒，零落盘），以及 `diag` 别名在触发入口里没有换回 `0b`；核对文件按登记命名为
  `diag_check.{json,md}`。既有 `summary.md` 的订单复核小节表头 `最大 |净敞口| 前 → 后` 是阶段十八起所有已入库运行共有的未转义竖线
  （历史报告零改动、渲染逐字节复现的用例锁着它），本轮不改，`assert_gfm_tables` 对 Phase 30 自己写的 `.md` 逐表断言通过。
- **Track 1**（四格零重训落在 `reports/indep_ai/phase30_exec/runs/`，`trigger.{json,md}`）：`K_EXEC30` 过线 **0 / 4**、`K_EXEC30_24h_passed = false`、
  无 `Exec_best`——`p30_adapt_exec_reg_d` 不登记、`p30_q4_exec` 不触发。四格都通过 ① 物理（五窗之和严格高于对照、回撤不深于对照），全部卡在
  ② 时点（UTC 00 0.08% 四格都低于对照 0.08 ~ 0.15）与 ③ 底线（0.15% 档低于对照 − 0.01）。读数（格 / 对照）：`p30_exec_asym_resize_24h`
  1.5597 / 1.6438、六时点中位 1.1059 / 1.1760、五窗之和 -0.2667 / -0.2705、回撤 -12.22% / -12.60%、换手 55.4×、极差 0.240；`p30_exec_sifo_24h`
  1.4973 / 1.6438、1.2261 / 1.1760、-0.2044 / -0.2705、-10.55% / -12.60%、40.5×、0.057；`p30_exec_asym_resize_mh` 1.6275 / 1.7081、1.2018 / 1.2952、
  -0.2182 / -0.2243、-14.00% / -13.63%、52.6×、0.171；`p30_exec_sifo_mh` 1.5594 / 1.7081、1.2785 / 1.2952、-0.1721 / -0.2243、-10.82% / -13.63%、
  38.7×、0.017。可连同结果读的事实：完整的「慢入快出」（开 / 加 0.5×、减 / 平 / 反 1.0×）把日线最大回撤压低 2.0 ~ 2.8 个百分点、换手压到
  38.7× ~ 40.5×、种子组极差压到 0.017 ~ 0.057（对照 0.079 / 0.182）、五大反转窗口之和改善 5.2 ~ 6.6 个百分点，代价是 UTC 00 与 0.15% 档的净夏普
  各退 0.14 ~ 0.15。实现口径（K30-4 的补充）：`resize_reduce_fraction = 1.0` 时减仓直接取目标权重（字面的 `held + 1 × (weight − held)` 会差
  1 ulp，`tests/test_phase30_exec.py` 锁了这一点），所以 `asym_resize` 格的减仓成交与不减速的路径逐位相同；`resize_reduce_fraction =
  resize_fraction` 时账本 / 成交 / 权益 / 损益与只有 D 的回放逐字节相同。零回归的两份证据：合成面板上 `_adjust_order_weight` 关闭时与
  `_partial_resize` 逐位相同；真实数据上把已入库的 `p28_ms_blend_28d_reg_d` 用改后的引擎只读重放，9 个明细 CSV 逐字节相同、汇总指标逐项相同。
  落盘时修掉一处渲染缺陷（触发表的列名与取值键错位，格落盘之后、判定写出之前），判定只写了一次。
- **Track 2 / Track 3 的训练路径代码定稿（K30-10，先于第一场 GPU 训练）**：`dataset.FoldParams` 增一个默认 `None` 的字段（口径 K30-6），
  权重公式 `pipeline.time_decay_weights`，LightGBM 走 `sample_weight` / `eval_weight=None`，成本感知路径的 `loss_of` 加权算式抽成
  `cost_aware.weighted_smooth_l1`、交易项乘 `w_chunk_mean`（口径 K30-7）；`src/indep_ai/models_film_ctx.py`（恰 10,501 个参数，主干与输出头直接取
  `models_mlp.build_mlp` 构造的同一组模块、两个新增部件在 `torch.random.fork_rng` 里全零初始化，同一种子下与 M0 的初始权重 / Dropout 掩码逐位相同）
  与 `fit_predict_cost_aware` 的接线（多时点 / 并行选轮 / 训练曲线都支持；验证窗回放经 `rows_forward` 前向）；`fold_code_modules` 计入
  `models_film_ctx.py`。因 `dataset.py` / `cost_aware.py` 的源码进了按折完成标记的指纹，阶段十六 ~ 二十九的折缓存下次启动按设计退役（K30-9）。
  测试登记表同步：`MODEL_KINDS` / `PARAM_KINDS` 尾部锁、`INDEP_MODULES`（两个文件）、包 `__all__`、`tests/conftest.py` 的 `CUDA_TESTS`、
  `COST_AWARE_PREFIXES` 的 p30 显式清单（`p30_mlp_adapt.yaml` 在 Stage 2A 选型后落盘）。新测试：`tests/test_phase30_exec.py` 8 例、
  `tests/test_phase30_adapt.py` 7 例、`tests/test_phase30_film_ctx.py` 7 例。日常档 2179 passed, 20 skipped。

### 追加 2 · Track 2 Stage 2A 三场 LightGBM 与机械选型、Track 4 的联合层代码（2026-12-29；提交 `5d22ca6`）

- **Stage 2A**（规格书 4.2 节；三场各只跑一次，正文 = `p23_lgbm_base_v2.yaml`、只改运行名与 `folds` 的三个键；`uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p30_lgbm_<mode>.yaml`，
  纯 CPU，elapsed 579 / 394 / 740 秒）。读数（UTC 00 0.08% / 0.15% / 六时点中位 / 最差时点 / M1-M2-M3（落差）/ 五窗之和 / 日线最大回撤 / 年化单边换手 / 种子组极差 / RankIC）：
  `p30_lgbm_m63_eq`（63 折月度、等权）1.3349 / 1.0729 / 0.9192 / 0.6995 / 1.389-1.712-0.877（0.512）/ -12.19% / -13.63% / 73.0× / 0.204 / 0.0955；
  `p30_lgbm_q21_hl540`（21 折、半衰期 540 天）1.1121 / 0.8121 / 0.9680 / 0.5579 / 1.187-1.838-0.589（0.598）/ -13.39% / -12.44% / 67.1× / 0.425 / 0.0935；
  `p30_lgbm_m63_hl540`（63 折 + 540 天）0.9145 / 0.6272 / 0.9241 / 0.6273 / 1.271-1.386-0.137（1.134）/ -9.55% / -15.39% / 69.4× / 0.098 / 0.0941；
  对照 `p23_lgbm_base_v2` 1.2479 / 0.9819 / 1.1825 / 0.8657 / 1.736-1.147-0.741（0.995）/ -19.11% / -15.77% / 60.8× / 0.361 / 0.0944。
  六个相位里只有 UTC 00 的月度等权场高于对照（1.335 对 1.248），其余五个相位三个变体全部低于对照（04 / 08 / 12 / 16 / 20：`m63_eq` 0.869 / 0.944 /
  0.894 / 0.700 / 1.158 对 1.117 / 0.924 / 1.254 / 0.866 / 1.532）。时间衰减的逐折登记（`summary.time_decay`：w_min 的中位 0.42、w_max 的中位 1.78，
  w_mean 恒为 1.0）渲染进 `summary.md`。两场 63 折运行按口径 K30-17 不进 DSR 试验池。
- **机械选型**（口径 K30-8；`uv run python scripts/run_phase30_cells.py --track 2a` → `reports/indep_ai/phase30_adapt/stage2a_select.json`，只写一次）：
  六时点中位最高者 `q21_hl540`（0.9680）；`m63_eq` 与 `m63_hl540` 的差 0.0049 < 并列容差 0.01，但两者都低于 `q21_hl540`，并列规则里「两者都不劣于第三场」的条件不成立 →
  `Adapt_mode = q21_hl540`（`rule_branch = highest_six_phase_median`）。Stage 2B 的 MLP 与融合按它配置：`p30_mlp_adapt.yaml`（正文 =
  `p23_mlp_base_v2.yaml`，只改运行名与 `folds.time_decay_half_life_days: 540.0`，21 折）、`p30_blend_adapt_r1.yaml`（正文 = `p30_lgbm_q21_hl540.yaml`，只改运行名）。
- **Track 4 的联合层代码**（`src/joint/compare_p30.py` + `scripts/run_phase30_track4.py` + `scripts/compare_phase30.py`；`quad_pipeline.STAGE_P30`）：
  机械清单 `q4_plan30` 与 `plan_state30` 状态机；`config30` 按胜者格的预测源（三份组级预测的 SHA-256 钉进配置）与**它自己的折网格**生成 AI 段
  （口径 K30-14 的补充：尾部子窗闸要求 `test_months` 与源相同、末折对齐，所以 63 折月度源在近期窗是 30 折、5 年窗 63 折，21 折季度源是 10 / 21 折；
  折数由本场样本外起点到 2026-05 的月数 ÷ `test_months` 现算），Exec_best 的两个键只加在 AI 腿的 trading 段；全部 Classic + `Q_v3` 的规则杠铃开关。
  登记核对 `check_joint_run30` / `check_ai_object30`、三份 trigger.json 的重算一致性、`Q_v4` 五条门禁 `q_v4_promotion30`（④ 另要求 5 年窗五窗之和
  严格优于 `p29_q3_best_5y`）、容量审计对象回落、四项物理体检表与 Track 0B 的 2×2 归因（LGBM 侧 / MLP 侧主效应 = 两个简单效应的平均、交互项 =
  (D − C) − (B − A)，附配对 Bootstrap）。联合层 AI 腿对两个慢入快出键的透传（K30-14）有零回归冒烟：关闭时汇总里两个键为 `None`、快照与配置逐键相同；
  打开时 AI 腿规则与快照登记两个键、账本改变、四支柱恒等式与轧差恒等式仍成立。`tests/test_phase30_compare.py` 16 例（2 例落盘复现只在全量档）；
  `JOINT_MODULES` 加 `compare_p30.py`，`P30_JOINT_CONFIGS` 在条件场配置生成后登记。
- **耗时**：Stage 2B 的 `p30_mlp_adapt`（21 折 × 9 种子，`--workers 3`）于 2026-12-29 00:36 以无窗口计划任务启动（`--workers 3`、fold_cache 打开），
  与 Track 3 的 `p30_mlp_film_ctx` 由同一条串行链条衔接（`_scratch/p30/chain_gpu.py`：训练 → `--track adapt` → 训练 → `--track film` → DSR 体检重生成，
  任一阶段非零退出即停）。按口径 K30-11 的实测口径预计每场 6.5 ~ 7 小时；首批折完成后的外推 ETA 与实际耗时记在追加 3 / 4。

### 追加 3 · Track 2 Stage 2B 落盘：`p30_mlp_adapt`、融合 `p30_blend_adapt_r1`、格 `p30_adapt_reg_d` 与 `K_ADAPT30`（2026-12-29）

- **`p30_mlp_adapt`**（六时点成本感知 M0 多任务 MLP，21 折 × 9 种子，`--workers 3`，fold_cache；拟合段指数时间衰减半衰期 540 天）：2026-12-29 00:36 启动、
  07:27 落盘，elapsed 24,658 秒（6 小时 51 分），与口径 K30-11 的预计（6.5 ~ 7 小时）一致；189 次拟合一气跑完、没有用到续跑。逐折登记
  `cost_aware.time_decay`（189 折全部带：半衰期 540，w_min 中位 0.42、w_max 中位 1.77；20 天时间块权重均值的最小 / 最大中位 0.42 / 1.77）。最佳轮中位 5
  （1 ~ 30），189 折里 60 折在 1 ~ 2 轮早停。读数（UTC 00 0.08% / 0.15% / 六时点中位 / 最差时点 / M1-M2-M3（落差）/ 五窗之和 / 日线最大回撤 / 年化单边换手 /
  种子组极差 / RankIC / 近 10 折）：1.3565 / 1.0869 / 0.9983 / 0.8684 / 1.932-2.148-0.201（1.731）/ -22.35% / -16.33% / 77.5× / 0.346 / 0.0966 / 1.640；
  对照 `p23_mlp_base_v2` 1.2441 / 0.9632 / 1.1904 / 0.8707 / 1.470-1.963-0.612（0.858）/ -20.80% / -13.73% / 76.0× / 0.099 / 0.0963 / 1.533。
  UTC 00 两档都高于对照（+0.11 / +0.12），但其余五个相位里只有 20:00 高于对照，六时点中位反而下降；**季末 M3 从 0.612 掉到 0.201、老化落差从 0.858 扩大到
  1.731**——与 LightGBM 一侧（`q21_hl540` 把落差从 0.995 压到 0.598）方向相反；种子组极差 0.346 是三个集成组 1.10 / 1.36 / 1.45 的离散。
- **融合 `p30_blend_adapt_r1`**（`p30_lgbm_q21_hl540` × `p30_mlp_adapt`，零重训，elapsed 295 秒）：1.4101 / 1.1492 / 1.1245 / 0.7589 / 2.106-1.251-1.156（0.950）/
  -24.65% / -14.11% / 67.6× / 0.234 / RankIC 0.1025 / 近 10 折 1.611；对照 `p23_blend_base_v2_r1` 1.5524 / 1.2957 / 1.1060 / 0.8566 / 2.179-1.550-1.221（0.957）/
  -24.27% / -12.41% / 64.4× / 0.116 / 0.1030 / 1.862。六时点中位略高（+0.019），UTC 00 低 0.14、最差时点低 0.10。
- **格 `p30_adapt_reg_d`**（融合 + 路径 D 0.5× + `R0_DEF`，`reports/indep_ai/phase30_adapt/runs/`；`p30_adapt_exec_reg_d` 因 `K_EXEC30` 的 24H 组没过线而不登记）：
  1.3595 / 1.1537 / 1.1722 / 0.8560 / 2.121-1.226-1.015（1.107）/ -26.81% / -14.18% / 53.9× / 0.099 / 近 10 折 1.665 / 对 `p23_ref_t3_dev` 的 |ρ| 0.058。
- **`K_ADAPT30` 过线 0 / 1、`Adapt_best` = 无**（`reports/indep_ai/phase30_adapt/trigger.{json,md}`，只写一次）：① 物理 ✗（M3 相对对照 -0.185 < 0.15，老化落差
  只收窄 5.9% < 25%；五窗之和 -26.81% 严格优于对照 -27.05% ✓）；② 稳健 ✗（六时点中位 1.1722 ≤ 1.176、最差时点 0.856 < 0.95）；③ 底线 ✗（UTC 00 1.3595 < 1.644、
  0.15% 档 1.1537 < 1.46；换手 53.9× ✓、极差 0.099 ✓、|ρ| T3 0.058 ✓）。T3 参照可判定。→ `p30_q4_adapt` 不触发、不补跑；与 Track 1 一起，`Q_v4` 只剩 Track 3 一条触发路径
  （过线 < 2 → `p30_q4_combo` 也不可能触发）。
- 顺带记两处与计划不同、但不影响任何数值的事实：链条以计划任务启动时优先级类读取为 0x0（伪句柄截断，仅日志记录失真，训练进程实际按 Task Scheduler 的
  BelowNormal 运行——与阶段二十八同一启动方式，耗时口径可比）；Stage 2A 的 `summary.md` 里新增的「拟合段指数时间衰减权重」小节只在树模型上出现
  （MLP 的逐折登记在 `cost_aware` 块，JSON 里有、`summary.md` 不另开小节）。

### 追加 4 · Track 3 落盘：`p30_mlp_film_ctx`、融合 `p30_blend_film_raw`、两格与 `K_FILM30`；DSR 体检重生成（2026-12-29）

- **`p30_mlp_film_ctx`**（`model.kind: mlp_film_ctx`：M0 主干 + 跨币种截面上下文残差 + FiLM 体制调制，恰 10,501 个参数，其中新增部件 864 个 = `cs_alpha` 96 + γ / β 的
  `Linear(5 → 128)` 768；21 折 × 9 种子，`--workers 3`，fold_cache）：2026-12-29 07:37:07 启动、15:57:32 落盘，elapsed 30,025 秒（8 小时 20 分），逐次拟合比
  `p30_mlp_adapt` 慢 14% ~ 21%（三个 worker 的逐次耗时比中位 1.21 / 1.20 / 1.14）。最佳轮中位 4（1 ~ 30），31 次在第 1 轮即最佳、178 次早停；同口径验证段主头损失中位
  0.3033（`p23_mlp_base_v2` 0.3039）。读数（UTC 00 0.08% / 0.15% / 六时点中位 / 最差时点 / 六个相位 0-4-8-12-16-20 时 / M1-M2-M3（落差）/ 五窗之和 / 日线最大回撤 /
  年化单边换手 / 种子组极差 / RankIC / 近 10 折）：1.3238 / 1.0692 / 1.2170 / 0.9783 / 1.324-1.252-0.978-1.195-1.028-1.239 / 1.176-1.772-1.056（0.119）/ -23.60% /
  -13.79% / 78.4× / 0.512 / 0.0945 / 1.819；对照 `p23_mlp_base_v2` 1.2441 / 0.9632 / 1.1904 / 0.8707 / 1.244-1.137-0.956-1.266-0.871-1.301 / 1.470-1.963-0.612（0.858）/
  -20.80% / -13.73% / 76.0× / 0.099 / 0.0963 / 1.533。六个相位里四个升高（00 / 04 / 08 / 16 时）、两个降低（12 时 1.195 对 1.266、20 时 1.239 对 1.301）；
  **老化落差 0.858 → 0.119（季末 M3 0.612 → 1.056）是本阶段唯一把落差压平的对象**；代价是种子组极差 0.099 → 0.512（三个集成组 UTC 00 为 1.468 / 0.955 / 1.324）、
  五窗之和 -23.60% 对 -20.80%。
- **FiLM 诊断**（`summary["film_ctx"]`，测试段 103,572 个截面）：调制量 γ 全体均值 -0.019（时序标准差 0.010）、β 均值 -0.007（0.003）——在 0.5·tanh 的 ±0.5 值域里只占
  2% ~ 4%，**FiLM 调制几乎不出力**；按原始上下文分组：波动突变（`mkt_vol_ratio ≥ 1`，35,982 个截面）γ -0.0125 / β -0.0061 对非突变（67,590）γ -0.0220 / β -0.0070，
  V 反广度 > 0.7（35,685）γ -0.0194 / β -0.0063 对 < 0.3（39,672）γ -0.0158 / β -0.0068——组间差都在 0.01 以内；截面上下文门 `cs_alpha` 绝对均值的中位 0.0172
  （0.0043 ~ 0.1674），逐截面最大绝对值的中位 0.0603（最大 0.699）。c_t 跨币共享，截面标准差恒为 0（设计如此，只报时序标准差）。
- **融合 `p30_blend_film_raw`**（`p23_lgbm_base_v2` × `p30_mlp_film_ctx`，零重训）：1.3068 / 1.0906 / 1.1433 / 0.8710 / 2.001-1.223-0.975（1.026）/ -28.45% / -15.15% /
  62.5× / 0.089 / RankIC 0.1011 / 近 10 折 1.856；对照 `p23_blend_base_v2_r1` 1.5524 / 1.2957 / 1.1060 / 0.8566 / 2.179-1.550-1.221（0.957）/ -24.27% / -12.41% / 64.4× / 0.116 / 0.1030 / 1.862。
  UTC 00 两档都低于对照（-0.246 / -0.205），六时点中位 +0.037。
- **两格**（`reports/indep_ai/phase30_film/runs/`）：`p30_blend_film_d_only`（融合 + 路径 D 0.5×）1.2889 / 1.1047 / 六时点中位 1.1337 / 最差 0.9093 / 五窗之和 -27.67% /
  换手 53.4× / 极差 0.110 / 对 `p23_ref_t3_dev` 的 |ρ| 0.086；`p30_blend_film_reg_d`（另加 `R0_DEF`）1.3524 / 1.1700 / 1.1288 / 0.9327 / -28.52% / 49.9× / 0.090 / 0.082。
- **`K_FILM30` 不过线（`K_FILM30_passed` = False）、`Film_best` = 无**（`reports/indep_ai/phase30_film/trigger.{json,md}`，只写一次）：① 单模纯净胜出 = True（六时点中位
  1.2170 > 1.1904 ✓，五窗之和 -0.2360 对 -0.2080 ✗，两式取或）；② 融合格过线 0 / 2（`d_only` / `reg_d` 的 UTC 00 1.2889 / 1.3524 < 1.644、六时点中位 1.1337 / 1.1288 < 1.20、
  0.15% 档 1.1047 / 1.1700 < 1.46；换手、极差、|ρ| 三条都过）；两式须同时成立 → 不过线。T3 参照可判定。→ `p30_q4_film` 不触发、不补跑。
- **三个触发器都不过线**（`K_EXEC30` 0 / 4、`K_ADAPT30` 0 / 1、`K_FILM30` 0 / 2）→ Track 4 的条件运行 `p30_q4_exec` / `p30_q4_adapt` / `p30_q4_film` / `p30_q4_combo` 及其衍生的
  `p30_q4_best_mk` / `p30_q4_best_5y` 一场都不跑；容量审计按口径 K30-18 回落到 `p29_q3_barbell`。
- **DSR 体检重生成**：链条脚本的跳过条件写错（`summary.json` 已存在即跳过），链条在 16:12 跳过了这一步；我于 16:18 手工重跑 `scripts/audit_dsr_history.py`
  （10 秒）：试验池 122 场（阶段二十九的 117 场 + 本阶段 5 场：`p30_lgbm_q21_hl540`、`p30_mlp_adapt`、`p30_blend_adapt_r1`、`p30_mlp_film_ctx`、`p30_blend_film_raw`；
  两场 63 折与两场交叉融合诊断按登记口径不入池）、`n_raw` 366、`n_eff` 3.1054（上一次 3.1433）；体检名单 10 条在 `DSR(N_eff)` 下仍 8 / 10、三个集成组全过 2 条，
  `DSR(N_raw)` 0 / 10。只读体检，不构成任何判定。

### 追加 5 · Track 4 机械判定、横向对比在真实入库输入上的通读与对比代码修订、配置索引（2026-12-29）

- **Track 4 机械判定**（`scripts/run_phase30_track4.py --plan`，三份 `trigger.json` 落盘后只读）：`K_EXEC30` 0 / 4（`Exec_best` 无）、`K_ADAPT30` 0 / 1（`Adapt_best` 无）、
  `K_FILM30` 0 / 2（`Film_best` 无）→ 六个条件场 `p30_q4_exec` / `p30_q4_adapt` / `p30_q4_film` / `p30_q4_combo` / `p30_q4_best_mk` / `p30_q4_best_5y` 全部 `not_triggered`，
  已落盘的 `Q_v4` 运行 0 场（触发与落盘逐项相符）；没有运行 `--make-configs`、`configs/joint/` 里没有阶段三十的配置、`P30_JOINT_CONFIGS` 保持空登记。容量审计对象按口径 K30-18
  回落到 `Q_v3` 旗舰 `p29_q3_barbell`（与阶段二十九同一对象、同一笔账本：g3 组基准档 3,765 笔成交，各档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.128 / 1M 0.181，
  容量上限 668,758 U——这不是阶段三十新增的容量证据）。
- **横向对比的干跑通读**（`compare_p30.build_p30_report` 在真实入库输入上按登记的 Bootstrap 设置完整构建一次，输出只写到仓库外的草稿目录，没有落盘）：构建 114 秒、
  Markdown 351 行、GFM 表格检查通过；25 个独立 AI 线对象（5 个参照 + 2 场对角格 + 2 场交叉融合 + 2 个交叉格 + 4 个 Track 1 格 + 3 场 Stage 2A + 3 个 Stage 2B 对象 +
  3 个 Track 3 对象）与 3 个 `Q_v3` 基线的登记核对全部通过，420 条日收益序列封存核验零越界（最晚末日 2026-05-31），三份落盘触发判定与重算逐项一致，账务恒等式最大误差
  1.05e-13，`Q_v3` 引用值全部一致；容量审计按回落对象渲染、两份产物的 GFM 表格检查通过。
- **干跑抓出并修掉的五处对比代码问题**（全部是报告层代码，正式报告尚未生成；不改任何已入库数字）：
  1. 融合运行的 `summary.time_decay`：原核对要求融合运行的逐折时间衰减登记为空，而 `p30_blend_adapt_r1` 带着一块 `n_runs` 189、半衰期 540 的登记——这是 `pipeline`
     对带半衰期的 LightGBM 正文配置照常汇总**复用来源**逐折登记的结果（`p30_lgbm_q21_hl540` 的 189 折），与 A 侧源自己的 `summary.time_decay` 逐位相同；口径 K30-6 本来
     就让半衰期在打开时进入 `--blend-preds` 的复用签名，融合是「继承」而不是「训练」。核对改为「为空，或逐位等于 A 侧源的登记」（`blend_decay_ok30`，单测覆盖）。
     如实披露：`p30_blend_adapt_r1/summary.md` 因此也渲染了「拟合段指数时间衰减权重」小节，它描述的是 LGBM 一侧的源运行，融合本身零训练；已入库产物不改。
  2. 不叠加 Regime 的格（`p30_blend_film_d_only`）：引擎里 `regime_scale_mode` / `regime_defillama_lag` 两个键都是 `None`（开关关闭的登记值），原核对按矩阵的 `off` 字面比对；
     改为关闭时按 `None` 比对。
  3. T3 参照状态一行原来打印触发判定里的 `status`（可判定时登记为 `None`）而显示成「—」；改为「可判定（来源）」并在缺证时写原因。
  4. `K_ADAPT30` 与 `K_FILM30` 两张门禁表的表头有重名列（数值列与 ✓ / ✗ 列同名），按 ① / ② / ③ 标注。
  5. 近期窗没有候选时的「五条晋级门禁 （近期窗没有候选），全过 没有」改为「五条晋级门禁：近期窗没有候选，无从判定」。
  修订后 14 条快速用例与 1 条联合冒烟用例（CPU，29 秒）通过。
- **配置索引**：`configs/indep_ai/README.md` 新增阶段三十节（9 份配置一行一读数、零重训格清单，全部读数由脚本从入库 `summary.json` 生成，`docs_p30_readme.py` /
  `write_readme_sections.py` 在草稿目录）；`configs/joint/README.md` 新增 Track 4 节（六个条件场全部不触发、触发时的机械路径、对比入口）。顺带发现一处既有问题、本轮不改：
  `configs/indep_ai/README.md` 阶段二十六 ~ 二十九节的 26 行表格单元里有未转义的 `|ρ|`，GFM 会把这些行拆成多列（阶段三十节的行已转义）；是否回修留研发团队裁定。
- **耗时口径**（计划任务 BelowNormal 优先级，与阶段二十八同一启动方式）：Stage 2B 6 小时 51 分、Track 3 8 小时 20 分（逐次拟合比 Stage 2B 慢 14% ~ 21%），链条合计
  15 小时 36 分（56,186 秒，含两段 `--track` 的 10 分 + 15 分）；逐折耗时与 GPU 利用率抽样（16% ~ 38%、三进程 4.1 ~ 4.3 GB / 6 GB、CPU 48%）记在追加 3 / 4 与本节。


### 追加 6 · Step 5 收口：Gate 1 记录、正式横向对比与容量审计、全量档与提交清单（2026-12-29）

- **提交清单**（`git log fd5bf35..HEAD`）：`d136807`（Step 0 原件与登记）、`59f4b41`（D01 / D02）、`863ce3f`（Track 0B / Track 1 + 训练路径代码定稿）、`5d22ca6`（Stage 2A + 配置 + Track 4 联合层代码）、`bc47f67`（Stage 2B）、`26d4e72`（Track 3 + DSR 重生成）、`94cc40a`（Track 4 机械判定、对比代码干跑修订、配置索引、追加 5）、`9fa7726`（正式横向对比与容量审计；全量档所在的提交）与最后的文档提交（`AGENTS.md` 阶段三十段落、`PROGRESS.md` 行与收工记录、本节）。
- **Gate 1 记录** `outputs/_gate1/p30.json`（格式 v4，`scripts/compare_phase30.py --record-tests … -- -m "not historical" -n 3 --dist loadgroup -q`，经一次性计划任务无窗口启动）：在游离 HEAD 的干净检出 `94cc40a` 上跑出，2933 passed、0 failed、0 error、0 skipped，pytest 28 分 35 秒；应收 / 实跑测试 ID 逐条对账，Ruff 只剩锁定区的 6 条既有 B905。正式报告由该记录生成（`--gate-1 passed --test-record … --capacity-audit`）：`reports/joint/phase30_arch_v3_adaptation_exec/comparison.{md,json}` 与 `capacity_audit.{md,json}`，逐字节复现用例（`historical` 两条）在报告落盘后跑过（2 passed，2 分 37 秒；其中落盘触发核对用例的封存记录条数断言在零触发下为空集，改为子集断言——只动这一条 `historical` 用例，不在 Gate 1 范围内，Gate 记录不受影响）。
- **全量档**（计划任务、运行期间仓库不动）：2953 passed, 107 skipped，36 分 20 秒（`9fa7726` 的干净检出；skipped 全部是按封存红线不读取的 `historical` 复现用例，不计入 passed）。
- **正式报告通读**：首页四问、判决一览、D03 四项体检、Track 0B / 1 / 2 / 3 各节、Track 4、第七项观察、核对与注意逐节读完；核对块的数字——420 条日收益序列、28 / 28 份输入留有封存核验记录、最晚末日 2026-05-31、账务恒等式最大误差 1.05e-13、三份触发判定与重算一致——与干跑逐值相同；GFM 表格检查通过。结果一句话：三个触发器都不过线（`K_EXEC30` 0 / 4、`K_ADAPT30` 0 / 1、`K_FILM30` 0 / 2），`Q_v4` 零触发，容量审计回落 `p29_q3_barbell`（668,758 U）；本阶段唯一压平季度内老化落差的是 `p30_mlp_film_ctx`（0.858 → 0.119），代价是种子组极差 0.099 → 0.512，而 FiLM 调制本身几乎不出力（γ 均值 -0.019）。不提名。
- **留研发团队裁定**：统一 P0 执行基线四开关是否设为代码默认；融合运行继承的 `summary.time_decay` 登记口径；`configs/indep_ai/README.md` 既有 26 行未转义竖线是否回修；链条脚本 DSR 跳过条件写错一事已手工纠正、脚本不在仓库里；Debt-4 / Debt-5 / Debt-1-2 三条线在开发窗上的证伪结论如何回写研究纲领 v3.0。
