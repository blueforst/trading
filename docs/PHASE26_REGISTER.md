# Phase 26 事前登记：干净版 Carry 10%、慢周期 72H / 168H 异构 AI、无监督 PCA / OU 统计套利、5 年全历史 `Q_v2 / Q_v3` 大考与容量审计

> 登记时间：2026-12-26（开工前，先于任何业务代码、训练与回放）｜基线提交：`579746f`
> （`main`，Phase 25 `feat/p25-orthogonal-pillars-qv3` @ `6ab5e5f` 的 `--no-ff` 合并提交；合并前 `main`、`origin/main` 与合并基都是 `d1b3baa`，
> 合并提交的树与 `6ab5e5f` 逐字节相同）｜分支：`feat/p26-slow-statarb-carry`。
> 设计依据：研发团队随任务下达的《Phase 26 任务规格书》（v2.0 · 12 小时版，原件入库为 `docs/PHASE26_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase26_matrix.yaml`（原件入库为 `docs/phase26_matrix.yaml`）与执行指令 `PHASE26_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE26_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、过线判据与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、代码接线点的阅读、本机状态检查），没有训练、没有回放、
> 没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-26）

- **合并**：按任务书「前置合并」把 `feat/p25-orthogonal-pillars-qv3`（`6ab5e5f`，研发团队终审验收全票通过）以 `--no-ff` 合入 `main`，
  合并提交 `579746f`（合并后断言 `HEAD^{tree}` 与 `6ab5e5f^{tree}` 相同），推送 `origin/main`（`origin/main = 579746f`）；合并提交的树与
  Phase 25 收工时跑过全量档的提交逐字节相同（阶段二十五：2622 passed、107 skipped），所以不另跑合并后的全量档。随后从 `579746f` 切出
  `feat/p26-slow-statarb-carry`。
- **工作副本**：本轮直接在主检出 `E:\E_workspace\trading` 上工作，不另建 worktree（理由同阶段二十五登记第 0.1 节：同卷硬链接镜像在本机 HDD 上
  要数小时，目录联接会让 `Path.resolve()` 穿透到主检出）。开工时 `ListSessions` 里没有别的活动会话，没有在跑的 python 进程，计划任务列表里没有
  本仓库相关的残留任务。每次长任务（测试档、正式实验）前后记录 `HEAD` 与工作树状态作校验。
- **登记之前的只读核对**（任务书第 0 / 1 / 2 节引用的数字对入库文件逐项一致）：
  - `p25_carry_base_5y`（`reports/carry/phase25_carry_5y/segments.json`）：基准档 5 年 `+25.04%`、早期 `+15.40%`、近期 `+8.35%`，日线最大回撤
    `-0.16%`，净夏普 `6.364`，最低保证金率 `28.36%`，保证金减半 `10` 次，缺线强平 `0` 次、紧急基差退出 `0` 次；`0.15%` 压力档 5 年 `+23.59%`。
  - `p25_carry_econ_5y`：5 年 `+32.87%`、早期 `+20.29%`、近期 `+10.46%`，缺线强平 `3` 次、保证金减半 `60` 次、最低保证金率 `25.04%`。
  - 独立 AI 线 `0.08%` 档跨组中位净夏普：`p23_lgbm_base_v2` `1.248`、`p23_mlp_base_v2` `1.244`、`p23_blend_base_v2_r1`（`BL_28_R1`）`1.552`
    （种子组极差 `0.116`、年化单边换手 `64.4×`）。
  - 阶段二十五登记第 1 节已对入库汇总核实过的联合层数字沿用：`p24_q_regd_10_net`（`Q_v2`，913 天）`0.08%` 档 `2.3087`、年化收益 `42.68%`、
    日线最大回撤 `-11.73%`、`0.15%` 档 `2.0407`、触价 Maker `2.375`；`p24_q_base_a3` `1.7520`。DSR 试验池 92 场、`N_eff` `2.9957`。
  - 阶段二十五的三条独立赛道结果：中市值最佳 `0.314`、短周期最佳格 `0.607`（均已否决，本轮不重复）。

### 0.2 研发团队对 Phase 25 的验收与裁定（执行指令开头一段，照录）

研发团队已完成对 Phase 25（`feat/p25-orthogonal-pillars-qv3` @ `6ab5e5f`）的终审验收，结果 **全票通过**，并对 `PHASE25_REGISTER.md` 第 8 节
6 项事项作出书面裁定：

1. 批准将 `feat/p25-orthogonal-pillars-qv3`（`6ab5e5f`）合入 `main`；
2. `K_CARRY` ⑤ `≥ 40%` 确系我方事前写高，Phase 25 原结果不改判，本轮 Track 1 用自洽门槛验证不碰 Top-30 的干净版 `Carry 10%`；
3. 短周期 8H/4H **正式否决、不另立项降门槛**；流动性参与度硬帽维持默认关闭；`N_eff = 2.9957` 仅作试验池分散度观察；
   `segments.md` 原始键名保留；统一 P0 基线不改代码默认。

## 1. 背景与基线事实

- **Carry 的现状**：现役 `T3_ASVOL` 的 Carry 腿（月度 Top-15 成熟配对池、最多 5 对 × 9% = 45% 现货、入场 `0.15 / 0.15`、离场 `0.05`）在 5 年上
  `+25.04%`、回撤 `-0.16%`、最低保证金率 `28.36%`；阶段二十五的 `p25_carry_econ_5y` 把入场降到 `0.10 / 0.10`、离场 `0.03` 的同时在币池与现货上限上
  一并放宽（Top-30 / 8 仓 / `60%`），5 年 `+32.87%` 但换来 3 次缺线强平、60 次保证金减半、最低保证金率 `25.04%`，且事前门槛把保证金率写在了
  `40%`（高于基准自身）。本轮 Track 1 把「降入场线」与「扩币池 / 现货上限」拆开，只验证前者。
- **独立 AI 线的换手 / 极差平台期**：24H 标签上，LGBM 28 维与多任务 MLP 28 维单跑都是 `1.25` 左右，异构融合 `BL_28_R1` 到 `1.552`、极差 `0.116`；
  4H / 8H 短周期在阶段二十五塌方（最佳 `0.607`，开仓门槛在短周期分数上很少过线，平均总敞口 1.3% ~ 5.0%）。本轮反向拉长到 72H / 168H。
- **联合账户的验证窗**：现役 `Q_v2`（`p24_q_regd_10_net`）只在近 913 天上验证过；`outputs/p25_dev_carry_5y_panels` 已覆盖
  `2020-07-01 ~ 2026-05-31 23:00 UTC`，独立 AI 线的 21 折组级预测覆盖 `2021-03 ~ 2026-05`，可以把联合系统拉通到完整 5 年（1,918 天）。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - 独立 AI 线的标签由锁定的 `dataset.py::forward_labels(dense, sym, hour, hold_hours)` 现算，没有预置的标签列；`forward_aux_labels` 的全部调用点
    传的都是 `window=params.window.hold_hours`；`strict_v2` 的切分右端按 `label_reach = max(label_horizon_hours, hold_hours, 24, 辅助头跨度)` 截断。
    `folds.purge_hours >= max(H, 24)` 的显式校验只在 `model.params.label_horizon_hours` 打开时触发，本轮按矩阵把 `purge_hours` 写成 72 / 168。
  - 成本感知训练只定义在 D0 规则上（每日 UTC 00 决策、`cs_demean`、`decision_hours = 24`），主动调仓日历（`decision_stride_days > 1`）只配纯监督
    路径与零重训回放。
  - 零重训格运行器（`src/indep_ai/cells.py` 的 `Cell23` / `Cell25`）没有步长键：`decision_stride_days` / `decision_day_phase` 目前只是训练运行的配置键。
    本轮的 `p26_h72_blend_s3_reg` / `p26_h168_blend_s7_reg` 需要新增带步长键的格定义。
  - 组级复用与融合要求两个源的 `data / universe / folds / window / model / seeds` 六段一致（融合允许 `model.` 与 Batch 2 特征组不同），所以 72H / 168H
    的运行只能与同跨度的运行融合。
  - `src/carry/pipeline.py` 的阶段标签、分档逐小时账本落盘与相对仓根路径目前只认 `p25_` 前缀；Carry 的三段指标与触发判定在
    `src/joint/compare_p25.py`（`carry_inputs(root, runs=..., segments=...)` 可传参复用）。
  - 联合层只有 Phase 25 的 `extra_ai_legs`（同 `window.hold_hours`）；`src/stat_arb/` 是全新的纯规则子包，月度成熟 Top-20 币池须在本包内独立实现
    （仓库里没有可共享的下层币池模块，`src/basis_ls/universe.py` 与 `src/rule_exp/world.py` 是两份逐位一致的移植）。
  - 「1H 触价回退 Maker」撮合只在联合层 `quad_pillar.py` 里实现，下层没有等价物，`src/stat_arb/` 需按同一规则独立实现。
  - 登记册（只在慢档用例里强制）：`tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀表与逐阶段清单、`tests/test_phase12a_quad_and_tcn.py` 的
    `JOINT_MODULES` / `JOINT_ALLOWED` / `configs/joint/` 精确集合、`src/indep_ai/dsr.py` 的 `PHASES` 及其尾部断言、`tests/test_phase11_dual_audit.py` 对全部
    `configs/**/*.yaml` 与 `src/**/*.py` 字符串常量的红线日期扫描。

## 2. 红线与铁律

- **盲测集绝对封存**：`2026-06-01 00:00 UTC` 起的全部数据（封存盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+`）一个字节不读；
  全部面板物理止于 `2026-05-31 23:00 UTC`；`blind_test_unseal: false`。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、
  `configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **AST 字面量红线**：`src/stat_arb/`、`src/indep_ai/`、`src/portfolio/`、`src/carry/` 的任何文件（含 docstring 与注释）不出现 `src.joint` /
  `src.data_ext` 字面量；`src/stat_arb/` 只导入标准库、`numpy`、`polars`、`src.config`、`src.judge`。
- **默认关闭、零回归**：全部新开关代码缺省关闭，全关时 Phase 9 ~ 25 与 Phase 12-A / 12-B 的已入库结果逐位零回归。
- **零调参、各只跑一次**：每场正式实验（训练、格、联合运行、审计）只跑一次；看到任何结果之后不改阈值、不换种子、不追加未登记的实验。
  条件触发的运行未达触发条件**严禁补跑**，达触发条件**必须跑齐**；未过独立门槛的支柱**不进 `Q_v3`**。
- **绝不重复已证伪路线**：Phase 6 `O1`、Phase 15-A `CS_BASIS`、Phase 19-R `R1/R2/R3`、Phase 25 中市值 Rank 21–55 与 4H / 8H 短周期。
- **资源红线**：GPU 训练期间本卡不同时跑测试或其他训练；联合运行在建世界阶段至多 2 个进程并发（5 年大窗串行）；每完一轨立即提交并推送。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。


## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存、窗口与通用常数（`phase26_matrix.yaml` 的 `seal_policy` / `runtime_budget`）

| 项 | 取值 |
| :--- | :--- |
| 开发池右端 | `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00`；全部轨道零读取 |
| AI 线窗口 | 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，`strict_v2`，9 种子 3 组（`[42, 1042, 2042]` / `[1024, 2024, 3024]` / `[2026, 3026, 4026]`） |
| 联合账户窗口 | 近期 `2023-12-01 ~ 2026-05-31`（913 天）；完整 5 年 `2021-03-01 ~ 2026-05-31`（1,918 天）；早期段 `2021-03-01 ~ 2023-11-30`、近期段 `2023-12-01 ~ 2026-05-31` |
| 成本档 | 基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`；另报 Maker 档（联合层与统计套利的 Maker 档用 1H 触价回退撮合） |
| 工期 | 12 小时预算、规划墙钟约 9.0 小时；必跑 GPU 训练 2 场；联合运行建世界阶段至多 2 个进程并发 |
| 配对 Bootstrap | 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间 |

### 3.2 Track 1 · 干净版 Carry 10%（规格书第 1 节）

两场都复用 `outputs/p25_dev_carry_5y_panels`（`2020-07-01 ~ 2026-05-31 23:00 UTC`，不重新导出），除下表九个键与 `run.name` 外与
`p25_carry_base_5y` 的配置逐键相同（规则常数零魔改：`entry_basis_min: -0.0010`、`exit_ann_fund_3d: 0.0`、`min_hold_hours: 72`、
`emergency_basis_abs: 0.03`、`stale_hours: 24`、`eval_hours: 8`、账户 `max_futures_leverage: 2.2` / `margin_ratio_floor: 0.30`、成本段相同）：

| 运行 ID | `top_n` | `min_perp_adv_usd` | `min_spot_adv_usd` | `entry_7d` / `entry_3d` | `exit_7d` | `max_positions` | `pair_spot_weight` | `max_total_spot_weight` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p26_carry_t15_econ10` | 15 | 50,000,000 | 20,000,000 | 0.10 / 0.10 | 0.03 | 5 | 0.09 | 0.45 |
| `p26_carry_t20_econ10` | 20 | 30,000,000 | 15,000,000 | 0.10 / 0.10 | 0.03 | 6 | 0.08 | 0.48 |

**`K_CARRY26`（五条全满足；两场都过取 5 年累计净收益高者为 `Track1_best`）**，相对 `p25_carry_base_5y`：
① 早期段累计净收益严格高于 `+15.40%`；② 近期段累计净收益严格高于 `+8.35%`；③ 5 年全期提升 ≥ `+2.5 pct` 且 `0.15%` 压力档 5 年累计净收益
严格高于 `+23.59%`；④ 5 年日线最大回撤 ≤ `1.0%`、5 年净夏普 ≥ `4.5`、缺线强平 `= 0`、紧急基差退出 `= 0`；⑤ 最低保证金率 ≥ `27.0%` 且 5 年保证金
减半次数 ≤ `25`。

### 3.3 Track 2 · 慢周期 72H / 168H 完整异构矩阵（规格书第 2 节）

| 档 | `window.hold_hours` | `window.label_clip` | `folds.purge_hours` | `trading.decision_hours` |
| :--- | ---: | ---: | ---: | ---: |
| 72H | 72 | 0.40 | 72 | 24 |
| 168H | 168 | 0.50 | 168 | 24 |

矩阵（`docs/phase26_matrix.yaml` `track2_slow_horizon_ai`）：训练 `p26_h72_lgbm_28` / `p26_h72_lgbm_pm` / `p26_h72_mlp_28` / `p26_h168_lgbm_28` /
`p26_h168_lgbm_pm` / `p26_h168_mlp_28`；融合 `p26_h72_blend_28`（`h72_lgbm_28 + h72_mlp_28`）、`p26_h168_blend_28`（`h168_lgbm_28 + h168_mlp_28`）；
零重训格 `p26_h72_blend_reg_d`（D 0.5 / stride 1 / R0_DEF）、`p26_h72_blend_s3_reg`（A / stride 3 / R0_DEF）、`p26_h72_lgbm_pm_reg_d`（D 0.5 / 1 / R0_DEF）、
`p26_h168_blend_reg_d`（D 0.5 / 1 / R0_DEF）、`p26_h168_blend_s7_reg`（A / stride 7 / R0_DEF）、`p26_h168_lgbm_pm_reg_d`（D 0.5 / 1 / R0_DEF）。
MLP 两场都是 `mlp_multitask` 28 维、单时点 `utc00` 成本感知、`--workers 3`、`fold_cache: true`；GPU 超时保护 2.5 小时 / 场。

**`K_SLOW`（五条全满足）**：① `0.08%` 档跨组中位净夏普 ≥ `1.15`；② `0.15%` 档 ≥ `1.00`；③ 近 10 折（`2023-12 ~ 2026-05`）`0.08%` 档净夏普 ≥ `0.85`；
④ 年化单边换手 ≤ `45×`；⑤ 与 24H `REGIME_D` 的 21 折日收益相关性跨组中位 `|ρ| ≤ 0.65`。`Track2_best` = 满足者中 `0.08%` 净夏普最高且极差 ≤ `0.30` 者。

### 3.4 Track 3 · 无监督统计套利（规格书第 3 节）

- **信号参数**（`signal_params`）：PCA 窗口 168h、有效柱 ≥ 152、在池币 ≥ 6、1H 收益截断 `±25%`、零截距 OLS、OU 半衰期区间 `[6h, 72h]`、s-score 截断
  `±5`、截面去均值。
- **信号 A `pca_z`（K ∈ {1, 3}）**：窗口内取截断后的 1H 对数收益矩阵 `R_t ∈ R^{168×N}`，列标准化后做相关矩阵特征分解得前 K 个特征组合收益
  `F_t`；零截距 OLS `ε_j = R_j − F β_j`，累计特质偏离 `X_{t,167,j} = Σ_u ε_{t,u,j}`，`s_j = clip((X_167,j − μ_X,j) / (σ_X,j + 1e-8), −5, 5)`，
  截面去均值 `z_j = s_j − s̄_t`。
- **信号 B `pca_ou`（K = 3）**：在 `X_{t,0..167,j}` 上拟合 `X_u = a_j + b_j X_{u−1} + η_u`；仅当 `0 < b_j < 1` 且 `τ_{1/2} = −ln2 / ln b_j ∈ [6h, 72h]` 时取
  `μ_OU,j = a_j / (1 − b_j)`、`σ_eq,j = std(η) / sqrt(1 − b_j²)`，`s_j = clip((X_167,j − μ_OU,j) / (σ_eq,j + 1e-8), −5, 5)`；不满足门控的币记 0（不开新仓），
  最后对非零币做截面去均值。
- **信号 C `vol_mr`**：过去 72h 收益减去当期币池中位收益后除以 168h 实现波动率并截面标准化（纯对照基准）。
- **交易参数**（`trading_params`）：`entry_z: 1.50`、`exit_z: 0.50`、`max_hold_hours: 168`、`funding_filter_24h_cap: 0.0008`、`target_vol_ann: 0.15`、
  `n_eff: 6.0`、`max_single_weight: 0.15`、`net_exposure_cap: 0.10`、`max_gross_leverage: 1.00`、`rebalance_deadband: 0.03`、`stale_hours: 24`；
  20 日组合波动缩放（`0.25 ~ 1.00`）。信号只读 `[t − 168h, t − 1h]`。
- **状态机**：空仓 `z ≤ −1.50` 开多、`z ≥ +1.50` 开空；持多 `z ≥ −0.50` 平仓、`z ≥ +1.50` 反手；持空 `z ≤ +0.50` 平仓、`z ≤ −1.50` 反手；
  逆向资金费负担 ≥ `8 bps/24h` 拦新开；最大持有超时强平 168h；账务恒等式误差 ≤ `1e-12`；输出 5 档成本 + 1H 触价回退 Maker。
- **运行**：`p26_statarb_pca1_24h`、`p26_statarb_pca3_24h`、`p26_statarb_pca3_8h`、`p26_statarb_ou_pca3_24h`、`p26_statarb_vol_mr_24h` 五场 5 年回测，
  最佳场 `p26_statarb_best_reg`（+ 外部 `R0_DEF`）；窗口 `2021-03-01 ~ 2026-05-31`，面板 `outputs/p13a_dev_panels/panel`，Top-20 标准币池。
- **`K_STATARB`（五条全满足）**：① 5 年全期 `0.08%` 净夏普 ≥ `0.85`；② 近期段 `0.08%` 净夏普 ≥ `0.70`；③ 5 年日线最大回撤 ≤ `18.0%` 且 `0.15%` 档 5 年
  净夏普 ≥ `0.55`；④ 年化单边换手 ≤ `80×`；⑤ 与 24H `REGIME_D`（21 折全窗）和 `p23_ref_t3_dev`（近期 913 天）的日收益相关性均 `|ρ| ≤ 0.30`。

### 3.5 Track 4 · 完整 5 年 `Q_v2` 大考、双窗 `Q_v3` 与容量审计（规格书第 4 节）

- **Track 4A（必跑，串行）**：`p26_t3_5y`（5 年纯开发窗 `T3_ASVOL`，另出早期段分支柱因果 Pack M 三分位只读复核表
  `reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.{md,json}`）、`p26_q_base_a3_5y`（`T3_ASVOL` + `0.60×` `p13a_base` + `all_perp_deleverage`，
  不轧差、理想 Maker）、`p26_q_v2_5y`（`T3_ASVOL` + `1.00×` `p23_blend_base_v2_r1` × `p23_db03_d_r0def` + `internal_netting: true` +
  `all_perp_deleverage` + `bar_touch_fallback`）；面板 `outputs/p25_dev_carry_5y_panels`；拆报早期段 / 近期段 / 5 年全期 / 519 · LUNA · FTX 三大崩盘切片。
- **Track 4B（条件触发）**：`p26_q3_carry`（`K_CARRY26` 过线：`Q_v2` 的 Carry 换成 `Track1_best`）、`p26_q3_slow`（`K_SLOW` 过线：挂载
  `slow_ai = Track2_best`，`0.50×` 预算）、`p26_q3_statarb`（`K_STATARB` 过线：挂载 `statarb = Track3_best`，`0.50×` 预算）、`p26_q3_full`
  （≥ 2 轨过线：全部过线支柱合体）、`p26_q3_best_mk`（存在任一 `p26_q3_*`：胜出 `Q_v3` 的触价 Maker 核验）、`p26_q3_best_5y`（胜出 `Q_v3` 在完整 5 年窗）。
  近期窗对照 `p24_q_regd_10_net`，5 年窗对照 `p26_q_v2_5y`。
- **Track 4C（必跑）**：对现役最强联合原型（晋级 `Q_v3` 或 `p24_q_regd_10_net`）的 913 天逐笔成交明细，按 `1,000 / 10,000 / 100,000 / 500,000 /
  1,000,000 USDT` 五档统计单量占当小时 1H 市场成交额的占比 `p = Q_order / V_{t,s}`（P50 / P95 / P99 / Max、`p > 1%` 与 `p > 5%` 占比），按
  `impact = 0.50 · σ_1h · sqrt(p)`（`σ_1h` 取前 24h 因果标准差）估算每档额外年化冲击成本与扣冲击净夏普，标定净夏普衰减 ≤ `0.15` 的容量上限，
  落 `reports/joint/phase26_slow_statarb_carry/capacity_audit.{md,json}`。
- **`Q_v3` 晋级门禁（纯开发窗、不触发盲测；`promotion_gates_q_v3_dev_only`）**：① 近期 913 天 `0.08%` 净夏普 > `2.309` 且年化收益 ≥ `42.68%`；
  ② 近期 MDD 浅于 `-11.73%`（或卡玛提升 ≥ `+0.30` 且 MDD ≤ `12.0%`）；③ 近期 `0.15%` ≥ `2.05` 且触价 Maker ≥ `2.38`；④ 完整 5 年全期 `0.08%`
  净夏普 ≥ `p26_q_v2_5y` 且早期段未退步超过 `0.05`；⑤ 最低保证金率 ≥ `35%`、降杠杆触发 ≤ `6` 次（近期）、Gate 1 v4 干净通过且封存零越界。

## 4. 实验矩阵（`docs/phase26_matrix.yaml` 逐项抄录）与工程口径

### 4.1 Track 1 / Track 2 / Track 3 / Track 4

见第 3.2 ~ 3.5 节的表。触发判定的机械结果分别写 `reports/carry/phase26_carry_5y/trigger.json`（`K_CARRY26`）、
`reports/indep_ai/phase26_slow/trigger.json`（`K_SLOW`）、`reports/stat_arb/phase26_statarb/trigger.json`（`K_STATARB`）
（判据、取值、门槛、逐条通过与总判定、最佳者）。

### 4.2 工程口径（工程侧为落地而取，任务包没有写明或写法有出入；请研发团队确认）

- **K26-1 工作副本**：主检出直接工作（第 0.1 节）。
- **K26-2 Track 1 的取数**：`K_CARRY26` 的累计净收益 / 净夏普 / 日线最大回撤 / 缺线强平 / 紧急基差退出 / 保证金减半 / 最低保证金率都取基准档
  （永续单边 `0.08%`、现货 `0.10%`）的 5 年全期；「`0.15%` 压力档 5 年累计净收益」取 `0.15%` 档；三段指标沿用阶段二十五的算法
  （`src/joint/compare_p25.py` 的 `carry_segment`：各成本档逐小时账本按段起点重新基化，最低保证金率取段内持仓小时的最小值，减半次数对逐小时计数求和）。
  基准参照值由同一套函数从 `p25_carry_base_5y` 的落盘账本重算，与任务书引用值逐项相同才放行（第 0.1 节）。「5 年全期提升」= 候选 5 年累计净收益 −
  基准 5 年累计净收益；「严格高于」按 `>`；`Track1_best` = 两场都过时基准档 5 年累计净收益高的一场。
- **K26-3 Track 2 的配置来源**（只改登记的键，其余逐键继承）：
  - LGBM 28 维 = `p23_lgbm_base_v2.yaml`、LGBM P+M = `p23_lgbm_pm.yaml`，只改 `run.name`、`window.hold_hours`、`window.label_clip`、`folds.purge_hours`
    （继承 `strict_v2`、统一 P0 四开关、`execution_watch`、`run.fold_cache`、`trading.decision_hours: 24`、执行档 `db03`
    即 `entry 0.0020 / exit 0.0004 / 死区 0.03`、样本时钟 `window.decision_hours: 4`）。
  - MLP 28 维单时点 = `p23_mlp_base_v2.yaml`（`mlp_multitask` 96 → 64，时间块成本感知 `chunk_days: 20`、`lambda_fee: 0.30`、`lambda_gross: 0.03`），
    只改上述四键并删去 `model.params.trade_phases` 与 `model.params.select_by_trade`（= 单时点 `utc00` 时间块路径，训练口径与阶段二十四
    `p24_mlp_cs_attn` 相同、骨架换回多任务 MLP）；`diagnostics.training_curves: true` 保留；`--workers 3`。
  - 融合 = `p23_blend_base_v2_r1.yaml` 同样只改四键，`--blend-preds outputs/p26_h72_lgbm_28,outputs/p26_h72_mlp_28`（168H 对称）：每个决策时点两侧各做
    截面 Z-score 后 50 / 50，零重训。
- **K26-4 辅助头的跨度**：按现有代码原样运行（`forward_aux_labels(..., window=params.window.hold_hours)`）——`ret_4h_res` / `ret_12h_res` 两个头固定
  4h / 12h，`vol_24h` / `mdd_24h` 两个头在 72H / 168H 档实际是 72h / 168h 的已实现波动与最大下行（列名不变）；`strict_v2` 的
  `label_reach = max(hold_hours, 24, 辅助头跨度)` 自动盖住，无泄漏。不改 `dataset.py`。
- **K26-5 GPU 止损口径**：`--workers 3` 下每个 worker 依次跑 21 折 × 3 个种子；「前 2 折」= 全部 9 个种子的第 0、1 折完成标记都落盘时，取该时刻的墙钟
  × 21 / 2（线性外推；后段折的拟合集更大，所以这是偏保守的估计）> 2.5 小时 → 停机并保留折缓存；该场不融合、不进格、不进 `K_SLOW` 候选，
  以它为来源的融合与三个格随之不跑，不阻塞其余轨道。
- **K26-6 格的执行档与步长键**：全部格沿用来源运行的交易规则（`db03`），只改矩阵列出的键——`path: D` → `trading.resize_fraction: 0.5`；
  `stride` → `trading.decision_stride_days`（`decision_day_phase: 0`，锚点沿用回测器的 `2021-03-01 UTC`）；`regime: defensive` →
  `trading.regime_scale_mode: defensive`、`regime_defillama_lag: 1`（`R0_DEF`：`m = clip(0.50 + R, 0.50, 1.00)`，乘数序列取阶段二十三同一份
  `outputs/p23_dev_batch2_panel/market_1h.parquet`）。5 档成本 × 6 相位全量重放，格汇总的基准档保持 `0.08%`；汇总与配置快照入
  `reports/indep_ai/phase26_slow/runs/<格>/`，逐单明细留 `outputs/p26_cells/<格>/`。既有格运行器（`Cell23` / `Cell25`）没有步长键，本轮新增 `Cell26`。
- **K26-7 `K_SLOW` 的取数**：候选集 = 4 场 LGBM + 2 场 MLP + 2 场融合 + 6 个格（14 个）。①②④ 取跨集成组中位数（0.08% / 0.15% 档）；③ 近 10 折 =
  `2023-12-01 ~ 2026-05-31` 的日收益算出的净夏普，跨组中位数；⑤ 与 `p23_blend_best_regime_d`（`REGIME_D`）的 `0.08%` 档日收益按集成组代号配对、
  21 折全窗的 Pearson 相关，三个配对的 `|ρ|` 取中位数。`Track2_best` = 过线者里 `0.08%` 档跨组中位净夏普最高且种子组极差（三组净夏普
  `max − min`）≤ `0.30` 的一个；极差 ≤ `0.30` 只是进 `Q_v3` 的条件，不是五条判据之一。都不满足则 `K_SLOW` 不过线。
- **K26-8 `K_STATARB` 的候选集与取数**：候选集 = 5 场必跑运行 + `p26_statarb_best_reg` 格（6 个）；`statarb_best_run` = 5 场里 5 年 `0.08%` 净夏普最高的一场
  （格的来源）；`Track3_best` = 过线者里 5 年 `0.08%` 净夏普最高者。统计套利每档只有一条账本（没有种子组），净夏普 / 回撤 / 换手都取该档的 5 年全期；
  近期段 = `2023-12-01 ~ 2026-05-31` 的日收益；⑤ 对 `REGIME_D`（三个集成组、21 折全窗）取三个配对相关的中位数，对 `p23_ref_t3_dev` 取两个日收益序列
  重叠的近期窗（`2023-12-01 ~ 2026-05-31`）。
- **K26-9 统计套利信号的工程口径**：面板用 `polars` 读 `outputs/p13a_dev_panels/panel`（硬断言 `max(timestamp) < 2026-06-01`）；月度成熟 Top-20 币池
  按 `P13_BASE` 口径在本包内独立实现（与 `src/basis_ls/universe.py` 的移植版在合成面板上逐项一致，单测核对），决策时点 `t` 用 `t` 所在月的币池。
  1H 对数收益：相邻两根 K 线都有效才算一笔有效收益，截断到 `±25%`，无效槽位记 0（列标准化的均值 / 标准差只在有效收益上估计，窗口内有效 K 线
  < 152 根的币不参与）；在池币 < 6 个时该时点没有信号（持仓顺延）。列标准化 `(r − mean) / (std + 1e-8)`（总体标准差），相关矩阵 `Zᵀ Z / 168`，
  取前 K 大特征值对应的特征组合 `F = Z V_K`；零截距 OLS 的 `β_j = (Fᵀ F)⁻¹ Fᵀ R_j` 在截断后的（未标准化的）收益上做；`μ_X` / `σ_X` 取累计残差路径
  `X_0..X_167` 的均值与样本标准差。OU：`X_1..X_167` 对 `X_0..X_166` 带截距的最小二乘；`std(η)` 是拟合残差的样本标准差。`vol_mr`：
  `r72_j` = 窗口 `[t − 72h, t − 1h]` 内截断对数收益之和，减去在池币的中位数后除以 168h 已实现波动 `σ_j`（同窗口有效 1H 对数收益的样本标准差）+ `1e-8`，
  再截面标准化 `(q − mean(q)) / (std(q, ddof=1) + 1e-8)`。`z` 是「偏离度」：高 = 高估（做空侧）。
- **K26-10 统计套利交易规则与账本的工程口径**：决策时钟 24H = 每天 UTC 00 时、8H = `{0, 8, 16}` 时（相位敏感性只描述：24H 报 6 个小时相位，8H 报 6 个
  网格平移）。资金费过滤：决策时点取 `[t − 24h, t − 1h]` 的有效资金费率之和，做多看 `f24`、做空看 `−f24`，≥ `0.0008` 时开仓取消、反手降级为只平旧仓
  （已有持仓不受影响）。最大持有：自发出开仓指令的那个决策时点起计，满 168 小时后的第一个决策时点按常规指令平仓。定仓
  `w_base = min(0.15, (0.15 / sqrt(365)) / (σ_day × sqrt(6)))`，`σ_day` = 窗口 `[t − 72h, t − 1h]` 内有效 1H 对数收益的样本标准差 × `sqrt(24)`，截断到
  `[0.01, 0.30]`（矩阵未列的两个缺省沿用独立 AI 线的 `sigma_min / sigma_max`）。账户级流水线（固定顺序）：净敞口硬上限 `±10%`（只等比缩重侧）→
  20 日组合波动缩放（目标年化 `0.15`、`[0.25, 1.00]`、至少 15 天；矩阵未列目标，沿用独立 AI 线的 `portfolio_vol_target_ann`）→ 总杠杆上限 `1.00×`。
  死区 `3%`；退池 / 连续 24 小时缺线强平（缺线强平按最后有效 close、计 Taker 费）；指令在该小时 1H `open` 成交，缺线顺延；结算小时仍持仓按
  `close` 计资金费；逐小时按 `close` 盯市，恒等式 `E_end − E0 = Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动`。Maker 档（单边 `0.03%`，回退 Taker `0.08%`）与
  联合层同一规则：买（数量增加）在该小时 `low < open` 严格成立时按 `open` 以 Maker 费成交，否则按该小时 `close` 以 Taker 费成交；卖对称
  （`high > open`）；缺线强平一律 Taker。
- **K26-11 Regime 叠加格**：`p26_statarb_best_reg` 的乘数序列 `m_t` 由包外的格运行器用独立 AI 线的 `R0_DEF`（`regime_scale`，defensive、DefiLlama 滞后
  1 天）按面板小时轴算好后传入（`src/stat_arb/` 不导入其他策略分支），落点沿用阶段二十三 K5 的口径——与组合波动缩放同一步乘在全部目标权重上
  （`w ← w × m_t × s_vol`）；乘数缺省的小时记 1.0。
- **K26-12 Track 4A 的 5 年联合配置**：`p26_q_base_a3_5y` / `p26_q_v2_5y` 分别从 `p24_q_base_a3.yaml` / `p24_q_regd_10_net.yaml` 只改窗口与面板——规则三腿与
  Carry 的面板换成 `outputs/p25_dev_carry_5y_panels/{panel,spot_panel,metrics_panel}`、`data.start: 2020-07-01`、`data.oos_start: 2021-03-01`；AI 腿
  `data.start: 2020-07-01`、`folds.fit_start: 2020-07-01`、`folds.oos_start: 2021-03-01`、`n_folds: 21`（K18 尾部子窗闸 `fold_offset = 0`，即全部 21 折）、
  并声明 `panel_variant`（规则面板起点 `2020-07-01` 是训练面板 `2020-01-01` 的同源截短）；AI 腿的规则、预算、轧差、保证金警戒、Maker 撮合、组级预测
  SHA-256 逐键不动。`p26_t3_5y` 从 `configs/portfolio/p23_ref_t3_dev.yaml` 只改面板与窗口（`2021-03-01 ~ 2026-05-31`）。三场串行、`--no-stress`
  （与阶段二十四的六场相同）；早期段 / 近期段 / 5 年全期由各组 × 各档的逐小时账本按段起点重新基化。早期段分支柱复核表沿用
  `scripts/audit_phase24_t3_regime.py` 的口径（因果滚动三分位、只读）。
- **K26-13 Track 4B 的联合层扩展与条件运行**：`extra_ai_legs` 现有的校验要求扩展腿的 `universe` 段必须不同于主腿；本轮新增默认关闭的腿键
  `shared_universe: true`——打开时允许与主腿同币池，但要求该腿的 `window.hold_hours` 不同于主腿（异周期共用 Top-20 币池）；不写该键时校验与落地结果
  逐位不变。`0.50×` 预算写显式数值 `0.075 / 0.075 / 0.50 / 0.10 / 0.075`（阶段二十五 K25-11 的口径），集成组与主腿同种子同代号。`statarb_leg`
  （预算 `0.50×`，共享保证金池、降杠杆、轧差与触价 Maker）只在 `K_STATARB` 过线时实现并接入。近期窗的 `p26_q3_*` 候选沿用 `p24_q_regd_10_net` 的
  撮合口径（理想 Maker、内部轧差）；`p26_q3_best_mk` = 胜出候选改 `bar_touch_fallback`；`p26_q3_best_5y` = 胜出候选在 5 年窗 + `bar_touch_fallback`。
  「胜出 `Q_v3`」= 近期窗 `0.08%` 档跨组中位净夏普最高的一个候选（`p26_q3_carry / slow / statarb / full`）。
- **K26-14 Track 4C 的口径**：对象 = 五条门禁全过的 `Q_v3` 里近期 `0.08%` 档净夏普最高的一场，没有则 `p24_q_regd_10_net`；账本取集成组里 `0.08%` 档净夏普
  居中的那一组（并列取代号居中）的基准档，四条腿的成交全部计入（Carry 的现货腿一并计入）。各档单量 = 落盘成交名义（初始净值单位）× 资金档 ÷ 初始权益；
  `V_{t,s}` 取成交所在小时的 1H 成交额（永续腿读 5 年面板的 `quote_volume`，现货腿读现货面板同一小时）；`σ_1h` = 成交小时之前 24 根已闭合 1H 对数
  收益的样本标准差（无效小时跳过，不足 2 笔记缺失并如实计数）；单笔冲击成本（占该笔名义）= `0.50 × σ_1h × sqrt(p)`；扣冲击日收益 = 基准日收益 −
  当日全部成交的冲击成本（初始净值单位）；衰减 = 零冲击净夏普 − 扣冲击净夏普；容量上限 = 五档里衰减 ≤ `0.15` 的最大一档，另在相邻两档之间按资金的
  常用对数线性插值给出连续估计。
- **K26-15 晋级门禁的取数**：近期指标取基准档 `0.08%` 的跨组中位数（年化收益、日线最大回撤同档）；卡玛 = 年化收益 ÷ |日线最大回撤|；
  「降杠杆触发（近期）」= 该场的降杠杆事件计数；最低保证金率取账户汇总。第 ④ 条只对跑过 5 年窗的胜出 `Q_v3` 判定，其余候选记「未跑 5 年窗、
  不可判定」（不提名）。
- **K26-16 `stage` 标签与路径**：运行名以 `p26_` 开头的汇总一律标阶段二十六；Phase 26 新产出的汇总 / 审计 JSON 里的仓内路径写成相对仓根的 POSIX 路径，
  历史已入库汇总不回改。

## 5. 触发规则、预登记晋级门禁与停止条件

- 条件触发只看对应 `trigger.json` 的机械判定：`K_CARRY26` → `p26_q3_carry`；`K_SLOW` → `p26_q3_slow`；`K_STATARB` → `p26_q3_statarb`（并实现
  `statarb_leg`）；`count_passed(K_CARRY26, K_SLOW, K_STATARB) >= 2` → `p26_q3_full`；存在任一近期窗 `Q_v3` 场 → 其中 `0.08%` 档跨组中位净夏普最高的一场
  另跑 `p26_q3_best_mk` 与 `p26_q3_best_5y`。未触发的不补跑，触发了的必须跑齐。
- 停止条件：单场 MLP 的前 2 折外推墙钟 > 2.5 小时（K26-5）；联合运行建世界阶段并发 ≤ 2，5 年大窗串行。
- 晋级判定只按第 3.5 节的五条门禁在横向对比报告里给出，单场汇总只描述；不触发盲测解封。

## 6. 交付清单与报告位置

| 产物 | 位置 |
| :--- | :--- |
| Track 1 两场 Carry 与触发判定 | `reports/carry/p26_carry_{t15,t20}_econ10/`、`reports/carry/phase26_carry_5y/{segments,trigger}.{md,json}` |
| Track 2 训练 / 融合汇总 | `reports/indep_ai/p26_h{72,168}_{lgbm_28,lgbm_pm,mlp_28,blend_28}/` |
| Track 2 零重训格与触发判定 | `reports/indep_ai/phase26_slow/{runs/<格>/,trigger.json}` |
| Track 3 运行 / 格 / 触发判定 | `reports/stat_arb/p26_statarb_*/`、`reports/stat_arb/phase26_statarb/{runs/p26_statarb_best_reg/,trigger.json}` |
| Track 4A | `reports/portfolio/p26_t3_5y/`、`reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.{md,json}`、`reports/joint/p26_q_{base_a3,v2}_5y/` |
| Track 4B（只含触发的场） | `reports/joint/p26_q3_*/` |
| Track 4C | `reports/joint/phase26_slow_statarb_carry/capacity_audit.{md,json}` |
| 横向对比 | `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}`（`scripts/compare_phase26.py`） |
| DSR 历史体检 | `reports/indep_ai/dsr_audit/summary.{md,json}`（重生成，纳入本轮新运行） |
| Gate 1 记录 | `outputs/_gate1/p26.json`（格式 v4，游离 HEAD 干净检出，0 fail / 0 error / 0 skip） |

## 7. 测试与 Gate 1

- 新增用例：`tests/test_phase26_statarb.py`（零未来泄漏、零截距特质偏离与 OU 半衰期的解析验算、净敞口上限、账务恒等式、AST 隔离）、
  `tests/test_phase26_tracks.py`（`Cell26` 的步长键、Carry 三段与 `K_CARRY26` / `K_SLOW` / `K_STATARB` 的纯函数与合成世界）、
  `tests/test_phase26_joint.py`（`shared_universe` 扩展腿全关零回归与打开时的校验；`statarb_leg` 仅在实现时）、
  `tests/test_phase26_compare.py`（横向对比：伪造入库树上的每条判定分支 + 入库复现用例，申请 `production_rule_sources` 夹具）。
- 同步的登记册：`dsr.PHASES` 追加 `("p26_", "阶段二十六")`（及其尾部断言）、`JOINT_MODULES` / `JOINT_ALLOWED`（含 `src.stat_arb`）/ `P26_JOINT_CONFIGS`、
  `COST_AWARE_PREFIXES` 与 `p26_` 的显式清单、`configs/*/README.md` 配置索引。
- 收口顺序：先提交全部 `src/`、`tests/`、`configs/`（含配置索引）→ 游离 HEAD 干净检出上一次性跑 Gate 1 v4（`outputs/_gate1/p26.json`）→
  用该记录生成正式横向对比 → 入库复现用例 → 全量档 → 补记本登记、`AGENTS.md`、`PROGRESS.md` 并推送。

## 追加记录

### 追加 1（2026-12-26，开工后的工程勘误；先于任何 Track 4 运行落盘）

- **K26-12 末句勘误**：原文写「AI 腿的规则、预算、轧差、保证金警戒、Maker 撮合与组级预测 SHA-256 逐键不动」，与矩阵 `track4a_5y_full_stress`
  （`p26_q_v2_5y` 的 `maker_fill_model: bar_touch_fallback`、`p26_q_base_a3_5y` 的 `maker_fill_model: ideal`）及规格书 4.1 第 3 条、本登记第 4 节的矩阵抄录
  不一致。以矩阵为准：`p26_q_v2_5y` 开 1H 触价回退 Maker（只在 Maker 档生效，基准档不变），`p26_q_base_a3_5y` 理想 Maker。两份配置在生成时即按矩阵写出
  （`cost.maker_fill_model` 显式登记），两场此时尚未启动。
- **Track 3 的登记数字**（只读汇总，`reports/stat_arb/phase26_statarb/trigger.json`）：`statarb_best_run` = `p26_statarb_ou_pca3_24h`；`K_STATARB` 不过线（0 / 6），
  五场必跑运行与 Regime 叠加格的 5 年 0.08% 档净夏普 -1.211 / -1.838 / -2.243 / -0.478 / -0.527 / -0.446。按登记，`p26_q3_statarb` 与 `p26_q3_full` 里的
  统计套利腿不启用，`statarb_leg` 不实现。
- **Track 1 的登记数字**（`reports/carry/phase26_carry_5y/trigger.json`）：`K_CARRY26` 过线，`Track1_best` = `p26_carry_t15_econ10`（完整 5 年 +29.09% 对基准
  +25.04%）；`p26_carry_t20_econ10` 回撤 -1.55% 且 2 次缺线强平，不过线。

### 追加 2（2026-12-26 23:27，GPU 链的守卫误杀与续跑；先于任何 Track 2 的 MLP 结果被读取）

- **事故**：`p26_h72_mlp_28` 于 22:10:39 以 `--workers 3` 启动；链式启动器的守卫按 K26-5 的字面「全部 9 个种子都有第 0 / 1 折完成标记时的墙钟 × 21 / 2」外推，
  23:16:19 在 65.7 分钟、已完成 133 / 189 折时算出 11.49 小时 > 2.5 小时，把这一场的进程树杀掉了；链随即启动了 `p26_h168_mlp_28`。
- **原因**：`--workers 3` 下每个 worker 顺序跑 3 个种子，「9 个种子都有第 0 / 1 折」要等每个 worker 的第 3 个种子跑到第 2 折，此时进度约 70%
  （每 worker 21 + 21 + 2 折），把它当成「前 2 折的墙钟」再乘 21 / 2，外推被放大了约 3.6 倍。按实测进度（133 折 / 65.7 分钟）这一场全程约 93 分钟，
  远低于 2.5 小时；K26-5 的外推式对多进程不成立，是工程侧登记口径的缺陷。
- **处置**：23:26 先杀掉同一条链里的 `p26_h168_mlp_28`（已缓存 28 折），把守卫改成「本次启动新完成的标记 ≥ 18 个时，墙钟 ×（总折数 − 启动前已缓存）/ 新完成」，
  23:26:48 重新启动同一条链（计划任务 `p26_gpu_chain2`，已自注销）：`p26_h72_mlp_28` 从 133 个按折完成标记续跑 56 折，随后 `p26_h168_mlp_28` 从 28 个续跑。
  折缓存的输入指纹（`cost_aware.py` / `backtester.py` 源码与样本）自首次启动以来没有变化，已完成的折一律不重算；两场被杀时都没有落盘任何汇总
  （`reports/indep_ai/` 下没有 `p26_h72_mlp_28` / `p26_h168_mlp_28`），也没有读取过任何绩效数字。续跑后的数值与不间断跑相同（阶段二十一的三层逐位核对）。
- **K26-5 的更正**：守卫的外推式改为上面的进度口径；判定阈值 2.5 小时不变。

### 追加 3（2026-12-27 02:34，Track 2 全部落盘后的登记数字与 `K_SLOW` 判定；先于任何 Track 4B 运行落盘）

- **落盘事实**：四场 LightGBM 2026-12-26 入库（提交 459b25b）；`p26_h72_mlp_28` 2026-12-27 00:06 落盘（续跑后墙钟 39.5 分钟，含续跑的 56 折）、
  `p26_h168_mlp_28` 01:58 落盘（续跑后墙钟 111.6 分钟，含续跑的 161 折；另 28 折来自首次启动的折缓存）、两场融合 7.3 / 9.8 分钟、
  六个格各 6.7 ~ 10.7 分钟（三个 h72 格在 h168 训练期间经同一入口 `--cells` 先行落盘，三个 h168 格由链式启动器落盘；同一份代码、各只跑一次）。
  `trigger.json` 由 `scripts/run_phase26_cells.py --track slow` 在六格齐备后只写一次。
- **登记数字**（`reports/indep_ai/phase26_slow/trigger.json`；0.08% / 0.15% 档跨组中位净夏普，近 10 折 = 2023-12 ~ 2026-05，换手 = 年化单边，|ρ| = 对 `p23_blend_best_regime_d` 0.08% 档的日收益相关按集成组配对取中位数）：
  - `p26_h72_lgbm_28`（训练场）：0.08% 档净夏普 1.021、0.15% 档 0.630、近 10 折 1.200、种子组极差 0.143、年化单边换手 110.4×、对 `REGIME_D` 的 |ρ| 0.602；未过 median_sharpe_008、median_sharpe_015、ann_turnover。
  - `p26_h72_lgbm_pm`（训练场）：0.08% 档净夏普 1.308、0.15% 档 0.980、近 10 折 1.593、种子组极差 0.194、年化单边换手 120.2×、对 `REGIME_D` 的 |ρ| 0.601；未过 median_sharpe_015、ann_turnover。
  - `p26_h72_mlp_28`（训练场）：0.08% 档净夏普 1.059、0.15% 档 0.592、近 10 折 0.828、种子组极差 0.402、年化单边换手 117.8×、对 `REGIME_D` 的 |ρ| 0.639；未过 median_sharpe_008、median_sharpe_015、recent10_sharpe_008、ann_turnover。
  - `p26_h72_blend_28`（融合）：0.08% 档净夏普 1.176、0.15% 档 0.945、近 10 折 1.459、种子组极差 0.440、年化单边换手 106.1×、对 `REGIME_D` 的 |ρ| 0.644；未过 median_sharpe_015、ann_turnover。
  - `p26_h168_lgbm_28`（训练场）：0.08% 档净夏普 1.300、0.15% 档 0.829、近 10 折 1.482、种子组极差 0.185、年化单边换手 134.8×、对 `REGIME_D` 的 |ρ| 0.520；未过 median_sharpe_015、ann_turnover。
  - `p26_h168_lgbm_pm`（训练场）：0.08% 档净夏普 1.261、0.15% 档 0.986、近 10 折 1.290、种子组极差 0.361、年化单边换手 121.4×、对 `REGIME_D` 的 |ρ| 0.528；未过 median_sharpe_015、ann_turnover。
  - `p26_h168_mlp_28`（训练场）：0.08% 档净夏普 1.202、0.15% 档 0.794、近 10 折 1.191、种子组极差 0.098、年化单边换手 146.0×、对 `REGIME_D` 的 |ρ| 0.587；未过 median_sharpe_015、ann_turnover。
  - `p26_h168_blend_28`（融合）：0.08% 档净夏普 1.580、0.15% 档 1.249、近 10 折 1.459、种子组极差 0.425、年化单边换手 150.0×、对 `REGIME_D` 的 |ρ| 0.606；未过 ann_turnover。
  - `p26_h72_blend_reg_d`（格）：0.08% 档净夏普 1.221、0.15% 档 0.959、近 10 折 1.444、种子组极差 0.391、年化单边换手 96.5×、对 `REGIME_D` 的 |ρ| 0.654；未过 median_sharpe_015、ann_turnover、abs_corr_vs_regime_d。
  - `p26_h72_blend_s3_reg`（格）：0.08% 档净夏普 0.818、0.15% 档 0.628、近 10 折 1.075、种子组极差 0.336、年化单边换手 45.3×、对 `REGIME_D` 的 |ρ| 0.563；未过 median_sharpe_008、median_sharpe_015、ann_turnover。
  - `p26_h72_lgbm_pm_reg_d`（格）：0.08% 档净夏普 1.367、0.15% 档 1.065、近 10 折 1.660、种子组极差 0.310、年化单边换手 110.0×、对 `REGIME_D` 的 |ρ| 0.603；未过 ann_turnover。
  - `p26_h168_blend_reg_d`（格）：0.08% 档净夏普 1.360、0.15% 档 1.113、近 10 折 1.466、种子组极差 0.190、年化单边换手 119.5×、对 `REGIME_D` 的 |ρ| 0.604；未过 ann_turnover。
  - `p26_h168_blend_s7_reg`（格）：0.08% 档净夏普 0.952、0.15% 档 0.778、近 10 折 1.044、种子组极差 0.221、年化单边换手 30.3×、对 `REGIME_D` 的 |ρ| 0.497；未过 median_sharpe_008、median_sharpe_015。
  - `p26_h168_lgbm_pm_reg_d`（格）：0.08% 档净夏普 1.198、0.15% 档 0.944、近 10 折 1.478、种子组极差 0.198、年化单边换手 100.4×、对 `REGIME_D` 的 |ρ| 0.534；未过 median_sharpe_015、ann_turnover。
- **`K_SLOW` 不过线（0 / 14）**：阈值 0.08% 档 ≥ 1.15、0.15% 档 ≥ 1.00、近 10 折 ≥ 0.85、换手 ≤ 45.0×、|ρ| ≤ 0.65
  （进 Q_v3 另要求种子组极差 ≤ 0.3）。12 个每日调仓的候选换手 96.5× ~ 150.0× 全部超限；两个调仓日历格 `p26_h168_blend_s7_reg`（30.3×）与
  `p26_h72_blend_s3_reg`（45.3×）净夏普 0.952 / 0.818 不达标；只差换手一条的是 `p26_h168_blend_28`（1.580）、`p26_h72_lgbm_pm_reg_d`（1.367）、`p26_h168_blend_reg_d`（1.360）。
  按第 5 节的触发规则，`p26_q3_slow` 与 `p26_q3_full` 不触发、严禁补跑，`configs/joint/` 没有落这两份配置；`shared_universe` 腿键因此没有任何正式运行使用（只由单测覆盖）。
- **工程事实**：Track 4A 的链式启动器按登记在 GPU 链 `chain_end=0` 后自动启动（01:58:32），与 Track 2 的尾部链（h168 融合 + 三个 h168 格）并行，任何时刻至多一个联合进程；
  Track 4B 的触发运行因此只有 `p26_q3_carry`（`K_CARRY26` 过线）及其两个衍生场 `p26_q3_best_mk` / `p26_q3_best_5y`。

### 追加 4（2026-12-27 02:35，Track 4A 三场落盘后的登记数字；先于任何 Track 4B 结果被读取）

- **落盘事实**：链式启动器在 GPU 链结束后自动串行跑完——`p26_t3_5y`（02:05，6.8 分钟）、5 年分支柱体检（3 秒）、`p26_q_base_a3_5y`（02:20，14.8 分钟）、`p26_q_v2_5y`（02:35，14.8 分钟）；
  任何时刻至多一个联合进程（与 Track 2 尾部链的 CPU 进程并行，内存没有触及上限）。`p26_q3_carry` 02:37 启动（启动前只读过 Track 4A 的汇总，没有读过任何 Track 4B 结果）。
- **纯规则参照 `p26_t3_5y`**（`reports/portfolio/p26_t3_5y/`，0.08% 档）：净夏普 1.025、累计净收益 +98.49%、年化 +13.94%、日线最大回撤 -13.94%；
  0.15% 档 0.869 / +77.45%；Maker 档 1.098 / +109.25%。分支柱因果三分位体检（`reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.md`，只读）：
  R0_DEF 合成得分低 / 中 / 高三分位的总账户年化夏普 1.370 / 0.972 / 0.900（天数 333 / 1247 / 335；近期窗的阶段二十四体检是 3.819 / 1.380 / 0.298——低分位减高分位之差 +3.52，5 年窗上是 +0.47）。
- **5 年窗两场联合运行**（`reports/joint/p26_q_base_a3_5y/`、`reports/joint/p26_q_v2_5y/`；净夏普 / 年化 / 累计 / 回撤取跨集成组中位数，账块取中位集成组）：
  - `p26_q_base_a3_5y`（A3 原型 0.60×：AI 源 `p13a_base` + `a3_legacy` 规则，阶段二十四 `p24_q_base_a3` 的 5 年同构，理想 Maker）：0.08% 档净夏普 1.398、年化 21.49%、累计 +178.12%、日线最大回撤 -15.15%；0.15% 档净夏普 1.138；Maker 档 1.546 / 累计 +213.92%；中位集成组 `g1` 的最低保证金率 37.41%、保证金警戒触发 8 次；墙钟 14.7 分钟。
  - `p26_q_v2_5y`（`Q_v2` 基线：AI 源 `p23_blend_base_v2_r1` 1.00× + `p23_db03_d_r0def` 规则 + 内部轧差 + 触价回退 Maker，阶段二十四 `p24_q_regd_10_net` 的 5 年同构）：0.08% 档净夏普 1.996、年化 36.62%、累计 +415.33%、日线最大回撤 -12.64%；0.15% 档净夏普 1.726；Maker 档 2.100 / 累计 +464.26%；中位集成组 `g2` 的最低保证金率 37.80%、保证金警戒触发 9 次、内部轧差 31 个小时（返还 +0.21% 初始净值，占四腿手续费 0.35%）；墙钟 14.7 分钟。
  两场都经横向对比模块的登记核对（窗口 / AI 源 / 规则 / 预算 / 轧差 / Maker / Carry 段、逐档指标由日收益重算、账务恒等式误差 0.0、封存核验）。晋级判定只在横向对比报告里给出（规格书第 5 节），单场汇总只描述。

### 追加 5（2026-12-27 03:35，`p26_q3_best_5y` 首次启动被账务恒等式断言拒绝；工程口径 K26-17；先于任何 Track 4B 的 5 年窗结果落盘）

- **事故**：`p26_q3_best_5y` 02:50:35 启动，03:00:17 在第 7 遍回放（g2 组 0.08% 档）被 `quad_level` 的断言拒绝：`max_netting_identity_error` = `max_attribution_error` = 1.2967e-13，
  超过 `NETTING_TOL` = 1e-13（阶段二十四规格书第 5.1 节 B 的注册常数，口径 K22）。进程退出码 1，没有任何落盘（`reports/joint/` 与 `outputs/` 下都没有 `p26_q3_best_5y`），
  也没有读取过任何绩效数字。
- **取证（只读诊断 `_scratch/p26/debug_identity_all.py`：绕过断言重放，不改引擎、不落盘）**：本场 15 个（集成组 × 档）全部重放，残差 13 个在 1.8e-14 ~ 8.2e-14，两个超过 1e-13——
  g2 组 0.08% 档 1.2967e-13、g3 组 0.05% 档 1.2612e-13。g2 组 0.08% 档的账本用 40 位十进制精确算术重算（各列先累计再相加），最大残差 1.2449e-13，与 float64 的 1.2967e-13
  同一量级——残差在账本各列自身的舍入里，不是断言式的求和顺序造成的。残差随权益量级放大（同一账本按小时权益分桶的最大残差）：1 ~ 2 倍 3.8e-14、2 ~ 3 倍 6.2e-14、
  3 ~ 4 倍 8.3e-14、4 ~ 5 倍 1.3e-13；相对权益约 2.7e-14。近期窗各场（`p24_q_regd_10_net` / `_mk`、`p26_q3_carry`、`p26_q3_best_mk`）15 个单元档的最大值 1.7e-14 ~ 4.0e-14，
  已入库的 5 年窗 `p26_q_v2_5y` 8.1e-14、`p26_q_base_a3_5y` 5.6e-14。即：浮点残差随累计小时数与权益量级（仓位随权益复利放大）增长，1e-13 是在近期窗（21,912 小时、
  期末权益不超过 2.8 倍）上标定的，5 年窗（46,032 小时、期末权益 4.1 ~ 5.9 倍）越过了它；它与任何会计错误（至少是费率量级 1e-4）相差十个数量级。
- **工程口径 K26-17（工程侧为落地而取，请研发团队确认）**：轧差恒等式的断言上限 = `NETTING_TOL × max(1, 小时数 / 21,912) × max(1, 期末权益 / 3)`
  （`quad_pillar.netting_identity_tol`；引擎取账本末行权益，横向对比取 1 + total_return，两边是同一个数）。近期窗上两个放大系数都是 1，上限恒等于注册常数——
  阶段二十四 ~ 二十六近期窗全部运行的行为与汇总文字逐字节不变（已入库的近期窗带轧差汇总重新渲染与落盘文件逐字节相同，`p26_q_base_a3_5y` 同）；5 年窗本场各档的上限
  2.9e-13 ~ 4.1e-13。改动只有三处：`quad_level` 的断言阈值、横向对比 `check_joint_run26` 的同一阈值（逐组逐档，另在登记核对表里列出上限）、汇总里一句上限说明
  （只有 5 年窗的文字变化；已入库的 `p26_q_v2_5y/summary.md` 写「上限 1e-13」且误差 8.1e-14 ≤ 1e-13，在新旧口径下都成立，不改写）。账本的任何列、任何损益数字、
  任何回测路径都不变；残差原值照旧记在汇总的 `account` 块里。
- **处置**：`p26_q3_best_5y` 在改后的断言下重跑一次。首次启动没有落盘、没有读取任何数字，重跑就是这一场的正式落盘（只此一次）。

### 追加 6（2026-12-27 03:50，Track 4B 三场全部落盘后的登记数字；先于任何横向对比结果被读取）

- **落盘事实**：`p26_q3_carry` 02:37:01 ~ 02:43:52（6.8 分钟）；胜出候选 = 近期窗唯一的 Q_v3 场 `p26_q3_carry`（0.08% 档跨组中位净夏普 2.289），
  衍生场 `p26_q3_best_mk` 02:44:07 ~ 02:50:35（6.4 分钟）、`p26_q3_best_5y` 首次启动被旧上限拒绝（追加 5）后 03:35:55 ~ 03:50:21 重跑一次（14.3 分钟）。
  `K_SLOW` / `K_STATARB` 不过线，`p26_q3_slow` / `p26_q3_full` / `p26_q3_statarb` 没有跑、没有落配置。三场都经横向对比模块的登记核对（含口径 K26-17 的轧差恒等式上限）。
- **登记数字**（跨集成组中位数；账块取中位集成组）：
  - `p26_q3_carry`（近期窗 Q_v3：`p24_q_regd_10_net` 只换 Carry 段三个规则键）：0.08% 档净夏普 2.289、年化 41.52%、累计 +138.39%、日线最大回撤 -11.47%；0.15% 档 2.050；Maker 档 2.429 / 年化 44.67%；中位集成组 `g1` 的最低保证金率 38.04%、保证金警戒触发 4 次、内部轧差 18 个小时；轧差恒等式最大残差 2.252e-14；6.8 分钟。
  - `p26_q3_best_mk`（近期窗：胜出候选只换 `cost.maker_fill_model: bar_touch_fallback`）：0.08% 档净夏普 2.289、年化 41.52%、累计 +138.39%、日线最大回撤 -11.47%；0.15% 档 2.050；Maker 档 2.386 / 年化 43.62%；中位集成组 `g1` 的最低保证金率 38.04%、保证金警戒触发 4 次、内部轧差 18 个小时；轧差恒等式最大残差 2.252e-14；6.4 分钟。
  - `p26_q3_best_5y`（5 年窗：胜出候选换触价回退 Maker 与 5 年窗 = `p26_q_v2_5y` 只换 Carry 段三个规则键）：0.08% 档净夏普 1.935、年化 35.54%、累计 +394.26%、日线最大回撤 -11.99%；0.15% 档 1.673；Maker 档 2.071 / 年化 38.21%；中位集成组 `g2` 的最低保证金率 37.96%、保证金警戒触发 11 次、内部轧差 32 个小时；轧差恒等式最大残差 1.251e-13；14.3 分钟。
  `p26_q3_best_mk` 的 Taker 四档日收益与 `p26_q3_carry` 逐集成组逐位相同（触价回退只在 Maker 档生效，口径 K21）；理想 Maker 档 2.429
  对触价回退 Maker 档 2.386。同窗对照：近期窗基线 `p24_q_regd_10_net` 2.309 / +42.68% / -11.73%，5 年窗基线 `p26_q_v2_5y` 1.996 / 36.62% / -12.64%（追加 4）。
- **晋级判定**（规格书第 5 节五条门禁、Gate 1 记录 (e)）只在横向对比报告里给出；本追加只登记单场数字。

### 追加 7（2026-12-27 04:05，横向对比的真实数据干跑：任务书引用的基线读数有一项与重算不符；先于正式横向对比报告落盘）

- **事实**：横向对比模块在出正式报告之前先在真实入库产物上干跑了一次（不落盘、Gate 1 记 unknown）。规格书第 5 节门禁 (c)（报告里的 ③）引用的基线 `p24_q_regd_10_net` 读数共五项（年化收益与回撤按矩阵的小数写法）：近期 0.08% 档净夏普 2.309、近期年化收益 0.4268（42.68%）、近期日线最大回撤 0.1173（11.73%）、近期 0.15% 档净夏普 2.05、近期触价 Maker 档净夏普 2.38。由入库汇总的日收益重算：近期 0.08% 档净夏普 2.3087、近期年化收益 42.68%、近期日线最大回撤 11.73%、近期 0.15% 档净夏普 2.0407、近期触价 Maker 档净夏普 2.3750。按各自的引用位数四舍五入后，四项一致（触价 Maker 2.3750 的两位小数是 2.38），**一项不一致：近期 0.15% 档净夏普 引用 2.05，重算 2.0407（两位小数 2.04）**。
- **处置**：第一版 `src/joint/compare_p26.py` 在这里直接拒绝出报告（引用值与重算相差 5e-5 以上即报错）；干跑暴露后改为逐项记录——`comparison.json` 的 `track4b.book_check` 给出每项的引用值 / 重算值 / 是否一致，报告如实披露，**门槛仍按矩阵登记值判定（没有改写）**。门禁 (c) 登记的是「近期 0.15% 档净夏普 ≥ 2.05」：近期窗唯一的 Q_v3 `p26_q3_carry` 的 0.15% 档是 2.0504，按登记门槛判通过；即使把门槛读成基线的真实读数 2.0407，判定也不变。按 2.05 的字面门槛，基线自己（2.0407）过不了 (c)——看起来是任务书把 2.375 → 2.38 的进位同样套到了 2.0407 上；是否为笔误、门槛要不要改读，请研发团队裁定。本轮不改矩阵、不改任务书。
- **影响范围**：只涉及门禁 (c) 的引用读数披露；任何运行、任何账本、任何落盘数字都不受影响。干跑里 `p26_q3_carry` 的五条门禁（Gate 1 记 unknown 时）过 2 / 5（(a)、(d)、(e) 未过；正式报告随 Gate 1 记录重判 (e)），与追加 6 的单场数字一致。

### 追加 8（收口，2026-12-27 05:44，Gate 1 记录、正式横向对比与全量档的收口事实）

- **Gate 1 记录**：`outputs/_gate1/p26.json`（格式 v4）在游离 HEAD 的干净检出 `4657069` 上实际跑出——2693 passed、0 failed、0 error、0 skipped，pytest 25 分 53 秒（计划任务 BelowNormal 优先级）；应收 / 实跑测试 ID 逐条对账，Ruff：ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`）。此前有两次作废：第一次启动因草稿启动器的一处笔误立即退出（没有录任何东西、树未动）；第二次在 `9defd52` 上 2693 passed、0 failed、0 error、0 skipped，pytest 28 分 1 秒，但记录器把应收清单与源码的静态清点对账判为不符（`tests/test_phase26_tracks.py` 的三个入库复现用例用自定义装饰器 `_landed` 打 historical 标记，静态清点只认 `@pytest.mark.historical` 装饰器写法），记录不可用于声明 passed，留作证据 `outputs/_gate1/p26_ineligible_9defd52.json`；改成装饰器写法（并修掉同文件一处失效的模块引用）后在新提交 `4657069` 上重录，才是这一场的正式记录。
- **正式横向对比**：`scripts/compare_phase26.py --gate-1 passed --test-record outputs/_gate1/p26.json --capacity-audit` 在同一检出上生成 `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}` 与 `capacity_audit.{md,json}`（与 Gate 1 记录同一提交；生成时间 2026-12-26T21:13:32 UTC）。入库复现用例 `tests/test_phase26_compare.py::test_landed_p26_report_is_reproduced_from_the_landed_runs`（`historical` 层）在全量档通过。
- **判定（只描述，不触发盲测解封）**：`K_CARRY26` 过线（`Track1_best` = `p26_carry_t15_econ10`）；`K_SLOW` 不过线（0 / 14）；`K_STATARB` 不过线（0 / 6）；`Q_v3` 五条晋级门禁只有 `p26_q3_carry` 一个候选、过 3 / 5（通过：(b)、(c)、(e)；未过：a、d——(a) 近期净夏普 2.2893 ≤ 2.309 且年化 41.52% < 42.68%；(d) 5 年 1.9354 < 1.9959，早期段 1.6356 对 1.5783 没有退步超过 0.05），不全过；容量审计对象回落到 `p24_q_regd_10_net`，容量上限 673,551 U。
- **全量档**：`606e658` 的游离检出上 2,700 passed, 107 skipped，27 分 26 秒（计划任务 BelowNormal 优先级；skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）。
- **红线核对**：基线 `579746f` 到本阶段末，锁定区（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）`git diff` 为空；`src/stat_arb/`、`src/indep_ai/`、`src/portfolio/`、`src/carry/` 里没有任何 `src.joint` / `src.data_ext` 字面量（AST 隔离用例在 Gate 1 范围内通过）；封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读（横向对比的封存核验 31 / 31 份输入、362 条日收益序列，最晚末日 2026-05-31）；全部新开关默认关闭、全关零回归的逐字节复现用例在各阶段自己的测试文件里。
- **提交**：代码最终提交 `4657069`，报告提交 `606e658`，其后是文档提交；分支 `feat/p26-slow-statarb-carry` 已推送、未合并 `main`（合并留研发团队裁定）。
