# Phase 21 事前登记：梯度平衡治本（降 `lambda_gross` 压极差）+ 多进程训练提速

> 登记时间：2026-12-21（开工前，先于新实验代码与任何训练）｜基线提交：`a4d49be3ea71f2e9e5e84b42fa166454824e7c1a`（`feat/eval-dsr` 以 `--no-ff` 并入后的 `main`，树与 `a8599ffe11` 相同）
> 设计依据：研发团队随任务下达的《Phase 21 任务规格书：梯度平衡治本 + 多进程训练提速》（`docs/PHASE21_TASK_SPEC.md`）、事前锁定的参数矩阵
> `docs/phase21_matrix.yaml` 与执行指令 `docs/TASK_BRIEF_PHASE21_GRAD_BALANCE.md`（三份原件随本轮入库）。
> 本文件把研发团队的裁决、比较、常数、工程侧取的口径与验收门槛先登记进仓库；开工后只在文末「追加记录」里补记，不改写上面的登记项。

## 0. 研发团队的正式裁决（任务书第 1 节，开工前已生效）

1. **批准合入 `feat/eval-dsr`（`a8599ffe11`）**：`src/indep_ai/dsr.py` 的非年化日频夏普口径、Mertens (2002) 标准误 `(γ4 − 1)/4`、特征值有效秩
   `N_eff = (Σλ)² / Σλ²` 与封存红线审计通过。Step 0 已执行：`--no-ff` 合并提交 `a4d49be`（树与 `a8599ffe11` 逐字节相同），快速回归
   `uv run pytest -m "not slow" -q` 1287 passed / 542 deselected，`uvx ruff check` 只剩锁定区 `src/judge/` 既有 6 条 B905，已推送 `origin/main`。
2. **对 4 项 DSR 口径问题的正式裁定**：
   - **试验单元**：维持「入库运行 × 集成组」（`n_raw`）与特征值有效秩（`n_eff`）双轨并列展示，不删改 `dsr.py` 现有口径。
   - **门槛定位**：中位集成组 `DSR(N_eff) ≥ 0.95`（且优先要求 3 / 3 集成组全过）定为**第七项观察门槛（Diagnostic Gate 7）**，与 G2 六项核心门槛
     并列展示；`DSR(N_raw)` 作为极端保守压力参考并列披露，不作硬性一票否决（真正的样本外防线仍是 0 字节未读的 `2026-06-01 ~ 2026-11-30` 封存盲测集）。
   - **统一 P0 执行基线**：Phase 21+ 的新配置继续显式开启四开关，代码默认值维持 `false` 以保历史复现锁。
   - **订单复核 + 成本感知可导账本口径**（Phase 20 登记第 2.2 节）与 `backtester.fill_quantities` 对账尺度：正式确认通过（Phase 20 的待裁定项据此关闭）。

## 1. 背景与基线事实（开工前对入库文件逐项核实：`reports/indep_ai/phase20_c2_turnover/comparison.json`、`reports/indep_ai/dsr_audit/summary.json`）

基准档 0.08%、跨 3 个集成组中位数（Phase 20 的落地结果）：

| 角色 | run_id | 0.08% 净夏普 | 近 10 折 | 极差 | 年化单边换手 | 6 相位下限 | max abs(ρ) | Pearson 峰度 | DSR(N_eff)（过线组数） | DSR(N_raw) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T2`（λ_g 0.1 / λ_f 0.6，db03） | `p20_t2_c2_f06` | 1.411 | 1.574 | 0.556 | 123.8× | 0.567 | 0.078 | 6.52 | 0.9954（3 / 3） | 0.8633 |
| `T2-db06`（同一预测，db06） | `p20_t2_db06` | 1.224 | 1.594 | 0.403 | 67.7× | 0.904 | 0.076 | 9.92 | 0.9854（3 / 3） | 0.7481 |
| `T3`（λ_g 0.1 / λ_f 1.0，db03） | `p20_t3_c2_f10` | 1.139 | 1.678 | 0.315 | 79.9× | 0.813 | 0.066 | 22.87 | 0.9783（3 / 3） | 0.6852 |

- `T2` 对正式参照 G2 六项只差换手与种子组极差；`T2-db06` 对正式参照 5 / 6，唯一未过项是种子组极差（0.403 > 0.275）；`T3` 只差种子组极差（0.315）。
  DSR 两列取自 DSR 历史体检（入库汇总的基准档日收益）；体检名单里的 `G2-0-new` 是 `p18_or_g2_0` 的 Phase 18 入库汇总（净夏普 0.997），
  与下面新基线参照所用的 Phase 19 P0 重放（1.1624）不是同一条序列。
- **训练侧梯度诊断**（189 次拟合的逐折中位数再取中位，`grad_terms`）：`‖∇gross‖ / ‖∇pred‖` 在 λ_g = 0.10 下是 `C2-fix` 4.84、`T1` 4.57、
  `T2` 4.38、`T3` 4.19；`‖∇fee‖ / ‖∇pred‖` 是 0.117 / 0.280 / 0.508 / 0.680（任务书引为 4.19× ~ 4.84×）。种子组极差：`T1` 0.506、`T2` 0.556、`T3` 0.315。

两条参照与两条对照基线（G2 六项的两套参照与 Phase 20 相同，不切换）：

| 角色 | 来源 | 0.08% 净夏普 | 近 10 折 | 极差 | 年化单边换手 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 正式参照 G2-0（`G2-0-registered`） | `reports/indep_ai/p13a_base/summary.json`（入库汇总，旧死区旧规则） | 0.9632 | 1.2863 | 0.2746 | 66.94× |
| 新基线参照 G2-0（`G2-0-new`） | Phase 19 `p0_replay.json` → `p18_or_g2_0`（P0 回测器上的重放） | 1.1624 | 1.6185 | 0.1245 | 57.99× |
| 现役路线 `C0-seq`（只作背景） | Phase 19 `p0_replay.json` → `p16_c0_seq` | 1.1083 | 1.0561 | 0.4917 | 91.34× |
| `C2-fix`（只作背景） | Phase 19 `p0_replay.json` → `p19_a3_c2_fix` | 1.5781 | 1.7966 | 0.4690 | 200.18× |

DSR 试验池（开工前的入库树）：62 场 × 各自的集成组，`n_raw` 186、`n_eff` 2.8011、`sr_var_daily` 3.1658e-04；期望最大夏普（年化）按 `n_raw` 0.9320、
按 `n_eff` 0.2724。本阶段 8 场落盘后试验池自动扩大（预期 70 场、`n_raw` 210），DSR 的分母随之更新（见第 6.4 节）。

**研究假说（任务书第 2 节）**：λ_g = 0.10 下税前盈亏代理梯度以 4 倍以上的范数压倒监督回归梯度，不同随机种子掉进不同的交易局部盆地，组间极差被撑大。
把 `lambda_gross` 降到 0.05 与 0.03、`lambda_fee` 按相近的 λ_f / λ_g 比例（6× ~ 10×）取 0.20 / 0.30 / 0.50，预期：

- `‖∇gross‖ / ‖∇pred‖` 回到 **1.3× ~ 2.2×** 的平衡区（只描述的目标诊断，不进判定）；
- 种子组极差 **< 0.275**（正式参照的极差；理想 < 0.18）；
- 在换手 ≤ 90.0× 的约束下争取 G2 六项全过 + `DSR(N_eff) ≥ 0.95`（3 / 3）+ 6 相位下限 ≥ 0.90。

## 2. 红线与铁律

- **开发验证窗**：`2021-03-01 00:00 ~ 2026-05-31 23:00 UTC`（21 折，`fit_start = 2020-07-01`，`val_days = 30`，`purge_hours = 24`）。只读
  `outputs/p13a_dev_panels/panel`（`data.end: "2026-05-31 23:00:00"`、`data.sealed_from: "2026-06-01 00:00:00"`），数据入口断言
  `max(timestamp) < DEV_SEALED_FROM`；封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）零读取。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **默认关闭**：全部新旧开关的代码默认值维持 `false`（`weak_entry_filter_quantile` 默认 `0.0`）；`--workers` 默认 `1`；关闭 / 默认时阶段九 ~ 二十的历史
  路径、汇总、快照与指纹逐字节不变。本阶段的 8 份新配置显式打开需要的开关。
- **零调参、单次运行**：所有常数取自任务书与参数矩阵并抄录在本登记；每组正式实验只跑一次（训练按 (种子, 折) 完成标记续跑不算重跑），
  看到结果后不得改阈值、换种子、追加档位或追加实验。若出现 G2 六项全过的候选，只做书面登记与建议，**严禁自行解封盲测集**。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收。**

## 3. 统一 P0 执行基线（全部 8 份配置显式同时开启；代码默认值不变）

`model.params.short_slope_fixed: true`、`trading.deadband_post_scale: true`、`trading.order_risk_review: true`、`trading.order_review_conservative: true`、
`trading.weak_entry_filter_quantile: 0.0`（关闭，登记矩阵显式写出）与 `run.fold_cache: true`。训练内逐块回放与评估走同一套 `trading` 规则
（Phase 20 登记第 2.2 节的可导账本口径，本轮已获正式确认）。

## 4. P0 工程提速：`--workers` 多进程种子并行（口径登记，训练数学与随机数序列不变）

- **入口**：只在 `scripts/run_phase9_indep_ai.py` 新增可选命令行参数 `--workers INT`（默认 `1`），透传给 `pipeline.run_indep_ai(..., workers=1)`；
  **不新增 YAML 字段、不改 `config_snapshot.yaml` 键集**。`--reuse-preds` 模式没有训练，`--workers` 不生效（只打印一行说明）。
- **默认路径零改动**：`workers == 1` 时走完全不变的原有单进程循环。
- **并行粒度**：`workers > 1` 且有训练时按 **seed** 切分任务——`max_workers = min(workers, len(run.seeds))`，把 `run.seeds` 按原顺序切成连续的若干段
  （9 个种子、3 个进程 = 每段 3 个种子，恰好对应 3 个集成组），用 `concurrent.futures.ProcessPoolExecutor`（显式 `spawn` 上下文，Windows 兼容）并行；
  每个子进程启动时只读重建一次 `world`（与主进程同一份面板与配置），之后只跑分到的种子，调用与单进程循环**同一个** `seed_predictions`
  （种子、确定性算法与 cuBLAS 工作区都在逐折训练函数内部按 (种子, 折) 设置，主进程没有需要在子进程复现的全局状态）。
- **零写冲突与断点续跑**：`run.fold_cache: true` 时各子进程直接写互不重叠的 `outputs/<run_id>/fold_cache/seed<seed>_fold<fold>.npz`
  （指纹在子进程里由同一份 `world` 重算，与主进程逐位相同）；全部子进程返回后，主进程按 `run.seeds` 原始顺序合并预测，再走原有集成、
  5 档成本 + 6 相位回放与汇总。任一子进程抛错，主进程照常失败退出（已完成的折由完成标记保留，原命令重跑即续跑）。
- **确定性红线（强制验证，三层）**：
  1. **单测**（合成面板，`mlp_multitask` + `cost_aware` + `short_slope_fixed: true`，2 折 × 2 种子，集成组路径）：`workers=1` 对 `workers=2`，
     逐位比较每个种子的测试段预测数组（`rows` / `pred` / `fold_ids`）、逐折训练登记（除 wall-clock 与内存峰值三项 `seconds` / `peak_gpu_mb` /
     `peak_rss_mb` 之外的全部键）与基准档账本的逐组净夏普、期末权益、日收益序列。CPU 设备要求 `max abs diff == 0.0`；CUDA 设备如实记录实测：
     逐位相同即记「逐位一致」，否则按任务书以 `≤ 1e-6` 判定并在单测与追加记录里写明实际差值。
  2. **真实开发面板静默干跑**：1 组 × 2 种子（42、1042）× 21 折，配置 = `p21_g05_f03` 的常数只改种子与分组；`--workers 2` 与 `--workers 1`
     各跑一遍（控制台静默、不写 `reports/`、不看任何绩效数字），逐折比较完成标记里的预测数组与训练登记（同上口径），并比较落盘的
     `predictions_g1.parquet` 与汇总（除耗时与内存峰值）。同时记每折耗时，用来给正式训练报 ETA。
  3. **指纹跨进程一致**：同一份 `world` 在两个独立进程里的按折完成标记指纹逐位相同（否则续跑与并行都不成立）。
- **推荐实跑并发**：正式训练用任务书推荐的 `--workers 3`（四场顺序执行）。显存与内存按子进程数线性增长，实测值记入追加记录。

## 5. 实验矩阵（常数抄录自 `docs/phase21_matrix.yaml` 与任务书第 4 节；严禁见结果后修改）

全部 8 份配置以 `configs/indep_ai/p20_t2_c2_f06.yaml` 为统一骨架（`mlp_multitask` 9,637 参数、`chunk_days: 20`、`return_scale: 0.01`、
`surrogate_tau: 0.0004`、`surrogate_tau_deadband: 0.0075`、`short_slope_fixed: true`、`label_mode: cs_residual`、3 组 × 3 种子
`[42, 1042, 2042]` / `[1024, 2024, 3024]` / `[2026, 3026, 4026]`）+ 第 3 节的开关；除下表列出的参数外其余键逐项锁定不变。21 折 × 3 个集成组，
D0 状态机常数除表里的执行档外不变。

| 代号 | run_id | 类型 | λ_gross | λ_fee | λ_f / λ_g | 执行档 entry / exit / 死区 | 相对骨架的差异键 | 复用来源 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `G5F3` | `p21_g05_f03` | 训练 | 0.05 | 0.30 | 6.0 | 0.0020 / 0.0004 / 0.03 | `run.name`、`lambda_fee`、`lambda_gross` | — |
| `G5F5` | `p21_g05_f05` | 训练 | 0.05 | 0.50 | 10.0 | 0.0020 / 0.0004 / 0.03 | `run.name`、`lambda_fee`、`lambda_gross` | — |
| `G3F2` | `p21_g03_f02` | 训练 | 0.03 | 0.20 | 6.7 | 0.0020 / 0.0004 / 0.03 | `run.name`、`lambda_fee`、`lambda_gross` | — |
| `G3F3` | `p21_g03_f03` | 训练 | 0.03 | 0.30 | 10.0 | 0.0020 / 0.0004 / 0.03 | `run.name`、`lambda_fee`、`lambda_gross` | — |
| `G5F3-db06` | `p21_g05_f03_db06` | 零重训 | 0.05 | 0.30 | 6.0 | 0.0030 / 0.0006 / 0.06 | 另加 `trading.entry_thresh` / `exit_thresh` / `rebalance_deadband` | `outputs/p21_g05_f03` |
| `G5F5-db06` | `p21_g05_f05_db06` | 零重训 | 0.05 | 0.50 | 10.0 | 0.0030 / 0.0006 / 0.06 | 同上 | `outputs/p21_g05_f05` |
| `G3F2-db06` | `p21_g03_f02_db06` | 零重训 | 0.03 | 0.20 | 6.7 | 0.0030 / 0.0006 / 0.06 | 同上 | `outputs/p21_g03_f02` |
| `G3F3-db06` | `p21_g03_f03_db06` | 零重训 | 0.03 | 0.30 | 10.0 | 0.0030 / 0.0006 / 0.06 | 同上 | `outputs/p21_g03_f03` |

- **命令**：Stage 1 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/<run_id>.yaml --workers 3`；Stage 2
  `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/<run_id>.yaml --reuse-preds outputs/<Stage 1 的 run_id>`（零训练）。
- **交叉重放不挑选**：Stage 1 四场全部落盘之后，四场各做一次 `db06` 交叉重放（执行档与 Phase 20 的 `T*-db06` 不同：exit 0.0006，不是 0.0004），
  形成 4 × 2（训练 λ 组合 × 执行档）矩阵。
- **执行顺序**：P0 工程实现与单测 → 真实数据静默干跑 + `--workers` 逐位一致 → Stage 1 四场（顺序执行，各一次）→ Stage 2 四场 → 横向对比 +
  DSR 历史体检重生成。前一步失败即停。

## 6. 统计口径、G2 六项核心门槛 + 第七项观察门槛与报告要求

### 6.1 配对 Bootstrap 与登记对照（16 组）

沿用 `eval_common` 的 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间（各场各集成组基准档日收益对齐同一日历、共享同一组区块，
先各组重算指标再取跨组中位数之差）；「稳定改善 / 稳定退步 / 证据不足」沿用阶段十八 ~ 二十的登记口径（只描述）。全期与近 10 折
（2023-12 ~ 2026-05）分列，净夏普差与累计净收益差都报。

| 组 | 对照（前者 − 后者） |
| :--- | :--- |
| Stage 1 对 Phase 20 | `G5F3−T2`、`G5F5−T3`、`G3F2−T2`、`G3F3−T3` |
| Stage 2 对 Phase 20 | `G5F3-db06−T2-db06`、`G5F5-db06−T2-db06`、`G3F2-db06−T2-db06`、`G3F3-db06−T2-db06` |
| db06 交叉重放增量 | `G5F3-db06−G5F3`、`G5F5-db06−G5F5`、`G3F2-db06−G3F2`、`G3F3-db06−G3F3` |
| 对新基线 G2-0 | `G5F3-db06−G2-0-new`、`G5F5-db06−G2-0-new`、`G3F2-db06−G2-0-new`、`G3F3-db06−G2-0-new`（`G2-0-new` = Phase 19 P0 重放的 `p18_or_g2_0`） |

### 6.2 G2 六项核心门槛（两套参照并列，未舍入数值；`eval_common.g2_core_checks`）

- 正式参照 `p13a_base`（净夏普 0.9632、近 10 折 1.2863、极差 0.2746）；新基线参照 = `p18_or_g2_0` 的 P0 重放（1.1624、1.6185、0.1245）。
- 六项（与矩阵 `gates.g2_core` 逐项一致）：全期净夏普 ≥ 参照 + 0.15；近 10 折 ≥ 0.80；3 组极差 **严格小于** 参照；年化单边换手
  （**原初始净值口径** = 成交名义之和 ÷ 初始净值 ÷ 年数）≤ 90.0×（另报按成交前权益折算的换手，只描述）；与 `T3_ASVOL` 重叠窗
  （2023-12 ~ 2026-05）日收益 max abs(ρ) ≤ 0.20；Gate 1 + 封存 + 账务恒等式（全部成本档 ≤ 1e-9）100% 通过。两套判定分歧时逐项列出，
  不选择性切换参照。

### 6.3 候选与参照

- **候选（8 个）**：`G5F3` / `G5F5` / `G3F2` / `G3F3`（Stage 1）与 `G5F3-db06` / `G5F5-db06` / `G3F2-db06` / `G3F3-db06`（Stage 2），每个都对两套参照判定。
- **Phase 20 锚点（只作对照，不判定）**：`T2` = `p20_t2_c2_f06`、`T2-db06` = `p20_t2_db06`、`T3` = `p20_t3_c2_f10`（入库汇总）。
- **种子组极差** `seed_range` = 三个集成组基准档净夏普的最大值 − 最小值（与 G2 第 3 项同一口径）。

### 6.4 第七项观察门槛（Diagnostic Gate 7；只观察，不作一票否决）

- **试验池**：`dsr.summarize_dev_trial_pool(root)`（21 折开发池的全部入库运行 × 集成组；本阶段 8 场落盘后自动纳入）。
- **对象**：8 个 Phase 21 候选 + 3 个 Phase 20 锚点。每场逐集成组在基准档日收益上计算 `PSR`、`DSR(N_eff)`、`DSR(N_raw)`、偏度 γ3 与 Pearson 峰度 γ4
  （`dsr.py` 的既有函数，非年化日频口径）。
- **判定与展示**：`DSR(N_eff) ≥ 0.95` 取**中位集成组**（与 G2 六项的取组口径相同）；另报过线的集成组数（x / 3）与「3 / 3 全过」；
  `DSR(N_raw)` 并列披露，只作极端保守压力参考。与 G2 六项并列成表，不并入六项的通过计数。
- **历史体检重生成**：8 场落盘后重跑 `uv run python scripts/audit_dsr_history.py`，使 `reports/indep_ai/dsr_audit/summary.{md,json}` 与入库树一致。
  `dsr.py` 只追加 run_id 前缀 `p21_` → 「阶段二十一」的阶段标签与报告标题里的阶段范围措辞；统计口径、体检名单（10 条）与封存规则一字不改。

### 6.5 梯度诊断对比表、6 相位下限与稳健性复核（只描述）

- **梯度诊断对比表**：Stage 1 四场 + Phase 20 的 `T1` / `T2` / `T3`（+ `C2-fix` 作起点）：`‖∇gross‖ / ‖∇pred‖`、`‖∇fee‖ / ‖∇pred‖`、
  `cos(pred, gross)`、`cos(pred, fee)`、裁剪率、空头成交占比，并列各自的种子组极差与三组净夏普；登记的平衡区 1.3× ~ 2.2× 只作标注。
- **6 相位下限** = 6 个相位（UTC 00 / 04 / 08 / 12 / 16 / 20）各自跨组中位净夏普的最小值；≥ 0.90 只作标注（假说的目标，不进六项）。
- **稳健性复核**：五档成本（0.05% / 0.08% / 0.10% / 0.15% / Maker）、6 相位、三段时代、三大崩盘（519 / LUNA / FTX）、防空仓清单
  （平均总敞口、持仓小时占比、最长空仓、按成交前权益折算的换手）、日线最大回撤、最差月与执行计数。

### 6.6 首页四问（事前定题，数字全部由数据插值）

① 降 `lambda_gross` 有没有把 `‖∇gross‖ / ‖∇pred‖` 压回登记的平衡区，四场的梯度诊断与种子组极差各是多少；② 四场训练与四场 `db06`
交叉重放的净夏普 / 近 10 折 / 极差 / 换手，对 Phase 20 锚点与新基线的 16 组配对增量；③ 有没有候选通过 G2 六项核心门槛（两套参照），
第七项观察门槛与 6 相位下限的通过情况；④ 工程复核（`--workers` 逐位一致、登记核对、恒等式）与下一轮建议。

### 6.7 核对与停止条件

- **登记核对**：8 场齐全；窗口 / 折数 / 封存；`stage` 标注；五档成本与基准档；账务恒等式 ≤ 1e-9；每份配置相对骨架 `p20_t2_c2_f06` 的差异键
  与第 5 节逐项相符（`--reuse-preds` 的六段配置核对由运行入口保证）；P0 开关全开、`weak_entry_filter_quantile = 0.0`；成本感知常数与登记相符；
  Stage 2 的复用来源是登记的 Stage 1 目录；四场训练各 189 条逐折登记都带 `cost_aware.execution`（三个执行开关全开）与 `grad_terms`。
- **停止条件**：登记核对失败、任一场账务恒等式 > 1e-9、`--workers` 逐位一致验证不通过、封存断言失败 → 停止并保留诊断；
  不得解封盲测集或变更现役账户。

## 7. 交付清单与报告位置

- 事前登记：本文件（`docs/PHASE21_REGISTER.md`）；原件：`docs/PHASE21_TASK_SPEC.md`、`docs/phase21_matrix.yaml`、`docs/TASK_BRIEF_PHASE21_GRAD_BALANCE.md`。
- 工程：`scripts/run_phase9_indep_ai.py`（`--workers`）、`src/indep_ai/pipeline.py`（`run_indep_ai(..., workers)`、子进程入口与种子切片、
  `STAGE_P21` 抬头）、`src/indep_ai/report.py`（阶段二十一汇总沿用阶段二十的小节）、`src/indep_ai/dsr.py`（只加 `p21_` 的阶段标签）。
- 配置：`configs/indep_ai/p21_{g05_f03,g05_f05,g03_f02,g03_f03,g05_f03_db06,g05_f05_db06,g03_f02_db06,g03_f03_db06}.yaml`。
- 各场汇总：`reports/indep_ai/p21_*/summary.{md,json}` 与 `config_snapshot.yaml`。
- 横向对比：`src/indep_ai/compare_p21.py` + `scripts/compare_phase21.py` → `reports/indep_ai/phase21_grad_balance/comparison.{md,json}`
  （首页四问、登记核对、Stage 1 / Stage 2 表、梯度诊断对比表、16 组配对 Bootstrap、G2 双参照六项 + 第七项观察门槛、6 相位下限与稳健性复核、口径说明）。
- DSR 历史体检重生成：`reports/indep_ai/dsr_audit/summary.{md,json}`。
- 测试：`tests/test_phase21_grad_balance.py`（`--workers` 逐位一致、配置登记、AST 隔离、对比模块与入口脚本）。
- `PROGRESS.md` 收工记录、`configs/indep_ai/README.md` 索引、`AGENTS.md` 阶段二十一段与架构表一行。

## 追加记录

（开工后在此追加，不改写上面的登记项。）

### 追加记录 1 · 2026-12-21 工程里程碑：`--workers` 多进程与三层逐位一致核对（正式实验启动之前）

- **实现**：`scripts/run_phase9_indep_ai.py` 新增可选命令行 `--workers N`（缺省 1，不写任何 YAML 键）→ `pipeline.run_indep_ai(..., workers=N)`。
  `workers > 1` 且本场有训练（不是 `--reuse-preds`、种子数 > 1）时按种子原顺序切成 `min(N, 种子数)` 段、每段一个 `spawn` 子进程
  （`ProcessPoolExecutor`），子进程只读重建一次样本后调用与单进程循环**同一个**逐种子函数，写互不重叠的
  `fold_cache/seed<seed>_fold<fold>.npz`，主进程按原始种子顺序合并后走原有的集成与回放；`workers == 1`（缺省）走完全不变的单进程循环。
  多进程运行的汇总多登记一个 `workers` 键（实际子进程数）；单进程运行不写这个键（旧汇总逐字节不变）。
- **单测逐位一致**（`tests/test_phase21_grad_balance.py`，2 折 × 2 种子、`cost_aware` + `short_slope_fixed: true`）：`workers=1` 对 `workers=2`
  的整份汇总去掉计时 / 峰值键后逐键相同；CPU 与 CUDA 上逐折预测数组的最大绝对差都是 **0.000e+00（逐位相同）**，按折完成标记里的输入指纹
  相同；单模型（岭回归）与双树集成（LightGBM + CatBoost）两条训练路径同样逐位相同；`--reuse-preds` 时打印「`--workers 3` 不生效」且汇总
  不带 `workers` 键；子进程的异常在主进程原样重新抛出。
- **真实开发面板静默干跑**（登记第 4 节：1 组 × 2 种子 42、1042 × 21 折，配置取 `p21_g05_f03` 只缩种子与输出目录，输出到仓库外的临时目录、
  控制台静默、不写 `reports/`、没有读任何绩效数字）：`--workers 1` 与 `--workers 2` 的 42 个按折完成标记逐个比较——输入指纹逐位相同、
  行索引相同、预测数组最大绝对差 **0.000e+00**、逐折训练登记去掉计时键后差异路径 0；组级预测 `predictions_g1.parquet`、基准档账本
  `ledger_base_g1.csv`、成交明细 `fills_base_g1.csv` 与两份资金费事件 / 反事实文件**逐字节相同**；`summary.json` 去掉计时键与 `created_at`
  后差异路径 0（多进程那一份另多一个 `workers` 键），`config_snapshot.yaml` 只差两行输出目录。判定：**逐位一致**。
- **提速与开销实测**（干跑）：`--workers 1` 训练合计 1,802 秒（42 次拟合、均值 42.9 秒 / 次）、全程 1,878 秒；`--workers 2` 训练合计 1,810 秒
  （43.1 秒 / 次）、全程 1,003 秒——每次拟合的计算量不变，2 个子进程把训练墙钟时间大约压到一半（两次干跑有约 1,000 秒同时在跑，单进程那一次
  的全程被拖长，这里比的是每次拟合的均值）。内存：Phase 20 `T2` 入库登记的单进程 `peak_rss_mb` 最大 7,779 MB（任务书按约 2 GB / 进程
  估算偏低），干跑的两个训练进程 4.2 ~ 5.7 GB；torch 显存峰值 112 MB，3 个 CUDA 上下文合计约 1.1 GB。按此估算正式训练 `--workers 3`
  （每个子进程 3 个种子 × 21 折 = 63 次拟合）：每场约 45 ~ 75 分钟（每次拟合 43 ~ 71 秒，取干跑与 Phase 20 三场的区间），四场**顺序执行**
  约 3 ~ 5 小时；内存约 15 ~ 24 GB，64 GB 里只容得下一场，所以不并行跑两场。
- **既有告警（不改）**：真实面板上 `src/indep_ai/dataset.py:605` 报 `RuntimeWarning: All-NaN slice encountered`（`forward_aux_labels` 的
  `mdd_24h`：`np.where` 的两个分支都会先求值，24 根 low 全缺的行在 `nanmin` 上触发告警，而这些行在 `all_low_ok` 一侧本来就被置为 NaN，
  结果不受影响）。`dataset.py` 是本阶段的红线锁定区，一个字节都没有改；留研发团队知悉。
- **测试**：`tests/test_phase21_grad_balance.py` 15 项通过（1 项入库复现测试在正式入库前跳过）；连同 `tests/test_phase9_indep_ai.py`、
  `tests/test_phase10_ai_r15.py`、`tests/test_dsr.py` 共 216 项通过；`uvx ruff check` 只剩锁定裁判层既有的 6 条 B905。

<!-- APPEND-MARKER -->
