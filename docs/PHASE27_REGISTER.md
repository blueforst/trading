# Phase 27 事前登记：168H / 72H 量纲修复、量纲对齐 168H MLP 与 336H 周期探顶、闲置保证金机会型 Carry 10%、双周期 AI `Q_v3` 双窗大考与容量审计

> 登记时间：2026-12-27（开工前，先于任何业务代码、训练与回放）｜基线提交：`9faefc7`
> （`main`，Phase 26 `feat/p26-slow-statarb-carry` @ `fea659b` 的 `--no-ff` 合并提交；合并前 `main`、`origin/main` 与合并基都是 `579746f`，
> 合并提交的树与 `fea659b` 逐字节相同）｜分支：`feat/p27-slow-scale-and-horizon`。
> 设计依据：研发团队随任务下达的《Phase 27 任务规格书》（v1.0 · 8 小时精准破局版，原件入库为 `docs/PHASE27_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase27_matrix.yaml`（原件入库为 `docs/phase27_matrix.yaml`，版本 `1.0-8h`）与执行指令 `PHASE27_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE27_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、过线判据与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、代码接线点的阅读、本机状态检查），没有训练、没有回放、
> 没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-27）

- **合并**：按任务书「前置合并」把 `feat/p26-slow-statarb-carry`（`fea659b`，研发团队终审验收全票通过）以 `--no-ff` 合入 `main`，
  合并提交 `9faefc7`（合并后断言 `git diff --stat fea659b main` 为空，即 `HEAD^{tree}` 与 `fea659b^{tree}` 相同），推送 `origin/main`
  （`origin/main = 9faefc7`）；合并提交的树与 Phase 26 收工时跑过全量档的提交逐字节相同（阶段二十六：2,700 passed、107 skipped），所以不另跑
  合并后的全量档。随后从 `9faefc7` 切出 `feat/p27-slow-scale-and-horizon`。
- **工作副本**：本轮直接在主检出 `E:\E_workspace\trading` 上工作，不另建 worktree（理由同阶段二十五 / 二十六登记：同卷硬链接镜像在本机 HDD 上
  要数小时，目录联接会让 `Path.resolve()` 穿透到主检出）。开工时 `ListSessions` 里只有本会话在活动（其余三个同仓会话均 idle、最近更新早于
  本轮），没有在跑的 python 进程，计划任务列表里没有本仓库相关的残留任务，显卡上只有桌面进程。每次长任务（测试档、正式实验）前后记录
  `HEAD` 与工作树状态作校验。
- **登记之前的只读核对**（任务书第 0 节引用的数字对入库文件逐项核对；0.08% 档均为跨集成组中位数）：
  - `p26_q_v2_5y`（`reports/joint/p26_q_v2_5y/summary.json`）：净夏普 `1.9959`、年化 `36.62%`、累计 `+415.33%`、日线最大回撤 `-12.64%`、
    触价 Maker `2.1003`；早期段 / 近期段净夏普 `1.578 / 2.414`（阶段二十六登记追加 4）；中位集成组 `g2` 的 `n_cap_decisions` `48`、
    保证金警戒触发 `9` 次、最低保证金率 `37.80%`。任务书引用 `1.996 / 36.62% / +415.33% / -12.64% / 2.100` 逐项一致。
  - `p24_q_regd_10_net`（`Q_v2` 近期 913 天）：净夏普 `2.3087`、年化 `42.68%`、累计 `+143.29%`、日线最大回撤 `-11.73%`、卡玛 `3.794`；`0.15%` 档
    `2.0407`；理想 Maker `2.4596`、触价 Maker（`p24_q_regd_10_net_mk`）`2.3750`；中位集成组 `g3` 的 `n_cap_decisions` `8`、保证金警戒触发 `4` 次、
    最低保证金率 `38.11%`。任务书引用 `2.309 / 42.68% / -11.73% / 2.041 / 2.375` 与封顶压缩 `8` 次逐项一致。
  - `p26_q3_carry`（阶段二十六的 Carry 10% `Q_v3`）：净夏普 `2.2893`、累计 `+138.39%`；中位集成组 `g1` 的 `n_cap_decisions` `34`（任务书「8 → 34 次」）；
    `p26_q3_best_5y` 中位集成组 `g2` 的 `n_cap_decisions` `89`（任务书「48 → 89 次」）。任务书「Carry 多赚 +2.53% 却挤掉 CTA+AI -7.60%」：
    `p26_q3_carry` 的 Carry `0.0877` 对基线 `0.0624`（+0.0253），CTA+AI `1.0954` 对 `1.1714`（-0.0760）——两者分别是 `g1` 与 `g3` 两个不同中位
    集成组的账块，不是同一组的配对差，本轮只照录不改写。
  - `p26_h168_blend_28`（`reports/indep_ai/phase26_slow/trigger.json`）：`0.08%` 档净夏普 `1.5803`、`0.15%` 档 `1.2493`、近 10 折 `1.4594`、种子组极差
    `0.4250`、年化单边换手 `150.0×`、对 `REGIME_D` 的 `|ρ|` `0.6058`；Maker 档 `1.809`。只差换手一条（阶段二十六 `K_SLOW`）。
  - 周期定律的入库读数（`aggregate.diagnostics`）：RankIC 中位数 `4H 0.0420`（`p25_h4_lgbm_pm`）、`8H 0.0556`（`p25_h8_lgbm_28`）、`24H 0.1030`
    （`p23_blend_base_v2_r1`）、`72H 0.1189`（`p26_h72_blend_28`）、`168H 0.1475`（`p26_h168_blend_28`，t `49.64`）；任务书引用的 `0.1464` 是该场
    `mean_rank_ic` 的 `median_seed`（= 三组最小值 `0.14638`）。残差 RMSE：`24H 0.04214`、`168H 0.11174`（任务书引用 `4.21% / 11.18%`，后者是
    `median_seed` 读数 `0.11177`），比值 `2.652 ≈ sqrt(7) = 2.646`——量纲错配的根因成立。
  - `p26_carry_t15_econ10`：5 年 `+29.09%` 对基准 `+25.04%`、回撤 `-0.23%`、缺线强平 `0`（阶段二十六登记追加 1）。
  - 本机：16 逻辑核、66 GB 内存（空闲 51 GB）、RTX 3060 6 GB；空闲。

### 0.2 研发团队对 Phase 26 的验收与裁定（执行指令开头一段，照录）

研发团队已完成对 Phase 26（`feat/p26-slow-statarb-carry` @ `fea659b`）的终审验收，结果 **全票通过**，并对 `PHASE26_REGISTER.md` 全部待确认
事项作出正式书面裁定：

1. 批准将 `feat/p26-slow-statarb-carry`（`fea659b`）合入 `main`；
2. 全部认可 `K26-1 ~ K26-16`（含 `K26-5` 多进程进度外推修正、`K26-12` 按矩阵在 `p26_q_v2_5y` 开触价 Maker）；
3. 正式批准 **`K26-17`**（轧差恒等式上限 `NETTING_TOL × max(1, hours / 21912) × max(1, end_equity / 3)`，近期窗不变、零盈亏影响）；
4. 确认追加 7 的 `book_check`：Phase 26 规格书引用近期 `0.15%` 为 `2.05` 确为我方进位笔误（基线真实重算 `2.0407`），不改 Phase 26 结论；
   Phase 27 门禁已严格对齐真实重算值（`2.041` / `2.375`）。

## 1. 背景与基线事实

- **突破口 A · 慢周期 AI 量纲错配**：`p26_h168_blend_28` 的 168H 残差 RMSE（`11.18%`）是 24H（`4.21%`）的约 `sqrt(7)` 倍，`blend.py` 把融合预测恢复到
  原始尺度，但 `entry_thresh = 0.0020 / exit_thresh = 0.0004` 与 MLP 训练时的 `surrogate_tau = 0.0004` 全部沿用 24H 数值——相对 168H 的分数尺度
  缩小了约 2.65 倍，导致无意义的日度翻仓（`150×` 换手、费用拖累）。
- **突破口 B · `Carry 10%` 联合账户挤出效应**：`p26_carry_t15_econ10` 独立通过 `K_CARRY26`，接入 `Q_v3`（`p26_q3_carry`）后 Classic 钱包里每 1 元 Carry
  买现货既缩减 1 元 `futures_equity`、又占 1 元永续空头，使 `2.2×` 封顶压缩暴涨 4.25 倍，Carry 多赚 `+2.53%` 却挤掉 CTA+AI `-7.60%`。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - 独立 AI 线的状态机入口 `src/indep_ai/backtester.py::_decision_scores` 在同一决策时点的币池有效预测上先做 `cs_demean / cs_zscore`，再进状态机；
    联合层的 `AiLeg`（`src/joint/quad_pillar.py::AiLeg.on_decided`）调用同一个 `_phase10_decision`，决策时点的面板小时下标与独立 AI 线的
    `run_backtest` 同为 `dense.hour_index(t)`——预测平滑的状态可以统一按面板小时下标维护。
  - `_decision_scores` 另有两个调用点：阶段二十二 P0-C 的 B 路径（`src/indep_ai/execution.py` 的六时点组合账户引擎）与阶段二十四的资金级融合
    （`src/indep_ai/capital_blend.py`）；本轮的格只走 A / D 路径，这两个引擎不配预测平滑（配了直接报错，不静默跳过）。
  - `dataset.py` 已原生支持 `window.hold_hours: 336`；`train_schedule`（`strict_v2`）按 `label_reach = max(跨度, 24, 辅助头跨度)` 截断拟合与验证段；
    `folds.purge_hours >= max(H, 24)` 的显式校验只在 `model.params.label_horizon_hours` 打开时触发，本轮按矩阵把 `purge_hours` 写成 336。
  - `surrogate_tau` 是 `model.params.cost_aware.surrogate_tau`（成本感知交易项里开仓 / 反手 / 持仓维持门槛 sigmoid 门的温度，分数单位），
    `p26_h168_mlp_28.yaml` 里是 `0.0004`；成本感知训练的回放读的是同一份配置的 `trading` 段，所以 `p27_h168_mlp_scaled` 的门槛三键
    （`trading.entry_thresh / exit_thresh` 与 `surrogate_tau`）一起改。
  - `src/carry/backtester.py::CarryEngine._decide` 的 (b) 段是唯一的开仓入口：候选按 `ann_fund_7d` 降序分配，受持仓数、现货配额
    （`max_total_spot_weight − spot_mv / equity`）与账户级保证金上限（`account.new_perp_room()`）约束；账户协议目前只有 `post / equity /
    futures_equity / new_perp_room`，没有「当前已持永续总杠杆」，需要新增 `current_perp_leverage()`（`SpotCashAccount` 与 `QuadAccount` 各实现一份）。
  - 联合层 `QuadAccount.futures_equity()`（`src/joint/quad_pillar.py`）= `TriPillarAccount.futures_equity()`（`USDT_Cash + 全部永续浮盈`）+ AI 腿浮盈；
    账本行里的 `futures_equity / margin_ratio` 由 `cb.settle_hour` 另算（`usdt_cash + perp_upnl`），保证金警戒（`settle_hour` 的 30% 线与
    `_check_margin_guard` 的 2.5× 线）都读账本行——统一保证金的质押折算要两处同时生效。`perp_room` 与 `cap_factor` 里「买现货占用现金」的
    折算也要随质押比例改。
  - `carry.rules` / `carry.account` 两段由 `src/carry/pipeline.py::_section` 按数据类字段解析（未知键报错），`CarryRules` 新增字段即可从 YAML 读入；
    `carry.account` 段里联合层自己的键（阶段十二-B 的三个保证金键、阶段二十四的 `internal_netting`）由联合层先取出再交给 Carry 的解析器。
  - 零重训格运行器 `src/indep_ai/cells.py` 的 `Cell26` 已带步长 / 路径 / Regime 键，没有 `signal_mode` / 门槛 / 预测平滑的覆写键；本轮新增 `Cell27`。
  - 登记册（只在慢档用例里强制）：`tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀表与逐阶段清单、`tests/test_phase12a_quad_and_tcn.py`
    的 `JOINT_MODULES` / `configs/joint/` 精确集合、`src/indep_ai/dsr.py` 的 `PHASES` 及其尾部断言（`tests/test_dsr.py`、
    `tests/test_phase23_compare.py`）、`tests/test_phase11_dual_audit.py` 对全部 `configs/**/*.yaml` 与 `src/**/*.py` 字符串常量的红线日期扫描。

## 2. 红线与铁律

- **盲测集绝对封存**：`2026-06-01 00:00 UTC` 起的全部数据（封存盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+`）一个字节不读；
  全部面板物理止于 `2026-05-31 23:00 UTC`；`blind_test_unseal: false`。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、
  `configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **AST 字面量红线**：`src/indep_ai/`、`src/carry/`、`src/portfolio/`、`src/stat_arb/` 的任何文件（含 docstring 与注释）不出现 `src.joint` /
  `src.data_ext` 字面量。
- **默认关闭、零回归**：全部新开关（`trading.pred_ema_halflife_days`、`carry.rules.idle_*` 四键、`carry.account.spot_collateral_ratio`）代码缺省
  关闭 / `None` / `0.0`，全关时 Phase 9 ~ 26 的已入库结果逐位零回归。
- **零调参、各只跑一次**：每场正式实验（训练、格、联合运行、审计）只跑一次；看到任何结果之后不改阈值、不换种子、不追加未登记的实验。
  条件触发的运行未达触发条件**严禁补跑**，达触发条件**必须跑齐**；未过独立门槛的支柱**不进 `Q_v3`**。
- **绝不重复已证伪路线**：Phase 6 `O1`、Phase 15-A `CS_BASIS`、Phase 19-R `R1/R2/R3`、Phase 24 `mlp_cs_attn` / `capital_blend`、Phase 25 中市值
  Rank 21–55 / 4H–8H 短周期、Phase 26 无监督 PCA / OU 统计套利。
- **资源红线**：GPU 训练期间本卡不同时跑别的任务（含碰显卡的测试）；全部 Track 3 / Track 4 联合运行一律串行（至多 1 个联合进程）；每完一轨
  立即提交并推送 `origin/feat/p27-slow-scale-and-horizon`。
- **Classic 主晋级公平**：`spot_collateral_ratio: 0.75` 只允许用于只读参考 `p27_q3_carry_pm75_ro`；所有主 `Q_v3` 竞争与晋级门禁必须
  `spot_collateral_ratio: 0.0`。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。

## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存、窗口与通用常数（`phase27_matrix.yaml` 的 `seal_policy` / `runtime_budget`）

| 项 | 取值 |
| :--- | :--- |
| 开发池右端 | `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00`；全部轨道零读取 |
| AI 线窗口 | 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，`strict_v2`，`val_days = 30`，9 种子 3 组（`[42, 1042, 2042]` / `[1024, 2024, 3024]` / `[2026, 3026, 4026]`） |
| 联合账户窗口 | 近期 `2023-12-01 ~ 2026-05-31`（913 天）；完整 5 年 `2021-03-01 ~ 2026-05-31`（1,918 天）；早期段 `2021-03-01 ~ 2023-11-30` |
| 成本档 | 基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`；另报 Maker 档 |
| 工期 | 8 小时预算、规划墙钟约 5.9 小时；必跑 GPU 训练 2 场；联合进程至多 1 个并发；每轨收口即推送 |
| 配对 Bootstrap | 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间 |

### 3.2 Track 1 · 零重训量纲修复（规格书第 1 节）

- **开关** `trading.pred_ema_halflife_days`（默认 `null` = 关闭）：按合约独立维护预测的指数移动平均
  `α = 1 − 2^(−Δd / H_ema)`，`ỹ(t_k) = (1 − α) · ỹ(t_prev) + α · ŷ(t_k)`，`Δd = (t_k − t_prev) / 24h`；首期 `ỹ(t_0) = ŷ(t_0)`；合约退池或连续缺席
  超过 `7` 天重置状态；EMA 发生在进入 `cs_demean / cs_zscore` 之前，绝不读取任何未来值（零泄漏单测断言：修改 `t > t_0` 的全部未来预测，对
  `t <= t_0` 的平滑信号与账本影响严格为 `0.0`）。
- **8 个零重训格**（复用已落盘预测，5 档成本 × 6 相位全量重放；统一 P0 执行基线、`db03` 死区 `0.03`、`R0_DEF` 防御型外部缩放、路径 D
  `resize_fraction = 0.5`）：

| 格 ID | 复用预测源 | 信号模式 | 开仓 / 维持门槛 | 预测平滑 |
| :--- | :--- | :--- | :--- | :--- |
| `p27_h168_blend_sqrt_d` | `outputs/p26_h168_blend_28` | `cs_demean` | `0.0053 / 0.0011`（= 24H × sqrt(7)） | 关 |
| `p27_h168_blend_sqrt_ema3` | `outputs/p26_h168_blend_28` | `cs_demean` | `0.0053 / 0.0011` | `ema = 3.0d` |
| `p27_h168_blend_z100_d` | `outputs/p26_h168_blend_28` | `cs_zscore` | `1.00 / 0.25` | 关 |
| `p27_h168_blend_z125_d` | `outputs/p26_h168_blend_28` | `cs_zscore` | `1.25 / 0.25` | 关 |
| `p27_h168_blend_z100_ema3` | `outputs/p26_h168_blend_28` | `cs_zscore` | `1.00 / 0.25` | `ema = 3.0d` |
| `p27_h168_pm_sqrt_d` | `outputs/p26_h168_lgbm_pm` | `cs_demean` | `0.0053 / 0.0011` | 关 |
| `p27_h72_blend_sqrt_d` | `outputs/p26_h72_blend_28` | `cs_demean` | `0.0035 / 0.0007`（= 24H × sqrt(3)） | 关 |
| `p27_h72_blend_z100_d` | `outputs/p26_h72_blend_28` | `cs_zscore` | `1.00 / 0.25` | 关 |

### 3.3 Track 2 · 量纲对齐 168H 重训 MLP + `336H` 周期探顶（规格书第 2 节）

| 运行 / 格 ID | 周期 | 模型与锁定常数 | 执行 | GPU |
| :--- | :--- | :--- | :--- | :--- |
| `p27_h336_lgbm_28` | 336H | LGBM 28 维；`hold: 336, clip: 0.60, purge: 336`；`entry: 0.0075, exit: 0.0015` | A / `cs_demean` | CPU |
| `p27_h336_lgbm_pm` | 336H | LGBM 36 维（+P+M）；同上 | A / `cs_demean` | CPU |
| `p27_h168_mlp_scaled` | 168H | `mlp_multitask` 28 维、单时点 `utc00`；`entry: 0.0053, exit: 0.0011, surrogate_tau: 0.0011`，其余同 `p26_h168_mlp_28` | A / `cs_demean` | ~80m |
| `p27_h336_mlp_28` | 336H | `mlp_multitask` 28 维、单时点 `utc00`；`hold: 336, clip: 0.60, purge: 336`；`entry: 0.0075, exit: 0.0015, surrogate_tau: 0.0015` | A / `cs_demean` | ~80m |
| `p27_h168_blend_scaled` | 168H | 零重训 50 / 50 融合（`p26_h168_lgbm_28 + p27_h168_mlp_scaled`），`entry: 0.0053, exit: 0.0011` | A / `cs_demean` | CPU |
| `p27_h336_blend_28` | 336H | 零重训融合（`p27_h336_lgbm_28 + p27_h336_mlp_28`），`entry: 0.0075, exit: 0.0015` | A / `cs_demean` | CPU |
| `p27_h168_blend_scaled_reg_d` | 168H | 格：复用 `p27_h168_blend_scaled`，`0.0053 / 0.0011` | D (`0.5×`) / `R0_DEF` | CPU |
| `p27_h168_blend_scaled_ema3` | 168H | 格：复用 `p27_h168_blend_scaled`，`0.0053 / 0.0011`，`ema = 3.0d` | D (`0.5×`) / `R0_DEF` | CPU |
| `p27_h336_blend_reg_d` | 336H | 格：复用 `p27_h336_blend_28`，`0.0075 / 0.0015` | D (`0.5×`) / `R0_DEF` | CPU |
| `p27_h336_blend_z100_d` | 336H | 格：复用 `p27_h336_blend_28`，`cs_zscore 1.00 / 0.25` | D (`0.5×`) / `R0_DEF` | CPU |

**`K_SLOW27`（Track 1 的 8 格 + Track 2 的 6 场运行 + 4 格 = 18 候选同池判定；五条全满足算过线；进 `Q_v3` 另要求种子组极差 ≤ `0.30`；多者过线
取满足全部条件且 `0.08%` 跨组中位净夏普最高者为 `Slow_best`）**：① `0.08%` 档跨组中位净夏普 ≥ `1.20`；② `0.15%` 档 ≥ `1.05`；③ 近 10 折
（`2023-12 ~ 2026-05`）`0.08%` 档净夏普 ≥ `0.90`；④ 年化单边换手 ≤ `45.0×`；⑤ 与 24H `REGIME_D`（`p23_blend_best_regime_d`）21 折日收益相关性
跨组中位 `|ρ| ≤ 0.65`。

### 3.4 Track 3 · 闲置保证金机会型 Carry 10%（规格书第 3 节）

- **机会型闲置保证金副档**（`CarryRules` 四个默认 `None` 的可选键，须同时声明或全为 `None`）：`idle_entry_ann_fund = 0.10`、`idle_exit_ann_fund_7d = 0.03`、
  `idle_max_perp_leverage = 1.00`、`idle_max_spot_weight = 0.27`。
  - 主档不变：`ann7 ≥ 0.15` 且 `ann3 ≥ 0.15` 的高费率币仍按 `max_positions: 5 / max_total_spot_weight: 0.45` 正常开仓；
  - 机会型副档（零挤出规则）：在 8H 评估点先读账户**开盘前当前已持**永续总杠杆 `cur_lev = account.current_perp_leverage()`（全账户已持永续名义 ÷
    当前 `futures_equity`；`futures_equity ≤ 0` 记 `inf`；全因果、只读已持仓）；仅当 `cur_lev ≤ 1.00` 且当前现货总权重（含排队开仓）`< 0.27` 时，
    才放行 `0.10 ≤ ann7, ann3 < 0.15` 的机会型候选（排序在主档之后，且受 `idle_max_spot_weight` 封顶，保证最多只占 3 仓 = 27% 现货）；
  - 一旦主档或机会型开仓后的既有持仓出现 `ann7 < 0.03` 或 `ann3 < 0.0`（满 `min_hold_hours: 72`）按常规退出；
  - 经典保证金物理一丝不动：`futures_equity = usdt_cash + perp_upnl`、`max_futures_leverage: 2.2`、`all_perp_deleverage (2.5× → 2.0×)`、
    `margin_ratio_floor: 0.30`。
- **独立只读实盘模式参考开关** `carry.account.spot_collateral_ratio`（默认 `0.0`）：仅在 `QuadAccount` 上允许 `0.0 ≤ ratio ≤ 0.90`；非零时
  `futures_equity = usdt_cash + ratio × spot_market_value + perp_upnl`。主 `Q_v3` 竞争与晋级门禁严禁开启。
- **3 场联合运行（串行）**：`p27_q3_carry_idle`（近期 913 天，`p24_q_regd_10_net` 仅开机会型副档，理想 Maker，Classic）、`p27_q3_carry_idle_5y`
  （5 年 1,918 天，`p26_q_v2_5y` 仅开同款副档 + 触价 Maker，Classic）、`p27_q3_carry_pm75_ro`（近期 913 天，`p26_q3_carry` 仅加
  `spot_collateral_ratio: 0.75`，只读情景参考、不进主晋级榜）。
- **`K_CARRY_IDLE`**：① 近期 913 天 `0.08%` 净夏普 > `2.309` 且累计收益 ≥ `+143.29%`（或 MDD 浅于 `-11.73%` 且夏普不低于 `2.309`）；
  ② 完整 5 年 `0.08%` 净夏普 ≥ `1.996` 且 5 年封顶压缩次数 `cap_decisions` < `65`（显著低于 `p26_q3_best_5y` 的 `89`）。

### 3.5 Track 4 · 双周期异构 AI `Q_v3` 双窗联合大考与容量审计（规格书第 4 节）

- **条件运行矩阵**（近期窗对照 `p24_q_regd_10_net`，5 年窗对照 `p26_q_v2_5y`；`K_SLOW27` 过线 → 挂载 `extra_ai_legs: [{name: slow_ai, source:
  Slow_best, budget: "0.50x", shared_universe: true}]`）：
  1. `p27_q3_dual_ai_05`：`Q_v2`（`T3 + 1.00× 24H REGIME_D`）+ `slow_ai 0.50×`，理想 Maker，内部轧差；
  2. `p27_q3_dual_ai_075`：主 24H `REGIME_D` 调至 `0.75×`（`0.1125 / 0.1125 / 0.75 / 0.15 / 0.1125`）+ `slow_ai 0.50×`（总 AI 标称预算 `1.25×`）；
  3. `p27_q3_full`（仅当 `K_SLOW27` **与** `K_CARRY_IDLE` 双双过线）：近期 `0.08%` 夏普更高的双周期配比 + 机会型 Carry 副档合体；
  4. `p27_q3_best_mk`（存在任一已跑近期 `Q_v3`，含 `p27_q3_carry_idle`，不含 `_ro`）：其中 `0.08%` 跨组中位净夏普最高者的触价 Maker 核验；
  5. `p27_q3_best_5y`（完整 5 年 + 触价 Maker）：胜出 `Q_v3` 正面硬碰 `p26_q_v2_5y`（胜出者恰是 `p27_q3_carry_idle` 时直接复用
     `p27_q3_carry_idle_5y`、不重复跑）。
- **Track 4C · 容量审计**（必跑）：对象 = 五条门禁全过的 `Q_v3` 里近期 `0.08%` 档净夏普最高的一场，没有则回落 `p24_q_regd_10_net`；与 Phase 26
  完全同口径（`1k / 10k / 100k / 500k / 1M USDT`、平方根冲击 `Y = 0.50`、标定衰减 ≤ `0.15`）；落 `reports/joint/phase27_slow_scale_and_horizon/capacity_audit.{md,json}`。
- **`Q_v3` 五条晋级门禁**（纯开发窗、Classic 口径、绝不解封 `2026-06-01+`；基准严格对齐 `p24_q_regd_10_net` 与 `p26_q_v2_5y` 的真实重算值）：
  1. 近期 913 天 `0.08%` 跨组中位净夏普 > `2.309` 且年化收益 ≥ `42.68%`；
  2. 日线最大回撤浅于 `-11.73%`（或卡玛提升 ≥ `+0.30` 且最大回撤 ≤ `12.0%`）；
  3. `0.15%` 档净夏普 ≥ `2.041` 且 1H 触价 Maker 档 ≥ `2.375`；
  4. 5 年全期 `0.08%` 净夏普 ≥ `1.996` 且早期段（`21-03 ~ 23-11`）不退步超过 `0.05`（≥ `1.528`）；
  5. 最低保证金率 ≥ `35%`、近期降杠杆触发 ≤ `6` 次、游离 HEAD Gate 1 v4 干净通过且封存核验零越界。

## 4. 实验矩阵（`docs/phase27_matrix.yaml` 逐项抄录）与工程口径

### 4.1 矩阵

Track 1 的 `track1_dimensional_repair_cells.mandatory_cells`（8 格，`ema_reset_gap_days: 7`）、Track 2 的 `track2_scale_aligned_and_336h.mandatory_runs`（6 场）
与 `mandatory_cells`（4 格）、Track 3 的 `track3_idle_carry.idle_tier_params` 与 `mandatory_runs`（3 场）、Track 4 的
`track4_dual_horizon_q_v3.conditional_runs`（5 场）、`track4c_capacity_audit`、`pass_gate_k_slow27` / `pass_gate_k_carry_idle` /
`promotion_gates_q_v3_dev_only` 逐项见第 3.2 ~ 3.5 节的表。触发判定的机械结果分别写 `reports/indep_ai/phase27_slow/trigger.json`
（`K_SLOW27`）与 `reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json`（`K_CARRY_IDLE`）。

### 4.2 工程口径（工程侧为落地而取，任务包没有写明或写法有出入；请研发团队确认）

- **K27-1 工作副本**：主检出直接工作（第 0.1 节）。
- **K27-2 预测平滑的状态口径**（`trading.pred_ema_halflife_days`）：状态只在「读预测、走状态机」的决策点更新（主动调仓日历的跳过日与强制空仓
  窗口不更新）；`Δd` 按面板小时下标之差 / 24 取实数（6 相位重放里每天一个决策点，`Δd = 1`）；某决策点截面退化（`cs_demean` 成员不足 2 个 /
  `cs_zscore` 不足 4 个或截面差退化）时这一刻不进状态机、状态也不更新（持仓顺延，与原规则一致）；`sigma_day` 与平滑无关、照当期读数。重置：
  月初币池刷新时不在新池里的合约状态删除；仍在池里但距上次有效决策点超过 `7` 天（`ema_reset_gap_days`，按 `>` 比较）的合约以当期原始预测
  重新初始化。开关只配阶段十映射；不配 B 路径（`phase_budget`，`TradingRules` 校验直接报错）、不配 `capital_blend`（入口报错）；分块续跑时
  状态随 `BacktestState` 原样接力。开关关闭时 `_decision_scores` 的代码路径与数值逐位不变，汇总与快照不多出任何键（配置快照里照常登记该键）。
- **K27-3 Track 1 / Track 2 格的配置来源**：全部格沿用来源运行的交易规则（含统一 P0 四开关、`execution_watch`、`funding_filter_24h_cap`、
  预算键），只改矩阵列出的键——`signal_mode` / `entry_thresh` / `exit_thresh` / `pred_ema_halflife_days` / `trading.resize_fraction: 0.5`（路径 D）/
  `trading.regime_scale_mode: defensive` + `regime_defillama_lag: 1`（`R0_DEF`，乘数序列取阶段二十三同一份 `outputs/p23_dev_batch2_panel/market_1h.parquet`）。
  5 档成本 × 6 相位全量重放，格汇总的基准档保持 `0.08%`；汇总与配置快照入 `reports/indep_ai/phase27_slow/runs/<格>/`，逐单明细留
  `outputs/p27_cells/<格>/`。既有格运行器（`Cell23` / `Cell25` / `Cell26`）没有信号模式 / 门槛 / 预测平滑的覆写键，本轮新增 `Cell27`。
- **K27-4 `K_SLOW27` 的取数**：候选集 = 8 格 + 6 场运行 + 4 格（18 个）。①②④ 取跨集成组中位数（0.08% / 0.15% 档）；③ 近 10 折 =
  `2023-12-01 ~ 2026-05-31` 的日收益算出的净夏普，跨组中位数；⑤ 与 `p23_blend_best_regime_d`（`REGIME_D`）的 `0.08%` 档日收益按集成组代号配对、
  21 折全窗的 Pearson 相关，三个配对的 `|ρ|` 取中位数（与阶段二十六 K26-7 同一套函数）。种子组极差 = 三组 `0.08%` 档净夏普 `max − min`。
  `Slow_best` = 过线者里极差 ≤ `0.30` 的候选中 `0.08%` 档跨组中位净夏普最高的一个。都不满足则 `K_SLOW27` 不过线。
- **K27-5 Track 2 的配置来源**（只改登记的键，其余逐键继承）：
  - `p27_h336_lgbm_28` = `p26_h168_lgbm_28.yaml`、`p27_h336_lgbm_pm` = `p26_h168_lgbm_pm.yaml`，只改 `run.name`、`window.hold_hours: 336`、
    `window.label_clip: 0.60`、`folds.purge_hours: 336`、`trading.entry_thresh: 0.0075`、`trading.exit_thresh: 0.0015`；
  - `p27_h168_mlp_scaled` = `p26_h168_mlp_28.yaml`，只改 `run.name`、`trading.entry_thresh: 0.0053`、`trading.exit_thresh: 0.0011`、
    `model.params.cost_aware.surrogate_tau: 0.0011`（`surrogate_tau_deadband` 是权重单位的死区温度，不随分数尺度改，保持 `0.0075`）；
  - `p27_h336_mlp_28` = `p26_h168_mlp_28.yaml`，只改 `run.name`、慢周期三键（`hold 336 / clip 0.60 / purge 336`）、门槛三键（`0.0075 / 0.0015 / 0.0015`）；
  - `p27_h168_blend_scaled` = `p26_h168_blend_28.yaml` 只改运行名、门槛两键，`--blend-preds outputs/p26_h168_lgbm_28,outputs/p27_h168_mlp_scaled`；
    `p27_h336_blend_28` 同理只改慢周期三键与门槛两键，`--blend-preds outputs/p27_h336_lgbm_28,outputs/p27_h336_mlp_28`。
- **K27-6 辅助头的跨度**：按现有代码原样运行（阶段二十六 K26-4），`strict_v2` 的 `label_reach = max(336, 24, 辅助头跨度)` 自动盖住；不改 `dataset.py`。
- **K27-7 GPU 止损口径**：`--workers 3`，本次启动新完成的按折标记 ≥ `18` 个时，按 `墙钟 × (189 − 启动前已缓存) / 新完成` 外推，> `2.5` 小时 →
  停机并保留折缓存；该场不融合、不进格、不进 `K_SLOW27` 候选，以它为来源的融合与格随之不跑，不阻塞其余轨道（阶段二十六 K26-5 更正后的口径）。
- **K27-8 机会型副档的工程口径**（规格书 3.1 的落地细节）：
  - 机会型候选 = 当月套利池内、未持仓、未排队、当月未因缺线强平被挡、信号 K 线有效、`basis ≥ entry_basis_min`，且
    `ann7 ≥ idle_entry_ann_fund`、`ann7 < entry_ann_fund_7d 或 ann3 < entry_ann_fund_3d`（即不满足主档、落在 `[0.10, 0.15)` 的机会区间）；
    排序在主档候选之后、同按 `ann7` 降序。
  - 放行闸在 8H 决策点只读一次、在本轮任何排队之前：`cur_lev = account.current_perp_leverage()`（`QuadAccount`：四条永续腿已持名义之和 ÷
    `futures_equity()`；`SpotCashAccount`：本引擎空头名义 ÷ `futures_equity()`；分母 ≤ 0 记 `inf`）；`cur_lev ≤ idle_max_perp_leverage` 且
    （已持现货市值 + 仍在排队的新开现货本金）/ 决策权益 `< idle_max_spot_weight` 时才进入机会型分配。
  - 机会型每一笔仍受持仓数上限、主档现货配额与账户级保证金上限（`new_perp_room`）约束，另加机会型封顶：排队之后（含排队）的现货总权重
    `≤ idle_max_spot_weight`（`0.27 / 0.09` 恰好 3 仓），不满足即记 `n_blocked_idle_spot`、不排队。
  - 退出：开关打开时**全部**既有持仓（主档与机会型开的都一样）满 `min_hold_hours` 后按 `ann3 < exit_ann_fund_3d` 或
    `ann7 < idle_exit_ann_fund_7d` 常规退出（规格书 3.1 第 1 条第三点的字面口径：主档持仓的 `ann7` 离场线也从 `0.05` 变成 `0.03`）；紧急期现脱锚
    与缺线强平不变。开关关闭时逐位不变。
  - 计数：开关打开时 `counts` 另多出 `n_idle_entry_signals`（满足机会型区间与基差条件的 (配对, 决策点) 数）、`n_idle_blocked_leverage`
    （因 `cur_lev` 或现货占用闸被挡的决策点数）、`n_idle_blocked_spot`、`n_idle_opens`（成交的机会型配对数）；关闭时没有这些键。配对记录
    （`PAIR_TRADE_SCHEMA`）与成交明细的列不变。
- **K27-9 `spot_collateral_ratio` 的工程口径**：键在 `carry.account` 段、由联合层取出（同阶段二十四的两个键），`QuadAccount(spot_collateral_ratio=…)`
  接收；取值范围 `[0, 0.90]`，`0.0` = Classic 分离钱包（代码路径与数值逐位不变，含 `futures_equity()` 的返回值与账本行）。非零时：
  `QuadAccount.futures_equity()` 另加 `ratio × spot_market_value`；账本行的 `futures_equity` / `margin_ratio`（`cb.settle_hour` 的可选参数
  `spot_collateral`，缺省 0 = 原式）同口径，于是 30% 保证金警戒线与 `all_perp_deleverage` 的 2.5× 杠杆线都读折算后的保证金权益；
  `perp_room` 与 `cap_factor` 里「排队中的 Carry 新开买现货占用现金」按 `(1 − ratio) × 名义` 折算。单支柱账本与三支柱账户不实现该键
  （`TriPillarAccount` 路径的配置里出现非零值即报错）。汇总的 `resolved` 与配置快照登记该键。
- **K27-10 `K_CARRY_IDLE` 的取数**：① 近期窗 `p27_q3_carry_idle` 的基准档 `0.08%` 跨集成组中位数（净夏普、累计收益、日线最大回撤）；「MDD 浅于
  `-11.73%`」= `max_drawdown > −0.1173`（基线真实重算 `-0.11729`）；② 5 年窗 `p27_q3_carry_idle_5y` 的 `0.08%` 档跨组中位净夏普与中位集成组的
  `ai_leg.cap.n_cap_decisions`（与任务书引用的 `8 / 34 / 48 / 89` 同一个读数）。两条都满足才算过线。
- **K27-11 Track 4 的联合层衔接**：`AiLeg` 透传 `trading.pred_ema_halflife_days`（`null` 时零改动）与 `trading.signal_mode: cs_zscore`（已原生支持）；
  单测核对 `AiLeg` 与独立 AI 线在打开平滑 / Z-score 时逐位一致。`slow_ai` 腿的 `reuse_preds` = `Slow_best` 的预测源运行目录，`trading` 段 =
  该来源运行的交易规则 + `Slow_best` 的格覆写键（若是格）再把五个预算键写成 `0.50×`（`0.075 / 0.075 / 0.50 / 0.10 / 0.075`），
  `group_preds_mode: true`，`shared_universe: true`，`ensemble_groups` 与主腿相同；`p27_q3_dual_ai_075` 只把主腿五个预算键改成
  `0.1125 / 0.1125 / 0.75 / 0.15 / 0.1125`。`best_dual_ai` = 近期窗 `0.08%` 档跨组中位净夏普较高的那一场双周期配比；`best_classic_q3_recent`
  = 全部已跑的近期窗 Classic（`spot_collateral_ratio: 0.0`）`Q_v3` 场（`p27_q3_carry_idle`、两场双周期、`p27_q3_full`）里 `0.08%` 档跨组中位净夏普
  最高的一场（不含 `_ro`、不含 `_mk` 衍生场）。
- **K27-12 Track 4C 的口径**：与阶段二十六 K26-14 逐项相同（账本取集成组里 `0.08%` 档净夏普居中的那一组、四条腿成交全部计入、平方根冲击
  `0.50 × σ_1h × sqrt(p)`、衰减 ≤ `0.15` 的最大一档为容量上限并另给对数线性插值）。
- **K27-13 晋级门禁的取数**：近期指标取基准档 `0.08%` 的跨集成组中位数（年化收益、日线最大回撤同档）；卡玛 = 年化收益 ÷ |日线最大回撤|；
  「近期降杠杆触发」= 中位集成组账块的 `deleverage_n_triggers`（基线 `p24_q_regd_10_net` 是 `4`）；最低保证金率取中位集成组账块
  （基线 `38.11%`）；触价 Maker 档取 `bar_touch_fallback` 的 Maker 档（未跑 `_mk` 的候选记「未跑、不可判定」）；④ 只对跑过 5 年窗的候选判定
  （早期段 / 近期段 / 5 年全期由各组 × 各档的逐小时账本按段起点重新基化，`p26_q_v2_5y` 早期段 `1.578` → 门槛 `1.528`）。门禁 (c) 的两个阈值按
  研发团队裁定取基线真实重算值 `2.041 / 2.375`（`2.0407 / 2.3750` 进位到三位小数）。
- **K27-14 `stage` 标签与路径**：运行名以 `p27_` 开头的汇总一律标阶段二十七；Phase 27 新产出的汇总 / 判定 JSON 里的仓内路径写成相对仓根的
  POSIX 路径，历史已入库汇总不回改。`dsr.PHASES` 追加 `("p27_", "阶段二十七")`。
- **K27-15 5 年窗机会型 Carry 的撮合**：按矩阵 `p27_q3_carry_idle_5y` 开 `bar_touch_fallback`（只在 Maker 档生效，Taker 四档与理想 Maker 相同），
  与其近期窗同款场 `p27_q3_carry_idle`（理想 Maker）不同——两场的 `0.08% / 0.15%` 档可直接对比，Maker 档不可直接对比。

## 5. 触发规则、预登记晋级门禁与停止条件

- 条件触发只看对应 `trigger.json` 的机械判定：`K_SLOW27` 过线 → `p27_q3_dual_ai_05` 与 `p27_q3_dual_ai_075`；`K_SLOW27` 与 `K_CARRY_IDLE` 都过线 →
  `p27_q3_full`；存在任一近期窗 Classic `Q_v3` 场（含必跑的 `p27_q3_carry_idle`）→ `p27_q3_best_mk`；且胜出者不是 `p27_q3_carry_idle` →
  `p27_q3_best_5y`（否则复用 `p27_q3_carry_idle_5y`）。未触发的不补跑，触发了的必须跑齐。
- 停止条件：单场 MLP 的新完成折标记 ≥ 18 个后外推墙钟 > 2.5 小时（K27-7）；联合运行全程串行。
- 晋级判定只按第 3.5 节的五条门禁在横向对比报告里给出，单场汇总只描述；不触发盲测解封。

## 6. 交付清单与报告位置

| 产物 | 位置 |
| :--- | :--- |
| Track 1 零重训格与触发判定 | `reports/indep_ai/phase27_slow/{runs/<格>/,trigger.json}`（Track 1 的 8 格 + Track 2 的 4 格） |
| Track 2 训练 / 融合汇总 | `reports/indep_ai/p27_h{168,336}_{lgbm_28,lgbm_pm,mlp_28,mlp_scaled,blend_28,blend_scaled}/` |
| Track 3 三场联合运行与触发判定 | `reports/joint/p27_q3_carry_idle/`、`reports/joint/p27_q3_carry_idle_5y/`、`reports/joint/p27_q3_carry_pm75_ro/`、`reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json` |
| Track 4 条件运行（只含触发的场） | `reports/joint/p27_q3_{dual_ai_05,dual_ai_075,full,best_mk,best_5y}/` |
| Track 4C | `reports/joint/phase27_slow_scale_and_horizon/capacity_audit.{md,json}` |
| 横向对比 | `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}`（`scripts/compare_phase27.py`） |
| DSR 历史体检 | `reports/indep_ai/dsr_audit/summary.{md,json}`（重生成，纳入本轮新运行） |
| Gate 1 记录 | `outputs/_gate1/p27.json`（格式 v4，游离 HEAD 干净检出，0 fail / 0 error / 0 skip） |

## 7. 测试与 Gate 1

- 新增用例：`tests/test_phase27_slow_scale.py`（预测平滑的零未来泄漏 `0.0`、全关逐字节零回归、`AiLeg` 与独立 AI 线逐位一致、`Cell27` 的覆写键、
  `K_SLOW27` 的纯函数与合成世界）、`tests/test_phase27_carry_idle.py`（副档全关零回归、高杠杆时拦截机会型开仓、低杠杆时放行、现货封顶、
  账务恒等式、`spot_collateral_ratio` 的折算与 Classic 零回归）、`tests/test_phase27_compare.py`（横向对比：伪造入库树上的每条判定分支 +
  入库复现用例，直接写 `@pytest.mark.historical` 并申请 `production_rule_sources` 夹具）。
- 同步的登记册：`dsr.PHASES` 追加 `("p27_", "阶段二十七")`（及其尾部断言）、`JOINT_MODULES` / `P27_JOINT_CONFIGS`、`COST_AWARE_PREFIXES` 与
  `p27_` 的显式清单、配置索引 `configs/*/README.md`。
- 收口顺序：先提交全部 `src/`、`tests/`、`configs/`（含配置索引）→ 游离 HEAD 干净检出上一次性跑 Gate 1 v4（`outputs/_gate1/p27.json`）→
  用该记录生成正式横向对比 → 入库复现用例 → 全量档 → 补记本登记、`AGENTS.md`、`PROGRESS.md` 并推送。

## 追加记录

### 追加 1（2026-12-27 15:42 ~ 17:03；Track 1 / Track 2 的启动事实、Track 3 的工程口径与落盘判定；写于 Track 2 的两场 MLP 落盘之前）

**启动与落盘事实**
- GPU 链在提交 `0d34947` 上于 15:42:14 经自注销的一次性计划任务启动：`p27_h168_mlp_scaled`（`--workers 3`；守卫在本次启动新完成 18 个按折标记时外推 1.18 小时，
  远低于 2.5 小时）→ 融合 `p27_h168_blend_scaled` → `p27_h336_mlp_28` → 融合 `p27_h336_blend_28`。两场 336H LightGBM 在同一提交上启动并落盘（`028ee24`）。链的启动先于
  Track 1 的代码提交：训练数值与预测平滑开关无关（开关关闭），重叠墙钟不改变任何数值；之后启动的训练场，其折缓存指纹按设计会计入改动后的
  `src/indep_ai/backtester.py` 源码。
- Track 1 的 8 个格在提交 `5ac74a0` 上分两批并行（各 4 格，16:07:10 ~ 16:28:37），各只跑一次，入库提交 `464c420`。
- Track 3 的三场联合运行在提交 `464c420` 上由同一条串行链（自注销的一次性计划任务）启动，任何时刻至多一个联合进程：`p27_q3_carry_idle`
  16:31:09 ~ 16:38:52、`p27_q3_carry_idle_5y` 16:38:52 ~ 16:55:09、`p27_q3_carry_pm75_ro` 16:55:09 ~ 17:02:55；三场都只启动一次。

**工程口径的补充与出入（请研发团队确认）**
- **K27-2 补充**：分块续跑的用例查出并修掉一个缺陷——续跑首小时的「补过去各月刷新」循环会用旧币池把接力来的预测平滑状态整体退役；修为只对刷新时刻不早于
  本次回放起点的月份退役，分块续跑与连续回放逐位相同。开关关闭时这段代码路径不存在。
- `scripts/run_phase27_cells.py` 没有冒烟模式：合成日历放不下 168H / 336H 的标签（`fit_start 2024-07-01` 晚于首折拟合段终点 `2024-06-26`）；格由合成世界上的
  单测与入库格的登记核对覆盖。
- **K27-8 的计数口径**：`n_idle_blocked_leverage` 数的是被杠杆 / 现货占用闸挡掉的**机会型候选 (配对, 决策点)**，不是决策点数（闸关着的决策点上有几个候选
  就记几个）；正文里的 `n_blocked_idle_spot` 实现为 `n_idle_blocked_spot`（以 `IDLE_COUNT_KEYS` 为准）。配对记录与成交明细的列不变。
- **K27-9 按登记落地**：键由联合层 `src/joint/quad_p27.py::pop_phase27_keys` 取出、`QuadAccount(spot_collateral_ratio=…)` 接收；`futures_equity` /
  `current_perp_leverage` / `new_perp_room` / `cap_factor` 与账本行同口径，Classic（`0.0`）时每个方法都走原式（已入库的阶段二十六联合快照重渲染逐字节相同）；
  三支柱账户与单支柱账本的配置里出现该键，由 Carry 解析器按未知键拒绝。
- 联合层汇总的规则摘要（`config_line`）在副档 / 质押折算打开时各加一句（关闭时逐字节不变）。
- **K27-14 的出入**：联合运行落盘的 `summary.json` 里 `data.source` 仍是本机绝对路径——编排层把路径改成仓库相对文本发生在 `save_outputs` 之后（阶段二十五起
  就是这个顺序，只是此前没有任何 p25 联合运行落盘）；本轮不改落盘顺序（同一轨道的三场会出现两种口径），报告里渲染仓库相对路径。独立 AI 线的 p27 汇总与
  新产出的判定 JSON 按登记是仓库相对 POSIX 路径。
- 新增模块与脚本：联合层 `quad_p27.py`（配置键、登记核对、`K_CARRY_IDLE`）与 `compare_p27.py`（横向对比、周期定律总表、晋级门禁、容量审计），
  `scripts/run_phase27_track4.py`（条件触发的机械判定与条件场配置生成）、`scripts/compare_phase27.py`；`src/indep_ai/` 模块集合不变。

**Track 3 的结果（只描述；各档为跨集成组中位数，账块与逐支柱净损益取中位集成组的基准档）**

| 运行 | 窗口 | 净夏普 0.08% / 0.15% / Maker | 年化 | 累计 | 日线最大回撤 | 最低保证金率 | 降杠杆触发 | 封顶压缩 | 机会型成交 | 逐支柱净损益 CTA / Carry / OI / AI | 墙钟（分） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p24_q_regd_10_net`（基线） | 近期 913 天 | 2.309 / 2.041 / 2.460 | +42.68% | +143.29% | -11.73% | g3 38.11% | 4 | 8 | — | +0.2001 / +0.0624 / +0.1984 / +0.9713 | 6.9 |
| `p26_q3_carry`（全量 Carry 10%） | 近期 913 天 | 2.289 / 2.050 / 2.429 | +41.52% | +138.39% | -11.47% | g1 38.04% | 4 | 34 | — | +0.1627 / +0.0877 / +0.1999 / +0.9327 | 6.8 |
| `p27_q3_carry_idle` | 近期 913 天 | 2.364 / 2.023 / 2.413 | +43.73% | +147.80% | -11.80% | g3 37.75% | 4 | 21 | 25 | +0.2099 / +0.0815 / +0.2076 / +0.9782 | 7.6 |
| `p26_q_v2_5y`（基线） | 5 年 1,918 天 | 1.996 / 1.726 / 2.100 | +36.62% | +415.33% | -12.64% | g2 37.80% | 9 | 48 | — | +0.8770 / +0.3094 / +0.1432 / +2.8215 | 14.7 |
| `p26_q3_best_5y`（全量 Carry 10%） | 5 年 1,918 天 | 1.935 / 1.673 / 2.071 | +35.54% | +394.26% | -11.99% | g2 37.96% | 11 | 89 | — | +0.6880 / +0.3836 / +0.2058 / +2.5056 | 14.3 |
| `p27_q3_carry_idle_5y` | 5 年 1,918 天 | 1.946 / 1.694 / 2.030 | +36.09% | +404.93% | -12.56% | g3 37.75% | 12 | 76 | 62 | +0.8373 / +0.3909 / +0.1032 / +2.7153 | 16.1 |
| `p27_q3_carry_pm75_ro`（只读参考） | 近期 913 天 | 2.404 / 2.152 / 2.536 | +45.56% | +155.78% | -11.65% | g1 51.63% | 0 | 0 | — | +0.1989 / +0.1179 / +0.2112 / +1.0289 | 7.7 |

- 近期窗：机会型副档把封顶压缩从全量 Carry 10% 的 34 次压回 21 次（基线 8 次），四条支柱的净损益都不低于基线（Carry +0.0191、CTA +0.0098、OI +0.0092、
  AI +0.0069），累计 +147.80% 高于基线的 +143.29%；机会型候选 4,331 个里 3,548 个被杠杆 / 现货占用闸挡掉、758 个被机会型现货封顶挡掉，成交 25 对。
- 5 年窗：0.08% 档 1.946 低于基线的 1.996（全量 Carry 10% 是 1.935），封顶压缩 76 次（基线 48、全量 Carry 10% 89），机会型成交 62 对；早期段 / 近期段的分段
  指标与配对 Bootstrap 见横向对比。
- 统一保证金只读参考（不进主榜）：质押折算 75% 后封顶压缩 0 次、降杠杆触发 0 次、最低保证金率 51.63%，现货占用上限用到 84.66%（Classic 下全量 Carry 10%
  是 55.87%），0.08% 档 2.404——这是币安统一保证金账户下的情景，不是 Classic 口径的候选。
- **`K_CARRY_IDLE` 不过线**（`reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json`，只写一次）：① 近期 0.08% 档 2.3636 > 2.309 且累计 1.4780 ≥ 1.4329
  ✓；② 5 年 0.08% 档 1.9464 < 1.996 ✗、中位集成组封顶压缩 76 ≥ 65 ✗。合体场 `p27_q3_full` 因此不触发。

### 追加 2（2026-12-27 15:42 ~ 19:59；Track 2 的六场运行与四格、`K_SLOW27` 判定、Track 4 的条件运行）

**启动与落盘事实**
- GPU 链在提交 `0d34947` 上于 15:42:14 经自注销的一次性计划任务启动（每场带登记的 2.5 小时守卫，口径 K27-7）：`p27_h168_mlp_scaled`（`--workers 3`）15:42 ~ 17:32（109.8 分钟，189 次拟合；守卫在本次启动新完成 18 个按折标记时外推 1.18 小时）
  → 融合 `p27_h168_blend_scaled` 17:32 ~ 17:38（6.7 分钟）→ `p27_h336_mlp_28`（`--workers 3`）17:38 ~ 19:29（111.0 分钟；守卫外推 1.11 小时）
  → 融合 `p27_h336_blend_28` 19:29 ~ 19:35（6.0 分钟）；链以 `chain_end=0` 结束。两场 336H LightGBM（`p27_h336_lgbm_28` 14.7 分钟、`p27_h336_lgbm_pm` 16.5 分钟）在同一提交上启动并落盘（`028ee24`）。
- Track 2 的四个格各只跑一次：`p27_h168_blend_scaled_reg_d` 并行启动 17:46:51 ~ 17:52:27（约 5.6 分钟）；`p27_h168_blend_scaled_ema3` 并行启动 17:46:53 ~ 17:52:23（约 5.5 分钟）；`p27_h336_blend_reg_d`、`p27_h336_blend_z100_d` 顺序跑 19:35:51 ~ 19:48:28（合计 12.6 分钟）。两个 168H 格（预测源 `p27_h168_blend_scaled` 落盘之后）以 `--cells` 并行启动、与 `p27_h336_mlp_28` 的训练同时跑（CPU 格，不碰显卡）；两个 336H 格由等在 `chain_gpu.log` 的 `chain_end=0` 之后的等待器以 `scripts/run_phase27_cells.py --track t2` 顺序跑，同一入口在 18 候选齐备后写出 `trigger.json`（只写一次）。
- `K_SLOW27` 判定 `reports/indep_ai/phase27_slow/trigger.json`：**不过线（0 / 18）**。DSR 历史体检重生成（`scripts/audit_dsr_history.py`）。

**18 个候选（0.08% / 0.15% 档跨集成组中位净夏普；近 10 折 = `2023-12 ~ 2026-05`；未过列的 ① ~ ⑤ 对应 `K_SLOW27` 的五条）**

| 候选 | 类别 | 信号 / 门槛 | 0.08% | 0.15% | 近 10 折 | 换手 | |ρ|(24H) | 极差 | 未过 | 五条全过 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `p27_h168_mlp_scaled` | 训练场 | demean 0.0053 / 0.0011 | 1.175 | 0.901 | 0.897 | 112.4× | 0.638 | 0.146 | ①②③④ |  |
| `p27_h168_blend_scaled` | 融合 | demean 0.0053 / 0.0011 | 1.787 | 1.544 | 1.837 | 116.2× | 0.670 | 0.616 | ④⑤ |  |
| `p27_h336_lgbm_28` | 训练场 | demean 0.0075 / 0.0015 | 0.726 | 0.468 | 1.478 | 54.6× | 0.516 | 0.241 | ①②④ |  |
| `p27_h336_lgbm_pm` | 训练场 | demean 0.0075 / 0.0015 | 0.583 | 0.370 | 1.095 | 56.2× | 0.499 | 0.165 | ①②④ |  |
| `p27_h336_mlp_28` | 训练场 | demean 0.0075 / 0.0015 | 1.375 | 1.060 | 1.486 | 108.2× | 0.622 | 0.271 | ④ |  |
| `p27_h336_blend_28` | 融合 | demean 0.0075 / 0.0015 | 1.334 | 1.054 | 2.011 | 70.4× | 0.663 | 0.384 | ④⑤ |  |
| `p27_h168_blend_sqrt_d` | 格 | demean 0.0053 / 0.0011 | 1.499 | 1.307 | 2.085 | 81.9× | 0.699 | 0.188 | ④⑤ |  |
| `p27_h168_blend_sqrt_ema3` | 格 | demean 0.0053 / 0.0011 / 平滑 3 天 | 1.218 | 1.140 | 2.193 | 25.2× | 0.658 | 0.177 | ⑤ |  |
| `p27_h168_blend_z100_d` | 格 | zscore 1 / 0.25 | 1.256 | 1.052 | 1.428 | 65.0× | 0.660 | 0.252 | ④⑤ |  |
| `p27_h168_blend_z125_d` | 格 | zscore 1.25 / 0.25 | 1.060 | 0.899 | 1.434 | 40.2× | 0.630 | 0.417 | ①② |  |
| `p27_h168_blend_z100_ema3` | 格 | zscore 1 / 0.25 / 平滑 3 天 | 0.803 | 0.721 | 1.520 | 21.4× | 0.645 | 0.150 | ①② |  |
| `p27_h168_pm_sqrt_d` | 格 | demean 0.0053 / 0.0011 | 1.195 | 0.964 | 1.474 | 69.2× | 0.568 | 0.200 | ①②④ |  |
| `p27_h72_blend_sqrt_d` | 格 | demean 0.0035 / 0.0007 | 1.186 | 0.978 | 1.362 | 68.4× | 0.731 | 0.197 | ①②④⑤ |  |
| `p27_h72_blend_z100_d` | 格 | zscore 1 / 0.25 | 1.410 | 1.163 | 1.580 | 66.9× | 0.725 | 0.381 | ④⑤ |  |
| `p27_h168_blend_scaled_reg_d` | 格 | demean 0.0053 / 0.0011 | 1.634 | 1.422 | 1.973 | 85.6× | 0.704 | 0.353 | ④⑤ |  |
| `p27_h168_blend_scaled_ema3` | 格 | demean 0.0053 / 0.0011 / 平滑 3 天 | 0.995 | 0.976 | 2.198 | 21.1× | 0.671 | 0.191 | ①②⑤ |  |
| `p27_h336_blend_reg_d` | 格 | demean 0.0075 / 0.0015 | 1.287 | 1.080 | 1.992 | 58.6× | 0.675 | 0.145 | ④⑤ |  |
| `p27_h336_blend_z100_d` | 格 | zscore 1 / 0.25 | 1.164 | 0.957 | 1.421 | 54.6× | 0.670 | 0.194 | ①②④⑤ |  |

- 带因果预测平滑的三格年化单边换手 21.1× ~ 25.2×（上限 45×），其余九格 40.2× ~ 85.6×；
  只差一条的是：`p27_h336_mlp_28`（1.375，未过 ④）；`p27_h168_blend_sqrt_ema3`（1.218，未过 ⑤）；只差两条的是：`p27_h168_blend_scaled`（1.787，未过 ④⑤）；`p27_h168_blend_scaled_reg_d`（1.634，未过 ④⑤）；`p27_h168_blend_sqrt_d`（1.499，未过 ④⑤）；`p27_h72_blend_z100_d`（1.410，未过 ④⑤）；`p27_h336_blend_28`（1.334，未过 ④⑤）；`p27_h336_blend_reg_d`（1.287，未过 ④⑤）；`p27_h168_blend_z100_d`（1.256，未过 ④⑤）；`p27_h168_blend_z125_d`（1.060，未过 ①②）；`p27_h168_blend_z100_ema3`（0.803，未过 ①②）。
- 量纲对齐重训的 `p27_h168_mlp_scaled` 对错配训练的 `p26_h168_mlp_28`（0.08% 档 1.202、换手 146.0×、极差 0.098）：换手 112.4×、极差 0.146、0.08% 档 1.175；配对 Bootstrap 见横向对比。
- 周期定律（任务书引用序列；有融合场的周期取融合运行）：RankIC 4H 0.0420 → 8H 0.0556 → 24H 0.1030 → 72H 0.1189 → 168H 0.1475 → 336H 0.1737；同周期 LightGBM 训练场 24H 0.0944 / 72H 0.1134 / 168H 0.1317 / 336H 0.1511；残差 RMSE 1.67%（4H）→ 16.37%（336H）。引用值逐项核对：4H 引用 0.042 / 重算 0.0420✓；8H 引用 0.056 / 重算 0.0556✓；24H 引用 0.103 / 重算 0.1030✓；72H 引用 0.119 / 重算 0.1189✓；168H 引用 0.1464 / 重算 0.1475✗。

**工程与口径（请研发团队确认）**
- `slow_ai` 扩展腿的构造（`scripts/run_phase27_track4.py`）对已入库的格来源（含带预测平滑的格）、训练场来源都经联合层真实解析器核对通过（只解析、不运行）；双周期配置在合成世界上端到端冒烟通过（`extra_ai_legs` / `xai_legs` / `ai_legs_detail` / 轧差 / 账务恒等式）。本次 K_SLOW27 不过线，双周期场与合体场不触发，扩展腿引擎没有任何正式运行使用（只由单测、解析核对与合成冒烟覆盖）。
- 落盘的 `trigger.json` 只给格写了执行档（训练场 / 融合运行的汇总没有顶层 `rules`，那里是 `null`）；横向对比的门槛列取各场配置快照里经登记核对的值（`check_ai_input27` 返回的 `tier`）。已落盘的判定文件不回改。
- 周期定律的引用值里 168H 与重算不符（任务书 0.1464，重算 0.1475——跨集成组中位数；三组均值 0.1480），其余四个周期的引用值按引用位数四舍五入都一致；如实披露、不改动任何读数。
- 守卫的外推值（1.18 / 1.11 小时）低于实际墙钟（109.8 / 111.0 分钟）：线性外推取前 18 个按折标记的速度，而前几折的拟合段最小。守卫是止损线、不是预测器；本次两场都在限内。
- `p27_h168_blend_scaled` 的三个集成组 0.08% 档净夏普 1.201 / 1.787 / 1.817（极差 0.616）——同一份预测在 D 路径格 `p27_h168_blend_scaled_reg_d` 上是 1.344 / 1.634 / 1.696（极差 0.353）。这是本轮唯一一组「同一份预测、换执行规则后极差收窄」的对照，只描述。

**Track 4 · 条件运行**（`K_SLOW27` 不过线、`K_CARRY_IDLE` 不过线 → 只触发胜出候选的触价 Maker 核验；胜出者 = `p27_q3_carry_idle`，5 年窗直接复用 `p27_q3_carry_idle_5y`，`p27_q3_best_5y` 不跑；`p27_q3_dual_ai_05` / `p27_q3_dual_ai_075` / `p27_q3_full` 不触发）

| 运行 | 净夏普 0.08% / 0.15% / Maker | 年化 | 累计 | 日线最大回撤 | 最低保证金率（中位组） | 降杠杆触发 | 封顶压缩 | 墙钟（分） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p27_q3_best_mk` | 2.364 / 2.023 / 2.340 | 43.73% | +147.80% | -11.80% | `g3` 37.75% | 4 | 21 | 6.9 |

启动（只跑一次；`--no-stress`；串行）：配置由 `scripts/run_phase27_track4.py --make-configs` 按两份触发判定机械生成，`uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`。

### 追加 3（收口；2026-12-27 21:20；Gate 1 记录、正式横向对比与全量档的收口事实）

- **Gate 1 记录**：`outputs/_gate1/p27.json`（格式 v4）在游离 HEAD 的干净检出 `4138a39` 上实际跑出——2733 passed、0 failed、0 error、0 skipped，pytest 29 分 2 秒（pytest 自报 1742.0 秒；记录器墙钟 1780.9 秒，含可信收集与 Ruff——报告提交 `cf3c788` 的说明里写的「pytest 29 分 41 秒」是后者；计划任务 BelowNormal 优先级；应收 / 实跑测试 ID 逐条对账；Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`））。
- **正式横向对比**：`scripts/compare_phase27.py --gate-1 passed --test-record outputs/_gate1/p27.json --capacity-audit` 在同一检出上生成 `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}` 与 `capacity_audit.{md,json}`（与 Gate 1 记录同一提交；生成时刻 2026-12-27T12:44:42 UTC）。
- **判定（只描述，不触发盲测解封）**：`K_SLOW27` 不过线（0 / 18）；`K_CARRY_IDLE` 不过线；`Q_v3` 五条晋级门禁全过的：没有（`p27_q3_carry_idle` 过 2 / 5（通过 ①、⑤；未过 ②、③、④））。不提名。
- **全量档**：`cf3c788` 的游离检出上 2,743 passed, 107 skipped，32 分 41 秒（计划任务 BelowNormal 优先级；skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）。
- **红线核对**：基线 `9faefc7` 到 `cf3c788`，锁定区（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）`git diff --stat` 为空（收口时由 git 逐项核对，合并提交的树与 `fea659b` 相同）；`src/indep_ai/` 的 AST 隔离不变；封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读。
- **墙钟**：从合并提交 `9faefc7`（12-27 15:21）到本追加落盘约 5 小时 59 分（执行指令规划墙钟约 5.9 小时、预算 8 小时）；GPU 链 15:42:14 ~ 19:35:45（234 分钟，规划「GPU ~2.65 小时」，两场 MLP 各约 110 分钟，见追加 2）。
- **提交**：`9faefc7`（Step 0：`feat/p26-slow-statarb-carry`（`fea659b`）以 `--no-ff` 合入 `main`，合并提交的树与 `fea659b` 逐字节相同；从它切出分支）；`c6d263d`（登记与三份原件）；`0d34947`（Track 2 工程底座：六份配置，门槛按 √(H/24) 对齐）；`028ee24`（两场 336H LightGBM）；`5ac74a0`（Track 1 工程底座：`trading.pred_ema_halflife_days` 因果预测平滑、`Cell27` 与 `K_SLOW27` 判定）；`464c420`（Track 1 八格）；`20dddd4`（Track 3 三场与 `K_CARRY_IDLE`）；`0072ccf`（周期定律总表按任务书引用序列取主干）；`7841d33`（横向对比在真实数据上跑通前的四处修正、`slow_ai` 腿的解析核对 / 合成冒烟）；`4138a39`（代码最终提交：Track 2 六场与四格、`K_SLOW27`、Track 4 的 `p27_q3_best_mk`、横向对比在真实数据上干跑后的修正、配置索引与登记追加 2——Gate 1 记录所在的提交）；`cf3c788`（由 Gate 1 记录生成的横向对比与容量审计；全量档在它的游离检出上跑出）；最后是文档提交；分支 `feat/p27-slow-scale-and-horizon` 已推送、未合并 `main`（合并留研发团队裁定）。
- **试验池口径的观察（留研发团队裁定）**：第七项的试验池由 `dsr.scan_dev_runs` 只扫描 `reports/indep_ai/` 一级目录里的入库运行；阶段十八 / 二十的零重训格当时落在一级目录、计入了试验池，阶段二十二起各阶段的格落在阶段子目录（本轮是 `reports/indep_ai/phase27_slow/runs/`），不再计入——`reports/indep_ai/phase*/runs/` 下共 174 个格（phase22_execution_stability 78 / phase23_orthogonal_alpha 63 / phase24_research 7 / phase25_midcap 6 / phase25_short 2 / phase26_slow 6 / phase27_slow 12）都不在试验池里；`K_SLOW27` 的 18 个候选里只有 6 场训练 / 融合运行进了试验池、12 个格没有；本轮的 `N_eff` 与 `DSR` 都按这个既有口径计算，没有改动扫描器。
- **周期定律引用值的显示**：横向对比里引用值与重算值的核对按引用位数四舍五入（4H / 8H / 24H / 72H 三位、168H 四位），报告把两个数统一显示成四位小数——8H 一行的「引用 0.0560 / 重算 0.0556✓」是三位小数下的一致，168H 的「引用 0.1464 / 重算 0.1475✗」是真不符（追加 2）。
