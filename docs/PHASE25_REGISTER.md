# Phase 25 事前登记：正交新支柱扩张（中市值 / 短周期 / Carry 扩容）与多支柱联合统一账户 `Q_v3`

> 登记时间：2026-12-26（开工前，先于任何业务代码、训练与回放）｜基线提交：`d1b3baa`
> （`main`，Phase 24 `feat/p24-joint-v2-and-cs-attn` @ `444f699` 的 `--no-ff` 合并提交；`main` @ `5298fd6` 是该分支尖端的祖先，合并提交的树与
> `444f699` 逐字节相同）｜分支：`feat/p25-orthogonal-pillars-qv3`。
> 设计依据：研发团队随任务下达的《Phase 25 任务规格书》（原件入库为 `docs/PHASE25_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase25_matrix.yaml`（原件入库为 `docs/phase25_matrix.yaml`）与执行指令 `PHASE25_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE25_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、过线判据与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、代码接线点的阅读、本机状态检查），没有训练、没有回放、
> 没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-26）

- **合并**：按任务书「前置合并」把 `feat/p24-joint-v2-and-cs-attn`（`444f699`，研发团队终审验收全票通过）以 `--no-ff` 合入 `main`，
  合并提交 `d1b3baa`（合并后断言 `HEAD^{tree}` 与 `444f699^{tree}` 相同）。合并后全量档在主检出上无窗口跑一次：
  **2568 passed、107 skipped，pytest 2,121.40 秒（35 分 21 秒；计划任务 BelowNormal 优先级，期间另有子进程在同一台机器上工作，耗时不与 Phase 24 自己的 1,690.56 秒可比）**，运行前后 `HEAD = d1b3baa`、工作树干净（107 个 skipped 都是依赖登记到 `2026-11-30` 的越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed；日志 `E:\E_workspace\_scratch\p25\logs\full_tier.log`）；通过后推送 `origin/main`，再从 `d1b3baa` 切出 `feat/p25-orthogonal-pillars-qv3`。
- **工作副本**：本轮直接在主检出 `E:\E_workspace\trading` 上工作，不另建 worktree。原因（工程侧）：同卷 NTFS 硬链接镜像在本机 HDD 上实测
  约 165 个文件 / 秒（`data/` 25 万个、`outputs/` 约 110 万个文件，全量镜像要数小时），而目录联接（junction）会让 `Path.resolve()` 穿透到
  主检出，使新快照里的仓内路径重新变成绝对路径（与 Step 0「新汇总写相对仓根路径」的裁决冲突，并使
  `tests/test_phase17_eng_fix.py` 的相对路径断言在 Gate 记录里失败）。每次长任务（测试档、正式实验）前后记录 `HEAD` 与工作树状态作校验。
- **Phase 24 的本地明细**：Phase 24 的运行产物只存在于它自己的 worktree（`E:\E_workspace\trading_wt_p24\outputs`）。本轮把其中主检出
  没有的 16 个顶层目录（`p24_q_*` 六场、`p24_mlp_cs_attn`、`p24_blend_lgbm_csattn`、`p24_cells`、`p24_t3_reg_*` 与 `p24_regress_*`、
  `_p24_regress_baseline`，共 882 个文件）以同卷硬链接补进主检出的 `outputs/`（只增不改、不搬移来源；两处共享同一份字节）。
- **登记之前的只读核对**：任务书第 0 节引用的 Phase 24 数字对入库汇总逐项一致——`p24_q_regd_10_net`（跨集成组中位数）`0.08%` 档
  净夏普 2.3087、`0.15%` 档 2.0407、年化收益 42.68%、日线最大回撤 -11.73%；`p24_q_base_a3` `0.08%` 档 1.7520；触价 Maker 2.375（见 Phase 24
  横向对比）；DSR 试验池（`reports/indep_ai/dsr_audit/summary.json`）87 场、`n_raw` 261、`N_eff` 2.7226（任务书写「停在 2.72」）。
  计划任务列表里没有本轮或仓库相关的残留任务，没有在跑的 python 进程。

### 0.2 研发团队对 Phase 24 的验收与裁决（执行指令开头一段，照录）

1. Phase 24（`feat/p24-joint-v2-and-cs-attn` @ `444f699`）终审验收结果**全票通过**；`PHASE24_REGISTER.md` 追加 10 的 6 项事项书面裁定：
   工程口径 K3 / K4 / K5 / K9 / K11 / K18 勘误 / K19 **全部确认通过**。
2. 正式确立 `p24_q_regd_10_net` 为新一代**开发期四支柱主力原型 `Q_v2`**，**盲测集（`2026-06-01+`）继续严格封存、本轮不解封**。
3. `p24_cap_28_a` 仅作对照组存档；Track 0 训练内剥离 `execution_watch` 确立为常设规范；`cost_aware.py` 折缓存退役沿用预批。
4. 历史汇总路径与 `stage` 标签**不回改**，仅从 Phase 25 新产出开始统一写相对仓根路径并按运行名前缀取 `stage` 标签。

## 1. 背景与基线事实（开工前对入库文件逐项核实）

- **`Q_v2`（`p24_q_regd_10_net`，纯开发窗 `2023-12-01 ~ 2026-05-31`，913 天）**：`0.08%` 档跨组中位净夏普 2.3087（组间 2.2373 ~ 2.4824）、
  `0.15%` 档 2.0407、年化收益 42.68%、日线最大回撤 -11.73%、盘后降杠杆触发 4 次、最低保证金率 0.3811、平均现货利用率 9.2%、
  AI 腿平均杠杆 0.348（`CTA` 0.106、`OI_Rev` 0.025）。任务书据此给出的两项边界结论：Top-20 × 24H × 28 维这条赛道上堆模型架构已触
  天花板（`N_eff` 停在约 2.72）；`Q_v2` 账本极度偏科（AI 单腿扛约 68% 收益、Carry 现货利用率均值仅 9.2%、OI_Rev 平均杠杆约 2.5%）。
- **DSR 试验池**：87 场、`n_raw` 261、`N_eff` 2.7226、`sr_var_daily` 3.1618e-04。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - `src/indep_ai/universe.py` 的 `monthly_cross_section` 以 `adv_rank <= top_n` 定池、`pool_rank` 记真实名次；下游（锁定的 `dataset.py`、
    `backtester.run_backtest`、`AiLeg`、格运行器）全部按 `pools[month]` 的成员名单取池，没有按 `pool_rank <= top_n` 再过滤的地方。
  - `TradingRules` 的字段序被七处测试锁定（阶段十八 ~ 二十四）；新字段排在 `regime_scale_mode` 之前时这些锁全部不受影响。
  - 单币基础权重 `base_weight` 只在 `run_backtest` 的两处被调用（阶段十映射与阶段九原映射）；`dense.cum_qv` 与
    `monthly_cross_section` 的 ADV 是同一个累计数组。
  - `replay()` 的 6 相位重放用 `i % decision_hours == 0 且 hour ∈ 相位` 选决策点：`decision_hours = 8` 时 `{4, 12, 20}` 三个相位没有任何决策点。
  - `window.hold_hours` 与 `trading.decision_hours` 之间没有联合校验；折的隔离带按标签跨度取 `purge_hours >= max(跨度, 24)`。
  - 联合层 `QuadAccount` 只有一个 AI 腿槽位（`self.ai`）；Phase 24 的 `p24_q_regd_10_net` 主 AI 腿是 `p23_blend_base_v2_r1` 的组级预测
    尾部子窗（K18 两道闸、`fold_offset = 11`）、`1.00×` 预算、D 路径 `0.5`、`R0_DEF`、内部轧差。
  - 登记册（只在慢档用例里强制）：`tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀表、`tests/test_phase12a_quad_and_tcn.py` 的
    联合层令牌锁 / `JOINT_MODULES` / `configs/joint/` 目录清单、两份测试里的 `src/indep_ai` 模块集合、`dsr.PHASES` 的阶段标签。

## 2. 红线与铁律

- **盲测集绝对封存**：`2026-06-01 00:00 UTC` 起的全部数据（封存盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+`）一个字节不读；
  全部面板物理止于 `2026-05-31 23:00 UTC`；`blind_test_unseal: false`。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、
  `configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **AST 字面量红线**：`src/indep_ai/`、`src/portfolio/`、`src/carry/` 的任何文件（含 docstring 与注释）不出现 `src.joint` / `src.data_ext` 字面量；
  `TradingRules` 新增字段不打乱既有测试锁定的旧字段相对位置。
- **默认关闭、零回归**：全部新开关代码缺省关闭，全关时 Phase 9 ~ 24 与 Phase 12-A / 12-B 的已入库结果逐位零回归。
- **零调参、各只跑一次**：每场正式实验（训练、格、联合运行、审计）只跑一次；看到任何结果之后不改阈值、不换种子、不追加未登记的实验。
  条件触发的运行未达触发条件**严禁补跑**，达触发条件**必须跑齐**；未过独立门槛的支柱**不进 Track 4**。
- **严禁针对 2024 年回撤局部打补丁或在 913 天窗口上反调规则符号；不接受单纯降杠杆缩波动；严禁调低 Track 2 的开仓门槛。**
- **资源红线**：GPU 训练期间本卡不同时跑测试或其他训练；联合运行在建世界阶段至多 2 个进程并发；每完一轨立即提交并推送。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。



## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存、窗口与通用常数（`phase25_matrix.yaml` 的 `seal_policy` / `runtime_budget`）

| 项 | 取值 |
| :--- | :--- |
| 开发池右端 | `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00`；全部轨道与适配器零读取 |
| AI 线窗口 | 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，`strict_v2`，9 种子 3 组（`[42, 1042, 2042]` / `[1024, 2024, 3024]` / `[2026, 3026, 4026]`） |
| 联合账户窗口 | 纯开发窗 `2023-12-01 ~ 2026-05-31`（913 天）；规则三腿读 `outputs/p23_dev_t3_panels`，主 AI 腿读 `p23_blend_base_v2_r1` 的组级预测尾部子窗 |
| 成本档 | 基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`（另报 Maker 档）；中市值轨道主计分档 `0.10%` |
| 工期 | 8 小时窗口：纯 CPU 主线约 5.0 小时，Track 1 触发条件轻量 GPU 训练则约 6.4 小时；联合运行建世界阶段至多 2 个进程并发 |
| 配对 Bootstrap | 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间（`Track 4` 相对 `p24_q_regd_10_net`） |

### 3.2 Track 1 · 中市值永续 AI（Rank 21–55；规格书第 1 节）

1. **名次切片开关**（`src/indep_ai/universe.py`，默认关闭）：`UniverseParams.rank_min: int = 1`（合法性 `1 <= rank_min <= top_n`；
   `rank_min > 1` 时不允许同时开启 `train_top_n` / `train_tier_weights`）；`monthly_cross_section` 的入池条件是
   `(adv_rank >= rank_min) & (adv_rank <= top_n)`，`pool_rank` 仍记真实 `adv_rank`；`pool_shortfall` 的目标席位数是 `top_n − rank_min + 1`；
   `rank_min == 1` 时与 Phase 9 ~ 24 逐位相同；`pipeline.py` 的 `universe` 解析白名单追加 `rank_min`（只在配置声明且 `> 1` 时写入快照）。
2. **流动性参与度硬帽**（`src/indep_ai/backtester.py`，默认关闭）：`TradingRules` 新增 `max_adv_participation: float | None = None` 与
   `reference_capital_usd: float = 100_000.0`。决策点对每个在池合约 `j`，有效单币权重上限收紧为
   `min(max_single_weight, max_adv_participation × ADV_j / reference_capital_usd)`——只压缩新开 / 加仓上限，不拦截退池 / 平仓；
   `ADV_j` 是该币当月因果 30 日 ADV；`max_adv_participation is None` 时逐位零影响。
3. **币池锁定参数**：`min_list_bars: 4320`、`adv_window_bars: 720`、`min_adv_usd: 10_000_000`、`rank_min: 21`、`top_n: 55`（至多 35 币，
   与 Top-20 交集严格为 0）、`max_missing_ratio: 0.05`、同 20 个稳定币剔除表。执行档 `db03`、`max_adv_participation: 0.002`、
   `reference_capital_usd: 100000.0`、`deadband_post_scale: true`、`order_review_conservative: true`、`execution_watch: true`、
   统一 P0 执行基线、锁定 LightGBM 超参（B2）。
4. **只读预检**（训练前，`reports/indep_ai/phase25_midcap/midcap_universe_audit.{md,json}`）：63 个自然月逐月入池数（中位 / 最小 / 最大）、
   与 Top-20 月度池的交集（强断言每月 = 0）、入池币 30 日 ADV 分位（P10 / P50 / P90）、1H 缺线率；冷启动防线：某月合格入池数 `< 5` 如实记录，
   **禁止放宽 `min_list_bars` 或 `min_adv_usd`**。
5. **`K_MID`**（记 `Mid_LGBM_best` = 2 场 A 路径 + 4 个 D / Regime 格共 6 格中 `0.10%` 档跨组中位净夏普最高者；5 条全满足才过线）：

| # | 条件 | 门槛 |
| :--- | :--- | :--- |
| 1 | `0.10%` 档跨组中位净夏普 | ≥ `1.10` |
| 2 | `0.15%` 档跨组中位净夏普 | ≥ `0.85` |
| 3 | 近 10 折（`2023-12 ~ 2026-05`）`0.10%` 档净夏普 | ≥ `0.80` |
| 4 | 年化单边换手 ≤ `90×` 且 `1,000 U`（`u5`）相对连续数量回撤 | ≤ `0.10` |
| 5 | 与 Top-20 `REGIME_D` 的基准档日收益相关性（跨组中位） | `abs(ρ) ≤ 0.50` |

6. **条件 GPU 补强**（仅 `K_MID` 过线时）：`p25_mid_mlp_28`（Rank 21–55、28 维、`M0` 骨架 96→64、`strict_v2`、单时点 `utc00` 成本感知、
   `--workers 3`、`fold_cache: true`、Phase 24 Track 0 提速；预计 60 ~ 75 分钟 GPU；**前 2 折外推总墙钟超过 2.5 小时则止损停机**、保留
   `Mid_LGBM_best` 进 Track 4）+ 零重训融合 `p25_mid_blend_28`（`p25_mid_lgbm_28 + p25_mid_mlp_28`）与 `p25_mid_blend_reg_d`
   （融合 + D 路径 + `R0_DEF`）。`Track1_best` = `{Mid_LGBM_best, p25_mid_blend_28, p25_mid_blend_reg_d}` 中 `0.10%` 档中位净夏普最高且
   种子极差 ≤ `0.30` 者（融合均未优于 `Mid_LGBM_best` 则直接用 `Mid_LGBM_best`）。

### 3.3 Track 2 · 短周期高流动性 AI（8H / 4H；规格书第 2 节）

- Top-20 标准币池；`window.hold_hours: 8`（`4`），`trading.decision_hours: 8`（`4`）；**成本门槛锁死**：`entry_thresh: 0.0020`、
  `exit_thresh: 0.0004`、`rebalance_deadband: 0.03`、`deadband_post_scale: true`、`order_review_conservative: true`、
  `funding_filter_24h_cap: 0.0008`、`folds.purge_hours: 24`；**禁止调低开仓门槛去迎合短周期小波动**。
- 6 相位敏感性：`decision_hours = 8` 时只有 `{0, 8, 16}` 三个 8H 相位有决策点；既有的 24H-only 相位表对 `decision_hours < 24` 跳过并如实标注
  `phases = "not_applicable (decision_hours < 24)"`，绝不强改 24H 相位逻辑。
- **`K_SHORT`**（记 `Track2_best` = 3 场运行 + 2 个格共 5 个里 `0.08%` 档跨组中位净夏普最高者；5 条全满足才进 Track 4）：
  ① `0.08%` 档跨组中位净夏普 ≥ `1.10`；② `0.15%` 档 ≥ `0.75`；③ 近 10 折 `0.08%` 档 ≥ `0.80`；④ 年化单边换手 ≤ `150×`；
  ⑤ 与 Top-20 24H `REGIME_D` 的日收益相关性跨组中位 `abs(ρ) ≤ 0.55`。

### 3.4 Track 3 · Carry 扩容跨 5 年双时代验真（规格书第 3 节）

- 面板：经唯一适配器 `src/joint/data_ext_adapter.py` 只读导出 `outputs/p25_dev_carry_5y_panels`，物理窗 `2020-07-01 00:00 ~ 2026-05-31 23:00 UTC`，
  强断言 `max(timestamp) < 2026-06-01`，审计落盘 `reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json`；导出口径与
  `p23_dev_t3_panels` 逐项相同（含 `reuse_break` 断层改名与 `volume > 0` 僵尸行剔除）。零新下载。
- 三场（完整 5 年窗 `2021-03-01 ~ 2026-05-31`，基于既有 `src/carry/` 引擎零魔改；未列出的规则常数与 `T3_ASVOL` 的 Carry 腿相同）：

| 运行 ID | 币池 | 规则与配额 |
| :--- | :--- | :--- |
| `p25_carry_base_5y` | `top_n: 15`、`min_perp_adv_usd: 50000000`、`min_spot_adv_usd: 20000000` | 入场 `0.15 / 0.15`、离场 `0.05`、`max_positions: 5`、`pair_spot_weight: 0.09`、`max_total_spot_weight: 0.45` |
| `p25_carry_wide_5y` | `top_n: 30`、`20000000`、`10000000` | 入场 `0.15 / 0.15`、离场 `0.05`、`max_positions: 8`、`pair_spot_weight: 0.075`、`max_total_spot_weight: 0.60` |
| `p25_carry_econ_5y` | 同上 | 入场 `0.10 / 0.10`、离场 `0.03`、`max_positions: 8`、`pair_spot_weight: 0.075`、`max_total_spot_weight: 0.60` |

- 每场独立拆报三段：完整 5 年（`2021-03 ~ 2026-05`）、早期牛熊段（`2021-03 ~ 2023-11`，1,005 天）、近期开发段（`2023-12 ~ 2026-05`，913 天），
  含净夏普、年化收益、累计净收益、最大回撤、平均现货利用率、最低保证金率与紧急基差 / 停牌退出次数。
- **`K_CARRY`**（候选相对 `p25_carry_base_5y`，5 条全满足才算过线；两者都过时取 5 年累计净收益更高者为 `Track3_best`）：
  ① 早期段累计净收益严格高于基准；② 近期段累计净收益严格高于基准；③ 5 年全期累计净收益提升 ≥ `+3.0` 个百分点；
  ④ 5 年单支柱日线最大回撤 ≤ `3.0%` 且 5 年全期净夏普 ≥ `3.0`；⑤ 最低保证金率 ≥ `40%` 且无异常基差爆仓（`0.15%` 压力档全期净收益亦高于基准）。

### 3.5 Track 4 · 多支柱联合统一账户 `Q_v3`（规格书第 4 节）

- `extra_ai_legs: []`（缺省空列表 = 与 Phase 24 `QuadAccount` 逐位完全相同）：允许在主 AI 腿之外挂 1 ~ 2 条独立 `AiLeg`（各自的 `name`、
  `reuse_preds`、`universe`、`trading` 预算与可选 RegimeScale）；全部永续腿（`CTA + Carry_perp + OI_Rev + 主 AI + extra_ai_legs`）共同服从
  `2.2 × Futures_Equity` 总永续名义硬上限、同一 `all_perp_deleverage`（触发 `2.5`、目标 `2.0`）、同一 `internal_netting` 与同一
  `bar_touch_fallback`；决策与撮合顺序固定 `CTA → Carry → OI_Rev → ai → extra_ai_legs（声明顺序）`；恒等式
  `Total_Equity_end − Initial_Equity == Σ(all_pillar_net_pnl) + Σ(netting_fee_rebate)` 误差 ≤ `1e-13`；账本与汇总逐条披露每条额外 AI 腿的
  独立净损益、归因夏普、年化换手、最高盯市杠杆与两两相关性矩阵。
- 触发矩阵（基线 `p24_q_regd_10_net` 与 `p24_q_base_a3` 复用已入库结果，不重跑）：

| 运行 ID | 触发条件 | 构成 |
| :--- | :--- | :--- |
| `p25_q3_carry_v2` | `K_CARRY` 过线 | `Q_v2` 仅把 `Carry` 替换为 `Track3_best` |
| `p25_q3_midcap` | `K_MID` 过线 | `Q_v2` + 第 5 支柱 `midcap_ai = Track1_best`（预算 `0.60×`，含 `max_adv_participation: 0.002`） |
| `p25_q3_short` | `K_SHORT` 过线 | `Q_v2` + `short_ai = Track2_best`（预算 `0.50×`） |
| `p25_q3_full` | 至少 2 轨过线 | `Q_v2` + 全部过线支柱合体 |
| `p25_q3_full_mk` | 存在任何 `Q_v3` 场 | 对最高夏普的 `Q_v3` 场叠加 `maker_fill_model: bar_touch_fallback` |

- 若 Track 1 / 2 / 3 全部证伪：Track 4 零运行，记录「全部新支柱独立证伪、不拼凑 `Q_v3`」。
- **`Q_v3` 晋级门禁**（相对 `p24_q_regd_10_net`，纯开发窗、不触发盲测；5 条同时满足）：
  ① `0.08%` 档跨组中位净夏普严格高于 `2.309` 且年化收益 ≥ `42.68%`；② 日线最大回撤浅于 `-11.73%`（或卡玛比率提升 ≥ `+0.30` 且
  MDD ≤ `12.0%`）；③ `0.15%` 档净夏普 ≥ `2.05` 且真实触价 Maker 净夏普 ≥ `2.38`；④ 全部集成组最低保证金率 ≥ `35%` 且盘后降杠杆触发次数
  ≤ `6`；⑤ Gate 1 v4 干净检出 0 fail / 0 error / 0 skip + 封存零越界。



## 4. 实验矩阵（`docs/phase25_matrix.yaml` 逐项抄录）与工程口径

### 4.1 Track 1（中市值；全部 21 折 × 9 种子、`db03`、统一 P0 基线、`execution_watch`、`max_adv_participation: 0.002`）

| 代号 | 模型与特征 | 路径 / Regime | 性质 |
| :--- | :--- | :--- | :--- |
| `p25_mid_lgbm_28` | LGBM，28 维 | A / off | 训练 |
| `p25_mid_lgbm_pm` | LGBM，36 维（+ Pack P + Pack M） | A / off | 训练 |
| `p25_mid_28_d` | 复用 `p25_mid_lgbm_28` | D（`resize_fraction: 0.5`）/ off | 零重训格 |
| `p25_mid_28_reg_d` | 复用 `p25_mid_lgbm_28` | D / `R0_DEF`（defensive） | 零重训格 |
| `p25_mid_pm_d` | 复用 `p25_mid_lgbm_pm` | D / off | 零重训格 |
| `p25_mid_pm_reg_d` | 复用 `p25_mid_lgbm_pm` | D / defensive | 零重训格 |
| `p25_mid_best_k1000_u5` / `_u10` | `Mid_LGBM_best`（`discrete: {initial_equity: 1000.0, min_notional: 5.0 / 10.0}`） | 同最佳格 | 零重训受限格 |
| 条件：`p25_mid_mlp_28` | `mlp_multitask`，28 维，单时点 `utc00` 成本感知，`--workers 3`，`fold_cache` | A / off | GPU 训练 |
| 条件：`p25_mid_blend_28` | `p25_mid_lgbm_28 + p25_mid_mlp_28` 截面 Z-score 50 / 50 | A / off | 零重训融合 |
| 条件：`p25_mid_blend_reg_d` | 复用 `p25_mid_blend_28` | D / defensive | 零重训格 |

### 4.2 Track 2（短周期；Top-20、成本门槛锁死）

| 代号 | 周期 | 模型与特征 | 性质 |
| :--- | :--- | :--- | :--- |
| `p25_h8_lgbm_28` | `hold_hours: 8`、`trading.decision_hours: 8` | LGBM，28 维 | 训练 |
| `p25_h8_lgbm_pm` | 同上 | LGBM，36 维 | 训练 |
| `p25_h4_lgbm_pm` | `hold_hours: 4`、`trading.decision_hours: 4` | LGBM，36 维 | 训练 |
| `p25_short_best_d` | 复用 `Track2_best` 的那一场运行 | D（`0.5`）/ off | 零重训格 |
| `p25_short_best_reg_d` | 同上 | D / defensive | 零重训格 |

### 4.3 Track 3 / Track 4

见第 3.4 / 3.5 节的两张表。触发判定的机械结果分别写
`reports/indep_ai/phase25_midcap/trigger.json`、`reports/indep_ai/phase25_short/trigger.json`、
`reports/carry/phase25_carry_5y/trigger.json`（判据、取值、门槛、逐条通过与总判定、最佳者）。

### 4.4 工程口径（工程侧为落地而取，任务包没有写明或写法有出入；请研发团队确认）

- **K25-1 工作副本**：主检出直接工作（第 0.1 节）。
- **K25-2 ADV 的取数**：硬帽在 `run_backtest` 每次月初刷新币池时按 `monthly_cross_section` 的同一算式从 `dense.cum_qv` 现算（窗口固定 720 小时，
  开启时 `pipeline` 核对 `universe.adv_window_bars` 与它相同），因此训练内回放、格运行器与任何调用方自动同口径、不需要改调用点；
  `reference_capital_usd` 是配置常数，`1,000 U` 受限格同样取 `100000.0`（与矩阵一致）——受限格与连续数量格只差离散成交一步。
- **K25-3 席位归因**：`pool_shortfall` 的空位仍按 ADV 降序依次记给未入池合约；锁定的 `dataset.py` 样本盘点调用它时只传 `top_n`，
  所以样本盘点里的「空位」是相对 `top_n = 55` 的（其中 20 个是被名次切片结构性排除的 Top-20 名次），预检报告按目标席位 35 报。
- **K25-4 相位表**：`decision_hours = 8` 时日频相位重放只跑 `{0, 8, 16}`，汇总里多出 `phase_sensitivity` 一段如实标注被跳过的
  `{4, 12, 20}`；`decision_hours = 4` 时六个相位全部适用；`decision_hours = 24` 的既有运行不出现这个键。
- **K25-5 样本时钟**：Track 2 只改 `window.hold_hours` 与 `trading.decision_hours`，样本时钟 `window.decision_hours` 保持锁定的 4H。
- **K25-6 相关性判据的档**：「基准档日收益」按字面取 `0.08%` 档（两侧同档）；中市值轨道另披露主计分档 `0.10%` × `0.10%` 的相关性，不参与判定。
  `REGIME_D` 取 Phase 23 的 `p23_blend_best_regime_d`。
- **K25-7 受限格的档**：`1,000 U` 受限格只重放该轨的主计分档（中市值 `0.10%`）；「相对连续数量回撤」= 最佳格在该档的跨组中位净夏普 −
  `u5` 格在该档的跨组中位净夏普。
- **K25-8 近 10 折净夏普**：`2023-12-01 ~ 2026-05-31` 的日收益算出的净夏普，跨集成组中位数。
- **K25-9 最佳者的选取**：`Mid_LGBM_best` = 6 个必跑格里 `0.10%` 档跨组中位净夏普的机械最大者（两个受限格在它选定之后才跑、配置复刻它的
  来源 / 路径 / Regime）；`Track2_best` = 3 场运行里 `0.08%` 档跨组中位净夏普的机械最大者，两个格以它为来源。
- **K25-10 Carry 的三段指标**：三场都用单支柱入口（`src/carry/pipeline.py` 的 `run_phase5_carry`，规则常数零魔改）；各段指标由各成本档的
  逐小时账本按段起点重新基化计算（累计净收益 = 段末权益 / 段初权益 − 1）；「最低保证金率」取段内持仓小时的最小值；
  `0.15%` 压力档的对比在 `0.15%` 档账本上做。
- **K25-11 额外 AI 腿的预算**：配置里五个预算键写显式数值（`0.60×` = `0.09 / 0.09 / 0.60 / 0.12 / 0.09`，`0.50×` = `0.075 / 0.075 / 0.50 / 0.10 / 0.075`，
  与 Phase 24 的预算缩放口径相同），`budget` 标签只用来核对；各腿的集成组与主 AI 腿同种子、同代号，单位 `g1 ~ g3` 按代号配对回放。
- **K25-12 `stage` 标签与路径**：运行名以 `p25_` 开头的汇总一律标阶段二十五（前缀优先于开关标签）；Phase 25 新产出的汇总 / 审计 JSON 里的
  仓内路径写成相对仓根的 POSIX 路径，历史已入库汇总不回改。

## 5. 触发规则、预登记晋级门禁与停止条件

- 条件触发只看对应 `trigger.json` 的机械判定：`K_MID` → Step 4 的 GPU 训练与融合、`p25_q3_midcap`；`K_SHORT` → `p25_q3_short`；
  `K_CARRY` → `p25_q3_carry_v2`；`count_passed(K_MID, K_SHORT, K_CARRY) >= 2` → `p25_q3_full`；存在任何 `Q_v3` 场 → 对其中 `0.08%` 档跨组中位
  净夏普最高的一场叠加触价 Maker（`p25_q3_full_mk`）。未触发的不补跑，触发了的必须跑齐。
- 停止条件：`p25_mid_mlp_28` 前 2 折外推总墙钟 > 2.5 小时 → 止损停机、保留折缓存、改用 `Mid_LGBM_best`；联合运行建世界阶段并发 ≤ 2。
- 晋级判定只按第 3.5 节的五条门禁在横向对比报告里给出，单场汇总只描述。

## 6. 交付清单与报告位置

| 产物 | 位置 |
| :--- | :--- |
| 中市值币池预检 | `reports/indep_ai/phase25_midcap/midcap_universe_audit.{md,json}` |
| Track 1 / 2 训练汇总 | `reports/indep_ai/<run_id>/`（`summary.md` / `summary.json` / `config_snapshot.yaml`） |
| Track 1 / 2 零重训格 | `reports/indep_ai/phase25_midcap/runs/<格>/`、`reports/indep_ai/phase25_short/runs/<格>/`（逐单明细留 `outputs/p25_cells/`） |
| 触发判定 | `reports/indep_ai/phase25_midcap/trigger.json`、`reports/indep_ai/phase25_short/trigger.json`、`reports/carry/phase25_carry_5y/trigger.json` |
| Carry 面板审计 / 三场汇总 / 三段拆报 | `reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json`、`reports/carry/p25_carry_*_5y/`、`reports/carry/phase25_carry_5y/segments.{md,json}` |
| 联合运行 | `reports/joint/p25_q3_*/`（只含触发的场） |
| 横向对比 | `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`（`scripts/compare_phase25.py`） |
| DSR 历史体检 | `reports/indep_ai/dsr_audit/summary.{md,json}`（重生成，纳入本轮新运行） |
| Gate 1 记录 | `outputs/_gate1/p25.json`（格式 v4，游离 HEAD 干净检出，0 fail / 0 error / 0 skip） |

## 7. 测试与 Gate 1

- 新增用例：`tests/test_phase25_tracks.py`（名次切片、ADV 硬帽、相位表、预检、格登记与触发判定的纯函数与合成世界）、
  `tests/test_phase25_joint_v3.py`（`extra_ai_legs` 全关零回归与多条腿的恒等式 / 上限 / 轧差 / 降杠杆）、`tests/test_phase25_compare.py`
  （横向对比：伪造入库树上的每条判定分支 + 入库复现用例，申请 `production_rule_sources` 夹具）。
- 同步的登记册：`dsr.PHASES` 追加 `("p25_", "阶段二十五")`（及其末位断言）、`JOINT_MODULES` 与 `P25_JOINT_CONFIGS`、
  `COST_AWARE_PREFIXES`（仅当 `p25_mid_mlp_28` 触发时追加 `p25_`）、`configs/*/README.md` 配置索引。
- 收口顺序：先提交全部 `src/`、`tests/`、`configs/`（含配置索引）→ 游离 HEAD 干净检出上一次性跑 Gate 1 v4（`outputs/_gate1/p25.json`）→
  用该记录生成正式横向对比 → 入库复现用例 → 全量档 → 补记本登记、`AGENTS.md`、`PROGRESS.md` 并推送。

## 追加记录

### 追加 1（2026-12-26）· 执行事实与三条独立赛道的结果

**总览**：三个独立门槛都不过线——`K_MID`（中市值 Rank 21–55）、`K_SHORT`（Top-20 的 8H / 4H 短周期）、`K_CARRY`（Carry 5 年扩容）。按规格书「全部新支柱独立证伪、不拼凑 Q_v3」，
Step 4 的条件 GPU 训练 `p25_mid_mlp_28` 与两场融合、Track 4 的五场条件联合运行 `p25_q3_carry_v2` / `p25_q3_midcap` / `p25_q3_short` / `p25_q3_full` / `p25_q3_full_mk`
一场都没有跑、没有落配置；不提名，现役路线（`C0-seq`、联合账户 `p24_q_regd_10_net`）不变。全部面板、训练与回放只用开发与内部验证池（独立 AI 线 21 折开发验证窗
2021-03-01 ~ 2026-05-31、联合层纯开发窗 2023-12-01 ~ 2026-05-31、Carry 面板 2020-07-01 ~ 2026-05-31 23:00 UTC），封存盲测集（2026-06-01 起）与实盘前瞻封存区
（2026-12-01 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。全部新开关默认关闭、全关零回归；锁定目录零改动。

**1. Step 0**：`feat/p24-joint-v2-and-cs-attn`（`444f699`）以 `--no-ff` 合入 `main`（合并提交 `d1b3baa`，已推送 `origin/main`），从 `d1b3baa` 切出 `feat/p25-orthogonal-pillars-qv3`。
阶段二十五的新汇总里，面板 / 输出路径写成仓库相对 POSIX 路径（`src/config.py:repo_path_text`），`stage` 按运行名前缀 `p25_` 认定；历史汇总不改。

**2. 工程底座（提交 `7da42da`）**：
- `src/indep_ai/universe.py`：`UniverseParams.rank_min`（默认 1）与名次切片审计 `rank_band_audit`；`pool_shortfall` 里名次落在切片之下的合约（对中市值切片就是 Top-20 参照池成员）
  是按设计不入池，不计为「空位的原因」。
- `src/indep_ai/backtester.py`：`TradingRules.max_adv_participation`（默认 `None` = 关闭）/ `reference_capital_usd`（默认 100,000，只在硬帽打开时生效；只压缩新开 / 加仓的单币上限，不拦截退出）、
  `base_weight(…, adv_cap)`、`adv_participation_caps`、计数 `n_adv_capped`；`PHASE_NOT_APPLICABLE`（决策时钟 < 24H 时被跳过的相位的如实标注）。
- `src/indep_ai/pipeline.py` / `report.py`：`aggregate()` 对不适用的相位写 `{"metrics": {}, "status": not_applicable}`，6 相位表渲染「不适用」行；`STAGE_P25`；
  `load_params` 解析 `rank_min`。
- `src/indep_ai/cells.py` Phase 25 段（`p25_all_cells` / `p25_run_cell` / `p25_mid_trigger` / `p25_short_trigger` / `p25_write_trigger`）；`scripts/run_phase25_cells.py`、
  `scripts/audit_phase25_midcap_universe.py`、`scripts/build_p25_carry_5y_panels.py`；`src/carry/pipeline.py` 的 `STAGE_P25` 与非基准档逐小时账本落盘（口径 K25-10）。
- `tests/test_phase25_tracks.py` 16 例（名次切片、ADV 硬帽、相位表、预检、格登记与触发判定）。

**3. Track 1 · 中市值 Rank 21–55（提交 `72963e2` 的两场训练 + 随本记录入库的六个格与触发判定）**
- 只读预检 `reports/indep_ai/phase25_midcap/midcap_universe_audit.{md,json}`（约 5 秒）：63 个月（2021-03 ~ 2026-05），
  成员数中位 35 / 最少 24（2021-03，上市满 180 天的合约不够）/ 最多 35；与 Top-20 月度池的交集合计
  0（强断言）；入池币 30 日 ADV 的 P10 / P50 / P90 = 5,824 / 10,987 / 21,321 万 USDT；
  月初因果缺线率最大 0.60%；冷启动月份 0 个。
- 两场训练（五场 LightGBM 同时在 CPU 上跑，18:24:40 启动；`p25_mid_lgbm_28` 墙钟约 29 分钟、`p25_mid_lgbm_pm` 约 29 分钟）：
  `p25_mid_lgbm_28`：0.10% 档净夏普 0.314、0.15% 档 0.057、近 10 折 -0.066、种子组极差 0.185、年化单边换手 79.0×、净盈亏 0.210（初始净值单位）、日线最大回撤 -25.52%；三段时代（2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）的净夏普 0.704 / 0.563 / -0.066（28 维）；
  `p25_mid_lgbm_pm`：0.10% 档净夏普 -0.171、0.15% 档 -0.384、近 10 折 -0.588、种子组极差 0.523、年化单边换手 63.4×、净盈亏 -0.187（初始净值单位）、日线最大回撤 -32.22%；三段时代（2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）的净夏普 -0.114 / 0.642 / -0.588（36 维）。
- 六个零重训格（`scripts/run_phase25_cells.py --track mid`，合计 1,620 秒；各格 `p25_mid_28_d` 582 秒、`p25_mid_28_reg_d` 335 秒、`p25_mid_pm_d` 319 秒、`p25_mid_pm_reg_d` 319 秒、`p25_mid_best_k1000_u5` 31 秒、`p25_mid_best_k1000_u10` 32 秒），0.10% 档跨组中位净夏普：
  `p25_mid_28_d` 0.304、`p25_mid_28_reg_d` 0.288、`p25_mid_pm_d` -0.156、`p25_mid_pm_reg_d` -0.186；`Mid_LGBM_best` = `p25_mid_lgbm_28`
  （来源 `p25_mid_lgbm_28`，A 路径）。两个 1,000 U 离散格请求订单 37,806 / 38,217 笔、拒单
  1,328 / 3,450 笔（拒单名义占请求名义的比例，各组 0.23% ~ 0.34% / 1.15% ~ 1.62%）；
  全账户事后敞口观测（`trading.execution_watch`）里结算之后账户仍超限的小时数（g1 / g2 / g3）：u5 592 / 540 / 540、u10 684 / 541 / 534，
  其中没有任何新成交的：u5 592 / 540 / 539、u10 684 / 541 / 534（价格漂移把旧仓推到限外，与阶段二十二-FIX 勘误 01 同一现象）；
  最长连续 24 / 23 小时，最大净敞口 0.231 / 0.237（上限 0.20）。
- `K_MID`（`reports/indep_ai/phase25_midcap/trigger.json`，最佳者 `p25_mid_lgbm_28`）：① 0.10% 档净夏普 0.314（≥ 1.10，未过）；② 0.15% 档 0.057（≥ 0.85，未过）；
  ③ 近 10 折 -0.066（≥ 0.80，未过）；④ 0.10% 档年化单边换手 79.0×（≤ 90）且 1,000 U / 5 U 回撤 -0.054（≤ 0.10，负值 = 受限格更高；u10 是 -0.077）→ 通过；
  ⑤ 与 `REGIME_D` 的 |ρ| 0.176（≤ 0.50，两侧同取 0.08% 档；0.10% 对 0.10% 是 0.176）→ 通过。**不过线**（①②③ 未过）。
- 读数：与 Top-20 24H 的相关性确实很低（六个连续数量对象的 |ρ| 0.16 ~ 0.19；两个受限格只有 0.10% 档，|ρ| 0.170 ~ 0.179），但净夏普远不到门槛；两场训练场近 10 折的净夏普都是负的
  （-0.066 / -0.588）；另加 Batch 2 的 36 维比 28 维差（-0.171 对 0.314）；
  D 路径与 R0_DEF 叠加没有改变结论（四个格相对来源训练场的 0.10% 档净夏普差：`p25_mid_28_d` -0.010、`p25_mid_28_reg_d` -0.027、`p25_mid_pm_d` 0.015、`p25_mid_pm_reg_d` -0.014；高于来源的只有 `p25_mid_pm_d`，仍为负）。流动性参与度硬帽按登记常数不起作用：
  上限 = 0.002 × 30 日 ADV / 100,000 USDT，入池门槛（30 日 ADV ≥ 1,000 万）下最低也是 0.20，高于单币权重上限 0.15（汇总里没有它的计数，这一条是由常数推出的、不是量出来的）。

**4. Track 2 · Top-20 短周期 AI（提交 `72963e2`）**
- 三场训练（与 Track 1 同时跑）：`p25_h8_lgbm_28`：0.08% 档净夏普 0.414、0.15% 档 0.192、近 10 折 -0.967、种子组极差 0.527、年化单边换手 27.9×、净盈亏 0.153（初始净值单位）、日线最大回撤 -18.02%；三段时代（2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）的净夏普 1.742 / -0.446 / -0.967（8H，28 维）；
  `p25_h8_lgbm_pm`：0.08% 档净夏普 0.338、0.15% 档 0.108、近 10 折 -0.896、种子组极差 0.205、年化单边换手 26.7×、净盈亏 0.115（初始净值单位）、日线最大回撤 -17.13%；三段时代（2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）的净夏普 1.407 / 0.749 / -0.896（8H，36 维）；`p25_h4_lgbm_pm`：0.08% 档净夏普 -0.311、0.15% 档 -0.526、近 10 折 -0.684、种子组极差 0.535、年化单边换手 12.7×、净盈亏 -0.072（初始净值单位）、日线最大回撤 -12.14%；三段时代（2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）的净夏普 -0.049 / -0.539 / -0.684（4H，36 维）。
- 两个零重训格（合计 371 秒）：`p25_short_best_d` 0.502、`p25_short_best_reg_d` 0.607
  （0.08% 档，来源都是 `p25_h8_lgbm_28`）；`Track2_best` = `p25_short_best_reg_d`。
- `K_SHORT`（`reports/indep_ai/phase25_short/trigger.json`）：① 0.08% 档净夏普 0.607（≥ 1.10，未过）；② 0.15% 档 0.394（≥ 0.75，未过）；
  ③ 近 10 折 -0.784（≥ 0.80，未过）；④ 年化单边换手 26.3×（≤ 150，通过）；⑤ |ρ| 0.313（≤ 0.55，通过）。**不过线**。
- 读数：低换手伴随的是低持仓——本机账本上三场训练场的平均总敞口只有 4.85% / 5.04% / 1.30%、
  持仓小时占比 38.76% / 39.44% / 19.45%、最长连续空仓
  128 / 117 / 193.7 天：在锁死的开仓门槛
  （entry 0.0020）下 AI 腿大部分时间不交易；近 10 折三场都为负。8H 决策的 6 相位表只重放 {0, 8, 16} 三个单相位，其余三个按口径 K25-4 如实标注
  not_applicable（4H 六个相位全部适用）。

**5. Track 3 · Carry 5 年扩容（提交 `d13fe7c`）**
- 面板导出 `scripts/build_p25_carry_5y_panels.py`（1,709 秒；永续 12,377,006 行、现货 13,717,804 行、metrics 11,236,136 行；2020-07-01 ~ 2026-05-31 23:00 UTC，
  右端硬性截在开发窗边界；同名复用 / 面值变更断层 2 处），审计 `reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json`。
- 三场 Carry（三场并行，各约 5 分钟；0.08% 基准档；入库 `summary.{json,md}` 与 `config_snapshot.yaml`，逐小时账本与逐配对记录留本机 `outputs/`）：
  `p25_carry_base_5y` 完整 5 年累计净收益 +25.04%、净夏普 6.364、最大回撤 -0.16%、
  最低保证金率 28.36%（早期段 +15.40%、近期段 +8.35%）；
  `p25_carry_wide_5y` 5 年 +25.90%（早期 +17.66%、近期 +7.00%）、净夏普 4.139、最大回撤 -1.68%、最低保证金率 26.13%；
  `p25_carry_econ_5y` 5 年 +32.87%（早期 +20.29%、近期 +10.46%）、净夏普 5.427、最大回撤 -1.56%、最低保证金率 25.04%。
  保证金减半次数（5 年合计）10 / 46 / 60，缺线强平退出
  0 / 3 / 3，紧急基差退出都是 0。
- `K_CARRY`（`reports/carry/phase25_carry_5y/{segments.md,segments.json,trigger.json}`，由 `scripts/compare_phase25.py --carry-report` 只写一次）：`p25_carry_wide_5y` 近期段、全期提升（+0.85% < +3 个百分点）、
  保证金率与 0.15% 压力档（+22.81% 对基准 +23.59%）三条未过；`p25_carry_econ_5y` 早期段、近期段、全期提升（+7.83%）、
  回撤与夏普、0.15% 压力档（+26.65% 对 +23.59%）都过，只差最低保证金率 25.04% < 40%。**不过线**（`p25_q3_carry_v2` 不跑）。
- 读数：⑤ 的「最低保证金率 ≥ 40%」对现役配比本身就不成立——基准 `p25_carry_base_5y`（现役 `T3_ASVOL` 原配 Carry）自己的最低保证金率也只有 28.36%
  （账户的自动减半线是 30%）；是否修订这条门槛留研发团队裁定，本轮不改。`p25_carry_econ_5y` 的 5 年累计净收益比基准高 7.83%（年化 4.34% → 5.56%，两个历史周期都更好），最大回撤 -1.56% 仍在 3% 上限之内。

**6. Track 4 · 联合统一账户 `Q_v3`**：`extra_ai_legs` 的工程（分支 `feat/p25-joint-v3`，提交 `d1840f0`，合并提交 `49655f9`；`src/joint/quad_pillar.py` / `quad_pipeline.py` 默认关闭，全关与阶段二十四的 `QuadAccount` 逐位零回归，
`tests/test_phase25_joint_v3.py` 29 例）先行落地；三个门槛都不过线，五场条件联合运行一场都没有跑，`P25_JOINT_CONFIGS` 为空。

**7. Step 6 · 横向对比与测试（代码随本记录一并提交）**
- `src/joint/compare_p25.py` + `scripts/compare_phase25.py` + `tests/test_phase25_compare.py`（8 passed、1 skipped：入库复现用例在 `historical` 层、报告落盘前按设计跳过）。**没有写「在伪造入库树上的完整报告」用例**：
  完整组装路径第一次是在真实落盘数据上干跑的，干跑查出并修掉了以下缺陷（修复之前没有落盘任何报告）——`build_p25_report` 里 `carry_inputs` 的调用漏了关键字参数；
  `gate7_facts` 传了规格字典而不是运行名；中市值格汇总的基准档是主计分档 0.10%，`check_cell25` 却按 0.08% 核对、`sharpe_008` 直接取了视图的基准档；近期 / 换手 / 切片在训练场与格上不同档
  （新增 `view_at` 统一到各轨的主计分档）；表格单元里出现竖线、一个表被当成单个列表项拼进 Markdown；档位文字把 0.10% 写成 10%；K_CARRY 判定列是原始键名；`expected_max_sr` 当成了标量。
- DSR 历史体检重生成（`reports/indep_ai/dsr_audit/summary.{md,json}`）：试验池 92 场、n_raw 276、N_eff 2.9957
  （任务书引用的基线 2.78；去掉本阶段五场训练场是 87 场 / 261 / 2.7226）。N_eff 上升的代价是多重检验的基准同时抬高：体检名单 10 条里中位集成组 DSR(N_eff) ≥ 0.95 的从 10 条降到
  8 条、三个集成组全过的从 7 条降到 2 条（中位集成组掉线的是 `G2-0-new`、`C1-fix`）；`DSR(N_raw)` 仍是 0 条。
- 日常档：第一次 3 条失败是编辑中途的时序假象（登记册锁 `JOINT_MODULES` 还没登记 `compare_p25.py`、该文件尚未入库），单独重跑全部通过；第二次 1936 passed（d13fe7c 上，与 Track 1 的格并行，159 秒）；第三次 1936 passed（d13fe7c 加上本记录一并提交的全部改动，148.58 秒，经计划任务 BelowNormal 优先级启动）。
- Gate 1 v4 记录、正式横向对比与全量档见追加 2。

**8. 留研发团队裁定**
1. `K_CARRY` ⑤ 的「最低保证金率 ≥ 40%」：基准自己的最低保证金率只有 28.36%（自动减半线 30% 的账户里），这条门槛对现役配比不成立；
   `p25_carry_econ_5y` 其余四条都过。
2. 流动性参与度硬帽的登记常数（0.002 × ADV / 100,000 USDT）在入池门槛下最低也是 0.20 > 单币权重上限 0.15，本轮不起作用；是否改常数或保留为形式审查留裁定。
3. 短周期赛道的开仓门槛（entry 0.0020，本轮禁止调低）让 8H / 4H 的 AI 腿大部分时间空仓；是否另立项检验更低的门槛留裁定。
4. 「N_eff 推破 2.78」的解读：它来自五场与既有试验池低相关的新序列，试验池更分散的同时抬高了 DSR 的多重检验基准（体检名单 10 / 10 → 8 / 10）；
   不构成任何一条新策略有效的证据，也不改变 `BL_28_R1` / `REGIME_D` 等候选的既有结论。
5. `segments.md` 的判定列保留了落盘时的写法（原始键名）；横向对比报告里用 `render_carry_markdown(..., labelled=True)` 渲染成带取值的中文，`segments.md` 仍可逐字节复现。
6. 是否把统一 P0 执行基线设为代码默认（阶段二十起留待裁定的一条）本轮不变。

### 追加 2（2026-12-26）· Gate 1 记录、正式横向对比与全量档

- 游离 HEAD 的干净检出 `d653a59`（全部 `src/`、`tests/`、`configs/` 含三份配置索引都已提交）上一次性跑出 Gate 1 v4 记录 `outputs/_gate1/p25.json`：2619 passed、0 failed、0 error、0 skipped，pytest 29 分 36 秒
  （计划任务 BelowNormal 优先级），应收 = 实跑、应收出自可信收集、必测项逐 ID 实际通过，Ruff ok。
- 正式横向对比由该记录生成（`scripts/compare_phase25.py --gate-1 passed --test-record outputs/_gate1/p25.json`，约 12 秒）→ `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`：
  封存核验 21 / 21 份输入、246 条日收益序列，最晚末日 2026-05-31；账务恒等式最大误差
  1.34e-14、轧差恒等式 1.71e-14；逐档重算指标 201 条序列；三个触发判定落盘对重算全部一致
  （mid 16 项、short 13 项、carry 35 项）；第七项观察门槛：本阶段五场训练场里中位集成组 `DSR(N_eff)` ≥ 0.95 的 0 / 5。
- 全量档（报告提交 `78c02ec` 的游离检出、报告落盘之后，计划任务、运行期间仓库不动）：2,622 passed, 107 skipped，30 分 4 秒（计划任务 BelowNormal 优先级）
  ；107 个 skipped 都是依赖登记到越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed；比 Gate 1 记录多出的 passed 是只在全量档运行的
  `historical` 入库复现用例（含阶段二十五自己的 `test_landed_p25_report_is_reproduced_from_the_landed_runs`）。
- 没有写的用例（披露）：`tests/test_phase25_compare.py` 没有「在伪造入库树上的完整报告」用例，完整组装路径靠真实落盘数据上的干跑与入库复现用例覆盖；`Q_v3` 的逐腿归因、配对 Bootstrap 与晋级判定
  在正式报告里都是零运行分支（判定逻辑只在合成用例上验证过）。
- 全部新开关默认关闭；封存盲测集与实盘前瞻封存区一个字节都没有读；本阶段不提名。
