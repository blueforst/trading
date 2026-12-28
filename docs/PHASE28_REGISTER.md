# Phase 28 事前登记：零重训信号层大小周期融合、14 维跨尺度长周期特征与适度扩容（~55k）原生多尺度神经网络 `mlp_multiscale`

> 登记时间：2026-12-27（开工前，先于任何业务代码、训练与回放）｜基线提交：`c09cd39`
> （`main`，Phase 27 `feat/p27-slow-scale-and-horizon` @ `f647218` 的 `--no-ff` 合并提交；合并前 `main`、`origin/main` 与合并基都是 `9faefc7`，
> 合并提交的树与 `f647218` 逐字节相同）｜分支：`feat/p28-multiscale-native`。
> 设计依据：研发团队随任务下达的《Phase 28 任务规格书》（v1.0 · 15 小时旗舰版，原件入库为 `docs/PHASE28_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase28_matrix.yaml`（原件入库为 `docs/phase28_matrix.yaml`，版本 `1.0-15h`）与执行指令 `PHASE28_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE28_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、过线判据与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、三份预测源的主键核对、代码接线点的阅读、本机状态检查），没有训练、
> 没有回放、没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-27）

- **合并**：按任务书「前置合并」把 `feat/p27-slow-scale-and-horizon`（`f647218`，研发团队终审验收全票通过）以 `--no-ff` 合入 `main`，
  合并提交 `c09cd39`（合并后断言 `HEAD^{tree}` 与 `f647218^{tree}` 相同），推送 `origin/main`（`origin/main = c09cd39`）；合并提交的树与
  Phase 27 收工时跑过全量档的提交逐字节相同（阶段二十七：2,733 passed、0 skipped），所以不另跑合并后的全量档。随后从 `c09cd39` 切出
  `feat/p28-multiscale-native`。
- **工作副本**：本轮直接在主检出 `E:\E_workspace\trading` 上工作，不另建 worktree（理由同阶段二十五 ~ 二十七登记）。开工时 `ListSessions` 里
  只有本会话在活动（Phase 27 的会话 idle、其余同仓会话均 idle、最近更新早于本轮），没有在跑的 python 进程，计划任务列表里没有本仓库相关的
  残留任务，显卡上只有桌面进程（约 1.8 GB）。每次长任务（测试档、正式实验）前后记录 `HEAD` 与工作树状态作校验。
- **登记之前的只读核对**（任务书第 0 节引用的数字对入库文件逐项核对；0.08% 档均为跨集成组中位数）：
  - `p23_blend_base_v2_r1`（`reports/indep_ai/p23_blend_base_v2_r1/summary.json`，24H 主预测源）：`0.08%` 档净夏普 `1.5524`、年化 `21.81%`、
    日线最大回撤 `-12.41%`；`0.15%` 档 `1.2957`；Maker `1.7003`；`aggregate.diagnostics.mean_rank_ic.median = 0.1030`。任务书引用
    `0.1030` 一致。
  - `p27_h168_blend_scaled`（168H 慢预测源）：`0.08%` 档 `1.7872`、年化 `29.37%`、日线最大回撤 `-14.32%`；`0.15%` 档 `1.5444`；Maker `1.9330`。
    任务书引用 `1.787 / 1.544 / 1.933` 逐项一致（AGENTS.md 阶段二十七段落引用的 `DSR(N_eff) = 0.9996` 见 DSR 体检）。
  - `p27_h336_blend_28`（336H 长预测源）：`0.08%` 档 `1.3341`；`aggregate.diagnostics.mean_rank_ic.median = 0.1737`。任务书引用 `0.1737` 一致。
  - `REGIME_D`（`reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json`）：`0.08%` 档净夏普 `g1 / g2 / g3 = 1.4835 /
    1.6655 / 1.6438`，中位 `1.6438`、种子组极差 `0.1820`，年化单边换手 `48.3× / 55.7× / 58.3×`；`0.15%` 档中位 `1.4624`。任务书引用 `1.644` 一致。
  - 三个预测源的组级预测（`outputs/<运行名>/predictions_g{1,2,3}.parquet`）：每组 `229,724` 行、`11,508` 个决策时点（= 1,918 天 × 6 个 4H 时钟
    相位）、列 `timestamp / symbol / fold / y_true / y_hat / sigma_day`；三源的 `(timestamp, symbol, fold)` 主键在三个集成组上**逐行全等**，
    `sigma_day` 逐位相同；`y_hat` 全部有限，尺度（全表标准差）`24H 0.0021 / 168H 0.0080 / 336H 0.0120`；`y_true` 的空值 `191 / 1,064 / 2,072`
    （窗末没有前向标签的行，不影响预测）。
  - `p24_q_regd_10_net`（`Q_v2` 近期 913 天）与 `p26_q_v2_5y`（`Q_v2` 5 年）：任务书引用 `2.309 / 42.68% / -11.73% / 2.041 / 2.375` 与
    `1.996 / 36.62% / -12.64%`，与阶段二十七登记第 0.1 节的核对相同（本轮未改写）。
  - 本机：16 逻辑核、66 GB 内存、RTX 3060 6 GB；空闲。

### 0.2 研发团队对 Phase 27 的验收与裁定（执行指令开头一段，照录）

研发团队已完成对 Phase 27（`feat/p27-slow-scale-and-horizon` @ `f647218`）的终审验收，结果 **全票通过**（一次性游离 HEAD Gate 1 v4 干净通过、
执行墙钟精准贴合规划），并对你 `PHASE27_REGISTER.md` 全部待确认事项作出正式书面裁定：

1. 批准将 `feat/p27-slow-scale-and-horizon`（`f647218`）合入 `main`；
2. 全部认可 `K27-1 ~ K27-15`（含追加 1 分块续跑月份退役修复、`IDLE_COUNT_KEYS` 计数口径与 `quad_p27.py` 拆解）；
3. 确认周期定律里 168H RankIC 的差异系单组中位（`0.1464`）与三组中位（`0.1475`）之别，以三组中位重算为准；
4. 认可 `dsr.scan_dev_runs` 保持只扫 `reports/indep_ai/` 一级目录的既有口径，并认可联合层 `data.source` 保持现有落盘顺序、报告渲染相对路径。

## 1. 背景与基线事实

- **周期定律**：`RankIC` 随周期单调攀升 `4H 0.0420 → 8H 0.0556 → 24H 0.1030 → 72H 0.1189 → 168H 0.1475 → 336H 0.1737`；量纲对齐后的
  `p27_h168_blend_scaled` 是全库单策略历史最高净夏普 `1.787`（`0.15% = 1.544`、Maker `1.933`），`p27_h168_blend_sqrt_ema3` 换手 `25.2×`、
  近 10 折 `2.193`；336H 上可导成本感知 MLP 对树模型 `+0.65`（`1.375` 对 `0.726`）。
- **瓶颈**：全部周期模型共享同一组 28 维 7 天输入特征（看不到 14d / 30d / 60d 结构），独立慢周期腿与 24H 的相关性卡在 `0.66 ~ 0.70`；
  现役多任务 MLP 只有 `9.6k` 参数（`96→64`），不足以承载多尺度输入与原生多周期联合输出头。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - 状态机入口 `src/indep_ai/backtester.py::_phase10_decision`：资金费过滤与崩盘防线之后、组合约束与订单复核之前是阶段二十弱信号滤网的插入点
    （`weak`），`reward_reject` 路径 B 也在同一位置拒绝可选新腿——大周期方向门控放在同一处；`_decision_scores` 给出进入状态机的截面去均值分数。
  - `src/indep_ai/blend.py`：两个源在同一决策时点截面上各做 Z-score 后 50 / 50（`|V_t| ≥ 4`、`σ > 1e-8`，否则该时点跳过）——多周期加权融合沿用
    同一口径，只是权重任意正数、并乘回 24H 源的截面标准差。
  - `src/indep_ai/batch2_features.py` + `pipeline.build_world / with_batch2`：特征列追加在 `SampleTable.tab` 之后、`dataset.py` 零改动的既有模式；
    `window.batch2_feature_groups` 由 `load_params` 单独解析挂在 `AiParams` 上（口径 K9）——多尺度特征照此。
  - `src/indep_ai/cost_aware.py::fit_predict_cost_aware`：交易项与预测还原都读模型输出的第 `0` 列（`[:, 0] × std_main + mu_main`），辅助头读第
    `1 ~ 4` 列；`mlp_cs_attn` 是在同一个函数里加分支的先例（口径 K11）——`mlp_multiscale` 把交易预测放在第 `0` 列即可复用全部交易项管线。
  - `src/indep_ai/train_schedule.py::label_reach / split_rows`：`strict_v2` 的两处分界按 `label_reach` 截断；多周期头的最晚跨度 `168h` 必须并入。
  - `src/indep_ai/dataset.py`（锁定）的 `forward_labels(dense, symbol_idx, hour_idx, H)` 与 `residual_labels` 可直接调用得到任意跨度的含资金费
    残差标签；`forward_aux_labels` 给出 4 个风险辅助头。
  - 零重训格运行器 `src/indep_ai/cells.py` 的 `Cell27` 带信号模式 / 门槛 / 预测平滑 / 路径 / Regime 覆写键；本轮新增 `Cell28`（多周期结合格）。
  - 登记册（只在慢档用例里强制）：`tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀表与逐阶段清单、`tests/test_phase12a_quad_and_tcn.py`
    的 `JOINT_MODULES` / `configs/joint/` 精确集合、`src/indep_ai/dsr.py` 的 `PHASES` 及其尾部断言、`tests/test_phase11_dual_audit.py` 对全部
    `configs/**/*.yaml` 与 `src/**/*.py` 字符串常量的红线日期扫描、`INDEP_MODULES`（`src/indep_ai/` 模块集合，九个测试文件）。

## 2. 红线与铁律

- **盲测集绝对封存**：`2026-06-01 00:00 UTC` 起的全部数据（封存盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+`）一个字节不读；
  全部面板物理止于 `2026-05-31 23:00 UTC`；`blind_test_unseal: false`。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、
  `configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **AST 字面量红线**：`src/indep_ai/`、`src/carry/`、`src/portfolio/`、`src/stat_arb/` 的任何文件（含 docstring 与注释）不出现 `src.joint` /
  `src.data_ext` 字面量；下层令牌锁（`outputs/` 等）照旧。
- **默认关闭、零回归**：全部新开关（`trading.macro_gate_min_z` 与回测器的 `entry_gate`、`window.multiscale_features`、`model.kind: mlp_multiscale`）
  代码缺省关闭 / `None` / `false`，全关时 Phase 9 ~ 27 的已入库结果逐位零回归。
- **零调参、各只跑一次**：每场正式实验（训练、格、融合、联合运行、审计）只跑一次；看到任何结果之后不改阈值、不换种子、不追加未登记的实验。
  条件触发的运行未达触发条件**严禁补跑**，达触发条件**必须跑齐**。
- **绝不重复已证伪路线**：Phase 6 `O1`、Phase 15-A `CS_BASIS`、Phase 19-R `R1/R2/R3`、Phase 24 `mlp_cs_attn` / `capital_blend`、Phase 25 中市值
  Rank 21–55 / 4H–8H 独立主策略、Phase 26 无监督 PCA / OU 统计套利、Phase 27 Classic 机会型 Carry。
- **资源红线**：GPU 三场训练严格串行（训练期间显卡不并行跑别的任务，含碰显卡的测试）；`--workers 3`、`fold_cache: true`；Track 4 联合运行
  一律串行（至多 1 个联合进程）；每完一轨及每完 1 场 GPU 训练立即提交并推送 `origin/feat/p28-multiscale-native`。
- **多周期零泄漏红线**：`mlp_multiscale` 同时监督 `[24H, 72H, 168H]` 三个周期头，`folds.purge_hours: 168` 与 `boundary_version: strict_v2` 必配，
  `label_reach` 并入 `168h`（`fit` 样本 `t + 168h < val_start`、`val` 样本 `t + 168h < test_start`），单测强断言改动未来 K 线影响严格 `0.0`。
- **Classic 主晋级公平**：全部 `Q_v3` 竞争与晋级门禁 `spot_collateral_ratio: 0.0`。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。

## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存、窗口与通用常数（`phase28_matrix.yaml` 的 `seal_policy` / `runtime_budget`）

| 项 | 取值 |
| :--- | :--- |
| 开发池右端 | `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00`；全部轨道零读取 |
| AI 线窗口 | 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，`strict_v2`，`val_days = 30`，9 种子 3 组（`[42, 1042, 2042]` / `[1024, 2024, 3024]` / `[2026, 3026, 4026]`） |
| 联合账户窗口 | 近期 `2023-12-01 ~ 2026-05-31`（913 天）；完整 5 年 `2021-03-01 ~ 2026-05-31`（1,918 天）；早期段 `2021-03-01 ~ 2023-11-30` |
| 成本档 | 基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`；另报 Maker 档 |
| 工期 | 15 小时预算、规划墙钟约 11.6 小时（GPU 约 5.75 h + CPU 约 5.85 h）；必跑 GPU 训练 3 场；联合进程至多 1 个并发；每轨 / 每场 GPU 收口即推送 |
| GPU 止损 | 单场进度外推上限 `3.0` 小时（新完成折标记 ≥ `18` 个时外推） |
| 配对 Bootstrap | 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间 |

### 3.2 Track 1 · 零重训信号层大小周期结合（规格书第 1 节）

- 预测源：`p24 = outputs/p23_blend_base_v2_r1`、`p168 = outputs/p27_h168_blend_scaled`、`p336 = outputs/p27_h336_blend_28`（已入库的 21 折 × 3 集成组
  预测，`(timestamp, symbol, fold)` 主键断言全等，绝不回写源文件）。
- **`mode: weighted`**：决策时点 `t` 的截面上 `z^(h)_{t,j} = (p^(h)_{t,j} − μ^(h)_t) / σ^(h)_t`（有效币 < 4 或任一源 `σ ≤ 1e-8` 时该时点跳过），
  `ŷ^mh_{t,j} = σ^(24)_t · Σ_h w_h z^(h)_{t,j}`（精确 24H 量纲，门槛沿用 `entry = 0.0020 / exit = 0.0004`）。
- **`mode: macro_gate`**：保留 `p24` 原值用于全部持仓维持与平仓；`sign(s^(24)_{t,j}) · z^slow_{t,j} < −0.25` 时把发往新开仓 / 反手判断的入场分数
  强制置零（只拦逆大周期的新开与反手新腿，不阻碍已有持仓按 24H 平仓止损）。
- 六个登记方案（全部套 `db03` + P0 执行基线 + D 路径 `0.5×` + `R0_DEF`（`defillama_lag = 1`），5 档成本 × 6 相位）：

| 候选 ID | 模式与权重 / 门控规则 | 信号与门槛 |
| :--- | :--- | :--- |
| `p28_mh_24_168_eq` | `weighted`：`0.50 × 24H + 0.50 × 168H` | `cs_demean 0.0020 / 0.0004` |
| `p28_mh_24_168_7030` | `weighted`：`0.70 × 24H + 0.30 × 168H` | `cs_demean 0.0020 / 0.0004` |
| `p28_mh_24_168_336` | `weighted`：`0.50 × 24H + 0.30 × 168H + 0.20 × 336H` | `cs_demean 0.0020 / 0.0004` |
| `p28_mh_24_gate168` | `macro_gate`：主 `24H`、门控源 `168H`、`gate_min_z = −0.25` | `cs_demean 0.0020 / 0.0004` |
| `p28_mh_24_gate336` | `macro_gate`：主 `24H`、门控源 `336H`、`gate_min_z = −0.25` | `cs_demean 0.0020 / 0.0004` |
| `p28_mh_24_168_z100` | `weighted`：`0.50 × 24H + 0.50 × 168H` | `cs_zscore 1.00 / 0.25` |

### 3.3 Track 2 · 14 维跨尺度长周期特征包与同隔离带多尺度 LightGBM（规格书第 2 节）

- 开关 `window.multiscale_features: false`（默认关闭）；只读 `[t − 1440h, t − 1h]`；窗口有效率 `< 70%` 记 NaN；`feature_count = 14`：
  `ms_ret_{14d,30d,60d}`、`ms_cs_rel_{14d,30d,60d}`、`ms_btc_rel_{14d,30d}`、`ms_pos_{30d,60d}`、`ms_vol_ratio_{1d_7d,7d_30d}`、
  `ms_fund_sum_{7d,30d}`（定义见规格书 2.1 第 1 ~ 6 条）。
- 四场纯 CPU LightGBM（21 折 × 9 种子，`purge_hours: 168`）：

| 运行 ID | 标签周期 | 输入维数 | 门槛 | `label_clip` |
| :--- | :--- | :--- | :--- | :--- |
| `p28_base_lgbm_p168` | 24H | `28d`（基线） | `0.0020 / 0.0004` | `0.25` |
| `p28_ms_lgbm_24h` | 24H | `42d`（28 + 14 MS） | `0.0020 / 0.0004` | `0.25` |
| `p28_ms_lgbm_24h_pm` | 24H | `50d`（28 + 14 MS + 8 P/M） | `0.0020 / 0.0004` | `0.25` |
| `p28_ms_lgbm_168h` | 168H | `42d`（28 + 14 MS） | `0.0053 / 0.0011` | `0.50` |

### 3.4 Track 3 · 适度扩容（~55k）原生多尺度多头网络 `mlp_multiscale`（规格书第 3 节）

- 骨架（Pre-LN 瓶颈残差主干）：`Stem = Linear(D_in, 160) → LayerNorm(160) → GELU → Dropout(0.25)`；
  `ResBlock = h + Dropout(Linear(96, 160)(Dropout(GELU(Linear(160, 96)(LN(h))))))`；`Readout = LN(160) → Linear(160, 96) → GELU → Dropout(0.25) → LN(96)`；
  `head_ret = Linear(96, 3)` → `[ret_24h_res, ret_72h_res, ret_168h_res]`；`head_risk = Linear(96, 4)` → `[ret_4h_res, ret_12h_res, vol_24h, mdd_24h]`（权重 `0.25`）。
- 三周期目标：`y^(24h), y^(72h) / √3, y^(168h) / √7`，标签各自按 `[±0.25, ±0.40, ±0.50]` Winsorize 后再除以 `√(H / 24)`。
- `fusion_mode`：`head_24h`（`ŷ_trade = p̂_24`；`L_sup = SmoothL1(p̂_24, ỹ_24) + 0.50 · SmoothL1(p̂_72, ỹ_72) + 0.50 · SmoothL1(p̂_168, ỹ_168) + 0.25 · L_risk`；
  早停看验证段 24H 主头 Huber）；`scale_gate`（`gate = Linear(96, 3)` 零初始化、softmax 凸权重 `[1/3, 1/3, 1/3]`，
  `ŷ_trade = g1 p̂_24 + g2 p̂_72 + g3 p̂_168`；`L_sup` 另加 `0.50 · SmoothL1(ŷ_trade, ỹ_24)`；直接送进 `cost_aware` 可导交易账本
  `λ_fee = 0.30, λ_gross = 0.03, entry = 0.0020, exit = 0.0004, surrogate_tau = 0.0004`；早停看验证段多周期平均 Huber）。
- 闭式参数量强断言：`D_in = 42, head_24h`：**`55,143`**；`D_in = 42, scale_gate`：**`55,434`**；`D_in = 28, scale_gate`：**`53,194`**。
- 隔离：`purge_hours: 168`、`strict_v2`、`label_reach = 168h`；门控诊断：样本外三周期平均门控权重 `[mean_g24, mean_g72, mean_g168]` 及标准差。
- 三场 GPU 训练（单时点 `utc00`、`--workers 3`、`fold_cache: true`）+ 三场跨家族 50 / 50 融合 + 三个 D / `R0_DEF` 格：

| 运行 / 格 ID | 输入维数 | 参数量 | 模式 / 融合来源 | 路径 / Regime |
| :--- | ---: | ---: | :--- | :--- |
| `p28_ms_mlp_24h` | `42d` | `55,143` | `mlp_multiscale`（`head_24h`，`[24, 72, 168]`） | A / off |
| `p28_ms_mlp_gate` | `42d` | `55,434` | `mlp_multiscale`（`scale_gate`，`[24, 72, 168]`） | A / off |
| `p28_ms_mlp_28d_ablation` | `28d` | `53,194` | `mlp_multiscale`（`scale_gate`，`[24, 72, 168]`） | A / off |
| `p28_ms_blend_24h` | `42d` | — | 50 / 50 融合（`p28_ms_lgbm_24h + p28_ms_mlp_24h`） | A / off |
| `p28_ms_blend_gate` | `42d` | — | 50 / 50 融合（`p28_ms_lgbm_24h + p28_ms_mlp_gate`） | A / off |
| `p28_ms_blend_28d_ablation` | `28d` | — | 50 / 50 融合（`p28_base_lgbm_p168 + p28_ms_mlp_28d_ablation`） | A / off |
| `p28_ms_blend_24h_reg_d` | `42d` | — | 格：复用 `p28_ms_blend_24h` | D（`0.5×`）/ `R0_DEF` |
| `p28_ms_blend_gate_reg_d` | `42d` | — | 格：复用 `p28_ms_blend_gate` | D（`0.5×`）/ `R0_DEF` |
| `p28_ms_blend_28d_reg_d` | `28d` | — | 格：复用 `p28_ms_blend_28d_ablation` | D（`0.5×`）/ `R0_DEF` |

### 3.5 Track 4 · 双窗 `Q_v3` 联合大考与容量审计（规格书第 4 节）

- 条件运行（`trigger.json` 机械触发、串行）：`p28_q3_mh_replace`（`MH_best` 存在；近期 913 天，AI 腿 `1.00×`，理想 Maker）、
  `p28_q3_ms_replace`（`MS_best` 存在）、`p28_q3_ms_aux`（`MS_aux` 存在且 `MS_best` 不存在；主 `24H REGIME_D 0.75×` + `extra_ai_legs: [0.50× MS_aux]`，
  `shared_universe: true`）、`p28_q3_best_mk`（任一近期 `Q_v3` 存在；胜出者的 `bar_touch_fallback`）、`p28_q3_best_5y`（胜出者 5 年窗 + 触价 Maker）。
- `Q_v3` 五条晋级门禁（纯开发窗、Classic 口径）：① 近期 `0.08%` 跨组中位净夏普 `> 2.309` 且年化 `≥ 42.68%`；② 近期日线最大回撤浅于 `-11.73%`
  （或卡玛提升 `≥ +0.30` 且回撤 `≤ 12.0%`）；③ 近期 `0.15%` 档 `≥ 2.041` 且触价 Maker `≥ 2.375`；④ 5 年 `0.08%` `≥ 1.996` 且早期段 `≥ 1.528`；
  ⑤ 最低保证金率 `≥ 35%`、近期降杠杆触发 `≤ 6` 次、游离 HEAD Gate 1 v4 干净通过且封存零越界。
- Track 4C 容量审计：对晋级 `Q_v3`（五条全过；否则回落 `p24_q_regd_10_net`）执行 `1k / 10k / 100k / 500k / 1M USDT` 平方根冲击审计
  （`sqrt_impact_coef = 0.50`、`max_acceptable_sharpe_decay = 0.15`）。

## 4. 实验矩阵（`docs/phase28_matrix.yaml` 逐项抄录）与工程口径

### 4.1 矩阵

Track 1 的 `track1_multi_horizon_zero_retrain.mandatory_cells`（6 格）、Track 2 的 `track2_multiscale_features_and_lgbm.mandatory_runs`（4 场）、
Track 3 的 `track3_native_multiscale_mlp.mandatory_gpu_runs`（3 场）/ `mandatory_blends`（3 场）/ `mandatory_cells`（3 格）、Track 4 的
`track4_joint_q_v3.conditional_runs`（5 场）、`track4c_capacity_audit`、`pass_gates_ai28.primary_replace_k_ai28` / `orthogonal_aux_k_ai28_aux` /
`promotion_gates_q_v3_dev_only` 逐项见第 3.2 ~ 3.5 节的表。触发判定的机械结果写 `reports/indep_ai/phase28_multiscale/trigger.json`
（`K_AI28` 主替换出口与 `K_AI28_AUX` 正交并行出口）。

### 4.2 工程口径（工程侧为落地而取，任务包没有写明或写法有出入；请研发团队确认）

- **K28-1 工作副本**：主检出直接工作（第 0.1 节）。
- **K28-2 Track 1 `weighted` 的融合口径**（`src/indep_ai/multi_horizon.py`，纯函数）：三个源的组级预测先在 `(timestamp, symbol, fold)` 主键上
  断言全等（任一不符立即报错，不插补、不丢弃）。每个决策时点 `t`：`z^(h) = (p^(h) − μ^(h)_t) / σ^(h)_t`，`μ` / `σ` 是该时点截面上的样本统计量
  （`σ` 用 `ddof = 1`，与回测器 `cs_zscore` 的 `zscore_scores` 同一口径）；`|V_t| < 4` 或任一源 `σ^(h)_t ≤ 1e-8` 时该时点**跳过**（它的全部行不进
  合成预测：回测器在这些时点看不到预测，持仓顺延——与阶段二十三 `blend.py` 同口径）。`ŷ^mh = σ^(24)_t · Σ_h w_h z^(h)_h`；合成预测的 `y_true` /
  `sigma_day` / `fold` 取 24H 源。合成后的组级预测落盘 `outputs/<格 ID>/predictions_g{1,2,3}.parquet`（列 = `pipeline.PREDICTION_COLUMNS`）与
  `blend_manifest.json`（源运行名、权重、源文件与落盘文件的 SHA-256、逐时点统计：时点数 / 跳过数 / 各源截面标准差均值），格汇总登记两个文件的
  摘要。`p28_mh_24_168_z100` 用同一份合成预测，信号模式改 `cs_zscore`（回测器对合成预测再做一次截面标准化，门槛 `1.00 / 0.25` σ）。
  预测表覆盖 4H 时钟的 6 个相位时点，6 相位重放各相位取自己的截面。
- **K28-3 Track 1 `macro_gate` 的门控口径**（回测器新增默认关闭的 `trading.macro_gate_min_z` 与可选参数 `entry_gate`）：预测 = 24H 源原值
  （`outputs/p23_blend_base_v2_r1`，不落盘新预测），`cs_demean 0.0020 / 0.0004`，持仓维持与平仓全部按 24H。门控分数 `z^slow` = 慢源（`168H` 或
  `336H`）在**同一决策时点**的截面 Z-score（与 K28-2 同一算式）；该时点截面退化（`|V_t| < 4` 或 `σ ≤ 1e-8`）或该合约没有慢源预测时不门控
  （放行）并计数。`s^(24)` = 送入状态机的 24H 截面去均值分数（`_phase10_decision` 里状态机读到的那个分数）。拦截条件
  `sign(s^(24)) · z^slow < macro_gate_min_z`（`s^(24) = 0` 不拦）；**只作用于状态机动作为 `open`（空仓 → 保持空仓 `stay`，未成交的开仓指令随之撤销）
  与 `reverse`（降级为只平旧仓 `exit`）的候选**，`hold` / `resize` / `exit` 不受影响（已有持仓按 24H 敏捷平仓止损）；插入位置与阶段二十弱信号
  滤网相同（资金费过滤与崩盘防线之后、组合约束与订单复核之前）。`run_backtest` / `replay` 的新可选参数
  `entry_gate = {小时下标: {合约下标: z^slow}}`：`macro_gate_min_z` 打开时必给、关闭时不得给（都直接报错——不存在「声明了却不生效」的回放）；
  关闭时账本 / 成交 / 决策追踪 / 汇总逐字节不变。每条被拦截的新腿一行事件（`macro_stay` / `macro_exit`），各档计数进 `levels[档]["macro_gate"]`，
  基准档逐笔事件 `macro_gate_events`。开关只配阶段十映射 + `cs_demean`，不配 B 路径（`phase_budget`）与成本感知交易项（`TradingRules` 校验报错）。
- **K28-4 Track 1 格的配置来源**：规则 = `configs/indep_ai/p23_blend_base_v2_r1.yaml` 的 `trading` 段（含 `db03`：`entry 0.0020 / exit 0.0004 /
  deadband 0.03`、统一 P0 执行基线的三个交易开关 `deadband_post_scale` / `order_risk_review` / `order_review_conservative`、`execution_watch`、
  `funding_filter_24h_cap`、预算键）+ `trading.resize_fraction: 0.5`（路径 D）+ `trading.regime_scale_mode: defensive` + `regime_defillama_lag: 1`
  （`R0_DEF`，乘数序列取阶段二十三同一份 `outputs/p23_dev_batch2_panel/market_1h.parquet`）；`macro_gate` 格另加 `macro_gate_min_z: −0.25`。
  「P0 四开关」的第四个 `model.params.short_slope_fixed` 只作用于成本感知训练，零重训格无可切换之处（三源预测按各自入库时的训练口径复用）。
  5 档成本 × 6 相位全量重放；格汇总与快照入 `reports/indep_ai/phase28_mh/runs/<格>/`，逐单明细留 `outputs/p28_mh_cells/<格>/`。既有格运行器
  没有「多源合成」的格，本轮新增 `Cell28`。
- **K28-5 Track 2 特征的落地细节**（规格书 2.1 没有写明的取法；`src/indep_ai/multiscale_features.py`，只读 `world.dense`）：
  - 1H 对数收益 `r_k = log(close_k / close_{k−1})` 只在相邻两根 K 线都有效、且恰差 1 小时时计算，截断 `±25%`（与 `window.clip_r_1h` 同值）；
    窗口 `[t − W, t − 1h]` 的「有效率」= 窗口内有效 K 线根数 / `W`，低于 `0.70` 记 NaN（全部 14 维同一规则）。
  - `ms_ret_W` = 窗口内有效 1H 截断对数收益之和（`W = 336 / 720 / 1440`）；`ms_cs_rel_W = ms_ret_W − median(ms_ret_W over 当期在池有效币)`，
    「当期在池」= 该样本所在月份的 Top-20 交易池（`world.universe.pools`，月初因果构建），中位数只取非 NaN 成员（没有成员 → NaN）；
    `ms_btc_rel_W = ms_ret_W − btc_ret_W`，BTC 的收益从 BTC 自己的稠密序列算（不论 BTC 当期是否在池；BTC 序列缺失 → NaN）。
  - `ms_pos_W = (close[t−1h] − min_low_W) / (max_high_W − min_low_W + 1e-8)`，`min_low / max_high` 只在窗口内有效 K 线上取（`W = 720 / 1440`）；
    `close[t−1h]` 无效 → NaN。
  - `ms_vol_ratio_1d_7d = log((σ_24h + 1e-8) / (σ_168h + 1e-8))`、`ms_vol_ratio_7d_30d = log((σ_168h + 1e-8) / (σ_720h + 1e-8))`；`σ_W` = 窗口内有效 1H
    截断对数收益的样本标准差（`ddof = 1`）。
  - `ms_fund_sum_W` = 窗口 `[t − W, t − 1h]` 内有限资金费率之和，单期截断 `±0.5%`（`W = 168 / 720`）；有效率 = 有限费率个数 / `(W / 8)`
    （每 8 小时一次结算），低于 `0.70` 记 NaN。
  - 标准化：14 维追加在 `SampleTable.tab` 之后（28 维 + 扩展特征 + Batch 2 之后），与既有表格特征同走 `TableScaler`（折内只用拟合段估计
    填补与标准化、截断 `±5.0`、缺失用拟合段均值填充）——树模型与 MLP 的既有路径原样覆盖，不另写标准化。`lookback_max_hours = 1440` 与
    `min_window_valid_ratio = 0.70` 是模块常数，配置不得改写。开关只配读表格特征的模型（岭 / 树 / MLP / `mlp_multiscale` / `tcn_dual`），
    不配纯序列 TCN。
- **K28-6 Track 2 的配置来源**（只改登记的键，其余逐键继承 `p23_lgbm_base_v2` 的正文）：`p28_base_lgbm_p168` 只改 `run.name`、
  `folds.purge_hours: 168`；`p28_ms_lgbm_24h` 另加 `window.multiscale_features: true`；`p28_ms_lgbm_24h_pm` 另加
  `batch2_feature_groups: [pack_p, pack_m]`（面板目录缺省 `outputs/p23_dev_batch2_panel`）；`p28_ms_lgbm_168h` = `p28_ms_lgbm_24h` 只改
  `window.hold_hours: 168`、`window.label_clip: 0.50`、`trading.entry_thresh: 0.0053`、`trading.exit_thresh: 0.0011`（阶段二十七量纲对齐档）。
- **K28-7 `window.multiscale_features` 的解析与登记**：`load_params` 像 `batch2_feature_groups` 一样单独解析（`WindowParams` / `dataset.py` 零改动），
  挂在 `AiParams.multiscale_features: bool`；`AiParams.n_table_features` / `table_feature_names` 并入 14 维；快照 `resolved.window` 段、折缓存指纹
  （`world_fingerprint` 另计入 `multiscale_features.py` 的源码）、复用签名与融合核对只在打开时多出这个键（关闭时逐位不变）；
  `"multiscale"` 追加进 `BLEND_IGNORED_PREFIXES`。
- **K28-8 `mlp_multiscale` 的输出布局与成本感知训练的接线**（`src/indep_ai/models_multiscale.py`；`models_mlp.py` 零改动）：`forward` 返回
  `[N, 11]`——第 `0` 列是交易预测（`head_24h`：`p̂_24`；`scale_gate`：`Σ_k g_k p̂_k`），第 `1 ~ 4` 列是 4 个风险辅助头（`AUX_NAMES` 顺序），
  第 `5 ~ 7` 列是 `[p̂_24, p̂_72, p̂_168]`（各自的折内标准化尺度），第 `8 ~ 10` 列是门控权重 `[g_24, g_72, g_168]`（`head_24h` 固定
  `[1, 0, 0]`、无参数）。`cost_aware.fit_predict_cost_aware` 的交易项、预测还原（`[:, 0] × std_main + mu_main`）与辅助头读法**原样复用**，
  只替换监督项与早停量（口径 K28-9）。`scale_gate` 的三头先各自按自己的拟合段 `(mu_k, std_k)` 还原到收益单位再加权，再按 24H 头的
  `(mu_24, std_24)` 折回「24H 标准化尺度」放进第 `0` 列（三个 `(mu, std)` 作为不参与训练的缓冲区登记进模型），于是既有管线还原第 `0` 列
  得到的正是收益单位的 `Σ_k g_k (p̂_k std_k + mu_k)`。
- **K28-9 `mlp_multiscale` 的标签 / 损失 / 早停**：`ỹ_H` = H 小时含资金费收益在同一决策时点内去均值（`dataset.residual_labels`，与 `cs_residual`
  同口径）→ 按 `horizon_clips = [0.25, 0.40, 0.50]` 截断 → 除以 `√(H / 24)`；三个头各自在拟合段上标准化（`_scale_target` 同一算式）；
  `hold_hours = 24` 时 24H 头的标签与 `table.y_fit` 同源。`loss_of`：`SmoothL1(p̂_24, ỹ_24) + 0.50 · [SmoothL1(p̂_72, ỹ_72) + SmoothL1(p̂_168, ỹ_168)]
  + 0.25 · L_risk`，`scale_gate` 另加 `0.50 · SmoothL1(ŷ_trade, ỹ_24)`；各头按自己的有效标签掩码独立屏蔽缺失标签（风险辅助头的读法不变）。
  早停：`head_24h` 看验证段 24H 主头 Huber（与 M0 同）；`scale_gate` 看验证段三周期头 Huber 的算术平均（各头只看标签有效的行；验证行已经
  `strict_v2` 清洗）。交易项（`chunk_cost`）、梯度裁剪、`short_slope_fixed` 与阶段二十七的 MLP 场相同。
- **K28-10 `mlp_multiscale` 的隔离与配置约束**：`label_reach` 对 `mlp_multiscale` 取 `max(168, hold_hours, 24, 辅助头跨度) = 168`
  （`split_rows` 新增可选的跨度覆盖，只在 `strict_v2` 下生效；`legacy` 边界下声明该模型即报错）；配置装载时要求 `folds.purge_hours ≥ 168`、
  `boundary_version: strict_v2`、`window.hold_hours = 24`、交易项打开（`λ_f / λ_g > 0`）、单时点 `utc00`；不配多时点 / 并行选轮 / `cs_loss` /
  训练安排三开关 / 弱信号滤网 / 主动调仓日历（声明即报错，与 `mlp_cs_attn` 同；`diagnostics.training_curves` 照常登记）；参数量
  `param_count(D_in, spec)` 与 `trainable_params(model)` 构网后强断言相等。门控诊断：每折测试段的 `[g_24, g_72, g_168]` 均值与标准差进逐折登记
  `info["multiscale"]`，汇总 `summary["multiscale"]["gate_weights"]` 报跨种子 × 折的中位数与 `[min, max]`。
- **K28-11 Track 3 的配置来源**：三场都 = `configs/indep_ai/p27_h168_mlp_scaled.yaml` 只改 `run.name`、`window.hold_hours: 24`、
  `window.label_clip: 0.25`、`model.kind: mlp_multiscale` 与其 `params`（`K28-8 / 9` 的锁定常数；`lr / weight_decay / max_epochs / patience /
  grad_clip / smooth_l1_beta / device` 沿用 M0）、`trading.entry_thresh: 0.0020 / exit_thresh: 0.0004`、`cost_aware.surrogate_tau: 0.0004`，
  `window.multiscale_features: true`（`p28_ms_mlp_28d_ablation` 不写 = 关闭）；`folds.purge_hours: 168`、`short_slope_fixed: true`、
  `diagnostics.training_curves: true`、`run.fold_cache: true` 照旧。三场融合配置的正文是 `p28_ms_lgbm_24h`（`p28_ms_blend_28d_ablation` 是
  `p28_base_lgbm_p168`），只改运行名，`--blend-preds` 按矩阵。三个格沿用阶段二十七 `Cell27` 的 D + `R0_DEF` 覆写口径（K27-3），落
  `reports/indep_ai/phase28_multiscale/runs/<格>/`。
- **K28-12 GPU 止损口径**：`--workers 3`，本次启动新完成的按折标记 ≥ `18` 个时，按 `墙钟 × (189 − 启动前已缓存) / 新完成` 外推，> `3.0` 小时 →
  停机并保留折缓存；该场不融合、不进格、不进 `K_AI28` 候选，以它为来源的融合与格随之不跑，不阻塞其余轨道。
- **K28-13 `K_AI28` / `K_AI28_AUX` 的取数**：候选池 = Track 1 的 6 格 + Track 2 的 4 场 + Track 3 的 3 场 MLP + 3 场融合 + 3 格（19 个）。
  ① 跨集成组中位 `0.08%` 净夏普 `≥ 1.65`（或 `≥ 1.58` 且跨组中位日线最大回撤 `> −12.0%`）；② `0.15%` 档中位 `≥ 1.45`；③ 近 10 折
  （`2023-12-01 ~ 2026-05-31` 的日收益净夏普，跨组中位）`≥ 1.95`；④ 年化单边换手（按初始权益归一化、跨组中位）`≤ 65.0×`；⑤ 与
  `p23_ref_t3_dev` 的 `|ρ| ≤ 0.15`（与阶段二十三第五项同一函数：按集成组代号配对、21 折全窗日收益的 Pearson 相关，三个配对取中位数；T3 缺证
  时 ⑤ 不可判定、不算通过）且种子组极差（三组 `0.08%` 档 `max − min`）`≤ 0.25`。`MH_best` = Track 1 过线者里 `0.08%` 中位最高者、
  `MS_best` = Track 2 / 3 过线者里最高者（同分取登记顺序靠前）。`K_AI28_AUX`：未走主替换的 Track 2 / 3 候选中，与 `REGIME_D` 的
  `|ρ| ≤ 0.65`（与 K27-4 同一函数）、`0.08% ≥ 1.30`、`0.15% ≥ 1.10`、近 10 折 `≥ 1.20`、换手 `≤ 55×`、极差 `≤ 0.25` 同时满足者里 `0.08%`
  最高者为 `MS_aux`。
- **K28-14 Track 4 的联合层衔接**：`MH_best` 为 `weighted` 格时 `ai.group_preds_mode: true` 读 `outputs/<格 ID>/predictions_g*.parquet`、`trading` 段 =
  来源规则 + 格的覆写键（D `0.5×` / `R0_DEF`）；为 `macro_gate` 格时 `AiLeg` 透传 `entry_gate`（联合层新增默认关闭的接线，与独立 AI 线同一函数、
  单测逐位对账后才跑）。`MS_best` 为训练 / 融合运行时直接读其 `outputs/<运行名>/predictions_g*.parquet`，为格时读其预测来源 + 格的覆写键。
  `p28_q3_ms_aux` = `p24_q_regd_10_net` 只改主腿五个预算键为 `0.75×`（`0.1125 / 0.1125 / 0.15 / 0.075 / 0.1125`）并挂
  `extra_ai_legs: [{name: ms_aux, source: <MS_aux>, budget: 0.50×, shared_universe: true}]`。`best_p28_q3_recent` = 全部已跑的近期窗 `Q_v3` 场
  （不含 `_mk` / `_5y` 衍生场）里 `0.08%` 档跨组中位净夏普最高的一场。全部 Classic `spot_collateral_ratio: 0.0`、`internal_netting: true`、
  `all_perp_deleverage`。
- **K28-15 晋级门禁与容量审计的取数**：与阶段二十七 K27-12 / K27-13 逐项相同（中位集成组账块的降杠杆触发与最低保证金率；卡玛 = 年化 ÷ |日线最大回撤|；
  ④ 只对跑过 5 年窗的候选判定；容量审计取 `0.08%` 档净夏普居中的集成组、四条腿成交全部计入、平方根冲击 `0.50 × σ_1h × sqrt(p)`）。
- **K28-16 `stage` 标签与路径**：运行名以 `p28_` 开头的汇总一律标阶段二十八；Phase 28 新产出的汇总 / 判定 JSON 里的仓内路径写成相对仓根的 POSIX 路径。
  `dsr.PHASES` 追加 `("p28_", "阶段二十八")`；`dsr.scan_dev_runs` 的扫描口径不变（只扫 `reports/indep_ai/` 一级目录：Track 1 的 6 格与
  Track 3 的 3 格在 `phase28_*/runs/` 子目录、不进试验池，横向对比报告如实注明——研发团队裁决 4 认可的既有口径）。
- **K28-17 横向对比模块**：`src/joint/compare_p28.py` + `scripts/compare_phase28.py`（任务书指定联合层，与阶段二十六 / 二十七同层）；`JOINT_MODULES`
  / `P28_JOINT_CONFIGS` 同步。

## 5. 触发规则、预登记晋级门禁与停止条件

- 条件触发只看 `reports/indep_ai/phase28_multiscale/trigger.json` 的机械判定：`MH_best` 存在 → `p28_q3_mh_replace`；`MS_best` 存在 →
  `p28_q3_ms_replace`；`MS_aux` 存在且 `MS_best` 不存在 → `p28_q3_ms_aux`；存在任一近期窗 `Q_v3` → `p28_q3_best_mk` 与 `p28_q3_best_5y`。
  未触发的不补跑，触发了的必须跑齐。
- 停止条件：单场 MLP 的新完成折标记 ≥ 18 个后外推墙钟 > 3.0 小时（K28-12）；联合运行全程串行。
- 晋级判定只按第 3.5 节的五条门禁在横向对比报告里给出，单场汇总只描述；不触发盲测解封。

## 6. 交付清单与报告位置

| 产物 | 位置 |
| :--- | :--- |
| Track 1 零重训多周期结合格 | `reports/indep_ai/phase28_mh/runs/<格>/`（6 格）+ `outputs/<格 ID>/predictions_g*.parquet`（`weighted` 四格，不入库） |
| Track 2 训练汇总 | `reports/indep_ai/p28_{base_lgbm_p168,ms_lgbm_24h,ms_lgbm_24h_pm,ms_lgbm_168h}/` |
| Track 3 训练 / 融合汇总、格与触发判定 | `reports/indep_ai/p28_ms_{mlp_24h,mlp_gate,mlp_28d_ablation,blend_24h,blend_gate,blend_28d_ablation}/`、`reports/indep_ai/phase28_multiscale/{runs/<格>/,trigger.json}` |
| Track 4 条件运行（只含触发的场） | `reports/joint/p28_q3_{mh_replace,ms_replace,ms_aux,best_mk,best_5y}/` |
| Track 4C | `reports/joint/phase28_multiscale_native/capacity_audit.{md,json}` |
| 横向对比 | `reports/joint/phase28_multiscale_native/comparison.{md,json}`（`scripts/compare_phase28.py`） |
| DSR 历史体检 | `reports/indep_ai/dsr_audit/summary.{md,json}`（重生成，纳入本轮新训练 / 融合运行） |
| Gate 1 记录 | `outputs/_gate1/p28.json`（格式 v4，游离 HEAD 干净检出，0 fail / 0 error / 0 skip） |

## 7. 测试与 Gate 1

- 新增用例：`tests/test_phase28_mh.py`（主键严格对齐、`weighted` 的量纲守恒与零未来泄漏 `0.0`、`macro_gate` 只拦新开 / 反手不拦平仓、全关零回归、
  `Cell28` 的覆写键）、`tests/test_phase28_multiscale.py`（14 维特征的零泄漏 `0.0` 与全关逐字节零回归、`mlp_multiscale` 参数量闭式
  `55,143 / 55,434 / 53,194`、零未来泄漏 `0.0`、`scale_gate` 的凸性与梯度流通、门控诊断、全关零回归）、`tests/test_phase28_compare.py`
  （横向对比：伪造入库树上的每条判定分支 + 入库复现用例，直接写 `@pytest.mark.historical` 并申请 `production_rule_sources` 夹具）。
- 同步的登记册：`dsr.PHASES` 追加 `("p28_", "阶段二十八")`（及其尾部断言）、`JOINT_MODULES` / `P28_JOINT_CONFIGS`、`COST_AWARE_PREFIXES` 与
  `p28_` 的显式清单、`INDEP_MODULES`（新增三个模块）、配置索引 `configs/*/README.md`。
- 收口顺序：先提交全部 `src/`、`tests/`、`configs/`（含配置索引）→ 游离 HEAD 干净检出上一次性跑 Gate 1 v4（`outputs/_gate1/p28.json`）→
  用该记录生成正式横向对比 → 入库复现用例 → 全量档 → 补记本登记、`AGENTS.md`、`PROGRESS.md` 并推送。

## 追加记录

### 追加 1（2026-12-27 22:00 ~ 2026-12-28 00:20；Step 0 与 Track 1 的落盘事实、Track 2 的一处特征口径澄清；写于 Track 2 任何一场训练启动之前）

**Step 0**：`feat/p27-slow-scale-and-horizon`（`f647218`）以 `--no-ff` 合入 `main`（合并提交 `c09cd39`，已推送）；本分支的事前登记提交 `0c65f1e`（三份任务原件随登记入库，
`dsr.PHASES` / `COST_AWARE_PREFIXES` 同步 `p28_`）。

**Track 1 的工程与落盘事实**（代码提交 `ae9159e`，与 Track 2 的特征接线同一提交）
- 落盘口径的两处实现澄清（K28-2 / K28-3）：(1) 非主源与主源按 `(timestamp, symbol, fold)` 主键对齐后**不核对 `y_true`**——各源的真实标签是各自跨度的含资金费收益
  （24H / 168H / 336H），本来就不逐位相同；融合预测的 `y_true` 一律取主源世界的 24H `table.y`。(2) `weighted` 格的 `reused_predictions_from` 是它自己落盘的
  `outputs/<格 ID>`（仓内相对 POSIX 路径），`macro_gate` 格不落盘预测、登记主源 `outputs/p23_blend_base_v2_r1`。
- 干跑：`p28_mh_24_168_eq`（weighted）与 `p28_mh_24_gate168`（macro_gate）两格先在临时根 `E:/E_workspace/_scratch/p28/dry_t1` 上落盘核对
  （`reuse_gate` 通过、门控计数在位、`summary.md` 可由渲染函数逐字节重生成），再正式跑。真实数据上的只读核对：11,508 个决策时点全部有合成信号
  （成员不足 / 截面退化跳过 0），每组至少 19 个成员，截面标准差下限实测 1.86e-4（远高于 1e-8）。
- 正式运行：`scripts/run_phase28_mh_blend.py --verbose` 于 2026-12-27 23:48:48 ~ 2026-12-28 00:08:19 在提交 `ae9159e` 的工作树上按矩阵顺序跑完 6 格（用时 1171 秒）；
  6 个 `_complete.json` 登记的三件产物 SHA-256 逐一核对通过；4 个 `weighted` 格的 `blend_manifest.json` `reuse_gate = passed（check_reuse_config +
  load_reused_groups，回读预测与进程内合成逐位相同）`，各 229,724 行 / 组（`outputs/<格 ID>/`，不入库）；账务恒等式最大误差 ≤ 2.5e-14。
- 结果（只描述；`0.08%` 档，g1 / g2 / g3）：

| 格 | 模式 | 净夏普 | 日线最大回撤 | 年化单边换手 | 门控拦新开 / 拦反手（g1） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `p28_mh_24_168_eq` | weighted 0.5 / 0.5 | 1.5840 / 1.6488 / 1.5260 | -10.66% / -14.19% / -13.92% | 48.3× / 50.9× / 47.1× | — |
| `p28_mh_24_168_7030` | weighted 0.7 / 0.3 | 1.6806 / 1.7081 / 1.7594 | -12.52% / -13.80% / -13.63% | 50.0× / 52.0× / 53.3× | — |
| `p28_mh_24_168_336` | weighted 0.5 / 0.3 / 0.2 | 1.8030 / 1.6706 / 1.6030 | -11.99% / -14.45% / -13.91% | 48.8× / 47.9× / 45.1× | — |
| `p28_mh_24_gate168` | macro_gate（h168） | 1.5651 / 1.6542 / 1.6983 | -12.19% / -12.60% / -13.65% | 49.7× / 54.8× / 59.3× | 71 / 14 |
| `p28_mh_24_gate336` | macro_gate（h336） | 1.4443 / 1.6421 / 1.6708 | -12.19% / -12.60% / -14.13% | 46.5× / 53.1× / 58.6× | 96 / 21 |
| `p28_mh_24_168_z100` | weighted 0.5 / 0.5（cs_zscore 1 / 0.25） | 1.4103 / 1.1948 / 1.6648 | -12.78% / -16.83% / -14.00% | 65.5× / 63.6× / 74.3× | — |

  `K_AI28` 的机械判定（候选池 19 个齐全后）与配对 Bootstrap 见 `trigger.json` 与横向对比报告，这里不判。

**Track 2 的一处口径澄清（K28-5 `ms_fund_sum_W` 的有效率；写于 Track 2 任何一场训练启动之前）**
- 稠密面板的 `funding_rate` 在有效 K 线上恒有限（非结算小时记 0、无效槽位 NaN；`src/indep_ai/universe.py` 的建板口径），「有限费率个数 / (W / 8)」按字面数出来恒约为 8，
  规则形同虚设。按登记的意图（每 8 小时一次结算）落地为：**结算网格（UTC 00 / 08 / 16 时所在的小时）上的有效 K 线数 / (W / 8)**，阈值 0.70 不变；窗口和仍是窗口内
  全部有限资金费率之和（4 小时结算的币种照常全部计入）。`tests/test_phase28_multiscale.py` 的纯 Python 手算参考含这一条与单期 ±0.5% 截断。这与阶段十五-A 基差因子
  「有效小时 < 48」的裁定同类，留研发团队确认。
- 其余 13 维的有效率 = 窗口内有效 K 线根数 / W（窗口左端越过面板起点时按实际长度数、分母仍是 W；`ms_cs_rel_W` 随自己的 `ms_ret_W` 记 NaN，中位数只取非 NaN 成员）。

**登记册同步**：`tests/test_phase23_orthogonal_alpha.py` 的 `BLEND_IGNORED_PREFIXES` 断言随 K28-7 追加 `"multiscale"`（阶段二十三的入库结果不变）；
`INDEP_MODULES`（两份）与 `src/indep_ai/__init__.py` 的 `__all__` 新增 `multi_horizon.py` / `multiscale_features.py` / `models_multiscale.py`。

**测试**：日常档（`-m "not slow"`，串行）2020 passed, 20 skipped，246.71 秒（提交 `ae9159e` 的工作树；skipped 都是按封存红线不读取的入库产物复现用例）；
`tests/test_phase28_mh.py` 9 条、`tests/test_phase28_multiscale.py` Track 2 部分 9 条（含冒烟端到端）全部通过。

### 追加 2（2026-12-28 00:20 ~ 01:55；Track 3 的格与触发判定代码、Track 2 四场 LightGBM 的落盘事实、Track 3 GPU 链的启动事实、Track 4 开工前识别的一处登记冲突；写于 `trigger.json` 落盘之前）

**Track 3 的三个零重训格与 `K_AI28` / `K_AI28_AUX` 的触发判定（代码，提交 `91b49aa`）**
- `src/indep_ai/cells.py` 新增段落：`p28_ms_cells`（矩阵登记的 3 格：来源 = 融合运行的组级预测、规则 = 融合配置的 24H 执行档 + D 路径 `resize_fraction 0.5` +
  `R0_DEF`，门槛取来源配置）、落盘沿用阶段二十七的 `p27_run_cell` / `p27_write_cell`（新增 `stage` / `track` / 目录 / Markdown 关键字参数，缺省与阶段二十七
  逐字节相同）、`p28_candidate_order`（19 个候选的登记顺序）、`p28_abs_corr_vs_t3`（口径 K28-13 ⑤：与 `p23_ref_t3_dev` 按共同日期对齐、三个配对取中位；
  参照缺证 / 共同日期不足 3 天 / 一侧方差为 0 时不可判定）、`p28_ai28_trigger`（阈值逐项取自矩阵 `pass_gates_ai28`；训练场 / 融合场的门槛从其配置解析；
  `MH_best` / `MS_best` / `MS_aux`）、`p28_ms_write_trigger`（只写一次）；格与触发判定的入口 `scripts/run_phase28_ms_cells.py`
  （`--list` / `--cells` / `--trigger` / `--no-trigger`；已落盘的格拒绝覆写）。
- 真实数据干跑（临时根 `E:/E_workspace/_scratch/p28/dry_ms_cells`、以已入库的 `p27_h168_blend_scaled` 顶替预测来源）：Markdown 可由渲染函数逐字节复现、
  完成标记的三件产物 SHA-256 全部核对通过、`stage = 阶段二十八` / `track = t3` / `regime = R0_DEF`。
- `tests/test_phase28_multiscale.py` 第七节 11 条：三个格的登记核对、19 候选顺序、伪造汇总上的触发判定（全部过线 / ⑤ 不过者被排除 / 只过辅助门槛者回落
  `MS_aux` / T3 缺证不算通过 / ① 的替代路线 / 只写一次）、相关按共同日期对齐、伪造预测走完整条落盘链路（slow）。日常档 2040 passed, 20 skipped（132.94 秒，
  3 个 worker，同时有 4 个 LightGBM 进程在跑）。

**Track 2 · 四场 LightGBM 的落盘事实**
- 四场于 2026-12-28 00:38 在提交 `c8c76f7` 的工作树上并发启动（4 个进程、各单进程 21 折 × 9 种子），约 01:00 全部落盘（每场 `elapsed` 21.4 ~ 22.1 分钟），
  入库提交 `9da1a43`。配置快照与配置逐键相同；`n_features` 28 / 42 / 50 / 42；账务恒等式最大误差 1.6e-14。
- 结果（只描述；`0.08%` 档）：`p28_base_lgbm_p168` 净夏普 1.1271 / 1.5776 / 1.4965（中位 1.4965）、`p28_ms_lgbm_24h` 0.9054 / 1.1278 / 1.3000（1.1278）、
  `p28_ms_lgbm_24h_pm` 0.8382 / 1.0302 / 0.9848（0.9848）、`p28_ms_lgbm_168h` 1.3539 / 1.4299 / 1.4293（1.4293）；种子组极差 0.451 / 0.395 / 0.192 / 0.076；
  `0.15%` 档中位 1.2102 / 0.9272 / 0.7685 / 1.1904；近 10 折 1.9423 / 1.2555 / 1.3226 / 2.0483；年化单边换手 73.0× / 58.1× / 51.1× / 77.5×；日线最大回撤中位
  -13.92% / -16.89% / -19.22% / -13.89%；与 `p23_ref_t3_dev` 的 |ρ| 0.176 / 0.026 / 0.043 / 0.068；与 `REGIME_D` 的 |ρ| 0.705 / 0.547 / 0.558 / 0.477。
  14 维跨尺度长周期特征包在 LightGBM 上没有带来 0.08% 档的提升（24H：1.1278 对同隔离带 28 维基线 1.4965）；四场的中位都低于 K_AI28 ① 的两条线。
  `K_AI28` / `K_AI28_AUX` 的机械判定以 `trigger.json` 为准，这里不判。
- 早停分布（189 次拟合）：最佳提升轮的最小值 1、10% 分位 8 / 4 / 4 / 16、中位 127 / 118 / 123 / 91、最大 949 / 860 / 676 / 877；≤ 10 轮的拟合 22 / 26 / 24 / 18 次
  （与阶段十三-A 记录的「全体种子早停在 1 ~ 22 轮」同一现象，本轮不改、留研发团队裁定）。
- 报告抬头的一处排版：通用渲染把阶段标签与「样本外报告」直接拼接（`…mlp_multiscale样本外报告（B2 LightGBM）`）。只影响抬头文字，不改任何数字；阶段标签已随
  Track 1 的 6 格入库，为保持同一阶段全部汇总的 `stage` 一致，本轮不改。

**Track 3 · GPU 链的启动事实**
- `E:/E_workspace/_scratch/p28/chain_gpu.py` 经一次性计划任务（触发时间 +10 年、启动后立即注销）于 2026-12-28 01:03:14 在提交 `91b49aa` 的工作树上启动：
  `p28_ms_mlp_24h` → `p28_ms_blend_24h` → `p28_ms_blend_24h_reg_d` → `p28_ms_mlp_gate` → `p28_ms_blend_gate` → `p28_ms_blend_gate_reg_d` → `p28_ms_mlp_28d_ablation` →
  `p28_ms_blend_28d_ablation` → `p28_ms_blend_28d_reg_d` → `--trigger` → `scripts/audit_dsr_history.py`；三场训练严格串行、`--workers 3`、`run.fold_cache: true`。
- K28-12 的止损：本次启动新完成 18 个按折标记时（01:08:54，5.7 分钟）按墙钟线性外推全场 0.99 小时（上限 3.0 小时），放行。另有一道**工程保险**（不是登记常数）：
  单场墙钟超过 4.0 小时即终止并保留折缓存——只用于兜住滑过线性外推的情况，本轮没有触发。
- `cost_aware.py` 计入折缓存指纹（阶段二十四 Track 0 的既有口径、研发团队已预批）：`fit_predict_multiscale` 落在该文件里，阶段十六 ~ 二十三成本感知运行的
  按折标记下次启动时按设计退役；本阶段三场 MLP 是新运行，没有旧标记。
- `_sigmoid` 的溢出保护（`|z| > 709` 时取渐近值；范围内逐位不变）：`scale_gate` 的交易项代理在极端分数下导数下溢到 `math.exp(-783)` 抛 `OverflowError`，
  冒烟里查出后加的保护；有单测锁死范围内逐位不变。
- 登记常数与状态：全部新开关默认关闭；`trading.execution_watch` 在 Track 1 / Track 3 的格汇总里照常登记（只观测）。

**Track 4 开工前的事实与一处登记冲突（写于 `trigger.json` 落盘之前，避免结果驱动）**
- 联合层 `QuadParams.stage` 新增 `p28_` 前缀分支（K28-16；`p25_` / `p26_` / `p27_` 与开关标签的既有行为不变）。`src/joint/compare_p28.py` 先落 Track 4 的机械判定
  与条件场配置生成（`q3_plan28` / `best_classic_q3_28` / `plan_state28` / `candidate28` / `ai_section28` / `make_config28`），入口 `scripts/run_phase28_track4.py`
  （`--plan` / `--make-configs` / `--only`）；横向对比的读入与核对在 Step 5 补齐。`JOINT_MODULES` 登记 `compare_p28.py`，`P28_JOINT_CONFIGS` 生成前为空。
- 已落盘的 Track 1 六格在 K_AI28 六项上的只读取数（`p23_ref_t3_dev` 经登记册核验，912 个共同日期）：`p28_mh_24_168_7030`（1.7081 / 0.15% 1.5317 / 近 10 折 1.9977 /
  换手 51.99× / |ρ| 0.066 / 极差 0.079）、`p28_mh_24_168_336`（1.6706 / 1.5159 / 2.1354 / 47.92× / 0.066 / 0.200）、`p28_mh_24_gate168`（1.6542 / 1.4554 / 2.0267 / 54.79× /
  0.061 / 0.133）六项全部满足；其余三格不满足（`eq` 的 0.08% 1.5840 但回撤 -13.92% 且 0.15% 1.4306 / 近 10 折 1.9279 不过；`gate336` 的 0.15% 1.4444 不过；
  `z100` 不过）。`MH_best` 只由 Track 1 决定，因此 `MH_best = p28_mh_24_168_7030`（`weighted` 格）已经确定——K28-14 的 `macro_gate` 联合层接线不需要、本轮不实现。
- `p28_q3_mh_replace` 的真实数据干跑（内存里按 K28-14 拼配置，不落文件）：`load_quad_params` 通过（阶段二十八、Classic 0.0、内部轧差、理想 Maker、10 折）；
  `tail_subwindow` 折号偏移 11（源 21 折）；`group_predictions` 在源世界上过精确核对后取尾部折，每组 109,239 行、SHA-256 钉住、预测全部有限。
- **登记与引擎校验的冲突**：矩阵与登记 3.5 / K28-14 把 `p28_q3_ms_aux` 的扩展腿写成 `shared_universe: true`；而阶段二十六 K26-13 的这条腿键要求扩展腿的
  `window.hold_hours` **不同于主腿**（异周期共用 Top-20 币池），主腿 `24H REGIME_D` 是 24H，Track 2 / 3 的候选里只有 `p28_ms_lgbm_168h` 是 168H——但作为训练场
  它的换手 77.5× 已高于辅助门槛的 55×、不可能是 `MS_aux`。也就是说：只要 `MS_aux` 存在而 `MS_best` 不存在，这一场在配置解析处就会被联合层拒绝
  （`_load_xai_entry`：`shared_universe: true 要求该腿的 window.hold_hours 不同于主 AI 腿`），不写任何运行文件。本轮不改 K26-13 的锁定校验、不另立新开关：
  触发了就按登记生成配置、让引擎自己的校验说话，把拒绝如实记入追加记录与横向对比报告，留研发团队裁定。`tests/test_phase28_compare.py` 把这一拒绝
  （24H）与唯一可行的形状（168H）都锁成用例。

### 追加 3（收口；2026-12-28 09:25；Track 3 三场 GPU 训练、触发判定、Track 4 与 Gate 1 记录 / 正式横向对比 / 全量档的收口事实）

**Track 3 的落盘事实**
- GPU 链在提交 `91b49aa` 上于 01:03:14 经自注销的一次性计划任务启动，07:30:24 结束（387 分钟；规划「GPU ~5.7 小时」）：`p28_ms_mlp_24h`（122.4 分钟）→ 融合 `p28_ms_blend_24h`（6.0 分钟）→ 格 `p28_ms_blend_24h_reg_d`（5.0 分钟）→ `p28_ms_mlp_gate`（122.1 分钟）→ 融合（5.0）→ 格（5.0）→ `p28_ms_mlp_28d_ablation`（111.4 分钟）→ 融合（5.0）→ 格（4.7）→ `--trigger` → `scripts/audit_dsr_history.py`。K28-12 守卫在每场启动新完成 18 ~ 20 个按折标记时的线性外推分别是 0.99 / 0.84 / 0.76 小时（上限 3.0 小时；三场都远低于），守卫没有触发；三场的 189 个按折标记都是本次启动新写的（启动前 0 个缓存），`cost_aware.py` 的指纹口径没有在本轮改动。每场训练落盘后立即提交并推送（`ba4f3c1` / `d68dbb5` / `011f665`）。
- 训练诊断：三场的 189 次拟合最佳轮（min / p10 / 中位 / ≤ 10 轮的个数）`p28_ms_mlp_24h` 1 / 2 / 6 / 142、`p28_ms_mlp_gate` 1 / 2 / 7 / 127、`p28_ms_mlp_28d_ablation` 1 / 2 / 6 / 139；验证段 24H 头 Huber 的中位 0.297 / 0.294 / 0.295；样本外门控权重见上文。
- **`head_24h` 的门控权重是常数 [1, 0, 0]**（交易预测 = 24H 头，72 / 168H 头只作辅助监督）——`p28_ms_mlp_24h` 与 `p28_ms_mlp_gate` 的差别因此是「有没有把三个周期头的读数按截面动态加权」，不是门控网络本身的有无。

**触发判定**（`reports/indep_ai/phase28_multiscale/trigger.json`，只写一次；落盘判定与横向对比里的重算逐项一致）：`K_AI28` 过线（3 / 19）——过线的三格全是 Track 1：`mh_24_168_7030` 1.7081、`mh_24_168_336` 1.6706、`mh_24_gate168` 1.6542，MH_best = `p28_mh_24_168_7030`；其余三格 `mh_24_168_eq` 1.584（未过 ①②③）、`mh_24_gate336` 1.642（未过 ①②）、`mh_24_168_z100` 1.410（未过 ①②③④⑥）；Track 2 / 3 的 13 个候选没有一个过 ①（0.08% 档 ≥ 1.65；最高的 `ms_blend_28d_reg_d` 1.561，未过 ①②③⑥），MS_best 与 MS_aux 都是空（`K_AI28_AUX` 0 / 13；辅助六项只差一项的 1 个：`ms_lgbm_168h`（未过 换手）；只差两项的 `ms_lgbm_24h_pm`（未过 0.08% 档、0.15% 档））。`p28_q3_ms_replace` / `p28_q3_ms_aux` 因此不触发——追加 2 预判的 K26-13 冲突（24H 的 MS_aux 被 `shared_universe: true` 拒绝）没有发生的条件，`ms_aux_refusal.json` 不存在。

**Track 4 的落盘事实**：联合链在提交 `011f665` 上于 07:32:55 启动、07:55:31 结束（23 分钟；三个联合进程严格串行）：`p28_q3_mh_replace`（5.6 分钟）→ `--make-configs` 派生 → `p28_q3_best_mk`（5.2 分钟）→ `p28_q3_best_5y`（11.4 分钟）。三场的登记核对（窗口 / AI 源与规则 / 预算 / Classic / 轧差与 Maker 模型 / 配置快照逐键 / 逐组逐档重算 / 四支柱与轧差恒等式）全部通过；四支柱恒等式最大误差 9.33e-14、轧差恒等式最大误差 8.12e-14（逐档上限的最大值 4.22e-13）。

**判定（只描述，不触发盲测解封）**：`K_AI28` 过线 3 / 19、`K_AI28_AUX` 0 / 13（见上）；`Q_v3` 条件运行只触发 MH_best 主替换 `p28_q3_mh_replace`（AI 腿换成 `p28_mh_24_168_7030` 的组级预测，1.00× 预算，D 路径 0.5× 与 `R0_DEF` 两个 Regime 键照搬）：近期窗 0.08% 档跨组中位净夏普 2.3377 / 年化 44.72% / 累计 +152.07% / 回撤 -12.04%（基线 `p24_q_regd_10_net` 2.3087 / 42.68% / +143.29% / -11.73%；0.15% 档 2.0318 对 2.0407；理想 Maker 2.4330 对 2.4596），对基线 +0.029 [-0.298, +0.292]；触价回退 Maker `p28_q3_best_mk` 2.3927（对基线触价场 +0.018 [-0.307, +0.294]；Taker 四档与 `p28_q3_mh_replace` 逐位相同）；5 年窗 `p28_q3_best_5y` 1.9427 / +394.36% / -13.58%（早期段 / 近期段 1.5755 / 2.3392；`p26_q_v2_5y` 1.9959 / +415.33% / -12.64%，1.5783 / 2.4139；全期 -0.053 [-0.246, +0.200]、早期段 -0.003 [-0.381, +0.304]、近期段 -0.075 [-0.344, +0.259]）；`p28_q3_ms_replace` / `p28_q3_ms_aux` 未触发、不补跑。五条晋级门禁全过的：没有（`p28_q3_mh_replace` 过 2 / 5（通过 ①、⑤；未过 ②、③、④））——不提名；容量审计对象 `p24_q_regd_10_net`（没有五条门禁全过的 `Q_v3`，按登记回落）各档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.127 / 1M 0.180，容量上限 673,551 U。不提名。

- **Gate 1 记录**：`outputs/_gate1/p28.json`（格式 v4）在游离 HEAD 的干净检出 `7791b68` 上实际跑出——2787 passed、0 failed、0 error、0 skipped，pytest 28 分 53 秒（pytest 自报 1733.4 秒；记录器墙钟 1771.0 秒，含可信收集与 Ruff；计划任务 BelowNormal 优先级；应收 / 实跑测试 ID 逐条对账；Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`））。
- **正式横向对比**：`scripts/compare_phase28.py --gate-1 passed --test-record outputs/_gate1/p28.json --capacity-audit` 在同一检出上生成 `reports/joint/phase28_multiscale_native/comparison.{md,json}` 与 `capacity_audit.{md,json}`（与 Gate 1 记录同一提交；生成时刻 2026-12-28T00:48:14 UTC）。
- **全量档**：`48870f1` 的游离检出上 2,800 passed, 107 skipped，30 分 3 秒（计划任务 BelowNormal 优先级；skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）。
- **红线核对**：基线 `c09cd39` 到 `48870f1`，锁定区（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）`git diff --stat` 为空（收口时由 git 逐项核对，合并提交的树与 `f647218` 相同）；`src/indep_ai/` 的 AST 隔离不变；封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读。
- **墙钟**：从合并提交 `c09cd39`（12-27 22:50）到本追加落盘约 10 小时 35 分（预算 15 小时）；GPU 链 01:03:14 ~ 07:30:24（387 分钟，规划「GPU ~5.7 小时」，三场 MLP 各约 111 ~ 122 分钟）；联合链 23 分钟。
- **提交**：`0c65f1e`（Step 0：`feat/p27-slow-scale-and-horizon`（`f647218`）以 `--no-ff` 合入 `main`，合并提交的树与 `f647218` 逐字节相同；登记与三份原件）；`ae9159e`（Track 1 信号层大小周期组合与 Track 2 的 14 维跨尺度长周期特征接线）；`666b03f`（Track 1 六格 + 登记追加 1）；`c8c76f7`（Track 3 原生多尺度多头网络 `mlp_multiscale` 的训练接线）；`91b49aa`（Track 3 的三个零重训格与 `K_AI28` / `K_AI28_AUX` 触发判定）；`9da1a43`（Track 2 四场 LightGBM）；`70095bd`（Track 4 条件触发机械判定与条件场配置生成 + 登记追加 2）；`210f187`（横向对比模块与入口）；`ba4f3c1`（`p28_ms_mlp_24h`）；`1d40df1`（`p28_ms_blend_24h` + 格）；`d68dbb5`（`p28_ms_mlp_gate` + 融合 + 格）；`011f665`（`p28_ms_mlp_28d_ablation` + 融合 + 格 + `trigger.json` + DSR 体检重生成）；`f2f25e2`（Track 4 三场联合运行、配置索引与 `P28_JOINT_CONFIGS`）；`c803248`（横向对比在真实落盘数据上干跑后的修正）；`7791b68`（Ruff 清零——代码最终提交，Gate 1 记录所在的提交）；`48870f1`（由 Gate 1 记录生成的正式横向对比与容量审计；入库复现用例与全量档在它的游离检出上跑出）；最后是文档提交；分支 `feat/p28-multiscale-native` 已推送、未合并 `main`（合并留研发团队裁定）。
- **试验池口径的观察（留研发团队裁定，与阶段二十七同一口径）**：第七项的试验池由 `dsr.scan_dev_runs` 只扫描 `reports/indep_ai/` 一级目录里的入库运行；本轮 Track 1 的 6 格与 Track 3 的 3 格落在 `reports/indep_ai/phase28_mh/runs/` 与 `phase28_multiscale/runs/`，不进试验池——`reports/indep_ai/phase*/runs/` 下共 183 个格都不在试验池里；`K_AI28` 的 19 个候选里只有 10 场训练 / 融合运行进了试验池、9 个格没有；本轮的 `N_eff` 与 `DSR` 都按这个既有口径计算，没有改动扫描器。
- **横向对比在真实数据上跑通前的修正**（代码提交 `c803248` / `7791b68`，都在 Gate 1 记录之前）：联合汇总的读入、`book_check` 的键名、只算过 Maker 档的触价核验对照单列、首页四问与判决一览的格式、容量上限的读数位置、晋级门禁表的 ✓ / ✗ / — 、5 年窗崩盘切片列与早期 / 近期段标签、DSR 试验池数字的显示、门控权重表的说明；另有 Ruff 清零（`cells.py` 触发判定的循环变量、测试夹具的静态键推导式与残留死代码）。任何数值、阈值与判定都没有改。
