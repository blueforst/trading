# Phase 24 事前登记：联合统一账户 `Q_v2`、跨支柱内部轧差、规则体制体检与横截面注意力探索

> 登记时间：2026-12-26（开工前，先于任何业务代码、训练与回放）｜基线提交：`76a4a29`
> （`main`，已含 Phase 23 的 `--no-ff` 合并 `67e39a8`、其后的两个文档提交与纯规则参照登记册的字节口径修复 `76a4a29`）｜分支：`feat/p24-joint-v2-and-cs-attn`。
> 设计依据：研发团队随任务下达的《Phase 24 任务规格书》（原件入库为 `docs/PHASE24_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase24_matrix.yaml`（原件入库为 `docs/phase24_matrix.yaml`）与执行指令 `PHASE24_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE24_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、停止条件与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、代码接线点的阅读、本机状态检查），没有训练、没有回放、
> 没有计算过任何一个新格的绩效。

## 0. 研发团队的正式裁决与 Step 0 的执行事实

### 0.1 Step 0 的执行事实（2026-12-26）

- **合并**：Phase 24 任务包到达时（2026-12-26 凌晨），同一检出里的 Phase 23 会话已按研发团队验收把
  `feat/p23-batch2-orthogonal-alpha`（`3f1b383`）以 `--no-ff` 合入 `main`（合并提交 `67e39a8`，其后有两个文档提交 `74a6008`、`95e1d64`），
  并在跑合并后的全量档。本轮的起点是合并后的 `main` @ `95e1d64`，基线是其修复后的尖端 `76a4a29`（见下两条）。
- **合并后全量档**（`main` @ `95e1d64`，03:31:27 ~ 03:56:48，日志 `E:\E_workspace\_scratch\p23\logs\full_tier.log`）：
  `1 failed, 2452 passed, 108 skipped in 1519.32s`；失败项
  `tests/test_phase23_orthogonal_alpha.py::test_the_registered_dev_window_rule_reference_resolves_and_the_cross_window_one_stays_sealed`。
  根因（Phase 23 会话的定位）：纯规则参照登记册记的是工作区 CRLF 副本的 SHA-256 / 大小，合并后 git 重新检出成 LF，身份核对报
  `blocked_source`（在全新检出上任何一个都复现不了入库报告的 T3 相关性）。修复属于 Phase 23 的收口：Phase 23 会话 04:07 在 `main` 上提交
  `76a4a29`（`src/indep_ai/compare_p9.py` 的登记册改按提交里的字节登记 + 一条对照提交字节的用例），随后重跑全量档并负责推送 `main`；
  本轮分支在任何业务代码之前快进到 `76a4a29`（基线），不代它改文件、不在它收口前推送 `main`。
- **工作副本**：为了不在同一检出里与 Phase 23 会话互相覆盖，本轮在独立 worktree `E:\E_workspace\trading_wt_p24` 上从
  `main` @ `95e1d64` 切出 `feat/p24-joint-v2-and-cs-attn` 并快进到 `76a4a29`；`data/`、`data_ext/`、`outputs/` 是同卷 NTFS 硬链接镜像（不复制字节、
  路径留在 worktree 内），本轮只从这个 worktree 写新的 `p24_*` 运行目录与 `_gate1/p24.json`，不原地改写任何镜像文件。
  Phase 23 会话收口期间若 `main` 还有新提交，Gate 1 记录之前一并并进本分支；`origin/main` 的推送以 Phase 23 会话的收口为准
  （它没有推的话本轮收尾时补一次快进推送）。
- **登记之前的只读核对**：任务书第 0 节引用的 Phase 23 数字对 `reports/indep_ai/phase23_orthogonal_alpha/comparison.json` 逐项一致
  （1.552 / 0.116 / -12.41% / 1.680 / 1.644 / 1.444 / 1.462 / 0.934 / 0.959 / 1.574 / 1.409）；计划任务列表里没有本轮或仓库相关的残留任务。


### 0.2 研发团队对 Phase 23 的验收与裁决（规格书第 0 节，照录）

1. Phase 23（`feat/p23-batch2-orthogonal-alpha` @ `3f1b383`）终审验收**全部通过**，批准合入 `main`。
2. 批准在 `src/indep_ai/cost_aware.py` 内部训练 / 验证回放中关闭只读观测开关 `execution_watch`（最终 OOS 回测评估仍保持 `True`），
   并同步更新 K15 耗时口径。
3. 确认放行 `batch2_features.py` 文档串改写导致的旧折缓存标记 `stale` 状态，以及 Phase 23 登记追加 3、追加 4 的其余口径说明。
4. 本轮按 8 小时夜间无人值守窗口排期（预计实跑 5.5 ~ 6.5 小时）：只有 1 场轻量单时点 GPU 训练，其余全部是纯 CPU 零重训回放；
   全部口径已在任务规格书与矩阵中事前锁死，按顺序一次性自治跑完并推送。

## 1. 背景与基线事实（开工前对入库文件逐项核实）

- **Phase 23 的两项里程碑**（`reports/indep_ai/phase23_orthogonal_alpha/comparison.json`，登记追加 4）：`BL_28_R1`
  （`p23_blend_base_v2_r1`：`p23_lgbm_base_v2` + `p23_mlp_base_v2` 的截面 Z-score 50 / 50 融合）是全项目首个双参照 G2 六项全过的候选——
  0.08% 档跨组中位净夏普 **1.5524**、种子组极差 0.1164、日线最大回撤 -12.41%、年化单边换手 64.4×；`REGIME_A` / `REGIME_D`
  （`p23_blend_best_regime_a` / `_d`：胜出融合 + `R0_DEF`，A / D 路径）**1.6800 / 1.6438**（0.15% 档 1.444 / 1.462，6 相位下限 0.934 / 0.959，
  与 `p23_ref_t3_dev` 的相关性 0.064 / 0.080）。`L_PM`（`p23_lgbm_pm`）1.5741 但种子组极差 0.4495；`BL_B2_R1`
  （`p23_blend_b2_r1`：`L_PM` + `M0_v2` 的 Z-score 融合）1.4088；`M0_v2`（`p23_mlp_base_v2`）1.2441、`L0_v2`（`p23_lgbm_base_v2`）1.2479。
  任务书第 0 节引用的 1.552 / 0.116 / -12.41% / 1.680 / 1.644 / 1.444 / 1.462 / 0.934 / 0.959 / 1.574 / 1.409 与入库汇总一致。
- **DSR 试验池**（`reports/indep_ai/dsr_audit/summary.json`）：85 场、`n_raw` 255、**`N_eff` 2.7360**、`sr_var_daily` 3.2011e-04
  （任务书写的「2.78」是 Phase 22-A ~ 二十三开工前的水平，Phase 23 落地后是 2.7360；本轮问的是能否明显推破）。
- **纯开发窗 T3 参照**（`reports/portfolio/p23_ref_t3_dev/`，登记追加 5）：0.08% 档净夏普 1.262、日线最大回撤 -13.26%（任务书第 4.3 节引用一致）；
  数据 `2022-11-01 ~ 2026-05-31 23:00 UTC`，样本外 `2023-12-01 ~ 2026-05-31`（913 天），不读宏观日线。
- **Phase 23 的耗时教训**（登记追加 4 口径说明 1）：六时点成本感知 MLP 单场 8.7 ~ 9.0 小时，其中训练内回放因 `execution_watch` 多 20% ~ 50%
  单块耗时——这就是本轮 Track 0 的起点；本轮唯一一场 GPU 训练是**单时点**（`utc00`）成本感知，交易项回放只有六时点的一场约 1 / 6。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - `fit_predict_cost_aware` 里训练内回放有两处 `bt.run_backtest`（时间块循环与 `_validation_trade_terms`）；`chunk_cost` 只读规则的三个门槛与
    初始权益，不读 `execution_watch`。`cost_aware.py` 的源码在成本感知训练打开时计入折缓存指纹。
  - `models_mlp.py` 是本轮锁定区：新模型只能另起模块并借用它的 `trainable_params` / `_predict` / `_scale_target` / `_segment_curve`。
  - `fit_predict_cost_aware` 的前向是按行组织的（`model(x_fit[index])`、`_predict`），横截面注意力需要每个决策时点的截面结构。
  - 阶段二十二 B 路径的引擎 `execution.run_budget` 用「子账户视图」（自己的数量 × 相位数、未缩放的规则）表达等权预算，订单复核在合并的有效账本上做；
  它只支持各相位错时决策、不支持 Regime 与 D 路径，本轮资金级融合要另起引擎。
  - 联合层 `AiLeg.on_decided` 调 `bt._phase10_decision` 时不传 `exposure` / `regime`；`load_quad_params` 要求 AI 段与规则三腿的样本外窗口、
    面板读取窗口逐项相同，预测复用的六段核对要求 `data` / `folds` 与源运行逐键一致——Phase 23 的预测源是 21 折开发窗（2021-03 起），
    本轮联合回放是它的尾部子窗（2023-12 起），需要一道子窗闸。
  - 四条腿的成交价与费率各自写在三个规则引擎与 `AiLeg._fills` 的成交路径里；Maker 档目前只是「常规单 Maker 费率、紧急单 Taker 费率」。
  - 登记册（只在慢档用例里强制）：`tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀表、`tests/test_phase12a_quad_and_tcn.py` 的
    联合层令牌锁与 `JOINT_MODULES`、三份测试里的 `src/indep_ai` 模块集合、`dsr.PHASES` 的阶段标签。

## 2. 红线与铁律

- **盲测集绝对封存**：`2026-06-01 00:00 UTC` 起的全部数据（封存盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+`）一个字节不读；
  全部面板物理止于 `2026-05-31 23:00 UTC`；`blind_test_unseal: false`。
- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、
  `configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **双向 AST 隔离不变**：`src/indep_ai/` 与 `src/portfolio/` 的任何文件（含 docstring 与注释）不出现 `src.joint` / `src.data_ext` 字面量，
  不导入联合层与数据扩展底座；`src/portfolio/` 也不导入 `src.indep_ai`；`TradingRules` 新增字段不打乱既有测试锁定的旧字段相对位置。
- **默认关闭、零回归**：全部新开关代码缺省关闭，全关时 Phase 9 ~ 23 与 Phase 12-A / 12-B 的已入库结果逐位零回归。
- **零调参、各只跑一次**：每场正式实验（训练、格、联合运行、审计）只跑一次；看到任何结果之后不改阈值、不换种子、不追加未登记的实验。
  条件触发的运行未达触发条件**严禁补跑**，达触发条件**必须跑齐**。
- **资源红线**：GPU 训练期间本卡不同时跑测试或其他训练；每个训练子进程进程内存峰值约 8 GB，64 GB 里只容得下一场。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。

## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存、窗口与通用常数（`phase24_matrix.yaml` 的 `seal_policy` / `runtime_budget`）

| 项 | 取值 |
| :--- | :--- |
| 开发池 | 面板 `2020-01-01 00:00:00` ~ `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00` |
| AI 线窗口 | 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`（`strict_v2`） |
| 联合账户与规则腿窗口 | 纯开发窗 `2023-12-01 ~ 2026-05-31`（913 天）；规则三腿读 `outputs/p23_dev_t3_panels`，AI 腿读 `outputs/p13a_dev_panels/panel`，Regime 读 `outputs/p23_dev_batch2_panel` |
| 执行档 | `db03`：`entry 0.0020 / exit 0.0004 / 死区 0.03`；D 路径 `resize_fraction: 0.50` |
| 成本档 | 基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`（另报 Maker 档） |
| 1,000 U 受限格 | `initial_equity: 1000.0`；`min_notional: 5.0 / 10.0`；`reduce_exempt: true`；无数量步长与保证金档（与阶段二十三的受限格同一情景） |
| 统一 P0 执行基线 | `boundary_version: strict_v2`、`short_slope_fixed: true`、`deadband_post_scale: true`、`order_risk_review: true`、`order_review_conservative: true`、`execution_watch: true`（代码默认全部仍是关闭） |
| 配对 Bootstrap | 10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间 |

### 3.2 Track 0 · 训练内回放剥离 `execution_watch`（规格书第 1 节）

```python
train_rules = dataclasses.replace(rules, execution_watch=False) if rules.execution_watch else rules
```

训练块循环的 `bt.run_backtest` 与 `_validation_trade_terms` 都传 `train_rules`；`pipeline.py` 的最终样本外评估回放继续原样使用 `params.rules`
（`execution_watch=True` 照常产出完整 `execution_watch_coverage` 与观测行）。必过单测：开关开 / 关两遍 `fit_predict_cost_aware` 的 `pred_test`、
并行选轮预测、`val_loss`、每轮梯度诊断逐位相等（最大绝对差 `0.0`）；完整 pipeline 冒烟后汇总里 `execution_watch_coverage.hours_observed ==
hours_total` 且 `hours_skipped == 0`。折缓存指纹说明：改动 `cost_aware.py` 会让阶段十六 ~ 二十三成本感知运行的旧标记在假设重跑时按设计
变为 `stale`（已预批；入库结果数值零影响）。

### 3.3 Track 1A · 资金级 50 / 50 内部轧差融合（规格书第 2 节）

- 两条独立子腿（A、B 各 50% 等权风险预算）：各自持有独立的虚拟持仓状态，各自读取冻结的组级预测
  （`predictions_g{1,2,3}.parquet`，读入前走 SHA-256 完整性闸），各自独立运行完整的阶段十 ~ 二十三决策流水线（状态机、资金费过滤、
  `map_targets`、组合波动缩放、可选的 `R0_DEF`、缩放后死区、保守订单复核）；每条腿的 `target_vol_ann`、`max_single_weight`、
  `max_gross_leverage`、`net_exposure_cap`、`portfolio_vol_target_ann` 全部按 `0.50×` 风险预算同步缩放（与 `phase_budget` 2 子策略同一预算缩放口径）。
  两腿合计的理论上限：总杠杆 `1.00×`、净敞口 `±20%`、单币 `±15%`，与单腿 100% 预算的硬风控上限完全一致。
- 同小时开盘内部轧差：每个撮合小时 `i`，汇总两腿对同一合约 `j` 的目标数量变动 `Δq_A,j + Δq_B,j = Δq_net,j`，只按净变动
  `|Δq_net,j| × P_open` 支付交易所手续费（内部对冲掉的数量零手续费）；离散 `1,000 U` 模式下离散执行器直接作用于合并后的净单，并按
  `phase_budget` 返工 09 的离散分摊规则把成交数量回写到两腿子仓（断言 `qty_A + qty_B == net_qty`，误差 ≤ `1e-12`）。
  账户总账务恒等式误差必须 ≤ `1e-12`，`execution_watch: true` 覆盖完整。
- 实现位置：新增模块 `src/indep_ai/capital_blend.py`（纯函数 + 引擎，不修改既有单腿回测路径）。

### 3.4 Track 1B · 横截面注意力多任务网络 `mlp_cs_attn`（规格书第 3 节）

1. **Stem**：`Linear(28, 64) → LayerNorm(64) → GELU → Dropout(0.2)`。
2. **Pre-LN 横截面多头自注意力**（无位置编码、严格置换等变）：`embed_dim = 64`、`num_heads = 4`（`d_head = 16`）、`dropout = 0.2`、
   严格传入 `key_padding_mask`；残差 `H1 = H0 + Dropout(MHA(LN1(H0)))`。手写确定性 `math` 多头注意力
   （`qkv = Linear(64, 192)` + `out = Linear(64, 64)`，`QK^T / sqrt(d)` + softmax），参数量与 `nn.MultiheadAttention` 完全一致。
3. **Pre-LN 逐币前馈**：`Linear(64, 96) → GELU → Dropout(0.2) → Linear(96, 64)`；残差 `H2 = H1 + Dropout(FFN(LN2(H1)))`。
4. **输出**：`LN_out(64)` 后接与 `M0` 相同的 5 个任务头（`Linear(64, 5)`：`ret_24h_res` 主头 + `ret_4h_res / ret_12h_res / vol_24h / mdd_24h`）。
5. **参数量闭式**（`D = 28`）：Stem 1,984 + LN1 128 + MHA 16,640 + LN2 128 + FFN 12,448 + LN_out 128 + Head 325 = **31,781**
   （`cs_attn_param_count(in_features, spec)` 在构网后强断言与 `trainable_params(model)` 相等）。
6. **训练**：21 折开发窗、`strict_v2`、28 维特征（与 `M0_v2` 同一份折内 `TableScaler`）、9 种子 3 组、`--workers 3`、`fold_cache: true`；
   20 天时间块一块一步，块内全部 4H 时间戳拼成 `[T_chunk, max_N, D]` + `valid_mask` 一次前向；单时点 `utc00` 交易项
   （`lambda_fee 0.3`、`lambda_gross 0.03`、`chunk_days 20`、`short_slope_fixed: true`、不启用 `trade_phases`）；
   `AdamW(lr=1e-3, weight_decay=1e-3)`、`grad_clip 1.0`、`max_epochs 30`、`patience 6`、`aux_weight 0.25`、`SmoothL1 beta 1.0`、
   `torch.use_deterministic_algorithms(True)` + 关 TF32；按验证主头 SmoothL1 选轮。
7. **必过单测**：置换等变（同一时间戳内打乱币种顺序，输出最大绝对误差 < `1e-5`）；跨时刻零泄漏（篡改 `t+1` 的特征，`t` 的输出误差精确 `0.0`）；
   padding 无关（补零槽位放极大值 / NaN，有效币输出误差精确 `0.0`）；同种子两次运行 `pred_test` 逐位一致。
8. **零重训衍生**：`p24_blend_lgbm_csattn`（`p23_lgbm_base_v2` + `p24_mlp_cs_attn` 的截面 Z-score 50 / 50 融合，对照 `BL_28_R1`）与
   `p24_blend_csattn_reg_d`（融合预测 + `R0_DEF` + D 路径，对照 `REGIME_D`）；同步重生成 DSR 历史体检，检验 `N_eff` 能否推破 2.78。

### 3.5 Track 2 · 纯规则 `T3_ASVOL` 的外部体制体检与零搜参叠加（规格书第 4 节）

- **只读因果三分位体检**：纯开发窗 `2023-12-01 ~ 2026-05-31`，读 `p23_ref_t3_dev` 的逐支柱日收益（总账户、`CTA`、`Carry`、`OI_Rev`）与
  `outputs/p23_dev_batch2_panel/market_1h.parquet`；对 4 个 A 类因果滚动分位指标（`stable_mcap_chg_30d`、`btc_iv_rv_spread`、`btc_dvol_chg_24h`、
  `-cb_btc_vol_share_24h`）与已锁定的 `R0_DEF` 合成得分 `R_t`（365 天严格因果滚动分位），输出每根支柱的低 / 中 / 高三分位年化夏普与日均 bps。
  纯只读诊断，不用于改写本轮规则符号或调参。
- **零搜参外部体制叠加开关**（全部默认关闭）：`portfolio.regime_scale_mode: "off"`（允许 `"defensive"`，复用 `R0_DEF` 公式
  `m_t = clip(0.50 + R_t, 0.50, 1.00)`）；`portfolio.regime_targets: []`（允许 `["cta"]` 或 `["cta", "oi_rev"]`）——命中 `cta` 时在 CTA 引擎的每个
  4H 决策点把**新开仓**的目标权重乘以 `m_t`（与 `entry_multipliers` 同一乘数口径，绝不干预已有持仓的止损、保本、衰减退出）；命中 `oi_rev` 时
  在 OI_Rev 引擎的每个 4H 决策点把新开仓目标权重乘以 `m_t`（绝不干预 EMA20 止盈、止损、72h 时间止损）；Carry 腿不动。
  全关时与 `p23_ref_t3_dev` 逐字节一致。`src/portfolio/` 不导入 `src.indep_ai` / `src.joint` / `src.data_ext`：公式在 `src/portfolio/regime.py`
  按 20 行锁定公式独立实现，单测断言与 `src/indep_ai/batch2_features.py` 的 `regime_scale()` 对同一输入面板输出最大绝对误差 `0.0`。

### 3.6 Track 3 · 四支柱联合统一账户 `Q_v2`（规格书第 5 节；三项升级全部默认关闭）

- **(A) `AiLeg` 对接阶段十八 ~ 二十三规则与预计算组级预测**：转发 `deadband_post_scale`、`order_review_conservative`、`resize_fraction`、
  `regime_scale_mode`（`R0_DEF` 由 `quad_pipeline` 读 Batch 2 市场级面板生成 `RegimeScale` 传入 `AiLeg`，在 `bt._phase10_decision(..., regime=m_t)` 中使用）；
  `ai.reuse_preds` 新增 `group_preds_mode`（直接读 `predictions_g1/g2/g3.parquet`，读前校验 `summary.json` / SHA-256，显式登记在 `summary.json`）；
  AI 腿风险预算：`0.60×` = `target_vol_ann 0.09 / max_single_weight 0.09 / max_gross_leverage 0.60 / net_exposure_cap 0.12 / portfolio_vol_target_ann 0.09`，
  `1.00×` = `0.15 / 0.15 / 1.00 / 0.20 / 0.15`。触发的资金级双腿 AI 允许 `QuadAccount` 挂两条 0.50× 预算的 `AiLeg`（总 AI 预算 1.00×）。
- **(B) 跨支柱内部轧差净额下单**（`carry.account.internal_netting: false`）：`QuadAccount.on_open_increase(t, i)` 全部四条腿完成本小时开盘成交后，
  扫描本小时全部**常规 1H `open` 成交的永续腿**（严格排除 Carry 现货腿、缺线 `last_close` 强平与盘后紧急 `deleverage` 减仓）。对每个合约 `s`：
  `Q+ = Σ q>0 q`、`Q- = Σ q<0 |q|`、`Q_match = min(Q+, Q-)`；买侧 / 卖侧成交量加权费率 `r̄+`、`r̄-`，开盘价 `P_(t,s)`。
  **保守手续费返还**：`rebate_(t,s) = 2 × Q_match × P_(t,s) × min(r̄+, r̄-)`；`Σ_s rebate` 作为独立科目 `netting_fee_rebate` 计入 `usdt_cash`，
  逐小时账本登记 `netting_notional_saved`（`= Σ_s 2 × Q_match × P_(t,s)`）与 `netting_fee_rebate`。
  **恒等式**：`Total_Equity_end − Initial_Equity == CTA_PnL + Carry_PnL + OI_PnL + AI_PnL + Σ netting_fee_rebate`，绝对误差 ≤ `1e-13`。
- **(C) 真实 1H 触价回退 Maker 撮合模型**（`cost.maker_fill_model: "ideal"`，新值 `"bar_touch_fallback"`；只作用于 `maker` 档，四个 Taker 档逐位不变）：
  每一笔常规开盘成交（非紧急止损 / 强平 / 降杠杆）的撮合小时 `i`——买入（`Δq > 0`）：`low[i] < open[i]` 按 Maker 成交（`open[i]` + Maker 费率，
  永续 `0.03%` / 现货 `0.075%`），否则小时末回退 Taker（`close[i]` + Taker 费率，永续 `0.08%` / 现货 `0.10%`）；卖出（`Δq < 0`）：
  `high[i] > open[i]` 按 Maker，否则回退 Taker。紧急成交（止损、强平、保证金降杠杆）始终按 Taker 费率在原价成交。
  `maker` 档汇总披露：总常规单数、Maker 成交率（按笔数 & 按名义）、回退 Taker 额外滑点损失（bps）、相对理想 Maker 的净夏普衰减。

## 4. 实验矩阵（`docs/phase24_matrix.yaml` 逐项抄录）与工程口径

### 4.1 Track 1A · 资金级 50 / 50 内部轧差融合（6 格，全部 21 折开发窗、`db03` + 统一 P0 基线 + `execution_watch: true`）

| 格 ID | Leg A / Leg B | 路径 | Regime | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `p24_cap_28_a` | `p23_lgbm_base_v2` / `p23_mlp_base_v2` | A | off | 同源对照：资金级轧差对分数级 `BL_28_R1` |
| `p24_cap_b2_a` | `p23_lgbm_pm` / `p23_mlp_base_v2` | A | off | 核心检验：保留 `L_PM` 幅度对 Z-score `BL_B2_R1` |
| `p24_cap_b2_d` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D（0.5） | off | 半步调仓压换手 + 降极差 |
| `p24_cap_b2_reg_d` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D（0.5） | `defensive` | `L_PM` 树内体制与外部 `R0_DEF` 是否双重缩放 |
| `p24_cap_b2_d_k1000_u5` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D（0.5） | off | `1,000 U` / 5 U 离散执行压测 |
| `p24_cap_b2_d_k1000_u10` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D（0.5） | off | `1,000 U` / 10 U 离散执行压测 |

### 4.2 Track 1B · `mlp_cs_attn`（1 场 GPU 训练 + 2 场零重训衍生）

| 运行 ID | 类型 | 内容 |
| :--- | :--- | :--- |
| `p24_mlp_cs_attn` | `gpu_train` | `configs/indep_ai/p24_mlp_cs_attn.yaml`，`model.kind: mlp_cs_attn`，28 维、`strict_v2`、单时点成本感知 |
| `p24_blend_lgbm_csattn` | `zero_retrain_blend` | `configs/indep_ai/p24_blend_lgbm_csattn.yaml`，`--blend-preds` 两个源 `p23_lgbm_base_v2` + `p24_mlp_cs_attn` |
| `p24_blend_csattn_reg_d` | `zero_retrain_cell` | 融合预测 + D 路径（0.5）+ `R0_DEF` |

### 4.3 Track 2 · 纯规则体制体检与叠加（纯开发窗 `2023-12-01 ~ 2026-05-31`，面板 `outputs/p23_dev_t3_panels`）

| 运行 ID | 配置 | `regime_scale_mode` | `regime_targets` |
| :--- | :--- | :--- | :--- |
| `p23_ref_t3_dev` | 已有参照（不重跑） | — | — |
| `p24_t3_reg_cta` | `configs/portfolio/p24_t3_reg_cta.yaml` | `defensive` | `[cta]` |
| `p24_t3_reg_dir` | `configs/portfolio/p24_t3_reg_dir.yaml` | `defensive` | `[cta, oi_rev]` |

只读体检报告：`reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}`。

### 4.4 Track 3 · 联合统一账户 `Q_v2`（纯开发窗，全部带 `all_perp_deleverage`：盘后杠杆 > 2.5× 或保证金率 < 30% 触发、减到 2.0×）

| 运行 ID | 规则三腿 | AI 源 | AI 规则 | AI 预算 | 轧差 | Maker 模型 | 性质 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `p24_q_base_a3` | `T3_ASVOL` | `p13a_base` | `a3_legacy` | 0.60× | 关 | ideal | 必跑 |
| `p24_q_bl28_06` | `T3_ASVOL` | `p23_blend_base_v2_r1` | `p23_db03_a` | 0.60× | 关 | ideal | 必跑 |
| `p24_q_regd_06` | `T3_ASVOL` | `p23_blend_base_v2_r1` | `p23_db03_d_r0def` | 0.60× | 关 | ideal | 必跑 |
| `p24_q_regd_10` | `T3_ASVOL` | `p23_blend_base_v2_r1` | `p23_db03_d_r0def` | 1.00× | 关 | ideal | 必跑 |
| `p24_q_regd_10_net` | `T3_ASVOL` | `p23_blend_base_v2_r1` | `p23_db03_d_r0def` | 1.00× | 开 | ideal | 必跑 |
| `p24_q_regd_10_net_mk` | `T3_ASVOL` | `p23_blend_base_v2_r1` | `p23_db03_d_r0def` | 1.00× | 开 | `bar_touch_fallback` | 必跑 |
| `p24_q_capb2_10_net` | `T3_ASVOL` | `[p23_lgbm_pm, p23_mlp_base_v2]` 双腿 | Track 1A 胜出格 | 1.00× | 开 | ideal | 条件 |
| `p24_q_t3reg_regd_10_net` | `Track2_best` | `p23_blend_base_v2_r1` | `p23_db03_d_r0def` | 1.00× | 开 | ideal | 条件 |

### 4.5 工程口径（工程侧为落地而取；任务包没有写明或写法有出入的地方都标「口径说明，请研发团队确认」）

- **K1 起点与合并**：矩阵的 `prerequisite_merge.commit` 是 `3f1b383`；`main` 上实际的合并提交是 `67e39a8`（`--no-ff`，2026-12-26）及其后的两个
  文档提交，树的内容一致。Phase 24 全部工作自 `main` 的尖端切出。
- **K2 Track 0 的落点**：`train_rules` 只在 `fit_predict_cost_aware` 内部构造并传给时间块回放与 `_validation_trade_terms`；`chunk_cost` 读的是
  规则的三个门槛与初始权益，不受影响；逐折登记的 `cost_aware.execution` 块不变。`cost_aware.py` 在成本感知训练打开时计入折缓存指纹，
  所以阶段十六 ~ 二十三成本感知运行已落盘的按折标记如再次启动会按设计退役为 `stale`（研发团队已预批）。
- **K3 Track 1A 的预算缩放口径**：沿用 `execution.run_budget` 的**子账户视图**——每条腿的状态机、定仓与 `map_targets` 作用在「自己的数量 × 2」
  的视图上、规则不缩放（视图里的 1.00× = 真实的 0.50×），与把五个预算键乘 0.50 在数学上等价；订单复核在合并的有效账本上做，
  账户级上限按腿数放大判定（净敞口 0.40、总名义 2.00，即真实的 0.20 / 1.00），受保护基线是另一条腿的保留仓位。
- **K4 Track 1A 的同小时决策**：两条腿都在每个 UTC 00 决策点决策（B 路径是六个相位错时决策，本轮不同）。两腿**同时、独立**决策：每条腿的
  复核把另一条腿**决策前**的保留仓位与既有顺延建腿当作静态的「其余子策略」；两腿各自的目标已经被自己的 `map_targets` 截在视图的
  净敞口 0.20 / 总名义 1.00 以内，所以合并后的账户级上限（0.40 / 2.00）在决策点上必然成立，复核只处理两条腿叠加后的边缘情形；
  结论与腿的先后顺序无关。口径说明，请研发团队确认。
- **K5 Track 1A 的波动缩放**：每条腿的组合波动缩放读**该腿自身归因日收益**——`E_leg,d = 1.0 + Σ(已实现 + 资金费 − 费用 + 数量 × (最后有效价 − 平均成本))`
  在各 UTC 23:00 的取值，首日的前值取 1.0；该腿还没有任何成交时日收益为 0，波动不过零阈值或不足 15 天时 `s_vol = 1`。
  （阶段二十二 B 读的是合并账户的日权益，本轮按规格书第 2.1 节取各腿自身。）口径说明，请研发团队确认。
- **K6 Track 1A 的规则与预测来源**：两腿共用同一套回测规则 = 预测集自己的配置（`configs/indep_ai/<运行名>.yaml`）的 `trading` 段
  （db03 + 统一 P0 基线 + `execution_watch: true`），路径 D 另开 `resize_fraction: 0.50`、`regime` 格另开 `regime_scale_mode: defensive`；
  预测读 `outputs/<运行名>/predictions_g{1,2,3}.parquet`，完整性闸与阶段二十三的格相同（六段配置对各自的配置逐键核对 + 文件 SHA-256 登记）。
- **K7 Track 1A 的落盘**：汇总与配置快照写 `reports/indep_ai/phase24_research/runs/<格>/`（与阶段二十二 / 二十三同一套落盘状态机），
  逐单明细留 `outputs/p24_cells/<格>/`（不入库）；已落盘的格拒绝覆写。连续数量格做 5 档成本 + 6 个单相位 × 3 个集成组，
  受限格只做基准档；入口 `scripts/run_phase24_cells.py`（支持 `--smoke-test`）。
- **K8 Track 1A 触发判据的读法**：`Track1A_best` = `p24_cap_b2_a` / `p24_cap_b2_d` / `p24_cap_b2_reg_d` 里 0.08% 档跨组中位净夏普最高的一格；
  `seed_range` = 该格三个集成组净夏普的极大值 − 极小值；`max_k1000_drop` = `p24_cap_b2_d_k1000_u5` / `_u10` 两格各自的 0.08% 档跨组中位净夏普
  对同路径连续数量格 `p24_cap_b2_d` 的回撤（连续 − 受限）的最大值。三式同时成立才触发 `p24_q_capb2_10_net`。
  对照对象取已入库汇总：`BL_28_R1` / `BL_B2_R1` 取融合场的主评估，`REGIME_A` / `REGIME_D` 取 `p23_blend_best_regime_a` / `_d` 两格，
  `L_PM` / `M0_v2` 取各自运行的主评估；配对差一律在同一条回放窗的日收益上做。
- **K9 Track 1B 的两个 Dropout**：手写多头注意力对应 `nn.MultiheadAttention(64, 4, dropout=0.2)` 的构造参数——注意力权重上有 `Dropout(0.2)`；
  残差连接上另有规格书明写的 `Dropout(0.2)`（标准 Transformer 的两处 Dropout）。`eval` 模式下全部关闭，预测与评估不经过任何 Dropout。
  口径说明，请研发团队确认。
- **K10 Track 1B 的截面**：一个截面 = 样本表里 `hour_idx` 相同的全部行（同一个 4H 决策时点的入池合约，至多 20 个）；一个时间块的全部行
  按截面补零拼成 `[T_chunk, max_N, 28]`，`key_padding_mask` 屏蔽补零槽位，补零槽位的输入先 `where(mask, x, 0)` 置换掉 NaN / 极大值，
  有效币的输出与补零槽位的内容严格无关；输出按行收回原顺序，监督损失与交易项的算式与 `M0` 逐项相同。
- **K11 Track 1B 的训练路径**：`mlp_cs_attn` 只配 `model.params.cost_aware` 的时间块训练（纯监督的 `fit_predict_mlp` 小批量路径没有为它定义，
  配置里声明即报错）；本轮不支持 `trade_phases` 多时点 / `select_by_trade` / `cs_loss` / 训练安排三个开关 / 弱信号滤网 / 主动调仓日历
  （声明即报错）。只读梯度诊断里的「共享层最后一层」对 `mlp_cs_attn` 取 FFN 的第二个线性层 `Linear(96, 64)`（对应 `M0` 的 `trunk.fc2`）。
  口径说明，请研发团队确认。
- **K12 Track 1B 的模型超参**：`model.params` 由新数据类 `CsAttnParams` 解析（`stem_dim / num_heads / ffn_hidden / dropout / lr / weight_decay /
  max_epochs / patience / grad_clip / smooth_l1_beta / aux_weight / device`，未约定的键报错）；`MODEL_KINDS` / `PARAM_KINDS` / `MODEL_LABELS` /
  `EPOCH_LABELS` 同步登记，`fold_code_modules` 把 `models_cs_attn.py` 计入这一类模型的指纹。
- **K13 登记表同步**：`dsr.PHASES` 追加 `("p24_", "阶段二十四")`；`tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀表追加 `p24_`
  并登记 `p24_mlp_cs_attn`；`tests/test_phase12a_quad_and_tcn.py` 的 `JOINT_MODULES` 与 `P24_JOINT_CONFIGS` 登记新模块与配置；
  三份测试里的 `src/indep_ai` 模块集合追加 `capital_blend.py` / `models_cs_attn.py`；钉住旧末位标签的断言改为钉住各自阶段的标签。
- **K14 Track 2 的独立实现与读取**：`src/portfolio/regime.py` 不导入任何上层模块，按阶段二十三登记第 3.3 节的公式独立实现
  （365 天窗口、最少 90 天、最少 2 个指标、中性 0.5、DefiLlama 滞后 T−1）；规则腿的 4H 决策小时与 `R0_DEF` 的「同相位小时取样」一致
  （每个决策时点只在与它相同 UTC 小时的历史日度序列上取样）。市场级面板缺省读 `outputs/p23_dev_batch2_panel/market_1h.parquet`
  （`portfolio.regime_market_panel` 可改），读入硬断言 `max(timestamp) < 2026-06-01`。
- **K15 Track 2 体检三分位的口径**：每个决策日按因果滚动分位 `p ∈ [0, 1/3) / [1/3, 2/3) / [2/3, 1]` 分低 / 中 / 高三桶（四个指标各自分桶，
  合成得分 `R_t` 另分一次）；每根支柱的日收益 = 该支柱当日损益 / 前一日收盘总权益（`p23_ref_t3_dev` 的逐小时账本按阶段五的口径重算）；
  年化夏普 = 日均值 / 日标准差 × √365，日均 bps = 日均值 × 1e4。只描述，不做显著性判定。
- **K16 Track 2 触发判据的读法**：对 `p23_ref_t3_dev`（同一面板、同一窗）的 0.08% 档净夏普增量 `> +0.03`、日线最大回撤恶化不超过 0.5 个百分点、
  0.15% 档净夏普增量 `> 0`，三式同时成立即过线；两场都过线时 `Track2_best` 取 0.08% 档增量较大的一场；都不过线 → 不触发。
- **K17 Track 3 的回放面板口径**：沿用阶段十二-B 修订 3 的机制——AI 段的 `data.panel_dir` 登记预测源面板 `outputs/p13a_dev_panels/panel`，
  AI 腿回放读规则三腿同一份永续面板（`outputs/p23_dev_t3_panels/panel`，配置里以 `panel_variant` 说明），预测对「预测源面板 + 本场数据窗口」
  建的闸世界逐行核对，闸世界与回放世界另过 `variant_world_check`（同构、标签只允许浮点尾差）。四条腿共用同一份价格序列。
- **K18 Track 3 `group_preds_mode` 的子窗闸**：联合 AI 段是预测源配置的**尾部子窗**——`data.start` 取规则三腿的面板读取起点（2022-11-01）、
  `folds` 取 `oos_start 2023-12-01 / n_folds 10`，其余（`universe` / `window` / `model` / `seeds` / `ensemble_groups` / `data.end` / `test_months` /
  `val_days` / `purge_hours`）与源逐键一致。第一道闸：六段里只有 `data.start`、`folds.oos_start`、`folds.n_folds` 允许不同，且本场每一折的测试窗
  必须与源运行同一区间的折逐折重合（2023-12-01 恰是源 21 折的第 12 折起点，偏移 11 折）；第二道闸：本场各折测试段的 `(时点, 合约)` 在组级
  预测文件里按源的折号逐条找到，`y_true` 逐一相同、预测与波动全部有限，集成员的逐折训练诊断完整，三份组级文件的 SHA-256 写进汇总。
  既有的逐种子模式（`predictions_seed*.parquet`）与缺省路径逐位不变。口径说明，请研发团队确认。
- **K19 Track 3 联合 AI 段的规则**：`a3_legacy` = 阶段十一 `A3` 的交易映射（`cs_demean` / `mtm` / 净敞口 / 组合波动缩放 / 资金费过滤 8 bps，
  db03 执行档，不开阶段十七 ~ 二十三的新开关）；`p23_db03_a` = 阶段二十三 A 路径连续数量格的规则；`p23_db03_d_r0def` = `p23_blend_best_regime_d`
  的规则（D 路径 0.5 + `R0_DEF`）。`AiLeg` 没有连续数量路径的事后敞口观测，联合 AI 段不写 `execution_watch`（阶段二十三的格是 `true`）。
  口径说明，请研发团队确认。
- **K20 Track 3 轧差的成交识别**：只统计撮合小时 `i` 内、按 1H `open` 成交的常规单（CTA 开仓 / 衰减平仓、Carry 永续空头腿的开 / 平、OI_Rev 开 / 平、
  AI 腿状态机的成交）；Carry 现货腿、止损与缺线强平（`last_close` / 更差的开盘价）、盘后紧急降杠杆不进轧差。各腿的持仓不动，
  只把内部对冲掉的手续费作为独立科目返还现金。
- **K21 Track 3 Maker 触价模型的适用范围**：只改**按撮合小时开盘价成交的常规单**（方向由 `Δq` 的符号定）；CTA 的分批止盈是按保守限价
  `P_tp` 成交的限价单（K 线已经触到该价），保持 Maker 费率不变；紧急成交（止损 / 强平 / 降杠杆）价格与费率都不变。回退 Taker 的成交价
  取 `close[i]`，数量按「目标名义 ÷ 成交价」重算（与各引擎原来的口径一致）。只在 `maker` 档生效，`ideal` 时代码路径与阶段十二-B 逐位相同。
- **K22 Track 3 的运行口径**：每场 5 档成本（4 个 Taker 档 + Maker 档）× 3 个集成组，`--no-stress`（不做 AI 强制空仓 / OI 前两大事件的
  只读压力重放）；主表用 0.08% / 0.15% / Maker 档。账务自检沿用 `quad_level` 的逐小时恒等式断言；轧差打开时另断言四支柱 + 轧差的恒等式
  （规格书第 5.1 节 B，容差 `1e-13`）。
- **K23 Gate 1 v4 机制**：`scripts/compare_phase24.py` 复用 `scripts/compare_phase22.py` 的记录器与核验器，只换产出记录的入口名与必测范围
  （阶段二十三的必测范围加 `tests/test_phase24_*.py`）；记录 `outputs/_gate1/p24.json`。
- **K24 排期与并行**：按执行指令的顺序 Step 1 → 2 → 3 → 4 → 5 → 6。Track 2 与其它轨的文件集合不相交，可以与 Track 1A / 1B 的工程并行推进；
  GPU 训练期间不并行重 CPU 回放，也不跑测试。

## 5. 触发规则、预登记晋级门禁与停止条件

1. **Track 1A → Track 3 条件运行 `p24_q_capb2_10_net`**：`Track1A_best` 同时满足 `Sharpe_0.08 > 1.6438`（超 `REGIME_D`）、`seed_range <= 0.25`、
   `max_k1000_drop <= 0.10` 即触发（读法见 K8）。
2. **Track 2 → Track 3 条件运行 `p24_q_t3reg_regd_10_net`**：`delta_sharpe_008 > 0.03` 且 `mdd_worsening <= 0.005` 且 `delta_sharpe_015 > 0.0`
   即触发（读法见 K16）。
3. **联合账户 `Q_v2` 候选晋级研发主力原型门槛**（纯开发窗评估，**不触发盲测解封**；基线 `p24_q_base_a3`，即现役 `Q1_GUARD` 的纯开发窗同构原型）：
   (a) 0.08% 基准档跨组中位净夏普相对基线提升 `>= +0.15` 且绝对值 `>= 1.60`；(b) 日线最大回撤 `<= 15%` 且未显著恶化于基线（容差 `<= 1.5` 个百分点）；
   (c) 0.15% 压力档净夏普 `>= 1.40`；(d) 保证金警戒降杠杆触发次数未高于基线（或最低保证金率 `>= 35%`）；(e) Gate 1 v4 干净检出
   0 fail / 0 error / 0 skip + 封存零越界。
4. **横向对比**（`scripts/compare_phase24.py` → `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，首页直答 Q1 ~ Q4）：
   - Track 0：`execution_watch` 剥离前后的逐位一致核验与单块耗时对比；
   - Track 1A：资金级轧差各格 + 1,000 U 两格对 `BL_28_R1` / `BL_B2_R1` / `REGIME_A` / `REGIME_D` 的全指标与配对 Bootstrap；
   - Track 1B：`p24_mlp_cs_attn` 对 `M0_v2` / `p21_g03_f03`（`G3F3`）的单腿对比、与 `L0_v2` / `M0_v2` 的日收益相关性矩阵、
     `p24_blend_lgbm_csattn` 对 `BL_28_R1`、以及最新 DSR 池的 `N_eff`；
   - Track 2：`p23_ref_t3_dev` 分支柱因果三分位表 + 两场叠加对照；
   - Track 3（主战绩表）：全部 `Q_v2` 运行在纯开发窗上的 0.08% / 0.15% / ideal Maker / bar_touch Maker 净夏普、年化收益、MDD、最低保证金率、
     降杠杆触发次数、四支柱收益归因、内部轧差省费金额与占比、以及相对 `p24_q_base_a3` 的配对 Bootstrap 90% 区间。
5. **硬停止条件**：任何面板导出 / 读入越过 `2026-06-01 00:00 UTC`；锁定区出现任何改动；AST 隔离失败；任一账本归一化恒等式误差
   `>= 1e-9`（AI 线）/ 四支柱账务恒等式不成立（联合层）/ 轧差恒等式误差 `> 1e-13`；Track 1B 的超时保护（前 2 折推算总墙钟 > 2.5 小时先查
   是否有非预期的逐行循环，修后仍 > 3 小时则保留已落盘折缓存、暂缓本轨，优先保证 Track 2 / Track 3 / Gate 1 在窗口内交付）。
6. 本阶段**绝不解封**封存盲测集与实盘前瞻封存区；晋级门槛只在纯开发窗上评估。

## 6. 交付清单与报告位置

- **独立 AI 线**：`src/indep_ai/capital_blend.py`、`models_cs_attn.py`、`cells.py`（Phase 24 的格）、`cost_aware.py`（Track 0 与 `mlp_cs_attn` 的训练路径）、
  `pipeline.py`（模型类别、子窗闸）、`compare_p9.py` / `dsr.py`（登记表）配套改动；`scripts/run_phase24_cells.py`。
- **组合层**：`src/portfolio/regime.py`、`tri_pillar.py` / `tri_pipeline.py`（两个默认关闭键）、CTA / OI_Rev 引擎的新开仓乘数钩子；
  `scripts/audit_phase24_t3_regime.py` → `reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}`。
- **联合层**：`src/joint/quad_pillar.py` / `quad_pipeline.py`（`AiLeg` 规则对接、`group_preds_mode`、`internal_netting`、`bar_touch_fallback`）、
  三个规则引擎与 `AiLeg` 的成交条款钩子；`src/joint/compare_p24.py` + `scripts/compare_phase24.py`。
- **配置**：`configs/indep_ai/p24_mlp_cs_attn.yaml`、`p24_blend_lgbm_csattn.yaml`；`configs/portfolio/p24_t3_reg_{cta,dir}.yaml`；
  `configs/joint/p24_q_*.yaml`（必跑 6 份 + 条件 2 份）。
- **入库汇总**：`reports/indep_ai/p24_*/`、`reports/indep_ai/phase24_research/runs/`、`reports/portfolio/p24_t3_reg_*/`、
  `reports/portfolio/phase24_t3_regime/`、`reports/joint/p24_q_*/`、`reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`；
  `reports/indep_ai/dsr_audit/summary.{md,json}` 同步重生成。
- **测试与文档**：`tests/test_phase24_{speedup,capital_blend,cs_attn,rule_regime,joint_v2,compare}.py`；`AGENTS.md`、`PROGRESS.md`、
  `configs/{indep_ai,portfolio,joint}/README.md`。

## 7. 测试与 Gate 1

- 新测试覆盖：Track 0 的逐位等价与外层观测不丢失；资金级轧差引擎的内部净额、数量守恒、恒等式、离散分摊、Regime 与 D 路径、
  与 B 路径只给一个相位时的退化关系、未来扰动反泄露；`mlp_cs_attn` 的参数量闭式、置换等变、跨时刻零泄漏、padding 无关、确定性；
  规则腿 Regime 的零回归（`off` 时逐字节）、乘数只作用于新开仓、与 `regime_scale` 的逐位对照；联合层的三项升级关闭时逐位零回归、
  轧差恒等式（规格书 5.2 第 2 例）、触价模型的两根 K 线手工例、子窗闸的拒绝用例；封存断言、AST 隔离、登记表、触发逻辑与对比脚本。
- 三层测试口径照 AGENTS.md 第 4 节；并行只用 `-n 3 --dist loadgroup`；会用显卡的测试函数登记进 `tests/conftest.py` 的 `CUDA_TESTS`。
- Gate 1 v4 的闭环顺序：先提交全部代码、测试与配置（含 `configs/*/README.md`）→ 在干净检出上记录一次未修改的正式 Gate 1
  （官方范围 0 failed / 0 error / 0 skip，Ruff 仅锁定区 6 条既有 B905）→ 用正式记录生成最终对比报告 → 入库复现用例申请
  `production_rule_sources` 夹具并单独跑通 → 追加登记 / `AGENTS.md` / `PROGRESS.md` → 全量档确认 → 注销所有计划任务 → 推送。

## 追加记录

<!-- APPEND-MARKER -->

### 追加 1 · 执行时间线与提交（2026-12-26，本机时间 UTC+8）

全部在独立 worktree `E:\E_workspace\trading_wt_p24`（分支 `feat/p24-joint-v2-and-cs-attn`：自 `main` @ `95e1d64` 切出、在任何业务代码之前快进到基线 `76a4a29`，Step 4 之后合入 `origin/main`）上执行；`data/`、`data_ext/`、`outputs/` 是主检出的 NTFS 硬链接镜像，只新建 `p24_*` 目录。按执行指令的顺序 Step 0 → 6，每个正式实验只跑一次、零调参。

| 步骤 | 提交 | 内容 |
| :--- | :--- | :--- |
| Step 0 | `357ab8d`（04:13） | 登记与三份原件入库（开工前落盘） |
| Step 1 · Track 0 | `8fee5a4`（04:21） | 训练内回放剥离 `execution_watch`；`tests/test_phase24_speedup.py` |
| Step 2 · Track 1A | `8a97e54`（05:04）/ `a4bcef3`（05:31） | 资金级融合引擎 `capital_blend.py`、格库与入口；六个格落盘与触发判定（1,465 秒） |
| Step 3 · Track 1B | `f6ecc51`（05:29）/ `58e162b`（12:14） | `models_cs_attn.py` 与训练接线；正式训练、融合场、叠加格落盘；DSR 历史体检重生成 |
| Step 4 · Track 2 | `832f5f3`（05:31） | `src/portfolio/regime.py`、两个默认关闭键、两场运行与只读体检 |
| （合并） | `6d9fc28`（05:31） | 合入 `origin/main`（尖端 `5298fd6`；只带来这一个文档提交，登记册身份修复 `76a4a29` 已在基线里） |
| Step 5 · Track 3 | `cc9387c`（12:15）/ `5cc1411`（12:35） | 联合层三项升级（默认关闭）与 K18 子窗闸；六场必跑落盘；Track 0 耗时审计正式跑完 |
| Step 6 | 见追加 8 | `src/joint/compare_p24.py`、`scripts/compare_phase24.py`、`tests/test_phase24_compare.py`、配置索引；Gate 1 记录、横向对比报告与文档 |

Step 4 与 Step 2 / 3 的文件集合不相交，工程与运行交错推进；GPU 训练（05:29:52 ~ 06:52:11）期间没有并行重 CPU 回放，也没有跑测试。

### 追加 2 · Track 0：训练内回放剥离 `execution_watch`

- 改动只有一处：`fit_predict_cost_aware` 里两处训练内回放（时间块循环与 `_validation_trade_terms`）用 `dataclasses.replace(rules, execution_watch=False)` 的规则回放；交易项的算式本来就不读观测，开关关着时对象原样不变。最终的样本外评估照常带观测：完整流水线冒烟后三个集成组每一档的观测覆盖完整（`hours_observed == hours_total`、`hours_skipped == 0`）。
- 逐位等价（`tests/test_phase24_speedup.py`，合成面板）：六时点 + 并行选轮配置在开关开 / 关两遍下，测试段预测、并行选轮预测、验证损失、逐轮梯度诊断与登记块逐位相同（最大绝对差 0.0）；纯监督快速路径同样逐位相同。
- 折缓存（K2）：`cost_aware.py` 在成本感知训练打开时计入按折标记的指纹，阶段十六 ~ 二十三成本感知运行已落盘的标记再次启动时按设计退役为 `stale`（研发团队已预批）；本轮没有重启任何旧运行，没有任何标记被实际退役。
- 真实数据耗时审计（`scripts/audit_phase24_watch_timing.py` → `reports/indep_ai/phase24_research/track0_watch_timing.{md,json}`）：`p24_mlp_cs_attn` 第 21 / 21 折的拟合段（229,491 行）取最后 36 个时间块（每块 20 天，2024-02-27 ~ 2026-01-28，13,985 个 UTC 00 主决策样本、10,158 笔成交），同一份伪预测按 on → off → off → on 回放四遍、状态逐块接力：开 0.0528 秒 / 块（两遍合计 1.91 / 1.89 秒），关 0.0407 秒 / 块（1.46 / 1.47 秒），**观测让训练内的逐块回放慢 +29.8%（开 / 关 = 1.298×）**；四遍回放的逐笔成交与逐小时账本逐位相同，观测只在开的两遍出现（世界构建 11.8 秒，不计入）。量的是回放本身，不含模型前向与 `chunk_cost`。
- 审计脚本的首版用 `tobytes()` 的摘要比对成交，对象数组比的是指针字节，误报「成交不同」；改为与第一遍关的回放逐帧 `.equals()` 之后才给出上面的结论。正式审计只跑了一次，跑的是修正后的脚本。

### 追加 3 · Track 1A：资金级 50 / 50 内部轧差融合（六个格，各只跑一次）

落盘 `reports/indep_ai/phase24_research/runs/<格>/`（逐单明细 `outputs/p24_cells/`，不入库），触发判定 `reports/indep_ai/phase24_research/track1a_trigger.json`。21 折开发验证窗，db03 执行档 + 统一 P0 基线 + `execution_watch: true`；四个连续数量格各 371 / 366 / 324 / 335 秒（约 5 ~ 6 分钟）、两个 1,000 U 格各 35 秒，六格合计 1,465 秒。

| 格（基准档 0.08%，跨集成组中位数） | 净夏普 | 种子组极差 | 近 10 折净夏普 | 年化单边换手 | 日线最大回撤 | 0.15% 档净夏普 | 6 相位下限 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p24_cap_28_a`：L0_v2 + M0_v2（A） | 1.388 | 0.079 | 1.694 | 71.1× | -12.58% | 1.107 | 1.055 |
| `p24_cap_b2_a`：L_PM + M0_v2（A） | 1.508 | 0.447 | 2.184 | 76.6× | -12.35% | 1.197 | 1.206 |
| `p24_cap_b2_d`：L_PM + M0_v2（D，0.5） | 1.569 | 0.342 | 2.247 | 72.2× | -12.67% | 1.284 | 1.203 |
| `p24_cap_b2_reg_d`：L_PM + M0_v2（D，0.5）+ R0_DEF | 1.608 | 0.312 | 2.325 | 66.6× | -11.74% | 1.335 | 1.246 |
| 参照 `BL_28_R1`（L0_v2 + M0_v2 的分数级融合） | 1.552 | 0.116 | 1.862 | 64.4× | -12.41% | 1.296 | 0.857 |
| 参照 `BL_B2_R1`（L_PM + M0_v2 的分数级融合） | 1.409 | 0.611 | 1.843 | 67.8× | -12.01% | 1.216 | 0.909 |
| 参照 `REGIME_A` | 1.680 | 0.208 | 2.072 | 59.8× | -12.75% | 1.444 | 0.934 |
| 参照 `REGIME_D` | 1.644 | 0.182 | 1.983 | 55.7× | -12.60% | 1.462 | 0.959 |

- 引擎事实（基准档，跨组中位数）：两腿成交 13,306 ~ 13,983 笔，其中开盘内部净额成交 2,150 ~ 2,243 笔，两腿指令相互抵消 262 ~ 277 笔（抵消的名义 8.7× ~ 12.4× 初始净值），账户级必要减仓 2,166 ~ 2,788 笔（16.1× ~ 22.3×），单币权重上限 0.1647 ~ 0.1735；窗口末的账务恒等式与「各子仓之和 = 账户实仓」每小时都成立。
- 1,000 U 受限格（连续数量参照 `p24_cap_b2_d` 1.569）：`_u5` 1.529（相对连续数量的净夏普回撤 0.039）、`_u10` 1.532（0.037；报告 3.4 表的「相对连续数量的回撤」= 连续数量格净夏普 − 受限格净夏普，正 = 受限格更低）；拒单名义占比 0.19% / 1.14%（900 / 33,596 与 2,430 / 33,495 笔）；全账户事后敞口观测完整，结算之后仍超限 1,259 / 1,116 小时（最长 24 / 23 小时，最大越限 37.4 / 38.3 U）；残仓 1,442 / 3,396 小时。
- 登记对照的配对 Bootstrap（全期 ΔSharpe [90% 区间] / 近 10 折）：资金级 28d − `BL_28_R1` -0.165 [-0.542, +0.229] / -0.168 [-0.764, +0.303]；资金级 B2 − `BL_B2_R1` +0.099 [-0.335, +0.460] / +0.341 [-0.322, +0.920]；资金级 B2 − 资金级 28d +0.120 [-0.064, +0.424] / +0.490 [+0.078, +0.912]；D 路径 − A 路径 +0.061 [-0.086, +0.178] / +0.063 [-0.193, +0.285]；R0_DEF − off +0.039 [-0.057, +0.148] / +0.078 [-0.096, +0.251]；`Track1A_best` − `REGIME_D` -0.036 [-0.347, +0.453] / +0.342 [-0.319, +0.808]；`Track1A_best` − `REGIME_A` -0.072 [-0.409, +0.378] / +0.253 [-0.411, +0.719]；另有六条「格 − 体制参照」的对照（全期 / 近 10 折）——`p24_cap_b2_a` − `REGIME_A` -0.172 [-0.514, +0.299] / +0.112 [-0.540, +0.630]、− `REGIME_D` -0.136 [-0.474, +0.402] / +0.201 [-0.475, +0.742]，`p24_cap_b2_d` − `REGIME_A` -0.111 [-0.456, +0.336] / +0.176 [-0.492, +0.659]、− `REGIME_D` -0.075 [-0.395, +0.419] / +0.264 [-0.396, +0.743]（`p24_cap_b2_reg_d` 的两条即上面的 `Track1A_best`）。**11 个对照的全期区间全部跨 0**（登记口径都是「证据不足」）。
- **K8 不触发**：`Track1A_best = p24_cap_b2_reg_d`，0.08% 档净夏普 1.6079 ≤ 1.6438、种子组极差 0.3121 > 0.25、1,000 U 相对连续数量的最大净夏普回撤 0.0394 ≤ 0.10 → 三式没有同时成立，条件联合运行 `p24_q_capb2_10_net` **没有跑、没有落配置**。
- G2 六项（两套参照并列，只描述）：四个连续数量格对正式参照与新基线都是 0 个六项全过——`p24_cap_28_a` 对两套参照都只差 Gate 1 一项（5 / 6），其余三格未过种子组极差；Gate 1 记录落盘后 `p24_cap_28_a` 对两套参照都是 6 / 6（见追加 8 的正式报告）。
- 读法：资金级融合相对同两条腿的分数级融合互有高低（28d 一对 -0.165、B2 一对 +0.099，都证据不足），没有击败 `REGIME_A` / `REGIME_D`，也没有压平极差（最佳格 0.312，对 `REGIME_D` 的 0.182）。

### 追加 4 · Track 1B：横截面注意力多任务网络 `mlp_cs_attn`、融合与叠加格

- 模型与训练：`src/indep_ai/models_cs_attn.py`（Stem 28→64、1 层 pre-LN 4 头自注意力、FFN 64→96→64、5 个线性头，恰 31,781 个可训练参数，构网时断言）；单时点成本感知训练路径（`cost_aware.py`，口径 K11）。正式训练 `p24_mlp_cs_attn`（21 折 × 9 种子 = 189 次拟合，`--workers 3`）墙钟 05:29:52 ~ 06:52:11（约 1 小时 22 分，汇总 `elapsed_sec` 4,935），训练合计 13,704 秒，torch 显存峰值 135 MB；逐折登记：验证损失 0.3025 [0.1316, 0.8794]、最佳轮 8 [1, 24]、轮数 14 [7, 30]、最佳轮 = 1 的折数 1。
- 落盘：`reports/indep_ai/p24_mlp_cs_attn/`（`CS_ATTN`）；融合场 `p24_blend_lgbm_csattn`（零重训，左 A = `p23_lgbm_base_v2`、右 B = `p24_mlp_cs_attn`，约 3 分钟，`reports/indep_ai/p24_blend_lgbm_csattn/`，`BL_L_CS`）；叠加格 `p24_blend_csattn_reg_d`（融合预测 + R0_DEF + D 路径，218 秒，`reports/indep_ai/phase24_research/runs/`，`CS_REG_D`）。
- 结果（基准档，跨集成组中位数）：

| 对象 | 净夏普 | 种子组极差 | 近 10 折净夏普 | 年化单边换手 | 日线最大回撤 | 0.15% 档净夏普 | 6 相位下限 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CS_ATTN` | 1.281 | 0.386 | 1.154 | 89.0× | -15.54% | 0.984 | 0.679 |
| `BL_L_CS` | 1.160 | 0.395 | 1.674 | 63.7× | -13.87% | 0.949 | 0.857 |
| `CS_REG_D` | 1.436 | 0.346 | 1.847 | 57.0× | -13.82% | 1.232 | 0.929 |
| 参照 `M0_v2`（同骨架多任务 MLP） | 1.244 | 0.099 | 1.533 | 76.0× | -13.73% | 0.963 | 0.871 |
| 参照 `G3F3`（阶段二十一） | 1.220 | 0.348 | 1.640 | 82.2× | -14.36% | 0.918 | 0.683 |
| 参照 `L0_v2` | 1.248 | 0.361 | 1.502 | 60.8× | -15.77% | 0.982 | 0.866 |
| 参照 `BL_28_R1` | 1.552 | 0.116 | 1.862 | 64.4× | -12.41% | 1.296 | 0.857 |
| 参照 `REGIME_D` | 1.644 | 0.182 | 1.983 | 55.7× | -12.60% | 1.462 | 0.959 |

- 登记对照（全期 ΔSharpe [90% 区间] / 近 10 折）：`CS_ATTN − M0_v2` +0.037 [-0.391, +0.369] / -0.379 [-0.929, +0.147]；`CS_ATTN − G3F3` +0.061 [-0.350, +0.457] / -0.485 [-0.867, +0.305]；`CS_ATTN − L0_v2` +0.033 [-0.567, +0.646] / -0.347 [-1.075, +0.744]；`BL_L_CS − BL_28_R1` **-0.392 [-0.720, -0.042]** / -0.188 [-0.722, +0.197]（登记口径「稳定退步」）；`BL_L_CS − CS_ATTN` -0.121 [-0.468, +0.374] / +0.519 [-0.195, +0.997]；`BL_L_CS − L0_v2` -0.088 [-0.518, +0.507] / +0.172 [-0.521, +0.988]；`CS_REG_D − REGIME_D` -0.207 [-0.550, +0.141] / -0.136 [-0.664, +0.263]；`CS_REG_D − BL_L_CS` +0.276 [+0.025, +0.425] / +0.173 [-0.082, +0.467]。
- 相关性与试验池：基准档日收益与 `L0_v2` 的相关性 `CS_ATTN` 0.534 对 `M0_v2` 0.522（`CS_ATTN × M0_v2` 0.727）——跨家族相关性没有降低；DSR 试验池重算 87 场、`n_raw` 261、**`N_eff` 2.7226，没有推破 2.78**（阶段二十三是 85 场、2.7360）。第七项观察门槛：中位集成组 `DSR(N_eff)` `CS_ATTN` 0.9917（三个集成组全过的 2 / 3）、`BL_L_CS` 0.9811（3 / 3）；`DSR(N_raw)` 0 / 2。
- G2 六项：三个候选对两套参照都是 0 个六项全过（Gate 1 记录落盘前对正式参照各 4 / 6，未过种子组极差与 Gate 1；记录落盘后各 5 / 6，只差种子组极差；对新基线另差净夏普提升的是 `CS_ATTN` 与 `BL_L_CS`）。三段时代的净收益（2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05）：`CS_ATTN` 50.65% / 1.29% / 45.59%，`BL_L_CS` 31.61% / -1.34% / 68.73%，`CS_REG_D` 41.57% / -3.19% / 79.87%，`M0_v2` 34.18% / 4.98% / 63.89%。
- 登记表同步（K13）：`dsr.PHASES` 追加 `("p24_", "阶段二十四")`，`cost_aware` 配置前缀表、`src/indep_ai` 模块集合与 `__all__` 登记 `capital_blend.py` / `models_cs_attn.py`，阶段十五-B 的模型类别登记断言随 `mlp_cs_attn` 更新。

### 追加 5 · Track 2：纯规则三支柱的外部因果体制体检

- 两场叠加运行各只跑一次（148 / 150 秒）：`reports/portfolio/p24_t3_reg_cta/`、`p24_t3_reg_dir/`；分支柱因果三分位审计与触发判定 `reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}`、`trigger.json`（`scripts/audit_phase24_t3_regime.py`，只读）。参照 `p23_ref_t3_dev`：0.08% 档净夏普 1.262、0.15% 档 1.111、日线最大回撤 -13.26%，CTA / Carry / OI_Rev 损益 23.78% / 8.11% / 20.02%。
- `p24_t3_reg_cta`（defensive × [cta]，缩放 575 次 CTA 新开仓）：1.228（-0.034）/ 1.057（-0.054）/ -13.23%（恶化 0.00%），CTA / Carry / OI_Rev 损益 19.82% / 8.09% / 21.10%；`p24_t3_reg_dir`（defensive × [cta, oi_rev]，缩放 575 + 173 次）：1.222（-0.040）/ 1.052（-0.059）/ -13.23%，19.80% / 8.09% / 20.72%。两场的乘数分布相同（汇总 `regime_overlay.window`，5,478 个 4H 决策小时）：均值 0.942、中位数 1.00、最小 0.510，59.9% 的决策小时贴上限 1.00（新开仓不缩放）、没有小时贴下限 0.50——缩放很少真正生效，这是两场变化都很小的直接读数。
- 三分位（年化夏普，低 / 中 / 高；只读诊断）：R0_DEF 合成得分对总账户 3.82 / 1.38 / 0.30（130 / 578 / 203 天，另有 2 天取中性 0.5），CTA 3.39 / 0.35 / 0.17，Carry 1.95 / 5.34 / 11.44（方向相反），OI_Rev 0.13 / 1.37 / -0.29；四个单指标里对总账户区分度最大的是 BTC IV−RV 利差（2.39 / 1.16 / 0.14）与 Coinbase 成交占比（0.27 / 1.81 / 1.35）。合成得分低分位是乘数最小、新开仓被缩得最多的时段（`m = clip(0.50 + R, 0.50, 1.00)`），事后总账户表现反而最好（3.82）；高分位几乎不缩放，表现最差（0.30）——乘数与事后收益反向：缩放压掉的恰是最好的时段、放过的是最差的时段，这是叠加后净夏普略降的直接读数；不做任何符号改写或调参。
- **K16 不触发**：两场的 0.08% 档增量 -0.0343 / -0.0399（要求 > +0.03）、0.15% 档增量 -0.0541 / -0.0591（要求 > 0）都不过线（回撤恶化 0.00% 过线），`Track2_best = null` → 条件联合运行 `p24_q_t3reg_regd_10_net` **没有跑、没有落配置**。

### 追加 6 · Track 3：联合统一账户 `Q_v2`（六场必跑，各只跑一次）

- 工程（`cc9387c`）：`AiLeg` 的规则对接（缩放后死区 / 订单复核 / D 路径 / Regime）、组级预测的尾部子窗闸（K18，`src/joint/quad_p24.py`）、跨支柱内部轧差（`carry.account.internal_netting`）、1H 触价回退 Maker 撮合模型（`cost.maker_fill_model: bar_touch_fallback`）与 AI 段的两个新键（`ai.group_preds_mode` / `ai.reuse_preds_sha256`）——全部默认关闭；基线检出（`main` 尖端 `5298fd6`）上 `p24_regress_{tri,cta,q0,q1}` 四场零回归重放：新代码与基线代码的产物 100 个文件里 96 个逐字节相同，4 个 `summary.json` 只差 `created_at` 与 `elapsed_sec` 两个易变字段（收尾时用 `filecmp` 逐字节重核；两边的重放产物留在 worktree 的 `outputs/p24_regress_*`〔新代码〕与 `outputs/_p24_regress_baseline/`〔基线代码〕，不入库）；`tests/test_phase24_joint_v2.py`。
- 六场必跑落在 `reports/joint/p24_q_*/`（配置 `configs/joint/`），提交 `cc9387c` 上三个进程并行启动（12:15:27），汇总 `elapsed_sec`：`p24_q_base_a3` 522 秒、`p24_q_bl28_06` 532 秒、`p24_q_regd_10` 435 秒、`p24_q_regd_10_net` 413 秒、`p24_q_regd_10_net_mk` 420 秒；`p24_q_regd_06` 首次启动崩溃（见追加 9），单独重跑 274 秒（12:29:01 ~ 12:33:39）。

| 运行（纯开发窗 2023-12-01 ~ 2026-05-31，913 天；跨集成组中位数） | 0.08% 净夏普 | 0.15% 净夏普 | 理想 Maker | 触价 Maker | 年化收益 | 日线最大回撤 | 最低保证金率 | 降杠杆触发 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p24_q_base_a3`（基线：A3 规则、0.60×） | 1.752 | 1.470 | 1.889 | — | 27.77% | -12.74% | 37.05% | 3 |
| `p24_q_bl28_06`（P0 基线 A 规则、0.60×） | 1.931 | 1.675 | 2.058 | — | 30.66% | -10.97% | 38.61% | 3 |
| `p24_q_regd_06`（D 路径 + R0_DEF、0.60×） | 1.927 | 1.702 | 2.082 | — | 30.64% | -11.57% | 38.48% | 3 |
| `p24_q_regd_10`（D 路径 + R0_DEF、1.00×） | 2.308 | 2.039 | 2.459 | — | 42.66% | -11.73% | 38.11% | 3 |
| `p24_q_regd_10_net`（另开内部轧差） | 2.309 | 2.041 | 2.460 | — | 42.68% | -11.73% | 38.11% | 3 |
| `p24_q_regd_10_net_mk`（另开触价 Maker） | 2.309 | 2.041 | 2.460 | 2.375 | 42.68% | -11.73% | 38.11% | 3 |

- 相对基线的配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间；0.08% / 0.15% / Maker 三档各做一遍）：`p24_q_bl28_06 − p24_q_base_a3` +0.179 [-0.150, +0.559] / +0.205 [-0.136, +0.567] / +0.169 [-0.163, +0.556]；`p24_q_regd_06 − p24_q_base_a3` +0.175 [-0.155, +0.556] / +0.232 [-0.122, +0.579] / +0.193 [-0.159, +0.553]；`p24_q_regd_10 − p24_q_base_a3` **+0.556 [+0.015, +1.203]** / +0.569 [+0.020, +1.195] / +0.570 [+0.018, +1.210]；`p24_q_regd_10_net − p24_q_base_a3` **+0.557 [+0.016, +1.204]** / +0.570 [+0.020, +1.197] / +0.570 [+0.019, +1.211]；`p24_q_regd_10_net_mk − p24_q_base_a3` +0.557 [+0.016, +1.204] / +0.570 [+0.020, +1.197] / +0.486 [-0.064, +1.135]；`p24_q_regd_06 − p24_q_bl28_06` -0.0045 [-0.1434, +0.1301] / +0.027 [-0.115, +0.149] / +0.024 [-0.148, +0.139]；`p24_q_regd_10 − p24_q_regd_06` +0.381 [-0.011, +0.848] / +0.337 [-0.049, +0.816] / +0.377 [-0.018, +0.864]；`p24_q_regd_10_net − p24_q_regd_10` +0.0009 [+0.0005, +0.0015] / +0.0017 [-0.0046, +0.0028] / +0.0003 [+0.0002, +0.0006]；`p24_q_regd_10_net_mk − p24_q_regd_10_net`（仅 Maker 档）**-0.085 [-0.128, -0.031]**。
- 内部轧差：基准档返还手续费 0.068% 初始净值、节省名义 85.2%、占四腿手续费 0.38%，全窗只有 13 个小时（跨组 13 ~ 16；Maker 档 14 [12, 16]）出现两腿在同一合约上方向相反的常规单——四条永续腿的持仓本来就很少同向叠加对冲，轧差对净损益的贡献是 +0.0009（区间不含 0，量级可忽略）；轧差恒等式最大误差 3.4e-14（上限 1e-13）。
- 触价 Maker：Maker 成交率按笔数 98.5% / 按名义 98.0%，回退 Taker 48 / 47 / 45 笔（三个集成组），回退成交的逆向滑点 0.21 / 0.36 / 0.85 bps，相对理想 Maker 多付手续费 0.156% / 0.182% / 0.184% 初始净值；Maker 档净夏普 2.375 对理想 Maker 的 2.460（-0.085 [-0.128, -0.031]）。四个 Taker 档与 `p24_q_regd_10_net` 逐位相同（K21）。
- 晋级门槛（登记第 5 节第 3 条，基线 `p24_q_base_a3`；只描述，不触发盲测解封）：(a) ~ (d) 五个候选全部通过——提升 +0.179 / +0.175 / +0.556 / +0.557 / +0.557（≥ +0.15 且绝对值 ≥ 1.60），回撤 -10.97% ~ -11.73%（≤ 15%、恶化不超过 1.8 个百分点），0.15% 档 1.675 / 1.702 / 2.039 / 2.041 / 2.041（≥ 1.40），(d) 触发次数不高于基线的同一集成组、或各集成组最低保证金率 ≥ 35%：候选们的触发次数并不都 ≤ 基线（基线 g1 / g2 / g3 = 2 / 3 / 3），靠各集成组最低保证金率 37.53% ~ 39.12% ≥ 35% 放行；(e) 取决于 Gate 1 记录与封存核验，见追加 8。账务恒等式最大误差 5.821e-11（上限 1e-9；最大值来自 1,000 U 受限格 `p24_cap_b2_d_k1000_u10`，六个联合运行自身最大 4.4e-14）。
- 归因（0.08% 档，初始净值单位，跨组中位数）：基线合计 84.60%（CTA 23.41% / Carry 7.40% / OI_Rev 22.88% / AI 30.34%，手续费 14.62%）；`p24_q_regd_10` 合计 143.19%（20.01% / 7.13% / 19.84% / 97.10%，手续费 17.39%）。增益几乎全部来自 AI 腿（预算从 0.60× 放大到 1.00×、规则换成 P0 基线 + D 路径 + R0_DEF），三条规则腿的损益在六场之间只在 ±3 个百分点内变化。AI 腿年化单边换手 24.1×（基线）→ 37.3×（1.00×）。

### 追加 7 · K18 的两处登记勘误（`docs/PHASE24_REGISTER.md` 第 4.5 节 K18 原文与实现的出入）

1. **第一道闸允许不同的键是四个，不是三个**：原文写「六段里只有 `data.start`、`folds.oos_start`、`folds.n_folds` 允许不同」。实现里 `folds.fit_start` 也随 `data.start` 同步后移到 2022-11-01——拟合段起点不能早于面板读取起点（早于时月度币池刷新直接报错）；它只决定拟合段的起点，对已经落盘的预测、对本场每一折测试段的行都没有任何影响。第一道闸因此是：把本场配置里这四个键换成源配置的取值后，六段必须与源运行逐键相同，且本场窗口是源窗口的尾部（折号偏移为整数 11、末折对齐、`folds.fit_start == data.start`）。
2. **第二道闸在预测源自己的数据世界上核对**：原文写「本场各折测试段的 (时点, 合约) 在组级预测文件里按源的折号逐条找到」。实现里闸世界取源运行的配置（源面板 + 源窗口、源折数）过 AI 线既有的组级复用闸 `load_reused_groups`（主键逐条对齐、`y_true` 逐一相同、预测与波动有限、集成员逐折诊断完整），再取尾部折并与回放世界（AI 腿实际读的规则三腿面板）在 (决策时点下标, 合约下标, 折号) 上逐行相同、标签与波动率只允许 `VARIANT_TOL` 以内的浮点尾差。原因：24H 标签里的资金费累计和随面板截断改变求和次序，截断后的面板上重算的标签与落盘的 `y_true` 有约四成的行差在最后一位（相对 1e-15），「逐一相同」无法精确成立；源世界上重算的标签与落盘时逐位相同。

两处都只涉及核验世界的选择，不改变任何预测、成交或指标；六份配置的头注与 `panel_variant` 已按勘误后的口径书写。请研发团队确认。

### 追加 8 · 横向对比、Gate 1 与全量档

- **横向对比**（`src/joint/compare_p24.py` + `scripts/compare_phase24.py` → `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，提交 `cb6874c`）：输入核验 25 份入库输入全部通过（配置快照登记键逐项一致、汇总指标由逐组逐档日收益序列逐档重算、条件触发的运行没有落盘也没有登记配置、纯规则参照 `p23_ref_t3_dev` 按生产登记册核验身份相符），封存核验通过（25 / 25 份输入、339 条逐组逐档日收益序列，最晚末日 2026-05-31）。正文：首页四问、Track 0 耗时审计、Track 1A 六格与 11 个登记对照、Track 1B 三个候选与 8 个对照（另附第七项观察门槛与训练诊断）、Track 2 两场与三分位体检、Track 3 六场（归因、内部轧差、触价 Maker、9 个对照）与晋级五项，另附 G2 六项两套参照、6 相位下限、三段时代与三大崩盘切片。正式报告落盘前先在 scratch 上做过一次只读试建（`gate_1 = unknown`）并逐节通读，据此只改了四处表述（对象说明不留空括号、晋级 (b) 的回撤变化按百分点写、(d) / (e) 写明放行依据、触价 Maker 表后补逆向滑点的读法），数字未动。
- **Gate 1 记录**：`outputs/_gate1/p24.json`（格式 v4，另留 `p24.junit.xml`；都不入库）在游离 HEAD 的干净检出 `2945ea7` 上实际跑出（计划任务启动、运行期间仓库不动）：官方范围 `-m "not historical" -n 3 --dist loadgroup -q -p no:cacheprovider`，**2566 passed、0 failed、0 error、0 skipped**，pytest 1,581.24 秒（26 分 21 秒；计划任务 BelowNormal 优先级）；应收 / 实跑测试 ID 逐条对账，提交、索引与工作树三个时点一致且干净；Ruff 全仓恰好只有锁定目录既有的 6 条 B905；必测范围含 `tests/test_phase24_*.py`。记录之前的本地预检（命令行 Normal 优先级、分支检出、剔除 linked worktree 的既有环境失败 1 条，见追加 9 第 5 条）2565 passed、1,284.05 秒。
- **正式报告**用这份记录生成（`--gate-1 passed --test-record outputs/_gate1/p24.json`，仍在同一游离检出上，约 107 秒）：Gate 1 结论 passed、封存核验通过 → 晋级门槛 (e) 通过，**五个候选都是 5 / 5**（`p24_q_bl28_06` / `p24_q_regd_06` / `p24_q_regd_10` / `p24_q_regd_10_net` / `p24_q_regd_10_net_mk`；只描述，不触发盲测解封）。G2 六项：`p24_cap_28_a` 对两套参照都是 6 / 6，进复核名单（只描述；它对 `REGIME_D` / `REGIME_A` 的配对差都证据不足）；Track 1A 其余三格与 Track 1B 三个候选仍各差种子组极差等项（`CS_ATTN` / `BL_L_CS` 对新基线另差净夏普提升），没有一个六项全过。
- **入库复现用例** `tests/test_phase24_compare.py::test_landed_p24_report_is_reproduced_from_the_landed_runs` 在报告落盘后单独跑通（121.57 秒）：重建的首页四问、两个触发判定、晋级判定、全部对照区间与入库 JSON 逐项相同，Markdown 除生成时间一行外逐行相同。
- **全量档**（游离 HEAD 的干净检出 `cb6874c`，计划任务、运行期间仓库不动；官方范围 `-n 3 --dist loadgroup -q -p no:cacheprovider`）：**2568 passed、107 skipped，pytest 1,690.56 秒（28 分 10 秒；计划任务 BelowNormal 优先级）**（107 个 skipped 都是依赖登记到 `2026-11-30` 的越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed；比 Gate 1 记录多出的 2 个 passed 是阶段二十三与阶段二十四各自的入库报告复现用例，只在报告落盘后运行）。

### 追加 9 · 事故与工程记录

1. **`p24_q_regd_06` 首次启动内存耗尽崩溃（无任何落盘，单独重跑一次）**：六场必跑分三个进程并行启动（A：`base_a3` → `net_mk`；B：`bl28_06` → `net`；C：`regd_06` → `regd_10`），三个进程同时构建 K18 的闸世界（此前实测单个联合进程在闸世界构建阶段的峰值内存约 15 GB），`p24_q_regd_06` 在 `quad_p24.group_predictions → ai.build_world` 处于 12:20:59 以 `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 128. MiB` 退出（本机提交上限 67.2 GB、物理内存 63.2 GB），退出码 1、`reports/joint/p24_q_regd_06/` 与 `outputs/p24_q_regd_06/` 都没有产生任何文件；进程 C 接着按原顺序跑完 `p24_q_regd_10`（12:20:59 ~ 12:28:20，退出码 0）。12:29:01 单独重跑 `p24_q_regd_06` 一次（进程 D，同一提交 `cc9387c`），12:33:39 退出码 0——这是它唯一一次产生落盘的运行，前一次崩溃的尝试没有任何产物、不存在「看到结果后重跑」。经验：联合运行在闸世界构建阶段至多两个进程同时跑（提交 `5cc1411` 的说明与 `configs/joint/README.md` 已记）。
2. **横向对比模块在伪造入库树上逐条对账后才落正式报告**：`tests/test_phase24_compare.py`（39 条：6 条登记与纯函数、1 条入口与 Gate 记录器、32 条慢档）先在合成树上把首页四问、两个触发、三组对照的配对区间、晋级门槛与纯函数重算的一致性、封存核验（25 份输入、339 条序列）、26 条拒绝路径与 2 条「触发成立却缺条件联合运行」全部跑通，再在真实入库产物上生成报告；期间修掉模块自身的 10 余处缺陷（条件联合运行在矩阵里没有 `ai_rules` 键、受限格的 `Cell24` 没有 `track` 属性、`trading.regime_scale_mode` 缺省时的读法、`training_facts` 按运行名而非代号取值、资金级融合格的 `leg_pnl` 没有 `net` 键、`_spread` 少右括号、py310 目标下 f-string 的嵌套同引号、触发判定的参数顺序、相关性键的顺序、`expected_max_sr['n_eff']` 的结构等）。试跑报告只写 scratch，正式报告见追加 8。
3. **入库汇总里的绝对本机路径与阶段标签**：`reports/portfolio/phase24_t3_regime/pillar_regime_audit.json` 的 `meta.ledger` / `meta.market_panel` 与六场联合汇总的 `data.source` 记的是绝对本机路径（`E:\E_workspace\trading_wt_p24\outputs\...`），与阶段十二以来联合汇总的既有写法相同，数值不受影响；`p24_mlp_cs_attn` 汇总的 `stage` 标签是「阶段十九 交易奖励函数与持仓决策…」、`p24_blend_lgbm_csattn` 是「阶段二十三 …」——`pipeline.py` 的阶段标签由打开的开关决定（成本感知 + `short_slope_fixed` → 阶段十九；融合 → 阶段二十三），本阶段没有改这个标签函数。入库汇总不改写；是否补一个按运行名前缀取标签的口径留研发团队裁定。
4. **Track 0 相关测试的一次失败**：Track 0 提交后跑相关测试时 `tests/test_phase23_orthogonal_alpha.py::test_both_export_targets_run_on_three_dev_months_and_assert_the_seal` 报 `FileNotFoundError: 未找到资金费率表 …\data_ext\binance\um_funding_rate\funding_rate.parquet`——当时 worktree 的 `data_ext/` 硬链接镜像还在补（该目录 04:37 才建好，测试 04:24 运行）；镜像补齐后同一用例在追加 8 的 Gate 1 记录里通过。
5. **worktree 里的既有环境限制**：`tests/test_phase13b_paper_runner.py::test_git_commit_is_read_from_dot_git_without_spawning_a_process` 在 linked worktree 的分支检出上必然失败（`.git` 是指向 gitdir 的文件，`model_freeze.git_commit` 在 worktree 的 gitdir 里找不到 `refs/heads/<分支>`，返回 `unknown`；`src/paper/` 是锁定区，本阶段不改）；游离 HEAD 检出上 `HEAD` 文件直接是提交哈希，该用例通过。Gate 1 记录与全量档因此都在游离 HEAD 的干净检出上记录。
6. 日常档（命令行 Normal 优先级，分支检出、剔除上面这一条既有环境失败）1885 passed、103.36 秒；Ruff 全仓恰好只有锁定目录既有的 6 条 B905。
7. **一处表述更正**：提交 `cc9387c` 的标题写「基线检出 100 个文件逐位相同」，精确说法见追加 6——96 个文件逐字节相同，4 个 `summary.json` 只差 `created_at` 与 `elapsed_sec`；已落盘的运行引用该提交哈希，不改写历史。
8. **横向对比报告的一处显示瑕疵**：第 2 节 Track 0 结论句里 `chunk_cost` 两侧写成了 RST 的双反引号（Markdown 里显示为带反引号的代码样式），只影响这一处显示、不涉及任何数字。Gate 1 记录与最终代码提交 `2945ea7` 绑定，不为这一处显示重新记录；留待下一次触碰该模块时顺手改正。

### 追加 10 · 待研发团队确认或裁定的事项

1. 口径说明（工程侧为落地而取，任务包没有写明或写法有出入）：K3（Track 1A 的预算缩放 = 子账户视图）、K4（同小时同时、独立决策）、K5（每条腿自身归因日收益的波动缩放）、K9（注意力权重与残差两处 Dropout）、K11（`mlp_cs_attn` 只配时间块训练路径与拒绝清单）、K18 的两处勘误（追加 7）、K19（联合 AI 段的三套规则与不写 `execution_watch`）。
2. 联合账户 `Q_v2`：Gate 1 记录落盘后五个候选都是五项全过（5 / 5，追加 8）；按登记第 5 节只描述——是否把其中任何一个立为研发主力原型、是否进入盲测解封评审，由研发团队书面决定。本阶段**没有解封**封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起），一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。
3. `p24_cap_28_a`（资金级 28d）对两套参照的 G2 六项：Gate 1 通过后为 6 / 6，进复核名单（只描述）。
4. Track 0 的训练内回放剥离 `execution_watch` 是无条件改动（不是开关；逐位等价由单测锁住）——是否接受为常设做法。
5. 入库汇总的绝对本机路径与 `stage` 标签（追加 9 第 3 条）是否需要补口径。
6. 折缓存：`cost_aware.py` 的改动让阶段十六 ~ 二十三成本感知运行的按折标记在设计上退役为 `stale`（研发团队已预批）；本阶段没有重启任何旧运行。
