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
