# Phase 24 任务规格书 · 联合统一账户 `Q_v2`、跨支柱内部轧差、规则体制体检与横截面注意力探索

- **文档状态**：研发团队正式预登记规格书（v1.0，2026-12-26）
- **开发分支**：先将 Phase 23（`feat/p23-batch2-orthogonal-alpha` @ `3f1b383`，研发团队已验收通过）合入 `main`，再从最新 `main` 切出 `feat/p24-joint-v2-and-cs-attn`
- **数据红线（铁律）**：**绝对封存** `2026-06-01` 起全部数据（盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+` **一个字节不读**）。本阶段全部训练、诊断与联合回放严格止于 **`2026-05-31 23:00 UTC`**。
- **锁定目录（0 改动红线）**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`、`src/indep_ai/models_mlp.py`（不动 `models_mlp.py` 以避免干扰既有单测与架构锁）。
- **夜间自治工期目标**：总墙钟 **5.5 ~ 6.5 小时**（严格控制在 8 小时夜间窗口内留足 1.5 ~ 2.5 小时缓冲）。**本规格书已将所有边界口径事前锁死，执行侧按表自治跑完并一次性通过 Gate 1 v4，无需中途停机等待确认**（仅对真正出现阻塞性冲突或越界风险的极端情况写明原因并暂停）。

---

## 0. 背景、研发裁定与本轮四个核心问题

Phase 23 在 21 折开发窗上取得两项里程碑突破：① 纯 28 维异构预测融合 **`BL_28_R1`**（`p23_lgbm_base_v2 + p23_mlp_base_v2`）成为全项目史上首个 **双参照 6/6 全过** 候选（`0.08%` 净夏普 `1.552`，极差 `0.116`，MDD `-12.41%`，`DSR(N_eff) = 0.9987`）；② 在 `BL_28_R1` 外层叠加因果 Regime 控仓 `R0_DEF` 的 **`REGIME_A` / `REGIME_D`** 将独立 AI 线净夏普推至 **`1.680` / `1.644`**（`0.15%` 压力档 `1.444 / 1.462`，6 相位下限 `0.934 / 0.959`，与 `T3_ASVOL` 相关性仅 `0.064 ~ 0.080`）。同时，LightGBM 吃 Batch 2 Pack M 特征的 **`L_PM`** 单腿跳涨至 `1.574`，但因 Track 2 的逐时点截面 Z-score 抹平了它的跨时点幅度优势，导致 `BL_B2_R1` 反跌至 `1.409`。

**研发团队对 Phase 23 登记追加 4 的书面裁定（直接在本轮落地）**：
1. 批准将 `feat/p23-batch2-orthogonal-alpha`（`3f1b383`）合入 `main`。
2. 批准在 `src/indep_ai/cost_aware.py` 内部训练/验证回放中关闭只读观测开关 `execution_watch`（最终 OOS 回测评估仍保持 `True`），并同步更新 K15 耗时口径。
3. 确认放行 `batch2_features.py` 文档串改写导致的旧折缓存标记 `stale` 状态，以及其余全部口径说明（追加 3、追加 4 的 2–8 项）。

**Phase 24 围绕四个核心问题展开（零搜参、全开关默认关闭）**：
- **Q1（Track 1A · 资金级融合 vs 外部体制）**：不经 Z-score 抹平，改用 **50/50 资金级内部轧差融合**（`L_PM + M0_v2`）保留 `L_PM` 跨时点体制幅度后，能否击败 `REGIME_A / REGIME_D`（`1.680 / 1.644`）并压平极差？
- **Q2（Track 1B · 架构跨代探索）**：在 20 币决策截面上引入轻量 **横截面自注意力网络（`mlp_cs_attn`）**，在单时点轻量成本感知训练下，能否跑赢同骨架普通 MLP、降低跨家族相关性并把全池 `N_eff` 推破 `2.78`？
- **Q3（Track 2 · 纯规则三支柱外部体制体检）**：把已验证有效的 Batch 2 外部市场状态（Pack M / `R0_DEF`）用到纯规则 **`T3_ASVOL`**（CTA / Carry / OI_Rev）上，各支柱的因果三分位特征如何？零搜参叠加锁定 `R0_DEF` 能否提升规则底座？
- **Q4（Track 3 · 新一代四支柱联合统一账户 `Q_v2`）**：把新冠军 AI 腿接入联合统一账户，叠加 **跨支柱内部轧差净额下单** 与 **真实 1H 触价回退 Maker 撮合模型**，在纯开发窗（`2023-12 ~ 2026-05`）上相对现役模拟盘原型 **`Q1_GUARD`** 带来多少真实净夏普、回撤与成本增益？

---

## 1. Track 0 · 工程 2× 提速止血（1 行核心修复 + 逐位锁死）

### 1.1 问题与改法
Phase 23 实测 `trading.execution_watch: true` 透传进了 `src/indep_ai/cost_aware.py` 内部每轮 × 每块 × 每相位的 `bt.run_backtest()` 调用，而训练/验证交易项从未读取 `result.watch_rows` / `result.watch_coverage`，凭空增加 20%–50% 单块开销并放大多进程内存争用。

- **唯一改法**：在 `src/indep_ai/cost_aware.py` 的 `fit_predict_cost_aware()` 中构造内部回放专用规则：
  ```python
  train_rules = dataclasses.replace(rules, execution_watch=False) if rules.execution_watch else rules
  ```
  训练块循环（`bt.run_backtest`）与 `_validation_trade_terms` 均传 `train_rules`；`pipeline.py` 的最终 OOS 评估回放继续原样使用 `params.rules`（`execution_watch=True` 照常产出完整 `execution_watch_coverage` 与观测行）。
- **折缓存指纹说明（已预批）**：改动 `cost_aware.py` 会使历史已落盘的旧 `fold_cache` 标记在假设重跑时按设计变为 `stale`；所有 Phase 16–23 运行均已入库冻结，数值零影响，新阶段运行均从干净折缓存起跑。

### 1.2 必过单测（`tests/test_phase24_speedup.py`）
1. **逐位等价性测试**：在合成面板上用相同种子跑两遍 `fit_predict_cost_aware`——一遍 `rules.execution_watch=False`，一遍 `rules.execution_watch=True`（经修复后内部置 `False`），断言测试预测 `pred_test`、并行选轮预测、`val_loss`、每轮梯度诊断 **逐位完全相等（max abs diff = `0.0`）**。
2. **外层观测不丢失测试**：通过完整 `pipeline` 冒烟跑一遍开启 `trading.execution_watch: true` 的 cost-aware 配置，断言最终汇总中 `execution_watch_coverage.hours_observed == hours_total` 且 `hours_skipped == 0`。

---

## 2. Track 1A · 资金级 50/50 内部轧差融合（纯 CPU 零重训，~3–5 分钟）

### 2.1 动机与精确口径（避免 Z-score 抹平 `L_PM` 幅度）
Phase 23 中 `BL_B2_R1`（`L_PM + M0_v2`）走截面 Z-score 融合，强制除以每个时点的截面标准差 $\sigma_t$，抹平了 `L_PM` 最核心的跨时点体制幅度校准。本轨实现 **默认关闭、零重训** 的 **双腿资金级内部轧差回放引擎（`capital_blend`）**，复刻 Phase 22 P0-C `phase_budget` 的共享账户 + 内部轧差设计：

- **两条独立子腿（50% / 50% 等权风险预算）**：
  - Leg A 与 Leg B 各自持有独立的虚拟持仓状态、各自独立读取对应的冻结组级预测文件（`predictions_g{1,2,3}.parquet`，读入前必须走 SHA-256 完整性闸核对），各自独立运行完整的 Phase 10–23 决策流水线（状态机、资金费过滤、`map_targets`、组合波动缩放、可选的 `R0_DEF`、缩放后死区、保守订单复核），但**每条腿的 `target_vol_ann`、`max_single_weight`、`max_gross_leverage`、`net_exposure_cap`、`portfolio_vol_target_ann` 全部按 `0.50×` 风险预算同步缩放**（与 `phase_budget` 2 子策略完全同一预算缩放口径；每条腿的组合波动率缩放读该腿自身的归因日收益，或若某腿尚无历史则按账户总权益初值 `1.0` 归因）。
  - **严格按同一套账本公式**：两腿合起来的理论最大总杠杆 `0.50 + 0.50 = 1.00×`、最大净敞口 `0.10 + 0.10 = ±20%`、单币上限 `0.075 + 0.075 = ±15%`，与单腿 100% 预算的硬风控上限完全一致！
- **同小时开盘内部轧差（自动净额成交）**：
  - 在每个开盘撮合小时 $i$，汇总 Leg A 与 Leg B 对同一合约 $j$ 的目标数量变动 $\Delta q_{A,j} + \Delta q_{B,j} = \Delta q_{\text{net},j}$，**只按净变动 $|\Delta q_{\text{net},j}| \cdot P_{\text{open}}$ 支付交易所手续费**（内部对冲掉的数量零手续费！）；在离散 `1,000 U` 模式下，离散执行器（`DiscreteExecution`）直接作用于合并后的净单，并按 `phase_budget` 同一套返工 09 离散分摊规则把成交数量精确回写到两腿子仓（断言 `qty_A + qty_B == net_qty` 误差 ≤ `1e-12`）。
  - 账户总账务恒等式误差必须 ≤ `1e-12`，且开启 `execution_watch: true` 覆盖完整。
- **实现位置**：新增模块 `src/indep_ai/capital_blend.py`（纯函数 + 引擎，不修改既有单腿回测路径；开关关闭时 Phase 9–23 逐字节不变），由 `scripts/run_phase24_cells.py`（或扩展格库）驱动，汇总落盘到 `reports/indep_ai/phase24_research/runs/<格名>/`。

### 2.2 预登记实验格（全部 21 折开发窗 `2021-03 ~ 2026-05`，`db03` 执行档 + 统一 P0 基线 + `execution_watch: true`）

| 格 ID | Leg A / Leg B（50/50 预算） | 路径 | 外部 Regime | 用途 |
|---|---|---|---|---|
| `p24_cap_28_a` | `p23_lgbm_base_v2` / `p23_mlp_base_v2` | A | off | 同源对照：资金级轧差 vs 分数级 `BL_28_R1` (`1.552`) |
| `p24_cap_b2_a` | `p23_lgbm_pm` / `p23_mlp_base_v2` | A | off | 核心检验：保留 `L_PM` 幅度 vs Z-score `BL_B2_R1` (`1.409`) |
| `p24_cap_b2_d` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D (`resize_fraction: 0.5`) | off | 半步调仓压换手 + 降极差 |
| `p24_cap_b2_reg_d` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D (`resize_fraction: 0.5`) | `R0_DEF` | 检验 `L_PM` 树内体制与外部 `R0_DEF` 是否双重缩放 |
| `p24_cap_b2_d_k1000_u5` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D | off | `1,000 U` 5U 离散执行压测 |
| `p24_cap_b2_d_k1000_u10` | `p23_lgbm_pm` / `p23_mlp_base_v2` | D | off | `1,000 U` 10U 离散执行压测 |

- **AI 腿胜出判据（供 Track 3 条件格使用）**：记 `Track1A_best = argmax_{c ∈ {p24_cap_b2_a, p24_cap_b2_d, p24_cap_b2_reg_d}} Sharpe_0.08(c)`。若 `Track1A_best` 同时满足 `Sharpe_0.08 > 1.6438`（超 `REGIME_D`）且 `seed_range ≤ 0.25` 且 `1,000 U` 回撤 ≤ `0.10`，则触发 Track 3 条件联合运行 `p24_q_capb2_10_net`。

---

## 3. Track 1B · 轻量横截面注意力多任务网络 `mlp_cs_attn`（1 场 GPU，~60–90 分钟）

### 3.1 模型架构（新建 `src/indep_ai/models_cs_attn.py`，零搜参锁死）
为了打破单币独立打分的天花板，在每个 4H 决策时间戳 $t$ 上把该时点入池的 $N_t \le 20$ 个合约作为一个无序集合 $X_t \in \mathbb{R}^{N_t \times D}$（$D = 28$，使用与 `M0_v2` 完全相同的折内 `TableScaler` 标准化），通过 **1 层置换等变（Permutation-Equivariant）多头横截面自注意力** 进行币间交互：

1. **逐币编码器（Stem）**：`Linear(D, 64) → LayerNorm(64) → GELU → Dropout(0.2)` → $H^{(0)} \in \mathbb{R}^{N_t \times 64}$。
2. **Pre-LN 横截面多头自注意力块（无位置编码，严格置换等变）**：
   - `MHA`：`embed_dim=64`, `num_heads=4` ($d_{\text{head}}=16$), `dropout=0.2`, `batch_first=True`，严格传入 `key_padding_mask`（屏蔽补零槽位，使输出严格独立于最大槽位数与币种排列顺序）。
   - 残差连接：$H^{(1)} = H^{(0)} + \text{Dropout}_{0.2}(\text{MHA}(\text{LN}_1(H^{(0)})))$。
3. **Pre-LN 逐币前馈层（FFN）**：
   - `Linear(64, 96) → GELU → Dropout(0.2) → Linear(96, 64)`。
   - 残差连接：$H^{(2)} = H^{(1)} + \text{Dropout}_{0.2}(\text{FFN}(\text{LN}_2(H^{(1)})))$。
4. **输出归一化与 5 任务线性头**：
   - `LN_out(64)` 后接与 `M0` 完全相同的 5 个任务头（`Linear(64, 5)`：`ret_24h_res` 主头 + 4 个辅助头 `ret_4h_res, ret_12h_res, vol_24h, mdd_24h`，辅助头权重 `aux_weight = 0.25`，SmoothL1 `beta = 1.0`）。
5. **精确闭式参数量校验（$D = 28$）**：
   - Stem：`28×64 + 64 + 128 = 1,984`
   - LN1：`128`；MHA（PyTorch `MultiheadAttention(64, 4)` 的 `in_proj_weight` `192×64` + `in_proj_bias` `192` + `out_proj` `64×64 + 64`）：`16,640`
   - LN2：`128`；FFN：`64×96 + 96 + 96×64 + 64 = 12,448`
   - LN_out：`128`；Head：`64×5 + 5 = 325`
   - **合计 = `31,781` 参数**（模块内实现 `cs_attn_param_count(in_features, spec)` 并在构网后强断言与 `trainable_params(model)` 逐位一致）。

### 3.2 训练与验证口径（严格控在 60–90 分钟内）
- **配置名**：`configs/indep_ai/p24_mlp_cs_attn.yaml`，`model.kind: mlp_cs_attn`。
- **样本与切分**：21 折开发窗（`strict_v2`），基础 **28 维特征**（不加 Batch 2，先干净隔离架构效应），9 种子（3 组 `g1/g2/g3`），`--workers 3`，开启 `fold_cache: true`。
- **时间块批处理与成本感知目标**：
  - 复用 `cost_aware` 的 20 天时间块与 **单时点 `utc00` 交易项**（`lambda_fee: 0.3, lambda_gross: 0.03, short_slope_fixed: true, deadband_post_scale: true, order_review_conservative: true`，**不启用六时点 `trade_phases`**，并受益于 Track 0 的内部 `execution_watch=False` 修复！）；
  - 在每个 20 天时间块内，将块内全部 4H 时间戳拼成一个 3D 截面批张量 `[T_chunk, max_N, D]` + `valid_mask [T_chunk, max_N]` 一次送入 GPU 前向传播（所有时间戳并行互不串扰），主/辅助监督损失与 `M0` 逐项同公式，交易项只对块内 `utc00` 主决策行按原 `chunk_cost` 回传梯度；
  - 优化器与早停与 `M0` 完全一致：`AdamW(lr=1e-3, weight_decay=1e-3)`、`grad_clip=1.0`、`max_epochs=30`、`patience=6`、`eval` 模式下按验证主头 SmoothL1 选轮；`torch.use_deterministic_algorithms(True)` + 关 TF32（若 PyTorch 确定性模式下 `MultiheadAttention` 的闪存/SDPA 后端报错，**显式禁用 `flash_sdp` / `mem_efficient_sdp` 仅用 `math_sdp` 或手动手写标准 `Q K^T / sqrt(d)` + `softmax` 乘法实现**——**强烈建议直接手写 15 行标准 `math` 多头注意力**，既 100% 支持 `use_deterministic_algorithms(True)` 无任何 CUDA 确定性报错，又零黑盒、参数量严格可控！）。
  - **手写 MHA 精确参数量**：若手写 `qkv = Linear(64, 192)` + `out = Linear(64, 64)`，参数量与 PyTorch `MultiheadAttention` 完全一致（同为 `16,640`，总计仍严格 `31,781`）。
- **零重训衍生对照（纯 CPU，~6 分钟）**：
  1. `p24_blend_lgbm_csattn`：用现有 `blend.py` 把 `p23_lgbm_base_v2` + `p24_mlp_cs_attn` 做 50/50 截面 Z-score 融合，直接对照 `BL_28_R1` (`1.552`)；
  2. `p24_blend_csattn_reg_d`：对 `p24_blend_lgbm_csattn` 叠加 `R0_DEF` + D 路径，直接对照 `REGIME_D` (`1.644`)；
  3. 同步更新 `reports/indep_ai/dsr_audit/`，检验 `p24_mlp_cs_attn` 能否把全池 **`N_eff` 推破 `2.78`**！
- **必过单测（`tests/test_phase24_cs_attn.py`）**：
  1. **严格置换等变性**：随机打乱同一时间戳内的币种顺序，对应币种输出最大绝对误差 `< 1e-5`；
  2. **零跨时刻泄漏**：篡改时间戳 $t+1$ 的特征，时间戳 $t$ 的输出最大绝对误差精确为 `0.0`；
  3. **屏蔽槽位无关性**：改变 padding 槽位里的任意极大值/NaN，有效币输出误差精确为 `0.0`；
  4. **确定性复现**：同种子两次运行 `pred_test` 逐位一致；
  5. 注册 `models_cs_attn.py` 至 `pipeline.fold_code_modules`、注册 `p24_` 至 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`。

---

## 4. Track 2 · 纯规则三支柱 `T3_ASVOL` 的外部因果体制体检与零搜参检验（纯 CPU，~10 分钟）

### 4.1 Step 2.1 · 只读因果三分位体检（`reports/portfolio/phase24_t3_regime/pillar_regime_audit.{md,json}`）
在纯开发窗（`2023-12-01 ~ 2026-05-31`，913 天）上，读取已落盘的 `p23_ref_t3_dev`（或其逐日分支柱净收益序列：总账户、`CTA`、`Carry`、`OI_Rev`）与 `outputs/p23_dev_batch2_panel/market_1h.parquet`：
- 对 **4 个 A 类因果滚动分位指标**（`stable_mcap_chg_30d`, `btc_iv_rv_spread`, `btc_dvol_chg_24h`, `-cb_btc_vol_share_24h`）以及 **已锁定的 `R0_DEF` 合成得分 $R_t$**（365 天严格因果滚动分位），输出每根支柱的低 / 中 / 高三分位年化夏普与日均 bps 收益表。
- **用途**：纯只读诊断，不用于改写本轮规则符号或调参（严禁事后看表反调！）。

### 4.2 Step 2.2 · 零搜参外部体制叠加开关（全部默认关闭）
在 `src/portfolio/tri_pillar.py` + `src/portfolio/tri_pipeline.py` 新增**默认关闭**的配置段（或在 `portfolio:` 段新增两个默认关闭键）：
- `portfolio.regime_scale_mode: "off"`（缺省 `"off"`；允许 `"off"` / `"defensive"`，复用同一套 `R0_DEF` 公式 $m_t = \text{clip}(0.50 + R_t, 0.50, 1.00)$，读取 `outputs/p23_dev_batch2_panel/market_1h.parquet` 对应决策小时的严格因果系数；**注意架构隔离：`src/portfolio/` 严禁导入 `src.indep_ai` 或 `src.joint` 或 `src.data_ext`**！因此请把 `regime_score` / `regime_multiplier` 的纯 NumPy 计算封装到共享底层或 `src/portfolio/regime.py` 里按同一 20 行锁定公式独立实现，并在单测里断言与 `src/indep_ai/batch2_features.py` 的 `regime_scale()` 对同一输入面板输出 **最大绝对误差 = `0.0`**！）。
- `portfolio.regime_targets: []`（缺省空列表；允许 `["cta"]` 或 `["cta", "oi_rev"]`）：
  - 命中 `"cta"` 时：在 CTA 引擎的每个 4H 决策点，把新开仓的目标权重乘以 $m_t \in [0.50, 1.00]$（与 `entry_multipliers` 同一乘数口径，**绝不干预已有持仓的止损、保本、衰减退出**）；
  - 命中 `"oi_rev"` 时：在 OI_Rev 引擎的每个 4H 决策点，把新开仓目标权重乘以 $m_t$（**绝不干预 EMA20 止盈、止损、72h 时间止损**）；
  - Carry 腿本轮不动。
- **全关零回归断言**：`regime_scale_mode: "off"` 时，与 `p23_ref_t3_dev` 逐字节一致。

### 4.3 预登记运行（纯开发窗 `2023-12-01 ~ 2026-05-31`，基于 `configs/portfolio/p23_ref_t3_dev.yaml`）
| 运行 ID | 配置变化 | 预计耗时 |
|---|---|---:|
| `p23_ref_t3_dev` | 已有参照（`0.08%` 净夏普 `1.262`，MDD `-13.26%`，不重跑） | 0m |
| `p24_t3_reg_cta` | `regime_scale_mode: defensive`, `regime_targets: [cta]` | ~2.5m |
| `p24_t3_reg_dir` | `regime_scale_mode: defensive`, `regime_targets: [cta, oi_rev]` | ~2.5m |

- **规则腿晋级判据（供 Track 3 条件联合运行使用）**：相对 `p23_ref_t3_dev`，`0.08%` 净夏普增量 `> +0.03` 且 `MDD` 未恶化超过 `0.5 pct` 且 `0.15%` 压力档同步改善 → 触发 Track 3 条件格 `p24_q_t3reg_regd_10_net`。

---

## 5. Track 3 · 新一代四支柱联合统一账户 `Q_v2`（纯 CPU，核心大考）

全部运行在 **纯开发窗 `2023-12-01 ~ 2026-05-31`（913 天）** 上，面板物理止于 `2026-05-31 23:00 UTC`（规则三腿读 `outputs/p23_dev_t3_panels`，AI 腿读 `outputs/p13a_dev_panels/panel` 与 `outputs/p23_dev_batch2_panel`，**严禁读取任何包含 `2026-06-01+` 的面板**）。

### 5.1 三项外科级升级（全部默认关闭，关闭时 Phase 12-A / 12-B 逐位零回归）

#### (A) `AiLeg` 对接 Phase 18–23 全套规则与预计算组级预测
1. `src/joint/quad_pillar.py` 的 `AiLeg` 支持转发 `rules` 中已有的 `deadband_post_scale`、`order_review_conservative`、`resize_fraction`、`regime_scale_mode`（`R0_DEF`，由 `quad_pipeline` 读 `outputs/p23_dev_batch2_panel/market_1h.parquet` 生成 `RegimeScale` 传入 `AiLeg`并在 `bt._phase10_decision(..., regime=m_t)` 中使用）。
2. `ai.reuse_preds` 新增兼容模式（按目录内容自动识别且显式登记在 `summary.json`）：
   - 既有模式（`p12a/p12b`）：目录含逐种子 `predictions_seed*.parquet`，按 `ensemble_groups` 求平均（逐位不变）；
   - 新模式（`group_preds_mode`，适用于 Phase 23 融合运行 `p23_blend_base_v2_r1` 等与 `p13a_base` 组级文件）：直接读 `predictions_g1.parquet / predictions_g2.parquet / predictions_g3.parquet`，并在读取前校验 `summary.json` / SHA-256（与 `indep_ai` 完整性闸一致）。
3. **AI 腿风险预算缩放口径（严格对齐 Phase 12-B `Q1_VFIX`）**：
   - `0.60×` 档：`target_vol_ann: 0.09`, `max_single_weight: 0.09`, `max_gross_leverage: 0.60`, `net_exposure_cap: 0.12`, `portfolio_vol_target_ann: 0.09`；
   - `1.00×` 档：`target_vol_ann: 0.15`, `max_single_weight: 0.15`, `max_gross_leverage: 1.00`, `net_exposure_cap: 0.20`, `portfolio_vol_target_ann: 0.15`。
4. **若触发 Track 1A 资金级双腿 AI（`p24_q_capb2_10_net`）**：允许 `QuadAccount` 挂载两个 0.50× 预算的 `AiLeg`（Leg A = `p23_lgbm_pm`, Leg B = `p23_mlp_base_v2`），共用同一 `2.2×` 保证金池与下述 `internal_netting`（总 AI 预算合计 `1.00×`）。

#### (B) 跨支柱内部轧差净额下单（`carry.account.internal_netting: false`，默认关闭）
- **精确定义（零歧义、零干扰子腿持仓）**：
  - 在 `QuadAccount.on_open_increase(t, i)` 全部四条腿完成本小时开盘成交后，扫描本小时 `t` 内全部 **常规 1H `open` 成交的永续腿**（CTA、Carry 永续腿、OI_Rev、AI 腿；**严格排除** Carry 现货腿、缺线 `last_close` 强平与盘后紧急 `deleverage` 减仓）。
  - 对每个合约 $s$，记本小时常规开盘买入总数量 $Q^+ = \sum_{q > 0} q$、卖出总数量 $Q^- = \sum_{q < 0} |q|$，匹配对冲数量 $Q_{\text{match}} = \min(Q^+, Q^-)$；若 $Q_{\text{match}} > 0$，记买侧/卖侧成交量加权费率 $\bar{r}^+, \bar{r}^-$，本小时开盘价 $P_{t,s}$。
  - **保守手续费返还（绝不高估）**：
    $$\text{rebate}_{t,s} = 2 \cdot Q_{\text{match}} \cdot P_{t,s} \cdot \min(\bar{r}^+, \bar{r}^-)$$
  - 将 $\sum_s \text{rebate}_{t,s}$ 作为独立科目 `netting_fee_rebate` 直接计入 `QuadAccount.usdt_cash` 并在逐小时账本登记 `netting_notional_saved`（$= 2 Q_{\text{match}} P_{t,s}$）与 `netting_fee_rebate`。
  - **恒等式锁死**：`Total_Equity_end - Initial_Equity == CTA_PnL + Carry_PnL + OI_PnL + AI_PnL + sum(netting_fee_rebate)`，绝对误差断言 `≤ 1e-13`。

#### (C) 真实 1H 触价回退 Maker 撮合模型（`cost.maker_fill_model: "ideal"`，默认 `"ideal"`；新开关 `"bar_touch_fallback"`）
- **仅作用于 `maker` 成本档**（`0.05% / 0.08% / 0.10% / 0.15%` 四个 Taker 档逐位不变！）：
  - 在每一笔常规开盘成交（非紧急止损/强平/降杠杆）的撮合小时 $i$（对应 1H K 线 `open, high, low, close`）：
    - **买入（$\Delta q > 0$）**：若 `low[i] < open[i]`（盘中严格向下击穿挂单价），按 **Maker 成交**：成交价 `open[i]`，费率 `maker_one_way`（永续 `0.03%` / 现货 `0.075%`）；否则判定为 **Maker 未成交、小时末回退 Taker**：成交价 `close[i]`，费率 `taker_one_way`（永续 `0.08%` / 现货 `0.10%`）——自动完整计入 **价格跑飞的逆向选择成本** 与 **Taker 费率差**！
    - **卖出（$\Delta q < 0$）**：若 `high[i] > open[i]`（盘中严格向上击穿挂单价），按 Maker 成交（`open[i]` + Maker 费率）；否则回退 Taker（`close[i]` + Taker 费率）。
    - **紧急成交**（止损、强平、保证金降杠杆）：始终按 Taker 费率在原价成交。
  - 在 `maker` 档汇总中必须披露：**总常规单数、Maker 成交率（按笔数 & 按名义）、回退 Taker 额外滑点损失（bps）、相对理想 Maker 的净夏普衰减**。

### 5.2 Track 3 预登记实验矩阵（纯开发窗 `2023-12-01 ~ 2026-05-31`，全部带 `all_perp_deleverage` 保证金警戒）

| 运行 ID | 规则三腿 | AI 腿 | AI 预算 | 内部轧差 | Maker 模型 | 核心目的 |
|---|---|---|---:|---|---|---|
| `p24_q_base_a3` | `T3_ASVOL` | `p13a_base` (`A3` 规则) | `0.60×` | 关 | ideal | **纯开发窗基线对照（现役 `Q1_GUARD` 同构原型）** |
| `p24_q_bl28_06` | `T3_ASVOL` | `BL_28_R1` (`db03`+P18-23) | `0.60×` | 关 | ideal | 等预算替换 AI 腿：纯 28d 异构融合的联合净增益 |
| `p24_q_regd_06` | `T3_ASVOL` | `REGIME_D` (`BL_28_R1`+`R0_DEF`+D) | `0.60×` | 关 | ideal | 等预算替换 AI 腿：新冠军 `REGIME_D` 的联合净增益 |
| `p24_q_regd_10` | `T3_ASVOL` | `REGIME_D` | **`1.00×`** | 关 | ideal | 提升 AI 预算至 1.00× 的风险/收益边际与保证金压测 |
| `p24_q_regd_10_net` | `T3_ASVOL` | `REGIME_D` | `1.00×` | **开** | ideal | 精确隔离跨支柱内部轧差的省费与净夏普增量 |
| `p24_q_regd_10_net_mk` | `T3_ASVOL` | `REGIME_D` | `1.00×` | **开** | **`bar_touch_fallback`** | 真实触价 Maker 成交率与逆向选择压力核验 |
| `p24_q_capb2_10_net` *(条件)* | `T3_ASVOL` | `Track1A_best` (50/50 双腿) | `1.00×` | **开** | ideal | 仅当 Track 1A 击败 `REGIME_D` 时触发 |
| `p24_q_t3reg_regd_10_net` *(条件)* | `Track2_best` | `REGIME_D` | `1.00×` | **开** | ideal | 仅当 Track 2 规则体制过线时触发 |

- **必过单测（`tests/test_phase24_joint_v2.py`）**：
  1. `internal_netting=False` 与 `maker_fill_model="ideal"` 关闭时，与 Phase 12-A / 12-B `Q0` / `Q1_GUARD` 逐位一致；
  2. 手工构造同小时 CTA 买 +2 ETH / AI 卖 -1.5 ETH 的合成账户，断言 `netting_notional_saved == 3.0 * P_open`、`netting_fee_rebate == 3.0 * P_open * r`、四支柱+轧差恒等式误差 `< 1e-13`；
  3. 手工构造 `low == open`（未击穿买单）与 `low < open`（击穿买单）两根 1H K 线，验证 `bar_touch_fallback` 精确走回退 Taker（`close` + Taker 费）与 Maker（`open` + Maker 费）；
  4. 同步登记 `JOINT_MODULES` 与 `P24_JOINT_CONFIGS` 至 `tests/test_phase12a_quad_and_tcn.py`（不得放松任何 AST 双向隔离断言！）。

---

## 6. 汇总报告、晋级门禁与交付纪律

### 6.1 横向对比入口（`scripts/compare_phase24.py`）
生成 `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，首页直答 **Q1 ~ Q4**：
- **Track 0**：`execution_watch` 剥离前后的逐位一致核验与单块耗时对比。
- **Track 1A**：资金级轧差 4 格 + 1,000 U 2 格对 `BL_28_R1` / `BL_B2_R1` / `REGIME_A` / `REGIME_D` 的全指标与配对 Bootstrap（10 天区块 × 10,000 次，种子 `20261215`，90% 区间）。
- **Track 1B**：`p24_mlp_cs_attn` 对 `M0_v2` / `p21_g03_f03` 的单腿对比、与 `L0_v2` / `M0_v2` 的日收益相关性矩阵、`p24_blend_lgbm_csattn` 对 `BL_28_R1` 对比、以及最新 DSR 池 `N_eff`。
- **Track 2**：`p23_ref_t3_dev` 分支柱因果三分位表 + `p24_t3_reg_cta` / `p24_t3_reg_dir` 对照。
- **Track 3（主战绩表）**：全部 `Q_v2` 运行在纯开发窗 `2023-12 ~ 2026-05` 上的 `0.08%` / `0.15%` / `ideal Maker` / `bar_touch Maker` 净夏普、年化收益、MDD、最低保证金率、降杠杆触发次数、四支柱收益归因、内部轧差省费金额与占比、以及相对 `p24_q_base_a3`（`Q1_GUARD` 纯开发原型）的配对 Bootstrap 90% 区间。

### 6.2 预登记晋级门禁（纯开发窗评估，**不触发盲测解封**）
- **联合账户 `Q_v2` 候选晋级研发主力原型门槛**：
  1. `0.08%` 基准档跨组中位净夏普相对 `p24_q_base_a3` 提升 `≥ +0.15` 且绝对值 `≥ 1.60`；
  2. 日线最大回撤 `≤ 15%` 且未显著恶化于 `p24_q_base_a3`（容差 `≤ 1.5 pct`）；
  3. `0.15%` 压力档净夏普 `≥ 1.40`；
  4. 保证金警戒降杠杆触发次数未高于 `p24_q_base_a3`（或最低保证金率 `≥ 35%`）；
  5. Gate 1 v4 干净检出 0 fail / 0 error / 0 skip + 封存零越界。

### 6.3 工程硬纪律（避免 Phase 23 返工）
1. **禁止在 `src/indep_ai/` 与 `src/portfolio/` 任何文件（含 docstring 和注释！）中出现 `src.joint` 或 `src.data_ext` 字面量**。
2. **`TradingRules` 新增任何字段严禁打乱既有测试锁定的字段相对位置**。
3. **一次性通过 Gate 1 v4**：先提交全部 `src/`、`tests/`、`configs/`（含 `configs/*/README.md` 配置索引），确保工作区完全干净后再跑 **1 次** Gate 1 v4 记录（`outputs/_gate1/p24.json`），再用该记录生成最终 `comparison.{md,json}` 并追加 `AGENTS.md` / `PROGRESS.md` / `docs/PHASE24_REGISTER.md`，最后跑 1 次全量档测试收口并 push 分支。
