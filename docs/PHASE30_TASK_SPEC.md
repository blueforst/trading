# Phase 30 任务规格书 · v1.0（15 小时架构优先旗舰版）

> **研究宪章依据**：[`RESEARCH_CHARTER_V3.md`](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9925a090-de9f-4e88-843a-8299309b2646/RESEARCH_CHARTER_V3.md)（架构合理性第一，回测仅作证伪仪；封顶外部数据源扩张，零新增外部源；单层单变量推进；物理行为体检先于夏普绩效）
> **前置基线**：Phase 29（`origin/feat/p29-cross-market-orthogonal`，末提交 `e897bae`）已全面验收通过；本轮 Step 0 先以 `--no-ff` 合入 `main`，再基于新 `main` 开分支 `feat/p30-arch-v3-adaptation-exec`。
> **绝对红线**：封存盲测集（`2026-06-01 ~ 2026-11-30`）与实盘前瞻区（`2026-12-01+`）**100% 零字节读取**；锁定裁判区（`src/judge/`）、`src/paper/`、既有历史入库报告与 `data/` 零改动；全部新开关默认关闭且关闭时历史结果逐字节零回归；零调参、每场正式实验只跑一次。

---

## 0. Phase 29 研发团队正式裁定（供 Step 0 抄录入 `docs/PHASE30_REGISTER.md` 第 0 节）

1. **晋级 `Q_v3`**：`p29_q3_barbell` / `p29_q3_best_5y`（`T3_ASVOL` + `cta_inverse_r_scale: true` + `oi_dvol_gate_min_pct: 0.33` + `1.00× REGIME_D` + 跨支柱内部轧差 + 全永续保证金警戒）五条门禁 5 / 5 全过，正式晋级为开发池现役联合统一账户总冠军 **`Q_v3`**（近期 913 天 0.08% `2.4431` / 年化 `43.37%` / 回撤 `-11.57%` / 0.15% `2.2354` / 触价 Maker `2.5170`；5 年 1,918 天 0.08% `2.0910` / 累计 `+444.95%` / 回撤 `-12.67%` / 早期 `1.5866` / 近期 `2.6025`；容量上限 `668,758 U`）。三个杠铃开关在代码中继续保持默认关闭。
2. **核准口径 `K29-1 ~ K29-46`**：全部工程口径与 `4cd2e4a` 提交说明笔误勘误核准；保留 `assert_gfm_tables` 与旧 `assert_tables_well_formed` 共存。
3. **永久封顶外部数据源**：Track 2（`src/macro_timing/` `0 / 4`）、Track 4A（`R1_B3` 与 `p29_lgbm_b3_24h` `0 / 3`）及 `tradfi_guard` 归档不留用；依据 `RESEARCH_CHARTER_V3.md` 不再立项 Batch 4。
4. **外审缺陷 `D01–D03` 裁定**：[`PHASE28_MULTISCALE_DEFECTS.md`](file:///home/antigravity/upload/508d4cce-c050-44fe-8b44-7a1e94456edd/PHASE28_MULTISCALE_DEFECTS.md) 核验全部属实（不影响历史预测或账本），正式纳入本轮 Step 0 / Track 0B 清零。

---

## 1. 本轮目标与 15 小时算力预算

本轮是《研究纲领 v3.0》生效后的首场纯粹**架构重构攻坚战**（零新增外部数据，全部使用既有 `outputs/p13a_dev_panels/panel`、Batch 2 面板与 5 年联合面板），直击五项架构债中的 **Debt-5（对称半步调仓）**、**Debt-4（季度冻结与无限等权老化）**、以及 **Debt-1 / Debt-2 前哨（模型盲 + 单币孤岛打分）**，同时清零 Phase 28 外审缺陷：

| 阶段 | 主题 | 清偿对象 | 设备 | 预计墙钟 |
| :--- | :--- | :--- | :---: | :---: |
| **Step 0** | 合入 P29 + 纲领/登记入库 + 修复外审 `D01–D03` + 回归单测 | 外审缺陷 `D01 / D02 / D03` | CPU | ~0.5h |
| **Track 0B** | P28 2×2 零重训交叉融合结案（2 格 + 对角核验 + 6 时点表） | Phase 28 树/MLP 归因闭环 | CPU | ~0.2h |
| **Track 1** | 不对称执行状态机「慢入快出」（4 格零重训 + 物理体检） | **Debt-5** | CPU | ~0.4h |
| **Track 2A** | 非平稳适应架构 CPU 先验：LightGBM 63 折月度 & 540 天指数衰减（3 场） | **Debt-4（先验）** | CPU | ~1.3h |
| **Track 2B** | 非平稳适应架构 GPU 验证：9.6k 成本感知 MLP（按 2A 机械选定 1 场）+ 跨家族融合 | **Debt-4（闭环）** | GPU (`--workers 3`) | ~5.4h (最重) |
| **Track 3** | 轻量体制内化 × 跨币种截面上下文 MLP（`mlp_film_ctx`，10.5k，21 折单变量对照） | **Debt-1 + Debt-2 前哨** | GPU (`--workers 3`) | ~2.0h |
| **Track 4** | 以 `Q_v3` 为基准的条件双窗联合大考 `Q_v4` + 容量审计 + 横向对比 | 联合层验证 | CPU | ~0.8h |
| **Step 5** | Gate 1 v4 游离检出（~32m）+ 正式报告 + 全量档（~36m）+ 收口文档 | 工程验收 | CPU | ~1.4h |
| **合计** | **最重路径全触发** | — | **CPU + GPU 串行** | **~12.0h（15h 内留 3h 安全垫）** |

> 注：层 1–2 的**滚动因果多尺度序列 TCN（Debt-3）**留作 **Phase 31** 独立攻坚，不在本轮塞车超时。

---

## 2. Step 0 & Track 0B：外审缺陷清零与 Phase 28 归因结案

### 2.1 修复三项外审缺陷（零改动任何历史预测、账本与已入库历史 `.md` 复现）

- **`D01`（高优先级 · `src/indep_ai/report.py`）**：
  - 按 `model` / `multiscale.fusion_mode` 区分训练曲线小节文案与摘要：
    - 当 `model.kind == "mlp_multiscale"` 且 `fusion_mode == "scale_gate"` 时，明确标明「**早停依据 = 24H / 72H / 168H 三头验证 Huber 的算术平均**（`val_loss`）」，表格与注记分别标清「24H 主头损失」与「融合输出对 24H 损失（`mix_huber`）」，不再套用「损失与早停盯的是同一份 24H 目标」的旧文案；
    - 其余单头 / `mlp_multitask` / `mlp_film_ctx` / `head_24h` 保持原有准确表述，不破坏旧报告复现测试。
  - **验收单测**：构造 3 轮伪造训练历史，使「三头均值」「24H 主头」「融合输出」三者最小点分别落在第 1 / 2 / 3 轮，断言报告文案与实际保存的最佳轮 `val_loss` 精确一致，且历史旧配置选轮逻辑逐位不变。
- **`D02`（高优先级 · `src/indep_ai/cost_aware.py` / `src/indep_ai/pipeline.py`）**：
  - 在 `multiscale.gate_weights` 写入时，保留既有 `"mean"` 与 `"std"`（并准确注明 `"std"` = 该折全部测试样本（时间×币种）的标准差），同时新增两个拆分子键：
    - `"cross_sectional_std_mean"`：先在每个独立决策时点 `t` 上跨有效币种计算权重总体标准差（单币截面记 NaN 跳过），再对所有有效时点取算术平均；
    - `"temporal_mean_std"`：先在每个独立决策时点 `t` 上跨有效币种取权重均值，再计算该时点均值序列跨时间的总体标准差。
  - 后续对比模板（`compare_p30.py` 起）一律按准确口径标注，不再把整折全样本 std 写成同截面币间离散度。不修改历史已入库的 `reports/joint/phase28_multiscale_native/comparison.md`。
  - **验收单测**：构造外审报告反例（上午所有币权重 `0.2`、下午所有币权重 `0.8`，等量样本），断言 `cross_sectional_std_mean == 0.0`、`temporal_mean_std == 0.3`、`std == 0.3`（容差 `1e-12`）。
- **`D03`（中优先级 · 报告与进度日志纪律）**：
  - 自 Phase 30 起，`compare_p30.py` 与 `PROGRESS.md` 的所有独立 AI 线主表，RankIC 一律明确标明 **3 集成组中位**（如需披露 9 种子单模中位须另开独立列，绝不混排），并且**强制并列「UTC 00:00 主指标 + 全 6 UTC 时点中位 / 最差时点」**。

### 2.2 Track 0B：Phase 28 2×2 零重训交叉融合结案（纯诊断，不进 DSR 试验池）

- 直接复用本地 `outputs/` 中已落盘的 Phase 28 组级样本外预测（严格核对 `rows` / 日期 / 折号 / 种子组 / 波动率与原对角线一致）：
  - `p30_diag_lgbm28_mlp42_reg_d`：`p28_base_lgbm_p168`（28 维） × `p28_ms_mlp_gate`（42 维）
  - `p30_diag_lgbm42_mlp28_reg_d`：`p28_ms_lgbm_24h`（42 维） × `p28_ms_mlp_28d_ablation`（28 维）
- 融合公式、路径 D（`0.5×`）、`R0_DEF`、成本与执行规则与 `p28_ms_blend_28d_reg_d`（`1.5607`）/ `p28_ms_blend_gate_reg_d`（`1.2826`）逐键相同。
- 落盘至 `reports/indep_ai/phase30_diag/runs/<cell_id>/`（子目录不进 DSR 池）；横向对比表同时报告 **2×2 矩阵（UTC 00:00 与全 6 时点中位）**、两列主效应 `Δ_LGBM`、两行主效应 `Δ_MLP` 与交互项 `(42,42) - (42,28) - (28,42) + (28,28)` 及其 10 天循环区块 Bootstrap 90% 区间。

---

## 3. Track 1：清偿 Debt-5 — 不对称执行状态机「慢入快出」（零重训纯 CPU）

### 3.1 架构设计（`src/indep_ai/backtester.py`，全部默认关闭）

先精确对齐 `src/indep_ai/backtester.py` 既有实现：现役路径 D（`trading.resize_fraction: 0.50`）仅作用于同向 `RESIZE`，对称缩放加仓与减仓；而 `OPEN` / `CLOSE` / `FLIP` 默认一步到位（`1.0`）。本轮新增两个默认 `None`（关闭）的对称性解耦开关：

1. **`trading.resize_reduce_fraction: float | None = None`**（必须在 `(0, 1]` 内，且依赖阶段十映射）：
   - 仅当动作标签为 `RESIZE`（同向调仓，`held != 0` 且 `sign(weight) == sign(held)`）且 **`abs(weight) < abs(held)`（减仓）** 时生效：
     - 目标权重 = `held + resize_reduce_fraction * (weight - held)`；
     - 若为 `None`，仍沿用 `resize_fraction`（逐位不变）；
     - 加仓（`abs(weight) > abs(held)`）继续沿用 `resize_fraction`（`0.50`）。
2. **`trading.open_fraction: float | None = None`**（必须在 `(0, 1]` 内，且依赖阶段十映射）：
   - 仅当动作标签为 `OPEN`（空仓新开，`held == 0` 且 `weight != 0`）时生效：
     - 目标权重 = `open_fraction * weight`；
     - **`CLOSE`（清仓）与 `FLIP`（反手）保持 `1.0` 一步撤离/反手，绝不减速！**
   - 必须与 `phase_budget` 互斥（沿用 `resize_fraction` 的既有互斥约束），并在 `_decision_plan`（含 `order_risk_review` 核算）与 `_phase10_decision` 两处使用同一个纯函数 `_adjust_order_weight(rules, label, weight, held)`，确保订单复核与实发指令逐行一致、账务恒等式误差 ≤ `1e-13`。
   - **统计计数**：在 `counts` 中新增细分类统计 `resize_add`、`resize_reduce`（仅记录、不改老字段）。

### 3.2 四格零重训单变量对照（复用已落盘组级预测 + `R0_DEF`）

| 格 ID | 预测源 | `open_fraction` | `resize_fraction` | `resize_reduce_fraction` | 研究问题 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `p30_exec_asym_resize_24h` | `p23_blend_base_v2_r1` | `null` (1.0) | `0.50` | **`1.00`** | 24H 上仅把减仓改为快出是否改善拐点？ |
| `p30_exec_sifo_24h` | `p23_blend_base_v2_r1` | **`0.50`** | `0.50` | **`1.00`** | 24H 上完整「慢入（开/加 0.5×）快出（减/平/反 1.0×）」 |
| `p30_exec_asym_resize_mh` | `p28_mh_24_168_7030` | `null` (1.0) | `0.50` | **`1.00`** | 70/30 多周期上仅把减仓改为快出 |
| `p30_exec_sifo_mh` | `p28_mh_24_168_7030` | **`0.50`** | `0.50` | **`1.00`** | 70/30 多周期上完整「慢入快出」 |

- 落盘目录：`reports/indep_ai/phase30_exec/runs/<cell_id>/` + 触发报告 `reports/indep_ai/phase30_exec/trigger.{json,md}`。
- **物理行为优先体检 + 触发门禁 `K_EXEC30`**（24H 格对照 `p23_blend_best_regime_d`；MH 格对照 `p28_mh_24_168_7030`）：
  1. **五大历史反转拐点窗口总收益改善**（不恶化；五大锁定窗口见第 6 节：`TOP_69K`, `CRASH_LUNA`, `VSQ_2301`, `VSQ_2310`, `VSQ_2408` 的五段累计收益之和严格高于对照）**且**全期日线最大回撤不深于对照 + `0.50%`；
  2. **全 6 时点或主时点改善**：满足「UTC 00 0.08% ≥ 对照」**或**「全 6 时点中位严格提升 ≥ `+0.03` 且 UTC 00 退步 ≤ `0.02`」；
  3. **底线证伪**：0.15% 压力档 ≥ 对照 − `0.01`，年化单边换手 ≤ `60.0×`，种子组极差 ≤ `0.25`。
- 若有多格过线，优先取 **24H 组内全 6 时点中位最高者**（因其可直接接入 `Q_v3` 的 24H `REGIME_D` 腿做纯净单变量对照；若仅 MH 组过线，记 `Exec_best` 但 Track 4 只在 `Q_v3` 替换同源 AI 腿时触发，具体真值表见 `phase30_matrix.yaml`）。

---

## 4. Track 2：清偿 Debt-4 — 非平稳在线适应架构（月度 63 折 + 指数时间衰减先验）

### 4.1 架构设计（全部默认关闭，零新增特征，严守 28 维 + `fit_start: 2020-07-01`）

1. **月度滚动切分**：直接复用 `src/indep_ai/dataset.py:build_folds`——设 `folds.test_months: 1, folds.n_folds: 63, folds.val_days: 30, folds.purge_hours: 24`，严格铺满 `2021-03-01 ~ 2026-05-31 23:00:00`（1,918 天与既有 21 折逐日对齐），保留 `2020-07-01` 起的全部历史黑天鹅样本（绝不截断早期熊市）。
2. **新增默认关闭开关 `folds.time_decay_half_life_days: float | None = None`**（仅当 `> 0` 时启用，与 `universe.train_tier_weights` 互斥以免混杂）：
   - **严格因果拟合段权重公式**（对第 `k` 折拟合段内任一样本时刻 `t_i ≤ fold.fit_end`）：
     $$w_i^{\text{raw}} = 2^{-\frac{\Delta t_i}{H}}, \quad \Delta t_i = \frac{\text{fold.fit\_end} - t_i}{86400\text{ s}} \ge 0, \quad w_i = \frac{w_i^{\text{raw}}}{\frac{1}{N_{\text{fit}}}\sum_{j \in \text{fit}} w_j^{\text{raw}}}$$
     （均值严格归一为 `1.0`；$\Delta t_i$ 严格非负，断言 $\max(t_i) \le \text{fold.fit\_end}$；**验证段 `val` 永远保持等权 `1.0`**，确保早停验证损失与历史完全同口径！）。
   - **LightGBM 接线**（`src/indep_ai/pipeline.py` → `models_tree.fit_predict_lgbm`）：将 `w_fit` 作为 `sample_weight` 传入，`eval_weight=None`。
   - **成本感知 MLP 接线**（`src/indep_ai/cost_aware.py`）：
     - 在 20 天时间块 `chunk_i` 上，预测监督损失 `L_pred`（主头 + 4 个辅助头有效样本）均使用该样本对应的 `w_fit` 做加权平均（`sum(loss_i * w_i) / sum(w_i)`）；
     - 交易损失项 `λ_f f - λ_g g` 乘以该 20 天时间块内拟合样本的均值权重 `w_chunk_mean`（越近的交易块权重越高，与 `L_pred` 同量纲、同比例缩放）；
     - 开关为 `None` 时走完全不变的既有算式，逐位零回归。
   - **重要校验**：`fold_cache` 指纹必须纳入 `time_decay_half_life_days` 与 `fold.test_months / n_folds`（防止不同切分或衰减参数的缓存互串）。

### 4.2 Stage 2A：纯 CPU LightGBM 单变量三场对照（每场 9 种子，合计 ~1.2h CPU）

基准参照 = 已入库 21 折等权 `p23_lgbm_base_v2`（UTC 00 `1.248` / 6 时点中位 `1.183` / M1 `+1.736` → M3 `+0.741`）。三场严格只动 `folds` 里的更新频率与半衰期，其余超参、28 维输入、9 种子、执行规则与 `p23_lgbm_base_v2.yaml` 逐键相同：

| 运行 ID | `test_months` / `n_folds` | `time_decay_half_life_days` | 孤立验证的架构机制 |
| :--- | :---: | :---: | :--- |
| `p30_lgbm_m63_eq` | `1` / `63` | `null` | **纯更新频率效应**（90 天 → 30 天重训，零衰减） |
| `p30_lgbm_q21_hl540` | `3` / `21` | `540.0`（18 个月） | **纯指数时间衰减先验效应**（仍 90 天重训） |
| `p30_lgbm_m63_hl540` | `1` / `63` | `540.0`（18 个月） | **月度更新 + 18 个月指数衰减合体** |

### 4.3 Stage 2B：GPU 成本感知 9.6k MLP 适应架构验证（`--workers 3`，串行只跑 1 场！）

- **机械选型规则（事前锁死，写入 `reports/indep_ai/phase30_adapt/stage2a_select.json`）**：
  - 在 Stage 2A 三场 LGBM 中，按 **全 6 UTC 时点中位净夏普（0.08% 档，三组中位）** 机械选出最高者记为 `Adapt_mode ∈ {m63_eq, q21_hl540, m63_hl540}`（若 `m63_eq` 与 `m63_hl540` 差值 `< 0.01` 且均不劣于 `q21_hl540`，优先取更简洁的 `m63_eq`）。
- **只训练 1 场对应配置的成本感知 9.6k MLP**：`p30_mlp_adapt`（`= configs/indep_ai/p23_mlp_base_v2.yaml` 仅改运行名、`folds` 的 `test_months / n_folds / time_decay_half_life_days`；完全复用 28 维、9.6k 参数、`λ_f=0.30, λ_g=0.03`、6 相位训练与 `select_by_trade: true`、`fold_cache: true`；若为 63 折预计 `~5.4h`，若为 21 折预计 `~1.8h`）。
- **零重训跨家族融合与执行格**（同折日历 `p30_lgbm_<Adapt_mode>` + `p30_mlp_adapt` R1 50/50 融合）：
  - `p30_blend_adapt_r1`（裸融合，对照 `BL_28_R1` `1.552`）
  - `p30_adapt_reg_d`（叠加路径 D `0.5×` + `R0_DEF`，对照 `REGIME_D` `1.6438`）
  - 若 `K_EXEC30` 有 24H 格过线，另跑 `p30_adapt_exec_reg_d`（叠加 `Exec_best` + `R0_DEF`）。
- **物理行为优先验收 + 触发门禁 `K_ADAPT30`**（对照 `p23_blend_best_regime_d`）：
  1. **物理老化治本**：按原 21 个自然季度口径（M1 = 3/6/9/12 月、M2 = 4/7/10/1 月、M3 = 5/8/11/2 月）统计，**原季末 M3 夏普相对 `REGIME_D`（`1.200`）提升 ≥ `+0.15`（或 `M1 − M3` 老化落差收窄 ≥ `25%`）**，**且**五大历史反转拐点窗口累计收益之和严格高于 `REGIME_D`；
  2. **全 6 时点稳健性**：全 6 UTC 时点中位净夏普（0.08% 档）**严格高于 `REGIME_D`（`1.176`）**，且最差时点 ≥ `0.95`；
  3. **底线证伪闸门**：UTC 00 0.08% 档 ≥ `1.644`、0.15% 档 ≥ `1.46`、年化单边换手 ≤ `65.0×`、种子组极差 ≤ `0.25`、`|ρ|` vs `p23_ref_t3_dev` ≤ `0.15`。

---

## 5. Track 3：清偿 Debt-1 / Debt-2 前哨 — 体制内化 FiLM × 跨币种截面上下文 MLP（GPU ~2.0h）

### 5.1 第一性原理与精确网络结构（`src/indep_ai/models_film_ctx.py`，`model.kind: mlp_film_ctx`）

为彻底避免 Phase 28 的混杂教训，Track 3 实行**极致纯净的单变量对照**：固定 21 折、28 维输入、`strict_v2` 24H 隔离带、`cost_aware`（`λ_f=0.30, λ_g=0.03`）、6 相位训练与 `select_by_trade: true`，与 `p23_mlp_base_v2`（`9,637` 参数）**唯一改动**是在隐层加入零初始化的两项物理机制：

1. **5 维纯内生因果市场上下文向量 `c_t`**（零新增外部数据，仅从原始未标准化 `TABLE_FEATURES` 在同一决策时刻 `t` 的全部有效 Top-20 合约上即时计算）：
   - `mkt_ret_24h_mean` = 截面有效 `ret_24h` 均值
   - `mkt_ret_168h_mean` = 截面有效 `ret_168h` 均值
   - `mkt_vol_ratio` = 截面有效 `vol_24h` 均值 ÷ (`vol_168h` 均值 + `1e-8`)
   - `mkt_breadth_24h` = 截面有效 `ret_24h > 0` 的占比 `∈ [0, 1]`
   - `mkt_cs_disp_24h` = 截面有效 `ret_24h` 的总体标准差（`< 2` 币记 `0.0`）
   - 折内标准化：仅用 `fit` 段按每行计算 `(mean, std)` 对 5 维做 z-score 并截断 `±5.0`，NaN 置 `0.0`（严格因果、零未来泄漏）。
2. **网络结构 `MlpFilmCtx`（严格闭式参数量 = `10,501`）**：
   - `h1 = GELU(LayerNorm_1(Linear(28 → 96)(x)))`
   - **跨币种截面上下文残差（Debt-2）**：在同一决策时刻截面 `sections` 内算 `mu_s = section_mean(h1, sections)`，输出 `h1 = Dropout(h1 + tanh(cs_alpha) * (h1 - mu_s))`；`cs_alpha` 形状 `[96]`，**全零初始化**（+96 参数）。
   - `h2 = GELU(LayerNorm_2(Linear(96 → 64)(h1)))`
   - **FiLM 体制条件调制（Debt-1）**：`gamma, beta = Linear(5 → 128)(c_t).chunk(2, dim=-1)`，**权重与偏置全零初始化**（+768 参数）；输出 `h2 = Dropout((1.0 + 0.5 * tanh(gamma)) * h2 + 0.5 * tanh(beta))`（幅值有界 `[0.5×, 1.5×]` / `±0.5`，防早期梯度爆炸）。
   - **输出头**：与 `MlpMultitask` 完全相同的 5 个线性头（`Linear(64 → 1) × 5`）。
   - **构网铁律**：断言 `trainable_params(model) == 10501`；单测断言零初始化 + 同主干权重在 `eval` 模式下与 `MlpMultitask(x)` 输出逐元素误差 `< 1e-6`；单测断言同截面内行乱序与跨截面对齐不变性。
   - **物理诊断记录**（写入 `summary.json` 的 `film_ctx` 字段，纯观测）：每折测试段记录 `abs(tanh(cs_alpha))` 均值/最大值，以及 `gamma` / `beta` 在测试段按市场上下文（高波动突变 vs 低波动、V 反广度 > 0.7 vs < 0.3）的均值/标准差分化情况（按 `D02` 规范分别报告同截面与时序 std——注意 `c_t` 跨币共享，故同截面 std 恒为 `0`，报告时序 std 即可！）。

### 5.2 运行与零重训融合对照

- **1 场 GPU 训练**：`p30_mlp_film_ctx`（21 折 × 9 种子，`--workers 3`，预计 `~2.0h`）。
- **3 格零重训融合与对照**（与已有 21 折 `p23_lgbm_base_v2` 50/50 融合）：
  1. `p30_blend_film_raw`（**不加外挂 30 天 `R0_DEF`**，仅 50/50 融合，直接对照 `BL_28_R1` `1.552` — 检验内部 FiLM 能否原生替代外挂 30 天滞后体制！）
  2. `p30_blend_film_reg_d`（叠加路径 D `0.5×` + `R0_DEF`，对照 `REGIME_D` `1.6438`）
  3. `p30_blend_film_d_only`（叠加路径 D `0.5×` 但**关掉外挂 `R0_DEF`** — 干净剥离「路径 D」与「外挂 30 天 `R0_DEF`」！）
- **物理行为优先验收 + 触发门禁 `K_FILM30`**：
  1. **单模架构纯净胜出**：`p30_mlp_film_ctx` 自身在 **全 6 时点中位** 上严格高于 `p23_mlp_base_v2`（`1.191`）**或**在五大历史反转拐点累计收益上严格优于 `p23_mlp_base_v2`；
  2. **融合表现达标**（任一融合格 `p30_blend_film_reg_d` 或 `p30_blend_film_d_only` 满足）：UTC 00 0.08% ≥ `1.644` 且全 6 时点中位 ≥ `1.20`（严格高于 `REGIME_D` `1.176`）、0.15% ≥ `1.46`、换手 ≤ `60.0×`、种子组极差 ≤ `0.25`、`|ρ|` vs `p23_ref_t3_dev` ≤ `0.15`。

---

## 6. 全轮统一的物理行为体检口径（`RESEARCH_CHARTER_V3.md` 核心落点）

所有横向对比（Track 1 / 2 / 3 / 4）均须在 `compare_p30.py` 的报告首页与主体中输出以下 **四项架构物理体检表**：

1. **季度内老化斜率表（M1 / M2 / M3）**：对全部独立 AI 候选与对照，按自然月归组 `M1 ∈ {3, 6, 9, 12}`、`M2 ∈ {4, 7, 10, 1}`、`M3 ∈ {5, 8, 11, 2}`，报告 3 组均值日收益年化夏普、`M3 − M1` 老化落差与相对基线改善。
2. **五大历史反转拐点窗口表（精确锁死日期，两端含）**：
   - `TOP_69K`：`2021-11-10 ~ 2021-12-20`（69k 大顶转熊）
   - `CRASH_LUNA`：`2022-05-05 ~ 2022-06-18`（LUNA 崩盘）
   - `VSQ_2301`：`2023-01-01 ~ 2023-02-15`（后 FTX 暴力 V 型逼空）
   - `VSQ_2310`：`2023-10-15 ~ 2023-12-05`（熊末 ETF 突发 V 转）
   - `VSQ_2408`：`2024-08-05 ~ 2024-09-20`（日元平仓 V 反）
   同时报告每窗累计净收益（%）及 **五窗之和**（以及联合层五大历史回撤深度对比）。
3. **全 6 UTC 决策时点稳健性总表**：并列展示 `00 / 04 / 08 / 12 / 16 / 20`、`6 时点中位` 与 `最差时点`（强制执行 D03 新纪律）。
4. **内部表征分化与跨家族相关矩阵**：`mlp_film_ctx` 的 `cs_alpha` 与 `FiLM (gamma, beta)` 随市场状态（高波 vs 低波、高广度 vs 低广度）分化度，以及新模型与 `p23_lgbm_base_v2` / `p23_mlp_base_v2` / `REGIME_D` / `T3` 的日收益相关性。

---

## 7. Track 4：以新旗舰 `Q_v3` 为基准的条件双窗联合大考 `Q_v4` + 容量审计

- **参照基线升级为新旗舰 `Q_v3`**：
  - 近期 913 天：`p29_q3_barbell`（`2.4431` / `43.37%` / `-11.57%` / `0.15% 2.2354` / 触价 Maker `2.5170` / 最低保证金率 `37.63%` / 降杠杆 `3` 次）
  - 5 年 1,918 天：`p29_q3_best_5y`（`2.0910` / `+444.95%` / `-12.67%` / 早期 `1.5866` / 近期 `2.6025`）
- **条件触发规则（机械判定，不触发绝不补跑；全部 Classic `spot_collateral_ratio: 0.0`，全部保留 `Q_v3` 的规则杠铃开关 `cta_inverse_r_scale: true, oi_dvol_gate_min_pct: 0.33`）**：
  - `K_EXEC30` 过线（24H 组）→ 跑 `p30_q4_exec`（`Q_v3` + AI 腿开 `Exec_best`）
  - `K_ADAPT30` 过线 → 跑 `p30_q4_adapt`（`Q_v3` + AI 腿换 `Adapt_best`）
  - `K_FILM30` 过线 → 跑 `p30_q4_film`（`Q_v3` + AI 腿换 `Film_best`）
  - 若 `≥ 2` 条过线 → 跑 `p30_q4_combo`（把过线的最佳项叠加组合，若 `Adapt` 与 `Film` 同过线则仅组合 `Exec + 最高夏普 AI 预测`，不临时重训新组合模型！）
  - 对上述近期窗里 `0.08%` 中位净夏普最高的一场 `best_p30_q4`，补跑 `p30_q4_best_mk`（1H 触价 Maker）与 `p30_q4_best_5y`（5 年窗）；若 0 条触发，全部跳过不补跑，容量审计回落 `p29_q3_barbell`（`668,758 U`）。
- **`Q_v4` 五条晋级门禁（相对新旗舰 `Q_v3`）**：
  - ① 近期 0.08% 中位净夏普 `> 2.4431` 且年化 `≥ 43.37%`；
  - ② 近期最大回撤浅于 `-11.57%`（或卡玛提升 `≥ +0.25` 且最大回撤 `≤ 12.0%`）；
  - ③ 近期 0.15% 档 `≥ 2.2354` 且 1H 触价 Maker `≥ 2.5170`；
  - ④ 5 年全期 0.08% `≥ 2.0910` 且早期段 `≥ 1.537`（不退步超 `0.05`）且五大反转窗口合计优于 `Q_v3`；
  - ⑤ 最低保证金率 `≥ 35%`、降杠杆 `≤ 6` 次、游离 HEAD Gate 1 v4 干净通过且封存核验零越界。
  - **只描述、不触发盲测解封**。

---

## 8. 交付与验收硬底线

1. **Gate 1 v4**：在最终代码提交的游离 HEAD 干净检出上实际跑出 `outputs/_gate1/p30.json`（`0 failed / 0 error / 0 skipped`，必测范围追加 `tests/test_phase30_*.py`，Ruff 仅锁定区 `src/judge/` 既有 6 条 B905）。
2. **GFM 表格质量锁**：使用 `assert_gfm_tables` 对 Phase 30 所有新 `.md` 报告与触发文件逐表断言（杜绝未转义 `|ρ|` 和缺空行）。
3. **封存与零回归**：所有新 JSON 最晚日期 `≤ 2026-05-31`；关闭所有新开关时历史复现逐字节不变；全量测试（含历史复现）在最终报告提交的游离检出上跑通；推送 `feat/p30-arch-v3-adaptation-exec`（**不自动合并 `main`**），交研发团队验收。
