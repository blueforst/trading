# Phase 32 执行指令书（直接复制发送给 GLM）

你是本项目（`crypto_xs_quant`）的本地执行侧工程师。研发团队已完成 Phase 31B（`origin/feat/p31b-fast-fit-and-attrib-verify`，tip `e1779ee`，代码冻结 `3ae0211`）的正式验收并发布 **Phase 32（15 小时纯架构突破旗舰轮）**任务包：

- 规格书原件：`PHASE32_TASK_SPEC.md`（`v1.1-15h-arch-breakthrough`）
- 机器可读实验矩阵：`phase32_matrix.yaml`（`v1.1-15h-arch-breakthrough`）
- 遵循研究纲领：`docs/RESEARCH_CHARTER_V3.md`

请严格按以下 6 步一次性推进到底，遇规格书已明确锁定的口径直接执行、不要反问，所有实验严格零调参、只跑一次。

---

## 硬红线（全程不得违反）

1. **封存红线**：开发验证池右边界锁定 `2026-05-31 23:00:00 UTC`；`2026-06-01+` 盲测集、`2026-12-01+` 前瞻封存区与模拟盘账本**零字节读取**；全部新产出 JSON 断言右边界 `≤ 2026-05-31`。
2. **数据与特征红线**：严禁新增 Batch 4 外部数据源，严禁向 28 维手工表格继续拼单列特征。
3. **默认零回归红线**：代码默认 `TRADING_FAST_FIT=0` 保持不变；全部新开关默认关闭；严禁修改任何历史锁定测试（特别注意保留 `tests/test_phase23_orthogonal_alpha.py:438` 原样通过！）或既有历史报告；新 `TradingRules` 字段必须排在 `PHASE30_TRADING_KEYS` 之前且默认关闭时从折指纹剔除。
4. **时间保护红线**：总墙钟预算 **15.0 小时硬上限**；本轮全部 `cost_aware` 训练**显式启用 `TRADING_FAST_FIT=1`**（Phase 31B 已正式验收通过），但两个新架构启动全量 21 折前均须先过 1 折 `0 vs 1` 逐位对账，且 Track 3 须严格执行 2-epoch 3-fold 计时保护门（超 `6.5h` 自动切 Branch B 单相位 `trade_phases: [0]`）。
5. **独立推进原则**：Track 1 / Track 2 / Track 3 相互独立，任何一路未过线不改变另外两路基线；本轮收工推送 `feat/p32-arch-asym-seq-tranche`，**不自行把 `feat/p32-*` 合入 `main`**。

---

## Step 0：合入 Phase 31B、`PROGRESS.md` 归档与开分支（~0.4h CPU）

1. 核验 `origin/feat/p31b-fast-fit-and-attrib-verify` tip 恰为 `e1779ee`（代码冻结 `3ae0211`），以 `--no-ff` 合入 `main` 并推送 `origin/main`。
2. 将 `PROGRESS.md` 中 Phase 20 ~ 24 的历史收口段完整归档到 `docs/archive/PROGRESS_P20_P24.md`（保留一句索引链接），确保 `PROGRESS.md` 行数回落至 `< 1,000` 行。
3. 从新 `main` 切出 `feat/p32-arch-asym-seq-tranche`，将本三件套原样存入 `docs/PHASE32_TASK_SPEC.md`、`docs/phase32_matrix.yaml`、`docs/PHASE32_README_GLM_PROMPT.md`。
4. 创建 `docs/PHASE32_REGISTER.md`（完整记录规格书第 0.1 节的研发团队书面裁定与全部口径 `K32-1 ~ K32-12`），并在 `src/indep_ai/dsr.py` 的 `PHASES` 中追加 `("p32_", "阶段三十二")`。

---

## Step 1：Track 1 — 多批分时执行 × `REGIME_D` 与因果暴跌防线（~0.9h CPU，零 GPU）

### 1A · 多批分时组合账户兼容 `R0_DEF + resize_fraction`
1. 在 `src/indep_ai/backtester.py` 新增默认关闭开关 `trading.phase_budget_allow_regime_resize: bool = False`（置于 `PHASE30_TRADING_KEYS` 之前；默认 `False` 时保留既有 `phase_budget` 互斥报错，确保 `tests/test_phase23_orthogonal_alpha.py:438` 零改动通过）。
2. 在 `src/indep_ai/execution.py`（`run_budget` / `_budget_decision`）透传 `regime_scale` 至 `bt.map_targets(..., regime=regime)`，并对 `issued == bt.RESIZE` 且 `rules.resize_fraction is not None` 复用 `bt._adjust_order_weight`。
3. 先做两项前置验证：
   - 用冻结预测 `outputs/p23_blend_base_v2_r1` 恢复 `REGIME_D` 6 个单时点日收益并按同一 UTC 日界重对齐，输出 **6×6 两两相关矩阵、持仓重叠率与等权合成上限 `EW6`**；
   - 在真实 5Y 面板上运行 `p32_tranche1_check`（`phase_budget: [0]` + `R0_DEF` + `resize_fraction: 0.50` + `phase_budget_allow_regime_resize: true`），**强断言与 `REGIME_D` 逐字节完全一致**！
4. 运行 3 场正式 CPU 格（`reports/indep_ai/phase32_tranche/runs/<cell>/`）：`p32_tranche3_raw`（`[0,8,16]` 无 Regime/D 对照）、`p32_tranche3_regd`（`[0,8,16]` + `R0_DEF` + `D 0.50`）、`p32_tranche6_regd`（`[0,4,8,12,16,20]` + `R0_DEF` + `D 0.50`）。
5. 产出大小资金双口径审计：
   - 大资金：按「同合约同小时净成交名义 / 当日 30d ADV」汇总中位/P95/P99/最大值与内部轧差节省，对照 `REGIME_D`（同步把 `C0_6 − EW6` 差额拆解为内部轧差、费用、统一风控与顺延）；
   - 小资金：在 `p32_tranche3_regd` / `p32_tranche6_regd` 上测 `1,000 / 2,000 / 3,000 U` × `min_notional 5 / 10 U` 离散过滤器的拒单笔数占比、被拒名义占比、残仓小时与净夏普。
   - 按 `K_TRANCHE32` 判定并记录（本轮不移植进 `quad_pillar.py`）。

### 1B · 363 日暴跌后只读拆向诊断 + 纯因果新开仓控速
1. **先做只读拆向审计**：在 `REGIME_D` 全部 363 个因果触发日（`causal_btc_168h_ret < -0.05`，分列 152 V 日 vs 211 非 V 续跌日）上，将行为拆为 `OPEN_LONG / OPEN_SHORT / FLIP_NEW / CARRIED`，分别统计当日 24H、次 24H 与完整持仓段净贡献。
2. 在 `src/indep_ai/backtester.py`（及 `src/joint/quad_pillar.py` 的 `AiLeg`）新增默认关闭开关 `selloff_open_fraction: float | None = None` 与 `selloff_btc_7d_thresh: float = -0.05`，实现严格因果函数 `causal_btc_168h_returns(dense, btc_symbol)`（`i >= 169` 时取 `close[i-1]/close[i-169] - 1`，绝不读 `≥ i`）。仅当触发且 `label == OPEN`（`held == 0.0`）时缩放（`0.0` 则直接拦截并撤销顺延 `OPEN` 旧单），`CLOSE/FLIP/RESIZE` 与非触发日恒 100% 不变。
3. 运行 4 场完整 1,918 天 CPU 回放（`reports/indep_ai/phase32_selloff/runs/<cell>/`）：`p32_selloff_open50_raw`（在 `BL_28_R1` 上做 31B 苹果对苹果对账）、`p32_selloff_open50_regd`、`p32_selloff_open00_regd`、`p32_selloff_open50_mh`。
4. 输出 363 日命中/误触/放弃盈利账单与全 1,918 天配对净夏普差 90% CI，按 `K_SELLOFF32` 判定。

---

## Step 2：Track 2 — 多空解耦 + 路径/终点双挤空网络 `mlp_asym_ls`（~4.3h GPU，`TRADING_FAST_FIT=1`）

1. 新建 `src/indep_ai/models_asym_ls.py`（`model.kind: mlp_asym_ls`，登记至 `cost_aware.py` 与 `pipeline.py:fold_code_modules`）：
   - 结构：共享 `28→96` → 多头分支 `96→48→1`（$s_L$）与空头分支 `96→48` → `head_short`（$s_S$）+ `head_squeeze`（$z_{\text{sq}}$）；`concat(h_L, h_S)` 接 4 个与 `M0` 同目标的辅助头；构网强断言可训练参数量恰 **`13,015`**；
   - 方向主输出 $\hat{y}_{\text{dir}} = s_L - s_S$（训练期 `head_squeeze` 只做多任务监督、不反向篡改 $\hat{y}_{\text{dir}}$）；
   - 双挤空标签：`forward_mup_24h`（`max(high[t..t+23h]) / open[t] - 1.0`，与 `mdd_24h` 逐行同有效规则），$e_{\text{sq}} = \mathbf{1}[(y_{\text{res\_raw}} > 0.08) \lor (\text{mup}_{24h} > 0.12)]$，`pos_weight_fit = min(n_neg/max(n_pos,1), 10.0)` 仅在 `fit` 段估计；
   - 损失：非对称右尾主损失（$e_{\text{sq}}=1$ 且 $\hat{y}_{\text{dir}}.\text{detach}() < y_{\text{main}}$ 权重 `1.5`，余 `1.0`）+ `0.25 * aux_loss` + `0.25 * squeeze_bce` + `cost_aware`（`λ_f=0.30, λ_g=0.03, trade_phases=[0,4,8,12,16,20], select_by_trade=true, strict_v2`）；早停沿用无加权验证主头 Huber（`R1`）与并行交易检查点（`R2`）；
   - 落盘样本外 `pred` 与伴生 `squeeze_probs_<group>.parquet`，每折诊断记下拟合段因果常数 $\tau_{\text{fit},80}$ 与 $c_{\text{fit}}$。
2. **启动前对账**：折 10、种子 42、2 轮跑 `TRADING_FAST_FIT=0` vs `1`，强断言 `ALL IDENTICAL`。
3. 显式以 `TRADING_FAST_FIT=1` 运行完整 21 折 × 9 种子 `p32_mlp_asym_ls`（`configs/indep_ai/p32_mlp_asym_ls.yaml`）。
4. 纯 CPU 零重训评估 3 组单腿（`p32_mlp_asym_dir`、`p32_mlp_asym_sqgate`、`p32_mlp_asym_unif_short`）与 3 组 `50/50 LGBM + R0_DEF + D 0.50` 融合（全部锁定 `R1` 主评，`R2` 附表），产出挤空头 AUROC/校准/Lift、事件聚类最差 1% 空头段平均损失与 3 层 ADV 归因，按 `K_ASYM32` 判定。

---

## Step 3：Track 3 — 第三模型家族：成本感知滚动 4H 序列 TCN `tcn_ca` + 三家族集成（~4.8–5.5h GPU，`TRADING_FAST_FIT=1`）

1. 新建 `src/indep_ai/models_tcn_ca.py`（`model.kind: tcn_ca`，登记至 `cost_aware.py` 与 `pipeline.py:fold_code_modules`）：
   - `aggregate_4h_bars(seq)`：直接读取 `world.table.seq`（`[N, 6, 168]`，零改 `dataset.py`），聚合为 `[N, 6, 42]` 滚动因果 4H 柱（零 28 维手工表、全 6 时点 0 小时陈旧性），折内用 `fit` 段 `seq_statistics + standardize_seq` 标准化（`±5.0`）；
   - 网络：`Conv1d(6, 24, 1)` + 4 块因果扩张残差块（`C=24, k=3, dilations=(1,2,4,8), LayerNorm(24), GELU, Drop(0.20)`，RF = 61 柱 = 244h）+ `concat(h[:,:,-1], masked_mean)` → `Linear(48, 32) → LN(32) → GELU → Drop(0.20)` → `Linear(32, 5)`（主 24H + 同 `M0` 的 4 辅助头）；构网强断言参数量恰 **`16,365`**。
2. **启动前对账 + 2-Epoch 代表折计时保护门**：
   - 折 10、种子 42、2 轮跑 `TRADING_FAST_FIT=0` vs `1`，强断言 `ALL IDENTICAL`；
   - 折 0 / 10 / 20 × 种子 `42, 1042, 2042` × 2 轮（6 相位，`TRADING_FAST_FIT=1`）测算完整 21 折 × 9 种子预计墙钟 `T_proj_6ph`（记入 `PHASE32_REGISTER.md`）：
     - `T_proj_6ph ≤ 6.5h` → 按 **Branch A**（`trade_phases: [0,4,8,12,16,20]`）运行完整 `p32_tcn_ca`；
     - `T_proj_6ph > 6.5h` → 自动切换 **Branch B**（`trade_phases: [0]`，监督仍覆盖全 6 相位，评估仍完整出全 6 相位），严防突破 15h 上限！
3. 纯 CPU 架构正交性审计 + 固定等权三家族集成：
   - 4 单腿 18 格 Spearman 预测相关矩阵 + 复用 `src/alpha_lab/partial_corr.py` 算 **`p32_tcn_ca` 控制旧 LGBM+MLP 预测后的 18 格偏秩相关** + 最差 10% 同亏日重叠 + 31A 归因；
   - 运行 `p32_blend_lgbm_tcn_regd`、`p32_blend3_eq_raw`、`p32_blend3_eq_regd`（以及若 Track 2 单腿门通过则追加 `p32_blend3_asym_regd`），按 `K_BLEND3_32` 判定。

---

## Step 4 & Step 5：条件 `Q_v4`、综合报告、DSR 与 Gate 1 v4 收口（~3.0h CPU）

1. **条件触发 `Q_v4`**：仅当 `K_SELLOFF32 / K_ASYM32 / K_BLEND3_32` 至少有一轨通过时，在 `Q_v3` 哑铃底座上跑双窗 `Q_v4`（最多 2 组：913d Classic + 1H Touch Maker + 5Y 1,918d + `capacity_audit`），严格按 5 道联合门槛判定；若 0 轨过线则明确结论「`Q_v3` 卫冕」。
2. **综合报告 `scripts/compare_phase32.py` → `reports/joint/phase32_arch_breakthrough/comparison.{md,json}`**：
   - 首页严格为一页决策摘要（逐轨回答机制与排除替代解释、年份/时点/分层/敞口依赖、90% CI 与最差代价、去留建议 4 个问题）；
   - 附齐：全轨门控总表、**逐年（2021~2026）+ 留一年法（LOYO）表**、纲领 v3.0 四大物理行为表、Track 1A 大小资金与 `EW6` 拆解表、Track 2 四格消融与事件聚类尾损表、Track 3 正交性/偏秩相关/同亏日表、`TRADING_FAST_FIT=1` 运行时与对账表。
3. **单测、DSR、Gate 1 v4 与推送**：
   - 编写并通过 `tests/test_phase32_arch.py`（覆盖全部不变式与因果扰动零泄露）；
   - 运行 `uv run python scripts/audit_dsr.py` 更新 DSR 历史体检；
   - 断言全部 Phase 32 JSON 右边界 `≤ 2026-05-31`、零改动锁定测试与历史报告；
   - 在临时 **detached-HEAD worktree** 上跑 `uv run pytest -q -m "not slow"`（强要求 `0 failed / 0 skipped`），再跑全量 `uv run pytest -q`；
   - 更新 `docs/PHASE32_REGISTER.md`、`docs/PHASE32_SUMMARY.md`、`AGENTS.md`、`PROGRESS.md`（确认 `< 1,000` 行）、`configs/README.md`，推送 `feat/p32-arch-asym-seq-tranche` 至 `origin` 并汇报完整收口摘要。
