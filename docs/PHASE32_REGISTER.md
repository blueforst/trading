# Phase 32 事前登记：纯架构突破旗舰轮（多批分时与暴跌防线 × 多空解耦与挤空风控 × 原始序列 TCN 第三家族）

> 原件：`docs/PHASE32_TASK_SPEC.md`（`v1.1-15h-arch-breakthrough`）、`docs/phase32_matrix.yaml`、`docs/PHASE32_README_GLM_PROMPT.md`；研究纲领 `docs/RESEARCH_CHARTER_V3.md`。
> 本登记在开工前落盘；开工后只在文末「追加记录」追加，上文不改。

## 0. 研发团队的书面裁定、预算与执行事实

### 0.1 对 Phase 31B（`e1779ee` / `3ae0211`）的正式书面裁定（规格书第 0.1 节，照录）

1. **工程线（`TRADING_FAST_FIT=1`）正式验收通过并获准用于 Phase 32+**：
   - 真机 RTX 3060 3-worker AB/BA 4 对配对中位加权提速：**MLP `1.695×`**（折 20 `81.7s → 43.2s`）、**FiLM `1.646×`**（折 20 `84.3s → 47.6s`），远超 `1.50×` 挑战线，显存零增加（`121 / 271 MB`），72/72 项逐字节完全一致（`ALL IDENTICAL`）。
   - **裁定**：代码默认值保持 `TRADING_FAST_FIT=0` 不变（保障历史测试零回归）；**正式批准 Phase 32 及后续所有 `cost_aware` 训练任务显式以 `TRADING_FAST_FIT=1` 执行**，但每个新引入的模型架构（本轮 `mlp_asym_ls`、`tcn_ca`）在全量 21 折启动前必须完成一次 1 折（折 10、种子 42、2 轮）`0 vs 1` 逐位指纹对账。
2. **归因线（18 格偏秩相关主审 + 3 项附录探针）正式裁定**：
   - `xlag_corr_btc_168h` 近期 18 格偏秩相关中位数塌缩至 `+0.0001`（仅 `9/18` 为正、`1/3` 组达标），证实为近期低波大市值代理，**不列入 Phase 32 单变量架构候选**；3 项附录探针（`xlag_btc_beta_resid_24h` / `path_lower_wick_24h` / `oi_price_div_24h`）近期全数翻负或归零。
   - **裁定**：**永久终结向 28 维手工表格继续拼单列特征的路线**。
3. **V 型反转日与暴跌后状态发现（`worst_days.md` + 363 日全集复核）正式立项**：
   - 在 152 个 V 型反转日（`前 7 日 BTC < −5%` 且当日 Top-20 上涨占比 `≥ 75%`）中，`BL_28_R1` 存量多仓合计 `+5,081 ~ +5,480 bps`、存量空仓合计 `+1,543 ~ +2,579 bps`，唯独**决策前空仓的新开仓位剧烈失血 `-4,464 ~ -5,072 bps`**（按初始净值）；同时在全部 363 个因果可判定的 `前 7 日 BTC < −5%` 日子里，`REGIME_D` 整体日均净收益仅 `+1.24 bps`，其中非 V 型续跌的 211 天日均 **`−5.12 bps`**！
   - **裁定**：Track 1B 先对 `REGIME_D` 在这 363 天上做**只读拆向诊断**（首次开多 / 首次开空 / 反手新腿 / 存量持仓，追踪当日、次 24H 与完整持仓段），再用纯因果条件控速（`btc_168h_ret < -0.05`）做完整 1,918 天回放，**严格以全样本配对净夏普差与命中/误触/放弃盈利账单判定**，不拿事后 152 天作胜负依据。
4. **文档维护项**：`PROGRESS.md` 当前 `1,059` 行（超 `1,000` 行软上限），Step 0 归档 Phase 20 ~ 24 收口段至 `docs/archive/PROGRESS_P20_P24.md`。

### 0.2 硬红线（规格书开头与 README，照录）

- 盲测集（`2026-06-01 00:00:00 UTC` 起）与前瞻封存区（`2026-12-01 00:00:00 UTC` 起）**100% 绝对封存，零字节读取**；所有 Phase 32 产出 JSON 断言右边界 `≤ 2026-05-31`；不读取模拟盘账本；
- **严禁新增任何外部数据源（Batch 4 永久关闭）**；**严禁向 28 维表格特征手工拼接新列**；
- **严禁修改任何历史锁定测试或既有默认关闭开关的默认行为**；全部新开关默认关闭（全关时 Phase 9 ~ 31B 已入库结果与折缓存指纹逐字节复现）；
- 每场正式实验只跑一次、**零调参**；探索性诊断与确认性实验严格分离；
- 代码默认 `TRADING_FAST_FIT=0` 保持不变；全部新开关默认关闭；新 `TradingRules` 字段必须排在 `PHASE30_TRADING_KEYS` 之前且默认关闭时从折指纹剔除（`tests/test_phase23_orthogonal_alpha.py:438` 原样通过）；
- 总墙钟预算 **15.0 小时硬上限**（起点 `2026-12-30 02:31 +0800`，即 **`17:31 +0800`** 前收口）；本轮全部 `cost_aware` 训练显式启用 `TRADING_FAST_FIT=1`；
- 三条研究路线相互独立：任何一路未过线不改变另外两路基线；收工推送 `feat/p32-arch-asym-seq-tranche`，**不自行合入 `main`**。

### 0.3 现役冠军与固定基线（规格书第 1 节；只读引用、不重算）

| 对象 | run_id | 口径 | 数值 |
|:---|:---|:---|:---|
| 联合账户 · 近期 913 天 | `p29_q3_barbell` | Classic 0.08% 中位净夏普 / 年化 / MDD / Calmar / 0.15% | 2.4431 / 43.37% / −11.57% / 3.747 / 2.2354 |
| 联合账户 · 触价 Maker | `p29_q3_best_mk` | 1H 触价 Maker 0.08% | 2.5170 |
| 联合账户 · 全 5 年 1,918 天 | `p29_q3_best_5y` | Classic 0.08% 中位 / 年化 / 累计 / MDD / 早期 / 近期 | 2.0910 / 38.08% / +444.95% / −12.67% / 1.5866 / 2.6025 |
| AI 线主参照 `BL_28_R1` | `p23_blend_base_v2_r1` | UTC 00 0.08% / 0.15% / MDD / 空头净利润占比 | 1.5524 / 1.2957 / −12.41% / 85.7% |
| AI 线主参照 `REGIME_D` | `p23_blend_best_regime_d` | UTC 00 0.08% / 0.15% / MDD / 空头占比；六单时点中位 / 最差；M1/M2/M3 | 1.6438 / 1.4618 / −12.60% / 75.4%；1.176 / 0.959；2.376 / 1.503 / 1.200 |
| 慢周期融合 `MH_7030` | `p28_mh_24_168_7030` | UTC 00 0.08% / 0.15%；六单时点中位 / 最差 | 1.7081 / 1.5317；1.295 / 1.013 |
| 单腿 LGBM | `p23_lgbm_base_v2` | UTC 00 0.08%；六单时点中位 | 1.2479；1.183 |
| 单腿 MLP | `p23_mlp_base_v2` | UTC 00 0.08% / 0.15%；六单时点中位 / 最差；种子极差 | 1.2441 / 0.9632；1.190 / 0.871；0.099 |
| 纯规则相关性参照 | `p23_ref_t3_dev` | — | — |

进入 Phase 32 的 DSR 试验池基线：`122` 场、`n_raw = 366`、`N_eff = 3.1054`。

### 0.4 Step 0 的执行事实（2026-12-30）

- **本机状态**：`ListSessions` 里另外三个会话（阶段二十九、三十、三十一-B）都空闲；开工时没有 python 进程、没有遗留计划任务；工作树干净，`HEAD = e1779ee`。
- **合并**：远端 `origin/feat/p31b-fast-fit-and-attrib-verify` tip 核验为 `e1779ee`（代码冻结 `3ae0211`）；在干净 `main`（`2857ea3`）上 `--no-ff` 合入，合并提交 `091bdd9`，合并后断言 `HEAD^{tree}` 与 `e1779ee^{tree}` 相同；`origin/main` 推送为 `091bdd9`。
- **归档**：`PROGRESS.md` 的阶段二十四 ~ 阶段二十收口段（含阶段二十二-FIX 三轮、二十二-A 与 2026-12-21 的 DSR 评估接入记录；原第 319 ~ 618 行，300 行、10 节）逐字迁入 `docs/archive/PROGRESS_P20_P24.md`，原位置留一节索引；`PROGRESS.md` 1,059 → 763 行；迁移前后脚本核对「归档正文 = 原块、剩余 = 原文件去掉该块再加 4 行索引」逐行相等（内容零丢失）。
- **分支与原件**：从 `091bdd9` 切出 `feat/p32-arch-asym-seq-tranche`；三件套原样存入 `docs/PHASE32_TASK_SPEC.md`、`docs/phase32_matrix.yaml`、`docs/PHASE32_README_GLM_PROMPT.md`；`src/indep_ai/dsr.py` 的 `PHASES` 追加 `("p32_", "阶段三十二")`。

## 1. 事前登记门槛（规格书第 3 ~ 6 节与矩阵，照录）

- **`K_TRANCHE32`**（`p32_tranche3_regd` 或 `p32_tranche6_regd`；判定 Phase 33 是否值得把多批引擎移植进 `quad_pillar.py`）：共享账户 0.08% 净夏普 `≥ 1.50`、0.15% `≥ 1.30`、MDD `≥ −0.130`、三组种子极差 `≤ 0.12`，**且**同合约同小时 P95 参与率相对 `REGIME_D` 下降 `≥ 40%`，**且** 3,000 U / min_notional 10 U 下被拒名义占比 `< 10%`。
- **`K_SELLOFF32`**（`p32_selloff_open50_regd` / `p32_selloff_open00_regd` 对 `REGIME_D`）：六单时点中位 `> 1.206`、UTC 00 0.08% `≥ 1.6238`、0.15% `≥ 1.4418`；日线 MDD 改善**或**五大反转窗合计净收益改善 `≥ +0.02`；363 个可触发日累计净贡献改善，且 BTC `> +2.5%` 大涨日累计净利损失 `≤ 5%`。
- **`K_ASYM32`**：单腿（`dir` 或 `sqgate`）六单时点中位 `> 1.190` **或** UTC 00 0.08% `> 1.2441`，种子极差 `≤ 0.25`；选 `sqgate` 还须 OOS AUROC `> 0.55` **且**在 0.08% 净夏普或最差 1% 空头段平均损失上严格优于 `CTRL`（否则记「风险头无独立价值」）；对应融合：UTC 00 0.08% `≥ 1.6738`、六单时点中位 `≥ 1.206`、最差时点 `≥ 0.959`、0.15% `≥ 1.4618`、与 `T3_ASVOL` 日收益 `|ρ| ≤ 0.25`。
- **`K_BLEND3_32`**：`p32_tcn_ca (R1)` 单腿 UTC 00 0.08% `≥ 0.90`、六单时点中位 `≥ 0.85`、与 `p23_mlp_base_v2` 18 格预测相关中位 `|ρ| < 0.78`、控制旧 LGBM+MLP 预测后的全窗 18 格偏秩相关中位数 `> 0`（至少 `12/18` 格为正）；三家族融合（`R0_DEF + D 0.50`）：UTC 00 0.08% `≥ 1.6738`、六单时点中位 `≥ 1.226`、最差时点 `≥ 0.989`、0.15% `≥ 1.4618`、与 `T3_ASVOL` `|ρ| ≤ 0.25`。
- **`Q_v4` 五道联合门槛**（对 `Q_v3`）：① 近期 913d 0.08% 中位 `≥ 2.4931` **或** 5 年 `≥ 2.1410`，另一窗回撤 `≤ 0.02`；② 近期 0.15% `≥ 2.2354` 且 1H 触价 Maker `≥ 2.5170`；③ 近期 MDD `≥ −0.120` 且 5 年 MDD `≥ −0.130`；④ 最低保证金率中位 `≥ 35%`、降杠杆 `≤ 3`；⑤ 容量 `≥ $600,000` 且两窗 10 日循环区块 10,000 次配对 Bootstrap（种子 `20261215`）90% CI 下界不显著为负。触发条件：`K_SELLOFF32 / K_ASYM32 / K_BLEND3_32` 至少一轨通过；最多 2 组；0 轨过线则「`Q_v3` 卫冕」。

## 2. 工程口径（K32-1 ~ K32-12）

- **K32-1（TradingRules 字段位置与指纹零回归）**：`phase_budget_allow_regime_resize: bool = False`、`selloff_open_fraction: float | None = None`、`selloff_btc_7d_thresh: float = -0.05` 三个字段插在 `resize_reduce_fraction`（`PHASE30_TRADING_KEYS` 的首键）之前；`src/indep_ai/pipeline.py` 的 `world_fingerprint` 在三者取默认值时剔除、`strip_phase13_keys` 在配置未声明时剔除；`configs` 快照与 config line 只在声明 / 打开时出现。
- **K32-2（Track 1A 执行链路）**：`phase_budget_allow_regime_resize == False` 时 `backtester.py` 对 `phase_budget` 与 `regime_scale_mode` / `resize_fraction` 的两条 `ValueError` 逐字保留；`True` 时要求 `phase_budget` 已给出，放行两者进入 `ex.run_budget`。`run_backtest` 分发时透传 `regime_scale`；`execution.py:run_budget` 接受可选参数 `regime_scale`（None 时逐位不变）并校验与时间轴一致；`_budget_decision` 里 (a) `bt.map_targets(..., regime=...)`，(b) `issued == RESIZE` 且 `rules.resize_fraction is not None` 时复用 `bt._adjust_order_weight`（`CLOSE/FLIP` 保持 1.0）。退化不变式：`phase_budget=(0,) + allow=True + R0_DEF + resize 0.50` 与 `REGIME_D` 逐字节一致（`p32_tranche1_check`）。
- **K32-3（Track 1B 执行语义）**：`selloff_open_fraction` 缺省 None；打开时须落在 `[0, 1]`、要求 phase10、与 `open_fraction` / `phase_budget` 互斥；`selloff_btc_7d_thresh` 只在开关打开时允许非默认值且须 `< 0`。`causal_btc_168h_returns(dense, btc_symbol)`：`i >= 169` 时 `close[btc, i−1] / close[btc, i−169] − 1`（两者有效且分母 `> 0`，否则 NaN；只读 `≤ i−1`）。触发 = `isfinite(r) and r < thresh`；只对状态机 `OPEN` 且 `held == 0.0` 且 `weight != 0.0` 的新开生效：比例 `0.0` → 拦截（保持空仓、撤销顺延 `OPEN` 旧单，记 `n_selloff_open_blocked` 与 `n_selloff_open_scaled`）；`0 < f < 1` → 经 `_adjust_order_weight(..., selloff_active=)` 乘比例（`_decision_plan` 同一口径），记 `n_selloff_open_scaled`。`CLOSE / EXIT / EXIT_FLIP / REVERSE / RESIZE / EXIT_POOL` 恒 1.0；非触发日逐位不变；开关关闭时 `counts` 不新增任何键。`src/joint/quad_pillar.py` 的 `AiLeg` 同步支持。
- **K32-4（`mlp_asym_ls` 结构）**：`d=28, h1=96, hb=48, n_aux=4, dropout=0.20`；共享层 → 多头分支 `96→48→head_long`；空头分支 `96→48→head_short + head_squeeze`；`concat(h_L, h_S)` 接 `aux_heads: Linear(96, 4)`；`ŷ_dir = s_L − s_S`；构网后强断言可训练参数量恰 **13,015**；`fold_code_modules` 返回 `("models_asym_ls.py", "models_mlp.py", "dataset.py", "universe.py")`。
- **K32-5（标签、损失与门控）**：`mup_24h = max(high[t..t+23h]) / open[t] − 1`（全部 24 根有效且 `open[t] > 0`，否则 NaN，与 `mdd_24h` 同有效规则）；`e_sq = 1[(y_res_raw > 0.08) or (mup_24h > 0.12)]`，只在两者都有限的样本上计入 BCE；`pos_weight_fit = min(n_neg_fit / max(n_pos_fit, 1), 10)`。`w_asym = 1 + 0.5 · e_sq · 1[ŷ_dir.detach() < y_main]`；`L = mean(w_asym · SmoothL1) + 0.25 · aux + 0.25 · BCEWithLogits(z_sq, e_sq, pos_weight)` + cost_aware（`λ_f = 0.30, λ_g = 0.03, chunk 20 日, trade_phases [0,4,8,12,16,20], select_by_trade, strict_v2`）；早停 = 无加权验证主头 SmoothL1（`R1`）与并行交易检查点（`R2`）。落盘 `predictions_<组>.parquet` 与 `squeeze_probs_<组>.parquet`（组内种子等权平均）；逐折登记 `τ_fit,80 = Quantile_0.80(p_sq | fit)` 与 `c_fit = mean_{fit, ŷ<0}(1 − 0.75 · max(p_sq − τ, 0) / max(1 − τ, 1e-6))`。`M3`：`ŷ_M3 = ŷ + ReLU(−ŷ) · 0.75 · max(p_sq − τ, 0) / max(1 − τ, 1e-6)`；`CTRL`：`ŷ ≥ 0` 不变、`ŷ < 0` 乘 `c_fit`。两者只用本折拟合段常数、零重训。
- **K32-6（`tcn_ca` 结构）**：`aggregate_4h_bars(seq [N, 6, 168]) → [N, 6, 42]`（`cnt = valid_mask.sum(-1)`，`valid_4h = cnt ≥ 2`，`denom = max(cnt, 1)`；通道 0 `clip(Σ r·m, ±0.50)`；通道 1 ~ 3 有效小时均值；通道 4 `clip(Σ f·m, ±0.02)`；通道 5 = `valid_4h`；`valid_4h == 0` 的槽位通道 0 ~ 4 置 0）；折内 `dataset.seq_statistics(seq_4h, fit)` + `dataset.standardize_seq`（`±5.0`，无效槽 0）；网络 `Conv1d(6, 24, 1)` + 4 个因果扩张残差块（`C=24, k=3, dilations 1/2/4/8, LayerNorm(24), GELU, Dropout 0.20`）+ `concat(h[:, :, −1], masked_mean) → Linear(48, 32) → LN(32) → GELU → Dropout(0.20) → Linear(32, 5)`；构网后强断言参数量恰 **16,365**；`fold_code_modules` 返回 `("models_tcn_ca.py", "models_tcn.py", "models_mlp.py", "dataset.py", "universe.py")`；不接入任何 28 维表格列。
- **K32-7（启动前对账与计时保护门）**：两个新架构各做一次折 10 / 种子 42 / 2 轮的 `TRADING_FAST_FIT=0 vs 1` 逐位指纹对账（`ALL IDENTICAL` 才放行）；`tcn_ca` 另做折 0 / 10 / 20 × 种子 42 / 1042 / 2042 × 2 轮（6 相位、`TRADING_FAST_FIT=1`、机器空闲）计时，按早 / 中 / 晚折权重与平均 14 轮推算 `T_proj_6ph` 记入本登记；`≤ 6.5h` 走 Branch A，否则 Branch B（`trade_phases: [0]`，监督仍覆盖全 6 相位、评估完整出全 6 相位）。
- **K32-8（条件触发）**：`Q_v4` 只在至少一轨过线时启动，挂在 `Q_v3` 哑铃底座（`oi_dvol_gate_min_pct 0.33 / cta_inverse_r_scale / margin_guard_mode: all_perp_deleverage`），最多 2 组（913d Classic + 1H Touch Maker + 5Y + `capacity_audit`）。
- **K32-9（执行侧 · 两条 GPU 训练并行）**：两条 GPU 路线相互独立、没有数值依赖（Track 3 的条件格 `p32_blend3_asym_regd` 只是训练完成后的零重训派生格）。为守住 15 小时硬上限，两条正式训练（各 `--workers 3`）在两次逐位对账与空闲机器上的计时门之后**同时启动**；单进程逐位确定性不依赖机器负载，结果与串行启动相同。训练期间只做 CPU 的 Track 1 回放与只读审计，不再做任何计时测量。
- **K32-10（派生格的口径）**：`p32_mlp_asym_dir / _sqgate / _unif_short` 是对已落盘 `p32_mlp_asym_ls` 组级预测的**预测层零重训变换**（逐折常数来自该场入库的逐折登记），单腿评估规则 = `p23_mlp_base_v2` 的规则（A 路径、db03、统一 P0 执行基线）；融合格 = `bld.blend_group` 的截面 Z-score 50 / 50（`p23_lgbm_base_v2` 为另一侧）+ `R0_DEF + D 0.50`；`R1` 主评、`R2`（`predictions_alt_<组>.parquet`）只进附表。多批格与暴跌防线格同 rule set：`p23_blend_base_v2_r1.yaml`（`BL_28_R1`）或 `p23_blend_best_regime_d` 格的规则来源。
- **K32-11（DSR 入口名）**：矩阵写的 `scripts/audit_dsr.py` 在仓库里不存在，实际入口是 `scripts/audit_dsr_history.py`（`reports/indep_ai/dsr_audit/summary.{md,json}`），按它执行。
- **K32-12（Gate 1 v4 记录）**：复用阶段二十二-FIX 的记录器（`scripts/compare_phase32.py --record-tests outputs/_gate1/p32.json -- -m "not historical" -n 3 --dist loadgroup -q`，必测范围 = 阶段三十一-B 的范围 + `tests/test_phase32_arch.py`），在游离 HEAD 的干净检出上跑；规格书的 `uv run pytest -q -m "not slow"`（0 failed / 0 skipped）与全量 `uv run pytest -q` 另在同一个游离检出上各跑一次，三个数字都如实汇报。

## 3. 预算表（规格书第 0.2 节，照录）

| 轨 | 内容 | 资源 | 预计耗时 |
|:---|:---|:---|:---:|
| Step 0 | 合入 P31B + `PROGRESS.md` 归档 + 登记本与 DSR 前缀 | CPU | ~0.4h |
| Track 1A | 多批分时组合账户 × `REGIME_D` 全规则兼容 | CPU | ~0.5h |
| Track 1B | 363 日暴跌后只读拆向诊断 + 纯因果新开仓控速 | CPU | ~0.4h |
| Track 2 | 多空解耦 + 路径/终点双挤空头 `mlp_asym_ls` + 3 组零混淆 CPU 消融 | GPU #1 | ~4.3h |
| Track 3 | 成本感知滚动 4H 因果序列 TCN `tcn_ca` + 固定等权三家族集成 | GPU #2 | ~4.8–5.5h（超 6.5h 自动降级 ~2.8h） |
| Track 4 & Step 5 | 条件 `Q_v4` + 逐年 / LOYO + 一页决策 + DSR + Gate 1 v4 + 全量单测 | CPU | ~3.0h |

## 追加记录

### 追加 1（2026-12-30 02:31 ~ 03:35，H+0 ~ H+1.07）——代码底座入库、两次逐位对账、计时保护门与 Track 1A 退化核对

- **代码底座**（提交 `e29d152`，Step 0 的 `4fab41b` 之后）：`backtester.py` 的三个默认关闭键、`causal_btc_168h_returns`、暴跌防线、`run_backtest / replay` 透传；`execution.py` 的多批组合账户兼容 Regime 与 `resize_fraction`；`models_asym_ls.py`（恰 13,015 参数）、`models_tcn_ca.py`（恰 16,365 参数）；`cost_aware.py` 两个新架构的时间块成本感知路径；`pipeline.py` 的登记与挤空概率流水线；两份配置；模块集合锁同步。本追加之后新写的 `cells.py` 阶段三十二节（`Cell32 / P32Worlds / p32_run_cell / p32_write_cell`）与入口 `scripts/run_phase32_cells.py` 不在折指纹计入的模块里。
- **K32-7 逐位对账**（折 10 / 种子 42 / 2 轮，`TRADING_FAST_FIT=0` 对 `=1`，真实开发面板，单进程；指纹 = 样本行 / 测试预测 / 并行检查点预测 / 梯度诊断 / 权重 / 挤空概率）：`p32_mlp_asym_ls` B 46.9 秒对 C 29.9 秒、`p32_tcn_ca` B 57.4 秒对 C 40.4 秒，六项指纹**全部逐位相同（`ALL IDENTICAL`）**，放行。
- **K32-7 计时保护门**（`p32_tcn_ca`，6 相位、`TRADING_FAST_FIT=1`、机器空闲、`--workers 3` 同构的 3 个进程各跑折 0 / 10 / 20、种子 42 / 1042 / 2042、2 轮）：折 0 / 10 / 20 每 2 轮 13.4 / 333.4 / 701.5 秒（三种子均值；单进程单折对照：折 10 每 2 轮 40.4 秒——三进程同时占用 6 GB 显存时 5,810 / 6,144 MiB、GPU 利用率 72%，每轮慢 8.5 倍）。按早 / 中 / 晚折权重 0.1519 / 0.3407 / 0.5075 与平均 14 轮推算：`T_proj_6ph = 189 × 471.6 秒 × 7 ÷ 3 = 57.8h ≫ 6.5h` → **Branch B**（`trade_phases: [0]`；监督仍覆盖全 6 相位、评估完整出全 6 相位表）。计划里的第二遍「预热后测量」没有跑：结论对它不敏感，显存交还给正式训练。Branch B 的单进程单折对照：折 10 每 2 轮 16.0 秒（峰值显存 1,100 MiB）。
- **K32-9 的偏离（串行而非同时启动）**：K32-9 的前提是两条训练可以同时占住显卡；计时门实测 3 个 `tcn_ca` 进程就占 5,810 MiB / 6,144 MiB，阶段三十 MLP 三进程 4.1 ~ 4.3 GB，两条同时启动在 6 GB 显存上不可行（驱动会把显存换页到系统内存，计时门已经显示这种状态下每轮慢 8.5 倍）。按阶段三十的「GPU 串行纪律」改为**串行**：先 `p32_tcn_ca`（Branch B），落盘后立即启动 `p32_mlp_asym_ls`；两条各 `--workers 3`、`TRADING_FAST_FIT=1`。数值上串行与同时启动相同（逐位确定性不依赖负载），只是墙钟次序不同。
- **Track 1A 退化核对**（`p32_tranche1_check`：`phase_budget: [0]` + `phase_budget_allow_regime_resize: true` + `R0_DEF` + `resize_fraction: 0.50`，真实开发面板）：对已入库 `REGIME_D`（`p23_blend_best_regime_d`）三个集成组 5 档成本的全部汇总键 0 项差异，基准档逐笔成交 5,774 / 6,109 / 6,214 笔与逐小时账本全部逐位相同（`reports/indep_ai/phase32_tranche/tranche1_check.json`，`IDENTICAL`）；跨组中位净夏普 1.6438 与登记的固定基线一致。
- **启动**：`p32_tcn_ca` 于 2026-12-30 03:34（H+1.05）以 `TRADING_FAST_FIT=1 … --workers 3` 启动（无包装、无串联检查，日志 `E:/E_workspace/_scratch/p32/logs/train_tcn_ca.log`）；`p32_mlp_asym_ls` 在它落盘后启动。

### 追加 2（2026-12-30 03:35 ~ 04:45，H+1.07 ~ H+2.23）——Track 1A / 1B 的 20 个格全部落盘、两道门槛都不过线；`p32_tcn_ca` 的启动时间勘误与一处训练中途的源码修正

- **勘误（追加 1 的启动时间）**：`p32_tcn_ca` 的实际启动时间是 2026-12-30 **03:32**（H+1.02），不是 03:34。配置是 Branch B（`model.params.cost_aware.trade_phases: [0]`），`TRADING_FAST_FIT=1`、`--workers 3`；3 个子进程各跑 3 个种子 × 21 折 = 63 次拟合。
- **训练中途的一处源码修正（如实登记）**：`src/indep_ai/backtester.py` 的 `causal_btc_168h_returns` 在 03:4x 修了一处切片长度（`close[: n - reach]` 与 `valid[: n - reach]`，原写法与 `[t − 168h, t)` 窗口的长度差 1，会在数组广播上报错）。这个函数只在 `trading.selloff_open_fraction` 打开时被 `run_backtest` / `replay` 调用，`p32_tcn_ca` 与 `p32_mlp_asym_ls` 都关闭暴跌防线，训练数值与它无关；但 `backtester.py` 的源码在折缓存指纹里，`p32_tcn_ca` 的 3 个子进程在启动时已经按修正前的源码算好指纹——本场写下的 189 个按折完成标记在日后重跑同一配置时会按设计整体退役到 `stale/`（不续用、从头重算），`p32_mlp_asym_ls` 与之后的全部格都是修正后的源码。逐位对账（K32-7）与退化核对（`p32_tranche1_check`）都不经过这个函数，结论不变。`tests/test_phase32_arch.py` 锁定了修正后的算式与因果性。
- **Track 1A · 多批分时（`reports/indep_ai/phase32_tranche/runs/`，16 个格）**。跨组中位（0.08% / 0.15% 档净夏普、日线 MDD、种子组极差、年化单边换手）：

  | 格 | 净夏普 0.08% | 净夏普 0.15% | MDD | 种子组极差 | 换手 | 同合约同小时净额 P95 参与率（相对 `REGIME_D` 降幅） |
  |:---|---:|---:|---:|---:|---:|---:|
  | `REGIME_D`（参照，A 路径） | 1.6438 | 1.4624 | −12.60% | 0.182 | 55.7× | 4.97e-05（—） |
  | `p32_tranche3_raw`（3 批、无 Regime） | 1.1834 | 0.9805 | −13.14% | 0.168 | 58.5× | 1.86e-05（降幅 62.5%） |
  | `p32_tranche3_regd`（3 批 + Regime + 半仓） | 1.2670 | 1.0652 | −11.97% | 0.058 | 49.9× | 1.66e-05（降幅 66.6%） |
  | `p32_tranche6_regd`（6 批 + Regime + 半仓） | 1.3438 | 1.1388 | −11.72% | 0.035 | 51.2× | 8.59e-06（降幅 82.7%） |

  **`K_TRANCHE32` 不过线（0 / 2）**：两个候选各过 4 / 6——0.08% ≥ 1.50（1.2670 / 1.3438 ✗）、0.15% ≥ 1.30（1.0652 / 1.1388 ✗）两项不过，MDD ≥ −0.130、极差 ≤ 0.12、P95 降幅 ≥ 40%、3,000 U / 10 U 拒单名义占比 < 10%（0.13% / 2.27%）四项都过。`Tranche_best = 无`。
- **Track 1A 的物理拆解**（同一份 `BL_28_R1` 预测、六个时点各自独立回放）：六个单时点账本的日收益两两 Pearson 跨组中位 0.777（最低对 0.724），Spearman 0.734；同合约持仓重叠率均值 0.58（15 个时点对里 0.55 ~ 0.65）——六个时点做的是**同一笔交易**，分散来自换手与时点错位而不是信号差异。六个单时点账本等权合成（`EW6`，零成本合成、不作候选）：1.332 / 年化 15.57% / MDD −9.61% / 换手 48.3×；3 批共享账户（`tranche3_regd`）对 `EW6` 的净损益差 +125 / −411 / +1,279 bp（手续费反而多 45 ~ 81 bp），6 批 +758 / +674 / +1,762 bp（手续费多 119 ~ 130 bp；账户级必要减仓 3,432 / 3,814 / 3,319 笔）。跨子策略**内部轧差 0 次**（`n_budget_internal_offset` 全为 0：六个时点的指令在时间上错开，从不与另一子策略的保留仓位同合约同时相向）；成本全部来自账户级必要减仓与更多的成交笔数（`tranche6` 成交 30,612 / 31,556 / 31,143 笔对参照 5,774 / 6,109 / 6,214）。结论：分批只是把一次建仓拆成几次更小的建仓，净夏普下降全部来自费前损益被摊薄与手续费上升，不是执行摩擦。
- **小资金离散格（12 个）**：1,000 U / 5 U 下 `tranche3` / `tranche6` 净夏普 1.294 / 1.224、拒单名义占比 0.43% / 13.48%；2,000 U / 10 U 与 1,000 U / 5 U 的两组逐位相同（与阶段二十二同一情景的两次独立落盘）；3,000 U / 10 U 下 1.2535 / 1.2854、拒单 0.13% / 2.27%。`tranche6` 的 6 份子策略预算在 1,000 U / 5 U 下每份只有 167 U，拒单占比 13.48%（信息项，不在门槛里）。
- **Track 1B · 暴跌防线（`reports/indep_ai/phase32_selloff/runs/`，4 个格）**。触发日按登记口径（BTC 168h 因果收益 < −5%）在 1,918 天里有 **365 天**：V 日 153、非 V 日 212（规格书引用的是 363 / 152 / 211；差异来自 31B 的触发器读不到 2021-03-01 的前序 K 线、少一个 V 日，另 1 个非 V 日的差异没有查出原因——按本实现如实登记，不改口径去凑数）。只读拆向（`REGIME_D`，跨组中位，初始净值 bp）：

  | 桶 | 腿数 | 当日 | 次 24H | 完整 | 其中价格 / 资金费 / 手续费 |
  |:---|---:|---:|---:|---:|---:|
  | V 日 · 空仓新开 多 | 107 | +2,104 | −417 | **+1,415** | +1,731 / −151 / 98 |
  | V 日 · 空仓新开 空 | 85 | **−1,936** | +49 | −862 | −778 / −1 / 75 |
  | V 日 · 反手新腿 | 26 | −37 | +245 | +151 | +169 / −5 / 21 |
  | V 日 · 旧仓延续 | 736 | +3,035 | −63 | −11,313 | −5,180 / −5,467 / 2,330 |
  | 非 V 日 · 空仓新开 多 | 90 | −1,380 | +261 | −2,141 | −1,906 / −99 / 107 |
  | 非 V 日 · 空仓新开 空 | 146 | **+2,758** | −798 | +3,039 | +3,027 / +126 / 123 |
  | 非 V 日 · 旧仓延续 | 1,148 | −3,714 | −428 | −11,273 | −1,779 / −9,479 / 3,745 |

  V 日的失血是**单边的**：V 日开空当日 −1,936 bp，V 日开多当日 +2,104 bp；非 V 日开空 +2,758 bp。登记的「V 日只缩放 / 拦截空仓新开」正是对准这个单边失血。
- **Track 1B 的账单（候选对各自参照；事件数 / 避开亏损 / 放弃盈利 / 补仓代价 / 完整损益差都是跨组中位，初始净值 bp）**：

  | 格 | 参照 | 事件 | 避开亏损 / 放弃盈利 / 补仓 | 被压缩部分 完整 | V 日 / 非 V 日 | 触发日总敞口 | 全窗配对净夏普差 [90% CI] | `K_SELLOFF32` |
  |:---|:---|---:|---:|---:|---:|---:|---:|---:|
  | `p32_selloff_open50_regd` | `REGIME_D` | 426 | +5,336 / +6,317 / +347 | +1,292 | +532 / +1,084 | −5.6% | −0.010 [−0.136, +0.103] 跨零 | **4 / 6** |
  | `p32_selloff_open00_regd` | `REGIME_D` | 796（全拦截） | +11,218 / +13,658 / +181 | +2,790 | +1,248 / +2,099 | −11.4% | −0.186 [−0.352, +0.086] 跨零 | **2 / 6** |
  | `p32_selloff_open50_raw`（辅） | `BL_28_R1` | 426 | +5,875 / +7,189 / +330 | +1,770 | +790 / +1,239 | −7.0% | −0.013 [−0.206, +0.132] 跨零 | — |
  | `p32_selloff_open50_mh`（辅） | `MH_7030` | 393 | +5,404 / +6,436 / +513 | +1,052 | +119 / +933 | −1.7% | +0.058 [−0.103, +0.169] 跨零 | — |

  `open50_regd` 对 `REGIME_D`：六单时点中位 1.3302（> 1.206 ✓）、UTC 00 的 0.08% 1.6342（≥ 1.6238 ✓）、0.15% 1.4420（≥ 1.4418 ✓）、281 个大涨日（BTC 当日 > +2.5%）的累计净利对参照只差 −0.02%（≤ 5% ✓）；不过线的是——MDD 没有改善（−12.60% → −12.97%）、五大反转窗之和只改善 +0.0173（门槛 +0.02），363 个触发日的累计净贡献**下降** 220 bp（三组 −220 / −95 / −492 bp，全为负）。`open00_regd`（全拦截）：六单时点中位 1.3275 ✓、反转窗之和 +0.0377 ✓，但 UTC 00 的 0.08% / 0.15% 1.4577 / 1.2856 ✗、触发日 −450 bp ✗、大涨日损失 7.39% ✗（2 / 6）。**`K_SELLOFF32` 不过线（0 / 2），`Selloff_best = 无`。**
- **机制读法**：账单里「避开亏损」确实大于「放弃盈利」（被压缩的那部分新开在触发日是净亏的），但它们只占触发日全部敞口的 5% ~ 11%，而被压缩的腿里有相当一部分在次 24H ~ 完整窗口里是**盈利**的（`delta_full` 为正 = 压掉了赢的部分）：V 日开空的 −1,936 bp 是当日账，到完整窗口只剩 −862 bp；V 日开多的 +2,104 bp 当日账在完整窗口是 +1,415 bp。缩一半的代价（放弃的盈利 + 次日错失）超过了避开的亏损，全窗净夏普差 −0.010、区间跨零。这是**时点错配**而不是参数问题：V 日当日的单边失血来自当日开空的尾部，但完整窗口里的反弹把大半个亏损还了回来。
- **对 Track 4 的含义**：`K_TRANCHE32` 与 `K_SELLOFF32` 都不过线，`Q_v4` 的触发只剩 `K_ASYM32` / `K_BLEND3_32`（两场训练落盘后判定）。
- **计时**：`p32_tcn_ca` 在 04:24 完成 68 / 189 次拟合（三种子里最早完成的种子 1024 / 2026 各用 47 分钟；每种子约 48 分钟、每个子进程 3 个种子）→ 预计 06:00 ~ 06:20 落盘，随后立即启动 `p32_mlp_asym_ls`。
