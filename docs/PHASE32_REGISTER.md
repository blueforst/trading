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
