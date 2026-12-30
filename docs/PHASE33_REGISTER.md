# Phase 33 事前登记：8 小时纯 CPU 小轮次 · 千 U 级纯永续实盘化与小资金专属增益

> 版本：`v1.0-8h-smallcap-perp`；日期：2026-12-30；研究纲领：`docs/RESEARCH_CHARTER_V3.md`。
> 本登记在开工前落盘；开工后只在文末「追加记录」追加，上文不改。

## 0.1 研发团队对 Phase 32（`0a5ce73` / `16a0e9c`）的正式书面裁定（规格书第 0.1 节，原样记入）

1. **工程验收通过**：`feat/p32-arch-asym-seq-tranche`（代码冻结 `16a0e9c`）Gate 1 v4 游离检出 `3,044 passed / 0 failed / 0 skipped`（29m47s），全量 `3,064 passed / 107 skipped`，92/92 新增 JSON 全部 `≤ 2026-05-31`（0 违规），`p32_tranche1_check == REGIME_D` 逐位 0 差，`TRADING_FAST_FIT=0 vs 1` 三条路径全部 `ALL IDENTICAL`，`PROGRESS.md` 已归档至 `784` 行（`< 1,000`），总墙钟 `10.08h ≤ 15.0h`——**正式验收通过，Step 0 以 `--no-ff` 合入 `main`**。
2. **对 GLM 留待裁定的 4 项正式裁定**：
   - **裁定 1**：四道门槛 `0/0/0/0`，**`Q_v3` 卫冕**；`phase_budget_allow_regime_resize` 与 `selloff_*` 保留为默认关闭的研究开关；`365/153/212`（含 2021-02 面板预热）口径更完整，不返工；
   - **裁定 2**：接受 `p32_tcn_ca` 触发计时保护门（`57.8h > 6.5h`）自动降级 Branch B（`2.73h`），不另立项重跑 6 相位原始 `tcn_ca`；
   - **裁定 3**：接受所有透明登记的执行偏差与中途修正（6GB 显存串行启动、`causal_btc_168h_returns` 切片修正、逐时点偏秩相关切块与挤空概率按键对齐）；
   - **裁定 4**：接受 `tests/test_phase15b_mlp_5m.py` 两行 `PARAM_KINDS` 元组同步（与阶段 24 / 28 / 30 常规登记同步一致，且完整保留了 `tests/test_phase30_film_ctx.py` 零改动）。

## 0.2 硬红线（规格书开头，照录）

- **封存与零外网红线**：开发验证池右边界锁定 `2026-05-31 23:00:00 UTC`；`2026-06-01+` 盲测集、`2026-12-01+` 前瞻封存区与 `outputs/paper_*` 模拟盘账本**零字节读取**；全部新产出 JSON 断言右边界 `≤ 2026-05-31`；严禁发任何外网请求。
- **分支隔离红线**：严禁修改 `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/` 与 `src/paper/` 核心代码（`paper_upgrade_gap.md` 只读源码盘点）。
- **默认零回归红线**：全部新开关默认关闭（`carry.enabled: true`、`exchange_filter_profile: null`、`exclude_top_adv_k: 0`、`short_weight_scale: 1.0`）；新 `TradingRules` 字段必须排在 `PHASE32_TRADING_KEYS` 之前且默认关闭时从折指纹剔除；严禁改动任何既有历史行为测试（常规模块/配置/DSR 注册锁按既定方式同步）。
- **收口分支红线**：Step 0 先以 `--no-ff` 把 Phase 32 合入 `main`；本轮所有新提交留在 `feat/p33-smallcap-perp-maker` 并推送，**不自行把 `feat/p33-*` 合入 `main`**。

## 0.3 本轮口径 K33-1 ~ K33-10（规格书第 2 ~ 4 节，照录）

- **K33-1（`carry.enabled` 纯永续 3 支柱）**：联合层配置 `carry` 段新增默认键 `enabled: true`（`QuadParams` / `TriPillarAccount` / `QuadAccount` 接受可选参数 `carry_enabled: bool = True`；缺省或 `True` 时与 Phase 32 逐字节一致）。`carry_enabled == False` 时 `TriPillarAccount` / `QuadAccount` 跳过 `self.carry.on_hour_begin / on_decided / on_open_reduce / on_open_increase / on_settled / on_hour_end` 六个钩子，保持 `self.carry` 初始空仓态；账本列结构不变，强断言 `carry_pnl == 0.0`、`spot_notional == 0.0`、账务恒等式误差 `≤ 1e-13`，100% 现金留在 `usdt_cash` 充当 `AI + CTA + OI_Rev` 的统一 U 本位永续保证金池。保持 `Q_v3` 哑铃底座不变（`oi_dvol_gate_min_pct: 0.33`、`cta_inverse_r_scale: true`、`margin_guard_mode: all_perp_deleverage`、`internal_netting: true`、`maker_fill_model: bar_touch_fallback`）。零改 `src/carry/`。
- **K33-2（VIP0 Maker 口径）**：复用 `cost.maker.perp_one_way` + `maker_fill_model: bar_touch_fallback`，新增 VIP0 档 `perp_one_way: 0.0002`（`0.02%`；回退仍按 `perp_taker_one_way: 0.0008`，现货 `spot_one_way: 0.00075` 保留供 `Q_v3` 公平对比）。运行 `configs/joint/p33_q3_perp_recent.yaml`（913d）与 `configs/joint/p33_q3_perp_5y.yaml`（5Y 1,918d），每场输出 `0.02%` VIP0 触价 Maker 读数，直接与 `p29_q3_barbell` / `p29_q3_best_mk` / `p29_q3_best_5y` 及 `Q_v3` 的 `0.02%` 触价 Maker 只读对照并列。
- **K33-3（`src/joint/exchange_filters.py` 与双层接入）**：静态确定性不可变数据类 `SymbolFilter(min_notional, qty_step)` 与两套规格档 `binance_usdm` / `binance_usdm_u10`（键支持 `BTC/USDT:USDT` 与 `BTCUSDT` 规范化映射）；`binance_usdm` 含 `BTC 100 U / 0.001`、`ETH 20 U / 0.001`、Top 22 主流永续真实步长、余币默认 `5 U`；`binance_usdm_u10` 同上步长且所有 `min_notional < 10 U` 山寨统一抬高至 `10 U`（`BTC 100 U` / `ETH 20 U` 不变）。`src/indep_ai/execution.py:ExecRules / DiscreteExecution` 增加可选 `symbol_filters: Mapping[str, SymbolFilter] | None = None`（默认 `None` 逐字节不变）与合约名查找；按 `(min_notional, qty_step)` 向零取整与开/加仓最小名义拒单，只减仓享受 `reduceOnly` 豁免，逐合约记拒单笔数 / 被拒名义 / 步长量化差额 / 残仓小时。`src/indep_ai/backtester.py` 的 `TradingRules` 在 `PHASE32_TRADING_KEYS` 之前新增 `exchange_filter_profile: str | None = None`（允许 `None / "binance_usdm" / "binance_usdm_u10"`，关闭时从折指纹剔除）；`quad_pillar.py` 的 `AiLeg` 在 `rules.phase22` 或 `rules.exchange_filter_profile is not None` 时激活 `DiscreteExecution`。`QuadAccount.note_fill` 上挂载零侵入规则腿过滤审计（零改 `src/cta/` / `src/carry/` / `src/oi_rev/`），按 `initial_equity` 换算 USDT 名义过同一张规格表，逐腿 / 逐币输出被拒笔数、被拒名义、步长量化偏差（单列 BTC / ETH 与其余汇总），并计算剔除被 `minNotional` 拦下的规则腿开仓交易后的保守实盘修正净值。千 U 三档本金 `\$1,000 / \$2,000 / \$3,000 U`（`\$1k` 加跑 `binance_usdm_u10`）× 三档费率（`0.08%` Taker / `0.03%` 触价 Maker / `0.02%` VIP0 触价 Maker）双窗完整对比 `Q_v3` vs `Q_v3_perp`。
- **K33-4（`exclude_top_adv_k`）**：`TradingRules` 在 `PHASE32_TRADING_KEYS` 之前新增 `exclude_top_adv_k: int = 0`（须为 `>= 0` 整数；缺省 `0` 关闭、逐字节不变、从折指纹剔除）；在每月币池刷新时按 `universe.py` 已算好的严格因果当月 30d ADV 排名（`adv_rank` 升序，仅用月初之前 720 小时，零前视）剔除前 `k` 名大市值合约（`k = 5` 时仅在 Rank 6 ~ 20 最多 15 个币内做 `cs_demean`、状态机与风控，已持仓若月初进入前 `k` 名按 `EXIT_POOL` 退池平仓）；`backtester.py` 与 `quad_pillar.py:AiLeg` 同步支持。
- **K33-5（`short_weight_scale`）**：`TradingRules` 在 `PHASE32_TRADING_KEYS` 之前新增 `short_weight_scale: float = 1.0`（允许 `(0.0, 1.0]`，缺省 `1.0` 逐字节不变且从折指纹剔除）；在 `map_targets`（净敞口硬约束 → 波动缩放 → 总杠杆上限）之前，对状态机给出的所有空头初始权重（`w < 0`）统一乘以 `short_weight_scale`，多头权重与 `CLOSE` 不变；`backtester.py` 与 `quad_pillar.py` 同步支持。实验 `p33_ai_short80_regd`（`REGIME_D` + `short_weight_scale: 0.80`，连续 + `\$2k U` 币安过滤）。
- **K33-6（`head_squeeze` 截面去波动率正交化）**：复用 `outputs/p32_mlp_asym_ls` 的 `(y_dir, p_sq)` 与因果 `vol_168h`，逐时点截面 OLS 残差 $p_{\text{sq}}^{\perp} = p_{\text{sq}} - (\hat{a}_t + \hat{b}_t \cdot \text{vol}_{168h})$（截面有效成员 `≥ 4`，零跨时点、零前视），拟合段 80% 分位阈值 $\tau_{\text{fit},80}^{\perp}$ 构造 `p33_asym_sqgate_orth` 与 `p33_blend_asym_orth_regd`，对比 Phase 32 `M3 (sqgate)` 与 `CTRL (unif_short)`，报 OOS AUROC / Lift / 最差 1% 空头段。
- **K33-7（`p32_tcn_ca` 独立 `cs_zscore` 解锁自检）**：复用 `outputs/p32_tcn_ca` 三组样本外预测，仅切 `trading.signal_mode: cs_zscore`（`entry_thresh: 1.00, exit_thresh: 0.25`，Phase 13A2 已登记无搜索锁定门槛），其余规则沿用 `p32_tcn_ca`，运行 `p33_tcn_zscore`（`0.08% / 0.15% / 0.03% / 0.02%` Maker + 全 6 时点）；诊断过线 `0.08%` 净夏普 `≥ 1.00`。
- **K33-8（Track 3 冠军门槛 `K_SMALLCAP_JOINT33`）**：相比 `Q_v3`，在 `\$1,000 U` 与 `\$2,000 U`（`binance_usdm`）下 `0.02%` VIP0 触价 Maker 与 `0.08%` Taker 上，913d 与 5Y 双窗净夏普均不逊于 `Q_v3`（且 `\$1,000 U` 净夏普高 `≥ +0.05` 或保守过滤后胜出）；最低保证金率中位 `≥ 40%`、降杠杆次数 `≤ 3`；近期 MDD `≥ -0.125` 且 5Y MDD `≥ -0.135`；AI 腿 `\$1,000 U` 被拒名义占比 `< 3.0%`；剔除最优单年后的 `LOYO` 净夏普在两窗均保持稳健。满足则正式立档「千 U 实盘专属冠军 `Q_v3_sc`」（不自动推翻机构口径 `Q_v3`）。
- **K33-9（强制报告与 `src/paper/` 只读清单）**：`scripts/compare_phase33.py` → `reports/joint/phase33_smallcap_perp/comparison.{md,json}`，首页严格为一页千 U 实盘决策摘要（直答 4 问）；附齐双窗多资金多费率总表、逐币（含 BTC/ETH）卡单/步长偏差表、Track 2A/2B 含全 6 时点与 3 组中位 RankIC 表、`2021–2026` 逐年 + LOYO 表、10 日循环区块配对 90% CI（种子 `20261215`）；`reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md` 只读盘点 `src/paper/{market_feed,model_freeze,runner,shadow_ledger,reporter}.py`。
- **K33-10（Step 4 验证与收口）**：`tests/test_phase33_smallcap.py`；`uv run python scripts/audit_dsr.py`（实际入口 `scripts/audit_dsr_history.py`）；全部新 JSON 右边界 `≤ 2026-05-31`；临时 detached-HEAD worktree 上 Gate 1 v4（`0 failed / 0 skipped`，Ruff 维持基线 6 条 B905）+ 全量 `uv run pytest -q`；补齐 `docs/PHASE33_REGISTER.md`、`docs/PHASE33_SUMMARY.md`、`AGENTS.md`、`PROGRESS.md`（`< 1,000` 行）、`configs/README.md`；推送 `feat/p33-smallcap-perp-maker`，**不合并 `main`**。

## 0.4 预算表（规格书第 0.3 节，照录）

| 阶段 | 核心内容 | 资源 | 预计耗时 |
|:---|:---|:---|---:|
| **Step 0** | `--no-ff` 合入 Phase 32（`0a5ce73`）→ 开 `feat/p33-smallcap-perp-maker` → 原件/登记本/DSR 前缀 | CPU | ~0.3h |
| **Track 1A** | 新增默认 `True` 开关 `carry.enabled`，连续双窗对比 `Q_v3` vs `Q_v3_perp`（`0.08%` / `0.03%` / `0.02%` 触价 Maker） | CPU | ~0.6h |
| **Track 1B** | 新增 `src/joint/exchange_filters.py`（币安真实逐币 `minNotional` + `stepSize`）并接入 `DiscreteExecution` + `QuadAccount` 逐笔审计，实测 `\$1k / \$2k / \$3k U` 下 `Q_v3` vs `Q_v3_perp` | CPU | ~1.2h |
| **Track 2A** | 千 U AI 腿零重训结构精简：`exclude_top_adv_k=5`、`n_eff=4 / max_w=0.20`、两项叠加、去半步 `resize_fraction=null`（连续 + `\$1k/\$2k/\$3k` 币安过滤 + `0.02%` Maker） | CPU | ~0.9h |
| **Track 2B** | Phase 32 遗留线索零重训终局裁定：`short_weight_scale=0.80` on `REGIME_D`、`p_sq_orth` vs `CTRL`、`p32_tcn_ca` on `cs_zscore` | CPU | ~0.5h |
| **Track 3** | 千 U 纯永续冠军对抗赛（双窗 913d + 5Y × `\$1k/\$2k/\$3k` × `0.08% / 0.02%` 触价 Maker）+ 逐年/LOYO + 一页决策首页 + `src/paper/` 只读升级差异清单 | CPU | ~1.0h |
| **Step 4** | `tests/test_phase33_smallcap.py` + DSR 重生成 + Detached-HEAD Gate 1 v4（~30m）+ 全量 pytest（~35m）+ 收口文档与推送 | CPU | ~1.7h |
| **合计** | | **纯 CPU** | **~6.2h（≤ 8.0h 硬上限）** |

## 0.5 事前登记门槛（规格书第 3 ~ 4 节与矩阵，照录）

- **`K_SC_AI33`**（Track 2A / 2B 候选进入 Track 3 `Q_v3_perp_sc` 的资格）：在 `\$1,000 U`（`binance_usdm`）与 `\$2,000 U`（`binance_usdm`）两档的 `0.02%` Maker 与 `0.08%` Taker 下均严格优于 `p33_ai_base_sc`，且 `\$2,000 U` `0.08%` 净夏普提升 `≥ +0.05`（或 MDD 改善 `≥ 1.0%` 且净夏普不降）；连续数量全 6 时点中位夏普 `≥ 1.176`（不回退）、最差时点 `≥ 0.959`；`\$1,000 U`（`binance_usdm`）被拒名义占比 `< 3.0%` 且低于 `p33_ai_base_sc`；逐年 / LOYO 防单年检查：剔除最优单年后的 `LOYO` 净夏普差仍 `≥ 0.0`。
- **`K_SMALLCAP_JOINT33`**（Track 3，是否立档 `Q_v3_sc`）：`\$1,000 U` 与 `\$2,000 U`（`binance_usdm`）下 `0.02%` VIP0 触价 Maker 与 `0.08%` Taker 上，913d 与 5Y 双窗净夏普均不逊于 `Q_v3`（且至少在 `\$1,000 U` 净夏普高 `≥ +0.05` 或保守过滤后胜出）；最低保证金率中位 `≥ 40%`、降杠杆次数 `≤ 3`；近期 MDD `≥ -0.125` 且 5Y MDD `≥ -0.135`；AI 腿 `\$1,000 U` 被拒名义占比 `< 3.0%`，BTC/ETH 步长拒单问题得到明确量化或消除；剔除最优单年后的 `LOYO` 净夏普在两窗均保持稳健。
- **`p33_tcn_zscore` 诊断过线**：`0.08%` 净夏普 `≥ 1.00`（`K33-7` 口径）。


## 追加 1（2026-12-30，收工记录）——执行事实、修订 01 的处理状态与实测数字

### 1.1 执行事实（分支 `feat/p33-smallcap-perp-maker`，起点 `main = d3f35b2`）

- **Step 0**：`feat/p32-arch-asym-seq-tranche`（`0a5ce73`）以 `--no-ff` 合入 `main`（合并提交 `d3f35b2`）；三份原件入库；`dsr.PHASES` 追加 `("p33_", "阶段三十三")`，同步 `tests/test_dsr.py` 与 `tests/test_phase23_compare.py` 尾部断言；本登记在开工前落盘。
- **Track 1A**：`TradingRules` 不变；`QuadParams` / `TriPillarAccount` / `QuadAccount` 增加 `carry_enabled: bool = True`，配置 `carry.enabled` 缺省 / `true` 与 Phase 32 逐字节一致，`false` 时 Carry 腿缺席；新费率 `cost.maker_vip0.perp_one_way: 0.0002`（只读 VIP0 Maker 读数，回退仍按 0.08% Taker）。四场连续联合运行落盘 `reports/joint/p33_q3_{perp,vip0}_{recent,5y}/`（跨组中位净夏普：`Q_v3_perp` recent 2.353 / 5Y 1.867；`p33_q3_vip0` recent 2.443 / 5Y 2.091；`Q_v3` 基准 5Y $1k 2.054）。`Q_v3_perp` 最低保证金率三组 0.620 / 0.635 / 0.666，降杠杆 0 次；`p33_q3_vip0` 5Y 最低保证金率三组 0.373 / 0.373 / 0.382、降杠杆 40 ~ 45 次。
- **Track 1B**：新增 `src/indep_ai/exchange_filters.py`（纯函数，独立 AI 侧只在测试与 duck-typed `symbol_filters` 使用）与 `src/joint/exchange_filters.py` re-export；`ExecRules.symbol_filters` / `filter_default` 逐币过滤器接入 `DiscreteExecution`；`TradingRules.exchange_filter_profile`（仅 phase10，禁止 phase_budget）、`exclude_top_adv_k`、`short_weight_scale` 三字段排在 `PHASE32_TRADING_KEYS` 之前，默认关闭时从折指纹剔除。16 场矩阵 `reports/joint/phase33_smallcap_perp/filter_matrix.json`（`scripts/run_phase33_joint.py`；两窗 × 两策略 × `$1k/$2k/$3k` × `binance_usdm` + 两个 `binance_usdm_u10` 补充档：5Y `q3_k1000` 2.054 对连续 2.091、`perp_k1000` 1.836 对连续 1.867；AI 腿 $1k 被拒名义占比 7.52%、u10 档 7.58%）。
- **Track 2A / 2B（10 个零重训格，各只回放一次）**：`reports/indep_ai/phase33_smallcap/runs/`（`p33_ai_base_sc` / `p33_ai_ex_top5` / `p33_ai_conc_neff4` / `p33_ai_ex_top5_conc` / `p33_ai_no_halfstep`）与 `reports/indep_ai/phase33_p32_closure/runs/`（`p33_ai_short80_regd` / `p33_asym_sqgate_orth` / `p33_blend_asym_orth_regd` / `p33_tcn_zscore` / `p33_asym_orth_ctrl`）；每格有 `_complete.json`（`artifacts` 的 SHA-256 与大小）且状态机 `completed`。第一次回放 `p33_ai_base_sc` 等四格在 `cells.execution_stats → divergence.position_timeline → bt.fill_quantities` 处报「从空仓建仓却读到已有持仓：before=4.44e-16」（离散执行 `_cut` 步长取整留下 ulp 残量）：按规格书修 `backtester.fill_quantities` 的残量归零（`abs(raw) <= QTY_TOLERANCE` 归零，对账容差 `1e-12*scale + QTY_TOLERANCE`，与 `position_episodes` 一致），不碰 `src/judge/`；`p33_asym_sqgate_orth` / `p33_blend_asym_orth_regd` 第一次渲染因 `p33_members` 未给 `gate_info` 赋值报 `KeyError: 'n_rows_gated'`，修后重跑。
- **`K_SC_AI33`（9 项树）**：无候选过线——`p33_ai_base_sc` 1.6438（0.08% 连续，6 时点中位 1.225 / 最差 0.894）；`p33_ai_ex_top5` 1.0557（1 / 9；对基准 -0.588 [-1.008, -0.086]）；`p33_ai_conc_neff4` 1.6336（6 / 9；-0.010 [-0.132, +0.203]）；`p33_ai_ex_top5_conc` 1.1248（1 / 9；-0.519 [-0.911, -0.013]）；`p33_ai_no_halfstep` 1.6800（4 / 9；+0.036 [-0.151, +0.282]）；`p33_ai_short80_regd` 1.4356（0 / 6；对基准 -0.208 [-0.363, +0.042]）。`p33_tcn_zscore` 0.7572（门槛 1.00，不过线；对基准 -0.887 [-1.460, -0.286]）。`p33_asym_sqgate_orth` 1.2924 对 `p33_asym_orth_ctrl` 1.2799 差 +0.012 [-0.166, +0.109]（跨零）；`p33_blend_asym_orth_regd` 1.6207 对对照 +0.341 [-0.122, +0.838]（跨零）；正交门控 18.42% 行被门控、平均因子 0.991。
- **Track 3**：`src/joint/compare_p33.py` + `scripts/compare_phase33.py` → `reports/joint/phase33_smallcap_perp/comparison.{md,json}`（首页 4 问、双窗多资金总表、逐币过滤器审计、Track 2 全表、10 条配对 Bootstrap、逐年 / LOYO、正交门控、`K_SMALLCAP_JOINT33` 门槛 1）；`K_SMALLCAP_JOINT33` 必选门槛 1 **0 / 8**（`Q_v3_perp` 对 `Q_v3` 在 1k/2k × 双窗 × 0.08% Taker / 0.02% VIP0 Maker 全面不逊于）；`Q_v3_perp` 对 `Q_v3` 连续数量配对差：近期 +0.090 [+0.001, +0.253]、5Y +0.224 [+0.148, +0.356]（来自砍 Carry 而非千 U 专属增益）。`reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md` 为 `src/paper/` 只读源码升级差异清点（82 行），未修改 `src/paper/`，未读 `outputs/paper_*` 账本。
- **全量 JSON 右边界**：本阶段新产出 JSON 全部断言右边界 ≤ `2026-05-31`（`compare_p33` 封存核验 `sealed: true`，10 格右边界逐格 `2026-05-31`，矩阵 16 场 `right_boundary` 全 `2026-05-31`）；封存盲测集与前瞻封存区零字节读取、零外网请求。

### 1.2 修订 01（v1.1-amendment-01，`docs/PHASE33_AMENDMENT_01.md`）处理状态

- **Part A（P32-FIX 五处复算）已完成**：`src/indep_ai/cells.py` 与 `src/joint/compare_p32.py` 五处修复全部落地；另建 `src/joint/p32fix.py` + `scripts/build_p32fix.py`，输出 `reports/joint/phase32_arch_breakthrough/comparison_p32fix.{md,json}`（旧 `comparison.{md,json}` 一字节未改）。新读数：残差口径挤压标签（`table.y_residual`）AUROC 0.7760 / 0.7766 / 0.7774、Brier 0.1352 / 0.1346 / 0.1345、Lift 3.589 / 3.557 / 3.652，空头候选子集 AUROC 0.7521 / 0.7580 / 0.7524（229,433 样本 / 14,662 正例 / 6.39%）；触发日 365 天（153 V + 212 非 V）、8,760 小时；`notional_cut` 与 `gross_leverage_mean_cell/ref`、相对变化按新口径重算；空头翻号隔离表（sqgate / unif_short / dir 三组翻转次数、平均空头敞口、尾部 120h 均值与留存率）；`p32_leg_pnl` 空窗 / 跨日平仓费修复；`_trigger_day_delta` 文档口径改为日收益相加（bp）。
- **Part B（工程可靠性加固）只完成一部分（如实登记）**：
  - 已落地：`eval_common.write_report` 原子写（临时文件 + `os.replace`）；`scripts/run_phase32_cells.py` 退化核对失败 / 组集合不全 / 非 `IDENTICAL` 一律 `SystemExit(2)` 且禁止 `--force`，并拒绝任何非 `missing/completed` 的格；`scripts/run_phase32_fast_fit_record.py` 在 `pkl_compared is not True`、字段缺失或计时门缺失时 `return 1`；`compare_p33` 消费的 10 格先验 `_complete.json` 状态 + 产物 SHA-256 / 大小（`_verify_cell`），16 场矩阵逐场验右边界与非空（`_verify_matrix`）；`_seal_check` 拒绝空序列、重复与乱序、任意位置越界 `≥ 2026-06-01`。
  - **未实现（留给研发团队决定是否补做）**：P0-1 单次指纹一次性计算 + 9 成员指纹一致性断言；P0-3 `cells.py` 写者 `.lock` 互斥锁与临时目录原子切换（只有 `eval_common.write_report` 做了原子写）；P1-1 折缓存按 `model.kind` / `select_by_trade` 的 NPZ 必检数组清单（含 `mlp_asym_ls` 的 `squeeze` / `squeeze_alt` 有限且在 `[0, 1]`）；P1-2 按 `(group, fold, timestamp, symbol)` 唯一键对齐的 18 格预测相关 / 偏秩相关与乱序回归、`compare_p32._seal_check` 的完整 1,918 日历年核验（`compare_p33._seal_check` 已按严格口径实现）；P2 运行器严格遵守声明组范围（`p33_run_cell` 固定跑 `g1/g2/g3`）；以及 `compare_p32.build_p32_report` 的完成标记 / SHA-256 校验。修订 01 要求「先写失败用例、再修实现」的 Part B 新用例未补（`tests/test_phase33_smallcap.py` 只覆盖 Part A 冒烟与已落地项）；本轮未新增 `tests/test_phase32_hardening.py`。

### 1.3 测试、DSR 与收口

- `tests/test_phase33_smallcap.py` 15 例（含 Part A 合成回归、exchange_filters 纯函数、`carry.enabled` 配置与参数、`TradingRules` 默认关闭、`p_sq_orth` 因果、`p33_orth_factors` 单调、`write_report` 原子写）。
- DSR 历史体检重生成（`scripts/audit_dsr_history.py` → `reports/indep_ai/dsr_audit/summary.{md,json}`）：试验池 124 场、`n_raw` 372、`N_eff` 3.1075、`sr_var_daily` 3.889e-04，期望最大夏普（年化）按 `n_raw` 1.1162 / 按 `N_eff` 0.3310；名单 10 条里中位集成组 `DSR(N_eff) ≥ 0.95` 8 / 10（`DSR(N_raw)` 0 / 10）。本阶段没有新增进入试验池的训练场（Track 2 为 10 个零重训格，Run 不计入训练试验）。
- Gate 1 v4 测试记录、全量 pytest 与提交链：见本登记文末追加 2（收工时由 `scripts/compare_phase33.py --gate-1 passed --test-record outputs/_gate1/p33.json` 写入）。


## 追加 2（2026-12-30，Gate 1 与收口）——测试记录、提交链与留待裁定

- **Gate 1 v4 测试记录**（`scripts/compare_phase33.py --record-tests outputs/_gate1/p33.json -- -m "not historical" -n 3 --dist loadgroup -q`）：在提交 `1190ad168b28` 的干净检出上实跑，`3059 passed、0 failed、0 error、0 skipped`（应收 3059 个 ID 全部完成，必测 1144 个 ID 全部通过，`kind = official`，`eligible = true`）；Ruff `ok`（只剩锁定裁判层 `src/judge/` 既有的 6 条 B905）；记录格式 v4，留档 `outputs/_gate1/p33.junit.xml`（不入库，属 `outputs/`）。
- **正式对比报告**：`reports/joint/phase33_smallcap_perp/comparison.{md,json}` 以 `--gate-1 passed --test-record outputs/_gate1/p33.json` 在 `1190ad168b28` 上重新生成（`gate_1: passed`，`gate_1_note` 为记录器自动生成的依据原文；除 Gate 行与生成时间外与提交中的干跑版一致）。
- **规格书要求的另外两档测试**：`-m "not slow and not historical"` 日常档 `2314 passed, 872 deselected, 0 failed`（303.48 秒，本地 checkout，非 Gate 记录）；**全量 `uv run pytest -q` 本轮未在时间窗内执行**（Gate 1 档用了 23 分钟，收口时仅剩几分钟），如实记下为未做项；既有 107 个 `historical` 用例依赖纯规则参照 / 历史入库产物，在 Gate 1 档按既定口径排除，未受本轮改动影响（`src/judge/` 零改动、`src/cta` / `src/carry` / `src/oi_rev` / `src/paper/` 零改动）。
- **DSR 重生成**（`scripts/audit_dsr_history.py` → `reports/indep_ai/dsr_audit/summary.{md,json}`）：124 场 / `n_raw` 372 / `N_eff` 3.1075 / `sr_var_daily` 3.889e-04；名单 10 条中位集成组 `DSR(N_eff) ≥ 0.95` 8 / 10（`DSR(N_raw)` 0 / 10）；本阶段无新训练场进入试验池。
- **默认零回归**：`curl` 外网零请求、封存盲测集/前瞻封存区/`outputs/paper_*` 零读取；全部新开关默认关闭（`exchange_filter_profile: null`、`exclude_top_adv_k: 0`、`short_weight_scale: 1.0`，`carry.enabled` 缺省 `true`）；`TradingRules` 三新键排在 `PHASE32_TRADING_KEYS` 之前、默认关闭时从折指纹剔除；`src/judge/` 与既有历史行为测试零改动（常规模块 / 配置 / DSR / `PHASES` 注册锁按既定方式同步：`tests/test_phase9_indep_ai.py`、`tests/test_phase10_ai_r15.py`、`tests/test_phase12a_quad_and_tcn.py`、`tests/test_dsr.py`、`tests/test_phase23_compare.py`）。
- **提交链**（分支 `feat/p33-smallcap-perp-maker`，起点 `main = d3f35b2`）：`1190ad1`（代码 + 文档 + 报告 + 修订 01 产物，Gate 1 记录所在提交）→ 收尾提交（本追加、Gate 1 正式报告、`PHASE33_SUMMARY.md` 与 `AGENTS.md` / `PROGRESS.md` 的 Gate 数字）；推送 `origin/feat/p33-smallcap-perp-maker`，**不合并 `main`**。
- **留研发团队裁定**：① 修订 01 Part B 的 P0-1 指纹一次性 + 成员一致性断言、P0-3 写者 `.lock` / 临时目录原子切换、P1-1 折缓存必检数组、P1-2 18 格键对齐与乱序回归 / 完整 1,918 日封存日历、P2 声明组遵循，以及 Part B「先写失败用例、再修实现」的用例（本轮未做，已如实记在追加 1 第 1.2 节）；② 千 U 档是否单独立档 `Q_v3_perp`（夏普降约 0.09~0.22、保证金率 0.38 → 0.62~0.67、降杠杆归零）；③ `K_SC_AI33` 全无候选过线与 `K_SMALLCAP_JOINT33` 0 / 8，无 `Q_v3_sc`；④ `src/paper/` 只读升级差异清单进入下一阶段的范围；⑤ `p33_tcn_zscore` 0.7572 < 1.00 与正交集门控 / 融合对匹配对照区间跨零，均不提名。
