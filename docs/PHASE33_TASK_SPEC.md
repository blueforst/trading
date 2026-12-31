# Phase 33 任务规格书：千 U 级纯永续实盘化与小资金专属增益小轮次

- **版本**：`v1.0-8h-smallcap-perp`
- **日期**：2026-12-30
- **研究纲领**：严格遵循 [`docs/RESEARCH_CHARTER_V3.md`](docs/RESEARCH_CHARTER_V3.md)（架构与可执行性第一性原理、零新增外部数据、零 GPU 重训、单变量消融、逐年 + LOYO 防单年幻觉、全 6 时点并列 UTC 00）
- **研发侧**：Antigravity（只读审计 / 架构设计 / 正式裁定）
- **执行侧**：GLM（本地执行侧，本轮 **100% 纯 CPU、零 GPU 重训**，预计总墙钟 **`~6.2h`**，严格控制在 **8.0 小时硬上限**内）
- **分支策略**：Step 0 先以 `--no-ff` 将已验收的 `origin/feat/p32-arch-asym-seq-tranche`（tip `0a5ce73`，代码冻结 `16a0e9c`）合入 `main`，再从新 `main` 切出 `feat/p33-smallcap-perp-maker`；收工后推送分支待研发团队验收（**本轮不自行把 `feat/p33-*` 合入 `main`**）
- **不可逾越的红线**：
  - 盲测集（`2026-06-01 00:00:00 UTC` 起）、前瞻封存区（`2026-12-01 00:00:00 UTC` 起）与 `outputs/paper_*` 模拟盘账本**100% 封存，零字节读取**；全部新产出 JSON 断言右边界 `≤ 2026-05-31`；
  - **严禁新增任何外部数据源**，**严禁发任何外网请求**（币安合约规格表以静态确定性常数模块入库）；
  - **严禁修改 `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/` 与 `src/paper/` 的核心行为代码**（严格遵守双向 AST 分支隔离约束）；
  - **全部新开关默认关闭**（全关时 Phase 9 ~ 32 已入库结果、折指纹与既有历史测试逐字节零回归）；
  - 每场正式实验只跑一次、**零调参**。

---

## 0. 研发团队对 Phase 32 的正式验收裁定与 Phase 33 立项逻辑

### 0.1 对 Phase 32（`0a5ce73` / `16a0e9c`）的正式书面裁定（须原样记入 `docs/PHASE33_REGISTER.md`）

1. **工程验收通过**：`feat/p32-arch-asym-seq-tranche`（代码冻结 `16a0e9c`）Gate 1 v4 游离检出 `3,044 passed / 0 failed / 0 skipped`（29m47s），全量 `3,064 passed / 107 skipped`，92/92 新增 JSON 全部 `≤ 2026-05-31`（0 违规），`p32_tranche1_check == REGIME_D` 逐位 0 差，`TRADING_FAST_FIT=0 vs 1` 三条路径全部 `ALL IDENTICAL`，`PROGRESS.md` 已归档至 `784` 行（`< 1,000`），总墙钟 `10.08h ≤ 15.0h`——**正式验收通过，Step 0 以 `--no-ff` 合入 `main`**。
2. **对 GLM 留待裁定的 4 项正式裁定**：
   - **裁定 1**：四道门槛 `0/0/0/0`，**`Q_v3` 卫冕**；`phase_budget_allow_regime_resize` 与 `selloff_*` 保留为默认关闭的研究开关；`365/153/212`（含 2021-02 面板预热）口径更完整，不返工；
   - **裁定 2**：接受 `p32_tcn_ca` 触发计时保护门（`57.8h > 6.5h`）自动降级 Branch B（`2.73h`），不另立项重跑 6 相位原始 `tcn_ca`；
   - **裁定 3**：接受所有透明登记的执行偏差与中途修正（6GB 显存串行启动、`causal_btc_168h_returns` 切片修正、逐时点偏秩相关切块与挤空概率按键对齐）；
   - **裁定 4**：接受 `tests/test_phase15b_mlp_5m.py` 两行 `PARAM_KINDS` 元组同步（与阶段 24 / 28 / 30 常规登记同步一致，且完整保留了 `tests/test_phase30_film_ctx.py` 零改动）。

### 0.2 Phase 33 立项背景：从「百万美元机构盘」转向「千 U 级（\$1,000–\$3,000 U）实盘真相」

用户明确目标实盘规模为 **千 U 级别（\$1,000 ~ \$3,000 U）**。这一约束彻底重塑研究优先级：
1. **抛弃机构包袱**：多批分时（\$1,000 U 下 6 批拒单名义 `57.4%`）与 \$668k 容量上限对千 U 无益；**期现套利（Carry）近期只贡献 `4.8%` 净利（5 年 `7.3%`），却锁死 `45%` 现金在现货账（千 U 无法开启组合保证金）并强拆 \$90 现货 + \$90 合约碎单**，必须检验**纯永续 3 支柱 `Q_v3_perp`（砍掉 Carry）**！
2. **补齐最大实盘盲区**：全仓库此前从未在联合账户下模拟过**真实币安 U 本位永续逐币 `minNotional`（含 `BTCUSDT $100`）与 `qty_step`（含 `BTC 0.001 ≈ $95` 一跳）**。必须先在 `\$1,000 / \$2,000 / \$3,000 U` 上测出真实可执行收益与卡单实况！
3. **释放千 U 专属红利**：
   - **VIP0 Post-Only Maker（`0.02%` vs 机构 `0.08%` = 费用砍到 1/4）**：千 U 单笔仅 \$100–\$300，贴盘口零冲击，使用已有 `bar_touch_fallback` 真实 1H 触价回退模型校验 `0.02%` VIP0 Maker！
   - **剔除 AI 腿负贡献大币（`ADV 1–5`）+ 集中持仓消碎单**：Phase 31A / 32 证实 AI 腿在 `ADV 1–5` 净亏 `-596 / -1,680 bp` 且 BTC `\$100` 步长最卡千 U 盘；剔除 `ADV 1–5` 并集中持仓（`N_eff = 4`）可一举消除碎单与负贡献，而 CTA 腿照常负责 Top-10 大币趋势！
4. **顺手给 Phase 32 两项零重训遗留架构线索盖棺定论（合计仅 ~25 分钟 CPU）**：
   - `short_weight_scale = 0.80`（检验 `CTRL` 暴露的多空非对称风险预算在现役 `REGIME_D` 上是否普适有效）；
   - `head_squeeze` 对 `vol_168h` 截面正交化（验证去掉波动率共线后挤空头能否真正打败统一减空 `CTRL`）；
   - `p32_tcn_ca` 独立 `cs_zscore` 解锁自检（验证 `0.1004 RankIC` 解除 `±0.20%` 幅度塌缩后能释放出多少真实夏普）。

### 0.3 8 小时严格预算表（计划总墙钟 ~6.2h，零 GPU）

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

---

## 1. Step 0：合入 Phase 32 与阶段登记（~0.3h CPU）

1. 核验 `origin/feat/p32-arch-asym-seq-tranche` tip 恰为 `0a5ce73`（代码冻结 `16a0e9c`），以 `--no-ff` 合入 `main` 并推送 `origin/main`。
2. 从新 `main` 切出 `feat/p33-smallcap-perp-maker`，将本三件套原样存入 `docs/PHASE33_TASK_SPEC.md`、`docs/phase33_matrix.yaml`、`docs/PHASE33_README_GLM_PROMPT.md`。
3. 创建 `docs/PHASE33_REGISTER.md`（完整记录第 0.1 节书面裁定、全部口径 `K33-1 ~ K33-10` 与预算表）。
4. 在 `src/indep_ai/dsr.py` 的 `PHASES` 尾部追加 `("p33_", "阶段三十三")`（并同步既有的注册锁测试断言）。

---

## 2. Track 1：纯永续 3 支柱瘦身（`carry.enabled: false`）与千 U 真实币安逐币过滤器（~1.8h CPU）

### 2.1 Track 1A：`carry.enabled: false` 纯永续 3 支柱（口径 `K33-1`）

1. **精确工程实现（零改动 `src/carry/`，默认 `True` 逐字节零回归）**：
   - 在联合层配置 `carry` 段新增默认键 `enabled: true`（`QuadParams` / `TriPillarAccount` / `QuadAccount` 接受可选参数 `carry_enabled: bool = True`；缺省或 `True` 时代码路径与 Phase 32 逐字节完全一致！）。
   - 当 `carry_enabled == False` 时：
     - `TriPillarAccount` / `QuadAccount` 跳过 `self.carry.on_hour_begin / on_decided / on_open_reduce / on_open_increase / on_settled / on_hour_end` 六个钩子，保持 `self.carry` 初始空仓态（零现货买入、零永续空头对冲、零手续费、零资金费）；
     - 账本列结构保持不变，强断言 `carry_pnl == 0.0`、`spot_notional == 0.0`、账务恒等式误差 `≤ 1e-13`，100% 现金留在 `usdt_cash` 充当三支柱（`AI + CTA + OI_Rev`）的统一 U 本位永续保证金池！
   - 保持 `Q_v3` 的哑铃底座完全不变（`oi_dvol_gate_min_pct: 0.33`、`cta_inverse_r_scale: true`、`margin_guard_mode: all_perp_deleverage`、`internal_netting: true`、`maker_fill_model: bar_touch_fallback`）。
2. **连续数量双窗对照（4 场，同时覆盖 `0.08%` Taker、`0.03%` 触价 Maker 与 `0.02%` 币安 VIP0 触价 Maker！）**：
   - **VIP0 Maker 口径（口径 `K33-2`）**：复用 `quad_pipeline.py` 已有的 `cost.maker.perp_one_way` + `maker_fill_model: bar_touch_fallback`，新增 VIP0 档 `perp_one_way: 0.0002`（`0.02%`；回退仍按 `perp_taker_one_way: 0.0008`，现货 `spot_one_way: 0.00075` 保留供 `Q_v3` 公平对比）。
   - 运行 2 场连续 `Q_v3_perp` 配置（`configs/joint/p33_q3_perp_recent.yaml` 913d + `configs/joint/p33_q3_perp_5y.yaml` 5Y 1,918d，另在每场输出 `0.02%` VIP0 触价 Maker 读数，直接与 `p29_q3_barbell` / `p29_q3_best_mk` / `p29_q3_best_5y` 及 `Q_v3` 的 `0.02%` 触价 Maker 只读对照并列！）。

### 2.2 Track 1B：真实币安 U 本位永续逐币过滤器引擎（口径 `K33-3`）

1. **静态确定性规格模块 `src/joint/exchange_filters.py`（零外网请求、纯函数、受 AST 隔离允许）**：
   - 定义不可变数据类 `SymbolFilter(min_notional: float, qty_step: float | None)`；
   - 内置两套事前锁定规格档（全部基于币安 U 本位永续真实公开规格，键支持 `BTC/USDT:USDT` 与 `BTCUSDT` 规范化映射）：
     - **`binance_usdm`（基准实盘档）**：
       - `BTC/USDT:USDT`: `min_notional = 100.0`, `qty_step = 0.001`
       - `ETH/USDT:USDT`: `min_notional = 20.0`, `qty_step = 0.001`
       - `BNB/USDT:USDT`: `min_notional = 5.0`, `qty_step = 0.01`
       - `SOL/USDT:USDT`: `min_notional = 5.0`, `qty_step = 0.01`
       - `BCH/USDT:USDT` / `LTC/USDT:USDT` / `AAVE/USDT:USDT` / `TAO/USDT:USDT`: `min_notional = 5.0`, `qty_step = 0.001`（或 `0.01`：`AAVE/LTC 0.01`、`BCH/TAO 0.001`）
       - `LINK/USDT:USDT` / `AVAX/USDT:USDT` / `UNI/USDT:USDT` / `DOT/USDT:USDT` / `APT/USDT:USDT` / `NEAR/USDT:USDT`: `min_notional = 5.0`, `qty_step = 0.1`
       - `XRP/USDT:USDT` / `ADA/USDT:USDT` / `DOGE/USDT:USDT` / `TRX/USDT:USDT` / `SUI/USDT:USDT` / `TON/USDT:USDT` / `WIF/USDT:USDT` / `ENA/USDT:USDT` / `PEPE/1000PEPE` 等低价高量合约：`min_notional = 5.0`, `qty_step = 1.0`
       - 其余未列名永续合约默认：`min_notional = 5.0`, `qty_step = None`（仅执行 `min_notional = 5.0` 过滤）；
     - **`binance_usdm_u10`（保守压力档）**：同上 `qty_step`，且所有 `min_notional < 10.0` 的山寨币统一抬高至 `10.0 U`（`BTC 100 U` / `ETH 20 U` 不变）。
2. **双层零破坏接入（严禁破坏 `src/cta/` / `src/carry/` / `src/oi_rev/` 隔离与锁定测试！）**：
   - **独立 AI 线 & 联合层 `AiLeg`（在线真离散成交）**：
     - 扩展 `src/indep_ai/execution.py:ExecRules` 与 `DiscreteExecution`，增加可选字段 `symbol_filters: Mapping[str, SymbolFilter] | None = None`（默认 `None` 逐字节不变）及合约名查找；当给出时，每笔成交按该合约专属的 `(min_notional, qty_step)` 执行向零取整与开/加仓最小名义拒单（只减仓享受币安 `reduceOnly` 豁免），并逐合约记下拒单笔数、被拒名义、步长量化差额与残仓小时；
     - 在 `src/indep_ai/backtester.py` 的 `TradingRules`（置于 `PHASE32_TRADING_KEYS` 之前，默认 `None` 并在关闭时从折指纹剔除！）新增 `exchange_filter_profile: str | None = None`（允许 `None / "binance_usdm" / "binance_usdm_u10"`）；
     - 在 `src/joint/quad_pillar.py` 的 `AiLeg` 同步支持 `DiscreteExecution`（当 `rules.phase22` 或 `rules.exchange_filter_profile is not None` 时激活；关闭时逐字节不变！）。
   - **联合账户规则腿（CTA / OI_Rev / Carry）零侵入审计钩子**：
     - 利用 `QuadAccount.note_fill` 已汇总全部四腿成交的现成通道（**零修改 `src/cta/` / `src/carry/` / `src/oi_rev/`**），当 `smallcap_filter_profile` 开启时，对 CTA / OI_Rev / Carry 每一笔真实成交按 `initial_equity` 换算为 USDT 名义并过同一张 `BINANCE_USDM_FILTERS` 规格表，精确输出：
       1. 每条腿、每个重点币种（单列 `BTC/USDT:USDT`、`ETH/USDT:USDT` 与其余币种汇总）的「低于 `minNotional` 笔数/名义占比」与「`stepSize` 量化偏差中位/P95/最大」；
       2. 对规则腿被 `minNotional` 拦下的开仓交易，计算一个**保守实盘修正夏普/年化（剔除被 `minNotional` 拦下的规则腿交易完整盈亏后的保守账户净值）**，与在线离散 AI 腿合在一起给出千 U 真实可执行区间！
3. **千 U 实盘三档本金对比实验（`\$1,000 / \$2,000 / \$3,000 U`，`binance_usdm` 档 + `\$1,000 U` 加测 `binance_usdm_u10` 压力档）**：
   - 在 **近期 913d & 全 5 年 1,918d** 上完整对比 **`Q_v3`（4 支柱含现货）** vs **`Q_v3_perp`（纯永续 3 支柱）** 在 `\$1,000 / \$2,000 / \$3,000 U` 下的：`0.08%` Taker 与 **`0.02%` VIP0 1H 触价 Maker** 净夏普、年化、MDD、最低保证金率、降杠杆次数、AI 腿拒单名义占比与残仓小时、以及 CTA/Carry/OI_Rev/AI 逐币卡单表（重点标红 BTC `\$100` 步长影响）！

---

## 3. Track 2：千 U 专属 AI 腿精简 & Phase 32 遗留线索零重训定论（~1.4h CPU，零 GPU）

### 3.1 Track 2A：千 U 专属 AI 腿结构精简（复用 `outputs/p23_blend_base_v2_r1`，零重训）

1. **新增 1 个默认关闭的纯因果开关（口径 `K33-4`，置于 `PHASE32_TRADING_KEYS` 之前，默认 `0` 从折指纹剔除）**：
   - `trading.exclude_top_adv_k: int = 0`（须为 `>= 0` 整数；缺省 `0` = 关闭，逐字节不变）；
   - 语义：在每个月度币池刷新时，直接按 `universe.py` 已经计算好的严格因果当月 30d ADV 排名（`adv_rank` 升序，只用月初之前的 720 小时，零前视），剔除排名前 `k` 名的大市值合约（当 `k = 5` 时仅在 `Rank 6 ~ 20` 最多 15 个币内做 `cs_demean`、状态机与风控，已持仓若月初进入前 `k` 名则按 `EXIT_POOL` 退池平仓）；`backtester.py` 与 `quad_pillar.py` 的 `AiLeg` 同步支持。
2. **4 场单变量 + 组合零重训实验格（全部在 `REGIME_D` 基线上变动，同时跑：连续数量 + 真实币安 `binance_usdm` 档 `\$1,000 / \$2,000 / \$3,000 U`，覆盖 `0.08%` Taker、`0.03%` Maker 与 `0.02%` VIP0 Maker！落盘 `reports/indep_ai/phase33_smallcap/runs/<cell>/`）**：
   - `p33_ai_base_sc`：现役 `REGIME_D` 对照（连续 + `\$1k/\$2k/\$3k` 币安真实逐币过滤，首次测出 `REGIME_D` 在 BTC `\$100` 步长下的真实千 U 表现！）；
   - `p33_ai_ex_top5`：`REGIME_D` + `exclude_top_adv_k: 5`（仅剔除负贡献 `ADV 1–5`，验证既提夏普又彻底避开 BTC/ETH 步长墙！）；
   - `p33_ai_conc_neff4`：`REGIME_D` + `n_eff: 4.0`, `max_single_weight: 0.20`（保持 `max_gross_leverage: 1.00`, `net_exposure_cap: 0.20` 不变，单笔下单放大 `~1.5×` 消碎单）；
   - `p33_ai_ex_top5_conc`：两项叠加（`exclude_top_adv_k: 5` + `n_eff: 4.0`, `max_single_weight: 0.20`）；
   - `p33_ai_no_halfstep`：`REGIME_D` + `resize_fraction: null`（检验千 U 离散过滤下「一步到位」是否比「半步碎单」更优）。
3. **事前登记门槛 `K_SC_AI33`（满足则具备进入 Track 3 `Q_v3_perp_sc` 资格，同时严防单年份幻觉）**：
   - 在 `\$1,000 U`（`binance_usdm`）与 `\$2,000 U`（`binance_usdm`）两档的 **`0.02%` Maker** 与 **`0.08%` Taker** 下均严格优于 `p33_ai_base_sc`，且 `\$2,000 U` `0.08%` 净夏普提升 `≥ +0.05`（或 MDD 改善 `≥ 1.0%` 且净夏普不降）；
   - 连续数量全 6 时点中位夏普 `≥ 1.176`（不回退），最差时点 `≥ 0.959`；
   - `\$1,000 U`（`binance_usdm`）下被拒名义占比 `< 3.0%` 且低于 `p33_ai_base_sc`；
   - **逐年 / LOYO 防单年检查**：剔除最优单年后的 `LOYO` 净夏普差仍 `≥ 0.0`（杜绝 Phase 32 Track 2 式的 2024 单年幻觉！）。

### 3.2 Track 2B：Phase 32 三项遗留线索的零重训终局裁定（~0.5h CPU，零 GPU）

1. **线索 1 · 多空非对称风险预算开关 `trading.short_weight_scale`（口径 `K33-5`，默认 `1.0` = 关闭）**：
   - 新增默认关闭开关 `trading.short_weight_scale: float = 1.0`（置于 `PHASE32_TRADING_KEYS` 之前；允许 `(0.0, 1.0]`，缺省 `1.0` 时从折指纹剔除且逐字节不变）；
   - 语义：在 `map_targets`（净敞口硬约束 → 波动缩放 → 总杠杆上限）之前，对状态机给出的所有空头初始权重（`w < 0`）统一乘以 `short_weight_scale`，多头权重与 `CLOSE` 不变；`backtester.py` 与 `quad_pillar.py` 同步支持；
   - 单一事前锁定常数实验：`p33_ai_short80_regd`（`REGIME_D` + `short_weight_scale: 0.80`，零搜参，同步跑连续 + `\$2k U` 币安过滤），验证 Phase 32 `CTRL` 的增益是普适规律还是仅限于 `mlp_asym_ls`！
   - 若满足 `K_SC_AI33` 同等标准，亦具备进入 `Q_v3_perp_sc` 资格。
2. **线索 2 · `head_squeeze` 截面去波动率正交化终局诊断（只读零重训，口径 `K33-6`）**：
   - 复用 `outputs/p32_mlp_asym_ls` 已落盘的 `(y_dir, p_sq)` 与 `table.tab` 的因果 `vol_168h`；
   - 在每个决策时点截面内做纯因果截面线性回归残差：$p_{\text{sq}}^{\perp} = p_{\text{sq}} - (\hat{a}_t + \hat{b}_t \cdot \text{vol}_{168h})$（仅用该时点截面内有效成员 `≥ 4`，零跨时点、零前视），再按与 Phase 32 相同的拟合段 80% 分位阈值 $\tau_{\text{fit},80}^{\perp}$ 构造 `p33_asym_sqgate_orth`（单腿 + `50% LGBM + R0_DEF + D`）；
   - 与 Phase 32 `M3 (sqgate)` 和 `CTRL (unif_short)` 正面对比：同时报 `p_sq_orth` 的 OOS AUROC / Top-10% Lift 与最差 1% 空头段损益，**一锤定音回答「挤空头在剥离波动率后还有没有独立交易价值」**！
3. **线索 3 · `p32_tcn_ca` 独立 `cs_zscore` 解锁自检（只读零重训，口径 `K33-7`）**：
   - 复用 `outputs/p32_tcn_ca` 已落盘的 3 组样本外预测，仅切换仓库既有的 `trading.signal_mode: cs_zscore`（采用 Phase 13A2 已登记的无搜索锁定门槛：`entry_thresh: 1.00`, `exit_thresh: 0.25`，其余规则沿用 `p32_tcn_ca`），运行 `p33_tcn_zscore`（覆盖 `0.08%` Taker 与 `0.02%` Maker、UTC 00 与全 6 时点）；
   - **一锤定音回答**：`p32_tcn_ca` 之所以在 Phase 32 只有 `0.44` 夏普，究竟是「幅度塌缩卡死死区」导致（切换 `cs_zscore` 后夏普大幅跃升至 `≥ 1.0`），还是其横截面极值本身就是纯波动率代理（切换后仍 `< 0.8`）——据此直接决定 Phase 34 是否值得再给序列架构投 GPU！

---

## 4. Track 3：千 U 纯永续实盘冠军对抗赛与 `src/paper/` 升级差异清单（~1.0h CPU）

### 4.1 千 U 实盘冠军对抗赛（口径 `K33-8`）

- 比较对象（双窗：`913d` 近期 + `5Y 1,918d`；资金：`连续` + `\$1,000 / \$2,000 / \$3,000 U` 币安 `binance_usdm`；费率：`0.08%` Taker + `0.03%` 触价 Maker + **`0.02%` VIP0 触价 Maker**）：
  1. **机构现役冠军 `Q_v3`**（4 支柱含现货 Carry）；
  2. **千 U 纯永续基线 `Q_v3_perp`**（3 支柱纯永续 `AI + CTA + OI_Rev`，零现货锁仓）；
  3. **条件候选 `Q_v3_perp_sc`**（仅当 Track 2A / 2B 有候选通过 `K_SC_AI33` 时运行，最多 2 组：最优单体过线 AI 改型 + 过线正交项原样叠加，零微调）。
- **千 U 实盘晋级门槛 `K_SMALLCAP_JOINT33`**（决定是否确立独立的**「千 U 实盘专属冠军 `Q_v3_sc`」**，注意不自动推翻机构口径 `Q_v3`，而是为千 U 实盘正式立档！）：
  1. 在 `\$1,000 U` 与 `\$2,000 U`（`binance_usdm` 实盘过滤）下的 **`0.02%` VIP0 触价 Maker** 与 **`0.08%` Taker** 上，913d 与 5Y 双窗净夏普均不逊于 `Q_v3`（且至少在 `\$1,000 U` 净夏普高 `≥ +0.05` 或保守过滤后胜出）；
  2. 最低保证金率中位 `≥ 40%`（相比含现货 `Q_v3` 显著更宽裕）、降杠杆次数 `≤ 3`；
  3. 近期 MDD `≥ -0.125` 且 5Y MDD `≥ -0.135`；
  4. AI 腿在 `\$1,000 U` 下的被拒名义占比 `< 3.0%`，BTC/ETH 步长拒单问题得到明确量化或消除；
  5. 剔除最优单年后的 `LOYO` 净夏普在两窗均保持稳健（无单年幻觉）。

### 4.2 强制综合报告与 `src/paper/` 只读升级差异清单（口径 `K33-9`）

1. **`scripts/compare_phase33.py` → `reports/joint/phase33_smallcap_perp/comparison.{md,json}`**：
   - **首页一页决策摘要**：直接回答千 U 实盘 4 问——（1）砍掉 Carry 做纯永续 3 支柱是赚是亏、省了多少保证金？（2）`\$1,000 / \$2,000 / \$3,000 U` 遇上币安真实 `BTC $100 / stepSize` 到底掉多少夏普、卡在哪几个币？（3）`ADV 1–5` 剔除 / `N_eff=4` 集中 / `short_weight_scale` / `p_sq_orth` / `tcn_ca cs_zscore` 哪项真有效、哪项彻底证伪？（4）千 U 实盘最优配置是什么，以及下一步应直接开盲测还是先补哪一项？
   - **必附完整表格**：
     - `Q_v3` vs `Q_v3_perp` vs `Q_v3_perp_sc`（连续 + `\$1k/\$2k/\$3k U` × `0.08% / 0.03% / 0.02%` 触价 Maker 双窗总表）；
     - 逐币真实交易所过滤卡单表（单列 `BTC/USDT:USDT`、`ETH/USDT:USDT` 与各支柱被拒/量化统计）；
     - Track 2A / 2B 全表（UTC 00 并列全 6 时点中位/最差 + 3 组中位 RankIC + 逐年 `2021–2026` + LOYO 表）；
     - Track 2B 挤空头正交化（`M3_orth vs M3 vs CTRL`）与 `tcn_ca cs_zscore` 专项对照表。
2. **只读模拟盘升级清单 `reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md`**：
   - **只读源码检查** `src/paper/{market_feed,model_freeze,runner,shadow_ledger,reporter}.py`（**绝不修改 `src/paper/`、绝不读取 `outputs/paper_*` 账本或任何 `2026-06-01+` 数据！**），列出将现有 `Q1_GUARD` 模拟盘升级到本轮千 U 纯永续冠军（含 `R0_DEF`、哑铃规则腿、无现货 Carry、Post-Only Maker 追踪与真实逐币步长）的精确文件与字段清单，供 Phase 34 直接施工。

---

## 5. Step 4：单元测试、DSR、Detached-HEAD Gate 1 v4 与清洁收口（~1.7h CPU）

1. **新增单元测试 `tests/test_phase33_smallcap.py`**：
   - `carry.enabled=True`（默认）与旧版逐字节零差；`carry.enabled=False` 时 `carry_pnl == 0.0`、`spot_notional == 0.0`、三支柱恒等式误差 `≤ 1e-13`；
   - `exchange_filters.py`：`BTC $100 / 0.001`、`ETH $20 / 0.001`、山寨 `5 U / 10 U` 逐币取整与拒单、`reduceOnly` 平仓豁免、默认 `None` 与旧 `DiscreteExecution` 逐位一致；
   - `exclude_top_adv_k`：默认 `0` 逐位不变、`k=5` 严格使用因果月初 `adv_rank`（篡改未来 K 线币池零变化）、退池平仓守恒；
   - `short_weight_scale`：默认 `1.0` 逐位不变、`< 1.0` 仅缩放初始空头权重且不改多头与平仓；
   - `p_sq_orth`：纯单截面因果正交化（篡改其他时点样本零变化，残差与截面 `vol_168h` 相关恰为 `0`）；
   - `compare_phase33` 逻辑在合成入库树上完整覆盖。
2. **重生成 DSR 历史体检**：`uv run python scripts/audit_dsr.py`。
3. **封存与零回归核验**：断言全部 Phase 33 新增 JSON 右边界 `≤ 2026-05-31`，零读取盲测/前瞻/模拟盘账本，零改动 `src/cta/` / `src/carry/` / `src/oi_rev/` / `src/judge/` / `src/paper/` 与历史报告。
4. **Detached-HEAD Gate 1 v4 与全量测试**：
   - 在临时 **detached-HEAD worktree** 上运行 Gate 1 v4（强要求 `0 failed / 0 skipped`，Ruff 维持基线 6 条 B905），并跑全量 `uv run pytest -q` 记录精确数字。
5. **收口文档与推送**：
   - 补齐 `docs/PHASE33_REGISTER.md`、`docs/PHASE33_SUMMARY.md`、`AGENTS.md`、`PROGRESS.md`（**严格 `< 1,000` 行**）、`configs/README.md`；
   - 推送 `feat/p33-smallcap-perp-maker` 至 `origin`（保留 `main` 在 P32 合入态，等待研发团队验收）。
