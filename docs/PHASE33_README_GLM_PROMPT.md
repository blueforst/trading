# Phase 33 执行指令书（8 小时纯 CPU 小轮次 · 直接复制发送给 GLM）

你是本项目（`crypto_xs_quant`）的本地执行侧工程师。研发团队已正式验收 Phase 32（`origin/feat/p32-arch-asym-seq-tranche`，tip `0a5ce73`，代码冻结 `16a0e9c`）并发布 **Phase 33（8 小时千 U 级纯永续实盘化与小资金专属增益小轮次）**任务包：

- 规格书原件：`PHASE33_TASK_SPEC.md`（`v1.0-8h-smallcap-perp`）
- 机器可读实验矩阵：`phase33_matrix.yaml`（`v1.0-8h-smallcap-perp`）
- 遵循研究纲领：`docs/RESEARCH_CHARTER_V3.md`

本轮 **100% 纯 CPU、零 GPU 重训**，预计总墙钟 **`~6.2h`**，严守 **8.0 小时硬上限**。请按以下 5 步一次性推进到底，遇规格书已锁定的口径直接执行、不要反问，所有正式实验严格零调参、只跑一次。

---

## 硬红线（全程不得违反）

1. **封存与零外网红线**：开发验证池右边界锁定 `2026-05-31 23:00:00 UTC`；`2026-06-01+` 盲测集、`2026-12-01+` 前瞻封存区与 `outputs/paper_*` 模拟盘账本**零字节读取**；全部新产出 JSON 断言右边界 `≤ 2026-05-31`；严禁发任何外网请求。
2. **分支隔离红线**：严禁修改 `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/` 与 `src/paper/` 核心代码（`paper_upgrade_gap.md` 只读源码盘点）。
3. **默认零回归红线**：全部新开关默认关闭（`carry.enabled: true`、`exchange_filter_profile: null`、`exclude_top_adv_k: 0`、`short_weight_scale: 1.0`）；新 `TradingRules` 字段必须排在 `PHASE32_TRADING_KEYS` 之前且默认关闭时从折指纹剔除；严禁改动任何既有历史行为测试（常规模块/配置/DSR 注册锁按既定方式同步）。
4. **收口分支红线**：Step 0 先以 `--no-ff` 把 Phase 32 合入 `main`；本轮所有新提交留在 `feat/p33-smallcap-perp-maker` 并推送，**不自行把 `feat/p33-*` 合入 `main`**。

---

## Step 0：合入 Phase 32 与阶段登记（~0.3h CPU）

1. 核验 `origin/feat/p32-arch-asym-seq-tranche` tip 恰为 `0a5ce73`（代码冻结 `16a0e9c`），以 `--no-ff` 合入 `main` 并推送 `origin/main`。
2. 从新 `main` 切出 `feat/p33-smallcap-perp-maker`，将本三件套原样存入 `docs/PHASE33_TASK_SPEC.md`、`docs/phase33_matrix.yaml`、`docs/PHASE33_README_GLM_PROMPT.md`。
3. 创建 `docs/PHASE33_REGISTER.md`（原样记入规格书第 0.1 节的 Phase 32 全部 4 条书面裁定、本轮口径 `K33-1 ~ K33-10` 与预算表）。
4. 在 `src/indep_ai/dsr.py` 的 `PHASES` 尾部追加 `("p33_", "阶段三十三")` 并同步对应登记锁。

---

## Step 1：Track 1 — 纯永续 3 支柱瘦身（`carry.enabled: false`）与真实币安千 U 逐币过滤（~1.8h CPU）

1. **纯永续 3 支柱开关（`carry.enabled: true` 默认）**：
   - 在 `src/portfolio/tri_pillar.py`、`src/joint/quad_pillar.py`、`src/joint/quad_pipeline.py` 增加可选开关 `carry_enabled: bool = True`（配置键 `carry.enabled`，默认 `true` 与 Phase 32 逐字节一致）；
   - `false` 时跳过 `self.carry` 全部 6 个小时钩子，强断言 `carry_pnl == 0.0`、`spot_notional == 0.0`、恒等式误差 `≤ 1e-13`，100% 现金留在 U 本位永续保证金池；零改 `src/carry/`。
   - 跑连续双窗 `p33_q3_perp_recent`（913d）与 `p33_q3_perp_5y`（5Y 1,918d），覆盖 `0.08%` Taker、`0.03%` 触价 Maker 与 **`0.02%` 币安 VIP0 1H 触价 Maker**（同时补出 `Q_v3` 的 `0.02%` VIP0 触价 Maker 对照）。
2. **真实币安逐币交易所过滤器 `src/joint/exchange_filters.py`**：
   - 实现静态确定性 `SymbolFilter(min_notional, qty_step)` 与两档规格表 `binance_usdm`（含 `BTC 100 U / 0.001`、`ETH 20 U / 0.001`、Top 22 主流永续真实步长、余币默认 `5 U`）与 `binance_usdm_u10`（山寨默认 `10 U` 压力档）；
   - 扩展 `src/indep_ai/execution.py:ExecRules / DiscreteExecution` 与 `src/indep_ai/backtester.py`（新增 `trading.exchange_filter_profile: null`）以及 `quad_pillar.py` 的 `AiLeg`，实现在线逐币离散成交与 `reduceOnly` 豁免；
   - 在 `QuadAccount.note_fill` 上挂载零侵入规则腿过滤审计（零改 `src/cta/` / `src/carry/` / `src/oi_rev/`），逐币统计所有支柱在 **`\$1,000 / \$2,000 / \$3,000 U`** 下的被拒笔数、被拒名义、`stepSize` 量化偏差（单列 BTC/ETH），并计算剔除被 `minNotional` 拦下之规则腿开仓交易后的保守实盘修正净值！
   - 在双窗（913d + 5Y）× 三档千 U 本金（`\$1k / \$2k / \$3k`，`\$1k` 加跑 `binance_usdm_u10`）× 三档费率（`0.08% / 0.03% 触价 / 0.02% VIP0 触价`）上完整对比 **`Q_v3` vs `Q_v3_perp`**。

---

## Step 2：Track 2 — 千 U AI 腿零重训精简 & Phase 32 遗留线索终局裁定（~1.4h CPU，零 GPU）

### 2A · 千 U 专属 AI 腿结构精简（复用 `outputs/p23_blend_base_v2_r1`）
1. 在 `src/indep_ai/backtester.py`（置于 `PHASE32_TRADING_KEYS` 之前）及 `quad_pillar.py:AiLeg` 新增默认关闭开关 `trading.exclude_top_adv_k: int = 0`（严格用 `universe.py` 当月因果 30d `adv_rank` 剔除前 `k` 大市值，入前 `k` 者按 `EXIT_POOL` 退池）。
2. 在 `reports/indep_ai/phase33_smallcap/runs/<cell>/` 落盘 5 格（均覆盖连续 + `\$1k/\$2k/\$3k` `binance_usdm` + `0.08% / 0.15% / 0.03% / 0.02%` Maker）：
   - `p33_ai_base_sc`（`REGIME_D` 对照）
   - `p33_ai_ex_top5`（`exclude_top_adv_k: 5`）
   - `p33_ai_conc_neff4`（`n_eff: 4.0, max_single_weight: 0.20`）
   - `p33_ai_ex_top5_conc`（两项叠加）
   - `p33_ai_no_halfstep`（`resize_fraction: null`）
3. 按 `K_SC_AI33` 门禁（含 `LOYO` 防单年检查）机械判定。

### 2B · Phase 32 三项遗留线索零重训定论（`reports/indep_ai/phase33_p32_closure/runs/<cell>/`）
1. **非对称空头预算**：新增默认关闭开关 `trading.short_weight_scale: float = 1.0`（仅对 `map_targets` 前状态机的空头初始权重乘比例，`1.0` 逐字节不变），运行 `p33_ai_short80_regd`（`REGIME_D` + `short_weight_scale: 0.80`，连续 + `\$2k` 币安过滤），按 `K_SC_AI33` 检验。
2. **挤空头去波动率正交化**：复用 `outputs/p32_mlp_asym_ls` 的 `(y_dir, p_sq)` 与因果 `vol_168h`，逐时点截面 OLS 残差 $p_{\text{sq}}^{\perp}$ + 拟合段 80% 分位阈值门控，跑 `p33_asym_sqgate_orth` 与 `p33_blend_asym_orth_regd`，对比 Phase 32 `M3` 与 `CTRL`（报 OOS AUROC / Lift / 最差 1% 空头段）。
3. **TCN 独立 `cs_zscore` 解锁自检**：复用 `outputs/p32_tcn_ca`，仅切 `trading.signal_mode: cs_zscore`（`entry_thresh: 1.00, exit_thresh: 0.25`），跑 `p33_tcn_zscore`（`0.08% / 0.15% / 0.03% / 0.02%` Maker + 全 6 时点）。

---

## Step 3：Track 3 — 千 U 纯永续实盘冠军对抗赛与 `src/paper/` 差异清单（~1.0h CPU）

1. 若 Track 2A / 2B 有候选通过 `K_SC_AI33`，将其装入 `Q_v3_perp` 跑双窗（913d + 5Y × 连续 + `\$1k/\$2k/\$3k` × `0.08% / 0.03% / 0.02%` 触价 Maker）得到 `Q_v3_perp_sc`（最多 2 组），与 `Q_v3`、`Q_v3_perp` 正面按 `K_SMALLCAP_JOINT33` 判定是否正式立档「千 U 实盘专属冠军 `Q_v3_sc`」。
2. 编写并运行 `scripts/compare_phase33.py` → `reports/joint/phase33_smallcap_perp/comparison.{md,json}`：
   - 首页严格为一页千 U 实盘决策摘要（直答 4 问）；
   - 附齐双窗多资金多费率总表、逐币（含 BTC/ETH）卡单/步长偏差表、Track 2A/2B 含全 6 时点与 3 组中位 RankIC 表、**`2021–2026` 逐年 + LOYO 表**与 10 日循环区块配对 90% CI（种子 `20261215`）。
3. 只读盘点 `src/paper/`（不改代码、不读任何账本与封存区），产出 `reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md`。

---

## Step 4：单元测试、DSR、Detached-HEAD Gate 1 v4 与清洁收口（~1.7h CPU）

1. 编写并通过 `tests/test_phase33_smallcap.py`（覆盖 `carry.enabled`、`exchange_filters.py` BTC `\$100 / 0.001` 与 `reduceOnly`、`exclude_top_adv_k` 因果性、`short_weight_scale` 默认零差、`p_sq_orth` 单截面因果零泄露、`compare_phase33` 合成树判定）。
2. 运行 `uv run python scripts/audit_dsr.py` 更新 DSR 历史体检。
3. 断言全部 Phase 33 新增 JSON 右边界 `≤ 2026-05-31`，零改动锁定核心包与历史报告。
4. 在临时 **detached-HEAD worktree** 上执行 Gate 1 v4（强要求 `0 failed / 0 skipped`，Ruff 维持基线 6 条 B905），再跑全量 `uv run pytest -q` 记录精确数字。
5. 补齐 `docs/PHASE33_REGISTER.md`、`docs/PHASE33_SUMMARY.md`、`AGENTS.md`、`PROGRESS.md`（确认 `< 1,000` 行）、`configs/README.md`，推送 `feat/p33-smallcap-perp-maker` 至 `origin`（不合入 `main`）并汇报收口摘要。
