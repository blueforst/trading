# Phase 27 任务规格书（8 小时精准破局版 v1.0）· 168H/72H 量纲修复、量纲对齐重训与 336H 周期探顶、机会型 Carry 10% 与双周期 AI `Q_v3` 双窗大考

- **文档状态**：研发团队正式预登记规格书（v1.0 · 8 小时版，2026-12-27）
- **前置合并**：先将已全票验收通过的 Phase 26（`feat/p26-slow-statarb-carry` @ `fea659b`）合入 `main` 并推送 `origin/main`，再从最新 `main` 切出 `feat/p27-slow-scale-and-horizon`
- **数据红线（铁律）**：**绝对封存** `2026-06-01` 起全部数据（盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+` **一个字节不读**）。全部面板物理止于 **`2026-05-31 23:00 UTC`**。
- **锁定目录（0 改动红线）**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **绝不重复已证伪路线**：Phase 6 `O1`、Phase 15-A `CS_BASIS`、Phase 19-R `R1/R2/R3`、Phase 24 `mlp_cs_attn` / `capital_blend`、Phase 25 中市值 Rank 21–55 / 4H–8H 短周期、Phase 26 无监督 PCA/OU 统计套利均已彻底证伪，本轮**一概不重复**。
- **8 小时执行节奏**：总规划墙钟 **~5.9 小时**（GPU ~2.65 小时 + 纯 CPU ~3.25 小时，预留 ~2.1 小时安全缓冲）。**每完一轨立即提交并 push 到 `origin/feat/p27-slow-scale-and-horizon`**，所有口径事前锁死，执行侧全程自治跑完，无需中途停机等确认。

---

## 0. 背景、Phase 26 研发终审裁定与本轮四个核心问题

Phase 26 完成了历史级验证并意外挖出两块第一性原理级的高杠杆突破口：
1. **现役 `Q_v2` 完整 5 年全牛熊大考（1,918 天）全面站稳**：`p26_q_v2_5y` 在 `2021-03 ~ 2026-05` 取得 `0.08%` 净夏普 **`1.996`**（年化 `36.62%`、累计 `+415.33%`、5 年 MDD `-12.64%`、触价 Maker `2.100`），配对 Bootstrap 显著完胜 `Q1_GUARD`（`+0.598 [+0.144, +0.977]`）与 `T3_ASVOL`（`+0.971 [+0.378, +1.569]`），穿越 519 / LUNA / FTX 全部稳健，容量上限摸清为 **`673,551 U`**；5 年体制体检证实「CTA 低 $R_t$ 强、Carry/AI 高 $R_t$ 强」的天然宏观杠铃跨周期成立。
2. **突破口 A · 慢周期 AI 量纲错配**：加密横截面预测力从 `4H (0.042) → 8H (0.056) → 24H (0.103) → 72H (0.119) → 168H (0.1464, t=49.6)` 单调暴涨；`p26_h168_blend_28` 在 `150.0×` 换手和 `-63%` 费用拖累下仍打出 `1.580` (`0.08%`) / `1.809` (Maker) 与 `|ρ|(REGIME_D) = 0.606`。根因是 168H 残差 RMSE（`11.18%`）恰是 24H（`4.21%`）的 $\sqrt{7} = 2.66\times$，`blend.py` 把融合预测恢复到了原始尺度，但 `entry_thresh = 0.0020 / exit_thresh = 0.0004` 与 MLP 训练时的 `surrogate_tau = 0.0004` 全部沿用了 24H 数值（缩小了 2.66 倍），导致无意义日度翻仓！
3. **突破口 B · `Carry 10%` 联合账户挤出效应**：`p26_carry_t15_econ10` 独立通过 `K_CARRY26`（5 年 `+29.09%` vs `+25.04%`，MDD `-0.23%`，0 缺线强平），但接入 `Q_v3` 后因 Classic 钱包里每 1 元 Carry 买现货既缩减 1 元 `futures_equity`（减少 `2.2` 杠杆额度）又占 1 元永续空头（共吃 `3.2×` 空间），使 `2.2×` 封顶压缩暴涨 4.25 倍（近期 `8 → 34` 次、5 年 `48 → 89` 次），Carry 多赚 `+2.53%` 却挤掉 CTA+AI `-7.60%`。

**研发团队对 Phase 26 登记全部待确认事项的书面裁定（Step 0 落档）**：
1. 批准将 `feat/p26-slow-statarb-carry`（`fea659b`）合入 `main`；
2. 全部认可 `K26-1 ~ K26-16`（含 `K26-5` 多进程进度外推修正、`K26-12` 按矩阵在 `p26_q_v2_5y` 开 `bar_touch_fallback`）；
3. 正式批准 **`K26-17`**（轧差恒等式断言上限 `NETTING_TOL × max(1, hours / 21912) × max(1, end_equity / 3)`，近期窗不变、40 位十进制验算属正常 float64 舍入、零盈亏影响）；
4. 确认追加 7 `book_check`：Phase 26 规格书引用近期 `0.15%` 为 `2.05` 确系我方四舍五入进位笔误（基线重算 `2.0407`），不改 Phase 26 原结论；Phase 27 全部门禁严格对齐基线真实重算值（`2.041` 与 `2.375`）。

**Phase 27 围绕四个高杠杆第一性原理问题展开（零搜参、全开关默认关闭）**：
- **Q1（Track 1 · 零重训量纲修复）**：直接复用已落盘的 `p26_h168_blend_28` / `p26_h72_blend_28` / `p26_h168_lgbm_pm` 预测，仅把开平仓门槛按物理随机游走尺度 $\sqrt{H/24}$ 还原（或改用无量纲 `cs_zscore` + 严格因果预测平滑 `pred_ema_halflife_days`），能否零 GPU 成本把 `168H` 换手从 `150×` 压回 `≤ 45×` 并一次性通过严苛 `K_SLOW27`？
- **Q2（Track 2 · 量纲对齐重训 168H MLP + `336H` 14 日周期探顶）**：① 在 `168H` 成本感知 MLP 训练时把 `(entry, exit, surrogate_tau)` 同步按 $\sqrt{7}$ 对齐（`0.0053 / 0.0011 / 0.0011`），能否比 Phase 26 错配训练版显著压低换手、压紧极差？② 将时间尺度再推一步到 **`336H`（14 天）**，加密横截面 `RankIC` 是继续攀升还是在 `168H` 见顶？
- **Q3（Track 3 · 闲置保证金机会型 Carry 10%）**：死守 Classic 分离保证金物理（`2.2×` 上限与 `30%` 警戒线一丝不动），仅在账户当前永续杠杆 `≤ 1.00×` 且现货占用 `< 27%` 时才放行 `10%–15%` 机会型 Carry（`≥ 15%` 仍享全额主档），能否在不挤出 CTA/AI 的前提下把 `Carry 10%` 变成联合账户的纯正增量？（另附 1 场独立只读的币安统一保证金 `spot_collateral_ratio: 0.75` 参考，绝不混入主晋级榜。）
- **Q4（Track 4 · 双周期异构 AI `Q_v3` 双窗大考 + 容量审计）**：将过线的慢周期 AI（`Slow_best`，搭配已落盘的 `extra_ai_legs` + `shared_universe: true`）与（若有效）机会型 Carry 接入 `Q_v2`，在 **近期 913 天 + 完整 5 年 1,918 天 + 真实触价 Maker + `1k ~ 1M USDT` 容量审计** 上正面挑战现役 `Q_v2`！

---

## 1. Track 1 · 零重训量纲修复：释放已落盘 `168H / 72H` 金矿（纯 CPU，~40 分钟）

### 1.1 最小默认关闭开关：`trading.pred_ema_halflife_days`（零回归、严格因果）
在 `src/indep_ai/backtester.py`（及 `AiLeg`、`TradingRules`）新增一个**默认关闭（`null`）**的因果预测平滑开关：
- **公式（严格因果，只读过往决策点）**：按合约独立维护 EMA 状态，对决策时刻 $t_k$ 的原始有效预测 $\hat{y}_{t_k,j}$ 与距上一次有效决策点的天数差 $\Delta d = (t_k - t_{\text{prev}}) / 24\text{h}$，
  $$\alpha = 1 - 2^{-\Delta d / H_{\text{ema}}}, \qquad \tilde{y}_{t_k,j} = (1 - \alpha)\,\tilde{y}_{t_{\text{prev}},j} + \alpha\,\hat{y}_{t_k,j}$$
  首期初始化 $\tilde{y}_{t_0,j} = \hat{y}_{t_0,j}$；合约退池或连续缺席超过 `7` 天则重置状态（不跨月沿用陈旧值）；EMA 发生在进入 `cs_demean / cs_zscore` 之前，**绝不读取任何未来值**（零泄漏单测断言：修改 `t > t_0` 的全部未来预测，对 `t <= t_0` 的平滑信号与账本影响严格为 `0.0`）。
- **默认关闭零回归**：`pred_ema_halflife_days: null`（默认不写）时，代码路径、汇总、快照与阶段九 ~ 二十六全部历史运行**逐字节相同**。

### 1.2 预登记 8 个零重训量纲修复格（复用已落盘预测，`Cell27` + `scripts/run_phase27_cells.py`）
全部沿用统一 P0 执行基线、`db03` 死区 `0.03`、`R0_DEF` 防御型外部缩放、`path: D`（`resize_fraction: 0.5`），**5 档成本 × 6 相位全量重放**：

| 格 ID | 复用预测源 | 信号模式 | 开仓 / 维持门槛（物理公式） | 预测平滑 | 路径 / Regime |
|---|---|---|---|---|---|
| `p27_h168_blend_sqrt_d` | `outputs/p26_h168_blend_28` | `cs_demean` | `0.0053 / 0.0011`（$= 24\text{H} \times \sqrt{7}$） | off | D (`0.5×`) / `R0_DEF` |
| `p27_h168_blend_sqrt_ema3` | `outputs/p26_h168_blend_28` | `cs_demean` | `0.0053 / 0.0011` | `ema = 3.0d` | D (`0.5×`) / `R0_DEF` |
| `p27_h168_blend_z100_d` | `outputs/p26_h168_blend_28` | `cs_zscore` | `1.00 / 0.25`（无量纲 $\sigma$） | off | D (`0.5×`) / `R0_DEF` |
| `p27_h168_blend_z125_d` | `outputs/p26_h168_blend_28` | `cs_zscore` | `1.25 / 0.25`（无量纲 $\sigma$） | off | D (`0.5×`) / `R0_DEF` |
| `p27_h168_blend_z100_ema3` | `outputs/p26_h168_blend_28` | `cs_zscore` | `1.00 / 0.25` | `ema = 3.0d` | D (`0.5×`) / `R0_DEF` |
| `p27_h168_pm_sqrt_d` | `outputs/p26_h168_lgbm_pm` | `cs_demean` | `0.0053 / 0.0011` | off | D (`0.5×`) / `R0_DEF` |
| `p27_h72_blend_sqrt_d` | `outputs/p26_h72_blend_28` | `cs_demean` | `0.0035 / 0.0007`（$= 24\text{H} \times \sqrt{3}$） | off | D (`0.5×`) / `R0_DEF` |
| `p27_h72_blend_z100_d` | `outputs/p26_h72_blend_28` | `cs_zscore` | `1.00 / 0.25` | off | D (`0.5×`) / `R0_DEF` |

---

## 2. Track 2 · 量纲对齐 168H 重训 MLP + `336H`（14 日）周期探顶（GPU ~2.65 小时 + CPU ~50 分钟）

### 2.1 零魔改锁定区（不动 `dataset.py` 与 `models_mlp.py`）
- `dataset.py` 已原生支持 `window.hold_hours: 336`，`train_schedule`（`strict_v2`）自动按 `label_reach = 336h` 截断拟合与验证段（`val_days: 30` 扣 14 天隔离带仍留 16 个完整验证日 ≈ 1,920 样本/折，零泄漏），`cost_aware.build_chunks` 原生支持任意天数验证块。
- **GPU 进度外推止损（沿用 Phase 26 修正版 K26-5）**：本次启动新完成的按折标记 ≥ `18` 个时，按 `墙钟 × (189 − 启动前已缓存) / 新完成` 外推，若 > `2.5` 小时则止损停机并保留折缓存，不阻塞其余轨道；`p27_` 同步登记进 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`。

### 2.2 预登记训练场、融合场与零重训格（2 CPU LGBM + 2 GPU MLP + 2 融合 + 4 格）

| 运行 / 格 ID | 周期 | 模型与锁定物理量纲常数 | 执行 / 路径 / Regime | 预计耗时 |
|---|---|---|---|---:|
| `p27_h168_mlp_scaled` | 168H | `mlp_multitask` 28d，单时点 `utc00` (`--workers 3`, `fold_cache`)；**`entry: 0.0053, exit: 0.0011, surrogate_tau: 0.0011`**（$\sqrt{7}$ 对齐），其余同 `p26_h168_mlp_28` | A / `cs_demean` / off | ~80m GPU |
| `p27_h168_blend_scaled` | 168H | 零重训 50/50 融合（`p26_h168_lgbm_28 + p27_h168_mlp_scaled`），`entry: 0.0053, exit: 0.0011` | A / `cs_demean` / off | ~5m CPU |
| `p27_h168_blend_scaled_reg_d` | 168H | 格：复用 `p27_h168_blend_scaled`，`0.0053 / 0.0011` | D (`0.5×`) / `R0_DEF` | ~6m CPU |
| `p27_h168_blend_scaled_ema3` | 168H | 格：复用 `p27_h168_blend_scaled`，`0.0053 / 0.0011`，`ema = 3.0d` | D (`0.5×`) / `R0_DEF` | ~6m CPU |
| `p27_h336_lgbm_28` | 336H | LGBM 28d；`hold: 336, clip: 0.60, purge: 336`；**`entry: 0.0075, exit: 0.0015`**（$\sqrt{14}$ 对齐） | A / `cs_demean` / off | ~10m CPU |
| `p27_h336_lgbm_pm` | 336H | LGBM 36d (+P+M)；同上 `336H` 常数 | A / `cs_demean` / off | ~10m CPU |
| `p27_h336_mlp_28` | 336H | `mlp_multitask` 28d，单时点 `utc00` (`--workers 3`, `fold_cache`)；`hold: 336, clip: 0.60, purge: 336`；**`entry: 0.0075, exit: 0.0015, surrogate_tau: 0.0015`** | A / `cs_demean` / off | ~80m GPU |
| `p27_h336_blend_28` | 336H | 零重训 50/50 融合（`p27_h336_lgbm_28 + p27_h336_mlp_28`），`entry: 0.0075, exit: 0.0015` | A / `cs_demean` / off | ~5m CPU |
| `p27_h336_blend_reg_d` | 336H | 格：复用 `p27_h336_blend_28`，`0.0075 / 0.0015` | D (`0.5×`) / `R0_DEF` | ~6m CPU |
| `p27_h336_blend_z100_d` | 336H | 格：复用 `p27_h336_blend_28`，`cs_zscore 1.00 / 0.25` | D (`0.5×`) / `R0_DEF` | ~6m CPU |

### 2.3 统一慢周期过线判据（`K_SLOW27`，Track 1 的 8 格 + Track 2 的 10 场/格 = 18 候选同池判定）
以下五条全满足算过线；**进 `Q_v3` 另要求种子组极差 ≤ `0.30`**（多者过线取满足全部条件且 `0.08%` 跨组中位净夏普最高者为 **`Slow_best`**）：
1. `0.08%` 档跨组中位净夏普 **≥ `1.20`**；
2. `0.15%` 压力档跨组中位净夏普 **≥ `1.05`**；
3. 近 10 折（`2023-12 ~ 2026-05`）`0.08%` 档净夏普 **≥ `0.90`**；
4. 年化单边换手 **≤ `45.0×`**；
5. 与 24H `REGIME_D`（`p23_blend_best_regime_d`）21 折日收益相关性跨组中位 **`|ρ| ≤ 0.65`**。

---

## 3. Track 3 · 闲置保证金机会型 Carry 10%（零挤出 Classic 方案 + 统一保证金只读参考，纯 CPU ~45 分钟）

### 3.1 严格遵守 Classic 分离保证金物理的新增开关（默认全 `None` / `0.0`，全关零回归）
1. **机会型闲置保证金副档（`CarryRules`，`src/carry/backtester.py`）**：
   - 新增四个默认 `None` 的可选键：`idle_entry_ann_fund`、`idle_exit_ann_fund_7d`、`idle_max_perp_leverage`、`idle_max_spot_weight`（须同时声明或全为 `None`）。
   - **主档不变**：`ann7 ≥ 0.15` 且 `ann3 ≥ 0.15` 的高费率币仍按 `max_positions: 5 / max_total_spot_weight: 0.45` 正常开仓；
   - **机会型副档（零挤出规则）**：在 8H 评估点，先读账户**开盘前当前已持**永续总杠杆 `cur_lev = account.current_perp_leverage()`（定义为全账户已持永续名义 ÷ 当前 `futures_equity`；`futures_equity ≤ 0` 记 `inf`；全因果、只读已持仓）。仅当 `cur_lev ≤ idle_max_perp_leverage (1.00)` 且当前现货总权重（含排队开仓）`< idle_max_spot_weight (0.27)` 时，才放行 `idle_entry_ann_fund (0.10) ≤ ann7, ann3 < 0.15` 的机会型候选（排序在主档之后，且受 `idle_max_spot_weight` 封顶，保证最多只占 3 仓 = 27% 现货）；一旦主档或机会型开仓后的既有持仓出现 `ann7 < idle_exit_ann_fund_7d (0.03)` 或 `ann3 < 0.0`（满 `min_hold_hours: 72`）按常规退出。
   - **经典保证金物理一丝不动**：`futures_equity = usdt_cash + perp_upnl`、`max_futures_leverage: 2.2`、`all_perp_deleverage (2.5× → 2.0×)`、`margin_ratio_floor: 0.30` 全部逐位沿用！
2. **独立只读实盘模式参考开关（`carry.account.spot_collateral_ratio`，默认 `0.0`）**：
   - 仅在 `QuadAccount` 上允许 `0.0 ≤ spot_collateral_ratio ≤ 0.90`（默认 `0.0` = Classic 分离钱包，零回归）；非零时 `futures_equity = usdt_cash + spot_collateral_ratio × spot_market_value + perp_upnl`（模拟真实 Binance Portfolio Margin 统一保证金账户对 Top-15 现货的保守质押折算）。
   - **铁律**：主 `Q_v3` 竞争与晋级门禁**严禁开启** `spot_collateral_ratio`（必须为 `0.0`），仅限 Track 3 末尾那 1 场带 `_ro` 后缀的只读情景参考使用！

### 3.2 预登记 3 场联合运行（串行防 OOM，~30 分钟）
- **`p27_q3_carry_idle`**（近期 913 天，`p24_q_regd_10_net` 仅开机会型 Carry 副档：`idle_entry: 0.10 / idle_exit_7d: 0.03 / idle_max_lev: 1.00 / idle_max_spot: 0.27`）；
- **`p27_q3_carry_idle_5y`**（完整 5 年 1,918 天，`p26_q_v2_5y` 仅开同款机会型 Carry 副档 + 触价 Maker）；
- **`p27_q3_carry_pm75_ro`**（**纯只读情景参考，不进主晋级榜**）：近期 913 天 `p26_q3_carry`（全量 Carry 10%）仅加 `spot_collateral_ratio: 0.75`，用于量化真实 Binance 统一保证金账号下 Carry 10% 的净增益。
- **机会型 Carry 过线判据（`K_CARRY_IDLE`）**：在 Classic 口径下，① 近期 913 天 `0.08%` 净夏普 **> `2.309`** 且累计收益 **≥ `+143.29%`**（或 MDD 浅于 `-11.73%` 且夏普不低于 `2.309`）；② 完整 5 年 `0.08%` 净夏普 **≥ `1.996`** 且 5 年封顶压缩次数 `cap_decisions` 显著低于 `p26_q3_best_5y`（`< 65` 次）。

---

## 4. Track 4 · 双周期异构 AI `Q_v3` 双窗联合大考与容量审计（纯 CPU，~60 分钟）

### 4.1 联合层最小衔接（全关零回归）
- 复用 Phase 25/26 已落盘的 `extra_ai_legs` 与 `shared_universe: true`（允许 `168H` / `336H` 扩展腿与主 `24H REGIME_D` 共用 Top-20 币池，因为 `hold_hours` 不同！）。
- 确保 `AiLeg` 与 `quad_pipeline.py` 正确透传 Track 1 新增的 `trading.pred_ema_halflife_days`（`null` 时零改动）及 `trading.signal_mode: cs_zscore`（已原生支持，补 1 条单测核对 `AiLeg` 与独立 AI 线逐位一致）。

### 4.2 严格条件运行矩阵（串行运行，防 64 GB 内存 OOM）
- 若 `K_SLOW27` 过线（存在满足全部 5 条且种子组极差 ≤ `0.30` 的 `Slow_best`）：
  1. **`p27_q3_dual_ai_05`**（近期 913 天，理想 Maker，内部轧差）：`Q_v2`（`T3 + 1.00× 24H REGIME_D`）+ `extra_ai_legs: [{name: slow_ai, source: Slow_best, budget: "0.50x", shared_universe: true}]`；
  2. **`p27_q3_dual_ai_075`**（近期 913 天，总 AI 预算再平衡对照）：主 24H `REGIME_D` 调至 **`0.75×`**（`0.1125 / 0.1125 / 0.75 / 0.15 / 0.1125`）+ `slow_ai` 保持 **`0.50×`**（总 AI 标称预算 `1.25×`，大幅减少触发 `2.2×` 封顶、主打降回撤提卡玛！）；
  3. **`p27_q3_full`**（仅当 `K_SLOW27` **与** `K_CARRY_IDLE` 双双过线）：上述近期 `0.08%` 夏普更高的双周期配比 + 机会型 Carry 副档合体；
  4. **`p27_q3_best_mk`**（近期 913 天）：所有已跑近期 `Q_v3`（含 `p27_q3_carry_idle` 及上述各场，不含 `_ro`）中 `0.08%` 跨组中位净夏普最高者的 `bar_touch_fallback` 1H 触价回退 Maker 核验；
  5. **`p27_q3_best_5y`**（**完整 5 年 1,918 天** + `bar_touch_fallback`）：胜出 `Q_v3`（若胜出者恰是 `p27_q3_carry_idle` 则直接复用 `p27_q3_carry_idle_5y`、不重复跑）正面硬碰 `p26_q_v2_5y`，完整拆报早期段 / 近期段 / 5 年全期 + 519 / LUNA / FTX 崩盘切片 + 10 天循环区块配对 Bootstrap！
- **Track 4C · 容量审计（`reports/joint/phase27_slow_scale_and_horizon/capacity_audit.{md,json}`）**：
  - 若有新 `Q_v3` 满足全部五条晋级门禁，对其执行与 Phase 26 完全同口径的 `1k / 10k / 100k / 500k / 1M USDT` 平方根冲击容量审计（$Y = 0.50$，标定衰减 ≤ `0.15` 容量上限，对比 `Q_v2` 的 `673,551 U`）；否则如实记录回落到 `p24_q_regd_10_net`（`673,551 U`）。

### 4.3 `Q_v3` 五条晋级门禁（纯开发窗、Classic 分离保证金口径、绝不解封 `2026-06-01+`）
全部基准数字严格对齐 `p24_q_regd_10_net` 与 `p26_q_v2_5y` 的**真实重算值**：
1. **近期 913 天收益与夏普**：`0.08%` 跨组中位净夏普 **> `2.309`**（`2.3087`）且年化收益 **≥ `42.68%`**；
2. **近期回撤或卡玛**：日线最大回撤 **浅于 `-11.73%`**（或卡玛提升 **≥ `+0.30`** 且最大回撤 ≤ `12.0%`）；
3. **近期高成本与触价 Maker**：`0.15%` 档净夏普 **≥ `2.041`**（`2.0407`）且 1H 触价 Maker 档 **≥ `2.375`**（`2.3750`）；
4. **完整 5 年跨时代不退步**：5 年全期 `0.08%` 净夏普 **≥ `1.996`**（`p26_q_v2_5y` `1.9959`）且早期段（`21-03~23-11`）不退步超过 `0.05`（≥ `1.528`）；
5. **安全与工程纪律**：最低保证金率 **≥ `35%`**、近期降杠杆触发 **≤ `6` 次**、游离 HEAD Gate 1 v4 干净通过且封存核验零越界。

---

## 5. 汇总报告、锁同步与一次性游离 HEAD Gate 1 v4（~70 分钟）

1. 横向对比 `src/joint/compare_p27.py` + `scripts/compare_phase27.py` → `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}`：
   - 首页一页直答 **Q1 ~ Q4**；
   - 完整绘制 **「周期定律总表」**（`4H → 8H → 24H → 72H → 168H → 336H` 的 `RankIC / ICIR / RMSE_res / 换手 / 0.08% / 0.15% / Maker / |ρ|(24H)` 演变全景）；
   - 对比 `p26_h168_mlp_28`（24H 门槛训练）与 `p27_h168_mlp_scaled`（$\sqrt{7}$ 对齐训练）的换手 / 极差 / 夏普配对 Bootstrap；
   - 披露 Classic `p27_q3_carry_idle` 相对 `p26_q3_carry` 的 `cap_decisions` 下降与逐支柱归因，单列只读附录展示 `p27_q3_carry_pm75_ro`；
   - 完整输出双窗 `Q_v3` 对 `Q_v2` 的 10 天循环区块 10,000 次配对 Bootstrap（种子 `20261215`，90% 区间）与最新 `dsr_audit`。
2. **必同步既有锁（防 Gate 1 返工铁律）**：
   - `dsr.PHASES` 追加 `("p27_", "阶段二十七")`；`tests/test_phase12a_quad_and_tcn.py` 同步 `JOINT_MODULES` / `P27_JOINT_CONFIGS`；`tests/test_phase16_cost_training.py` 同步 `p27_`；配置索引 `configs/*/README.md` 同步；
   - **所有入库复现用例一律直接写标准装饰器 `@pytest.mark.historical`（严禁用自定义包装函数！）并申请 `production_rule_sources` 夹具**，确保一次过 Gate 1 静态清单对账！
3. **一次性游离 HEAD Gate 1 v4**：先提交全部 `src/`、`tests/`、`configs/` → 游离 HEAD 干净检出跑 1 次 Gate 1 v4（`outputs/_gate1/p27.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）→ 用该记录生成正式 `comparison.{md,json}` 与 `capacity_audit.{md,json}` → 游离 HEAD 跑全量档 → 补 `docs/PHASE27_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p27-slow-scale-and-horizon`。
