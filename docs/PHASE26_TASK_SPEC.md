# Phase 26 任务规格书（12 小时满配版 v2.0）· 干净版 Carry 10%、慢周期 72H/168H 异构 AI、无监督 PCA/OU 统计套利、5 年全历史 `Q_v2/Q_v3` 大考与容量审计

- **文档状态**：研发团队正式预登记规格书（v2.0 · 12 小时版，2026-12-26）
- **前置合并**：先将已验收通过的 Phase 25（`feat/p25-orthogonal-pillars-qv3` @ `6ab5e5f`）合入 `main` 并推送 `origin/main`，再从最新 `main` 切出 `feat/p26-slow-statarb-carry`
- **数据红线（铁律）**：**绝对封存** `2026-06-01` 起全部数据（盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+` **一个字节不读**）。全部面板物理止于 **`2026-05-31 23:00 UTC`**。
- **锁定目录（0 改动红线）**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **绝不重复已证伪路线**：Phase 6 `O1`（OI 空头机制 B）、Phase 15-A `CS_BASIS`、Phase 19-R `R1/R2/R3`、Phase 25 中市值 Rank 21–55 与 4H/8H 短周期均已彻底证伪，本轮**一概不重复**。
- **12 小时执行节奏**：总规划墙钟 **~9.0 小时**（GPU ~2.5 小时 + 纯 CPU ~6.5 小时，预留 ~3 小时安全缓冲）。**每完一轨立即提交并 push 到 `origin/feat/p26-slow-statarb-carry`**，所有口径事前锁死，执行侧全程自治跑完，无需中途停机等确认。

---

## 0. 背景、研发裁定与本轮五个核心问题

Phase 25 用 3.5 小时纯 CPU 排除了中市值 Rank 21–55（`0.10%` 夏普 `0.314`）与 4H/8H 短周期（`0.08%` 夏普 `0.607`、RankIC 塌方），同时在 5 年 Carry 扩容中发现：`p25_carry_econ_5y` 在早晚两个独立周期均显著增收（5 年 `+32.87%` 对 `+25.04%`），但因同时扩至 Top-30 与 `60%` 现货上限，引来了 3 次缺线强平与 60 次保证金减半；此外事前门槛把保证金率错设在了 `40%`（高于基准自身的 `28.36%`）。另一方面，现役冠军 `Q_v2`（`p24_q_regd_10_net`，`2.309 / -11.73%`）迄今只在近 2.5 年（913 天）上验证过；如今 `outputs/p25_dev_carry_5y_panels` 已完整覆盖 5 年（`2020-07-01 ~ 2026-05-31`），正适合把 `Q_v2 / Q_v3` 拉通到 **完整 5 年（1,918 天，涵盖 519、LUNA、FTX、2023 低波、2024 震荡、2025 牛与 2026 回撤）** 做硬核双时代检验！

**研发团队对 Phase 25 登记第 8 节六项事项的书面裁定（Step 0 落档）**：
1. 批准将 `feat/p25-orthogonal-pillars-qv3`（`6ab5e5f`）合入 `main`；
2. `K_CARRY` ⑤ `≥ 40%` 确系我方事前写高，Phase 25 原结果不改判，本轮 Track 1 用自洽门槛验证不碰 Top-30 的干净版 `Carry 10%`；
3. 短周期 8H/4H **正式否决、不另立项降门槛**；流动性参与度硬帽维持默认关闭；`N_eff = 2.9957` 仅作试验池分散度观察；`segments.md` 原始键名保留；统一 P0 基线不改代码默认。

**Phase 26 围绕五个全新核心问题展开（零搜参、全开关默认关闭）**：
- **Q1（Track 1 · 干净版 Carry 10% 成本回本线）**：死守 Top-15 / `45%` 现货上限（零缺线强平、不抢保证金），仅把进场线降至 `10%`，在 5 年早晚双时代能否稳健增收且保持近零回撤？
- **Q2（Track 2 · 慢周期 72H & 168H 完整异构矩阵）**：与 4H/8H 塌方相反，拉长周期至 **72H（3 日）与 168H（7 日）**，对两个周期对称跑完 **LGBM 28d / LGBM 36d (+P+M) / 单时点成本感知 MLP 28d / 异构融合 + `R0_DEF` + D/步长**，检验慢周期能否产出高抗滑点、低换手、与 24H 低相关的全新 AI 支柱？
- **Q3（Track 3 · 无监督统计套利 `src/stat_arb/`）**：经典 Avellaneda–Lee (2010) 滚动 168h PCA 特征组合残差均值回归（含 OU AR(1) 半衰期过滤 s-score 与波动率调整 72H 残差反转基线），在 5 年全窗能否跑出与 CTA 和 AI 双低相关（`|ρ| ≤ 0.30`）的无监督正交收益？
- **Q4（Track 4A · 完整 5 年全牛熊 `Q_v2` 压力大考 + 早期 2021–2023 `T3` 体制独立复核）**：把现役 `Q_v2`（`p24_q_regd_10_net`）、`Q1_GUARD` 原型（`p24_q_base_a3`）与 `T3_ASVOL` 全员拉通到 **完整 5 年（`2021-03 ~ 2026-05`，1,918 天）**，正面检验 `Q_v2` 在 519/LUNA/FTX/2023 低波期的真实抗击打力，并独立核验 Phase 24 在近期段发现的 CTA 反向 $R_t$ 规律在 2021–2023 早期段是否跨周期成立（只读诊断，不反调）。
- **Q5（Track 4B & 4C · 多支柱联合账户 `Q_v3` 双窗验真 + `1k ~ 1M USDT` 容量审计）**：将过线的新支柱接入 `Q_v2`（在 **近期 913 天 + 完整 5 年 1,918 天** 双窗考核），检验能否实现「更高收益 + 更低回撤」，并对现役最强联合原型做 `1k ~ 1M USDT` 平方根市场冲击容量上限审计。

---

## 1. Track 1 · 干净版 Carry 10% 成本回本线（5 年双时代，纯 CPU ~20 分钟）

直接复用已落盘的 5 年纯开发面板 **`outputs/p25_dev_carry_5y_panels`**（`2020-07-01 ~ 2026-05-31 23:00 UTC`，**不重新导出**）与既有 `p25_carry_base_5y`（5 年 `+25.04%`，早期 `+15.40%`，近期 `+8.35%`，MDD `-0.16%`，夏普 `6.364`，最低保证金率 `28.36%`，减半 `10` 次，缺线 `0` 次），**零代码修改、纯配置运行 2 场**：

| 运行 ID | 币池参数 | 规则与配额 | 核心隔离变量 |
|---|---|---|---|
| `p26_carry_t15_econ10` | `top_n: 15`, `min_perp: 50M`, `min_spot: 20M` | `entry_7d/3d: 0.10`, `exit_7d: 0.03`, `max_pos: 5`, `pair_w: 0.09`, `max_spot: 0.45` | **纯隔离 10% 成本回本线**（币池与现货上限与现役完全相同） |
| `p26_carry_t20_econ10` | `top_n: 20`, `min_perp: 30M`, `min_spot: 15M` | `entry_7d/3d: 0.10`, `exit_7d: 0.03`, `max_pos: 6`, `pair_w: 0.08`, `max_spot: 0.48` | 温和扩至优质 Top-20（+1 仓、现货上限仅微增 3 pct） |

### 修正后双时代过线判据（`K_CARRY26`，五条全满足；两场都过取 5 年累计净收益高者为 `Track1_best`）
相对 `p25_carry_base_5y`：
1. **早期段（`2021-03 ~ 2023-11`）** 累计净收益 **严格高于** `+15.40%`；
2. **近期段（`2023-12 ~ 2026-05`）** 累计净收益 **严格高于** `+8.35%`；
3. **5 年全期提升 ≥ `+2.5 pct`** 且 `0.15%` 压力档 5 年累计净收益 **严格高于** `+23.59%`；
4. **5 年日线最大回撤 ≤ `1.0%`**、5 年净夏普 **≥ `4.5`**、缺线强平 **= `0`**、紧急基差退出 **= `0`**；
5. **最低保证金率 ≥ `27.0%`** 且 5 年保证金减半次数 **≤ `25` 次**。

---

## 2. Track 2 · 慢周期 Top-20 完整异构 AI 矩阵：72H & 168H（CPU 40m + GPU 2.5h）

### 2.1 零魔改复用现有底座（不动锁定 `dataset.py` 与 `models_mlp.py`）
- `dataset.py` 已原生支持 `window.hold_hours: 72` / `168`，`train_schedule.split_rows`（`strict_v2`）自动按 `label_reach = max(hold_hours, 24)` 严格截断拟合/验证边界（**零泄漏**）。
- **锁定常数**：
  - **72H 档**：`window.hold_hours: 72`, `window.label_clip: 0.40`, `folds.purge_hours: 72`, `trading.decision_hours: 24`；
  - **168H 档**：`window.hold_hours: 168`, `window.label_clip: 0.50`, `folds.purge_hours: 168`, `trading.decision_hours: 24`；
  - **重要经验（绝不错过异构融合化学反应）**：Phase 23 在 24H 上证明单跑 LGBM 28d (`1.248`) 与单跑 MLP 28d (`1.244`) 都不够耀眼，但两者的异构融合 `BL_28_R1` 暴涨 `+0.31` 到 `1.552` 且极差压到 `0.116`。因此 12 小时预算下，**72H 与 168H 的单时点成本感知 MLP 均为必跑**（受益于 Phase 24 Track 0 的 `execution_watch` 剥离，单场仅 **~70–80 分钟 GPU**！）。
  - 注意：`cost_aware` 单时点 MLP 训练时，辅助头（`ret_4h_res, ret_12h_res, vol_24h, mdd_24h`）窗口固定为 24h，与主头 `72H / 168H` 共存于 `forward_aux_labels(..., window=24)`——**请核对 `pipeline.py` / `cost_aware.py` 传入 `forward_aux_labels` 的 `window` 参数**：若现有代码传 `window=params.window.hold_hours` 导致 72H/168H 辅助头变成 72h/168h 波动率与下行，这是完全合法且与主标签同跨度的设计（`strict_v2` 的 `label_reach` 自动覆盖 `hold_hours`，无任何泄漏），按现有代码原样运行并在登记写明即可，**绝不改 `dataset.py`**！

### 2.2 完整对称实验矩阵（4 场 LGBM CPU + 2 场单时点 MLP GPU + 2 场异构融合 + 8 个零重训格）

| 运行 / 格 ID | 周期 | 模型与特征 | 路径 / 步长 / Regime | 预计耗时 |
|---|---|---|---|---:|
| `p26_h72_lgbm_28` | 72H | LGBM，28 维 | A / `stride=1` / off | ~9m CPU |
| `p26_h72_lgbm_pm` | 72H | LGBM，36 维 (+P+M) | A / `stride=1` / off | ~9m CPU |
| `p26_h72_mlp_28` | 72H | `mlp_multitask` 28 维，单时点 `utc00` 成本感知 (`--workers 3`) | A / `stride=1` / off | ~75m GPU |
| `p26_h72_blend_28` | 72H | 零重训截面 Z-score 50/50 融合 (`h72_lgbm_28 + h72_mlp_28`) | A / `stride=1` / off | ~4m CPU |
| `p26_h72_blend_reg_d` | 72H | 复用 `p26_h72_blend_28` | D (`0.5×`) / `stride=1` / `R0_DEF` | ~1m CPU |
| `p26_h72_blend_s3_reg` | 72H | 复用 `p26_h72_blend_28` | A / `stride=3` / `R0_DEF` | ~1m CPU |
| `p26_h72_lgbm_pm_reg_d` | 72H | 复用 `p26_h72_lgbm_pm` | D (`0.5×`) / `stride=1` / `R0_DEF` | ~1m CPU |
| `p26_h168_lgbm_28` | 168H | LGBM，28 维 | A / `stride=1` / off | ~9m CPU |
| `p26_h168_lgbm_pm` | 168H | LGBM，36 维 (+P+M) | A / `stride=1` / off | ~9m CPU |
| `p26_h168_mlp_28` | 168H | `mlp_multitask` 28 维，单时点 `utc00` 成本感知 (`--workers 3`) | A / `stride=1` / off | ~75m GPU |
| `p26_h168_blend_28` | 168H | 零重训截面 Z-score 50/50 融合 (`h168_lgbm_28 + h168_mlp_28`) | A / `stride=1` / off | ~4m CPU |
| `p26_h168_blend_reg_d` | 168H | 复用 `p26_h168_blend_28` | D (`0.5×`) / `stride=1` / `R0_DEF` | ~1m CPU |
| `p26_h168_blend_s7_reg` | 168H | 复用 `p26_h168_blend_28` | A / `stride=7` / `R0_DEF` | ~1m CPU |
| `p26_h168_lgbm_pm_reg_d` | 168H | 复用 `p26_h168_lgbm_pm` | D (`0.5×`) / `stride=1` / `R0_DEF` | ~1m CPU |

- **GPU 超时保护**：单场 MLP 若跑完前 2 折推算墙钟 > 2.5 小时则止损停机并保留折缓存，不阻塞其余轨道；`p26_` 同步登记进 `tests/test_phase16_cost_training.py` 与 `dsr.PHASES`。

### 2.3 独立过线判据（`K_SLOW`，五条全满足；取满足者中 `0.08%` 净夏普最高且极差 ≤ `0.30` 者为 `Track2_best`）
1. `0.08%` 档跨组中位净夏普 **≥ `1.15`**；
2. `0.15%` 压力档跨组中位净夏普 **≥ `1.00`**；
3. 近 10 折（`2023-12 ~ 2026-05`）`0.08%` 档净夏普 **≥ `0.85`**；
4. 年化单边换手 **≤ `45×`**；
5. 与 24H `REGIME_D` 的 21 折日收益相关性跨组中位 **`|ρ| ≤ 0.65`**。

---

## 3. Track 3 · 无监督统计套利子包 `src/stat_arb/`（5 场 5 年回测 + `R0_DEF` 格，纯 CPU ~90 分钟）

### 3.1 架构隔离要求
新建独立纯规则子包 **`src/stat_arb/`**（`__init__.py`、`universe.py`、`signals.py`、`backtester.py`、`pipeline.py`、`report.py`）：
- **严格隔离**：只导入标准库、`numpy`、`polars`、`src.config`、`src.judge`（**严禁导入其他策略分支、联合层或数据扩展底座，且任何代码/docstring/注释中严禁出现 `src.joint` 或 `src.data_ext` 字面量**）。
- `src/joint/` 单向导入 `src/stat_arb`（同步登记 `JOINT_ALLOWED`）。

### 3.2 三类无监督统计套利信号（严格只读 `[t-168h, t-1h]`，零搜参锁死）
共用 Top-20 成熟月度币池（同独立 AI 线口径）与 `outputs/p13a_dev_panels/panel`：

1. **信号 A · 滚动 PCA 特征组合零截距残差 Z-score（`pca_z`，$K \in \{1, 3\}$）**：
   - 在 `[t-168h, t-1h]` 内对有效柱 ≥ 152 的在池币（$|U_t| \ge 6$）取截断 `±25%` 的 1H 对数收益矩阵 $R_t \in \mathbb{R}^{168 \times N}$，列标准化后做相关矩阵特征分解得前 $K$ 个特征组合收益 $F_t \in \mathbb{R}^{168 \times K}$；
   - **零截距 OLS** $\epsilon_{t,:,j} = R_{t,:,j} - F_t \beta_j$（确保末点累计特质偏离 $X_{t,167,j} = \sum_{u=0}^{167} \epsilon_{t,u,j} \ne 0$），取 $s_{t,j} = \text{clip}((X_{t,167,j} - \mu_{X,j}) / (\sigma_{X,j} + 10^{-8}), -5, 5)$ 并截面去均值 $z_{t,j} = s_{t,j} - \bar{s}_t$。
2. **信号 B · Avellaneda–Lee OU AR(1) 半衰期过滤 s-score（`pca_ou`，$K = 3$）**：
   - 在上述累计残差路径 $X_{t,0..167,j}$ 上拟合 AR(1)：$X_{u} = a_j + b_j X_{u-1} + \eta_u$；
   - **均值回归门控**：仅当 $0 < b_j < 1$ 且半衰期 $\tau_{1/2} = -\ln 2 / \ln b_j \in [6\text{h}, 72\text{h}]$（真正具备 6 小时 ~ 3 天均值回归性质，过滤掉随机游走与趋势发散币！）时，算平稳均值 $\mu_{\text{OU},j} = a_j / (1 - b_j)$ 与平稳标准差 $\sigma_{\text{eq},j} = \text{std}(\eta) / \sqrt{1 - b_j^2}$，取 $s_{t,j} = \text{clip}((X_{t,167,j} - \mu_{\text{OU},j}) / (\sigma_{\text{eq},j} + 10^{-8}), -5, 5)$；不满足门控的币记 $s_{t,j} = 0.0$（不开新仓），最后对非零币做截面去均值。
3. **信号 C · 波动率调整 72H 特质反转基线（`vol_mr`）**：
   - 无矩阵分解噪声的纯对照基准：对过去 72h 收益减去当期币池中位收益后除以 168h 实现波动率并截面标准化，作为纯均值回归对照。

### 3.3 锁定均值回归交易规则（零搜参）
- 空仓 $z \le -1.50$ 开多、$z \ge +1.50$ 开空；持多 $z \ge -0.50$ 平仓、$z \ge +1.50$ 反手；持空 $z \le +0.50$ 平仓、$z \le -1.50$ 反手；
- 逆向资金费负担 ≥ `8 bps/24h` 拦新开；**最大持有超时强平 `max_hold_hours = 168`**（7 天不回归即认赔止损）；
- 72h 波动率倒数定仓（`target_vol_ann: 0.15, n_eff: 6.0`），单币上限 `±15%`，**净敞口硬上限 `±10%`**（近市场中性），20 日组合波动缩放（`0.25 ~ 1.00`），总杠杆上限 `1.0×`，死区 `3%`，退池/缺线 24h 强平，账务恒等式误差 ≤ `1e-12`，输出 5 档成本 + **1H 触价回退 Maker**。

### 3.4 预登记 5 场 + 1 格 5 年回测（`2021-03-01 ~ 2026-05-31`，1,918 天）
| 运行 ID | 信号类型 | 因子数 $K$ | 决策频率 |
|---|---|---:|---|
| `p26_statarb_pca1_24h` | `pca_z` | `1` | `24H` |
| `p26_statarb_pca3_24h` | `pca_z` | `3` | `24H` |
| `p26_statarb_pca3_8h` | `pca_z` | `3` | `8H` |
| `p26_statarb_ou_pca3_24h` | `pca_ou` (半衰期 6–72h) | `3` | `24H` |
| `p26_statarb_vol_mr_24h` | `vol_mr` (无 PCA 基准) | — | `24H` |
| `p26_statarb_best_reg` | 上述 0.08% 最高者 + 外部 `R0_DEF` | 同胜出场 | 同胜出场 |

### 3.5 独立过线判据（`K_STATARB`，五条全满足）
1. 5 年全期 `0.08%` 净夏普 **≥ `0.85`**；
2. 近期段（`2023-12 ~ 2026-05`）`0.08%` 净夏普 **≥ `0.70`**；
3. 5 年日线最大回撤 **≤ `18.0%`** 且 `0.15%` 压力档 5 年净夏普 **≥ `0.55`**；
4. 年化单边换手 **≤ `80×`**；
5. 与 24H `REGIME_D`（21 折全窗）和 `p23_ref_t3_dev`（近期 913 天）的日收益相关性 **均 `|ρ| ≤ 0.30`**。

---

## 4. Track 4 · 完整 5 年全牛熊 `Q_v2` 压力大考、双窗 `Q_v3` 联合验收与 `1k ~ 1M U` 容量审计（纯 CPU ~2.3 小时）

### 4.1 Track 4A · 完整 5 年（`2021-03-01 ~ 2026-05-31`，1,918 天）全历史联合大考（必跑！）
直接复用已落盘的 `outputs/p25_dev_carry_5y_panels`（永续 + 现货 + metrics 全齐，含 COCOS/LUNA 断层改名）与 `p23_blend_base_v2_r1` / `p13a_base` 21 折组级预测（经 K18 尾部子窗闸，声明 `panel_variant` 说明面板起点 `2020-07-01` 与训练面板 `2020-01-01` 同源截短），**把核心联合系统在 1,918 天跨牛熊全历史上一次跑透**（拆报 **早期段 `2021-03~2023-11`**、**近期段 `2023-12~2026-05`**、**5 年全期**、以及 **519 / LUNA / FTX 三大崩盘切片**）：
1. **`p26_t3_5y`**：5 年纯开发窗 `T3_ASVOL`（顺带输出早期段 `2021-03~2023-11` 的 **分支柱因果 Pack M 三分位只读复核表** `reports/portfolio/phase26_t3_5y/pillar_regime_audit_5y.{md,json}`——独立验证 Phase 24 发现的「CTA 低 $R_t$ 强、Carry 高 $R_t$ 强」是否在 2021–2023 早期牛熊期同样成立！只读，绝不调参）；
2. **`p26_q_base_a3_5y`**：5 年全历史 `Q1_GUARD` 原型（`T3_ASVOL` + `0.60×` `p13a_base` + `all_perp_deleverage`）；
3. **`p26_q_v2_5y`**：5 年全历史现役主力 **`Q_v2`**（`T3_ASVOL` + `1.00×` `REGIME_D` + `internal_netting: true` + `all_perp_deleverage` + `bar_touch_fallback` 触价 Maker！）。

### 4.2 Track 4B · 双窗 `Q_v3` 多支柱联合统一账户（严格条件触发，至多 2 进程并发防 OOM）
- 联合层最小扩展（默认关闭，全关零回归）：① `quad_pipeline.py` 允许 `extra_ai_legs` 在 `window.hold_hours != main.window.hold_hours` 时共用 Top-20 币池；② 仅当 `K_STATARB` 过线时在 `quad_pillar.py` 接入可选 `statarb_leg`（预算 `0.50×`，共享 `2.2×` 保证金池、`all_perp_deleverage`、`internal_netting` 与 `bar_touch_fallback`）。
- **条件运行矩阵**（在 **近期 913 天纯开发窗** 对照 `p24_q_regd_10_net`；**胜出的最优 `Q_v3` 另加跑 1 场完整 5 年 `p26_q3_best_5y`** 与 `p26_q_v2_5y` 双时代硬碰硬！）：
  - `p26_q3_carry`（若 `K_CARRY26` 过线）：`Q_v2` 替换 Carry 为 `Track1_best`；
  - `p26_q3_slow`（若 `K_SLOW` 过线）：`Q_v2` 挂载 `slow_ai = Track2_best`（`0.50×` 预算）；
  - `p26_q3_statarb`（若 `K_STATARB` 过线）：`Q_v2` 挂载 `statarb = Track3_best`（`0.50×` 预算）；
  - `p26_q3_full`（若 ≥ 2 轨过线）：全部过线支柱合体；
  - `p26_q3_best_mk`（若任一 `p26_q3_*` 存在）：胜出 `Q_v3` 的 `bar_touch_fallback` 触价 Maker 核验；
  - `p26_q3_best_5y`（若任一 `p26_q3_*` 存在）：胜出 `Q_v3` 在 **完整 5 年窗（`2021-03 ~ 2026-05`）** 对决 `p26_q_v2_5y`（带 `bar_touch_fallback`）！
- **`Q_v3` 晋级门禁（纯开发窗、不触发盲测）**：① 近期 913 天 `0.08%` 净夏普 **> `2.309`** 且年化收益 **≥ `42.68%`**；② 近期 MDD **浅于 `-11.73%`**（或卡玛提升 ≥ `+0.30` 且 MDD ≤ `12.0%`）；③ 近期 `0.15%` **≥ `2.05`** 且触价 Maker **≥ `2.38`**；④ 完整 5 年全期 `0.08%` 净夏普 **≥ `p26_q_v2_5y`** 且早期段（`21-03~23-11`）未退步超过 `0.05`；⑤ 最低保证金率 **≥ `35%`**、降杠杆触发 ≤ `6` 次（近期）、Gate 1 v4 干净通过且封存零越界。

### 4.3 Track 4C · 必跑生产级资金容量与市场冲击审计（`reports/joint/phase26_slow_statarb_carry/capacity_audit.{md,json}`）
对现役最强联合原型（晋级 `Q_v3` 或 `p24_q_regd_10_net`）的 913 天逐笔成交明细，按 **`1,000 U / 10,000 U / 100,000 U / 500,000 U / 1,000,000 U`** 五档资金规模：
- 统计逐笔单量占当小时 1H 市场成交额占比 $p = Q_{\text{order}} / V_{t,s}$（P50 / P95 / P99 / Max，以及 $p > 1\%$、$p > 5\%$ 占比）；
- 按平方根冲击模型 $\text{impact}_{t,s} = 0.50 \cdot \sigma_{1h} \cdot \sqrt{Q_{\text{order}} / V_{t,s}}$（$\sigma_{1h}$ 取前 24h 因果标准差）估算每档额外年化冲击成本与扣冲击净夏普，标定净夏普衰减 ≤ `0.15` 的无衰减容量上限。

---

## 5. 汇总报告、测试锁同步与一次性 Gate 1 v4

1. 横向对比 `src/joint/compare_p26.py` + `scripts/compare_phase26.py` → `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}`，首页直答 **Q1 ~ Q5**，完整披露 10 天循环区块 10,000 次配对 Bootstrap（种子 `20261215`，90% 区间）、最新 `dsr_audit`、5 年全牛熊对比表与容量上限表。
2. 必同步既有锁：`dsr.PHASES` 追加 `("p26_", "阶段二十六")`、`tests/test_phase12a_quad_and_tcn.py` 同步 `JOINT_MODULES` / `JOINT_ALLOWED`（含 `src.stat_arb`）/ `P26_JOINT_CONFIGS`、`tests/test_phase16_cost_training.py` 同步 `p26_`、`tests/test_phase26_compare.py` 入库复现用例申请 `production_rule_sources` 夹具。
3. **一次性游离 HEAD Gate 1 v4**：先提交全部 `src/`、`tests/`、`configs/`（含全部 `configs/*/README.md` 配置索引），在 **游离 HEAD 干净检出** 上跑 1 次 Gate 1 v4（`outputs/_gate1/p26.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）→ 用该记录生成正式 `comparison.{md,json}` → 跑全量档测试 → 更新 `docs/PHASE26_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送。
