# Phase 13-A2 规格书：AI 线三点精准手术（滑动窗分层加权 + 精简特征 + 截面 Z-score 节流）

## 1. 复盘定位与本轮目标

Phase 13-A 的四组消融已经把独立 AI 线的症结定位到三个具体机制：
1. **接飞刀防线与扩样本有效**：`P13_F1` 把 LUNA 切片减亏 `75.73%`（`-8.17% → -1.98%`），种子方差腰斩（`0.275 → 0.107`），并消除了旧 `P13_BASE` `20.94%` 的早停空仓冬眠问题。
2. **2024–2026 哑火的根因**：无限扩张窗（从 `2020-07` 滚到 `2026-05`）叠加 Top-50 等权训练，让远古体制与 21–50 名尾部山寨币占了训练集主导权重，把模型拉离了 2024–2026 Top-20 主流币的真实定价逻辑（`P13_F1` 在 2021–2023 夏普 `1.72 / 1.76`，在 2023-12~2026-05 掉到 `0.35`）。
3. **`P13_F3` 高信号却低夏普的根因**：`cs_rank_gauss` + 双树集成把全窗 RankIC 拉高 `+20%`（`0.0951 → 0.1140`，ICIR `0.297 → 0.359`），但预测值量纲放大让固定绝对门槛 `entry_thresh = 0.0020` 失效，年化换手炸到 `230.6×`（年手续费拖拽 `18.44%`）；同时 `metrics_5m` 在 2021–2022 缺失严重（最低仅 `10.3%` 覆盖），未进入特征重要性前 15。

本轮在完全相同的 21 折开发验证窗（`2021-03-01 ~ 2026-05-31 23:00 UTC`，`sealed_from = 2026-06-01 00:00:00 UTC`）上，用 **3 组受控实验**逐项验证这三点手术。

---

## 2. 新增默认关闭开关规格（零回归）

全部开关仅加在 `src/indep_ai/` 既有模块内，不新增顶层包，不破坏 AST 隔离：

### 2.1 滑动训练窗（`folds.rolling_fit_months: int | null`，默认 `null` = 原扩张窗）
- 当 `rolling_fit_months` 为正整数 `M`（本轮锁定 `24`）时，第 `k` 折的拟合段起点改为：
  `fold_fit_start = max(folds.fit_start, val_start - M 个自然月)`（使用既有 `add_months(val_start, -M)`）。
- 拟合段右端仍保持 `val_start - purge_hours`（`24h` Purge），验证段仍为 `[test_start - 30d, test_start - 24h]`。
- 前期历史不足 `M` 个月的折自然截断在 `folds.fit_start`（`2020-07-01`），绝不越界。

### 2.2 训练池分层样本加权（`universe.train_tier_weights: {trade_pool: float, extra_pool: float} | null`，默认 `null` = 等权 1.0）
- 仅在 `train_top_n > top_n`（训练/交易币池解耦）时生效，本轮锁定：`trade_pool: 1.0`, `extra_pool: 0.3`。
- 判定严格因果：在每个样本时间戳 `t`，若该合约属于当月因果构建的 **Top-20 交易池**，则样本权重 `w = 1.0`；若仅属于 **21–50 训练扩展池**，则 `w = 0.3`。
- **拟合与早停同权**：`fit` 段将 `sample_weight` 传入 `LGBMRegressor.fit` / `CatBoostRegressor.fit`；`val` 验证段同样传入 `eval_sample_weight`（LightGBM）或 `Pool(..., weight=...)`（CatBoost），确保早停优先保护 Top-20 交易池泛化能力。

### 2.3 扩展特征分组开关（`window.extended_feature_groups: list[str] | null`，默认 `null`）
- 当 `window.extended_features: true` 且 `extended_feature_groups` 为 `null` 时，保持 Phase 13-A 原行为（全部 4 组 20 维：`[btc_rel, cs_rank, basis, micro_5m]`）。
- 当显式指定 `extended_feature_groups: [btc_rel, cs_rank, basis]` 时，**只追加前 3 组共 14 维扩展特征**（总特征数 `28 + 14 = 42` 维），剔除早年大面积缺失的 6 维 `micro_5m` 特征：
  - `btc_rel`（4 维）：`ret_24h_rel_btc`, `ret_72h_rel_btc`, `ret_168h_rel_btc`, `vol_24h_rel_btc`
  - `cs_rank`（6 维）：`cs_rank_ret_24h`, `cs_rank_ret_72h`, `cs_rank_vol_24h`, `cs_rank_qvol_rel_24h`, `cs_rank_taker_imb_24h`, `cs_rank_fund_sum_24h`（沿用 `cs_rank_pool: train`）
  - `basis`（4 维）：`basis_1h`, `basis_24h_mean`, `basis_72h_z`, `mark_index_spread_1h`

### 2.4 量纲无关的截面 Z-score 信号与门槛（`trading.signal_mode: cs_zscore`）
- 在 `trading.signal_mode` 中新增 `"cs_zscore"`（默认仍为 `"raw"`，原 `"cs_demean"` 不变）。
- 在每个 24H 决策时点 `t`，对当月 Top-20 交易池内有有效预测值的合约集合 `S_t`：
  - 若 `|S_t| < 4` 或截面样本标准差 `std(pred over S_t, ddof=1) <= 1e-12`，该时点所有标的标准化信号记为 `0.0`（不新开仓，已持仓按维持门槛自然离场）；
  - 否则计算严格单时间戳截面 Z-score：`z_i = (pred_i - mean(pred over S_t)) / std(pred over S_t, ddof=1)`（仅用 `t` 时刻截面，零跨时间信息）。
- 直接复用现有状态机的 `entry_thresh` 与 `exit_thresh`：本轮锁定 `entry_thresh: 1.00`（约做多最强 16% / 做空最弱 16%，约各 3 个币）与 `exit_thresh: 0.25`（持仓维持死区，防止微弱波动反复翻仓）。
- `rebalance_deadband: 0.03`、`funding_filter_24h_cap: 0.0008`、`crash_guard`、`mtm`、净敞口上限 `0.20`、组合波动目标 `0.15` 全部保持原样不变。

---

## 3. 三组受控消融实验矩阵（全部常数事前锁定）

共用 `outputs/p13a_dev_panels/`（`2020-01-01 ~ 2026-05-31 23:00 UTC`，`sealed_from = 2026-06-01`）、21 折切分、3×3 种子集成、5 档成本与 Top-20 交易池：

| 实验编号 | 配置文件 | 相对基线的受控增量 | 检验假设 |
| :--- | :--- | :--- | :--- |
| **`P13A2_S1`** | `configs/indep_ai/p13a2_s1_roll_weight.yaml` | 基于 `P13_F1`（28 维 + Top-50/20 + `crash_guard` + LGBM Huber），仅开启 `rolling_fit_months: 24` + `train_tier_weights: {1.0, 0.3}` | 滑动窗 + 分层加权能否修复 `2023-12 ~ 2026-05` 哑火，同时保住 2021–2023 高夏普与低方差 |
| **`P13A2_S2`** | `configs/indep_ai/p13a2_s2_pruned_zscore.yaml` | 基于 `P13A2_S1`，追加精简 14 维扩展特征（`[btc_rel, cs_rank, basis]`，总 42 维）+ 截面 Z-score 门槛（`cs_zscore`, `entry: 1.00`, `exit: 0.25`） | 剔除 `micro_5m` 噪声并改用量纲无关 Z-score 死区后，能否在不爆换手的前提下吃下新特征红利 |
| **`P13A2_S3`** | `configs/indep_ai/p13a2_s3_rank_blend_zscore.yaml` | 基于 `P13A2_S2`，仅将目标与模型升级为 `label_mode: cs_rank_gauss` + `model.kind: lgbm_catboost_blend`（双树均传入 `sample_weight`） | 在 24M 滑动窗 + 分层权重 + Z-score 换手节流保护下，`P13_F3` 的 `0.1140` RankIC 能否真正变现为高净夏普 |

---

## 4. 事前登记晋级标准（7 项须同时满足才提名进入 Phase 14 半年盲测）

以 Phase 13-A 已入库的 `P13_BASE`（21 折 0.08% 基准中位夏普 `0.963`、种子极差 `0.275`、LUNA `-8.17%`）为唯一参照：
1. **全窗净夏普提升**：21 折 `0.08%` 基准档中位 Net Sharpe 较 `P13_BASE` 提升 `>= +0.15`（即 `>= 1.113`）；
2. **近期体制不哑火（新增防偏科红线）**：`2023-12 ~ 2026-05` 子时代 `0.08%` 基准档中位 Net Sharpe `>= 0.80`；
3. **种子稳定性**：种子组 Sharpe 极差（`max - min`）低于 `P13_BASE`（`< 0.275`）；
4. **极端崩盘防御**：LUNA 切片（`2022-05-07~18`）较 `P13_BASE` 至少减亏 `40%`；
5. **换手节流红线**：21 折年化单边换手率 `<= 90.0×`（扣除旧基线 21% 空仓假象后的真实合理上限）；
6. **低相关性保持**：与 `T3_ASVOL` 在重叠窗（`2023-12 ~ 2026-05`）上的日收益相关性 `|ρ| <= 0.20`；
7. **工程与封存红线**：Gate 1 全部绿灯且 `max(timestamp) < 2026-06-01` 封存断言 100% 通过。

---

## 5. 附带小修复：Phase 13-B `src/paper/reporter.py` 显示口径

- 在 `src/paper/reporter.py` 的 `open_positions` / `_ai_episodes` 中，当前 AI 腿未平仓持仓的 `last_price` 取自 `part["price"][-1]`（最后一次成交价），导致只成交过一笔的标的最新价显示等于入场价。
- 修复为：传入窗口期末最新行情面板（或从 `result.ai_result` / 最新闭合小时收盘价映射），将未平仓 AI 持仓的 `last_price` 赋值为该标的在窗口期末的最新有效 `close`（仅在缺失时回退至 `part["price"][-1]`）。
- 该修复**纯属看板展示口径，不改动任何账本/盯市/权益计算**；在 `tests/test_phase13b_paper_runner.py` 新增 1 条单测覆盖该行为，并重跑 `reports/paper/q1_guard_status.md` 验证双账本期末权益与上轮逐位一致。
