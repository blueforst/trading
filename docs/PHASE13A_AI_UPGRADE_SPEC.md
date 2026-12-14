# Phase 13-A 规格书：独立 AI 线特征、币池与风控升级（严守 `2026-06-01+` 盲测封存）

## 1. 背景与待解问题

Phase 12-B 早期历史盲测（`2021-02 ~ 2022-10`，零调参）清晰暴露了当前独立 AI 冠军 `A3`（LightGBM + 28 维纯 OHLCV + Top-20 币池）的三个核心短板：
1. **极端崩盘接飞刀**：2022 年 5 月 LUNA 归零切片（11 天）`B_A3` 单腿暴跌 `-10.03%`，原因是仅看单币 OHLCV 的横截面均值回归模型把脱锚崩盘误判为超跌反弹。
2. **高换手手续费侵蚀**：21 个月盲测中手续费吃掉 `9.55% ~ 10.67%` 毛收益，导致 `B_A3` 基准档 Sharpe 仅 `0.35`（Maker 档 `0.58`）。
3. **小样本高种子方差**：Top-20 币池训练样本有限，导致 3 组种子收益分化剧烈（`g1 +8.49% / g2 +7.79% / g3 -2.02%`）。

本阶段在不采购任何外部数据、不碰 `2026-06-01+` 封存盲测集的前提下，充分挖掘本地 `data_ext/` 已有高价值维度，通过 **4 组事前锁定、零网格搜索**的受控消融逐项验证改进效果。

---

## 2. 严格数据窗与防泄露硬约束

### 2.1 开发验证窗（21 个等长 3 月折）
- **封存红线**：`DEV_SEALED_FROM = 2026-06-01 00:00:00 UTC`。
- **面板读取范围**：`2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`（严格断言 `max(timestamp) <= 2026-05-31 23:00 UTC`）。
- **滚动切分（21 折）**：
  - `fit_start`: `"2020-07-01"`（预留 `2020-01 ~ 2020-06` 满足 180 天上市门槛与 30 天 ADV 预热）
  - `oos_start`: `"2021-03-01"`
  - `oos_end`: `"2026-05-31 23:00:00"`
  - `test_months`: `3`，`n_folds`: `21`（精确 63 个自然月，无零头折）
  - `val_days`: `30`，`purge_hours`: `24`（与 Phase 9–12 严格一致）
- **历史制度一致性**：
  - `metrics_5m` 始于 `2020-09-01`，因此 `2020-07 ~ 2020-08` 的微结构列为 `NaN`——**严禁任何后向填充或跨时间填补**，直接交由树模型原生处理 `NaN`。

### 2.2 架构隔离要求（不破坏 `test_data_ext_isolation.py`）
- `src/indep_ai/` **不得** `import src.data_ext`。
- 在 `src/joint/data_ext_adapter.py` 中新增导出函数 `build_p13a_dev_panels(...)`（入口脚本 `scripts/build_p13a_dev_panels.py`），将以下只读面板导出到 `outputs/p13a_dev_panels/`（不入库、不覆盖 `data/`）：
  1. `panel/`：同构于 `data/panel`，截止 `2026-05-31 23:00 UTC`（复用 Phase 12-B 因果 `volume > 0` 与 `_OLD` 断层拆分规则）。
  2. `aux_panel/`（新增扩展特征面板，按月分区 parquet，主键 `(symbol, timestamp)`，右端严格截止 `2026-05-31 23:00 UTC`），逐小时记录严格因果字段：
     - 来自 `um_premium_index_1h`：`premium_close`、`premium_high`、`premium_low`（均来自该闭合小时 `h`）。
     - 来自 `um_index_price_1h`：`index_close`（该闭合小时 `h` 收盘价）。
     - 来自 `metrics_5m`（仅聚合落在该小时 `[h, h+55m]` 内的 12 条 5m 记录，绝不跨越小时边界，该小时内有效 5m 记录数 `< 6` 则整行微结构字段记 `NaN`）：
       - `m5_oi_close`：该小时最后一条有效 `sum_open_interest_value`；
       - `m5_oi_min_step_chg`：该小时内相邻 5m `sum_open_interest_value` 最小单步涨跌幅（捕捉 5 分钟级连环爆仓尖峰）；
       - `m5_taker_ratio_mean`：该小时内 5m `sum_taker_long_short_vol_ratio` 均值；
       - `m5_taker_ratio_q90_q10`：该小时内 5m `sum_taker_long_short_vol_ratio` 的 90 分位减 10 分位（还原被 1H 均值抹平的 91.64% 盘中方差）；
       - `m5_taker_ratio_skew_proxy`：`(max - median) - (median - min)` / `(max - min + 1e-8)`（盘中多空主动成交尾部不对称性）；
       - `m5_top_ls_acc_close`：该小时最后一条有效 `count_toptrader_long_short_ratio`；
       - `m5_top_ls_pos_close`：该小时最后一条有效 `sum_toptrader_long_short_ratio`；
       - `m5_global_ls_acc_close`：该小时最后一条有效 `count_long_short_ratio`。
- 因果时间索引硬约定：在决策时刻 `t`，`src/indep_ai/dataset.py` 读取 `aux_panel` 时**严格只读 `[t - 168h, t - 1h]`**，与 OHLCV 窗口完全同齐，严禁读取 `t` 及之后任何字段。

---

## 3. 四组受控消融实验设计（全部常数事前锁定，零调参）

所有 4 组实验共用同一套 21 折切分、同一套 3×3 种子集成（`[42,1042,2042]`, `[1024,2024,3024]`, `[2026,3026,4026]`）、同一套 5 档成本独立重放（`0.05% / 0.08% baseline / 0.10% / 0.15% / Maker 0.03%`）、同一套 6 相位日频敏感性，以及同一套 **Top-20 交易池**（`min_adv_usd = 50,000,000`, `min_list_bars = 4320`, `top_n = 20`）。

### 实验 0：`P13_BASE`（对照组）
- 配置：`configs/indep_ai/p13a_base.yaml`
- 规格：与 `A3`（`p11_ai_a3_rb2_ens_fund.yaml`）逐项一致（28 维表格特征、Top-20 训练与交易、LightGBM Huber、资金费过滤 `0.0008`、24H 决策、`cs_demean`、`mtm`、净敞口 `0.20`、组合波动目标 `0.15`），仅将面板与切分切换至 `outputs/p13a_dev_panels/panel` 的 21 折开发窗。

### 实验 1：`P13_F1`（训练/交易币池解耦 + 崩盘/脱锚接飞刀防线）
- 配置：`configs/indep_ai/p13a_f1_pool_guard.yaml`
- 相对 `P13_BASE` 仅增加两项事前锁定改动（新开关默认关闭）：
  1. **训练与交易币池解耦（`universe.train_top_n: 50`, `universe.train_min_adv_usd: 20000000`）**：
     - 拟合段（`fit`）与内部验证段（`val`）使用每月初因果构建的成熟 Top-50（上市 `>= 4320h`、前 30 天 ADV `>= 2,000 万 USDT`、前 7 天缺线率 `<= 5%`、剔除稳定币），样本量扩大至约 2.5 倍以压低树模型种子方差；
     - `cs_residual` 标签在 `fit`/`val` 内部对当月活跃训练池去均值；
     - **测试段预测、横截面去均值与交易回放严格保持原 Top-20 交易池（`min_adv_usd = 50M`）**，确保流动性与成交现实性零妥协。
  2. **因果崩盘/脱锚接飞刀防线（`trading.crash_guard.enabled: true`）**：
     - 在决策时点 `t`，仅使用已闭合窗口 `[t - 72h, t - 1h]` 计算以下 3 项指标（缺失则跳过该项）：
       - 24h 收益率 `ret_24h <= -0.25`（单日暴跌 >= 25%）；
       - 72h 高点回撤 `dd_72h = close[t-1h] / max(high[t-72h..t-1h]) - 1 <= -0.35`（3 日回撤 >= 35%）；
       - 标记/指数脱锚度 `|mark_close[t-1h] - index_close[t-1h]| / index_close[t-1h] >= 0.03`（需要 `aux_panel` 的 `index_close`，若缺失则跳过）。
     - 任一条件触发时：**拦截该标的的新开多仓**；若当前持有空仓且信号要求反手做多，则降级为**只平空仓、不开多仓**；已有多仓照常按信号/止损逻辑退出；空头开仓不受此防线限制。

### 实验 2：`P13_F2`（+ 横截面相对语境特征 + `data_ext` 5m 微结构与基差特征）
- 配置：`configs/indep_ai/p13a_f2_rich_features.yaml`
- 继承 `P13_F1` 全部设置，在原有 28 维特征基础上新增 **20 维严格因果扩展特征**（总计 48 维，全部由 `[t - 168h, t - 1h]` 与决策时点 `t` 当期活跃池算出）：
  - **A. 相对 BTC 与全市场横截面语境（10 维）**：
    - `ret_24h_rel_btc`、`ret_72h_rel_btc`、`ret_168h_rel_btc`、`vol_24h_rel_btc`（个币相对 `BTC/USDT:USDT` 同步窗口的差值/比值，比值截断 `[0.1, 10.0]`）；
    - 当期活跃池内横截面百分位排名（`[0, 1]`，仅在 `t` 时刻截面内计算，绝不跨时间）：`cs_rank_ret_24h`、`cs_rank_ret_72h`、`cs_rank_vol_24h`、`cs_rank_qvol_rel_24h`、`cs_rank_taker_imb_24h`、`cs_rank_fund_sum_24h`。
  - **B. 永续溢价与基差维度（4 维，来自 `aux_panel`）**：
    - `basis_1h`（`premium_close[t-1h]`，截断 `±0.05`）；
    - `basis_24h_mean`（最近 24 根 `premium_close` 均值）；
    - `basis_72h_z`（`basis_1h` 相对最近 72 根 `premium_close` 的因果 Z-score，截断 `±5`）；
    - `mark_index_spread_1h`（`(mark_close[t-1h] - index_close[t-1h]) / index_close[t-1h]`，截断 `±0.05`）。
  - **C. 5 分钟微结构聚合维度（6 维，来自 `aux_panel` 的 `metrics_5m` 小时聚合）**：
    - `oi_chg_4h`、`oi_chg_24h`（`m5_oi_close` 4h/24h 变化率，截断 `±0.50`）；
    - `oi_5m_max_drop_24h`（最近 24h 内 `m5_oi_min_step_chg` 的最小值，捕捉 5 分钟级连环爆仓）；
    - `taker_5m_tail_imb_24h`（最近 24h `m5_taker_ratio_q90_q10` 均值，还原盘中极端冲击波动）；
    - `ls_smart_retail_div_24h`（最近 24h `log(m5_top_ls_acc_close / m5_global_ls_acc_close)` 均值，大户与散户多空分歧）；
    - `ls_top_pos_chg_24h`（`m5_top_ls_pos_close` 24h 变化率，截断 `±0.50`）。

### 实验 3：`P13_F3`（Rank-Target + LightGBM/CatBoost 异构双树集成）
- 配置：`configs/indep_ai/p13a_f3_rank_blend.yaml`
- 继承 `P13_F2` 全部特征、币池与防线，仅做 1 项模型/目标升级（零超参网格搜索）：
  - **横截面排序高斯化目标（`window.label_mode: cs_rank_gauss`）**：在每个 4H 决策时点 `t` 的活跃训练池内，将有效标签映射为均匀分位 `u ∈ (0, 1)` 再经截断标准正态分位函数 `clip(Φ^{-1}(u), -2.5, 2.5)` 乘以折内 `fit` 段标签横截面标准差中位数（保持预测输出与现有 `entry_thresh = 0.0020` 量纲可比，不额外调交易阈值）。
  - **异构双树集成**：在 3 组种子内部，每组同时训练 3 种子 LightGBM（沿用 `B2` 锁定超参）+ 3 种子 CatBoost（沿用 `B3` 锁定超参），分别在决策时点 `t` 的 Top-20 交易池内做横截面去均值后，按 `50% LGBM + 50% CatBoost` 等权合成最终预测进入状态机。

---

## 4. 必须输出的诊断与对比报告

生成 `reports/indep_ai/phase13a_ai_upgrade/comparison.md` 与 `comparison.json`，必须包含：
1. **21 折全窗（`2021-03 ~ 2026-05`）总表**：`P13_BASE` / `P13_F1` / `P13_F2` / `P13_F3` 的 5 档成本 Net Sharpe（3 组种子中位数与 `[min, max]` 区间）、Daily MDD、年化收益、年化换手率、总手续费拖拽、RankIC / ICIR、种子组 Sharpe 极差（`max - min`）。
2. **三段时代稳定性拆解（0.08% baseline）**：
   - `2021-03 ~ 2022-11`（牛转熊 + 519/LUNA/FTX）
   - `2022-12 ~ 2023-11`（低波动震荡筑底）
   - `2023-12 ~ 2026-05`（近期多轮切换周期）
3. **三大历史崩盘切片专项审计**：519（`2021-05-12~25`）、LUNA（`2022-05-07~18`）、FTX（`2022-11-06~16`）的切片收益与 `crash_guard` 拦截次数统计。
4. **与规则冠军 `T3_ASVOL` 的日收益相关性**：在 21 折开发窗上计算各实验与 `T3_ASVOL` 的日收益相关系数 `ρ`（确保升级后的 AI 线依然与规则线低相关，`|ρ| <= 0.20`）。
5. **特征重要性 Top-15**（`P13_F2` 与 `P13_F3` 跨折平均 gain 占比），验证新增的 `metrics_5m` / 基差 / 横截面特征是否真正贡献信息而非噪声。

---

## 5. 事前登记晋级标准（用于决定是否进入 Phase 14 盲测）

任一候选（`P13_F1` / `P13_F2` / `P13_F3`）同时满足以下全部条件，才可提名为 Phase 14 一次性解封 `2026-06-01 ~ 2026-11-30` 盲测的候选冠军：
1. 21 折开发窗 `0.08%` 基准档 Net Sharpe（3 组种子中位数）较 `P13_BASE` 提升 `>= +0.15`；
2. 种子组 Sharpe 极差（`max - min`）低于 `P13_BASE`；
3. LUNA 崩盘切片亏损显著收窄（较 `P13_BASE` 至少减亏 40%）；
4. 年化换手率不超过 `1.15 × P13_BASE`；
5. 与 `T3_ASVOL` 的日收益相关性 `|ρ| <= 0.20`；
6. 全部反泄露测试与封存红线测试（`max(timestamp) < 2026-06-01`）100% 绿灯。
