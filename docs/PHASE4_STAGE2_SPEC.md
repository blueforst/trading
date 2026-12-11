# PHASE4_STAGE2_SPEC.md — 阶段四 Stage 2：纯规则 CTA v2 与 AI Meta-Labeling 双分支并行规格书

- **基线提交**：`994ab1e`（仓库整理完成，`260 passed`）
- **核心目标**：直接攻克 Stage 1（`P4-Run3` 净夏普 `0.57`、最大回撤 `-38.11%`、毛利 `+98.96%`、手续费 `-42.76%`、已平仓 `1,641` 笔）暴露的两大病根：
  1. **换手与假突破磨损**：20 根 4H Donchian（3.3 天）+ `3×ATR` 止损在震荡市反复被打脸，手续费吃掉 43% 毛利；
  2. **组合波动率偏高**：`37.43%` 年化波动必然对应接近 `-40%` 的回撤。
- **架构纪律**：严格遵守 `AGENTS.md` 三层边界——**共享底座（`src/data/`、`src/judge/`、`configs/base.yaml`）锁定不改**；`src/cta/` 与 `src/meta_ai/` **互不导入**；双分支在完全相同的 3 年 OOS 窗口（`2023-12-01 ~ 2026-11-30`）、四档成本（`0.05% / 0.08% / 0.10% / 0.15%` + 真实资金费率）与统一组合目标波动率口径下同台 PK。

---

## 1. 双分支共享风控升级：因果组合目标波动率缩放

Stage 1 原有三份配置保持 `sizing.vol_target_ann: null`（默认关闭，确保回归逐字节不变）。Stage 2 全部 5 组新实验统一开启组合波动率目标缩放：

- **参数**：
  - `sizing.vol_target_ann: 0.18`（年化目标波动 `18%`）
  - `sizing.vol_lookback_days: 30`（回看过去 30 个完整 UTC 交易日）
  - `sizing.vol_min_days: 20`（不足 20 个完整日时缩放因子取 `1.0`）
  - `sizing.vol_scale_min: 0.25`，`sizing.vol_scale_max: 1.0`（只向下控风险，不放大杠杆）
- **严格因果计算**：
  - 在每个 4H 决策点 $t$，仅使用**严格早于 $t$ 所在 UTC 自然日**的最近 `vol_lookback_days` 个日收盘权益（UTC 23:00 权益序列），计算日简单收益率的样本标准差 $\hat{\sigma}_{\text{day}}$（`ddof=1`），年化为 $\hat{\sigma}_{\text{ann}} = \hat{\sigma}_{\text{day}} \cdot \sqrt{365}$。
  - 若可用完整日数 `< vol_min_days` 或 $\hat{\sigma}_{\text{ann}} \le 10^{-8}$，则 $s_{\text{vol}}(t) = 1.0$；否则：
    $$s_{\text{vol}}(t) = \text{clip}\!\left(\frac{\text{vol\_target\_ann}}{\hat{\sigma}_{\text{ann}}},\; 0.25,\; 1.0\right)$$
  - 将本批新开仓的目标名义权重乘以 $s_{\text{vol}}(t)$，同时将本批决策时点的有效总杠杆上限缩放为 `max_gross_leverage * s_vol(t)`。**不对已有持仓做盘中再平衡**，避免额外换手。

---

## 2. 分支一：纯规则 CTA v2（`src/cta/`，3 组受控消融）

所有新增指标均来自现有 1H 面板（`PANEL_SCHEMA` 已内置 `taker_buy_quote_volume`、`quote_volume`、`funding_rate`），**零外部新数据**，默认全部关闭以保证 Stage 1 配置向后兼容。

### 2.1 新增因果微观结构与体制指标（`src/cta/signals.py`）

在 4H 聚合时同步对 `taker_buy_quote_volume` 求和，在保留的 4H 柱上逐合约严格因果计算：

1. **主动买卖失衡（Taker Delta Ratio）**：
   $$\text{delta\_ratio}_t = \frac{2 \cdot \text{taker\_buy\_quote\_volume}_t - \text{quote\_volume}_t}{\max(\text{quote\_volume}_t,\; \epsilon)} \in [-1, +1]$$
2. **考夫曼效率比（Kaufman Efficiency Ratio, ER）**：窗口 $W_{\text{er}} = 20$（3.3 天）
   $$\text{er}_{20,t} = \frac{|C_t - C_{t-20}|}{\max\!\left(\sum_{j=0}^{19} |C_{t-j} - C_{t-j-1}|,\; \epsilon\right)} \in [0, 1]$$
3. **价格乖离率（防追高，EMA20-ATR 距离）**：
   $$\text{dist\_ema20\_atr}_t = \frac{C_t - \text{EMA}_{20}(C)_t}{\max(\text{ATR}_{14,t},\; \epsilon)}$$
   （$\text{EMA}_{20}$ 按 `ewm_mean(span=20, adjust=False, min_samples=20)` 因果计算。）

### 2.2 新增可选交易规则（`src/cta/backtester.py`，默认均关闭）

1. **止损后冷静期（`rules.cooldown_bars`）**：某合约在某方向触发止损平仓后，冷却 `cooldown_bars` 根 4H 柱（即 `cooldown_bars * 4` 小时内）禁止该合约在**同一方向**重新开仓（反向信号不受限）。
2. **微观结构与体制入场过滤**：
   - `rules.require_delta_confirm: bool = false`：开启后，做多要求 `delta_ratio_t > 0.0`，做空要求 `delta_ratio_t < 0.0`。
   - `rules.min_er_20: float | null = null`：开启后，要求 `er_20 >= min_er_20` 才允许新开仓。
   - `rules.max_extension_atr: float | null = null`：开启后，做多要求 `dist_ema20_atr <= max_extension_atr`，做空要求 `dist_ema20_atr >= -max_extension_atr`。
   - `rules.crowd_multiplier` 允许取 `0.0`（此前验证区间为 `(0, 1]`，扩展为 `[0, 1]`；取 `0.0` 时命中拥挤阈值直接跳过该笔开仓）。
3. **分批止盈 + 推保本（`rules.partial_tp_r: float | null = null`、`partial_tp_frac: float = 0.5`、`move_stop_to_be: bool = true`）**：
   - 建仓时记录初始风险单位 $R = |P_{\text{entry}} - P_{\text{stop,init}}|$，止盈触发价：多头 $P_{\text{tp}} = P_{\text{entry}} + \text{partial\_tp\_r} \cdot R$，空头 $P_{\text{tp}} = P_{\text{entry}} - \text{partial\_tp\_r} \cdot R$。
   - 在每小时事件顺序中，**先判盘中止损（保守优先），未触发止损且尚未执行过分批止盈时再判盘中分批止盈**：
     - 持多 `high >= P_tp`（持空 `low <= P_tp`）→ 以保守限价成交价 $P_{\text{tp}}$ 平掉 `partial_tp_frac`（50%）仓位，扣除平仓费并入现金，剩余 50% 仓位继续持有；
     - 若 `move_stop_to_be=true`，立即将剩余仓位的止损线单调收紧至至少保本位（多头 `stop = max(stop, P_entry)`，空头 `stop = min(stop, P_entry)`）；
     - 同一笔持仓最多触发一次分批止盈；`trades.csv` 按原单口径合并记录该笔交易总 `price_pnl / fee_exit / funding_pnl / net_pnl`，并新增布尔列 `partial_tp_hit` 便于审计。
4. **外部入场权重乘数钩子（供分支二无缝复跑统一账本）**：
   - `run_phase4_cta.py` 支持可选参数 `--entry-multipliers <parquet_path>`，表结构为 `(symbol, signal_time, side, meta_mult)`（`meta_mult ∈ [0, 1]`）。
   - 若提供该文件，在 4H 决策点生成候选开仓指令时，查表将目标权重再乘以 `meta_mult`；若未查到或 `meta_mult <= 0`，则跳过该笔开仓。**`src/cta/` 绝不导入 `src/meta_ai/`，仅通过数据文件解耦。**

### 2.3 分支一受控实验矩阵（3 场，全部锁定常数、零搜参）

| run_id | 相对对照 | 变更项（仅列差异） | 核心假说 |
| :--- | :--- | :--- | :--- |
| `p4s2_cta_r1_slow` | `P4-Run3` | `donchian_window: 60`，`tsmom_lookbacks: [30, 90, 240]`，`k_atr: 4.0`，`cooldown_bars: 6`，`vol_target_ann: 0.18` | 拉长突破周期 + 放宽止损 + 冷静期，砍掉过半换手与手续费 |
| `p4s2_cta_r2_micro` | `R1` | `require_delta_confirm: true`，`min_er_20: 0.20`，`max_extension_atr: 3.5`，`crowd_multiplier: 0.0` | 叠加提阿非罗主动订单流/效率比/费率硬过滤 + 峰哥防追高 |
| `p4s2_cta_r3_partial_tp` | `R2` | `partial_tp_r: 2.0`，`partial_tp_frac: 0.5`，`move_stop_to_be: true` | `+2R` 半仓落袋 + 推保本，验证能否进一步提升 Calmar |

---

## 3. 分支二：AI Meta-Labeling + 因果前向 HMM（`src/meta_ai/`，2 组受控实验）

### 3.1 候选交易池与防过度过滤原则

- **严禁叠罗汉**：分支二**直接接在 Stage 1 `P4-Run3`（高频高召回候选池）之上**，不叠加 R1/R2 的硬规则，让 AI 直接与分支一的纯规则正面交锋。
- **预热期候选样本**：为保证 OOS 第一折（`2023-12-01`）有充足训练样本，先用 `P4-Run3` 同一套规则从 `2023-01-01` 到 `2026-11-30` 生成全期候选交易表（`2023-01-01 ~ 2023-11-30` 仅作 AI 初始训练集，**绝不计入 OOS 绩效**；`2023-12-01 ~ 2026-11-30` 为严格 OOS 评估窗口）。
- **分支解耦实现**：`scripts/run_phase4_cta.py` 支持额外配置 `configs/cta/p4_cta_ls_fguard_fulltrain.yaml`（仅将 `oos_start` 提前至 `2023-01-01` 以导出供 AI 训练的候选交易表到 `outputs/p4_cta_ls_fguard_fulltrain/trades.csv`，**不入库 reports**）。`src/meta_ai/` 只读取该 `trades.csv` + 共享底座 `data/panel` + `data/macro/macro_daily.parquet`，严禁 `import src.cta`。

### 3.2 16 个正交因果特征（全部严格截至 `signal_time` $t$）

所有特征均在 `src/meta_ai/features.py` 中基于 1H 面板聚合的 4H 柱与 22:00 UTC 宏观日线独立计算，全部经 `tests/test_phase4_meta_ai.py` 防泄露扰动测试：

| 信息源类别 | 特征名（共 16 个） | 严格因果定义（$d \in \{+1, -1\}$ 为候选单方向） |
| :--- | :--- | :--- |
| **1. 趋势与结构（4）** | `tsmom_score_signed` | $d \cdot S_t$（18 / 60 / 180 多尺度 TSMOM 合成得分） |
| | `side_sign` | $+1$（多）或 $-1$（空） |
| | `breakout_atr` | 多头 $(C_t - \text{DC\_High}_{20,t}) / \text{ATR}_{14,t}$；空头 $(\text{DC\_Low}_{20,t} - C_t) / \text{ATR}_{14,t}$ |
| | `dist_ema20_atr_signed` | $d \cdot (C_t - \text{EMA}_{20,t}) / \text{ATR}_{14,t}$（追高乖离度） |
| **2. 体制/垃圾时间（4）** | `er_20` | 20 根 4H 柱考夫曼效率比 |
| | `er_60` | 60 根 4H 柱考夫曼效率比 |
| | `atr_pct_rank_180` | 当前 `ATR_14 / C_t` 在过去 180 根 4H 柱（30 天）内的因果百分位秩 |
| | `hmm_chop_prob` | **纯 NumPy 2-态对角高斯 HMM 前向过滤概率** $P(\text{State}_t = \text{chop} \mid \mathcal{F}_t)$（见 3.3） |
| **3. 主动订单流（3）** | `delta_ratio_signed` | $d \cdot (2 \cdot \text{taker\_buy\_qvol}_t - \text{qvol}_t) / \max(\text{qvol}_t, \epsilon)$ |
| | `cvd_div_12` | 12 根 4H（48H）滚动 `delta_ratio` 均值 Z-Score 减去 12 根收益 Z-Score（按 $d$ 签名，捕捉努力无结果背离） |
| | `vol_expansion_20` | $\text{qvol}_t / \text{mean}_{20}(\text{qvol})$（突破量能扩张比） |
| **4. 合约拥挤度（2）** | `funding_signed` | $d \cdot \text{funding\_last}_t$ |
| | `funding_pct_rank_180` | `funding_last` 在过去 180 根 4H 柱内的因果百分位秩（按 $d$ 中心化签名） |
| **5. 跨市场共振（3）** | `btc_trend_align` | $d \cdot S_{\text{BTC},t}$（与 BTC 大盘趋势共振度） |
| | `macro_qqq_z_signed` | $d \cdot \text{QQQ\_z60}_t$（严格 22:00 UTC 对齐） |
| | `macro_vix_z` | $\text{VIX\_z60}_t$（严格 22:00 UTC 对齐） |

### 3.3 因果前向 2-态 HMM（`src/meta_ai/hmm.py`，纯 NumPy，零额外依赖）

- **观测序列**：在 BTC 的 4H 柱上取 3 维观测向量 $x_t = [\text{log\_ret}_t,\; \text{ATR}_{14,t}/C_t,\; \text{er}_{20,t}]$（在每个 Walk-Forward 训练窗口内独立做均值/标准差标准化，参数冻住用于测试期前向递推）。
- **防泄露铁律**：
  1. EM 参数估计**仅在当前折的训练窗内**完成（`n_states=2`, 对角协方差, `max_iter=50`, 固定种子 `42`）；
  2. **标签语义锁定（防 Label Switching）**：训练完后按两个状态内 `er_20` 均值升序排序，强制 `state 0 = chop（低效率震荡态）`，`state 1 = trend（高效率趋势态）`；
  3. **严禁 Viterbi / 前向-后向平滑（Smoother）**：测试期每一步只执行严格递推的 **Forward-Only Filter**：
     $$\alpha_t(k) \propto \mathcal{N}(x_t \mid \mu_k, \Sigma_k) \sum_{j \in \{0,1\}} \alpha_{t-1}(j) A_{jk}$$
     输出 `hmm_chop_prob = \alpha_t(0)`。单元测试必须篡改 $t+1$ 及之后全部 BTC 行情，断言截止 $t$ 的 `hmm_chop_prob` 逐位不变。

### 3.4 Purged Expanding Walk-Forward 与强正则 LightGBM（`src/meta_ai/train.py`）

- **标签**：二分类 $y_i = \mathbb{1}[\text{net\_pnl}_i > 0]$（基准 0.08% 成本 + 真实资金费率下该笔候选交易是否盈利）。
- **折切分（12 折，按自然季度滚动）**：OOS 窗口 `2023-12-01 ~ 2026-11-30` 切成 12 个 3 个月折 $F_1, \dots, F_{12}$。
  - 对第 $k$ 折 `[T_k, T_{k+1})`：
    - **严格 Purge 训练集**：所有满足 `signal_time < T_k` **且** `exit_time < T_k` 的历史已平仓候选单（任何跨越 $T_k$ 边界尚未平仓的单子一律踢出训练集，杜绝未来出场信息泄露）；
    - **测试集**：所有 `T_k <= signal_time < T_{k+1}` 的候选单，用第 $k$ 折模型（含第 $k$ 折 HMM）独立预测盈利概率 $p_i \in [0, 1]$。
- **锁定模型超参（强正则浅树，零搜参）**：
  - `LGBMClassifier(objective="binary", max_depth=3, num_leaves=7, min_child_samples=40, learning_rate=0.03, n_estimators=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1)`。
  - 若某折训练样本 `< 100` 或单一类别，降级输出训练集基础胜率（不允许报错崩溃）。

### 3.5 分支二受控实验矩阵（2 场，经统一账本回放）

将 12 折 OOS 预测拼成完整 `meta_multipliers.parquet`，开启 `vol_target_ann: 0.18` 后经 `run_phase4_cta.py --entry-multipliers` 回放四档成本完整账本：

| run_id | 映射规则（从概率 $p_i$ 到权重乘数 `meta_mult`） | 核心假说 |
| :--- | :--- | :--- |
| `p4s2_ai_a1_filter` | 硬过滤：`1.0` if $p_i \ge 0.38$ else `0.0` | 直接剔除低胜率假突破单，砍换手提夏普 |
| `p4s2_ai_a2_sizing` | 连续软缩放：`clip((p_i - 0.30) / 0.25, 0.0, 1.0)` | 避免硬阈值一刀切，按置信度平滑分配仓位 |

---

## 4. 双分支统一验收与擂台裁决标准（`scripts/compare_phase4_s2.py`）

将 `P4-Run3`（Stage 1 基线）、`R1`、`R2`、`R3`、`A1`、`A2` 与 `BTC 买入持有` 汇总到 `reports/cta/phase4_stage2_dual_branch/comparison.md` / `.json`，额外输出：
1. **核心 OOS 指标表**（总收益、净年化、年化波动、净夏普、Calmar、最大回撤、BTC Beta、已平仓笔数、胜率、盈亏比、Σ价格 PnL、Σ资金费、Σ费用）；
2. **四档成本压力测试表**（`0.05% / 0.08% / 0.10% / 0.15%`）；
3. **分年度净值倍数表**（`2023-12 / 2024 / 2025 / 2026-01~11`）；
4. **AI 分支专项诊断表**：12 折 OOS AUC / Brier Score、预测概率与真实胜率校准分箱（5 档）、被跳过单 vs 放行单的真实胜率与平均净损益、全期 LightGBM 平均特征重要性 Top 10。

**硬性门槛与裁决规则**：
- **Gate 1（工程与防泄露）**：`uv run pytest -q` 全绿（含数据、裁判、CTA v2 与 AI Meta-Labeling / HMM 零前视扰动测试）。
- **防过度过滤硬线**：3 年全样本外已平仓笔数必须 **$\ge 300$ 笔**，低于 300 笔直接标注「交易数不足（未通过）」。
- **Gate 3（实盘候选门槛）**：净夏普 $\ge 1.5$ 且最大回撤 $\le 20\%$ 且交易笔数 $\ge 300$。
- **双分支优胜判据**：AI 分支必须在同等回撤（且 $\ge 300$ 笔）下，**净夏普高于最优纯规则分支至少 `+0.15`** 且 OOS AUC `> 0.53` 才算胜出；否则优先采用纯规则分支。
