# Phase 31A 任务规格书 · v1.0（纯 CPU 并行侦察版：AI 收益归因 + 遗漏信息审计 + 四类独立新盈利机制）

> **设计定位**：严格遵循《研究纲领 v3.0》（`RESEARCH_CHARTER_V3.md`），先用显微镜彻底查清「现役 AI 靠什么赚钱、到底漏掉了什么信息」，同时并行盲筛四类与现有四支柱盈利机制完全独立的新策略——**把 Phase 31B 的网络架构突破建立在硬实证残差之上，绝不盲猜画网络。**
> **并行安全设计**：本轮 **100% 纯 CPU（`CUDA_VISIBLE_DEVICES=""`）、限制 ≤ 4 线程、零新增外部下载、零改动任何既有 `src/` 模块与文档**，在**独立 `git worktree`**（基于 `origin/main = fd5bf35` 开分支 `feat/p31a-alpha-attrib-and-new-pillars`）中与正在收尾的 Phase 30 **完全无冲突并行运行**（预计墙钟 **~2.5 ~ 4.0 小时**）。
> **绝对红线**：封存盲测集（`2026-06-01 ~ 2026-11-30`）与实盘前瞻区（`2026-12-01+`）**100% 零字节读取**；严禁导入 `src.data_ext`（只读本地已导出面板）；严禁修改锁定区与既有分支代码；零调参、每个新支柱候选只跑一次。

---

## 0. 并行隔离规范（与正在运行的 Phase 30 零冲突）

1. **独立工作树**：从主仓库执行 `git worktree add ../trading_p31a -b feat/p31a-alpha-attrib-and-new-pillars origin/main`，全程只在 `../trading_p31a` 中开发与运行，绝不触碰 Phase 30 所在工作目录。
2. **文件边界（100% 增量文件，合并零冲突）**：
   - 全部新增代码收敛于全新隔离研究包 **`src/alpha_lab/`**（`__init__.py`、`attribution.py`、`residuals.py`、`pillars_engine.py`、`pillars_strategies.py`、`compare_p31a.py`）；
   - 新增入口脚本 `scripts/run_phase31a_attrib.py`、`scripts/run_phase31a_pillars.py`、`scripts/compare_phase31a.py`；
   - 新增配置目录 `configs/alpha_lab/`、测试 `tests/test_phase31a_*.py`、报告目录 `reports/alpha_lab/phase31a_scout/`、原件与登记 `docs/PHASE31A_*`；
   - **本轮不修改任何既有 `src/*`、`tests/*`、`AGENTS.md`、`PROGRESS.md`**（归并 `main` 后再统一补录汇总文档，确保与 Phase 30 合入 `main` 时零冲突）；
   - **AST 隔离要求**：`src/alpha_lab/` 绝不导入 `src.data_ext`、`src.paper`，绝不在源码中提及 `basis_ls` / `stat_arb` / `macro_timing`（确保既有双向隔离单测全绿）；`src/alpha_lab/pillars_*.py` 仅依赖 `src.config`、`src.data`、`src.judge` 与本包自身（不导入 `src.indep_ai`）。
3. **硬件与磁盘隔离**：
   - 运行所有脚本前固定环境变量：`CUDA_VISIBLE_DEVICES=""`、`POLARS_MAX_THREADS=4`、`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`；
   - 通过 `--outputs-root <主仓库绝对路径>/outputs` 只读既有面板（`p13a_dev_panels`、`p25_dev_carry_5y_panels`、`p23_dev_batch2_panel`、`p29_dev_batch3_panel`）与既有历史预测（`p23_*` / `p28_*`）；本轮新产物全部落盘到 `<outputs-root>/p31a_*`，绝不写入 `p30_*` 或 `_gate1/p30.json`。

---

## 1. Track 1：AI 收益来源全维度归因与「遗漏信息」残差法医审计（纯只读 CPU，~0.8h）

### 1.1 审计对象（全部基于 21 折 5.25 年开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 天）
只读加载已落盘的组级预测、账本明细与 28 维特征表：
- `p23_lgbm_base_v2`（纯 28 维 LGBM 单腿）
- `p23_mlp_base_v2`（纯 28 维成本感知 MLP 单腿）
- `p23_blend_base_v2_r1`（裸 50/50 融合 `BL_28_R1`）
- `p23_blend_best_regime_d`（现役 24H AI `REGIME_D`）
- `p28_mh_24_168_7030`（现役多周期 AI 冠军 `MH_7030`）
*(脚本同时支持 `--extra-run <run_id>`，供 Phase 30 落地后 1 分钟补扫 `p30_mlp_film_ctx`！)*

### 1.2 解剖 A：盈利行为与交易账本拆解（弄清 AI 到底靠什么赚钱）
对 `BL_28_R1`、`REGIME_D`、`MH_7030`（三个集成组取中位，基准 0.08% 档）从逐笔成交 / 逐小时持仓账本精确拆解四张实证表：
1. **多空腿拆解**：多头 vs 空头各自的纯价差 PnL、资金费净额、手续费、净 PnL 占比、胜率与盈亏比（回答：到底靠做多强势币还是做空弱势/高费率山寨币赚钱？）。
2. **持仓生命周期收益曲线（Holding Horizon Attribution）**：按单币连续同向持仓天数切片（`Day 1`、`Day 2–3`、`Day 4–7`、`Day 8+`），统计每段持仓天数内的日均边际 PnL、总净利占比与平均换手贡献。
3. **市值 / 流动性层级归因**：按当月 Top-20 交易池的因果 30D ADV 排名分成 **Tier 1（Rank 1–5 大盘主力）**、**Tier 2（Rank 6–12 中坚币）**、**Tier 3（Rank 13–20 尾部山寨）**，分别统计平均名义敞口占比、多空净利贡献与总净利占比。
4. **市场状态归因**：按当日 BTC 收益与全池广度将 1,918 天划为 6 个状态——`大涨日 (BTC > +2.5%)`、`温和上涨 (+1% ~ +2.5%)`、`横盘震荡 (|BTC| ≤ 1%)`、`温和下跌 (-2.5% ~ -1%)`、`暴跌日 (BTC < -2.5%)`，以及重叠单列 **`V型逼空反转日`（前 7 日 BTC 累计 < −5% 且当日 Top-20 上涨占比 ≥ 75%）**，报告各状态天数、日均收益（bps）与累计 PnL 贡献。

### 1.3 解剖 B：28 维特征行为族归因（弄清模型内部究竟学了哪几种金融行为）
将 `TABLE_FEATURES` 28 列划为 5 个互斥行为族：
- **`F_MOM_REV`**（动量与短期反转）：`ret_4h`, `ret_12h`, `ret_24h`, `ret_72h`, `ret_168h`, `pos_in_168h`
- **`F_VOL_RANGE`**（波动率与振幅）：`vol_12h`, `vol_24h`, `vol_72h`, `vol_168h`, `mom_vol_24h`, `mom_vol_72h`, `mom_vol_168h`, `hl_mean_12h`, `hl_mean_24h`, `hl_mean_168h`
- **`F_FUNDING`**（资金费拥挤）：`fund_sum_24h`, `fund_sum_72h`, `fund_sum_168h`, `fund_last_nonzero`
- **`F_VOLUME`**（成交量异动）：`qvol_rel_4h`, `qvol_rel_24h`, `qvol_rel_24h_std`
- **`F_ORDERFLOW`**（主动买卖失衡）：`taker_imb_4h`, `taker_imb_12h`, `taker_imb_24h`, `taker_imb_72h`, `taker_imb_168h`

对 `p23_lgbm_base_v2`、`p23_mlp_base_v2`、`BL_28_R1`、`MH_7030` 的样本外横截面去均值预测 $\hat{s}_{i,t}$ 与实际持仓权重 $w_{i,t}$：
1. **信号成分解释度**：计算 28 个单特征与 5 个行为族对 $\hat{s}_{i,t}$ 的逐截面平均 Spearman 相关系数（带方向，一眼看出是做动量延续还是短期反转！）与全期/早期/近期增量 $R^2$（Drop-one-group $\Delta R^2$）；
2. **线性暴露 PnL vs 非线性交互 PnL 拆解**：在每个决策日 `t` 上把实际持仓权重 $w_{i,t}$ 对 5 个行为族的截面标准化因子做岭回归投影（$\lambda = 10^{-2}$ 防共线），拆出 **5 个行为族各自驱动的税前 PnL 占比** 以及 **纯非线性/交叉交互驱动的剩余 PnL 占比**！

### 1.4 解剖 C：「遗漏信息」残差法医扫描（核心：直接锁定 Phase 31B 网络设计方向！）
- **残差定义**（UTC 00:00 截面，双口径并报）：
  1. **标准化残差** $e^{(z)}_{i,t} = z_t(y^{\text{res}}_{i,t}) - \rho^{\text{hist}}_t \cdot z_t(\hat{s}_{i,t})$（其中 $\rho^{\text{hist}}_t$ 仅用严格早于 `t` 的已完成历史折截面相关性均值，冷启动折用 `0.10`）；
  2. **最惨 10% 错单日残差**（取 `BL_28_R1` 与 `REGIME_D` 日收益最差 10% 的 192 个交易日，专门查「模型栽跟头的时候到底漏看了什么！」）。
- **四类「现役 28 维表格天生看不见」的 16 项严格因果信息探针**（全部在 `≤ t` 已闭合 K 线上计算，严禁未来泄漏，须通过篡改 `≥ t` 行情的零变化单测！）：
  - **缺口族 G1 · K 线路径形态动力学**（从 `p13a_dev_panels/panel` 的 1H 原始序列构造）：
    1. `path_efficiency_24h` = `|ret_24h| / (sum_{1..24}|r_1h| + 1e-8)`
    2. `path_upper_wick_24h` = `(max_high_24h - close_t) / (max_high_24h - min_low_24h + 1e-8)`
    3. `path_lower_wick_24h` = `(close_t - min_low_24h) / (max_high_24h - min_low_24h + 1e-8)`
    4. `path_skew_24h` = 过去 24 根 1H 对数收益的样本偏度
    5. `path_vol_accel_24h` = 最近 6H 成交额均值 ÷ 前 18H 成交额均值（截断 `[0.1, 10.0]` 后取 `log`）
  - **缺口族 G2 · 跨币种领涨-滞后与动态 Beta 结构**（从 `p13a_dev_panels/panel` 构造，168H 滚动 OLS `β_i` 截断 `[0.2, 2.5]`）：
    6. `xlag_btc_beta_resid_24h` = `ret_24h(i) - beta_btc_168h(i) * ret_24h(BTC)`
    7. `xlag_btc_lead4h_gap` = `beta_btc_168h(i) * ret_4h(BTC) - ret_4h(i)`
    8. `xlag_eth_lead4h_gap` = `beta_eth_168h(i) * ret_4h(ETH) - ret_4h(i)`
    9. `xlag_corr_btc_168h` = 过去 168H 个币与 BTC 1H 对数收益相关系数
  - **缺口族 G3 · 合约持仓量（OI）与多空结构**（从 `p25_dev_carry_5y_panels/metrics_panel` 或 `p13a_dev_panels/aux_panel` 严格因果读取，如实报告早期 vs 近期覆盖率！）：
    10. `oi_chg_24h` = 过去 24H OI 变化率（截断 `±0.50`）
    11. `oi_chg_168h` = 过去 168H OI 变化率（截断 `±1.00`）
    12. `oi_price_div_24h` = `sign(ret_24h) * oi_chg_24h`（价仓背离：涨价增仓 vs 逼空减仓）
    13. `ls_top_pos_chg_24h` = 大户多空持仓比 24H 变化（截断 `±0.50`）
  - **缺口族 G4 · 永续基差/溢价与期权隐波交互**（从 `aux_panel` + `p23_dev_batch2_panel` 严格因果读取）：
    14. `basis_24h_mean` = 过去 24H 永续-指数基差均值（截断 `±0.05`）
    15. `basis_72h_z` = 过去 72H 基差滚动 Z-score（截断 `±5.0`）
    16. `beta_x_dvol_chg_24h` = `beta_btc_168h(i) * btc_dvol_chg_24h`（高 Beta 币在隐波骤升时的交互风险暴露）
- **每个探针须同时报告**：全期覆盖率、全期/早期/近期对 **原始 24H 残差收益** 的 RankIC / ICIR、对 **`BL_28_R1` 预测残差 $e^{(z)}_{i,t}$** 的 RankIC / ICIR / t-stat / 双时代符号一致性、对 **最惨 10% 错单日残差** 的 RankIC，以及与 `BL_28_R1` 预测的相关性 `|ρ|`。
- **自动输出「Phase 31B 架构决策矩阵」**：汇总 G1 / G2 / G3 / G4 四大信息缺口族的实证排位（最强探针 `|ICIR|`、早期/近期符号一致率、最惨 10% 错单日修复力），明确回答：**现役模型遗漏最大的真信息到底在哪一族？**

---

## 2. Track 2：四类全新独立盈利机制 5 年零调参盲筛（纯 CPU，~1.8h）

### 2.1 统一回测底座（`src/alpha_lab/pillars_engine.py`）
- **窗口**：统一 5 年开发验证窗 **`2021-03-01 00:00 ~ 2026-05-31 23:00 UTC`（1,918 天）**，只读本地已有 `outputs/p25_dev_carry_5y_panels/panel`、`outputs/p23_dev_batch2_panel/`、`outputs/p29_dev_batch3_panel/`，断言面板 `max(timestamp) < 2026-06-01`。
- **统一裁判与记账**：逐小时盯市账本、真实逐小时资金费、5 档成本（`0.05% / 0.08% / 0.10% / 0.15%` Taker + 1H 触价回退 Maker，触价规则同 Phase 26/29：`limit_price = open`，多单看 `low < open`、空单看 `high > open`，未触价按次小时开盘 Taker 兜底）、缺线 24H 按最后有效 close Taker 强平、账务恒等式误差 `≤ 1e-13`、全 6 UTC 时点/敏感性检查。

### 2.2 四类独立新机制 × 8 个事前锁定零调参候选（每场只跑一次）

#### N1 · 跨资产领涨-滞后扩散（4H 时钟，月度 Top-20 剔除 BTC/ETH 的 Rank 3–20）
- **触发条件**：刚闭合的 4H 窗口内 `|r_4h(BTC)| > 1.5 × σ_4h(BTC)`（`σ_4h` 为前 168H 即 42 根 4H 收益的样本标准差）。
- **信号**：对每个有效二线币算前 168H 滚动 `β_i`（截断 `[0.2, 2.5]`）与滞后缺口 `gap_i = β_i · r_4h(BTC) − r_4h(i)`。
- **仓位与出场**：按 `gap_i` 选 Top-3 与 Bottom-3（需有效币 ≥ 8），单币按 20D 实现波动率反比定仓、多空等权美元中性、单笔组合总杠杆上限 `0.80×`、目标年化波动 `10%`；固定持有 **`8H`**（2 根 4H K 线）到期平仓（若中途再次触发则刷新）。
- **两个方向对照**（事前锁死、同测防拍脑袋）：
  - **`p31a_n1_leadlag_catchup`**：做多 `gap_i` 最高 Top-3（尚未跟涨的滞后币）+ 做空 `gap_i` 最低 Bottom-3（过度反应币）；
  - **`p31a_n1_leadlag_overreact`**：相反方向（做多领涨扩散最强 Top-3 + 做空弱势掉队 Bottom-3）。

#### N2 · 8H 资金费率结算微结构（围绕 UTC `00:00 / 08:00 / 16:00` 结算窗，月度 Top-20）
- **严格因果铁律**：绝对禁止在 `T_settle` 之前读取 `T_settle` 当小时才公布的结算费率！
- **两个严格因果变体**：
  - **`p31a_n2_settle_post_rev`**（**结算后 4H 库存回补**）：在结算小时 `T_settle` 结束瞬间（此时 `funding_rate(T_settle)` 已公布且结算完毕！），筛选 `|funding_rate(T_settle)| ≥ 0.0005`（≥ 5 bps / 8H）的极端合约（最多多空各取 Top-3 极端币）：于 **`T_settle + 1h` 开盘** 建仓（极端正费率 → 做多承接结算后空头套利盘撤离；极端负费率 → 做空），固定持有 **`4H`** 至 `T_settle + 5h` 开盘平仓（**全程不跨越任何资金费结算点，零资金费磨损！**），单币波动反比定仓、总杠杆 ≤ `0.80×`、目标波动 `10%`。
  - **`p31a_n2_settle_pre_drift`**（**结算前 4H 预判漂移**）：在 `T_settle − 4h` 仅用已闭合的过去 24H 资金费均值 `f_prev`（与溢价同号确认），筛选 `|f_prev| ≥ 0.0004` 的极端币，做空极端正费率 / 做多极端负费率（顺应套利盘结算前入场建仓推力），于 `T_settle` 开盘前平仓（持有 3H，不跨结算点），同定仓规则。

#### N3 · 波动率压缩突破 / 期权隐波风险溢价（BTC & ETH 永续，日频 00:00 UTC 决策）
- **`p31a_n3_vol_squeeze_bo`**（**极低波压缩释放突破**）：分别对 BTC 和 ETH 计算 7D 实现波动率在 365D 因果滚动窗内的经验分位；当分位 **`≤ 0.25`**（极度压缩）且当日收盘突破过去 20D 最高/最低收盘价时顺势入场（多/空双向）；入场后采用 `2.5 × ATR_20d` 追踪止损或反向突破平仓；双币波动率反比定仓、单币上限 `0.50×`、目标组合波动 `12%`。
- **`p31a_n3_iv_rv_prem`**（**期权隐波溢价风险管理多头**）：读取 Batch 2 因果 `btc_iv_rv_spread`（Deribit DVOL − 7D 实现波动）的 365D 因果分位 `p_ivr`：当 `p_ivr ≥ 0.60`（市场过度恐慌、隐波溢价充裕）且 `close > MA_30d` 时满额做多 BTC/ETH 等波组合（目标波动 `12%`）；`0.30 ≤ p_ivr < 0.60` 时半仓 `0.5×`；`p_ivr < 0.30`（实现波动反超隐波、尾部风暴中）清仓至 `0.0×`（滞后带宽 `±0.05` 防抖）。

#### N4 · 跨层级指数结构轮动：BTC vs 山寨篮子（Beta-Neutral，日频 00:00 UTC 决策）
- **组合构建**：每月初构建等权山寨篮子 `ALT`（当月成熟 Top-11 剔除 BTC 的 10 只主流山寨）；每日用过去 30D 日收益滚动估算山寨篮子对 BTC 的 Beta $\hat{\beta}_t = \text{clip}(\text{Cov}(r_{\text{ALT}}, r_{\text{BTC}}) / \text{Var}(r_{\text{BTC}}),\; 0.50,\; 2.00)$，构建 **Beta-neutral 对冲组合**：做多 1 单位 `ALT` 同时做空 $\hat{\beta}_t$ 单位 `BTC`（反之亦然），按该对冲价差过去 30D 日收益波动率定仓至目标年化波动 `12%`（总名义杠杆上限 `1.50×`）。
- **两个事前锁定变体**：
  - **`p31a_n4_btc_alt_dvol`**（**隐波价差 + 拥挤度轮动**）：合成因果拥挤得分 `C_t = 0.5 × pct_365d(eth_btc_dvol_spread) + 0.5 × pct_365d(alt_fund_7d - btc_fund_7d)`；`C_t ≥ 0.65`（山寨过热拥挤）→ 做多 BTC / 做空山寨篮子（持有至 `< 0.50` 退出）；`C_t ≤ 0.35`（山寨极度出清）→ 做多山寨篮子 / 做空 BTC（持有至 `> 0.50` 退出）。
  - **`p31a_n4_btc_alt_mom`**（**纯结构相对动量对照**）：计算过去 21D 累计 Beta 调整价差收益 `S_t = sum_{21d}(r_ALT - beta * r_BTC) / (vol_30d * sqrt(21))`；`S_t ≥ +0.50` 做多山寨/做空 BTC（`< 0.0` 退出），`S_t ≤ -0.50` 做多 BTC/做空山寨（`> 0.0` 退出）。

### 2.3 新独立支柱硬准入门槛 `K_NEW_PILLAR31A`（机械判定，写入 `trigger.{json,md}`）
1. **5 年全期（1,918 天）**：0.08% 档净夏普 `≥ 0.85`、0.15% 压力档 `≥ 0.65`、1H 触价 Maker `≥ 0.90`；
2. **双时代全正**：早期段（`2021-03 ~ 2023-11`）0.08% `≥ 0.50` **且** 近期段（`2023-12 ~ 2026-05`）0.08% `≥ 0.70`；
3. **风险与摩擦**：5 年最大回撤 `≤ 18.0%`、年化单边换手 `≤ 60.0×`；
4. **严格机制正交**：5 年逐日收益对 **`p29_q3_best_5y`（新旗舰 `Q_v3`）**、**`REGIME_D`**、**`p26_t3_5y`** 三者的相关度绝对值全部 **`≤ 0.25`**；
5. **工程底线**：账务恒等式误差 `≤ 1e-13`，未来行情篡改单测零变化，封存核验零越界（最晚日期 `≤ 2026-05-31`）。

> 本轮仅完成新支柱 5 年独立盲筛与判定，**不改联合层 `src/joint/`**（确保与正在跑的 Phase 30 零冲突）；凡通过 `K_NEW_PILLAR31A` 的新支柱，直接作为 Phase 31B 的首批五支柱联合候选！

---

## 3. 交付清单与验证底线

1. 产出主决策报告：`reports/alpha_lab/phase31a_scout/report.{md,json}`（含 ① AI 盈利行为拆解 + 28 维行为族归因、② 四大信息缺口 16 探针残差审计 + Phase 31B 架构决策矩阵、③ 八个独立新支柱 5 年盲筛与 `K_NEW_PILLAR31A` 判定、④ 封存零越界核验），以及 `reports/alpha_lab/phase31a_pillars/runs/<id>/summary.{json,md}` 与 `trigger.{json,md}`。
2. 全部新 `.md` 报告须通过 `assert_gfm_tables`（表头 `|ρ|` 必须转义、表前必须空行）。
3. 编写 `tests/test_phase31a_attrib.py`、`tests/test_phase31a_pillars.py`、`tests/test_phase31a_isolation.py`（覆盖：16 探针篡改未来零变化、N1–N4 篡改未来零变化与恒等式 `≤ 1e-13`、`src/alpha_lab/` 隔离约束、GFM 表检查与落盘汇总复核），并在独立 worktree 内跑通：
   `uv run pytest tests/test_phase31a_*.py tests/test_data_ext_isolation.py tests/test_phase9_indep_ai.py -q` 与 `ruff check src/alpha_lab scripts/run_phase31a_*.py scripts/compare_phase31a.py tests/test_phase31a_*.py`（零告警）。
4. 推送分支 `feat/p31a-alpha-attrib-and-new-pillars`（**不合并 `main`**），等 Phase 30 验收后由研发团队统一合并并基于本轮残差矩阵签发 **Phase 31B**。
