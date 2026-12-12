# PHASE9_INDEP_AI_AND_CTRL_SPEC.md — 阶段九规格书：纯规则 2×2 归因封口 + 独立 AI 线首轮（B1–B3 / N1–N3）

**版本**：v1.0（对齐《纯规则与 AI 量化并行研发路线图 v2.0》）  
**日期**：2026-12-12  
**基线提交**：`e060c306`（阶段八已验收，`728 passed`，活跃代码 Ruff 零告警）  
**数据采购预算**：0 元（仅复用本地已有 `data/panel/`、`data/spot_panel/`、`data/metrics_panel/`，**零新下载**）  
**窗口声明（P0-05）**：`2023-12-01 00:00 ~ 2026-11-30 23:00 UTC`（1,096 天，36 个自然月）为**「历史研究对照窗」**，全部单场与横向对比报告抬头须自动注明；最终实盘裁决留待 `2026-12` 之后的前向模拟。

---

## 0. 阶段九双线目标与隔离铁律

本阶段包含两项相互独立的工作：

1. **Part A · 纯规则线 2×2 归因封口（1 份 YAML 配置，零代码改动）**  
   补齐路线图 v2.0 第 3 节的最后一组交叉对照 **`规则实验 2`（`p9_ctrl_t3_acct_svol`，简称 `T3_ASVOL`）**：相对 `T3`（`p7_port_t3_rp_base.yaml`）**唯一改动**为 `portfolio.s_vol_source: pillar → account`，把 `T2 / T2_PSVOL / T3_ASVOL / T3` 完整 2×2 因子表补齐，检验「波动率来源」与「定仓参数组」之间是否存在交互作用。

2. **Part B · 独立 AI 线首轮（`src/indep_ai/`，全新第 5 独立分支）**  
   按路线图 v2.0 第 2、4、7 节，从零建立完全独立于纯规则线的成本感知 AI 主线：
   - **完全解耦**：`src/indep_ai/` 仅依赖共享底座（`src/data/`、`src/judge/`、`src/config.py`），**严禁导入 `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/meta_ai/`、`src/portfolio/`**，也不读取任何规则分支的信号、成交或仓位文件（经 AST 五分支隔离静态测试锁定）。
   - **先算清样本账**：逐折输出 12 折真实样本盘点报告（`sample_inventory.md/.json`）。
   - **6 组锁定模型首轮对照**：3 组表格基线（**B1 岭回归 / B2 LightGBM / B3 CatBoost**）+ 3 档同构共享权重因果 TCN（**N1 ≈ 3 万 / N2 ≈ 10 万 / N3 ≈ 30 万参数**），固定 3 个随机种子 `[42, 1024, 2026]`，共用同一套锁定 4H 成本感知交易映射与逐小时净仓位账本。

> **核心纪律**：全部特征、标签、超参、网络宽度、训练预算与交易死区在本规格书中事前锁死；GLM 严格按规格实现、通过全部单元测试与防泄露扰动测试、**每组正式实验只跑一次、跑完即收工**，严禁看到对照窗结果后改阈值、调超参或重挑种子。

---

## 1. Part A：纯规则线 2×2 归因封口（`T3_ASVOL`）

### 1.1 锁定配置

- 新增配置文件：`configs/portfolio/p9_ctrl_t3_acct_svol.yaml`
- `run_id`：`p9_ctrl_t3_acct_svol`（简称 `T3_ASVOL`，对应路线图 v2.0 `规则实验 2`）
- 与 `configs/portfolio/p7_port_t3_rp_base.yaml` 的**逐键差异仅限以下两处**：
  1. `run.name`: `p7_port_t3_rp_base` → `p9_ctrl_t3_acct_svol`
  2. `portfolio.s_vol_source`: `pillar` → `account`
- 复用现有脚本直接运行：`uv run python scripts/run_phase6_tri_pillar.py --config configs/portfolio/p9_ctrl_t3_acct_svol.yaml --run-id p9_ctrl_t3_acct_svol`
- **禁止修改** `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/portfolio/tri_pillar.py` 及阶段五～八任何已入库报告。

### 1.2 2×2 因子对照表输出

由对比脚本（`scripts/compare_phase9.py`）只读已入库汇总（`T2`、`T2_PSVOL`、`T3_ASVOL`、`T3`），自动输出 2×2 归因矩阵与交互项拆解：

| 波动率依据 \ 定仓参数组 | T2 参数组 | T3 参数组 | 行差（T3 − T2 参数） |
| :--- | :--- | :--- | :--- |
| `account`（账户总收益） | `T2`（0.97 / 18.96% / -18.15%） | **`T3_ASVOL`**（本轮新增） | Δ夏普 / Δ年化 / Δ日线MDD / Δ小时MDD |
| `pillar`（各支柱自身收益） | `T2_PSVOL`（1.12 / 22.95% / -18.77%） | `T3`（1.23 / 18.50% / -14.86%） | Δ夏普 / Δ年化 / Δ日线MDD / Δ小时MDD |
| **列差（pillar − account）** | +0.16 / +3.99% / -0.63% | 待填 | **交互项** = `(T3 - T3_ASVOL) - (T2_PSVOL - T2)` |

同时列出 4 组各自的：净夏普（5 档成本）、净年化、年化波动、日线/小时 MDD、各支柱风险贡献与损益占比、最差自然月与分年度净值倍数。`T3_ASVOL` 为纯对照，不设通过/失败判据。

---

## 2. Part B：独立 AI 线架构与数据管道（`src/indep_ai/`）

### 2.1 依赖与环境约定

- 在 `pyproject.toml` 新增可选依赖组 `indep_ai`（不污染默认纯规则环境）：
  ```toml
  indep_ai = [
      "catboost>=1.2",
      "torch>=2.2",
  ]
  ```
- `catboost` 与 `torch` 仅在 `src/indep_ai/models_tree.py` / `src/indep_ai/models_tcn.py` 内惰性导入；未安装 `indep_ai` extra 时，纯规则测试与 `B1` / `B2` 仍可独立导入运行。
- 设备自动选择：`torch.cuda.is_available()` 时使用本地 RTX 3060 6GB（启用确定性种子设置，记录所用设备、显存峰值与墙钟时间），否则自动回退 CPU。
- 所有入口脚本必须支持 `--smoke-test`（合成面板上数秒内跑通全流程：样本盘点 → B1–B3 / N1–N3 训练预测 → 回测 → 汇总，只写 `outputs/`，不写 `reports/`）。

### 2.2 动态币池（月度成熟 Top-20，严格因果）

- 数据源：仅读取 `data/panel/`（`2022-11-01 00:00 ~ 2026-11-30 23:00 UTC`，`PANEL_SCHEMA` 见 `src/data/panel_builder.py`）。
- 有效 1H K 线定义（与全仓库一致）：`open > 0 & high > 0 & low > 0 & close > 0 & quote_volume > 0` 且无 NaN/Inf。
- 每自然月初（UTC `YYYY-MM-01 00:00`）仅使用 `< month_start` 的历史数据动态筛选：
  - `min_list_bars`: `4320`（面板内累计至少 4,320 根有效 1H K 线，约 180 天；在 `2022-11-01` 起步的面板上，首个满足条件的月初为 `2023-05-01`）
  - `adv_window_bars`: `720`（前 30 天滚动成交额 `quote_volume` 均值 × 24 = 日均成交额 ADV）
  - `min_adv_usd`: `50_000_000`（5,000 万 USDT）
  - `missing_window_bars`: `168`（前 7 天），`max_missing_ratio`: `0.05`
  - 剔除稳定币底座：`[USDC, FDUSD, TUSD, USDP, DAI, BUSD, EUR, USDT, UST, USTC, SUSD, GUSD, USDD, FRAX, LUSD, USDY, EURC, GBP, AEUR, USD1]`
  - 在满足上述全部资格条件的合约中，按 30 天 ADV 降序取前 **`top_n: 20`**（不足 20 个按实际数量取用）。

### 2.3 决策时钟、输入窗口与因果特征

- **决策时钟**：每 4 小时 UTC 整点 `t ∈ {00:00, 04:00, 08:00, 12:00, 16:00, 20:00}`。
- **输入窗口**：严格使用 `t` 之前已闭合的 168 根 1H K 线 `[t - 168h, t - 1h]`，**绝不允许读取 `t` 及之后的任何字段**。
- **样本入窗资格**：168 根 1H 槽位中有效 K 线数 ≥ `152`（有效率 ≥ `90.48%`），且最后一根 `t - 1h` 必须有效；缺失槽位在计算特征时置 `0.0` 并由 `valid_mask = 0.0` 显式标记，**严禁 `bfill`**。

#### (a) 序列输入张量（供 N1 / N2 / N3 TCN 使用，形状 `[6, 168]`）

对每个有效样本的 168 根 1H 槽位构造 6 个尺度可控的原始时序通道：

| # | 通道名 | 严格因果计算公式 | 预截断范围 |
| :--- | :--- | :--- | :--- |
| 0 | `r_1h` | `ln(close_h / close_{h-1})`（若 `h-1` 无效则取 `0.0`） | `[-0.25, +0.25]` |
| 1 | `hl_range` | `(high_h - low_h) / close_h` | `[0.0, 0.30]` |
| 2 | `log_qvol_rel` | `ln(quote_volume_h + 1) - mean_valid_168h(ln(quote_volume + 1))` | `[-6.0, +6.0]` |
| 3 | `taker_imb` | `2 * taker_buy_quote_volume_h / quote_volume_h - 1` | `[-1.0, +1.0]` |
| 4 | `funding_rate` | 当小时结算资金费率（非结算小时为 `0.0`） | `[-0.005, +0.005]` |
| 5 | `valid_mask` | 有效 1H 柱为 `1.0`，缺失槽位为 `0.0` | `{0.0, 1.0}` |

- **折内因果标准化**：每折仅在**拟合段（fit split）**上，对通道 `0..4`（仅计 `valid_mask == 1` 的元素）估计全局均值 $\mu_c$ 与标准差 $\sigma_c$，标准化为 `(x - mu_c) / (sigma_c + 1e-8)` 并截断至 `[-5.0, +5.0]`（缺失槽位保持 `0.0`，`valid_mask` 通道不做标准化）；验证段与测试段严格复用同一份 $(\mu_c, \sigma_c)$。

#### (b) 同源表格特征（供 B1 岭回归 / B2 LightGBM / B3 CatBoost 使用，共 28 维）

严格从同一个 `[t - 168h, t - 1h]` 闭合窗口计算，不引入任何额外数据源：

1. **多周期对数收益（5 维）**：`ret_4h`, `ret_12h`, `ret_24h`, `ret_72h`, `ret_168h`（均用窗口内有效 `r_1h` 求和，窗口末尾无有效价则填 NaN）
2. **多周期已实现波动率（4 维）**：`vol_12h`, `vol_24h`, `vol_72h`, `vol_168h`（有效 `r_1h` 的样本标准差）
3. **波动率归一化动量（3 维）**：`mom_vol_24h = ret_24h / (vol_24h * sqrt(24) + 1e-6)`，`mom_vol_72h`，`mom_vol_168h`
4. **振幅均值（3 维）**：`hl_mean_12h`, `hl_mean_24h`, `hl_mean_168h`
5. **相对成交额统计（3 维）**：`qvol_rel_4h`, `qvol_rel_24h`, `qvol_rel_24h_std`
6. **主动买卖失衡（5 维）**：`taker_imb_4h`, `taker_imb_12h`, `taker_imb_24h`, `taker_imb_72h`, `taker_imb_168h`（各子窗内成交额加权 `2 * sum(taker_buy_qvol) / sum(qvol) - 1`）
7. **资金费率统计（4 维）**：`fund_sum_24h`, `fund_sum_72h`, `fund_sum_168h`, `fund_last_nonzero`（168h 内最近一次非零资金费率，无则 `0.0`）
8. **通道位置（1 维）**：`pos_in_168h = (close_{t-1} - min_168h(low)) / (max_168h(high) - min_168h(low) + 1e-8)`

- **B1 岭回归预处理**：每折仅在拟合段估计中位数填补 NaN + 均值方差标准化 + 截断 `[-5.0, +5.0]`。B2/B3 树模型原生处理 NaN（不需标准化）。

### 2.4 单一主目标标签（24H 含资金费持有收益）

对决策时点 `t` 与合约 `i`，定义「持有 1 单位永续多仓 24 小时（含资金费、不含成交费）」的真实收益：

$$y_{i,t} = \frac{\text{open}_{i,\,t+24h}}{\text{open}_{i,\,t}} - 1 - \sum_{h \in [t,\, t+24h)} f_{i,h}$$

- 符号约定：永续多头在资金费率 $f_{i,h} > 0$ 时**支付**资金费，因此公式中减去 $\sum f_{i,h}$；空头方向持有收益为 `-y_{i,t}`。
- **训练标签截断**：仅在拟合段与验证段计算训练/早停损失时将 $y_{i,t}$ Winsorize 至 `[-0.25, +0.25]` 以防极端闪崩主导梯度；**样本外 IC/RMSE 诊断与交易账本一律使用未截断的真实价格与资金费**。
- **标签缺失处理**：若 `t` 或 `t+24h` 任一个小时 K 线无效，则该样本标签为 `NaN`，仅从训练/验证样本中剔除；**在测试折交易回放时绝不因未来标签缺失而提前剔除标的**（缺线/下架留在真实账本里按规则处理）。

### 2.5 12 折严格 Purged 滚动切分与样本盘点

- 测试总窗口：`2023-12-01 00:00 ~ 2026-11-30 23:00 UTC`，每 3 个自然月一折，共 **12 折**（Fold 0：`2023-12-01 ~ 2024-02-29` … Fold 11：`2026-09-01 ~ 2026-11-30`）。
- 对第 $k$ 折（测试起点 $T_{\text{test}}$，测试终点 $T_{\text{end}}$）：
  - **测试段（Test）**：决策时点 $t \in [T_{\text{test}}, T_{\text{end}}]$。
  - **内部验证段（Val）**：起点 $T_{\text{val}} = T_{\text{test}} - 30\text{天}$，决策时点满足 $T_{\text{val}} \le t \le T_{\text{test}} - 24\text{h}$（保证所有验证标签右端 $t + 24\text{h} \le T_{\text{test}}$，零跨界）。
  - **拟合段（Fit）**：起点固定为 `2023-05-01 00:00 UTC`，决策时点满足 `2023-05-01 00:00 <= t <= T_val - 24h`（即 $t \le T_{\text{test}} - 31\text{ 天}$，保证所有拟合标签右端 $t + 24\text{h} \le T_{\text{val}}$，隔离带严格 24 小时）。
  - **横截面完整性**：同一时刻 $t$ 的全部币种只落入唯一分区，绝不跨分区拆分。
- **强制先出样本盘点报告**（`reports/indep_ai/phase9_sample_inventory/sample_inventory.md` & `.json`）：逐折列出 `fold_id`、测试起止、拟合/验证起止、月均候选币数、实际合格币数、拟合/验证/测试的**独立 4H 截面数**与**币种窗口数**，以及因「历史不足 180 天 / 缺线超标 / 标签缺失 / 24h 跨界隔离」分别剔除的样本数。

---

## 3. 六组锁定模型规格（B1–B3 + N1–N3）

全部 6 组模型均在 12 折上独立滚动训练并拼接样本外预测 `y_hat`；固定 3 个随机种子 `seeds = [42, 1024, 2026]`（B1 岭回归为解析解，仍按统一格式落盘，种子波动为 0）。

### 3.1 表格基线组（B1 / B2 / B3）

| 组别 | `run_id` | 模型与锁定超参 |
| :--- | :--- | :--- |
| **B1** | `p9_ai_b1_ridge` | `sklearn.linear_model.Ridge(alpha=100.0)`，折内拟合段中位数填补 + 标准化 + `[-5, 5]` 截断 |
| **B2** | `p9_ai_b2_lgbm` | `LGBMRegressor(objective="huber", alpha=0.05, learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=10.0, n_estimators=1000)`，验证段早停 `50` 轮 |
| **B3** | `p9_ai_b3_catboost` | `CatBoostRegressor(loss_function="Huber:delta=0.05", learning_rate=0.03, depth=5, l2_leaf_reg=10.0, subsample=0.8, iterations=1500, early_stopping_rounds=50)` |

### 3.2 同构共享权重因果 TCN 组（N1 / N2 / N3）

三个神经网络完全共享同一套因果扩张卷积架构、损失函数、优化器与训练预算，**唯一变量为隐藏通道宽度 $C$**：

- **网络结构（`CausalTCN`）**：
  1. 输入投影：`Conv1d(in_channels=6, out_channels=C, kernel_size=1)`
  2. **5 层因果扩张残差块**（`dilation ∈ [1, 2, 4, 8, 16]`，`kernel_size = 3`，严格左侧零填充 `pad = dilation * (k - 1)` 后切片去右端，保证感受野 `125h` 且严格因果）：每块包含 `CausalConv1d(C, C, 3) → GroupNorm(num_groups=g, C) → GELU → Dropout(0.20) → CausalConv1d(C, C, 3) → GroupNorm(g, C) → GELU → Dropout(0.20) + Residual`（`g = 2` 对 `C=30`，`g = 8` 对 `C=56/96`，或统一用 `GroupNorm(num_groups=gcd(C, 8), C)` / `InstanceNorm` / 通道维 `LayerNorm`；为完全统一，**锁定使用通道维 `LayerNorm(C)`**，无分组约束）。
  3. **因果聚合读出头**：拼接最后一个时间步特征 `h[:, :, -1]`（形状 `[B, C]`）与全 168h 有效掩码加权均值 `masked_mean(h, valid_mask)`（形状 `[B, C]`），得 `[B, 2C]` → `Linear(2C, C) → GELU → Dropout(0.20) → Linear(C, 1)`。
- **三档参数规模（仅改 $C$）**：
  - **N1（`p9_ai_n1_tcn30k`）**：`C = 30`（实际可训练参数约 **3.0 万**）
  - **N2（`p9_ai_n2_tcn100k`）**：`C = 56`（实际可训练参数约 **10.3 万**，**首轮主实验**）
  - **N3（`p9_ai_n3_tcn300k`）**：`C = 96`（实际可训练参数约 **29.9 万**）
- **统一训练预算（严禁按模型单调）**：
  - 损失函数：`HuberLoss(delta=0.05)`
  - 优化器：`AdamW(lr=1e-3, weight_decay=1e-2)`，梯度裁剪 `max_norm=1.0`
  - 学习率调度：`CosineAnnealingLR(T_max=30, eta_min=1e-5)`
  - 批次与早停：`batch_size = 256`，`max_epochs = 30`，验证段 Huber Loss 早停 `patience = 6`，恢复验证最优权重；记录每折每轮 train/val loss、val RankIC、最佳轮次 `best_epoch`、实际可训练参数量与耗时。

---

## 4. 锁定成本感知交易映射与逐小时独立账本（`src/indep_ai/backtester.py`）

全部 6 组模型共用**完全相同**的交易映射、仓位上限与执行成本，**严禁按各模型测试期表现微调门槛**。

### 4.1 成本感知滞后死区交易规则（4H 决策）

在每个 4H 决策点 `t`，对当月 Top-20 币池内每个有有效预测值 $\hat{y}_{i,t}$ 的合约 `i`：

1. **单币波动率定仓基础权重**：
   - 因果计算过去 72h 有效 1H 对数收益标准差折算日波动 $\sigma_{i,t} = \text{clip}(\text{std}_{72h}(r_{1h}) \times \sqrt{24}, \; 0.01, \; 0.30)$。
   - 基础目标绝对权重：
     $$w^{\text{base}}_{i,t} = \min\!\left(0.15, \; \frac{0.15 / \sqrt{365}}{\sigma_{i,t} \times \sqrt{6}}\right)$$
     （`target_vol_ann = 0.15`，预期等效并发持仓数 `N_eff = 6`，单币上限 `max_single_weight = 0.15`）。
2. **成本死区状态转移**（基于基准单边成本 `0.0008` 锁死物理阈值：**开仓/反手门槛 `entry_thresh = 0.0020`** = 双边 `16 bps` + `4 bps` 安全边际；**持仓维持门槛 `exit_thresh = 0.0004`** = 半边成本；**调仓防抖死区 `rebalance_deadband = 0.03`**）：
   - 当前**空仓**（`w_cur == 0`）：$\hat{y}_{i,t} > +0.0020 \Rightarrow +w^{\text{base}}_{i,t}$；$\hat{y}_{i,t} < -0.0020 \Rightarrow -w^{\text{base}}_{i,t}$；否则保持 `0`。
   - 当前**持多**（`w_cur > 0`）：$\hat{y}_{i,t} < -0.0020 \Rightarrow -w^{\text{base}}_{i,t}$（反手）；$\hat{y}_{i,t} < +0.0004 \Rightarrow 0$（平仓）；否则维持多头（仅当 $|w^{\text{base}}_{i,t} - w_{\text{cur}}| > 0.03$ 时调仓，否则目标权重维持 `w_cur`）。
   - 当前**持空**（`w_cur < 0`）：$\hat{y}_{i,t} > +0.0020 \Rightarrow +w^{\text{base}}_{i,t}$（反手）；$\hat{y}_{i,t} > -0.0004 \Rightarrow 0$（平仓）；否则维持空头（仅当 $|w^{\text{base}}_{i,t} - |w_{\text{cur}}|| > 0.03$ 时调仓，否则目标权重维持 `w_cur`）。
   - **退池处理**：若某持仓合约在当月刷新后不在 Top-20 币池内，目标权重强制设为 `0.0`（于下一根有效 1H 开盘平仓）。
3. **账户总杠杆上限**：若 $\sum_i |w^{\text{target}}_{i,t}| > 1.00$，按比例等比缩放至总名义杠杆 $= 1.00$。

### 4.2 逐小时撮合与资金费记账（与共享底座同口径）

- **撮合价**：`t` 时刻生成的目标权重差额在 `t` 时刻的 **1H `open`** 撮合；若该合约在 `t` 时刻缺线，则顺延至之后第一根有效 1H `open`；若连续缺线超过 `stale_hours = 24` 小时，按最后有效收盘价强平并计 Taker 成本，**保留在真实账本中**。
- **净仓位核算**：每币仅记一个净持仓数量，订单名义 = 目标名义 − 当前按撮合价计的持仓名义。
- **成本压力测试（5 档完整独立重放）**：
  - 永续单边 `0.05% / 0.08%（基准） / 0.10% / 0.15%`
  - 小资金 Maker 档（常规调仓 `0.03%`，缺线强平 `0.08%`）
- **资金费率**：按实际持仓名义在结算小时逐次结算一次（与 CTA / OI_Rev 同口径，多头在 `funding_rate > 0` 时付息）。

### 4.3 必报指标与稳健性诊断

每组模型（对 3 个种子分别运行，主表报**中位种子**结果并附 `[min, max]` 区间）必须输出：
1. **绩效主指标**（基准 0.08% 及全 5 档成本）：净夏普（日线 365 天年化）、净年化、年化波动、日线 MDD、小时级 MDD、Calmar、最差季度、最差月份、月均单边换手、Σ价格 PnL、Σ资金费、Σ费用、BTC Beta 与日收益相关系数、分年度净值倍数（`2023-12 / 2024 / 2025 / 2026-01~11`）。
2. **预测与过拟合诊断**：全局与逐折 OOS RankIC、ICIR、OOS RMSE、神经网络每折 `best_epoch` 分布（特别统计「第 1 轮即最优」的折数占比）、实际参数量、每折训练耗时与显存/内存峰值。
3. **重采样与相位敏感性（对齐路线图 v2.0 第 2、6 节）**：
   - **6 相位日频敏感性**：将 4H 决策降频为每 24 小时仅在固定 UTC 小时（`00 / 04 / 08 / 12 / 16 / 20`）调仓一次，在已保存的 OOS 预测上重放 6 组结果（不重新训练），检查对时间重叠的敏感性。
   - **共同日期区块重采样（Block Bootstrap）**：对 6 组模型与 `T3` 的日收益使用同一组连续 10 天日期区块（`B = 1000`，固定种子 `42`），估计关键模型对之间的净夏普差及 90% 置信区间。
   - **事件/单币集中度**：报告 Top-1 / Top-3 贡献币种占比，以及按 24H 冲击日聚类剔除最赚钱 2 个冲击日后的剩余净夏普。
   - **与纯规则 `T3` 的相关性矩阵**：报告各模型日收益与 `T3` 的相关系数，以及 `T3` 亏损日 / 最差月份里各 AI 模型的同期平均收益（为后续联合实验摸底，本阶段不做联合回放）。

---

## 5. 预登记裁决门槛（运行前锁定）

1. **Gate 1（工程与因果硬门槛）**：
   - `uv run pytest -q` 全绿（新增 `tests/test_phase9_indep_ai.py`，含：未来数据截断/扰动测试 0 误差、12 折严格 Purged 边界断言、折内标准化零泄露验证、TCN 因果卷积未来扰动 0 误差、精确参数量断言、净仓位账本恒等式、AST 五分支隔离测试、旧实验零回归）。
   - 活跃代码 `uvx ruff check --select F,E9,B` 零告警。
2. **首轮 AI 线研究结论分类（按路线图 v2.0 第 4 节，仅用于指导 AI 3 / AI 4 / AI 5 投入方向，不改写仓库 Gate 3 `Sharpe ≥ 1.5 & MDD ≤ 20%` 正式标准）**：
   - **有效基线成立**：B1–B3 或 N1–N3 中至少 1 组在基准 0.08% 成本下中位净夏普 `≥ 0.50`、0.10% 成本下仍为正且日线 MDD `≤ 25%`、至少 2/3 种子为正。
   - **N2 扩容支持**：N2（10 万）相对 N1（3 万）与最佳表格基线（B1–B3 中位最高者）在基准 0.08% 均实现净夏普提升、至少 2/3 种子同向，且 0.10% 成本下保持正增量 → 支持进入 AI 3/AI 4。
   - **容量过拟合信号**：N3（30 万）或 N2 出现超过半数折在 Epoch 1 达验证最优且验证/扣费夏普劣于较小模型 → 明确记录停止本轮扩容，下一轮优先执行 AI 4（拉长 2019–2020 历史 + 扩大训练池至 Top 100）。
