# Phase 28 任务规格书（15 小时旗舰版 v1.0）· 信号层大小周期融合、14 维跨尺度长周期特征与适度扩容（~55k）原生多尺度神经网络 `mlp_multiscale`

- **文档状态**：研发团队正式预登记规格书（v1.0 · 15 小时旗舰版，2026-12-27）
- **前置合并**：先将已全票验收通过的 Phase 27（`feat/p27-slow-scale-and-horizon` @ `f647218`）合入 `main` 并推送 `origin/main`，再从最新 `main` 切出 `feat/p28-multiscale-native`
- **数据红线（铁律）**：**绝对封存** `2026-06-01` 起全部数据（盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+` **一个字节不读**）。全部面板物理止于 **`2026-05-31 23:00 UTC`**。
- **锁定目录（0 改动红线）**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **绝不重复已证伪路线**：Phase 6 `O1`、Phase 15-A `CS_BASIS`、Phase 19-R `R1/R2/R3`、Phase 24 `mlp_cs_attn` / `capital_blend`、Phase 25 中市值 Rank 21–55 / 4H–8H 独立主策略、Phase 26 无监督 PCA/OU 统计套利、Phase 27 Classic 机会型 Carry 均已查明结论，本轮**一概不重复**。
- **15 小时执行节奏**：总规划墙钟 **~11.6 小时**（GPU ~5.75 小时 + 纯 CPU ~5.85 小时，预留 **~3.4 小时安全缓冲**）。**每完一轨及每完 1 场 GPU 训练立即提交并 push 到 `origin/feat/p28-multiscale-native`**，所有口径事前锁死，执行侧全程自治跑完，无需中途停机等确认。

---

## 0. 背景、Phase 27 研发终审裁定与本轮四个核心问题

Phase 27 完整画出了加密横截面「周期定律」闭环并验证了两条关键物理规律：
1. **预测力随周期单调攀升，但大小周期各有所长**：`RankIC` 从 `4H (0.0420) → 8H (0.0556) → 24H (0.1030) → 72H (0.1189) → 168H (0.1475) → 336H (0.1737, ICIR 0.561)` 一路攀升；量纲对齐后的 `p27_h168_blend_scaled` 打出全库单策略历史最高净夏普 **`1.787`**（`0.15% = 1.544`、Maker `1.933`、`DSR(N_eff) = 0.9996`），`p27_h168_blend_sqrt_ema3` 换手压至 `25.2×`、近 10 折高达 `2.193`，而在 `336H` 上可导成本感知 MLP 碾压树模型 `+0.65` 夏普（`1.375` vs `0.726`）。
2. **瓶颈所在**：现有全部周期模型（`24H / 72H / 168H / 336H`）共享同一组 **28 维 7 天输入特征**，既看不到 **14d / 30d / 60d 大周期结构**，又让独立慢周期腿与 `24H` 的相关性卡在 `0.66–0.70` 天花板上；此外现役多任务 MLP 只有 `9.6k` 参数（`96→64`），尚不足以承载多尺度输入与原生多周期联合输出头的交互表征。

**研发团队对 Phase 27 登记全部待确认事项的书面裁定（Step 0 落档）**：
1. 批准将 `feat/p27-slow-scale-and-horizon`（`f647218`）合入 `main`；
2. 认可 `K27-1 ~ K27-15`（含追加 1 分块续跑月份退役修复、`IDLE_COUNT_KEYS` 计数与 `quad_p27.py` 拆解）；
3. 确认 168H RankIC 差异属单组中位（`0.1464`）与三组中位（`0.1475`）口径差，以三组中位重算为准；
4. 认可 `dsr.scan_dev_runs` 保持只扫 `reports/indep_ai/` 一级目录的既有口径（不回改历史试验池，报告中注明子目录格隔离事实），并认可联合层 `data.source` 保持现有落盘顺序、报告渲染相对路径。

**Phase 28 围绕四个递进式核心问题展开（零搜参、严格变量剥离、全开关默认关闭）**：
- **Q1（Track 1 · 零重训信号层大小周期结合）**：把已落盘的 `24H + 168H (+ 336H)` 预测在进状态机之前先做**信号层共振融合**（冲突抵消、共振满仓）与**非对称大周期方向门控**（大周期滤噪 + 24H 敏捷进出），零 GPU 成本能否直接打赢现役单周期冠军 `REGIME_D`（`1.644`）？
- **Q2（Track 2 · 14 维 14d/30d/60d 跨尺度长周期特征）**：不改锁定 `dataset.py`、不下载任何新数据，在相同开发面板上补齐 14 维严格因果的 14d/30d/60d 长周期特征，在同隔离带（`purge_hours: 168`）LightGBM 对照下是否带来真实增量？
- **Q3（Track 3 · 适度扩容 ~55k 参数 + 原生多周期联合学习 `mlp_multiscale`）**：通过 **3 场干净的 GPU 消融矩阵**（`~55k` 42d `head_24h` vs `~55k` 42d `scale_gate` vs `~53k` 28d `scale_gate`）配跨家族 50/50 融合与 `D + R0_DEF`，严格拆解 **① 适度扩容 + 原生 `[24H, 72H, 168H]` 三周期联合头**、**② 14 维长周期多尺度输入**、**③ 端到端动态凸门控 `scale_gate`** 各自的独立贡献，看原生多尺度模型能否战胜 Track 1 的免费零重训融合与 `REGIME_D`？
- **Q4（Track 4 · 双窗 `Q_v3` 联合大考与容量审计）**：将过线的新一代多周期 / 多尺度 AI 腿接入联合统一账户（严格 Classic `spot_collateral_ratio: 0.0`），在 **近期 913 天 + 完整 5 年 1,918 天 + 触价 Maker + `1k ~ 1M USDT` 容量审计** 上正面挑战 `Q_v2`（`2.309 / -11.73%` 近期、`1.996 / -12.64%` 5 年）！

---

## 1. Track 1 · 零重训信号层大小周期结合：免费硬标尺（纯 CPU，~55 分钟）

### 1.1 新建隔离模块 `src/indep_ai/multi_horizon.py` + `scripts/run_phase28_mh_blend.py`
复用磁盘上已入库的三套 21 折 × 3 集成组预测（严格在 `(timestamp, symbol, fold)` 主键上断言全等；**绝不回写源预测文件**）：
- 24H 主预测：`outputs/p23_blend_base_v2_r1`（记为 $p_{24}$）；
- 168H 慢预测：`outputs/p27_h168_blend_scaled`（量纲对齐重训融合版，`1.787`，记为 $p_{168}$）；
- 336H 长预测：`outputs/p27_h336_blend_28`（`RankIC = 0.1737`，记为 $p_{336}$）。

两种事前锁定的严格因果单时点结合规则（只在每个决策时刻 $t$ 截面内计算，零未来信息）：
1. **信号层多周期加权融合（`mode: weighted`）**：在每个决策时点 $t$ 对各源在当期有效币上各自截面标准化 $z^{(h)}_{t,j} = (p^{(h)}_{t,j} - \mu^{(h)}_t) / \sigma^{(h)}_t$（有效币 < 4 或任一源 $\sigma \le 10^{-8}$ 时该时点跳过），按锁定正权重 $\sum w_h = 1$ 合成后乘回 **24H 源当期截面标准差 $\sigma^{(24)}_t$**（保持精确 24H 量纲，沿用 `entry = 0.0020 / exit = 0.0004`）：
   $$\hat{y}^{\text{mh}}_{t,j} = \sigma^{(24)}_t \sum_{h} w_h\, z^{(h)}_{t,j}$$
2. **非对称「大周期方向门控 + 24H 敏捷择时」（`mode: macro_gate`）**：保留 $p_{24}$ 原值用于全部持仓维持与平仓，仅在进入状态机前对**逆大周期的强噪音信号**做软门控：在决策时点 $t$ 计算慢周期截面标准化分数 $z^{\text{slow}}_{t,j}$ 与 24H 截面去均值分数 $s^{(24)}_{t,j}$——若 $\text{sign}(s^{(24)}_{t,j}) \cdot z^{\text{slow}}_{t,j} < -0.25$（即 24H 信号与大周期方向明显冲突），将发往新开仓/反手判断的入场分数强制置零（**只拦逆大周期的新开与反手新腿，绝不阻碍已有持仓按 24H 敏捷平仓止损！**；若为 `cs_demean` 状态机，可直接复用 `backtester.py` 的门控钩子，或新增默认关闭的可选门控布尔数组 `entry_allowed_mask` 传入回测器，全关零回归）。

**输出格式要求**：每个多周期结合候选落盘标准 `summary.{md,json}` + `config_snapshot.yaml` 到 `reports/indep_ai/phase28_mh/runs/<id>/`，同时把合成后的组级预测 `predictions_g{1,2,3}.parquet`（对 `weighted` 模式）落盘到 `outputs/<id>/`（含完整 SHA-256），以便过线时直接零改装对接 `QuadAccount`！

### 1.2 预登记 6 个零重训大小周期结合方案（全部套 `db03` + P0 四开关 + D 路径 `0.5×` + 外部 `R0_DEF`，5 档成本 × 6 相位）

| 候选 ID | 模式与权重 / 门控规则 | 信号与门槛 | 核心验证假设 |
|---|---|---|---|
| `p28_mh_24_168_eq` | `weighted`: `0.50 × 24H + 0.50 × 168H` | `cs_demean 0.0020 / 0.0004` | 大小周期等权共振、冲突归零 |
| `p28_mh_24_168_7030` | `weighted`: `0.70 × 24H + 0.30 × 168H` | `cs_demean 0.0020 / 0.0004` | 24H 主择时 + 168H 降噪压舱石 |
| `p28_mh_24_168_336` | `weighted`: `0.50 × 24H + 0.30 × 168H + 0.20 × 336H` | `cs_demean 0.0020 / 0.0004` | 短-中-长三周期共振（吸收 336H `0.1737` RankIC） |
| `p28_mh_24_gate168` | `macro_gate`: 24H 敏捷进出，`168H` 门控 `sign·z ≥ -0.25` | `cs_demean 0.0020 / 0.0004` | 非对称大周期滤噪 + 24H 快出 |
| `p28_mh_24_gate336` | `macro_gate`: 24H 敏捷进出，`336H` 门控 `sign·z ≥ -0.25` | `cs_demean 0.0020 / 0.0004` | 14 日超强方向锚 + 24H 快进快出 |
| `p28_mh_24_168_z100` | `weighted`: `0.50 × 24H + 0.50 × 168H` | `cs_zscore 1.00 / 0.25` | 无量纲截面 Z-score 对照 |

---

## 2. Track 2 · 14 维跨尺度长周期特征包 + 同隔离带多尺度 LightGBM（纯 CPU，~75 分钟）

### 2.1 新建隔离特征模块 `src/indep_ai/multiscale_features.py`（零改动锁定 `dataset.py`）
- **配置开关（默认关闭）**：`window.multiscale_features: false`（由 `pipeline.py` 像 `batch2_feature_groups` 一样单独解析挂在 `AiParams` 上，不动锁定 `WindowParams` / `dataset.py`；关闭时走原路径、历史全部运行逐字节复现；`"multiscale"` 追加进 `BLEND_IGNORED_PREFIXES`）。
- **严格因果只读 `[t − 1440h, t − 1h]`**（读同一份 `world.dense`，面板起点 `2020-01-01` 对拟合起点 `2020-07-01` 有 180 天完整预热，无需新数据），为每个样本行计算 **14 维跨尺度长周期特征**（全部在折内拟合段用 `TableScaler` 标准化并截断至 `±5.0`，缺失用拟合段均值填充；零未来泄漏单测断言改动 `t ≥ t_0` 的全部 K 线对 `t ≤ t_0` 特征影响严格为 `0.0`）：
  1. **长周期个币趋势（3 维）**：`ms_ret_14d`、`ms_ret_30d`、`ms_ret_60d` — `[t-336h, t-1h]` / `[t-720h, t-1h]` / `[t-1440h, t-1h]` 内有效 1H 截断对数收益（`±25%`）之和（窗口有效率 `< 70%` 记 NaN）；
  2. **长周期横截面相对强弱（3 维）**：`ms_cs_rel_14d`、`ms_cs_rel_30d`、`ms_cs_rel_60d` — 上述三者分别减去**同一决策时刻当期在池有效币的中位数**；
  3. **相对 BTC 超额强弱（2 维）**：`ms_btc_rel_14d`、`ms_btc_rel_30d` — `ms_ret_14d − btc_ret_14d`、`ms_ret_30d − btc_ret_30d`；
  4. **大周期高低点位置（2 维）**：`ms_pos_30d`、`ms_pos_60d` — `(close[t-1h] − min_low_W) / (max_high_W − min_low_W + 1e-8)`（30d / 60d）；
  5. **跨尺度波动率结构比（2 维）**：`ms_vol_ratio_1d_7d`、`ms_vol_ratio_7d_30d` — `log((σ_24h + 1e-8) / (σ_168h + 1e-8))` 与 `log((σ_168h + 1e-8) / (σ_720h + 1e-8))`（区分低波蓄势启动 vs 高波末期衰竭）；
  6. **长周期资金费拥挤度（2 维）**：`ms_fund_sum_7d`、`ms_fund_sum_30d` — 过去 168h / 720h 已闭合有效资金费率之和（截断单期 `±0.5%`）。

### 2.2 预登记 4 场纯 CPU LightGBM（21 折 × 9 种子，各 ~14 分钟，共 ~55 分钟）

| 运行 ID | 标签周期 | 隔离带 | 输入特征维数 | 门槛 | 核心作用 |
|---|---|---|---|---|---|
| `p28_base_lgbm_p168` | 24H | `168h` | `28d`（基线） | `0.0020 / 0.0004` | 同隔离带 28d 树对照 + `28d` 消融融合搭档 |
| `p28_ms_lgbm_24h` | 24H | `168h` | `42d`（`28 + 14 MS`） | `0.0020 / 0.0004` | 纯测 14 维长周期特征增量 + 多尺度融合搭档 |
| `p28_ms_lgbm_24h_pm` | 24H | `168h` | `50d`（`28 + 14 MS + 8 P/M`） | `0.0020 / 0.0004` | 检验长周期特征与 Pack P/M 外部宏观叠加效应 |
| `p28_ms_lgbm_168h` | 168H | `168h` | `42d`（`28 + 14 MS`） | `0.0053 / 0.0011` | 检验 30d/60d 特征能否推高 168H 树模型表现 |

---

## 3. Track 3 · 适度扩容（~55k）原生多尺度多头网络 `mlp_multiscale`（GPU ~5.75h + CPU ~1.25h）

### 3.1 新建隔离模型模块 `src/indep_ai/models_multiscale.py`（`model.kind: mlp_multiscale`，零改动锁定 `models_mlp.py`）
- **锁定网络骨架（Pre-LN 瓶颈残差主干，`width = 160`, `bottleneck = 96`, `readout = 96`, `dropout = 0.25`）**：
  - `Stem`：`Linear(D_in, 160) → LayerNorm(160) → GELU → Dropout(0.25)`；
  - `Pre-LN Bottleneck ResBlock`：`h + Dropout(Linear(96, 160)(Dropout(GELU(Linear(160, 96)(LN(h))))))`；
  - `Readout`：`LN(160) → Linear(160, 96) → GELU → Dropout(0.25) → LN(96)`；
  - **原生多周期联合输出头**：
    - `head_ret = Linear(96, 3)` → 同时输出 **`[ret_24h_res, ret_72h_res, ret_168h_res]`**（均已按 $\sqrt{H / 24}$ 归一到 24H 收益量纲，即监督目标为 $y^{(24\text{h})},\; y^{(72\text{h})}/\sqrt{3},\; y^{(168\text{h})}/\sqrt{7}$，标签各自按 `[±0.25, ±0.40, ±0.50]` Winsorize 后再除以 $\sqrt{H/24}$，三头拥有完全一致的梯度尺度与 `~4.2%` 目标方差！）；
    - `head_risk = Linear(96, 4)` → 保留原有 4 个风险辅助头 `[ret_4h_res, ret_12h_res, vol_24h, mdd_24h]`（权重 `aux_weight = 0.25`）。
  - **两种融合输出模式（`fusion_mode`）**：
    1. **`head_24h`（多周期联合表征反传）**：交易预测分数 $\hat{y}_{\text{trade}} = \hat{p}_{24}$；监督损失 $\mathcal{L}_{\text{sup}} = \text{SmoothL1}(\hat{p}_{24}, \tilde{y}_{24}) + 0.50\,\text{SmoothL1}(\hat{p}_{72}, \tilde{y}_{72}) + 0.50\,\text{SmoothL1}(\hat{p}_{168}, \tilde{y}_{168}) + 0.25\,\mathcal{L}_{\text{risk}}$，有效样本掩码独立屏蔽各头缺失标签；早停看验证段 24H 主头 Huber 损失。
    2. **`scale_gate`（原生端到端动态凸门控）**：新增轻量门控层 `gate = Linear(96, 3)`（严格初始化 `weight = 0, bias = 0`，初始权重 `[1/3, 1/3, 1/3]`），输出逐样本上下文凸权重 $g(h) = \text{softmax}(\text{gate}(h)) \in \Delta^2$，动态合成量纲对齐的综合交易分数：
       $$\hat{y}_{\text{trade}} = g_1(h)\,\hat{p}_{24} + g_2(h)\,\hat{p}_{72} + g_3(h)\,\hat{p}_{168}$$
       监督损失为 $\mathcal{L}_{\text{sup}} + 0.50\,\text{SmoothL1}(\hat{y}_{\text{trade}}, \tilde{y}_{24})$（既用三头锚定真实多周期目标防止表征坍塌，又让综合分数稳定在 24H 收益尺度），**直接把 $\hat{y}_{\text{trade}}$ 送进 `cost_aware` 可导交易账本（`λ_fee = 0.30, λ_gross = 0.03, entry = 0.0020, exit = 0.0004, surrogate_tau = 0.0004`）端到端优化扣费净收益**！早停看验证段多周期平均 Huber 损失 $\frac{1}{3}\sum_k \text{SmoothL1}(\hat{p}_k, \tilde{y}_k)$（严格在 `strict_v2` 清洗后的验证行上计算）。
- **闭式参数量强断言**（构网后必须与 `trainable_params(model)` 逐位相等）：
  - `D_in = 42, head_24h`：**`55,143`**；`D_in = 42, scale_gate`：**`55,434`**；`D_in = 28, scale_gate`：**`53,194`**（约现役 `9.6k` 的 5.5–5.8 倍）。
- **严格零泄漏隔离带（铁律！）**：`mlp_multiscale` 必须配置 `folds.purge_hours: 168` 与 `boundary_version: strict_v2`，且 `train_schedule.label_reach` 必须计入多周期辅助头最晚跨度 **`168h`**（保证 `fit` 样本 `t + 168h < val_start`，`val` 样本 `t + 168h < test_start`；单测强断言改动验证段/测试段价格对前段标签和梯度影响严格 `0.0`！）。
- **门控诊断记录**：对 `scale_gate` 运行，在 `summary.json` 额外记录样本外三周期平均门控权重 `[mean_g24, mean_g72, mean_g168]` 及标准差，直观看到网络到底学出了怎样的大小周期配比！

### 3.2 预登记 3 场 GPU 消融训练 + 3 场跨家族异构融合 + 3 个 D/`R0_DEF` 格
全部单时点 `utc00`、`--workers 3`、`fold_cache: true`，**单场 GPU 进度外推止损线放宽至 `3.0` 小时**（新完成折标记 ≥ `18` 个时按进度外推；每完 1 场立即提交并 push）：

| 运行 / 格 ID | 输入维数 | 参数量 | 模式 / 融合来源 | 路径 / Regime | 预计耗时 |
|---|---:|---:|---|---|---:|
| `p28_ms_mlp_24h` | `42d` | `55,143` | `mlp_multiscale` (`head_24h`, `[24,72,168]`) | A / off | ~115m GPU |
| `p28_ms_mlp_gate` | `42d` | `55,434` | `mlp_multiscale` (`scale_gate`, `[24,72,168]`) | A / off | ~115m GPU |
| `p28_ms_mlp_28d_ablation` | `28d` | `53,194` | `mlp_multiscale` (`scale_gate`, `[24,72,168]`) | A / off | ~115m GPU |
| `p28_ms_blend_24h` | `42d` | — | 50/50 融合 (`p28_ms_lgbm_24h + p28_ms_mlp_24h`) | A / off | ~6m CPU |
| `p28_ms_blend_gate` | `42d` | — | 50/50 融合 (`p28_ms_lgbm_24h + p28_ms_mlp_gate`) | A / off | ~6m CPU |
| `p28_ms_blend_28d_ablation` | `28d` | — | 50/50 融合 (`p28_base_lgbm_p168 + p28_ms_mlp_28d_ablation`) | A / off | ~6m CPU |
| `p28_ms_blend_24h_reg_d` | `42d` | — | 格：复用 `p28_ms_blend_24h` | D (`0.5×`) / `R0_DEF` | ~6m CPU |
| `p28_ms_blend_gate_reg_d` | `42d` | — | 格：复用 `p28_ms_blend_gate` | D (`0.5×`) / `R0_DEF` | ~6m CPU |
| `p28_ms_blend_28d_reg_d` | `28d` | — | 格：复用 `p28_ms_blend_28d_ablation` | D (`0.5×`) / `R0_DEF` | ~6m CPU |

### 3.3 独立 AI 腿过线判据（分两条出口，分别写进 `reports/indep_ai/phase28_multiscale/trigger.json`）
- **主替换出口（`K_AI28`，所有 Track 1 6 格 + Track 2/3 全部 24H/融合/格同池对比现役 `REGIME_D` `1.644`）**：
  1. 21 折 `0.08%` 跨组中位净夏普 **≥ `1.65`**（或 **≥ `1.58` 且日线最大回撤浅于 `-12.0%`**）；
  2. `0.15%` 压力档 **≥ `1.45`**；
  3. 近 10 折（`2023-12 ~ 2026-05`）`0.08%` 净夏普 **≥ `1.95`**；
  4. 年化单边换手 **≤ `65.0×`**；
  5. 与纯规则 `T3_ASVOL`（`p23_ref_t3_dev`）相关性 **`|ρ| ≤ 0.15`** 且跨种子组极差 **≤ `0.25`**。
  - 按来源分两条赛道各自选最优：**`MH_best`**（Track 1 过线者中 `0.08%` 最高者）与 **`MS_best`**（Track 2/3 过线者中 `0.08%` 最高者）。
- **正交并行增厚出口（`K_AI28_AUX`，针对与 `REGIME_D` 低相关的多尺度候选）**：若任一 Track 2/3 候选未走主替换，但与 `REGIME_D` 相关性 **`|ρ| ≤ 0.65`** 且同时满足 `0.08% ≥ 1.30`、`0.15% ≥ 1.10`、近 10 折 `≥ 1.20`、换手 `≤ 55×`、极差 `≤ 0.25`，记最优者为 **`MS_aux`**，触发作为 `extra_ai_legs` 与 `REGIME_D` 并行挂载测试！

---

## 4. Track 4 · 双窗 `Q_v3` 联合统一账户大考与容量审计（纯 CPU，~75 分钟，严格串行）

严格守住 **Classic 分离保证金（`spot_collateral_ratio: 0.0`）** 与既有规则三腿 `T3_ASVOL` + `internal_netting: true` + `all_perp_deleverage`，按 `trigger.json` 机械触发（串行防 OOM）：
1. **`p28_q3_mh_replace`**（若 `MH_best` 存在）：近期 913 天，`Q_v2` 的 AI 腿替换为 `MH_best`（`1.00×` 预算，理想 Maker；若 `MH_best` 为 `macro_gate` 格且未落盘直接替换预测，允许在 `AiLeg` 读取该格的 `entry_allowed_mask` 或只由落盘 `predictions_g*.parquet` 的 `weighted` 候选触发，须与独立 AI 线逐位对账）；
2. **`p28_q3_ms_replace`**（若 `MS_best` 存在）：近期 913 天，`Q_v2` 的 AI 腿替换为 `MS_best`（`1.00×` 预算，理想 Maker）；
3. **`p28_q3_ms_aux`**（若 `MS_aux` 存在且 `MS_best` 不存在）：近期 913 天，主 `24H REGIME_D`（`0.75×`）+ `extra_ai_legs: [0.50× MS_aux]`（`shared_universe: true`）；
4. **`p28_q3_best_mk`**（若上述任一近期 `Q_v3` 存在）：近期 `0.08%` 跨组中位净夏普最高者的 `bar_touch_fallback` 1H 触价回退 Maker 核验；
5. **`p28_q3_best_5y`**（若上述任一近期 `Q_v3` 存在）：胜出 `Q_v3` 在 **完整 5 年（`2021-03 ~ 2026-05`，1,918 天）+ `bar_touch_fallback`** 正面对决 `p26_q_v2_5y`（`1.996 / 36.62% / -12.64%`），拆报早期段 / 近期段 / 5 年全期 + 519 / LUNA / FTX 崩盘切片 + 10 天循环区块配对 Bootstrap！
6. **Track 4C 容量审计**：对晋级 `Q_v3`（五条门禁全过；否则回落 `p24_q_regd_10_net`）执行 `1k / 10k / 100k / 500k / 1M USDT` 平方根冲击审计（`reports/joint/phase28_multiscale_native/capacity_audit.{md,json}`）。

### `Q_v3` 五条晋级门禁（纯开发窗、Classic 口径、绝不解封 `2026-06-01+`）
1. 近期 913 天 `0.08%` 跨组中位净夏普 **> `2.309`** 且年化收益 **≥ `42.68%`**；
2. 近期日线最大回撤 **浅于 `-11.73%`**（或卡玛提升 **≥ `+0.30`** 且回撤 ≤ `12.0%`）；
3. 近期 `0.15%` 档 **≥ `2.041`** 且 1H 触价 Maker 档 **≥ `2.375`**；
4. 完整 5 年全期 `0.08%` 净夏普 **≥ `1.996`** 且早期段（`21-03~23-11`）不退步超过 `0.05`（≥ `1.528`）；
5. 最低保证金率 **≥ `35%`**、近期降杠杆触发 **≤ `6` 次**、游离 HEAD Gate 1 v4 干净通过且封存零越界。

---

## 5. 汇总报告、锁同步与一次性游离 HEAD Gate 1 v4（~85 分钟）

1. 横向对比 `src/joint/compare_p28.py` + `scripts/compare_phase28.py` → `reports/joint/phase28_multiscale_native/comparison.{md,json}`：
   - 首页一页直答 **Q1 ~ Q4**；
   - **三组核心消融对照（全部附 10 天循环区块 10,000 次配对 Bootstrap，种子 `20261215`，90% 区间）**：
     - ① 零重训大小周期融合（`MH` 6 格）vs `REGIME_D`（`1.644`）；
     - ② 14 维长周期特征纯增量：`p28_ms_lgbm_24h − p28_base_lgbm_p168` 与 `p28_ms_mlp_gate − p28_ms_mlp_28d_ablation`；
     - ③ 端到端动态门控 vs 纯多周期表征反传：`p28_ms_mlp_gate − p28_ms_mlp_24h`（含样本外门控权重分布 `[g24, g72, g168]`）；
     - ④ 适度扩容 + 原生多尺度 vs 现役 28d 基线：`p28_ms_blend_gate_reg_d − REGIME_D` 与双窗 `Q_v3 − Q_v2`；
   - 更新 `reports/indep_ai/dsr_audit/`（纳入本轮全部新训练/融合运行）。
2. **必同步既有锁**：`dsr.PHASES` 追加 `("p28_", "阶段二十八")`、`tests/test_phase12a_quad_and_tcn.py` 同步 `JOINT_MODULES` / `P28_JOINT_CONFIGS`、`tests/test_phase16_cost_training.py` 同步 `p28_`、配置索引 `configs/*/README.md` 同步；**所有入库复现用例直接写标准装饰器 `@pytest.mark.historical` 并申请 `production_rule_sources` 夹具**。
3. **一次性游离 HEAD Gate 1 v4**：先提交全部 `src/`、`tests/`、`configs/` → 游离 HEAD 干净检出跑 1 次 Gate 1 v4（`outputs/_gate1/p28.json`，0 fail / 0 error / 0 skip、Ruff 仅锁定区 6 条 B905）→ 用该记录生成正式 `comparison.{md,json}` 与 `capacity_audit.{md,json}` → 游离 HEAD 跑全量档 → 补 `docs/PHASE28_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送 `origin/feat/p28-multiscale-native`。
