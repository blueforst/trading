# Phase 18 技术规格书：新训练范式（波动率对齐 + 截面 IC 损失 + 跨币种注意力）与 72H 周期

> **版本**：v1.0（2026-12-18）｜**基线提交**：`d78aad7c`（Phase 17-ENG 工程化收口：1558 passed / 0 warnings / 快速测试 42.6s）
> **数据封存红线（不可突破）**：
> - 开发与内部验证池：`2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`（21 折滚动 OOS：`2021-03-01 ~ 2026-05-31`，`fit_start = 2020-07-01`，`val_days = 30`）。所有数据入口显式传入 `sealed_from = 2026-06-01 00:00:00` 并断言 `max(timestamp) < sealed_from`。
> - **盲测集 `2026-06-01 00:00 ~ 2026-11-30 23:00 UTC`**：严格封存（0 字节读取，即使本轮产出 6/6 全通候选，也仅标记晋级 Phase 19 联合层验证，严禁解封盲测）。
> - **实盘前瞻封存区 `2026-12-01` 起**：仅归冻结版 `Q1_GUARD`（`src/paper/`）只读使用。
> - **锁定文件不得修改**：`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`。
> - **工程红线（Phase 17-ENG 延续）**：严禁再往 `src/indep_ai/pipeline.py`（2,481 行）与 `compare_p9.py`（6,247 行）堆砌新训练/新对比代码；新模型、新训练器、新对比器全部独立建模块，复用 `src/indep_ai/eval_common.py`。

---

## 1. Phase 17-ENG 裁决与 Phase 18 立项依据

1. **Phase 17-ENG 验收通过 + 三项研发裁决**：
   - **裁决 ①（执行规则标准）**：`trading.deadband_post_scale: true` 已实证将 12 条基准档账本的 **52,382 笔 / 0.6492 手续费** 严格口径机械自磨损彻底清零（`0 笔 / 0.0000`），且使 `C0-seq` 从 `1.137 / 115.7×` 跃升至 **`1.209`（Maker `1.425`，近 10 折 `1.076`，种子极差 `0.220`）/ `106.9×`**（g3 集成组低至 `90.1×`）。**裁定**：代码默认值保持 `False`（保证历史账本逐字节复现与现役 `Q1_GUARD` 零回归），但 **Phase 18 起所有新实验统一开启 `trading.deadband_post_scale: true`**；唯一固定参照仍同时对比已登记 `G2-0`（`P13_BASE`）与 `G2-0` 修复后（`p17_db_g2_0`）。
   - **裁决 ②（阶段十六归因报告）**：不重生成 Phase 16 历史报告，保留原件归档。
   - **裁决 ③（为什么本轮直接做训练范式升级）**：`p17_db_c0_seq` 已达 5/6 门槛且近 10 折 `1.076`，仅换手（`106.9×` vs `90.0×`）一步之遥；继续在老范式（原始波动率无权重 Huber + 单币孤立前向 + 24H 高频开平仓）上打补丁边际收益极低。Phase 18 一次性针对四大底层训练错位做**受控、正交的新范式重训**：
     - **错位 1（波动率梯度失衡）**：高波山寨币主导 Huber 梯度，但实盘按 `1 / sigma_day` 缩仓 → 改用**单币波动率倒数加权 Huber**（保持输出量纲为原始残差收益，无需改动锁定门槛 `0.0020 / 0.0004`）。
     - **错位 2（点估计回归忽视截面排序）**：引入**截面 Pearson IC 混合损失**（同一时刻 `t` 的全部有效币算 `1 - corr(y_hat_t, y_res_t / sigma_day_t)`），直接优化风险调整后的横截面排序。
     - **错位 3（单币盲猜截面位置）**：新增轻量**置换等变跨币种自注意力模块（Cross-Sectional Attention）**，让同一时刻 `t` 的所有币在网络内部先互相“看见”彼此，再输出分数。
     - **错位 4（66.6% 费用来自 24H 主动开平仓）**：同步推出 **72H 预测周期 + 每 3 日调仓（`decision_stride_days: 3`）**，配合 `purge_hours: 72` 因果硬隔离，从结构上腰斩开平仓频率而不破坏 RankIC。

---

## 2. 新增独立模块与工程规范（全部默认关闭，零回归）

### 2.1 `src/indep_ai/backtester.py` — 多日调仓步长开关（默认关闭）
在 `TradingRules`（放在 `deadband_post_scale` 之前，保持旧键位置不变）新增：
```python
decision_stride_days: int = 1   # 默认 1 = 每日决策；3 = 每 3 个自然日决策一次
decision_day_phase: int = 0     # 多日步长的起始日相位（0 <= phase < decision_stride_days）
```
- **校验**：`decision_stride_days >= 1`、`0 <= decision_day_phase < decision_stride_days`；当 `decision_stride_days > 1` 时必须 `decision_hours == 24`。
- **精确规则**：当 `decision_stride_days > 1` 时，在 `run_backtest` 的决策时点判定处增加 `(now.date() - start.date()).days % rules.decision_stride_days == rules.decision_day_phase`。非决策日照常执行月初刷池、缺线顺延挂单开盘成交、资金费结算、小时级盯市与缺线强平、记账本与 UTC 23:00 记录 `day_equity`。
- **3 日相位敏感性**：当 `decision_stride_days > 1` 时，在运行汇总流程中对基准 0.08% 成本档自动追加 `decision_day_phase ∈ {0, 1, ..., stride - 1}` 的重放，写入 `summary.json["day_phase_sensitivity"]` 与 `summary.md`。

### 2.2 `src/indep_ai/dataset.py` / `folds.py` — 72H 因果隔离硬断言
- 计算 `effective_label_horizon = max(window_params.hold_hours, LABEL_WINDOW_HOURS)`（4 个辅助头 `ret_4h_res / ret_12h_res / vol_24h / mdd_24h` 最晚右端为 `24h`，72H 主头右端为 `72h`，故为 `72h`）。
- 强制断言 `folds.purge_hours >= effective_label_horizon`；否则立即抛 `ValueError`。
- 确认 `label_window_end` 对主标签严格使用 `window_params.hold_hours`，确保拟合段右端满足 `t + hold_hours <= val_start`、验证段右端满足 `t + hold_hours <= test_start`（单测锁定 `hold_hours=72, purge_hours=24` 必报错，`purge_hours=72` 零未来泄漏）。

### 2.3 新模块 `src/indep_ai/models_cs.py` — 置换等变跨币种注意力网络（`model.kind: mlp_cs_attn`）
- **输入**：同一决策时刻 `t` 的全部有效币张量 `X_t` 形状 `[N_t, D]`（`D = 28`，与 `M0` 完全相同的标准化特征，无额外特征）。
- **结构（事前锁定，零自由调参，约 4.5 万参数）**：
  1. **单币编码器**：`Linear(D, 96) → LayerNorm(96) → GELU → Dropout(0.20)`；
  2. **跨币种自注意力块（1 层，置换等变，无位置编码）**：
     - 4 头自注意力（`embed_dim = 96`, `num_heads = 4`, `dropout = 0.10`, `batch_first = True`），输入 `[1, N_t, 96]`（带 padding mask 支持多截面并行批处理 `[B_t, N_max, 96]`，padding 槽不参与任何注意力权重！）；
     - 残差连接 + `LayerNorm(96)` → 前馈层 `Linear(96, 96) → GELU → Dropout(0.20) → Linear(96, 96)` → 残差连接 + `LayerNorm(96)`；
  3. **压缩层 + 5 头输出**：`Linear(96, 64) → LayerNorm(64) → GELU → Dropout(0.20)` → 与 `M0` 完全相同的 5 个线性头（1 主任务 + 4 辅助任务）。
- **单测硬锁**：
  - **置换等变性**：随机打乱同一时刻 `t` 的币种顺序，输出分数按相同置换还原后最大误差 `< 1e-6`；
  - **Padding 隔离性**：同一截面补不同数量的零 padding 槽，有效币输出最大误差 `< 1e-6`；
  - **未来扰动隔离**：改动未来 `t+1h` 数据，时刻 `t` 预测逐位不变。

### 2.4 新模块 `src/indep_ai/train_cs.py` — 截面范式训练器（`model.params.cs_paradigm` 默认关闭）
不往 `pipeline.py` 堆代码，仅在 `pipeline.py` 的模型分发口加 1 处轻量路由调用 `train_cs.fit_cs_fold(...)`：
- **时间块组织**：沿用 `C0-seq` 已被验证有效的 **20 自然日顺序时间块**（按时间顺序逐块前向，一块一步，不打乱时间顺序）。块内把样本按时间戳 `t` 分组为若干完整截面 `S_t`（`B_t` 个截面打包成 `[B_t, N_max, D]` + `valid_mask [B_t, N_max]`）。
- **混合损失函数（事前锁定常数，零自由调参）**：
  1. **波动率倒数加权主任务 Huber 损失**：
     - 对每条有效样本 $(t, i)$，计算 `inv_vol = 1.0 / clip(sigma_day[t, i], 0.01, 0.30)`；
     - 在同一截面 $S_t$ 内归一化使均值等于 1：$w_{t,i} = \text{inv\_vol}_{t,i} / \text{mean}_{j \in S_t}(\text{inv\_vol}_{t,j})$；
     - $L_{\text{main}} = \text{mean}_{(t,i) \in \text{block}}\big(w_{t,i} \cdot \text{SmoothL1}_{\beta=1.0}(\hat{y}_{t,i}, y^{\text{res}}_{t,i})\big)$（在标准化的主目标空间上计算，反标准化后保持原始残差收益量纲，与锁定 `entry_thresh = 0.0020` 天然对齐）。
  2. **4 个辅助头损失**：沿用 `M0` 的 `aux_weight = 0.25`（对缺失槽掩码忽略）。
  3. **风险调整截面 Pearson IC 损失（`lambda_ic = 0.10`）**：
     - 对块内有效成员数 $|S_t| \ge 4$ 的每个截面 $t$，构造风险调整目标 $r^*_{t,i} = y^{\text{res}}_{t,i} / \text{clip}(\sigma_{\text{day},t,i}, 0.01, 0.30)$；
     - 计算该截面预测 $\hat{y}_t$ 与 $r^*_t$ 的 Pearson 相关系数 $\rho_t = \frac{\sum (\hat{y}_{t,i} - \bar{\hat{y}}_t)(r^*_{t,i} - \bar{r}^*_t)}{\sqrt{\sum (\hat{y}_{t,i} - \bar{\hat{y}}_t)^2 + 10^{-8}} \sqrt{\sum (r^*_{t,i} - \bar{r}^*_t)^2 + 10^{-8}}}$；
     - $L_{\text{ic}} = \text{mean}_{t:|S_t|\ge 4}(1.0 - \rho_t)$。
  4. **总损失**：`L_total = L_main + 0.25 * L_aux + lambda_ic * L_ic`（`lambda_ic = 0.10`）。
- **早停指标（与训练目标对齐）**：验证段按 `val_score = L_main_val + lambda_ic * L_ic_val` 最小化早停（`max_epochs = 30`, `patience = 6`, `AdamW lr = 0.001, weight_decay = 0.001, grad_clip = 1.0`），并记录同口径 eval 曲线。
- **推理阶段**：`mlp_cs_attn` 按时间戳 `t` 整截面送入前向（仅使用当期 `in_trade_pool` 或全部入窗样本？**锁定口径**：与训练段和 `residual_labels` 保持一致，推理时将同一时刻 `t` 的全部入窗有效合约作为一个截面送入注意力层，确保训练/推理截面分布一致，绝不混入未来时刻）。

---

## 3. 实验矩阵（4 场严格正交对照，零自由调参）

所有 4 场统一：21 折（`2021-03 ~ 2026-05`）、3×3 种子、5 档成本、基础 D0 规则 + **`trading.deadband_post_scale: true`**、`fold_cache: true`（指纹纳入 `models_cs.py` / `train_cs.py`）。

| Run ID | 配置文件 | 模型架构 | 标签与调仓周期 | 训练范式 | 核心对照问题 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `p18_a_vol_cs` | `configs/indep_ai/p18_a_vol_cs.yaml` | `M0` (`28→96→64`, 9.6k) | 24H / 每日 (`stride=1`, `purge=24`) | 20 日顺序块 + 波动倒数加权 Huber + `0.10 * L_ic` | **对照 `p17_db_c0_seq`**：纯检验“波动加权 + 截面 IC 损失”的增量 |
| `p18_b_cs_attn` | `configs/indep_ai/p18_b_cs_attn.yaml` | `mlp_cs_attn` (~45k) | 24H / 每日 (`stride=1`, `purge=24`) | 同 `p18_a_vol_cs` | **对照 `p18_a_vol_cs`**：纯检验“跨币种自注意力”的增量 |
| `p18_c_p72_m0` | `configs/indep_ai/p18_c_p72_m0.yaml` | `M0` (`28→96→64`, 9.6k) | **72H / 每 3 日** (`stride=3`, `purge=72`) | 同 `p18_a_vol_cs` | **对照 `p18_a_vol_cs`**：纯检验“72H 周期 + 3 日调仓”降换手与净夏普效应 |
| `p18_d_p72_cs_attn` | `configs/indep_ai/p18_d_p72_cs_attn.yaml` | `mlp_cs_attn` (~45k) | **72H / 每 3 日** (`stride=3`, `purge=72`) | 同 `p18_a_vol_cs` | **三合一旗舰**：新损失 + 跨币种注意力 + 72H 低换手 |

---

## 4. 事前登记裁决标准与独立对比报告

- 新增独立模块 `src/indep_ai/compare_p18.py` + 入口 `scripts/compare_phase18.py`（直接复用 `src/indep_ai/eval_common.py`，不改写 `compare_p9.py` / `compare_p16.py` / `compare_p17.py`）。
- 产出随代码入库的报告：`reports/indep_ai/phase18_cs_paradigm/comparison.{md,json}`。
- **G2 六项核心门槛**（0.08% 基准 3 组中位数，同时对照已登记 `G2-0 / P13_BASE` 与同规则 `p17_db_g2_0`）：
  1. 21 折净夏普 `>= 参照 + 0.15`；
  2. 近 10 折（`2023-12 ~ 2026-05`）净夏普 `>= 0.80`；
  3. 3 组离散度 `< 参照极差`；
  4. 年化单边换手 `<= 90.0×`；
  5. 与 `T3_ASVOL` 日收益 `|ρ| <= 0.20`；
  6. Gate 1 全绿（`uv run pytest -q` 0 failed / 0 skipped / 0 warnings，`ruff` 活跃代码 0 告警，AST 隔离与封存全过，账务恒等式 `< 1e-9`）。
- **72H 附加稳健性门槛**：3 日起始相位（`phase = 0, 1, 2`）在 0.08% 档的净夏普极差 `< 0.275`，且最差相位净夏普 `>= 0.90`。
- **配对 Bootstrap**（10 天循环区块 × 10,000 次，种子 20261215，90% 区间）：必报 `p18_a − p17_db_c0_seq`、`p18_b − p18_a`、`p18_c − p18_a`、`p18_d − p18_c`、`p18_d − p17_db_c0_seq` 及全部 4 场对 `G2-0` 的差值。
- **晋级红线**：若任一候选达成 **6/6 全通**（72H 另需通过附加相位稳健性），标记为 **「G2 候选通过，待进入 Phase 19 联合层（`Q1_GUARD` 替换/并列审计）」**，**严禁解封 `2026-06-01+` 盲测集**。

