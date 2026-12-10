# PHASE3_STF_SPEC.md — 阶段三：时空多任务深度量化架构规格书（Crypto-STF）

> **战略定位**：跳过手工表格树的边际特征工程，直接升级到端到端时空多任务深度学习架构（**PatchTST 时序编码器 + FiLM 宏观门控 + 跨币种自注意力**），将**全市场无标注 K 线自监督预训练（千万级行）**、**全小时滑动采样 + 指数时间衰减（百万级切片）**、**多任务联合排序损失**与**美股/美元宏观状态（QQQ / DXY / VIX）**统一到同一底座中。
> **核心铁律**：模型输出仅为 `(timestamp, symbol, score)`，最终**必须原封不动送入已锁定的 `src/judge/` 裁判层**，与 `p1v2_expE_net_24h_ema`（净夏普 0.36 / 0.41）在完全相同的资金费率与单边 `0.08%` 摩擦口径下正面对决。

---

## 0. 前置锁层 Bug 修复与报告增强

在启动 Phase 3 前，先完成两项获批的锁层修复（必须同步补齐单元测试，并保证原有 253 条测试零破坏）：

1. **`src/judge/portfolio.py`（`cap_weights` 全部触顶封顶）**：当所有合约均超过 `cap`（`not free.any()`）时，显式返回 `np.minimum(w, cap)`，与函数文档一致。
2. **`src/judge/backtester.py`（`turnover()` 确定性求和）**：将 `set(old) | set(new)` 改为 `sorted(set(old) | set(new))`，消除跨进程浮点末位不确定性。
3. **报告指标补充（`src/pipeline.py` 与 Phase 3 评估共用）**：
   - 在 `summary.md` 与 `summary.json` 中新增 **`realized_btc_beta`**（样本外组合日收益对 BTC 日收益的 OLS 回归斜率）与日收益相关系数，用于检验策略是否真正脱离“做空高波山寨 Beta”；
   - 保留五组分层均值表的同时，补充**五组分层中位数年化收益**与 G5−G1 多空价差。

---

## 1. 宏观跨市场数据接入与严格防前视对齐（`src/data/macro.py`）

### 1.1 数据源与拉取脚本（`scripts/build_macro.py`）
- 在 `pyproject.toml` 新增可选依赖组 `dl`（包含 `torch`、`yfinance` 等；Windows 本地 RTX 3060 安装 CUDA 版 PyTorch）。
- 用 `yfinance` 拉取以下 3 个标的的日线数据（`2022-08-01` ~ 面板终点，预留 60 个交易日预热）：
  - `QQQ`（纳斯达克 100 ETF）
  - `DX-Y.NYB`（美元指数 DXY）
  - `^VIX`（CBOE 恐慌指数）
- 原始与清洗后的日线表存至 `data/macro/macro_daily.parquet`（不入库）；数据体检汇总存至 `reports/macro_health/macro_health.md` 与 `.json`（入库）。

### 1.2 绝对防泄露时间戳对齐铁律（必须通过单测）
- 美股常规交易收盘时间为美东 16:00（夏令时 20:00 UTC / 冬令时 21:00 UTC）。
- 为全年绝对保守、无夏令时漏洞，强制规定：**交易日 `D` 的宏观日线数据，仅在 `D 22:00:00 UTC` 及之后的加密 1H K 线上才可见**（严禁把 `D` 日收盘价对齐到 `D 00:00 UTC`！）。
- 对齐方式：为每条日线打上 `available_ts = D 22:00:00 UTC`，按 `timestamp >= available_ts` 向后 `join_asof(strategy="backward")` 对齐到 1H 网格（周末与美股休市日自动沿用最近已收盘值）。

### 1.3 4 维宏观状态向量（严格按交易日向后滚动计算）
1. `qqq_ret_5d_z`：QQQ 5 交易日对数收益，相对过去 60 交易日滚动 Z-Score，裁剪 `[-5, 5]`；
2. `qqq_ma20_dist_z`：`ln(QQQ / MA20(QQQ))`，60 交易日滚动 Z-Score，裁剪 `[-5, 5]`；
3. `dxy_ret_5d_z`：DXY 5 交易日对数收益，60 交易日滚动 Z-Score，裁剪 `[-5, 5]`；
4. `vix_log_z`：`ln(VIX)` 的 60 交易日滚动 Z-Score，裁剪 `[-5, 5]`。

---

## 2. 内存常驻滑动序列数据集（`src/dl/dataset.py`）

### 2.1 10 通道单币因果原生序列（`T = 168` 小时 = 7 天，`F = 10`）
直接从现有 `data/panel` 1H 面板计算，**严禁全历史均值方差标准化**，全部采用局部因果变换与稳健截断：

| 通道索引 | 名称 | 因果计算公式（`EPS = 1e-8`） | 裁剪范围 |
| :--- | :--- | :--- | :--- |
| 0 | `log_ret_1h` | `ln(close_t / close_{t-1})` | `[-0.25, 0.25]` |
| 1 | `hl_range` | `(high - low) / (close + EPS)` | `[0.0, 0.30]` |
| 2 | `body_ratio` | `(close - open) / (high - low + EPS)` | `[-1.0, 1.0]` |
| 3 | `upper_wick` | `(high - max(open, close)) / (high - low + EPS)` | `[0.0, 1.0]` |
| 4 | `lower_wick` | `(min(open, close) - low) / (high - low + EPS)` | `[0.0, 1.0]` |
| 5 | `log_vol_chg` | `ln((quote_volume + 1) / (rolling_mean_24h(quote_volume) + 1))` | `[-5.0, 5.0]` |
| 6 | `taker_buy_ratio` | `taker_buy_quote_volume / (quote_volume + EPS) - 0.5` | `[-0.5, 0.5]` |
| 7 | `funding_scaled` | `funding_rate.fill_null(0.0) * 100.0` | `[-3.0, 3.0]` |
| 8 | `mark_basis_scaled` | `((close - mark_close) / (mark_close + EPS)) * 100.0` | `[-5.0, 5.0]` |
| 9 | `rel_ret_btc_1h` | `log_ret_1h - btc_log_ret_1h` | `[-0.25, 0.25]` |

- **零拷贝内存布局**：按合约紧凑存储 `float32` 数组（全市场 1,391 万行 × 10 通道仅约 550 MB，轻松常驻 64GB RAM），按 `(timestamp, symbol)` 索引即时切片组装 `[B, N_max=60, T=168, F=10]` 张量与布尔掩码 `tradable_mask: [B, N_max]`。

### 2.2 防泄露季度滚动切分与大样本采样策略
- **评估区间严格对齐基线**：OOS 仍锁定 `2023-12-01` ~ `2026-11-30`（共 36 个月）。
- **季度滚动（12 折）**：每 3 个自然月重训一次（`test_months = 3`, `step_months = 3`）；训练窗采用**带上限的扩展窗**（起点 `2022-12-01`，随折推进从 12 个月逐步扩展到最多 `max_train_months = 36` 个月，让模型完整见过牛熊两市）。
- **隔离期（Embargo）**：强制 `embargo_hours = 72`（因为辅助预测头覆盖未来 72H 净收益，所有训练样本标签右端必须严格 `< test_start` 且样本时间戳 `<= test_start - 72h`）。
- **全小时滑动采样 + 指数时间衰减（Stage 2）**：
  - 训练窗内按 `train_stride_hours = 2`（每 2 小时取一个截面，比 24H 单相位多 **12 倍**截面，支持配置为 `1`）采样可交易币池 `U_t`，单折有效币-时点样本量达 **25 万 ~ 75 万+**；
  - 对每个训练截面施加指数时间衰减权重：$w(t) = \exp(-\ln 2 \cdot \frac{t_{\text{train\_end}} - t}{180\text{ 天}})$，兼顾跨周期泛化与近期微观结构适应性。

---

## 3. 时空多任务模型架构（`src/dl/model.py`，PyTorch，约 3M~5M 参数）

```text
输入:
  x_seq:  [B, N, T=168, F=10]    (N <= 60 可交易币)
  mask:   [B, N]                 (True = 有效可交易且历史长度 >= 168)
  x_macro:[B, 4]                 (严格收盘后对齐的 QQQ/DXY/VIX 状态)
```

1. **Temporal PatchTST Encoder（单币时序编码）**：
   - 将每个币的 `[T=168, F=10]` 按 `patch_len = 8, stride = 4` 切分为 `P = 41` 个 Patch（每个 Patch 展平为 `80` 维），经线性投影到 `d_model = 128` + 可学习位置编码；
   - 经 **3 层 Pre-Norm TransformerEncoder**（`n_heads = 4, dim_ff = 256, dropout = 0.15, activation = "gelu"`）；
   - 输出池化：拼接最后 1 个 Patch 与全序列平均池化后投影回 `d_model = 128` → 得单币表征 `h_time: [B, N, 128]`。
2. **FiLM 宏观门控调制层（Feature-wise Linear Modulation）**：
   - `x_macro: [B, 4]` → 2 层 MLP（`4 → 64 → 256`，最后一层零初始化）→ 拆分为 `gamma, beta: [B, 1, 128]`；
   - 调制：`h_mod = (1.0 + gamma) * h_time + beta`。
3. **Cross-Sectional Attention（跨币种自注意力）**：
   - 经 **2 层 Pre-Norm TransformerEncoder**（`d_model = 128, n_heads = 4, dim_ff = 256, dropout = 0.15`）在 `N` 维交互，传入 `src_key_padding_mask = ~mask`，确保填充位/不可交易币**绝对不参与注意力权重计算**（单测强制验证）→ 输出 `h_xs: [B, N, 128]`。
4. **多任务预测头与复合损失（`src/dl/losses.py`）**：
   - **主头 `pred_net_24h`**：预测 24H 资金费率后净收益 `net_fwd_ret_24h`（截面 RankNorm 标靶）→ 损失：`L_main = NegPearsonICLoss(pred, y_24h) + 0.5 * HuberLoss(pred, y_24h)`（按截面的有效掩码与时间衰减权重加权）。
   - **辅头 1 `pred_net_8h` / `pred_net_72h`**：分别预测 8H 与 72H 净收益（同样 `NegPearsonICLoss + 0.5 * HuberLoss`，总权重各 `0.25`）。
   - **辅头 2 `pred_vol_24h` / `pred_fund_24h`**：分别预测未来 24H 对数实现波动率与未来 24H 累计资金费率（Huber 损失，权重各 `0.20`）。
   - **验证早停**：仅切取每个训练窗时间尾部的 10% 截面（与训练段之间再留 72h 隔离）作为验证集，按验证集 `24H Net RankIC` 选最优 checkpoint，**绝不碰测试窗**。

---

## 4. 两阶段训练与硬件适配（Local-First + Colab 兼容）

1. **Stage 1：全市场无标注自监督预训练（`src/dl/pretrain.py`，按折严格防泄露）**
   - 仅使用当前折 `timestamp <= train_end` 内**全部合约（含 671 币，不仅限 Top 60）**的 1H 原始序列（步长可配如 `pretrain_stride_hours = 4` 或 `2`）；
   - 随机遮挡每条序列 `35%` 的时间 Patch（用可学习 `[MASK]` token 替换），经 Temporal PatchTST Encoder + 轻量线性重建头，对被遮挡 Patch 的 10 通道做 Huber 重建损失；
   - 完成后将 Temporal Encoder 权重载入 Stage 2（支持配置 encoder 学习率倍率为 `0.3`）。
2. **本地 RTX 3060 6GB 与 Colab L4 统一适配**：
   - 支持 `--device auto`、`amp_dtype: fp16`（3060）/ `bf16`（L4/A100）、`micro_batch_size: 8` + `grad_accum_steps: 4`（等效 `B = 32`）；
   - 每折训练完立即落盘 `outputs/<run_id>/checkpoints/fold_XX.pt` 与该折 OOS 预测，支持 `--resume` 断点续训；
   - 强制支持 `--smoke-test`（合成面板 20 币、`T = 64`、2 epochs、2 折，本地 3060 或 CPU 30 秒内跑通端到端）。
3. **锁定裁判层评估对接**：
   - 12 折推理拼出完整 OOS 预测表 `oos_predictions.parquet`（分别在 `offset=0` 和 `offset=12` 的 24H 截面上取 `pred_net_24h`），**直接送入现有 `src/judge/`（`inv_vol`、`enter_k=10 / exit_k=20`、`EMA α=0.5`、基准成本 `0.08%`）**输出完全同口径的 `summary.md` / `summary.json`。

---

## 5. 受控实验矩阵（固定 2 组，禁止搜参）

| 实验编号 | `run_id` / 配置文件名 | 训练模式 | 对比目标 |
| :--- | :--- | :--- | :--- |
| 表格树基线 | `p1v2_expE_net_24h_ema`（已存在，不重跑） | LightGBM 18 因子（24H + inv_vol + EMA 0.5） | 基准（净夏普 0.36 / 0.41） |
| **P3-Run1** | `p3_stf_s2_only` | 纯 Stage 2 多任务微调（无预训练），12 折 | 检验时空多任务 + 宏观 FiLM 架构本体 |
| **P3-Run2** | `p3_stf_pretrain_s1s2` | 每折 Stage 1 全市场 Masked 预训练 + Stage 2 微调 | 量化千万级无标注预训练的纯增量 |

生成横向对比报告 `reports/phase3_stf_ablation/comparison.md` 与 `comparison.json`，将 `phase1_baseline_v1`、`p1v2_expE_net_24h_ema`、`p3_stf_s2_only`、`p3_stf_pretrain_s1s2` 同表对比（含 `realized_btc_beta` 与 2023-12 / 2024 / 2025 / 2026 分年度净值）。

---

## 6. 必测用例与防泄露闸门

1. **`tests/test_macro_alignment.py`**：验证交易日 `D` 的宏观数据在 `D 21:00 UTC` 绝对不可见、在 `D 22:00 UTC` 才生效；篡改 `>= cutoff` 的宏观日线，`< cutoff` 的对齐特征逐元素误差为 0。
2. **`tests/test_phase3_model.py`**：验证张量形状、**Padding Mask 严格隔离**（任意篡改 `mask == False` 位置的币种序列，所有有效币的输出差异必须严格为 0）、FiLM 调制梯度流通、IC Loss 数值稳定性、以及 `--smoke-test` 命令行端到端。
3. **`tests/test_phase3_anti_leakage.py`（强制闸门）**：随机篡改 `cutoff` 及之后的全部行情面板与宏观日线，断言 `cutoff` 之前的输入序列张量、以及截止到 `cutoff` 之前的训练折产出的权重与样本外预测**逐元素一致**。
