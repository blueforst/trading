# PHASE3_V2_SPEC.md — 阶段三 v2（Crypto-STF 收益结构重构与空头风控消融规格书）

> **版本**：v3.5（Phase 3 v2）
> **基线提交**：`blueforst/trading` commit `e70ac6e`（413 passed）
> **研发定位**：保留 Crypto-STF 网络结构与宏观 FiLM 调制，聚焦解决阶段三 v1 暴露的三大核心量化根因——（1）`RankNorm + IC Loss` 对 G1 空头轧空长尾与负资金费失血失明；（2）`train_stride_hours=2` + `lr=1e-3` 导致的 1-Epoch 瞬时过拟合；（3）极端负费率与最高波动山寨币的空头凸性风险。
> **铁律**：本规格书所有超参均为事前锁定，**严禁**在看到样本外结果后自由搜参或微调阈值；原有 413 条测试必须 100% 保持通过。

---

## 0. 锁定裁判层 Bug 修复（前置必做）

### 0.1 修复 `src/judge/portfolio.py::cap_weights()` 多币触顶重分配 Bug
- **现象**：阶段三 v1 自查发现，当同一截面有 $\ge 2$ 个合约在迭代中触及 `cap` 时，上一轮已被封顶的合约在下一轮 `over = w > cap + 1e-15` 判定中变为 `False`，从而重新进入 `free` 集合并被二次分配超额权重。
- **修复方案（标准 water-filling）**：在 `cap_weights()` 循环外维护累积布尔掩码 `capped = np.zeros(raw.size, dtype=bool)`：
  1. 每轮仅检测尚未封顶且超限者：`newly_over = (~capped) & (w > cap + 1e-15)`；
  2. 若 `not newly_over.any()` 则结束循环；
  3. 更新 `capped |= newly_over`，`free = ~capped`；
  4. 若 `not free.any()`，返回 `np.full(raw.size, cap, dtype=float)`；
  5. 否则 `budget = gross - cap * capped.sum()`，`w = np.where(capped, cap, 0.0)`，`w[free] = budget * raw[free] / raw[free].sum()`。
- **验证要求**：在 `tests/test_judge_fixes.py` 新增多币逐轮触顶测试（例如 `raw=[100, 50, 10, 1, 1], gross=0.5, cap=0.10`），断言 `max(w) <= cap + 1e-12`、未全部触顶时 `abs(w.sum() - gross) <= 1e-12`、全部触顶时全为 `cap`。
- **历史报告说明**：无需重跑阶段一或阶段三 v1 历史报告（已在 v1 `PROGRESS.md` 中验证影响仅 ~0.01 Sharpe，不改变历史结论）；本阶段所有新实验自动采用修复后的 `cap_weights()`。

---

## 1. 收益目标与损失函数重构（实验层 `src/dl/`）

所有新增选项均设置与阶段三 v1 行为一致的默认值，确保旧配置与旧测试零破坏。

### 1.1 非对称波动率缩放净收益目标（`src/dl/dataset.py`）
在 `SampleParams`（或 `phase3.sample`）中新增字段 `target_transform: str = "rank_norm"`，支持两种取值：
- `"rank_norm"`（默认）：完全沿用阶段三 v1 逻辑（调用 `labels.add_rank_labels`）。
- `"vol_scaled_net"`（新增）：
  - 对三个收益头 $h \in \{24, 8, 72\}$，**不再做 `RankNorm`**，改为截面去中位数 + 后视波动率与持仓期平方根缩放 + **非对称截断 `[-5.0, +10.0]`**：
    $$y_{t,i}^{(h)} = \text{clip}\!\left(\frac{(r_{t,i}^{(h)} - F_{t,i}^{(h)}) - \operatorname{median}_{j \in U_t}\!\left(r_{t,j}^{(h)} - F_{t,j}^{(h)}\right)}{\max(\sigma_{t,i}^{168h}, \varepsilon) \cdot \sqrt{h}},\; -5.0,\; +10.0\right)$$
    - 其中 $r_{t,i}^{(h)} - F_{t,i}^{(h)}$ 来自裁判层 `net_fwd_ret_{h}h`，$\sigma_{t,i}^{168h}$ 为严格后视的 `sigma_vol`（与裁判层完全一致），$\varepsilon = 10^{-8}$。
    - 截断区间左端 `-5.0`、右端 `+10.0` 刻意不对称，让模型保留并感知山寨币暴力轧空的右偏肥尾。
  - 辅助头 `vol_24h` 与 `fund_24h` 保持原有截面 `RankNorm`（取值 `(-1, 1)`），维持数值尺度稳定。

同时，`PanelDataset.gather()` 返回字典新增字段 `"net_ret_24h"`（形状 `[B, N]`，`float32`）：
- 取自 `self.mem_net_return[flat]`（即裁判层真实 24H 净收益 $r - F$），无效/缺失位置填 `0.0`；
- 仅供 `portfolio_pnl` 损失函数计算可微组合收益，**严禁进入任何输入特征**；回测账本仍严格使用未裁剪的原始 `fwd_ret` 与 `funding_hold`。

### 1.2 可微组合净收益 + 非对称下行惩罚损失（`src/dl/losses.py`）
在 `LossParams` 中新增以下字段（默认保持 v1 行为）：
- `mode: str = "ic_huber"`，可选 `"ic_huber"` | `"portfolio_pnl"`
- `pnl_tau: float = 0.25`（Softmax 温度，> 0）
- `pnl_var_weight: float = 0.05`（方差惩罚系数，$\ge 0$）
- `pnl_downside_weight: float = 0.15`（下行半方差二次惩罚系数，$\ge 0$）
- `pnl_ret_clip: tuple[float, float] = (-0.50, 1.00)`（损失计算中对单币 24H 净收益的数值稳定截断，保留非对称右尾至 `+100%`）

当 `mode == "portfolio_pnl"` 时：
1. **主头 `pred_net_24h`**：
   - 在每个有效币数 $\ge 2$ 的截面 $t$ 内，仅对 `valid[t]` 为 True 的币计算预测分数的均值 $\mu_t$ 与标准差 $\sigma_t$，得到标准化分数 $\tilde{s}_{t,i} = (\hat{s}_{t,i} - \mu_t) / (\sigma_t + 10^{-6})$；无效位置在 Softmax 前置为 $-\infty$。
   - 构造可微 Dollar-Neutral 权重：
     $$w^{\text{long}}_{t,i} = \operatorname{softmax}_i\!\left(\frac{\tilde{s}_{t,i}}{\tau}\right), \quad w^{\text{short}}_{t,i} = \operatorname{softmax}_i\!\left(\frac{-\tilde{s}_{t,i}}{\tau}\right), \quad w_{t,i} = 0.5\,w^{\text{long}}_{t,i} - 0.5\,w^{\text{short}}_{t,i}$$
   - 计算截面可微组合净收益（百分数口径，乘以 100 使其与 Huber 损失同量级）：
     $$R_t^{\%} = 100 \cdot \sum_{i} w_{t,i} \cdot \operatorname{clip}\!\left(r^{\text{net}}_{t,i},\; -0.50,\; +1.00\right)$$
   - 逐截面效用损失（严格按截面可加，与现有微批次梯度累积的 `loss_terms` / `normalize_terms` 机制完全等价）：
     $$\ell_t^{\text{pnl}} = -R_t^{\%} + \gamma_{\text{var}} (R_t^{\%})^2 + \gamma_{\text{down}} \max(0, -R_t^{\%})^2$$
   - 主头总损失 = `head_weights[0] * (pnl 项 + net_huber_weight * huber 项)`，其中 `pnl` 项归入截面级归一化分母（同 `.ic` 分母 $\sum_b w_b \cdot \mathbb{I}[\text{usable}_b]$），`huber` 项归入元素级归一化分母（同 `.huber` 分母），从而严格保持微批次梯度累积等价性。
2. **辅助头**：
   - `pred_net_8h`、`pred_net_72h` 沿用 `NegPearsonIC + 0.5 * Huber`（作用于 `targets`）；
   - `pred_vol_24h`、`pred_fund_24h` 沿用 `Huber`。

### 1.3 验证集早停指标升级（`src/dl/train.py`）
在 `TrainParams` 中新增字段 `val_metric: str = "rank_ic"`，支持：
- `"rank_ic"`（默认）：沿用 v1 验证集 24H 净收益 RankIC。
- `"ls_net_sharpe"`（新增）：
  - 在验证集各截面上，对 `mem_valid` 为 True 的币按主头预测分数降序排序，取 Top-$k$ 与 Bottom-$k$（$k = \min(10, \lfloor n/2 \rfloor)$，$n < 4$ 的截面跳过）的等权 24H 净收益差：
    $$R_t^{\text{val}} = 0.5 \cdot \operatorname{mean}(\text{Top-}k\text{ 的 } r^{\text{net}}) - 0.5 \cdot \operatorname{mean}(\text{Bottom-}k\text{ 的 } r^{\text{net}})$$
  - 计算验证集截面序列的夏普比率 $\operatorname{mean}(R^{\text{val}}) / \operatorname{std}(R^{\text{val}}, \text{ddof}=1)$（若样本数 $< 2$ 或标准差 $< 10^{-12}$ 则回退为 $\operatorname{mean}(R^{\text{val}})$），以该值最大作为最优 checkpoint 选择与早停依据。
  - 训练日志与 `fold_summary` 同时记录 `valid_metric`（及原有 `valid_rank_ic`），方便与 v1 对比。

### 1.4 修复训练动力学（配置文件级调整）
为根治阶段三 v1 的 1-Epoch 瞬时过拟合（12/12 折在 Epoch 1 见顶），本阶段所有新训练配置统一采用以下事前锁定超参：
- `sample.train_stride_hours: 6`（原 `2`；`0 % 6 == 0` 且 `12 % 6 == 0` 满足相位整除约束，将 24H 目标重叠从 12× 降至 4×，同时训练提速约 3×）
- `model.dropout: 0.25`（原 `0.15`）
- `train.lr: 2.0e-4`（原 `1.0e-3`）
- `train.weight_decay: 0.03`（原 `0.01`）
- `train.max_epochs: 12`、`train.patience: 3`
- `train.val_metric: ls_net_sharpe`
- `pretrain.enabled: false`（先隔离验证目标函数、Loss 与空头风控，不混入 Stage 1 变量）

---

## 2. 因果空头风控扩展（`src/judge/portfolio.py`，默认关闭）

在 `PortfolioParams` 中新增两个严格因果（仅使用 $t$ 时刻已知信息）、默认关闭的可选参数，确保原有所有配置与测试行为逐字节不变：

1. **`short_max_vol_rank: float | None = None`**（取值 `(0, 1]`）
   - 在调仓截面 $t$ 的可交易候选池 `eligible` 内，对 `sigma_vol` 升序计算截面百分位秩 `vol_pct = rank(sigma_vol, method="average") / n`。
   - 凡 `vol_pct > short_max_vol_rank` 的最高波动合约加入 `no_enter_short`（与现有 `short_min_funding` 取并集），**禁止新开空仓**；已持有的空仓仍按 `exit_k` 规则正常管理。
   - 若启用 `short_max_vol_rank` 而 `scores` 缺少 `sigma_vol` 列，抛出明确 `ValueError`。
2. **`short_rank_skip: int = 0`**（非负整数）
   - 构造空头名次 `rank_bottom` 时，将预测分最低的前 `short_rank_skip` 名从空头候选排名中排除（或使其不参与新开空仓且跌出持有区），使第 `short_rank_skip + 1` 名成为空头第 1 顺位，后续 `enter_k` / `exit_k` 从新顺位起算。
   - 具体实现约定：对升序排列的 `bottom["symbol"]`，切片 `bottom_candidates = bottom["symbol"][params.short_rank_skip:]`，并按 `1..len(bottom_candidates)` 赋名次写入 `rank_bottom`；被跳过的最极端币不再出现在 `rank_bottom` 中，既不会新开空仓，若原已持有也会在本次调仓自然平仓（躲开极端轧空区）。
   - 约束：需满足 `short_rank_skip >= 0`；默认 `0` 时 `bottom["symbol"][0:]` 与原逻辑完全等价。

### `src/phase3.py` 与 `funding_last` 对齐要求
- 当 `params.portfolio.short_min_funding is not None` 时，`src/phase3.py` 在将 OOS 预测送入 `backtest_predictions()` 前，必须附上严格截至信号时刻 $t$ 的 `funding_last` 列（复用阶段一 `src/pipeline.py` 的同口径实现，严禁使用未来 `funding_hold`），并补防泄露测试确认。
- 同时扩展 `scripts/run_phase3.py` 支持可选参数 `--reuse-predictions <source_output_dir>`（或在 `src/phase3.py` 提供轻量复用入口）：当两个配置仅 `judge.portfolio`（或 `judge.cost`）不同、模型与训练/切分指纹完全一致时，可直接读回已有 `oof_predictions` 执行锁定裁判层回测与报告生成，避免重复 GPU 训练。

---

## 3. 受控消融实验矩阵（3 场正式运行 + 1 项轻量空头诊断）

| 实验 ID | 配置文件 | 改动变量（相对上一行） | 预计本地 3060 耗时 |
| :--- | :--- | :--- | :--- |
| **P3.5-Run1** | `configs/p35_stf_volscaled.yaml` | 相对 P3-Run1：修训练动力学（`stride=6, lr=2e-4, dropout=0.25, wd=0.03`）+ `target_transform=vol_scaled_net` + `val_metric=ls_net_sharpe`；仍用 `loss.mode=ic_huber`、无空头保护 | ~15–25 分钟 |
| **P3.5-Run2** | `configs/p35_stf_pnl_loss.yaml` | 仅将 `loss.mode` 改为 `portfolio_pnl`（`pnl_tau=0.25, pnl_var_weight=0.05, pnl_downside_weight=0.15, net_huber_weight=0.25`）；无空头保护 | ~15–25 分钟 |
| **P3.5-Run3** | `configs/p35_stf_pnl_guarded.yaml` | 复用 P3.5-Run2 预测，仅在 `judge.portfolio` 开启双空头保护：`short_min_funding=-0.0003`（8H 费率 < -0.03% 不新开空）+ `short_max_vol_rank=0.80`（剔除截面波动率最高 20% 新开空） | < 1 分钟 |

### 附加轻量诊断（零重训）
基于 **P3.5-Run2** 的 OOS 预测，在横向对比报告 `reports/phase3_v2_ablation/comparison.md` 中追加一张 **空头毒区诊断表**，同口径汇报以下 4 组组合层重放结果（均含 `offset 0 / 12` 的净夏普、净年化、MDD、累计资金费支出、空头价格 PnL）：
1. `skip=0`、无保护（即 P3.5-Run2）
2. `skip=0` + 双保护（即 P3.5-Run3）
3. `skip=5`、无保护（跳过底部 5 个极值币，验证 G2 做空假说）
4. `skip=5` + 双保护

---

## 4. 验收测试与报告要求

1. **新增单元测试 `tests/test_phase3_v2.py`**：
   - `vol_scaled_net` 非对称截断 `[-5, +10]`、零前视、缺失值处理；
   - `portfolio_pnl` 损失数值稳定性、微批次梯度累积与整批计算严格等价（`rtol=1e-5`）、下行惩罚非对称性（模拟 `-10%` 轧空损失显著大于 `+10%` 盈利对称值）、反向传播无 NaN/Inf；
   - `ls_net_sharpe` 验证早停指标计算正确性；
   - `short_max_vol_rank` 与 `short_rank_skip` 的严格因果性、多空无重叠、空头不足 $k$ 个时权重封顶正确性，以及默认关闭时与原版结果逐字节一致；
   - `funding_last` 在 Phase 3 管线中的防泄露测试（篡改 $t$ 之后的未来 `funding_rate` 不改变 $t$ 时刻权重）。
2. **全量对比报告**：
   - 输出 `reports/phase3_v2_ablation/comparison.md` 与 `comparison.json`，将 `p1v2_expE_net_24h_ema`、`p3_stf_s2_only`、`p3_stf_pretrain_s1s2`、`p35_stf_volscaled`、`p35_stf_pnl_loss`、`p35_stf_pnl_guarded` 六组实验同台对比（含五分位**均值与中位数**、多空分腿价格 PnL 与资金费支出、分年度净值、各折最佳 Epoch 分布以确认是否消除 1-Epoch 过拟合）。
3. **停机验收**：
   - 无论三组实验是否通过 Gate 3，均**严禁自行调整超参再跑一轮**；如实记录结果、`git push` 后交由研发团队决策下一步（继续迭代路线 A 或切换路线 B）。
