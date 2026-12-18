# 阶段十六 · 换手归因与交易成本感知训练（归档说明）

> 本文件为阶段十七-ENG 修复 6.1 补写的归档说明：原任务书与规格书由研发团队随任务下达、尚未入库（`docs/` 里没有原件），
> 阶段十六的实际实现口径与验收摘要以已入库的 `reports/indep_ai/phase16_cost_aware/` 与 `tests/test_phase16_cost_*.py` 为准。
> 本文件里的数字全部由脚本从落盘的 `comparison.json` / `turnover_attribution.json` 插值；口径以对比报告第 7 节与 PROGRESS.md 阶段十六记录为准。

## 1. 范围

- **Step 1 · 换手归因（只读诊断）**：`src/indep_ai/turnover.py` + `scripts/diagnose_phase16_turnover.py`（`sources` / `controls` 子命令）；
  对四条源账本（`G2-0` / `M0` / `M2` / `A1`）的基准档账本逐笔拆腿、按回测器只读决策追踪定触发原因，先对账再归因；
  另有纯规则不反手对照（`trading.no_reversal: true`，默认关闭，零重训复用源运行预测，只做归因、不单独计分）。
  产物：`turnover_attribution.{md,json}`、`turnover_control.{md,json}`、`turnover_detail.json`。
- **Step 2 · 交易成本感知训练第一批**：`src/indep_ai/cost_aware.py` + 四份配置 `configs/indep_ai/p16_{c0_seq,c1_fee,c2_gross,c2_net}.yaml`
  （`run_phase9_indep_ai.py --config …`）；默认关闭的 `model.params.cost_aware`（20 个自然日时间块、一块一步、可导账本按原回测器逐块精确回放，
  梯度只经决策驱动且按开盘成交的数量经线性化代理回传，块边界截断梯度、恒等式误差逐块断言 ≤ 1e-8，早停仍只看验证段主任务 Huber）；
  四场各 21 折 × 9 种子只跑一次、零调参（`M0` 骨架 9,637 参数多任务 MLP，D0 交易规则，`run.fold_cache` 开启）。
  横向对比：`src/indep_ai/compare_p16.py` + `scripts/compare_phase16.py` → `comparison.{md,json}`。
  第二批（`M2` 骨架复制、`C3` / `C4` / `C5`）未启动；`S0` / `S1` / `S2` 继续暂缓。

## 2. 事前锁定的常数（取自 `comparison.json` 的 `thresholds`）

- 晋级核对：原 G2 六项核心标准，唯一参照 `G2-0`；阈值 `{"sharpe_gain": 0.15, "recent_sharpe": 0.8, "turnover_max": 90.0, "abs_corr": 0.2, "luna_loss_cut": 0.4}`。
- 配对 Bootstrap：`{"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.9}`。
- 成本感知训练：`{"chunk_days": 20, "lambda_fee": 0.1, "lambda_gross": 0.1, "return_scale": 0.01, "surrogate_tau": 0.0004, "surrogate_tau_deadband": 0.0075}`；四个变体（λ_fee, λ_gross）`{"C0-seq": [0.0, 0.0], "C1": [0.1, 0.0], "C2-gross": [0.0, 0.1], "C2": [0.1, 0.1]}`。
- 暴露下降判读阈值：`0.05`（只描述、不进入判定）。

## 3. 结论摘要（从落盘 JSON 插值）

- 手续费花在哪：4 条账本、3 个集成组中位数的再中位：开仓 33.5% / 平仓 33.1% / 反手 9.3% / 同向调仓 20.6%（其中机械调仓 14.4%）/ 强制退出 1.7%（各类占比是逐账本、逐集成组取中位数后再取中位数，合计不必恰为 100%）。⚠ 主成本不是来自可避免的主动反手 / 同向调仓：反手 + 同向调仓合计 30.0%，低于开仓 + 平仓的 66.6%——手续费的大头是开仓 / 平仓本身的换手；不反手对照的手续费变化为 -10.0% ~ -2.5%。
- 成本感知训练的增量：主对照 `C2` 对 `C2-gross` 净夏普差 0.087 [-0.422, 0.463]（方向为正但区间含 0（证据不足））；`C2` 对 `C0-seq` 净夏普差 -1.164 [-1.847, -0.733]（区间不含 0（显著为负））；`C1` 对 `C0-seq` 净夏普差 -0.226 [-0.551, 0.053]（方向不为正（点估计 ≤ 0））；`C0-seq` 对 `C0` 净夏普差 0.097 [-0.274, 0.469]（方向为正但区间含 0（证据不足））；四个候选对唯一参照 `G2-0`：`C0-seq` 0.173 [-0.445, 0.759]、`C1` -0.052 [-0.735, 0.540]、`C2-gross` -1.077 [-1.857, -0.427]、`C2` -0.990 [-1.832, -0.428]。六项核心通过项数：`C0-seq` 5 / 6、`C1` 4 / 6、`C2-gross` 2 / 6、`C2` 2 / 6。
- 改善是否来自暴露下降：`C2` 对 `C2-gross`：有改善，且伴随暴露下降；`C2` 对 `C0-seq`：没有改善（净夏普不高于对照）；`C1` 对 `C0-seq`：没有改善（净夏普不高于对照）；`C0-seq` 对 `C0`：有改善，且伴随暴露下降。判读只比较两侧净夏普的大小，不代表候选本身为正。
- **保留哪条路线**：四个候选都不提名；保留现役路线 `C0`（G2-0 与 C0 里 0.08% 档跨组中位净夏普较高的一方）。

### 六项核心门槛逐候选核对

- `C0-seq`: 5 / 6（sharpe_gain=✓、recent_sharpe=✓、seed_range=✓、turnover=✗、corr=✓、gate_1=✓）
- `C1`: 4 / 6（sharpe_gain=✗、recent_sharpe=✓、seed_range=✗、turnover=✓、corr=✓、gate_1=✓）
- `C2-gross`: 2 / 6（sharpe_gain=✗、recent_sharpe=✗、seed_range=✗、turnover=✗、corr=✓、gate_1=✓）
- `C2`: 2 / 6（sharpe_gain=✗、recent_sharpe=✗、seed_range=✗、turnover=✗、corr=✓、gate_1=✓）
- 参照 `G2-0`：0.08% 档中位净夏普 0.963，种子组极差 0.275，年化单边换手 66.9×，子时代（2023-12 ~ 2026-05（近期多轮切换周期））中位净夏普 1.286。
- 状态：`sealed` = True（封存盲测集与实盘前瞻封存区一个字节都没有读）、`gate_1` = passed。

## 4. 验收与测试

- Step 1 换手归因先对账再看归因（12 条账本 × 每账本 24 项检查全部通过才归因）；遗留的工程债务：
  `backtester.position_episodes` 按增量累加数量会留下 1e-13 量级的浮点残渣（已在阶段十七-ENG 修复 2 修掉：`EXIT_KINDS` 清零 + `1e-12` 容差）。
- 测试文件：`tests/test_phase16_cost_aware.py`（成交拆腿、触发归因、对账拒错、不反手对照的规则与 AST 隔离）、
  `tests/test_phase16_cost_training.py`（可导账本、变体常数、折缓存指纹与训练路径）、`tests/test_phase16_cost_comparison.py`（伪造入库树上的判定、落盘复现）。
- 阶段十六收工时 Gate 1：`uv run pytest -q` → 1518 passed, 1 skipped（跳过项是 Step 2 对比报告的落盘复现，报告落盘后单独执行转绿）；
  `uvx ruff check --select F,E9,B` 只剩锁定裁判层 `src/judge/` 既有的 6 条 B905。

## 5. 工程侧取的口径（原文照录对比报告第 7 节：请研发团队确认）

- 口径说明，请研发团队确认——规格书与任务书的原件不在仓库的 docs/ 里，以下是工程侧实现时取的口径：
- ① 代理温度 τ = 0.0004（= 平仓门槛 exit_thresh）、τ_deadband = 0.0075（= 0.25 × 调仓死区 0.03）；材料只写了「事先登记的平滑代理」，没有给数值。
- ② 「mean(f)」取块内逐日 (F_d / E_d) / 0.01 的算术平均（每天先按当日 0 点决策前的权益归一，再按天平均），不是按成交笔数平均；g 同理。
- ③ 一块一步：监督项把整块的 4H 五头样本作为一个批（不打乱、不切小批），交易项与之同一步；早停仍只看验证段主任务 Huber（不含交易项）；C0-seq 同样分块同一步但不回放。
- ④ 梯度只经「决策驱动且按开盘成交」的成交数量（线性化 t(s) = t0 + (∂t/∂s)(s − s0)）；退池、缺线强平、资金费 / 崩盘防线裁决只记账不回传；块边界截断梯度；账户级缩放按常数比例折算斜率，不做「若不触发上限」的反事实；没有虚拟腿。
- ⑤ 时间块是 20 个自然日的日历桶；最后一块止于最后一个 UTC 00 主决策日的 23:00，回放会读到 purge 区（fit_end, val_start）内的小时——信息面与最后一个训练标签的 24H 窗口一致，绝不越过验证段第一个决策时点（训练器有断言）。
- ⑥ C2 = Lpred − 0.1·(g − f) 实现为 Lpred + 0.1·f − 0.1·g；系数直接乘在已是 0.01 单位的 g / f 上；C2 的费用系数为 0 时损失与梯度逐位等于 C2-gross（单测锁定）。
- ⑦ 「改善是否来自暴露下降」的判读阈值（平均总敞口或持仓小时占比相对下降 ≥ 5%）由工程侧登记，只描述、不进入判定。
- ⑧ 本对比的全部数字来自各场已入库汇总与本地基准档账本 / 成交明细（读前交叉核对）；样本外绩效只来自原始逐小时回测器的独立重放，训练里的 g / f 只是训练目标。
- ⑨ 四个候选无论成败都在全部表格里列出；判定只用任务书登记的原 G2 六项门槛、唯一参照 G2-0，不看任何事后指标。

## 6. 引用

- 对比报告：`reports/indep_ai/phase16_cost_aware/comparison.{md,json}`；换手归因：`reports/indep_ai/phase16_cost_aware/turnover_attribution.{md,json}`、
  `turnover_control.{md,json}`、`turnover_detail.json`。
- 进度记录：`PROGRESS.md`（2026-12-18 阶段十六条目）；架构约定：`AGENTS.md` 第 2 节「换手归因与交易成本感知训练」行。
- 阶段十七-ENG 修复 1 的缩放后死区验证：`reports/indep_ai/phase17_eng_fix/deadband_fix_verification.{md,json}`（与本阶段 Step 1 的机械调仓归因相关）。
