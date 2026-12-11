# PHASE1_V2_SPEC.md — 阶段一受控消融实验规格书（资金费率净收益与低换手改造）

> **状态**：已获研发团队批准。本文档是 `docs/PHASE1_SPEC.md` 的增量规格书，授权工程侧在**不破坏既有基线与 175 条测试**的前提下，对裁判层做最小化向后兼容扩展，并执行 5 组受控消融实验。
> **红线重申**：严禁私自新增表外实验、严禁调优 LightGBM 超参、严禁下调基准成本（仍锁定单边 `0.08%`）以凑过关。

---

## 0. 对阶段一遗留工程与口径确认点的正式批复

研发团队已完成 `phase1_baseline_v1`（commit `9d0f7a0`）的代码审计与量化诊断，对 `PROGRESS.md` 中工程侧列出的全部待确认点正式拍板如下：

1. **工程入库项**
   - `reports/panel_health/` 随代码入库：**同意保留**。
   - 报告补齐 `feature_importance` 与逐折信息：**同意并要求本轮加上**。在 `summary.md`（及 `summary.json`）中追加：① 各相位特征增益占比表（Top 18 全量，按平均 gain 降序）；② 36 折样本外 RankIC 汇总（均值 / 中位数 / 最小 / 最大 / 正折占比 + 紧凑逐折明细表），使关键诊断随 `reports/<run_id>/` 一并入库。
2. **已实现的口径确认点**
   - `universe.py` 的 `adv_rank` 排序顺序（全市场先排再取交集）：**本轮保持不变**，确保与 `phase1_baseline_v1` 口径完全可比。
   - 调仓相位、`RankNorm` 公式、空截面延续持仓、评估起止点、`MAD=0` 跳过截断、`huber_delta=1.0`、以及“趋势一致 = 双相位日收益相关系数 > 0”：**全部确认通过，保持现状**。

---

## 1. 获批的裁判层最小化扩展（严格向后兼容）

所有新增参数均必须提供**与 v1 行为逐字节一致的默认值**，原有 175 条测试必须零修改通过。

### 1.1 `src/judge/labels.py`：资金费率调整后训练目标（`target_mode`）

在 `LabelParams` 中新增字段：
- `target_mode: str = "price"`，允许取值：`"price"` | `"net_funding"`。

行为约定：
- 当 `target_mode == "price"`（默认）：行为与 v1 完全一致，使用 `fwd_ret` 计算 `label`。
- 当 `target_mode == "net_funding"`：
  1. 在 `add_forward_returns`（或 `add_rank_labels` 前）新增列：
     `net_fwd_ret = fwd_ret - funding_hold.fill_null(0.0)`（当 `fwd_ret` 为 null 时 `net_fwd_ret` 仍为 null）。
  2. `add_rank_labels` 以 `net_fwd_ret` 替代 `fwd_ret` 计算横截面中位数去均值、波动率缩放与 `RankNorm_{[-1,1]}`，生成训练目标 `label`。
  3. **严禁修改回测账本口径**：`backtester.py` 永远使用真实的 `fwd_ret` 与 `funding_hold` 分别核算标的收益与资金费率收支。
- **配置路径**：`judge.label.target_mode`（缺省 `"price"`）。
- **指标补充**：`summary.md` 与 `summary.json` 中，样本外 RankIC 与五组分层需同时汇报：
  - 基于纯价格收益 `fwd_ret` 的 RankIC（保持与 v1 可比）；
  - 基于资金费率后净收益 `net_fwd_ret` 的 RankIC（`net_rank_ic`）与五组分层净年化收益。

### 1.2 `src/judge/portfolio.py`：可选信号平滑与空头极端负费率保护（默认关闭）

在 `PortfolioParams` 中新增两个**默认关闭**的可选参数：

1. **信号时间平滑（`score_ema_alpha: float = 1.0`）**
   - 取值范围 `(0.0, 1.0]`；默认 `1.0` 表示不做平滑（与 v1 完全一致）。
   - 当 `score_ema_alpha < 1.0` 时，在 `build_target_weights` 按时间顺序推进每个调仓截面时，对每个合约维护纯后视的平滑分数：
     - 若合约上一期有平滑分数 $s^{\text{ema}}_{i,t-1}$，则 $s^{\text{ema}}_{i,t} = \alpha \cdot s_{i,t} + (1 - \alpha) \cdot s^{\text{ema}}_{i,t-1}$；
     - 若合约首次出现或上一期缺失，则 $s^{\text{ema}}_{i,t} = s_{i,t}$。
   - **防泄露要求**：只允许依赖当前及历史截面分数，必须补写未来篡改单测验证误差为 0。
   - **配置路径**：`judge.portfolio.score_ema_alpha`（缺省 `1.0`）。

2. **空头极端负费率开仓门槛（`short_min_funding: float | None = None`）**
   - 默认 `None` 表示不启用过滤（与 v1 完全一致）。
   - 当配置了数值（例如 `-0.0005`，即单次结算 `-0.05%`）时：
     - `scores` 需传入严格截至 `t` 时刻的原始 `funding_last` 列（来自 `t` 及之前最近一次非零结算，**绝不可使用未来 `funding_hold`**）。
     - 在 `select_side` 构造**空头新开仓候选**（`enter`）时，若某合约 `funding_last < short_min_funding`，禁止新开空仓（已持有的空头合约仍按正常 `exit_k` 规则管理，避免触发不必要的高换手；若候选不足导致无法补满 `k` 个空头，则空头数量按实际合格数取，仍保持 `short_gross = 0.5` 等权或 `inv_vol` 归一化且受 `max_abs_weight` 约束）。
   - **配置路径**：`judge.portfolio.short_min_funding`（缺省 `null`）。

---

## 2. 受控消融实验矩阵（固定 5 组，禁止私自增删）

所有实验共享以下锁定条件：
- 面板与评估区间：`data.start: "2022-11-01"`、`data.eval_start: "2022-12-01"`、`data.end: null`（即评估 OOS `2023-12-01` ~ `2026-11-30`）。
- 因子集：沿用阶段一 18 个种子因子（`factors.names: all`），不新增因子。
- 模型与超参：沿用 LightGBM `huber`、300 棵树及 `phase1_baseline.yaml` 默认正则化参数，不做任何超参搜索。
- 成本口径：基准单边 `0.08%`，压力测试 `[0.0005, 0.0008, 0.0010, 0.0015]`。

请分别建立以下 5 份独立配置文件（放在 `configs/` 下），逐一运行并将汇总写入 `reports/<run_id>/`：

| 实验编号 | `run_id` / 配置文件名 | 相对上一级的唯一变量 | 关键参数配置 | 运行相位 (`--offset-hours`) |
| :--- | :--- | :--- | :--- | :--- |
| 基线对照 | `phase1_baseline_v1`（已存在，不重跑） | — | 8H, `price`, `equal`, `10/15` | `0 4` |
| **Exp A** | `p1v2_expA_net_label_8h` | 仅改训练目标为资金费率净收益 | `target_mode: net_funding`, 8H, `equal`, `10/15` | `0 4` |
| **Exp B** | `p1v2_expB_net_invvol_8h` | 在 A 基础上切反波动率加权 + 扩宽缓冲带 | `target_mode: net_funding`, 8H, `weighting: inv_vol`, `exit_k: 20` | `0 4` |
| **Exp C** | `p1v2_expC_net_24h` | 在 B 基础上把调仓与持有期降频到 24H | `freq_hours: 24`, `hold_hours: 24`, `embargo_hours: 48`, `net_funding`, `inv_vol`, `exit_k: 20` | `0 12` |
| **Exp D** | `p1v2_expD_net_24h_fguard` | 在 C 基础上开启空头极端负费率保护 | 同 C + `short_min_funding: -0.0005` | `0 12` |
| **Exp E** | `p1v2_expE_net_24h_ema` | 在 C 基础上开启信号 EMA 平滑 | 同 C + `score_ema_alpha: 0.5` | `0 12` |

> **注意**：`Exp C / D / E` 使用 `freq_hours: 24, hold_hours: 24`，此时 `splitter.embargo_hours` 必须设为 `48`（严格满足 `>= hold_hours` 且隔离相邻标签重叠），调仓相位取 `0`（00:00 UTC）与 `12`（12:00 UTC）互为半周期对照。

---

## 3. 横向消融对比报告（必须入库）

新增轻量汇总脚本 `scripts/compare_runs.py`，读取 `reports/` 下 `phase1_baseline_v1` 与 `p1v2_expA_*` ~ `p1v2_expE_*` 共 6 个实验的 `summary.json`，生成统一横向对比报告并写入：
- `reports/phase1_v2_ablation/comparison.md`
- `reports/phase1_v2_ablation/comparison.json`

`comparison.md` 必须包含一张主对比表（按实验 × 相位，或每个实验一行展示双相位均值/双值），字段涵盖：
- `run_id`、频率与关键改动摘要；
- `Net RankIC`、`Price RankIC`；
- 标的年化收益、扣资金费率后夏普、**扣 0.08% 成本后净年化 / 净夏普 / 最大回撤**；
- `0.05%` 成本档净夏普、盈亏平衡单边成本；
- 累计资金费率付息、累计摩擦成本、日均换手率；
- 双相位日收益相关系数、Gate 1 / Gate 2 / Gate 3 通过状态。

---

## 4. 测试要求与验收停机规则

1. **新增单元测试（必须全绿）**：
   - `target_mode="net_funding"` 的手工算术核对测试（验证 `net_fwd_ret = fwd_ret - funding_hold` 与秩归一化无误，且不影响账本计算）。
   - `score_ema_alpha` 的手工递推测试与**防泄露扰动测试**（篡改未来数据不改变当前及历史平滑分数与持仓权重）。
   - `short_min_funding` 的边界测试（验证极端负费率合约被挡在空头新开仓外，已持空头遵循 `exit_k`，且不发生未来数据泄露）。
   - `freq_hours=24, hold_hours=24, embargo_hours=48` 在 `offsets=[0, 12]` 下的端到端冒烟与防泄露测试。
2. **验收与停机规则**：
   - 沿用 `docs/PHASE1_SPEC.md` §5.2 三条硬门槛（Gate 1 测试全绿；Gate 2 OOS 净 RankIC ≥ 0.025 且五组分层单调；Gate 3 扣 0.08% 成本与资金费率后净夏普 ≥ 1.5、最大回撤 ≤ 20%、双相位正夏普且趋势一致）。
   - 无论 5 组实验中是否有实验达标，**跑完 5 组实验 + 生成横向对比报告后立即收工提交并向研发团队汇报**，不自行进入阶段二，也不自行追加第 6 组调参实验。
