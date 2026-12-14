# Phase 12-A 规格书：统一账户四支柱联合回放（`T3_ASVOL + A3`）与 `R_N2` 零重训修复（v1.0）

- **基准提交（Locked Base）**：`a48f81ad5f40aff4a23cc216ecde92bca8d03cb8`（Phase 11 已验收：`966 passed`，`A1/A2/A3` 首次通过 7 项 AI 有效基线，`T3_ASVOL` 通过 P0 审计）
- **研究窗口（统一标记为「历史研究对照窗」）**：`2023-12-01 00:00 UTC ~ 2026-11-30 23:00 UTC`（1,096 天，26,304 小时；真实前向样本外验证留待 `2026-12+` 以及数据 Agent 的 `2020~2022` 早期历史盲测）
- **数据与算力边界**：预算 `0 元`，**零新下载、零 GPU 重训**；全部实验在 CPU 上运行（预计总计约 15~25 分钟）
- **核心原则**：事前锁定全部权重、阈值、开关与失败条件；每场正式实验只跑一次并收口；严禁事后调参或按历史最优子集改写主问题。

---

## 0. 工程红线与 AST 架构边界

1. **锁定区零改动**：`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py` 以及全部 Phase 4~11 的历史配置、代码逻辑与已入库报告均不得修改。
2. **严格遵守既有五分支 AST 隔离（不改 `tests/test_phase9_indep_ai.py` 的 `FIVE_BRANCH_RULES`）**：
   - `src/portfolio/` 依然**不得导入 `src/indep_ai/`**，`src/indep_ai/` 依然**不得导入 `src/portfolio/` 或任何规则分支**；
   - 本阶段新建独立顶层编排包 **`src/joint/`**（联合统一账户层），仅 `src/joint/` 可同时调用 `src/portfolio/`（规则三支柱）与 `src/indep_ai/`（只读复用已落盘的 `A3` 样本外预测与交易状态机）；
   - 新增 AST 隔离测试断言：五个既有分支与 `src/portfolio/` 均**不得反向导入 `src/joint/`**。
3. **新增开关默认关闭**：`src/indep_ai/backtester.py` 新增的 `cs_zscore` 映射模式默认关闭，全关时对 Phase 9 / 10 / 11 保持逐字节零回归；`src/joint/` 在 `ai.enabled: false` 时必须逐小时复现 `T3_ASVOL`（权益最大偏差 `0.00e+00`）。

---

## 1. 任务一（P0 · 核心主线）：统一账户四支柱联合回放（`T3_ASVOL + A3`）

### 1.1 研究目标
Phase 11 只读 50/50 等波动拼合显示 `T3_ASVOL`（夏普 `1.26`、回撤 `-13.26%`）与 `A3`（夏普 `0.99`、回撤 `-10.64%`、日收益相关系数 `-0.021`）具有显著互补潜力（只读拼合夏普 `1.41`、回撤 `-5.36%`）。本任务构建**真实共享现金与保证金池、逐小时推进、保守独立计费、含腿间保证金硬约束**的四支柱统一账户回放，正式检验双线联合在历史研究对照窗内能否跨过 **Gate 3（0.08% 基准档净夏普 `≥ 1.50` 且日线 MDD `≤ 20%`）**。

### 1.2 统一账户资产负债表与逐小时执行顺序
沿用 `src/portfolio/tri_pillar.py` 的共享资金池结构并扩展第 4 条独立永续腿（`AI`）：

- **账户权益定义**：
  - `Total_Equity = USDT_Cash + Spot_Market_Value + Perp_UPnL(CTA) + Perp_UPnL(Carry) + Perp_UPnL(OI_Rev) + Perp_UPnL(AI)`
  - `Futures_Equity = USDT_Cash + Perp_UPnL(CTA + Carry + OI_Rev + AI)`
- **保守独立计费（严禁跨腿对冲省费）**：四个子账本各自全额收取手续费与结算真实资金费，即使 CTA / OI_Rev 与 AI 在同一小时对同一币种持相反方向也不做撮合抵消。
- **同小时推进顺序**：
  1. `open` 时刻撮合排队订单：**先平仓/减仓，再开仓/加仓**；
  2. 若上一小时盘后 `Futures_Equity / Perp_Gross_Notional < 30%`，本小时 `open` 先按原规则把 Carry 全部配对减半回笼 USDT（保证金警戒只动 Carry，不动 CTA / OI_Rev / AI）；
  3. 结算小时盘尾按各腿原规则结算真实资金费，并记录逐小时账本与四腿归因；
  4. 决策点排队顺序：**`CTA (4H) → Carry (8H) → OI_Rev (4H) → AI (每日 00:00 UTC)`**。
- **共享 `2.2 × Futures_Equity` 永续名义硬约束**：
  - 账户全部 4 条永续腿的总名义（已持仓 + 仍在排队的开仓指令）不得超过 `2.2 × Futures_Equity`（按成交后预留开仓费的权益口径）；
  - 当 AI 腿在 `00:00 UTC` 产生新开仓/加仓指令导致总永续名义超过 `2.2 × Futures_Equity` 时，**按比例等比缩减 AI 当次新开仓/加仓名义**（平仓/减仓与缺线强平永不拦截；绝不强平 Carry）。统计并报告触及 `2.2×` 上限的小时数与被缩减名义总量。
- **各腿波动率定仓口径（事前锁定，零混用）**：
  - `T3_ASVOL` 三腿完全沿用 `configs/portfolio/p9_ctrl_t3_acct_svol.yaml`（`s_vol_source: account`，读取四支柱统一账户的总权益日收益序列计算 CTA 与 OI_Rev 的 `s_vol`）；
  - `AI` 腿按自身独立归因日收益（`r_ai,d = AI当日损益 / 前一日收盘账户总权益`）计算 `s_vol_ai = clip(ai_target_vol_ann / sigma_20d, 0.25, 1.00)`，避免 CTA 高波动误伤 AI 定仓。

### 1.3 锁定的两组风险预算配置（每组跑全 `A3` 三个集成组 `g1 / g2 / g3`，报中位数 `[min, max]`）

`A3` 预测直接复用已入库校验通过的本地预测源（`outputs/p10_ai_r_b2_lgbm` + `outputs/p11_ai_rb2_seeds_ext`），严格执行 6 段签名校验与主键一致断言，沿用 `A3` 全部规则（`cs_demean`、`mtm`、`net_exposure_cap: 0.20`、`funding_filter_24h_cap: 0.0008`、`decision_hours: 24`）。

| 编号 | `run_id` | 规则三支柱 (`T3_ASVOL`) | `AI (A3)` 风险预算配置 | 设计目的 |
| :--- | :--- | :--- | :--- | :--- |
| `Q0`（零回归自检） | `p12a_quad_q0_rule_only` | `1.0×` 原锁定配置 | `ai.enabled: false` | 断言逐小时净值与 `T3_ASVOL` 最大偏差 `0.00e+00` |
| `Q1`（匹配波动叠加） | `p12a_quad_q1_ai06` | `1.0×` 原锁定配置 | `0.60×`（`target_vol_ann: 0.09`, `max_gross_leverage: 0.60`, `max_single_weight: 0.09`, `net_exposure_cap: 0.12`） | 在与 `T3_ASVOL` 相近的 ~14~15% 年化波动下，不稀释规则年化、不挤爆 `2.2×` 上限 |
| `Q2`（等权重 1:1 叠加） | `p12a_quad_q2_ai10` | `1.0×` 原锁定配置 | `1.00×`（`target_vol_ann: 0.15`, `max_gross_leverage: 1.00`, `max_single_weight: 0.15`, `net_exposure_cap: 0.20`） | 检验满额 1:1 叠加的收益上限、`2.2×` 挤压频率与回撤代价 |

> 每组均执行完整 **5 档成本独立重放**（永续单边 `0.05% / 0.08% / 0.10% / 0.15%` + Maker 档，现货与 Maker 特例沿用 `T3_ASVOL` 原配置，AI 资金费过滤阈值 `0.0008` 跨档不变）。

### 1.4 稳健性与压力诊断（只读，不改正式账本）
1. **配对 Bootstrap 检验**：`Q1 - T3_ASVOL`、`Q2 - T3_ASVOL` 在 `0.08%` 与 `0.10%` 档的 10 天循环区块重采样（`B = 1000`，种子 `42`，90% 置信区间）。
2. **双冲击联合压力测试（基准档，完整重放）**：
   - 单独屏蔽 `2026-08-19 ~ 2026-08-22` 四天 AI 腿强制空仓后的 `Q1 / Q2` 净夏普与回撤；
   - 单独屏蔽 `T3_ASVOL` 自身前 2 大 OI 事件后的 `Q1 / Q2` 净夏普与回撤；
   - **同时屏蔽上述两者**（AI 失去最强 4 天 + 规则失去最强 2 次 OI 冲击）后的最极端压力净夏普与回撤。
3. **四支柱逐年净值倍数与各腿 PnL 贡献拆解**：明确列示 `CTA / Carry / OI_Rev / AI` 四腿各自的价格损益、资金费、手续费、期末浮动与总贡献，以及账户最低保证金率、最高永续名义杠杆与 `2.2×` 触限次数。

---

## 2. 任务二（P1 · 快速 CPU 归因）：`R_N2`（100k TCN，RankIC `0.0910`）零重训复活检验

Phase 11 诊断 #2 证明 `R_N2` 拥有全库最高 RankIC（`0.0910`）却仅 `11.6%` 信号跨过固定 `±0.20%` 死区、日均杠杆仅 `23.5%`，且未加 `8 bps` 资金费过滤（资金费倒贴 `-8.86%` 为手续费两倍）。本任务**不重训任何模型**，直接通过 `--reuse-preds outputs/p10_ai_r_n2_tcn100k`（严格校验 6 段签名）在 CPU 上跑两组受控实验（各 3 种子 `[42, 1024, 2026]`）：

### 2.1 实验矩阵

| 编号 | `run_id` | 预测源（零重训） | 映射模式 | 资金费过滤 | 归因比较 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `N2_F` | `p12a_ai_n2_fund` | 复用 `p10_ai_r_n2_tcn100k` | 原 `cs_demean`（`±20 bps`） | 开（`0.0008`） | `N2_F - R_N2`：单独验证资金费过滤对 TCN 是否同样立竿见影 |
| `N2_ZF` | `p12a_ai_n2_zscore_fund` | 复用 `p10_ai_r_n2_tcn100k` | 新增 `cs_zscore`（`±1.0σ / ±0.25σ`） | 开（`0.0008`） | `N2_ZF - N2_F`：解除固定 `±20 bps` 幅值死区能否释放 TCN 0.0910 RankIC |

### 2.2 新增默认关闭开关：`trading.signal_mode: cs_zscore` 锁定口径
在 `src/indep_ai/backtester.py` 中扩展 `SIGNAL_MODES` 支持 `cs_zscore`（默认仍为 `raw`，不影响既有 `raw / cs_demean`）：
- 在决策时点 `t` 的币池有效预测集合 $V_t$（要求 $|V_t| \ge 4$ 且样本标准差 $\sigma_t > 10^{-8}$，否则当日不发新信号、已有持仓维持不变）上计算横截面 Z-score：
  $$z_{t,s} = \frac{\hat{y}_{t,s} - \bar{y}_t}{\sigma_t}$$
- **锁定滞后死区门槛**（通过 `trading.entry_thresh` 与 `trading.exit_thresh` 直接复用或新增明确配置键 `entry_thresh: 1.0`、`exit_thresh: 0.25`，测试锁定，零搜参）：
  - `|z| > 1.0` 开仓/反手（对应截面前后约 ~16%，即 Top-20 中约 3 多 3 空）；
  - `|z| < 0.25` 平仓离场（保持滞后防抖）。
- 其余全部交易规则（`weight_state_mode: mtm`、`rebalance_deadband: 0.03`、`target_vol_ann: 0.15`、`n_eff: 6.0`、`max_single_weight: 0.15`、`max_gross_leverage: 1.00`、`net_exposure_cap: 0.20`、`portfolio_vol_target_ann: 0.15`、`funding_filter_24h_cap: 0.0008`）与 `A2 / R_N2` 完全一致。

### 2.3 验收与跨模型相关性检查
- 按既有 **7 项 AI 有效基线** 对 `N2_F`、`N2_ZF` 独立评分（含 6 相位均值/极值、`2026-08-19 ~ 22` 附录重放、配对 Bootstrap）；
- 额外输出 **`N2_F / N2_ZF` 与 `A3` 及 `T3_ASVOL` 的日收益相关系数矩阵**，判断复活后的 TCN 是 `A3` 的重复品，还是能与树模型互补的第二条 AI 腿。

---

## 3. Gate 1 工程测试与验收标准

1. **统一账户四支柱单测（`tests/test_phase12a_quad_and_tcn.py`）**：
   - `ai.enabled: false` 与 `T3_ASVOL` 逐小时权益最大误差 `0.00e+00`；
   - 逐小时资产负债表恒等式误差 `< 1e-12`，四腿 PnL 加总严格等于账户总 PnL；
   - 保守独立计费验证（CTA 与 AI 同币反向开仓时两边全额扣费，不做撮合抵消）；
   - `2.2 × Futures_Equity` 硬约束触发时仅按比例缩减 AI 新开仓、绝不强平 Carry、平仓不被拦截；
   - 未来数据扰动防泄漏（扰动 `t` 及之后行情，验证 `t` 及之前四腿仓位与权益误差为 `0`）。
2. **`cs_zscore` 单测**：
   - 截面均值 `0`、标准差 `1` 与 `|V_t| < 4` / `std <= 1e-8` 退化处理；
   - `|z| > 1.0` 开仓、`0.25 <= |z| <= 1.0` 维持、`|z| < 0.25` 平仓真值表；
   - 严格因果性（仅用当前决策时点 `t` 的预测截面）。
3. **AST 隔离与零回归**：
   - `tests/test_phase9_indep_ai.py` 的 `FIVE_BRANCH_RULES` 保持原样通过；
   - 断言五个分支与 `src/portfolio/` 均不导入 `src/joint/`；
   - 全量 `uv run pytest -q` 全绿、`uvx ruff check --select F,E9,B` 活跃代码零告警。
4. **交付路径**：
   - `reports/joint/phase12a_quad_and_tcn/comparison.md` 与 `comparison.json`
   - 各场单场汇总：`reports/joint/p12a_quad_q1_ai06/`、`reports/joint/p12a_quad_q2_ai10/`、`reports/indep_ai/p12a_ai_n2_fund/`、`reports/indep_ai/p12a_ai_n2_zscore_fund/`
   - 大文件明细（逐小时账本、成交明细）统一留存在 `outputs/` 不入库。
