# Phase 25 任务规格书 · 正交新支柱扩张（中市值 / 短周期 / Carry 扩容）与多支柱联合账户 `Q_v3`

- **文档状态**：研发团队正式预登记规格书（v1.0，2026-12-26）
- **前置合并**：先将已验收通过的 Phase 24（`feat/p24-joint-v2-and-cs-attn` @ `444f699`）合入 `main` 并推送 `origin/main`，再从最新 `main` 切出 `feat/p25-orthogonal-pillars-qv3`
- **数据红线（铁律）**：**绝对封存** `2026-06-01` 起全部数据（盲测集 `2026-06-01 ~ 2026-11-30` 与实盘前瞻封存区 `2026-12-01+` **一个字节不读**）。本阶段全部面板、训练与回放物理止于 **`2026-05-31 23:00 UTC`**。
- **锁定目录（0 改动红线）**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`src/indep_ai/models_mlp.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **工期与检查点设计**：按 **8 小时窗口** 精控工作量（纯 CPU 主线约 **5.0 小时**，若 Track 1 触发条件轻量 GPU 训练则总计约 **6.4 小时**，预留 1.5–3 小时缓冲）。**每完一轨立即提交并推送到 `origin/feat/p25-orthogonal-pillars-qv3`**，确保即使遇到 5 小时额度中断也能零损续跑。所有口径已在本文与 `phase25_matrix.yaml` 事前锁死，执行侧全程自治，无需停机等待确认。

---

## 0. 研发目标与反过拟合铁律

Phase 24 确立了新一代四支柱主力原型 **`Q_v2`（`p24_q_regd_10_net`）**（纯开发窗 `2023-12 ~ 2026-05`：`0.08%` 净夏普 `2.309`、`0.15%` `2.041`、触价 Maker `2.375`、年化收益 `42.68%`、日线最大回撤 `-11.73%`），同时也明确了两项边界结论：
1. 在 **Top-20 × 24H × 28 维** 这一条赛道上堆模型架构已触天花板（`N_eff` 停在 `2.72`）；
2. `Q_v2` 账本当前极度偏科（AI 单腿扛 `68%` 收益，`Carry` 现货利用率均值仅 `9.2%`、`OI_Rev` 平均杠杆仅 `2.5%`）。

**本轮不接受单纯降杠杆缩波动，也严禁针对 2024 年回撤局部打补丁或在 913 天窗口上反调规则符号。** 实现 **「更高收益 + 更低回撤」** 的唯一正道是遵循第一性原理，引入 **低相关的新独立支柱** 推外有效前沿：
- **Q1（Track 1 · 新截面赛道）**：与 Top-20 **零重叠** 的 **Rank 21–55 次主流中市值永续 AI**，在更严摩擦（`0.10% / 0.15%`）与流动性硬帽下能否跑出独立超额收益且相关性 `|ρ| ≤ 0.50`？能否把 DSR 全池 `N_eff` 推破 `2.78`？
- **Q2（Track 2 · 新时间尺度）**：Top-20 高流动性币池的 **8H / 4H 短周期 AI**（不降开仓成本门槛 `20 bps`），能否扛住高频换手成本并与 24H `REGIME_D` 保持低相关（`|ρ| ≤ 0.55`）？
- **Q3（Track 3 · 盘活闲置高夏普资产）**：将 `Carry` 按第一性原理做广度扩容（Top-30）与经济成本覆盖门槛（年化 `10%`），在 **2021–2023 与 2023–2026 两个独立历史周期（完整 5 年窗）** 能否双双稳定增效、不破回撤上限？
- **Q4（Track 4 · 多支柱联合统一账户 `Q_v3`）**：将过线的新支柱接入 `Q_v2`（共享 `2.2×` 保证金池、`all_perp_deleverage`、`internal_netting` 与触价 Maker），能否在纯开发窗上相对 `p24_q_regd_10_net` 实现 **收益上升且最大回撤下降 / 卡玛与夏普再创新高**？

**研发对 Phase 24 遗留小债的顺手处理（Step 0）**：
- 仅对 Phase 25 新产出的汇总/审计 JSON 统一写入相对仓库根路径，并让 `stage` 标签优先按运行名前缀（`p25_` → 阶段二十五）生成；**历史已入库汇总一律不回改**。

---

## 1. Track 1 · 新截面赛道：Rank 21–55 中市值永续 AI（21 折开发窗 `2021-03 ~ 2026-05`）

### 1.1 最小工程改造（全部默认关闭，零回归，不动锁定 `dataset.py`）
现有 `outputs/p13a_dev_panels/panel` 与 `outputs/p23_dev_batch2_panel/per_symbol_1h.parquet` 已完整覆盖全部 `667` 个永续合约（`2020-01-01 ~ 2026-05-31`），**无需重新导出面板**。

1. **名次切片开关（`src/indep_ai/universe.py`）**：
   - `UniverseParams` 新增默认字段 `rank_min: int = 1`（合法性：`1 <= rank_min <= top_n`；`rank_min > 1` 时不允许同时开启 `train_top_n` / `train_tier_weights`）。
   - `monthly_cross_section` 筛池条件改为 `(adv_rank >= params.rank_min) & (adv_rank <= params.top_n)`（`pool_rank` 仍记真实 `adv_rank`）；`pool_shortfall` 的目标席位数为 `params.top_n - params.rank_min + 1`。`rank_min == 1` 时与 Phase 9–24 逐位相同。
   - `pipeline.py` 的 `universe` 解析白名单追加 `"rank_min"`（仅在配置声明且 `> 1` 时写入快照，缺省不出现）。
2. **中市值流动性参与度硬帽（`src/indep_ai/backtester.py`，默认关闭）**：
   - `TradingRules` 新增两个默认关闭字段（**严禁破坏既有测试锁定的旧字段相对位置——放在最新 Phase 23 字段之前的新段落或已验证不触发字段序锁的位置，并用全套既有单测核验**）：
     - `max_adv_participation: float | None = None`（单币目标名义占该币当月因果 30 日 ADV 的上限比例，如 `0.002` = `0.2%`）；
     - `reference_capital_usd: float = 100_000.0`（换算名义金额用的参考组合资金，仅在 `max_adv_participation` 开启时生效）。
   - 生效方式：在决策点对每个在池合约 $j$，其有效单币权重上限收紧为 $\min\left(\text{max\_single\_weight},\; \frac{\text{max\_adv\_participation} \times \text{ADV}_j}{\text{reference\_capital\_usd}}\right)$（只压缩新开/加仓上限，不拦截退池/平仓）。当 `max_adv_participation is None`（默认）时跳过，逐位零影响。
3. **中市值币池锁定参数（零搜参）**：
   - `min_list_bars: 4320`（满 180 天，杜绝次新妖币）、`adv_window_bars: 720`、`min_adv_usd: 10_000_000`（日均成交额 ≥ \$1,000 万）、`rank_min: 21`、`top_n: 55`（至多 35 币，**与 Top-20 交集严格为 0**）、`max_missing_ratio: 0.05`、同 20 个稳定币剔除表。

### 1.2 Step 1.0 · 只读中市值币池覆盖预检（训练前先跑，~1 分钟）
输出 `reports/indep_ai/phase25_midcap/midcap_universe_audit.{md,json}`：
- 63 个自然月（`2021-03 ~ 2026-05`）逐月入池数（中位/最小/最大）、与 Top-20 月度池的交集大小（**强断言每月交集 = 0**）、入池币 30 日 ADV 分位（P10/P50/P90）、1H 缺线率。
- **冷启动防线**：若某早期月份（如 `2021-03 ~ 2021-06`）Rank 21–55 合格币数 `< 5`，如实记录并按既有 `MIN_CS_MEMBERS = 2` 自然处理，**禁止放宽 `min_list_bars` 或 `min_adv_usd`**。

### 1.3 预登记实验（全部 `strict_v2`、21 折、9 种子、锁定 LightGBM 超参、`db03`、统一 P0 基线、`execution_watch: true`、`max_adv_participation: 0.002`）

| 代号 / 运行 ID | 模型与特征 | 路径 / Regime | 预计耗时 |
|---|---|---|---:|
| `p25_mid_lgbm_28` | LGBM，28 维基础 | A / off | ~10m CPU |
| `p25_mid_lgbm_pm` | LGBM，36 维（+Pack P + Pack M） | A / off | ~10m CPU |
| `p25_mid_28_d` | 零重训复用 `p25_mid_lgbm_28` | D (`0.5×`) / off | ~1m CPU |
| `p25_mid_28_reg_d` | 零重训复用 `p25_mid_lgbm_28` | D (`0.5×`) / `R0_DEF` | ~1m CPU |
| `p25_mid_pm_d` | 零重训复用 `p25_mid_lgbm_pm` | D (`0.5×`) / off | ~1m CPU |
| `p25_mid_pm_reg_d` | 零重训复用 `p25_mid_lgbm_pm` | D (`0.5×`) / `R0_DEF` | ~1m CPU |
| `p25_mid_best_k1000_u5/u10` | Track 1 LGBM 最佳格的 `1,000 U` 5U/10U 离散格 | 同最佳格 | ~2m CPU |

### 1.4 独立过线判据与条件 GPU 异构补强（`K_MID`）
记 `Mid_LGBM_best` 为上述 6 格（2 场 A 路径 + 4 个 D/Regime 格）中 **`0.10%` 滑点档跨组中位净夏普最高者**（中市值特意用 **`0.10%` 档** 而不是 `0.08%` 档作为主裁判，更保守抗滑点！）：
- **过线条件（5 条全满足）**：
  1. `0.10%` 滑点档跨组中位净夏普 **≥ `1.10`**；
  2. `0.15%` 压力档跨组中位净夏普 **≥ `0.85`**；
  3. 近 10 折（`2023-12 ~ 2026-05`）`0.10%` 档净夏普 **≥ `0.80`**；
  4. 年化单边换手 **≤ `90×`** 且 `1,000 U`（`u5`）相对连续数量回撤 **≤ `0.10`**；
  5. 与 Top-20 `REGIME_D` 在 21 折全窗上的基准档日收益相关性跨组中位 **`|ρ| ≤ 0.50`**。
- **条件触发（仅当 `Mid_LGBM_best` 过线时才跑，否则零 GPU 浪费）**：
  - 跑 1 场轻量单时点（`utc00`）成本感知 MLP **`p25_mid_mlp_28`**（Rank 21–55，28 维，沿用 `M0` 骨架 `96→64` + `strict_v2` + `--workers 3` + Phase 24 Track 0 提速，预计 **60–75 分钟 GPU**；若前 2 折推算总墙钟超过 2.5 小时则止损停机并保留 `Mid_LGBM_best` 进 Track 4）；
  - 跑零重训截面 Z-score 融合 **`p25_mid_blend_28`**（`p25_mid_lgbm_28 + p25_mid_mlp_28`）与 **`p25_mid_blend_reg_d`**（+ D 路径 + `R0_DEF`）；
  - 进入 Track 4 联合账户的最终中市值代表 `Track1_best` 取 `{Mid_LGBM_best, p25_mid_blend_28, p25_mid_blend_reg_d}` 中 `0.10%` 档中位净夏普最高且种子极差 ≤ `0.30` 者（若融合均未优于 `Mid_LGBM_best` 则直接用 `Mid_LGBM_best`）。

---

## 2. Track 2 · 新时间尺度：8H / 4H 短周期高流动性 AI（Top-20，21 折开发窗，纯 CPU）

### 2.1 零魔改复用现有底座（不动锁定 `dataset.py`）
- `src/indep_ai/dataset.py` 已原生支持 `window.hold_hours: 8` / `4`（与 `strict_v2` 按实际标签跨度切分无缝配合），`backtester.py` 已原生支持 `trading.decision_hours: 8` / `4`。
- **严格防高频自杀纪律**：
  - 保持 **完全相同的开仓/平仓成本门槛**（`entry_thresh: 0.0020` = 20 bps，`exit_thresh: 0.0004` = 4 bps，`rebalance_deadband: 0.03`，`deadband_post_scale: true`，`order_review_conservative: true`，`funding_filter_24h_cap: 0.0008`），**禁止调低开仓门槛去迎合短周期小波动**——只有高置信度 8H/4H 信号跨过 20 bps 成本才交易！
  - `folds.purge_hours` 保持 `24`（不小于 `hold_hours`，更严更安全）。
  - 注意 `6 相位敏感性` 在 `decision_hours = 8` 时按 3 个独立 8H 相位（`{0,8,16}` / `{4,12,20}` 两组或按 4H 步长 2 组）记；若 `backtester.py` 既有的 6 相位重放要求 `decision_hours == 24`，则对 `decision_hours < 24` 跳过 24H-only 相位表并如实标注 `phases = "not_applicable (decision_hours < 24)"`，绝不强改 24H 相位逻辑！

### 2.2 预登记实验（全部纯 CPU ~8–12 分钟/场）

| 运行 ID | 币池 / 周期 | 模型与特征 | 路径 / Regime | 预计耗时 |
|---|---|---|---|---:|
| `p25_h8_lgbm_28` | Top-20 / `hold_hours: 8`, `decision_hours: 8` | LGBM，28 维 | A / off | ~10m CPU |
| `p25_h8_lgbm_pm` | Top-20 / `hold_hours: 8`, `decision_hours: 8` | LGBM，36 维（+P+M） | A / off | ~10m CPU |
| `p25_h4_lgbm_pm` | Top-20 / `hold_hours: 4`, `decision_hours: 4` | LGBM，36 维（+P+M） | A / off | ~12m CPU |
| `p25_short_best_d` | 复用上述 0.08% 夏普最高者 | 同上 | D (`0.5×`) / off | ~2m CPU |
| `p25_short_best_reg_d` | 复用上述 0.08% 夏普最高者 | 同上 | D (`0.5×`) / `R0_DEF` | ~2m CPU |

### 2.3 独立过线判据（`K_SHORT`，严防高频手续费陷阱）
记 `Track2_best` 为上述 5 场/格中 `0.08%` 档跨组中位净夏普最高者。**全部 5 条满足才进入 Track 4 联合账户**：
1. `0.08%` Taker 档跨组中位净夏普 **≥ `1.10`**；
2. `0.15%` 压力档跨组中位净夏普 **≥ `0.75`**；
3. 近 10 折（`2023-12 ~ 2026-05`）`0.08%` 档净夏普 **≥ `0.80`**；
4. 年化单边换手 **≤ `150×`**；
5. 与 Top-20 24H `REGIME_D` 的日收益相关性跨组中位 **`|ρ| ≤ 0.55`**。

---

## 3. Track 3 · 盘活闲置高夏普资产：Carry 扩容跨 5 年双时代验真（纯 CPU，~30 分钟）

### 3.1 导出 5 年纯开发窗 Carry 面板（零新下载，严守封存红线）
- 通过唯一适配器 `src/joint/data_ext_adapter.py` 从本地 `data_ext/` 只读导出 **`outputs/p25_dev_carry_5y_panels`**（物理窗 **`2020-07-01 00:00 ~ 2026-05-31 23:00 UTC`**，强断言 `max(timestamp) < 2026-06-01`，审计落盘 `reports/joint/phase25_dev_panels/carry_5y_adapter_audit.json`）。
- 导出口径与 `p23_dev_t3_panels` 逐项相同（含 `reuse_break` 断层改名与 `volume > 0` 僵尸行剔除）。

### 3.2 预登记实验（完整 5 年窗 `2021-03-01 ~ 2026-05-31`，基于既有 `src/carry/` 引擎零魔改）

| 运行 ID | 币池参数（`carry.universe`） | 规则与配额（`carry.rules`） | 金融含义 |
|---|---|---|---|
| `p25_carry_base_5y` | `top_n: 15`, `min_perp: 50M`, `min_spot: 20M` | `entry_7d/3d: 0.15`, `exit_7d: 0.05`, `max_pos: 5`, `pair_w: 0.09`, `max_spot: 0.45` | 现役 `T3_ASVOL` 原配 Carry 参照 |
| `p25_carry_wide_5y` | `top_n: 30`, `min_perp: 20M`, `min_spot: 10M` | `entry_7d/3d: 0.15`, `exit_7d: 0.05`, `max_pos: 8`, `pair_w: 0.075`, `max_spot: 0.60` | 纯广度与配额扩容（不动利率门槛） |
| `p25_carry_econ_5y` | `top_n: 30`, `min_perp: 20M`, `min_spot: 10M` | `entry_7d/3d: 0.10`, `exit_7d: 0.03`, `max_pos: 8`, `pair_w: 0.075`, `max_spot: 0.60` | 广度扩容 + 第一性原理成本回本门槛（13 天回本） |

- 每场必须独立拆报三段指标：**完整 5 年（`2021-03 ~ 2026-05`）**、**早期牛熊段（`2021-03 ~ 2023-11`，1,005 天）**、**近期开发段（`2023-12 ~ 2026-05`，913 天）**，含净夏普、年化收益、累计净收益、最大回撤、平均现货利用率、最低保证金率与紧急基差/停牌退出次数。

### 3.3 双时代过线判据（`K_CARRY`，严防近段过拟合）
相对 `p25_carry_base_5y`，候选必须 **同时满足全部 5 条** 才算过线（两者都过时取 5 年累计净收益更高者为 `Track3_best`）：
1. **早期段（`2021-03 ~ 2023-11`）** 累计净收益 **严格高于** `p25_carry_base_5y`；
2. **近期段（`2023-12 ~ 2026-05`）** 累计净收益 **严格高于** `p25_carry_base_5y`；
3. 5 年全期累计净收益提升 **≥ +3.0 pct**（即绝对值至少多赚 3 个百分点）；
4. 5 年单支柱日线最大回撤 **≤ 3.0%** 且 5 年全期净夏普 **≥ 3.0**；
5. 最低保证金率 **≥ 40%** 且无异常基差爆仓（0.15% 压力档全期净收益亦高于 `p25_carry_base_5y`）。

---

## 4. Track 4 · 多支柱联合统一账户 `Q_v3`（纯开发窗 `2023-12-01 ~ 2026-05-31`，纯 CPU）

### 4.1 最小外科扩容 `src/joint/quad_pillar.py` + `quad_pipeline.py`（默认关闭，零回归）
- 新增默认关闭的顶层可选配置段 `extra_ai_legs: []`（缺省为空列表 = 与 Phase 24 `QuadAccount` 逐位完全相同！）：
  - 允许在原有主 AI 腿（`ai:`）之外，挂载 1 至 2 条额外的独立 `AiLeg` 实例（如 `midcap_ai` / `short_ai`），每条腿拥有自己的 `name`、`reuse_preds`、`universe`、`trading` 预算与可选 `RegimeScale`；
  - **共享同一资金与风险池**：所有永续腿（`CTA + Carry_perp + OI_Rev + 主 AI + 全部 extra_ai_legs`）共同服从 `2.2 × Futures_Equity` 总永续名义硬上限、同一 `all_perp_deleverage` 盘后保证金警戒（触发时全部永续腿等比降到 `2.0×`）、同一 `internal_netting` 跨腿轧差与同一 `bar_touch_fallback` 触价 Maker 模型；
  - 决策点与开盘撮合顺序确定性固定：`CTA → Carry → OI_Rev → ai（主 AI） → extra_ai_legs（按配置声明顺序）`；
  - 账户级恒等式锁死：`Total_Equity_end - Initial_Equity == sum(all_pillar_net_pnl) + sum(netting_fee_rebate)` 误差 `≤ 1e-13`，账本与汇总逐条披露每条额外 AI 腿的独立净损益、归因夏普、年化换手、最高盯市杠杆与两两相关性矩阵。
- **并发内存红线（吸取 Phase 24 事故 1 教训）**：联合运行在建世界阶段 **至多 2 个进程并发**（或串行跑，每场仅 5–8 分钟），严防 64 GB 物理内存 OOM。

### 4.2 条件触发实验矩阵（仅将过线支柱接入 `Q_v3`，严禁强塞未过线策略！）
统一基线对照：**复用已入库的 `p24_q_regd_10_net`**（`Q_v2`，`0.08%` `2.309`，`0.15%` `2.041`，年化 `42.68%`，MDD `-11.73%`）与 `p24_q_base_a3`（`1.752`），**无需重跑旧基线**。

| 运行 ID | 触发条件 | 配置构成（全带 `all_perp_deleverage` + `internal_netting: true`） |
|---|---|---|
| `p25_q3_carry_v2` | Track 3 过线 | `Q_v2` 仅把 `Carry` 替换为 `Track3_best`（单独验证 Carry 扩容的组合净增量） |
| `p25_q3_midcap` | Track 1 过线 | `Q_v2` 挂载第 5 支柱 `midcap_ai = Track1_best`（风险预算 **`0.60×`**，含 `max_adv_participation: 0.002`） |
| `p25_q3_short` | Track 2 过线 | `Q_v2` 挂载额外支柱 `short_ai = Track2_best`（风险预算 **`0.50×`**） |
| `p25_q3_full` | 至少 2 轨过线 | `Q_v2` + 全部过线支柱合体（`Carry_V2` / `midcap_ai 0.60×` / `short_ai 0.50×`） |
| `p25_q3_full_mk` | 上述最高夏普的 `Q_v3` 场存在 | 对胜出 `Q_v3` 场叠加 `maker_fill_model: bar_touch_fallback` 做真实触价 Maker 核验 |

- *若极端情况下 Track 1 / 2 / 3 全部证伪*：Track 4 零运行、记录「全部新支柱独立证伪、不拼凑 `Q_v3`」，照常产出完整对比报告与 Gate 1 v4 收口。

### 4.3 `Q_v3` 晋级新主力原型门禁（相对 `p24_q_regd_10_net`，纯开发窗、不触发盲测）
必须 **同时满足全部 5 条** 才记为超越 `Q_v2` 的新主力候选：
1. `0.08%` 基准档跨组中位净夏普 **严格高于 `2.309`** 且年化收益 **≥ `42.68%`**（真正做到不降收益！）；
2. 日线最大回撤 **严于（浅于）`p24_q_regd_10_net` 的 `-11.73%`**（或卡玛比率提升 **≥ +0.30** 且 MDD ≤ `12.0%`）；
3. `0.15%` 压力档净夏普 **≥ `2.05`** 且真实触价 Maker 净夏普 **≥ `2.38`**；
4. 全部集成组最低保证金率 **≥ `35%`** 且盘后降杠杆触发次数未翻倍（≤ `6` 次）；
5. Gate 1 v4 干净检出 0 fail / 0 error / 0 skip + 封存零越界。

---

## 5. 对比报告、测试锁同步与一次性 Gate 1 v4 纪律

1. **横向对比入口（`scripts/compare_phase25.py` → `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`）**：
   - 首页直答 **Q1 ~ Q4**；
   - 完整披露 Track 1 中市值（含 `0.08% / 0.10% / 0.15%`、与 Top-20 相关性、1,000 U 离散、若触发则含 MLP 融合）、Track 2 短周期（换手与相关性）、Track 3 5 年 Carry 双时代拆分、Track 4 `Q_v3` 逐支柱归因 + 相对 `p24_q_regd_10_net` 的 10 天循环区块 10,000 次配对 Bootstrap（种子 `20261215`，90% 区间）、以及最新 DSR 池 `N_eff`（核验是否突破 `2.78`）。
2. **必同步的既有测试锁（提前防踩坑）**：
   - `src/indep_ai/dsr.py`：`PHASES` 追加 `("p25_", "阶段二十五")`（同步既有末位断言测试）；
   - `tests/test_phase12a_quad_and_tcn.py`：同步 `JOINT_MODULES` 与 `P25_JOINT_CONFIGS`（不放松任何 AST 双向隔离锁）；
   - `tests/test_phase16_cost_training.py`：若触发 `p25_mid_mlp_28`，同步追加 `p25_` 前缀登记；
   - `tests/test_phase25_compare.py` 的入库复现用例务必申请 `production_rule_sources` 夹具；
   - **严禁在 `src/indep_ai/`、`src/portfolio/`、`src/carry/` 任何文件（含 docstring/注释）中出现 `src.joint` 或 `src.data_ext` 字面量**。
3. **一次性 Gate 1 v4**：
   - 先提交全部 `src/`、`tests/`、`configs/`（含全部 `configs/*/README.md` 配置索引），再在 **游离 HEAD 干净检出**（规避 linked worktree 下 `test_git_commit_is_read_from_dot_git` 环境限制）上跑 **1 次** Gate 1 v4（`outputs/_gate1/p25.json`），用该记录生成正式 `comparison.{md,json}`，随后跑全量档测试、补记 `docs/PHASE25_REGISTER.md` / `AGENTS.md` / `PROGRESS.md` 并推送。
