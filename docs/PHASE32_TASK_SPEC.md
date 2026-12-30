# Phase 32 任务规格书：纯架构突破旗舰轮（多批分时与暴跌防线 × 多空解耦与挤空风控 × 原始序列 TCN 第三家族）

- **版本**：`v1.1-15h-arch-breakthrough`（已融合研发复核与外部方法学建议的全部 6 项核心升级）
- **日期**：2026-12-29
- **研究纲领**：严格遵循 [`docs/RESEARCH_CHARTER_V3.md`](docs/RESEARCH_CHARTER_V3.md)（架构合理性优先、零新增外部数据、永久封顶 Batch 3、永久终止向 28 维表格拼单列、单层单变量消融、物理诊断与全 6 时点一票否决）
- **研发侧**：Antigravity（只读审计 / 架构设计 / 正式裁定）
- **执行侧**：GLM（本地 AMD 6800H 8C/16T + 64 GB RAM + RTX 3060 6 GB，独占本地代码编辑、训练与全量回测）
- **分支策略**：Step 0 先以 `--no-ff` 将已验收的 `origin/feat/p31b-fast-fit-and-attrib-verify`（tip `e1779ee`，代码冻结 `3ae0211`）合入 `main`，再从新 `main` 切出 `feat/p32-arch-asym-seq-tranche`；收工后推送分支待研发团队验收（**本轮不自行把 `feat/p32-*` 合入 `main`**）
- **时间预算**：**15.0 小时硬上限**（计划 wall-clock `~13.5h`；启用已验收的 `TRADING_FAST_FIT=1`；Track 3 内置事前登记的 2-epoch 3-fold 计时保护门）
- **不可逾越的红线**：
  - 盲测集（`2026-06-01 00:00:00 UTC` 起）与前瞻封存区（`2026-12-01 00:00:00 UTC` 起）**100% 绝对封存，零字节读取**；所有 Phase 32 产出 JSON 断言右边界 `≤ 2026-05-31`；不读取模拟盘账本；
  - **严禁新增任何外部数据源（Batch 4 永久关闭）**；**严禁向 28 维表格特征手工拼接新列**；
  - **严禁修改任何历史锁定测试或既有默认关闭开关的默认行为**；全部新开关默认关闭（全关时 Phase 9 ~ 31B 已入库结果与折缓存指纹逐字节复现）；
  - 每场正式实验只跑一次、**零调参**；探索性诊断与确认性实验严格分离。

---

## 0. 研发团队对 Phase 31B 的正式验收裁定与 Phase 32 立项逻辑

### 0.1 对 Phase 31B（`e1779ee` / `3ae0211`）的正式书面裁定（须原样记入 `docs/PHASE32_REGISTER.md`）

1. **工程线（`TRADING_FAST_FIT=1`）正式验收通过并获准用于 Phase 32+**：
   - 真机 RTX 3060 3-worker AB/BA 4 对配对中位加权提速：**MLP `1.695×`**（折 20 `81.7s → 43.2s`）、**FiLM `1.646×`**（折 20 `84.3s → 47.6s`），远超 `1.50×` 挑战线，显存零增加（`121 / 271 MB`），72/72 项逐字节完全一致（`ALL IDENTICAL`）。
   - **裁定**：代码默认值保持 `TRADING_FAST_FIT=0` 不变（保障历史测试零回归）；**正式批准 Phase 32 及后续所有 `cost_aware` 训练任务显式以 `TRADING_FAST_FIT=1` 执行**，但每个新引入的模型架构（本轮 `mlp_asym_ls`、`tcn_ca`）在全量 21 折启动前必须完成一次 1 折（折 10、种子 42、2 轮）`0 vs 1` 逐位指纹对账。
2. **归因线（18 格偏秩相关主审 + 3 项附录探针）正式裁定**：
   - `xlag_corr_btc_168h` 近期 18 格偏秩相关中位数塌缩至 `+0.0001`（仅 `9/18` 为正、`1/3` 组达标），证实为近期低波大市值代理，**不列入 Phase 32 单变量架构候选**；3 项附录探针（`xlag_btc_beta_resid_24h` / `path_lower_wick_24h` / `oi_price_div_24h`）近期全数翻负或归零。
   - **裁定**：**永久终结向 28 维手工表格继续拼单列特征的路线**。
3. **V 型反转日与暴跌后状态发现（`worst_days.md` + 363 日全集复核）正式立项**：
   - 在 152 个 V 型反转日（`前 7 日 BTC < −5%` 且当日 Top-20 上涨占比 `≥ 75%`）中，`BL_28_R1` 存量多仓合计 `+5,081 ~ +5,480 bps`、存量空仓合计 `+1,543 ~ +2,579 bps`，唯独**决策前空仓的新开仓位剧烈失血 `-4,464 ~ -5,072 bps`**（按初始净值）；同时在全部 363 个因果可判定的 `前 7 日 BTC < −5%` 日子里，`REGIME_D` 整体日均净收益仅 `+1.24 bps`，其中非 V 型续跌的 211 天日均 **`−5.12 bps`**！
   - **裁定**：Track 1B 先对 `REGIME_D` 在这 363 天上做**只读拆向诊断**（首次开多 / 首次开空 / 反手新腿 / 存量持仓，追踪当日、次 24H 与完整持仓段），再用纯因果条件控速（`btc_168h_ret < -0.05`）做完整 1,918 天回放，**严格以全样本配对净夏普差与命中/误触/放弃盈利账单判定**，不拿事后 152 天作胜负依据。
4. **文档维护项**：`PROGRESS.md` 当前 `1,059` 行（超 `1,000` 行软上限），Step 0 归档 Phase 20 ~ 24 收口段至 `docs/archive/PROGRESS_P20_P24.md`。

### 0.2 Phase 32 四条主线、优先级与 15 小时预算

三条研究路线严格相互独立（**任何一路失败不改变另外两路的基线**），推进次序：**CPU 冻结预测执行验证（Track 1）→ 首要 GPU 架构突破：多空解耦与挤空风控（Track 2）→ 第二 GPU 架构突破：原始序列 TCN 第三家族（Track 3）→ 条件联合验证与综合收口（Track 4 & Step 5）**。

| 轨 | 核心问题与架构假说 | 关键防混淆对照 | 资源 | 预计耗时 |
|:---|:---|:---|:---|---:|
| **Step 0** | 合入 P31B + `PROGRESS.md` 归档 + 登记本与 DSR 前缀 | 零历史回归 | CPU | ~0.4h |
| **Track 1A** | **多批分时组合账户 × `REGIME_D` 全规则兼容**（3 批 `[0,8,16]` / 6 批 `[0,4,8,12,16,20]`，同时兼容 `regime_scale_mode` 与 `resize_fraction`！） | 强制单相位退化 `phase_budget=(0,) == REGIME_D` 逐字节一致；先算 6 相位重对齐两两相关与等权合成上限；同测小资金 `1k/2k/3k U` 离散拒单与大资金 P95 ADV 冲击 | CPU | ~0.5h |
| **Track 1B** | **363 日暴跌后只读拆向诊断 + 纯因果新开仓控速**（`btc_168h_ret < -5%` 时 `OPEN` 乘 `0.50 / 0.00`） | 完整 1,918 天配对净夏普差 + 363 天命中/误触/漏判/放弃盈利账单；正常上涨日零干预 | CPU | ~0.4h |
| **Track 2** | **多空解耦 + 路径/终点双挤空头 `mlp_asym_ls`**（`13,015` 参数，**1 次 GPU 训练拆出 3 组零混淆 CPU 消融！**） | `M0`（`p23_mlp_base_v2`）vs `M1/M2`（纯多空解耦 `y_dir`）vs `M3`（叠加 `p_sq` 空头门控，零重训）vs **`CTRL`（等空头敞口统一减空对照，零重训！）** | GPU #1 | ~4.3h |
| **Track 3** | **第三模型家族：成本感知滚动 4H 因果序列 TCN `tcn_ca`**（`16,365` 参数）+ **固定等权三家族集成** | 零 28 维手工表；2-epoch 3-fold 计时保护门（≤6.5h 走 6 相位，>6.5h 自动降级单相位）；复用 31B `partial_corr` 查**控制旧 LGBM+MLP 预测后的 18 格偏秩相关**与同亏日重叠 | GPU #2 | ~4.8–5.5h（超 `6.5h` 自动降级 `~2.8h`） |
| **Track 4 & Step 5** | 条件触发 `Q_v4` vs `Q_v3` + 逐年/留一年法（LOYO）稳健性表 + 一页决策结论 + 纲领 v3.0 四大物理表 + DSR + Detached-HEAD Gate 1 v4 + 全量单测 | 严防单年份主导、严守 5 道联合门槛 | CPU | ~3.0h |
| **合计** | | | | **~13.4–14.1h（≤ 15.0h）** |

---

## 1. 现役冠军与固定基线（开发验证池 `≤ 2026-05-31`，只读引用、不重算）

- **联合账户总冠军 `Q_v3`**：
  - 近期 913 天（`2023-12-01 ~ 2026-05-31`）：`p29_q3_barbell` — Classic `0.08%` 中位净夏普 **`2.4431`**（三组 `2.428 / 2.716 / 2.443`）、年化 `43.37%`、MDD **`-11.57%`**、Calmar `3.747`、`0.15%` **`2.2354`**、1H 触价 Maker（`p29_q3_best_mk`）**`2.5170`**、最低保证金率中位 `37.72%`（中位组 `37.63%`）、降杠杆 `3` 次、市场冲击容量 **`$668,758`**。
  - 全 5 年 1,918 天（`2021-03-01 ~ 2026-05-31`）：`p29_q3_best_5y` — Classic `0.08%` 中位净夏普 **`2.0910`**（三组 `2.010 / 2.091 / 2.113`）、年化 `38.08%`、累计 `+444.95%`、MDD **`-12.67%`**、早期 `1.5866`、近期 `2.6025`（注：外部复核发现剔除 2024 年后 `Q_v3 − Q_v2` 净夏普差从 `+0.0951` 降至 `+0.0145`，故本轮起强制引入**逐年 + 留一年法 LOYO 表**）。
- **独立 AI 线主参照**（严禁把六单时点敏感性中位数当成六时点合并账户夏普）：
  - `BL_28_R1`（`reports/indep_ai/p23_blend_base_v2_r1/summary.json`）：UTC 00 `0.08%` **`1.5524`**（`0.15%` `1.2957`，MDD `-12.41%`，空头净利润占比 `85.7%`）；
  - `REGIME_D`（`reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json`）：UTC 00 `0.08%` **`1.6438`**（`0.15%` **`1.4618`**，MDD `-12.60%`，空头净利润占比 `75.4%`），六个单时点敏感性中位 **`1.176`**、最差时点 **`0.959`**，折内老化 M1/M2/M3 `2.376 / 1.503 / 1.200`；
  - `MH_7030`（`reports/indep_ai/phase28_mh/runs/p28_mh_24_168_7030/summary.json`）：UTC 00 `0.08%` **`1.7081`**（`0.15%` `1.5317`），六单时点中位 **`1.295`**、最差 **`1.013`**；
  - 单腿基线：`p23_lgbm_base_v2`（UTC 00 `1.2479`，六单时点中位 `1.183`）、`p23_mlp_base_v2`（UTC 00 `1.2441`，`0.15%` `0.9632`，六单时点中位 `1.190`，最差 `0.871`，种子极差 `0.099`）。
- **进入 Phase 32 的 DSR 试验池基线**：`122` 场、`n_raw = 366`、`N_eff = 3.1054`。

---

## 2. Step 0：合入 Phase 31B、文档清理与阶段登记（~0.4h CPU）

1. **合入 `origin/feat/p31b-fast-fit-and-attrib-verify`**：核验远端 tip 恰为 `e1779ee`（代码冻结 `3ae0211`），以 `--no-ff` 合入 `main` 并推送 `origin/main`。
2. **归档 `PROGRESS.md`**：将 `PROGRESS.md` 中 Phase 20 ~ 24 的历史收口段完整迁入 `docs/archive/PROGRESS_P20_P24.md`（保留索引链接行），确保 `PROGRESS.md` 严格回落至 **`< 1,000` 行**（建议 `~600` 行），内容零丢失。
3. **开新分支与原件入库**：
   - 从新 `main` 切出 `feat/p32-arch-asym-seq-tranche`；
   - 将本三件套原样存入 `docs/PHASE32_TASK_SPEC.md`、`docs/phase32_matrix.yaml`、`docs/PHASE32_README_GLM_PROMPT.md`；
   - 创建 `docs/PHASE32_REGISTER.md`（完整登记第 0.1 节裁定、全部口径 `K32-1 ~ K32-12` 与预算表）；
   - 在 `src/indep_ai/dsr.py` 的 `PHASES` 中追加 `("p32_", "阶段三十二")`。

---

## 3. Track 1：多批分时执行与因果暴跌防线（~0.9h CPU，零 GPU、零重训）

> **口径 `K32-1`（TradingRules 字段位置与指纹零回归）**：
> 本轮在 `src/indep_ai/backtester.py` 的 `TradingRules` 新增的全部 3 个默认关闭开关（`phase_budget_allow_regime_resize`、`selloff_open_fraction`、`selloff_btc_7d_thresh`）须置于 `PHASE30_TRADING_KEYS` 之前（保持自 `regime_scale_mode` 起所有旧键相对位置不变，满足全部历史锁定测试），并在 `src/indep_ai/pipeline.py` 的折指纹构造里于默认关闭取值时剔除，确保 Phase 9 ~ 31B 既有折指纹与单测逐字节零改动。

### 3.1 Track 1A：多批分时组合账户 × `REGIME_D` 全规则兼容（`phase_budget_allow_regime_resize`）

1. **架构与防混淆要求（吸收外部审查 #1）**：
   - **严禁通过关掉 `resize_fraction: 0.50` 或 `regime_scale_mode: defensive` 来凑基线！** 必须让多批组合账户同时完整支持现役 `REGIME_D` 依赖的两大开关（`regime_scale_mode` + `resize_fraction`），做到严格单变量对比。
2. **精确工程实现（口径 `K32-2`）**：
   - 新增开关：`trading.phase_budget_allow_regime_resize: bool = False`（默认 `False`）。
   - 校验逻辑：
     - 当 `phase_budget_allow_regime_resize == False` 时，原 `backtester.py` 对 `phase_budget` 与 `regime_scale_mode` / `resize_fraction` 的 `ValueError` 校验**逐字保留**，`tests/test_phase23_orthogonal_alpha.py:438` 与 `tests/test_phase22_budget.py` 零修改通过；
     - 当 `phase_budget_allow_regime_resize == True` 时，要求 `self.phase_budget is not None`（否则 `ValueError`），放行 `regime_scale_mode` 与 `resize_fraction` 进入 `ex.run_budget`。
   - 执行链路（`src/indep_ai/backtester.py` + `src/indep_ai/execution.py`）：
     - `run_backtest` 分发至 `ex.run_budget(...)` 时透传 `regime_scale=regime_scale`；
     - `execution.py:run_budget` 接受可选参数 `regime_scale: Any = None`（关闭时行为逐位不变），校验 `regime_scale` 与时间轴一致，并在 `_budget_decision` 中：（a）向 `bt.map_targets(..., regime=regime)` 传入 `regime=None if regime_scale is None else float(regime_scale.multipliers[i])`；（b）对 `issued == bt.RESIZE` 且 `rules.resize_fraction is not None` 复用与 `_phase10_decision` 完全相同的 `bt._adjust_order_weight(rules, bt.RESIZE, weight, book.get(j, 0.0))`（`CLOSE/FLIP` 保持 `1.0`）；
   - **强制退化不变式单测（零混淆铁律）**：
     - `phase_budget=(0,), phase_budget_allow_regime_resize=True, regime_scale_mode="defensive", resize_fraction=0.50` 在真实/合成面板上必须与现役 `REGIME_D`（`phase_budget=None, regime_scale_mode="defensive", resize_fraction=0.50`）**逐字节完全一致**（逐笔指令、持仓、费用、资金费、日净值误差 `= 0.0`）！同时覆盖缺线顺延、跨月退池、相反订单内部轧差、反手与保守订单复核下的子账数量守恒断言（误差 `≤ 1e-13`）。
3. **两步法实验（先算分散潜力，再测真实共享账户与大小资金成交）**：
   - **Step 1A-0（只读分散潜力对账，~2 min）**：用冻结预测 `outputs/p23_blend_base_v2_r1` 恢复 `REGIME_D` 在 UTC `00/04/08/12/16/20` 六个单时点的逐日净收益，按同一 UTC 日界重新对齐，输出 **6×6 两两日收益相关矩阵**、**平均持仓重叠率**与**理论等权 6 相位合成夏普（`EW6`）**，并与共享账户 `C0_6` 的差额拆解为内部轧差节省、手续费变化、统一风控压缩与缺线顺延！
   - **Step 1A-1（4 场核心 CPU 回放，落盘 `reports/indep_ai/phase32_tranche/runs/<cell>/`）**：
     1. `p32_tranche1_check`：`phase_budget: [0]` + `R0_DEF` + `resize_fraction: 0.50` + `phase_budget_allow_regime_resize: true`（在真实 5Y 面板上核验与 `REGIME_D` `1.6438` 逐位零误差的退化自检，不计入候选）；
     2. `p32_tranche3_raw`：`phase_budget: [0, 8, 16]`、`regime_scale_mode: off`、`resize_fraction: null`（3 批无 Regime/D 对照）；
     3. `p32_tranche3_regd`：**3 批主候选** `phase_budget: [0, 8, 16]` + `R0_DEF` + `resize_fraction: 0.50` + `phase_budget_allow_regime_resize: true`；
     4. `p32_tranche6_regd`：**6 批主候选** `phase_budget: [0, 4, 8, 12, 16, 20]` + `R0_DEF` + `resize_fraction: 0.50` + `phase_budget_allow_regime_resize: true`。
   - **Step 1A-2（大小资金双口径成交质量审计）**：
     - **大资金冲击**：按「同合约同小时净成交名义 / 当日 30d ADV」计算单笔参与率中位、P95、P99、最大值与缺失覆盖（严禁因单笔拆行导致冲击虚降——同一小时同合约先净额合并再算冲击！）以及内部轧差节省名义（`n_budget_internal_offset` / `internal_offset_notional`），对照 `REGIME_D`；
     - **小资金离散过滤器敏感性**：在 `p32_tranche3_regd` 与 `p32_tranche6_regd` 上用既有离散引擎（`min_notional: 10.0` / `5.0`，资金 `1,000 / 2,000 / 3,000 U`，单组中位种子快速评估）报告拒单笔数占比、被拒名义占比、残仓小时与实际净夏普，验证 3 批是否避开了 Phase 22 六批 `21.7%–38.7%` 的小资金拒单陷阱！
4. **事前登记门槛 `K_TRANCHE32`（判定 Phase 33 是否值得将多批引擎移植进 `quad_pillar.py`；本轮不动 `quad_pillar.py` 多子账）**：
   - `p32_tranche3_regd` 或 `p32_tranche6_regd` 满足：共享账户 `0.08%` 净夏普 `≥ 1.50`（且 `0.15%` `≥ 1.30`、MDD `≥ -0.130`、三组种子极差 `≤ 0.12`），**且**同合约同小时 P95 参与率相对 `REGIME_D` 下降 `≥ 40%`，**且**在 `3,000 U / min_notional 10 U` 下被拒名义占比 `< 10%`。

### 3.2 Track 1B：363 日暴跌后只读拆向诊断 + 纯因果新开仓控速（`selloff_open_fraction`）

1. **Step 1B-0（先行只读拆向与完整持仓段审计，~5 min，吸收外部审查 #2）**：
   - 在 `REGIME_D`（`p23_blend_best_regime_d`）上，筛选全部 363 个因果可触发日（`causal_btc_168h_ret < -0.05`），把当日决策行为严格拆为 4 组：**首次空仓开多（`OPEN_LONG`）、首次空仓开空（`OPEN_SHORT`）、反手新方向腿（`FLIP_NEW`）、决策前存量持仓（`CARRIED`）**，分别追踪：
     - 当日 24H 净贡献、次 24H 净贡献、以及从开仓到平仓的**完整持仓段（full holding-period）净贡献**（同时分列 152 个 V 日 vs 211 个非 V 续跌日）！
   - 借此弄清 `-4,500 ~ -5,072 bps` 究竟是「多空双向均亏」还是「单侧（如追空）主导」，并留作后续定向优化依据。
2. **精确工程实现（口径 `K32-3`）**：
   - 新增开关（`TradingRules`）：
     - `selloff_open_fraction: float | None = None`：缺省 `None`（关闭，逐位不变）；打开时须落在 `[0.0, 1.0]`，要求 `phase10 == True`，与 `open_fraction`、`phase_budget` 互斥；
     - `selloff_btc_7d_thresh: float = -0.05`：仅当 `selloff_open_fraction is not None` 时允许非默认值（本轮全部实验锁定 `-0.05`，零搜参）；须 `< 0.0`。
   - 纯因果序列 `causal_btc_168h_returns(dense: DensePanel, btc_symbol: str) -> np.ndarray`（置于 `backtester.py`）：
     - 对小时下标 `i >= 169`：`dense.close[btc_j, i - 1] / dense.close[btc_j, i - 169] - 1.0`（均有效且分母 `> 0`，否则 `NaN`；**严格只读 `≤ i - 1`，篡改任何 `≥ i` 的未来 K 线，触发状态与订单必须零变化**）。
   - 执行语义（`backtester.py` 与 `src/joint/quad_pillar.py` 的 `AiLeg` 同步支持）：
     - 仅当 `selloff_active == True`（`isfinite(btc_ret_168h[i]) and btc_ret_168h[i] < rules.selloff_btc_7d_thresh`）且 `label == OPEN`（`held == 0.0` 且 `weight != 0.0`）时生效：
       - `selloff_open_fraction == 0.0`：拦截该笔新开（`label = None, weight = 0.0, pos.w_cur = 0.0`，撤销顺延 `OPEN` 旧单），记 `counts["n_selloff_open_blocked"] += 1` 与 `counts["n_selloff_open_scaled"] += 1`；
       - `0.0 < selloff_open_fraction < 1.0`：经同一纯函数 `_adjust_order_weight(..., selloff_active=selloff_active)` 将目标权重乘 `selloff_open_fraction`，记 `counts["n_selloff_open_scaled"] += 1`；
       - `CLOSE / EXIT / EXIT_FLIP / REVERSE / RESIZE / EXIT_POOL` 恒为 `1.00`；非触发日逐位不变；开关关闭时 `counts` 不新增任何键。
3. **4 场完整 1,918 天 CPU 回放（落盘 `reports/indep_ai/phase32_selloff/runs/<cell>/`）**：
   - `p32_selloff_open50_raw`：`BL_28_R1` + `selloff_open_fraction: 0.50`（与 31B `BL_28_R1` 逐日对账）；
   - `p32_selloff_open50_regd`：`REGIME_D` + `selloff_open_fraction: 0.50`；
   - `p32_selloff_open00_regd`：`REGIME_D` + `selloff_open_fraction: 0.00`；
   - `p32_selloff_open50_mh`：`MH_7030` + `selloff_open_fraction: 0.50`。
   - **强制 363 日命中/误触账单**：在全部 363 个因果触发日上统计「避开的亏损、放弃的盈利、后续补仓代价、总敞口变化」，并以**全 1,918 天完整账户的 10 日循环区块配对净夏普差与 90% CI**作为核心判据！
4. **事前登记门槛 `K_SELLOFF32`（针对 `p32_selloff_open50_regd` / `p32_selloff_open00_regd` 对 `REGIME_D`，满足则触发 Track 4 `Q_v4`）**：
   - 全 1,918 天：六单时点中位夏普 `> 1.176 + 0.03`（`> 1.206`）、UTC 00 `0.08%` 夏普 `≥ 1.6238`（不回撤超过 `0.02`）、`0.15%` 压力档 `≥ 1.4418`；
   - 风险改善：日线 MDD 改善（更小回撤）**或**五大反转窗合计净收益改善 `≥ +0.02`；
   - 机制成立：在全部 363 个可触发日上累计净贡献改善（不止在事后 152 V 日好看），且 `BTC > +2.5%` 大涨日累计净利损失 `≤ 5%`。

---

## 4. Track 2：多空解耦 + 路径/终点双挤空风险网络 `mlp_asym_ls`（~4.3h GPU，`TRADING_FAST_FIT=1`）

### 4.1 架构第一性原理与「1 次训练、3 组无混淆消融」设计（吸收外部审查 #3）

Phase 31A 证实空头贡献 `75.4% ~ 85.7%` 净利（按 30d ADV 排名三层：`1–5 名 −0.0415`、`6–12 名 +0.5552`、`13–20 名 +0.8890`），且加密永续做空面临剧烈的**右尾挤空非对称风险**（包括盘中急拉再回落的路径冲击！）。

为严格回答「改善来自**多空方向解耦**、来自**挤空风险预测门控**，还是仅仅来自**降低了空头风险预算**？」，本轨采用**单次 GPU 训练（`~4.3h`）+ 三组纯 CPU 零重训精确对照**：
- **训练阶段**：模型同时学习（a）非对称多空双分支方向输出 $\hat{y}_{\text{dir}} = s_L - s_S$（配右尾非对称主损失 + 4 辅助头 + `cost_aware` 交易项），以及（b）挂在空头分支隐表示上的**独立挤空风险头 `head_squeeze`**（预测 24H 终点或盘中路径挤空事件，**训练期不反向篡改 `y_dir`**，零梯度干扰！）；
- **评估阶段（零额外 GPU，纯 CPU 复用同一批样本外预测 `(y_dir, p_sq)`）**：
  1. **`M1/M2`（`p32_mlp_asym_dir`）**：直接交易 $\hat{y}_{\text{dir}}$（挤空干预关闭）→ 纯净验证「多空解耦 + 非对称右尾损失」本身，并独立检验 `head_squeeze` 的样本外 AUROC、校准度（Brier/分桶命中率）与 Top-10% Lift；
  2. **`M3`（`p32_mlp_asym_sqgate`）**：开启**仅限空头侧的因果挤空门控**（折内阈值只用拟合段估计，零测试窥视、零多空翻号）→ 精确量化挤空风险头真正介入下单后的增量；
  3. **`CTRL`（`p32_mlp_asym_unif_short`）**：**等空头敞口统一减空对照**（仅用拟合段标定的统一空头缩放常数，令平均空头衰减与 `M3` 完全匹配）→ 证伪「`M3` 只是靠少做空凑效」的替代解释！

### 4.2 精确网络结构与参数量闭式（口径 `K32-4`，新建 `src/indep_ai/models_asym_ls.py`）

- 模型标识：`model.kind: mlp_asym_ls`（`MLP_ASYM_LS = "mlp_asym_ls"`），登记进 `cost_aware.py` 与 `pipeline.py:fold_code_modules`（返回 `("models_asym_ls.py", "models_mlp.py", "dataset.py", "universe.py")`）。
- **严格单变量输入**：完全相同的 28 维 `TABLE_FEATURES`、21 折、9 种子（3 组）、`strict_v2`、6 相位 `cost_aware`（`λ_f = 0.30, λ_g = 0.03, chunk_days = 20, trade_phases = [0,4,8,12,16,20], select_by_trade = true`）。
- **网络结构**（`d = 28, h1 = 96, hb = 48, n_aux = 4, dropout = 0.20`）：
  1. **共享层**：`Linear(d, 96) → LayerNorm(96) → GELU → Dropout(0.20)` → $h_{\text{sh}} \in \mathbb{R}^{96}$；
  2. **多头非线性分支**：`Linear(96, 48) → LayerNorm(48) → GELU → Dropout(0.20)` → $h_L \in \mathbb{R}^{48}$ → `head_long: Linear(48, 1)` 输出 $s_L$；
  3. **空头 + 挤空分支**：`Linear(96, 48) → LayerNorm(48) → GELU → Dropout(0.20)` → $h_S \in \mathbb{R}^{48}$ →
     - `head_short: Linear(48, 1)` 输出 $s_S$；
     - `head_squeeze: Linear(48, 1)` 输出挤空对数几率 $z_{\text{sq}}$（$p_{\text{sq}} = \sigma(z_{\text{sq}})$）；
  4. **方向输出与 4 辅助头**：
     - 方向主输出：$\hat{y}_{\text{dir}} = s_L - s_S$（唯一净标量，保证不产生同币双向冲突）；
     - 4 辅助头（`ret_4h_res` / `ret_12h_res` / `vol_24h` / `mdd_24h`，与 `M0` 完全同目标）：`aux_heads: Linear(96, 4)` 接在 $\text{concat}(h_L, h_S) \in \mathbb{R}^{96}$ 上。
- **可训练参数量闭式（构网后强断言）**：
  $$P(d, h_1, h_b, n_{\text{aux}}) = (d h_1 + 3 h_1) + \big(h_1 h_b + 3 h_b + (h_b + 1)\big) + \big(h_1 h_b + 3 h_b + 2(h_b + 1)\big) + n_{\text{aux}}(2 h_b + 1)$$
  代入默认 `(28, 96, 48, 4)`：
  $$2{,}976 + 4{,}801 + 4{,}850 + 388 = \mathbf{13{,}015}\text{ 个参数。}$$

### 4.3 路径 + 终点双挤空标签、损失函数与因果门控（口径 `K32-5`）

1. **终点 + 盘中路径双挤空标签（严格落在 `[t, t + 24h]`，零改 `dataset.py`、零额外前视）**：
   - 在 `models_asym_ls.py` 中实现 `forward_mup_24h(dense, sym, hour, window=24)`，与 `dataset.py:forward_aux_labels` 的 `mdd_24h` 完全对称：
     $$\text{mup}_{24h}(t, i) = \frac{\max_{h \in [t, t+23h]} \text{high}[i, h]}{\text{open}[i, t]} - 1.0$$
     （要求 `[t, t+23h]` 全部 24 根 K 线有效且 `open[i, t] > 0`，否则记 `NaN`，与 `mdd_24h` 逐行同有效规则！）；
   - 联合挤空事件标签（兼顾终点大涨与盘中急拉回落冲击）：
     $$e_{\text{sq}, i} = \mathbf{1}\big[(y_{\text{res\_raw}, i} > +0.08) \;\lor\; (\text{mup}_{24h, i} > +0.12)\big]$$
     仅在 `isfinite(y_res_raw)` 且 `isfinite(mup_24h)` 的样本上计入 BCE 损失；每折仅在 `fit` 段计算 `pos_weight_fit = min(n_neg_fit / max(n_pos_fit, 1), 10.0)`。
2. **训练损失与早停**：
   - **非对称右尾主回归损失**（$C^1$ 光滑凸函数，直接区分多空错判代价）：
     $$w_{\text{asym}, i} = 1.0 + 0.5 \cdot e_{\text{sq}, i} \cdot \mathbf{1}[\hat{y}_{\text{dir}, i}.\text{detach}() < y_{\text{main}, i}]$$
     $$\mathcal{L}_{\text{main}} = \text{mean}\Big(w_{\text{asym}} \cdot \text{SmoothL1}(\hat{y}_{\text{dir}}, y_{\text{main}}; \beta=1.0)\Big)$$
   - **4 辅助头损失**：`0.25 * aux_loss`（与 `M0` 逐位同算式）；
   - **挤空风险分类损失**：`0.25 * BCEWithLogitsLoss(z_sq, e_sq, pos_weight=pos_weight_fit)`（若单块无有效挤空标签则该项为 0）；
   - **交易成本感知项**：`λ_f * f − λ_g * g` 直接作用在反标准化后的 $\hat{y}_{\text{dir}}$ 上；
   - **验证与早停**：保持标准无加权 `SmoothL1(y_dir, y_val_main; beta=1.0)`（`R1`）与并行交易选轮检查点（`R2`），与 `M0` 100% 同尺度。
3. **落盘预测与零重训 `M3 / CTRL` 因果变换公式**：
   - 训练落盘每折/每组的样本外 `pred`（`y_dir` 反标准化）与同索引的 `p_sq = sigmoid(z_sq)`（存为同目录伴生文件 `squeeze_probs_<group>.parquet`），并在每折 `fit` 诊断中记录两个**严格拟合段因果常数**：
     - $\tau_{\text{fit}, 80} = \text{Quantile}_{0.80}(p_{\text{sq}} \text{ on } \text{fit})$（挤空概率 80% 分位阈值）；
     - $c_{\text{fit}} = \text{mean}_{\text{fit}, \hat{y}_{\text{dir}} < 0}\!\left(1 - \kappa \cdot \frac{\max(p_{\text{sq}} - \tau_{\text{fit},80}, 0)}{1 - \tau_{\text{fit},80}}\right)$（`M3` 在拟合段空头侧的平均缩放因子，锁定 $\kappa = 0.75$）。
   - **M3 空头挤空门控（仅削弱 Top-20% 高挤空风险空头，绝不触碰多头、绝不翻号、绝不阻拦平仓）**：
     $$\hat{y}_{\text{M3}} = \hat{y}_{\text{dir}} + \text{ReLU}(-\hat{y}_{\text{dir}}) \cdot 0.75 \cdot \frac{\max(p_{\text{sq}} - \tau_{\text{fit},80}, 0)}{\max(1 - \tau_{\text{fit},80}, 10^{-6})}$$
   - **CTRL 统一减空对照（等空头风险预算基线）**：
     $$\hat{y}_{\text{CTRL}} = \begin{cases} \hat{y}_{\text{dir}}, & \hat{y}_{\text{dir}} \ge 0 \\ c_{\text{fit}} \cdot \hat{y}_{\text{dir}}, & \hat{y}_{\text{dir}} < 0 \end{cases}$$
4. **启动前强制逐位对账（~2 分钟）**：折 10、种子 42、2 轮，`TRADING_FAST_FIT=0` vs `1` 断言逐字节 `ALL IDENTICAL`，方可启动全量 21 折 × 9 种子（`TRADING_FAST_FIT=1`）。

### 4.4 Track 2 实验场次、专项物理审计与门槛 `K_ASYM32`

- GPU 训练场次：`p32_mlp_asym_ls`（21 折 × 9 种子 × 6 相位，`TRADING_FAST_FIT=1`，预计 `~4.3h`）→ 产出 `R1 / R2` 与 `p_sq`；
- 纯 CPU 派生评估（`~10 min`，全部锁定 `R1` 主评，`R2` 仅附表）：
  1. `p32_mlp_asym_dir`（`M1/M2` 单腿）
  2. `p32_mlp_asym_sqgate`（`M3` 单腿，零重训）
  3. `p32_mlp_asym_unif_short`（`CTRL` 统一减空单腿，零重训）
  4. `p32_blend_asym_dir_regd`（`50% LGBM + 50% M1/M2` + `R0_DEF` + `D 0.50`）
  5. `p32_blend_asym_sqgate_regd`（`50% LGBM + 50% M3` + `R0_DEF` + `D 0.50`）
  6. `p32_blend_asym_unif_regd`（`50% LGBM + 50% CTRL` + `R0_DEF` + `D 0.50`）
- **强制专项物理审计**：
  - `head_squeeze` 样本外 AUROC、Brier 分数、分位校准曲线与 Top-10% `p_sq` 命中 Lift；
  - `M3` vs `M1/M2` vs `CTRL` 在**相近空头平均敞口**下的：最差 `1%` 空头持仓段平均损失（同时给出笔数、币种数与按日历事件聚类的**独立挤空事件数**）、正常日空头盈利保留率、全账户 MDD；
  - 按月初 30d ADV 排名分三层（`1–5 / 6–12 / 13–20`）拆列空头净利与 `0.15%` 压力档稳健性。
- **事前登记门槛 `K_ASYM32`（任一合法版本 `dir` 或 `sqgate` 通过即可具备进入 `Q_v4` 资格；若 `sqgate` 仅追平 `CTRL` 统一减空则记「风险头无独立价值」，不把 `sqgate` 归功于挤空模型）**：
  1. 单腿（`dir` 或 `sqgate`）：六单时点中位夏普 `> 1.190`（`p23_mlp_base_v2`）**或** UTC 00 `0.08%` 夏普 `> 1.2441`，三组种子极差 `≤ 0.25`；若选 `sqgate` 还必须满足 `head_squeeze` OOS AUROC `> 0.55` **且**在 `0.08%` 净夏普或最差 1% 空头段平均损失上严格优于 `CTRL` 统一减空；
  2. 对应融合（`R0_DEF + D 0.50`）：UTC 00 `0.08%` 夏普 `≥ 1.6738`（`REGIME_D + 0.03`）、六单时点中位 `≥ 1.206`（`+0.03`）、最差时点 `≥ 0.959`、`0.15%` `≥ 1.4618`、与 `T3_ASVOL` 日收益 `|ρ| ≤ 0.25`。

---

## 5. Track 3：第三模型家族 — 成本感知滚动 4H 因果序列 TCN `tcn_ca` 与三家族集成（~4.8–5.5h GPU，`TRADING_FAST_FIT=1`）

### 5.1 架构第一性原理

自 Phase 16 以来，独立 AI 线一直局限于两个同源表格模型家族（`LGBM` + 表格 `MLP`）。本轨构建**纯原始 K 线时间序列编码器（零 28 维手工聚合表）**，端到端接入 `cost_aware`（`λ_f=0.30, λ_g=0.03`），直接检验：（1）原始路径的时间顺序是否携带表格聚合统计所丢失的正交信息？（2）固定等权的**三家族集成（树 + 表格 MLP + 序列 TCN）**能否在全 6 时点上实现稳健跃迁？

### 5.2 滚动因果 4H 序列聚合与网络结构（口径 `K32-6`，新建 `src/indep_ai/models_tcn_ca.py`）

1. **零改 `dataset.py` 的滚动因果 4H 聚合 `aggregate_4h_bars(seq: np.ndarray) -> np.ndarray`**：
   - 直接读取 `world.table.seq`（`[N, 6, 168]` 严格因果 `[t − 168h, t − 1h]`：通道 `0=r_1h, 1=hl_range, 2=log_qvol_rel, 3=taker_imb, 4=funding_rate, 5=valid_mask`）；
   - 切分为 42 个连续 4 小时块 `[N, 6, 42, 4]`（第 41 块恒为 `[t − 4h, t − 1h]`，**在全部 6 个 UTC 时点 `00/04/08/12/16/20` 上均为 0 小时陈旧性**）：
     - `cnt = valid_mask.sum(axis=-1)`，`valid_4h = (cnt >= 2.0).astype(np.float32)`，`denom = np.maximum(cnt, 1.0)`；
     - 通道 0（`r_4h`）：`np.clip((r_1h * valid_mask).sum(axis=-1), -0.50, 0.50)`；
     - 通道 1 ~ 3（`hl_range / log_qvol_rel / taker_imb`）：有效小时均值 `(x * valid_mask).sum(axis=-1) / denom`；
     - 通道 4（`funding_4h`）：`np.clip((funding_rate * valid_mask).sum(axis=-1), -0.02, 0.02)`；
     - 通道 5（`valid_mask_4h`）：`valid_4h`；凡 `valid_4h == 0.0` 的槽位，通道 `0..4` 强制置 `0.0`；
   - **折内标准化**：严格复用 `dataset.seq_statistics(seq_4h, fit)` 与 `dataset.standardize_seq(seq_4h, mu, sigma, params.window)`（仅用 `fit` 段估计、截断 `±5.0`、无效槽保持 `0.0`）。
2. **多任务因果 TCN 结构（`model.kind: tcn_ca`，`TCN_CA = "tcn_ca"`）**：
   - 注册进 `cost_aware.py` 与 `pipeline.py:fold_code_modules`（返回 `("models_tcn_ca.py", "models_tcn.py", "models_mlp.py", "dataset.py", "universe.py")`）；
   - 输入：`[B, 6, 42]`（不接入任何 28 维表格列！）；
   - 输入投影：`Conv1d(6, 24, kernel_size=1)`；
   - 4 个因果扩张残差块（`C = 24, k = 3, dilations = (1, 2, 4, 8), dropout = 0.20`，左侧补零 `(k−1)d`、通道维 `LayerNorm(24)`、`GELU`、`Dropout`，同 `models_tcn.py` 完全满足 `torch.use_deterministic_algorithms(True)`；精确感受野 `61` 根 4H 柱 = **`244h > 168h`**）；
   - 读出 + 5 线性头（主 24H + 与 `M0` 完全相同的 4 辅助头 `0.25` 权重）：
     `concat(h[:, :, -1], masked_mean(h, valid_mask_4h))`（`48` 维）→ `Linear(48, 32) → LayerNorm(32) → GELU → Dropout(0.20)` → `Linear(32, 5)`；
   - **可训练参数量闭式（构网后强断言）**：
     $$168 + 4 \times 3{,}600 + 1{,}632 + 165 = \mathbf{16{,}365}\text{ 个参数。}$$
   - **显存安全**：折 20 `n_fit ≈ 150,000` 行 `[150k, 6, 42]` `float32` 仅 `151 MB`（3 worker 合计 `453 MB` 远低于 6 GB 上限）。

### 5.3 启动前强制对账与 2-Epoch 代表折计时保护门（口径 `K32-7`，~3 分钟）

1. **逐位对账**：折 10、种子 42、2 轮，`TRADING_FAST_FIT=0` vs `1` 断言逐字节 `ALL IDENTICAL`；
2. **代表折短基准计时门**（折 0 / 10 / 20 × 3 种子 `42, 1042, 2042` × 2 轮，6 相位 `trade_phases: [0,4,8,12,16,20]`，`TRADING_FAST_FIT=1`，完整记录装载、训练、验证与峰值显存）：
   - 按 Phase 31B 早/中/晚折时长权重 + 平均 `14` 轮/折推算全量 21 折 × 9 种子总时长 `T_proj_6ph`：
   - **Branch A（首选，`T_proj_6ph ≤ 6.5h`）**：完整 6 相位 `trade_phases: [0, 4, 8, 12, 16, 20]` 跑 `p32_tcn_ca`；
   - **Branch B（自动降级保护，`T_proj_6ph > 6.5h`）**：自动切为事前登记的 `trade_phases: [0]`（监督损失仍覆盖全 6 相位、交易项回放 UTC 00，预计 `~2.5–3.2h`；测试仍完整评估全 6 相位），登记在 `docs/PHASE32_REGISTER.md`；**绝不超时突破 15h 预算**。

### 5.4 架构正交性深度审计（吸收外部审查 #4）与固定等权三家族集成

`p32_tcn_ca` 落盘后（纯 CPU，`~10 min`，全部锁定 `R1` 主评，`R2` 仅附表）：
1. **强制架构正交性四维审计**：
   - 四单腿（`p23_lgbm_base_v2` / `p23_mlp_base_v2` / `p32_mlp_asym_ls` / `p32_tcn_ca`）在 3 组 × 6 时点（18 格）上的**两两预测 Spearman 秩相关矩阵**；
   - **控制旧预测后的 18 格偏秩相关**（复用 Phase 31B `src/alpha_lab/partial_corr.py`：检验 `p32_tcn_ca` 在控制 `p23_lgbm_base_v2` 与 `p23_mlp_base_v2` 预测之后，对未来 24H 残差收益的残余偏秩相关，分早期 / 近期 / 全窗报告！）；
   - **同亏日与尾部重叠审计**：统计 `p32_tcn_ca` 与 `p23_mlp_base_v2` / `p23_lgbm_base_v2` 在各自最差 10% 交易日上的重叠比例；
   - **31A 归因框架**对 `p32_tcn_ca` 做因子组 $\Delta R^2$ 与多空分腿归因（验证其是否摆脱了 `vol_168h` 主导的旧模式！）。
2. **固定权重集成场次（严禁搜索权重）**：
   - `p32_blend_lgbm_tcn_regd`：`50% LGBM + 50% TCN_ca` + `R0_DEF` + `D 0.50`（两家族序列替换对照）；
   - `p32_blend3_eq_raw`：`1/3 LGBM + 1/3 MLP_base + 1/3 TCN_ca`（对照 `BL_28_R1` `1.5524`）；
   - `p32_blend3_eq_regd`：**三家族主候选** `1/3 LGBM + 1/3 MLP_base + 1/3 TCN_ca` + `R0_DEF` + `D 0.50`（对照 `REGIME_D` `1.6438`）；
   - **条件格 `p32_blend3_asym_regd`**：仅当 Track 2 单腿门通过时追加 `1/3 LGBM + 1/3 MLP_asym_best + 1/3 TCN_ca` + `R0_DEF` + `D 0.50`（同样零权重搜索）。
3. **事前登记门槛 `K_BLEND3_32`（满足则触发 Track 4 `Q_v4`）**：
   - `p32_tcn_ca (R1)` 单腿：UTC 00 `0.08%` 夏普 `≥ 0.90`、六单时点中位 `≥ 0.85`、与 `p23_mlp_base_v2` 18 格预测相关中位 `|ρ| < 0.78`、**且**控制旧 LGBM+MLP 预测后的全窗 18 格偏秩相关中位数 `> 0`（至少 `12/18` 格为正）；
   - 三家族融合（`R0_DEF + D 0.50`）：UTC 00 `0.08%` 夏普 `≥ 1.6738`（`REGIME_D + 0.03`）、六单时点中位 `≥ 1.226`（`+0.05`）、最差时点 `≥ 0.989`（`+0.03`）、`0.15%` `≥ 1.4618`、与 `T3_ASVOL` 日收益 `|ρ| ≤ 0.25`。

---

## 6. Track 4：条件触发双窗联合账户 `Q_v4`、逐年/LOYO 审计与一页综合报告（~1.5h CPU）

### 6.1 条件触发规则（口径 `K32-8`）

- 仅当 **`K_SELLOFF32`、`K_ASYM32`、`K_BLEND3_32`** 至少有一轨通过时，启动双窗联合统一账户 `Q_v4`（挂载在 `Q_v3` 的哑铃底座：`oi_dvol_gate_min_pct: 0.33`, `cta_inverse_r_scale: true`, `margin_guard_mode: all_perp_deleverage`）：
  - 1 轨过线 → 跑该 1 组 `Q_v4`（近期 913d Classic + 1H Touch Maker + 全 5 年 1,918d）；
  - ≥ 2 轨过线 → 最多跑 2 组 `Q_v4`（单体最优过线 AI 腿 + 过线正交层原样叠加，零微调）；
  - 0 轨过线 → 跳过 `Q_v4`，明确结论「`Q_v3` 卫冕」。
- 联合晋级 5 道硬门槛（全部通过方可提名 `Q_v4` 取代 `Q_v3`）：
  1. 近期 913d `0.08%` 中位净夏普 `≥ 2.4931`（`Q_v3 + 0.05`）**或** 全 5 年 `0.08%` `≥ 2.1410`（`+0.05`），且另一窗回撤 `≤ 0.02`；
  2. 近期 `0.15%` 压力档 `≥ 2.2354` **且** 1H 触价 Maker `≥ 2.5170`；
  3. 风险不回退：近期 MDD `≥ -0.120` **且** 5 年 MDD `≥ -0.130`；
  4. 保证金安全：最低保证金率中位 `≥ 35%`、降杠杆次数 `≤ 3`；
  5. 市场冲击容量（`src/joint/compare_p26.py:capacity_audit`）`≥ $600,000`，且两窗 10 日循环区块 10,000 次配对 Bootstrap（种子 `20261215`）90% CI 下界不显著为负。

### 6.2 强制综合报告（`reports/joint/phase32_arch_breakthrough/comparison.{md,json}`，吸收外部审查 #5）

无论 `Q_v4` 是否触发，均须由 `scripts/compare_phase32.py` 生成综合报告，**首页必须控制在「一页决策摘要」**，逐轨明确回答以下 4 个问题：
1. 哪个物理行为发生了预期变化，哪个对照排除了替代解释？
2. 改善是否依赖特定年份、特定时点、低流动性层或降低总/空头敞口？
3. 与现役同窗基线对比，90% 配对区间与最差代价（最差时点 / 0.15% 压力 / 小资金拒单）是多少（区间跨零必须如实标明「方向尚不确定」）？
4. 明确建议：进入联合验证 / 保留为默认关闭的研究开关 / 停止？

首页摘要后附完整证据表：
1. 全轨门控总表（`K_TRANCHE32` / `K_SELLOFF32` / `K_ASYM32` / `K_BLEND3_32` / `Q_v4`）；
2. **逐年（`2021 / 2022 / 2023 / 2024 / 2025 / 2026`）+ 留一年法（LOYO）夏普与夏普差表**（覆盖所有主候选及任何 `Q_v4 vs Q_v3`）；
3. **纲领 v3.0 四大强制物理行为表**：UTC 00 并列全 6 时点中位/最差 + 3 组中位 RankIC、折内 M1/M2/M3 老化缺口、五大反转窗、31A 多空/分层归因 + 31B 363 日/152 V 日拆向拆腿表；
4. Track 1A 6×6 相位相关与 `EW6` vs `C0_6` 差额拆解 + 大小资金（ADV P95/P99 & `1k/2k/3k U` 离散拒单）表；
5. Track 2 `M0 / M1-M2 / M3 / CTRL` 四格消融、挤空头校准/AUROC/Lift 与事件聚类最差 1% 空头段表；
6. Track 3 四单腿 18 格预测相关矩阵 + 控制旧预测后的 18 格偏秩相关 + 同亏日重叠表；
7. `TRADING_FAST_FIT=1` 运行时、计时门推算与 `0 vs 1` 逐位指纹表。

---

## 7. Step 5：单元测试、DSR、Detached-HEAD Gate 1 v4 与清洁收口（~1.5h）

1. **新增单元测试 `tests/test_phase32_arch.py`**：
   - Track 1A：默认 `phase_budget_allow_regime_resize=False` 保持旧报错不变；`True` 时 `phase_budget=(0,)` 与 `REGIME_D` 逐字节一致；多批 + `R0_DEF` + `resize_fraction` 覆盖缺线顺延、跨月退池、内部轧差、反手与保守订单复核的守恒断言（`≤ 1e-13`）；
   - Track 1B：`causal_btc_168h_returns` 未来 K 线扰动零泄露；`selloff_open_fraction=0.50 / 0.00` 仅影响触发日 `OPEN`，非触发日与 `CLOSE/FLIP/RESIZE` 逐位不变；`_decision_plan` 与 `_phase10_decision` 逐行一致；关闭时 `counts` 与账本逐位不变；
   - Track 2：`MlpAsymLs` 参数量闭式恰 `13,015`；`forward_mup_24h` 严格 `[t, t+23h]` 与 `mdd_24h` 同边界、未来扰动（`≥ t+24h`）零变化；`M3` 门控仅作用空头且绝不翻正；`CTRL` 常数严格只用 `fit` 段；`TRADING_FAST_FIT=0 vs 1` 逐位一致；
   - Track 3：`aggregate_4h_bars` 因果性、缺线屏蔽与 6 时点零陈旧性；`TcnCa` 参数量闭式恰 `16,365`、修改未来 K 线输出零变化、`TRADING_FAST_FIT=0 vs 1` 逐位一致；
   - `compare_phase32` 逻辑在合成入库树上完整覆盖。
2. **重生成 DSR 历史体检**：`uv run python scripts/audit_dsr.py`，更新 `reports/indep_ai/dsr_audit/summary.{md,json}`（明确披露未纳入顶层池的派生组合与重叠 6 时点不按独立样本计）。
3. **封存与零回归核验**：断言 Phase 32 全部 JSON 右边界 `≤ 2026-05-31`，零读取 `2026-06-01+` / `2026-12-01+`，零修改历史锁定测试与旧报告。
4. **Detached-HEAD Gate 1 v4 与全量测试**：
   - 临时 detached worktree 上运行 `uv run pytest -q -m "not slow"`（强制 `0 failed / 0 skipped`），记录精确代码冻结 commit；
   - 运行全量 `uv run pytest -q` 并记录精确数字。
5. **收口文档与推送**：补齐 `docs/PHASE32_REGISTER.md`、`docs/PHASE32_SUMMARY.md`、`AGENTS.md`、`PROGRESS.md`（**严格 `< 1,000` 行**）、`configs/README.md`，推送 `feat/p32-arch-asym-seq-tranche` 至 `origin`（不合入 `main`）。
