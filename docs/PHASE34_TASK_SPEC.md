# Phase 34 任务规格书（`v1.0-15h-smallcap-orth-paperv2` · 15 小时旗舰实盘与架构双轨轮）

- **版本号**：`v1.0-15h-smallcap-orth-paperv2`
- **发布方**：研发团队（2026-12-31）
- **基线起点**：`main`（Step 0 先将已通过终验的 `feat/p33-smallcap-perp-maker @ 55cca2d` 以 `--no-ff` 合入 `main` 并推送，再从新 `main` 切出新分支 `feat/p34-smallcap-exec-orth-paperv2`）
- **总预算**：**约 12.5 ~ 14.5 小时（上限 15 小时）**，混合 **CPU + RTX 3060 6 GB GPU**（`TRADING_FAST_FIT=1` 先过逐位对账门禁再启动正式 GPU 训练；每场正式实验只跑一次、零调参）
- **目标资产现实**：千 U 级实盘（`\$1,000 ~ \$3,000 USDT`）
- **研究宪章依据**：[`docs/RESEARCH_CHARTER_V3.md`](file:///home/antigravity/blueforst/trading/docs/RESEARCH_CHARTER_V3.md)（架构合理性第一；零 Batch 4 外部数据扩张；严格单变量消融；物理行为先于绩效；盲测区与实盘前瞻区 100% 封存）

---

## 0. 立项第一性原理与本轮要回答的四个核心问题

Phase 31A ~ 33 查清了当前体系的三处结构性事实，本轮不做零散补丁，直击这三处第一性原理瓶颈：

1. **千 U 实盘执行墙来自单一物理失配（而非「Top-5 都不能做」）**：Phase 33 逐币过滤器矩阵证实，在 `\$1,000` 账户下，**仅 `BTC/USDT:USDT`（`minNotional = \$100`, `qtyStep = 0.001`）一币就占 AI 腿被拒名义的 `98.0%`（`\$27,542 / \$28,114`）、占残仓小时的 `99.6%`（`485 / 487h`）、占步长舍去损失的 `94.0%`**，近期成交率仅 `9.3%`；而 `ETH` 成交率 `87%`、其余 18 币 `99%`。Phase 33 的 `exclude_top_adv_k = 5` 因误杀 ETH/SOL/XRP/DOGE 且移除大盘去均值锚点导致夏普暴跌 `-0.588`。正确解不是硬编码剔币，而是**保留全池截面去均值锚定，在组合映射前基于严格因果的 `SymbolFilter(min_notional, qty_step)` 与实时权益/价格实施「因果可执行预算守卫」**——资金小自动跳过不可成交开仓并保留/再分配有效预算，资金涨到 `\$3k+` 时 BTC 自动恢复成交。
2. **全家族 AI 均坍缩到单一 `-vol_168h` 押注，且从未见过 Phase 31A 残差榜 #1 内生信息**：Phase 31A 16 探针残差扫描查明，现役 `BL_28_R1` 与 `MH_7030` 遗漏最大、100% 覆盖且两时代同号的纯内生信息在 **G2（跨币种领涨-滞后与动态 Beta，`t = +5.20 / +4.15 / +4.08 / -3.16`）、G4（永续基差 `t = -4.07`）与 G1（24H 影线动力学，`REGIME_D` 最惨 10% 日呈 `+0.036` 正 IC）**；同时 Phase 32 证实 `LGBM / MLP / ASYM / TCN` 因训练标签 `y_res` 被高波山寨共同因子主导，预测全部与 `vol_168h` 呈 `-0.85` 强负相关，导致整个 124 场试验池的 `N_eff` 长期停在 `3.11`。本轮以**严格单变量 2×2 因子对照**检验：① 加入 Phase 31A Top-8 非共线纯内生结构特征（0 新外部数据）；② 将训练目标切换为**截面 `vol_168h` 正交化标签 `cs_vol_orth`**（数学上封死模型偷懒复读 `-vol_168h` 的捷径），检验能否释放真正低相关（`|ρ| ≤ 0.65`）的第二代正交 Alpha 腿。
3. **现役模拟盘停留在 Phase 12B `Q1_GUARD`，无法验证千 U 级纯永续与双影子离散执行**：[`reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md`](file:///home/antigravity/blueforst/trading/reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md) 已静态盘点 `src/paper/` 五大缺口（四腿写死、无 `minNotional/qtyStep`、无 `0.02%` VIP0 触价 Maker、仅支持 LGBM 冻结、无快照）。本轮在**零改动 `src/paper/` 与零触碰 `outputs/paper_q1_guard/`** 的前提下，独立新建隔离包 `src/paper_v2/`，完整补齐全部 P0/P1/P2 契约并在离线合成行情上端到端过检，为后续实盘前瞻观察做好即插即用底座。

**本轮首页决策摘要必须直答四问**：
- **Q1（千 U 执行破壁）**：因果可执行预算守卫（`skip_unaffordable` / `skip_and_reallocate`）能否在不硬编码剔币、不损害大资金连续表现的前提下，把 `\$1k` 下 `Q_v3_perp` 的 AI 拒单占比从 `5.90% ~ 7.52%` 压至 `< 3.0%`、残仓小时降 `≥ 70%`，首次攻克 `K_SMALLCAP_JOINT33` 标准 4？
- **Q2（Phase 31A Top-8 内生结构增益）**：在不引入任何外部新数据源（0 Batch 4）的前提下，8 维纯内生跨币领涨-滞后/路径/基差结构对 `LGBM` 与 6 相位 `cost_aware` `MLP` 各自的净夏普、6 时点与 LOYO 净增量是多少？
- **Q3（`cs_vol_orth` 打破 `-vol_168h` 坍缩）**：将训练标签做截面 `vol_168h` 正交化后，`LGBM` 与 `MLP` 的 `|ρ(pred, vol_168h)|` 是否实质性下降？控制 `LGBM + MLP` 后的 18 格偏秩相关、与 `REGIME_D` 的相关性、以及在 `REGIME_D` 最惨 10% 错单日和 2023 弱年上的对冲表现如何？
- **Q4（千 U 实盘就绪度与下一步）**：`src/paper_v2/` 离线双影子离散模拟盘（3 支柱纯永续 `\$1k` + 4 支柱 `\$2k`）是否 100% 过检？现役 `Q_v3` 是否保持卫冕，还是由 Track 1/2 触发条件联合晋级？

---

## 1. 不可谈判的硬红线（违反任一条直接 REJECT）

1. **封存与隐私隔离**：
   - 开发与内部验证池右边界严格为 **`2026-05-31 23:00 UTC`**；
   - **`2026-06-01` 起的盲测封存区、`2026-12-01` 起的实盘前瞻封存区、`outputs/paper_q1_guard/`（及任何既有 `outputs/paper_*`）保持 100% 零字节读取、零字节写入**；
   - 全程**零外网网络请求**（`src/paper_v2/` 仅做离线合成行情验证与单测）。
2. **锁定模块零改动**：
   - `src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/`、`src/paper/`、历史已入库 `comparison.{md,json}` 与既有已落盘格的 `summary.json` **零字节改动**；
   - 五分支 AST 隔离严格保持：`src/indep_ai/` 严禁导入 `src/joint/`、`src/alpha_lab/`、`src/paper*`；新增特征模块写在 `src/indep_ai/xsec_struct.py`（就地实现，测试中逐位核对与 `src/alpha_lab/residuals.py` 同公式误差 `<= 1e-12`）。
3. **新开关默认关闭 + 零回归**：
   - 全部新增配置键默认关闭；全关时阶段九 ~ 三十三全部历史测试与黄金摘要逐字节复现；
   - `src/joint/quad_pipeline.py` 写 `summary.json` 补齐 `newline="\n"` 仅作用于新运行，不覆写任何已入库历史 `summary.json`。
4. **继承 Phase 33 V2 工程可靠性底线**：
   - 所有新训练入口（单进程 / 多进程 `workers > 1`）强制走 `world_fingerprint(..., flags=...)` + `assert_all_seed_fingerprints` 全局校验；
   - 所有 GPU 正式训练前必须先过 `TRADING_FAST_FIT=0` vs `=1` 逐位对账（显式契约 + FAIL-CLOSED，无任何残缺键或空 pkl 放行，产出 `reports/joint/phase34_smallcap_orth_paperv2/fast_fit_parity_p34.json`）；
   - 所有新零重训格强制走 `write_cell_atomic`（写格独占锁 + `_source.json` 明细清单 + `_complete.json` 三件套与明细 SHA-256），横向对比入口强制 `verify_landed_cell(..., require_details=True)` + 登记方案驱动（缺任一资金档/费率档/组/时点即 `ValueError`）+ 完整日历封存核验 + `write_report` 配对版本指针 `comparison.version.json`；
   - 严禁表演式测试、严禁替身用 `*extra` 吞参数；所有新建模块必须配**真实入口 + 故障注入 + 因果反泄漏（篡改未来 K 线 0 比特变化）**测试；
   - 仅推送至 `origin/feat/p34-smallcap-exec-orth-paperv2`，**严禁自行合并 `main`**。

---

## 2. 15 小时执行蓝图与时间预算分配

| 阶段 | 内容 | 算力 | 预计耗时 |
| :--- | :--- | :--- | ---: |
| **Step 0** | `--no-ff` 合入 Phase 33（`55cca2d`）到 `main` 并推送；切分支 `feat/p34-smallcap-exec-orth-paperv2`；原件入库、`dsr.PHASES` 追加 `p34_`、`quad_pipeline.py` 补 `newline="\n"`；开工前落盘 `docs/PHASE34_REGISTER.md` | CPU | `0.3h` |
| **Track 1** | **千 U 实盘执行破壁**：实现 `TradingRules.affordability_mode`（`skip_unaffordable` / `skip_and_reallocate`，含 `s_vol`/`regime`/`ai_scale` 精确两遍 `map_targets` 因果守卫）+ AI 5 格零重训对比（Track 1A）+ `Q_v3_perp` 8 场联合矩阵对比（Track 1B）+ 因果/退化/故障注入单测 | CPU | `2.3h` |
| **Track 2** | **第二代正交 AI 架构（Phase 31A Top-8 内生结构 × `cs_vol_orth` 波动率正交目标）**：实现 `xsec_struct.py`（8 维）+ `label_mode: cs_vol_orth`；`TRADING_FAST_FIT` 逐位对账门禁；3 场 LGBM（CPU）+ 2 场 6 相位 `cost_aware` MLP（RTX 3060 3 workers）+ 物理归因与 4 格零重训融合 + 条件触发 Track 2C 联合复核 | CPU + GPU | `6.8h ~ 7.5h` |
| **Track 3** | **离线千 U 实盘级模拟盘 `src/paper_v2/`**：独立包 + `run_paper_v2.py` + 安全边界 AST 锁 + 动态腿集合 + 逐币离散过滤 + `0.02%` VIP0 触价 Maker 双影子账本 + `lgbm/mlp/blend` 冻结契约 + 离线 3/4 支柱端到端冒烟与 `--replay-booked` | CPU | `2.2h` |
| **Track 4** | 横向对比 `compare_p34.py` + DSR 同步更新 + 干净游离 HEAD worktree 跑 Gate 1 v4 + 正式对比报告 + 全量 `uv run pytest -q` + 收口文档（`PHASE34_REGISTER.md` / `PHASE34_SUMMARY.md` / `PROGRESS.md < 1,000` 行 / `AGENTS.md`） | CPU | `2.4h` |
| **合计** | **全流程端到端含安全缓冲** | 混合 | **`14.0h ~ 14.7h`（≤ 15.0h）** |

---

## 3. 分轨详细技术规范（零歧义、零自由度）

### Step 0 · 收口 Phase 33 与开工登记（口径 `K34-0`）

1. 在干净工作区执行 `git checkout main && git merge --no-ff feat/p33-smallcap-perp-maker`（指向 `55cca2d`），核对 `git diff 55cca2d..HEAD` 为空后推送 `origin/main`；
2. 从新 `main` 切出 `feat/p34-smallcap-exec-orth-paperv2`；
3. 将三份任务原件入库至 `docs/PHASE34_TASK_SPEC.md`、`docs/phase34_matrix.yaml`、`docs/PHASE34_README_GLM_PROMPT.md`；
4. `src/indep_ai/dsr.py` 的 `PHASES` 追加 `("p34_", "阶段三十四")`（同步更新 `tests/test_phase23_compare.py` 尾部登记断言，与 Phase 33 同口径）；
5. `src/joint/quad_pipeline.py` 写入 `summary.json` 补齐 `newline="\n"`（不重跑、不覆写任何已入库历史运行）；
6. 开工前落盘 `docs/PHASE34_REGISTER.md`，锁定全部口径 `K34-0 ~ K34-9`、矩阵对象、种子、参数量闭式与门槛阈值。

---

### Track 1 · 千 U 级实盘执行破壁（口径 `K34-1` / `K34-2` · 纯 CPU）

#### 3.1.1 Track 1A · AI 腿因果可执行预算守卫（`TradingRules.affordability_mode`）

- **新增默认关闭开关**：`src/indep_ai/backtester.py` 的 `TradingRules` 新增字段：
  - `affordability_mode: str | None = None`（合法值：`None`、`"skip_unaffordable"`、`"skip_and_reallocate"`；其余值 `ValueError`）。
  - 合法性校验：开启（非 `None`）时必须提供逐币过滤器（`exchange_filter_profile is not None`）或 `min_notional > 0.0`；在连续无过滤器配置（`exchange_filter_profile is None and min_notional == 0.0`）下开启直接抛 `ValueError`（防误用空开关）。
- **严格因果最小可执行名义公式**：
  - 在决策时刻 `i`（执行成交于 `i` 小时开盘，决策只可见 `< i` 已闭合数据），对合约 `j`：
    1. 因果参考价 $P_j(i)$ = 严格早于 `i` 的最后一根有效 1H 收盘价（`last_valid_close(j, i - 1)`，**严禁读 `open[i]` 或 `close[i]`**；若无有效历史收盘价则无法判定、保持原流程由缺线顺延处理）；
    2. 查询该合约在当前档案下的 `(min_n, step)`（与 `DiscreteExecution._filter(symbol)`、`exchange_filters(rules.exchange_filter_profile)` 完全同源）；
    3. 最小有效下单名义：
       $$M_j(i) = \begin{cases} \max\!\left(\text{min\_n},\; \left\lceil\dfrac{\text{min\_n} - 10^{-12}}{\text{step} \cdot P_j(i)}\right\rceil \cdot \text{step} \cdot P_j(i)\right), & \text{step is not None and } P_j(i) > 0 \\ \text{min\_n}, & \text{otherwise} \end{cases}$$
    4. 决策时刻账户权益 $E_i$ = 当前已算出的决策盯市权益 `equity_dec`（独立 AI 线与联合账户 `AiLeg.on_decided` 均经同一函数 `bt._phase10_decision` 传入实时 USDT 权益，且联合账户 `rules` 已内置 `ai_scale = 0.60`，单源同算）。
- **严格执行位置与两遍精确因果映射规则（覆盖 `s_vol` / `regime=0.50` / `net_cap` / `ai_scale`）**：
  1. **横截面去均值（`cs_demean`）不变**：仍在完整 Top-20 有效预测上计算（保留 BTC / ETH 作为大盘均值锚点！）；
  2. **第一遍预演（纯函数无副作用）**：在状态机、既有前置过滤与空头缩放之后，先调用一次 `final_1, _ = map_targets(initial, rules=rules, day_equity=day_equity, regime=regime)`，以**真实缩放后的目标权重 `final_1[j]`**（自动计入 `s_vol`、防守档 `regime=0.50`、`net_exposure_cap`、`max_gross_leverage` 与联合账户 `ai_scale`）逐合约判定可执行性：
     - `kind == OPEN`（当前空仓）：若 $|w_{\text{final\_1}, j}| \cdot E_i < M_j(i)$，改写为 `initial[j] = 0.0, kinds[j] = STAY`，并记录被跳过的原方向与初始权重 `(sign(w_init), |w_init|)`；
     - `kind == REVERSE`（当前持仓反手）：若新腿 $|w_{\text{final\_1}, j}| \cdot E_i < M_j(i)$，降级为纯平旧仓 `initial[j] = 0.0, kinds[j] = EXIT`（绝不阻止平旧仓！），并记录被跳过的原新腿方向与初始权重；
     - `kind == RESIZE`（同向调仓）：若 $|w_{\text{final\_1}, j} - w_{\text{book}, j}| \cdot E_i < M_j(i)$，抑制无效碎单调仓，改写为 `initial[j] = book[j], kinds[j] = HOLD`；
     - `EXIT / EXIT_POOL / EXIT_FLIP / HOLD / STAY / KEPT`：**一律不拦截**（任何平仓、退池、强平无条件放行）。
  3. **模式差异与第二遍定稿（$O(1)$ 确定性收敛）**：
     - `skip_unaffordable`：改写后的 `initial` 再调用一次正式 `final, info = map_targets(initial, ..., stages=stages, regime=regime)`；若第二遍经 `net_cap` 压缩后仍有新跌破 $M_j(i)$ 的 `OPEN / REVERSE / RESIZE`，做一次纯抑制落地（不触发第三遍循环）；
     - `skip_and_reallocate`：在改写 `initial` 后、第二遍 `map_targets` 之前，对本决策点被跳过的多头初始预算 $B_+ = \sum_{j \in \text{skip}, +} |w_{\text{init}, j}|$ 与空头初始预算 $B_- = \sum_{j \in \text{skip}, -} |w_{\text{init}, j}|$，分别按比例等比再分配给同侧仍在活跃集合中的合约（`kinds[j] in (OPEN, REVERSE, HOLD, RESIZE)` 且同号、非零），逐币硬截顶于 `rules.max_single_weight`（多出部分不溢出到对侧，也不突破 `max_single_weight`；该侧无活跃幸存币则不分配），之后调用第二遍正式 `map_targets`（接受 `net_exposure_cap`、`vol_scale`、`regime`、`max_gross_leverage` 完整硬约束；若第二遍经 `net_cap` 仍有跌破 $M_j(i)$ 的 `OPEN / REVERSE / RESIZE` 则单次抑制落地）。
  4. **诊断统计**：汇总必须记录 `affordability_guard` 统计块：`n_skip_open`、`n_degrade_reverse`、`n_skip_resize`、`skipped_notional`、`reallocated_notional` 以及按币拆解（`BTC / ETH / other`）。
- **Track 1A 零重训 5 格**（复用 `p23_blend_base_v2_r1` 冻结预测 + `REGIME_D` 规则，落盘至 `reports/indep_ai/phase34_smallcap_exec/runs/<格>/`，明细至 `outputs/p34_smallcap_exec_cells/<格>/`，全部经 `write_cell_atomic` 落盘，资金档覆盖 `continuous` + `1000 / 2000 / 3000 U` `binance_usdm` + `1000 U` `binance_usdm_u10`，其中 `p34_exec_skip_u` 与 `p34_exec_realloc_u` 额外登记 `10000 U` BTC 自动恢复档）：
  1. `p34_exec_base`：`affordability_mode=None`（基准对照，受限档应与 Phase 33 `p33_ai_base_sc` 逐位一致）；
  2. `p34_exec_ex_btc1`：`exclude_top_adv_k=1`（仅静态剔除第 1 名 BTC，检验静态剔 BTC vs 动态可执行守卫）；
  3. `p34_exec_skip_u`：`affordability_mode="skip_unaffordable"`（含 `10000 U` BTC 自动恢复检验）；
  4. `p34_exec_realloc_u`：`affordability_mode="skip_and_reallocate"`（含 `10000 U` BTC 自动恢复检验）；
  5. `p34_exec_sifo_skip_u`：Phase 30 慢入快出（`open_fraction=0.5, resize_fraction=0.5, asymmetric_resize=True`）+ `affordability_mode="skip_unaffordable"`（检验低换手慢入与千 U 守卫叠加）。
  - 全部 **5 格**（1 基准 + 4 候选）均跑完整 3 组 × 6 时点 + 登记资金档。

#### 3.1.2 Track 1B · 纯永续联合账户 `Q_v3_perp` × 因果可执行守卫矩阵（8 场 · 纯 CPU）

- 在 `src/joint/quad_pillar.py` 与 `src/joint/quad_pipeline.py` 透传 `ai.trading.affordability_mode`（默认 `None`，零回归）；因 `AiLeg.on_decided` 直接复用 `bt._phase10_decision` 并传入实时 `self.account.equity()` 与已含 `ai_scale = 0.60` 的 `self.rules`，联合层与独立 AI 线单源同算。
- 复用 Phase 33 已落盘的 `reports/joint/phase33_smallcap_perp/filter_matrix.json` 中的 `Q_v3` 与 `Q_v3_perp`（**不重跑 Phase 33 的 16 场**），新增落盘 `reports/joint/phase34_smallcap_orth_paperv2/exec_matrix.json`（同样带独占写锁与累计 `conservative_equity` 恒等式 `<= 1e-9`），跑 **8 场纯永续受限联合回放**（每场 3 组 × 3 费率档：`0.08% Taker / 0.03% Maker / 0.02% VIP0 Maker`）：
  - `primary_mode` × 6 场：`{recent, 5y} × {1000 binance_usdm, 1000 binance_usdm_u10, 2000 binance_usdm}`
  - `secondary_mode` × 2 场：`{recent, 5y} × {1000 binance_usdm}`（`primary_mode` 与 `secondary_mode` 按 `phase34_matrix.yaml` 由 Track 1A 在 `$1k binance_usdm 0.08%` 上的机械规则自动确定）。

---

### Track 2 · 第二代正交 AI 架构：Phase 31A Top-8 内生结构 × 波动率正交目标（口径 `K34-3` ~ `K34-5` · CPU + GPU）

#### 3.2.1 两个默认关闭的纯架构开关（严守 AST 分支隔离与严格因果）

1. **开关 A · 8 维纯内生跨币/路径/基差结构特征组**（`window.xsec_struct_features: bool = False`，新建 `src/indep_ai/xsec_struct.py`）：
   - 仅依赖既有 `DensePanel`（OHLCV，零外部数据）与既有 `aux_panel`（开启时配置显式声明 `data.aux_panel_dir: outputs/p13a_dev_panels/aux_panel`，读 `premium_close` 并经 `assert_sealed` 核验，`2020-07 ~ 2026-05` 覆盖率 100%），按严格向后滚动窗口 `[h - W, h - 1]` 计算 8 维非共线特征（全 6 UTC 时点 0 滞后，每行按 `(symbol_idx, hour_idx)` 精确计算）：
     1. `xlag_corr_btc_168h`：过去 168 根 1H 对数收益与 `BTC/USDT:USDT` 的滚动 Pearson 相关（共同有效 bar `>= 120` 才定义，截断 `[-1, 1]`）；
     2. `xlag_btc_beta_resid_24h`：`ret_24h - beta_btc_168h * ret_btc_24h`（`beta_btc` 为 168H OLS 斜率截断 `[-3, 5]`，残差截断 `[-0.5, 0.5]`）；
     3. `xlag_btc_lead4h_gap`：`beta_btc_168h * ret_btc_4h - ret_4h`（截断 `[-0.25, 0.25]`）；
     4. `xlag_eth_lead4h_gap`：`beta_eth_168h * ret_eth_4h - ret_4h`（截断 `[-0.25, 0.25]`，参照 `ETH/USDT:USDT`）；
     5. `path_lower_wick_24h`：`(close[h-1] - min_low_24h) / (max_high_24h - min_low_24h + 1e-8)`（过去 24 根有效 bar `>= 20` 且末根有效）；
     6. `path_efficiency_24h`：`|ret_24h| / (sum(|r_1h|, 24h) + 1e-8)`（末根有效）；
     7. `basis_24h_mean`：`premium_close` 过去 24H 均值（有效 `>= 12`，截断 `[-0.05, 0.05]`）；
     8. `basis_72h_z`：`(premium_close[h-1] - mean_72h) / (std_72h_ddof1 + 1e-8)`（有效 `>= 48`，截断 `[-5.0, 5.0]`）。
   - **一致性与反泄漏契约**：
     - 特征追加在原 28 维表格之后（总宽度 `36` 维，`N_XSEC_STRUCT = 8`）；
     - 折缓存输入指纹 `world_fingerprint` 必须纳入 `xsec_struct_features` 与 `xsec_struct.py` 源码哈希；
     - 单元测试强制断言：① 与 `src/alpha_lab/residuals.py::build_probes` 在同输入上 8 列逐值一致（容差 `<= 1e-12`，测试层可双导入校验，源码层严禁互导！）；② 篡改任意 `>= t` 的 K 线与 `premium_close`，特征输出 `0` 比特变化；③ 在真实开发面板 21 折上 8 列有效覆盖率均 `>= 98%`。

2. **开关 B · 波动率因子正交化训练标签**（`window.label_mode: "cs_vol_orth"`，加入 `dataset.LABEL_MODES`，默认仍是 `"absolute"`）：
   - 在每个 4H 决策时点 `t` 内，仅对当日有效标签且 `vol_168h` 有限的样本集合 $S_t$ 计算：
     - 若 $|S_t| < 4$ 或 $\sum_{i \in S_t} (v_i - \bar{v}_t)^2 \le 10^{-12}$，退回标准 `y_res`；
     - 否则中心化 $\tilde{v}_i = v_i - \bar{v}_t$、$\tilde{r}_i = y_{i,t}^{\text{res}} - \bar{y}_t^{\text{res}}$，求单变量截面斜率 $\hat{\gamma}_t = \frac{\sum \tilde{v}_i \tilde{r}_i}{\sum \tilde{v}_i^2 + 10^{-12}}$，定义：
       $$y_{i,t}^{\perp} = \tilde{r}_i - \hat{\gamma}_t \tilde{v}_i$$
   - **严格分离训练目标与评估/交易口径**：
     - `SampleTable.y` 保持原始绝对含资金费收益；
     - `SampleTable.y_residual` 保持原始未正交化截面残差收益（所有 OOS 诊断 RankIC、偏秩相关、以及 `cost_aware` 可导交易账本的真实行情成交盈亏均读原始真实收益，绝不篡改评估口径！）；
     - 新增 `SampleTable.y_vol_orth: np.ndarray | None = None` 存放未截断的 $y_{i,t}^{\perp}$，`SampleTable.y_fit` 在 `y_vol_orth is not None` 时返回 `y_vol_orth`（由 LGBM / MLP 拟合器沿用既有 `label_clip = ±0.25` 截断并用于主头监督拟合与早停验证损失）；
     - `world_fingerprint` 必须纳入 `label_mode`（`cs_vol_orth` 与 `cs_residual` 绝不共享折缓存！）；
     - 单元测试强制断言：每个有效时点 `t` 上 `|mean(y_vol_orth)| < 1e-12` 且 `|cov(y_vol_orth, vol_168h)| < 1e-10`；改变任意另一时点标签，`t` 时点 `y_vol_orth` 0 比特变化。

#### 3.2.2 严格单变量 2×2 训练矩阵（21 折 × 9 种子、3 集成组、零调参、每场只跑一次）

所有配置严格沿用 `p23_lgbm_base_v2.yaml` / `p23_mlp_base_v2.yaml` 的 21 折 `strict_v2` 切分、Top-20 币池、3×3 种子与统一 P0 执行基线，**只改变下表声明的 1 ~ 2 个架构变量**（凡 `xsec_struct_features: true` 均显式配置 `data.aux_panel_dir: outputs/p13a_dev_panels/aux_panel`）：

| 编号 | 运行 ID | 模型族 | 输入维度 | `label_mode` | 硬件与预计耗时 | 科学对照意义 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| 参照 L0 | `p23_lgbm_base_v2`（已入库，不重跑） | LGBM | 28d | `cs_residual` | 复用 | 2×2 树族基准 |
| **T2-1** | `p34_lgbm_36d_res` | LGBM | **36d** (`+8`) | `cs_residual` | CPU ~8 min | 纯测 8 维内生结构对树族的净增益 |
| **T2-2** | `p34_lgbm_28d_vorth` | LGBM | 28d | **`cs_vol_orth`** | CPU ~8 min | 纯测波动率正交目标对树族的去相关与正交 Alpha |
| **T2-3** | `p34_lgbm_36d_vorth` | LGBM | **36d** (`+8`) | **`cs_vol_orth`** | CPU ~9 min | 8 维内生结构 × 波动率正交目标（树族联合） |
| 参照 M0 | `p23_mlp_base_v2`（已入库，不重跑） | M0 6ph CA-MLP | 28d | `cs_residual` | 复用 | 2×2 神经族基准 |
| **门禁** | `fast_fit_parity_p34` | M0 6ph CA-MLP (36d × `cs_residual` & `cs_vol_orth`) | 36d | 两档各一对 | GPU ~10 min | `TRADING_FAST_FIT=0 vs 1` 逐位 `ALL IDENTICAL` 门禁（沿用 V2-P0-3 严苛契约，不过则停跑 GPU！） |
| **T2-4** | `p34_mlp_36d_res` | M0 6ph CA-MLP（`36→96→64→5`，闭式 **`10,405`** 参数精确校验） | **36d** (`+8`) | `cs_residual` | GPU 3w ~2.4h | 纯测 8 维内生结构对 6 相位成本感知 MLP 的净增益 |
| **T2-5** | `p34_mlp_36d_vorth` | M0 6ph CA-MLP（同骨架、同 **`10,405`** 参数） | **36d** (`+8`) | **`cs_vol_orth`** | GPU 3w ~2.4h | 严格单变量对比 T2-4：直测能否打破神经族 `-vol_168h` 坍缩、释放低相关正交 Alpha |

> **并行选轮检查点**：T2-4 与 T2-5 按 `p23_mlp_base_v2` 同口径开启并行选轮记录（`select_by_trade` 只读附记，主模型保持 `val_loss` 选轮，零调参）。闭式参数量核对：`36×96 + 96 + 2×96 + 96×64 + 64 + 2×64 + 5×(64 + 1) = 3,744 + 6,336 + 325 = 10,405`。

#### 3.2.3 零重训融合格与架构物理体检（4 格 · CPU ~0.5h）

全部经 `write_cell_atomic` 落盘至 `reports/indep_ai/phase34_orth_ai/runs/<格>/`（明细至 `outputs/p34_orth_ai_cells/<格>/`），统一规则 `R0_DEF + D 0.50`（与 `REGIME_D` 完全同规则），均跑完整连续 + 6 相位 + `$1k / $2k` `binance_usdm`：
1. **`p34_blend_36d_res_regd`**：`50% p34_lgbm_36d_res + 50% p34_mlp_36d_res`（`REGIME_D` 的 36d 同构直接升级对照）；
2. **`p34_blend_36d_vorth_regd`**：`50% p34_lgbm_36d_vorth + 50% p34_mlp_36d_vorth`（纯波动率正交双家族独立腿）；
3. **`p34_blend_regd_vorth_7030`**：`70% p23_blend_base_v2_r1 + 30% p34_blend_36d_vorth`（现役主信号 × 正交腿固定 70/30 互补叠加，截面 Z-score 后加权，零搜索！）；
4. **`p34_blend_36d_res_vorth_7030`**：`70% (p34_lgbm_36d_res × p34_mlp_36d_res) + 30% (p34_lgbm_36d_vorth × p34_mlp_36d_vorth)`（全 36d 主副互补固定 70/30）。

**必出物理行为体检表**（先物理、后绩效）：
- 预测与 `vol_168h` 的截面 Spearman 相关中位（核验 `cs_vol_orth` 是否实质性脱离 `-0.85` 坍缩）；
- 全 18 格两两预测相关（`_avg_ranks` 对称键对齐）与控制 `p23_lgbm_base_v2 + p23_mlp_base_v2` 后的 **18 格偏秩相关**（分早期 / 近期 / 全窗）；
- 在 `REGIME_D` 最惨 10% 错单日（192 天）上的累计收益差与 2021~2026 逐年夏普 + LOYO（剔除 `Δ_year` 最大单年）；
- 全 6 UTC 时点中位 / 最差时点、种子组极差、换手与 DSR 试验池更新（记录新试验池 `N_eff` 是否突破长期停滞的 `3.11`！）。

#### 3.2.4 条件触发 Track 2C · 纯永续联合复核（~0.7h，仅在 `K_ORTH34` 过线时触发）

- 若 `K_ORTH34`（见第 4 节）**无任何分支过线**：Track 2C **零运行**（节省时间，直接记 `未触发`）；
- 若 `K_ORTH34` **分支 A 或分支 B 过线**：取过线最优方案（叠加 Track 1 过线的 `affordability_mode`，若 Track 1 未过线则 `None`），在纯永续联合账户 `Q_v3_perp` 上跑 4 场复核（`{recent, 5y} × {1000, 2000} binance_usdm`；若为独立正交腿过线，同时允许经既有 `extra_ai_legs` 挂为纯永续第 4 支柱 `CTA + OI_Rev + AI_main + AI_orth`，总 AI 预算不变或按等风险拆分 `0.70 / 0.30`），检验能否突破 `K_SMALLCAP_JOINT33`！

---

### Track 3 · 独立隔离千 U 实盘级只读模拟盘引擎 `src/paper_v2/`（口径 `K34-6` · 纯 CPU ~2.2h）

严格按 [`paper_upgrade_gap.md`](file:///home/antigravity/blueforst/trading/reports/joint/phase33_smallcap_perp/paper_upgrade_gap.md) 落地，但**完全新建独立隔离包 `src/paper_v2/`**（**零改动 `src/paper/`、零读写 `outputs/paper_q1_guard/` 与 `reports/paper/`、零外网请求**）：

1. **模块清单**：
   - `src/paper_v2/__init__.py`
   - `src/paper_v2/config_v2.py`：严格白名单配置解析 + 生成不可变 `config_snapshot.yaml` 及其 SHA-256；支持 `legs_enabled`（自动由 `carry.enabled` 推导 3 支柱 `("cta","oi","ai")` 或 4 支柱 `("cta","carry","oi","ai")`）、`exchange_filter_profile`（`binance_usdm` / `binance_usdm_u10`）、`maker_tier`（`vip0_002` / `maker_003`）、`affordability_mode`；
   - `src/paper_v2/freeze_v2.py`：模型族无关冻结契约（`schema_version: 2`），支持 `lgbm`、`mlp_multitask` 及 `blend`（`50% LGBM + 50% MLP`，逐成员记录模型哈希、特征列清单、输入宽度与 `max(train_ts) < sealed_from` 硬断言；同目录拒绝覆写；`load_frozen_v2` 核验所有哈希与特征列契约，不符即 fail-closed）；
   - `src/paper_v2/shadow_ledger_v2.py`：
     - 统一订单流支持动态腿集合（3 支柱或 4 支柱，纯永续下 `carry_pnl == 0.0`、无现货腿）；
     - 接入 `src/indep_ai/exchange_filters.py` 的逐币 `(min_notional, qty_step)` 离散成交裁决（向零取整新开、只减仓豁免），逐单记录拒单与步长偏差；
     - **双影子账本**：账本 A = `0.08%` Taker 逐币离散执行；账本 B = `0.02%` VIP0 `bar_touch_fallback` 触价回退 Maker 逐币离散执行（同小时 `low < open` 买 / `high > open` 卖严格击穿按 Maker 成交，否则按 `close` + Taker 回退）；逐小时会计恒等式误差断言 `<= 1e-10`；
   - `src/paper_v2/reporter_v2.py`：Schema v2 逐小时哈希链 `ledger_v2.jsonl`（每行记录含 `schema_version: 2`, `manifest_sha256`, `config_snapshot_sha256`, `legs_enabled`, `prev_hash`, `hash`），防篡改、只追加、重算变短即拒；`status_v2.json` 与 `status_v2.md` 同源纯函数渲染，按实际 `legs_enabled` 动态渲染 3 支柱或 4 支柱表格与离散拒单/Maker 成交率统计；
   - `src/paper_v2/runner_v2.py` + `scripts/run_paper_v2.py`：支持 `--smoke-test`（100% 离线合成行情，零外网、写入临时/指定工作区，不写 `reports/paper/`）、`--replay-booked`（只读重放已入账小时，零外网、零追加）、`--verify-chain`；
   - 离线配置模板：`configs/paper_v2/q_v3_perp_k1000.yaml`（纯永续 3 支柱 `\$1,000` + `binance_usdm` + `vip0`）与 `configs/paper_v2/q_v3_k2000.yaml`（4 支柱 `\$2,000` + `binance_usdm` + `vip0`）。
2. **安全边界硬锁（`tests/test_phase34_paper_v2.py`）**：
   - AST/正则全文件扫描 `src/paper_v2/*.py` 与 `scripts/run_paper_v2.py`：严禁出现任何私钥/鉴权头/下单路径/环境变量密钥/`requests/ccxt/websocket/subprocess`；仅允许只读公共行情路径白名单（含可选只读 `GET /fapi/v1/exchangeInfo`，默认离线静态表）；
   - 端到端离线冒烟实跑：对 `q_v3_perp_k1000`（3 支柱纯永续）与 `q_v3_k2000`（4 支柱）均走完整 `freeze_v2 → replay → ledger_v2.jsonl → --replay-booked → verify_chain` 闭环并验证篡改 1 字节即拒。

---

## 4. 事前登记的机械验收门槛（零事后修改）

### 4.1 `K_SC_EXEC34`（Track 1 · 千 U 执行破壁门槛）

- **Track 1A（AI 独立格，候选 vs `p34_exec_base`，全部 5 项全过才算过线）**：
  1. `$1,000 U` `binance_usdm` `0.08%` AI 腿被拒名义占比 `< 2.0%`（且较 `p34_exec_base` 下降 `≥ 75%`）；
  2. `$1,000 U` `binance_usdm` `0.08%` 残仓小时较 `p34_exec_base` 下降 `≥ 70%`；
  3. `$1k / $2k` × `0.08% / 0.02% Maker` 四档中位净夏普均 `≥ base − 0.03`，且 `$1k 0.08%` `≥ base`；
  4. 连续 6 时点中位 `≥ 1.176`、最差 `≥ 0.959`（且 `$10k` 档 BTC 自动恢复成交，跳过笔数 `= 0` 或较 `$1k` 下降 `≥ 95%`）；
  5. 剔除 `Δ_year` 最大单年后 `$2k` LOYO `ΔSharpe ≥ -0.02` 且 `$1k` LOYO `ΔSharpe ≥ 0.0`。
- **Track 1B（联合 `Q_v3_perp` + 执行守卫 vs Phase 33 `Q_v3_perp`，全部 4 项全过才算过线）**：
  1. 近期与 5Y `$1k` `binance_usdm` `0.08%` AI 腿被拒名义占比均 `< 3.0%`（攻克 `K_SMALLCAP_JOINT33` 标准 4！）；
  2. 近期与 5Y `$1k` `binance_usdm` `0.08%` AI 残仓小时较 Phase 33 `Q_v3_perp`（`219h / 617h`）均下降 `≥ 70%`；
  3. 双窗 `$1k / $2k` × `0.08% / 0.02% VIP0` 净夏普均 `≥ Q_v3_perp − 0.02`；
  4. 保证金率（`≥ 40%`）、降杠杆（`≤ 3`）、MDD（近期 `≥ -0.125`、5Y `≥ -0.135`）全部保持过线，累计修正 `conservative_equity` 恒等式误差 `≤ 1e-9`。

### 4.2 `K_ORTH34`（Track 2 · 第二代正交 AI 架构门槛）

- **分支 A（36d 直接升级线：`p34_blend_36d_res_regd` 对 `REGIME_D`，全部 6 项全过）**：
  1. UTC 00 `0.08%` `≥ 1.6738`（`+0.03`）或（6 时点中位 `≥ 1.226` 且 UTC 00 `≥ 1.6438`）；
  2. 6 时点最差 `≥ 0.959`；
  3. `0.15%` 压力档 `≥ 1.4624`；
  4. 日线 MDD `≥ -0.130`、三组极差 `≤ 0.18`、年化换手 `≤ 65×`；
  5. 剔除 `Δ_year` 最大单年后 LOYO `ΔSharpe ≥ 0.0`；
  6. 与 `T3_ASVOL` 日收益 `|ρ| ≤ 0.25`。
- **分支 B（波动率正交腿线：单腿机制 4 项 + `70/30` 叠加准入 5 项全过）**：
  - **机制体检（`p34_blend_36d_vorth_regd`）**：① 预测与 `vol_168h` 截面绝对相关中位较 `REGIME_D` 下降 `≥ 0.30`；② 与 `REGIME_D` 日收益相关 `|ρ| ≤ 0.65`（或 18 格预测相关中位 `|ρ| ≤ 0.60`）；③ 控制 `LGBM + MLP` 后 18 格偏秩相关中位 `> 0` 且正格 `≥ 12 / 18`；④ 单腿 `0.08%` 净夏普 `≥ 0.70` 且 6 时点中位 `≥ 0.65`。
  - **叠加准入（`p34_blend_regd_vorth_7030` 对 `REGIME_D`）**：① 6 时点中位 `> 1.206` 且最差 `≥ 0.959`；② UTC 00 `0.08%` `≥ 1.6438`（或 MDD 改善 `≥ 0.01` 且夏普 `≥ 1.62`）；③ `REGIME_D` 最惨 10% 错单日（192 天）累计净收益改善 `> 0`；④ LOYO `ΔSharpe ≥ 0.0`；⑤ `|ρ| vs T3 ≤ 0.25`。

### 4.3 `K_PAPER_V2_34`（Track 3 · 离线模拟盘 v2 工程准入门槛）

全部 5 项必须全过：① AST/正则安全扫描 0 违规；② `src/paper/` 0 字节变动；③ 离线 `--smoke-test` 对 3 支柱纯永续 `\$1k` 与 4 支柱 `\$2k` 全通；④ 双影子账本逐小时会计恒等式误差 `≤ 1e-10`；⑤ 哈希链篡改拦截、manifest 绑定与 `--replay-booked` 幂等重放全部通过。

---

## 5. 强制测试与交付清单

1. **三套新测试文件**（全部纳入 `scripts/compare_phase34.py` 的 `CRITICAL_GLOBS`）：
   - `tests/test_phase34_smallcap_exec.py`：覆盖 `affordability_mode` 因果反泄漏（篡改 `open[i]/close[i]` 0 变化）、高资金退化逐位等价、BTC `\$100 / 0.001` 跳过与同侧再分配不越 `max_single_weight` / 不阻塞平仓、联合层透传与故障注入；
   - `tests/test_phase34_orth_arch.py`：覆盖 `xsec_struct.py` 8 维与 `alpha_lab/residuals.py` 逐位一致（`<= 1e-12`）、篡改未来 K 线/基差 0 变化、`cs_vol_orth` 截面零均值与零 `vol_168h` 协方差、折缓存指纹区分、36d `mlp_multitask` 闭式参数量核验与 `TRADING_FAST_FIT=0 vs 1` 逐位回归；
   - `tests/test_phase34_paper_v2.py`：覆盖 AST/正则安全边界锁、3/4 支柱动态腿、离散过滤器与 `0.02%` VIP0 触价回退恒等式、`lgbm / mlp / blend` 冻结校验与防篡改、离线冒烟与 `--replay-booked` 幂等。
2. **正式报告与产物**：
   - `reports/joint/phase34_smallcap_orth_paperv2/{comparison.md,comparison.json,comparison.version.json,exec_matrix.json,fast_fit_parity_p34.json}`；
   - 更新 `reports/indep_ai/dsr_audit/summary.{md,json}`；
   - `outputs/_gate1/p34.json`（在冻结提交的干净游离 HEAD worktree 上实跑 Gate 1 v4，`0 failed / 0 skipped`，Ruff 维持基线 6 条 B905）；
   - 全量 `uv run pytest -q`（记录通过数与历史跳过数，退出码 0）；
   - 收口文档：`docs/PHASE34_REGISTER.md`、`docs/PHASE34_SUMMARY.md`、`PROGRESS.md`（严格 `< 1,000` 行）、`AGENTS.md`；推送 `origin/feat/p34-smallcap-exec-orth-paperv2`（**不合并 `main`**）。
