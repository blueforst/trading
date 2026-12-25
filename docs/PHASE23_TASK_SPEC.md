# Phase 23 任务规格书：开发窗合规参照补齐、Batch 2 正交扩维与异构预测融合

> 拟定日期：2026-12-24 ｜ 角色：研发团队 → GLM（执行侧）
> 分支规划：先将 `fix/p22-engineering-hardening`（`f789fb14d`）以 `--no-ff` 合入 `main`，再从新 `main` 切出 `feat/p23-batch2-orthogonal-alpha`
> 封存红线：全程仅读取 `2020-01-01 ~ 2026-05-31 23:00 UTC` 开发与内部验证池；`2026-06-01` 起封存盲测集与 `2026-12-01` 起实盘前瞻封存区**零读取**；所有正式实验**零调参、各只跑一次**。

---

## 1. 研发团队对 Phase 22 / Phase 22-FIX（`f789fb14d`）与 Phase 22-A 的正式裁决

### 1.1 批准合入 `fix/p22-engineering-hardening`（`f789fb14d`）到 `main`
- 经核验，第三轮返工交付提交 `f789fb14d`（基于 `feat/p22-execution-stability` `4490072`、祖先为 `main` `bca47cb`）已关闭全部 P0/P1 阻断项与三轮复验问题：
  - 锁定底座（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）**零改动**；
  - 正式 Gate 1 v4 记录（提交 `618b883`）：**2,371 passed、0 failed、0 error、0 skip**，必测 26 文件 519 ID 全过，含 6 条反泄漏用例，Ruff 仅锁定区 `src/judge/` 既有 6 条 B905；全量档 2,371 passed + 107 skipped（全部为合规元数据守卫拦截的跨窗历史复现）；Linux 无 torch 环境 552 passed / 5 skipped；
  - 原盘只读核对 `data_ext/batch2/` 四个源 18,064 个文件完好，`--check-raw` 与 `--check-publication` 均退出码 0、零写盘；
  - 78 格执行稳定性账本开发期账务误差 ≤ `2.84e-14`，连续/受限 206 条账本全覆盖事后敞口观测已落盘。
- **裁决**：批准将 `origin/fix/p22-engineering-hardening`（`f789fb14d`）以 `--no-ff` 合入 `main`（一次性带入 Phase 22 + Phase 22-FIX）。

### 1.2 对 Phase 22-FIX（含第三轮）全部待批准项的逐条裁决
1. **T3 相关性缺证（最高优先）**：**批准在本阶段 Step 1 补跑唯一一场物理止于 `2026-05-31 23:00 UTC` 的纯开发窗 `T3_ASVOL`（`p23_ref_t3_dev`）**。因 `src/data/panel_builder.py:read_panel` 使用通配符扫描目录内全部月度分区，不得直接指向含 `2026-06 ~ 2026-11` 文件的 `data/panel/`；必须先经 `src/joint/data_ext_adapter.py` 导出物理只含 `≤ 2026-05-31 23:00 UTC` 的独立目录 `outputs/p23_dev_t3_panels/{panel,spot_panel,metrics_panel}/`（每表落盘前后均断言 `max(timestamp) < DEV_SEALED_FROM`），再运行 `p23_ref_t3_dev`（`start: 2022-11-01`, `end: 2026-05-31 23:00:00`, `oos_start: 2023-12-01`, `oos_end: 2026-05-31 23:00:00`），核验通过后将其三件文件的 `(size, sha256)` 写入 `src/indep_ai/compare_p9.py:RULE_DEV_SOURCES["p23_ref_t3_dev"]`，合规恢复 Phase 23 的 G2 第 5 项判定。历史旧报告与 `p9_ctrl_t3_acct_svol` 一律不改写。
2. **`boundary_version: strict_v2`**：代码默认值维持 `legacy`（保历史复现锁）；**Phase 23 起全部新训练配置强制显式开启 `model.params.boundary_version: strict_v2`**。
3. **旧折缓存标记（28 场 + 暂缓 `S0` 136 个）**：**不批准**事后离线补标，按 `FOLD_CACHE_FORMAT = 3` 整体退役；Phase 23 起全部新训练按格式 3 落盘。
4. **Batch 2 读路径与发布核验**：高频读取维持便宜闸门（不默认全量哈希），**确立正式约定**：本阶段下游导出 Batch 2 开发特征面板之前，必须先执行一次 `ingest_batch2.py --check-publication`（退出码 0 才放行）。
5. **无配置快照旧目录与历史档 107 条跨窗用例**：维持 `historical` 缺证跳过，不篡改历史文件、不补跑跨窗旧实验。
6. **并行测试与诊断开关**：维持 `-n 3 --dist loadgroup`（`PYTEST_MAX_WORKERS=3`）与 `PYTEST_GPU_MEM_LOG` 默认关闭；每次无窗口计划任务结束后必须立即注销（`schtasks /Delete`）。
7. **连续路径事后敞口观测**：`trading.execution_watch` 代码默认保持 `false`，**Phase 23 全部新评估配置强制显式开启 `trading.execution_watch: true`**，确保从零开始具备全覆盖敞口审计证据。

### 1.3 对 Phase 22-A（Batch 2 数据）五条待办的正式裁决
1. **源 1 溢价并入口径**：选用 **Batch 1 月度归档 + REST 回补**（即既有 `aux_panel` 同源口径，保留集中在 2026-05 的 27,696 行回补记录），由 `src/joint/data_ext_adapter.py` 统一导出到独立目录 `outputs/p23_dev_batch2_panel/`（硬断言 `max(timestamp) < DEV_SEALED_FROM`），**绝不改写 `outputs/p13a_dev_panels/`**。
2. **缺失的 2 个归档**（`AIGENSYNUSDT 2026-04`、`JUPUSDT 2024-01`，共 40 行 / 12.47M 行）：**不补 REST**，保留缺失并记录在适配器审计 JSON 中。
3. **DefiLlama 滞后**：主实验维持 **严格滞后 1 个完整自然日（T−1）**，并在 Track 0 增加一次**零训练 T−2 滞后敏感性对照**。
4. **`PHASE22A_REGISTER.md` 追加 1 的工程口径**：4 模块布局、Coinbase 173 页、DefiLlama 内存日期截断、11 个市场级特征、源 1 非正不计坏值——**全部确认**。

---

## 2. Phase 23 核心科学假说与研究背景

综合 Phase 21、Phase 22-A 与 Phase 22 的全部证据：
1. **28 维信息天花板已被两次独立证伪**：截至 Phase 22（72 场 / 216 序列），DSR 试验池有效试验数 `n_eff = 2.7786`（Phase 21 为 `2.8049`），在旧 28 维面板上改损失、改执行路径、改六时点选轮都无法创造独立 Alpha 维度。
2. **Phase 22 明确了执行与极差规律**：
   - P0-A 证明 61%–73% 的种子分叉来自预测分数在离散开仓门槛附近抖动并被状态机滞后放大；
   - **B 路径（六时点 1/6 预算账户）在 1,000U / 10U 下拒单率高达 21.7%–38.7%**，证伪其作为 1,000U 小资金实盘底座的可行性；
   - **D 路径（部分调仓 `resize_fraction = 0.5`）**与 **六时点联合训练（`R1` 极差 `0.045`、`R2` 净夏普 `1.371` / 近期 `1.815` / 6 相位下限 `0.904`）**成为本轮主骨架；注意 `db03` 训练的 `R1/R2` 硬切 `db06` 会显著退化，本轮**严禁跨执行档硬切**，统一在 `db03`（A 路径与 D 路径）评估。
3. **研发团队对 `batch2_audit.json` 与 21 折历史账本的深度复盘得出三条新假说**：
   - **假说 H1（因果 Regime 风险缩放，Track 0）**：完整拆开 Low / Mid / High 三分位后，11 个市场级特征中只有 **A 类 4 个**在 4 条策略上一致单调/尾部强分离——`+stable_mcap_chg_30d`（4/4 严格递增，平均 SR `0.76 → 1.12 → 1.93`）、`+btc_iv_rv_spread`（3/4 严格递增，`0.67 → 0.79 → 1.91`）、`+btc_dvol_chg_24h`（4/4 High 爆发，`0.83/0.67 → 2.01`）、`-cb_btc_vol_share_24h`（4/4 High 坍塌，`1.65/1.64 → 0.53`）；其余（Coinbase 溢价倒 U、DVOL 水平正 U）均为非单调陷阱，**必须排除**。市场级特征在截面去均值（`cs_demean`）模型中加性主效应恒为 0，其第一顺位作用点是**组合级风险预算缩放**。
   - **假说 H2（精简去共线正交扩维，Track 1）**：源 1 原始 `prem_mean_24h`（对 `fund_sum_24h` ρ=+0.878）与 `prem_range_24h`（对 `hl_mean_24h` ρ=+0.783）高度共线，严禁直接照搬（避免重演 `P13_F2` / `A0` / `A1` 覆辙）。改用去共线后的**微结构基差压力比** `prem_range_rel_hl` 搭配正交的 `prem_z_168h`、`prem_chg_24h`（`Pack P`），并单列 `Pack M`（A 类 4 维 + `dvol_avail`），在 **LightGBM**（天然擅长 `Regime × 币种因子` 条件分裂）与 **六时点成本感知 MLP** 上分别以 `strict_v2` 纯净 28 维基线做受控消融，直接检验 `N_eff` 能否首次实质突破 `2.80`。
   - **假说 H3（异构预测级融合，Track 2）**：21 折实证显示 LightGBM（组内相关 `0.877`、6 相位下限 `1.099`）与 MLP 家族（组内相关 `0.65–0.68`）之间的跨族日收益相关性仅 **ρ ≈ 0.55**。在进入状态机之前做**决策时点截面标准化 50/50 预测级融合**，可同时实现：反相噪声抵消降换手、种子极差压至 `< 0.15`、6 相位下限抬升至 `≥ 0.90` 并冲刺双参照 G2 六项全过。

---

## 3. 架构隔离与工程规格

### 3.1 严格模块边界（锁定区与 `dataset.py` 均零改动）
- **禁止修改**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **数据导出层（仅在 `src/joint/data_ext_adapter.py`）**：
  1. `build_p23_dev_t3_panels(data_ext, out_dir)`（入口 `scripts/build_p23_dev_panels.py --target t3`）：导出 `outputs/p23_dev_t3_panels/{panel,spot_panel,metrics_panel}/`，时间范围 `2022-11-01 00:00 ~ 2026-05-31 23:00 UTC`，每表落盘前后均断言 `max(timestamp) < DEV_SEALED_FROM`，审计落 `reports/joint/phase23_dev_panels/t3_adapter_audit.json`；
  2. `build_p23_dev_batch2_panel(data_ext, dev_panel_dir, out_dir)`（入口 `scripts/build_p23_dev_panels.py --target batch2`）：执行前先调用 Batch 2 `--check-publication` 同口径内容校验（不通过直接报错退出）；导出 `outputs/p23_dev_batch2_panel/` 两张只读 Parquet：
     - `per_symbol_1h.parquet`：按 `(symbol, timestamp)` 对齐 `outputs/p13a_dev_panels/panel/`，源 1 溢价取自 Batch 1 月度归档 + REST 回补（与 `aux_panel` 同源，断言两边共有行最大绝对差 0），计算严格因果的 `[t-168h, t-1h]` 衍生列：`prem_z_168h`、`prem_chg_24h`、`prem_range_rel_hl`；
     - `market_1h.parquet`：按 `timestamp`（1H UTC 整点）对齐的 A 类 4 维市场级特征 + `dvol_avail` 掩码 + DefiLlama T−2 对照列 `stable_mcap_chg_30d_lag2d`，每列严格满足 `max(available_time - t) <= 0`（小时频源取 `[t-1h, t)` 已闭合 K 线；DefiLlama T−1 取 `snap_date <= t.date() - 1d`；T−2 取 `snap_date <= t.date() - 2d`；Deribit `2021-03-24 00:00 UTC` 之前保持 `NaN` 且 `dvol_avail = 0.0`，不回填）。
     - 落盘前后均断言 `max(timestamp) < DEV_SEALED_FROM`，审计落 `reports/joint/phase23_dev_panels/batch2_adapter_audit.json`。
- **独立 AI 线新模块（AST 双向隔离，严禁 import `src.data_ext` / `src.joint`）**：
  - `src/indep_ai/batch2_features.py`：只读加载 `outputs/p23_dev_batch2_panel/`（读入时硬断言 `max(timestamp) < DEV_SEALED_FROM`），按 `(timestamp, symbol)` 与样本表对齐，提供：
    1. Track 1 特征拼接器（默认关闭 `window.batch2_feature_groups: null`，可选子集 `["pack_p"]` / `["pack_p", "pack_m"]`；在 `pipeline.py` 中对构建好的 `SampleTable` 做列追加，**零改动 `dataset.py`**；折内仅用拟合段拟合 `TableScaler`，整折无法估计的列置 `0.0` 并登记）；
    2. Track 0 严格因果滚动分位 Regime 缩放序列生成器；
  - `src/indep_ai/blend.py`：Track 2 异构预测级融合模块（默认关闭；只读两个已校验源运行的组级预测 `predictions_<g>.parquet`，支持 `--blend-preds DIR_A DIR_B`）；
  - `src/indep_ai/compare_p23.py` + `scripts/compare_phase23.py`：Phase 23 横向对比与 Gate 1 v4 校验入口（复用 Phase 22-FIX v4 记录格式）。

### 3.2 事前锁定数学公式（零自由参数、零调参）

#### (A) `prem_range_rel_hl` 与 Pack P 自动准入规则（Pre-Check）
在决策时点 `t`，仅用已闭合的 `[t - 24h, t - 1h]` 24 根 1H 槽位（`prem_range_24h` 与 `hl_mean_24h` 各自有效槽位均需 ≥ 16，否则 `NaN`）：
$$\text{prem\_range\_rel\_hl}(t, i) = \text{clip}\!\left(\ln\!\frac{\text{prem\_range\_24h}(t, i) + 10^{-6}}{\text{hl\_mean\_24h}(t, i) + 10^{-4}},\; -6.0,\; 2.0\right)$$
- **开工前只读 Pre-Check**（入口 `scripts/check_phase23_pack_p.py` → `reports/indep_ai/phase23_orthogonal_alpha/pack_p_precheck.{md,json}`）：在 21 折开发窗日度截面上计算 `prem_range_rel_hl` 对现有 28 维特征的 `max |Spearman ρ|` 及对 `ret_24h_res` 的 21 折截面 Rank IC（全期 / 三时代 / NW t-stat）。
- **机械准入规则（零人工干预）**：若 `max |ρ| ≤ 0.45`，则 `Pack P` 锁定为 3 维 `[prem_z_168h, prem_chg_24h, prem_range_rel_hl]`；若 `max |ρ| > 0.45`，则自动剔除该列、`Pack P` 锁定为 2 维 `[prem_z_168h, prem_chg_24h]`，并追加写入 `docs/PHASE23_REGISTER.md`。

#### (B) Track 0 · 因果 Regime 风险缩放（`trading.regime_scale_mode`，默认 `"off"`）
- 四个带符号正交指标：
  $$x_{1,t} = +\text{stable\_mcap\_chg\_30d}_t,\quad x_{2,t} = +\text{btc\_iv\_rv\_spread}_t,\quad x_{3,t} = +\text{btc\_dvol\_chg\_24h}_t,\quad x_{4,t} = -\text{cb\_btc\_vol\_share\_24h}_t$$
- 在每个决策时刻 `t`（各相位各自只在与 `t` 相同 UTC 小时的历史日度序列上取样，确保 6 相位敏感性各自严格因果），取严格早于 `t` 的历史窗口 `[t - 365d, t - 1d]` 内该指标的全部有限观测 $\{x_{j,\tau}\}_{\tau=1}^{n_{j,t}}$：
  - 若 $n_{j,t} < 90$ 或 $x_{j,t}$ 为 `NaN`，则指标 $j$ 在时刻 `t` 不参与；
  - 否则计算严格因果经验百分位：
    $$p_{j,t} = \frac{\sum_{\tau} \mathbf{1}[x_{j,\tau} < x_{j,t}] + 0.5\sum_{\tau}\mathbf{1}[x_{j,\tau} = x_{j,t}]}{n_{j,t}} \in [0, 1]$$
  - 合成得分：若参与指标数 $|J_t| \ge 2$，则 $R_t = \frac{1}{|J_t|}\sum_{j \in J_t} p_{j,t}$；否则取中性值 $R_t = 0.5$。
- 缩放系数 $m_t$（在 `backtester.py:map_targets` 内乘在组合波动缩放目标上，位于 `net_exposure_cap` / `leverage_scale` / `order_review` 硬约束之前）：
  - `defensive`（`R0_DEF`）：$m_t = \text{clip}(0.50 + 1.00 \cdot R_t,\; 0.50,\; 1.00)$
  - `symmetric`（`R0_SYM`）：$m_t = 0.60 + 0.65 \cdot R_t \in [0.60, 1.25]$
- 关闭（`"off"`）时 `backtester.py` 与 Phase 22-FIX 逐字节一致。

#### (C) Track 2 · 异构预测级融合（`src/indep_ai/blend.py`）
给定两个独立源运行的同组预测 `A`（LGBM）与 `B`（六时点 MLP），在每个决策时刻 `t` 的共同有效币池成员集合 $V_t$（要求 $|V_t| \ge 4$ 且两侧截面标准差均 $> 10^{-8}$，否则跳过该时点不发新信号、已有持仓顺延）：
$$z^{(A)}_{t,i} = \frac{s^{(A)}_{t,i} - \mu^{(A)}_t}{\sigma^{(A)}_t},\quad z^{(B)}_{t,i} = \frac{s^{(B)}_{t,i} - \mu^{(B)}_t}{\sigma^{(B)}_t},\quad \bar{\sigma}_t = \frac{\sigma^{(A)}_t + \sigma^{(B)}_t}{2}$$
$$s^{\text{blend}}_{t,i} = \bar{\sigma}_t \cdot \left(0.5\,z^{(A)}_{t,i} + 0.5\,z^{(B)}_{t,i}\right)$$
- 纯单时间戳横截面算子，零跨时统计量、零新增超参；
- 融合后的 `predictions_<g>.parquet` 写进本场输出目录（附双源路径与 SHA-256 校验），直接送入统一 P0 执行基线（`db03` 执行档，分别跑 A 路径连续、D 路径 `resize_fraction=0.5` 连续及 1,000U / 5U & 10U 离散检验）。

---

## 4. 实验矩阵与执行顺序（完整配置见 `phase23_matrix.yaml`）

1. **Step 0**：合入 `fix/p22-engineering-hardening`（`f789fb14d`）到 `main`（`--no-ff`），跑日常快速回归与 Ruff，推送 `main`，切出 `feat/p23-batch2-orthogonal-alpha`，落盘事前登记 `docs/PHASE23_REGISTER.md`。
2. **Step 1（底座与合规参照，CPU ~15 分钟）**：
   - 先执行 `ingest_batch2.py --check-publication`（须退出码 0）；
   - 导出 `outputs/p23_dev_t3_panels/` 与 `outputs/p23_dev_batch2_panel/`；
   - 运行纯开发窗 `T3_ASVOL`（`p23_ref_t3_dev`，`2023-12-01 ~ 2026-05-31`），核验通过后将三件文件身份登记入 `RULE_DEV_SOURCES`；
   - 运行只读 Pre-Check `scripts/check_phase23_pack_p.py`，按 `max |ρ| ≤ 0.45` 自动锁死 `Pack P` 维数。
3. **Step 2 · Track 0（零重训因果 Regime 缩放，CPU ~10 分钟）**：
   - 6 个受控回放格（`G2-0-new`、`D-G3F3`、`R2-db03` × `R0_DEF` / `R0_SYM`）+ 2 个 DefiLlama **T−2 滞后敏感性**格（`D-G3F3` × `R0_DEF` / `R0_SYM`）+ 1 份**全窗事后分位 vs 因果滚动分位衰减审计**。
   - **Track 0 停止判据**：若 3 个锚点在 `R0_DEF` 与 `R0_SYM` 上的配对 Bootstrap 净夏普差全部跨 0 且中位增量 ≤ 0，则证伪因果宏观择时、Track 2 不叠加 Regime 缩放。
4. **Step 3 · Track 1（精简正交扩维受控训练，`strict_v2` + `FOLD_CACHE_FORMAT=3`）**：
   - 全部 6 场训练统一显式开启 `boundary_version: strict_v2`、统一 P0 执行基线、`trading.execution_watch: true`、`run.fold_cache: true`、`diagnostics.training_curves: true`：
     - **CPU 树模型（3 场，约 18 分钟）**：`p23_lgbm_base_v2`（28 维）、`p23_lgbm_p`（28 + Pack P）、`p23_lgbm_pm`（28 + Pack P + Pack M）；
     - **GPU 六时点成本感知 MLP（3 场，`--workers 3`，顺序执行约 3.0 小时）**：`p23_mlp_base_v2`（28 维）、`p23_mlp_p`（28 + Pack P）、`p23_mlp_pm`（28 + Pack P + Pack M）——每场保留 `R1`（Huber 选轮）与 `R2`（`--reuse-alt` 并行交易选轮，零重训）两套评估，并在 `db03` 下零重训补跑 **D 路径（`resize_fraction = 0.5`）**与 **1,000U / 5U & 10U** 离散复核。
5. **Step 4 · Track 2（异构预测级融合，零重训，CPU ~10 分钟）**：
   - 必跑（纯 28 维 `strict_v2` 跨族融合）：`p23_blend_base_v2_r1`（`p23_lgbm_base_v2` + `p23_mlp_base_v2` R1）、`p23_blend_base_v2_r2`（`p23_lgbm_base_v2` + `p23_mlp_base_v2` R2），各自跑 `db03` A 路径、D 路径及 1,000U (5U/10U) 离散复核；
   - 条件触发（仅当 Track 1 中任一家族的最佳 Batch 2 版本相对其自身 `strict_v2` 28 维基线满足：基准档全期 ΔSharpe 点估计 `> 0` 且近 10 折净夏普 `≥ 0.80`）：跑 `p23_blend_b2_r1` / `p23_blend_b2_r2`（若只有一个家族达标，另一侧用该家族 `strict_v2` 28 维基线；两家族均未达标则**不触发、不补跑**）；
   - 条件触发（仅当 Track 0 达标时）：在 Track 2 胜出融合上叠加 1 次胜出 Regime 模式（`p23_blend_regime`）；未达标则不触发。

---

## 5. 验收门槛、DSR 破壁检验与停止条件

1. **G2 六项核心门槛（双参照并列，采用 `p23_ref_t3_dev` 合规恢复第 5 项！）**：
   - 正式参照：`p13a_base`；新基线：P0 重放 `p18_or_g2_0`（同时附对各自 `strict_v2` 28 维基线的同口径配对 Bootstrap）；
   - 六项全部按 `eval_common.py:g2_core_checks` 判定（ΔSharpe ≥ +0.15、近 10 折 ≥ 0.80、种子极差严格低于参照、换手 ≤ 90×、与 `p23_ref_t3_dev` 在 `2023-12 ~ 2026-05` 的 `|ρ| ≤ 0.20`、Gate 1 v4 通过且封存合规）。
2. **四项观察指标（只观察，用于研发团队决策是否进入盲测解封评审）**：
   - **第 7 项 DSR**：中位集成组 `DSR(N_eff) ≥ 0.95`（另报 3/3 全过与 `DSR(N_raw)`），并专项披露**加入 Phase 23 后的试验池 `N_eff` 变化**（核心看能否实质突破 72 场停滞的 `2.78` 平台）；
   - **6 相位下限**：≥ `0.90`；
   - **1,000U 可执行稳健性**：5U / 10U 离散情景下拒单名义占比 `< 1.0%`、相对连续净夏普回撤 `≤ 0.10`、全覆盖事后敞口观测完整入表；
   - **0.15% 压力档、Maker 档、三段时代（重点看 2022-12 ~ 2023-11 低波期）与三大崩盘切片**。
3. **配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间）**：
   - Track 0：各锚点 `R0_DEF − Base`、`R0_SYM − Base`、`T−2 − T−1`；
   - Track 1：各家族 `Pack P − Base_v2`、`Pack PM − Base_v2`、`Pack PM − Pack P`、`strict_v2 − legacy`（同 28 维对照）；
   - Track 2：`Blend − LGBM`、`Blend − MLP`、`Blend_D − Blend_A`、`Blend_B2 − Blend_28d`（如触发）。
4. **硬停止条件**：
   - 任何面板导出/读入越过 `2026-06-01 00:00 UTC` 或未来扰动测试（含 `batch2_features.py` 与 `regime_scale`）非零偏差 → 立即中止；
   - 锁定区或 `src/indep_ai/dataset.py` 出现任何改动、AST 隔离失败、或任一账本归一化恒等式误差 `≥ 1e-9` → 立即中止；
   - 本阶段**绝不解封 `2026-06-01 ~ 2026-11-30` 封存盲测集**；即使出现双参照 6/6 候选，也只写入「复核提名名单」，留研发团队书面评审后另行立项解封。
