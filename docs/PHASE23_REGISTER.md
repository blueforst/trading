# Phase 23 事前登记：开发窗合规参照补齐、Batch 2 正交扩维与异构预测融合

> 登记时间：2026-12-24（开工前，先于任何业务代码、面板导出、训练与回放）｜基线提交：`3f133d962278f21ce229812b116fe3ba28f80bdd`
> （`fix/p22-engineering-hardening` 的 `f789fb14d36b6f55ac39ac406e448871ab9a035e` 以 `--no-ff` 并入后的 `main`，树与 `f789fb1` 逐字节相同）｜
> 分支：`feat/p23-batch2-orthogonal-alpha`。
> 设计依据：研发团队随任务下达的《Phase 23 任务规格书》（原件入库为 `docs/PHASE23_TASK_SPEC.md`）、事前登记的实验矩阵
> `phase23_matrix.yaml`（原件入库为 `docs/phase23_matrix.yaml`）与执行指令 `PHASE23_README_GLM_PROMPT.md`（原件入库为
> `docs/PHASE23_README_GLM_PROMPT.md`；三份内容逐字不改）。
> 本文件把研发团队的裁决、锁定公式、实验矩阵、条件触发规则、停止条件与验收口径逐项抄录进仓库，并单列工程侧为落地而取的口径；
> 开工后只在文末「追加记录」里补记，不改写上面的登记项。
> 登记之前工程侧只做过只读核对（任务书引用数字对入库汇总的核对、代码接线点的阅读、一次开发窗内的量纲抽查），没有训练、没有回放、
> 没有计算过任何一个新特征的 IC 或相关系数。

## 0. 研发团队的正式裁决（任务书第 1 节，开工前已生效）

### 0.1 Step 0 的执行事实（2026-12-24）

- `main`（`bca47cb`）是 `f789fb1` 的祖先；`--no-ff` 合并提交 `3f133d9`（父提交 `bca47cb` + `f789fb1`，树 `c610f18…` 与 `f789fb1` 逐字节相同），
  一次带入 Phase 22 与 Phase 22-FIX 的 38 个提交。
- 合并后的日常快速回归 `uv run pytest -m "not slow and not historical" -n 3 --dist loadgroup -q`：**1770 passed / 87.41 秒**（命令行 Normal 优先级）；
  `uvx ruff check`：6 条 B905，全部在锁定区 `src/judge/`（`backtester.py` 3 条、`portfolio.py` 3 条）。已推送 `origin/main`（`bca47cb..3f133d9`）。
- 开工前本机检查：非系统计划任务 17 个，全部是声卡 / 显卡 / 系统组件自带，没有 `p22fix_*` 或任何项目相关的残留；没有在跑的 Python 进程；GPU 空闲。
- 研究分支 `feat/p23-batch2-orthogonal-alpha` 自 `3f133d9` 切出。

### 0.2 对 Phase 22-FIX（含第三轮）全部待批准项的逐条裁决（照录）

1. **T3 相关性缺证（最高优先）**：批准在本阶段 Step 1 补跑**唯一一场**物理止于 `2026-05-31 23:00 UTC` 的纯开发窗 `T3_ASVOL`（`p23_ref_t3_dev`）。
   不得直接指向含 `2026-06 ~ 2026-11` 文件的 `data/panel/`；必须先经 `src/joint/data_ext_adapter.py` 导出物理只含 `≤ 2026-05-31 23:00 UTC` 的独立目录
   `outputs/p23_dev_t3_panels/{panel,spot_panel,metrics_panel}/`（每表落盘前后均断言 `max(timestamp) < DEV_SEALED_FROM`），再运行
   `p23_ref_t3_dev`（`start: 2022-11-01`、`end: 2026-05-31 23:00:00`、`oos_start: 2023-12-01`、`oos_end: 2026-05-31 23:00:00`），
   核验通过后将其三件文件的 `(size, sha256)` 写入 `src/indep_ai/compare_p9.py:RULE_DEV_SOURCES["p23_ref_t3_dev"]`，合规恢复 Phase 23 的 G2 第 5 项判定。
   历史旧报告与 `p9_ctrl_t3_acct_svol` 一律不改写。
2. **`boundary_version: strict_v2`**：代码默认值维持 `legacy`（保历史复现锁）；Phase 23 起全部新训练配置强制显式开启
   `model.params.boundary_version: strict_v2`。
3. **旧折缓存标记（28 场 + 暂缓 `S0` 136 个）**：不批准事后离线补标，按 `FOLD_CACHE_FORMAT = 3` 整体退役；Phase 23 起全部新训练按格式 3 落盘。
4. **Batch 2 读路径与发布核验**：高频读取维持便宜闸门（不默认全量哈希）；正式约定：本阶段下游导出 Batch 2 开发特征面板之前，
   必须先执行一次 `ingest_batch2.py --check-publication`（退出码 0 才放行）。
5. **无配置快照旧目录与历史档 107 条跨窗用例**：维持 `historical` 缺证跳过，不篡改历史文件、不补跑跨窗旧实验。
6. **并行测试与诊断开关**：维持 `-n 3 --dist loadgroup`（`PYTEST_MAX_WORKERS=3`）与 `PYTEST_GPU_MEM_LOG` 默认关闭；
   每次无窗口计划任务结束后必须立即注销（`schtasks /Delete`）。
7. **连续路径事后敞口观测**：`trading.execution_watch` 代码默认保持 `false`；Phase 23 全部新评估配置强制显式开启
   `trading.execution_watch: true`，确保从零开始具备全覆盖敞口审计证据。

### 0.3 对 Phase 22-A（Batch 2 数据）五条待办的正式裁决（照录）

1. **源 1 溢价并入口径**：选用 Batch 1 月度归档 + REST 回补（即既有 `aux_panel` 同源口径，保留集中在 2026-05 的 27,696 行回补记录），
   由 `src/joint/data_ext_adapter.py` 统一导出到独立目录 `outputs/p23_dev_batch2_panel/`（硬断言 `max(timestamp) < DEV_SEALED_FROM`），
   **绝不改写 `outputs/p13a_dev_panels/`**。
2. **缺失的 2 个归档**（`AIGENSYNUSDT 2026-04`、`JUPUSDT 2024-01`，共 40 行）：不补 REST，保留缺失并记录在适配器审计 JSON 中。
3. **DefiLlama 滞后**：主实验维持严格滞后 1 个完整自然日（T−1），并在 Track 0 增加一次零训练 T−2 滞后敏感性对照。
4. **`PHASE22A_REGISTER.md` 追加 1 的工程口径**：4 模块布局、Coinbase 173 页、DefiLlama 内存日期截断、11 个市场级特征、
   源 1 非正不计坏值——全部确认。

## 1. 背景与基线事实（开工前对入库文件逐项核实）

- **DSR 试验池**（`reports/indep_ai/dsr_audit/summary.json`，2026-12-22 生成，阶段标注 Phase 9 ~ 22）：72 场 × 各自的集成组、`n_raw` 216、
  `n_eff` 2.778605、`sr_var_daily` 3.0744e-04；期望最大夏普（年化）按 `n_raw` 0.9348、按 `n_eff` 0.2664。任务书第 2 节引用的
  `72 场 / 216 序列 / 2.7786` 一致（Phase 21 为 70 场 / 210 / 2.8049）。
- **Phase 22 横向对比**（`reports/indep_ai/phase22_execution_stability/comparison.json`，2026-12-23 用提交 `618b883` 上的 Gate 记录重新生成）：
  `R2-db03` 基准档跨组中位净夏普 1.3709、近期（2023-12 ~ 2026-05）1.8146、6 相位下限 0.9043；`R1-db03` 种子组极差 0.0453、6 相位下限 0.8490；
  `R1-db06` / `R2-db06` 的 6 相位下限 0.5702 / 0.2549（`db03` 训练的 R1 / R2 硬切 `db06` 显著退化）；`G2-0-new` 1.1624（预测来源 `p18_or_g2_0`）、
  `D-G3F3` 1.3675（格 `p22_d_g3f3`）；78 格账务恒等式最大误差 2.84e-14。任务书引用的 `R1 极差 0.045、R2 净夏普 1.371 / 近期 1.815 /
  6 相位下限 0.904` 一致。T3 相关性一栏全部为空：`p9_ctrl_t3_acct_svol` 登记的数据右端 `2026-11-30` 越过开发窗，G2 第 5 项暂停判定
  （`B-T2` / `R1-db03` 记在待复核）——这就是裁决 0.2.1 要补的缺口。
- **P0-A**：种子分叉主要在「分数过开仓门槛」这一步被放大（`G3F3` 三个种子两两组合合计 3 / 3 对判读一致；这一步占新起段的 66.4%、
  分歧天数的 76.2%、绝对权益差的 73.6%）。
- **1,000 U 受限格**：B 路径在 10 U 下拒单名义占请求的 31.37%（`G3F3`）/ 38.72%（`G2`），5 U 下 2.99% / 4.34%。
- **Batch 2 在盘**：`data_ext/batch2/` 下 18,064 个文件（含 `_state.sqlite`、`_manifest/`、`raw/` 与四个数据集）。
- **Phase 22-A 审计**（`reports/data_ext/batch2_audit.json`）：对 28 维同源特征的最大 |Spearman|——`prem_mean_24h` 0.878（对 `fund_sum_24h`）、
  `prem_range_24h` 0.783（对 `hl_mean_24h`）、`prem_close_1h` 0.613；`prem_z_168h` 0.198、`prem_chg_24h` 0.160；市场级
  `stable_mcap_chg_30d` 0.373、`btc_iv_rv_spread` 0.210、`btc_dvol_chg_24h` 0.173、`cb_btc_vol_share_24h` 0.143。
  任务书假说 H1 引用的三分位夏普是研发团队对该文件 `regime.features` 的汇总；工程侧按入库 JSON 复核方向一致
  （例如 `stable_mcap_chg_30d` 在 4 条策略 × 3 个集成组上的 low / mid / high 均值约 0.80 / 1.14 / 1.85，任务书写 0.76 / 1.12 / 1.93，
  汇总口径略有出入）。
- **Gate 记录**：`outputs/_gate1/p22fix_rework3.json`（格式 v4，提交 `618b883`）：`2371 passed in 1197.23s`、0 failed、0 skipped。
- **代码接线点**（只读阅读，逐条在实现时再核）：
  - `WindowParams` 住在锁定的 `src/indep_ai/dataset.py`，`window` 段的键按它的字段白名单解析——`window.batch2_feature_groups`
    不能靠加字段实现（见第 4.4 节口径 K9）。
  - `backtester.map_targets` 的固定顺序是「净敞口上限 → 组合波动缩放 → 总名义杠杆上限」（规格书写的「乘在波动缩放目标上、位于硬约束之前」
    对应口径 K5）。
  - 折缓存指纹与复用签名对 `window` 段无条件整体哈希，`trading` 段的新键在关闭时逐个剔除——新键未声明时必须同样剔除（口径 K9）。
  - `RULE_DEV_SOURCES` 目前是空登记册（`{}`），有条目形状 `{文件名: {sha256, size}}`，且有测试锁着「为空」（口径 K12）。
  - Gate 1 v4 的记录与核验机制全部住在 `scripts/compare_phase22.py`，名字写死为 Phase 22（口径 K13）。
- **量纲抽查**（开发窗内一个月、四个标的，只读）：`outputs/p13a_dev_panels/aux_panel` 的溢价指数 K 线是比率量纲
  （`premium_close` 月均值约 −4.7e-04，1 小时溢价振幅均值 0.0008 ~ 0.0015），与 `hl_mean_24h`（`(high − low) / close`，月均 0.005 ~ 0.011）
  同量纲；锁定公式 (A) 的比值约 0.15、对数约 −1.9，两个平滑常数（`1e-6`、`1e-4`）与各自输入同量级。

## 2. 红线与铁律

- **锁定区零改动**：`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`。
- **双向 AST 隔离不变**：`src/indep_ai/` 不 import `src.data_ext` / `src.joint`，源码的可执行字符串常量里不出现联合层 / 数据扩展底座 / 组合层的路径记号；
  `src.data_ext` 只被 `src/joint/data_ext_adapter.py` 一个模块 import。
- **封存**：`2026-06-01 00:00 UTC` 起是封存盲测集，`2026-12-01 00:00 UTC` 起是实盘前瞻封存区。全程只读 `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`
  的开发与内部验证池；每一处导出与读入都断言 `max(timestamp) < DEV_SEALED_FROM`；本阶段**绝不解封** `2026-06-01 ~ 2026-11-30`，
  即使出现双参照 6 / 6 的候选，也只写入「复核提名名单」，留研发团队书面评审后另行立项。
- **零调参、各只跑一次**：六场新训练、全部零重训格与融合各只运行一次；看到任何结果之后不改阈值、不换种子、不追加未登记的实验。
  条件触发的格未达触发条件**严禁补跑**，达触发条件**必须跑齐**。
- **全部新行为开关代码默认值必须为关闭**：`window.batch2_feature_groups`（缺省 `null`）、`trading.regime_scale_mode`（缺省 `"off"`）、
  融合入口（缺省不走）；关闭时阶段九 ~ 二十二-FIX 的已入库结果逐字节复现，折缓存指纹与复用签名不变。
- **资源红线**：GPU 六时点成本感知 MLP 三场用 `--workers 3` **顺序逐场跑**，训练期间本卡不同时跑测试或其他训练，也不并行重 CPU 任务
  （每个子进程进程内存峰值 7.6 ~ 7.7 GB，64 GB 里只容得下一场）。
- **不能只靠删除失败用例、更改容差或改写历史报告完成验收**；skipped 不计入 passed。

## 3. 事前锁定的公式与常数（逐项抄录研发团队裁决）

### 3.1 封存与通用执行基线（`phase23_matrix.yaml` 的 `seal` 与 `common_execution_baseline`）

| 项 | 取值 |
| :--- | :--- |
| 开发池 | `2020-01-01 00:00:00` ~ `2026-05-31 23:00:00`；`sealed_from = 2026-06-01 00:00:00`；`forward_sealed_from = 2026-12-01 00:00:00`；`unseal_blind_holdout: false` |
| 执行基线开关 | `boundary_version: strict_v2`、`short_slope_fixed: true`、`deadband_post_scale: true`、`order_risk_review: true`、`order_review_conservative: true`、`execution_watch: true`、`weak_entry_filter_quantile: 0.0`、`fold_cache: true`、`training_curves: true` |
| 成本档 | 基准单边 `0.0008`；压力档 `[0.0005, 0.0008, 0.0010, 0.0015]`（另报 Maker 档） |
| `db03` 执行档 | `entry_thresh: 0.0020`、`exit_thresh: 0.0004`、`rebalance_deadband: 0.03` |
| D 路径 | `resize_fraction: 0.50` |
| 1,000 U 受限格 | `capital: 1000.0`；`min_notionals: [5.0, 10.0]`；`reduce_exempt: true`；`min_notional_strict: false` |

### 3.2 (A) `prem_range_rel_hl` 与 Pack P 自动准入规则（Pre-Check）

在决策时点 `t`，仅用已闭合的 `[t − 24h, t − 1h]` 24 根 1H 槽位（`prem_range_24h` 与 `hl_mean_24h` 各自有效槽位均需 ≥ 16，否则 `NaN`）：

$$\text{prem\_range\_rel\_hl}(t, i) = \text{clip}\!\left(\ln\!\frac{\text{prem\_range\_24h}(t, i) + 10^{-6}}{\text{hl\_mean\_24h}(t, i) + 10^{-4}},\; -6.0,\; 2.0\right)$$

- 只读 Pre-Check（入口 `scripts/check_phase23_pack_p.py` → `reports/indep_ai/phase23_orthogonal_alpha/pack_p_precheck.{md,json}`）：
  在 21 折开发窗日度截面上计算 `prem_range_rel_hl` 对现有 28 维特征的 `max |Spearman ρ|`，及对 `ret_24h_res` 的 21 折截面 Rank IC
  （全期 / 三时代 / NW t-stat）。
- **机械准入规则（零人工干预）**：`max |ρ| ≤ 0.45` → `Pack P` 锁定 3 维 `[prem_z_168h, prem_chg_24h, prem_range_rel_hl]`；
  `max |ρ| > 0.45` → 自动剔除该列、`Pack P` 锁定 2 维 `[prem_z_168h, prem_chg_24h]`；结论追加写入本登记文末。
- `Pack M`（5 维）：`stable_mcap_chg_30d`、`btc_iv_rv_spread`、`btc_dvol_chg_24h`、`cb_btc_vol_share_24h`、`dvol_avail`。

### 3.3 (B) Track 0 · 因果 Regime 风险缩放（`trading.regime_scale_mode`，默认 `"off"`）

- 四个带符号正交指标：

  $$x_{1,t} = +\text{stable\_mcap\_chg\_30d}_t,\quad x_{2,t} = +\text{btc\_iv\_rv\_spread}_t,\quad x_{3,t} = +\text{btc\_dvol\_chg\_24h}_t,\quad x_{4,t} = -\text{cb\_btc\_vol\_share\_24h}_t$$

- 在每个决策时刻 `t`（各相位各自只在与 `t` 相同 UTC 小时的历史日度序列上取样，确保 6 相位敏感性各自严格因果），取严格早于 `t` 的历史窗口
  `[t − 365d, t − 1d]` 内该指标的全部有限观测 $\{x_{j,\tau}\}_{\tau=1}^{n_{j,t}}$：
  - 若 $n_{j,t} < 90$ 或 $x_{j,t}$ 为 `NaN`，则指标 $j$ 在时刻 `t` 不参与；
  - 否则计算严格因果经验百分位：

    $$p_{j,t} = \frac{\sum_{\tau} \mathbf{1}[x_{j,\tau} < x_{j,t}] + 0.5\sum_{\tau}\mathbf{1}[x_{j,\tau} = x_{j,t}]}{n_{j,t}} \in [0, 1]$$

  - 合成得分：若参与指标数 $|J_t| \ge 2$，则 $R_t = \frac{1}{|J_t|}\sum_{j \in J_t} p_{j,t}$；否则取中性值 $R_t = 0.5$。
- 缩放系数 $m_t$（在 `backtester.py:map_targets` 内乘在组合波动缩放目标上，位于 `net_exposure_cap` / `leverage_scale` / `order_review` 硬约束之前）：
  - `defensive`（`R0_DEF`）：$m_t = \text{clip}(0.50 + 1.00 \cdot R_t,\; 0.50,\; 1.00)$
  - `symmetric`（`R0_SYM`）：$m_t = 0.60 + 0.65 \cdot R_t \in [0.60, 1.25]$
- 矩阵常数：滚动窗 365 天、最少 90 天、最少 2 个参与指标、中性回退 0.5、只取同相位小时。
- **排除的非单调指标**（不进任何公式）：`cb_btc_prem_1h`、`cb_btc_prem_z_168h`、`cb_eth_prem_z_168h`、`btc_dvol_level`、
  `eth_btc_dvol_spread`、`stable_mcap_chg_7d`、`stable_mcap_accel`。
- 关闭（`"off"`）时 `backtester.py` 与 Phase 22-FIX 逐字节一致。

### 3.4 (C) Track 2 · 异构预测级融合（`src/indep_ai/blend.py`）

给定两个独立源运行的同组预测 `A`（LGBM）与 `B`（六时点 MLP），在每个决策时刻 `t` 的共同有效币池成员集合 $V_t$
（要求 $|V_t| \ge 4$ 且两侧截面标准差均 $> 10^{-8}$，否则跳过该时点不发新信号、已有持仓顺延）：

$$z^{(A)}_{t,i} = \frac{s^{(A)}_{t,i} - \mu^{(A)}_t}{\sigma^{(A)}_t},\quad z^{(B)}_{t,i} = \frac{s^{(B)}_{t,i} - \mu^{(B)}_t}{\sigma^{(B)}_t},\quad \bar{\sigma}_t = \frac{\sigma^{(A)}_t + \sigma^{(B)}_t}{2}$$

$$s^{\text{blend}}_{t,i} = \bar{\sigma}_t \cdot \left(0.5\,z^{(A)}_{t,i} + 0.5\,z^{(B)}_{t,i}\right)$$

- 纯单时间戳横截面算子，零跨时统计量、零新增超参；矩阵常数 `min_cs_members: 4`、`std_floor: 1.0e-8`、评估档 `db03`。
- 融合后的 `predictions_<g>.parquet` 写进本场输出目录（附双源路径与 SHA-256 校验），直接送入统一 P0 执行基线（`db03` 执行档，分别跑
  A 路径连续、D 路径 `resize_fraction = 0.5` 连续及 1,000 U / 5 U & 10 U 离散检验）。

### 3.5 Step 1 基础设施（矩阵 `step1_dev_infrastructure`）

- Batch 2 发布完整性前置核验：`uv run python scripts/data_ext/ingest_batch2.py --check-publication`，要求退出码 `0`。
- T3 开发窗面板目录 `outputs/p23_dev_t3_panels`；Batch 2 开发面板目录 `outputs/p23_dev_batch2_panel`。
- `p23_ref_t3_dev`：配置 `configs/portfolio/p23_ref_t3_dev.yaml`，骨架 `configs/portfolio/p9_ctrl_t3_acct_svol.yaml`，
  数据 `2022-11-01` ~ `2026-05-31 23:00:00`，样本外 `2023-12-01` ~ `2026-05-31 23:00:00`，登记入 `src/indep_ai/compare_p9.py:RULE_DEV_SOURCES`。
- Pre-Check：`min_valid_bars_24h: 16`、`admit_if_max_abs_rho_le: 0.45`、通过时 `Pack P = [prem_z_168h, prem_chg_24h, prem_range_rel_hl]`、
  否则 `[prem_z_168h, prem_chg_24h]`。

## 4. 实验矩阵（`docs/phase23_matrix.yaml` 逐项抄录）与工程口径

### 4.1 Track 0 · 因果 Regime 风险缩放（零重训）

- 锚点（照录）：

  | 代号 | 预测来源 `preds_from` | 执行档 | 路径 |
  | :--- | :--- | :--- | :--- |
  | `G2-0-new` | `p13a_base` | `db03` | A |
  | `D-G3F3` | `p21_g03_f03_db06` | `db06_p21` | D（`resize_fraction: 0.50`） |
  | `R2-db03` | `p22_r1_six`（`reuse_alt: true`） | `db03` | A |

- 指标与符号（DefiLlama 滞后 `T-1_utc_day`，三个小时频源滞后 `1h_closed_bar`）：`+stable_mcap_chg_30d`、`+btc_iv_rv_spread`、
  `+btc_dvol_chg_24h`、`−cb_btc_vol_share_24h`。
- 模式：`R0_DEF`（defensive）与 `R0_SYM`（symmetric），公式见第 3.3 节。
- 6 个主格（3 锚点 × 2 模式）+ 2 个 DefiLlama `T-2_utc_day` 滞后敏感性格（`D-G3F3` × 2 模式）+ 1 份全窗事后分位 vs 因果滚动分位衰减审计；
  全部显式开 `trading.execution_watch: true`。
- `promotion_rule`：`min_anchors_positive_delta_sr: 2`、`require_no_stress_015_collapse: true`（读法见 K6）。
- 停止判据（照录规格书第 4 节）：若 3 个锚点在 `R0_DEF` 与 `R0_SYM` 上的配对 Bootstrap 净夏普差全部跨 0 且中位增量 ≤ 0，
  则证伪因果宏观择时、Track 2 不叠加 Regime 缩放。

### 4.2 Track 1 · 精简正交扩维受控训练（`strict_v2` + `FOLD_CACHE_FORMAT = 3`）

- **LGBM 家族**（骨架 `configs/indep_ai/p13a_base.yaml`，CPU，`workers: 1`，评估档 `db03`）：

  | 运行 | 代号 | Batch 2 特征组 |
  | :--- | :--- | :--- |
  | `p23_lgbm_base_v2` | `L0_v2` | 无（28 维） |
  | `p23_lgbm_p` | `L_P` | `[pack_p]` |
  | `p23_lgbm_pm` | `L_PM` | `[pack_p, pack_m]` |

- **六时点成本感知 MLP 家族**（骨架 `configs/indep_ai/p22_r1_six.yaml`，CUDA，`--workers 3`，评估档 `db03`，`trade_phases: [0, 4, 8, 12, 16, 20]`，
  `select_by_trade: true`，`lambda_gross: 0.03`、`lambda_fee: 0.30`）：

  | 运行（R1 = Huber 选轮） | 代号 | Batch 2 特征组 | 并行选轮评估（零重训） | 代号 |
  | :--- | :--- | :--- | :--- | :--- |
  | `p23_mlp_base_v2` | `M0_v2` | 无（28 维） | `p23_mlp_base_v2_r2` | `M0_v2_R2` |
  | `p23_mlp_p` | `M_P` | `[pack_p]` | `p23_mlp_p_r2` | `M_P_R2` |
  | `p23_mlp_pm` | `M_PM` | `[pack_p, pack_m]` | `p23_mlp_pm_r2` | `M_PM_R2` |

- 六场训练都显式开启第 3.1 节的全部执行基线开关；零重训叠加（矩阵 `zero_retrain_overlays`）：D 路径（`resize_fraction: 0.50`，`db03`）与
  1,000 U（`[5.0, 10.0]`，路径 `[A, D]`，`db03`）。
- 训练前先在合成面板上跑通 `--smoke-test` 与未来扰动单测，再在真实开发面板上做 1 组 2 种子静默干跑（不落盘、不看绩效）。

### 4.3 Track 2 · 异构预测级融合（零重训）

- 公式 `s_blend = 0.5 × (σ_A + σ_B) × (0.5 × z_A + 0.5 × z_B)`；`min_cs_members: 4`、`std_floor: 1.0e-8`；评估档 `db03`。
- 评估路径 6 条（照录）：A 连续；D 连续（`resize_fraction: 0.50`）；A × 1,000 U × 5 U；A × 1,000 U × 10 U；
  D（0.50）× 1,000 U × 5 U；D（0.50）× 1,000 U × 10 U。
- 必跑两场：`p23_blend_base_v2_r1`（`BL_28_R1`：左 `p23_lgbm_base_v2`、右 `p23_mlp_base_v2`）与
  `p23_blend_base_v2_r2`（`BL_28_R2`：左 `p23_lgbm_base_v2`、右 `p23_mlp_base_v2_r2`）。
- 条件触发：
  - `batch2_blend`：触发条件「至少一个家族有一场 Track 1 的 Batch 2 运行满足 `delta_sr_vs_v2_base > 0` 且 `recent_10fold_sr >= 0.80`」→
    跑 `p23_blend_b2_r1`、`p23_blend_b2_r2`；
  - `regime_overlay`：触发条件「Track 0 通过 `promotion_rule`」→ 跑 `p23_blend_best_regime`。

### 4.4 工程口径（工程侧为落地而取；与任务包有出入或任务包没有写明的地方都标「口径说明，请研发团队确认」）

- **K1 写作基准与实际起点**：矩阵的 `base_merge_commit` 记的是 `f789fb1`（修复分支尖端）；实际 `main` 是合并提交 `3f133d9`（树逐字节相同）。
  Phase 23 全部工作自 `3f133d9` 起。
- **K2 `db06_p21` 执行档**：矩阵只给了档名、没有给三个数；按 Phase 21 的 `db06` 档取 `entry 0.0030 / exit 0.0006 / deadband 0.06`
  （`configs/indep_ai/p21_g03_f03_db06.yaml`，即已入库对象 `G3F3-db06` 的执行档）。口径说明，请研发团队确认。
- **K3 锚点的预测目录与规则来源**：`preds_from` 是裸运行名，落到 `outputs/<运行名>` 的组级预测文件；`G2-0-new` 读 `outputs/p13a_base`
  （与 Phase 22 的同一对象同源），规则取 `configs/indep_ai/p18_or_c0_seq.yaml` 并打开保守订单复核（Phase 19 的 P0 规则，沿用
  `cells.object_rules` 的既有做法）；`D-G3F3` 读 `outputs/p21_g03_f03_db06`，规则 `p21_g03_f03_db06.yaml`，D 路径 `resize_fraction = 0.5`；
  `R2-db03` 读 `outputs/p22_r1_six` 的并行选轮检查点 `predictions_alt_<组>.parquet`，规则 `p22_r1_six.yaml`。
- **K4 Track 0 的基准格**：每个锚点另跑一格 `regime_scale_mode: off` 的基准格（同一运行器、同一引擎、同样显式开 `execution_watch`），
  配对差只在「同锚点基准格 vs 同锚点 Regime 格」之间计算；基准格的基准档日收益与已入库来源核对（`G2-0-new` 对 Phase 19 P0 重放里的
  `p18_or_g2_0`、`D-G3F3` 对已入库格 `p22_d_g3f3`、`R2-db03` 对已入库 `p22_r2_six`），核对结果写进对比报告。
- **K5 系数的落点**：`map_targets` 的固定顺序是「净敞口上限 → 组合波动缩放 → 总名义杠杆上限」。系数乘在**进入 `map_targets` 之前**的目标权重上
  （状态机与各道过滤之后）：乘法与组合波动缩放可交换，等价于「乘在波动缩放目标上」；同时净敞口上限与总名义上限仍是缩放之后的硬约束
  （对称模式 `m_t > 1` 时不会越过上限），落点在订单复核之前。状态机在未缩放的定仓权重上做判断，系数作用在它的输出上：HOLD 分支的目标是
  「当前权重 × m」，只有超出调仓死区才发单；持仓一旦离开死区带，RESIZE 分支把目标钉在 `m × 基础权重`，不会逐日复利缩放；
  `deadband_post_scale` 打开时死区比较在缩放之后。因此规定 `regime_scale_mode ≠ off` 必须同时是阶段十交易映射且 `deadband_post_scale` 打开，
  不配六时点组合账户（B 路径）与成本感知交易项（训练内回放不传 Regime 序列，配置里打开即报错）。口径说明，请研发团队确认。
- **K6 `promotion_rule` 的读法**：对每个模式单独判定——(a) 三个锚点里至少 2 个 `ΔSharpe = Sharpe(Regime 格) − Sharpe(基准格) > 0`
  （基准档 0.08%、跨集成组中位数）；(b) 没有锚点在 0.15% 压力档「坍塌」：「坍塌」取 Regime 格的 0.15% 档中位净夏普低于同锚点基准格的
  0.15% 档中位净夏普 0.10 以上（0.10 借用规格书对 1,000 U 稳健性「相对连续净夏普回撤 ≤ 0.10」的容差；任务包没有给出数值）。
  两式都成立的模式才放行；两个模式都成立时「胜出模式」取三个锚点 ΔSharpe 均值较大者。对比报告同时列出每个锚点 × 模式的基准档与
  0.15% 档原始数字，便于按别的读法复核。口径说明，请研发团队确认。
- **K7 Track 2 条件触发的读法**：
  - `batch2_blend`：对每个家族（LGBM：`L_P` / `L_PM`；MLP：`M_P` / `M_PM`），「最佳 Batch 2 版本」= 主评估（A 路径、`db03`、基准档 0.08%、
    跨组中位净夏普；MLP 取 R1 主评估）里全期净夏普最高的那一场；它对同家族 `strict_v2` 28 维基线（`L0_v2` / `M0_v2`）的基准档全期
    ΔSharpe 点估计 `> 0` 且近 10 折净夏普 `≥ 0.80`，即该家族达标。任一家族达标 → 跑 `p23_blend_b2_r1` 与 `p23_blend_b2_r2`：左侧取达标的
    LGBM 家族最佳版本，否则 `L0_v2`；右侧取达标的 MLP 家族最佳版本（r1 用主预测、r2 用并行选轮预测），否则 `M0_v2`（同理）。
    两家族都不达标 → 不触发、不补跑。对比报告另列 R2 视图下的同一组数字，只披露。
  - `regime_overlay`：Track 0 放行时，在已跑融合里主评估全期净夏普最高的一场（「胜出融合」）上叠加胜出模式，跑 A 路径与 D 路径连续数量两格
    （`db03`）；不放行 → 不触发。
  - 运行名：矩阵写 `p23_blend_best_regime`，执行指令与规格书写 `p23_blend_regime`；以矩阵为准，两格记 `p23_blend_best_regime_a` /
    `p23_blend_best_regime_d`。
- **K8 MLP 叠加格的范围**：「每场保留 R1 与 R2 两套评估，并补跑 D 路径与 1,000 U」读作 R1 与 R2 两套预测各跑一遍：MLP 家族的 6 套预测
  （`M0_v2` / `M0_v2_R2` / `M_P` / `M_P_R2` / `M_PM` / `M_PM_R2`）各 1 格 D 路径 + 4 格受限（A / D × 5 U / 10 U），共 30 格。LGBM 家族按矩阵
  只有主评估，不跑叠加格。融合场同样各跑 5 格（D 路径 + 4 格受限；A 路径连续取融合场自己的主评估）。

- **K9 `window.batch2_feature_groups` 的解析位置**：`WindowParams` 住在锁定的 `dataset.py` 里，`window` 段的键按它的字段白名单解析。
  为了零改动 `dataset.py`：`pipeline.load_params` 在进入白名单校验之前把这个键取出来单独解析（`null` 或 `["pack_p"]` 或
  `["pack_p", "pack_m"]`，其他取值报错），挂在 `AiParams` 上；样本表建好之后在 `pipeline` 里对 `SampleTable.tab` 追加列。
  未声明时：配置快照的 `resolved.window` 不出现这个键、折缓存指纹与复用签名不变；声明时：三处都并入特征组名、Batch 2 面板两份
  Parquet 的 SHA-256 与 `batch2_features.py` 的源码哈希。`TableScaler` 仍只用拟合段拟合，整折无法估计的列置 `0.0` 并登记（沿用既有机制）。
- **K10 特征的计算口径**（适配器导出，独立 AI 线只读）：
  - `prem_z_168h` / `prem_chg_24h` / `prem_range_24h` 沿用阶段二十二-A 审计的锁定定义，适配器直接调用同一个函数
    （`batch2_audit.premium_features`）；`hl_mean_24h` 沿用锁定的 28 维定义，适配器调用阶段二十二-A 的逐位复刻
    （`batch2_reference.table_features`，已有测试对照原实现最大绝对差 0）。
  - 「各自有效槽位 ≥ 16」：溢价一侧是 `prem_range_24h` 自身的有效槽位，永续一侧是 `[t − 24h, t)` 内的有效 K 线数。
  - `per_symbol_1h.parquet`：按 `(symbol, timestamp)` 与 `outputs/p13a_dev_panels/panel/` 逐行对齐（面板有多少行就有多少行），溢价取自
    Batch 1 月度归档 + REST 回补（与 P13 开发面板导出同一段代码），与 `outputs/p13a_dev_panels/aux_panel` 的共有行断言最大绝对差 `0`；
    两个缺失归档不补，面板里没有溢价的行数记进审计。
  - `market_1h.parquet`：开发窗小时轴（2020-01-01 00:00 ~ 2026-05-31 23:00 UTC）逐小时一行；A 类 4 维沿用
    `batch2_audit.market_grids` / `market_features`（`available_time ≤ t`）；`dvol_avail` 取 `btc_dvol_level` 在 `t` 可得时 `1.0`、否则 `0.0`
    （Deribit `2021-03-24` 之前全部为 `0.0`，DVOL 相关特征保持 `NaN`、不回填）；`stable_mcap_chg_30d_lag2d` 与主列同一公式，
    只把可用快照日换成 `snap_date ≤ t.date() − 2d`。
  - T3 开发窗面板：三个目录（`panel` / `spot_panel` / `metrics_panel`）沿用阶段十二-B 适配器导出的同一段代码，只是窗口换成
    `2022-11-01 00:00 ~ 2026-05-31 23:00 UTC`；T3 配置只读这三个面板目录，不读任何宏观日线。
  - Pre-Check 的 Spearman：沿用阶段二十二-A 正交性表的口径——21 折开发窗（2021-03-01 ~ 2026-05-31）每天 00:00 UTC 的入窗币池样本
    全部合并后的秩相关（不是逐日截面相关再平均），每一对至少 30 个有效样本；样本行数与审计的 38,289 一并报告。
    口径说明，请研发团队确认。
- **K11 `strict_v2 − legacy`（同 28 维对照）的读法**：边界版本是训练期开关，已入库的 `legacy` 运行都跑在旧执行路径上，不追加训练就隔离不出
  「只差边界版本」的 LGBM 对照。登记为三条并列对照并如实命名：`L0_v2 − G2-0-new`（`p13a_base` 的冻结预测在统一 P0 执行基线上的重放：
  同 28 维、同执行）、`M0_v2 的 R1 / R2 − R1-db03 / R2-db03`（`p22_r1_six` 已在 P0 基线上，差异 = 边界版本）、
  `L0_v2 − p13a_base`（已入库的旧执行路径，差异 = 边界版本 + 执行基线）。口径说明，请研发团队确认。
- **K12 登记册与测试锁的同步**：`RULE_DEV_SOURCES` 从空登记册变成含 `p23_ref_t3_dev`，锁着「为空」的既有用例同步改为锁
  「只含这一个登记项、三件文件的大小与 SHA-256 和登记一致」；`dsr.PHASES` 追加 `("p23_", "阶段二十三")`，Phase 22 测试里钉住末位的
  断言改为钉住它自己的标签。
- **K13 Gate 1 v4 机制**：`scripts/compare_phase23.py` 复用 `scripts/compare_phase22.py` 的记录器与核验器（给记录器的工具名与必测范围加
  可选参数，缺省值 = Phase 22 现状，既有用例不改即通过）；Phase 23 的必测范围 = Phase 22 的通配式加 `tests/test_phase23_*.py`。
- **K14 格的落盘**：全部零重训格（Track 0 的 11 格、Track 1 的 30 格、Track 2 的每场 5 格与条件格）汇总与配置快照写
  `reports/indep_ai/phase23_orthogonal_alpha/runs/<格>/`，逐单明细留 `outputs/p23_cells/<格>/`（不入库）；已落盘的格拒绝覆写。
  格运行名：Track 0 `p23_r0_<def|sym>_<g2|d_g3f3|r2>`、基准 `p23_r0_base_<…>`、T−2 `p23_r0_<def|sym>_d_g3f3_t2`；
  Track 1 `p23_d_<预测集>` 与 `p23_<a|d>_<预测集>_k1000_u<5|10>`；Track 2 `p23_d_<融合>` 与 `p23_<a|d>_<融合>_k1000_u<5|10>`。
- **K15 耗时估计**：任务书估计 GPU 六时点 MLP 三场「顺序执行约 3.0 小时」；同骨架的 `p22_r1_six` 实测单场墙钟 4.3 小时
  （训练合计 12.25 小时，`--workers 3`），按此外推三场约 13 小时。启动前先做静默干跑，按实测报 ETA。

## 5. 验收口径、DSR 破壁检验与停止条件（照录规格书第 5 节）

1. **G2 六项核心门槛（双参照并列，第 5 项用 `p23_ref_t3_dev` 合规恢复）**：正式参照 `p13a_base`；新基线 P0 重放 `p18_or_g2_0`
   （矩阵记作 `p18_or_g2_0_p0`，即 `G2-0-new`）；另附对各自 `strict_v2` 28 维基线的同口径配对 Bootstrap。六项全部按
   `eval_common.py:g2_core_checks` 判定：ΔSharpe ≥ +0.15、近 10 折 ≥ 0.80、种子极差严格低于参照、换手 ≤ 90×、与 `p23_ref_t3_dev` 在
   `2023-12 ~ 2026-05` 的 `|ρ| ≤ 0.20`、Gate 1 v4 通过且封存合规；账本归一化恒等式误差上限 `1e-9`。
2. **四项观察指标（只观察，供研发团队决定是否进入盲测解封评审）**：
   - 第 7 项 DSR：中位集成组 `DSR(N_eff) ≥ 0.95`（另报三个集成组全过与 `DSR(N_raw)`），专项披露加入 Phase 23 后的试验池 `N_eff` 变化
     （基线 2.78）；
   - 6 相位下限 ≥ 0.90；
   - 1,000 U 可执行稳健性：5 U / 10 U 下拒单名义占比 < 1.0%、相对连续净夏普回撤 ≤ 0.10、全覆盖事后敞口观测完整入表
     （没量过的不填零）；
   - 0.15% 压力档、Maker 档、三段时代（重点 2022-12 ~ 2023-11 低波期）与三大崩盘切片。
3. **配对 Bootstrap**（10 天循环区块 × 10,000 次 × 种子 `20261215` × 90% 区间）：
   - Track 0：各锚点 `R0_DEF − Base`、`R0_SYM − Base`、`T−2 − T−1`；
   - Track 1：各家族 `Pack P − Base_v2`、`Pack PM − Base_v2`、`Pack PM − Pack P`、`strict_v2 − legacy`（读法见 K11）；
   - Track 2：`Blend − LGBM`、`Blend − MLP`、`Blend_D − Blend_A`、`Blend_B2 − Blend_28d`（如触发）。
4. **硬停止条件**：
   - 任何面板导出 / 读入越过 `2026-06-01 00:00 UTC`，或未来扰动测试（含 `batch2_features.py` 与 `regime_scale`）出现非零偏差 → 立即中止；
   - 锁定区或 `src/indep_ai/dataset.py` 出现任何改动、AST 隔离失败、或任一账本归一化恒等式误差 `≥ 1e-9` → 立即中止；
   - 本阶段绝不解封 `2026-06-01 ~ 2026-11-30` 封存盲测集；即使出现双参照 6 / 6 候选，也只写入「复核提名名单」，留研发团队书面评审后
     另行立项解封。
5. **横向对比**：`src/indep_ai/compare_p23.py` + `scripts/compare_phase23.py` →
   `reports/indep_ai/phase23_orthogonal_alpha/comparison.{md,json}`，首页四问直答：① 因果 Regime 缩放是否有效及因果衰减幅度；
   ② Batch 2 正交特征在 LGBM 与 MLP 上各自带来多少增量、`N_eff` 是否突破 2.78；③ 异构预测级融合是否同时击穿夏普、极差与 6 相位下限；
   ④ 哪些候选进入复核名单。单场汇总与单格汇总只描述，判决只在横向对比报告里。

## 6. 交付清单与报告位置

- **适配器与入口**：`src/joint/data_ext_adapter.py`（新增 `build_p23_dev_t3_panels`、`build_p23_dev_batch2_panel`）、
  `scripts/build_p23_dev_panels.py`（`--target t3|batch2`，支持 `--smoke-test`）、
  `scripts/check_phase23_pack_p.py` → `reports/indep_ai/phase23_orthogonal_alpha/pack_p_precheck.{md,json}`；
  审计 `reports/joint/phase23_dev_panels/{t3,batch2}_adapter_audit.json`。
- **独立 AI 线**：`src/indep_ai/batch2_features.py`、`blend.py`、`compare_p23.py`（模块集合 31 → 34）；
  `backtester.py`（`regime_scale_mode`）、`pipeline.py`（`batch2_feature_groups`、`--blend-preds`）、`cells.py`（Phase 23 的零重训格）、
  `compare_p9.py`（`RULE_DEV_SOURCES`）、`dsr.py`（`PHASES`）配套改动；`scripts/run_phase23_cells.py`、`scripts/compare_phase23.py`。
- **配置**：`configs/portfolio/p23_ref_t3_dev.yaml`；`configs/indep_ai/p23_lgbm_{base_v2,p,pm}.yaml`、
  `p23_mlp_{base_v2,p,pm}.yaml` 及各自的 `_r2`、`p23_blend_*.yaml`。
- **入库汇总**：`reports/portfolio/p23_ref_t3_dev/`、`reports/indep_ai/p23_*/`、
  `reports/indep_ai/phase23_orthogonal_alpha/`（含 `runs/`）；`reports/indep_ai/dsr_audit/summary.{md,json}` 同步重生成。
- **测试与文档**：`tests/test_phase23_*.py`；`AGENTS.md`、`PROGRESS.md`、`configs/indep_ai/README.md`。

## 7. 测试与 Gate 1

- 新测试覆盖：`prem_range_rel_hl` / `batch2_features` / `regime_scale` / `blend` 的未来扰动反泄露（篡改 `t+1` 及之后的记录，断言 `t` 时刻
  结果与订单误差为 `0`）、关闭时逐字节零回归、封存断言、AST 隔离、`RULE_DEV_SOURCES` 校验、条件触发逻辑与对比脚本。
- 三层测试口径照 AGENTS.md 第 4 节；并行只用 `-n 3 --dist loadgroup`；会用显卡的测试函数登记进 `tests/conftest.py` 的 `CUDA_TESTS`。
- Gate 1 v4 的闭环顺序：先提交全部代码与文档 → 在干净检出上记录一次未修改的正式 Gate 1
  （`uv run pytest -m "not historical" -n 3 --dist loadgroup -q -p no:cacheprovider`，`0 failed / 0 error / 0 skip`，Ruff 仅锁定区 6 条 B905）
  → 用 `--gate-1 passed --test-record <记录>` 生成最终对比报告 → 确认全量档无新增失败 → 注销所有计划任务 → 推送。

## 追加记录

### 2026-12-24 · 追加 1：研发团队对登记口径 K1 ~ K15 的正式确认与裁决（针对登记基线 `4e65805d0`）

研发团队逐条核复了第 4.4 节的 15 项工程口径，裁决照录如下。本节只追加、不改写上面的登记项；**凡与第 4.4 节的口径不同，以本节为准**。

#### K5 修正并锁定：`regime_scale_mode` 系数的落点（重要）

- **约束（确认）**：`regime_scale_mode != "off"` 必须同时开启阶段十交易映射与 `deadband_post_scale`，且不配六时点组合账户（B 路径）与
  成本感知交易项（同时打开直接报错）。
- **落点修正**：不乘在 `map_targets` 之前，改落 `map_targets` 内部、与 `vol_scale` 同一步。原因两处：
  1. `cap_net_exposure(0.20)` 是绝对值上限，乘在它之前不满足交换律（如净敞口 0.30 先乘 0.5 变 0.15 会绕过净敞口收缩，与现有 `s_vol` 口径不一致）；
  2. `R0_SYM` 在 `m_t > 1.0`（最高 1.25）时，若只在进入 `map_targets` 前乘，`0.15 × 1.25 = 0.1875` 会直接击穿 `max_single_weight = 0.15`
     （现 `map_targets` 不裁单币上限）。
- **最终锁定的流水线**：`cap_net_exposure(net_cap)` → `eff_scale = s_vol × m_t` → `w = w × eff_scale` → 若 `eff_scale > 1.0`：先逐币截断
  `clip(w, ±max_single_weight)` 再重跑一次 `cap_net_exposure(net_cap)` → `fit_gross(max_gross_leverage)` → 后续 `deadband_post_scale` 与
  保守订单复核不变。
- `regime_scale_mode == "off"`（默认）走原分支，零额外运算、逐字节不变；`m_t ≤ 1.0` 时 `eff_scale ≤ 1.0`，天然满足单币与净敞口上限，
  且与 `s_vol` 同构缩放；`m_t > 1.0` 时 15% 单币 / 20% 净敞口 / 100% 总名义三条硬预算全部不可击穿
  （裁决原文末句的「凸敞口」按 `cap_net_exposure` 的净敞口照录；三个预算与各骨架配置的 `max_single_weight: 0.15`、`net_exposure_cap: 0.20`、
  `max_gross_leverage: 1.00` 一致）。

#### K6 补齐：`promotion_rule` 的有效增量下限（消除与停止判据之间的灰区）

对 `R0_DEF` / `R0_SYM` 各自独立判定，**同时满足 (a)(b)(c) 才放行**：

- (a) 三个锚点中至少 2 个 `ΔSharpe = Sharpe(Regime) − Sharpe(Base) > 0`（0.08% 基准档、跨组中位）；
- (b) 任一锚点在 0.15% 压力档的回撤不超过 0.10（`Sharpe_015(Regime) − Sharpe_015(Base) ≥ −0.10`）；
- (c) 三锚点 `ΔSharpe` 均值 `> +0.02`，且至少 1 个锚点的 90% 配对 Bootstrap 净夏普差上界 `> +0.10`。

两模式均放行时取三锚点均值 `ΔSharpe` 较大者为「胜出模式」；均不满足则证伪宏观择时、Track 2 不叠加 `regime_overlay`。
对比报告照常完整列示各锚点 × 模式的 0.08% / 0.15% 原始数与配对区间。

#### 标「请研发团队确认」的其余项：K2、K10、K11 全部确认通过

- **K2**：确认 `db06_p21 = entry 0.0030 / exit 0.0006 / deadband 0.06`（`p21_g03_f03_db06.yaml`）。
- **K10**：五项特征与面板口径全部确认——复用 Phase 22-A 同函数；两侧有效槽位各 ≥ 16；源 1 用 Batch 1 归档 + REST 回补并与 `aux_panel`
  共有行最大绝对差 0；T3 面板 `2022-11-01 ~ 2026-05-31 23:00 UTC` 且不读宏观日线；Pre-Check 机械准入 `max |ρ| ≤ 0.45` 按 Phase 22-A 同口径
  全样本合并 Spearman 判定，**报告另附逐日截面均值 Spearman 作只读参考**。
- **K11**：确认 `strict_v2 − legacy` 三条并列对照与命名（`L0_v2 − G2-0-new`、`M0_v2 R1 / R2 − R1 / R2-db03`、`L0_v2 − p13a_base`）。

#### 其余工程口径：K1、K3、K4、K7、K8、K9、K12、K13、K14、K15 全部确认通过

- 特别确认 K7 运行名以矩阵为准（`p23_blend_best_regime_a` / `_d`）；K9 在 `pipeline.load_params` 解析 `window.batch2_feature_groups`、
  保持 `dataset.py` 零改动。
- **K12 补充**：同步 `RULE_DEV_SOURCES` 的锁时，必须保留「未登记来源（含跨窗的 `p9_ctrl_t3_acct_svol` 与任意假运行）仍被
  `blocked_source` 拒读」的反例测试。
- **K15（GPU 耗时校准）**：知悉并批准三场六时点 MLP 合计约 13 小时（单场约 4.3 小时，`--workers 3` 顺序跑）。执行顺序严格为：
  先完成 Step 1 → Step 2（Track 0）→ Step 3 的 CPU 三场 LGBM（约 18 分钟）与 MLP 静默干跑，确认无误后再顺序启动三场 GPU MLP
  （`FOLD_CACHE_FORMAT = 3` 保断点续跑），训练期间保持本机空闲且无遗留计划任务。
- 第 1 节核出的 `stable_mcap_chg_30d` 三分位均值差异（任务书 0.76 / 1.12 / 1.93 是 4 条策略跨组中位再平均；工程复核 0.80 / 1.14 / 1.85 是
  4 条策略 × 3 个集成组共 12 条直接平均）方向完全一致，无需改公式。

**放行指令**：口径已全部锁清，按 Step 1 → Step 5 正式执行。


### 2026-12-24 · 追加 2：Step 1.4 Pack P 机械 Pre-Check 判决（`prem_range_rel_hl`）

- 入口 `uv run python scripts/check_phase23_pack_p.py` 正式只跑一次（生成时刻 `2026-12-24T07:19:56+00:00`，15.5 秒）；报告
  `reports/indep_ai/phase23_orthogonal_alpha/pack_p_precheck.{md,json}`。
- 输入：`configs/indep_ai/p13a_base.yaml` 的 28 维样本世界（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 个决策日）；Batch 2 面板
  `outputs/p23_dev_batch2_panel`（`per_symbol_1h.parquet` sha256 `c52e8dc2…19b6e`、`market_1h.parquet` sha256 `e95e8a63…e140c`）；
  选中行 38,289（各折测试窗内 × 每日 00:00 UTC × 入窗资格成立），`prem_range_rel_hl` 有限 38,289 行（100%）；面板 `hl_mean_24h` 与样本表
  同名列在 38,289 行上最大绝对差 0、单侧缺失 0 行。
- 判决（机械规则，零人工干预）：**`max |ρ| = 0.4326`（对 `hl_mean_24h`；阈值 0.45）≤ 0.45 → 准入**，Pack P 锁定为 3 维
  `['prem_z_168h', 'prem_chg_24h', 'prem_range_rel_hl']`。逐日截面均值参照的最大绝对值是 `vol_24h`（-0.2367），只作参照、不定准入。
- 截面 Rank IC（对 `ret_24h_res`）：全期均值 +0.0238（ICIR +0.088，Newey-West t +4.20，逐日 t +3.84，IC > 0 占 53.5%，近 10 折均值 +0.0096）；
  三时代 +0.0480 / +0.0166 / +0.0096；各折 −0.0493 ~ +0.1003（21 折中 3 折为负：折 11 −0.0421、折 18 −0.0246、折 21 −0.0493）。
- 后续 Track 1 的 `window.batch2_feature_groups: [pack_p]` 即锁定这 3 列（`[pack_p, pack_m]` 另加 5 维市场级）。


### 2026-12-24 · 追加 3：Step 2 Track 0 · 因果 Regime 风险缩放（零重训 11 格、K4 基准核对、衰减审计、K6 判定）

- **实现**：`src/indep_ai/cells.py` 追加阶段二十三零重训格（与阶段二十二 `cells.py` 同一状态机：`summary.json` → `_source.json` → `summary.md` /
  `config_snapshot.yaml` → `_complete.json`；已落盘的格拒绝覆写），入口 `scripts/run_phase23_cells.py`（`--list` / `--cells` / `--track 0|1|2` /
  `--blend-runs` / `--smoke-test`，冒烟写 `outputs/_p23_cells_smoke/`）。Track 0 的 11 格（3 基准 + 3 锚点 × 2 模式 + D-G3F3 × 2 模式 × T−2）全部用
  `trading.execution_watch: true` 重放，五档成本 + 6 相位；逐单明细留 `outputs/p23_cells/<格>/`（不入库），汇总写
  `reports/indep_ai/phase23_orthogonal_alpha/runs/<格>/`。
- **口径说明（请研发团队确认）**：(1) D-G3F3 锚点在矩阵登记为路径 D（`resize_fraction: 0.5`），Track 0 的基准 / 两模式 / T−2 共 5 格都按锚点的
  登记路径（D）重放，其余两个锚点（G2-0-new / R2-db03）路径 A；锚点执行档按 K2（db03 取矩阵 `tier_db03`、D-G3F3 取 `db06_p21` = 0.0030 / 0.0006 / 0.06）。
  (2) 规则来源：G2-0-new 取 `p18_or_c0_seq.yaml`（D0 规则，打开保守订单复核——与 Phase 22 `cells.object_rules` 同一做法）、D-G3F3 取
  `p21_g03_f03_db06.yaml`、R2-db03 取 `p22_r1_six.yaml`；六段核对配置：G2-0-new 用 `p18_or_g2_0.yaml`（预测来源 `p13a_base` 的模型配置），
  其余取各自的规则配置。(3) 格名短码：预测集 / 融合的短名 = `run_id` 去掉 `p23_` 前缀（如 `p23_mlp_base_v2` → `mlp_base_v2`，Track 1 的
  `p23_d_mlp_base_v2`、Track 2 的 `p23_d_blend_base_v2_r1` 由此拼出）。
  (4) 发现并修复一处 Step 1 缺陷：`batch2_features.load_market` 误用 `(symbol, timestamp)` 双主键选取市场级表（该表只有 `timestamp`），
  `_load_panel` 增加 `key_columns` 参数、市场级表按 `(timestamp,)` 去重排序；`load_per_symbol` 与全部既有行为不变。
- **K4 基准核对（基准档 0.08%，逐组日收益与日期向量）**：三个基准格的 `max_abs_diff` 全部为 **0.0**（1,918 天 × 3 组）——
  `p23_r0_base_g2` 对 `reports/indep_ai/phase19_reward/p0_replay.json`（`p18_or_g2_0`）、`p23_r0_base_d_g3f3` 对已入库格
  `p22_d_g3f3/summary.json`、`p23_r0_base_r2` 对 `p22_r2_six/summary.json`。（首轮运行发现 D-G3F3 基准格的规则构造漏了锚点的 D 路径
  `resize_fraction = 0.5`（落成了 A 路径 1.4248 对入库 1.4826）——按登记补上锚点路径后重放，差 0.0；未落盘首轮结果，登记记录此事。）
- **11 格结果（0.08% 基准档跨组中位净夏普 / 0.15% 压力档跨组中位净夏普）**：

  | 锚点 | 基准格 0.08% | 基准 0.15% | `R0_DEF` 0.08% | `R0_DEF` 0.15% | `R0_SYM` 0.08% | `R0_SYM` 0.15% |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | G2-0-new | 1.1624 | 0.8964 | 1.2218 | 0.9617 | 1.1871 | 0.9184 |
  | D-G3F3 | 1.3675 | 1.2088 | 1.3996 | 1.2463 | 1.4707 | 1.2879 |
  | R2-db03 | 1.3709 | 1.1377 | 1.5617 | 1.3061 | 1.4329 | 1.2093 |

- **配对 Bootstrap（10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间，Regime 格 − 同锚点基准格）**：

  | 对照 | G2-0-new | D-G3F3 | R2-db03 | 三锚点均值 |
  | :--- | :--- | :--- | :--- | ---: |
  | `R0_DEF − Base` | +0.0594 [−0.0601, +0.2303] | +0.0321 [−0.0883, +0.1430] | +0.1908 [−0.1229, +0.3233] | +0.0941 |
  | `R0_SYM − Base` | +0.0247 [−0.1709, +0.1696] | +0.1032 [−0.1175, +0.1882] | +0.0620 [−0.1433, +0.2031] | +0.0633 |
  | T−2 − T−1（D-G3F3） | — | DEF +0.0261 [−0.0469, +0.0616]；SYM −0.0493 [−0.0965, +0.0474] | — | — |

  T−2 滞后的中位净夏普：`p23_r0_def_d_g3f3_t2` 1.4256 / `p23_r0_sym_d_g3f3_t2` 1.4214；系数均值 0.9319 / 0.9290、贴上限 51.72% / 0、
  中性 0.13%。T−1 的系数（三个锚点相同）：DEF 均值 0.9319、P10/P50/P90 0.7822 / 1.0 / 1.0、贴上限 51.58%、贴下限 0；SYM 均值 0.9289、
  0.7834 / 0.9299 / 1.0755、贴上下限 0 / 0。全部 11 格的 `execution_watch` 覆盖完整（46,032 / 46,032 小时 × 3 组）。
- **K6 `promotion_rule` 判定（逐模式，三式同时满足才放行）**：
  - `R0_DEF`：(a) 3 / 3 锚点 ΔSharpe > 0；(b) 三个锚点 0.15% 档 ΔSharpe = +0.0652 / +0.0375 / +0.1684，全部 ≥ −0.10；
    (c) 均值 +0.0941 > +0.02，且 3 个锚点的 90% 区间上界都 > +0.10（最高 G2-0-new +0.2303、R2-db03 +0.3233）→ **放行**。
  - `R0_SYM`：(a) 3 / 3 锚点 ΔSharpe > 0；(b) 0.15% 档 Δ = +0.0220 / +0.0791 / +0.0715，全部 ≥ −0.10；
    (c) 均值 +0.0633 > +0.02，且 3 个锚点区间上界都 > +0.10（G2-0-new +0.1696、D-G3F3 +0.1882、R2-db03 +0.2031）→ **放行**。
  - 两模式都放行 → **胜出模式 = `R0_DEF`**（均值 ΔSharpe +0.0941 对 +0.0633）。**Track 0 通过 `promotion_rule`** → Track 2 的 `regime_overlay`
    条件触发（Step 4 在已跑融合里主评估全期净夏普最高的一场（「胜出融合」）上叠加 `R0_DEF`，跑 `p23_blend_best_regime_a` / `_d` 两格）。
  - 停止判据核对：三个锚点的 `R0_DEF − Base` / `R0_SYM − Base` 配对区间虽全部跨 0，但中位增量都为正（> 0），停止判据的「区间全部跨 0
    且中位增量 ≤ 0」不成立。
- **全窗事后分位 vs 因果滚动分位衰减审计**（`scripts/audit_phase23_regime_decay.py` 只读跑一次，2.7 秒 →
  `reports/indep_ai/phase23_orthogonal_alpha/regime_decay_audit.{md,json}`）：因果合成得分 R 对全窗事后得分 Spearman +0.7438、平均绝对差
  0.0881、同三分位 73.9%（三时代 Spearman +0.785 / +0.923 / +0.865）；两模式系数 Spearman（DEF +0.6753 / SYM +0.7438）、系数平均绝对差
  0.0403 / 0.0572。逐指标因果对全窗：`stable_mcap_chg_30d` ρ +0.4377 / 同三分位 44.7%（时代从 43.4% 升到 61.8%）、`btc_iv_rv_spread`
  +0.9001 / 73.2%、`btc_dvol_chg_24h` +0.9858 / 91.5%、`cb_btc_vol_share_24h` +0.6548 / 61.4%。已实现三分位分离度（三个锚点基准格 0.08%
  日收益按得分三分位分桶，高桶 − 低桶夏普差）：因果 0.740 ~ 2.905（三个锚点 × 3 组中位 1.463），全窗 1.488 ~ 3.506（中位 2.696），
  因果 / 全窗中位比 0.542（逐锚点组 0.459 ~ 0.854）——用未来信息把高−低分离度抬高约 1.8 倍；因果分位保留了全窗分位的大部分排序
  （Spearman 0.74），但绝对水平（高桶日均 / 低桶日均）衰减明显。
- **工程记录**：11 格合计重放 1,781 秒（单格 154 ~ 170 秒，CPU）；三份基准格先单独跑并核对 K4，再跑余下 8 格；期间修掉 `load_market` 的
  主键缺陷与衰减审计脚本的 `sharpe` 调用；`tests/test_phase23_orthogonal_alpha.py` 增补 6 项用例（格清单 41 / +15 融合格、规则构造、
  K4 载入与漂移拒绝、衰减审计因果 / 全窗的未来扰动对照、合成冒烟走三类格、入口挑格与 Track 2 需要 `--blend-runs`）。
- `dsr.PHASES` 追加 `("p23_", "阶段二十三")`（K12），同步更新三处钉住旧末位标签的测试断言（`tests/test_phase22_compare.py`、`tests/test_dsr.py`、
  `tests/test_phase21_grad_balance.py`）——阶段二十二及以前的测试逻辑不变。

### 2026-12-25 ~ 26 · 追加 4：Step 3 ~ 5 · Track 1 九场、Track 2 四场融合、52 个零重训格、条件触发判定与横向对比

- **执行顺序（裁决 K15）**：LGBM ×3（`fc824cc`）→ MLP 静默干跑 → 三场 GPU 六时点成本感知 MLP 顺序执行（`p23_mlp_base_v2` → `p23_mlp_p` →
  `p23_mlp_pm`，`--workers 3`，训练期间没有并行测试或其他训练）→ 三场并行选轮评估 R2 → 必跑两场融合 → `scripts/compare_phase23.py --plan` →
  条件两场融合 → Track 1 的 30 格与 Track 2 的 22 格（各 3 个进程）→ 63 格登记核对 → Gate 1 记录 → 横向对比。全部正式产物各只生成一次；
  两次被闸拒绝的启动都停在第一次写盘之前、零产物（见文末工程记录 1）。收工阶段 Gate 1 记录共启动五次（写出记录的三次：`e421bc8` 上 2 个失败、
  `e8a6a12` 上 2453 passed、`e41f2dd` 上的最终记录），横向对比报告随之生成两次（见工程记录 4 ~ 6）。
- **Track 1 九场（`reports/indep_ai/p23_*`；0.08% 基准档，净夏普为跨组中位 [min, max]）**：

  | 代号 | 运行 | 全期净夏普 | 近 10 折 | 种子组极差 | 年化单边换手 | 日线最大回撤 | 6 相位下限 | 输入宽度 / 参数量 |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | L0_v2 | `p23_lgbm_base_v2` | 1.248 [0.907, 1.268] | 1.502 | 0.361 | 60.8× | -15.77% | 0.866 | 28 / — |
  | L_P | `p23_lgbm_p` | 1.277 [1.068, 1.372] | 1.770 | 0.304 | 59.4× | -14.76% | 0.712 | 31 / — |
  | L_PM | `p23_lgbm_pm` | 1.574 [1.309, 1.759] | 2.283 | 0.449 | 64.3× | -14.24% | 1.018 | 36 / — |
  | M0_v2 | `p23_mlp_base_v2` | 1.244 [1.191, 1.290] | 1.533 | 0.099 | 76.0× | -13.73% | 0.871 | 28 / 9,637 |
  | M_P | `p23_mlp_p` | 1.032 [0.713, 1.275] | 1.097 | 0.563 | 70.2× | -15.59% | 0.662 | 31 / 9,925 |
  | M_PM | `p23_mlp_pm` | 1.107 [0.975, 1.130] | 0.936 | 0.155 | 79.7× | -15.25% | 0.535 | 36 / 10,405 |
  | M0_v2_R2 | `p23_mlp_base_v2_r2` | 1.204 [1.046, 1.416] | 1.470 | 0.370 | 68.2× | -12.18% | 0.844 | 28 |
  | M_P_R2 | `p23_mlp_p_r2` | 1.147 [0.968, 1.248] | 1.313 | 0.280 | 74.0× | -11.31% | 0.832 | 31 |
  | M_PM_R2 | `p23_mlp_pm_r2` | 0.964 [0.802, 1.061] | 0.668 | 0.259 | 69.7× | -11.86% | 0.572 | 36 |

  九场的账务恒等式最大误差 ≤ 2.1e-14；三场 MLP 训练各 189 次拟合、torch 显存峰值 120 / 123 / 128 MB。
- **Track 1 登记对照（配对 Bootstrap 10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间）**：

  | 对照 | 全期净夏普差 [90% 区间] | 近 10 折净夏普差 [90% 区间] | 读法 |
  | :--- | ---: | ---: | :--- |
  | Pack P − Base_v2（LGBM） | +0.0293 [-0.2520, +0.4232] | +0.2684 [-0.1304, +0.7959] | 证据不足 |
  | Pack PM − Base_v2（LGBM） | +0.3261 [-0.0362, +0.8601] | +0.7814 [+0.0704, +1.6613] | 证据不足（近 10 折不含 0） |
  | Pack PM − Pack P（LGBM） | +0.2968 [-0.1133, +0.7519] | +0.5130 [-0.1963, +1.2555] | 证据不足 |
  | Pack P − Base_v2（MLP R1） | -0.2126 [-0.5846, +0.1434] | -0.4363 [-1.0633, -0.0733] | 证据不足（近 10 折不含 0） |
  | Pack PM − Base_v2（MLP R1） | -0.1375 [-0.5589, +0.2346] | -0.5976 [-1.2820, -0.2249] | 证据不足（近 10 折不含 0） |
  | Pack PM − Pack P（MLP R1） | +0.0751 [-0.3161, +0.4284] | -0.1613 [-0.6763, +0.2831] | 证据不足 |
  | Pack P − Base_v2（MLP R2） | -0.0568 [-0.4611, +0.2588] | -0.1565 [-0.7101, +0.2094] | 证据不足 |
  | Pack PM − Base_v2（MLP R2） | -0.2400 [-0.6587, +0.1130] | -0.8023 [-1.4376, -0.3438] | 证据不足（近 10 折不含 0） |
  | Pack PM − Pack P（MLP R2） | -0.1832 [-0.5208, +0.1630] | -0.6458 [-1.0890, -0.1830] | 证据不足（近 10 折不含 0） |
  | strict_v2 − legacy：L0_v2 − G2-0-new | +0.0856 [-0.2440, +0.2871] | -0.1169 [-0.7007, +0.1682] | 证据不足 |
  | strict_v2 − legacy：M0_v2 − R1-db03 | +0.0518 [-0.2284, +0.3218] | +0.1718 [-0.1594, +0.6122] | 证据不足 |
  | strict_v2 − legacy：M0_v2_R2 − R2-db03 | -0.1673 [-0.4946, +0.1103] | -0.3446 [-0.6543, +0.1452] | 证据不足 |
  | strict_v2 − legacy：L0_v2 − p13a_base | +0.2847 [-0.1574, +0.5527] | +0.2153 [-0.4435, +0.5818] | 证据不足 |

- **K7 `batch2_blend` 判定（机械规则，`--plan` 产出）**：LGBM 家族最佳 Batch 2 版本 = `L_PM`，对 `L0_v2` 的 ΔSharpe +0.3261、近 10 折 2.2830 → 达标；
  MLP 家族最佳 = `M_PM`，对 `M0_v2` 的 ΔSharpe -0.1375、近 10 折 0.9356 → 不达标。任一家族达标即触发 → **触发**，融合左侧取 `L_PM`、右侧回落到
  `M0_v2`（R2 用 `M0_v2_R2`）。`regime_overlay`：Track 0 放行 → **触发**，胜出融合 = 已跑四场里主评估全期净夏普最高的 `p23_blend_base_v2_r1`
  （1.5524），模式 `R0_DEF` = `defensive`。`--plan` 核对 20 份输入的封存核验记录通过。
- **Track 2 四场融合（截面 Z-score 50 / 50，零重训；跳过的决策时点 0）**：

  | 代号 | 运行 | 两个源（A / B） | 全期净夏普 | 近 10 折 | 种子组极差 | 年化单边换手 | 日线最大回撤 | 6 相位下限 | max abs ρ（T3） | G2 六项（正式 / 新基线） |
  | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | BL_28_R1 | `p23_blend_base_v2_r1` | `p23_lgbm_base_v2` / `p23_mlp_base_v2` | 1.552 | 1.862 | 0.116 | 64.4× | -12.41% | 0.857 | 0.086 | 6 / 6 |
  | BL_28_R2 | `p23_blend_base_v2_r2` | `p23_lgbm_base_v2` / `p23_mlp_base_v2_r2` | 1.362 | 1.730 | 0.300 | 58.6× | -12.75% | 0.931 | 0.064 | 5 / 5 |
  | BL_B2_R1 | `p23_blend_b2_r1` | `p23_lgbm_pm` / `p23_mlp_base_v2` | 1.409 | 1.843 | 0.611 | 67.8× | -12.01% | 0.909 | 0.108 | 5 / 5 |
  | BL_B2_R2 | `p23_blend_b2_r2` | `p23_lgbm_pm` / `p23_mlp_base_v2_r2` | 1.435 | 1.781 | 0.552 | 65.4× | -13.17% | 1.013 | 0.076 | 5 / 5 |
  | REGIME_A | `p23_blend_best_regime_a` | 胜出融合 A 路径 + R0_DEF | 1.680 | 2.072 | 0.208 | 59.8× | -12.75% | 0.934 | 0.064 | 6 / 5 |
  | REGIME_D | `p23_blend_best_regime_d` | 胜出融合 D 路径 + R0_DEF | 1.644 | 1.983 | 0.182 | 55.7× | -12.60% | 0.959 | 0.080 | 6 / 5 |

  | 对照 | 全期净夏普差 [90% 区间] | 近 10 折净夏普差 [90% 区间] |
  | :--- | ---: | ---: |
  | Blend − LGBM（BL_28_R1） | +0.3045 [-0.1539, +0.9005] | +0.3604 [-0.2268, +1.2073] |
  | Blend − MLP（BL_28_R1） | +0.3084 [-0.1100, +0.7436] | +0.3287 [-0.4039, +0.9086] |
  | Blend_D − Blend_A（BL_28_R1） | +0.0222 [-0.1619, +0.2029] | +0.0873 [-0.2230, +0.2765] |
  | Blend − LGBM（BL_28_R2） | +0.1140 [-0.2799, +0.7208] | +0.2281 [-0.3382, +1.0220] |
  | Blend − MLP（BL_28_R2） | +0.1584 [-0.2783, +0.6249] | +0.2597 [-0.4813, +0.8512] |
  | Blend_D − Blend_A（BL_28_R2） | +0.1009 [-0.1265, +0.2239] | +0.0495 [-0.1819, +0.2845] |
  | Blend − LGBM（BL_B2_R1） | -0.1652 [-0.6371, +0.4771] | -0.4403 [-1.2897, +0.4981] |
  | Blend − MLP（BL_B2_R1） | +0.1648 [-0.1852, +0.7238] | +0.3094 [-0.4756, +0.8942] |
  | Blend_D − Blend_A（BL_B2_R1） | +0.1091 [-0.0838, +0.2625] | +0.2246 [-0.0796, +0.4161] |
  | Blend − LGBM（BL_B2_R2） | -0.1388 [-0.6909, +0.4219] | -0.5019 [-1.2710, +0.4075] |
  | Blend − MLP（BL_B2_R2） | +0.2317 [-0.2487, +0.7183] | +0.3111 [-0.3875, +0.9267] |
  | Blend_D − Blend_A（BL_B2_R2） | +0.1022 [-0.1184, +0.3712] | +0.2850 [-0.0072, +0.5071] |
  | Blend_B2 − Blend_28d（R1） | -0.1436 [-0.3596, +0.2634] | -0.0193 [-0.4500, +0.3742] |
  | Blend_B2 − Blend_28d（R2） | +0.0733 [-0.2314, +0.3535] | +0.0513 [-0.3041, +0.4414] |
  | Regime_A − Blend_A（胜出融合） | +0.1276 [-0.0317, +0.2670] | +0.2096 [+0.0154, +0.4203] |
  | Regime_D − Blend_D（胜出融合） | +0.0692 [-0.0918, +0.1600] | +0.0337 [-0.0991, +0.3134] |

  16 条对照的全期净夏普差区间都跨 0（证据不足）；近 10 折区间不含 0 的两条都为正：Regime_A − Blend_A +0.2096 [+0.0154, +0.4203]、
  Blend_D − Blend_A（BL_B2_R2）+0.2850 [-0.0072, +0.5071]。「同时击穿夏普、极差与 6 相位下限（目标 0.90）」：四场融合都不同时成立——`BL_28_R1` 只差
  6 相位下限（0.857），另三场只差种子组极差。
- **G2 六项核心门槛与复核提名名单（两套参照并列，第 5 项用 `p23_ref_t3_dev` 合规恢复）**：Track 1——`L_P` 5 / 4、`L_PM` 5 / 5（两套参照都只差
  种子组极差 0.449）、`M_P` 4 / 4、`M_PM` 5 / 4、`M_P_R2` 5 / 4、`M_PM_R2` 4 / 3，**对两套参照都是 0 个全过**；Track 2——`BL_28_R1` **6 / 6**、
  `BL_28_R2` 5 / 5、`BL_B2_R1` 5 / 5、`BL_B2_R2` 5 / 5、`REGIME_A` 6 / 5、`REGIME_D` 6 / 5。复核提名名单：对正式参照 `p13a_base` 是 `BL_28_R1`、
  `REGIME_A`、`REGIME_D`；对新基线 `G2-0-new` 是 `BL_28_R1`；双参照都过的是 **`BL_28_R1`（28 维 LGBM × 28 维 MLP）**。按第 5 节第 4 条只写入
  名单，封存盲测集与实盘前瞻封存区一个字节都没有读。另：第 5 项里 `L_P` 对 `p23_ref_t3_dev` 的 max |ρ| 是 0.193，贴着 0.20 的上限
  （其余候选都不超过 0.120）。
- **第七项观察门槛（只观察）**：试验池加入 Phase 23 后 85 场、`n_raw` 255、**`N_eff` 2.7360**（基线 2.78 → 没有突破）、`sr_var_daily` 3.2011e-04；
  中位集成组 `DSR(N_eff) ≥ 0.95` 的 12 / 13 场（未过的是 `M_PM_R2` 0.9468）、三个集成组全过 8 场、`DSR(N_raw)` 过线 0 场。6 相位下限 ≥ 0.90 的：
  `L_PM` 1.018、`BL_28_R2` 0.931、`BL_B2_R1` 0.909、`BL_B2_R2` 1.013、`REGIME_A` 0.934、`REGIME_D` 0.959（`BL_28_R1` 0.857）。
- **1,000 U 可执行稳健性（40 个受限格：六套预测 + 四场融合 × 5 U / 10 U × A / D）**：拒单名义占比 0.04% ~ 0.40%（上限 1.0%）；相对同路径连续
  数量的净夏普回撤 > 0.10 的只有 `p23_mlp_base_v2_r2` 的两个 10 U 格（A +0.179、D +0.106），其余 38 格都在 0.10 以内；全部受限格的事后敞口
  观测覆盖完整。D 路径连续数量相对 A 路径：十套预测集全部净夏普上升、年化单边换手下降（D 路径最高的是 `p23_d_blend_base_v2_r1` 1.575，
  换手 64.4× → 59.1×）。
- **口径说明（请研发团队确认）**：
  1. **MLP 单场耗时**：裁决 K15 按同骨架 `p22_r1_six` 外推单场约 4.3 小时、三场约 13 小时；实测墙钟 8.7 / 8.6 / 9.0 小时（31,447 / 30,849 / 32,256
     秒，合计 26.3 小时），每轮耗时是 `p22_r1_six` 的 2.0 倍（35.9 对 18.3 秒 / 轮，逐折比值 1.75 ~ 2.04）。排查：机器状态正常；「计划任务
     BelowNormal 优先级」假设被实测否定（首场全程 BelowNormal 8.7 小时；第二场开跑 8 分钟后把进程树调到 Normal，每轮耗时没有变化；第三场
     全程 Normal 用了 9.0 小时）；本阶段全部配置按登记显式打开的 `trading.execution_watch` 让训练内回放的单块耗时增加 20% ~ 50%
     （CPU A/B：2 折 × 2 种子 × 4 轮，48 ~ 56 对 37 毫秒 / 块）；
     其余未归因（同一配置 1 个 worker 的静默干跑每轮比 3 个 worker 的正式运行快 1.75 ~ 1.8 倍）。该开关只观测、不改变任何成交或数值。
     请确认：训练内回放是否需要这个只读观测开关（关掉可省两到三成训练时间），以及 K15 的耗时口径是否按实测更新。
  2. **融合场汇总里的训练诊断**：融合是零重训，汇总沿用训练运行的报告模板——「同口径训练曲线」照抄 B 侧（MLP）的 189 次拟合，「训练安排」把
     两侧 6 个成员合在一起统计（拟合次数 126 = LGBM 63 + MLP 63，每轮更新步数混合了 LGBM 的提升轮数与 MLP 的时间块数）。只描述。
  3. **`p23_mlp_pm` 第 0 折的两列不可估计**：Deribit DVOL 自 2021-03-24 起才有数据，第 0 折拟合段整列缺失，`btc_dvol_chg_24h` /
     `btc_iv_rv_spread` 按既有规则对全部行固定填 0.0（汇总「无法估计的附加列」已列出，9 / 9 个种子）；LGBM 原生处理缺失。
  4. **衰减比的两个口径**：横向对比首页的「因果 / 全窗的中位比 0.548」是 9 条集成组账本逐条比值的中位数；追加 3 的 0.542 是中位数之比
     （因果中位 1.463 / 全窗中位 2.696）。同名不同义，两个数值都对。
  5. **R2 的预测文件**：`--reuse-alt` 评估把并行选轮检查点作为本场的主预测 `predictions_<组>.parquet` 落盘；R2 叠加格与融合场的 R2 一侧读的
     都是 R2 评估运行自己目录里的这一份（汇总登记 `reused_alt` 与 `alt: true` 的来源），不是源训练目录的 `predictions_alt_*`。
  6. **K7 的两侧**：MLP 家族的「最佳 Batch 2 版本」按全期净夏普取 `M_PM`，它对 28 维基线的 ΔSharpe 为负 → 右侧回落到 `M0_v2`；条件两场因此是
     「LGBM + Pack P+M × MLP 28 维」，不是「两个家族各取最佳」。带 Batch 2 一侧的融合没有更好：`L_PM` 自身的种子组极差（0.449）被带进了融合
     （0.611 / 0.552）。
  7. **复核提名名单只是描述**：`BL_28_R1` 对左侧 LGBM 与右侧 MLP 的配对增量都是证据不足（区间跨 0），6 相位下限 0.857 没到观察目标 0.90；
     `REGIME_A` / `REGIME_D` 对新基线只差种子组极差。是否进入盲测解封评审留研发团队书面裁定。
  8. **Gate 记录器的复用（裁决 K13）**：`scripts/compare_phase23.py` 复用 `scripts/compare_phase22.py` 的记录器与核验器，只换产出记录的入口名与
     必测范围（阶段二十二的必测文件加 `tests/test_phase23_*.py`），判据与第三轮相同。入库报告的 Gate 结论行引用最终代码提交 `e41f2dd`
     上的记录；此后的提交只增加 `reports/` 与文档（`docs/`、`AGENTS.md`、`PROGRESS.md`），都在记录器监视的路径之外，所以没有为它们重出记录。
- **工程记录**：
  1. **两次被闸拒绝的启动（都零产物，正式产物各只生成一次）**。(a) 2026-12-25 21:54 条件融合场 `p23_blend_b2_r1` 首次启动：训练后编排脚本
     （scratch，不入库）把 `--blend-preds` 的目录名拼成 `outputs/lgbm_pm`（误去掉 `p23_` 前缀），流水线第一道闸 `check_blend_config` 以
     「没有 config_snapshot.yaml」拒绝，1 秒退出；修正脚本并加「只构造命令不运行」的干跑模式（两场融合的源目录、22 个格 ID 在真实 `--plan`
     上逐一核对）后 21:57 重启，生成的两份配置头注释里同一处拼接错误一并改对（正文未动）。(b) 2026-12-25 22:08 Track 2 的 22 格首次启动：
     格库读融合预测走组级复用的完整性闸 `pipeline.load_reused_groups`，该闸按单源运行的口径核对成员折训练诊断（恰好 3 个成员），而融合汇总
     的成员登记是两个源的成员各带源运行名（共 6 个，`blend.blend_members` 的既定结构），三个进程都在第一格加载预测时被拒（22 秒）。修法：
     让闸认识融合来源——按 `blend.sources` 的两个源 × 组内种子逐键核对（更具体而不是更宽；不带 `blend` 登记的运行仍按单源口径）；在端到端
     冒烟测试里让真实的闸读真实的融合输出（少一个成员 / 源运行名对不上 / 去掉 `blend` 登记三种破坏都被拒）并从闸的产物落一个 Track 2 的
     D 路径叠加格。`pipeline.py` 不在折缓存指纹模块里，改动只影响带 `blend` 登记的来源。修复后四个真实融合来源只读核对通过，22:23 重启、
     22:40 完成。
  2. **MLP 进程的优先级**：训练链经计划任务启动，进程为 BelowNormal；首场全程如此（8.7 小时）。2026-12-25 03:48（第二场开跑 8 分钟后）把
     进程树调到 Normal（只改调度、不改任何数值），每轮耗时没有变化，此后两场在 Normal 下各用 8.6 / 9.0 小时（见口径说明 1）。
  3. **Gate 1 记录第一次运行作废**：22:55:45 启动后，工程侧误把配置索引的阶段二十三段落写进 `configs/indep_ai/README.md`（在记录器监视的
     路径内），26 秒后恢复到提交状态；记录器只在开始 / 结束两个时点采样、没有任何测试读取该文件，但「记录运行期间检出干净」不再严格成立，
     遂终止该次运行（未写出记录）并于 23:05:42 在同一提交 `e421bc8` 上重出。
  4. **第二次运行在 `e421bc8` 上抓到 2 个失败（2451 passed / 2 failed，都是慢档用例，日常档与此前的定向运行没有覆盖到），修于 `e8a6a12`**：
     (a) `tests/test_phase12a_quad_and_tcn.py` 的「下层文件不出现联合层路径字面量」锁——`src/indep_ai/batch2_features.py`
     的模块说明里「不导入 `src.data_ext` / `src.joint`」这句隔离声明本身含该字面量；改写为「不导入数据扩展线与联合层的任何模块」，AST 隔离
     不变（模块从未导入联合层）。该模块的源码在声明 Batch 2 特征组时计入折缓存指纹，所以 `p23_lgbm_p` / `p23_lgbm_pm` / `p23_mlp_p` /
     `p23_mlp_pm` 已落盘的按折标记如再次启动会按设计退役为 `stale`——正式运行已完成，入库汇总与数值不受影响（口径说明，请研发团队确认）。
     (b) `tests/test_phase16_cost_training.py` 的 `cost_aware` 配置前缀登记表缺 `p23_`：追加前缀并登记 Track 1 带该块的 6 份配置（三场 MLP +
     各自的并行选轮评估；融合场的正文是 LGBM、不带）。修后第三次运行（`e8a6a12`）2453 passed / 0 failed / 0 skip（pytest 1,313.84 秒，
     墙钟 22 分 25 秒），第一份横向对比报告 2026-12-26 00:00 ~ 00:02 用它生成。
  5. **入库复现用例在真实报告上的首跑失败（测试缺陷，修于 `2d3ab6a`）**。横向对比的入库复现用例
     `tests/test_phase23_compare.py::test_landed_p23_report_is_reproduced_from_the_landed_runs`（`historical` 层，Gate 1 档不选它；报告落盘之前
     按设计跳过，此前只在合成树的伪造登记册上覆盖过）在第一份报告生成后单独运行即失败：重建结果与入库报告不同——首页 ④ 里 Track 2 的
     六项全过从 3 / 1 / 1 变成 0 / 0 / 0。定位：同一个构建在 pytest 之外逐字节复现（JSON 逐叶零差异、Markdown 478 行零差异），按 pytest 的
     方式导入测试模块之后重建也零差异，所以差异只来自 pytest 会话——`tests/conftest.py` 的 session 级 autouse 夹具 `_fixture_rule_sources`
     把纯规则参照登记册换成合成树那一份，读真实检出里登记在册的 `p23_ref_t3_dev` 的用例必须申请 `production_rule_sources`；`-vv` 日志里
     重建出的证据是 `blocked_source：p23_ref_t3_dev 没有登记为可信的开发期专用来源`（入库报告是 `ok`）→ 第 ⑤ 项暂停、不计通过。
     修法：用例补 `production_rule_sources` 一个参数（纯测试改动，不动 `src/` 与配置）。修后单测 1 passed（142 秒）；`historical` 层本地
     1 passed / 107 skipped（127 秒，107 条都是依赖越窗纯规则参照、按封存红线不读取的既有用例）。
  6. **第四、五次运行与报告重生成**。`tests/` 与 `configs/` 都在记录器监视的路径内，`e8a6a12` 的记录不能代表改过测试与配置索引的检出，
     第一份报告随之作废（未提交）。第四次（`2d3ab6a`，00:25:02 启动）跑到第 8 分钟时工程侧意识到配置索引的阶段二十三段落也在监视路径内、
     必须先于记录提交，按进程树终止（未写出记录、上一份记录未被覆盖）；补上配置索引（`e41f2dd`）后第五次运行：官方范围 2453 passed、0 failed / 0 error / 0 skip，Ruff 恰好只有锁定目录既有的 6 条 B905，
     提交 `e41f2dd` 干净检出（开始、结束与消费三个时点一致），pytest 1,535.88 秒（25 分 36 秒），墙钟 00:33:56 ~ 01:00:02（26 分 06 秒；
     计划任务 BelowNormal 优先级）。报告于 2026-12-26 01:00:42 ~ 01:02:42 用这份记录重新生成，与第一份（用 `e8a6a12` 的记录生成、未提交）只有「生成时刻 / Gate 结论」那一行不同，其余 477 行逐字相同（已 diff 核对）。
  7. **耗时**：LGBM 三场各 459 ~ 493 秒；MLP 三场见口径说明 1；R2 三场各 265 ~ 269 秒；融合四场各 261 ~ 304 秒；Track 1 的 30 格 976 秒、
     Track 2 的 22 格 977 秒（各 3 个进程，单格 97 ~ 360 秒）；63 格登记核对 28 秒；横向对比报告构建约 2 分钟。Gate 1 记录的 pytest 耗时
     第三次 1,313.84 秒、第五次 1,535.88 秒——同一套 2,453 个用例、同一晚相差 17%，没有做同时段对照，不作为口径。
  8. **测试**：日常档（命令行 Normal 优先级）1812 passed、113 秒（`e421bc8` 上）；最终代码提交 `e41f2dd` 上日常档复测 1812 passed、98 秒。
     Gate 1 记录 `outputs/_gate1/p23.json`（格式 v4，在 `e41f2dd` 上实际跑出）：官方范围 2453 passed、0 failed / 0 error / 0 skip，Ruff 恰好只有锁定目录既有的 6 条 B905，
     提交 `e41f2dd` 干净检出（开始、结束与消费三个时点一致），pytest 1,535.88 秒（25 分 36 秒），墙钟 00:33:56 ~ 01:00:02（26 分 06 秒；
     计划任务 BelowNormal 优先级）。全量档在本提交之后的检出上运行，结果记入文末的追加 5。
  9. `compare_p23.overlay_facts` 对缺 `execution_watch` 的格记空字典（由 `check_cell` 统一拒绝）；`docs/PHASE15B_G2_TCN_72H_SPEC.md` 仍是
     未跟踪文件，按既定处理不提交、不删除。

### 2026-12-26 · 追加 5：全量档结果

- 全量档（最终检出 `00d1e98`，计划任务、运行期间仓库不动）2,454 passed、107 skipped，pytest 1,478.47 秒（24 分 38 秒），墙钟 01:08:22 ~ 01:33:02（24 分 40 秒）。107 个 skipped 都是依赖登记到 `2026-11-30` 的越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed；`historical` 层实际运行的只有阶段二十三的入库复现用例
  （带上库报告的生成时刻与 Gate 结论逐字节重建），通过。
- 全量档 = Gate 1 档的 2,453 条 + `historical` 层的 108 条；用于报告的 Gate 1 记录仍是 `e41f2dd` 上的那一份（`00d1e98` 与本提交只含 `reports/` 与文档，
  记录器监视的路径零改动）。

### 2026-12-26 · 追加 6：合并记录与登记册身份勘误

- **合并**：研发团队 2026-12-26 同意合并。`feat/p23-batch2-orthogonal-alpha`（`3f1b383`，基点 `main` = `3f133d9`）以 `--no-ff` 合入 `main`，合并提交 `67e39a8`
  （父提交 `3f133d9` + `3f1b383`；合并后的树与分支尖相同，锁定区对旧 `main` 零改动）。合并前核对：`origin/main` 仍是 `3f133d9`，没有别的会话、工作树或
  计划任务在使用检出。合并后另有两个只含文档的提交：`74a6008` 归档 `docs/PHASE15B_G2_TCN_72H_SPEC.md`、`95e1d64` 在 `AGENTS.md` / `PROGRESS.md`
  记录合并。
- **合并后的全量档暴露一处缺陷（`main` 当时还没有推送）**：`95e1d64` 上全量档 1 failed / 2,452 passed / 108 skipped（pytest 1,519.32 秒，
  墙钟 03:31:27 ~ 03:56:48）。`test_the_registered_dev_window_rule_reference_resolves_and_the_cross_window_one_stays_sealed` 报 `blocked_source`，入库复现用例因同一原因
  被跳过。根因：`compare_p9.RULE_DEV_SOURCES` 里 `p23_ref_t3_dev` 的 `config_snapshot.yaml` / `summary.json` 的大小与 SHA-256，2026-12-24 首次登记时
  取的是工作区副本的字节——Windows 上写出的 CRLF 版本（10,699 / 174,535 字节）；git 按 `.gitattributes`（`* text=auto eol=lf`）存的是 LF 版本
  （10,262 / 167,756 字节）。原始副本一直留在工作区，所以分支上的测试与报告都相符；`git checkout main` 加合并第一次重新写出这两个文件，身份核对即失败。
- **影响**：在任何一个全新检出上（研发团队的机器、新工作树、CI），`p23_ref_t3_dev` 会被判 `blocked_source` → T3 相关性缺证 → G2 第 5 项暂停 →
  `BL_28_R1` 不再是双参照 6/6、复核提名名单为空，入库报告无法逐字节复现。追加 4 里「第 5 项用 `p23_ref_t3_dev` 合规恢复」只在原始工作区里成立。
- **修法（`76a4a29`，合并后的修复提交：只改登记字面量与注释，加一条回归用例）**：按提交字节重新登记这两个文件——`config_snapshot.yaml`
  10,262 字节 / `cb1eaffff4d88157fb93a438f4eff2a8a28ff9338f86f242c045192a0d7997d7`、`summary.json` 167,756 字节 /
  `636c2e7a684b82e570f3644bc0d9c6498052654fe38e95d1f809a98d952661b9`；内容不变、只差行尾（把现在的文件逐行换成 CRLF，得到的正是原来登记的两个摘要）；
  `daily_nav.csv` 在 `outputs/` 不入库，登记不变。回归用例 `test_the_registered_identity_is_the_committed_bytes_not_a_working_copy` 用
  `git cat-file blob HEAD:<路径>` 逐字节核对登记身份（修前在 `95e1d64` 的字面上失败：10,262 ≠ 10,699）。入库的对比报告一个字节都没有变：
  入库复现用例在重新检出的文件上通过（152 秒）。
- **验证**：定向 11 条通过；日常档 1813 passed、117 秒；修复后全量档（`main` 头 `76a4a29`，计划任务、运行期间仓库不动）2,455 passed、107 skipped，pytest 1,651.67 秒（27 分 32 秒），墙钟 04:08:01 ~ 04:35:35。
- **口径说明（请研发团队确认）**：登记册的身份以「提交里的字节」为准（检出恒为 LF），不能用工作区副本算；本次只换了行尾口径，三个文件的内容与
  2026-12-24 登记时逐行相同，登记册注释里「经研发团队确认、随代码评审入库」的那一场运行不变。用于报告的 Gate 1 记录仍是 `e41f2dd` 上的那一份
  （报告未变，修复由合并后的全量档作证）。
- 同批入库的 `docs/PHASE15B_G2_TCN_72H_SPEC.md`（Phase 15-B 的第二份规格书原件，6,503 字节，内容最后修改于 2026-12-19 14:46；此前一直是主检出里的
  未跟踪文件，见 `docs/PHASE19_REGISTER.md` 第 7 条）内容原样、一字未改；它点名的 `p15b_g2_*` 配置与 `reports/indep_ai/phase15b_ai_next/` 在仓库里
  不存在，从未按它执行——归档不改变任何已登记的口径，是否按它立项留研发团队裁定。
- 复核提名名单（`BL_28_R1` / `REGIME_A` / `REGIME_D`）与追加 4 的 8 条口径说明不因合并而变化；封存盲测集与实盘前瞻封存区一个字节都没有读。

<!-- APPEND-MARKER -->
