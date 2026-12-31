# `configs/joint/` 配置索引（联合统一账户层 `src/joint/`）

联合层把纯规则三支柱（`T3_ASVOL`）与独立 AI 线的一条 AI 腿放进同一份现金与保证金池做逐小时回放。运行入口 `scripts/run_phase12a_quad.py`（`--smoke-test` 用合成面板、只写 `outputs/`）。

## 历史配置（阶段十二-A / 十二-B / 十四；只读复查用，不要再跑）

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p12a_quad_q0_rule_only` / `p12a_quad_q1_ai06` / `p12a_quad_q2_ai10` | 阶段十二-A 的零回归自检 `Q0` 与 AI 腿 0.60× / 1.00× 两档（研究对照窗；登记到 2026-11-30，含封存期，按封存红线不再读取） |
| `p12b_quad_q1_vfix` / `p12b_quad_q1_guard` / `p12b_quad_q2_guard` / `p12b_quad_q1_lag1h` / `p12b_quad_q2_lag1h` | 阶段十二-B 的实盘风控补丁 `Q1_VFIX`（AI 预算参数同步修正）、保证金警戒 `Q1_GUARD` / `Q2_GUARD`、AI 腿指令延迟成交压测 `Q1_LAG1H` / `Q2_LAG1H`；`Q1_GUARD` 是模拟盘冻结冠军的配置来源 |
| `p12b_sens_q1_*` / `p12b_sens_q2_*` | 阶段十二-B 修订 3 的旧窗数据修订敏感性（`fund` / `metrics` / `both`：只改输入面板路径，其余逐字不变） |
| `p12b_blind_*` | 阶段十二-B 的盲测预检锁与五个盲测候选（`B_T3` / `B_A3` / `B_Q1` / `B_Q1G` / `B_Q2G`）；盲测已判决，配置保留 |
| `p14_t3_guard_dev` / `p14_t3_guard_blind_early` | 阶段十四 `T3_GUARD` 对照（`T3_ASVOL` 只加三个保证金警戒键，`ai.enabled: false`） |

## 本轮验证（阶段二十四 Track 3：四支柱联合统一账户 `Q_v2`；各只跑一次）

六份必跑配置共同的底：规则三腿 = `configs/portfolio/p23_ref_t3_dev.yaml`（`T3_ASVOL` 原锁定配置，纯开发窗面板 `outputs/p23_dev_t3_panels`，样本外 2023-12-01 ~ 2026-05-31，913 天）+ 盘后全永续腿保证金警戒（杠杆 > 2.5× 或保证金率 < 30% 触发、减到 2.0×）；AI 腿读预测源的组级预测（`predictions_g{1,2,3}.parquet`，SHA-256 钉在各配置的 `ai.reuse_preds_sha256`）的尾部子窗（口径 K17 / K18）。三个新开关 `carry.account.internal_netting`、`carry.account.maker_fill_model` 与 AI 段的 `group_preds_mode` 在旧配置里不出现，缺省关闭。登记在 `docs/PHASE24_REGISTER.md` 与 `docs/phase24_matrix.yaml` 的 `track3_joint_q_v2`；结论见 `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`。

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p24_q_base_a3` | 基线：AI 源 `p13a_base`、规则 `a3_legacy`（阶段十一 `A3` 的交易映射，不开新开关）、预算 0.60×、轧差关、Maker ideal。现役 `Q1_GUARD` 的纯开发窗同构原型：0.08% 档跨组中位净夏普 1.752、0.15% 档 1.470、日线最大回撤 -12.74%、最低保证金率 37.05% |
| `p24_q_bl28_06` | AI 源 `p23_blend_base_v2_r1`、规则 `p23_db03_a`（阶段二十三 A 路径 + 统一 P0 执行基线）、预算 0.60×、轧差关、Maker ideal：1.931（对基线 +0.179 [-0.150, +0.559]，证据不足） |
| `p24_q_regd_06` | 同上换规则 `p23_db03_d_r0def`（D 路径 0.5 + `R0_DEF`）、预算 0.60×：1.927（+0.175 [-0.155, +0.556]，证据不足） |
| `p24_q_regd_10` | 同上换预算 1.00×：2.308（+0.556 [+0.015, +1.203]，区间不含 0） |
| `p24_q_regd_10_net` | 同 `p24_q_regd_10`，另开跨支柱内部轧差：2.309（对同配置不轧差 +0.0009 [+0.0005, +0.0015]；省费占四腿手续费 0.38%，13 个小时有配对） |
| `p24_q_regd_10_net_mk` | 同 `p24_q_regd_10_net`，Maker 档换 `bar_touch_fallback` 触价回退模型：Taker 四档与 `p24_q_regd_10_net` 逐位相同；Maker 档净夏普 2.375，相对理想 Maker 的 2.460 为 -0.085 [-0.128, -0.031] |

启动：`uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`（5 档成本 × 3 个集成组；单场约 5 ~ 9 分钟，三个集成组的闸世界同时构建时每个进程约 15 GB，本机 64 GB 里至多两个联合进程同时建世界）。条件触发的两场 `p24_q_capb2_10_net` / `p24_q_t3reg_regd_10_net` 的触发条件（K8 / K16）都不成立，没有落配置。

只读入口：`scripts/compare_phase24.py`（横向对比 → `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。

## 阶段二十五 · 多支柱联合统一账户 `Q_v3`（零运行）

登记在 `docs/PHASE25_REGISTER.md` 与 `docs/phase25_matrix.yaml`。联合层新增默认关闭的 `extra_ai_legs: []`——每条扩展腿登记名称、`reuse_preds`（组级预测的来源运行）、`group_preds_mode`、风险预算与九段 AI 配置，与 CTA / Carry / OI_Rev / AI 腿共用同一份现金与保证金池以及 `margin_guard_mode: all_perp_deleverage`、`carry.account.internal_netting`、`cost.maker_fill_model: bar_touch_fallback`；全关时与阶段二十四的 `QuadAccount` 逐位零回归（`tests/test_phase25_joint_v3.py`）。三个独立门槛 `K_MID` / `K_SHORT` / `K_CARRY` 都不过线，按规格书「全部新支柱独立证伪、不拼凑 Q_v3」，五场条件联合运行 `p25_q3_carry_v2` / `p25_q3_midcap` / `p25_q3_short` / `p25_q3_full` / `p25_q3_full_mk` 一场都没有跑，本目录没有落任何 `p25_q3_*` 配置。只读入口：`scripts/compare_phase25.py`（`--carry-report` 写 Track 3 的三段指标与 K_CARRY；横向对比 → `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。

## 本轮验证（阶段二十六 Track 4：5 年 `Q_v2` 大考、`Q_v3` 条件运行与容量审计；各只跑一次）

登记在 `docs/PHASE26_REGISTER.md` 与 `docs/phase26_matrix.yaml` 的 `track4a_5y_full_stress` / `track4b_joint_q_v3`。五份配置共同的底与阶段二十四相同——规则三腿 = `configs/portfolio/p23_ref_t3_dev.yaml` 的 `T3_ASVOL` 原锁定配置 + 盘后全永续腿保证金警戒；AI 腿读预测源的组级预测（`predictions_g{1,2,3}.parquet`，SHA-256 钉在各配置的 `ai.reuse_preds_sha256`，走口径 K17 / K18 的尾部子窗闸）——只换窗口与 Carry 段：

- 两场 5 年窗必跑（Track 4A）：规则三腿读 `outputs/p25_dev_carry_5y_panels`（2020-07-01 ~ 2026-05-31 23:00 UTC），样本外 2021-03-01 ~ 2026-05-31（1,918 天，与独立 AI 线 21 折开发验证窗同窗）；AI 段登记的是预测源面板 `outputs/p13a_dev_panels/panel` 的尾部子窗（21 折 = 源 21 折，折号偏移 0）。两场是阶段二十四近期窗两场的 5 年同构，其余常数逐键相同；同窗的纯规则对照是 `configs/portfolio/p26_t3_5y.yaml`。
- 三场近期窗 `Q_v3`（Track 4B，样本外 2023-12-01 ~ 2026-05-31，913 天；条件触发，未触发的不补跑）：`K_CARRY26` 过线 → `p26_q3_carry`；`K_SLOW` / `K_STATARB` 不过线 → 没有 `p26_q3_slow` / `p26_q3_full` / `p26_q3_statarb`，`extra_ai_legs` 与阶段二十六的腿键 `shared_universe` 在本阶段没有任何正式运行使用（只由单测覆盖）；存在近期窗 `Q_v3` 场 → 胜出候选（0.08% 档跨组中位净夏普最高）另跑 `p26_q3_best_mk` 与 `p26_q3_best_5y`。5 年窗上轧差恒等式的断言上限按窗口小时数与期末权益放大（近期窗不变；口径 K26-17，登记追加 5）。

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p26_q_base_a3_5y` | 5 年窗（1,918 天）：阶段二十四 `p24_q_base_a3` 的 5 年同构——AI 源 `p13a_base`、规则 `a3_legacy`、预算 0.60×、轧差关、理想 Maker：0.08% 档跨组中位净夏普 1.398、年化 21.49%、日线最大回撤 -15.15%；0.15% 档 1.138；Maker 档 1.546 / 年化 24.32%；中位集成组 `g1` 的最低保证金率 37.41%、保证金警戒触发 8 次；14.7 分钟 |
| `p26_q_v2_5y` | 5 年窗：阶段二十四 `p24_q_regd_10_net` 的 5 年同构——AI 源 `p23_blend_base_v2_r1`、规则 `p23_db03_d_r0def`（D 路径 0.5 + `R0_DEF` + 缩放后死区 / 订单复核）、预算 1.00×、内部轧差、1H 触价回退 Maker：0.08% 档跨组中位净夏普 1.996、年化 36.62%、日线最大回撤 -12.64%；0.15% 档 1.726；触价回退 Maker 档 2.100 / 年化 39.00%；中位集成组 `g2` 的最低保证金率 37.80%、保证金警戒触发 9 次；内部轧差 31 个小时（返还 +0.21% 初始净值，占四腿手续费 0.35%）；14.7 分钟 |
| `p26_q3_carry` | 近期窗（913 天）Q_v3：`K_CARRY26` 过线触发——骨架 `p24_q_regd_10_net`，只把 Carry 段的三个规则键换成 `Track1_best`（`p26_carry_t15_econ10`：入场 0.15 / 0.15 → 0.10 / 0.10、离场 0.05 → 0.03），理想 Maker：0.08% 档跨组中位净夏普 2.289、年化 41.52%、日线最大回撤 -11.47%；0.15% 档 2.050；Maker 档 2.429 / 年化 44.67%；中位集成组 `g1` 的最低保证金率 38.04%、保证金警戒触发 4 次；内部轧差 18 个小时（返还 +0.08% 初始净值，占四腿手续费 0.46%）；6.8 分钟 |
| `p26_q3_best_mk` | 近期窗 Q_v3：胜出候选 `p26_q3_carry` 只换 `cost.maker_fill_model: bar_touch_fallback`（Taker 四档与胜出候选逐位相同，只在 Maker 档生效）：0.08% 档跨组中位净夏普 2.289、年化 41.52%、日线最大回撤 -11.47%；0.15% 档 2.050；触价回退 Maker 档 2.386 / 年化 43.62%；中位集成组 `g1` 的最低保证金率 38.04%、保证金警戒触发 4 次；内部轧差 18 个小时（返还 +0.08% 初始净值，占四腿手续费 0.46%）；6.4 分钟 |
| `p26_q3_best_5y` | 5 年窗 Q_v3：胜出候选 `p26_q3_carry` 换触价回退 Maker 与 5 年窗（= `p26_q_v2_5y` 只换 Carry 段的三个规则键）：0.08% 档跨组中位净夏普 1.935、年化 35.54%、日线最大回撤 -11.99%；0.15% 档 1.673；触价回退 Maker 档 2.071 / 年化 38.21%；中位集成组 `g2` 的最低保证金率 37.96%、保证金警戒触发 11 次；内部轧差 32 个小时（返还 +0.22% 初始净值，占四腿手续费 0.37%）；14.3 分钟 |

启动：`uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`（5 档成本 × 3 个集成组；近期窗约 7 分钟、5 年窗约 15 分钟，一个联合进程建世界时十几 GB、5 年大窗串行）。只读入口：`scripts/compare_phase26.py`（横向对比 → `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`，`--capacity-audit` 在同一次构建里落盘 Track 4C 的容量审计；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。晋级五项门禁（规格书第 5 节）的判定只在横向对比报告里给出，上表只描述单场汇总。

## 本轮验证（阶段二十七 Track 3：闲置保证金机会型 Carry 副档与统一保证金只读参考；三场必跑、串行、各只跑一次）

登记在 `docs/PHASE27_REGISTER.md`（第 3.4 节、口径 K27-8 / K27-9 / K27-15）与 `docs/phase27_matrix.yaml` 的 `track3_idle_carry`。三场配置共同的底与阶段二十四相同——规则三腿 = `configs/portfolio/p23_ref_t3_dev.yaml` 的 `T3_ASVOL` 原锁定配置 + 盘后全永续腿保证金警戒；AI 腿读预测源的组级预测（`predictions_g{1,2,3}.parquet`，SHA-256 钉在配置里）。机会型副档是 Carry 段的四个默认 `null` 的规则键（`idle_entry_ann_fund 0.10 / idle_exit_ann_fund_7d 0.03 / idle_max_perp_leverage 1.00 / idle_max_spot_weight 0.27`）：8H 决策点只在账户开盘前已持永续总杠杆 `<= 1.00x` 且现货总权重（含排队开仓）`< 27%` 时放行 `[0.10, 0.15)` 区间的候选，仍受持仓数 / 主档现货配额 / 账户级保证金上限约束，另加 27% 的机会型现货封顶；开关打开时全部既有持仓的 7 日年化离场线从 5% 变成 3%。`carry.account.spot_collateral_ratio`（默认 `0.0` = Classic 分离钱包）只允许出现在只读参考那一场。

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p27_q3_carry_idle` | 近期窗（913 天）必跑：骨架 `p24_q_regd_10_net.yaml` 只在 Carry 段追加机会型副档四个键，理想 Maker、Classic：0.08% 档跨组中位净夏普 2.364、年化 43.73%、累计 +147.80%、日线最大回撤 -11.80%；0.15% 档 2.023；Maker 档 2.413；中位集成组 `g3` 的最低保证金率 37.75%、保证金警戒触发 4 次、封顶压缩 21 次（基线 8、全量 Carry 10% 34）；机会型候选 4,331 个、成交 25 对；内部轧差 16 个小时（返还 +0.07% 初始净值，占四腿手续费 0.39%）；7.6 分钟 |
| `p27_q3_carry_idle_5y` | 5 年窗（1,918 天）必跑：骨架 `p26_q_v2_5y.yaml` 只在 Carry 段追加同款四个键，1H 触价回退 Maker、Classic：0.08% 档跨组中位净夏普 1.946、年化 36.09%、累计 +404.93%、日线最大回撤 -12.56%；0.15% 档 1.694；触价回退 Maker 档 2.030；中位集成组 `g3` 的最低保证金率 37.75%、保证金警戒触发 12 次、封顶压缩 76 次（基线 48、全量 Carry 10% 89）；机会型成交 62 对；内部轧差 35 个小时（返还 +0.24% 初始净值，占四腿手续费 0.40%）；16.1 分钟（Maker 档与近期窗同款场不可直接对比，口径 K27-15） |
| `p27_q3_carry_pm75_ro` | 近期窗**只读情景参考、不进主晋级榜**：骨架 `p26_q3_carry.yaml`（全量 Carry 10%）只加 `carry.account.spot_collateral_ratio: 0.75`——模拟币安统一保证金账户对现货的保守质押折算（`futures_equity = USDT 现金 + 0.75 × 现货市值 + 永续浮盈`）：0.08% 档跨组中位净夏普 2.404、年化 45.56%、累计 +155.78%、日线最大回撤 -11.65%；0.15% 档 2.152；Maker 档 2.536；中位集成组 `g1` 的最低保证金率 51.63%、保证金警戒触发 0 次、封顶压缩 0 次、现货占用上限用到 84.66%；内部轧差 16 个小时（返还 +0.08%，占 0.41%）；7.7 分钟 |

`K_CARRY_IDLE` 不过线（`reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json`，只写一次）：近期窗两条读数都过（净夏普 2.3636 > 2.309、累计 1.4780 ≥ 1.4329），5 年窗净夏普 1.9464 < 1.996 且封顶压缩 76 ≥ 65。

启动（各只跑一次；`--no-stress`；三场串行，一个联合进程建世界时十几 GB）：`uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`。只读入口：`scripts/compare_phase27.py --carry-idle-trigger`（三场落盘后写一次判定）与 `scripts/compare_phase27.py`（横向对比 → `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`）。

## 本轮验证（阶段二十七 Track 4：双周期异构 `Q_v3` 条件运行、晋级门禁与容量审计；条件触发、串行、各只跑一次）

登记在 `docs/PHASE27_REGISTER.md`（第 3.5 节、口径 K27-11 ~ K27-13）与 `docs/phase27_matrix.yaml` 的 `track4_dual_horizon_q_v3`。条件触发只看两份触发判定的机械结果（`reports/indep_ai/phase27_slow/trigger.json` 的 `K_SLOW27` 与 `reports/joint/phase27_slow_scale_and_horizon/carry_idle_trigger.json` 的 `K_CARRY_IDLE`）：`K_SLOW27` 不过线（0 / 18）→ 两场双周期配比 `p27_q3_dual_ai_05` / `p27_q3_dual_ai_075` 不触发，联合层默认关闭的 `extra_ai_legs`（含阶段二十六的腿键 `shared_universe`）在本阶段没有任何正式运行使用（只由单测、腿构造器的真实解析核对与合成世界冒烟覆盖）；`K_SLOW27` 与 `K_CARRY_IDLE` 都不过线 → 合体场 `p27_q3_full` 不触发；存在近期窗 Classic `Q_v3` 场（必跑的 `p27_q3_carry_idle`）→ 胜出候选（0.08% 档跨组中位净夏普 2.364，也是唯一一场）另跑触价 Maker 核验 `p27_q3_best_mk`；胜出者恰是 `p27_q3_carry_idle` → 5 年窗直接复用 `p27_q3_carry_idle_5y`，`p27_q3_best_5y` 不跑。未触发的不补跑，`configs/joint/` 没有落那四份配置。

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p27_q3_best_mk` | 近期窗（913 天）条件运行：胜出候选 `p27_q3_carry_idle` 只换 `cost.maker_fill_model: bar_touch_fallback`（1H 触价回退 Maker，只在 Maker 档生效；Taker 四档与胜出候选逐位相同），由 `scripts/run_phase27_track4.py --make-configs` 按两份触发判定机械生成：0.08% 档跨组中位净夏普 2.364、年化 43.73%、累计 +147.80%、日线最大回撤 -11.80%；0.15% 档 2.023；Maker 档 2.340 / 年化 43.63%；中位集成组 `g3` 的最低保证金率 37.75%、保证金警戒触发 4 次、封顶压缩 21 次；机会型候选 4,331 个、成交 25 对；内部轧差 16 个小时（返还 +0.07% 初始净值，占四腿手续费 0.39%）；6.9 分钟 |

五条晋级门禁与容量审计（对象 = 五条全过的 `Q_v3` 里近期 0.08% 档净夏普最高的一场，没有则回落 `p24_q_regd_10_net`）只在横向对比里判定：`reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}` 与 `capacity_audit.{md,json}`（`scripts/compare_phase27.py --gate-1 passed --test-record outputs/_gate1/p27.json --capacity-audit`）。触发清单与配置生成：`uv run python scripts/run_phase27_track4.py --plan` / `--make-configs`。

## 本轮验证（阶段二十八 Track 4：双窗异构 `Q_v3` 联合大考、晋级门禁与容量审计；条件触发、串行、各只跑一次）

登记在 `docs/PHASE28_REGISTER.md`（第 3.5 节、口径 K28-14 ~ K28-16）与 `docs/phase28_matrix.yaml` 的 `track4_joint_q_v3`。条件触发只看 `reports/indep_ai/phase28_multiscale/trigger.json` 的机械结果（`K_AI28` 主替换 / `K_AI28_AUX` 正交辅助）：`K_AI28` 过线 3 / 19：MH_best `p28_mh_24_168_7030`（t1 / cell，0.08% 档跨组中位 1.7081）、MS_best 无、MS_aux 无；未触发、不补跑 `p28_q3_ms_replace`、`p28_q3_ms_aux`。全部 Classic（`carry.account.spot_collateral_ratio: 0.0`，分离钱包、现货不做质押折算）、内部轧差、盘后全永续腿保证金警戒；AI 段由 `scripts/run_phase28_track4.py --make-configs` 按口径 K28-14 机械生成（六段配置取自预测源自己的配置快照、窗口换成模板 `p24_q_regd_10_net.yaml` / `p26_q_v2_5y.yaml` 的尾部子窗键、五个预算键按登记档、`reuse_preds_sha256` 钉三份组级文件、按阶段二十四 K19 不写 `execution_watch`），不做任何调参。

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p28_q3_mh_replace` | 近期窗（913 天，2023-12-01 ~ 2026-05-31）条件运行（MH_best 存在 → 触发）：AI 腿换成 MH_best `p28_mh_24_168_7030`（t1 / cell，0.08% 档跨组中位 1.7081） 的组级预测（1.00× 预算；格的 D 路径 0.5× 与 `R0_DEF` 两个 Regime 键照搬到联合层，预测源 `outputs/p28_mh_24_168_7030/`，`reuse_preds_sha256` 钉三份组级文件），理想 Maker、Classic、内部轧差。0.08% 档跨组中位净夏普 2.338、年化 44.72%、累计 +152.07%、日线最大回撤 -12.04%；0.15% 档 2.032；Maker 档 2.433 / 年化 46.98%；中位集成组 `g2` 的最低保证金率 38.27%、保证金警戒触发 1 次、封顶压缩 19 次；内部轧差 15 个小时（返还 0.08% 初始净值，占四腿手续费 0.45%）；5.6 分钟 |
| `p28_q3_best_mk` | 近期窗（913 天，2023-12-01 ~ 2026-05-31）条件运行：胜出候选 `p28_q3_mh_replace` 只换 `cost.maker_fill_model: bar_touch_fallback`（1H 触价回退 Maker，只在 Maker 档生效；Taker 四档与胜出候选逐位相同），由 `scripts/run_phase28_track4.py --make-configs` 按 trigger.json 机械生成。0.08% 档跨组中位净夏普 2.338、年化 44.72%、累计 +152.07%、日线最大回撤 -12.04%；0.15% 档 2.032；Maker 档 2.393 / 年化 45.74%；中位集成组 `g2` 的最低保证金率 38.27%、保证金警戒触发 1 次、封顶压缩 19 次；内部轧差 15 个小时（返还 0.08% 初始净值，占四腿手续费 0.45%）；5.2 分钟 |
| `p28_q3_best_5y` | 5 年窗（1,918 天，2021-03-01 ~ 2026-05-31）条件运行：胜出候选 `p28_q3_mh_replace` 的同一份 AI 段与规则，`data` / `panel_variant` / `folds` 换成 `p26_q_v2_5y.yaml` 的 5 年窗，1H 触价回退 Maker。0.08% 档跨组中位净夏普 1.943（早期段 1.576 / 近期段 2.339）、年化 35.54%、累计 +394.36%、日线最大回撤 -13.58%；0.15% 档 1.672；触价回退 Maker 档 2.071；中位集成组 `g2` 的最低保证金率 37.14%；11.4 分钟 |

启动（各只跑一次；`--no-stress`；串行，一个联合进程建世界时十几 GB）：`uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`。只读入口：`scripts/run_phase28_track4.py --plan`（触发清单与每一场的落盘状态）；`scripts/compare_phase28.py`（横向对比 → `reports/joint/phase28_multiscale_native/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--capacity-audit` 写 `capacity_audit.{md,json}`）。

五条晋级门禁与容量审计（对象 = 五条全过的 `Q_v3` 里近期 0.08% 档净夏普最高的一场，没有则回落 `p24_q_regd_10_net`）只在横向对比里判定：`reports/joint/phase28_multiscale_native/comparison.{md,json}` 与 `capacity_audit.{md,json}`（`scripts/compare_phase28.py --gate-1 passed --test-record outputs/_gate1/p28.json --capacity-audit`）。只描述，不触发盲测解封。

## 阶段二十九 Track 4B：双窗 `Q_v3` 条件运行（`Barbell_best` 的规则腿开关；条件触发、串行、各只跑一次）

登记在 `docs/PHASE29_REGISTER.md`（第 3.5 节 / 第 5 节、口径 K29-20 ~ K29-22）与 `docs/phase29_matrix.yaml` 的 `track4b_joint_conditional_runs`。条件触发只看三份 `trigger.json` 的机械结果：
`K_MACRO29` 0 / 4（`Macro_best` 无）、`K_BARBELL29` 2 / 4（`Barbell_best` = `p29_t3_barbell_both`：`cta_inverse_r_scale: true` + `oi_dvol_gate_min_pct: 0.33`）、`K_AI29` 0 / 3（`AI29_best` 无）
→ 只触发规则腿换用 `Barbell_best` 开关组合的一场，加由它派生的触价 Maker 核验与 5 年窗；`p29_q3_macro` / `p29_q3_r1b3` / `p29_q3_full`（过线 1 < 2）不触发、不补跑、不落配置。
三份配置都由 `scripts/run_phase29_track4.py --make-configs` 按 trigger.json 机械生成，全部 Classic（`spot_collateral_ratio: 0.0`）、内部轧差、盘后全永续腿保证金警戒；AI 腿原样沿用 `REGIME_D`。

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p29_q3_barbell` | 近期窗（913 天，2023-12-01 ~ 2026-05-31）条件运行（`Barbell_best` 存在 → 触发）：= `p24_q_regd_10_net.yaml` 只加 `portfolio` 的三个杠铃开关（CTA 新开仓 × `clip(1.50 − R_t, 0.50, 1.00)`、OI_Rev 新开仓按 `btc_dvol_chg_24h` 的 365 日因果分位 ≥ 0.33 门控、TradFi 防御关）；0.08% 档跨组中位净夏普 2.443、年化 43.37%、日线最大回撤 -11.57%、0.15% 档 2.235 |
| `p29_q3_best_mk` | 近期窗条件运行：胜出候选 `p29_q3_barbell` 只换 `cost.maker_fill_model: bar_touch_fallback`（1H 触价回退 Maker，只在 Maker 档生效；Taker 四档与胜出候选逐位相同），由 `--make-configs` 按 trigger.json 机械生成；触价 Maker 2.517（理想 Maker 2.581） |
| `p29_q3_best_5y` | 5 年窗（1,918 天，2021-03-01 ~ 2026-05-31）条件运行：胜出候选 `p29_q3_barbell` 的同一份 AI 段与规则（杠铃开关照搬），`data` / `panel_variant` / `folds` 换成 `p26_q_v2_5y.yaml` 的 5 年窗，1H 触价回退 Maker；0.08% 档跨组中位净夏普 2.091（早期段 1.587 / 近期段 2.603）、累计 +444.95%、日线最大回撤 -12.67% |

启动（各只跑一次；`--no-stress`；串行，一个联合进程建世界时十几 GB）：`uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`。只读入口：`scripts/run_phase29_track4.py --plan`（触发清单与每一场的落盘状态）；`scripts/compare_phase29.py`（横向对比 → `reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}`，第七项观察门槛、五条晋级门禁与容量审计都在这里判定）。

五条晋级门禁与容量审计（对象 = 五条全过的 `Q_v3` 里近期 0.08% 档净夏普最高的一场，没有则回落 `p24_q_regd_10_net`）只在横向对比里判定：`reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}` 与 `capacity_audit.{md,json}`（`scripts/compare_phase29.py --gate-1 passed --test-record outputs/_gate1/p29.json --capacity-audit`）。只描述，不触发盲测解封。

## 阶段三十 Track 4：以 `Q_v3` 为基准的条件双窗联合大考 `Q_v4`（AI 腿换用触发器胜出者；条件触发、串行、各只跑一次）

登记在 `docs/PHASE30_REGISTER.md`（第 3.7 节、口径 K30-14 / K30-18）与 `docs/phase30_matrix.yaml` 的 `track4_joint_qv4`。条件触发只看三份 `trigger.json` 的机械结果：`K_EXEC30` 0 / 4（`Exec_best` 无）、`K_ADAPT30` 0 / 1（`Adapt_best` 无）、`K_FILM30` 0 / 2（`Film_best` 无）→ 六个条件场（`p30_q4_exec` / `p30_q4_adapt` / `p30_q4_film` / `p30_q4_combo` 与派生的 `p30_q4_best_mk` / `p30_q4_best_5y`）一个都不触发、不补跑、不落配置，`configs/joint/` 里没有阶段三十的配置；容量审计按登记回落到 `Q_v3` 旗舰 `p29_q3_barbell`。

触发时的机械路径（本轮没有走到）：`scripts/run_phase30_track4.py --plan` 列出触发清单与每一场的落盘状态；`--make-configs` 以 `p29_q3_barbell.yaml`（近期窗）/ `p26_q_v2_5y.yaml`（5 年窗）为模板，把 AI 腿的 `reuse_preds` 换成胜者格的预测源、`folds` 换成该源的折网格（63 折月度源 → 近期窗 30 折 / 5 年窗 63 折；21 折季度源 → 10 / 21），只给胜出的 Regime / 路径 D / 慢入快出键；启动 `uv run python scripts/run_phase12a_quad.py --config configs/joint/<名称>.yaml --run-id <名称> --no-stress`（串行，一个联合进程建世界时十几 GB）。

横向对比与容量审计：`scripts/compare_phase30.py --gate-1 passed --test-record outputs/_gate1/p30.json --capacity-audit` → `reports/joint/phase30_arch_v3_adaptation_exec/comparison.{md,json}` 与 `capacity_audit.{md,json}`（五条晋级门禁只在有触发的近期窗候选时判定；容量对象 = 近期窗 0.08% 档净夏普最高的 `Q_v4`，没有则回落 `p29_q3_barbell`）。只描述，不触发盲测解封。

## 阶段三十三：千 U 级纯永续实盘化与 Track 1A 连续双窗对照（4 份新配置）

登记在 `docs/PHASE33_REGISTER.md`（口径 K33-1 ~ K33-3）。四份配置都由 `scripts/run_phase33_joint.py` 按 `docs/phase33_matrix.yaml` 的窗口 / 策略在两份模板上显式登记：

| 配置（`configs/joint/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p33_q3_perp_recent` | 近期窗（913 天，2023-12-01 ~ 2026-05-31）纯永续 3 支柱 `Q_v3_perp`：`carry.enabled: false`（零现货、零资金费、100% 现金留 USDT 保证金池），其余（哑铃底座、盘后全永续腿保证金警戒、内部轧差、1H 触价回退 Maker、VIP0 档 `cost.maker_vip0`）与 `Q_v3` 一致 |
| `p33_q3_perp_5y` | 5 年窗（1,918 天，2021-03-01 ~ 2026-05-31）同构 `Q_v3_perp` |
| `p33_q3_vip0_recent` | 近期窗 `Q_v3`（含 Carry）+ `cost.maker_vip0`（0.02% 触价 Maker 读数；与 `p33_q3_perp_recent` 公平对照） |
| `p33_q3_vip0_5y` | 5 年窗 `Q_v3` + `cost.maker_vip0` |
