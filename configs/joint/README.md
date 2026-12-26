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
