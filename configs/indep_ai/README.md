# configs/indep_ai 配置索引

> 自阶段十七-ENG（2026-12-18）起维护。按状态分三类：**现役基线**、**本轮验证**（阶段十七-ENG）、**历史 / 已证伪归档**。
> 所有常数由各阶段规格书事前锁定，禁止在配置里调参后当作正式结果；已证伪的配置留作只读复查，不要再跑。

## 现役基线（当前参照 / 复用的样本外预测来源）

阶段十七-ENG 结束时独立 AI 线的四条现役路线。零重训复用（`--reuse-preds`）优先从这些运行目录取预测；不要为了「再试试」去重跑它们。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p13a_base` | `G2-0`：阶段十三-A 的基线（LightGBM，28 维表格，D0 交易规则），阶段十四 ~ 十七全部候选的唯一参照 |
| `p14_g2_p` | `M0` / `G2-P`：9,637 参数多任务 MLP（D0 交易规则），阶段十五-B 与十六的起始骨架 |
| `p15_m2_mlp_384` | `M2`：384→256 多任务 MLP（112,261 参数），阶段十五-B 第一批最佳净夏普 |
| `p16_c0_seq` | `C0-seq`：`M0` 骨架 + 20 自然日时间块顺序训练（λ_fee = λ_gross = 0，纯监督），阶段十六的现役路线 `C0` 代表 |

## 本轮验证（阶段十七-ENG，零重训回放，各只跑一次）

四场复跑只比源运行多打开 `trading.deadband_post_scale: true`，其余逐键相同；预测复用源运行的集成组级样本外预测（`--reuse-preds`）。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p17_db_g2_0` | 验证 1：`G2-0` 的源预测 + 缩放后死区 |
| `p17_db_m0` | 验证 1：`M0` 的源预测 + 缩放后死区 |
| `p17_db_m2` | 验证 1：`M2` 的源预测 + 缩放后死区 |
| `p17_db_c0_seq` | 验证 1：`C0-seq` 的源预测（含 `model.params.cost_aware` 的快速路径）+ 缩放后死区 |

## 本轮验证（阶段十八：新基线 = 缩放后死区 + 订单复核；各只跑一次）

17 份配置都显式打开 `trading.deadband_post_scale: true` 与 `trading.order_risk_review: true`（订单复核默认关闭，只配阶段十交易映射）。结论见
`reports/indep_ai/phase18/comparison.{md,json}`、工程报告 `reports/indep_ai/phase18/exposure_audit.{md,json}` 与 `docs/PHASE18_REGISTER.md` 文末的追加记录：
**8 个候选都不提名**（两套参照下都没有候选通过六项核心门槛）。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p18_or_g2_0` / `p18_or_m0` / `p18_or_m2` / `p18_or_c0_seq` | P0 新基线四场：对应的 `p17_db_*` + 订单复核，零重训复用现役四场（`p13a_base` / `p14_g2_p` / `p15_m2_mlp_384` / `p16_c0_seq`）的组级预测（`--reuse-preds`）。此后的新实验都只和修复后的同规则参照比较 |
| `p18_fr_c0_seq_2d` / `p18_fr_c0_seq_2d_ph1` / `p18_fr_c0_seq_3d` / `p18_fr_c0_seq_3d_ph1` / `p18_fr_c0_seq_3d_ph2` | B 批降频回放：冻结 `p16_c0_seq` 的 24H 预测，只换主动调仓日历（每 2 日的相位 0 / 1、每 3 日的相位 0 / 1 / 2，锚点 `2021-03-01 UTC`；零重训）。日频参照 `p18_or_c0_seq`：净夏普 1.227、近 10 折 1.044、年化单边换手 106.3×。每 2 日（相位 0）：净夏普 0.892、近 10 折 0.882、年化单边换手 51.7×，全期净夏普差 -0.335，90% 区间 [-0.661, +0.007]，含 0——证据不足（区间跨 0）；每 3 日（相位 0）：净夏普 0.607、近 10 折 0.767、年化单边换手 38.0×，全期净夏普差 -0.620，90% 区间 [-1.041, -0.161]，不含 0——稳定退步；其余相位为探索性 |
| `p18_m2_seq` | A 批主比较：`C0-seq` 的时间块训练 + `M2` 的 384 → 256 隐藏层（112,261 参数）。净夏普 0.833、近 10 折 0.446、年化单边换手 123.4×；对 `C0-seq` 全期净夏普差 -0.394，90% 区间 [-0.670, +0.111]，含 0——证据不足（区间跨 0），停止条件 2 生效，保留 `C0-seq` |
| `p18_t256` | A 批探索性：`M0` 的批量与每轮步数不变，只改为按时间顺序取批（`model.params.sample_order: time`）。净夏普 0.855、近 10 折 0.350、年化单边换手 97.8×；对 `M0` 全期净夏普差 -0.245，90% 区间 [-0.629, +0.163]，含 0 |
| `p18_bshuffle` | A 批探索性：`C0-seq` 的时间块与块内内容不变，每轮只打乱块间顺序（`model.params.cost_aware.shuffle_chunks: true`）。净夏普 1.093、近 10 折 0.799、年化单边换手 91.8×；对 `C0-seq` 全期净夏普差 -0.134，90% 区间 [-0.381, +0.293]，含 0 |
| `p18_h24` / `p18_h48` / `p18_h72` | C 批：`C0-seq` 骨架，主标签跨度 H 小时（`model.params.label_horizon_hours`），三组统一 `folds.purge_hours: 76`。`H24`：净夏普 1.140、近 10 折 0.884、年化单边换手 101.6×；`H48`：净夏普 0.728、近 10 折 0.974、年化单边换手 57.2×；`H72`：净夏普 0.756、近 10 折 1.017、年化单边换手 44.7×。主比较 `H72 − H24` 全期净夏普差 -0.384，90% 区间 [-0.800, +0.080]，含 0——证据不足（区间跨 0）；探索性 `H48 − H24` -0.412，90% 区间 [-0.676, +0.122]，含 0；只差隔离带的 `H24 − C0-seq` -0.087，90% 区间 [-0.299, +0.138]，含 0 |
| `p18_fr_h24_3d` / `p18_fr_h72_3d` | D 批（条件触发）：冻结 `p18_h24` / `p18_h72` 的预测做每 3 日主动调仓（零重训，`--reuse-preds outputs/p18_h24` / `outputs/p18_h72`）。登记规定只在 `H72 − H24` 是稳定改善时才做；本轮不是，**未运行** |

## 本轮验证（阶段十九：交易奖励函数与持仓决策；各只跑一次）

P1-B 三份配置（`p19_b*`）在 `p18_or_c0_seq` 上显式带着 `trading.deadband_post_scale: true` 与 `trading.order_risk_review: true`（阶段十八新基线），
另打开 `trading.order_review_conservative: true`；P1-A 三份修正版（`p19_a*`）照登记逐键复制 `p16_*`（旧执行规则训练、不带订单复核开关），只加
`model.params.short_slope_fixed: true`；两批的冻结预测都在 P0 回测器（缩放后死区 + 订单复核 + 保守订单复核）上重放后再比较。
`trading.order_review_conservative` 与 `model.params.short_slope_fixed` 默认仍关闭。结论见 `reports/indep_ai/phase19_reward/comparison.{md,json}` 与
`docs/PHASE19_REGISTER.md` 文末的追加记录：**六个候选都不提名**（两套参照下都没有候选通过 G2 六项核心门槛），现役路线保留 `C0-seq`；P2 拒单模型按判定「保留更简单方案」。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p19_a1_c1_fix` / `p19_a2_c2_gross_fix` / `p19_a3_c2_fix` | P1-A 历史复验：逐键复制 `p16_c1_fee` / `p16_c2_gross` / `p16_c2_net`，只加 `model.params.short_slope_fixed: true`（持空代理梯度符号修正）；训练仍走阶段十六旧执行规则，冻结预测与旧版一起送入 P0 回测器重放后比较 |
| `p19_b1_vol` / `p19_b2_ic` / `p19_b3_both` | P1-B 截面损失 2×2 的三格新训练（第四格 B0 = `C0-seq` 即 `p16_c0_seq`）：在 `p18_or_c0_seq` 上只加 `model.params.cs_loss`（`vol_weight_mode` inv_sigma / none、`lambda_ic` 0.0 / 0.10）与 `trading.order_review_conservative: true`；C0-seq 纯监督骨架，另存并行选轮对照预测（`predictions_alt_*.parquet`） |

零重训 / 零训练入口：`scripts/replay_phase19_p0.py`（P1-A / P1-B 冻结预测在 P0 回测器上的 5 档成本 + 6 相位重放 → `reports/indep_ai/phase19_reward/p0_replay.json`）、
`scripts/run_phase19_p2.py`（冻结 `p18_or_c0_seq` 预测上的 24H 增量价值拒单模型 → `reports/indep_ai/p19_p2/p2_reject_model.{md,json}`）与
`scripts/compare_phase19.py`（横向对比 → `reports/indep_ai/phase19_reward/comparison.{md,json}`）。

## 历史 / 已证伪归档 · 阶段九 ~ 十二-B（只读复查用，不要再跑）

阶段九 ~ 十二-B 的正式实验配置；结论见 `PROGRESS.md` 与 `docs/PROGRESS_ARCHIVE_P4_P12B.md`。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p9_ai_*` | 阶段九首轮六组模型（B1 / B2 / B3 / N1 / N2 / N3）：有效基线不成立，不保留 |
| `p10_ai_*` | 阶段十 Round 1.5（Group M 映射修复 / Group R 残差标签）：`M_N2` 与 `R_N2` 等均为历史对照，`R_B2` 是阶段十一的起点 |
| `p11_ai_*` | 阶段十一双路归因（`A0` ~ `A3`、`R_N3`、`R_B2` 扩展种子）：只作归因与诊断 |
| `p12a_ai_*` | 阶段十二-A `R_N2` 零重训复活（`N2_F` / `N2_ZF`）：复活不成立 |
| `p12b_blind_*` | 阶段十二-B 盲测候选训练与回放（`B_A3` 的 9 种子与组级预测）：盲测已判决，不得重跑 |

## 历史 / 已证伪归档 · 阶段十三 ~ 十三-A2（开发验证窗，不再作为新基线）

阶段十三系列都是 21 折开发验证窗上的内部对照；`P13_BASE` 已被 `G2-0` 沿用，其余不再提名。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p13a_base` | 已列为现役 `G2-0`（见上表） |
| `p13a_f1_pool_guard` | `P13_F1`：训练池解耦 + 崩盘防线；未提名 |
| `p13a_f2_rich_features` | `P13_F2`：另加 20 维扩展特征；未提名 |
| `p13a_f3_rank_blend` | `P13_F3`：另加排序高斯标签 + 双树集成；未提名 |
| `p13a2_s1_roll_weight` | `P13A2_S1`：24 个月滑动窗 + 分层权重；未提名 |
| `p13a2_s2_pruned_zscore` | `P13A2_S2`：再加精简 14 维扩展特征 + `cs_zscore`；未提名 |
| `p13a2_s3_rank_blend_zscore` | `P13A2_S3`：再加排序高斯标签 + 双树集成；未提名 |

## 历史 / 已证伪归档 · 阶段十四-G2 ~ 阶段十六（不再提名或只作归因；含已证伪的 D1 与成本感知训练）

除 `M0` / `M2` / `C0-seq` 已列为现役（见上表）外，其余均为历史对照。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p14_g2_d` | `G2-D`：`P13_BASE` 预测 + D1 校准；净夏普 0.76 下降，D1 不再使用 |
| `p14_g2_d_f1` | `G2-D_F1`：`P13_F1` 预测 + D1 影子对照 |
| `p14_g2_s` | `G2-S`：9,377 参数单任务 MLP；未提名 |
| `p14_g2_p` | 已列为现役 `M0`（见上表） |
| `p14_g2_pd` | `G2-PD`：`G2-P` 预测 + D1；未提名 |
| `p14_f1_top20_guard` | F1 2×2：`P13_BASE` 预测 + 只开 `crash_guard`（只读影子） |
| `p14_f1_top50_noguard` | F1 2×2：`P13_F1` 预测 + 只关 `crash_guard`（只读影子） |
| `p15_m1_mlp_192` | `M1`：192→128 多任务 MLP；净夏普低于 `M0` |
| `p15_a0_mlp_96_micro` | `A0`：96→64 + 6 维 5m 聚合特征；未获净增益 |
| `p15_a1_mlp_192_micro` | `A1`：192→128 + 6 维 5m 聚合特征；未获净增益 |
| `p15_s0_tcn_dual_zero` | 第二批 `S0` 双分支 TCN（分钟分支全置零）：经研发团队 2026-12-17 裁定**暂缓**，停在 136 / 189 次拟合；原命令重跑即续跑，未经裁定不要启动 |
| `p15_s1_tcn_dual_hour_mean` | 第二批 `S1`（分钟分支小时均值）：**暂缓**，未启动 |
| `p15_s2_tcn_dual_raw` | 第二批 `S2`（完整 288 槽）：**暂缓**，未启动 |
| `p16_c0_seq` | 已列为现役 `C0-seq`（见上表） |
| `p16_c1_fee` | `C1`：λ_fee = 0.1 / λ_gross = 0；净夏普 0.911，未提名 |
| `p16_c2_gross` | `C2-gross`：λ_fee = 0 / λ_gross = 0.1；净夏普 -0.113，证伪 |
| `p16_c2_net` | `C2`：λ_fee = λ_gross = 0.1；净夏普 -0.027，证伪 |
| `p16_nr_g2_0` | 阶段十六不反手对照（`trading.no_reversal`，复用 `p13a_base` 预测，零重训，只做归因、不单独计分） |
| `p16_nr_m0` | 阶段十六不反手对照（复用 `p14_g2_p` 预测） |
| `p16_nr_m2` | 阶段十六不反手对照（复用 `p15_m2_mlp_384` 预测） |
| `p16_nr_a1` | 阶段十六不反手对照（复用 `p15_a1_mlp_192_micro` 预测） |

## 使用约定

- 正式实验只跑一次：看到对照窗结果后不得改阈值、换种子或追加实验；新实验先写规格书登记，再新增配置。
- 零重训复用（`--reuse-preds <源运行目录>`）优先复用现役基线的样本外预测（源目录名 = run_id，如 `outputs/p13a_base`、`outputs/p14_g2_p`、`outputs/p15_m2_mlp_384`、`outputs/p16_c0_seq`）；
  源目录带组级预测文件（`predictions_g1.parquet` …）时自动走组级复用。
- 冻结冠军 `Q1_GUARD` 的模拟盘配置在 `configs/paper/paper_q1_guard.yaml`，策略常数来自 `configs/joint/p12b_quad_q1_guard.yaml`（两个都在 `configs/joint/`）。
- 其他分支的配置索引见 `configs/<分支>/` 与 `README.md`、`AGENTS.md` 第 2 节。
