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

## 本轮验证（阶段二十：`C2-fix` 降换手与压极差专项攻关；各只跑一次）

11 份配置都在 `p19_a3_c2_fix` 骨架上显式打开统一 P0 执行基线的四个开关（`model.params.short_slope_fixed`、`trading.deadband_post_scale`、`trading.order_risk_review`、`trading.order_review_conservative`）；Stage 2 三场训练的训练内回放与评估走同一套规则（阶段十八登记的「订单复核 + 成本感知交易项不可组合」只对订单复核解除，口径见 `docs/PHASE20_REGISTER.md` 第 2.2 节）。弱信号滤网 `trading.weak_entry_filter_quantile` / `weak_entry_filter_lookback_days` 默认关闭（分位 `0.0`）。结论见 `reports/indep_ai/phase20_c2_turnover/comparison.{md,json}` 与 `docs/PHASE20_REGISTER.md` 文末的追加记录：**10 个候选都不提名**（两套参照下都没有候选通过 G2 六项核心门槛），现役路线保留 `C0-seq`；换手与种子组极差同时低于正式参照（0.275）的只有 `E2`与`T1-db06`，都只差净夏普提升一项。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p20_e0_base` | Stage 1 锚点：冻结 `C2-fix` 预测在登记的基准执行档（entry 0.0020 / exit 0.0004 / 死区 0.03）上的重放，与 Phase 19 P0 重放的 `p19_a3_c2_fix` 逐位相同（5,859 个数值，最大绝对差 0）：净夏普 1.578、极差 0.469、换手 200.2× |
| `p20_e1_db06` / `p20_e2_db08` / `p20_e3_db10` | Stage 1 零训练执行档：冻结 `C2-fix` 预测（`--reuse-preds outputs/p19_a3_c2_fix`），只提高开仓门槛与调仓死区。`E1`（entry 0.0030 / 死区 0.06）：净夏普 1.287、极差 1.000、换手 126.2×；`E2`（entry 0.0040 / 死区 0.08）：净夏普 1.089、极差 0.111、换手 78.9×；`E3`（entry 0.0050 / 死区 0.10）：净夏普 0.814、极差 0.370、换手 45.6× |
| `p20_e4_weak10` | Stage 1：`db06` 执行档 + 弱信号滤网（分位 0.10、回看 60 日；基准档拒绝 441 笔）。净夏普 1.216、极差 0.569、换手 115.6×；对 `E1` 的全期净夏普差 -0.072 [-0.279, +0.249]，含 0——证据不足（区间跨 0） |
| `p20_t1_c2_f03` / `p20_t2_c2_f06` / `p20_t3_c2_f10` | Stage 2 三场训练：`p19_a3_c2_fix` 骨架（`mlp_multitask` 9,637 参数、λ_gross 0.1），λ_fee 依次 0.3 / 0.6 / 1.0，训练内回放与评估同一套统一 P0 执行基线（基准执行档 `db03`）。`T1`：净夏普 1.160、近 10 折 1.129、种子组极差 0.506、年化单边换手 136.1×；`T2`：净夏普 1.411、近 10 折 1.574、种子组极差 0.556、年化单边换手 123.8×；`T3`：净夏普 1.139、近 10 折 1.678、种子组极差 0.315、年化单边换手 79.9×；费用项 / 预测项梯度比 0.280 / 0.508 / 0.680（登记预期约 0.35 / 0.65 / 1.00） |
| `p20_t1_db06` / `p20_t2_db06` / `p20_t3_db06` | Stage 2 交叉重放：三场训练的组级预测（`--reuse-preds outputs/p20_t1_c2_f03` / `p20_t2_c2_f06` / `p20_t3_c2_f10`）换到 `db06` 执行档（entry 0.0030 / exit 0.0004 / 死区 0.06），零重训。`T1-db06`：净夏普 1.067、近 10 折 1.419、种子组极差 0.144、年化单边换手 83.9×；`T2-db06`：净夏普 1.224、近 10 折 1.594、种子组极差 0.403、年化单边换手 67.7×；`T3-db06`：净夏普 1.097、近 10 折 1.573、种子组极差 0.336、年化单边换手 36.4× |

只读入口：`scripts/compare_phase20.py`（横向对比 → `reports/indep_ai/phase20_c2_turnover/comparison.{md,json}`；`--gate-1`、`--gate-1-note`、`--root`）。

## 本轮验证（阶段二十一：梯度平衡治本——降 lambda_gross 压极差 + 多进程训练提速；各只跑一次）

8 份配置都以 Phase 20 的 `p20_t2_c2_f06` 为骨架（`mlp_multitask` 9,637 参数、统一 P0 执行基线四开关全开、`run.fold_cache: true`、弱信号滤网显式写 0.0），只改 `lambda_gross` / `lambda_fee`（Stage 2 另加执行档三项）。Stage 1 四场训练用 `--workers 3` 启动（按种子切给 3 个子进程，命令行开关、不写 YAML；缺省 1 走不变的单进程循环）。结论见 `reports/indep_ai/phase21_grad_balance/comparison.{md,json}` 与 `docs/PHASE21_REGISTER.md` 文末的追加记录：**8 个候选都不提名**（对两套参照都是 0 个通过 G2 六项核心门槛）——`‖∇gross‖ / ‖∇pred‖` 压回了登记的平衡区（2.422 / 2.155 / 1.389 / 1.373 对 Phase 20 的 4.19 ~ 4.57），但种子组极差没有跟着收窄（`db03` 上 0.109 / 0.343 / 0.579 / 0.348，平衡区内的三场都不低于 `T3` 的 0.315），16 组登记对照全部证据不足（区间跨 0），现役路线保留 `C0-seq`。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p21_g05_f03` / `p21_g05_f05` | Stage 1 训练：λ_gross 0.05、λ_fee 依次 0.30 / 0.50；基准执行档 `db03`（entry 0.0020 / exit 0.0004 / 死区 0.03）；启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/<名称>.yaml --workers 3`。`G5F3`：净夏普 1.201、近 10 折 1.363、种子组极差 0.109、年化单边换手 117.8×（对 `T2` 全期净夏普差 -0.210 [-0.654, +0.141]，含 0——证据不足（区间跨 0））；`G5F5`：净夏普 1.323、近 10 折 1.289、种子组极差 0.343、年化单边换手 91.3×（对 `T3` +0.184 [-0.282, +0.504]，含 0） |
| `p21_g03_f02` / `p21_g03_f03` | Stage 1 训练：λ_gross 0.03、λ_fee 依次 0.20 / 0.30；执行档与启动方式同上。`G3F2`：净夏普 1.290、近 10 折 1.322、种子组极差 0.579、年化单边换手 99.7×（对 `T2` -0.121 [-0.604, +0.231]，含 0）；`G3F3`：净夏普 1.220、近 10 折 1.640、种子组极差 0.348、年化单边换手 82.2×（对 `T3` +0.081 [-0.400, +0.427]，含 0） |
| `p21_g05_f03_db06` / `p21_g05_f05_db06` / `p21_g03_f02_db06` / `p21_g03_f03_db06` | Stage 2 零训练交叉重放：对应 Stage 1 的组级预测（`--reuse-preds outputs/<Stage 1 run_id>`）换到 `db06` 执行档（entry 0.0030 / exit 0.0006 / 死区 0.06——exit 与 Phase 20 的 `T*-db06`（0.0004）不同）。`G5F3-db06`：净夏普 1.298、近 10 折 1.411、种子组极差 0.526、年化单边换手 56.7×；`G5F5-db06`：0.770 / 0.933 / 0.535 / 39.2×；`G3F2-db06`：0.901 / 1.018 / 0.131 / 46.4×；`G3F3-db06`：1.356 / 1.245 / 0.378 / 40.6×；对 `T2-db06` 的四组对照 -0.453 ~ +0.132，区间都含 0 |

只读入口：`scripts/compare_phase21.py`（横向对比 → `reports/indep_ai/phase21_grad_balance/comparison.{md,json}`；`--gate-1`、`--gate-1-note`、`--root`）。

## 本轮验证（阶段二十二：千 U 永续合约执行与 AI 稳定性修复；各只跑一次）

2 份配置都以 `p21_g03_f03.yaml` 为骨架（`mlp_multitask` 9,637 参数、λ_fee 0.30 / λ_gross 0.03、db03 执行档 entry 0.0020 / exit 0.0004 / 死区 0.03、统一 P0 执行基线四开关全开、`run.fold_cache: true`、弱信号滤网关闭），只新增 `model.params.trade_phases`（六时点交易项：每个 UTC 相位各一条独立的日频训练账本，交易项 = 六条等权平均）与 `model.params.select_by_trade`（并行保留一份按交易项选轮的检查点 `predictions_alt_<组>.parquet`）；早停仍只看 Huber 选轮。78 个执行格不带配置文件——格清单在 `docs/phase22_matrix.yaml`，全部零训练（只复用已入库的组级预测或 `p22_r1_six` 的预测），由 `scripts/run_phase22_cells.py` 落盘到 `reports/indep_ai/phase22_execution_stability/runs/<格>/`。结论见 `reports/indep_ai/phase22_execution_stability/comparison.{md,json}` 与 `docs/PHASE22_REGISTER.md` 文末的追加记录：**只提交复核建议**——对正式参照 G2 六项全过、进入复核名单的是 `B-T2`（同一份 `T2-db06` 预测换六时点组合账户执行）与 `R1-db03`，两个对各自对照（`T2-db06` / `R0`）的配对增量都证据不足（区间跨 0）；db06 复验档上 `R1` / `R2` 对同执行档的 A 稳定退步；现役路线不因本报告改变。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p22_r1_six` | P1 训练：六时点交易项 + 并行选轮检查点同一场（R1 = Huber 选轮的 db03 评估）；启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p22_r1_six.yaml --workers 3`（189 次拟合只跑一次，墙钟约 4.3 小时、训练合计 12.25 小时）。`R1`：净夏普 1.192、近 10 折 1.361、种子组极差 0.045、年化单边换手 77.6×（对 `R0` 全期净夏普差 -0.028 [-0.326, +0.365]，含 0——证据不足（区间跨 0）） |
| `p22_r2_six` | 同一场训练的并行选轮检查点在 db03 执行档上的零重训评估（`uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p22_r2_six.yaml --reuse-preds outputs/p22_r1_six --reuse-alt`，约 3 分钟）。`R2`：净夏普 1.371、近 10 折 1.815、种子组极差 0.365、年化单边换手 78.1×（对 `R1` +0.179 [-0.063, +0.533]，含 0） |

只读入口：`scripts/compare_phase22.py`（横向对比 → `reports/indep_ai/phase22_execution_stability/comparison.{md,json}`；`--gate-1`、`--gate-1-note`、`--root`）。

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
