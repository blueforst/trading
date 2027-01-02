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

## 本轮验证（阶段二十三：Batch 2 正交扩维 + 因果 Regime 缩放 + 异构预测融合；各只跑一次）

13 份配置共同的底：`model.params.boundary_version: strict_v2`（严格边界切分）、统一 P0 执行基线四开关全开、`trading.execution_watch: true`、db03 执行档（entry 0.0020 / exit 0.0004 / 死区 0.03）、`run.fold_cache: true`、弱信号滤网显式写 0.0；Track 1 的六场训练只改 `window.batch2_feature_groups`（显式 `null` / `[pack_p]` 3 维 / `[pack_p, pack_m]` 8 维），六时点成本感知 MLP 沿用 `p22_r1_six` 的骨架（λ_fee 0.30 / λ_gross 0.03、`trade_phases` 六时点、`select_by_trade` 并行选轮）。63 个零重训格不带配置文件——格清单在 `docs/phase23_matrix.yaml`（Track 0 的 11 格、Track 1 的 30 格、Track 2 的 20 格 + Regime 叠加 2 格），由 `scripts/run_phase23_cells.py` 落盘到 `reports/indep_ai/phase23_orthogonal_alpha/runs/<格>/`。结论见 `reports/indep_ai/phase23_orthogonal_alpha/comparison.{md,json}` 与 `docs/PHASE23_REGISTER.md` 文末的追加记录：Track 0 的因果 Regime 缩放通过 `promotion_rule`（胜出模式 `R0_DEF`）；Batch 2 特征在 LGBM 上 Pack P+M 对 28 维基线 +0.326 [-0.036, +0.860]（近 10 折 +0.781 [+0.070, +1.661]），在 MLP 上为负（Pack P -0.213、Pack P+M -0.138），试验池 `N_eff` 2.7360 没有突破 2.78；异构预测级融合里只有 28 维 LGBM × 28 维 MLP（`BL_28_R1`，净夏普 1.552、种子组极差 0.116）对两套参照六项全过，连同叠加 Regime 的两格进「复核提名名单」（只描述，封存盲测集不解封）。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p23_lgbm_base_v2` / `p23_lgbm_p` / `p23_lgbm_pm` | Track 1 的 LGBM 三场（B2 LightGBM，`boundary_version: strict_v2`；输入宽度 28 / 31 / 36）；启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/<名称>.yaml`（各约 8 分钟）。`L0_v2`：净夏普 1.248、近 10 折 1.502、种子组极差 0.361、年化单边换手 60.8×；`L_P`：1.277 / 1.770 / 0.304 / 59.4×；`L_PM`：1.574 / 2.283 / 0.449 / 64.3×（对 `L0_v2` 全期净夏普差 +0.326 [-0.036, +0.860]，近 10 折 +0.781 [+0.070, +1.661]） |
| `p23_mlp_base_v2` / `p23_mlp_p` / `p23_mlp_pm` | Track 1 的六时点成本感知 MLP 三场（G2-P 多任务 MLP，输入宽度 28 / 31 / 36、9,637 / 9,925 / 10,405 参数）；启动命令同上加 `--workers 3`（189 次拟合只跑一次；2026-12-25 实测墙钟 8.7 / 8.6 / 9.0 小时，比登记按 `p22_r1_six` 外推的 4.3 小时慢一倍，原因记录在登记追加 4）。`M0_v2`：净夏普 1.244、近 10 折 1.533、种子组极差 0.099、年化单边换手 76.0×；`M_P`：1.032 / 1.097 / 0.563 / 70.2×；`M_PM`：1.107 / 0.936 / 0.155 / 79.7×（对 `M0_v2` 全期净夏普差 -0.213 / -0.138） |
| `p23_mlp_base_v2_r2` / `p23_mlp_p_r2` / `p23_mlp_pm_r2` | 上面三场各自的并行选轮检查点在 db03 上的零重训评估（`uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/<名称>.yaml --reuse-preds outputs/<源运行> --reuse-alt`，各约 4.5 分钟；本场把并行选轮检查点作为自己的 `predictions_<组>.parquet` 落盘，供 R2 叠加格与融合场读取）。`M0_v2_R2`：净夏普 1.204、近 10 折 1.470、种子组极差 0.370、年化单边换手 68.2×；`M_P_R2`：1.147 / 1.313 / 0.280 / 74.0×；`M_PM_R2`：0.964 / 0.668 / 0.259 / 69.7× |
| `p23_blend_base_v2_r1` / `p23_blend_base_v2_r2` | Track 2 必跑的两场异构预测级融合（零重训；正文 = `p23_lgbm_base_v2.yaml`，只改运行名；`--blend-preds outputs/p23_lgbm_base_v2,outputs/p23_mlp_base_v2` 与 `…,outputs/p23_mlp_base_v2_r2`，各约 4.5 分钟）。`BL_28_R1`：净夏普 1.552、近 10 折 1.862、种子组极差 0.116、年化单边换手 64.4×（对左侧 LGBM +0.305 [-0.154, +0.901]、对右侧 MLP +0.308 [-0.110, +0.744]，都证据不足）；`BL_28_R2`：1.362 / 1.730 / 0.300 / 58.6× |
| `p23_blend_b2_r1` / `p23_blend_b2_r2` | Track 2 的 K7 `batch2_blend` 条件触发的两场（触发判定由 `scripts/compare_phase23.py --plan` 产出：LGBM 一侧达标的最佳版本是 `L_PM`、MLP 一侧不达标回落到 28 维基线；`--blend-preds outputs/p23_lgbm_pm,outputs/p23_mlp_base_v2` 与 `…,outputs/p23_mlp_base_v2_r2`）。`BL_B2_R1`：净夏普 1.409、近 10 折 1.843、种子组极差 0.611、年化单边换手 67.8×；`BL_B2_R2`：1.435 / 1.781 / 0.552 / 65.4×（对同 R 的 28 维融合 -0.144 / +0.073，都证据不足） |

只读入口：`scripts/compare_phase23.py`（`--plan` 只打印 K6 / K7 的触发判定与应有的落盘清单；横向对比 → `reports/indep_ai/phase23_orthogonal_alpha/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。

## 本轮验证（阶段二十四：横截面注意力网络 + 异构融合 + 联合统一账户 Q_v2；各只跑一次）

登记在 `docs/PHASE24_REGISTER.md` 与 `docs/phase24_matrix.yaml`。独立 AI 线这边只有两份带配置文件的运行，共同的底与阶段二十三相同（`model.params.boundary_version: strict_v2`、统一 P0 执行基线四开关、`trading.execution_watch: true`、db03 执行档、`run.fold_cache: true`、`window.batch2_feature_groups` 显式 `null` 即 28 维）。七个零重训格不带配置文件——Track 1A 的六个资金级融合格与 Track 1B 的一个叠加格，格清单在矩阵的 `track1a_capital_blend.cells` / `track1b_cs_attn.runs`，由 `scripts/run_phase24_cells.py` 落盘到 `reports/indep_ai/phase24_research/runs/<格>/`；Track 1A → Track 3 的触发判定 `track1a_trigger.json` 由同一入口在六格落盘后写出。联合层的六场运行配置在 `configs/joint/p24_q_*.yaml`，纯规则的两场体制叠加在 `configs/portfolio/p24_t3_reg_*.yaml`。结论见 `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}` 与登记文末的追加记录：两个条件触发（K8 / K16）都不成立、两场条件联合运行没有补跑；Track 1A 的最佳格 `p24_cap_b2_reg_d`（1.608）对 `REGIME_D` / `REGIME_A` 的配对差都证据不足；`CS_ATTN` 对 `M0_v2` +0.037 [-0.391, +0.369]（证据不足）、试验池 `N_eff` 2.7226 没有推破 2.78；联合账户 `p24_q_regd_10_net` 对同构原型 +0.557 [+0.016, +1.204]。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p24_mlp_cs_attn` | Track 1B 的横截面注意力多任务网络（`model.kind: mlp_cs_attn`，28 维、31,781 参数，单时点成本感知：λ_fee 0.30 / λ_gross 0.03、20 日时间块逐块一步、≤30 轮早停 6；骨架 = `p23_mlp_base_v2.yaml`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p24_mlp_cs_attn.yaml --workers 3`（189 次拟合只跑一次；2026-12-26 实测墙钟约 1.37 小时，训练合计 13,704 秒，torch 显存峰值 135 MB）。`CS_ATTN`：净夏普 1.281、近 10 折 1.154、种子组极差 0.386、年化单边换手 89.0×（对 `M0_v2` +0.037 [-0.391, +0.369]，对 `G3F3` +0.061 [-0.350, +0.457]，都证据不足；与 `L0_v2` 的日收益相关性 0.534，`M0_v2` 是 0.522） |
| `p24_blend_lgbm_csattn` | Track 1B 的异构预测级融合（零重训；正文 = `p23_lgbm_base_v2.yaml`，只改运行名；`--blend-preds outputs/p23_lgbm_base_v2,outputs/p24_mlp_cs_attn`，约 3 分钟）。`BL_L_CS`：净夏普 1.160、近 10 折 1.674、种子组极差 0.395、年化单边换手 63.7×（对同一左 A 的 28 维融合 `BL_28_R1` -0.392 [-0.720, -0.042]，稳定退步） |

只读入口：`scripts/compare_phase24.py`（横向对比 → `reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。`scripts/run_phase24_cells.py`（`--smoke-test` 用合成面板、只写 `outputs/`）负责七个零重训格与 Track 1A 的触发判定，`scripts/audit_phase24_watch_timing.py` 是 Track 0 的耗时审计。

## 本轮验证（阶段二十五：中市值 Rank 21–55 / 短周期 8H·4H / Carry 5 年扩容 / 联合统一账户 Q_v3；各只跑一次）

登记在 `docs/PHASE25_REGISTER.md` 与 `docs/phase25_matrix.yaml`。独立 AI 线这边五份带配置文件的运行，共同的底与阶段二十四相同（`model.params.boundary_version: strict_v2`、统一 P0 执行基线四开关、`trading.execution_watch: true`、db03 执行档、`run.fold_cache: true`），模型都是锁定的 LightGBM。八个零重训格不带配置文件——Track 1 的四个 D / Regime 叠加格与最佳者的两个 1,000 U 离散格、Track 2 的两个叠加格，格清单在矩阵的 `track1_midcap_ai.mandatory_cells` / `track2_short_horizon_ai.mandatory_cells`，由 `scripts/run_phase25_cells.py`（`--track mid|short`）落盘到 `reports/indep_ai/phase25_{midcap,short}/runs/<格>/`，同一入口在每轨全部格落盘后写出触发判定 `trigger.json`。Carry 的三份配置在 `configs/carry/p25_carry_*_5y.yaml`（索引见 `configs/carry/README.md`）。结论见 `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}` 与登记文末的追加记录：三个独立门槛都不过线——`K_MID` 最佳者 `p25_mid_lgbm_28` 0.10% 档净夏普 0.314（门槛 1.10）、0.15% 档 0.057、近 10 折 -0.066；`K_SHORT` 最佳者 `p25_short_best_reg_d` 0.08% 档 0.607（门槛 1.10）、近 10 折 -0.784；`K_CARRY` 的 `p25_carry_econ_5y` 只差最低保证金率一条（25.04% < 40%）。条件 GPU 训练 `p25_mid_mlp_28`、两场融合与五场联合运行 `p25_q3_*` 都没有跑、没有落配置。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p25_mid_lgbm_28` | Track 1 中市值（Rank 21–55）28 维 LightGBM：`universe.rank_min: 21` / `top_n: 55` / `min_adv_usd` 1,000 万，`trading.max_adv_participation: 0.002`，主计分档 0.10%。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p25_mid_lgbm_28.yaml`（189 次拟合只跑一次；2026-12-26 五场同时在 CPU 上跑，本场墙钟约 29 分钟）。0.10% 档净夏普 0.314、近 10 折 -0.066、种子组极差 0.185、年化单边换手 79.0× |
| `p25_mid_lgbm_pm` | Track 1 中市值 36 维（另加 Batch 2 的 `[pack_p, pack_m]`），其余同上。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p25_mid_lgbm_pm.yaml`（189 次拟合只跑一次；2026-12-26 五场同时在 CPU 上跑，本场墙钟约 29 分钟）。0.10% 档净夏普 -0.171、近 10 折 -0.588、种子组极差 0.523、年化单边换手 63.4× |
| `p25_h8_lgbm_28` | Track 2 短周期 8H：Top-20、`window.hold_hours: 8` / `trading.decision_hours: 8`、28 维，成本门槛锁死 entry 0.0020 / exit 0.0004 / 死区 0.03。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p25_h8_lgbm_28.yaml`（189 次拟合只跑一次；2026-12-26 五场同时在 CPU 上跑，本场墙钟约 23 分钟）。0.08% 档净夏普 0.414、近 10 折 -0.967、种子组极差 0.527、年化单边换手 27.9× |
| `p25_h8_lgbm_pm` | Track 2 短周期 8H、36 维（`[pack_p, pack_m]`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p25_h8_lgbm_pm.yaml`（189 次拟合只跑一次；2026-12-26 五场同时在 CPU 上跑，本场墙钟约 24 分钟）。0.08% 档净夏普 0.338、近 10 折 -0.896、种子组极差 0.205、年化单边换手 26.7× |
| `p25_h4_lgbm_pm` | Track 2 短周期 4H（`hold_hours: 4` / `decision_hours: 4`）、36 维（`[pack_p, pack_m]`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p25_h4_lgbm_pm.yaml`（189 次拟合只跑一次；2026-12-26 五场同时在 CPU 上跑，本场墙钟约 24 分钟）。0.08% 档净夏普 -0.311、近 10 折 -0.684、种子组极差 0.535、年化单边换手 12.7× |

零重训格（跨组中位净夏普，Track 1 取 0.10% 档、Track 2 取 0.08% 档）：Track 1 `p25_mid_28_d` 0.304、`p25_mid_28_reg_d` 0.288、`p25_mid_pm_d` -0.156、`p25_mid_pm_reg_d` -0.186，`Mid_LGBM_best` = `p25_mid_lgbm_28`，两个 1,000 U 离散格 `p25_mid_best_k1000_u5` / `u10` 相对连续数量的回撤 -0.054 / -0.077（负值即受限格更高）；Track 2 `p25_short_best_d` 0.502、`p25_short_best_reg_d` 0.607。短周期三场的年化单边换手只有 27.9× / 26.7× / 12.7×，本机账本上平均总敞口与持仓小时占比都很低（见对比报告的防空仓清单）：锁死的开仓门槛下 AI 腿大部分时间空仓。

只读入口：`scripts/compare_phase25.py`（`--carry-report` 写 Track 3 的三段指标与 K_CARRY；横向对比 → `reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。`scripts/audit_phase25_midcap_universe.py` 是 Step 1.0 的币池覆盖预检，`scripts/build_p25_carry_5y_panels.py` 导出 5 年 Carry 面板。

## 本轮验证（阶段二十六 Track 2：慢周期 72H / 168H 异构 AI；各只跑一次）

登记在 `docs/PHASE26_REGISTER.md` 第 3.3 节与 `docs/phase26_matrix.yaml` 的 `track2_slow_horizon_ai`。独立 AI 线这边八份带配置文件的运行，共同的底与阶段二十三相同（`model.params.boundary_version: strict_v2`、统一 P0 执行基线四开关、`trading.execution_watch: true`、db03 执行档 entry 0.0020 / exit 0.0004 / 死区 0.03、`run.fold_cache: true`），只改慢周期三键：`window.hold_hours`（标签跨度 72H / 168H）、`folds.purge_hours`（= 跨度）、`window.label_clip`（0.40 / 0.50）；决策节奏（4H）与交易映射不变。六个零重训格不带配置文件——格清单在矩阵的 `track2_slow_horizon_ai.mandatory_cells`，由 `scripts/run_phase26_cells.py --track slow` 落盘到 `reports/indep_ai/phase26_slow/runs/<格>/`，同一入口在六格全部落盘后写出触发判定 `trigger.json`（K_SLOW）。结论见 `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}` 与登记文末的追加记录：**K_SLOW 不过线（0 / 14）**——换手是共同的短板：12 个每日调仓的候选年化单边换手 96.5× ~ 150.0×，远高于上限 45.0×（慢周期标签并没有让交易变慢：决策节奏与交易映射不变，换手反而高于 24H 基线 `L0_v2` 的 60.8×）；两个按调仓日历降频的格把换手压到上限附近（`p26_h168_blend_s7_reg` 每 7 日 30.3×、`p26_h72_blend_s3_reg` 每 3 日 45.3×），净夏普随之掉到 0.952 / 0.818（门槛 1.15）。只差换手一条的是 `p26_h168_blend_28`、`p26_h72_lgbm_pm_reg_d`、`p26_h168_blend_reg_d`（0.08% 档 1.580 / 1.367 / 1.360）；对 `REGIME_D` 的 |ρ| 0.497 ~ 0.654（上限 0.65）。按登记，条件联合运行 `p26_q3_slow` / `p26_q3_full` 不触发、严禁补跑，`configs/joint/` 没有落这两份配置。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p26_h72_lgbm_28` | Track 2 慢周期 72H 的 28 维 LightGBM（`window.hold_hours: 72` / `folds.purge_hours: 72` / `window.label_clip: 0.40`，模型与币池常数同 `p23_lgbm_base_v2`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h72_lgbm_28.yaml`（189 次拟合只跑一次；2026-12-26 实测墙钟约 13.5 分钟）。0.08% 档净夏普 1.021、0.15% 档 0.630、近 10 折 1.200、种子组极差 0.143、年化单边换手 110.4×、对 `REGIME_D` 的 |ρ| 0.602 |
| `p26_h72_lgbm_pm` | Track 2 慢周期 72H 的 36 维 LightGBM（另加 Batch 2 的 `[pack_p, pack_m]`），其余同上。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h72_lgbm_pm.yaml`（189 次拟合只跑一次；2026-12-26 实测墙钟约 14.0 分钟）。0.08% 档净夏普 1.308、0.15% 档 0.980、近 10 折 1.593、种子组极差 0.194、年化单边换手 120.2×、对 `REGIME_D` 的 |ρ| 0.601 |
| `p26_h72_mlp_28` | Track 2 慢周期 72H 的 28 维单时点成本感知多任务 MLP（骨架 `p23_mlp_base_v2` 的 96 → 64 五头网络，λ_fee 0.30 / λ_gross 0.03、20 日时间块逐块一步；不写 `trade_phases` / `select_by_trade`，`vol_24h` / `mdd_24h` 两个辅助头的跨度随标签跨度，口径 K26-4）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h72_mlp_28.yaml --workers 3`（189 次拟合只跑一次；2026-12-26 ~ 27 实测墙钟约 39.5 分钟，含一次守卫误杀后的续跑，见登记追加 2）。0.08% 档净夏普 1.059、0.15% 档 0.592、近 10 折 0.828、种子组极差 0.402、年化单边换手 117.8×、对 `REGIME_D` 的 |ρ| 0.639 |
| `p26_h72_blend_28` | Track 2 慢周期 72H 的异构预测级融合（零重训；正文 = `p26_h72_lgbm_28.yaml`，只改运行名；`--blend-preds outputs/p26_h72_lgbm_28,outputs/p26_h72_mlp_28`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h72_blend_28.yaml --blend-preds outputs/p26_h72_lgbm_28,outputs/p26_h72_mlp_28`（零重训；2026-12-27 实测约 7.3 分钟）。0.08% 档净夏普 1.176、0.15% 档 0.945、近 10 折 1.459、种子组极差 0.440、年化单边换手 106.1×、对 `REGIME_D` 的 |ρ| 0.644 |
| `p26_h168_lgbm_28` | Track 2 慢周期 168H 的 28 维 LightGBM（`hold_hours: 168` / `purge_hours: 168` / `label_clip: 0.50`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h168_lgbm_28.yaml`（189 次拟合只跑一次；2026-12-26 实测墙钟约 14.5 分钟）。0.08% 档净夏普 1.300、0.15% 档 0.829、近 10 折 1.482、种子组极差 0.185、年化单边换手 134.8×、对 `REGIME_D` 的 |ρ| 0.520 |
| `p26_h168_lgbm_pm` | Track 2 慢周期 168H 的 36 维 LightGBM（`[pack_p, pack_m]`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h168_lgbm_pm.yaml`（189 次拟合只跑一次；2026-12-26 实测墙钟约 14.3 分钟）。0.08% 档净夏普 1.261、0.15% 档 0.986、近 10 折 1.290、种子组极差 0.361、年化单边换手 121.4×、对 `REGIME_D` 的 |ρ| 0.528 |
| `p26_h168_mlp_28` | Track 2 慢周期 168H 的 28 维单时点成本感知多任务 MLP（同 `p26_h72_mlp_28`，只改慢周期三键）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h168_mlp_28.yaml --workers 3`（189 次拟合只跑一次；2026-12-26 ~ 27 两次启动，续跑后墙钟约 111.6 分钟，其中 28 折来自首次启动的折缓存）。0.08% 档净夏普 1.202、0.15% 档 0.794、近 10 折 1.191、种子组极差 0.098、年化单边换手 146.0×、对 `REGIME_D` 的 |ρ| 0.587 |
| `p26_h168_blend_28` | Track 2 慢周期 168H 的异构预测级融合（零重训；正文 = `p26_h168_lgbm_28.yaml`，只改运行名；`--blend-preds outputs/p26_h168_lgbm_28,outputs/p26_h168_mlp_28`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p26_h168_blend_28.yaml --blend-preds outputs/p26_h168_lgbm_28,outputs/p26_h168_mlp_28`（零重训；2026-12-27 实测约 9.8 分钟）。0.08% 档净夏普 1.580、0.15% 档 1.249、近 10 折 1.459、种子组极差 0.425、年化单边换手 150.0×、对 `REGIME_D` 的 |ρ| 0.606 |

零重训格（跨组中位净夏普，0.08% 档）：`h72_blend_reg_d` 1.221、`h72_blend_s3_reg` 0.818、`h72_lgbm_pm_reg_d` 1.367、`h168_blend_reg_d` 1.360、`h168_blend_s7_reg` 0.952、`h168_lgbm_pm_reg_d` 1.198；每格实测约 6.7 ~ 10.7 分钟（三个 h72 格与 h168 MLP 训练同时跑、三个 h168 格与 5 年联合运行同时跑）。两个调仓日历格：`p26_h168_blend_s7_reg` 0.08% 档净夏普 0.952、0.15% 档 0.778、近 10 折 1.044、种子组极差 0.221、年化单边换手 30.3×、对 `REGIME_D` 的 |ρ| 0.497；`p26_h72_blend_s3_reg` 0.08% 档净夏普 0.818、0.15% 档 0.628、近 10 折 1.075、种子组极差 0.336、年化单边换手 45.3×、对 `REGIME_D` 的 |ρ| 0.563。

只读入口：`scripts/compare_phase26.py`（横向对比 → `reports/joint/phase26_slow_statarb_carry/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--root`）。`scripts/run_phase26_cells.py`（`--track slow|statarb`、`--list`、`--smoke-test`）负责 Track 2 / Track 3 的零重训格与各自的触发判定。

## 本轮验证（阶段二十七 Track 1 / Track 2：慢周期量纲修复与 336H 周期探顶；各只跑一次）

登记在 `docs/PHASE27_REGISTER.md` 第 3.2 / 3.3 节与 `docs/phase27_matrix.yaml` 的 `track1_dimensional_repair_cells` / `track2_scale_aligned_and_336h`。起点是阶段二十六 K_SLOW 的结论——168H 融合 `p26_h168_blend_28` 只差换手（150.0× > 45×），任务书把它归因于「门槛沿用 24H 数值的量纲错配」。本轮两步：Track 1 / Track 2 的 12 个零重训格（复用已落盘的组级预测，只换 √(H/24) 门槛、`cs_zscore` 1.00σ / 1.25σ、因果预测平滑 `trading.pred_ema_halflife_days`（半衰期 3 天、缺席 > 7 天重置）、D 路径 `trading.resize_fraction: 0.5` 与 `R0_DEF`，全部叠加 Regime），以及两场量纲对齐的 GPU 成本感知 MLP（168H 门槛 0.0053 / 0.0011；336H 周期探顶 0.0075 / 0.0015）与两场零重训融合。六份带配置文件的运行共同的底与阶段二十六相同（`model.params.boundary_version: strict_v2`、统一 P0 执行基线四开关、`trading.execution_watch: true`、`run.fold_cache: true`），只改登记的键。12 个格不带配置文件——格清单在矩阵里，由 `scripts/run_phase27_cells.py --track t1|t2` 落盘到 `reports/indep_ai/phase27_slow/runs/<格>/`，同一入口在 18 候选齐备后写出触发判定 `trigger.json`（`K_SLOW27`，只写一次）。结论见 `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}` 与登记文末的追加记录：**K_SLOW27 不过线（0 / 18）**——Track 1 的 8 个格里，带预测平滑的两格年化单边换手 21.4× ~ 25.2×，其余 6 格 40.2× ~ 81.9×（上限 45×）；Track 2 的 4 个格里带预测平滑的 `h168_blend_scaled_ema3` 21.1×。只差一条的是 `h336_mlp_28`（1.375，未过 ④）、`h168_blend_sqrt_ema3`（1.218，未过 ⑤）；只差两条的是 `h168_blend_scaled`（1.787，未过 ④⑤）、`h168_blend_scaled_reg_d`（1.634，未过 ④⑤）、`h168_blend_sqrt_d`（1.499，未过 ④⑤）、`h72_blend_z100_d`（1.410，未过 ④⑤）、`h336_blend_28`（1.334，未过 ④⑤）、`h336_blend_reg_d`（1.287，未过 ④⑤）、`h168_blend_z100_d`（1.256，未过 ④⑤）、`h168_blend_z125_d`（1.060，未过 ①②）、`h168_blend_z100_ema3`（0.803，未过 ①②）（① ~ ⑤ 依次为 0.08% 档净夏普 ≥ 1.20、0.15% 档 ≥ 1.05、近 10 折 ≥ 0.90、换手 ≤ 45×、|ρ| ≤ 0.65）。量纲对齐重训的 `p27_h168_mlp_scaled` 对错配训练的 `p26_h168_mlp_28`：换手 112.4× 对 146.0×、种子组极差 0.146 对 0.098、0.08% 档净夏普 1.175 对 1.202——门槛按 √(H/24) 抬高后换手下降。按登记，条件联合运行 `p27_q3_dual_ai_05` / `p27_q3_dual_ai_075` / `p27_q3_full` 不触发、严禁补跑，`configs/joint/` 没有落这几份配置。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p27_h336_lgbm_28` | Track 2 336H 周期探顶的 28 维 LightGBM（骨架 `p26_h168_lgbm_28.yaml`，只改运行名与慢周期三键 `window.hold_hours: 336` / `folds.purge_hours: 336` / `window.label_clip: 0.60`、门槛三键 `trading.entry_thresh: 0.0075 / exit_thresh: 0.0015`；门槛按 √(H/24) 对齐）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p27_h336_lgbm_28.yaml`（189 次拟合只跑一次；2026-12-27 实测墙钟约 14.7 分钟）。RankIC 0.1517；0.08% 档净夏普 0.726、0.15% 档 0.468、近 10 折 1.478、种子组极差 0.241、年化单边换手 54.6×、对 `REGIME_D` 的 |ρ| 0.516 |
| `p27_h336_lgbm_pm` | Track 2 336H 的 36 维 LightGBM（另加 Batch 2 的 `[pack_p, pack_m]`；骨架 `p26_h168_lgbm_pm.yaml`，改键同上）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p27_h336_lgbm_pm.yaml`（189 次拟合只跑一次；2026-12-27 实测墙钟约 16.5 分钟）。RankIC 0.1570；0.08% 档净夏普 0.583、0.15% 档 0.370、近 10 折 1.095、种子组极差 0.165、年化单边换手 56.2×、对 `REGIME_D` 的 |ρ| 0.499 |
| `p27_h168_mlp_scaled` | Track 2 量纲对齐重训的 168H 单时点成本感知多任务 MLP（骨架 `p26_h168_mlp_28.yaml`，只改运行名、门槛两键 `0.0053 / 0.0011` 与 `model.params.cost_aware.surrogate_tau: 0.0011`；`surrogate_tau_deadband` 保持 `0.0075`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p27_h168_mlp_scaled.yaml --workers 3`（189 次拟合只跑一次；2026-12-27 实测墙钟约 109.8 分钟）。0.08% 档净夏普 1.175、0.15% 档 0.901、近 10 折 0.897、种子组极差 0.146、年化单边换手 112.4×、对 `REGIME_D` 的 |ρ| 0.638 |
| `p27_h168_blend_scaled` | Track 2 量纲对齐 168H 的异构预测级融合（零重训；正文 = `p26_h168_blend_28.yaml` 只改运行名与门槛两键；`--blend-preds outputs/p26_h168_lgbm_28,outputs/p27_h168_mlp_scaled`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p27_h168_blend_scaled.yaml --blend-preds outputs/p26_h168_lgbm_28,outputs/p27_h168_mlp_scaled`（零重训；2026-12-27 实测墙钟约 6.7 分钟）。RankIC 0.1465；0.08% 档净夏普 1.787、0.15% 档 1.544、近 10 折 1.837、种子组极差 0.616、年化单边换手 116.2×、对 `REGIME_D` 的 |ρ| 0.670 |
| `p27_h336_mlp_28` | Track 2 336H 的 28 维单时点成本感知多任务 MLP（骨架 `p26_h168_mlp_28.yaml`，只改运行名、慢周期三键与门槛三键，`surrogate_tau: 0.0015`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p27_h336_mlp_28.yaml --workers 3`（189 次拟合只跑一次；2026-12-27 实测墙钟约 111.0 分钟）。0.08% 档净夏普 1.375、0.15% 档 1.060、近 10 折 1.486、种子组极差 0.271、年化单边换手 108.2×、对 `REGIME_D` 的 |ρ| 0.622 |
| `p27_h336_blend_28` | Track 2 336H 的异构预测级融合（零重训；正文 = `p26_h168_blend_28.yaml` 只改运行名、慢周期三键与门槛两键；`--blend-preds outputs/p27_h336_lgbm_28,outputs/p27_h336_mlp_28`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p27_h336_blend_28.yaml --blend-preds outputs/p27_h336_lgbm_28,outputs/p27_h336_mlp_28`（零重训；2026-12-27 实测墙钟约 6.0 分钟）。RankIC 0.1730；0.08% 档净夏普 1.334、0.15% 档 1.054、近 10 折 2.011、种子组极差 0.384、年化单边换手 70.4×、对 `REGIME_D` 的 |ρ| 0.663 |

零重训格（跨组中位净夏普，0.08% 档）：Track 1 `h168_blend_sqrt_d` 1.499、`h168_blend_sqrt_ema3` 1.218、`h168_blend_z100_d` 1.256、`h168_blend_z125_d` 1.060、`h168_blend_z100_ema3` 0.803、`h168_pm_sqrt_d` 1.195、`h72_blend_sqrt_d` 1.186、`h72_blend_z100_d` 1.410；Track 2 `h168_blend_scaled_reg_d` 1.634、`h168_blend_scaled_ema3` 0.995、`h336_blend_reg_d` 1.287、`h336_blend_z100_d` 1.164。带预测平滑的格：`h168_blend_sqrt_ema3` 0.08% 档净夏普 1.218、0.15% 档 1.140、近 10 折 2.193、种子组极差 0.177、年化单边换手 25.2×、对 `REGIME_D` 的 |ρ| 0.658；`h168_blend_z100_ema3` 0.08% 档净夏普 0.803、0.15% 档 0.721、近 10 折 1.520、种子组极差 0.150、年化单边换手 21.4×、对 `REGIME_D` 的 |ρ| 0.645；`h168_blend_scaled_ema3` 0.08% 档净夏普 0.995、0.15% 档 0.976、近 10 折 2.198、种子组极差 0.191、年化单边换手 21.1×、对 `REGIME_D` 的 |ρ| 0.671。

只读入口：`scripts/compare_phase27.py`（横向对比 → `reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--carry-idle-trigger` 写 Track 3 的判定；`--capacity-audit`；`--root`）。`scripts/run_phase27_cells.py`（`--track t1|t2`、`--list`、`--cells`、`--trigger`）负责零重训格与 `K_SLOW27`；`scripts/run_phase27_track4.py`（`--plan`、`--make-configs`）负责 Track 4 条件场的机械判定与配置生成。

## 本轮验证（阶段二十八 Track 1 / Track 2 / Track 3：零重训大小周期融合、14 维跨尺度长周期特征与适度扩容原生多尺度网络 `mlp_multiscale`；各只跑一次）

登记在 `docs/PHASE28_REGISTER.md` 第 3.2 ~ 3.4 节与 `docs/phase28_matrix.yaml` 的 `track1_multi_horizon_zero_retrain` / `track2_multiscale_features_and_lgbm` / `track3_native_multiscale_mlp`。三个 Track 共用同一套 3 × 3 种子集成与同一套执行规则（`db03` + 统一 P0 执行基线四开关）。Track 1 的 6 个零重训格不带配置文件——复用 `p23_blend_base_v2_r1` / `p27_h168_blend_scaled` / `p27_h336_blend_28` 已落盘的组级预测，经 `src/indep_ai/multi_horizon.py` 做信号层加权融合或 168H / 336H 宏观门控（格清单在矩阵里，由 `scripts/run_phase28_mh_blend.py` 落盘到 `reports/indep_ai/phase28_mh/runs/<格>/`）。Track 2 的四场 LightGBM 与 Track 3 的三场 GPU 成本感知 MLP、三场零重训融合带配置文件，共同的底与阶段二十七相同（`model.params.boundary_version: strict_v2`、统一 P0 执行基线四开关、`trading.execution_watch: true`、`run.fold_cache: true`、`folds.purge_hours: 168`），只改登记的键：Track 2 只多一个默认关闭的 `window.multiscale_features: true`（`src/indep_ai/multiscale_features.py`，14 维：14 / 30 / 60 日收益、截面相对与对 BTC 的相对收益、30 / 60 日价格位置、波动比与 7 / 30 日资金费），Track 3 只多一个默认关闭的 `model.kind: mlp_multiscale`（`src/indep_ai/models_multiscale.py`：Stem → Pre-LN 瓶颈残差块 → Readout，24 / 72 / 168H 三个周期头 + 4 个风险辅助头，`head_24h` 直接用 24H 头交易、`scale_gate` 在样本外按截面把三个头的读数动态加权；闭式参数量与可训练张量元素总数强断言相等）。19 个候选齐备后 `scripts/run_phase28_ms_cells.py --trigger` 写出触发判定 `reports/indep_ai/phase28_multiscale/trigger.json`（`K_AI28` 主替换 / `K_AI28_AUX` 正交辅助，只写一次；Track 3 的三个零重训格由同一入口 `--cells` 落盘到 `reports/indep_ai/phase28_multiscale/runs/<格>/`）。结论见 `reports/joint/phase28_multiscale_native/comparison.{md,json}` 与登记文末的追加记录：**`K_AI28` 过线 3 / 19（`p28_mh_24_168_336`、`p28_mh_24_168_7030`、`p28_mh_24_gate168`）；`K_AI28_AUX` 过线 0（无）；`MH_best` = `p28_mh_24_168_7030`、`MS_best` = 无、`MS_aux` = 无**（六项依次为 0.08% 档净夏普 ≥ 1.65（或 ≥ 1.58 且中位最大回撤优于 −12%）、0.15% 档 ≥ 1.45、近 10 折 ≥ 1.95、换手 ≤ 65×、对 `p23_ref_t3_dev` 的 |ρ| ≤ 0.15、种子组极差 ≤ 0.25；辅助六项为对 `REGIME_D` 的 |ρ| ≤ 0.65、0.08% 档 ≥ 1.30、0.15% 档 ≥ 1.10、近 10 折 ≥ 1.20、换手 ≤ 55×、种子组极差 ≤ 0.25）。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p28_base_lgbm_p168` | Track 2 的对照：28 维 24H LightGBM（骨架 `p23_lgbm_base_v2.yaml`，只改运行名与 `folds.purge_hours: 168`；`window.multiscale_features` 保持关闭，与下面三场同一隔离带）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_base_lgbm_p168.yaml`（189 次拟合只跑一次；2026-12-28 实测墙钟约 21.5 分钟）。RankIC 0.0915；0.08% 档净夏普 1.497、0.15% 档 1.210、近 10 折 1.942、种子组极差 0.451、年化单边换手 73.0×、对 `REGIME_D` 的 |ρ| 0.705 |
| `p28_ms_lgbm_24h` | Track 2 的 14 维跨尺度长周期特征 24H LightGBM（骨架同上，另开默认关闭的 `window.multiscale_features: true`；`src/indep_ai/multiscale_features.py`，最长回看 1,440 小时）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_lgbm_24h.yaml`（189 次拟合只跑一次；2026-12-28 实测墙钟约 21.4 分钟）。RankIC 0.0866；0.08% 档净夏普 1.128、0.15% 档 0.927、近 10 折 1.255、种子组极差 0.395、年化单边换手 58.1×、对 `REGIME_D` 的 |ρ| 0.547 |
| `p28_ms_lgbm_24h_pm` | Track 2 的 14 维跨尺度长周期特征 + Batch 2 `[pack_p, pack_m]` 的 24H LightGBM（骨架同上，另开 `window.multiscale_features: true` 与 `batch2_feature_groups: [pack_p, pack_m]`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_lgbm_24h_pm.yaml`（189 次拟合只跑一次；2026-12-28 实测墙钟约 21.6 分钟）。RankIC 0.0863；0.08% 档净夏普 0.985、0.15% 档 0.768、近 10 折 1.323、种子组极差 0.192、年化单边换手 51.1×、对 `REGIME_D` 的 |ρ| 0.557 |
| `p28_ms_lgbm_168h` | Track 2 的 14 维跨尺度长周期特征 168H LightGBM（骨架同上，另开 `window.multiscale_features: true`，只换 `window.hold_hours: 168` / `window.label_clip: 0.50` 与门槛 `0.0053 / 0.0011`，与阶段二十七的量纲对齐口径相同）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_lgbm_168h.yaml`（189 次拟合只跑一次；2026-12-28 实测墙钟约 22.1 分钟）。RankIC 0.1210；0.08% 档净夏普 1.429、0.15% 档 1.190、近 10 折 2.048、种子组极差 0.076、年化单边换手 77.5×、对 `REGIME_D` 的 |ρ| 0.477 |
| `p28_ms_mlp_24h` | Track 3 的原生多尺度多头网络（42 维 = 28 + 14；`model.kind: mlp_multiscale`，`fusion_mode: head_24h`，55,143 个可训练参数；骨架 `p27_h168_mlp_scaled.yaml`，只改口径 K28-11 列出的键）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_mlp_24h.yaml --workers 3`（189 次拟合只跑一次；2026-12-28 实测墙钟约 122.2 分钟）。RankIC 0.0773；0.08% 档净夏普 1.011、0.15% 档 0.730、近 10 折 1.542、种子组极差 0.134、年化单边换手 64.3×、对 `REGIME_D` 的 |ρ| 0.593 |
| `p28_ms_mlp_gate` | Track 3 的原生多尺度多头网络 + 端到端动态门控（42 维；`fusion_mode: scale_gate`，55,434 个可训练参数；改键同上）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_mlp_gate.yaml --workers 3`（189 次拟合只跑一次；2026-12-28 实测墙钟约 121.7 分钟）。RankIC 0.0879；0.08% 档净夏普 1.138、0.15% 档 0.817、近 10 折 1.412、种子组极差 0.306、年化单边换手 75.5×、对 `REGIME_D` 的 |ρ| 0.590 |
| `p28_ms_mlp_28d_ablation` | Track 3 的消融：28 维 + 同一个 `scale_gate`（`window.multiscale_features` 保持关闭，53,194 个可训练参数；改键同上）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_mlp_28d_ablation.yaml --workers 3`（189 次拟合只跑一次；2026-12-28 实测墙钟约 111.3 分钟）。RankIC 0.0947；0.08% 档净夏普 1.117、0.15% 档 0.843、近 10 折 1.333、种子组极差 0.368、年化单边换手 78.0×、对 `REGIME_D` 的 |ρ| 0.686 |
| `p28_ms_blend_24h` | Track 3 的异构预测级融合（零重训；14 维长周期特征的 LightGBM + head_24h 网络，每个决策时点两侧各做截面 Z-score 后 50 / 50；正文 = `p23_lgbm_base_v2.yaml` 只改运行名与隔离带；`--blend-preds outputs/p28_ms_lgbm_24h,outputs/p28_ms_mlp_24h`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_blend_24h.yaml --blend-preds outputs/p28_ms_lgbm_24h,outputs/p28_ms_mlp_24h`（零重训；2026-12-28 实测墙钟约 5.9 分钟）。RankIC 0.0839；0.08% 档净夏普 0.923、0.15% 档 0.692、近 10 折 1.477、种子组极差 0.454、年化单边换手 51.3×、对 `REGIME_D` 的 |ρ| 0.622 |
| `p28_ms_blend_gate` | Track 3 的异构预测级融合（零重训；14 维长周期特征的 LightGBM + scale_gate 网络，每个决策时点两侧各做截面 Z-score 后 50 / 50；正文 = `p23_lgbm_base_v2.yaml` 只改运行名与隔离带；`--blend-preds outputs/p28_ms_lgbm_24h,outputs/p28_ms_mlp_gate`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_blend_gate.yaml --blend-preds outputs/p28_ms_lgbm_24h,outputs/p28_ms_mlp_gate`（零重训；2026-12-28 实测墙钟约 4.9 分钟）。RankIC 0.0870；0.08% 档净夏普 1.030、0.15% 档 0.864、近 10 折 1.172、种子组极差 0.487、年化单边换手 61.9×、对 `REGIME_D` 的 |ρ| 0.645 |
| `p28_ms_blend_28d_ablation` | Track 3 的异构预测级融合（零重训；28 维对照 LightGBM + 28 维 scale_gate 网络，每个决策时点两侧各做截面 Z-score 后 50 / 50；正文 = `p23_lgbm_base_v2.yaml` 只改运行名与隔离带；`--blend-preds outputs/p28_base_lgbm_p168,outputs/p28_ms_mlp_28d_ablation`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p28_ms_blend_28d_ablation.yaml --blend-preds outputs/p28_base_lgbm_p168,outputs/p28_ms_mlp_28d_ablation`（零重训；2026-12-28 实测墙钟约 4.7 分钟）。RankIC 0.0928；0.08% 档净夏普 1.399、0.15% 档 1.179、近 10 折 1.615、种子组极差 0.382、年化单边换手 73.7×、对 `REGIME_D` 的 |ρ| 0.797 |

零重训格（跨组中位净夏普，0.08% 档）：Track 1 `mh_24_168_eq` 1.584、`mh_24_168_7030` 1.708、`mh_24_168_336` 1.671、`mh_24_gate168` 1.654、`mh_24_gate336` 1.642、`mh_24_168_z100` 1.410；Track 3 的三个 D 路径 0.5× + `R0_DEF` 叠加格 `ms_blend_24h_reg_d` 1.086、`ms_blend_gate_reg_d` 1.283、`ms_blend_28d_reg_d` 1.561（`p28_ms_blend_24h_reg_d`：0.08% 档净夏普 1.086、0.15% 档 0.893、Maker 档 1.181、近 10 折 1.788、种子组极差 0.285、年化单边换手 44.3×、对 `REGIME_D` 的 |ρ| 0.651；`p28_ms_blend_gate_reg_d`：0.08% 档净夏普 1.283、0.15% 档 1.112、Maker 档 1.421、近 10 折 1.521、种子组极差 0.403、年化单边换手 52.9×、对 `REGIME_D` 的 |ρ| 0.670；`p28_ms_blend_28d_reg_d`：0.08% 档净夏普 1.561、0.15% 档 1.356、Maker 档 1.696、近 10 折 1.814、种子组极差 0.522、年化单边换手 63.0×、对 `REGIME_D` 的 |ρ| 0.822）。

只读入口：`scripts/compare_phase28.py`（横向对比 → `reports/joint/phase28_multiscale_native/comparison.{md,json}`，`--gate-1 passed` 必须同时给 `--test-record`；`--record-tests <记录> -- <pytest 参数>` 在当前检出上跑官方 Gate 1 范围并写测试记录；`--capacity-audit`；`--root`）。`scripts/run_phase28_mh_blend.py`（`--list`、`--cells`）负责 Track 1；`scripts/run_phase28_ms_cells.py`（`--list`、`--cells`、`--trigger`）负责 Track 3 的格与 `K_AI28`；`scripts/run_phase28_track4.py`（`--plan`、`--make-configs`）负责 Track 4 条件场的机械判定与配置生成。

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


## 阶段二十九 Track 4A：Batch 3 跨市场核心特征 `b3_core` 与 `R1_B3` 跨市场 Regime 缩放（各只跑一次）

登记在 `docs/PHASE29_REGISTER.md` 第 3.5 节与 `docs/phase29_matrix.yaml` 的 `track4_ai_and_joint_q_v3`。起点是 Batch 3 审计里对 28 维同源特征保持低相关的四个跨市场列。本轮两件事：一场 40 维 LightGBM（28 维 + Pack P 3 + Pack M 5 + `b3_core` 4：`vix_level` / `dxy_chg_30d` / `btc_term_slope` / `defi_tvl_chg_30d`，按样本决策时点 `t` 取 Batch 3 宏面板 `outputs/p29_dev_batch3_panel/macro_1h.parquet` 里 `timestamp = t` 的行，`src/indep_ai/batch3_features.py` 只读、读入硬断言封存）与两个零重训格（`trading.regime_scale_mode: r1_b3_defensive` = R0_DEF 的 4 个指标 + 上述 4 个共 8 个带符号指标的因果分位均值、同一防御式 `clip(0.50 + R_b3, 0.50, 1.00)`；预测来源 = `p23_blend_base_v2_r1` 与 `p28_mh_24_168_7030`，规则 = 来源入库时的 trading 段 + D 路径 0.5×）。两个开关缺省都关闭（`window.batch2_feature_groups` 追加组名 `b3_core`、`trading.regime_scale_mode` 新取值 `r1_b3_defensive`），关闭时阶段九 ~ 二十八已入库结果逐字节复现。两个格不带配置文件（格清单在矩阵里，由 `scripts/run_phase29_b3.py` 落盘到 `reports/indep_ai/phase29_b3/runs/<格>/`，三候选齐备后写出 `trigger.json`（`K_AI29`，只写一次））。结论见 `reports/indep_ai/phase29_b3/trigger.md` 与登记追加 4：**`K_AI29` 六项全过 0 / 3、`AI29_best` = 无**——`p29_ai_r1b3_24h` 1.546（对 `REGIME_D` 1.644，差 -0.098 [-0.171, +0.075]）、`p29_ai_r1b3_mh7030` 1.670（对 `p28_mh_24_168_7030` 1.708，差 -0.038 [-0.138, +0.045]）、训练场见下（差 -0.549 [-0.798, -0.128]，稳定退步）；两个格对 `REGIME_D` 的 |ρ| 0.993 / 0.883。

| 配置 | 说明 |
| :--- | :--- |
| `p29_lgbm_b3_24h` | Track 4A 的 40 维 LightGBM（骨架 `p23_lgbm_pm.yaml`，只改 `run.name` 与 `window.batch2_feature_groups: [pack_p, pack_m, b3_core]`）。启动 `uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p29_lgbm_b3_24h.yaml`（189 次拟合只跑一次；2026-12-28 实测墙钟约 6.7 分钟，纯 CPU）。RankIC 0.0905（`p23_lgbm_pm` 0.0917）；0.08% 档净夏普 1.025、0.15% 档 0.814、近 10 折 1.739、种子组极差 0.429、年化单边换手 51.6×、对 `REGIME_D` 的 |ρ| 0.673、对 `p23_ref_t3_dev` 的 |ρ| 0.117；三个集成组 1.450 / 1.021 / 1.025 |

## 阶段三十：外审缺陷清零、慢入快出、月度滚动与指数时间衰减、体制内化 FiLM MLP 与 `Q_v4` 条件运行（各只跑一次）

登记在 `docs/PHASE30_REGISTER.md` 与 `docs/phase30_matrix.yaml`。起点是研发纲领 v3.0 的三项技术债（Debt-5 慢入快出、Debt-4 月度滚动与指数衰减、Debt-1 / 2 体制内化）与 Phase 28 外审缺陷 D01 / D02（Step 0 清零）。全部新开关默认关闭：`folds.time_decay_half_life_days`（拟合段指数时间衰减，只配 `lgbm` 与带 `cost_aware` 块的 MLP；关闭时不进折缓存指纹、复用签名与配置快照）、`model.kind: mlp_film_ctx`（`mlp_multitask` 的 M0 主干 + 跨币种截面上下文残差 + FiLM 体制调制，10,501 个参数）、`trading.open_fraction` / `trading.resize_reduce_fraction`（慢入快出的两个执行键，只在零重训格与条件联合运行的 AI 腿里显式打开）。三个触发器都不过线（`K_EXEC30` 0 / 4、`K_ADAPT30` 0 / 1、`K_FILM30` 0 / 2），`Q_v4` 条件运行一场不跑。两场 GPU 训练严格串行（`--workers 3`、`fold_cache: true`）。

| 配置（`configs/indep_ai/<名称>.yaml`） | 说明 |
| :--- | :--- |
| `p30_diag_blend_lgbm28_mlp42` | Track 0B 的交叉融合（零重训；左 A = `p28_base_lgbm_p168`（28 维 168H LightGBM），右 B = `p28_ms_mlp_gate`（42 维 scale_gate 网络）；正文 = `p23_lgbm_base_v2.yaml` 只改运行名；`--blend-preds outputs/p28_base_lgbm_p168,outputs/p28_ms_mlp_gate`，由 `scripts/run_phase30_cells.py --track diag` 代为启动；纯诊断、不进 DSR 试验池；入库在 `reports/indep_ai/phase30_diag/blends/`）。实测 3.3 分钟。RankIC 0.1022，0.08% 档净夏普 1.122、0.15% 档 0.920、近 10 折 1.559、六时点中位 1.118、种子组极差 0.214、年化单边换手 64.6×、对 `REGIME_D` 的 \|ρ\| 0.735、对 `p23_ref_t3_dev` 的 \|ρ\| 0.126。 |
| `p30_diag_blend_lgbm42_mlp28` | Track 0B 的交叉融合（零重训；左 A = `p28_ms_lgbm_24h`（14 维长周期特征 24H LightGBM），右 B = `p28_ms_mlp_28d_ablation`（28 维 scale_gate 网络）；正文同上只改运行名；`--blend-preds outputs/p28_ms_lgbm_24h,outputs/p28_ms_mlp_28d_ablation`；纯诊断、不进 DSR 试验池；入库在 `reports/indep_ai/phase30_diag/blends/`）。实测 3.2 分钟。RankIC 0.1026，0.08% 档净夏普 1.274、0.15% 档 1.078、近 10 折 1.534、六时点中位 1.021、种子组极差 0.122、年化单边换手 59.1×、对 `REGIME_D` 的 \|ρ\| 0.709、对 `p23_ref_t3_dev` 的 \|ρ\| 0.105。 |
| `p30_lgbm_m63_eq` | Track 2 Stage 2A（`m63_eq`：63 折月度重训、等权；正文 = `p23_lgbm_base_v2.yaml` 只改运行名与 `folds.test_months: 1` / `n_folds: 63`；`uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p30_lgbm_m63_eq.yaml`，纯 CPU；63 折运行不进 DSR 试验池）。实测 9.7 分钟。RankIC 0.0955，0.08% 档净夏普 1.335、0.15% 档 1.073、近 10 折 0.885、六时点中位 0.919、种子组极差 0.204、年化单边换手 73.0×、对 `REGIME_D` 的 \|ρ\| 0.643、对 `p23_ref_t3_dev` 的 \|ρ\| 0.078。 |
| `p30_lgbm_q21_hl540` | Track 2 Stage 2A（`q21_hl540`：21 折季度、指数时间衰减半衰期 540 天；正文同上只改运行名与 `folds.time_decay_half_life_days: 540.0`；启动命令同上换配置名）。实测 6.6 分钟。RankIC 0.0935，0.08% 档净夏普 1.112、0.15% 档 0.812、近 10 折 1.395、六时点中位 0.968、种子组极差 0.425、年化单边换手 67.1×、对 `REGIME_D` 的 \|ρ\| 0.637、对 `p23_ref_t3_dev` 的 \|ρ\| 0.055。 |
| `p30_lgbm_m63_hl540` | Track 2 Stage 2A（`m63_hl540`：63 折月度 + 半衰期 540 天；正文同上只改运行名与 `folds` 的三个键；63 折运行不进 DSR 试验池）。实测 12.3 分钟。RankIC 0.0941，0.08% 档净夏普 0.915、0.15% 档 0.627、近 10 折 0.887、六时点中位 0.924、种子组极差 0.098、年化单边换手 69.4×、对 `REGIME_D` 的 \|ρ\| 0.602、对 `p23_ref_t3_dev` 的 \|ρ\| 0.099。 |
| `p30_mlp_adapt` | Track 2 Stage 2B（六时点成本感知 M0 多任务 MLP + `Adapt_mode` = `q21_hl540` 的折网格与半衰期；正文 = `p23_mlp_base_v2.yaml` 只改运行名与 `folds.time_decay_half_life_days: 540.0`；`uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p30_mlp_adapt.yaml --workers 3`，与 Track 3 串行）。实测 410.9 分钟。RankIC 0.0966，0.08% 档净夏普 1.357、0.15% 档 1.087、近 10 折 1.640、六时点中位 0.998、种子组极差 0.346、年化单边换手 77.5×、对 `REGIME_D` 的 \|ρ\| 0.715、对 `p23_ref_t3_dev` 的 \|ρ\| 0.050。 |
| `p30_blend_adapt_r1` | Track 2 Stage 2B 的异构预测级融合（零重训；左 A = `p30_lgbm_q21_hl540`，右 B = `p30_mlp_adapt`，每个决策时点截面 Z-score 后 50 / 50；正文 = `p30_lgbm_q21_hl540.yaml` 只改运行名；由 `scripts/run_phase30_cells.py --track adapt` 代为启动）。实测 4.9 分钟。RankIC 0.1025，0.08% 档净夏普 1.410、0.15% 档 1.149、近 10 折 1.611、六时点中位 1.125、种子组极差 0.234、年化单边换手 67.6×、对 `REGIME_D` 的 \|ρ\| 0.829、对 `p23_ref_t3_dev` 的 \|ρ\| 0.060。 |
| `p30_mlp_film_ctx` | Track 3（`model.kind: mlp_film_ctx`：M0 主干 + 跨币种截面上下文残差 + FiLM 体制调制，恰 10,501 个参数；正文 = `p23_mlp_base_v2.yaml` 只改运行名与 `model.kind`；`uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p30_mlp_film_ctx.yaml --workers 3`，与 Track 2B 串行）。实测 500.3 分钟。RankIC 0.0945，0.08% 档净夏普 1.324、0.15% 档 1.069、近 10 折 1.819、六时点中位 1.217、种子组极差 0.512、年化单边换手 78.4×、对 `REGIME_D` 的 \|ρ\| 0.747、对 `p23_ref_t3_dev` 的 \|ρ\| 0.064。 |
| `p30_blend_film_raw` | Track 3 的异构预测级融合（零重训；左 A = `p23_lgbm_base_v2`，右 B = `p30_mlp_film_ctx`；正文 = `p23_lgbm_base_v2.yaml` 只改运行名；`--blend-preds outputs/p23_lgbm_base_v2,outputs/p30_mlp_film_ctx`，由 `scripts/run_phase30_cells.py --track film` 代为启动）。实测 5.2 分钟。RankIC 0.1011，0.08% 档净夏普 1.307、0.15% 档 1.091、近 10 折 1.856、六时点中位 1.143、种子组极差 0.089、年化单边换手 62.5×、对 `REGIME_D` 的 \|ρ\| 0.854、对 `p23_ref_t3_dev` 的 \|ρ\| 0.068。 |

零重训格（入库在 `reports/indep_ai/phase30_{exec,adapt,film}/runs/<格>/`，由 `scripts/run_phase30_cells.py --track exec|adapt|film` 落盘；每格带 `_complete.json` / `_source.json`（来源组级预测的 SHA-256）；读数 = UTC 00 0.08% 档跨组中位净夏普 / 0.15% 档 / 六时点中位 / 五窗之和 / 日线最大回撤 / 年化单边换手 / 种子组极差）：

- Track 1 慢入快出 `p30_exec_asym_resize_24h`（开仓 —× / 同向加仓 0.50× / 同向减仓 1.00×）0.08% 档净夏普 1.560、0.15% 档 1.347、六时点中位 1.106、五窗之和 -26.67%、回撤 -12.22%、换手 55.4×、极差 0.240
- Track 1 慢入快出 `p30_exec_sifo_24h`（开仓 0.50× / 同向加仓 0.50× / 同向减仓 1.00×）0.08% 档净夏普 1.497、0.15% 档 1.322、六时点中位 1.226、五窗之和 -20.44%、回撤 -10.55%、换手 40.5×、极差 0.057
- Track 1 慢入快出 `p30_exec_asym_resize_mh`（开仓 —× / 同向加仓 0.50× / 同向减仓 1.00×）0.08% 档净夏普 1.628、0.15% 档 1.420、六时点中位 1.202、五窗之和 -21.82%、回撤 -14.00%、换手 52.6×、极差 0.171
- Track 1 慢入快出 `p30_exec_sifo_mh`（开仓 0.50× / 同向加仓 0.50× / 同向减仓 1.00×）0.08% 档净夏普 1.559、0.15% 档 1.381、六时点中位 1.279、五窗之和 -17.21%、回撤 -10.82%、换手 38.7×、极差 0.017
- Track 2B 融合格 `p30_adapt_reg_d`：0.08% 档净夏普 1.360、0.15% 档 1.154、六时点中位 1.172、五窗之和 -26.81%、回撤 -14.18%、换手 53.9×、极差 0.099、对 `p23_ref_t3_dev` 的 |ρ| 0.058（融合 `p30_blend_adapt_r1` + 路径 D 0.5× + `R0_DEF`）
- Track 3 融合格 `p30_blend_film_d_only`：0.08% 档净夏普 1.289、0.15% 档 1.105、六时点中位 1.134、五窗之和 -27.67%、回撤 -13.35%、换手 53.4×、极差 0.110、对 `p23_ref_t3_dev` 的 |ρ| 0.086（融合 `p30_blend_film_raw` + 路径 D 0.5×，不叠加 Regime）
- Track 3 融合格 `p30_blend_film_reg_d`：0.08% 档净夏普 1.352、0.15% 档 1.170、六时点中位 1.129、五窗之和 -28.52%、回撤 -13.75%、换手 49.9×、极差 0.090、对 `p23_ref_t3_dev` 的 |ρ| 0.082（融合 `p30_blend_film_raw` + 路径 D 0.5× + `R0_DEF`）
- Track 0B 的诊断格 `p30_diag_lgbm28_mlp42_reg_d` / `p30_diag_lgbm42_mlp28_reg_d`（`reports/indep_ai/phase30_diag/runs/`，纯诊断、不进 DSR 试验池、不构成提名）。

触发判定只写一次：`reports/indep_ai/phase30_{exec,adapt,film}/trigger.{json,md}`（`--track` 的最后一步；Stage 2A 的机械选型在 `reports/indep_ai/phase30_adapt/stage2a_select.json`，`Adapt_mode` = `q21_hl540`）。两场 63 折月度 LightGBM（`m63_eq` / `m63_hl540`）与零重训格按既有规则不进 DSR 试验池。横向对比 `scripts/compare_phase30.py` → `reports/joint/phase30_arch_v3_adaptation_exec/comparison.{md,json}`；联合层的条件运行见 `configs/joint/README.md` 的阶段三十节。

## 阶段三十一-B：训练内快速路径（环境开关 `TRADING_FAST_FIT`，默认关闭；零新配置）

本阶段没有新增任何 `configs/indep_ai/*.yaml`。研发团队补丁（`docs/PHASE31B_FAST_FIT_PATCH.md`）加阶段三十一-B 的逐位等价优化落在训练路径上，由**环境变量** `TRADING_FAST_FIT=1` 打开（未设 = 原路径；其它取值 `ValueError`），只经 `fit_predict_cost_aware` 与训练内选轮传入，独立评估仍用原回放。

- 打开后训练内回放走快速路径：空仓且无挂单的合约在下一次决策前与块末按截至当时的最后有效 K 线追平价格与缺线计数；训练项不读的只读汇总（敞口追踪 / 四场景统计 / 逐合约汇总表 / 映射追踪表）不建；账本是稀疏的 `_TrainLedger`（只在事件小时记行，`chunk_cost` 只在日界与块末读权益类列）；`fit_fold` 已算好的辅助标签直接复用。评估路径（`TRADING_FAST_FIT` 关闭或未给 `_fit_valid_index`）逐字节不变。
- **折缓存不混用**：`world_fingerprint` 带上 `fast_fit: True` 标记；`cost_aware.py` / `backtester.py` 的源码在折缓存指纹里，改动后旧标记再次启动时按设计退役。切换开关前结束当次工作。
- 只验证了 `p30_mlp_adapt`（六时点成本感知 M0 多任务 MLP）与 `p30_mlp_film_ctx`（FiLM）两个模型；对 `a8e96d6` 的 36 项指纹逐字节相同（每一版候选 + 最终四对配对每对 9 项）。原机四对配对加权提速 MLP 1.695× / FiLM 1.646×（`reports/indep_ai/phase31b_fast_fit/benchmark.{md,json}`）。
- 用法（PowerShell，只在验收后的独立训练进程里）：`$env:TRADING_FAST_FIT = "1"`（Windows 派生的子进程会继承；恢复用 `Remove-Item Env:TRADING_FAST_FIT`）。是否设为正式训练默认留研发团队裁定（`docs/PHASE31B_REGISTER.md` 追加 1）。
- 入口：`scripts/report_phase31b_fast_fit.py`（由 `reports/indep_ai/phase31b_fast_fit/raw/` 重建三份报告）；`scripts/compare_phase31b.py --record-tests outputs/_gate1/p31b.json -- -m "not historical" -n 3 --dist loadgroup -q`（Gate 1 v4 记录）、`--rebuild-reports`（逐字节核对）；归因线 `scripts/run_phase31b_attrib.py` → `reports/alpha_lab/phase31b_attrib/`。

## 阶段三十二：多批分时 / 暴跌防线 / 多空解耦挤空头 / 原始序列 TCN（两场 GPU 训练 + 全部零重训格；各只跑一次）

- `p32_mlp_asym_ls.yaml`：Track 2 的 `model.kind: mlp_asym_ls`（多空解耦 + 路径 / 终点双挤空头，13,015 参数），六时点成本感知交易项（`trade_phases: [0, 4, 8, 12, 16, 20]`、`select_by_trade: true`），28 维 strict_v2 特征，统一 P0 执行基线四开关显式打开；`TRADING_FAST_FIT=1`、`--workers 3`。
- `p32_tcn_ca.yaml`：Track 3 的 `model.kind: tcn_ca`（滚动 4H 因果序列 TCN，16,365 参数），计时保护门判定后的 **Branch B**（`trade_phases: [0]`，单时点成本感知交易项；监督仍覆盖全 6 相位、评估完整出全 6 相位表），`TRADING_FAST_FIT=1`、`--workers 3`。
- 派生格不新增配置：Track 1A / 1B 的多批与暴跌防线格、Track 2 的三种 `asym_mode` 单腿与三个融合格、Track 3 的两个家族融合与固定等权三家族融合都由 `scripts/run_phase32_cells.py` 按 `docs/phase32_matrix.yaml` 在已落盘的组级预测上零重训回放（规则取 `p23_blend_base_v2_r1.yaml` 的执行段与各预测来源的登记）。
- 入口：`scripts/run_phase32_cells.py`（格）、`scripts/run_phase32_fast_fit_record.py`（K32-7 逐位对账与计时门记录 → `reports/joint/phase32_arch_breakthrough/fast_fit_parity.json`）、`scripts/compare_phase32.py --record-tests outputs/_gate1/p32.json -- -m "not historical" -n 3 --dist loadgroup -q`（Gate 1 v4 记录）与 `--gate-1 passed --test-record …`（横向对比 `reports/joint/phase32_arch_breakthrough/comparison.{md,json}`）。

## 阶段三十三：千 U 纯永续与 Track 2A / 2B 零重训格（无新增 `configs/indep_ai/*.yaml`）

阶段三十三（`docs/PHASE33_REGISTER.md`）在独立 AI 线上全部零重训：`exclude_top_adv_k`（默认 0）、`short_weight_scale`（默认 1.0）与 `exchange_filter_profile`（默认 null）三个开关都是 `TradingRules` 键、放在 `PHASE32_TRADING_KEYS` 之前、默认关闭时从折指纹剔除；`cs_zscore` 复用阶段十二-A 的 `trading.signal_mode`。10 个格由 `scripts/run_phase33_cells.py` 按 `docs/phase33_matrix.yaml` 在 `outputs/p23_blend_base_v2_r1` / `outputs/p32_mlp_asym_ls` / `outputs/p32_tcn_ca` 的已落盘组级预测上回放，落盘 `reports/indep_ai/phase33_smallcap/runs/`（Track 2A 五格）与 `reports/indep_ai/phase33_p32_closure/runs/`（Track 2B 五格）。横向对比 `scripts/compare_phase33.py` → `reports/joint/phase33_smallcap_perp/comparison.{md,json}`；联合层 Track 1A 的四份配置见 `configs/joint/README.md` 的阶段三十三节；Track 1B 矩阵 `scripts/run_phase33_joint.py` → `reports/joint/phase33_smallcap_perp/filter_matrix.json`。Phase 32 修订 01 重算 `scripts/build_p32fix.py` → `reports/joint/phase32_arch_breakthrough/comparison_p32fix.{md,json}`（原 `comparison.{md,json}` 不动）。


## 阶段三十四：8 维内生结构特征 × `cs_vol_orth` 标签的五场训练（`docs/PHASE34_REGISTER.md`）

阶段三十四（`docs/PHASE34_REGISTER.md` 口径 K34-3 ~ K34-5）在独立 AI 线上新增两个**默认关闭**的开关：`window.xsec_struct_features`（8 维内生结构特征 `xlag_corr_btc_168h` / `xlag_btc_beta_resid_24h` / `xlag_btc_lead4h_gap` / `xlag_eth_lead4h_gap` / `path_lower_wick_24h` / `path_efficiency_24h` / `basis_24h_mean` / `basis_72h_z`，追加在原 28 维之后，总宽 36；开启时配置必须声明 `data.aux_panel_dir`；实现 `src/indep_ai/xsec_struct.py`，与 `src/alpha_lab/residuals.py::build_probes` 逐值一致）与 `window.label_mode: cs_vol_orth`（在每个决策时点的截面上对 `vol_168h` 正交化的残差标签 `y⊥`，只配 `lgbm` / `mlp_multitask`；`SampleTable.y` / `y_residual` 保持原始口径，只有拟合与早停读 `y_fit = y⊥`）。两个开关都进折缓存指纹（`xsec_struct.py` 源码哈希一并计入）。

- `p34_lgbm_36d_res.yaml`：`p23_lgbm_base_v2.yaml` + 36 维（`cs_residual` 标签）——2×2 的「只加特征」格。
- `p34_lgbm_28d_vorth.yaml`：`p23_lgbm_base_v2.yaml` + `cs_vol_orth`（28 维；显式 `xsec_struct_features: false`）——「只换标签」格。
- `p34_lgbm_36d_vorth.yaml`：36 维 + `cs_vol_orth`——「特征 + 标签」格。
- `p34_mlp_36d_res.yaml` / `p34_mlp_36d_vorth.yaml`：`p23_mlp_base_v2.yaml`（M0 六时点成本感知多任务 MLP，`36→96→64→5`，闭式参数量 10,405）+ 同上两个变量；GPU 训练前先过 `TRADING_FAST_FIT=0` 对 `=1` 的逐位对账（`scripts/run_phase34_fast_fit_record.py` → `reports/joint/phase34_smallcap_orth_paperv2/fast_fit_parity_p34.json`），正式运行 `TRADING_FAST_FIT=1 uv run python scripts/run_phase9_indep_ai.py --config <本文件> --workers 3`。
- 零重训格不新增配置：Track 1A 五个千 U 执行格（`trading.affordability_mode` 两模式 + `exclude_top_adv_k=1` + 慢入快出）与 Track 2 四个融合格（`p34_blend_36d_res_regd` / `p34_blend_36d_vorth_regd` / `p34_blend_regd_vorth_7030` / `p34_blend_36d_res_vorth_7030`，规则 = REGIME_D，连续费率档另带 0.15% 压力档——登记解释 5.3）由 `scripts/run_phase34_cells.py --track exec|orth` 按 `docs/phase34_matrix.yaml` 回放，落盘 `reports/indep_ai/phase34_smallcap_exec/runs/` 与 `reports/indep_ai/phase34_orth_ai/runs/`；联合层 Track 1B 的八场纯永续矩阵由 `scripts/run_phase34_joint.py` 从 `configs/joint/p33_q3_perp_*.yaml` 机械派生 → `reports/joint/phase34_smallcap_orth_paperv2/exec_matrix.json`。
- 入口：`scripts/run_phase34_fast_fit_record.py`（K34-5 前置门禁记录）、`scripts/run_phase34_cells.py`（格）、`scripts/run_phase34_joint.py`（联合矩阵）、`scripts/compare_phase34.py`（横向对比与一页决策摘要 → `reports/joint/phase34_smallcap_orth_paperv2/comparison.{md,json}`；`K_PAPER_V2_34` 的现场核验也在这个入口里）。离线模拟盘 v2 的两份模板在 `configs/paper_v2/`。
