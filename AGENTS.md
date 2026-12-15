# AGENTS.md — 量化工程开发规范与铁律

本仓库用于研发 **Binance U 本位永续合约主流币 CTA 与双分支量化系统（`crypto_xs_quant`）**。两个策略分支共用同一份数据面板与同一套锁定的裁判口径：

- **分支一 · 纯规则 CTA**（`src/cta/`）：月度动态 Top 10 币池 + 严格因果的 4H 趋势信号 + 逐小时事件驱动账本，零机器学习、零搜参；
- **分支二 · AI Meta-Labeling / 体制识别**（`src/meta_ai/`，预留骨架）：在纯规则分支的信号之上学习“何时信、信多少”。

阶段五 / 六新增的两根独立支柱——**支柱 B · 期现资金费率套利**（`src/carry/`）与**支柱 C · OI 爆仓出清 / 拥挤反转**（`src/oi_rev/`）——同样只依赖共享底座、零搜参，经**统一账户组合层**（`src/portfolio/`）与分支一在同一份现金与保证金池里联合回放。

阶段九新增与纯规则线完全解耦的第 5 条线——**独立 AI 线**（`src/indep_ai/`）：月度成熟 Top-20 币池 + 168h 因果窗口 + 24H 含资金费标签，六组锁定模型（B1 岭回归 / B2 LightGBM / B3 CatBoost + 三档因果 TCN）共用同一套成本感知滞后死区 4H 交易映射与逐小时净仓位账本；全部常数由规格书事前锁定，每组正式实验只跑一次。

阶段十在独立 AI 线上做 **Round 1.5**（`docs/PHASE10_AI_R15_SPEC.md`）：交易映射修复（24H 决策 + 预测单时点去均值 + 状态机读盯市权重 + 净敞口上限 + 组合波动缩放；Group M）与横截面残差标签对照（Group R），全部是默认关闭的开关；`M_N2` 复用阶段九 N2 已入库的样本外预测（`--reuse-preds`），七场正式实验各只跑一次。

阶段十一做两件事（`docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md`）：给现役最优纯规则 `T3_ASVOL` 做 P0 深度审计（OI 事件屏蔽的完整统一账户重放、CTA / Carry 的利润来源），并在独立 AI 线上做双路归因——`R_B2` 的预测集成 × 资金费过滤 2×2（`A0` ~ `A3`）与 `R_N3`（约 30 万参数的因果 TCN）对 `R_N2` 的同条件配对；两个新开关默认关闭，另有三项只读诊断与只读附录（强制空仓的窗口只来自命令行），每场正式实验只跑一次。

阶段十二-A 做两件事（`docs/PHASE12A_QUAD_AND_TCN_SPEC.md`）：新增顶层编排包 **联合统一账户层**（`src/joint/`），把 `T3_ASVOL`（CTA + Carry + OI_Rev）与独立 AI 线的 `A3` 放进同一份现金与保证金池做四支柱逐小时联合回放（`Q0` 零回归自检、`Q1` AI 腿 0.60×、`Q2` 1.00×；正式检验 Gate 3：0.08% 基准档净夏普 ≥ 1.50 且日线最大回撤 ≤ 20%，按跨集成组中位数判定）；并在独立 AI 线上做 `R_N2` 的零重训复活检验（`N2_F` / `N2_ZF`：默认关闭的新开关 `trading.signal_mode: cs_zscore` 与 8 bps 资金费过滤，复用阶段十 `R_N2` 已落盘的样本外预测）。零新下载、零 GPU 重训，五场正式实验各只跑一次。

阶段十二-B（`docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md`、`docs/TASK_BRIEF_PHASE12B.md` 与执行中途生效的 5 条修订 `docs/PHASE12B_AMENDMENT_01.md`）做四件事：新增 **数据适配器**（`src/joint/data_ext_adapter.py`，全仓库唯一允许导入 `src.data_ext` 的模块），把 `data_ext/` 只读转换成回测面板并核验重叠窗零偏差；在联合统一账户层新增两个**默认关闭**的开关 `margin_guard_mode: all_perp_deleverage`（全永续腿保证金警戒：盘后杠杆 > 2.5× 或保证金率 < 30% 时下一小时开盘把四条永续腿等比减到 2.0× 以内）与 `execution_delay_hours: 1`（AI 腿指令延迟成交的只读压测）；在历史研究对照窗上补做数据修订敏感性（修订 3）与实验块 1（`Q1_VFIX` / `Q1_GUARD` / `Q2_GUARD` / `Q1_LAG1H` / `Q2_LAG1H`）；以及对锁死的五个候选做**零调参终极历史盲测**（`B_T3` / `B_A3` / `B_Q1` / `B_Q1G` / `B_Q2G`，主计分窗 `2021-02-01 ~ 2022-10-31`）：先预检（只看币池人数与样本数、不看盈亏）写预检锁，再训练一次、每个候选只回放一次，判决只用 0.08% 基准档、主计分窗与事前锁死的门槛（Strong Pass / Conditional Pass / Alpha Fail / Survival Fail）。盲测阶段判决为 **Conditional Pass**（主候选 `B_Q1`）。实验块 3（`2026-12-01` 起的前向观测）按修订 5 未执行，`2026-12-01` 起的数据封存。

阶段十三（`docs/TASK_BRIEF_PHASE13.md`，数据三分区见第 6 节）分两条线。**B 线 · 只读前瞻模拟盘**（`docs/PHASE13B_PAPER_RUNNER_SPEC.md`、`src/paper/`）：冻结冠军 `Q1_GUARD` 在实盘前瞻封存区（`2026-12-01` 起）上做零私钥、零下单接口的只读前瞻推理与账本记录（Taker / Maker 双影子账本、哈希链账本 `outputs/paper_q1_guard/ledger.jsonl`、入库的 `reports/paper/q1_guard_status.md` 与 `q1_guard_catchup_summary.json`）。**A 线 · 独立 AI 线特征、币池与风控升级**（`docs/PHASE13A_AI_UPGRADE_SPEC.md`）：在开发与内部验证池上（面板 `2020-01-01 ~ 2026-05-31 23:00 UTC`，由数据适配器从 `data_ext/` 只读导出到 `outputs/p13a_dev_panels/`）做 21 折（2021-03 ~ 2026-05）的四个事前登记、零调参实验——`P13_BASE`（A3 的配置只换面板与切分的对照组）、`P13_F1`（训练池 Top-50 / 交易池 Top-20 解耦 + 因果崩盘防线）、`P13_F2`（另加 20 维扩展特征）、`P13_F3`（另加排序高斯标签与 LightGBM / CatBoost 50 / 50 集成）。全部新开关默认关闭（全关时阶段九 ~ 十二已入库结果逐字节复现），横向对比 `scripts/compare_phase13a.py` 只读入库汇总，按规格书第 5 节的六项事前登记标准给出晋级判定。阶段十三-A 的结果（`reports/indep_ai/phase13a_ai_upgrade/comparison.md`）：**三个候选都不提名**——`P13_F1`（训练池解耦 + 崩盘防线）基准档中位净夏普 1.11 对 `P13_BASE` 的 0.96（+0.146，未到 +0.15）、年化换手 95.4 是基准 66.9 的 1.43 倍（上限 1.15 倍）；`P13_F2`（+20 维扩展特征）0.80、`P13_F3`（+排序高斯标签 + 双树集成）0.78，换手 110 / 231 倍；三个候选的收益都集中在 2021 ~ 2023，近段（2023-12 ~ 2026-05）都不如 `P13_BASE`。任务书的停止条件：`P13_BASE` 对盲测窗 `B_A3` 的事前核对（两个日历段净收益同号）在 2022-01 ~ 2022-10 异号（+3.21% 对 -5.36%；整个 2021-03 ~ 2022-10 子区间同号，账务恒等式误差 1e-14），按事前核对记作趋势背离、交研发团队裁定。另两个要连同结果读的事实：`P13_BASE` 有 4 折全体种子早停在 1 ~ 22 轮、去均值后的预测幅度塌到 ±0.20% 开仓门槛附近或以下（有的集成组整折低于门槛），AI 腿在 2022-07 ~ 08、2023-07 ~ 11、2024-07 ~ 08 整月空仓（三个候选没有）；5m 微结构列在 2021-12 之前几乎没有记录。模拟盘首 329 小时 Taker 账中位 +1.03%（只是前瞻观察，不构成验收证据）。

阶段十三-A2（`docs/TASK_BRIEF_PHASE13A2.md`、`docs/PHASE13A2_SPEC.md`）在阶段十三-A 定位的三个机制上做**独立 AI 线三点精准手术**，并顺手修模拟盘的一处显示口径。手术全部在 `src/indep_ai/` 既有的九个模块内新增**默认关闭**的开关：滑动训练窗（`folds.rolling_fit_months`：第 k 折的拟合段起点改为 `max(folds.fit_start, val_start − M 个自然月)`，历史不足的折截断在拟合起点；拟合段右端、验证段与测试段不变）、训练池分层样本加权（`universe.train_tier_weights`：样本所在月份的 Top-20 交易池成员权重 `trade_pool`、只在 Top-50 训练扩展池里的权重 `extra_pool`，判定只看因果币池；拟合与早停同权——LightGBM 走 `sample_weight` / `eval_sample_weight`，CatBoost 走 `sample_weight` 与 `Pool(..., weight=)`；`val_loss` 仍不加权、加权后的另记 `val_loss_weighted`；只在训练 / 交易币池解耦时可用）、扩展特征分组（`window.extended_feature_groups`：只追加登记的维度组，缺省仍是全部 4 组 20 维）；截面 Z-score 信号复用阶段十二-A 已入库的 `trading.signal_mode: cs_zscore`（只换配置：门槛 1.00σ / 0.25σ）。在同一份开发面板与 21 折开发验证窗上做三场事前登记、零调参实验——`P13A2_S1`（`P13_F1` + 24 个月滑动窗 + 分层权重 1.0 / 0.3）、`P13A2_S2`（另加精简的 14 维扩展特征 `[btc_rel, cs_rank, basis]` 与 `cs_zscore`）、`P13A2_S3`（另加排序高斯标签与双树集成）；横向对比 `scripts/compare_phase13a2.py` 把三场与阶段十三-A 的 `P13_BASE` / `P13_F1` / `P13_F3` 并列，按规格书第 4 节的七项事前登记标准判定（唯一参照 `P13_BASE`）。结果（`reports/indep_ai/phase13a2_precision_upgrade/comparison.md`）：**三个候选都不提名**——`P13A2_S1` 基准档中位净夏普 0.90 对 `P13_BASE` 的 0.96（-0.059）、2023-12 ~ 2026-05 子时代 0.31（门槛 0.80；`P13_BASE` 自己是 1.29、`P13_F1` 是 0.35）、LUNA 只减亏 8%（`P13_F1` 的切片净收益是 -1.98%）、年化换手 88.7（上限 90.0×）；`P13A2_S2` 0.84、换手 116.9；`P13A2_S3` 0.73、换手 127.0（RankIC 0.112，仅次于 `P13_F3` 的 0.114）。三个候选的种子组夏普极差都低于基准、与 `T3_ASVOL` 的相关性都过线，但收益同样集中在 2021 ~ 2023。全关时阶段九 ~ 十三-A 的已入库结果逐字节复现（三份配置的冒烟黄金摘要与入库逐字节复现测试在 `tests/test_phase13a2_precision_upgrade.py`）。**模拟盘显示修复**：`src/paper/reporter.py` 里未平仓 AI 持仓的 `last_price` 改取窗口期末最新有效收盘价（缺失才回退到最后一次成交价；纯展示口径，账本 / 盯市 / 权益计算不变）；`run_paper_q1_guard.py` 新增 `--replay-booked`（只读重放已入账的小时：不同步、零外网请求、不追加账本），重生成状态报告后哈希链账本与双账本权益 / PnL 逐位不变。

路线 A（24H 山寨币横截面多空，阶段一 ~ 阶段三 v2）已于 2026-12-11 正式关闭：全部代码、配置、测试与历史报告保存在带注释的 Git Tag `archive/route-a-final`，主干只在 `archive/route_a_xs/` 留下文档与最终对比矩阵。

**角色边界**：项目研发团队负责金融假说、策略与信号设计、风控标准与验收拍板；**你（Coding Agent）严格承担工程开发、测试编写与代码重构职责**，严禁私自篡改回测口径、修改标签定义或为了“让回测曲线更好看”而在测试集上偷偷调参。

---

## 1. 硬件与环境约定

- **本地主力环境**：AMD 6800H + 64GB RAM + RTX 3060 6GB。纯规则 CTA 全部在本地 CPU 上运行（单场约 1 分钟）；阶段九的 B1 ~ B3 在 CPU 上单场约 1.5 ~ 2 分钟，三档因果 TCN（3 个种子 × 12 折）在本地 RTX 3060 6GB 上单场分别约 1.4 / 1.4 / 2.2 小时，训练期间整卡显存占用很高（N3 约 5.7 / 6.1 GB），此时不要在这张卡上同时跑测试或别的训练。阶段十的 M_B1 / M_B2 / M_B3 / R_B2 / R_B3 在 CPU 上单场约 1.3 ~ 1.8 分钟，复用预测的 M_N2 约 1.2 分钟，R_N2（残差标签的 10.3 万参数因果 TCN）在本地 RTX 3060 上约 1.5 小时。阶段十一的 `T3_ASVOL` 审计约 3 分钟，`R_B2` 新增 6 个种子约 2.7 分钟，`A0` ~ `A3` 与 `R_N2` 的只读附录重放各约 1.3 分钟，`R_N3`（约 29.9 万参数的残差标签因果 TCN）在本地 RTX 3060 上约 2.6 小时（显存峰值约 1.4 GB）。阶段十二-A 的 `Q0` 约 3 分钟，`Q1` 约 6.5 分钟，`Q2` 约 6.7 分钟，零重训的 `N2_F` / `N2_ZF` 各约 1.5 ~ 2 分钟，横向对比约 1 分钟（全部只用 CPU）。阶段十二-B 的适配器导出约 3.4 分钟，旧窗联合层单场（5 档成本 × 3 个集成组、不做压力重放）约 2.6 ~ 4.7 分钟，盲测预检不到 1 分钟、`B_A3` 的 9 个种子（LightGBM，8 折）约 1.7 分钟、五个候选回放合计约 4.7 分钟，横向对比约 20 秒（全部只用 CPU）；全量测试约 1173 项、10 ~ 11 分钟。阶段十三（2026-12-15，全部只用 CPU）：开发面板导出（2020-01 ~ 2026-05，含 5m metrics 的小时聚合，约 1.35 亿行原始记录）约 35 分钟、进程峰值内存约 7 GB，必须在后台跑；`P13_BASE` 约 4 分钟、`P13_F1` 约 7 分钟、`P13_F2` 约 9 分钟、`P13_F3`（LightGBM + CatBoost 各 9 个种子 × 21 折）约 27 分钟，横向对比约 3 秒（含读本地扩展面板统计覆盖）；模拟盘的模型冻结里预热面板从 `data_ext` 导出约 10 分钟，首次补齐（329 小时）的前瞻同步 4,437 次 REST 请求约 30 分钟，之后每小时一次的前瞻同步约 10 秒、回放约 30 秒；全量测试约 1308 项、13 ~ 18 分钟。阶段十三-A2（2026-12-15，全部只用 CPU）：`P13A2_S1` 约 6.4 分钟、`P13A2_S2` 约 8.4 分钟、`P13A2_S3`（LightGBM + CatBoost 各 9 个种子 × 21 折）约 18.3 分钟，横向对比约 10 秒（含读六场的本地账本与样本外预测），模拟盘的 `--replay-booked` 只读重放约 30 秒；真实数据上的静默干跑（1 组 2 个种子走全部 21 折与全部开关，不落盘、不看绩效）每场 2 ~ 6 分钟。
- **云端算力保留**：Colab Ultra（1,000 算力点/月）只留给 AI 分支的重型深度学习与大模型推理；任何未来涉及 PyTorch 的脚本都必须支持 `--smoke-test` 参数，先在本地 3060 6G 上跑通小 Batch 冒烟测试，再上云端。
- **包管理与核心栈**：优先使用 `uv` 管理虚拟环境与依赖；数据处理强制优先 **Polars + DuckDB + Parquet**，避免用纯 Pandas 对全市场多年 1H 宽表做低效循环。
- **可选依赖组 `indep_ai`**：`torch`（CUDA 轮子，本机 RTX 3060 6G 可跑三档因果 TCN）与 `catboost` 只放在可选依赖组里（`uv sync --extra indep_ai`）并在函数内惰性导入；核心依赖不得引入它们。阶段九的两个运行入口（`run_phase9_indep_ai.py`、`run_phase9_sample_inventory.py`）都支持 `--smoke-test`（合成面板，只写 `outputs/`，不写 `reports/`）；横向对比入口 `compare_phase9.py` 只读入库汇总。阶段十起 `run_phase9_indep_ai.py` 另支持 `--reuse-preds <dir>`（复用某次运行目录里已校验的样本外预测并跳过训练；六段配置逐键一致且三个种子的预测文件完整才放行，否则报错退出），阶段十的横向对比入口 `compare_phase10.py` 同样只读入库汇总。阶段十一新增三个只读的命令行开关：`--read-only-diagnostics`（只读诊断，不改任何交易）、`--flat-window-replay 起日/止日`（窗口内强制空仓的只读完整重放；**窗口只能来自命令行，严禁写进任何配置或策略规则**）与多源 `--reuse-preds DIR[,DIR...]`；纯规则 `T3_ASVOL` 的 P0 审计入口 `run_phase11_rule_audit.py` 同样支持 `--smoke-test`，横向对比入口 `compare_phase11.py` 同样只读入库汇总。阶段十二-A 新增联合账户入口 `run_phase12a_quad.py`（`--smoke-test` 用合成面板、只写 `outputs/`；`--ai-flat-window 起日/止日` 是只读压力重放的 AI 强制空仓窗口，**同样只能来自命令行**），横向对比入口 `compare_phase12a.py` 同样只读入库汇总（另读 `T3_ASVOL` 的本地逐日净值与 `R_N2` 的本地只读附录产物，读前都与入库汇总交叉核对）。阶段十二-B 新增三个入口：数据导出 `build_p12b_ext_panels.py`（只读 `data_ext/` 与 `data/`，面板写 `outputs/data_ext_panels_2020_2026/`，审计 `adapter_audit.json` 随代码入库；支持 `--smoke-test`）、盲测流水线 `run_phase12b_blind.py`（`preflight` / `train` / `replay all` / `status` 四步；`--smoke-test` 用合成行情跑进临时工作区、不写 `reports/`）与横向对比 `compare_phase12b.py`（只读入库汇总、预检锁与本地逐小时账本；`--gate-1`、`--only old-window|blind|all`）。阶段十三新增三个入口：开发面板导出 `build_p13a_dev_panels.py`（只读 `data_ext/`，面板写 `outputs/p13a_dev_panels/{panel,aux_panel}/`，审计随代码入库；支持 `--smoke-test`，正式导出是长任务、须在后台跑）、横向对比 `compare_phase13a.py`（只读入库汇总与本地明细；`--gate-1` 如实告知 pytest 与 Ruff 的结论）与只读前瞻模拟盘 `run_paper_q1_guard.py`（`--freeze-models` 只做一次、`--catchup-from 起日` 补齐、`--once` 每小时一次、`--smoke-test` 离线冒烟；零私钥、零下单，只读 Binance 公共行情接口白名单）。阶段十三-A 的四场正式实验仍用 `run_phase9_indep_ai.py --config configs/indep_ai/p13a_*.yaml`；`data_ext` 的读取只经联合层的只读适配器（独立 AI 线不导入 `src.data_ext`）。**冒烟只走合成面板与合成扩展面板**：凡是新增了只在正式路径上才会读到的本地文件（扩展面板、冻结模型等），除了冒烟还要先在真实数据上把全部开关静默干跑一遍（控制台静默、不落盘、不看绩效数字），再启动正式实验——阶段十三-A 的 `P13_F1` 首次启动就是这样在读扩展面板时崩溃的（`load_aux` 里 `assert_sealed` 少传 `sealed_from`，冒烟覆盖不到；崩溃发生在训练之前、没有写任何产物）。阶段十三-A2 新增横向对比入口 `compare_phase13a2.py`（只读六场的入库汇总与本地明细；`--gate-1` 如实告知 pytest 与 Ruff 的结论）；模拟盘入口 `run_paper_q1_guard.py` 另支持 `--replay-booked`（只读重放已入账的小时：不同步、零外网请求、不追加账本，用来重生成状态报告）。三场正式实验仍用 `run_phase9_indep_ai.py --config configs/indep_ai/p13a2_*.yaml`。
- **数据扩展底座（`data_ext`）**：独立数据工程线，环境与主仓库的数据构建相同（`uv sync --extra ingest`；不需要 torch）。全市场采集是长任务：永续 5 分钟 metrics 日度归档 587,152 个，4 路并发下本机约 7.0 小时（0 失败），必须在后台跑并靠 `scripts/data_ext/ingest.py` 的断点续传收尾；当月尾巴与资金费率全历史走 REST（约 41 分钟）。转换与质检统一不超过 4 线程；落盘根目录是主仓库的 `data_ext/`（不入库），海外源直连超时时走本机代理（`--proxy http://127.0.0.1:7897`，只经参数传入）。它不接入任何策略分支、不改写 `data/` 下的面板；在非规范检出路径的 worktree 里跑全量测试时，既有的 30 个「已入库汇总逐字节复现」用例会因快照里嵌着检出目录的绝对路径而失败（未改动的 `main` 同样如此），不是回归。

---

## 2. 仓库三层架构边界（共享底座 / 纯规则分支 / AI 分支）

| 层 | 位置 | 约定 |
| :--- | :--- | :--- |
| **锁定的共享底座** | `src/data/`（数据接入、面板、宏观日线）、`src/judge/`（币池、标签、切分、组合、账本、指标）、`configs/base.yaml`、`tests/test_anti_leakage.py` | 两个分支共用的数据与裁判口径。**一期验收后锁定，任何分支的迭代任务都禁止修改其逻辑**；如发现真实 Bug，必须先向研发团队说明原因并获批后再改 |
| **分支一 · 纯规则 CTA** | `src/cta/`、`configs/cta/`、`scripts/run_phase4_cta.py`、`scripts/compare_cta.py`、`reports/cta/` | 可按任务书迭代，但规则常数只能来自锁定配置，全部实验必须经共享底座输出统一口径的样本外指标。阶段五起含两种模式：离散突破 CTA 与连续预测 + 惰性缓冲带 CTA（`rules.mode`，默认 `discrete`，默认模式下 Stage 1 / Stage 2 结果逐字节不变）；阶段七新增默认关闭的大盘体制门控做空（`rules.short_btc_regime_gate`，关闭时阶段四 ~ 六已入库实验逐元素不变）；阶段八新增默认关闭的现货两项：币池只收当月有已验证现货匹配的成熟币（`universe.require_spot_match`）与入场要求信号柱现货主动买卖失衡同向（`rules.require_spot_delta_confirm`）——分支自己用轻量 Polars 读 `data/spot_panel/` 并做同名 / `1000*` / `1000000*` 乘数匹配，**不得导入 `src/carry/`**，关闭时阶段四 ~ 七已入库实验逐元素不变） |
| **分支二 · AI Meta-Labeling / 体制识别** | `src/meta_ai/`、`configs/meta_ai/`、`reports/meta_ai/`（预留） | 策略设计、标签定义与验收口径由研发团队拍板后再实现 |
| **支柱 B · 期现资金费率套利（阶段五新增，研发团队批准）** | `src/carry/`、`configs/carry/`、`configs/spot.yaml`、`scripts/build_spot.py`、`scripts/run_phase5_carry.py`、`reports/carry/`、`reports/health/spot_health/` | 独立模块：现货 1H 数据接入与面板构建（`data/spot_panel/`）+ Delta 中性期现套利单支柱引擎。只依赖共享底座，不得导入任何策略分支；规则常数只能来自锁定配置。阶段七新增默认 `last_close` 的停牌腿定价口径 `rules.suspended_perp_pricing`（关闭时阶段五已入库实验逐元素不变） |
| **支柱 C · OI 爆仓出清 / 拥挤反转（阶段六新增，研发团队批准）** | `src/oi_rev/`、`configs/oi_rev/`、`configs/metrics.yaml`、`scripts/build_metrics.py`、`scripts/run_phase6_oirev.py`、`reports/oi_rev/`、`reports/health/metrics_health/` | 独立模块：Binance Vision 永续 5 分钟 metrics 日度归档接入与 1H 面板（`data/metrics_panel/`）+ 月度 Top 20 币池的 4H 反转信号引擎（机制 A 做多爆仓出清、机制 B 做空拥挤过热）。只依赖共享底座，不得导入任何策略分支；规则常数只能来自锁定配置。阶段八新增两个默认关闭且互斥的可选模式：纯大盘择时（`rules.timing_mode: btc_eth_breadth`，默认 `per_coin`：币池内同步出清 ≥ 2 个时只向 BTC / ETH 发开仓指令）与现货承接过滤（`rules.require_spot_absorb`：机制 A 另要求触发柱 `spot_delta_ratio > 0`，读 `data/spot_panel/` 时同样不得导入 `src/carry/`） |
| **统一账户组合层（阶段五新增，研发团队批准）** | `src/portfolio/`、`configs/portfolio/`、`scripts/run_phase5_portfolio.py`、`scripts/run_phase6_tri_pillar.py`、`scripts/compare_phase5.py`、`scripts/compare_phase6.py`、`scripts/compare_phase7.py`、`scripts/run_phase8_p0_audit.py`、`scripts/compare_phase8.py`、`reports/portfolio/` | 顶层组合账本：在同一份现金与保证金池里逐小时联合回放各支柱（双支柱 / 三支柱），可调用 `src/cta/`、`src/carry/` 与 `src/oi_rev/`（经 AST 静态测试锁定）；横向对比只读已落盘的汇总，不重跑、不调参。阶段七新增默认 `account` 的 `s_vol_source`（`pillar` 时各方向性支柱按自身归因日收益定仓，关闭时阶段五 / 六已入库实验逐元素不变）；阶段八的组合层只在某条腿自己的现货开关打开时才把 `data.spot_panel_dir` 交给该腿（`spot_legs`），并新增 P0 深度体检（资金费结算顺序、事件聚类与逐次剔除重放、纯对照桥接、小时级回撤拆解，`src/portfolio/audit_p0.py`）与微观结构实验的预登记裁决（`src/portfolio/compare_p8.py`） |
| **独立 AI 线（阶段九新增，研发团队批准）** | `src/indep_ai/`、`configs/indep_ai/`、`scripts/run_phase9_indep_ai.py`、`scripts/run_phase9_sample_inventory.py`、`scripts/compare_phase9.py`、`scripts/compare_phase10.py`、`reports/indep_ai/`、`reports/portfolio/phase9_rule_2x2/`、`reports/indep_ai/phase10_ai_r15/` | 独立模块：月度成熟 Top-20 币池、4H 决策时钟、168h 因果窗口（6 通道序列 + 28 维表格特征）、24H 含资金费标签、12 折严格 Purged 滚动切分与样本盘点；六组锁定模型（B1 岭回归 / B2 LightGBM / B3 CatBoost + N1–N3 因果 TCN）共用同一套成本感知滞后死区 4H 交易映射与逐小时净仓位账本（5 档成本完整重放 + 6 相位日频敏感性）。只依赖共享底座，**不得导入或读取任何规则分支 / 组合层的代码、信号、成交或仓位产物**（AST 五分支隔离测试双向锁定）。全部常数只来自锁定配置，**每组正式实验只跑一次**，看到对照窗结果后不得调参、改阈值、换种子或追加实验。唯一的跨分支读取发生在横向对比模块 `compare_p9.py`：只读已入库的 `summary.json` 与配置快照，以及各场纯规则实验本地逐日净值 `outputs/<run_id>/daily_nav.csv` 的基准成本档（入库汇总里没有日收益序列与最差自然月），并逐场与入库汇总交叉核对；不重跑、不重算回测。阶段十 Round 1.5 在同一模块里新增 5 个**默认关闭**的开关：`window.label_mode`（`absolute` 原口径 / `cs_residual` 单时间戳横截面残差标签）与 `trading.signal_mode`（`raw` / `cs_demean`；阶段十二-A 新增默认关闭的 `cs_zscore`：同一决策时点的币池有效预测做横截面 Z-score，开仓 / 反手门槛 `entry_thresh: 1.0`、平仓门槛 `exit_thresh: 0.25`，全关时走阶段十一原代码路径）、`trading.weight_state_mode`（`target` / `mtm`）、`trading.net_exposure_cap`、`trading.portfolio_vol_target_ann`（含回看 / 最少天数 / 缩放上下限）；全关时走阶段九原代码路径（阶段九六场的汇总、快照与两张对比由当前代码逐字节复现）。映射开启后目标权重按「净敞口上限 → 组合波动缩放 → 总名义杠杆上限」执行。`run_phase9_indep_ai.py --reuse-preds <dir>` 复用某次运行目录里已校验的样本外预测并跳过训练：`data / universe / folds / window / model / seeds` 六段配置与源目录 `config_snapshot.yaml` 逐键一致、三个种子的预测文件（行数 / 时点 / 合约 / 折号 / 真实标签 / 有限性）完整才放行，否则报错退出，`summary.json` 登记 `reused_predictions_from`。阶段十的横向对比与阶段九的同住 `compare_p9.py`（任务书写的 `compare_p10.py` 与阶段九把本包模块集合精确锁死为九个的隔离测试冲突，工程侧折中并在此登记），入口 `scripts/compare_phase10.py`，除已入库汇总外只读纯规则两场的本地逐日净值；七场正式实验各只跑一次 |
| **双路归因（阶段十一新增，研发团队批准）** | `src/portfolio/audit_p11.py`、`scripts/run_phase11_rule_audit.py`、`configs/indep_ai/p11_ai_*.yaml`、`scripts/compare_phase11.py`、`reports/portfolio/phase11_t3_asvol_audit/`、`reports/indep_ai/phase11_dual_audit/` | 现役最优纯规则 `T3_ASVOL` 的 P0 深度审计（`src/portfolio/audit_p11.py`：5 档基准复现核对、OI 事件聚类与逐次剔除的完整统一账户重放——自身窗口与共用阶段八 `T3` 窗口、研究警戒参考、CTA / Carry 的利润来源；被屏蔽时段内仍有开仓或账务恒等式不成立即报错）与独立 AI 线的双路归因。独立 AI 线侧新增两个**默认关闭**的开关：`trading.funding_filter_24h_cap`（开仓决策时点之前 24h 的方向资金费负担达到阈值时空仓新开被拦截、反手降级为只平旧仓；只作开仓风控，不改训练标签，阈值在全部成本档上不变）与 `run.ensemble_groups`（`run.seeds` 分成互不重叠的几组，各组把原始预测等权平均后再送去均值与状态机，每组只有一条账本）；全关时走阶段十原代码路径。另有三个只读的命令行开关：`--read-only-diagnostics`（持仓段按历史资金费负担分桶的归因、TCN 逐折训练损失、资金费过滤的逐笔反事实对账）、`--flat-window-replay 起日/止日`（窗口内强制空仓的完整重放；**窗口只能来自命令行，严禁写进任何配置或策略规则**）与多源 `--reuse-preds DIR[,DIR...]`——都不改正式账本、不进入任何裁决与计分。对比仍住 `compare_p9.py`（入口 `scripts/compare_phase11.py`），只读入库汇总与纯规则实验的本地逐日净值；`A1` / `A3` 的重复是集成组，是与单模型种子分栏的类比评价；`R_B2` 新增 6 个种子的一场不单独计分。每场正式实验只跑一次 |
| **联合统一账户层（阶段十二-A 新增，研发团队批准）** | `src/joint/`、`configs/joint/`、`scripts/run_phase12a_quad.py`、`scripts/compare_phase12a.py`、`reports/joint/` | 仓库里**唯一**可以同时调用 `src/portfolio/`（规则三支柱的账户、引擎与编排）与 `src/indep_ai/`（交易状态机与预测复用校验）的顶层包：`T3_ASVOL` + `A3` 的四支柱统一账户逐小时联合回放（共享现金与保证金池、保守独立计费、`2.2 × Futures_Equity` 永续名义硬约束——超限只等比缩减 AI 当次新开 / 加仓、四腿归因、双冲击压力重放、Gate 3 判定）。只复用已落盘的样本外预测，不训练；`ai.enabled: false` 时与 `T3_ASVOL` 逐小时逐位一致（`Q0`）。五个既有分支与 `src/portfolio/` 都不得反向导入 `src/joint/`；AI 强制空仓窗口与 OI 事件屏蔽窗只来自命令行与已公布的审计汇总，不写进任何配置或规则。横向对比只读入库汇总与本地逐日净值 / 只读附录产物，不重跑、不调参；五场正式实验各只跑一次 |
| **数据适配器 + 实盘风控补丁 + 终极历史盲测（阶段十二-B 新增，研发团队批准）** | `src/joint/data_ext_adapter.py`、`src/joint/p12b_pipeline.py`、`src/joint/compare_p12b.py`、`scripts/build_p12b_ext_panels.py`、`scripts/run_phase12b_blind.py`、`scripts/compare_phase12b.py`、`configs/joint/p12b_*.yaml`、`configs/indep_ai/p12b_blind_*.yaml`、`reports/joint/p12b_*/`、`reports/joint/phase12b_blind_and_risk/`、`tests/test_phase12b_blind_and_risk.py` | **数据适配器**是全仓库**唯一**允许导入 `src.data_ext` 的模块（`tests/test_data_ext_isolation.py` 与 `tests/test_phase12a_quad_and_tcn.py` 按前缀匹配双向锁定）：只读、不改写 `data/`；剔除退市僵尸行只看每一行自己的 `volume > 0`（不得用 `symbol_lifecycle` 的事后信息做事前截断），资金费按每条结算自身的 `calc_time` 挂小时，同名复用断层（现货跨 >= 24 小时缺口后价格向上跳变 > 5 倍）在缺口之前改名为 `<BASE>_OLD`。**两个默认关闭的开关**（`margin_guard_mode: all_perp_deleverage`、`execution_delay_hours: 1`）全关时走阶段十二-A 原代码路径，已入库汇总逐字节复现。**盲测铁律**：全部常数来自事前登记 `configs/joint/p12b_blind_registry.yaml`（与 `p12b_pipeline.py` 的 SPEC 常数逐项核对）；预检只看币池人数与样本数、**不看任何盈亏**，产出的预检锁 `blind_window_lock.json` 已存在即拒绝覆盖（确需重做须研发团队确认后先移走旧锁）；预检之后登记、配置、审计或面板有任何一字节改动即报错；`B_A3` 的 9 个种子只训练一次，五个候选各只回放一次（已经跑过即拒绝），看到结果后**不得**调参、改阈值、换种子或追加实验；每场的汇总只描述，阶段判决只在 `compare_phase12b.py` 的横向对比报告里；单场汇总的抬头标「窗口性质：早期历史盲测窗」（冒烟不标）。阶段十二-B 的联合层实验不做双冲击压力重放与 Q0 零回归自检；AI 强制空仓窗口与 OI 事件屏蔽窗只来自命令行与已公布的审计汇总。`2026-12-01` 起的数据封存：除阶段十三-B 的只读前瞻模拟盘（`src/paper/`，仅限冻结冠军 `Q1_GUARD` 的只读前瞻推理与账本记录，见第 6 节）外，任何面板、审计与报告都不得读取，前向观测留待策略与风控定型之后 |
| **独立 AI 线特征、币池与风控升级（阶段十三-A 新增，研发团队批准）** | `src/indep_ai/`（在既有九个模块内加开关，模块集合不变）、`src/joint/data_ext_adapter.py`（开发面板导出）、`configs/indep_ai/p13a_*.yaml`、`scripts/build_p13a_dev_panels.py`、`scripts/run_phase9_indep_ai.py`、`scripts/compare_phase13a.py`、`reports/indep_ai/p13a_*/`、`reports/indep_ai/phase13a_ai_upgrade/`、`reports/joint/phase13a_dev_panels/`、`tests/test_phase13a_ai_upgrade.py` | 在同一模块里新增全部**默认关闭**的开关：训练 / 交易币池解耦（`universe.train_top_n: 50` 与 `universe.train_min_adv_usd`：拟合与验证段按成熟 Top-50 训练池铺样本，测试段只对 Top-20 交易池出预测与交易）、因果崩盘防线（`trading.crash_guard`：只用已闭合的 [t − 72h, t − 1h]，24h 收益 ≤ −25%、相对 72h 高点回撤 ≤ −35%、标记价对指数价偏离 ≥ 3% 任一触发即拦截该标的新开多、反手做多降级为只平空；空头开仓与已有多仓的退出不受影响，逐笔事件写 `crash_guard_events_<group>.csv`）、20 维扩展特征（`window.extended_features`：相对 BTC 4 维 + 同一决策时点横截面排名 6 维（参照池 `window.cs_rank_pool`，缺省 `train`）+ 溢价 / 基差 4 维 + 5m 微结构 6 维，只读 `data.aux_panel_dir` 的 [t − 168h, t − 1h]）、排序高斯标签（`window.label_mode: cs_rank_gauss`）与异构双树集成（`model.kind: lgbm_catboost_blend`，各沿用 B2 / B3 的锁定超参，预测在决策时点去均值后按 50% + 50% 合成），另有只读诊断 `diagnostics.feature_importance`。全关时走阶段十二原代码路径（阶段九 ~ 十二已入库的汇总、快照与黄金摘要由当前代码逐字节复现）。开发面板由 `build_p13a_dev_panels.py` 从 `data_ext/` 只读导出（面板 `2020-01-01 ~ 2026-05-31 23:00 UTC`，导出与读取都断言 `max(timestamp) < DEV_SEALED_FROM`，审计 `reports/joint/phase13a_dev_panels/adapter_audit.json` 入库）；四场正式实验（`P13_BASE` / `P13_F1` / `P13_F2` / `P13_F3`，21 折开发验证窗 2021-03 ~ 2026-05）各只跑一次、零调参，看到结果后不得调参、改阈值、换种子或追加实验。横向对比 `compare_phase13a.py` 只读入库汇总与本地明细（`T3_ASVOL` 的本地逐日净值、逐笔防线事件，读前都与入库汇总交叉核对），按规格书第 5 节的六项事前登记标准给出晋级判定（第 5 项的相关性只在四场与 `T3_ASVOL` 的重叠窗 2023-12 ~ 2026-05 上计算：开发验证窗的前半段没有任何已入库的 `T3_ASVOL` 逐日净值，同一套规则在早期历史盲测窗上的单跑 `B_T3` 是联合层产物，阶段十二-A 的隔离锁不允许 `src/indep_ai/` 引用联合层报告路径，所以不拿它充当早段参照），并核对 `P13_BASE` 对盲测窗 `B_A3` 的趋势（任务书的停止条件）；单场汇总只描述，汇总抬头自动标「窗口性质：历史研究对照窗」（窗口碰到 2023-12 ~ 2026-11），横向对比报告另注明它按第 6 节属于开发与内部验证池 |
| **独立 AI 线三点精准手术（阶段十三-A2 新增，研发团队批准）** | `src/indep_ai/`（在既有九个模块内加开关，模块集合不变）、`configs/indep_ai/p13a2_*.yaml`、`scripts/compare_phase13a2.py`、`reports/indep_ai/p13a2_*/`、`reports/indep_ai/phase13a2_precision_upgrade/`、`tests/test_phase13a2_precision_upgrade.py` | 在同一模块里新增全部**默认关闭**的开关：滑动训练窗（`folds.rolling_fit_months`）、训练池分层加权（`universe.train_tier_weights`：拟合与早停同权，`val_loss` 仍不加权、加权后的另记 `val_loss_weighted`）、扩展特征分组（`window.extended_feature_groups`），截面 Z-score 信号复用阶段十二-A 的 `trading.signal_mode: cs_zscore`；全关时走阶段十三原代码路径（阶段九 ~ 十三-A 已入库的汇总、快照与对比由当前代码逐字节复现，三份配置的冒烟黄金摘要锁定）。开发面板复用 `outputs/p13a_dev_panels/`；三场正式实验（`P13A2_S1` / `P13A2_S2` / `P13A2_S3`，21 折开发验证窗）各只跑一次、零调参，看到结果后不得调参、改阈值、换种子或追加实验。横向对比只读入库汇总与本地明细（`T3_ASVOL` 的本地逐日净值、各场逐笔防线事件 / 基准档账本 / 样本外预测，读前都与入库汇总交叉核对），按规格书第 4 节的七项事前登记标准给出晋级判定（唯一参照 `P13_BASE`；第 2 项的子时代夏普、第 5 项的绝对换手上限与第 6 项的重叠窗按对比报告第 11 节的口径），单场汇总只描述 |
| **只读前瞻模拟盘（阶段十三-B 新增，研发团队批准）** | `src/paper/`、`configs/paper/paper_q1_guard.yaml`、`scripts/run_paper_q1_guard.py`、`reports/paper/`、`tests/test_phase13b_paper_runner.py` | 顶层只读包（与 `src/joint/` 同级，可调用 `src/joint/`、`src/indep_ai/` 与三条规则腿的回测器；模块集合与导入白名单由 AST 测试锁定）：冻结冠军 `Q1_GUARD` 在实盘前瞻封存区（`2026-12-01` 起）上的只读前瞻推理与账本记录，是封存区当前**唯一**的读取者（第 6.1 节）。100% 只读：零私钥、零签名、零下单、零进程派生（AST 与正则双向锁定；只允许标准库 `urllib` 直连 Binance 公共行情接口白名单），策略与 AI 线常数全部来自 `configs/joint/p12b_quad_q1_guard.yaml`（运行器不改其中任何一项）；AI 权重冻结在 `<= 2026-11-30 23:00 UTC` 训练完成的那一份（`--freeze-models` 只做一次，`outputs/paper_q1_guard/frozen_models/` 带清单），之后永不重训、不做早停。Taker / Maker 双影子账本、哈希链账本 `outputs/paper_q1_guard/ledger.jsonl`（逐小时追加，改写即校验失败），入库的 `reports/paper/q1_guard_status.md` 与 `q1_guard_catchup_summary.json`；预热行情只读 `data_ext/`（经联合层只读适配器，只读到前瞻起点前一小时），本机代理只经命令行 `--proxy` 传入；支持 `--smoke-test`（合成行情、零外网请求、不写 `reports/`）；`--replay-booked` 只读重放已入账的小时（不同步、零外网请求、不追加账本，用来重生成状态报告）；未平仓 AI 持仓的 `last_price` 是窗口期末最新有效收盘价（缺失才回退到最后一次成交价；纯展示，不改账本 / 盯市 / 权益） |
| **数据扩展底座（`data_ext`，独立数据工程线）** | `src/data_ext/`、`scripts/data_ext/`、`configs/data_ext.yaml`、`reports/data_ext/`、`tests/test_data_ext_*.py` | 独立模块：用 Binance Vision 归档与官方 REST 补齐全市场（含已下架 / 改名）的 USDT 永续与现货 1H 成交 K 线、标记价格 / 溢价指数 / 指数价格 1H K 线、原始资金费率结算表（逐笔结算时刻与实际结算费率）与永续 5 分钟 metrics，落盘到主仓库 `data_ext/binance/<dataset>/`（不入库）。不改写 `data/` 下任何面板、不改锁定区，只依赖共享底座，不导入也不被任何策略分支或组合层导入（AST 隔离测试双向锁定；阶段十二-B 起唯一的例外是联合层的只读适配器 `src/joint/data_ext_adapter.py`）；只读入口 `src/data_ext/reader.py`。同一数据源并发 ≤ 4、转换线程 ≤ 4，数据盘剩余低于 100 GB 或 20% 自动暂停下载；报告里每个数据集的状态只取六选一，**接口可访问不得写成已完整下载**；Binance 会事后重写历史归档，`ingest.py` 每次都报出「本地下载之后又被重写」的归档数且默认不换版本，`--refresh-updated` 才换成桶里的新版本（会改变历史取值，须研发团队确认）；策略分支要用这批数据，须先经研发团队决定并入共享底座 |
| **归档区（只读）** | `archive/route_a_xs/` | 只留路线 A 的完整日志、旧规格书与任务书、两份最终对比矩阵。不得在此新增或改写文件来“复活”路线 A，回看代码请用 Tag `archive/route-a-final` |

- **双分支对照铁律**：两个分支必须共用同一份数据面板（`configs/base.yaml`）、同一套锁定裁判口径（`src/judge/` 的指标定义、成本压力测试与 Purged 切分）与同一个样本外窗口做对照；**AI 分支必须在同一成本档、同一窗口上显著跑赢纯规则分支，才允许胜出**，否则以纯规则分支为准。禁止给某一个分支单独更换数据口径、成本假设或评估窗口。
- **分支隔离**：`src/cta/`、`src/carry/`、`src/meta_ai/`、`src/oi_rev/`、`src/indep_ai/` 五个策略分支都只能依赖共享底座，彼此不得互相导入；只有 `src/portfolio/` 可以调用 `src/cta/`、`src/carry/` 与 `src/oi_rev/`（`src/portfolio/` 不得导入 `src/meta_ai/` 与 `src/indep_ai/`）。阶段十二-A 起只有 `src/joint/` 可以同时调用 `src/portfolio/` 与 `src/indep_ai/`；五个分支与 `src/portfolio/` 都不得反向导入 `src/joint/`（`tests/test_phase12a_quad_and_tcn.py` 的 AST 测试双向锁定，`tests/test_phase9_indep_ai.py` 的 `FIVE_BRANCH_RULES` 保持原样）。阶段十二-B 起 `src.data_ext` 只允许被 `src/joint/data_ext_adapter.py` 一个模块导入（`src/joint/` 的其余模块同样不得导入）；策略分支要用 `data_ext` 的数据，须先经研发团队决定并入共享底座。任一分支的配置（含数据底座配置 `configs/spot.yaml`、`configs/metrics.yaml`）里不得出现 `macro` 段或任何改写数据口径的键。
- **裁判层与数据层防泄露闸门不随分支降级**：共享底座的任何改动都要过 `tests/test_anti_leakage.py`，各分支另在自己的测试文件里对信号与撮合链路做扰动测试。
- **窗口标注（阶段八 P0-05）**：样本外窗口 2023-12-01 ~ 2026-11-30 已被阶段四 ~ 七反复检视，自阶段八起在全部报告、对比与进度记录里标注为**「历史研究对照窗」**——该窗口上的任何新实验（含默认关闭的新开关）都只是研究对照，不视为未见样本外的证据；假说的最终裁决须留待 2026-12 之后的新增前向数据。在该窗口上得出的「继续验证」只表示值得进入前向验证，不等于通过验收。单场汇总的 Markdown 抬头自阶段八起自动注明：`run_id` 的阶段号 ≥ 8（形如 `p8_*`、`p9_*` …；阶段九起 `phase9_*` 这类固定目录名同样取阶段号）且样本外窗口碰到这段区间的正式运行，在「面板读取 / 样本外窗口」一行之后多出「窗口性质」一行（`research_window_note`，各分支与组合层的报告模块各有一份同口径的实现；冒烟不标，汇总 JSON 与任何计算不变）。阶段十二-B 的盲测窗（主计分窗 `2021-02-01 ~ 2022-10-31`，回放到 `2022-11-30`，最后一段只供 FTX 补充观察）不在这段区间里，单场汇总的抬头由编排层写入 `window_kind`，标「窗口性质：早期历史盲测窗」并注明「单场的 Gate 3 只是描述，判决只在横向对比报告里」；主计分窗里的 OI_Rev 币池在 `2021-02 ~ 2021-12` 只有 BTC 一个成员（Binance 的永续 metrics 归档在 `2021-12` 之前只有 `BTCUSDT`），汇报这一段时必须同时说明。

---

## 3. 量化开发五条硬性铁律（违反即视为严重 Bug）

1. **严禁全局预处理与后向填充**
   - 禁止对全历史数据集调用 `fit_transform`、全局 `mean/std` 或 `bfill`（后向填充）。
   - 所有跨时间拟合的统计量（模型权重、归一化参数等）必须在每个 Walk-Forward 训练窗口内部独立拟合；横截面标准化（Winsorize / Rank-ZScore）必须在单一时间戳 $t$ 内部独立计算。
2. **强制“信号—成交”时间错位**
   - $t$ 时刻 K 线收盘计算出的特征与预测分数，**绝不允许**用 $t$ 时刻收盘价成交。
   - 建仓价必须严格使用 $t+1$ 时刻的开盘价（或更保守的 $t+1$ 第一根 1H VWAP）。
3. **动态币池防幸存者偏差**
   - 严禁写死“当前市值前 N 的币种”列表去回测过去 3–4 年。
   - 每个调仓截面 $t$（或每个月初）必须仅基于 $t$ 时刻及之前过去 30 天的成交额、上市天数与缺线情况动态筛选可交易池。
4. **防泄露扰动测试先行（Anti-Leakage Gate）**
   - 每新增或修改任何特征计算逻辑，必须通过 `tests/test_anti_leakage.py`：随机篡改 $t+1$ 及之后的全部价格、成交量与资金费率，断言 $t$ 时刻生成的结果与未篡改前**逐元素完全一致（误差为 0）**；标签与账本按“标签区间右端早于截断时刻”的行比对。
5. **诚实扣费与资金费率入账**
   - 任何回测报告必须同时核算：标的收益率、8H 资金费率净收支、以及基于价格漂移权重（$w^{\text{drift}}$）计算的双边手续费与滑点（基准单边 0.08%，压力测试 0.05% / 0.10% / 0.15%）。

---

## 4. 代码工程与可复现规范

- 所有核心逻辑写在 `src/` 下的 `.py` 模块中，脚本入口放在 `scripts/`，超参和路径统一通过 `configs/` 驱动（共享数据底座 `configs/base.yaml`，各分支 `configs/<branch>/*.yaml`），禁止在代码中硬编码绝对路径或密钥。
- 每次实验运行后，将逐期账本、样本外预测、持仓明细等全部明细输出到 `outputs/<run_id>/`（不入库）。
- **运行汇总随代码入库**：每次实验运行的汇总（`summary.md`、`summary.json`、`config_snapshot.yaml`）同时写入 `reports/<branch>/<run_id>/`，与代码一起提交、推送；数据面板有变动时，面板与宏观数据的体检汇总（`reports/health/panel_health/`、`reports/health/macro_health/` 下的 `*.md` / `*.json`）同样入库。`reports/` 下**只放汇总文件**，大体积产物一律留在 `outputs/`。
- **预登记实验只跑一次**：常数由规格书事前锁定的受控实验（阶段八起）严格按任务书顺序、每组只运行一次；看到对照窗结果之后不得调参、改阈值、换种子或追加实验。工程改动若会改变已跑实验的数值，必须先向研发团队说明并获批；对口径有疑问时按「口径说明，请研发团队确认」如实列出，不得自行取舍。
- 底层历史数据依赖外部已打补丁的 `kline_data` 库（通过 `BinanceVisionDownloader` 拉取），本仓库只读取本地 Parquet，不重复造下载轮子。

---

## 5. 收工前 Git 提交与推送规范（强制执行）

**每次完成一个子任务、里程碑或结束本轮开发收工前，必须严格执行以下步骤将项目提交到已绑定的 GitHub 仓库：**

1. **检查 `.gitignore` 防误传大文件与敏感信息**
   - 确认 `data/`、`outputs/`、`logs/`、`*.parquet`、`*.csv`、`*.pkl`、`*.pt`、`*.h5`、`.env`、`.venv/`、`__pycache__/` 等均已被忽略；**严禁将任何原始行情数据、模型大文件或 API 密钥提交到 Git**。
   - 确认 `reports/` 与 `archive/` 下只有汇总与文档文件（`summary.md` / `summary.json` / `config_snapshot.yaml` / `comparison.md` / `comparison.json` / `sample_inventory.md` / `sample_inventory.json` / `panel_health.*` / `macro_health.*` / `*.md`），没有明细或大文件。
2. **运行全量测试并确认通过**
   - 执行 `pytest -q`（必须包含 `tests/test_anti_leakage.py`），确保所有测试通过；若存在未解决的失败项，不得直接宣称完成，需先修复或在 `PROGRESS.md` 中明确标注阻塞原因。
3. **更新进度日志与运行汇总**
   - 在根目录 `PROGRESS.md` 追加本次收工记录（完成模块、测试结果、关键样本外指标及下一步待办）。
   - 本轮若有实验运行，确认其汇总已在 `reports/<branch>/<run_id>/` 下，并随本次提交一并推送（规则见第 4 节）。
4. **规范提交并推送至 GitHub**
   - 检查 `git status` 和 `git diff --stat`，确认无临时垃圾文件。
   - 使用清晰的 Conventional Commits 格式提交（如 `feat(cta): add the phase-4 top-10 trend-following CTA rule baseline`、`chore(repo): archive route A and restructure for phase 4 dual-branch`）。
   - 执行 `git push`（若为首次推送空仓库，执行 `git push -u origin main`）；如因网络或远端未绑定导致推送失败，必须在本地完成 `git commit` 并在最终汇报中明确提示用户手动推送。
   - 归档 Tag `archive/route-a-final` 是路线 A 的永久回溯点，**不得删除、移动或改写**。

## 6. 防泄露与样本外纪律：Phase 13+ 数据集划分与盲测封存红线（自 Phase 13 起永久生效）

来源：`docs/PHASE13_AGENTS_PATCH.md`（2026-12-14 并入）。补丁原文要求写入「防泄露与样本外纪律」章节，而本文件此前没有这一章，
工程侧把它立为本节并照录条款；第 2 节阶段十二-B 一行里「`2026-12-01` 起的数据封存」的旧表述已按第 6.1 节的只读前瞻例外调和。

### 6.1 三段式永久边界（UTC）

| 分区 | 区间（UTC） | 允许 | 禁止 |
| :--- | :--- | :--- | :--- |
| **开发与内部验证池（Dev / Validation Pool）** | `2020-01-01 00:00 ~ 2026-05-31 23:00` | 所有新模型、新特征、新目标函数、新风控规则的特征工程、滚动训练（`fit` + `24h Purge` + `30d val`）、消融对比与候选筛选**只能在此区间内完成** | 读取区间之外的任何数据 |
| **封存盲测集（Locked Blind Holdout）** | `2026-06-01 00:00 ~ 2026-11-30 23:00`（半年完整样本外，后续随时间推进可扩展） | 仅在模型架构、特征集、超参数与交易规则**经主研与用户书面冻结之后**解封：只允许一次性单程跑完，无论成败计入永久审计档案 | 冻结之前，**任何代码读取、统计、调参、早停或挑选候选** |
| **实盘前瞻封存区（Forward Paper / Live Seal）** | `2026-12-01 00:00` 起 | 仅允许已冻结冠军策略以只读前瞻模式运行模拟盘或实盘，并留存不可篡改的时间戳日志；当前唯一的读取者是阶段十三-B 的 `src/paper/`（只读前瞻推理与账本记录，AI 权重冻结在 `<= 2026-11-30 23:00 UTC` 训练完成的那一份） | 永久禁止用于任何离线训练、早停或参数寻优 |

常量定义在 `src/config.py`：`DEV_SEALED_FROM = 2026-06-01T00:00:00+00:00`、`FORWARD_SEALED_FROM = 2026-12-01T00:00:00+00:00`；
`src/joint/data_ext_adapter.py` 里阶段十二-B 的 `SEALED_FROM` 与后者相等（测试锁定）。

### 6.2 旧研究对照窗的定位

原 `2023-12-01 ~ 2026-11-30`（P0-05 三年窗）与 `2021-02-01 ~ 2022-10-31`（Phase 12-B 早期历史窗）已被历史阶段检视，仅作历史回归校验与
对照基线，不再作为新模型的盲测验收窗。阶段十三-A 的 `2021-03-01 ~ 2026-05-31` 开发验证窗（21 个等长 3 月折）同属开发与内部验证池：
在它上面得出的任何结论都只是开发期对照，不是未见样本外的证据。

### 6.3 代码级防误触断言

- Phase 13+ 所有新研究脚本与适配器必须在数据入口**显式传入** `sealed_from = DEV_SEALED_FROM`，并对导出面板与读取 DataFrame 断言
  `max(timestamp) < sealed_from`；违反时直接 `raise ValueError`（阶段十三-A：`build_p13a_dev_panels(...)` 的导出面板、独立 AI 线配置的
  `data.sealed_from` 入口断言；测试在 `tests/test_phase13a_ai_upgrade.py`）。
- 只有带显式 `--unseal-blind-holdout` 且附带事前登记配置文件（registry）的正式盲测入口，才允许在未来 Phase 14 解封
  `2026-06-01 ~ 2026-11-30`；本仓库目前**不存在**这样的入口，本阶段也不得新增。
