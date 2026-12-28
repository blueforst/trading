# PROGRESS.md — 研发进度日志

> 每次完成子任务 / 里程碑 / 收工前追加记录（按时间倒序）：完成模块、测试结果、关键样本外指标、下一步待办。
> 裁判层（`src/judge/`、`tests/test_anti_leakage.py`）在一期验收后锁定，两个分支的迭代都不得修改。路线 A 的完整历史
> （阶段一 ~ 阶段三 v2）已移到 `archive/route_a_xs/PROGRESS_ROUTE_A.md`；本文件只保留路线 A 的归档结论与路线 B2 的进度。

## 0. 路线 A 归档结论速查

路线 A（24H 山寨币横截面多空）经 11 场受控实验证实存在结构性天花板，**2026-12-11 正式关闭**。全部代码、配置、测试与历史报告
保存在带注释的 Git Tag **`archive/route-a-final`**（指向仓库整理前的基线提交 `dcc9926`）：`git checkout archive/route-a-final` 或
`git show archive/route-a-final:<路径>` 即可回看；主干不留任何路线 A 代码，只在 `archive/route_a_xs/` 保留完整日志、旧规格书与两份最终对比。

| 阶段 | 实验（场次） | 最优净夏普（两个调仓相位） | 对应最大回撤 | 判定 |
| :--- | :--- | --- | --- | :--- |
| 阶段一 真实数据滚动基线 | `phase1_baseline_v1`（1） | -0.87 / -0.33 | -81.4% / -69.3% | Gate 2 通过；**Gate 3 未通过**，不进入阶段二 |
| 阶段一 v2 受控消融 | Exp A ~ E（5） | 最优 Exp E：0.36 / 0.41 | -47.3% / -49.6% | **Gate 2 / Gate 3 均未通过** |
| 阶段三 Crypto-STF | P3-Run1 / Run2（2） | P3-Run2：-0.34 / 0.08 | -57.7% / -46.0% | **Gate 2 / Gate 3 均未通过**；净值不如 Exp E |
| 阶段三 v2 | P3.5-Run1 / Run2 / Run3（3） | P3.5-Run1：-0.20 / 0.11 | -53.2% / -43.6% | **Gate 2 / Gate 3 均未通过**；Run1 好于 P3-Run1 但仍不如 Exp E，Run2 / Run3 更差 |

净夏普与最大回撤都是扣真实资金费率与单边 0.08% 成本后的样本外值（2023-12 ~ 2026-11），数字取自归档的两份对比矩阵。

## 1. 环境与运行命令

- 运行环境：Windows 原生，Python 3.12（由 `uv` 管理，见 `.python-version`），虚拟环境 `.venv/`（不入库）。纯规则 CTA 只用 CPU，单场约 50 秒；Stage 2 的 AI 分支训练约 25 秒 + 回放约 50 秒（同样只用 CPU）；阶段五五场单场约 1 ~ 5 分钟；阶段六四场单场约 0.5 ~ 2.5 分钟；阶段七五场单场约 1 ~ 3 分钟；阶段八六场单场约 1 ~ 5 分钟，P0 体检约 5 分钟；阶段九样本盘点约 11 秒，六组 AI 模型单场约 1.5 分钟 ~ 2.2 小时（B1 ~ B3 在 CPU 上 1.5 ~ 2 分钟，三档因果 TCN 在本地 RTX 3060 6GB 上约 1.4 / 1.4 / 2.2 小时），Part A 的 T3_ASVOL 约 3 分钟；阶段十的 M_B1 / M_B2 / M_B3 / R_B2 / R_B3 约 1.3 ~ 1.8 分钟，复用预测的 M_N2 约 1.2 分钟，R_N2 约 91 分钟；阶段十一的 `T3_ASVOL` 审计约 3 分钟，`R_B2` 新增 6 个种子约 2.7 分钟，`A0` ~ `A3` 与 `R_N2` 的只读附录重放各约 1.3 分钟，`R_N3`（约 29.9 万参数的残差标签因果 TCN）在本地 RTX 3060 上约 2.6 小时；阶段十二-A 的 `Q0` 约 176 秒，`Q1` 约 6.5 分钟，`Q2` 约 6.7 分钟，零重训的 `N2_F` / `N2_ZF` 各约 86 ~ 127 秒，横向对比约 1 分钟（全部只用 CPU）；阶段十二-B 的适配器导出约 3.4 分钟，旧窗联合层单场（5 档成本 × 3 个集成组、不做压力重放）约 2.6 ~ 4.7 分钟，盲测预检不到 1 分钟、`B_A3` 的 9 个种子（LightGBM，8 折）约 1.7 分钟、五个候选回放合计约 4.7 分钟，横向对比约 20 秒。
- 阶段十八（2026-12-18 ~ 19）：P0 的执行敞口审计约 251 秒（十二场入库运行的本地基准档明细，四组固定预测 × 三条路径带敞口追踪重放）；五场降频复用回放各约 148 ~ 156 秒；六场新训练（21 折 × 9 种子，RTX 3060 顺序执行，torch 显存峰值 130 MB）`M2-seq` 约 28 分钟、`H24` 约 26 分钟、`H48` 约 22 分钟、`H72` 约 21 分钟、`B-shuffle` 约 22 分钟、`T256` 约 2 小时 11 分钟（标准小批量路径，每轮更新步数中位数是时间块路径的 8 倍）；横向对比约 62 秒（本地基准档账本 / 成交明细 / 组级预测 + 12 个对照的配对 Bootstrap）；全量测试约 1637 项（1637 passed），约 25 分钟。
- 阶段十九（2026-12-19 ~ 20）：P0 的保守订单复核历史审计约 384 秒（15 场入库运行的组级预测在旧路径 / 保守路径上各重放一次，45 条账本对账）；P1-A 三场成本感知修正版（21 折 × 9 种子，RTX 3060 顺序执行）`p19_a1_c1_fix` 约 147 分钟、`p19_a2_c2_gross_fix` 约 141 分钟、`p19_a3_c2_fix` 约 141 分钟；P1-B 三场纯监督 + 截面损失 `p19_b1_vol` 约 30 分钟、`p19_b2_ic` 约 41 分钟、`p19_b3_both` 约 40 分钟；P0 回测器上的冻结预测重放（11 场 + 3 份并行选轮预测，5 档成本 + 6 相位）约 898 秒；横向对比约 1 分钟（18 个对照的配对 Bootstrap，其中 4 个并行选轮对照只描述）；全量测试约 1,705 项（1,704 passed, 1 failed——失败的 1 项是 linked worktree 的既有环境限制，见收工记录），约 30 分钟。
- 阶段二十（2026-12-20 ~ 21）：Stage 1 五场零训练回放（`--reuse-preds outputs/p19_a3_c2_fix`）各约 189 ~ 205 秒；Stage 2 三场训练（21 折 × 9 种子，RTX 3060 顺序执行，训练内回放带订单复核，torch 显存峰值 112 MB）`p20_t1_c2_f03` 约 173 分钟、`p20_t2_c2_f06` 约 225 分钟、`p20_t3_c2_f10` 约 159 分钟；三场 `db06` 交叉重放各约 137 ~ 143 秒；横向对比约 76 秒（27 个对照的配对 Bootstrap + 12 场基准档明细的读前核对）；全量测试约 1,802 项（1802 passed），约 28 分钟。
- DSR 历史体检（2026-12-21）：只读审计 `scripts/audit_dsr_history.py` 约 4 秒（62 场开发窗入库运行的配置快照与基准档日收益，186 条账本级序列；Phase 9 ~ 12 的 23 场旧汇总一个字节都不打开）；全量测试约 1,829 项（1,829 passed），约 28 分钟。
- 阶段二十二-FIX（2026-12-23，纯工程加固）：日常档 `uv run pytest -m "not slow and not historical" -n 3 --dist loadgroup -q` 1549 passed，62.11 秒；GPU 用例链（21 个测试文件，`-n 1`）701 passed 约 17 分 51 秒；Gate 1 档 `-m "not historical" -n 3 --dist loadgroup` 2127 passed 17 分 19 秒（6 个 worker 约 18 分 14 秒）；全量档2127 passed, 53 skipped，约 17 分 20 秒；只读重量 78 个已落盘格（修复后的引擎、不落盘）约 32 分钟（3 个进程）；`ingest_batch2.py --check-raw` 约 12 秒；禁用第三方插件自动加载的日常档（串行）1549 passed，136.34 秒。
- 阶段二十二-FIX 返工（2026-12-23，GLM 复验 11 项四批）：日常档 1703 passed，58.58 秒；Gate 1 档（候选提交 `e553554` 上的测试记录）2329 passed，1342.81 秒（22 分 23 秒）；全量档 2329 passed, 53 skipped，1340.05 秒（22 分 20 秒）；slow 非 historical 子集 154 passed，372.20 秒；Linux（WSL2 Ubuntu-26.04，没有 torch）串行 302 passed / 5 skipped 56.69 秒、并行 302 passed / 5 skipped 33.98 秒（批 1 ~ 4 触及的 19 个测试文件）；78 格只读观测重放三片并行约 21 分钟（逐格合计 3,745 秒）；合并约 3 秒。
- 阶段二十二-FIX 返工复验（2026-12-24，阻断项 A ~ E + 测试精简；采样脚本口径，pytest 进程 BelowNormal 优先级，命令行日常档约 67 秒）：日常档 1744 passed，96.44 秒（冷启动 108.02 秒；基线 1703 条 87.89 秒、同一时段重测 100.05 秒）；Gate 1 档（候选提交 `2361867` 上的测试记录）2379 passed，1152.42 秒（19 分 12 秒；基线 1350.83 秒）；全量档 2379 passed, 53 skipped，1185.55 秒（19 分 45 秒；53 个 skipped 都是依赖纯规则参照的 `historical` 复现用例，不计入 passed）；Linux（WSL2 Ubuntu-26.04，没有 torch）本轮触及的 13 个测试文件的日常子集 串行 220 passed / 5 skipped 44.19 秒、并行 220 passed / 5 skipped 18.09 秒。
- 阶段二十二-FIX 第三轮独立验收与收尾（2026-12-24；研发团队判定「部分通过，暂缓合并」；记录 `docs/PHASE22FIX_REWORK3_RECORD.md`；代码提交 `c71d991` + `618b883`）：五个反例（A1 清理删掉唯一完整的副本、A2 同大小损坏后清理照删、A3 恢复挑了键对不上的副本、B1 不完整的正式目录照常可读、B2 发布被拒却退出码 0）在基线 `603b808` 上重现并逐项修复——发布日志格式 2 的内容与业务覆盖证据、可信原始页当独立登记册、每源发布锁、清理 / 恢复在正式版本未经核验时一律不动、默认拒绝读取不完整的正式目录、采集四个判断分列 + 发布被拒退出码 1、新增只读 `--check-publication`；`T3_GUARD` 对照与测试共用元数据核验；受限副本探针 + 审计钩子找出日常档 25 条、Gate 1 档的慢用例 14 条，共 39 条读登记到 `2026-11-30` 的入库产物的用例（配置行黄金样本 / 合成输入 / 历史档三类处置，22 个真实归档复现用例 53 个 ID 在本机 skip）；Gate 测试记录 v4（内嵌脱敏 JUnit XML、全量交叉对账、必测范围通配式）。计时勘误：返工复验日常档 3 次的中位数是 96.44 秒（不是 96.59）。实测（命令行 Normal 优先级）：日常档 1770 passed 85.87 秒；Gate 1 档（正式记录 `outputs/_gate1/p22fix_rework3.json` + `.junit.xml`，格式 v4；提交 `618b883`、干净检出）2371 passed、0 skip，pytest 1,197.23 秒（19 分 57 秒）；全量档（计划任务无窗口）2371 passed, 107 skipped，1,181.04 秒（19 分 41 秒）——107 个 skipped 全部是按封存红线不读取的历史档用例（54 个是本轮加守卫的真实归档复现，53 个是既有的纯规则参照复现），不计入 passed；Linux 无 torch 子集 552 passed / 5 skipped。零新模型训练、零重跑格、零调参、原盘零写入；仍不合并 `main`，等待研发团队复验与裁定。
- 外部数据依赖：已打补丁的 [`kline_data`](https://github.com/blueforst/kline_data)（`BinanceVisionDownloader`），作为可选依赖 `ingest` 安装，仅在 `src/data/ingest.py` 中惰性导入；宏观日线拉取用可选依赖 `macro`（yfinance）。

```bash
# 安装依赖 / 构建面板（只跑回测用 uv sync 即可；见 README.md 的完整命令与每场实验入口）
uv sync --extra ingest --extra macro
uv run --extra ingest python scripts/build_panel.py --ingest
uv run python scripts/run_phase4_cta.py --smoke-test

# 测试三层口径（阶段二十二-FIX 固化；并行只用 --dist loadgroup，实测耗时见 reports/engineering/phase22_fix_verification.md）
uv run pytest -m "not slow and not historical" -n 3 --dist loadgroup -q      # 日常迭代快跑（内存合成小样本）
uv run pytest -m "not historical" -n 3 --dist loadgroup -q                   # 常规收工 Gate 1（必含 tests/test_anti_leakage.py）
uv run pytest -n 3 --dist loadgroup -q                                        # 改核心共享模块 / 合并主干 / 启封盲测前：全量（含 historical）

# 横向对比只读入库汇总与本地明细，不重跑、不调参（每场正式实验的完整运行命令见 docs/PROGRESS_ARCHIVE_P4_P12B.md 附录）
uv run python scripts/compare_phase14_g2.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"
uv run python scripts/compare_phase15b.py --gate-1 passed --gate-1-note "<同上>"
uv run python scripts/compare_phase16.py --gate-1 passed --gate-1-note "<同上>"
uv run python scripts/compare_phase17.py --gate-1 passed --gate-1-note "<同上>"
uv run python scripts/audit_phase18_exposure.py --gate-1 passed --gate-1-note "<同上>"   # 阶段十八 P0：执行敞口审计（约 251 秒）
uv run python scripts/compare_phase18.py --gate-1 passed --gate-1-note "<同上>"          # 阶段十八 P1：横向对比（约 62 秒）
uv run python scripts/replay_phase19_p0.py            # 阶段十九：P1-A / P1-B 冻结预测在 P0 回测器上的 5 档成本 + 6 相位重放（约 15 分钟，只读组级预测）
uv run python scripts/run_phase19_p2.py                # 阶段十九 P2：冻结 p18_or_c0_seq 预测上的 24H 增量价值拒单模型（CPU，51 次岭回归拟合）
uv run python scripts/compare_phase19.py --gate-1 passed --gate-1-note "<同上>"          # 阶段十九：横向对比（约 1 分钟）
uv run python scripts/compare_phase20.py --gate-1 passed --gate-1-note "<同上>"          # 阶段二十：横向对比（约 76 秒）
uv run python scripts/audit_dsr_history.py                                             # DSR 历史体检：Phase 9 ~ 22 只读统计审计（约 4 秒，只读）
uv run python scripts/data_ext/ingest_batch2.py --smoke-test                          # 阶段二十二-A：Batch 2 四类免费源的离线冒烟（零外网，只写当前目录的 outputs/_p22a_smoke/）
uv run python scripts/data_ext/ingest_batch2.py --sources coinbase defillama deribit --proxy http://127.0.0.1:7897   # 三个 REST 源（约 205 秒；断点续传，已了结的采集单元不再请求）
uv run python scripts/data_ext/ingest_batch2.py --sources premium                     # Binance 溢价指数月度归档 17,502 个（直连，约 95 分钟，后台跑）
uv run python scripts/data_ext/audit_batch2.py --gate-1 passed --gate-1-note "<同上>" # 阶段二十二-A：Batch 2 只读开发窗审计（约 40 秒，只读）
uv run python scripts/diagnose_phase22_divergence.py --smoke-test                       # 阶段二十二 P0-A：预测分歧诊断的离线冒烟（零外网，只写 outputs/_p22_smoke/）
uv run python scripts/diagnose_phase22_divergence.py                                    # 阶段二十二 P0-A：只读分歧诊断（约 10 分钟）
uv run python scripts/run_phase22_cells.py --list                                        # 阶段二十二：列出 78 个格与落盘状态（已落盘的格跳过）
uv run python scripts/run_phase22_cells.py [--cells a,b,c | --path A|B|C|D | --constrained]   # 阶段二十二 P0-B / P0-C：落盘格（只跑一次；可按互不重叠的子集分进程）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p22_r1_six.yaml --workers 3                # 阶段二十二 P1：六时点交易项训练（只跑一次，墙钟约 4.3 小时）
uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p22_r2_six.yaml --reuse-preds outputs/p22_r1_six --reuse-alt   # 阶段二十二 P1：并行选轮的 db03 评估（零重训，约 3 分钟）
uv run python scripts/compare_phase22.py --record-tests outputs/_gate1/p22_fix.json -- -n 3 --dist loadgroup -m "not historical" -q   # 阶段二十二-FIX：在当前干净检出上跑 Gate 1 档测试与 Ruff、写测试记录（不渲染报告）
uv run python scripts/compare_phase22.py --gate-1 passed --test-record outputs/_gate1/p22_fix.json   # 阶段二十二：横向对比（约 4 分钟，只读；Gate 1 = passed 只能来自测试记录）
uv run python scripts/data_ext/ingest_batch2.py --check-raw                        # 阶段二十二-FIX：Batch 2 原始文件只读核对（存在 / 大小 / SHA-256，约 12 秒）
uv run python scripts/audit_phase22_execution_watch.py --shard K/3 --out outputs/_p22fix_watch/shardK.json   # 阶段二十二-FIX 返工 08：78 格只读重放（观测打开；三片并行 K = 0 / 1 / 2，约 21 分钟，不落盘）
uv run python scripts/audit_phase22_execution_watch.py --merge outputs/_p22fix_watch/shard*.json              # 合并三片：写 reports/engineering/phase22_fix_execution_watch.{md,json} 与 docs/PHASE22FIX_ERRATA_01.md（由数据生成）
```

- 产物位置：全部明细在 `outputs/<run_id>/`（不入库）；**运行汇总**在 `reports/cta/<run_id>/`（纯规则分支）、`reports/meta_ai/<run_id>/`（AI 分支）、`reports/carry/<run_id>/`（期现套利）、`reports/oi_rev/<run_id>/`（OI 反转单支柱）与 `reports/portfolio/<run_id>/`（统一账户组合）与 `reports/indep_ai/<run_id>/`（独立 AI 线，阶段九 ~ 阶段十一），随代码入库；横向对比在 `reports/cta/phase4_cta_baseline/`（Stage 1）、`reports/cta/phase4_stage2_dual_branch/`（Stage 2）、`reports/portfolio/phase5_dual_pillar/`（阶段五）、`reports/portfolio/phase6_tri_pillar/`（阶段六）与 `reports/portfolio/phase7_risk_parity/`（阶段七）、`reports/portfolio/phase8_p0_audit/`（阶段八 P0 体检）与 `reports/portfolio/phase8_micro_audit/`（阶段八对比与预登记裁决）、`reports/portfolio/phase9_rule_2x2/`（阶段九 Part A 的 2×2 归因）、`reports/indep_ai/phase9_ai_round1/`（阶段九六组 AI 模型对照与预登记裁决）、`reports/indep_ai/phase10_ai_r15/`（阶段十映射修复 + 残差标签对照与预登记裁决）、`reports/indep_ai/phase16_cost_aware/`（阶段十六的换手归因、不反手对照与成本感知训练第一批横向对比）、`reports/portfolio/phase11_t3_asvol_audit/`（阶段十一的 `T3_ASVOL` P0 深度审计）与 `reports/indep_ai/phase11_dual_audit/`（阶段十一双路归因：2×2、`R_N3` 配对、7 项基线与逐组结论）、`reports/joint/<run_id>/`（联合统一账户层，阶段十二-A）、`reports/joint/phase12a_quad_and_tcn/`（阶段十二-A 的 Gate 3 裁决、四腿归因、双冲击压力表与 TCN 零重训复活）、`reports/joint/p12b_*/`（阶段十二-B 的旧窗实验与盲测联合层运行：`p12b_sens_*` / `p12b_quad_*` / `p12b_blind_*`）与 `reports/joint/phase12b_blind_and_risk/`（阶段十二-B 的适配器审计、盲测预检与锁、横向对比与判决；`B_A3` 的两个独立 AI 线运行在 `reports/indep_ai/p12b_blind_b_a3*/`）；阶段九的样本盘点在 `reports/indep_ai/phase9_sample_inventory/`；面板、现货面板、metrics 面板与宏观数据的体检汇总在 `reports/health/`（规则见 `AGENTS.md` 第 4、5 节）。
- 不带 `--run-id` 时，输出目录名是 `<run_name>_<UTC 时间>`；入库的汇总对应上面带 `--run-id` 的命令。
- 阶段九的独立 AI 线需要可选依赖组 `indep_ai`（`uv sync --extra indep_ai`：`torch` 的 CUDA 轮子 + `catboost`，都只在函数内惰性导入）；TCN 有 CUDA 时用本地 GPU、没有时自动用 CPU。
- 数据扩展底座（`src/data_ext/`，独立数据工程线，分支 `feat/data-ext`）不接入任何策略分支，也不改写 `data/` 下的任何面板：数据落盘到 `data_ext/`（不入库），三份报告在 `reports/data_ext/`；环境与主仓库的数据构建相同（`uv sync --extra ingest`，不需要 torch），同一数据源并发下载 ≤ 4、转换线程 ≤ 4。自阶段十七-ENG 起，历史快照复现断言经 `tests/landed_paths.py` 把旧快照里的检出目录绝对路径归一化为仓内相对路径，在任意检出路径（含 `git worktree`）下都通过；仅依赖不入库本地明细的对比复现按设计跳过。阶段二十二-A 在其上新增 Batch 2（四类零 API Key 的免费正交数据源，落盘 `data_ext/batch2/`；采集入口 `scripts/data_ext/ingest_batch2.py`，只读审计入口 `scripts/data_ext/audit_batch2.py` → `reports/data_ext/batch2_audit.{md,json}`），既有 `src/data_ext/` 模块只在 `state.py` 里新增一个与 `set_etag` 同构的 `set_checksum_verified`、`src/indep_ai/` 零改动。

## 2. 里程碑状态

| 里程碑 | 内容 | 状态 |
| :--- | :--- | :--- |
| M0 ~ M4、阶段一 v2、阶段三、阶段三 v2 | 路线 A：数据底座、锁定裁判层、18 因子、LightGBM 基线、受控消融、Crypto-STF | 已完成并**归档**（Tag `archive/route-a-final`，结论见第 0 节） |
| 阶段四 Stage 1（路线 B2） | Top 10 主流币多周期趋势跟随 CTA 纯规则基线（P4-Run1 / Run2 / Run3）+ 横向对比 | 已跑完；Gate 1 通过，三场 Gate 3 均未通过；研发团队拍板继续推进 |
| 仓库整理 | 路线 A 归档 + 「共享底座 / 纯规则分支 / AI 分支」三层结构 | 已完成（2026-12-11，见下方记录） |
| 阶段四 Stage 2（路线 B2） | 纯规则 CTA v2（R1 / R2 / R3）+ AI Meta-Labeling（A1 / A2）双分支并行研发与横向对比 | 已跑完（2026-12-11）；Gate 1 通过（383 passed），六场 Gate 3 均未通过；裁决「优先采用纯规则分支：R2」，但 R 系列的收益领先主要来自单笔交易，等待研发团队裁决 |
| 阶段五（双支柱） | 成熟主流币 CTA（离散 C1 / 连续缓冲带 C2）+ Delta 中性期现资金费率套利（Y1）+ 统一账户组合（P1 / P2）与横向对比 | 已跑完（2026-12-12）；Gate 1 通过（464 passed），统一账户 P1 / P2 的 Gate 3 均未通过（净夏普 0.83）；Carry 腿在 2025 ~ 2026 几乎不开仓；等待研发团队裁决方向与 8 条口径 |
| 阶段六（三支柱） | Binance Vision metrics 1H 面板 + OI 爆仓出清 / 拥挤反转（O1 多空双向 / O2 纯多头）+ 三支柱统一账户（T1 / T2）与横向对比 | 已跑完（2026-12-12）；Gate 1 通过（551 passed），统一账户 T1 / T2 的 Gate 3 均未通过（净夏普 0.90 / 0.97）；机制 B 逐年亏损、盈利集中在 2025 年；等待研发团队裁决方向与 8 条口径 |
| 阶段七（风险平价） | 三项默认关闭的增强：CTA 大盘体制门控做空（C3）、宽池低门槛期现套利（Y2）、统一账户按各支柱自身归因日收益定仓（T3 / T4 / T5）与横向对比 | 已跑完（2026-12-12）；Gate 1 通过（625 passed），T3 / T4 / T5 的 Gate 3 均未通过（净夏普 1.23 / 1.09 / 1.17，门槛 1.5；回撤项通过）；只有独立波动率定仓明确有效，大盘门控与宽池套利两项单支柱升级都是负贡献；等待研发团队裁决方向与口径 |
| 阶段八（体检 + 微观结构） | P0 深度体检四项（资金费结算顺序 / 事件聚类与逐次剔除重放 / 纯对照桥接 / 小时级回撤拆解）+ #06 现货主动订单流（S0 / S1）+ #08 大盘择时 vs 山寨选币（M1 / M2）+ 两场纯对照（P1_09 / T2_PSVOL）与横向对比 | 已跑完（2026-12-12）；Gate 1 通过（728 passed），P0 四项均未触发预登记失败判据；#06 / #08 三项预登记裁决都是「停止」（S1 净夏普 0.73 → 0.55 且拦下的大盈利占净利 61%；M1 0.26、M2 0.45，都低于 O2 的 0.77）；T2 → T3 的 +0.26 净夏普拆成 `s_vol` 来源 +0.16 与定仓常数 +0.10；窗口标注为历史研究对照窗；等待研发团队裁决方向与 15 条口径 |
| 阶段九（独立 AI 线 + 2×2 归因） | 纯规则线 2×2 封口（T3_ASVOL）+ 独立 AI 线首轮（B1 / B2 / B3 / N1 / N2 / N3，各 3 个种子 × 12 折）与预登记裁决 | 已跑完（2026-12-13）；Gate 1 通过（813 passed）；有效基线不成立（最强 B3：基准档中位净夏普 0.64、0.10% 档 0.52，但压力档日线回撤 -38.27%），三档 TCN 全部亏损（-0.54 ~ -0.77）；N2 扩容不支持、容量过拟合信号未触发；纯规则 2×2 的交互项净夏普 -0.19（两项改动是替代关系）；等待研发团队裁决方向与 19 条口径 |
| 阶段十（独立 AI 线 Round 1.5） | 交易映射修复（Group M：M_B1 / M_B2 / M_B3 / M_N2）+ 横截面残差标签对照（Group R：R_B2 / R_B3 / R_N2）与预登记裁决；5 个默认关闭的开关与 `--reuse-preds` | 已跑完（2026-12-13）；Gate 1 通过（902 passed）；映射修复未完全有效（波动 / 杠杆 / 回撤 / Beta 都达标，但 `M_N2` 中位净夏普 -0.47 未转正、`M_B3` 由 0.64 降到 0.09）；Round 1.5 有效基线不成立（0 / 7 场，最接近的 `R_B2` 0.48 只差夏普一项）；残差标签三对的净夏普差点估计为正（+0.23 / +0.24 / +0.73）但 90% 区间都含 0；等待研发团队裁决方向与 14 条口径 |
| 阶段十一（P0 审计 + 双路归因） | `T3_ASVOL` P0 深度审计（OI 事件屏蔽的完整统一账户重放、CTA / Carry 利润来源）+ 独立 AI 线双路归因（`R_B2` 预测集成 × 资金费过滤 2×2：`A0` ~ `A3`；`R_N3` 对 `R_N2`）；2 个默认关闭的开关与三项只读诊断 | 已跑完（2026-12-13）；Gate 1 通过（965 passed）；`T3_ASVOL` 去掉自身前 3 大 OI 事件后净夏普 1.26 → 0.97（前 1 / 2 大：1.15 / 1.05），没有跌破研究警戒参考；7 项 AI 有效基线成立（3 / 6 组：`A1` / `A2` / `A3` 继续；`A0` / `R_N2` / `R_N3` 只差夏普一项、证据不足）；`R_N3` 不保留；AI 的收益高度集中在少数冲击日；等待研发团队裁决方向与 15 条口径 |
| 阶段十二-A（联合统一账户 + TCN 零重训复活） | 顶层编排包 `src/joint/`：`T3_ASVOL` + `A3` 的四支柱统一账户逐小时联合回放（`Q0` / `Q1` / `Q2`，Gate 3）+ 独立 AI 线默认关闭的 `trading.signal_mode: cs_zscore` 与 `R_N2` 零重训复活检验（`N2_F` / `N2_ZF`） | 已跑完（2026-12-14）；Gate 1 通过（1023 passed）；`Q0` 与 `T3_ASVOL` 逐小时逐位一致；Gate 3 按跨集成组中位数通过（`Q1` 净夏普 1.55、回撤 -11.25%；`Q2` 1.65、-10.07%），但自身没过的集成组 `Q1` 是 g1、`Q2` 是 g1，相对 `T3_ASVOL` 的配对区间都含 0；TCN 零重训复活不成立（`N2_F` / `N2_ZF` 各 6 / 7，净夏普 0.19 / 0.17）；等待研发团队裁决前向验证与盲测名单、15 条口径 |
| 数据扩展底座 Batch 1（独立数据工程线，分支 `feat/data-ext`） | 全市场 Binance 归档 + 官方 REST：永续 / 现货 1H 成交 K 线、标记价格 / 溢价指数 / 指数价格 1H、原始资金费率结算表、5 分钟 metrics；现有 `metrics_panel` 对原始归档的审计；质检 + REST 回补 + 覆盖 / 质量 / 用法报告；只读入口 `src/data_ext/reader.py` | 已落盘并质检（2026-12-14）：7 个数据集全部「已完整下载并验证」，合计 18.93 GiB；现有 `metrics_panel` 由主仓库原始归档逐键逐列复现，但 data_ext 自有归档聚合后有 36,812 行（0.71%）与它不同——Binance 在主仓库下载后重写了 1,793 个日度归档；现有面板 `funding_rate` 列另有 723 个非零结算被漏记。两项都等待研发团队确认口径；不接入任何策略分支，等待验收 |
| 阶段十二-B（终极历史盲测 + 实盘风控补丁） | `data_ext` → 回测面板只读适配器（僵尸行剔除、同名复用断层拆分、重叠窗核验）；两个默认关闭的开关（`margin_guard_mode: all_perp_deleverage`、`execution_delay_hours: 1`）；旧窗数据修订敏感性（修订 3）与实验块 1（`Q1_VFIX` / `Q1_GUARD` / `Q2_GUARD` / `Q1_LAG1H` / `Q2_LAG1H`）；早期历史零调参盲测（主计分窗 `2021-02-01 ~ 2022-10-31`，五个候选 `B_T3` / `B_A3` / `B_Q1` / `B_Q1G` / `B_Q2G`，先预检锁再开箱） | 已跑完（2026-12-14）；Gate 1 通过（1173 passed）；盲测阶段判决 **Conditional Pass（条件通过）**（主候选 `B_Q1` 净夏普 1.04，未高于单跑 `B_T3` 的 1.09；`B_Q1G` 强通过 1.18；`B_Q2G` 条件通过 0.87；生存底线未触发，`B_A3` 净收益 +7.79%）；修订 3 没有变体翻转 Gate 3；实验块 3 按修订 5 未执行、`2026-12-01` 起的数据封存；等待研发团队确认判决含义与 12 条口径 |
| 阶段十三（数据封存 + 只读前瞻模拟盘 + AI 线升级） | `AGENTS.md` 第 6 节三段式数据封存与代码级断言；`src/paper/` 零私钥、零下单的 `Q1_GUARD` 只读前瞻模拟盘（冻结模型、双影子账本、哈希链账本）；独立 AI 线 5 个默认关闭的开关 + 开发面板导出 + 四场零调参实验 `P13_BASE` / `P13_F1` / `P13_F2` / `P13_F3`（21 折开发验证窗）与横向对比 | 已跑完（2026-12-15）；Gate 1 通过（1308 passed）；晋级判定：没有任何候选满足全部六项，不提名（F1 4 / 6、F2 3 / 6、F3 3 / 6）；`P13_BASE` 对盲测窗 `B_A3` 按事前的两段同号核对记作**趋势背离（停止条件触发，待裁定）**（异号的日历段：2022-01 ~ 2022-10；整个 2021-03 ~ 2022-10 子区间同号）；模拟盘首 329 小时 Taker 中位 1.03%；等待研发团队裁定 11 条口径 |
| 阶段十三-A2（AI 线三点精准手术 + 模拟盘显示修复） | 3 个默认关闭的开关（滑动训练窗 / 训练池分层加权 / 扩展特征分组）+ 复用 `cs_zscore`；三场零调参实验 `P13A2_S1` / `P13A2_S2` / `P13A2_S3` 与七项晋级判定；模拟盘 `last_price` 显示修复与 `--replay-booked` | 已跑完（2026-12-15）；Gate 1 通过（1353 passed）；晋级判定：没有任何候选满足全部七项，不提名（S1 4 / 7、S2 3 / 7、S3 3 / 7）；等待研发团队裁定 7 条口径 |
| 阶段十四-G2（第二代 AI 量化研究） | 法医诊断 + F1 2×2 拆解 + `T3_GUARD` 纯规则同风控对照；决策线 `D1` 因果线性收益校准（默认关闭）；轻量单任务 / 多任务 MLP（9,377 / 9,637 参数）；`G2-0` / `G2-D` / `G2-S` / `G2-P` / `G2-PD` 五格 + 影子 `G2-D_F1` 与六项核心 + 第 7 项晋级判定 | 已跑完（2026-12-16）；Gate 1 通过（1377 passed）；晋级判定：没有任何候选通过全部六项，不提名（G2-D 3 / 6、G2-S 3 / 6、G2-P 3 / 6、G2-PD 4 / 6）；F1 2×2 显示独立 `crash_guard` 未证明有效（LUNA 减亏 Top-20 5.4%、Top-50 -0.1%），第 7 项不触发；`G2-P` 为全窗最佳 G2 候选（1.04，+0.077，区间含 0）；等待研发团队裁定 7 条口径；工程侧验收通过（2026-12-16，`docs/PHASE14_G2_ACCEPTANCE_REVIEW.md`：另有 2 条口径待裁定、6 条低风险待修） |
| 阶段十五（`CS_BASIS` + 多任务 MLP 扩容 + 5 分钟时序验证；第二批暂缓） | A 线纯规则新支柱 `src/basis_ls/`（`CS_BASIS`：`R15_B1` 截面资金费 / `R15_B2` 截面基差 / `R15_B3` 等权复合 + 72H）；B 线 `src/indep_ai/` 前置改造（动态输入宽度 / 同口径训练曲线 / GPU 常驻 / 按折续跑，全部默认关闭）+ 第一批 MLP 容量 × 6 维 5m 聚合交叉对照（`M1` / `M2` / `A0` / `A1`，只读复用 `M0`）+ 第二批原始 5 分钟 288 槽双分支因果 TCN（`S0` / `S1` / `S2`）与封口对比 | 收工（2026-12-17）：A 线三场**六项准入门槛没有一场全部满足、不准入**（`R15_B1` 3 / 6、`R15_B2` 2 / 6、`R15_B3` 3 / 6）；B 线第一批封口对比**没有候选进入复核名单**（`M1` 3 / 6、`M2` 5 / 6、`A0` 3 / 6、`A1` 3 / 6；`M2` 0.08% 档净夏普 1.222、Maker 1.53，只差换手一项 174.1× > 90×；没有欠拟合证据、6 维聚合特征没有净增益）；第二批 `S0` / `S1` / `S2` 经研发团队 2026-12-17 裁定暂缓（工程底座保留，`S0` 停在 136 / 189 次拟合、无入库汇总），问题 ③ 无法判定；等待研发团队裁定口径与第二批恢复时间 |
| 阶段十六（换手归因 + 交易成本感知训练第一批） | Step 1 只读换手归因（`M0` / `M2` / `A1`，参照 `G2-0`：成交动作拆账 + 触发原因追踪）与纯规则不反手对照（`trading.no_reversal`，默认关闭）；Step 2 默认关闭的 `model.params.cost_aware`（时间块可导账本）+ 四场零调参实验 `C0-seq` / `C1` / `C2-gross` / `C2`（`M0` 骨架）与横向对比 | 已跑完（2026-12-18）；Gate 1 通过（1518 passed）；Step 1：手续费大头是开仓 / 平仓本身（33.5% / 33.1%），不反手对照只省 2.5% ~ 10.0% 的手续费；Step 2：**四个候选都不提名**（`C0-seq` 5 / 6、`C1` 4 / 6、`C2-gross` 2 / 6、`C2` 2 / 6；`C0-seq` 净夏普 1.137、换手 115.7×，只差换手一项）；第二批未启动；等待研发团队裁定口径与第二批去向 |
| 阶段十七-ENG（工程化底层修复，零新模型训练） | 修复 1 `trading.deadband_post_scale`（默认关闭；缩放后死区，四场零重训回放 `p17_db_*` 验证机械自磨损归零）；修复 2 `position_episodes` 浮点残渣；修复 3 `eval_common.py` 公共底座；修复 4 快照相对路径 + 历史复现归一化；修复 5 `slow` 分层（`-m "not slow"` ≤ 90 秒 / 全量仍须全跑）；修复 6 `PHASE16_COST_AWARE_ARCHIVE.md` + `cost_aware` 纯监督快速路径；补充 S1–S5（`T3_GUARD` 封存截窗、验收遗留 L1–L6、pytest 告警清零、`PROGRESS.md` 瘦身 + 配置索引、`src/paper` 巡检） | 已收工（2026-12-18）：机械自磨损 52,382 腿 → 0 腿、手续费 0.6492 → 0.0000（严格口径，12 条基准档账本）；四场零重训回放的净夏普变化区间都含 0（`G2-0` +0.010、`M0` -0.039、`M2` -0.095、`C0-seq` +0.073）；验收遗留 L1–L6 关闭；`PROGRESS.md` < 1,000 行；等待研发团队裁定是否把 `deadband_post_scale` 设为新默认 |
| 阶段十八（执行敞口核查 + 低换手模型研究；P2 暂缓） | P0：`phase17_exposure_repro.py` 复现 + 默认关闭的 `trading.order_risk_review`（缩放后死区之后检查最后一版有效订单：先压缩会加重违规的新增，再让可成交仓位做必要减仓）+ CPU 历史审计与三路径对照 + 新基线 `p18_or_*` 四场；P1：训练安排三开关 `src/indep_ai/train_schedule.py`（主标签跨度 / 小批量样本次序 / 时间块块序，全部默认关闭）+ 主动调仓日历 `trading.decision_stride_days` / `decision_day_phase`（默认关闭，锚点 `2021-03-01 UTC`）+ 六场新训练（`M2-seq` / `T256` / `B-shuffle` / `H24` / `H48` / `H72`）与五场降频回放（`FR-2d*` / `FR-3d*`）+ 批量与更新频率等价性诊断 + 横向对比 `compare_phase18.py`（两套参照的六项门槛、配对 Bootstrap、防空仓清单、同风险对照） | 已跑完（2026-12-19）；Gate 1 通过（全量 1637 passed）；P0 放行条件全部通过（订单复核后可避免的超限 0 次）；P1：**8 个候选都不提名**——`M2-seq − C0-seq` 全期净夏普差 -0.394，90% 区间 [-0.670, +0.111]（停止条件 2：保留 `C0-seq`）；每 3 日调仓 -0.620 [-1.041, -0.161] 稳定退步（停止条件 3）；`H72 − H24` -0.384 [-0.800, +0.080] 证据不足（D 批不触发）；等待研发团队裁定订单复核是否设为新默认、降换手的方向、CS 规格书未实现项与 P2 的启动 |
| 阶段十九（交易奖励函数与持仓决策） | P0：空头代理梯度符号修正 `model.params.short_slope_fixed` 与保守订单复核 `trading.order_review_conservative`（都默认关闭）+ 15 场历史审计；第 3 节：同一账户两条 24H 路径的增量价值奖励引擎 `decision_reward.py`；P1-A：只修梯度符号重验阶段十六（`p19_a*` 三场）；P1-B：波动率倒数加权 × 截面 Pearson IC 损失 2×2（`p19_b*` 三场）；P2：冻结 `C0-seq` 只学拒单的岭回归模型 | 已跑完（2026-12-20）；Gate 1 通过（全量 1,704 passed，另 1 项是 linked worktree 的既有环境失败）；P0 放行条件全部满足；**六个候选都不提名**（对正式参照 0 个、对新基线 0 个；`C2-fix` 0.08% 档净夏普 1.578 但换手 200.2×、种子组极差 0.469；`B3` 1.421 对 `C0-seq` 1.108，+0.313 [-0.219, +0.673] 证据不足）；P2 拒单模型判定「保留更简单方案」；等待研发团队裁定两个 P0 新开关是否设为新默认 |
| 阶段二十（`C2-fix` 降换手与压极差专项攻关） | Stage 1：冻结 `C2-fix` 预测的零训练执行档帕累托（锚点 `E0` + `E1` ~ `E4`，`E4` 另开默认关闭的弱信号滤网）；Stage 2：训练侧放大 `lambda_fee`（0.3 / 0.6 / 1.0，训练内回放与评估同一套统一 P0 执行基线）三场训练 + 三场 `db06` 交叉重放；可导账本在订单复核之下的口径与 `fill_quantities` 对账尺度两处工程口径；横向对比 `compare_phase20.py` | 已跑完（2026-12-21）；Gate 1 通过（全量 1802 passed）；**10 个候选都不提名**（对正式参照 0 个、对新基线 0 个）；零训练档里换手 ≤ 90× 的 E2 / E3 净夏普只保留锚点的 69% / 52%，净夏普 1.089 / 0.814；Stage 2 换手 ≤ 90× 的 T3 / T1-db06 / T2-db06 / T3-db06 净夏普 1.139 / 1.067 / 1.224 / 1.097；换手与种子组极差同时低于正式参照的只有 `E2`（1.089）与 `T1-db06`（1.067），都只差净夏普提升一项（差 0.024 / 0.047，门槛 1.113）；`lambda_fee` 放大到 1.0 费用项梯度仍只有预测项的 0.680 倍；等待研发团队裁定统一 P0 执行基线是否设为默认、下一轮方向与对比报告第 8 节的 9 条口径说明 |
| DSR 评估接入 + Phase 9 ~ 20 只读历史体检（分支 `feat/eval-dsr`） | `src/indep_ai/dsr.py`（第 27 个模块）：非年化日频夏普口径下的 PSR（含偏度 / Pearson 峰度与 Mertens 标准误）、期望最大夏普、`N_eff`（日收益相关矩阵特征值有效秩）与 DSR，`eval_common` re-export；`summarize_dev_trial_pool` 只读扫描 21 折开发池（每场先读配置快照认定窗口、认定了才打开汇总）；`scripts/audit_dsr_history.py` → `reports/indep_ai/dsr_audit/summary.{md,json}` | 已收工（2026-12-21）：Phase 20 先以 `--no-ff` 合入 `main`（`11e46f0`，全量 1802 passed）后开分支；试验池 62 场 × 3 个集成组：`n_raw` 186、`n_eff` 2.8011、`sr_var_daily` 3.166e-04；体检名单 10 条策略的中位集成组 `DSR(N_eff)` 全部 ≥ 0.95（最低的 `G2-0-new` 0.9505，三个集成组全过的 7 条），`DSR(N_raw)` 0 / 10；Gate 1 通过（全量 1,829 passed）；只读体检、不构成提名或晋级判定 |
| 数据扩展底座 Batch 2（分支 `feat/p22a-data-ext-batch2`） | `src/data_ext/batch2.py`（采集）、`batch2_reference.py`（逐位复刻 28 维特征 / 币池 / 标签 / 截面残差）、`batch2_audit.py`（因果对齐、候选特征、覆盖率、交叉核对）、`batch2_stats.py`（正交性 / Rank IC / Regime 统计与报告）；`scripts/data_ext/ingest_batch2.py`、`scripts/data_ext/audit_batch2.py` → `reports/data_ext/batch2_audit.{md,json}`；事前登记 `docs/PHASE22A_REGISTER.md` | 已收工（2026-12-21）：Phase 21 先以 `--no-ff` 合入 `main`（`d76907d`）后开分支；四类零 API Key 的免费源全部落盘 `data_ext/batch2/`——溢价指数月度归档 17,500 / 2 / 0（ok / missing / failed，每个都与 `.CHECKSUM` 核对）、Coinbase 346 页、DefiLlama 1 次、Deribit 128 页；只读审计（1,918 个决策日、38,289 行入窗样本）：源 1 配上开发面板 99.8%，两边都有的溢价逐值相同（`aux_panel` 独有的 27,696 行全部来自 Batch 1 的 REST 回补）；七条序列的因果对齐 `max(available_time − t)` 都是 0；正交性——三个溢价水平 / 区间特征与现有资金费 / 振幅特征的 ρ 绝对值 0.61 ~ 0.88，其余 13 个候选 ≤ 0.41；`prem_range_24h` 的截面 Rank IC -0.093（Newey-West t -13.7，21 折全负），溢价水平类特征的 IC 集中在 2021-03 ~ 2022-11、近 10 折接近 0；零模型训练、零调参、不筛选、不提名；Gate 1 通过（全量 1872 passed）；哪些特征并入主面板留研发团队裁定（Phase 22-B） |
| 阶段二十二（千 U 永续合约执行与 AI 稳定性修复；分支 `feat/p22-execution-stability`） | P0-A 只读分歧诊断（`divergence.py`）；P0-B 离散数量成交引擎（`execution.py`，默认关闭的 `trading.min_notional` / `qty_step` / `margin_rate` / `reduce_exempt` / `min_notional_strict`）；P0-C 六时点组合账户 B（`trading.phase_budget` + 订单复核的受保护基线 `bases`）/ 九种子集成 C / 部分调仓 D（`trading.resize_fraction`），78 格零训练；P1 六时点交易项 + 并行选轮（`trade_phases` / `select_by_trade` / `--reuse-alt`）一场训练 `p22_r1_six` 与零重训评估 `p22_r2_six`；横向对比 `compare_phase22.py` | 已跑完（2026-12-22）；Gate 1 通过（全量 2065 passed, 1 skipped）；**只提交复核建议**——① 种子差异主要在「分数过开仓门槛」这一步被放大（`G3F3` 3 / 3 对，占新起段的 66%），不在持仓状态本身，九份平均（`C-G3F3` 1.356 / `C-T2` 1.271）对 A 的增量证据不足；② 统一账户分批执行（B）扣费后没有可判定的改善（三对配对都证据不足，账户级必要减仓 4575 / 7522 / 3285 笔）；③ 1,000 U、5 U 下 A 路径拒单只占请求订单的 0.03% ~ 0.05%（10 U 下 0.11% ~ 0.28%），B 的 10 U 下 21.70% ~ 38.72%，数量步长 / 最小数量 / 保证金档位都没有历史参数、只是情景诊断；④ 六时点交易项 `R1 − R0` -0.028 [-0.326, +0.365]、并行选轮 `R2 − R1` +0.179 [-0.063, +0.533] 都证据不足，db06 复验档稳定退步；对正式参照六项全过、进入复核名单的只有 `B-T2`（1.282）与 `R1-db03`（1.192），对新基线六项全过的没有；等待研发团队裁定 4 条口径与两个复核候选 |
| 阶段二十二-FIX（工程加固与测试三层口径；分支 `fix/p22-engineering-hardening`） | P0：默认关闭的 `model.params.boundary_version`（严格边界切分）、T3 对照开发窗隔离与输入封存核验、折缓存指纹与读入强校验；P1：全账户事后敞口观测、反手保证金释放与子仓分摊、Batch 2 与格落盘的原子性 / 掉盘恢复、`identity_error` 强校验；P2：`pytest-asyncio` 清理、`historical` 分层、Gate 1 真实测试记录、`pytest-xdist` 并行（`--dist loadgroup`）与三层测试口径；验收报告 `reports/engineering/phase22_fix_verification.md` | 已收工（2026-12-23，**不合并 `main`**）：零新模型训练、零重写历史产物、零策略提名；新回归测试在基线 `4490072` 上 85 failed / 5 passed，修复后全部通过（Gate 1 档 2127 passed 17 分 19 秒，测试记录 `outputs/_gate1/p22fix.json` 在最终代码提交上实际跑出；全量档2127 passed, 53 skipped，17 分 20 秒）；78 个已落盘格在修复后的引擎下数字与入库逐位相同（P1-2 第一版曾让 B 的 21 个格变化，只读重量时自查并修正）；本机没有合规的 T3 开发窗产物 → T3 相关性缺证、依赖它的门禁暂停；任务书里的 `-n 6 --dist worksteal` 以 `-n 3 --dist loadgroup` 代替（只有一个 CUDA 进程）；日常档与 Gate 1 档都没有达到任务书的耗时目标；等待研发团队裁定 8 条口径 |
| 阶段二十二-FIX 返工（研发团队 GLM 复验清单 11 项，四批；分支 `fix/p22-engineering-hardening`） | 批 1 数据保护（只读 `--check-raw`、补下载不覆盖上版、格恢复先验源结果）；批 2 测试可信度（Gate 1 测试记录、conftest 文件锁、torch 守卫）；批 3 数据与模型边界（纯规则来源登记册、按实际标签跨度切分、横向对比输入两道核验）；批 4 千 U 执行与缓存（`trading.execution_watch` + 勘误 01、离散子仓回分收口、折缓存格式 3）；交付：返工验收记录 `docs/PHASE22FIX_REWORK_RECORD.md`、候选提交上的正式 Gate、阶段二十二对比报告重新生成 | 已收工（2026-12-23，**不合并 `main`**）：11 项都有「基线失败签名 → 修后通过 → 提交」；零新模型训练、零重跑格、零调参；78 格 206 条账本只读重放与入库逐项相同；连续数量格同样有大量结算之后仍超限的小时（勘误 01）；Gate 1 档 2329 passed，1342.81 秒（22 分 23 秒）（候选提交 `e553554`）；全量档 2329 passed, 53 skipped，1340.05 秒（22 分 20 秒）；缺证：GLM 复验报告原件不在仓库、T3 相关性缺证、Linux 没有 torch、带步长的 B 格只在合成用例上验证；等待研发团队复验与裁定 |
| 阶段二十二-FIX 返工复验（阻断项 A / B / C / D / E 与测试精简；分支 `fix/p22-engineering-hardening`） | 批 1（`adfd73f`）：A 读回不做破坏性恢复、B 发布前按唯一键核对历史覆盖 + `--check-raw` 三方核对、C Gate 记录器 v3（环境净化、可信收集与静态清点对账、必测项逐 ID）；批 2（`43a634d`）：D 逐成本档重算指标、E 来源核验读取口径；批 3（`92e6729` / `e96405a` / `879d9a0` / `2361867`）：测试精简（拒单用例内存化、重建夹具缩小、gpu 分组按用例登记、重的模块级夹具只建一遍）；工程记录 `docs/PHASE22FIX_REWORK2_RECORD.md` | 已收工（2026-12-24，**不合并 `main`**）：五个阻断项都有「基线失败签名 → 修后 → 提交」；Gate 1 档 2379 passed，1152.42 秒（19 分 12 秒；基线 1350.83 秒；测试记录 `outputs/_gate1/p22fix_rework2.json` 在 `2361867` 上实际跑出）；全量档 2379 passed, 53 skipped，1185.55 秒（19 分 45 秒；53 个 skipped 都是依赖纯规则参照的 `historical` 复现用例，不计入 passed）；日常档与 Gate 1 档的耗时目标都没有达成（日常档 96.44 秒对目标 < 30 秒、Gate 1 档 19 分 12 秒对目标 1 ~ 3 分钟）；零新模型训练、零重跑格、零调参；等待研发团队复验与裁定 |
| 阶段二十二-FIX 第三轮独立验收与收尾（部分通过后的反例修复与收尾；分支 `fix/p22-engineering-hardening`） | P0 清理与恢复先核验正式版本（发布证据、独立登记册、发布锁、两处自动删除证据把关、`--check-publication`）；P0 读取 / 采集退出码 / 发布结果一致；P0 封存隔离覆盖测试调用链（共用元数据核验、39 条读跨窗入库产物的用例分三类处置）；P1 Gate 记录 v4（脱敏 JUnit 内嵌、全量交叉对账、必测范围通配式）；计时勘误 | 已完成（2026-12-24；`c71d991` + `618b883`）；日常档 1770 passed；Gate 1 档（`618b883` 上的测试记录 `outputs/_gate1/p22fix_rework3.json`，格式 v4）2371 passed、0 skip，19 分 57 秒；全量档 2371 passed, 107 skipped，19 分 41 秒（107 个 skipped 都是按封存红线不读取的 historical 复现用例，不计入 passed）；零新模型训练、零重跑格、零调参；仍不合并 `main`，等待研发团队复验与裁定 |
| 阶段二十三（开发窗合规参照 + Batch 2 正交扩维 + 因果 Regime 缩放 + 异构预测融合；分支 `feat/p23-batch2-orthogonal-alpha`，已合并 `main`） | Step 1 纯开发窗 `T3_ASVOL` 参照导出、Batch 2 开发批面板与 Pack P 机械 Pre-Check；Track 0 默认关闭的因果 Regime 风险缩放（`trading.regime_scale_mode`）11 格 + K4 基准核对 + 衰减审计 + K6 判定；Track 1 默认关闭的 `window.batch2_feature_groups` + `strict_v2`：LGBM ×3、六时点成本感知 MLP ×3、并行选轮评估 ×3；Track 2 `--blend-preds` 异构预测级融合 ×4 + Regime 叠加 2 格；1,000 U 叠加格 40 个；横向对比 `compare_p23.py` | 已跑完并合并 `main`（2026-12-26，`--no-ff` 合并提交 `67e39a8`，合并后的全量档见登记追加 6）：Gate 1 通过（记录在 `e41f2dd` 上：2453 passed、0 skip，pytest 1,536 秒（25 分 36 秒；计划任务 BelowNormal 优先级）；全量档 2,454 passed, 107 skipped，24 分 38 秒（107 个 skipped 都是依赖登记到 `2026-11-30` 的越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed）；Track 0 两个模式都放行、胜出 `R0_DEF`（三锚点均值 ΔSharpe +0.0941，六个配对区间都跨 0），因果衰减约一半（中位数之比 0.542）；Track 1 六个候选对两套参照都是 0 个六项全过——同一个特征包在两个模型家族上方向相反（LGBM 上 Pack P+M 对 28 维 +0.326 [-0.036, +0.860]，MLP 上 Pack P / P+M -0.213 / -0.138），`N_eff` 2.7360 没有突破 2.78；Track 2 28 维 LGBM × 28 维 MLP（`BL_28_R1`，净夏普 1.552、种子组极差 0.116、换手 64.4×）是唯一对两套参照六项全过的候选（对两侧的配对增量都证据不足），连同 `REGIME_A` / `REGIME_D` 进复核提名名单——只描述、不解封；等待研发团队裁定登记追加 4 的 8 条口径说明与是否进入盲测解封评审 |
| 阶段二十四（联合统一账户 `Q_v2` + 跨支柱内部轧差 + 纯规则体制体检 + 横截面注意力；分支 `feat/p24-joint-v2-and-cs-attn`，**未合并 `main`**） | Track 0 训练内回放剥离 `execution_watch`（逐位等价 + 真实数据耗时审计）；Track 1A 资金级 50 / 50 内部轧差融合引擎 `capital_blend.py` + 六个零重训格 + K8 判定；Track 1B `model.kind: mlp_cs_attn`（31,781 参数）一场训练 + 融合场 + 叠加格；Track 2 纯规则 `T3_ASVOL` 的外部因果体制体检（`src/portfolio/regime.py`、默认关闭的 `regime_overlay`）两场 + 三分位审计 + K16 判定；Track 3 联合层三项默认关闭的升级（AI 腿规则对接 + K18 子窗闸 / 跨支柱内部轧差 / 触价回退 Maker）六场必跑 + 晋级五项；横向对比 `compare_phase24.py` | 已跑完（2026-12-26，已推送、未合并 `main`）：Gate 1 通过（记录在 `2945ea7` 上：2566 passed、0 skip，pytest 1,581 秒（26 分 21 秒；计划任务 BelowNormal 优先级））；全量档（`cb6874c`）2568 passed, 107 skipped，28 分 10 秒（107 个 skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）；Track 1A 最佳格 `p24_cap_b2_reg_d` 1.608（极差 0.312），11 个登记对照的全期区间全部跨 0，K8 不触发；Track 1B `CS_ATTN` 1.281（对 `M0_v2` +0.037 [-0.391, +0.369]）、融合场 `BL_L_CS` 对 `BL_28_R1` -0.392 [-0.720, -0.042] 稳定退步，`N_eff` 2.7226 没有推破 2.78；Track 2 两场 1.228 / 1.222（-0.034 / -0.040），K16 不触发；Track 3 基线 1.752，`p24_q_regd_10` 2.308（+0.556 [+0.015, +1.203]）、内部轧差 +0.0009（全窗 13 个小时有配对）、触价 Maker 对理想 Maker -0.085 [-0.128, -0.031]，晋级五项五个候选都是 5 / 5（只描述、不解封）；G2 六项：Track 1A 四个连续数量格里只有 `p24_cap_28_a` 六项全过（两套参照都是 6 / 6，进复核名单，只描述），其余三格与 Track 1B 三个候选都只差种子组极差等项；等待研发团队裁定登记追加 10 的事项 |
| 阶段二十五（正交新支柱扩张 + 多支柱联合统一账户 `Q_v3`；分支 `feat/p25-orthogonal-pillars-qv3`，**未合并 `main`**） | Track 1 中市值 Rank 21–55 永续 AI（默认字段 `universe.rank_min`、默认关闭的流动性参与度硬帽、两场 LightGBM + 六个零重训格 + `K_MID`）；Track 2 Top-20 的 8H / 4H 短周期 AI（三场 LightGBM + 两个零重训格 + `K_SHORT`）；Track 3 Carry 5 年扩容（5 年纯开发面板 + 三场 + 三段指标 + `K_CARRY`）；Track 4 联合层默认关闭的 `extra_ai_legs` 与五场条件联合运行；横向对比 `compare_phase25.py` | 已跑完（2026-12-26，已推送、未合并 `main`）：Phase 24 先以 `--no-ff` 合入 `main`（`d1b3baa`）；Gate 1 通过（记录在 `d653a59` 上：2619 passed、0 failed、0 error、0 skipped，pytest 29 分 36 秒）；全量档 2,622 passed, 107 skipped，30 分 4 秒；三个独立门槛都不过线——`K_MID` 最佳者 `p25_mid_lgbm_28` 0.10% 档净夏普 0.314（门槛 1.10）、`K_SHORT` 最佳格 0.607（门槛 1.10）、`K_CARRY` 的 `p25_carry_econ_5y` 只差最低保证金率 25.04% < 40%（基准自己 28.36%）——条件 GPU 训练与五场 `Q_v3` 联合运行一场都没有跑，不提名；`N_eff` 2.9957（去掉本阶段五场是 2.7226），DSR 体检名单 10 条里中位集成组过线的从 10 条降到 8 条；等待研发团队裁定登记追加 1 第 8 节的事项 |
| 阶段二十六（干净版 Carry 10% + 慢周期 72H·168H 异构 AI + PCA·OU 统计套利 + 5 年 `Q_v2` / `Q_v3` 大考与容量审计；分支 `feat/p26-slow-statarb-carry`，**未合并 `main`**） | Track 1 干净版 Carry 10%（两场 + `K_CARRY26`）；Track 2 慢周期 72H / 168H 异构 AI（四场 LightGBM + 两场 MLP + 两场融合 + 六个零重训格 + `K_SLOW`）；Track 3 无监督 PCA / OU 统计套利（新子包 `src/stat_arb/`，五场 + Regime 叠加格 + `K_STATARB`）；Track 4 5 年 `Q_v2` 大考（纯规则参照 + 两场联合运行 + 分支柱体检）、`Q_v3` 条件运行三场与容量审计；横向对比 `compare_p26.py` | 已跑完（2026-12-27，已推送、未合并 `main`）：Phase 25 先以 `--no-ff` 合入 `main`（`579746f`）；Gate 1 通过（记录在 `4657069` 上：2693 passed、0 failed、0 error、0 skipped，pytest 25 分 53 秒）；全量档 2,700 passed, 107 skipped，27 分 26 秒（`606e658` 的游离检出）；`K_CARRY26` 过线——`Track1_best` = `p26_carry_t15_econ10`，早期 +17.63% 对 +15.40%、近期 +9.74% 对 +8.35%、5 年 +29.09% 对 +25.04%（回撤 -0.23%、缺线强平 0），`p26_carry_t20_econ10` 回撤 -1.55% 且缺线强平 2 次不过线；`K_SLOW` 不过线（0 / 14，换手 96.5× ~ 150.0× 对上限 45×，`p26_h168_blend_28` 1.580 只差换手）；`K_STATARB` 不过线（0 / 6，最好的 `p26_statarb_ou_pca3_24h` 5 年净夏普 -0.478，门槛 0.85）；5 年窗 `p26_q_v2_5y` 0.08% 档净夏普 1.996（对 `p26_q_base_a3_5y` +0.598 [+0.144, +0.977]），`Q_v3` 只有 `p26_q3_carry` 触发（2.289，五条门禁过 3 / 5：a、d 未过），不全过、不提名；容量审计回落到 `p24_q_regd_10_net`，容量上限 673,551 U；等待研发团队裁定登记第 4.2 节 K26-1 ~ K26-17 与追加 2 / 5 / 7 的事项 |
| 阶段二十七（慢周期量纲修复 + 336H 周期探顶 + 闲置保证金机会型 Carry + 双周期 `Q_v3` 双窗大考与容量审计；分支 `feat/p27-slow-scale-and-horizon`，**未合并 `main`**； | Track 1 慢周期量纲修复八格 + Track 2 量纲对齐 168H MLP / 336H 周期探顶（六场运行 + 四格 + `K_SLOW27`）；Track 3 闲置保证金机会型 Carry 副档与统一保证金只读参考（三场 + `K_CARRY_IDLE`）；Track 4 双周期异构 `Q_v3` 条件运行、五条晋级门禁与容量审计；横向对比 `compare_p27.py` | 已跑完（2026-12-27，已推送、未合并 `main`）：Phase 26 先以 `--no-ff` 合入 `main`（合并提交 `9faefc7`）；Gate 1 通过（记录在 `4138a39` 上：2733 passed、0 failed、0 error、0 skipped，pytest 29 分 2 秒）；全量档 2,743 passed, 107 skipped，32 分 41 秒（`cf3c788` 的游离检出）；`K_SLOW27` 不过线（0 / 18）——带因果预测平滑的三格换手 21.1× ~ 25.2×（上限 45×）、其余九格 40.2× ~ 85.6×；只差一条的是 `p27_h336_mlp_28`（1.375，未过 ④）、`p27_h168_blend_sqrt_ema3`（1.218，未过 ⑤）；只差两条的 9 个里 7 个是换手与相关性（`h168_blend_scaled` 1.787、`h336_blend_28` 1.334、`h168_blend_sqrt_d` 1.499、`h168_blend_z100_d` 1.256、`h72_blend_z100_d` 1.410、`h168_blend_scaled_reg_d` 1.634、`h336_blend_reg_d` 1.287），另 2 个（`h168_blend_z125_d`、`h168_blend_z100_ema3`）差夏普；量纲对齐重训的 `p27_h168_mlp_scaled` 对 `p26_h168_mlp_28`：换手 112.4× 对 146.0×、种子组极差 0.146 对 0.098、0.08% 档净夏普 1.175 对 1.202（Δ -0.028 [-0.455, +0.341]）；RankIC 4H 0.0420 → 8H 0.0556 → 24H 0.1030 → 72H 0.1189 → 168H 0.1475 → 336H 0.1737，残差 RMSE 1.67% → 16.37%；`K_CARRY_IDLE` 不过线——`p27_q3_carry_idle` 近期 0.08% 档跨组中位净夏普 2.3636（基线 2.3087）、累计 +147.80%，5 年窗 `p27_q3_carry_idle_5y` 1.9464 < 1.996 且封顶压缩 76 ≥ 65；合体场 `p27_q3_full` 不触发；`Q_v3` 条件运行只落盘 `p27_q3_best_mk`（胜出候选 `p27_q3_carry_idle` 的触价 Maker 核验，触价回退 Maker 2.340）；五条晋级门禁全过的：没有（`p27_q3_carry_idle` 过 2 / 5（通过 ①、⑤；未过 ②、③、④））；容量审计回落到 `p24_q_regd_10_net`，容量上限 673,551 U；不提名；等待研发团队裁定登记第 4.2 节 K27-1 ~ K27-15 与追加 1 ~ 3 的事项 |
| 阶段二十八（零重训大小周期融合 + 14 维跨尺度长周期特征 + 适度扩容原生多尺度网络 `mlp_multiscale` + 双窗 `Q_v3` 联合大考与容量审计；分支 `feat/p28-multiscale-native`，**未合并 `main`**； | Track 1 零重训信号层大小周期融合六格 + Track 2 的 14 维跨尺度长周期特征四场 LightGBM + Track 3 适度扩容（~55k）原生多尺度多头网络 `mlp_multiscale` 三场 GPU 训练、三场融合、三个格 + `K_AI28` / `K_AI28_AUX`；Track 4 双窗 `Q_v3` 联合大考、五条晋级门禁与容量审计；横向对比 `compare_p28.py` | 已跑完（2026-12-28，已推送、未合并 `main`）：Phase 27 先以 `--no-ff` 合入 `main`（合并提交 `c09cd39`）；Gate 1 通过（记录在 `7791b68` 上：2787 passed、0 failed、0 error、0 skipped，pytest 28 分 53 秒）；全量档 2,800 passed, 107 skipped，30 分 3 秒（`48870f1` 的游离检出）；`K_AI28` 过线（3 / 19）——过线的三格全是 Track 1：`mh_24_168_7030` 1.7081、`mh_24_168_336` 1.6706、`mh_24_gate168` 1.6542，MH_best = `p28_mh_24_168_7030`；其余三格 `mh_24_168_eq` 1.584（未过 ①②③）、`mh_24_gate336` 1.642（未过 ①②）、`mh_24_168_z100` 1.410（未过 ①②③④⑥）；Track 2 / 3 的 13 个候选没有一个过 ①（0.08% 档 ≥ 1.65；最高的 `ms_blend_28d_reg_d` 1.561，未过 ①②③⑥），MS_best 与 MS_aux 都是空（`K_AI28_AUX` 0 / 13；辅助六项只差一项的 1 个：`ms_lgbm_168h`（未过 换手）；只差两项的 `ms_lgbm_24h_pm`（未过 0.08% 档、0.15% 档））；六格对 `REGIME_D`（1.6438）的配对差（基准档净夏普差 [90% 区间]）全部含 0：`mh_24_168_eq` -0.060 [-0.354, +0.339]、`mh_24_168_7030` +0.064 [-0.169, +0.386]、`mh_24_168_336` +0.027 [-0.229, +0.415]、`mh_24_gate168` +0.010 [-0.043, +0.130]、`mh_24_gate336` -0.002 [-0.123, +0.098]、`mh_24_168_z100` -0.233 [-0.641, +0.272]；两格宏观门控与 `REGIME_D` 几乎是同一份账本（`gate168` ρ 绝对值 0.995、`gate336` 0.990），加权的四格 ρ 绝对值 0.747 ~ 0.881；MH_best 的 0.15% 档 1.5317、近 10 折 1.9977、换手 51.99×、种子组极差 0.079、与 T3 的 ρ 绝对值 0.066（参照 `p23_ref_t3_dev`，912 个共同日期）；四场 LightGBM（0.08% 档跨组中位净夏普 / RankIC / 种子组极差 / 年化单边换手）：`base_lgbm_p168` 1.4965 / 0.0915 / 0.451 / 73.0×、`ms_lgbm_24h` 1.1278 / 0.0866 / 0.395 / 58.1×、`ms_lgbm_24h_pm` 0.9848 / 0.0863 / 0.192 / 51.1×、`ms_lgbm_168h` 1.4293 / 0.1210 / 0.076 / 77.5×；三场 GPU 训练（`--workers 3`，21 折 × 9 种子各只跑一次；0.08% 档跨组中位净夏普 / 种子组极差 / 年化单边换手 / 墙钟）：`ms_mlp_24h` 1.0107 / 0.134 / 64.3× / 122 分钟、`ms_mlp_gate` 1.1381 / 0.306 / 75.5× / 122 分钟、`ms_mlp_28d_ablation` 1.1167 / 0.368 / 78.0× / 111 分钟；端到端动态门控 − 纯多周期表征 `ms_mlp_gate − ms_mlp_24h` +0.127 [-0.146, +0.561]，scale_gate 的样本外门控权重 [g24, g72, g168] 中位 0.449 / 0.264 / 0.273（各周期在全部种子 × 折上的范围 [0.204, 0.811]、[0.083, 0.512]、[0.086, 0.498]）；14 维长周期特征在 MLP 侧的纯增量 `ms_mlp_gate − ms_mlp_28d_ablation` +0.021 [-0.456, +0.600]（28 维消融的门控权重中位 0.460 / 0.275 / 0.260）；三场零重训融合 `ms_blend_24h` 0.9228、`ms_blend_gate` 1.0299、`ms_blend_28d_ablation` 1.3985；三个 D 0.5× + `R0_DEF` 格 `ms_blend_24h_reg_d` 1.0862（0.15% 档 0.893、近 10 折 1.788、换手 44.3×、与 REGIME_D 的 ρ 绝对值 0.651）、`ms_blend_gate_reg_d` 1.2826（0.15% 档 1.112、近 10 折 1.521、换手 52.9×、与 REGIME_D 的 ρ 绝对值 0.670）、`ms_blend_28d_reg_d` 1.5607（0.15% 档 1.356、近 10 折 1.814、换手 63.0×、与 REGIME_D 的 ρ 绝对值 0.822）；原生多尺度融合格对 `REGIME_D` -0.361 [-0.847, +0.283]、对 MH_best -0.425 [-0.916, +0.135]（都含 0）；`Q_v3` 条件运行只触发 MH_best 主替换 `p28_q3_mh_replace`（AI 腿换成 `p28_mh_24_168_7030` 的组级预测，1.00× 预算，D 路径 0.5× 与 `R0_DEF` 两个 Regime 键照搬）：近期窗 0.08% 档跨组中位净夏普 2.3377 / 年化 44.72% / 累计 +152.07% / 回撤 -12.04%（基线 `p24_q_regd_10_net` 2.3087 / 42.68% / +143.29% / -11.73%；0.15% 档 2.0318 对 2.0407；理想 Maker 2.4330 对 2.4596），对基线 +0.029 [-0.298, +0.292]；触价回退 Maker `p28_q3_best_mk` 2.3927（对基线触价场 +0.018 [-0.307, +0.294]；Taker 四档与 `p28_q3_mh_replace` 逐位相同）；5 年窗 `p28_q3_best_5y` 1.9427 / +394.36% / -13.58%（早期段 / 近期段 1.5755 / 2.3392；`p26_q_v2_5y` 1.9959 / +415.33% / -12.64%，1.5783 / 2.4139；全期 -0.053 [-0.246, +0.200]、早期段 -0.003 [-0.381, +0.304]、近期段 -0.075 [-0.344, +0.259]）；`p28_q3_ms_replace` / `p28_q3_ms_aux` 未触发、不补跑。五条晋级门禁全过的：没有（`p28_q3_mh_replace` 过 2 / 5（通过 ①、⑤；未过 ②、③、④））——不提名；容量审计回落 `p24_q_regd_10_net`，容量上限 673,551 U；不提名；等待研发团队裁定登记第 4.2 节 K28-1 ~ K28-17 与追加 1 ~ 3 的事项 |
| 阶段二十九（跨市场正交数据源 Batch 3 + 纯规则宏观 / 衍生品择时支柱 D + 跨体制组合层杠铃 + `R1_B3` 跨市场 Regime + 双窗 `Q_v3` 联合大考与容量审计；分支 `feat/p29-cross-market-orthogonal`，**未合并 `main`**） | Track 1 Batch 3 四大免费跨市场数据源采集（FRED / COIN-M / Deribit / DefiLlama，带证据发布）+ 宏面板导出 + 因果审计；Track 2 `src/macro_timing/` 四场 5 年回测 + `K_MACRO29`；Track 3 组合层三个默认关闭的杠铃开关四场 5 年对照 + `K_BARBELL29`；Track 4A `b3_core` 4 列 + `R1_B3` 8 指标：两个零重训格 + 一场 40 维 LightGBM + `K_AI29`；Track 4B / 4C 条件联合运行三场 + 五条晋级门禁 + 容量审计；横向对比 `compare_p29.py` | 已跑完（2026-12-28，已推送、未合并 `main`）：Gate 1 通过（记录在 `9087b23` 上：2890 passed、0 failed、0 error、0 skipped，pytest 31 分 07 秒）；全量档 2,907 passed, 107 skipped，35 分 13 秒（`b1936cb` 的干净检出）；`K_MACRO29` 0 / 4（最佳 `p29_macro_liq_ls` 5 年净夏普 0.620、近期 1.160、换手 4.6×）；`K_BARBELL29` 2 / 4（`Barbell_best` = `p29_t3_barbell_both`：5 年 1.176 对 1.025、早期 0.832 对 0.723、近期 1.542 对 1.344、0.15% 档 1.024 对 0.869、回撤 -12.61% 对 -13.94%）；`K_AI29` 0 / 3（`p29_ai_r1b3_24h` 1.546 对 1.644、`p29_ai_r1b3_mh7030` 1.670 对 1.708、`p29_lgbm_b3_24h` 1.025 对 1.574 稳定退步）；`Q_v3` 只触发 `p29_q3_barbell` / `p29_q3_best_mk` / `p29_q3_best_5y`：`p29_q3_barbell` 近期窗 2.443 对 2.309（+0.134 [-0.002, +0.374]；0.15% 档 +0.195 [+0.022, +0.417]）、触价 Maker 2.517、5 年窗 2.091 对 1.996（+0.095 [-0.001, +0.178]），五条门禁 5 / 5（只描述、不解封）；容量审计对象 `p29_q3_barbell`，容量上限 668,758 U；`N_eff` 3.1433（117 场），第七项观察门槛 0 / 1；执行中途由接替会话完成 Track 4A / 4B（登记追加 4 / 5 写于落盘之后）；等待研发团队裁定登记第 4.2 节 K29-1 ~ K29-23、追加 1 ~ 6 的口径与是否进入盲测解封评审 |
## 3. 收工记录

### 2026-12-28 — 阶段二十九（跨市场正交数据源 Batch 3 / 纯规则宏观·衍生品择时支柱 D / 跨体制组合层杠铃 / `R1_B3` 跨市场 Regime / 双窗 `Q_v3` 联合大考与容量审计；零调参、各只跑一次；分支 `feat/p29-cross-market-orthogonal`，已推送、未合并 `main`）

**任务**：按执行指令 Step 0 → Track 1 ~ 4 → Step 5 一次性自治跑完《Phase 29（15h Flagship）》（`docs/PHASE29_README_GLM_PROMPT.md`）。登记 `docs/PHASE29_REGISTER.md`（第 0 节抄录研发团队裁决与常数，第 4.2 节 K29-1 ~ K29-23 为工程口径，追加 1 ~ 6 在文末）；
独立 AI 线、宏观择时与杠铃对照只用 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`（1,918 天），联合账户只用近期窗 `2023-12-01 ~ 2026-05-31`（913 天）与 5 年窗 `2021-03-01 ~ 2026-05-31`。
硬约束：锁定区零改动、AST 隔离不变（只有 `src/joint/data_ext_adapter.py` 可以导入 `src.data_ext`）、新开关默认关闭且关闭时逐字节零回归、外部响应里封存线之后的记录在内存里截断后才落盘、条件触发的运行不补跑也不漏跑、联合运行串行、全部 Classic（`spot_collateral_ratio: 0.0`）。
封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**执行接替**：原会话在 Track 4A 途中额度用尽，Track 4A 与 Track 4B / 4C 由接替会话在同一检出里完成（`b885ed8` 与一批未提交的联合层改动），原会话恢复后逐项复核、补记登记追加 4 / 5 并提交——这两节的口径条目写在运行落盘之后，登记里如实说明。

**提交**：`b93136d`（Step 0：事前登记）；`10c91ce`（Track 1 Batch 3 采集 / 导出 / 审计 + 登记追加 1）；`4cd2e4a`（Track 2 `src/macro_timing/` 四场 + 登记追加 2）；`88487e6`（Track 3 组合层三个杠铃开关四场 + 登记追加 3）；`b885ed8`（接替会话：Track 4A `b3_core` / `R1_B3` 两个格 + 一场 40 维 LightGBM）；`52e42d5`（Track 4B / 4C 三场条件联合运行 + 横向对比代码与测试 + 登记追加 4 / 5）；`9087b23`（第一份 Gate 1 记录生成的报告通读后的呈现修正与测试——Gate 1 记录所在的提交）；`b1936cb`（由 Gate 1 记录生成的正式横向对比、容量审计与 Batch 3 审计重生成；入库复现用例与全量档在它的干净检出上跑出）；最后是文档提交（本节、`AGENTS.md` 阶段二十九段落与登记追加 6）。

**结果**（`reports/joint/phase29_cross_market_orthogonal/comparison.{md,json}` 与 `capacity_audit.{md,json}`，登记追加 1 ~ 6）：

- Track 1：四个零 API Key 源全部落盘、无降级——FRED 6 个单元 9,949 行、COIN-M 474 个归档 308,627 行（全部与 `.CHECKSUM` 核对一致）、Deribit 158 页 112,302 行、DefiLlama 4 个单元 12,727 行，采集共 336 秒；宏面板 56,232 行 × 52 列，逐列因果证明 `max(available_time − t) = 0` 毫秒；候选特征列对 28 维同源特征的最大 |Spearman| 前三 `eth_q_front_basis_ann` 0.675、`btc_q_front_basis_ann` 0.674、`btc_q_next_basis_ann` 0.665，最正交的是 `us10y_chg_30d`（0.071）、`vix_chg_20d`（0.171）、`dxy_chg_30d`（0.216）；高收益信用利差只有 `2023-12-26` 起的观测（开发窗内有限值占比 37.8%）。
- Track 2：`K_MACRO29` 0 / 4——`p29_macro_liq_ls` 5 年 0.08% 档净夏普 0.620 / 近期 1.160 / 换手 4.6×（3 / 5）、`p29_macro_liq_lo` 0.527 / 1.049 / 3.8×（3 / 5）、`p29_macro_deriv_curve` 0.187 / 0.331 / 4.7×（2 / 5）、`p29_macro_hybrid_trend` 0.373 / 0.729 / 7.3×（2 / 5）；与 `REGIME_D` / `p26_t3_5y` 的 |ρ| 都 ≤ 0.287，差的是 5 年夏普（门槛 0.90）与 0.15% 档（门槛 0.75）；`macro_leg` 不接入。
- Track 3：`K_BARBELL29` 2 / 4，`Barbell_best` = `p29_t3_barbell_both`（早期 0.832 / 近期 1.542 / 5 年 1.176 / 0.15% 档 1.024 / 回撤 -12.61% / 卡玛 1.251；基线 `p26_t3_5y` 0.723 / 1.344 / 1.025 / 0.869 / -13.94% / 1.000），`p29_t3_barbell_oi` 1.140 也 4 / 4，`p29_t3_barbell_cta` 1.048（1 / 4）、`p29_t3_tradfi_guard` 1.053（3 / 4）；改善主要来自被 DVOL 门控改写的 OI_Rev 腿。
- Track 4A：`K_AI29` 0 / 3——`p29_ai_r1b3_24h` 1.5457 对 `REGIME_D` 1.6438（-0.098 [-0.171, +0.075]；与 `REGIME_D` 的 |ρ| 0.993）、`p29_ai_r1b3_mh7030` 1.6700 对 `p28_mh_24_168_7030` 1.7081（-0.038 [-0.138, +0.045]）、40 维 LightGBM `p29_lgbm_b3_24h` 1.0248 对 `p23_lgbm_pm` 1.5741（-0.549 [-0.798, -0.128]，稳定退步；RankIC 0.0905 对 0.0917、种子组极差 0.429）；两个 R1_B3 格换手 55.1× / 53.2×、极差 0.056 / 0.154 都过线，差的是 ③ 近 10 折（1.879 / 1.857 < 2.00）与 0.15% 档。
- Track 4B / 4C：`Q_v3` 条件运行只触发 `p29_q3_barbell`（`Q_v2` 规则腿换用 `Barbell_best` 的三个开关，AI 腿原样 = `REGIME_D`）：近期窗 0.08% 档跨组中位净夏普 2.4431 / 年化 43.37% / 回撤 -11.57%（基线 `p24_q_regd_10_net` 2.3087 / 42.68% / -11.73%），对基线 +0.134 [-0.002, +0.374]（证据不足；0.15% 档 2.2354 对 2.0407：+0.195 [+0.022, +0.417]、理想 Maker 2.5806 对 2.4596：+0.121 [-0.013, +0.356]）；触价回退 Maker `p29_q3_best_mk` 2.5170（对基线触价场 2.3750：+0.142 [+0.003, +0.373]；四个 Taker 档与胜出候选逐位相同）；5 年窗 `p29_q3_best_5y` 2.0910 / +444.95% / -12.67%（早期段 / 近期段 1.5866 / 2.6025；`p26_q_v2_5y` 1.9959 / +415.33% / -12.64%，1.5783 / 2.4139；全期 +0.095 [-0.001, +0.178]、早期段 +0.008 [-0.070, +0.075]、近期段 +0.189 [+0.032, +0.372]）；`p29_q3_macro` / `p29_q3_r1b3` / `p29_q3_full` 未触发、不补跑。五条晋级门禁全过的：`p29_q3_barbell`（5 / 5——① 2.4431 / 43.37%；② -11.57%、卡玛 3.747 对 3.639；③ 2.2354 / 触价 2.5170；④ 5 年 2.0910、早期段 1.5866 ≥ 1.5283；⑤ 最低保证金率 37.63%、降杠杆 3 次、Gate 1 passed、封存零越界）——只描述，不触发盲测解封。
- Track 4C：对象 `p29_q3_barbell`（g3 组基准档 3,765 笔成交、名义 207.09；成交额与 σ 齐全 3,763 笔），各档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.128 / 1M 0.181，容量上限 668,758 U。
- DSR：试验池 117 场、`n_raw` 351、`N_eff` 3.1433；第七项观察门槛里进池的 `p29_lgbm_b3_24h` 中位集成组 `DSR(N_eff)` 0.9414 未过线（g1 0.9944 过线；`DSR(N_raw)` 0.4246），两个零重训格在子目录、不进试验池。

**通读后的修正**：第一份 Gate 1 记录（`52e42d5`：2888 passed）与由它生成的正式报告通读后发现四处呈现缺陷，报告没有提交、记录作废——三张表表头里未转义的 `|ρ|` 让 GFM 渲染不成表、Track 3 / Track 4A 两张表前缺空行、Q1 正交性「前三」混入诊断列 `binance_btc_fund_24h`（对 28 维里的 `fund_sum_24h` 恒为 1.000）、最低保证金率的跨组中位（37.72%）与中位集成组账块（37.63%，门禁 ⑤ 的口径 K27-13）没有分别标注；两份触发报告的同类表头只重出 `.md`（`trigger.json` 逐字节未变）；接替会话的 Track 4A 落盘复现用例补上 `production_rule_sources` 夹具（读真实 T3 参照，单跑通过、整场失败）；测试新增 GFM 口径的 `assert_gfm_tables`。同类表在阶段二十七（4 张）/ 二十八（1 张）已入库报告里也有，属既有问题，不改历史报告。提交 `4cd2e4a` 的提交说明里「1.5 年外全期夏普 0.620」是笔误，应为「5 年窗全期净夏普 0.620」。

**测试**：Gate 1 记录 `outputs/_gate1/p29.json`（格式 v4，在游离 HEAD 的干净检出 `9087b23` 上实际跑出）：2890 passed、0 failed、0 error、0 skipped，pytest 31 分 07 秒（计划任务 BelowNormal 优先级；应收 / 实跑测试 ID 逐条对账，Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`））；
横向对比与容量审计由该记录在同一次构建里生成；入库复现用例（`tests/test_phase29_compare.py` 的 `historical` 三条）在报告落盘后单独跑过；全量档（计划任务、运行期间仓库不动）：2,907 passed, 107 skipped，35 分 13 秒（`b1936cb` 的干净检出；skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）；日常档 2153 passed, 20 skipped，113 秒（`9087b23`）。

### 2026-12-28 — 阶段二十八（零重训信号层大小周期融合 / 14 维跨尺度长周期特征 / 适度扩容原生多尺度网络 `mlp_multiscale` / 双窗 `Q_v3` 联合大考与容量审计；零调参、各只跑一次；分支 `feat/p28-multiscale-native`，已推送、未合并 `main`）

**任务**：按执行指令 Step 0 → Track 1 ~ 4 → Step 5 一次性自治跑完《Phase 28（15h Flagship）》（`docs/PHASE28_README_GLM_PROMPT.md`）。登记 `docs/PHASE28_REGISTER.md`（第 0 节抄录研发团队裁决与常数，第 4.2 节 K28-1 ~ K28-17 为工程口径，追加 1 ~ 3 在文末）；
独立 AI 线只用 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，联合账户只用近期窗 `2023-12-01 ~ 2026-05-31`（913 天）与 5 年窗 `2021-03-01 ~ 2026-05-31`（1,918 天）。
硬约束：锁定区零改动、AST 隔离不变、新开关默认关闭且关闭时逐字节零回归、条件触发的运行不补跑也不漏跑、GPU 三场严格串行且每完一场即提交推送、联合运行串行、全部 Classic（`spot_collateral_ratio: 0.0`）。
封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**提交**：`0c65f1e`（Step 0：`feat/p27-slow-scale-and-horizon`（`f647218`）以 `--no-ff` 合入 `main`，合并提交的树与 `f647218` 逐字节相同；登记与三份原件）；`ae9159e`（Track 1 信号层大小周期组合与 Track 2 的 14 维跨尺度长周期特征接线）；`666b03f`（Track 1 六格 + 登记追加 1）；`c8c76f7`（Track 3 原生多尺度多头网络 `mlp_multiscale` 的训练接线）；`91b49aa`（Track 3 的三个零重训格与 `K_AI28` / `K_AI28_AUX` 触发判定）；`9da1a43`（Track 2 四场 LightGBM）；`70095bd`（Track 4 条件触发机械判定与条件场配置生成 + 登记追加 2）；`210f187`（横向对比模块与入口）；`ba4f3c1`（`p28_ms_mlp_24h`）；`1d40df1`（`p28_ms_blend_24h` + 格）；`d68dbb5`（`p28_ms_mlp_gate` + 融合 + 格）；`011f665`（`p28_ms_mlp_28d_ablation` + 融合 + 格 + `trigger.json` + DSR 体检重生成）；`f2f25e2`（Track 4 三场联合运行、配置索引与 `P28_JOINT_CONFIGS`）；`c803248`（横向对比在真实落盘数据上干跑后的修正）；`7791b68`（Ruff 清零——代码最终提交，Gate 1 记录所在的提交）；`48870f1`（由 Gate 1 记录生成的正式横向对比与容量审计；入库复现用例与全量档在它的游离检出上跑出）；最后是文档提交（本节、`AGENTS.md` 阶段二十八段落与登记追加 3）。

**结果**（`reports/joint/phase28_multiscale_native/comparison.{md,json}` 与 `capacity_audit.{md,json}`，登记追加 1 ~ 3）：

- Track 1：六格对 `REGIME_D`（1.6438）的配对差（基准档净夏普差 [90% 区间]）全部含 0：`mh_24_168_eq` -0.060 [-0.354, +0.339]、`mh_24_168_7030` +0.064 [-0.169, +0.386]、`mh_24_168_336` +0.027 [-0.229, +0.415]、`mh_24_gate168` +0.010 [-0.043, +0.130]、`mh_24_gate336` -0.002 [-0.123, +0.098]、`mh_24_168_z100` -0.233 [-0.641, +0.272]；两格宏观门控与 `REGIME_D` 几乎是同一份账本（`gate168` |ρ| 0.995、`gate336` 0.990），加权的四格 |ρ| 0.747 ~ 0.881；MH_best 的 0.15% 档 1.5317、近 10 折 1.9977、换手 51.99×、种子组极差 0.079、|ρ| T3 0.066（参照 `p23_ref_t3_dev`，912 个共同日期）；`K_AI28` 过线（3 / 19）——过线的三格全是 Track 1：`mh_24_168_7030` 1.7081、`mh_24_168_336` 1.6706、`mh_24_gate168` 1.6542，MH_best = `p28_mh_24_168_7030`；其余三格 `mh_24_168_eq` 1.584（未过 ①②③）、`mh_24_gate336` 1.642（未过 ①②）、`mh_24_168_z100` 1.410（未过 ①②③④⑥）；Track 2 / 3 的 13 个候选没有一个过 ①（0.08% 档 ≥ 1.65；最高的 `ms_blend_28d_reg_d` 1.561，未过 ①②③⑥），MS_best 与 MS_aux 都是空（`K_AI28_AUX` 0 / 13；辅助六项只差一项的 1 个：`ms_lgbm_168h`（未过 换手）；只差两项的 `ms_lgbm_24h_pm`（未过 0.08% 档、0.15% 档））。
- Track 2：四场 LightGBM（0.08% 档跨组中位净夏普 / RankIC / 种子组极差 / 年化单边换手）：`base_lgbm_p168` 1.4965 / 0.0915 / 0.451 / 73.0×、`ms_lgbm_24h` 1.1278 / 0.0866 / 0.395 / 58.1×、`ms_lgbm_24h_pm` 0.9848 / 0.0863 / 0.192 / 51.1×、`ms_lgbm_168h` 1.4293 / 0.1210 / 0.076 / 77.5×；同隔离带对照 `ms_lgbm_24h − base_lgbm_p168` -0.369 [-1.013, +0.331]。
- Track 3：三场 GPU 训练（`--workers 3`，21 折 × 9 种子各只跑一次；0.08% 档跨组中位净夏普 / 种子组极差 / 年化单边换手 / 墙钟）：`ms_mlp_24h` 1.0107 / 0.134 / 64.3× / 122 分钟、`ms_mlp_gate` 1.1381 / 0.306 / 75.5× / 122 分钟、`ms_mlp_28d_ablation` 1.1167 / 0.368 / 78.0× / 111 分钟；端到端动态门控 − 纯多周期表征 `ms_mlp_gate − ms_mlp_24h` +0.127 [-0.146, +0.561]，scale_gate 的样本外门控权重 [g24, g72, g168] 中位 0.449 / 0.264 / 0.273（各周期在全部种子 × 折上的范围 [0.204, 0.811]、[0.083, 0.512]、[0.086, 0.498]）；14 维长周期特征在 MLP 侧的纯增量 `ms_mlp_gate − ms_mlp_28d_ablation` +0.021 [-0.456, +0.600]（28 维消融的门控权重中位 0.460 / 0.275 / 0.260）；三场零重训融合 `ms_blend_24h` 0.9228、`ms_blend_gate` 1.0299、`ms_blend_28d_ablation` 1.3985；三个 D 0.5× + `R0_DEF` 格 `ms_blend_24h_reg_d` 1.0862（0.15% 档 0.893、近 10 折 1.788、换手 44.3×、|ρ| REGIME_D 0.651）、`ms_blend_gate_reg_d` 1.2826（0.15% 档 1.112、近 10 折 1.521、换手 52.9×、|ρ| REGIME_D 0.670）、`ms_blend_28d_reg_d` 1.5607（0.15% 档 1.356、近 10 折 1.814、换手 63.0×、|ρ| REGIME_D 0.822）；原生多尺度融合格对 `REGIME_D` -0.361 [-0.847, +0.283]、对 MH_best -0.425 [-0.916, +0.135]（都含 0）。
- Track 4：`Q_v3` 条件运行只触发 MH_best 主替换 `p28_q3_mh_replace`（AI 腿换成 `p28_mh_24_168_7030` 的组级预测，1.00× 预算，D 路径 0.5× 与 `R0_DEF` 两个 Regime 键照搬）：近期窗 0.08% 档跨组中位净夏普 2.3377 / 年化 44.72% / 累计 +152.07% / 回撤 -12.04%（基线 `p24_q_regd_10_net` 2.3087 / 42.68% / +143.29% / -11.73%；0.15% 档 2.0318 对 2.0407；理想 Maker 2.4330 对 2.4596），对基线 +0.029 [-0.298, +0.292]；触价回退 Maker `p28_q3_best_mk` 2.3927（对基线触价场 +0.018 [-0.307, +0.294]；Taker 四档与 `p28_q3_mh_replace` 逐位相同）；5 年窗 `p28_q3_best_5y` 1.9427 / +394.36% / -13.58%（早期段 / 近期段 1.5755 / 2.3392；`p26_q_v2_5y` 1.9959 / +415.33% / -12.64%，1.5783 / 2.4139；全期 -0.053 [-0.246, +0.200]、早期段 -0.003 [-0.381, +0.304]、近期段 -0.075 [-0.344, +0.259]）；`p28_q3_ms_replace` / `p28_q3_ms_aux` 未触发、不补跑。五条晋级门禁全过的：没有（`p28_q3_mh_replace` 过 2 / 5（通过 ①、⑤；未过 ②、③、④））——不提名。
- Track 4C：对象 `p24_q_regd_10_net`（g3 组基准档 3,826 笔成交），各档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.127 / 1M 0.180，容量上限 673,551 U。
- DSR：试验池 116 场、`n_raw` 348、`N_eff` 3.1348；第七项观察门槛里中位集成组 `DSR(N_eff)` ≥ 0.95 的训练 / 融合场 6 / 10、三个集成组全过 4 / 10。

**测试**：Gate 1 记录 `outputs/_gate1/p28.json`（格式 v4，在游离 HEAD 的干净检出 `7791b68` 上实际跑出）：2787 passed、0 failed、0 error、0 skipped，pytest 28 分 53 秒（计划任务 BelowNormal 优先级；应收 / 实跑测试 ID 逐条对账，Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`））；
横向对比与容量审计由该记录在同一次构建里生成；入库复现用例（`tests/test_phase28_compare.py` 的 `historical` 三条）在报告落盘后单独跑过；全量档（计划任务、运行期间仓库不动）：2,800 passed, 107 skipped，30 分 3 秒（`48870f1` 的游离检出；skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）。

### 2026-12-27 — 阶段二十七（慢周期量纲修复 / 量纲对齐 168H MLP 与 336H 周期探顶 / 闲置保证金机会型 Carry / 双周期 `Q_v3` 双窗大考与容量审计；零调参、各只跑一次；分支 `feat/p27-slow-scale-and-horizon`，已推送、未合并 `main`）

**任务**：按执行指令 Step 0 → Track 1 ~ 4 → Step 5 一次性自治跑完《Phase 27（8h Campaign）》（`docs/PHASE27_README_GLM_PROMPT.md` v1.0）。登记 `docs/PHASE27_REGISTER.md`（第 0 节抄录常数与验收口径，第 4.2 节 K27-1 ~ K27-15 为工程口径，追加 1 ~ 3 在文末）；
独立 AI 线只用 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，联合账户只用近期窗 `2023-12-01 ~ 2026-05-31`（913 天）与 5 年窗 `2021-03-01 ~ 2026-05-31`（1,918 天）。
硬约束：锁定区零改动、AST 隔离不变、新开关默认关闭且关闭时逐字节零回归、条件触发的运行不补跑也不漏跑、联合运行串行、训练期间不跑其他 GPU 任务。
封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**提交**：`9faefc7`（Step 0：`feat/p26-slow-statarb-carry`（`fea659b`）以 `--no-ff` 合入 `main`，合并提交的树与 `fea659b` 逐字节相同；从它切出分支）；`c6d263d`（登记与三份原件）；`0d34947`（Track 2 工程底座：六份配置，门槛按 √(H/24) 对齐）；`028ee24`（两场 336H LightGBM）；`5ac74a0`（Track 1 工程底座：`trading.pred_ema_halflife_days` 因果预测平滑、`Cell27` 与 `K_SLOW27` 判定）；`464c420`（Track 1 八格）；`20dddd4`（Track 3 三场与 `K_CARRY_IDLE`）；`0072ccf`（周期定律总表按任务书引用序列取主干）；`7841d33`（横向对比在真实数据上跑通前的四处修正、`slow_ai` 腿的解析核对 / 合成冒烟）；`4138a39`（代码最终提交：Track 2 六场与四格、`K_SLOW27`、Track 4 的 `p27_q3_best_mk`、横向对比在真实数据上干跑后的修正、配置索引与登记追加 2——Gate 1 记录所在的提交）；`cf3c788`（由 Gate 1 记录生成的横向对比与容量审计；全量档在它的游离检出上跑出）；最后是文档提交（本节、`AGENTS.md` 阶段二十七段落与登记追加 3）。

**结果**（`reports/joint/phase27_slow_scale_and_horizon/comparison.{md,json}` 与 `capacity_audit.{md,json}`，登记追加 1 ~ 3）：

- Track 1 / 2：`K_SLOW27` 不过线（0 / 18）——带因果预测平滑的三格换手 21.1× ~ 25.2×（上限 45×）、其余九格 40.2× ~ 85.6×；只差一条的是 `p27_h336_mlp_28`（1.375，未过 ④）、`p27_h168_blend_sqrt_ema3`（1.218，未过 ⑤）；只差两条的 9 个里 7 个是换手与相关性（`h168_blend_scaled` 1.787、`h336_blend_28` 1.334、`h168_blend_sqrt_d` 1.499、`h168_blend_z100_d` 1.256、`h72_blend_z100_d` 1.410、`h168_blend_scaled_reg_d` 1.634、`h336_blend_reg_d` 1.287），另 2 个（`h168_blend_z125_d`、`h168_blend_z100_ema3`）差夏普；量纲对齐重训的 `p27_h168_mlp_scaled` 对 `p26_h168_mlp_28`：换手 112.4× 对 146.0×、种子组极差 0.146 对 0.098、0.08% 档净夏普 1.175 对 1.202（Δ -0.028 [-0.455, +0.341]）；RankIC 4H 0.0420 → 8H 0.0556 → 24H 0.1030 → 72H 0.1189 → 168H 0.1475 → 336H 0.1737，残差 RMSE 1.67% → 16.37%。
- Track 3：`K_CARRY_IDLE` 不过线——`p27_q3_carry_idle` 近期 0.08% 档跨组中位净夏普 2.3636（基线 2.3087）、累计 +147.80%，5 年窗 `p27_q3_carry_idle_5y` 1.9464 < 1.996 且封顶压缩 76 ≥ 65；合体场 `p27_q3_full` 不触发；只读参考 `p27_q3_carry_pm75_ro` 2.404（封顶压缩 0、最低保证金率 51.63%）。
- Track 4：`Q_v3` 条件运行只落盘 `p27_q3_best_mk`（胜出候选 `p27_q3_carry_idle` 的触价 Maker 核验，触价回退 Maker 2.340）；五条晋级门禁全过的：没有（`p27_q3_carry_idle` 过 2 / 5（通过 ①、⑤；未过 ②、③、④））；容量审计回落到 `p24_q_regd_10_net`，容量上限 673,551 U。
- Track 4C：对象 `p24_q_regd_10_net`（g3 组基准档 3,826 笔成交），各档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.127 / 1M 0.180，容量上限 673,551 U。
- DSR：试验池 106 场、`n_raw` 318、`N_eff` 3.0924；第七项观察门槛里中位集成组 `DSR(N_eff)` ≥ 0.95 的训练 / 融合场 4 / 6、三个集成组全过 4 / 6。

**测试**：Gate 1 记录 `outputs/_gate1/p27.json`（格式 v4，在游离 HEAD 的干净检出 `4138a39` 上实际跑出）：2733 passed、0 failed、0 error、0 skipped，pytest 29 分 2 秒（计划任务 BelowNormal 优先级；应收 / 实跑测试 ID 逐条对账，Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`））；
横向对比与容量审计由该记录在同一次构建里生成；全量档（计划任务、运行期间仓库不动）：2,743 passed, 107 skipped，32 分 41 秒（`cf3c788` 的游离检出；skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed）。

### 2026-12-27 — 阶段二十六（干净版 Carry 10% / 慢周期 72H·168H 异构 AI / 无监督 PCA·OU 统计套利 / 5 年 `Q_v2`·`Q_v3` 大考与容量审计；零调参、各只跑一次；分支 `feat/p26-slow-statarb-carry`，已推送、未合并 `main`）

**任务**：按执行指令 Step 0 → Track 1 ~ 4 → 收口一次性自治跑完《Phase 26 任务规格书 · v2.0（12 小时版）》。登记 `docs/PHASE26_REGISTER.md`（追加 1 ~ 8 在文末）；独立 AI 线 / Carry / 统计套利只用 21 折开发验证窗
`2021-03-01 ~ 2026-05-31`，联合账户只用近期窗 `2023-12-01 ~ 2026-05-31` 与 5 年窗 `2021-03-01 ~ 2026-05-31`，Carry 面板 `2020-07-01 ~ 2026-05-31 23:00 UTC`。硬约束：锁定区零改动、AST 隔离不变、新开关默认关闭且关闭时逐字节零回归、
未过独立门槛的支柱不进 `Q_v3`、条件触发的运行不补跑也不漏跑。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**提交**：`4aec7ed`（Step 0 与登记、原件）、`978bcdf`（Track 2 工程底座）、`4250314`（Track 1 两场与 `K_CARRY26`）、`459b25b`（Track 2 四场 LightGBM）、`b9f3491` / `7ce1297` / `008c294`（Track 3 子包、五场与 Regime 叠加格）、
`5615d5f`（Track 4 底座、h72 MLP 与融合）、`cd595b8`（Track 2 收口）、`0426914`（Track 4A）、`9c34ea1`（口径 K26-17）、`9e44bc0`（Track 4B 收口）、`9defd52`（任务书引用读数的逐项记录与登记追加 7）、
`4657069`（三个入库复现用例的 historical 标记改成 Gate 记录器静态清点认得的装饰器写法；Gate 1 记录所在的最终代码提交）、
`606e658`（由 Gate 1 记录生成的横向对比报告与容量审计；全量档在它的游离检出上跑出）、其后的文档提交。

**结果**（`reports/joint/phase26_slow_statarb_carry/comparison.{md,json}` 与 `capacity_audit.{md,json}`，登记追加 1 ~ 8）：

- Track 1 · 干净版 Carry 10%：`p26_carry_t15_econ10` 早期 +17.63% 对基准 +15.40%、近期 +9.74% 对 +8.35%、
  5 年 +29.09% 对 +25.04%（回撤 -0.23%、缺线强平 0、保证金减半 9 次、最低保证金率 28.36%）；`p26_carry_t20_econ10` 5 年 +29.80% 但回撤 -1.55%、缺线强平 2 次。`K_CARRY26` 过线 → `Track1_best` = `p26_carry_t15_econ10`。
- Track 2 · 慢周期：`p26_h168_blend_28` 0.08% / 0.15% 档净夏普 1.580 / 1.249、近 10 折 1.459、种子组极差 0.425、换手 150.0×（上限 45×）；
  12 个每日调仓的候选换手 96.5× ~ 150.0× 全部超限，只差换手一条的是 `p26_h168_blend_28`（1.580）、`p26_h72_lgbm_pm_reg_d`（1.367）、`p26_h168_blend_reg_d`（1.360）；
  调仓日历格 `p26_h72_blend_s3_reg`（45.3×，0.818）、`p26_h168_blend_s7_reg`（30.3×，0.952） 净夏普不达标。`K_SLOW` 不过线（0 / 14）→ `p26_q3_slow` 不跑。
- Track 3 · 统计套利：最好的 `p26_statarb_ou_pca3_24h` 5 年 0.08% 档净夏普 -0.478（门槛 0.85），五场与叠加格 5 年净夏普 -1.211 / -1.838 / -2.243 / -0.478 / -0.527 / -0.446；与 `REGIME_D` / T3 的 |ρ| ≤ 0.082 / 0.083。`K_STATARB` 不过线（0 / 6）→ `p26_q3_statarb` 不跑、`statarb_leg` 不实现。
- Track 4A · 5 年窗：纯规则参照 `p26_t3_5y` 1.025 / +98.49% / -13.94%；`p26_q_base_a3_5y` 早期 / 近期 / 全期 1.210 / 1.732 / 1.398，
  `p26_q_v2_5y` 1.578 / 2.414 / 1.996（累计 +415.33%、回撤 -12.64%）；
  `p26_q_v2_5y − p26_q_base_a3_5y` +0.598 [+0.144, +0.977]、`p26_q_v2_5y − p26_t3_5y` +0.971 [+0.378, +1.569]；5 年分支柱体检的三分位总账户夏普 1.370 / 0.972 / 0.900。
- Track 4B · `Q_v3`：`p26_q3_carry` 2.289 / 41.52% / -11.47%，`p26_q3_best_mk` 触价 Maker 2.386，`p26_q3_best_5y` 1.935；
  五条门禁过 3 / 5（未过：a、d），`p26_q3_carry − p24_q_regd_10_net` -0.019 [-0.253, +0.122]、`p26_q3_best_5y − p26_q_v2_5y` -0.061 [-0.162, +0.084]。不全过、不提名。
- Track 4C · 容量审计：对象回落到 `p24_q_regd_10_net`（g3 组基准档 3,826 笔成交），五档净夏普衰减 1k 0.006 / 10k 0.018 / 100k 0.057 / 500k 0.127 / 1M 0.180，容量上限 673,551 U。
- DSR：试验池 100 场、`n_raw` 300、`N_eff` 3.0611；第七项观察门槛里中位集成组 `DSR(N_eff)` ≥ 0.95 的训练场 / 融合 7 / 8、三个集成组全过 6 / 8。

**测试**：日常档 1966 passed（文档提交后的树上 144.36 秒，命令行 Normal 优先级；同会话早一次在 `9defd52` 上 105.36 秒）；Gate 1 记录 `outputs/_gate1/p26.json`（格式 v4，在游离 HEAD 的干净检出 `4657069` 上实际跑出）：2693 passed、0 failed、0 error、0 skipped，pytest 25 分 53 秒（计划任务 BelowNormal 优先级），
应收 / 实跑测试 ID 逐条对账，Ruff ok（逐条比对过的既有告警 6 条，全部在锁定区 `src/judge/`）；横向对比与容量审计由该记录在同一次构建里生成；全量档（计划任务、运行期间仓库不动）2,700 passed, 107 skipped，27 分 26 秒（`606e658` 的游离检出）；
skipped 都是按封存红线不读取的 `historical` 复现用例，不计入 passed。

### 2026-12-26 — 阶段二十五（正交新支柱扩张：中市值 Rank 21–55 / 短周期 8H·4H / Carry 5 年扩容 + 多支柱联合统一账户 `Q_v3`；零调参、各只跑一次；分支 `feat/p25-orthogonal-pillars-qv3`，已推送、未合并 `main`）

**任务**：按执行指令 Step 0 → 6 一次性自治跑完《Phase 25 任务规格书 · 正交新支柱扩张与 `Q_v3`》。登记 `docs/PHASE25_REGISTER.md`（追加 1 ~ 2 在文末）；独立 AI 线只用 21 折开发验证窗
`2021-03-01 ~ 2026-05-31`，联合层只用纯开发窗 `2023-12-01 ~ 2026-05-31`，Carry 面板 `2020-07-01 ~ 2026-05-31 23:00 UTC`。硬约束：锁定区零改动、AST 隔离不变、新开关默认关闭且关闭时逐字节零回归、
未过独立门槛的支柱不进联合账户、条件触发的运行不补跑。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**提交**：`d1b3baa`（Phase 24 合入 `main`）、`7da42da`（Step 0 与工程底座、登记与原件）、`72963e2`（五场 LightGBM 与短周期两格、横向对比模块初版、5 年 Carry 面板导出审计）、`49655f9`
（合入 `feat/p25-joint-v3` 的 `extra_ai_legs` 工程）、`d13fe7c`（三场 5 年 Carry 与三段指标）、`d653a59`（中市值六格与 `K_MID`、横向对比模块在真实数据上干跑后的修复、三份配置索引、DSR 体检重生成、
登记追加 1；Gate 1 记录所在的最终代码提交）、`78c02ec`（由 Gate 1 记录生成的横向对比报告；全量档在它的游离检出上跑出）、其后的文档提交。

**结果**（`reports/joint/phase25_orthogonal_pillars/comparison.{md,json}`，登记追加 1）：

- Track 1 · 中市值 Rank 21–55：币池预检 63 个月、成员中位 35、与 Top-20 交集合计 0；`p25_mid_lgbm_28` 0.10% 档净夏普 0.314 / 近 10 折
  -0.066 / 换手 79.0×，`p25_mid_lgbm_pm`（36 维）-0.171；四个 D / Regime 叠加格 0.304 / 0.288 / -0.156 / -0.186（相对各自来源训练场的差 -0.010 / -0.027 / 0.015 / -0.014；高于来源的只有 `p25_mid_pm_d`，仍为负）；两个 1,000 U 离散格净夏普
  0.369 / 0.391（相对连续数量的回撤 -0.054 / -0.077，拒单名义占比跨组中位 0.31% / 1.52%）。`K_MID` 不过线（①②③ 未过）→ 条件 GPU 训练不跑。
- Track 2 · 短周期：`p25_h8_lgbm_28` / `p25_h8_lgbm_pm` / `p25_h4_lgbm_pm` 0.08% 档净夏普 0.414 /
  0.338 / -0.311，最佳格 `p25_short_best_reg_d` 0.607（近 10 折 -0.784、换手 26.3×、|ρ| 0.313）。`K_SHORT` 不过线（①②③ 未过）。
- Track 3 · Carry：`p25_carry_base_5y` / `wide` / `econ` 的 5 年累计净收益 +25.04% / +25.90% / +32.87%；
  `econ` 早期 +20.29%、近期 +10.46% 都高于基准，只差最低保证金率 25.04% < 40%。`K_CARRY` 不过线。
- Track 4 · `Q_v3`：三个门槛都不过线 → 零运行；`extra_ai_legs` 默认关闭，全关零回归。
- DSR：试验池 92 场、`N_eff` 2.9957（去掉本阶段五场是 2.7226）；体检名单 10 条里中位集成组 `DSR(N_eff)` ≥ 0.95 的 10 → 8 条、三个集成组全过的 7 → 2 条。

**测试**：日常档 1936 passed（第三次，经计划任务 BelowNormal 优先级启动，148.58 秒）；Gate 1 记录 `outputs/_gate1/p25.json`（格式 v4，在游离 HEAD 的干净检出 `d653a59` 上实际跑出）：
2619 passed、0 failed、0 error、0 skipped，pytest 29 分 36 秒（计划任务 BelowNormal 优先级），应收 / 实跑测试 ID 逐条对账，Ruff ok；横向对比由该记录生成（约 12 秒）；全量档（计划任务、运行期间仓库不动）
2,622 passed, 107 skipped，30 分 4 秒（`78c02ec` 的游离检出；计划任务 BelowNormal 优先级）；107 个 skipped 都是依赖越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed。

### 2026-12-26 — 阶段二十四（联合统一账户 `Q_v2`、跨支柱内部轧差、规则体制体检与横截面注意力探索；零调参、各只跑一次；分支 `feat/p24-joint-v2-and-cs-attn`，已推送、未合并 `main`）

**任务**：按执行指令 Step 0 → 6 一次性自治跑完《Phase 24 任务规格书 · 联合统一账户 `Q_v2`、跨支柱内部轧差、规则体制体检与横截面注意力探索》的四条线并推送分支。登记 `docs/PHASE24_REGISTER.md`（追加 1 ~ 10 在文末）；独立 AI 线只用 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，联合账户与规则腿只用纯开发窗 `2023-12-01 ~ 2026-05-31`（913 天）。硬约束：锁定区与 `src/indep_ai/dataset.py` / `models_mlp.py` 零改动、AST 隔离不变、新开关默认关闭且关闭时逐字节零回归、条件触发的运行不触发不跑。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**提交**：`357ab8d`（登记与原件）、`8fee5a4`（Track 0）、`8a97e54` / `a4bcef3`（Track 1A 引擎与六格）、`f6ecc51` / `58e162b`（Track 1B 模型与落盘）、`832f5f3`（Track 2）、`6d9fc28`（合入 `origin/main`）、`cc9387c` / `5cc1411`（Track 3 代码与六场落盘）、`2945ea7`（横向对比模块、入口、对比测试与配置索引；Gate 1 记录所在的最终代码提交）、`cb6874c`（横向对比报告；全量档在它的游离检出上跑出）、其后的文档提交（登记追加、AGENTS / PROGRESS 与全量档数字）。

**结果**（`reports/joint/phase24_joint_v2_and_cs_attn/comparison.{md,json}`，登记追加 2 ~ 8）：

- Track 0 · 训练内回放剥离 `execution_watch`：逐位等价（合成面板上开 / 关两遍的测试段预测、并行选轮预测、验证损失与梯度诊断最大绝对差 0.0；样本外评估照常带观测）；真实数据耗时审计 +29.8%（开 0.0528 / 关 0.0407 秒每块，36 个时间块、13,985 个决策样本、10,158 笔成交，四遍回放的成交与账本逐位相同）。
- Track 1A · 资金级 50 / 50 内部轧差融合（净夏普 / 种子组极差 / 近 10 折 / 换手）：`p24_cap_28_a` 1.388 / 0.079 / 1.694 / 71.1×、`p24_cap_b2_a` 1.508 / 0.447 / 2.184 / 76.6×、`p24_cap_b2_d` 1.569 / 0.342 / 2.247 / 72.2×、`p24_cap_b2_reg_d` 1.608 / 0.312 / 2.325 / 66.6×；1,000 U 两格 1.529 / 1.532（相对连续数量的净夏普回撤 0.039 / 0.037，拒单名义占比 0.19% / 1.14%）。11 个登记对照的全期区间全部跨 0（`Track1A_best − REGIME_D` -0.036 [-0.347, +0.453]、`− REGIME_A` -0.072 [-0.409, +0.378]）。K8 不触发 → `p24_q_capb2_10_net` 没有跑。G2 六项：Gate 1 记录落盘前四个连续数量格对两套参照都是 0 个全过（`p24_cap_28_a` 两套都只差 Gate 1）；记录落盘后 `p24_cap_28_a` 对两套参照都是 6 / 6，进复核名单（只描述）。
- Track 1B · `mlp_cs_attn`：`CS_ATTN` 1.281 / 0.386 / 1.154 / 89.0×，对 `M0_v2` +0.037 [-0.391, +0.369]、对 `G3F3` +0.061 [-0.350, +0.457]（都证据不足），近 10 折 -0.379 / -0.485；与 `L0_v2` 的日收益相关性 0.534 对 `M0_v2` 的 0.522；`BL_L_CS` 1.160，对 `BL_28_R1` -0.392 [-0.720, -0.042]（稳定退步）；`CS_REG_D` 1.436，对 `REGIME_D` -0.207 [-0.550, +0.141]；试验池 87 场、`N_eff` 2.7226 没有推破 2.78；三个候选对两套参照都是 0 个六项全过。
- Track 2 · 纯规则体制体检：`p24_t3_reg_cta` 1.228（-0.034）/ 1.057（-0.054）、`p24_t3_reg_dir` 1.222（-0.040）/ 1.052（-0.059），回撤恶化 0.00%；R0_DEF 合成得分三分位的总账户年化夏普 3.82 / 1.38 / 0.30。K16 不触发 → `p24_q_t3reg_regd_10_net` 没有跑。
- Track 3 · 联合统一账户 `Q_v2`（0.08% / 0.15% / 理想 Maker 净夏普，日线最大回撤，最低保证金率）：`p24_q_base_a3` 1.752 / 1.470 / 1.889，-12.74%，37.05%；`p24_q_bl28_06` 1.931 / 1.675 / 2.058，-10.97%；`p24_q_regd_06` 1.927 / 1.702 / 2.082，-11.57%；`p24_q_regd_10` 2.308 / 2.039 / 2.459，-11.73%；`p24_q_regd_10_net` 2.309 / 2.041 / 2.460；`p24_q_regd_10_net_mk` 的 Taker 四档与前者逐位相同、触价 Maker 2.375（-0.085 [-0.128, -0.031]）。相对基线：+0.179 [-0.150, +0.559] / +0.175 [-0.155, +0.556] / +0.556 [+0.015, +1.203] / +0.557 [+0.016, +1.204] / +0.557 [+0.016, +1.204]；内部轧差返还 0.068% 初始净值、全窗 13 个小时有配对（+0.0009 [+0.0005, +0.0015]）。晋级门槛 (a) ~ (d) 五个候选全部通过，(e) 随 Gate 1 记录通过 → 五个候选都是 5 / 5（只描述，不触发盲测解封）。
- 工程：`p24_q_regd_06` 首次启动因三个联合进程同时构建 K18 闸世界内存耗尽而崩溃（`_ArrayMemoryError`，无任何落盘），单独重跑一次（唯一产生落盘的运行）；K18 的两处登记勘误（第一道闸允许不同的第四个键是 `folds.fit_start`；第二道闸在预测源自己的数据世界上核对）；横向对比模块先在合成入库树上把 39 条用例（26 条拒绝路径、2 条触发成立却缺条件场的拒绝、封存核验 25 份输入 / 339 条序列）跑通再落正式报告；入库汇总里 `pillar_regime_audit.json` 的 `meta.*` 与联合汇总的 `data.source` 记绝对本机路径、`p24_mlp_cs_attn` / `p24_blend_lgbm_csattn` 汇总的 `stage` 标签随开关落在阶段十九 / 二十三（数值不受影响，不改写）。

**测试**：日常档（命令行 Normal 优先级，分支检出，剔除 linked worktree 的既有环境失败 1 条）1885 passed、103.36 秒；Gate 1 记录 `outputs/_gate1/p24.json`（格式 v4，在游离 HEAD 的干净检出 `2945ea7` 上实际跑出）：2566 passed、0 failed、0 error、0 skipped，pytest 1,581.24 秒（26 分 21 秒；计划任务 BelowNormal 优先级），应收 / 实跑测试 ID 逐条对账，Ruff 恰好只有锁定目录既有的 6 条 B905；全量档（`cb6874c`，计划任务、运行期间仓库不动）2568 passed、107 skipped，pytest 1,690.56 秒（28 分 10 秒；计划任务 BelowNormal 优先级）（107 个 skipped 都是依赖登记到 `2026-11-30` 的越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed；比 Gate 1 记录多出的 2 个 passed 是阶段二十三与阶段二十四各自的入库报告复现用例，只在报告落盘后运行）。`tests/test_phase13b_paper_runner.py::test_git_commit_is_read_from_dot_git_without_spawning_a_process` 在 linked worktree 的分支检出上必然失败（`src/paper/model_freeze.py` 从 worktree 的 gitdir 读不到 `refs/heads/<分支>`，返回 `unknown`；锁定区不改），游离 HEAD 上通过，所以记录与全量档都在游离检出上跑。

### 2026-12-25 ~ 26 — 阶段二十三（Batch 2 正交扩维 + 因果 Regime 缩放 + 异构预测融合；零调参、各只跑一次；分支 `feat/p23-batch2-orthogonal-alpha`，已于 2026-12-26 以 `--no-ff` 合入 `main`）

**任务**：研发团队确认登记口径 K1 ~ K15 并下达放行指令后，按 Step 1 → Step 5 正式执行《Phase 23：开发窗合规参照补齐、Batch 2 正交扩维与异构预测融合》。登记 `docs/PHASE23_REGISTER.md`（基线 `4e65805`、裁决 `b778647`，追加 2 ~ 4 在文末）；全部只用 21 折开发验证窗 `2021-03-01 ~ 2026-05-31`。硬约束：锁定区与 `src/indep_ai/dataset.py` 零改动、AST 隔离不变、`src/indep_ai/` 与 `src/data_ext/` / `src/joint/` 双向隔离、新开关默认关闭、绝不解封 `2026-06-01 ~ 2026-11-30`、绝不改写 `outputs/p13a_dev_panels/`。封存盲测集与实盘前瞻封存区一个字节都没有读；没有读写模拟盘账本，没有使用任何交易密钥。

**提交**：`a12b10c`（Step 1：纯开发窗 `T3_ASVOL` 参照导出、Batch 2 开发批面板、Pack P 机械 Pre-Check 准入 3 维）、`cd996af`（Step 2：因果 Regime 缩放开关、Track 0 的 11 格、K4 基准核对、衰减审计、K6 判定）、`1eb7c82` / `a1635bd`（融合场的源预测摘要登记、必跑两场融合配置、Regime 叠加格）、`fc824cc`（LGBM ×3、`src/indep_ai/compare_p23.py`、`scripts/compare_phase23.py` 与对比测试）、`64ee738` / `94846e0`（六时点成本感知 MLP 前两场）、`e421bc8`（MLP 第三场、并行选轮评估 ×3、融合 ×4、Track 1 / 2 的 52 格、复用闸认识融合来源）、`e8a6a12`（Gate 1 记录抓到的两处登记遗漏：模块说明里的联合层路径字面量、`cost_aware` 配置前缀登记缺 `p23_`）、`2d3ab6a`（入库复现用例补生产参照登记册夹具）、`e41f2dd`（配置索引补阶段二十三；Gate 1 记录所在的最终代码提交）、`00d1e98`（横向对比报告与本轮文档）、`3f1b383`（全量档结果）；合并：`main` 上的 `--no-ff` 合并提交 `67e39a8`（父提交 `3f133d9` + `3f1b383`，合并后的树与分支尖相同、锁定区零改动），其后 `74a6008` 归档了此前一直未跟踪的 `docs/PHASE15B_G2_TCN_72H_SPEC.md`；合并后的全量档暴露出纯规则参照登记册的身份缺陷，修复于 `76a4a29`（按提交字节重新登记、加回归用例），本条其后的文档提交记录合并与修复。

**结果**（`reports/indep_ai/phase23_orthogonal_alpha/comparison.{md,json}`，登记追加 2 ~ 4）：

- Track 0 · 因果 Regime 风险缩放：`promotion_rule`（K6 三式）两个模式都放行，胜出 `R0_DEF`（三锚点 ΔSharpe +0.0594 / +0.0321 / +0.1908，均值 +0.0941 对 `R0_SYM` 的 +0.0633；六个配对区间都跨 0、中位增量 +0.0607 > 0，停止判据不成立）。因果衰减：因果滚动分位对全窗事后分位 Spearman 0.7438、同三分位 73.9%；已实现高 − 低夏普差因果只有全窗的约一半（逐账本比值中位 0.548、中位数之比 0.542）。
- Track 1 · 精简正交扩维（九场，0.08% 档跨组中位净夏普 / 近 10 折 / 种子组极差）：LGBM 28 维 1.248 / 1.502 / 0.361、+Pack P 1.277 / 1.770 / 0.304、+Pack P+M 1.574 / 2.283 / 0.449；MLP 28 维 1.244 / 1.533 / 0.099、+Pack P 1.032 / 1.097 / 0.563、+Pack P+M 1.107 / 0.936 / 0.155；并行选轮评估 1.204 / 1.147 / 0.964。配对 Bootstrap：LGBM 上 Pack P+M 对 28 维 +0.326 [-0.036, +0.860]（近 10 折 +0.781 [+0.070, +1.661]），MLP 上 Pack P / P+M 对 28 维 -0.213 [-0.585, +0.143] / -0.138 [-0.559, +0.235]（近 10 折 -0.436 [-1.063, -0.073] / -0.598 [-1.282, -0.225]）。**同一个特征包在两个模型家族上方向相反**；六个候选对两套参照都是 0 个六项全过（`L_PM` 两套都只差种子组极差）。试验池 85 场、`n_raw` 255、**`N_eff` 2.7360——没有突破 2.78**。
- Track 2 · 异构预测级融合（K7 `batch2_blend` 由 LGBM 一侧触发、MLP 一侧回落到 28 维基线；`regime_overlay` 触发，胜出融合 = 主评估最高的 `p23_blend_base_v2_r1`）：28 维 × 28 维 `BL_28_R1` 净夏普 1.552 [1.50, 1.61]、近 10 折 1.862、种子组极差 0.116、换手 64.4×（对左侧 LGBM +0.305 [-0.154, +0.901]、对右侧 MLP +0.308 [-0.110, +0.744]）；带 Batch 2 一侧的两场 1.409 / 1.435，种子组极差 0.611 / 0.552（`L_PM` 自身的极差被带进融合）；Regime 叠加 `REGIME_A` / `REGIME_D` 1.680 / 1.644（对胜出融合 +0.128 [-0.032, +0.267] / +0.069 [-0.092, +0.160]）。16 条登记对照的全期区间都跨 0（近 10 折区间不含 0 的两条都为正：Regime_A − Blend_A +0.210 [+0.015, +0.420]、`BL_B2_R2` 的 D − A +0.285 [-0.007, +0.507]）；「同时击穿夏普、极差与 6 相位下限」四场都不同时成立（`BL_28_R1` 只差 6 相位下限 0.857 < 0.90）。
- 复核提名名单（只描述）：对正式参照 `p13a_base` 是 `BL_28_R1`、`REGIME_A`、`REGIME_D`；对新基线 `G2-0-new` 是 `BL_28_R1`；双参照都过的是 **`BL_28_R1`**。按登记第 5 节第 4 条只写入名单，是否进入盲测解封评审留研发团队书面裁定。
- 观察指标：中位集成组 `DSR(N_eff) ≥ 0.95` 的 12 / 13 场（三个集成组全过 8 场），`DSR(N_raw)` 0 / 13；6 相位下限 ≥ 0.90 的有 `L_PM`、`BL_28_R2`、`BL_B2_R1`、`BL_B2_R2`、`REGIME_A`、`REGIME_D`；1,000 U 的 40 个受限格里拒单名义占比 0.04% ~ 0.40%（上限 1.0%），相对同路径连续数量的净夏普回撤 > 0.10 的只有 `p23_mlp_base_v2_r2` 的两个 10 U 格，事后敞口观测全部覆盖完整；D 路径连续数量相对 A 路径十套预测集全部净夏普上升、换手下降；`L_P` 对纯开发窗 `T3` 参照的 max |ρ| 0.193，贴着 0.20 的上限。
- 工程：两次被闸拒绝的启动都停在第一次写盘之前、零产物（训练后编排脚本拼错 `--blend-preds` 目录名 → 流水线第一道闸拒绝；Track 2 的 22 格被组级复用的完整性闸按单源口径拒绝 → `pipeline.load_reused_groups` 认识融合来源并补端到端回归测试），正式产物各只生成一次；六时点成本感知 MLP 单场 8.7 ~ 9.0 小时（登记按 `p22_r1_six` 外推 4.3 小时；`execution_watch` 占训练内回放 +20% ~ 50%，优先级假设被实测否定，其余未归因）；横向对比的入库复现用例（`historical` 层）在报告落盘后的首跑里暴露出没有申请生产参照登记册夹具（pytest 会话里登记册被合成树夹具换空、T3 相关性被判缺证），报告本身在 pytest 之外逐字节复现，修的是测试。合并后的全量档又暴露一处真缺陷：`p23_ref_t3_dev` 两件入库文件在登记册里的大小与 SHA-256，当初取的是工作区里带 CRLF 的副本，git 里存的是 LF——git 重新检出即 `blocked_source`，任何全新检出上 T3 相关性都会缺证、`BL_28_R1` 不再是双参照 6/6；已按提交字节重新登记并加回归用例（`git cat-file blob` 逐字节核对），入库报告一个字节都没有变。

**测试**：日常档（命令行 Normal 优先级）1812 passed、113 秒（`e421bc8` 上）；最终代码提交 `e41f2dd` 上日常档复测 1812 passed、98 秒。Gate 1 记录 `outputs/_gate1/p23.json`（格式 v4，在 `e41f2dd` 上实际跑出）：官方范围 2453 passed、0 failed / 0 error / 0 skip，Ruff 恰好只有锁定目录既有的 6 条 B905，提交 `e41f2dd` 干净检出（开始、结束与消费三个时点一致），pytest 1,535.88 秒（25 分 36 秒），墙钟 00:33:56 ~ 01:00:02（26 分 06 秒；计划任务 BelowNormal 优先级）；合并前的全量档（分支 `00d1e98`，计划任务、运行期间仓库不动）2,454 passed、107 skipped，pytest 1,478.47 秒（24 分 38 秒），墙钟 01:08:22 ~ 01:33:02（24 分 40 秒）；107 个 skipped 都是依赖登记到 `2026-11-30` 的越窗纯规则参照、按封存红线不读取的 `historical` 复现用例，不计入 passed（登记追加 5）。合并后 `main` 头 `95e1d64` 上 1 failed / 2,452 passed / 108 skipped——登记册身份缺陷（见登记追加 6）；修复 `76a4a29` 后全量档（`main` 头 `76a4a29`，计划任务、运行期间仓库不动）2,455 passed、107 skipped，pytest 1,651.67 秒（27 分 32 秒），墙钟 04:08:01 ~ 04:35:35。用于报告的那次记录运行期间检出干净；此前的四次运行——第一次期间工程侧误改了监视路径内的配置索引 26 秒，已终止；`e421bc8` 上那次抓到 2 个慢档用例失败（两处登记遗漏，修于 `e8a6a12`）；`e8a6a12` 上那次 2453 passed，但报告生成后全量档口径下的入库复现用例首跑失败，记录随 `tests/` 的改动作废；第四次跑到第 8 分钟时终止（配置索引须先于记录提交）——见登记追加 4。

**口径说明与留裁定**（全文见登记追加 4）：MLP 训练内回放是否需要 `execution_watch`、K15 耗时口径按实测更新；融合场汇总里的训练诊断是两侧源运行的合并、只描述；`p23_mlp_pm` 第 0 折两列 DVOL 衍生特征不可估计（DVOL 2021-03-24 起）；衰减比的两个口径（0.548 / 0.542）；K7 的两侧取法；复核提名名单的含义与是否解封评审；是否合并 `main`（已获准并完成，见上）。

**未验证（缺本地输入）**：Linux（WSL2，没有 torch）下本轮新增与触及的测试文件没有运行；1,000 U 受限格的数量步长 / 最小名义 / 保证金档位沿用阶段二十二的情景参数（没有历史生效参数），只是情景诊断。

### 2026-12-24 — 阶段二十二-FIX 返工复验（阻断项 A / B / C / D / E 与测试精简；零模型训练；分支 `fix/p22-engineering-hardening`，不合并 `main`）

**任务**：研发团队对上一轮返工判定「部分通过」，下达《Phase 22-FIX 返工复验与测试精简任务书》：保留修复分支与已入库的 78 格，先修三个阻断项（A 读回不做破坏性恢复、B 发布前核对历史覆盖、C 正式 Gate 记录器），再做验收前置两项（D 每个成本档重算指标、E 来源核验的读取口径），测试精简在同一轮里分开提交、分开计时。逐批的**失败条件 → 修后输出 → 提交 → 命令 → 缺证 → 残余风险**写在 `docs/PHASE22FIX_REWORK2_RECORD.md`（本轮只给摘要）。硬约束（原文）：「所有故障注入只允许在独立临时副本进行。不得向原盘写入试验数据。」「未修前不要在唯一原盘调用可能触发恢复的读取或重建入口。」「继续暂停缺少 T3 证据的相关判定，不从真实跨窗材料现切数据，不改已经入库的 78 格。」「禁止靠多加 `historical`、放宽容差、吞异常或把多条失败合成一个不可定位的大循环换取速度。」「此次验收没有发起合并或正式训练。」全部故障注入都发生在系统临时目录；锁定底座零改动，全部新开关默认关闭，封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读。

**提交**：`adfd73f`（批 1 · A / B / C）、`43a634d`（批 2 · D / E，另含 `compare_p9.py` 行数锁改维护提示）、`92e6729`（批 3 · 测试精简）、`e96405a`（批 3 补 · 必测项存在性核对只做一次全仓静态清点）、`879d9a0`（批 3 补 2 · 模块级夹具建得慢的 17 个测试文件登记 `HEAVY_MODULES`，夹具只建一遍）、`2361867`（批 3 补 3 · Gate 记录器的「已安装插件」断言不再写死 anyio——没有 torch 的 Linux 环境里失败）。

**结果**：

- A / B（`adfd73f`）：读回与只读核对都先过 `assert_readable`，发布日志缺失 / 正式目录不完整一律 `PublicationInterrupted`，目录一个不动；自动恢复只做「验证唯一完整副本 → 原子改名」，清理是独立的 `--cleanup-publication`。发布按每个源的实际唯一键对上一版做反连接，行数相等的换页、带空洞的新版本都不发布（`history_lost`）；`--check-raw` 核对计划 / 状态库 / 清单三方，有失败未解时退出码 3、不输出健康。
- C（`adfd73f`）：pytest 子进程环境去掉 `PYTEST_ADDOPTS` / `PYTEST_PLUGINS` / `PYTEST_DISABLE_PLUGIN_AUTOLOAD`，生效配置入记录；应收清单出自一次带标记的可信收集（`scripts/gate1_collect.py`），与 pytest 自己的反选计数、仓库源码的静态清点三方对账；23 个必测文件的每个应收 ID 都必须实际通过。修前三种情形（环境过滤、反泄漏用例跳过、conftest 收集期反选）的记录都被接受为 Gate 1 = passed（第四种「一条过一条败」原本就拒绝），修后四种全部拒绝。
- D / E（`43a634d`）：带日收益序列的每个成本档都重算展示指标，缺必需指标 / 缺序列即拒绝（真实入库数据 418 条逐档重算与登记逐项相同，修前只核基准档 268 条）；来源核验先比大小再读字节，`reads` / `blocked_because` 如实记账，「没有打开」只在真没打开时说。
- 测试精简：拒单用例 293 → 52 个 worker 秒；三条重建用例 23.7 → 1.3 秒；gpu 分组 703 → 82 条（逐用例体检认定只有 73 条真的碰显卡或起子进程）；一次 Gate 1 档少重复建树约 207 个 worker 秒。批 3 的计时里自查出并修掉两处自己引入的浪费（必测项核对 23 次全仓清点约 60 秒；逐用例迁出后混合文件里模块级夹具被建两遍）。
- 测试记录与耗时：Gate 1 档 2379 passed，1152.42 秒（19 分 12 秒；基线 1350.83 秒；候选提交 `2361867` 上的测试记录 `outputs/_gate1/p22fix_rework2.json`）；全量档 2379 passed, 53 skipped，1185.55 秒（19 分 45 秒；53 个 skipped 都是依赖纯规则参照的 `historical` 复现用例，不计入 passed）；日常档 1744 passed 96.44 秒（基线 87.89 秒、同一时段重测基线 100.05 秒；命令行 Normal 优先级约 67 秒）；Linux（WSL2 Ubuntu-26.04，没有 torch）串行 220 passed / 5 skipped 44.19 秒、并行 220 passed / 5 skipped 18.09 秒。计时口径：经计划任务启动的 pytest 进程是 BelowNormal 优先级，与命令行不可比；同一份基线代码在 12-24 凌晨比 12-23 晚上慢约一成，Gate 1 档没有做同一时段的对照。
- 两个耗时目标都没有达成（日常档 < 30 秒、Gate 1 档 1 ~ 3 分钟）；日常档的用例比基线多 41 条（批 1 ~ 2 的反例回归）。

**缺证与留裁定**（全文见工程记录第 6、7 节）：T3 相关性照旧缺证；负载下 5 条 `test_tampered_markers_are_refused` 失败没有定位；Gate 1 档没有同一时段对照；慢用例换档、gpu 分组登记粒度、计时的优先级口径、`PYTEST_MAX_WORKERS` 缺省值、E 的专用可信来源位置留研发团队裁定；上一轮遗留的 8 条口径没有变化。

### 2026-12-23 — 阶段二十二-FIX 返工（研发团队 GLM 复验清单 11 项，四批；零模型训练；分支 `fix/p22-engineering-hardening`，不合并 `main`）

**任务**：研发团队 GLM 复验报告《Phase22FIX_GLM复验与剩余问题.md》对上一轮工程加固判定「局部修复有效，整轮暂不通过」，给出 11 项返工清单，
按报告第 6 节的顺序执行：先保护数据（01 / 02 / 03）→ 恢复测试可信度（04 / 10）→ 修数据与模型边界（05 / 06 / 07）→ 千 U 执行与缓存（08 / 09 / 11）
→ 交付可独立核对的记录。保留已修代码与 78 格历史对照；暂缓合并主干和 Phase 23 正式训练；无需重跑正式模型。研发团队的指令（原文）：
「恢复期间先不要在唯一原盘运行 `--check-raw`、批量重建或自动修复实验目录。用独立副本核对状态库及其 WAL、已落盘清单、原始文件、Parquet 和
实验完成标记。现有检查命令也会写盘。」——批 1 的全部故障注入只发生在系统临时目录，原盘 `data_ext/` 与 `outputs/` 没有运行任何采集、重建或
`--check-raw`。复现包里的临时插件 `serial_audit.py` 不用于任何正式验收。逐批的**基线失败签名 → 修后结果 → 提交 → 命令 → 环境 → 缺证 → 残余风险**
写在 `docs/PHASE22FIX_REWORK_RECORD.md`（本轮只给摘要）；基线签名取法：`git worktree add --detach` 到各批的父提交，用主检出的 `.venv` 在 worktree 里
跑修后的新测试文件。锁定底座零改动，全部新开关默认关闭，封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读。

**四批提交**：

- **批 1 · 数据保护（`156cf05`，清单 01 / 02 / 03）**：只读 `--check-raw` 此前退出码 0、「核对了 0 项」却报健康，同时建了状态库、建了日志目录、改写了汇总
  → 在建库 / 写日志 / 写汇总之前分流，状态库只经临时副本读；补下载失败的重试此前覆盖了上一版好数据（落盘行数 2 → 1）→ 重建写暂存目录，
  发布前核对文件集合与行数只增不减，切换带发布日志；被改过的格结果（sharpe 99.0）此前经「恢复」拿到了新的完成标记 → 落盘顺序
  源结果 → 生成依据 → 派生 → 完成标记，先验源结果，对不上即隔离。
- **批 2 · 测试可信度（`fcace5e` + `a090b8a`，清单 04 / 10）**：Gate 1 测试记录的官方范围固定为 `-m "not historical"` 加运行选项，应收 / 实跑测试 ID
  逐条对账（另跑一次 `--collect-only`），提交与工作树在开始 / 结束 / 消费三个时点一致且干净，Ruff 与锁定区 6 条既有告警逐条比对（带位置）；
  `tests/conftest.py` 未持锁直接返回（Windows `msvcrt` / 其余 `fcntl`）并加跨进程独占用例；没装 torch 的 Linux 上五个在模块级 `import torch` 的测试文件
  让整次收集 exit 2 → 改成「有则用、没有则记 None」+ `needs_torch`。
- **批 3 · 数据与模型边界（`3f5cfeb`，清单 05 / 06 / 07）**：纯规则来源登记册三道闸（`missing_config_data` → `sealed` → `blocked_source`）与完整日期向量；
  按实际标签跨度切分（`train_schedule.label_reach`；72h 标签 + 72h 隔离带下验证段首小时本应排除的样本）与 D1 严格截止 `t + H < T_test(k)`、冷启动显式回退；
  横向对比输入两道核验（`compare_p22.current_reports`：期望集合来自登记；日收益一对一 `trailing_zero`；指标重算 `fake_sharpe`）。
- **批 4 · 千 U 执行与缓存（`e553554`，清单 08 / 09 / 11）**：默认关闭的 `trading.execution_watch`——连续数量路径也在每个撮合小时全部成交之后、
  资金费结算与盯市之前量一次全账户净 / 总敞口（与离散路径同一时点、同一权益分母），另记覆盖（窗口 / 量过 / 没量）；`exposure_watch_stats(None)`
  各项记 `null`、只有全覆盖才说「0 超限小时」；只读审计 `scripts/audit_phase22_execution_watch.py` 与勘误 01（记录码 `continuous`）。离散 B 路径的
  子仓回分按执行器实际取整差额确定性收口（`allocate_sub_positions(…, step=…)`；有步长时只减仓腿的全平封顶吸附浮点噪声；对账断言没有放宽；
  记录码 `sub_budget`）。折缓存格式 3（主预测 / 并行选轮对照预测 / 逐折训练登记三样内容哈希，写入前与读回同一套校验、单一读口；格式 2 的标记退役
  不再续用；记录码 `cache` / `finite_reordering`）。自查出并修掉四处：全平封顶吸附第一版改变了已入库受限格的数字（限定为仅有步长时生效后，无步长的
  B 受限格成交与返工前逐行相同，那一轮 78 格测量作废重跑）；`test_phase15b_mlp_5m.py` 五个在用例体内才导入 torch 的用例在没装 torch 的 Linux 上失败
  而不是跳过；「结算之前没超、本小时有新开成交」的超限小时没有原因标签（显式记 `new_fill_over`）；勘误与观测报告初稿把只给了合计 / 范围的桶也写成
  「逐个相同」（改成按报告实际给出的粒度分三类计数、标签由数据生成）。

**78 格只读观测重放（清单 08 的测量；三片并行约 21 分钟）**：206 条账本的基准档数字与入库汇总逐项相同（观测不改任何成交），覆盖 9,482,592 小时无缺口。
上一轮验收报告里「不受限的格 0 小时」不是量出来的（`exposure_watch_stats(None)` 的缺省值）：连续数量格 11 格 29 条账本全部有结算之后仍超限的小时——
A 22,997（净 22,796 / 总 201，最长 47 h）、B 6,757（6,588 / 169，21 h）、D 8,406（8,211 / 195，57 h）、C 4,327（4,290 / 37，24 h），
最大越限 0.2495 / 0.0550 / 0.2188 / 0.0995（初始净值 1 上的权重差）；收益率不变核对格 `p22_a_g3f3_k1000_cont` 5,538 小时、最大越限 97.8 U；
受限格 24 个桶与验收报告第 6.3 节逐桶相同。只描述执行引擎的既有行为，不构成对任何策略的判断。历史验收报告原样保留，以勘误 01 为准。

**三层测试与正式 Gate（候选提交 `e553554`，干净检出）**：日常档 1703 passed，58.58 秒（目标 < 30 秒，未达）；Gate 1 档 2329 passed，1342.81 秒（22 分 23 秒；测试记录
`outputs/_gate1/p22fix_rework.json`：官方范围、应收 = 实跑；目标 1 ~ 3 分钟，未达）；全量档 2329 passed, 53 skipped，1340.05 秒（22 分 20 秒；53 skipped 都是依赖纯规则参照的历史复现用例，16 个测试文件，不计入 passed；共 2,382 个用例）；GPU 分组：Gate 1 档与全量档运行期间每 20 秒采样各进程显存（64 + 63 次），持有显存的 python 进程始终只有 1 个（三个 worker 中的一个，独占显存峰值 3,787 MB；整卡含桌面应用峰值约 5.7 GB）；单独的 GPU 用例链（21 个文件、`-n 1`）本轮没有重测计时；Linux（WSL2 Ubuntu-26.04，没有 torch）串行 / 并行各 302 passed / 5 skipped。

**阶段二十二横向对比报告**：用候选提交 `e553554` 上的测试记录重新生成（`uv run python scripts/compare_phase22.py --gate-1 passed --test-record outputs/_gate1/p22fix_rework.json`，约 3 分 51 秒）。与入库版逐项对比（`outputs/_p22fix_records/comparison_regen_diff.txt`）：Gate 1 依据那一行改为测试记录的原文；新增封存核验（86 / 86 份输入的 418 条逐组逐档日收益序列全部实际核验，起止严格 2021-03-01 ~ 2026-05-31）与口径说明 ⑪（输入的两道核验）；**T3 相关性记缺证**（本机唯一的 T3 产物登记到 `2026-11-30`，含封存期、不读取）——G2 第 5 项暂停判定、不计通过，全部候选对两套参照各少计 1 项，**复核名单由 `B-T2` / `R1-db03` 变为空**（两者除第 5 项外全部通过，记在 JSON 的 `decisions.suspended.pending_review`，待合规的 T3 开发窗产物补齐后再生成一次再判；这不是新的绩效结论）；建议停止不变（`R1-db06 − A`、`R2-db06 − A`）。除相关性、判定与 Gate 1 依据相关的字段外，JSON 的其余部分（配对 Bootstrap、各表、时代 / 崩盘 / 相位切片、训练诊断、试验池披露）与入库版逐值相同。Markdown 的建议清单没有把两个待复核的名字写出来，只在 G2 表的「相关性（暂停：缺证）」里体现。

**缺证 / 未验证**：(1) 研发团队 GLM 复验报告原件与复现包不在仓库里；(2) T3 相关性缺证（本机没有合规的开发窗 T3 产物，不读含封存期的文件）；
(3) Linux 环境没有 torch，GPU 链只在 Windows 上实跑；(4) 78 格只做了「只读重放与入库逐项相同」的核对，没有重跑任何格，入库汇总里连续数量格的
`exposure_watch` 缺省值没有改写；(5) 旧折缓存标记的退役只在单测里验证（本轮没有启动任何训练）；(6) `qty_step` 路径在入库格里没有用过，清单 09
只经合成用例验证；(7) GPU 用例链的单独计时本轮没有重测；(8) 全量档的历史复现用例按封存红线跳过、不计入 passed。

**下一步待办**：请研发团队复验本轮四批提交并裁定——(1) 是否合并 `main`、何时启动 Phase 23 正式训练；(2) T3 缺证：是否重跑一场只到 `2026-05-31` 的
`T3_ASVOL`；(3) `trading.execution_watch` 是否设为格落盘的默认；(4) 格式 2 折缓存标记一律退役、不建议离线补写哈希；(5) 下一轮登记带 `qty_step` 的
受限格时先在真实开发面板上静默干跑 B 路径；(6) `tests/test_phase17_compare.py` 的 `compare_p9` 行数锁另给的 40 行额度（纯规则来源登记册只能住在
全仓库唯一允许出现纯规则入库路径的模块）；(7) 连续数量格结算之后同样大量超限对策略判断的含义。封存盲测集与实盘前瞻封存区继续封存。

### 2026-12-23 — 阶段二十二-FIX（纯工程加固与测试套件提速；零模型训练；分支 `fix/p22-engineering-hardening`，不合并 `main`）

**任务**：研发团队任务包（`docs/PHASE22FIX_TASK_SPEC.md`、`docs/PHASE22FIX_README_AND_GLM_PROMPT.md`、`docs/PHASE22FIX_DISK_RECOVERY_AND_PREFLIGHT.md`，随任务下达并已入库 `abceb96`）。
从 `feat/p22-execution-stability @ 4490072` 切出分支，**不自动合并 `main`**（`main` 仍是 `bca47cb`），不启动 Phase 23、不启封盲测。红线：锁定底座
（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）零改动；
`2026-06-01 00:00 UTC` 起的数据 0 字节读取；0 新正式训练、0 重写历史产物、0 策略提名；不为通过检查凭空补成交、不从跨窗文件现切一份充数、不放宽容差、
不把 skipped 计入 passed、不给 `tests/test_anti_leakage.py` 打 `historical`。审计依据 `trading_Phase22_工程复查.md` 没有随任务下达，以规格书里照录的复现根因为准。
执行顺序：先写失败回归测试（在未改动的基线检出上 85 failed / 5 passed，另 8 项失败、1 份是收集错误，日志落盘后才修），再分三批提交修复。
工程验收报告 `reports/engineering/phase22_fix_verification.md`（与策略提名完全分开）。

**P0（阻断项，提交 `3ab7356`）**：

- **P0-1 训练 / 验证严格边界**：`src/indep_ai/train_schedule.py` 新增默认关闭的 `model.params.boundary_version`——`legacy`（缺省）就是锁定的 `dataset.split_indices`、逐位不变；
  `strict_v2` 另丢掉「标签所依赖的最后一根 K 线 `t + H` 不严格早于下一段首根 K 线」的贴边样本（旧口径的验证末时点恰好用到测试首小时的开盘价与整小时成交额）；
  键解析进 `TrainSchedule`、进快照 / 汇总 / 折缓存指纹 / 复用签名，三条训练入口都经 `split_rows` 取行；`dataset.py` 一行不改。
- **P0-2 T3 对照开发窗隔离**：`compare_p9.rule_source_verdict`（只读入库配置快照登记的数据窗口）+ `eval_common.csv_date_bounds`（只读 CSV 首末日期核对物理边界），
  越出 `2026-05-31` 即 `SealedSourceError`、不打开汇总、不读日收益；`rule_reference` 降级为「T3 相关性缺证（无合规开发窗产物）」并把 `correlation_complete`
  记 False（依赖它的门禁暂停判定、不记通过）；`compare_p16` ~ `p22` 同步，`compare_p22` 的 `check_inputs` 另对逐组逐档日收益序列硬核验（日历首末 / 长度 / 重复 /
  缺口 / 乱序 / 有限性 / 复利一致性）并按实际记录计算 `sealed`。**本机唯一的 T3 产物 `p9_ctrl_t3_acct_svol` 登记到 `2026-11-30`**（Phase 6 ~ 9 的四场纯规则参照都一样）：
  本机没有来源可核且物理止于开发窗的 T3 产物，全部对比降级为缺证。对旧结论：Phase 13 ~ 22 各份对比报告里的 T3 相关性数字是在本轮规则之前由含封存期的
  本地逐日净值算出来的，访问记录无法逐次核实——不改写这些报告，只在验收报告追加说明。
- **P0-3 折缓存指纹与读入强校验**：`FOLD_CACHE_FORMAT = 2`，标记文件内写元数据（种子 / 折号 / 行号摘要 / 测试段 / 训练签名），读入时逐折强校验；来源不明的旧标记
  退役到 `fold_cache/legacy_unknown/`、指纹不符的退役到 `stale/`、损坏或半截文件报错；训练签名 / 复用签名并入成本感知交易项与切分版本；
  「冻结预测后换执行参数回放（db03 → db06）」的合法路径保留并标明训练档与评估档；修掉 `load_alt` 形状校验恒拒绝的 bug（合法的并行选轮标记此前一律被拒）。

**P1（执行器、原子落盘与账务核验，提交 `0c779c7` + 修正 `f41d804`）**：

- **P1-1 事后敞口观测**：离散数量成交在全部成交与拒单结算之后逐小时记录实际净 / 总敞口、越限幅度、连续小时与原因（`old_position_over` / `reduce_rejected` /
  `frozen_missing_line` / `cut_infeasible` / `no_new_fill`），只观测、不补成交；逐小时明细另存 `outputs/<run_id>/execution_watch.csv`，格汇总里是 `exposure_watch`。
  复查单的 1,000 U 合成案例（`+150, +100, -60 → +146, +100, -46`，严格 5 U 门槛）：减 4 U 的一腿照旧被拒，观测行记下净敞口 20.4%、越限 4 U。
- **P1-2 反手保证金释放与子仓分摊**：反手单先确认平旧腿可成交、再按释放后的额度审查新腿（原总名义 950 U、权益 1,000 U、保证金率 1 时 `+100 → -80` 的总名义严格 930 U）；
  只减仓离零取整多减的数量按比例分摊，子仓合计严格等于账户实仓（`stepSize = 1` 子仓 `[1, 0]` 目标 `[0.8, 0]` → 严格 0）。**自查回归**：第一版按「严格相等」逐次缩放，
  连续数量下回分的浮点尾数（71,944 次分摊里最大 2.8e-14）也被缩放，第 16 位有效数字的扰动经子仓当前仓位传进之后的指令数量——78 格只读重量的第一遍里
  B 路径 21 个格的基准档数字全部变化（g1 净夏普差最大约 0.09、成交多 72 笔），A / C / D / X 的 57 个格逐位不变；修正为只对实打实的差额收口后，
  `p22_b_g3f3` 的 g1 成交明细与入库逐笔相同（21,274 笔），新增回归测试。
- **P1-3 原子落盘与掉盘恢复**：Batch 2 续传前 `check_raw` 核验每个 ok 单元的原始文件存在、大小与 SHA-256，丢失或损坏只重取受损单元（真实的 `missing` 保留）；
  重建改走临时目录 → 文件数校验 → 封存边界断言 → 原子切换；新增只读入口 `ingest_batch2.py --check-raw`（本地 17,975 个 ok 单元全部完好，11.2 秒）。
  格落盘状态机 `incomplete` / `recoverable` / `completed`：三件套全部写完并校验通过后才原子写完成标记 `_complete.json`，可恢复的格从已有合法账本恢复渲染、不重跑实验。
- **P1-4 `identity_error` 强校验**：逐组逐档强制存在、有限、非负、按账户资金归一化后再比容差（容差不放宽）；7 条拒绝用例。

**P2（干净环境测试 + 分层 + 提速，提交 `53dec7e` / `0b346af` / `5c1d585` / `bb63dfd` / `97437a0`）**：

- `pyproject.toml`：全仓测试不需要 `pytest-asyncio`——移除未声明依赖的配置，`addopts` 显式 `-p no:asyncio`；登记 `xdist_group` 标记后，禁用第三方插件自动加载
  （`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`）时日常档串行 **1549 passed，136.34 秒**。
- `historical` 标记：Phase 4 ~ 21 已结案报告的逐字复现与重型全窗磁盘回放用例共 53 个、16 个文件（依赖同一批纯规则参照的 Phase 20 ~ 22 落盘复现用例同样打标），
  `tests/test_anti_leakage.py` 一个都不打；`tests/landed_paths.needs_rule_sources` 在参照越过封存起点或无法核验时如实跳过，不计入 passed（第一版把 `historical` 与 `skipif` 写成了一个标记、`skipif` 从不生效——Gate 1 档按标记排除所以没有暴露，全量档 47 个失败；`bb63dfd` 修正并加回归测试）。
- `scripts/compare_phase22.py`：`--gate-1 passed` 必须带 `--test-record`，记录由 `--record-tests <路径> -- <pytest 参数>` 在当前干净检出上实际跑出；
  工具不符 / 不是当前 HEAD / 检出有未提交改动 / 有失败 / 没有通过项 / Ruff 有新增告警一律拒绝（退出码 2）。pytest 子进程改用真实文件句柄并无窗口启动（从没有控制台的 pythonw 启动时，只传 `stdin=DEVNULL` 的话
  xdist 给 worker 复制句柄仍会以 `WinError 6` 崩掉，实测两次）。
- `pytest-xdist` + `tests/conftest.py`：会初始化 CUDA 的 21 个测试文件归入同一个 xdist 分组、`--dist loadgroup` 下只由一个 worker 执行（整次运行只有一个 CUDA 上下文）、
  gpu 分组的用例整条持有跨进程独占锁、峰值已分配 ≥ 256 MB 的重用例结束后归还空闲保留段；`PYTEST_MAX_WORKERS` 缺省 3；不屏蔽显卡。
  **偏离任务书**：验收单里的 `-n 6 --dist worksteal` 没有采用——worksteal / load 会把 GPU 用例发给每一个 worker、各建一份 CUDA 上下文，正是把 RTX 3060 6G 占满的路径。
- **计时伪影（自查）**：诊断开关 `PYTEST_GPU_MEM_LOG` 每个用过显卡的用例多花约 2 秒（593 行 ≈ 20 分钟），最初测到的「36 ~ 38 分钟、日常档 350 秒」作废；
  下面的数字都是关掉之后重测的。

**78 个已落盘格的只读重量**（修复后的引擎重放、不落盘；3 个进程约 32 分钟）：**78 个格的基准档与五个成本档数字都与入库汇总逐位相同**，只是汇总里多了 5 个事后敞口的
计数键。事后敞口（三个集成组合计，每格每组 46,032 个撮合小时）：不受限的格当时记为 0 小时（**勘误**：连续数量格并未观测，这个 0 是缺省值——实测见 `docs/PHASE22FIX_ERRATA_01.md`）；A 路径 1,000 U / 5 U 的 5 个格合计 26,058 小时（净 25,872 / 总 188）、
最长 31 小时、最大越限 261 U；不豁免的两个格最长 138 / 240 小时（另有减仓被拒 167 / 200、缺线冻结 234 / 247）；C 每档 4,117 ~ 4,363 小时（最长 24 小时）、
D 每档 8,218 ~ 8,398 小时（最长 57 小时）、B 每档 5,860 ~ 7,649 小时（最长 12 ~ 21 小时）；主要原因都是「旧仓超限 + 本小时没有新开成交」——价格漂移把旧仓推到限外，
而成交之后的复核只看新开成交。这些数字只描述执行引擎的既有行为，不构成对任何策略的判断。

**测试与耗时**（2026-12-23，RTX 3060 6G；修复前取阶段二十二收工记录的串行数字）：

| 档 | 命令 | 修复前（串行） | 修复后 |
| :--- | :--- | :--- | :--- |
| 日常迭代 | `-m "not slow and not historical" -n 3 --dist loadgroup -q` | `-m "not slow"`：1465 passed，118 秒 | 1549 passed，62.11 秒（目标 < 30 秒，未达） |
| GPU 用例链 | 21 个 GPU 测试文件，`-n 1` | — | 701 passed，17 分 51 秒（任何 worker 数下的下界） |
| Gate 1 | `-m "not historical" -n 3 --dist loadgroup -q` | 全量串行：2065 passed, 1 skipped，2,387 秒 | 2127 passed，17 分 19 秒（测试记录 `outputs/_gate1/p22fix.json`，在最终代码提交 `97437a0` 上实际跑出；目标 1 ~ 3 分钟，未达） |
| Gate 1 | 同上，`-n 6`（`PYTEST_MAX_WORKERS=6`） | — | 2125 passed，18 分 14 秒（比最终代码少 2 个用例） |
| 全量 | `-n 3 --dist loadgroup -q` | 2065 passed, 1 skipped，2,387 秒 | 2127 passed, 53 skipped，17 分 20 秒 |

并行运行整次只有一个 CUDA 进程、整卡峰值约 4.8 GB（3 个 / 6 个 worker 与单进程相同，来自单个重用例；桌面应用基线约 0.95 GB）。`uvx ruff check` 只剩锁定区
`src/judge/` 既有 6 条 B905。新增 8 个测试文件 97 个用例：`tests/test_phase22_fix.py`（20）、`tests/test_phase22_fix_boundary.py`（12）、
`tests/test_phase22_fix_fold_cache.py`（25）、`tests/test_phase22_fix_execution.py`（15）、`tests/test_phase22_fix_batch2.py`（6）、`tests/test_phase22_fix_cells.py`（6）、
`tests/test_phase22_fix_gate1.py`（5）、`tests/test_phase22_fix_harness.py`（8），另有 `tests/test_phase22_compare.py` 的 7 条拒绝用例与各历史复现用例的标记 / 伪造树更新。

**未验证（skipped，不计入 passed）**：全量档里按 `needs_rule_sources` 跳过的历史复现用例53 skipped（16 个文件：`test_phase9_indep_ai` 8、`test_phase10_ai_r15` 6、`test_phase11_dual_audit` 9、`test_phase12a_quad_and_tcn` 18，`test_phase13a_ai_upgrade` / `test_phase13a2_precision_upgrade` / `test_phase15a_basis_ls` / `test_phase15b_mlp_5m` / `test_phase16_cost_comparison` / `test_phase17_compare` / `test_phase18_compare` / `test_phase19_compare` / `test_phase19r_rule_screen` / `test_phase20_compare` / `test_phase21_grad_balance` / `test_phase22_compare` 各 1），原因同为「纯规则参照不在开发窗内，按封存红线不读取」（`p9_ctrl_t3_acct_svol` 等四场纯规则参照登记的数据右端 `2026-11-30` 越过开发窗右端 `2026-05-31`）。

**下一步待办**：请研发团队裁定——(1) T3 缺证：是否重跑一场只到 `2026-05-31` 的 `T3_ASVOL`（或认可别的来源）以恢复各对比报告里的 T3 相关性门禁；
(2) 是否用修复后的代码重渲染阶段二十二对比报告（第 ⑤ 项将标为缺证、复核名单与判定随之变化；本轮没有重渲染）；(3) 28 场 × 189 + `S0` 136 个旧折缓存标记在新代码下
整体退役，是否允许一次性离线核验后补写元数据；(4) `strict_v2` 是否设为训练默认；(5) 以 `-n 3 --dist loadgroup` 代替 `-n 6 --dist worksteal`、`PYTEST_MAX_WORKERS` 缺省 3；
(6) 日常档与 Gate 1 档未达耗时目标，是否立项拆分 GPU 文件里不碰显卡的重型用例；(7) 受限格的事后敞口是否补进阶段二十二报告的 ③；
(8) `PYTEST_GPU_MEM_LOG` 每个用过显卡的用例多花约 2 秒，只保留为诊断用途。封存盲测集与实盘前瞻封存区继续封存。

### 2026-12-22 — 阶段二十二（千 U 永续合约执行与 AI 稳定性修复；78 格零训练执行对照 + 一场多时点奖励训练；只提交复核建议）

**任务**：研发团队任务书《Phase22：千 U 永续合约执行与 AI 稳定性修复任务书》（原件 `docs/PHASE22_TASK_BRIEF.md`，格清单 `docs/phase22_matrix.yaml`，常数与验收口径照录在事前登记 `docs/PHASE22_REGISTER.md`；登记在写业务代码之前落盘，开工后只在文末追加；任务书的写作基准是 `d76907d`，实际起点 `bca47cb` 已在登记第 0 节如实写明）。Step 0 先把 `feat/p22a-data-ext-batch2` 以 `--no-ff` 合入 `main`（合并提交 `bca47cb`，快速回归通过后推送），再切出分支 `feat/p22-execution-stability`。四件事：P0-A 预测分歧怎样变成收益分歧（只读、零重训）、P0-B 千 U 账户的离散数量成交、P0-C 冻结预测下的执行对照（B 六时点组合账户 / C 九种子集成 / D 部分调仓）、P1 只做一场新的多时点奖励训练（六时点交易项 + 并行选轮）。全部只用 `outputs/p13a_dev_panels/` 的开发与内部验证池（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 天），资金档严格保持 1,000 / 2,000 / 3,000 USDT，零调参、每格只跑一次；封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；没有读写模拟盘账本、没有使用任何交易密钥；锁定区与 `src/indep_ai/dataset.py` 零改动；目标总敞口上限 1×、单币 15%、净敞口上限 20% 在全部格里与登记逐项核对，没有抬高风险预算；全部新开关默认关闭。

**结论**（`reports/indep_ai/phase22_execution_stability/comparison.{md,json}`；基准档 0.08%、跨集成组中位数；只是复核建议，不构成提名或晋级判定）：

- **① 种子差异主要在哪一步被放大**（P0-A，`src/indep_ai/divergence.py` → `p0a_divergence.{md,json}`，只读约 10 分钟）：四条对象（`G3F3` / `G3F3-db06` / `T2-db06` / `G2-0-new`）的三个种子两两配对做逐决策点对齐，新起段数最多的环节都是「分数过开仓门槛」——种子差异主要在分数过开仓门槛这一步被放大，不在持仓状态本身：`G3F3` 3 / 3 对（这一步占新起段的 66%、分歧天数的 76%、绝对权益差的 74%；组间原始预测相关 0.868 ~ 0.893、对开仓门槛跨越不同的行 16.6% ~ 18.5%，三个种子同一轮早停 1 / 63 个「组 × 折」、最佳轮极差中位 7.0 轮），`G3F3-db06` 3 / 3（70% / 84% / 73%），`T2-db06` 3 / 3（73% / 81% / 79%），`G2-0-new` 2 / 3（61% / 62% / 55%，组间原始预测相关 0.990 ~ 0.993）。把九份单种子预测平均成一条账本（C）之后没有种子组：`C-G3F3` 净夏普 1.356（近 10 折 1.670、年化单边换手 35.7×）、留一组的三个八种子集成极差 0.345；`C-T2` 1.271（1.717、58.7×）、极差 0.310；C 对 A 的配对增量证据不足（+0.000 [-0.367, +0.463] / +0.048 [-0.360, +0.468]）——C 改变的是集成方式，没有改变单种子预测本身的离散。
- **② 统一账户分批执行扣费后改善了多少**（B，`trading.phase_budget`）：没有可判定的改善。连续数量上 B 对同一预测的单账户 A 的三对配对都是证据不足（区间跨 0）：`B-G3F3` 对 `G3F3-db06` 净夏普 1.121 对 1.356、全期净夏普差 -0.235 [-0.531, +0.149]（手续费 0.169 对 0.170，换手 40.2× 对 40.6×）；`B-T2` 对 `T2-db06` 1.282 对 1.224、+0.059 [-0.271, +0.406]（手续费 0.304 对 0.284，换手 72.3× 对 67.7×）；`B-G2` 对 `G2-0-new` 1.328 对 1.162、+0.166 [-0.283, +0.616]。内部净额只减少同一合约上的重复成交：净额成交 517 / 807 / 495 笔，内部抵消 0 次；账户级必要减仓 4575 / 7522 / 3285 笔（名义 10.15 / 24.62 / 10.03）；决策时点目标杠杆最大 1.013 / 1.074 / 1.027、小时末总名义 / 权益最大 1.009 / 1.038 / 1.042；子策略单币权重最大 0.226 / 0.243 / 0.177（全部是 2023-07-13 ~ 14 XRP 跳涨日的价格漂移，见登记追加 4 口径 12 的只读追踪）。B 在 1,000 U 下 5 U / 10 U 的受限格净夏普 1.280 / 1.087（`G3F3`）、1.231 / 1.250（`T2`）、1.319 / 1.355（`G2`），受限对连续 18 个配对全部证据不足。
- **③ 1,000 U 实际有多少订单受阻、哪些仍仅是估算**（P0-B，`src/indep_ai/execution.py` 的 `DiscreteExecution`）：A 路径在 1,000 U、最小名义 5 U 下请求订单 4378 / 6616 / 6490 笔（`G3F3-db06` / `T2-db06` / `G2-0-new`），拒单 31 / 64 / 62 笔（名义占比 0.03% / 0.04% / 0.05%），舍到 0 与阻止都是 0 笔，成交之后复核减仓 29 / 46 / 43 笔、减不动 0 笔；10 U 下拒单 52 / 112 / 166 笔（0.11% / 0.13% / 0.28%）。B 的每份子策略指令只有 1/6 预算，1,000 U 下请求订单 26751 ~ 46138 笔，5 U 拒单 2.45% ~ 4.34%、10 U 拒单 21.70% ~ 38.72%。不豁免（只减仓也要过最小名义）时 A · `G3F3-db06` 拒单 672 / 943 笔、成交之后减不动 28 / 24 笔。受限对连续的 66 个配对里 64 个证据不足、2 个稳定改善（都是 `R1-db06` 的受限格：+0.046 [+0.003, +0.118] / +0.098 [+0.005, +0.155]——不改变它对 A 的稳定退步）、没有稳定退步。连续数量放大到 1,000 U 的核对格与已入库的 1.0 账本逐日收益率一致（最大相对误差 1.1e-15）。最小名义 / 资金档相同的两个受限格（2,000 U / 10 U 对 1,000 U / 5 U，共 10 对）是同一情景的两次独立落盘，逐组基准档日收益逐位相同（最大绝对差 0），报告里逐对标注、不当成两份独立证据。仍然是估算的部分：5 U / 10 U 与豁免 / 不豁免都是人为压力假设，数量步长、最小数量、保证金档位与过滤器的历史生效情况都没有历史参数（`qty_step` / `margin_rate` 为空 = 未模拟）——受阻订单数只是情景诊断，不是真实成交验收；主检验 ②（历史规则完整时的受限 A − 连续 A）缺数据、本轮不执行。
- **④ 多时点奖励与选轮各自带来什么增量**（P1，`configs/indep_ai/p22_r1_six.yaml` / `p22_r2_six.yaml`）：六时点交易项（`R1` 对 `R0`，都是 db03 档）全期净夏普差 -0.028 [-0.326, +0.365]、近 10 折 -0.278 [-0.598, +0.375]，证据不足；`R1` 净夏普 1.192（近 10 折 1.361）、`R0` 1.220（1.640）；交易项带来的可见变化是种子组极差 0.348 → 0.045（只有一场训练的三个集成组，极差不是可配对的统计量）。并行选轮（`R2` 对 `R1`，同一场训练的检查点）+0.179 [-0.063, +0.533]、近 10 折 +0.453 [-0.022, +0.843]，证据不足；`R2` 净夏普 1.371（近 10 折 1.815）、极差回到 0.365。189 次拟合里两种选轮分歧 130 次（68.8%），Huber 选轮中位第 5.0 轮、交易项选轮中位第 6.0 轮，交易项准则在交易项选轮上的改善中位 0.0005。db06 复验档上 `R1-db06` 0.681、`R2-db06` 0.535，对同执行档的 A（`G3F3-db06`）-0.675 [-1.041, -0.184] 与 -0.821 [-1.207, -0.323]，都是登记口径的稳定退步。
- **门槛与建议**：G2 六项核心门槛两套参照并列（正式参照 `p13a_base` 与新基线 `p18_or_g2_0`）——对正式参照六项全过、进入复核名单的只有 `B-T2`（净夏普 1.282；对新基线 4 / 6，未过净夏普提升与种子组极差）与 `R1-db03`（1.192；对新基线 5 / 6，未过净夏普提升）；`B-T2` 只是同一份 `T2-db06` 预测换了一条执行路径、`R1-db03` 对它自己的对照 `R0` 的增量证据不足，两个都只是按登记口径进入复核名单。其余候选对正式参照都是 5 / 6（只差种子组极差一项：`B-G3F3` 0.507、`B-G2` 0.276、`D-G3F3` 0.314、`D-T2` 0.521、`R2-db03` 0.365；`C-G3F3` / `C-T2` 把极差记「不适用」），`R1-db06` / `R2-db06` 4 / 6；对新基线六项全过的没有。第七项观察门槛：`R1-db03` / `R2-db03` 的中位集成组 `DSR(N_eff)` 0.9847 / 0.9941（三个集成组全过 2 / 2），`DSR(N_raw)` 0.7262 / 0.8401；6 相位下限 ≥ 0.90 的是 `C-T2`（0.983）、`D-T2`（0.957）、`R2-db03`（0.904），都只观察、不进判定；试验池扫描口径 72 场、`n_raw` 216、`n_eff` 2.7786（修正口径 71 场、213、2.7909）。**建议保留**（复核名单）：`B-T2`、`R1-db03`；**建议停止**：`R1-db06 − A`、`R2-db06 − A`；**待补数据**：各合约逐时期的最小名义 / 数量步长 / 保证金档位与只减仓豁免的历史生效情况（主检验 ② 与受限格的真实成交验收）、受限格的数量步长 / 最小数量 / 保证金率；实盘前瞻封存区的前向观测按登记留待策略与风控定型之后。登记第 6.5 节的停止条件一个都没有触发；现役路线不因本报告改变。
- **工程上修掉的缺陷**（登记追加 4）：B 引擎在真实开发面板的静默干跑里查出三处缺陷——到期子策略的平仓被 `effective − others` 回减成整个账户的平仓、合并账本的波动缩放记在到期子策略头上、其余子策略未成交的建腿没进复核（合成冒烟世界上恒等式与数量守恒都成立，所以没有暴露）；修复后同一窗口 B 成交 19,144 → 3,942 笔、单相位 B 与 A 仍逐字节相同，没有任何正式格用过有缺陷的引擎。两张延迟补丁脚本硬编码主检出路径、训练中被误打进主检出（发现后立即 `git checkout --` 还原；189 个按折完成标记只有同一个输入指纹）。对比报告初稿里 R0 的「最佳轮中位 / 验证损失中位」显示成「-」、没有披露等价格——都在提交前补上。B 的 21 格分三个互不重叠的 `--cells` 进程落盘（单进程约 4 分钟一格；`p22_b_t2` 在被终止的单进程里算完 g1、没有落盘，重跑结果相同、只落盘一次）。收工全量测试的两处修补：`cells.py` 的三个路径常量按字面写了 `outputs/…`、触发 AST 隔离锁（改成由 `LOCAL_ROOT` 拼出，运行时取值不变）；阶段二十一的落盘复现用例因为 `p22_r1_six` / `p22_r2_six` 入库后试验池从 70 场变成 72 场而对不上——不改写阶段二十一的报告，给 `dsr.scan_dev_runs` 加可选的 `until`，阶段二十一 / 二十二的对比如实声明 `POOL_UNTIL`、试验池只计本阶段及更早入库的运行，之后入库的运行不再改变已入库报告的复现（DSR 历史体检仍全量扫描、每阶段重生成）。
- **与登记口径的出入（登记追加 4，请研发团队确认）**：合并账本的总名义上限按保守复核的既有规则只约束新增（口径 6）；`backtester.fill_quantities` 的对账容差尺度改为该合约累计成交数量之和（口径 7）；C 的九种子重建链实现放在 `cells.py` 而登记写在 `execution.py` 下（口径 3）；B 成交明细 `weight` 列在单张子指令时是子账户视图权重、多张指令净额时是账户单位（口径 10，入库汇总与报告都不读这一列，是否统一并重出明细待裁定）。

**测试与 Gate 1**：`uv run pytest -m "not slow" -q` → **1465 passed, 601 deselected**（118 秒，与同时段的其他会话争用 CPU）；全量 `uv run pytest -q` 第一遍 → 2062 passed、2 failed（2,439 秒）——两项都是收工前才暴露的既有锁（AST 隔离用例与阶段二十一的落盘复现用例，见「工程上修掉的缺陷」），修正后第二遍 → **2065 passed, 1 skipped**（2,387 秒，0 failed；跳过的一项是对比报告落盘前的入库复现用例，报告以 Gate 1 = passed 落盘后单独复跑通过，阶段二十一与 DSR 体检的落盘复现用例同时复跑通过）；`uvx ruff check` 只剩锁定区 `src/judge/` 既有 6 条 B905。新增六个测试文件共 193 个用例：`tests/test_phase22_divergence.py`（32：只读决策钩子、分解恒等式、按登记次序定位首个分歧环节、逐时段对齐与本地账本视图）、`tests/test_phase22_execution.py`（57：离散数量成交引擎的拆单 / 取整 / 最小名义 / 只减仓豁免 / 部分成交 / 成交之后复核 / 缺线顺延 / 未来扰动，以及六时点组合账户的内部净额与单相位退化）、`tests/test_phase22_training.py`（25：六时点损失的梯度方向、`trade_phases` / `select_by_trade` 的解析、逐相位分块回放与连续回放逐位相同、按折完成标记复用与 `--reuse-alt`）、`tests/test_phase22_cells.py`（14：格清单与登记 yaml 逐项一致、格的规则与快照、汇总的 Markdown、合成世界上每个 P0-C 格的冒烟）、`tests/test_phase22_budget.py`（18：净额成交种类、单相位与 A 单相位回放逐字节相同、同合约相反指令的内部净额、受保护基线的纯函数口径、九种子重建链与篡改拒绝）、`tests/test_phase22_compare.py`（47 = 10 快 + 37 慢：伪造入库树上的整份报告、34 种拒绝路径、等价格核对、入口与落盘复现）；另在 `tests/test_dsr.py` 新增试验池 `until` 口径的用例。

**下一步待办**：请研发团队裁定——(1) 登记追加 4 的四处口径（合并账本的总名义上限只约束新增、`fill_quantities` 对账容差尺度、九种子重建链的登记位置、B 成交明细 `weight` 列是否统一成账户单位并重出明细）；(2) `B-T2` 与 `R1-db03` 进入复核名单之后是否复核——两个对各自对照的配对增量都证据不足，`B-T2` 只是同一份 `T2-db06` 预测换了一条执行路径；(3) 主检验 ② 与受限格真实成交验收所需的各合约逐时期最小名义 / 数量步长 / 保证金档位 / 只减仓豁免的历史生效情况；封存盲测集与实盘前瞻封存区继续封存。

### 2026-12-21 — 阶段二十二-A（`data_ext` Batch 2 免费正交数据源采集 + 21 折只读 IC 体检；零模型训练、零调参、不筛选、不提名）

**任务**：研发团队在 Phase 21 的科学证伪结论上裁定——同样的 28 维 OHLCV + 资金费特征上累计 70 场运行（210 条账本）之后 `n_eff` 仍是 2.8049、全部损失 / 执行变体落在 `1.15 ~ 1.41` 的同一条夏普平台期——停止在当前 28 维特征上继续网格搜索 `λ / deadband`，转入分支 B：`data_ext Batch 2` 免费全历史正交数据扩维。事前登记 `docs/PHASE22A_REGISTER.md`（开工前落盘并推送 `7cdf1c8`；任务规格书、源与候选特征清单 `batch2_sources.yaml`、执行指令的原件随任务下达并入库；开工后只在文末追加）。Step 0 先把 `feat/p21-grad-balance`（`4531df890b`）以 `--no-ff` 合入 `main`（合并提交 `d76907d`，快速回归 1293 passed 后推送），再切出分支 `feat/p22a-data-ext-batch2`。采集与审计都只落 `2020-01-01 ~ 2026-05-31 23:00 UTC`（每一处落盘与读入都断言 `max(timestamp) < 2026-06-01 00:00 UTC`），封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；锁定区与 `src/indep_ai/` 零改动；AST 隔离不变（`src/data_ext/` 与 `scripts/data_ext/` 只 import `src.data_ext` 与共享底座，审计对独立 AI 线的 28 维特征 / 币池 / 标签只做文件级的逐位复刻）。

**结论**：

- **采集底座**（`src/data_ext/batch2.py` + `scripts/data_ext/ingest_batch2.py`：`--sources all|premium|coinbase|defillama|deribit`、`--proxy`、`--smoke-test`、断点续传、`--verify-checksums`；零 API Key）：四类免费源落盘 `data_ext/batch2/`（不入库，552 MiB）——源 1 Binance UM `premiumIndexKlines` 1H 月度归档：开发面板出现过的 667 个标的 × 自然月 = 17,502 个归档，直连 5,847 秒，17,500 个 `ok` / 2 个 `missing`（桶里没有 `AIGENSYNUSDT` 2026-04 与 `JUPUSDT` 2024-01 的归档，开发面板对应 40 行）/ 0 个 `failed`，12,488,770 行；源 2 Coinbase Exchange `BTC-USD` / `ETH-USD`：346 页、103,728 行（2020-07-01 ~ 2026-05-31 23:00 无缺口）；源 3 DefiLlama 稳定币全市场日度流通量：1 次请求、3,106 行（2017-11-29 ~ 2026-05-31，响应里封存线之后的行在内存里只按日期截断后才落盘）；源 4 Deribit `BTC` / `ETH` 1H DVOL：128 页、90,960 行（2021-03-24 起无缺口）；三个 REST 源经 `--proxy http://127.0.0.1:7897` 合计 205 秒。每个 `ok` 归档下载时都与桶里的 `.CHECKSUM` 核对 sha256，另以 `--verify-checksums` 逐个复核补记 17,500 / 17,500（2,705 秒，0 不一致、0 取不到）；`_manifest/` 下有逐单元清单与各源摘要（四类源都是「已完整下载并验证」）。
- **只读审计**（`src/data_ext/batch2_reference.py` 逐位复刻独立 AI 线的 28 维表格特征 / 月度成熟 Top-20 币池 / 24H 含资金费标签与截面残差——测试对照原实现最大绝对差 0；`batch2_audit.py` 因果对齐、候选特征、覆盖率与交叉核对；`batch2_stats.py` 正交性、Rank IC、Regime 统计与报告；`scripts/data_ext/audit_batch2.py` 只读入口，`--gate-1` / `--gate-1-note` / `--repo-root` / `--reports-dir`）→ `reports/data_ext/batch2_audit.{md,json}`（约 40 秒）：决策时点每天 00:00 UTC、1,918 天、币池样本 38,360 行、入窗资格成立 38,289 行、带残差标签 38,264 行。
- **(a) 覆盖率与质量**：源 1 配上开发面板 12,468,006 行里的 12,439,449 行（99.8%）。没配上的 28,557 行 = 40 行（没有归档的两个月）+ 28,517 行（归档里没有该小时的 K 线）；后一部分里 27,696 行 `aux_panel` 的溢价列却有值，逐行对回 Batch 1：**全部是 `rest_backfill`**（归档空洞的 REST 定点回补，缺口集中在 2026-05），没有一行是 `monthly`——没有发现桶里的月度归档在 Batch 1 下载之后被重写。两边都有值的 12,439,449 行 close / high / low 最大绝对差 0、Spearman 1；Batch 2 有而 `aux_panel` 没有的行为 0。即：**Batch 2 只重落月度归档，比已入库实验实际用的溢价（归档 + REST 回补）少这 27,696 行**。其余三源在各自预期窗口内 100% 覆盖、无缺口；四个源都没有重复行、乱序行或非有限值；稳健 z > 10 的跳变占比 0.66% / 0.47% ~ 0.52% / 1.45% / 0.86% ~ 1.06%（各自最大的几个跳变在报告里逐个列出）。
- **(b) 因果对齐证明**：边界时点抽样（6 个时点 × 4 个源）与全局核对（7 条序列、全部决策时点 / 样本行）的 `max(available_time − t)` 都是 0；小时频源只取 `[t − 1h, t)` 已闭合 K 线（源 1 因缺线最多滞后 205 小时），DefiLlama 强制滞后一个完整自然日；Deribit 2021-03-24 之前的 4 个特征恒为 NaN，有 DVOL 的决策日占 98.7%。
- **(c) 正交性**（候选对 28 维同源特征的最大 |Spearman|）：`prem_mean_24h` 0.878（对 `fund_sum_24h`）、`prem_range_24h` 0.78（对 `hl_mean_24h`）、`prem_close_1h` 0.61，其余 13 个候选都不超过 0.41（`btc_dvol_level` 0.41、稳定币市值 7 / 30 日变化 0.35 / 0.37，Coinbase 四个 ≤ 0.26，`prem_z_168h` / `prem_chg_24h` 0.20 / 0.16）；三个溢价水平 / 区间特征最像的旧特征自身的 IC 与它们几乎相同（`prem_range_24h` -0.093 对 `hl_mean_24h` -0.104，`prem_mean_24h` -0.024 对 `fund_sum_24h` -0.028）。
- **(c′) 逐币种 21 折截面 Rank IC**（对 `ret_24h_res`，1,917 天；全期 / 2021-03 ~ 2022-11 / 2022-12 ~ 2023-11 / 2023-12 ~ 2026-05，括号里是全期 Newey-West t）：`prem_range_24h` -0.093 / -0.095 / -0.090 / -0.092（-13.7；IC > 0 占 39.5%；21 折全部为负）；`prem_close_1h` -0.026 / -0.056 / -0.023 / -0.006（-4.6）；`prem_mean_24h` -0.024 / -0.052 / -0.014 / -0.008（-3.9）；`prem_z_168h` -0.019 / -0.035 / -0.032 / -0.003（-3.2）；`prem_chg_24h` -0.011 / -0.024 / -0.030 / +0.007（-1.9）。溢价水平类特征的 IC 集中在 2021-03 ~ 2022-11，近 10 折接近 0。
- **(d) 市场级 Regime**（11 个特征，只描述）：对未来 24H BTC 波动率 / 截面离散度的 Spearman 最大的是 `btc_dvol_level` 0.553 / 0.203、`stable_mcap_chg_30d` 0.251 / 0.171、`stable_mcap_chg_7d` 0.205 / 0.190、`btc_dvol_chg_24h` 0.147 / 0.083；对四条策略（`G3F3-db06` / `T2-db06` / `T2` / `C0-seq` 基准档日收益）的 Spearman 都在 ±0.052 以内。全窗三分位的日均值差（高档对低档）最大的是 `btc_iv_rv_spread`（`G3F3-db06` 7.5 对 1.9 bps）、`btc_dvol_chg_24h`（`T2` 10.3 对 2.3 bps）与 `cb_btc_vol_share_24h`（`T2` 1.7 对 7.1 bps，方向相反）；三分位边界用全窗样本，不是可交易的切分。
- **工程上修掉的缺陷**：DefiLlama `available_time` 的 Int32 溢出（单测抓到，三个 REST 源从原始快照重建、零网络请求）；Polars 2.2 在连接键名不同时丢弃右键（孤儿行统计改用显式标记列）；溢价指数可为负却被「非正即坏值」误计（源 1 只计缺失 / 非有限）；边界证明在「此前无记录」时没有报出第一根可用记录；常数特征的三分位没有跳过；`checksum_verified` 没有写进状态表（已修正并补记）；分次 `--sources` 的 `proxy_used` 被最后一次调用覆盖（改为累积）。
- **与登记口径的出入（登记追加 1，请研发团队确认）**：审计代码落成四个模块（登记只列了两个）、Coinbase 每标的 173 次请求（登记写 174）、DefiLlama 的响应整体解码后只按日期截断、11 个市场级特征（登记写 8 个）、源 1 不计「非正」坏值；首轮采集后补的逐单元清单导出与 `.CHECKSUM` 复核补记不改任何数据。
- **顺手修正**：`reports/indep_ai/dsr_audit/summary.{md,json}` 重生成——Phase 21 的对比目录 `reports/indep_ai/phase21_grad_balance/` 在上一轮 DSR 体检之后才出现，落盘复现用例 `tests/test_dsr.py::test_landed_dsr_report_is_reproduced_from_the_landed_runs` 在 `main`（`d76907d`）上本来就对不上（本分支第一遍全量测试里唯一的失败项，与本分支改动无关）；重生成后只多了这一条「未纳入」记录，10 条策略的数字不变。

**测试与 Gate 1**：`uv run pytest -q` 第一遍 → 1,871 passed、1 failed（2,226.55 秒）——唯一失败是 `tests/test_dsr.py::test_landed_dsr_report_is_reproduced_from_the_landed_runs`，原因是 `main` 上入库的 DSR 体检报告落后一个目录（见「顺手修正」），与本分支改动无关，重生成后修正；修正后 `uv run pytest -q` → **1872 passed**（2,148.79 秒，0 failed）；快速回归 `uv run pytest -m "not slow" -q` → **1,319 passed, 553 deselected**（87.15 秒 ≤ 90 秒）；`uvx ruff check` → 只剩锁定区 `src/judge/` 既有 6 条 B905。新增 `tests/test_data_ext_batch2.py`（21 个用例：常数与登记 yaml 逐项一致、封存断言只收封存线之前的记录（4 例）、分页闭区间首尾相接、溢价 / Coinbase / Deribit 解析器、DefiLlama 落盘前按日期截断、as-of 下标指向最后一根已闭合 K 线、溢价特征只用已闭合 K 线、DefiLlama 特征滞后一个完整自然日、参照复刻对 `src.indep_ai` 原实现逐位一致（最大绝对差 0）、新模块的 AST 隔离、离线 `--smoke-test` 走完整条链路、状态词汇与断点续跑（含 `.CHECKSUM` 复核补记）、封存行拒绝落盘、失败单元不阻塞其余单元、策略汇总先过配置快照闸门、统计助手、以及一个 `slow` 端到端用例——合成世界里埋两个已知方向的信号（d − 1 日 23:00 的溢价 → d 日的截面残差收益、d 日 as-of 的 DVOL → d 日的策略收益），走完「落盘 → 审计 → 报告 → 入口脚本」后 IC > 0.3、Spearman > 0.4，落盘数据里混进一行封存线之后的记录即退出码 2、不写报告）。

**下一步待办**：请研发团队裁定——(1) Phase 22-B 把哪些特征并入主面板（候选清单、正交性与 IC 见 `reports/data_ext/batch2_audit.md` 第 3 ~ 5 节；三个溢价水平 / 区间特征与现有特征 |ρ| 0.61 ~ 0.88 且 IC 与最像的旧特征几乎相同，11 个市场级特征与 28 维的 |ρ| 都 ≤ 0.41）；(2) 源 1 并入主面板时用「月度归档」还是「归档 + Batch 1 的 REST 回补」（后者才是已入库实验实际用的那份溢价，多 27,696 行，缺口集中在 2026-05）；(3) DefiLlama 是否再追加发布缓冲（响应里核对不了聚合延迟）；(4) 桶里没有归档的 `AIGENSYNUSDT` 2026-04 与 `JUPUSDT` 2024-01（开发面板 40 行）是否走 REST 补齐；(5) 登记追加 1 的几处口径说明。封存盲测集与实盘前瞻封存区继续封存。

### 2026-12-21 — 阶段二十一（梯度平衡治本：降 `lambda_gross` 压极差 + 多进程训练提速；`--workers` 三层逐位一致；8 个候选都不提名）

**任务**：事前登记 `docs/PHASE21_REGISTER.md`（2026-12-21 开工前落盘并推送；任务书、规格书与 `phase21_matrix.yaml` 的常数逐项抄录，开工后只在文末追加）。Step 0 先把 `feat/eval-dsr`（`a8599ffe11`）以 `--no-ff` 合入 `main`（合并提交 `a4d49be`，1287 项快速回归通过后推送），再从它切出分支 `feat/p21-grad-balance`。研发团队同轮裁决：DSR 试验单元双轨（`n_raw` / `n_eff`）、第七项观察门槛 = 中位集成组 `DSR(N_eff) ≥ 0.95`（只观察、不作一票否决，另报三个集成组全过的个数）、`DSR(N_raw)` 只披露；阶段二十一起的新配置都显式打开统一 P0 执行基线四开关（代码默认仍关闭）；Phase 20 登记第 2.2 节的可导账本口径与 `backtester.fill_quantities` 的对账容差尺度正式确认。起点是 Phase 20 的发现——放大 `lambda_fee` 拉不动费用项 / 预测项的梯度比、税前盈亏项梯度是预测项的 4.2 ~ 4.6 倍、三场训练的种子组极差 0.315 ~ 0.556 没有收窄；本轮在骨架 `p20_t2_c2_f06` 上只降 `lambda_gross`（0.05 / 0.03）并配相近比例的 `lambda_fee`（0.20 / 0.30 / 0.50）。只用开发与内部验证池（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`），封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；锁定区（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）零改动。8 场正式实验各只跑一次、零调参，看到结果后没有改阈值、换种子或追加实验。

**结论**：

- **工程 · `--workers N`**（`scripts/run_phase9_indep_ai.py` 的可选命令行开关，缺省 1、不写 YAML 键；`pipeline.run_indep_ai(..., workers=N)`）：`workers > 1` 且本场有训练（不是 `--reuse-preds`、种子数 > 1）时把 `run.seeds` 按原顺序切成 `min(N, 种子数)` 段、每段一个 `spawn` 子进程（`ProcessPoolExecutor`），子进程只读重建一次样本后调用与单进程循环同一个逐种子函数，写互不重叠的按折完成标记，主进程按原始种子顺序合并后走原有的集成与回放；缺省路径完全不变，多进程运行的汇总多一个 `workers` 键。逐位一致三层核对：(1) 单测——2 折 × 2 种子、`cost_aware` + `short_slope_fixed`，`workers=1` 对 `workers=2` 的整份汇总去掉计时 / 峰值键后逐键相同，CPU 与 CUDA 上逐折预测数组的最大绝对差都是 0，单模型（岭回归）与双树集成两条路径相同，`--reuse-preds` 时打印「`--workers 3` 不生效」、子进程异常在主进程原样重抛；(2) 真实开发面板静默干跑——1 组 × 2 种子（42、1042）× 21 折，`--workers 1` 对 `--workers 2` 的 42 个按折完成标记输入指纹相同、行索引相同、预测数组最大绝对差 0，组级预测 / 基准档账本 / 成交明细 / 资金费事件与反事实文件逐字节相同，汇总去掉计时键后差异路径 0；(3) 三个独立进程在同一份合成面板上的输入指纹相同。实测：每次拟合都是 43 秒左右（计算量不变），2 个子进程把训练墙钟时间大约压到一半（全程 1,878 秒对 1,003 秒，两次干跑有一段同时在跑）；每个训练进程的内存峰值 4.2 ~ 8.1 GB（任务书按约 2 GB / 进程估算偏低），`--workers 3` 约 24 GB，64 GB 里只容得下一场，所以四场顺序执行。
- **Stage 1 · 四场训练**（λ_gross / λ_fee = 0.05 / 0.30、0.05 / 0.50、0.03 / 0.20、0.03 / 0.30；`db03` 执行档 entry 0.0020 / exit 0.0004 / 死区 0.03；各 189 次拟合只跑一次，`--workers 3` 每场 52 ~ 56 分钟）。梯度诊断（189 次拟合的逐折中位数再取中位）：`‖∇gross‖ / ‖∇pred‖` 从 Phase 20 的 4.570 / 4.385 / 4.188（`T1` / `T2` / `T3`）降到 `G5F3` 2.422、`G5F5` 2.155、`G3F2` 1.389、`G3F3` 1.373（登记平衡区 1.3× ~ 2.2×：`G5F5` / `G3F2` / `G3F3` 在区内，`G5F3` 略高于上沿）；`‖∇fee‖ / ‖∇pred‖` 0.266 / 0.366 / 0.167 / 0.234（与 Phase 20 同 λ_f 的 `T1` 0.280 同量级——降 λ_g 不改变费用项）；全局范数裁剪率从 15.8% ~ 31.6% 降到 0.0% ~ 1.8%；`‖∇pred‖` 自身 0.078 ~ 0.083（Phase 20 是 0.079 ~ 0.090）。各自执行档上：`G5F3` 净夏普 1.201、近 10 折 1.363、种子组极差 0.109、年化单边换手 117.8×；`G5F5` 1.323 / 1.289 / 0.343 / 91.3×；`G3F2` 1.290 / 1.322 / 0.579 / 99.7×；`G3F3` 1.220 / 1.640 / 0.348 / 82.2×。**极差没有跟着比值收窄**：平衡区内三场的极差 0.343 / 0.579 / 0.348 都不低于 Phase 20 的 `T3`（0.315），唯一同时达到目标（< 正式参照 0.275）与理想（< 0.18）的是比值落在区外的 `G5F3`。对 Phase 20 的四组配对（全期净夏普差 [90% 区间]）：`G5F3−T2` -0.210 [-0.654, +0.141]；`G5F5−T3` +0.184 [-0.282, +0.504]；`G3F2−T2` -0.121 [-0.604, +0.231]；`G3F3−T3` +0.081 [-0.400, +0.427]——都是证据不足（区间跨 0）。
- **Stage 2 · 四场 `db06` 零重训交叉重放**（复用各自 Stage 1 的组级预测；执行档 entry 0.0030 / exit 0.0006 / 死区 0.06——exit 与 Phase 20 的 `T*-db06`（0.0004）不同，报告在每一处都如实标注；每场约 2.3 分钟）：`G5F3-db06` 净夏普 1.298、近 10 折 1.411、种子组极差 0.526、年化单边换手 56.7×；`G5F5-db06` 0.770 / 0.933 / 0.535 / 39.2×；`G3F2-db06` 0.901 / 1.018 / 0.131 / 46.4×；`G3F3-db06` 1.356 / 1.245 / 0.378 / 40.6×。对 `T2-db06`：+0.074 [-0.430, +0.450]、-0.453 [-0.897, +0.033]、-0.323 [-0.765, +0.087]、+0.132 [-0.391, +0.557]；`db06` 交叉重放增量（对各自的 Stage 1）：+0.097 [-0.392, +0.458]、-0.553 [-0.944, +0.020]、-0.389 [-0.818, +0.042]、+0.136 [-0.275, +0.567]；对新基线 G2-0（P0 重放 1.162）：+0.136 [-0.562, +0.700]、-0.392 [-0.989, +0.295]、-0.261 [-0.872, +0.340]、+0.194 [-0.441, +0.754]（依次 `G5F3` / `G5F5` / `G3F2` / `G3F3` 的 `db06`）——**16 组登记对照全部是证据不足（区间跨 0）**。极差随执行档大幅摆动：`G5F3` 0.109 → 0.526、`G3F2` 0.579 → 0.131、`G5F5` 0.343 → 0.535、`G3F3` 0.348 → 0.378。
- **六项核心门槛（两套参照并列）**：8 个候选没有一个通过（对正式参照 `p13a_base` 0 个、对新基线 `p18_or_g2_0` 0 个；两套参照下 8 个候选的整体判定全部相同）。正式参照（0.963 / 1.286 / 0.275 / 66.9×）：`G5F3` 5 / 6（未过：换手）、`G5F5` 4 / 6（未过：种子组极差、换手）、`G3F2` 4 / 6（未过：种子组极差、换手）、`G3F3` 5 / 6（未过：种子组极差）、`G5F3-db06` 5 / 6（未过：种子组极差）、`G5F5-db06` 4 / 6（未过：净夏普提升、种子组极差）、`G3F2-db06` 5 / 6（未过：净夏普提升）、`G3F3-db06` 5 / 6（未过：种子组极差）；新基线（1.162 / 1.618 / 0.124 / 58.0×）：`G5F3` 4 / 6（未过：净夏普提升、换手）、`G5F5` 4 / 6（未过：种子组极差、换手）、`G3F2` 3 / 6（未过：净夏普提升、种子组极差、换手）、`G3F3` 4 / 6（未过：净夏普提升、种子组极差）、`G5F3-db06` 4 / 6（未过：净夏普提升、种子组极差）、`G5F5-db06` 4 / 6（未过：净夏普提升、种子组极差）、`G3F2-db06` 4 / 6（未过：净夏普提升、种子组极差）、`G3F3-db06` 5 / 6（未过：种子组极差）。与开发期 `T3_ASVOL` 的日收益相关性（重叠窗 2023-12 ~ 2026-05）0.076 ~ 0.117（≤ 0.20）。对正式参照只差一项的候选：`G5F3`（差换手 27.8×）、`G3F3`（差种子组极差 0.073）、`G5F3-db06`（差 0.252）、`G3F2-db06`（差净夏普提升 0.212）、`G3F3-db06`（差 0.104）；对新基线只差一项：`G3F3-db06`（差种子组极差 0.254）。达标只表示通过门槛核对，不构成提名。
- **第七项观察门槛与 6 相位下限**（只观察）：试验池重算为 70 场 × 集成组（`n_raw` 210、`n_eff` 2.8049、`sr_var_daily` 3.056254e-04；期望最大夏普年化按 `n_raw` 0.9290、按 `n_eff` 0.2680）；中位集成组 `DSR(N_eff) ≥ 0.95` 的候选 6 / 8（未过：`G5F5-db06` 0.8743、`G3F2-db06` 0.9255），三个集成组全过的 3 / 8（`G5F3`、`G5F5`、`G3F3-db06`），`DSR(N_raw) ≥ 0.95` 的 0 / 8；Phase 20 锚点 `T2` 0.9955（3 / 3）、`T2-db06` 0.9857（3 / 3）、`T3` 0.9788（3 / 3）。6 相位下限 ≥ 0.90 的候选：没有（最高 `G5F5` 0.858；锚点 `T2-db06` 0.904、新基线 G2-0 1.099）。DSR 历史体检重生成（`reports/indep_ai/dsr_audit/summary.{md,json}`）：体检名单 10 条在 `DSR(N_eff)` 下仍 10 / 10 通过、`DSR(N_raw)` 0 / 10、三个集成组全过 7 / 10（数值随试验池扩大略有移动）。
- **读法与下一步裁决**：梯度平衡假说的两项目标里，「比值回到平衡区」三场做到，「极差收窄」没有随比值出现；加上极差随执行档大幅摆动（`G5F3` 0.109 ↔ 0.526、`G3F2` 0.579 ↔ 0.131），本轮证据不支持「梯度比值失衡是种子组极差的主因」，单一执行档上的极差也不宜当作训练侧 λ 的稳定属性。继续——保留现役路线 `C0-seq`（在 P0 回测器上 0.08% 档净夏普 1.108），统一 P0 执行基线四开关保持默认关闭，不解封盲测集、现役账户不变；停止——降 `lambda_gross` 的四个训练与四个 `db06` 交叉重放都不提名；暂缓——无。实验报告：`reports/indep_ai/phase21_grad_balance/comparison.{md,json}`（`scripts/compare_phase21.py` 只读入库汇总与本地明细，首页四问直答）。全部场次账务恒等式最大误差 3.3e-14（门槛 1e-9），训练内回放恒等式最大误差 2.9e-15。既有告警（不改）：真实面板上 `src/indep_ai/dataset.py:605` 的 `RuntimeWarning: All-NaN slice encountered`（`forward_aux_labels` 的 `mdd_24h`，`np.where` 两个分支都先求值，整行全缺的 low 在 `nanmin` 上告警、而这些行本就被置为 NaN；`dataset.py` 是红线锁定区）。

**测试与 Gate 1**：`uv run pytest -q` 第一遍 → 1,843 passed、1 failed、1 skipped（1,760.22 秒）——唯一失败是阶段十六的配置登记锁 `tests/test_phase16_cost_training.py::test_cost_aware_is_default_off_and_the_four_variants_match_the_registry`（带 `cost_aware` 块的配置名必须落在事前登记的前缀表里，`p21_` 八份是新前缀；按阶段二十同样的写法把 `p21_` 加进 `COST_AWARE_PREFIXES` 并补了八份配置的清单断言，不改任何行为）。修正后 `uv run pytest -q` → **1844 passed, 1 skipped**（1,741.70 秒，0 failed；跳过的 1 项是对比报告落盘前的入库复现用例）；横向对比报告以 `--gate-1 passed` 生成（约 47 秒）后，落盘复现用例 `tests/test_phase21_grad_balance.py::test_landed_p21_report_is_reproduced_from_the_landed_runs` 单跑通过（49.85 秒）；快速回归 `uv run pytest -m "not slow" -q` → **1,293 passed, 552 deselected**（72.54 秒 ≤ 90 秒）；`uvx ruff check` → 只剩锁定区 `src/judge/` 既有 6 条 B905（不在配置里豁免）。新增 `tests/test_phase21_grad_balance.py`（16 个用例：种子切片的连续 / 均衡 / 封顶、`--workers` 只是命令行开关而非配置键、`workers=1` 对 `workers=2` 逐位一致（2 折 × 2 种子、`cost_aware` + `short_slope_fixed`，CPU 与 CUDA 的逐折预测最大绝对差都是 0）、子进程与主进程逐折一致（含按折完成标记的输入指纹）、单模型与双树集成两条路径、`--reuse-preds` 时 `--workers` 不生效、子进程异常在主进程原样重抛；模块登记的矩阵 / 16 组对照 / 门槛逐项与 `docs/phase21_matrix.yaml` 相同、八份配置对照登记与复用来源、对比模块的 AST 隔离；伪造入库树上的整份报告四问、拒绝路径（缺汇总 / 缺参照 / 改规则 / 配置差异 / 恒等式 / 复用来源 / 训练登记 / 阶段 / 封存 / 窗口 / 锚点执行档 / DSR 试验池缺场次 / 折缓存未开 / 明细对不上 / Gate 1 取值）、入口脚本与落盘复现）。

**下一步待办**：请研发团队裁定——(1) 种子组极差的来源没有定位：梯度比值与裁剪率都压下去之后极差仍在 0.11 ~ 0.58 之间、且随执行档摆动；下一轮是按集成组逐折看早停轮与持仓路径的差异（只读诊断），还是把「3 个集成组的极差」当作噪声水平本身来读（1918 天、三条高度同源的账本）；(2) 是否把统一 P0 执行基线（缩放后死区 + 订单复核 + 保守订单复核 + 持空符号修正）设为代码默认（阶段二十 ~ 二十一的全部配置都显式打开它们，代码默认仍是关闭；保守订单复核对现役路线 `C0-seq` 的方向与 Phase 19 相同——同一份冻结预测下 1.227 → 1.108）；(3) 是否把 `--workers` 的多进程并行定为以后正式训练的标准启动方式（缺省仍是 1；每个子进程内存峰值约 8 GB，RTX 3060 6GB 上显存不是瓶颈）；(4) 对正式参照只差一项的 `G5F3`（差换手 27.8×）与 `G3F3`（差种子组极差 0.073）是否值得另立登记做补充对照，还是与 Phase 20 的结论合并（执行档节流换不来净夏普）；(5) 对比报告第 8 节的口径说明（统一 P0 执行基线、两套参照、`T2-db06` 的 exit 与本阶段 Stage 2 不同、第七项观察门槛只观察、`--workers` 只是执行方式）。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区继续封存。

### 2026-12-21 — DSR 评估接入 + Phase 9 ~ 20 只读历史体检（Deflated Sharpe Ratio，Bailey & López de Prado 2014；中位集成组 DSR(N_eff) 10 / 10 通过、DSR(N_raw) 0 / 10）

**任务**：先把 `origin/feat/p20-c2-turnover`（`c32453d7e6`）以 `--no-ff` 合入 `main`（合并提交 `11e46f0`，树与特性分支逐字节相同，全量 `uv run pytest -q` → 1802 passed 后推送），再从 `11e46f0` 切出分支 `feat/eval-dsr`：在独立 AI 线接入 Deflated Sharpe Ratio 评估，并对 Phase 9 ~ 20 的入库运行做只读历史体检。红线：锁定区（`src/judge/`、`src/data/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）零改动；不复写任何历史报告（只新增 `reports/indep_ai/dsr_audit/`）；封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）零读取。零训练、零回测、零调参，全部数字只读自已入库的 `summary.json` 与 `config_snapshot.yaml`；没有新增任何行为开关，也不改任何回测路径，阶段九 ~ 二十的已入库结果不受影响。

**结论**：

- **评估接入**（`src/indep_ai/dsr.py`，本包第 27 个模块；评估函数由 `eval_common.py` re-export，`compare_p9.py` 同步 re-export，模块集合锁 `INDEP_MODULES` 与包的 `__all__` 同步扩展）：全部在**非年化的日频夏普口径**下——`probabilistic_sharpe_ratio`：`PSR[SR*] = Φ((ŜR − SR*)·√(T−1) / √(1 − γ3·ŜR + (γ4−1)/4·ŜR²))`，偏度 γ3 与 Pearson 峰度 γ4 取矩估计，根号里是 Mertens (2002) 的夏普估计方差（正态时退化为 Lo (2002) 的 `(1 + ŜR²/2)/T`），方差项不为正时直接报错；`expected_max_sharpe`：`E[max] ≈ √V·((1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)))`（γ 是 Euler–Mascheroni 常数，`N = 1` 或 `V = 0` 时为 0）；`effective_num_trials`：日收益相关矩阵特征值的有效秩 `N_eff = (Σλ)² / Σλ²`（全部完全相关 → 1，全部正交 → N，等相关矩阵有闭式解）；`deflated_sharpe_ratio`：以 `SR₀ = E[max]` 为基准的 PSR，`N = 1` 时与 PSR 逐位相同。年化净夏普只是 `ŜR × √365`，与锁定裁判层的 `sharpe_of` 逐位一致；正态 / 非正态 / 无定义边界 / `N = 1` 退化 / `N_eff` 边界都有手算核对。
- **试验池**（`summarize_dev_trial_pool`，只读扫描 `reports/indep_ai/*/`）：试验单元 = 一场入库运行 × 一个集成组（入库账本级日收益序列）；纳入 62 场（阶段十三-A2 起 ~ 阶段二十：阶段十三-A2 3 场、阶段十三-A 4 场、阶段十四-G2 7 场、阶段十五-B 4 场、阶段十六 8 场、阶段十七 4 场、阶段十八 15 场、阶段十九 6 场、阶段二十 11 场）× 各自的集成组，`n_raw` = 186，日期轴 2021-03-01 ~ 2026-05-31（T = 1918 天），基准成本档 0.0800%；每条序列入库净夏普与复算逐位一致（最大绝对差 0（逐位相同））。`sr_var_daily` = 3.165751e-04（各试验日频夏普的样本方差，ddof = 1；年化口径的标准差 0.3399）；`n_eff` = 2.8011——账本级序列的日收益高度同源（非对角相关均值 0.5800，同一场运行内 0.8009、跨运行 0.5775；第一特征值占 59.25%，大于 1 的特征值 17 个）。期望最大夏普 E[max]（年化）按 `n_raw` 是 0.9320、按 `n_eff` 是 0.2724。
- **封存红线的实现**：Phase 9 ~ 12 的 23 场旧汇总（21 场 12 折、样本外延伸到 `2026-11-30`，2 场是 Phase 12-B 的 8 折盲测）不在 21 折开发窗，其中 12 折那些的文件里内嵌 `2026-06-01` 之后的日收益。扫描器对每个目录先读 `config_snapshot.yaml` 认定窗口（21 折、样本外 `2021-03-01 ~ 2026-05-31`、数据右端 `2026-05-31`、`sealed_from = 2026-06-01`），认定了才打开 `summary.json`；没有快照或快照解析不了的目录同样不打开。打开后逐集成组断言：日期严格递增、不越出开发窗（即不越封存线）、天数与 `window.n_days` 一致、复算净夏普与入库一致，任何一项对不上直接报错。单测用「非法 JSON 哨兵 + 读文件监视」证明旧汇总一个字节都没被打开，真实入库树上另有一条核对。
- **体检总表**（中位集成组 = 入库汇总登记的 `median_seed`，SR / 偏度 / 峰度 / PSR / DSR 同取它的整条序列；代号 → run_id 沿用阶段二十对比模块：`G2-0-new` = `p18_or_g2_0`、`C0-seq` = `p16_c0_seq`、`C1-fix` = `p19_a1_c1_fix`、`C2-fix` = `p19_a3_c2_fix`、`B3` = `p19_b3_both`，阶段二十的五场照 `compare_p20.RUNS`）：

| 策略 | run_id | 中位集成组 | 年化净夏普 | 偏度 γ3 | Pearson 峰度 γ4 | PSR | DSR(N_eff) | DSR(N_raw) | 集成组通过 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G2-0-new | `p18_or_g2_0` | g1 | 0.997 | -0.121 | 10.52 | 0.9884 | 0.9505 | 0.5587 | 2 / 3 |
| C0-seq | `p16_c0_seq` | g1 | 1.137 | +1.511 | 31.89 | 0.9964 | 0.9796 | 0.6859 | 3 / 3 |
| C1-fix | `p19_a1_c1_fix` | g1 | 0.996 | +1.369 | 29.80 | 0.9905 | 0.9557 | 0.5598 | 2 / 3 |
| C2-fix | `p19_a3_c2_fix` | g2 | 1.130 | +0.684 | 12.46 | 0.9957 | 0.9771 | 0.6777 | 2 / 3 |
| B3 | `p19_b3_both` | g3 | 1.421 | +0.758 | 13.27 | 0.9996 | 0.9964 | 0.8736 | 3 / 3 |
| E2 | `p20_e2_db08` | g1 | 1.089 | -0.145 | 8.61 | 0.9934 | 0.9684 | 0.6394 | 3 / 3 |
| T2 | `p20_t2_c2_f06` | g2 | 1.411 | +0.031 | 6.52 | 0.9994 | 0.9954 | 0.8633 | 3 / 3 |
| T2-db06 | `p20_t2_db06` | g2 | 1.224 | +0.135 | 9.92 | 0.9975 | 0.9854 | 0.7481 | 3 / 3 |
| T3 | `p20_t3_c2_f10` | g3 | 1.139 | +0.870 | 22.87 | 0.9960 | 0.9783 | 0.6852 | 3 / 3 |
| T1-db06 | `p20_t1_db06` | g3 | 1.067 | -0.128 | 7.00 | 0.9924 | 0.9648 | 0.6204 | 3 / 3 |

- **读法**：通过线是中位集成组的 `DSR(N_eff) ≥ 0.95`，10 条策略全部通过，最低的 `G2-0-new` 0.9505 贴线；三个集成组全部通过的 7 条，没全过的是 G2-0-new 的 g3、C1-fix 的 g3、C2-fix 的 g1。同一批策略在 `DSR(N_raw)` 下全部不过（0.5587 ~ 0.8736）：两套口径的差距全部来自试验池的同源程度（`n_eff` 2.80 对 `n_raw` 186），不是策略本身的差别。偏度 -0.145 ~ +1.511、Pearson 峰度 6.52 ~ 31.89：正偏度缩小 Mertens 方差项（抬高 PSR），高峰度放大它；`C0-seq` / `C1-fix` 的峰度接近 30，PSR / DSR 对正态近似更敏感。
- **口径与局限**（报告第 6 节）：DSR 校正的是「从 N 次试验里挑最好」的选择偏差与非正态收益下的夏普标准误；21 折开发窗每个阶段都被反复检视（看到基准档结果后才登记下一轮），这部分信息泄露不在 N 的计数之内，DSR 通过不等于策略被证实。`sr_var_daily` 是同一开发窗上各试验夏普的截面方差（论文口径）。`n_eff` 度量的是试验之间**收益路径**的相关结构，不等于尝试过的配置数，所以 `DSR(N_eff)` 与 `DSR(N_raw)` 并列给出、不选择性采用其一。报告只描述，不构成提名或晋级判定。
- **产物**：`reports/indep_ai/dsr_audit/summary.{md,json}`（`scripts/audit_dsr_history.py`，只读；试验池统计、纳入清单、逐集成组明细、未纳入清单与口径说明）。

**测试与 Gate 1**：`uv run pytest -q` → **1,829 passed**（1702.02 秒，0 failed）；快速回归 `uv run pytest -m "not slow" -q` → **1,287 passed, 542 deselected**（79.19 秒 ≤ 90 秒）；`uvx ruff check` → 只剩锁定区 `src/judge/` 既有 6 条 B905（不在配置里豁免）。新增 `tests/test_dsr.py`（27 个用例：正态手算基准、非正态项与 Mertens 方差、无定义输入、矩估计与锁定裁判层逐位一致、期望最大夏普的手算公式与 `N = 1` 退化、`N_eff` 的全相关 / 正交 / 等相关边界、DSR 对 PSR 的闭式核对；伪造入库树上的试验池统计、非开发窗汇总一个字节都不打开、越封存线 / 窗口不符 / 夏普对不上 / 冒烟汇总即报错、无法认定的目录不打开、体检报告与拒绝路径、入口只写审计目录且既有文件逐字节不变、登记与 AST 隔离；真实入库树上的封存核对与落盘复现——后者在报告以最终代码重新生成后通过）。

**下一步待办**：请研发团队裁定——(1) 试验单元的口径：本审计按「运行 × 集成组」计（`n_raw` 186），`sr_var_daily` 取 ddof = 1 的样本方差；若改按「运行」计（62 场，每场取中位集成组），`n_raw` 与 `sr_var_daily` 都会变小，两套 DSR 的门槛随之移动；(2) `n_eff` 只有 2.80，`DSR(N_eff)` 与 PSR 只差年化 0.27 的基准——是否接受「收益路径同源」作为有效试验数的口径，还是要求以 `DSR(N_raw)`（或按运行计的 N）作为晋级门槛（10 条策略在 `DSR(N_raw)` 下无一过线）；(3) 是否把 `DSR ≥ 0.95` 写进事前登记的晋级门槛，与现有 G2 六项并列；(4) 开发窗被反复检视带来的选择偏差不在 N 的计数之内，是否另立更保守的 multiplicity 口径。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）继续封存。

### 2026-12-21 — 阶段二十（`C2-fix` 降换手与压极差专项攻关：Stage 1 零训练执行档帕累托 + Stage 2 训练侧放大 `lambda_fee`；10 个候选都不提名）

**任务**：事前登记 `docs/PHASE20_REGISTER.md`（2026-12-20 开工前落盘；任务书与 `phase20_matrix.yaml` 的常数逐项抄录，开工后只在文末追加）。起点是 Phase 19 的 `C2-fix`：在 P0 回测器上 0.08% 档跨组中位净夏普 1.578、近 10 折 1.797，但年化单边换手 200.2×（上限 90.0×）、种子组净夏普极差 0.469（正式参照 0.275、新基线 0.124）。本轮在主检出 `E:\E_workspace\trading` 的分支 `feat/p20-c2-turnover`（基线 `b24438d`）上完成；11 份配置都显式打开统一 P0 执行基线的四个开关（`model.params.short_slope_fixed`、`trading.deadband_post_scale`、`trading.order_risk_review`、`trading.order_review_conservative`），Stage 2 的训练内回放与评估走同一套规则。只用开发与内部验证池（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`），封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；锁定文件（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`、`src/indep_ai/dataset.py`、`src/paper/`）零改动。全部新开关默认关闭（弱信号滤网的分位默认 `0.0`），关闭时阶段九 ~ 十九已入库结果逐字节复现（锁在各阶段自己的测试文件里）；11 场正式实验各只跑一次、零调参，看到结果后没有改阈值、换种子或追加实验。

**结论**：

- **工程（全部默认关闭）**：`src/indep_ai/backtester.py` 新增弱信号滤网 `trading.weak_entry_filter_quantile` / `weak_entry_filter_lookback_days`（与 Phase 19 P2 纯规则对照 ② 逐条同一口径：有可选新腿候选的决策日取 abs(score) 最小的候选，不高于过去若干个已完成决策日里同 kind 候选 abs(score) 的分位阈值即拒绝——开仓保持空仓、反手降级为只平旧仓；历史只在本条回放内积累，五档成本与六个相位各自从空历史起算；只配阶段十交易映射与 `decision_hours: 24`，不配成本感知交易项与 `decision_stride_days > 1`）；`cost_aware.py` 按登记第 2.2 节解除「订单复核 + 成本感知交易项不可组合」（训练内每个时间块用完整 P0 规则的原始回测器精确回放、账务恒等式逐块断言 ≤ 1e-8；可导成交锚定在复核后的最终指令权重上，斜率乘「最终指令权重 / 原始目标权重」；撤销 / 压到 0 / 必要减仓 / 退池 / 缺线强平只记账不回传；逐折登记块多出 `cost_aware.execution`）；`pipeline.py` / `report.py` 的登记块、逐笔事件 `weak_entry_filter_events_<组>.csv` 与阶段二十抬头；对比模块 `src/indep_ai/compare_p20.py`（第 26 个模块）与入口 `scripts/compare_phase20.py`；测试 `tests/test_phase20_c2_turnover.py`（13 个用例）与 `tests/test_phase20_compare.py`（11 个）。
- **Stage 2 首次启动中止与修复（口径说明，请研发团队确认）**：`p20_t1_c2_f03` 首次启动在第 9 次拟合（种子 42、折 8）的可导账本手工账对账处报错中止（没有写汇总、没有读取任何绩效数字）：保守订单复核把一笔反手的新腿压到权重 4e-6 之后，按增量累加的 1e-15 量级浮点误差相对剩下的小仓位超过了 `backtester.fill_quantities` 原来的「相对当前仓位 1e-12」容差。对账容差尺度改为该合约累计成交数量之和（常数 1e-12 不变，返回的数量与任何数值不变），新增单测覆盖；首次启动留下的 8 个折缓存标记因源码指纹变化作废，以原命令从头重启（不算重跑）。
- **Stage 1 · 零训练执行档帕累托**（冻结 `C2-fix` 的组级预测，只改执行档；基准档 0.08%、跨集成组中位）：锚点 `E0`（entry 0.0020 / 死区 0.03）与 Phase 19 P0 重放的 `p19_a3_c2_fix` 逐组逐档逐位相同（5,859 个数值，最大绝对差 0）：净夏普 1.578、近 10 折 1.797、种子组极差 0.469、年化单边换手 200.2×。`E1`（entry 0.0030 / 死区 0.06）净夏普 1.287（保留锚点的 82%）、近 10 折 1.706、种子组极差 1.000、年化单边换手 126.2×；`E2`（entry 0.0040 / 死区 0.08）净夏普 1.089（保留锚点的 69%）、近 10 折 1.681、种子组极差 0.111、年化单边换手 78.9×；`E3`（entry 0.0050 / 死区 0.10）净夏普 0.814（保留锚点的 52%）、近 10 折 1.405、种子组极差 0.370、年化单边换手 45.6×；`E4`（entry 0.0030 / 死区 0.06 + 弱信号滤网 10% / 60 日）净夏普 1.216（保留锚点的 77%）、近 10 折 1.761、种子组极差 0.569、年化单边换手 115.6×。逐档增量（配对 Bootstrap，全期净夏普差 [90% 区间]）：`E1−E0` -0.291 [-0.623, +0.307]，含 0——证据不足（区间跨 0）；`E2−E0` -0.489 [-0.883, +0.099]，含 0——证据不足（区间跨 0）；`E3−E0` -0.764 [-1.230, -0.097]，不含 0——稳定退步；`E4−E1` -0.072 [-0.279, +0.249]，含 0——证据不足（区间跨 0）。零训练档里只有 E2、E3 把换手压到 90× 以内，其中只有 `E2` 的种子组极差（0.111）低于两套参照；但 `E2` 的净夏普 1.089 没有高过正式参照 + 0.15 的门槛（1.113，差 0.024）。
- **弱信号滤网（只描述）**：`E4` 在基准档拒绝 441 笔（三个集成组各自 g1 441 / g2 446 / g3 425；取合计等于跨组中位数的 `g1` 组整组数字：保持空仓 369、反手降级为只平旧仓 72；另有 51 个有候选的决策日因历史不足 60 日按登记不拒），受影响名义 45.9638（初始净值单位）；成交明细行数 9952 对 `E1` 的 10409、手续费 0.4856 对 0.5302，但净夏普没有提高（`E4 − E1` 证据不足（区间跨 0）），种子组极差 0.569 对 `E1` 的 1.000。
- **Stage 2 · 放大 `lambda_fee`**（λ_gross 固定 0.1，λ_fee = 0.3 / 0.6 / 1.0；训练内回放与评估同一套统一 P0 执行基线；各 189 次拟合只跑一次）：费用项梯度只被拉到预测项的 0.280 / 0.508 / 0.680 倍（abs(∇fee) 与 abs(∇pred) 的逐折中位数之比；登记预期约 0.35 / 0.65 / 1.00——相对 C2-fix（λ_fee = 0.1，旧执行规则下训练，0.117），λ_fee 放大到 3 / 6 / 10 倍时，费用项梯度只放大到 2.18 / 3.73 / 4.61 倍，预测项梯度自己也降到 0.91 / 0.86 / 0.79 倍）。各自执行档（`db03`）上：`T1` 净夏普 1.160、种子组极差 0.506、年化单边换手 136.1×；`T2` 净夏普 1.411、种子组极差 0.556、年化单边换手 123.8×；`T3` 净夏普 1.139、种子组极差 0.315、年化单边换手 79.9×（同一执行档上的 `C2-fix` 预测：净夏普 1.578、近 10 折 1.797、种子组极差 0.469、年化单边换手 200.2×）。`db06` 交叉重放：`T1-db06` 净夏普 1.067、种子组极差 0.144、年化单边换手 83.9×；`T2-db06` 净夏普 1.224、种子组极差 0.403、年化单边换手 67.7×；`T3-db06` 净夏普 1.097、种子组极差 0.336、年化单边换手 36.4×（同一执行档上的 `C2-fix` 预测：净夏普 1.287、近 10 折 1.706、种子组极差 1.000、年化单边换手 126.2×）。配对（全期净夏普差 [90% 区间]）：`T1−C2-fix` -0.418 [-0.719, +0.140]；`T2−C2-fix` -0.167 [-0.505, +0.446]；`T3−C2-fix` -0.439 [-0.834, +0.172]；`T1-db06−T1` -0.093 [-0.515, +0.248]；`T2-db06−T2` -0.187 [-0.611, +0.153]；`T3-db06−T3` -0.042 [-0.474, +0.377]——6 项都是证据不足（区间跨 0）。对现役路线 `C0-seq`（同一回测器上净夏普 1.108）：`T1` +0.052 [-0.426, +0.563]；`T2` +0.303 [-0.206, +0.871]；`T3` +0.031 [-0.490, +0.537]；`T1-db06` -0.042 [-0.561, +0.447]；`T2-db06` +0.115 [-0.459, +0.653]；`T3-db06` -0.012 [-0.632, +0.593]——都是证据不足（区间跨 0）。Stage 2 里换手压到 90× 以内的有 T3、T1-db06、T2-db06、T3-db06，其中种子组极差低于正式参照（0.275）的只有 T1-db06；10 个候选里没有一场把种子组极差压到新基线参照（0.124）以下（低于它的只有零训练档 E2）。
- **六项核心门槛（两套参照并列）**：10 个候选没有一个通过（对正式参照 `p13a_base` 0 个、对新基线 `p18_or_g2_0` 0 个）。正式参照：净夏普 0.963、近 10 折 1.286、种子组极差 0.275、年化单边换手 66.9×；新基线参照（`p18_or_g2_0` 在 P0 回测器上）：1.162 / 1.618 / 0.124 / 58.0×。`E1` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 3 / 6（未过：净夏普提升、种子组极差、换手）；`E2` 对正式参照 5 / 6（未过：净夏普提升），对新基线 5 / 6（未过：净夏普提升）；`E3` 对正式参照 4 / 6（未过：净夏普提升、种子组极差），对新基线 4 / 6（未过：净夏普提升、种子组极差）；`E4` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 3 / 6（未过：净夏普提升、种子组极差、换手）；`T1` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 3 / 6（未过：净夏普提升、种子组极差、换手）；`T2` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 4 / 6（未过：种子组极差、换手）；`T3` 对正式参照 5 / 6（未过：种子组极差），对新基线 4 / 6（未过：净夏普提升、种子组极差）；`T1-db06` 对正式参照 5 / 6（未过：净夏普提升），对新基线 4 / 6（未过：净夏普提升、种子组极差）；`T2-db06` 对正式参照 5 / 6（未过：种子组极差），对新基线 4 / 6（未过：净夏普提升、种子组极差）；`T3-db06` 对正式参照 4 / 6（未过：净夏普提升、种子组极差），对新基线 4 / 6（未过：净夏普提升、种子组极差）。与开发期 `T3_ASVOL` 的日收益相关性（重叠窗 2023-12 ~ 2026-05）0.066 ~ 0.129，都 ≤ 0.20。对正式参照只差一项的候选：`E2`（差净夏普提升 0.024）、`T3`（差种子组极差 0.041）、`T1-db06`（差净夏普提升 0.047）、`T2-db06`（差种子组极差 0.128）。达标只表示通过门槛核对，不构成提名。
- **下一步裁决**：继续——保留现役路线 `C0-seq`（在 P0 回测器上 0.08% 档净夏普 1.108、近 10 折 1.056、年化单边换手 91.3×），四个 P0 执行 / 梯度开关与弱信号滤网保持默认关闭，不解封盲测集、现役账户不变；停止——零训练节流（`E1` ~ `E4`）与放大 `lambda_fee`（`T1` ~ `T3`）都不单独提名；暂缓——无。实验报告：`reports/indep_ai/phase20_c2_turnover/comparison.{md,json}`（`scripts/compare_phase20.py` 只读入库汇总与本地明细，首页四问直答）。全部场次账务恒等式最大误差 3.3e-14（门槛 1e-9），训练内回放恒等式最大误差 2.9e-15。

**测试与 Gate 1**：`uv run pytest -q` → **1801 passed**（1708.38 秒，0 failed；对比报告生成之前，此时落盘复现用例按设计跳过 1 项）；横向对比报告以 `--gate-1 passed` 生成后，落盘复现用例 `tests/test_phase20_compare.py::test_landed_p20_report_is_reproduced_from_the_landed_runs` 复跑通过。新增两个测试文件：`tests/test_phase20_c2_turnover.py`（13 个用例：弱信号滤网开关的默认关闭与入参校验、配置接线与关闭路径逐字节不变、11 份配置对照登记矩阵、拒绝规则与 Phase 19 P2 纯规则对照逐条一致（同分、历史不足、同类样本为空）、严格因果、反手降级、可导账本在订单复核之下的锚定与恒等式、`risk_reduce` 不回传、`decision_stride_days > 1` 与弱信号滤网仍拒绝交易项、登记块与逐笔事件落盘、Stage 2 训练配置的冒烟、`fill_quantities` 对账尺度）与 `tests/test_phase20_compare.py`（11 个：登记核对与 AST 隔离、视图与配对 Bootstrap、两套参照的六项判定与逐项分歧、锚点逐位核对、本地明细读前核对、伪造入库树上的整份报告与拒绝路径、入口与落盘复现）。收工前在四份文档落定后复跑：全量 `uv run pytest -q` → **1802 passed**（1660.63 秒，0 failed）；快速回归 `uv run pytest -m "not slow" -q` → **1262 passed, 540 deselected**（67.12 秒 ≤ 90 秒）；`uvx ruff check` → 只剩锁定区 `src/judge/` 既有 6 条 B905（不在配置里豁免）。

**下一步待办**：请研发团队裁定——(1) 是否把统一 P0 执行基线（缩放后死区 + 订单复核 + 保守订单复核）与 `model.params.short_slope_fixed` 设为代码默认（本阶段 11 份配置都显式打开它们；保守订单复核对现役路线 `C0-seq` 的方向仍与 Phase 19 相同——同一份冻结预测下 1.227 → 1.108），是否正式登记「订单复核 + 成本感知交易项」的可导账本口径（登记第 2.2 节）与 `backtester.fill_quantities` 的对账容差尺度；(2) 换手与种子组极差同时低于正式参照、只差净夏普提升的 `E2`（1.089，差 0.024；门槛 1.113）与 `T1-db06`（1.067，差 0.047；门槛 1.113）：下一轮是补「`db06` / `db08` 执行档 × 新训练预测」的交叉格（本阶段只登记了 `db06` 一档），还是接受 `C2-fix` 的高换手；(3) 放大 `lambda_fee` 的作用与训练内执行规则的变化没有拆开（`C2-fix` 在旧执行规则下训练）：是否另登记一场「λ_f = 0.1 + 统一 P0 执行规则」的训练对照；λ_fee 放大到 1.0 费用项梯度仍只有预测项的 0.680 倍、三场训练的种子组极差 0.315 ~ 0.556 没有收窄——是否调整费用项的尺度而不是继续放大 λ；(4) 弱信号滤网是否进入训练内回放（须先定义跨 20 日时间块的历史接力口径；零训练回放里它没有提高净夏普）；(5) 对比报告第 8 节的口径说明（统一 P0 执行基线、两条对照基线取自 Phase 19 的 P0 重放、年化单边换手的两个口径、弱信号滤网口径）。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区继续封存。

### 2026-12-20 — 阶段十九（交易奖励函数与持仓决策：P0 梯度符号修正 + 保守订单复核、24H 双路径增量奖励引擎、P1-A 历史复验、P1-B 截面损失 2×2、P2 增量拒单；六个候选都不提名）

**任务**：事前登记 `docs/PHASE19_REGISTER.md`（2026-12-19 开工前落盘；设计原件《Phase 19｜交易奖励函数与持仓决策设计》随任务下达，裁决、常数与验收口径照录在登记第 0 节，无独立规格书）与两份交接复现脚本（仓库根目录 `phase16_surrogate_gradient_check.py`、`phase18_order_review_repro.py`）。本轮在独立 worktree `E:\E_workspace\trading-p19-ai`（分支 `feat/p19-ai-reward`，基线 `21df74b`）上完成，主仓库保持 `main @ 21df74b` 不动。只用开发与内部验证池（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`），封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；锁定文件（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`、`src/indep_ai/dataset.py`、`src/paper/`）零改动。全部新开关默认关闭，关闭时阶段九 ~ 十八已入库结果逐字节复现（锁在各阶段自己的测试文件里；`src/indep_ai/dataset.py` 未改，暂缓的 `S0` 折缓存指纹不受影响）；六场新训练、15 场历史审计与 P0 重放各只跑一次、零调参；P2 的 51 次岭回归拟合只做了一次（报告首次渲染的配对 Bootstrap 误用阶段九旧缺省，入库前按登记常数重放并重渲染，见登记附录四.1）；看到结果后没有改阈值、换种子或追加实验。

**结论**：

- **P0 · 两个实现问题的修复（工程通过；两个新开关默认仍关闭）**：
  - 空头代理梯度符号：交接脚本在基线 `21df74b` 上 18/54 项导数不符（空仓 0/18、持多 0/18、持空 18/18），多空镜像不符 18/18。新增默认关闭的 `model.params.short_slope_fixed`（持空分支的代理斜率改走镜像多头斜率，`T′(−w, −s) = T′(w, s)`；空仓 / 持多分支与平滑门不动——平滑门另有形状问题，只记录、不在本轮改）；打开后 0/54、镜像不符 0/18，脚本退出码 0。修正版配置另登记逐折梯度诊断 `cost_aware["grad_terms"]`（预测 / 费用 / 收益三项对共享层的梯度范数、两两夹角、裁剪率与多空方向分布，只描述）。
  - 订单复核的缺线对冲腿与下单时点：交接脚本 `--check` 在基线上「`hedge` 且 A 当小时缺线」时已成交净额 +30% 对上限 20%，`exit` 模式只切换 A 的当小时有效性就会把 B / C 订单从 10% / 10% 改成 4% / 4%。新增默认关闭的 `trading.order_review_conservative`（冻结判定不再读当小时 `dense.valid`；未确认订单按最坏成交组合不释放额度：净敞口最坏上 / 下侧与总名义同时受检，先压缩会加重违规的新增，再让可成交仓位做 `risk_reduce`，缺线冻结仓位不动，仍无可行解时记 `infeasible` 并禁止加重违规的新增）；打开后四例成交净额全部 ≤ 20%，只切换 A 的当小时有效性时 B / C 订单逐项不变，`--check` 退出码 0。记录：`reports/indep_ai/phase19_reward/repro_baseline.{md,json}` 与 `repro_fixed.{md,json}`。
  - 历史审计（`scripts/audit_phase19_review.py` → `review_audit.{md,json}`）：15 场 Phase 18 路径 × 3 个集成组 = 45 条账本，旧路径（保守开关关闭）逐条与入库汇总 / 本地成交与账本明细对账 24 项全部通过，两条路径账务恒等式误差 ≤ 2.9e-14；受影响成交 399,888 笔、名义 19,152.87（初始净值单位）；复核动作（三组合计）压缩 75,738 / 撤销 9,360 / 必要减仓 78,581 / 无解 1,266 / 有效组合仍超限 37（全部是无解的决策点：受保护平仓 / 退池 / 同向减仓把另一侧推过上限，或原仓本身已超限）；决策时最大超出（百分点）旧路径复核前 净 17.38 / 总名义 18.62，保守路径有效组合 净 12.17 / 总名义 6.28；各场中位净值变化 改善 8 场 / 恶化 7 场，范围 [-0.1949, +0.2825]。
  - 保守复核对两条参照账户的方向相反（同一份冻结预测；旧路径 = 缩放后死区 + 订单复核，保守路径只多打开这一个开关；跨组中位）：`C0-seq`（`p18_or_c0_seq`）净夏普 1.227 → 1.108、累计净收益 1.5205 → 1.1101（逐组 -0.4103 / +0.0341 / -0.0809）；`G2-0`（`p18_or_g2_0`）净夏普 0.997 → 1.162、累计净收益 0.8461 → 0.9437（逐组 -0.0058 / -0.1451 / +0.2007）。审计只报告差异、不判定哪条路径更优。
  - P0 放行条件（登记第 2 节）全部满足：两项合成检查退出码 0；新旧 `surrogate_slope` 对照、`chunk_cost` 梯度检验、保守复核四场景 / 反手拆分 / 时点不变（`tests/test_phase19_p0.py`）通过；历史审计账务恒等式全过、旧路径与入库汇总逐项对账通过；默认关闭回归全绿。
- **第 3 节 · 24H 双路径增量奖励引擎**（`src/indep_ai/decision_reward.py`；回测器只读钩子 `reward_probe` / `reward_reject` 默认 `None` / 空，关闭时不改任何既有路径）：同一账户快照下「接受 / 拒绝一笔可选新腿」的两条 24H 路径权益差 `Y = 10,000 × (E_A − E_B) / E₀`，分解恒等式 `E_A − E_B = 价格损益差 + 资金费净收入差 − 手续费差`。三条手算验收例逐项一致（容差 1e-09 bp）；真实数据只读核对 `p18_or_c0_seq` / g1 前 3 个决策日共 19 行，账务恒等式最大误差 2.4e-12 bp、路径 A 与整段连续重放的最大偏差 2.6e-11。验收记录 `reward_acceptance.{md,json}`（`scripts/report_phase19_reward_acceptance.py`）。奖励行是反事实监督标签，逐笔有交互作用、不能相加充当策略收益。
- **P1-A · 只修梯度符号，重验阶段十六（主比较证据不足）**：三份配置 `p19_a1_c1_fix` / `p19_a2_c2_gross_fix` / `p19_a3_c2_fix` 逐键复制 `p16_c1_fee` / `p16_c2_gross` / `p16_c2_net` 只加 `short_slope_fixed: true`（训练仍走阶段十六旧执行规则），各 21 折 × 9 种子只跑一次；冻结预测与三场旧版、`C0-seq`（`p16_c0_seq`，原无交易梯度、默认关闭时指纹不变，按登记复用不重训）一起送进 P0 回测器（缩放后死区 + 订单复核 + 保守订单复核，D0 规则、五档成本；`scripts/replay_phase19_p0.py` → `p0_replay.json`）。0.08% 档跨组中位净夏普：`C2-fix` 1.578（旧版在同一回测器上 0.160；修正效果 +1.418 [+0.762, +1.883]，稳定改善）、`C2g-fix` 1.452（旧版 0.169；+1.283 [+0.740, +1.937]，稳定改善）、`C1-fix` 1.154（旧版 0.899；+0.255 [-0.225, +0.541]，证据不足）。主比较 `C2-fix − C2g-fix`（隔离费用项）：全期净夏普差 +0.126 [-0.426, +0.481]，累计净收益差 +0.3275 [-0.9062, +1.1116]，近 10 折净夏普差 +0.232 [-0.414, +0.820]——证据不足（区间跨 0）。对纯监督 `C0-seq`（同一回测器 1.108）：`C2-fix − C0-seq` +0.470 [-0.151, +0.884]，`C2g-fix − C0-seq` +0.343 [-0.253, +0.940]，`C1-fix − C0-seq` +0.045 [-0.417, +0.342]，三项都是证据不足。旧版入库当时规则（无订单复核）的读数 `C1` 0.911 / `C2-gross` -0.113 / `C2` -0.027 / `C0-seq` 1.137 原样保留，不复写阶段十六报告。代价：`C2-fix` / `C2g-fix` 的年化单边换手 200.2× / 202.7×（上限 90×）、种子组净夏普极差 0.469 / 0.953（正式参照 0.275、新基线 0.124）。
- **P1-B · 截面损失 2×2（主比较证据不足）**：`C0-seq` 纯监督骨架上只加默认关闭的 `model.params.cs_loss`（`vol_weight_mode` inv_sigma / none × `lambda_ic` 0.0 / 0.10）与 `trading.order_review_conservative: true`，三份配置 `p19_b1_vol` / `p19_b2_ic` / `p19_b3_both` 各 21 折 × 9 种子只跑一次；第四格 B0 = `C0-seq`。主比较 `B3 − B0`：`B3` 1.421 对 1.108，全期净夏普差 +0.313 [-0.219, +0.673]，累计净收益差 +0.6811 [-0.3001, +1.4949]，近 10 折净夏普差 -0.170 [-0.774, +0.360]——证据不足（区间跨 0）。单项：`B1 − B0` +0.002 [-0.421, +0.259]；`B2 − B0` +0.013 [-0.484, +0.450]；`B3 − B1` +0.310 [-0.118, +0.744]；`B3 − B2` +0.299 [-0.021, +0.514]；交互 `(B3 − B2) − (B1 − B0)` +0.297 [-0.078, +0.747]，五项都是证据不足；`B1 − B0` / `B2 − B0` 的近 10 折净夏普差 -0.383 [-0.753, +0.020] / -0.736 [-1.366, -0.133]。年化单边换手 `B1` 98.8×、`B2` 155.5×、`B3` 166.2×（`C0-seq` 91.3×）。并行选轮对照（验证主头损失 + 0.10 × 验证 IC 选轮，只描述）：`B1-alt` 0.971、`B2-alt` 1.319、`B3-alt` 1.267，对 B0 的全期净夏普差依次 -0.137 [-0.535, +0.183]、+0.211 [-0.328, +0.628]、+0.158 [-0.362, +0.602]。
- **P2 · 冻结 `C0-seq` 组级预测，只学拒单（判定：保留更简单方案）**：P0 回测器上逐日接力重放，第 3 节引擎为每个候选（`open` / `reverse` 新腿）生成标签 `Y`；前 4 折只积累样本、不干预（四条路径逐位相同，已断言；全部账户账务恒等式最大误差 2.9e-14），第 5 折起每折开始前只用标签终点严格早于当前测试折的样本拟合岭回归（λ = 1，不扫参；3 组 × 17 折 = 51 次，CPU）。主比较 ③ 模型对 ① 原策略：全 21 折净夏普差 -0.200 [-0.380, +0.054]、累计净收益差 -0.3026 [-0.6838, +0.0593]——证据不足（区间跨 0）；生效期（后 17 折）-0.158 [-0.441, +0.097] / -0.2148 [-0.5647, +0.0852]；③ 对 ② 纯规则对照 -0.313 [-0.465, +0.005] / -0.4971 [-0.8795, -0.0194]；② 对 ① +0.113 [-0.105, +0.258] / +0.1945 [-0.1748, +0.4661]（证据不足）。被拒候选 357 [269, 522] 笔（中位，跨组），其中真实盈利单 204 笔、亏损单 134 笔，真实增量合计 619 [385, 1912] bp（正 = 拒绝的是正增量、错失机会）：模型给最低 Ŷ 的候选事后多为正增量，没有挑出该拒的单；预测增量分桶里 Ŷ < -5 的两桶真实 Y 均值（中位）仍是 6.25 / 6.65 bp。报告 `reports/indep_ai/p19_p2/p2_reject_model.{md,json}`（`scripts/run_phase19_p2.py`；本地明细在 `outputs/p19_p2/`；首次渲染的配对 Bootstrap 用了阶段九的旧缺省 1,000 次、种子 42，入库前按登记常数重放并重渲染，上面的区间都来自入库版本）。
- **六项核心门槛（两套参照并列）**：六个候选没有一个通过（对正式参照 `p13a_base` 0 个、对新基线 `p18_or_g2_0` 0 个）。正式参照：净夏普 0.963、近 10 折 1.286、种子组极差 0.275、年化单边换手 66.9×；新基线参照（`p18_or_g2_0` 在 P0 回测器上）：1.162 / 1.618 / 0.124 / 58.0×。`C1-fix` 对正式参照 5 / 6（未过：种子组极差），对新基线 4 / 6（未过：净夏普提升、种子组极差）；`C2g-fix` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 4 / 6（未过：种子组极差、换手）；`C2-fix` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 4 / 6（未过：种子组极差、换手）；`B1` 对正式参照 2 / 6（未过：净夏普提升、近期净夏普、种子组极差、换手），对新基线 2 / 6（未过：净夏普提升、近期净夏普、种子组极差、换手）；`B2` 对正式参照 3 / 6（未过：近期净夏普、种子组极差、换手），对新基线 2 / 6（未过：净夏普提升、近期净夏普、种子组极差、换手）；`B3` 对正式参照 4 / 6（未过：种子组极差、换手），对新基线 4 / 6（未过：种子组极差、换手）。与开发期 `T3_ASVOL` 的日收益相关性（重叠窗 2023-12 ~ 2026-05）六个候选的 max abs(ρ) 为 0.090 ~ 0.130，都 ≤ 0.20。达标只表示通过门槛核对，不构成提名。
- **下一步裁决**：继续——保留现役路线 `C0-seq`（在 P0 回测器上 0.08% 档净夏普 1.108、近 10 折 1.056、年化单边换手 91.3×），两个 P0 新开关 `short_slope_fixed` / `order_review_conservative` 与阶段十七 / 十八的两个执行开关保持默认关闭；停止——P2 拒单模型（按登记保留更简单方案），截面损失不单独提名；暂缓——无。实验报告：`reports/indep_ai/phase19_reward/comparison.{md,json}`（`scripts/compare_phase19.py` 只读入库汇总与本地明细，首页四问直答）。

**测试与 Gate 1**：`uv run pytest -q`（worktree `E:\E_workspace\trading-p19-ai`）→ **1,704 passed, 1 failed**（1821.85 秒）；失败的 1 项是 `tests/test_phase13b_paper_runner.py::test_git_commit_is_read_from_dot_git_without_spawning_a_process`——linked worktree 的既有环境限制（`.git` 是指向 gitdir 的文件，冻结模块 `src/paper/model_freeze.py:git_commit` 不跟随 `commondir`、读不到分支引用；该测试与被测模块在 `main` 与本分支逐字节相同，同一测试在主仓库检出下 1 passed），与阶段十九无关，除此之外全绿，按 Gate 1 = passed 如实告知对比报告。`uv run pytest -m "not slow" -q` → 1 failed, 1,180 passed, 524 deselected（70.56 秒 ≤ 90 秒；失败的仍是同一项环境失败；阶段十九的重型用例——合成入库树上的整份报告与拒绝路径、入口与落盘复现、冒烟流水线、阶段十六黄金摘要、逐折拟合——按阶段十七-ENG 的约定标了 `slow`，标之前这一遍要约 157 秒）；`uvx ruff check` 只剩锁定区 `src/judge/` 既有 6 条 B905（不在配置里豁免）。新增五个测试文件：`tests/test_phase19_p0.py`（12 个用例：`surrogate_slope` 新旧对照与中心差分、`chunk_cost` 梯度方向、两个开关默认关闭且不改旧路径、保守复核的压缩 / 反手拆分 / 受保护动作 / 时点分离 / 四场景）、`tests/test_phase19_reward.py`（12 个：三条手算验收例、拒绝 `open` / `reverse` 的路径 B 语义、零差异、风险项与期末清仓敏感性、只读钩子默认不改账本、逐日链与连续重放一致）、`tests/test_phase19_p1b.py`（15 个：截面权重 / IC 损失手算、torch 梯度与有限差分、默认关闭时快照 / 签名 / 指纹不变与阶段十六黄金摘要、配置只差登记的键、并行选轮预测落盘）、`tests/test_phase19_p2.py`（13 个：岭回归闭式解、特征只用决策时点信息、预热期逐位相同、汇总与登记的 Bootstrap 常数、判定分支、冒烟只写 `outputs/`）与 `tests/test_phase19_compare.py`（16 个：登记核对、配对 Bootstrap 与 `eval_common._paired_boot` 一致、稳定改善的四个结果、两套参照的六项判定、合成入库树上的整份报告与拒绝路径、入口与落盘复现）。横向对比报告以 `--gate-1 passed` 重生成后，落盘复现用例 `tests/test_phase19_compare.py::test_landed_p19_report_is_reproduced_from_the_landed_runs` 复跑通过。 收工前在四个文档落定后复跑：全量 `uv run pytest -q` → 1,704 passed, 1 failed（1792.44 秒，仍是同一项环境失败）；快速回归 → 1 failed, 1,180 passed, 524 deselected（70.90 秒）；`uvx ruff check` 仍只剩 `src/judge/` 的 6 条 B905。

**下一步待办**：请研发团队裁定——(1) 是否把 `trading.order_review_conservative` 设为新默认：它把缺线订单的额度核算改成最坏成交组合，历史审计里对两条参照账户方向相反（`G2-0` 0.997 → 1.162，`C0-seq` 1.227 → 1.108），各场中位净值变化 改善 8 / 恶化 7，有效组合仍超限 37 个决策点全部是无解（受保护动作把另一侧推过上限或原仓本身已超限，不是执行层能消除的）；(2) 是否把 `model.params.short_slope_fixed` 设为新默认：只修符号后 `C2` 从 0.160 升到 1.578、`C2-gross` 从 0.169 升到 1.452（同一 P0 回测器），但年化单边换手约 200.2×、种子组极差 0.469，主比较 `C2-fix − C2g-fix` 证据不足，隔离费用项的增量仍无定论；(3) P1-A 修正版的训练走阶段十六旧执行规则（与 `p16_*` 相同）、只在评估时换到 P0 回测器——是否在新执行规则下重训一轮；(4) P1-B 的交互项 `(B3 − B2) − (B1 − B0)` 点估计 +0.297、90% 区间 [-0.078, +0.747]，`B3` 的近 10 折净夏普 0.886 低于 `C0-seq` 的 1.056、换手 166.2× 高于上限——是否值得围绕「V + I 同时开」另立实验；(5) `tests/test_phase13b_paper_runner.py::test_git_commit_is_read_from_dot_git_without_spawning_a_process` 在 linked worktree 下的既有环境失败（冻结模块，本轮不改）。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区继续封存。

### 2026-12-19 — 阶段十八（执行敞口核查 + 低换手模型研究：订单复核新基线上的训练安排 / 主动调仓频率 / 预测跨度，8 个候选都不提名；P2 暂缓）

**任务**：`docs/TASK_BRIEF_PHASE18_EXPOSURE_AND_LOW_TURNOVER.md`（用户指示：两份任务书冲突时以它为准）、`docs/PHASE18_CS_PARADIGM_AND_72H_SPEC.md` 与 `docs/TASK_BRIEF_PHASE18_CS_PARADIGM.md`（三份原件随任务下达，已随本轮入库到 `docs/`）；逐项取舍在事前登记 `docs/PHASE18_REGISTER.md` 第 0 节（开工前落盘，开工后只在文末追加）。只用开发与内部验证池（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 天），封存盲测集（`2026-06-01` 起）与实盘前瞻封存区一个字节都没有读，锁定文件（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`）零改动，`src/indep_ai/dataset.py` 未改（暂缓的 `S0` 折缓存指纹依赖它逐字节不变）。

**结论**：

- **P0 · 执行敞口核查（工程通过；建议 `trading.order_risk_review` 默认仍关闭）**：根因是阶段十交易映射先缩放组合目标、再逐币决定是否发单——一个减仓动作落在 3 个百分点的防抖死区内被取消（旧死区：状态机 `hold`；阶段十七缩放后死区：`resize` 被抑制），持仓原样保留，同一决策点的新开仓却按原目标成交；汇总里的 `max_net_exposure` 读的是约束后的目标净敞口，看不到这件事。两条旧路径上，8 条基准档账本共 46,032 个决策点，复核前（= 旧路径这一小时的真实组合）超限 11,699 次（25.41%）：旧死区 5,436 次、缩放后死区 6,263 次；最大超出 净 23.58 / 总名义 21.07 个百分点（各取两条旧路径上的最大值）。逐小时盯市超限 342,463 / 1,104,768 小时（31.00%），最长连续 480 小时。汇总里的约束后目标在这些决策点上实测超限 0 次——复核前超限全部来自被取消 / 顺延的指令与新成交的组合。复核前超限的决策点按原因标记（可多标）：「减仓落在死区内被取消」11,691 次、「缺线合约挂着的指令这一小时成交不了」20 次、「有缺线的冻结仓位计入敞口」26 次、「同一决策点有加重违规一侧的新开 / 反手新腿 / 加仓」8,962 次、「以上都不是」0 次。决策价上合规、成交后才超限 4,455 次，其中手续费让权益略降造成的 4,455 次、开盘价相对最后有效价跳动造成的 0 次（单列，不计入可避免的超限）。订单复核打开后，有效订单组合超限 0 次，其中冻结仓位导致无解 0 次；可避免的超限 0 次。压缩新增 7,318 笔、撤销 626 笔、必要减仓 11,837 笔（成交 11,837 笔、手续费 0.1040，占新基线手续费合计 1.92%）。放行条件全部通过，正式模型对比可以继续。三条路径全部先与入库汇总 / 本地明细逐项对账（864 项对账）。三条路径（旧死区 → 缩放后死区 → 缩放后死区 + 订单复核；0.08% 档、跨集成组中位数）：`G2-0` 净夏普中位数 0.963 → 0.973 → 0.997（订单复核对缩放后死区 +0.024，90% 区间 [-0.118, +0.104]，含 0），手续费 0.2695 → 0.2696，净盈亏 0.8383 → 0.8461；`M0` 净夏普中位数 1.040 → 1.001 → 1.100（订单复核对缩放后死区 +0.099，90% 区间 [-0.001, +0.225]，含 0），手续费 0.4800 → 0.4939，净盈亏 1.1289 → 1.2485；`M2` 净夏普中位数 1.222 → 1.126 → 1.233（订单复核对缩放后死区 +0.106，90% 区间 [-0.132, +0.174]，含 0），手续费 0.6490 → 0.6315，净盈亏 1.3302 → 1.4688；`C0-seq` 净夏普中位数 1.137 → 1.209 → 1.227（订单复核对缩放后死区 +0.018，90% 区间 [-0.104, +0.134]，含 0），手续费 0.4489 → 0.4466，净盈亏 1.4982 → 1.5205。`trading.order_risk_review` 默认保持关闭（与事前登记一致），带订单复核的 `p18_or_*` 作为三条路径的参照基线锁定。是否把它设为新默认由研发团队裁定，裁定时请连同这几件事一起读：(a) 旧路径的超限是系统性的——8 条账本里 8 条出现过复核前超限；(b) 打开后的代价是 11,837 笔穿过死区的必要减仓（手续费 0.1040）与被压缩 / 撤销的新增，净绩效的变化见上面的配对区间；(c) 仍有 0 个决策点因冻结仓位无解、成交后继续超限，这部分不是执行层能消除的。仓库根目录的 `phase17_exposure_repro.py`（任务书的四种合成场景 × 两种旧死区设置，共 8 例）：兼容模式 `--check` 照旧返回 1、保留任务书的失败样例；订单复核打开 `--review` 时 8 例全部合规、退出码 0。工程报告：`reports/indep_ai/phase18/exposure_audit.{md,json}`（`scripts/audit_phase18_exposure.py` 只读十二场入库运行，四组固定预测在三条路径上带敞口追踪重放）。
- **新基线**：`p18_or_{g2_0,m0,m2,c0_seq}` 四场零重训回放（缩放后死区 + 订单复核，复用现役四场的组级预测，各只回放一次），0.08% 档跨集成组中位净夏普依次为 `G2-0` 0.997、`M0` 1.100、`M2` 1.233、`C0-seq` 1.227。此后所有模型都只和修复后的同规则参照比较；Phase 17 的 `106.87×` 与 `1.209` 只是起点（起点核对与任务书第 1 节的引用值及配对统计逐项一致，见实验报告第 7 节）。
- **P1-A · 训练安排（停止条件 2 生效：保留 `C0-seq`）**：主比较 `M2-seq − C0-seq`（同一新基线、同一批种子，各 189 次拟合）全期净夏普差 -0.394，90% 区间 [-0.670, +0.111]，含 0，累计净收益差 -0.7019，90% 区间 [-1.4226, +0.1693]，含 0；近 10 折净夏普差 -0.599，90% 区间 [-1.101, -0.053]，不含 0、累计净收益差 -0.2545，90% 区间 [-0.5186, -0.0161]，不含 0——登记口径下「证据不足（区间跨 0）」，没有稳定的扣费后优势。交互效应 `(M2-seq − M2) − (C0-seq − M0)` 全期净夏普差 -0.526，90% 区间 [-0.856, +0.113]，含 0（证据不足（区间跨 0））。探索性 `T256 − M0` 全期净夏普差 -0.245，90% 区间 [-0.629, +0.163]，含 0（证据不足（区间跨 0））、`B-shuffle − C0-seq` -0.134，90% 区间 [-0.381, +0.293]，含 0（证据不足（区间跨 0））。保留条件七项（`M2-seq` 对 `C0-seq`）：验证主任务损失 0.3041 对 0.3058、拟合段损失（最佳轮）0.3243 对 -（`C0-seq` 没有登记同口径训练曲线，无法比较）、RankIC 0.0961 对 0.0998、信号跨日稳定度 0.591 对 0.650、开仓门槛上穿 5,399 次对 4,595 次、净收益 0.8186 对 1.5205、净夏普 0.833 对 1.227、换手 123.4× 对 106.3×——只有验证损失略低，其余各项都更差或更多。批量与更新频率的只读诊断（`scripts/diagnose_phase18_batch_equivalence.py` → `reports/indep_ai/phase18/batch_equivalence.{md,json}`）：同一小段拟合数据、关闭 Dropout、同一初始权重下，「整块一步」与「按时间顺序的 256 行累计梯度再走一步」在浮点容差内一致（float32 梯度相对误差 9.3e-08，容差 1e-05）；逐折中位每轮更新步数 `C0-seq` 57 次、`M0` 471 次——`C0-seq` 与标准小批量训练的差别只在每轮更新次数，`T256` 对 `C0-seq` 只能说明批量与更新频率的联合影响。
- **P1-B · 纯规则降频（停止条件 3 生效：不再压低交易次数）**：冻结 `C0-seq` 的 24H 预测、只换主动调仓日历（锚点 `2021-03-01 UTC`；跳过日仍做风险控制、退池、缺线保护与资金费结算）。每 2 日（相位 0）：年化单边换手 106.3× → 51.7×，净损益变化 -0.5229（费前 -0.7886；手续费 0.5375 → 0.2718，少付 +0.2657；初始净值单位，取净损益变化为跨组中位数的集成组），全期净夏普差 -0.335，90% 区间 [-0.661, +0.007]，含 0、累计净收益差 -0.6263，90% 区间 [-1.3693, -0.0178]，不含 0——「证据不足（区间跨 0）」。每 3 日（相位 0）：换手 106.3× → 38.0×，净损益变化 -0.9889（费前 -1.3357；手续费 0.5375 → 0.1907，少付 +0.3467），全期净夏普差 -0.620，90% 区间 [-1.041, -0.161]，不含 0、累计净收益差 -0.9960，90% 区间 [-1.9416, -0.2346]，不含 0——「稳定退步」：省下的手续费抵不过费前损益的下降；按日历日类型精确拆分的日收益差（降频 − 日频）里，跳过日 -0.4179（1,278 天）、信号日 -0.0617（640 天）。其余相位（探索性）：`FR-2d-ph1` -0.364，90% 区间 [-0.739, +0.156]，含 0（证据不足（区间跨 0））；`FR-3d-ph1` -0.452，90% 区间 [-0.917, +0.014]，含 0（证据不足（区间跨 0））；`FR-3d-ph2` -0.380，90% 区间 [-0.734, +0.177]，含 0（证据不足（区间跨 0））。延迟入场 / 退出的损益估计与防空仓清单见实验报告第 4 节与第 1 节。
- **P1-C · 预测跨度（主比较证据不足，D 批不触发）**：`C0-seq` 骨架、三组统一 76H 隔离、日均尺度 = 标签 × 24 / H。主比较 `H72 − H24` 全期净夏普差 -0.384，90% 区间 [-0.800, +0.080]，含 0、累计净收益差 -0.6641，90% 区间 [-1.5531, +0.0049]，含 0，近 10 折净夏普差 +0.133，90% 区间 [-0.577, +0.661]，含 0——「证据不足（区间跨 0）」。探索性 `H48 − H24` 全期净夏普差 -0.412，90% 区间 [-0.676, +0.122]，含 0（证据不足（区间跨 0））；只差隔离带的 `H24 − C0-seq` -0.087，90% 区间 [-0.299, +0.138]，含 0（证据不足（区间跨 0））。年化单边换手 `C0-seq` 106.3×、`H24` 101.6×、`H48` 57.2×、`H72` 44.7×；`H72` 相对 `H24` 的平均总敞口变化 -31.5%，已补同风险对照（实验报告第 5 节）。按登记，条件触发的 D 批（`H24` / `H72` 冻结预测的每 3 日主动调仓；配置 `p18_fr_h24_3d` / `p18_fr_h72_3d` 已预先落盘）不补做、不补算。
- **六项核心门槛（两套参照并列）**：8 个候选里没有一个通过（对正式参照 `p13a_base` 0 个、对新基线 `p18_or_g2_0` 0 个），两套判定没有分歧。正式参照：净夏普 0.963、近 10 折净夏普 1.286、种子组极差 0.275、年化单边换手 66.9×；新基线参照：0.997 / 1.361 / 0.291 / 64.2×。逐候选对新基线：`M2-seq` 3 / 6（未过：净夏普提升、近期净夏普、换手）；`T256` 2 / 6（未过：净夏普提升、近期净夏普、种子组极差、换手）；`B-shuffle` 3 / 6（未过：净夏普提升、近期净夏普、换手）；`H24` 4 / 6（未过：净夏普提升、换手）；`H48` 4 / 6（未过：净夏普提升、种子组极差）；`H72` 4 / 6（未过：净夏普提升、种子组极差）；`FR-2d` 4 / 6（未过：净夏普提升、种子组极差）；`FR-3d` 4 / 6（未过：净夏普提升、近期净夏普）。达标只表示通过门槛核对，不构成提名；全部通过也只进入复核。
- **下一步裁决**：继续——保留现役路线 `C0-seq`（新基线 0.08% 档净夏普 1.227、近 10 折 1.044、年化单边换手 106.3×），`trading.order_risk_review` 与缩放后死区保持默认关闭，是否设为新默认、现役冠军 `Q1_GUARD` 是否换到修复后的账本留研发团队裁定；停止——不再压低交易次数，回到信号有效期研究；暂缓——P2（原始 5 分钟序列 `S0` / `S1` / `S2`）的启动条件（执行规则经研发团队冻结）没有满足，不补算、不判定。本轮没有「对新基线只差换手」的候选，登记第 5 节第 4 条不触发。实验报告：`reports/indep_ai/phase18/comparison.{md,json}`（`scripts/compare_phase18.py` 只读入库汇总与本地明细，首页四问直答）。

**测试与 Gate 1**：`uv run pytest -q` → **1637 passed**（1487.14 秒，0 failed；代码定稿、报告入库前的第一遍是 1636 passed, 1 skipped（1562.44 秒），跳过的 1 项是阶段十八实验报告的落盘复现测试——报告入库后按名补跑通过，两份报告的 Gate 1 依据引用的是第一遍的结论；代码、报告与文档齐备后的第二遍 1 failed, 1636 passed（1482.42 秒）——失败的只有横向对比入口的那条用例：第一遍之后入口脚本去掉了重复的「P2：」前缀（答案句自带前缀），用例仍按旧输出断言；只改测试断言、没有改任何源码 / 配置 / 报告，重跑得到上面的结论）；`uv run pytest -m "not slow" -q` → 1126 passed, 511 deselected（66.25 秒 ≤ 90 秒）；`uvx ruff check` 与 `uvx ruff check --select F,E9,B src/ scripts/ tests/` 同口径，只剩锁定区 `src/judge/` 既有 6 条 B905。新增四个测试文件：`tests/test_phase18_order_review.py`（33 个用例：合成场景 × 两种旧死区、负仓 / 跨月退池 / 缺线顺延 / 组合缩放 / 遍历顺序 / 联合层 2.2× 限额、开关关闭时逐字节不变的黄金摘要）、`tests/test_phase18_exposure_audit.py`（11 个：审计模块与放行条件核对）、`tests/test_phase18_train_schedule.py`（11 个：三个训练开关的解析、76H 隔离断言、全关时逐位不变、配置与登记的逐键差异）与 `tests/test_phase18_compare.py`（24 个：对比模块的登记核对、配对 Bootstrap 与交互对照、拆分恒等式、同风险对照、两套参照的六项判定、合成入库树上的整份报告与拒绝路径、条件触发的 D 批、入口与落盘复现）。全关时阶段九 ~ 十七已入库结果逐字节复现（锁在各阶段自己的测试文件里）。

**下一步待办**：请研发团队裁定——(1) 是否把 `trading.order_risk_review` 与 `trading.deadband_post_scale` 设为新默认、现役冠军 `Q1_GUARD` 是否换到修复后的账本（订单复核打开后的代价是穿过死区的必要减仓与被压缩 / 撤销的新增，净绩效变化的配对区间都含 0）；(2) 降换手回到信号有效期研究：`C0-seq` 的年化单边换手 106.3× 仍高于 90× 上限，而每 2 日 / 每 3 日调仓省下的手续费抵不过费前损益的下降，`H48` / `H72` 换手更低但净夏普下降（证据不足）；(3) CS 规格书里本轮未实现、未跑的项（`p18_a` / `p18_b` / `p18_c` / `p18_d`、波动率倒数加权 Huber + 截面 Pearson IC 损失、跨币种注意力 `mlp_cs_attn`）是否另立项；(4) `src/indep_ai/dataset.py:605` 在真实开发面板上训练时打印 `RuntimeWarning: All-NaN slice encountered`（`np.nanmin` 遇到整段缺失的 `mdd_24h` 列；本轮不改，`dataset.py` 须保持逐字节不变）；(5) P2 的启动条件。封存盲测集（`2026-06-01` 起）与实盘前瞻封存区继续封存。

### 2026-12-18 — 阶段十七-ENG：工程化底层修复（零新模型训练；缩放后死区验证、`eval_common` 拆解、相对路径、`slow` 分层、验收遗留与告警清零）

**任务**：`docs/PHASE17_ENG_FIX_SPEC.md` + `docs/TASK_BRIEF_PHASE17_ENG_FIX.md`（主包 6 项）与 `docs/PHASE17_ENG_SUPPLEMENT_SPEC.md`（补充包 S1–S5）；原件随任务下达，已随本轮入库到 `docs/`。全程零新模型训练、只读开发与内部验证池，封存盲测集（`2026-06-01` 起）与实盘前瞻封存区一个字节都没有读，锁定文件（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`）零改动。

**结论**：

- **修复 1 · 缩放后死区（强制验收通过）**：**通过**。12 条基准档账本上，机械自磨损（严格口径）修复前合计 52,382 笔成交 / 52,382 腿、手续费 0.6492（占这四场修复前手续费合计的 10.77%），这些成交的已实现价格损益合计 +3.2920、单笔成交名义中位数 0.0118（初始净值单位，不到死区 0.03 的一半）；修复后 0 笔 / 0 腿、手续费 0.0000。逐模型逐集成组的腿数（修复前 → 修复后）：`G2-0` 1,606/1,540/1,464 → 0；`M0` 5,371/5,550/5,232 → 0；`M2` 5,674/5,880/6,054 → 0；`C0-seq` 4,507/4,859/4,645 → 0。
- **② 修复后仍在发出的「状态机调仓」**：阶段十六的原标签是启发式近似，修复后仍会落在一些缩放后**确实**出了死区的调仓上——这些调仓按规格书的规则必须发出，不是机械自磨损。修复后带这个标签的腿数（逐集成组）：`G2-0` 507/527/527 腿（手续费 0.0710）；`M0` 892/900/897 腿（手续费 0.1462）；`M2` 865/897/951 腿（手续费 0.1601）；`C0-seq` 790/850/751 腿（手续费 0.1353）。精确分类把这一类记为「两次决策之间账户级缩放变了」，腿数与原标签逐组相同。
- **③ 修复前后的绩效**：修复前后（同一组样本外预测、只多打开这一个开关）：`G2-0` 0.08% 档中位净夏普 0.963 → 0.973（+0.010，90% 区间 [-0.058, +0.207]，含 0），年化单边换手 66.9x → 64.1x，手续费 0.2812 → 0.2695，净盈亏 0.8376 → 0.8383（复利净收益差 +0.0007，90% 区间 [-0.0862, +0.2611]，含 0）；`M0` 0.08% 档中位净夏普 1.040 → 1.001（-0.039，90% 区间 [-0.185, +0.072]，含 0），年化单边换手 126.7x → 114.3x，手续费 0.5321 → 0.4800，净盈亏 1.1891 → 1.1289（复利净收益差 -0.0602，90% 区间 [-0.3733, +0.1177]，含 0）；`M2` 0.08% 档中位净夏普 1.222 → 1.126（-0.095，90% 区间 [-0.155, +0.114]，含 0），年化单边换手 174.1x → 154.5x，手续费 0.7315 → 0.6490，净盈亏 1.5184 → 1.3302（复利净收益差 -0.1882，90% 区间 [-0.3576, +0.2378]，含 0）；`C0-seq` 0.08% 档中位净夏普 1.137 → 1.209（+0.073，90% 区间 [-0.117, +0.150]，含 0），年化单边换手 115.7x → 106.9x，手续费 0.4860 → 0.4489，净盈亏 1.3974 → 1.4982（复利净收益差 +0.1008，90% 区间 [-0.2918, +0.2850]，含 0）。四个模型里净夏普上升的 2 个；净夏普差的 90% 区间不含 0 的模型：无——机械自磨损归零是确定性的账务事实，净绩效的变化在配对重采样下没有定论。
- **④ 6 项 G2 门槛核对**：`G2-0` 相对 G2-0 修复后 4 / 6（未过：sharpe_gain、seed_range），相对自己修复前 5 / 6（未过：sharpe_gain）；`M0` 相对 G2-0 修复后 3 / 6（未过：sharpe_gain、recent_sharpe、turnover），相对自己修复前 3 / 6（未过：sharpe_gain、recent_sharpe、turnover）；`M2` 相对 G2-0 修复后 5 / 6（未过：turnover），相对自己修复前 4 / 6（未过：sharpe_gain、turnover）；`C0-seq` 相对 G2-0 修复后 5 / 6（未过：turnover），相对自己修复前 4 / 6（未过：sharpe_gain、turnover）。达标只表示通过门槛核对，不构成提名。
- 验证报告：`reports/indep_ai/phase17_eng_fix/deadband_fix_verification.{md,json}`（`scripts/compare_phase17.py` 只读八场运行生成；四场 `p17_db_*` 各只回放一次，复用源运行的组级样本外预测）。
- **修复 2** `position_episodes`：`EXIT_KINDS` 成交后数量直接清零 + 累计量绝对值 ≤ 1e-12 视为 0；与 `turnover.holding_episodes` 段切分口径一致；单测构造 `0.1 + 0.2 − 0.3` 与全平场景断言段数、开平时刻与段净损益之和一致（< 1e-12），且在合成面板上验证段数对齐。
- **修复 3** `eval_common.py`：从 `compare_p9.py`（原 6,727 行）抽出与阶段无关的公共底座（加载与完整性校验、循环区块 Bootstrap、`g2_core_checks` 六项纯函数、统计 / 表格工具），`compare_p9.py` 全部 re-export、`compare_p16.py` / `compare_p17.py` 直接引用；`src/indep_ai/` 模块集合 17 个，`eval_common.py` 受双向 AST 隔离。
- **修复 4** 快照相对路径：`src/config.py:repo_path_text`（仓内路径 → POSIX 相对，仓外原样）用于新运行的 `config_snapshot.yaml` 与复用来源登记；历史快照复现断言经 `tests/landed_paths.py` 归一化；原样基线在非规范路径 worktree 上实测的 35 个失败（32 个快照 / 汇总复现 + 3 个需本地明细的对比复现）全部可过或按设计跳过。
- **修复 5** 测试分层：`pyproject.toml` 注册 `slow` marker，按全量基线耗时与快速套件迭代复习给 324 个测试函数加 `@pytest.mark.slow`（无删减、无弱化）；`uv run pytest -m "not slow" -q` ≤ 90 秒、0 失败。
- **修复 6 / S1–S5**：`docs/PHASE16_COST_AWARE_ARCHIVE.md`（数字由脚本从落盘 JSON 插值）；`cost_aware.py` 的 `replay` 快速路径在 λ_f = λ_g = 0 时不构造 / 不搬运回放专用输入（单测锁死与完整路径等价）；`compare_p12b.py` 的 `T3_GUARD` 对比只读本地账本到 `2026-05-31 23:00 UTC`（前缀读取 + 降杠杆触发次数按引擎同一规则在该前缀上重数 + 交叉核对只用封存线之前的数据；`reports/joint/phase14_t3_guard/comparison.{md,json}` 已重生成，绩效数字逐项不变）；L1–L6 全部关闭（F1 2×2 的 LUNA 列改为三组真实区间、组级复用文案、`AGENTS.md` 指向与组级复用说明、里程碑顺序、D1 归因口径）；pytest 告警清零（LightGBM 4.7 弃用的 `eval_set` → 等价的 `eval_X` / `eval_y`、`TableScaler` 不再抛 All-NaN 告警）；`PROGRESS.md` 瘦身至 475 行（阶段四 ~ 十二-B 原样归档 `docs/PROGRESS_ARCHIVE_P4_P12B.md`）、新建 `configs/indep_ai/README.md`；`src/paper/` 巡检：`RestClient.get_json` 对 HTTP 200 非 JSON 按临时故障重试、`sync_forward` 失败日志带标的与异常类型，`ruff check --select F,E9,B src/paper` 0 告警、`test_phase13b_paper_runner.py` 全绿。

- **补两条小项**：① `pyproject.toml` 补齐 `[tool.ruff]`（`target-version = "py310"`、`[tool.ruff.lint] select = ["F", "E9", "B"]`，此前仓库无此段、`uvx ruff check` 会默默套 Ruff 默认规则集报 583 条）与 `slow` marker / `asyncio_default_fixture_loop_scope = "fixture-scope"`；逐条修掉全量 pytest 的全部告警源——`src/data_ext/backfill.py` 的 `is_in(Series)` → `is_in(opens.implode())`（3 条 Polars DeprecationWarning）、`tests/test_phase13b_paper_runner.py` 的 `assert_frame_equal` 弃用参数 `rtol/atol` → `rel_tol/abs_tol`（2 条）、`src/indep_ai/pipeline.py:FoldCache.load` 改为先 `with path.open("rb")` 再 `np.load(handle)`（1 条截断 npz 的 ResourceWarning）；`filterwarnings` 去掉大范围的 `ignore::DeprecationWarning`、改为按错误拦截 `RuntimeWarning` / `UserWarning`，全量不加过滤也为 0 告警。② `tests/test_phase17_eng_fix.py` 新增 1 条联合层验证 `test_joint_quad_deadband_post_scale_off_matches_baseline_and_on_coexists_with_cap`（`@pytest.mark.slow`，约 5 秒）：`deadband_post_scale` 默认关闭时 Q1_GUARD 联合回放（账本 / 权益 / 四腿逐笔 / 计数 / 损益 / 保证金警戒）与基线 `ad633dc` 黄金摘要逐位一致（`f057e872…`，fills 523、保证金警戒 1 次、`ai_cap` 0 次）；打开时同一世界摘要改变（`1ae70b7f…`，`n_suppressed_resize` 66、fills 469），并在 2.2× 约束实际触发的两组合成行情（杠杆 1.0 与 Q1_GUARD 2.2）上断言死区抑制与 `_apply_cap()` 同一决策点同时发生且互不改写：缩减只动新开/加仓/反手的当次新增部分、固定持仓与减仓/全平逐位不动、缩减后 `cap_factor == 1`、`_apply_cap` 内不递增 `n_suppressed_resize`、账务恒等式误差 < 1e-12。

**测试与 Gate 1**：`uv run pytest -q` → **1558 passed**（0 failed、0 skipped、0 warnings，1,311.62 秒；告警过滤收紧为只拦截 `RuntimeWarning` / `UserWarning`，全量 0 告警）；`uv run pytest -m "not slow" -q` → 1065 passed、493 deselected（42.61 秒 ≤ 90 秒）；`uvx ruff check` 与 `uvx ruff check --select F,E9,B src/ scripts/ tests/` 同口径，只剩锁定区 `src/judge/` 既有 6 条 B905（不在配置里豁免）；`reports/indep_ai/phase17_eng_fix/deadband_fix_verification.{md,json}` 以 `--gate-1 passed` 重生成（⑥ Gate 1 项随之通过），报告按 `--gate-1 passed --gate-1-note "uv run pytest -q → 1558 passed in 1311.62s"` 重生成后，落盘复现用例 `tests/test_phase17_compare.py::test_landed_deadband_report_is_reproduced_from_the_landed_runs`（同文件 6 条一起跑，137.38 秒）复跑通过。

**下一步待办**：是否把 `trading.deadband_post_scale` 设为新默认、四场验证回放绩效读数的解读、阶段十六换手归因是否用精确口径重出，由研发团队裁定；`M2-seq` / `G2-P72` 与暂缓的 `S0` / `S1` / `S2` 留待 Phase 18；封存盲测集与实盘前瞻封存区继续封存。

### 2026-12-18 — 阶段十六（换手归因 + 交易成本感知训练第一批：`C0-seq` / `C1` / `C2-gross` / `C2`，四个候选都不提名）

**任务**：执行阶段十六任务书（`docs/TASK_BRIEF_PHASE16.md`、规格书 `docs/PHASE16_COST_AWARE_SPEC.md`；**两份原件由研发团队随任务下达，目前不在仓库的 `docs/` 里，待研发团队补入**，工程侧实现时取的口径全部列在对比报告第 7 节）。Step 1 换手归因（只读诊断：`M0` / `M2` / `A1`，参照 `G2-0`；成交动作拆账 + 触发原因追踪 + 纯规则不反手对照）；Step 2 交易成本感知训练第一批（`C0-seq` / `C1` / `C2-gross` / `C2`：骨架是 `M0` 的 9,637 参数多任务 MLP，交易规则 D0，21 折开发验证窗 × 9 个种子，各只跑一次、零调参）。第二批（`M2` 骨架复制、`C3` / `C4` / `C5`）本轮不启动。全程只读开发与内部验证池（`outputs/p13a_dev_panels/`，显式 `sealed_from = DEV_SEALED_FROM`），封存盲测集与实盘前瞻封存区一个字节都没有读。

**结论**：

- **Step 1 · 手续费花在哪**（`reports/indep_ai/phase16_cost_aware/turnover_attribution.{md,json}`）：四条账本 × 三个集成组的手续费占比中位数是开仓 33.5% / 平仓 33.1% / 反手 9.3%（平旧腿 + 建新腿）/ 同向调仓 20.6%（其中机械调仓 14.4%）/ 强制退出 1.7%，每条账本占比最大的一类都是开仓。纯规则不反手对照（同一份预测，只把状态机的反手改成先平旧仓、下一次决策按原规则重新判断）只让手续费下降 2.5% ~ 10.0%，跨组中位的净损益变化（初始净值单位）`G2-0` +0.0484 / `M0` +0.0172 / `M2` -0.1223 / `A1` -0.0431；反手建新腿（跨组中位）`G2-0` 260 / `M0` 436 / `M2` 782 / `A1` 781 条，其中对照账本 24 小时内重新开仓 105 / 167 / 297 / 289 条。**主成本不是来自可避免的主动反手 / 同向调仓，而是信号换手本身（开仓与平仓各占约三分之一）**；机械调仓（映射层状态机与账户级约束的交互造成的小额成交）本轮只如实归因、不改任何规则。
- **Step 2 · 成本感知训练第一批**（`reports/indep_ai/phase16_cost_aware/comparison.{md,json}`）：**四个候选都不提名，保留现役路线 `C0`**。21 折开发验证窗（2021-03-01 ~ 2026-05-31，1,918 天）、0.08% 基准档、每格是跨 3 个集成组的中位数 [min, max]：

| 实验 | 净夏普 0.08% | 日线 MDD | 年化收益 | 年化换手（单边） | 手续费拖拽 / 年 | 手续费 / 税前损益 | 近期净夏普（2023-12 ~ 2026-05） | 与 T3_ASVOL 的 abs(ρ) | 六项通过 |
| :--- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `G2-0` | 0.963 [0.84, 1.11] | -16.13% | 12.28% | 66.9× | 5.35% | 25.1% | 1.29 | 0.092 | —（参照） |
| `C0` | 1.040 [0.92, 1.14] | -17.18% | 16.08% | 126.7× | 10.13% | 31.2% | 0.64 | 0.062 | —（参照） |
| `C0-seq` | 1.137 [1.01, 1.28] | -16.14% | 18.10% | 115.7× | 9.25% | 26.7% | 1.00 | 0.052 | 5 / 6 |
| `C1` | 0.911 [0.67, 1.02] | -15.90% | 12.89% | 85.2× | 6.81% | 28.7% | 0.87 | 0.060 | 4 / 6 |
| `C2-gross` | -0.113 [-0.49, 0.04] | -35.50% | -3.02% | 138.8× | 11.09% | 134.3% | -0.21 | 0.062 | 2 / 6 |
| `C2` | -0.027 [-0.56, 0.02] | -37.12% | -1.65% | 108.7× | 8.69% | 115.2% | -0.26 | 0.059 | 2 / 6 |

  - ① **手续费花在哪**：见 Step 1——成本感知训练面对的是信号换手本身的成本，不是少数可避免的反手。
  - ② **成本感知训练的增量**（10 天循环区块 × 10,000 次配对 Bootstrap，种子 20261215，90% 区间）：主对照 `C2` 对 `C2-gross` 净夏普 0.087 [-0.422, 0.463]（区间含 0）、全窗复利净收益差 6.5% [-30.6%, 34.4%]；`C2` 对 `C0-seq` -1.164 [-1.847, -0.733]（区间不含 0、显著为负）；`C1` 对 `C0-seq` -0.226 [-0.551, 0.053]（净收益差 -50.6% [-132.7%, -0.8%]，区间不含 0）；只做分块顺序训练的 `C0-seq` 对 `C0` 0.097 [-0.274, 0.469]（区间含 0）。四个候选对唯一参照 `G2-0`：`C0-seq` 0.173 [-0.445, 0.759]、`C1` -0.052 [-0.735, 0.540]、`C2-gross` -1.077 [-1.857, -0.427]、`C2` -0.990 [-1.832, -0.428]（其中 `C2-gross`、`C2` 的区间不含 0 且为负，`C0-seq`、`C1` 的区间含 0）。
  - ③ **改善是否来自暴露下降**：`C2` 对 `C2-gross`：有改善，且伴随暴露下降，平均总敞口 -9.6%；`C2` 对 `C0-seq`：没有改善（净夏普不高于对照），平均总敞口 +2.5%；`C1` 对 `C0-seq`：没有改善（净夏普不高于对照），平均总敞口 -21.1%；`C0-seq` 对 `C0`：有改善，且伴随暴露下降，平均总敞口 -6.5%；判读只比较两侧净夏普的大小，不代表候选本身为正；阈值 5% 由工程侧登记，只描述、不进入判定。
  - ④ **去留**：原 G2 六项核心标准（唯一参照 `G2-0`：中位净夏普 0.963、种子组极差 0.275、换手 66.9×）通过项数 `C0-seq` 5 / 6、`C1` 4 / 6、`C2-gross` 2 / 6、`C2` 2 / 6，复核名单为空。`C0-seq`（不带任何交易成本项，只把训练改成分块顺序、一块一步）只差换手一项：净夏普 1.137 [1.01, 1.28]（对 `G2-0` 0.173，区间含 0）、近期 1.005 ≥ 0.80、种子组极差 0.272 < 0.275、abs(ρ) 0.052，但年化换手 115.7× > 90×；`C1`（纯费用项）把换手压到 85.2×（四场里唯一过线）但净夏普降到 0.911 [0.67, 1.02]、种子组极差 0.353；带税前盈亏项的 `C2-gross` / `C2` 样本外净夏普为负（-0.113 [-0.49, 0.04] / -0.027 [-0.56, 0.02]），日线最大回撤 -35.50% / -37.12%。
  - **「无用交易」统计**（基准档、跨组中位数、初始净值单位）：`C0-seq` 对 `C0` 净损益 +0.21、手续费 -0.05、平均总敞口 -0.04、年化换手 -11.0×、平均持仓小时 +0.5；`C1` 对 `C0-seq` 净损益 -0.51、手续费 -0.13、平均总敞口 -0.11、年化换手 -30.5×；`C2` 对 `C0-seq` 净损益 -1.48、手续费 -0.03、平均总敞口 +0.01。单位成交净损益 `G2-0` 0.0024 / `C0` 0.0018 / `C0-seq` 0.0022 / `C1` 0.0020 / `C2-gross` -0.0002 / `C2` -0.0001；持仓段数 `C0` 3,285 → `C0-seq` 3,031 → `C2-gross` 5,594 / `C2` 4,885，平均持仓小时 67.1 → 67.7 → 53.9 / 55.3；带税前盈亏项的两场手续费超过税前损益（134.3% / 115.2%），持仓段更多、拿得更短。

**做了什么**：

1. **Step 1 换手归因引擎** `src/indep_ai/turnover.py` + 入口 `scripts/diagnose_phase16_turnover.py`（`sources` / `controls` 两个子命令，`--smoke-test`、`--root`）：读各场本地已落盘的组级样本外预测，在基准档上带回测器的只读决策追踪（`backtester.DECISION_TRACE_SCHEMA`）重放 → **先对账再看归因**（12 条账本 × 24 项：权益路径、逐笔成交、费用、换手与入库汇总及本地成交 / 账本明细逐项核对，全部通过；任何一项对不上直接报错）→ 每笔成交拆腿（反手 = 平旧腿 + 建新腿，同向加仓只有建新腿、减仓与全平只有平旧腿；各腿合计逐项等于原成交）→ 把每一腿挂到同一合约、不晚于成交时刻的最近一条带指令的决策记录（指令标签与成交动作逐一核对），按成交动作 × 触发原因汇总成交名义、手续费与了结的价格损益。持仓段用新的精确口径 `turnover.holding_episodes`（段数 = 开仓 + 反手次数，各段净损益之和与账本 `net` 之差在 1e-15 量级）。
2. **纯规则不反手对照**：`trading.no_reversal: true`（默认关闭；状态机给出的反手改为只平旧仓 `exit_flip`，下一次决策按原规则重新判断是否开新仓；其余规则、成本与数据窗口与源运行完全相同）。四场 `p16_nr_{g2_0,m0,m2,a1}` 各复用源运行的样本外预测（`run.reuse_manifest` 启动前校验 SHA-256，零重训，单场 125 ~ 144 秒），只做归因、不单独计分。配对统计：原账本每条「反手建新腿」看对照账本 24 小时内是否重新开仓，逐段比较避亏与少赚。
3. **交易成本感知训练器** `src/indep_ai/cost_aware.py`（默认关闭的 `model.params.cost_aware`，四个变体的常数在 `COST_VARIANTS` 里事前锁定；只配 `mlp_single` / `mlp_multitask` 与 D0 交易规则，其他组合启动即拒绝）：拟合段按 20 个自然日的时间块顺序训练、一块一步（监督项把整块的 4H 五头样本作为一个批，不打乱、不切小批）；交易项用**可导账本**在每个时间块上精确回放——`run_backtest(init_state=…, return_state=True, decision_trace=…)` 的状态逐块接力，与不回放的连续账本逐位相同（单测锁定）；梯度只经「决策驱动且按开盘成交」的成交数量，经线性化代理 t(s) = t0 + (∂t/∂s)(s − s0) 回传到预测分数（退池、缺线强平、资金费裁决只记账不回传；块边界截断梯度；账户级缩放按常数比例折算斜率）；可导账本与原始回测器的恒等式误差逐块断言 ≤ 1e-8（实测最大 3.1e-15）。费用项 f = mean(逐日 (F_d / E_d) / 0.01)，`C2` 另减 λ_g·g（G 为税前盈亏）；早停仍只看验证段主任务 Huber（不含交易项）。`run.fold_cache` 的输入指纹在成本感知训练打开时并入 `cost_aware.py` 与 `backtester.py` 的源码（阶段十五-B 已落盘的折缓存标记不受影响）。
4. **四份配置与正式运行** `configs/indep_ai/p16_{c0_seq,c1_fee,c2_gross,c2_net}.yaml`（`run_phase9_indep_ai.py --config …`）：启动前过了合成面板冒烟（只写 `outputs/`）与真实开发面板上的全开关静默干跑（不落盘、不看绩效）；正式训练在 RTX 3060 上顺序执行（2026-12-17 23:10 ~ 12-18 05:31，各 21 折 × 9 种子 = 189 次拟合，开 `run.fold_cache`）：`C0-seq` 25 分 48 秒（不回放）、`C1` 116 分 11 秒、`C2-gross` 115 分 45 秒、`C2` 122 分 45 秒，合计约 6.3 小时；逐块向量化（Numpy 预计算系数、Torch 里只做一次张量点积）后单块开销约 63 毫秒（其中回放本身约 28 毫秒）。训练轮数中位 `C0` 10.0 / `C0-seq` 10.0 / `C1` 10.0 / `C2-gross` 12.0 / `C2` 13.0。
5. **横向对比** `src/indep_ai/compare_p16.py`（按研发团队的工程约定新开模块，不往 `compare_p9.py` 追加；只读复用它的加载、Bootstrap 与判定函数）+ 入口 `scripts/compare_phase16.py`（`--only turnover|cost-aware|all`、`--gate-1`、`--gate-1-note`、`--root`，只读入库汇总与本地明细）：Step 1 报告（按成交动作 / 触发原因 / 五组归因拆账、不反手对照的避亏与少赚、对账与持仓段核对、六条口径说明）与 Step 2 报告（首页四问直答、六场总表、三段时代与三大崩盘切片、与 `T3_ASVOL` 的相关性、「无用交易」统计、训练诊断、原 G2 六项晋级核对、口径说明；四对配对对照与四个候选对 `G2-0` 都附 10 天循环区块 × 10,000 次配对 Bootstrap）。读本地基准档账本 / 成交明细之前先与入库汇总交叉核对（最终权益、手续费、资金费、成交名义、成交笔数；成交明细行数 = `n_fills` + `n_stale_closes`），六场的逐折登记（λ、块数、恒等式误差、最佳轮交易项的有无）逐项核对，逐日收益重算的夏普必须复现入库值；对比代码先在伪造入库树上演练判定与拒错，再在真实入库汇总上出报告。
6. **测试**：`tests/test_phase16_cost_aware.py`（16 项：成交拆腿、触发归因、对账拒错、不反手对照的规则与 AST 隔离、配置登记、横向对比在伪造入库树上的判定）、`tests/test_phase16_cost_training.py`（20 项：可导账本对手算账本、跨块与连续回放逐位相同、未来扰动、梯度、λ_f = 0 逐位等于 C2-gross、封存断言、D0 之外的规则拒绝、折缓存往返）、`tests/test_phase16_cost_comparison.py`（9 项：伪造入库树、篡改拒错、命令行与重建一致、判定纯函数、入库报告逐字节复现）。`src/indep_ai/` 的模块集合锁从 12 个扩到 15 个（新增 `turnover.py`、`cost_aware.py`、`compare_p16.py`，AST 隔离双向锁定不变：除对比模块外不得出现联合层 / 组合层的路径记号）。

**口径说明（工程侧确定，请研发团队确认）**：Step 1 的六条在换手归因报告第七节（拆腿、触发归因、机械调仓的成因、不反手对照的含义，以及一处本轮不改的既有工程债务：`backtester.position_episodes` 按增量累加数量会留下 1e-13 量级的浮点残渣，使一部分全平不被识别为回到空仓，阶段十一 / 十四已入库诊断里的持仓段个数与持仓时长受此影响、损益归因不受影响）；Step 2 的十条在对比报告第 7 节，原文如下：

  - 口径说明，请研发团队确认——规格书与任务书的原件不在仓库的 docs/ 里，以下是工程侧实现时取的口径：
  - ① 代理温度 τ = 0.0004（= 平仓门槛 exit_thresh）、τ_deadband = 0.0075（= 0.25 × 调仓死区 0.03）；材料只写了「事先登记的平滑代理」，没有给数值。
  - ② 「mean(f)」取块内逐日 (F_d / E_d) / 0.01 的算术平均（每天先按当日 0 点决策前的权益归一，再按天平均），不是按成交笔数平均；g 同理。
  - ③ 一块一步：监督项把整块的 4H 五头样本作为一个批（不打乱、不切小批），交易项与之同一步；早停仍只看验证段主任务 Huber（不含交易项）；C0-seq 同样分块同一步但不回放。
  - ④ 梯度只经「决策驱动且按开盘成交」的成交数量（线性化 t(s) = t0 + (∂t/∂s)(s − s0)）；退池、缺线强平、资金费 / 崩盘防线裁决只记账不回传；块边界截断梯度；账户级缩放按常数比例折算斜率，不做「若不触发上限」的反事实；没有虚拟腿。
  - ⑤ 时间块是 20 个自然日的日历桶；最后一块止于最后一个 UTC 00 主决策日的 23:00，回放会读到 purge 区（fit_end, val_start）内的小时——信息面与最后一个训练标签的 24H 窗口一致，绝不越过验证段第一个决策时点（训练器有断言）。
  - ⑥ C2 = Lpred − 0.1·(g − f) 实现为 Lpred + 0.1·f − 0.1·g；系数直接乘在已是 0.01 单位的 g / f 上；C2 的费用系数为 0 时损失与梯度逐位等于 C2-gross（单测锁定）。
  - ⑦ 「改善是否来自暴露下降」的判读阈值（平均总敞口或持仓小时占比相对下降 ≥ 5%）由工程侧登记，只描述、不进入判定。
  - ⑧ 本对比的全部数字来自各场已入库汇总与本地基准档账本 / 成交明细（读前交叉核对）；样本外绩效只来自原始逐小时回测器的独立重放，训练里的 g / f 只是训练目标。
  - ⑨ 四个候选无论成败都在全部表格里列出；判定只用任务书登记的原 G2 六项门槛、唯一参照 G2-0，不看任何事后指标。

**Gate 1**：`uv run pytest -q` → 1518 passed, 1 skipped（1180 秒；跳过项：阶段十六 Step 2 横向对比的落盘复现，它要等本报告入库；入库后单独执行转绿，三个阶段十六测试文件共 45 项通过）；Ruff（F / E9 / B）只剩锁定裁判层 `src/judge/` 里既有的 6 条 B905，活跃代码零新增。

**下一步待办**：第二批（`M2` 骨架复制、`C3` / `C4` / `C5`）是否启动、映射层机械调仓是否修订、`position_episodes` 的浮点残渣是否修复，都由研发团队裁定；第二批 `S0` / `S1` / `S2` 继续暂缓；封存盲测集（`2026-06-01` 起）照旧封存。

### 2026-12-17 — 阶段十五（收工：A 线 `CS_BASIS` 三场 + B 线第一批封口对比；第二批 `S0` / `S1` / `S2` 经研发团队裁定暂缓）

**任务**：执行 `docs/TASK_BRIEF_PHASE15.md`（v2）——A 线纯规则新支柱 `CS_BASIS`（`docs/PHASE15A_CS_BASIS_SPEC.md`）与 B 线多任务 MLP 扩容 + 5 分钟衍生品时序验证（`docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md`）。本条替代同日的中途里程碑记录：A 线三场与 B 线第一批四场已各跑一次并落盘，B 线按第一批出**封口对比**；第二批 `S0` / `S1` / `S2`（原始 5 分钟 288 槽双分支因果 TCN）经研发团队 2026-12-17 裁定**暂缓**（阶段十六任务书 Step 0：瓶颈在换手与监督目标，先做换手归因与交易成本感知训练），工程底座全部保留、不删代码不删测试。单场汇总只描述，阶段判决只在横向对比报告里。

**结论**：

- **A 线 `CS_BASIS`：三场都不准入。** 开发验证窗（2021-03-01 ~ 2026-05-31，1,918 天）、0.08% 基准档的全窗净夏普 `R15_B1` 0.44 / `R15_B2` 0.07 / `R15_B3` 0.60，年化收益 4.98% / 0.11% / 6.21%，日线最大回撤 -26.25% / -40.71% / -29.27%，年化单边换手 42.6× / 103.3× / 31.5×；六项独立通关门槛分别通过 3 / 2 / 3 项（全窗净夏普 ≥ 0.80、近期 ≥ 0.60、回撤 ≤ 20% 三项三场全部不过；相关性与 Gate 1 两项三场都通过；换手一项 `R15_B1` / `R15_B3` 通过、`R15_B2` 103.3× 超 60×）。三场的收益都集中在第一段时代（2021-03 ~ 2022-11 切片净夏普 1.49 / 1.08 / 1.47），2022-12 ~ 2023-11 为 -1.10 / 1.26 / 0.97，近期（2023-12 ~ 2026-05）只有 0.23 / -1.22 / -0.20；最差自然月 -7.61% / -7.58% / -7.72%。与 `T3_ASVOL`（重叠窗）的 |ρ| 为 0.017 / 0.053 / 0.050、与 `P13_BASE` 的跨组中位 ρ 为 +0.045 / +0.066 / +0.025（最大绝对值 0.109）——收益来源与两条现役线都不相关，但自身不够强。三场账本恒等式误差都是 0（0.000000000000 / 0.000000000000 / 0.000000000000）。报告：`reports/basis_ls/phase15a_cs_basis/comparison.{md,json}`。
- **B 线第一批封口对比：没有候选进入复核名单。** 报告 `reports/indep_ai/phase15b_mlp_5m/comparison.{md,json}`（21 折开发验证窗、0.08% 基准档、每格是跨 3 个集成组的中位数 [min, max]）：

| 实验 | 净夏普 0.08% | 净夏普 Maker | 日线 MDD | 年化收益 | 年化换手（单边） | 手续费拖拽 / 年 | 手续费 / 税前盈亏 | 近期净夏普（2023-12 ~ 2026-05） | 与 T3_ASVOL 的 abs(ρ) |
| :--- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `G2-0` | 0.963 [0.84, 1.11] | 1.14 [1.02, 1.30] | -16.13% | 12.28% | 66.9× | 5.35% | 25.1% | 1.29 | 0.092 |
| `M0` | 1.040 [0.92, 1.14] | 1.30 [1.15, 1.41] | -17.18% | 16.08% | 126.7× | 10.13% | 31.2% | 0.64 | 0.062 |
| `M1` | 0.996 [0.86, 1.02] | 1.25 [1.13, 1.34] | -16.00% | 15.13% | 133.5× | 10.67% | 36.6% | 0.61 | 0.035 |
| `M2` | 1.222 [1.07, 1.26] | 1.53 [1.37, 1.58] | -17.20% | 19.22% | 174.1× | 13.92% | 32.5% | 0.94 | 0.018 |
| `A0` | 0.856 [0.62, 0.89] | 1.14 [0.90, 1.19] | -19.22% | 12.86% | 132.1× | 10.56% | 38.6% | 0.36 | 0.026 |
| `A1` | 0.881 [0.77, 0.88] | 1.22 [1.09, 1.24] | -17.71% | 13.14% | 177.4× | 14.18% | 45.2% | 0.18 | 0.018 |

  - ① **没有欠拟合证据**：`M1 − M0` 净夏普 -0.043 [-0.367, +0.223]（点估计 ≤ 0）、净收益 -9.21% [-70.24%, +39.23%]；`M2 − M1` +0.225 [-0.059, +0.512]（区间含 0）、净收益 +42.14% [-9.36%, +112.48%]。主任务验证损失（种子 × 折中位）M0 0.3019 → M1 0.3018 → M2 0.3021，「第 1 轮即最优」的折次 38 / 42 / 38（各 189 次拟合）：加宽没有降低验证损失。
  - ② **6 维 micro_5m 聚合特征扣费后没有净增益**：`A0 − M0` -0.184 [-0.647, +0.174]、`A1 − M1` -0.116 [-0.533, +0.298]（点估计都 ≤ 0）；双重差分 `(A1 − M1) − (A0 − M0)` +0.069 [-0.306, +0.553]（区间含 0）。`A0` / `A1` 的近期净夏普只有 0.36 / 0.18。
  - ③ **288 槽 5 分钟轨迹 vs 小时均值：无法判定（第二批暂缓）。** `S1 − S0` / `S2 − S0` / 主比较 `S2 − S1` 都没有执行，报告不补算、不拿第一批的数字代替。
  - ④ **去留**：六项核心标准（对照 `G2-0`）通过项数 `M1` 3 / 6、`M2` 5 / 6、`A0` 3 / 6、`A1` 3 / 6。`M2`（112,261 参数）只差换手一项：0.08% 档净夏普 1.222（对 `G2-0` 的差 +0.258 [-0.386, +0.795]，区间含 0）、近期 0.937 ≥ 0.80、种子组极差 0.192 < 0.275、abs(ρ) 0.018，但年化换手 174.1× 远超 90×；`M1` / `A0` / `A1` 连净夏普提升与近期两项也不过。**换手是第一批四场共同不过的一项**（也是 `M2` 唯一不过的一项）：四场的年化换手 133.5× ~ 177.4×（`G2-0` 66.9×），手续费吞掉税前盈亏的 32.5% ~ 45.2%（`G2-0` 25.1%）。
- **B 线第二批：暂缓。** 研发团队 2026-12-17 裁定（阶段十六任务书 Step 0）正式暂停并封存 `S0` / `S1` / `S2` 的 GPU 正式训练，理由是第一批已经显示瓶颈在换手与监督目标（逐样本标签缺少时间 / 成本的全局视角），在换手归因与成本感知训练完成之前继续投入 5 分钟序列训练的优先级低。当日的过程：旧代码的 `S0`（提交 `21c37bd`）启动约 1 小时后被叫停（12 / 189 次拟合，产物移到 `outputs/_p15_aborted/`，没有读任何绩效数字）；按研发团队指示做完 4 项工程提速（见「做了什么」第 8 条，提交 `7662de6`）后 `S0 → S1 → S2` 链 14:28 启动，`S0` 跑到 136 / 189 次拟合（6 个种子各 21 折 + seed 2026 的第 0 ~ 9 折，按折完成标记落盘）时按裁定于 19:25 停止；`S1` / `S2` 未启动。第二批没有任何入库汇总，也没有读取任何绩效数字。`src/indep_ai/models_tcn_dual.py`、`src/indep_ai/grid_5m.py`、三份 `p15_s*.yaml`、对应单测与 `outputs/p15_dev_5m_grid/` 全部原样保留；恢复时原命令重跑即按折完成标记续跑（跨进程不再逐位相同，见口径说明）。

**做了什么**：

1. **前置改造（`src/indep_ai/`，全部默认关闭，旧配置逐字节复现）**：`models_mlp.py` / `pipeline.py` 解除 28 维硬编码（模型构建、输入校验、参数量统计与摘要统一读真实输入宽度，参数量以可训练张量元素总数核对，绝不静默截列）；`diagnostics.training_curves`（每轮在关闭 Dropout 的 eval 模式下、同一轮权重记录拟合段 / 验证段主任务 Huber 损失与各辅助头损失、总损失、最佳轮、耗时、显存峰值与有效样本数）；GPU 常驻（单折特征 / 目标张量合计不超过登记上限时整块常驻显存、设备侧按索引切片，否则留在 CPU 逐批搬运；两条路径送进网络的取值与 Dropout 随机数消耗次序相同，同种子逐位相同）；`run.fold_cache`（按 (种子, 折) 落盘完成标记 + 输入指纹，中断后原样续跑，不改任何数值）。28 维 `G2-P` 配置在真实开发面板上与改造前逐位等价的核验通过后才启动第一批。
2. **A 线 `src/basis_ls/`**（`signals` / `universe` / `backtester` / `pipeline` / `report` / `compare`，只依赖共享底座，不导入任何其他分支、联合层或数据扩展底座）：截面资金费 / 截面基差两个因子与等权复合，日度（`B1` / `B2`）或 72H（`B3`）调仓，24H 含资金费标签、成本感知滞后死区状态机、逐小时账本；三场各跑一次（89 秒 / 91 秒 / 53 秒）。研发团队 2026-12-16 裁定基差因子的有效小时门槛按 16（24 × 2/3）执行，口径保留在对比报告第 7 节。
3. **5 分钟时间网格导出** `scripts/build_p15_5m_grid.py`（唯一允许导入 `src.data_ext` 的仍是 `src/joint/data_ext_adapter.py`）：只读 `data_ext` 的原始 `metrics_5m`，构建严格 5 分钟网格（只认恰落在 5 分钟边界上的记录，非整 5 分钟的槽位 56,992 行单独计数并剔除、绝不就近吸附；按 (合约, 时刻) 去重 75,255 行；沿用合约生命周期与 `_OLD` 断层拆分规则；某小时有效 OI 记录 < 6 条时该小时 12 槽整体屏蔽，共 17,038 小时），落盘 `outputs/p15_dev_5m_grid/`（按月分区 69 个，134,739,438 行 / 664 个合约，272 秒），显式断言 `max(timestamp) < 2026-06-01`；审计 `reports/joint/phase15_5m_grid/adapter_audit.json`。决策时刻 `t` 的分钟窗口严格为 `[t − 24h, t)` 共 288 槽，差分只在相邻两槽恰差 5 分钟且两者 OI 都 > 0 时计算，窗口首槽与任何缺口后的首槽强制屏蔽（绝不跨缺口差分、不向窗外借值）。
4. **覆盖率报告** `scripts/report_phase15_5m_coverage.py` → `reports/indep_ai/phase15b_mlp_5m/metrics_5m_coverage.{md,json}`（244,322 个可入池样本；逐月 / 逐折 × 拟合-验证-测试 / Top-20 交易池 / UTC 00 时点，外加 `2022-12 ~ 2026-05` 补充切片，不缩短主计分窗）：分钟分支输入在拟合段的覆盖率从第 1 折的 8.1% 升到第 21 折的 80.2%（2021-12 之前只有 BTC 有 5m metrics：2021-03 ~ 2021-11 的 UTC 00 样本里任意通道的覆盖率每个月不超过 5.0%，2021-12 为 96.9%，2022-01 起每个月不低于 94.0%），测试段前 3 折（2021-03 ~ 2021-11）同样只有约 5%，从第 4 折（2022-03 ~ 2022-05）起不低于 97.5%、第 9 折（2022-12）起不低于 99.4%；补充切片里样本外样本的任意通道覆盖率 99.9%。
5. **双分支因果 TCN** `src/indep_ai/models_tcn_dual.py` + 5 分钟窗口模块 `src/indep_ai/grid_5m.py` + 三份配置 `configs/indep_ai/p15_s{0,1,2}_*.yaml`：分支 A 是 `[6, 168]` 小时行情的左侧膨胀因果残差块 + 掩码池化，分支 B 是 `[8, 288]` 5 分钟网格（4 个数值通道 + 4 个有效掩码）的左侧因果 TCN（整窗全屏蔽时硬置零），分支 C 是原 28 维表格，三路拼接后经融合层接与 `M0` 完全相同的 5 个线性头；共 111,405 个可训练参数（小时 49,480 / 分钟 44,640 / 融合与头 17,285，规格书锁定 100,000 ~ 150,000）。`S0` 分钟分支数值与掩码全置零、`S1` 每小时内各通道有效槽换成该小时均值、`S2` 完整 288 槽；先差分与折内标准化（只用拟合段有效槽、截断 ±5）再构造两种视图。
6. **横向对比** `src/indep_ai/compare_p9.py` 的阶段十五-B 段 + 入口 `scripts/compare_phase15b.py`：首页一页摘要直答四个研究问题（欠拟合证据 / 6 项聚合特征净增益 / 288 槽轨迹 vs 小时均值 / 去留与提名），全部由入库数字机械生成；规格书要求的 `M1 − M0`、`M2 − M1`、`A0 − M0`、`A1 − M1`、`(A1 − M1) − (A0 − M0)`、`S2 − S1`（另披露 `S1 − S0`、`S2 − S0`）全部附 10 天循环区块 × 10,000 次配对 Bootstrap（种子 20261215，90% 置信区间，全部对照共用同一组区块）；七项候选按 G2 六项核心标准对 `G2-0` 判定。对比代码先在伪造入库树上按手算核对，再在真实的第一批入库汇总上预检了数据路径与各表渲染（预检抓到一处抄录核对容差的缺陷并修正：规格书把换手只抄到 1 位小数）。
7. **测试**：`tests/test_phase15a_basis_ls.py`（37 个测试函数：因子的未来扰动、币池因果性、账本恒等式、AST 隔离、配置登记、横向对比在伪造入库树上的判定与拒错）与 `tests/test_phase15b_mlp_5m.py`（32 个测试函数、含参数化 43 项：动态宽度与参数量、全缺失列、同口径曲线、按折续跑的指纹、网格的时间边界 / 不跨缺口差分 / 同小时交换不变性与可变性、未来扰动、双分支 TCN 的参数量 / 全屏蔽硬置零 / 确定性训练 / 常驻与逐批路径逐位相同、对比的判定规则与 17 种篡改拒错）。两个「入库对比逐字节复现」用例在本里程碑第一次真正执行时暴露了构造缺陷（JSON 两侧没同时去掉生成时间、Markdown 直接整份比较），已改成阶段十三-A2 的既定写法并让同一份断言先在伪造入库树上演练。
8. **工程提速（研发团队 2026-12-17 指示，提交 `7662de6`；网络结构、损失、种子与三组同口径对照不变，第一批 MLP 代码不动）**：① 取消双分支 TCN 的整折显存常驻，拟合张量留在 CPU、逐微批 `pin_memory()` + `non_blocking=True` 送设备，评估批量 1024 → 512；② 三组统一开 CUDA bf16 autocast（评估仍用 float32）、`cudnn.benchmark`、关闭确定性算法（进程级开关用完即恢复）；③ `S0` 与整批没有有效分钟槽的微批短路分钟分支（表征恒为 0，与原式完全相同）；④ 拟合段的同口径曲线只在早停结束恢复最优权重后算一次（`curve_best`）。实测（最重的一折，拟合 218,716 行）：每轮 `S0` 19.5 秒（原约 73 秒，3.7×）、`S1` / `S2` 49.5 秒（原约 73 ~ 101 秒，1.5 ~ 2×）；稳态 torch 显存峰值 294 MB（`S0`）/ 674 MB（`S1` / `S2`），GPU 利用率 97 ~ 98%；预计 `S0` 约 7.5 小时、`S1` / `S2` 各约 18 小时（原 64 ~ 71 小时）。同一进程内同种子复跑逐位相同；跨进程不再逐位相同（所查一折：秩相关 ≥ 0.9995、符号一致 99.0% / 99.9%）。单测与全量测试在提交前通过（全量 1472 passed, 1 skipped）。
9. **封口对比的「第二批暂缓」模式**（`src/indep_ai/compare_p9.py` 的阶段十五-B 段 + `scripts/compare_phase15b.py`）：第二批没有入库汇总的场次不进任何表、不判定，涉及的对照与 Bootstrap 不补算，问题 ③ 直答「无法判定」，报告抬头、第 1 / 3 / 4 / 10 / 11 / 12 节与口径说明如实标注暂缓缘由与工程底座保留；已落盘的对照与判定和第二批落全时逐位相同（伪造入库树上逐项核对），部分落盘只判已落盘的场次；第二批落盘后同一命令自动补全。顺手改正第 5 节注释的一处不实表述（阶段十映射下各成本档账本路径不同，换手也随档位变化）。

**口径说明（工程侧确定，请研发团队确认）**：A 线的 8 条在对比报告第 7 节（基差有效小时门槛 16 为研发团队已裁定项）；B 线的写在封口对比报告第 12 节——判定对象（`S0` 暂缓不判）、双重差分与各候选对 `G2-0` 的差按同一 Bootstrap 口径、5 分钟 OI 取合约张数、工程提速后同一份配置跨进程不再保证逐位相同（按折续跑补上的折可能与不中断时有浮点末位差异）。

**Gate 1**：`uv run pytest -q` → 1473 passed, 1 skipped（跳过项是阶段十五-B 横向对比的落盘复现：它要等本报告入库；入库后单独执行转绿，连同阶段十五-A 的落盘复现与两个命令行用例共 8 项通过）；Ruff（F / E9 / B）只剩锁定裁判层 `src/judge/` 里既有的 6 条 B905，活跃代码零新增。

**下一步待办**：按阶段十六任务书执行——Step 1 CPU 换手归因（`M0` / `M2` / `A1`，参照 `G2-0`：成交动作拆账、触发原因追踪、纯规则不反手对照）与 Step 2 成本感知训练第一批（`C0-seq` / `C1` / `C2-gross` / `C2`）；第二批 `S0` / `S1` / `S2` 继续暂缓，恢复时间由研发团队决定。

### 2026-12-16 — 阶段十四-G2 验收（工程侧独立复核，只读）

**任务**：对提交 `ed5d899`（阶段十四-G2）做工程侧验收，报告在 `docs/PHASE14_G2_ACCEPTANCE_REVIEW.md`。本次只新增该报告与这条记录（外加里程碑状态表一行的一句附注），没有改动任何代码、配置、账本或已入库的汇总，也没有重跑任何实验；核对脚本放在仓库外、不入库，做法记在报告第 6 节。

**结论**：工程验收通过。Gate 1 由验收方独立重跑（`uv run pytest -q` → 1377 passed，1069.86 秒；Ruff 只剩锁定裁判层 `src/judge/` 里既有的 6 条 B905），锁定区与隔离锁零破坏；入库数字经 6 个只读脚本对着落盘 JSON 与本地明细核对，共 813 行记录（781 行通过、26 行信息行，6 行未通过且都是核对脚本自己的预期写错），并从入库日收益序列用独立实现重算夏普 / 回撤 / 时代与崩盘切片 / 配对区块 Bootstrap 区间（逐位复现）；`T3_GUARD` 的开发窗账本与 `T3_ASVOL` 截窗后在 36 个共同列上完全相同。提交前在最终工作树（只多这份报告与本条记录）上再跑一遍全量测试：1377 passed，1048.18 秒。

**需研发团队裁定（2 条，都不改变「不提名」的结论）**：① D1 冷启动折数——规格书 3.1 括注与任务书写的是「第 1–2 折回退、至少 2 折历史后启用」，实现只按 60 天 / 600 样本判，折 1（92 个有效决策日 / 1,840 个有效样本）就启用，且没有列进口径说明；② `T3_GUARD` 对照里的降杠杆触发次数取自跑到 2026-11-30 的入库汇总，跨到了封存期（报告已自列口径说明，但与任务书「一个字节都不读」有张力）。

**低风险问题（6 条，不改变任何数值，本次未修）**：F1 2×2 表 LUNA 列的区间退化、单场汇总的复用说明文案、`AGENTS.md` 两处表述、本文件里程碑表的行序与 D1 归因均值的措辞——明细见验收报告第 4 节。

**下一步待办**：请研发团队裁定上面两条；裁定之后由工程侧一并处理 6 条低风险问题（改对比脚本与文案、重生成对比报告、修正 `AGENTS.md` 与本文件），不重跑任何实验。

### 2026-12-16 — 阶段十四-G2：第二代 AI 量化研究（诊断 + D1 决策校准 + 轻量 MLP + F1 2×2 + `T3_GUARD` 同风控对照）

**任务**：`docs/TASK_BRIEF_PHASE14_G2.md`、`docs/PHASE14_G2_SPEC.md`（Step 1 法医诊断 + F1 2×2 拆解 + `T3_GUARD` → Step 2A 成本校准决策 `D1` → Step 2B 轻量单任务 / 多任务 MLP → Step 3 统计检验与晋级判定）。数字取自已入库的汇总与对比（`reports/indep_ai/phase14_g2_diag/`、`reports/indep_ai/p14_*/`、`reports/indep_ai/phase14_g2_eval/comparison.{md,json}`、`reports/joint/p14_t3_guard_*/`、`reports/joint/phase14_t3_guard/comparison.{md,json}`）；本记录里的数值由脚本从落盘 JSON 插值、关键说法带断言（草稿在仓库外、不入库）。每组正式实验各只跑一次、零调参；窗口按 AGENTS.md 第 6 节属于**开发与内部验证池**，下面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。

**结论（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 天；0.08% 基准档，每格是 3 个集成组的中位数 [min, max]）**

- **晋级判定（规格书第 5 节六项核心标准须同时满足）：没有任何候选通过全部六项，不提名**。逐候选通过项数：`G2-D` 3 / 6（年化换手、相关性、Gate 1 过线）、`G2-S` 3 / 6（种子组极差、相关性、Gate 1 过线）、`G2-P` 3 / 6（种子组极差、相关性、Gate 1 过线）、`G2-PD` 4 / 6（种子组极差、年化换手、相关性、Gate 1 过线）。**第 7 项（LUNA 崩盘防御解耦校验）不触发**：没有任何候选通过核心六项，且 F1 2×2 里独立 `crash_guard` 未证明有效（Top-20 训练预测下 LUNA 切片净收益 -8.17% → -7.73%，减亏 5.39%；Top-50 训练预测下 -1.98% → -1.98%，减亏 -0.07%）。
- **G2-P（多任务 MLP：主任务 + 4 个辅助头，9,637 参数）是全窗最好的 G2 候选**：0.08% 基准档中位净夏普 1.04 [0.92, 1.14]，比 `G2-0`（`P13_BASE` 的 0.963）高 +0.077（门槛 +0.15），2023-12 ~ 2026-05 子时代 0.641（门槛 0.80），年化换手 126.7×（上限 90.0×），RankIC 0.1014（高于 `G2-0` 的 0.0951），种子组极差 0.221（低于 `G2-0` 的 0.275）；与 `G2-0` 的配对 Bootstrap 90% 区间都含 0（净夏普差 +0.077 [-0.529, +0.646]、净收益差 +35.15% [-51.54%, +144.20%]，**增益仍不确定**）。收益集中在 2021 ~ 2022（首段 1.83 vs `G2-0` 的 1.20），近段 0.64 低于 `G2-0` 的 1.29。
- **G2-S（单任务 MLP，9,377 参数）**：0.08% 中位净夏普 0.97 [0.85, 1.04]，较 `G2-0` 仅 +0.004（区间 [-0.624, +0.584] 含 0）、子时代 0.242、换手 145.7×（基准的 2.18 倍）。**G2-D（`G2-0` 预测 + D1 校准）**：0.76 [0.34, 0.90]，较 `G2-0` 低 -0.206（区间 [-1.014, +0.509] 含 0）；D1 的校准斜率（beta）在折 1 ~ 20 为 0.143 ~ 0.488（中位 0.311），把分数整体缩小后换手从 66.9× 掉到 11.7×、年化波动减半（波动比 57.68%，触发等风险对照），但夏普同时从 0.963 掉到 0.757。**G2-PD（G2-P 预测 + D1）**：0.10 [0.00, 0.20]，校准斜率 0.028 ~ 0.523（中位 0.276），配对区间明确为负（-0.861 [-1.648, -0.098]）——D1 在两组预测上都显著缩小敞口而没有把收益补回来。影子对照 `G2-D_F1`（`P13_F1` 预测 + D1）0.54 [0.53, 0.79]，同样低于 `P13_F1` 的 1.110。
- **D1 专项归因（相对 D0 的基准档开仓 / 反手事件）**：`G2-D` 少做 5,057 笔（4,611 开仓 / 446 反手；多 2,237 / 空 2,820），这些被拦下的事件未来 24H 净均值 -0.05%（毛均值 +0.11%、毛胜率 53.47%，拦下的亏损均值 -4.92% vs 错过的盈利均值 +4.53%），即拦下的总体只是略偏盈利；新增 409 笔全部是开仓，未来 24H 净均值 -0.41%（毛 -0.25%、胜率 57.45%），新增本身是负贡献。`G2-D_F1` 少做 4,956 笔（毛均值 +0.33%、净 +0.17%、胜率 55.19%），新增 752 笔（毛 +0.31%、净 +0.15%）——在 `P13_F1` 预测上拦下的和新增的都是略偏盈利，D1 的缩量同时丢掉了正收益。
- **F1 2×2（零重训，预测逐位相同 + SHA-256 指纹校验）**：`P13_BASE` 0.963 / LUNA -8.17%；`P14_F1_TOP20_GUARD`（只开防线）0.973 / LUNA -7.73%（3 组合计 68 次防线事件）；`P14_F1_TOP50_NOGUARD`（只关防线）1.141 / LUNA -1.98%；`P13_F1`（Top-50 + 防线）1.110 / LUNA -1.98%（78 次事件）。因子差：固定 Top-20 训练预测时防线效应 +0.009 净夏普 / LUNA +0.44 个百分点 / 换手 +0.5×；固定 Top-50 时防线效应 -0.031 / 0.00 / -1.2×；训练池效应（Top-50 − Top-20）在无防线下 +0.178 净夏普 / LUNA +6.19 个百分点 / 换手 +29.6×（有防线下 +0.137 / +5.75 / +28.0×）。**阶段十三-A 里 `P13_F1` 的 LUNA 改善和夏普提升几乎全部来自训练池解耦（Top-50），不是崩盘防线**——这也是第 7 项判定「独立防线未证明有效」的直接证据。
- **`T3_GUARD` 纯规则同风控对照（联合层，`T3_ASVOL` 只加与 `Q1_GUARD` 相同的三个保证金警戒键，`ai.enabled: false`）**：开发对照窗 2023-12 ~ 2026-05 里 `T3_ASVOL` 与 `T3_GUARD` 逐项相同（净夏普 1.26、日线 MDD -13.26%、最低保证金率 42.77%、最高盘后杠杆 2.34×、降杠杆触发 0 次——该窗内杠杆从未越过 2.50× 触发线或 30% 保证金率下限），`Q1_GUARD` 为 1.56 [1.37, 1.68] / -11.22% / 38.06% / 2.63× / 2 次触发；早期历史窗（2021-02 ~ 2022-10 主计分窗）里 `T3_ASVOL` 1.09 / -12.37% / 28.89% / 3.46× → `T3_GUARD` 1.16 / -12.37% / 36.64% / 2.73× / 4 次触发，`Q1_GUARD` 1.18 [0.94, 1.19] / -13.54% / 38.62% / 2.59× / 5 次触发——同一道保证金警戒在早期历史窗上把纯规则三腿的净夏普从 1.09 抬到 1.16（+0.067）、最低保证金率从 28.89% 抬到 36.64%，但开发窗里没有介入。

**全窗总表（21 折；5 档成本的净夏普各取跨组中位数；0.08% 基准档的 MDD / 年化 / 换手；4 位小数见 `comparison.json`）**

| 实验 | 净夏普 0.05% / 0.08% / 0.10% / 0.15% / Maker | 净夏普（基准档） | 日线最大回撤 | 净年化 | 年化换手 | RankIC | 模型 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `G2-0` | 1.07 / 0.96 / 0.89 / 0.71 / 1.14 | 0.96 [0.84, 1.11] | -16.13% [-20.06%, -13.95%] | 12.28% [10.22%, 14.08%] | 66.9× | 0.0951 | lgbm |
| `G2-D` | 0.80 / 0.76 / 0.73 / 0.66 / 0.82 | 0.76 [0.34, 0.90] | -12.58% [-16.13%, -11.90%] | 5.37% [2.28%, 6.59%] | 11.7× | 0.0951 | lgbm |
| `G2-S` | 1.14 / 0.97 / 0.86 / 0.56 / 1.26 | 0.97 [0.85, 1.04] | -18.43% [-21.01%, -16.86%] | 14.37% [12.38%, 15.78%] | 145.7× | 0.0973 | mlp_single |
| `G2-P` | 1.20 / 1.04 / 0.94 / 0.70 / 1.30 | 1.04 [0.92, 1.14] | -17.18% [-17.27%, -15.58%] | 16.08% [13.83%, 17.43%] | 126.7× | 0.1014 | mlp_multitask |
| `G2-PD` | 0.15 / 0.10 / 0.07 / 0.00 / 0.18 | 0.10 [0.00, 0.20] | -20.48% [-24.57%, -14.15%] | 0.51% [-0.41%, 1.14%] | 13.3× | 0.1014 | mlp_multitask |
| `G2-D_F1` | 0.59 / 0.54 / 0.51 / 0.42 / 0.63 | 0.54 [0.53, 0.79] | -13.09% [-14.29%, -11.03%] | 5.09% [5.00%, 7.86%] | 23.9× | 0.1032 | lgbm |

- 逐项判定（✓ / ✗ 按未四舍五入的入库数值；`G2-0` 参照：全窗 0.963、子时代 1.286、极差 0.275、换手 66.9×、相关性 0.092）：

| 候选 | ① 夏普提升（≥ +0.15） | ② 子时代夏普（≥ 0.80） | ③ 种子组极差（< 0.275） | ④ 年化换手（≤ 90.0×） | ⑤ abs(ρ)（≤ 0.20） | ⑥ Gate 1 | 通过项数 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `G2-D` | -0.206 ✗ | -0.280 ✗ | 0.559 ✗ | 11.7× ✓ | 0.078 ✓ | ✓ | 3 / 6 | 不提名 |
| `G2-S` | +0.004 ✗ | 0.242 ✗ | 0.187 ✓ | 145.7× ✗ | 0.024 ✓ | ✓ | 3 / 6 | 不提名 |
| `G2-P` | +0.077 ✗ | 0.641 ✗ | 0.221 ✓ | 126.7× ✗ | 0.062 ✓ | ✓ | 3 / 6 | 不提名 |
| `G2-PD` | -0.861 ✗ | 0.207 ✗ | 0.201 ✓ | 13.3× ✓ | 0.120 ✓ | ✓ | 4 / 6 | 不提名 |

（第 6 项由命令行如实告知 Gate 1 结论；最终版以 `--gate-1 passed` 生成，本表 ✓ 为 24 项单测 + 全量 pytest 通过后重生成的结果。）

- 配对区块 Bootstrap（10 天循环区块 × 10,000 次、固定种子 20261215、90% 置信区间；点估计 = 候选 3 组中位 − `G2-0` 3 组中位）：`G2-D` 净夏普差 -0.206 [-1.014, +0.509]、净收益差 -52.10% [-147.68%, +11.77%]；`G2-S` +0.004 [-0.624, +0.584] / +18.72% [-66.06%, +115.42%]；`G2-P` +0.077 [-0.529, +0.646] / +35.15% [-51.54%, +144.20%]；`G2-PD` -0.861 [-1.648, -0.098] / -81.06% [-177.06%, -16.41%]（唯一区间不含 0 的候选，方向为负）。
- 三大崩盘切片（切片净收益，跨组中位数）：`G2-0` 519 -2.35% / LUNA -8.17% / FTX -1.89%；`G2-D` -2.35% / -0.77% / +0.34%；`G2-S` -1.96% / -3.78% / -2.73%；`G2-P` -0.04% / -1.95% / +0.24%；`G2-PD` -0.04% / -2.50% / -0.34%；`G2-D_F1` -0.82% / +0.16% / -1.89%。
- 三段时代（切片净收益 / 切片年化夏普，跨组中位数）：`G2-P` 2021-03 ~ 2022-11 65.23% / 1.83、2022-12 ~ 2023-11 8.02% / 0.59、2023-12 ~ 2026-05 21.87% / 0.64（`G2-0` 37.20% / 1.20、-1.48% / -0.11、40.26% / 1.29）。
- D1 校准斜率（逐折 beta，主回测 00:00，折 0 冷启动 1.0，折 1 ~ 20）：`G2-D` 0.143 ~ 0.488（中位 0.311），`G2-D_F1` 0.297 ~ 0.649（中位 0.473），`G2-PD` 0.028 ~ 0.523（中位 0.276）；三场都覆盖 20 / 21 折 × 3 组（折 1 起有效日数 92 → 折 20 的 1,826、有效样本 1,840 → 36,444，跨组最小）。
- 等风险对照（D1 显著降低波动时附带）：`G2-D` 年化波动比中位 57.68%（显著降低）、`G2-D_F1` 71.77%；按「基准波动 ÷ D1 波动」常数放大后 `G2-D` 净收益 31.66% → 58.32%（基准 `G2-0` 83.76%）；各自做因果历史波动率缩放（20 天回看 / 至少 15 天 / 目标 15% / 截断 [0.25, 2.0]）后 `G2-D` 43.92%（基准 115.02%）、`G2-D_F1` 44.26%（基准 167.36%）。
- MLP 训练诊断（189 次拟合 = 21 折 × 9 种子，CUDA）：`G2-S` 9,377 参数、单折中位 21.9 秒、训练合计 4,550 秒、最佳轮中位 3（1 ~ 15）、第 1 轮即最优 47 / 189、显存峰值 69 MB；`G2-P` 9,637 参数、62.7 秒、13,862 秒、中位 4（1 ~ 18）、38 / 189、69 MB。`G2-PD` 不训练（复用 `G2-P` 逐折预测，数字照录自源运行）。
- 与 `T3_ASVOL` 的日收益相关性（重叠窗 2023-12-02 ~ 2026-05-31，912 天；中位 ρ）：`G2-0` -0.092、`G2-D` -0.078、`G2-S` -0.024、`G2-P` -0.062、`G2-PD` -0.120、`G2-D_F1` -0.109（六格 abs 均 ≤ 0.20，第 5 项全部过线）。

**法医诊断要点（`reports/indep_ai/phase14_g2_diag/diagnostic.{md,json}`，只读本地明细）**

- **基线分歧来源 = 切折 / 训练窗口差异，不是工程实现差异**：`P13_BASE` 与 `B_A3` 的配置只差数据面板路径、`data.end`、`folds.n_folds / oos_start / oos_end`、`data.sealed_from` 与 `run.name`；同一份开发面板在 2022 年段 1,019,992 行 × 11 列逐位相同；本地样本外预测从 2022-01-01 00:00 第一个时点起就不同（`B_A3` 从 2021-02 起按 8 折切、`P13_BASE` 从 2021-03 起按 21 折切，同一日期落在不同折、用不同训练段重训）。账本恒等式最大误差 `P13_BASE` 1.27e-14、`B_A3` 5.15e-15（≤ 1e-10）；同一份输入重放自检 0 偏差；g1 的 2022-01 ~ 2022-10 窗收益复现 +3.21% vs -5.36%（g2 +10.88% vs -0.37%、g3 -0.24% vs -8.78%，三组同向）。
- **预测时钟漏斗（0.08% 基准档，跨组中位）**：`P13_BASE` 全期 4H 截面 RankIC 0.0951、UTC 00 可交易截面 0.0930、实际触发 6,498 笔（未来 24H 净均值 -0.09%）；近期后 10 折 RankIC 0.0970、触发 2,017 笔（净均值 +0.08%）。`P13_F1` 全期 0.1032 / 0.1075、触发 7,332 笔（净 +0.04%）；`P13_F3` 全期 0.1140 / 0.1155、触发 15,932 笔（净 -0.05%）。
- **信号幅度分桶与空仓**：`P13_BASE` 的空仓小时占比 21.36%，整折去均值预测最大绝对值低于 0.20% 的测试窗 [5, 9, 10, 13]，早停折（全体成员 best_epoch ≤ 10）[9, 10, 13]；`P13_F1` 空仓小时 1.20%、`P13_F3` 0.00%。
- **费用与尾部瀑布**：`P13_BASE` 价格毛损益 110.89%、资金费净收入 1.92%、手续费 28.12%、净损益 83.76%、手续费拖拽/年 5.35%、最大盯市杠杆 1.12；`P13_F1` 166.75% / -2.94% / 40.08% / 117.03% / 7.63% / 1.23；`P13_F3` 197.14% / -8.55% / 96.89% / 79.95% / 18.44% / 1.28。

**做了什么**

1. **法医诊断** `scripts/diagnose_phase14_g2.py` → `reports/indep_ai/phase14_g2_diag/diagnostic.{md,json}`：基线分歧追踪（含逐折重叠对表与同输入重放自检）、预测时钟漏斗、信号幅度 5 桶归因、费用与尾部瀑布（含关闭组合波动缩放的只读反事实重放、519 / LUNA / FTX 切片、各时代最差 3 个自然月）。
2. **F1 混淆变量 2×2 拆解（零重训）**：`configs/indep_ai/p14_f1_top20_guard.yaml`（复用 `outputs/p13a_base` 9 种子预测、只开 `trading.crash_guard`）与 `configs/indep_ai/p14_f1_top50_noguard.yaml`（复用 `outputs/p13a_f1_pool_guard` 预测、只关防线）；两场启动前逐文件校验 `run.reuse_manifest` 的 SHA-256，六段配置逐键一致。新增组级预测复用：源运行只落盘每组的等权平均预测时，`load_reused_groups` 按 (折, 时点, 合约) 对齐回样本表并校验行数 / 真实标签 / 有限性 / 成员训练诊断。
3. **`T3_GUARD` 纯规则同风控对照（联合层）**：`configs/joint/p14_t3_guard_dev.yaml`（2023-12 ~ 2026-05）与 `configs/joint/p14_t3_guard_blind_early.yaml`（2021-02 ~ 2022-10）在 `T3_ASVOL` 上只加与 `Q1_GUARD` 完全一致的 `margin_guard_mode: all_perp_deleverage`（2.50× / 30% → 2.00×）、`ai.enabled: false`；`scripts/compare_phase14_t3_guard.py` → `reports/joint/phase14_t3_guard/comparison.{md,json}`（`T3_ASVOL` vs `T3_GUARD` vs `Q1_GUARD` 的 0.08% 净夏普 / 日线 MDD / 最低保证金率 / 最高盘后杠杆 / 降杠杆触发次数，以及「纯风控贡献 / AI 腿贡献」差值表）。联合层为此加了两个只读入口参数：`run_phase12a_quad.py --no-zero-check`（不做 Q0 零回归自检）与 `--window-kind early-blind`（早期历史盲测窗的抬头说明）；`QuadAccount` 在 `ai is None` 时不再调 `_ai_columns()`（纯规则对照不挂 AI 腿），快照与旧运行不变。
4. **决策线 `D1` 因果线性收益校准（默认关闭）**：`src/indep_ai/backtester.py` 新增 `trading.calibration`（`Calibration`：beta 截断 [0.0, 2.0]、冷启动 60 天 / 600 样本、主小时 0；只与阶段十映射 + `cs_demean` 同用），`_decision_scores` 在去均值后的分数上乘折内固定 `beta_k`；`pipeline.calibrate_fold_betas` 只用更早测试折、同一 UTC 小时、`t + 24h ≤ T_test(k)` 的截面，逐时点等权回归（`beta_k = clip(mean_t mean_i(s·y_res) / (mean_t mean_i(s²) + 1e-12), 0, 2)`）；`bt.replay` 按「折 × 决策小时」传入 6 相位各自的 beta。正式实验：`configs/indep_ai/p14_g2_d.yaml`（`P13_BASE` 预测 + D1）与只读影子对照 `configs/indep_ai/p14_g2_d_f1.yaml`（`P13_F1` 预测 + D1），各跑一次。
5. **轻量单任务 / 多任务 MLP（`model.kind: mlp_single` / `mlp_multitask`）**：新增 `src/indep_ai/models_mlp.py`（共享主干 28 → 96 → 64，LayerNorm + GELU + Dropout 0.20，单任务 9,377 / 多任务 9,637 参数闭式核对；AdamW lr=1e-3 / wd=1e-3、梯度裁剪 1.0、SmoothL1(β=1.0)、batch 256、≤30 轮、按验证段主任务 Huber 早停耐心 6、同种子确定性；`torch` 惰性导入）；`dataset.forward_aux_labels` 产出 4 个辅助标签（4H / 12H 横截面残差收益、24H 实现波动、24H 最大下行），标签最晚 `t + 24h` 结束（与 purge 24h 一致），缺失只屏蔽对应头的损失；`TableScaler` 与 5 个目标的均值 / 标准差只在拟合段估计。正式实验 `p14_g2_s`（189 次拟合，4,769 秒）与 `p14_g2_p`（189 次拟合，14,268 秒）在本地 RTX 3060 上顺序训练，各只跑一次；`configs/indep_ai/p14_g2_pd.yaml` 复用 `outputs/p14_g2_p` 的组级预测 + 开 D1（188 秒）。
6. **横向对比** `scripts/compare_phase14_g2.py`（对比逻辑住 `compare_p9.py`）：只读入库汇总与本地明细（预测复用 / 校准登记 / 映射 / 集成分组 / 封存声明逐场核对），给 21 折全窗总表、F1 2×2 与因子差、三段时代、三大崩盘切片、6 相位、相关性、D1 逐折 beta 与专项归因、等风险对照、配对区块 Bootstrap、MLP 训练诊断与六项核心 + 第 7 项判定；`scripts/compare_phase14_t3_guard.py` 生成纯规则同风控对照。
7. **测试**：`tests/test_phase14_g2.py`（24 项）覆盖 D1 默认关闭与字段位置 / 校准手算与严格截止 / 未来扰动、辅助标签公式与篡改、多任务损失掩码、MLP 参数量闭式 / 确定性 / 冒烟、`reuse_manifest` SHA-256 拒绝路径、配置登记与开关差异、T3_GUARD 配置与 `Q1_GUARD` 定义一致、伪造入库树上的横向对比手算核对与拒绝路径；另在既有测试里登记 `models_mlp.py` 与两份 `p14_t3_guard_*.yaml`。

**口径说明，请研发团队确认**

1. **D1 的实现口径**：校准作用在「截面去均值后的预测分数」上（`tilde_s = beta_k · s_i`）再送入原 D0 状态机，5 档成本共用同一阈值 0.0020 / 0.0004；`beta = 1.0`（第 0 折冷启动）与 D0 逐位相同（单测锁定）；`calibration` 字段排在 `TradingRules` 的阶段十 / 十一 / 十三-A 键之前，阶段十的 8 个键位次不变。校准时每个 4H 以外的决策时点只用「同 UTC 小时」的历史截面（主回测 00:00；6 相位各自本小时），6 个相位各自估计自己的 beta。
2. **D1 的专项归因单位**：被拦截 / 新增事件按 (决策日, 合约) 集合求差（同一合约同一决策日至多一笔开仓 / 反手），不计同一事件在开仓与反手之间的种类切换（另列计数：`G2-D` 35 笔、`G2-D_F1` 115 笔）；未来 24H 损益 = 事件方向 × 真实 24H 含资金费收益，净损益再扣 0.16% 双边费；每笔事件同等计权（不按持仓权重）。统计口径：笔数、开仓 / 反手、多 / 空、亏损笔 / 盈利笔是 3 个集成组合计；未来 24H 毛均值 / 净均值、毛胜率、亏损笔均值 / 盈利笔均值是 3 组各自均值的中位数（不是三组全样本的合并均值）。
3. **等风险对照的门槛**：规格书 3.2 只说「若 D1 显著降低年化波动，额外输出一份因果历史波动率等风险对照」，没有给显著性与缩放上限；本报告取「D1 年化波动 ÷ 基准年化波动中位 ≤ 0.90 记显著降低」、因果波动率缩放目标 15%（阶段十锁定的组合波动目标）、权重截断 [0.25, 2.0]、20 天回看 / 至少 15 天（只用截至前一日已实现的日收益），并同时给出常数比例放大到同波动刻度的一列。
4. **第 7 项「独立 crash_guard 有效」的判据**：规格书 5.3 只说「Step 1 的 `P14_F1_TOP20_GUARD` 证明独立 `crash_guard` 有效」，没有给数值门槛；本报告取与第 7 项相同的 40% 减亏线（固定 Top-20 训练预测时 LUNA 切片净收益较 `P13_BASE` 至少收窄 40%），实测 5.39%（Top-50 上 -0.07%），判「未证明有效」，因此即使有候选通过核心六项也不触发第 7 项的只读验证（本轮也没有候选通过核心六项，一次验证都不跑）。
5. **MLP 的归一化与设备**：表格特征用 `TableScaler` 只在拟合段拟合；5 个目标各自在拟合段上估计均值 / 标准差标准化后再训练（主任务截断 ±0.25；辅助任务截断依规格书：4H ±0.15、12H ±0.20、波动 [0, 0.50]、最大下行 [-0.50, 0]），推理时主任务输出还原回收益单位；辅助标签缺失只屏蔽对应头的损失、主任务样本保留。同种子逐位可复现（单测）；RTX 3060 上顺序训练，显存峰值仅 69 MB。
6. **G2-PD 的复用**：`run.reuse_manifest` 在配置里显式登记 `outputs/p14_g2_p` 的 5 个文件（3 个组级预测 + 配置快照 + 汇总）SHA-256，启动前校验、六段配置逐键一致（`model` 段相同），复用预测逐位相同、只开 D1；单场汇总的 `reused_predictions_from` 登记了源目录。`G2-PD` 不训练，其 MLP 训练诊断照录 `G2-P` 源运行（表注已写明）。
7. **模型 / 规则归属**：`G2-0` 直接复用阶段十三-A 已入库的 `P13_BASE`（不重跑）；`G2-0` 的 `n_params` 在汇总里是 null（LightGBM 不记参数量），`G2-S / G2-P / G2-PD` 的参数量由闭式核对（`P14_N_PARAMS`）与汇总实测对照。所有 G2 候选都必报 519 / LUNA / FTX 切片。

**Gate 1**

- `uv run pytest -q` 全量通过；`uvx ruff check --select F,E9,B src/ scripts/ tests/` 只剩锁定裁判层 `src/judge/` 既有的 6 条 B905（活跃代码 0 新增）；`tests/test_data_ext_isolation.py` 通过；锁定区（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`）零改动；封存盲测集（2026-06-01 起）一个字节都没有读（`check_p14_runs` 逐场核对 `data.end` / `sealed_from` / `panel_end`）。

**下一步待办**

- 请研发团队：验收阶段十四-G2（四组实验各自只跑一次），裁定上面 7 条口径；没有任何候选获提名之后的去向（现役冠军仍是 `Q1_GUARD`）；D1 的「缩量丢收益」（`G2-D` 与 `G2-D_F1` 都显著降低波动与换手但夏普下降）是否值得另立登记实验。
- 工程侧不自行追加实验、不调参；封存盲测集与实盘前瞻封存区继续不读。

### 2026-12-15 — 阶段十三-A2：独立 AI 线三点精准手术（`P13A2_S1` / `P13A2_S2` / `P13A2_S3`）+ 模拟盘 `last_price` 显示修复

**任务**：`docs/TASK_BRIEF_PHASE13A2.md`、`docs/PHASE13A2_SPEC.md`（小修复 → 三点手术的代码与单测 → 三场正式消融与统一对比）。全部数字取自已入库的汇总（`reports/indep_ai/p13a2_*/`、`reports/indep_ai/phase13a2_precision_upgrade/comparison.{md,json}`、`reports/paper/q1_guard_catchup_summary.json`）；本记录里的数值由脚本从落盘 JSON 插值、关键说法带断言（草稿在仓库外、不入库）。三场正式实验各只跑一次、零调参；窗口按 AGENTS.md 第 6 节属于**开发与内部验证池**，下面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。

**结论（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 天；0.08% 基准档，每格是 3 个集成组的中位数 [min, max]）**

- **晋级判定（规格书第 4 节七项须同时满足，唯一参照 `P13_BASE`）：没有任何候选满足全部七项，不提名**。逐候选通过项数：`P13A2_S1` 4 / 7、`P13A2_S2` 3 / 7、`P13A2_S3` 3 / 7。未通过项：`P13A2_S1` ① 夏普提升 ≥ +0.15、② 2023-12 ~ 2026-05 子时代夏普 ≥ 0.80、④ LUNA 减亏 ≥ 40%；`P13A2_S2` ① 夏普提升 ≥ +0.15、② 2023-12 ~ 2026-05 子时代夏普 ≥ 0.80、④ LUNA 减亏 ≥ 40%、⑤ 年化换手 ≤ 90.0×；`P13A2_S3` ① 夏普提升 ≥ +0.15、② 2023-12 ~ 2026-05 子时代夏普 ≥ 0.80、④ LUNA 减亏 ≥ 40%、⑤ 年化换手 ≤ 90.0×。三场同一套 3×3 种子集成、同一套映射开关（`cs_zscore` 两场的门槛换成 1.00σ / 0.25σ），Gate 1（全量 pytest 与 Ruff）通过。
- 全窗总表（5 档成本的净夏普各取跨组中位数；「种子组夏普极差」= 3 个集成组净夏普的最大值 − 最小值；「空仓小时」见下文）：

| 实验 | 净夏普 0.05% / 0.08% / 0.10% / 0.15% / Maker | 净夏普（基准档） | 日线最大回撤 | 净年化 | 年化换手 | Σ费用 / 初始净值 | RankIC / ICIR | 种子组夏普极差 | 空仓小时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `P13_BASE` | 1.07 / 0.96 / 0.89 / 0.71 / 1.14 | 0.96 [0.84, 1.11] | -16.13% [-20.06%, -13.95%] | 12.28% [10.22%, 14.08%] | 66.9 [60.9, 67.1]× | 28.12% | 0.095 / 0.30 | 0.27 | 20.94% |
| `P13_F1` | 1.23 / 1.11 / 1.03 / 0.82 / 1.30 | 1.11 [1.08, 1.19] | -17.58% [-20.20%, -16.37%] | 15.89% [15.44%, 17.04%] | 95.4 [94.3, 100.3]× | 40.08% | 0.103 / 0.32 | 0.11 | 1.20% |
| `P13_F3` | 1.02 / 0.78 / 0.62 / 0.21 / 1.17 | 0.78 [0.77, 0.88] | -20.96% [-22.66%, -18.60%] | 11.83% [11.72%, 13.52%] | 230.6 [220.3, 235.9]× | 96.89% | 0.114 / 0.36 | 0.10 | 0.00% |
| `P13A2_S1` | 1.02 / 0.90 / 0.82 / 0.63 / 1.10 | 0.90 [0.84, 1.04] | -17.18% [-18.60%, -15.30%] | 12.72% [12.00%, 15.09%] | 88.7 [86.4, 90.6]× | 37.26% | 0.098 / 0.31 | 0.20 | 2.50% |
| `P13A2_S2` | 1.01 / 0.84 / 0.74 / 0.46 / 1.12 | 0.84 [0.69, 0.88] | -18.63% [-21.84%, -16.54%] | 11.50% [9.22%, 12.02%] | 116.9 [115.8, 129.1]× | 49.09% | 0.100 / 0.32 | 0.18 | 0.05% |
| `P13A2_S3` | 0.88 / 0.73 / 0.62 / 0.33 / 0.99 | 0.73 [0.71, 0.90] | -20.15% [-21.48%, -17.54%] | 9.95% [9.72%, 12.86%] | 127.0 [119.5, 140.6]× | 53.34% | 0.112 / 0.35 | 0.19 | 0.05% |

- 逐项判定（✓ / ✗ 按未四舍五入的入库数值；基准列：P13_BASE 全窗夏普 0.963、2023-12 ~ 2026-05 子时代夏普 1.286、夏普极差 0.275、年化换手 66.9×、LUNA 切片净收益 -8.17%）：

| 候选 | ① 夏普提升 | ② 子时代夏普 | ③ 种子组极差 | ④ LUNA 减亏 | ⑤ 年化换手 | ⑥ abs(ρ) | ⑦ Gate 1 | 通过项数 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `P13A2_S1` | -0.059 ✗ | 0.314 ✗ | 0.197 ✓ | 8% ✗ | 88.7× ✓ | 0.026 ✓ | ✓ | 4 / 7 | 不提名 |
| `P13A2_S2` | -0.119 ✗ | 0.152 ✗ | 0.184 ✓ | 13% ✗ | 116.9× ✗ | 0.023 ✓ | ✓ | 3 / 7 | 不提名 |
| `P13A2_S3` | -0.238 ✗ | 0.230 ✗ | 0.192 ✓ | 15% ✗ | 127.0× ✗ | 0.065 ✓ | ✓ | 3 / 7 | 不提名 |

- **与纯规则 `T3_ASVOL` 的日收益相关性**（中位 ρ，括号里是跨组 max abs；只在已入库 `T3_ASVOL` 运行与六场的重叠窗 2023-12-02 ~ 2026-05-31 上）：

| 重叠窗 | 共同天数 | `P13_BASE` | `P13_F1` | `P13_F3` | `P13A2_S1` | `P13A2_S2` | `P13A2_S3` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 与 T3_ASVOL 的重叠窗 | 912 | -0.092（max abs 0.114） | -0.043（max abs 0.047） | -0.096（max abs 0.112） | -0.026（max abs 0.044） | -0.023（max abs 0.059） | -0.065（max abs 0.082） |

- 三段时代（每格：切片净收益 / 切片内年化夏普，跨组中位数）与三大崩盘切片（切片净收益的中位数；括号里是防线拦截 / 降级 / 撤销的三组合计次数，`P13_BASE` 没有开防线）：

| 时代 | `P13_BASE` | `P13_F1` | `P13_F3` | `P13A2_S1` | `P13A2_S2` | `P13A2_S3` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2021-03 ~ 2022-11 | 37.20% / 1.20 | 57.47% / 1.72 | 90.90% / 2.36 | 44.29% / 1.34 | 42.15% / 1.45 | 47.60% / 1.58 |
| 2022-12 ~ 2023-11 | -1.48% / -0.11 | 28.37% / 1.76 | 4.39% / 0.36 | 21.81% / 1.29 | 13.35% / 0.94 | 7.64% / 0.55 |
| 2023-12 ~ 2026-05 | 40.26% / 1.29 | 9.49% / 0.35 | -4.64% / -0.04 | 8.08% / 0.31 | 2.91% / 0.15 | 5.78% / 0.23 |

| 崩盘切片 | `P13_BASE` | `P13_F1` | `P13_F3` | `P13A2_S1` | `P13A2_S2` | `P13A2_S3` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 519 | -2.35% | -0.82%（8 / 15 / 0） | -2.41%（13 / 3 / 0） | -0.66%（14 / 15 / 0） | 0.77%（12 / 0 / 0） | 1.38%（15 / 0 / 0） |
| LUNA | -8.17% | -1.98%（12 / 0 / 0） | -5.84%（11 / 3 / 0） | -7.51%（19 / 4 / 0） | -7.14%（12 / 0 / 0） | -6.97%（16 / 0 / 0） |
| FTX | -1.89% | 0.33%（9 / 4 / 0） | -1.47%（9 / 11 / 0） | 1.18%（9 / 3 / 0） | -0.78%（7 / 3 / 0） | -1.73%（3 / 1 / 0） |

- 空仓与早停（基准档；只描述，不进入任何判定）：

| 实验 | 空仓小时占比 | 任一集成组没有成交的月份 | 预测整折低于开仓门槛的测试窗 | 早停折 | 全体成员最佳提升轮范围 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `P13_BASE` | 20.94% [18.96%, 21.36%] | 2022-07 ~ 2022-08、2023-07 ~ 2023-11、2024-07 ~ 2024-08 | 2022-06 ~ 2022-08、2023-06 ~ 2023-08、2023-09 ~ 2023-11、2024-06 ~ 2024-08 | 2023-06 ~ 2023-08、2023-09 ~ 2023-11、2024-06 ~ 2024-08 | - |
| `P13_F1` | 1.20% [0.78%, 1.20%] | - | - | - | - |
| `P13_F3` | 0.00% [0.00%, 0.00%] | - | - | - | - |
| `P13A2_S1` | 2.50% [2.09%, 2.76%] | - | - | - | 17 ~ 593（189 个成员 × 折） |
| `P13A2_S2` | 0.05% [0.00%, 0.05%] | - | - | - | 19 ~ 836（189 个成员 × 折） |
| `P13A2_S3` | 0.05% [0.05%, 0.05%] | - | - | - | 14 ~ 1224（378 个成员 × 折） |

- **特征重要性（跨子模型、种子与折的平均 gain 占比，Top-8）** `P13A2_S2`：`hl_mean_168h`（8.1%）、`vol_168h`（5.5%）、`vol_72h`（5.4%）、`fund_sum_168h`（4.8%）、`fund_sum_24h`（4.4%）、`taker_imb_168h`（3.9%）、`cs_rank_vol_24h`（3.9%）、`mom_vol_168h`（3.9%）；14 维扩展特征合计 28.1%，Top-15 里有 4 个（lgbm 189 个 (子模型, 种子, 折)）。
- **特征重要性（跨子模型、种子与折的平均 gain 占比，Top-8）** `P13A2_S3`：`cs_rank_vol_24h`（21.3%）、`hl_mean_168h`（5.3%）、`vol_168h`（4.6%）、`cs_rank_fund_sum_24h`（4.1%）、`cs_rank_ret_24h`（4.1%）、`cs_rank_ret_72h`（3.9%）、`cs_rank_qvol_rel_24h`（3.1%）、`vol_24h_rel_btc`（3.1%）；14 维扩展特征合计 48.6%，Top-15 里有 7 个（lgbm 189 个、catboost 189 个 (子模型, 种子, 折)）。
- `P13A2_S1` 没有扩展特征、不开特征重要性；参照 `P13_F3`（全 4 组 20 维）的扩展特征合计 54.8%，首位同样是 `cs_rank_vol_24h`（21.2%）。
- 截面 Z-score 的事实 `P13A2_S2`：34,524 个 (集成组, 决策时点)，成员数最少 19、截面样本标准差最小 2.731e-04，退化时点 0 个，最大 abs(z) 超过门槛 1.00 的时点 34,524 个（每一个决策时点都够得着开仓门槛）。
- 截面 Z-score 的事实 `P13A2_S3`：34,524 个 (集成组, 决策时点)，成员数最少 19、截面样本标准差最小 4.448e-04，退化时点 0 个，最大 abs(z) 超过门槛 1.00 的时点 34,524 个（每一个决策时点都够得着开仓门槛）。
- 读法：
- (1) 规格书的第 2 点假说是「无限扩张窗叠加 Top-50 等权训练把模型拉离 2024 ~ 2026 的定价逻辑」——`P13A2_S1` 同时换成 24 个月滑动窗与 1.0 / 0.3 分层加权之后，2023-12 ~ 2026-05 子时代的中位净夏普是 0.31（`P13_F1` 0.35、`P13_BASE` 1.29），全窗 0.90 低于 `P13_F1` 的 1.11 与 `P13_BASE` 的 0.96：近段哑火没有随这两项手术好转，而近段明显高于三个候选的 `P13_BASE` 恰恰是训练池没有放宽到 Top-50 的那一场。
- (2) 同样的崩盘防线阈值下，`P13A2_S1` 在 LUNA 切片净收益 -7.51%（较基准减亏 8%），`P13_F1` 是 -1.98%——阶段十三-A 观察到的 LUNA 减亏大部分没有随滑动窗 + 分层加权保留下来（切片内拦截新开多 19 次、反手降级 4 次，`P13_F1` 是 12 / 0 次）；亏损从哪些持仓来，本阶段没有做归因（不在登记的实验范围内）。
- (3) 精简 14 维扩展特征 + 截面 Z-score 门槛（`P13A2_S2`）：RankIC 从 0.0980 到 0.1004，扩展特征的平均 gain 占比合计只有 28.1%（`P13_F3` 是 54.8%）；全窗 0.84，但 Z-score 门槛让每一个决策时点都够得着开仓门槛，年化换手升到 116.9×（第 5 项上限 90.0×）。
- (4) 排序高斯标签 + 双树集成（`P13A2_S3`）：RankIC 0.1115（`P13_F3` 0.1140）、扩展特征占比 48.6%，但全窗 0.73、换手 127.0×——高 RankIC 仍没有变现成净夏普。
- (5) 三个候选的种子组夏普极差（0.197 / 0.184 / 0.192）都低于 `P13_BASE` 的 0.275，但都高于 `P13_F1` 的 0.107；与 `T3_ASVOL` 的相关性都过线。空仓：`P13A2_S1` 的空仓小时 2.50%、没有空仓月、没有早停折（`P13_BASE` 的早停空仓现象在手术后的三场里都没有再出现）。

**模拟盘显示小修复（冻结冠军 `Q1_GUARD`，只读重放已入账的小时）**

- `src/paper/reporter.py` 里未平仓 AI 持仓的 `last_price` 原来取最后一次成交价（只成交过一笔的持仓显示的就是入场价），改为窗口期末最新有效收盘价（缺失才回退到最后成交价）；纯展示口径，不碰账本 / 盯市 / 权益计算。用 `run_paper_q1_guard.py --replay-booked` 重生成 `reports/paper/q1_guard_status.md` 与 `q1_guard_catchup_summary.json`（329 个已入账小时，不同步、零外网请求）：哈希链账本 329 条一个字节没变（本次新增 0 条），双账本的期末权益与全部损益、告警、账本日志与上一轮逐位一致——Taker 账 g1 / g2 / g3 = 10,114.38 / 10,085.83 / 10,102.62 USDT（1.14% / 0.86% / 1.03%，中位 1.03%）。变化的只有 51 个 AI 持仓的 `last_price`（例如 EVAA 空单的显示价从入场价 16.8212 变成期末收盘价 0.5271，与本地行情缓存最后一根 K 线一致）。

**做了什么**

1. **模拟盘小修复**：`reporter.latest_closes` / `open_positions(closes=)`、`runner.replay_booked_window` 与命令行 `--replay-booked`（只读重放：窗口右端取最后一个已入账小时，行情全部来自本地缓存，账本不追加；与 `--freeze-models` / `--catchup-from` / `--once` / `--live-bookticker` 互斥）；报告抬头如实写「只读重放已入账小时」与「本次未同步」。新增 2 条单测（收盘价显示与回退、只读重放不告警时钟滞后）与 5 组互斥参数组合的拒绝用例。
2. **AI 线三点手术**：在 `src/indep_ai/` 既有的九个模块内新增全部**默认关闭**的开关——滑动训练窗 `folds.rolling_fit_months`（24）、训练池分层加权 `universe.train_tier_weights`（`trade_pool: 1.0` / `extra_pool: 0.3`，只在训练 / 交易币池解耦时可用，拟合与早停同权）、扩展特征分组 `window.extended_feature_groups`（`[btc_rel, cs_rank, basis]`，14 维）；截面 Z-score 信号复用阶段十二-A 已入库的 `trading.signal_mode: cs_zscore`（门槛 1.00 / 0.25）。默认关闭的证明：三份新配置的冒烟汇总与配置快照 SHA-256 黄金摘要（正式实验启动前的代码上抓取，两个独立进程一致）；阶段十三-A 的黄金摘要与四场 `p13a_*` 入库逐字节复现、阶段九 ~ 十二的入库汇总 / 快照 / 对比复现、联合层快照黄金、AST 隔离与防泄露测试在启动前的回归批次里全部通过（121 passed）。正式实验启动前先在真实开发面板上把三场的全部开关静默干跑一遍（控制台静默、不落盘、只看结构不看绩效）。三场正式实验各只跑一次：耗时 `P13A2_S1` 387 秒、`P13A2_S2` 502 秒、`P13A2_S3` 1100 秒（CPU）。
3. **横向对比** `scripts/compare_phase13a2.py`（对比逻辑住 `compare_p9.py`）：只读入库汇总与本地明细，六场并排，按规格书第 4 节判定；另加只描述、不参与判定的小节（六场开关登记与逐折拟合段、截面 Z-score 的退化分支核对、空仓月份与早停折、5m 微结构列的覆盖）。
4. **测试**：`tests/test_phase13a2_precision_upgrade.py` 覆盖默认关闭与取值校验、`cs_zscore` 的锁定、滑动窗的手算 21 折表 / 月末钳制 / 分区行、分层权重的因果判定与原样传进 LightGBM / CatBoost 的拟合与早停、特征分组的逐位一致性、42 维路径的防泄露扰动、零回归（老配置快照、联合层快照、运行名 / 封存闸 / 窗口标注）、三份配置的登记与冒烟报告、黄金摘要，以及在伪造的入库树上手算核对的横向对比（39 项）；全量 `pytest -q` → 1353 passed in 1001.63s (0:16:41)，`uvx ruff check --select F,E9,B src/ scripts/ tests/` 只剩锁定裁判层 `src/judge/` 既有的 6 条 B905。

**口径说明，请研发团队确认**

1. **`cs_zscore` 的退化截面**：规格书 2.4 写「成员 < 4 或标准差 ≤ 1e-12 时该时点信号记 0.0（不新开仓，已持仓按维持门槛自然离场）」；实现复用阶段十二-A 已入库、有测试锁定的 `cs_zscore`（标准差下限 1e-8；退化时点不进入状态机、旧仓顺延）。按入库预测逐时点核对：两场的 69,048 个 (集成组, 决策时点) 里退化分支一次都没有触发（成员数最少 19、截面标准差最小 2.731e-04）——两处字面差异不影响任何一个数值。
2. **晋级标准第 2 项的读法**：「2023-12 ~ 2026-05 子时代中位净夏普」读作三段时代第三段的切片净夏普（切片首日净值记 1）在 3 个集成组上的中位数；第 5 项的 90.0× 是规格书给的绝对上限（基准档月度单边换手 × 12，跨组中位数），与阶段十三-A 的 1.15 × 基准相对口径不同；第 6 项的重叠窗（2023-12 ~ 2026-05）正是已入库 `T3_ASVOL` 逐日净值与开发窗的重叠段（2023-12-02 ~ 2026-05-31，912 天）。
3. **分层加权的实现**：权重按样本所在月份的因果币池判定；LightGBM 走 `sample_weight` / `eval_sample_weight`，CatBoost 走 `sample_weight` 与 `Pool(..., weight=)`（CatBoost 的 Pool 把特征、标签与权重存成 float32，是库的行为）；汇总里的 `val_loss` 仍是不加权的 Huber 验证损失（跨场可比），加权后的另记 `val_loss_weighted`；滑动窗的「减 24 个自然月」按共享底座的日历月加法、目标月没有这一天时取月末，前 6 折截断在 `folds.fit_start`。
4. **单场汇总的一句沿用措辞**：抬头「预测集成：…再做横截面去均值、进状态机」与集成分节标题是阶段十二-A 起的既有文案，`cs_zscore` 两场实际做的是 Z-score（同一段的映射一行写明「预测单时点横截面 Z-score（cs_zscore…）」）；为了让已入库汇总逐字节复现，本轮没有改这句。
5. **CatBoost 的 gain 占比**：CatBoost 没有 gain 接口，取 `PredictionValuesChange` 的占比代替，与 LightGBM 的分裂增益来源不同，跨子模型的平均只作定性参考。
6. **没有归因、只如实报告的两点**（见上面读法的 (1)(2)）：`P13A2_S1` 的近段（2023-12 ~ 2026-05）切片夏普没有随滑动窗 + 分层加权好转，`P13_BASE` 的近段反而是六场里最高的；`P13A2_S1` 在 LUNA 切片的亏损回到了基准附近。本轮没有为这两点做归因或追加实验，是否需要新的登记实验请研发团队裁定。
7. **模拟盘**：EVAA 等只成交过一笔的 AI 持仓，修复前看板上的最新价等于入场价（EVAA 空单的显示价离期末收盘价差一个数量级），盯市与权益一直按账本里的真实价格计算、不受影响；`--replay-booked` 只读本地行情缓存，不触发任何外网请求。

**本轮发现并修复的问题**（都在正式运行之前或只涉及对比模块）

- 单测与真实数据干跑抓到、在正式运行之前修掉的：`build_samples` 在不选 `cs_rank` 维度组时触发 `tuple.index`（特征分组开关的真实缺陷）；`build_world` 给训练池参数透传分层权重导致冒烟崩溃；`P13A2_S1` 的配置漏写 `aux_panel_dir`（崩盘防线要读它）；FoldParams 的滑动月数校验放过了 2.5 / 布尔值。
- 对比模块在伪造入库树上手算核对时修掉的：分层计数的键名与逐折登记的键名混用；`panel_end` 的封存核对误读第一场的窗口；退化 / 可开仓时点数没有在表上求值；分节嵌套；成员登记的键名与真实汇总不一致（单模型按种子、双树按「子模型:种子」）。这些只影响对比报告的生成，不影响任何实验数值。

**下一步待办**

- 请研发团队：裁定上面 7 条口径；三个候选都未获提名之后的去向（回到现役冠军 `Q1_GUARD`，或登记新的实验——读法 (1)(2) 指向的两个问题是否值得单独归因）。
- 工程侧不自行追加实验、不调参；模拟盘照常由 `run_paper_q1_guard.py --once --live-bookticker` 每小时追加，catch-up 汇总定期入库（之后重生成报告用 `--replay-booked`）；封存盲测集与实盘前瞻封存区继续不读。


### 2026-12-15 — 阶段十三：三段式数据封存（Step 1）+ 只读前瞻模拟盘（B 线 `Q1_GUARD`）+ 独立 AI 线特征、币池与风控升级（A 线 `P13_BASE` / `P13_F1` / `P13_F2` / `P13_F3`）

**任务**：`docs/TASK_BRIEF_PHASE13.md`（严格顺序 Step 1 → Step 2 B 线 → Step 3 A 线）、`docs/PHASE13_AGENTS_PATCH.md`、`docs/PHASE13A_AI_UPGRADE_SPEC.md`、`docs/PHASE13B_PAPER_RUNNER_SPEC.md`。全部数字取自已入库的汇总（`reports/paper/`、`reports/indep_ai/p13a_*/`、`reports/indep_ai/phase13a_ai_upgrade/comparison.{md,json}`、`reports/joint/phase13a_dev_panels/adapter_audit.json`）；本记录里的数值由脚本从落盘 JSON 插值、关键说法带断言（`collect_facts.py` + `gen_progress.py`，草稿在仓库外、不入库）。A 线的四场正式实验各只跑一次、零调参；窗口按 AGENTS.md 第 6 节属于**开发与内部验证池**，下面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。

**结论 · A 线（21 折开发验证窗 `2021-03-01 ~ 2026-05-31`，1,918 天；0.08% 基准档，每格是 3 个集成组的中位数 [min, max]）**

- **晋级判定（规格书第 5 节六项须同时满足）：没有任何候选满足全部六项，不提名**。逐候选：`P13_F1` 4 / 6，未通过 ① 夏普提升 ≥ +0.15、④ 换手 ≤ 1.15 × 基准；`P13_F2` 3 / 6，未通过 ① 夏普提升 ≥ +0.15、③ LUNA 减亏 ≥ 40%、④ 换手 ≤ 1.15 × 基准；`P13_F3` 3 / 6，未通过 ① 夏普提升 ≥ +0.15、③ LUNA 减亏 ≥ 40%、④ 换手 ≤ 1.15 × 基准。四场同一套 3×3 种子集成、同一套交易映射，Gate 1（全量 pytest 与 Ruff）通过。
- 全窗总表（5 档成本的净夏普各取跨组中位数；「种子组夏普极差」= 3 个集成组净夏普的最大值 − 最小值；「空仓小时」见下文）：

| 实验 | 净夏普 0.05% / 0.08% / 0.10% / 0.15% / Maker | 净夏普（基准档） | 日线最大回撤 | 净年化 | 年化换手 | Σ费用 / 初始净值 | RankIC / ICIR | 种子组夏普极差 | 空仓小时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `P13_BASE` | 1.07 / 0.96 / 0.89 / 0.71 / 1.14 | 0.96 [0.84, 1.11] | -16.13% [-20.06%, -13.95%] | 12.28% [10.22%, 14.08%] | 66.9 [60.9, 67.1]× | 28.12% | 0.095 / 0.30 | 0.27 | 20.9% |
| `P13_F1` | 1.23 / 1.11 / 1.03 / 0.82 / 1.30 | 1.11 [1.08, 1.19] | -17.58% [-20.20%, -16.37%] | 15.89% [15.44%, 17.04%] | 95.4 [94.3, 100.3]× | 40.08% | 0.103 / 0.32 | 0.11 | 1.2% |
| `P13_F2` | 0.95 / 0.80 / 0.71 / 0.46 / 1.04 | 0.80 [0.75, 0.96] | -16.22% [-16.54%, -15.13%] | 11.93% [10.78%, 14.24%] | 110.2 [105.8, 113.9]× | 46.29% | 0.104 / 0.33 | 0.20 | 0.6% |
| `P13_F3` | 1.02 / 0.78 / 0.62 / 0.21 / 1.17 | 0.78 [0.77, 0.88] | -20.96% [-22.66%, -18.60%] | 11.83% [11.72%, 13.52%] | 230.6 [220.3, 235.9]× | 96.89% | 0.114 / 0.36 | 0.10 | 0.0% |

- 逐项判定（✓ / ✗ 按未四舍五入的入库数值；基准列：P13_BASE 夏普极差 0.275、年化换手 66.9×、LUNA 切片净收益 -8.17%）：

| 候选 | ① 夏普提升 | ② 种子组极差 | ③ LUNA 减亏 | ④ 年化换手 | ⑤ abs(ρ) | ⑥ Gate 1 | 通过项数 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `P13_F1` | 0.146 ✗ | 0.11 ✓ | 76% ✓ | 95.4×（1.43× 基准） ✗ | 0.043 ✓ | ✓ | 4 / 6 | 不提名 |
| `P13_F2` | -0.162 ✗ | 0.20 ✓ | 7% ✗ | 110.2×（1.65× 基准） ✗ | 0.016 ✓ | ✓ | 3 / 6 | 不提名 |
| `P13_F3` | -0.179 ✗ | 0.10 ✓ | 28% ✗ | 230.6×（3.45× 基准） ✗ | 0.096 ✓ | ✓ | 3 / 6 | 不提名 |

- **趋势核对（任务书的停止条件）**：`P13_BASE` 对盲测窗 `B_A3`：事前写进对比模块的核对是两个日历段净收益同号，结果 2021-03 ~ 2021-12 22.67% 对 21.81%（同号）、2022-01 ~ 2022-10 3.21% 对 -5.36%（**异号**）——按事前的核对记作**趋势背离（任务书的停止条件触发，请研发团队裁定）**。任务书的原文是「在 2021-03 ~ 2022-10 子区间趋势严重背离（排除起点差 1 个月的合理差异后，如账本核算误差 > 1e-10 或因果泄露测试失败）」：整个子区间两者同号（34.45% 对 19.38%），`P13_BASE` 的账务恒等式误差最大 1.1e-14，Gate 1 通过——是否构成「严重背离」，请研发团队裁定。
- **与纯规则 `T3_ASVOL` 的日收益相关性**（中位 ρ，括号里是跨组 max abs；只在已入库 `T3_ASVOL` 运行与四场的重叠窗 2023-12-02 ~ 2026-05-31 上——口径见下）：

| 重叠窗 | 共同天数 | `P13_BASE` | `P13_F1` | `P13_F2` | `P13_F3` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 与 T3_ASVOL 的重叠窗 | 912 | -0.092（max abs 0.114） | -0.043（max abs 0.047） | -0.016（max abs 0.029） | -0.096（max abs 0.112） |

- 三段时代（每格：切片净收益 / 切片内年化夏普，跨组中位数）与三大崩盘切片（切片净收益的中位数；括号里是防线拦截 / 降级 / 撤销的三组合计次数）：

| 时代 | `P13_BASE` | `P13_F1` | `P13_F2` | `P13_F3` |
| :--- | :--- | :--- | :--- | :--- |
| 2021-03 ~ 2022-11（牛转熊 + 519 / LUNA / FTX） | 37.20% / 1.20 | 57.47% / 1.72 | 37.28% / 1.18 | 90.90% / 2.36 |
| 2022-12 ~ 2023-11（低波动震荡筑底） | -1.48% / -0.11 | 28.37% / 1.76 | 24.16% / 1.39 | 4.39% / 0.36 |
| 2023-12 ~ 2026-05（近期多轮切换周期） | 40.26% / 1.29 | 9.49% / 0.35 | 10.52% / 0.35 | -4.64% / -0.04 |

| 崩盘切片 | `P13_BASE` | `P13_F1` | `P13_F2` | `P13_F3` |
| :--- | :--- | :--- | :--- | :--- |
| 519 | -2.35% | -0.82%（8 / 15 / 0） | -1.99%（12 / 6 / 0） | -2.41%（13 / 3 / 0） |
| LUNA | -8.17% | -1.98%（12 / 0 / 0） | -7.59%（20 / 0 / 0） | -5.84%（11 / 3 / 0） |
| FTX | -1.89% | 0.33%（9 / 4 / 0） | -1.91%（7 / 4 / 0） | -1.47%（9 / 11 / 0） |

- 读法：近段（2023-12 ~ 2026-05）三个候选的切片净夏普都不如 `P13_BASE`（0.35 / 0.35 / -0.04 对 1.29）；`P13_F1` 的全窗领先来自前两段（1.72 / 1.76 对 1.20 / -0.11）。
- **特征重要性（跨种子与折的平均 gain 占比，Top-8）**：`P13_F2`——`vol_168h`（8.7%）、`fund_sum_24h`（4.8%）、`vol_72h`（4.7%）、`vol_24h_rel_btc`（4.5%）、`hl_mean_168h`（4.2%）、`basis_24h_mean`（3.6%）、`fund_sum_72h`（3.4%）、`hl_mean_12h`（3.3%）；全部 20 维扩展特征合计 33.6%。`P13_F3`——`cs_rank_vol_24h`（21.2%）、`cs_rank_ret_24h`（7.1%）、`vol_168h`（4.8%）、`vol_24h_rel_btc`（3.9%）、`cs_rank_ret_72h`（3.9%）、`cs_rank_qvol_rel_24h`（3.8%）、`cs_rank_fund_sum_24h`（3.4%）、`ret_12h`（3.0%）；扩展特征合计 54.8%（189 个 LightGBM + 189 个 CatBoost 成员 × 折）。
- **两个要连同结果一起读的结构性事实**：(1) `P13_BASE` 有 4 折（测试窗 2022-06 ~ 2022-08、2023-06 ~ 2023-08、2023-09 ~ 2023-11、2024-06 ~ 2024-08）全部 9 个种子早停在第 1 ~ 22 轮（横向对比第 8b 节把「全体成员最佳提升轮 ≤ 10」的 3 折记作早停折：2023-06 ~ 2023-08、2023-09 ~ 2023-11、2024-06 ~ 2024-08），去均值后的预测幅度（三个集成组、逐折取最大）只有 0.02% ~ 0.27%，在 ±0.20% 的开仓门槛附近或以下，AI 腿随后的整月几乎没有成交——空仓小时 20.9% [19.0%, 21.4%]，任一集成组没有成交的月份：2022-07 ~ 2022-08、2023-07 ~ 2023-11、2024-07 ~ 2024-08；训练池放宽到 Top-50 的三个候选不再出现这种现象（`P13_F1` 空仓小时 1.2% [0.8%, 1.2%]，没有空仓月；`P13_F2` 空仓小时 0.6% [0.5%, 1.1%]，没有空仓月；`P13_F3` 空仓小时 0.0% [0.0%, 0.0%]，没有空仓月）。各场全体成员的最佳提升轮范围：`P13_BASE` 1 ~ 752，`P13_F1` 22 ~ 837，`P13_F2` 28 ~ 1000，`P13_F3` 23 ~ 1113。(2) 扩展面板里 5m 微结构列的覆盖随 Binance 归档的发布历史变化（更早的月份没有记录；逐月看：持仓量自 2021-12 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11；taker 比例自 2022-06 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11、2022-01 ~ 2022-04；头部交易者仓位比自 2023-01 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11、2022-01 ~ 2022-04、2022-07 ~ 2022-11；全局多空账户比自 2022-02 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11），第一段时代里覆盖明显不足、第二段时代起才齐全（各时代的非空占比；缺失原样留 NaN 交给树模型，没有记录的月份里对应的扩展特征不起作用）：

| 时代 | 面板行数 | `m5_oi_close` | `m5_taker_ratio_q90_q10` | `m5_top_ls_pos_close` | `m5_global_ls_acc_close` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2021-03 ~ 2022-11（牛转熊 + 519 / LUNA / FTX） | 1,997,044 | 61.4% | 40.4% | 10.3% | 58.2% |
| 2022-12 ~ 2023-11（低波动震荡筑底） | 1,582,205 | 100.0% | 99.9% | 97.0% | 100.0% |
| 2023-12 ~ 2026-05（近期多轮切换周期） | 8,425,362 | 99.9% | 99.9% | 99.9% | 99.9% |

**结论 · B 线（只读前瞻模拟盘，冻结冠军 `Q1_GUARD`，实盘前瞻封存区）**

- 首次真实前瞻回放 329 个已闭合小时（2026-12-01T00:00 ~ 2026-12-14T16:00 UTC，入库于 2026-12-14T17:55 UTC）：Taker 账期末权益 g1 / g2 / g3 = 10,114.38 / 10,085.83 / 10,102.62 USDT（1.14% / 0.86% / 1.03%），中位 1.03%；Maker 账中位 1.06%。中位集成组的四腿损益（USDT）：cta +20.44、carry +0.00、oi +235.43、ai -153.18、total +102.62。发出订单 g1 / g2 / g3 = 137 / 138 / 131（按腿：ai 307、cta 63、oi 36），紧急平仓 9 / 9 / 9，Maker 成交率中位 99.2%；告警 0 条；哈希链账本 329 条记录、尾哈希 `19567d81e875…`，链校验通过，账本里没有任何私钥 / 签名 / 下单接口字样。
- AI 权重冻结于 2026-12-14T16:57 UTC（提交 `90ffc2e`）：用 `<= 2026-11-30T23:00 UTC` 的数据训练（拟合段 2023-05-01 ~ 2026-10-31、153,070 行，验证段 3,480 行；最后一个标签在 2026-11-30T20:00 UTC 之前闭合），之后永不重训、不做早停。训练 / 模拟盘特征一致性体检 860 / 860 对（资格不一致 0、NaN 模式不一致 0、最大偏差 0.0e+00）。
- **这只是前 13.7 天的前瞻观察，不构成任何验收证据**：329 小时里夏普、回撤都没有统计意义；Catch-up 用的是已闭合 K 线的回放成交（Maker 成交率约 99% 是补齐窗口的假象，实时挂单未必如此）；Carry 腿在这 329 小时里一笔订单都没有发出。之后由 `run_paper_q1_guard.py --once --live-bookticker` 每小时追加。

**做了什么**

1. **Step 1 · 三段式数据封存**（提交 `69bd23e`）：`AGENTS.md` 新增第 6 节，照录 `docs/PHASE13_AGENTS_PATCH.md`（开发与内部验证池 `2020-01-01 00:00 ~ 2026-05-31 23:00 UTC`、封存盲测集 `2026-06-01 00:00 ~ 2026-11-30 23:00 UTC`、实盘前瞻封存区 `2026-12-01 00:00 UTC` 起；Phase 13+ 的研究脚本与适配器必须在数据入口显式传入 `sealed_from = DEV_SEALED_FROM` 并断言 `max(timestamp) < sealed_from`，违反即 `ValueError`；解封盲测集的入口本仓库不存在、本阶段不得新增）。常量落在 `src/config.py`（`DEV_SEALED_FROM` / `FORWARD_SEALED_FROM` / `assert_sealed`），联合层适配器的 `SEALED_FROM` 与后者相等（测试锁定）。
2. **B 线 · 只读前瞻模拟盘**（提交 `90ffc2e`、`4f78472`、`0f10362`、`ae24205`）：顶层只读包 `src/paper/`（`market_feed` / `model_freeze` / `shadow_ledger` / `reporter` / `runner`），入口 `scripts/run_paper_q1_guard.py`，配置 `configs/paper/paper_q1_guard.yaml`（策略与 AI 线常数只来自 `configs/joint/p12b_quad_q1_guard.yaml`）。安全边界由 AST 与正则双向锁定：零私钥、零签名、零下单、零进程派生，只允许标准库 `urllib` 直连 Binance 公共行情接口白名单；模块集合与导入白名单同样锁定。模型冻结只做一次（9 个种子，清单带提交号与配置摘要）；Taker / Maker 双影子账本；哈希链账本逐小时追加；入库 `reports/paper/q1_guard_status.md` 与 `q1_guard_catchup_summary.json`。执行中途发现并修复两处：训练 / 模拟盘特征一致性体检原来按面板相对小时索引配对而落空（860 对里 0 对公共），改为按绝对决策时间配对（现在 860 / 860），并给「体检落空 / 资格不一致 / 偏差超限」加了告警；metrics 序列解析补上毫秒整数。四份规格的落盘报告都对着哈希链账本逐项对账（链校验、权益、订单数、无私钥字样）。
3. **A 线 · 独立 AI 线升级**（本次提交）：在 `src/indep_ai/` 既有的九个模块内新增全部**默认关闭**的开关——训练 / 交易币池解耦（`universe.train_top_n: 50`、`universe.train_min_adv_usd: 20000000`）、因果崩盘防线（`trading.crash_guard`：只用已闭合的 [t − 72h, t − 1h]，24h 收益 ≤ −25% / 相对 72h 高点回撤 ≤ −35% / 标记价对指数价偏离 ≥ 3% 任一触发即拦下新方向为做多的开仓、反手做多降级为只平旧仓）、20 维扩展特征（`window.extended_features`：相对 BTC 4 + 横截面排名 6 + 溢价 / 基差 4 + 5m 微结构 6，参照池 `window.cs_rank_pool` 缺省 `train`）、排序高斯标签（`window.label_mode: cs_rank_gauss`）、异构双树集成（`model.kind: lgbm_catboost_blend`，50% + 50%）与只读诊断 `diagnostics.feature_importance`。默认关闭的证明：`A3`（LightGBM）与 `R_B3`（CatBoost）两场的冒烟汇总与配置快照对基线提交 `4f78472` 的 SHA-256 黄金摘要逐字节相同；在真实 `data/panel` 上用基线检出与当前代码各铺一遍 A3 样本表（157,200 行），序列、表格特征、标签等全部数组的 SHA-256 逐位相同；阶段九 ~ 十二的已入库汇总 / 快照 / 黄金摘要复现测试全部通过。开发面板由 `scripts/build_p13a_dev_panels.py` 从 `data_ext/` 只读导出（13,446,296 行输入，因果过滤剔除 978,290 行零成交占位行、其中真实成交过的 0 行；保留 12,468,006 行 / 667 个合约 / 77 个月分区；同名复用断层 2 处：COCOS_OLD/USDT、LUNA_OLD/USDT；5m metrics 原始 134,957,938 行、去重 75,255 行、聚合出 11,234,497 个微结构小时，其中 1,639 个因有效记录不足 6 条整行记 NaN；导出 2084 秒，两套面板落盘前后都断言封存）。四场正式实验各只跑一次：耗时 `P13_BASE` 237 秒、`P13_F1` 405 秒、`P13_F2` 551 秒、`P13_F3` 1591 秒（CPU）。横向对比 `scripts/compare_phase13a.py` 只读入库汇总与本地明细，按规格书第 5 节判定；另加两节只描述、不参与判定的小节（5m 微结构列的覆盖、空仓月份与早停折）。
4. **测试**：`tests/test_phase13a_ai_upgrade.py` 覆盖封存常量与断言、导出与微结构聚合的手算值、默认关闭与黄金摘要、训练池解耦、崩盘防线（含缺线顺延指令的撤销 / 降级与「防线看不到决策柱及之后」的扰动测试）、扩展特征的因果性与分块不变性、排名与排序高斯标签的手算值、集成与重要性、配置登记、四份配置的冒烟报告、在伪造的入库树上手算核对的横向对比；全量 `pytest -q` → 1308 passed，`uvx ruff check --select F,E9,B src/ scripts/ tests/` 只剩锁定裁判层 `src/judge/` 既有的 6 条 B905。

**口径说明，请研发团队确认**

1. **横截面排名特征的参照池**：`P13_F2` / `P13_F3` 登记为 `train`——排名在样本表于决策时点的全部行（训练池 Top-50）内计算；规格书只写「当期活跃池内」，另一种读法是只在 Top-20 交易池内排名（开关 `window.cs_rank_pool: trade`，默认关闭、已实现并有测试）。本阶段按登记的缺省值执行、没有看过两种口径的结果；若研发团队要的是 `trade`，需要作为新的登记实验另行批准，不在本阶段追加。
2. **排序高斯标签的折内尺度**：「折内 fit 段标签横截面标准差的中位数」读作原始 24H 标签的横截面样本标准差（ddof=1）在各决策时点上的中位数，乘在无量纲的 Z 值上。
3. **CatBoost 的 gain 占比**：CatBoost 没有 gain 接口，取 `PredictionValuesChange` 的占比代替；与 LightGBM 的分裂增益来源不同，`P13_F3` 的跨子模型平均只作定性参考。
4. **与 `T3_ASVOL` 的相关性**：开发验证窗没有一份贯穿全程的 `T3_ASVOL` 逐日净值（现役最优纯规则的入库运行只覆盖 2023-12-01 起），规格书的「在 21 折开发窗上计算」只做到了后段——相关性只在四场与它的重叠窗（2023-12-02 ~ 2026-05-31）上计算，晋级标准第 5 项就取这一段的 abs(中位 ρ)；2021-03 ~ 2023-11 没有参照。同一套规则在早期历史盲测窗上的单跑 `B_T3` 是联合层产物，阶段十二-A 的隔离锁不允许 `src/indep_ai/` 引用联合层报告路径，所以没有拿它充当早段的参照、也没有动那把锁；若研发团队想要早段的参照，需要另行批准一个只读例外。
5. **崩盘防线的边界**：只拦新方向为做多的开仓，空头开仓与已有多仓的退出不经过；锁定的 24H 决策 + 24h 缺线作废下，顺延的建腿指令活不到下一个决策点，`cancel_pending` 分支实际不触发（测试在放宽缺线作废的场景里覆盖了它）；防线与资金费过滤都只在有预测的决策时点生效。全窗的触发计数（含三大切片；每组的计数，跨组中位 [min, max]，三大切片里的拦截见上表）：`P13_F1` 拦截新开多 17 [17, 19] / 反手降级 8 / 撤销顺延 0；`P13_F2` 拦截新开多 19 [18, 21] / 反手降级 7 / 撤销顺延 0；`P13_F3` 拦截新开多 16 [15, 16] / 反手降级 10 / 撤销顺延 0；「标记价对指数价偏离 ≥ 3%」在开发窗里一次都没有命中。
6. **5m 微结构数据**：有效 5m 记录不足 6 条的小时整行记 NaN、分位数取线性插值；这些列的覆盖随 Binance 归档的发布历史变化（持仓量自 2021-12 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11；taker 比例自 2022-06 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11、2022-01 ~ 2022-04；头部交易者仓位比自 2023-01 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11、2022-01 ~ 2022-04、2022-07 ~ 2022-11；全局多空账户比自 2022-02 起齐全（月内非空占比 ≥ 95%），覆盖不足 5% 的月份：2020-01 ~ 2021-11），缺失原样留 NaN 交给树模型——所以第一段时代的前半段里 `P13_F2` / `P13_F3` 的 20 维扩展特征实际只有相对 BTC、横截面排名与溢价 / 基差三组有值。
7. **`P13_BASE` 的空仓月**：锁定的早停 + 固定 ±0.20% 开仓门槛在这段窗口上让 4 个折的预测塌到门槛附近或以下，AI 腿随后整月几乎没有成交（阶段十一的 `A3` 运行没有任何空仓月）。这是方法论在开发窗上的真实表现，本阶段没有为此改任何常数；是否在 Phase 14 之前处理（例如早停下限、门槛随预测幅度缩放）属于新的研究决定，不在本阶段的调参范围。
8. **资金费过滤在这段窗口上的反事实**：被拦截指令自己的 24h 净损益（初始净值单位；跨组中位 [min, max]）`P13_BASE` +0.0644 [-0.0108, +0.0756]（688 条）；`P13_F1` +0.0113 [-0.1072, +0.0623]（806 条）；`P13_F2` +0.0336 [+0.0260, +0.0631]（832 条）；`P13_F3` -0.0438 [-0.0562, -0.0419]（846 条）——为正 = 过滤放弃了收益。过滤阈值沿用阶段十一，未改。
9. **窗口性质的两个标签**：单场汇总的抬头按既有规则自动标「窗口性质：历史研究对照窗」（窗口碰到 2023-12 ~ 2026-11），横向对比另注明它按 AGENTS.md 第 6 节属于开发与内部验证池；两者说的是同一件事——这里的一切都只是开发期对照。补丁原文要求写入「防泄露与样本外纪律」章，而 AGENTS.md 此前没有这一章，工程侧把它立为第 6 节并照录条款。
10. **模拟盘的几处事实**：预热行情来自 `data_ext/`（经联合层只读适配器，只读到前瞻起点前一小时）而冻结模型训练用的是 `data/panel`（一致性体检 860 / 860、最大偏差 0.0e+00）；组合波动缩放在前 20 个已闭合日收益凑齐之前取 s_vol = 1；Catch-up 用已闭合 K 线的回放成交，Maker 成交率约 99% 是补齐窗口的假象；Carry 腿在前 329 小时里零订单；本机代理地址只经命令行 `--proxy` 传入；`bookTicker` 偶发 403 时按缺省处理并告警。
11. **`P13_F1` 的首次启动**：在读扩展面板时崩溃（`load_aux` 里 `assert_sealed` 少传 `sealed_from`，冒烟走合成扩展面板覆盖不到这条真实文件路径），发生在训练之前、没有写任何报告或输出；修复并补了走真实按月分区扩展面板的测试，又在真实开发面板上把 `P13_F3` 的全部开关静默干跑通过（控制台静默、不落盘、不看绩效数字）之后才重新启动——正式运行仍然只有一次。

**本轮发现并修复的问题**

- A 线开发中由测试或通读暴露、并在正式运行之前修掉的真实缺陷：`seed_predictions` 对树模型也执行 torch 保存；`btc_context` 在 `cs_rank_pool: trade` 时崩溃；CatBoost 的重要性接口没有 `Gain` 类型；联合层 `snapshot` 把训练池的两个键泄漏进阶段十二-A 的配置快照（会让已入库汇总无法逐字节复现）；导出脚本 `--end` 为空时的格式化错误；以及上面第 11 条的 `assert_sealed` 调用。
- 横向对比模块在伪造的入库树上手算核对时修掉的问题：成本档标签未用统一名称、表格单元里的竖线、重要性说明里直接打印了原始字典。
- 全量 pytest 在对比报告落盘之前抓到、都已修掉的四处：阶段十三-A 的 ✓ / ✗ 辅助函数与裁决 2 的 `_mark` 同名，把阶段十 / 十一两份入库对比里的「达成 / 未达成」改成了符号（改名 `_p13_mark`，两份入库对比重新生成后逐字节复现）；单场汇总崩盘防线小节的注释里写了 `outputs/` 路径（独立 AI 线的非对比模块不得点名其他分支的路径；去掉路径后 `P13_F1` / `P13_F2` / `P13_F3` 三份 `summary.md` 按入库 JSON 重新渲染，只有这一行变化）；横向对比模块读了联合层产物（见口径第 4 条）；`pipeline.py` 的一段文档字符串点了联合层的模块路径（改成文字描述）。这四处定向测试与冒烟都覆盖不到，是全量测试里的隔离与「入库逐字节复现」用例抓出来的。
- 没有改、只如实报告的：`P13_BASE` 的空仓月（第 7 条）、资金费过滤的反事实中位为正（放弃了收益）的 `P13_BASE`、`P13_F1`、`P13_F2` 与为负（避开了亏损）的 `P13_F3`（第 8 条）、年化换手超过登记上限的候选：`P13_F1`（1.43× 基准）、`P13_F2`（1.65× 基准）、`P13_F3`（3.45× 基准）。

**下一步待办**

- 请研发团队：裁定上面 11 条口径（尤其是第 1 条排名特征的参照池）；就 A 线三个候选都未获提名之后的去向做出裁定（是否回到现役冠军 `Q1_GUARD`，或登记新的实验）；决定 `P13_BASE` 空仓月现象与资金费过滤反事实是否需要在 Phase 14 之前处理。
- 工程侧不自行追加实验、不调参；模拟盘由 `run_paper_q1_guard.py --once --live-bookticker` 每小时追加，catch-up 汇总定期入库；封存盲测集与实盘前瞻封存区继续不读。
