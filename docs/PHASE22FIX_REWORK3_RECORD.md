# Phase 22-FIX · 第三轮独立验收与收尾 · 工程记录（2026-12-24）

> 任务书：《Phase22FIX 第三轮独立验收与收尾任务书》（研发团队随任务下达；判定「部分通过，暂缓合并」）。基线 `067816e80` → `603b808cc`（8 个提交、25 个文件）；
> 本轮代码提交见第 1 节。**不启动正式训练、不改动历史 78 格、不把测试提速当作合并的唯一条件；不对唯一原盘执行 `--cleanup-publication`，故障演练一律在
> 临时根目录用合成数据做。** 封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）：本轮没有读取任何行情；对登记到 `2026-11-30` 的入库汇总 /
> 报告，本轮起测试与生产入口一律先过元数据核验、不合规不读取（第 5 节；开发过程中的一次例外见第 9 节披露）。分支 `fix/p22-engineering-hardening`，仍不合并 `main`。

## 0. 结论摘要

本轮把任务书的五项（P0 §2 / §3 / §4、P1、§7）全部落地，代码提交 `c71d991` + `618b883`：五个反例在基线 `603b808` 上重现、逐项修复并有回归测试（第 2 节）；日常档与 Gate 1 档不再读取任何登记到 `2026-05-31` 之后的入库汇总 / 报告（受限副本探针 + 审计钩子找出 39 条用例（日常档 25 条、Gate 1 档的慢用例 14 条），全部改为最小黄金样本 / 合成输入 / 历史档，第 5 节）；Gate 测试记录升到格式 v4，消费端只从内嵌的脱敏 JUnit XML 重算逐项结果并全量交叉对账（第 6 节）。正式记录（`618b883`，干净检出）：Gate 1 档 **2,371 passed、0 skip**，必测项 26 个文件 519 个 ID 全部实际通过；全量档 **2,371 passed, 107 skipped**（全部是按封存红线不读取的历史档用例，不计入 passed）；日常档 1,770 passed 85.87 秒；Linux 无 torch 子集 552 passed / 5 skipped；Ruff 恰好 6 条基线。计时勘误：返工复验日常档连续 3 次的中位数是 96.44 秒（第 7 节）。**没有达成 / 需要裁定的**：三组以入库产物为底的用例进历史档后在本机失去 Gate 1 覆盖；同大小改写在默认读回里仍要到解析 Parquet 时才暴露；是否合并 `main` 照任务书暂缓（第 9 节）。

## 1. 范围与提交

| 提交 | 内容 |
| :--- | :--- |
| `c71d991` | 代码与测试（23 个文件，+2,222 / −468）：`src/data_ext/batch2.py`、`scripts/data_ext/ingest_batch2.py`（第 3、4 节）；`src/joint/compare_p12b.py`、`src/indep_ai/compare_p9.py`、`scripts/compare_phase14_t3_guard.py`、`tests/landed_paths.py` 与 14 个测试文件（第 5 节）；`scripts/compare_phase22.py` 与两个记录器测试文件（第 6 节）；新增 `tests/test_phase22_fix_rework3_batch2.py`（12 项）、`tests/test_phase22_fix_rework3_gate1.py`（24 项） |
| `618b883` | Gate 1 档范围上的 open 审计（占位探针）另查出的 5 条慢用例加元数据守卫（阶段八的「假仓库」三条、阶段十一的正式分支渲染、阶段十二-B 的旧窗各节）；`compare_p9.registered_window` 的文档串去掉联合层模块路径（分支隔离的记号检查） |
| （文档提交） | 本记录、AGENTS.md / PROGRESS.md、计时勘误、重新生成的阶段二十二横向对比 |

没有改动的：锁定底座（`src/data/`、`src/judge/`、`src/paper/`、`src/indep_ai/dataset.py`、`configs/{base,spot,metrics}.yaml`、`tests/test_anti_leakage.py`）、
历史 78 格与任何已入库的策略汇总、`data_ext/` 原盘上的任何文件（第 8 节的只读核对：18,064 个文件核对前后大小与修改时间不变）。

## 2. 反例：修前 / 修后

全部在临时根目录用合成数据重现（`outputs/_p22fix_rework3/repro_cases.py`；修前 `cases_baseline_603b808.json`、修后 `cases_after_fix.json`）。
每个场景走真实的解析器、状态库、发布逻辑与命令行入口。

| 反例 | 场景 | 修前（`603b808`） | 修后（`c71d991`） | 回归测试 |
| :--- | :--- | :--- | :--- | :--- |
| A1 清理删掉唯一完整的副本 | 没有发布日志；正式目录缺一个分区（ETH）；暂存区留着含两个分区的 `retired-example` | `--cleanup-publication` **退出码 0**，输出 `{'removed': ['retired-example'], 'kept': []}`、「发布状态 clean」；文件副本 353 → 351；此后读 ETH → `FileNotFoundError` | 状态 `interrupted`、不可读（文件集合与状态库 ok 单元应当落成的分区对不上）；清理**退出码 3**，`removed: []`、`kept: ['retired-example']`、`refused: ['正式目录不是一份验证过的完整版本…']`；副本 353 → 353；读回 `PublicationInterrupted`（列出候选副本，提示先恢复） | `test_a1_cleanup_keeps_the_only_complete_copy_and_refuses_to_touch_an_unverified_formal_dir` |
| A2 同大小损坏 + 清理 | 已提交的发布日志；正式目录的 BTC 分区被原地改写、大小不变（5,112 字节）；暂存区留着旧版 `retired-…` | 清理**退出码 0**，旧版被删；读回 `ComputeError`（parquet 不合规）；`--check-raw` **退出码 0**「通过」 | 清理**退出码 3**（`verify_formal` 内容级核验：正式目录与发布日志登记的当前版本内容不同），旧版原样保留；`--check-raw` 退出码 3「缺证」并说明不证明正式版本；`--check-publication` 退出码 3 | `test_a2_cleanup_recognises_a_same_size_corruption_and_keeps_the_retired_copy`、`test_cleanup_has_a_positive_case_and_reports_failures_as_kept` |
| A3 恢复挑了错的副本 | 没有发布日志、正式目录不在；暂存区的 `retired-example` 两个键都比原始页晚 1 小时 | `--recover-publication` → `restored_orphan`，状态 `clean`、可读；原始页的两个键都不在了 | 恢复拒绝（`RuntimeError`：「确认不了唯一完整的副本…键的取值不同…不动任何目录，请人工检查」）；状态 `interrupted`、不可读；候选副本保留在暂存区 | `test_a3_recovery_does_not_pick_a_copy_that_cannot_be_confirmed_from_trusted_raw_pages` |
| B1 不完整的正式目录照常可读 | 已提交的发布日志；发布之后 ETH 分区被外部删掉 | 状态 `modified` 但 `readable: true`；`load_batch2` 照常返回 173 行（只剩一个产品） | `readable: false`；`load_batch2` 抛 `PublicationInterrupted`（写明候选副本；要读上一版须显式 `previous=True`，且只读经内容证据验证过的副本，provenance 记来源与回退原因） | `test_b1_read_refuses_by_default_when_a_published_version_is_no_longer_complete`、`test_read_can_explicitly_fall_back_to_a_verified_previous_version` |
| B2 发布被拒却报成功 | 一个 ok 单元的原始文件丢失、重新获取后首页键变了（`history_lost`） | 采集**退出码 0**，汇总 `status: 已完整下载并验证`、`publication.published: false`；`--check-raw` **退出码 0**「通过」 | 采集**退出码 1**，日志「本轮重建没有发布：采集结果不能当作新版本使用」；汇总四个判断分列（原始文件有效 True / 下载计划完整 True / 这一轮已发布 False / 正式目录当前可研究 True）、`version: previous`、`usable: false`；`--check-raw` 退出码 0 但明说「不证明正式目录是一份完整的版本，下游须另行强制调用 --check-publication」 | `test_b2_a_refused_publication_exits_nonzero_and_the_summary_never_calls_it_usable` |

## 3. P0 §2 · 清理与恢复必须先核验正式版本（`src/data_ext/batch2.py`）

* **证据在写入时留下**：发布日志升到格式 2，逐 Parquet 记 `old_evidence` / `new_evidence`——大小、SHA-256、行数、键数、键集 SHA-256
  （键集摘要对「合约 | 时刻」这类业务键做规范化后取哈希，与 Parquet 编码、行序无关）。恢复、清理、读回、`--check-publication` 都只认这份证据。
* **没有日志的落地也有独立登记册**：`raw_evidence` 解析每个 ok 单元的原始页（原始文件先过大小 + SHA-256），推出每个分区应当有的行数与键集；
  A1、A3 两类「没有日志」的场景就是靠它对出来的。既没有日志、又对不上可信原始页（或没有独立登记册）的目录：**保留，不自动挑选**。
* **每源发布锁** `_publish/<dataset>.lock`（`msvcrt` / `fcntl` 单字节锁，进程内可重入；`PublicationBusy`、只读探针 `lock_busy`）：
  `_rebuild`、`_publish`、`recover_publication`、`cleanup_publication` 全程持锁。
* **恢复的状态机**：`abandoned_build` / `restored_previous`（就地重新登记上一版为已提交，证据沿用）、`kept_new`、`already_published`、
  `modified_outside_publish`、`restored_orphan`（只有在没有日志、候选与可信原始页逐分区相同且确实唯一时才发生，并补写一份登记用的日志）。
  日志读不出 → 不动任何目录。
* **两处自动删除**的清点：`_rebuild` 删陈旧 `build-*`（原来在任何恢复之前删；现在移到恢复之后、且只删确认不是候选的）与 `_publish` 提交后的
  `rmtree(retired)`（改为 `_discard_retired`：旧版与 `old_evidence` 内容相同、且已无其它保留价值才删；删不掉记 `kept` + 原因，不记「已移除」）。
* **读回分级**：高频读取只过便宜闸门 `publication_state`（文件集合与大小，对照发布日志或状态库登记的成功范围；不读内容）；
  内容级 `verify_formal` 只在发布 / 恢复 / 清理 / `--check-publication` 做，不在读路径上全量重扫。
* 新增只读入口 `scripts/data_ext/ingest_batch2.py --check-publication`（退出码 0 / 3；`check_publication_cli`）。
  `--check-raw` 保留「只核对原始文件」的语义，输出里明说它不证明正式版本。

**残余（如实）**：便宜闸门只看大小与文件集合，所以「同大小原地改写」在**默认读回**里仍要到解析 Parquet 时才以 `ComputeError` 暴露（A2 修后的读回结果）；
发现它的是内容级的 `--check-publication` 与清理 / 恢复前的 `verify_formal`。读路径上不做全量哈希是有意的（高频读取），是否给读路径加可开关的内容核验留裁定。

## 4. P0 §3 · 读取、采集退出码与发布结果要一致（`scripts/data_ext/ingest_batch2.py`）

* 已知不完整的正式目录：默认拒绝读取；`previous=True` 只读经 `_same_content` 验证过的上一版副本，返回的 provenance 写明 `source: previous`、版本与回退原因。
* 汇总里四个判断分列：`raw_valid`、`plan_complete`、`published`、`researchable`，另记 `version`（`current` / `previous` / 空）与顶层 `usable`
  （四个源都在、且都已发布并可研究）。`complete` 保持下载语义不变。
* 发布被拒 → 采集**退出码 1**，日志与汇总都不把这一轮的结果叫作新版本。
* 「恢复原始键、同时保留新增键」的重建可以正常发布（回归测试里的正向重发布）；上一轮的失败页、清单键替换、只读不写三类反例继续在测试里。

## 5. P0 §4 · 封存隔离覆盖测试调用链

### 5.1 生产与测试共用同一份元数据核验

* `compare_p9.registered_window(snapshot)`：只解析入库配置快照里登记的数据窗口（`registered` / `sealed` / `unverifiable`）。
  `rule_source_verdict(..., identity=False)` 是纯元数据口径；大小不符时写明「未打开汇总和净值文件（配置快照已解析）」（§1 E 的文案）。
* `src/joint/compare_p12b.py`：`T3_GUARD` 对照先过 `p14_source_verdicts` / `p14_refusal`（纯规则场次走完整判词、联合场次只看元数据），
  有一个来源不合规即 `SealedSourceError`，`scripts/compare_phase14_t3_guard.py` 打印逐场判词并退出码 2、不出报告；
  入库汇总登记的右端越过 `2026-05-31` 即拒绝；本地账本一律 `read_ledger(path, until=P14_SEAL_END)`，且账本最后一小时必须等于入库登记的回放终点。
* `tests/landed_paths.py`：`needs_dev_window_reports(*folders)`、`needs_p14_sources()`——打 `historical` 标记；来源的配置快照缺、没登记窗口、或右端越过
  `2026-05-31` 即 skip，原因写明是哪个目录、什么判词。`scripts/compare_phase22.py` 的静态清点名单 `NEEDS_DECORATORS` 与它逐个核对（第 6 节）。

### 5.2 日常档 / Gate 1 档里读跨窗入库产物的用例：清单与处置

**怎么找全的**（都在临时 worktree `trading_wt_p22fix4_probe` 里做、用后已删除，原盘零改动；脚本与日志在 `outputs/_p22fix_rework3/`）：

1. 只读清点入库配置快照：230 份里 65 个运行目录登记到 `2026-11-30`（`cross_window_inventory.txt`），另有 12 个阶段四 ~ 十二的对比目录与路线 A 归档报告
   （路线 A 的评估区间按其规格书是 `2023-12-01 ~ 2026-11-30`）。
2. 把这些文件换成无数据占位，跑日常档：**24 failed / 1,728 passed / 5 skipped**（`restricted_copy_daily_before_fix.log`）——失败的 24 个就是内容上依赖跨窗入库产物的用例。
3. 审计钩子记录每一次 Python 级 `open`（`probe_open.py`，串行跑日常档两轮：先盯跨窗目录、再盯 `reports/ archive/ outputs/ data/` 全部）：
   打开非配置快照跨窗文件的恰好是这 24 个；另有 1 个打开 `reports/portfolio/phase8_p0_audit/p0_audit.json`（没有配置快照、占位探针没覆盖到）。
   其余打开的都是配置快照本身（守卫在读元数据）或开发窗内的运行（Phase 13 起）。

**分档变化**（旧 ID → 迁移后 ID → 仍然覆盖的风险 → 执行入口；「历史档」= `historical` 标记，日常档与 Gate 1 档都不选，全量档 `pytest -m historical` 才跑，
本机来源登记到 `2026-11-30` → 全部 skip、不读取；逐个用例的来源与本机判词见 `outputs/_p22fix_rework3/historical_guard_table.md`）：

| 旧 ID | 迁移后 ID | 仍然覆盖的风险 | 执行入口 |
| :--- | :--- | :--- | :--- |
| `test_phase9_indep_ai.py::test_phase9_ai_summaries_regenerate_byte_for_byte[*]`（6） | 同 ID（历史档）+ **新增** `test_phase9_config_snapshots_regenerate_from_the_locked_configs_alone[*]`（6） | 配置快照逐字节复现 → 日常档新用例（只读配置快照）；入库 summary.md 重渲染 → 历史档。报告排版另有合成汇总上的既有用例 | 日常档 / 全量档 |
| `test_phase9_indep_ai.py::test_phase9_sample_inventory_regenerates_byte_for_byte` | 同 ID（历史档） | 同上（样本盘点） | 全量档 |
| `test_phase10_ai_r15.py::test_phase9_params_are_untouched_and_render_the_committed_config_line[*]`（6） | 同 ID（日常档；对照物换成最小黄金样本 `PHASE9_CONFIG_LINES`） | 阶段十配置不改阶段九规则、配置行逐字不变。样本 `2026-12-24` 在基线提交 `603b808` 的检出上只用锁定配置算出（`phase9_config_lines_baseline.json`）；它与入库汇总里的配置行相等由该提交上的正式 Gate 1 记录（`outputs/_gate1/p22fix_rework2.json`，这 6 个 ID 对照入库汇总实际通过）作证 | 日常档 |
| `test_phase12a_quad_and_tcn.py::test_zero_regression_reports_the_hourly_deviation_wherever_it_was_measured` | 同 ID（日常档；输入换成冒烟管线汇总 + 正式形状的零回归块）+ **新增** `test_landed_q0_zero_regression_block_is_formal_and_matched_hour_by_hour`（历史档） | 零回归块的排版（逐小时偏差取自本地账本 / 缺明细记未核对）→ 合成输入；入库 Q0 的那一块本身 → 历史档 | 日常档 / 全量档 |
| `test_phase4_compare.py::test_committed_reports_cover_the_whole_matrix`、`::test_fake_summaries_only_use_keys_that_real_files_write`、`::test_committed_report_matches_the_committed_summaries` | 同 ID（历史档） | 入库矩阵 / 排版键 / 入库对比报告与汇总相符——真实归档复现。排版、Gate 标注、Exp E 接线、命令行入口另有合成输入上的既有用例 | 全量档 |
| `test_phase4_compare_s2.py::test_committed_stage2_reports_match_the_committed_comparison` | 同 ID（历史档） | 同上 | 全量档 |
| `test_phase5_portfolio.py::test_comparison_reads_the_committed_summaries` | 同 ID（历史档）+ **新增** `test_comparison_reads_synthetic_summaries_and_renders`（日常档） | 读取 / 排版 / 落盘 → 合成六场汇总（`write_fake_summaries`） | 日常档 / 全量档 |
| `test_phase5_portfolio.py::test_comparison_rejects_smoke_or_missing_summaries`、`::test_comparison_cli_writes_into_a_given_directory` | 同 ID（日常档；输入换成合成汇总，命令行的 `REPO_ROOT` 指向替身根目录） | 冒烟 / 缺文件 / gate_1 拒绝路径、命令行落盘 | 日常档 |
| `test_phase6_tri_pillar.py::test_comparison_reads_the_committed_summaries_and_the_cli_writes_the_report` | 同 ID（历史档） | 真实归档复现；合成汇总上的读取 / 排版 / 拒绝用例既有 | 全量档 |
| `test_phase8_audit_micro.py::test_committed_comparison_matches_what_the_current_code_generates`、`::test_phase8_summaries_carry_the_research_window_label_and_earlier_phases_do_not` | 同 ID（历史档） | 真实归档复现。窗口标注函数另有合成汇总上的用例（`test_research_window_note_marks_later_phases…`）；以入库汇总为底的「假仓库」用例见下（同样进历史档） | 全量档 |
| `test_phase7_rp.py::test_phase5_and_phase6_summaries_regenerate_byte_for_byte[*]`（9）、`::test_phase7_summaries_regenerate_byte_for_byte[*]`（5）、`::test_comparison_reads_the_committed_summaries_of_all_ten_runs`、`test_phase8_audit_micro.py::test_phase8_summaries_regenerate_byte_for_byte[*]`（6）——原在 Gate 1 档（slow、未守卫） | 同 ID（历史档） | 旧实验汇总逐字节复现 | 全量档 |
| `test_phase7_rp.py::test_y1_supplement_tallies_the_committed_trade_count`、`test_phase11_dual_audit.py::test_published_t3_windows_come_from_the_landed_phase8_audit_and_match_the_local_t3_ledger`（原日常档；后者在占位探针之外由审计钩子查出） | 同 ID（历史档） | 本地明细 / 入库体检与汇总的交叉核对 | 全量档 |
| `test_phase17_sealed_boundary.py::test_landed_t3_guard_report_is_reproduced_with_the_seal_truncated` | `test_landed_t3_guard_report_numbers_are_reproduced_from_verified_sources`（历史档，`needs_p14_sources`） | `T3_GUARD` 对照的真实归档复现；缺合规来源即缺证、不计通过 | 全量档 |
| `test_phase8_audit_micro.py::test_comparison_reads_only_committed_summaries_and_applies_the_verdicts`、`::test_comparison_verdicts_move_with_the_numbers[*]`（10）、`::test_comparison_without_the_audit_json_cannot_adjudicate_m1_and_rejects_smoke_inputs`（原 Gate 1 档；「假仓库」直接拷贝已入库的阶段五 ~ 七五场汇总当底） | 同 ID（历史档） | 阶段八对比模块的读取 / 裁决 / 排版——本机不再运行（底不是合成的，换底留后续） | 全量档 |
| `test_phase11_dual_audit.py::test_the_formal_only_report_branches_render`、`test_phase12b_blind_and_risk.py::test_old_window_sections_read_landed_summaries`（原 Gate 1 档） | 同 ID（历史档） | 正式分支的渲染拿已公布的阶段八窗口 / 12-A 两场汇总当输入——本机不再运行 | 全量档 |

同文件里其余用例（截断与拒绝）继续用**合成的跨窗材料**验证：`test_t3_guard_comparison_never_reads_rows_at_or_after_the_seal`（Path.open 探针，碰到 `summary.json` / `.csv`
即报错）、`…_refuses_numbers_that_disagree_with_the_landed_summary`、`…_refuses_sources_registered_past_the_dev_window_before_opening_anything`、
`test_the_landed_reproduction_case_shares_the_source_gate_and_never_opens_a_sealed_summary`（研发团队的最小复现）。没有对任何真实跨窗文件做实时切片。

**Gate 1 档范围**（`-m "not historical"`，含慢用例）：占位探针上带审计钩子完整跑了一遍（2,361 passed / 14 failed / 10 skipped，23 分 52 秒），
打开非配置快照跨窗文件的共 14 个用例——上表最后两行的 5 个用例函数（14 个 ID）；
逐个加守卫后的确认见第 8 节（收集期核对：这些 ID 都已不在 Gate 1 档的应收清单里）。探针里另有 1 个与读取无关的失败——
`test_phase12a_quad_and_tcn.py::test_no_branch_shared_base_or_portfolio_file_imports_the_joint_layer`：我在 `registered_window` 的文档串里写了联合层的模块路径，
触犯分支隔离的记号检查（慢用例，日常档不跑）；已在 `618b883` 改掉。

**处置后的实测**：日常档 `1,770 passed`、0 skip（第 8 节）。

### 5.3 仍然读的一份非收益类入库文件（披露）

`tests/test_phase5_carry.py::test_spot_health_summary_is_committed_and_small` 读 `reports/health/spot_health/spot_health.json`——现货数据体检汇总
（行数、标的数、缺线率；不含行情或收益），随阶段五入库，没有配置快照可核验登记窗口。它不是任何结论的来源，本轮未改；是否也纳入元数据核验留裁定。

## 6. P1 · Gate 证据（`scripts/compare_phase22.py`，记录格式 v4）

* **反例**（独立验收方实测）：`record_problems` 把「实跑过、又不在任何非通过清单里」的 ID 默认记成通过——清空 `pytest.skipped` 与
  `pytest.critical.not_passed`、只保留汇总计数里的 `skipped` 的记录被接受。
* **修后**：记录里内嵌脱敏后的 JUnit XML（检出目录 / 用户目录 / 系统临时目录换成 `[repo]` / `[home]` / `[tmp]`；另在记录旁边留逐字节相同的 `*.junit.xml`）。
  消费端**只**从这份 XML 重算逐项结果（`reconciliation_problems`），再核对：应收 ID（唯一、有序、条数、SHA-256）、缺料 / 多跑 / 跳过 / xfail / 失败 / 错误
  五张清单、跳过原因原文、汇总计数与汇总行、historical 清单与全部收集 ID 的 SHA-256、覆盖情况、必测项清单（含因跳过而没通过的 ID 与原因）；
  给出检出时另对着当前源码重新清点应收清单与必测范围。记录旁边的 XML 若在，必须与内嵌的是同一份。
* **必测范围由通配式推出**：`CRITICAL_GLOBS`（`tests/test_phase22_fix*.py` 整体在内，豁免须写进 `CRITICAL_EXEMPT` 并写明原因）；
  `tests/test_phase22_fix_rework2_sources.py`（8 项）与本轮两个测试文件自动在内（现共 26 个文件）。
* **装饰器登记**：`NEEDS_DECORATORS` = `tests/landed_paths.py` 里全部以 `needs_` 开头的装饰器；静态清点只认这份名单，测试逐个核对两边不多不少、且都真的打上 historical 标记。
* 基线上的失败签名（`outputs/_p22fix_rework3/baseline_signatures/`，测试文件覆盖到 `603b808` 的检出上、代码是基线的）：
  `test_phase22_fix_rework3_gate1.py` 23 failed / 1 passed——任务书的那个反例在基线上是 `Failed: DID NOT RAISE SystemExit`（篡改过的记录被接受）；
  `test_phase22_fix_rework3_batch2.py` 12 / 12 failed；`test_phase22_fix_rework2_sources.py` 2 failed（E 项文案）；
  `test_phase17_sealed_boundary.py` 在基线上收集即失败（`compare_p12b` 没有共用的核验边界）。

## 7. 计时勘误（任务书 §7）

返工复验记录里「精简后」日常档连续 3 次 94.54 / 96.44 / 96.59 秒的**中位数是 96.44 秒**（原文各处写的 96.59 秒是最大值）；对同时段对照 100.05 秒的差是
**−3.61 秒（−3.6%）**，不是 −3.46 秒（−3.5%）。`docs/PHASE22FIX_REWORK2_RECORD.md`、AGENTS.md、PROGRESS.md 已照 96.44 改正并加了勘误说明；三次采样值不变。
这一组是采样脚本口径（pytest 进程 BelowNormal 优先级），与正式 Gate 记录无关，不混用。

## 8. 验证运行（2026-12-24，本机）

计时口径：命令行启动的 pytest 是 Normal 优先级，经计划任务启动的是 BelowNormal 优先级，两者不可比；本轮没有做同一时段的基线对照。

| 档 | 命令 / 条件 | 结果 | 耗时 |
| :--- | :--- | :--- | ---: |
| 日常档 | `uv run pytest -m "not slow and not historical" -n 3 --dist loadgroup -q`（命令行；提交 `618b883`） | 1,770 passed、0 skip | 85.87 秒（提交前的代码树上另有一次 86.99 秒） |
| Gate 1 档（正式记录） | `scripts/compare_phase22.py --record-tests outputs/_gate1/p22fix_rework3.json -- -m "not historical" -n 3 --dist loadgroup -q -p no:cacheprovider`（自注销的一次性计划任务、无窗口；提交 `618b883`，开始 / 结束 / 消费三个时点代码树干净） | **2,371 passed、0 failed、0 error、0 skip**；应收 = 实跑 = 2,371，反选 historical 107；必测项 26 个文件 519 个 ID 全部实际通过；含反泄漏用例 6 条；Ruff 恰好 6 条 B905；`eligible: true` | pytest 1,197.23 秒（19 分 57 秒）；连同可信收集与 Ruff 墙钟 06:22:39 → 06:43:07（20 分 28 秒） |
| 全量档 | `pytest -n 3 --dist loadgroup -q -rs`（计划任务、无窗口；提交 `618b883`） | **2,371 passed、0 failed、0 error、107 skipped**（2,371 + 107 = 2,478，与 Gate 记录的收集总数相同） | 1,181.04 秒（19 分 41 秒）；墙钟 06:47:59 → 07:07:42 |
| Linux 无 torch | WSL2 Ubuntu-26.04（venv `~/.cache/p22fix-linux-venv`）；本轮触及的 26 个测试文件的日常子集（脚本 `linux_tests.sh`） | 552 passed, 5 skipped（都是 `could not import 'torch'`）, 437 deselected；提交 `618b883` 代码树干净 | 串行 114.70 秒 / 并行（`-n 3 --dist loadgroup`）50.49 秒 |

**Gate 记录（格式 v4）里有什么**（`outputs/_gate1/p22fix_rework3.json`，911,550 字节；旁边 `p22fix_rework3.junit.xml` 339,686 字节，与记录里内嵌的逐字节相同）：
应收 ID 清单与 SHA-256、逐项结果（2,371 个 ID 全部 `passed`）、脱敏后的 JUnit XML 与 SHA-256、pytest 汇总行原文（`2371 passed in 1197.23s`）、反选的 107 个
historical ID、静态清点（88 个测试文件、1,677 个测试函数、其中 64 个带 historical 标记）、必测项（26 个文件、519 个 ID）、生效配置、提交哈希与 Ruff 的 6 条基线。
消费命令 `uv run python scripts/compare_phase22.py --gate-1 passed --test-record outputs/_gate1/p22fix_rework3.json` 在同一提交上核验通过并据此重新生成了
阶段二十二横向对比（只变生成时间与 Gate 1 依据两处，统计数字不变）。

**收集期核对**（`outputs/_p22fix_rework3/collect_check.txt`，提交 `618b883`）：`-m "not historical"` 收集到 2,371 个 ID（= 记录的应收），`-m historical` 收集到 107 个；
`needs_dev_window_reports` / `needs_p14_sources` 守卫的 23 个用例函数（54 个 ID）全部在 historical 里、没有一个落在 Gate 1 档的应收清单内。
被守卫用例在本机**没有执行**（skip 不计入 passed）：全量档里的 107 个 skipped 就是它们与既有的纯规则参照复现用例，原因逐条在全量档输出里。

**受限副本探针**（临时 worktree `trading_wt_p22fix4_probe`，原盘零改动）：修前日常档 24 failed / 1,728 passed / 5 skipped（105.06 秒）；Gate 1 档范围带审计钩子
（`618b883` 之前的覆盖）2,361 passed / 14 failed / 10 skipped（1,432.29 秒）。加守卫之后没有再重跑占位探针的全范围（每次约 24 分钟）：确认改用收集期核对（见上一段）与正式 Gate 记录（应收 2,371 = 收集到的非 historical ID）。

**原盘只读核对**（`real_readonly_check.json`；HEAD `603b808` + 本轮工作区改动，只读）：四个源状态 `unregistered`（没有发布日志）、可读，与状态库登记的成功范围一致
（premium 12,488,770 行 / coinbase 103,728 / deribit 90,960 / defillama 3,106）；`--check-raw` 退出码 0（15.4 秒，附「不证明正式版本」的说明）；
`--check-publication` 退出码 0（101.2 秒，依据可信原始页逐分区相同）；核对前后 `data_ext/batch2/` 下 18,064 个文件的大小与修改时间不变，没有新建 `_publish/` 或 `_staging/`。

## 9. 披露、残余风险与留研发团队裁定的事项

**披露**

1. **开发过程中的一次未受守卫的读取**：2026-12-24 定向运行 `tests/test_phase5_portfolio.py tests/test_phase6_tri_pillar.py -k comparison` 时（当时阶段六的入库复现用例
   还没加守卫），`test_phase6_tri_pillar.py::test_comparison_reads_the_committed_summaries_and_the_cli_writes_the_report` 在原机上执行了一次，读入了登记到
   `2026-11-30` 的入库汇总（测试只输出通过 / 失败，没有打印、没有记录任何数值）。此后它已进历史档并加元数据核验。此前各轮的日常档与 Gate 1 记录在原机上
   都执行过这些用例——这正是第 5 节要解决的问题；上一轮的正式记录 `outputs/_gate1/p22fix_rework2.json`（v3）里它们的通过结果按本轮口径属缺证，不再计入。
2. **基线失败签名的取法**：把本轮的测试文件覆盖到 `603b808` 的 worktree 上、代码是基线的。`test_phase22_fix_rework3_gate1.py` 的签名是在基线自带的
   `test_phase22_fix_gate1.py` 夹具上取的（新夹具依赖 v4 的字段）；同一次覆盖里 `test_phase22_fix_rework2_gate1.py` 收集失败只是因为它导入了本轮改写的夹具，
   不是有效签名，没有计入。
3. **占位探针与审计钩子的局限**：审计钩子只看 Python 级 `open`，Polars / PyArrow 的原生读取不留痕——内容上依赖跨窗文件的用例由「换成占位后跑日常档」那一轮兜住
   （24 个全部失败暴露）；Gate 1 档范围只做了审计钩子这一种（慢用例逐个真跑），原生读取若有遗漏不会出现在日志里。两轮探针的检出里 `outputs/`、`data/` 不存在，
   依赖本地明细的用例在那里直接 skip，这部分没有覆盖到。
4. `reports/health/spot_health/spot_health.json` 仍被日常档的一条用例读取（第 5.3 节；数据质量元数据，不含行情或收益）。
5. 本记录第 2 节 A2「`--check-publication` 退出码 3」的依据是回归测试 `test_a2_cleanup_recognises_a_same_size_corruption_and_keeps_the_retired_copy`
   （在当前代码上实际执行）；`cases_after_fix.json` 里对 A2 只留了清理与 `--check-raw` 的输出。

**残余风险**

* 便宜读回闸门不看内容：同大小原地改写要到解析 Parquet 时才暴露（第 3 节末）。
* 三处「以入库产物为底 / 为输入」的用例（阶段八的假仓库三条、阶段十一 P0 审计的正式分支渲染、阶段十二-B 旧窗各节）没有合成生成器，进历史档后在本机不再运行——
  阶段八对比模块的裁决逻辑与这两处排版在 Gate 1 档里失去覆盖（各自的冒烟 / 合成分支用例仍在）。
* 记录格式升到 v4：v3 记录不能再声明 `passed`（`record_version` 不符即拒绝）；v4 能挡住「改清单不改 XML」「改 XML 不改哈希」的篡改，挡不住把 XML、哈希、
  各清单一起伪造成自洽的记录——那要靠提交哈希、干净工作树与原机重跑。

**留研发团队裁定**

1. 读路径是否加一个可开关的内容级核验（默认关闭），还是维持「高频读取只看大小、发布 / 恢复 / 清理 / `--check-publication` 才看内容」。
2. 没有配置快照的入库目录（`reports/portfolio/phase8_p0_audit`、`reports/health/spot_health`、路线 A 归档报告）是否补一份登记数据窗口的配置快照，让对应的
   历史档用例可以真正核验；路线 A 归档按其规格书就是到 `2026-11-30`，补了也不会合规。
3. 历史档里 22 个真实归档复现用例（53 个 ID；另有 `needs_p14_sources` 守卫的 1 个，`historical_guard_table.md`）在本机永久 skip：接受「缺证」，还是重跑一场只到 `2026-05-31` 的合规产物让它们重新可运行；
   其中阶段八「假仓库」的三条（12 个 ID）换成语义相同的合成底之后可以回到 Gate 1 档（本轮没做：`write_fake_root` 以入库汇总为底的结构较深）。
4. 是否把 `--check-publication` 写成下游使用正式版本前的强制步骤（文档 / 脚本约定）。
5. 主干合并、在唯一原盘清理版本、用缺证的来源提名策略——照任务书暂缓。
