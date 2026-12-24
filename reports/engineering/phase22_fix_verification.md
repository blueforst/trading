# 阶段二十二-FIX 工程验收报告 — 纯工程加固与测试套件提速

> 分支 `fix/p22-engineering-hardening`（基于 `feat/p22-execution-stability @ 4490072`，**没有合并 `main`**，`main` 仍是 `bca47cb`）；任务包
> `docs/PHASE22FIX_TASK_SPEC.md` / `docs/PHASE22FIX_README_AND_GLM_PROMPT.md` / `docs/PHASE22FIX_DISK_RECOVERY_AND_PREFLIGHT.md`（`abceb96`）。
> 本报告只做工程验收，与策略提名完全分开：0 新正式训练、0 重写历史产物、0 策略提名、0 默认策略更换；锁定底座零改动；封存盲测集
> （`2026-06-01 00:00 UTC` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读。审计依据 `trading_Phase22_工程复查.md` 没有随任务
> 下达，本轮以规格书里照录的复现根因为准（规格书 P0-1 / P0-2 / P0-3、P1-1 ~ P1-4 的根因段）。

## 0. 结论速览

| 项 | 状态 | 一句话 |
| :--- | :--- | :--- |
| P0-1 训练 / 验证严格边界 | 已修（默认关闭） | `model.params.boundary_version: strict_v2` 丢弃标签用到下一段首小时 K 线的贴边样本；`legacy` 缺省、逐位不变；`dataset.py` 零改动 |
| P0-2 T3 对照开发窗隔离 | 已修（降级待裁定） | 读之前核验登记窗口与 CSV 物理首末日期；本机唯一的 T3 产物登记到 `2026-11-30`，全部对比降级为「T3 相关性缺证（无合规开发窗产物）」并暂停依赖它的门禁 |
| P0-3 折缓存指纹与读入校验 | 已修（旧标记去向待裁定） | `FOLD_CACHE_FORMAT = 2`、文件内元数据逐折强校验；来源不明的旧标记全部退役，不再被静默续用 |
| P1-1 事后敞口观测 | 已修 | 只减仓被拒、旧仓超限、缺线冻结时如实记录净 / 总敞口、越限幅度、连续小时与原因，不补一笔成交 |
| P1-2 反手保证金释放 + 子仓分摊 | 已修（含一次自查回归） | 反手后总名义严格 930 U、`stepSize = 1` 子仓合计严格 0；收口只针对实打实的差额（见第 4.2 节） |
| P1-3 原子落盘与掉盘恢复 | 已修 | Batch 2 续传前核验原始文件、重建原子切换；格落盘状态机 `incomplete` / `recoverable` / `completed`；本地 17,975 个 ok 单元全部完好 |
| P1-4 `identity_error` 强校验 | 已修 | 缺失 / `None` / 负值 / NaN / Inf / 非数一律拒绝，容差没有放宽 |
| P2-1 异步插件配置 | 已修 | 全仓不需要 `pytest-asyncio`，显式禁用 |
| P2-2 合成回归与本地复现解耦 | 已修 | `historical` 53 个用例；Gate 1 = passed 必须关联真实测试记录与提交哈希 |
| P2-3 `pytest-xdist` | 已接入（**偏离任务书**） | `-n 6 --dist worksteal` 没有采用，改 `-n 3 --dist loadgroup`：只有一个 CUDA 进程，整卡峰值与 worker 数无关 |
| P2-4 三层测试口径 | 已固化（**两档未达目标**） | 日常档约 63 秒（目标 < 30 秒）、Gate 1 档约 17 ~ 18 分钟（目标 1 ~ 3 分钟）；GPU 用例串行链 17 分 51 秒是下界 |

## 1. 红线核对

- **锁定底座零改动**：`git diff 449007235c -- src/data/ src/judge/ src/paper/ src/indep_ai/dataset.py configs/base.yaml configs/spot.yaml configs/metrics.yaml tests/test_anti_leakage.py` 为空。
- **封存红线零触碰**：`2026-06-01` 起的数据一个字节都没有读。入库的四场纯规则参照（`p6_port_t2_tri_pillar_o2` / `p7_port_t3_rp_base` /
  `p8_ctrl_t2_pillar_svol` / `p9_ctrl_t3_acct_svol`）登记的数据右端都是 `2026-11-30`，修复后的代码在打开任何汇总或逐日净值之前就拒绝
  （`compare_p9.rule_source_verdict` → `status = sealed`）；依赖它们的落盘复现用例按 `needs_rule_sources` 如实跳过，没有从跨窗文件现切一份。
- **纯工程不重训**：没有启动任何正式训练；`reports/` 下已入库的旧报告一个字节都没有改写（含阶段二十二 `comparison.{md,json}`，见第 8 节）；
  没有策略提名、没有更换默认策略；全部新开关默认关闭。
- **静态检查**：`uvx ruff check` 只剩锁定目录 `src/judge/` 既有的 6 条 B905（测试记录 `outputs/_gate1/p22fix.json` 的 `ruff.status = ok`）。

## 2. 修复前证据（基线 `4490072` 上的反例）

在未改动的基线检出（`git worktree`，`git status` 干净）上直接运行本轮新写的回归测试，结果落日志后才恢复：

| 测试文件 | 基线上 | 说明 |
| :--- | :--- | :--- |
| `tests/test_phase22_fix.py`（P0-2 / P0-3） | 19 / 19 失败 | 来源核验、缺证降级、日收益序列核验 |
| `tests/test_phase22_fix_boundary.py`（P0-1） | 12 / 12 失败 | 双边界 × 三种扰动（下段首小时开盘价 / 成交额置 0 / 缺线） |
| `tests/test_phase22_fix_fold_cache.py`（P0-3） | 25 / 25 失败 | 元数据、篡改、半截、旧标记、指纹、`load_alt` |
| `tests/test_phase22_fix_execution.py`（P1-1 / P1-2） | 14 项里 10 项失败 | 通过的 4 项是守卫型（平旧腿被拒不释放额度、子仓不翻转符号等），基线上本来就成立 |
| `tests/test_phase22_fix_batch2.py`（P1-3） | 6 项里 5 项失败 | 通过的是「成功重建后整目录切换」的正路径 |
| `tests/test_phase22_fix_cells.py`（P1-3） | 6 / 6 失败 | 状态机、完成标记最后写、恢复渲染 |
| 以上六个文件合计（90 项） | **85 failed, 5 passed（37.22 秒）** | |
| `tests/test_phase22_fix_harness.py`（P2-3） | 8 / 8 失败（0.04 秒） | 基线没有显卡分组与显存回收 |
| `tests/test_phase22_fix_gate1.py`（P2-2） | 收集错误（退出码 2） | 基线的 `scripts/compare_phase22.py` 没有测试记录入口 |

修复后全部通过（第 9 节）。另有一条是修复过程中自查出来的回归（第 4.2 节），它的回归测试在修复前的实现上失败、修正后通过。

## 3. P0 逐项

### 3.1 P0-1 训练与验证的严格时间边界

- **反例**：旧口径把验证末时点定在测试起点前 24h 且包含末时点，标签 `open[t + 24h] / open[t]` 恰好用到测试首小时的开盘价；该 K 线是否有效
  又取决于整小时成交额（`universe.valid_bars`）。只把测试首小时单个合约的成交额置 0，验证样本数与验证损失就会变。拟合末端对验证起点是同一结构。
- **修复**（`src/indep_ai/train_schedule.py`）：`split_rows` 带版本的边界切分——`model.params.boundary_version`（缺省 `legacy` = 锁定的
  `dataset.split_indices`，逐位不变；`strict_v2` 另丢掉「标签（主标签跨度与全部辅助头最晚右端 24h 取大）所依赖的最后一根 K 线 `t + H`
  不严格早于下一段首根 K 线」的样本；测试段照旧收全部入窗样本）。锁定的 `dataset.py` 一行不改；键解析进 `TrainSchedule`、经 `declared`
  进快照 / 汇总 / 折缓存指纹 / 复用签名；标准小批量、树模型与时间块成本感知三条训练入口都经这里取行。
- **证据**：`tests/test_phase22_fix_boundary.py` 12 项——开关的解析与声明；`strict_v2` 恰好只丢掉泄漏的那一个时点、不碰测试行；拟合 / 验证两条
  分界 × 开盘价 / 成交额置 0 / 缺线三种扰动下，下一段首小时进不了上一段的验证损失与早停（树模型 `p9_ai_b2_lgbm` 与时间块 MLP `p16_c0_seq`）。

### 3.2 P0-2 T3 对照严格开发窗隔离与输入封存核验

- **反例**：T3 读取器对跨窗旧汇总 / 全窗 CSV / 全窗期末值核对有回退；`check_inputs` 对逐组逐档日收益序列的日历首末、长度、重复、缺口、
  排序与有限性核验不严。
- **修复**：`compare_p9.rule_source_verdict` 只读入库配置快照登记的数据窗口，`eval_common.csv_date_bounds` 只读 CSV 首末两行日期核对物理边界；
  任一越出 `2026-05-31` 即 `SealedSourceError`——不打开汇总、不读日收益、不从跨窗文件现切。`rule_reference` 返回 `(None, 证据)`，
  各对比把它写成「T3 相关性缺证（无合规开发窗产物）」并把 `correlation_complete` 记 False：依赖它的相关性门禁**暂停判定、不记通过**。
  `compare_p16` / `p17` / `p18` / `p19` / `p20` / `p21` / `p22` 同步；`compare_p22` 的 `check_inputs` 另对每个组、每个成本档硬核验日收益序列
  （日历首末、天数、重复、缺口、乱序、NaN / Inf、复利总收益一致）并按实际记录计算 `sealed`（漏检一份即 False）。
- **证据**：`tests/test_phase22_fix.py` 前七项——跨窗的规则运行在打开任何东西之前被拒；无法核验登记窗口的来源同样不打开；配置在窗内但入库
  汇总登记越界同样被拒；跨窗 CSV 按物理边界被拒且从不切片；合规的开发窗规则产物照旧读取并与入库汇总交叉核对；缺证时门禁被暂停而不是判失败；
  合规的 T3 参照让门禁保持有效。日收益序列 10 种注入缺陷（越界末日 / 晚起始 / 重复 / 缺口 / 乱序 / NaN / Inf / 非数 / 复利被改 / 天数不足）全部被拒。
- **本机的实际后果（待裁定）**：本地唯一的 T3 产物 `p9_ctrl_t3_acct_svol` 登记到 `2026-11-30`，**没有来源可核且物理止于开发窗的 T3 产物**——
  按规格书要求，本报告明确标为「T3 相关性缺证（无合规开发窗产物）」，并暂停依赖它的一切门禁判定（阶段二十二对比报告的第 ⑤ 项、
  G2 六项里的 `T3_ASVOL` 相关性一项）。要恢复这一项，需要研发团队裁定：重跑一场只到 `2026-05-31` 的 `T3_ASVOL`（新的正式运行，不在本轮范围），
  或另行认可某个来源。
- **对旧结论的说明（不篡改已落地旧报告）**：Phase 13 ~ 22 各份已入库对比报告里的 T3 相关性数字，是在本轮修复之前由含封存期的
  `p9_ctrl_t3_acct_svol` 本地逐日净值算出来的。当时的读取发生在本轮确立「来源核验先于读取」的规则之前，无法逐次核实其访问记录；
  本轮不改写这些报告，只在此追加说明：这些相关性数字的输入含有 `2026-06-01` 之后的数据，按现行红线不应再被读取或复现，
  其结论在得到合规开发窗 T3 产物之前只能视为待复验。

### 3.3 P0-3 折缓存指纹补全与读入强校验

- **反例**：按折完成标记只查「文件在不在」，来源不明的旧标记被静默续用；截断或被改名的标记照样复用；训练期间生效的基准费率 / 交易项权重 /
  执行逻辑 / 切分版本不在指纹里；并行选轮结果读入不校验。
- **修复**（`src/indep_ai/pipeline.py`）：`FOLD_CACHE_FORMAT = 2`——标记文件内写 `meta`（种子 / 折号 / 行号摘要 / 测试段 / 训练签名），读入时
  `fold_marker_problems` 逐折强校验；来源不明的旧版标记退役到 `fold_cache/legacy_unknown/`、输入指纹不符的退役到 `fold_cache/stale/`、
  损坏或半截文件直接报错。`_training_signature` / `_reuse_signature` 并入成本感知交易项（λ、训练期间生效的执行模块源码）与切分版本；
  「冻结预测后换执行参数回放（db03 → db06）」的合法路径保留并标明训练档与评估档。另修掉 `load_alt` 的形状校验 bug
  （行号数组多包了一层，合法的并行选轮标记此前一律被拒）。
- **证据**：`tests/test_phase22_fix_fold_cache.py` 25 项 + `tests/test_phase20_c2_turnover.py` 里更新后的复用签名断言——元数据往返逐位相同；改名到别的种子 / 折下被拒；
  篡改被拒；行号属于别的折但自洽的标记被拒；并行选轮缺备用预测被拒；半截文件报错而不是静默重训；旧标记单独保留、永不续用；指纹不符移到 `stale/`
  并重训；指纹只在成本感知运行里跟随训练期基准费率；复用拒绝训练期基准费率或交易项权重被改的来源。
- **本机的实际后果（待裁定）**：`outputs/` 下已有运行的全部按折完成标记（阶段十五-B 起开了 `run.fold_cache` 的 28 场 × 189 次拟合，
  以及暂缓的 `S0` 的 136 个）都是没有元数据的旧格式，下次带 `run.fold_cache` 启动时会被整体退役、从头重训。阶段十五-B 说的
  「恢复时原命令重跑即按折完成标记续跑」在新代码下不再成立——是否允许对旧标记做一次性离线核验后补写元数据，留研发团队裁定。

## 4. P1 逐项

### 4.1 P1-1 纯减仓拒单场景下的全账户事后敞口观测

- **修复**（`src/indep_ai/execution.py`、`backtester.py`、`cells.py`、`pipeline.py`）：没有新开成交时不再提前返回；所有成交与拒单结算完毕后
  `_observe_exposure` 逐小时量一次实际净敞口与总敞口，超限时记一行（越限幅度、连续第几个小时、原因 `old_position_over` 旧仓已超限 /
  `reduce_rejected` 减仓被拒 / `frozen_missing_line` 缺线冻结 / `cut_infeasible` 等比减仓压不回去 / `no_new_fill` 本小时没有新开成交），
  只观测、不改任何成交。逐小时明细另存 `outputs/<run_id>/execution_watch.csv`，格汇总里是 `exposure_watch`。
- **证据**：`tests/test_phase22_fix_execution.py` 前五项。复查单的 1,000 U 合成案例（`+150, +100, -60 → +146, +100, -46`，严格 5 U 门槛）：
  减 4 U 的一腿照旧被拒、没有凭空补成交（既有计数 `n_rejected_min_notional_reduce = 1`、`n_post_fill_infeasible = 0` 不变），观测行记下
  净敞口 20.4%、越限 4 U（0.4 个百分点）、原因 `reduce_rejected` + `no_new_fill`。旧仓已超限（净 25%、越限 50 U）、缺线冻结、无新开仓、
  连续小时计数与回到限内复位各一项。
- **在 78 个已落盘格上的只读重量**（修复后的引擎重放、不落盘；见第 6 节）：不受限的格观测小时数全部是 0；受限格里结算之后仍超限的小时
  主要来自「旧仓超限 + 本小时没有新开成交」——价格漂移把旧仓推到限外，而成交之后的复核只看新开成交。逐路径的合计见第 6.3 节。

### 4.2 P1-2 反手保证金释放与 `stepSize` 子仓分摊

- **修复**（`src/indep_ai/execution.py`）：简化保证金模型下反手单先确认平旧腿可成交，再用释放后的可用额度审查新腿，平旧腿被拒绝不虚增可用额；
  `_close_allocation` 把只减仓离零取整多减的数量按比例分摊，使子仓合计严格等于账户实仓。
- **证据**：`tests/test_phase22_fix_execution.py` 后四项——原总名义 950 U、权益 1,000 U、保证金率 1 时 `+100` 反手到 `-80`，反手后总名义严格
  `== 930`（旧实现按 850 误拒新腿）；平旧腿被拒时不释放任何额度；超出释放额度的的新腿被拒而平旧腿照常成交；`stepSize = 1`、子仓 `[1, 0]`
  目标 `[0.8, 0]` 时子仓合计严格 `== 0`，另四种取整多减的组合同样严格相等；分摊不翻转任何子仓的符号。
- **修复过程中的自查回归（已修正，提交 `f41d804`）**：第一版 `_close_allocation` 按「各子仓之和与账户实仓严格相等」逐次缩放，连续数量下
  回分比例带来的浮点尾数也被缩放（一笔 B 路径回放里 71,944 次分摊的差额中位 4e-19、最大 2.8e-14）。第 16 位有效数字的扰动经子仓的当前仓位
  传进之后的指令数量（首个分歧是一笔 `exit` 的末位），整条成交路径随之改变——78 格只读重量的第一遍里 **B 路径 21 个格的基准档数字全部变化**
  （g1 净夏普差最大约 0.09，成交多出 72 笔），A / C / D / X 的 57 个格逐位不变。修正为「差额不超过 `max(1, |实仓|) × 1e-9` 时原样返回、
  与入库的回分路径逐位相同；只减仓取整多减的差额照旧收口」之后，`p22_b_g3f3` 的 g1 成交明细与入库逐笔相同（21,274 笔，净值序列无分歧），
  新增回归测试 `test_a_float_tail_in_a_continuous_allocation_is_left_exactly_as_it_was`（在第一版实现上失败）。B 的 21 个格随后整体重测：21 / 21 与入库汇总逐位相同。

### 4.3 P1-3 Batch 2 与实验落盘的原子性与掉盘安全恢复

- **Batch 2**（`src/data_ext/batch2.py`、`scripts/data_ext/ingest_batch2.py`）：续传前 `check_raw` 核验每个状态为 `ok` 的采集单元的原始文件存在、
  大小与 SHA-256 与状态表一致，丢失或损坏只重取受损单元（真实的 `missing` 保留）；重建改走 `_rebuild_into`——临时目录写入 → 文件数完整性校验 →
  封存边界断言 → 原子切换，任一步中断上一版数据仍完整可读。新增只读入口 `ingest_batch2.py --check-raw`。
- **证据**：`tests/test_phase22_fix_batch2.py` 6 项（只用本地假下载器与故障注入）——原始文件被移走或损坏时只重取受损单元；重建写到一半抛错
  上一版仍可读；溢价归档损坏时放弃切换；成功重建后整目录切换；文件数不对时放弃切换；`check_raw` 只报受损的 ok 单元。
- **本地数据的只读核对**：`uv run python scripts/data_ext/ingest_batch2.py --check-raw`（11.2 秒，不联网、不改任何落盘数据）：状态为 `ok` 的
  17,975 个单元（溢价归档 17,500 / Coinbase 346 / DefiLlama 1 / Deribit 128）原始文件全部在、大小与 SHA-256 全部一致，0 个不符，退出码 0。
- **格落盘**（`src/indep_ai/cells.py`、`scripts/run_phase22_cells.py`）：`CELL_ARTIFACTS` 三件套全部写完并逐项校验通过后，才原子写入完成标记
  `_complete.json`；`cell_state` 区分 `incomplete` / `recoverable` / `completed`，`recover_cell` 从已有合法账本恢复渲染、不重跑实验，
  `write_cell` 拒绝覆写 `completed` / `recoverable` 的格；本轮之前落盘、没有标记但三件套齐全的格记 `completed`（`marker = legacy`），不补写、不动入库产物。
- **证据**：`tests/test_phase22_fix_cells.py` 6 项——没有标记的已落盘格算已完成且不被触碰；Markdown 渲染失败留下 `recoverable`；恢复只渲染缺失的
  产物、不重跑实验；封存之后产物被改的格不被覆写；汇总不成器的格是 `incomplete` 且永不覆写；完成标记最后写、且只在三件套成器后写。

### 4.4 P1-4 `compare_p22.py` 账务误差强校验

- **修复**：`_identity_error` 对每个组、每个成本档逐项强制要求 `identity_error` 存在、有限、非负，按账户资金归一化后再比容差（容差没有放宽）。
- **证据**：`tests/test_phase22_compare.py` 的 7 条拒绝用例（删除键 / `None` / `-1` / `NaN` / `-inf` / 字符串 / P1 运行里缺失）与
  `test_identity_error_must_be_registered_finite_and_non_negative`（布尔值同样拒绝）；越界日期与复利不一致由第 3.2 节的日收益核验拒绝。

## 5. P2 逐项与测试提速实测

### 5.1 P2-1 `pyproject.toml` 异步插件配置

全仓测试不需要 `pytest-asyncio`（没有 `async def` 测试）：移除未声明依赖的 `asyncio_default_fixture_loop_scope`，`addopts` 显式 `-p no:asyncio`，
`pytest-asyncio` 不再列入任何依赖组。禁用第三方插件自动加载（`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，此时 `pytest-xdist` 也不加载、只能串行）时日常档串行 **1549 passed，136.34 秒**——前提是在 `pyproject.toml` 的 `markers` 里登记 `xdist_group`（插件不加载时它登记的标记随之未注册，`tests/conftest.py` 给用例打标记会触发 `PytestUnknownMarkWarning`，首次实测 1 failed / 1547 passed，登记后通过）。

### 5.2 P2-2 合成回归与本地完整复现解耦

- `historical` 标记（`pyproject.toml` 注册）：Phase 4 ~ 21 已结案归档的历史报告逐字复现与重型全窗磁盘回放用例共 **53 个、16 个文件**（含阶段二十二对比报告的落盘复现 1 项，它依赖同一批纯规则参照）；
  `tests/test_anti_leakage.py` 一个都不打（按测试名核对为 0）。
- `tests/landed_paths.needs_rule_sources`：依赖本地规则产物的落盘复现用例只要有一场参照越过封存起点（或无法核验）就如实跳过并写明原因；
  **skipped 不计入 passed**，缺本地输入的项在本报告第 7 节单列「未验证（缺本地输入）」。历史复现用例的伪造树改用合规的开发窗规则产物
  （`write_rule_source`），不再复制真实的跨窗 T3 文件。
- 装饰器的一次自查回归（已修正，提交 `bb63dfd`）：第一版写成 `pytest.mark.historical(pytest.mark.skipif(...))`，那只是 `historical` 一个标记、
  `skipif` 被当成它的参数、从不生效。Gate 1 档按 `-m "not historical"` 排除了这些用例，所以此前没有暴露；在最终代码提交上跑全量档时
  53 个历史复现用例一个都没有跳过、其中 47 个直接失败（T3 来源越过封存起点被拒）。修正为在装饰函数里先后应用两个标记，
  新增回归测试 `test_needs_rule_sources_applies_both_the_tier_mark_and_the_skip`（在旧实现上失败）；`-m historical` 现为 53 skipped。
- `scripts/compare_phase22.py`：`--gate-1 passed` 必须带 `--test-record`；记录由 `--record-tests <路径> -- <pytest 参数>` 在**当前检出**上实际跑出
  （工具名、HEAD、是否干净检出、pytest 命令 / 退出码 / 计数 / 末三行、Ruff 结论）。工具不符、不是当前 HEAD、检出有未提交改动、有失败 / 错误、
  没有通过项、Ruff 有新增告警一律拒绝（退出码 2）；手写的依据原文不再接受。证据：`tests/test_phase22_fix_gate1.py` 5 项 + 入口用例。
  pytest 子进程用真实文件句柄并无窗口启动：从没有控制台的 `pythonw` 启动入口时，用管道接收输出会让 xdist 控制器给 worker 复制句柄
  以 `INTERNALERROR OSError [WinError 6]` 崩掉（实测两次，只传 `stdin=DEVNULL` 仍会复现；提交 `0b346af` → `97437a0`）。

### 5.3 P2-3 `pytest-xdist` 与显卡（**偏离任务书，请裁定**）

任务书验收单写的是 `uv run pytest -n 6 --dist worksteal -q`。**没有采用 worksteal**：它（以及 `load`）把会初始化 CUDA 的用例发给每一个 worker、
各建一份 CUDA 上下文，正是 2026-12-22 把 RTX 3060 6G 占满的路径。改为 `tests/conftest.py` 的三件事：

1. 会初始化 CUDA 的 21 个测试文件（`GPU_TEST_FILES`）归入同一个 xdist 分组，`--dist loadgroup` 下只由一个 worker 执行，整次运行只有**一个**
   CUDA 上下文（分组之外初始化 CUDA 的用例收尾报错并点名文件）。
2. gpu 分组的用例在 worker 里整条持有一把跨进程独占锁（同一台机器上并行的另一次运行也排队）。
3. torch 的缓存分配器只申请几乎不归还：峰值已分配 ≥ 256 MB 的重用例结束后 `gc.collect()` + `empty_cache()` 归还空闲保留段。
   不屏蔽显卡（用例设备与串行完全相同），不设 `PYTORCH_CUDA_ALLOC_CONF=roundup_power2_divisions`（实测会改变 CUDA 上 TCN 冒烟的黄金摘要）。

实测（2026-12-23，逐 5 秒采样整卡与逐进程显存）：

| 运行 | worker | 整卡峰值 | 同时 ≥ 300 MB 的 Python 进程 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| Gate 1 档（干净计时） | 6 | 4,783 MB | 最多 1 个（pid 35368） | 桌面应用基线约 0.95 GB |
| 受影响模块回归 | 3 | 4,805 MB | 最多 1 个 | |
| 21 个 GPU 文件单独跑 | 1 | 4,777 MB | 1 个 | 峰值与 worker 数无关 |

峰值来自单个重用例而不是并发：`test_the_r_n3_smoke…` 峰值保留 3,640 MB（已分配 1,229 MB）、阶段十锁定配置冒烟 2,168 MB、双分支 TCN 的 CUDA 路径
1,838 MB；用例之间的保留显存中位数 66 MB。593 个用过显卡的用例里 583 个的峰值就是 CUDA 上下文本身（约 65 MB）——所以显存回收只在重用例后做。

**计时伪影（自查）**：诊断开关 `PYTEST_GPU_MEM_LOG` 每个用过显卡的用例要多花约 2.0 秒（起一个 PowerShell 取计数器），593 行就是约 20 分钟。
最初测到的「3 个 worker 36 分 44 秒、6 个 worker 37 分 54 秒、日常档 350 秒」都是开着它测的，**作废**；下表是关掉之后重测的数字。
计时与登记测试记录时不要打开这个开关（已写进 `tests/conftest.py` 的注释）。

### 5.4 实测耗时对比

| 档 | 命令 | 修复前（阶段二十二收工记录，串行） | 修复后 |
| :--- | :--- | :--- | :--- |
| 日常迭代 | `-m "not slow and not historical" -n 3 --dist loadgroup` | `-m "not slow"`：1465 passed，118 秒（与其他会话争用 CPU） | 1549 passed，**62.11 秒**（目标 < 30 秒，**未达**） |
| GPU 用例链 | 21 个 GPU 文件，`-n 1` | — | 701 passed，**17 分 51 秒**（任何 worker 数下的下界） |
| Gate 1 | `-m "not historical" -n 3 --dist loadgroup` | 全量串行：2065 passed, 1 skipped，2,387 秒 | 2127 passed，**17 分 19 秒**（最终代码提交 `97437a0` 上的测试记录；与只读重量并行时测得 19 分 19 秒 / 19 分 20 秒，只作参考） |
| Gate 1 | 同上，`-n 6`（`PYTEST_MAX_WORKERS=6`） | — | 2125 passed，**18 分 14 秒**（干净计时；比最终代码少 2 个用例） |
| 全量 | `-n 3 --dist loadgroup` | 2065 passed, 1 skipped，2,387 秒 | 2127 passed, 53 skipped，**17 分 20 秒**（53 个 skipped 见第 7 节与下方清单） |

- 日常档与 Gate 1 档都没有达到任务书的目标（30 秒 / 1 ~ 3 分钟），原因不是并行度：GPU 用例必须串行，这条链单独就要 17 分 51 秒（最慢的 45 个
  用例里 44.3 秒的 `test_p15_comparison_closes_batch1_while_batch2_is_deferred`、34.4 秒的六时点冒烟、30.3 秒的阶段十锁定配置冒烟 …）；
  6 个 worker（18 分 14 秒）并不比 3 个（17 分 19 秒）快——其余用例已经被两个 worker 盖住，所以 `PYTEST_MAX_WORKERS` 缺省定为 3。
- 日常档的 62.11 秒里，关键路径同样落在 GPU 文件内的用例上（另有一个 19.4 秒的模块级夹具 `tests/test_phase22_compare.py` 与三个各 7 ~ 8 秒的
  Batch 2 重建用例）；要压到 30 秒以内需要拆分 GPU 文件里不碰显卡的重型用例，属于后续工程事项，本轮没有做。

## 6. 受影响实验范围与可继续使用的结果

### 6.1 没有受影响的部分

- 全部已入库的运行汇总与对比报告（Phase 4 ~ 22）一个字节都没有改写；全部新开关默认关闭、关闭时走原代码路径。
- 78 个已落盘的阶段二十二格在修复后的引擎下**全部与入库汇总逐位相同**（基准档与五个成本档的净夏普 / 总收益 / 最大回撤 / 手续费 / `identity_error` /
  成交计数全部一致），只是汇总里多了 5 个事后敞口的计数键。第一遍重量时 B 路径 21 个格曾出现变化，那是 P1-2 第一版实现的回归（第 4.2 节），
  修正后对 B 的 21 个格整体重测：21 / 21 逐位相同。

### 6.2 需要另行批准后复验的部分

- **阶段二十二对比报告的第 ⑤ 项**（与 `T3_ASVOL` 的日收益相关性）及依赖它的门禁：T3 缺证，暂停判定。是否用修复后的代码重渲染
  `reports/indep_ai/phase22_execution_stability/comparison.{md,json}`（重渲染会把这一项标为缺证、复核名单与判定随之变化），留研发团队裁定；
  本轮没有重渲染。
- **Phase 13 ~ 22 各份对比报告里的 T3 相关性数字**：输入含封存期，视为待复验（第 3.2 节）。
- **受限格的事后敞口**：1,000 U / 5 U、10 U 的受限格里结算之后仍超限的小时数（第 6.3 节）是本轮新量出来的事实，阶段二十二对比报告
  ③「1,000 U 实际有多少订单受阻」只统计了请求订单里的拒单，没有包含这一项；是否补进报告留研发团队裁定。

### 6.3 78 个已落盘格的只读重量（修复后的引擎重放、不落盘）

事后敞口观测按路径 × 资金档 × 最小名义合计（三个集成组合计；每个格每个组 46,032 个撮合小时）：

| 路径 | 资金 / 最小名义 | 格数 | 超限小时（净 / 总） | 最长连续 | 最大越限 | 主要原因 |
| :--- | :--- | --- | --- | --- | --- | :--- |
| A | 不受限（含连续数量放大到 1,000 U 的核对格） | 5 | 0 | — | — | — |
| A | 1,000 U / 5 U | 5 | 26,058（25,872 / 188） | 31 h | 261.3 U | 旧仓超限 + 无新开成交 |
| A | 1,000 U / 5 U 不豁免 | 1 | 6,860（6,857 / 3） | 138 h | 63.5 U | 另有减仓被拒 167、缺线冻结 234 |
| A | 1,000 U / 10 U | 5 | 25,888（25,692 / 198） | 31 h | 313.4 U | 旧仓超限 + 无新开成交 |
| A | 1,000 U / 10 U 不豁免 | 1 | 6,808（6,805 / 3） | 240 h | 72.2 U | 另有减仓被拒 200、缺线冻结 247 |
| A | 2,000 U / 5 U · 10 U | 6 | 14,880 / 14,719 | 31 h | 492.0 / 522.6 U | 同上 |
| A | 3,000 U / 5 U · 10 U | 6 | 15,075 / 14,676 | 31 h | 751.1 / 726.5 U | 同上 |
| C | 不受限 | 2 | 0 | — | — | — |
| C | 1,000 ~ 3,000 U 受限 | 12 | 每档 4,117 ~ 4,363 | 24 h | 85.4 ~ 298.7 U | 旧仓超限 + 无新开成交 |
| D | 不受限 | 2 | 0 | — | — | — |
| D | 1,000 ~ 3,000 U 受限 | 12 | 每档 8,218 ~ 8,398 | 57 h | 160.5 ~ 669.2 U | 旧仓超限 + 无新开成交 |
| B | 不受限 | 3 | 0 | — | — | — |
| B | 1,000 U / 5 U · 10 U | 6 | 5,860（5,724 / 138）· 7,649（7,593 / 56） | 14 h · 12 h | 50.5 U · 33.5 U | 旧仓超限 + 无新开成交（另有缺线冻结 45 / 85） |
| B | 2,000 U / 5 U · 10 U | 6 | 5,961（5,837 / 129）· 5,860（5,724 / 138） | 13 h · 14 h | 76.8 U · 101.0 U | 同上 |
| B | 3,000 U / 5 U · 10 U | 6 | 5,990（5,837 / 153）· 5,866（5,749 / 117） | 21 h · 21 h | 146.1 U · 147.2 U | 同上 |

读法：受限格里实际净敞口的绝对值最大到 0.22 ~ 0.41（净敞口上限 0.20），总敞口最大到 1.07（总名义上限 1.0）；不受限的格（连续数量）没有超限小时。
这些数字只描述执行引擎的既有行为，不构成对任何策略的判断。

### 6.4 可继续使用的开发期结果清单

- 阶段二十二 78 格：入库汇总可以继续沿用（修复后的引擎下逐位相同，第 6.1 节）。
- Phase 9 ~ 21 全部已入库的运行汇总（配置、预测、账本）：本轮没有改写；凡是不依赖 T3 相关性的结论不受影响。
- 不受影响的还有：全部默认关闭的新开关在关闭时的历史复现（各阶段的冒烟黄金摘要与入库逐字节复现用例在全量档里照常跑）。

## 7. 未验证清单（skipped，不计入 passed）

全量档里按 `needs_rule_sources` 跳过的用例清单与原因见第 9 节的测试记录（`-rs` 输出摘录）。它们的共同原因是本机没有合规的开发窗 T3 产物
（四场纯规则参照都登记到 `2026-11-30`），涉及 Phase 9 / 10 / 11 / 12-A / 13-A / 13-A2 / 15-A / 15-B / 16 / 17 / 18 / 19 / 19-R / 20 / 21 / 22 的
历史报告逐字复现。其余没有验证的事项：

- `boundary_version: strict_v2` 只在合成面板上验证过边界性质，没有在任何正式运行上启用（启用与否是研发团队的决定）。
- `qty_step` / `margin_rate` 的取整多减路径只有确定性单测覆盖——阶段二十二没有任何已落盘格模拟数量步长或保证金率。
- Batch 2 的「移走原始文件 / 重建中途抛错」只用假下载器与故障注入验证，没有在真实 `data_ext/batch2/` 上做破坏性演练。

## 8. 待批准项

1. **T3 缺证**：是否重跑一场只到 `2026-05-31` 的 `T3_ASVOL`（或认可别的来源）以恢复各对比报告里的 T3 相关性门禁；在此之前这些门禁暂停判定。
2. **阶段二十二对比报告**：是否用修复后的代码重渲染（第 ⑤ 项将标为缺证、复核名单与判定随之变化）。
3. **旧折缓存标记**：28 场 × 189 + `S0` 的 136 个旧标记在新代码下整体退役；是否允许一次性离线核验后补写元数据（关系到 `S0` 的恢复成本）。
4. **`strict_v2` 边界**：是否设为新的训练默认（会改变验证样本数与早停，属于研究决定）。
5. **并行测试口径**：验收单里的 `-n 6 --dist worksteal` 以 `-n 3 --dist loadgroup` 代替（第 5.3 节）；`PYTEST_MAX_WORKERS` 缺省 3。
6. **测试提速目标**：日常档约 63 秒、Gate 1 档约 17 ~ 18 分钟，都没有达到任务书目标（第 5.4 节）；是否立项拆分 GPU 文件里不碰显卡的重型用例。
7. **受限格的事后敞口**（第 6.3 节）：是否补进阶段二十二报告的 ③。
8. **诊断开关的开销**：`PYTEST_GPU_MEM_LOG` 每个用过显卡的用例多花约 2 秒，只保留为诊断用途。

## 9. 测试记录与提交

**提交**（分支 `fix/p22-engineering-hardening`，基于 `4490072`；最终代码提交之后只有文档提交）：

| 提交 | 内容 |
| :--- | :--- |
| `3ab7356` | Batch 1（P0）：严格边界切分、T3 对照开发窗隔离、折缓存指纹与读入强校验 |
| `0c779c7` | Batch 2（P1）：事后敞口观测、反手保证金释放与子仓分摊、原子落盘与掉盘恢复 |
| `53dec7e` | Batch 3（P2）：干净环境测试、`historical` 分层、GPU 感知的并行测试、Gate 1 真实测试记录 |
| `f41d804` | P1-2 修正：子仓分摊只对取整多减的实打实差额收口 |
| `0b346af` | `--record-tests` 的子进程给空标准输入 |
| `5c1d585` | 登记 `xdist_group` 标记（禁用第三方插件自动加载时照常运行） |
| `bb63dfd` | `needs_rule_sources` 先后贴上 `historical` 与 `skipif` 两个标记 |
| `97437a0` | `--record-tests` 的 pytest 子进程用真实文件句柄并无窗口启动（最终代码提交） |

**Gate 1 测试记录**（`outputs/_gate1/p22fix.json`，不入库）：由
`uv run python scripts/compare_phase22.py --record-tests outputs/_gate1/p22fix.json -- -n 3 --dist loadgroup -q -p no:cacheprovider -m "not historical"`
在 `97437a040626`（干净检出）上实际跑出，`2026-12-22T23:42:57+00:00`：**2127 passed、0 failed、0 error、0 skipped**，1,039.72 秒（17 分 19 秒）；
Ruff 仅锁定目录 `src/judge/` 既有 6 条 B905（`src/judge/backtester.py` 3 条、`src/judge/portfolio.py` 3 条）。`load_test_record` 在该 HEAD 上接受这份记录，
自动生成的依据原文（没有手写）：

> uv run pytest -n 3 --dist loadgroup -q -p no:cacheprovider -m not historical → 2127 passed、0 failed、0 error（无跳过）；提交 97437a040626（干净检出，2026-12-22T23:42:57+00:00）；Ruff 仅锁定目录 src/judge/ 既有 6 条 B905；测试记录 scripts/compare_phase22.py --record-tests 产出

之后的提交只有文档：在文档提交上 `--gate-1 passed --test-record` 会以「不是当前检出的 HEAD」拒绝（按设计），需要时在当时的 HEAD 上重新 `--record-tests`。

**三层实测**（最终代码提交 `97437a0`，2026-12-23，RTX 3060 6G，机器上没有别的重负载；修复前取阶段二十二收工记录的串行数字）：

| 档 | 命令 | 结果 | 耗时 | 修复前 |
| :--- | :--- | :--- | :--- | :--- |
| 日常迭代 | `-n 3 --dist loadgroup -m "not slow and not historical" -q` | 1549 passed | **62.11 秒** | `-m "not slow"` 串行：1465 passed，118 秒 |
| 日常迭代（禁用第三方插件自动加载，只能串行） | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` + 同上的标记 | 1549 passed, 631 deselected | 136.34 秒 | — |
| Gate 1 | `-n 3 --dist loadgroup -m "not historical" -q` | 2127 passed | **17 分 19 秒**（测试记录） | 全量串行：2065 passed, 1 skipped，2,387 秒 |
| 全量 | `-n 3 --dist loadgroup -q` | 2127 passed, 53 skipped | **17 分 20 秒**（1,040.21 秒） | 全量串行：2065 passed, 1 skipped，2,387 秒 |

**未验证（skipped，不计入 passed）**：53 skipped（16 个文件：`test_phase9_indep_ai` 8、`test_phase10_ai_r15` 6、`test_phase11_dual_audit` 9、`test_phase12a_quad_and_tcn` 18，`test_phase13a_ai_upgrade` / `test_phase13a2_precision_upgrade` / `test_phase15a_basis_ls` / `test_phase15b_mlp_5m` / `test_phase16_cost_comparison` / `test_phase17_compare` / `test_phase18_compare` / `test_phase19_compare` / `test_phase19r_rule_screen` / `test_phase20_compare` / `test_phase21_grad_balance` / `test_phase22_compare` 各 1），原因同为「纯规则参照不在开发窗内，按封存红线不读取」（`p9_ctrl_t3_acct_svol` 等四场纯规则参照登记的数据右端 `2026-11-30` 越过开发窗右端 `2026-05-31`）。这些用例验证的是各阶段已入库对比报告的逐字复现，本机没有合规的纯规则参照时不读取、不复现。

**与任务书验收单第 3 项的偏离**：`uv run pytest -n 6 --dist worksteal -q` 没有运行（第 5.3 节）；以 `-n 6 --dist loadgroup -m "not historical"`
（2125 passed，18 分 14 秒，比最终代码少 2 个用例）与上表的全量档代替。

