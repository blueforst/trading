# 阶段二十二-FIX 返工验收记录（研发团队 GLM 复验清单 11 项，四批）

日期：2026-12-23。分支 `fix/p22-engineering-hardening`（**不自动合并 `main`**；Phase 23 正式训练按研发团队指示暂缓）。
研发团队的 GLM 复验报告《Phase22FIX_GLM复验与剩余问题.md》判定「局部修复有效，整轮暂不通过」，给出 11 项返工清单；本记录逐批写下
**基线失败签名 → 修后结果 → 提交 → 命令 → 环境 → 缺证 → 残余风险**，供独立核对。零新模型训练、零重跑正式实验、零调参；
封存盲测集（`2026-06-01` 起）与实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；全部新开关默认关闭。

## 0. 结论

| 清单项 | 一句话 | 提交 | 状态 |
| :--- | :--- | :--- | :--- |
| 01 只读 `--check-raw` 写盘 | 只读分支在建库 / 写日志 / 写汇总之前分流；状态库只经临时副本读 | `156cf05` | 已修 |
| 02 补下载失败覆盖上版 | 重建写暂存目录，发布前核对文件集合与行数只增不减，切换带发布日志 | `156cf05` | 已修 |
| 03 格恢复给改过的结果重写标记 | 落盘顺序 源结果 → 生成依据 → 派生 → 完成标记；先验源结果，对不上即隔离 | `156cf05` | 已修 |
| 04 Gate 1 测试记录 | 官方范围固定；应收 / 实跑 ID 逐条对账；提交与工作区三个时点一致且干净；Ruff 与 6 条既有告警逐条比对 | `fcace5e` | 已修 |
| 10 测试基础设施 | 未持锁直接返回；Windows `msvcrt` / 其余 `fcntl`；跨进程独占用例 | `fcace5e` | 已修 |
| 05 纯规则来源登记册 | 三道闸 `missing_config_data → sealed → blocked_source`；完整日期向量；本机无合规 T3 产物 → 相关性缺证 | `3f5cfeb` | 已修（T3 缺证） |
| 06 按实际标签跨度切分 | `label_reach`；D1 严格截止 `t + H < T_test(k)`；冷启动显式回退 | `3f5cfeb` | 已修 |
| 07 对比输入两道核验 | `current_reports`；期望集合来自登记（`drop_group`）；日收益一对一（`trailing_zero`）；指标重算（`fake_sharpe`） | `3f5cfeb` | 已修 |
| 08 连续路径敞口观测 | 默认关闭的 `trading.execution_watch` + 覆盖；没量过不填零；勘误 01（记录码 `continuous`） | `e553554` | 已修 |
| 09 离散分摊守恒 | 步长容差 + 确定性收口 + 有步长时的全平封顶吸附；对账断言未放宽（记录码 `sub_budget`） | `e553554` | 已修 |
| 11 折缓存绑定 | 格式 3：三样内容哈希、写入前与读回同一套校验、单一读口（记录码 `cache` / `finite_reordering`） | `e553554` | 已修 |
| 交付 · 三层测试与正式 Gate | Linux 串行 / 并行、Windows GPU 分组、候选提交上未经修改的正式 Gate | `e553554` | 已跑：Gate 1 档 2329 passed（1342.81 秒）；全量档 2329 passed, 53 skipped |

## 1. 范围与约束

- 保留已修代码与 78 格历史对照；暂缓合并主干和 Phase 23 正式训练；无需重跑正式模型。
- 研发团队的指令（原文）：「恢复期间先不要在唯一原盘运行 `--check-raw`、批量重建或自动修复实验目录。用独立副本核对状态库及其 WAL、
  已落盘清单、原始文件、Parquet 和实验完成标记。现有检查命令也会写盘。」——批 1 的全部故障注入只发生在系统临时目录，
  原盘 `data_ext/` 与 `outputs/` 没有运行任何采集、重建或 `--check-raw`。
- 复现包的临时插件 `serial_audit.py` 不用于任何正式验收（它只修饰 pytest 会话里未持锁的释放路径）。
- 锁定底座（`src/judge/`、`src/data/`、`configs/base.yaml`、`tests/test_anti_leakage.py`）零改动。

## 2. 环境

| 项 | 取值 |
| :--- | :--- |
| 主机 | AMD Ryzen 7 6800H（8 核 16 线程）、64 GB RAM、RTX 3060 6 GB；Windows 10.0.26300 x64，Git Bash |
| Python 栈 | uv 0.13.13 管理的 Python 3.12.16；仓库 `.venv`（`uv sync --extra indep_ai`）；pytest 9.2.0、xdist 3.9.0、ruff（`uvx ruff check`） |
| Linux 核验 | WSL2 Ubuntu-26.04，独立 venv `~/.cache/p22fix-linux-venv`（`uv sync` 经阿里云镜像；**没有 torch**；`libgomp1` 已装） |
| 基线取签名 | `git worktree add --detach` 到各批的父提交，用主检出的 `.venv\Scripts\python.exe -m pytest` 在 worktree 里跑修后的新测试文件（`pythonpath` 相对当前目录，`src` 取 worktree 的） |
| 记录文件 | `outputs/_p22fix_records/`（不入库）：各批 junit XML 与 jsonl 签名 |
| Gate 的启动方式 | 长测试只能无窗口启动（有控制台时会被控制台关闭事件打断）：计划任务运行 `.venv\Scripts\pythonw.exe` 上的草稿启动器 `E:\E_workspace\_scratch\p22fix2\run_hidden2.py`，子进程带 `CREATE_NO_WINDOW` 与 `CREATE_NEW_PROCESS_GROUP` 两个标志；命令与参数原样是上面 Gate 1 档那一行，不经任何 pytest 插件或包装；全量档同一启动器的 `pytest` 模式 |

**逐批取基线签名与修后核对的命令**（记录都在 `outputs/_p22fix_records/`）：

```bash
git worktree add --detach <目录> <基线提交>                      # 基线 = 该批返工前的分支提交
<把修后的新测试文件拷进 <目录>/tests/>
<E:\E_workspace\trading\.venv\Scripts\python.exe> -m pytest <该批的新测试文件…> -q -p no:cacheprovider --tb=no [-m "<标记表达式>"] --junitxml=<记录>.xml   # 在 worktree 里跑：`src` 取 worktree 的
uv run pytest <同一批测试文件…> -q -p no:cacheprovider [--junitxml=<记录>.xml]                              # 修后：在本分支检出上
python <草稿>/audit/summarize_records.py outputs/_p22fix_records <标签>=<xml>…                              # 汇总成 jsonl 签名表
```

| 批 | 基线 | 基线上跑的测试文件 | 结果 | 记录 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `65e4396` | `tests/test_phase22_fix_rework_batch2.py` | 19 failed / 0 passed | `batch1_baseline_65e4396_test_phase22_fix_rework_batch2.xml` |
| 1 | `65e4396` | `tests/test_phase22_fix_rework_cells.py` | 收集错误（基线 `cells` 没有 `SOURCE_MARK`） | `batch1_baseline_65e4396_test_phase22_fix_rework_cells.xml` |
| 2 | `156cf05` | `tests/test_phase22_fix_harness.py` | 2 failed / 8 passed | `batch2_baseline_156cf05_harness.xml` |
| 2 | `156cf05` | `tests/test_phase22_fix_gate1.py` | 收集错误（基线没有 `RECORD_VERSION`） | `batch2_baseline_156cf05.xml` |
| 3 | `fcace5e` | `tests/test_phase22_fix_rework_boundary.py`、`tests/test_phase22_fix_boundary.py`、`tests/test_phase22_compare.py`，`-m "not slow and not historical"` | 6 failed / 11 passed | `batch3_baseline_fcace5e.xml` |
| 3 | `fcace5e` | 同上三个文件，`-m "slow and not historical"` | 15 failed / 24 passed / 66 errors | `batch3_baseline_fcace5e_slow.xml` |
| 3 | `fcace5e` | `tests/test_phase22_fix.py` | 收集错误（基线 `compare_p9` 没有 `RULE_SOURCE_FILES`；`fcace5e` 的临时 worktree 上补录） | `batch3_baseline_fcace5e_fix.xml` |
| 4 | `a090b8a` | `tests/test_phase22_fix_rework_watch.py`、`tests/test_phase22_fix_rework_budget.py`、`tests/test_phase22_fix_rework_cache.py` | 38 failed / 6 passed | `batch4_baseline_a090b8a_final.xml` |
| 1 ~ 3 修后 | 本分支 | 批 1 ~ 3 的 9 个测试文件，`-m "not slow and not historical"` | 113 passed | `batch123_after_nonhistorical.xml` |
| 1 ~ 3 修后 | 本分支 | 其中 slow 的 3 个测试文件，`-m "slow and not historical"` | 105 passed | `batch123_after_slow.xml` |

## 3. 逐批记录

各批「修后」的数字是那一批提交时测得的；最终代码上的全量结果以第 4 节的 Gate 记录为准。

### 3.1 批 1 · 01 / 02 / 03 数据保护（提交 `156cf05`，基线 `65e4396`）

**基线失败签名**（`E:\E_workspace\_scratch\p22fix2\baseline_batch1.jsonl`，本机 65e4396 上复现）：
- `check_raw_cli`：退出码 0、「核对了 0 项」却报健康，同时**建了状态库、建了日志目录、改写了汇总**（`created_db / created_logs / summary_changed` 全为真）。
- `partial_download`：2 个 ok 单元在重试失败后变成 1 ok / 1 failed，落盘行数 2 → 1（失败的重试覆盖了上一版好数据）。
- `cell_recovery`：被改过的格结果（sharpe 99.0）经「恢复」拿到了新的完成标记（`marker_written` 真）。

**新测试在基线上的签名**：`tests/test_phase22_fix_rework_cells.py` 收集错误（基线 `cells` 没有 `SOURCE_MARK`）；
`tests/test_phase22_fix_rework_batch2.py` 19 failed / 0 passed（`read_snapshot` / `StateMissing` / `_write_journal` / `publish_journal`
不存在，`--check-raw` 退出码 0 而不是 3「缺证」，摘要缺 `publication` 键）。

**修后**：两文件与 `tests/test_phase22_fix_cells.py`、`tests/test_phase22_fix_batch2.py` 全部通过（批 1 ~ 3 的测试文件在最终代码上
非 slow / 非 historical 子集 113 passed，slow / 非 historical 子集 105 passed）。

### 3.2 批 2 · 04 / 10 测试可信度（提交 `fcace5e` + `a090b8a`，基线 `156cf05`）

**基线失败签名**（`outputs/_p22fix_records/batch2_baseline_156cf05_harness.*`）：`tests/test_phase22_fix_harness.py` 2 failed / 8 passed——
「未持锁时的释放不需要任何平台模块」在基线上 `ModuleNotFoundError: import of msvcrt halted`、GPU 锁跨进程独占用例在基线 conftest 上
`AttributeError`；`tests/test_phase22_fix_gate1.py` 收集错误（基线 `scripts/compare_phase22.py` 没有 `RECORD_VERSION`）。

**修后**：harness 10 passed、gate1 45 passed。`a090b8a`：没装 torch 的 Linux 上五个在模块级 `import torch` 的测试文件让整次收集
exit 2（复验包 `linux.log` 里的那类平台错误）→ 改成「有则用、没有则记 None」+ 14 个用例 `needs_torch`。

### 3.3 批 3 · 05 / 06 / 07 数据与模型边界（提交 `3f5cfeb`，基线 `fcace5e`）

**基线失败签名**（`outputs/_p22fix_records/batch3_baseline_fcace5e*`）：非 slow / 非 historical 子集 6 failed / 11 passed
（`calibrate_fold_betas` 没有 `horizon_hours`，`train_schedule.label_reach` / `pipeline.calibration_cutoff` / `compare_p22.expected_groups`
不存在）；slow / 非 historical 子集 15 failed / 24 passed / 66 errors（含 72h 标签 + 72h 隔离带下验证段首小时本应排除的样本
`(4536 + 48) < 4584`）；`tests/test_phase22_fix.py` 收集错误（基线 `compare_p9` 没有 `RULE_SOURCE_FILES`）。

**修后**：`tests/test_phase22_fix.py` 54 passed、`test_phase22_fix_rework_boundary.py` 31 passed、`test_phase22_fix_boundary.py` 43 passed、
`tests/test_phase22_compare.py` 77 passed / 1 skipped（对比报告落盘前的入库复现用例按设计跳过）；日常档 1659 passed；
slow 非 historical 子集 152 passed。T3 相关性：本机没有合规的开发窗产物（入库四场纯规则参照都登记到 2026-11-30），继续记缺证。

### 3.4 批 4 · 08 / 09 / 11 千 U 执行与缓存（提交 `e553554`，基线 `a090b8a`）

**基线失败签名**（`outputs/_p22fix_records/batch4_baseline_a090b8a_final.jsonl`，修后的三个文件原样放到基线上跑）：三个新测试文件 44 项里 **38 failed / 6 passed**（观测 0 / 10 通过、子仓回分 2 / 18、折缓存 4 / 16）。
有分量的几条：`phase_budget：小时 32 … 各子策略数量之和与真实持仓相差 4.476e-10 / 4.448e-10`、`小时 4 … 相差 2.500e+01`
（清单 09 的两个反例原样复现）；10 条 `DID NOT RAISE ValueError`（主预测被换成同样长度的别的有限数组、顺序被打乱、整体缩放、
对照预测被换、训练登记被改、另存的指纹被改——基线一律静默命中；清单 11）。6 条基线即通过的用例是守恒式：对账断言没有放宽、
连续数量格不记取整账本、未知格式照样拒绝、命中标记与冻结重放读同一份行号、冻结预测在改过的执行参数下照常重放而折缓存退役、
六段核对闸只放行执行参数的改动。

**返工中自查出的四处问题（已在同一提交里修掉）**：
1. 只减仓腿全平封顶的浮点吸附第一版对所有离散格生效，改变了**已入库**受限格的数字（`p22_b_t2_k2000_u5` 与入库不同、
   B-21 冒烟格报 `fill_quantities` 的残仓错）。已限定为仅 `qty_step` 给出时生效；无步长的 B 受限格 `p22_b_g3f3_k3000_u10`
   三组成交与基线 worktree 逐行相同。那一轮 78 格测量作废，用修后引擎重跑。
2. `tests/test_phase15b_mlp_5m.py` 五个在用例体内才 `import torch` 的用例在没装 torch 的 Linux 上失败而不是跳过 → 加 `needs_torch`。
3. 事后敞口观测里「结算之前没超、本小时有新开成交」的超限小时没有原因标签（表格里是空键）→ 显式记 `new_fill_over`。
4. 勘误 01 与观测报告的初稿把逐桶比对一律写成「逐个相同」——验收报告第 6.3 节对 A 2,000 / 3,000 U 四个桶只给了合计、对 C / D 只给了
   每档范围；结论里「A 2,000 / 3,000 U 桶」还是手写的标签 → 改成按报告实际给出的粒度分三类计数、标签由数据生成，勘误与报告重新合并。

**修后**：`tests/test_phase22_fix_rework_watch.py` 10 passed、`tests/test_phase22_fix_rework_budget.py` 18 passed、
`tests/test_phase22_fix_rework_cache.py` 16 passed（合计 44）；Windows 日常档 1703 passed，58.58 秒；slow 非 historical 子集（16 个测试文件：
独立 AI 线 AST 隔离锁与模块集合锁、折缓存指纹、成本感知 GPU、格引擎）154 passed，372.20 秒；Linux（WSL2 Ubuntu-26.04，没有 torch）
串行 302 passed / 5 skipped（56.69 秒）、并行 302 passed / 5 skipped（33.98 秒）——批 1 ~ 4 触及的 19 个测试文件，跳过的 5 项都是
`test_phase15b_mlp_5m.py` 的 `needs_torch`（取签名时工作树尚未提交，代码与 `e553554` 相同）。

**测量（08）**：只读重放 78 格（`scripts/audit_phase22_execution_watch.py --shard K/3` 三片并行约 21 分钟，逐格合计 3,745 秒；观测打开、不落盘）：206 条账本的基准档净夏普 / 总收益 / 最大回撤 / 账务恒等式误差 / 成交笔数与入库汇总逐项相同；覆盖 9,482,592 / 9,482,592 / 0 小时（窗口 / 量过 / 没量）。连续数量格 11 格、29 条账本全部有结算之后仍超限的小时——B 6,757（净 6,588 / 总 169，最长 21 h，最大越限 0.0550 权重）、C 4,327（4,290 / 37，24 h，0.0995）、D 8,406（8,211 / 195，57 h，0.2188）、A 22,997（22,796 / 201，47 h，0.2495）；收益率不变核对格 `p22_a_g3f3_k1000_cont` 5,538 小时（5,535 / 3），最大越限 97.8 U。受限格 24 个路径 × 资金档 × 最小名义桶与验收报告第 6.3 节逐桶比对全部相同（8 个 A / B 桶连净 / 总拆分逐个相同、4 个 A 2,000 / 3,000 U 桶报告只给合计、12 个 C / D 桶落在报告给出的范围内）。结果在 `reports/engineering/phase22_fix_execution_watch.{md,json}` 与勘误 01（`docs/PHASE22FIX_ERRATA_01.md`，由合并数据生成）。

## 4. 三层测试与正式 Gate（候选提交 `e553554`）

候选提交是批 4 的代码提交 `e553554`（干净检出：`git status --porcelain -- src scripts tests configs pyproject.toml uv.lock` 为空）；之后的提交只改文档与报告（`git diff --stat e553554..HEAD -- src scripts tests configs pyproject.toml uv.lock` 为空）。

| 档 | 命令 | 结果 | 记录 |
| :--- | :--- | :--- | :--- |
| 日常档（Windows） | `uv run pytest -m "not slow and not historical" -n 3 --dist loadgroup -q` | 1703 passed，58.58 秒 | `outputs/_p22fix_records/batch4_after_daily.xml`（批 4 提交前的工作树，代码与 `e553554` 相同；目标 < 30 秒，未达） |
| slow 非 historical 子集（Windows） | 16 个测试文件，`-m "slow and not historical" -n 3 --dist loadgroup` | 154 passed，372.20 秒 | `outputs/_p22fix_records/batch4_after_slow.xml`（独立 AI 线 AST 隔离锁与模块集合锁、折缓存指纹、成本感知 GPU、格引擎） |
| **Gate 1 档（Windows，未经修改的正式 Gate）** | `uv run python scripts/compare_phase22.py --record-tests outputs/_gate1/p22fix_rework.json -- -n 3 --dist loadgroup -q -p no:cacheprovider -m "not historical"` | **2329 passed，1342.81 秒（22 分 23 秒）** | 测试记录 `outputs/_gate1/p22fix_rework.json`（不入库）：提交 `e553554`、干净检出、官方范围、应收 = 实跑 = 2329 个测试 ID、Ruff 恰为锁定区既有的 6 条 B905；Gate 1 档按标记排除 `historical` 层 |
| 全量档（Windows） | `uv run pytest -n 3 --dist loadgroup -q` | 2329 passed, 53 skipped，1340.05 秒（22 分 20 秒） | `outputs/_p22fix_records/full_final.xml`；53 skipped 全部是 `needs_rule_sources` 的历史复现用例（16 个测试文件：`test_phase12a_quad_and_tcn` 18、`test_phase11_dual_audit` 9、`test_phase9_indep_ai` 8、`test_phase10_ai_r15` 6、其余 12 个文件各 1；原因同为「纯规则参照不在开发窗内，按封存红线不读取」），不计入 passed；全量档 = Gate 1 档的 2,329 个 + 53 个 `historical` 层，共 2,382 个用例；运行期间采样同样是只有 1 个 python 进程持有显存（63 次采样，独占显存峰值 3,787 MB） |
| GPU 分组（Windows） | Gate 1 档与全量档里 21 个会初始化 CUDA 的测试文件是同一个 xdist 分组、`--dist loadgroup` 下只由一个 worker 执行 | 运行期间每 20 秒采样各进程显存与 python 进程：64 次采样里持有显存（> 20 MB）的 python 进程始终只有 1 个（三个 worker 中的一个；它的独占显存峰值 3,787 MB，整卡含桌面应用的峰值 5,692 MB） | `outputs/_p22fix_records/gpu_watch_{gate,full}.txt`、`pyprocs_{gate,full}.txt`（每 20 秒一行：各进程独占显存；python 进程的 PID 与启动时刻）；单独的 GPU 用例链（21 个文件、`-n 1`）本轮没有重测计时，上一轮的 701 passed 约 17 分 51 秒仍是下界 |
| Linux 串行 / 并行（WSL2 Ubuntu-26.04，没有 torch） | 批 1 ~ 4 触及的 19 个测试文件，`-m "not slow and not historical"`；串行禁用第三方插件自动加载，并行 `-n 2 --dist loadgroup` | 串行 302 passed / 5 skipped，56.69 秒；并行 302 passed / 5 skipped，33.98 秒 | `outputs/_p22fix_records/p22fix_linux_final_{serial,parallel}.xml`；跳过的 5 项都是 `test_phase15b_mlp_5m.py` 的 `needs_torch`（Linux 上没有 torch）；Linux 这一遍只含批 1 ~ 4 触及的非 slow 用例，不含 GPU 链与 slow 层 |

Gate 1 档的 2,329 个用例 = 全部 2,382 个减去 53 个 `historical` 层（`uv run pytest -m "not historical" --co -q`：`2329/2382 tests collected (53 deselected)`；xdist 的汇总行不报 deselected，所以测试记录里的 `deselected` 计数是 0）。与上一轮（2,127 passed，1039.72 秒）相比多 202 个用例（返工四批新增）、多 303 秒。**未验证（skipped，不计入 passed）**：全量档里的 53 个历史复现用例，原因同为「纯规则参照不在开发窗内，按封存红线不读取」。

Linux 最后一遍在提交本记录的检出上又跑了一次（HEAD `e553554`，只有文档与报告未提交）：串行 302 passed / 5 skipped，55.90 秒；并行 302 passed / 5 skipped，33.84 秒（`outputs/_p22fix_records/p22fix_linux_tip_{serial,parallel}.xml`）。阶段二十二横向对比报告的重新生成命令：`uv run python scripts/compare_phase22.py --gate-1 passed --test-record outputs/_gate1/p22fix_rework.json`（约 3 分 51 秒，在 HEAD `e553554`、代码树干净时消费测试记录）。

## 5. 记录码索引

| 记录码 | 含义 | 出处 |
| :--- | :--- | :--- |
| `continuous` | 连续数量路径的事后敞口观测与覆盖（未测不填零） | 勘误 01、`reports/engineering/phase22_fix_execution_watch.*` |
| `sub_budget` | 离散数量 B 路径的子仓回分按执行器实际取整差额收口 | `src/indep_ai/execution.py`（`allocate_sub_positions(…, step=…)`、`_close_allocation`、`CLOSE_SNAP_REL`） |
| `cache` | 折缓存格式 3：三样内容哈希、写入前与读回同一套校验、单一读口 | `src/indep_ai/pipeline.py`（`FOLD_CACHE_FORMAT = 3`、`RETIRED_FORMATS`、`FoldCache._validated`） |
| `finite_reordering` | 预测顺序被打乱（值仍有限、长度不变）不再被当成合法命中 | 同上，`fold_marker_problems` 的 `pred_hash` / `alt_hash` |
| `missing_config_data` / `blocked_source` / `late_last_date` / `middle_date` | 纯规则来源三道闸与完整日期向量的拒绝码 | `src/indep_ai/compare_p9.py` / `eval_common.py`（批 3） |
| `current_reports` / `drop_group` / `trailing_zero` / `fake_sharpe` | 横向对比输入两道核验的拒绝码 | `src/indep_ai/compare_p22.py`（批 3） |
| `strict_v2` / `d1_calibration` | 按实际标签跨度切分与 D1 严格截止的登记 | `src/indep_ai/train_schedule.py` / `pipeline.py`（批 3） |

## 6. 缺证清单

1. 研发团队 GLM 复验报告《Phase22FIX_GLM复验与剩余问题.md》与复现包（`serial_audit.py`、`batch2_extra.py`、`recheck.py`、`linux.log` 等）
   没有随交接落成文件——仓库里没有、本机也没有原件：返工按交接里抄录的第 6 节顺序与验收要点执行，本机取证是照复现包探针重写的
   （草稿目录 `audit/probes_batch1.py`），无法逐字对照原文。
2. T3 相关性：本机没有合规的开发窗（到 2026-05-31）T3 产物——入库四场纯规则参照都登记到 2026-11-30（含封存期），不读；
   相关性缺证、相关门禁暂停判定。是否重跑一场只到 2026-05-31 的 `T3_ASVOL` 留研发团队裁定。
3. Linux 环境没有 torch：GPU 用例在 Linux 上只验证了「按 `needs_torch` 跳过」，GPU 链只在 Windows 上实跑（本机只有一块 RTX 3060）。
4. 78 格历史对照只做了「只读重放与入库汇总逐项相同」的核对，没有重跑任何格（按任务要求）；入库汇总里连续数量格的
   `exposure_watch` 缺省值没有改写，只在勘误 01 里以测量结果为准。
5. 本机旧的按折完成标记（legacy、无元数据）与格式 2 标记的退役只在单测里验证——本轮没有启动任何训练。
6. `qty_step` 路径在入库格里没有用过（登记矩阵的受限格只用最小名义）：清单 09 的修复只经合成用例验证，没有在真实面板上跑过带步长的 B 格。
7. GPU 用例链（21 个测试文件、`-n 1`）的单独计时本轮没有重测；GPU 用例只在 Gate 1 档与全量档里实跑（Windows，一块 RTX 3060）。
8. 重新生成的阶段二十二横向对比报告没有第二个独立过程去复现它：逐字节复现用例 `test_landed_p22_report_is_reproduced_from_the_landed_runs` 带 `needs_rule_sources`，因 T3 缺证在全量档里跳过（报告本身是候选提交上当场新生成的）。

## 7. 残余风险与留研发团队裁定的事项

1. 是否把统一 P0 执行基线的四个开关设为代码默认（阶段十九 / 二十遗留）。
2. `trading.execution_watch` 是否设为格落盘的默认：连续数量格的汇总今后应带覆盖与观测（建议是）；本轮没有重跑 78 格。
3. 折缓存格式 3：旧的格式 2 标记一律退役、不再续用；不建议离线补写哈希（内容无法核验的标记不该续用）。
4. 下一轮登记带 `qty_step` 的受限格时，先在真实开发面板上静默干跑一遍 B 路径（本轮的 09 只在合成用例上验证）。
5. `tests/test_phase17_compare.py` 的 `compare_p9` 行数锁另给了 40 行额度（来源登记只能住在全仓库唯一允许出现纯规则入库路径的模块）：请确认。
6. `train_schedule.py` 的源码计入 MLP 折缓存指纹：批 3 之后本地旧的 MLP 按折完成标记在下次启动时退役到 `stale/`（只影响续跑缓存）。
7. 没有步长的离散格里 `fill_quantities` 对 1e-17 残仓后的 `open` 报错是既有行为（与阶段十七的浮点残渣债务同类）；本轮的全平封顶吸附只在有步长时生效，没有动它。
8. 测试提速目标（日常档 < 30 秒、Gate 1 < 1 ~ 3 分钟）仍未达到，原因见上一轮验收报告第 5.4 节；本轮没有再立项。
9. 勘误 01 的结论（连续数量格在结算之后同样有大量超限小时）只描述执行引擎的既有行为，对策略判断的含义留研发团队；本记录不构成提名。
10. 阶段二十二横向对比报告已在返工后的代码上、用候选提交的测试记录重新生成：G2 第 5 项（与 `T3_ASVOL` 的相关性）因缺证暂停判定、不计通过，复核名单由 `B-T2` / `R1-db03` 变为**空**——这不是新的绩效结论，两者记在 JSON 的 `decisions.suspended.pending_review`，待合规的 T3 开发窗产物补齐后再生成一次再判；Markdown 的建议清单没有把这两个名字写出来（只在 G2 表的「相关性（暂停：缺证）」里），是否补一句留研发团队。其余统计与入库版逐值相同。
