# 阶段二十二-FIX 返工复验记录（阻断项 A / B / C / D / E 与测试精简）

日期：2026-12-23 ~ 24。分支 `fix/p22-engineering-hardening`（**不自动合并 `main`**；本轮没有发起合并，也没有任何正式训练）。
研发团队对上一轮返工的复验判定「部分通过」，下达《Phase 22-FIX 返工复验与测试精简任务书》：保留修复分支与已入库的 78 格，先修三个阻断项，
再做验收前置两项，测试精简在同一轮里分开提交、分开计时。本记录逐批写下**失败条件 → 修后输出 → 提交 → 命令 → 缺证 → 残余风险**，
使下一位接手的人只凭这份 Markdown 就能重建每一类关键反例。零新模型训练、零重跑正式实验、零调参；封存盲测集（`2026-06-01` 起）与
实盘前瞻封存区（`2026-12-01` 起）一个字节都没有读；已入库的 78 格没有改动；全部行为开关的代码默认值仍是关闭。

## 0. 结论

| 项 | 一句话 | 提交 | 状态 |
| :--- | :--- | :--- | :--- |
| A · 读回不做破坏性恢复 | 读回只拒绝、不修复、不删除；自动恢复先验证唯一完整副本再原子改名；清理是独立步骤 | `adfd73f` | 已修 |
| B · 发布前核对历史覆盖 | 按每个源的实际唯一键做反连接，换页 / 空洞都不发布；`--check-raw` 核对计划 / 状态库 / 清单三方键集合，有失败未解不输出健康 | `adfd73f` | 已修 |
| C · 正式 Gate 记录器 | 子进程环境净化 + 生效配置入记录；应收出自一次带标记的可信收集并与源码静态清点对账；必测项逐 ID 实际通过 | `adfd73f` | 已修（记录格式 v3） |
| D · 每个成本档重算指标 | 带日收益序列的每一档都重算，缺必需指标 / 缺序列即拒绝；`series_verified` 如实计数 | `43a634d` | 已修 |
| E · 来源核验的读取口径 | 先比大小再读字节；`reads` / `blocked_because` 如实记账；「没有打开」只在真没打开时说；测试盯原始字节读取 | `43a634d` | 已修 |
| 测试精简 | 两项实测实验（拒单用例内存化、重建夹具缩小）+ 重复准备合并（gpu 分组按用例登记、重的模块级夹具只建一遍）+ 弱断言清理 | `92e6729` / `e96405a` / `879d9a0` | 已提交；耗时目标没有达成（第 5 节如实给出） |

未达成的目标如实写在第 5 节：日常档与 Gate 1 档的耗时目标（< 30 秒 / 1 ~ 3 分钟）本轮**没有达成**，精简前后的同口径实测见该节。

## 1. 范围与约束

- 任务书的硬约束（原文照录）：「所有故障注入只允许在独立临时副本进行。不得向原盘写入试验数据。」「未修前不要在唯一原盘调用可能触发恢复的
  读取或重建入口。」「继续暂停缺少 T3 证据的相关判定，不从真实跨窗材料现切数据，不改已经入库的 78 格。」「禁止靠多加 `historical`、放宽容差、
  吞异常或把多条失败合成一个不可定位的大循环换取速度。」「此次验收没有发起合并或正式训练。」
- 本轮全部故障注入都发生在系统临时目录（`tempfile.mkdtemp` / pytest 的 `tmp_path`）；原盘 `data_ext/` 没有运行任何采集、重建、恢复、清理或
  `--check-raw`；`outputs/` 下只写了测试记录与证据文件（`outputs/_p22fix_records/round3/`，不入库）。
- 锁定的共享底座（`src/data/`、`src/judge/`、`configs/base.yaml`、`tests/test_anti_leakage.py`）零改动。
- `tests/test_phase17_compare.py` 里 `compare_p9.py` 的行数硬门槛改为维护提示（原定在测试精简那一批，因 E 的加固只能住在 `compare_p9`
  而提前到批 2，见 3.2）。

## 2. 环境

- 机器：AMD 6800H（16 逻辑核）+ 64 GB + RTX 3060 Laptop 6 GB；Windows 11（10.0.26300）；Python 3.12.16、pytest 9.2.0、xdist 3.9.0。
- 三层测试口径不变：日常档 `-m "not slow and not historical" -n 3 --dist loadgroup`；Gate 1 档 `-m "not historical" -n 3 --dist loadgroup
  -p no:cacheprovider`；全量档 `-n 3 --dist loadgroup`。并行只用 `loadgroup`，GPU 用例集是一个 xdist 分组。
- **本轮遇到的干扰计时的事**（都记在这里，读第 5 节的数字时要带上）：
  1. 上一轮登记的两个一次性计划任务 `p22fix_rework_gate` / `p22fix_rework_full` 没有删除，它们的兜底触发时间是登记时刻 + 3 小时，
     23:07:25 / 23:36:03 各重跑一次原命令。`p22fix_rework_gate` 在本轮改动尚未提交的工作区上重跑了正式 Gate 记录（23:07:25 ~ 23:20，
     已终止；它写的记录必然不合格，且跑完会覆盖上一轮的证据文件 `outputs/_gate1/p22fix_rework.json`）；`p22fix_rework_full` 在触发前
     （23:36:03 之前）删除。两个任务都已注销；上一轮的两份证据文件已先备份到 `outputs/_p22fix_records/round3/`，原文件逐字节未变。
     **教训：每次无窗口长任务跑完立刻 `schtasks /Delete`；测耗时或跑正式记录之前先 `Get-ScheduledTask` 查遗留任务。**
  2. 2026-12-23 22:51:29 起本机一直在运行一个游戏（`dontstarve_steam_x64.exe`，占 CPU 与独显），00:13:14 结束；它不属于本轮工作、也没有去动它。
     基线耗时（21:50 ~ 22:17）测于游戏启动之前；游戏期间的计时都没有采用，第 5 节的精简后与对照都测于游戏结束之后的空闲机器。
- 双重负载下的一次日常档（23:10 ~ 23:16，游戏 + 遗留的 Gate 任务）有 5 条 `tests/test_phase22_fix_fold_cache.py::test_tampered_markers_are_refused`
  失败；之后在只有游戏负载与空闲两种条件下各重跑该文件 2 次与 1 次（25 passed），整份日常档在只有游戏负载下 1725 / 1742 passed。
  **负载下那 5 条失败的原因没有定位**（当次输出只保留了末尾），列为残余风险（第 7 节）。
- **计时口径上的两个发现**（第 5 节）：采样脚本经计划任务启动，pytest 进程是 BelowNormal 优先级，与命令行的 Normal 不可比；同一份基线代码在
  12-24 凌晨比 12-23 晚上慢约一成（日常档 87.89 → 100.05 秒），所以精简的净效果只能用同一时段的对照来读。

## 3. 逐批记录

每批的原始输出都在 `outputs/_p22fix_records/round3/`（不入库；下一位接手的人按下面的命令可以重建）。

### 3.1 批 1 · 阻断项 A / B / C（提交 `adfd73f`，基线 `067816e`）

#### A · 读回不做破坏性恢复

**失败条件**（`signature_ab.py baseline_067816e`，在临时目录里搭一个 Batch 2 落盘区）：发布在两次改名之间崩溃、发布日志 `_publish/<数据集>.json`
丢失、暂存区留着唯一的旧版目录 `retired-example`，此时读回（`load_batch2`）。

```
A · journal lost between the two renames, then a read
  publication_state: {'status': 'interrupted', 'detail': "没有发布日志，但暂存区留着旧版目录 ['retired-example']"}
  load_batch2 -> FileNotFoundError: coinbase_spot_1h 还没有落盘
  recoverable copies after the read: []          ← 唯一的旧版副本没了
```

**修后**：读回直接拒绝并列出候选副本，目录一个不动；恢复与清理各是独立步骤。

```
  load_batch2 -> PublicationInterrupted: coinbase_spot_1h 的正式目录现在不是一份完整的版本（interrupted：没有发布日志，正式目录不在，
      暂存区留着旧版目录 ['retired-example']），读取之前先恢复。读取与只读核对都不修复、不删除任何目录；候选副本：旧版目录 …
  recoverable copies after the read: ['_staging/coinbase_spot_1h/retired-example/BTC-USD.parquet']
```

- 读回（`load_batch2` / `landing_files`）与只读核对（`--check-raw`）都先过 `assert_readable`：发布日志缺失 / 截断 / 读不出，或正式目录不是
  一份完整的版本，一律抛 `PublicationInterrupted`。
- 自动恢复（下一次采集该源之前，或显式 `scripts/data_ext/ingest_batch2.py --sources <源> --recover-publication`）只做「先验证唯一完整的
  副本、再原子改名」：候选按发布日志登记的大小、或状态库里 `ok` 单元登记的分区与行数合计核对；多份内容不同的候选、候选不完整、
  判不出崩溃落在哪一步，都不动任何目录并报错。
- 清理是独立步骤 `--cleanup-publication`：只在正式目录是验证过的完整版本、且上一次发布已收尾时才删暂存区里用不到的目录。
- 反例回归：`tests/test_phase22_fix_rework2_batch2.py`（15 条，修前 15 failed：`baseline_067816e_rework2_batch2.xml`；修后
  `after_ab_batch2.xml` 61 passed，含既有 Batch 2 的慢用例）。重建命令：
  `uv run python -m pytest tests/test_phase22_fix_rework2_batch2.py tests/test_phase22_fix_rework_batch2.py tests/test_phase22_fix_batch2.py -q`

#### B · 发布前核对历史覆盖

**失败条件**（同一个脚本）：① 两轮分页源下载行数相等但内容换了一页；② 官方 346 单元计划里有 1 个单元失败未解，然后 `--check-raw`；
③ 清单（manifest）里的键全是错的，然后 `--check-raw`。

```
B1 · equal rows, a page swapped
  round 2: {'published': True, 'kept_previous': False, 'reason': ''} rows {'BTC-USD.parquet': 2} ['2024-01-13 12:00', '2024-01-26 00:00']
B2 · one failed unit, then --check-raw
  --check-raw: (0, ['[coinbase] 计划 346 个单元：状态为 ok 且逐个核验 345 个，… 缺证 0 条', '[check-raw] 结论：通过；…（退出码 0）'])
B3 · manifest keys all wrong, then --check-raw
  --check-raw: (0, ['[coinbase] 计划 346 个单元：状态为 ok 且逐个核验 346 个，… 缺证 0 条', '[check-raw] 结论：通过；…（退出码 0）'])
```

**修后**：

```
B1  round 2: {'published': False, 'kept_previous': True, 'reason': 'history_lost'} rows … ['2024-01-01 00:00', '2024-01-13 12:00']（上一版逐字节保留）
B2  --check-raw: (3, ['[coinbase] 计划 346 个单元：完整 345 / 真实无归档 0 / 失败 1 / 未下载 0；… 缺证 1 条', '[coinbase] 计划未完成：1 个单元失败未解 …'])
B3  --check-raw: (3, ['[coinbase] 计划 346 个单元：完整 346 / … 缺证 3 条', '[check-raw] 结论：缺证（不能判定健康）；…'])
```

- `_publish` 按每个源的实际唯一键（`KEY_COLUMNS`：溢价 标的 × 分区内时间戳；分页源 标的 / 币种 × 时间戳；独立快照 日期）对上一版做反连接：
  上一版已有的键新版本一个都不能少。行数相等的换页、行数更多但有空洞都不发布（`history_lost`；覆盖缩减另记 `coverage_shrink`），
  新版本留在 `_staging/<数据集>/refused-*`。
- `--check-raw` 核对计划 / 状态表 / 清单三方：计划键重复、清单缺列 / 键重复 / 与状态库互有多余键 / 逐键字段不同都算不符；结论行区分
  完整 / 真实无归档 / 失败 / 未下载；计划里还有失败未解的单元时退出码 3，不输出健康。

#### C · 正式 Gate 记录器（`scripts/compare_phase22.py --record-tests`，记录格式 v3）

**失败条件**（`signature_c.py baseline_067816e`：隔离的临时 Git 仓库 + 真实 pytest；修前四种情形里有三种的记录被接受为 `Gate 1 = passed`，剩下那种原本就拒绝）：

| 行 | 情形 | 修前（记录格式 v2） | 修后（记录格式 v3） |
| :--- | :--- | :--- | :--- |
| 1 | 业务测试文件一条过一条败 | 拒绝（退出码 1、记录里有失败） | 拒绝，两条理由与修前相同 |
| 2 | 环境带 `PYTEST_ADDOPTS=-k "not test_bad"` | 应收 4 / 实跑 4 全过（反选 1 条），**接受** | 应收 5 / 实跑 5，失败那条如实跑出，拒绝（退出码 1、记录里有失败）；`environment.sanitised` 记下去掉的原值 |
| 3 | 唯一的反泄漏用例标成跳过 | 2 过 1 跳过，**接受** | 拒绝：`必测项里有 1 个没有实际通过：['tests/test_anti_leakage.py::test_no_future_leak']`；`skipped_reasons` 带原因 |
| 附 | conftest 在收集阶段悄悄反选 `test_bad` | 应收 4 / 实跑 4 全过，**接受** | 拒绝：`应收测试清单没有采到：ValueError: 收集阶段有 1 个应收 ID 被反选或删掉（conftest / 插件在收集钩子里改动了清单）：['tests/test_business.py::test_bad']` |

- pytest 子进程的环境一律去掉 `PYTEST_ADDOPTS` / `PYTEST_PLUGINS` / `PYTEST_DISABLE_PLUGIN_AUTOLOAD`（去掉的原值记进 `sanitised`）；
  生效配置入记录：已安装的 pytest 插件入口点、ini 的 `addopts`、仓库自读的 `PYTEST_*`、决定子进程输出编码的变量（`PYTHONUTF8` / `PYTHONIOENCODING` / `LANG` …）。
- 应收清单只出自一次带标记的可信收集：收集探针 `scripts/gate1_collect.py` 记下反选之前的完整清单（`pytest_itemcollected`）与全部收集钩子
  跑完之后剩下的清单（`trylast` 的 `pytest_collection_modifyitems`）；与 pytest 自己的反选计数（`N/M tests collected (K deselected)`）、
  仓库源码的静态清点（AST：模块级与 `Test*` 类里的 `test_*`、装饰器 / `pytestmark` 里的 `historical` / `needs_rule_sources`——只看结构，
  不看字面量；真实仓库里就有一个参数化表的字符串写着 `"not historical"`）三方对账。收集异常、应收为空都直接拒绝。
- 必测项 `CRITICAL_FILES`（23 个文件：反泄漏 / 封存、资金、恢复、记录器自身）的每个应收 ID 都必须是 `passed`；消费记录时按各结果的
  ID 清单重算，不相信记录自报的 `critical`。
- 真实仓库上的可信收集：2409 / 53 / 2356（全部 / historical / 应收），静态清点 85 个文件 1,642 个测试函数，必测项 472 个 ID。
- 反例回归：`tests/test_phase22_fix_rework2_gate1.py`（8 条，修前 8 failed：`baseline_067816e_rework2_gate1.xml`）与
  `tests/test_phase22_fix_gate1.py`（v2 的四类反例 + v3 新增 4 条拒绝，共 49 条）；两份合跑 57 passed。
- 顺带：`tests/test_phase15b_mlp_5m.py` 里解码子进程输出的一条用例（`test_grid_export_smoke_and_cli_write_only_under_the_given_output`）
  此前依赖机器上设了 `PYTHONUTF8`：没有这个变量时基线 Gate 档 1 failed（`signature_utf8_baseline_067816e.txt`），改为显式让子进程按 UTF-8 输出。

重建命令（在仓库根目录；`E:\E_workspace\_scratch\p22fix3\` 是本轮的临时脚本目录，不入库）：

```
uv run python E:/E_workspace/_scratch/p22fix3/signature_ab.py baseline_067816e     # A / B 的失败签名（修前代码上跑）
uv run python E:/E_workspace/_scratch/p22fix3/signature_c.py  baseline_067816e     # C 的失败签名
uv run python -m pytest tests/test_phase22_fix_rework2_gate1.py tests/test_phase22_fix_gate1.py -q -n 3 --dist loadgroup
uv run python scripts/compare_phase22.py --record-tests outputs/_gate1/<名字>.json -- -n 3 --dist loadgroup -q -p no:cacheprovider -m "not historical"
```

### 3.2 批 2 · 阻断项 D / E（提交 `43a634d`，基线 `adfd73f`）

#### D · 每一个带日收益序列的成本档都重算展示指标

**失败条件**（`signature_d_baseline_adfd73f*.txt`，13 条测试在修前失败）：

```
FAILED tests/test_phase22_compare.py::test_report_refuses_missing_tampered_or_unregistered_inputs[fake_sharpe_registered_tier]
E       Failed: DID NOT RAISE ValueError      ← 正式参照 p13a_base 的 0.1000% 档净夏普被改成 9.9，整份报告照常生成
FAILED tests/test_phase22_compare.py::test_report_refuses_missing_tampered_or_unregistered_inputs[missing_metric_run_tier]
E       Failed: DID NOT RAISE ValueError      ← 入库运行 p20_t2_db06 的 maker 档缺 calmar，整份报告照常生成
```

修前 `verify_series_metrics` 只核基准档，且「登记里没有的指标就跳过」。

**修后**：

```
fake_sharpe：p13a_base 的 g2 组 0.1000% 档 入库的 sharpe 9.9 与日收益重算的 0.9… 对不上
fake_sharpe：p20_t2_db06 的 g1 组 maker 档 没有登记必需的指标 ['calmar']（带日收益序列的档必须登记 ['ann_return', 'ann_vol', 'sharpe',
    'sortino', 'max_drawdown', 'calmar', 'win_rate', 'total_return']）
```

- `REQUIRED_METRICS = RECOMPUTED + total_return`（入库汇总的结构）；`REPLAY_REQUIRED`（Phase 19 P0 重放的紧凑结构：sharpe / total_return /
  ann_return / ann_vol / max_drawdown）。键不在或 `null` 即拒绝。
- `check_inputs`：连续数量格五档、C 的一条账本五档、受限格只有基准档，逐档重算；入库运行与正式参照走同一个 `check_run_series`；
  登记了成本档却没有日收益序列的先拒绝（`require_series`）。`input_trust.series_verified` 如实计数并带 `required_metrics`。
- 真实入库数据（只读）：格 322 条（9 个连续数量格 × 15 + 2 个 C 格 × 5 + 55 个受限格 × 3 + 12 个 C 受限格 × 1）+ 入库运行 75 条 + 正式参照
  15 条 + P0 重放 6 条 = 418 条，逐档重算与入库登记逐项相同（容差 1e-9，实测 0）；修前只核基准档 268 条。`check_inputs` 在真实数据上 8.1 秒。
- 合成树的夹具 `_normalise_daily` 相应改成每一档有自己的序列（在基准档序列上平移，净夏普调到该档原登记的值），登记指标由该序列重算。
- 反例回归：参数化的小成本档样本（8 个必需指标 × 2 个非基准档，改错 / 缺失各自拒绝）+ `check_inputs` 的内存接线核对（格与入库运行
  6 种改法，不重建报告）+ 两条整报告重建的 REFUSALS；`tests/test_phase22_compare.py` 89 passed, 1 skipped。

#### E · 来源核验的读取口径：「读了字节没有解析」≠「没有打开」

**失败条件**（`signature_e.py baseline_adfd73f`，把 `Path.open` 换成带记账的原样转发，看 `rule_source_verdict` 实际打开了谁）：

```
summary_plus_one_byte: status blocked_source        ← 汇总加长一个字节：大小已经对不上
     Path.open calls: {config_snapshot.yaml: ['r', 'rb'], summary.json: ['rb'], daily_nav.csv: ['rb']}   ← 两件内容文件整个读了进来
     verdict says   : blocked_source：… 的文件身份与登记不符（summary.json 的大小或 SHA-256 不同，或文件不在）：打开之前拒绝
summary_same_size_bit_flip: status blocked_source   ← 同长改写一个比特
     Path.open calls: {… summary.json: ['rb'], daily_nav.csv: ['rb']}
```

修前既有用例的说明写「改写的汇总与净值一个字节都不读」，但它只把解析器换成必失败，看不出文件被打开过。

**修后**：

```
unregistered / summary_plus_one_byte / nav_missing:
     Path.open calls: {config_snapshot.yaml: ['r']}            ← 两件内容文件没有打开
     verdict says   : blocked_source：… 的文件大小与登记不符（summary.json 的大小不同，或文件不在）：没有打开任何文件，更没有解析
summary_same_size_bit_flip:
     Path.open calls: {config_snapshot.yaml: ['r', 'rb'], summary.json: ['rb'], daily_nav.csv: ['rb']}
     verdict says   : blocked_source：… 的文件身份与登记不符（summary.json 的 SHA-256 不同——大小相符，所以读了字节算摘要，没有解析内容）：解析之前拒绝
```

- 身份核对先比大小（`file_size`：`stat`，不读内容）；大小都相符才读字节算 SHA-256（`file_identity` 改为分块读，单次最多 1 MiB）。
- 判词新增 `reads`（`parsed` / `bytes` / `stat` / 没碰）与 `blocked_because`（`unregistered` / `identity_size` / `identity_digest`）；
  `T3_UNAVAILABLE_LABELS["blocked_source"]` 把两种情形分开写。本机真实检出走的是 `sealed` 那一支（登记右端 2026-11-30），判词原文未变，
  已入库报告不受影响。
- 反例回归：`tests/test_phase22_fix_rework2_sources.py`（8 条，修前 8 failed：`signature_e_baseline_adfd73f.txt`）。
- 后续建议（本轮不做）：可信的开发窗专用来源放到单独的、不会被覆盖的位置，届时按位置 + 身份登记，连这一步哈希都可以免掉。
- T3 相关的判定照旧暂停；没有从真实跨窗材料现切数据。

重建命令：

```
uv run python -m pytest "tests/test_phase22_compare.py::test_report_refuses_missing_tampered_or_unregistered_inputs" -k "fake_sharpe_registered_tier or missing_metric_run_tier" -q -n 3 --dist loadgroup
uv run python E:/E_workspace/_scratch/p22fix3/signature_e.py <标签>      # 需 PYTHONPATH=tests
uv run python -m pytest tests/test_phase22_fix_rework2_sources.py -q
```

**同一提交里的测试维护**：`tests/test_phase17_compare.py` 原先断言 `compare_p9.py` 的行数 ≤ 6367（阶段十七抽出公共底座后的预算 + 返工 05 的
40 行额度）。E 的加固只能住在 `compare_p9`（全仓库唯一允许出现纯规则入库 / 本地明细路径的例外模块），行数 6359 → 6395，一超就得改常数。
改为按对象同一性逐个核对（`ec.__all__` 的 40 个名字经 `compare_p9` 取到的是同一个对象），行数只打印维护提示。

### 3.3 批 3 · 测试精简（提交 `92e6729`、`e96405a`、`879d9a0`、`2361867`，基线 `43a634d`）

**起点画像**（基线 `067816e`，空闲机器；采样脚本、命令与精简后的同口径数字见第 5 节）：

```
日常档 1703 条：worker 秒 准备 23.3 / 执行 179 ~ 192 / 清理 0.03；最慢 10 条合计 60.8 秒
                非 slow 用例里单条 ≥ 0.5 秒的 67 条合计 131.5 秒（占执行时间 206.0 秒的 63.8%）
Gate 1 档 2329 条：worker 秒 准备 526.0 / 执行 2798.1 / 清理 3.6；墙钟 1350.83 秒
                gpu 分组（按文件登记的 21 个文件、703 条）在单 worker 上实测 1296.5 秒 = 关键路径；另两个 worker 各约 1014 秒
                临时盘峰值 7.0 GB；整卡显存峰值 4796 MB
```

两项实测实验都是先量、量到数再定去留；用例 ID、断言与档位的逐条映射见第 4 节。

#### 实验 1 · 单格 / 单场的错误不必重建整份报告（采纳）

- **做法**：`tests/test_phase22_compare.py` 的拒单表 `REFUSALS`（58 种篡改）此前每一种都建一份硬链接覆盖层、再把整份阶段二十二报告重建
  一遍（约 5 秒一种）。现在按「错误在哪一道被拒绝」分五类（`REFUSALS` 每一项的第一个元素）：`cell` 29 种直接交给 `_check_cell`
  （改过的格汇总在内存里改）；`snapshot` 3 种同上（配置快照文档在内存里改，拦截 `_yaml`）；`run` 7 种交给 `check_run_series`；
  `inputs` 13 种交给 `check_inputs`（全部输入放在一起才看得出的错误：恒等式总额、跨场声明、窗口、运行快照、同一情景两格）；
  `wiring` 6 种（缺格 / 多格、矩阵文件、本地明细、P0-A、正式参照的非基准档）只能走整条链路，照旧建覆盖层重建。
- **接线由谁守住**：新增 `test_the_report_builder_hands_every_loaded_input_to_its_content_check`——把 `check_inputs` / `_check_cell` /
  `check_run_series` / `cell_markers` 包一层计数，断言整份报告只调一次 `check_inputs`，78 个格、入库运行与正式参照逐个交出去的正是
  `load_cells` / `_summary` 从盘上读出来的那些对象本身，`cell_markers` 只算一次。
- **顺带去掉的重复**：`build_p22_report` 与 `check_inputs` 原先各算一遍 `cell_markers`（逐格核对落盘标记），现在只算一次、经参数透传
  （`load_cells(root, *, markers=None)`、`check_inputs(..., *, markers=None)`）。
- **实测**：该文件单独跑（`-n 3`）195.71 秒（`43a634d`）→ 67.70 秒（内存拒单生效、尚未做重夹具归组时）；Gate 1 档里的同口径数字见第 5 节。
- **取舍**：没有把 58 种并成一个循环（失败要能独立定位）；6 种 `wiring` 没有降级成内存核对（落盘状态、以及只在整份报告装配里才做的
  核对，只有走整条链路才算验过）。

#### 实验 2 · 日常档的重建型夹具缩小（采纳）

- 三条重建用例（`test_a_rebuild_that_fails_halfway_keeps_the_previous_version_readable` / `test_a_successful_rebuild_swaps_the_whole_directory` /
  `test_a_rebuild_with_the_wrong_file_count_gives_up_the_swap`）断言的是「整目录切换 / 半途失败保留上一版 / 文件数不对就放弃」，与计划大小
  无关；此前每条都把官方计划的 346 个 Coinbase 单元逐个下载落盘（各 7 ~ 8 秒）。新的 `_coinbase_world` 用 60 天 = 10 个分页单元
  （2 个标的 × 5 页），断言一字未改；三条合计 23.7 秒 → 1.3 秒（与第 5 节同一份测量）。
- 计划大小有关系的用例（`--check-raw` 的计划 / 状态库 / 清单三方核对）仍然用官方计划 346 个单元——其中
  `test_b_check_raw_never_calls_a_plan_with_unresolved_failures_healthy` 是批 1 新增的，日常档里约 5 秒，没有缩小。

#### 重的模块级夹具只建一遍

- 模块级夹具是每个 worker 各建一份的：一个测试文件里的用例分给几个 worker，夹具就被建几遍。`tests/conftest.py` 的 `HEAVY_MODULES`
  （文件名 → 分组名，17 个文件，括号里是实测的单遍秒数）把这类文件里**用到模块级夹具**的用例归入同一个 xdist 分组；没用到的不受影响；
  gpu 分组的用例也用到同一个模块级夹具时，其余用例跟着进 gpu 分组（否则夹具还是在两个 worker 上各建一遍）；每个用例只带一个分组标记。
- **怎么查出来的**：第一次在 `92e6729` / `e96405a` 上计时，Gate 1 档 1253.45 秒（基线 1350.83 秒），但 `--durations=0` 的 setup 段里
  `test_phase13a2_precision_upgrade` 的 `smokes` 出现两次（34 + 37 秒；基线那次只有一次）——逐用例迁出 gpu 分组之后，这个文件里留在 gpu 分组的
  用例与其余用例落在了两个 worker 上。顺着查下去，本来就在重复的还有 `test_phase12b_blind_and_risk` 的 `blind_smoke`（88 + 89 秒）、
  `test_phase13b_paper_runner`、`test_phase18_compare`、`test_phase7_rp`、`test_phase20_compare`、`test_phase8_audit_micro`、
  `test_phase6_tri_pillar`；一次 Gate 1 档里重复的建树合计约 207 个 worker 秒。原先只登记了 `landed_p22` 一个夹具（`e96405a` 及之前）。
- 真实收集（Gate 1 范围）：202 个用例因重的模块级夹具归组，其中 5 个跟着 gpu 分组走；`tests/test_phase22_fix_harness.py` 核对登记的文件里
  确有模块级夹具（AST），以及归组 / 不归组 / 跟着 gpu 分组走三种情形。

#### gpu 分组：先体检，再按用例登记

- **体检**（诊断开关 `PYTEST_CUDA_USE_LOG`，每条用例结束时记一行：它所在的文件是否在 gpu 分组里、从上一条用例结束到这一条结束之间
  ——含这条用例的夹具准备——CUDA 分配器成交了几次分配、起过几个子进程、是不是这段里本进程第一次初始化了 CUDA）：把原先登记的 21 个
  文件在单 worker 上跑一遍（703 passed, 45 skipped，1312.81 秒；`cuda_use2.jsonl` + `junit_gpu_chain_audit2.xml`，汇总
  `cuda_use2_summary.txt`）。第一轮只数用例调用阶段的分配（52 条），模块级夹具里与子进程里的显卡使用都看不见，所以改成区间归属重跑。
- **结果**：真的碰显卡或起过子进程的只有 **73 条、570.0 秒**（53 条在本进程里成交过分配或首次初始化 CUDA；20 条只起子进程）；其余
  **630 条、726.5 秒**从不分配，是纯配置 / 数组 / 路径 / 文本类。`test_phase12a_quad_and_tcn.py`（39 条）、`test_phase18_exposure_audit.py`
  （11 条）、`test_phase16_cost_aware.py`（16 条）三个文件整份不碰显卡。逐文件数字见 4.2。
- **迁移**：`tests/conftest.py` 的登记册从按文件的 `GPU_TEST_FILES`（21 个）改成按测试函数的 `CUDA_TESTS`（18 个文件 54 个函数，
  `GPU_TEST_FILES` 由它导出），收集到 **77 条**用例留在分组里（73 条 + 同一函数另外 4 条不碰显卡的参数化用例，合计约 7.9 秒）。
  只起子进程的 20 条一律留在分组里：子进程里的显卡使用，本进程的分配器计数器看不到，保守处理。
- **守卫加强**：原先只在「分组之外第一次初始化 CUDA」时报错（每个 worker 只能抓到第一条）；现在逐用例比对分配器计数——分组之外的
  用例在它的区间里成交过分配、或本进程第一次初始化了 CUDA，收尾报错并点名用例
  （`用例在 gpu 分组之外用了显卡：把 <文件>::<函数> 登记进 tests/conftest.py 的 CUDA_TESTS`）。收集期的初始化不算在第一条用例头上。
- **预期与实测**：迁出本身不直接缩短墙钟——gpu 链从约 1296 秒降到约 706 秒（82 条：77 条登记 + 5 条跟着共用夹具进来的）之后，关键路径变成
  「总工作量 ÷ 3 个 worker」；实测见第 5 节。

#### 弱断言清理

- `tests/test_phase22_fix_boundary.py::test_test_first_hour_never_reaches_validation_loss_or_early_stopping` 里模型比对的一行此前是
  `assert np.array_equal(…) and (model_a is None or model_b is None or True)`，后半恒真。改成：树模型（`TREE`）两个世界逐特征的 gain 占比
  逐值相同、torch 模型（`NET`）两边都不回传模型；两个参数化用例在真实环境里各自成立（整份文件 14 passed）。
- `tests/test_phase17_compare.py` 的行数锁改维护提示（已随批 2 提交，见 3.2 末）。

#### 批 3 的计时里查出来、批 3 自己修掉的一处浪费（`e96405a`）

- 第一次在 `92e6729` 上计时，日常档冷启动 130.70 秒、比基线的 114.59 秒还慢；`--durations=0` 指向批 1 新增的
  `tests/test_phase22_fix_rework2_gate1.py::test_c_the_critical_files_exist_and_start_with_the_anti_leakage_suite`：它在循环里对 23 个必测文件
  各做一遍全仓 AST 清点（每遍约 2.5 秒），一条用例 59.88 秒，且落在日常档的关键路径上。改为清点一次再逐个核对，断言不变
  （`after_92e6729_aborted/daily_1.log` 是修前的证据；那一次计时的其余数字作废、没有采用）。

#### Linux 上查出来的一条环境依赖（`2361867`；批 1 的一条用例）

- 收工前在 Linux（WSL2 Ubuntu-26.04，没有 torch）上跑本轮触及的测试文件，串行与并行各失败 1 条：
  `tests/test_phase22_fix_rework2_gate1.py::test_c_the_effective_configuration_is_recorded_from_the_environment_and_the_installed_plugins`——
  它把 `anyio` 写死在「记录里应当出现的已安装插件」里，而 `anyio` 只是 Windows 这套环境里由别的依赖带进来的。改为独立地从各个发行版的元数据里
  再数一遍 `pytest11` 入口点、与记录逐个相同，只保留 pytest-xdist（开发依赖，哪种环境都装着）。修后 Windows 该文件 8 passed，Linux 串行与并行全过
  （数字见第 6 节末）。
- 因为改了测试文件，`879d9a0` 上的正式 Gate 记录作废（证据留作 `gate_record_879d9a0.json`），在 `2361867` 上重做了一份，并据此重新生成阶段二十二
  横向对比。**教训与上一轮相同：代码定稿之前不要做正式记录**——这次是 Linux 这一层没有在提交前跑。

#### 收工时的正式记录与全量

- **正式 Gate 记录**：`scripts/compare_phase22.py --record-tests outputs/_gate1/p22fix_rework2.json -- -n 3 --dist loadgroup -q -p no:cacheprovider -m "not historical"`
  在候选提交 `2361867`（干净检出）上无窗口实际跑出（`gate_record_final.out`）：官方范围，应收 2379 个测试全部完成——2379 passed、0 failed、0 error、
  0 skipped；应收清单出自一次带标记的可信收集，与 pytest 自己的反选计数和仓库源码的静态清点对账一致；必测项 474 个 ID 全部实际通过；Ruff 恰好只有
  锁定目录既有的 6 条 B905。03:21:46 ~ 03:41:17（19 分 31 秒，含可信收集与 Ruff）。阶段二十二横向对比据此重新生成（`23f1a46`）。
  `879d9a0` 上的那一份记录（`gate_record_879d9a0.json`）因随后改了一条测试而作废，只留作证据。
- **全量档**：在最终代码树 `23f1a46`（= `2361867` + 重新生成的对比报告）上无窗口跑一遍（`full_final.out`、`full_final.xml`，03:46:03 ~ 04:05:50）：**2379 passed, 53 skipped，1185.55 秒（19 分 45 秒）**。53 个 skipped 都是依赖纯规则参照的 `historical` 复现用例（T3 产物登记到 `2026-11-30`、越出开发窗，按封存红线不读取），不计入 passed；本机没有合规的 T3 开发窗产物，这一层在本机无法验证。
- **3.1 的 C 里「两份 Gate 用例合跑 57 passed」**：收工时在 `23f1a46` 上重跑 `tests/test_phase22_fix_rework2_gate1.py` + `tests/test_phase22_fix_gate1.py`（`-n 3 --dist loadgroup`）：57 passed，14.26 秒（`after_c_gate_files_final.txt`；`after_c_gate_files.txt` 是批 1 当时那一遍，其中静态清点的用例还没修好）。
- Linux 子集的最终数字见第 6 节末。

#### 没有采纳的做法

- 按参数化 ID 登记 gpu 分组：只比按函数登记多迁出 4 条、7.9 秒，登记册却会随参数 ID 的改动失效。
- 给慢用例补 `slow` 标记：日常档里单条 ≥ 0.5 秒的用例清单见第 7 节，档位怎么划留研发团队裁定；本轮只修了自己引入的那一条
  （见上面「批 3 的计时里查出来、批 3 自己修掉的一处浪费」）。
- 多加 `historical`、放宽容差、吞异常、把多条失败并成一个循环：任务书明令禁止，没有做。

重建命令（仓库根目录；体检脚本在 `E:\E_workspace\_scratch\p22fix3\`，不入库）：

```
uv run pytest tests/test_phase22_compare.py -q -n 3 --dist loadgroup
uv run pytest tests/test_phase22_fix_batch2.py tests/test_phase22_fix_harness.py tests/test_phase22_fix_boundary.py -q
# gpu 分组体检：原先按文件登记的 21 个文件在单 worker 上跑一遍（文件清单在 scratch 的 launch_gpu_audit2.ps1 里；无窗口、一次性计划任务），读汇总
$env:PYTEST_CUDA_USE_LOG = "outputs/_p22fix_records/round3/cuda_use2.jsonl"
uv run pytest <21 个 tests/test_*.py> -q -n 1 --dist loadgroup --durations=0 --junitxml=outputs/_p22fix_records/round3/junit_gpu_chain_audit2.xml
uv run python E:/E_workspace/_scratch/p22fix3/cuda_audit_summary.py outputs/_p22fix_records/round3/cuda_use2.jsonl outputs/_p22fix_records/round3/junit_gpu_chain_audit2.xml
# 登记册与真实收集的对账（分组里的用例数、体检认定的 73 条是否都在分组里）
uv run pytest --collect-only -q -p no:cacheprovider -m "not historical" > <清单>
uv run python E:/E_workspace/_scratch/p22fix3/check_registry.py . <清单> outputs/_p22fix_records/round3/cuda_use2.jsonl outputs/_p22fix_records/round3/junit_gpu_chain_audit2.xml
```

## 4. 逐测试 ID 的迁移表

原则：本轮**没有改动任何一条用例的档位**（`slow` / `historical` / `needs_rule_sources` 标记一个没加没删）；没有删掉或合并任何一条用例；
被改动的用例 ID 只有 4.3 列出的那几条。唯一改名的一条见 4.3。

### 4.1 阶段二十二对比的拒单用例

`tests/test_phase22_compare.py::test_report_refuses_missing_tampered_or_unregistered_inputs` 是同一个参数化函数，58 个参数名一个没变、一个没合并；
每一条都断言 `pytest.raises(<应当抛出的异常>, match=<报错片段>)`，异常类型与片段逐条列在下面（由 `REFUSALS` 表直接渲染，`refusal_table.py` 里
每个参数名都有一行手写的「保护什么」，缺一行脚本就拒绝输出）。档位全部是 `slow`（Gate 1 档与全量档），精简前后不变。
变的是「送到哪」：精简前 58 条一律建硬链接覆盖层 + 重建整份报告；现在只有 6 条 `wiring` 还走这条路，其余 52 条把同一种篡改直接交给它该被
拒绝的那一道（内存里改，不建覆盖层）。两条路靠 `test_the_report_builder_hands_every_loaded_input_to_its_content_check` 连起来（4.3）。

| 类 | 参数名（测试 ID = `tests/test_phase22_compare.py::test_report_refuses_missing_tampered_or_unregistered_inputs[参数名]`） | 保护什么 | 断言（应当抛出 / 报错里必须出现的片段） | 现在送到哪 |
| :--- | :--- | :--- | :--- | :--- |
| `cell` | `a_switch` | A 格不该带路径开关 | `ValueError` / `不该带路径开关` | _check_cell（格汇总在内存里改） |
| `cell` | `capital` | 资金档被改写 | `ValueError` / `资金档` | _check_cell（格汇总在内存里改） |
| `cell` | `d_switch` | D 路径的路径开关被拿掉 | `ValueError` / `路径开关` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_compound` | 日收益改过、复利总收益对不上 | `ValueError` / `复利总收益` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_disorder` | 日收益序列的日期乱序 | `ValueError` / `乱序` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_duplicate` | 日收益序列里出现重复日期 | `ValueError` / `重复日期` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_gap` | 日收益序列缺一天 | `ValueError` / `天数` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_inf` | 非基准档的日收益里出现 Inf | `ValueError` / `NaN / Inf` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_nan` | 日收益里出现 NaN | `ValueError` / `NaN / Inf` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_sealed_end` | 日收益序列的末日记到封存起点之后 | `ValueError` / `越过封存起点` | _check_cell（格汇总在内存里改） |
| `cell` | `daily_short` | 日收益序列的天数不足 | `ValueError` / `天数` | _check_cell（格汇总在内存里改） |
| `cell` | `drop_group_cell` | 集成组与登记矩阵不符（少一组） | `ValueError` / `drop_group` | _check_cell（格汇总在内存里改） |
| `cell` | `fake_sharpe_cell` | 格的登记指标与日收益重算对不上 | `ValueError` / `fake_sharpe` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_differs` | 收益率不变核对的差值 | `ValueError` / `收益率变了` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_inf` | 账务恒等式误差不是有限数（-Inf） | `ValueError` / `不是有限数` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_missing` | 没有登记账务恒等式误差 | `ValueError` / `没有登记账务恒等式误差` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_nan` | 账务恒等式误差不是有限数（NaN） | `ValueError` / `不是有限数` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_negative` | 账务恒等式误差为负 | `ValueError` / `为负` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_null` | 账务恒等式误差登记成 null | `ValueError` / `没有登记账务恒等式误差` | _check_cell（格汇总在内存里改） |
| `cell` | `identity_string` | 账务恒等式误差不是数 | `ValueError` / `不是数` | _check_cell（格汇总在内存里改） |
| `cell` | `nine_fingerprint` | 九种子集成的输入指纹 | `ValueError` / `输入指纹` | _check_cell（格汇总在内存里改） |
| `cell` | `nine_markers` | 九种子集成的标记数 | `ValueError` / `输入指纹` | _check_cell（格汇总在内存里改） |
| `cell` | `p0_switch` | 统一 P0 执行基线四开关 | `ValueError` / `统一 P0` | _check_cell（格汇总在内存里改） |
| `cell` | `path_switch` | B 路径的路径开关被改写 | `ValueError` / `路径开关` | _check_cell（格汇总在内存里改） |
| `cell` | `risk_budget` | 账户级风险预算被改写 | `ValueError` / `风险预算` | _check_cell（格汇总在内存里改） |
| `cell` | `tier` | 执行档（开仓门槛）被改写 | `ValueError` / `执行档` | _check_cell（格汇总在内存里改） |
| `cell` | `trailing_zero_cell` | 日收益与日期不是一对一（多补一个 0） | `ValueError` / `trailing_zero` | _check_cell（格汇总在内存里改） |
| `cell` | `weak_filter` | 弱信号滤网被改写 | `ValueError` / `弱信号滤网` | _check_cell（格汇总在内存里改） |
| `cell` | `window` | 格的计分窗越过开发窗右端 | `ValueError` / `窗口` | _check_cell（格汇总在内存里改） |
| `snapshot` | `snapshot_calendar` | 配置快照里的折日历 | `ValueError` / `折日历` | _check_cell（配置快照在内存里改） |
| `snapshot` | `snapshot_capital` | 配置快照里的格定义与汇总不符 | `ValueError` / `快照格定义` | _check_cell（配置快照在内存里改） |
| `snapshot` | `snapshot_sealed` | 配置快照里的封存起点被挪后 | `ValueError` / `封存起点` | _check_cell（配置快照在内存里改） |
| `run` | `cost_tier_run` | 入库运行的成本档与登记不符 | `ValueError` / `成本档` | `check_run_series`（运行汇总在内存里改） |
| `run` | `drop_group_run` | 入库运行的集成组与登记矩阵不符 | `ValueError` / `drop_group` | `check_run_series`（运行汇总在内存里改） |
| `run` | `fake_sharpe_run` | 入库运行非基准档的登记指标与重算对不上 | `ValueError` / `fake_sharpe` | `check_run_series`（运行汇总在内存里改） |
| `run` | `missing_metric_run_tier` | 入库运行的非基准档缺必需指标 | `ValueError` / `没有登记必需的指标.*calmar` | `check_run_series`（运行汇总在内存里改） |
| `run` | `r1_daily_sealed_end` | 入库运行的日收益序列越过封存起点 | `ValueError` / `越过封存起点` | `check_run_series`（运行汇总在内存里改） |
| `run` | `r1_identity` | 入库运行的账务恒等式误差越过门槛 | `ValueError` / `恒等式` | `check_run_series`（运行汇总在内存里改） |
| `run` | `r1_identity_missing` | 入库运行没有登记账务恒等式误差 | `ValueError` / `没有登记账务恒等式误差` | `check_run_series`（运行汇总在内存里改） |
| `inputs` | `identity_error` | 全部格的账务恒等式误差总额越过门槛 | `ValueError` / `恒等式` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `landed_calendar` | 入库运行配置快照里的折日历被拿掉 | `ValueError` / `折日历` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_calendar` | R1 配置快照里的折日历 | `ValueError` / `折日历` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_declared` | R1 的六时点交易项声明被改 | `ValueError` / `六时点交易项训练` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_reuse` | R1 声称复用了预测 | `ValueError` / `预测复用` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_sealed` | R1 的面板右端越过封存起点 | `ValueError` / `封存起点` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_selection` | R1 缺选轮登记 | `ValueError` / `选轮登记` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_snapshot` | R2 的配置快照里并行选轮被关 | `ValueError` / `并行选轮` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `r1_window` | R1 的样本外窗口越过开发窗 | `ValueError` / `窗口` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `reused_alt` | R2 没有声明复用并行选轮预测 | `ValueError` / `--reuse-alt` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `reused_dir` | R2 的复用来源目录被改 | `ValueError` / `并行选轮预测` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `sha` | 同一对象各路径的预测指纹不一致 | `ValueError` / `指纹或来源不一致` | `check_inputs`（全部输入在内存里改） |
| `inputs` | `twin_returns` | 同一情景的两格日收益不逐位相同 | `ValueError` / `同一情景` | `check_inputs`（全部输入在内存里改） |
| `wiring` | `details` | 本地成交明细的名义之和与汇总对不上 | `ValueError` / `成交名义之和` | 同左（不变） |
| `wiring` | `extra_cell` | 落盘状态：多出一个没登记的格 | `FileNotFoundError` / `多` | 同左（不变） |
| `wiring` | `fake_sharpe_registered_tier` | 正式参照的非基准档登记指标被改 | `ValueError` / `fake_sharpe.*0.1000% 档` | 同左（不变） |
| `wiring` | `matrix` | 格清单文件被改 | `ValueError` / `格清单` | 同左（不变） |
| `wiring` | `missing_cell` | 落盘状态：登记的格缺一个 | `FileNotFoundError` / `缺` | 同左（不变） |
| `wiring` | `p0a` | P0-A 汇总文件缺失 | `FileNotFoundError` / `P0-A` | 同左（不变） |

逐类计数：`cell` 29、`snapshot` 3、`run` 7、`inputs` 13、`wiring` 6。Gate 1 档里的实测（junit 时间）：这 58 条 293.4 秒 → 51.8 秒，其中 `wiring`
35.2 秒 → 38.3 秒（机器此刻比基线时慢约一成，见第 5 节）。

### 4.2 gpu 分组：逐文件迁移（档位全部不变，变的只是「归不归 gpu 分组」）

体检数字取自 `cuda_use2_summary.txt`（单 worker、区间归属、含夹具准备与子进程计数）；「现在在分组里」= 登记的测试函数收集到的用例数。

| 文件 | 体检用例数 | 碰显卡 / 起子进程（秒） | 不碰显卡（秒） | 精简前 | 现在在分组里（登记的函数数） |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `test_phase4_meta_ai.py` | 58 | 4（18.2） | 54（9.1） | 全部 | 4（3） |
| `test_phase9_indep_ai.py` | 77 | 4（20.4） | 73（34.7） | 全部 | 6（2） |
| `test_phase10_ai_r15.py` | 83 | 1（3.5） | 82（78.5） | 全部 | 1（1） |
| `test_phase11_dual_audit.py` | 55 | 6（57.6） | 49（109.9） | 全部 | 6（4） |
| `test_phase12a_quad_and_tcn.py` | 39 | 0（0） | 39（66.7） | 全部 | 0（整份迁出） |
| `test_phase13a_ai_upgrade.py` | 71 | 2（3.2） | 69（120.9） | 全部 | 2（2） |
| `test_phase13a2_precision_upgrade.py` | 39 | 1（2.0） | 38（57.9） | 全部 | 1（1） |
| `test_phase14_g2.py` | 24 | 2（29.2） | 22（39.0） | 全部 | 2（2） |
| `test_phase15b_mlp_5m.py` | 45 | 14（194.4） | 31（120.0） | 全部 | 14（9） |
| `test_phase16_cost_aware.py` | 16 | 0（0） | 16（6.8） | 全部 | 0（整份迁出） |
| `test_phase16_cost_training.py` | 20 | 5（2.2） | 15（2.7） | 全部 | 5（5） |
| `test_phase17_eng_fix.py` | 27 | 1（0.8） | 26（8.2） | 全部 | 1（1） |
| `test_phase18_exposure_audit.py` | 11 | 0（0） | 11（18.2） | 全部 | 0（整份迁出） |
| `test_phase18_order_review.py` | 33 | 3（15.6） | 30（5.2） | 全部 | 3（3） |
| `test_phase18_train_schedule.py` | 11 | 5（35.0） | 6（2.2） | 全部 | 5（3） |
| `test_phase19_p0.py` | 12 | 1（1.0） | 11（1.8） | 全部 | 1（1） |
| `test_phase19_p1b.py` | 15 | 7（19.7） | 8（1.2） | 全部 | 7（4） |
| `test_phase20_c2_turnover.py` | 13 | 4（28.1） | 9（2.2） | 全部 | 4（4） |
| `test_phase21_grad_balance.py` | 15 | 6（79.9） | 9（32.9） | 全部 | 6（4） |
| `test_phase22_fix_boundary.py` | 14 | 4（5.4） | 10（7.2） | 全部 | 6（2） |
| `test_phase22_training.py` | 25 | 3（54.0） | 22（1.1） | 全部 | 3（3） |
| 合计 | 703 | 73（570.0） | 630（726.5） | 703 | 77（18 个文件 54 个函数） |

- 「现在在分组里」比体检认定的 73 条多 4 条，是同一函数里不碰显卡的参数化用例（`test_phase9_indep_ai.py::test_the_other_five_models_smoke_run_end_to_end`
  的 2 条、`test_phase22_fix_boundary.py::test_test_first_hour_never_reaches_validation_loss_or_early_stopping` 的 2 条，合计 7.9 秒）：登记粒度是
  测试函数，同进同出。
- 只起子进程、本进程不碰显卡的 20 条（约 125 秒）全部留在分组里；`tests/test_phase22_fix_harness.py::test_registered_cuda_tests_exist_and_only_they_join_the_group`
  核对登记册里的（文件, 函数）真实存在、分组只认登记的用例。

### 4.3 其余受影响的测试 ID

| 测试 ID | 改了什么 | 保护什么 / 断言 | 档位 |
| :--- | :--- | :--- | :--- |
| `tests/test_phase22_fix_batch2.py::test_a_rebuild_that_fails_halfway_keeps_the_previous_version_readable` | 夹具从官方计划 346 个单元缩到 10 个 | 重建半途失败时上一版仍可读；断言未改 | 日常 / Gate 1 / 全量（未改） |
| `tests/test_phase22_fix_batch2.py::test_a_successful_rebuild_swaps_the_whole_directory` | 同上 | 重建成功后整目录切换；断言未改 | 同上 |
| `tests/test_phase22_fix_batch2.py::test_a_rebuild_with_the_wrong_file_count_gives_up_the_swap` | 同上 | 文件数不对就放弃切换；断言未改 | 同上 |
| `tests/test_phase22_fix_boundary.py::test_test_first_hour_never_reaches_validation_loss_or_early_stopping[TREE]` | 去掉恒真子句，改为两个世界逐特征的 gain 占比逐值相同 | 严格边界切分下测试首小时不进入验证损失 / 早停；断言变强 | 未改 |
| `tests/test_phase22_fix_boundary.py::test_test_first_hour_never_reaches_validation_loss_or_early_stopping[NET]` | 去掉恒真子句，改为两边都不回传模型（预测逐位相同照旧断言） | 同上；断言变强 | 未改 |
| `tests/test_phase22_fix_harness.py::test_registered_cuda_tests_exist_and_only_they_join_the_group` | 由 `test_every_registered_gpu_file_exists_and_only_they_join_the_group` 改写（本轮唯一改名的用例） | 登记册里的用例真实存在；只有登记的用例进 gpu 分组 | 日常 / Gate 1 / 全量（未改） |
| `tests/test_phase22_fix_harness.py::test_a_test_outside_the_group_that_uses_the_gpu_fails_and_names_itself` | 新增 | 守卫本身：分配 / 首次初始化 / 区间归属 / 报错后复位 / 首条用例 | 日常 / Gate 1 / 全量 |
| `tests/test_phase22_fix_harness.py::test_tests_sharing_a_heavy_module_fixture_join_one_group_and_the_registry_names_real_module_fixtures` | 新增 | 重模块夹具归组；登记的是真实的模块级夹具 | 日常 / Gate 1 / 全量 |
| `tests/test_phase22_fix_rework2_gate1.py::test_c_the_critical_files_exist_and_start_with_the_anti_leakage_suite` | 全仓静态清点从 23 次改成 1 次 | 必测项文件存在且含测试函数；断言未改 | 日常 / Gate 1 / 全量（未改） |
| `tests/test_phase22_compare.py::test_the_report_builder_hands_every_loaded_input_to_its_content_check` | 新增（实验 1 的接线保证） | 整份报告把每个读出来的输入交给内容核对 | slow（Gate 1 / 全量） |
| `tests/test_phase22_compare.py::test_a_cost_tier_with_a_daily_series_must_register_and_match_every_required_metric[ann_return … total_return]`（8 个 ID） | 批 2 新增 | D：非基准档的每个必需指标改错 / 缺失各自拒绝 | 日常 / Gate 1 / 全量 |
| `tests/test_phase22_compare.py::test_a_registered_cost_tier_without_a_daily_series_is_refused` | 批 2 新增 | D：登记了成本档却没有日收益序列即拒绝 | 日常 / Gate 1 / 全量 |
| `tests/test_phase22_compare.py::test_check_inputs_recomputes_every_cost_tier_of_cells_and_landed_runs` | 批 2 新增 | D：`check_inputs` 对格与入库运行的每个成本档重算 | slow（Gate 1 / 全量） |

## 5. 测试耗时（同一台机器、同一依赖、同一 worker 数与设备）

### 5.1 方法

- 采样脚本 `time_tier.py`（无窗口：计划任务启动 `pythonw.exe`，任务启动后即注销）：每档先单进程 `--collect-only` 计时 3 次；每次运行执行该档的
  官方命令，再加 `--durations=0 --durations-min=0` 与 JUnit；每 20 秒采样 pytest 最新 basetemp 的大小与 `nvidia-smi` 的整卡显存。口径：
  **收集** = 单进程 `--collect-only` 的墙钟；**准备 / 执行 / 清理** = `--durations=0` 里 setup / call / teardown 的 worker 秒合计（3 个 worker 相加）；
  **临时盘峰值** = basetemp 采样的最大值；**墙钟** = pytest 汇总行里的秒数（不含解释器启动）。
- 三次测量：**基线** `067816e`（2026-12-23 21:50 ~ 22:17，游戏启动之前）；**精简后** `879d9a0`（2026-12-24 02:06 ~ 02:34）；**对照** `067816e`
  （2026-12-24 02:35 起，独立 worktree、同一脚本、同一个 `.venv`；worktree 里没有本地 `outputs/`，日常档是 1698 passed + 5 skipped）。中间两个提交
  `92e6729` / `e96405a` 的采样也留在证据目录（`timing_after_e96405a.json`），对应 3.3 里两处自查出来的问题。
- **优先级口径**：经计划任务启动的 pytest 进程是 **BelowNormal** 优先级（任务计划的缺省值），命令行直接跑是 Normal。只有同一优先级下的数字才可
  互比——本节的表全部出自同一脚本（BelowNormal）。命令行 Normal 优先级下，精简后的日常档是 67 秒左右（02:00 前后两次 67.59 / 67.29 秒），
  不能与表里的数字直接比较。上一轮记录里的「日常档 1549 passed 62 秒 / 1703 passed 58.58 秒」是命令行口径。
- **机器状态不是常量**：对照列说明此刻的机器比 12-23 21:50 慢——同一份基线代码，日常档 87.89 → 100.05 秒（执行段 179.16 → 201.55 个 worker 秒），
  单进程收集 12.9 → 14.9 秒。所以「基线 → 精简后」的原始差值里混着机器快慢，**同一时段的「对照 → 精简后」才是精简本身的净效果**。
  （接通电源、平衡方案、处理器主频 3.2 GHz、Defender 快速扫描 21:36 已结束——慢下来的原因没有查出来，列为缺证。）
- **Gate 1 档没有做同一时段的对照**（把基线代码在精简后测完的同一时段再跑一遍，约 25 分钟，为了当晚收工省掉了）：所以 Gate 1 档只有
  「基线（12-23 21:50）→ 精简后（12-24 02:06）」的原始差值，里面混着机器此刻慢约一成，只能当保守数字读；同一时段的净效果只在日常档上有（5.3）。

### 5.2 数字

| 项 | 基线 `067816e`（12-23 21:50） | 精简后 `879d9a0`（12-24 02:06） | 对照 `067816e`（12-24 02:35 起） |
| :--- | ---: | ---: | ---: |
| 日常档用例 | 1703 passed | 1744 passed | 1698 passed, 5 skipped |
| 日常档收集（3 次，秒） | 21.30 / 12.99 / 12.94 | 15.42 / 15.02 / 15.01 | 39.30 / 14.82 / 14.91 |
| 当晚第一次（「冷启动」，秒） | 114.59 | 108.02 | 100.35（缓存是热的，不算冷） |
| 日常档连续 3 次（秒） | 90.12 / 87.20 / 87.89 | 94.54 / 96.44 / 96.59 | 99.98 / 110.54 / 100.05 |
| 日常档连续 3 次中位数（秒） | **87.89** | **96.44** | **100.05** |
| 日常档准备 / 执行 / 清理（worker 秒，第 4 次） | 22.75 / 179.16 / 0.04 | 26.48 / 193.63 / 0.05 | 25.79 / 201.55 / 0.03 |
| 日常档临时盘峰值 | 105.5 MB | 94.6 MB | 105.4 MB |
| Gate 1 档用例 | 1 failed, 2328 passed | 2379 passed | （没有重跑，见 5.1 末条） |

> **勘误（第三轮独立验收 §7，2026-12-24）**：「精简后」连续 3 次 94.54 / 96.44 / 96.59 秒的中位数是 **96.44 秒**，本文与 AGENTS.md / PROGRESS.md 原先各处写的 96.59 秒是最大值；对同时段对照 100.05 秒的差因此是 **−3.61 秒（−3.6%）**，不是 −3.46 秒（−3.5%）。各处已照 96.44 改正；原始的三次采样值不变。
| Gate 1 档收集（3 次，秒） | 13.41 / 12.84 / 13.00 | 15.12 / 14.93 / 14.98 | — |
| Gate 1 档墙钟（秒） | **1350.83**（22 分 31 秒） | **1152.42**（19 分 12 秒） | — |
| Gate 1 档准备 / 执行 / 清理（worker 秒） | 526.03 / 2798.11 / 3.64 | 425.78 / 2945.12 / 3.60 | — |
| Gate 1 档临时盘峰值 | 6.54 GB | 2.77 GB | — |
| 整卡显存峰值（Gate 1 档） | 4796 MB | 5295 MB | — |

- 基线那次 Gate 1 的 1 条失败是 `test_grid_export_smoke_and_cli_write_only_under_the_given_output` 在无窗口环境下子进程输出不是 UTF-8
  （已随批 1 修，见 3.1 的 C「顺带」），不影响耗时比较。
- 整卡显存峰值含桌面应用：采样时桌面自身约 1.5 ~ 1.8 GB。

### 5.3 精简本身的净效果（同一时段：对照 → 精简后）

| 档 | 对照 `067816e`（12-24 02:35 起） | 精简后 `879d9a0` | 差 |
| :--- | ---: | ---: | ---: |
| 日常档墙钟（连续 3 次中位数） | 100.05 秒（1698 passed, 5 skipped） | 96.44 秒（1744 passed） | −3.61 秒（−3.6%），同时多跑 46 条用例 |
| 日常档执行段（worker 秒，第 4 次） | 201.55 | 193.63 | −7.9 秒 |
| Gate 1 档墙钟 | （没有重跑） | 1152.42 秒（2379 passed） | 原始差值 −198.41 秒（−14.7%）里混着机器此刻慢约一成，是保守数字 |
| Gate 1 档准备段（worker 秒） | （没有重跑） | 425.78 | −100.3 个 worker 秒（同一混法） |

### 5.4 逐项效果（同一脚本；跨时段的比较要带上对照列的机器快慢来读）

1. **拒单用例（实验 1）**：`test_phase22_compare.py` 在 Gate 1 档里 358.1 秒 → 158.3 秒（77 条 → 90 条）；其中 58 条拒单用例 293.4 → 51.8 秒
   （`wiring` 6 条照旧重建整份报告，35.2 → 38.3 秒）。
2. **重建夹具（实验 2）**：日常档里三条重建用例 23.66 → 1.26 秒。
3. **重的模块级夹具只建一遍**：Gate 1 档准备段 526.0 → 425.8 个 worker 秒（`e96405a` 上这一段是 665.7 秒）；`blind_smoke`、`smokes`、`p13_smokes`、
   `smoke` 等现在各只出现一次（`after_final/gate_1.log` 的 setup 段）。临时盘峰值 6.54 GB → 2.77 GB（同时活着的覆盖层少了）。
4. **gpu 分组**：703 条 → 82 条（77 条登记 + 5 条跟着共用夹具进来的）；分组里的用例时间 1296.5 秒（体检，单 worker）→ 705.9 秒。gpu 链不再是
   关键路径：Gate 1 档的下限变成「总 worker 秒 ÷ 3」，实测 1152.42 秒，离下限不到 28 秒。
5. **批 1 ~ 2 新增用例的成本**：Gate 1 档多 50 条（60 个新 ID、约 70 个 worker 秒），日常档多 41 条（51 个新 ID、约 16 个 worker 秒）。
6. **批 3 自己的两处浪费**：必测项存在性核对 59.88 秒 → 不到 3 秒；重夹具归组之前重复建的模块级夹具约 207 个 worker 秒 → 0。

### 5.5 与目标的差距（如实）

- **日常档：目标 < 30 秒，没有达成。** 同一脚本下 96.44 秒（对照 100.05 秒），命令行 Normal 优先级下约 67 秒。执行段 194 个 worker 秒摊到
  3 个 worker 上就是 65 秒，靠并行已经到头；剩下的只有两类办法：把慢用例移出日常档（清单见第 7 节：基线口径下单条 ≥ 0.5 秒的非 slow 用例 67 条、
  合计 131.5 秒，占执行段六成以上），或者把其中一部分继续缩小。档位怎么划是口径问题，留研发团队裁定，本轮没有动。
- **Gate 1 档：目标 1 ~ 3 分钟，没有达成。** 2379 条用例、3375 个 worker 秒，3 个 worker 的理论下限就是 1125 秒。最慢的单条是
  `test_data_ext_batch2.py::test_end_to_end_audit_recovers_the_planted_signals`（104.5 秒）与
  `test_phase22_cells.py::test_smoke_runs_every_p0c_cell_on_the_synthetic_world[B-21]`（96.8 秒）；gpu 分组链 706 秒。再往下只能减少真实训练冒烟、
  拆分 Gate 1 档的范围，或者加 worker——`PYTEST_MAX_WORKERS` 缺省 3 的理由是不让多个 CUDA 上下文并存，按用例登记之后 gpu 链只占一个 worker
  的 706 秒，4 ~ 5 个 worker 时下限是 675 ~ 844 秒、gpu 链会重新成为关键路径；这是口径与内存的取舍，留裁定，本轮没有动缺省值。


## 6. 缺证清单

1. **T3 相关性**：本机没有合规的 T3 开发窗产物（入库的四场纯规则参照都登记到 `2026-11-30`），相关性缺证、依赖它的 G2 第 5 项暂停；本轮没有
   从真实跨窗材料现切数据，也没有重跑 `T3_ASVOL`。是否重跑一场只到 `2026-05-31` 的 `T3_ASVOL` 留裁定（上一轮即已列出）。
2. **负载下的 5 条失败没有定位**：`tests/test_phase22_fix_fold_cache.py::test_tampered_markers_are_refused` 在游戏 + 遗留 Gate 任务的双重负载下
   一次失败 5 条（第 2 节），之后在只有游戏负载与空闲两种条件下都没有复现；原因未知。
3. **gpu 分组体检只覆盖了原先登记的 21 个文件**：其余测试文件的显卡使用靠守卫在每次运行里把关（本进程首次初始化、已初始化上下文里的分配），
   守卫看不到子进程里的使用；登记在册之外的测试文件没有一个提到 `cuda`（`cuda_mentions.py`），Gate 1 档在精简后整份跑通、守卫零报错（第 5 节）。
4. **只起子进程的 20 条没有逐条查证子进程里是否真的碰显卡**：保守留在分组里（约 125 秒）。
5. **Gate 1 档离目标还差多少、差在哪**只有总账（第 5 节：总 worker 秒 ÷ 3 的下限、gpu 分组链、最慢用例清单），没有逐项拆到「每一项还能省多少」。
6. **Linux 没有 torch**：Linux（WSL2 Ubuntu-26.04）只跑了本轮触及的 13 个测试文件的日常子集（串行 / 并行，数字见本节末），带显卡的用例在那里
   不运行，也没有跑 Gate 1 档与全量档。
7. **计时的优先级口径**：采样脚本与无窗口的记录运行都经计划任务启动，pytest 进程是 BelowNormal 优先级（任务计划的缺省值）；命令行直接跑是
   Normal。同一优先级下的数字可以互比，跨优先级不可比（第 5 节）。冷启动的「冷」只是「当晚该档的第一次运行」，`.pyc` 与系统文件缓存并没有清空。
8. **Gate 1 档没有同一时段的对照**（第 5 节）：−198.41 秒是混着机器快慢的原始差值；同一时段的净效果只在日常档上有。
9. **机器此刻比 12-23 晚上慢约一成的原因没有查出来**（电源、电源方案、主频、Defender 扫描都查过，都不是）。
10. 研发团队的复验报告原件不在仓库（上一轮即如此）；本轮任务书是随任务下达的附件，仓库里同样没有原件，本记录第 1 节照录了硬约束原文。

Linux（WSL2 Ubuntu-26.04，没有 torch；venv `~/.cache/p22fix-linux-venv`；脚本 `linux_tests.sh`，日志 `linux_daily_final.log`；HEAD `23f1a46`，代码树干净；
13 个文件 = 批 1 ~ 3 触及的测试文件）：
串行 220 passed, 5 skipped, 124 deselected，44.19 秒；并行（`-n 3 --dist loadgroup`）220 passed, 5 skipped，18.09 秒。5 个 skipped 与 124 个 deselected 都是因为没有 torch（用到张量的用例跳过）或属于 slow 层；收工前那次查出 `anyio` 断言的失败已随 `2361867` 修掉（3.3 末）。

## 7. 残余风险与留研发团队裁定的事项

### 残余风险

- **Batch 2（A / B）**：自动恢复只在「唯一的完整副本」成立时才动目录，判不出崩溃落在哪一步就停下报错；`--check-raw` 的健康结论以计划 / 状态库 /
  清单三方一致为前提，三方一起被改错而彼此自洽的情形它认不出（那要靠原始文件的 SHA-256 核对）。
- **Gate 记录器（C）**：静态清点只看 `tests/test_*.py` 里模块级与 `Test*` 类的 `test_*` 函数和三种 `historical` 写法；应收清单出自一次带标记的可信收集，
  与实跑之间若有 conftest 按时间 / 随机改变清单，对不上即拒绝（方向安全，但会误拒）。
- **横向对比（D / E）**：必需指标清单 `REQUIRED_METRICS` 以入库汇总的结构为准，P0 重放的紧凑结构另有 `REPLAY_REQUIRED`——今后新增展示指标要同步
  登记，否则带日收益序列的档会被拒绝。来源核验在大小相符时仍要读字节算 SHA-256（如实记为 `bytes`），「没有打开」只在大小或登记不符时成立。
- **测试精简**：52 种拒单不再经过「从盘上读 → 整份报告」的路径，靠 `test_the_report_builder_hands_every_loaded_input_to_its_content_check` 把两条路连起来；
  `build_p22_report` 的调用图一变，这条接线用例要跟着改。gpu 分组登记册是 2026-12-24 一次体检的快照：新增用显卡的测试函数必须登记，否则并行运行里
  收尾报错；只起子进程的用例不会报错。`HEAVY_MODULES` 是手工登记的：新出现的、建一遍要几秒的模块级夹具不登记只是回到重复建树（不影响正确性）；
  登记的文件里用到模块级夹具的用例不能再拆到多个 worker 上，分组变大可能影响负载均衡（目前最大的非 gpu 分组是 `test_phase12b_blind_and_risk`
  的 188 秒）。日常档的用例数比基线多 41 条（批 1 ~ 2 的反例回归），总耗时见第 5 节。
- **耗时目标没有达成**（第 5 节）：剩下的办法只有两类——把慢用例移出日常档（档位定义，留裁定）、减少 Gate 1 档里的真实训练冒烟（gpu 分组链约 706 秒 +
  其余慢用例）。本轮没有为了速度动任何档位、容差或异常处理。

### 留研发团队裁定

1. **耗时目标**：日常档 < 30 秒、Gate 1 档 1 ~ 3 分钟两个目标本轮都没有达成（第 5 节如实给出实测）；是否按现况重定目标，或者授权下一步
   （慢用例换档 / 拆分 Gate 1 档 / 减少训练冒烟 / 放宽 `PYTEST_MAX_WORKERS`——按用例登记之后 gpu 链只占一个 worker 的 706 秒，4 ~ 5 个 worker 的
   理论下限是 844 ~ 675 秒；代价是每个 worker 一份内存，且 gpu 链会重新成为关键路径）。
2. **日常档里单条 ≥ 0.5 秒的非 slow 用例**（基线口径 67 条、合计 131.5 秒，占日常档执行时间的 63.8%；最慢的是
   `test_phase18_order_review.py` 的两条训练冒烟各 7 秒、`test_phase18_compare.py` 的两条 Bootstrap 各 4 ~ 5 秒、`test_anti_leakage.py` 的一条 4.2 秒、
   `test_phase22_fix_rework_batch2.py` 的三条 `--check-raw` 命令行各 4 秒）：哪些应当打 `slow`。
3. **gpu 分组的登记粒度**：按测试函数（现状）还是按参数化 ID；只起子进程的 20 条是否迁出（要先逐条确认子进程不碰显卡）。
4. **计时的优先级口径**：今后计时统一在命令行的 Normal 优先级下做，还是明确沿用计划任务的 BelowNormal（第 5 节）。
5. E 的后续建议：可信的开发窗专用来源放到单独的、不会被覆盖的位置。
6. 上一轮遗留的 8 条口径（是否合并 `main`、是否重跑 T3 到 `2026-05-31`、`trading.execution_watch` 是否设为默认等）没有变化。
