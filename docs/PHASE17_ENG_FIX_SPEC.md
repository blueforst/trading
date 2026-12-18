# Phase 17-ENG 工程化底层修复规格书（纯工程治理，零新模型训练）

> **版本**：v1.0（2026-12-18）｜**基线提交**：`ad633dc4`
> **本轮原则**：**暂停一切新模型训练**（`M2-seq`、`G2-P72`、`S0/S1/S2` 全部顺延至 Phase 18），集中一次性清偿 `ad633dc4` 扫描出的 6 项底层工程债务与执行层硬 Bug，把研发底座打牢。
> **不可突破红线**：
> - 严禁读取 `2026-06-01+` 盲测集与实盘前瞻封存区；
> - 严禁修改锁定文件：`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`；
> - 所有行为变更开关一律默认关闭，关掉时既有历史账本与报告逐字节零回归。

---

## 1. 本轮修复的 6 项底层工程问题（逐项对应代码实证）

### 修复 1（P0 执行层 Bug）：`backtester.py` 缩放后死区错位导致的 14.4% ~ 17.9% 机械自磨损
- **根因**：`src/indep_ai/backtester.py` 的 `_phase10_decision`（L907、L947、L956–959）中，状态机 `decide_target` 在 `map_targets`（净敞口上限 → `s_vol` → 总杠杆上限）之前运行，拿缩放后的 `book[j]` 与未缩放的 `base` 比死区，触发 `kind = RESIZE`；随后 `map_targets` 把目标缩回死区内，但 L958 `if kind not in (HOLD, STAY, KEPT) or resize:` 无条件放行 `RESIZE`，导致 5,500 ~ 6,300 笔中位名义仅 `0.012 ~ 0.014`（不到 `0.03` 死区一半）的纯负期望空转成交（已实现价格损益全线 `-0.50 ~ -1.03`）。
- **修复方案**：
  - 在 `TradingRules`（放在 `no_reversal` 之前，不破坏旧键位置测试）新增默认关闭开关 `deadband_post_scale: bool = False`（开启时要求 `self.phase10` 为真）。
  - 在 `_phase10_decision` 中，当 `rules.deadband_post_scale` 为 `True` 时：
    - `kind in (HOLD, KEPT, RESIZE)` 且 `j in book` 时，**统一在 `map_targets` 输出 `final` 之后**按 `abs(weight - book[j]) > rules.rebalance_deadband` 决定是否发 `RESIZE` 单；未超死区则不发单（`label = None`）。
    - 若 `kind == RESIZE` 被抑制：`rules.weight_state_mode == TARGET` 时 `pos.w_cur` 保留 `prev_target`；若 `j in pending` 且 `pending[j].kind == RESIZE`，撤销过期旧挂单 `pending.pop(j, None)`。
    - `OPEN`、`REVERSE`、`EXIT`、`EXIT_POOL`、`EXIT_FLIP` 行为完全不变。
- **零重训验证（~10 分钟）**：用 `--reuse-preds` 零重训回放 `G2-0 / M0 / M2 / C0-seq` 四组既有预测（`p17_db_{g2_0,m0,m2,c0_seq}.yaml`），并跑 `turnover.py` 对比修复前后，**强制验收**：`同向调仓 · 状态机：与缩放后的仓位比较出了死区（账户级缩放随即抵消）` 笔数与手续费全部归 **0**，产出 `reports/indep_ai/phase17_eng_fix/deadband_fix_verification.{md,json}`。

### 修复 2（P0 账务诊断 Bug）：`backtester.py` `position_episodes` 浮点残渣（`1e-13`）
- **根因**：Phase 16 工程侧已明确登记——`backtester.position_episodes`（L1589+）按 `qty += qty_delta` 增量累加数量，会产生 `1e-13` 量级的浮点残渣，导致部分全平动作（`EXIT / EXIT_POOL / EXIT_FLIP / STALE_CLOSE`）未被识别为回到空仓，污染持仓段数与持仓时长统计。
- **修复方案**：
  - 对明确全平的成交动作（`kind in EXIT_KINDS`）直接将当前数量清零 `qty = 0.0`；同时对常规累加增加绝对容差清零（`abs(qty) <= 1e-12` 视为 `0.0`），并与 `turnover.holding_episodes` 保持完全一致的段切分口径。
  - 新增单元测试构造 `0.1 + 0.2 - 0.3` 等浮点残渣场景与 `EXIT_KINDS` 场景，断言 `position_episodes` 与 `turnover.holding_episodes` 的段数、开平时刻及各段净损益之和完全一致（误差 `< 1e-12`）。
  - **注意**：严禁改写 Phase 11 / 14 已入库的历史报告文件，保持既有快照测试绿灯。

### 修复 3（P1 巨型上帝文件拆解）：`src/indep_ai/compare_p9.py`（6,727 行）模块化治理
- **根因**：`src/indep_ai/compare_p9.py` 已膨胀至 **6,727 行**（占全仓 `src/` 61,622 行的 **10.9%**！），同时被 `compare_p15b.py`、`compare_p16.py` 等多个后续对比脚本跨文件导入内部函数，极易牵一发而动全身。
- **修复方案（零行为改动重构）**：
  - 抽取与具体 Phase 无关的公共底座到独立只读子模块 `src/indep_ai/eval_common.py`（如：入库汇总加载与完整性校验、循环区块配对 Bootstrap、G2 六项核心门槛纯函数判定、Markdown 表格格式化工具、跨组中位/极差汇总）。
  - 在 `compare_p9.py` 中保留**全部既有对外符号的 re-export**（确保所有老脚本与测试零修改即可通过），并将 `compare_p16.py` 及后续模块改为从 `eval_common.py` 导入。
  - 同步更新 `src/indep_ai/` 的模块集合锁与 AST 隔离测试（`eval_common.py` 同样受双向 AST 隔离约束）。

### 修复 4（P1 路径硬编码与 Worktree 兼容）：消除 `E:\E_workspace\trading` 绝对路径依赖
- **根因**：`PROGRESS.md` 已明确记录——一旦在非 `E:\E_workspace\trading` 目录（如 `git worktree`、CI 或其他盘符）跑全量测试，30 个「已入库汇总逐字节复现」用例会因 `config_snapshot.yaml` 里嵌着 `E:\E_workspace\trading\...` 绝对路径而全部失败。
- **修复方案**：
  1. **新运行落盘规范化**：在写入 `config_snapshot.yaml`（`src/indep_ai/report.py` 及其他相关 `pipeline.py` 的快照写出工具）时，凡位于仓库根目录内的路径，统一存为 POSIX 风格相对路径（如 `outputs/p13a_dev_panels/panel`），不再写入机器专属绝对路径（通过默认开关或仅对新运行生效，不破坏既有入库快照字节复现）。
  2. **既有 30 个历史快照复现测试的路径归一化**：在历史快照复现断言辅助函数中，对比较双方的仓库根路径前缀做确定性归一化（将 `<repo_root>` 统一映射为 `<REPO_ROOT>` 占位符后再逐字节比对），使全量 `uv run pytest -q` 在**任意目录 / 任意 `git worktree`** 下 100% 全绿！
  3. 实测验证：在临时 `git worktree`（或副本目录）中跑这 30 个测试，确认 0 失败。

### 修复 5（P1 测试套件分层提速）：解决全量 `pytest` 耗时 1,180 秒（近 20 分钟）瓶颈
- **根因**：1,518 个测试混跑一次需要 **1,180 秒**，单次改代码反馈周期过长。
- **修复方案**：
  - 在 `pyproject.toml` 注册自定义 marker：`slow: 耗时的端到端全窗回放、历史快照复现或重型训练测试`。
  - 识别耗时 Top-N 测试文件/用例（用 `uv run pytest --durations=30` 实测定位），为单条耗时 > 2 秒的重型端到端/历史复现用例打上 `@pytest.mark.slow`，**不删减、不弱化任何一条测试**。
  - 确立双层验证命令并在 `README.md` / `PROGRESS.md` 登记：
    - 日常快速开发回归：`uv run pytest -m "not slow" -q`（目标压到 **<= 90 秒**）；
    - Gate 1 收口全量验收：仍必须跑完整 `uv run pytest -q`（100% 全量通过）。

### 修复 6（P2 工程规范与快速路径补齐）：
1. **补齐缺失的 Phase 16 归档文档**：将 Phase 16 的实际实现口径与验收摘要固化为 `docs/PHASE16_COST_AWARE_ARCHIVE.md`（注明原任务书已按实现口径完整落盘于 `reports/indep_ai/phase16_cost_aware/`，消除 `PROGRESS.md` 中“文档不在 `docs/` 里”的悬空引用）。
2. **`cost_aware.py` 纯监督快速路径**：为 `lambda_fee == 0.0 and lambda_gross == 0.0` 增加跳过空回放的严格等价快速路径，并补 1 项单测锁死与完整路径最大误差 `<= 1e-6`（为 Phase 18 的 `M2-seq` 与 `72H` 提前扫清算力浪费）。
3. **清理 `PROGRESS.md` 超长命令区**：保留核心入口命令速查表，避免每次新增阶段导致顶部命令区无限膨胀。

---

## 2. 验收标准（Gate 1 + 工程专项验收）

1. **修复 1 验收**：`deadband_fix_verification.md` 证明 `G2-0 / M0 / M2 / C0-seq` 开启 `deadband_post_scale: true` 后，机械自磨损笔数与费用全部归 `0`，且默认关闭时与原账本逐字节一致；同时给出 4 组模型修复前后的 0.08% 净夏普、Maker 夏普、换手率、手续费、毛/净盈亏对照表与 6 项 G2 门槛核对。
2. **修复 2 验收**：`position_episodes` 浮点残渣单测通过，与 `turnover.holding_episodes` 精确对齐。
3. **修复 3 验收**：`eval_common.py` 抽出并受 AST 隔离保护，`compare_p9.py` 行数显著下降且对外兼容无破坏。
4. **修复 4 验收**：在非默认目录（如临时 worktree）下跑原 30 个快照复现用例全部通过。
5. **修复 5 验收**：`uv run pytest -m "not slow" -q` 耗时 `<= 90 秒` 且 0 失败；全量 `uv run pytest -q` 100% 全绿；`ruff` 活跃代码 0 新增告警。
6. **封存红线验收**：全程 0 字节触碰 `2026-06-01+`，锁定文件 `git diff` 为空。
