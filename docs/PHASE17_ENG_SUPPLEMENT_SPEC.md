# Phase 17-ENG 补充包规格书：中上层工程缺陷、验收遗留项与文档/告警清零

> **版本**：v1.0（2026-12-18）｜**配合主包**：`docs/PHASE17_ENG_FIX_SPEC.md`
> **定位**：主包聚焦底层回测 Bug、巨型文件拆解、绝对路径与测试分层；本补充包一次性清掉 `ad633dc4` 仓库里**全部非底层的中上层工程遗留问题**（包括 `docs/PHASE14_G2_ACCEPTANCE_REVIEW.md` 早已列出却一直未修的 2 项待裁定 + 6 项低风险 L1–L6、497 条 pytest 告警、3,235 行臃肿日志与配置目录索引），与主包合并在 **Phase 17-ENG 同一轮内一并收口**。
> **红线不变**：零新模型训练；严禁触碰 `2026-06-01+` 盲测集与实盘数据；严禁修改锁定文件（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`）。

---

## 补充修复清单（S1 ~ S5）

### 补充 1（封存边界洁净度 — `PHASE14_G2_ACCEPTANCE_REVIEW.md` 第 3.2 节）
- **现状**：`src/joint/compare_p12b.py`（L1282–1295）在生成 `reports/joint/phase14_t3_guard/comparison.md` 开发对照窗时，`deleverage_n_triggers` 直接读了跨到 `2026-11-30` 的整窗计数，且交叉核对也在完整回放窗（含 `2026-06 ~ 2026-11` 封存期）上重算。
- **裁定与改法**：
  - 将 `T3_GUARD` 开发对照脚本里的**降杠杆触发次数**与**交叉核对窗口**严格截断至 `<= 2026-05-31 23:00 UTC`（从本地账本/事件表按时间截窗重算，绝不读取 `2026-06-01` 及之后的任何一行），并重新生成 `reports/joint/phase14_t3_guard/comparison.md`（不重跑任何回测实验）。
  - 同步在 `tests/` 补 1 条断言，确认 `phase14_t3_guard` 对比脚本不会读取 `>= 2026-06-01` 的事件行。

### 补充 2（Phase 14 验收报告遗留的 6 项低风险缺陷 L1–L6 一次性清零）
直接按 `docs/PHASE14_G2_ACCEPTANCE_REVIEW.md` 第 4 节逐条修复（均不改任何模型数值）：
- **L1（F1 2×2 表 LUNA 区间退化）**：修复 `src/indep_ai/compare_p9.py`（原 L5591 附近，重构后对应位置）让 LUNA 列取三组各自切片收益的真实区间（`[-11.20%, -6.50%]` 而非退化的 `[-8.17%, -8.17%]`），重生成 `reports/indep_ai/phase14_g2_eval/comparison.md`。
- **L2（组级复用文案失准）**：修复 `src/indep_ai/report.py`（L696–698），当 `granularity == "ensemble_group"` 时，单场 `summary.md` 按真实复用粒度输出（如「复用 3 个集成组级预测文件」），不再误写「每个种子 229,724 行预测完整」。
- **L3（`AGENTS.md` 测试指向错误）**：修正 `AGENTS.md` 第 24 行阶段十四-G2 段落，准确指向实际承载已入库结果逐字节复现的测试文件（而非不含复现测试的 `tests/test_phase14_g2.py`）。
- **L4（`AGENTS.md` 补全 `--reuse-preds` 组级自动切换说明）**：在 `AGENTS.md` 独立 AI 线段落补一句说明 `src/indep_ai/pipeline.py`（L1930–1948）的组级预测自动切换逻辑。
- **L5（`PROGRESS.md` 里程碑时间倒错）**：将里程碑表中「阶段十四-G2」移至「阶段十三-A2」之后，恢复严格时间顺序。
- **L6（D1 专项归因口径歧义）**：在 `src/indep_ai/compare_p9.py`（L4833–4846，重构后对应位置）与 `PROGRESS.md` 的 D1 归因表注中，明确写清「未来 24H 净均值 = 3 组各自均值的中位数，笔数 = 3 组合计」。

### 补充 3（清零 497 条 `pytest` 告警 + 消除 `1 skipped`）
- **现状**：
  1. `uv run pytest -q` 长期伴随近 **500 条 warnings**（`497 warnings`），大量噪声会掩盖真正的新告警；
  2. Phase 16 收口时 `uv run pytest -q` 存在 `1 skipped`（Phase 16 Step 2 报告落盘复现用例）。
- **修复方案**：
  - 跑 `uv run pytest -m "not slow" -W default` 分类统计活跃代码与测试中的 warning 来源（如 Polars / NumPy / PyTorch / Pandas 弃用 API、未关闭资源、无效转义字符等），在活跃代码（`src/` 除锁定目录外）和测试中逐类消除，目标把活跃代码触发的 warnings 压到 **0**（确属第三方库底层无法消除的，仅在 `pyproject.toml` `filterwarnings` 中按精确模块+消息做最小范围登记并注明原因）。
  - 确认全量 `uv run pytest -q` 达成 **`0 failed, 0 skipped`**（除非平台客观无 CUDA 时的硬件跳过）。

### 补充 4（`PROGRESS.md` 3,235 行瘦身归档 + 配置/脚本索引清晰化）
- **现状**：
  - `PROGRESS.md` 已膨胀至 **3,235 行**，每次阅读和检索效率极低；
  - `configs/indep_ai/` 已有 **52 份** YAML、`scripts/` 已有 **43 个**脚本，新手或 Agent 很难一眼分辨「当前现役基线 / 候选 / 已证伪封存」。
- **修复方案**：
  - 将 `PROGRESS.md` 中已完结的 **阶段四 ~ 阶段十二-B** 详细收工流水归档到 `docs/PROGRESS_ARCHIVE_P4_P12B.md`（全文原样迁出，不丢一字），主 `PROGRESS.md` 保留：第 0 节路线 A 速查、精简后的常用命令速查、完整里程碑状态表（第 2 节）、以及 **阶段十三至今** 的活跃收工记录。
  - 在 `configs/indep_ai/README.md` 新建一页简明配置索引表，按状态分为三类：**现役基线**（`G2-0 / M0 / M2 / C0-seq`）、**本轮验证**（`p17_db_*`）、**历史/已证伪归档**（`A0/A1`、`C1/C2`、`F1–F3`、`D1` 等），防止后续误跑已证伪配置。

### 补充 5（实盘模拟盘 `src/paper/` 与脚本健壮性快速巡检）
- 对 `src/paper/`（只读前瞻模拟盘 `Q1_GUARD`）做一次只读静态巡检（**严禁改动任何模型权重、交易逻辑或 `2026-12-01+` 既有账本**），仅修复以下非逻辑工程隐患（如存在）：
  - 未捕获的临时网络/JSON 解析异常导致定时任务静默中断的日志清晰度；
  - `ruff check src/paper` 零告警；
  - 确认 `tests/test_phase13b_paper_runner.py` 100% 绿灯。

---

## 合并验收标准（与主包 `PHASE17_ENG_FIX_SPEC.md` 合并一次提交）

1. `PHASE14_G2_ACCEPTANCE_REVIEW.md` 中的第 3.2 节封存截窗 + L1–L6 全部关闭，并在 `PROGRESS.md` 逐项打勾闭环；
2. `uv run pytest -m "not slow" -q` `<= 90 秒`、0 失败、活跃代码 0 warning；
3. 全量 `uv run pytest -q` 100% 全绿、`0 skipped`（非硬件原因），且在临时 `git worktree` 中原 30 个历史快照复现测试 0 失败；
4. `PROGRESS.md` 瘦身至 `< 1,000 行`（历史完整归档于 `docs/PROGRESS_ARCHIVE_P4_P12B.md`），`configs/indep_ai/README.md` 落地；
5. `ruff check src/indep_ai src/paper scripts tests` 活跃代码 0 新增告警，锁定文件零改动。
