# TASK_BRIEF_REPO_CLEANUP.md — 仓库归档与 Phase 4 双分支结构整理任务书

- **适用基线提交**：`dcc9926`（Phase 4 Stage 1 完成，`559 passed`）
- **任务性质**：**纯工程重构与目录整理（Pure Refactor）**，严禁修改任何策略参数、信号公式、撮合规则或回测口径。
- **目标**：在启动 Phase 4 Stage 2「纯规则 CTA + AI Meta-Labeling 双分支并行研发」前，将已正式关闭的路线 A（24H 山寨币横截面多空）彻底归档，把仓库整理为「共享底座 + 双分支隔离」的清爽结构。

## 1. 研发团队对 Phase 4 Stage 1 遗留问题的正式拍板

在整理仓库的同时，明确以下 5 项决策（其余口径维持 `dcc9926` 不变）：

1. **路线 B2 决策**：继续推进（先完成本轮仓库整理，下一轮进入双分支 Stage 2）。
2. **月度币池口径**：维持当前规格书 1.1 口径（**先过滤合格合约，再按 30D ADV 取前 10**）。
3. **空头腿保留**：保留双向多空（空头腿为正贡献且显著降低 BTC Beta）。
4. **`equity_at_entry` 小修复**：将 `src/cta/backtester.py` 逐笔明细 `trades.csv` 中的 `equity_at_entry` 改为记录**定仓用的决策时点权益**（仅影响明细列，不得改变任何仓位权重与汇总指标）。
5. **旧 `src/pipeline.py` 的 `"None"` 字符串**：随路线 A 归档，无需修改。

## 2. 第一步：创建路线 A 永久归档 Tag（强制先行）

在移动或删除任何文件**之前**，先在当前基线提交 `dcc9926` 上打带注释的 Git Tag 并推送到远端，确保路线 A 全部代码、配置、测试与历史报告永久可回溯：

```bash
git tag -a archive/route-a-final -m "Archive Route A (Phase 1 ~ Phase 3 v2) and Phase 4 Stage 1 baseline before repo restructure"
git push origin archive/route-a-final
```

## 3. 目标目录结构（共享底座 + 双分支隔离）

整理完成后，仓库主干目录应严格符合以下分层：

```text
trading/
├── AGENTS.md                        # 更新为路线 B2 双分支开发与裁判铁律
├── README.md                        # 重写为 1 页精简主线使用手册
├── PROGRESS.md                      # 精简：仅保留路线 A 归档摘要 + 路线 B2 进度
├── pyproject.toml                   # 检查并移除仅路线 A 使用的无用依赖（保留 lightgbm/polars/duckdb/pytest 等）
├── uv.lock
├── .gitignore                       # 保持现有防大文件规则
├── archive/
│   └── route_a_xs/                  # 轻量只读归档区（仅留文档与最终汇总，不留死代码）
│       ├── PROGRESS_ROUTE_A.md      # 从旧 PROGRESS.md 拆出的 Phase 1 ~ 3v2 完整日志
│       ├── docs/                    # 迁入 Phase 1 / 1v2 / 3 / 3v2 的 8 份旧规格书与任务书
│       └── reports/                 # 仅保留 phase1_v2_ablation/comparison.md 与 phase3_v2_ablation/comparison.md（及对应 json）
├── docs/
│   ├── PHASE4_CTA_SPEC.md
│   ├── TASK_BRIEF_PHASE4.md
│   └── TASK_BRIEF_REPO_CLEANUP.md   # 本任务书原样归位
├── configs/
│   ├── cta/                         # 纯规则分支配置
│   │   ├── p4_cta_long_short.yaml
│   │   ├── p4_cta_long_only.yaml
│   │   └── p4_cta_ls_fguard.yaml
│   └── meta_ai/                     # AI 分支预留配置目录
│       └── .gitkeep
├── scripts/
│   ├── build_panel.py               # 共享数据面板构建
│   ├── build_macro.py               # 共享宏观日线构建
│   ├── run_phase4_cta.py            # 纯规则 CTA 入口（更新默认路径兼容 configs/cta/）
│   └── compare_cta.py               # CTA 横向对比入口（更新读取路径至 reports/cta/）
├── src/
│   ├── __init__.py
│   ├── config.py                    # 共享配置加载
│   ├── data/                        # 共享数据底座（ingest / macro / panel_builder / synthetic）
│   ├── judge/                       # 锁定裁判底座（metrics / universe / backtester 等，保持逻辑不改）
│   ├── cta/                         # 分支一：纯规则 CTA
│   │   ├── __init__.py
│   │   ├── universe.py
│   │   ├── signals.py
│   │   ├── backtester.py            # 仅允许按第 1 节修正 equity_at_entry 明细列
│   │   ├── pipeline.py              # 默认汇总输出目录更新为 reports/cta/<run_id>/
│   │   └── compare.py               # 解除对旧 src/compare.py 的导入依赖；Exp E 改为可选历史对照
│   └── meta_ai/                     # 分支二：AI Meta-Labeling / 体制识别（预留空骨架）
│       └── __init__.py
├── reports/
│   ├── health/
│   │   ├── panel_health/            # 迁入原 reports/panel_health/
│   │   └── macro_health/            # 迁入原 reports/macro_health/
│   └── cta/
│       ├── p4_cta_long_short/
│       ├── p4_cta_long_only/
│       ├── p4_cta_ls_fguard/
│       └── phase4_cta_baseline/
└── tests/
    ├── conftest.py
    ├── panel_factory.py
    ├── test_data_ingest.py
    ├── test_data_panel.py
    ├── test_macro_alignment.py
    ├── test_judge_accounting.py
    ├── test_judge_fixes.py
    ├── test_judge_rules.py
    ├── test_judge_v2.py
    ├── test_report_metrics.py
    ├── test_phase4_cta.py
    └── test_phase4_compare.py
```

## 4. 逐项清理与解耦清单

1. **移除主干中的路线 A 废弃代码与产物**（已由 `archive/route-a-final` 完整保存）：
   - 删除 `src/factors/`、`src/models/`、`src/dl/`、`src/pipeline.py`、`src/phase3.py`、`src/compare.py`。
   - 删除 `scripts/run_phase1.py`、`scripts/run_phase3.py`、`scripts/compare_runs.py`。
   - 删除 `configs/` 下 11 份路线 A 配置（`phase1_*`、`p1v2_*`、`p3_*`、`p35_*`）。
   - 删除 `reports/` 下 16 个路线 A 旧运行目录（先将 `phase1_v2_ablation/comparison.*` 与 `phase3_v2_ablation/comparison.*` 拷贝至 `archive/route_a_xs/reports/`）。
   - 删除仅测试路线 A 的测试文件（`test_factors.py`、`test_models.py`、`test_phase1_*.py`、`test_phase3_*.py`、`test_compare_runs.py`）。
   - **关于 `tests/test_anti_leakage.py`**：检查其中依赖 `src/judge/` 与 `src/data/` 的防泄露测试并保留（可保留为 `tests/test_anti_leakage.py`），仅移除其中引用已删除 `src/factors/` 的用例，确保裁判层与数据层防泄露闸门不降级。
2. **彻底解除 `src/cta/compare.py` 对 `src/compare.py` 的耦合**：
   - 将 `compare_cta.py` 所需的辅助逻辑收口到 `src/cta/compare.py` 内部。
   - 历史参照 `Exp E` 若本地汇总目录不存在，则自动优雅降级跳过（或改为读取固定归档快照），不再强依赖旧 `reports/p1v2_expE_net_24h_ema/` 路径。
3. **路径与默认输出对齐**：
   - `scripts/run_phase4_cta.py` 与 `src/cta/pipeline.py`：默认配置路径与汇总落盘目录对齐到 `configs/cta/` 与 `reports/cta/<run_id>/`。
   - `scripts/build_panel.py`、`scripts/build_macro.py`：健康体检报告默认落盘路径对齐到 `reports/health/panel_health/` 与 `reports/health/macro_health/`（兼容传入自定义输出路径）。
4. **文档刷新（精简、准确、无历史包袱）**：
   - **`AGENTS.md`**：将项目定位更新为「Binance U 本位永续合约主流币 CTA 与双分支量化系统」，明确三层架构边界：**锁定的共享底座（`src/data/`、`src/judge/`）**、**纯规则分支（`src/cta/`）**、**AI 分支（`src/meta_ai/`）**，保留五条防泄露铁律与 Git 提交规范，补充「双分支必须共用同一数据与裁判口径进行 OOS 对照，AI 必须显著跑赢纯规则分支才允许胜出」。
   - **`README.md`**：重写为 1 页精简版，包含仓库目录树、环境初始化命令、数据构建命令、测试命令与 Phase 4 CTA 运行/对比命令。
   - **`PROGRESS.md`**：把路线 A 历史长日志移至 `archive/route_a_xs/PROGRESS_ROUTE_A.md`，主文件开头仅保留一张 4 行「路线 A 归档结论速查表」（含 `archive/route-a-final` tag 说明），正文从 Phase 4 Stage 1 开始。
5. **代码静态检查清理**：
   - 对保留的活跃代码（`src/data/`、`src/cta/`、`scripts/`、`tests/`）运行 `uvx ruff check --select F,E9,B`，清理残留的静态告警（锁定裁判层 `src/judge/` 保持不动，不为了 lint 修改裁判层逻辑）。

## 5. 验收硬性标准（全部满足方可收工）

1. **Tag 已就位**：`git tag -l archive/route-a-final` 指向整理前的基线提交 `dcc9926` 且已推送。
2. **全量测试全绿**：`uv run pytest -q` 全部通过（0 failed、0 skipped），且包含数据层、裁判层、防泄露与 Phase 4 CTA 全套测试。
3. **冒烟与回归零偏差**：
   - `uv run python scripts/run_phase4_cta.py --smoke-test` 通过。
   - 使用新路径重跑 `p4_cta_long_short`、`p4_cta_long_only`、`p4_cta_ls_fguard` 并运行 `scripts/compare_cta.py`，确认关键样本外指标与 `dcc9926` **完全一致**：
     - `P4-Run1`：总收益 `45.32%`，净年化 `13.26%`，净夏普 `0.51`，最大回撤 `-38.09%`，已平仓 `1641` 笔；
     - `P4-Run2`：总收益 `27.86%`，净年化 `8.53%`，净夏普 `0.43`，最大回撤 `-27.61%`，已平仓 `777` 笔；
     - `P4-Run3`：总收益 `54.23%`，净年化 `15.52%`，净夏普 `0.57`，最大回撤 `-38.11%`，已平仓 `1641` 笔。
4. **独立 Commit 提交并推送**：
   - 使用单个清晰提交（如 `chore(repo): archive route A and restructure for phase 4 dual-branch`）推送到远端。
   - 在 `PROGRESS.md` 记录整理前后文件/测试变化与回归核对结果。
   - **严禁顺手调参或提前实现 Phase 4 Stage 2 策略代码**，整理验收后立刻收工。
