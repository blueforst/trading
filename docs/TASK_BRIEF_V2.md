# TASK_BRIEF_V2.md — 阶段一 v2（受控消融实验）任务书

> **收件人**：Coding Agent（GLM）
> **前置状态**：`phase1_baseline_v1`（commit `9d0f7a0`）工程审计已通过，裁判层可信，175 条测试全绿。
> **本轮目标**：按 `PHASE1_V2_SPEC.md` 实施最小化向后兼容扩展，运行 5 组受控消融实验（资金费率净收益标签、反波动率加权、24H 降频、空头负费率保护、信号 EMA 平滑），输出统一横向对比报告并提交推送到 GitHub。

---

## 执行步骤清单

### Step 1：文档归位
- 将本任务包中的 `PHASE1_V2_SPEC.md` 与 `TASK_BRIEF_V2.md` 放入仓库 `docs/` 目录。
- 仔细阅读 `docs/PHASE1_V2_SPEC.md` 第 0 节对遗留确认项的正式批复。

### Step 2：裁判层最小化扩展与测试（严格向后兼容）
按 `docs/PHASE1_V2_SPEC.md` 第 1 节实施：
1. `src/judge/labels.py`：`LabelParams` 新增 `target_mode: str = "price"`（支持 `"price"` / `"net_funding"`），并确保 `net_fwd_ret` 进入评估指标。
2. `src/judge/portfolio.py`：`PortfolioParams` 新增 `score_ema_alpha: float = 1.0` 与 `short_min_funding: float | None = None`（注意 `short_min_funding` 仅使用严格 `<= t` 的原始 `funding_last`，严禁使用未来资金费率）。
3. `src/pipeline.py`：
   - 接入上述新配置项（默认保持与 v1 一致）；
   - `summary.md` 与 `summary.json` 补齐 `feature_importance` 全量表、36 折 OOS RankIC 汇总与逐折表，以及 `net_rank_ic` / 净收益五组分层表。
4. 补齐对应单元测试与防泄露扰动测试，运行 `uv run pytest -q` 与 `ruff check --select F,E9,B`，确保原有 175 条测试零修改通过且新增测试全绿。

### Step 3：配置与运行 5 组受控消融实验
按 `docs/PHASE1_V2_SPEC.md` 第 2 节，在 `configs/` 下新建 5 份 YAML 配置文件并依次执行：
1. `configs/p1v2_expA_net_label_8h.yaml`（`--offset-hours 0 4 --run-id p1v2_expA_net_label_8h`）
2. `configs/p1v2_expB_net_invvol_8h.yaml`（`--offset-hours 0 4 --run-id p1v2_expB_net_invvol_8h`）
3. `configs/p1v2_expC_net_24h.yaml`（`--offset-hours 0 12 --run-id p1v2_expC_net_24h`）
4. `configs/p1v2_expD_net_24h_fguard.yaml`（`--offset-hours 0 12 --run-id p1v2_expD_net_24h_fguard`）
5. `configs/p1v2_expE_net_24h_ema.yaml`（`--offset-hours 0 12 --run-id p1v2_expE_net_24h_ema`）

确认 5 组实验的运行汇总（`summary.md`、`summary.json`、`config_snapshot.yaml`）均已写入 `reports/<run_id>/`。

### Step 4：生成横向消融对比报告
- 新增 `scripts/compare_runs.py`，汇总 `phase1_baseline_v1` 与 Exp A~E 共 6 组实验的核心指标，生成 `reports/phase1_v2_ablation/comparison.md` 与 `comparison.json`。

### Step 5：收工前检查、记录与 Git 推送（强制）
严格遵守 `AGENTS.md` 第 5 节：
1. 再次运行 `uv run pytest -q` 与 `ruff check --select F,E9,B` 确认全绿。
2. 确认 `reports/` 下只包含汇总文件（无大体积明细 CSV / Parquet），`.gitignore` 未被破坏。
3. 在 `PROGRESS.md` 顶部追加本轮收工记录，贴出 6 组实验的核心对比表与验收结论。
4. 使用 Conventional Commits 提交并 `git push` 至 GitHub，然后停止并等待研发团队下一步拍板（禁止自行调参或自行开启阶段二）。
