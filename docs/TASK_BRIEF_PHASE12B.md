# TASK_BRIEF_PHASE12B.md — Phase 12-B 执行任务简报

- **对应规格书**：`docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md`
- **基准提交**：`main` 分支 `10e047ae`（Phase 12-A）+ `feat/data-ext` 分支（Batch 1 全部 7 个数据集已验证落盘）
- **核心目标**：
  1. 构建 `data_ext` → 回测面板只读适配器（强制剔除下架僵尸行 + 拆分 `LUNA/COCOS` 同名复用断层 + 核对重叠窗 0 偏差）；
  2. 在 `2023-12 ~ 2026-11` 研究对照窗验证 3 项实盘工程修复：`Q1_VFIX`（`portfolio_vol_target_ann: 0.09`）、`all_perp_deleverage` 全永续腿保证金警戒升级（`Q1_GUARD` / `Q2_GUARD`）、`01:00 open` 延迟成交压测（`Q1_LAG1H` / `Q2_LAG1H`）；
  3. **核心判决**：在 `2021-01-01 ~ 2023-11-30` 早期大周期（含 519 闪崩、LUNA 归零、FTX 暴雷）对锁死的 5 个候选（`B_T3` / `B_A3` / `B_Q1` / `B_Q1G` / `B_Q2G`）执行**零调参终极历史盲测**，按事前锁死及格线给出最终裁决；
  4. 记录 `2026-12-01 ~ 2026-12-12` 首段真实前向观测基线（只读，不用于任何调参）。

---

## 1. 建议新增/修改文件清单

| 类型 | 路径 | 职责 |
| :--- | :--- | :--- |
| 规格书（入库） | `docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md` | 本阶段事前锁定规格书 |
| 简报（入库） | `docs/TASK_BRIEF_PHASE12B.md` | 本执行任务简报 |
| 数据适配器 | `src/joint/data_ext_adapter.py`、`scripts/build_p12b_ext_panels.py` | 只读转换 `data_ext/` → `outputs/data_ext_panels_2020_2026/`（含僵尸行清洗、复用断层拆分、重叠窗核验） |
| 风控与延迟开关 | `src/joint/quad_pillar.py`、`src/joint/quad_pipeline.py` | 新增默认关闭开关 `margin_guard_mode: all_perp_deleverage` 与 `execution_delay_hours: 1` |
| 配置文件（入库） | `configs/joint/p12b_quad_q1_vfix.yaml`、`p12b_quad_q1_guard.yaml`、`p12b_quad_q2_guard.yaml`、`p12b_blind_*.yaml` | 事前锁定配置（严禁调参） |
| 运行与汇总脚本 | `scripts/run_phase12b_blind.py`、`scripts/compare_phase12b.py` | 盲测流水线、三大崩盘切片、首段前向观测与横向对比报告 |
| 汇总报告（入库） | `reports/joint/phase12b_blind_and_risk/comparison.{md,json}`、`adapter_audit.json` | 完整验收与盲测判决报告 |
| 单测（入库） | `tests/test_phase12b_blind_and_risk.py` | 覆盖适配器清洗、风控开关零回归与降杠杆、延迟成交、AST 隔离 |

---

## 2. 执行顺序

1. **分支整合与环境核查**：
   - 先确认 `main`（`10e047ae`）与 `feat/data-ext` 干净合并，本地 `data_ext/` 完整存在；
   - 跑 `uv run pytest -q` 确认合并后基准全绿。
2. **构建适配器与风控/延迟开关 + Gate 1 验证**：
   - 实现 `src/joint/data_ext_adapter.py` 与 `scripts/build_p12b_ext_panels.py`，导出 `outputs/data_ext_panels_2020_2026/` 并输出 `adapter_audit.json`（确认重叠窗 OHLCV / `mark_close` 0 偏差、僵尸行剔除数、复用断层处理记录）；
   - 实现 `margin_guard_mode: all_perp_deleverage` 与 `execution_delay_hours` 默认关闭开关；
   - 跑合成数据冒烟 + 全量 `uv run pytest -q` + `uvx ruff check --select F,E9,B` 确认零回归、零告警。
3. **运行实验块 1（研究对照窗 `2023-12 ~ 2026-11`）**：
   - 跑 `Q1_VFIX`、`Q1_GUARD`、`Q2_GUARD`（完整 5 档成本）与 `Q1_LAG1H`、`Q2_LAG1H`（0.08% 基准对照）。
4. **运行实验块 2（`2021-01-01 ~ 2023-11-30` 终极历史盲测，只跑一次！）**：
   - 按锁死配置滚动训练 `B_A3` 9 个种子（LightGBM CPU，预计 10~20 分钟，严禁修改任何超参）；
   - 跑完 `B_T3`、`B_A3`、`B_Q1`、`B_Q1G`、`B_Q2G` 完整 5 档成本重放 + 2021–2022 / 2023 子窗拆分 + 三大崩盘切片（519 / LUNA / FTX）。
5. **运行实验块 3（`2026-12-01 ~ 2026-12-12` 首段前向观测）**：
   - 复用原 `2023-12 ~ 2026-11` 最后一折冻结模型，输出 12 天只读前向基线。
6. **汇总收口**：
   - 跑 `scripts/compare_phase12b.py` 生成 `reports/joint/phase12b_blind_and_risk/comparison.{md,json}`；
   - 复跑全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B`；
   - 更新 `PROGRESS.md`、`AGENTS.md`、`README.md`，确保 `outputs/` 和 `data_ext/` 不入库。

---

## 3. 收工汇报必须逐项回答的 6 个问题

1. **数据适配器自检是否全部通过？** 剔除了多少条下架僵尸行？`LUNA/USDT`、`COCOS/USDT` 等同名复用断层如何处理？重叠窗与原 `data/panel` 差异是否为 0？
2. **`Q1_VFIX`、`Q1_GUARD`、`Q2_GUARD` 在研究对照窗上的效果如何？** `all_perp_deleverage` 是否把盘后峰值杠杆从 `3.39× / 3.38×` 有效压下来？最低保证金率提升到多少？夏普和回撤付出了多大代价？
3. **`Q1_LAG1H` / `Q2_LAG1H` 延迟 1 小时成交后夏普衰减了多少？** 策略是否明显依赖 `00:00 UTC` 整点微结构？
4. **【最核心】`2021-01-01 ~ 2023-11-30` 终极历史盲测（以及 `2021–2022` 纯老周期子窗）的最终判决是什么？**（对照事前锁死的 Strong Pass / Conditional Pass / Fail 门槛，给出 5 个候选的完整 5 档夏普、MDD、四腿贡献与相关性）。
5. **在 519 闪崩、LUNA 归零、FTX 暴雷三个极端窗口中，各组合的净值波动、最低保证金率与最大盘后杠杆表现如何？** `all_perp_deleverage` 是否发挥了保命作用？
6. **`2026-12-01 ~ 2026-12-12` 首段前向观测的初步净值与持仓概况如何？**（明确标注仅作观测基线，不用于决策）。
