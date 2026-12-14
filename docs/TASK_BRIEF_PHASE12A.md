# TASK_BRIEF_PHASE12A.md — Phase 12-A 执行任务简报

- **对应规格书**：`docs/PHASE12A_QUAD_AND_TCN_SPEC.md`
- **基准提交**：`a48f81ad5f40aff4a23cc216ecde92bca8d03cb8`
- **目标**：零新下载、零 GPU 重训，在 CPU 上完成两项高杠杆闭环——① 构建独立顶层编排层 `src/joint/`，完成 **`T3_ASVOL + A3` 真实统一账户四支柱回放（`Q1` / `Q2`）**，正式检验能否跨过 Gate 3（净夏普 `≥ 1.50`、日线 MDD `≤ 20%`）；② 复用已有 `R_N2` 样本外预测，检验 **8 bps 资金费过滤（`N2_F`）与横截面 Z-score 映射（`N2_ZF`）** 能否复活 100k TCN。

---

## 1. 建议新增/修改文件清单

| 类型 | 路径 | 职责 |
| :--- | :--- | :--- |
| 规格书（入库） | `docs/PHASE12A_QUAD_AND_TCN_SPEC.md` | 本阶段事前锁定规格 |
| 简报（入库） | `docs/TASK_BRIEF_PHASE12A.md` | 本任务简报 |
| 四支柱引擎 | `src/joint/__init__.py`、`src/joint/quad_pillar.py`、`src/joint/quad_pipeline.py`、`src/joint/report.py` | 共享现金与保证金池的四支柱逐小时联合回放、保守独立计费、`2.2×` 硬约束、双冲击压力测试与报告 |
| 四支柱入口 | `scripts/run_phase12a_quad.py` | 命令行入口（支持 `--smoke-test`），输出 `reports/joint/<run_id>/` 与 `outputs/<run_id>/` |
| AI 映射扩展 | `src/indep_ai/backtester.py`、`src/indep_ai/pipeline.py` | 新增默认关闭的 `trading.signal_mode: cs_zscore` |
| 配置文件（入库） | `configs/joint/p12a_quad_q1_ai06.yaml`、`configs/joint/p12a_quad_q2_ai10.yaml`、`configs/indep_ai/p12a_ai_n2_fund.yaml`、`configs/indep_ai/p12a_ai_n2_zscore_fund.yaml` | 全部事前锁定配置 |
| 汇总脚本 | `scripts/compare_phase12a.py` | 产出 `reports/joint/phase12a_quad_and_tcn/comparison.{md,json}` |
| 单测（入库） | `tests/test_phase12a_quad_and_tcn.py` | 覆盖 `Q0 ≡ T3_ASVOL` 零回归、账务恒等式、独立计费、`2.2×` 约束、未来扰动、`cs_zscore` 与 AST 隔离 |

---

## 2. 执行顺序（全部 CPU，预计 15~25 分钟）

1. **接手核查**：确认当前提交为 `a48f81ad` 且工作区干净；核对本地预测目录 `outputs/p10_ai_r_b2_lgbm/`、`outputs/p11_ai_rb2_seeds_ext/`、`outputs/p10_ai_r_n2_tcn100k/` 完整存在（缺则按原锁定配置重建，禁止绕过签名校验）。
2. **编码与 Gate 1 验证**：
   - 实现 `src/joint/` 与 `cs_zscore` 默认关闭开关及 `tests/test_phase12a_quad_and_tcn.py`；
   - 先跑合成数据冒烟（`run_phase12a_quad.py --smoke-test` + `N2_F` / `N2_ZF` 冒烟）；
   - 跑全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B` 确认零告警、零回归（含 `tests/test_phase9_indep_ai.py` 五分支隔离不变）。
3. **正式实验（每场只跑一次）**：
   - 运行 `Q0` 零回归自检（确认 `ai.enabled: false` 与 `T3_ASVOL` 最大偏差 `0.00e+00`）；
   - 运行 `Q1`（`0.60× A3`）与 `Q2`（`1.00× A3`）完整 5 档成本重放 + 3 个集成组 `g1/g2/g3` + 双冲击联合压力测试；
   - 运行 `N2_F` 与 `N2_ZF`（`--reuse-preds outputs/p10_ai_r_n2_tcn100k`，5 档成本 + 6 相位 + `2026-08-19~22` 附录重放）。
4. **横向汇总与收口**：
   - 跑 `scripts/compare_phase12a.py`；
   - 复跑全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B`；
   - 更新 `PROGRESS.md`、`AGENTS.md`、`README.md`，确保大文件留在 `outputs/` 不入库。

---

## 3. 收工汇报必须逐项回答的 5 个问题

1. **`Q1` 与 `Q2` 在真实统一账户（0.08% 基准成本）下的净夏普、净年化、日线/小时最大回撤、最低保证金率与 `2.2×` 触限情况如何？** 是否正式跨过 Gate 3（`夏普 ≥ 1.50` 且 `日线 MDD ≤ 20%`）？相对 `T3_ASVOL` 的 90% 配对 Bootstrap 区间是否不含 0？
2. **在 `Q1 / Q2` 的真实统一账户中，四条腿（CTA / Carry / OI_Rev / AI）各自贡献了多少收益？** 共享保证金池与 `s_vol` 联动是否导致规则腿或 AI 腿相对单跑发生明显衰减？
3. **双冲击联合压力测试结果如何？** 同时剔除 AI 最强 4 天（`2026-08-19 ~ 22`）和 `T3_ASVOL` 前 2 大 OI 冲击事件后，`Q1 / Q2` 的净夏普与回撤还剩多少？
4. **`N2_F` 与 `N2_ZF` 能否零重训复活 `R_N2`？** 是否通过 7 项 AI 有效基线？`cs_zscore` 是否成功释放了 `R_N2` 的杠杆与 `0.0910` RankIC，还是换手/波动上升反而吞掉了收益？
5. **`N2_F / N2_ZF` 与 `A3` 及 `T3_ASVOL` 的日收益相关性是多少？** 结合 `Q1/Q2` 与 `N2` 结果，下一阶段（Phase 12-B，接入数据 Agent 的 `2020~2022` 早期历史）最值得带去盲测的锁定候选名单是什么？
