# TASK_BRIEF_PHASE11.md — Phase 11 执行任务简报

- **对应规格书**：`docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md`
- **基准提交**：`5e6335aa1ed8d96ac78ba70c475c06f68fa1fdbe`
- **目标**：零新下载完成三件 P0 主线任务（`T3_ASVOL` P0 审计、`R_B2` 预测集成 × 资金费过滤 2×2 归因、`R_N3` 30 万参数 TCN 配对）+ 三项核心只读诊断（`A0` 费率分桶归因、预测幅值与死区拦截率、6 相位均值汇总），用统一口径收口。

---

## 1. 建议新增/修改文件清单

| 类型 | 路径 | 职责 |
| :--- | :--- | :--- |
| 规格书（入库） | `docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md` | 本阶段事前锁定规格 |
| 简报（入库） | `docs/TASK_BRIEF_PHASE11.md` | 本任务简报 |
| 纯规则审计 | `src/portfolio/audit_p11.py`（或复用 `audit_p0.py` 工具函数） | `T3_ASVOL` 基准复现、OI 前 1/2/3 事件屏蔽重放（自身窗口 + 共用 T3 窗口）、CTA/Carry 利润归因 |
| 纯规则脚本 | `scripts/run_phase11_rule_audit.py` | 命令行入口（支持 `--smoke-test`），输出 `reports/portfolio/phase11_t3_asvol_audit/` |
| AI 引擎扩展 | `src/indep_ai/backtester.py`、`src/indep_ai/pipeline.py`、`src/indep_ai/report.py` | 新增默认关闭开关 `trading.funding_filter_24h_cap`、原始预测等权集成校验与入口、费率分桶与死区诊断指标 |
| AI 配置（入库） | `configs/indep_ai/p11_ai_a1_rb2_ens.yaml`、`p11_ai_a2_rb2_fund.yaml`、`p11_ai_a3_rb2_ens_fund.yaml`、`p11_ai_r_n3_tcn300k.yaml` | 全部事前锁定配置（另附 6 个新增 LightGBM 种子预测生成命令/配置） |
| AI 对比脚本 | `scripts/compare_phase11.py` | 汇总 `A0~A3`、`R_N2 / R_N3`、配对 Bootstrap、冲击日与 `2026-08-19~22` 附录、`2024-09-01` 活跃期诊断、`T3_ASVOL` 互补性 |
| 单测（入库） | `tests/test_phase11_dual_audit.py` | 覆盖全部 Gate 1 因果/边界/隔离/零回归断言 |

---

## 2. 执行顺序（严格按序推进）

1. **接手核查**：检查 `git status`、`AGENTS.md`、`PROGRESS.md` 与本地 `data/`、`outputs/` 现状；核对 `outputs/p10_ai_r_b2_lgbm/` 与 `outputs/p10_ai_r_n2_tcn100k/` 预测文件是否存在且签名完整（缺则按原锁定配置重建）。
2. **实现与 Gate 1 冒烟**：
   - 先落代码与 `tests/test_phase11_dual_audit.py`；
   - 跑合成数据冒烟（规则审计 + AI 集成 + AI 资金费过滤 + `R_N3` 合成冒烟）；
   - 跑全量 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B` 确认零告警、零回归。
3. **CPU 批（先跑快任务，约 10 分钟内）**：
   - 跑 `scripts/run_phase11_rule_audit.py`（`T3_ASVOL` P0 深度审计）；
   - 生成 `R_B2` 新增 6 个 LightGBM 种子预测：`[1042, 2024, 3026]`、`[2042, 3024, 4026]`；
   - 跑 `A0` 核对 + `A1`（集成）+ `A2`（8 bps 资金费过滤）+ `A3`（集成 + 过滤）完整 5 档成本与 6 相位重放，同步输出 `A0` 资金费分桶只读表。
4. **GPU 单卡独占批（约 2.2 小时）**：
   - 确认无其他 GPU 进程后，独占 RTX 3060 6GB 跑 `p11_ai_r_n3_tcn300k`（3 种子 `[42, 1024, 2026]`），记录各折训练/验证损失、最佳 epoch、显存峰值与耗时。
5. **统一对比与收口**：
   - 跑 `scripts/compare_phase11.py`，产出 `reports/indep_ai/phase11_dual_audit/comparison.md` 与 `comparison.json`；
   - 再次运行 `uv run pytest -q` 与 `uvx ruff check --select F,E9,B` 确认最终状态全绿；
   - 更新 `PROGRESS.md`（倒序追加 Phase 11 完整记录），确保大文件留在 `outputs/` 不入库。

---

## 3. 收工汇报必须逐项回答的 5 个问题

1. **`T3_ASVOL` 去除最大 2 次和 3 次 OI 事件后**（分别列出自身窗口与共用 `T3` 窗口），还保留多少净收益、净夏普、日线/小时回撤与各支柱贡献？CTA 前 5 笔/前 5 币种与 Carry 2025 vs 2026-01~11 拆解结果如何？
2. **`A1` 是否降低跨种子随机性并保住净夏普？`A2` 少付的资金费是否足以覆盖放弃的价格收益？`A3` 是否存在额外交互？** 结合 `A0` 的 4 档资金费分桶表，说明 `-16.7%` 资金费拖累究竟来自尾部尖峰还是日常持仓。
3. **`R_N3` 与 `R_N2` 的预测（RankIC）和真实交易（净夏普、换手、杠杆）分别如何变化？** 扩大到 30 万参数的时间与显存成本是多少？结合预测幅值与 `±20 bps` 死区拦截率诊断，判断瓶颈在模型容量还是信号映射。
4. **哪些组完整通过 7 项 AI 有效基线检查？未通过组具体卡在哪一项？** 同步对照 6 相位均值/极值，逐组给出「继续 / 证据不足 / 停止」结论。
5. **在规则最大回撤期（`2024-03-05 ~ 06-16`）和主要冲击（含 `2026-08-19 ~ 22` 附录）之外，AI 的表现能否跨种子复现？** 当前是否有足够依据另立统一账户联合实验，还是应转入下一阶段的免费历史扩容与映射重构？
