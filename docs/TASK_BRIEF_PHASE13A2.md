# 阶段十三-A2 任务书：AI 线三点精准手术 + 模拟盘显示瑕疵修复

- **项目**：`crypto_xs_quant`（个人约 10,000 USDT 账户，数据预算 0 元）
- **基线提交**：Phase 13 提交 `b52ccb76`（`1307 passed, 1 skipped`，活跃代码 Ruff 0 警告）
- **本轮定位**：基于 Phase 13-A 暴露的两个精准病灶（2024–2026 体制漂移 + 尾部山寨稀释；`cs_rank_gauss` 量纲放大导致 230× 换手爆炸），在**完全相同的 21 折开发验证窗（`2021-03-01 ~ 2026-05-31`，严格封存 `2026-06-01+`）**上做 **3 组受控消融（零网格搜索）**，并顺手修复 Phase 13-B 模拟盘 `reporter.py:218` 的收盘价显示小瑕疵。

---

## 0. 全局铁律（执行前先核对）

1. **严守 `2026-06-01+` 盲测封存红线**：
   - 本轮所有面板复用 Phase 13-A 已导出且通过封存断言的 `outputs/p13a_dev_panels/`（`max(timestamp) <= 2026-05-31 23:00 UTC`），**绝对禁止读取 `2026-06-01` 及之后任何字节**。
2. **零回归与默认关闭原则**：
   - 所有新增开关（`folds.rolling_fit_months`、`universe.train_tier_weights`、`window.extended_feature_groups`、`trading.signal_mode: cs_zscore`）默认关闭或保持原默认行为，Phase 9–13A 所有既有配置与入库汇总必须逐字节复现。
   - 锁定区（`src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py`）与 AST 隔离测试（`tests/test_data_ext_isolation.py`）保持 100% 绿灯。
3. **每组正式实验只跑一次，零调参**：
   - 全部常数（24 个月滚动窗、分层权重 `1.0 / 0.3`、精简 14 维扩展特征、`cs_zscore` 门槛 `1.0 / 0.25`）已在 `docs/PHASE13A2_SPEC.md` 事前锁定，看到结果后不得改阈值、换权重、换种子或追加实验。

---

## 1. 工作清单（按顺序执行）

1. **小修复（约 10% 工时）**：修复 `src/paper/reporter.py` 中 AI 腿未平仓持仓的 `last_price` 显示口径（从「最后一次成交价」改为「窗口期末最新市场收盘价」），补 1 个单元测试并重生成 `reports/paper/q1_guard_status.md`（不修改账本逻辑，权益与 PnL 逐位不变）。
2. **AI 线三点手术代码实现与单测（约 40% 工时）**：按 `docs/PHASE13A2_SPEC.md` 在 `src/indep_ai/` 现有模块内新增 4 个默认关闭开关，并编写 `tests/test_phase13a2_precision_upgrade.py` 验证滚动窗边界、分层权重传递、特征组筛选、截面 Z-score 状态机与零回归。
3. **三组正式消融与统一对比报告（约 50% 工时）**：依次运行 `P13A2_S1`、`P13A2_S2`、`P13A2_S3`（每组只跑一次），生成 `reports/indep_ai/phase13a2_precision_upgrade/comparison.md` 与 `comparison.json`（横向并列 `P13_BASE` / `P13_F1` / `P13_F3` 与 `P13A2_S1` / `S2` / `S3`）。

---

## 2. Gate 1 与交付验收清单

提交前必须全部满足：
- [ ] `uv run pytest -q` 全量绿灯（含新增 `tests/test_phase13a2_precision_upgrade.py` 与 `tests/test_phase13b_paper_runner.py` 新增用例）。
- [ ] `uvx ruff check --select F,E9,B src/ scripts/ tests/` 零新增警告。
- [ ] 入库报告：`reports/indep_ai/phase13a2_precision_upgrade/comparison.md` 与 `comparison.json`（含 21 折全窗、三段时代拆解、519/LUNA/FTX 切片、与 `T3_ASVOL` 相关性、空仓率、换手与特征重要性 Top-15、7 项事前登记晋级判定）。
- [ ] 入库更新：`reports/paper/q1_guard_status.md`（仅修正 AI 腿 `last_price` 显示，双账本权益/PnL 与上轮逐位一致）及 `PROGRESS.md`。
