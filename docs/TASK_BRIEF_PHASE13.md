# 阶段十三任务书：双线并行（AI 线升级 + Q1_GUARD 只读模拟盘）

- **项目**：`crypto_xs_quant`（个人约 10,000 USDT 账户，数据预算 0 元）
- **基线提交**：Phase 12-B 验收基线 `a93a9eda`（`1173 passed`，活跃代码 Ruff 0 警告）
- **本轮定位**：**双线并行推进**，在严格守住防泄露与实盘安全底线的前提下，同时完成：
  1. **A 线（研究升级 — Phase 13-A）**：基于本地已有的 `data_ext/` 维度，围绕 Phase 12-B 暴露的独立 AI 线三大短板（LUNA 接飞刀、高换手手续费损耗、小币池高种子方差），在**新立规的 `2021-03-01 ~ 2026-05-31` 开发验证窗（21 个等长 3 月折）**上做 4 组事前锁定、零网格搜索的受控消融。**`2026-06-01 UTC` 起数据永久封存，本阶段绝对禁止读取。**
  2. **B 线（工程落地 — Phase 13-B）**：为 Phase 12-B 唯一总冠军 **`Q1_GUARD`** 搭建 **100% 只读、零私钥、零下单接口**的真实前瞻模拟盘运行器（`src/paper/`），以封存的 **`2026-12-01 UTC` 起真实行情**跑通首次前瞻回放，并同步采集实时 `bookTicker` 盘口价差，对照验证常规 Taker 账本与小资金分批 Maker 账本的真实成交率与费率节约。

---

## 0. 全局铁律（执行前先核对）

1. **先打 `AGENTS.md` 制度补丁**：按 `docs/PHASE13_AGENTS_PATCH.md` 将「`2026-06-01+` 新模型盲测封存」与「`2026-12-01+` 实盘前瞻封存」写入 `AGENTS.md` 长期制度，并作为首个提交落地。
2. **严守两道时间封存红线（代码硬断言）**：
   - **A 线（Phase 13-A）**：所有读取、特征构建、训练、早停、回测与诊断**严格截止于 `2026-05-31 23:00 UTC`**（`DEV_SEALED_FROM = 2026-06-01 00:00 UTC`）。任何尝试读取 `>= 2026-06-01` 的行为必须直接 `raise ValueError`。
   - **B 线（Phase 13-B）**：`Q1_GUARD` 的 AI 模型权重**严格使用 `<= 2026-11-30` 训练冻结的权重**，禁止在 `2026-12-01+` 数据上做任何重训、早停或参数修改；模拟盘仅做只读前瞻推理与账本记录。
3. **锁定区零改动 & AST 隔离不可破坏**：
   - `src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py` 与本地 `data/` 一行不动。
   - **关键架构约束**：`tests/test_data_ext_isolation.py` 禁止 `src/indep_ai/` 直接 `import src.data_ext`。因此 A 线所需的新增 `data_ext/` 维度（`um_premium_index_1h`、`um_index_price_1h`、`metrics_5m` 小时微结构聚合）**必须通过 `src/joint/data_ext_adapter.py` 导出到 `outputs/` 下的只读 parquet 面板**，`src/indep_ai/` 只读该面板，绝不跨界导入 `src.data_ext`。
   - 所有新增开关默认关闭，旧配置跑出结果与 `a93a9eda` 逐位一致。
4. **严格执行顺序（先安全/基础设施，再双线执行）**：
   - Step 1：合并 `AGENTS.md` 封存补丁 + 新增代码级封存断言与单元测试。
   - Step 2：**B 线优先落地（约 25% 工时）**——完成 `src/paper/` + `scripts/run_paper_q1_guard.py` + AST 安全测试（零私钥/零下单端点）+ 跑通 `2026-12-01 ~ 当前最新闭合小时` 的 `Q1_GUARD` 首次真实前瞻模拟盘回放。
   - Step 3：**A 线研究消融（约 75% 工时）**——扩展 `data_ext_adapter.py` 导出带 `DEV_SEALED_FROM` 封存断言的 2020-01 ~ 2026-05-31 面板与微结构扩展面板，依次运行 `P13_BASE`、`P13_F1`、`P13_F2`、`P13_F3` 四组受控实验并生成统一对比报告。

---

## 1. 规格书清单

| 文件 | 覆盖范围 |
| :--- | :--- |
| `docs/PHASE13_AGENTS_PATCH.md` | `AGENTS.md` 永久数据切分与盲测封存条款补丁 |
| `docs/PHASE13A_AI_UPGRADE_SPEC.md` | A 线：AI 线特征/币池/接飞刀防线/模型升级完整规格（21 折开发窗，零网格搜索） |
| `docs/PHASE13B_PAPER_RUNNER_SPEC.md` | B 线：`Q1_GUARD` 只读模拟盘与分批 Maker 盘口观测运行器规格（`2026-12-01+`） |

---

## 2. 停机止损条件（任一触发即停并汇报，禁止私自绕过）

1. `data_ext` 导出面板在 `2020-01 ~ 2026-05` 范围内出现时间戳越界（`>= 2026-06-01`）或与 Phase 12-B 重叠窗校验失败。
2. `P13_BASE` 在 `2021-03 ~ 2022-10` 子区间与 Phase 12-B `B_A3` 趋势严重背离（排除起点差 1 个月的合理差异后，如账本核算误差 `> 1e-10` 或因果泄露测试失败）。
3. `src/paper/` 中出现任何私有鉴权头（`X-MBX-APIKEY`）、签名函数或交易下单路径（`/fapi/v1/order`、`/api/v3/order` 等）。
4. `Q1_GUARD` 模拟盘在 `2026-12-01` 前瞻窗出现未知符号报错、保证金核算误差 `> 1e-10` 或无法复现已有 `Q1_GUARD` 信号口径。

---

## 3. Gate 1 与交付验收清单

提交前必须全部满足：
- [ ] `uv run pytest -q` 全量绿灯（含新增 `tests/test_phase13a_ai_upgrade.py` 与 `tests/test_phase13b_paper_runner.py`，且 `tests/test_data_ext_isolation.py` 与 `tests/test_anti_leakage.py` 全绿）。
- [ ] `uvx ruff check --select F,E9,B src/ scripts/ tests/` 零警告。
- [ ] A 线报告入库：`reports/indep_ai/phase13a_ai_upgrade/comparison.md` 与 `comparison.json`（含全窗 21 折 + 3 个时代分段 + 519/LUNA/FTX 切片 + 5 档成本 + 种子方差 + 与 `T3_ASVOL` 相关性）。
- [ ] B 线报告入库：`reports/paper/q1_guard_status.md` 与 `reports/paper/q1_guard_catchup_summary.json`（含 `2026-12-01 ~ 当前` 双账本对比：Taker 基准 vs 分批 Maker 模拟、实测盘口价差统计、保证金率与杠杆曲线摘要）。
- [ ] `PROGRESS.md` 与 `AGENTS.md` 同步更新；`outputs/` 与 `data_ext/` 大文件绝不入库。
