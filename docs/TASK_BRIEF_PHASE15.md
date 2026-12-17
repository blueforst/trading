# 阶段十五（v2 更新版）任务书：纯规则新支柱 `CS_BASIS` + 多任务 MLP 扩容与 5 分钟时序验证

- **项目**：`crypto_xs_quant`（个人约 10,000 USDT 账户，数据预算 0 元）
- **基线提交**：Phase 14 验收基线 `c348f237`（`1377 passed`，活跃代码 Ruff 0 新增警告）
- **版本说明**：本版任务书已融合《Phase 15 ｜ 多任务 MLP 扩容与 5 分钟数据验证》路线图，替换此前未发送的旧版阶段十五包（`G2-P72` 72H 周期实验顺延至阶段十六，本轮聚焦回答「容量扩容」与「5 分钟原始轨迹」两个核心问题，同时保留纯 CPU 的纯规则新支柱 `CS_BASIS` 并行落地）。

---

## 0. 全局铁律（执行前先核对）

1. **三段封存红线不可逾越**：
   - 仅使用 **`2020-01-01 ~ 2026-05-31 23:00 UTC`** 开发验证池，优先复用 `outputs/p13a_dev_panels/panel` 与 `outputs/p13a_dev_panels/aux_panel`；所有数据入口显式传入 `sealed_from = DEV_SEALED_FROM`（`2026-06-01T00:00:00+00:00`），断言行情、特征、标签终点与结算时刻均严格早于封存边界。
   - `2026-06-01 ~ 2026-11-30` 继续封存，本轮不新增解封入口；`2026-12-01+` 仅原 `Q1_GUARD` 模拟盘按原约定运行，本轮零改动。
2. **锁定区与分支隔离**：
   - `src/data/`、`src/judge/`、`configs/base.yaml`、`configs/spot.yaml`、`configs/metrics.yaml`、`tests/test_anti_leakage.py` 一行不动。
   - 原始 5 分钟数据（`metrics_5m`）**必须经 `src/joint/data_ext_adapter.py` 导出为开发产物**，AI 侧 `src/indep_ai/` 与纯规则新分支 `src/basis_ls/` 绝不直接导入 `src.data_ext` 或 `src.joint`（AST 隔离 100% 绿灯）。
   - 全部新增开关默认关闭，旧配置与 28 维 `G2-P` 逐字节复现。
3. **算力与续跑纪律（重要工程优化）**：
   - 上轮 `G2-P`（9.6k 参数）单组耗时近 4 小时，主要瓶颈是小批量 CPU→GPU 搬运。**第一批 MLP 须在保持确定性与数学等价的前提下，将单折特征/标签张量整块常驻显存（仅约 25–50 MB）并在 GPU 侧切片**，大幅压缩 756 次拟合耗时。
   - 正式运行前先用合成数据测显存与吞吐，按折落盘完成标记与输入哈希（支持断点续跑）；**禁止按中途收益好坏提前停掉某一组**。

---

## 1. 三步执行顺序（严禁跳步）

### Step 1（基础设施与纯规则新支柱 `CS_BASIS`，CPU 优先）
1. **代码预检与前置改造（`src/indep_ai/`）**：
   - 解除 `models_mlp.py` 与 `pipeline.py` 对 28 维输入宽度的硬编码，统一读取真实输入宽度（绝不静默截列），用实际可训练张量元素总数核对参数量；
   - 补全**同口径训练曲线**：每轮结束在关闭 Dropout 的评估模式下，同时记录拟合段与验证段的**主任务 Huber 损失**（外加各辅助头损失、总损失、最佳轮、耗时、显存峰值）；
   - 跑通 28 维 / 34 维 / 全缺失列 / 未来扰动单测。
2. **A 线：纯规则新支柱 `CS_BASIS`（CPU，约 15% 工时）**：
   - 按 `docs/PHASE15A_CS_BASIS_SPEC.md` 实现 `src/basis_ls/` 并运行 `R15_B1` / `R15_B2` / `R15_B3`，交付 `reports/basis_ls/phase15a_cs_basis/comparison.{md,json}`。

### Step 2（B 线第一批：多任务 MLP 容量 × 6 维 5m 聚合交叉对照，GPU）
- 按 `docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md` 第 2 节，只读复用 `M0`（`G2-P`，9,637 参数），顺序运行 **`M1`（31,557）、`A0`（10,213）、`A1`（32,709）、`M2`（112,261）** 四组实验（各 21 折 × 9 种子，共 756 次拟合）。
- 同步在 CPU 上输出 `metrics_5m` 入池后（按月、通道、拟合/测试、Top-20 及 UTC 00 时点）的真实非空覆盖率报告。

### Step 3（B 线第二批：原始 5 分钟 288 槽双分支因果 TCN 对照，GPU）
- 按 `docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md` 第 3 节，经 `src/joint/data_ext_adapter.py` 导出按月分区的开发期 5m 时间网格产物（严禁把小时表复制 12 次），通过时间边界、绝不跨缺口差分、同小时交换不变/可变性单测后，顺序运行 **`S0`（零分钟分支）、`S1`（小时均值抹平）、`S2`（完整 288 槽轨迹）** 三组对照（共 567 次拟合）。
- 生成总对比报告 `reports/indep_ai/phase15b_mlp_5m/comparison.{md,json}`，并在首页用一页摘要直接回答四个核心研究问题（欠拟合证据、6 项聚合特征净增益、288 槽原始路径 vs 小时均值、去留与提名结论）。

---

## 2. Gate 1 与交付验收清单

- [ ] `uv run pytest -q` 全量绿灯（含新增 `tests/test_phase15a_basis_ls.py` 与 `tests/test_phase15b_mlp_5m.py`，覆盖动态输入宽度、同口径损失曲线、5m 时间边界/不跨缺口差分/同小时交换单测、AST 隔离、封存断言与账本恒等式）。
- [ ] `uvx ruff check --select F,E9,B src/ scripts/ tests/` 零新增警告。
- [ ] 入库报告完整：`reports/basis_ls/phase15a_cs_basis/comparison.{md,json}` 与 `reports/indep_ai/phase15b_mlp_5m/comparison.{md,json}`，`PROGRESS.md` 同步更新；模型权重、原始行情与 `outputs/` 大文件绝不入库。
