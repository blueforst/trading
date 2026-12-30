# Phase 33 修订 01（`P32-FIX` + 工程可靠性加固）：统一修复 Phase 32 两份复核单查实的全部问题

- **版本**：`v1.1-amendment-01`（合并 `PHASE32_AUDIT_FOR_RESEARCH.md` 统计/归因 5 项 + `PHASE32_ENGINEERING_AUDIT.md` 工程可靠性 P0/P1/P2 全部 8 项）
- **日期**：2026-12-30
- **核验基线**：`main @ d3f35b2`（研发团队已逐行核验源码并实跑 `audit_phase32.py` 完整复现全部 13 条提示与 5 项归因缺陷）
- **对历史策略结论的影响**：**零影响**（不改 Phase 32 交易账本与夏普、**维持 `Q_v3` 卫冕**、继续封存盲测区、**无需重训任何模型**）
- **预计额外耗时**：约 **45 分钟纯 CPU**（仍稳落在 Phase 33 的 **8.0 小时硬上限**内；若 Phase 33 尚未过最终 Gate 1 v4 则并入 `feat/p33-smallcap-perp-maker` 一起收口，否则补提交后重跑 Gate 1 v4）

---

## 一、研发团队正式裁定与勘误（写入 `docs/PHASE33_REGISTER.md` 修订 01）

1. **暂停引用以下 Phase 32 旧诊断读数，直至本修订输出 `comparison_p32fix.{md,json}`**：
   - `head_squeeze` 旧读数 `AUROC 0.751 / Brier 0.138 / Lift 3.175`（`compare_p32.py` 误用绝对收益 `y_true`，正例虚增 2,697 个）；
   - Track 1B 触发日总敞口变化 `-5.6% / -11.4%` 与 `notional_cut`（`.any(axis=0)` 退化为全窗平均且重复乘比例）；
   - Track 1B 四行为组当日/次日/完整段归因表（跨日右端点重复计平仓费，四组之和比 365 日净值多计 `+43 ~ +58 bp`）。
2. **措辞与历史勘误（不改写历史入库原件）**：
   - Track 2 结论改称**「本次门控未证明优于统一减空（`M3 − CTRL = -0.073 [-0.241, +0.222]`、`M3 融合 − CTRL 融合 = +0.011 [-0.191, +0.122]` 均跨零）」**；
   - **TCN 混合指纹勘误**：`p32_tcn_ca` 实际有两套输入指纹——每组首种子 `[42, 1024, 2026]`（63 折）为 `aebe5d64…`，其余 6 种子（126 折）为 `a9612c31…`，系训练中途修正 `backtester.py:665-675`（TCN 关闭路径的 2 行切片）而进程按种子重读磁盘源码所致。**更正 `PHASE32_REGISTER.md` 追加 2 表述、冻结旧 `p32_tcn_ca` 缓存不作自动续跑基线、并在只读核验中记录差异仅涉及关闭路径（无需重训、严禁改写历史指纹消除告警）**；
   - **小资金组范围勘误**：Phase 32 的 12 个小资金格声明只评 `g2` 却实际跑了 `g1/g2/g3`（门禁仍读 `g2`），原样保留旧记录并在 Phase 33 严格令运行器遵循声明组。
3. **对 Phase 33 主线的影响**：Track 1（`Q_v3_perp` / `exchange_filters.py` / 千 U 币安过滤）、Track 2A（`exclude_top_adv_k` / `n_eff=4`）与 Track 2B 的 `short_weight_scale` / `tcn_ca cs_zscore` **均不受影响**；仅 `p33_asym_sqgate_orth` 必须采用修复后的残差标签与去均值后空头约束。

---

## 二、Part A · 评估与归因 5 项修复（来自 `PHASE32_AUDIT_FOR_RESEARCH.md`）

1. **修复 1 · 挤空分类改用 `table.y_residual`（`src/joint/compare_p32.py:475-514`）**：
   - 按 `(fold, timestamp, symbol)` 对齐 `squeeze_probs_<group>.parquet` 与开发样本表，直接取训练侧未截尾的 **`table.y_residual`**（保留 `y_true` 供其他模块用）；
   - **逐折断言**有效数与正例数与 `reports/indep_ai/p32_mlp_asym_ls/summary.json` 的逐折 OOS 记录严格一致，三组合计回到 **`229,433` 样本 / `14,662` 正例（`6.39%`）**；
   - 重算每组与跨组中位 `AUROC / Brier / Lift / 分桶校准`，另报**实际空头候选子集**诊断；新增合成回归测试（绝对收益 9%、截面均值 4.25%、残差 4.75%、`mup=10%` → 断言标 `0`）。
2. **修复 2 · 暴跌触发日敞口掩码与 `notional_cut`（`src/indep_ai/cells.py:5534-5595`）**：
   - 删除 `_p32_gross_on_days` 中错误的 `.any(axis=0)`，构造与账本等长的逐小时布尔向量（完整 365 天断言恰为 `8,760` 小时），分别报告**触发日名义均值**与**总敞口均值（`gross_notional / equity`）**；
   - `notional_cut` 改为直接记录调整前后名义之差 `abs(weight_before - weight_after) * equity_dec`，区分订单复核前计划缩减与最终成交变化；
   - 新增 48 小时合成回归测试（前 24h 触发敞口 `1.0`、后 24h 非触发敞口 `5.0` → 断言返回 `1.0` 而非 `3.0`）。
3. **修复 3 · 持仓段左闭右开与逐日对账（`src/indep_ai/cells.py:5401-5531`）**：
   - `p32_leg_pnl` 入口判空窗口 `if b <= a: return 全零`；平仓手续费严格使用不重计边界（如 `a < hours[closing] <= b` 且 `b > a`），杜绝第 24h 平仓在次日空窗口重复计费；
   - 在 365 个触发日上对 `REGIME_D` 跑**逐组、逐日四行为组之和 vs 当日权益增量对账**，对重复采样的 `full` 段标注「按触发事件采样，非账户累计损益」；
   - 新增合成回归测试（价格不变、0h 开仓收 `0.08`、24h 平仓收 `0.08` → 当日 `0.16`、次日 `[24, 24)` `0.0`、整段 `0.16`）。
4. **修复 4 · 去均值前后空头隔离核验（保护 Phase 33 `p33_asym_sqgate_orth`）**：
   - 统计 Phase 32 `M3 (sqgate)` 与 `CTRL (unif_short)` 在去均值前缩放负预测导致的**实际翻号次数**，补报两者实际**日均空头敞口、尾部时段敞口、正常日空头盈利保留率与多头敞口变化**；
   - Phase 33 Track 2B 的 **`p33_asym_sqgate_orth`** 强制改在 **`cs_demean` 之后、仅对空头目标权重做只减不增约束**（与 `short_weight_scale` 同位置，零截面均值漂移、零多头误翻号），并配实际空头敞口匹配对照，独立命名不覆盖 Phase 32 旧格。
5. **修复 5 · 单位与日期口径统一 + 修订报告落盘（`src/joint/compare_p32.py:744-755`）**：
   - `_trigger_day_delta` 区分「日收益率直接相加（`-220.41 bp`）」与「乘日初净值的初始净值贡献（`-208.38 bp`）」，绝不混称；所有硬编码「363 日 / 非 V 续跌日」更正为「**365 触发日（153 V 日 + 212 非 V 触发日）**」；
   - 保留原 `reports/joint/phase32_arch_breakthrough/comparison.{md,json}` 不覆盖，将修订重算输出为 **`reports/joint/phase32_arch_breakthrough/comparison_p32fix.{md,json}`**（附修订前后逐项对比表）。

---

## 三、Part B · 工程可靠性 P0 / P1 / P2 加固（来自 `PHASE32_ENGINEERING_AUDIT.md`，同步保护 Phase 33+）

> **先写失败用例、再修实现**：以下每一项均须在 `tests/test_phase33_smallcap.py`（或新增 `tests/test_phase32_hardening.py`）补齐故障复现回归用例！

1. **P0-1 · 单次训练指纹锁定 + 成员一致断言（`src/indep_ai/pipeline.py`）**：
   - 单次运行启动时一次性计算输入指纹并传入所有种子/折；集成组装前强断言**同一次运行全部 9 个成员种子的 `fold_cache.fingerprint` 严格完全一致**（拒绝混合指纹发布！）；
   - 规则纪律：以后严禁在训练进程运行中途修改仓库任何 `.py` 源码。
2. **P0-2 · 退化核对失败与缺证必须 Fail-Closed 阻断（`scripts/run_phase32_cells.py` / `src/joint/compare_p32.py` 及 Phase 33 全部新脚本）**：
   - 前置核对（如 `tranche1_check`、`carry_zero_check`）每次执行都核验完整预期组集合、全部基线列、行数与数值，失败/缺失/基线变动时**无条件阻断后续格（即使原命令重试或显式指定单格）**；
   - 正式报告入口（`compare_p32.py` 与 `compare_p33.py`）消费的每一个格均须校验完成标记与 SHA-256（拒绝 `incomplete / quarantined` 格），缺任一必需训练场/派生格/核对失败时**严禁输出正式判定（退非零且保留上一版正式报告）**；
   - `scripts/run_phase32_fast_fit_record.py`（及后续所有对账记录器）在 `pkl_compared != True`、字段缺失、对账失败或计时种子不全时**禁止标 `ALL IDENTICAL` 且必须退出非零**。
3. **P0-3 · 写格单写者互斥与原子落盘（`src/indep_ai/cells.py` & `src/indep_ai/eval_common.py`）**：
   - 同一格 / 同一输出目录加互斥锁（独占创建 `.lock` 文件），全部产物（含明细 CSV/Parquet、汇总、快照与完成标记）先写入独立临时目录并记录明细哈希，最后原子切换落盘，彻底杜绝并发双写混搭；`eval_common.py` 双文件报告写入采用临时文件 + `os.replace` 原子替换。
4. **P1-1 · 折缓存必检必需数组（`src/indep_ai/pipeline.py:2157-2199, 2458-2462`）**：
   - 按 `model.kind` 与 `select_by_trade` 显式声明 NPZ 必需数组清单（如 `mlp_asym_ls` 必含 `squeeze` 与 `squeeze_alt`，且值有限并落在 `[0, 1]`、长度与摘要相符）；缺数组或校验失败一律判 cache miss 拒绝复用，集成阶段缺任一成员概率直接报错不静默省略。
5. **P1-2 · 按唯一主键对齐预测相关/偏秩相关 + 完整日历封存核验（`src/joint/compare_p32.py` 及 `compare_p33.py`）**：
   - 预测两两相关与 18 格偏秩相关一律按 `(group, fold, timestamp, symbol)` 唯一主键对齐（拒绝缺键/重键/非有限值），强断言恰齐 18 格才出判决；新增**跨文件打乱同时点合约行序**回归测试（乱序后相关与偏秩相关逐位不变！）；
   - 封存日历核验逐组、逐档校验**全部 `1,918` 天完整开发日历**（拒绝空序列、缺日、重复、乱序、任意位置越界 `≥ 2026-06-01`，绝不只看 `dates[-1]`！），新增 `[2026-06-01, 2026-05-31]` 与空序列失败回归测试。
6. **P2 · 运行器严格遵循声明组范围（`src/indep_ai/cells.py`）**：
   - 当格配置声明 `groups = ("g2",)` 时，重放循环只跑指定组、只写指定组；若 Phase 33 小资金格需要全 3 组则显式声明 `("g1", "g2", "g3")`，确保配置声明与实际落盘 100% 一致。
