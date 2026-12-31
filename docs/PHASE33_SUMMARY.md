# Phase 33 一页总结 — 千 U 级纯永续实盘化与小资金专属增益（含 2026-12-31 两轮正式退回返工）

分支 `feat/p33-smallcap-perp-maker`（起点 `main = d3f35b2`，含 Phase 32 合并）；研发团队 2026-12-31 两次裁定 **REJECT（拒绝合入 `main`）**——第一轮返工单（`PHASE33_REWORK_TICKET`）R1 ~ R4 与修订 01 Part B 六项、第二轮返工单（`PHASE33_REWORK_TICKET_V2`）P0-1 ~ P0-4 / P1-1 ~ P1-4 / 第三节三项已在同一分支全部修复并重新过检；**仍未合并 `main`**，推送后等待复验。全部纯 CPU、零 GPU 重训、零调参、每组正式实验只跑一次，只用既有开发与内部验证池（右边界 `2026-05-31 23:00 UTC`）；封存盲测区（`2026-06-01` 起）、实盘前瞻封存区（`2026-12-01` 起）与 `outputs/paper_*` 零字节读取，零外网请求；`src/cta/`、`src/carry/`、`src/oi_rev/`、`src/judge/`、`src/paper/` 零改动，历史入库报告零改写（任务书点名重建的 `comparison_p32fix` 与本阶段 `comparison` 除外），Track 2A/2B 十格 `summary.json` 未覆写。

## 直答四问（二次返工后的 `reports/joint/phase33_smallcap_perp/comparison.md`）

| 问题 | 答案 |
|:---|:---|
| ① 纯永续 3 支柱（砍 Carry） | 5Y $1k 连续 2.091 → 1.867（Q_v3 → Q_v3_perp，ΔSharpe -0.224），近期 2.443 → 2.353；5Y $1k `binance_usdm` 0.08% 档 2.054 → 1.836，最低保证金率 37.9% → 66.4%，降杠杆 9 → 0 次，Carry 腿净利 329.3483 → 0.0000（U，账本计价货币、跨组中位；砍掉 Carry 少赚但保证金充裕度大幅提升、零降杠杆）。 |
| ② 千 U 币安逐币过滤器代价 | 5Y $1k Q_v3 连续 2.091 → `binance_usdm` 2.054（过滤损失 -0.037）；Q_v3_perp 连续 1.867 → `binance_usdm` 1.836、VIP0 Maker 1.937；`binance_usdm_u10` 压力档 Q_v3 2.095 / Q_v3_perp 1.806。AI 腿被拒名义占比（$1k 0.08%）Q_v3 6.73% / Q_v3_perp 7.52%，u10 档 7.58%；CTA BTC 入场被 `minNotional` 拦下（`blocked_entries`）5Y $1k Q_v3 中位 46 笔 / Q_v3_perp 53 笔；逐币卡单见「逐币过滤」表（BTC $100 / ETH $20 门槛下各腿 `all_fills_below_min` 与 `blocked_entries` 分列、AI 腿统计来自 `DiscreteExecution.symbol_stats()`）。 |
| ③ Track 2 遗产 | `K_SC_AI33` 通过者 无（`p33_ai_ex_top5` / `p33_ai_conc_neff4` / `p33_ai_ex_top5_conc` / `p33_ai_no_halfstep` / `p33_ai_short80_regd` 受检，42 项检查项数 = 登记方案应检项数）；`p33_tcn_zscore` 0.08% 净夏普 0.757（门槛 1.00，不过线）；`p33_asym_sqgate_orth` 对匹配对照 +0.012 [-0.166, +0.109] 跨零、对现役基准 -0.351 [-0.924, +0.116] 跨零；50/50 融合 `p33_blend_asym_orth_regd` 对现役基准 `p33_ai_base_sc`（跨组中位之差）-0.023 [-0.405, +0.378] 跨零，逐组 ΔSharpe g1 +0.137 [-0.319, +0.605] / g2 +0.084 [-0.367, +0.545] / g3 -0.349 [-0.800, +0.094]（对单腿对照只作附注 +0.341 [-0.122, +0.838] 跨零）；`p_sq_orth` 对 `p_sq` 的全量 OOS AUROC 0.577 对 0.777、空头候选子集 0.567 对 0.752；`p33_asym_sqgate_orth` 的空头预测行平均门控因子 0.9899（只缩 1.01%：残差尺度远小于 1、除以 `1 − τ_k` 后落在单位区间的比例极小——尺度说明见正交化一节）。 |
| ④ 千 U 最优配置 | Track 2 无候选过 `K_SC_AI33` → 无 `Q_v3_perp_sc` 联合运行；`K_SMALLCAP_JOINT33` 五项通过 2 / 5（通过项 [2, 3]；逐项 PASS / FAIL 见门槛一节）；累计修正保守夏普 Q_v3_perp 对 Q_v3 0 胜 / 24 负（24 格，资不抵债组 0、不可裁决 0）。千 U 档不立档 `Q_v3_sc`；下一步建议：保留 `Q_v3` 机构口径不变；千 U 档是否以 `Q_v3_perp` 单独立档待研发团队裁定。 |

## 联合账户（跨组中位 0.08% Taker；返工后 16 场矩阵全部重跑）

| 场 | 窗口 | 策略 | 资金/档 | 0.08% | 0.02% VIP0 Maker | 最低保证金率 | 降杠杆次数 | 累计修正保守夏普 |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|
| 连续 | 近期 913d | `Q_v3` | 连续 | 2.4431 | 2.5438 | 37.7% | 3 | 2.4431 |
| 连续 | 近期 913d | `Q_v3_perp` | 连续 | 2.3530 | 2.4229 | 85.2% | 0 | 2.3530 |
| 连续 | 5Y | `Q_v3` | 连续 | 2.0910 | 2.2187 | 37.3% | 9 | 2.0910 |
| 连续 | 5Y | `Q_v3_perp` | 连续 | 1.8667 | 1.9729 | 63.5% | 0 | 1.8667 |
| `binance_usdm` | 5Y | `Q_v3` | $1k | 2.0542 | 2.1371 | 37.9% | 9 | 2.0471 |
| `binance_usdm` | 5Y | `Q_v3_perp` | $1k | 1.8365 | 1.9372 | 66.4% | 0 | 1.8519 |
| `binance_usdm` | 5Y | `Q_v3` | $2k | 2.0693 | 2.1865 | 37.5% | 8 | 2.0722 |
| `binance_usdm` | 5Y | `Q_v3_perp` | $2k | 1.8255 | 1.9447 | 63.3% | 0 | 1.8217 |

- `Q_v3_perp` 对 `Q_v3` 连续数量配对差（q3 − perp，0.08%）：近期 +0.0901 [+0.0007, +0.2530]、5Y +0.2242 [+0.1475, +0.3557]（都是含 Carry 的 `Q_v3` 更高：跑赢来自 Carry，不是千 U 过滤）。
- 累计修正 `conservative_equity`（返工单 R1：被拦规则腿成交按离场日累计扣除、未平仓记末日）胜负：`Q_v3_perp` 对 `Q_v3` **0 胜 / 24 负**（24 格 = 8 个格 × 三档费率）。
- `K_SMALLCAP_JOINT33` 五项标准通过 **2 / 5**：标准 1 FAIL；标准 2 PASS；标准 3 PASS；标准 4 FAIL；标准 5 FAIL。AI 腿 $1k 被拒名义占比（0.08%）近期 5.90% / 5Y 7.52%（`Q_v3` 6.38% / 6.73%）。

## Track 2A / 2B 全表（0.08% 基准档；六时点中位 / 最差 = 先按时点跨组中位再跨时点取中位 / 最小；Bootstrap 10 天循环区块 × 10,000 × 种子 20261215 × 90% CI）

| 格 | 0.08% 净夏普 | MDD | 6 时点中位 | 最差时点 | RankIC | `K_SC_AI33` | 对基准 ΔSharpe [90% CI] | LOYO（剔 Δ_year 最大年）连续 / $2k |
|:---|---:|---:|---:|---:|---:|:---|:---|:---|
| `p33_ai_base_sc` | 1.6438 | -0.1260 | 1.176 | 0.959 | 0.1030 | 基准 | — | — |
| `p33_ai_ex_top5` | 1.0557 | -0.1452 | 1.048 | 0.846 | 0.1030 | 1 / 9 | -0.5880 [-1.0078, -0.0863] 退步 | 剔 2026 -0.5895 / 剔 2023 -0.7056 |
| `p33_ai_conc_neff4` | 1.6336 | -0.1451 | 1.205 | 0.902 | 0.1030 | 5 / 9 | -0.0101 [-0.1319, +0.2028] 跨零 | 剔 2022 -0.0115 / 剔 2022 +0.0676 |
| `p33_ai_ex_top5_conc` | 1.1248 | -0.1558 | 1.149 | 0.827 | 0.1030 | 1 / 9 | -0.5190 [-0.9114, -0.0132] 退步 | 剔 2021 -0.5500 / 剔 2024 -0.5484 |
| `p33_ai_no_halfstep` | 1.6800 | -0.1275 | 1.177 | 0.934 | 0.1030 | 4 / 9 | +0.0363 [-0.1510, +0.2824] 跨零 | 剔 2021 +0.0055 / 剔 2021 -0.0385 |
| `p33_ai_short80_regd` | 1.4356 | -0.1188 | 1.147 | 0.825 | 0.1030 | 0 / 6 | -0.2081 [-0.3628, +0.0419] 跨零 | 剔 2024 -0.2375 / 剔 2024 -0.1465 |
| `p33_asym_sqgate_orth` | 1.2924 | -0.1503 | 1.035 | 0.830 | 0.0895 | 不判 | -0.3514 [-0.9236, +0.1161] 跨零 | — |
| `p33_blend_asym_orth_regd` | 1.6207 | -0.1206 | 1.188 | 1.122 | 0.0994 | 不判 | -0.0231 [-0.4053, +0.3777] 跨零 | — |
| `p33_asym_orth_ctrl` | 1.2799 | -0.1317 | 1.078 | 0.872 | 0.0895 | 匹配对照 | -0.3639 [-0.8898, +0.1447] 跨零 | — |
| `p33_tcn_zscore` | 0.7572 | -0.2306 | 0.761 | 0.500 | 0.1004 | 诊断 0.757 < 1.00 | -0.8866 [-1.4596, -0.2857] 退步 | — |

- 融合格 `p33_blend_asym_orth_regd` 的主配对为对现役基准 `p33_ai_base_sc`（返工单 R2-4）：-0.0231 [-0.4053, +0.3777] 跨零；逐组 g1 +0.1372 [-0.3187, +0.6050] / g2 +0.0840 [-0.3670, +0.5454] / g3 -0.3495 [-0.7997, +0.0940]（返工单引用的 +0.0840 [-0.3670, +0.5454] 是 g2 一组）；对单腿对照只作附注 +0.3408 [-0.1224, +0.8384] 跨零。
- `p33_asym_sqgate_orth` 对匹配对照 +0.0125 [-0.1665, +0.1093] 跨零；只读诊断：`p_sq_orth` 对 `table.y_residual` 的全量 OOS AUROC 0.5767 对 `p_sq` 0.7766、空头候选子集 0.5669 对 0.7524；空头预测行平均门控因子 0.9899（逐组 g1 0.9897, g2 0.9899, g3 0.9900；只缩约 1%：残差尺度远小于 1、除以 `1 − τ_k` 后落在单位区间的比例均值 0.0676——尺度原因写在对比报告与登记追加 3，已落盘格不覆写）。
- `exclude_top_adv_k = 5` 的格实际交易子池（Rank 6–20）的 OOS RankIC（跨组中位）0.0900，被剔除的前 5 名 0.1099、全池 0.1030（同一份预测只换样本行）。

## 第一轮返工（`PHASE33_REWORK_TICKET` · REJECT MERGE → 全部修复，冻结 `55c73bf` / 报告 `5218100` / 收口 `7f13da1`）

- **R1** `conservative_equity` 严格累计扣除 + 未平仓记末日（`n_open_removed`）+ 破产标记 + 恒等断言；`_SmallcapFilterAudit` 清洗；`vip0_maker` 补 `filter_audit`，`update_matrix` 独占锁；16 场矩阵 `--force` 重跑（16 / 16）。
- **R2** `compare_p33` 重写：MDD 改善 = cand − base；六时点中位 / 最差先按时点跨组取中位；LOYO 剔除 Δ_year 最大的同一年；`K_SMALLCAP_JOINT33` 五项逐项 PASS / FAIL + 累计修正保守胜负；主配对改对现役基准；子池 RankIC；`p_sq_orth` 只读诊断。
- **R3** `p32fix` 重写：修复 3 逐日对账改按账本口径（365 触发日 × 3 组最大误差 1.7e-15 USDT）；修复 4 四项重做；`comparison_p32fix.{md,json}` 重建，旧 `comparison.{md,json}` 一字节未改。
- **R4** `execution.py` 严格模式反手平旧腿改读逐币 `min_notional`、Maker 回退收盘价 `priced_by = close`；对已落盘 Track 2 格零数值影响。
- **修订 01 Part B 六项**：P0-1 一次训练指纹锁定 + 成员一致断言；P0-2 `verify_landed_cell` fail-closed、`run_phase32_cells` 缺核对记录即退出 2、`fast_fit_record` 判定四分；P0-3 `write_cell_atomic`（写格锁 + 临时目录 + 原子切换 + 明细哈希）；P1-1 折缓存必需数组必检；P1-2 主键对齐 18 格相关 + 完整日历封存核验；P2 运行器遵循 `cell.groups`。
- **测试**：`tests/test_phase33_smallcap.py` 16 例 + `tests/test_phase32_hardening.py` 26 例；返工前提交 `bb4cbc8` 上 **29 failed / 10 passed / 1 error**。Gate 1 v4 记录 `outputs/_gate1/p33.json`：3086 passed / 0 failed / 0 skipped（提交 `55c73bff8372` 干净游离检出，必测 1171 个 ID，32.1 分钟）；全量 3106 passed, 107 skipped in 5298.04s (1:28:18)。

## 第二轮返工（`PHASE33_REWORK_TICKET_V2` · REJECT MERGE 第二轮 → 全部修复）

- **P0-1** `pipeline.py`：`world_fingerprint` 的 `flags` 改按关键字给（旧写法开 `fold_cache` 的新训练首折前 `TypeError`）；新增 `assert_all_seed_fingerprints`——集成组装前对每个模型的全部预期种子做一次全局一致断言并等于启动时锁定的一次性输入指纹（`AAA / BBB / CCC` 跨组混合同样拦下）；指纹必须是非空字符串（`str(None)` → `"None"` 的放行口子关掉）；单进程 / 多进程 / 双树融合三条路径都接上。
- **P0-2** tranche1 核对改验完整基线列集，记录绑定 `summary.json` + 全部 `fills_*.csv` / `ledger_*.csv` 的 SHA-256，重试 / `--cells` / 报告入口都复核；空目录首跑先落 `p32_tranche1_check` 再过退化门禁（`tranche1_check.json` 按新口径重生成，判定 `IDENTICAL` 不变）。
- **P0-3** `run_phase32_fast_fit_record` 重写：声明必需的 summary 哈希键与 pkl 载荷，`{}` / 两侧都缺 → `INCOMPLETE`（永不 `ALL IDENTICAL`），秒数必须有限为正，先判定后打印，FAIL-CLOSED 退出 1 且不覆盖（`fast_fit_parity.json` 从原始 bench 重生成，数字不变）。
- **P0-4** `compare_p33`：`_gate_t2` / `_seal_check` / `_t2_facts` 一律按 `ce.p33_find_cell` 登记方案读必需的资金档 / 费率档 / 组 / 时点（只有 `p33_ai_short80_regd` 只跑 `$2k`），缺任一项 `ValueError`、不跳过 `None`、不缩检查项数（`n_checks == expected_checks` 进报告）；矩阵记录的 `id` / `run_id_of` / `carry_enabled` / perp `carry_pnl == 0` 强制一致。
- **P1-1** 明细清单写进 `_source.json`、`recover_cell` 持同一把锁复核后才封印、`verify_landed_cell` 区分 verified / legacy；10 个历史格的明细清单补记（补记前逐格与封存汇总交叉核验，容差 `1e-8 × max(1, |x|)`；`summary.json` 零改动）；`comparison.md` 第 4 行按实际可信状态措辞，`worst_short` 表新增「明细清单」列（Phase 32 两格如实写未经清单核验）。
- **P1-2** `_aligned_order` 键集对称断言；`prediction_corr_18` 改用并列平均秩（阶段三十二入库的 108 格里 68 格随之变动，最大绝对差 `1.544e-05`、配对中位最大变动 `1.223e-05`、`MLP × TCN` 0.725868 不变——入库报告不重写，只披露）。
- **P1-3** `build_p32_report(strict=True)` 必需清单补齐 ASYM / TCN / 派生格 / FAST_FIT；`write_report` 改为发布锁下的配对发布 + `comparison.version.json` 版本指针（`verify_report_pair`）。
- **P1-4** `conservative_equity.metrics` 逐序列判资不抵债；`_conservative_med` / 胜负逻辑处理破产组（`any_insolvent`、`not_adjudicable`，破产组不从幸存者算胜）。
- **第三节** `PHASE33_SUMMARY.md` 的触发小时恰好平仓桶文案订正为「REGIME_D 基线 `g1 / g2 / g3` `-176.3 / -201.2 / -210.4 bp`」；`p32fix` 修订 5 实际计算两单位对照表（NAV 恒等式 ≤ 3.5e-16），`comparison_p32fix.{md,json}` 重建（只多出 `created_at` + 113 个新叶子）；`_held_at` 改用 `bt.QTY_TOLERANCE`。
- **测试**：新增 `tests/test_phase33_rework2.py` 50 例（含 4 条真实入口慢用例：非 `smoke_` 运行名 + `fold_cache: True`，首跑训练 18 个按折标记、续跑 18 / 18 命中、单进程 / 多进程逐位相同；替身签名与真函数一致、不用 `*extra`）；旧代码 `7f13da1`（= `55c73bf` 代码）上 **47 failed / 2 errors / 0 passed**。本地 Gate 1 范围首跑 3132 passed / 4 failed（全是本轮改动的连带：3 个报告目录多了版本指针、1 个 13-A2 黄金摘要），修后全部通过。
- **Gate 1 v4 记录**（`outputs/_gate1/p33_rework2.json`）：3136 passed、0 failed、0 error、0 skipped（冻结提交 `4b060fc8ef39` 的干净检出，必测 1221 个 ID / 64 个文件全部通过，`kind = official`、`eligible = true`，Ruff 恰为基线 6 条 B905，计划任务 33.6 分钟）；正式报告以 `--gate-1 passed --test-record` 生成（提交 `8c80d0205f10`），42 项 AI 候选检查 / 联合 2/5 / 保守 0 胜 24 负与上一版一致。
- **全量 `uv run pytest -q`**：3156 passed, 107 skipped in 5179.59s (1:26:19)（86.4 分钟，退出码 0；107 个 skipped 全部是按封存红线不读取入库产物的历史档用例，不计入 passed；计划任务、BelowNormal 优先级）；日常档 `-m "not slow and not historical"`：2379 passed, 884 deselected in 459.98s (0:07:39)（计划任务、BelowNormal 优先级）。

## 留研发团队裁定

1. `K_SC_AI33` 五个候选全不过线、`K_SMALLCAP_JOINT33` 五项通过 2 / 5（标准 1 / 4 / 5 未过，累计修正保守 0 胜 / 24 负）：现役 `Q_v3` 保留；千 U 档是否以 `Q_v3_perp` 单独立档（夏普降 0.09~0.29，保证金率 0.36~0.38 → 0.63~0.88、降杠杆归零）。
2. 两轮返工后的复验与是否合并 `main`；`src/paper/` 只读升级差异清单（`paper_upgrade_gap.md`）是否进入下一阶段。
3. 阶段三十二四桶审计在触发小时恰好平仓的持仓段被漏记（`EXIT_AT_H` 桶：`REGIME_D` 基线 `g1 / g2 / g3` 分别为 `-176.3 / -201.2 / -210.4 bp`，只披露未改入库报告——是否另开修订重算）；阶段三十二入库 `comparison.json` 的 108 格 `corr18` 是否按并列平均秩口径重算（本轮只披露：68 格变动、最大 `1.544e-05`）。
4. 公用 `write_cell` 是否也改为原子切换（两轮都只加锁，分步语义按阶段二十二-FIX 登记保留）；统一 P0 执行基线四开关是否设为代码默认（照旧全部关闭）；`comparison.version.json` 是否算入库产物（本轮随报告入库）。
