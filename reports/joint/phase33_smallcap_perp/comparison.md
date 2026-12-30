# 阶段三十三 千 U 级纯永续实盘化与小资金专属增益 · 横向对比

- 生成时间 2026-12-30T14:35:53.242461+00:00；Gate 1：passed（uv run pytest -m not historical -n 3 --dist loadgroup -q → 应收 3059 个测试全部完成：3059 passed、0 failed、0 error（无跳过）；应收清单出自一次带标记的可信收集，与 pytest 自己的反选计数和仓库源码的静态清点对账一致；逐项结果由测试记录里留档的脱敏 JUnit XML独立重算，与应收 ID、各结果清单、汇总行计数、必测范围逐项相符；其中必测项 1144 个 ID（反泄漏、资金、恢复、封存与记录器自身）全部实际通过；含反泄漏用例 6 条，0 个测试文件整文件属于 historical 层、不在 Gate 1 档；提交 1190ad168b28（开始、结束与消费时都是这个提交且工作区干净，2026-12-30T14:09:09+00:00）；Ruff 恰好只有锁定目录 src/judge/ 既有的 6 条 B905；测试记录 scripts/compare_phase33.py --record-tests 产出）；封存核验 零越界（右边界 ≤ 2026-05-31）。

## 一页决策摘要（千 U 实盘 4 问）

**Q1 纯永续 3 支柱（砍 Carry）**：5Y $1k 连续 2.054 对 1.836（Q_v3 → Q_v3_perp，ΔSharpe -0.218），近期 2.479 → 2.368；最低保证金率 0.38 → 0.66，降杠杆 9 → 0 次，carry_pnl 329.3483 → 0.0000（砍掉 Carry 损失夏普但保证金充裕度大幅提升、零降杠杆）。

**Q2 千 U 币安过滤器**：5Y $1k `binance_usdm` Q_v3 0.08% 2.054（连续 2.091，过滤损失 -0.037）；Q_v3_perp 5Y $1k 0.08% 净夏普 1.836（连续 1.867）、VIP0 Maker 1.937；AI 腿被拒名义占比 7.52%，CTA BTC 被 `minNotional` 拦下笔数见逐币过滤表；① `binance_usdm_u10` 下 AI 被拒占比 7.58%。逐币卡单见「逐币过滤」表（BTC $100 / ETH $20 门槛下 CTA / AI 的 below-min 笔数与 stepSize 量化偏差均单列）。

**Q3 Track 2 遗产**：`K_SC_AI33` 通过者 无（`p33_ai_ex_top5` / `p33_ai_conc_neff4` / `p33_ai_ex_top5_conc` / `p33_ai_no_halfstep` / `p33_ai_short80_regd` 均未过）；`p33_tcn_zscore` 0.08% 净夏普 0.757（门槛 1.00，不过线，幅度塌缩不是唯一原因）；`p33_asym_sqgate_orth`（去均值后空头约束）对匹配对照 `p33_asym_orth_ctrl` 0.08% 净夏普差 +0.012 [-0.166, +0.109] 跨零，50/50 融合 `p33_blend_asym_orth_regd` 对对照 +0.341 [-0.122, +0.838] 跨零。

**Q4 千 U 实盘最优配置**：Track 2 无候选过 `K_SC_AI33` → 无 `Q_v3_perp_sc` 联合运行；`K_SMALLCAP_JOINT33` 对 Q_v3_perp 的必选门槛（1k/2k × 双窗 × 0.08%/0.02% Maker 不逊于 Q_v3）未通过（0 / 8）。下一步建议：保留 `Q_v3` 机构口径不变；千 U 档以 `Q_v3_perp` 为准（若有单独立档需求）待研发团队裁定。

## 双窗 × 多资金 × 多费率：Q_v3 vs Q_v3_perp（filter_matrix.json，跨组中位 0.08% / 0.02% VIP0 Maker）

| 窗口 | 资金 U | 费率 | Q_v3 | Q_v3_perp | Δ(perp−q3) |
|:---|---:|---:|---:|---:|---:|
| recent | 1000 | 0.08% Taker | 2.479 | 2.368 | -0.112 |
| recent | 1000 | 0.02% VIP0 Maker | 2.582 | 2.496 | -0.086 |
| recent | 2000 | 0.08% Taker | 2.470 | 2.377 | -0.092 |
| recent | 2000 | 0.02% VIP0 Maker | 2.576 | 2.462 | -0.115 |
| 5y | 1000 | 0.08% Taker | 2.054 | 1.836 | -0.218 |
| 5y | 1000 | 0.02% VIP0 Maker | 2.137 | 1.937 | -0.200 |
| 5y | 2000 | 0.08% Taker | 2.069 | 1.826 | -0.244 |
| 5y | 2000 | 0.02% VIP0 Maker | 2.187 | 1.945 | -0.242 |

## 逐币交易所过滤器（跨组中位；BTC $100 / ETH $20 与其余汇总，按腿）

| 场 | 腿.币 | 成交笔 | 低于 minNotional 笔 | 被拦名义占比 | 步长量化笔 | 量化偏差中位 U | P95 U |
|:---|---:|---:|---:|---:|---:|---:|---:|
| t1b_5y_q3_k1000_binance_usdm | ai.BTC | 164 | 78 | 22.25% | 164 | 0.000 | 0.000 |
| t1b_5y_q3_k1000_binance_usdm | ai.ETH | 347 | 36 | 1.61% | 347 | 0.000 | 0.000 |
| t1b_5y_q3_k1000_binance_usdm | ai.other | 4709 | 123 | 0.09% | — | — | — |
| t1b_5y_q3_k1000_binance_usdm | cta.BTC | 131 | 49 | 13.16% | 131 | 13.334 | 40.143 |
| t1b_5y_q3_k1000_binance_usdm | cta.ETH | 134 | 4 | 0.40% | 134 | 0.523 | 1.528 |
| t1b_5y_q3_k1000_binance_usdm | cta.other | 917 | 1 | 0.00% | — | — | — |
| t1b_5y_q3_k1000_binance_usdm | oi.BTC | 32 | 7 | 4.80% | 32 | 12.282 | 44.662 |
| t1b_5y_q3_k1000_binance_usdm | carry.BTC | 2 | 2 | 100.00% | 2 | 2.762 | 3.095 |
| t1b_5y_perp_k1000_binance_usdm | ai.BTC | 159 | 84 | 30.40% | 159 | 0.000 | 0.000 |
| t1b_5y_perp_k1000_binance_usdm | ai.ETH | 347 | 44 | 2.21% | 347 | 0.000 | 0.000 |
| t1b_5y_perp_k1000_binance_usdm | ai.other | 4764 | 160 | 0.12% | — | — | — |
| t1b_5y_perp_k1000_binance_usdm | cta.BTC | 133 | 56 | 16.43% | 133 | 13.722 | 40.534 |
| t1b_5y_perp_k1000_binance_usdm | cta.ETH | 137 | 4 | 0.44% | 137 | 0.563 | 1.388 |
| t1b_5y_perp_k1000_binance_usdm | cta.other | 935 | 3 | 0.02% | — | — | — |
| t1b_5y_perp_k1000_binance_usdm | oi.BTC | 32 | 7 | 5.51% | 32 | 12.463 | 47.616 |
| t1b_recent_q3_k1000_binance_usdm | ai.BTC | 40 | 16 | 25.88% | 40 | 0.000 | 0.000 |
| t1b_recent_q3_k1000_binance_usdm | ai.ETH | 122 | 17 | 2.65% | 122 | 0.000 | 0.000 |
| t1b_recent_q3_k1000_binance_usdm | ai.other | 1623 | 59 | 0.16% | — | — | — |
| t1b_recent_q3_k1000_binance_usdm | cta.BTC | 72 | 36 | 30.72% | 72 | 21.096 | 44.765 |
| t1b_recent_q3_k1000_binance_usdm | cta.ETH | 60 | 2 | 0.87% | 60 | 0.660 | 1.460 |
| t1b_recent_q3_k1000_binance_usdm | cta.other | 454 | 2 | 0.02% | — | — | — |
| t1b_recent_q3_k1000_binance_usdm | oi.BTC | 13 | 0 | 0.00% | 13 | 21.715 | 53.084 |
| t1b_recent_perp_k1000_binance_usdm | ai.BTC | 40 | 17 | 27.06% | 40 | 0.000 | 0.000 |
| t1b_recent_perp_k1000_binance_usdm | ai.ETH | 129 | 18 | 2.77% | 129 | 0.000 | 0.000 |
| t1b_recent_perp_k1000_binance_usdm | ai.other | 1626 | 58 | 0.15% | — | — | — |
| t1b_recent_perp_k1000_binance_usdm | cta.BTC | 73 | 39 | 31.97% | 73 | 18.903 | 45.776 |
| t1b_recent_perp_k1000_binance_usdm | cta.ETH | 61 | 2 | 0.82% | 61 | 0.658 | 1.448 |
| t1b_recent_perp_k1000_binance_usdm | cta.other | 462 | 2 | 0.02% | — | — | — |
| t1b_recent_perp_k1000_binance_usdm | oi.BTC | 13 | 0 | 0.00% | 13 | 25.733 | 52.439 |

## Track 2A / 2B 全表（0.08% 基准档 + 连续数量；6 时点中位 / 最差、按 3 组中位 RankIC、K_SC_AI33 过项）

| 格 | 0.08% 净夏普 | MDD | 6 时点中位 | 最差时点 | RankIC | 受限格被拒名义占比 | K_SC_AI33 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| p33_ai_base_sc | 1.6438 | -0.1260 | 1.225 | 0.894 | 0.1030 | 7.95% | — |
| p33_ai_ex_top5 | 1.0557 | -0.1452 | 1.024 | 0.759 | 0.1030 | 0.02% | 1 / 9 |
| p33_ai_conc_neff4 | 1.6336 | -0.1451 | 1.189 | 0.821 | 0.1030 | 6.96% | 6 / 9 |
| p33_ai_ex_top5_conc | 1.1248 | -0.1558 | 1.117 | 0.815 | 0.1030 | 0.02% | 1 / 9 |
| p33_ai_no_halfstep | 1.6800 | -0.1275 | 1.163 | 0.917 | 0.1030 | 7.79% | 4 / 9 |
| p33_ai_short80_regd | 1.4356 | -0.1188 | 1.161 | 0.791 | 0.1030 | 5.48% | 0 / 6 |
| p33_asym_sqgate_orth | 1.2924 | -0.1503 | 0.991 | 0.751 | 0.0895 | — | — |
| p33_blend_asym_orth_regd | 1.6207 | -0.1206 | 1.247 | 0.946 | 0.0994 | — | — |
| p33_tcn_zscore | 0.7572 | -0.2306 | 0.736 | 0.278 | 0.1004 | — | — |
| p33_asym_orth_ctrl | 1.2799 | -0.1317 | 1.014 | 0.820 | 0.0895 | — | — |

## 配对 Bootstrap（10 天循环区块 × 10,000 × 种子 20261215 × 90% CI）

| 对照 | 点估计 | 90% CI | 判定 |
|:---|---:|---:|---:|
| `p33_ai_ex_top5 - p33_ai_base_sc` | -0.5880 | [-1.0078, -0.0863] | 退步 |
| `p33_ai_conc_neff4 - p33_ai_base_sc` | -0.0101 | [-0.1319, +0.2028] | 跨零 |
| `p33_ai_ex_top5_conc - p33_ai_base_sc` | -0.5190 | [-0.9114, -0.0132] | 退步 |
| `p33_ai_no_halfstep - p33_ai_base_sc` | +0.0363 | [-0.1510, +0.2824] | 跨零 |
| `p33_ai_short80_regd - p33_ai_base_sc` | -0.2081 | [-0.3628, +0.0419] | 跨零 |
| `p33_tcn_zscore - p33_ai_base_sc` | -0.8866 | [-1.4596, -0.2857] | 退步 |
| `p33_asym_sqgate_orth - p33_asym_orth_ctrl` | +0.0125 | [-0.1665, +0.1093] | 跨零 |
| `p33_blend_asym_orth_regd - p33_asym_orth_ctrl` | +0.3408 | [-0.1224, +0.8384] | 跨零 |
| `q3 - perp (recent, 0.0800%)` | +0.0901 | [+0.0007, +0.2530] | 改善 |
| `q3 - perp (5y, 0.0800%)` | +0.2242 | [+0.1475, +0.3557] | 改善 |

## 逐年（2021 ~ 2026）与 LOYO（剔除最优单年）

| 候选 Δ vs 基准 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | LOYOΔ(去最优年) | 最优年 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| p33_ai_ex_top5 | -0.172 | -1.264 | -0.193 | -0.245 | -1.429 | 0.020 | -0.360 | 2025 |
| p33_ai_conc_neff4 | 0.102 | 0.304 | -0.329 | 0.006 | -0.124 | 0.045 | +0.032 | 2025 |
| p33_ai_ex_top5_conc | -0.088 | -0.923 | -0.365 | -0.135 | -1.265 | -0.095 | -0.299 | 2025 |
| p33_ai_no_halfstep | 0.396 | -0.263 | 0.038 | 0.178 | 0.126 | -0.327 | +0.062 | 2025 |
| p33_ai_short80_regd | -0.343 | -0.354 | 0.086 | 0.110 | -0.114 | -0.414 | -0.148 | 2025 |
| p33_tcn_zscore | -2.578 | -0.756 | 0.051 | 0.163 | -2.224 | -1.234 | -0.707 | 2025 |

## 正交化挤空门控（p33_asym_sqgate_orth / blend / ctrl）

| 格 | 0.08% 净夏普 | MDD | 6 时点中位 | RankIC | K_SC_AI33 |
|:---|---:|---:|---:|---:|---:|
| p33_asym_sqgate_orth | 1.2924 | -0.1503 | 0.991 | 0.0895 | — |
| p33_blend_asym_orth_regd | 1.6207 | -0.1206 | 1.247 | 0.0994 | — |
| p33_asym_orth_ctrl | 1.2799 | -0.1317 | 1.014 | 0.0895 | — |
| p33_ai_base_sc | 1.6438 | -0.1260 | 1.225 | 0.1030 | — |

## TCN cs_zscore 自检

- `p33_tcn_zscore` 0.08% 净夏普 0.7572（诊断门槛 1.00，不过线）。

## K_SMALLCAP_JOINT33（Q_v3_perp 对 Q_v3 的必选门槛 1）

| 判据 | Q_v3_perp | Q_v3 | 过 |
|:---|---:|---:|---:|
| recent 1000U 0.08% Taker Q_v3_perp ≥ Q_v3 | 2.368 | 2.479 | ✗ |
| recent 1000U 0.02% VIP0 Maker Q_v3_perp ≥ Q_v3 | 2.496 | 2.582 | ✗ |
| recent 2000U 0.08% Taker Q_v3_perp ≥ Q_v3 | 2.377 | 2.470 | ✗ |
| recent 2000U 0.02% VIP0 Maker Q_v3_perp ≥ Q_v3 | 2.462 | 2.576 | ✗ |
| 5y 1000U 0.08% Taker Q_v3_perp ≥ Q_v3 | 1.836 | 2.054 | ✗ |
| 5y 1000U 0.02% VIP0 Maker Q_v3_perp ≥ Q_v3 | 1.937 | 2.137 | ✗ |
| 5y 2000U 0.08% Taker Q_v3_perp ≥ Q_v3 | 1.826 | 2.069 | ✗ |
| 5y 2000U 0.02% VIP0 Maker Q_v3_perp ≥ Q_v3 | 1.945 | 2.187 | ✗ |

- 汇总：0 / 8；Track 2 过 K_SC_AI33 候选：无。
