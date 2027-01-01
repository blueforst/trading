# 阶段三十四 15 小时旗舰实盘与架构双轨轮 · 千 U 执行破壁 × 第二代正交 AI × 离线模拟盘 v2 · 横向对比与一页决策摘要

- 生成时间 2027-01-01T04:41:29.340739+00:00；Gate 1：**通过**（uv run pytest -m not historical -n 3 --dist loadgroup -q → 应收 3200 个测试全部完成：3200 passed、0 failed、0 error（无跳过）；应收清单出自一次带标记的可信收集，与 pytest 自己的反选计数和仓库源码的静态清点对账一致；逐项结果由测试记录里留档的脱敏 JUnit XML独立重算，与应收 ID、各结果清单、汇总行计数、必测范围逐项相符；其中必测项 1285 个 ID（反泄漏、资金、恢复、封存与记录器自身）全部实际通过；含反泄漏用例 6 条，0 个测试文件整文件属于 historical 层、不在 Gate 1 档；提交 42b1f9847972（开始、结束与消费时都是这个提交且工作区干净，2027-01-01T04:08:35+00:00）；Ruff 恰好只有锁定目录 src/judge/ 既有的 6 条 B905；测试记录 scripts/compare_phase34.py --record-tests 产出）；封存核验：零越界（开发窗右端 2026-05-31）；配对 Bootstrap：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间。
- 只读已落盘产物重算，不重跑训练、不调参、不改任何阈值；每个格先过完成标记 + 三件套 + 明细 SHA-256 核验，读入后按登记方案（`docs/phase34_matrix.yaml`）核对。

## 0. 一页决策摘要（四问直答）

1. Q1（千 U 执行破壁）：AI 独立格 ``K_SC_EXEC34`` 五项——``skip_unaffordable`` 0 / 5、``skip_and_reallocate`` 0 / 5（都不过线）；联合 ``Q_v3_perp`` 四项 0 / 4（不过线）。$1k binance_usdm 0.08% AI 腿被拒名义占比：基准 7.95% → skip 2.61% / realloc 2.46%（门槛 < 2.0% 且降 ≥ 75%，实际降 67.2% / 69.0%）；残仓小时 11896 → 9208 / 8692（门槛降 ≥ 70%，实际 22.6% / 26.9%）；六时点最差 0.9589 / 0.9589 对门槛 0.959。 联合矩阵主模式（skip_and_reallocate）近期 $1k 被拒 1.07%、5Y 4.42%（门槛 < 3.0%）；残仓小时近期 109 / 50.2%、5Y 564 / 8.6%。 机械选定主模式 = ``skip_and_reallocate``（两候选都过或都不过：取 $1k binance_usdm 0.08% 跨集成组中位净夏普高者（平手取 skip_unaffordable））。
2. Q2（Phase 31A Top-8 内生结构增益）：36d 对 28 维基线的净增量——``p34_lgbm_36d_res``（cs_residual，36 维）0.08% 净夏普 1.5873 对 LGBM 1.2479（+0.3393）、六时点中位 1.3620 / 最差 1.1540 对 1.1825 / 0.8657、LOYO ΔSharpe（剔 2024）-0.3017、|ρ(pred, vol_168h)| 0.765、偏秩相关中位 0.0288（正格 18 / 18）；``p34_mlp_36d_res``（cs_residual，36 维）0.08% 净夏普 1.5418 对 MLP 1.2441（+0.2977）、六时点中位 1.2759 / 最差 1.0953 对 1.1904 / 0.8707、LOYO ΔSharpe（剔 2023）-0.2235、|ρ(pred, vol_168h)| 0.746、偏秩相关中位 0.0352（正格 18 / 18）。融合格 ``p34_blend_36d_res_regd`` 对 ``REGIME_D``：0.08% 1.4258 对 1.6438（配对 -0.2180 [-0.6286, +0.3381]，含 0）、六时点中位 1.3194 / 最差 1.0307、LOYO ΔSharpe -0.3349（剔 2024）；分支 A 六项 2 / 6（不过线）。
3. Q3（``cs_vol_orth`` 打破 ``-vol_168h`` 坍缩）：|ρ(pred, vol_168h)| 截面中位——REGIME_D 0.811、LGBM 0.755、MLP 0.783 → ``p34_lgbm_28d_vorth`` 0.586、``p34_lgbm_36d_vorth`` 0.639、``p34_mlp_36d_vorth`` 0.693、融合格 ``p34_blend_36d_vorth_regd`` 0.707（下降 0.104，门槛 ≥ 0.30）；控制 LGBM + MLP 后的 18 格偏秩相关中位 / 正格：``p34_blend_36d_vorth_regd`` 0.0376 / 18（早期 0.0421、近期 0.0287）；与 REGIME_D 的日收益 |ρ| 0.610、18 格预测相关中位 |ρ| 0.769；REGIME_D 最惨 10% 日（192 天）累计净收益：参照 -87.79%、vorth 融合 -73.03%、70 / 30 叠加 -83.18%（改善 +0.0460）；2023 年夏普：REGIME_D 0.0001、vorth 融合 1.3751、70 / 30 叠加 0.3392。分支 B 机制体检 3 / 4、叠加准入 4 / 5 → 分支 B 不过线。
4. Q4（千 U 实盘就绪度与下一步）：离线模拟盘 v2 隔离包 ``K_PAPER_V2_34`` 五项 5 / 5 → 过线；恒等式最大误差 2.73e-12（≤ 1e-10）。Track 2C：未触发（零运行）（分支 A 不过线、分支 B 不过线；触发条件 `branch_A_passed or branch_B_passed`）。现役 ``Q_v3`` 保持卫冕；现役 AI 路线 ``C0-seq`` / ``REGIME_D`` 不变。

### 门禁总表

| 门禁 | 通过项 | 结论 |
|:---|---:|---:|
| `K_SC_EXEC34` AI 独立格（`skip_unaffordable`） | 0 / 5 | 不过线 |
| `K_SC_EXEC34` AI 独立格（`skip_and_reallocate`） | 0 / 5 | 不过线 |
| `K_SC_EXEC34` 联合 `Q_v3_perp` 四项 | 0 / 4 | 不过线 |
| `K_ORTH34_BRANCH_A`（36d 直接升级线） | 2 / 6 | 不过线 |
| `K_ORTH34_BRANCH_B_STANDALONE`（机制体检） | 3 / 4 | 不过线 |
| `K_ORTH34_BRANCH_B_OVERLAY`（叠加准入） | 4 / 5 | 不过线 |
| `K_PAPER_V2_34`（离线模拟盘 v2 五项） | 5 / 5 | 过线 |
| Track 2C 条件联合复核 | — | 未触发（零运行） |

## 1. 输入、封存与核验

- 消费的全部输入文件（29 份，SHA-256 取前 12 位）：

| 文件 | SHA-256 |
|:---|---:|
| `configs/paper_v2/q_v3_k2000.yaml` | b70be4d24620 |
| `configs/paper_v2/q_v3_perp_k1000.yaml` | 3471320d7803 |
| `docs/phase34_matrix.yaml` | 66d286c49c78 |
| `reports/indep_ai/p23_lgbm_base_v2/summary.json` | f673b51dd41b |
| `reports/indep_ai/p23_mlp_base_v2/summary.json` | 3b2524f5f91b |
| `reports/indep_ai/p34_lgbm_28d_vorth/config_snapshot.yaml` | 813c893b7acc |
| `reports/indep_ai/p34_lgbm_28d_vorth/summary.json` | e984c8e8f5a8 |
| `reports/indep_ai/p34_lgbm_36d_res/config_snapshot.yaml` | 7cd03daaf167 |
| `reports/indep_ai/p34_lgbm_36d_res/summary.json` | 90108d1a1e25 |
| `reports/indep_ai/p34_lgbm_36d_vorth/config_snapshot.yaml` | 0d335406b0d6 |
| `reports/indep_ai/p34_lgbm_36d_vorth/summary.json` | 11aa781bda4b |
| `reports/indep_ai/p34_mlp_36d_res/config_snapshot.yaml` | f748e76ccbf7 |
| `reports/indep_ai/p34_mlp_36d_res/summary.json` | 25a1c628a20a |
| `reports/indep_ai/p34_mlp_36d_vorth/config_snapshot.yaml` | 2d29974a0106 |
| `reports/indep_ai/p34_mlp_36d_vorth/summary.json` | 929402e3d5f0 |
| `reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_a/summary.json` | f97ad8a5ae32 |
| `reports/indep_ai/phase23_orthogonal_alpha/runs/p23_blend_best_regime_d/summary.json` | 3dc8573af6a9 |
| `reports/indep_ai/phase34_orth_ai/runs/p34_blend_36d_res_regd/summary.json` | c2968780eda1 |
| `reports/indep_ai/phase34_orth_ai/runs/p34_blend_36d_res_vorth_7030/summary.json` | a79ab73b1057 |
| `reports/indep_ai/phase34_orth_ai/runs/p34_blend_36d_vorth_regd/summary.json` | e737031a387f |
| `reports/indep_ai/phase34_orth_ai/runs/p34_blend_regd_vorth_7030/summary.json` | 3815c5f9ea83 |
| `reports/indep_ai/phase34_smallcap_exec/runs/p34_exec_base/summary.json` | 0d2e6a3f217c |
| `reports/indep_ai/phase34_smallcap_exec/runs/p34_exec_ex_btc1/summary.json` | b0ae8171cb1d |
| `reports/indep_ai/phase34_smallcap_exec/runs/p34_exec_realloc_u/summary.json` | 2749f7125c19 |
| `reports/indep_ai/phase34_smallcap_exec/runs/p34_exec_sifo_skip_u/summary.json` | 1b3da74bb5f4 |
| `reports/indep_ai/phase34_smallcap_exec/runs/p34_exec_skip_u/summary.json` | d178290e4523 |
| `reports/joint/phase33_smallcap_perp/filter_matrix.json` | 3037ac9b0dc6 |
| `reports/joint/phase34_smallcap_orth_paperv2/exec_matrix.json` | 2fee2380c7eb |
| `reports/joint/phase34_smallcap_orth_paperv2/fast_fit_parity_p34.json` | 8e0a07deb3f5 |

- 基准核对：`p34_exec_base` 受限档（$1k / $2k / $3k binance_usdm × 0.08% / 0.02% VIP0）与阶段三十三 `p33_ai_base_sc` 逐位相同（38,717 个数值，最大绝对差 0.0）。
- TRADING_FAST_FIT 逐位对账（GPU 训练前置门禁）：总裁决 `ALL IDENTICAL`，两对 mlp_36d_res = ALL IDENTICAL（pkl 比较 True、0 处不同；B / C 耗时 105.0 / 68.4 秒）, mlp_36d_vorth = ALL IDENTICAL（pkl 比较 True、0 处不同；B / C 耗时 86.2 / 72.4 秒）；记录生成于提交 `31b534152910`（工作树有未提交改动）；复核问题 无。
- 封存：各处登记的右端 {"ai_cells": "2026-05-31", "orth_cells": "2026-05-31", "training_runs": "2026-05-31", "exec_matrix": "2026-05-31", "REGIME_D": "2026-05-31", "t3_reference": "2026-05-31"}（≤ 2026-05-31）；T3 相关性参照：{"status": "ok", "reason": "", "label": null, "source": "outputs/p23_ref_t3_dev/daily_nav.csv"}。
- `REGIME_D` 参照明细核验状态：manifest_missing。

## 2. Track 1A · 千 U 执行五格（因果可执行预算守卫；预测 = BL_28_R1，规则 = R0_DEF + D 0.50）

### 2.1 五格读数（跨集成组中位）

| 格 | 守卫 | 连续 0.08% | $1k 0.08% | $1k VIP0 | $2k 0.08% | $1k 被拒占比 | $1k 残仓小时 | 六时点中位 | 最差 | $10k BTC 跳过 / 夏普 | 年化换手 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p34_exec_base` | （关闭） | 1.6438 | 1.5608 | 1.7814 | 1.6112 | 7.95% | 11896 | 1.1760 | 0.9589 | — | 55.7× |
| `p34_exec_ex_btc1` | （关闭） | 1.5105 | 1.5167 | 1.6901 | 1.5195 | 0.49% | 462 | 1.2682 | 0.9115 | — | 54.9× |
| `p34_exec_skip_u` | skip_unaffordable | 1.6438 | 1.5135 | 1.7117 | 1.5654 | 2.61% | 9208 | 1.1760 | 0.9589 | 0 / 1.6316 | 55.7× |
| `p34_exec_realloc_u` | skip_and_reallocate | 1.6438 | 1.5239 | 1.7479 | 1.5872 | 2.46% | 8692 | 1.1760 | 0.9589 | 0 / 1.6316 | 55.7× |
| `p34_exec_sifo_skip_u` | skip_unaffordable | 1.4700 | 1.4556 | 1.5858 | 1.4457 | 4.56% | 1601 | 1.2513 | 0.9304 | — | 39.0× |

### 2.2 `K_SC_EXEC34` AI 五项（候选对 `p34_exec_base`）

**p34_exec_skip_u**（`skip_unaffordable`）：0 / 5 → 不过线

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| $1k binance_usdm 0.08% AI 腿被拒名义占比 < 2.0% 且较基准下降 ≥ 75% | FAIL | 0.0261；drop_ratio=0.6721；drop_threshold=0.7500；门槛 0.0200 |
| $1k binance_usdm 0.08% 残仓小时较基准下降 ≥ 70% | FAIL | 9.21e+03；drop_ratio=0.2260；drop_threshold=0.7000 |
| $1k / $2k × 0.08% / 0.02% Maker 四档中位净夏普均 ≥ base − 0.03，且 $1k 0.08% ≥ base | FAIL | tiers(1000 0.0800%(cand=1.5135; base=1.5608); 1000 maker_002(cand=1.7117; base=1.7814); 2000 0.0800%(cand=1.5654; base=1.6112…); delta_1k_08=-0.0473 |
| 连续 6 时点中位 ≥ 1.176、最差 ≥ 0.959（且 $10k 档 BTC 自动恢复成交：跳过笔数 = 0 或较 $1k 下降 ≥ 95%） | FAIL | six_phase(by_hour(0=1.6438; 4=1.3568; 8=0.9850; 12=1.0083; 16=0.9589; 20=1.3438); median=1.1760; min=0.9589); btc_recovery(status=registered; btc_skips_1k=262.0000; btc_skips_10k=0.0000; drop_ratio=1.0000; ok=是) |
| 剔除 Δ_year 最大单年后 $2k LOYO ΔSharpe ≥ -0.02 且 $1k LOYO ΔSharpe ≥ 0.0 | FAIL | cap_2000(dropped_year=2024; loyo_delta=-0.0544; max_delta_year=0.1052); cap_1000(dropped_year=2024; loyo_delta=-0.0703; max_delta_year=0.2769) |

**p34_exec_realloc_u**（`skip_and_reallocate`）：0 / 5 → 不过线

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| $1k binance_usdm 0.08% AI 腿被拒名义占比 < 2.0% 且较基准下降 ≥ 75% | FAIL | 0.0246；drop_ratio=0.6904；drop_threshold=0.7500；门槛 0.0200 |
| $1k binance_usdm 0.08% 残仓小时较基准下降 ≥ 70% | FAIL | 8.69e+03；drop_ratio=0.2693；drop_threshold=0.7000 |
| $1k / $2k × 0.08% / 0.02% Maker 四档中位净夏普均 ≥ base − 0.03，且 $1k 0.08% ≥ base | FAIL | tiers(1000 0.0800%(cand=1.5239; base=1.5608); 1000 maker_002(cand=1.7479; base=1.7814); 2000 0.0800%(cand=1.5872; base=1.6112…); delta_1k_08=-0.0369 |
| 连续 6 时点中位 ≥ 1.176、最差 ≥ 0.959（且 $10k 档 BTC 自动恢复成交：跳过笔数 = 0 或较 $1k 下降 ≥ 95%） | FAIL | six_phase(by_hour(0=1.6438; 4=1.3568; 8=0.9850; 12=1.0083; 16=0.9589; 20=1.3438); median=1.1760; min=0.9589); btc_recovery(status=registered; btc_skips_1k=258.0000; btc_skips_10k=0.0000; drop_ratio=1.0000; ok=是) |
| 剔除 Δ_year 最大单年后 $2k LOYO ΔSharpe ≥ -0.02 且 $1k LOYO ΔSharpe ≥ 0.0 | FAIL | cap_2000(dropped_year=2023; loyo_delta=-0.0237; max_delta_year=0.1285); cap_1000(dropped_year=2024; loyo_delta=-0.0641; max_delta_year=0.2776) |

- 主 / 次模式机械选定：主 = `skip_and_reallocate`（p34_exec_realloc_u），次 = `skip_unaffordable`；规则：两候选都过或都不过：取 $1k binance_usdm 0.08% 跨集成组中位净夏普高者（平手取 skip_unaffordable）。

### 2.3 配对 Bootstrap（净夏普差 [90% 区间]）

| 对照 | ΔSharpe |
|:---|---:|
| p34_exec_skip_u - p34_exec_base（$1k 0.08%） | -0.047 [-0.151, +0.122] 跨零 |
| p34_exec_realloc_u - p34_exec_base（$1k 0.08%） | -0.037 [-0.154, +0.147] 跨零 |
| p34_exec_realloc_u - p34_exec_skip_u（$1k 0.08%） | +0.010 [-0.084, +0.101] 跨零 |

## 3. Track 1B · 八场纯永续联合矩阵（`Q_v3_perp` + 执行守卫；3 组 × 0.08% Taker / 0.03% Maker / 0.02% VIP0 Maker）

| 场次 | 模式 | 0.08% | 0.03% Maker | 0.02% VIP0 | MDD | AI 被拒占比 | AI 残仓小时 | 最低保证金率 | 降杠杆 | Phase 33 同格：被拒 / 残仓 / 夏普 | 恒等式误差 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t34_recent_perp_k1000_binance_usdm_realloc` | skip_and_reallocate | 2.3326 | 2.4091 | 2.4586 | -11.39% | 1.07% | 109 | 85.03% | 0 | 5.90% / 219 / 2.3677 | 5.3e-15 |
| `t34_recent_perp_k1000_binance_usdm_u10_realloc` | skip_and_reallocate | 2.2881 | 2.3923 | 2.4013 | -11.42% | 1.40% | 127 | 84.69% | 0 | 6.27% / 237 / 2.3398 | 1.2e-14 |
| `t34_recent_perp_k2000_binance_usdm_realloc` | skip_and_reallocate | 2.3753 | 2.4350 | 2.4544 | -11.07% | 5.68% | 219 | 82.78% | 0 | 5.47% / 192 / 2.3771 | 1.8e-15 |
| `t34_5y_perp_k1000_binance_usdm_realloc` | skip_and_reallocate | 1.8440 | 1.9006 | 1.9499 | -12.89% | 4.42% | 564 | 65.15% | 0 | 7.52% / 617 / 1.8365 | 7.1e-15 |
| `t34_5y_perp_k1000_binance_usdm_u10_realloc` | skip_and_reallocate | 1.8372 | 1.9294 | 1.9421 | -13.06% | 4.32% | 595 | 63.98% | 0 | 7.58% / 659 / 1.8060 | 7.1e-15 |
| `t34_5y_perp_k2000_binance_usdm_realloc` | skip_and_reallocate | 1.8191 | 1.9123 | 1.9075 | -13.64% | 3.50% | 296 | 63.71% | 0 | 3.58% / 211 / 1.8255 | 8.9e-15 |
| `t34_recent_perp_k1000_binance_usdm_skip` | skip_unaffordable | 2.3980 | 2.4124 | 2.5036 | -11.24% | 1.15% | 101 | 85.87% | 0 | 5.90% / 219 / 2.3677 | 3.6e-15 |
| `t34_5y_perp_k1000_binance_usdm_skip` | skip_unaffordable | 1.7973 | 1.8819 | 1.8983 | -14.28% | 4.34% | 542 | 66.67% | 0 | 7.52% / 617 / 1.8365 | 7.1e-15 |

### 3.1 `K_SC_EXEC34` 联合四项：0 / 4 → 不过线

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| 近期与 5Y $1k binance_usdm 0.08% AI 腿被拒名义占比均 < 3.0% | FAIL | items(recent(rejected_share=0.0107; reference=0.0590); 5y(rejected_share=0.0442; reference=0.0752)) |
| 近期与 5Y $1k binance_usdm 0.08% AI 残仓小时较 Phase 33 Q_v3_perp 均下降 ≥ 70% | FAIL | items(recent(residual_hours=109.0000; reference=219.0000; drop_ratio=0.5023); 5y(residual_hours=564.0000; reference=617.0000;…); drop_threshold=0.7000 |
| 双窗 $1k / $2k × 0.08% / 0.02% VIP0 净夏普均 ≥ Q_v3_perp − 0.02 | FAIL | items(recent 1000 0.0800%(cand=2.3326; reference=2.3677; delta=-0.0351); recent 1000 vip0(cand=2.4586; reference=2.4963; delt…) |
| 保证金率 ≥ 40%、降杠杆 ≤ 3、MDD（近期 ≥ −0.125、5Y ≥ −0.135）全部保持过线，累计修正 conservative_equity 恒等式误差 ≤ 1e-9 | FAIL | items(recent 1000 0.0800%(min_margin_ratio=0.8503; deleverage=0.0000; mdd=-0.1139; mdd_floor=-0.1250; identity_error=0.0000; …) |

## 4. Track 2 · 第二代正交 AI（8 维内生结构特征 × `cs_vol_orth` 标签）

### 4.1 五场训练（21 折 × 9 种子；0.08% 基准档 / 0.15% 压力档 / 六时点 / 极差 / 换手）

| 对象 | 标签 / 宽度 | 0.08% | 0.15% | 六时点中位 | 最差 | MDD | 极差 | 换手 | \|ρ\| vs T3 | \|ρ(pred, vol)\| | 偏秩相关中位 | 偏秩正格 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LGBM` | 基线 28 维 | 1.2479 | 0.9819 | 1.1825 | 0.8657 | -15.77% | 0.3612 | 60.8× | 0.146 | 0.755 | —（控制变量） | — |
| `MLP` | 基线 28 维 | 1.2441 | 0.9632 | 1.1904 | 0.8707 | -13.73% | 0.0989 | 76.0× | 0.069 | 0.783 | —（控制变量） | — |
| `p34_lgbm_36d_res` | cs_residual / 36 维 | 1.5873 | 1.3430 | 1.3620 | 1.1540 | -12.81% | 0.3985 | 79.0× | 0.013 | 0.765 | 0.0288 | 18 / 18 |
| `p34_lgbm_28d_vorth` | cs_vol_orth / 28 维 | 0.7804 | 0.5618 | 0.8459 | 0.6258 | -12.40% | 0.1262 | 45.3× | 0.076 | 0.586 | 0.0208 | 18 / 18 |
| `p34_lgbm_36d_vorth` | cs_vol_orth / 36 维 | 1.6299 | 1.3910 | 1.0597 | 0.6517 | -10.77% | 0.6447 | 56.0× | 0.074 | 0.639 | 0.0296 | 18 / 18 |
| `p34_mlp_36d_res` | cs_residual / 36 维 | 1.5418 | 1.2087 | 1.2759 | 1.0953 | -12.58% | 0.5096 | 90.1× | 0.021 | 0.746 | 0.0352 | 18 / 18 |
| `p34_mlp_36d_vorth` | cs_vol_orth / 36 维 | 1.4940 | 1.2388 | 1.1101 | 1.0400 | -11.03% | 0.2971 | 74.7× | 0.063 | 0.693 | 0.0345 | 18 / 18 |

### 4.2 四个零重训融合格（规则 = REGIME_D；连续 0.08% / 0.15% / 0.02% VIP0 + $1k / $2k binance_usdm）

| 格 | 判定分支 | 连续 0.08% | 0.15% | 六时点中位 | 最差 | MDD | 换手 | \|ρ\| vs T3 | \|ρ\| vs REGIME_D | $1k 0.08% | $2k 0.08% | $1k 被拒占比 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p23_blend_best_regime_d`（参照） | — | 1.6438 | 1.4624 | 1.1760 | 0.9589 | -12.60% | 55.7× | 0.062 | — | — | — | — |
| `p34_blend_36d_res_regd` | A | 1.4258 | 1.2180 | 1.3194 | 1.0307 | -11.48% | 59.1× | 0.026 | 0.750 | 1.4600 | 1.5356 | 8.81% |
| `p34_blend_36d_vorth_regd` | B_standalone | 1.8617 | 1.6961 | 1.6816 | 1.3530 | -10.14% | 47.2× | 0.060 | 0.610 | 1.7044 | 1.7909 | 10.89% |
| `p34_blend_regd_vorth_7030` | B_overlay | 1.6458 | 1.4939 | 1.4419 | 1.2476 | -13.13% | 40.6× | 0.077 | 0.838 | 1.6933 | 1.6836 | 10.68% |
| `p34_blend_36d_res_vorth_7030` | diagnostic | 1.7461 | 1.5769 | 1.4329 | 1.1245 | -10.64% | 47.2× | 0.010 | 0.736 | 1.7414 | 1.8045 | 13.01% |

### 4.3 物理体检 ①：预测与 `vol_168h` 的截面 Spearman（逐时点算 → 每组中位 → 跨组中位）

| 对象 | ρ 中位（带号） | \|ρ\| 中位 | ρ 均值 | \|组中位\| 的跨组中位 | 每组时点数 |
|:---|---:|---:|---:|---:|---:|
| `REGIME_D` | -0.811 | 0.811 | -0.718 | 0.811 | 11508 |
| `LGBM` | -0.755 | 0.755 | -0.668 | 0.755 | 11508 |
| `MLP` | -0.783 | 0.783 | -0.688 | 0.783 | 11508 |
| `p34_lgbm_36d_res` | -0.765 | 0.765 | -0.693 | 0.765 | 11508 |
| `p34_lgbm_28d_vorth` | -0.585 | 0.586 | -0.528 | 0.585 | 11508 |
| `p34_lgbm_36d_vorth` | -0.639 | 0.639 | -0.586 | 0.639 | 11508 |
| `p34_mlp_36d_res` | -0.746 | 0.746 | -0.666 | 0.746 | 11508 |
| `p34_mlp_36d_vorth` | -0.693 | 0.693 | -0.630 | 0.693 | 11508 |
| `p34_blend_36d_res_regd` | -0.791 | 0.791 | -0.724 | 0.791 | 11508 |
| `p34_blend_36d_vorth_regd` | -0.707 | 0.707 | -0.655 | 0.707 | 11508 |
| `p34_blend_regd_vorth_7030` | -0.811 | 0.811 | -0.731 | 0.811 | 11508 |
| `p34_blend_36d_res_vorth_7030` | -0.780 | 0.780 | -0.718 | 0.780 | 11508 |

### 4.4 物理体检 ②：全对象 18 格（3 组 × 6 时点）两两预测相关的中位（上三角；对角为 1）

| 对象 | REGIME_D | LGBM | MLP | lgbm_36d_res | lgbm_28d_vorth | lgbm_36d_vorth | mlp_36d_res | mlp_36d_vorth | blend_36d_res_regd | blend_36d_vorth_regd | blend_regd_vorth_7030 | blend_36d_res_vorth_7030 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REGIME_D` | 1 | 0.66 | 0.62 | 0.65 | 0.55 | 0.54 | 0.59 | 0.53 | 0.87 | 0.77 | 0.97 | 0.86 |
| `LGBM` | 0.66 | 1 | 0.66 | 0.82 | 0.76 | 0.64 | 0.62 | 0.56 | 0.59 | 0.53 | 0.65 | 0.59 |
| `MLP` | 0.62 | 0.66 | 1 | 0.64 | 0.59 | 0.53 | 0.82 | 0.76 | 0.57 | 0.52 | 0.62 | 0.57 |
| `lgbm_36d_res` | 0.65 | 0.82 | 0.64 | 1 | 0.69 | 0.77 | 0.70 | 0.63 | 0.73 | 0.66 | 0.68 | 0.73 |
| `lgbm_28d_vorth` | 0.55 | 0.76 | 0.59 | 0.69 | 1 | 0.80 | 0.54 | 0.53 | 0.51 | 0.59 | 0.59 | 0.55 |
| `lgbm_36d_vorth` | 0.54 | 0.64 | 0.53 | 0.77 | 0.80 | 1 | 0.59 | 0.61 | 0.61 | 0.73 | 0.62 | 0.66 |
| `mlp_36d_res` | 0.59 | 0.62 | 0.82 | 0.70 | 0.54 | 0.59 | 1 | 0.89 | 0.69 | 0.63 | 0.63 | 0.69 |
| `mlp_36d_vorth` | 0.53 | 0.56 | 0.76 | 0.63 | 0.53 | 0.61 | 0.89 | 1 | 0.63 | 0.68 | 0.61 | 0.66 |
| `blend_36d_res_regd` | 0.87 | 0.59 | 0.57 | 0.73 | 0.51 | 0.61 | 0.69 | 0.63 | 1 | 0.87 | 0.91 | 0.99 |
| `blend_36d_vorth_regd` | 0.77 | 0.53 | 0.52 | 0.66 | 0.59 | 0.73 | 0.63 | 0.68 | 0.87 | 1 | 0.88 | 0.93 |
| `blend_regd_vorth_7030` | 0.97 | 0.65 | 0.62 | 0.68 | 0.59 | 0.62 | 0.63 | 0.61 | 0.91 | 0.88 | 1 | 0.93 |
| `blend_36d_res_vorth_7030` | 0.86 | 0.59 | 0.57 | 0.73 | 0.55 | 0.66 | 0.69 | 0.66 | 0.99 | 0.93 | 0.93 | 1 |

### 4.5 物理体检 ③：控制 `p23_lgbm_base_v2 + p23_mlp_base_v2` 后对 `y_res` 的 18 格偏秩相关（每格 = 逐时点均值；另报 18 格中位与正格数）

| 探针 | 全窗中位 | 正格 | 早期中位 | 正格 | 近期中位 | 正格 | 原始 RankIC 均值 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `REGIME_D` | 0.0045 | 14 / 18 | 0.0062 | 14 | 0.0024 | 11 | 0.1027 |
| `p34_lgbm_36d_res` | 0.0288 | 18 / 18 | 0.0394 | 18 | 0.0160 | 18 | 0.1002 |
| `p34_lgbm_28d_vorth` | 0.0208 | 18 / 18 | 0.0168 | 18 | 0.0265 | 18 | 0.0882 |
| `p34_lgbm_36d_vorth` | 0.0296 | 18 / 18 | 0.0329 | 18 | 0.0249 | 18 | 0.0935 |
| `p34_mlp_36d_res` | 0.0352 | 18 / 18 | 0.0438 | 18 | 0.0254 | 18 | 0.1036 |
| `p34_mlp_36d_vorth` | 0.0345 | 18 / 18 | 0.0402 | 18 | 0.0303 | 18 | 0.1002 |
| `p34_blend_36d_res_regd` | 0.0375 | 18 / 18 | 0.0480 | 18 | 0.0244 | 18 | 0.1079 |
| `p34_blend_36d_vorth_regd` | 0.0376 | 18 / 18 | 0.0421 | 18 | 0.0287 | 18 | 0.1036 |
| `p34_blend_regd_vorth_7030` | 0.0286 | 18 / 18 | 0.0336 | 18 | 0.0237 | 18 | 0.1074 |
| `p34_blend_36d_res_vorth_7030` | 0.0385 | 18 / 18 | 0.0462 | 18 | 0.0270 | 18 | 0.1079 |

- 样本行（每组）：{"g1": 229724, "g2": 229724, "g3": 229724}；偏秩相关定义：每格 = 该组该时点全部决策时点的偏秩相关均值；控制 = p23_lgbm_base_v2 与 p23_mlp_base_v2 的组级预测；标签 = 24H 截面残差收益 y_res。

### 4.6 REGIME_D 最惨 10% 错单日与逐年夏普 / LOYO

| 对象 | 天数 | 参照累计 | 候选累计 | 改善 | 2023 夏普 | LOYO ΔSharpe（剔最大年） | 剔除年 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `p34_lgbm_36d_res` | 192 | -87.79% | -74.77% | +0.1302 | -0.0416 | -0.3017 | 2024 |
| `p34_lgbm_28d_vorth` | 192 | -87.79% | -64.25% | +0.2354 | -0.7402 | -1.0731 | 2024 |
| `p34_lgbm_36d_vorth` | 192 | -87.79% | -57.74% | +0.3005 | 0.8422 | -0.2400 | 2026 |
| `p34_mlp_36d_res` | 192 | -87.79% | -80.39% | +0.0740 | 0.7065 | -0.2235 | 2023 |
| `p34_mlp_36d_vorth` | 192 | -87.79% | -77.16% | +0.1062 | 0.7949 | -0.2258 | 2024 |
| `p34_blend_36d_res_regd` | 192 | -87.79% | -83.96% | +0.0383 | 0.3044 | -0.3349 | 2024 |
| `p34_blend_36d_vorth_regd` | 192 | -87.79% | -73.03% | +0.1476 | 1.3751 | -0.0696 | 2023 |
| `p34_blend_regd_vorth_7030` | 192 | -87.79% | -83.18% | +0.0460 | 0.3392 | -0.0126 | 2026 |
| `p34_blend_36d_res_vorth_7030` | 192 | -87.79% | -81.78% | +0.0601 | 0.3687 | +0.0925 | 2026 |
| `REGIME_A` | 192 | -87.79% | -86.68% | +0.0111 | 0.0377 | — | — |

逐年净夏普（三组均值日收益；2021 为 3 ~ 12 月、2026 为 1 ~ 5 月）：

| 对象 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | LOYO 最差 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `REGIME_D` | 1.7424 | 2.4589 | 0.0001 | 1.2406 | 4.2675 | 0.4126 | 1.1878 |
| `LGBM` | 1.5218 | 1.9681 | -0.5288 | 1.6305 | 2.9222 | -1.9330 | 0.8787 |
| `MLP` | 0.8836 | 2.3001 | -0.0139 | 1.4434 | 3.3456 | 0.1918 | 0.9784 |
| `p34_lgbm_36d_res` | 2.1323 | 2.5986 | -0.0416 | 2.4879 | 1.4056 | 0.8173 | 1.4161 |
| `p34_lgbm_28d_vorth` | 1.0646 | 1.8221 | -0.7402 | 1.5615 | 0.6062 | 0.4850 | 0.6577 |
| `p34_lgbm_36d_vorth` | 2.0233 | 1.8053 | 0.8422 | 2.3242 | 0.6282 | 2.6025 | 1.4919 |
| `p34_mlp_36d_res` | 1.2818 | 2.9274 | 0.7065 | 1.8057 | 2.7579 | -0.0262 | 1.3870 |
| `p34_mlp_36d_vorth` | 1.3630 | 2.7515 | 0.7949 | 2.1224 | 2.0327 | 0.7245 | 1.4308 |
| `p34_blend_36d_res_regd` | 1.2509 | 2.3426 | 0.3044 | 2.0242 | 2.7403 | 0.7627 | 1.3231 |
| `p34_blend_36d_vorth_regd` | 1.8403 | 2.6622 | 1.3751 | 2.1773 | 2.0035 | 1.5280 | 1.7783 |
| `p34_blend_regd_vorth_7030` | 1.3664 | 2.4841 | 0.3392 | 1.8868 | 3.9695 | 1.0793 | 1.3766 |
| `p34_blend_36d_res_vorth_7030` | 1.4440 | 3.0039 | 0.3687 | 2.1177 | 3.2288 | 1.5124 | 1.6201 |

### 4.7 三张门槛逐项

**`K_ORTH34_BRANCH_A`（`p34_blend_36d_res_regd` 对 REGIME_D）**：2 / 6 → 不过线

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| UTC 00 0.08% ≥ 1.6738（+0.03）或（6 时点中位 ≥ 1.226 且 UTC 00 ≥ 1.6438） | FAIL | utc00_08=1.4258; six_phase_median=1.3194; reference_utc00_08=1.6438; reference_six_phase_median=1.1760; direct=否; alt=否；门槛 utc00_08_direct_min=1.6738; six_phase_median_alt_min=1.2260; utc00_08_alt_min=1.6438 |
| 6 时点最差 ≥ 0.959 | PASS | six_phase_min=1.0307; six_phase_median=1.3194; per_phase(0=1.4258; 4=1.3824; 8=1.2008; 12=1.0307; 16=1.2563; 20=1.4724); reference_min=0.9589；门槛 0.9590 |
| 0.15% 压力档 ≥ 1.4624 | FAIL | utc00_15=1.2180; reference_utc00_15=1.4624；门槛 1.4624 |
| 日线 MDD ≥ -0.13、三组极差 ≤ 0.18、年化换手 ≤ 65.0× | FAIL | mdd=-0.1148; seed_range=0.3006; ann_turnover=59.0957; reference(mdd=-0.1260; seed_range=0.1820; ann_turnover=55.7087)；门槛 mdd_min=-0.1300; seed_range_max=0.1800; ann_turnover_max=65.0000 |
| 剔除 Δ_year 最大单年后 LOYO ΔSharpe ≥ 0.0 | FAIL | loyo_delta=-0.3349; dropped_year=2024; max_delta_year=0.7836; delta_year(2021=-0.4915; 2022=-0.1163; 2023=0.3043; 2024=0.7836; 2025=-1.5271; 2026=0.3501)；门槛 0.0000 |
| 与 T3_ASVOL 日收益 \|ρ\| ≤ 0.25 | PASS | abs_corr=0.0264; overlap_days(g1=912; g2=912; g3=912)；门槛 0.2500 |

**`K_ORTH34_BRANCH_B_STANDALONE`（`p34_blend_36d_vorth_regd` 机制体检）**：3 / 4 → 不过线

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| 预测与 vol_168h 截面绝对相关中位较 REGIME_D 下降 ≥ 0.3 | FAIL | candidate(median_rho=-0.7068; median_abs_rho=0.7068; mean_rho=-0.6549; abs_of_median_signed=0.7068; by_group()); reference(median_rho=-0.8105; median_abs_rho=0.8105; mean_rho=-0.7180; abs_of_median_signed=0.8105; by_group()); drop=0.1038；门槛 0.3000 |
| 与 REGIME_D 日收益相关 \|ρ\| ≤ 0.65（或 18 格预测相关中位 \|ρ\| ≤ 0.6） | PASS | daily_abs_corr(median_abs_by_group=0.6098; by_group(g1=0.5973; g2=0.6157; g3=0.6098); mean_series=0.6825); pred_corr18(median=0.7693; median_abs=0.7693; cells(g1@00=0.7756; g1@04=0.7783; g1@08=0.7791; g1@12=0.7756; g1@16=0.7722; g1@20=0.7…)；门槛 max_abs_daily_corr_vs_regd=0.6500; max_abs_pred_corr18_vs_regd=0.6000 |
| 控制 LGBM + MLP 后 18 格偏秩相关中位 > 0.0 且正格 ≥ 12 / 18 | PASS | full(median=0.0376; n_cells=18; n_positive=18); early(median=0.0421; n_cells=18; n_positive=18); recent(median=0.0287; n_cells=18; n_positive=18); cells(g1@00(full=0.0394; early=0.0460; recent=0.0322; raw_rank_ic=0.1070; n_timestamps=1917)…；门槛 partial_rank_corr_median_gt=0.0000; partial_rank_corr_pos_cells_min=12 |
| 单腿 0.08% 净夏普 ≥ 0.7 且 6 时点中位 ≥ 0.65 | PASS | utc00_08=1.8617; six_phase_median=1.6816; six_phase_min=1.3530; mdd=-0.1014; ann_turnover=47.2340；门槛 utc00_08_min=0.7000; six_phase_median_min=0.6500 |

**`K_ORTH34_BRANCH_B_OVERLAY`（`p34_blend_regd_vorth_7030` 对 REGIME_D）**：4 / 5 → 不过线

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| 6 时点中位 > 1.206 且最差 ≥ 0.959 | PASS | six_phase_median=1.4419; six_phase_min=1.2476; per_phase(0=1.6458; 4=1.2710; 8=1.2476; 12=1.5500; 16=1.3475; 20=1.5363); reference_median=1.1760；门槛 six_phase_median_gt=1.2060; six_phase_worst_min=0.9590 |
| UTC 00 0.08% ≥ 1.6438（或 MDD 改善 ≥ 0.01 且夏普 ≥ 1.62） | PASS | utc00_08=1.6458; reference_utc00_08=1.6438; mdd=-0.1313; reference_mdd=-0.1260; mdd_improvement=-0.0053; main=是; alt=否；门槛 utc00_08_min=1.6438; mdd_alt_improvement_min=0.0100; utc00_08_alt_min=1.6200 |
| REGIME_D 最惨 10% 错单日（192 天）累计净收益改善 > 0.0 | PASS | quantile=0.1000; n_days=192; n_window_days=1918; first_day=2021-03-09; last_day=2026-05-31; reference_cum_return=-0.8779; candidate_cum_return=-0.8318; improvement=0.0460; reference_mean_daily=-0.0109; candidate_mean_daily=-0.0092; definit…；门槛 0.0000 |
| 剔除 Δ_year 最大单年后 LOYO ΔSharpe ≥ 0.0 | FAIL | loyo_delta=-0.0126; dropped_year=2026; max_delta_year=0.6667; delta_year(2021=-0.3760; 2022=0.0252; 2023=0.3391; 2024=0.6463; 2025=-0.2979; 2026=0.6667)；门槛 0.0000 |
| 与 T3_ASVOL 日收益 \|ρ\| ≤ 0.25 | PASS | abs_corr=0.0769; overlap_days(g1=912; g2=912; g3=912)；门槛 0.2500 |

### 4.8 配对 Bootstrap（净夏普差 [90% 区间]；「跨零」= 区间含 0）

| 对照 | ΔSharpe |
|:---|---:|
| p34_blend_36d_res_regd - REGIME_D（连续 0.08%） | -0.218 [-0.629, +0.338] 跨零 |
| p34_blend_36d_vorth_regd - REGIME_D（连续 0.08%） | +0.218 [-0.390, +0.825] 跨零 |
| p34_blend_regd_vorth_7030 - REGIME_D（连续 0.08%） | +0.002 [-0.310, +0.403] 跨零 |
| p34_blend_36d_res_vorth_7030 - REGIME_D（连续 0.08%） | +0.102 [-0.386, +0.684] 跨零 |
| p34_lgbm_36d_res - LGBM（连续 0.08%） | +0.339 [-0.228, +1.021] 跨零 |
| p34_lgbm_28d_vorth - LGBM（连续 0.08%） | -0.468 [-0.984, +0.271] 跨零 |
| p34_lgbm_36d_vorth - LGBM（连续 0.08%） | +0.382 [-0.351, +1.179] 跨零 |
| p34_mlp_36d_res - MLP（连续 0.08%） | +0.298 [-0.147, +0.729] 跨零 |
| p34_mlp_36d_vorth - MLP（连续 0.08%） | +0.250 [-0.203, +0.738] 跨零 |

### 4.9 DSR 试验池更新（只计本阶段及更早入库的运行）

- 纳入 129 场、`n_raw` 387、`N_eff` 3.1700（登记对照 3.11：突破）、`sr_var_daily` 3.989e-04、期望最大夏普（年化）按 `n_raw` 1.1350 / 按 `N_eff` 0.3407；本阶段入库训练场 ['p34_lgbm_28d_vorth', 'p34_lgbm_36d_res', 'p34_lgbm_36d_vorth', 'p34_mlp_36d_res', 'p34_mlp_36d_vorth']；逐阶段 [["阶段十三-A2", 3, 9], ["阶段十三-A", 4, 12], ["阶段十四-G2", 7, 21], ["阶段十五-B", 4, 12], ["阶段十六", 8, 24], ["阶段十七", 4, 12], ["阶段十八", 15, 45], ["阶段十九", 6, 18], ["阶段二十", 11, 33], ["阶段二十一", 8, 24], ["阶段二十二", 2, 6], ["阶段二十三", 13, 39], ["阶段二十四", 2, 6], ["阶段二十五", 5, 15], ["阶段二十六", 8, 24], ["阶段二十七", 6, 18], ["阶段二十八", 10, 30], ["阶段二十九", 1, 3], ["阶段三十", 5, 15], ["阶段三十二", 2, 6], ["阶段三十四", 5, 15]]。

## 5. 条件触发 Track 2C

- 触发条件 `branch_A_passed or branch_B_passed`：分支 A 不过线、分支 B 不过线 → **未触发（零运行）**；叠加 Track 1 的 `affordability_mode` = `None`（Track 1 未过线，守卫关闭）；登记网格 ['recent $1000 binance_usdm', 'recent $2000 binance_usdm', '5y $1000 binance_usdm', '5y $2000 binance_usdm']。

## 6. Track 3 · 离线模拟盘 v2（`K_PAPER_V2_34` 五项现场核验）

**结论：5 / 5 → 过线**（冒烟工作区 `outputs/_paper_v2/_compare_smoke`，不入库）

| 检查项 | 结论 | 读数 |
|:---|---:|---:|
| ① AST / 正则安全扫描 0 违规（禁令记号 / 网络与进程模块导入 / 行情路径白名单 / 主机名） | PASS | []；门槛 0 |
| ② src/paper/ 0 字节变动（相对分支起点 ff2ddf2 与工作树；reports/paper/ 同样干净） | PASS | ok=是; base=ff2ddf2; diff_vs_base=; diff_vs_head=; status_porcelain= |
| ③ 离线 --smoke-test 对 3 支柱 $1k 与 4 支柱 $2k 全通（冻结 → 回放 → 哈希链入账 → 校验；各 48 小时） | PASS | q_v3_perp_k1000(closed_loop_ok=是; n_hours=48); q_v3_k2000(closed_loop_ok=是; n_hours=48) |
| ④ 双影子账本逐小时会计恒等式误差 ≤ 1e-10 | PASS | q_v3_perp_k1000=0.0000; q_v3_k2000=0.0000；门槛 0.0000 |
| ⑤ 哈希链篡改拦截（改 1 字节即拒）、清单 / 快照绑定与 --replay-booked 幂等重放全部通过 | PASS | q_v3_perp_k1000(idempotent=是; chain_1_byte_refused=是; replay_refused=是; frozen_member_1_byte_refused=是; changed_config_refused=是); q_v3_k2000(idempotent=是; chain_1_byte_refused=是; replay_refused=是; frozen_member_1_byte_refused=是; changed_c… |

| 模板 | 腿 | 资金 | 回放小时 | 恒等式最大误差 | --replay-booked 幂等 | 篡改拦截：账本 1 字节 / 重放 / 冻结成员 1 字节 / 改配置 | B 账 Maker 成交率 | 链尾哈希 | 训练窗右端 < 封存起点 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q_v3_perp_k1000` | cta + oi + ai | $1,000 | 48 | 1.14e-12 | 是 | 拒 / 拒 / 拒 / 拒 | 1.000 | `8fad1bde348abb2b…` | 2024-07-18 < 2026-06-01 |
| `q_v3_k2000` | cta + carry + oi + ai | $2,000 | 48 | 2.73e-12 | 是 | 拒 / 拒 / 拒 / 拒 | 1.000 | `666a0a279694ab7f…` | 2024-07-18 < 2026-06-01 |

- 哈希链记录数 = 回放小时数（各 48）；守卫模式 `skip_and_reallocate`（两份模板）与逐币离散档 `binance_usdm` 经 `exchange_filters` 裁决；A 账 = 0.08% Taker 逐币离散、B 账 = 0.02% VIP0 触价回退 Maker 逐币离散。

## 7. 结论

- 千 U 执行：`K_SC_EXEC34` AI 独立格 不过线、联合四项 不过线；主模式 `skip_and_reallocate` 只是机械选定的较好者，不足以作为 `Q_v3_perp` 千 U 执行的新默认（是否设为默认留研发团队裁定）。
- 第二代正交 AI：分支 A 2 / 6、分支 B 机制体检 3 / 4 + 叠加准入 4 / 5；没有分支过线，Track 2C 未触发（零运行）；现役路线 `C0-seq` / `REGIME_D` 保留。
- 离线模拟盘 v2：K_PAPER_V2_34：5 / 5（过线）；只做离线合成行情验证，不构成任何实盘前瞻证据。
- 全部新开关默认仍关闭（`trading.affordability_mode` / `window.xsec_struct_features` / `window.label_mode: cs_vol_orth`），关闭时阶段九 ~ 三十三已入库结果逐字节复现；本报告只描述、不提名；封存盲测集与实盘前瞻封存区零读取。
