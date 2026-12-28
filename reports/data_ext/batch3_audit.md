# Phase 29 Track 1 · data_ext Batch 3 跨市场数据源审计（只读开发窗 2020-01-01 ~ 2026-05-31 23:00 UTC）

> Gate 1：passed（uv run pytest -n 3 --dist loadgroup -q -p no:cacheprovider -m not historical → 应收 2890 个测试全部完成：2890 passed、0 failed、0 error（无跳过）；应收清单出自一次带标记的可信收集，与 pytest 自己的反选计数和仓库源码的静态清点对账一致；逐项结果由测试记录里留档的脱敏 JUnit XML独立重算，与应收 ID、各结果清单、汇总行计数、必测范围逐项相符；其中必测项 1033 个 ID（反泄漏、资金、恢复、封存与记录器自身）全部实际通过；含反泄漏用例 6 条，0 个测试文件整文件属于 historical 层、不在 Gate 1 档；提交 9087b238fa3d（开始、结束与消费时都是这个提交且工作区干净，2026-12-28T11:46:49+00:00）；Ruff 恰好只有锁定目录 src/judge/ 既有的 6 条 B905；测试记录 scripts/compare_phase29.py --record-tests 产出）

> 决策时钟：每天 00:00 UTC，21 折开发验证窗 2021-03-01 ~ 2026-05-31；面板 `outputs/p29_dev_batch3_panel/macro_1h.parquet`（56,232 行 × 52 列）。只读体检、不构成任何特征或模型的提名。

## (a) 覆盖率与质量

| 源 | 数据集 | 可得 | 行数 | 分组数 | 最早 | 最晚 | 重复键 | 乱序 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| fred | fred_macro_1d | 是 | 9,949 | 6 | 2019-01-02 | 2026-05-31 | 0 | 0 |
| cm | binance_cm_quarterly_1h | 是 | 308,627 | 52 | 2020-09-01 00:00:00+00:00 | 2026-05-31 23:00:00+00:00 | 0 | 0 |
| funding | deribit_perp_funding_1h | 是 | 112,302 | 2 | 2020-01-01 01:00:00+00:00 | 2026-05-31 23:00:00+00:00 | 0 | 0 |
| defillama | defillama_onchain_1d | 是 | 12,727 | 4 | 2014-02-17 | 2026-05-31 | 0 | 0 |

COIN-M：季度交割合约 50 个、永续 2 个；收盘非有限值占比 0.0000。

## (b) 因果证明

- 逐列 `max(available_time − t)` 的最大值：0 毫秒（38 / 39 列有证明；要求 ≤ 0）。
- as-of 水平列的边界抽样（记录的 `available_time` 前一小时不得用到它、当小时必须用到它）：`vix_level` 200 条 通过；`hy_oas_level` 200 条 通过；`defi_tvl_level` 200 条 通过；`dex_vol_level` 200 条 通过。
- `join_asof` 独立重算：`vix_level` 最大绝对差 0；`hy_oas_level` 最大绝对差 0；`defi_tvl_level` 最大绝对差 0；`dex_vol_level` 最大绝对差 0。

## (c) 正交性（逐日 Spearman，21 折窗）

| 列 | 天数 | 对 28 维 max abs rho | 最相关的旧特征 | 对 Batch 2 市场级 max abs rho | 最相关的 Batch 2 列 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| cb_btc_prem_z_168h | 1,918 | 0.333 | pos_in_168h | 0.087 | stable_mcap_chg_30d_lag2d |
| defi_tvl_chg_30d | 1,918 | 0.599 | fund_sum_72h | 0.411 | stable_mcap_chg_30d |
| dxy_chg_30d | 1,918 | 0.216 | hl_mean_168h | 0.077 | dvol_avail |
| vix_chg_20d | 1,918 | 0.171 | fund_sum_72h | 0.142 | btc_iv_rv_spread |
| nasdaq_ret_30d | 1,918 | 0.326 | hl_mean_168h | 0.185 | cb_btc_vol_share_24h |
| btc_q_front_basis_ann | 1,914 | 0.674 | fund_sum_168h | 0.554 | stable_mcap_chg_30d |
| eth_btc_dvol_spread | 1,894 | 0.213 | fund_sum_24h | 0.456 | cb_btc_vol_share_24h |
| deribit_binance_btc_fund_spread_7d | 1,918 | 0.364 | hl_mean_168h | 0.111 | btc_iv_rv_spread |
| vix_level | 1,918 | 0.340 | fund_sum_168h | 0.224 | stable_mcap_chg_30d |
| btc_term_slope | 1,559 | 0.322 | fund_sum_72h | 0.193 | stable_mcap_chg_30d_lag2d |
| hy_oas_level | 886 | 0.248 | hl_mean_168h | 0.209 | cb_btc_vol_share_24h |
| hy_oas_chg_30d | 844 | 0.368 | hl_mean_168h | 0.253 | btc_iv_rv_spread |
| us10y_chg_30d | 1,918 | 0.071 | fund_last_nonzero | 0.188 | dvol_avail |
| us_curve_10y_2y | 1,918 | 0.391 | hl_mean_168h | 0.635 | stable_mcap_chg_30d_lag2d |
| vix_level_lag3 | 1,918 | 0.344 | fund_sum_168h | 0.227 | stable_mcap_chg_30d |
| vix_chg_20d_lag3 | 1,918 | 0.180 | fund_sum_72h | 0.146 | btc_iv_rv_spread |
| dxy_chg_30d_lag3 | 1,918 | 0.219 | hl_mean_168h | 0.079 | dvol_avail |
| hy_oas_level_lag3 | 885 | 0.240 | hl_mean_168h | 0.214 | cb_btc_vol_share_24h |
| hy_oas_chg_30d_lag3 | 843 | 0.369 | hl_mean_168h | 0.251 | btc_iv_rv_spread |
| us10y_chg_30d_lag3 | 1,918 | 0.075 | fund_last_nonzero | 0.187 | dvol_avail |
| us_curve_10y_2y_lag3 | 1,918 | 0.392 | hl_mean_168h | 0.635 | stable_mcap_chg_30d_lag2d |
| nasdaq_ret_30d_lag3 | 1,918 | 0.324 | vol_168h | 0.181 | cb_btc_vol_share_24h |
| btc_q_next_basis_ann | 1,559 | 0.665 | fund_sum_168h | 0.684 | stable_mcap_chg_30d |
| eth_q_front_basis_ann | 1,914 | 0.675 | fund_sum_168h | 0.626 | stable_mcap_chg_30d |
| eth_btc_basis_spread | 1,914 | 0.221 | hl_mean_168h | 0.274 | stable_mcap_chg_30d |
| deribit_binance_btc_fund_spread_24h | 1,918 | 0.355 | fund_sum_24h | 0.128 | btc_iv_rv_spread |
| deribit_binance_eth_fund_spread_7d | 1,918 | 0.435 | hl_mean_168h | 0.291 | stable_mcap_chg_30d_lag2d |
| sol_eth_tvl_ratio_chg_30d | 1,871 | 0.226 | fund_sum_72h | 0.151 | stable_mcap_chg_30d |
| dex_vol_chg_30d | 1,918 | 0.420 | fund_sum_168h | 0.200 | cb_btc_vol_share_24h |
| defi_tvl_chg_30d_lag2 | 1,918 | 0.610 | fund_sum_168h | 0.416 | stable_mcap_chg_30d |
| sol_eth_tvl_ratio_chg_30d_lag2 | 1,870 | 0.232 | fund_sum_72h | 0.159 | stable_mcap_chg_30d |
| dex_vol_chg_30d_lag2 | 1,918 | 0.418 | fund_sum_168h | 0.199 | cb_btc_vol_share_24h |
| btc_front_dte | 1,914 | 0.096 | taker_imb_168h | 0.054 | btc_iv_rv_spread |
| eth_front_dte | 1,914 | 0.096 | taker_imb_168h | 0.054 | btc_iv_rv_spread |
| btc_n_valid_contracts | 1,918 | 0.077 | qvol_rel_24h_std | 0.090 | dvol_avail |
| deribit_btc_interest_24h | 1,918 | 0.530 | fund_sum_24h | 0.255 | stable_mcap_chg_30d |
| deribit_eth_interest_24h | 1,918 | 0.571 | fund_sum_72h | 0.137 | stable_mcap_chg_30d |
| binance_btc_fund_24h | 1,918 | 1.000 | fund_sum_24h | 0.328 | stable_mcap_chg_30d |
| defi_tvl_level | 1,918 | 0.195 | hl_mean_168h | 0.604 | stable_mcap_chg_30d_lag2d |
| dex_vol_level | 1,918 | 0.244 | qvol_rel_24h | 0.499 | stable_mcap_chg_30d_lag2d |
| fred_vix_avail_ms | 1,918 | 0.527 | hl_mean_168h | 0.391 | btc_iv_rv_spread |
| fred_avail | 1,918 | — | — | — | — |
| cm_avail | 1,918 | — | — | — | — |
| funding_avail | 1,918 | — | — | — | — |
| defillama_avail | 1,918 | — | — | — | — |

配对不足 30 天的列不计算。Batch 3 的派生列都是市场级（同一时点对全部币种相同），不做截面 Rank IC。

## (d) Regime 三分位体检（全窗三分位，只描述）

| 列 | 天数 | btc_fwd_7d 低 / 中 / 高（bps） | btc_fwd_30d 低 / 中 / 高（bps） | REGIME_D 低 / 中 / 高（bps） | MH7030 低 / 中 / 高（bps） | LGBM_PM 低 / 中 / 高（bps） | C0-seq 低 / 中 / 高（bps） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| stable_mcap_chg_30d | 1,918 | 低 -1.25 / 中 199.61 / 高 -12.33 | 低 165.81 / 中 648.04 / 高 -14.67 | 低 2.27 / 中 5.18 / 高 9.70 | 低 1.83 / 中 5.48 / 高 11.14 | 低 0.56 / 中 4.39 / 高 9.66 | 低 3.76 / 中 5.05 / 高 5.80 |
| defi_tvl_chg_30d | 1,918 | 低 11.02 / 中 94.53 / 高 80.48 | 低 90.81 / 中 587.67 / 高 120.79 | 低 2.80 / 中 4.28 / 高 8.53 | 低 2.95 / 中 4.80 / 高 10.20 | 低 0.42 / 中 4.00 / 高 10.41 | 低 0.10 / 中 6.38 / 高 7.75 |
| cb_btc_prem_z_168h | 1,918 | 低 -17.15 / 中 82.49 / 高 120.69 | 低 179.92 / 中 259.20 / 高 360.67 | 低 5.43 / 中 8.10 / 高 3.58 | 低 5.29 / 中 8.52 / 高 4.26 | 低 6.73 / 中 5.63 / 高 3.05 | 低 5.37 / 中 5.01 / 高 4.45 |
| dxy_chg_30d | 1,918 | 低 22.44 / 中 -35.72 / 高 199.30 | 低 128.59 / 中 1.35 / 高 670.26 | 低 5.85 / 中 7.90 / 高 2.66 | 低 4.97 / 中 8.37 / 高 5.33 | 低 2.71 / 中 6.23 / 高 5.88 | 低 2.72 / 中 4.75 / 高 6.85 |
| vix_chg_20d | 1,918 | 低 57.40 / 中 55.33 / 高 73.30 | 低 -121.35 / 中 415.03 / 高 505.86 | 低 4.06 / 中 10.61 / 高 2.40 | 低 4.34 / 中 9.65 / 高 4.33 | 低 4.16 / 中 7.79 / 高 3.05 | 低 0.54 / 中 9.91 / 高 3.89 |
| nasdaq_ret_30d | 1,918 | 低 86.35 / 中 32.78 / 高 66.90 | 低 295.43 / 中 167.41 / 高 337.10 | 低 4.41 / 中 3.22 / 高 10.23 | 低 5.98 / 中 3.03 / 高 8.67 | 低 3.33 / 中 3.53 / 高 7.71 | 低 5.16 / 中 1.79 / 高 6.01 |
| btc_iv_rv_spread | 1,894 | 低 47.89 / 中 102.82 / 高 18.13 | 低 307.48 / 中 406.48 / 高 43.46 | 低 4.02 / 中 4.60 / 高 8.00 | 低 3.96 / 中 4.84 / 高 8.53 | 低 2.87 / 中 4.16 / 高 6.84 | 低 2.62 / 中 3.82 / 高 6.52 |
| btc_q_front_basis_ann | 1,914 | 低 68.01 / 中 40.12 / 高 80.25 | 低 254.04 / 中 218.98 / 高 328.11 | 低 5.26 / 中 1.76 / 高 8.68 | 低 6.05 / 中 2.40 / 高 8.94 | 低 4.43 / 中 3.58 / 高 7.57 | 低 7.14 / 中 -0.40 / 高 7.57 |
| eth_btc_dvol_spread | 1,894 | 低 124.56 / 中 81.22 / 高 -36.95 | 低 681.82 / 中 157.50 / 高 -81.49 | 低 3.84 / 中 4.99 / 高 8.24 | 低 4.69 / 中 5.58 / 高 7.52 | 低 3.32 / 中 3.44 / 高 7.78 | 低 7.24 / 中 1.07 / 高 5.30 |
| deribit_binance_btc_fund_spread_7d | 1,918 | 低 15.87 / 中 57.15 / 高 113.01 | 低 16.23 / 中 370.79 / 高 412.60 | 低 5.07 / 中 6.34 / 高 6.57 | 低 6.21 / 中 6.88 / 高 5.24 | 低 5.30 / 中 4.57 / 高 5.79 | 低 4.73 / 中 1.45 / 高 6.65 |
| vix_level | 1,918 | 低 77.01 / 中 -12.75 / 高 121.77 | 低 331.95 / 中 111.24 / 高 356.83 | 低 8.26 / 中 3.66 / 高 4.36 | 低 8.67 / 中 2.62 / 高 6.49 | 低 7.87 / 中 1.40 / 高 5.06 | 低 6.41 / 中 1.04 / 高 7.45 |
| btc_term_slope | 1,559 | 低 35.05 / 中 69.12 / 高 128.05 | 低 67.30 / 中 144.41 / 高 385.97 | 低 7.96 / 中 1.76 / 高 7.12 | 低 7.40 / 中 2.00 / 高 8.15 | 低 6.21 / 中 3.62 / 高 4.94 | 低 5.59 / 中 -0.66 / 高 8.48 |

各档数字是该档日收益的日均（bps，跨集成组中位）；三分位边界取全窗样本的 1/3 与 2/3，只作描述、不是可交易的切分。

## 策略来源

| 代号 | run_id | 目录 |
| :--- | :--- | :--- |
| REGIME_D | p23_blend_best_regime_d | reports/indep_ai/phase23_orthogonal_alpha/runs |
| MH7030 | p28_mh_24_168_7030 | reports/indep_ai/phase28_mh/runs |
| LGBM_PM | p23_lgbm_pm | reports/indep_ai |
| C0-seq | p16_c0_seq | reports/indep_ai |

## 封存与读入闸门

全部读入（Batch 3 四源正式版本、导出面板、开发面板 BTC 行、四条策略汇总）都断言不越 2026-06-01；策略汇总读前经配置快照认定 21 折开发窗
