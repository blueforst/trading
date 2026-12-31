# 阶段三十三 Track 2B 格 `p33_tcn_zscore`

- p32_tcn_ca 仅切 cs_zscore（1.00 / 0.25）；预测来源 `p32_tcn_ca`；规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`
- 窗口 2021-03-01 ~ 2026-05-31（1918 天，21 折）；路径开关 {'resize_fraction': None, 'regime_scale_mode': 'off', 'regime_defillama_lag': 1, 'exclude_top_adv_k': 0, 'short_weight_scale': 1.0, 'signal_mode': 'cs_zscore'}

| 集成组 | 0.08% | 0.15% | 0.03% Maker | 0.02% VIP0 Maker | MDD（0.08%） | 年化换手（0.08%） | RankIC |
|:---|---:|---:|---:|---:|---:|---:|---:|
| g1 | 0.5053 | 0.4152 | 0.6099 | 0.6314 | -27.15% | 32.4× | 0.1004 |
| g2 | 0.7572 | 0.6583 | 0.8669 | 0.8725 | -23.06% | 35.8× | 0.1019 |
| g3 | 0.8607 | 0.6609 | 0.9661 | 0.9402 | -17.81% | 45.0× | 0.1001 |

- 只读重放、零重训；耗时 201.8 秒。
