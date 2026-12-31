# 阶段三十三 Track 2B 格 `p33_asym_orth_ctrl`

- 空头敞口匹配对照（统一 short_weight_scale）；预测来源 `p32_mlp_asym_ls`；规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`
- 窗口 2021-03-01 ~ 2026-05-31（1918 天，21 折）；路径开关 {'resize_fraction': None, 'regime_scale_mode': 'off', 'regime_defillama_lag': 1, 'exclude_top_adv_k': 0, 'short_weight_scale': 1.0, 'signal_mode': 'cs_demean'}

| 集成组 | 0.08% | 0.15% | 0.03% Maker | 0.02% VIP0 Maker | MDD（0.08%） | 年化换手（0.08%） | RankIC |
|:---|---:|---:|---:|---:|---:|---:|---:|
| g1 | 1.2799 | 0.9373 | 1.4982 | 1.5576 | -12.23% | 87.6× | 0.0929 |
| g2 | 0.9582 | 0.6350 | 1.1502 | 1.1943 | -17.35% | 68.8× | 0.0888 |
| g3 | 1.4131 | 1.1336 | 1.5980 | 1.6392 | -13.17% | 82.4× | 0.0895 |

- 只读重放、零重训；耗时 181.4 秒。
