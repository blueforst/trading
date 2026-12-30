# 阶段三十二 · 格 `p32_blend_asym_unif_regd`

- 轨 2；主侧预测 `p32_mlp_asym_ls`；多空解耦变换 `unif_short`；融合侧 `p23_lgbm_base_v2` 0.5000
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': 0.5, 'regime_scale_mode': 'defensive', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.6603 | 1.4512 | -10.36% | 21.63% | 55.1× | 5974 |
| g2 | 1.7687 | 1.5609 | -12.12% | 22.83% | 54.9× | 5904 |
| g3 | 1.2517 | 1.0194 | -13.19% | 15.69% | 48.0× | 5915 |

- 只读重放、零重训；耗时 197.4 秒。
