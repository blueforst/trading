# 阶段三十二 · 格 `p32_blend_lgbm_tcn_regd`

- 轨 3；主侧预测 `p32_tcn_ca`；融合侧 `p23_lgbm_base_v2` 0.5000
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': 0.5, 'regime_scale_mode': 'defensive', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.0059 | 0.8923 | -15.23% | 12.27% | 24.7× | 3980 |
| g2 | 1.2669 | 1.1610 | -17.10% | 16.41% | 29.1× | 4209 |
| g3 | 1.1013 | 0.9658 | -18.52% | 13.63% | 28.4× | 4246 |

- 只读重放、零重训；耗时 238.7 秒。
