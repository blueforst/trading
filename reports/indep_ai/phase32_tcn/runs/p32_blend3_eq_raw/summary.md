# 阶段三十二 · 格 `p32_blend3_eq_raw`

- 轨 3；主侧预测 `p32_tcn_ca`；融合侧 `p23_lgbm_base_v2` 0.3333, `p23_mlp_base_v2` 0.3333
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': None, 'regime_scale_mode': 'off', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.4047 | 1.2475 | -13.45% | 18.87% | 44.0× | 5133 |
| g2 | 1.5828 | 1.4130 | -15.34% | 21.61% | 51.1× | 5735 |
| g3 | 1.3689 | 1.1929 | -19.47% | 19.26% | 46.8× | 5438 |

- 只读重放、零重训；耗时 227.6 秒。
