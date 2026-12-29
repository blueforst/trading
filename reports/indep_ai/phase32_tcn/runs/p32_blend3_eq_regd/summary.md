# 阶段三十二 · 格 `p32_blend3_eq_regd`

- 轨 3；主侧预测 `p32_tcn_ca`；融合侧 `p23_lgbm_base_v2` 0.3333, `p23_mlp_base_v2` 0.3333
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': 0.5, 'regime_scale_mode': 'defensive', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.4500 | 1.3370 | -12.43% | 19.20% | 33.4× | 4442 |
| g2 | 1.6084 | 1.4622 | -14.80% | 21.77% | 39.8× | 4984 |
| g3 | 1.4083 | 1.2841 | -16.18% | 19.31% | 37.3× | 4886 |

- 只读重放、零重训；耗时 225.4 秒。
