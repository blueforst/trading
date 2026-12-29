# 阶段三十二 · 格 `p32_tranche6_regd_k2000_u10`

- 轨 1a；主侧预测 `p23_blend_base_v2_r1`
- 路径开关：{'phase_budget': [0, 4, 8, 12, 16, 20], 'phase_budget_allow_regime_resize': True, 'resize_fraction': 0.5, 'regime_scale_mode': 'defensive', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 2000 U，最小名义 10 U（离散过滤器）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.2274 | — | -10.97% | 14.58% | 42.4× | 25387 |
| g2 | 1.2237 | — | -12.32% | 14.60% | 44.5× | 26355 |
| g3 | 1.2944 | — | -13.94% | 16.04% | 47.1× | 26579 |

- 只读重放、零重训；耗时 83.2 秒。
