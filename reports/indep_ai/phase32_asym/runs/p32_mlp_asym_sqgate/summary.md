# 阶段三十二 · 格 `p32_mlp_asym_sqgate`

- 轨 2；主侧预测 `p32_mlp_asym_ls`；多空解耦变换 `sqgate`
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': None, 'regime_scale_mode': 'off', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.2978 | 0.9554 | -12.17% | 17.75% | 88.5× | 8434 |
| g2 | 1.1801 | 0.8558 | -15.06% | 16.09% | 73.4× | 8727 |
| g3 | 1.3832 | 1.0981 | -12.64% | 19.76% | 80.7× | 8145 |

- 只读重放、零重训；耗时 207.3 秒。
