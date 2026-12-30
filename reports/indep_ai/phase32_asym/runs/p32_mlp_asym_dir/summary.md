# 阶段三十二 · 格 `p32_mlp_asym_dir`

- 轨 2；主侧预测 `p32_mlp_asym_ls`；多空解耦变换 `dir`
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': None, 'regime_scale_mode': 'off', 'regime_defillama_lag': 1, 'selloff_open_fraction': None, 'selloff_btc_7d_thresh': None}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.2879 | 1.0085 | -12.34% | 18.22% | 87.3× | 8503 |
| g2 | 0.9647 | 0.6445 | -15.15% | 12.72% | 69.3× | 8954 |
| g3 | 1.3412 | 1.0345 | -14.89% | 19.22% | 81.2× | 8291 |

- 只读重放、零重训；耗时 214.3 秒。
