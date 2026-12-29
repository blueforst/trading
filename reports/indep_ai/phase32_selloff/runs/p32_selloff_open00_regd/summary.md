# 阶段三十二 · 格 `p32_selloff_open00_regd`

- 轨 1b；主侧预测 `p23_blend_base_v2_r1`
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': 0.5, 'regime_scale_mode': 'defensive', 'regime_defillama_lag': 1, 'selloff_open_fraction': 0.0, 'selloff_btc_7d_thresh': -0.05}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.3996 | 1.2345 | -10.84% | 18.56% | 42.1× | 5025 |
| g2 | 1.5497 | 1.3642 | -13.19% | 20.44% | 47.8× | 5425 |
| g3 | 1.4577 | 1.2856 | -13.66% | 19.49% | 46.8× | 5443 |

暴跌防线（基准档）：g1 触发小时 10041，拦截 0 笔、乘比例 0 笔；g2 触发小时 10041，拦截 0 笔、乘比例 0 笔；g3 触发小时 10041，拦截 0 笔、乘比例 0 笔

- 只读重放、零重训；耗时 301.8 秒。
