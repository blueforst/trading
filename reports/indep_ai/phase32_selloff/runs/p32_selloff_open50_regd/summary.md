# 阶段三十二 · 格 `p32_selloff_open50_regd`

- 轨 1b；主侧预测 `p23_blend_base_v2_r1`
- 路径开关：{'phase_budget': None, 'phase_budget_allow_regime_resize': False, 'resize_fraction': 0.5, 'regime_scale_mode': 'defensive', 'regime_defillama_lag': 1, 'selloff_open_fraction': 0.5, 'selloff_btc_7d_thresh': -0.05}
- 规则来源 `configs/indep_ai/p23_blend_base_v2_r1.yaml`；执行档 {'entry': 0.002, 'exit': 0.0004, 'deadband': 0.03}；窗口 2021-03-01T00:00:00+00:00 ~ 2026-05-31T23:00:00+00:00（1918 天）
- 资金 1 U（连续数量）

| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |
|:---|---:|---:|---:|---:|---:|---:|
| g1 | 1.4694 | 1.2857 | -11.24% | 19.36% | 45.2× | 5876 |
| g2 | 1.6342 | 1.4420 | -12.97% | 21.78% | 52.2× | 6196 |
| g3 | 1.6363 | 1.4505 | -13.65% | 22.40% | 53.5× | 6312 |

暴跌防线（基准档）：g1 触发小时 10041，拦截 0 笔、乘比例 0 笔；g2 触发小时 10041，拦截 0 笔、乘比例 0 笔；g3 触发小时 10041，拦截 0 笔、乘比例 0 笔

- 只读重放、零重训；耗时 306.4 秒。
