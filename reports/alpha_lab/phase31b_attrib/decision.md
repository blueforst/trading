# Phase 31B · 归因复核线主判定

- 唯一主审对象：`xlag_corr_btc_168h`（方向预先固定为正）。
- 规则：预先固定正方向；早、近期 18 格偏秩相关中位数均为正，且近期至少 2 个种子组各有 ≥ 4 个时点为正 → 列入 Phase 32 单变量架构对照候选。
- 早期 18 格中位数 +0.0509；近期 18 格中位数 +0.0001；全期 +0.0264。
- 近期各有 ≥ 4 个正时点的种子组：1 个（g1 2 / 6；g2 4 / 6；g3 3 / 6）。
- 三项检查：{'early_median_positive': True, 'recent_median_positive': True, 'recent_min_two_groups_with_four_positive_phases': False}。
- **判定：不列入 Phase 32 单变量架构对照候选**。
- 只读附表 `xlag_btc_beta_resid_24h, path_lower_wick_24h, oi_price_div_24h` 不参与判定（`appendix_participates_in_decision = False`）。
