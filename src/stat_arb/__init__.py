"""【统计套利 · 无监督 PCA / OU 均值回归纯规则子包】（docs/PHASE26_TASK_SPEC.md 第 3 节、docs/PHASE26_REGISTER.md 口径 K26-9 ~ K26-11）。

三部分：月度成熟 Top-20 币池与稠密面板（``universe``）、滚动 PCA 特征组合残差信号（``signals``）、均值回归状态机与逐小时账本
（``backtester``）；``pipeline`` 串起读面板 → 币池 → 信号 → 5 档成本 + 相位敏感性重放 → 汇总与落盘，``report`` 出 Markdown。

架构隔离：本包只导入标准库、``numpy``、``polars``、``src.config``、``src.judge``；不导入任何其他策略分支、联合层或数据扩展底座，
任何代码 / docstring / 注释里也不出现它们的模块路径字面量。外部 Regime 乘数由包外的调用方算好传入（:func:`src.stat_arb.pipeline.run_stat_arb`）。
"""
from __future__ import annotations

from .backtester import (
    COUNT_KEYS, CostSpec, TradingRules, base_weight, cap_net_exposure, cost_levels, decide_target, evaluate, fit_gross, funding_blocked, gross_and_net,
    is_decision, map_targets, new_entry_blocked, replay, run_backtest, segment, vol_scale,
)
from .pipeline import IDENTITY_TOL, SEGMENTS, STAGE, CostParams, StatArbParams, load_params, resolved_params, run_stat_arb
from .signals import KINDS, SignalParams, SignalTable, build_signals, ou_scores, pca_residual_path, pca_z_scores, vol_mr_scores
from .universe import DensePanel, UniverseParams, UniverseResult, build_dense, load_panel, monthly_pools, synthetic_panel

__all__ = [
    "COUNT_KEYS", "CostParams", "CostSpec", "DensePanel", "IDENTITY_TOL", "KINDS", "SEGMENTS", "STAGE", "SignalParams", "SignalTable", "StatArbParams",
    "TradingRules", "UniverseParams", "UniverseResult", "base_weight", "build_dense", "build_signals", "cap_net_exposure", "cost_levels", "decide_target",
    "evaluate", "fit_gross", "funding_blocked", "gross_and_net", "is_decision", "load_panel", "load_params", "map_targets", "monthly_pools", "new_entry_blocked",
    "ou_scores", "pca_residual_path", "pca_z_scores", "replay", "resolved_params", "run_backtest", "run_stat_arb", "segment", "synthetic_panel", "vol_mr_scores",
    "vol_scale",
]
