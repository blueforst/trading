"""【宏观择时 · 纯规则正交支柱 D】Batch 3 跨市场指标的 365 日因果分位合成得分 → 滞后状态机 / 宏观门控趋势规则 → BTC / ETH 永续的 480h 波动率倒数定仓
→ 逐小时净仓位与资金费账本（docs/PHASE29_REGISTER.md 第 3.3 节、口径 K29-9 ~ K29-13）。

子包只依赖标准库、``numpy``、``polars``、``src.config``、``src.judge``；与统计套利 / 纯规则腿的账本同一口径但独立实现（分支隔离不允许导入）。
四场事前登记的运行见 :data:`src.macro_timing.pipeline.STRATEGIES`；准入门槛 ``K_MACRO29`` 见 :data:`src.macro_timing.pipeline.GATE`。
"""
from __future__ import annotations

from .backtester import BacktestResult, CostSpec, TradingRules, cost_levels, decide_targets, evaluate, next_state, replay, run_backtest
from .pipeline import (
    BASE_TAG, GATE, RUN_IDS, SEGMENTS, STAGE, STRESS_TAG, STRATEGIES, TRIGGER_FILE, WINDOW_END, WINDOW_START, CostParams, build_trigger, correlations, evaluate_gate, load_references, run_one,
    synthetic_world, write_run, write_trigger,
)
from .report import summary_markdown, trigger_markdown
from .signals import (
    D_INDICATORS, FRED_LAGS, LOOKBACK_DAYS, M_INDICATORS, MIN_ACTIVE, MIN_DAYS, MODES, PHASES, SYMBOLS, Indicator, MarketPanel, SignalTable, Strategy, atr_daily, build_signals,
    load_market_frame, load_market_panel, moderate_contango, realized_vol, rolling_percentile, trend_score,
)

__all__ = [
    "BASE_TAG", "D_INDICATORS", "FRED_LAGS", "GATE", "LOOKBACK_DAYS", "M_INDICATORS", "MIN_ACTIVE", "MIN_DAYS", "MODES", "PHASES", "RUN_IDS", "SYMBOLS", "SEGMENTS", "STAGE", "STRESS_TAG", "STRATEGIES",
    "TRIGGER_FILE", "WINDOW_END", "WINDOW_START", "BacktestResult", "CostParams", "CostSpec", "Indicator", "MarketPanel", "SignalTable", "Strategy", "TradingRules", "atr_daily",
    "build_signals", "build_trigger", "correlations", "cost_levels", "decide_targets", "evaluate", "evaluate_gate", "load_market_frame", "load_market_panel",
    "load_references", "moderate_contango", "next_state", "realized_vol", "replay", "rolling_percentile", "run_backtest", "run_one", "summary_markdown",
    "synthetic_world", "trigger_markdown", "trend_score", "write_run", "write_trigger",
]
