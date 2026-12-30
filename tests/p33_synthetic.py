"""阶段三十三对比模块的合成输入（tests/test_phase33_smallcap.py 与 tests/test_phase32_hardening.py 共用；返工单第四节要求对比 / 门禁的每一条判定都有
真实行为的合成用例）：恰 16 场、每场三组三档带完整登记日历的过滤器矩阵。"""
from __future__ import annotations

import numpy as np

from src.joint import compare_p32 as cp32
from src.joint import compare_p33 as cp33

SIGMA_DAILY = 0.015


def synthetic_matrix(*, perp_delta: float = 0.10, margin: float = 0.50, deleverage: int = 0, mdd_recent: float = -0.10, mdd_5y: float = -0.11,
                      rejected: float = 0.01, drift: float = 1e-4) -> dict:
    """恰 16 场、每场三组三档带完整登记日历的合成矩阵（Q_v3 = 夏普 1.5 的确定性日收益；Q_v3_perp = 同一条 + drift）。"""
    runs: dict[str, dict] = {}
    cells = [(window, strategy, capital, profile) for window, capital, profile in cp33.MATRIX_CELLS for strategy in cp33.STRATEGIES]
    for window, strategy, capital, profile in cells:
        rid = cp33.run_id_of(window, strategy, capital, profile)
        calendar = cp32.expected_calendar(cp33.WINDOW_OF[window])
        t = np.arange(len(calendar))
        base = 0.5 * SIGMA_DAILY / np.sqrt(365.0) + SIGMA_DAILY * np.sqrt(2.0) * np.cos(2.0 * np.pi * t / 365.0) + 0.3 * SIGMA_DAILY * np.sin(2.0 * np.pi * t / 7.0)
        returns = (base + (drift if strategy == "perp" else 0.0)).tolist()
        sharpe = 1.5 + (perp_delta if strategy == "perp" else 0.0)
        mdd = (mdd_recent if window == "recent" else mdd_5y) if strategy == "perp" else -0.12
        rec = {"id": rid, "window": window, "strategy": strategy, "capital": capital, "profile": profile, "right_boundary": calendar[-1], "elapsed_sec": 1.0, "groups": {}, "vip0_maker": {}}
        for g in cp33.GROUPS:
            levels = {}
            for tier in ("0.0800%", "maker"):
                levels[tier] = {"sharpe": sharpe, "ann_return": 0.3, "max_drawdown": mdd, "total_return": 0.5, "min_margin_ratio": margin, "deleverage_n_triggers": float(deleverage),
                                "carry_pnl": 0.1 if strategy == "q3" else 0.0, "ai_execution": {"profile": profile, "rejected_notional": rejected * 1e6, "requested_notional": 1e6},
                                "filter_audit": audit_block(margin, sharpe), "daily_dates": calendar, "daily_returns": returns}
            # 含现货的 Q_v3 锁死 45% 现货账：同样的过滤档下保证金率比纯永续低 0.20
            if strategy == "q3":
                for level in levels.values():
                    level["min_margin_ratio"] = margin - 0.20
            rec["groups"][g] = {"levels": levels}
            rec["vip0_maker"][g] = {"metrics": {"sharpe": sharpe, "ann_return": 0.3, "max_drawdown": mdd, "total_return": 0.5}, "account": {"min_margin_ratio": margin - (0.20 if strategy == "q3" else 0.0), "deleverage_n_triggers": float(deleverage)},
                                   "carry_pnl": 0.1 if strategy == "q3" else 0.0, "ai_execution": {"profile": profile, "rejected_notional": rejected * 1e6, "requested_notional": 1e6},
                                   "filter_audit": audit_block(margin, sharpe), "daily_dates": calendar, "daily_returns": returns}
        rec["vip0_maker"]["cost_perp_one_way"] = 0.0002
        runs[rid] = rec
    return {"stage": "synthetic", "dev_end": cp33.DEV_END, "runs": runs, "n_runs": len(runs)}


def audit_block(margin: float, sharpe: float) -> dict:
    """累计修正后的保守夏普 = 本场原始夏普 − 0.02（被拦规则腿成交按离场日累计扣除）。"""
    stats = {"n_orders": 10, "n_filled": 9, "n_rejected_min_notional": 1, "n_rejected_min_notional_reduce": 0, "rejected_notional": 10.0, "rounded_notional_lost": 5.0,
             "n_step_rounded": 10, "step_dev_median": 1.0, "step_dev_p95": 2.0, "step_dev_max": 3.0, "residual_hours": 3}
    return {"profile": "binance_usdm", "initial_equity": 1000.0, "legs": {"cta": {"BTC": {"n_fills": 3, "notional": 100.0, "n_all_fills_below_min": 1, "all_notional_below_min": 10.0, "n_step_rounded": 3, "step_dev_median": 1.0, "step_dev_p95": 2.0, "step_dev_max": 3.0, "blocked_entries": {"BTC": {"n": 1, "notional": 10.0, "n_open": 0}}}}},
            "ai": {"source": "DiscreteExecution.symbol_stats()", "BTC": stats, "ETH": stats, "other": {**stats, "n_symbols": 5}, "total": stats},
            "conservative_equity": {"n_blocked_rule_trades": 1, "n_open_removed": 0, "removed_net_pnl": 0.5, "removed_by_leg": {"cta": {"n": 1, "net_pnl": 0.5}}, "removed_share_of_total_pnl": 0.01,
                                    "blocked_trades": [], "removed_cumulative_end": 0.5, "identity_error": 0.0, "insolvent": False,
                                    "conservative": {"total_return": 0.48, "ann_return": 0.29, "sharpe": sharpe - 0.02, "max_drawdown": -0.12},
                                    "original": {"total_return": 0.5, "ann_return": 0.3, "sharpe": sharpe, "max_drawdown": -0.12}}}
