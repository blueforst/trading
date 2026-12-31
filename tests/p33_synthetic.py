"""阶段三十三对比模块的合成输入（tests/test_phase33_smallcap.py 与 tests/test_phase32_hardening.py 共用；返工单第四节要求对比 / 门禁的每一条判定都有
真实行为的合成用例）：恰 16 场、每场三组三档带完整登记日历的过滤器矩阵。"""
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.indep_ai import cells as ce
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
        rec = {"id": rid, "window": window, "strategy": strategy, "capital": capital, "profile": profile, "right_boundary": calendar[-1], "elapsed_sec": 1.0,
               "carry_enabled": strategy != "perp", "groups": {}, "vip0_maker": {}}  # 二次返工 V2-P0-4：矩阵核验要求 carry_enabled 与 strategy 一致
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
    # 真结构：``legs.<腿>`` 的键是逐币统计（BTC / ETH / other / total）+ 腿级的 ``blocked_entries``（按币）+ ``symbols``（二次返工 V2-P0-4：旧夹具把 blocked_entries 塞进了 BTC 的统计里）
    return {"profile": "binance_usdm", "initial_equity": 1000.0,
            "legs": {"cta": {"BTC": dict(stats), "ETH": dict(stats), "other": {**stats, "below_min_share": 0.1, "n_symbols": 5}, "total": {**stats, "below_min_share": 0.1, "n_symbols": 6},
                              "blocked_entries": {"BTC": {"n": 1, "notional": 10.0, "n_open": 0}}, "symbols": ["BTC/USDT:USDT", "ETH/USDT:USDT", "S001/USDT:USDT"]}},
            "ai": {"source": "DiscreteExecution.symbol_stats()", "BTC": stats, "ETH": stats, "other": {**stats, "n_symbols": 5}, "total": stats},
            "conservative_equity": {"n_blocked_rule_trades": 1, "n_open_removed": 0, "removed_net_pnl": 0.5, "removed_by_leg": {"cta": {"n": 1, "net_pnl": 0.5}}, "removed_share_of_total_pnl": 0.01,
                                    "blocked_trades": [], "removed_cumulative_end": 0.5, "identity_error": 0.0, "insolvent": False,
                                    "conservative": {"total_return": 0.48, "ann_return": 0.29, "sharpe": sharpe - 0.02, "max_drawdown": -0.12},
                                    "original": {"total_return": 0.5, "ann_return": 0.3, "sharpe": sharpe, "max_drawdown": -0.12}}}


# --------------------------------------------------------------------------------------
# 二次返工 V2-P0-4：按登记方案铺满的 Track 2 格 / 连续联合运行合成汇总（compare_p33 按登记核验资金档 / 费率档 / 组 / 时点）
# --------------------------------------------------------------------------------------
SMALL_BOOT = {"block_days": 5, "n_boot": 40, "seed": 20261215, "confidence": 0.9}
WINDOW_FULL = {"start": cp32.DEV_WINDOWS["full"][0], "end": cp32.DEV_WINDOWS["full"][1] + "T23:00:00+00:00", "n_days": 1918, "n_folds": 21}
WINDOW_RECENT = {"oos_start": cp32.DEV_WINDOWS["recent"][0] + "T00:00:00+00:00", "oos_end": cp32.DEV_WINDOWS["recent"][1] + "T23:00:00+00:00"}
_CALENDAR_FULL = cp32.expected_calendar("full")
_T = np.arange(len(_CALENDAR_FULL))
_BASE_RETURNS = (0.5 * 0.015 / np.sqrt(365.0) + 0.015 * np.sqrt(2.0) * np.cos(2.0 * np.pi * _T / 365.0)).tolist()


def _level(sharpe: float, *, drift: float = 0.0, dates: list[str] | None = None) -> dict[str, Any]:
    dates = dates or _CALENDAR_FULL
    returns = [value + drift for value in _BASE_RETURNS]
    return {"metrics": {"sharpe": sharpe, "max_drawdown": -0.10, "ann_return": 0.20, "total_return": 0.5}, "daily_dates": list(dates), "daily_returns": returns,
            "execution_watch_coverage": None, "identity_error": 0.0, "sum_fees": 0.1, "sum_funding": 0.0, "sum_price_pnl": 0.6, "traded_multiple": 10.0, "turnover": {},
            "counts": {"n_fills": 10}, "turnover_annual": 100.0, "order_review": {}, "funding_filter": {}, "concentration": {}, "max_mtm_leverage": 1.0, "max_net_exposure": 0.1,
            "max_target_leverage": 1.0, "pnl": {}, "shock": {}, "phase22c": {}, "vol_scale": {}, "yearly": {}}


def registered_t2_summary(cell_id: str, *, sharpe: float = 1.2, phase_sharpe: dict[str, float] | None = None, cap_sharpe: dict[str, float] | None = None,
                rejected: float = 0.01, drop_capitals: tuple[int, ...] = (), drop_hours: tuple[str, ...] = (), drop_groups: tuple[str, ...] = (),
                drop_tiers: tuple[str, ...] = ()) -> dict[str, Any]:
    """按登记方案铺满的合成格汇总：三组 × 登记费率档（带完整登记日历）× 六个时点 × 每个登记资金档的受限格；``drop_*`` 是故障注入。"""
    cell = ce.p33_find_cell(cell_id)
    phase_sharpe = {hour: 1.3 for hour in cp33.HOURS} | (phase_sharpe or {})
    cap_sharpe = cap_sharpe or {}
    groups = {}
    for group in cp33.GROUPS:
        if group in drop_groups:
            continue
        groups[group] = {
            "levels": {tier: _level(sharpe) for tier in cell.tiers if tier not in drop_tiers},
            "phases": {hour: {"metrics": {"sharpe": value, "max_drawdown": -0.1, "ann_return": 0.2}, "daily_dates": _CALENDAR_FULL, "daily_returns": _BASE_RETURNS}
                       for hour, value in phase_sharpe.items() if hour not in drop_hours},
            "execution": {tier: {"rejected": {"share_of_requested": rejected}} for tier, _ in cp33.T2_TIERS}, "rank_ic": 0.01,
        }
    constrained = {}
    for capital in cell.capitals:
        if capital in drop_capitals:
            continue
        constrained[str(capital)] = {"profile": ce.P33_FILTER_PROFILE, "capital": float(capital), "groups": {
            group: {"levels": {tier: _level(cap_sharpe.get(str(capital), sharpe)) for tier in cell.tiers}, "execution": {tier: {"rejected": {"share_of_requested": rejected}} for tier in cell.tiers}}
            for group in cp33.GROUPS if group not in drop_groups}}
    return {
        "cell": cell_id, "stage": ce.P33_STAGE, "track": cell.track, "label": "合成", "prediction_run": cell.prediction_run, "rules_source": ce.P32_RULES_CONFIG,
        "primary_tag": ce.P33_PRIMARY, "tier": {"entry": 0.003, "exit": 0.0006, "deadband": 0.06}, "switches": {}, "cost": {}, "window": dict(WINDOW_FULL),
        "rules": {"initial_equity": 1000.0}, "groups": groups, "constrained": constrained, "rank_ic": 0.01, "orth": {}, "path_switch": {"resize_fraction": 0.5},
        "gate": None, "control_of": None, "n_rows": 30, "sources": {}, "elapsed_sec": 1.0,
    }


def registered_continuous_summary(window: str, sharpe: float, *, carry: bool) -> dict[str, Any]:
    tiers = {}
    for tier, _ in cp33.TIERS:
        tiers[tier] = {**_level(sharpe), "min_margin_ratio": 0.5, "deleverage_n_triggers": 0.0, "carry_pnl": 0.1 if carry else 0.0, "ai_execution": {"profile": "continuous"}}
    groups = {g: {"levels": {tier: block for tier, block in tiers.items() if tier != "vip0"}} for g in cp33.GROUPS}
    vip0 = {g: {"metrics": {**tiers["vip0"]["metrics"]}, "account": {"min_margin_ratio": 0.5, "deleverage_n_triggers": 0.0}, "carry_pnl": 0.1 if carry else 0.0,
                "ai_execution": {"profile": "continuous"}, "daily_dates": _CALENDAR_FULL, "daily_returns": _BASE_RETURNS} for g in cp33.GROUPS}
    return {"run_id": f"p33_q3_{'vip0' if not carry else ''}_{window}", "window": dict(WINDOW_FULL), "rules": {"initial_equity": 1000.0}, "groups": groups, "vip0_maker": {"groups": vip0},
            "cost_perp_one_way": 0.0002}


def landed_registered_t2(root: Path, cell_id: str, summary: dict[str, Any]) -> Path:
    cell = ce.p33_find_cell(cell_id)
    runs, detail = root / cell.directory / cell_id, root / cell.detail_dir / cell_id
    if runs.exists():
        shutil.rmtree(runs)
    if detail.exists():
        shutil.rmtree(detail)
    lock = detail.parent / f"{cell_id}.lock"
    if lock.exists():
        lock.unlink()
    fills = pl.DataFrame({"time": [datetime(2024, 1, 1, tzinfo=UTC)] * 3, "symbol": ["BTC", "ETH", "SOL"], "qty_delta": [1.0, -2.0, 3.0], "price": [1.0, 2.0, 3.0]})
    ledger = pl.DataFrame({"equity": [1000.0, 1001.0, 1002.0]})
    return ce.write_cell_atomic(root, runs, detail, summary, {f"fills_{g}": fills for g in cp33.GROUPS} | {f"ledger_{g}": ledger for g in cp33.GROUPS},
                                       ce.p33_cell_markdown(summary), "cell:\n  id: synthetic\n")


def synthetic_p33_root(root: Path, **overrides: dict[str, Any]) -> dict[str, Any]:
    """完整合成树：矩阵 16 场 + Track 2 十格（按登记方案铺满）+ 四场连续联合运行；``overrides`` 按格 id 替换汇总。返回各格汇总。"""
    (root / cp33.MATRIX_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / cp33.MATRIX_PATH).write_text(json.dumps(synthetic_matrix()), encoding="utf-8")
    summaries: dict[str, dict[str, Any]] = {}
    for cell_id in (*cp33.T2A_CELLS, *cp33.T2B_CELLS):
        summaries[cell_id] = overrides.get(cell_id) or registered_t2_summary(cell_id)
        landed_registered_t2(root, cell_id, summaries[cell_id])
    for window in cp33.WINDOWS:
        for strategy in cp33.STRATEGIES:
            rid = cp33.CONTINUOUS_RUN_OF[(window, strategy)]
            path = root / "reports" / "joint" / rid / "summary.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(registered_continuous_summary(window, 1.5 if strategy == "q3" else 1.6, carry=strategy == "q3")), encoding="utf-8")
    return summaries


