"""【宏观择时 · 管线】读面板 → 信号 → 5 档成本 + 6 相位 + FRED 滞后敏感性重放 → 运行汇总 → ``K_MACRO29`` 触发判定
（docs/PHASE29_REGISTER.md 第 3.3 节、口径 K29-13）。

样本外窗 ``2021-03-01 ~ 2026-05-31``（1,918 天）；账务恒等式误差 > ``1e-12`` 即报错；分段指标（早期 ``2021-03-01 ~ 2023-11-30``、
近期 ``2023-12-01 ~ 2026-05-31``）由日权益按段起点重新基化。四场的常数全部来自参数矩阵（:data:`STRATEGIES`），零调参、每场只跑一次。

相关性参照（``REGIME_D`` 的三个集成组、``p26_t3_5y`` 基准档）由包外的入口把文件路径交给 :func:`load_references`，本包不认任何仓库路径。

产物：``<output_dir>/<run_id>/``（不入库：基准档账本 / 成交 / 决策追踪、信号表、汇总副本）与 ``<reports_dir>/runs/<run_id>/``
（随代码入库：``config_snapshot.yaml`` / ``summary.json`` / ``summary.md``）；触发判定 ``<reports_dir>/trigger.json``。
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM, parse_utc, repo_path_text
from ..judge import metrics as mt
from . import backtester as bt
from . import report as rp
from .signals import (
    DERIV_LONG_SHORT, D_INDICATORS, FRED_LAGS, HOUR, HOURS_PER_DAY, HYBRID_MACRO_TREND, LIQ_LONG_ONLY, LIQ_LONG_SHORT, LS_THRESHOLDS, M_INDICATORS, MarketPanel,
    PHASES, SYMBOLS, SignalTable, Strategy, build_market_panel, build_signals,
)

STAGE = "阶段二十九 Track 2：纯规则宏观 / 衍生品择时支柱 D（纯开发窗 2021-03 ~ 2026-05）"
IDENTITY_TOL = 1e-12
SEGMENTS: tuple[tuple[str, date, date], ...] = (("early_era", date(2021, 3, 1), date(2023, 11, 30)), ("recent_era", date(2023, 12, 1), date(2026, 5, 31)))
WINDOW_START = datetime(2021, 3, 1, tzinfo=UTC)
WINDOW_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
OOS_DAYS = 1918
BASE_TAG = "0.0800%"
STRESS_TAG = "0.1500%"
GATE: dict[str, float] = {
    "min_sharpe_008_5y": 0.90,
    "min_sharpe_008_recent": 0.80,
    "max_drawdown_5y": 0.18,
    "min_sharpe_015_5y": 0.75,
    "max_ann_turnover": 30.0,
    "max_abs_corr_vs_regime_d": 0.35,
    "max_abs_corr_vs_t3_5y": 0.35,
}
STRATEGIES: dict[str, Strategy] = {
    "p29_macro_liq_ls": Strategy("p29_macro_liq_ls", LIQ_LONG_SHORT, M_INDICATORS, LS_THRESHOLDS),
    "p29_macro_liq_lo": Strategy("p29_macro_liq_lo", LIQ_LONG_ONLY, M_INDICATORS, {"long_enter": 0.55, "long_exit": 0.45}),
    "p29_macro_deriv_curve": Strategy("p29_macro_deriv_curve", DERIV_LONG_SHORT, D_INDICATORS, LS_THRESHOLDS),
    "p29_macro_hybrid_trend": Strategy(
        "p29_macro_hybrid_trend", HYBRID_MACRO_TREND, M_INDICATORS,
        {"entry_trend_score": 0.20, "exit_trend_score": 0.00, "macro_long_min": 0.45, "macro_short_max": 0.55}, (30, 90), 3.0, 20,
    ),
}
RUN_IDS: tuple[str, ...] = tuple(STRATEGIES)
TRIGGER_FILE = "trigger.json"


@dataclass(frozen=True)
class CostParams:
    """四档永续单边（含基准）+ Maker 专项档（1H 触价回退）。"""

    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker_one_way: float | None = 0.0003
    maker_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if self.fee_one_way <= 0 or not self.stress_levels or min(self.stress_levels) <= 0:
            raise ValueError("费用档必须 > 0")
        if self.maker_one_way is not None and (self.maker_one_way <= 0 or self.maker_taker_one_way <= 0):
            raise ValueError("Maker 档的两个费率必须 > 0（不配 Maker 档时 maker.one_way 写 null）")

    @property
    def base_tag(self) -> str:
        return f"{self.fee_one_way:.4%}"

    def levels(self) -> dict[str, bt.CostSpec]:
        if self.maker_one_way is None:
            return {f"{cost:.4%}": bt.CostSpec(cost, cost) for cost in sorted({*self.stress_levels, self.fee_one_way})}
        return bt.cost_levels(self.fee_one_way, self.stress_levels, self.maker_one_way, self.maker_taker_one_way)


# --------------------------------------------------------------------------------------
# 一场运行
# --------------------------------------------------------------------------------------
def strategy_block(strategy: Strategy) -> dict[str, Any]:
    return {
        "mode": strategy.mode,
        "indicators": [{"col": i.name, "sign": i.sign, **({"transform": i.transform} if i.transform else {})} for i in strategy.indicators],
        "thresholds": dict(strategy.thresholds), "trend_lookbacks_days": list(strategy.trend_lookbacks_days),
        "trailing_stop_atr_mult": strategy.trailing_stop_atr_mult, "atr_days": strategy.atr_days,
    }


def _identity_errors(replayed: Mapping[str, Any]) -> float:
    errors = [float(block["identity_error"]) for block in replayed["levels"].values()]
    errors += [float(block["identity_error"]) for block in replayed["phases"].values()]
    errors += [float(block["identity_error"]) for block in (replayed.get("fred_lag") or {}).values()]
    return max(errors) if errors else 0.0


def run_one(
    market: pl.DataFrame, dense: MarketPanel, strategy: Strategy, rules: bt.TradingRules, cost: CostParams, *, start: datetime, end: datetime,
    segments: Sequence[tuple[str, date, date]] = SEGMENTS, phases: Sequence[int] = PHASES, fred_lags: Sequence[str] = FRED_LAGS,
) -> dict[str, Any]:
    """一场运行：5 档成本（相位 0）+ 全部相位（基准档）+ FRED ``T−3``（基准档、相位 0）各一次独立重放；任何一条账本的恒等式误差 > ``1e-12`` 即报错。"""
    began = time.perf_counter()
    levels = cost.levels()
    builder: Callable[[int], SignalTable] = lambda phase: build_signals(market, dense, strategy=strategy, phase=phase, fred_lag="t2")  # noqa: E731
    replayed = bt.replay(dense, builder, strategy, rules, levels, base_tag=cost.base_tag, start=start, end=end, segments=segments, phases=phases)
    replayed["fred_lag"] = {"t2": replayed["levels"][cost.base_tag]}
    for lag in fred_lags:
        if lag == "t2":
            continue
        table = build_signals(market, dense, strategy=strategy, phase=0, fred_lag=lag)
        result = bt.run_backtest(dense, table, strategy, rules, levels[cost.base_tag], start=start, end=end)
        replayed["fred_lag"][lag] = bt.evaluate(result, segments=segments)
    error = _identity_errors(replayed)
    if error > IDENTITY_TOL:
        raise AssertionError(f"{strategy.run_id} 的账务恒等式误差 {error:.3e} 超过 {IDENTITY_TOL:.0e}")
    table = builder(0)
    trace = replayed["trace"]
    states = trace["state_btc"].to_numpy() if trace.height else np.zeros(0, dtype=int)
    n_active = table.n_active
    score = table.score
    summary: dict[str, Any] = {
        "run_id": strategy.run_id,
        "stage": STAGE,
        "strategy": strategy_block(strategy),
        "rules": asdict(rules),
        "cost": {
            "fee_one_way": cost.fee_one_way, "stress_levels": list(cost.stress_levels), "base_tag": cost.base_tag,
            "maker": None if cost.maker_one_way is None else {"one_way": cost.maker_one_way, "taker_one_way": cost.maker_taker_one_way},
        },
        "window": {
            "start": start.isoformat(), "end": end.isoformat(), "panel_start": dense.start.isoformat(), "panel_end": (dense.end - HOUR).isoformat(),
            "sealed_from": DEV_SEALED_FROM.isoformat(),
        },
        "levels": replayed["levels"],
        "phases": replayed["phases"],
        "fred_lag": replayed["fred_lag"],
        "has_fred": any(i.name in ("vix_chg_20d", "dxy_chg_30d", "nasdaq_ret_30d") for i in strategy.indicators),
        "signals": {
            "n_decisions": int(len(table)),
            "n_active_hist": {str(k): int(v) for k, v in zip(*np.unique(n_active, return_counts=True), strict=True)} if len(table) else {},
            "score_quantiles": {q: float(v) for q, v in zip(("p10", "p50", "p90"), np.nanquantile(score, (0.1, 0.5, 0.9)), strict=True)} if len(table) else {},
            "sigma_quantiles_btc": {q: float(v) for q, v in zip(("p10", "p50", "p90"), np.nanquantile(table.sigma_hourly[0], (0.1, 0.5, 0.9)), strict=True)},
            "state_days_btc": {"long": int((states > 0).sum()), "short": int((states < 0).sum()), "flat": int((states == 0).sum())},
            "detail_names": list(table.detail_names),
        },
        "identity_error_max": error,
        "elapsed_sec": time.perf_counter() - began,
    }
    return {"summary": summary, "replayed": replayed, "table": table}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return repo_path_text(value)
    return value


def write_run(run: Mapping[str, Any], *, output_dir: Path, reports_dir: Path, dense: MarketPanel, extra_config: Mapping[str, Any] | None = None) -> tuple[Path, Path]:
    """把汇总写进 ``<reports_dir>/runs/<run_id>/``（``config_snapshot.yaml`` / ``summary.json`` / ``summary.md``），明细写进 ``<output_dir>/<run_id>/``
    （基准档账本 / 成交 / 决策追踪、信号表、汇总副本）；返回 ``(入库目录, 明细目录)``。"""
    summary, replayed, table = run["summary"], run["replayed"], run["table"]
    landed = Path(reports_dir) / "runs" / summary["run_id"]
    details = Path(output_dir) / summary["run_id"]
    landed.mkdir(parents=True, exist_ok=True)
    details.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "note": "本场没有独立 YAML 配置：常数全部来自参数矩阵 docs/phase29_matrix.yaml 的 track2_macro_timing_pillar（resolved 为解析后的全部参数）",
        "config": _jsonable(dict(extra_config or {})),
        "resolved": {"strategy": summary["strategy"], "rules": summary["rules"], "cost": summary["cost"], "window": summary["window"], "stage": STAGE},
    }
    (landed / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
    (landed / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (landed / "summary.md").write_text(rp.summary_markdown(summary), encoding="utf-8", newline="\n")
    replayed["ledger"].write_csv(details / "ledger_base.csv")
    replayed["fills"].write_csv(details / "fills_base.csv")
    replayed["trace"].write_csv(details / "trace_base.csv")
    columns: dict[str, pl.Series] = {
        "timestamp": pl.Series([dense.time_of(int(i)) for i in table.hour_idx], dtype=pl.Datetime("ms", "UTC")),
        "score": pl.Series(table.score), "n_active": pl.Series(table.n_active),
        **{f"pct_{name}": pl.Series(table.detail[:, k]) for k, name in enumerate(table.detail_names)},
    }
    for j, symbol in enumerate(dense.symbols):  # 列名用标的代码（BTC/USDT:USDT → btc）
        tag = symbol.split("/")[0].lower()
        columns[f"trend_{tag}"] = pl.Series(table.trend[:, j])
        columns[f"sigma_{tag}"] = pl.Series(table.sigma_hourly[j, table.hour_idx])
        columns[f"atr_{tag}"] = pl.Series(table.atr_hourly[j, table.hour_idx])
    pl.DataFrame(columns).write_csv(details / "signals_base.csv")
    (details / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return landed, details


# --------------------------------------------------------------------------------------
# 参照序列、相关性与触发判定
# --------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_series(dates: Sequence[str], returns: Sequence[float], *, name: str, start: str, end: str) -> tuple[list[str], np.ndarray]:
    days = [str(day)[:10] for day in dates]
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or values.size < 2 or len(days) != values.size:
        raise ValueError(f"{name} 的日收益与日期长度不一致或不足两天")
    if any(later <= earlier for earlier, later in zip(days[:-1], days[1:], strict=True)) or days[0] < start or days[-1] > end:
        raise ValueError(f"{name} 的日期不是严格递增或越出开发窗 [{start}, {end}]")
    return days, values


def load_references(
    *, regime_d_summary: str | Path, t3_nav: str | Path | None, t3_summary: str | Path | None = None, window_start: str = "2021-03-01", window_end: str = "2026-05-31",
) -> dict[str, Any]:
    """只读两条参照的基准档日收益：``REGIME_D`` 零重训格汇总（逐集成组 ``levels["0.0800%"]``，汇总自带的 ``window`` 必须是 21 折开发窗、非冒烟）与
    ``p26_t3_5y`` 的日净值 CSV（基准档列）。``t3_nav`` 缺失时 T3 相关性记缺证（``None``），触发判定按不通过处理。"""
    out: dict[str, Any] = {"regime_d": {"path": repo_path_text(regime_d_summary), "sha256": _sha256(Path(regime_d_summary))}, "t3_5y": None}
    summary = json.loads(Path(regime_d_summary).read_text(encoding="utf-8"))
    window = summary.get("window") or {}
    facts = {"n_folds": str(window.get("n_folds", "")), "start": str(window.get("start", ""))[:10], "end": str(window.get("end", ""))[:10]}
    if summary.get("smoke") or facts != {"n_folds": "21", "start": window_start, "end": window_end}:
        raise ValueError(f"REGIME_D 参照的汇总不是 21 折开发窗的正式格（{facts}；smoke={summary.get('smoke')}）")
    if str((summary.get("cost") or {}).get("base_tag")) != BASE_TAG:
        raise ValueError(f"REGIME_D 参照的基准成本档不是 {BASE_TAG}")
    units: dict[str, tuple[list[str], np.ndarray]] = {}
    for unit, block in (summary.get("groups") or {}).items():
        level = (block.get("levels") or {}).get(BASE_TAG)
        if not level:
            raise ValueError(f"REGIME_D 参照 {unit} 的汇总里没有基准档 {BASE_TAG} 的明细")
        units[str(unit)] = _check_series(level.get("daily_dates") or [], level.get("daily_returns") or [], name=f"REGIME_D/{unit}", start=window_start, end=window_end)
    if len(units) != 3:
        raise ValueError(f"REGIME_D 参照应有三个集成组，得到 {sorted(units)}")
    out["regime_d"]["units"] = units
    if t3_nav is not None:
        path = Path(t3_nav)
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            column = f"portfolio_{float(BASE_TAG.rstrip('%')) / 100:.4f}"
            if column not in (rows[0] if rows else {}):
                raise ValueError(f"T3 参照的日净值 CSV 缺少基准档列 {column}")
            nav = np.asarray([float(row[column]) for row in rows], dtype=float)
            dates = [str(row["date"])[:10] for row in rows]
            returns = nav / np.concatenate(([1.0], nav[:-1])) - 1.0
            days, values = _check_series(dates, returns, name="T3_5Y", start=window_start, end=window_end)
            sharpe = float(mt.performance_metrics(values, 365)["sharpe"])
            entry: dict[str, Any] = {"path": repo_path_text(path), "sha256": _sha256(path), "column": column, "dates": days, "returns": values, "sharpe_recomputed": sharpe}
            if t3_summary is not None and Path(t3_summary).exists():
                registered = json.loads(Path(t3_summary).read_text(encoding="utf-8"))
                entry["sharpe_registered"] = float(registered["metrics"]["sharpe"])
                entry["summary_path"] = repo_path_text(t3_summary)
                entry["summary_sha256"] = _sha256(Path(t3_summary))
                if abs(entry["sharpe_registered"] - sharpe) > 1e-6:
                    raise ValueError(f"T3 参照日净值重算的夏普 {sharpe:.6f} 与入库汇总的 {entry['sharpe_registered']:.6f} 不一致")
            out["t3_5y"] = entry
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """两个等长序列的 Pearson 相关系数（样本数 < 2 或任一侧零方差记 NaN）。"""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.size < 2 or a.size != b.size:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0.0 else float("nan")


def _aligned(dates: Sequence[str], values: np.ndarray, other_dates: Sequence[str], other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lookup = {day: k for k, day in enumerate(other_dates)}
    picked = [(k, lookup[day]) for k, day in enumerate(dates) if day in lookup]
    return np.asarray([values[k] for k, _ in picked], dtype=float), np.asarray([other[m] for _, m in picked], dtype=float)


def correlations(level: Mapping[str, Any], references: Mapping[str, Any]) -> dict[str, Any]:
    """一条基准档账本的日收益对 ``REGIME_D``（逐集成组配对，三个取中位数）与 ``p26_t3_5y``（基准档）的 Pearson 相关。"""
    days = [str(day)[:10] for day in level.get("daily_dates") or []]
    values = np.asarray(level.get("daily_returns") or [], dtype=float)
    units = references["regime_d"]["units"]
    aligned = {unit: _aligned(days, values, ref[0], ref[1]) for unit, ref in units.items()}
    pairs = {unit: pearson(*pair) for unit, pair in aligned.items()}
    t3 = references.get("t3_5y")
    pair_t3 = _aligned(days, values, t3["dates"], t3["returns"]) if t3 else None
    corr_t3 = pearson(*pair_t3) if pair_t3 else None
    finite = [v for v in pairs.values() if np.isfinite(v)]
    return {
        "regime_d": {"by_group": pairs, "median": float(np.median(finite)) if finite else None, "n_days": {unit: int(pair[0].size) for unit, pair in aligned.items()}},
        "t3_5y": corr_t3, "t3_5y_n_days": int(pair_t3[0].size) if pair_t3 else None,
    }


def _check(name: str, value: float | None, *, op: str, threshold: float) -> dict[str, Any]:
    passed = value is not None and np.isfinite(value) and {">=": value >= threshold, "<=": value <= threshold}[op]
    return {"value": None if value is None or not np.isfinite(value) else float(value), "op": op, "threshold": threshold, "passed": bool(passed)}


def evaluate_gate(run_id: str, summary: Mapping[str, Any], corr: Mapping[str, Any], *, gate: Mapping[str, float] = GATE, base_tag: str = BASE_TAG, stress_tag: str = STRESS_TAG) -> dict[str, Any]:
    """``K_MACRO29`` 五条机械判定（基准档 = ``0.08%``；缺任何一项按不通过处理）。"""
    levels = summary.get("levels") or {}
    base = levels.get(base_tag) or {}
    stress = levels.get(stress_tag) or {}
    base_metrics = base.get("metrics") or {}
    recent = ((base.get("segments") or {}).get("recent_era") or {})
    turnover = (base.get("turnover") or {}).get("annual_one_way_turnover")
    mdd = base_metrics.get("max_drawdown")
    checks = {
        "1_sharpe_008_5y": _check("sharpe_008_5y", base_metrics.get("sharpe"), op=">=", threshold=gate["min_sharpe_008_5y"]),
        "2_sharpe_008_recent": _check("sharpe_008_recent", recent.get("sharpe"), op=">=", threshold=gate["min_sharpe_008_recent"]),
        "3a_max_drawdown_5y": _check("max_drawdown_5y", None if mdd is None else abs(float(mdd)), op="<=", threshold=gate["max_drawdown_5y"]),
        "3b_sharpe_015_5y": _check("sharpe_015_5y", (stress.get("metrics") or {}).get("sharpe"), op=">=", threshold=gate["min_sharpe_015_5y"]),
        "4_ann_turnover": _check("ann_turnover", turnover, op="<=", threshold=gate["max_ann_turnover"]),
        "5a_abs_corr_regime_d": _check("abs_corr_regime_d", None if (corr.get("regime_d") or {}).get("median") is None else abs(corr["regime_d"]["median"]), op="<=", threshold=gate["max_abs_corr_vs_regime_d"]),
        "5b_abs_corr_t3_5y": _check("abs_corr_t3_5y", None if corr.get("t3_5y") is None else abs(corr["t3_5y"]), op="<=", threshold=gate["max_abs_corr_vs_t3_5y"]),
    }
    grouped = {
        "1": checks["1_sharpe_008_5y"]["passed"], "2": checks["2_sharpe_008_recent"]["passed"],
        "3": checks["3a_max_drawdown_5y"]["passed"] and checks["3b_sharpe_015_5y"]["passed"], "4": checks["4_ann_turnover"]["passed"],
        "5": checks["5a_abs_corr_regime_d"]["passed"] and checks["5b_abs_corr_t3_5y"]["passed"],
    }
    return {
        "run_id": run_id, "checks": checks, "conditions": grouped, "n_passed": int(sum(grouped.values())), "passed": all(grouped.values()),
        "sharpe_008_5y": base_metrics.get("sharpe"),
    }


def build_trigger(summaries: Mapping[str, Mapping[str, Any]], references: Mapping[str, Any], *, gate: Mapping[str, float] = GATE, log: Callable[[str], None] = print) -> dict[str, Any]:
    """四场的 ``K_MACRO29`` 机械判定；多者过线取 5 年 ``0.08%`` 净夏普最高者为 ``Macro_best``（没有过线的为 ``None``）。"""
    runs: dict[str, Any] = {}
    for run_id, summary in summaries.items():
        corr = correlations((summary.get("levels") or {}).get(BASE_TAG) or {}, references)
        verdict = evaluate_gate(run_id, summary, corr, gate=gate)
        verdict["correlations"] = corr
        runs[run_id] = verdict
        log(f"[trigger] {run_id}：{verdict['n_passed']} / 5 条 —— " + "、".join(f"{key} {'✓' if ok else '✗'}" for key, ok in verdict["conditions"].items()))
    passers = [run_id for run_id, verdict in runs.items() if verdict["passed"]]
    best = max(passers, key=lambda run_id: (runs[run_id]["sharpe_008_5y"], run_id)) if passers else None
    t3 = references.get("t3_5y")
    return {
        "stage": STAGE, "gate": dict(gate), "base_tag": BASE_TAG, "stress_tag": STRESS_TAG, "runs": runs, "passed_any": bool(passers), "macro_best": best,
        "references": {
            "regime_d": {key: value for key, value in references["regime_d"].items() if key != "units"},
            "t3_5y": None if t3 is None else {key: value for key, value in t3.items() if key not in ("dates", "returns")},
        },
        "rule": "K_MACRO29 五条全满足才过线；多者过线取 5 年 0.08% 净夏普最高者为 Macro_best；参照缺失按不通过处理",
    }


def write_trigger(trigger: Mapping[str, Any], reports_dir: Path) -> Path:
    path = Path(reports_dir) / TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(trigger), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    (Path(reports_dir) / "trigger.md").write_text(rp.trigger_markdown(trigger), encoding="utf-8", newline="\n")
    return path


def resolved_rules(rules: bt.TradingRules) -> dict[str, Any]:
    return {field.name: getattr(rules, field.name) for field in fields(rules)}


def parse_moment(value: Any, name: str) -> datetime:
    parsed = parse_utc(value)
    if parsed is None:
        raise ValueError(f"{name} 必须给出 UTC 日期 / 日期时间")
    return parsed


SYNTHETIC_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys(i.name for i in (*M_INDICATORS, *D_INDICATORS))) + ("vix_chg_20d_lag3", "dxy_chg_30d_lag3", "nasdaq_ret_30d_lag3")


def synthetic_world(*, start: datetime, end: datetime, seed: int = 29, symbols: Sequence[str] = SYMBOLS) -> tuple[pl.DataFrame, MarketPanel]:
    """冒烟与单测用的合成世界：BTC / ETH 的 1H 随机游走 K 线（8 小时一次资金费）+ 宏面板全部指标列的日度随机游走（按小时重复）；只供端到端跑通与
    解析验算，指标没有实际意义。"""
    rng = np.random.default_rng(seed)
    n_hours = int((end - start) / HOUR) + 1
    stamps = [start + i * HOUR for i in range(n_hours)]
    market: dict[str, pl.Series] = {"timestamp": pl.Series(stamps, dtype=pl.Datetime("ms", "UTC"))}
    for k, name in enumerate(SYNTHETIC_COLUMNS):
        daily = np.cumsum(rng.normal(0.0, 1.0, n_hours // HOURS_PER_DAY + 2)) + 10.0 * k
        market[name] = pl.Series(np.repeat(daily, HOURS_PER_DAY)[:n_hours])
    rows: list[pl.DataFrame] = []
    for s, symbol in enumerate(symbols):
        rets = rng.normal(0.0, 0.004, n_hours + 1)
        path = (100.0 + 50.0 * s) * np.exp(np.cumsum(rets))
        open_, close = path[:-1], path[1:]
        spread = np.abs(rng.normal(0.0, 0.0015, n_hours))
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        funding = np.where(np.arange(n_hours) % 8 == 0, rng.normal(0.0001, 0.00005, n_hours), 0.0)
        rows.append(
            pl.DataFrame(
                {
                    "timestamp": market["timestamp"], "symbol": pl.Series([symbol] * n_hours, dtype=pl.String), "open": open_, "high": high, "low": low, "close": close,
                    "quote_volume": np.full(n_hours, 1.0e6), "funding_rate": funding,
                }
            )
        )
    panel = pl.concat(rows).sort(["timestamp", "symbol"])
    return pl.DataFrame(market), build_market_panel(panel, symbols, start=start, end=end)


__all__ = [
    "BASE_TAG", "GATE", "IDENTITY_TOL", "OOS_DAYS", "RUN_IDS", "SEGMENTS", "STAGE", "STRESS_TAG", "STRATEGIES", "TRIGGER_FILE", "WINDOW_END", "WINDOW_START", "CostParams",
    "build_trigger", "correlations", "evaluate_gate", "load_references", "parse_moment", "pearson", "resolved_rules", "run_one", "strategy_block", "write_run",
    "write_trigger",
]
