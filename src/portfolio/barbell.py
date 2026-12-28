"""【统一账户组合层 · 阶段二十九 Track 3】跨体制组合层杠铃 + TradFi 压力防御：四场的登记常数与 ``K_BARBELL29`` 的机械判定
（docs/PHASE29_REGISTER.md 第 3.4 节、口径 K29-14 / K29-15）。

只读各场落盘的逐日净值 ``<output_dir>/<运行>/daily_nav.csv``（每个样本外日一行、行值是当日收盘权益；不入库的明细）与配置快照里的初始权益，
日收益 ``E_d / E_{d−1} − 1``，早期段 ``2021-03-01 ~ 2023-11-30``、近期段 ``2023-12-01 ~ 2026-05-31``、5 年全期三段各算一次指标（夏普 / 回撤 /
卡玛走锁定裁判层）。门槛常数来自参数矩阵 ``track3_cross_regime_barbell.pass_gate_k_barbell29``：相对 5 年基线 ``p26_t3_5y``——
① 早期段 ``0.08%`` 净夏普严格 > 0.723；② 近期段 > 1.344；③ 5 年全期 >= 1.10 且 ``0.15%`` 档 > 0.869；④ 5 年日线最大回撤浅于 -13.94%
（或卡玛比基线提升 >= 0.15 且 MDD <= 14.0%）。四条全满足才过线，多者过线取 5 年 ``0.08%`` 净夏普最高者为 ``Barbell_best``；基线的重算值与登记
常数核对到 ``1e-3``，对不上即报错（不判定）。
"""
from __future__ import annotations

import csv
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..judge import metrics as mt

STAGE = "阶段二十九 Track 3：跨体制组合层杠铃 + TradFi 压力防御（纯开发窗 2021-03 ~ 2026-05）"
BASELINE = "p26_t3_5y"
RUNS: dict[str, dict[str, Any]] = {
    "p29_t3_barbell_cta": {"cta_inverse_r_scale": True, "oi_dvol_gate_min_pct": None, "tradfi_guard": False},
    "p29_t3_barbell_oi": {"cta_inverse_r_scale": False, "oi_dvol_gate_min_pct": 0.33, "tradfi_guard": False},
    "p29_t3_barbell_both": {"cta_inverse_r_scale": True, "oi_dvol_gate_min_pct": 0.33, "tradfi_guard": False},
    "p29_t3_tradfi_guard": {"cta_inverse_r_scale": False, "oi_dvol_gate_min_pct": None, "tradfi_guard": True},
}
RUN_IDS: tuple[str, ...] = tuple(RUNS)
TAKER_LEVELS: tuple[float, ...] = (0.0005, 0.0008, 0.001, 0.0015)
TAKER_TAGS: tuple[str, ...] = tuple(f"{level:.4%}" for level in TAKER_LEVELS)
MAKER_TAG = "maker"
BASE_TAG = "0.0800%"
STRESS_TAG = "0.1500%"
TAGS: tuple[str, ...] = (*TAKER_TAGS, MAKER_TAG)
SEGMENTS: dict[str, tuple[str, str]] = {"early_era": ("2021-03-01", "2023-11-30"), "recent_era": ("2023-12-01", "2026-05-31"), "full_5y": ("2021-03-01", "2026-05-31")}
WINDOW_START, WINDOW_END = date(2021, 3, 1), date(2026, 5, 31)
N_DAYS = (WINDOW_END - WINDOW_START).days + 1  # 1,918
GATE: dict[str, Any] = {
    "beat_base_early_sharpe_008": 0.723,
    "beat_base_recent_sharpe_008": 1.344,
    "min_full_5y_sharpe_008": 1.10,
    "beat_base_015_5y": 0.869,
    "mdd_better_than_or_calmar_gain": {"mdd_target": 0.1394, "alt_calmar_gain_min": 0.15, "alt_mdd_cap": 0.14},
}
BASELINE_TOL = 1e-3
TRIGGER_FILE = "trigger.json"
VIEW_KEYS: tuple[str, ...] = ("n_days", "sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown", "calmar", "win_rate")


def calendar() -> list[str]:
    """样本外日历：``2021-03-01 ~ 2026-05-31`` 的 1,918 天。"""
    return [(WINDOW_START + timedelta(days=k)).isoformat() for k in range(N_DAYS)]


def nav_column(tag: str) -> str:
    return "portfolio_maker" if tag == MAKER_TAG else f"portfolio_{float(tag.rstrip('%')) / 100.0:.4f}"


def daily_returns(nav: Sequence[float], *, initial_equity: float) -> list[float]:
    values = np.asarray(nav, dtype=float)
    return (values / np.concatenate(([initial_equity], values[:-1])) - 1.0).tolist()


def load_nav(path: str | Path, *, initial_equity: float) -> dict[str, tuple[list[str], list[float]]]:
    """一场运行的全部成本档 ``(日期, 日收益)``；日历必须是 5 年窗的 1,918 天、净值有限、缺列即报错。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到逐日净值 {path.as_posix()}（不入库的明细）")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    days = [str(row["date"])[:10] for row in rows]
    if days != calendar():
        raise ValueError(f"{path.parent.name} 的逐日净值日历不是 5 年窗的 1,918 天（{days[:1]} ~ {days[-1:] if days else []}，{len(days)} 天）")
    if missing := [tag for tag in TAGS if nav_column(tag) not in (rows[0] if rows else {})]:
        raise ValueError(f"{path.parent.name} 的逐日净值缺成本档列 {missing}")
    out: dict[str, tuple[list[str], list[float]]] = {}
    for tag in TAGS:
        values = np.asarray([float(row[nav_column(tag)]) for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path.parent.name} 的 {tag} 档逐日净值含 NaN / Inf")
        out[tag] = (days, daily_returns(values, initial_equity=initial_equity))
    return out


def initial_equity_of(snapshot: str | Path) -> float:
    """配置快照 ``resolved.carry.account.initial_equity``（与三支柱汇总自己的算法同一条读法）。"""
    resolved = yaml.safe_load(Path(snapshot).read_text(encoding="utf-8"))["resolved"]
    return float(resolved["carry"]["account"]["initial_equity"])


def view(daily: tuple[Sequence[str], Sequence[float]], start: str, end: str) -> dict[str, Any]:
    """一段 ``[start, end]`` 的指标：段内日收益走锁定裁判层（夏普 / 回撤 / 卡玛），累计 = 复利。"""
    days, values = daily
    picked = [k for k, day in enumerate(days) if start <= str(day)[:10] <= end]
    if not picked:
        return {"start": start, "end": end, **dict.fromkeys(VIEW_KEYS)}
    returns = np.asarray([values[k] for k in picked], dtype=float)
    metrics = mt.performance_metrics(returns, 365)
    return {
        "start": start, "end": end, "n_days": len(picked),
        **{key: float(metrics[key]) for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "calmar", "win_rate")},
        "total_return": float(np.cumprod(1.0 + returns)[-1] - 1.0),
    }


def views_by_segment(daily: Mapping[str, tuple[Sequence[str], Sequence[float]]]) -> dict[str, dict[str, dict[str, Any]]]:
    """每个成本档 × 三段的指标视图。"""
    return {tag: {name: view(series, *span) for name, span in SEGMENTS.items()} for tag, series in daily.items()}


def _check(name: str, value: float | None, *, op: str, threshold: float) -> dict[str, Any]:
    passed = value is not None and math.isfinite(float(value)) and {">": float(value) > threshold, ">=": float(value) >= threshold, "<": float(value) < threshold}[op]
    return {"value": None if value is None or not math.isfinite(float(value)) else float(value), "op": op, "threshold": threshold, "passed": bool(passed)}


def evaluate_gate(views: Mapping[str, Mapping[str, Mapping[str, Any]]], *, baseline_calmar: float | None = None) -> dict[str, Any]:
    """``K_BARBELL29`` 四条机械判定（基准档 ``0.08%``；门槛是登记常数，不是基线的重算值）。

    ④ = 5 年日线最大回撤浅于 ``-13.94%``，**或** 卡玛（年化 ÷ |最大回撤|）比基线的卡玛提升 >= 0.15 且 MDD <= 14.0%。"""
    base, stress = views.get(BASE_TAG) or {}, views.get(STRESS_TAG) or {}
    early, recent, full = base.get("early_era") or {}, base.get("recent_era") or {}, base.get("full_5y") or {}
    alt = GATE["mdd_better_than_or_calmar_gain"]
    mdd, calmar = full.get("max_drawdown"), full.get("calmar")
    finite_mdd = mdd is not None and math.isfinite(float(mdd))
    finite_calmar = calmar is not None and math.isfinite(float(calmar)) and baseline_calmar is not None and math.isfinite(float(baseline_calmar))
    mdd_shallower = bool(finite_mdd and abs(float(mdd)) < alt["mdd_target"])
    calmar_gain = float(calmar) - float(baseline_calmar) if finite_calmar else None
    calmar_ok = calmar_gain is not None and calmar_gain >= alt["alt_calmar_gain_min"] and finite_mdd and abs(float(mdd)) <= alt["alt_mdd_cap"]
    checks = {
        "1_early_sharpe_008": _check("early_sharpe_008", early.get("sharpe"), op=">", threshold=GATE["beat_base_early_sharpe_008"]),
        "2_recent_sharpe_008": _check("recent_sharpe_008", recent.get("sharpe"), op=">", threshold=GATE["beat_base_recent_sharpe_008"]),
        "3a_full_5y_sharpe_008": _check("full_5y_sharpe_008", full.get("sharpe"), op=">=", threshold=GATE["min_full_5y_sharpe_008"]),
        "3b_full_5y_sharpe_015": _check("full_5y_sharpe_015", (stress.get("full_5y") or {}).get("sharpe"), op=">", threshold=GATE["beat_base_015_5y"]),
        "4a_abs_mdd": _check("abs_mdd", None if not finite_mdd else abs(float(mdd)), op="<", threshold=alt["mdd_target"]),
        "4b_calmar_gain": {"value": calmar_gain, "op": ">=", "threshold": alt["alt_calmar_gain_min"], "passed": bool(calmar_ok)},
    }
    conditions = {
        "1": checks["1_early_sharpe_008"]["passed"], "2": checks["2_recent_sharpe_008"]["passed"],
        "3": checks["3a_full_5y_sharpe_008"]["passed"] and checks["3b_full_5y_sharpe_015"]["passed"],
        "4": mdd_shallower or bool(calmar_ok),
    }
    return {
        "checks": checks, "conditions": conditions, "n_passed": int(sum(conditions.values())), "passed": all(conditions.values()),
        "sharpe_008_full_5y": full.get("sharpe"), "calmar_full_5y": calmar, "baseline_calmar": baseline_calmar,
    }


def build_trigger(
    run_views: Mapping[str, Mapping[str, Mapping[str, Any]]], baseline_views: Mapping[str, Mapping[str, Any]], *, gate: Mapping[str, Any] = GATE,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """四场的 ``K_BARBELL29`` 机械判定；基线的重算值先与登记常数核对（容差 ``1e-3``），再以登记常数为门槛、基线重算的卡玛为 ④ 的对照。"""
    if dict(gate) != GATE:
        raise ValueError("K_BARBELL29 的门槛常数只能来自参数矩阵的登记值")
    base = baseline_views.get(BASE_TAG) or {}
    recomputed: dict[str, Any] = {
        "beat_base_early_sharpe_008": (base.get("early_era") or {}).get("sharpe"),
        "beat_base_recent_sharpe_008": (base.get("recent_era") or {}).get("sharpe"),
        "beat_base_015_5y": ((baseline_views.get(STRESS_TAG) or {}).get("full_5y") or {}).get("sharpe"),
    }
    mdd = (base.get("full_5y") or {}).get("max_drawdown")
    recomputed["mdd_target"] = None if mdd is None else abs(float(mdd))
    for key, value in recomputed.items():
        registered = gate["mdd_better_than_or_calmar_gain"]["mdd_target"] if key == "mdd_target" else gate[key]
        if value is None or not math.isfinite(float(value)) or abs(float(value) - float(registered)) > BASELINE_TOL:
            raise ValueError(f"基线 {BASELINE} 重算的 {key} = {value} 与登记常数 {registered} 对不上（容差 {BASELINE_TOL}）")
    baseline_calmar = (base.get("full_5y") or {}).get("calmar")
    runs: dict[str, Any] = {}
    for run_id, views in run_views.items():
        verdict = evaluate_gate(views, baseline_calmar=baseline_calmar)
        verdict["switches"] = dict(RUNS.get(run_id, {}))
        verdict["segments"] = {tag: {name: views[tag][name] for name in SEGMENTS} for tag in TAGS if tag in views}
        runs[run_id] = verdict
        log(f"[trigger] {run_id}：{verdict['n_passed']} / 4 条 —— " + "、".join(f"{key} {'✓' if ok else '✗'}" for key, ok in verdict["conditions"].items()))
    passers = [run_id for run_id, verdict in runs.items() if verdict["passed"]]
    best = max(passers, key=lambda run_id: (runs[run_id]["sharpe_008_full_5y"], run_id)) if passers else None
    return {
        "stage": STAGE, "gate": dict(gate), "base_tag": BASE_TAG, "stress_tag": STRESS_TAG, "baseline": BASELINE, "baseline_views": dict(baseline_views),
        "baseline_recomputed": recomputed, "runs": runs, "passed_any": bool(passers), "barbell_best": best,
        "rule": "K_BARBELL29 四条全满足才过线；多者过线取 5 年 0.08% 净夏普最高者为 Barbell_best；④ = 回撤浅于 -13.94%，或卡玛比基线提升 >= 0.15 且 MDD <= 14.0%",
    }


def _num(value: Any, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return format(float(value), f"+.{digits}f" if signed else f".{digits}f")


def _pct(value: Any, digits: int = 2, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return format(float(value), f"+.{digits}%") if signed else format(float(value), f".{digits}%")


def _mark(ok: bool | None) -> str:
    return "✓" if ok else "✗"


def _segment_row(label: str, base: Mapping[str, Mapping[str, Any]], maker: Mapping[str, Any]) -> str:
    early, recent, full = base["early_era"], base["recent_era"], base["full_5y"]
    return (
        f"| {label} | {_num(early['sharpe'])} / {_pct(early['total_return'], signed=True)} | {_num(recent['sharpe'])} / {_pct(recent['total_return'], signed=True)} | "
        f"{_num(full['sharpe'])} / {_pct(full['total_return'], signed=True)} / {_pct(full['max_drawdown'])} / {_num(full['calmar'])} | {_num(maker.get('sharpe'))} |"
    )


def trigger_markdown(trigger: Mapping[str, Any]) -> str:
    """触发判定的 Markdown（``trigger.md``）。"""
    gate, base_tag, stress_tag = trigger["gate"], trigger["base_tag"], trigger["stress_tag"]
    base = trigger["baseline_views"][base_tag]["full_5y"]
    recomputed = trigger["baseline_recomputed"]
    alt = gate["mdd_better_than_or_calmar_gain"]
    lines: list[str] = [
        f"# `K_BARBELL29` 触发判定 · {trigger['stage']}", "",
        f"- 判定：{'过线' if trigger['passed_any'] else '不过线'}；`Barbell_best` = " + (f"`{trigger['barbell_best']}`" if trigger.get("barbell_best") else "无"),
        f"- 门槛（相对基线 `{trigger['baseline']}`）：早期段 {base_tag} 净夏普 > {gate['beat_base_early_sharpe_008']}；近期段 > {gate['beat_base_recent_sharpe_008']}；"
        f"5 年全期 ≥ {gate['min_full_5y_sharpe_008']} 且 {stress_tag} 档 > {gate['beat_base_015_5y']}；5 年日线最大回撤浅于 -{alt['mdd_target']:.2%}"
        f"（或卡玛提升 ≥ {alt['alt_calmar_gain_min']} 且 MDD ≤ {alt['alt_mdd_cap']:.1%}）",
        f"- 基线重算（逐日净值）：早期 {_num(recomputed['beat_base_early_sharpe_008'])}、近期 {_num(recomputed['beat_base_recent_sharpe_008'])}、5 年 {_num(base['sharpe'])}、"
        f"{stress_tag} 档 {_num(recomputed['beat_base_015_5y'])}、回撤 {_pct(base['max_drawdown'])}、卡玛 {_num(base['calmar'])}",
        "",
        "| 运行 | ① 早期夏普 | ② 近期夏普 | ③ 5 年 / 0.15% 夏普 | ④ 回撤 / 卡玛增量 | 通过 | 判定 |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for run_id, verdict in trigger["runs"].items():
        checks, full = verdict["checks"], verdict["segments"][base_tag]["full_5y"]
        lines.append(
            f"| `{run_id}` | {_mark(checks['1_early_sharpe_008']['passed'])} {_num(checks['1_early_sharpe_008']['value'])} | {_mark(checks['2_recent_sharpe_008']['passed'])} {_num(checks['2_recent_sharpe_008']['value'])} | "
            f"{_mark(checks['3a_full_5y_sharpe_008']['passed'])} {_num(checks['3a_full_5y_sharpe_008']['value'])} / {_mark(checks['3b_full_5y_sharpe_015']['passed'])} {_num(checks['3b_full_5y_sharpe_015']['value'])} | "
            f"{_mark(checks['4a_abs_mdd']['passed'])} {_pct(full['max_drawdown'])} / {_mark(checks['4b_calmar_gain']['passed'])} {_num(checks['4b_calmar_gain']['value'], signed=True)} | "
            f"{verdict['n_passed']} / 4 | {'过线' if verdict['passed'] else '不过线'} |"
        )
    lines += ["", f"## 三段指标（{base_tag}；夏普 / 累计，Maker 档为 5 年夏普）", "", "| 运行 | 早期 | 近期 | 5 年 / 回撤 / 卡玛 | Maker |", "|:---|---:|---:|---:|---:|"]
    lines.append(_segment_row(f"`{trigger['baseline']}`（基线）", trigger["baseline_views"][base_tag], (trigger["baseline_views"].get(MAKER_TAG) or {}).get("full_5y") or {}))
    for run_id, verdict in trigger["runs"].items():
        lines.append(_segment_row(f"`{run_id}`", verdict["segments"][base_tag], (verdict["segments"].get(MAKER_TAG) or {}).get("full_5y") or {}))
    lines += ["", f"- 规则：{trigger['rule']}", ""]
    return "\n".join(lines)


__all__ = [
    "BASELINE", "BASELINE_TOL", "BASE_TAG", "GATE", "MAKER_TAG", "N_DAYS", "RUNS", "RUN_IDS", "SEGMENTS", "STAGE", "STRESS_TAG", "TAGS", "TAKER_LEVELS", "TAKER_TAGS",
    "TRIGGER_FILE", "VIEW_KEYS", "build_trigger", "calendar", "daily_returns", "evaluate_gate", "initial_equity_of", "load_nav", "nav_column", "trigger_markdown", "view",
    "views_by_segment",
]
