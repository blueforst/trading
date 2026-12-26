"""【联合层 · 阶段二十五】横向对比（docs/PHASE25_REGISTER.md 第 3 ~ 6 节、规格书第 5 节）。

只读已落盘的产物，不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错：

* Track 1：两场（触发时另有多任务 MLP 一场与融合两场）中市值 LightGBM 入库汇总、六个零重训格（``reports/indep_ai/phase25_midcap/runs/``）
  与触发判定 ``trigger.json``；参照取阶段二十三的 ``REGIME_D`` 格与两套 G2 参照；
* Track 2：三场短周期 LightGBM 入库汇总、两个零重训格（``reports/indep_ai/phase25_short/runs/``）与触发判定；
* Track 3：三场 5 年 Carry 入库汇总（``reports/carry/p25_carry_*_5y/``）与各成本档的逐小时账本 → 三段指标与 ``K_CARRY`` 判定
  （``reports/carry/phase25_carry_5y/``）；
* Track 4：条件触发的联合统一账户 ``Q_v3`` 运行（``reports/joint/p25_q3_*/``），基线复用阶段二十四的 ``p24_q_regd_10_net``。

读任何汇总之前先核登记（配置快照的键、规则、窗口与封存）；带日收益序列的档逐档由日收益重算指标。判决全部是纯函数：三个独立门槛
（``K_MID`` / ``K_SHORT`` / ``K_CARRY``）的复核、联合账户 ``Q_v3`` 的五条晋级门禁与最新 DSR 试验池的 ``N_eff``。条件触发的运行未触发却落了盘、
达触发却没有跑齐，都拒绝生成报告。

入口 ``scripts/compare_phase25.py``；产出 ``reports/joint/phase25_orthogonal_pillars/comparison.{md,json}``。
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..carry import backtester as cb
from ..carry import metrics as cm
from ..carry import pipeline as cpl
from ..config import DEV_SEALED_FROM, REPO_ROOT
from ..indep_ai import backtester as bt
from ..indep_ai import cells as ce
from ..indep_ai import compare_p9 as c9
from ..indep_ai import compare_p20 as c20
from ..indep_ai import compare_p21 as c21
from ..indep_ai import compare_p22 as c22
from ..indep_ai import compare_p23 as c23
from ..indep_ai import dsr
from ..indep_ai import eval_common as ec
from ..indep_ai import pipeline as ai
from ..indep_ai.report import jsonable
from ..judge import metrics as mt
from . import compare_p24 as c24
from . import quad_pillar as qp
from . import quad_pipeline as qd

__all__ = [
    "OUT_DIR", "STAGE", "build_p25_report", "carry_inputs", "k_carry_verdict", "p25_answers", "p25_decisions", "q3_plan", "q_v3_promotion",
    "render_carry_markdown", "render_p25_markdown", "write_carry_outputs",
]

STAGE = "阶段二十五 正交新支柱扩张（中市值 Rank 21–55 / 短周期 8H·4H / Carry 5 年扩容）与多支柱联合统一账户 Q_v3 · 横向对比"
OUT_DIR = "reports/joint/phase25_orthogonal_pillars"
JOINT_DIR = "reports/joint"
CARRY_DIR = "reports/carry"
MATRIX_PATH = ce.P25_MATRIX_PATH
POOL_UNTIL = "阶段二十五"  # 第七项的试验池只计本阶段及更早入库的运行
NEFF_BASELINE = 2.78  # 任务书第 0 节引用的基线
DEV_END_TEXT = "2026-05-31T23:00:00+00:00"
CARRY_WINDOW = ("2021-03-01T00:00:00+00:00", DEV_END_TEXT)
JOINT_OOS: tuple[str, str] = c24.JOINT_OOS
JOINT_DAYS: int = c24.JOINT_DAYS
JOINT_CALENDAR: tuple[str, ...] = c24.JOINT_CALENDAR
BASE_TAG: str = c20.BASE_TAG
MID_TAG = "0.1000%"
STRESS_TAG = "0.1500%"
MAKER_TAG = str(bt.MAKER)
TAKER_TAGS: tuple[str, ...] = tuple(tag for tag in c20.LEVEL_TAGS if tag != MAKER_TAG)
LEVEL_TAGS: tuple[str, ...] = c20.LEVEL_TAGS
JOINT_TAGS: tuple[str, ...] = (BASE_TAG, STRESS_TAG, MAKER_TAG)
GROUPS: tuple[str, ...] = c24.GROUPS
RECENT: str = c20.RECENT
IDENTITY_TOL = 1e-9

# Track 3：三场 5 年 Carry 与三段窗口（名称, 起点 UTC 日期, 终点 UTC 日期, 天数）
CARRY_RUNS: tuple[str, ...] = ("p25_carry_base_5y", "p25_carry_wide_5y", "p25_carry_econ_5y")
CARRY_BASE = CARRY_RUNS[0]
CARRY_OUT = "reports/carry/phase25_carry_5y"
CARRY_SEGMENTS_MD, CARRY_SEGMENTS_JSON, CARRY_TRIGGER = "segments.md", "segments.json", "trigger.json"
CARRY_FILES: tuple[str, ...] = (CARRY_SEGMENTS_MD, CARRY_SEGMENTS_JSON, CARRY_TRIGGER)
CARRY_SEGMENTS: tuple[tuple[str, str, str, int], ...] = (
    ("full_5y", "2021-03-01", "2026-05-31", 1918), ("early_era", "2021-03-01", "2023-11-30", 1005), ("recent_era", "2023-12-01", "2026-05-31", 913),
)
CARRY_SEGMENT_LABELS = {"full_5y": "完整 5 年（2021-03 ~ 2026-05）", "early_era": "早期牛熊段（2021-03 ~ 2023-11）", "recent_era": "近期开发段（2023-12 ~ 2026-05）"}
CARRY_TRIGGER_RUN = "p25_q3_carry_v2"
CARRY_EXIT_REASONS: tuple[tuple[str, str], ...] = (
    ("n_exit_signal", cb.EXIT_SIGNAL), ("n_exit_basis", cb.EXIT_BASIS), ("n_exit_stale", cb.EXIT_STALE),
)


def load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MATRIX_PATH).read_text(encoding="utf-8"))


def boot_settings(boot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return c24.boot_settings(boot)


def _median(values: Sequence[Any]) -> float | None:
    return ec._median_of(list(values))


def _num(value: Any, digits: int = 3, signed: bool = False) -> str:
    return "—" if ec._blank(value) else format(float(value), f"+.{digits}f" if signed else f".{digits}f")


def _pct(value: Any, digits: int = 2, signed: bool = False) -> str:
    return "—" if ec._blank(value) else (format(float(value), f"+.{digits}%") if signed else format(float(value), f".{digits}%"))


def _int(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}"


def _yes(flag: bool | None) -> str:
    return "—" if flag is None else ("通过" if flag else "未过")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], *, left: int = 1) -> list[str]:
    """Markdown 表：前 ``left`` 列左对齐，其余右对齐。"""
    lines = ["| " + " | ".join(header) + " |", "|" + ":---|" * left + "---:|" * (len(header) - left)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


# --------------------------------------------------------------------------------------
# Track 3：5 年 Carry 的三段指标（口径 K25-10）与 K_CARRY
# --------------------------------------------------------------------------------------
def carry_tag(level: float) -> str:
    """Carry 成本档的标签：与独立 AI 线同一写法（``0.0800%``）。"""
    return f"{float(level):.4%}"


def check_carry_run(root: Path, run_id: str, summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场 5 年 Carry 的登记核对（任何一项不符即报错）：运行名 / 阶段 / 仓库相对路径、完整 5 年窗、面板右端不晚于 2026-05-31 23:00 UTC、
    账务恒等式误差、全窗汇总的指标与日净值文件重算的一致。返回封存核验记录。"""
    label = f"Carry {run_id}"
    if summary.get("run_id") != run_id or summary.get("stage") != cpl.STAGE_P25 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十五运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != CARRY_WINDOW or int(window["n_days"]) != CARRY_SEGMENTS[0][3]:
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的完整 5 年窗")
    if datetime.fromisoformat(str(data["end"])) >= DEV_SEALED_FROM or datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    if str(data.get("source")) != "outputs/p25_dev_carry_5y_panels/panel":
        raise ValueError(f"{label} 的面板来源 {data.get('source')!r} 不是登记的纯开发窗导出面板（或没有写成仓库相对路径）")
    account = summary["account"]
    if account["max_balance_sheet_error"] > c24.IDENTITY_TOL:
        raise ValueError(f"{label} 的资产负债表恒等式最大误差 {account['max_balance_sheet_error']:.3e} 超过 {c24.IDENTITY_TOL:.0e}")
    nav = pl.read_csv(root / "outputs" / run_id / "daily_nav.csv")
    column = f"carry_{float(summary['cost']['fee_perp_one_way']):.4f}"
    daily = nav[column].to_numpy().astype(float)
    compounded = float(np.prod(1.0 + cm.daily_returns(daily, initial_equity=_carry_initial(root, run_id)))) - 1.0
    metrics = summary["metrics"]
    if abs(compounded - float(metrics["total_return"])) > c24.METRIC_TOL or nav.height != CARRY_SEGMENTS[0][3]:
        raise ValueError(f"{label} 的全窗总收益 {metrics['total_return']!r} 与日净值文件复利的 {compounded!r} 对不上，或天数 {nav.height} 不是 1,918")
    return {"run_id": run_id, "right_edge": str(data["end"]), "panel_end": str(window["panel_end"]), "source": str(data["source"]), "n_days": int(nav.height)}


def _carry_initial(root: Path, run_id: str) -> float:
    return float(yaml.safe_load((root / CARRY_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]["account"]["initial_equity"])


def carry_tier_ledgers(root: Path, run_id: str, summary: Mapping[str, Any]) -> dict[str, pl.DataFrame]:
    """一场 Carry 各成本档的逐小时账本（基准档 ``hourly_ledger.csv``，其余档 ``hourly_ledger_<费率>.csv``；口径 K25-10 要求按档重新基化）。"""
    folder = root / "outputs" / run_id
    ledgers = {carry_tag(summary["cost"]["fee_perp_one_way"]): pl.read_csv(folder / "hourly_ledger.csv")}
    for level in summary["cost"]["stress_levels"]:
        tag = carry_tag(level)
        if tag not in ledgers:
            ledgers[tag] = pl.read_csv(folder / f"hourly_ledger_{float(level):.4f}.csv")
    return ledgers


def carry_segment(ledger: pl.DataFrame, start: str, end: str, *, initial: float | None = None, trades: pl.DataFrame | None = None) -> dict[str, Any]:
    """一段 ``[start, end]``（UTC 日期，闭区间）上的指标：段内权益按段初权益重新基化（累计净收益 = 段末权益 / 段初权益 − 1；``initial`` 缺省取
    段起点之前最后一小时的权益），绩效走与全窗同一套裁判层函数；平均现货利用率取段内全部小时，最低保证金率取段内持仓小时；
    ``trades`` 给出时（基准档的逐配对记录）另计段内平仓的原因分布。"""
    day = ledger["timestamp"].str.slice(0, 10)
    inside = ((day >= start) & (day <= end)).to_numpy()
    if not inside.any():
        raise ValueError(f"{start} ~ {end} 在账本里没有任何小时")
    if initial is None:
        before = ledger.filter((day < start).fill_null(False))
        if not before.height:
            raise ValueError(f"{start} 之前没有账本小时，无法取段初权益")
        initial = float(before["equity"][-1])
    sub = ledger.filter(inside)
    days, equity = day.to_numpy()[inside], sub["equity"].to_numpy().astype(float)
    last = np.r_[days[1:] != days[:-1], True]  # 每个 UTC 自然日最后一个小时（23:00）的权益 = 当日权益
    metrics = cm.performance(days[last], equity[last], initial_equity=initial, hourly_equity=equity, btc_ret=None, periods_per_year=365)
    exits: dict[str, int] = {}
    if trades is not None and trades.height:
        exit_day = trades["exit_time"].str.slice(0, 10)
        closed = trades.filter(((exit_day >= start) & (exit_day <= end)).fill_null(False))
        reasons = closed["exit_reason"].to_list()
        exits = {key: sum(reason == code for reason in reasons) for key, code in CARRY_EXIT_REASONS}
        exits["n_closed"] = int(closed.height)
    return {
        "start": start, "end": end, "n_days": int(metrics["n_days"]), "n_hours": int(inside.sum()), "initial_equity": initial,
        "end_equity": float(equity[-1]), **{key: metrics.get(key) for key in ("total_return", "ann_return", "ann_vol", "sharpe", "sortino", "calmar", "max_drawdown", "max_drawdown_hourly", "win_rate")},
        "avg_spot_utilization": None if sub.height == 0 else float(sub["spot_weight"].mean()),
        "max_spot_utilization": None if sub.height == 0 or ec._blank(sub["spot_weight"].max()) else float(sub["spot_weight"].max()),
        "min_margin_ratio": cb.min_margin_ratio(sub),
        "margin_guard_hours": int(sub["margin_guard"].sum()),
        "n_halvings": int(sub["carry_n_halvings"].sum()),  # 账本列是逐小时的保证金减半次数（同时减半多个配对时一小时可大于 1），段内求和
        **exits,
    }


def carry_inputs(
    root: Path, *, runs: Sequence[str] = CARRY_RUNS, segments: Sequence[tuple[str, str, str, int]] = CARRY_SEGMENTS, seals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """三场 5 年 Carry 的三段指标（各成本档的逐小时账本按段起点重新基化；口径 K25-10）：每场每段每档一行，基准档另带现货利用率、保证金率与退出原因。
    ``seals`` 给出时逐场追加封存核验记录（各档账本的小时都落在 2026-05-31 23:00 UTC 之前）。"""
    out: dict[str, Any] = {}
    for run_id in runs:
        summary = ec._read_summary(root / CARRY_DIR / run_id / "summary.json")
        check = check_carry_run(root, run_id, summary)
        base_tag = carry_tag(summary["cost"]["fee_perp_one_way"])
        ledgers = carry_tier_ledgers(root, run_id, summary)
        last_hours = [str(ledger["timestamp"][-1])[:10] for ledger in ledgers.values()]
        if any(day > str(summary["window"]["oos_end"])[:10] or day > c9.P13_DEV_END for day in last_hours) or not all(ledger.height for ledger in ledgers.values()):
            raise ValueError(f"Carry {run_id} 的账本右端 {last_hours} 越过样本外窗右端或封存起点")
        if seals is not None:
            seals.append({"label": f"Carry {run_id}", "right_edge": str(summary["data"]["end"]), "n_series": len(ledgers), "max_end": max(last_hours)})
        trades = pl.read_csv(root / "outputs" / run_id / "trades.csv")
        initial = _carry_initial(root, run_id)
        rows: dict[str, Any] = {}
        for name, start, end, n_days in segments:
            first = start == str(summary["window"]["oos_start"])[:10]
            tiers = {
                tag: carry_segment(ledger, start, end, initial=initial if first else None, trades=trades if tag == base_tag else None)
                for tag, ledger in ledgers.items()
            }
            if any(block["n_days"] != n_days for block in tiers.values()):
                raise ValueError(f"Carry {run_id} 的 {name} 段天数 {[block['n_days'] for block in tiers.values()]} 不是登记的 {n_days} 天")
            if any(not np.isfinite(block[key]) for block in tiers.values() for key in ("total_return", "sharpe", "max_drawdown")):
                raise ValueError(f"Carry {run_id} 的 {name} 段有非有限指标")
            rows[name] = {"tiers": tiers, "base": tiers[base_tag]}
        out[run_id] = {
            "config_line": summary["config_line"], "segments": rows, "check": check,
            "full_window": {key: summary["metrics"].get(key) for key in ("total_return", "ann_return", "sharpe", "max_drawdown")},
            "account": {key: summary["account"].get(key) for key in ("min_margin_ratio", "avg_spot_utilization", "max_spot_utilization", "max_perp_gross_leverage", "n_halvings", "margin_guard_hours")},
            "universe": {key: summary["window"].get(key) for key in ("pool_size_min", "pool_size_median", "pool_size_max", "n_pairs_traded")},
        }
    return {"segments": [dict(zip(("name", "start", "end", "n_days"), item, strict=True)) for item in segments], "labels": dict(CARRY_SEGMENT_LABELS), "runs": out}


def k_carry_verdict(data: Mapping[str, Any], thresholds: Mapping[str, Any] | None = None, matrix: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``K_CARRY``（规格书 3.3，纯函数）：两个候选各对基准 ``p25_carry_base_5y`` 核五条；都过时取完整 5 年累计净收益更高者为 ``Track3_best``。"""
    limits = dict(matrix["track3_carry_5y"]["pass_gate_k_carry"]) if matrix is not None else dict(thresholds or {})
    runs = data["runs"]
    base = runs[CARRY_BASE]
    candidates: dict[str, Any] = {}
    for run_id in runs:
        if run_id == CARRY_BASE:
            continue
        mine = runs[run_id]
        values = {
            "early_cum_ret": mine["segments"]["early_era"]["base"]["total_return"], "base_early_cum_ret": base["segments"]["early_era"]["base"]["total_return"],
            "recent_cum_ret": mine["segments"]["recent_era"]["base"]["total_return"], "base_recent_cum_ret": base["segments"]["recent_era"]["base"]["total_return"],
            "full_cum_ret": mine["segments"]["full_5y"]["base"]["total_return"], "base_full_cum_ret": base["segments"]["full_5y"]["base"]["total_return"],
            "full_sharpe": mine["segments"]["full_5y"]["base"]["sharpe"], "full_max_drawdown": mine["segments"]["full_5y"]["base"]["max_drawdown"],
            "min_margin_ratio": mine["segments"]["full_5y"]["base"]["min_margin_ratio"], "base_min_margin_ratio": base["segments"]["full_5y"]["base"]["min_margin_ratio"],
            "cum_ret_015": mine["segments"]["full_5y"]["tiers"][STRESS_TAG]["total_return"], "base_cum_ret_015": base["segments"]["full_5y"]["tiers"][STRESS_TAG]["total_return"],
            "n_exit_basis": mine["segments"]["full_5y"]["base"].get("n_exit_basis"), "base_n_exit_basis": base["segments"]["full_5y"]["base"].get("n_exit_basis"),
        }
        values["full_cum_ret_gain"] = None if ec._blank(values["full_cum_ret"]) else values["full_cum_ret"] - values["base_full_cum_ret"]
        checks = {
            "beat_base_early_cum_ret": values["early_cum_ret"] > values["base_early_cum_ret"],
            "beat_base_recent_cum_ret": values["recent_cum_ret"] > values["base_recent_cum_ret"],
            "min_full_5y_cum_ret_gain_pct": values["full_cum_ret_gain"] >= float(limits["min_full_5y_cum_ret_gain_pct"]) / 100.0,
            "drawdown_and_sharpe": abs(float(values["full_max_drawdown"])) <= float(limits["max_5y_drawdown"]) and values["full_sharpe"] >= float(limits["min_5y_sharpe"]),
            "margin_and_stress": values["min_margin_ratio"] is not None and values["min_margin_ratio"] >= float(limits["min_margin_ratio"])
            and values["cum_ret_015"] > values["base_cum_ret_015"],
        }
        candidates[run_id] = {"values": values, "checks": checks, "passed": all(checks.values()), "failed": [key for key, ok in checks.items() if not ok]}
    passed = [run_id for run_id, block in candidates.items() if block["passed"]]
    best = max(passed, key=lambda run_id: (candidates[run_id]["values"]["full_cum_ret"], -list(candidates).index(run_id))) if passed else None
    return {
        "stage": STAGE, "gate": "K_CARRY", "base": CARRY_BASE, "thresholds": limits, "candidates": candidates, "passed": bool(best), "track3_best": best,
        "trigger_run": CARRY_TRIGGER_RUN,
        "rule": "五条同时满足才算过线（两者都过时取 5 年累计净收益更高者）；未过线时联合运行 p25_q3_carry_v2 严禁补跑。「无异常基差爆仓」按矩阵的 "
                "beat_base_015_stress 落地：0.15% 压力档全期累计净收益高于基准；紧急基差 / 缺线退出次数只披露",
        "conventions": {"segments": "各成本档的逐小时账本按段起点重新基化（口径 K25-10）", "margin": "完整 5 年基准档段内持仓小时的最低期货保证金率",
                        "exits": "紧急基差 / 缺线退出按平仓时刻落在段内计数（基准档的逐配对记录）"},
    }


def carry_failure_labels(block: Mapping[str, Any], limits: Mapping[str, Any]) -> list[str]:
    """一个候选没有过的那几条，写成带取值的中文（第五条再拆成保证金率与 0.15% 压力档两项；只给横向对比报告用，``segments.md`` 的判定列保持落盘时的写法）。"""
    value = block["values"]
    margin_floor, gain_floor = float(limits["min_margin_ratio"]), float(limits["min_full_5y_cum_ret_gain_pct"])
    labels = {
        "beat_base_early_cum_ret": f"早期段累计净收益 {_pct(value['early_cum_ret'], signed=True)} 没有高于基准 {_pct(value['base_early_cum_ret'], signed=True)}",
        "beat_base_recent_cum_ret": f"近期段累计净收益 {_pct(value['recent_cum_ret'], signed=True)} 没有高于基准 {_pct(value['base_recent_cum_ret'], signed=True)}",
        "min_full_5y_cum_ret_gain_pct": f"5 年全期提升 {_pct(value['full_cum_ret_gain'], signed=True)} 不到 {gain_floor:.1f} 个百分点",
        "drawdown_and_sharpe": f"5 年回撤 {_pct(value['full_max_drawdown'])} 或净夏普 {_num(value['full_sharpe'])} 不过线",
    }
    out = []
    for key in block["failed"]:
        if key != "margin_and_stress":
            out.append(labels[key])
            continue
        if value["min_margin_ratio"] is None or value["min_margin_ratio"] < margin_floor:
            out.append(f"最低保证金率 {_pct(value['min_margin_ratio'])} 不到 {margin_floor:.0%}")
        if not value["cum_ret_015"] > value["base_cum_ret_015"]:
            out.append(f"0.15% 压力档 {_pct(value['cum_ret_015'], signed=True)} 没有高于基准 {_pct(value['base_cum_ret_015'], signed=True)}")
    return out


def render_carry_markdown(data: Mapping[str, Any], trigger: Mapping[str, Any], *, labelled: bool = False) -> list[str]:
    """Track 3 的三段指标与 K_CARRY 判定（``segments.md``；全部由 ``data`` / ``trigger`` 插值）。``labelled`` 给横向对比报告用：第五条的两个子项
    各自标判定、没有过的那几条写成带取值的中文；缺省 False 时与已落盘的 ``segments.md`` 逐字相同。"""
    lines = [f"# 阶段二十五 Track 3 · Carry 扩容跨 5 年双时代验真 · 三段指标与 {trigger['gate']} 判定", ""]
    lines += [
        f"- 基准：`{CARRY_BASE}`（现役 T3_ASVOL 原配 Carry，样本外窗拉长到完整 5 年）；候选：" + "、".join(f"`{run_id}`" for run_id in trigger["candidates"]),
        "- 窗口：完整 5 年 2021-03-01 ~ 2026-05-31（1,918 天）= 早期牛熊段 1,005 天 + 近期开发段 913 天；面板 `outputs/p25_dev_carry_5y_panels`"
        "（2020-07-01 ~ 2026-05-31 23:00 UTC，封存盲测集一个字节都没有读）",
        "- 口径（K25-10）：各成本档的逐小时账本按段起点重新基化，累计净收益 = 段末权益 / 段初权益 − 1；平均现货利用率取段内全部小时，"
        "最低保证金率取段内持仓小时；紧急基差 / 缺线退出按平仓时刻落在段内计数（基准档）。",
        f"- **{trigger['gate']}：{'过线，Track3_best = ' + str(trigger['track3_best']) if trigger['passed'] else '不过线'}**"
        + (f"（触发条件联合运行 `{trigger['trigger_run']}`）" if trigger["passed"] else f"（`{trigger['trigger_run']}` 不跑）") + "。",
        "",
    ]
    header = ("运行", "段", "天数", "净夏普", "年化收益", "累计净收益", "日线最大回撤", "平均现货利用率", "最低保证金率", "紧急基差退出", "缺线强平退出", "保证金减半次数")
    rows = []
    for run_id, block in data["runs"].items():
        for name in (item["name"] for item in data["segments"]):
            base = block["segments"][name]["base"]
            rows.append((
                f"`{run_id}`" if name == "full_5y" else "", data["labels"][name], _int(base.get("n_days")), _num(base.get("sharpe")), _pct(base.get("ann_return")),
                _pct(base.get("total_return"), signed=True), _pct(base.get("max_drawdown")), _pct(base.get("avg_spot_utilization")), _pct(base.get("min_margin_ratio")),
                _int(base.get("n_exit_basis")), _int(base.get("n_exit_stale")), _int(base.get("n_halvings")),
            ))
    lines += _table(header, rows)
    lines += ["", "各成本档的累计净收益（同一段起点重新基化）：", ""]
    tags = sorted(next(iter(data["runs"].values()))["segments"]["full_5y"]["tiers"], key=lambda tag: float(tag.rstrip("%")) / 100.0)
    rows = []
    for run_id, block in data["runs"].items():
        for name in (item["name"] for item in data["segments"]):
            rows.append([f"`{run_id}`" if name == "full_5y" else "", data["labels"][name], *[_pct(block["segments"][name]["tiers"][tag]["total_return"], signed=True) for tag in tags]])
    lines += _table(("运行", "段", *tags), rows, left=2)
    lines += ["", f"## {trigger['gate']}（候选相对 `{CARRY_BASE}`，五条全满足才算过线）", ""]
    limits = trigger["thresholds"]
    rows = []
    for run_id, block in trigger["candidates"].items():
        value = block["values"]
        rows.append((
            f"`{run_id}`",
            f"{_pct(value['early_cum_ret'], signed=True)} 对 {_pct(value['base_early_cum_ret'], signed=True)}（{_yes(block['checks']['beat_base_early_cum_ret'])}）",
            f"{_pct(value['recent_cum_ret'], signed=True)} 对 {_pct(value['base_recent_cum_ret'], signed=True)}（{_yes(block['checks']['beat_base_recent_cum_ret'])}）",
            f"{_pct(value['full_cum_ret_gain'], signed=True)}（≥ +{float(limits['min_full_5y_cum_ret_gain_pct']):.1f}%，{_yes(block['checks']['min_full_5y_cum_ret_gain_pct'])}）",
            f"回撤 {_pct(value['full_max_drawdown'])} / 夏普 {_num(value['full_sharpe'])}（≤ {float(limits['max_5y_drawdown']):.1%} 且 ≥ {float(limits['min_5y_sharpe']):.1f}，"
            f"{_yes(block['checks']['drawdown_and_sharpe'])}）",
            *(
                (
                    f"{_pct(value['min_margin_ratio'])}（≥ {float(limits['min_margin_ratio']):.0%}，{_yes(value['min_margin_ratio'] is not None and value['min_margin_ratio'] >= float(limits['min_margin_ratio']))}）"
                    f"且 0.15% 档 {_pct(value['cum_ret_015'], signed=True)} 对 {_pct(value['base_cum_ret_015'], signed=True)}"
                    f"（{_yes(value['cum_ret_015'] > value['base_cum_ret_015'])}）",
                    "**过线**" if block["passed"] else "不过线（" + "；".join(carry_failure_labels(block, limits)) + "）",
                )
                if labelled else (
                    f"{_pct(value['min_margin_ratio'])}（≥ {float(limits['min_margin_ratio']):.0%}）且 0.15% 档 {_pct(value['cum_ret_015'], signed=True)} 对 "
                    f"{_pct(value['base_cum_ret_015'], signed=True)}（{_yes(block['checks']['margin_and_stress'])}）",
                    "**过线**" if block["passed"] else "不过线（" + "、".join(block["failed"]) + "）",
                )
            ),
        ))
    lines += _table(("候选", "① 早期段累计净收益", "② 近期段累计净收益", "③ 5 年全期提升", "④ 5 年回撤与夏普", "⑤ 保证金率与 0.15% 档", "判定"), rows)
    base_exits = data["runs"][CARRY_BASE]["segments"]["full_5y"]["base"]
    lines += [
        "",
        "紧急基差退出次数（完整 5 年，基准档）：" + "、".join(
            f"`{run_id}` {_int((block['segments']['full_5y']['base'] or {}).get('n_exit_basis'))}" for run_id, block in data["runs"].items()
        ) + f"（基准 `{CARRY_BASE}` {_int(base_exits.get('n_exit_basis'))}；只披露，不参与判定——「无异常基差爆仓」按矩阵的 beat_base_015_stress 落地）。",
        "",
    ]
    return lines


def write_carry_outputs(root: Path, data: Mapping[str, Any], trigger: Mapping[str, Any]) -> list[Path]:
    """落盘 Track 3 的三段指标与触发判定（只写一次；三个文件里有任何一个已经存在即拒绝覆写）。"""
    folder = root / CARRY_OUT
    existing = [name for name in CARRY_FILES if (folder / name).exists()]
    if existing:
        raise FileExistsError(f"{CARRY_OUT} 里已经有 {existing}：三段指标与触发判定只写一次")
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in (
        (CARRY_SEGMENTS_MD, "\n".join(render_carry_markdown(data, trigger)) + "\n"),
        (CARRY_SEGMENTS_JSON, json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n"),
        (CARRY_TRIGGER, json.dumps(jsonable(trigger), ensure_ascii=False, indent=2) + "\n"),
    ):
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written



# --------------------------------------------------------------------------------------
# Track 1 / Track 2：独立 AI 线的入库运行与零重训格（先核登记，再读字节）
# --------------------------------------------------------------------------------------
AI_DIR = ec.AI_DIR
MATRIX23_PATH = "docs/phase23_matrix.yaml"
MIDCAP_AUDIT = "reports/indep_ai/phase25_midcap/midcap_universe_audit.json"  # Step 1.0 的币池覆盖预检（ADV 分位）
PANEL_TEXT = "outputs/p13a_dev_panels/panel"
DEV_WINDOW = (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS)
MID_GUARD: dict[str, Any] = {  # 中市值两场训练的登记键（docs/PHASE25_REGISTER.md 3.2）
    "universe.rank_min": 21, "universe.top_n": 55, "universe.min_adv_usd": 10_000_000, "universe.min_list_bars": 4320, "universe.adv_window_bars": 720,
    "universe.max_missing_ratio": 0.05, "trading.max_adv_participation": 0.002, "trading.reference_capital_usd": 100_000.0, "trading.decision_hours": 24,
    "window.hold_hours": 24,
}
SHORT_GUARD: dict[str, Any] = {"universe.top_n": 20, "universe.min_adv_usd": 50_000_000, "universe.min_list_bars": 4320, "window.decision_hours": 4}
AI_RUNS: dict[str, dict[str, Any]] = {  # 训练场 → 轨道 / 模型 / 标签跨度（None = 24H 不改跨度）/ Batch 2 特征组 / 输入宽度
    "p25_mid_lgbm_28": {"track": "mid", "kind": "lgbm", "hold": None, "groups": None, "width": 28},
    "p25_mid_lgbm_pm": {"track": "mid", "kind": "lgbm", "hold": None, "groups": ["pack_p", "pack_m"], "width": 36},
    "p25_h8_lgbm_28": {"track": "short", "kind": "lgbm", "hold": 8, "groups": None, "width": 28},
    "p25_h8_lgbm_pm": {"track": "short", "kind": "lgbm", "hold": 8, "groups": ["pack_p", "pack_m"], "width": 36},
    "p25_h4_lgbm_pm": {"track": "short", "kind": "lgbm", "hold": 4, "groups": ["pack_p", "pack_m"], "width": 36},
}
TRACK_RUNS: dict[str, tuple[str, ...]] = {track: tuple(run for run, spec in AI_RUNS.items() if spec["track"] == track) for track in ce.P25_TRACKS}
TRACK_CELLS: dict[str, tuple[str, ...]] = {  # 各轨登记的全部零重训格（含依赖最佳者的受限格）
    "mid": ("p25_mid_28_d", "p25_mid_28_reg_d", "p25_mid_pm_d", "p25_mid_pm_reg_d", "p25_mid_best_k1000_u5", "p25_mid_best_k1000_u10"),
    "short": ("p25_short_best_d", "p25_short_best_reg_d"),
}
REGIME_D = ce.P25_REGIME_D_RUN
REGISTERED, REGISTERED_RUN = c23.REGISTERED, c23.REGISTERED_RUN
NEW_BASELINE, NEW_BASELINE_RUN = c24.NEW_BASELINE, c24.NEW_BASELINE_RUN
CODE_LABELS: dict[str, str] = {
    **{run_id: f"{'中市值' if spec['track'] == 'mid' else '短周期'}训练场（{spec['width']} 维，{spec['hold'] or 24}H）" for run_id, spec in AI_RUNS.items()},
    "p25_mid_28_d": "p25_mid_lgbm_28 + D 路径（0.5）", "p25_mid_28_reg_d": "p25_mid_lgbm_28 + D 路径（0.5）+ R0_DEF",
    "p25_mid_pm_d": "p25_mid_lgbm_pm + D 路径（0.5）", "p25_mid_pm_reg_d": "p25_mid_lgbm_pm + D 路径（0.5）+ R0_DEF",
    "p25_mid_best_k1000_u5": "Mid_LGBM_best，1,000 U / 5 U", "p25_mid_best_k1000_u10": "Mid_LGBM_best，1,000 U / 10 U",
    "p25_short_best_d": "short_best_run + D 路径（0.5）", "p25_short_best_reg_d": "short_best_run + D 路径（0.5）+ R0_DEF",
    REGIME_D: "阶段二十三：胜出融合 + R0_DEF（D，0.5）", REGISTERED: "G2-0 正式参照（p13a_base）", NEW_BASELINE: "G2-0 新基线（缩放后死区 + 订单复核）",
}


def check_run25(root: Path, run_id: str, summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一场训练场的登记核对（任何一项不符即报错）：集成组 / 成本档 / 逐档指标重算 / 恒等式 / 封存之上，再核 21 折开发窗、阶段标注与仓库相对路径、
    输入宽度、配置快照的登记键（strict_v2、统一 P0 基线、execution_watch、db03 执行档、集成分组、币池与硬帽 / 标签跨度与决策时钟、
    Batch 2 特征组）以及短周期 8H 的相位表标注。"""
    expected = AI_RUNS[run_id]
    label = f"运行 {run_id}"
    identity, seal, verified = c22.check_run_series(run_id, summary, GROUPS, label)
    seals.append(seal)
    window = summary["window"]
    if (c22._day(window["oos_start"]), c22._day(window["oos_end"]), int(window["n_folds"])) != DEV_WINDOW:
        raise ValueError(f"{label} 的窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    if summary.get("stage") != ai.STAGE_P25 or int(summary["model"]["n_features"]) != int(expected["width"]):
        raise ValueError(f"{label} 的阶段标注 / 输入宽度 {summary.get('stage')!r} / {summary['model']['n_features']} 不是 {ai.STAGE_P25!r} / {expected['width']}")
    if (summary.get("data") or {}).get("source") != PANEL_TEXT:
        raise ValueError(f"{label} 的面板来源 {(summary.get('data') or {}).get('source')!r} 不是 {PANEL_TEXT!r}（仓库相对路径）")
    flat = c20._snapshot_flat(root, run_id)
    want: dict[str, Any] = {
        "run.name": run_id, "model.kind": expected["kind"], "model.params.boundary_version": "strict_v2", "run.fold_cache": True,
        "diagnostics.training_curves": True, "trading.execution_watch": True, "trading.weak_entry_filter_quantile": 0.0,
        "data.end": c23.DEV_END_TEXT, "data.sealed_from": c23.SEAL_TEXT, "run.ensemble_groups": c23.ENSEMBLE,
        "trading.entry_thresh": c23.TIER_DB03[0], "trading.exit_thresh": c23.TIER_DB03[1], "trading.rebalance_deadband": c23.TIER_DB03[2],
        **{f"trading.{key}": True for key in c22.P0_SWITCHES},
        **(MID_GUARD if expected["track"] == "mid" else SHORT_GUARD),
    }
    if expected["hold"] is not None:
        want.update({"window.hold_hours": expected["hold"], "trading.decision_hours": expected["hold"]})
    wrong = {key: (flat.get(key, "<缺>"), value) for key, value in want.items() if flat.get(key) != value}
    if wrong:
        raise ValueError(f"{label} 的配置快照与登记不符：{wrong}")
    if flat.get("window.batch2_feature_groups") != expected["groups"]:
        raise ValueError(f"{label} 的 Batch 2 特征组是 {flat.get('window.batch2_feature_groups')!r}，登记是 {expected['groups']!r}")
    hours = 24 if expected["hold"] is None else int(expected["hold"])
    note = summary.get("phase_sensitivity")
    if hours == 8:
        blocks = summary["aggregate"]["phases"]
        if not note or note["not_applicable_hours"] != [4, 12, 20] or note["applicable_hours"] != [0, 8, 16] or any(
            blocks.get(str(hour), {}).get("status") != bt.PHASE_NOT_APPLICABLE for hour in (4, 12, 20)
        ):
            raise ValueError(f"{label} 是 8H 决策，被跳过的相位没有按口径 K25-4 如实标注：{note!r}")
    elif note is not None:
        raise ValueError(f"{label} 的决策时钟是 {hours}H，汇总里却不应当有相位表标注")
    return {
        "identity": identity, "n_verified": verified, "n_features": int(summary["model"]["n_features"]), "track": expected["track"],
        "elapsed_sec": summary.get("elapsed_sec"), "created_at": summary.get("created_at"), "model": summary["model"].get("label"),
        "workers": int(summary.get("workers") or 1), "phase_sensitivity": note,
    }


def check_cell25(root: Path, matrix: Mapping[str, Any], cell: ce.Cell25, summary: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """一个零重训格的登记核对（任何一项不符即报错）：窗口 / 阶段 / 轨道 / 路径 / Regime / 资金档、规则与登记格定义逐键相同、集成组与成本档
    （受限格只有主计分档）、恒等式、逐档指标重算、封存核验记录、全账户事后敞口观测齐全、预测文件的 SHA-256 与汇总登记的相同、相位表。"""
    label = f"格 {cell.id}"
    window = summary["window"]
    if (c22._day(window["start"]), c22._day(window["end"]), int(window["n_folds"])) != DEV_WINDOW:
        raise ValueError(f"{label} 的窗口 {window['start']} ~ {window['end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    if summary.get("stage") != ce.P25_STAGE:
        raise ValueError(f"{label} 的阶段标注 {summary.get('stage')!r} 不是 {ce.P25_STAGE!r}")
    for key in ("track", "path", "mode", "defillama_lag", "constrained"):
        if summary.get(key) != getattr(cell, key):
            raise ValueError(f"{label} 汇总的 {key} 是 {summary.get(key)!r}，登记格是 {getattr(cell, key)!r}")
    if str(summary.get("prediction_run") or "") != cell.prediction_run:
        raise ValueError(f"{label} 的预测源 {summary.get('prediction_run')!r} 与登记格 {cell.prediction_run!r} 不同")
    expected, landed = jsonable(ce._rules_dict(ce.p25_rules(root, matrix, cell))), summary["rules"]
    unknown = sorted(set(landed) - set(expected))
    differ = [key for key, value in landed.items() if key in expected and value != expected[key]]
    if unknown or differ:
        raise ValueError(f"{label} 登记的规则与登记格定义算出的不同（多出 {unknown}，不同 {differ}）")
    single = cell.constrained
    primary = ce.P25_PRIMARY[cell.track]
    tags = [primary] if single else list(LEVEL_TAGS)
    groups = list(summary["groups"])
    c22.check_groups(label, groups, GROUPS)
    if [str(tag) for tag in summary["cost"]["levels"]] != tags or str(summary["cost"]["base_tag"]) != primary:
        raise ValueError(f"{label} 的成本档 {list(summary['cost']['levels'])} / 基准档 {summary['cost'].get('base_tag')!r} 与登记的不同")
    capital = float(summary["capital"])
    for group in groups:
        c22.require_series(f"{label} 的 {group} 组", summary["groups"][group]["levels"], tags)
    identity = max(c22._identity_error(summary["groups"][g]["levels"][t], f"{label} 的 {g} / {t} 档", capital) for g in groups for t in tags)
    if identity > IDENTITY_TOL:
        raise ValueError(f"{label} 的账务恒等式最大误差 {identity:.3e} 超过 {IDENTITY_TOL:.0e}")
    seals.append(c22._seal_record(
        label, window["end"],
        [(f"{label} 的 {group} 组 {tag} 档", block["daily_dates"], block["daily_returns"], block["metrics"].get("total_return"))
         for group in groups for tag in tags for block in (summary["groups"][group]["levels"][tag],)],
    ))
    verified = sum(c22.verify_tier_metrics(f"{label} 的 {group} 组", summary["groups"][group]["levels"], tags) for group in groups)
    watch = {group: block.get("exposure_watch") for group, block in summary["execution"].items()} if single else summary.get("execution_watch") or {}
    if set(watch) != set(GROUPS) or not all((watch[group] or {}).get("observed") for group in groups):
        raise ValueError(f"{label} 没有逐组的全账户事后敞口观测（execution_watch）")
    folder = root / ce.LOCAL_ROOT / cell.prediction_run
    for group in groups:
        path = folder / f"predictions_{group}.parquet"
        if not path.exists() or ai.sha256_file(path) != (summary.get("prediction_sha256") or {}).get(group):
            raise ValueError(f"{label} 的 {group} 组预测文件与汇总登记的 SHA-256 对不上：{path.as_posix()}")
    hours, note = int(landed["decision_hours"]), summary.get("phase_sensitivity")
    applicable = set() if single else {str(hour) for hour in bt.PHASE_HOURS if hours == 24 or hour % hours == 0}
    phases = {str(hour) for group in groups for hour in summary["groups"][group]["phases"]}
    if phases != applicable or (hours == 8) != bool(note):
        raise ValueError(f"{label} 的相位重放集合 {sorted(phases)} / 标注 {note!r} 与 {hours}H 决策时钟的登记不同（适用 {sorted(applicable)}）")
    if single and (float(summary["capital"]), float(summary["min_notional"])) != (float(cell.capital), float(cell.min_notional)):
        raise ValueError(f"{label} 的资金档 / 最小名义与登记格不同")
    execution = summary.get("execution") or {}
    return {
        "identity": identity, "n_verified": verified, "path": cell.path, "mode": cell.mode, "constrained": single,
        "capital": float(cell.capital) if single else None, "min_notional": float(cell.min_notional) if single else None,
        "prediction_run": cell.prediction_run, "elapsed_sec": summary.get("elapsed_sec"),
        # 受限格的离散成交：请求订单与拒单的笔数（各组求和）、拒单名义占请求名义的比例（跨组中位数）
        "orders": None if not single else {
            "requested": int(sum(int(block["n_orders_requested"]) for block in execution.values())),
            "rejected": int(sum(int(block["rejected"]["count"]) for block in execution.values())),
            "rejected_share_median": _median([block["rejected"].get("share_of_requested") for block in execution.values()]),
        },
        # 全账户事后敞口观测（trading.execution_watch）：结算之后仍超限的小时数、最长连续小时、净 / 总敞口的最大值与敞口上限（只观测、不补成交）
        "watch": None if not single else {
            group: {
                **{key: (block.get("exposure_watch") or {}).get(key) for key in ("hours", "hours_net", "hours_gross", "longest_hours", "max_abs_net", "max_gross", "complete")},
                "no_new_fill": ((block.get("exposure_watch") or {}).get("by_reason") or {}).get("no_new_fill"),
                "net_cap": summary["groups"][group]["levels"][primary]["order_review"].get("net_cap"),
                "gross_cap": summary["groups"][group]["levels"][primary]["order_review"].get("gross_cap"),
            }
            for group, block in execution.items()
        },
    }


def trigger_consistency(landed: Mapping[str, Any], rebuilt: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """落盘的触发判定与报告里重算的是否一致：过线结论、触发运行名、逐项判定、最佳者的登记字段逐位相同，数值差 ≤ 1e-12。"""
    checks = {"passed": landed.get("passed") == rebuilt["passed"], "trigger_run": landed.get("trigger_run") == rebuilt["trigger_run"],
              "checks": landed.get("checks") == rebuilt["checks"], "thresholds": landed.get("thresholds") == rebuilt["thresholds"]}
    for key in keys:
        checks[f"best:{key}"] = (landed.get("best") or {}).get(key) == rebuilt["best"][key]
    for key, value in rebuilt["values"].items():
        mine = (landed.get("values") or {}).get(key)
        checks[f"value:{key}"] = (mine is None and value is None) or (
            mine is not None and value is not None and abs(float(mine) - float(value)) <= 1e-12
        )
    return {"consistent": all(checks.values()), "checks": checks, "n_checks": len(checks)}


def level_series(summary: Mapping[str, Any], unit: str, tag: str) -> tuple[list[str], list[float]]:
    block = ce._p25_units(summary)[unit]["levels"][tag]
    return [str(day) for day in block["daily_dates"]], [float(value) for value in block["daily_returns"]]


def correlation_at(left: Mapping[str, Any], right: Mapping[str, Any], tag: str) -> dict[str, Any]:
    """两份汇总在 ``tag`` 档的日收益 Pearson 相关：逐集成组（同代号配对、共同日期对齐）与带符号 / 绝对值的跨组中位数。"""
    groups: dict[str, float | None] = {}
    n_days = 0
    for group in GROUPS:
        rho, n, _ = ec._aligned_rho(level_series(left, group, tag), level_series(right, group, tag))
        groups[group] = rho
        n_days = max(n_days, n)
    valid = [value for value in groups.values() if value is not None]
    median = float(np.median(valid)) if len(valid) == len(GROUPS) else None
    return {"tag": tag, "groups": groups, "median": median, "abs_median": None if median is None else abs(median), "n_days": n_days}


def view_at(summary: Mapping[str, Any], tag: str) -> dict[str, Any]:
    """一场训练场或一个格的视图改以 ``tag`` 档为基准档（``recent_sharpe`` / ``turnover`` / ``slices`` 等都跟着换档；入库汇总不改）：
    阶段二十五的格汇总把基准档记成该轨的主计分档（中市值 0.10%），训练场汇总的基准档仍是 0.08%。"""
    rebased = {**summary, "cost": {**summary["cost"], "base_tag": tag}}
    return c22.cell_view(rebased) if summary.get("kind") == "cell" else c20.summary_view(rebased)


def ai_inputs(root: Path, matrix: Mapping[str, Any], seals: list[dict[str, Any]]) -> dict[str, Any]:
    """Track 1 / Track 2 的全部只读输入与核对：五场训练场、登记的全部零重训格、两个触发判定（落盘的与重算的逐项比对）、REGIME_D 参照与两套 G2 参照。"""
    run_summaries = {run_id: ec._read_summary(root / AI_DIR / run_id / "summary.json") for run_id in AI_RUNS}
    run_checks = {run_id: check_run25(root, run_id, summary, seals) for run_id, summary in run_summaries.items()}
    best = {
        ce.P25_BEST_PLACEHOLDER["mid"]: ce.p25_mid_best(root, matrix)["cell"], ce.P25_BEST_PLACEHOLDER["short"]: ce.p25_short_best_run(root, matrix)["run"],
    }
    cells = [cell for cell in ce.p25_all_cells(matrix, best=best) if cell.id != cell.prediction_run]
    if [cell.id for cell in cells] != [*TRACK_CELLS["mid"], *TRACK_CELLS["short"]]:
        raise ValueError(f"矩阵登记的零重训格 {[cell.id for cell in cells]} 与本模块登记的不同")
    cell_summaries: dict[str, dict[str, Any]] = {}
    for track in ce.P25_TRACKS:
        runs_dir = root / ce.P25_RUNS_DIR[track]
        landed = {path.name for path in runs_dir.iterdir() if path.is_dir()} if runs_dir.exists() else set()
        extra = sorted(landed - set(TRACK_CELLS[track]))
        if extra:
            raise FileNotFoundError(f"{ce.P25_RUNS_DIR[track]} 里多出登记之外的格：{extra}")
        for cell in (item for item in cells if item.track == track):
            state = ce.cell_state(ce.p25_summary_path(root, cell).parent)
            if state["state"] != ce.STATE_COMPLETED:
                raise FileNotFoundError(f"格 {cell.id} 的落盘状态是 {state['state']}（{state.get('marker')}），不是 {ce.STATE_COMPLETED}：不读取它的汇总")
            cell_summaries[cell.id] = ce.p25_load_summary(root, cell)
    cell_checks = {cell.id: check_cell25(root, matrix, cell, cell_summaries[cell.id], seals) for cell in cells}
    # 防空仓清单：本地账本 / 成交明细（训练场取 0.08% 档、格取各自的主计分档；读之前各自与入库汇总交叉核对，明细不在本机时记 None）
    local: dict[str, Any] = {run_id: c20.local_facts(root, run_id, summary) for run_id, summary in run_summaries.items()}
    local.update({cell.id: c22.cell_local_facts(root, cell_summaries[cell.id], detail_dir=ce.P25_DETAIL_DIR) for cell in cells})
    views: dict[str, dict[str, Any]] = {run_id: c20.summary_view(summary) for run_id, summary in run_summaries.items()}
    views.update({cell_id: c22.cell_view(summary) for cell_id, summary in cell_summaries.items()})

    # 阶段二十三的 REGIME_D 格（相关性判据的参照）走阶段二十三的同一道闸；两套 G2 参照只作对照行的上下文
    matrix23 = yaml.safe_load((root / MATRIX23_PATH).read_text(encoding="utf-8"))
    overlays = [cell for cell in c24.regime_cells(root, matrix23) if cell.id == REGIME_D]
    regime_summary = c23.load_cells(root, overlays, exact=False)[REGIME_D]
    regime_check = c23.check_cell(root, matrix23, overlays[0], regime_summary, seals)
    views[REGIME_D] = c22.cell_view(regime_summary)
    registered_summary, registered_check = c23.check_reference(root, REGISTERED, REGISTERED_RUN, seals)
    views[REGISTERED] = c20.summary_view(registered_summary)
    replay = c20.load_p0_replay(root)
    views[NEW_BASELINE] = c20.replay_view(replay["runs"][NEW_BASELINE_RUN])
    replay_check = c23.check_replay_run(replay, NEW_BASELINE_RUN, seals)

    landed_mid = json.loads((root / ce.P25_OUT_DIR["mid"] / ce.P25_TRIGGER_FILE).read_text(encoding="utf-8"))
    landed_short = json.loads((root / ce.P25_OUT_DIR["short"] / ce.P25_TRIGGER_FILE).read_text(encoding="utf-8"))
    mid, short = ce.p25_mid_trigger(root, matrix), ce.p25_short_trigger(root, matrix)
    tracks = {}
    for track, rebuilt, landed in (("mid", mid, landed_mid), ("short", short, landed_short)):
        codes = [*TRACK_RUNS[track], *TRACK_CELLS[track]]
        primary = ce.P25_PRIMARY[track]
        facts = {}
        for code in codes:
            summary = run_summaries.get(code) or cell_summaries[code]
            view = view_at(summary, primary)  # 主计分档上的视图：近期净夏普 / 换手 / 切片 / 极差都与触发判定同档
            facts[code] = {
                "label": CODE_LABELS.get(code, code), "constrained": code in cell_checks and cell_checks[code]["constrained"], "capital": None if code not in cell_checks else cell_checks[code]["capital"],
                "kpi": c20._kpi(view), "sharpe_primary": view["cost"][primary]["sharpe"] if primary in view["cost"] else None,
                "sharpe_008": view["cost"][BASE_TAG]["sharpe"] if BASE_TAG in view["cost"] else None,
                "sharpe_010": view["cost"].get(MID_TAG, {}).get("sharpe") if MID_TAG in view["cost"] else None,
                "sharpe_015": view["cost"].get(STRESS_TAG, {}).get("sharpe") if STRESS_TAG in view["cost"] else None,
                "recent_sharpe": view["recent_sharpe"], "slices": view["slices"],
                "corr_008": correlation_at(summary, regime_summary, BASE_TAG) if BASE_TAG in view["cost"] else None,
                "corr_010": correlation_at(summary, regime_summary, MID_TAG) if MID_TAG in view["cost"] else None,
                "phase_floor": c22.phase_floor(view), "local": None if not local[code] else local[code]["median"],
            }
        tracks[track] = {
            "runs": list(TRACK_RUNS[track]), "cells": list(TRACK_CELLS[track]), "primary_tag": primary,
            "trigger": rebuilt, "landed_trigger": trigger_consistency(landed, rebuilt, ("cell", "source_run", "path", "mode")),
            "facts": facts, "candidates": rebuilt["candidates"],
            "k1000": {code: facts[code] for code in TRACK_CELLS[track] if facts[code]["constrained"]},
        }
    return {
        "tracks": tracks, "views": views, "run_checks": run_checks, "cell_checks": cell_checks, "regime_check": regime_check,
        "registered_check": registered_check, "replay_check": replay_check, "regime_d": REGIME_D,
    }



# --------------------------------------------------------------------------------------
# Track 4：多支柱联合统一账户 Q_v3（纯开发窗 913 天）
# --------------------------------------------------------------------------------------
BASELINE_JOINT, LEGACY_JOINT = "p24_q_regd_10_net", "p24_q_base_a3"
GATE_OF_JOINT: dict[str, str] = {"p25_q3_carry_v2": "K_CARRY", "p25_q3_midcap": "K_MID", "p25_q3_short": "K_SHORT"}
FULL_RUN, MK_RUN = "p25_q3_full", "p25_q3_full_mk"
LEG_BUDGET: dict[str, float] = {"midcap_ai": 0.60, "short_ai": 0.50}
LEG_OF_GATE: dict[str, str] = {"K_MID": "midcap_ai", "K_SHORT": "short_ai"}
MARGIN_GUARD: dict[str, Any] = c24.MARGIN_GUARD
TOUCH_MODEL = "bar_touch_fallback"
CARRY_KEYS: tuple[str, ...] = (
    "top_n", "min_perp_adv_usd", "min_spot_adv_usd", "entry_ann_fund_7d", "entry_ann_fund_3d", "exit_ann_fund_7d", "max_positions", "pair_spot_weight", "max_total_spot_weight",
)
PROMOTION_LABELS: dict[str, str] = {
    "a_sharpe_and_return": "① 0.08% 净夏普严格高于基线且年化收益不低于基线", "b_drawdown": "② 日线最大回撤浅于基线（或卡玛提升 ≥ +0.30 且回撤 ≤ 12%）",
    "c_stress_and_maker": "③ 0.15% 档净夏普 ≥ 2.05 且触价 Maker 净夏普 ≥ 2.38", "d_margin_and_triggers": "④ 各集成组最低保证金率 ≥ 35% 且降杠杆触发 ≤ 6 次",
    "e_gate_and_seal": "⑤ Gate 1 v4 干净检出且封存零越界",
}
P25_CAVEATS: tuple[str, ...] = (
    "三个独立门槛（K_MID / K_SHORT / K_CARRY）与联合账户的五条晋级门禁都只描述；本阶段绝不解封 2026-06-01 起的封存盲测集与实盘前瞻封存区。",
    "中市值轨道的主计分档是 0.10%（比 0.08% 更保守抗滑点），相关性判据两侧同取 0.08% 档（口径 K25-6）；近 10 折 = 2023-12 ~ 2026-05（口径 K25-8）。",
    "短周期轨道的 6 相位表按口径 K25-4：8H 决策只有 {0, 8, 16} 三个单相位重放，其余三个如实标注 not_applicable、不补算。",
    "Carry 的「无异常基差爆仓」按矩阵的 beat_base_015_stress 落地（0.15% 压力档全期累计净收益高于基准）；紧急基差 / 缺线退出次数只披露。",
    "联合账户的夏普、回撤与配对区间都在纯开发窗 2023-12 ~ 2026-05（913 天）的账户日收益上计算，与独立 AI 线 21 折窗的数字不可直接比较。",
)


def q3_plan(passed: Mapping[str, bool]) -> list[str]:
    """三个独立门槛的过线结论 → 必须落盘的 Q_v3 运行（登记第 3.5 节：未触发的不补跑，触发了的必须跑齐；三个都不过线时零运行）。"""
    runs = [run_id for run_id, gate in GATE_OF_JOINT.items() if passed.get(gate)]
    if sum(bool(value) for value in passed.values()) >= 2:
        runs.append(FULL_RUN)
    return [*runs, MK_RUN] if runs else []


def q3_legs(run_id: str, passed: Mapping[str, bool]) -> list[tuple[str, float]]:
    """一场 Q_v3 运行登记的扩展 AI 腿 (名字, 预算倍数)：单轨场只有自己那一条，合体场是全部过线轨，Carry 场与触价核验场另行解析。"""
    gates = [gate for gate in (GATE_OF_JOINT.get(run_id),) if gate] if run_id != FULL_RUN else [gate for gate, ok in passed.items() if ok]
    return [(LEG_OF_GATE[gate], LEG_BUDGET[LEG_OF_GATE[gate]]) for gate in gates if gate in LEG_OF_GATE]


def carry_keys(section: Mapping[str, Any]) -> dict[str, Any]:
    universe, rules = section["universe"], section["rules"]
    return {
        "top_n": int(universe["top_n"]), "min_perp_adv_usd": float(universe["min_perp_adv_usd"]), "min_spot_adv_usd": float(universe["min_spot_adv_usd"]),
        "entry_ann_fund_7d": float(rules["entry_ann_fund_7d"]), "entry_ann_fund_3d": float(rules["entry_ann_fund_3d"]), "exit_ann_fund_7d": float(rules["exit_ann_fund_7d"]),
        "max_positions": int(rules["max_positions"]), "pair_spot_weight": float(rules["pair_spot_weight"]), "max_total_spot_weight": float(rules["max_total_spot_weight"]),
    }


def check_joint_run25(
    root: Path, run_id: str, summary: Mapping[str, Any], legs: Sequence[tuple[str, float]], seals: list[dict[str, Any]], *,
    carry: str | None = None, sources: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """一场 Q_v3 联合运行的登记核对（任何一项不符即报错）：运行名 / 阶段 / 纯开发窗、集成组、成本档、保证金警戒、轧差、Maker 撮合模型、扩展腿的名字与
    预算（及预测源 / 硬帽 / 决策时钟）、Carry 替换（登记时）与 Track3_best 的币池 / 规则逐键相同、逐组逐档的日历 / 指标重算 / 四支柱与轧差恒等式、
    扩展腿账务恒等式、跨组汇总与逐组中位数一致。"""
    label = f"联合运行 {run_id}"
    if summary.get("run_id") != run_id or summary.get("stage") != qd.STAGE_P25 or summary.get("smoke") is not False:
        raise ValueError(f"{label} 的汇总不是 {run_id} 的阶段二十五联合运行（run_id {summary.get('run_id')!r}，阶段 {summary.get('stage')!r}）")
    units = [str(unit) for unit in summary["units"]]
    if units != list(GROUPS):
        raise ValueError(f"{label} 的重复单元 {summary['units']!r} 不是 {list(GROUPS)}")
    window, data = summary["window"], summary["data"]
    if (window["oos_start"], window["oos_end"]) != JOINT_OOS or int(window["n_days"]) != JOINT_DAYS:
        raise ValueError(f"{label} 的样本外窗 {window['oos_start']} ~ {window['oos_end']} / {window['n_days']} 天不是登记的纯开发窗")
    if str(window["panel_end"]) > DEV_END_TEXT or str(data["end"]) > DEV_END_TEXT:
        raise ValueError(f"{label} 的面板右端 {window['panel_end']} / 数据右端 {data['end']} 越过 2026-05-31 23:00 UTC")
    snapshot = yaml.safe_load((root / JOINT_DIR / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    guard = snapshot.get("margin_guard") or {}
    if guard.get("mode") != MARGIN_GUARD["mode"] or any(
        key not in guard or ec._blank(guard[key]) or abs(float(guard[key]) - value) > 1e-12 for key, value in MARGIN_GUARD.items() if key != "mode"
    ):
        raise ValueError(f"{label} 的保证金警戒 {guard!r} 不是登记的 all_perp_deleverage（2.5× 触发、减到 2.0×）")
    touch = run_id == MK_RUN
    if bool(snapshot.get("internal_netting", False)) is not True or snapshot.get("maker_fill_model", qp.MAKER_IDEAL) != (TOUCH_MODEL if touch else qp.MAKER_IDEAL):
        raise ValueError(f"{label} 的配置快照里轧差 / Maker 撮合模型的登记与登记不符")
    landed_legs = snapshot.get("extra_ai_legs") or []
    if [(str(item["name"]), float(str(item["budget"]).rstrip("x"))) for item in landed_legs] != [(name, multiplier) for name, multiplier in legs]:
        raise ValueError(f"{label} 登记的扩展 AI 腿 {[(item.get('name'), item.get('budget')) for item in landed_legs]} 与触发的 {[list(item) for item in legs]} 不同")
    ai_block = summary["ai"]
    if int(ai_block.get("n_legs") or 1) != 1 + len(legs) or set(summary.get("extra_ai_legs") or {}) != {name for name, _ in legs}:
        raise ValueError(f"{label} 的汇总没有登记 {len(legs)} 条扩展 AI 腿（n_legs = {ai_block.get('n_legs')!r}）")
    for index, (name, multiplier) in enumerate(legs):
        leg, leg_cfg = summary["extra_ai_legs"][name], landed_legs[index]
        budget = leg.get("budget_values") or {}
        if any(key not in budget or ec._blank(budget[key]) or abs(float(budget[key]) - multiplier * base) > 1e-12 for key, base in zip(qd.AI_BUDGET_KEYS, qd.XAI_BUDGET_BASE, strict=True)):
            raise ValueError(f"{label} 的扩展腿 {name} 的风险预算 {budget} 不是 {multiplier:.2f}× 档")
        source = sources or {}
        if name in source and str(leg_cfg["reuse_preds"][0]) != f"{ce.LOCAL_ROOT}/{source[name]}":
            raise ValueError(f"{label} 的扩展腿 {name} 的预测源 {leg_cfg['reuse_preds']} 不是 {source[name]}")
        trading = leg_cfg["trading"]
        if name == "midcap_ai" and (float(trading["max_adv_participation"]) != MID_GUARD["trading.max_adv_participation"] or int(leg_cfg["universe"]["rank_min"]) != 21):
            raise ValueError(f"{label} 的 midcap_ai 腿没有带登记的参与度硬帽 / 名次切片")
    if carry is not None:
        best = yaml.safe_load((root / CARRY_DIR / carry / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
        mine, want = carry_keys(snapshot["carry"]), carry_keys(best)
        if mine != want:
            raise ValueError(f"{label} 的 Carry 段 {mine} 与 Track3_best `{carry}` 的不同 {want}")
    netting, maker = summary.get("netting"), summary.get("maker_fill_model")
    if netting is None or (maker is not None) is not touch or (maker is not None and maker.get("model") != TOUCH_MODEL):
        raise ValueError(f"{label} 的轧差披露{'缺' if netting is None else '有'}、Maker 撮合披露与登记不符")
    identity = netting_error = leg_identity = 0.0
    verified = 0
    for unit in GROUPS:
        for tag in LEVEL_TAGS:
            block = summary["groups"][unit]["levels"][tag]
            name = f"{label} 的 {unit} 组 {tag} 档"
            values = np.asarray(block["daily"]["returns"], dtype=float)
            base = mt.performance_metrics(values, 365)
            recomputed = {key: float(base[key]) for key in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")}
            recomputed["total_return"] = float(np.cumprod(1.0 + values)[-1] - 1.0)
            gaps = {key: abs(value - float(block["metrics"][key])) for key, value in recomputed.items() if np.isfinite(value) and np.isfinite(float(block["metrics"][key]))}
            if not gaps or not max(gaps.values()) <= c24.METRIC_TOL:
                raise ValueError(f"{name} 的登记指标与由日收益重算的相差 {max(gaps.values()):.3e}（上限 {c24.METRIC_TOL:.0e}）")
            verified += 1
            account = block["account"]
            identity = max(identity, float(account.get("max_attribution_error") or 0.0))
            netting_error = max(netting_error, float(account.get("netting_identity_error") or 0.0))
    leg_identity = max((float(block.get("identity_error") or 0.0) for block in (summary.get("extra_ai_legs") or {}).values()), default=0.0)
    if identity > c24.IDENTITY_TOL or leg_identity > c24.IDENTITY_TOL:
        raise ValueError(f"{label} 的四支柱 / 扩展腿账务恒等式最大误差 {max(identity, leg_identity):.3e} 超过 {c24.IDENTITY_TOL:.0e}")
    if netting_error > c24.NETTING_TOL:
        raise ValueError(f"{label} 的轧差恒等式最大误差 {netting_error:.3e} 超过 {c24.NETTING_TOL:.0e}")
    seals.append(c24._joint_seal_record(label, window["oos_end"], [
        (f"{label} 的 {unit} 组 {tag} 档", summary["groups"][unit]["levels"][tag]["daily"]["dates"], summary["groups"][unit]["levels"][tag]["daily"]["returns"],
         summary["groups"][unit]["levels"][tag]["metrics"]["total_return"])
        for unit in GROUPS for tag in LEVEL_TAGS
    ]))
    for tag in LEVEL_TAGS:
        for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown"):
            if abs(float(summary["aggregate"]["levels"][tag][key]["median"]) - float(_median([summary["groups"][unit]["levels"][tag]["metrics"][key] for unit in GROUPS]))) > 1e-12:
                raise ValueError(f"{label} 的 {tag} 档 {key} 跨组中位数与逐组不符")
    return {
        "identity": identity, "netting_identity": netting_error, "extra_leg_identity": leg_identity, "n_verified": verified, "n_days": int(window["n_days"]),
        "legs": [name for name, _ in legs], "carry": carry, "maker": TOUCH_MODEL if touch else None,
    }


def q_v3_promotion(
    by_tag: Mapping[str, Mapping[str, Mapping[str, Any]]], *, limits: Mapping[str, Any], base: str = BASELINE_JOINT, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """联合账户 ``Q_v3`` 的五条晋级门禁（规格书 4.3，纯函数；相对 ``p24_q_regd_10_net``，纯开发窗）：① 0.08% 档跨组中位净夏普严格高于基线且年化收益不低于
    基线；② 日线最大回撤浅于基线（或卡玛比率提升 ≥ +0.30 且回撤 ≤ 12%）；③ 0.15% 档净夏普达标且触价 Maker 净夏普达标（只有带触价模型的那一场能评估）；
    ④ 各集成组最低保证金率 ≥ 35% 且降杠杆触发 ≤ 6 次；⑤ Gate 1 与封存。五项都过才算 ``passed``；只描述，不触发盲测解封。"""
    baseline = by_tag[BASE_TAG][base]
    base_drawdown = abs(float(baseline["max_drawdown"]))
    if abs(base_drawdown - float(limits["mdd_better_than_or_calmar_jump"]["mdd_target"])) > 5e-5 or abs(float(baseline["ann_return"]) - float(limits["ann_return_min"])) > 5e-5:
        raise ValueError(f"任务书引用的基线回撤 {limits['mdd_better_than_or_calmar_jump']['mdd_target']} / 年化 {limits['ann_return_min']} 与入库的 {baseline['max_drawdown']} / {baseline['ann_return']} 对不上")
    out: dict[str, Any] = {"baseline": base, "thresholds": jsonable(limits), "gate_1": gate_1, "sealed": sealed, "candidates": {}, "passed": []}
    out["baseline_facts"] = {key: baseline[key] for key in ("sharpe", "ann_return", "max_drawdown", "calmar", "group_triggers", "group_min_margin_ratio")}
    out["baseline_facts"].update({"sharpe_015": by_tag[STRESS_TAG][base]["sharpe"], "maker_ideal": by_tag[MAKER_TAG][base]["sharpe"]})
    alt = limits["mdd_better_than_or_calmar_jump"]
    for run_id in by_tag[BASE_TAG]:
        if run_id in (base, LEGACY_JOINT):
            continue
        view, stress, maker = by_tag[BASE_TAG][run_id], by_tag[STRESS_TAG][run_id], by_tag[MAKER_TAG][run_id]
        drawdown = abs(float(view["max_drawdown"]))
        calmar_gain = None if ec._blank(view["calmar"]) else float(view["calmar"]) - float(baseline["calmar"])
        touch = maker["sharpe"] if run_id == MK_RUN else None
        checks = {
            "a_sharpe_and_return": {
                "passed": view["sharpe"] is not None and view["sharpe"] > float(limits["sharpe_008_strictly_above"]) and view["ann_return"] is not None
                and view["ann_return"] >= float(limits["ann_return_min"]), "sharpe_008": view["sharpe"], "ann_return": view["ann_return"],
            },
            "b_drawdown": {
                "passed": drawdown < base_drawdown or (
                    calmar_gain is not None and calmar_gain >= float(alt["alt_calmar_gain_min"]) and drawdown <= float(alt["alt_mdd_cap"])
                ), "max_drawdown": view["max_drawdown"], "calmar_gain": calmar_gain, "shallower": drawdown < base_drawdown,
            },
            "c_stress_and_maker": {
                "passed": stress["sharpe"] is not None and stress["sharpe"] >= float(limits["sharpe_015_min"]) and touch is not None
                and touch >= float(limits["touch_maker_sharpe_min"]),
                "sharpe_015": stress["sharpe"], "touch_maker_sharpe": touch, "ideal_maker_sharpe": None if run_id == MK_RUN else maker["sharpe"],
            },
            "d_margin_and_triggers": {
                "passed": all(value is not None and float(value) >= float(limits["min_margin_ratio_floor"]) for value in view["group_min_margin_ratio"].values())
                and all(float(value) <= float(limits["max_deleverage_triggers"]) for value in view["group_triggers"].values()),
                "group_min_margin_ratio": view["group_min_margin_ratio"], "group_triggers": view["group_triggers"],
            },
            "e_gate_and_seal": {"passed": gate_1 == "passed" and sealed, "gate_1": gate_1, "sealed": sealed},
        }
        failed = [key for key in checks if not checks[key]["passed"]]
        out["candidates"][run_id] = {"checks": checks, "n_passed": len(checks) - len(failed), "passed": not failed, "failed": failed}
        if not failed:
            out["passed"].append(run_id)
    return out


def joint_leg_facts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一场联合运行的逐腿归因：四支柱净损益的跨组分布之外，另带扩展腿的独立事实（净损益 / 归因夏普 / 年化换手 / 最高盯市杠杆）与腿间相关矩阵。"""
    units = [str(unit) for unit in summary["units"]]
    detail = summary.get("ai_legs_detail") or {}
    extras = {}
    for name, block in (summary.get("extra_ai_legs") or {}).items():
        facts: dict[str, Any] = {}
        for key in ("net_pnl", "sharpe", "annual_one_way_turnover", "max_mtm_leverage"):
            picked = [float(value) for unit in units for value in (((block["units"].get(unit) or {}).get(BASE_TAG) or {}).get(key),) if value is not None]
            facts[key] = float(np.median(picked)) if picked else None
        extras[name] = {"budget": block.get("budget"), "budget_values": block.get("budget_values"), "source": block.get("source"),
                        "regime": (block.get("regime") or {}).get("mode"), "identity_error": block.get("identity_error"), **facts}
    return {
        "extras": extras, "legs": detail.get("legs") or {}, "correlation": detail.get("pairwise_correlation") or {},
        "netting": {tag: {key: (summary.get("netting") or {}).get(tag, {}).get(key) for key in ("netting_fee_rebate", "netting_share_of_fees", "netting_identity_error")}
                    for tag in TAKER_TAGS} if summary.get("netting") else {},
    }



# --------------------------------------------------------------------------------------
# 装配、判决与首页四问
# --------------------------------------------------------------------------------------
def carry_trigger_consistency(landed: Mapping[str, Any], rebuilt: Mapping[str, Any]) -> dict[str, Any]:
    """落盘的 K_CARRY 判定与报告里重算的是否一致：过线结论、Track3_best、阈值与逐候选项的判定逐位相同，数值差 ≤ 1e-12。"""
    checks: dict[str, bool] = {
        "passed": landed.get("passed") == rebuilt["passed"], "track3_best": landed.get("track3_best") == rebuilt["track3_best"],
        "thresholds": landed.get("thresholds") == rebuilt["thresholds"],
    }
    for run_id, block in rebuilt["candidates"].items():
        mine = (landed.get("candidates") or {}).get(run_id) or {}
        checks[f"checks:{run_id}"] = mine.get("checks") == block["checks"]
        for key, value in block["values"].items():
            other = (mine.get("values") or {}).get(key)
            checks[f"value:{run_id}:{key}"] = (other is None and value is None) or (
                other is not None and value is not None and abs(float(other) - float(value)) <= 1e-12
            )
    return {"consistent": all(checks.values()), "checks": checks, "n_checks": len(checks)}


def build_p25_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    boot: Mapping[str, Any] | None = None, scan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十五横向对比（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。缺任何一份、任何一项核对不符即报错；
    条件触发的运行未触发却落了盘、达触发却没有跑齐，都拒绝。``scan``（DSR 的试验池扫描）缺省从本机读取，测试里注入。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    settings = boot_settings(boot)
    matrix = load_matrix(root)
    seals: list[dict[str, Any]] = []

    # Track 1 / Track 2
    ai_data = ai_inputs(root, matrix, seals)
    mid, short = ai_data["tracks"]["mid"], ai_data["tracks"]["short"]

    # Track 3：三段指标与 K_CARRY（落盘的判定与重算的逐项比对）
    carry = carry_inputs(root, seals=seals)
    carry_trigger = k_carry_verdict(carry, matrix=matrix)
    landed_carry = json.loads((root / CARRY_OUT / CARRY_TRIGGER).read_text(encoding="utf-8"))
    carry_consistency = carry_trigger_consistency(landed_carry, carry_trigger)

    # Track 4：条件触发的 Q_v3（未触发却落了盘、达触发却没跑齐，都拒绝）
    passed = {"K_MID": mid["trigger"]["passed"], "K_SHORT": short["trigger"]["passed"], "K_CARRY": carry_trigger["passed"]}
    plan = q3_plan(passed)
    landed_joint = sorted(path.name for path in (root / JOINT_DIR).glob("p25_q3_*") if path.is_dir())
    if landed_joint != sorted(plan):
        raise FileNotFoundError(f"Q_v3 联合运行的落盘与触发判定不符：已落盘 {landed_joint}，触发了的必须跑齐 {sorted(plan)}（未触发严禁补跑）")
    summaries = {run_id: ec._read_summary(root / JOINT_DIR / run_id / "summary.json") for run_id in plan}
    sharpes = {
        run_id: _median([summary["groups"][unit]["levels"][BASE_TAG]["metrics"].get("sharpe") for unit in GROUPS]) for run_id, summary in summaries.items()
        if run_id != MK_RUN
    }
    best_q3 = max(sharpes, key=lambda run_id: (sharpes[run_id], -list(sharpes).index(run_id))) if sharpes else None
    sources = {"midcap_ai": mid["trigger"]["best"]["source_run"], "short_ai": short["trigger"]["best"]["source_run"]}
    legs_of = {run_id: q3_legs(best_q3 if run_id == MK_RUN else run_id, passed) for run_id in plan}
    carry_of = {run_id: (carry_trigger["track3_best"] if passed["K_CARRY"] and run_id in ("p25_q3_carry_v2", FULL_RUN, MK_RUN) else None) for run_id in plan}
    expected24 = c24.joint_expectations(yaml.safe_load((root / c24.MATRIX_PATH).read_text(encoding="utf-8")))
    baseline = {run_id: ec._read_summary(root / JOINT_DIR / run_id / "summary.json") for run_id in (BASELINE_JOINT, LEGACY_JOINT)}
    baseline_checks = {run_id: c24.check_joint_run(root, run_id, expected24[run_id], summary, seals) for run_id, summary in baseline.items()}
    joint_checks = {
        run_id: check_joint_run25(root, run_id, summary, legs_of[run_id], seals, carry=carry_of[run_id], sources=sources) for run_id, summary in summaries.items()
    }
    joint_summaries = {**summaries, **baseline}
    by_tag = {tag: {run_id: c24.joint_view(summary, tag) for run_id, summary in joint_summaries.items()} for tag in JOINT_TAGS}
    facts = {run_id: joint_leg_facts(summary) for run_id, summary in joint_summaries.items()}
    contrasts = {f"{run_id} − {BASELINE_JOINT}": {run_id: 1.0, BASELINE_JOINT: -1.0} for run_id in plan}
    bootstrap = c24.joint_contrast_set(by_tag, contrasts, settings)
    matrix_boot = matrix["promotion_gates_q_v3_dev_only"].get("bootstrap") or {}
    if (int(matrix_boot.get("block_days", 0)), int(matrix_boot.get("resamples", 0)), int(matrix_boot.get("seed", 0))) != (
        settings["block_days"], settings["n_boot"], settings["seed"]
    ) or abs(float(matrix_boot.get("ci_level", 0.0)) - settings["confidence"]) > 1e-12:
        raise ValueError(f"矩阵登记的 Bootstrap 设置 {matrix_boot} 与报告用的 {settings} 不同")

    # 封存核验：每一份进入报告的输入都留有核验记录（训练场 5 + 零重训格 + REGIME_D / 正式参照 / 新基线 3 + Carry 3 + 联合运行 + 基线与旧锚点 2）
    expected_inputs = len(AI_RUNS) + len(mid["cells"]) + len(short["cells"]) + 3 + len(CARRY_RUNS) + len(plan) + 2
    seal = c22.seal_verdict(seals, expected_inputs)
    promotion = q_v3_promotion(by_tag, limits=matrix["promotion_gates_q_v3_dev_only"]["criteria"], gate_1=gate_1, sealed=seal["sealed"])

    # 第七项观察：最新 DSR 试验池（只计本阶段及更早入库的运行）
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    gate7 = c21.gate7_facts(scan_data, pool, {code: code for code in AI_RUNS})
    checks = {
        "runs": ai_data["run_checks"], "cells": ai_data["cell_checks"], "regime_d": ai_data["regime_check"], "registered": ai_data["registered_check"],
        "replay": ai_data["replay_check"], "joint_baseline": baseline_checks, "joint": joint_checks,
        "triggers": {"mid": mid["landed_trigger"], "short": short["landed_trigger"], "carry": carry_consistency},
        "identity_max": max(block["identity"] for block in (*ai_data["run_checks"].values(), *ai_data["cell_checks"].values())),
        "netting_identity_max": max((block["netting_identity"] or 0.0) for block in (*baseline_checks.values(), *joint_checks.values())),
        "n_verified_series": sum(block["n_verified"] for block in (*ai_data["run_checks"].values(), *ai_data["cell_checks"].values()))
        + sum(block["n_verified"] for block in (*baseline_checks.values(), *joint_checks.values())),
    }
    # 流动性参与度硬帽会不会起作用：由登记常数与币池预检的 ADV 分位推出（汇总里没有它的计数，这一条不是量出来的）
    mid_flat = c20._snapshot_flat(root, next(run_id for run_id, spec in AI_RUNS.items() if spec["track"] == "mid"))
    adv_audit = json.loads((root / MIDCAP_AUDIT).read_text(encoding="utf-8"))
    participation, reference = float(mid_flat["trading.max_adv_participation"]), float(mid_flat["trading.reference_capital_usd"])
    min_adv, single_cap = float(mid_flat["universe.min_adv_usd"]), float(mid_flat["trading.max_single_weight"])
    floor_cap, p10_cap = participation * min_adv / reference, participation * float(adv_audit["adv"]["p10"]) / reference
    adv_caveat = (
        f"流动性参与度硬帽只压缩新开 / 加仓的单币上限、不拦截退出；上限 = {participation:g} × 30 日 ADV / {reference:,.0f} USDT，入池门槛"
        f"（30 日 ADV ≥ {min_adv / 1e4:,.0f} 万）下最低也是 {floor_cap:.2f}，{'高于' if floor_cap > single_cap else '不高于'}单币权重上限 {single_cap:g}"
        f"（入池币 30 日 ADV 的 P10 {float(adv_audit['adv']['p10']) / 1e4:,.0f} 万 → {p10_cap:.2f}），"
        + (
            "所以按登记常数它压低不了任何一个入池币的权重；汇总里没有它的计数，这一条是由常数推出的、不是量出来的。"
            if floor_cap > single_cap else "所以在 ADV 最低的那部分入池币上它会先于单币上限生效；汇总里没有它的计数。"
        )
    )

    table_codes = (*mid["runs"], *mid["cells"], *short["runs"], *short["cells"])
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"],
        "window": {"ai": c24.AI_WINDOW, "joint": {"start": JOINT_CALENDAR[0], "end": JOINT_CALENDAR[-1], "n_days": JOINT_DAYS}, "recent": RECENT},
        "boot": settings, "identity_tol": IDENTITY_TOL, "netting_tol": c24.NETTING_TOL, "neff_baseline": NEFF_BASELINE,
        "track1": {**mid, "gate": "K_MID", "best_label": ce.P25_BEST_LABEL["mid"]},
        "track2": {**short, "gate": "K_SHORT", "best_label": ce.P25_BEST_LABEL["short"]},
        "track3": {"segments": carry, "trigger": carry_trigger, "landed_trigger": carry_consistency, "runs": list(CARRY_RUNS), "out_dir": CARRY_OUT},
        "track4": {
            "runs": {run_id: joint_checks[run_id] | {"legs": [list(item) for item in legs_of[run_id]], "best_q3": best_q3} for run_id in plan}, "baseline": BASELINE_JOINT,
            "legacy": LEGACY_JOINT, "baseline_checks": baseline_checks, "plan": plan, "best_q3": best_q3, "passed": dict(passed),
            "contrasts": contrasts, "bootstrap": bootstrap, "promotion": promotion,
            "views": {tag: {run_id: view for run_id, view in by_tag[tag].items()} for tag in JOINT_TAGS}, "facts": facts,
        },
        "kpi": {code: c20._kpi(ai_data["views"][code]) for code in (*table_codes, REGIME_D, REGISTERED, NEW_BASELINE)},
        "table_codes": {"mid": list(mid["runs"]) + list(mid["cells"]), "short": list(short["runs"]) + list(short["cells"])},
        "references": {code: c20._kpi(ai_data["views"][code]) for code in (REGIME_D, REGISTERED, NEW_BASELINE)},
        "gate7": {"threshold": float(dsr.DSR_PASS), "pool": {key: pool[key] for key in c21.POOL_KEYS} | {"n_days": pool["window"]["n_days"]},
                  # 对照口径：试验池里去掉本阶段的训练场之后的样子（N_eff 的变化全部发生在加入它们之后）
                  "pool_without_p25": {
                      key: value for key, value in dsr.trial_pool_summary({
                          "included": [run for run in scan_data["included"] if run["run_id"] not in AI_RUNS], "skipped": scan_data["skipped"],
                      }).items() if key in ("n_runs", "n_raw", "n_eff")
                  },
                  "n_passed": sum(gate7[code]["passed"] for code in gate7), "n_all_groups_passed": sum(gate7[code]["all_groups_passed"] for code in gate7), "by_code": gate7},
        "checks": checks, "seal_check": seal, "caveats": [*P25_CAVEATS, adv_caveat],
    }
    data["decisions"] = p25_decisions(data)
    data["answers"] = p25_answers(data)
    return {"markdown": render_p25_markdown(data), "data": jsonable(data)}


def p25_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """全部由报告的 data 机械得出（不手打）：三个门槛的过线结论与最佳者、Q_v3 的落盘与晋级、N_eff。"""
    mid, short, carry, joint = data["track1"], data["track2"], data["track3"], data["track4"]
    pool = data["gate7"]["pool"]
    return {
        "triggers": {
            "K_MID": {"passed": mid["trigger"]["passed"], "best": mid["trigger"]["best"]["cell"], "source_run": mid["trigger"]["best"]["source_run"]},
            "K_SHORT": {"passed": short["trigger"]["passed"], "best": short["trigger"]["best"]["cell"], "source_run": short["trigger"]["best"]["source_run"]},
            "K_CARRY": {"passed": carry["trigger"]["passed"], "best": carry["trigger"]["track3_best"]},
        },
        "triggers_consistent": {key: data["checks"]["triggers"][key]["consistent"] for key in ("mid", "short", "carry")},
        "q3_runs": list(joint["plan"]), "q3_best": joint["best_q3"],
        "q_v3_promotion": {"baseline": joint["promotion"]["baseline"], "passed": list(joint["promotion"]["passed"]),
                           "by_run": {run_id: block["n_passed"] for run_id, block in joint["promotion"]["candidates"].items()}},
        "neff": {"n_eff": pool["n_eff"], "n_raw": pool["n_raw"], "n_runs": pool["n_runs"], "baseline": data["neff_baseline"], "broken": pool["n_eff"] > data["neff_baseline"]},
        "nominations": [],
    }


QUESTIONS: tuple[tuple[str, str], ...] = (
    ("q1", "Q1（Track 1 · 新截面赛道）：与 Top-20 零重叠的 Rank 21–55 中市值 AI 能否跑出独立超额收益且 |ρ| ≤ 0.50？能否把 N_eff 推破 2.78？"),
    ("q2", "Q2（Track 2 · 新时间尺度）：Top-20 的 8H / 4H 短周期 AI 能否扛住换手成本并与 24H REGIME_D 保持 |ρ| ≤ 0.55？"),
    ("q3", "Q3（Track 3 · Carry 扩容）：广度扩容与成本覆盖门槛在 2021–2023 与 2023–2026 两个周期是否双双增效、不破回撤上限？"),
    ("q4", "Q4（Track 4 · Q_v3）：过线支柱接入 Q_v2 后能否相对 p24_q_regd_10_net 做到收益上升且最大回撤下降？"),
)


TIER_TEXT = {"0.0800%": "0.08%", "0.1000%": "0.10%", "0.1500%": "0.15%"}  # 触发判定 values 的键后缀（008 / 010 / 015）→ 档位文字
TAG_OF = {"010": "0.1000%", "008": "0.0800%", "015": "0.1500%"}


def _tier(tag: str) -> str:
    return TIER_TEXT[TAG_OF[tag]]


def _lim(value: Any) -> str:
    return "—" if ec._blank(value) else f"{float(value):g}"


def _gate_text(track: Mapping[str, Any], gate: str, tag: str) -> str:
    """K_MID / K_SHORT 最佳者的五条取值（首页 Q1 / Q2 共用；全部由 trigger 的 values / thresholds 插值）。"""
    value, limit = track["trigger"]["values"], track["trigger"]["thresholds"]
    return (
        f"`{track['trigger']['best']['cell']}`（来源 `{track['trigger']['best']['source_run']}`）的 {_tier(tag)} 档跨组中位净夏普 {_n(value[f'median_sharpe_{tag}'])}"
        f"（门槛 {_lim(limit[f'min_sharpe_{tag}'])}）、0.15% 档 {_n(value['median_sharpe_015'])}（≥ {_lim(limit['min_sharpe_015'])}）、近 10 折 {_tier(tag)} 档 "
        f"{_n(value[f'recent10_sharpe_{tag}'])}（≥ {_lim(limit[f'min_recent10_sharpe_{tag}'])}）、{_tier(tag)} 档年化单边换手 {_n(value['ann_turnover'], 1)}×"
        f"（≤ {_lim(limit['max_ann_turnover'])}）、"
        + (
            f"1,000 U / 5 U 相对连续数量回撤 {_n(value['k1000_u5_drop'])}（≤ {_lim(limit['max_k1000_u5_drop'])}；回撤 = 连续数量 − 受限格，负值即受限格更高）、"
            if gate == "K_MID" else ""
        )
        + f"与 REGIME_D 的 |ρ| {_n(value['abs_corr_vs_regime_d'])}（≤ {_lim(limit['max_abs_corr_vs_regime_d'])}）→ {gate} {'过线' if track['trigger']['passed'] else '不过线'}"
        + (
            f"（{len(track['candidates'])} 个候选；最佳者 0.10% 对 0.10% 的 |ρ| {_n(value.get('abs_corr_vs_regime_d_primary'))}）"
            if gate == "K_MID" else f"（{len(track['candidates'])} 个候选）"
        )
    )


def p25_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问的回答（全部由 ``data`` 插值；不手打数字、不加粗结论）。"""
    mid, short, carry, joint, decisions = data["track1"], data["track2"], data["track3"], data["track4"], data["decisions"]
    pool, promotion = data["gate7"]["pool"], joint["promotion"]
    base = carry["segments"]["runs"][carry["trigger"]["base"]]
    parts = []
    for run_id, block in carry["trigger"]["candidates"].items():
        value = block["values"]
        verdict = "过线" if block["passed"] else "不过线：" + "；".join(carry_failure_labels(block, carry["trigger"]["thresholds"]))
        parts.append(
            f"`{run_id}` 早期段累计净收益 {_pct(value['early_cum_ret'], signed=True)} 对基准 {_pct(value['base_early_cum_ret'], signed=True)}、"
            f"近期段 {_pct(value['recent_cum_ret'], signed=True)} 对 {_pct(value['base_recent_cum_ret'], signed=True)}、5 年全期提升 "
            f"{_pct(value['full_cum_ret_gain'], signed=True)}、5 年日线最大回撤 {_pct(value['full_max_drawdown'])}、5 年净夏普 {_n(value['full_sharpe'])}、"
            f"最低保证金率 {_pct(value['min_margin_ratio'])}（{verdict}）"
        )
    if mid["trigger"]["passed"]:
        mid_tail = "K_MID 过线：条件 GPU 训练 `p25_mid_mlp_28`、两场融合与联合运行 `p25_q3_midcap` 按登记执行。"
    else:
        mid_tail = "K_MID 不过线：条件 GPU 训练 `p25_mid_mlp_28`、两场融合与联合运行 `p25_q3_midcap` 都不跑。"
    if short["trigger"]["passed"]:
        short_tail = "K_SHORT 过线：联合运行 `p25_q3_short` 按登记执行；"
    else:
        short_tail = "K_SHORT 不过线：联合运行 `p25_q3_short` 不跑；"
    if joint["plan"]:
        head = f"Q_v3 落盘 {len(joint['plan'])} 场："
        contrasts = []
        for run_id in joint["plan"]:
            block = joint["bootstrap"][f"{run_id} − {joint['baseline']}"][BASE_TAG]["sharpe"]
            reading = "区间不含 0" if block["excludes_zero"] else "证据不足（区间跨 0）"
            contrasts.append(f"`{run_id}` 对 `{joint['baseline']}` 的 0.08% 档净夏普差 {_ci(block)}（{reading}）")
        tail = (
            f"。五条晋级门禁（相对 `{joint['baseline']}`）五项全过的：{', '.join(f'`{run_id}`' for run_id in promotion['passed']) or '没有'}；"
            + "；".join(f"`{run_id}` {block['n_passed']} / 5" for run_id, block in promotion["candidates"].items())
            + f"（触价 Maker 档只在 `{MK_RUN}` 上核验）。"
        )
        q4 = head + "；".join(contrasts) + tail
    else:
        q4 = "Q_v3 落盘 0 场：三个独立门槛都不过线，按规格书不拼凑 Q_v3，没有候选、不做晋级判定。"
    return {
        "q1": (
            _gate_text(mid, "K_MID", "010") + f"。DSR 试验池（{pool['n_runs']} 场）：n_raw {pool['n_raw']}、N_eff {float(pool['n_eff']):.4f} 对基线 "
            f"{data['neff_baseline']:.2f} → {'推破' if decisions['neff']['broken'] else '没有推破'}（只说明试验池更分散，不构成任何一条策略有效的证据）。" + mid_tail
        ),
        "q2": (
            _gate_text(short, "K_SHORT", "008") + "。" + short_tail
            + "6 相位表在 8H 决策下只重放 {0, 8, 16} 三个单相位，其余如实标注 not_applicable。"
        ),
        "q3": "；".join(parts) + f"。K_CARRY {'过线，Track3_best = ' + str(carry['trigger']['track3_best']) if carry['trigger']['passed'] else '不过线'}"
        + f"（基准 `{carry['trigger']['base']}`：早期 {_pct(base['segments']['early_era']['base']['total_return'], signed=True)}、"
        f"近期 {_pct(base['segments']['recent_era']['base']['total_return'], signed=True)}、5 年回撤 {_pct(base['segments']['full_5y']['base']['max_drawdown'])}、"
        f"最低保证金率 {_pct(base['segments']['full_5y']['base']['min_margin_ratio'])}）。",
        "q4": q4,
    }


def _n(value: Any, digits: int = 3) -> str:
    return _num(value, digits)


def _sci(value: Any) -> str:
    return "—" if ec._blank(value) else f"{float(value):.2e}"


def _trigger_rows(track: Mapping[str, Any], gate: str) -> list[list[str]]:
    """K_MID / K_SHORT 的五条逐项表（全部由 trigger 的 values / checks / thresholds 插值）。"""
    value, check, limit = track["trigger"]["values"], track["trigger"]["checks"], track["trigger"]["thresholds"]
    tag = "010" if gate == "K_MID" else "008"
    rows = [
        [f"① {_tier(tag)} 档跨组中位净夏普", _n(value[f"median_sharpe_{tag}"]), f"≥ {_lim(limit[f'min_sharpe_{tag}'])}", _yes(check[f"median_sharpe_{tag}"])],
        ["② 0.15% 档跨组中位净夏普", _n(value["median_sharpe_015"]), f"≥ {_lim(limit['min_sharpe_015'])}", _yes(check["median_sharpe_015"])],
        [f"③ 近 10 折 {_tier(tag)} 档净夏普", _n(value[f"recent10_sharpe_{tag}"]), f"≥ {_lim(limit[f'min_recent10_sharpe_{tag}'])}", _yes(check[f"recent10_sharpe_{tag}"])],
    ]
    if gate == "K_MID":
        rows.append([
            f"④ {_tier(tag)} 档年化单边换手 ≤ 上限 且 1,000 U / 5 U 回撤 ≤ 0.10（回撤 = 连续数量 − 受限格）", f"{_n(value['ann_turnover'], 1)}× / 回撤 {_n(value['k1000_u5_drop'])}",
            f"≤ {_lim(limit['max_ann_turnover'])}× / ≤ {_lim(limit['max_k1000_u5_drop'])}", _yes(check["turnover_and_k1000_u5"]),
        ])
    else:
        rows.append([f"④ {_tier(tag)} 档年化单边换手", _n(value["ann_turnover"], 1), f"≤ {_lim(limit['max_ann_turnover'])}×", _yes(check["ann_turnover"])])
    rows.append(["⑤ 与 Top-20 REGIME_D 的日收益相关性（ρ 的绝对值；两侧同取 0.08% 档）", _n(value["abs_corr_vs_regime_d"]), f"≤ {_lim(limit['max_abs_corr_vs_regime_d'])}", _yes(check["abs_corr_vs_regime_d"])])
    return rows


def _corr(block: Mapping[str, Any] | None) -> str:
    return "—" if not block else _num(block["abs_median"])


def _candidate_rows(track: Mapping[str, Any], *, with_010: bool) -> list[list[str]]:
    rows = []
    for code, block in track["candidates"].items():
        fact = track["facts"][code]
        rows.append([
            f"`{code}`", fact["label"], f"`{block['source_run']}`", block["path"], block["mode"], _n(block["median_sharpe"]), _n(block["seed_range"]),
            _n(block["ann_turnover"], 1), _corr(fact["corr_008"]), *([_corr(fact["corr_010"])] if with_010 else []),
        ])
    return rows


def _kpi_rows(track: Mapping[str, Any], *, with_010: bool) -> list[list[str]]:
    rows = []
    for fact in track["facts"].values():
        kpi = fact["kpi"]
        rows.append([
            f"`{kpi['run_id']}`", fact["label"], _n(fact["sharpe_008"]), *([_n(fact["sharpe_010"])] if with_010 else []), _n(fact["sharpe_015"]),
            _n(kpi["recent_sharpe"]), _n(kpi["spread"]), _n(kpi["turnover"], 1), _n(kpi["net"]), _pct(kpi["max_drawdown"]), _corr(fact["corr_008"]),
            *([_corr(fact["corr_010"])] if with_010 else []),
        ])
    return rows


def _kpi_header(track: Mapping[str, Any], *, with_010: bool) -> tuple[str, ...]:
    """近期 / 极差 / 换手 / 净盈亏 / 回撤都取该轨的主计分档（中市值 0.10%，短周期 0.08%），表头写明档位。"""
    tier = TIER_TEXT[track["primary_tag"]]
    return (
        "对象", "说明", "0.08% 净夏普", *(("0.10% 净夏普",) if with_010 else ()), "0.15% 净夏普", f"近 10 折净夏普（{tier}）", f"种子组极差（{tier}）",
        f"年化单边换手（{tier}）", f"净盈亏（{tier}，初始净值单位）", f"日线最大回撤（{tier}）", "ρ 绝对值对 REGIME_D（0.08%）", *(("ρ 绝对值对 REGIME_D（0.10%）",) if with_010 else ()),
    )


def _joint_rows(data: Mapping[str, Any]) -> list[list[str]]:
    joint = data["track4"]
    rows = []
    for run_id in (joint["baseline"], joint["legacy"], *joint["plan"]):
        base, stress, maker = joint["views"][BASE_TAG][run_id], joint["views"][STRESS_TAG][run_id], joint["views"][MAKER_TAG][run_id]
        margin = [value for value in base["group_min_margin_ratio"].values() if value is not None]
        sharpes = [value for value in base["group_sharpes"].values() if value is not None]
        rows.append([
            f"`{run_id}`", "基线 Q_v2" if run_id == joint["baseline"] else "旧锚点" if run_id == joint["legacy"] else "Q_v3",
            f"{_n(base['sharpe'])} [{_n(min(sharpes))}, {_n(max(sharpes))}]" if sharpes else "—", _pct(base["ann_return"], signed=True),
            _pct(base["max_drawdown"]), _n(base["calmar"]), _n(stress["sharpe"]), f"{_n(maker['sharpe'])}（{'触价' if run_id == MK_RUN else '理想'}）",
            _pct(min(margin)) if margin else "—", _int(max(float(value) for value in base["group_triggers"].values())),
        ])
    return rows


def _leg_rows(data: Mapping[str, Any], run_id: str) -> list[list[str]]:
    view, fact = data["track4"]["views"][BASE_TAG][run_id], data["track4"]["facts"][run_id]
    rows = [[label, _n(view["pillars"][key]), "—", "—", "—", "—"] for key, label in c24.PILLARS]
    for name, block in fact["extras"].items():
        rows.append([
            f"扩展腿 {name}（{block.get('budget')}）", _n(block["net_pnl"]), _n(block["sharpe"]), _n(block["annual_one_way_turnover"], 1),
            _n(block["max_mtm_leverage"]), block.get("regime") or "—",
        ])
    return rows


def _ci(block: Mapping[str, Any] | None) -> str:
    if not block or ec._blank(block.get("ci_low")) or ec._blank(block.get("ci_high")):
        return "—"
    return f"{_n(block['point'], 3)} [{_n(block['ci_low'], 3)}, {_n(block['ci_high'], 3)}]"


def _promotion_rows(promotion: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for run_id, block in promotion["candidates"].items():
        checks = block["checks"]
        a, b, c, d = checks["a_sharpe_and_return"], checks["b_drawdown"], checks["c_stress_and_maker"], checks["d_margin_and_triggers"]
        rows.append([
            f"`{run_id}`", f"{_n(a['sharpe_008'])} / {_pct(a['ann_return'], signed=True)}（{_yes(a['passed'])}）",
            f"{_pct(b['max_drawdown'])} / 卡玛差 {_num(b['calmar_gain'], 3, signed=True)}（{_yes(b['passed'])}）",
            f"{_n(c['sharpe_015'])} / 触价 {_n(c['touch_maker_sharpe'])}（{_yes(c['passed'])}）",
            f"{_pct(min(v for v in d['group_min_margin_ratio'].values() if v is not None)) if any(v is not None for v in d['group_min_margin_ratio'].values()) else '—'} / "
            f"触发 {_int(max(float(v) for v in d['group_triggers'].values()))}（{_yes(d['passed'])}）",
            f"{_yes(checks['e_gate_and_seal']['passed'])}", f"{block['n_passed']} / 5" + ("" if block["passed"] else "（" + "、".join(block["failed"]) + "）"),
        ])
    return rows


def render_p25_markdown(data: Mapping[str, Any]) -> str:
    """横向对比报告（全部由 ``data`` 插值；不手打数字）。"""
    mid, short, carry, joint = data["track1"], data["track2"], data["track3"], data["track4"]
    decisions, seal, pool = data["decisions"], data["seal_check"], data["gate7"]["pool"]
    without = data["gate7"]["pool_without_p25"]
    promotion = joint["promotion"]
    lines = [
        f"# {STAGE}", "",
        f"- 生成：{data['created_at']}；Gate 1：{ec.GATE_1_LABELS[data['gate_1']]}（{data['gate_1_note'] or '无依据原文'}）；封存核验："
        f"{'通过' if data['sealed'] else '未通过'}（{seal['checked_inputs']} / {seal['expected_inputs']} 份输入、{seal['n_series']:,} 条日收益序列，最晚末日 {seal['max_end']}）",
        f"- 窗口：独立 AI 线 21 折开发验证窗 {data['window']['ai']['start']} ~ {data['window']['ai']['end']}（1,918 天）；联合账户纯开发窗 "
        f"{data['window']['joint']['start']} ~ {data['window']['joint']['end']}（{data['window']['joint']['n_days']} 天）；封存盲测集与实盘前瞻封存区一个字节都没有读",
        f"- 配对 Bootstrap（{'零运行，本轮没有做任何重采样；设置照登记' if not joint['bootstrap'] else '点估计 [90% 区间]'}）：{data['boot']['block_days']} 天循环区块 × "
        f"{data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']} × {data['boot']['confidence']:.0%} 区间；"
        f"账务恒等式误差上限 {data['identity_tol']:.0e}（实测最大 {_sci(data['checks']['identity_max'])}）、轧差恒等式上限 {data['netting_tol']:.0e}"
        f"（实测最大 {_sci(data['checks']['netting_identity_max'])}）；逐档重算指标 {data['checks']['n_verified_series']} 条序列",
        "",
        "## 首页四问", "",
    ]
    for key, label in QUESTIONS:
        lines += [f"- **{label}**", f"  {data['answers'][key]}", ""]
    lines += ["## 三个独立门槛", ""]
    lines += _table(("门槛", "最佳者", "过线", "落盘判定与重算一致"), [
        [
            gate, f"`{decisions['triggers'][gate]['best']}`" if decisions["triggers"][gate]["best"] is not None else "—（没有候选五条全过）",
            _yes(decisions["triggers"][gate]["passed"]), _yes(decisions["triggers_consistent"][key]),
        ]
        for gate, key in (("K_MID", "mid"), ("K_SHORT", "short"), ("K_CARRY", "carry"))
    ], left=2)
    lines += ["", f"Q_v3 落盘 {len(joint['plan'])} 场：" + ("、".join(f"`{run_id}`" for run_id in joint["plan"]) or "零运行（三个门槛都不过线，不拼凑 Q_v3）") + "。", ""]

    lines += ["## Track 1 · 中市值 Rank 21–55 永续 AI（主计分档 0.10%）", "", "全部候选（跨集成组中位数）：", ""]
    lines += _table(_kpi_header(mid, with_010=True), _kpi_rows(mid, with_010=True), left=2)
    refs = data["references"]
    lines += ["", f"对照行（Top-20 24H，同一 21 折窗，只作量级参照）：`{REGIME_D}` 0.08% 净夏普 {_n(refs[REGIME_D]['sharpe'])}、`{REGISTERED}` "
              f"{_n(refs[REGISTERED]['sharpe'])}、`{NEW_BASELINE}` {_n(refs[NEW_BASELINE]['sharpe'])}。", ""]
    lines += _table(
        ("对象", "说明", "预测来源", "路径", "Regime", "0.10% 净夏普", "种子组极差", "年化换手", "ρ 绝对值 0.08%", "ρ 绝对值 0.10%"),
        _candidate_rows(mid, with_010=True), left=2,
    )
    lines += ["", f"### {mid['gate']}（{mid['best_label']} = `{mid['trigger']['best']['cell']}`）", ""]
    lines += _table(("判据", "取值", "门槛", "判定"), _trigger_rows(mid, "K_MID"), left=1)
    lines += ["", "1,000 U 离散成交格（只重放主计分档 0.10%；回撤 = 连续数量格的跨组中位净夏普 − 受限格的；拒单名义占比取跨组中位数）：", ""]
    lines += _table(("受限格", "初始权益", "最小名义", "0.10% 净夏普", "相对连续数量回撤", "种子组极差", "请求订单笔数", "拒单笔数", "拒单名义占比"), [
        [
            f"`{code}`", _int(fact["capital"]), _int(data["checks"]["cells"][code]["min_notional"]), _n(fact["sharpe_primary"]),
            _n(mid["trigger"]["values"]["k1000_u5_drop"] if code.endswith("u5") else mid["trigger"]["values"]["k1000_u10_drop"]), _n(fact["kpi"]["spread"]),
            _int(data["checks"]["cells"][code]["orders"]["requested"]), _int(data["checks"]["cells"][code]["orders"]["rejected"]),
            _pct(data["checks"]["cells"][code]["orders"]["rejected_share_median"]),
        ]
        for code, fact in mid["k1000"].items()
    ])
    watch_rows = []
    for code in mid["k1000"]:
        watch = data["checks"]["cells"][code]["watch"] or {}
        if not watch:
            continue
        groups = list(watch)
        caps = (watch[groups[0]]["net_cap"], watch[groups[0]]["gross_cap"])
        watch_rows.append([
            f"`{code}`", " / ".join(_int(watch[g]["hours"]) for g in groups), " / ".join(_int(watch[g]["hours_net"]) for g in groups),
            " / ".join(_int(watch[g]["no_new_fill"]) for g in groups),
            " / ".join(_int(watch[g]["longest_hours"]) for g in groups), " / ".join(_num(watch[g]["max_abs_net"]) for g in groups),
            " / ".join(_num(watch[g]["max_gross"]) for g in groups), f"{_num(caps[0])} / {_num(caps[1])}",
            " / ".join(_yes(watch[g]["complete"]) for g in groups),
        ])
    if watch_rows:
        lines += [
            "", "全账户事后敞口观测（`trading.execution_watch`，只观测、不补成交；逐集成组 g1 / g2 / g3）：结算之后账户仍超限的小时数里绝大多数没有任何新成交——"
            "价格漂移把旧仓推到限外，而成交之后的复核只看新开成交（阶段二十二-FIX 勘误 01 的同一现象）。", "",
        ]
        lines += _table(
            ("受限格", "结算后仍超限的小时数", "其中净敞口超限", "其中没有新成交的小时数", "最长连续超限（小时）", "最大净敞口", "最大总敞口", "净 / 总敞口上限", "观测完整"),
            watch_rows, left=1,
        )
    drops = [mid["trigger"]["values"]["k1000_u5_drop" if code.endswith("u5") else "k1000_u10_drop"] for code in mid["k1000"]]
    if drops and all(value <= 0 for value in drops):
        shares = "、".join(
            f"`{code}` {data['checks']['cells'][code]['orders']['rejected']:,} / {data['checks']['cells'][code]['orders']['requested']:,}"
            f"（{_pct(data['checks']['cells'][code]['orders']['rejected_share_median'])}）" for code in mid["k1000"]
        )
        lines += [
            "", "受限格的净夏普都不低于同规则连续数量格（回撤 ≤ 0）：离散成交下被最小名义 / 数量步长挡掉的请求订单（笔数 / 请求笔数，名义占比取跨组中位数）"
            + shares + "，账本与连续数量格不是同一组成交；第四条的「回撤 ≤ 0.10」按定义通过。",
        ]
    if mid["trigger"]["passed"]:
        lines += ["", "K_MID 过线：条件 GPU 训练 `p25_mid_mlp_28` 与两场融合（`Track1_best` 在三者里重选）见登记追加记录与配置索引。"]
    lines += ["", "## Track 2 · Top-20 短周期 AI（8H / 4H；主计分档 0.08%）", "", "全部候选（跨集成组中位数；成本门槛锁死 entry 0.0020 / exit 0.0004 / 死区 0.03）：", ""]
    lines += _table(_kpi_header(short, with_010=False), _kpi_rows(short, with_010=False), left=2)
    lines += [""]
    lines += _table(("对象", "说明", "预测来源", "路径", "Regime", "0.08% 净夏普", "种子组极差", "年化换手", "ρ 绝对值 0.08%"), _candidate_rows(short, with_010=False), left=2)
    lines += ["", f"### {short['gate']}（{short['best_label']} = `{short['trigger']['best']['cell']}`）", ""]
    lines += _table(("判据", "取值", "门槛", "判定"), _trigger_rows(short, "K_SHORT"), left=1)
    notes = {run_id: data["checks"]["runs"][run_id]["phase_sensitivity"] for run_id in short["runs"]}
    lines += ["", "相位表：" + "；".join(
        f"`{run_id}` 适用 {note['applicable_hours']}、{note['note']}（被跳过 {note['not_applicable_hours']}）" if note else f"`{run_id}` 六个相位全部适用"
        for run_id, note in notes.items()
    ) + "。", ""]

    lines += ["", "## Track 1 / Track 2 的防空仓清单（本机账本；训练场取 0.08% 档、格取各自的主计分档；跨集成组中位数，明细不在本机时记 —）", ""]
    rows = []
    for track in (mid, short):
        for code in (*track["runs"], *track["cells"]):
            local = track["facts"][code]["local"]
            rows.append(
                [f"`{code}`", "—", "—", "—", "—"] if local is None
                else [f"`{code}`", _pct(local["avg_gross_exposure"]), _pct(local["holding_share"]), _num(local["longest_flat_stretch_days"], 1), _int(local["n_fills"])]
            )
    lines += _table(("对象", "平均总敞口（占权益）", "持仓小时占比", "最长连续空仓（天）", "成交笔数"), rows, left=1)
    exposed = {code: short["facts"][code]["local"] for code in short["runs"]}
    if all(exposed.values()):
        lines += [
            "", "短周期三场训练场的平均总敞口 " + " / ".join(_pct(exposed[code]["avg_gross_exposure"]) for code in short["runs"]) + "、持仓小时占比 "
            + " / ".join(_pct(exposed[code]["holding_share"]) for code in short["runs"]) + "、最长连续空仓 "
            + " / ".join(_num(exposed[code]["longest_flat_stretch_days"], 1) for code in short["runs"]) + " 天：锁死的开仓门槛下 AI 腿大部分时间空仓，"
            "Track 2 的低换手是低持仓的结果。",
            "",
        ]
    lines += ["## Track 3 · Carry 扩容跨 5 年双时代验真", ""]
    carry_lines = render_carry_markdown(carry["segments"], carry["trigger"], labelled=True)[1:]  # 首行是独立文件的标题，这里由上一行的小节标题承担
    while carry_lines and not carry_lines[0]:
        carry_lines = carry_lines[1:]
    lines += carry_lines

    lines += ["## Track 4 · 多支柱联合统一账户 Q_v3（纯开发窗 913 天）", "", "主表（跨集成组中位数；保证金率取各集成组的最小值、降杠杆触发取最大值）：", ""]
    lines += _table(("运行", "类别", "0.08% 净夏普 [min, max]", "年化收益", "日线最大回撤", "卡玛", "0.15% 净夏普", "Maker 净夏普", "最低保证金率", "降杠杆触发"), _joint_rows(data), left=2)
    for run_id in joint["plan"]:
        fact = joint["facts"][run_id]
        lines += ["", f"### `{run_id}` 的逐腿归因（基准档 0.08%）", ""]
        lines += _table(("腿", "净损益（初始净值单位）", "归因夏普", "年化单边换手", "最高盯市杠杆", "Regime"), _leg_rows(data, run_id), left=1)
        pairs = fact["correlation"].get("pairs") or {}
        if pairs:
            lines += ["", "腿间日收益相关系数（基准档中位单元）：" + "、".join(f"{key.replace('|', ' × ')} {_num(value)}" for key, value in pairs.items()) + "。"]
    lines += ["", f"### 相对 `{joint['baseline']}` 的配对 Bootstrap（点估计 [90% 区间]）", ""]
    rows = []
    for name, block in joint["bootstrap"].items():
        rows.append([
            f"`{name}`", _ci(block[BASE_TAG]["sharpe"]), "区间不含 0" if block[BASE_TAG]["sharpe"]["excludes_zero"] else "证据不足（区间跨 0）",
            _ci(block[BASE_TAG]["total_return"]), _ci(block[STRESS_TAG]["sharpe"]), _ci(block[MAKER_TAG]["sharpe"]),
        ])
    if rows:
        lines += _table(("对照", "Δ净夏普 0.08%", "读法", "Δ累计净收益 0.08%", "Δ净夏普 0.15%", "Δ净夏普 Maker"), rows, left=1)
    else:
        lines.append("（零运行，没有对照。）")
    lines += ["", f"### Q_v3 晋级门禁（相对 `{promotion['baseline']}`，五项都过才算；只描述，不触发盲测解封）", ""]
    rows = _promotion_rows(promotion)
    if rows:
        lines += _table(("候选", "① 0.08% 夏普 / 年化", "② 最大回撤 / 卡玛差", "③ 0.15% 夏普 / 触价 Maker 夏普", "④ 最低保证金率 / 降杠杆触发", "⑤ Gate 1 与封存", "判定"), rows, left=1)
    else:
        lines.append("（零运行，没有候选。）")
    lines += ["", "门禁阈值：" + "、".join(f"{label}（{key}）" for key, label in PROMOTION_LABELS.items()) + "；阈值取自 docs/phase25_matrix.yaml 的 promotion_gates_q_v3_dev_only。", ""]

    lines += ["## 第七项观察 · 最新 DSR 试验池", ""]
    lines += [
        f"- 试验池 {pool['n_runs']} 场 × 各自的集成组：n_raw {pool['n_raw']}、N_eff {float(pool['n_eff']):.4f}（任务书引用的基线 {data['neff_baseline']:.2f} → "
        f"{'推破' if decisions['neff']['broken'] else '没有推破'}）、日频夏普方差 {float(pool['sr_var_daily']):.3e}、期望最大夏普（年化）{float(pool['expected_max_sr']['n_eff']['annual']):.4f}（按 N_eff）/ {float(pool['expected_max_sr']['n_raw']['annual']):.4f}（按 n_raw）；"
        f"只计本阶段及更早入库的运行（{POOL_UNTIL}）。去掉本阶段五场训练场后的同一试验池：{without['n_runs']} 场、n_raw {without['n_raw']}、N_eff {float(without['n_eff']):.4f}"
        f"（N_eff 上升只说明这五场与既有试验池的相关低、试验池更分散，同时抬高了多重检验的基准；不构成任何一条策略有效的证据）。",
        f"- 本阶段五场训练场里中位集成组 DSR(N_eff) ≥ {data['gate7']['threshold']} 的 {data['gate7']['n_passed']} / 5、三个集成组全过的 {data['gate7']['n_all_groups_passed']} / 5（只观察，不作一票否决）。",
        "",
        "## 注意事项", "",
    ]
    lines += [f"- {text}" for text in data["caveats"]]
    lines += ["", "- 核对记录：触发判定（落盘对重算）" + "、".join(
        f"{key} {block['n_checks'] - sum(block['checks'].values())} / {block['n_checks']} 项不一致" for key, block in data["checks"]["triggers"].items()
    ) + "；每份输入的封存核验记录见 comparison.json 的 seal_check。", ""]
    return "\n".join(lines) + "\n"
