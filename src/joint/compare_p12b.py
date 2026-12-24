"""【联合统一账户层 · 阶段十二-B · 横向对比与盲测判决】（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md；修订 docs/PHASE12B_AMENDMENT_01.md；
入口 scripts/compare_phase12b.py）

只读已入库的运行汇总、预检锁与本地账本，不重跑、不重训、不调参，生成 ``reports/joint/phase12b_blind_and_risk/comparison.md`` /
``comparison.json``：

* 修订 3（旧窗数据修订敏感性）：``orig`` / ``fund`` / ``metrics`` / ``both`` 四个变体在历史研究对照窗上的 Q1 / Q2——``orig`` 与已入库的
  ``p12a_quad_q1_ai06`` / ``p12a_quad_q2_ai10`` 逐档逐组逐项必须恰好为 0 偏差，否则整块作废；
* 实验块 1（实盘风控补丁与延迟压测）：``Q1_VFIX`` 对 ``Q1``、``Q1_GUARD`` / ``Q2_GUARD`` 对各自的底、``Q1_LAG1H`` / ``Q2_LAG1H`` 对 ``Q1`` / ``Q2``；
* 实验块 2（早期历史盲测）：五个候选在主计分窗（截到窗口的权益路径）上的 5 档成本指标、四腿贡献与相关性、三大崩盘切片体检，
  按事前锁死的门槛给出判决（Survival Fail / Strong Pass / Conditional Pass / Alpha Fail），阶段总判决以 ``B_Q1`` 为准。

主计分窗的指标一律由本地逐小时账本截到 ``[scoring_start, scoring_end]`` 的权益路径重算（前值取窗口起点前最后一个小时的权益，
与一场恰好在起点起跑的回放等价）；读入时先用同一条路径在完整回放跨度上复算，与入库汇总逐项必须恰好相等，否则报错。
"""
from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM, REPO_ROOT, UTC
from ..carry import metrics as cm
from ..carry import pipeline as lv
from ..carry import report as cr
from ..indep_ai import compare_p9 as cp
from ..indep_ai import report as ar
from . import compare_p12a as ca
from . import p12b_pipeline as pb
from . import quad_pillar as qp
from . import quad_pipeline as qd
from . import report as qr

DASH = "-"
OUT_DIR = pb.REPORT_DIR
BLOCKS: tuple[str, ...] = ("old_window", "blind")
METRIC_KEYS: tuple[str, ...] = (  # 截窗重算后与入库汇总逐项核对的指标
    "sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown", "max_drawdown_hourly", "sortino", "calmar", "n_days", "win_rate",
)
PNL_KEYS: tuple[str, ...] = ("total_pnl", "cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl")
LEG_LABELS: dict[str, str] = {"cta_pnl": "CTA", "carry_pnl": "Carry", "oi_pnl": "OI_Rev", "ai_pnl": "AI"}
AI_FLOW_KEYS: tuple[str, ...] = ("price_pnl", "funding_pnl", "fees", "unrealized_change")  # 独立 AI 线账本的损益拆解（不含合计 net）

# 旧窗（历史研究对照窗）上的登记：修订 3 的数据修订变体与实验块 1 的五场
SENS_BASE: dict[str, str] = {"Q1": "p12a_quad_q1_ai06", "Q2": "p12a_quad_q2_ai10"}
SENS_KINDS: tuple[str, ...] = ("orig", "fund", "metrics", "both")
BLOCK1: tuple[tuple[str, str, str], ...] = (  # (代号, run_id, 对照 run_id)
    ("Q1_VFIX", "p12b_quad_q1_vfix", "p12a_quad_q1_ai06"),
    ("Q1_GUARD", "p12b_quad_q1_guard", "p12b_quad_q1_vfix"),
    ("Q2_GUARD", "p12b_quad_q2_guard", "p12a_quad_q2_ai10"),
    ("Q1_LAG1H", "p12b_quad_q1_lag1h", "p12a_quad_q1_ai06"),
    ("Q2_LAG1H", "p12b_quad_q2_lag1h", "p12a_quad_q2_ai10"),
)
BLOCK1_LABELS: dict[str, str] = {
    "Q1_VFIX": "Q1_VFIX（Q1 的 portfolio_vol_target_ann 同步缩放为 0.09）", "Q1_GUARD": "Q1_GUARD（Q1_VFIX + all_perp_deleverage）",
    "Q2_GUARD": "Q2_GUARD（Q2 + all_perp_deleverage）", "Q1_LAG1H": "Q1_LAG1H（Q1 + AI 腿延迟 1 小时成交，只读诊断）",
    "Q2_LAG1H": "Q2_LAG1H（Q2 + AI 腿延迟 1 小时成交，只读诊断）",
}
SURVIVAL_FAIL, STRONG_PASS, CONDITIONAL_PASS, ALPHA_FAIL = "Survival Fail（一票否决）", "Strong Pass（强通过）", "Conditional Pass（条件通过）", "Alpha Fail（证伪失败）"


def sens_run_id(code: str, kind: str) -> str:
    return f"p12b_sens_{code.lower()}_{kind}"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少已落盘的汇总 {path.as_posix()}")
    return json.loads(path.read_text(encoding="utf-8"))


def _finite(value: Any) -> float | None:
    return None if value is None or not math.isfinite(float(value)) else float(value)


def _median(values: list[Any]) -> float | None:
    numbers = [float(value) for value in values if _finite(value) is not None]
    return float(np.median(numbers)) if numbers else None


def _gap(left: Any, right: Any) -> float:
    a, b = _finite(left), _finite(right)
    return 0.0 if a is None and b is None else (float("inf") if a is None or b is None else abs(a - b))


def _pearson(x: Any, y: Any) -> float | None:
    """两条日收益序列的皮尔逊相关系数（只取两者都有值的日子；样本不足 2 或方差为 0 时无法定义，记 None）。"""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2 or np.var(a) <= 0.0 or np.var(b) <= 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _render(kind: str, value: Any) -> str:
    return ca._render(kind, value)


def _spread(stats: dict[str, Any] | None, kind: str) -> str:
    return ca._spread(stats, kind)


def _stats(values: list[Any]) -> dict[str, Any]:
    return qd._spread(values)


# ======================================================================================
# 读取：入库汇总、配置快照与本地逐小时账本
# ======================================================================================
def load_joint_run(run_id: str, folder: Path, *, stage: str | None = None) -> dict[str, Any]:
    """一场联合层运行的入库汇总与配置快照里的账户参数。``stage`` 给出时汇总的阶段名必须相符。"""
    summary = _read_json(Path(folder) / run_id / "summary.json")
    if summary["run_id"] != run_id or (stage is not None and summary.get("stage") != stage):
        raise ValueError(f"{(Path(folder) / run_id).as_posix()} 的汇总不是 {run_id} 的阶段十二-B 运行（run_id {summary['run_id']!r}，阶段 {summary.get('stage')!r}）")
    resolved = yaml.safe_load((Path(folder) / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    return {
        "run_id": run_id, "summary": summary, "units": [str(unit) for unit in summary["units"]], "median_unit": str(summary["median_unit"]),
        "base_tag": qd.tier_tag(float(summary["cost"]["fee_perp_one_way"])), "initial_equity": float(resolved["carry"]["account"]["initial_equity"]),
        "cap": float(resolved["carry"]["account"]["max_futures_leverage"]), "floor": float(resolved["carry"]["account"]["margin_ratio_floor"]),
        "top_n": {"carry": int(resolved["carry"]["universe"]["top_n"]), "oi": int(resolved["oi_rev"]["universe"]["top_n"])},  # 币池成员 = 名次 <= Top N
    }


def load_ai_run(run_id: str, folder: Path, *, strict: bool = True) -> dict[str, Any]:
    """一场独立 AI 线运行的入库汇总（基准档与各档的指标、逐组损益拆解）与配置快照里的初始净值。冒烟（``strict=False``）时汇总里的
    run_id 是独立 AI 线冒烟日历的名字，只按目录名认。"""
    summary = _read_json(Path(folder) / run_id / "summary.json")
    if (strict and summary["run_id"] != run_id) or not summary.get("ensemble"):
        raise ValueError(f"{(Path(folder) / run_id).as_posix()} 的汇总不是 {run_id} 的集成运行")
    resolved = yaml.safe_load((Path(folder) / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
    tags = list(summary["runs"][summary["seeds"][0]]["levels"])
    return {
        "run_id": run_id, "summary": summary, "units": [str(unit) for unit in summary["seeds"]], "median_unit": str(summary["median_seed"]),
        "base_tag": str(summary["cost"]["base_tag"]), "initial_equity": float(resolved["trading"]["initial_equity"]), "tags": tags,
    }


def read_ledger(path: Path, *, until: datetime | None = None) -> pl.DataFrame:
    """读本地逐小时账本。

    ``until`` 给出时账本按时间升序逐行读，读到第一个晚于 ``until`` 的小时就停：之后的行（阶段十三起封存区 ``2026-06-01`` 起）一行都不读，
    只有前缀交给与整读同一个解析器，各列类型与整读一致。``until`` 之前不是严格升序即报错。
    """
    if not path.exists():
        raise FileNotFoundError(f"缺少本地逐小时账本 {path.as_posix()}（不入库的明细，须在跑过该场的机器上做横向对比）")
    if until is None:
        return pl.read_csv(path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
    return pl.read_csv(io.StringIO(_ledger_prefix_text(path, until)), schema_overrides={"timestamp": pl.Datetime("ms", "UTC")}, raise_if_empty=False)


def _ledger_prefix_text(path: Path, until: datetime) -> str:
    """账本里 ``timestamp <= until`` 的前缀（CSV 文本）；第一个晚于 ``until`` 的小时之后的行不读。"""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        index = header.index("timestamp")
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        previous: datetime | None = None
        for row in reader:
            stamp = datetime.fromisoformat(row[index])
            if stamp > until:
                break
            if previous is not None and stamp <= previous:
                raise ValueError(f"{path.as_posix()} 在 {until.isoformat()} 之前不是按时间严格升序（{previous.isoformat()} 之后又是 {stamp.isoformat()}）")
            previous = stamp
            writer.writerow(row)
    return buffer.getvalue()


def ledger_name(cand: dict[str, Any], run: dict[str, Any], unit: str, tag: str) -> str:
    """某个候选在某一重复单元、某一档成本上的逐小时账本文件名（联合层：中位重复单元的基准档就是 ``hourly_ledger.csv``）。"""
    if cand["kind"] == "ai_line":
        return f"ledger_base_{unit}.csv" if tag == run["base_tag"] else f"ledger_{pb._file_tag(tag)}_{unit}.csv"
    if tag == run["base_tag"] and unit == run["median_unit"]:
        return "hourly_ledger.csv"
    return f"{unit}_hourly_ledger_{pb._file_tag(tag)}.csv"


def _floating_columns(ledger: pl.DataFrame) -> list[str]:
    """账本里各腿浮动损益的列：联合账户是 ``<腿>_unrealized`` 四列，独立 AI 线是 ``unrealized`` 一列。"""
    return [column for column in ledger.columns if column == "unrealized" or column.endswith("_unrealized")]


def window_path(ledger: pl.DataFrame, start: datetime, end: datetime, initial_equity: float) -> dict[str, Any]:
    """账本截到 ``[start, end]`` 的权益路径：前值取 ``start`` 之前最后一个小时的权益（没有就是初始净值），并记下该小时各腿的
    浮动损益——窗口起点时已有的持仓。窗口内的腿损益 = 窗口内的流量 + 期末浮动 − 这一份期初浮动（回放起点时持仓为空，期初浮动为 0）。"""
    part = ledger.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
    before = ledger.filter(pl.col("timestamp") < start)
    floating = _floating_columns(ledger)
    return {
        "frame": part, "timestamps": part["timestamp"], "equity": part["equity"].to_numpy(),
        "base": float(before["equity"][-1]) if before.height else float(initial_equity),
        "floating_before": {column: float(before[column][-1]) if before.height else 0.0 for column in floating},
    }


def window_metrics(path: dict[str, Any]) -> dict[str, Any] | None:
    """截窗权益路径的绩效指标（与各场汇总同一套裁判函数；窗口里没有小时时为 None）。"""
    if path["frame"].height == 0:
        return None
    metrics = cm.evaluate(path["timestamps"], path["equity"], initial_equity=path["base"], periods_per_year=365)
    return {key: _finite(value) if isinstance(value, float) else value for key, value in metrics.items()}


def _account(frame: pl.DataFrame) -> dict[str, Any]:
    """联合账户在一个窗口上的保证金统计（与单场汇总的 account 小节同一组定义）：最低期货保证金率、盘后名义杠杆相对期货权益的最高值等。"""
    stats = lv.account_statistics(frame, {})
    return {
        "min_margin_ratio": stats["min_margin_ratio"], "margin_guard_hours": stats["margin_guard_hours"], "min_equity": stats["min_equity"],
        "min_futures_equity": stats["min_futures_equity"], "max_balance_sheet_error": stats["max_balance_sheet_error"],
        "max_leverage": cr.finite((frame["perp_gross_notional"] / frame["futures_equity"]).max()) if frame.height else None,
    }


def _pillars(path: dict[str, Any]) -> dict[str, Any]:
    """联合账户在一个窗口上的四腿损益、归因恒等式与「AI 腿 × 规则三腿合计」的日收益相关系数。"""
    frame, attribution = path["frame"], qp.quad_attribution(path["frame"], initial_equity=path["base"])
    if frame.height == 0:
        return {**dict.fromkeys(PNL_KEYS), "attribution_error": 0.0, "corr_ai_rules": None}
    daily = qp.daily_returns(path["timestamps"], path["equity"], frame, initial_equity=path["base"])
    rules = daily["cta_ret"] + daily["carry_ret"] + daily["oi_ret"]
    # quad_attribution 只看得到窗口里的行（累计流量 + 期末浮动）：窗口起点时各腿已有的浮动损益要在这里扣掉，恒等式才在窗口上成立
    legs = {
        key: float(attribution[key]) - path["floating_before"].get(qp.QUAD_FLOWS[key[:-4]][2], 0.0) for key in PNL_KEYS[1:]
    }
    total = float(path["equity"][-1]) - path["base"]
    return {
        "total_pnl": total, **legs, "attribution_error": abs(total - sum(legs.values())),
        "corr_ai_rules": _pearson(daily["ai_ret"].to_numpy(), rules.to_numpy()),
    }


def _ai_flows(path: dict[str, Any]) -> dict[str, Any]:
    """独立 AI 线账本在一个窗口上的损益拆解（账本的损益列是逐小时流量：价格损益 + 资金费 − 费用 + 浮动损益的变动 = 期末 − 期初）。"""
    frame = path["frame"]
    if frame.height == 0:
        return {"price_pnl": 0.0, "funding_pnl": 0.0, "fees": 0.0, "unrealized_change": 0.0, "net": 0.0}
    price, funding, fees = (math.fsum(frame[key].to_list()) for key in ("price_pnl", "funding_pnl", "fees"))
    unrealized = float(frame["unrealized"][-1]) - path["floating_before"].get("unrealized", 0.0)
    return {"price_pnl": price, "funding_pnl": funding, "fees": fees, "unrealized_change": unrealized, "net": price + funding - fees + unrealized}


def _check_identity(run: dict[str, Any], unit: str, where: str, path: dict[str, Any], legs: dict[str, Any] | None, flows: dict[str, Any] | None) -> None:
    """窗口内的归因恒等式：权益变动 = 四腿损益之和（联合账户）/ = 价格损益 + 资金费 − 费用 + 浮动变动（独立 AI 线）。不成立即报错——
    截窗的损益拆解不能带着对不上的数写进报告。"""
    change = float(path["equity"][-1]) - path["base"]
    error = abs(change - (sum(legs[key] for key in PNL_KEYS[1:]) if legs is not None else flows["net"]))
    if error > 1e-10:
        raise RuntimeError(f"{run['run_id']} {unit} 在{where}上的损益拆解对不上权益变动（误差 {error!r}）")


# ======================================================================================
# 实验块 2：五个候选在主计分窗上的指标、切片与判决
# ======================================================================================
def _dt(value: Any) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def evaluate_unit(
    registry: dict[str, Any], lock: dict[str, Any], cand: dict[str, Any], run: dict[str, Any], unit: str, tag: str, outputs: Path,
) -> dict[str, Any]:
    """一个候选在一个重复单元、一档成本上的本地账本：先在完整回放跨度上复算并与入库汇总逐项核对（必须恰好相等），再截到主计分窗
    （指标、账户、四腿损益与相关性）与三个崩盘切片。"""
    joint = cand["kind"] == "joint"
    ledger = read_ledger(Path(outputs) / run["run_id"] / ledger_name(cand, run, unit, tag))
    theirs = run["summary"]["groups"][unit]["levels"][tag]["metrics"] if joint else run["summary"]["runs"][unit]["levels"][tag]["metrics"]
    own = run["summary"]["window"]
    full = window_metrics(window_path(ledger, _dt(own["oos_start"]), _dt(own["oos_end"]), run["initial_equity"]))
    gap = max(_gap(value, theirs[key]) for key, value in (full or {}).items() if key in METRIC_KEYS and key in theirs)
    if gap != 0.0:
        raise RuntimeError(f"{run['run_id']} {unit} 的 {tag} 档：本地账本在完整回放跨度上复算的指标与入库汇总对不上（最大偏差 {gap!r}）")
    scored = window_path(ledger, _dt(lock["scoring_start"]), _dt(lock["scoring_end"]), run["initial_equity"])
    metrics = window_metrics(scored)
    block = run["summary"]["groups"][unit]["levels"][tag] if joint else run["summary"]["runs"][unit]["levels"][tag]
    out: dict[str, Any] = {
        "ledger": ledger_name(cand, run, unit, tag), "full_window_metrics_identical": True, "metrics": metrics, "n_hours": int(scored["frame"].height),
        "min_equity": float(scored["equity"].min()) if scored["frame"].height else None,
        "identity_error": max(_finite(block["account"].get("max_balance_sheet_error")) or 0.0, _finite(block["account"].get("max_attribution_error")) or 0.0)
        if joint else (_finite(block.get("identity_error")) or 0.0),
    }
    if joint:
        out["account"], out["pillars"] = _account(scored["frame"]), _pillars(scored)
    else:
        out["flows"] = _ai_flows(scored)
    _check_identity(run, unit, "主计分窗", scored, out.get("pillars"), out.get("flows"))
    out["slices"] = {}
    for piece in registry["slices"]:
        path = window_path(ledger, piece["start"], piece["end"], run["initial_equity"])
        if path["frame"].height == 0:
            out["slices"][piece["name"]] = None
            continue
        part = window_metrics(path) or {}
        row: dict[str, Any] = {
            "n_hours": int(path["frame"].height), "base_equity": path["base"], "net_change": part.get("total_return"),
            "max_drawdown": part.get("max_drawdown"), "max_drawdown_hourly": part.get("max_drawdown_hourly"),
        }
        if joint:
            legs = _pillars(path)
            row["account"], row["legs"] = _account(path["frame"]), {key: legs[key] for key in PNL_KEYS}
        else:
            row["flows"] = _ai_flows(path)
        _check_identity(run, unit, piece["name"], path, row.get("legs"), row.get("flows"))
        out["slices"][piece["name"]] = row
    return out


def _n_deleverage(registry: dict[str, Any], lock: dict[str, Any], run_id: str, outputs: Path) -> int | None:
    """主计分窗内执行的降杠杆次数（``deleverage_events.csv`` 只在有触发时落盘；没有这个文件就是 0 次；不挂 GUARD 的候选记 None）。"""
    path = Path(outputs) / run_id / "deleverage_events.csv"
    if not path.exists():
        return 0
    events = pl.read_csv(path, schema_overrides={"time": pl.Datetime("ms", "UTC")})
    inside = events.filter((pl.col("time") >= _dt(lock["scoring_start"])) & (pl.col("time") <= _dt(lock["scoring_end"])))
    return int(inside.height)


def evaluate_candidate(
    registry: dict[str, Any], lock: dict[str, Any], cand: dict[str, Any], run: dict[str, Any], outputs: Path,
) -> dict[str, Any]:
    """一个候选：各档成本 × 各重复单元在主计分窗上的指标（跨单元的中位数与区间）、基准档的账户 / 四腿 / 相关性与三个切片。"""
    base, joint = registry["verdict"]["base_tag"], cand["kind"] == "joint"
    tags = list(run["summary"]["groups"][run["units"][0]]["levels"]) if joint else run["tags"]
    tiers = {tag: {unit: evaluate_unit(registry, lock, cand, run, unit, tag, outputs) for unit in run["units"]} for tag in tags}
    rows = list(tiers[base].values())

    def metric(key: str) -> dict[str, Any]:
        return qd._spread([row["metrics"][key] if row["metrics"] else None for row in rows])

    out: dict[str, Any] = {
        "code": cand["code"], "label": cand["label"], "run_id": cand["run_id"], "kind": cand["kind"], "has_ai": cand["ai"], "guard": cand["guard"],
        "units": run["units"], "tags": tags,
        "base": {unit: {key: value for key, value in row.items() if key != "slices"} for unit, row in tiers[base].items()},
        "base_spread": {key: metric(key) for key in ("sharpe", "ann_return", "ann_vol", "total_return", "max_drawdown", "max_drawdown_hourly")},
        "min_equity": min((row["min_equity"] for row in rows if row["min_equity"] is not None), default=None),
        "identity_error_max": max(row["identity_error"] for row in rows),
        "n_hours": min(row["n_hours"] for row in rows),
        "tiers": {
            tag: {key: qd._spread([row["metrics"][key] if row["metrics"] else None for row in units.values()])
                  for key in ("sharpe", "ann_return", "total_return", "max_drawdown", "max_drawdown_hourly")}
            for tag, units in tiers.items()
        },
        "slices": {piece["name"]: {"label": piece["label"], "scored": piece["scored"], "start": piece["start"].isoformat(), "end": piece["end"].isoformat(),
                                   "tiers": {tag: {unit: row["slices"][piece["name"]] for unit, row in units.items()} for tag, units in tiers.items()}}
                   for piece in registry["slices"]},
    }
    if joint:
        ratios = [row["account"]["min_margin_ratio"] for row in rows]
        out["account"] = {
            "min_margin_ratio": qd._spread(ratios), "worst_margin_ratio": min((value for value in ratios if value is not None), default=None),
            "max_leverage": max((row["account"]["max_leverage"] for row in rows if row["account"]["max_leverage"] is not None), default=None),
            "margin_guard_hours": sum(row["account"]["margin_guard_hours"] for row in rows),
        }
        out["legs"] = {key: qd._spread([row["pillars"][key] for row in rows]) for key in PNL_KEYS}
        out["corr"] = {unit: row["pillars"]["corr_ai_rules"] for unit, row in tiers[base].items()}
        out["corr_abs"] = qd._spread([abs(value) if value is not None else None for value in out["corr"].values()])
        out["n_deleverage_in_window"] = _n_deleverage(registry, lock, cand["run_id"], outputs) if cand["guard"] else None
    else:
        out["flows"] = {key: qd._spread([row["flows"][key] for row in rows]) for key in (*AI_FLOW_KEYS, "net")}
    return out


def judge(registry: dict[str, Any], candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """按事前锁死的门槛判决（规格书 3.3；修订 01 第 4.3 节）。只用 0.08% 基准档、主计分窗、未四舍五入的数字。

    * 一票否决（Survival Fail）：5 个候选里任何一个重复单元爆仓（权益 <= 0）或日线最大回撤 > 25%，两个 GUARD 候选另加最低保证金率
      < 25%，任何候选账务恒等式误差 > 1e-10；
    * Alpha Fail：四支柱中位净夏普 < 0.60（或无法定义），或 B_A3 盲测净收益 <= 0（三个集成组净收益的中位数）；
    * Strong Pass：中位净夏普 >= 1.00，且高于单跑 B_T3，且 AI 与规则腿日收益相关性 |rho| 的中位数 < 0.30；
    * 其余满足生存底线且中位净夏普 >= 0.60 的记 Conditional Pass；三个四支柱候选各判各的，阶段总判决以主候选 B_Q1 为准。
    """
    spec, primary, survival = registry["verdict"], registry["primary"], registry["verdict"]["survival"]
    triggers: list[dict[str, Any]] = []
    for code, item in candidates.items():
        for unit, row in item["base"].items():
            drawdown = (row["metrics"] or {}).get("max_drawdown")
            if row["min_equity"] is not None and row["min_equity"] <= 0.0:
                triggers.append({"candidate": code, "unit": unit, "rule": "爆仓（权益 <= 0）", "value": row["min_equity"], "limit": 0.0})
            if drawdown is not None and drawdown < -survival["daily_mdd_max"]:
                triggers.append({"candidate": code, "unit": unit, "rule": "日线最大回撤 > 25%", "value": drawdown, "limit": -survival["daily_mdd_max"]})
            if item["guard"]:
                ratio = row["account"]["min_margin_ratio"]
                if ratio is not None and ratio < survival["guard_min_margin_ratio"]:
                    triggers.append({"candidate": code, "unit": unit, "rule": "GUARD 模式最低保证金率 < 25%", "value": ratio, "limit": survival["guard_min_margin_ratio"]})
            if row["identity_error"] > survival["identity_error_max"]:
                triggers.append({"candidate": code, "unit": unit, "rule": "账务恒等式误差 > 1e-10", "value": row["identity_error"], "limit": survival["identity_error_max"]})
    a3 = candidates.get("B_A3")
    a3_net = a3["base_spread"]["total_return"]["median"] if a3 else None
    a3_fail = a3_net is None or a3_net <= spec["alpha_fail_b_a3_total_return_max"]
    t3 = candidates["B_T3"]["base_spread"]["sharpe"]["median"] if "B_T3" in candidates else None
    levels: dict[str, Any] = {}
    for code, item in candidates.items():
        if item["kind"] != "joint" or not item["has_ai"]:
            continue
        sharpe, corr = item["base_spread"]["sharpe"]["median"], item["corr_abs"]["median"]
        strong = {
            "sharpe_ge_1": sharpe is not None and sharpe >= spec["strong"]["sharpe_min"],
            "above_b_t3": sharpe is not None and t3 is not None and sharpe > t3,
            "corr_abs_lt_0.30": corr is not None and corr < spec["strong"]["corr_abs_max"],
        }
        if sharpe is None:
            level, reasons = ALPHA_FAIL, ["四支柱中位净夏普无法定义（方差为零等退化情形），按未通过处理"]
        elif sharpe < spec["conditional"]["sharpe_min"]:
            level, reasons = ALPHA_FAIL, [f"四支柱中位净夏普 {sharpe:.4f} < {spec['conditional']['sharpe_min']:.2f}"]
        elif a3_fail:
            level, reasons = ALPHA_FAIL, [f"B_A3 盲测净收益 {a3_net if a3_net is None else round(a3_net, 6)} <= 0"]
        elif all(strong.values()):
            level, reasons = STRONG_PASS, []
        else:
            unmet = [name for name, ok in strong.items() if not ok]
            level, reasons = CONDITIONAL_PASS, [f"强通过的条件未全部满足：{'、'.join(unmet)}"]
        levels[code] = {
            "level": level, "is_primary": code == primary, "sharpe": sharpe, "sharpe_range": item["base_spread"]["sharpe"], "corr_abs_median": corr,
            "corr": item["corr"], "above_b_t3": None if sharpe is None or t3 is None else sharpe - t3, "strong_conditions": strong, "reasons": reasons,
        }
    stage = SURVIVAL_FAIL if triggers else levels[primary]["level"]
    return {
        "stage": stage, "primary": primary, "thresholds": spec,
        "survival": {"passed": not triggers, "n_triggers": len(triggers), "triggers": triggers},
        "b_a3": {"total_return_median": a3_net, "total_returns": {unit: row["metrics"]["total_return"] if row["metrics"] else None for unit, row in a3["base"].items()} if a3 else {},
                 "positive": not a3_fail},
        "b_t3_sharpe": t3, "candidates": levels,
    }


def pool_check(
    lock: dict[str, Any], outputs: Path, rule_run_id: str, ai_run_id: str, oos_start: datetime, top_n: dict[str, int] | None = None,
) -> dict[str, Any]:
    """预检锁里的逐月币池人数 ↔ 正式回放落盘的币池截面（只比样本外起点之后的月份）：预检与回放用的必须是同一组币池。Carry / OI_Rev
    的人数是名次 ≤ Top N 的成员数（``top_n`` 取自正式回放的配置快照；CTA 与 AI 落盘的就是成员名单）。"""
    months = {row["month"]: row for row in lock["months"]}
    checks: dict[str, Any] = {}
    caps = top_n or {}
    plans = (
        ("cta", rule_run_id, "cta_monthly_pools.csv", None, "cta_pool"),
        ("oi", rule_run_id, "oi_monthly_pools.csv", pl.col("pool_rank") <= caps["oi"], "oi_pool"),
        ("carry", rule_run_id, "carry_monthly_pools.csv", pl.col("pool_rank") <= caps["carry"], "carry_pool"),
        ("ai", ai_run_id, "ai_monthly_pools.csv", "members", "ai_pool"),
    )
    for name, run_id, file, column, key in plans:
        path = Path(outputs) / run_id / file
        if not path.exists():
            raise FileNotFoundError(f"缺少正式回放落盘的币池截面 {path.as_posix()}")
        frame = pl.read_csv(path, schema_overrides={"month_start": pl.Datetime("ms", "UTC")}).filter(pl.col("month_start") >= oos_start)
        if name == "ai":
            counts = {stamp.isoformat(): len(str(members).split()) for stamp, members in zip(frame["month_start"], frame["members"], strict=True)}
        else:
            part = frame.filter(column) if column is not None else frame
            counts = {key[0].isoformat(): int(group.height) for key, group in part.group_by("month_start")}
        shared = [month for month in counts if month in months]
        if not shared:
            raise RuntimeError(f"{run_id}/{file} 里没有任何一个月落在预检盘点的月份内")
        gaps = {month: (counts[month], months[month][key]) for month in shared if counts[month] != months[month][key]}
        checks[name] = {"file": f"{run_id}/{file}", "n_months": len(shared), "n_mismatch": len(gaps), "mismatch": gaps}
    return {"passed": all(item["n_mismatch"] == 0 for item in checks.values()), "legs": checks}


def check_blind_runs(
    registry: dict[str, Any], lock: dict[str, Any], runs: dict[str, dict[str, Any]], outputs: Path,
) -> dict[str, Any]:
    """读入时的登记核对：预检锁与当前的登记 / 配置 / 面板一致；各场汇总的窗口、阶段、窗口性质与预测来源都对得上；预检的逐月币池人数与
    正式回放落盘的币池截面逐月一致。任何一项对不上直接报错。"""
    pb.check_lock(registry, lock)
    if lock.get("pnl_computed") is not False:
        raise RuntimeError("预检锁不是一份「只看人数、不看盈亏」的预检产物")
    window = registry["window"]
    for code, run in runs.items():
        cand, summary = pb.candidate(registry, code), run["summary"]
        own = {key: summary["window"][key] for key in ("oos_start", "oos_end")}
        if not registry["smoke"] and own != {"oos_start": window["oos_start"].isoformat(), "oos_end": window["replay_end"].isoformat()}:
            raise RuntimeError(f"{cand['run_id']} 的样本外窗口 {own} 与登记的回放跨度不一致")
        if not _dt(own["oos_start"]) <= _dt(lock["scoring_start"]) and _dt(own["oos_end"]) >= _dt(lock["scoring_end"]):
            raise RuntimeError(f"{cand['run_id']} 的回放跨度 {own} 覆盖不了主计分窗")
        if (summary.get("window_kind") or {}).get("label") != pb.BLIND_LABEL:
            raise RuntimeError(f"{cand['run_id']} 的汇总没有标成「{pb.BLIND_LABEL}」")
        if cand["kind"] == "joint" and summary.get("stage") != qd.STAGE_P12B:
            raise RuntimeError(f"{cand['run_id']} 的汇总阶段名不是阶段十二-B")
    provenance = {}
    for code, run in runs.items():
        cand = pb.candidate(registry, code)
        if not cand["ai"]:
            continue
        if cand["kind"] == "joint" and registry["smoke"]:  # 冒烟的联合候选在合成面板上就地训练 AI 腿，没有预测来源可查
            provenance[code] = None
            continue
        reused = run["summary"]["reused_predictions_from"] if cand["kind"] == "ai_line" else run["summary"]["ai"]["reused_predictions_from"]
        tail = f"/{registry['training']['run_id']}"
        provenance[code] = reused["dir"] if reused else None
        if not reused or not str(reused["dir"]).replace("\\", "/").endswith(tail):
            raise RuntimeError(f"{cand['run_id']} 的样本外预测不是来自 {tail[1:]}：{reused}")
    rule = next(code for code, run in runs.items() if pb.candidate(registry, code)["kind"] == "joint" and not pb.candidate(registry, code)["ai"])
    quad = next(code for code, run in runs.items() if pb.candidate(registry, code)["ai"] and pb.candidate(registry, code)["kind"] == "joint")
    pools = pool_check(lock, outputs, runs[rule]["run_id"], runs[quad]["run_id"], window["oos_start"], runs[rule]["top_n"])
    if not pools["passed"]:
        raise RuntimeError(f"预检的逐月币池人数与正式回放落盘的币池截面对不上：{pools['legs']}")
    return {"provenance": provenance, "pools": pools, "lock_created_at": lock["created_at"]}

# ======================================================================================
# 旧窗（历史研究对照窗 2023-12-01 ~ 2026-11-30）：修订 3 的数据修订敏感性 + 实验块 1（全部取自已入库汇总）
# ======================================================================================
ACCOUNT_KEYS: tuple[tuple[str, str, str, str], ...] = (  # (键, 文字, 跨重复单元的最差方向, 渲染)
    ("max_perp_gross_over_futures_equity", "盘后 Perp_Gross / Futures_Equity 最高值", "max", "mult"),
    ("min_margin_ratio", "最低期货保证金率", "min", "pct"),
    ("margin_guard_hours", "盘后保证金警戒触发的小时数", "max", "int"),
    ("n_halvings", "Carry 配对减仓次数（按配对计：原模式 = 保证金警戒的整组减半；GUARD 模式 = 降杠杆时对每个在手配对的等比减仓）", "max", "int"),
    ("hours_perp_gross_above_cap", "盘后名义杠杆超过账户上限的小时数", "max", "int"),
    ("deleverage_n_triggers", "降杠杆触发次数（含窗口末未能执行的）", "max", "int"),
    ("deleverage_n_executions", "降杠杆执行次数", "max", "int"),
    ("deleverage_n_by_leverage", "其中由盘后杠杆 > 2.5× 触发", "max", "int"),
    ("deleverage_n_by_margin_ratio", "其中由保证金率 < 30% 触发", "max", "int"),
    ("deleverage_min_margin_ratio_at_trigger", "触发时的最低保证金率", "min", "pct"),
    ("deleverage_max_leverage_after_hours_at_trigger", "触发时的最高盘后杠杆", "max", "mult"),
    ("deleverage_max_leverage_after_hours_post_execution", "执行后的最高盘后杠杆", "max", "mult"),
    ("deleverage_n_executions_above_target", "执行后仍高于目标 2.0× 的次数", "max", "int"),
    ("deleverage_factor_min", "最小减仓系数", "min", "num"),
    ("deleverage_fees_total", "降杠杆的额外手续费（初始净值单位）", "max", "num"),
)
UNIT_DELEVERAGE_KEYS: tuple[tuple[str, str], ...] = (
    ("deleverage_n_triggers", "触发"), ("deleverage_n_by_leverage", "其中杠杆触发"), ("deleverage_n_by_margin_ratio", "其中保证金率触发"),
    ("deleverage_n_unexecuted_end", "窗口末未执行"), ("deleverage_fees_total", "额外手续费"),
)


def _extreme(summary: dict[str, Any], tag: str, key: str, direction: str) -> float | None:
    """某档成本上某个账户统计量跨重复单元的最差值（下限类取最小，上限类取最大）。"""
    stats = summary["aggregate"]["account"][tag].get(key)
    if not stats or stats.get("median") is None:
        return None
    return float(stats["min" if direction == "min" else "max"])


def sensitivity_block(joint_reports: Path, outputs: Path) -> dict[str, Any]:
    """修订 3：``orig`` 与已入库的 12-A ``Q1`` / ``Q2`` 逐档逐组逐项比较绩效指标、四腿损益与账户统计——必须恰好为 0 偏差，否则整块作废；
    另列四个变体各自的 Gate 3 判定与各档指标，以及相对 ``orig`` 是否翻转。``orig`` 两场只写了 ``outputs/``。"""
    rows: list[dict[str, Any]] = []
    worst, compared = 0.0, 0
    groups = (
        ("metrics", qd.LEVEL_METRICS), ("pillars", ("total_pnl", "cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl")),
        ("account", ("min_margin_ratio", "max_perp_gross_over_futures_equity", "max_balance_sheet_error", "max_attribution_error")),
    )
    for code, base_run in SENS_BASE.items():
        landed = load_joint_run(base_run, joint_reports, stage=qd.STAGE)["summary"]
        summaries = {
            kind: _read_json((outputs if kind == "orig" else joint_reports) / sens_run_id(code, kind) / "summary.json") for kind in SENS_KINDS
        }
        gap = 0.0
        for unit in (str(item) for item in landed["units"]):
            for tag, block in landed["groups"][unit]["levels"].items():
                mine = summaries["orig"]["groups"][unit]["levels"][tag]
                for group, keys in groups:
                    for key in keys:
                        compared += 1
                        gap = max(gap, _gap(block[group].get(key), mine[group].get(key)))
        worst = max(worst, gap)
        variants: dict[str, Any] = {}
        for kind, summary in summaries.items():
            gate = summary["gate_3"]
            variants[kind] = {
                "run_id": sens_run_id(code, kind), "gate_3_passed": bool(gate["passed"]), "passed_every_unit": bool(gate["passed_every_unit"]),
                "median_sharpe": _finite(gate["median_sharpe"]), "median_max_drawdown": _finite(gate["median_max_drawdown"]),
                "tiers": {
                    tag: {
                        "sharpe": {name: _finite(value) for name, value in summary["aggregate"]["levels"][tag]["sharpe"].items()},
                        "max_drawdown": {name: _finite(value) for name, value in summary["aggregate"]["levels"][tag]["max_drawdown"].items()},
                    }
                    for tag in summary["aggregate"]["levels"]
                },
            }
        rows.append({
            "code": code, "landed_run_id": base_run, "landed_gate_3_passed": bool(landed["gate_3"]["passed"]),
            "max_abs_diff_orig_vs_landed": gap, "variants": variants,
            "gate_flips": {kind: item["gate_3_passed"] != variants["orig"]["gate_3_passed"] for kind, item in variants.items()},
        })
    passed = worst == 0.0
    return {"passed": passed, "void": not passed, "max_abs_diff": worst, "n_values_compared": compared, "rows": rows}


def _vol_scale(summary: dict[str, Any], tag: str) -> dict[str, Any] | None:
    """AI 腿组合波动缩放 ``s_vol`` 的分布（某档成本、跨集成组）：被缩放的决策点占比、``s_vol`` 的最小值与中位数。"""
    blocks = [summary["groups"][str(unit)]["levels"][tag].get("ai_leg", {}).get("vol_scale") for unit in summary["units"]]
    if not all(blocks):
        return None
    share = [block["n_scaled"] / block["n_decisions"] for block in blocks if block["n_decisions"]]
    return {
        "scaled_share": qd._spread(share), "min": qd._spread([block["min"] for block in blocks]),
        "median": qd._spread([block["median"] for block in blocks]), "n_decisions": [block["n_decisions"] for block in blocks],
    }


def block1_block(joint_reports: Path) -> dict[str, Any]:
    """实验块 1：五场各自对对照场的同台数据（全部取自已入库汇总：各档指标、Gate 3、账户保证金统计、AI 腿的波动缩放 / 延迟成交诊断）。"""
    loaded: dict[str, dict[str, Any]] = {}
    for _, new_id, ref in BLOCK1:
        for run_id in (new_id, ref):
            if run_id not in loaded:
                loaded[run_id] = load_joint_run(run_id, joint_reports)["summary"]
    rows: list[dict[str, Any]] = []
    for code, run_id, ref in BLOCK1:
        new, old = loaded[run_id], loaded[ref]
        base, units = qd.tier_tag(float(new["cost"]["fee_perp_one_way"])), [str(unit) for unit in new["units"]]
        rows.append({
            "code": code, "label": BLOCK1_LABELS[code], "run_id": run_id, "reference": ref, "units": units, "base_tag": base,
            "tags": list(new["aggregate"]["levels"]),
            "tiers": {
                tag: {key: {"new": new["aggregate"]["levels"][tag].get(key), "old": old["aggregate"]["levels"][tag].get(key)}
                      for key in ("sharpe", "ann_return", "total_return", "max_drawdown", "max_drawdown_hourly")}
                for tag in new["aggregate"]["levels"]
            },
            "gate_3": {name: {key: run["gate_3"][key] for key in ("passed", "passed_every_unit", "median_sharpe", "median_max_drawdown")} for name, run in (("new", new), ("old", old))},
            "account": {
                key: {"new": _extreme(new, base, key, direction), "old": _extreme(old, base, key, direction)}
                for key, _, direction, _kind in ACCOUNT_KEYS
            },
            "vol_scale": {name: _vol_scale(run, base) for name, run in (("new", new), ("old", old))},
            "execution_delay": {unit: new["groups"][unit]["levels"][base].get("ai_leg", {}).get("execution_delay") for unit in units},
            "per_unit_deleverage": {
                unit: {key: new["groups"][unit]["levels"][base]["account"].get(key) for key, _ in UNIT_DELEVERAGE_KEYS} for unit in units
            },
        })
    return {"rows": rows}


def _mid(stats: Any) -> float | None:
    return _finite(stats.get("median")) if isinstance(stats, dict) else _finite(stats)


def _num(value: Any, digits: int = 2, signed: bool = False) -> str:
    return DASH if value is None else f"{float(value):{'+' if signed else ''}.{digits}f}"


def _pct(value: Any, digits: int = 2, signed: bool = False) -> str:
    return DASH if value is None else f"{100.0 * float(value):{'+' if signed else ''}.{digits}f}%"


def _times(value: Any) -> str:
    return DASH if value is None else f"{float(value):.2f}×"


def _vs(new: Any, old: Any, render, *, signed) -> str:
    """「新（对照 旧；差 ±x）」：差 = 两者中位数之差。"""
    a, b = _mid(new), _mid(old)
    if a is None or b is None:
        return f"{render(a)}（对照 {render(b)}；差 -）"
    return f"{render(a)}（对照 {render(b)}；差 {signed(a - b)}）"


def _audit_note() -> str:
    """各变体的改动落在什么时候：只读适配器审计（``revision_variants``）如实转述——读者据此判断某个变体与 `orig` 逐值相同是不是预期。"""
    path = Path(REPO_ROOT) / pb.ADAPTER_AUDIT
    if not path.exists():
        return ""
    audit = _read_json(path).get("revision_variants") or {}
    fund, metrics, parts = audit.get("fund") or {}, audit.get("metrics") or {}, []

    def span(counts: dict[str, Any]) -> str:
        months = sorted(counts or {})
        return "-" if not months else (months[0] if len(months) == 1 else f"{months[0]} ~ {months[-1]}")

    if fund.get("n_patched_by_month"):
        parts.append(
            f"`fund` 补入的 {fund['n_patched_hours']:,} 个小时全部落在 {span(fund['n_patched_by_month'])}"
            f"（有成交的小时上 {fund.get('n_on_traded_rows', 0):,} 个、零成交的占位行上 {fund.get('n_on_zero_volume_rows', 0):,} 个）"
        )
    if metrics.get("n_replaced_by_month"):
        parts.append(
            f"`metrics` 重写的 {metrics['n_replaced']:,} 行全部落在 {span(metrics['n_replaced_by_month'])}，"
            f"另加的 {metrics['n_added']:,} 行落在 {span(metrics.get('n_added_by_month'))}"
        )
    if not parts:
        return ""
    return "适配器审计：" + "；".join(parts) + "。四条腿里只有 OI_Rev 读 metrics 面板，所以 `metrics` / `both` 相对 `orig` 的差异只可能来自 OI_Rev 腿。"


def sensitivity_tables(sens: dict[str, Any]) -> list[tuple[str, str, list[str], list[list[str]]]]:
    rows: list[list[str]] = []
    for row in sens["rows"]:
        for kind in SENS_KINDS:
            item = row["variants"][kind]
            rows.append([
                f"`{row['code']}`", kind, f"`{item['run_id']}`", _num(item["median_sharpe"]), _pct(item["median_max_drawdown"]),
                "通过" if item["gate_3_passed"] else "未通过", "是" if item["passed_every_unit"] else "否",
                _render("sci", row["max_abs_diff_orig_vs_landed"]) if kind == "orig" else DASH,
                "（基准）" if kind == "orig" else ("**翻转**" if row["gate_flips"][kind] else "不变"),
            ])
    first = sens["rows"][0]["variants"]
    tiers: list[list[str]] = []
    for row in sens["rows"]:
        for kind in SENS_KINDS:
            item = row["variants"][kind]
            tiers.append(
                [f"`{row['code']}`", kind, *(_spread(item["tiers"][tag]["sharpe"], "num") for tag in first[kind]["tiers"]),
                 *(_spread(item["tiers"][tag]["max_drawdown"], "pct") for tag in first[kind]["tiers"])]
            )
    labels = [cp.LEVEL_LABELS.get(tag, tag) for tag in first["orig"]["tiers"]]
    verdict_text = (
        "`orig` 与已入库的 12-A 汇总逐档逐组逐项比较的偏差为 0：12-B 的代码在真实数据上零回归成立，本块有效。"
        if sens["passed"] else "**`orig` 与已入库汇总的偏差不是 0：整块作废，先查工程回归；本块与实验块 1 的任何读数都不作数。**"
    )
    return [
        (
            "一、修订 3：旧窗数据修订敏感性（历史研究对照窗；只改输入，不改任何代码路径与参数）",
            "每个变体各跑 `Q1`、`Q2` 一遍：`orig` 原版面板；`fund` 只补入 723 条仅 REST 有的非零结算；`metrics` 把 36,812 行重写行换成 data_ext 取值并另加 "
            "569 行仅 data_ext 有的行；`both` 两者叠加。AI 腿的样本外预测在四个变体里都是已入库的 A3 预测（检验的是账户重放的输入对数据修订的敏感性，不是重训）。"
            + verdict_text + f"共比较 {sens['n_values_compared']:,} 个数值，最大偏差 {_render('sci', sens['max_abs_diff'])}。"
            "本地 `data/` 一行未动，没有执行 `--refresh-updated`。" + _audit_note()
            + ("" if not any(any(row["gate_flips"].values()) for row in sens["rows"]) else " **有变体的 Gate 3 判定相对 `orig` 翻转。**"),
            ["底", "变体", "run_id", "基准档中位净夏普", "基准档中位日线最大回撤", "Gate 3", "每个集成组都通过", "orig 对已入库汇总的最大偏差", "Gate 3 相对 orig"], rows,
        ),
        (
            "二、修订 3：四个变体的 5 档成本（每格：跨集成组中位数 [min, max]）",
            "左半是净夏普，右半是日线最大回撤。", ["底", "变体", *labels, *labels], tiers,
        ),
    ]


def _tier_label(tag: str) -> str:
    label = cp.LEVEL_LABELS.get(tag, tag)
    return f"{label}档" if label.endswith("）") else f"{label} 档"


def _cell(kind: str, value: Any) -> str:
    """一个账户统计量的文字：``mult`` 倍数、``pct`` 百分比、``int`` 计数、其余 4 位小数。"""
    if value is None:
        return DASH
    if kind == "mult":
        return _times(value)
    if kind == "pct":
        return _pct(value)
    if kind == "int":
        return f"{int(round(float(value))):,}"
    return _num(value, 4)


def _delta(kind: str, new: Any, old: Any) -> str:
    """新 − 对照（None 记 -）。"""
    if new is None or old is None:
        return DASH
    gap = float(new) - float(old)
    text = f"{gap:+.2f}×" if kind == "mult" else f"{100.0 * gap:+.2f}%" if kind == "pct" else f"{int(round(gap)):+,}" if kind == "int" else f"{gap:+.4f}"
    return text[1:] if text[0] in "+-" and float(text[1:].rstrip("×%").replace(",", "")) == 0.0 else text  # 四舍五入后是 0 就不写正负号


def _metric_delta(kind: str, new: Any, old: Any) -> str:
    """两个「中位数 [min, max]」统计量中位数之差（夏普 4 位小数，百分比 2 位）。"""
    a, b = _mid(new), _mid(old)
    if a is None or b is None:
        return DASH
    return ca._clean(_delta(kind, a, b))


def _spread_of(stats: Any, kind: str) -> str:
    return _spread(stats, "num" if kind == "num" else "pct")


METRIC_LABELS: tuple[tuple[str, str, str], ...] = (
    ("sharpe", "净夏普", "num"), ("ann_return", "净年化", "pct"), ("total_return", "净收益", "pct"),
    ("max_drawdown", "日线最大回撤", "pct"), ("max_drawdown_hourly", "小时级最大回撤", "pct"),
)


def block1_tables(block: dict[str, Any]) -> list[tuple[str, str, list[str], list[list[str]]]]:
    """实验块 1 的同台表：Q1_VFIX（各档指标 + 波动缩放诊断）、Q1_GUARD / Q2_GUARD（账户保证金统计 + 指标 + 逐组触发数）、两场延迟成交对照。"""
    rows = {row["code"]: row for row in block["rows"]}
    tables: list[tuple[str, str, list[str], list[list[str]]]] = []
    for code, number, note in (
        ("Q1_VFIX", "三", "相对 Q1 的唯一改动是 ai.trading.portfolio_vol_target_ann 0.15 → 0.09，与 target_vol_ann / max_gross_leverage / max_single_weight / "
                             "net_exposure_cap 的 0.60× 保持同步（阶段十二-A 审计登记的口径问题）；不做任何其他调参。"),
        ("Q1_GUARD", "四", "在 Q1_VFIX 上开启 all_perp_deleverage：盘后 Perp_Gross / Futures_Equity > 2.5× 或保证金率 < 30% 时，下一小时开盘把四条永续腿"
                           "按同一系数等比减到 2.0× 以内，全部按紧急 Taker 费率计费。"),
        ("Q2_GUARD", "五", "在 Q2 上开启 all_perp_deleverage：盘后 Perp_Gross / Futures_Equity > 2.5× 或保证金率 < 30% 时，下一小时开盘把四条永续腿"
                           "按同一系数等比减到 2.0× 以内，全部按紧急 Taker 费率计费。"),
    ):
        row = rows[code]
        body: list[list[str]] = []
        for tag in row["tags"]:
            tiers = row["tiers"][tag]
            body.append([
                _tier_label(tag),
                _spread_of(tiers["sharpe"]["new"], "num"), _metric_delta("num", tiers["sharpe"]["new"], tiers["sharpe"]["old"]),
                _spread_of(tiers["sharpe"]["old"], "num"),
                _spread_of(tiers["max_drawdown"]["new"], "pct"), _metric_delta("pct", tiers["max_drawdown"]["new"], tiers["max_drawdown"]["old"]),
                _spread_of(tiers["max_drawdown"]["old"], "pct"),
            ])
        tables.append((
            f"{number}、实验块 1：{code} 对 {row['reference']}（各档成本）", note + " 每格是跨集成组中位数 [min, max]；差 = 两者中位数之差。",
            ["成本档", f"{code} 净夏普", "差（净夏普）", "对照场净夏普", f"{code} 日线最大回撤", "差（百分点）", "对照场日线最大回撤"], body,
        ))
    scale_new, scale_old = rows["Q1_VFIX"]["vol_scale"]["new"], rows["Q1_VFIX"]["vol_scale"]["old"]
    if scale_new and scale_old:
        tables.append((
            "三之二、实验块 1：AI 腿组合波动缩放 s_vol 的分布（Q1_VFIX 对 Q1，基准档，跨集成组）",
            "s_vol = clip(组合波动目标 / 最近 20 个自然日组合自身波动, 0.25, 1.00)，不足 15 天时为 1；「被缩放」= s_vol < 1 的决策点。",
            ["诊断", "Q1_VFIX", "Q1", "差（中位数）"],
            [[label, _spread_of(scale_new[key], kind), _spread_of(scale_old[key], kind), _metric_delta(kind, scale_new[key], scale_old[key])]
             for label, key, kind in (("被缩放的决策点占比", "scaled_share", "pct"), ("s_vol 最小值", "min", "num"), ("s_vol 中位数", "median", "num"))],
        ))
    for code, number in (("Q1_GUARD", "四之二"), ("Q2_GUARD", "五之二")):
        row = rows[code]
        body = [
            [label, _cell(kind, item["new"]), _cell(kind, item["old"]), _delta(kind, item["new"], item["old"])]
            for (key, label, _, kind), item in zip(ACCOUNT_KEYS, row["account"].values(), strict=True) if item["new"] is not None or item["old"] is not None
        ]
        for unit, counts in row["per_unit_deleverage"].items():
            body.append([
                f"集成组 {unit}：降杠杆（触发 / 杠杆触发 / 保证金率触发 / 窗口末未执行）", " / ".join(_cell("int", counts[key]) for key, _ in UNIT_DELEVERAGE_KEYS[:4]),
                DASH, DASH,
            ])
            body.append([f"集成组 {unit}：降杠杆的额外手续费（初始净值单位）", _cell("num", counts[UNIT_DELEVERAGE_KEYS[4][0]]), DASH, DASH])
        tables.append((
            f"{number}、实验块 1：{code} 的账户保证金统计（基准档）",
            "账户统计取各集成组里的最差值（上限类取最大、下限类取最小）；「差」= 新 − 对照。新模式下保证金警戒的动作是「四条腿等比降杠杆」，"
            "**取代**（不是叠加）原先只减半 Carry 的动作——**口径说明，请研发团队确认**。",
            ["项目", code, f"对照 {row['reference']}", "差"], body,
        ))
    for code, number in (("Q1_LAG1H", "六"), ("Q2_LAG1H", "七")):
        row, tag = rows[code], rows[code]["base_tag"]
        body = [
            [f"{label}（跨集成组中位数 [min, max]）", _spread_of(row["tiers"][tag][key]["new"], kind), _spread_of(row["tiers"][tag][key]["old"], kind),
             _metric_delta(kind, row["tiers"][tag][key]["new"], row["tiers"][tag][key]["old"])]
            for key, label, kind in METRIC_LABELS
        ]
        for unit, delay in row["execution_delay"].items():
            body.append([f"集成组 {unit}：成交延迟（小时）/ 指令因延迟顺延的（指令, 小时）累计次数（每条指令至少计 1）", DASH if not delay else f"{delay['execution_delay_hours']} / {delay['n_delay_deferred']:,}", DASH, DASH])
        tables.append((
            f"{number}、实验块 1：{code} 对 {row['reference']}（基准档；规格书 2.3 的只读诊断）",
            "决策仍在每天 00:00 UTC 用 [t-168h, t-1h] 做出，排队指令最早在 01:00 UTC 的 1H open 成交；只跑 0.08% 基准档，不进入任何裁决。",
            ["项目", code, f"对照 {row['reference']}", "差"], body,
        ))
    return tables


# ======================================================================================
# 实验块 2 的报告：预检与锁、主计分窗、切片、判决
# ======================================================================================
def _code_label(cand_label: str, code: str) -> str:
    return f"`{code}`（{cand_label}）"


def _slice_text(piece: dict[str, Any]) -> str:
    return f"{ar.clock(piece['start'])} ~ {ar.clock(piece['end'])} UTC"


def _worst(values: list[Any], direction: str) -> Any:
    numbers = [value for value in values if _finite(value) is not None]
    return (min(numbers) if direction == "min" else max(numbers)) if numbers else None


def blind_sections(data: dict[str, Any]) -> list[tuple[str, str, list[str], list[list[str]]]]:
    candidates, lock, window = data["candidates"], data["lock"], data["window"]
    order = [code for code in pb.CODES if code in candidates]
    pieces = data["slices"]
    blocks: list[tuple[str, str, list[str], list[list[str]]]] = []
    deferred = "；".join(f"第 {row['fold_id'] + 1} 折（{row['test_start'][:10]} 起）：{'、'.join(row['reasons'])}" for row in lock["deferred"]) or "无"
    caveats = "；".join(f"第 {row['fold_id'] + 1} 折：{'、'.join(row['reasons'])}" for row in lock["caveats"]) or "无"
    extra = "；".join(f"第 {row['fold_id'] + 1} 折（{row['test_start'][:10]} 起）——{row['note']}" for row in lock["supplementary"]) or "无"
    months = lock["months"]
    first = max((row for row in months if _dt(row["month"]) <= _dt(lock["scoring_start"])), key=lambda row: row["month"])
    blocks.append((
        "八、盲测预检与锁（只看币池与样本数，不含任何盈亏；完整两张表见 blind_preflight.md）",
        "预检在任何一笔盲测窗盈亏解封之前完成：逐月盘点四条腿的币池人数、Carry 的现货匹配、OI_Rev 的有效 metrics 覆盖与 AI 每折的样本数，"
        "按事前登记的门槛定出可执行起点与主计分窗，并把登记文件、各候选配置与三套面板的 SHA-256 一起锁进 ``blind_window_lock.json``。"
        "之后训练与回放之前都会重新核对，有任何改动即报错。",
        ["项目", "取值"], [
            ["盘点区间", f"{window['inventory_start'][:10]} ~ {window['replay_end'][:10]}；面板 {window['data_start'][:10]} 起，右端截在 {window['replay_end'][:10]}"],
            ["可执行起点（四条腿币池首次全部非空的月份）", f"{lock['executable_start'][:10]}"],
            ["主计分窗", f"{ar.clock(lock['scoring_start'])} ~ {ar.clock(lock['scoring_end'])} UTC（{lock['n_scored_folds']} 折计分，登记的计分折数上限 {window['n_folds']}）"],
            ["整折顺延、不计分", deferred],
            ["主计分窗内未达门槛、如实标注的折（不计入计分折数，小时照常落在净值路径里）", caveats],
            ["不计分的补充观察折（测试段晚于计分终点）", extra],
            ["主计分窗内各腿月度币池人数（最小 ~ 最大；不足 Top N 的月份数）", pb.pool_span(lock)],
            ["主计分窗第一个月的币池", f"CTA {first['cta_pool']} / Carry 套利池 {first['carry_pool']}（现货匹配 {first['carry_matched']} / 数据有效 {first['carry_valid']}）"
             f" / OI_Rev {first['oi_pool']}（成员月初前 720h 有效 metrics 覆盖 {_pct(first['oi_metrics_coverage'], 1)}）/ AI {first['ai_pool']}"],
            ["预测来源", "B_A3 的 9 个种子只训练一次（`p12b_blind_b_a3_seeds`）；B_A3 与 B_Q1 / B_Q1G / B_Q2G 复用同一份样本外预测，零重训"],
            ["读入核对", "预检的逐月币池人数与正式回放落盘的币池截面逐月一致（四条腿）；本地账本在完整回放跨度上复算的指标与各场入库汇总逐项相等"
             + ("" if data["smoke"] else "；登记 / 配置 / 审计 / 面板的 SHA-256 与预检时一致")],
            ["预检锁生成时间", lock["created_at"]],
        ],
    ))
    rows: list[list[str]] = []
    for code in order:
        item = candidates[code]
        for tag in item["tags"]:
            tier = item["tiers"][tag]
            rows.append([code if tag == item["tags"][0] else "", cp.LEVEL_LABELS.get(tag, tag), *(_spread(tier[key], kind) for key, kind in (
                ("sharpe", "num"), ("ann_return", "pct"), ("total_return", "pct"), ("max_drawdown", "pct"), ("max_drawdown_hourly", "pct"),
            ))])
    blocks.append((
        f"九、盲测主计分窗：五个候选 × 5 档成本（{ar.clock(lock['scoring_start'])} ~ {ar.clock(lock['scoring_end'])} UTC）",
        "全部指标由本地逐小时账本截到主计分窗的权益路径重算（前值取窗口起点前最后一个小时的权益，与一场恰好在起点起跑的回放等价）；"
        "每格是跨集成组中位数 [min, max]（不挂 AI 腿的 B_T3 只有一条账本）。净夏普在日权益序列上按 365 天年化；各档均已扣除真实资金费率。",
        ["候选", "成本档", "中位净夏普", "中位净年化", "中位净收益", "中位日线最大回撤", "中位小时级最大回撤"], rows,
    ))
    rows, legs = [], []
    for code in order:
        item = candidates[code]
        for unit, row in item["base"].items():
            metrics, account = row["metrics"] or {}, row.get("account") or {}
            rows.append([
                code if unit == item["units"][0] else "", unit, _render("num", metrics.get("sharpe")), _render("pct", metrics.get("max_drawdown")),
                _render("pct", metrics.get("max_drawdown_hourly")), _render("pct", metrics.get("total_return")),
                _render("pct", account.get("min_margin_ratio")), _times(account.get("max_leverage")), _num(row["min_equity"], 4), _render("sci", row["identity_error"]),
            ])
            if item["kind"] == "joint":
                legs.append([code if unit == item["units"][0] else "", unit, *(_render("pct", row["pillars"][key]) for key in PNL_KEYS[1:-1]),
                             DASH if not item["has_ai"] else _render("pct", row["pillars"]["ai_pnl"]),
                             _render("pct", row["pillars"]["total_pnl"]), _signed_rho(row["pillars"]["corr_ai_rules"])])
            else:
                legs.append([code if unit == item["units"][0] else "", unit, *("-" for _ in PNL_KEYS[1:-1]),
                             f"价格 {_render('pct', row['flows']['price_pnl'])} / 资金费 {_render('pct', row['flows']['funding_pnl'])} / 费用 "
                             f"{_render('pct', row['flows']['fees'])} / 浮动变动 {_render('pct', row['flows']['unrealized_change'])}",
                             _render("pct", row["flows"]["net"]), DASH])
    blocks.append((
        "十、盲测主计分窗：基准档逐集成组明细（0.08%）",
        "账户两列只对统一账户的候选有意义（独立 AI 线单跑没有共享的期货保证金池，记 -）。账务恒等式误差 = 资产负债表恒等式与四支柱归因恒等式的最大绝对误差"
        "（B_A3 是它自己的账本恒等式）。", ["候选", "集成组", "净夏普", "日线最大回撤", "小时级最大回撤", "净收益", "最低期货保证金率", "最高盘后名义杠杆", "窗口内最低权益", "账务恒等式误差"], rows,
    ))
    blocks.append((
        "十一、盲测主计分窗：基准档的四腿损益与「AI × 规则三腿」日收益相关性",
        "各腿损益是窗口内的累计损益（初始净值单位，四者之和 = 窗口内权益变动）；ρ = 同一场四支柱回放里 AI 腿归因日收益与规则三腿合计日收益的皮尔逊相关系数。"
        "B_A3 一行是它自己的损益拆解。", ["候选", "集成组", "CTA", "Carry", "OI_Rev", "AI", "合计 / 拆解", "ρ（AI, 规则三腿）"], legs,
    ))
    rows = []
    for code in order:
        item = candidates[code]
        corr = item.get("corr_abs")
        legs_text = (
            " / ".join(_render("pct", item["legs"][key]["median"]) for key in PNL_KEYS[1:-1])
            + (" / -" if not item["has_ai"] else " / " + _render("pct", item["legs"]["ai_pnl"]["median"]))
            if item["kind"] == "joint" else DASH
        )
        rows.append([
            code, _spread(item["base_spread"]["sharpe"], "num"), _pct(_worst([row["metrics"]["max_drawdown"] for row in item["base"].values() if row["metrics"]], "min")),
            _spread(item["base_spread"]["total_return"], "pct"), legs_text,
            DASH if item["kind"] != "joint" or not item["has_ai"] else f"{_spread(corr, 'num')}（各组：" + "、".join(f"{unit} {_signed_rho(value)}" for unit, value in item["corr"].items()) + "）",
            DASH if item["kind"] != "joint" else _times(item["account"]["max_leverage"]),
            DASH if item["kind"] != "joint" else _pct(item["account"]["worst_margin_ratio"]),
            DASH if item.get("n_deleverage_in_window") is None else f"{item['n_deleverage_in_window']:,}",
        ])
    blocks.append((
        "十二、盲测主计分窗：基准档跨集成组汇总（判决用的就是这一张表的数）",
        "净夏普 / 净收益 / 各腿损益取跨集成组中位数 [min, max]；日线最大回撤、最低保证金率取最差的集成组；最高盘后名义杠杆取最高的集成组。",
        ["候选", "中位净夏普", "最差日线最大回撤", "中位净收益", "四腿损益中位（CTA / Carry / OI_Rev / AI）", "abs(ρ) 中位数 [min, max]（各组 ρ）", "最高盘后名义杠杆", "最低期货保证金率", "窗口内降杠杆次数"],
        rows,
    ))
    for number, piece in zip(("十三", "十四", "十五"), pieces, strict=True):
        rows = []
        for code in order:
            item = candidates[code]
            for tag in item["tags"]:
                units = [row for row in item["slices"][piece["name"]]["tiers"][tag].values() if row]
                if not units:
                    rows.append([code, cp.LEVEL_LABELS.get(tag, tag), *(DASH for _ in range(7))])
                    continue
                legs_text = (  # 各腿损益按窗口起点前的权益归一：同一行的拆解之和 = 窗口净值变动
                    " / ".join(_render("pct", _median([row["legs"][key] / row["base_equity"] for row in units])) for key in PNL_KEYS[1:-1])
                    + (" / -" if not item["has_ai"] else " / " + _render("pct", _median([row["legs"]["ai_pnl"] / row["base_equity"] for row in units])))
                    if all("legs" in row for row in units) else
                    " / ".join(_render("pct", _median([row["flows"][key] / row["base_equity"] for row in units])) for key in AI_FLOW_KEYS)
                )
                account = [row["account"] for row in units if "account" in row]
                rows.append([
                    code, cp.LEVEL_LABELS.get(tag, tag), _spread(qd._spread([row["net_change"] for row in units]), "pct"),
                    _spread(qd._spread([row["max_drawdown"] for row in units]), "pct"), _spread(qd._spread([row["max_drawdown_hourly"] for row in units]), "pct"),
                    _pct(_worst([row.get("min_margin_ratio") for row in account], "min")), _times(_worst([row.get("max_leverage") for row in account], "max")), legs_text,
                ])
        blocks.append((
            f"{number}、崩盘切片：{piece['label']}（{_slice_text(piece)}）",
            "每个候选、每个集成组、每档成本各算一遍：窗口净值变动 = 窗口末权益 / 窗口起点前最后一个小时的权益 − 1；窗口内回撤把窗口起点前的权益作为初始点。"
            "每格是跨集成组中位数 [min, max]；保证金率取最差的集成组，盘后杠杆取最高的集成组。损益拆解占窗口起点前的权益、已扣除窗口起点时各腿"
            "已有的浮动损益（同一行的各腿之和 = 窗口净值变动；跨集成组各自取中位数后不保证相加相等）。"
            + ("**本切片落在主计分窗之外，只作补充观察，不进入任何计分与判决。**" if not piece["scored"] else ""),
            ["候选", "成本档", "窗口净值变动", "窗口内日线最大回撤", "窗口内小时级最大回撤", "最低期货保证金率", "最高盘后名义杠杆",
             "损益拆解中位（统一账户：CTA / Carry / OI_Rev / AI；B_A3：价格 / 资金费 / 费用 / 浮动变动）"], rows,
        ))
    return blocks


def _signed_rho(value: Any) -> str:
    return DASH if value is None else f"{float(value):+.2f}"


def verdict_table(data: dict[str, Any]) -> tuple[str, str, list[str], list[list[str]]]:
    verdict, spec = data["verdict"], data["verdict"]["thresholds"]
    rows: list[list[str]] = []
    for code, item in verdict["candidates"].items():
        strong = item["strong_conditions"]
        rows.append([
            code + ("（主候选）" if item["is_primary"] else ""), f"**{item['level']}**", _spread(item["sharpe_range"], "num"),
            DASH if item["above_b_t3"] is None else f"{item['above_b_t3']:+.4f}",
            DASH if item["corr_abs_median"] is None else f"{item['corr_abs_median']:.4f}",
            " / ".join("是" if strong[key] else "否" for key in ("sharpe_ge_1", "above_b_t3", "corr_abs_lt_0.30")),
            "；".join(item["reasons"]) or DASH,
        ])
    survival = verdict["survival"]
    triggers = "无触发" if not survival["triggers"] else "；".join(
        f"`{row['candidate']}` {row['unit']}：{row['rule']}（{_render('pct', row['value']) if row['rule'] != '爆仓（权益 <= 0）' else _num(row['value'], 4)}，门槛 {row['limit']}）"
        for row in survival["triggers"]
    )
    a3 = verdict["b_a3"]
    rows += [
        ["一票否决（Survival Fail）", f"{'未触发' if survival['passed'] else '**触发**'}", "", "", "", "", triggers],
        ["B_A3 盲测净收益（基准档，三个集成组的中位数）", f"**{'<= 0' if not a3['positive'] else '> 0'}**", _render("pct", a3["total_return_median"]), "", "",
         "各组：" + "、".join(f"{unit} {_render('pct', value)}" for unit, value in a3["total_returns"].items()), "Alpha Fail 条件之一"],
        ["单跑 B_T3 的净夏普（基准档）", DASH, _render("num", verdict["b_t3_sharpe"]), "", "", "", "「高于单跑 B_T3」的对照"],
        ["阶段总判决（以主候选为准）", f"**{verdict['stage']}**", "", "", "", "", f"主候选 `{verdict['primary']}` 的级别；三个四支柱候选各判各的"],
    ]
    s, strong, conditional = spec["survival"], spec["strong"], spec["conditional"]
    return (
        "十六、盲测判决（事前锁死的门槛；只用 0.08% 基准档、主计分窗、未四舍五入的数字）",
        f"一票否决：任一候选的任一集成组爆仓（权益 <= 0）、日线最大回撤 > {s['daily_mdd_max']:.0%}，GUARD 候选另加最低保证金率 < {s['guard_min_margin_ratio']:.0%}，"
        f"或账务恒等式误差 > 1e-10。Alpha Fail：四支柱中位净夏普 < {conditional['sharpe_min']:.2f}（或无法定义）或 B_A3 盲测净收益 <= 0。"
        f"Strong Pass：中位净夏普 >= {strong['sharpe_min']:.2f}，且高于单跑 B_T3，且 AI 与规则腿日收益相关性 |ρ| 的中位数 < {strong['corr_abs_max']:.2f}。"
        f"其余满足生存底线且中位净夏普 >= {conditional['sharpe_min']:.2f} 的记 Conditional Pass。"
        "Strong Pass = 证伪「纯过拟合」假设，可进入前向模拟盘；Conditional Pass = 有一定真实 Alpha 但在老周期衰减，需分析亏损来源并下调杠杆后小规模模拟盘观察；"
        "Alpha Fail = 必须停止堆叠当前特征、转向新信息源；Survival Fail = 严禁进入实盘。",
        ["候选 / 项目", "级别", "中位净夏普 [min, max]", "净夏普 − B_T3", "abs(ρ) 中位数", "强通过三项：夏普 ≥ 1.00 / 高于 B_T3 / abs(ρ) < 0.30", "说明"], rows,
    )


def notes_table(data: dict[str, Any]) -> tuple[str, str, list[str], list[str]]:
    rows: list[list[str]] = [
        ["窗口性质", f"实验块 1 与修订 3 在「{qr.WINDOW_LABEL}」上：{data['research_window_note']}。盲测窗是事前锁定、从未检视、从未调参的早期历史数据。"],
        ["主计分窗的指标口径", "全部由本地逐小时账本截到主计分窗的权益路径重算；读入时先用同一条路径在完整回放跨度上复算并与入库汇总逐项核对（必须恰好相等）。"],
        ["B_A3 的训练", "B_A3 的 9 个种子只训练一次（`p12b_blind_b_a3_seeds`，单模型逐种子落盘预测）；B_A3 的集成账本与四个四支柱候选都复用这份预测。"
                        "独立 AI 线的入口只落盘基准档账本，B_A3 其余各档的账本是用同一份集成预测、同一套规则与费率重放后落盘的（基准档与正式运行逐位核对）。"],
        ["B_A3 盲测净收益", "取基准档、主计分窗上三个集成组净收益的中位数（修订 01 没有写明集成组怎么合成一个数）——**口径说明，请研发团队确认**。"],
        ["强通过未全部满足时", "中位净夏普 >= 1.00 但「高于单跑 B_T3」或「abs(ρ) < 0.30」不满足的，按 Conditional Pass 处理（规格书的 Conditional 一栏只写了净夏普区间）"
                              "——**口径说明，请研发团队确认**。"],
        ["可执行起点与顺延", "可执行起点 = 四条腿的月度币池首次全部非空的月份；测试段起点早于它（与样本外起点中的较晚者）的折整折顺延、不计分。"
                            "之后的折里没达到 AI 样本门槛的只如实标注，不构成顺延理由——**口径说明，请研发团队确认**。"],
        ["第 8 折", "2022-11 是只供 FTX 补充观察的截尾折，永不计分；去掉它只影响 FTX 小节——**口径说明，请研发团队确认**。"],
        ["GUARD 取代原动作", "all_perp_deleverage 触发时四条腿等比降杠杆，取代（不是叠加）原先只减半 Carry 的动作——**口径说明，请研发团队确认**。"],
        ["重复单元", "带 AI 腿的候选的重复是 3 个预测集成组（g1 / g2 / g3）；「中位数」一律指跨集成组中位数。"],
        ["不做的事", "不重跑、不重训、不调参；实验块 3（前向观测）本阶段未执行，2026-12-01 起的数据封存，本报告没有读取它们。"],
    ]
    return ("十七、口径说明", "逐条列出本报告里由工程侧确定、需要研发团队确认的口径；其余口径沿用规格书、修订 01 与各场单场汇总。", ["事项", "说明"], rows)


# ======================================================================================
# 抬头、组装与入口
# ======================================================================================
NUMERALS: tuple[str, ...] = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十")


def _renumber(blocks: list[tuple[str, str, list[str], list[list[str]]]]) -> list[tuple[str, str, list[str], list[list[str]]]]:
    """小节序号按实际出现的小节重排（只做某一块时编号仍然连续）；「三之二」这类副表跟着它主表的新序号走。"""
    out, last, count, moved = [], "", 0, {}
    for title, *rest in blocks:
        head, _, tail = title.partition("、")
        if head.endswith("之二"):
            number = f"{moved.get(head[:-2], last)}之二"
        else:
            number = NUMERALS[count] if count < len(NUMERALS) else str(count + 1)
            moved[head], last, count = number, number, count + 1
        out.append((f"{number}、{tail}", *rest))
    return out


def header_lines(data: dict[str, Any]) -> list[str]:
    """报告抬头：窗口性质、Gate 1、数据来源与结论摘要（全部由落盘的数据字典插值，不手写数字）。"""
    lines = ["# 阶段十二-B 横向对比：实盘风控补丁、延迟压测、数据修订敏感性与早期历史盲测判决", ""]
    if "old_window" in data["blocks"]:
        lines.append(f"- 窗口性质（实验块 1 与修订 3）：{data['research_window_note']}。**这些读数只是历史研究对照，不构成验收。**")
    if "blind" in data["blocks"]:
        window, lock = data["window"], data["lock"]
        lines.append(f"- 窗口性质（实验块 2）：{data['blind_note'].removeprefix('窗口性质：')}")
        lines.append(
            f"- 主计分窗：{ar.clock(lock['scoring_start'])} ~ {ar.clock(lock['scoring_end'])} UTC（{lock['n_scored_folds']} 折计分）；"
            f"回放跨度 {ar.clock(window['oos_start'])} ~ {ar.clock(window['replay_end'])}；面板 {window['data_start'][:10]} 起，右端截在 {window['replay_end'][:10]}。"
        )
    lines.append(f"- 生成时间：{data['created_at']}" + ("（**合成行情冒烟**：下面的数字没有实际意义，只说明读取、核对、判决与排版的代码路径跑得通）" if data["smoke"] else ""))
    lines.append(f"- Gate 1（工程与因果硬门槛）：{cp._gate_text(data['gate_1'], data['gate_1_note'])}")
    lines.append(
        "- 数据来源：实验块 1 与修订 3 取自已入库的运行汇总 `reports/joint/<run_id>/summary.json`（修订 3 的 `orig` 两场只写了本地 "
        "`outputs/<run_id>/summary.json`）与已入库的 12-A `Q1` / `Q2`；盲测取自已入库的 `reports/joint/<run_id>/` 与 `reports/indep_ai/<run_id>/` "
        "的汇总、预检锁 `blind_window_lock.json` 与本地逐小时账本 `outputs/<run_id>/`。只读、不重跑、不重训、不调参；本报告没有任何新的回测。"
    )
    lines.append("- 结论摘要：" + "；".join(_summary(data)) + "。")
    lines.append(
        "- 封存：实验块 3（`2026-12-01 ~ 2026-12-12` 首段前向观测）本阶段未执行；`2026-12-01` 起的数据完整封存，本阶段的任何面板、审计与报告都没有读取它们，"
        "留待策略与风控定型后做严格留痕的真前向测试。"
    )
    return lines


def _summary(data: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    if "blind" in data["blocks"]:
        verdict = data["verdict"]
        primary = verdict["candidates"][verdict["primary"]]
        gap = DASH if primary["above_b_t3"] is None else ca._clean(f"{primary['above_b_t3']:+.2f}")
        rho = DASH if primary["corr_abs_median"] is None else f"{primary['corr_abs_median']:.2f}"
        parts.append(
            f"**盲测阶段判决 {verdict['stage']}**（主候选 `{verdict['primary']}`：中位净夏普 {_spread(primary['sharpe_range'], 'num')}"
            f"，对单跑 B_T3 的差 {gap}，|ρ| 中位数 {rho}）"
        )
        parts.append("三个四支柱候选各判各的——" + "、".join(f"`{code}` {item['level']}" for code, item in verdict["candidates"].items()))
        a3 = verdict["b_a3"]
        parts.append(f"B_A3 盲测净收益（基准档，三组中位）{_render('pct', a3['total_return_median'])}（{'> 0' if a3['positive'] else '<= 0，触发 Alpha Fail 条件'}）")
        parts.append("生存底线（爆仓 / 日线最大回撤 > 25% / GUARD 最低保证金率 < 25% / 账务误差）" + ("未被触发" if verdict["survival"]["passed"] else f"**被触发 {verdict['survival']['n_triggers']} 条**"))
    if "old_window" in data["blocks"]:
        sens, rows = data["sensitivity"], {row["code"]: row for row in data["block1"]["rows"]}
        flipped = [f"`{row['code']}` {kind}" for row in sens["rows"] for kind in SENS_KINDS[1:] if row["gate_flips"][kind]]
        parts.append(
            f"修订 3——`orig` 对已入库 12-A 汇总的最大偏差 {_render('sci', sens['max_abs_diff'])}（{sens['n_values_compared']:,} 个数值），"
            + ("整块有效" if sens["passed"] else "**整块作废**")
            + ("；没有变体翻转 Q1 / Q2 的 Gate 3 判定" if not flipped else f"；**翻转 Gate 3 的变体：{'、'.join(flipped)}**")
        )
        for code in ("Q1_GUARD", "Q2_GUARD"):
            row, account, tag = rows[code], rows[code]["account"], rows[code]["base_tag"]
            sharpe, drawdown = row["tiers"][tag]["sharpe"], row["tiers"][tag]["max_drawdown"]
            parts.append(
                f"`{code}`（对 `{row['reference']}`）——盘后 Perp_Gross / Futures_Equity 最高值 {_times(account['max_perp_gross_over_futures_equity']['old'])} → "
                f"{_times(account['max_perp_gross_over_futures_equity']['new'])}，最低期货保证金率 {_pct(account['min_margin_ratio']['old'])} → "
                f"{_pct(account['min_margin_ratio']['new'])}，基准档中位净夏普 {_num(_mid(sharpe['old']))} → {_num(_mid(sharpe['new']))}"
                f"（差 {_metric_delta('num', sharpe['new'], sharpe['old'])}），中位日线最大回撤 {_pct(_mid(drawdown['old']))} → {_pct(_mid(drawdown['new']))}"
                f"；降杠杆触发（集成组里最多的一组）{int(account['deleverage_n_triggers']['new'] or 0)} 次，额外手续费（最多的一组）{_num(account['deleverage_fees_total']['new'], 4)}"
            )
        vfix, tag = rows["Q1_VFIX"], rows["Q1_VFIX"]["base_tag"]
        share_new, share_old = vfix["vol_scale"]["new"]["scaled_share"], vfix["vol_scale"]["old"]["scaled_share"]
        parts.append(
            f"`Q1_VFIX`（对 `Q1`）——基准档中位净夏普 {_num(_mid(vfix['tiers'][tag]['sharpe']['old']))} → {_num(_mid(vfix['tiers'][tag]['sharpe']['new']))}"
            f"（差 {_metric_delta('num', vfix['tiers'][tag]['sharpe']['new'], vfix['tiers'][tag]['sharpe']['old'])}），"
            f"s_vol 被缩放的决策点占比 {_spread(share_old, 'pct')} → {_spread(share_new, 'pct')}"
        )
        for code in ("Q1_LAG1H", "Q2_LAG1H"):
            row, tag = rows[code], rows[code]["base_tag"]
            parts.append(
                f"`{code}`（对 `{row['reference']}`，延迟 1 小时成交）——基准档中位净夏普 {_num(_mid(row['tiers'][tag]['sharpe']['old']))} → "
                f"{_num(_mid(row['tiers'][tag]['sharpe']['new']))}（差 {_metric_delta('num', row['tiers'][tag]['sharpe']['new'], row['tiers'][tag]['sharpe']['old'])}）"
            )
    return parts


def p12b_markdown(data: dict[str, Any], header: list[str]) -> str:
    lines = list(header)
    blocks: list[tuple[str, str, list[str], list[list[str]]]] = []
    if "old_window" in data["blocks"]:
        blocks += [*sensitivity_tables(data["sensitivity"]), *block1_tables(data["block1"])]
    if "blind" in data["blocks"]:
        blocks += [*blind_sections(data), verdict_table(data)]
    blocks.append(notes_table(data))
    for title, note, table_header, rows in _renumber(blocks):
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines.append(ar.md_table(table_header, rows))
    lines.append("")
    return "\n".join(lines)


def build_p12b_comparison(
    root: Path | str = REPO_ROOT, *, home: Path | str | None = None, joint_reports: Path | str | None = None, ai_reports: Path | str | None = None,
    outputs: Path | str | None = None, gate_1: str = "unknown", gate_1_note: str = "", blocks: tuple[str, ...] = BLOCKS,
    registry: dict[str, Any] | None = None, lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只读已落盘的汇总与本地账本，生成阶段十二-B 的横向对比；返回 ``{"markdown", "data"}``，落盘用 :func:`cp.write_report`。

    Args:
        root: 仓库根目录；``home`` / ``joint_reports`` / ``ai_reports`` / ``outputs`` 缺省分别是 ``reports/joint/phase12b_blind_and_risk``、
            ``reports/joint``、``reports/indep_ai`` 与 ``outputs/``（冒烟时指向临时工作区）。
        blocks: 要生成的小节，``old_window``（修订 3 + 实验块 1）与 / 或 ``blind``（盲测与判决）。
        registry / lock: 登记与预检锁；缺省从 ``root`` 读登记、从 ``home`` 读锁（冒烟时必须给入合成日历的登记）。
    """
    if gate_1 not in cp.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {cp.GATE_1_STATUSES}，收到 {gate_1!r}")
    if not blocks or [name for name in blocks if name not in BLOCKS]:
        raise ValueError(f"blocks 只能是 {BLOCKS} 的子集，收到 {blocks!r}")
    root = Path(root)
    registry = registry if registry is not None else pb.load_registry(root)
    home = Path(home) if home is not None else root / pb.REPORT_DIR
    joint_reports = Path(joint_reports) if joint_reports is not None else root / "reports" / "joint"
    ai_reports = Path(ai_reports) if ai_reports is not None else root / "reports" / "indep_ai"
    outputs = Path(outputs) if outputs is not None else root / "outputs"
    data: dict[str, Any] = {
        "created_at": datetime.now(tz=UTC).isoformat(), "gate_1": gate_1, "gate_1_note": gate_1_note, "smoke": registry["smoke"], "blocks": list(blocks),
        "thresholds": {"verdict": registry["verdict"], "feasibility": registry["thresholds"]},
        "research_window_note": qr.research_window_note(
            {"run_id": "p12b_compare", "smoke": False, "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00"}}
        ),
    }
    if "old_window" in blocks:
        if registry["smoke"]:
            raise ValueError("旧窗的小节只读正式落盘的运行汇总，冒烟不生成")
        data["sensitivity"] = sensitivity_block(joint_reports, outputs)
        data["block1"] = block1_block(joint_reports)
    if "blind" in blocks:
        lock = lock if lock is not None else pb.load_lock(home)
        runs = {
            cand["code"]: load_ai_run(cand["run_id"], ai_reports, strict=not registry["smoke"]) if cand["kind"] == "ai_line" else load_joint_run(cand["run_id"], joint_reports, stage=qd.STAGE_P12B)
            for cand in registry["candidates"]
        }
        data["check"] = check_blind_runs(registry, lock, runs, outputs)
        data["window"] = {key: value.isoformat() if isinstance(value, datetime) else value for key, value in registry["window"].items()}
        data["slices"] = [{**piece, "start": piece["start"].isoformat(), "end": piece["end"].isoformat()} for piece in registry["slices"]]
        data["base_tag"] = registry["verdict"]["base_tag"]
        data["lock"] = {key: lock[key] for key in ("created_at", "executable_start", "gated_start", "scoring_start", "scoring_end", "n_scored_folds", "deferred", "caveats", "supplementary", "pool_caps", "pnl_computed")}
        data["lock"]["months"] = lock["months"]
        data["blind_note"] = pb.window_kind(registry, lock)["note"]
        data["candidates"] = {
            cand["code"]: evaluate_candidate(registry, lock, cand, runs[cand["code"]], outputs) for cand in registry["candidates"]
        }
        data["verdict"] = judge(registry, data["candidates"])
    return {"markdown": p12b_markdown(data, header_lines(data)), "data": data}


__all__ = [
    "BLOCK1", "BLOCKS", "SENS_BASE", "SENS_KINDS", "block1_block", "block1_tables", "blind_sections", "build_p12b_comparison", "check_blind_runs",
    "build_p14_t3_guard_comparison", "evaluate_candidate", "evaluate_unit", "header_lines", "judge", "ledger_name", "load_ai_run", "load_joint_run", "p12b_markdown", "pool_check",
    "p14_refusal", "p14_source_verdicts", "read_ledger", "sensitivity_block", "sensitivity_tables", "verdict_table", "window_metrics", "window_path",
]


# ======================================================================================
# 阶段十四-G2：纯规则同风控对照 T3_GUARD（docs/PHASE14_G2_SPEC.md 2.3；只读入库汇总与本地账本）
# ======================================================================================
P14_GUARD_DIR = "reports/joint/phase14_t3_guard"
P14_GUARD_WINDOWS: dict[str, dict[str, Any]] = {
    "dev": {
        "label": "开发对照窗 2023-12 ~ 2026-05（历史研究对照窗的前半段，已被前七阶段反复检视，只是研究对照，不构成验收）",
        "start": "2023-12-01T00:00:00+00:00", "end": "2026-05-31T23:00:00+00:00",
        "rows": (
            ("T3_ASVOL", "p9_ctrl_t3_acct_svol", "reports/portfolio", False),
            ("T3_GUARD", "p14_t3_guard_dev", "reports/joint", False),
            ("Q1_GUARD", "p12b_quad_q1_guard", "reports/joint", True),
        ),
    },
    "blind_early": {
        "label": "早期历史窗 2021-02 ~ 2022-10（阶段十二-B 主计分窗，已检视；本表只是纯规则同风控对照）",
        "start": "2021-02-01T00:00:00+00:00", "end": "2022-10-31T23:00:00+00:00",
        "rows": (
            ("T3_ASVOL", "p12b_blind_t3", "reports/joint", False),
            ("T3_GUARD", "p14_t3_guard_blind_early", "reports/joint", False),
            ("Q1_GUARD", "p12b_blind_q1_guard", "reports/joint", True),
        ),
    },
}
P14_GUARD_BASE = "0.0800%"
P14_SEAL_END = DEV_SEALED_FROM - timedelta(hours=1)  # 2026-05-31 23:00 UTC：本节读本地账本的右端，封存区（2026-06-01 起）一行都不读


def _p14_base_ledger(root: Path, run_id: str, unit: str, *, median: str, joint: bool) -> Path:
    """某重复单元在 0.08% 基准档上的本地逐小时账本（联合层的中位单元是 ``hourly_ledger.csv``，其余写成 ``<组>_hourly_ledger_cost0.0800.csv``）。"""
    folder = Path(root) / "outputs" / run_id
    if not joint or unit == median:
        return folder / "hourly_ledger.csv"
    return folder / f"{unit}_hourly_ledger_cost0.0800.csv"


def _p14_window_stats(ledger: pl.DataFrame, start: datetime, end: datetime, initial_equity: float) -> dict[str, Any]:
    """一段窗口 [start, end] 的绩效与账户极值（与 compare_p12b 同一截窗口径：前值取窗口起点之前最后一个小时的权益）。"""
    path = window_path(ledger, start, end, initial_equity)
    frame = path["frame"]
    if frame.height == 0:
        raise ValueError(f"窗口 {start.isoformat()} ~ {end.isoformat()} 的本地账本没有数据行")
    metrics = window_metrics(path) or {}
    gross = frame.filter(pl.col("perp_gross_notional") > 0.0)["margin_ratio"].drop_nulls().to_numpy()
    gross = gross[np.isfinite(gross)]
    leverage = (frame["perp_gross_notional"] / frame["futures_equity"]).to_numpy()
    return {
        "n_hours": int(frame.height),
        "sharpe": _finite(metrics.get("sharpe")), "max_drawdown": _finite(metrics.get("max_drawdown")),
        "total_return": _finite(metrics.get("total_return")), "ann_vol": _finite(metrics.get("ann_vol")),
        "min_margin_ratio": float(gross.min()) if gross.size else None,
        "max_leverage": float(np.nanmax(leverage)) if leverage.size else None,
    }


def _p14_deleverage_triggers(ledger: pl.DataFrame, trigger_leverage: float) -> int:
    """按引擎的同一规则（``QuadAccount._check_margin_guard``）在一段账本上重数降杠杆触发的小时数：盘后 ``Perp_Gross > 0`` 且
    （保证金率跌破下限 或 ``Perp_Gross / Futures_Equity`` 高于触发线）。"""
    gross, futures = pl.col("perp_gross_notional"), pl.col("futures_equity")
    leverage = pl.when(futures > 0.0).then(gross / futures).otherwise(float("inf"))
    hit = (gross > 0.0) & (pl.col("margin_guard").fill_null(False) | (leverage > float(trigger_leverage)))
    return int(ledger.filter(hit).height)


def p14_source_verdicts(root: Path | str) -> dict[str, dict[str, Any]]:
    """``T3_GUARD`` 对照六个来源的核验判词——:func:`build_p14_t3_guard_comparison` 打开任何入库汇总之前先做，复现用例的装饰器与反例探针用的是
    同一个函数（生产与测试共用这一道边界）。纯规则参照走 :func:`src.indep_ai.compare_p9.rule_source_verdict` 的三道闸（元数据窗口、登记在册、
    文件身份）；联合层五场走同一份元数据核验（入库配置快照登记的数据右端不晚于开发窗右端）。判词只解析配置快照；身份核对先比大小，
    大小相符才读字节算摘要、不解析内容。"""
    return {
        run_id: cp.rule_source_verdict(Path(root), run_id, folder=folder, identity=folder == cp.RULE_DIR)
        for spec in P14_GUARD_WINDOWS.values() for _, run_id, folder, _ in spec["rows"]
    }


def p14_refusal(verdicts: Mapping[str, Mapping[str, Any]]) -> str:
    """没有通过核验的来源（逐个写明判词与原因；空串 = 全部通过）。"""
    return "；".join(f"{run_id}（{verdict['status']}）：{verdict['reason']}" for run_id, verdict in verdicts.items() if verdict["status"] != "within_dev_window")


def _p14_cross_check(
    ledger: pl.DataFrame, full: dict[str, Any], *, metrics: dict[str, Any], daily: dict[str, Any] | None, yearly: list[dict[str, Any]] | None,
    start: datetime, end: datetime, initial_equity: float, label: str,
) -> dict[str, Any]:
    """本地账本与入库汇总的交叉核对（回放窗 ``[start, end]`` 整体在封存起点之前——越过封存起点的来源在 :func:`p14_source_verdicts` 就被拒绝了，
    这里不存在「截到封存线再核对」）；对不上直接报错。基准档指标 ``metrics``（原口径）逐项核对；联合层运行另有逐重复单元的入库逐日收益
    ``daily``，与本地账本的日终权益逐日核对（首日以初始净值为前值）；纯规则运行另有逐年净值 ``yearly``，与本地账本的年末权益逐年核对。"""
    gap = max(_gap(full[key], metrics.get(key)) for key in ("sharpe", "max_drawdown", "total_return", "ann_vol"))
    if gap > 1e-8:
        raise ValueError(f"{label} 的本地账本在回放窗口 {start.date()} ~ {end.date()} 上复算的指标与入库汇总对不上（最大偏差 {gap!r}）")
    out: dict[str, Any] = {"scope": "full_window", "start": start.isoformat(), "end": end.isoformat(), "max_gap": gap, "n_hours": int(full["n_hours"])}
    days = ledger.sort("timestamp").group_by(pl.col("timestamp").dt.date().alias("date"), maintain_order=True).agg(pl.col("equity").last())
    if daily is not None:
        dates = [str(item) for item in daily["dates"]]
        keep = [k for k, item in enumerate(dates) if item <= end.date().isoformat()]
        if len(keep) != days.height or dates[keep[0]] != str(days["date"][0]):
            raise ValueError(f"{label} 的入库逐日收益天数（{len(keep)}）与本地账本（{days.height}）对不上")
        equity = days["equity"].to_numpy()
        mine = np.concatenate([[equity[0] / initial_equity - 1.0], equity[1:] / equity[:-1] - 1.0])
        daily_gap = float(np.max(np.abs(mine - np.asarray([float(daily["returns"][k]) for k in keep]))))
        if daily_gap > 1e-9:
            raise ValueError(f"{label} 的入库逐日收益与本地账本的日终权益对不上（最大偏差 {daily_gap!r}）")
        return out | {"basis": "daily_returns", "n_days": int(days.height), "daily_gap": daily_gap}
    gaps, years = [], [item for item in (yearly or []) if str(item["end_date"])[:10] <= end.date().isoformat()]
    for item in years:  # 纯规则：入库逐年净值 = 年末权益 / 上一年末权益（首个年份以初始净值为前值）
        year = int(item["year"])
        opening, closing = ledger.filter(pl.col("timestamp").dt.year() < year), ledger.filter(pl.col("timestamp").dt.year() == year)
        if closing.height == 0:
            raise ValueError(f"{label} 的本地账本在 {year} 年没有数据行，无法与入库逐年净值核对")
        base = float(opening["equity"].to_numpy()[-1]) if opening.height else initial_equity
        gaps.append(abs(float(item["nav"]) - float(closing["equity"].to_numpy()[-1]) / base))
    if not years:
        raise ValueError(f"{label} 没有整年都在回放窗口之前结束的入库逐年净值可核对")
    yearly_gap = max(gaps)
    if yearly_gap > 1e-6:  # 入库逐年净值只存 6 位小数
        raise ValueError(f"{label} 的入库逐年净值与本地账本的年末权益对不上（最大偏差 {yearly_gap!r}）")
    return out | {"basis": "yearly_nav", "years": [int(item["year"]) for item in years], "yearly_gap": yearly_gap}


def build_p14_t3_guard_comparison(root: Path | str = REPO_ROOT) -> dict[str, Any]:
    """阶段十四-G2 · ``T3_ASVOL`` / ``T3_GUARD`` / ``Q1_GUARD`` 剥离对照（只读入库汇总与本地逐小时账本，不重跑）。

    两个窗口各三行：纯规则 ``T3_ASVOL``（不挂 AI 腿、无保证金警戒）、``T3_GUARD``（同窗开启与 ``Q1_GUARD`` 完全一致的
    ``all_perp_deleverage`` 的纯规则腿）与 ``Q1_GUARD``（规则三腿 + AI 腿 + 同一道警戒）。每格给 0.08% 基准档中位净夏普
    （跨 3 个集成组的中位数 [min, max]）、日线最大回撤、最低保证金率、最高盘后杠杆（Perp_Gross / Futures_Equity）与窗口内降杠杆触发
    次数；另给「纯风控贡献（T3_GUARD − T3_ASVOL）/ AI 腿贡献（Q1_GUARD − T3_GUARD）」的差值表。

    **先核验来源，再打开任何文件**（阶段二十二-FIX 第三轮独立验收）：六个来源逐个过 :func:`p14_source_verdicts`，有一个不通过就抛
    :class:`src.indep_ai.eval_common.SealedSourceError`——登记的数据右端越过 ``2026-05-31`` 的来源含封存期，它的入库汇总与本地账本
    一个字节都不读，也不现场截一段来补证。通过核验的来源，其回放窗整体在封存起点之前：每个单元的数字由本地逐小时账本在窗口上截窗重算
    （前值取窗口起点前最后一小时的权益），账本一律只读到 ``P14_SEAL_END``（2026-05-31 23:00 UTC）——登记在窗内、文件却物理越过封存线的
    账本在这一道被截住，封存区一行都不解析；账本最后一小时必须恰好是登记的回放终点。降杠杆触发次数在账本上按引擎同一规则重数，
    与入库汇总逐项核对。返回 ``{"markdown", "data"}``，``data["sources"]`` 记下每个来源的核验判词（它实际读了什么）。"""
    root = Path(root)
    verdicts = p14_source_verdicts(root)
    if refusal := p14_refusal(verdicts):
        raise cp.SealedSourceError(f"T3_GUARD 对照的来源核验没有通过，入库汇总与本地账本一个都不打开：{refusal}", code="sealed")
    data: dict[str, Any] = {
        "created_at": datetime.now(tz=UTC).isoformat(), "seal_end": P14_SEAL_END.isoformat(), "windows": {}, "notes": [],
        "sources": {run_id: {key: verdict[key] for key in ("status", "config_start", "config_end", "reads")} for run_id, verdict in verdicts.items()},
    }
    sections: list[tuple[str, str, list[str], list[list[str]]]] = []
    for key, spec in P14_GUARD_WINDOWS.items():
        start, end = datetime.fromisoformat(spec["start"]), datetime.fromisoformat(spec["end"])
        rows_out: list[dict[str, Any]] = []
        for label, run_id, folder, joint in spec["rows"]:
            summary = _read_json(root / folder / run_id / "summary.json")
            resolved = yaml.safe_load((root / folder / run_id / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]
            if "carry" in resolved and "account" in resolved["carry"]:
                initial = float(resolved["carry"]["account"]["initial_equity"])
            else:
                initial = float(resolved["trading"]["initial_equity"])
            units = [str(u) for u in summary["units"]] if joint else ["rule"]
            median = str(summary["median_unit"]) if joint else "rule"
            stored_start = datetime.fromisoformat(str(summary["window"]["oos_start"]))
            stored_end = datetime.fromisoformat(str(summary["window"]["oos_end"]))
            if stored_end > P14_SEAL_END:
                raise cp.SealedSourceError(
                    f"{run_id} 的入库汇总登记的回放终点 {summary['window']['oos_end']} 越过封存起点前的最后一小时 {P14_SEAL_END.isoformat()}：不使用", code="late_last_date",
                )
            guard = resolved.get("margin_guard") or {}
            per_unit: dict[str, dict[str, Any]] = {}
            cross: dict[str, Any] = {}
            triggers: dict[str, int] | None = None
            for unit in units:
                path = _p14_base_ledger(root, run_id, unit, median=median, joint=joint)
                if not path.exists():
                    raise FileNotFoundError(f"缺少本地逐小时账本 {path.as_posix()}（不入库明细，须在跑过该场的机器上做横向对比）")
                ledger = read_ledger(path, until=P14_SEAL_END)  # 一律只读到封存起点前最后一小时：封存区的行连解析都不解析
                last = ledger["timestamp"].max() if ledger.height else None
                if last != stored_end:
                    raise ValueError(
                        f"{run_id} {unit} 的本地账本最后一小时 {last.isoformat() if last is not None else '（没有数据行）'} 与入库汇总登记的回放终点 "
                        f"{stored_end.isoformat()} 对不上（账本短了，或长于登记的回放窗）"
                    )
                level = summary["groups"][unit]["levels"][P14_GUARD_BASE] if joint else None
                full = _p14_window_stats(ledger, stored_start, stored_end, initial)
                cross[unit] = _p14_cross_check(
                    ledger, full, metrics=level["metrics"] if joint else summary["metrics"], daily=level["daily"] if joint else None,
                    yearly=None if joint else summary["yearly"], start=stored_start, end=stored_end, initial_equity=initial, label=f"{run_id} {unit}",
                )
                per_unit[unit] = _p14_window_stats(ledger, start, end, initial)
                if guard.get("mode") == "all_perp_deleverage":  # 触发次数在本地账本上重数
                    triggers = {**(triggers or {}), unit: _p14_deleverage_triggers(ledger, guard["trigger_leverage"])}
            if triggers is not None:  # 重数结果与入库汇总逐单元相等
                for unit, count in triggers.items():
                    landed = int((summary["groups"][unit]["levels"][P14_GUARD_BASE]["account"] if joint else summary["account"]).get("deleverage_n_triggers"))
                    if landed != count:
                        raise ValueError(f"{run_id} {unit} 在本地账本上重数的降杠杆触发次数（{count}）与入库汇总（{landed}）对不上")

            def spread(key: str, unit_stats: dict[str, dict[str, Any]] = per_unit) -> dict[str, Any]:
                return _stats([part.get(key) for part in unit_stats.values()])

            row = {
                "label": label, "run_id": run_id, "folder": folder, "joint": joint, "units": units, "median_unit": median,
                "units_stats": per_unit, "stored_window": dict(summary["window"]),
                "cross_check": cross, "ledger_read_until": stored_end.isoformat(),
                "sharpe": spread("sharpe"), "max_drawdown": spread("max_drawdown"),
                "min_margin_ratio": spread("min_margin_ratio"), "max_leverage": spread("max_leverage"),
                "n_deleverage_triggers": None if triggers is None else _stats(list(triggers.values())),
                "deleverage_triggers_by_unit": triggers,
            }
            if joint:  # 入库的四腿损益是整个回放窗的合计：回放窗整体在封存起点之前，才读它
                row["ai_pillars"] = {k: (summary.get("pillars") or {}).get(k) for k in ("cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl", "ai_share_of_pnl")}
            rows_out.append(row)
        data["windows"][key] = {"label": spec["label"], "start": spec["start"], "end": spec["end"], "rows": rows_out}

        table = []
        for row in rows_out:
            trig = row["n_deleverage_triggers"]
            table.append([
                row["label"], f"`{row['run_id']}`", _spread(row["sharpe"], "num"), _spread(row["max_drawdown"], "pct"),
                _spread(row["min_margin_ratio"], "pct"), _spread(row["max_leverage"], "num"),
                "-" if trig is None else _spread(trig, "int"),
            ])
        sections.append((
            f"窗口：{spec['label']}",
            "每格是跨重复单元的中位数 [min, max]（只有 1 个重复单元的运行直接写取值）；最低保证金率 = Futures_Equity / Perp_Gross_Notional "
            "在窗口内（有永续仓位的盘后小时）的最小值；最高盘后杠杆 = Perp_Gross_Notional / Futures_Equity 在窗口内的最大值；降杠杆触发次数"
            "是各重复单元在本地账本上按引擎同一规则重数的触发小时数（`中位 [min, max]`；纯规则基准没有这个机制，记「-」）。绩效数字由本地"
            "逐小时账本在窗口上截窗重算（前值取窗口起点前最后一小时权益），并与入库汇总的基准档数字逐项核对。",
            ["行", "run_id", "0.08% 档中位净夏普", "日线最大回撤", "最低保证金率", "最高盘后杠杆", "降杠杆触发次数"], table,
        ))
        t3, tg, q1 = rows_out

        def paired(key: str, kind: str, rows: tuple[dict[str, Any], ...] = (t3, tg, q1)) -> str:
            a, b, c = (float(r[key]["median"]) if r[key]["median"] is not None else None for r in rows)

            def fmt_d(x: Any, y: Any) -> str:
                if x is None or y is None:
                    return DASH
                return f"{(y - x) * 100:+.2f}%" if kind == "pct" else f"{y - x:+.4f}"

            return f"{fmt_d(a, b)} / {fmt_d(b, c)}"

        diff_rows = [[label, paired(key, kind)] for key, label, kind in (
            ("sharpe", "净夏普", "num"), ("max_drawdown", "日线最大回撤", "pct"),
            ("min_margin_ratio", "最低保证金率", "pct"), ("max_leverage", "最高盘后杠杆", "num"),
        )]
        sections.append((
            "剥离：纯风控贡献（T3_GUARD − T3_ASVOL）/ AI 腿贡献（Q1_GUARD − T3_GUARD）",
            "前者只衡量加入同一道保证金警戒对纯规则三腿的改变，后者衡量在同一账户上再挂 AI 腿的改变；按中位数相减，"
            "回撤与保证金率写作百分点差，夏普与杠杆为绝对差。",
            ["指标", "纯风控 / AI 腿"], diff_rows,
        ))
    data["notes"] = [
        "只读入库汇总与本地逐小时账本，不重跑、不重训、不调参；`T3_GUARD` 在 `T3_ASVOL` 原锁定配置上只加与 `Q1_GUARD` 完全一致的三个 "
        "`carry.account` 保证金键（`margin_guard_mode: all_perp_deleverage`、`deleverage_trigger_leverage: 2.50`、`deleverage_target_leverage: 2.00`），"
        "`ai.enabled: false`。",
        "开发对照窗（2023-12-01 ~ 2026-05-31）= 历史研究对照窗（2023-12 ~ 2026-11）的前半段，与独立 AI 线开发验证窗同右端。来源核验（阶段二十二-FIX）："
        "六个来源在打开任何入库汇总之前先过同一份元数据核验——入库配置快照登记的数据右端不晚于 2026-05-31（纯规则参照另须登记在册、文件身份相符）；"
        "登记右端越过开发窗右端的来源含封存期，一个字节都不读，也不现场截一段来补证。本地账本一律只读到 2026-05-31 23:00 UTC"
        "（登记在窗内、文件却物理越过封存线的账本在这一道被截住），账本最后一小时必须恰好是登记的回放终点；降杠杆触发次数在这一段上重数，"
        "交叉核对用入库汇总里逐集成组的逐日收益（`Q1_GUARD`，与本地账本的日终权益逐日核对）或逐年净值（`T3_ASVOL`，与本地账本的年末权益逐年核对）。",
        "早期历史窗（2021-02-01 ~ 2022-10-31 主计分窗）三个运行的入库回放跨度为 2021-02-01 ~ 2022-11-30（最末一段只供 FTX 补充观察），"
        "本表按主计分窗截到 2022-10-31 23:00 UTC。",
        "开发对照窗里 `T3_GUARD` 的净夏普 / 回撤 / 保证金率 / 杠杆与 `T3_ASVOL` 相同：该窗内纯规则三腿的最高盘后杠杆（2.34×）低于 2.50× 的触发线、最低保证金率（42.77%）高于 30% 的下限，整窗零次触发，"
        "同一道保证金警戒在开发窗里没有介入；早期历史窗里它被触发 4 次（净夏普 1.09 → 1.16，最低保证金率 28.89% → 36.64%），"
        "所以两窗的 `T3_GUARD` 都按同一定义列出。",
        "`Q1_GUARD` 的数字是 3 个集成组的中位数 [min, max]，与纯规则单单元的值不能逐位相减，差值行只用中位数；"
        "降杠杆触发次数由本地账本重数，与入库汇总里各重复单元账户小节的 `deleverage_n_triggers` 逐单元相等（对不上直接报错）。"
        "「纯风控贡献」与「AI 腿贡献」只是算术拆解，不是统计检验，也不构成验收。",
    ]
    lines = [
        "# 阶段十四-G2 · 纯规则同风控对照 `T3_GUARD`（T3_ASVOL vs T3_GUARD vs Q1_GUARD）",
        "",
        "- 生成时间：" + data["created_at"],
        "- 数据来源：只读入库汇总与本地逐小时账本（`reports/portfolio/p9_ctrl_t3_acct_svol/`、`reports/joint/p14_t3_guard_dev/`、"
        "`reports/joint/p14_t3_guard_blind_early/`、`reports/joint/p12b_blind_t3/`、`reports/joint/p12b_quad_q1_guard/`、"
        "`reports/joint/p12b_blind_q1_guard/` 与 `outputs/<run_id>/`）；不重跑、不重训、不调参，没有任何新的回测。",
        "- 来源核验：" + "；".join(f"`{run_id}` {verdict['status']}（登记的数据右端 {verdict['config_end']}）" for run_id, verdict in data["sources"].items()) + "。",
        "- 守则：两个窗口都是历史对照窗，本报告的读数只是研究对照，不构成验收。",
    ]
    for title, note, header_, table_rows in sections:
        lines += ["", f"## {title}", "", note, "", ar.md_table(header_, [[str(c) for c in r] for r in table_rows])]
    lines += ["", "## 口径说明", ""] + [f"- {item}" for item in data["notes"]] + [""]
    return {"markdown": "\n".join(lines), "data": data}
