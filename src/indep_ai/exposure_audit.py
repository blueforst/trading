"""【独立 AI 线 · 阶段十八 P0】执行敞口历史审计与订单复核新基线的三路径对照（只读；docs/PHASE18_REGISTER.md 第 2 节）。

问题：阶段十交易映射先缩放组合目标再逐币决定是否发单，汇总里的 ``max_net_exposure`` 读的是缩放后的**目标**净敞口；一个减仓动作落在
3 个百分点的防抖死区内被取消（旧死区：状态机 ``hold``；阶段十七缩放后死区：``resize`` 被抑制），持仓原样保留，同一决策点的新开仓却按
原目标成交——「真实保留仓位 + 有效订单」这个组合可以突破净敞口上限 / 总名义上限（合成反例：仓库根目录 ``phase17_exposure_repro.py``）。

本模块只读：四组固定预测（G2-0 / M0 / M2 / C0-seq 的集成组级样本外预测）各在三条路径上带敞口追踪重放——旧死区（源运行）、阶段十七
缩放后死区（``p17_db_*``）、缩放后死区 + 订单复核（新基线 ``p18_or_*``）；每条重放先与入库汇总对账再统计。统计口径：每个决策点记
四项组合（约束后目标 / 复核前 = 旧路径这一小时的真实组合 / 复核后 / 真实成交后）与小时末盯市组合；超限 = ``|净敞口| > 净敞口上限`` 或
``总名义 > 总名义上限``（容差 1e-12），超出量用百分点。不重跑训练、不调参、不改任何阈值；报告文字只做插值。
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM
from . import backtester as bt
from . import compare_p9 as c9
from . import eval_common as ec
from . import order_review as orv
from . import pipeline as ai
from . import turnover as tv
from . import universe as un
from .report import fmt, md_table, mult, pct

STAGE = "阶段十八 P0 · 执行敞口核查"
OUT_DIR = "reports/indep_ai/phase18"
REPORT = "exposure_audit"  # reports/indep_ai/phase18/exposure_audit.{md,json}
MODELS: tuple[tuple[str, str, str, str], ...] = (  # (代号, 旧死区 = 源运行, 缩放后死区, 缩放后死区 + 订单复核 = 新基线)
    ("G2-0", "p13a_base", "p17_db_g2_0", "p18_or_g2_0"), ("M0", "p14_g2_p", "p17_db_m0", "p18_or_m0"),
    ("M2", "p15_m2_mlp_384", "p17_db_m2", "p18_or_m2"), ("C0-seq", "p16_c0_seq", "p17_db_c0_seq", "p18_or_c0_seq"),
)
CODES = tuple(code for code, _, _, _ in MODELS)
PATHS = ("old_deadband", "post_scale_deadband", "order_review")
PATH_NAMES: dict[str, str] = {
    "old_deadband": "旧死区（状态机 hold）", "post_scale_deadband": "阶段十七缩放后死区", "order_review": "缩放后死区 + 订单复核（新基线）",
}
PORTFOLIOS: dict[str, str] = {
    "target": "约束后目标", "pre": "复核前（旧路径的真实组合）", "eff": "复核后有效订单组合", "post": "真实成交后", "mtm": "小时末盯市",
}
CAUSES: dict[str, str] = {
    "deadband_filter": "减仓落在死区内被取消（hold / 被抑制的 resize），仓位原样保留",
    "deferred_fill": "缺线合约挂着的指令这一小时成交不了",
    "frozen": "有缺线的冻结仓位计入敞口",
    "additions": "同一决策点有加重违规一侧的新开 / 反手新腿 / 加仓",
    "other": "以上都不是（两次决策之间价格漂移 / 费用让权重变大而约束后目标没变）",
}
WINDOW_NOTE = (
    "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，窗口后段同时是历史研究对照窗，"
    "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。"
)
EXPOSURE_TOL = bt.REVIEW_TOL


def rules_for(base: bt.TradingRules, path: str) -> bt.TradingRules:
    """一条路径的交易规则：``base`` 取新基线配置（缩放后死区与订单复核都开）再按路径关掉后面的开关；主动调仓日历在各条路径上都不开。"""
    if path == "order_review":
        return dataclasses.replace(base, decision_stride_days=1, decision_day_phase=0)
    if path == "post_scale_deadband":
        return dataclasses.replace(base, order_risk_review=False, decision_stride_days=1, decision_day_phase=0)
    if path == "old_deadband":
        return dataclasses.replace(base, deadband_post_scale=False, order_risk_review=False, decision_stride_days=1, decision_day_phase=0)
    raise ValueError(f"未登记的路径：{path!r}")


def over_limit(net: float, gross: float, cap: float | None, limit: float, tol: float = EXPOSURE_TOL) -> tuple[bool, float, float]:
    """``(是否超限, 净敞口超出量的百分点, 总名义超出量的百分点)``。"""
    net_over = max(0.0, abs(net) - cap) if cap is not None else 0.0
    gross_over = max(0.0, gross - limit)
    return (net_over > tol or gross_over > tol), 100.0 * net_over, 100.0 * gross_over


def longest_stretch(flags: Sequence[bool]) -> tuple[int, int, int]:
    """``(为真的个数, 最长连续一段的长度, 最长一段的起点下标)``；没有为真的时候后两项都是 0。"""
    total = best = run = start = best_start = 0
    for k, flag in enumerate(flags):
        if not flag:
            run = 0
            continue
        total += 1
        if run == 0:
            start = k
        run += 1
        if run > best:
            best, best_start = run, start
    return total, best, best_start


def _portfolio_stats(rows: list[dict[str, Any]], name: str, cap: float | None, limit: float) -> dict[str, Any]:
    hits = [over_limit(row[f"{name}_net"], row[f"{name}_gross"], cap, limit) for row in rows]
    return {
        "n_breach": sum(1 for hit, _, _ in hits if hit),
        "max_abs_net": max((abs(row[f"{name}_net"]) for row in rows), default=0.0), "max_gross": max((row[f"{name}_gross"] for row in rows), default=0.0),
        "max_excess_pp_net": max((net for _, net, _ in hits), default=0.0), "max_excess_pp_gross": max((gross for _, _, gross in hits), default=0.0),
    }


def exposure_stats(result: bt.BacktestResult) -> dict[str, Any]:
    """一条账本的敞口统计（只读）：四项组合逐决策 + 小时刻，另加逐小时盯市序列的超限小时数与最长连续超限时长。"""
    assert result.exposure is not None, "敞口统计需要带 ExposureTrace 的重放"
    cap, limit = result.rules.net_exposure_cap, result.rules.max_gross_leverage
    rows = result.exposure.decisions
    hours = result.exposure.frames()["hours"]
    nets, grosses = hours["mtm_net"].to_numpy(), hours["mtm_gross"].to_numpy()
    flags = [over_limit(float(net), float(gross), cap, limit)[0] for net, gross in zip(nets, grosses, strict=True)]
    total, longest, start = longest_stretch(flags)
    first = int(hours["hour_idx"][0]) if hours.height else 0
    net_flags = [abs(float(net)) > cap + EXPOSURE_TOL if cap is not None else False for net in nets]
    gross_flags = [float(gross) > limit + EXPOSURE_TOL for gross in grosses]
    out: dict[str, Any] = {"n_decisions": len(rows), **{name: _portfolio_stats(rows, name, cap, limit) for name in PORTFOLIOS}}
    out["hours"] = {
        "n_hours": int(hours.height), "n_breach": total, "n_breach_net": sum(net_flags), "n_breach_gross": sum(gross_flags),
        "share_breach": (total / hours.height) if hours.height else 0.0, "longest_streak_hours": longest,
        "longest_streak_start": str(result.timestamps[int(hours["hour_idx"][start]) - first]) if longest else None,
        "max_abs_net": float(np.max(np.abs(nets))) if nets.size else 0.0, "max_gross": float(np.max(grosses)) if grosses.size else 0.0,
    }
    fee_room = 2.0 * float(result.cost.fee_one_way)  # 只成交手续费能解释的权重放大：总名义 × 单边费率（留一倍余量）
    fee_only = price_gap = 0
    post_max_net = post_max_gross = 0.0
    for row in rows:  # 决策价上合规、成交后才超限：放大的是「成交后 − 复核后」，不超过手续费能解释的幅度记手续费分母，其余记价格跳动
        if over_limit(row["eff_net"], row["eff_gross"], cap, limit)[0] or not over_limit(row["post_net"], row["post_gross"], cap, limit)[0]:
            continue
        _, net_pp, gross_pp = over_limit(row["post_net"], row["post_gross"], cap, limit)
        post_max_net, post_max_gross = max(post_max_net, net_pp), max(post_max_gross, gross_pp)
        grew = max(row["post_gross"] - row["eff_gross"], abs(row["post_net"]) - abs(row["eff_net"]))
        if grew <= max(row["eff_gross"], 1e-12) * fee_room:
            fee_only += 1
        else:
            price_gap += 1
    out["n_eff_ok_post_breach"], out["n_post_breach_fee_only"], out["n_post_breach_price_gap"] = fee_only + price_gap, fee_only, price_gap
    out["post_breach_max_pp_net"], out["post_breach_max_pp_gross"] = post_max_net, post_max_gross  # 这些超限的最大幅度（百分点）
    out["review"] = None if result.review is None else {key: value for key, value in result.review.items() if key != "rule"}
    out["identity_error"] = float(result.identity_error)
    return out


# --------------------------------------------------------------------------------------
# 复核前超限的原因标记、最差事件与逐笔最大案例
# --------------------------------------------------------------------------------------
TRACE_FIELDS: tuple[str, ...] = (
    "in_pool", "has_score", "score", "w_base", "state_weight", "book_weight", "prev_target", "raw_kind", "raw_weight", "filter_action", "final_kind",
)
CONTRACT_KEYS: tuple[str, ...] = ("symbol", "tradable", "retained_w", "pending_w", "target_w", "pre_label", "pre_w", "order", "order_w", "eff_w", "note")


def contract_rows(result: bt.BacktestResult) -> pl.DataFrame:
    """逐合约明细挂上同一决策点的追踪字段（状态机原始动作、资金费 / 崩盘防线的改写等；只读）。"""
    assert result.exposure is not None and result.decision_trace is not None, "需要带敞口追踪与决策追踪的重放"
    return result.exposure.frames()["contracts"].join(result.decision_trace.select("hour_idx", "symbol", *TRACE_FIELDS), on=["hour_idx", "symbol"], how="left")


def _plain(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def breach_records(result: bt.BacktestResult, name: str = "pre") -> dict[int, dict[str, Any]]:
    """每个在 ``name`` 这一项组合上超限的决策点：超出量（百分点）、原因标记（:data:`CAUSES`）与贡献最大的合约。

    原因标记看逐合约明细：``deadband_filter`` = 有可成交的持仓，约束后目标更轻（需要减仓）却没有发指令；``deferred_fill`` = 有缺线合约
    挂着指令、这一小时成交不了；``frozen`` = 有缺线的冻结仓位计入敞口；``additions`` = 同一决策点有新开 / 反手 / 加仓；都不是记 ``other``。
    一个决策点可以有多个标记。贡献 = 这一项组合里比约束后目标多出来的权重（净敞口超限看重侧，总名义超限看绝对值）。"""
    cap, limit = result.rules.net_exposure_cap, result.rules.max_gross_leverage
    frame = contract_rows(result)
    frame = frame.with_columns((pl.col("pre_w") if name == "pre" else pl.col("eff_w")).alias("w"))
    out: dict[int, dict[str, Any]] = {}
    for row in result.exposure.decisions:
        hit, net_pp, gross_pp = over_limit(row[f"{name}_net"], row[f"{name}_gross"], cap, limit)
        if not hit:
            continue
        part = frame.filter(pl.col("hour_idx") == row["hour_idx"])
        heavy = 1.0 if row[f"{name}_net"] > 0.0 else -1.0
        lighter = (pl.col("target_w").abs() < pl.col("w").abs() - 1e-12) & (pl.col("w") * pl.col("target_w") >= 0.0) & (pl.col("w") != 0.0)
        has_order = pl.col("pre_label").is_not_null() if name == "pre" else pl.col("order").is_not_null()
        issued = pl.col("pre_w") if name == "pre" else pl.col("order_w")
        flags = {
            "deadband_filter": part.filter(lighter & pl.col("tradable") & ~has_order).height > 0,
            "deferred_fill": part.filter(~pl.col("tradable") & has_order).height > 0,
            "frozen": part.filter(~pl.col("tradable") & (pl.col("w") != 0.0)).height > 0,
            "additions": part.filter(has_order & (issued.abs() > pl.col("retained_w").abs() + 1e-12)).height > 0,
        }
        extra = (pl.col("w") - pl.col("target_w")) * heavy if net_pp >= gross_pp else pl.col("w").abs() - pl.col("target_w").abs()
        top = part.with_columns(extra.alias("extra")).sort("extra", descending=True).head(8).to_dicts()
        out[int(row["hour_idx"])] = {
            "net_pp": net_pp, "gross_pp": gross_pp, "max_pp": max(net_pp, gross_pp),
            "flags": [key for key, value in flags.items() if value] or ["other"], "n_contracts": int(part.height),
            "top": [{**{key: _plain(item[key]) for key in CONTRACT_KEYS}, "extra": _plain(item["extra"]), "final_kind": item["final_kind"]} for item in top],
        }
    return out


def worst_events(records: dict[str, dict[str, Any]], times: Callable[[int], str], k: int = 3) -> list[dict[str, Any]]:
    """把 ``{集成组: breach_records 的结果}`` 里超出量最大的 ``k`` 个决策点按从大到小排出来。"""
    events = [
        {"group": group, "hour_idx": hour, "time": times(hour), **{key: value for key, value in item.items() if key != "top"}, "top": item["top"][:5]}
        for group, hours in records.items() for hour, item in hours.items()
    ]
    return sorted(events, key=lambda event: (-event["max_pp"], event["group"], event["hour_idx"]))[:k]


def decision_case(result: bt.BacktestResult, dense: Any, hour_idx: int) -> dict[str, Any]:
    """一个决策点的逐笔明细：四项组合、每个合约的保留仓位 / 状态机原始动作 / 约束后目标 / 最终指令 / 有效权重、这一小时的成交，
    以及之后各决策点的敞口直到连续 3 个决策点合规（最多 12 个）。"""
    assert result.exposure is not None and result.decision_trace is not None
    row = next(item for item in result.exposure.decisions if item["hour_idx"] == hour_idx)
    cap, limit = result.rules.net_exposure_cap, result.rules.max_gross_leverage
    portfolios = {
        name: {"net": _plain(row[f"{name}_net"]), "gross": _plain(row[f"{name}_gross"]), "over": over_limit(row[f"{name}_net"], row[f"{name}_gross"], cap, limit)[0]}
        for name in PORTFOLIOS
    }
    contracts = [
        {key: _plain(item[key]) for key in (*CONTRACT_KEYS, *TRACE_FIELDS)} for item in contract_rows(result).filter(pl.col("hour_idx") == hour_idx).sort("symbol").to_dicts()
    ]
    fills = [
        {"symbol": item["symbol"], "kind": item["kind"], "weight": _plain(item["weight"]), "notional": _plain(item["notional"]), "fee": _plain(item["fee"])}
        for item in result.fills.filter(result.fills["time"] == dense.time_of(hour_idx)).sort("symbol").to_dicts()
    ]
    aftermath: list[dict[str, Any]] = []
    calm = 0
    for later in result.exposure.decisions:
        if later["hour_idx"] <= hour_idx:
            continue
        ok = not over_limit(later["post_net"], later["post_gross"], cap, limit)[0]
        calm = calm + 1 if ok else 0
        if len(aftermath) < 12:
            aftermath.append({
                "time": str(dense.time_of(later["hour_idx"])), "pre_net": _plain(later["pre_net"]), "pre_gross": _plain(later["pre_gross"]),
                "eff_net": _plain(later["eff_net"]), "eff_gross": _plain(later["eff_gross"]), "post_net": _plain(later["post_net"]),
                "post_gross": _plain(later["post_gross"]), "n_compressed": later["n_compressed"], "n_cut": later["n_cut"], "n_forced": later["n_forced"],
                "infeasible": later["infeasible"],
            })
        if calm >= 3 or len(aftermath) >= 12:
            break
    return {
        "hour_idx": int(hour_idx), "time": str(dense.time_of(hour_idx)), "portfolios": portfolios, "n_orders": row["n_orders"],
        "infeasible": row["infeasible"], "n_frozen": row["n_frozen"],
        "counts": {"n_compressed": int(row["n_compressed"]), "n_cut": int(row["n_cut"]), "n_forced": int(row["n_forced"])},  # 订单复核的动作（关闭时全 0）
        "contracts": contracts, "fills": fills, "aftermath": aftermath,
    }


# --------------------------------------------------------------------------------------
# 三条路径的重放（先对账、再统计）与三路径对照
# --------------------------------------------------------------------------------------
KEEP_TRIGGER: tuple[str, ...] = (tv.T_OPEN, tv.T_EXIT, tv.T_REVERSE_CLOSE, tv.T_REVERSE_OPEN, tv.T_REVERSE_CUT, tv.T_RISK_REDUCE, tv.T_EXIT_POOL, tv.T_STALE)
BUCKET_KEYS: tuple[str, ...] = ("n_fills", "n_legs", "notional", "fees", "realized", "share_fees", "median_notional_per_fill")


def landed_summary(root: Path | str, run_id: str) -> dict[str, Any]:
    """一场运行的入库汇总；没有即报错（不补算、不猜）。"""
    path = Path(root) / c9.AI_DIR / run_id / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少已入库汇总：{run_id}（{path}）")
    return json.loads(path.read_text(encoding="utf-8"))


def _stats(values: Sequence[Any]) -> dict[str, Any]:
    clean = [None if value is None or not math.isfinite(float(value)) else float(value) for value in values]
    if not clean or any(value is None for value in clean):
        return {"median": None, "min": None, "max": None, "values": clean}
    return {"median": float(np.median(clean)), "min": min(clean), "max": max(clean), "values": clean}


def landed_performance(summary: dict[str, Any], base_tag: str) -> dict[str, Any]:
    """一场入库运行在基准档上的总览（逐集成组 + 跨组中位数 [min, max]）：净夏普、净年化、日线最大回撤、年化单边换手、手续费、净盈亏、
    毛盈亏（= 净盈亏 + 手续费；初始净值单位，含期末浮动）与汇总里的 ``max_net_exposure`` / ``max_mtm_leverage``。"""
    groups = list(summary["runs"])

    def column(pick: Callable[[Mapping[str, Any]], Any]) -> dict[str, Any]:
        return _stats([pick(summary["runs"][group]["levels"][base_tag]) for group in groups])

    net = [summary["runs"][group]["levels"][base_tag]["pnl"]["net"] for group in groups]
    fees = [summary["runs"][group]["levels"][base_tag]["pnl"]["sum_fees"] for group in groups]
    return {
        "run_id": summary["run_id"], "base_tag": base_tag, "groups": groups,
        "sharpe": column(lambda level: level["metrics"]["sharpe"]), "ann_return": column(lambda level: level["metrics"]["ann_return"]),
        "max_drawdown": column(lambda level: level["metrics"]["max_drawdown"]), "worst_month": column(lambda level: level["metrics"]["worst_month"]),
        "turnover": column(lambda level: 12.0 * float(level["turnover"]["monthly_one_way_turnover"])),
        "fees": _stats(fees), "net": _stats(net), "gross": _stats([n + f for n, f in zip(net, fees, strict=True)]),
        "max_net_exposure": column(lambda level: level.get("max_net_exposure")), "max_mtm_leverage": column(lambda level: level.get("max_mtm_leverage")),
    }


def replay_with_trace(
    dense: Any, pools: Mapping[datetime, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, cost: bt.CostSpec, *, start: datetime, end: datetime,
) -> bt.BacktestResult:
    """一次带敞口追踪与决策追踪的完整逐小时重放（只读；不传给正式账本）。"""
    trace: list[tuple] = []
    exposure = bt.ExposureTrace()
    result = bt.run_backtest(dense, dict(pools), preds, rules, cost, start=start, end=end, decision_trace=trace, exposure_trace=exposure)
    assert result.decision_trace is not None and result.exposure is not None
    return result


def audit_group(
    result: bt.BacktestResult, dense: Any, landed_level: Mapping[str, Any], *, fills: pl.DataFrame | None, ledger: pl.DataFrame | None,
    window: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """一条账本：先与入库汇总 / 本地明细对账（对不上直接报错），再统计敞口、逐决策超限原因与精确费用归因（阶段十六标签的严格口径）。"""
    reconciliation = tv.reconcile(result, landed_level, fills=fills, ledger=ledger, window=window)
    if not reconciliation["passed"]:
        failed = [name for name, item in reconciliation["checks"].items() if not item["ok"]]
        raise ValueError(f"重放与入库汇总对不上（{failed}），不做统计")
    if result.identity_error > 1e-9:
        raise ValueError(f"账务恒等式误差 {result.identity_error:.3e} 超过 1e-9")
    deadband = result.rules.rebalance_deadband
    legs = tv.classify_legs(tv.attach_decisions(tv.split_legs(result.fills), result.decision_trace, dense), deadband=deadband, cancelled_by_scaling=True)
    attribution = tv.aggregate(legs, result.fills, deadband=deadband)
    reduced = result.fills.filter(pl.col("kind") == orv.RISK_REDUCE)
    risk_reduce = {
        "n_fills": int(reduced.height), "notional": float(reduced["notional"].abs().sum()) if reduced.height else 0.0,
        "fees": float(reduced["fee"].sum()) if reduced.height else 0.0,
    }
    if result.review is not None and abs(risk_reduce["fees"] - float(result.review["risk_reduce_fees"])) > 1e-12:
        raise ValueError("risk_reduce 的手续费与账本级汇总对不上（漏记手续费）")
    return {
        "reconciliation": {"passed": True, "n_checks": int(reconciliation["n_checks"]), "missing": reconciliation["missing"]},
        "local_details": {"fills": fills is not None, "ledger": ledger is not None},  # 本地成交 / 账本明细是否也参与了对账
        "n_failed_checks": 0, "exposure": exposure_stats(result), "breaches": breach_records(result, "pre"), "eff_breaches": breach_records(result, "eff"),
        "attribution": {
            "n_fills": attribution["n_fills"], "n_legs": attribution["n_legs"], "fees": attribution["fees"], "identity": attribution["identity"],
            "n_unmatched": attribution["n_unmatched"], "n_label_mismatch": attribution["n_label_mismatch"],
            "by_group": {name: {key: item[key] for key in BUCKET_KEYS} for name, item in attribution["by_group"].items()},
            "by_trigger": {name: {key: item[key] for key in BUCKET_KEYS} for name, item in attribution["by_trigger"].items()},
        },
        "risk_reduce": risk_reduce, "pnl": {key: float(value) for key, value in result.pnl.items()},
        "counts": {key: int(value) for key, value in result.counts.items()},
    }


# --------------------------------------------------------------------------------------
# 逐模型逐路径汇总、三路径的损益差异与放行条件
# --------------------------------------------------------------------------------------
def summarize_path(audits: Mapping[str, Mapping[str, Any]], results: Mapping[str, bt.BacktestResult], dense: Any) -> dict[str, Any]:
    """一条路径上三个集成组的合计 / 中位数 / 最大值：四项组合的超限决策点数与最大超出量、逐小时盯市超限、复核前超限的原因标记、
    最差三个事件与逐笔最大案例；订单复核路径另列复核之后仍有超限（冻结导致无解）的事件与账本级汇总。"""
    groups = list(audits)
    parts = [audits[group] for group in groups]
    decisions = [int(part["exposure"]["n_decisions"]) for part in parts]
    total = sum(decisions)
    out: dict[str, Any] = {"groups": groups, "n_decisions": decisions, "n_decisions_total": total}
    for name in PORTFOLIOS:
        cells = [part["exposure"][name] for part in parts]
        breach = [int(cell["n_breach"]) for cell in cells]
        out[name] = {
            "n_breach": breach, "n_breach_total": sum(breach), "share": (sum(breach) / total) if total else 0.0,
            "max_excess_pp_net": max((cell["max_excess_pp_net"] for cell in cells), default=0.0),
            "max_excess_pp_gross": max((cell["max_excess_pp_gross"] for cell in cells), default=0.0),
            "max_abs_net": max((cell["max_abs_net"] for cell in cells), default=0.0), "max_gross": max((cell["max_gross"] for cell in cells), default=0.0),
        }
    hours = [part["exposure"]["hours"] for part in parts]
    out["hours"] = {
        "n_hours": [int(item["n_hours"]) for item in hours], "n_breach": [int(item["n_breach"]) for item in hours],
        "share_breach": [float(item["share_breach"]) for item in hours], "n_breach_net": [int(item["n_breach_net"]) for item in hours],
        "n_breach_gross": [int(item["n_breach_gross"]) for item in hours], "longest_streak_hours": [int(item["longest_streak_hours"]) for item in hours],
        "longest_streak_start": [item["longest_streak_start"] for item in hours],
        "max_abs_net": max((float(item["max_abs_net"]) for item in hours), default=0.0), "max_gross": max((float(item["max_gross"]) for item in hours), default=0.0),
    }
    causes: dict[str, int] = dict.fromkeys(CAUSES, 0)
    for part in parts:
        for item in part["breaches"].values():
            for flag in item["flags"]:
                causes[flag] += 1
    out["causes"] = causes
    out["n_pre_breach_decisions"] = sum(len(part["breaches"]) for part in parts)
    out["n_eff_ok_post_breach"] = sum(int(part["exposure"]["n_eff_ok_post_breach"]) for part in parts)
    out["n_post_breach_fee_only"] = sum(int(part["exposure"]["n_post_breach_fee_only"]) for part in parts)
    out["n_post_breach_price_gap"] = sum(int(part["exposure"]["n_post_breach_price_gap"]) for part in parts)
    out["post_breach_max_pp_net"] = max((float(part["exposure"]["post_breach_max_pp_net"]) for part in parts), default=0.0)
    out["post_breach_max_pp_gross"] = max((float(part["exposure"]["post_breach_max_pp_gross"]) for part in parts), default=0.0)
    out["attribution"] = _sum_attribution(parts)
    out["risk_reduce"] = {
        "n_fills": sum(int(part["risk_reduce"]["n_fills"]) for part in parts),
        **{key: math.fsum(float(part["risk_reduce"][key]) for part in parts) for key in ("notional", "fees")},
    }
    out["pnl"] = {
        key: _stats([part["pnl"][key] for part in parts]) for key in ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net")
    }
    out["worst_events"] = worst_events({group: audits[group]["breaches"] for group in groups}, lambda hour: str(dense.time_of(hour)))
    worst = out["worst_events"][0] if out["worst_events"] else None
    out["max_case"] = None if worst is None else {
        **decision_case(results[worst["group"]], dense, worst["hour_idx"]), "group": worst["group"], "max_pp": worst["max_pp"], "flags": worst["flags"],
        "net_pp": worst["net_pp"], "gross_pp": worst["gross_pp"],
    }
    reviews = [part["exposure"]["review"] for part in parts]
    out["review"] = None if any(item is None for item in reviews) else {
        key: [int(item[key]) for item in reviews] for key in ("n_pre_breach", "n_eff_breach", "n_infeasible", "n_review_compressed", "n_review_cut", "n_review_forced", "n_risk_reduce")
    }
    if out["review"] is not None:
        out["review"] = {**out["review"], **{f"{key}_total": sum(values) for key, values in out["review"].items()}}
        out["residual_events"] = worst_events({group: audits[group]["eff_breaches"] for group in groups}, lambda hour: str(dense.time_of(hour)))
    return out


def _sum_attribution(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def collapse(table: str) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for part in parts:
            for name, item in part["attribution"][table].items():
                cell = out.setdefault(name, dict.fromkeys(("n_fills", "n_legs", "notional", "fees", "realized"), 0.0))
                for key in cell:
                    cell[key] += float(item[key])
        return out

    by_group, by_trigger = collapse("by_group"), collapse("by_trigger")
    fees = math.fsum(cell["fees"] for cell in by_trigger.values())
    for table in (by_group, by_trigger):
        for cell in table.values():
            cell["share_fees"] = cell["fees"] / fees if fees else 0.0
    return {
        "n_fills": sum(int(part["attribution"]["n_fills"]) for part in parts), "n_legs": sum(int(part["attribution"]["n_legs"]) for part in parts),
        "fees": fees, "n_unmatched": sum(int(part["attribution"]["n_unmatched"]) for part in parts),
        "identity": {key: max(float(part["attribution"]["identity"][key]) for part in parts) for key in ("notional", "fees", "realized")},
        "by_group": by_group, "by_trigger": by_trigger,
    }


def pnl_shift(level_before: Mapping[str, Any], level_after: Mapping[str, Any]) -> dict[str, Any]:
    """两条路径之间一个集成组的损益变化分解：净损益变化 = 费前损益变化 + 旧手续费 − 新手续费（费前损益 = 价格损益 + 资金费 + 期末浮动）。"""
    before, after = level_before["pnl"], level_after["pnl"]
    gross_before = float(before["net"]) + float(before["sum_fees"])
    gross_after = float(after["net"]) + float(after["sum_fees"])
    shift = {
        "net": float(after["net"]) - float(before["net"]), "gross": gross_after - gross_before, "price_pnl": float(after["sum_price_pnl"]) - float(before["sum_price_pnl"]),
        "funding": float(after["sum_funding"]) - float(before["sum_funding"]), "unrealized": float(after["unrealized_end"]) - float(before["unrealized_end"]),
        "fees_before": float(before["sum_fees"]), "fees_after": float(after["sum_fees"]),
    }
    shift["fees_relief"] = shift["fees_before"] - shift["fees_after"]
    shift["residual"] = shift["net"] - (shift["gross"] + shift["fees_relief"])
    return shift


def release_checks(
    tables: Mapping[str, Mapping[str, Any]], shifts: Sequence[Mapping[str, Any]], repro: Mapping[str, Any] | None, *, audits: Mapping[Any, Any] = (),
    gate_1: str = "unknown",
) -> dict[str, Any]:
    """登记的放行条件（docs/PHASE18_REGISTER.md 第 2 节）：任何一项不过，正式模型对比不得启动。``repro`` 是合成复现脚本的结论
    （None = 合成世界 / 冒烟，没有跑脚本：与脚本有关的两项记 None、不计入判定）；``audits`` 是逐集成组的统计（对账与费用恒等式从这里核）；
    「开关关闭逐字节不变 + 补充回归」一项不在重放里核，取调用方如实告知的 Gate 1 结论（unknown 记 None、不计入判定）。"""
    review = [tables[code]["order_review"] for code in tables]
    avoidable = [int(table["eff"]["n_breach_total"]) - int(table["review"]["n_infeasible_total"]) for table in review]
    fee_identity = max((float(part["attribution"]["identity"]["fees"]) for part in audits.values()), default=0.0)
    n_checks = sum(int(part["reconciliation"]["n_checks"]) for part in audits.values())
    checks: dict[str, Any] = {
        "eight_cases_compliant": {"passed": None if repro is None else (repro["review_exit"] == 0 and "8 例中突破上限的 0 例" in repro["review_text"])},
        "compat_keeps_the_failures": {"passed": None if repro is None else (repro["compat_exit"] == 1 and "8 例中突破上限的 5 例" in repro["compat_text"])},
        "avoidable_breaches_zero": {"passed": sum(avoidable) == 0, "avoidable_per_model": dict(zip(CODES, avoidable, strict=True))},
        "no_missed_fees": {"passed": fee_identity <= 1e-12, "max_identity_error": fee_identity},
        "ledgers_reconciled": {"passed": True, "n_checks": n_checks},
        "pnl_shift_explained": {
            "passed": all(abs(float(item["residual"])) <= 1e-9 for item in shifts), "max_residual": max((abs(float(item["residual"])) for item in shifts), default=0.0),
        },
        "default_off_and_regression": {"passed": None if gate_1 == "unknown" else gate_1 == "passed", "gate_1": gate_1},
    }
    synthetic = repro is None  # 合成世界：与复现脚本有关的两项按设计不判定，不算待定
    pending = [name for name, value in checks.items() if value["passed"] is None and not (synthetic and name in ("eight_cases_compliant", "compat_keeps_the_failures"))]
    failed = [name for name, value in checks.items() if value["passed"] is False]
    verdict = "failed" if failed else ("pending" if pending else "passed")  # 有未判定项时不叫「全部通过」
    return {
        "checks": checks, "verdict": verdict, "passed": verdict == "passed", "pending": pending, "failed": failed,
        "n_infeasible_per_model": [int(table["review"]["n_infeasible_total"]) for table in review],
    }

# --------------------------------------------------------------------------------------
# 报告：真实数据（十二场入库运行）或合成世界（冒烟 / 测试注入）
# --------------------------------------------------------------------------------------
BOOT: dict[str, Any] = {"block_days": 10, "n_boot": 10_000, "seed": 20261215, "confidence": 0.9}


def real_replays(root: Path) -> dict[str, Any]:
    """十二场入库运行的配置 → 稠密面板只装一次 → 逐模型逐路径逐集成组带敞口追踪与决策追踪重放 → 逐条先对账再统计。
    返回 ``{"dense", "groups", "base_tag", "audits", "results", "landed", "frames", "window"}``；任何一条对不上直接报错。"""
    configs: dict[str, Any] = {}
    missing = [run_id for _, *runs in MODELS for run_id in runs if not (root / c9.AI_DIR / run_id / "summary.json").exists()]
    if missing:
        raise FileNotFoundError(f"缺少已入库汇总：{', '.join(missing)}（十二场运行必须齐全，不补算、不猜）")
    for code, _, _, review in MODELS:
        snapshot = yaml.safe_load((root / c9.AI_DIR / review / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        configs[code] = ai.load_params(snapshot)
    first = configs[CODES[0]]
    for code in CODES:  # 四场的面板、切分、币池规则、成本档与集成组必须一致（只差模型与预测）
        other = configs[code]
        if (other.panel_dir, other.data_start, other.data_end, other.folds, other.universe, other.cost, other.repetitions) != (
            first.panel_dir, first.data_start, first.data_end, first.folds, first.universe, first.cost, first.repetitions
        ):
            raise ValueError(f"{code} 的面板 / 切分 / 币池规则 / 成本档 / 集成组与 {CODES[0]} 不一致，不能同台对照")
        if not (other.rules.deadband_post_scale and other.rules.order_risk_review) or other.rules.decision_stride_days != 1:
            raise ValueError(f"{code} 的新基线配置必须打开缩放后死区与订单复核、关闭主动调仓日历")
    dense = tv.load_dense(first.panel_dir, first.data_start, first.data_end, sealed_from=DEV_SEALED_FROM)
    folds = ai.build_folds(first.folds)
    pools = un.monthly_pools(dense, first.folds.fit_start, first.folds.oos_end, first.universe).pools
    start, end, base = folds[0].test_start, folds[-1].test_end, first.cost.base_tag
    audits: dict[tuple[str, str, str], dict[str, Any]] = {}
    results: dict[tuple[str, str, str], bt.BacktestResult] = {}
    frames: dict[tuple[str, str, str], dict[str, pl.DataFrame]] = {}
    landed: dict[tuple[str, str], dict[str, Any]] = {}
    for code, source, post_scale_run, review_run in MODELS:
        params = configs[code]
        for path, run_id in zip(PATHS, (source, post_scale_run, review_run), strict=True):
            summary = landed_summary(root, run_id)
            if str(summary["window"]["oos_start"])[:16] != start.isoformat()[:16] or str(summary["window"]["oos_end"])[:16] != end.isoformat()[:16]:
                raise ValueError(f"{run_id} 的样本外窗口与 21 折开发验证窗不一致：{summary['window']}")
            landed[(code, path)] = summary
            run_dir = Path(params.output_dir) / run_id
            for rep in params.repetitions:
                preds = tv.load_group_predictions(run_dir / f"predictions_{rep}.parquet", dense)
                result = replay_with_trace(dense, pools, preds, rules_for(params.rules, path), params.cost.levels[base], start=start, end=end)
                fills, ledger = tv.read_local_details(run_dir, rep)
                key = (code, path, rep)
                audits[key] = audit_group(result, dense, summary["runs"][rep]["levels"][base], fills=fills, ledger=ledger, window=summary["window"])
                results[key] = result
                frames[key] = result.exposure.frames()  # type: ignore[union-attr]
    return {
        "dense": dense, "groups": list(first.repetitions), "base_tag": base, "audits": audits, "results": results, "landed": landed, "frames": frames,
        "window": {"oos_start": start.isoformat(), "oos_end": end.isoformat(), "n_folds": len(folds)},
    }


def repro_verdict(root: Path) -> dict[str, Any]:
    """仓库根目录的合成复现脚本：兼容模式（``--check``）必须照旧返回 1 并复现任务书的失败样例；订单复核打开（``--review``）8 例全部合规、返回 0。"""
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

    def run(flag: str) -> dict[str, Any]:
        done = subprocess.run([sys.executable, "phase17_exposure_repro.py", flag], capture_output=True, text=True, encoding="utf-8", cwd=root, env=env, check=False)
        if done.returncode not in (0, 1) or "Traceback" in done.stderr:  # 复核脚本的退出码只有 0（全部合规）/ 1（有突破）；2 = 开关缺失，同样算异常
            raise RuntimeError(f"phase17_exposure_repro.py {flag} 异常退出（{done.returncode}）：{done.stderr[-800:]}")
        return {"exit": done.returncode, "text": done.stdout.strip()}

    compat, review = run("--check"), run("--review")
    if "订单复核打开" not in review["text"]:  # 脚本没跑到复核那一段：不能当成「不合规」糊弄过去
        raise RuntimeError(f"phase17_exposure_repro.py --review 没有给出复核结论（退出码 {review['exit']}）：{review['text'][-400:]}")
    return {"compat_exit": compat["exit"], "compat_text": compat["text"], "review_exit": review["exit"], "review_text": review["text"]}


def _series(level: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    return list(level["daily_dates"]), [float(value) for value in level["daily_returns"]]


def build_audit_report(
    root: Path | str | None = None, *, bundle: dict[str, Any] | None = None, repro: Mapping[str, Any] | None = None, created_at: datetime | None = None,
    gate_1: str = "unknown", gate_1_note: str = "",
) -> dict[str, Any]:
    """只读生成 P0 工程报告，返回 ``{"markdown", "data"}``。``bundle`` 给出时（合成世界 / 测试注入）不读磁盘；否则从 ``root`` 装载十二场
    入库运行、逐条带追踪重放（先对账再统计），并跑一遍仓库根目录的合成复现脚本。不重跑训练、不调参、不改任何阈值。"""
    if gate_1 not in c9.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {c9.GATE_1_STATUSES}，收到 {gate_1!r}")
    if bundle is None:
        root = Path(c9.REPO_ROOT if root is None else root)
        bundle = real_replays(root)
        repro = dict(repro_verdict(root))
    dense, audits, landed, results, groups, base = bundle["dense"], bundle["audits"], bundle["landed"], bundle["results"], bundle["groups"], bundle["base_tag"]
    tables = {
        code: {
            path: summarize_path({rep: audits[(code, path, rep)] for rep in groups}, {rep: results[(code, path, rep)] for rep in groups}, dense)
            for path in PATHS
        }
        for code in CODES
    }
    performance = {code: {path: landed_performance(landed[(code, path)], base) for path in PATHS} for code in CODES}
    shifts: dict[str, Any] = {}
    boot: dict[str, Any] = {}
    for code in CODES:
        shifts[code], boot[code] = {}, {}
        for rep in groups:
            old, scaled, review = (landed[(code, path)]["runs"][rep]["levels"][base] for path in PATHS)
            shifts[code][rep] = {"old_to_post_scale": pnl_shift(old, scaled), "post_scale_to_review": pnl_shift(scaled, review)}
        n_days = min(len(landed[(code, path)]["runs"][rep]["levels"][base]["daily_returns"]) for path in PATHS for rep in groups)
        for metric in ("sharpe", "total_return"):
            boot[code][metric] = None if n_days < 3 * int(BOOT["block_days"]) else ec._paired_boot(
                {rep: _series(landed[(code, "order_review")]["runs"][rep]["levels"][base]) for rep in groups},
                {rep: _series(landed[(code, "post_scale_deadband")]["runs"][rep]["levels"][base]) for rep in groups},
                metric=metric, **BOOT,
            )
    flat = [item for model in shifts.values() for pair in model.values() for item in pair.values()]
    release = release_checks(tables, flat, repro, audits=audits, gate_1=gate_1)
    # 逐笔最大案例：两条旧路径上超出量（净 / 总名义超出量的较大者）最大的一个决策点，连同同一时点在订单复核重放里的处理
    picks = [
        (row["max_case"]["max_pp"], row["max_case"], code, path)
        for code in CODES for path in PATHS[:2] if (row := tables[code][path])["max_case"] is not None
    ]
    case = None
    if picks:
        _, worst, code, path = max(picks, key=lambda item: item[0])
        case = {"code": code, "path": path, "old": worst, "review": decision_case(results[(code, "order_review", worst["group"])], dense, worst["hour_idx"])}
    data: dict[str, Any] = {
        "created_at": (created_at or datetime.now(timezone.utc)).isoformat(), "gate_1": gate_1, "gate_1_note": gate_1_note, "stage": STAGE,
        "switch": "order_risk_review", "rule": bt.ORDER_REVIEW_RULE, "net_exposure_cap": float(results[(CODES[0], PATHS[0], groups[0])].rules.net_exposure_cap),
        "max_gross_leverage": float(results[(CODES[0], PATHS[0], groups[0])].rules.max_gross_leverage), "tol": bt.REVIEW_TOL,
        "window": bundle["window"], "window_note": WINDOW_NOTE, "codes": list(CODES), "paths": list(PATHS), "path_names": PATH_NAMES,
        "portfolios": PORTFOLIOS, "causes": CAUSES, "groups": groups, "base_tag": base, "models": [list(item) for item in MODELS], "case": case,
        "repro": None if repro is None else dict(repro), "smoke": repro is None, "tables": tables, "performance": performance, "shifts": shifts,
        "bootstrap": boot, "boot": BOOT, "release": release,
        "n_reconciliation_checks": sum(int(part["reconciliation"]["n_checks"]) for part in audits.values()), "caveats": list(CAVEATS),
    }
    data["answers"] = audit_answers(data)
    return {"markdown": render_audit_markdown(data), "data": data, "frames": bundle["frames"]}


CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——验收口径与几处工程侧取的口径：",
    "① 超限在**决策价、决策权益**上判定：每个决策点记四项组合（约束后目标 / 复核前 = 旧路径这一小时的真实组合 / 复核后有效订单组合 / 真实成交后），"
    "另记小时末盯市组合；超限 = |净敞口| > 净敞口上限 或 总名义 > 总名义上限（容差 1e-12），超出量用百分点。「真实成交后」的超出含手续费造成的分母变化"
    "（成交名义 × 0.08%）与开盘价相对最后有效价的跳动，这两项不回填到事前决策，单列不计入「可避免的超限」。",
    "② 缺线的冻结仓位按「现在的保留仓位」与「指令成交后」两者里更重的那个计入敞口（平仓 / 减仓单排队、按保留仓位计；同向加仓与反手的新腿按目标计）；"
    "只靠可成交仓位减不到上限以内即无解：只禁止加重风险的新增、不做部分减仓，成交后仍超限的那一部分全部归在这里。",
    "③ 复核前超限的原因标记是逐合约明细的机械判读，一个决策点可以有多个标记；「减仓落在死区内被取消」= 有可成交的持仓、约束后目标更轻却没有发指令"
    "（旧死区：状态机 hold；缩放后死区：被抑制的 resize）——只要第 2.1 节实测的「约束后目标超限」是 0，每一次复核前超限就都是「原本合规、被取消 / 顺延的指令"
    "让它超限」；不是 0 时首页 ① 会另行提示。",
    "④ 逐小时盯市序列含非决策小时的价格漂移：两次决策之间权重随价格变化，下一决策点账户级约束会把目标缩回去、但减仓落在死区内就不发指令。",
    "⑤ 费用归因沿用阶段十六的标签与阶段十七的精确分类（`cancelled_by_scaling=True`）；订单复核新增两个标签：「风险减仓 · 订单复核」「反手 · 新腿被订单复核压到 0」，"
    "前者归强制退出组、手续费在汇总里另列。毛盈亏 = 净盈亏 + 手续费（初始净值单位，含期末浮动）；年化单边换手 = 12 × 月度单边换手，取跨集成组中位数。",
    "⑥ 三条路径两两之间的损益变化按「净损益变化 = 费前损益变化 + 旧手续费 − 新手续费」分解并核对到 1e-9（费前损益 = 价格损益 + 资金费 + 期末浮动）；"
    "净夏普差与复利净收益差的 90% 区间是 10 天循环区块 × 10,000 次 × 种子 20261215 的配对 Bootstrap（订单复核对缩放后死区，逐集成组中位数之差）。",
    "⑦ 汇总里的 `max_net_exposure` 仍读约束后的目标净敞口（P0 的根因）：为了历史报告逐字节复现本轮不改，订单复核打开时汇总另带 `order_review` 块"
    "（复核前 / 后的超限决策点数与最大敞口）；逐决策四项组合只在本地敞口追踪与这份报告里。",
    "⑧ `trading.order_risk_review` 默认关闭：关闭时账本、成交、决策追踪与配置快照逐字节不变（`tests/test_phase17_eng_fix.py` 的黄金摘要与"
    " `tests/test_phase18_order_review.py`）；带订单复核的新基线 `p18_or_*` 只多这一个开关、复用同一组预测。是否把它设为新默认、现役冠军是否换账本，"
    "留研发团队裁定。封存盲测集（2026-06-01 起）一个字节都没有读。",
)


def audit_answers(data: dict[str, Any]) -> dict[str, str]:
    """首页直答（纯函数；文字里的数全部来自 ``data``，不手打）。"""
    tables, release = data["tables"], data["release"]
    old = [tables[code][path] for code in data["codes"] for path in ("old_deadband", "post_scale_deadband")]
    decisions = sum(table["n_decisions_total"] for table in old)
    breach = sum(table["pre"]["n_breach_total"] for table in old)
    hours = sum(sum(table["hours"]["n_breach"]) for table in old)
    hour_total = sum(sum(table["hours"]["n_hours"]) for table in old)
    longest = max(max(table["hours"]["longest_streak_hours"]) for table in old)
    answers: dict[str, str] = {}
    target_breach = sum(int(table["target"]["n_breach_total"]) for table in old)
    worst_net = max(float(table["pre"]["max_excess_pp_net"]) for table in old)
    worst_gross = max(float(table["pre"]["max_excess_pp_gross"]) for table in old)
    answers["old_paths"] = (
        f"两条旧路径上，{len(old)} 条基准档账本共 {decisions:,} 个决策点，复核前（= 旧路径这一小时的真实组合）超限 {breach:,} 次"
        f"（{pct(breach / decisions) if decisions else 'n/a'}）：旧死区 {sum(table['pre']['n_breach_total'] for table in old[::2]):,} 次、缩放后死区 "
        f"{sum(table['pre']['n_breach_total'] for table in old[1::2]):,} 次；最大超出 净 {worst_net:.2f} / 总名义 {worst_gross:.2f} 个百分点（各取两条旧路径上的最大值）。"
        f"逐小时盯市超限 {hours:,} / {hour_total:,} 小时（{pct(hours / hour_total) if hour_total else 'n/a'}），最长连续 {longest} 小时。"
        + (
            "汇总里的约束后目标在这些决策点上实测超限 0 次——复核前超限全部来自被取消 / 顺延的指令与新成交的组合。"
            if target_breach == 0 else
            f"注意：约束后目标本身在这些决策点上实测超限 {target_breach:,} 次（账户级约束没有完全保证），复核前超限不全是被取消 / 顺延的指令造成的。"
        )
    )
    cause_of = [table["causes"] for table in old]
    answers["causes"] = (
        "复核前超限的决策点按原因标记（可多标）："
        + "、".join(
            f"「{CAUSES[key].split('（')[0]}」{sum(item[key] for item in cause_of):,} 次" for key in ("deadband_filter", "deferred_fill", "frozen", "additions", "other")
        )
        + f"。决策价上合规、成交后才超限 {sum(table['n_eff_ok_post_breach'] for table in old):,} 次，其中手续费让权益略降造成的 "
        f"{sum(table['n_post_breach_fee_only'] for table in old):,} 次、开盘价相对最后有效价跳动造成的 "
        f"{sum(table['n_post_breach_price_gap'] for table in old):,} 次（单列，不计入可避免的超限）。"
    )
    review = [tables[code]["order_review"] for code in data["codes"]]
    forced = sum(int(table["risk_reduce"]["n_fills"]) for table in review)
    fees = sum(table["attribution"]["fees"] for table in review)
    reduce_fees = sum(table["risk_reduce"]["fees"] for table in review)
    answers["review"] = (
        f"订单复核打开后，有效订单组合超限 {sum(table['eff']['n_breach_total'] for table in review):,} 次，其中冻结仓位导致无解 "
        f"{sum(table['review']['n_infeasible_total'] for table in review):,} 次；可避免的超限 "
        f"{sum(value for value in release['checks']['avoidable_breaches_zero']['avoidable_per_model'].values()):,} 次。压缩新增 "
        f"{sum(table['review']['n_review_compressed_total'] for table in review):,} 笔、撤销 {sum(table['review']['n_review_cut_total'] for table in review):,} 笔、"
        f"必要减仓 {sum(table['review']['n_review_forced_total'] for table in review):,} 笔（成交 {forced:,} 笔、手续费 {reduce_fees:.4f}，占新基线手续费合计 "
        f"{pct(reduce_fees / fees) if fees else 'n/a'}）。{release_verdict_text(release)}"
    )
    cells = []
    for code in data["codes"]:
        perf = data["performance"][code]
        triple = [perf[path] for path in data["paths"]]
        sharpes = " → ".join(fmt(item["sharpe"]["median"], 3) for item in triple)
        boot = data["bootstrap"][code]["sharpe"]
        interval = "n/a" if boot is None else f"{boot['point']:+.3f}，90% 区间 [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]{'，不含 0' if boot['excludes_zero'] else '，含 0'}"
        cells.append(
            f"`{code}` 净夏普中位数 {sharpes}（订单复核对缩放后死区 {interval}），手续费 {fmt(triple[1]['fees']['median'], 4)} → {fmt(triple[2]['fees']['median'], 4)}，"
            f"净盈亏 {fmt(triple[1]['net']['median'], 4)} → {fmt(triple[2]['net']['median'], 4)}"
        )
    answers["performance"] = "三条路径（旧死区 → 缩放后死区 → 缩放后死区 + 订单复核；0.08% 档、跨集成组中位数）：" + "；".join(cells) + "。"
    infeasible = sum(release["n_infeasible_per_model"])
    answers["recommendation"] = (
        "`trading.order_risk_review` 默认保持关闭（与事前登记一致），带订单复核的 `p18_or_*` 作为三条路径的参照基线锁定。是否把它设为新默认由研发团队"
        f"裁定，裁定时请连同这几件事一起读：(a) 旧路径的超限是系统性的——{len(old)} 条账本里 {sum(1 for table in old if table['pre']['n_breach_total'])} 条出现过复核前超限；"
        f"(b) 打开后的代价是 {forced:,} 笔穿过死区的必要减仓（手续费 {reduce_fees:.4f}）与被压缩 / 撤销的新增，净绩效的变化见上面的配对区间；"
        f"(c) 仍有 {infeasible:,} 个决策点因冻结仓位无解、成交后继续超限，这部分不是执行层能消除的。"
    )
    return answers


def _mark(ok: bool | None, synthetic: bool = False) -> str:
    if ok is None:
        return "n/a（合成世界）" if synthetic else "未判定（Gate 1 未告知）"
    return "通过" if ok else "未通过"


def release_verdict_text(release: Mapping[str, Any]) -> str:
    """停止条件的结论文字：全部通过 / 没有全部通过 / 已判定的全部通过但 Gate 1 未告知（待定，不构成放行）。"""
    if release["verdict"] == "passed":
        return "放行条件全部通过，正式模型对比可以继续。"
    if release["verdict"] == "failed":
        return "至少一项没有通过——正式模型对比不得启动，先处理未通过项。"
    return "已判定的放行条件全部通过；但 Gate 1（开关关闭逐字节不变 + 补充回归）还没有如实告知，放行结论待定——正式模型对比要等 Gate 1 告知为通过之后才能启动。"


def render_audit_markdown(data: dict[str, Any]) -> str:
    """工程报告（Markdown）。全部数字来自 ``data``。"""
    answers = data["answers"]
    lines: list[str] = [
        f"# {STAGE}：订单复核（`trading.order_risk_review`）的历史审计与新基线", "",
        f"- 生成时间：{data['created_at'][:19].replace('T', ' ')} UTC ｜ 阶段：{data['stage']} ｜ 开关：`{data['switch']}`（默认关闭）",
        f"- 窗口：{data['window']['oos_start'][:10]} ~ {data['window']['oos_end'][:10]}（{data['window'].get('n_folds', '-')} 折）；净敞口上限 {data['net_exposure_cap']:.2f}、"
        f"总名义上限 {data['max_gross_leverage']:.2f}、容差 {data['tol']:g}；成本档：{data['base_tag']} 基准档；集成组：{'、'.join(data['groups'])}",
        f"- Gate 1（pytest 全绿 + Ruff 零新增告警）：{data['gate_1']}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}",
        "- 数据来源：十二场入库运行的汇总与本地基准档明细；四组固定预测各在三条路径上带敞口追踪重放，逐条先与入库汇总对账再统计。不重跑训练、不调参、不改任何阈值。",
        f"- 性质：{'合成世界（冒烟，数字无实际意义）' if data['smoke'] else '开发验证窗上的只读审计'}。{data['window_note']}", "",
        "## 0. 首页直答", "",
        f"① 两条旧路径上超限有多严重：{answers['old_paths']}", "",
        f"② 超限从哪来：{answers['causes']}", "",
        f"③ 订单复核之后：{answers['review']}", "",
        f"④ 三条路径的绩效与费用：{answers['performance']}", "",
        f"⑤ 建议：{answers['recommendation']}", "",
        "## 1. 缺陷与合成复现", "",
        "根因：阶段十交易映射先缩放组合目标、再逐币决定是否发单；一个减仓动作落在 3 个百分点的防抖死区内被取消（旧死区：状态机 `hold`；阶段十七缩放后死区："
        "`resize` 被抑制），持仓原样保留，同一决策点的新开仓却按原目标成交。汇总里的 `max_net_exposure` 读的是缩放后的目标净敞口，看不到这件事。", "",
    ]
    lines += _repro_lines(data)
    lines += ["## 2. 历史审计：两条旧路径上的超限", "", _exposure_table(data), "", _cause_table(data), "", _events_table(data), ""]
    lines += _case_lines(data)
    lines += ["## 4. 三条路径对照（同一组预测，只换执行规则）", "", _performance_table(data), "", _review_action_table(data), "", _shift_table(data), ""]
    lines += ["## 5. 精确费用归因（新基线；阶段十六标签 + 阶段十七精确分类）", "", _fee_table(data), ""]
    lines += ["## 6. 放行条件核对与停止条件", "", _release_table(data), ""]
    lines += ["## 7. 口径说明", "", *(f"- {item}" for item in data["caveats"]), ""]
    return "\n".join(lines)


def _repro_lines(data: dict[str, Any]) -> list[str]:
    repro = data["repro"]
    if repro is None:
        return ["合成世界（冒烟）：仓库根目录的合成复现脚本 `phase17_exposure_repro.py` 不在这里运行；真实数据的报告在这一节嵌入它的输出。", ""]
    return [
        "仓库根目录的 `phase17_exposure_repro.py`：任务书的四种合成场景 × 两种旧死区设置。兼容模式 `--check`（订单复核关闭）必须照旧返回 1、"
        f"保留任务书的失败样例；本次退出码 {repro['compat_exit']}。", "", "```text", repro["compat_text"], "```", "",
        f"订单复核打开 `--review`：新开关的独立测试入口要求 8 例全部合规、退出码 0；本次退出码 {repro['review_exit']}。", "",
        "```text", repro["review_text"], "```", "",
    ]


def _count_share(part: int, whole: int) -> str:
    return f"{part:,}（{pct(part / whole) if whole else 'n/a'}）"


def tables_row(data: dict[str, Any], code: str, path: str) -> dict[str, Any]:
    return data["tables"][code][path]


def _exposure_table(data: dict[str, Any]) -> str:
    header = (
        "模型", "路径", "决策点数", "复核前超限 数（占比）", "其中减仓被死区取消", "复核前最大超出 百分点 净 / 总",
        "成交后才超限（决策价合规）数，其中 手续费分母 / 价格跳动", "成交后超出 最大 百分点 净 / 总", "约束后目标超限 数",
        "复核后有效订单组合超限", "盯市超限小时 数（占比）", "最长连续 小时", "盯市最大 净敞口绝对值 / 总名义",
    )
    rows = []
    for code in data["codes"]:
        for path in data["paths"]:
            table = tables_row(data, code, path)
            hours = table["hours"]
            rows.append((
                code, data["path_names"][path], f"{table['n_decisions_total']:,}", _count_share(table["pre"]["n_breach_total"], table["n_decisions_total"]),
                f"{table['causes']['deadband_filter']:,}", f"{table['pre']['max_excess_pp_net']:.2f} / {table['pre']['max_excess_pp_gross']:.2f}",
                f"{table['n_eff_ok_post_breach']:,}（{table['n_post_breach_fee_only']:,} / {table['n_post_breach_price_gap']:,}）",
                f"{table['post_breach_max_pp_net']:.2f} / {table['post_breach_max_pp_gross']:.2f}", f"{table['target']['n_breach_total']:,}",
                f"{table['eff']['n_breach_total']:,}", _count_share(sum(hours["n_breach"]), sum(hours["n_hours"])),
                f"{max(hours['longest_streak_hours']):,}", f"{hours['max_abs_net']:.4f} / {hours['max_gross']:.4f}",
            ))
    every = [tables_row(data, code, path) for code in data["codes"] for path in data["paths"]]
    n_all = sum(table["n_decisions_total"] for table in every)
    n_target = sum(int(table["target"]["n_breach_total"]) for table in every)
    return (
        "### 2.1 四组预测 × 三条路径（三个集成组合计；「复核前」= 旧路径这一小时的真实组合 = 真实保留仓位 + 有效指令，决策价上）\n\n"
        + md_table(header, rows)
        + f"\n\n约束后目标在十二条重放的全部 {n_all:,} 个决策点上实测超限 {n_target:,} 次"
        + ("（账户级约束逐点成立），所以「复核前超限」的每一次都是**原本合规、被取消 / 顺延的指令让它超限**" if n_target == 0 else "（账户级约束没有逐点成立，见首页 ①）")
        + "；「其中减仓被死区取消」是带这个原因标记的决策点数（可多标）。「成交后才超限」是决策价上合规、成交之后才超限的决策点（手续费让权益略降 / 开盘价"
        "相对最后有效价跳动；不是可避免的超限），右面一列是这些超限的最大幅度。"
    )


def _cause_table(data: dict[str, Any]) -> str:
    header = ("模型", "路径", *(CAUSES[key].split("（")[0] for key in CAUSES))
    rows = [
        (code, data["path_names"][path], *(f"{tables_row(data, code, path)['causes'][key]:,}" for key in CAUSES))
        for code in data["codes"] for path in ("old_deadband", "post_scale_deadband")
    ]
    legend = "；".join(f"「{CAUSES[key].split('（')[0]}」{CAUSES[key].split('（', 1)[1].rstrip('）')}" if "（" in CAUSES[key] else f"「{CAUSES[key]}」" for key in CAUSES)
    return "### 2.2 复核前超限的原因标记（两条旧路径；一个决策点可多标）\n\n" + md_table(header, rows) + f"\n\n标记的含义：{legend}。"


def _short(key: str) -> str:
    return CAUSES[key].split("（")[0] if key in CAUSES else key


def _flags(item: Mapping[str, Any]) -> str:
    return " + ".join(_short(key) for key in item["flags"])


def _events_table(data: dict[str, Any]) -> str:
    header = ("模型", "路径", "最差三个事件（时间 ｜ 集成组 ｜ 超出 净 / 总 百分点 ｜ 原因标记 ｜ 贡献最大的合约：保留仓位 → 约束后目标）")
    rows = []
    for code in data["codes"]:
        for path in data["paths"]:
            events = tables_row(data, code, path)["worst_events"]
            if not events:
                rows.append((code, data["path_names"][path], "没有超限的决策点"))
                continue
            cells = []
            for event in events[:3]:
                top = "，".join(f"{item['symbol'].split('/')[0]} {item['retained_w']:+.3f} → {item['target_w']:+.3f}" for item in event["top"][:3])
                cells.append(f"{event['time'][:16].replace('T', ' ')} ｜ {event['group']} ｜ {event['net_pp']:.2f} / {event['gross_pp']:.2f} ｜ {_flags(event)} ｜ {top}")
            rows.append((code, data["path_names"][path], "；".join(cells)))
    return "### 2.3 最差三个事件（按超出量从大到小；逐模型逐路径）\n\n" + md_table(header, rows)


def _signed(value: Any) -> str:
    return "-" if value is None else f"{value:+.4f}"


def _portfolios_table(case: Mapping[str, Any]) -> list[str]:
    """一个决策点的四项组合（净敞口 / 总名义 / 是否超限）。"""
    return [
        md_table(
            ("组合", "净敞口", "总名义", "是否超限"),
            [(PORTFOLIOS[key], _signed(item["net"]), _signed(item["gross"]), "超限" if item["over"] else "合规") for key, item in case["portfolios"].items()],
        )
    ]


def _contract_table(case: Mapping[str, Any]) -> list[str]:
    """一个决策点的逐合约明细（按保留仓位与约束后目标里较重的绝对值从大到小，最多 30 行；「复核前有效指令」= 这次要发的指令或仍然有效的
    顺延旧单，缺线的合约指令排队待成交）。"""
    contracts = sorted(
        (item for item in case["contracts"] if item["retained_w"] or item["pre_label"]),
        key=lambda item: -max(abs(item["retained_w"]), abs(item["target_w"] or 0.0)),
    )
    return [
        md_table(
            ("合约", "可成交", "保留仓位", "状态机 原始动作", "约束后目标", "复核前有效指令", "复核前有效权重", "最终指令", "复核后有效权重", "标记"),
            [
                (
                    item["symbol"].split("/")[0], "是" if item["tradable"] else "缺线", _signed(item["retained_w"]),
                    "-" if item["raw_kind"] is None else f"{item['raw_kind']} {_signed(item['raw_weight'])}",
                    "-" if item["final_kind"] is None else f"{item['final_kind']} {_signed(item['target_w'])}",
                    f"{item['pre_label']} {_signed(item['pre_w'])}" if item["pre_label"] else "无指令", _signed(item["pre_w"]),
                    f"{item['order']} {_signed(item['order_w'])}" if item["order"] else "无指令", _signed(item["eff_w"]), item["note"] or "",
                )
                for item in contracts[:30]
            ],
        )
    ]


def _case_lines(data: dict[str, Any]) -> list[str]:
    """第 3 节：两条旧路径上超出量最大的一个决策点（``data["case"]``），逐合约逐笔展示；并排给出同一时点在订单复核打开的重放里的处理。"""
    picked = data["case"]
    if picked is None:
        return ["## 3. 逐笔最大案例", "", "两条旧路径上没有超限的决策点。", ""]
    case, code, path, review = picked["old"], picked["code"], picked["path"], picked["review"]
    when = case["time"][:16].replace("T", " ")
    lines = [
        "## 3. 逐笔最大案例（两条旧路径上超出量最大的一个决策点；超出量 = 净敞口 / 总名义超出量的较大者，百分点）", "",
        f"`{code}` · {data['path_names'][path]} · 集成组 `{case['group']}` · {when} UTC（超出 {case['net_pp']:.2f} / {case['gross_pp']:.2f} 个百分点；"
        f"原因标记：{_flags(case)}；缺线的冻结合约 {case['n_frozen']} 个；这一小时发出指令 {case['n_orders']} 笔）。",
        "四项组合（净敞口 / 总名义）：", "",
        *_portfolios_table(case),
        "",
        "逐合约（按保留仓位与约束后目标里较重的绝对值从大到小，最多 30 行；「复核前有效指令」= 这次要发的指令或仍然有效的顺延旧单，缺线的合约指令排队待成交）：",
        "",
        *_contract_table(case),
        "",
    ]
    lines += ["这一小时的成交（开盘价）：" if case["fills"] else "这一小时没有成交。", ""]
    if case["fills"]:
        lines += [
            md_table(
                ("合约", "动作", "权重", "名义", "手续费"),
                [
                    (item["symbol"].split("/")[0], item["kind"], _signed(item["weight"]), _signed(item["notional"]), f"{item['fee']:.6f}")
                    for item in case["fills"]
                ],
            ),
            "",
        ]
    lines += ["之后各决策点的敞口（净 / 总名义；直到连续 3 个决策点成交后合规，最多 12 个）：", ""]
    rows = [
        (
            item["time"][:16].replace("T", " "), f"{_signed(item['pre_net'])} / {item['pre_gross']:.4f}", f"{_signed(item['eff_net'])} / {item['eff_gross']:.4f}",
            f"{_signed(item['post_net'])} / {item['post_gross']:.4f}", f"{item['n_compressed']} / {item['n_cut']} / {item['n_forced']}", "是" if item["infeasible"] else "否",
        )
        for item in case["aftermath"]
    ] or [("（之后没有决策点）", "-", "-", "-", "-", "-")]
    lines += [md_table(("时间", "复核前", "复核后", "成交后", "压缩 / 撤销 / 必要减仓", "冻结无解"), rows), ""]
    counts = review["counts"]
    lines += [
        "### 3.1 同一决策点在订单复核打开的重放里（新基线）", "",
        "订单复核打开后此前的必要减仓都已执行，所以这一小时保留的仓位与旧路径不同；下面是同一组预测、同一个时点在新基线里的处理。", "",
        *_portfolios_table(review),
        "",
        f"这一小时：发出指令 {review['n_orders']} 笔，其中压缩新增 {counts['n_compressed']} 笔、撤销 {counts['n_cut']} 笔、必要减仓 {counts['n_forced']} 笔"
        + ("；有冻结仓位导致无解的合约（只禁止加重风险的新增，成交后仍超限）。" if review["infeasible"] else "；没有冻结仓位导致无解的合约。"),
        "",
        *_contract_table(review),
        "",
    ]
    return lines

TRANSITIONS: tuple[tuple[str, str], ...] = (("old_to_post_scale", "旧死区 → 缩放后死区"), ("post_scale_to_review", "缩放后死区 → + 订单复核"))


def _triple(perf: dict[str, Any], pick: Callable[[dict[str, Any]], Any], render: Callable[[Any], str]) -> str:
    return " → ".join(render(pick(perf[path])) for path in PATHS)


def _performance_table(data: dict[str, Any]) -> str:
    header = ("模型", "净夏普 中位 [min, max]", "净年化 中位", "日线最大回撤 中位", "年化单边换手 中位", "手续费 中位", "净盈亏 中位", "汇总 max_net_exposure 中位")
    rows = []
    for code in data["codes"]:
        perf = data["performance"][code]
        rows.append((
            code,
            " → ".join(f"{item['sharpe']['median']:.3f} [{item['sharpe']['min']:.3f}, {item['sharpe']['max']:.3f}]" for item in (perf[path] for path in PATHS)),
            _triple(perf, lambda item: item["ann_return"]["median"], lambda value: pct(value)),
            _triple(perf, lambda item: item["max_drawdown"]["median"], lambda value: pct(value)),
            _triple(perf, lambda item: item["turnover"]["median"], lambda value: mult(value, 1)),
            _triple(perf, lambda item: item["fees"]["median"], lambda value: f"{value:.4f}"),
            _triple(perf, lambda item: item["net"]["median"], lambda value: f"{value:.4f}"),
            _triple(perf, lambda item: item["max_net_exposure"]["median"], lambda value: f"{value:.4f}"),
        ))
    return (
        "### 4.1 绩效（0.08% 基准档；每格「旧死区 → 缩放后死区 → 缩放后死区 + 订单复核」；跨集成组中位数）\n\n" + md_table(header, rows)
        + "\n\n汇总里的 `max_net_exposure` 三条路径读的都是约束后的目标净敞口，所以它看不出第 2 节的超限。"
    )


def _review_action_table(data: dict[str, Any]) -> str:
    header = ("模型", "复核前超限", "复核后超限", "其中冻结无解", "压缩新增 笔", "撤销新增 笔", "必要减仓 笔", "必要减仓 成交 / 名义 / 手续费", "成交后才超限")
    rows = []
    for code in data["codes"]:
        table = tables_row(data, code, "order_review")
        review, risk = table["review"], table["risk_reduce"]
        rows.append((
            code, f"{review['n_pre_breach_total']:,}", f"{review['n_eff_breach_total']:,}", f"{review['n_infeasible_total']:,}",
            f"{review['n_review_compressed_total']:,}", f"{review['n_review_cut_total']:,}", f"{review['n_review_forced_total']:,}",
            f"{risk['n_fills']:,} / {risk['notional']:.4f} / {risk['fees']:.4f}", f"{table['n_eff_ok_post_breach']:,}",
        ))
    return "### 4.2 订单复核的动作（新基线，三个集成组合计）\n\n" + md_table(header, rows) + "\n\n「成交后才超限」= 决策价上合规、这一小时成交之后才超限（手续费分母 + 开盘价跳动），不是可避免的超限。"


def _median(values: Sequence[float]) -> float:
    return float(np.median(values)) if len(values) else 0.0


def _interval(boot: Mapping[str, Any] | None, digits: int) -> str:
    if boot is None:
        return "n/a（样本太短）"
    tail = "，不含 0" if boot["excludes_zero"] else "，含 0"
    return f"{boot['point']:+.{digits}f} [{boot['ci_low']:+.{digits}f}, {boot['ci_high']:+.{digits}f}{tail}]"


def _shift_table(data: dict[str, Any]) -> str:
    header = ("模型", "转变", "净损益变化", "费前损益变化", "手续费 旧 → 新（缓解）", "净夏普差 [90% 区间]", "复利净收益差 [90% 区间]")
    rows = []
    for code in data["codes"]:
        boot = data["bootstrap"][code]
        for name, label in TRANSITIONS:
            pairs = [pair[name] for pair in data["shifts"][code].values()]
            rows.append((
                code, label, f"{_median([p['net'] for p in pairs]):+.4f}", f"{_median([p['gross'] for p in pairs]):+.4f}",
                f"{_median([p['fees_before'] for p in pairs]):.4f} → {_median([p['fees_after'] for p in pairs]):.4f}（{_median([p['fees_relief'] for p in pairs]):+.4f}）",
                "—" if name != "post_scale_to_review" else _interval(boot["sharpe"], 3),
                "—" if name != "post_scale_to_review" else _interval(boot["total_return"], 4),
            ))
    return (
        "### 4.3 相邻两条路径之间的损益变化（每格是逐集成组量的跨组中位数；初始净值单位）\n\n" + md_table(header, rows)
        + "\n\n净损益变化 = 费前损益变化 + 旧手续费 − 新手续费（逐集成组核对恒等式，见第 6 节；每一格各自取中位数，所以表里的中位数之间不满足这条恒等式）。"
        "净夏普差 / 复利净收益差是订单复核对缩放后死区的配对 Bootstrap："
        f"{data['boot']['block_days']} 天循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']}，90% 区间。"
    )


def _fee_table(data: dict[str, Any]) -> str:
    group_names = {tv.G_ACTIVE: "主动交易", tv.G_ACCOUNT: "账户级约束", tv.G_MULTI: "多因素", tv.G_FORCED: "强制退出", tv.G_UNKNOWN: "未匹配"}
    header = ("模型", "手续费合计", *(group_names[name] for name in (tv.G_ACTIVE, tv.G_ACCOUNT, tv.G_MULTI, tv.G_FORCED, tv.G_UNKNOWN)), "拆腿恒等式 最大误差")
    rows = []
    for code in data["codes"]:
        table = tables_row(data, code, "order_review")
        attribution = table["attribution"]
        cells = []
        for name in (tv.G_ACTIVE, tv.G_ACCOUNT, tv.G_MULTI, tv.G_FORCED, tv.G_UNKNOWN):
            item = attribution["by_group"].get(name)
            cells.append("—" if item is None else f"{item['fees']:.4f}（{pct(item['share_fees'])}）")
        rows.append((code, f"{attribution['fees']:.4f}", *cells, f"{max(attribution['identity'].values()):.2e}"))
    lines = ["### 5.1 按五组（新基线；三个集成组合计；括号里是占这条路径手续费合计的比例）", "", md_table(header, rows), ""]
    header = ("模型", "触发原因", "成交笔数", "腿数", "手续费", "占比")
    rows = []
    for code in data["codes"]:
        triggers = tables_row(data, code, "order_review")["attribution"]["by_trigger"]
        ranked = sorted(triggers.items(), key=lambda pair: -pair[1]["fees"])
        shown = [name for name, _ in ranked[:10]] + [name for name, _ in ranked[10:] if name in (tv.T_RISK_REDUCE, tv.T_REVERSE_CUT)]
        for name in shown:
            item = triggers[name]
            rows.append((code, name, f"{int(item['n_fills']):,}", f"{int(item['n_legs']):,}", f"{item['fees']:.4f}", pct(item["share_fees"])))
    lines += ["### 5.2 按触发原因（新基线；每个模型按手续费从大到小列前 10 行，另加订单复核的两个标签）", "", md_table(header, rows), ""]
    return "\n".join(lines)


def _release_table(data: dict[str, Any]) -> str:
    release = data["release"]
    names = {
        "eight_cases_compliant": "两种旧死区设置 × 四个合成场景共 8 例在开关打开时全部合规", "compat_keeps_the_failures": "兼容模式保留历史结果与原脚本的失败样例",
        "avoidable_breaches_zero": "订单复核之后可避免的超限 = 0（只剩冻结仓位导致无解的决策点）", "no_missed_fees": "漏记手续费 = 0（拆腿恒等式、risk_reduce 单列对账）",
        "ledgers_reconciled": "三路径全部重放与入库汇总 / 本地明细逐项对账通过", "pnl_shift_explained": "相邻路径的损益变化全部可由「费前损益 + 手续费」解释（残差 ≤ 1e-9）",
        "default_off_and_regression": "开关关闭时账本 / 成交 / 决策追踪 / 快照逐字节不变；补充回归（负仓、跨月退池、缺线顺延、组合缩放、遍历顺序、联合层 2.2×）全绿",
    }
    rows = []
    for key, label in names.items():
        check = release["checks"][key]
        detail = ""
        if key == "avoidable_breaches_zero":
            detail = "逐模型：" + "、".join(f"`{code}` {value}" for code, value in check["avoidable_per_model"].items())
        elif key == "no_missed_fees":
            detail = f"最大误差 {check['max_identity_error']:.2e}"
        elif key == "ledgers_reconciled":
            detail = f"{check['n_checks']:,} 项对账"
        elif key == "pnl_shift_explained":
            detail = f"最大残差 {check['max_residual']:.2e}"
        elif key == "default_off_and_regression":
            detail = (
                "由调用方如实告知的 Gate 1 结论（`tests/test_phase17_eng_fix.py` 的黄金摘要、`tests/test_phase18_order_review.py`、"
                f"`tests/test_phase18_exposure_audit.py` 与全量测试）：{check['gate_1']}"
            )
        rows.append((label, _mark(check["passed"], data["smoke"]), detail))
    extra = "；".join(f"`{code}` {value}" for code, value in zip(data["codes"], release["n_infeasible_per_model"], strict=True))
    text = md_table(("放行条件", "结论", "说明"), rows) + f"\n\n冻结仓位导致无解的决策点（逐模型）：{extra}。停止条件：{release_verdict_text(release)}"
    return text + ("（合成世界里与复现脚本有关的两项不判定。）" if data["smoke"] else "")


__all__ = [
    "BOOT", "CAUSES", "CAVEATS", "CODES", "MODELS", "OUT_DIR", "PATHS", "PATH_NAMES", "PORTFOLIOS", "REPORT", "STAGE", "TRANSITIONS", "WINDOW_NOTE",
    "audit_answers", "audit_group", "breach_records", "build_audit_report", "contract_rows", "decision_case", "exposure_stats", "landed_performance",
    "landed_summary", "longest_stretch", "over_limit", "pnl_shift", "real_replays", "release_checks", "release_verdict_text", "render_audit_markdown",
    "repro_verdict", "replay_with_trace", "rules_for", "summarize_path", "worst_events",
]
