"""【统一账户组合层 · 阶段十一任务一】T3_ASVOL 的 P0 深度审计：基准复现核对、OI_Rev 市场冲击事件的前 1 / 2 / 3 次屏蔽完整重放
（自身窗口与共用 T3 窗口两张表）、CTA 与 Carry 两条腿的利润来源归因（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md 第 1 节）。

脚本入口见 ``scripts/run_phase11_rule_audit.py``。本模块不修改任何引擎：事件归组、信号屏蔽与零遗漏断言全部沿用 ``audit_p0`` 的
P0-02 工具（相邻入场间隔 ≤ 24 小时归入同一事件；把闭合时刻落在 ``[首笔入场 − 3h, 末笔入场 + 23h]`` 的 4H 信号柱的企稳形态
置为否），每次重放都从初始现金完整重跑统一账户（CTA、Carry 的规则与风险预算不变，各腿实际仓位随权益自然变化）。

产物分两处：
* ``outputs/phase11_t3_asvol_audit/``（不入库）：5 档成本的逐小时账本、基准档与每次屏蔽重放的三条腿逐笔记录、每次重放的
  逐小时账本、CTA 前 5 笔 / 前 5 币种与 Carry 按开仓月份归因的明细；
* ``reports/portfolio/phase11_t3_asvol_audit/``（随代码入库）：``t3_asvol_audit.md`` / ``t3_asvol_audit.json``。

口径（运行前定下，规格书没有逐条写明的工程处理；请研发团队确认）
------------------------------------------------------------------
* **基准复现**：进程内重跑 5 档成本，逐项与已入库汇总比较（容差 1e-8）。出现偏差时**不阻塞**其余子任务（规格书 1.1.2），
  只把受影响的比较项标出来；两张重放表都以进程内的原账本为参照，内部自洽。
* **事件名单**：按进程内基准档原账本的已平仓 OI_Rev 交易归组；本地留存的逐笔记录存在时另与它交叉核对。
* **共用 T3 窗口**：正式模式读阶段八已公布的 ``reports/portfolio/phase8_p0_audit/p0_audit.json``，并与本地 T3 的 OI_Rev 逐笔
  记录交叉核对；冒烟模式没有入库产物，改为进程内重跑 T3 取窗口。
* **研究警戒参考 0.85**：是阶段八对 T3 的预登记门槛，这里只是**借用**到新对照 T3_ASVOL 上作参考，不是预登记判据；
  跌破只表示建议暂缓增加 OI_Rev 风险预算，未跌破也不构成组合层 Gate 3 验收通过。
* **Carry 归因**给两种口径：按开仓月份归集逐笔损益（规格书主口径），以及按自然期入账的小时账本流量（同一笔交易的损益
  可能跨期）。资金占用 = 期间平均在场的永续腿名义（初始净值单位）。
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
from rich.console import Console

from ..carry import pipeline as lv
from ..carry import report as cr
from ..config import UTC, parse_utc
from ..cta import pipeline as cp
from ..oi_rev import pipeline as ov
from . import audit_p0 as a0
from . import tri_pillar as tp
from . import tri_pipeline as tq

AUDIT_FOLDER = "phase11_t3_asvol_audit"
AUDIT_NAME = "t3_asvol_audit"
T3_ASVOL = a0.RunSpec("p9_ctrl_t3_acct_svol", "configs/portfolio/p9_ctrl_t3_acct_svol.yaml", "tri", "T3_ASVOL")
T3 = a0.RUNS["T3"]
P0_AUDIT_JSON = Path("reports") / "portfolio" / a0.AUDIT_FOLDER / "p0_audit.json"  # 阶段八公布的 T3 事件窗口（随代码入库）
MAKER = "maker"
RESEARCH_FLOOR = a0.T3_SHARPE_FLOOR  # 0.85：阶段八对 T3 的预登记门槛，这里借用为对 T3_ASVOL 的研究警戒参考（不是预登记判据）
KS: tuple[int, ...] = a0.LEAVE_TOP_K
TOP_K = 5  # CTA：前 5 笔交易 / 前 5 大币种
CARRY_PERIODS: tuple[tuple[str, str, str], ...] = (  # Carry 的两段对比期（按开仓月份 / 按自然期入账两种口径各算一遍）
    ("2025 全年", "2025-01-01 00:00:00", "2026-01-01 00:00:00"),
    ("2026-01 ~ 2026-11", "2026-01-01 00:00:00", "2026-12-01 00:00:00"),
)
# 规格书 0.2 / 1.1 列出的「应约」参考值：(永续单边费率档, 指标键, 参考值, 比较时四舍五入到的小数位)
SPEC_REFERENCE: tuple[tuple[str, str, float, int], ...] = (
    ("0.0008", "max_drawdown", -0.1326, 4), ("0.0008", "max_drawdown_hourly", -0.1466, 4), ("0.0015", "sharpe", 1.10, 2),
    ("0.0008", "sharpe", 1.26, 2), ("0.0008", "ann_return", 0.1789, 4),
)
WINDOW_LABEL = (
    "历史研究对照窗（P0-05：2023-12-01 ~ 2026-11-30 UTC 已被阶段四 ~ 十反复检视，不再视为未见样本外）；"
    "本报告的全部结论都需要 2026-12 之后的前向数据验证，不构成验收"
)
RESEARCH_NOTE = "借用自阶段八对 T3 的预登记门槛，只是新对照 T3_ASVOL 的研究警戒参考，不是对 T3_ASVOL 的预登记判据"
METRIC_LABELS: dict[str, str] = {
    "total_return": "净收益", "ann_return": "净年化", "ann_vol": "年化波动", "sharpe": "净夏普", "max_drawdown": "日线最大回撤",
    "max_drawdown_hourly": "小时级最大回撤",
}
CARRY_FEES: tuple[str, ...] = ("fee_spot_open", "fee_spot_close", "fee_perp_open", "fee_perp_close")
CARRY_LEDGER_FLOWS: tuple[tuple[str, str], ...] = (
    ("carry_realized_pnl", "basis_pnl"), ("carry_funding_pnl", "funding_pnl"), ("carry_fees_spot", "fees_spot"), ("carry_fees_perp", "fees_perp"),
)


def _pct(value: Any, digits: int = 2) -> str:
    return cr.fmt(value, digits, pct=True)


def _num(value: Any, digits: int = 2) -> str:
    return cr.fmt(value, digits)


def _stamp(value: datetime | str | None) -> str | None:
    """时刻 → ISO 串（已经是串的原样返回）。"""
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _tag(cost: float) -> str:
    return f"{cost:g}"


# --------------------------------------------------------------------------------------
# 1.1 基准复现核对
# --------------------------------------------------------------------------------------
def read_trades(path: Path) -> pl.DataFrame:
    """读本地留存的逐笔记录（时间列按 UTC 毫秒解析）。"""
    return pl.read_csv(path, schema_overrides={name: pl.Datetime("ms", "UTC") for name in ("entry_time", "exit_time", "signal_time")})


def level_rows(levels: dict[float, tq.TriLevel], maker: tq.TriLevel | None, committed: dict[str, Any] | None) -> list[dict[str, Any]]:
    """5 档成本逐档的绩效、三条腿的已平仓笔数，以及（有入库汇总时）与入库汇总逐项的偏差。"""
    rows: list[dict[str, Any]] = []
    for tag, level in [(f"cost{_tag(cost)}", levels[cost]) for cost in sorted(levels)] + ([(MAKER, maker)] if maker is not None else []):
        result = level.result
        counts = {
            "cta": cp.closed_trades(result.cta_result.trades).height, "carry": lv.closed_trades(result.carry_result.trades).height,
            "oi": ov.closed_trades(result.oi_result.trades).height if result.oi_result is not None else 0,
        }
        reference = None
        if committed is not None:
            reference = committed["maker_stress"] if tag == MAKER else next(row for row in committed["stress"] if row["cost_one_way"] == level.cost_perp_one_way)
        diffs = (
            {} if reference is None else {
                key: abs(float(level.metrics[key]) - float(reference[key]))
                for key in a0.METRIC_KEYS if level.metrics.get(key) is not None and reference.get(key) is not None
            }
        )
        rows.append({
            "tag": tag, "cost_perp_one_way": level.cost_perp_one_way, "fee_spot_one_way": result.carry_cost.spot_one_way,
            "fee_taker_one_way": result.cta_fee_taker, "metrics": {key: level.metrics.get(key) for key in a0.METRIC_KEYS},
            "nav_end": float(result.equity[-1]), "n_trades": counts, "committed_n_trades": None if reference is None else {
                "cta": reference["n_trades_cta"], "carry": reference["n_trades_carry"], "oi": reference["n_trades_oi_rev"],
            },
            "committed_diff": None if reference is None else {
                "max_abs_diff": max(diffs.values()) if diffs else None,
                "failed": [key for key, value in diffs.items() if value > a0.BASELINE_TOL],
            },
        })
    return rows


# --------------------------------------------------------------------------------------
# 1.2 事件归组、信号屏蔽与完整重放
# --------------------------------------------------------------------------------------
def event_summary(trades: pl.DataFrame) -> dict[str, Any]:
    """OI_Rev 腿全部已平仓交易按「相邻入场 ≤ 24 小时」归组后的事件摘要，与按净利降序的前 10 个事件。"""
    events, summary = a0.event_table(trades)
    total = summary["sum_net_pnl"]
    ranked = events.sort("net_pnl", descending=True) if events.height else events
    return {
        "n_trades": summary["n_trades"], "n_events": summary["n_events"], "sum_net_pnl": total, "top_share": summary["top_share"],
        "top10": [
            {
                "rank": rank, "event_id": int(row["event_id"]), "start": row["start"].isoformat(), "end": row["end"].isoformat(),
                "n_trades": int(row["n_trades"]), "n_symbols": int(row["n_symbols"]), "n_stop": int(row["n_stop"]),
                "net_pnl": float(row["net_pnl"]), "share_of_net": float(row["net_pnl"]) / total if total > 0.0 else None,
            }
            for rank, row in enumerate(ranked.head(a0.TOP_EVENT_ROWS).iter_rows(named=True), start=1)
        ],
    }


def top_windows(trades: pl.DataFrame) -> dict[int, list[tuple[datetime, datetime]]]:
    """按原账本各事件净利降序，锁定前 1 / 2 / 3 大事件的屏蔽窗（首笔入场、末笔入场）。"""
    events, _ = a0.event_table(trades)
    return {k: a0.event_windows(events, k) for k in KS}


def summarize_level(
    level: tq.TriLevel, out_dir: Path, name: str, *, initial_equity: float, windows: Sequence[tuple[datetime, datetime]] = (),
    n_signals_blocked: int = 0,
) -> dict[str, Any]:
    """一遍完整回放的摘要：绩效、三支柱贡献、OI_Rev 腿剩余事件、零遗漏断言与账务恒等式；逐笔记录与账本写进 ``out_dir``。"""
    result = level.result
    assert result.oi_result is not None
    oi_trades = result.oi_result.trades
    inside = a0.entries_in_windows(oi_trades["entry_time"], windows)
    if inside:  # 零遗漏断言：被屏蔽时段内不得有任何 OI_Rev 开仓
        raise RuntimeError(f"{name} 的重放仍有 {inside} 笔 OI_Rev 开仓落在被屏蔽的事件时段内，屏蔽没有生效")
    account = tp.account_check(result.ledger, initial_equity=initial_equity)
    if max(account.values()) > a0.RECONSTRUCTION_TOL:
        raise RuntimeError(f"{name} 的逐小时账务恒等式不成立：{account}")
    attribution = tp.pillar_attribution(result.ledger, initial_equity=initial_equity)
    for leg, trades in (("cta", result.cta_result.trades), ("carry", result.carry_result.trades), ("oi", oi_trades)):
        trades.write_csv(out_dir / f"{name}_{leg}_trades.csv")
    result.ledger.write_csv(out_dir / f"{name}_hourly_ledger.csv")
    left = event_summary(oi_trades)
    return {
        "name": name, "n_signals_blocked": n_signals_blocked, "n_entries_in_masked_windows": inside,
        "masked_events": [(start.isoformat(), end.isoformat()) for start, end in windows],
        "metrics": {key: level.metrics.get(key) for key in a0.METRIC_KEYS}, "nav_end": float(result.equity[-1]),
        "pillars": {
            key: attribution.get(key)
            for key in ("total_pnl", "cta_pnl", "carry_pnl", "oi_pnl", "cta_share_of_pnl", "carry_share_of_pnl", "oi_share_of_pnl")
        },
        "oi_leg": {"n_trades": left["n_trades"], "n_events": left["n_events"], "sum_net_pnl": left["sum_net_pnl"]},
        "account_check": account,
    }


def masked_replay(
    params: tq.TriParams, inputs: dict[str, Any], windows: Sequence[tuple[datetime, datetime]], out_dir: Path, name: str, *,
    initial_equity: float,
) -> dict[str, Any]:
    """屏蔽 ``windows`` 内的 OI_Rev 开仓信号后，从初始现金完整重跑统一账户（基准成本档；CTA 与 Carry 腿不动）。"""
    masked, blocked = a0.mask_signal_windows(inputs["oi"].signals, windows)
    fee = params.carry.cost.fee_perp_one_way
    level = tq.run_tri_level(
        inputs["cta"], params, inputs["carry"], params.carry.cost.at(fee), replace(inputs["oi"], signals=masked), cta_cost=fee, oi_cost=fee
    )
    return summarize_level(level, out_dir, name, initial_equity=initial_equity, windows=windows, n_signals_blocked=blocked)


def shared_t3_windows(root: Path, *, smoke: bool, world: a0.World) -> dict[str, Any]:
    """表 B 用的 T3 事件窗口：正式模式读阶段八已公布的窗口并与本地 T3 账本交叉核对；冒烟模式没有入库产物，进程内重跑 T3 取窗口。"""
    keys = ("n_trades", "n_events", "sum_net_pnl", "top_share")
    if smoke:
        spec = T3
        params = a0._smoke_windows(a0.load_params(spec, root), world)
        inputs = a0.prepare_inputs(spec, params, world)
        fee = params.carry.cost.fee_perp_one_way
        level = tq.run_tri_level(
            inputs["cta"], params, inputs["carry"], params.carry.cost.at(fee), inputs["oi"], cta_cost=fee, oi_cost=fee
        )
        assert level.result.oi_result is not None
        summary = event_summary(level.result.oi_result.trades)
        return {
            "source": "in_process", "published_file": None, "cross_check": None, "events": {key: summary[key] for key in keys},
            "windows": top_windows(level.result.oi_result.trades),
            "published": {0: {metric: level.metrics.get(metric) for metric in a0.METRIC_KEYS}},
        }
    return published_t3_windows(root)


def published_t3_windows(root: Path) -> dict[str, Any]:
    """正式模式用的 T3 事件窗口：读阶段八已公布的 ``p0_02.t3``（规格书 1.2 表 B 的共用窗口），并与本地 T3 账本
    （``outputs/<T3 run_id>/oi_trades.csv``，不入库；存在时）重新归组的结果交叉核对，对不上直接报错。"""
    keys = ("n_trades", "n_events", "sum_net_pnl", "top_share")
    payload = json.loads((root / P0_AUDIT_JSON).read_text(encoding="utf-8"))
    block = payload["p0_02"]["t3"]
    windows = {int(row["k"]): [(parse_utc(start), parse_utc(end)) for start, end in row["masked_events"]] for row in block["replays"]}
    cross = None
    path = root / "outputs" / T3.run_id / "oi_trades.csv"
    if path.exists():
        mismatched = [k for k in KS if top_windows(read_trades(path))[k] != windows[k]]
        if mismatched:
            raise RuntimeError(
                f"阶段八公布的 T3 前 {mismatched} 大事件窗口与本地 T3 账本（{path.name}）重新归组的结果不一致，共用窗口无法使用"
            )
        cross = {"file": path.relative_to(root).as_posix(), "matched": True}
    return {
        "source": "published", "published_file": P0_AUDIT_JSON.as_posix(), "cross_check": cross,
        "events": {key: block[key] for key in keys}, "windows": {k: windows[k] for k in KS},
        "published": {int(row["k"]): {metric: row.get(metric) for metric in a0.METRIC_KEYS} for row in block["replays"]},
    }


def baseline_block(
    levels: dict[float, tq.TriLevel], maker: tq.TriLevel | None, committed: dict[str, Any] | None, *, params: tq.TriParams,
    own_windows: dict[int, list[tuple[datetime, datetime]]],
) -> dict[str, Any]:
    """1.1 基准复现核对：5 档成本逐档与入库汇总的偏差、规格书「应约」参考值、与本地留存明细的交叉核对（都只是标记，不阻塞）。"""
    rows = level_rows(levels, maker, committed)
    by_tag = {row["tag"]: row for row in rows}
    reference = []
    for cost, key, expected, digits in SPEC_REFERENCE:
        actual = by_tag[f"cost{cost}"]["metrics"].get(key)
        reference.append({
            "cost_perp_one_way": cost, "metric": key, "expected": expected, "digits": digits, "actual": actual,
            "matched": actual is not None and round(float(actual), digits) == expected,
        })
    failed = [row["tag"] for row in rows if row["committed_diff"] and row["committed_diff"]["failed"]]
    diffs = [row["committed_diff"]["max_abs_diff"] for row in rows if row["committed_diff"] and row["committed_diff"]["max_abs_diff"] is not None]
    fee = params.carry.cost.fee_perp_one_way
    local: dict[str, Any] = {"ledger": None, "oi_windows": None}
    ledger_path = params.output_dir / params.run_id / "hourly_ledger.csv"
    if committed is not None and ledger_path.exists():
        stored = pl.read_csv(ledger_path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
        equity = np.asarray(stored["equity"], dtype=float)
        same = equity.size == np.asarray(levels[fee].result.equity).size
        diff = float(np.abs(equity - np.asarray(levels[fee].result.equity, dtype=float)).max()) if same else None
        local["ledger"] = {
            "file": ledger_path.name, "n_rows": stored.height, "max_abs_equity_diff": diff,
            "matched": same and diff <= a0.BASELINE_TOL,
        }
    trades_path = params.output_dir / params.run_id / "oi_trades.csv"
    if committed is not None and trades_path.exists():
        stored = top_windows(read_trades(trades_path))
        local["oi_windows"] = {"file": trades_path.name, "matched": stored == own_windows}
    return {
        "committed_available": committed is not None, "levels": rows, "spec_reference": reference,
        "max_abs_diff": max(diffs) if diffs else None, "failed_levels": failed,
        "spec_reference_all_matched": all(item["matched"] for item in reference), "local": local,
        "affected": sorted(set(failed) | ({"spec_reference"} if not all(item["matched"] for item in reference) else set())),
    }


# --------------------------------------------------------------------------------------
# 1.3 另外两条腿的利润来源归因
# --------------------------------------------------------------------------------------
TRADE_KEEP: tuple[str, ...] = ("symbol", "side", "entry_time", "exit_time", "exit_reason", "holding_hours", "weight", "net_pnl", "share_of_net")
SYMBOL_KEEP: tuple[str, ...] = ("symbol", "n_trades", "sum_net_pnl", "win_rate", "avg_holding_hours", "avg_weight")
CARRY_SUMS: tuple[str, ...] = ("basis_pnl", "funding_pnl", "fees", "net_pnl")


def cta_attribution(trades: pl.DataFrame, out_dir: Path) -> dict[str, Any]:
    """CTA 腿：已平仓交易里净损益最大的前 5 笔与前 5 个币种（与入库汇总的集中度审计同一口径）。

    占比的分母是**全部已平仓交易的净损益合计**（合计不为正时记 -）；另给以毛利为分母的占比——前 5 笔用「逐笔净损益中正部分的合计」，
    前 5 币种用「各币种净损益中正部分的合计」（两个毛利不是同一个量，分开列）。
    """
    audit = cp.concentration_audit(trades)
    total, gross = audit["sum_net_pnl"], audit["gross_profit"]
    top_trades = [
        {key: (_stamp(value) if key in ("entry_time", "exit_time") else value) for key, value in row.items() if key in TRADE_KEEP}
        for row in audit["top_trades"][:TOP_K]
    ]
    top_symbols = [{key: row[key] for key in SYMBOL_KEEP} for row in audit["top_symbols"][:TOP_K]]
    trade_net, symbol_net = float(sum(row["net_pnl"] for row in top_trades)), float(sum(row["sum_net_pnl"] for row in top_symbols))
    closed = cp.closed_trades(trades)
    trade_gross = float(closed["net_pnl"].filter(closed["net_pnl"] > 0.0).sum()) if closed.height else 0.0
    if closed.height:
        (
            closed.group_by("symbol").agg(pl.len().alias("n_trades"), pl.col("net_pnl").sum().alias("sum_net_pnl"))
            .sort(["sum_net_pnl", "symbol"], descending=[True, False]).write_csv(out_dir / "cta_symbol_pnl.csv")
        )
    return {
        "n_trades": audit["n_trades"], "n_symbols": audit["n_symbols"], "sum_net_pnl": total, "gross_profit": gross, "gross_loss": audit["gross_loss"],
        "gross_profit_trades": trade_gross,
        "top5_trades": top_trades, "top5_trades_net": trade_net, "top5_trades_share_of_net": trade_net / total if total > 0.0 else None,
        "top5_trades_share_of_gross_profit": trade_net / trade_gross if trade_gross > 0.0 else None,
        "top5_symbols": top_symbols, "top5_symbols_net": symbol_net, "top5_symbols_share_of_net": symbol_net / total if total > 0.0 else None,
        "top5_symbols_share_of_gross_profit": symbol_net / gross if gross > 0.0 else None,
    }


def _carry_frame(trades: pl.DataFrame) -> pl.DataFrame:
    """Carry 已平仓逐笔记录 + 基差损益 / 手续费合计 / 开仓月份；逐笔核对「基差 + 资金费 − 手续费 = 净损益」。"""
    frame = lv.closed_trades(trades).with_columns(
        (pl.col("spot_pnl") + pl.col("perp_pnl")).alias("basis_pnl"), sum(pl.col(name) for name in CARRY_FEES).alias("fees"),
        pl.col("entry_time").dt.strftime("%Y-%m").alias("entry_month"),
    )
    if frame.height:
        error = float((frame["basis_pnl"] + frame["funding_pnl"] - frame["fees"] - frame["net_pnl"]).abs().max())
        if error > a0.RECONSTRUCTION_TOL:
            raise RuntimeError(f"Carry 逐笔记录里「基差 + 资金费 − 手续费」与净损益不符（最大偏差 {error:.3e}）")
    return frame


CARRY_AGG: tuple[pl.Expr, ...] = (  # 一组 Carry 逐笔记录的汇总列：笔数、币种数、资金占用与四项损益
    pl.len().alias("n_trades"), pl.col("perp_symbol").n_unique().alias("n_symbols"), pl.col("perp_notional").sum().alias("entry_notional"),
    (pl.col("perp_notional") * pl.col("holding_hours")).sum().alias("notional_hours"), pl.col("holding_hours").mean().alias("avg_holding_hours"),
    *[pl.col(key).sum().alias(key) for key in CARRY_SUMS],
)


def _carry_row(row: dict[str, Any]) -> dict[str, Any]:
    """聚合后的一行 → 汇总字典。"""
    return {
        "n_trades": int(row["n_trades"]), "n_symbols": int(row["n_symbols"]), "avg_holding_hours": cr.finite(row["avg_holding_hours"]),
        **{key: float(row[key]) for key in ("entry_notional", "notional_hours", *CARRY_SUMS)},
    }


def _carry_agg(part: pl.DataFrame) -> dict[str, Any]:
    """一组 Carry 逐笔记录的汇总：笔数、币种数、资金占用（开仓名义合计、名义 × 持有小时、平均持有小时）与四项损益。"""
    return _carry_row(part.select(*CARRY_AGG).row(0, named=True))


def carry_calendar(ledger: pl.DataFrame, timestamps: pl.Series, frame: pl.DataFrame) -> list[dict[str, Any]]:
    """按自然期入账的 Carry 口径：小时账本在各期间内的已实现基差、资金费、手续费流量与平均在场名义（同一笔交易的损益可能跨期）。"""
    hours, exits = a0._hours(timestamps), a0._hours(frame["exit_time"])
    rows: list[dict[str, Any]] = []
    for label, lo, hi in (*CARRY_PERIODS, ("样本外全期", "", "")):
        if lo:
            first, last = (a0._hours(pl.Series([parse_utc(value)], dtype=pl.Datetime("ms", "UTC")))[0] for value in (lo, hi))
            mask = (hours >= first) & (hours < last)
        else:
            first, last, mask = -1, -1, np.ones(hours.size, dtype=bool)
        part = ledger.filter(pl.Series(mask))
        row: dict[str, Any] = {
            "label": label, "start": lo or None, "end": hi or None, "n_hours": int(part.height),
            "n_trades_closed": int(((exits >= first) & (exits < last)).sum()) if first >= 0 else int(exits.size),
        }
        for column, name in CARRY_LEDGER_FLOWS:
            row[name] = float(part[column].sum())
        row["fees"] = row["fees_spot"] + row["fees_perp"]
        row["net_pnl"] = row["basis_pnl"] + row["funding_pnl"] - row["fees"]
        row["avg_perp_notional"] = cr.finite(part["carry_perp_notional"].mean())
        row["avg_spot_weight"] = cr.finite(part["spot_weight"].mean())
        rows.append(row)
    return rows


def carry_attribution(trades: pl.DataFrame, ledger: pl.DataFrame, timestamps: pl.Series, out_dir: Path) -> dict[str, Any]:
    """Carry 腿的利润来源：按开仓月份归集的逐笔损益（规格书主口径）、两段对比期的逐笔归集与按自然期入账的小时账本流量。"""
    frame = _carry_frame(trades)
    table = frame.group_by("entry_month").agg(*CARRY_AGG).sort("entry_month")
    table.write_csv(out_dir / "carry_by_entry_month.csv")
    monthly = [{"entry_month": row["entry_month"], **_carry_row(row)} for row in table.iter_rows(named=True)]
    periods, masks = [], []
    for label, lo, hi in CARRY_PERIODS:
        mask = (pl.col("entry_time") >= parse_utc(lo)) & (pl.col("entry_time") < parse_utc(hi))
        masks.append(mask)
        periods.append({"label": label, "start": lo, "end": hi, **_carry_agg(frame.filter(mask))})
    rest = frame.filter(~pl.any_horizontal(*masks))
    months = sorted(rest["entry_time"].dt.strftime("%Y-%m").unique().to_list())
    return {
        "n_trades_closed": frame.height, "n_open_end": trades.height - frame.height,
        "by_entry_month": monthly,
        "by_entry_cohort": {
            "periods": periods, "all": {"label": "合计", **_carry_agg(frame)},
            "rest": {"label": "两期对比之外的月份", "months": months, **_carry_agg(rest)},
        },
        "by_calendar": carry_calendar(ledger, timestamps, frame),
    }


# --------------------------------------------------------------------------------------
# 一键运行
# --------------------------------------------------------------------------------------
def run_p11_audit(
    root: Path | str = Path("."), *, smoke: bool = False, output_dir: Path | None = None, reports_dir: Path | None = None,
    console: Console | None = None, write_report: bool = True,
) -> dict[str, Any]:
    """跑完 T3_ASVOL 的 P0 深度审计，返回结果字典（``t3_asvol_audit.json`` 的内容）。

    正式模式：进程内重跑 5 档成本并与入库汇总核对（出现偏差只标记受影响的比较项、不阻塞其余子任务），读阶段八公布的 T3
    事件窗口并与本地 T3 账本交叉核对；冒烟模式全部用合成行情在进程内跑通，只把结果写进 ``output_dir``，不写 ``reports/``。
    被屏蔽时段内仍有 OI_Rev 开仓、或逐小时账务恒等式不成立时直接报错（屏蔽或账本有问题，结论作废）。
    """
    root = Path(root).resolve()
    started = time.perf_counter()
    con = console or cr.make_console()
    out_dir = Path(output_dir) if output_dir is not None else root / "outputs" / (f"{AUDIT_FOLDER}_smoke" if smoke else AUDIT_FOLDER)
    out_dir.mkdir(parents=True, exist_ok=True)
    world = a0.load_world(root, smoke=smoke)
    first, last = world.perp["timestamp"].min(), world.perp["timestamp"].max()
    data_info = {
        "smoke": smoke, "n_perp_rows": world.perp.height, "n_perp_symbols": int(world.perp["symbol"].n_unique()),
        "n_spot_rows": world.spot.height, "n_spot_symbols": int(world.spot["spot_symbol"].n_unique()),
        "n_metrics_rows": world.metrics.height, "panel_start": first.isoformat(), "panel_end": last.isoformat(),
    }
    con.print(
        f"[1/5] 面板就绪：永续 {data_info['n_perp_rows']:,} 行 / {data_info['n_perp_symbols']} 个合约，现货 {data_info['n_spot_rows']:,} 行 / "
        f"{data_info['n_spot_symbols']} 个现货对，metrics {data_info['n_metrics_rows']:,} 行，{first:%Y-%m-%d} ~ {last:%Y-%m-%d} UTC"
        + ("（合成行情）" if smoke else "")
    )
    spec = T3_ASVOL
    params = a0.load_params(spec, root)
    params = a0._smoke_windows(params, world) if smoke else params
    initial = params.carry.account.initial_equity
    inputs = a0.prepare_inputs(spec, params, world)
    con.print(f"[2/5] {spec.label}（{spec.run_id}）5 档成本完整重放，并与入库汇总核对 ...")
    levels, maker = tq.run_tri_levels(inputs["cta"], params, inputs["carry"], inputs["oi"])
    fee = params.carry.cost.fee_perp_one_way
    result = levels[fee].result
    assert result.oi_result is not None
    base = summarize_level(levels[fee], out_dir, "base", initial_equity=initial)
    for cost, level in levels.items():
        if cost != fee:
            level.result.ledger.write_csv(out_dir / f"base_cost{_tag(cost)}_hourly_ledger.csv")
    if maker is not None:
        maker.result.ledger.write_csv(out_dir / f"base_{MAKER}_hourly_ledger.csv")
    committed = None if smoke else a0.committed_summary(spec, params)
    if committed is None and not smoke:
        raise RuntimeError(f"{spec.label}（{spec.run_id}）还没有入库的运行汇总，请先跑 {spec.config} 的正式实验")
    own = top_windows(result.oi_result.trades)
    baseline = baseline_block(levels, maker, committed, params=params, own_windows=own)
    con.print("[3/5] OI_Rev 事件归组与前 1 / 2 / 3 大事件的屏蔽重放（自身窗口 + 共用 T3 窗口）...")
    shared = shared_t3_windows(root, smoke=smoke, world=world)
    cache: dict[tuple[tuple[datetime, datetime], ...], dict[str, Any]] = {}

    def replay(windows: list[tuple[datetime, datetime]], name: str) -> dict[str, Any]:
        """同一组窗口只重放一次（自身窗口与共用窗口相同时两张表引用同一次重放）。"""
        if not windows:  # 没有可屏蔽的事件（事件数不足 k）：重放就是原账本
            return {**base, "masked_events": [], "n_signals_blocked": 0, "masked_nothing": True}
        if tuple(windows) not in cache:
            cache[tuple(windows)] = masked_replay(params, inputs, windows, out_dir, name, initial_equity=initial)
        return cache[tuple(windows)]

    own_rows: list[dict[str, Any]] = []
    shared_rows: list[dict[str, Any]] = []
    for k in (0, *KS):
        if k == 0:
            own_rows.append({"k": 0, **base})
            shared_rows.append({"k": 0, **base, "t3_published": shared["published"].get(0)})
            continue
        same = own[k] == shared["windows"][k]
        own_rows.append({"k": k, "same_as_shared": same, **replay(own[k], f"leave_top{k}" if same else f"leave_top{k}_own")})
        shared_rows.append({
            "k": k, "same_as_own": same, "t3_published": shared["published"].get(k),
            **replay(shared["windows"][k], f"leave_top{k}" if same else f"leave_top{k}_t3win"),
        })
    own2 = next(row for row in own_rows if row["k"] == 2)["metrics"]["sharpe"]
    shared2 = next(row for row in shared_rows if row["k"] == 2)["metrics"]["sharpe"]
    research = {
        "floor": RESEARCH_FLOOR, "note": RESEARCH_NOTE, "own_leave_top2_sharpe": own2, "shared_leave_top2_sharpe": shared2,
        "own_below_floor": None if own2 is None else own2 < RESEARCH_FLOOR,
        "shared_below_floor": None if shared2 is None else shared2 < RESEARCH_FLOOR,
        "t3_published_leave_top2_sharpe": (shared["published"].get(2) or {}).get("sharpe"),
    }
    con.print("[4/5] CTA 前 5 笔 / 前 5 币种与 Carry 按开仓月份的归因 ...")
    cta = cta_attribution(result.cta_result.trades, out_dir)
    carry = carry_attribution(result.carry_result.trades, result.ledger, result.timestamps, out_dir)
    audit: dict[str, Any] = {
        "run_id": AUDIT_FOLDER, "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "smoke": smoke,
        "window": {
            "label": WINDOW_LABEL, "oos_start": params.carry.oos_start.isoformat(), "oos_end": params.carry.oos_end.isoformat(),
            "n_hours": int(result.timestamps.len()), "n_days": int(levels[fee].metrics["n_days"]), "n_months": params.n_months,
        },
        "data": data_info,
        "config": {"run_id": spec.run_id, "config": spec.config, "config_line": tq.config_line(params), "cost_perp_one_way": fee},
        "baseline": baseline,
        "events": {
            "own": event_summary(result.oi_result.trades),
            "shared_t3": {key: shared[key] for key in ("source", "published_file", "cross_check", "events")},
            "same_windows": {str(k): own[k] == shared["windows"][k] for k in KS},
        },
        "replays": {"own": own_rows, "shared_t3": shared_rows},
        "research_reference": research,
        "cta": cta, "carry": carry,
    }
    audit["elapsed_sec"] = time.perf_counter() - started
    con.print("[5/5] 落盘 ...")
    report_dir = None if smoke or not write_report else (Path(reports_dir) if reports_dir is not None else root / "reports" / "portfolio" / AUDIT_FOLDER)
    write_audit(audit, out_dir, report_dir)
    con.print(f"审计汇总已写入 {out_dir}" + (f"，并入库到 {report_dir}" if report_dir is not None else ""))
    return audit


def write_audit(result: dict[str, Any], out_dir: Path, report_dir: Path | None) -> None:
    """写 ``t3_asvol_audit.json`` / ``t3_asvol_audit.md``：明细目录里总有一份，给了 ``report_dir`` 时再写一份入库的。"""
    payload = json.dumps(cr.jsonable(result), ensure_ascii=False, indent=2)
    markdown = audit_markdown(result)
    for folder in (out_dir, report_dir):
        if folder is None:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{AUDIT_NAME}.json").write_text(payload, encoding="utf-8")
        (folder / f"{AUDIT_NAME}.md").write_text(markdown, encoding="utf-8")


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _clock(value: Any) -> str:
    return "-" if value is None else str(value)[:16].replace("T", " ")


def _kept(value: Any, base: Any) -> str:
    """相对原账本的保留比例（原值不为正时记 -）。"""
    return "-" if value is None or base is None or base <= 0.0 else _pct(float(value) / float(base), 1)


def _delta(value: Any, base: Any) -> str:
    if value is None or base is None:
        return "-"
    diff = float(value) - float(base)
    return f"{0.0 if abs(diff) < 5e-5 else diff:+.4f}"  # 小于半个显示单位的尘埃（含负零）统一记 +0.0000


def _masked(row: dict[str, Any]) -> str:
    return "、".join(f"{_clock(start)} ~ {_clock(end)}" for start, end in row["masked_events"]) or "-"


ACCOUNT_HEADER: tuple[str, ...] = (
    "剔除", "被屏蔽的事件（首笔 ~ 末笔入场，UTC）", "被屏蔽的信号柱数", "账户净收益", "净收益保留", "净年化", "净夏普", "净夏普保留",
    "日线最大回撤", "小时级最大回撤", "OI_Rev 已平仓笔数 / 独立事件数", "账务恒等式最大误差",
)
PILLAR_HEADER: tuple[str, ...] = (
    "剔除", "账户累计损益", "CTA 累计损益", "Carry 累计损益", "OI_Rev 累计损益", "CTA 占比", "Carry 占比", "OI_Rev 占比", "ΔCTA", "ΔCarry",
    "ΔOI_Rev", "OI_Rev 腿已平仓净损益",
)
ACCOUNT_NOTE = (
    "每次都从初始现金完整重跑统一账户（基准成本档），CTA 与 Carry 腿的规则和风险预算不变，各腿实际仓位随权益自然变化；损益为初始净值"
    "单位，「保留」= 相对原账本的比例（原值不为正时记 -）。"
)
PILLAR_NOTE = (
    "各支柱累计损益 = 已实现损益 − 手续费 + 资金费 + 期末浮动，三者之和 = 账户累计损益；占比的分母是账户累计损益。Δ = 相对原账本的"
    "变化（正 = 该支柱在重放里赚得更多）。"
)


def _account_cells(row: dict[str, Any], base: dict[str, Any]) -> tuple[str, ...]:
    metrics = row["metrics"]
    return (
        "原账本" if row["k"] == 0 else f"前 {row['k']} 大事件", "-" if row["k"] == 0 else _masked(row),
        "-" if row["k"] == 0 else str(row["n_signals_blocked"]),
        _pct(metrics["total_return"]), _kept(metrics["total_return"], base["metrics"]["total_return"]), _pct(metrics["ann_return"]),
        _num(metrics["sharpe"]), _kept(metrics["sharpe"], base["metrics"]["sharpe"]), _pct(metrics["max_drawdown"]),
        _pct(metrics["max_drawdown_hourly"]),
        f"{row['oi_leg']['n_trades']} / {row['oi_leg']['n_events']}",
        f"{max(row['account_check'].values()):.1e}",
    )


def _pillar_cells(row: dict[str, Any], base: dict[str, Any]) -> tuple[str, ...]:
    pillars, origin = row["pillars"], base["pillars"]
    return (
        "原账本" if row["k"] == 0 else f"前 {row['k']} 大事件", _pct(pillars["total_pnl"]), _pct(pillars["cta_pnl"]), _pct(pillars["carry_pnl"]),
        _pct(pillars["oi_pnl"]), _pct(pillars["cta_share_of_pnl"], 1), _pct(pillars["carry_share_of_pnl"], 1), _pct(pillars["oi_share_of_pnl"], 1),
        _delta(pillars["cta_pnl"], origin["cta_pnl"]), _delta(pillars["carry_pnl"], origin["carry_pnl"]),
        _delta(pillars["oi_pnl"], origin["oi_pnl"]), _pct(row["oi_leg"]["sum_net_pnl"]),
    )


def _event_row(label: str, block: dict[str, Any]) -> tuple[str, ...]:
    return (
        label, str(block["n_trades"]), str(block["n_events"]), _pct(block["sum_net_pnl"]),
        *(_pct(block["top_share"][f"top{k}"]["share_of_net"], 1) for k in (1, 2, 3, 5, 10)),
    )


def _carry_cells(row: dict[str, Any], span: str) -> tuple[str, ...]:
    return (
        row["label"], span, str(row["n_trades"]), str(row["n_symbols"]), _pct(row["entry_notional"]), _num(row["notional_hours"], 1),
        _num(row["avg_holding_hours"], 1), _pct(row["basis_pnl"]), _pct(row["funding_pnl"]), _pct(row["fees"]), _pct(row["net_pnl"]),
    )


def audit_markdown(result: dict[str, Any]) -> str:
    window, data, config, baseline = result["window"], result["data"], result["config"], result["baseline"]
    events, replays, research, cta, carry = result["events"], result["replays"], result["research_reference"], result["cta"], result["carry"]
    own, shared_rows = replays["own"], replays["shared_t3"]
    data_line = "**合成行情（冒烟测试，指标无实际意义）**" if result["smoke"] else (
        f"永续 {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 个合约，现货 {data['n_spot_rows']:,} 行 / {data['n_spot_symbols']} 个现货对，"
        f"metrics {data['n_metrics_rows']:,} 行（零新下载，只读本地面板）"
    )
    if not baseline["committed_available"]:
        reproduced = "没有入库汇总可比（冒烟模式），下面只列进程内重跑的结果。"
    elif not baseline["affected"]:
        reproduced = f"进程内重跑的 5 档成本与入库汇总逐项一致（最大偏差 {baseline['max_abs_diff']:.2e}），规格书「应约」参考值全部对上。"
    else:
        reproduced = (
            f"**进程内重跑与入库汇总 / 规格书参考值存在偏差，受影响的比较项：{'、'.join(baseline['affected'])}**"
            "（规格书 1.1.2：只标记、不阻塞其余子任务；两张重放表都以进程内的原账本为参照，内部自洽）。"
        )
    at = {row["k"]: row["metrics"]["sharpe"] for row in own}
    bt3 = {row["k"]: row["metrics"]["sharpe"] for row in shared_rows}
    below = [label for label, flag in (("自身窗口", research["own_below_floor"]), ("共用 T3 窗口", research["shared_below_floor"])) if flag]
    if len(below) == 2:
        outcome = "两种窗口下都跌破，建议暂缓增加 OI_Rev 风险预算"
    elif below:
        outcome = f"{'与'.join(below)}跌破，建议暂缓增加 OI_Rev 风险预算"
    else:
        outcome = "两种窗口下都未跌破"
    reference = f"研究警戒参考 {research['floor']:g}（{research['note']}）：{outcome}"
    header = [
        "# 阶段十一任务一：T3_ASVOL P0 深度审计", "",
        f"- run_id：`{result['run_id']}`；审计对象：`{config['run_id']}`（T3_ASVOL，`{config['config']}`）",
        f"- 数据：{data_line}；面板 {data['panel_start'][:10]} ~ {data['panel_end'][:10]} UTC",
        f"- 样本外窗口：{window['oos_start'][:10]} ~ {window['oos_end'][:10]} UTC（{window['n_days']} 天，{window['n_hours']:,} 小时）",
        f"- 窗口性质：{window['label']}",
        f"- 配置：{config['config_line']}",
        f"- 成本：永续单边 {config['cost_perp_one_way']:.3%}（基准）；核对 5 档 = 0.05% / 0.08% / 0.10% / 0.15% + 小资金 Maker 专项档"
        "（现货与 Maker 特例沿用原配置）+ 真实资金费率",
        f"- 基准复现：{reproduced}",
        f"- 事件屏蔽：剔除自身前 2 / 3 大事件后账户净夏普 {_num(at.get(2))} / {_num(at.get(3))}（原账本 {_num(at.get(0))}）；"
        f"共用 T3 窗口下 {_num(bt3.get(2))} / {_num(bt3.get(3))}。",
        f"- {reference}；无论是否跌破都不构成组合层 Gate 3 验收通过，本报告的全部结论都需要前向验证。", "",
    ]
    sections = [cr.Section(
        "1.1 基准复现核对（进程内重跑 5 档成本，与已入库汇总逐项比较）",
        ("成本档", "永续单边", "现货单边", "CTA 缺线强平 Taker 单边", "净收益", "净年化", "净夏普", "日线最大回撤", "小时级最大回撤",
         "CTA / Carry / OI_Rev 已平仓笔数", "与入库汇总的最大偏差", "核对"),
        tuple(
            (
                "Maker" if row["tag"] == MAKER else _pct(row["cost_perp_one_way"], 2), _pct(row["cost_perp_one_way"], 3),
                _pct(row["fee_spot_one_way"], 2), _pct(row["fee_taker_one_way"], 2), _pct(row["metrics"]["total_return"]),
                _pct(row["metrics"]["ann_return"]), _num(row["metrics"]["sharpe"]), _pct(row["metrics"]["max_drawdown"]),
                _pct(row["metrics"]["max_drawdown_hourly"]), " / ".join(str(row["n_trades"][leg]) for leg in ("cta", "carry", "oi")),
                "-" if not row["committed_diff"] or row["committed_diff"]["max_abs_diff"] is None else f"{row['committed_diff']['max_abs_diff']:.2e}",
                "-" if not row["committed_diff"] else ("一致" if not row["committed_diff"]["failed"] else "不一致：" + "、".join(row["committed_diff"]["failed"])),
            )
            for row in baseline["levels"]
        ),
        note="每档都从初始现金完整独立重放；损益为初始净值单位。「与入库汇总的最大偏差」= 绩效指标逐项比较的最大绝对偏差"
        f"（容差 {a0.BASELINE_TOL:g}）；有入库汇总时另核对三条腿的已平仓笔数。",
    )]
    sections.append(cr.Section(
        "规格书「应约」参考值核对",
        ("成本档", "指标", "规格书参考值", "进程内重跑", "是否对上"),
        tuple(
            (
                _pct(float(item["cost_perp_one_way"]), 2), METRIC_LABELS[item["metric"]],
                _num(item["expected"], item["digits"]) if item["metric"] == "sharpe" else _pct(item["expected"], 2),
                "-" if item["actual"] is None else (_num(item["actual"], item["digits"]) if item["metric"] == "sharpe" else _pct(item["actual"])),
                "-" if item["actual"] is None else ("对上" if item["matched"] else "对不上"),
            )
            for item in baseline["spec_reference"]
        ),
        note="规格书 0.2 / 1.1 给的是四舍五入后的参考值（如 -13.26%、1.10）；「对上」= 进程内重跑值四舍五入到同样的位数后相等。",
    ))
    local, t3 = baseline["local"], events["shared_t3"]
    sections.append(cr.Section(
        "与本地留存明细、阶段八已公布窗口的交叉核对",
        ("核对项", "来源", "结果"),
        (
            ("进程内基准档账本 vs 本地 hourly_ledger.csv", "-" if local["ledger"] is None else local["ledger"]["file"],
             "本地明细不存在，未核对" if local["ledger"] is None else (
                 f"逐小时权益最大偏差 {local['ledger']['max_abs_equity_diff']:.2e}，{'一致' if local['ledger']['matched'] else '**不一致**'}"
                 if local["ledger"]["max_abs_equity_diff"] is not None else "**行数不同**"
             )),
            ("进程内事件窗口 vs 本地 oi_trades.csv 重新归组", "-" if local["oi_windows"] is None else local["oi_windows"]["file"],
             "本地明细不存在，未核对" if local["oi_windows"] is None else ("一致" if local["oi_windows"]["matched"] else "**不一致**")),
            ("共用 T3 窗口", t3["published_file"] or "冒烟：进程内重跑 T3",
             "未核对（本地 T3 明细不存在）" if t3["cross_check"] is None else f"与 {t3['cross_check']['file']} 重新归组的结果一致"),
        ),
        note="表 B 的 T3 事件窗口来自阶段八 P0-02 已公布的名单；本地 T3 的 OI_Rev 逐笔记录存在时必须与它重新归组的结果一致，否则报错。",
    ))
    own_events = events["own"]
    sections.append(cr.Section(
        "1.2.1 OI_Rev 市场冲击事件集中度（基准成本档，已平仓；相邻入场间隔 ≤ 24 小时归入同一事件）",
        ("账本", "交易笔数", "独立事件数", "OI_Rev 腿净损益", "Top-1 占比", "Top-2 占比", "Top-3 占比", "Top-5 占比", "Top-10 占比"),
        (
            _event_row(f"{config['run_id']}（T3_ASVOL 自身）", own_events),
            _event_row("T3（共用窗口的来源）", t3["events"]),
        ),
        note="占比 = 按净利降序的前 k 个事件的净损益 / 全腿已平仓净损益（不为正时记 -）；损益为初始净值单位。T3 一行在冒烟模式下来自进程内重跑。",
    ))
    sections.append(cr.Section(
        f"OI_Rev 按净利降序的前 {a0.TOP_EVENT_ROWS} 个独立事件 · T3_ASVOL 自身账本",
        ("名次", "事件号", "首笔入场（UTC）", "末笔入场（UTC）", "笔数", "币种数", "其中硬止损", "净损益", "占全腿已平仓净利"),
        tuple(
            (
                str(row["rank"]), str(row["event_id"]), _clock(row["start"]), _clock(row["end"]), str(row["n_trades"]), str(row["n_symbols"]),
                str(row["n_stop"]), _pct(row["net_pnl"]), _pct(row["share_of_net"], 1),
            )
            for row in own_events["top10"]
        ),
        note="事件号按首笔入场时间排序；不足 10 个事件时有多少列多少。",
    ))
    base = own[0]
    sections.append(cr.Section(
        "表 A · 屏蔽 T3_ASVOL 自身前 1 / 2 / 3 大事件后的完整统一账户重放（账户层面，基准成本档）",
        ACCOUNT_HEADER, tuple(_account_cells(row, base) for row in own),
        note=ACCOUNT_NOTE + "每次重放后都断言被屏蔽时段内没有任何 OI_Rev 开仓。",
    ))
    sections.append(cr.Section(
        "表 A · 各支柱贡献（屏蔽 T3_ASVOL 自身前 1 / 2 / 3 大事件）", PILLAR_HEADER, tuple(_pillar_cells(row, base) for row in own), note=PILLAR_NOTE,
    ))
    base = shared_rows[0]
    same = all(events["same_windows"].values())
    sections.append(cr.Section(
        "表 B · 共用阶段八 T3 事件窗口重放 T3_ASVOL（账户层面，基准成本档）",
        (*ACCOUNT_HEADER[:8], "T3 同窗净夏普（阶段八已公布）", *ACCOUNT_HEADER[8:]),
        tuple(
            (*cells[:8], _num((row["t3_published"] or {}).get("sharpe")), *cells[8:])
            for row, cells in ((row, _account_cells(row, base)) for row in shared_rows)
        ),
        note=ACCOUNT_NOTE + "窗口取自阶段八 P0-02 已公布的 T3 前 1 / 2 / 3 大事件（与 T3 的 1.03 / 0.94 同窗并列）。"
        + ("T3_ASVOL 自身的前 1 / 2 / 3 大事件与 T3 的事件窗口完全相同，两张表是同一批重放。" if same else
           "T3_ASVOL 自身的事件窗口与 T3 不完全相同，两张表各自重放（见各行「被屏蔽的事件」）。"),
    ))
    sections.append(cr.Section(
        "表 B · 各支柱贡献（共用阶段八 T3 事件窗口）", PILLAR_HEADER, tuple(_pillar_cells(row, base) for row in shared_rows), note=PILLAR_NOTE,
    ))
    published = research["t3_published_leave_top2_sharpe"]
    sections.append(cr.Section(
        "研究警戒参考（0.85，借用自阶段八对 T3 的预登记门槛；不是对 T3_ASVOL 的预登记判据）",
        ("重放口径", "剔除前 2 大事件后的净夏普", "警戒参考", "是否跌破"),
        (
            ("T3_ASVOL · 自身窗口", _num(research["own_leave_top2_sharpe"]), f"{research['floor']:g}", _flag(research["own_below_floor"])),
            ("T3_ASVOL · 共用 T3 窗口", _num(research["shared_leave_top2_sharpe"]), f"{research['floor']:g}", _flag(research["shared_below_floor"])),
            ("T3（阶段八已公布）", _num(published), f"{research['floor']:g}", "-" if published is None else _flag(published < research["floor"])),
        ),
        note=f"{research['note']}。跌破建议暂缓增加 OI_Rev 风险预算；未跌破亦不构成组合层 Gate 3 验收通过。",
    ))
    sections.append(cr.Section(
        "1.3.1 CTA 腿利润来源（基准成本档，已平仓交易）",
        ("项目", "取值"),
        (
            ("交易样本数 N（已平仓）", str(cta["n_trades"])), ("有交易的合约数", str(cta["n_symbols"])),
            ("净利润分母：全部已平仓交易的净损益合计", _pct(cta["sum_net_pnl"])),
            ("毛利 A：逐笔净损益中正部分的合计", _pct(cta["gross_profit_trades"])),
            ("毛利 B：各币种净损益中正部分的合计 / 毛亏损", f"{_pct(cta['gross_profit'])} / {_pct(cta['gross_loss'])}"),
            ("前 5 笔交易的净损益合计", _pct(cta["top5_trades_net"])),
            ("前 5 笔交易净利占比（分母 = 全部已平仓净损益）", _pct(cta["top5_trades_share_of_net"], 1)),
            ("前 5 笔交易占毛利 A 的比例", _pct(cta["top5_trades_share_of_gross_profit"], 1)),
            ("前 5 大币种的净损益合计", _pct(cta["top5_symbols_net"])),
            ("前 5 大币种净利占比（分母 = 全部已平仓净损益）", _pct(cta["top5_symbols_share_of_net"], 1)),
            ("前 5 大币种占毛利 B 的比例（与入库汇总的集中度审计同口径）", _pct(cta["top5_symbols_share_of_gross_profit"], 1)),
        ),
        note="与入库汇总的集中度审计同一口径；分母不为正时占比记 -。毛利 A 按逐笔、毛利 B 按币种归集后取正部分，两个量不同，分开列。损益为初始净值单位。",
    ))
    sections.append(cr.Section(
        "CTA 净损益最大的前 5 笔交易",
        ("名次", "合约", "方向", "入场（UTC）", "离场（UTC）", "离场原因", "持有小时", "开仓权重", "净损益", "占全部已平仓净损益"),
        tuple(
            (
                str(rank), row["symbol"], row["side"], _clock(row["entry_time"]), _clock(row["exit_time"]), row["exit_reason"],
                _num(row["holding_hours"], 0), _pct(row["weight"]), _pct(row["net_pnl"]), _pct(row["share_of_net"], 1),
            )
            for rank, row in enumerate(cta["top5_trades"], start=1)
        ),
        note="一笔 = 一条已平仓的交易记录；净损益 = 价格损益 + 资金费 − 手续费。",
    ))
    sections.append(cr.Section(
        "CTA 净损益最大的前 5 个币种",
        ("名次", "合约", "笔数", "净损益", "胜率", "平均持有小时", "平均开仓权重", "占全部已平仓净损益"),
        tuple(
            (
                str(rank), row["symbol"], str(row["n_trades"]), _pct(row["sum_net_pnl"]), _pct(row["win_rate"], 1),
                _num(row["avg_holding_hours"], 1), _pct(row["avg_weight"]),
                _pct(row["sum_net_pnl"] / cta["sum_net_pnl"], 1) if cta["sum_net_pnl"] > 0.0 else "-",
            )
            for rank, row in enumerate(cta["top5_symbols"], start=1)
        ),
        note="币种净损益 = 该合约全部已平仓交易的净损益之和。",
    ))
    sections.append(cr.Section(
        "1.3.2 Carry 腿按开仓月份的归因（基准成本档，已平仓交易逐笔归集）",
        ("开仓月份", "笔数", "币种数", "开仓名义合计", "名义 × 持有小时（净值单位 × 小时）", "平均持有小时", "基差损益", "资金费收支", "手续费", "净损益"),
        tuple(
            (
                row["entry_month"], str(row["n_trades"]), str(row["n_symbols"]), _pct(row["entry_notional"]), _num(row["notional_hours"], 1),
                _num(row["avg_holding_hours"], 1), _pct(row["basis_pnl"]), _pct(row["funding_pnl"]), _pct(row["fees"]), _pct(row["net_pnl"]),
            )
            for row in carry["by_entry_month"]
        ),
        note="基差损益 = 现货腿损益 + 永续腿损益；资金费收支 + 为收入；手续费 = 现货与永续两腿开平仓手续费之和；四项逐笔满足 "
        "基差 + 资金费 − 手续费 = 净损益。开仓名义合计 = 该月开仓的永续腿名义之和，名义 × 持有小时 = Σ 开仓名义 × 持有小时"
        "（初始净值单位 × 小时）；没有已平仓交易的月份不列。",
    ))
    cohort = carry["by_entry_cohort"]
    sections.append(cr.Section(
        "Carry 2025 全年 vs 2026-01 ~ 2026-11（按开仓月份归集；规格书主口径）",
        ("对比期", "开仓月份", "笔数", "币种数", "开仓名义合计", "名义 × 持有小时（净值单位 × 小时）", "平均持有小时", "基差损益", "资金费收支", "手续费", "净损益"),
        (
            *(_carry_cells(row, f"{row['start'][:10]} ~ {row['end'][:10]}") for row in cohort["periods"]),
            _carry_cells(cohort["rest"], "、".join(cohort["rest"]["months"]) or "-"),
            _carry_cells(cohort["all"], "全部"),
        ),
        note="一笔交易的整体损益全部记在它的开仓月份；资金占用 = 该组交易的开仓名义合计与名义 × 持有小时（初始净值单位）。",
    ))
    sections.append(cr.Section(
        "Carry 2025 全年 vs 2026-01 ~ 2026-11（按自然期入账：小时账本在该期间内的流量）",
        ("期间", "小时数", "期内平仓笔数", "平均在场永续名义", "平均现货权重", "基差损益（已实现）", "资金费收支", "手续费", "净损益"),
        tuple(
            (
                row["label"], str(row["n_hours"]), str(row["n_trades_closed"]), _pct(row["avg_perp_notional"]), _pct(row["avg_spot_weight"]),
                _pct(row["basis_pnl"]), _pct(row["funding_pnl"]), _pct(row["fees"]), _pct(row["net_pnl"]),
            )
            for row in carry["by_calendar"]
        ),
        note="同一笔交易的损益可能跨期（已实现基差在平仓小时入账、资金费按结算小时入账），所以与上一张按开仓月份归集的表不同；"
        "资金占用 = 期间内逐小时在场的永续腿名义 / 现货权重平均值（初始净值单位）。",
    ))
    return cr.markdown_report(header, sections)


def _flag(flag: bool | None) -> str:
    return "-" if flag is None else ("跌破" if flag else "未跌破")
