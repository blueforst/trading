"""【Q1_GUARD 只读前瞻模拟盘 · 不可篡改日志 + 状态看板】（docs/PHASE13B_PAPER_RUNNER_SPEC.md 第 3 节第 4 条）。

哈希链日志 ``ledger.jsonl``
---------------------------
每个小时一条记录，带 ``prev_hash`` 与 ``hash``：``hash = SHA-256(记录本身 + 上一条的 hash)``，创世记录的 ``prev_hash`` 全 0。
任何一条被改写，它之后的整条链都对不上。每次运行都是「从头重算整条账本 → 与已有记录逐条比对 → 只追加新小时」：
已有的记录重算后哈希必须一致（不一致说明账本被改过，或重算不再可复现），这时报错、一个字节都不写。
记录只含数据：该小时两条账本的完整视图、订单与成交，不含运行时刻、代码版本或路径（它们登记在入库汇总里），所以同一份行情缓存与
冻结模型重跑逐位相同；已入账小时之后的原始缓存才允许续传（见 :mod:`src.paper.market_feed`）。

入库汇总
--------
``reports/paper/q1_guard_status.md`` 与 ``reports/paper/q1_guard_catchup_summary.json``：区间覆盖与数据完整性、双账本绩效对比、
四腿归因与当前虚拟持仓、实时 ``bookTicker`` 价差统计、告警栏。全部数字都由落盘的账本算出，汇总 JSON 是 Markdown 的唯一来源。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..carry import metrics as cm
from . import shadow_ledger as sl

GENESIS = "0" * 64
LEDGER_NAME = "ledger.jsonl"
QTY_DUST = 1e-9  # AI 腿净数量的浮点残渣：全平之后绝对值不超过它的净数量视为空仓（初始净值单位下的数量）
STATUS_NAME = "q1_guard_status.md"
SUMMARY_NAME = "q1_guard_catchup_summary.json"
VIEW: dict[str, pl.DataType] = {  # 两条账本共用的逐小时视图（初始净值单位；展示时乘初始虚拟权益）
    "timestamp": pl.Datetime("ms", "UTC"),
    "equity": pl.Float64, "usdt_cash": pl.Float64, "spot_mv": pl.Float64, "perp_upnl": pl.Float64, "perp_gross_notional": pl.Float64,
    "futures_equity": pl.Float64, "margin_ratio": pl.Float64, "leverage": pl.Float64,
    "cta_unrealized": pl.Float64, "cta_gross": pl.Float64, "carry_unrealized": pl.Float64, "carry_perp_gross": pl.Float64,
    "carry_spot_mv": pl.Float64, "oi_unrealized": pl.Float64, "oi_gross": pl.Float64, "ai_unrealized": pl.Float64, "ai_gross": pl.Float64,
    "n_long": pl.UInt32, "n_short": pl.UInt32,
    "realized_total": pl.Float64, "funding_total": pl.Float64, "fees": pl.Float64,  # 该小时内的流量
}
_BASELINE_MAP: dict[str, str] = {  # 共用视图的列名 → 账本 A 账本里的列名
    "usdt_cash": "usdt_cash", "spot_mv": "spot_mv", "carry_spot_mv": "spot_mv", "perp_upnl": "perp_upnl",
    "perp_gross_notional": "perp_gross_notional", "futures_equity": "futures_equity", "margin_ratio": "margin_ratio",
    "cta_unrealized": "cta_unrealized", "cta_gross": "cta_gross_notional", "carry_unrealized": "carry_unrealized",
    "carry_perp_gross": "carry_perp_notional", "oi_unrealized": "oi_unrealized", "oi_gross": "oi_gross_notional",
    "ai_unrealized": "ai_unrealized", "ai_gross": "ai_gross_notional", "n_long": "n_long", "n_short": "n_short",
}
_SHADOW_MAP: dict[str, str] = {  # 影子账本的列名 → 共用视图的列名
    "timestamp": "timestamp", "equity": "equity", "cash": "usdt_cash", "spot_mv": "spot_mv", "perp_upnl": "perp_upnl",
    "perp_gross_notional": "perp_gross_notional", "futures_equity": "futures_equity", "margin_ratio": "margin_ratio", "leverage": "leverage",
    "cta_upnl": "cta_unrealized", "cta_gross": "cta_gross", "carry_upnl": "carry_unrealized", "carry_perp_gross": "carry_perp_gross",
    "carry_spot_mv": "carry_spot_mv", "oi_upnl": "oi_unrealized", "oi_gross": "oi_gross", "ai_upnl": "ai_unrealized", "ai_gross": "ai_gross",
    "n_long": "n_long", "n_short": "n_short", "realized_pnl": "realized_total", "funding_pnl": "funding_total", "fees": "fees",
}
A_FEE_COLUMNS: tuple[str, ...] = ("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees", "ai_fees")
A_REALIZED_COLUMNS: tuple[str, ...] = ("cta_realized_pnl", "carry_realized_pnl", "oi_realized_pnl", "ai_realized_pnl")
A_FUNDING_COLUMNS: tuple[str, ...] = ("cta_funding_pnl", "carry_funding_pnl", "oi_funding_pnl", "ai_funding_pnl")


# --------------------------------------------------------------------------------------
# 哈希链日志
# --------------------------------------------------------------------------------------
def _default(value: Any) -> Any:
    if isinstance(value, (datetime, np.datetime64)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _dump(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_default)


def record_hash(record: dict[str, Any], prev_hash: str) -> str:
    return hashlib.sha256((_dump(record) + prev_hash).encode("utf-8")).hexdigest()


def clean(value: Any) -> Any:
    """落盘 / 入链之前的规范化：非有限浮点记 ``None``，numpy 标量转 Python 标量，嵌套逐层处理。"""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, np.datetime64)):
        return str(value)
    return value


def verify_chain(text: str) -> list[dict[str, Any]]:
    """逐条校验已有日志的哈希链；任何一条对不上即 ``RuntimeError``（账本被改写或文件损坏）。"""
    records: list[dict[str, Any]] = []
    prev = GENESIS
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            stored, prev_stored = record.pop("hash"), record.pop("prev_hash")
        except (ValueError, KeyError) as error:
            raise RuntimeError(f"账本第 {number} 行无法解析（{error}）") from error
        if prev_stored != prev or record_hash(record, prev) != stored:
            raise RuntimeError(f"账本第 {number} 行与哈希链对不上：日志被改写或损坏，拒绝继续")
        record.update(prev_hash=prev_stored, hash=stored)
        records.append(record)
        prev = stored
    return records


def update_ledger(path: Path, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """把重算出的整条账本并入 ``ledger.jsonl``：已有的小时逐条比对哈希（必须一致），只追加新小时。"""
    kept = verify_chain(path.read_text(encoding="utf-8")) if path.exists() else []
    if len(records) < len(kept):
        raise RuntimeError(f"重算出的账本（{len(records)} 条）比已有日志（{len(kept)} 条）短：行情缓存或冻结模型变了，拒绝覆盖")
    prev, fresh = GENESIS, []
    for index, record in enumerate(records):
        body = clean(dict(record))
        digest = record_hash(body, prev)
        if index < len(kept):
            if digest != kept[index]["hash"]:
                raise RuntimeError(
                    f"第 {index + 1} 条记录（{body.get('utc_ts')}）与已有日志不一致：账本被改写过，或重算不再逐位可复现，拒绝追加"
                )
        else:
            fresh.append({**body, "prev_hash": prev, "hash": digest})
        prev = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for row in fresh:
            handle.write(_dump(row) + "\n")
    return {"n_existing": len(kept), "n_appended": len(fresh), "n_records": len(kept) + len(fresh), "last_hash": prev}


# --------------------------------------------------------------------------------------
# 逐小时视图与账户摘要
# --------------------------------------------------------------------------------------
def baseline_view(ledger: pl.DataFrame) -> pl.DataFrame:
    """账本 A（四支柱统一账户账本）→ 两条账本共用的逐小时视图。"""
    frame = ledger.select(
        "timestamp", "equity", *[pl.col(source).alias(name) for name, source in _BASELINE_MAP.items()],
        pl.sum_horizontal([pl.col(name).fill_null(0.0) for name in A_REALIZED_COLUMNS]).alias("realized_total"),
        pl.sum_horizontal([pl.col(name).fill_null(0.0) for name in A_FUNDING_COLUMNS]).alias("funding_total"),
        pl.sum_horizontal([pl.col(name).fill_null(0.0) for name in A_FEE_COLUMNS]).alias("fees"),
        pl.when(pl.col("futures_equity") > 0.0).then(pl.col("perp_gross_notional") / pl.col("futures_equity")).otherwise(None).alias("leverage"),
    )
    return frame.select([pl.col(name).cast(VIEW[name], strict=False) for name in VIEW])


def shadow_view(ledger: pl.DataFrame) -> pl.DataFrame:
    """账本 B（影子账本）→ 同一个视图。"""
    return ledger.select([pl.col(shadow).alias(view) for shadow, view in _SHADOW_MAP.items()]).select(
        [pl.col(name).cast(VIEW[name], strict=False) for name in VIEW]
    )


def account_block(view: pl.DataFrame, *, scale: float, initial_equity: float, periods_per_year: int, attribution: dict[str, Any]) -> dict[str, Any]:
    """一条账本的全窗摘要（USDT 口径）：绩效指标、最低保证金率、最高盘后杠杆、费用与四腿归因。"""
    if not view.height:
        raise ValueError("账本是空的")
    equity = view["equity"].to_numpy() * scale
    metrics = cm.evaluate(view["timestamp"], equity, None, initial_equity=initial_equity * scale, periods_per_year=periods_per_year)
    ratio, leverage = view["margin_ratio"].drop_nulls(), view["leverage"].drop_nulls()
    leverage = leverage.filter(leverage.is_finite())
    return {
        **{key: metrics.get(key) for key in ("n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly")},
        "equity_end": float(equity[-1]), "equity_peak": float(equity.max()), "equity_trough": float(equity.min()),
        "min_margin_ratio": float(ratio.min()) if ratio.len() else None,
        "max_leverage_after_hours": float(leverage.max()) if leverage.len() else None,
        "fees_total": float(view["fees"].sum()) * scale, "funding_total": float(view["funding_total"].sum()) * scale,
        "realized_total": float(view["realized_total"].sum()) * scale,
        "n_hours": int(view.height),
        "legs": {key: (value * scale if isinstance(value, (int, float)) and value is not None else value) for key, value in attribution.items()},
    }


def shadow_attribution(shadow: Any) -> dict[str, Any]:
    """账本 B 的四腿归因（初始净值单位）：各腿 ``已实现 + 资金费 − 费用 + 期末浮动``（Carry 含现货浮动）。"""
    pnl = {}
    for leg in ("cta", "carry", "oi", "ai"):
        books = [book for (book_leg, _, _), book in shadow.books.items() if book_leg == leg]
        pnl[f"{leg}_pnl"] = math.fsum(book.realized + book.funding - book.fees + book.qty * (book.last - book.avg) for book in books)
    total = math.fsum(pnl.values())
    return {**pnl, "total_pnl": total, "fees_total": math.fsum(book.fees for book in shadow.books.values())}


def latest_closes(perp: pl.DataFrame, symbols: Sequence[str], last_closed: datetime) -> dict[str, float]:
    """窗口期末（``timestamp <= last_closed``）各永续合约最新一根有效 K 线的 ``close``；没有有效收盘价的合约不在返回里。

    只读行情面板（与回放同一份 ``markets.perp``），只供看板显示未平仓 AI 持仓的「最新价」，不进任何账本、盯市或权益计算。
    """
    wanted = sorted(set(symbols))
    if not wanted or not perp.height:
        return {}
    rows = (
        perp.filter(pl.col("symbol").is_in(wanted) & (pl.col("timestamp") <= last_closed))
        .select("symbol", "timestamp", "close")
        .filter(pl.col("close").is_finite() & (pl.col("close") > 0.0))
        .sort(["symbol", "timestamp"])
        .group_by("symbol", maintain_order=True)
        .agg(pl.col("close").last())
    )
    return dict(zip(rows["symbol"].to_list(), rows["close"].to_list(), strict=True))


def _ai_episodes(fills: pl.DataFrame, closes: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """AI 腿按净数量口径的持仓段：从一次开仓（或反手的新腿）到回到空仓为止；入场价是该段的平均成本（与引擎的成交入账同一套算术）。
    净数量绝对值不超过 :data:`QTY_DUST` 一律视为空仓（全平之后残留的浮点尾差不算持仓）。

    未平仓段的 ``last_price`` 是窗口期末的最新收盘价（:func:`latest_closes` 的 ``closes``）；该合约没有有效收盘价、或调用方没有给
    ``closes`` 时，回退到这个合约最后一笔成交价。它只是看板的显示口径，不改任何账本数字。"""
    rows: list[dict[str, Any]] = []
    for (symbol,), part in fills.sort("time").group_by("symbol", maintain_order=True):
        net = avg = 0.0
        entry_time = None
        for row in part.iter_rows(named=True):
            delta, price, moment = float(row["qty_delta"]), float(row["price"]), row["time"]
            if abs(net) <= QTY_DUST:  # 空仓开仓：以这一笔的价格重新建仓
                net, avg, entry_time = delta, price, moment
            elif net * delta > 0.0:  # 加仓：平均成本按数量加权
                avg, net = (avg * net + price * delta) / (net + delta), net + delta
            elif net * (net + delta) < 0.0:  # 反手：旧仓位全部了结，剩余部分以这一笔的价格重新建仓
                net, avg, entry_time = net + delta, price, moment
            else:  # 减仓或全平：全平后这一段结束
                net += delta
                if abs(net) <= QTY_DUST:
                    net, avg, entry_time = 0.0, 0.0, None
        if abs(net) > QTY_DUST:
            last = None if closes is None else closes.get(symbol)
            rows.append({
                "leg": "ai", "market": "perp", "symbol": symbol, "side": "long" if net > 0.0 else "short", "qty": abs(net),
                "entry_price": avg, "entry_time": str(entry_time),
                "last_price": float(part["price"][-1] if last is None else last),
            })
    return rows


def open_positions(result: Any, *, closes: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """账本 A 期末仍持有的虚拟仓位（初始净值单位）：CTA / OI_Rev / Carry 的未平仓段（数量是降杠杆之后的剩余数量）+ AI 腿的持仓段。

    ``closes``（:func:`latest_closes`）给出时，未平仓 AI 持仓的 ``last_price`` 取窗口期末的最新收盘价（缺失才回退到最后一笔成交价）。"""
    rows: list[dict[str, Any]] = []
    events = list(((result.deleverage or {}).get("events")) or [])
    for leg, trades in (("cta", result.cta_result), ("oi", result.oi_result)):
        if trades is None or not trades.trades.height:
            continue
        cuts: dict[tuple[str, Any], float] = defaultdict(float)
        for (symbol, entry_time), items in sl.position_cuts(trades.trades, events).items():
            cuts[(symbol, entry_time)] = math.fsum(cut for _, cut in items)
        for row in trades.trades.filter(pl.col("is_open")).iter_rows(named=True):
            key = (row["symbol"], row["entry_time"])
            rows.append({
                "leg": leg, "market": "perp", "symbol": row["symbol"], "side": row["side"], "qty": float(row["qty"]) - cuts.get(key, 0.0),
                "entry_price": float(row["entry_price"]), "entry_time": str(row["entry_time"]), "last_price": float(row["exit_price"]),
            })
    trades = result.carry_result.trades
    if trades.height:
        for row in trades.filter(pl.col("is_open")).iter_rows(named=True):
            rows.append({
                "leg": "carry", "market": "perp+spot", "symbol": f"{row['perp_symbol']} / {row['spot_symbol']}", "side": "short perp / long spot",
                "qty": float(row["qty_spot"]), "entry_price": float(row["entry_perp_price"]), "entry_time": str(row["entry_time"]),
                "last_price": float(row["exit_perp_price"]),
            })
    if result.ai_result is not None and result.ai_result.fills.height:
        rows.extend(_ai_episodes(result.ai_result.fills, closes))
    return sorted(rows, key=lambda row: (row["leg"], row["symbol"]))


def book_ticker_stats(snapshots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """最近一次采样的盘口统计：各市场一档价差（bps）与一档深度（USDT）的中位数、最小、最大。"""
    if not snapshots:
        return {}
    latest = max(row["ts_utc"] for row in snapshots)
    out: dict[str, Any] = {"sampled_at_utc": latest}
    for market in ("perp", "spot"):
        rows = [row for row in snapshots if row["market"] == market and row["ts_utc"] == latest]
        if not rows:
            continue
        quotes = [tuple(float(row[name]) for name in ("bidPrice", "askPrice", "bidQty", "askQty")) for row in rows]
        spreads = sorted((ask - bid) / (ask + bid) * 2.0e4 for bid, ask, _, _ in quotes)
        depths = sorted(min(bid * bid_qty, ask * ask_qty) for bid, ask, bid_qty, ask_qty in quotes)
        pick = lambda values: {  # noqa: E731 - 三个分位一次写完
            "median": values[len(values) // 2], "min": values[0], "max": values[-1],
        }
        out[market] = {"n": len(rows), "spread_bps": pick(spreads), "top_depth_usdt": pick(depths)}
    return out


def collect_alerts(
    *, accounts: dict[str, Any], gaps: Any, max_gap_hours: float, max_leverage: float, min_margin_ratio: float,
    last_closed: datetime, now: datetime, extra: Sequence[str] = (), clock_lag: bool = True,
) -> list[dict[str, Any]]:
    """告警栏：盘后杠杆超限、保证金率过低、行情缺口、时钟 / 数据滞后，以及调用方给的额外条目。

    ``clock_lag`` 为假（只读重放已入账的小时：窗口右端故意停在最后一个已入账小时）时不报「数据滞后」——那一项衡量的是同步是否跟上时钟。"""
    alerts: list[dict[str, Any]] = []
    for unit, account in accounts.items():
        for kind in ("taker", "maker"):
            block = account[kind]
            if block["max_leverage_after_hours"] is not None and block["max_leverage_after_hours"] > max_leverage:
                alerts.append({"level": "high", "item": "盘后杠杆", "detail": f"{unit} / {kind} 最高 {block['max_leverage_after_hours']:.2f}× > {max_leverage:.2f}×"})
            if block["min_margin_ratio"] is not None and block["min_margin_ratio"] < min_margin_ratio:
                alerts.append({"level": "high", "item": "保证金率", "detail": f"{unit} / {kind} 最低 {block['min_margin_ratio']:.2%} < {min_margin_ratio:.0%}"})
    if gaps is not None and gaps.height:
        worst = gaps.filter(pl.col("max_gap_hours") > max_gap_hours)
        for row in worst.head(10).iter_rows(named=True):
            alerts.append({"level": "medium", "item": "行情缺口", "detail": f"{row['symbol']} 最长连续缺 {row['max_gap_hours']:.0f} 小时（共缺 {row['n_hours_missing']} 小时）"})
    lag = (now - (last_closed + timedelta(hours=1))).total_seconds() / 3600.0
    if clock_lag and lag > max_gap_hours:
        alerts.append({"level": "medium", "item": "数据滞后", "detail": f"最新闭合小时落后当前时间 {lag:.1f} 小时"})
    alerts.extend({"level": "medium", "item": "运行", "detail": text} for text in extra)
    return alerts



# --------------------------------------------------------------------------------------
# 状态看板
# --------------------------------------------------------------------------------------
def _sig(value: float, digits: int = 5) -> str:
    """按有效位数格式化（数量与价格的量级跨度大：BTC 的 0.0002 张、meme 币的 0.00003 美元，固定两位小数会印成 0.00）。"""
    if not value:
        return "0"
    decimals = max(digits - 1 - math.floor(math.log10(abs(value))), 0)
    return f"{value:,.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{value:,.0f}"


def _cell(value: Any, kind: str = "text") -> str:
    if value is None:
        return "-"
    if kind == "pct":
        return f"{value:.2%}"
    if kind == "num":
        return f"{value:,.2f}"
    if kind == "sig":
        return _sig(float(value))
    if kind == "usdt":
        return f"{value:,.0f}"
    if kind == "int":
        return f"{int(value):,}"
    if kind == "x":
        return f"{value:.2f}×"
    return str(value).replace("|", "/").replace("\n", " ")


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Markdown 表：表头、分隔行与每个数据行的竖线数由同一个表头生成，不会错位。"""
    return [
        "| " + " | ".join(headers) + " |", "| " + " | ".join(":---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


ACCOUNT_KEYS: tuple[tuple[str, str, str], ...] = (  # (标签, 键, 格式)
    ("期末权益 (USDT)", "equity_end", "usdt"), ("累计净收益", "total_return", "pct"), ("年化收益", "ann_return", "pct"),
    ("年化波动", "ann_vol", "pct"), ("Sharpe", "sharpe", "num"), ("日线最大回撤", "max_drawdown", "pct"),
    ("小时最大回撤", "max_drawdown_hourly", "pct"), ("最低保证金率", "min_margin_ratio", "pct"), ("最高盘后杠杆", "max_leverage_after_hours", "x"),
    ("总手续费 (USDT)", "fees_total", "usdt"), ("资金费净收支 (USDT)", "funding_total", "usdt"),
)
MAKER_EXTRA: tuple[str, ...] = ("Maker 成交率", "追价成本 (USDT)", "手续费节约 (USDT)", "净效应 vs Taker (USDT)")


def _cells(block: dict[str, Any]) -> list[str]:
    return [_cell(block.get(key), fmt) for _, key, fmt in ACCOUNT_KEYS]


def _account_table(summary: dict[str, Any]) -> list[str]:
    scale, rows = summary["window"]["scale"], []
    blank = ["-"] * len(MAKER_EXTRA)
    for unit, account in summary["accounts"].items():
        execution = account["execution"]
        rows.append([unit, "Taker 基准", *_cells(account["taker"]), *blank])
        rows.append([
            unit, "分批 Maker 模拟", *_cells(account["maker"]), _cell(execution["maker_fill_rate"], "pct"),
            _cell(execution["chase_cost"] * scale, "usdt"), _cell(execution["fee_saved"] * scale, "usdt"), _cell(account["net_effect_usdt"], "usdt"),
        ])
    for kind, label in (("taker", "Taker 基准"), ("maker", "分批 Maker 模拟")):
        rows.append(["跨组中位数", label, *_cells(summary["median"][kind]), *blank])
    return _table(["集成组", "账本", *(label for label, _, _ in ACCOUNT_KEYS), *MAKER_EXTRA], rows)


def skew_alerts(check: dict[str, Any] | None, *, max_gap: float = 1e-9) -> list[str]:
    """训练 / 推理特征一致性体检的告警条目：没有共有的币种窗口（体检落空）、入窗资格或缺失模式不一致、特征差超出浮点尾差。"""
    if not check:
        return []
    if not check["n_pairs_common"]:
        return [f"训练 / 推理特征一致性体检落空：封存前最后 {check['n_days']} 天没有两侧共有的币种窗口，训练与推理特征是否一致没有得到检验"]
    if check["n_eligibility_mismatch"] or check["n_nan_pattern_mismatch"] or check["max_abs_feature_gap"] > max_gap:
        return [
            f"训练 / 推理特征不一致：{check['n_pairs_common']:,} 个共有币种窗口里入窗资格不一致 {check['n_eligibility_mismatch']} 个、"
            f"缺失模式不一致 {check['n_nan_pattern_mismatch']} 个，特征最大绝对差 {check['max_abs_feature_gap']:.2e}（容差 {max_gap:.0e}）"
        ]
    return []


def _skew_text(check: dict[str, Any] | None) -> str:
    if not check:
        return "-"
    if not check["n_pairs_common"]:
        return (
            f"**体检落空**：封存前最后 {check['n_days']} 天没有训练 / 模拟盘两侧共有的币种窗口（训练 {check['n_pairs_train']} 个 / "
            f"模拟盘 {check['n_pairs_paper']} 个），训练与推理特征是否一致没有得到检验"
        )
    return (f"封存前最后 {check['n_days']} 天 {check['n_pairs_common']:,} 个币种窗口：入窗资格不一致 {check['n_eligibility_mismatch']} 个，"
            f"特征最大绝对差 {check['max_abs_feature_gap']:.2e}，仅训练面板有 {check['n_only_train']} 个 / 仅模拟盘面板有 {check['n_only_paper']} 个")


def _book_text(book: dict[str, Any]) -> str:
    if not book:
        return "本次运行没有盘口快照"
    if book.get("error"):
        return f"本次 bookTicker 采样失败：{book['error'][:120]}"
    return f"累计 {book['n_snapshots']:,} 条 bookTicker 快照（本次写入 {book['n_written']:,} 条）"


def status_markdown(summary: dict[str, Any]) -> str:
    """入库的状态看板：汇总 JSON 的纯函数（数字全部来自 JSON，Markdown 里不另算）。"""
    window, data, ledger, scale = summary["window"], summary["data"], summary["ledger_log"], summary["window"]["scale"]
    sync, gaps, book = data.get("sync") or {}, data["gaps"], data.get("book_ticker") or {}
    replayed = not summary["smoke"] and not sync  # 只读重放已入账的小时：本次没有同步，窗口右端故意停在最后一个已入账小时
    worst = "；".join(f"{row['symbol']} 缺 {row['max_gap_hours']:.0f} 小时" for row in gaps["worst"]) or "无"
    sync_text = (
        f"{sync['n_perp']} 个永续 + {sync['n_spot']} 个现货；REST 不认 {len(sync['unavailable'])} 个；{sync['n_requests']:,} 次请求，"
        f"{sync['elapsed_sec']:.0f} 秒" if sync else
        "离线冒烟：无外网请求" if summary["smoke"] else "本次未同步：只读重放已入账的小时，行情全部来自本地缓存（零外网请求）"
    )
    lines = [
        "# Q1_GUARD 只读前瞻模拟盘 · 状态看板", "",
        f"- 生成时间：{summary['generated_at']}（UTC）；代码提交：`{summary['git_commit'][:12]}`；"
        f"运行类型：{'离线冒烟（合成行情）' if summary['smoke'] else '只读重放已入账小时（本地行情缓存，零外网请求）' if replayed else '真实前瞻（Binance 公共只读 REST）'}",
        f"- 策略与风控常数：`{summary['strategy']['config']}`（配置 SHA-256 `{summary['strategy']['config_sha256'][:16]}…`）；"
        f"AI 腿权重冻结于 {summary['strategy']['frozen_at']}，训练数据右端 {summary['strategy']['train_end_utc']}，"
        f"早于实盘前瞻封存起点 {summary['strategy']['sealed_from']}",
        f"- 逐小时哈希链日志：`{summary['strategy']['ledger']}`，共 {ledger['n_records']:,} 条（本批新增 {ledger['n_appended']:,} 条），"
        f"链尾哈希 `{ledger['last_hash'][:16]}…`",
        "", "> 本运行器 100% 只读、零私钥、零下单接口；两条账本都是虚拟账本，不构成任何实盘建议。", "",
        "## 1. 区间覆盖与数据完整性", "",
    ]
    lines += _table(
        ["项目", "值"],
        [
            ["前瞻区间（UTC）", f"{window['forward_start']} ~ {window['last_closed']}，共 {window['n_hours']:,} 个闭合小时"],
            ["预热区间（UTC）", f"{window['warmup'][0]} ~ {window['warmup'][1]}（data_ext 只读适配器导出，只到前瞻起点前一小时）"],
            ["初始虚拟权益", f"{scale:,.0f} USDT（每条账本各自独立）"],
            ["AI 腿的集成组", "、".join(summary["units"]) + "（A3 的 3 组 × 3 种子冻结模型，每组一条账本）"],
            ["前瞻同步", sync_text],
            ["行情缺口", f"{gaps['n_symbols_with_gap']} 个合约的连续缺口超过 {gaps['max_gap_hours']:g} 小时"
                         f"（全窗最长 {gaps['max_gap_overall']:g} 小时）；{worst}"],
            ["训练 / 推理特征一致性", _skew_text(data.get("feature_skew_check"))],
            ["盘口采样", _book_text(book)],
        ],
    )
    lines += [
        "", "## 2. 双影子账本绩效对比", "",
        "Taker 基准 = 回测口径（决策下一小时开盘价成交，永续单边 0.08% / 现货 0.10%）；分批 Maker 模拟 = 同一套目标仓位序列上的被动挂单优先、"
        "未穿透转 Taker 补齐。Maker 四列：成交率（按常规单的笔数）、未成交追价成本、Maker 手续费节约、相对 Taker 基准的净效应。", "",
        *_account_table(summary),
        "", "## 3. 四腿归因与当前虚拟持仓（Taker 基准账本，USDT）", "",
        *_table(
            ["集成组", "CTA", "Carry", "OI_Rev", "AI", "合计"],
            [[unit, *(_cell(account["taker"]["legs"].get(f"{leg}_pnl"), "usdt") for leg in ("cta", "carry", "oi", "ai")),
              _cell(account["taker"]["legs"].get("total_pnl"), "usdt")] for unit, account in summary["accounts"].items()],
        ),
    ]
    if summary["positions"]:
        lines += [
            "", "期末虚拟持仓（数量按初始虚拟权益放大；Carry 的一行是一对配对，数量是现货币数、价格是永续腿；CTA / OI_Rev 的数量是降杠杆之后的剩余数量，"
            "AI 腿是净数量口径，入场价是该持仓段的平均成本）：", "",
            *_table(
                ["集成组", "腿", "市场", "合约", "方向", "数量", "入场价", "入场时间 (UTC)", "最新价"],
                [[row["unit"], row["leg"], row["market"], _cell(row["symbol"]), row["side"], _cell(row["qty"] * scale, "sig"),
                  _cell(row["entry_price"], "sig"), row["entry_time"], _cell(row["last_price"], "sig")] for row in summary["positions"]],
            ),
        ]
    else:
        lines += ["", "期末无虚拟持仓。"]
    lines += ["", "## 4. 实时盘口（bookTicker，最近一次采样）", ""]
    if book.get("perp") or book.get("spot"):
        lines += _table(
            ["市场", "标的数", "一档价差中位数 (bps)", "价差 [最小, 最大] (bps)", "一档深度中位数 (USDT)", "深度 [最小, 最大] (USDT)"],
            [[market, _cell(book[market]["n"], "int"), _cell(book[market]["spread_bps"]["median"], "num"),
              f"[{_cell(book[market]['spread_bps']['min'], 'num')}, {_cell(book[market]['spread_bps']['max'], 'num')}]",
              _cell(book[market]["top_depth_usdt"]["median"], "usdt"),
              f"[{_cell(book[market]['top_depth_usdt']['min'], 'usdt')}, {_cell(book[market]['top_depth_usdt']['max'], 'usdt')}]"]
             for market in ("perp", "spot") if book.get(market)],
        )
    else:
        lines += ["本次运行没有盘口快照（历史追赶回放的挂单价取决策小时开盘价）。"]
    lines += ["", "## 5. 告警栏", ""]
    if summary["alerts"]:
        lines += _table(
            ["级别", "项目", "说明"],
            [["高" if item["level"] == "high" else "中", item["item"], _cell(item["detail"])] for item in summary["alerts"]],
        )
    else:
        lines += ["无告警：盘后杠杆、保证金率、行情缺口与时钟偏差都在阈值内。"]
    lines += [
        "", "## 6. 口径说明", "",
        "* **账本从零起步**：前瞻起点空仓、初始虚拟权益 10,000 USDT；各腿的波动率定仓在自身日收益历史不足天数之前取缩放系数 1（新账户的自然冷启动）；",
        "* **同一套目标仓位序列**：Maker 账本重放的是 Taker 基准账本产生的同一批订单（数量相同），只改成交方式；"
        "两条账本的权益差 = 成交价差效应 + 手续费差（引擎内逐笔对账）；",
        "* **挂单价**：历史追赶回放取该小时开盘价（= 基准成交价），只要这一小时的价格朝有利方向严格穿过开盘价就算被动成交，所以追赶阶段的 Maker 成交率接近 100%；"
        "实时模式取执行小时内最早的 bookTicker 买一 / 卖一，成交率才有参考意义。K 线 `low < 挂单价`（买）/ `high > 挂单价`（卖）才算被动成交，"
        "否则按收盘价转 Taker（Taker 费按收盘价名义计，基准账本的同一笔按开盘价名义计）;",
        "* **紧急单一律 Taker**：全永续腿降杠杆、止损、缺线强平、基差紧急平仓，以及缺线腿按非开盘价的成交；",
        "* **集成组**：AI 腿沿用 A3 的 3 组 × 3 种子冻结模型，每组一条独立账本；跨组中位数只是描述，不代表任何验收结论；",
        "* **前瞻行情**只来自 Binance 公共 REST；预热行情来自 data_ext 的只读适配器导出，两段在前瞻起点处拼接、互不重叠。"
        "只回放数据已经到齐的小时（K 线与 5 分钟 metrics 都出了才入账），入账之后那一小时的原始缓存不再改写，重跑只补新小时；",
        "",
    ]
    return "\n".join(lines)


def save_reports(reports_dir: Path, summary: dict[str, Any], markdown: str) -> tuple[Path, Path]:
    """写入库汇总 ``q1_guard_status.md`` 与 ``q1_guard_catchup_summary.json``（UTF-8、LF）。"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    md, js = reports_dir / STATUS_NAME, reports_dir / SUMMARY_NAME
    md.write_text(markdown, encoding="utf-8", newline="\n")
    js.write_text(json.dumps(clean(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return md, js


__all__ = [
    "GENESIS", "LEDGER_NAME", "STATUS_NAME", "SUMMARY_NAME", "VIEW", "account_block", "baseline_view", "book_ticker_stats", "clean",
    "collect_alerts", "latest_closes", "open_positions", "record_hash", "save_reports", "shadow_attribution", "shadow_view", "skew_alerts",
    "status_markdown", "update_ledger", "verify_chain",
]
