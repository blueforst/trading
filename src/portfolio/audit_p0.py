"""【统一账户组合层 · 阶段八 Part A】P0 深度体检：资金费结算顺序差额、市场冲击事件聚类与逐次剔除重放、纯对照归因桥接、
小时级最大回撤拆解（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 第 1 节）。

脚本入口见 ``scripts/run_phase8_p0_audit.py``。本模块**不修改任何引擎的默认账务逻辑**：P0-01 是在原账本上逐笔重算两种结算
顺序的资金费差额，再把差额逐小时叠加到原权益上（不重新定仓）；P0-02 的重放只改喂给引擎的信号表（把被屏蔽事件时段的
企稳形态置为否），引擎代码一行不动。全部口径来自已锁定的实验配置，不提供调参入口。

产物分两处：
* ``outputs/phase8_p0_audit/``（不入库）：逐笔的资金费双顺序明细、引擎没有入账的结算逐笔明细（有才生成）、各次重放的逐笔记录与账本；
* ``reports/portfolio/phase8_p0_audit/``（随代码入库）：``p0_audit.md`` / ``p0_audit.json``。

口径（运行前定下，规格书没有逐条写明的工程处理）
--------------------------------------------------
* **P0-01**：顺序 A（现引擎）在结算小时 h 的收盘结算，小时末仍持仓的仓位付 / 收——当小时开盘新开的仓位付，当小时内止损 /
  信号离场的仓位不付；顺序 B（保守边界）在小时开盘瞬间结算，开盘前已持有的仓位付——当小时内被止损的旧仓位也付，当小时
  开盘才新建的仓位不付。估值价 A 用结算小时收盘价（与引擎一致，是成交价而不是标记价），B 给两种：结算小时开盘价、
  上一小时末的标记收盘价（结算瞬间之前最后一笔可得的价格）。Carry 腿不在 P0-01 的核对范围内（规格书只点了 CTA 与 OI_Rev）。
  两个引擎铺行情数组时只收有效的 1H K 线，无效 K 线的小时连资金费率一起置为缺失：持仓跨过这样的结算小时既不付也不收。
  重算按各腿所属分支的同一个谓词只取有效的结算小时（顺序 A、B 用同一批），被跳过的结算另行统计成一张附带发现表，
  引擎本身不动。这一条不是事先定下的口径，而是体检首跑在真实数据上对不上 O2 / M2 账本（不过滤时 2 笔 / 1 笔交易的重算
  偏差 1.8e-05 / 5.4e-06）后读引擎代码查明的既有行为。
* **P0-02**：全部已平仓交易按入场时间升序，相邻入场间隔 ≤ 24 小时归入同一事件。屏蔽前 k 大事件 = 把闭合时刻落在
  ``[首笔入场 − 3h, 末笔入场 + 23h]`` 的 4H 信号柱的企稳形态置为否（开仓指令最晚在信号柱闭合后 3 小时成交），即禁止
  入场时刻落在 ``[首笔入场, 末笔入场 + 24h)`` 内的一切开仓；重放后断言该时段内没有任何开仓。
"""
from __future__ import annotations

import json
import time
import yaml
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl
from rich.console import Console

from ..carry import metrics as cm
from ..carry import pipeline as lv
from ..carry import report as cr
from ..carry.spot_data import SMOKE_HOURS, make_synthetic_markets, read_spot_panel
from ..config import UTC
from ..cta import backtester as ce
from ..cta import pipeline as cp
from ..cta import signals as csig
from ..cta import universe as cu
from ..data.panel_builder import read_panel
from ..oi_rev import backtester as ob
from ..oi_rev import pipeline as ov
from ..oi_rev import universe as ou
from ..oi_rev.metrics_data import METRICS_COLUMNS, make_synthetic_metrics, read_metrics_panel
from . import dual_pillar as dp
from . import pipeline as pp
from . import tri_pillar as tp
from . import tri_pipeline as tq

HOUR = timedelta(hours=1)
EVENT_GAP = timedelta(hours=24)  # P0-02：相邻两笔入场间隔 ≤ 24 小时归入同一事件
LEAVE_TOP_K: tuple[int, ...] = (1, 2, 3)  # P0-02：逐次剔除前 1 / 2 / 3 大事件
MICRO_LEAVE_TOP_K = 2  # 实验 #08：剔除前 2 大事件后的剩余夏普
LEAVE_FILL_HOURS = 3  # 开仓指令最晚在信号柱闭合后 3 小时成交（expire_time = 闭合时刻 + bar_hours）
O2_SHARPE_FLOOR = 0.25  # P0-02 预登记失败判据：剔除 Top-2 后 O2 净夏普跌破 0.25 …
T3_SHARPE_FLOOR = 0.85  # … 或 T3 净夏普跌破 0.85 → O2 对单次闪崩高度依赖
TOP_EVENT_ROWS = 10
METRIC_KEYS: tuple[str, ...] = ("n_days", "total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "max_drawdown_hourly")
RECONSTRUCTION_TOL = 1e-9  # 逐笔重算的顺序 A 资金费与账本记录的最大允许偏差（初始净值单位）
BASELINE_TOL = 1e-8  # 进程内重跑的基准档指标与已入库汇总的最大允许偏差
STOP_EXITS: frozenset[str] = frozenset({ob.EXIT_STOP, ce.EXIT_STOP})  # 两个引擎的硬止损离场原因（CTA "stop"、OI_Rev "hard_stop"）
AUDIT_FOLDER = "phase8_p0_audit"
AUDIT_NAME = "p0_audit"
# 各支柱的累计损益 = (进账列之和 − 出账列之和) 的累计 + 期末浮盈（与 tri_pillar._PILLAR_FLOWS 同一口径）
PILLAR_FLOWS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "cta": (("cta_realized_pnl", "cta_funding_pnl"), ("cta_fees",), "cta_unrealized"),
    "carry": (("carry_realized_pnl", "carry_funding_pnl"), ("carry_fees_spot", "carry_fees_perp"), "carry_unrealized"),
    "oi": (("oi_realized_pnl", "oi_funding_pnl"), ("oi_fees",), "oi_unrealized"),
}
PILLAR_LABELS: dict[str, str] = {"cta": "CTA", "carry": "Carry", "oi": "OI_Rev"}
WINDOW_LABEL = "历史研究对照窗（P0-05：2023-12 ~ 2026-11 已被前七阶段反复检视，不再视为未见样本外）"


@dataclass(frozen=True)
class RunSpec:
    """一次已入库实验：run_id、锁定配置与类型（cta / oi 单支柱，dual 双支柱，tri 三支柱）。"""

    run_id: str
    config: str
    kind: str
    label: str


RUNS: dict[str, RunSpec] = {
    "C1": RunSpec("p5_cta_c1_mature_r2", "configs/cta/p5_cta_c1_mature_r2.yaml", "cta", "C1"),
    "O2": RunSpec("p6_oirev_o2_long_only", "configs/oi_rev/p6_oirev_o2_long_only.yaml", "oi", "O2"),
    "M1": RunSpec("p8_oirev_m1_btc_eth_timing", "configs/oi_rev/p8_oirev_m1_btc_eth_timing.yaml", "oi", "M1"),
    "M2": RunSpec("p8_oirev_m2_spot_absorb", "configs/oi_rev/p8_oirev_m2_spot_absorb.yaml", "oi", "M2"),
    "P1": RunSpec("p5_port_p1_carry_c1", "configs/portfolio/p5_port_p1_carry_c1.yaml", "dual", "P1"),
    "P1_09": RunSpec("p8_ctrl_p1_cta09", "configs/portfolio/p8_ctrl_p1_cta09.yaml", "dual", "P1_09"),
    "T2": RunSpec("p6_port_t2_tri_pillar_o2", "configs/portfolio/p6_port_t2_tri_pillar_o2.yaml", "tri", "T2"),
    "T2_PSVOL": RunSpec("p8_ctrl_t2_pillar_svol", "configs/portfolio/p8_ctrl_t2_pillar_svol.yaml", "tri", "T2_PSVOL"),
    "T3": RunSpec("p7_port_t3_rp_base", "configs/portfolio/p7_port_t3_rp_base.yaml", "tri", "T3"),
    "T4": RunSpec("p7_port_t4_rp_full", "configs/portfolio/p7_port_t4_rp_full.yaml", "tri", "T4"),
    "T5": RunSpec("p7_port_t5_rp_long_cta", "configs/portfolio/p7_port_t5_rp_long_cta.yaml", "tri", "T5"),
}


# --------------------------------------------------------------------------------------
# P0-01：结算小时资金费的双顺序重算
# --------------------------------------------------------------------------------------
TRADE_COLUMNS: tuple[str, ...] = ("symbol", "side", "qty", "entry_time", "exit_time", "exit_reason", "is_open", "funding_pnl")
PRICE_COLUMNS: tuple[str, ...] = ("symbol", "timestamp", "open", "close", "mark_close", "funding")
VALID_COLUMNS: tuple[str, ...] = ("high", "low", "quote_volume")  # 两个分支的 K 线有效性谓词还要用到的列
# 引擎铺行情数组时只收有效 1H K 线（价格四项为正且成交额为正），无效 K 线的小时连资金费率一起置为缺失：P0-01 的重算按
# 各腿所属分支的同一个谓词取结算小时，否则会把引擎没有入账的结算也算进去
LEG_VALID: dict[str, Callable[[], pl.Expr]] = {"cta": csig.is_valid_bar, "oi": ou.is_valid_kline}
SKIPPED_COLUMNS: tuple[str, ...] = ("trade_row", "symbol", "side", "qty", "timestamp", "funding", "ref_close", "amount")


def _hours(series: pl.Series) -> np.ndarray:
    """UTC 时间列 → 自纪元起的小时序号（整点；整数整除，不能用浮点除法再截断）。"""
    return (series.dt.epoch("ms").to_numpy() // 3_600_000).astype(np.int64)


def _has_rate() -> pl.Expr:
    return pl.col("funding").is_not_null() & pl.col("funding").is_not_nan() & (pl.col("funding") != 0.0)


def funding_order_audit(
    trades: pl.DataFrame, prices: pl.DataFrame, *, stop_exits: frozenset[str] = STOP_EXITS, valid: pl.Expr | None = None
) -> dict[str, Any]:
    """P0-01：逐笔重算顺序 A / B 的资金费收支并给出逐小时差额（初始净值单位，+ 为收入、- 为付息）。

    Args:
        trades: 逐笔记录（已平仓 + 期末未平仓），列见 :data:`TRADE_COLUMNS`；``side`` 取 ``"long"`` / ``"short"``。
        prices: 结算行情，列见 :data:`PRICE_COLUMNS`（``funding`` 是该小时的资金费率，只保留非零的小时即可）。
        stop_exits: 计入「硬止损」的离场原因（两个引擎的常数名不同，由调用方给出；缺省同时认两者）。
        valid: 该腿所属分支的 K 线有效性谓词（:data:`LEG_VALID`）。引擎只给有效 K 线的小时填资金费率，无效 K 线的小时结算
            不入账，重算据此只取有效的结算小时，顺序 A、B 用同一批；缺省不过滤（手工构造的结算表）。

    成员口径（h 为结算小时）：A = ``entry_time <= h < exit_time``；B = ``entry_time < h <= exit_time``；未平仓的持仓延伸到
    行情末尾。差额拆成「成员差」（A、B 付不付不同的小时，按 A 的估值价计）与「估值价差」（B 成员内两式的价格差）。
    """
    n = trades.height
    fa, fb_open, fb_mark = np.zeros(n), np.zeros(n), np.zeros(n)
    member_open, member_mark = np.zeros(n), np.zeros(n)  # 成员差（按 A 的估值价计）
    n_settle_a, n_settle_b = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    opened, closed = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    hour_delta_open: list[tuple[np.ndarray, np.ndarray]] = []  # 逐 (交易, 结算小时) 的差额
    hour_delta_mark: list[tuple[np.ndarray, np.ndarray]] = []
    event_hours: dict[str, list[np.ndarray]] = {"open": [], "close": []}
    if n:
        entry, exit_ = _hours(trades["entry_time"]), _hours(trades["exit_time"])
        is_open = trades["is_open"].to_numpy().astype(bool)
        sign = -np.where(trades["side"].to_numpy() == "long", 1.0, -1.0) * trades["qty"].to_numpy().astype(float)  # −side × qty
        table = prices.filter(_has_rate() & (pl.lit(True) if valid is None else valid))
        table = table.sort("symbol", "timestamp")  # 小时序号一律走 _hours 的整数整除（Polars 的浮点除法再截断会差 1 小时）
        last = int(_hours(table["timestamp"]).max()) + 1 if table.height else 0
        exit_ = np.where(is_open, last, exit_)  # 未平仓的持仓一直延伸到行情末尾
        symbols = trades["symbol"].to_numpy()
        with_mark = prices.filter(pl.col("mark_close").is_not_null() & pl.col("mark_close").is_not_nan())
        marks = {  # 合约 → (小时序号, 标记收盘价)：结算瞬间取不到当小时末的标记价，用前一小时末的
            symbol: (_hours(part["timestamp"]), part["mark_close"].to_numpy().astype(float))
            for (symbol,), part in with_mark.sort("timestamp").group_by("symbol", maintain_order=True)
        }
        for (symbol,), part in table.group_by("symbol", maintain_order=True):
            hours_all = _hours(part["timestamp"])
            f_all = part["funding"].to_numpy().astype(float)
            close_all, open_all = part["close"].to_numpy().astype(float), part["open"].to_numpy().astype(float)
            mark_all = np.full(hours_all.size, np.nan)
            if symbol in marks:
                found = np.searchsorted(marks[symbol][0], hours_all - 1).clip(0, marks[symbol][0].size - 1)
                hit = marks[symbol][0][found] == hours_all - 1
                mark_all[hit] = marks[symbol][1][found[hit]]
            mark_all = np.where(np.isnan(mark_all), close_all, mark_all)  # 前一小时没有标记价的结算小时用当小时收盘价代替
            for k in np.flatnonzero(symbols == symbol):
                e, x = int(entry[k]), int(exit_[k])
                lo, hi = int(np.searchsorted(hours_all, e, side="left")), int(np.searchsorted(hours_all, x, side="right"))
                if hi <= lo:
                    continue
                h = hours_all[lo:hi]
                ma, mb = h < x, h > e  # 已限定 entry <= h <= exit：A 不含 exit 小时，B 不含 entry 小时
                base = sign[k] * f_all[lo:hi]
                close, open_, mark = close_all[lo:hi], open_all[lo:hi], mark_all[lo:hi]
                fa[k] = (base * ma * close).sum()
                fb_open[k] = (base * mb * open_).sum()
                fb_mark[k] = (base * mb * mark).sum()
                member_open[k] = member_mark[k] = (base * mb * close).sum() - fa[k]
                n_settle_a[k], n_settle_b[k] = int(ma.sum()), int(mb.sum())
                opened[k] = bool(((h == e) & ma).any())
                closed[k] = bool((not is_open[k]) and ((h == x) & mb).any())
                hour_delta_open.append((h, base * (mb * open_ - ma * close)))
                hour_delta_mark.append((h, base * (mb * mark - ma * close)))
                for name, mask in (("open", (h == e) & ma), ("close", (h == x) & mb)):
                    if mask.any():
                        event_hours[name].append(h[mask])

    def hourly(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        """逐 (交易, 小时) 的差额 → 按小时汇总（小时升序）。"""
        if not parts:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        hours = np.concatenate([item[0] for item in parts])
        values = np.concatenate([item[1] for item in parts])
        hours, inverse = np.unique(hours, return_inverse=True)
        return hours, np.bincount(inverse, weights=values, minlength=hours.size)

    hours, delta_open = hourly(hour_delta_open)
    _, delta_mark = hourly(hour_delta_mark)
    touched = sorted({int(hour) for name in event_hours for chunk in event_hours[name] for hour in chunk})
    reasons = trades["exit_reason"].to_numpy() if n else np.zeros(0, dtype=object)
    recorded = trades["funding_pnl"].to_numpy().astype(float) if n else np.zeros(0)
    error = np.abs(fa - recorded)
    totals = {"a": float(fa.sum()), "b_open": float(fb_open.sum()), "b_mark": float(fb_mark.sum())}
    return {
        "n_trades": n,
        "n_trades_with_settlement": int(((n_settle_a + n_settle_b) > 0).sum()),
        "n_payments_a": int(n_settle_a.sum()),
        "n_payments_b": int(n_settle_b.sum()),
        "affected": {
            "n_opened_in_settlement": int(opened.sum()),
            "n_closed_in_settlement": int(closed.sum()),
            "n_closed_stop": int((closed & np.isin(reasons, list(stop_exits))).sum()),
            "n_closed_regular": int((closed & ~np.isin(reasons, list(stop_exits))).sum()),
            "n_trades": int((opened | closed).sum()),
            "n_hours": len(touched),
        },
        "sum_funding": totals,
        "open": {
            "diff_membership": float(member_open.sum()), "diff_price": float((fb_open - fa - member_open).sum()),
            "diff_total": totals["b_open"] - totals["a"],
        },
        "mark": {
            "diff_membership": float(member_mark.sum()), "diff_price": float((fb_mark - fa - member_mark).sum()),
            "diff_total": totals["b_mark"] - totals["a"],
        },
        "reconstruction": {"max_abs_error": float(error.max()) if n else 0.0, "n_failed": int((error > RECONSTRUCTION_TOL).sum())},
        "hours": hours,
        "delta_open": delta_open,
        "delta_mark": delta_mark,
        "detail": trades.with_columns(
            pl.Series("funding_a", fa), pl.Series("funding_b_open", fb_open), pl.Series("funding_b_mark", fb_mark),
            pl.Series("diff_open", fb_open - fa), pl.Series("diff_mark", fb_mark - fa),
            pl.Series("n_settlements_a", n_settle_a), pl.Series("n_settlements_b", n_settle_b),
            pl.Series("opened_in_settlement", opened), pl.Series("closed_in_settlement", closed),
        ),
    }


def skipped_settlements(trades: pl.DataFrame, prices: pl.DataFrame, *, valid: pl.Expr) -> dict[str, Any]:
    """引擎没有入账的结算（P0-01 的附带发现）：按顺序 A 的成员口径（``entry_time <= h < exit_time``）持有仓位、面板上该小时
    资金费率非零，但该小时的 K 线无效——引擎铺行情数组时连资金费率一起置为缺失，这笔结算既不付也不收。

    金额只作量级参考：该小时收盘价为正就用它（面板里无效 K 线多是零成交的平盘柱，价格是上一根的收盘价），否则用之前
    最后一根有效 K 线的收盘价（``ref_close``）；两者都没有的结算计入 ``n_unpriced``，不进金额合计。初始净值单位，+ 为收入。
    """
    schema = {"trade_row": pl.UInt32, "symbol": pl.String, "side": pl.String, "qty": pl.Float64, "timestamp": pl.Datetime("ms", "UTC"),
              "funding": pl.Float64, "ref_close": pl.Float64, "amount": pl.Float64}
    zero = {"n_settlements": 0, "n_trades": 0, "n_own_close": 0, "n_unpriced": 0, "sum_amount": 0.0}
    if trades.height == 0 or prices.height == 0:
        return {**zero, "detail": pl.DataFrame(schema=schema)}
    marked = prices.with_columns(valid.alias("valid"))
    frame = (
        trades.with_row_index("trade_row")
        .join(marked.filter(_has_rate()), on="symbol", how="inner")
        .filter(~pl.col("valid") & (pl.col("timestamp") >= pl.col("entry_time")) & ((pl.col("timestamp") < pl.col("exit_time")) | pl.col("is_open")))
    )
    if frame.height == 0:
        return {**zero, "detail": pl.DataFrame(schema=schema)}
    good = marked.filter(pl.col("valid") & (pl.col("close") > 0)).sort("symbol", "timestamp")
    closes = {  # 合约 → (小时序号, 收盘价)：只含有效 K 线，用来取结算小时之前（含当小时）最后一根有效 K 线的收盘价
        symbol: (_hours(part["timestamp"]), part["close"].to_numpy().astype(float))
        for (symbol,), part in good.group_by("symbol", maintain_order=True)
    }
    parts = []
    for (symbol,), part in frame.sort("symbol", "timestamp").group_by("symbol", maintain_order=True):
        own = part["close"].to_numpy().astype(float)  # 收盘价缺失 → NaN
        ref = np.where(own > 0, own, np.nan)  # 当小时没有可用的收盘价时先置为缺失
        if symbol in closes:  # 该合约全程没有有效 K 线时无从取价
            found = np.searchsorted(closes[symbol][0], _hours(part["timestamp"]), side="right") - 1
            hit = np.isnan(ref) & (found >= 0)
            ref[hit] = closes[symbol][1][found[hit]]
        sign = -np.where(part["side"].to_numpy() == "long", 1.0, -1.0) * part["qty"].to_numpy().astype(float)  # −side × qty
        parts.append(
            part.select("trade_row", "symbol", "side", "qty", "timestamp", "funding")
            .with_columns(
                pl.Series("ref_close", ref).fill_nan(None),
                pl.Series("amount", sign * ref * part["funding"].to_numpy().astype(float)).fill_nan(None),
            )
        )
    detail = pl.concat(parts).sort("trade_row", "timestamp")
    priced = detail.filter(pl.col("ref_close").is_not_null() & pl.col("ref_close").is_not_nan())
    return {
        "n_settlements": detail.height,
        "n_trades": detail["trade_row"].n_unique(),
        "n_own_close": frame.filter(pl.col("close") > 0).height,
        "n_unpriced": detail.height - priced.height,
        "sum_amount": float(priced["amount"].sum()) if priced.height else 0.0,
        "detail": detail.select(SKIPPED_COLUMNS),
    }


def overlay_equity(equity: np.ndarray, start: datetime, hours: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """把逐小时差额累计叠加到原权益上：第 i 小时末的权益加上不晚于该小时的全部差额（差额在该小时入账，与引擎记资金费同序）。

    ``hours`` 是自纪元起的小时序号（升序、去重），``delta`` 是各小时的差额合计；落在行情窗口之外的差额不计。
    """
    out = np.asarray(equity, dtype=float).copy()
    if hours.size == 0:
        return out
    base = int(_hours(pl.Series([start], dtype=pl.Datetime("ms", "UTC")))[0])
    inside = (hours >= base) & (hours < base + out.size)
    if not inside.any():
        return out
    hours, delta = hours[inside], delta[inside]
    running = np.concatenate([[0.0], np.cumsum(delta)])
    return out + running[np.searchsorted(hours, base + np.arange(out.size), side="right")]


def funding_order_block(
    timestamps: pl.Series, equity: np.ndarray, audit: dict[str, Any], *, initial_equity: float, periods_per_year: int
) -> dict[str, Any]:
    """P0-01 一个账本上的结论：顺序 A 的原指标、两种顺序 B 叠加后的指标与差额（净收益差、ΔSharpe、回撤差）。"""
    start = timestamps[0]
    base = cm.evaluate(timestamps, equity, initial_equity=initial_equity, periods_per_year=periods_per_year)

    def variant(hours: np.ndarray, delta: np.ndarray) -> dict[str, Any]:
        other = cm.evaluate(
            timestamps, overlay_equity(equity, start, hours, delta), initial_equity=initial_equity, periods_per_year=periods_per_year
        )
        return {
            "metrics": {key: other.get(key) for key in METRIC_KEYS},
            "diff_total_return": (other["total_return"] or 0.0) - (base["total_return"] or 0.0),
            "diff_ann_return": (other["ann_return"] or 0.0) - (base["ann_return"] or 0.0),
            "diff_sharpe": None if other["sharpe"] is None or base["sharpe"] is None else other["sharpe"] - base["sharpe"],
            "diff_max_drawdown": (other["max_drawdown"] or 0.0) - (base["max_drawdown"] or 0.0),
            "diff_max_drawdown_hourly": (other["max_drawdown_hourly"] or 0.0) - (base["max_drawdown_hourly"] or 0.0),
        }

    return {
        "metrics_a": {key: base.get(key) for key in METRIC_KEYS},
        "b_open": variant(audit["hours"], audit["delta_open"]),
        "b_mark": variant(audit["hours"], audit["delta_mark"]),
        **{key: value for key, value in audit.items() if key not in ("hours", "delta_open", "delta_mark", "detail")},
    }


# --------------------------------------------------------------------------------------
# P0-02：事件聚类与逐次剔除
# --------------------------------------------------------------------------------------
def cluster_events(entry_times: Sequence[datetime] | pl.Series | np.ndarray, *, gap: timedelta = EVENT_GAP) -> np.ndarray:
    """单链时间聚类：按入场时间升序排列，相邻入场间隔 ≤ ``gap`` 的交易归入同一事件。

    返回与输入**同顺序**的事件序号（从 1 起，按事件首笔入场时间编号）。
    """
    stamps = np.asarray(pl.Series(entry_times, dtype=pl.Datetime("ms", "UTC")).dt.epoch("ms").to_numpy(), dtype=np.int64)
    order = np.argsort(stamps, kind="stable")
    new_event = np.zeros(stamps.size, dtype=bool)
    if stamps.size > 1:
        new_event[1:] = (stamps[order][1:] - stamps[order][:-1]) > int(gap / HOUR) * 3_600_000
    labels = np.zeros(stamps.size, dtype=np.int64)
    labels[order] = np.cumsum(new_event)
    return labels + 1


def event_table(trades: pl.DataFrame, *, gap: timedelta = EVENT_GAP) -> tuple[pl.DataFrame, dict[str, Any]]:
    """全部已平仓交易的事件表：每个事件一行（起止入场时刻、笔数、币种数、净损益、占全腿净利比例），另给集中度摘要。"""
    closed = trades.filter(~pl.col("is_open")) if trades.height else trades
    if closed.height == 0:
        return pl.DataFrame(), {"n_trades": 0, "n_events": 0, "sum_net_pnl": 0.0, "top_share": {f"top{k}": None for k in (1, 2, 3, 5, 10)}}
    closed = closed.with_columns(pl.Series("_event", cluster_events(closed["entry_time"], gap=gap)))
    events = (
        closed.group_by("_event")
        .agg(
            pl.col("entry_time").min().alias("start"), pl.col("entry_time").max().alias("end"), pl.len().alias("n_trades"),
            pl.col("symbol").n_unique().alias("n_symbols"), pl.col("net_pnl").sum().alias("net_pnl"),
            pl.col("funding_pnl").sum().alias("funding_pnl"), (pl.col("exit_reason").is_in(list(STOP_EXITS)).sum()).alias("n_stop"),
        )
        .sort("start")
        .with_columns(pl.int_range(1, pl.len() + 1).alias("event_id"))
    )
    total = float(closed["net_pnl"].sum())
    ranked = events.sort("net_pnl", descending=True)
    top_share: dict[str, Any] = {}
    for k in (1, 2, 3, 5, 10):
        value = float(ranked["net_pnl"].head(k).sum())
        top_share[f"top{k}"] = {"net_pnl": value, "share_of_net": value / total if total > 0.0 else None}
    summary = {
        "n_trades": closed.height, "n_events": events.height, "sum_net_pnl": total,
        "top_share": top_share,
        "n_largest_event": {"start": ranked["start"][0], "end": ranked["end"][0], "n_trades": int(ranked["n_trades"][0])},
    }
    return events, summary


def event_windows(events: pl.DataFrame, k: int) -> list[tuple[datetime, datetime]]:
    """按净利降序的前 ``k`` 个事件的首末入场时刻（屏蔽窗）。"""
    if k <= 0 or events.height == 0:
        return []
    ranked = events.sort("net_pnl", descending=True).head(k)
    return [(row["start"], row["end"]) for row in ranked.iter_rows(named=True)]


def mask_signal_windows(signals: pl.DataFrame, windows: Sequence[tuple[datetime, datetime]]) -> tuple[pl.DataFrame, int]:
    """P0-02 的屏蔽：闭合时刻落在各窗 ``[start − 3h, end + 23h]`` 内的 4H 信号柱，企稳形态一律置为否（机制 A / B 都不再成立）。

    返回新的信号表与其中原本会发出入场信号的柱数（被屏蔽掉的信号柱数）。
    """
    touched = pl.lit(False)
    for start, end in windows:
        touched = touched | ((pl.col("close_time") >= start - timedelta(hours=LEAVE_FILL_HOURS)) & (pl.col("close_time") <= end + EVENT_GAP - HOUR))
    had_signal = pl.col("stabilize_long").fill_null(False) | pl.col("stabilize_short").fill_null(False)
    n_blocked = int(signals.select((touched & had_signal).alias("blocked"))["blocked"].sum()) if signals.height else 0
    out = signals.with_columns(
        (pl.col("stabilize_long").fill_null(False) & ~touched).alias("stabilize_long"),
        (pl.col("stabilize_short").fill_null(False) & ~touched).alias("stabilize_short"),
    )
    return out, n_blocked


def entries_in_windows(entry_times: pl.Series, windows: Sequence[tuple[datetime, datetime]]) -> int:
    """入场时刻落在任一 ``[start, end + 24h)`` 内的开仓笔数（重放后应为 0）。"""
    if not windows or entry_times.len() == 0:
        return 0
    stamps = _hours(entry_times)
    inside = np.zeros(stamps.size, dtype=bool)
    for start, end in windows:
        lo = int(_hours(pl.Series([start], dtype=pl.Datetime("ms", "UTC")))[0])
        hi = int(_hours(pl.Series([end], dtype=pl.Datetime("ms", "UTC")))[0])
        inside |= (stamps >= lo) & (stamps < hi + int(EVENT_GAP / HOUR))
    return int(inside.sum())


# --------------------------------------------------------------------------------------
# P0-04：小时级最大回撤拆解
# --------------------------------------------------------------------------------------
ROLLING_HOURS = 24


def drawdown_profile(timestamps: pl.Series, equity: np.ndarray, *, initial_equity: float) -> dict[str, Any]:
    """小时级最大回撤的峰值 / 谷底 / 恢复时刻与天数、最差单小时、最差滚动 24 小时（权益序列前补初始净值作为起点）。

    第 i 行账本是第 i 小时**末**的权益；``peak_row`` / ``trough_row`` 是账本行号（-1 表示初始净值点）。
    """
    values = np.concatenate([[initial_equity], np.asarray(equity, dtype=float)])
    times = list(timestamps)

    def stamp(index: int) -> str | None:
        return None if index <= 0 else times[index - 1].isoformat()

    peaks = np.maximum.accumulate(values)
    drawdown = values / peaks - 1.0
    q = int(np.argmin(drawdown))
    p = q - int(np.argmax(values[: q + 1][::-1]))  # 谷底之前最后一次触及的最高点
    recovered = np.flatnonzero(values[q:] >= values[p])
    r = int(q + recovered[0]) if recovered.size else None  # 谷底之后首次回到（或超过）峰值；没有则未恢复
    hourly = values[1:] / values[:-1] - 1.0
    rolling = values[ROLLING_HOURS:] / values[:-ROLLING_HOURS] - 1.0 if values.size > ROLLING_HOURS else np.zeros(0)
    worst = int(np.argmin(hourly)) if hourly.size else None
    worst_24 = int(np.argmin(rolling)) if rolling.size else None
    return {
        "max_drawdown_hourly": float(drawdown[q]),
        "peak_time": stamp(p),
        "peak_equity": float(values[p]),
        "trough_time": stamp(q),
        "trough_equity": float(values[q]),
        "recovery_time": stamp(r) if r is not None else None,
        "peak_to_trough_hours": q - p,
        "peak_to_trough_days": (q - p) / ROLLING_HOURS,
        "recovery_hours": None if r is None else r - q,
        "recovery_days": None if r is None else (r - q) / ROLLING_HOURS,
        "worst_hour": None if worst is None else {"time": times[worst].isoformat(), "return": float(hourly[worst])},
        "worst_24h": (
            None if worst_24 is None else {
                "start_time": times[worst_24].isoformat(), "end_time": times[worst_24 + ROLLING_HOURS - 1].isoformat(),
                "return": float(rolling[worst_24]),
            }
        ),
        "peak_row": p - 1,
        "trough_row": q - 1,
    }


def drawdown_pillars(ledger: pl.DataFrame, *, peak_row: int, trough_row: int) -> dict[str, float]:
    """回撤期（账本行 ``peak_row + 1 … trough_row``；``peak_row = -1`` 即从窗口起点算）内各支柱的损益，初始净值单位。"""
    out: dict[str, float] = {}
    for pillar, (inflow, outflow, floating) in PILLAR_FLOWS.items():
        if not set((*inflow, *outflow, floating)) <= set(ledger.columns):
            continue  # 双支柱账本没有 OI 列
        net = sum(ledger[column] for column in inflow) - sum(ledger[column] for column in outflow)
        change = net + ledger[floating] - ledger[floating].shift(1).fill_null(0.0)
        out[pillar] = float(change[peak_row + 1 : trough_row + 1].sum())
    return out


def drawdown_block(ledger: pl.DataFrame, *, initial_equity: float, daily_max_drawdown: float | None) -> dict[str, Any]:
    """P0-04 一个账本的全部拆解：小时级 vs 日线最大回撤、峰谷恢复、最差小时 / 24 小时、谷底保证金率与支柱亏损贡献。"""
    profile = drawdown_profile(ledger["timestamp"], ledger["equity"].to_numpy(), initial_equity=initial_equity)
    p, q = profile.pop("peak_row"), profile.pop("trough_row")
    pillars = drawdown_pillars(ledger, peak_row=p, trough_row=q)
    change = float(ledger["equity"][q]) - (float(ledger["equity"][p]) if p >= 0 else initial_equity)
    ratio = ledger["margin_ratio"].cast(pl.Float64) if "margin_ratio" in ledger.columns else pl.Series([None] * ledger.height, dtype=pl.Float64)

    def finite(value: Any) -> float | None:
        return None if value is None or not np.isfinite(value) else float(value)

    in_drawdown = ratio[p + 1 : q + 1]
    return {
        **profile,
        "max_drawdown_daily": daily_max_drawdown,
        "pillar_pnl": pillars,
        "equity_change": change,
        "identity_error": abs(change - sum(pillars.values())),
        "pillar_share": {key: (value / change if change != 0.0 else None) for key, value in pillars.items()},
        "margin_ratio_trough": finite(ratio[q]),
        "margin_ratio_min_in_drawdown": finite(in_drawdown.min()) if in_drawdown.len() else None,
        "margin_ratio_min_full": finite(ratio.min()) if ratio.len() else None,
        "margin_guard_hours_in_drawdown": (
            int(ledger["margin_guard"].cast(pl.Boolean)[p + 1 : q + 1].sum()) if "margin_guard" in ledger.columns else None
        ),
    }


# --------------------------------------------------------------------------------------
# 载入面板、各实验的参数与输入，跑基准成本档
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class World:
    """体检用到的三份面板（冒烟模式是合成行情）。"""

    perp: pl.DataFrame
    spot: pl.DataFrame  # Carry 口径的现货面板（统一账户的 Carry 腿用）
    metrics: pl.DataFrame
    smoke: bool
    has_mark: bool  # 永续面板是否带标记收盘价（合成行情没有，P0-01 的标记价口径退化为收盘价）


@dataclass(frozen=True)
class Run:
    """某一档费率下的一遍回放：权益序列、绩效指标、各腿逐笔记录与账本。"""

    timestamps: pl.Series
    equity: np.ndarray
    metrics: dict[str, Any]
    ledger: pl.DataFrame
    trades: dict[str, pl.DataFrame]  # 腿名（cta / oi）→ 逐笔记录（已平仓 + 期末未平仓）
    cta_btc_ret: pl.DataFrame | None


def load_params(spec: RunSpec, root: Path) -> Any:
    """按锁定配置解析参数对象（与各实验脚本同一套解析器）。"""
    cfg = yaml.safe_load((root / spec.config).read_text(encoding="utf-8"))
    loader = {"cta": cp.load_cta_params, "oi": ov.load_oi_params, "dual": pp.load_portfolio_params, "tri": tq.load_tri_params}[spec.kind]
    return loader(cfg, run_id=spec.run_id)


def load_world(root: Path, *, smoke: bool, seed: int = 42) -> World:
    """读取（或合成）三份面板：窗口取 T3 配置的 data 段（各实验同窗）。"""
    if smoke:
        perp, spot = make_synthetic_markets(n_symbols=cp.SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=seed)
        perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
        spot = spot.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
        metrics = make_synthetic_metrics(perp, seed=seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
        return World(perp=perp, spot=spot, metrics=metrics, smoke=True, has_mark="mark_close" in perp.columns)
    tri = load_params(RUNS["T3"], root)
    first, last = tri.cta.panel_start, tri.cta.panel_end
    assert tri.oi is not None
    perp = read_panel(tri.cta.panel_dir, start=first, end=last)
    return World(
        perp=perp,
        spot=read_spot_panel(tri.carry.spot_panel_dir, start=first, end=last, columns=lv.SPOT_COLUMNS),
        metrics=read_metrics_panel(tri.oi.metrics_panel_dir, start=first, end=last, columns=METRICS_COLUMNS),
        smoke=False,
        has_mark="mark_close" in perp.columns,
    )


def _smoke_windows(params: Any, world: World) -> Any:
    """冒烟模式：面板窗口换成合成行情的实际区间，样本外窗口取预热之后的部分（各实验脚本的冒烟口径相同）。"""
    first, last = world.perp["timestamp"].min(), world.perp["timestamp"].max()

    def fix(part: Any) -> Any:
        return replace(
            part, panel_start=first, panel_end=last, oos_start=first + timedelta(days=part.smoke_warmup_days), oos_end=last
        )

    if hasattr(params, "cta"):
        kwargs = {"cta": fix(params.cta), "carry": fix(params.carry)}
        if getattr(params, "oi", None) is not None:
            kwargs["oi"] = fix(params.oi)
        return replace(params, **kwargs)
    return fix(params)


def _leg_spot(params: Any, world: World, spot_dir: Any, *, used: bool) -> pl.DataFrame | None:
    """启用了现货开关的腿才取现货面板：正式模式用该分支自己的读取逻辑，冒烟模式用与合成永续一一对应的合成现货。"""
    if not used:
        return None
    if world.smoke:
        return ou.make_synthetic_spot(world.perp, seed=params.seed)
    return cu.read_spot_panel(spot_dir, start=params.panel_start, end=params.panel_end)


def prepare_inputs(spec: RunSpec, params: Any, world: World) -> dict[str, Any]:
    """按实验类型准备各腿的输入（币池 / 信号 / 行情），键为 ``cta`` / ``carry`` / ``oi``（用不到的腿为 None）。"""
    con = ov.make_quiet_console()
    cta_params = params if spec.kind == "cta" else getattr(params, "cta", None)
    oi_params = params if spec.kind == "oi" else getattr(params, "oi", None)
    inputs: dict[str, Any] = {"cta": None, "carry": None, "oi": None}
    if cta_params is not None:
        inputs["cta"] = cp.prepare_cta_inputs(
            world.perp, cta_params, console=con, spot=_leg_spot(cta_params, world, cta_params.spot_panel_dir, used=cp.spot_used(cta_params))
        )
    if spec.kind in ("dual", "tri"):
        inputs["carry"] = lv.prepare_carry_inputs(world.perp, world.spot, params.carry, console=con)
    if oi_params is not None:
        inputs["oi"] = ov.prepare_oi_inputs(
            world.perp, world.metrics, oi_params, console=con,
            spot=_leg_spot(oi_params, world, oi_params.spot_panel_dir, used=ov.spot_used(oi_params)),
        )
    return inputs


def run_base(spec: RunSpec, params: Any, inputs: dict[str, Any]) -> Run:
    """基准成本档的一遍完整回放（与各实验脚本的基准档同一套调用，只跑这一档）。"""
    if spec.kind == "cta":
        held = inputs["cta"]
        result = ce.run_engine(
            held.bars, held.signals, held.members, params.rules, params.sizing, params.engine, params.cost.fee_one_way,
            bar_hours=params.signals.bar_hours, entry_score=params.signals.entry_score, exit_score=params.signals.exit_score,
            continuous=params.continuous,
        )
        metrics = ce.evaluate(result, held.btc_ret, periods_per_year=params.engine.periods_per_year)
        return Run(result.timestamps, result.equity, metrics, result.ledger, {"cta": result.trades}, held.btc_ret)
    if spec.kind == "oi":
        level = ov.run_oi_level(inputs["oi"], params, params.cost.fee_one_way)
        return Run(level.result.timestamps, level.result.equity, level.metrics, level.result.ledger, {"oi": level.result.trades}, inputs["oi"].btc_ret)
    fee, carry_cost = params.carry.cost.fee_perp_one_way, params.carry.cost.at(params.carry.cost.fee_perp_one_way)
    if spec.kind == "dual":
        level = pp.run_portfolio_level(inputs["cta"], params, inputs["carry"], carry_cost, cta_cost=fee)
        trades = {"cta": level.result.cta_result.trades}
    else:
        assert inputs["oi"] is not None and params.oi is not None
        level = tq.run_tri_level(inputs["cta"], params, inputs["carry"], carry_cost, inputs["oi"], cta_cost=fee, oi_cost=fee)
        assert level.result.oi_result is not None
        trades = {"cta": level.result.cta_result.trades, "oi": level.result.oi_result.trades}
    return Run(level.result.timestamps, level.result.equity, level.metrics, level.result.ledger, trades, inputs["cta"].btc_ret)


def committed_summary(spec: RunSpec, params: Any) -> dict[str, Any] | None:
    """已入库的运行汇总（``reports/<branch>/<run_id>/summary.json``）；没有则为 None。"""
    path = params.reports_dir / spec.run_id / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def committed_metrics(spec: RunSpec, params: Any) -> dict[str, Any] | None:
    """已入库汇总里的绩效指标；汇总不存在时为 None。"""
    summary = committed_summary(spec, params)
    return None if summary is None else summary.get("metrics")


def baseline_check(run: Run, committed: dict[str, Any] | None) -> dict[str, Any]:
    """体检进程内重跑的基准档与已入库汇总是否一致（不一致说明引擎或数据变了，体检结论作废）。"""
    if committed is None:
        return {"available": False, "max_abs_diff": None, "failed": []}
    diffs = {
        key: abs(float(run.metrics[key]) - float(committed[key]))
        for key in METRIC_KEYS if run.metrics.get(key) is not None and committed.get(key) is not None
    }
    failed = [key for key, value in diffs.items() if value > BASELINE_TOL]
    return {"available": True, "max_abs_diff": max(diffs.values()) if diffs else None, "failed": failed}


# --------------------------------------------------------------------------------------
# 四项体检
# --------------------------------------------------------------------------------------
def price_table(perp: pl.DataFrame, symbols: Sequence[str], *, has_mark: bool) -> pl.DataFrame:
    """P0-01 用的结算行情：只留涉及到的合约（面板没有标记收盘价时退化为收盘价），并带上 K 线有效性谓词要用的三列。"""
    frame = perp.filter(pl.col("symbol").is_in(list(symbols)))
    if not has_mark:
        frame = frame.with_columns(pl.col("close").alias("mark_close"))
    return frame.select("symbol", "timestamp", "open", "close", "mark_close", pl.col("funding_rate").alias("funding"), *VALID_COLUMNS)


def merge_deltas(parts: Sequence[dict[str, Any]], name: str) -> tuple[np.ndarray, np.ndarray]:
    """多条腿的逐小时差额合并（同小时相加）。"""
    hours = np.unique(np.concatenate([part["hours"] for part in parts])) if parts else np.zeros(0, dtype=np.int64)
    delta = np.zeros(hours.size)
    for part in parts:
        delta[np.searchsorted(hours, part["hours"])] += part[name]
    return hours, delta


def funding_check(
    label: str, legs: Sequence[str], run: Run, world: World, out_dir: Path, *, initial_equity: float, periods_per_year: int
) -> dict[str, Any]:
    """P0-01：一次账本的各腿逐笔重算；多条腿时另把各腿差额合并叠加到账户权益上（Carry 腿不在核对范围内）。

    每腿另统计引擎没有入账的结算（持仓跨过 K 线无效的结算小时），有则把逐笔明细写成 ``p0_01_<账本>_<腿>_skipped.csv``。
    """
    block: dict[str, Any] = {"legs": {}, "valuation": "close" if not world.has_mark else "mark_close"}
    audits = []
    for leg in legs:
        trades = run.trades[leg]
        prices = price_table(world.perp, trades["symbol"].unique().to_list(), has_mark=world.has_mark)
        audit = funding_order_audit(trades.select(TRADE_COLUMNS), prices, valid=LEG_VALID[leg]())
        failed = audit["reconstruction"]["n_failed"]
        if failed:
            raise RuntimeError(
                f"{label} · {leg} 腿有 {failed} 笔按顺序 A 重算的资金费与账本记录不符"
                f"（最大偏差 {audit['reconstruction']['max_abs_error']:.3e}），体检结论作废"
            )
        audit["detail"].write_csv(out_dir / f"p0_01_{label.lower()}_{leg}_trades.csv")
        block["legs"][leg] = funding_order_block(
            run.timestamps, run.equity, audit, initial_equity=initial_equity, periods_per_year=periods_per_year
        )
        skipped = skipped_settlements(trades.select(TRADE_COLUMNS), prices, valid=LEG_VALID[leg]())
        block["legs"][leg]["skipped"] = {key: value for key, value in skipped.items() if key != "detail"}
        if skipped["n_settlements"]:
            skipped["detail"].write_csv(out_dir / f"p0_01_{label.lower()}_{leg}_skipped.csv")
        audits.append(audit)
    if len(audits) > 1:
        merged = {"hours": merge_deltas(audits, "delta_open")[0]}
        merged["delta_open"] = merge_deltas(audits, "delta_open")[1]
        merged["delta_mark"] = merge_deltas(audits, "delta_mark")[1]
        block["account"] = funding_order_block(
            run.timestamps, run.equity, merged, initial_equity=initial_equity, periods_per_year=periods_per_year
        )
    return block


def leave_top_k(
    key: str, spec: RunSpec, params: Any, inputs: dict[str, Any], run: Run, out_dir: Path, *, ks: Sequence[int] = (0, *LEAVE_TOP_K)
) -> dict[str, Any]:
    """P0-02：一次账本 OI 腿的事件表、Top-10 与逐次剔除前 1 / 2 / 3 大事件的重放（``k = 0`` 即原账本）。"""
    events, summary = event_table(run.trades["oi"])
    total = summary["sum_net_pnl"]
    ranked = events.sort("net_pnl", descending=True) if events.height else events  # 没有已平仓交易时事件表为空
    top = [
        {
            "rank": rank, "event_id": int(row["event_id"]), "start": row["start"].isoformat(), "end": row["end"].isoformat(),
            "n_trades": int(row["n_trades"]), "n_symbols": int(row["n_symbols"]), "n_stop": int(row["n_stop"]),
            "net_pnl": float(row["net_pnl"]), "share_of_net": float(row["net_pnl"]) / total if total > 0.0 else None,
        }
        for rank, row in enumerate(ranked.head(TOP_EVENT_ROWS).iter_rows(named=True), start=1)
    ]
    replays: list[dict[str, Any]] = []
    for k in ks:
        windows = event_windows(events, k)
        replay, blocked = run, 0
        if k and windows:
            masked, blocked = mask_signal_windows(inputs["oi"].signals, windows)
            replay = run_base(spec, params, {**inputs, "oi": replace(inputs["oi"], signals=masked)})
            replay.trades["oi"].write_csv(out_dir / f"p0_02_{key.lower()}_leave_top{k}_oi_trades.csv")
        inside = entries_in_windows(replay.trades["oi"]["entry_time"], windows)
        if inside:
            raise RuntimeError(f"{key} 剔除 Top-{k} 后的重放仍有 {inside} 笔开仓落在被屏蔽的事件时段内，屏蔽没有生效")
        _, left = event_table(replay.trades["oi"])
        replays.append({
            "k": k, "masked_events": [(start.isoformat(), end.isoformat()) for start, end in windows], "n_signals_blocked": blocked,
            "n_trades": left["n_trades"], "n_events": left["n_events"], "n_events_expected": max(summary["n_events"] - k, 0),
            "sum_net_pnl": left["sum_net_pnl"], **{metric: replay.metrics.get(metric) for metric in METRIC_KEYS},
        })
    return {"n_trades": summary["n_trades"], "n_events": summary["n_events"], "sum_net_pnl": total, "top_share": summary["top_share"],
            "top10": top, "replays": replays}


def leave_top_verdict(replays_o2: Sequence[dict[str, Any]], replays_t3: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """P0-02 预登记失败判据：剔除 Top-2 事件后 O2 净夏普 < 0.25 或 T3 净夏普 < 0.85 → O2 对单次闪崩高度依赖。"""
    def sharpe_at(replays: Sequence[dict[str, Any]]) -> float | None:
        return next(row["sharpe"] for row in replays if row["k"] == 2)

    o2, t3 = sharpe_at(replays_o2), sharpe_at(replays_t3)
    o2_fail, t3_fail = o2 is None or o2 < O2_SHARPE_FLOOR, t3 is None or t3 < T3_SHARPE_FLOOR
    return {
        "o2_sharpe_leave_top2": o2, "t3_sharpe_leave_top2": t3, "o2_below_floor": o2_fail, "t3_below_floor": t3_fail,
        "o2_floor": O2_SHARPE_FLOOR, "t3_floor": T3_SHARPE_FLOOR, "dependent": o2_fail or t3_fail,
        "verdict": "O2 对单次闪崩高度依赖，不宜继续放大其风险预算" if o2_fail or t3_fail else "未触发预登记失败判据：剔除 Top-2 后 O2 与 T3 的净夏普都仍在门槛之上",
    }


# --------------------------------------------------------------------------------------
# P0-03：纯对照的归因桥接
# --------------------------------------------------------------------------------------
P0_03_RUNS: tuple[str, ...] = ("P1", "P1_09", "T2", "T2_PSVOL", "T3")
BRIDGE: tuple[tuple[str, str], ...] = (("P1", "P1_09"), ("P1_09", "T2"), ("T2", "T2_PSVOL"), ("T2_PSVOL", "T3"))
P0_04_RUNS: tuple[str, ...] = ("P1", "T2", "T3", "T4", "T5")
MICRO_RUNS: tuple[str, ...] = ("M1", "M2")


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def config_changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """两份配置的逐键差异（``run.name`` 不算），如 ``cta.sizing.max_gross_leverage: 1.0 -> 0.9``。"""
    left, right = _flatten(before), _flatten(after)
    out: list[str] = []
    for key in sorted(set(left) | set(right)):
        if key != "run.name" and left.get(key, "<缺省>") != right.get(key, "<缺省>"):
            out.append(f"{key}: {left.get(key, '<缺省>')} -> {right.get(key, '<缺省>')}")
    return out


def summarize_changes(changes: Sequence[str]) -> str:
    """桥接表里的配置差异：整段都是新增的只写「新增 <段> 段（n 项）」，其余逐键列出。"""
    groups: dict[str, list[str]] = {}
    for item in changes:
        groups.setdefault(item.split(".", 1)[0], []).append(item)
    parts: list[str] = []
    for section, items in groups.items():
        if len(items) > 3 and all("<缺省> ->" in item for item in items):
            parts.append(f"新增 {section} 段（{len(items)} 项）")
        else:
            parts.extend(items)
    return "；".join(parts) or "（无差异）"


def _diff(after: Any, before: Any) -> float | None:
    return None if after is None or before is None else float(after) - float(before)


def bridge_rows(metrics: dict[str, dict[str, Any]], changes: dict[tuple[str, str], list[str]]) -> list[dict[str, Any]]:
    """P0-03 的桥接：相邻两个实验的指标增量 + 两份配置的逐键差异。"""
    rows: list[dict[str, Any]] = []
    for before, after in BRIDGE:
        left, right = metrics[before], metrics[after]
        rows.append({
            "from": before, "to": after, "config_changes": changes[(before, after)],
            "diff_sharpe": _diff(right.get("sharpe"), left.get("sharpe")),
            "diff_ann_return": _diff(right.get("ann_return"), left.get("ann_return")),
            "diff_max_drawdown": _diff(right.get("max_drawdown"), left.get("max_drawdown")),
            "diff_max_drawdown_hourly": _diff(right.get("max_drawdown_hourly"), left.get("max_drawdown_hourly")),
        })
    return rows


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def run_p0_audit(
    root: Path | str = Path("."),
    *,
    smoke: bool = False,
    output_dir: Path | None = None,
    reports_dir: Path | None = None,
    console: Console | None = None,
    write_report: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """跑完四项 P0 体检与实验 #08 的事件诊断，返回结果字典（``p0_audit.json`` 的内容）。

    正式模式：P0-01 / P0-02 / #08 在进程内重跑基准成本档并与已入库汇总核对；P0-03 读五份入库汇总；P0-04 读五份入库汇总
    与本地明细账本。冒烟模式（``smoke=True``）全部用合成行情在进程内跑通，只把结果写进 ``output_dir``，不写 ``reports/``。
    """
    root = Path(root).resolve()
    started = time.perf_counter()
    con = console or cr.make_console()
    out_dir = Path(output_dir) if output_dir is not None else root / "outputs" / (f"{AUDIT_FOLDER}_smoke" if smoke else AUDIT_FOLDER)
    out_dir.mkdir(parents=True, exist_ok=True)
    world = load_world(root, smoke=smoke, seed=seed)
    first, last = world.perp["timestamp"].min(), world.perp["timestamp"].max()
    data_info = {
        "smoke": smoke, "n_perp_rows": world.perp.height, "n_perp_symbols": int(world.perp["symbol"].n_unique()),
        "n_spot_rows": world.spot.height, "n_spot_symbols": int(world.spot["spot_symbol"].n_unique()),
        "n_metrics_rows": world.metrics.height, "panel_start": first.isoformat(), "panel_end": last.isoformat(), "has_mark_close": world.has_mark,
    }
    con.print(
        f"[1/6] 面板就绪：永续 {data_info['n_perp_rows']:,} 行 / {data_info['n_perp_symbols']} 个合约，现货 {data_info['n_spot_rows']:,} 行 / "
        f"{data_info['n_spot_symbols']} 个现货对，metrics {data_info['n_metrics_rows']:,} 行，{first:%Y-%m-%d} ~ {last:%Y-%m-%d} UTC"
        + ("（合成行情）" if smoke else "")
    )
    cache: dict[str, tuple[RunSpec, Any, dict[str, Any], Run]] = {}
    checks: dict[str, Any] = {}

    def load(key: str) -> tuple[RunSpec, Any]:
        spec = RUNS[key]
        params = load_params(spec, root)
        return spec, (_smoke_windows(params, world) if smoke else params)

    def baseline(key: str) -> tuple[RunSpec, Any, dict[str, Any], Run]:
        if key not in cache:
            spec, params = load(key)
            inputs = prepare_inputs(spec, params, world)
            cache[key] = (spec, params, inputs, run_base(spec, params, inputs))
            con.print(f"      {key}（{spec.run_id}）基准成本档回放完成")
        return cache[key]

    def checked(key: str, *, required: bool = True) -> dict[str, Any] | None:
        """进程内重跑的基准档与已入库汇总核对（冒烟模式没有入库汇总，跳过）；返回入库汇总或 None。"""
        spec, params, _, run = baseline(key)
        summary = None if smoke else committed_summary(spec, params)
        if summary is None and required and not smoke:
            raise RuntimeError(f"{key}（{spec.run_id}）还没有入库的运行汇总，请先跑 {spec.config} 的正式实验")
        check = baseline_check(run, None if summary is None else summary["metrics"])
        if check["failed"]:
            raise RuntimeError(
                f"{key} 进程内重跑的基准档与已入库汇总不一致（{check['failed']}，最大偏差 {check['max_abs_diff']:.3e}），体检结论作废"
            )
        checks[key] = check
        return summary

    con.print("[2/6] P0-01 结算小时资金费的双顺序重算（C1 / O2 / T3 基准成本档）...")
    p0_01: dict[str, Any] = {}
    for key, legs in (("C1", ("cta",)), ("O2", ("oi",)), ("T3", ("cta", "oi"))):
        spec, params, _, run = baseline(key)
        checked(key)
        carry = getattr(params, "carry", None)
        p0_01[key.lower()] = funding_check(
            key, legs, run, world, out_dir,
            initial_equity=params.engine.initial_equity if carry is None else carry.account.initial_equity,
            periods_per_year=params.engine.periods_per_year if carry is None else carry.periods_per_year,
        )
    con.print("[3/6] P0-02 事件聚类与逐次剔除重放（O2 / T3）...")
    blocks: dict[str, dict[str, Any]] = {}
    for key in ("O2", "T3"):
        spec, params, inputs, run = baseline(key)
        checked(key)
        blocks[key] = leave_top_k(key, spec, params, inputs, run, out_dir)
    p0_02 = {"o2": blocks["O2"], "t3": blocks["T3"], "verdict": leave_top_verdict(blocks["O2"]["replays"], blocks["T3"]["replays"])}
    con.print("[4/6] P0-03 纯对照归因桥接（P1 / P1_09 / T2 / T2_PSVOL / T3）...")
    metrics, pillars = {}, {}
    for key in P0_03_RUNS:
        spec, params = load(key)
        initial = params.carry.account.initial_equity
        if smoke:
            checked(key)
            run = cache[key][3]
            attribution = (tp.pillar_attribution if spec.kind == "tri" else dp.pillar_attribution)(run.ledger, initial_equity=initial)
            metrics[key], pillars[key] = run.metrics, attribution
        else:
            summary = committed_summary(spec, params)
            if summary is None:
                raise RuntimeError(f"P0-03 需要 {key}（{spec.run_id}）的入库汇总，请先跑 {spec.config} 的正式实验")
            metrics[key], pillars[key] = summary["metrics"], summary.get("pillars") or {}
    configs = {key: yaml.safe_load((root / RUNS[key].config).read_text(encoding="utf-8")) for key in P0_03_RUNS}
    changes = {(before, after): config_changes(configs[before], configs[after]) for before, after in BRIDGE}
    p0_03 = {
        "runs": {
            key: {
                "metrics": {metric: metrics[key].get(metric) for metric in METRIC_KEYS},
                "pillar_pnl": {pillar: pillars[key].get(f"{pillar}_pnl") for pillar in PILLAR_FLOWS},
            }
            for key in P0_03_RUNS
        },
        "bridge": bridge_rows(metrics, changes),
    }
    con.print("[5/6] P0-04 小时级最大回撤拆解（P1 / T2 / T3 / T4 / T5）...")
    p0_04: dict[str, Any] = {}
    for key in P0_04_RUNS:
        spec, params = load(key)
        if smoke:
            checked(key)
            ledger, run_metrics = cache[key][3].ledger, cache[key][3].metrics
        else:
            summary = committed_summary(spec, params)
            path = root / "outputs" / spec.run_id / "hourly_ledger.csv"
            if summary is None or not path.exists():
                raise RuntimeError(f"P0-04 需要 {key}（{spec.run_id}）的入库汇总与本地明细账本 {path}")
            ledger = pl.read_csv(path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
            run_metrics = summary["metrics"]
        block = drawdown_block(
            ledger, initial_equity=params.carry.account.initial_equity, daily_max_drawdown=run_metrics.get("max_drawdown")
        )
        hourly = run_metrics.get("max_drawdown_hourly")
        block["hourly_identity_error"] = None if hourly is None else abs(block["max_drawdown_hourly"] - float(hourly))
        if block["hourly_identity_error"] is not None and block["hourly_identity_error"] > RECONSTRUCTION_TOL:
            raise RuntimeError(f"{key} 小时级最大回撤 {block['max_drawdown_hourly']} 与入库汇总 {hourly} 不一致")
        if block["identity_error"] > RECONSTRUCTION_TOL:
            raise RuntimeError(f"{key} 回撤期各支柱损益之和与权益变化相差 {block['identity_error']:.3e}")
        p0_04[key.lower()] = block
    con.print("[6/6] 实验 #08 的事件诊断（M1 / M2 的剔除 Top-2 重放）...")
    micro: dict[str, Any] = {}
    for key in ("O2", *MICRO_RUNS):
        if key == "O2":
            block = blocks["O2"]
        else:
            spec, params, inputs, run = baseline(key)
            checked(key, required=False)  # M1 / M2 的入库汇总还没有时照样重放，报告里注明没有核对
            block = leave_top_k(key, spec, params, inputs, run, out_dir, ks=(0, MICRO_LEAVE_TOP_K))
        base = block["replays"][0]
        left = next(row for row in block["replays"] if row["k"] == MICRO_LEAVE_TOP_K)
        micro[key.lower()] = {
            "label": key, "n_trades": block["n_trades"], "n_events": block["n_events"], "sum_net_pnl": block["sum_net_pnl"],
            "top2_share_of_net": (block["top_share"].get("top2") or {}).get("share_of_net"),
            "sharpe": base["sharpe"], "max_drawdown": base["max_drawdown"], "max_drawdown_hourly": base["max_drawdown_hourly"],
            "leave_top2": {name: left[name] for name in ("n_events", "n_trades", "sharpe", "max_drawdown", "max_drawdown_hourly")},
        }
    tri = load_params(RUNS["T3"], root)
    result: dict[str, Any] = {
        "run_id": AUDIT_FOLDER,
        "created_at": datetime.now(UTC).isoformat(),
        "smoke": smoke,
        "window": {
            "label": WINDOW_LABEL, "oos_start": tri.carry.oos_start.isoformat(), "oos_end": tri.carry.oos_end.isoformat(),
            "n_months": tri.n_months,
        },
        "data": data_info,
        "baseline_check": checks,
        "p0_01": p0_01,
        "p0_02": p0_02,
        "p0_03": p0_03,
        "p0_04": p0_04,
        "micro_events": micro,
    }
    result["elapsed_sec"] = time.perf_counter() - started
    report_dir = None if smoke or not write_report else (Path(reports_dir) if reports_dir is not None else root / "reports" / "portfolio" / AUDIT_FOLDER)
    write_audit(result, out_dir, report_dir)
    con.print(f"体检汇总已写入 {out_dir}" + (f"，并入库到 {report_dir}" if report_dir is not None else ""))
    return result


def write_audit(result: dict[str, Any], out_dir: Path, report_dir: Path | None) -> None:
    """写 ``p0_audit.json`` / ``p0_audit.md``：明细目录里总有一份，给了 ``report_dir`` 时再写一份入库的。"""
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
def _clock(iso: str | None) -> str:
    return "-" if iso is None else iso[:16].replace("T", " ")


def _signed(value: Any, digits: int = 4) -> str:
    """初始净值单位的差额 → 带正负号的百分比。"""
    return "-" if value is None else f"{value:+.{digits}%}"


def _flag(flag: bool | None) -> str:
    return "-" if flag is None else "触发" if flag else "未触发"


def _p0_01_sections(p0_01: dict[str, Any]) -> list[cr.Section]:
    rows = []
    for key in ("c1", "o2", "t3"):
        block = p0_01[key]
        items = [(f"{key.upper()} · {'CTA 腿' if leg == 'cta' else 'OI_Rev 腿'}", item) for leg, item in block["legs"].items()]
        if "account" in block:
            items.append((f"{key.upper()} · 账户权益（两条腿的差额合并叠加）", block["account"]))
        for name, item in items:
            affected, sums = item.get("affected"), item.get("sum_funding")
            rows.append((
                name, str(item.get("n_trades", "-")), str(item.get("n_trades_with_settlement", "-")),
                (
                    f"{affected['n_opened_in_settlement']} / {affected['n_closed_in_settlement']}"
                    f"（硬止损 {affected['n_closed_stop']}）"
                ) if affected else "-",
                str(affected["n_hours"]) if affected else "-",
                _pct(sums.get("a")) if sums else "-", _pct(sums.get("b_open")) if sums else "-",
                _signed(item["open"]["diff_membership"]) if "open" in item else "-",
                _signed(item["open"]["diff_price"]) if "open" in item else "-",
                _signed(item["open"]["diff_total"]) if "open" in item else "-",
                _signed(item["mark"]["diff_total"]) if "mark" in item else "-",
                _signed(item["b_open"]["diff_total_return"]), _num(item["b_open"]["diff_sharpe"], 3), _num(item["b_mark"]["diff_sharpe"], 3),
                f"{item['reconstruction']['max_abs_error']:.1e}" if "reconstruction" in item else "-",
            ))
    return [cr.Section(
        "P0-01 结算小时资金费：顺序 A（现引擎）vs 顺序 B（保守边界，基准成本档）",
        (
            "账本", "交易笔数", "含结算小时的笔数", "结算小时开盘 / 平仓的笔数", "受影响小时数", "Σ资金费 A", "Σ资金费 B（开盘价）",
            "成员差", "估值价差", "B − A（开盘价）", "B − A（标记价）", "净收益差", "Δ夏普（开盘价）", "Δ夏普（标记价）", "逐笔重算最大偏差",
        ),
        tuple(rows),
        note=(
            "顺序 A（现引擎）：结算小时收盘结算，小时末仍持仓的仓位付 / 收——当小时开盘新开的仓位付，当小时内止损或信号离场的仓位不付；"
            "顺序 B：结算发生在小时开盘瞬间，开盘前已持有的仓位付——当小时内被止损的旧仓位也付，当小时开盘才新建的仓位不付。"
            "「结算小时开盘 / 平仓的笔数」是两种顺序付不付不同的交易，「受影响小时数」是其中有开仓或平仓的结算小时数。"
            "B − A = 成员差（按 A 的估值价计）+ 估值价差（B 用结算小时开盘价，或上一小时末的标记收盘价）。"
            "差额逐小时叠加到原权益上重算指标，不重新定仓；Carry 腿不在核对范围内。损益单位为初始净值，+ 为收入。"
            "逐笔重算只取 K 线有效的小时（与引擎一致），引擎没有入账的结算见下一张表。"
        ),
    )]


def _p0_01_skipped_section(p0_01: dict[str, Any]) -> cr.Section:
    rows = []
    for key in ("c1", "o2", "t3"):
        for leg, item in p0_01[key]["legs"].items():
            skipped = item.get("skipped")
            if skipped is None:
                continue
            total = abs(item["sum_funding"]["a"])
            rows.append((
                f"{key.upper()} · {'CTA 腿' if leg == 'cta' else 'OI_Rev 腿'}", str(skipped["n_settlements"]), str(skipped["n_trades"]),
                str(skipped["n_own_close"]), str(skipped["n_unpriced"]), _signed(skipped["sum_amount"], 6),
                _pct(skipped["sum_amount"] / total, 2) if total > 0.0 else "-",
                f"p0_01_{key}_{leg}_skipped.csv" if skipped["n_settlements"] else "-",
            ))
    empty = not rows or all(row[1] == "0" for row in rows)
    return cr.Section(
        "P0-01 附带发现：引擎没有入账的结算（持仓跨过 K 线无效的结算小时，基准成本档）",
        ("账本", "未入账的结算笔数", "涉及交易笔数", "当小时有收盘价", "没有任何参考价", "估算金额合计", "占已入账资金费净额", "逐笔明细"),
        tuple(rows),
        note=(
            ("本次体检的三本账、四条腿都没有被跳过的结算。" if empty else "")
            + "两个引擎铺行情数组时只收有效 1H K 线（价格四项为正且成交额为正），无效 K 线的小时连资金费率一起置为缺失："
            "持仓跨过这样的结算小时既不付也不收，资金费率的取值本身仍在面板里。"
            "本表按顺序 A 的成员口径（入场时刻 ≤ 结算小时 < 离场时刻）统计这类结算，金额按当小时收盘价（缺失时取之前最后一根有效 K 线"
            "的收盘价）估算，只作量级参考；+ 为收入，初始净值单位。「占已入账资金费净额」= 估算金额合计 / 该腿已入账资金费净额的绝对值，"
            "净额为 0 时记 -。逐笔明细是 `outputs/phase8_p0_audit/` 下的 `p0_01_<账本>_<腿>_skipped.csv`，只在该腿有未入账结算时生成。"
            "这是引擎的既有行为，阶段四 ~ 七的全部入库结果都建立在同一口径上；是否补记由研发团队裁决，本次体检不改动引擎。"
        ),
    )


def _pct(value: Any, digits: int = 2) -> str:
    return cr.fmt(value, digits, pct=True)


def _num(value: Any, digits: int = 2) -> str:
    return cr.fmt(value, digits)


def _p0_02_sections(p0_02: dict[str, Any]) -> list[cr.Section]:
    labels = {"o2": "O2（单支柱）", "t3": "T3 · OI_Rev 腿"}
    summary_rows = []
    for key, label in labels.items():
        block = p0_02[key]
        share = block["top_share"]
        summary_rows.append((
            label, str(block["n_trades"]), str(block["n_events"]), _pct(block["sum_net_pnl"]),
            *(_pct(share[f"top{k}"]["share_of_net"], 1) for k in (1, 2, 3, 5, 10)),
        ))
    out = [cr.Section(
        "P0-02 市场冲击事件聚类（相邻入场间隔 ≤ 24 小时归入同一事件，基准成本档，已平仓）",
        ("账本", "交易笔数", "独立事件数", "全腿净损益", "Top-1 占比", "Top-2 占比", "Top-3 占比", "Top-5 占比", "Top-10 占比"),
        tuple(summary_rows),
        note="占比 = 按净利降序的前 k 个事件的净损益 / 全腿已平仓净损益（全腿净损益不为正时记 -）。损益单位为初始净值。",
    )]
    for key, label in labels.items():
        out.append(cr.Section(
            f"P0-02 按净利降序的前 {TOP_EVENT_ROWS} 个独立事件 · {label}",
            ("名次", "事件号", "首笔入场（UTC）", "末笔入场（UTC）", "笔数", "币种数", "其中硬止损", "净损益", "占全腿净利"),
            tuple(
                (
                    str(row["rank"]), str(row["event_id"]), _clock(row["start"]), _clock(row["end"]), str(row["n_trades"]),
                    str(row["n_symbols"]), str(row["n_stop"]), _pct(row["net_pnl"]), _pct(row["share_of_net"], 1),
                )
                for row in p0_02[key]["top10"]
            ),
            note="事件号按首笔入场时间排序；不足 10 个事件时有多少列多少。",
        ))
    replay_rows = []
    for key, label in labels.items():
        for row in p0_02[key]["replays"]:
            masked = "、".join(f"{_clock(start)} ~ {_clock(end)}" for start, end in row["masked_events"]) or "-"
            replay_rows.append((
                label, "原账本" if row["k"] == 0 else f"Top-{row['k']}", "-" if row["k"] == 0 else str(row["n_signals_blocked"]),
                f"{row['n_events']}（预期 {row['n_events_expected']}）", str(row["n_trades"]), _pct(row["sum_net_pnl"]),
                _pct(row["ann_return"]), _num(row["sharpe"]), _pct(row["max_drawdown"]), _pct(row["max_drawdown_hourly"]), masked,
            ))
    verdict = p0_02["verdict"]
    out.append(cr.Section(
        "P0-02 逐次剔除重放（Leave-Top-K-Events-Out，完整重跑，基准成本档）",
        ("账本", "剔除", "被屏蔽的信号柱数", "剩余独立事件数", "已平仓笔数", "OI_Rev 腿净损益", "净年化（账户）", "净夏普（账户）", "日线最大回撤", "小时级最大回撤", "被屏蔽的事件（首笔 ~ 末笔入场，UTC）"),
        tuple(replay_rows),
        note=(
            "屏蔽 = 把闭合时刻落在 [首笔入场 − 3h, 末笔入场 + 23h] 的 4H 信号柱的企稳形态置为否，禁止入场时刻落在 "
            "[首笔入场, 末笔入场 + 24h) 内的一切开仓；CTA 与 Carry 腿不动（T3 是完整重跑统一账户）。每次重放后都断言被屏蔽时段内没有任何开仓。"
            "剩余事件数按重放后的新账本重新聚类。"
        ),
    ))
    out.append(cr.Section(
        "P0-02 预登记失败判据（剔除 Top-2 事件后）",
        ("判据", "剔除 Top-2 后的净夏普", "门槛", "结果"),
        (
            ("O2 净夏普跌破", _num(verdict["o2_sharpe_leave_top2"]), f"{verdict['o2_floor']:g}", _flag(verdict["o2_below_floor"])),
            ("T3 净夏普跌破", _num(verdict["t3_sharpe_leave_top2"]), f"{verdict['t3_floor']:g}", _flag(verdict["t3_below_floor"])),
        ),
        note=f"结论：{verdict['verdict']}。",
    ))
    return out


def _p0_03_sections(p0_03: dict[str, Any]) -> list[cr.Section]:
    run_rows = tuple(
        (
            key, _num(run["metrics"].get("sharpe")), _pct(run["metrics"].get("ann_return")), _pct(run["metrics"].get("total_return")),
            _pct(run["metrics"].get("max_drawdown")), _pct(run["metrics"].get("max_drawdown_hourly")),
            _pct(run["pillar_pnl"].get("cta")), _pct(run["pillar_pnl"].get("carry")), _pct(run["pillar_pnl"].get("oi")),
        )
        for key, run in p0_03["runs"].items()
    )
    bridge_rows = tuple(
        (
            f"{row['from']} → {row['to']}", summarize_changes(row["config_changes"]), _num(row["diff_sharpe"]),
            _pct(row["diff_ann_return"]), _pct(row["diff_max_drawdown"]), _pct(row["diff_max_drawdown_hourly"]),
        )
        for row in p0_03["bridge"]
    )
    return [
        cr.Section(
            "P0-03 纯对照归因：五份统一账户实验（基准成本档）",
            ("实验", "净夏普", "净年化", "总收益", "日线最大回撤", "小时级最大回撤", "CTA 损益", "Carry 损益", "OI_Rev 损益"),
            run_rows,
            note="P1_09 与 T2_PSVOL 是补齐的两场纯对照，不是新策略，不设通过 / 失败判据。损益单位为初始净值；没有的腿记 0。",
        ),
        cr.Section(
            "P0-03 归因桥接：相邻两场实验的增量与配置差异",
            ("桥接", "配置差异（逐键）", "Δ净夏普", "Δ净年化", "Δ日线最大回撤", "Δ小时级最大回撤"),
            bridge_rows,
            note=(
                "四段增量依次是：CTA 总杠杆上限 1.0 → 0.90（不挂 OI 腿）、加 OI 腿、仅改 s_vol_source、T2_PSVOL → T3 的全部改动。"
                "配置差异由脚本逐键比较两份 YAML 得出，没有事先假定。"
            ),
        ),
    ]


def _p0_04_sections(p0_04: dict[str, Any]) -> list[cr.Section]:
    rows, pillar_rows = [], []
    for key, block in p0_04.items():
        label = key.upper()
        worst, worst_24 = block["worst_hour"] or {}, block["worst_24h"] or {}
        rows.append((
            label, _pct(block["max_drawdown_daily"]), _pct(block["max_drawdown_hourly"]), _clock(block["peak_time"]), _clock(block["trough_time"]),
            _clock(block["recovery_time"]), f"{block['peak_to_trough_days']:.1f}",
            "-" if block["recovery_days"] is None else f"{block['recovery_days']:.1f}",
            _pct(worst.get("return")), _clock(worst.get("time")), _pct(worst_24.get("return")),
            _clock(worst_24.get("start_time")), _clock(worst_24.get("end_time")),
            _num(block["margin_ratio_trough"]), _num(block["margin_ratio_min_in_drawdown"]),
        ))
        pnl, share = block["pillar_pnl"], block["pillar_share"]
        pillar_rows.append((
            label, _pct(block["equity_change"]), _pct(pnl.get("cta")), _pct(pnl.get("carry")), _pct(pnl.get("oi")),
            f"{block['identity_error']:.1e}",
            " / ".join(f"{_pct(share.get(name), 0)}" for name in ("cta", "carry", "oi")),
        ))
    return [
        cr.Section(
            "P0-04 小时级最大回撤拆解（基准成本档）",
            (
                "实验", "日线最大回撤", "小时级最大回撤", "峰值时刻（UTC）", "谷底时刻（UTC）", "恢复时刻（UTC）", "峰 → 谷天数",
                "恢复天数", "最差单小时", "最差单小时时刻（UTC）", "最差滚动 24 小时", "最差 24 小时起点（UTC）", "最差 24 小时终点（UTC）",
                "谷底期货保证金率", "回撤期内最低保证金率",
            ),
            tuple(rows),
            note=(
                "小时级最大回撤按逐小时权益计算（前补初始净值作为起点，与汇总指标 max_drawdown_hourly 同一口径）；峰值取谷底之前最后一次触及的最高点，"
                "恢复 = 谷底之后首次回到峰值，到窗口末仍未回到记 -。最差单小时 / 滚动 24 小时 = 该小时（连续 24 小时）末权益相对前一时点权益的收益。"
                "期货保证金率 = Futures_Equity / Perp_Gross_Notional，没有永续仓位的小时记 -。"
            ),
        ),
        cr.Section(
            "P0-04 小时级最大回撤期内各支柱的损益贡献（基准成本档）",
            ("实验", "权益变化（谷底 − 峰值）", "CTA", "Carry", "OI_Rev", "恒等式误差", "份额 CTA / Carry / OI_Rev"),
            tuple(pillar_rows),
            note=(
                "回撤期 = 峰值时刻之后到谷底时刻的各小时；各支柱损益 = 已实现 + 资金费 − 费用 + 浮盈变化，三者之和 = 权益变化"
                "（初始净值单位，亏损为负）。份额 = 各支柱损益 / 权益变化，回撤期为负时亏损支柱的份额为正；双支柱 P1 没有 OI_Rev。"
            ),
        ),
    ]


def _micro_section(micro: dict[str, Any]) -> cr.Section:
    labels = {"o2": "O2（山寨选币）", "m1": "M1（BTC/ETH 大盘择时）", "m2": "M2（现货承接选币）"}
    return cr.Section(
        "实验 #08 的事件诊断：O2 / M1 / M2 的独立事件数与剔除 Top-2 后的剩余净夏普（基准成本档）",
        ("实验", "已平仓笔数", "独立事件数", "Top-2 事件占全腿净利", "净夏普", "日线最大回撤", "小时级最大回撤", "剔除 Top-2 后净夏普",
         "剔除后独立事件数", "剔除后已平仓笔数"),
        tuple(
            (
                labels[key], str(block["n_trades"]), str(block["n_events"]), _pct(block["top2_share_of_net"], 1), _num(block["sharpe"]),
                _pct(block["max_drawdown"]), _pct(block["max_drawdown_hourly"]), _num(block["leave_top2"]["sharpe"]),
                str(block["leave_top2"]["n_events"]), str(block["leave_top2"]["n_trades"]),
            )
            for key, block in micro.items()
        ),
        note="聚类与屏蔽口径同 P0-02；M1 / M2 是单支柱重放。完整的预登记裁决见 reports/portfolio/phase8_micro_audit/comparison.md。",
    )


def audit_markdown(result: dict[str, Any]) -> str:
    """体检汇总的 Markdown（``p0_audit.md``）。"""
    window, data = result["window"], result["data"]
    checks = result["baseline_check"]
    compared = {key: value["max_abs_diff"] for key, value in checks.items() if value.get("available")}
    header = [
        "# 阶段八 P0 深度体检汇总（T3 与 O2）",
        "",
        f"- 窗口：{window['label']}；样本外 {_clock(window['oos_start'])} ~ {_clock(window['oos_end'])} UTC（{window['n_months']} 个自然月）",
        (
            f"- 数据：永续 {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 个合约，现货 {data['n_spot_rows']:,} 行 / "
            f"{data['n_spot_symbols']} 个现货对，metrics {data['n_metrics_rows']:,} 行；面板读取 {_clock(data['panel_start'])} ~ "
            f"{_clock(data['panel_end'])} UTC"
        ),
        "- 标记价：" + (
            "面板带标记收盘价，顺序 B 另给标记价口径" if data["has_mark_close"] else "面板没有标记收盘价，标记价口径退化为收盘价（冒烟模式）"
        ),
        "- 进程内重跑与入库汇总核对：" + (
            "、".join(f"{key} 偏差 {value:.1e}" for key, value in compared.items()) if compared else "无"
        ) + ("；M1 / M2 的入库汇总尚未产生，未核对" if any(not value.get("available") for value in checks.values()) and not result["smoke"] else ""),
        f"- 用时 {result['elapsed_sec']:.0f} 秒",
    ]
    if result["smoke"]:
        header.insert(1, "")
        header.insert(2, "**合成行情（冒烟测试，以下数字没有实际意义）**")
    sections = [
        *_p0_01_sections(result["p0_01"]),
        _p0_01_skipped_section(result["p0_01"]),
        *_p0_02_sections(result["p0_02"]),
        *_p0_03_sections(result["p0_03"]),
        *_p0_04_sections(result["p0_04"]),
        _micro_section(result["micro_events"]),
    ]
    return cr.markdown_report(header, sections)


__all__ = [
    "AUDIT_FOLDER", "AUDIT_NAME", "BRIDGE", "EVENT_GAP", "LEAVE_TOP_K", "MICRO_LEAVE_TOP_K", "P0_03_RUNS", "P0_04_RUNS", "PILLAR_FLOWS", "RUNS",
    "Run", "RunSpec", "audit_markdown", "baseline_check", "bridge_rows", "cluster_events", "committed_metrics", "committed_summary",
    "config_changes", "drawdown_block", "drawdown_pillars", "drawdown_profile", "entries_in_windows", "event_table", "event_windows",
    "funding_check", "funding_order_audit", "funding_order_block", "leave_top_k", "leave_top_verdict", "load_params", "load_world",
    "mask_signal_windows", "merge_deltas", "overlay_equity", "prepare_inputs", "price_table", "run_base", "run_p0_audit", "skipped_settlements",
    "summarize_changes", "write_audit",
]
