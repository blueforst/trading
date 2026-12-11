"""【实验层 · 阶段四】端到端编排：面板 → 月度 Top 10 币池 → 4H 趋势信号 → 逐小时账本（四档成本）→ 指标与报告。

脚本入口见 ``scripts/run_phase4_cta.py``。全部口径来自锁定配置 ``configs/cta/p4_cta_*.yaml``（常数即规格书事前锁定的值），
本模块只负责把各步串起来并落盘报告，不提供任何调参入口。

产物分两处：
* ``outputs/<run_id>/``（不入库）：全部明细——逐小时账本、日净值（四档成本 + BTC 买入持有）、逐笔交易、止损线历史、
  月度币池、币池成员的 4H 信号表；
* ``reports/cta/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。

Stage 2（docs/PHASE4_STAGE2_SPEC.md）
------------------------------------
* ``entry_multipliers``：外部入场权重乘数表 ``(symbol, signal_time, side, meta_mult)``（分支二经数据文件接入统一账本）；
* ``save_report=False``（命令行 ``--no-reports``）：只写 ``outputs/``，不写 ``reports/``（仅用于导出 AI 训练候选池）；
* Stage 2 的规则与诊断只在**确有启用**时才写进汇总（顶层键 ``stage2``、报告里的“Stage 2 规则与诊断”小节），
  三份 Stage 1 配置的汇总文件因此逐字节不变。

统计口径
--------
* 绩效指标（年化、夏普、回撤、Calmar）都在**日权益序列**（UTC 每日 23:00）上计算，定义与裁判层一致，每年按 365 天年化；
  另报逐小时权益的最大回撤 ``max_drawdown_hourly``；
* 交易统计只计**已平仓**的交易（窗口末仍未平仓的按 ``is_open`` 单列，不计平仓费）；单笔净损益
  ``net_pnl = price_pnl - fee_open - fee_exit + funding_pnl``，单位是初始净值（``initial_equity`` = 1.0）；
* 资金费率收支 ``funding_pnl`` 以 **+ 为收入、- 为付息**；胜率按 ``net_pnl > 0`` 计，盈亏比 = 平均盈利 / |平均亏损|；
* 单边成交额倍数 = 逐笔成交名义 / 成交前一小时权益 之和的一半（开 + 平算一个来回）；月均 = 该倍数 / 窗口覆盖的自然月数。
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from rich.console import Console
from rich.table import Table

from ..config import UTC, get_section, parse_utc, resolve_path
from ..data.panel_builder import read_panel
from ..data.synthetic import make_synthetic_panel
from ..judge import backtester as bt
from ..judge import universe as un
from . import backtester as cta
from .signals import SignalParams, compute_signals
from .universe import month_starts, monthly_pools, pool_members

SHARPE_FLOOR = 1.5  # 验收门槛（docs/PHASE4_CTA_SPEC.md 0）
STAGE2_SHARPE_FLOOR = 1.0  # Stage 2 立项参考线：纯规则 Stage 1 基线净夏普 ≥ 1.0 且逻辑稳健
MAX_DRAWDOWN_FLOOR = -0.20
SMOKE_SYMBOLS = 40
SMOKE_HOURS = 24 * 200
TOP_SYMBOLS = 10  # 逐币贡献表列出的交易最频繁合约数
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
DETAIL_FILES: tuple[str, ...] = ("hourly_ledger.csv", "daily_nav.csv", "trades.csv", "stop_history.csv", "monthly_pools.csv", "signals_4h.parquet")
VOL_HISTORY_FILE = "vol_scale_history.csv"  # 启用波动率目标缩放时另存的逐决策点 s_vol(t)
ENTRY_MULTIPLIER_COLUMNS: tuple[str, ...] = (*cta.MULTIPLIER_KEYS, "meta_mult")
PERFORMANCE_KEYS: tuple[str, ...] = (
    "n_days", "total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_drawdown_hourly", "calmar",
    "win_rate", "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days",
)
TRADE_KEYS: tuple[str, ...] = (
    "n_trades", "n_open_end", "win_rate", "avg_win", "avg_loss", "profit_factor", "expectancy", "avg_holding_hours",
    "median_holding_hours", "max_holding_hours", "n_exit_stop", "n_exit_decay", "n_exit_stale", "exit_share_stop",
    "exit_share_decay", "exit_share_stale", "one_way_notional_multiple", "monthly_one_way_turnover", "daily_one_way_turnover",
    "avg_weight", "n_crowd_halved", "n_expired_opens", "max_alloc_gross_leverage", "max_mtm_gross_leverage", "avg_gross_leverage",
    "avg_n_positions", "time_in_market", "sum_price_pnl", "sum_fees", "sum_funding_pnl", "sum_net_pnl", "open_net_pnl_end",
)
LEG_KEYS: tuple[str, ...] = (
    "n_trades", "n_open_end", "sum_price_pnl", "sum_funding_pnl", "sum_fees", "sum_net_pnl", "win_rate", "avg_holding_hours",
    "avg_weight", "n_exit_stop", "n_exit_decay", "n_exit_stale",
)


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CtaParams:
    run_id: str
    run_name: str
    seed: int
    output_dir: Path  # 全部产物（明细 + 汇总），不入库
    reports_dir: Path  # 只存运行汇总，随代码入库
    panel_dir: Path
    panel_start: datetime  # 面板读取起点（指标与 30 日 ADV 预热）
    panel_end: datetime  # 面板读取终点（含）
    oos_start: datetime  # 样本外绩效窗口起点
    oos_end: datetime  # 样本外绩效窗口终点（含，最后一根 1H K 线的开盘时间）
    smoke_warmup_days: int  # 冒烟模式：合成面板起点到样本外起点的预热天数
    universe: un.UniverseParams
    signals: SignalParams
    rules: cta.RuleParams
    sizing: cta.SizingParams
    engine: cta.EngineParams
    cost: bt.CostParams

    @property
    def n_months(self) -> int:
        """样本外窗口覆盖的自然月数（币池刷新次数）。"""
        return len(month_starts(self.oos_start, self.oos_end))


def _section(cls: type, mapping: Any) -> dict[str, Any]:
    """配置段 → 冻结数据类的构造参数：按字段声明的类型转换（YAML 里写成字符串也能被纠正），未知键报错。"""
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        raise ValueError(f"配置段必须是映射，得到 {type(mapping).__name__}")
    spec = cls.__dataclass_fields__
    unknown = sorted(set(mapping) - set(spec))
    if unknown:
        raise ValueError(f"配置段含 {cls.__name__} 不认识的参数: {unknown}")
    out = dict(mapping)
    for key, value in out.items():
        kind = spec[key].type
        if value is None:
            if "None" in str(kind):  # 形如 ``float | None`` 的可选项：显式写 null 等于关闭
                continue
            raise ValueError(f"{cls.__name__}.{key} 不能为空")
        if kind.split("|")[0].strip() == "int":  # 可选字段按 ``float | None`` 里 | 前的基本类型转换
            out[key] = int(value)
        elif kind.split("|")[0].strip() == "float":
            out[key] = float(value)
        elif kind.split("|")[0].strip() == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{cls.__name__}.{key} 必须是布尔值，得到 {value!r}")
        elif kind.startswith("tuple["):
            out[key] = tuple(value)
        elif kind.startswith("frozenset["):
            out[key] = frozenset(value)
    return out


def _whole_hour(ts: datetime, name: str) -> None:
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError(f"{name} 必须是 UTC 整点: {ts}")


def load_cta_params(cfg: dict[str, Any], *, run_id: str | None = None) -> CtaParams:
    """把 YAML 配置解析成参数对象（各数据类的构造函数负责校验）。"""
    run = get_section(cfg, "run", default={}) or {}
    data = get_section(cfg, "data", default={}) or {}
    panel_start = parse_utc(data.get("start"))
    oos_start = parse_utc(data.get("oos_start"))
    oos_end = parse_utc(data.get("oos_end"))
    panel_end = parse_utc(data.get("end"), default=oos_end)
    if panel_start is None or oos_start is None or oos_end is None:
        raise ValueError("配置需要 data.start、data.oos_start 与 data.oos_end")
    for name, ts in (("data.start", panel_start), ("data.oos_start", oos_start), ("data.oos_end", oos_end), ("data.end", panel_end)):
        _whole_hour(ts, name)
    if not panel_start <= oos_start <= oos_end <= panel_end:
        raise ValueError("需要 data.start <= data.oos_start <= data.oos_end <= data.end")
    name = str(run.get("name", "p4_cta"))
    return CtaParams(
        run_id=run_id or f"{name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        run_name=name,
        seed=int(run.get("seed", 42)),
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports/cta")),
        panel_dir=resolve_path(data.get("panel_dir", "data/panel")),
        panel_start=panel_start,
        panel_end=panel_end,
        oos_start=oos_start,
        oos_end=oos_end,
        smoke_warmup_days=int(data.get("smoke_warmup_days", 62)),
        universe=un.UniverseParams(**_section(un.UniverseParams, cfg.get("universe"))),
        signals=SignalParams(**_section(SignalParams, cfg.get("signals"))),
        rules=cta.RuleParams(**_section(cta.RuleParams, cfg.get("rules"))),
        sizing=cta.SizingParams(**_section(cta.SizingParams, cfg.get("sizing"))),
        engine=cta.EngineParams(**_section(cta.EngineParams, cfg.get("engine"))),
        cost=bt.CostParams(**_section(bt.CostParams, cfg.get("cost"))),
    )


def config_line(params: CtaParams) -> str:
    """关键规则摘要，如 ``4H · Top 10 · 多空 · 吊灯 3.0×ATR · 防拥挤关``；启用波动率目标时另附目标波动。"""
    guard = f"防拥挤开（×{params.rules.crowd_multiplier:g}）" if params.rules.funding_crowd_guard else "防拥挤关"
    line = (
        f"{params.signals.bar_hours}H · Top {params.universe.top_n} · {'多空' if params.rules.allow_short else '纯多头'}"
        f" · 吊灯 {params.rules.k_atr:g}×ATR · {guard}"
    )
    if params.sizing.vol_target_ann is not None:
        line += f" · 目标波动 {params.sizing.vol_target_ann:g}"
    return line


def load_entry_multipliers(source: str | Path | pl.DataFrame) -> pl.DataFrame:
    """读取并校验外部入场权重乘数表 ``(symbol, signal_time, side, meta_mult)``（Parquet 路径或现成的表）。

    键不能重复，``meta_mult`` 必须是 ``[0, 1]`` 内的有限数，``side`` 只能是 ``long`` / ``short``；时间统一成毫秒精度的 UTC。
    """
    frame = source if isinstance(source, pl.DataFrame) else pl.read_parquet(source)
    if missing := [name for name in ENTRY_MULTIPLIER_COLUMNS if name not in frame.columns]:
        raise ValueError(f"入场权重乘数表缺少列: {missing}（需要 symbol / signal_time / side / meta_mult）")
    out = frame.select(
        pl.col("symbol").cast(pl.String),
        pl.col("signal_time").cast(cta.TS),
        pl.col("side").cast(pl.String),
        pl.col("meta_mult").cast(pl.Float64),
    )
    cta.entry_multiplier_map(out)  # 键唯一、取值范围与方向的校验都在这里
    return out


def stage2_enabled(params: CtaParams, entry_multipliers: pl.DataFrame | None = None) -> bool:
    """是否启用了任何 Stage 2 规则（都没有启用时汇总与报告与 Stage 1 完全相同）。"""
    rules, sizing = params.rules, params.sizing
    return bool(
        entry_multipliers is not None
        or sizing.vol_target_ann is not None
        or rules.cooldown_bars > 0
        or rules.require_delta_confirm
        or rules.min_er_20 is not None
        or rules.max_extension_atr is not None
        or rules.partial_tp_r is not None
        or (rules.funding_crowd_guard and rules.crowd_multiplier == 0.0)
    )


# --------------------------------------------------------------------------------------
# 逐项分析
# --------------------------------------------------------------------------------------
def closed_trades(trades: pl.DataFrame) -> pl.DataFrame:
    """已平仓的交易（窗口末仍未平仓的除外）。"""
    return trades.filter(~pl.col("is_open")) if trades.height else trades


def _finite(value: Any) -> float | None:
    """标量 → 有限浮点数；None / NaN / Inf 一律归为 None。"""
    return float(value) if value is not None and math.isfinite(value) else None


def _mean(series: pl.Series) -> float | None:
    return _finite(series.mean()) if series.len() else None


def _median(series: pl.Series) -> float | None:
    return _finite(series.median()) if series.len() else None


def trade_statistics(
    trades: pl.DataFrame, ledger: pl.DataFrame, *, n_months: int, n_days: int, initial_equity: float,
    max_alloc_gross_leverage: float, n_expired_opens: int = 0,
) -> dict[str, Any]:
    """交易统计（docs/PHASE4_CTA_SPEC.md 4.2）：笔数、换手、胜率、盈亏比、持仓时长、出场方式占比与敞口概况。"""
    closed = closed_trades(trades)
    n = closed.height
    net = closed["net_pnl"] if n else pl.Series("net_pnl", [], dtype=pl.Float64)
    wins = int((net > 0).sum())
    avg_win = _mean(net.filter(net > 0))
    avg_loss = _mean(net.filter(net <= 0))
    hours = closed["holding_hours"] if n else pl.Series("holding_hours", [], dtype=pl.Float64)

    def count(reason: str) -> int:
        return int((closed["exit_reason"] == reason).sum()) if n else 0

    ratio = float("nan")
    if ledger.height:  # 成交名义 / 成交前一小时权益，开 + 平算一个来回
        ratio = float((ledger["traded_notional"] / ledger["equity"].shift(1).fill_null(initial_equity)).sum() / 2.0)
    n_pos = (ledger["n_long"] + ledger["n_short"]) if ledger.height else pl.Series("n", [], dtype=pl.UInt32)
    return {
        "n_trades": n,
        "n_open_end": int(trades["is_open"].sum()) if trades.height else 0,
        "win_rate": wins / n if n else None,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": avg_win / abs(avg_loss) if avg_win is not None and avg_loss else None,
        "expectancy": _mean(net),
        "avg_holding_hours": _mean(hours),
        "median_holding_hours": _median(hours),
        "max_holding_hours": _finite(hours.max()) if n else None,
        "n_exit_stop": count(cta.EXIT_STOP),
        "n_exit_decay": count(cta.EXIT_DECAY),
        "n_exit_stale": count(cta.EXIT_STALE),
        "exit_share_stop": count(cta.EXIT_STOP) / n if n else None,
        "exit_share_decay": count(cta.EXIT_DECAY) / n if n else None,
        "exit_share_stale": count(cta.EXIT_STALE) / n if n else None,
        "one_way_notional_multiple": ratio,
        "monthly_one_way_turnover": ratio / n_months if n_months else None,
        "daily_one_way_turnover": ratio / n_days if n_days else None,
        "avg_weight": _mean(closed["weight"]) if n else None,
        "n_crowd_halved": int((closed["crowd_mult"] < 1.0).sum()) if n else 0,
        "n_expired_opens": n_expired_opens,
        "max_alloc_gross_leverage": max_alloc_gross_leverage,
        "max_mtm_gross_leverage": _finite(ledger["gross_leverage"].max()) if ledger.height else None,
        "avg_gross_leverage": _mean(ledger["gross_leverage"]) if ledger.height else None,
        "avg_n_positions": _mean(n_pos.cast(pl.Float64)) if ledger.height else None,
        "time_in_market": float((n_pos > 0).mean()) if ledger.height else None,
        "sum_price_pnl": float(closed["price_pnl"].sum()) if n else 0.0,
        "sum_fees": float(closed["fee_open"].sum() + closed["fee_exit"].sum()) if n else 0.0,
        "sum_funding_pnl": float(closed["funding_pnl"].sum()) if n else 0.0,
        "sum_net_pnl": float(net.sum()) if n else 0.0,
        "open_net_pnl_end": float(trades.filter(pl.col("is_open"))["net_pnl"].sum()) if trades.height and trades["is_open"].any() else 0.0,
    }


def leg_breakdown(trades: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """多空分腿拆解（docs/PHASE4_CTA_SPEC.md 4.3）：各腿的累计价格 PnL、资金费率收支（+ 为收入）、费用、净损益与胜率。"""
    closed = closed_trades(trades)
    out: dict[str, dict[str, Any]] = {}
    for side in (cta.LONG, cta.SHORT):
        part = closed.filter(pl.col("side") == side) if closed.height else closed
        n = part.height
        net = part["net_pnl"] if n else pl.Series("net_pnl", [], dtype=pl.Float64)
        out[side] = {
            "n_trades": n,
            "n_open_end": int((trades["is_open"] & (trades["side"] == side)).sum()) if trades.height else 0,
            "sum_price_pnl": float(part["price_pnl"].sum()) if n else 0.0,
            "sum_funding_pnl": float(part["funding_pnl"].sum()) if n else 0.0,
            "sum_fees": float(part["fee_open"].sum() + part["fee_exit"].sum()) if n else 0.0,
            "sum_net_pnl": float(net.sum()) if n else 0.0,
            "win_rate": float((net > 0).mean()) if n else None,
            "avg_holding_hours": _mean(part["holding_hours"]) if n else None,
            "avg_weight": _mean(part["weight"]) if n else None,
            "n_exit_stop": int((part["exit_reason"] == cta.EXIT_STOP).sum()) if n else 0,
            "n_exit_decay": int((part["exit_reason"] == cta.EXIT_DECAY).sum()) if n else 0,
            "n_exit_stale": int((part["exit_reason"] == cta.EXIT_STALE).sum()) if n else 0,
        }
    return out


def _period_label(first: date, last: date) -> str:
    """区间标签：完整自然年 → ``2024``；否则 ``2023-12``、``2026-01~11`` 或跨年 ``2024-03~2025-02``。"""
    if first == date(first.year, 1, 1) and last == date(first.year, 12, 31):
        return str(first.year)
    head, tail = f"{first.year}-{first.month:02d}", f"{last.year}-{last.month:02d}"
    if head == tail:
        return head
    return f"{head}~{last.month:02d}" if first.year == last.year else f"{head}~{tail}"


def yearly_multiples(dates: pl.Series, daily: np.ndarray, *, initial_equity: float) -> list[dict[str, Any]]:
    """按 UTC 自然年的净值倍数（期末权益 / 期初权益，首年期初取初始权益）。"""
    frame = pl.DataFrame({"date": dates, "equity": np.asarray(daily, dtype=float)})
    if frame.height == 0:
        return []
    rows: list[dict[str, Any]] = []
    start_equity = float(initial_equity)
    for (year,), part in frame.with_columns(_year=pl.col("date").dt.year()).group_by("_year", maintain_order=True):
        first, last = part["date"][0], part["date"][-1]
        end_equity = float(part["equity"][-1])
        rows.append(
            {
                "period": _period_label(first, last),
                "year": int(year),
                "n_days": int(part.height),
                "nav": end_equity / start_equity,
                "start_date": first.isoformat(),
                "end_date": last.isoformat(),
            }
        )
        start_equity = end_equity
    return rows


def symbol_contributions(trades: pl.DataFrame, *, top: int = TOP_SYMBOLS) -> list[dict[str, Any]]:
    """逐币贡献（docs/PHASE4_CTA_SPEC.md 4.5）：交易最频繁的前 ``top`` 个合约各自的交易次数与累计损益。"""
    closed = closed_trades(trades)
    if closed.height == 0:
        return []
    frame = closed.group_by("symbol").agg(
        n_trades=pl.len(),
        n_long=(pl.col("side") == cta.LONG).sum(),
        n_short=(pl.col("side") == cta.SHORT).sum(),
        n_exit_stop=(pl.col("exit_reason") == cta.EXIT_STOP).sum(),
        n_exit_decay=(pl.col("exit_reason") == cta.EXIT_DECAY).sum(),
        sum_price_pnl=pl.col("price_pnl").sum(),
        sum_funding_pnl=pl.col("funding_pnl").sum(),
        sum_fees=pl.col("fee_open").sum() + pl.col("fee_exit").sum(),
        sum_net_pnl=pl.col("net_pnl").sum(),
        win_rate=(pl.col("net_pnl") > 0).mean(),
        avg_holding_hours=pl.col("holding_hours").mean(),
        avg_weight=pl.col("weight").mean(),
    )
    return (
        frame.sort(["n_trades", "symbol"], descending=[True, False])
        .head(top)
        .with_columns(pl.col("n_trades").cast(pl.Int64), pl.col("n_long").cast(pl.Int64), pl.col("n_short").cast(pl.Int64),
                      pl.col("n_exit_stop").cast(pl.Int64), pl.col("n_exit_decay").cast(pl.Int64))
        .to_dicts()
    )


def pool_history(pools: pl.DataFrame) -> list[dict[str, Any]]:
    """逐月币池成员（按 ADV 降序），写进汇总备查；``in_judge_mask`` 标出裁判层“先排名后筛选”掩码是否也选中了它。"""
    out: list[dict[str, Any]] = []
    if pools.height == 0:
        return out
    for (stamp,), part in pools.sort(["month_start", "pool_rank"]).group_by("month_start", maintain_order=True):
        out.append(
            {
                "month_start": stamp.isoformat(),
                "symbols": part["symbol"].to_list(),
                "adv_usd": [float(v) for v in part["adv_usd"]],
                "in_judge_mask": [bool(v) for v in part["in_judge_mask"]],
            }
        )
    return out


# --------------------------------------------------------------------------------------
# Stage 2：规则与诊断（只在确有启用时才进入汇总）
# --------------------------------------------------------------------------------------
def stage2_summary(
    params: CtaParams, result: cta.EngineResult, trades: pl.DataFrame, multipliers: pl.DataFrame | None
) -> dict[str, Any]:
    """Stage 2 规则与诊断（基准成本档）：波动率目标缩放的触发情况、各道入场过滤的拦截数、分批止盈与外部乘数的使用情况。"""
    rules, sizing = params.rules, params.sizing
    history = result.vol_history
    closed = trades.filter(~pl.col("is_open")) if trades.height else trades
    opened = trades.filter(pl.col("is_open")) if trades.height else trades
    out: dict[str, Any] = {
        "rules": {
            "vol_target_ann": sizing.vol_target_ann, "vol_lookback_days": sizing.vol_lookback_days,
            "vol_min_days": sizing.vol_min_days, "vol_scale_min": sizing.vol_scale_min, "vol_scale_max": sizing.vol_scale_max,
            "cooldown_bars": rules.cooldown_bars, "require_delta_confirm": rules.require_delta_confirm, "min_er_20": rules.min_er_20,
            "max_extension_atr": rules.max_extension_atr,
            "crowd_multiplier": rules.crowd_multiplier if rules.funding_crowd_guard else None,
            "partial_tp_r": rules.partial_tp_r, "partial_tp_frac": rules.partial_tp_frac, "move_stop_to_be": rules.move_stop_to_be,
        },
        "vol_target": None,
        "entry_multipliers": None,
        "entries": dict(result.entry_counts or {}),
        "partial_tp": None,
    }
    if sizing.vol_target_ann is not None:
        scales = history["scale"].to_numpy()
        warmed = history.filter(pl.col("n_days") >= sizing.vol_min_days)
        at_entry = (  # 每笔开仓在它的决策时点上实际用到的 s_vol
            trades.select("signal_time").join(history.rename({"timestamp": "signal_time"}), on="signal_time", how="inner")["scale"]
            if trades.height and history.height
            else pl.Series("scale", [], dtype=pl.Float64)
        )
        out["vol_target"] = {
            "n_decisions": int(history.height),
            "n_decisions_warmup": int((history["n_days"] < sizing.vol_min_days).sum()),
            "n_decisions_scaled_down": int((scales < 1.0).sum()),
            "avg_scale": _mean(pl.Series(scales)),
            "min_scale": _finite(scales.min()) if scales.size else None,
            "avg_realized_vol_ann": _mean(warmed["vol_ann"]),
            "n_entries": int(at_entry.len()),
            "avg_entry_scale": _mean(at_entry),
            "min_entry_scale": _finite(at_entry.min()) if at_entry.len() else None,
        }
    if multipliers is not None:
        values = multipliers["meta_mult"]
        out["entry_multipliers"] = {
            "n_rows": int(values.len()),
            "n_zero": int((values <= 0.0).sum()),
            "n_partial": int(((values > 0.0) & (values < 1.0)).sum()),
            "n_full": int((values >= 1.0).sum()),
            "mean_positive": _mean(values.filter(values > 0.0)),
        }
    if rules.partial_tp_r is not None:
        n_hit = int(closed["partial_tp_hit"].sum()) if closed.height else 0
        out["partial_tp"] = {
            "n_hit_closed": n_hit,
            "n_hit_open": int(opened["partial_tp_hit"].sum()) if opened.height else 0,
            "share_closed": n_hit / closed.height if closed.height else None,
        }
    return out


# --------------------------------------------------------------------------------------
# 运行
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _LevelResult:
    cost: float
    result: cta.EngineResult
    metrics: dict[str, Any]
    btc: dict[str, Any]
    btc_metrics: dict[str, Any]


def _evaluate_levels(
    bars: cta.HourlyBars, btc_bars: cta.HourlyBars, signals: pl.DataFrame, members: dict[datetime, list[str]],
    btc_ret: pl.DataFrame, params: CtaParams, entry_multipliers: dict[tuple[str, int, str], float] | None = None
) -> dict[float, _LevelResult]:
    """四档成本各跑一遍完整账本（费用会影响权益，进而影响之后的定仓，所以每档独立推进而不是线性折算）。"""
    timestamps = bars.timestamps
    out: dict[float, _LevelResult] = {}
    for cost in params.cost.all_levels:
        result = cta.run_engine(
            bars, signals, members, params.rules, params.sizing, params.engine, cost,
            bar_hours=params.signals.bar_hours, entry_score=params.signals.entry_score, exit_score=params.signals.exit_score,
            entry_multipliers=entry_multipliers,
        )
        btc = cta.run_buy_and_hold(btc_bars, cost, initial_equity=params.engine.initial_equity)
        btc_dates, btc_daily = cta.daily_equity(timestamps, btc["equity"])
        out[cost] = _LevelResult(
            cost=cost,
            result=result,
            metrics=cta.evaluate(result, btc_ret, periods_per_year=params.engine.periods_per_year),
            btc=btc,
            btc_metrics=cta.performance(
                btc_dates, btc_daily, initial_equity=params.engine.initial_equity, periods_per_year=params.engine.periods_per_year
            ),
        )
    return out


def build_summary(
    params: CtaParams, pools: pl.DataFrame, levels: dict[float, _LevelResult], data_info: dict[str, Any], elapsed_sec: float,
    entry_multipliers: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """一次运行的汇总字典（``summary.json`` 的内容；报告与对比脚本都从它取数）。

    ``entry_multipliers`` 是外部入场权重乘数表；任何 Stage 2 规则启用时汇总多一个顶层键 ``stage2``，否则键集与 Stage 1 相同。
    """
    base = levels[params.cost.fee_one_way]
    trades = base.result.trades
    ledger = base.result.ledger
    n_days = int(base.metrics["n_days"])
    metrics = base.metrics
    stats = trade_statistics(
        trades, ledger, n_months=params.n_months, n_days=n_days, initial_equity=params.engine.initial_equity,
        max_alloc_gross_leverage=base.result.max_alloc_gross_leverage, n_expired_opens=base.result.n_expired_opens,
    )
    dates, daily = cta.daily_equity(base.result.timestamps, base.result.equity)
    sharpe, drawdown = metrics["sharpe"], metrics["max_drawdown"]
    acceptance = {
        "sharpe_ge_1.5": bool(sharpe is not None and sharpe >= SHARPE_FLOOR),
        "max_drawdown_within_20pct": bool(drawdown is not None and drawdown >= MAX_DRAWDOWN_FLOOR),
        "stage2_reference_sharpe_ge_1.0": bool(sharpe is not None and sharpe >= STAGE2_SHARPE_FLOOR),
    }
    acceptance["passed"] = acceptance["sharpe_ge_1.5"] and acceptance["max_drawdown_within_20pct"]
    summary = {
        "run_id": params.run_id,
        "run_name": params.run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "smoke": bool(data_info["smoke"]),
        "data": data_info,
        "window": {
            "panel_start": params.panel_start.isoformat(),
            "panel_end": params.panel_end.isoformat(),
            "oos_start": params.oos_start.isoformat(),
            "oos_end": params.oos_end.isoformat(),
            "n_hours": int(base.result.timestamps.len()),
            "n_days": n_days,
            "n_months": params.n_months,
            "n_pool_symbols": int(pools["symbol"].n_unique()) if pools.height else 0,
            "n_pool_rows_outside_judge_mask": int((~pools["in_judge_mask"]).sum()) if pools.height else 0,
            "n_months_pool_differs_from_judge_mask": int(
                pools.filter(~pl.col("in_judge_mask"))["month_start"].n_unique()
            ) if pools.height else 0,
        },
        "config_line": config_line(params),
        "cost": {
            "fee_one_way": params.cost.fee_one_way,
            "stress_levels": list(params.cost.stress_levels),
            "all_levels": list(params.cost.all_levels),
        },
        "metrics": {key: metrics.get(key) for key in PERFORMANCE_KEYS},
        "stress": [
            {"cost_one_way": level.cost, **{key: level.metrics.get(key) for key in PERFORMANCE_KEYS}, "n_trades": level.result.trades.filter(~pl.col("is_open")).height}
            for level in (levels[c] for c in sorted(levels))
        ],
        "trades": {key: stats.get(key) for key in TRADE_KEYS},
        "legs": leg_breakdown(trades),
        "yearly": yearly_multiples(dates, daily, initial_equity=params.engine.initial_equity),
        "symbols": symbol_contributions(trades),
        "pools": pool_history(pools),
        "btc_buy_and_hold": {
            "stress": [
                {
                    "cost_one_way": level.cost,
                    **{key: level.btc_metrics.get(key) for key in PERFORMANCE_KEYS},
                    "sum_funding_pnl": level.btc["sum_funding_pnl"],
                    "sum_fees": level.btc["sum_fees"],
                }
                for level in (levels[c] for c in sorted(levels))
            ],
            # 分年度倍数只在基准成本档上报（其余档只差首尾两次费用）
            "yearly": yearly_multiples(
                dates,
                cta.daily_equity(base.result.timestamps, base.btc["equity"])[1],
                initial_equity=params.engine.initial_equity,
            ),
        },
        "acceptance": acceptance,
        "gates": {"gate_3": acceptance["passed"]},
        "elapsed_sec": elapsed_sec,
    }
    if stage2_enabled(params, entry_multipliers):
        summary["stage2"] = stage2_summary(params, base.result, trades, entry_multipliers)
    return summary


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if obj is None:
        return None
    return str(obj)


def _yamlable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _yamlable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yamlable(v) for v in obj]
    if isinstance(obj, (frozenset, set)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _write_summary_files(folder: Path, params: CtaParams, summary: dict[str, Any], cfg: dict[str, Any]) -> None:
    """写运行汇总的三个文件（入库的 ``reports/cta/<run_id>/`` 与本地产物目录共用同一份）。"""
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数",
        "config": _yamlable(cfg),
        "resolved": _yamlable(asdict(params)),
        "acceptance": summary["acceptance"],
    }
    (folder / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (folder / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(summary, params), encoding="utf-8")


def save_outputs(params: CtaParams, summary: dict[str, Any], cfg: dict[str, Any], levels: dict[float, _LevelResult],
                 pools: pl.DataFrame, signals: pl.DataFrame) -> Path:
    """把汇总与全部明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    base = levels[params.cost.fee_one_way]
    out_dir = params.output_dir / params.run_id
    _write_summary_files(out_dir, params, summary, cfg)
    base.result.ledger.write_csv(out_dir / "hourly_ledger.csv")
    timestamps = base.result.timestamps
    base_dates, _ = cta.daily_equity(timestamps, base.result.equity)
    nav = pl.DataFrame({"date": base_dates})
    for cost in sorted(levels):
        level = levels[cost]
        tag = f"{cost:.4f}"
        nav = nav.with_columns(
            pl.Series(f"cta_{tag}", cta.daily_equity(timestamps, level.result.equity)[1]),
            pl.Series(f"btc_{tag}", cta.daily_equity(timestamps, level.btc["equity"])[1]),
        )
    nav.write_csv(out_dir / "daily_nav.csv")
    base.result.trades.write_csv(out_dir / "trades.csv")
    base.result.stops.write_csv(out_dir / "stop_history.csv")
    if base.result.vol_history.height:  # 启用波动率目标缩放：另存逐决策点的 s_vol(t)
        base.result.vol_history.write_csv(out_dir / VOL_HISTORY_FILE)
    pools.write_csv(out_dir / "monthly_pools.csv")
    members = sorted(set(pools["symbol"].to_list())) if pools.height else []
    (
        signals.filter(
            pl.col("symbol").is_in(members)
            & (pl.col("bar_time") >= params.oos_start - timedelta(days=60))
            & (pl.col("close_time") <= params.oos_end + timedelta(hours=1))
        ).write_parquet(out_dir / "signals_4h.parquet")
    )
    return out_dir


def save_report(params: CtaParams, summary: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """把运行汇总写入 ``<reports_dir>/<run_id>/``（随代码入库；缺省 ``reports/cta/<run_id>/``），返回该目录。"""
    folder = params.reports_dir / params.run_id
    _write_summary_files(folder, params, summary, cfg)
    return folder


def run_phase4_cta(
    cfg: dict[str, Any],
    *,
    panel: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    run_id: str | None = None,
    console: Console | None = None,
    entry_multipliers: str | Path | pl.DataFrame | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/cta/*.yaml`` 读出的配置。
        panel: 直接给入面板（测试用）；缺省从 ``data.panel_dir`` 读取 ``[data.start, data.end]``。
        smoke: 冒烟模式——用合成面板跑通全流程，样本外窗口取面板预热之后的区间。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入
            ``reports/cta/<run_id>/``（随代码入库），冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        console: rich 输出对象；缺省新建。
        entry_multipliers: 外部入场权重乘数表 ``(symbol, signal_time, side, meta_mult)``（Parquet 路径或现成的表，
            :func:`load_entry_multipliers`）；给出后每个候选开仓都查表，未查到或乘数 ≤ 0 的不开仓。
        write_report: 是否把运行汇总写入 ``reports/``（命令行 ``--no-reports`` 关闭；仅用于导出 AI 训练候选池）。
    """
    con = console or make_console()
    started = time.perf_counter()
    params = load_cta_params(cfg, run_id=run_id)
    multipliers = None if entry_multipliers is None else load_entry_multipliers(entry_multipliers)
    multiplier_map = None if multipliers is None else cta.entry_multiplier_map(multipliers)
    passed = panel is not None
    if smoke:
        if panel is None:
            panel = make_synthetic_panel(n_symbols=SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
        first, last = panel["timestamp"].min(), panel["timestamp"].max()
        params = replace(
            params, panel_start=first, panel_end=last,
            oos_start=first + timedelta(days=params.smoke_warmup_days), oos_end=last,
        )
    elif panel is None:
        con.print("[1/5] 读取面板 ...")
        panel = read_panel(params.panel_dir, start=params.panel_start, end=params.panel_end)
    first, last = panel["timestamp"].min(), panel["timestamp"].max()
    if not (first <= params.oos_start and last >= params.oos_end):
        raise RuntimeError(
            f"面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
            f" {params.oos_start:%Y-%m-%d %H:%M} ~ {params.oos_end:%Y-%m-%d %H:%M}（data.start / data.end / data.oos_*）"
        )
    data_info = {
        "smoke": smoke,
        "source": "synthetic" if smoke else ("调用方传入的内存面板" if passed else str(params.panel_dir)),
        "n_rows": int(panel.height),
        "n_symbols": int(panel["symbol"].n_unique()),
        "start": first.isoformat(),
        "end": last.isoformat(),
    }
    con.print(
        f"[1/5] 面板就绪：{data_info['n_rows']:,} 行，{data_info['n_symbols']} 个合约，"
        f"{first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC" + ("（合成面板）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    if multipliers is not None:
        con.print(f"[yellow]外部入场权重乘数：{multipliers.height:,} 行；未查到或乘数 ≤ 0 的候选开仓一律跳过。[/yellow]")
    con.print(f"[2/5] 月度 Top {params.universe.top_n} 币池（{params.n_months} 次月初刷新）...")
    pools = monthly_pools(panel, params.oos_start, params.oos_end, params.universe)
    members = pool_members(pools)
    sizes = pl.Series([len(group) for group in members.values()], dtype=pl.Int32) if members else pl.Series([], dtype=pl.Int32)
    outside = int((~pools["in_judge_mask"]).sum()) if pools.height else 0
    con.print(
        f"      币池成员数 最少 {sizes.min()} / 中位数 {sizes.median()} / 最多 {sizes.max()}，"
        f"窗口内共出现 {pools['symbol'].n_unique() if pools.height else 0} 个合约；"
        f"与裁判层“先排名后筛选”掩码不一致的成员行 {outside} 条（带 * 标记）"
    )
    con.print(f"[3/5] {params.signals.bar_hours}H 信号（ATR、TSMOM、Donchian、funding_last）...")
    signals = compute_signals(panel, params.signals)
    symbols = sorted({*({s for group in members.values() for s in group}), params.engine.btc_symbol})
    bars = cta.build_hourly_bars(panel, symbols, params.oos_start, params.oos_end)
    btc_bars = cta.build_hourly_bars(panel, [params.engine.btc_symbol], params.oos_start, params.oos_end)
    btc_ret = cta.btc_daily_returns(panel, params.engine.btc_symbol, params.oos_start, params.oos_end)
    con.print(f"[4/5] 逐小时账本 × {len(params.cost.all_levels)} 档成本（{params.oos_start:%Y-%m-%d} ~ {params.oos_end:%Y-%m-%d}）...")
    levels = _evaluate_levels(bars, btc_bars, signals, members, btc_ret, params, multiplier_map)
    con.print("[5/5] 汇总完成")
    summary = build_summary(params, pools, levels, data_info, time.perf_counter() - started, multipliers)
    con.print(f"总用时 {summary['elapsed_sec']:.1f}s")
    for item in render_summary(summary, params):
        con.print(item)
    if save:
        out_dir = save_outputs(params, summary, cfg, levels, pools, signals)
        report_dir = None if smoke or not write_report else save_report(params, summary, cfg)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        # 两处都写完之后再记录路径，保证入库的 summary.json 与 outputs/ 里的逐字节相同
        summary["output_dir"] = str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = str(report_dir)
    return summary


# --------------------------------------------------------------------------------------
# 终端汇总与 Markdown 报告（同一份数据，两种渲染）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Section:
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""
    subtables: tuple[Section, ...] = ()  # 同一小节内的附加表（Markdown 里是三级标题，不新增小节）


def make_console() -> Console:
    """终端汇总用的输出对象：输出被重定向时按 220 列排版；终端编码不了的字符用 ``?`` 代替而不是抛异常。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    console = Console()
    if not console.is_terminal:
        console.width = 220
    return console


def _fmt(value: Any, digits: int = 4, *, pct: bool = False, dash: str = "-") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return dash
    return f"{value:.{digits}%}" if pct else f"{value:.{digits}f}"


def _mult(value: Any, digits: int = 2) -> str:
    """倍数：``197.40x``。"""
    text = _fmt(value, digits)
    return f"{text}x" if text != "-" else text


def _pass(flag: bool) -> str:
    return "通过" if flag else "未通过"


def _cost_tag(cost: float) -> str:
    return f"{cost:.4%}"


def _md_table(header: tuple[str, ...] | list[str], rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def markdown_report(header: list[str], sections: tuple[Section, ...]) -> str:
    parts = list(header)
    for section in sections:
        parts += ["", f"## {section.title}", ""]
        if section.note:
            parts += [section.note, ""]
        parts.append(_md_table(section.header, section.rows))
        for sub in section.subtables:
            if not sub.rows:
                continue
            parts += ["", f"### {sub.title}", ""]
            if sub.note:
                parts += [sub.note, ""]
            parts.append(_md_table(sub.header, sub.rows))
    parts.append("")
    return "\n".join(parts)


def _rich_table(section: Section) -> Table:
    table = Table(title=section.title, box=None)
    for name in section.header:
        table.add_column(name, justify="right")
    if section.note:
        table.caption = section.note
    for row in section.rows:
        table.add_row(*row)
    return table


def report_sections(summary: dict[str, Any], params: CtaParams) -> tuple[Section, ...]:
    """运行汇总的各小节（终端表格与 Markdown 报告共用）。"""
    m, t = summary["metrics"], summary["trades"]
    fee = summary["cost"]["fee_one_way"]
    window = summary["window"]

    def metric_row(cost: float, row: dict[str, Any], extra: tuple[str, ...] = ()) -> tuple[str, ...]:
        return (
            _cost_tag(cost), _fmt(row["total_return"], 2, pct=True), _fmt(row["ann_return"], 2, pct=True),
            _fmt(row["ann_vol"], 2, pct=True), _fmt(row["sharpe"], 2), _fmt(row["max_drawdown"], 2, pct=True),
            _fmt(row["calmar"], 2), *extra,
        )

    performance = Section(
        f"样本外表现（单边成本 {_cost_tag(fee)} + 真实资金费率）",
        ("总收益", "年化", "年化波动", "夏普", "索提诺", "最大回撤", "小时级最大回撤", "Calmar", "日胜率", "realized BTC beta",
         "BTC 日收益相关系数", "交易日数"),
        (
            (
                _fmt(m["total_return"], 2, pct=True), _fmt(m["ann_return"], 2, pct=True), _fmt(m["ann_vol"], 2, pct=True),
                _fmt(m["sharpe"], 2), _fmt(m["sortino"], 2), _fmt(m["max_drawdown"], 2, pct=True),
                _fmt(m["max_drawdown_hourly"], 2, pct=True), _fmt(m["calmar"], 2), _fmt(m["win_rate"], 1, pct=True),
                _fmt(m["realized_btc_beta"], 3), _fmt(m["btc_daily_return_correlation"], 3), str(m["n_days"]),
            ),
        ),
        note="绩效指标在日权益序列（UTC 每日 23:00）上计算，每年按 365 天年化；小时级最大回撤另按逐小时权益计算（含初始权益点）。",
    )
    stress = Section(
        "成本压力测试（各档单边成本均已扣除真实资金费率）",
        ("单边成本", "总收益", "年化", "年化波动", "夏普", "最大回撤", "Calmar", "已平仓交易数"),
        tuple(
            (*metric_row(row["cost_one_way"], row), str(row["n_trades"]))
            for row in summary["stress"]
        ),
        note="每一档都独立重跑完整账本（费用影响权益，进而影响之后的定仓），不是在基准账本上线性折算。",
    )
    legs = summary["legs"]
    trade_section = Section(
        "交易统计（基准成本档）",
        ("已平仓笔数", "期末未平仓", "胜率", "盈亏比", "平均单笔净损益", "平均盈利", "平均亏损", "平均持仓小时", "中位持仓小时",
         "最长持仓小时", "止损出场", "趋势衰减出场", "缺线强平", "单边成交额倍数", "月均单边换手", "日均单边换手"),
        (
            (
                str(t["n_trades"]), str(t["n_open_end"]), _fmt(t["win_rate"], 2, pct=True), _fmt(t["profit_factor"], 2),
                _fmt(t["expectancy"], 5), _fmt(t["avg_win"], 5), _fmt(t["avg_loss"], 5), _fmt(t["avg_holding_hours"], 1),
                _fmt(t["median_holding_hours"], 1), _fmt(t["max_holding_hours"], 1),
                f"{t['n_exit_stop']}（{_fmt(t['exit_share_stop'], 1, pct=True)}）",
                f"{t['n_exit_decay']}（{_fmt(t['exit_share_decay'], 1, pct=True)}）",
                f"{t['n_exit_stale']}（{_fmt(t['exit_share_stale'], 1, pct=True)}）",
                _mult(t["one_way_notional_multiple"]), _fmt(t["monthly_one_way_turnover"], 2, pct=True),
                _fmt(t["daily_one_way_turnover"], 2, pct=True),
            ),
        ),
        note=(
            "只计已平仓交易；单笔净损益 = 价格损益 − 开平仓费用 + 资金费率收支，单位为初始净值。胜率按净损益 > 0 计，"
            "盈亏比 = 平均盈利 / |平均亏损|。单边成交额倍数 = Σ(成交名义 / 成交前权益) / 2（开 + 平算一个来回）。"
        ),
        subtables=(
            Section(
                "敞口与损益来源（基准成本档）",
                ("平均单币权重", "平均持币数", "持仓时间占比", "分配杠杆最大", "盯市杠杆最大", "平均盯市杠杆", "作废的开仓指令",
                 "防拥挤减半笔数", "累计价格 PnL", "累计资金费率收支", "累计费用", "已平仓累计净损益", "期末持仓净敞口"),
                (
                    (
                        _fmt(t["avg_weight"], 2, pct=True), _fmt(t["avg_n_positions"], 2), _fmt(t["time_in_market"], 1, pct=True),
                        _fmt(t["max_alloc_gross_leverage"], 4), _fmt(t["max_mtm_gross_leverage"], 4), _fmt(t["avg_gross_leverage"], 4),
                        str(t["n_expired_opens"]), str(t["n_crowd_halved"]),
                        _fmt(t["sum_price_pnl"], 2, pct=True), _fmt(t["sum_funding_pnl"], 2, pct=True), _fmt(t["sum_fees"], 2, pct=True),
                        _fmt(t["sum_net_pnl"], 2, pct=True), _fmt(t["open_net_pnl_end"], 2, pct=True),
                    ),
                ),
                note=(
                    "分配杠杆最大 = 决策时点“已有持仓 + 本批新开仓”的名义杠杆最大值（受 max_gross_leverage 约束）；"
                    "盯市杠杆不随行情再平衡，会漂移。累计各项只含已平仓交易；期末持仓净敞口 = 窗口结束时未平仓仓位的"
                    "浮动损益 + 资金费 − 开仓费。全期净损益 = 已平仓累计净损益 + 期末持仓净敞口。"
                ),
            ),
            Section(
                "多空分腿（基准成本档）",
                ("腿", "已平仓笔数", "期末未平仓", "累计价格 PnL", "累计资金费率收支", "累计费用", "累计净损益", "胜率", "平均持仓小时",
                 "平均权重", "止损 / 衰减 / 缺线"),
                tuple(
                    (
                        label, str(legs[side]["n_trades"]), str(legs[side]["n_open_end"]),
                        _fmt(legs[side]["sum_price_pnl"], 2, pct=True), _fmt(legs[side]["sum_funding_pnl"], 2, pct=True),
                        _fmt(legs[side]["sum_fees"], 2, pct=True), _fmt(legs[side]["sum_net_pnl"], 2, pct=True),
                        _fmt(legs[side]["win_rate"], 2, pct=True), _fmt(legs[side]["avg_holding_hours"], 1),
                        _fmt(legs[side]["avg_weight"], 2, pct=True),
                        f"{legs[side]['n_exit_stop']} / {legs[side]['n_exit_decay']} / {legs[side]['n_exit_stale']}",
                    )
                    for side, label in ((cta.LONG, "多头"), (cta.SHORT, "空头"))
                ),
                note="资金费率收支与净损益均为初始净值单位，+ 为收入、- 为付息（或亏损）；累计费用为开平仓手续费与滑点。",
            ),
        ),
    )
    total = 1.0 + (m["total_return"] or 0.0)
    yearly = Section(
        "分年度净值倍数（基准成本档）",
        ("区间", "天数", "净值倍数", "起始日", "截止日"),
        (
            *(
                (row["period"], str(row["n_days"]), f"{row['nav']:.4f}x", row["start_date"], row["end_date"])
                for row in summary["yearly"]
            ),
            ("全期", str(m["n_days"]), f"{total:.4f}x", summary["yearly"][0]["start_date"] if summary["yearly"] else "-",
             summary["yearly"][-1]["end_date"] if summary["yearly"] else "-"),
        ),
        note="倍数 = 区间末权益 / 区间首权益（首年年初取初始权益）；全期 = 各区间连乘。",
    )
    symbols = Section(
        f"逐币贡献（交易最频繁的前 {TOP_SYMBOLS} 个合约，基准成本档）",
        ("合约", "交易次数", "多 / 空", "累计价格 PnL", "累计资金费率收支", "累计费用", "累计净损益", "胜率", "平均持仓小时", "平均权重"),
        tuple(
            (
                row["symbol"], str(row["n_trades"]), f"{row['n_long']} / {row['n_short']}",
                _fmt(row["sum_price_pnl"], 2, pct=True), _fmt(row["sum_funding_pnl"], 2, pct=True),
                _fmt(row["sum_fees"], 2, pct=True), _fmt(row["sum_net_pnl"], 2, pct=True), _fmt(row["win_rate"], 2, pct=True),
                _fmt(row["avg_holding_hours"], 1), _fmt(row["avg_weight"], 2, pct=True),
            )
            for row in summary["symbols"]
        ),
        note="只计已平仓交易；单位为初始净值，+ 为收入。",
    )
    pools = Section(
        f"月度 Top {params.universe.top_n} 币池（按 ADV 降序；ADV 为月初前 30 天的日均成交额，单位亿美元）",
        ("月初", "成员", "ADV"),
        tuple(
            (
                row["month_start"][:7],
                ", ".join(
                    f"{symbol.split('/')[0]}{'' if flag else '*'}"
                    for symbol, flag in zip(row["symbols"], row["in_judge_mask"], strict=True)
                ),
                " / ".join(f"{v / 1e8:.1f}" for v in row["adv_usd"]),
            )
            for row in summary["pools"]
        ),
        note=(
            f"每月只按月初前 30 天历史上 ADV ≥ {params.universe.min_adv_usd / 1e8:.0f} 亿、上市满 30 天、缺线率达标筛选，"
            "在满足条件的合约里取前 N 名，不足时按实际数量取用；掉出币池的已持仓不强平，只是当月不能新开仓。"
            f"带 * 的成员有 {window['n_pool_rows_outside_judge_mask']} 条（{window['n_months_pool_differs_from_judge_mask']} 个月）："
            "裁判层掩码是先对全部合约排名再筛选，被剔除的高 ADV 合约（如上市不满 30 天的新合约）会占掉名次，这些成员在裁判层口径下进不了前 N。"
        ),
    )
    btc = summary["btc_buy_and_hold"]["stress"]
    btc_section = Section(
        "BTC 买入持有参照（1× BTC/USDT:USDT 永续，含真实资金费与首尾各一次成本）",
        ("单边成本", "总收益", "年化", "年化波动", "夏普", "最大回撤", "Calmar", "累计资金费率收支", "累计费用"),
        tuple(
            (
                _cost_tag(row["cost_one_way"]),
                *_fmt_list(row, ("total_return", 2, True), ("ann_return", 2, True), ("ann_vol", 2, True), ("sharpe", 2),
                           ("max_drawdown", 2, True), ("calmar", 2)),
                _fmt(row["sum_funding_pnl"], 2, pct=True), _fmt(row["sum_fees"], 2, pct=True),
            )
            for row in btc
        ),
        note="与 CTA 同一撮合与资金费口径：窗口内第一根有效 K 线开盘买入，逐结算小时入账资金费，期末按最后收盘价再计一次成本。",
    ) if btc else Section("BTC 买入持有参照", ("单边成本",), ())
    acceptance = summary["acceptance"]
    gates = Section(
        "阶段四验收门槛 Gate 3（基准成本档，docs/PHASE4_CTA_SPEC.md 第 0 节）",
        ("门槛", "结果", "备注"),
        (
            (
                f"3 年样本外净夏普 ≥ {SHARPE_FLOOR:g}", _pass(acceptance["sharpe_ge_1.5"]),
                f"净夏普 {_fmt(m['sharpe'], 2)}",
            ),
            (
                f"最大回撤 ≤ {abs(MAX_DRAWDOWN_FLOOR):.0%}", _pass(acceptance["max_drawdown_within_20pct"]),
                f"最大回撤 {_fmt(m['max_drawdown'], 2, pct=True)}",
            ),
            ("Gate 3（上两项同时满足）", _pass(acceptance["passed"]), ""),
            (
                f"（参考，不计入 Gate 3）净夏普 ≥ {STAGE2_SHARPE_FLOOR:g} 的 Stage 2 立项线",
                _pass(acceptance["stage2_reference_sharpe_ge_1.0"]), "规格书第 0 节注：达标且逻辑稳健即可立项进入 Stage 2",
            ),
        ),
    )
    sections = (performance, stress, trade_section, yearly, symbols, pools, btc_section, gates)
    if summary.get("stage2"):  # 只有启用了 Stage 2 规则才多出这一节（Stage 1 的报告不变）
        sections += (stage2_section(summary, params),)
    return sections


def stage2_items(params: CtaParams, has_multipliers: bool = False) -> list[str]:
    """启用了哪些 Stage 2 规则（报告抬头用）；一个都没有时为空。"""
    rules, sizing = params.rules, params.sizing
    items = []
    if sizing.vol_target_ann is not None:
        items.append(f"目标波动 {sizing.vol_target_ann:.0%}")
    if rules.cooldown_bars:
        items.append(f"止损后冷静期 {rules.cooldown_bars} 根 4H 柱")
    if rules.require_delta_confirm:
        items.append("主动买卖失衡确认")
    if rules.min_er_20 is not None:
        items.append(f"效率比下限 {rules.min_er_20:g}")
    if rules.max_extension_atr is not None:
        items.append(f"防追高 {rules.max_extension_atr:g}")
    if rules.funding_crowd_guard and rules.crowd_multiplier == 0.0:
        items.append("拥挤仓位直接跳过")
    if rules.partial_tp_r is not None:
        items.append(f"+{rules.partial_tp_r:g}R 分批止盈 {rules.partial_tp_frac:.0%}")
    if has_multipliers:
        items.append("外部入场权重乘数")
    return items


def stage2_section(summary: dict[str, Any], params: CtaParams) -> Section:
    s2 = summary["stage2"]
    rules, vol, mult, entries, tp = s2["rules"], s2["vol_target"], s2["entry_multipliers"], s2["entries"], s2["partial_tp"]
    rows: list[tuple[str, str]] = [
        (
            "波动率目标缩放",
            "关" if vol is None else (
                f"目标 {rules['vol_target_ann']:.0%} · 回看 {rules['vol_lookback_days']} 个完整日 · 不足 {rules['vol_min_days']} 日取 1"
                f" · 下限 {rules['vol_scale_min']:g}"
            ),
        )
    ]
    if vol is not None:
        rows += [
            ("s_vol：决策点数 / 预热期决策点 / 触发缩小的决策点", f"{vol['n_decisions']} / {vol['n_decisions_warmup']} / {vol['n_decisions_scaled_down']}"),
            ("s_vol：平均 / 最小", f"{_fmt(vol['avg_scale'], 4)} / {_fmt(vol['min_scale'], 4)}"),
            ("已实现年化波动（预热期之后的决策点）：平均", _fmt(vol["avg_realized_vol_ann"], 2, pct=True)),
            (
                "开仓时用到的 s_vol：笔数 / 平均 / 最小",
                f"{vol['n_entries']} / {_fmt(vol['avg_entry_scale'], 4)} / {_fmt(vol['min_entry_scale'], 4)}",
            ),
        ]
    crowd = rules["crowd_multiplier"]
    rows += [
        (
            "止损后冷静期",
            "关" if not rules["cooldown_bars"] else f"{rules['cooldown_bars']} 根 4H 柱（{rules['cooldown_bars'] * params.signals.bar_hours} 小时），同方向",
        ),
        ("主动买卖失衡确认 require_delta_confirm", "开" if rules["require_delta_confirm"] else "关"),
        ("效率比下限 min_er_20", "关" if rules["min_er_20"] is None else f"{rules['min_er_20']:g}"),
        ("防追高 max_extension_atr", "关" if rules["max_extension_atr"] is None else f"{rules['max_extension_atr']:g}"),
        ("拥挤仓位乘数 crowd_multiplier", "关" if crowd is None else f"×{crowd:g}" + ("（命中即跳过）" if crowd == 0 else "")),
        (
            "分批止盈",
            "关" if rules["partial_tp_r"] is None else f"+{rules['partial_tp_r']:g}R 平 {rules['partial_tp_frac']:.0%}"
            + (" · 推保本" if rules["move_stop_to_be"] else ""),
        ),
        ("候选开仓数（突破 + 动量同向，过滤之前）", str(entries.get("n_candidates", 0))),
        (
            "被拦截：冷静期 / 失衡确认 / 效率比 / 防追高 / 拥挤归零",
            " / ".join(str(entries.get(key, 0)) for key in (
                "n_blocked_cooldown", "n_blocked_delta", "n_blocked_er", "n_blocked_extension", "n_blocked_crowd_zero"
            )),
        ),
        (
            "外部入场权重乘数",
            "未提供" if mult is None else (
                f"{mult['n_rows']} 行：为 0 的 {mult['n_zero']} 行，部分缩放 {mult['n_partial']} 行，满仓 {mult['n_full']} 行"
            ),
        ),
        (
            "被拦截：乘数表查不到 / 乘数 ≤ 0",
            f"{entries.get('n_blocked_no_multiplier', 0)} / {entries.get('n_blocked_zero_multiplier', 0)}",
        ),
    ]
    if tp is not None:
        rows.append((
            "触发分批止盈的持仓：已平仓 / 期末未平仓（占已平仓笔数）",
            f"{tp['n_hit_closed']} / {tp['n_hit_open']}（{_fmt(tp['share_closed'], 1, pct=True)}）",
        ))
    return Section(
        "Stage 2 规则与诊断（基准成本档，docs/PHASE4_STAGE2_SPEC.md 第 1–2 节）",
        ("项目", "取值"),
        tuple(rows),
        note=(
            "s_vol(t) 只用严格早于决策时点所在 UTC 自然日的完整日收盘权益（最近 N 个日收益的样本标准差 × √365），"
            "只缩小本批新开仓的目标权重与有效杠杆上限，已有持仓不再平衡。过滤项缺值时一律不开仓；"
            "分批止盈先判止损（保守优先），同一根 K 线里两者都触及按止损处理。"
        ),
    )


def _fmt_list(row: dict[str, Any], *specs: tuple[Any, ...]) -> list[str]:
    """按 ``(键, 位数[, 是否百分比])`` 的顺序把一行里的若干指标格式化。"""
    return [_fmt(row[spec[0]], spec[1], pct=len(spec) > 2 and bool(spec[2])) for spec in specs]


def render_summary(summary: dict[str, Any], params: CtaParams) -> list[Table]:
    sections = report_sections(summary, params)
    tables: list[Table] = []
    for section in sections:
        tables.append(_rich_table(section))
        tables.extend(_rich_table(sub) for sub in section.subtables if sub.rows)
    return tables


def _clock(iso: str) -> str:
    """ISO 时间串 → ``YYYY-MM-DD HH:MM``。"""
    return iso.replace("T", " ")[:16]


def summary_markdown(summary: dict[str, Any], params: CtaParams) -> str:
    if summary.get("smoke"):
        data_line = "**合成面板（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{summary['data']['source']}`，{summary['data']['n_rows']:,} 行，{summary['data']['n_symbols']} 个合约"
    window = summary["window"]
    header = [
        f"# {params.run_name} — 阶段四 CTA 样本外基线报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 面板读取：{_clock(window['panel_start'])} ~ {_clock(window['panel_end'])} UTC；样本外窗口：{_clock(window['oos_start'])} ~ "
        f"{_clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_months']} 次月初币池刷新）。"
        "样本外起点之前的数据只作指标与 30 日 ADV 预热，不计入绩效",
        f"- 规则：{summary['config_line']}；开仓动量阈值 ±{params.signals.entry_score:g}，趋势衰减阈值 {params.signals.exit_score:g}，"
        f"单笔风险 {params.sizing.risk_per_trade:.1%}，单币上限 {params.sizing.max_coin_weight:.0%}，总杠杆上限 {params.sizing.max_gross_leverage:.2f}×",
        f"- 成本：单边 {summary['cost']['fee_one_way']:.2%}（压力测试 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}）+ 真实资金费率",
    ]
    if summary.get("stage2"):
        items = stage2_items(params, summary["stage2"]["entry_multipliers"] is not None)
        header.append(f"- Stage 2 已启用：{'；'.join(items)}（明细见文末“Stage 2 规则与诊断”）")
    return markdown_report(header, report_sections(summary, params))


__all__ = [
    "DETAIL_FILES", "ENTRY_MULTIPLIER_COLUMNS", "REPORT_FILES", "VOL_HISTORY_FILE", "CtaParams", "build_summary", "closed_trades",
    "config_line", "leg_breakdown", "load_cta_params", "load_entry_multipliers", "make_console", "pool_history", "report_sections",
    "run_phase4_cta", "save_outputs", "save_report", "stage2_enabled", "stage2_items", "stage2_summary", "summary_markdown",
    "symbol_contributions", "trade_statistics", "yearly_multiples",
]
