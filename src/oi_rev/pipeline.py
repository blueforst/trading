"""【实验层 · 阶段六支柱 C】端到端编排：永续面板 + metrics 面板 → 月度 Top 20 币池 → 4H OI 反转信号 → 逐小时账本
（四档成本 + 小资金 Maker 专项档）→ 指标、多空分腿诊断与报告。

脚本入口见 ``scripts/run_phase6_oirev.py``。全部口径来自锁定配置 ``configs/oi_rev/*.yaml``（常数即规格书事前锁定的值），
本模块只负责把各步串起来并落盘报告，不提供任何调参入口。统一账户组合层（``src/portfolio/``）复用这里的
:func:`prepare_oi_inputs` 与各统计函数，保证单支柱与三支柱用的是同一份币池与同一段行情。

产物分两处：
* ``outputs/<run_id>/``（不入库）：逐小时账本、日净值（各成本档 + Maker 档）、逐笔交易、波动率缩放历史、月度币池截面、
  币池成员的 4H 信号表；
* ``reports/oi_rev/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。

统计口径
--------
* 绩效指标在**日权益序列**（UTC 每日 23:00）上计算，与裁判层 / 另两个分支同一套定义（:mod:`src.oi_rev.metrics`）；
* 逐笔记录只计**已平仓**的（窗口末仍未平仓的按 ``is_open`` 单列，不计平仓费）；净损益
  ``net_pnl = price_pnl - fee_open - fee_exit + funding_pnl``，单位是初始净值；
* 资金费率收支 ``funding_pnl`` 以 **+ 为收入、- 为付息**；胜率按 ``net_pnl > 0`` 计，盈亏比 = 总盈利 / |总亏损|。

阶段八（两个开关默认关闭，关闭时币池、信号、账本与汇总文件逐字节同阶段六 / 七）
--------------------------------------------------------------------------------
* ``rules.timing_mode: btc_eth_breadth``（M1，纯大盘择时）：择时名单 ``timing_symbols`` 的合约另进信号表与行情；
  汇总多一节 ``timing``（触发次数、最大同步出清广度、择时逐笔统计）。
* ``rules.require_spot_absorb``（M2，机制 A 加现货主动承接 ``spot_delta_ratio > 0``）：需要 ``data.spot_panel_dir``，
  永续 → 现货的匹配口径（``universe.spot_ratio_*``）只用于把永续合约映射到同名现货，**不改币池**；信号表表尾追加
  ``spot_delta_ratio``，另存逐月匹配表 ``spot_matches.csv``，汇总多一节 ``spot_absorb``（拦下的机制 A 信号数等）。
"""
from __future__ import annotations

import io
import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from rich.console import Console

from ..config import UTC, get_section, parse_utc, resolve_path
from ..data.panel_builder import read_panel
from ..data.synthetic import make_synthetic_panel
from . import backtester as ob
from . import metrics as om
from . import report as orr
from .metrics_data import METRICS_COLUMNS, make_synthetic_metrics, read_metrics_panel
from .signals import OiSignalParams, add_spot_delta, compute_signals, spot_delta_bars
from .universe import (
    OiUniverseParams, SpotMatchParams, make_synthetic_spot, month_starts, monthly_spot_matches, monthly_universes, pool_members, read_spot_panel,
)

SHARPE_FLOOR = 1.5  # 验收门槛（docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节；判定对象是 T1 / T2）
MAX_DRAWDOWN_FLOOR = -0.20
PERP_COLUMNS: tuple[str, ...] = (
    "symbol", "timestamp", "open", "high", "low", "close", "funding_rate", "quote_volume", "taker_buy_quote_volume",
)
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
SPOT_MATCH_FILE = "spot_matches.csv"  # 阶段八：给了现货面板时另存的逐月永续—现货匹配表
SPOT_UNIVERSE_KEYS: tuple[str, ...] = ("spot_ratio_min", "spot_ratio_max", "spot_ratio_window_bars")  # 阶段八的匹配口径（裁判层不认识，单独摘出）
SPOT_KEY_RENAME: dict[str, str] = {"spot_ratio_min": "ratio_min", "spot_ratio_max": "ratio_max", "spot_ratio_window_bars": "window_bars"}
TOP_ROWS = 10  # 集中度审计与逐币贡献表列出的行数
SMOKE_SYMBOLS = 40  # 冒烟模式的合成合约数（与分支一、阶段五的冒烟相同）
SMOKE_OOS_DAYS = 138  # 冒烟模式样本外窗口的天数
SMOKE_VOLUME_SCALE = 50_000.0  # 冒烟模式把合成成交额放大，让币池的 ADV 门槛不至于把所有合约挡在外面
SMOKE_METRICS_COUPLING = 0.4  # 冒烟模式合成持仓量对价格的敏感度（默认 0.05 太钝，入场信号几乎不触发）
SMOKE_METRICS_DECAY = 0.995  # 冒烟模式合成持仓量的记忆（默认 0.97 衰减太快，12 小时的持仓量变化累积不起来，机制 A 几乎不触发）
CONFIG_KEYS: tuple[str, ...] = ("run", "data", "universe", "signals", "rules", "sizing", "engine", "cost")  # 支柱 C 配置允许出现的顶层段
TRADE_KEYS: tuple[str, ...] = (
    "n_trades", "n_open_end", "win_rate", "profit_factor", "payoff_ratio", "avg_holding_hours", "median_holding_hours",
    "n_exit_tp", "n_exit_time", "n_exit_stop", "n_exit_stale", "avg_weight", "one_way_traded_multiple",
    "monthly_one_way_turnover", "max_positions_held",
)
LEG_KEYS: tuple[str, ...] = (
    "n_trades", "win_rate", "profit_factor", "payoff_ratio", "avg_holding_hours", "sum_price_pnl", "sum_funding_pnl", "sum_fees",
    "sum_net_pnl", "n_exit_tp", "n_exit_time", "n_exit_stop", "n_exit_stale",
)
PNL_KEYS: tuple[str, ...] = ("sum_price_pnl", "sum_funding_pnl", "sum_fees", "sum_net_pnl", "open_net_pnl_end", "funding_over_gross_pnl")
LEVERAGE_KEYS: tuple[str, ...] = ("max_alloc_gross_leverage", "max_mtm_gross_leverage", "avg_gross_leverage", "n_expired_opens")
EXITS: tuple[str, ...] = (ob.EXIT_TP, ob.EXIT_TIME, ob.EXIT_STOP, ob.EXIT_STALE)
EXIT_LABELS: dict[str, str] = {
    ob.EXIT_TP: "回归 EMA20 止盈", ob.EXIT_TIME: "72h 时间止损", ob.EXIT_STOP: "2.5×ATR 硬止损", ob.EXIT_STALE: "缺线强平",
}


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MakerTier:
    """小资金 Maker 调仓专项档：常规调仓永续 0.03%，紧急平仓（硬止损 / 缺线强平）0.08%。"""

    fee_one_way: float = 0.0003
    fee_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if min(self.fee_one_way, self.fee_taker_one_way) < 0:
            raise ValueError("Maker 专项档的费率必须 >= 0")


@dataclass(frozen=True)
class OiCostParams:
    """成本段：基准档与压力档的单边综合摩擦；各档的紧急平仓费率与常规档相同，Maker 专项档分别给定。"""

    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker: MakerTier | None = None  # None = 不跑 Maker 专项档

    def __post_init__(self) -> None:
        if self.fee_one_way < 0 or any(level < 0 for level in self.stress_levels):
            raise ValueError("费率必须 >= 0")

    @property
    def all_levels(self) -> tuple[float, ...]:
        """基准成本与压力档的并集（升序）。"""
        return tuple(sorted({self.fee_one_way, *self.stress_levels}))


@dataclass(frozen=True)
class OiParams:
    run_id: str
    run_name: str
    seed: int
    output_dir: Path  # 全部产物（明细 + 汇总），不入库
    reports_dir: Path  # 只存运行汇总，随代码入库
    perp_panel_dir: Path
    metrics_panel_dir: Path
    panel_start: datetime  # 面板读取起点（指标与 30 日 ADV 预热）
    panel_end: datetime  # 面板读取终点（含）
    oos_start: datetime  # 样本外绩效窗口起点
    oos_end: datetime  # 样本外绩效窗口终点（含，最后一根 1H K 线的开盘时间）
    smoke_warmup_days: int  # 冒烟模式：合成面板起点到样本外起点的预热天数
    btc_symbol: str
    periods_per_year: int
    universe: OiUniverseParams
    signals: OiSignalParams
    rules: ob.OiRules
    sizing: ob.OiSizing
    engine: ob.OiEngineParams
    cost: OiCostParams
    audit_concentration: bool  # 是否输出单币利润集中度审计
    spot_panel_dir: Path | None = None  # 阶段八：现货 1H 面板目录（None = 不读现货，行为与阶段六 / 七相同）
    spot_match: SpotMatchParams = field(default_factory=SpotMatchParams)  # 阶段八：永续—现货匹配口径（只用于把永续映射到现货，币池不变）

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
        kind = str(spec[key].type)
        if value is None:
            if "None" in kind:  # 形如 ``float | None`` 的可选项：显式写 null 等于关闭
                continue
            raise ValueError(f"{cls.__name__}.{key} 不能为空")
        if kind.split("|")[0].strip() == "int":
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


def load_oi_params(cfg: dict[str, Any], *, run_id: str | None = None) -> OiParams:
    """把 YAML 配置解析成参数对象（各数据类的构造函数负责校验）。"""
    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:  # 分支配置里不得出现 macro 段或任何改写数据口径的键
        raise ValueError(f"配置顶层含 OiParams 不认识的段: {unknown}")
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
    cost_mapping = dict(get_section(cfg, "cost", default={}) or {})
    maker = cost_mapping.pop("maker", None)
    universe_mapping = dict(get_section(cfg, "universe", default={}) or {})
    spot_mapping = {
        SPOT_KEY_RENAME[key]: universe_mapping.pop(key) for key in SPOT_UNIVERSE_KEYS if key in universe_mapping
    }  # spot_ratio_min → ratio_min 等（裁判层的 OiUniverseParams 不认识这三项）
    rules = ob.OiRules(**_section(ob.OiRules, cfg.get("rules")))
    spot_dir = data.get("spot_panel_dir")
    if rules.require_spot_absorb and not spot_dir:
        raise ValueError("rules.require_spot_absorb 需要配置 data.spot_panel_dir")
    name = str(run.get("name", "p6_oirev"))
    return OiParams(
        run_id=run_id or f"{name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        run_name=name,
        seed=int(run.get("seed", 42)),
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports/oi_rev")),
        perp_panel_dir=resolve_path(data.get("perp_panel_dir", "data/panel")),
        metrics_panel_dir=resolve_path(data.get("metrics_panel_dir", "data/metrics_panel")),
        panel_start=panel_start,
        panel_end=panel_end,
        oos_start=oos_start,
        oos_end=oos_end,
        smoke_warmup_days=int(data.get("smoke_warmup_days", 200)),
        btc_symbol=str(data.get("btc_symbol", "BTC/USDT:USDT")),
        periods_per_year=int(data.get("periods_per_year", 365)),
        universe=OiUniverseParams(**_section(OiUniverseParams, universe_mapping)),
        signals=OiSignalParams(**_section(OiSignalParams, cfg.get("signals"))),
        rules=rules,
        sizing=ob.OiSizing(**_section(ob.OiSizing, cfg.get("sizing"))),
        engine=ob.OiEngineParams(**_section(ob.OiEngineParams, cfg.get("engine"))),
        cost=OiCostParams(**_section(OiCostParams, cost_mapping), maker=MakerTier(**_section(MakerTier, maker)) if maker else None),
        audit_concentration=bool(run.get("audit_concentration", False)),
        spot_panel_dir=resolve_path(spot_dir) if spot_dir else None,
        spot_match=SpotMatchParams(**_section(SpotMatchParams, spot_mapping)),
    )


def config_line(params: OiParams) -> str:
    """关键规则摘要，如 ``4H · Top 20 币池 · 多空双向 · 硬止损 2.5×ATR · 最多 6 仓 · 杠杆上限 0.9 · 上市满 180 天``。"""
    rules = params.rules
    line = (
        f"{params.signals.bar_hours}H · Top {params.universe.top_n} 币池 · {'多空双向' if rules.allow_short else '只做多'} · "
        f"硬止损 {rules.stop_k_atr:g}×ATR · 时间止损 {rules.max_hold_bars} 根柱 · 最多 {rules.max_positions} 仓 · "
        f"杠杆上限 {params.sizing.max_gross_leverage:g} · 上市满 {params.universe.min_list_bars // 24} 天"
    )
    if rules.timing_mode != ob.PER_COIN:  # 阶段八（默认关闭时摘要不变）
        line += f" · 纯大盘择时（同步出清 ≥ {rules.timing_min_breadth} 个时只买 {' / '.join(s.split('/')[0] for s in rules.timing_symbols)}）"
    if rules.require_spot_absorb:
        line += " · 现货主动承接确认"
    return line


def resolved_params(params: OiParams) -> dict[str, Any]:
    """支柱 C 解析后的全部参数（配置快照的 ``resolved``）：阶段八的可选字段取默认值时不写，阶段六 / 七配置的快照逐字节不变。"""
    resolved = orr.yamlable(asdict(params))
    rules = resolved["rules"]
    if rules["timing_mode"] == ob.PER_COIN:  # 逐币模式：择时的四项常数与大盘门控两键同样不写
        for key in ("timing_mode", "timing_symbols", "timing_min_breadth", "timing_max_single_weight"):
            del rules[key]
    if not rules["require_spot_absorb"]:
        del rules["require_spot_absorb"]
    if resolved["spot_panel_dir"] is None:
        del resolved["spot_panel_dir"]
        del resolved["spot_match"]
    return resolved


def make_quiet_console() -> Console:
    """不向终端输出的 console（库函数内部的进度信息缺省丢弃）。"""
    return Console(file=io.StringIO(), width=220)


# --------------------------------------------------------------------------------------
# 输入：币池、信号与行情
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OiInputs:
    universes: pl.DataFrame  # 逐月截面（POOL_SCHEMA）
    pools: dict[datetime, list[str]]  # month_start -> 当月币池成员（ADV 降序）
    signals: pl.DataFrame  # 币池成员的 4H 信号表（含特征）；阶段八给了现货面板时表尾另带 spot_delta_ratio
    bars: ob.OiBars  # 样本外窗口内币池成员与参照合约的 1H 行情
    btc_ret: pl.DataFrame
    spot_matches: pl.DataFrame | None = None  # 阶段八：逐月永续—现货匹配表（给了现货面板的实验才有）

    @property
    def n_symbols(self) -> int:
        """窗口内进过币池的合约数：各月成员（名次 ≤ Top N）的并集，不是有过名次的合格合约数。"""
        return len({symbol for group in self.pools.values() for symbol in group})


def spot_used(params: OiParams) -> bool:
    """这份配置是否要用现货面板（阶段八）：机制 A 要求现货主动承接。"""
    return params.rules.require_spot_absorb


def timing_used(params: OiParams) -> bool:
    """这份配置是否用纯大盘择时（阶段八 ``rules.timing_mode: btc_eth_breadth``；默认逐币模式为 False）。"""
    return params.rules.timing_mode != ob.PER_COIN


def prepare_oi_inputs(
    perp: pl.DataFrame, metrics: pl.DataFrame, params: OiParams, *, console: Console | None = None, spot: pl.DataFrame | None = None
) -> OiInputs:
    """永续 / metrics 面板 → 月度币池、4H 信号与样本外行情。信号与行情只铺样本外窗口内进过币池的合约。

    阶段八：``rules.timing_mode: btc_eth_breadth`` 时择时名单里的合约也要有信号与行情（即使不在当月币池）；
    ``rules.require_spot_absorb`` 时 ``spot``（现货 1H 面板）必须有，信号表表尾追加 ``spot_delta_ratio``。
    """
    con = console or make_quiet_console()
    universes = monthly_universes(perp, metrics, params.oos_start, params.oos_end, params.universe)
    pools = pool_members(universes, params.universe.top_n)
    members = sorted({symbol for group in pools.values() for symbol in group})
    if console is not None:
        sizes = [len(group) for group in pools.values()]
        con.print(
            f"      币池成员数 最少 {min(sizes) if sizes else 0} / 中位数 {pl.Series(sizes).median() if sizes else 0} / "
            f"最多 {max(sizes) if sizes else 0}，窗口内进过币池的合约共 {len(members)} 个"
        )
        con.print(f"      {params.signals.bar_hours}H 信号（EMA20、ATR20、币本位 OI 变化率、资金费率分位、企稳形态）...")
    if spot_used(params) and spot is None:
        raise ValueError("rules.require_spot_absorb 需要现货面板（data.spot_panel_dir / spot）")
    matches = monthly_spot_matches(perp, spot, params.oos_start, params.oos_end, params.spot_match) if spot_used(params) else None
    wanted_symbols = sorted({*members, params.engine.btc_symbol, *(params.rules.timing_symbols if timing_used(params) else ())})
    wanted = pl.col("symbol").is_in(wanted_symbols)
    signals = compute_signals(perp.filter(wanted), metrics.filter(wanted), params.signals) if wanted_symbols else pl.DataFrame(schema={})
    if matches is not None:
        signals = add_spot_delta(signals, spot_delta_bars(spot, params.signals), matches)
    bars = ob.build_oi_bars(perp, wanted_symbols, params.oos_start, params.oos_end)
    btc_ret = om.btc_daily_returns(perp, params.engine.btc_symbol, params.oos_start, params.oos_end)
    return OiInputs(universes=universes, pools=pools, signals=signals, bars=bars, btc_ret=btc_ret, spot_matches=matches)


# --------------------------------------------------------------------------------------
# 逐项分析
# --------------------------------------------------------------------------------------
def closed_trades(trades: pl.DataFrame) -> pl.DataFrame:
    """已平仓的逐笔记录（窗口末仍未平仓的除外）。"""
    return trades.filter(~pl.col("is_open")) if trades.height else trades


def _mean(series: pl.Series) -> float | None:
    return orr.finite(series.mean()) if series.len() else None


def _median(series: pl.Series) -> float | None:
    return orr.finite(series.median()) if series.len() else None


def _win_stats(net: pl.Series) -> dict[str, Any]:
    """胜率、盈亏比（总盈利 / |总亏损|）与平均盈利 / |平均亏损|。"""
    if net.len() == 0:
        return {"win_rate": None, "profit_factor": None, "payoff_ratio": None}
    wins, losses = net.filter(net > 0.0), net.filter(net < 0.0)
    gross_win, gross_loss = float(wins.sum()), float(losses.sum())
    return {
        "win_rate": float((net > 0.0).mean()),
        "profit_factor": gross_win / abs(gross_loss) if gross_loss < 0.0 else None,
        "payoff_ratio": float(wins.mean()) / abs(float(losses.mean())) if losses.len() and wins.len() else None,
    }


def _exit_counts(frame: pl.DataFrame) -> dict[str, int]:
    return {ob.EXIT_COUNTS[reason]: int((frame["exit_reason"] == reason).sum()) if frame.height else 0 for reason in EXITS}


def trade_statistics(
    trades: pl.DataFrame, ledger: pl.DataFrame, *, n_months: int, initial_equity: float, result: ob.OiResult | None = None
) -> dict[str, Any]:
    """逐笔统计：笔数、胜率、盈亏比、持仓时长、三种离场与换手。"""
    closed = closed_trades(trades)
    n = closed.height
    net = closed["net_pnl"] if n else pl.Series("net_pnl", [], dtype=pl.Float64)
    traded = (
        float((ledger["traded_notional"] / ledger["equity"].shift(1).fill_null(initial_equity)).sum()) if ledger.height else float("nan")
    )
    return {
        "n_trades": n,
        "n_open_end": int(trades["is_open"].sum()) if trades.height else 0,
        **_win_stats(net),
        "avg_holding_hours": _mean(closed["holding_hours"]) if n else None,
        "median_holding_hours": _median(closed["holding_hours"]) if n else None,
        **_exit_counts(closed),
        "avg_weight": _mean(closed["weight"]) if n else None,
        "one_way_traded_multiple": traded,  # 成交额 / 成交前一小时权益 之和
        "monthly_one_way_turnover": traded / n_months if n_months else None,
        "max_positions_held": int(result.counts.get("max_positions_held", 0)) if result is not None else 0,
    }


def leg_breakdown(trades: pl.DataFrame) -> dict[str, Any]:
    """多空分腿诊断：全部、多头腿（机制 A）与空头腿（机制 B）各自的笔数、胜率、盈亏比与损益来源（已平仓）。"""
    closed = closed_trades(trades)
    out: dict[str, Any] = {}
    for label, frame in (
        ("all", closed), ("long", closed.filter(pl.col("side") == ob.LONG) if closed.height else closed),
        ("short", closed.filter(pl.col("side") == ob.SHORT) if closed.height else closed),
    ):
        net = frame["net_pnl"] if frame.height else pl.Series("net_pnl", [], dtype=pl.Float64)
        out[label] = {
            "n_trades": frame.height,
            **_win_stats(net),
            "avg_holding_hours": _mean(frame["holding_hours"]) if frame.height else None,
            **_exit_counts(frame),
            "sum_price_pnl": float(frame["price_pnl"].sum()) if frame.height else 0.0,
            "sum_funding_pnl": float(frame["funding_pnl"].sum()) if frame.height else 0.0,
            "sum_fees": float((frame["fee_open"] + frame["fee_exit"]).sum()) if frame.height else 0.0,
            "sum_net_pnl": float(frame["net_pnl"].sum()) if frame.height else 0.0,
        }
    return out


def exit_breakdown(trades: pl.DataFrame) -> list[dict[str, Any]]:
    """三种离场（回归 EMA20 止盈 / 72h 时间止损 / 硬止损）与缺线强平各占多少：笔数占比、净损益、胜率、平均持仓。"""
    closed = closed_trades(trades)
    n = max(closed.height, 1)
    rows: list[dict[str, Any]] = []
    for reason in EXITS:
        part = closed.filter(pl.col("exit_reason") == reason) if closed.height else closed
        rows.append({
            "exit_reason": reason, "label": EXIT_LABELS[reason], "n": part.height, "share": part.height / n,
            "sum_net_pnl": float(part["net_pnl"].sum()) if part.height else 0.0,
            "win_rate": float((part["net_pnl"] > 0.0).mean()) if part.height else None,
            "avg_holding_hours": _mean(part["holding_hours"]) if part.height else None,
        })
    return rows


def pnl_breakdown(trades: pl.DataFrame) -> dict[str, Any]:
    """损益来源拆解（初始净值单位）：已平仓的价格损益、资金费净额、费用、净损益，另列期末未平仓的浮动。"""
    closed = closed_trades(trades)
    opened = trades.filter(pl.col("is_open")) if trades.height else trades

    def total(frame: pl.DataFrame, *columns: str) -> float:
        return float(sum(float(frame[column].sum()) for column in columns)) if frame.height else 0.0

    gross = total(closed, "price_pnl") + total(closed, "funding_pnl")
    return {
        "sum_price_pnl": total(closed, "price_pnl"),
        "sum_funding_pnl": total(closed, "funding_pnl"),
        "sum_fees": total(closed, "fee_open", "fee_exit"),
        "sum_net_pnl": total(closed, "net_pnl"),
        "open_net_pnl_end": total(opened, "net_pnl"),
        "funding_over_gross_pnl": total(closed, "funding_pnl") / gross if gross > 0.0 else None,  # 资金费收支 / 费前损益
    }


def timing_audit(trades: pl.DataFrame, result: ob.OiResult, rules: ob.OiRules) -> dict[str, Any]:
    """阶段八 ``btc_eth_breadth``（M1）的诊断：同步出清广度的触发次数与择时逐笔统计（基准成本档，只计已平仓）。"""
    timing = closed_trades(trades).filter(pl.col("mechanism") == ob.MECH_TIMING) if trades.height else closed_trades(trades)
    counts = result.counts
    n_decisions, n_triggers = counts.get("n_decisions", 0), counts.get("n_timing_triggers", 0)
    audit: dict[str, Any] = {
        "mode": rules.timing_mode, "timing_symbols": list(rules.timing_symbols), "min_breadth": rules.timing_min_breadth,
        "max_single_weight": rules.timing_max_single_weight, "n_decisions": n_decisions, "n_timing_triggers": n_triggers,
        "trigger_share": n_triggers / n_decisions if n_decisions else None, "max_breadth": counts.get("max_timing_breadth", 0),
    }
    audit.update({key: value for key, value in leg_breakdown(timing)["all"].items() if key in LEG_KEYS})
    groups = timing.group_by("symbol", maintain_order=True) if timing.height else []
    # group_by 的键是单元组：解包成字符串（否则汇总里的 symbol 会变成列表、报告渲染时报错）
    audit["by_symbol"] = [
        {"symbol": str(key[0]), **{key: value for key, value in leg_breakdown(part)["all"].items() if key in LEG_KEYS}} for key, part in groups
    ]
    return audit


def spot_absorb_audit(result: ob.OiResult, inputs: OiInputs) -> dict[str, Any]:
    """阶段八 ``require_spot_absorb``（M2）的诊断：机制 A 信号里被现货承接过滤拦下多少（基准成本档）与永续 → 现货匹配情况。"""
    counts = result.counts
    n_signal, n_blocked = counts.get("n_signal_long", 0), counts.get("n_blocked_spot_absorb", 0)
    matches = inputs.spot_matches
    audit: dict[str, Any] = {
        "n_signal_long": n_signal, "n_blocked_spot": n_blocked, "n_blocked_spot_missing": counts.get("n_blocked_spot_missing", 0),
        "blocked_share": n_blocked / n_signal if n_signal else None,
    }
    if matches is None or matches.is_empty():
        audit["match"] = {}
    else:
        ratios = matches.filter(pl.col("matched"))["ratio_median"]
        audit["match"] = {
            "n_pairs": matches.height, "n_multiplier_pairs": int((matches["multiplier"] != 1).sum()),
            "n_symbols": int(matches["symbol"].n_unique()), "n_months": int(matches["month_start"].n_unique()),
            "ratio_median_min": orr.finite(ratios.min()) if ratios.len() else None,
            "ratio_median_max": orr.finite(ratios.max()) if ratios.len() else None,
        }
    return audit


def leverage_statistics(result: ob.OiResult) -> dict[str, Any]:
    """名义杠杆极值（总名义 / 权益）与作废的开仓指令数。"""
    ledger = result.ledger
    return {
        "max_alloc_gross_leverage": result.max_alloc_gross_leverage,
        "max_mtm_gross_leverage": orr.finite(result.max_mtm_gross_leverage),
        "avg_gross_leverage": orr.finite(ledger["gross_leverage"].mean()) if ledger.height else None,
        "n_expired_opens": result.n_expired_opens,
    }


def concentration_audit(trades: pl.DataFrame, *, listing: pl.DataFrame | None = None, top: int = TOP_ROWS) -> dict[str, Any]:
    """单币利润集中度审计：按 ``symbol`` 汇总**全部**已平仓记录，另列净损益最大的几笔。

    ``share_of_net`` = 该合约（或该笔）的净损益 / 全部已平仓净损益（合计不为正时为 None）；
    ``share_of_gross_profit`` = 该合约的净损益 / 各合约净损益中正部分的合计。``listing`` 是 ``(symbol, first_ts)`` 表
    （各合约的首根 K 线时间），给出时另报开仓时距首根 K 线天数的最小值 / 中位数，用来核对“剔除 180 天内次新币”是否生效。
    """
    empty: dict[str, Any] = {
        "n_symbols": 0, "n_trades": 0, "sum_net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0, "top_symbol": None,
        "top5_symbols_share_of_gross_profit": None, "top_trade": None, "top5_trades_share_of_net": None, "top_symbols": [],
        "top_trades": [], "min_listing_days_at_entry": None, "median_listing_days_at_entry": None,
    }
    closed = closed_trades(trades)
    if closed.height == 0:
        return empty
    total_net = float(closed["net_pnl"].sum())
    share = pl.when(pl.lit(total_net) > 0.0).then(pl.col("net_pnl") / pl.lit(total_net)).otherwise(None)
    by_symbol = closed.group_by("symbol").agg(
        n_trades=pl.len(),
        sum_price_pnl=pl.col("price_pnl").sum(),
        sum_funding_pnl=pl.col("funding_pnl").sum(),
        sum_fees=(pl.col("fee_open") + pl.col("fee_exit")).sum(),
        sum_net_pnl=pl.col("net_pnl").sum(),
        win_rate=(pl.col("net_pnl") > 0).mean(),
        avg_holding_hours=pl.col("holding_hours").mean(),
        first_entry=pl.col("entry_time").min(),
        last_exit=pl.col("exit_time").max(),
    ).sort(["sum_net_pnl", "symbol"], descending=[True, False])
    nets = by_symbol["sum_net_pnl"].to_numpy().astype(float)
    gross_profit = float(nets[nets > 0].sum())
    top_symbol = by_symbol.row(0, named=True)
    listing_days = pl.Series("_days", [], dtype=pl.Float64)
    if listing is not None and listing.height:
        joined = closed.select("symbol", "entry_time").join(listing.rename({listing.columns[1]: "_first"}), on="symbol", how="inner")
        if joined.height:
            listing_days = (joined["entry_time"] - joined["_first"]).dt.total_hours() / 24.0
    top_trades = closed.with_columns(share.alias("share_of_net")).select(
        "symbol", "side", "entry_time", "exit_time", "exit_reason", "holding_hours", "net_pnl", "share_of_net"
    ).sort("net_pnl", descending=True).head(top)
    return {
        "n_symbols": int(by_symbol.height),
        "n_trades": int(closed.height),
        "sum_net_pnl": total_net,
        "gross_profit": gross_profit,
        "gross_loss": float(nets[nets < 0].sum()),
        "top_symbol": {
            "symbol": top_symbol["symbol"], "sum_net_pnl": float(top_symbol["sum_net_pnl"]), "n_trades": int(top_symbol["n_trades"]),
            "share_of_net": float(top_symbol["sum_net_pnl"]) / total_net if total_net > 0.0 else None,
            "share_of_gross_profit": float(top_symbol["sum_net_pnl"]) / gross_profit if gross_profit > 0.0 else None,
        },
        "top5_symbols_share_of_gross_profit": float(nets[:5].sum()) / gross_profit if gross_profit > 0.0 else None,
        "top_trade": top_trades.row(0, named=True) if top_trades.height else None,
        "top5_trades_share_of_net": float(top_trades["net_pnl"].head(5).sum()) / total_net if total_net > 0.0 else None,
        "top_symbols": by_symbol.head(top).to_dicts(),
        "top_trades": top_trades.to_dicts(),
        "min_listing_days_at_entry": orr.finite(listing_days.min()) if listing_days.len() else None,
        "median_listing_days_at_entry": _median(listing_days) if listing_days.len() else None,
    }


def symbol_contributions(trades: pl.DataFrame, *, top: int = TOP_ROWS) -> list[dict[str, Any]]:
    """逐币贡献：各合约的交易次数、价格损益、资金费净额、费用与净损益（已平仓，按净损益降序）。"""
    closed = closed_trades(trades)
    if closed.height == 0:
        return []
    frame = closed.group_by("symbol").agg(
        n_trades=pl.len(),
        n_long=(pl.col("side") == ob.LONG).sum(),
        sum_price_pnl=pl.col("price_pnl").sum(),
        sum_funding_pnl=pl.col("funding_pnl").sum(),
        sum_fees=(pl.col("fee_open") + pl.col("fee_exit")).sum(),
        sum_net_pnl=pl.col("net_pnl").sum(),
        win_rate=(pl.col("net_pnl") > 0).mean(),
        avg_holding_hours=pl.col("holding_hours").mean(),
    )
    return frame.sort(["sum_net_pnl", "symbol"], descending=[True, False]).head(top).to_dicts()


def pool_history(universes: pl.DataFrame, top_n: int) -> list[dict[str, Any]]:
    """逐月币池成员（按 ADV 降序）写进汇总备查。"""
    out: list[dict[str, Any]] = []
    if universes.height == 0:
        return out
    members = universes.filter(pl.col("pool_rank") <= top_n).sort(["month_start", "pool_rank"])
    for (stamp,), part in members.group_by("month_start", maintain_order=True):
        out.append({
            "month_start": stamp.isoformat(),
            "symbols": part["symbol"].to_list(),
            "adv_usd": [float(v) for v in part["adv_usd"]],
            "missing_ratio_metrics": [float(v) for v in part["missing_ratio_metrics"]],
        })
    return out


def universe_reasons(universes: pl.DataFrame) -> dict[str, int]:
    """全部逐月截面里各不合格原因出现的次数（合格的不计）。"""
    if universes.height == 0:
        return {}
    counts = universes.filter(pl.col("reason").is_not_null()).group_by("reason").len().sort("len", descending=True)
    return {str(reason): int(n) for reason, n in zip(counts["reason"], counts["len"], strict=True)}


def listing_table(panel: pl.DataFrame) -> pl.DataFrame:
    """各合约首根有效 1H K 线的时间 ``(symbol, first_ts)``，供集中度审计计算开仓时距首根 K 线天数。"""
    return (
        panel.filter((pl.col("close") > 0) & (pl.col("quote_volume") > 0))
        .group_by(pl.col("symbol").alias("symbol"))
        .agg(pl.col("timestamp").min().alias("first_ts"))
    )


def yearly_table(result: ob.OiResult, *, initial_equity: float) -> list[dict[str, Any]]:
    """分年度：净值倍数，以及当年离场的已平仓交易的笔数、多空分腿净损益与胜率。"""
    dates, daily = om.daily_equity(result.timestamps, result.equity)
    closed = closed_trades(result.trades)
    rows: list[dict[str, Any]] = []
    for row in om.yearly_multiples(dates, daily, initial_equity=initial_equity):
        year = row["year"]
        part = closed.filter(pl.col("exit_time").dt.year() == year) if closed.height else closed
        net = part["net_pnl"] if part.height else pl.Series("net_pnl", [], dtype=pl.Float64)
        long_net = part.filter(pl.col("side") == ob.LONG)["net_pnl"].sum() if part.height else 0.0
        short_net = part.filter(pl.col("side") == ob.SHORT)["net_pnl"].sum() if part.height else 0.0
        rows.append({
            **row,
            "n_trades": part.height,
            "long_net_pnl": float(long_net) if part.height else 0.0,
            "short_net_pnl": float(short_net) if part.height else 0.0,
            "win_rate": _win_stats(net)["win_rate"],
        })
    return rows


# --------------------------------------------------------------------------------------
# 运行
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OiLevel:
    """某一档费率下的一遍完整回放及其绩效指标。"""

    fee: float  # 常规调仓的单边综合摩擦
    fee_taker: float  # 紧急平仓的单边费率
    tag: str  # ``"stress"``（四档成本）或 ``"maker"``（小资金 Maker 专项档）
    result: ob.OiResult
    metrics: dict[str, Any]

    def row(self) -> dict[str, Any]:
        """成本档一行：费率 + 绩效指标 + 已平仓笔数。"""
        closed = closed_trades(self.result.trades)
        return {
            "cost_one_way": self.fee, "fee_taker_one_way": self.fee_taker, "tag": self.tag,
            **{key: self.metrics.get(key) for key in om.PERFORMANCE_KEYS}, "n_trades": closed.height,
            "n_trades_long": int((closed["side"] == ob.LONG).sum()) if closed.height else 0,
            "n_trades_short": int((closed["side"] == ob.SHORT).sum()) if closed.height else 0,
        }


def run_oi_level(
    inputs: OiInputs, params: OiParams, fee: float, *, fee_taker: float | None = None, tag: str = "stress"
) -> OiLevel:
    """在币池成员的行情上用给定费率跑一遍支柱 C 账本并计算绩效指标。"""
    result = ob.run_oi_backtest(
        inputs.bars, inputs.signals, inputs.pools, params.rules, params.sizing, params.engine, fee,
        bar_hours=params.signals.bar_hours, fee_taker=fee_taker,
    )
    metrics = om.evaluate(result.timestamps, result.equity, inputs.btc_ret, initial_equity=result.initial_equity,
                          periods_per_year=params.periods_per_year)
    return OiLevel(fee, result.fee_taker, tag, result, metrics)


def run_oi_levels(inputs: OiInputs, params: OiParams) -> tuple[dict[float, OiLevel], OiLevel | None]:
    """四档成本各跑一遍完整账本，外加（配置了的话）小资金 Maker 专项档。"""
    levels = {level: run_oi_level(inputs, params, level) for level in params.cost.all_levels}
    maker = params.cost.maker
    maker_level = run_oi_level(inputs, params, maker.fee_one_way, fee_taker=maker.fee_taker_one_way, tag="maker") if maker else None
    return levels, maker_level


def build_summary(
    params: OiParams, inputs: OiInputs, levels: dict[float, OiLevel], data_info: dict[str, Any], elapsed_sec: float,
    maker: OiLevel | None = None, listing: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """一次运行的汇总字典（``summary.json`` 的内容；报告与对比脚本都从它取数）。"""
    base = levels[params.cost.fee_one_way]
    result = base.result
    initial = params.engine.initial_equity
    n_days = int(base.metrics["n_days"])
    stats = trade_statistics(result.trades, result.ledger, n_months=params.n_months, initial_equity=initial, result=result)
    pnl = pnl_breakdown(result.trades)
    sharpe, drawdown = base.metrics["sharpe"], base.metrics["max_drawdown"]
    acceptance = {
        "sharpe_ge_1.5": bool(sharpe is not None and sharpe >= SHARPE_FLOOR),
        "max_drawdown_within_20pct": bool(drawdown is not None and drawdown >= MAX_DRAWDOWN_FLOOR),
    }
    acceptance["passed"] = acceptance["sharpe_ge_1.5"] and acceptance["max_drawdown_within_20pct"]
    sizes = [len(group) for group in inputs.pools.values()]
    summary: dict[str, Any] = {
        "run_id": params.run_id,
        "run_name": params.run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "smoke": bool(data_info["smoke"]),
        "data": data_info,
        "window": {
            "panel_start": params.panel_start.isoformat(), "panel_end": params.panel_end.isoformat(),
            "oos_start": params.oos_start.isoformat(), "oos_end": params.oos_end.isoformat(),
            "n_hours": int(result.timestamps.len()), "n_days": n_days, "n_months": params.n_months,
            "n_symbols_in_pools": inputs.n_symbols,
            "pool_size_min": min(sizes) if sizes else 0,
            "pool_size_median": float(pl.Series(sizes).median()) if sizes else None,
            "pool_size_max": max(sizes) if sizes else 0,
        },
        "config_line": config_line(params),
        "cost": {
            "fee_one_way": params.cost.fee_one_way, "stress_levels": list(params.cost.stress_levels), "all_levels": list(params.cost.all_levels),
            "maker": None if params.cost.maker is None else asdict(params.cost.maker),
        },
        "metrics": {key: base.metrics.get(key) for key in om.PERFORMANCE_KEYS},
        "stress": [levels[level].row() for level in sorted(levels)],
        "maker_stress": None if maker is None else maker.row(),
        "trades": {key: stats.get(key) for key in TRADE_KEYS},
        "exits": exit_breakdown(result.trades),
        "legs": {label: {key: leg.get(key) for key in LEG_KEYS} for label, leg in leg_breakdown(result.trades).items()},
        "pnl": {key: pnl.get(key) for key in PNL_KEYS},
        "leverage": leverage_statistics(result),
        "counts": dict(result.counts),
        "yearly": yearly_table(result, initial_equity=initial),
        "symbols": symbol_contributions(result.trades),
        "pools": pool_history(inputs.universes, params.universe.top_n),
        "universe_reasons": universe_reasons(inputs.universes),
        "acceptance": acceptance,
        "gates": {"gate_3": acceptance["passed"]},
        "elapsed_sec": elapsed_sec,
    }
    if params.audit_concentration:
        summary["concentration"] = concentration_audit(result.trades, listing=listing)
    if timing_used(params):  # 阶段八的两个小节只在开关打开时才有
        summary["timing"] = timing_audit(result.trades, result, params.rules)
    if params.rules.require_spot_absorb:
        summary["spot_absorb"] = spot_absorb_audit(result, inputs)
    return summary


def _write_summary_files(folder: Path, params: OiParams, summary: dict[str, Any], cfg: dict[str, Any]) -> None:
    """写运行汇总的三个文件（入库的 ``reports/oi_rev/<run_id>/`` 与本地产物目录共用同一份）。"""
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数",
        "config": orr.yamlable(cfg),
        "resolved": orr.yamlable(resolved_params(params)),
        "acceptance": summary["acceptance"],
    }
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(orr.jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(summary, params), encoding="utf-8")


def save_outputs(
    params: OiParams, summary: dict[str, Any], cfg: dict[str, Any], levels: dict[float, OiLevel], inputs: OiInputs,
    maker: OiLevel | None = None,
) -> Path:
    """把汇总与全部明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    out_dir = params.output_dir / params.run_id
    _write_summary_files(out_dir, params, summary, cfg)
    base = levels[params.cost.fee_one_way]
    base.result.ledger.write_csv(out_dir / "hourly_ledger.csv")
    timestamps = base.result.timestamps
    nav = pl.DataFrame({"date": om.daily_equity(timestamps, base.result.equity)[0]})
    for level in sorted(levels):
        nav = nav.with_columns(pl.Series(f"oirev_{level:.4f}", om.daily_equity(timestamps, levels[level].result.equity)[1]))
    if maker is not None:
        nav = nav.with_columns(pl.Series("oirev_maker", om.daily_equity(timestamps, maker.result.equity)[1]))
    nav.write_csv(out_dir / "daily_nav.csv")
    base.result.trades.write_csv(out_dir / "trades.csv")
    base.result.vol_history.write_csv(out_dir / "vol_scale_history.csv")
    inputs.universes.write_csv(out_dir / "monthly_pools.csv")
    signals = inputs.signals.filter(pl.col("close_time") >= params.oos_start) if inputs.signals.height else inputs.signals
    signals.write_csv(out_dir / "signals_4h.csv")
    if inputs.spot_matches is not None:  # 阶段八：给了现货面板的实验另存逐月匹配表
        inputs.spot_matches.write_csv(out_dir / SPOT_MATCH_FILE)
    return out_dir


def save_report(params: OiParams, summary: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """把运行汇总写入 ``<reports_dir>/<run_id>/``（随代码入库；缺省 ``reports/oi_rev/<run_id>/``），返回该目录。"""
    folder = params.reports_dir / params.run_id
    _write_summary_files(folder, params, summary, cfg)
    return folder


def run_phase6_oirev(
    cfg: dict[str, Any],
    *,
    perp: pl.DataFrame | None = None,
    metrics: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    run_id: str | None = None,
    console: Console | None = None,
    write_report: bool = True,
    spot: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/oi_rev/*.yaml`` 读出的配置。
        perp / metrics: 直接给入永续 / metrics 面板（测试用）；缺省从 ``data.perp_panel_dir`` / ``data.metrics_panel_dir`` 读取。
        smoke: 冒烟模式——用合成行情跑通全流程，样本外窗口取预热之后的区间。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入
            ``reports/oi_rev/<run_id>/``（随代码入库），冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        console: rich 输出对象；缺省新建。
        write_report: 是否把运行汇总写入 ``reports/``（命令行 ``--no-reports`` 关闭）。
        spot: 现货 1H 面板（阶段八，测试用）；缺省在 ``rules.require_spot_absorb`` 打开时从 ``data.spot_panel_dir`` 读取
            （冒烟模式用合成现货）。
    """
    con = console or orr.make_console()
    started = time.perf_counter()
    params = load_oi_params(cfg, run_id=run_id)
    listing = None
    if smoke:
        if perp is None:
            perp = make_synthetic_panel(n_symbols=SMOKE_SYMBOLS, n_hours=24 * (params.smoke_warmup_days + SMOKE_OOS_DAYS), seed=params.seed)
            perp = perp.with_columns((pl.col("quote_volume") * SMOKE_VOLUME_SCALE).alias("quote_volume"))
        if metrics is None:
            metrics = make_synthetic_metrics(perp, seed=params.seed, coupling=SMOKE_METRICS_COUPLING, decay=SMOKE_METRICS_DECAY)
        if spot_used(params) and spot is None:  # 阶段八：合成现货与合成永续一一对应
            spot = make_synthetic_spot(perp, seed=params.seed)
        first, last = perp["timestamp"].min(), perp["timestamp"].max()
        params = replace(
            params, panel_start=first, panel_end=last,
            oos_start=first + timedelta(days=params.smoke_warmup_days), oos_end=last,
        )
    elif perp is None or metrics is None:
        con.print("[1/5] 读取永续与 metrics 面板 ...")
        perp = read_panel(params.perp_panel_dir, start=params.panel_start, end=params.panel_end, columns=PERP_COLUMNS)
        metrics = read_metrics_panel(params.metrics_panel_dir, start=params.panel_start, end=params.panel_end, columns=METRICS_COLUMNS)
    if perp is None or metrics is None:
        raise RuntimeError("永续面板与 metrics 面板都必须给出")
    if not smoke and spot is None and spot_used(params):  # 阶段八：只有启用了现货承接的实验才读现货面板
        spot = read_spot_panel(params.spot_panel_dir, start=params.panel_start, end=params.panel_end)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    if not (first <= params.oos_start and last >= params.oos_end):
        raise RuntimeError(
            f"永续面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
            f" {params.oos_start:%Y-%m-%d %H:%M} ~ {params.oos_end:%Y-%m-%d %H:%M}（data.start / data.end / data.oos_*）"
        )
    if spot is not None:
        spot_first, spot_last = spot["timestamp"].min(), spot["timestamp"].max()
        if not (spot_first <= params.oos_start and spot_last >= params.oos_end):
            raise RuntimeError(
                f"现货面板时间范围 {spot_first:%Y-%m-%d %H:%M} ~ {spot_last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
                f" {params.oos_start:%Y-%m-%d %H:%M} ~ {params.oos_end:%Y-%m-%d %H:%M}（data.spot_panel_dir）"
            )
    if params.audit_concentration:
        listing = listing_table(perp)
    data_info = {
        "smoke": smoke,
        "source": "synthetic" if smoke else str(params.perp_panel_dir),
        "n_perp_rows": int(perp.height),
        "n_perp_symbols": int(perp["symbol"].n_unique()),
        "metrics_source": "synthetic" if smoke else str(params.metrics_panel_dir),
        "n_metrics_rows": int(metrics.height),
        "n_metrics_symbols": int(metrics["symbol"].n_unique()),
        "start": first.isoformat(),
        "end": last.isoformat(),
    }
    if spot is not None:  # 阶段八：用了现货面板才多出这三项
        data_info.update(
            spot_source="synthetic" if smoke else str(params.spot_panel_dir), n_spot_rows=int(spot.height),
            n_spot_symbols=int(spot["spot_symbol"].n_unique()),
        )
    con.print(
        f"[1/5] 面板就绪：永续 {data_info['n_perp_rows']:,} 行 / {data_info['n_perp_symbols']} 个合约，"
        f"metrics {data_info['n_metrics_rows']:,} 行 / {data_info['n_metrics_symbols']} 个合约，"
        f"{first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC" + ("（合成行情）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    con.print(f"[2/5] 月度 Top {params.universe.top_n} 币池（{params.n_months} 次月初刷新）与 4H 信号 ...")
    inputs = prepare_oi_inputs(perp, metrics, params, console=con, spot=spot)
    tiers = len(params.cost.all_levels) + (1 if params.cost.maker is not None else 0)
    con.print(f"[3/5] 逐小时账本 × {tiers} 档费率（{params.oos_start:%Y-%m-%d} ~ {params.oos_end:%Y-%m-%d}）...")
    levels, maker = run_oi_levels(inputs, params)
    con.print("[4/5] 汇总完成")
    summary = build_summary(params, inputs, levels, data_info, time.perf_counter() - started, maker, listing)
    con.print(f"总用时 {summary['elapsed_sec']:.1f}s")
    for table in orr.rich_tables(report_sections(summary, params)):
        con.print(table)
    if save:
        out_dir = save_outputs(params, summary, cfg, levels, inputs, maker)
        report_dir = None if smoke or not write_report else save_report(params, summary, cfg)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        summary["output_dir"] = str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = str(report_dir)
    return summary


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _two_column(pairs: list[tuple[str, Any]], digits: int = 4, *, pct: set[str] | None = None) -> tuple[tuple[str, ...], ...]:
    """``(项目, 取值)`` → 两列表格的行；``pct`` 里的项目按百分比格式化，字符串原样输出。"""
    pct = pct or set()

    def cell(name: str, value: Any) -> str:
        if isinstance(value, str):
            return value
        return f"{value:d}" if isinstance(value, int) else orr.fmt(value, digits, pct=name in pct)

    return tuple((name, cell(name, value)) for name, value in pairs)


def report_sections(summary: dict[str, Any], params: OiParams) -> tuple[orr.Section, ...]:
    """运行汇总的各小节（终端表格与 Markdown 报告共用）。"""
    m, t, pnl, legs = summary["metrics"], summary["trades"], summary["pnl"], summary["legs"]
    performance = orr.Section(
        "样本外表现（基准成本档 + 真实资金费率）",
        ("总收益", "年化", "年化波动", "夏普", "索提诺", "最大回撤", "小时级最大回撤", "Calmar", "日胜率", "realized BTC beta",
         "BTC 日收益相关系数", "交易日数"),
        ((
            orr.fmt(m["total_return"], 2, pct=True), orr.fmt(m["ann_return"], 2, pct=True), orr.fmt(m["ann_vol"], 2, pct=True),
            orr.fmt(m["sharpe"], 2), orr.fmt(m["sortino"], 2), orr.fmt(m["max_drawdown"], 2, pct=True),
            orr.fmt(m["max_drawdown_hourly"], 2, pct=True), orr.fmt(m["calmar"], 2), orr.fmt(m["win_rate"], 1, pct=True),
            orr.fmt(m["realized_btc_beta"], 3), orr.fmt(m["btc_daily_return_correlation"], 3), str(m["n_days"]),
        ),),
        note="绩效指标在日权益序列（UTC 每日 23:00）上计算，每年按 365 天年化；小时级最大回撤另按逐小时权益计算（含初始权益点）。",
    )
    stress_rows = [summary_row(row) for row in summary["stress"]]
    if summary.get("maker_stress"):
        stress_rows.append(summary_row(summary["maker_stress"], label="Maker"))
    stress = orr.Section(
        "费率压力测试（永续单边；各档均已扣除真实资金费率）",
        ("档位", "常规单边", "紧急单边", "总收益", "年化", "年化波动", "夏普", "最大回撤", "Calmar", "已平仓", "多 / 空"),
        tuple(stress_rows),
        note=(
            "四档成本：常规调仓（止盈 / 时间止损 / 开仓）与紧急平仓（硬止损 / 缺线强平）用同一档费率。每一档都独立重跑完整账本。"
            "Maker 专项档：常规调仓永续 0.03%，紧急平仓 0.08%。"
        ),
    )
    exits = summary["exits"]
    trades = orr.Section(
        "逐笔统计与三种离场（基准成本档）",
        ("项目", "取值"),
        _two_column([
            ("已平仓笔数", t["n_trades"]), ("期末未平仓", t["n_open_end"]), ("胜率", t["win_rate"]),
            ("盈亏比（总盈利 ÷ 总亏损绝对值）", t["profit_factor"]), ("平均盈利 ÷ 平均亏损绝对值", t["payoff_ratio"]),
            ("平均持仓小时", t["avg_holding_hours"]), ("中位持仓小时", t["median_holding_hours"]),
            ("离场：回归 EMA20 止盈 / 72h 时间止损 / 硬止损 / 缺线强平", f"{t['n_exit_tp']} / {t['n_exit_time']} / {t['n_exit_stop']} / {t['n_exit_stale']}"),
            ("三种离场的笔数占比（止盈 / 时间止损 / 硬止损）", " / ".join(f"{row['share']:.1%}" for row in exits if row["exit_reason"] != ob.EXIT_STALE)),
            ("平均单笔权重", t["avg_weight"]), ("单边成交额倍数", t["one_way_traded_multiple"]), ("月均单边换手", t["monthly_one_way_turnover"]),
            ("全程同时持仓数的最大值", t["max_positions_held"]),
            ("累计价格损益（已平仓）", pnl["sum_price_pnl"]), ("累计资金费率收支（已平仓）", pnl["sum_funding_pnl"]),
            ("累计手续费（已平仓）", pnl["sum_fees"]), ("已平仓累计净损益", pnl["sum_net_pnl"]), ("期末持仓净敞口", pnl["open_net_pnl_end"]),
        ], pct={"胜率", "平均单笔权重", "月均单边换手", "累计价格损益（已平仓）", "累计资金费率收支（已平仓）", "累计手续费（已平仓）",
                "已平仓累计净损益", "期末持仓净敞口"}),
        note=(
            "只计已平仓的记录；净损益 = 价格损益 + 资金费率收支 − 手续费，单位为初始净值，资金费 + 为收入、- 为付息。"
            "单边成交额倍数 = Σ(成交额 / 成交前一小时权益)。"
        ),
    )
    exit_rows = [
        (row["label"], str(row["n"]), f"{row['share']:.1%}", orr.fmt(row["sum_net_pnl"], 2, pct=True), orr.fmt(row["win_rate"], 1, pct=True),
         orr.fmt(row["avg_holding_hours"], 1))
        for row in exits
    ]
    exit_section = orr.Section(
        "离场方式拆解（基准成本档，已平仓）", ("离场方式", "笔数", "占比", "净损益", "胜率", "平均持仓小时"), tuple(exit_rows),
        note="占比 = 该种离场的笔数 / 全部已平仓笔数；净损益单位为初始净值。",
    )
    long_label = (
        "择时多头腿（同步出清达标后在择时名单上开多）" if timing_used(params) else "多头腿（机制 A 爆仓出清）"
    )  # 阶段八的纯大盘择时只有择时多单（默认 per_coin 时标签不变）
    leg_section = orr.Section(
        "多空分腿诊断（基准成本档，已平仓）",
        ("腿", "笔数", "胜率", "盈亏比", "价格损益", "资金费率收支", "手续费", "净损益", "止盈 / 时间止损 / 硬止损", "平均持仓小时"),
        (
            *[
                (
                    label, str(legs[key]["n_trades"]), orr.fmt(legs[key]["win_rate"], 2, pct=True), orr.fmt(legs[key]["profit_factor"], 2),
                    orr.fmt(legs[key]["sum_price_pnl"], 2, pct=True), orr.fmt(legs[key]["sum_funding_pnl"], 2, pct=True),
                    orr.fmt(legs[key]["sum_fees"], 2, pct=True), orr.fmt(legs[key]["sum_net_pnl"], 2, pct=True),
                    f"{legs[key]['n_exit_tp']} / {legs[key]['n_exit_time']} / {legs[key]['n_exit_stop']}", orr.fmt(legs[key]["avg_holding_hours"], 1),
                )
                for label, key in ((long_label, "long"), ("空头腿（机制 B 拥挤过热）", "short"))
            ],
        ),
        note="多头腿 = 机制 A，空头腿 = 机制 B；只做多的配置（allow_short = false）没有空头腿。单位为初始净值。",
    )
    lev = summary["leverage"]
    account_section = orr.Section(
        "杠杆与波动率缩放（基准成本档）",
        ("项目", "取值"),
        _two_column([
            ("有新开仓的决策点：已有持仓 + 本批新开仓的名义杠杆最大值", lev["max_alloc_gross_leverage"]),
            ("逐小时盯市名义杠杆：最高 / 平均", f"{orr.fmt(lev['max_mtm_gross_leverage'], 4)} / {orr.fmt(lev['avg_gross_leverage'], 4)}"),
            ("作废的开仓指令", lev["n_expired_opens"]),
        ]),
        note=(
            f"总名义杠杆上限 = {params.sizing.max_gross_leverage:g} × s_vol(t)，s_vol 取 [{params.sizing.vol_scale_min:g}, "
            f"{params.sizing.vol_scale_max:g}]、目标年化波动 {params.sizing.vol_target_ann:.0%}（最近 {params.sizing.vol_lookback_days} 个完整日的日收益）。"
        ),
    )
    yearly = yearly_section(summary)
    symbols = orr.Section(
        f"逐币贡献（净损益最高的前 {TOP_ROWS} 个，基准成本档）",
        ("合约", "交易笔数", "多头笔数", "价格损益", "资金费率收支", "手续费", "累计净损益", "胜率", "平均持仓小时"),
        tuple(
            (
                row["symbol"], str(row["n_trades"]), str(row["n_long"]), orr.fmt(row["sum_price_pnl"], 2, pct=True),
                orr.fmt(row["sum_funding_pnl"], 2, pct=True), orr.fmt(row["sum_fees"], 2, pct=True), orr.fmt(row["sum_net_pnl"], 2, pct=True),
                orr.fmt(row["win_rate"], 1, pct=True), orr.fmt(row["avg_holding_hours"], 1),
            )
            for row in summary["symbols"]
        ),
        note="只计已平仓的记录；单位为初始净值，+ 为收入。",
    )
    pools = orr.Section(
        f"月度 Top {params.universe.top_n} 币池（按 ADV 降序；单位亿美元）",
        ("月初", "成员", "ADV"),
        tuple(
            (row["month_start"][:7], ", ".join(symbol.split("/")[0] for symbol in row["symbols"]), " / ".join(f"{v / 1e8:.1f}" for v in row["adv_usd"]))
            for row in summary["pools"]
        ),
        note=(
            f"每月只按月初前 30 天历史上 ADV ≥ {params.universe.min_adv_usd / 1e8:g} 亿、上市满 {params.universe.min_list_bars // 24} 天、"
            f"K 线缺线率 ≤ {params.universe.max_kline_missing:.0%}、metrics 缺线率 ≤ {params.universe.max_metrics_missing:.0%} 筛选，"
            f"取前 {params.universe.top_n}；掉出币池的已持仓不强平，只是当月不能新开仓。"
        ),
    )
    sections = [performance, stress, trades, exit_section, leg_section, account_section, yearly, symbols, pools]
    if summary.get("timing"):  # 阶段八：纯大盘择时（btc_eth_breadth 模式才多这一节）
        sections.append(timing_section(summary["timing"]))
    if summary.get("spot_absorb"):  # 阶段八：机制 A 的现货承接过滤（开关打开才多这一节）
        sections.append(spot_absorb_section(summary["spot_absorb"], params))
    if summary.get("concentration"):
        sections.append(concentration_section(summary["concentration"]))
    acceptance = summary["acceptance"]
    sections.append(orr.Section(
        "Gate 3 门槛对照（基准成本档，docs/PHASE6_TRI_PILLAR_SPEC.md 第 5 节）",
        ("门槛", "结果", "备注"),
        (
            (f"3 年样本外净夏普 ≥ {SHARPE_FLOOR:g}", "通过" if acceptance["sharpe_ge_1.5"] else "未通过", f"净夏普 {orr.fmt(m['sharpe'], 2)}"),
            (
                f"最大回撤 ≤ {abs(MAX_DRAWDOWN_FLOOR):.0%}", "通过" if acceptance["max_drawdown_within_20pct"] else "未通过",
                f"最大回撤 {orr.fmt(m['max_drawdown'], 2, pct=True)}",
            ),
            ("Gate 3（上两项同时满足）", "通过" if acceptance["passed"] else "未通过", "单支柱 O1 / O2 只作对照，Gate 3 的判定对象是 T1 / T2"),
        ),
    ))
    return tuple(sections)


def summary_row(row: dict[str, Any], label: str | None = None) -> tuple[str, ...]:
    """成本档一行的表格单元。"""
    name = label or f"{row['cost_one_way']:.4%}"
    return (
        name, orr.fmt(row["cost_one_way"], 4, pct=True), orr.fmt(row["fee_taker_one_way"], 4, pct=True),
        orr.fmt(row["total_return"], 2, pct=True), orr.fmt(row["ann_return"], 2, pct=True), orr.fmt(row["ann_vol"], 2, pct=True),
        orr.fmt(row["sharpe"], 2), orr.fmt(row["max_drawdown"], 2, pct=True), orr.fmt(row["calmar"], 2),
        str(row["n_trades"]), f"{row['n_trades_long']} / {row['n_trades_short']}",
    )


def yearly_section(summary: dict[str, Any]) -> orr.Section:
    """分年度净值倍数与多空分腿净损益（基准成本档），末行给全期。"""
    m = summary["metrics"]
    rows = [
        (
            row["period"], str(row["n_days"]), f"{row['nav']:.4f}x", str(row["n_trades"]), orr.fmt(row["long_net_pnl"], 2, pct=True),
            orr.fmt(row["short_net_pnl"], 2, pct=True), orr.fmt(row["win_rate"], 1, pct=True),
        )
        for row in summary["yearly"]
    ]
    legs = summary["legs"]
    rows.append((
        "全期", str(m["n_days"]), f"{1.0 + (m['total_return'] or 0.0):.4f}x", str(summary["trades"]["n_trades"]),
        orr.fmt(legs["long"]["sum_net_pnl"], 2, pct=True), orr.fmt(legs["short"]["sum_net_pnl"], 2, pct=True),
        orr.fmt(summary["trades"]["win_rate"], 1, pct=True),
    ))
    return orr.Section(
        "分年度净值倍数与多空分腿净损益（基准成本档）", ("区间", "天数", "净值倍数", "已平仓笔数", "多头腿净损益", "空头腿净损益", "胜率"), tuple(rows),
        note="倍数 = 区间末权益 / 区间首权益（首年年初取初始净值）；分腿净损益按离场年份归集，单位为初始净值（不是年初净值）。",
    )


def timing_section(audit: dict[str, Any]) -> orr.Section:
    """阶段八纯大盘择时（``rules.timing_mode: btc_eth_breadth``）的诊断小节（基准成本档，择时逐笔只计已平仓）。"""

    def pct(value: Any) -> str:
        return orr.fmt(value, 2, pct=True)

    rows = [
        ("择时名单 / 触发门槛（当月币池内满足机制 A 的合约数 ≥）", f"{' / '.join(s.split('/')[0] for s in audit['timing_symbols'])} / {audit['min_breadth']}"),
        ("4H 决策点数 / 其中同步出清广度达标的", f"{audit['n_decisions']} / {audit['n_timing_triggers']}"),
        ("达标决策点占比", orr.fmt(audit["trigger_share"], 2, pct=True)),
        ("同步出清广度最大值", str(audit["max_breadth"])),
        ("择时开仓：已平仓笔数", str(audit["n_trades"])),
        ("择时开仓：胜率 / 盈亏比 / 平均盈利 ÷ 平均亏损绝对值", f"{pct(audit['win_rate'])} / {orr.fmt(audit['profit_factor'], 2)} / {orr.fmt(audit['payoff_ratio'], 2)}"),
        ("择时开仓：平均持仓小时", orr.fmt(audit["avg_holding_hours"], 1)),
        ("择时开仓：离场 止盈 / 时间止损 / 硬止损", f"{audit['n_exit_tp']} / {audit['n_exit_time']} / {audit['n_exit_stop']}"),
        ("择时开仓：价格损益 / 资金费率收支 / 手续费 / 净损益", f"{pct(audit['sum_price_pnl'])} / {pct(audit['sum_funding_pnl'])} / {pct(audit['sum_fees'])} / {pct(audit['sum_net_pnl'])}"),
        *[
            (
                f"{row['symbol'].split('/')[0]}：笔数 / 胜率 / 净损益 / 其中硬止损",
                f"{row['n_trades']} / {pct(row['win_rate'])} / {pct(row['sum_net_pnl'])} / {row['n_exit_stop']}",
            )
            for row in audit["by_symbol"]
        ],
    ]
    return orr.Section(
        "阶段八 · 纯大盘择时（同步出清达标后只买择时名单，基准成本档）", ("项目", "取值"), tuple(rows),
        note=(
            "同步出清广度 = 当月币池内恰在此刻闭合的 4H 柱满足机制 A 全部条件的合约数（只看信号，不论是否已持仓、是否在冷静期）；"
            "不足门槛的决策点不在任何合约上开新仓，已持仓照常管理。择时开仓用择时合约自己的 ATR20 定仓与硬止损、EMA20 止盈、72h 时间止损。"
            "损益单位为初始净值。"
        ),
    )


def spot_absorb_section(audit: dict[str, Any], params: OiParams) -> orr.Section:
    """阶段八机制 A 现货承接过滤（``rules.require_spot_absorb``）的诊断小节（基准成本档）。"""
    match = audit["match"]
    spec = params.spot_match
    rows = [
        ("机制 A 入场信号数（当月币池内空仓的合约上）", str(audit["n_signal_long"])),
        ("被现货承接过滤拦下的信号数 / 占比", f"{audit['n_blocked_spot']} / {orr.fmt(audit['blocked_share'], 2, pct=True)}"),
        ("其中该柱现货缺失（无匹配对或 4H 内有效小时不足）", str(audit["n_blocked_spot_missing"])),
        ("价格比校验：窗口（小时）/ 区间", f"{spec.window_bars} / [{spec.ratio_min:g}, {spec.ratio_max:g}]"),
    ]
    if match:
        rows.append((
            "永续 → 现货匹配：配对数 / 其中带 1000 倍或 100 万倍乘数 / 涉及合约数 / 月数",
            f"{match['n_pairs']} / {match['n_multiplier_pairs']} / {match['n_symbols']} / {match['n_months']}",
        ))
        rows.append((
            "已匹配配对的价格比中位数：最小 / 最大",
            f"{orr.fmt(match['ratio_median_min'], 4)} / {orr.fmt(match['ratio_median_max'], 4)}",
        ))
    return orr.Section(
        "阶段八 · 机制 A 的现货主动承接过滤（基准成本档）", ("项目", "取值"), tuple(rows),
        note=(
            "机制 A 通过后另要求信号柱上现货 spot_delta_ratio > 0（现货 4H 柱 (2 × 主动买入成交额 − 成交额) / 成交额，柱闭合时才可见）；"
            "等于 0、为负或该柱现货缺失都不开仓。永续 → 现货的匹配只用于取现货数据，不改币池。"
        ),
    )


def concentration_section(audit: dict[str, Any]) -> orr.Section:
    """单币利润集中度审计小节。"""
    top = audit["top_symbol"]
    rows = [
        ("已平仓合约数 / 记录数", f"{audit['n_symbols']} / {audit['n_trades']}"),
        ("已平仓累计净损益", orr.fmt(audit["sum_net_pnl"], 2, pct=True)),
        ("盈利合约净损益合计 / 亏损合约净损益合计", f"{orr.fmt(audit['gross_profit'], 2, pct=True)} / {orr.fmt(audit['gross_loss'], 2, pct=True)}"),
    ]
    if top:
        rows += [
            (f"净利最大的合约：{top['symbol']}", f"{top['n_trades']} 笔，累计净损益 {orr.fmt(top['sum_net_pnl'], 2, pct=True)}"),
            ("最大单币占全部净利", orr.fmt(top["share_of_net"], 2, pct=True)),
            ("最大单币占盈利合约净利合计", orr.fmt(top["share_of_gross_profit"], 2, pct=True)),
        ]
    rows.append(("前 5 个合约占盈利合约净利合计", orr.fmt(audit["top5_symbols_share_of_gross_profit"], 2, pct=True)))
    trade = audit["top_trade"]
    if trade:
        rows += [
            (
                "净利最大的单笔",
                f"{trade['symbol']} · {orr.fmt(trade['net_pnl'], 2, pct=True)} · 占全部净利 {orr.fmt(trade['share_of_net'], 2, pct=True)}",
            ),
            ("前 5 笔占全部净利", orr.fmt(audit["top5_trades_share_of_net"], 2, pct=True)),
        ]
    if audit["min_listing_days_at_entry"] is not None:
        rows.append((
            "开仓时距首根 K 线天数：最小 / 中位", f"{audit['min_listing_days_at_entry']:.0f} / {orr.fmt(audit['median_listing_days_at_entry'], 0)}",
        ))
    return orr.Section(
        "利润集中度审计（全部已平仓记录，基准成本档）", ("项目", "取值"), tuple(rows),
        note="占比的分母是全部已平仓净损益（或盈利合约净损益合计）；净损益合计不为正时占比记为 -。",
    )


def _clock(iso: str) -> str:
    """ISO 时间串 → ``YYYY-MM-DD HH:MM``。"""
    return iso[:16].replace("T", " ")


RESEARCH_WINDOW_START = datetime(2023, 12, 1, tzinfo=UTC)  # 阶段八 P0-05：历史研究对照窗，自阶段八起在报告抬头注明
RESEARCH_WINDOW_END = datetime(2026, 11, 30, 23, tzinfo=UTC)
RESEARCH_WINDOW_FROM_PHASE = 8  # run_id 按仓库约定形如 p8_*、p9_* …，取其中的阶段号
RESEARCH_WINDOW_NOTE = (
    "历史研究对照窗（P0-05：2023-12 ~ 2026-11 已被前七阶段反复检视，不再视为未见样本外；本报告的结论只是研究对照，"
    "假说的最终裁决留待 2026-12 之后的新增前向数据）"
)


def research_window_note(summary: dict[str, Any]) -> str | None:
    """阶段八及以后的正式运行，样本外窗口碰到「历史研究对照窗」时，返回报告抬头用的窗口性质说明。

    冒烟（合成行情）、更早阶段的运行与完全落在对照窗之后的窗口返回 None。只影响 Markdown 报告的抬头：汇总 JSON 与任何计算都不变。
    """
    if summary.get("smoke"):
        return None
    phase = re.match(r"p(\d+)_", str(summary.get("run_id") or ""))
    if phase is None or int(phase.group(1)) < RESEARCH_WINDOW_FROM_PHASE:
        return None
    start = datetime.fromisoformat(str(summary["window"]["oos_start"]))
    end = datetime.fromisoformat(str(summary["window"]["oos_end"]))
    return RESEARCH_WINDOW_NOTE if start <= RESEARCH_WINDOW_END and end >= RESEARCH_WINDOW_START else None


def summary_markdown(summary: dict[str, Any], params: OiParams) -> str:
    if summary.get("smoke"):
        data_line = "**合成行情（冒烟测试，指标无实际意义）**"
    else:
        data = summary["data"]
        data_line = (
            f"永续 `{data['source']}` {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 个合约，"
            f"metrics `{data['metrics_source']}` {data['n_metrics_rows']:,} 行 / {data['n_metrics_symbols']} 个合约"
        )
        if "spot_source" in data:  # 阶段八：用了现货面板才多这一句
            data_line += (
                f"，现货 `{data['spot_source']}` {data['n_spot_rows']:,} 行 / {data['n_spot_symbols']} 个现货对"
            )
    window = summary["window"]
    stage = "阶段八" if summary.get("timing") or summary.get("spot_absorb") else "阶段六"
    header = [
        f"# {params.run_name} — {stage}支柱 C（OI 爆仓出清 / 拥挤反转）样本外报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 面板读取：{_clock(window['panel_start'])} ~ {_clock(window['panel_end'])} UTC；样本外窗口：{_clock(window['oos_start'])} ~ "
        f"{_clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_months']} 次月初币池刷新）。样本外起点之前的数据只作预热",
        f"- 规则：{summary['config_line']}",
        f"- 成本：永续单边 {summary['cost']['fee_one_way']:.3%}（压力测试 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}）"
        "+ 真实资金费率",
    ]
    if note := research_window_note(summary):
        header.insert(5, f"- 窗口性质：{note}")  # 紧跟「面板读取 / 样本外窗口」一行
    return orr.markdown_report(header, report_sections(summary, params))


__all__ = [
    "CONFIG_KEYS", "EXITS", "EXIT_LABELS", "LEG_KEYS", "LEVERAGE_KEYS", "OiCostParams", "OiInputs", "OiLevel", "OiParams", "PNL_KEYS",
    "REPORT_FILES", "RESEARCH_WINDOW_END", "RESEARCH_WINDOW_FROM_PHASE", "RESEARCH_WINDOW_NOTE", "RESEARCH_WINDOW_START",
    "SMOKE_METRICS_COUPLING", "SMOKE_METRICS_DECAY", "SMOKE_OOS_DAYS", "SMOKE_SYMBOLS", "SMOKE_VOLUME_SCALE", "SPOT_MATCH_FILE",
    "TOP_ROWS", "TRADE_KEYS", "build_summary", "closed_trades", "concentration_audit", "concentration_section", "config_line", "exit_breakdown",
    "leg_breakdown", "leverage_statistics", "listing_table", "load_oi_params", "make_quiet_console", "pnl_breakdown", "pool_history",
    "prepare_oi_inputs", "report_sections", "research_window_note", "resolved_params", "run_oi_level", "run_oi_levels", "run_phase6_oirev",
    "save_outputs",
    "save_report", "spot_absorb_audit", "spot_absorb_section", "spot_used", "summary_markdown", "summary_row", "symbol_contributions",
    "timing_audit", "timing_section", "timing_used", "trade_statistics", "universe_reasons", "yearly_section", "yearly_table",
]
