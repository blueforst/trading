"""【实验层 · 阶段五支柱 B】端到端编排：永续 / 现货面板 → 月度 Top 15 套利池 → 逐小时 Delta 中性套利账本（四档成本
+ 小资金 Maker 专项档）→ 指标与报告。

脚本入口见 ``scripts/run_phase5_carry.py``。全部口径来自锁定配置 ``configs/carry/*.yaml``（常数即规格书事前锁定的值），
本模块只负责把各步串起来并落盘报告，不提供任何调参入口。统一账户组合层（``src/portfolio/``）复用这里的
:func:`prepare_carry_inputs` 与各统计函数，保证单支柱与双支柱用的是同一份套利池与同一段行情。

产物分两处：
* ``outputs/<run_id>/``（不入库）：逐小时账本、日净值（各成本档 + Maker 档）、逐配对记录、逐腿成交明细、月度套利池截面；
* ``reports/carry/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。

统计口径
--------
* 绩效指标在**日权益序列**（UTC 每日 23:00）上计算，与裁判层 / 分支一同一套定义（:mod:`src.carry.metrics`）；
* 逐配对记录只计**已平仓**的（窗口末仍未平仓的按 ``is_open`` 单列，不计期末卖出的费用）；净损益
  ``net_pnl = 基差损益 + 资金费净额 − 四条腿费用``，单位是初始净值；
* 资金费率收支 ``funding_pnl`` 以 **+ 为收入、- 为付息**；期货保证金率 ``Futures_Equity / Perp_Gross_Notional``。
"""
from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from rich.console import Console

from ..config import UTC, get_section, parse_utc, repo_path_text, resolve_path
from ..data.panel_builder import read_panel
from . import backtester as cb
from . import metrics as cm
from . import report as cr
from .signals import SignalParams, build_pair_bars
from .spot_data import SMOKE_HOURS, make_synthetic_markets, pair_candidates, read_spot_panel
from .universe import CarryUniverseParams, month_starts, monthly_universes, pool_members

SHARPE_FLOOR = 1.5  # 验收门槛（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）
MAX_DRAWDOWN_FLOOR = -0.20
STAGE_P25 = "阶段二十五 Track 3：Carry 扩容跨 5 年双时代验真（纯开发窗 2021-03 ~ 2026-05）"  # 运行名以 p25_ 开头的汇总带这个阶段标签（口径 K25-12）


def _is_p25(params: CarryParams) -> bool:
    """阶段二十五的新约定（阶段标签、仓库相对路径、各成本档逐小时账本）只对运行名前缀 ``p25_`` 的运行生效；更早的运行逐字节不变。"""
    return params.run_name.startswith("p25_")


STAGE_P26 = "阶段二十六 Track 1：干净版 Carry 10% 成本回本线（纯开发窗 2021-03 ~ 2026-05）"  # 运行名以 p26_ 开头的汇总带这个阶段标签（口径 K26-16）


def _new_outputs(params: CarryParams) -> bool:
    """阶段二十五起的新产物约定（仓库相对路径、各成本档逐小时账本）：运行名前缀 ``p25_`` / ``p26_``；更早的运行逐字节不变。"""
    return params.run_name.startswith(("p25_", "p26_"))
PERP_COLUMNS: tuple[str, ...] = ("symbol", "timestamp", "open", "high", "low", "close", "funding_rate", "quote_volume")
SPOT_COLUMNS: tuple[str, ...] = ("spot_symbol", "timestamp", "open", "high", "low", "close", "quote_volume")
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
TOP_ROWS = 10  # 集中度审计与逐配对贡献表列出的行数
TRADE_KEYS: tuple[str, ...] = (
    "n_trades", "n_open_end", "win_rate", "avg_holding_hours", "median_holding_hours", "n_exit_signal", "n_exit_basis",
    "n_exit_stale", "n_halvings", "avg_weight", "one_way_traded_multiple", "monthly_one_way_turnover",
)
PNL_KEYS: tuple[str, ...] = (
    "sum_basis_pnl", "sum_funding_pnl", "sum_fees_spot", "sum_fees_perp", "sum_fees", "sum_net_pnl", "open_net_pnl_end",
    "open_funding_pnl_end", "funding_over_gross_pnl", "sum_basis_pnl_all", "sum_funding_pnl_all", "sum_fees_all", "sum_net_pnl_all",
)
ACCOUNT_KEYS: tuple[str, ...] = (
    "min_margin_ratio", "avg_margin_ratio", "margin_guard_hours", "n_halvings", "avg_spot_utilization",
    "max_spot_utilization", "max_perp_gross_leverage", "min_futures_equity", "min_equity", "max_balance_sheet_error",
)
COST_KEYS: tuple[str, ...] = ("fee_perp_one_way", "fee_spot_one_way", "fee_perp_taker_one_way", "fee_spot_taker_one_way")
CONFIG_KEYS: tuple[str, ...] = ("run", "data", "universe", "signals", "rules", "account", "cost")  # 支柱 B 配置允许出现的顶层段


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MakerTier:
    """小资金 Maker 调仓专项档（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）：常规调仓永续 0.03% / 现货 0.075%，紧急平仓 0.08% / 0.10%。"""

    perp_one_way: float = 0.0003
    spot_one_way: float = 0.00075
    perp_taker_one_way: float = 0.0008
    spot_taker_one_way: float = 0.0010

    def __post_init__(self) -> None:
        if min(self.perp_one_way, self.spot_one_way, self.perp_taker_one_way, self.spot_taker_one_way) < 0:
            raise ValueError("Maker 专项档的费率必须 >= 0")


@dataclass(frozen=True)
class CarryCostParams:
    """成本段：基准档与压力档的永续单边费率，现货单边 = ``spot_fee_multiple × fee_perp_one_way``（规格书锁定 1.25）。"""

    fee_perp_one_way: float = 0.0008
    spot_fee_multiple: float = 1.25
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker: MakerTier | None = None  # None = 不跑 Maker 专项档

    def __post_init__(self) -> None:
        if self.fee_perp_one_way < 0 or any(level < 0 for level in self.stress_levels):
            raise ValueError("费率必须 >= 0")
        if self.spot_fee_multiple <= 0:
            raise ValueError("spot_fee_multiple 必须 > 0")

    @property
    def all_levels(self) -> tuple[float, ...]:
        """基准成本与压力档的并集（升序）。"""
        return tuple(sorted({self.fee_perp_one_way, *self.stress_levels}))

    def at(self, level: float) -> cb.CarryCost:
        """某一档永续单边费率下的四腿费率（现货按倍数联动，紧急平仓与常规档相同）。"""
        return cb.CarryCost(fee_perp_one_way=level, spot_fee_multiple=self.spot_fee_multiple)

    @property
    def maker_cost(self) -> cb.CarryCost | None:
        """Maker 专项档的四腿费率：常规调仓与紧急平仓的费率分别给定，现货与永续不再是 1.25 倍关系。"""
        maker = self.maker
        if maker is None:
            return None
        return cb.CarryCost(
            fee_perp_one_way=maker.perp_one_way, spot_fee_multiple=self.spot_fee_multiple,
            fee_perp_taker_one_way=maker.perp_taker_one_way, fee_spot_one_way=maker.spot_one_way,
            fee_spot_taker_one_way=maker.spot_taker_one_way,
        )


@dataclass(frozen=True)
class CarryParams:
    run_id: str
    run_name: str
    seed: int
    output_dir: Path  # 全部产物（明细 + 汇总），不入库
    reports_dir: Path  # 只存运行汇总，随代码入库
    perp_panel_dir: Path
    spot_panel_dir: Path
    panel_start: datetime  # 面板读取起点（上市天数与 30 日 ADV 预热）
    panel_end: datetime  # 面板读取终点（含）
    oos_start: datetime  # 样本外绩效窗口起点
    oos_end: datetime  # 样本外绩效窗口终点（含，最后一根 1H K 线的开盘时间）
    smoke_warmup_days: int  # 冒烟模式：合成面板起点到样本外起点的预热天数
    btc_symbol: str
    periods_per_year: int
    universe: CarryUniverseParams
    signals: SignalParams
    rules: cb.CarryRules
    account: cb.AccountParams
    cost: CarryCostParams
    audit_concentration: bool  # 是否输出逐配对利润集中度审计
    audit_by_year: bool = False  # 阶段七：是否输出分年度明细（开仓段数、平均持仓、资金费与费用、现货占用率）

    @property
    def n_months(self) -> int:
        """样本外窗口覆盖的自然月数（套利池刷新次数）。"""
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


def load_carry_params(cfg: dict[str, Any], *, run_id: str | None = None) -> CarryParams:
    """把 YAML 配置解析成参数对象（各数据类的构造函数负责校验）。"""
    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:  # 分支配置里不得出现 macro 段或任何改写数据口径的键
        raise ValueError(f"配置顶层含 CarryParams 不认识的段: {unknown}")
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
    name = str(run.get("name", "p5_carry"))
    return CarryParams(
        run_id=run_id or f"{name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        run_name=name,
        seed=int(run.get("seed", 42)),
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports/carry")),
        perp_panel_dir=resolve_path(data.get("perp_panel_dir", "data/panel")),
        spot_panel_dir=resolve_path(data.get("spot_panel_dir", "data/spot_panel")),
        panel_start=panel_start,
        panel_end=panel_end,
        oos_start=oos_start,
        oos_end=oos_end,
        smoke_warmup_days=int(data.get("smoke_warmup_days", 200)),
        btc_symbol=str(data.get("btc_symbol", "BTC/USDT:USDT")),
        periods_per_year=int(data.get("periods_per_year", 365)),
        universe=CarryUniverseParams(**_section(CarryUniverseParams, cfg.get("universe"))),
        signals=SignalParams(**_section(SignalParams, cfg.get("signals"))),
        rules=cb.CarryRules(**_section(cb.CarryRules, cfg.get("rules"))),
        account=cb.AccountParams(**_section(cb.AccountParams, cfg.get("account"))),
        cost=CarryCostParams(
            **_section(CarryCostParams, cost_mapping), maker=MakerTier(**_section(MakerTier, maker)) if maker else None
        ),
        audit_concentration=bool(run.get("audit_concentration", False)),
        audit_by_year=bool(run.get("audit_by_year", False)),
    )


def config_line(params: CarryParams) -> str:
    """关键规则摘要，如 ``8H · Top 15 套利池 · 最多 5 对 × 12% · 现货上限 60% · 上市满 180 天``；启用基差锚定定价时另附。"""
    rules = params.rules
    line = (
        f"{rules.eval_hours}H · Top {params.universe.top_n} 套利池 · 最多 {rules.max_positions} 对 × "
        f"{rules.pair_spot_weight:.0%} · 现货上限 {rules.max_total_spot_weight:.0%} · 上市满 {params.universe.min_list_bars // 24} 天"
    )
    if rules.suspended_perp_pricing != cb.LAST_CLOSE:
        line += " · 停牌腿基差锚定定价"
    if rules.idle_tier:  # 阶段二十七 Track 3：闲置保证金机会型副档打开时才写（关闭时逐字节不变）
        line += (
            f" · 闲置保证金机会型副档 ≥{rules.idle_entry_ann_fund:.0%}（已持永续杠杆 ≤{rules.idle_max_perp_leverage:.2f}× 且现货占用 < "
            f"{rules.idle_max_spot_weight:.0%} 时放行，现货封顶 {rules.idle_max_spot_weight:.0%}，7 日离场线 {rules.idle_exit_ann_fund_7d:.0%}）"
        )
    return line


def resolved_params(params: CarryParams) -> dict[str, Any]:
    """Carry 解析后的全部参数（配置快照的 ``resolved``）：阶段七的可选字段取默认值时不写，阶段五 / 六配置的快照逐字节不变。"""
    resolved = cr.yamlable(asdict(params))
    if resolved["rules"]["suspended_perp_pricing"] == cb.LAST_CLOSE:
        del resolved["rules"]["suspended_perp_pricing"]
    if not resolved["audit_by_year"]:
        del resolved["audit_by_year"]
    if not params.rules.idle_tier:  # 阶段二十七 Track 3：四个机会型键缺省 None 时不写（阶段二十六及以前的快照逐字节不变）
        for key in cb.IDLE_RULE_KEYS:
            del resolved["rules"][key]
    return resolved


def make_quiet_console() -> Console:
    """不向终端输出的 console（库函数内部的进度信息缺省丢弃）。"""
    return Console(file=io.StringIO(), width=220)


# --------------------------------------------------------------------------------------
# 输入：套利池与两条腿的行情
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CarryInputs:
    pairs_all: pl.DataFrame  # 静态候选配对（永续与现货都存在的全部配对）
    universes: pl.DataFrame  # 逐月截面（POOL_SCHEMA）
    pools: dict[datetime, list[str]]  # month_start -> 当月套利池的永续合约
    bars: cb.PairBars  # 只铺样本外窗口内进过套利池的配对
    btc_ret: pl.DataFrame

    @property
    def n_pairs_traded(self) -> int:
        return int(self.bars.n_pairs)


def prepare_carry_inputs(
    perp: pl.DataFrame, spot: pl.DataFrame, params: CarryParams, *, console: Console | None = None
) -> CarryInputs:
    """永续 / 现货面板 → 月度套利池与配对行情。配对行情只铺样本外窗口内进过套利池的配对（引擎只给池内配对开仓）。"""
    con = console or make_quiet_console()
    pairs_all = pair_candidates(perp["symbol"].unique().to_list(), spot["spot_symbol"].unique().to_list())
    con.print(
        f"      静态候选配对 {pairs_all.height} 个（永续面板 {perp['symbol'].n_unique()} 个合约 × "
        f"现货面板 {spot['spot_symbol'].n_unique()} 个现货对）"
    )
    universes = monthly_universes(perp, spot, pairs_all, params.oos_start, params.oos_end, params.universe)
    pools = pool_members(universes, params.universe.top_n)
    members = sorted({symbol for group in pools.values() for symbol in group})
    pairs = pairs_all.filter(pl.col("perp_symbol").is_in(members))
    bars = build_pair_bars(perp, spot, pairs, params.oos_start, params.oos_end, params.signals)
    btc_ret = cm.btc_daily_returns(perp, params.btc_symbol, params.oos_start, params.oos_end)
    return CarryInputs(pairs_all=pairs_all, universes=universes, pools=pools, bars=bars, btc_ret=btc_ret)


# --------------------------------------------------------------------------------------
# 逐项分析
# --------------------------------------------------------------------------------------
def closed_trades(trades: pl.DataFrame) -> pl.DataFrame:
    """已平仓的逐配对记录（窗口末仍未平仓的除外）。"""
    return trades.filter(~pl.col("is_open")) if trades.height else trades


def _mean(series: pl.Series) -> float | None:
    return cr.finite(series.mean()) if series.len() else None


def _median(series: pl.Series) -> float | None:
    return cr.finite(series.median()) if series.len() else None


def carry_statistics(trades: pl.DataFrame, ledger: pl.DataFrame, *, n_months: int, initial_equity: float) -> dict[str, Any]:
    """逐配对统计：笔数、胜率、持仓时长、退出方式、保证金减半与换手。"""
    closed = closed_trades(trades)
    n = closed.height
    net = closed["net_pnl"] if n else pl.Series("net_pnl", [], dtype=pl.Float64)
    hours = closed["holding_hours"] if n else pl.Series("holding_hours", [], dtype=pl.Float64)
    traded = (
        float((ledger["carry_traded"] / ledger["equity"].shift(1).fill_null(initial_equity)).sum()) if ledger.height else float("nan")
    )

    def count(reason: str) -> int:
        return int((closed["exit_reason"] == reason).sum()) if n else 0

    return {
        "n_trades": n,
        "n_open_end": int(trades["is_open"].sum()) if trades.height else 0,
        "win_rate": float((net > 0).mean()) if n else None,
        "avg_holding_hours": _mean(hours),
        "median_holding_hours": _median(hours),
        "n_exit_signal": count(cb.EXIT_SIGNAL),
        "n_exit_basis": count(cb.EXIT_BASIS),
        "n_exit_stale": count(cb.EXIT_STALE),
        "n_halvings": int(closed["n_halvings"].sum()) if n else 0,
        "avg_weight": _mean(closed["weight"]) if n else None,
        "one_way_traded_multiple": traded,  # 四条腿成交额 / 成交前一小时权益 之和
        "monthly_one_way_turnover": traded / n_months if n_months else None,
    }


def yearly_detail(ledger: pl.DataFrame, trades: pl.DataFrame) -> list[dict[str, Any]]:
    """分年度明细（阶段七 ``run.audit_by_year``）：按开仓时刻所在年度统计开仓段数与这些配对的平均持仓，另计当年的
    已平仓段数、资金费率收支、四腿费用与现货占用率（账本的流量列是逐小时流量，按年直接求和；单位为初始净值）。"""
    if ledger.height == 0:
        return []
    frame = ledger.with_columns(_year=pl.col("timestamp").dt.year(), _fees=pl.col("carry_fees_spot") + pl.col("carry_fees_perp"))
    empty = pl.Series([], dtype=pl.Int32)
    entry_year = trades["entry_time"].dt.year() if trades.height else empty
    exit_year = trades["exit_time"].dt.year() if trades.height else empty
    rows: list[dict[str, Any]] = []
    for (year,), part in frame.group_by("_year", maintain_order=True):
        entered = trades.filter(entry_year == year)
        hours = entered["holding_hours"] if entered.height else pl.Series([], dtype=pl.Float64)
        rows.append({
            "year": int(year),
            "n_hours": int(part.height),  # 该年度在账本里的小时数（跨年度合计时给平均现货占用率做权重）
            "n_entries": entered.height,
            "n_exits": trades.filter((exit_year == year) & ~pl.col("is_open")).height,
            "avg_holding_hours": _mean(hours) if hours.len() else None,
            "avg_holding_days": _mean(hours / 24.0) if hours.len() else None,
            "avg_spot_utilization": _mean(part["spot_weight"]),
            "max_spot_utilization": cr.finite(part["spot_weight"].max()),
            "sum_funding_pnl": float(part["carry_funding_pnl"].sum()),
            "sum_fees": float(part["_fees"].sum()),
        })
    return rows


def pnl_breakdown(trades: pl.DataFrame) -> dict[str, Any]:
    """损益来源拆解（初始净值单位）：已平仓的基差损益、资金费净额、现货与永续费用、净损益，另列期末未平仓的浮动。"""
    closed = closed_trades(trades)
    opened = trades.filter(pl.col("is_open")) if trades.height else trades

    def total(frame: pl.DataFrame, *columns: str) -> float:
        return float(sum(float(frame[column].sum()) for column in columns)) if frame.height else 0.0

    basis = total(closed, "spot_pnl", "perp_pnl")
    funding = total(closed, "funding_pnl")
    fees = total(closed, "fee_spot_open", "fee_spot_close", "fee_perp_open", "fee_perp_close")
    net = total(closed, "net_pnl")
    gross = basis + funding
    return {
        "sum_basis_pnl": basis,
        "sum_funding_pnl": funding,
        "sum_fees_spot": total(closed, "fee_spot_open", "fee_spot_close"),
        "sum_fees_perp": total(closed, "fee_perp_open", "fee_perp_close"),
        "sum_fees": fees,
        "sum_net_pnl": net,
        "open_net_pnl_end": total(opened, "net_pnl"),
        "open_funding_pnl_end": total(opened, "funding_pnl"),
        "funding_over_gross_pnl": funding / gross if gross > 0.0 else None,  # 资金费收入 / 费前损益
        # 以下四项把期末未平仓的配对（含浮动）也算进来，与统一账户账本里的归因口径一致
        "sum_basis_pnl_all": basis + total(opened, "spot_pnl", "perp_pnl"),
        "sum_funding_pnl_all": funding + total(opened, "funding_pnl"),
        "sum_fees_all": fees + total(opened, "fee_spot_open", "fee_spot_close", "fee_perp_open", "fee_perp_close"),
        "sum_net_pnl_all": net + total(opened, "net_pnl"),
    }


def account_statistics(ledger: pl.DataFrame, counts: dict[str, int]) -> dict[str, Any]:
    """账户层面的全程极值：期货保证金率、现货占用、永续名义杠杆与权益低点。"""
    if ledger.height == 0:
        return dict.fromkeys(ACCOUNT_KEYS)
    held = ledger.filter(pl.col("perp_gross_notional") > 0.0)
    error = (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max()
    return {
        "min_margin_ratio": cb.min_margin_ratio(ledger),
        "avg_margin_ratio": _mean(held["margin_ratio"]),
        "margin_guard_hours": int(ledger["margin_guard"].sum()),
        "n_halvings": int(counts.get("n_halvings", 0)),
        "avg_spot_utilization": _mean(ledger["spot_weight"]),
        "max_spot_utilization": cr.finite(ledger["spot_weight"].max()),
        "max_perp_gross_leverage": cr.finite((ledger["perp_gross_notional"] / ledger["equity"]).max()),
        "min_futures_equity": cr.finite(ledger["futures_equity"].min()),
        "min_equity": cr.finite(ledger["equity"].min()),
        "max_balance_sheet_error": float(error),  # |Total_Equity − (USDT_Cash + Spot_MV + Perp_UPnL)| 的最大值
    }


def concentration_audit(
    trades: pl.DataFrame,
    symbol: str = "perp_symbol",
    *,
    listing: pl.DataFrame | None = None,
    top: int = TOP_ROWS,
) -> dict[str, Any]:
    """单币（单配对）利润集中度审计：按 ``symbol`` 列汇总**全部**已平仓记录，另列净损益最大的几笔。

    ``share_of_net`` = 该标的（或该笔）的净损益 / 全部已平仓净损益（合计不为正时为 None）；
    ``share_of_gross_profit`` = 该标的的净损益 / 各标的净损益中正部分的合计。``listing`` 是 ``(symbol, first_ts)`` 表
    （各标的的首根 K 线时间），给出时另报开仓时距上市天数的最小值 / 中位数，用来核对“剔除 180 天内次新币”是否生效。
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
    by_symbol = closed.group_by(symbol).agg(
        n_trades=pl.len(),
        sum_net_pnl=pl.col("net_pnl").sum(),
        win_rate=(pl.col("net_pnl") > 0).mean(),
        avg_holding_hours=pl.col("holding_hours").mean(),
        first_entry=pl.col("entry_time").min(),
        last_exit=pl.col("exit_time").max(),
    ).sort(["sum_net_pnl", symbol], descending=[True, False])
    nets = by_symbol["sum_net_pnl"].to_numpy().astype(float)
    gross_profit = float(nets[nets > 0].sum())
    top_symbol = by_symbol.row(0, named=True)
    top5 = float(nets[:5].sum())
    listing_days = pl.Series("_days", [], dtype=pl.Float64)
    if listing is not None and listing.height:
        joined = closed.select(symbol, "entry_time").join(listing.rename({listing.columns[1]: "_first"}), on=symbol, how="inner")
        if joined.height:
            listing_days = (joined["entry_time"] - joined["_first"]).dt.total_hours() / 24.0
    top_trades = closed.with_columns(share.alias("share_of_net")).select(
        symbol, "entry_time", "exit_time", "exit_reason", "holding_hours", "net_pnl", "share_of_net"
    ).sort("net_pnl", descending=True).head(top)
    top5_trades = float(top_trades["net_pnl"].head(5).sum())
    return {
        "n_symbols": int(by_symbol.height),
        "n_trades": int(closed.height),
        "sum_net_pnl": total_net,
        "gross_profit": gross_profit,
        "gross_loss": float(nets[nets < 0].sum()),
        "top_symbol": {
            "symbol": top_symbol[symbol], "sum_net_pnl": float(top_symbol["sum_net_pnl"]), "n_trades": int(top_symbol["n_trades"]),
            "share_of_net": float(top_symbol["sum_net_pnl"]) / total_net if total_net > 0.0 else None,
            "share_of_gross_profit": float(top_symbol["sum_net_pnl"]) / gross_profit if gross_profit > 0.0 else None,
        },
        "top5_symbols_share_of_gross_profit": top5 / gross_profit if gross_profit > 0.0 else None,
        "top_trade": top_trades.row(0, named=True),
        "top5_trades_share_of_net": top5_trades / total_net if total_net > 0.0 else None,
        "top_symbols": by_symbol.head(top).to_dicts(),
        "top_trades": top_trades.to_dicts(),
        "min_listing_days_at_entry": cr.finite(listing_days.min()) if listing_days.len() else None,
        "median_listing_days_at_entry": _median(listing_days) if listing_days.len() else None,
    }


def symbol_contributions(trades: pl.DataFrame, *, top: int = TOP_ROWS) -> list[dict[str, Any]]:
    """逐配对贡献：各配对的交易次数、基差损益、资金费净额、四腿费用与净损益（已平仓，按净损益降序）。"""
    closed = closed_trades(trades)
    if closed.height == 0:
        return []
    fees = pl.col("fee_spot_open") + pl.col("fee_spot_close") + pl.col("fee_perp_open") + pl.col("fee_perp_close")
    frame = closed.group_by("perp_symbol", "spot_symbol").agg(
        n_trades=pl.len(),
        sum_basis_pnl=(pl.col("spot_pnl") + pl.col("perp_pnl")).sum(),
        sum_funding_pnl=pl.col("funding_pnl").sum(),
        sum_fees=fees.sum(),
        sum_net_pnl=pl.col("net_pnl").sum(),
        win_rate=(pl.col("net_pnl") > 0).mean(),
        avg_holding_hours=pl.col("holding_hours").mean(),
    )
    return frame.sort(["sum_net_pnl", "perp_symbol"], descending=[True, False]).head(top).to_dicts()


def pool_history(universes: pl.DataFrame, top_n: int) -> list[dict[str, Any]]:
    """逐月套利池成员（按 min(ADV) 降序）写进汇总备查。"""
    out: list[dict[str, Any]] = []
    if universes.height == 0:
        return out
    members = universes.filter(pl.col("pool_rank") <= top_n).sort(["month_start", "pool_rank"])
    for (stamp,), part in members.group_by("month_start", maintain_order=True):
        out.append({
            "month_start": stamp.isoformat(),
            "symbols": part["perp_symbol"].to_list(),
            "spot_symbols": part["spot_symbol"].to_list(),
            "pair_adv_usd": [float(v) for v in part["pair_adv_usd"]],
        })
    return out


def universe_reasons(universes: pl.DataFrame) -> dict[str, int]:
    """全部逐月截面里各不合格原因出现的次数（合格的不计）。"""
    if universes.height == 0:
        return {}
    counts = universes.filter(pl.col("reason").is_not_null()).group_by("reason").len().sort("len", descending=True)
    return {str(reason): int(n) for reason, n in zip(counts["reason"], counts["len"], strict=True)}


def listing_table(panel: pl.DataFrame, symbol: str = "symbol") -> pl.DataFrame:
    """各标的首根有效 K 线的时间 ``(symbol, first_ts)``，供集中度审计计算开仓时距上市天数（``symbol`` 是输出里的标的列名）。"""
    return (
        panel.filter((pl.col("close") > 0) & (pl.col("quote_volume") > 0))
        .group_by(pl.col("symbol").alias(symbol))
        .agg(pl.col("timestamp").min().alias("first_ts"))
    )


# --------------------------------------------------------------------------------------
# 运行
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CarryLevel:
    """某一档费率下的一遍完整账本及其绩效指标。"""

    cost: cb.CarryCost
    tag: str  # ``"stress"``（四档成本）或 ``"maker"``（小资金 Maker 专项档）
    result: cb.CarryResult
    metrics: dict[str, Any]

    def cost_dict(self) -> dict[str, float]:
        return {
            "cost_one_way": self.cost.fee_perp_one_way, "fee_spot_one_way": self.cost.spot_one_way,
            "fee_perp_taker_one_way": self.cost.perp_taker_one_way, "fee_spot_taker_one_way": self.cost.spot_taker_one_way,
        }

    def row(self) -> dict[str, Any]:
        """成本档一行：费率 + 绩效指标 + 已平仓配对数。"""
        return {**self.cost_dict(), "tag": self.tag, **{key: self.metrics.get(key) for key in cm.PERFORMANCE_KEYS},
                "n_trades": closed_trades(self.result.trades).height}


def run_carry_level(inputs: CarryInputs, params: CarryParams, cost: cb.CarryCost, tag: str = "stress") -> CarryLevel:
    """在配对行情上用给定费率跑一遍 Delta 中性套利账本（单支柱账户）并计算绩效指标。"""
    result = cb.run_carry_backtest(inputs.bars, inputs.pools, params.rules, params.account, cost)
    return CarryLevel(cost, tag, result, evaluate_carry(result, inputs.btc_ret, periods_per_year=params.periods_per_year))


def evaluate_carry(result: cb.CarryResult, btc_ret: pl.DataFrame | None, *, periods_per_year: int = 365) -> dict[str, Any]:
    """一次套利账本的绩效指标。"""
    return cm.evaluate(
        result.timestamps, result.equity, btc_ret, initial_equity=result.initial_equity, periods_per_year=periods_per_year
    )


def run_carry_levels(inputs: CarryInputs, params: CarryParams) -> tuple[dict[float, CarryLevel], CarryLevel | None]:
    """四档成本各跑一遍完整账本，外加（配置了的话）小资金 Maker 专项档。"""
    levels = {level: run_carry_level(inputs, params, params.cost.at(level)) for level in params.cost.all_levels}
    maker_cost = params.cost.maker_cost
    maker = run_carry_level(inputs, params, maker_cost, "maker") if maker_cost is not None else None
    return levels, maker


def build_summary(
    params: CarryParams, inputs: CarryInputs, levels: dict[float, CarryLevel], data_info: dict[str, Any], elapsed_sec: float,
    maker: CarryLevel | None = None, listing: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """一次运行的汇总字典（``summary.json`` 的内容；报告与对比脚本都从它取数）。"""
    base = levels[params.cost.fee_perp_one_way]
    ledger = base.result.ledger
    n_days = int(base.metrics["n_days"])
    stats = carry_statistics(base.result.trades, ledger, n_months=params.n_months, initial_equity=params.account.initial_equity)
    pnl = pnl_breakdown(base.result.trades)
    account = account_statistics(ledger, base.result.counts)
    dates, daily = cm.daily_equity(base.result.timestamps, base.result.equity)
    sharpe, drawdown = base.metrics["sharpe"], base.metrics["max_drawdown"]
    acceptance = {
        "sharpe_ge_1.5": bool(sharpe is not None and sharpe >= SHARPE_FLOOR),
        "max_drawdown_within_20pct": bool(drawdown is not None and drawdown >= MAX_DRAWDOWN_FLOOR),
    }
    acceptance["passed"] = acceptance["sharpe_ge_1.5"] and acceptance["max_drawdown_within_20pct"]
    sizes = pl.Series([len(group) for group in inputs.pools.values()], dtype=pl.Int32)
    summary: dict[str, Any] = {
        "run_id": params.run_id,
        "run_name": params.run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "smoke": bool(data_info["smoke"]),
        "data": data_info,
        "window": {
            "panel_start": params.panel_start.isoformat(), "panel_end": params.panel_end.isoformat(),
            "oos_start": params.oos_start.isoformat(), "oos_end": params.oos_end.isoformat(),
            "n_hours": int(base.result.timestamps.len()), "n_days": n_days, "n_months": params.n_months,
            "n_pairs_traded": inputs.n_pairs_traded,
            "pool_size_min": int(sizes.min()) if len(sizes) else 0,
            "pool_size_median": float(sizes.median()) if len(sizes) else None,
            "pool_size_max": int(sizes.max()) if len(sizes) else 0,
        },
        "config_line": config_line(params),
        "cost": {
            "fee_perp_one_way": base.cost.fee_perp_one_way,
            "fee_spot_one_way": base.cost.spot_one_way,
            "fee_perp_taker_one_way": base.cost.perp_taker_one_way,
            "fee_spot_taker_one_way": base.cost.spot_taker_one_way,
            "stress_levels": list(params.cost.stress_levels),
            "all_levels": list(params.cost.all_levels),
            "maker": None if params.cost.maker is None else asdict(params.cost.maker),
        },
        "metrics": {key: base.metrics.get(key) for key in cm.PERFORMANCE_KEYS},
        "stress": [levels[level].row() for level in sorted(levels)],
        "maker_stress": None if maker is None else maker.row(),
        "trades": {key: stats.get(key) for key in TRADE_KEYS},
        "pnl": {key: pnl.get(key) for key in PNL_KEYS},
        "account": {key: account.get(key) for key in ACCOUNT_KEYS},
        "counts": dict(base.result.counts),
        "yearly": cm.yearly_multiples(dates, daily, initial_equity=params.account.initial_equity),
        "symbols": symbol_contributions(base.result.trades),
        "pools": pool_history(inputs.universes, params.universe.top_n),
        "universe_reasons": universe_reasons(inputs.universes),
        "acceptance": acceptance,
        "gates": {"gate_3": acceptance["passed"]},
        "elapsed_sec": elapsed_sec,
    }
    if params.audit_concentration:
        summary["concentration"] = concentration_audit(base.result.trades, "perp_symbol", listing=listing)
    if params.audit_by_year:  # 阶段七的可选项：未启用时键集不变
        summary["yearly_detail"] = yearly_detail(ledger, base.result.trades)
    if _is_p25(params):  # 阶段二十五：运行名前缀优先于开关，汇总带阶段标签（口径 K25-12）
        summary["stage"] = STAGE_P25
    if params.run_name.startswith("p26_"):  # 阶段二十六：运行名前缀优先于开关，汇总带阶段标签（口径 K26-16）
        summary["stage"] = STAGE_P26
    return summary


def _write_summary_files(folder: Path, params: CarryParams, summary: dict[str, Any], cfg: dict[str, Any]) -> None:
    """写运行汇总的三个文件（入库的 ``reports/carry/<run_id>/`` 与本地产物目录共用同一份）。"""
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数",
        "config": cr.yamlable(cfg),
        "resolved": resolved_params(params),
        "acceptance": summary["acceptance"],
    }
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(cr.jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(summary, params), encoding="utf-8")


def save_outputs(
    params: CarryParams, summary: dict[str, Any], cfg: dict[str, Any], levels: dict[float, CarryLevel], inputs: CarryInputs,
    maker: CarryLevel | None = None,
) -> Path:
    """把汇总与全部明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    out_dir = params.output_dir / params.run_id
    _write_summary_files(out_dir, params, summary, cfg)
    base = levels[params.cost.fee_perp_one_way]
    base.result.ledger.write_csv(out_dir / "hourly_ledger.csv")
    if _new_outputs(params):  # 阶段二十五 Track 3：其余成本档的逐小时账本也落盘（三段指标按档重新基化，口径 K25-10；阶段二十六沿用）；更早的运行产物不变
        for level in sorted(levels):
            if level != params.cost.fee_perp_one_way:
                levels[level].result.ledger.write_csv(out_dir / f"hourly_ledger_{level:.4f}.csv")
    timestamps = base.result.timestamps
    nav = pl.DataFrame({"date": cm.daily_equity(timestamps, base.result.equity)[0]})
    for level in sorted(levels):
        nav = nav.with_columns(pl.Series(f"carry_{level:.4f}", cm.daily_equity(timestamps, levels[level].result.equity)[1]))
    if maker is not None:
        nav = nav.with_columns(pl.Series("carry_maker", cm.daily_equity(timestamps, maker.result.equity)[1]))
    nav.write_csv(out_dir / "daily_nav.csv")
    base.result.trades.write_csv(out_dir / "trades.csv")
    base.result.fills.write_csv(out_dir / "fills.csv")
    inputs.universes.write_csv(out_dir / "monthly_pools.csv")
    return out_dir


def save_report(params: CarryParams, summary: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """把运行汇总写入 ``<reports_dir>/<run_id>/``（随代码入库；缺省 ``reports/carry/<run_id>/``），返回该目录。"""
    folder = params.reports_dir / params.run_id
    _write_summary_files(folder, params, summary, cfg)
    return folder


def run_phase5_carry(
    cfg: dict[str, Any],
    *,
    perp: pl.DataFrame | None = None,
    spot: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    run_id: str | None = None,
    console: Console | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/carry/*.yaml`` 读出的配置。
        perp / spot: 直接给入永续 / 现货面板（测试用）；缺省从 ``data.perp_panel_dir`` / ``data.spot_panel_dir`` 读取。
        smoke: 冒烟模式——用合成行情跑通全流程，样本外窗口取预热之后的区间。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入
            ``reports/carry/<run_id>/``（随代码入库），冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        console: rich 输出对象；缺省新建。
        write_report: 是否把运行汇总写入 ``reports/``（命令行 ``--no-reports`` 关闭）。
    """
    con = console or cr.make_console()
    started = time.perf_counter()
    params = load_carry_params(cfg, run_id=run_id)
    listing = None
    if smoke:
        if perp is None or spot is None:
            perp, spot = make_synthetic_markets(n_symbols=40, n_hours=SMOKE_HOURS, seed=params.seed)
        first, last = perp["timestamp"].min(), perp["timestamp"].max()
        params = replace(
            params, panel_start=first, panel_end=last,
            oos_start=first + timedelta(days=params.smoke_warmup_days), oos_end=last,
        )
    elif perp is None or spot is None:
        con.print("[1/5] 读取永续与现货面板 ...")
        perp = read_panel(params.perp_panel_dir, start=params.panel_start, end=params.panel_end, columns=PERP_COLUMNS)
        spot = read_spot_panel(params.spot_panel_dir, start=params.panel_start, end=params.panel_end, columns=SPOT_COLUMNS)
    if perp is None or spot is None:
        raise RuntimeError("永续面板与现货面板都必须给出")
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    if not (first <= params.oos_start and last >= params.oos_end):
        raise RuntimeError(
            f"永续面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
            f" {params.oos_start:%Y-%m-%d %H:%M} ~ {params.oos_end:%Y-%m-%d %H:%M}（data.start / data.end / data.oos_*）"
        )
    if params.audit_concentration:
        listing = listing_table(perp, "perp_symbol")
    data_info = {
        "smoke": smoke,
        "source": "synthetic" if smoke else (repo_path_text(params.perp_panel_dir) if _new_outputs(params) else str(params.perp_panel_dir)),
        "n_perp_rows": int(perp.height),
        "n_perp_symbols": int(perp["symbol"].n_unique()),
        "n_spot_rows": int(spot.height),
        "n_spot_symbols": int(spot["spot_symbol"].n_unique()),
        "start": first.isoformat(),
        "end": last.isoformat(),
    }
    con.print(
        f"[1/5] 面板就绪：永续 {data_info['n_perp_rows']:,} 行 / {data_info['n_perp_symbols']} 个合约，"
        f"现货 {data_info['n_spot_rows']:,} 行 / {data_info['n_spot_symbols']} 个现货对，"
        f"{first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC" + ("（合成行情）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    con.print(f"[2/5] 月度 Top {params.universe.top_n} 套利池（{params.n_months} 次月初刷新）...")
    inputs = prepare_carry_inputs(perp, spot, params, console=con)
    sizes = [len(group) for group in inputs.pools.values()]
    con.print(
        f"      套利池成员数 最少 {min(sizes) if sizes else 0} / 中位数 {pl.Series(sizes).median() if sizes else 0} / "
        f"最多 {max(sizes) if sizes else 0}，窗口内进过池子的配对共 {inputs.n_pairs_traded} 个"
    )
    tiers = len(params.cost.all_levels) + (1 if params.cost.maker is not None else 0)
    con.print(f"[3/5] 逐小时账本 × {tiers} 档费率（{params.oos_start:%Y-%m-%d} ~ {params.oos_end:%Y-%m-%d}）...")
    levels, maker = run_carry_levels(inputs, params)
    con.print("[4/5] 汇总完成")
    summary = build_summary(params, inputs, levels, data_info, time.perf_counter() - started, maker, listing)
    con.print(f"总用时 {summary['elapsed_sec']:.1f}s")
    for table in cr.rich_tables(report_sections(summary, params)):
        con.print(table)
    if save:
        out_dir = save_outputs(params, summary, cfg, levels, inputs, maker)
        report_dir = None if smoke or not write_report else save_report(params, summary, cfg)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        summary["output_dir"] = repo_path_text(out_dir) if _new_outputs(params) else str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = repo_path_text(report_dir) if _new_outputs(params) else str(report_dir)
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
        return f"{value:d}" if isinstance(value, int) else cr.fmt(value, digits, pct=name in pct)

    return tuple((name, cell(name, value)) for name, value in pairs)


def report_sections(summary: dict[str, Any], params: CarryParams) -> tuple[cr.Section, ...]:
    """运行汇总的各小节（终端表格与 Markdown 报告共用）。"""
    m, t, pnl, account = summary["metrics"], summary["trades"], summary["pnl"], summary["account"]
    performance = cr.Section(
        "样本外表现（基准成本档 + 真实资金费率）",
        ("总收益", "年化", "年化波动", "夏普", "索提诺", "最大回撤", "小时级最大回撤", "Calmar", "日胜率", "realized BTC beta",
         "BTC 日收益相关系数", "交易日数"),
        ((
            cr.fmt(m["total_return"], 2, pct=True), cr.fmt(m["ann_return"], 2, pct=True), cr.fmt(m["ann_vol"], 2, pct=True),
            cr.fmt(m["sharpe"], 2), cr.fmt(m["sortino"], 2), cr.fmt(m["max_drawdown"], 2, pct=True),
            cr.fmt(m["max_drawdown_hourly"], 2, pct=True), cr.fmt(m["calmar"], 2), cr.fmt(m["win_rate"], 1, pct=True),
            cr.fmt(m["realized_btc_beta"], 3), cr.fmt(m["btc_daily_return_correlation"], 3), str(m["n_days"]),
        ),),
        note="绩效指标在日权益序列（UTC 每日 23:00）上计算，每年按 365 天年化；小时级最大回撤另按逐小时权益计算（含初始权益点）。",
    )
    stress_rows = [summary_row(row) for row in summary["stress"]]
    if summary.get("maker_stress"):
        stress_rows.append(summary_row(summary["maker_stress"], label="Maker"))
    stress = cr.Section(
        "费率压力测试（永续单边 / 现货单边；各档均已扣除真实资金费率）",
        ("档位", "永续单边", "现货单边", "总收益", "年化", "年化波动", "夏普", "最大回撤", "Calmar", "已平仓配对数"),
        tuple(stress_rows),
        note=(
            "四档成本：现货单边 = 1.25 × 永续单边。每一档都独立重跑完整账本。"
            "Maker 专项档：常规调仓永续 0.03% / 现货 0.075%，紧急平仓（期现脱锚、缺线强平、保证金减半）永续 0.08% / 现货 0.10%。"
        ),
    )
    trades = cr.Section(
        "逐配对统计与损益来源（基准成本档）",
        ("项目", "取值"),
        _two_column([
            ("已平仓配对段数", t["n_trades"]), ("期末未平仓", t["n_open_end"]), ("胜率", t["win_rate"]),
            ("平均持仓小时", t["avg_holding_hours"]), ("中位持仓小时", t["median_holding_hours"]),
            ("常规退出 / 期现脱锚 / 缺线强平", f"{t['n_exit_signal']} / {t['n_exit_basis']} / {t['n_exit_stale']}"),
            ("已平仓段内的保证金减半次数", t["n_halvings"]), ("平均单配对权重", t["avg_weight"]),
            ("四腿成交额倍数", t["one_way_traded_multiple"]), ("月均单边换手", t["monthly_one_way_turnover"]),
            ("累计基差损益（已平仓）", pnl["sum_basis_pnl"]), ("累计资金费率收支（已平仓）", pnl["sum_funding_pnl"]),
            ("累计现货费用（已平仓）", pnl["sum_fees_spot"]), ("累计永续费用（已平仓）", pnl["sum_fees_perp"]),
            ("已平仓累计净损益", pnl["sum_net_pnl"]), ("期末持仓净敞口", pnl["open_net_pnl_end"]),
            ("资金费收入 / 费前损益", pnl["funding_over_gross_pnl"]),
        ], pct={"胜率", "平均单配对权重", "月均单边换手", "累计基差损益（已平仓）", "累计资金费率收支（已平仓）", "累计现货费用（已平仓）",
                "累计永续费用（已平仓）", "已平仓累计净损益", "期末持仓净敞口"}),
        note=(
            "只计已平仓的配对段；净损益 = 基差损益 + 资金费率收支 − 四条腿费用，单位为初始净值，资金费 + 为收入、- 为付息。"
            "四腿成交额倍数 = Σ(四条腿成交额 / 成交前一小时权益)。期末持仓净敞口 = 未平仓配对的浮动损益 + 资金费 − 已付费用。"
        ),
    )
    account_section = cr.Section(
        "账户与保证金（基准成本档）",
        ("项目", "取值"),
        _two_column([
            ("全程最低期货保证金率", account["min_margin_ratio"]), ("平均期货保证金率（有永续仓位的小时）", account["avg_margin_ratio"]),
            ("保证金警戒的小时数", account["margin_guard_hours"]), ("全程保证金减半次数", account["n_halvings"]),
            ("平均现货占用率", account["avg_spot_utilization"]), ("最高现货占用率", account["max_spot_utilization"]),
            ("最高永续名义杠杆", account["max_perp_gross_leverage"]), ("最低期货保证金权益", account["min_futures_equity"]),
            ("最低总权益", account["min_equity"]), ("资产负债表恒等式最大误差", account["max_balance_sheet_error"]),
        ], pct={"平均现货占用率", "最高现货占用率"}),
        note=(
            "期货保证金率 = Futures_Equity / Perp_Gross_Notional（Futures_Equity = USDT_Cash + 全部永续浮盈）；盘后低于 30% 时"
            "下一小时开盘把全部配对减半。现货占用率 = 现货市值 / 总权益。"
        ),
    )
    yearly = yearly_section(summary)
    symbols = cr.Section(
        f"逐配对贡献（净损益最高的前 {TOP_ROWS} 个，基准成本档）",
        ("永续合约", "交易段数", "基差损益", "资金费率收支", "四腿费用", "累计净损益", "胜率", "平均持仓小时"),
        tuple(
            (
                row["perp_symbol"], str(row["n_trades"]), cr.fmt(row["sum_basis_pnl"], 2, pct=True),
                cr.fmt(row["sum_funding_pnl"], 2, pct=True), cr.fmt(row["sum_fees"], 2, pct=True),
                cr.fmt(row["sum_net_pnl"], 2, pct=True), cr.fmt(row["win_rate"], 1, pct=True), cr.fmt(row["avg_holding_hours"], 1),
            )
            for row in summary["symbols"]
        ),
        note="只计已平仓的配对段；单位为初始净值，+ 为收入。",
    )
    pools = cr.Section(
        f"月度 Top {params.universe.top_n} 套利池（按 min(ADV) 降序；单位亿美元）",
        ("月初", "成员（永续合约）", "min(ADV_perp, ADV_spot)"),
        tuple(
            (
                row["month_start"][:7],
                ", ".join(symbol.split("/")[0] for symbol in row["symbols"]),
                " / ".join(f"{v / 1e8:.1f}" for v in row["pair_adv_usd"]),
            )
            for row in summary["pools"]
        ),
        note=(
            f"每月只按月初前 30 天历史上 ADV ≥ {params.universe.min_perp_adv_usd / 1e8:g} 亿（永续）/ "
            f"{params.universe.min_spot_adv_usd / 1e8:g} 亿（现货）、永续上市满 {params.universe.min_list_bars // 24} 天、"
            "缺线率 ≤ 5%、价格比中位数 ∈ [0.85, 1.15] 筛选，取前 "
            f"{params.universe.top_n}；掉出套利池的已持仓不强平，只是当月不能新开仓。"
        ),
    )
    sections = [performance, stress, trades, account_section, yearly, symbols, pools]
    if summary.get("yearly_detail"):  # 阶段七的可选项（run.audit_by_year）：未启用时小节与顺序都不变
        sections.insert(5, by_year_section(summary["yearly_detail"]))
    if summary.get("concentration"):
        sections.append(concentration_section(summary["concentration"], "配对"))
    m = summary["metrics"]
    acceptance = summary["acceptance"]
    sections.append(cr.Section(
        "Gate 3（基准成本档，docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）",
        ("门槛", "结果", "备注"),
        (
            (
                f"3 年样本外净夏普 ≥ {SHARPE_FLOOR:g}", "通过" if acceptance["sharpe_ge_1.5"] else "未通过",
                f"净夏普 {cr.fmt(m['sharpe'], 2)}",
            ),
            (
                f"最大回撤 ≤ {abs(MAX_DRAWDOWN_FLOOR):.0%}", "通过" if acceptance["max_drawdown_within_20pct"] else "未通过",
                f"最大回撤 {cr.fmt(m['max_drawdown'], 2, pct=True)}",
            ),
            ("Gate 3（上两项同时满足）", "通过" if acceptance["passed"] else "未通过", "单支柱套利只作对照，Gate 3 的判定对象是 P1 / P2"),
        ),
    ))
    return tuple(sections)


def summary_row(row: dict[str, Any], label: str | None = None) -> tuple[str, ...]:
    """成本档一行的表格单元。"""
    name = label or f"{row['cost_one_way']:.4%}"
    return (
        name, cr.fmt(row["cost_one_way"], 4, pct=True), cr.fmt(row["fee_spot_one_way"], 4, pct=True),
        cr.fmt(row["total_return"], 2, pct=True), cr.fmt(row["ann_return"], 2, pct=True), cr.fmt(row["ann_vol"], 2, pct=True),
        cr.fmt(row["sharpe"], 2), cr.fmt(row["max_drawdown"], 2, pct=True), cr.fmt(row["calmar"], 2), str(row["n_trades"]),
    )


def yearly_section(summary: dict[str, Any]) -> cr.Section:
    """分年度净值倍数（基准成本档），末行给全期。"""
    m = summary["metrics"]
    rows = [
        (row["period"], str(row["n_days"]), f"{row['nav']:.4f}x", row["start_date"], row["end_date"]) for row in summary["yearly"]
    ]
    total = 1.0 + (m["total_return"] or 0.0)
    rows.append((
        "全期", str(m["n_days"]), f"{total:.4f}x", summary["yearly"][0]["start_date"] if summary["yearly"] else "-",
        summary["yearly"][-1]["end_date"] if summary["yearly"] else "-",
    ))
    return cr.Section(
        "分年度净值倍数（基准成本档）", ("区间", "天数", "净值倍数", "起始日", "截止日"), tuple(rows),
        note="倍数 = 区间末权益 / 区间首权益（首年年初取初始权益）；全期 = 各区间连乘。",
    )


def by_year_section(detail: list[dict[str, Any]]) -> cr.Section:
    """分年度明细（阶段七 ``run.audit_by_year``）：开仓段数、平均持仓、资金费率收支、四腿费用与现货占用率。"""
    return cr.Section(
        "分年度明细：开仓与持仓、资金费率收支、四腿费用、现货占用率（基准成本档）",
        ("年度", "开仓段数", "已平仓段数", "开仓配对的平均持仓天数", "资金费率收支", "四腿费用", "平均现货占用率", "最高现货占用率"),
        tuple(
            (
                str(row["year"]), str(row["n_entries"]), str(row["n_exits"]), cr.fmt(row["avg_holding_days"], 1),
                cr.fmt(row["sum_funding_pnl"], 3, pct=True), cr.fmt(row["sum_fees"], 3, pct=True),
                cr.fmt(row["avg_spot_utilization"], 2, pct=True), cr.fmt(row["max_spot_utilization"], 2, pct=True),
            )
            for row in detail
        ),
        note=(
            "开仓段数与平均持仓按开仓时刻所在年度统计；资金费率收支与四腿费用是该年度逐小时流量的合计，单位为初始净值，"
            "资金费 + 为收入；现货占用率 = 现货市值 / 总权益，取该年度逐小时的平均与最高。"
        ),
    )


def concentration_section(audit: dict[str, Any], unit: str, symbol_key: str = "perp_symbol") -> cr.Section:
    """单币（单配对）利润集中度审计小节。"""
    top = audit["top_symbol"]
    rows = [
        ("已平仓标的数 / 记录数", f"{audit['n_symbols']} / {audit['n_trades']}"),
        ("已平仓累计净损益", cr.fmt(audit["sum_net_pnl"], 2, pct=True)),
        ("盈利标的净损益合计 / 亏损标的净损益合计", f"{cr.fmt(audit['gross_profit'], 2, pct=True)} / {cr.fmt(audit['gross_loss'], 2, pct=True)}"),
    ]
    if top:
        rows += [
            (f"净利最大的{unit}", f"{top['symbol']}（{top['n_trades']} 段，累计净损益 {cr.fmt(top['sum_net_pnl'], 2, pct=True)}）"),
            (f"最大单{unit}占全部净利", cr.fmt(top["share_of_net"], 2, pct=True)),
            (f"最大单{unit}占盈利标的净利合计", cr.fmt(top["share_of_gross_profit"], 2, pct=True)),
        ]
    rows += [
        (f"前 5 个{unit}占盈利标的净利合计", cr.fmt(audit["top5_symbols_share_of_gross_profit"], 2, pct=True)),
    ]
    trade = audit["top_trade"]
    if trade:
        rows += [
            (
                "净利最大的单笔",
                f"{trade[symbol_key]} · {cr.fmt(trade['net_pnl'], 2, pct=True)} · 占全部净利 {cr.fmt(trade['share_of_net'], 2, pct=True)}",
            ),
            ("前 5 笔占全部净利", cr.fmt(audit["top5_trades_share_of_net"], 2, pct=True)),
        ]
    if audit["min_listing_days_at_entry"] is not None:
        rows.append((
            "开仓时距上市天数：最小 / 中位", f"{audit['min_listing_days_at_entry']:.0f} / {cr.fmt(audit['median_listing_days_at_entry'], 0)}",
        ))
    return cr.Section(
        f"利润集中度审计（{unit}，全部已平仓记录，基准成本档）", ("项目", "取值"), tuple(rows),
        note="占比的分母是全部已平仓净损益（或盈利标的净损益合计）；净损益合计不为正时占比记为 -。",
    )


def summary_markdown(summary: dict[str, Any], params: CarryParams) -> str:
    if summary.get("smoke"):
        data_line = "**合成行情（冒烟测试，指标无实际意义）**"
    else:
        data = summary["data"]
        data_line = (
            f"`{data['source']}`，永续 {data['n_perp_rows']:,} 行 / {data['n_perp_symbols']} 个合约，"
            f"现货 {data['n_spot_rows']:,} 行 / {data['n_spot_symbols']} 个现货对"
        )
    window = summary["window"]
    phase7 = params.rules.suspended_perp_pricing != cb.LAST_CLOSE
    header = [
        f"# {params.run_name} — {'阶段七' if phase7 else '阶段五'}支柱 B（Delta 中性期现资金费率套利）样本外报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 面板读取：{window['panel_start'][:16].replace('T', ' ')} ~ {window['panel_end'][:16].replace('T', ' ')} UTC；"
        f"样本外窗口：{window['oos_start'][:16].replace('T', ' ')} ~ {window['oos_end'][:16].replace('T', ' ')} UTC"
        f"（{window['n_days']} 天，{window['n_months']} 次月初套利池刷新）。样本外起点之前的数据只作指标与 30 日 ADV 预热",
        f"- 规则：{summary['config_line']}",
        f"- 成本：永续单边 {summary['cost']['fee_perp_one_way']:.3%} / 现货单边 {summary['cost']['fee_spot_one_way']:.3%}"
        f"（压力测试永续 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}，现货 = 1.25 ×）+ 真实资金费率",
    ]
    return cr.markdown_report(header, report_sections(summary, params))


__all__ = [
    "ACCOUNT_KEYS", "CarryCostParams", "CarryInputs", "CarryLevel", "CarryParams", "MakerTier", "PNL_KEYS", "REPORT_FILES",
    "TOP_ROWS", "TRADE_KEYS", "account_statistics", "build_summary", "by_year_section", "carry_statistics", "closed_trades",
    "concentration_audit", "concentration_section", "config_line", "evaluate_carry", "listing_table", "load_carry_params",
    "pnl_breakdown", "pool_history", "prepare_carry_inputs", "report_sections", "resolved_params", "run_carry_level",
    "run_carry_levels", "run_phase5_carry", "save_outputs", "save_report", "summary_markdown", "summary_row", "symbol_contributions",
    "universe_reasons", "yearly_detail", "yearly_section",
]
