"""【CS_BASIS · 端到端流水线】读面板 → 月度币池 → 信号表 → 5 档成本 + 全部相位的逐小时回放 → 汇总与落盘
（docs/PHASE15A_CS_BASIS_SPEC.md；脚本入口 ``scripts/run_phase15_basis_ls.py``）。

本模块只做工程编排：全部常数来自 ``configs/basis_ls/*.yaml``（规格书锁定的值），不提供任何调参入口；每组正式实验只跑一次。

一场实验的流程
--------------
1. 只读 ``outputs/p13a_dev_panels/{panel,aux_panel}``（入口断言 ``max(timestamp) < DEV_SEALED_FROM``），铺成稠密数组；
2. 每月初按严格因果口径刷新成熟 Top-20 永续池（与 ``P13_BASE`` 逐项一致）；
3. 在决策时钟上构造信号表（资金费 / 基差因子 → 单时间戳 Winsorize + Z-score → 等权复合 → 20 日已实现波动）；
4. 主回测（默认相位）在 5 档成本上各做一次完整独立重放，另在基准档上做全部相位的敏感性重放；
5. 汇总：单条账本的绩效、损益拆解、币池与信号覆盖、执行统计与账本恒等式。

产物分两处
----------
* ``outputs/<run_id>/``（不入库）：信号表、基准档账本与成交明细、汇总副本；
* ``reports/basis_ls/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。

冒烟（``--smoke-test``）用合成面板跑通同一条流程（日历缩短），只写 ``outputs/``，不写 ``reports/``。
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rich.console import Console

from ..config import DEV_SEALED_FROM, UTC, parse_utc, resolve_path
from ..data.synthetic import make_synthetic_panel
from . import backtester as bt
from . import report as rp
from .signals import FACTOR_LABELS, FUNDING, BASIS, SignalParams, SignalTable, build_signals
from .universe import HOUR, AuxPanel, DensePanel, UniverseParams, UniverseResult, build_aux, build_dense, load_panels, monthly_pools, synthetic_aux

RUN_KEYS: tuple[str, ...] = ("name", "output_dir", "reports_dir")
DATA_KEYS: tuple[str, ...] = ("panel_dir", "aux_panel_dir", "start", "end", "btc_symbol", "sealed_from")
WINDOW_KEYS: tuple[str, ...] = ("score_start", "score_end")
SIGNAL_KEYS: tuple[str, ...] = (
    "factors", "weights", "funding_window_bars", "basis_window_bars", "basis_min_valid_bars", "winsor", "min_members", "vol_window_bars",
    "std_floor", "signal_clock_hours",
)
SMOKE_START = datetime(2024, 1, 1, tzinfo=UTC)  # 冒烟日历：合成面板 2024-01-01 起，计分窗 2024-07-20 ~ 2024-09-19
SMOKE_SCORE_START = datetime(2024, 7, 20, tzinfo=UTC)
SMOKE_SCORE_END = datetime(2024, 9, 19, 23, tzinfo=UTC)
SMOKE_PANEL: dict[str, Any] = {"n_symbols": 30, "n_hours": 24 * 263, "start": SMOKE_START, "seed": 7}


def _section(cfg: dict[str, Any], name: str, allowed: set[str]) -> dict[str, Any]:
    node = cfg.get(name)
    if not isinstance(node, dict):
        raise ValueError(f"配置缺少 `{name}` 段")
    if extra := set(node) - allowed:
        raise ValueError(f"`{name}` 段有未约定的键: {sorted(extra)}")
    return node


def _datetime(value: Any, name: str) -> datetime:
    parsed = parse_utc(value)
    if parsed is None:
        raise ValueError(f"{name} 必须是日期或日期时间")
    return parsed


@dataclass(frozen=True)
class CostParams:
    """永续单边四档（含基准）与小资金 Maker 专项档（常规调仓 / 缺线强平）。"""

    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker_one_way: float = 0.0003
    maker_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if min(self.fee_one_way, *self.stress_levels, self.maker_one_way, self.maker_taker_one_way) < 0:
            raise ValueError("费率必须 >= 0")
        if self.fee_one_way not in self.stress_levels:
            raise ValueError("基准 fee_one_way 必须是 stress_levels 之一")

    @property
    def base_tag(self) -> str:
        return f"{self.fee_one_way:.4%}"

    @property
    def levels(self) -> dict[str, bt.CostSpec]:
        return bt.cost_levels(self.fee_one_way, self.stress_levels, self.maker_one_way, self.maker_taker_one_way)

    @property
    def order(self) -> list[str]:
        return [f"{cost:.4%}" for cost in sorted(self.stress_levels)] + [bt.MAKER]


@dataclass(frozen=True)
class BasisParams:
    """一份 CS_BASIS 实验配置解析后的全部参数（未约定的键在 :func:`load_params` 里直接报错）。"""

    run_name: str
    run_id: str
    output_dir: Path
    reports_dir: Path
    panel_dir: Path
    aux_panel_dir: Path
    data_start: datetime
    data_end: datetime
    score_start: datetime
    score_end: datetime
    btc_symbol: str
    sealed_from: datetime
    universe: UniverseParams
    signals: SignalParams
    rules: bt.TradingRules
    cost: CostParams
    shock_top_quantile: float

    @property
    def n_days(self) -> int:
        return int((self.score_end.date() - self.score_start.date()).days) + 1

    @property
    def n_months(self) -> float:
        return self.n_days / 30.4375

    @property
    def phase_names(self) -> dict[str, str]:
        """相位敏感性各行的显示名（键 = :attr:`bt.TradingRules.phases` 的字符串）。"""
        if self.rules.rebalance_hours == 24:
            return {str(hour): f"{hour:02d}:00" for hour in self.rules.phases}
        return {str(offset): f"day_idx % 3 == {offset}" for offset in self.rules.phases}

    def config_line(self) -> str:
        """报告抬头里的信号与交易规则一行。"""
        rules, sig = self.rules, self.signals
        parts = []
        if FUNDING in sig.factors:
            parts.append(f"z_fund = 截面 Z-score(−Σ 资金费率[t−{sig.funding_window_bars}h, t−1h])")
        if BASIS in sig.factors:
            parts.append(
                f"z_basis = 截面 Z-score(−mean 溢价[t−{sig.basis_window_bars}h, t−1h]，有效小时 < {sig.basis_min_valid_bars} 记 NaN)"
            )
        score = " + ".join(f"{weight:g}·{name}" for name, weight in zip(("z_fund", "z_basis")[: len(sig.factors)], sig.weights, strict=True))
        return (
            f"得分 = {score}（单时间戳截面 Winsorize {sig.winsor[0]:.0%} / {sig.winsor[1]:.0%} 后 Z-score；有效合约不足 {sig.min_members} 个的时点不开新仓）；"
            f"调仓周期 {rules.rebalance_hours}H，开仓 / 反手门槛 ±{rules.entry_z:g}、维持门槛 ±{rules.exit_z:g}，防抖死区 {rules.rebalance_deadband:.2f}（按盯市权重），"
            f"单币波动率定仓（{sig.vol_window_bars // 24} 日已实现日波动截断 [{rules.sigma_min:g}, {rules.sigma_max:g}]，目标波动 {rules.target_vol_ann:.0%}、"
            f"N_eff {rules.n_eff:g}、单币上限 {rules.max_single_weight:.2f}），净敞口上限 {rules.net_exposure_cap:.2f}，总杠杆上限 {rules.max_gross_leverage:.2f}，"
            f"组合波动目标 {rules.portfolio_vol_target_ann:.0%}（{rules.portfolio_vol_lookback_days} 日回看、至少 {rules.portfolio_vol_min_days} 天、"
            f"s_vol ∈ [{rules.portfolio_vol_scale_min:g}, {rules.portfolio_vol_scale_max:.2f}]），缺线 {rules.stale_hours}h 强平"
        )


def load_params(cfg: dict[str, Any], *, run_id: str | None = None) -> BasisParams:
    """把一份 CS_BASIS 实验配置解析成 :class:`BasisParams`（未约定的键直接报错；封存声明与窗口边界一并核对）。"""
    if extra := set(cfg) - {"run", "data", "window", "universe", "signals", "trading", "cost", "diagnostics"}:
        raise ValueError(f"配置顶层有未约定的段: {sorted(extra)}")
    run = _section(cfg, "run", set(RUN_KEYS))
    data = _section(cfg, "data", set(DATA_KEYS))
    window = _section(cfg, "window", set(WINDOW_KEYS))
    universe = _section(cfg, "universe", set(UniverseParams.__dataclass_fields__))
    signals = _section(cfg, "signals", set(SIGNAL_KEYS))
    trading = _section(cfg, "trading", set(bt.TradingRules.__dataclass_fields__))
    cost = _section(cfg, "cost", {"fee_one_way", "stress_levels", "maker"})
    diagnostics = _section(cfg, "diagnostics", {"shock_top_quantile"})
    maker = _section(cost, "maker", {"one_way", "taker_one_way"})
    name = str(run["name"])
    bases = universe.get("stablecoin_bases")
    sealed_from = _datetime(data["sealed_from"], "data.sealed_from")
    if sealed_from != DEV_SEALED_FROM:
        raise ValueError(f"data.sealed_from 必须是 {DEV_SEALED_FROM.isoformat()}（CS_BASIS 只在开发与内部验证池上研究，AGENTS.md 第 6 节）")
    quantile = float(diagnostics.get("shock_top_quantile", 0.05))
    if not 0.0 < quantile < 0.5:
        raise ValueError("diagnostics.shock_top_quantile 必须在 (0, 0.5) 内")
    rules = bt.TradingRules(**trading)
    if int(signals["signal_clock_hours"]) != (4 if rules.rebalance_hours == 24 else 24):
        raise ValueError(f"signals.signal_clock_hours 必须是 {4 if rules.rebalance_hours == 24 else 24}（{rules.rebalance_hours}H 调仓的相位敏感性要在该时钟上取决策时点）")
    params = BasisParams(
        run_name=name, run_id=run_id or name, output_dir=resolve_path(run["output_dir"]), reports_dir=resolve_path(run["reports_dir"]),
        panel_dir=resolve_path(data["panel_dir"]), aux_panel_dir=resolve_path(data["aux_panel_dir"]),
        data_start=_datetime(data["start"], "data.start"), data_end=_datetime(data["end"], "data.end"),
        score_start=_datetime(window["score_start"], "window.score_start"), score_end=_datetime(window["score_end"], "window.score_end"),
        btc_symbol=str(data.get("btc_symbol", "BTC/USDT:USDT")), sealed_from=sealed_from,
        universe=UniverseParams(
            min_list_bars=int(universe["min_list_bars"]), adv_window_bars=int(universe["adv_window_bars"]), min_adv_usd=float(universe["min_adv_usd"]),
            top_n=int(universe["top_n"]), missing_window_bars=int(universe["missing_window_bars"]), max_missing_ratio=float(universe["max_missing_ratio"]),
            stablecoin_bases=frozenset(str(base) for base in bases) if bases is not None else UniverseParams().stablecoin_bases,
        ),
        signals=SignalParams(
            factors=tuple(str(factor) for factor in signals["factors"]), weights=tuple(float(weight) for weight in signals["weights"]),
            funding_window_bars=int(signals["funding_window_bars"]), basis_window_bars=int(signals["basis_window_bars"]),
            basis_min_valid_bars=int(signals["basis_min_valid_bars"]), winsor=(float(signals["winsor"][0]), float(signals["winsor"][1])),
            min_members=int(signals["min_members"]), vol_window_bars=int(signals["vol_window_bars"]), std_floor=float(signals["std_floor"]),
            signal_clock_hours=int(signals["signal_clock_hours"]),
        ),
        rules=rules,
        cost=CostParams(
            fee_one_way=float(cost["fee_one_way"]), stress_levels=tuple(float(c) for c in cost["stress_levels"]),
            maker_one_way=float(maker["one_way"]), maker_taker_one_way=float(maker["taker_one_way"]),
        ),
        shock_top_quantile=quantile,
    )
    _check_windows(params)
    return params


def _check_windows(params: BasisParams) -> None:
    """窗口边界：数据右端严格早于封存起点；计分窗落在数据窗内且起点是 1H 整点；信号最长回看窗在计分起点前已完整。"""
    if params.data_end >= params.sealed_from:
        raise ValueError(f"data.end = {params.data_end.isoformat()} 越过封存起点 {params.sealed_from.isoformat()}：此后的数据已封存，不读取（AGENTS.md 第 6 节）")
    if not params.data_start < params.score_start <= params.score_end <= params.data_end:
        raise ValueError("需要 data.start < window.score_start <= window.score_end <= data.end")
    for label, stamp in (("data.start", params.data_start), ("data.end", params.data_end), ("window.score_start", params.score_start), ("window.score_end", params.score_end)):
        if stamp.minute or stamp.second or stamp.microsecond:
            raise ValueError(f"{label} 必须落在 1H 整点上")
    warmup = (params.score_start - params.data_start) / HOUR
    if warmup < max(params.signals.vol_window_bars + 1, 720):
        raise ValueError(f"计分起点之前的预热只有 {warmup:.0f} 个小时，不足 20 日波动窗与 30 天 ADV 预热")


def smoke_params(params: BasisParams) -> BasisParams:
    """冒烟用的参数：合成面板的短日历；其余常数与正式配置相同。"""
    return dataclasses.replace(
        params, run_id=f"smoke_{params.run_name}", data_start=SMOKE_START, data_end=SMOKE_SCORE_END, score_start=SMOKE_SCORE_START,
        score_end=SMOKE_SCORE_END,
    )


# --------------------------------------------------------------------------------------
# 数据世界
# --------------------------------------------------------------------------------------
@dataclass
class World:
    dense: DensePanel
    aux: AuxPanel
    universe: UniverseResult
    table: SignalTable
    btc_ret: dict[date, float]
    info: dict[str, Any]


def build_world(params: BasisParams, *, smoke: bool) -> World:
    """读面板 → 稠密数组 → 月度币池 → 信号表（只读开发验证面板，零新下载）。合成面板（冒烟）的扩展面板由固定种子的噪声合成。"""
    started = time.perf_counter()
    aux_frame = None
    if smoke:
        panel, source = make_synthetic_panel(**SMOKE_PANEL), "synthetic"
    else:
        panel, aux_frame = load_panels(params.panel_dir, params.aux_panel_dir, start=params.data_start, end=params.data_end, sealed_from=params.sealed_from)
        source = params.panel_dir.as_posix()
    dense = build_dense(panel, params.data_start, params.data_end)
    n_rows, n_symbols = int(panel.height), int(dense.n_symbols)
    del panel
    aux = synthetic_aux(dense) if smoke else build_aux(dense, aux_frame)  # type: ignore[arg-type]
    del aux_frame
    universe = monthly_pools(dense, params.score_start, params.score_end, params.universe)
    table = build_signals(dense, aux, universe.pools, params.score_start, params.score_end, params.signals)
    btc_ret = bt.btc_daily_returns(dense, params.btc_symbol, params.score_start, params.score_end)
    info = {
        "source": source, "n_rows": n_rows, "n_symbols": n_symbols, "n_hours": int(dense.n_hours), "build_seconds": time.perf_counter() - started,
    }
    return World(dense=dense, aux=aux, universe=universe, table=table, btc_ret=btc_ret, info=info)


# --------------------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------------------
def _coverage(params: BasisParams, world: World) -> dict[str, Any]:
    table, z = world.table, world.table.z_scores
    clocks = np.flatnonzero(np.r_[True, np.diff(table.hour_idx) != 0]) if table.n else np.array([], dtype=np.int64)
    per_clock = table.n_valid[clocks]
    finite = float(np.isfinite(table.score).mean()) if table.n else None
    return {
        "n_rows": int(table.n), "n_clock": int(clocks.size),
        "n_skipped_clock": int((per_clock < params.signals.min_members).sum()),
        "avg_valid_per_clock": float(per_clock.mean()) if clocks.size else None,
        "frac_z_funding": float(np.isfinite(z[FUNDING]).mean()) if FUNDING in z and table.n else None,
        "frac_z_basis": float(np.isfinite(z[BASIS]).mean()) if BASIS in z and table.n else None,
        "frac_score": finite,
    }


def build_summary(params: BasisParams, world: World, replayed: dict[str, Any], *, smoke: bool) -> dict[str, Any]:
    """一场实验的汇总字典（可直接 ``json.dumps``；逐小时账本、成交明细与信号表另存 ``outputs/``）。"""
    members = [len(world.universe.pools[stamp]) for stamp in sorted(world.universe.pools)]
    rules, sig = params.rules, params.signals
    if rules.rebalance_hours == 24:
        phase_title = "6 相位日频敏感性（基准成本档；同一份信号，只在每天固定的一个 UTC 小时决策）"
        phase_note = "主回测每天只在 00:00 UTC 决策一次（即 00:00 相位），本表把这一个决策时点平移到每天固定的另一个 UTC 小时；各相位的净夏普差异越大，结果对决策时点的选择越敏感。"
        phase_label = "决策 UTC 小时"
    else:
        phase_title = "3 个日历起始相位敏感性（基准成本档；每 3 天 00:00 UTC 决策一次）"
        phase_note = "主回测在 day_idx % 3 == 0 的日子 00:00 UTC 决策（day_idx = 距 1970-01-01 的自然日数），本表把起始日平移到另外两个日历相位；三个相位全部如实报告，不挑最佳相位。"
        phase_label = "起始相位"
    label = " + ".join(f"{weight:g}·{FACTOR_LABELS[name]} Z-score" for name, weight in zip(sig.factors, sig.weights, strict=True))
    return {
        "run_id": params.run_id, "run_name": params.run_name, "stage": rp.STAGE, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": smoke,
        "data": {
            "source": world.info["source"], "n_rows": world.info["n_rows"], "n_symbols": world.info["n_symbols"],
            "panel_dir": params.panel_dir.as_posix(), "aux_panel_dir": params.aux_panel_dir.as_posix(), "sealed_from": params.sealed_from,
        },
        "window": {
            "panel_start": params.data_start, "panel_end": params.data_end, "score_start": params.score_start, "score_end": params.score_end,
            "n_days": params.n_days, "n_months": params.n_months,
        },
        "signals": {**dataclasses.asdict(sig), "label": label},
        "universe": dataclasses.asdict(params.universe) | {"stablecoin_bases": sorted(params.universe.stablecoin_bases)},
        "trading": {
            **dataclasses.asdict(rules), "rebalance_hours": rules.rebalance_hours, "phase_order": list(params.phase_names.values()),
            "phase_keys": list(params.phase_names), "phase_title": phase_title, "phase_label": phase_label, "phase_note": phase_note,
        },
        "cost": {
            "fee_one_way": params.cost.fee_one_way, "stress_levels": list(params.cost.stress_levels), "base_tag": params.cost.base_tag,
            "order": params.cost.order,
            "levels": {tag: {"fee_one_way": spec.fee_one_way, "taker_one_way": spec.taker_one_way} for tag, spec in params.cost.levels.items()},
        },
        "config_line": params.config_line(),
        "pool": {
            "n_months": len(members), "members_avg": float(np.mean(members)) if members else None,
            "members_min": int(min(members)) if members else 0, "members_max": int(max(members)) if members else 0,
        },
        "coverage": _coverage(params, world),
        "levels": replayed["levels"], "phases": {params.phase_names[key]: block for key, block in replayed["phases"].items()},
    }


def snapshot_document(cfg: dict[str, Any], params: BasisParams) -> dict[str, Any]:
    """配置快照：``config`` 是运行时读取的原始配置，``resolved`` 是解析后的全部参数。"""
    return {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数（冒烟运行时 resolved 是缩短后的合成日历）",
        "config": cfg,
        "resolved": {
            "run": {"name": params.run_name, "output_dir": params.output_dir, "reports_dir": params.reports_dir},
            "data": {
                "panel_dir": params.panel_dir, "aux_panel_dir": params.aux_panel_dir, "start": params.data_start, "end": params.data_end,
                "btc_symbol": params.btc_symbol, "sealed_from": params.sealed_from,
            },
            "window": {"score_start": params.score_start, "score_end": params.score_end},
            "universe": dataclasses.asdict(params.universe) | {"stablecoin_bases": sorted(params.universe.stablecoin_bases)},
            "signals": dataclasses.asdict(params.signals), "trading": dataclasses.asdict(params.rules), "cost": dataclasses.asdict(params.cost),
            "diagnostics": {"shock_top_quantile": params.shock_top_quantile},
        },
    }


def save_outputs(params: BasisParams, world: World, summary: dict[str, Any], replayed: dict[str, Any], cfg: dict[str, Any], markdown: str) -> Path:
    """把信号表、基准档账本与成交明细写进 ``outputs/<run_id>/``（不入库）。"""
    out_dir = params.output_dir / params.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    table, z = world.table, world.table.z_scores
    if table.n:
        pl.DataFrame(
            {
                "timestamp": pl.Series([table.time_of(row) for row in range(table.n)], dtype=pl.Datetime("ms", "UTC")),
                "symbol": [table.symbols[j] for j in table.symbol_idx], "score": table.score, "sigma_day": table.sigma_day,
                "z_funding": z.get(FUNDING, np.full(table.n, np.nan)), "z_basis": z.get(BASIS, np.full(table.n, np.nan)), "n_valid": table.n_valid,
            }
        ).write_parquet(out_dir / "signals.parquet")
    replayed["ledger"].write_csv(out_dir / "ledger_base.csv")
    replayed["fills"].write_csv(out_dir / "fills_base.csv")
    rp.write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8", newline="\n")
    rp.write_yaml(out_dir / "config_snapshot.yaml", snapshot_document(cfg, params))
    return out_dir


def run_basis_ls(
    cfg: dict[str, Any], *, smoke: bool = False, save: bool = True, run_id: str | None = None, console: Console | None = None,
    write_report: bool = True, quiet: bool = False,
) -> dict[str, Any]:
    """跑一场 CS_BASIS 实验（5 档成本 + 全部相位）。冒烟只写 ``outputs/``；正式运行另把汇总写进 ``reports/basis_ls/<run_id>/``。

    ``quiet`` 为真（真实数据上的静默干跑）时不打印任何汇总表：只走完全部代码路径，不看绩效数字。
    """
    started = time.perf_counter()
    formal = load_params(cfg)
    params = smoke_params(formal) if smoke else formal
    if run_id is not None and not smoke:
        params = dataclasses.replace(params, run_id=run_id)
    con = console or rp.make_console()
    con.print(f"[1/3] 读取面板、刷新月度币池并构造信号表（{params.run_id}）...")
    world = build_world(params, smoke=smoke)
    con.print(
        f"      {world.info['n_rows']:,} 行 / {world.info['n_symbols']} 个合约，{world.table.n:,} 个币种窗口（{world.info['build_seconds']:.1f} 秒）；"
        f"月度币池平均 {np.mean([len(m) for m in world.universe.pools.values()]):.1f} 个成员"
    )
    con.print("[2/3] 5 档成本完整独立重放 + 全部相位敏感性重放 ...")
    replayed = bt.replay(
        world.dense, world.universe.pools, world.table, params.rules, params.cost.levels, base_tag=params.cost.base_tag,
        start=params.score_start, end=params.score_end, btc_ret=world.btc_ret, shock_top_quantile=params.shock_top_quantile,
    )
    con.print("[3/3] 汇总 ...")
    summary = build_summary(params, world, replayed, smoke=smoke)
    summary["elapsed_sec"] = time.perf_counter() - started
    markdown = rp.summary_markdown(summary)
    if not quiet:
        for table in rp.rich_tables(rp.summary_sections(summary)):
            con.print(table)
    if save:
        out_dir = save_outputs(params, world, summary, replayed, cfg, markdown)
        if not smoke and write_report:
            report_dir = params.reports_dir / params.run_id
            rp.write_json(report_dir / "summary.json", summary)
            (report_dir / "summary.md").write_text(markdown, encoding="utf-8", newline="\n")
            rp.write_yaml(report_dir / "config_snapshot.yaml", snapshot_document(cfg, params))
            con.print(f"      汇总已写入 {report_dir}（随代码入库）；明细在 {out_dir}（不入库）")
    return summary


__all__ = [
    "BasisParams", "CostParams", "RUN_KEYS", "SMOKE_PANEL", "SMOKE_SCORE_END", "SMOKE_SCORE_START", "SMOKE_START", "World", "build_summary",
    "build_world", "load_params", "run_basis_ls", "save_outputs", "smoke_params", "snapshot_document",
]
