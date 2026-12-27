"""【统计套利 · 管线】读面板 → 月度成熟币池 → 决策时点信号 → 5 档成本 + 相位敏感性重放 → 运行汇总
（docs/PHASE26_TASK_SPEC.md 第 3 节、docs/PHASE26_REGISTER.md 口径 K26-9 ~ K26-11）。

样本外窗 ``2021-03-01 ~ 2026-05-31``（1,918 天）；账务恒等式误差 > ``1e-12`` 即报错；分段指标（早期 ``2021-03-01 ~ 2023-11-30``、
近期 ``2023-12-01 ~ 2026-05-31``）由日权益按段起点重新基化。外部 Regime 乘数（``regime``，与面板小时轴对齐的数组）由包外的调用方算好传入，
``src/stat_arb`` 自己不读任何体制数据。

产物：``<output_dir>/<run_id>/``（不入库：信号表、基准档账本 / 成交 / 决策追踪、币池截面、汇总副本）与 ``<reports_dir>/<run_id>/``
（随代码入库：``summary.json`` / ``summary.md`` / ``config_snapshot.yaml``）。
"""
from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM, parse_utc, repo_path_text, resolve_path
from . import backtester as bt
from . import report as rp
from .signals import SignalParams, SignalTable, build_signals, is_decision
from .universe import DensePanel, UniverseParams, UniverseResult, build_dense, load_panel, monthly_pools, synthetic_panel

STAGE = "阶段二十六 Track 3：无监督 PCA / OU 统计套利（纯开发窗 2021-03 ~ 2026-05）"
IDENTITY_TOL = 1e-12
CONFIG_KEYS: tuple[str, ...] = ("run", "data", "universe", "signals", "trading", "cost", "diagnostics")
SEGMENTS: tuple[tuple[str, date, date], ...] = (("early_era", date(2021, 3, 1), date(2023, 11, 30)), ("recent_era", date(2023, 12, 1), date(2026, 5, 31)))
SEGMENT_LABELS: dict[str, str] = {"early_era": "早期牛熊段（2021-03 ~ 2023-11）", "recent_era": "近期开发段（2023-12 ~ 2026-05）"}
SMOKE_WINDOW: tuple[str, str, str] = ("2024-01-01", "2024-02-15", "2024-05-31 23:00:00")  # 冒烟：45 天预热 + 三个半月样本外（合成行情）


@dataclass(frozen=True)
class CostParams:
    """四档永续单边（含基准）+ Maker 专项档（1H 触价回退）。"""

    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker_one_way: float | None = 0.0003
    maker_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if self.fee_one_way <= 0 or not self.stress_levels or min(self.stress_levels) <= 0:
            raise ValueError("费用档必须 > 0")
        if self.maker_one_way is not None and (self.maker_one_way <= 0 or self.maker_taker_one_way <= 0):
            raise ValueError("Maker 档的两个费率必须 > 0（不配 Maker 档时 maker.one_way 写 null）")

    @property
    def base_tag(self) -> str:
        return f"{self.fee_one_way:.4%}"

    def levels(self) -> dict[str, bt.CostSpec]:
        if self.maker_one_way is None:
            return {f"{cost:.4%}": bt.CostSpec(cost, cost) for cost in sorted({*self.stress_levels, self.fee_one_way})}
        return bt.cost_levels(self.fee_one_way, self.stress_levels, self.maker_one_way, self.maker_taker_one_way)


@dataclass(frozen=True)
class StatArbParams:
    run_name: str
    run_id: str
    seed: int
    output_dir: Path
    reports_dir: Path
    panel_dir: Path
    start: datetime
    end: datetime
    oos_start: datetime
    oos_end: datetime
    sealed_from: datetime
    universe: UniverseParams
    signals: SignalParams
    rules: bt.TradingRules
    cost: CostParams
    shock_top_quantile: float


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
RUN_KEYS: tuple[str, ...] = ("name", "seed", "output_dir", "reports_dir")
DATA_KEYS: tuple[str, ...] = ("panel_dir", "start", "end", "oos_start", "oos_end", "sealed_from")
UNIVERSE_KEYS: tuple[str, ...] = ("min_list_bars", "adv_window_bars", "min_adv_usd", "top_n", "missing_window_bars", "max_missing_ratio", "stablecoin_bases")
SIGNAL_KEYS: tuple[str, ...] = (
    "kind", "n_components", "pca_window_hours", "min_valid_bars", "min_active_symbols", "ret_clip_1h", "zero_intercept_ols", "ou_halflife_hours_range",
    "s_score_clip", "cs_demean", "vol_window_hours",
)
TRADING_KEYS: tuple[str, ...] = tuple(field.name for field in fields(bt.TradingRules))
COST_KEYS: tuple[str, ...] = ("fee_one_way", "stress_levels", "maker")
MAKER_KEYS: tuple[str, ...] = ("one_way", "taker_one_way")
DIAGNOSTICS_KEYS: tuple[str, ...] = ("shock_top_quantile",)


def _section(cfg: Mapping[str, Any], name: str, allowed: tuple[str, ...]) -> dict[str, Any]:
    if name not in cfg:
        raise ValueError(f"配置缺少 {name} 段")
    section = dict(cfg[name])
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise ValueError(f"{name} 段有未约定的键：{unknown}")
    return section


def _moment(value: Any, name: str) -> datetime:
    parsed = parse_utc(value)
    if parsed is None:
        raise ValueError(f"{name} 必须给出 UTC 日期 / 日期时间")
    return parsed


def load_params(cfg: Mapping[str, Any], *, run_id: str | None = None, smoke: bool = False) -> StatArbParams:
    """解析并校验配置（任何未约定的键、越界的常数、越过封存起点的窗口都报错）。``smoke`` 时窗口换成合成行情的冒烟窗、币池门槛放宽。"""
    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"配置顶层有未约定的段：{unknown}")
    run = _section(cfg, "run", RUN_KEYS)
    if not str(run.get("name") or "").strip():
        raise ValueError("run.name 必须给出")
    name = str(run["name"]).strip()
    seed = int(run.get("seed", 42))
    out_dir, rep_dir = resolve_path(str(run.get("output_dir", "outputs"))), resolve_path(str(run.get("reports_dir", "reports/stat_arb")))
    if smoke:
        start, oos_start, end = (_moment(item, "冒烟窗") for item in SMOKE_WINDOW)
        oos_end = end
        sealed_from, panel_dir = DEV_SEALED_FROM, resolve_path("outputs") / "_smoke_panel"
    else:
        data = _section(cfg, "data", DATA_KEYS)
        start, end = _moment(data.get("start"), "data.start"), _moment(data.get("end"), "data.end")
        oos_start, oos_end = _moment(data.get("oos_start"), "data.oos_start"), _moment(data.get("oos_end"), "data.oos_end")
        sealed_from, panel_dir = _moment(data.get("sealed_from"), "data.sealed_from"), resolve_path(str(data.get("panel_dir") or ""))
    if not start < oos_start <= end or not oos_start <= oos_end <= end:
        raise ValueError(f"需要 data.start < data.oos_start <= data.oos_end <= data.end，得到 {start} / {oos_start} / {oos_end} / {end}")
    universe = _section(cfg, "universe", UNIVERSE_KEYS)
    bases = universe.get("stablecoin_bases")
    defaults: dict[str, Any] = {"min_list_bars": 720, "adv_window_bars": 168, "min_adv_usd": 1.0, "top_n": 10, "missing_window_bars": 24} if smoke else {}
    universe_params = UniverseParams(
        min_list_bars=int(defaults.get("min_list_bars", universe.get("min_list_bars", 4320))),
        adv_window_bars=int(defaults.get("adv_window_bars", universe.get("adv_window_bars", 720))),
        min_adv_usd=float(defaults.get("min_adv_usd", universe.get("min_adv_usd", 50_000_000.0))), top_n=int(defaults.get("top_n", universe.get("top_n", 20))),
        missing_window_bars=int(defaults.get("missing_window_bars", universe.get("missing_window_bars", 168))), max_missing_ratio=float(universe.get("max_missing_ratio", 0.05)),
        stablecoin_bases=frozenset(str(item) for item in bases) if bases is not None else UniverseParams().stablecoin_bases,
    )
    signal = _section(cfg, "signals", SIGNAL_KEYS)
    kind = str(signal.get("kind") or "")
    if signal.get("zero_intercept_ols", True) is not True:
        raise ValueError("zero_intercept_ols 只能是 true（登记 K26-9：特质偏离必须来自零截距 OLS）")
    halflife = signal.get("ou_halflife_hours_range", [6.0, 72.0])
    if not isinstance(halflife, (list, tuple)) or len(halflife) != 2:
        raise ValueError("ou_halflife_hours_range 必须是 [下限, 上限]")
    components = signal.get("n_components")
    signal_params = SignalParams(
        kind=kind, n_components=None if components is None else int(components), window_hours=int(signal.get("pca_window_hours", 168)),
        min_valid_bars=int(48 if smoke else signal.get("min_valid_bars", 152)), min_active_symbols=int(4 if smoke else signal.get("min_active_symbols", 6)),
        ret_clip=float(signal.get("ret_clip_1h", 0.25)), ou_halflife_hours=(float(halflife[0]), float(halflife[1])), s_clip=float(signal.get("s_score_clip", 5.0)),
        cs_demean=bool(signal.get("cs_demean", True)), vol_window_hours=int(signal.get("vol_window_hours", 72)),
    )
    trading = {key: value for key, value in _section(cfg, "trading", TRADING_KEYS).items() if value is not None}
    rules = replace(bt.TradingRules(), **trading) if trading else bt.TradingRules()
    cost_section = _section(cfg, "cost", COST_KEYS)
    maker = cost_section.get("maker")
    maker = None if maker is None else _section({"maker": maker}, "maker", MAKER_KEYS)
    cost = CostParams(
        fee_one_way=float(cost_section.get("fee_one_way", 0.0008)), stress_levels=tuple(float(item) for item in cost_section.get("stress_levels", (0.0005, 0.0008, 0.0010, 0.0015))),
        maker_one_way=None if maker is None or maker.get("one_way") is None else float(maker["one_way"]),
        maker_taker_one_way=float((maker or {}).get("taker_one_way", 0.0008)),
    )
    diagnostics = _section(cfg, "diagnostics", DIAGNOSTICS_KEYS) if "diagnostics" in cfg else {}
    return StatArbParams(
        run_name=name, run_id=run_id or name, seed=seed, output_dir=out_dir, reports_dir=rep_dir, panel_dir=panel_dir, start=start, end=end,
        oos_start=oos_start, oos_end=oos_end, sealed_from=sealed_from, universe=universe_params, signals=signal_params, rules=rules, cost=cost,
        shock_top_quantile=float(diagnostics.get("shock_top_quantile", 0.05)),
    )


def resolved_params(params: StatArbParams) -> dict[str, Any]:
    """配置快照里的 ``resolved``：解析后的全部参数（路径写成仓库相对路径，日期写成 ISO）。"""
    out: dict[str, Any] = {}
    for field in fields(params):
        value = getattr(params, field.name)
        if is_dataclass(value) and not isinstance(value, type):
            out[field.name] = {item.name: getattr(value, item.name) for item in fields(value)}
        else:
            out[field.name] = value
    for key in ("output_dir", "reports_dir", "panel_dir"):
        out[key] = repo_path_text(getattr(params, key))
    return out


def yamlable(value: Any) -> Any:
    """把解析后的参数写成可安全序列化的 Python 对象（frozenset → 排序列表，date / datetime → ISO，Path → 文本）。"""
    if isinstance(value, dict):
        return {str(key): yamlable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yamlable(item) for item in value]
    if isinstance(value, frozenset):
        return sorted(str(item) for item in value)
    if isinstance(value, Path):
        return repo_path_text(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


# --------------------------------------------------------------------------------------
# 运行与落盘
# --------------------------------------------------------------------------------------
def jsonable(value: Any) -> Any:
    """汇总里的 numpy / Polars 标量 → Python 标量，数组 → 列表，日期 → ISO。"""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return repo_path_text(value)
    return value


def config_line(params: StatArbParams) -> str:
    s, r = params.signals, params.rules
    return (
        f"{s.kind}" + (f" K={s.n_components}" if s.n_components is not None else "") + f" · {r.decision_hours}H 决策 · 入场 ±{r.entry_z:.2f} / 平仓 ±{r.exit_z:.2f}"
        f" · 最长持有 {r.max_hold_hours}h · 净敞口上限 {r.net_exposure_cap:.2f} · 目标波动 {r.target_vol_ann:.2f} / N_eff {r.n_eff:g}"
        + (f" · 资金费过滤 {r.funding_filter_24h_cap:.4%}" if r.funding_filter_24h_cap > 0 else "")
    )


def build_summary(
    params: StatArbParams, universe: UniverseResult, table: SignalTable, replayed: Mapping[str, Any], *, data_info: dict[str, Any], elapsed: float,
    signal_hours: int, signal_rows: int, regime_code: str | None = None,
) -> dict[str, Any]:
    """``signal_hours`` / ``signal_rows``：主相位（相位 0）决策时点的个数与这些时点上的信号行数（信号表另含敏感性相位的时点）。"""
    base = replayed["levels"][params.cost.base_tag]
    sizes = [len(members) for members in universe.pools.values()]
    rows_per_hour = float(signal_rows / signal_hours) if signal_hours else 0.0
    trace = replayed["trace"]
    return {
        "run_id": params.run_id, "run_name": params.run_name, "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "smoke": bool(data_info["smoke"]),
        "stage": STAGE, "data": data_info,
        "window": {
            "panel_start": params.start.isoformat(), "panel_end": params.end.isoformat(), "oos_start": params.oos_start.isoformat(), "oos_end": params.oos_end.isoformat(),
            "n_days": int(base["metrics"]["n_days"]), "n_decisions": int(base["counts"]["n_decisions"]), "n_hours": int(replayed["ledger"].height),
        },
        "universe": {
            "n_symbols": int(universe.frame["symbol"].n_unique()), "pool_size_min": int(min(sizes)) if sizes else 0,
            "pool_size_median": float(pl.Series(sizes).median()) if sizes else 0.0, "pool_size_max": int(max(sizes)) if sizes else 0,
            "n_pool_symbols": len({symbol for members in universe.pools.values() for symbol in members}), "n_months": len(universe.pools),
        },
        "signals": {
            "kind": params.signals.kind, "n_components": params.signals.n_components, "n_rows": int(len(table)), "n_signal_hours": int(signal_hours),
            "n_signal_rows": int(signal_rows), "mean_rows_per_hour": rows_per_hour,
            "params": {item.name: getattr(params.signals, item.name) for item in fields(params.signals)},
        },
        "trading": {item.name: getattr(params.rules, item.name) for item in fields(params.rules)},
        "cost": {
            "fee_one_way": params.cost.fee_one_way, "stress_levels": list(params.cost.stress_levels), "base_tag": params.cost.base_tag,
            "maker": None if params.cost.maker_one_way is None else {"one_way": params.cost.maker_one_way, "taker_one_way": params.cost.maker_taker_one_way},
            "order": list(replayed["levels"]),
        },
        "regime": None if regime_code is None else {"code": regime_code, "n_decisions": int(trace.height), "n_scaled": int((trace["regime"].to_numpy() < 1.0).sum())},
        "levels": replayed["levels"],
        "phases": {
            phase: {
                "sharpe": block["metrics"]["sharpe"], "total_return": block["metrics"]["total_return"], "max_drawdown": block["metrics"]["max_drawdown"],
                "annual_one_way_turnover": block["turnover"]["annual_one_way_turnover"], "identity_error": block["identity_error"],
                "segments": {name: {"sharpe": part["sharpe"], "total_return": part["total_return"]} for name, part in block["segments"].items()},
            }
            for phase, block in replayed["phases"].items()
        },
        "segments": {name: {"start": start.isoformat(), "end": end.isoformat(), "label": SEGMENT_LABELS[name]} for name, start, end in SEGMENTS},
        "config_line": config_line(params), "elapsed_sec": float(elapsed),
    }


def _write_summary_files(folder: Path, params: StatArbParams, summary: dict[str, Any], cfg: Mapping[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {"note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数", "config": yamlable(dict(cfg)), "resolved": yamlable(resolved_params(params))}
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
    (folder / "summary.json").write_text(json.dumps(jsonable(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (folder / "summary.md").write_text(rp.summary_markdown(summary), encoding="utf-8", newline="\n")


def save_outputs(params: StatArbParams, summary: dict[str, Any], cfg: Mapping[str, Any], *, dense: DensePanel, table: SignalTable, universe: UniverseResult, replayed: Mapping[str, Any]) -> Path:
    """把汇总与全部明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    folder = params.output_dir / params.run_id
    _write_summary_files(folder, params, summary, cfg)
    replayed["ledger"].write_csv(folder / "ledger_base.csv")
    replayed["fills"].write_csv(folder / "fills_base.csv")
    replayed["trace"].write_csv(folder / "trace_base.csv")
    universe.frame.write_csv(folder / "monthly_pools.csv")
    pl.DataFrame(
        {
            "timestamp": pl.Series([dense.time_of(int(i)) for i in table.hour_idx], dtype=pl.Datetime("ms", "UTC")),
            "symbol": pl.Series([dense.symbols[int(j)] for j in table.symbol_idx], dtype=pl.String),
            "score": pl.Series(table.score), "sigma_day": pl.Series(table.sigma_day),
        }
    ).write_parquet(folder / "signals.parquet")
    return folder


def save_report(params: StatArbParams, summary: dict[str, Any], cfg: Mapping[str, Any]) -> Path:
    """把运行汇总写入 ``<reports_dir>/<run_id>/``（随代码入库），返回该目录。"""
    folder = params.reports_dir / params.run_id
    _write_summary_files(folder, params, summary, cfg)
    return folder


def run_stat_arb(
    cfg: Mapping[str, Any], *, smoke: bool = False, save: bool = True, run_id: str | None = None, console: Any = None, write_report: bool = True,
    quiet: bool = False, regime: np.ndarray | None = None, regime_code: str | None = None, extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """一场统计套利回测：读面板 → 币池 → 信号 → 5 档成本 + 相位敏感性重放 → 汇总 → 落盘。返回汇总（``save`` 时另带 ``output_dir`` / ``report_dir``）。

    ``regime`` 给出时是与面板小时轴等长的乘数数组（外部 ``R0_DEF``），``regime_code`` 是它在汇总里的代号。``extra`` 是调用方要求原样写进汇总顶层的
    附加键（如 Regime 叠加格的格代号与来源运行），不得与本包自己的汇总键重名。
    """
    started = time.perf_counter()
    params = load_params(cfg, run_id=run_id, smoke=smoke)
    if (regime is None) != (regime_code is None):
        raise ValueError("regime 与 regime_code 必须同时给出")
    clash = sorted(set(extra or ()) & {"run_id", "run_name", "stage", "levels", "phases", "segments", "regime", "cost", "window", "data"})
    if clash:
        raise ValueError(f"extra 的键与本包的汇总键重名：{clash}")
    say = (lambda *args, **kwargs: None) if quiet else (console.print if console is not None else print)
    say(f"[1/5] 读取面板 {'' if smoke else repo_path_text(params.panel_dir)} {params.start:%Y-%m-%d} ~ {params.end:%Y-%m-%d %H:%M} UTC" + ("（合成行情）" if smoke else ""))
    panel = synthetic_panel(params.start, params.end) if smoke else load_panel(params.panel_dir, start=params.start, end=params.end, sealed_from=params.sealed_from)
    dense = build_dense(panel, params.start, params.end)
    if dense.hour_index(params.oos_end) >= dense.n_hours or dense.hour_index(params.oos_start) - params.signals.window_hours - 1 < 0:
        raise ValueError("样本外窗不在面板小时轴上，或决策起点之前不足 169 根 K 线")
    data_info = {
        "smoke": bool(smoke), "source": "synthetic" if smoke else repo_path_text(params.panel_dir), "n_rows": int(panel.height), "n_symbols": int(dense.n_symbols),
        "start": params.start.isoformat(), "end": params.end.isoformat(), "sealed_from": params.sealed_from.isoformat(),
    }
    universe = monthly_pools(dense, params.oos_start, params.oos_end, params.universe)
    sizes = [len(members) for members in universe.pools.values()]
    say(f"[2/5] 月度成熟 Top {params.universe.top_n} 币池（{len(universe.pools)} 次月初刷新；成员数最少 {min(sizes) if sizes else 0} / 最多 {max(sizes) if sizes else 0}）")
    say(f"[3/5] 信号 {params.signals.kind}" + (f"（K = {params.signals.n_components}）" if params.signals.n_components is not None else "") + f"，{params.rules.decision_hours}H 决策")
    table = build_signals(
        dense, universe.pools, params.oos_start, params.oos_end, params.signals, decision_hours=params.rules.decision_hours, phases=params.rules.phases,
    )
    base_hours = np.array([i for i in np.unique(table.hour_idx) if is_decision(dense.time_of(int(i)), params.rules.decision_hours)], dtype=np.int64)
    signal_rows = int(np.isin(table.hour_idx, base_hours).sum())
    say(f"      主相位决策时点 {base_hours.size} 个 × 平均每时点 {signal_rows / max(base_hours.size, 1):.1f} 个信号（信号表 {len(table)} 行，含敏感性相位）")
    say(f"[4/5] 逐小时账本 × {len(params.cost.levels())} 档费率（{params.oos_start:%Y-%m-%d} ~ {params.oos_end:%Y-%m-%d}）+ {len(params.rules.phases)} 个相位")
    levels = params.cost.levels()
    replayed = bt.replay(
        dense, universe.pools, table, params.rules, levels, base_tag=params.cost.base_tag, start=params.oos_start, end=params.oos_end, regime=regime, segments=SEGMENTS,
    )
    for label, block in [*((f"档 {tag}", item) for tag, item in replayed["levels"].items()), *((f"相位 {phase}", item) for phase, item in replayed["phases"].items())]:
        if block["identity_error"] > IDENTITY_TOL:
            raise RuntimeError(f"{label} 的账务恒等式误差 {block['identity_error']:.3e} 超过 {IDENTITY_TOL:.0e}")
    summary = build_summary(
        params, universe, table, replayed, data_info=data_info, elapsed=time.perf_counter() - started, signal_hours=int(base_hours.size), signal_rows=signal_rows,
        regime_code=regime_code,
    )
    summary["identity_tolerance"] = IDENTITY_TOL
    summary.update({str(key): value for key, value in (extra or {}).items()})
    say(f"[5/5] 汇总完成（总用时 {summary['elapsed_sec']:.1f}s）")
    for text in rp.report_sections(summary):
        say(text)
    if save:
        out_dir = save_outputs(params, summary, cfg, dense=dense, table=table, universe=universe, replayed=replayed)
        report_dir = None if smoke or not write_report else save_report(params, summary, cfg)
        summary["output_dir"], summary["report_dir"] = repo_path_text(out_dir), None if report_dir is None else repo_path_text(report_dir)
        say(f"全部产物已写入 {out_dir}（不入库）" + ("" if report_dir is None else f"；运行汇总已写入 {report_dir}（随代码入库）"))
    return summary


__all__ = [
    "CONFIG_KEYS", "CostParams", "IDENTITY_TOL", "SEGMENTS", "STAGE", "StatArbParams", "build_summary", "config_line", "jsonable", "load_params", "resolved_params",
    "run_stat_arb", "save_outputs", "save_report",
]
