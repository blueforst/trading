"""【RULE_EXP · 端到端流水线】读面板 → 月度币池 → 信号表 → 5 档成本的逐小时回放 → 汇总与落盘
（docs/TASK_BRIEF_PHASE19R_RULE_SCREEN.md；脚本入口 ``scripts/run_phase19r_rule_screen.py``）。

本模块只做工程编排：全部常数来自 ``configs/rule_exp/*.yaml``（任务书锁定的值），不提供任何调参入口；每场正式实验只跑一次。

一场实验的流程
--------------
1. 只读 ``outputs/p13a_dev_panels/{panel,aux_panel}``（入口断言 ``max(timestamp) < DEV_SEALED_FROM``），铺成稠密数组；
2. 每月初按严格因果口径刷新成熟永续池（与 ``P13_BASE`` 逐项一致，只换 ``top_n``）；
3. 在该策略的决策时钟上构造信号表（SMART_LS / RESID_MOM / SQUEEZE）；
4. 5 档成本各做一次完整独立重放（同一份信号，账本各自从初始权益出发）；
5. 汇总：每档的绩效、损益拆解、两种口径的换手、防空仓清单与成交结构、账本恒等式。

产物分两处
----------
* ``outputs/<run_id>/``（不入库）：信号表、基准档账本 / 成交明细 / 持仓段、汇总副本；
* ``reports/rule_exp/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。

数据根目录（``data_root``）：在 ``git worktree`` 里运行时，已落盘的面板只读自主检出目录——相对 ``data.panel_dir`` /
``data.aux_panel_dir`` 改按 ``data_root`` 解析，其余路径与产物仍落在本仓库根目录下。汇总与配置快照里登记的是**逻辑路径**
（配置原文的相对路径），与运行所在的检出位置无关。冒烟（``--smoke-test``）用合成面板跑通同一条流程（日历缩短），只写 ``outputs/``。
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rich.console import Console

from ..config import DEV_SEALED_FROM, REPO_ROOT, UTC, parse_utc, repo_path_text, resolve_path
from ..data.synthetic import make_synthetic_panel
from . import engine as en
from . import report as rp
from . import signals as sg
from . import world as wd

RUN_KEYS: tuple[str, ...] = ("name", "output_dir", "reports_dir")
DATA_KEYS: tuple[str, ...] = ("panel_dir", "aux_panel_dir", "start", "end", "btc_symbol", "sealed_from")
WINDOW_KEYS: tuple[str, ...] = ("score_start", "score_end")
SMART_KEYS: tuple[str, ...] = ("vol_window_bars", "smart_z_window_bars", "smart_z_min_valid_bars", "oi_lookback_hours")
RESID_KEYS: tuple[str, ...] = ("vol_window_bars", "beta_window_days", "beta_min_obs", "horizons_days", "horizon_weights", "min_members", "entry_quantile")
SQUEEZE_KEYS: tuple[str, ...] = (
    "vol_window_bars", "atr_bars", "atr_min_valid_bars", "compression_window_bars", "compression_min_valid_bars", "compression_quantile",
    "channel_bars", "channel_min_valid_bars", "oi_lookback_hours",
)
STRATEGY_KEYS: dict[str, tuple[str, ...]] = {sg.SMART_LS: SMART_KEYS, sg.RESID_MOM: RESID_KEYS, sg.SQUEEZE: SQUEEZE_KEYS}
PYR_KEYS: tuple[str, ...] = ("add_steps", "lock_atr")  # 只在 trading.pyramiding 为真时允许
LOOKBACK_HOURS: dict[str, int] = {  # 各策略在计分起点之前必须已经完整的最长回看窗（信号 + 币池 30 天 ADV 预热）
    sg.SMART_LS: 30 * 24, sg.RESID_MOM: (30 + 14) * 24, sg.SQUEEZE: 30 * 24,
}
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
    """永续单边四档（含基准）与小资金 Maker 专项档（常规调仓 / 缺线强平与止损）。"""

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
    def levels(self) -> dict[str, en.CostSpec]:
        return en.cost_levels(self.fee_one_way, self.stress_levels, self.maker_one_way, self.maker_taker_one_way)

    @property
    def order(self) -> list[str]:
        return [f"{cost:.4%}" for cost in sorted(self.stress_levels)] + [en.MAKER]


@dataclass(frozen=True)
class RunParams:
    """一份 RULE_EXP 实验配置解析后的全部参数（未约定的键在 :func:`load_params` 里直接报错）。"""

    run_name: str
    run_id: str
    output_dir: Path
    reports_dir: Path
    panel_dir: Path
    aux_panel_dir: Path
    panel_text: str  # 配置里的逻辑路径（汇总与快照登记它，与检出位置无关）
    aux_text: str
    data_start: datetime
    data_end: datetime
    score_start: datetime
    score_end: datetime
    btc_symbol: str
    sealed_from: datetime
    universe: wd.UniverseParams
    signals: sg.SignalParams
    rules: en.TargetRules | en.SqueezeRules
    ledger: en.LedgerRules
    cost: CostParams

    @property
    def n_days(self) -> int:
        return int((self.score_end.date() - self.score_start.date()).days) + 1

    @property
    def n_months(self) -> float:
        return self.n_days / 30.4375

    @property
    def family(self) -> str:
        return "squeeze" if isinstance(self.rules, en.SqueezeRules) else "target"

    def config_line(self) -> str:
        """报告抬头里的信号与交易规则一行。"""
        sig, rules, label = self.signals, self.rules, sg.KIND_LABELS[self.signals.kind]
        if sig.kind == sg.SMART_LS:
            text = (
                f"div = ln(大户多空持仓比) − ln(全市场多空账户比)，div_z = {sig.smart_z_window_bars} 柱 4H 因果滚动 Z-score；"
                f"|div_z| ≥ {rules.entry_z:g} 顺大户开仓、|div_z| ≤ {rules.exit_z:g} 平仓，仅 oi_chg_{sig.oi_lookback_hours}h > 0 时允许开仓；每日 UTC 00 决策"
            )
        elif sig.kind == sg.RESID_MOM:
            horizons = " / ".join(f"{h} 日" for h in sig.horizons_days)
            text = (
                f"日收益对 BTC 的 {sig.beta_window_days} 日因果滚动 OLS 残差动量（{horizons}波动率调整等权复合），截面去均值；"
                f"上 / 下 {sig.entry_quantile:.0%} 分位开仓、过中位数平仓；每日 UTC 00 决策"
            )
        else:
            text = (
                f"ATR_{sig.atr_bars} / close 处于 {sig.compression_window_bars} 柱最低 {sig.compression_quantile:.0%} 分位且 "
                f"oi_chg_{sig.oi_lookback_hours}h > 0 时，{sig.channel_bars} 柱唐奇安突破建底仓；初始止损 {rules.stop_atr:g} × ATR"
            )
            if rules.pyramiding:
                lock = "保本" if len(rules.add_steps) == 1 else f"先保本、再锁定 {rules.lock_atr:g} × N 利润"
                text += "；" + lock + "的倒金字塔滚仓（" + "、".join(f"浮盈 ≥ {level:g} × N 加 {fraction:g}× 底仓" for level, fraction in rules.add_steps) + "，N = 入场 ATR）"
            text += f"；{rules.trail_atr:g} × ATR 移动止损离场；每 4H 决策"
        if isinstance(rules, en.TargetRules):
            text += (
                f"；逆波动定仓（{sig.vol_window_bars // 24} 日已实现日波动截断 [{rules.sigma_min:g}, {rules.sigma_max:g}]，目标波动 "
                f"{rules.target_vol_ann:.0%}、N_eff {rules.n_eff:g}、单币上限 {rules.max_single_weight:.2f}），净敞口上限 {rules.net_exposure_cap:.2f}，"
                f"总杠杆上限 {rules.max_gross_leverage:.2f}，防抖死区 {rules.rebalance_deadband:.2f}"
            )
        else:
            text += (
                f"，单笔风险 {rules.risk_per_trade:.1%} 权益，单币上限 {rules.max_single_weight:.0%}，总杠杆上限 {rules.max_gross_leverage:.2f}×"
            )
        return f"{label}：{text}；缺线 {self.ledger.stale_hours}h 强平"


def _path(text: str, data_root: Path | None, *, is_data: bool) -> tuple[Path, str]:
    """配置里的路径 → ``(解析后的绝对路径, 逻辑路径文本)``：数据段里的相对路径在给出 ``data_root`` 时改按它解析。"""
    path = Path(str(text))
    if path.is_absolute():
        return path, repo_path_text(path)
    resolved = ((Path(data_root) if is_data and data_root else REPO_ROOT) / path).resolve()
    return resolved, path.as_posix()


def load_params(cfg: dict[str, Any], *, run_id: str | None = None, data_root: str | Path | None = None) -> RunParams:
    """把一份 RULE_EXP 实验配置解析成 :class:`RunParams`（未约定的键直接报错；封存声明与窗口边界一并核对）。"""
    if extra := set(cfg) - {"run", "data", "window", "universe", "strategy", "trading", "ledger", "cost"}:
        raise ValueError(f"配置顶层有未约定的段: {sorted(extra)}")
    run = _section(cfg, "run", set(RUN_KEYS))
    data = _section(cfg, "data", set(DATA_KEYS))
    window = _section(cfg, "window", set(WINDOW_KEYS))
    universe = _section(cfg, "universe", set(wd.UniverseParams.__dataclass_fields__))
    kind = str((cfg.get("strategy") or {}).get("kind"))
    if kind not in sg.KINDS:
        raise ValueError(f"strategy.kind 只能是 {sg.KINDS} 之一，得到 {kind!r}")
    strategy = _section(cfg, "strategy", {"kind", kind})  # 只允许 kind 与它自己那一段
    ledger = _section(cfg, "ledger", set(en.LedgerRules.__dataclass_fields__))
    cost = _section(cfg, "cost", {"fee_one_way", "stress_levels", "maker"})
    maker = _section(cost, "maker", {"one_way", "taker_one_way"})
    block = _section(strategy, kind, set(STRATEGY_KEYS[kind]))
    block = {key: (tuple(value) if isinstance(value, list) else value) for key, value in block.items()}
    signals = sg.SignalParams(kind=kind, **block)
    squeeze = kind == sg.SQUEEZE
    trading = _section(cfg, "trading", set((en.SqueezeRules if squeeze else en.TargetRules).__dataclass_fields__))
    if squeeze:
        if not trading.get("pyramiding", False) and set(trading) & set(PYR_KEYS):
            raise ValueError("trading.add_steps / lock_atr 只在 trading.pyramiding 为真时允许")
        trading = {**trading, "add_steps": tuple(tuple(step) for step in trading.get("add_steps", en.SqueezeRules().add_steps))}
        rules = en.SqueezeRules(**trading)
    else:
        rules = en.TargetRules(**trading)
    sealed_from = _datetime(data["sealed_from"], "data.sealed_from")
    if sealed_from != DEV_SEALED_FROM:
        raise ValueError(f"data.sealed_from 必须是 {DEV_SEALED_FROM.isoformat()}（RULE_EXP 只在开发与内部验证池上研究，AGENTS.md 第 6 节）")
    bases = universe.get("stablecoin_bases")
    name = str(run["name"])
    panel_dir, panel_text = _path(data["panel_dir"], Path(data_root) if data_root else None, is_data=True)
    aux_dir, aux_text = _path(data["aux_panel_dir"], Path(data_root) if data_root else None, is_data=True)
    params = RunParams(
        run_name=name, run_id=run_id or name, output_dir=resolve_path(run["output_dir"]), reports_dir=resolve_path(run["reports_dir"]),
        panel_dir=panel_dir, aux_panel_dir=aux_dir, panel_text=panel_text, aux_text=aux_text,
        data_start=_datetime(data["start"], "data.start"), data_end=_datetime(data["end"], "data.end"),
        score_start=_datetime(window["score_start"], "window.score_start"), score_end=_datetime(window["score_end"], "window.score_end"),
        btc_symbol=str(data.get("btc_symbol", "BTC/USDT:USDT")), sealed_from=sealed_from,
        universe=wd.UniverseParams(
            min_list_bars=int(universe["min_list_bars"]), adv_window_bars=int(universe["adv_window_bars"]), min_adv_usd=float(universe["min_adv_usd"]),
            top_n=int(universe["top_n"]), missing_window_bars=int(universe["missing_window_bars"]), max_missing_ratio=float(universe["max_missing_ratio"]),
            stablecoin_bases=frozenset(str(base) for base in bases) if bases is not None else wd.UniverseParams().stablecoin_bases,
        ),
        signals=signals, rules=rules, ledger=en.LedgerRules(**ledger),
        cost=CostParams(
            fee_one_way=float(cost["fee_one_way"]), stress_levels=tuple(float(c) for c in cost["stress_levels"]),
            maker_one_way=float(maker["one_way"]), maker_taker_one_way=float(maker["taker_one_way"]),
        ),
    )
    _check_windows(params)
    return params


def _check_windows(params: RunParams) -> None:
    """窗口边界：数据右端严格早于封存起点；计分窗落在数据窗内且各边界是 1H 整点；面板起点是 UTC 00:00（4H 柱与自然日对齐）；预热覆盖最长回看窗。"""
    if params.data_end >= params.sealed_from:
        raise ValueError(f"data.end = {params.data_end.isoformat()} 越过封存起点 {params.sealed_from.isoformat()}：此后的数据已封存，不读取（AGENTS.md 第 6 节）")
    if not params.data_start < params.score_start <= params.score_end <= params.data_end:
        raise ValueError("需要 data.start < window.score_start <= window.score_end <= data.end")
    for label, stamp in (("data.start", params.data_start), ("data.end", params.data_end), ("window.score_start", params.score_start), ("window.score_end", params.score_end)):
        if stamp.minute or stamp.second or stamp.microsecond:
            raise ValueError(f"{label} 必须落在 1H 整点上")
    if params.data_start.hour:
        raise ValueError("data.start 必须是 UTC 00:00 整点（4H 柱与自然日按 UTC 对齐）")
    warmup = (params.score_start - params.data_start) / wd.HOUR
    need = max(LOOKBACK_HOURS[params.signals.kind], 30 * 24)
    if warmup < need:
        raise ValueError(f"计分起点之前的预热只有 {warmup:.0f} 个小时，不足最长回看窗与 30 天 ADV 预热（{need} 小时）")


def smoke_params(params: RunParams) -> RunParams:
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
    dense: wd.DensePanel
    aux: wd.AuxPanel
    universe: wd.UniverseResult
    table: sg.SignalTable
    btc_ret: dict
    info: dict[str, Any]


_BASE: dict[tuple, tuple[wd.DensePanel, wd.AuxPanel, dict[str, Any]]] = {}  # 进程内缓存：同一份面板只读一次（--all 连跑四场时复用）


def load_base(params: RunParams, *, smoke: bool) -> tuple[wd.DensePanel, wd.AuxPanel, dict[str, Any]]:
    """读面板 → 稠密数组 → 扩展数组（只读开发验证面板，零新下载）。合成面板（冒烟）的扩展面板由固定种子的噪声合成。"""
    key = (smoke, None if smoke else params.panel_dir, None if smoke else params.aux_panel_dir, params.data_start, params.data_end)
    if key in _BASE:
        return _BASE[key]
    started = time.perf_counter()
    if smoke:
        panel, aux_frame, source = make_synthetic_panel(**SMOKE_PANEL), None, "synthetic"
    else:
        panel, aux_frame = wd.load_panels(
            params.panel_dir, params.aux_panel_dir, start=params.data_start, end=params.data_end, sealed_from=params.sealed_from,
        )
        source = params.panel_text
    dense = wd.build_dense(panel, params.data_start, params.data_end)
    n_rows, n_symbols = int(panel.height), int(dense.n_symbols)
    del panel
    aux = wd.synthetic_aux(dense) if smoke else wd.build_aux(dense, aux_frame)  # type: ignore[arg-type]
    del aux_frame
    info = {"source": source, "n_rows": n_rows, "n_symbols": n_symbols, "n_hours": int(dense.n_hours), "load_seconds": time.perf_counter() - started}
    _BASE[key] = (dense, aux, info)
    return _BASE[key]


def build_world(params: RunParams, *, smoke: bool) -> World:
    """稠密数组 → 月度币池 → 信号表 → BTC 日收益。"""
    started = time.perf_counter()
    dense, aux, info = load_base(params, smoke=smoke)
    universe = wd.monthly_pools(dense, params.score_start, params.score_end, params.universe)
    table = sg.build_table(dense, aux, universe.pools, params.score_start, params.score_end, params.signals, btc_symbol=params.btc_symbol)
    btc_ret = en.btc_daily_returns(dense, params.btc_symbol, params.score_start, params.score_end)
    info = {**info, "build_seconds": time.perf_counter() - started}
    return World(dense=dense, aux=aux, universe=universe, table=table, btc_ret=btc_ret, info=info)


# --------------------------------------------------------------------------------------
# 汇总与落盘
# --------------------------------------------------------------------------------------
def build_summary(params: RunParams, world: World, replayed: dict[str, Any], *, smoke: bool) -> dict[str, Any]:
    """一场实验的汇总字典（可直接 ``json.dumps``；逐小时账本、成交明细与信号表另存 ``outputs/``）。"""
    members = [len(world.universe.pools[stamp]) for stamp in sorted(world.universe.pools)]
    sig, rules = params.signals, params.rules
    return {
        "run_id": params.run_id, "run_name": params.run_name, "stage": rp.STAGE, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": smoke,
        "data": {
            "source": world.info["source"], "n_rows": world.info["n_rows"], "n_symbols": world.info["n_symbols"],
            "panel_dir": params.panel_text, "aux_panel_dir": params.aux_text, "sealed_from": params.sealed_from,
        },
        "window": {
            "panel_start": params.data_start, "panel_end": params.data_end, "score_start": params.score_start, "score_end": params.score_end,
            "n_days": params.n_days, "n_months": params.n_months,
        },
        "strategy": {**dataclasses.asdict(sig), "label": sg.KIND_LABELS[sig.kind]},
        "universe": dataclasses.asdict(params.universe) | {"stablecoin_bases": sorted(params.universe.stablecoin_bases)},
        "trading": {**dataclasses.asdict(rules), "family": params.family},
        "ledger": dataclasses.asdict(params.ledger),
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
        "coverage": dict(world.table.coverage),
        "levels": replayed["levels"],
    }


def snapshot_document(cfg: dict[str, Any], params: RunParams) -> dict[str, Any]:
    """配置快照：``config`` 是运行时读取的原始配置，``resolved`` 是解析后的全部参数（数据路径记逻辑路径，与检出位置无关）。"""
    return {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数（数据段记逻辑路径；冒烟运行时 resolved 是缩短后的合成日历）",
        "config": cfg,
        "resolved": {
            "run": {"name": params.run_name, "output_dir": params.output_dir, "reports_dir": params.reports_dir},
            "data": {
                "panel_dir": params.panel_text, "aux_panel_dir": params.aux_text, "start": params.data_start, "end": params.data_end,
                "btc_symbol": params.btc_symbol, "sealed_from": params.sealed_from,
            },
            "window": {"score_start": params.score_start, "score_end": params.score_end},
            "universe": dataclasses.asdict(params.universe) | {"stablecoin_bases": sorted(params.universe.stablecoin_bases)},
            "strategy": dataclasses.asdict(params.signals), "trading": dataclasses.asdict(params.rules), "ledger": dataclasses.asdict(params.ledger),
            "cost": dataclasses.asdict(params.cost),
        },
    }


def signal_frame(table: sg.SignalTable) -> pl.DataFrame:
    """信号表的长表（决策时点 × 当月币池成员）。"""
    columns: dict[str, Any] = {
        "timestamp": pl.Series([table.time_of(row) for row in range(table.n)], dtype=pl.Datetime("ms", "UTC")),
        "symbol": [table.symbols[j] for j in table.symbol_idx], "score": table.score, "sigma_day": table.sigma_day, "gate": table.gate,
    }
    columns.update(table.raw)
    if table.kind == sg.RESID_MOM:
        columns.update(q_hi=table.q_hi, q_lo=table.q_lo)
    if table.kind == sg.SQUEEZE:
        columns.update(breakout=table.breakout, compressed=table.compressed, atr=table.atr, ref_close=table.ref_close)
    return pl.DataFrame(columns)


def save_outputs(params: RunParams, world: World, summary: dict[str, Any], replayed: dict[str, Any], cfg: dict[str, Any], markdown: str) -> Path:
    """把信号表、基准档账本 / 成交明细 / 持仓段写进 ``outputs/<run_id>/``（不入库）。"""
    out_dir = params.output_dir / params.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if world.table.n:
        signal_frame(world.table).write_parquet(out_dir / "signals.parquet")
    result = replayed["result"]
    result.ledger.write_csv(out_dir / "ledger_base.csv")
    result.fills.write_csv(out_dir / "fills_base.csv")
    result.episodes.write_csv(out_dir / "episodes_base.csv")
    rp.write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8", newline="\n")
    rp.write_yaml(out_dir / "config_snapshot.yaml", snapshot_document(cfg, params))
    return out_dir


def run_rule_exp(
    cfg: dict[str, Any], *, smoke: bool = False, save: bool = True, run_id: str | None = None, console: Console | None = None,
    write_report: bool = True, quiet: bool = False, data_root: str | Path | None = None,
) -> dict[str, Any]:
    """跑一场 RULE_EXP 实验（5 档成本）。冒烟只写 ``outputs/``；正式运行另把汇总写进 ``reports/rule_exp/<run_id>/``。

    ``quiet`` 为真（真实数据上的静默干跑）时不打印任何汇总表：只走完全部代码路径，不看绩效数字。
    """
    started = time.perf_counter()
    formal = load_params(cfg, data_root=data_root)
    params = smoke_params(formal) if smoke else formal
    if run_id is not None and not smoke:
        params = dataclasses.replace(params, run_id=run_id)
    con = console or rp.make_console()
    con.print(f"[1/3] 读取面板、刷新月度币池并构造信号表（{params.run_id}，{sg.KIND_LABELS[params.signals.kind]}）...")
    world = build_world(params, smoke=smoke)
    sizes = [len(members) for members in world.universe.pools.values()]
    con.print(
        f"      {world.info['n_rows']:,} 行 / {world.info['n_symbols']} 个合约，{world.table.n:,} 个币种时点（读取 {world.info['load_seconds']:.1f} 秒、"
        f"构造 {world.info['build_seconds']:.1f} 秒）；月度币池平均 {np.mean(sizes):.1f} 个成员"
    )
    con.print("[2/3] 5 档成本完整独立重放 ...")
    replayed = en.replay(
        world.dense, world.universe.pools, world.table, params.rules, params.ledger, params.cost.levels, base_tag=params.cost.base_tag,
        start=params.score_start, end=params.score_end, btc_ret=world.btc_ret,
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
    "LOOKBACK_HOURS", "PYR_KEYS", "RunParams", "SMOKE_PANEL", "SMOKE_SCORE_END", "SMOKE_SCORE_START", "SMOKE_START", "STRATEGY_KEYS", "World",
    "build_summary", "build_world", "load_base", "load_params", "run_rule_exp", "save_outputs", "signal_frame", "smoke_params",
    "snapshot_document",
]
