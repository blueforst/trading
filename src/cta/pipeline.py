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

阶段五（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 2 节）——全部是可选项，不配置就不出现，旧配置的汇总与快照逐字节不变
------------------------------------------------------------------------------------------------
* ``rules.mode: continuous`` + ``continuous`` 配置段：连续预测 + 惰性缓冲带 CTA（:mod:`src.cta.continuous`），
  汇总多出顶层键 ``phase5``（决策点计数），``outputs/`` 另存逐笔成交明细 ``fills.csv``；
* ``cost.maker``：小资金 Maker 调仓专项档（常规调仓按 Maker 费率、止损 / 缺线强平按 Taker 费率，整条账本独立重跑），
  汇总多出顶层键 ``maker_stress``；
* ``run.audit_concentration: true``：单笔 / 单币利润集中度审计，汇总多出顶层键 ``concentration``；
* :func:`prepare_cta_inputs` 把“币池 → 信号 → 1H 行情”单独拆出，统一账户组合层（``src/portfolio/``）与这里共用同一份输入。

阶段八（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1）——全部是可选项，默认关闭时汇总的键集、报告的小节与配置快照逐字节不变
----------------------------------------------------------------------------------------------------
* ``data.spot_panel_dir`` + ``universe.require_spot_match: true``：币池只收当月有已验证现货匹配的成熟合约
  （:func:`src.cta.universe.monthly_spot_matches`），``outputs/`` 另存逐月匹配表 ``spot_matches.csv``；
* ``rules.require_spot_delta_confirm: true``：入场上另要求信号柱的现货主动买卖失衡与方向同号；被它拦下的候选开仓计入
  ``stage2.entries.n_blocked_spot``；
* 只要给了现货面板，汇总就多出顶层键 ``spot_flow``：全部已平仓交易按开仓信号柱分成「现货同向确认组」与「仅永续背离组」
  （笔数、24 小时前向净收益、止损离场率、胜率、盈亏比）以及前 5% 大盈利交易的保留率（:func:`spot_flow_audit`）。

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
import re
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from rich.console import Console
from rich.table import Table

from ..config import UTC, get_section, parse_utc, resolve_path, repo_path_text
from ..data.panel_builder import read_panel
from ..data.synthetic import make_synthetic_panel
from ..judge import backtester as bt
from ..judge import universe as un
from . import backtester as cta
from .continuous import ContinuousParams
from .signals import SPOT_RATIO_COLUMN, SignalParams, add_spot_delta, compute_signals, is_valid_bar, spot_delta_bars
from .universe import (
    SpotMatchParams, allowed_by_month, make_synthetic_spot, month_starts, monthly_pools, monthly_spot_matches, pool_members, read_spot_panel,
)

SHARPE_FLOOR = 1.5  # 验收门槛（docs/PHASE4_CTA_SPEC.md 0）
STAGE2_SHARPE_FLOOR = 1.0  # Stage 2 立项参考线：纯规则 Stage 1 基线净夏普 ≥ 1.0 且逻辑稳健
MAX_DRAWDOWN_FLOOR = -0.20
SMOKE_SYMBOLS = 40
SMOKE_OOS_DAYS = 138  # 冒烟模式样本外窗口的天数；合成面板长度 = 预热天数 + 138 天（Stage 1 / Stage 2 的 62 + 138 = 200 天，不变）
TOP_SYMBOLS = 10  # 逐币贡献表列出的交易最频繁合约数
FILLS_FILE = "fills.csv"  # 连续模式（阶段五）另存的逐笔成交明细
SPOT_MATCH_FILE = "spot_matches.csv"  # 阶段八：启用现货匹配时另存的逐月永续—现货匹配表
PHASE5_KEYS: tuple[str, ...] = ("continuous", "maker_cost", "audit_concentration")  # 阶段五的可选字段（未启用时不写进配置快照）
PHASE7_RULE_KEYS: tuple[str, ...] = ("short_btc_regime_gate", "short_btc_ema_bars")  # 阶段七的大盘门控（未启用时不写进配置快照）
PHASE8_UNIVERSE_KEYS: tuple[str, ...] = ("require_spot_match", "spot_ratio_min", "spot_ratio_max", "spot_ratio_window_bars")  # 阶段八的现货匹配（裁判层不认识，单独摘出）
SPOT_KEY_RENAME: dict[str, str] = {
    "require_spot_match": "require", "spot_ratio_min": "ratio_min", "spot_ratio_max": "ratio_max", "spot_ratio_window_bars": "window_bars",
}  # 配置里的键名 → :class:`SpotMatchParams` 的字段名
FORWARD_HOURS = 24  # 阶段八分组诊断：开仓后前向收益的持有时长（小时）
TOP_PROFIT_SHARE = 0.05  # 阶段八分组诊断：按净损益排序的前 5% 大盈利交易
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
class MakerCost:
    """小资金 Maker 调仓专项档（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 5 节）：常规调仓永续 0.03%，止损 / 缺线强平 0.08%（Taker）。"""

    fee_one_way: float = 0.0003
    fee_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if min(self.fee_one_way, self.fee_taker_one_way) < 0:
            raise ValueError("Maker 专项档的费率必须 >= 0")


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
    continuous: ContinuousParams | None = None  # 阶段五：连续模式的常数（仅 rules.mode == "continuous" 时使用）
    maker_cost: MakerCost | None = None  # 阶段五：小资金 Maker 调仓专项档；None = 不跑
    audit_concentration: bool = False  # 阶段五：是否输出单笔 / 单币利润集中度审计
    spot_panel_dir: Path | None = None  # 阶段八：现货 1H 面板目录（None = 不读现货，行为与阶段四 ~ 七相同）
    spot_match: SpotMatchParams = field(default_factory=SpotMatchParams)  # 阶段八：永续—现货匹配口径（require = 币池只收可匹配现货的合约）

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
    rules = cta.RuleParams(**_section(cta.RuleParams, cfg.get("rules")))
    continuous_mapping = cfg.get("continuous")  # 阶段五：连续模式的常数（缺省即锁定值）
    if rules.mode != "continuous" and continuous_mapping is not None:
        raise ValueError("rules.mode 不是 continuous 时不应出现 continuous 配置段")
    universe_mapping = dict(cfg.get("universe") or {})
    spot_mapping = {SPOT_KEY_RENAME[key]: universe_mapping.pop(key) for key in PHASE8_UNIVERSE_KEYS if key in universe_mapping}  # 裁判层不认识这四项
    spot_mapping.setdefault("require", False)
    spot_match = SpotMatchParams(**_section(SpotMatchParams, spot_mapping))
    spot_dir = data.get("spot_panel_dir")
    if (spot_match.require or rules.require_spot_delta_confirm) and not spot_dir:
        raise ValueError("universe.require_spot_match 与 rules.require_spot_delta_confirm 需要配置 data.spot_panel_dir")
    cost_mapping, maker = dict(cfg.get("cost") or {}), None
    if "maker" in cost_mapping:  # 阶段五：小资金 Maker 调仓专项档
        maker = cost_mapping.pop("maker")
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
        universe=un.UniverseParams(**_section(un.UniverseParams, universe_mapping)),
        signals=SignalParams(**_section(SignalParams, cfg.get("signals"))),
        rules=rules,
        sizing=cta.SizingParams(**_section(cta.SizingParams, cfg.get("sizing"))),
        engine=cta.EngineParams(**_section(cta.EngineParams, cfg.get("engine"))),
        cost=bt.CostParams(**_section(bt.CostParams, cost_mapping)),
        continuous=ContinuousParams(**_section(ContinuousParams, continuous_mapping)) if rules.mode == "continuous" else None,
        maker_cost=MakerCost(**_section(MakerCost, maker)) if maker else None,
        audit_concentration=bool(run.get("audit_concentration", False)),
        spot_panel_dir=resolve_path(spot_dir) if spot_dir else None,
        spot_match=spot_match,
    )


def config_line(params: CtaParams) -> str:
    """关键规则摘要，如 ``4H · Top 10 · 多空 · 吊灯 3.0×ATR · 防拥挤关``；启用波动率目标时另附目标波动。"""
    direction = "多空" if params.rules.allow_short else "纯多头"
    if params.rules.mode == "continuous":  # 阶段五：连续预测 + 惰性缓冲带
        cont = params.continuous or ContinuousParams()
        line = (
            f"{params.signals.bar_hours}H · Top {params.universe.top_n} · {direction} · 连续预测 + 惰性缓冲带 "
            f"±{cont.buffer_rel:.0%} · 灾难止损 {cont.disaster_k_atr:g}×ATR"
        )
    else:
        guard = f"防拥挤开（×{params.rules.crowd_multiplier:g}）" if params.rules.funding_crowd_guard else "防拥挤关"
        line = f"{params.signals.bar_hours}H · Top {params.universe.top_n} · {direction} · 吊灯 {params.rules.k_atr:g}×ATR · {guard}"
    if params.sizing.vol_target_ann is not None:
        line += f" · 目标波动 {params.sizing.vol_target_ann:g}"
    if params.rules.short_btc_regime_gate:
        line += f" · 大盘门控做空（EMA{params.rules.short_btc_ema_bars}）"
    if params.spot_match.require:  # 阶段八（默认关闭时摘要不变）
        line += " · 现货可匹配币池"
    if params.rules.require_spot_delta_confirm:
        line += " · 现货主动订单流确认"
    return line


def prune_optional(resolved: dict[str, Any]) -> dict[str, Any]:
    """去掉 CTA 解析后参数里未启用的可选字段（配置快照的 ``resolved`` 用）：阶段五的顶层可选字段、阶段七的大盘门控两键与阶段八的
    现货两项。

    默认配置的 ``config_snapshot.yaml`` 因此与阶段四 ~ 七逐字节不变。
    """
    for key in PHASE5_KEYS:
        if key in resolved and not resolved[key]:
            del resolved[key]
    if not resolved["rules"]["short_btc_regime_gate"]:
        for key in PHASE7_RULE_KEYS:
            del resolved["rules"][key]
    if not resolved["rules"].get("require_spot_delta_confirm", False):
        resolved["rules"].pop("require_spot_delta_confirm", None)
    if not resolved.get("spot_match", {}).get("require", False):  # 没有现货面板时 spot_panel_dir 也不写
        resolved.pop("spot_match", None)
        if resolved.get("spot_panel_dir") is None:
            resolved.pop("spot_panel_dir", None)
    return resolved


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
# 阶段五：输入复用与单笔 / 单币利润集中度审计
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CtaInputs:
    """月度币池、4H 信号表与样本外窗口的 1H 行情（币池成员与参照合约）。"""

    pools: pl.DataFrame
    members: dict[datetime, list[str]]
    signals: pl.DataFrame
    bars: cta.HourlyBars
    btc_bars: cta.HourlyBars
    btc_ret: pl.DataFrame
    spot_matches: pl.DataFrame | None = None  # 阶段八：逐月永续—现货匹配表（给了现货面板的实验才有；此时信号表表尾带 spot_delta_ratio）


def spot_used(params: CtaParams) -> bool:
    """这份配置是否要用现货面板（阶段八）：币池要求现货匹配，或入场要求现货主动订单流确认。"""
    return params.spot_match.require or params.rules.require_spot_delta_confirm


def prepare_pools(
    panel: pl.DataFrame, params: CtaParams, *, matches: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, dict[datetime, list[str]]]:
    """月度币池截面与 ``month_start -> 当月成员``。``matches``（阶段八）是逐月匹配表，要求现货匹配时只收当月已匹配的合约。"""
    allowed = allowed_by_month(matches) if matches is not None and params.spot_match.require else None
    pools = monthly_pools(panel, params.oos_start, params.oos_end, params.universe, allowed=allowed)
    return pools, pool_members(pools)


def prepare_market(
    panel: pl.DataFrame, params: CtaParams, members: dict[datetime, list[str]], *, spot_bars: pl.DataFrame | None = None,
    matches: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, cta.HourlyBars, cta.HourlyBars, pl.DataFrame]:
    """4H 信号表与样本外窗口的 1H 行情：``(signals, 币池成员与参照合约的行情, 参照合约的行情, 参照合约日收益)``。

    ``spot_bars`` / ``matches``（阶段八）都给出时，信号表表尾追加 ``spot_delta_ratio``；缺省时信号表与阶段四 ~ 七相同。
    """
    signals = compute_signals(panel, params.signals)
    if spot_bars is not None and matches is not None:
        signals = add_spot_delta(signals, spot_bars, matches)
    symbols = sorted({*({symbol for group in members.values() for symbol in group}), params.engine.btc_symbol})
    return (
        signals,
        cta.build_hourly_bars(panel, symbols, params.oos_start, params.oos_end),
        cta.build_hourly_bars(panel, [params.engine.btc_symbol], params.oos_start, params.oos_end),
        cta.btc_daily_returns(panel, params.engine.btc_symbol, params.oos_start, params.oos_end),
    )


def spot_inputs(panel: pl.DataFrame, spot: pl.DataFrame | None, params: CtaParams) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """阶段八的现货输入：``(现货 4H 失衡表, 逐月匹配表)``；这份配置不用现货时为 ``(None, None)``，要用却没给现货时报错。"""
    if not spot_used(params):
        return None, None
    if spot is None:
        raise ValueError("这份配置需要现货面板（data.spot_panel_dir / spot）：universe.require_spot_match 或 rules.require_spot_delta_confirm 已启用")
    matches = monthly_spot_matches(panel, spot, params.oos_start, params.oos_end, params.spot_match)
    return spot_delta_bars(spot, params.signals), matches


def prepare_cta_inputs(
    panel: pl.DataFrame, params: CtaParams, *, console: Console | None = None, spot: pl.DataFrame | None = None
) -> CtaInputs:
    """面板 → :class:`CtaInputs`。统一账户组合层（``src/portfolio/``）也走这里，保证与单支柱 CTA 用的是同一份币池与行情。

    ``spot``（阶段八）是现货 1H 面板（:func:`src.cta.universe.read_spot_panel` 的输出）；配置里没有现货开关时忽略。
    """
    spot_bars, matches = spot_inputs(panel, spot, params)
    pools, members = prepare_pools(panel, params, matches=matches)
    if console is not None:
        sizes = pl.Series([len(group) for group in members.values()], dtype=pl.Int32) if members else pl.Series([], dtype=pl.Int32)
        console.print(
            f"      币池成员数 最少 {sizes.min()} / 中位数 {sizes.median()} / 最多 {sizes.max()}，"
            f"窗口内共出现 {pools['symbol'].n_unique() if pools.height else 0} 个合约"
        )
        console.print(f"      {params.signals.bar_hours}H 信号（ATR、TSMOM、Donchian、funding_last）...")
    signals, bars, btc_bars, btc_ret = prepare_market(panel, params, members, spot_bars=spot_bars, matches=matches)
    return CtaInputs(pools=pools, members=members, signals=signals, bars=bars, btc_bars=btc_bars, btc_ret=btc_ret, spot_matches=matches)


def listing_table(panel: pl.DataFrame) -> pl.DataFrame:
    """各合约首根有效 1H K 线的时间 ``(symbol, first_ts)``，供集中度审计计算开仓时距上市天数。"""
    return panel.filter(is_valid_bar()).group_by("symbol").agg(pl.col("timestamp").min().alias("first_ts"))


# --------------------------------------------------------------------------------------
# 阶段八：现货主动订单流的分组诊断（给了现货面板的实验才有）
# --------------------------------------------------------------------------------------
def spot_ratio_lookup(signals: pl.DataFrame) -> dict[tuple[str, int], float]:
    """``(symbol, 闭合时刻的纪元毫秒) -> spot_delta_ratio``：信号表里带现货柱的行。"""
    frame = signals.filter(pl.col(SPOT_RATIO_COLUMN).is_not_null() & pl.col(SPOT_RATIO_COLUMN).is_not_nan())
    return {
        (symbol, cta._epoch_ms(stamp)): float(ratio)
        for symbol, stamp, ratio in zip(frame["symbol"], frame["close_time"], frame[SPOT_RATIO_COLUMN], strict=True)
    }


def forward_net_return(trade: dict[str, Any], bars: cta.HourlyBars, fee: float) -> float | None:
    """一笔交易开仓后 ``FORWARD_HOURS``（24）小时内的净收益，占开仓名义的比例（与权重无关）。

    在此之前已平仓的取整笔的已实现净损益；仍持有的按第 24 小时收盘的最后一个有效 ``close`` 盯市，计入这段时间的资金费率收支，
    并扣掉开仓费与按常规费率 ``fee`` 估算的平仓费。分批止盈过、或 24 小时窗口超出行情范围的记录不计（``None``）。
    """
    if trade["partial_tp_hit"]:
        return None
    entry = int((trade["entry_time"] - bars.start) / cta.HOUR)
    last = entry + FORWARD_HOURS - 1  # 开仓那根 K 线算第 1 小时，这一根的收盘距开仓整 24 小时
    if int((trade["exit_time"] - bars.start) / cta.HOUR) <= last:
        return trade["net_pnl"] / trade["notional"]
    if last >= bars.n_hours:
        return None
    j = bars.symbol_index[trade["symbol"]]
    prices, rates = bars.close[j, entry : last + 1], bars.funding[j, entry : last + 1]
    valid = ~np.isnan(prices)
    if not valid.any():
        return None
    side, qty = (1.0 if trade["side"] == cta.LONG else -1.0), trade["qty"]
    price = float(prices[valid][-1])
    settled = valid & ~np.isnan(rates) & (rates != 0.0)  # 与引擎同一口径：有效 K 线上的非零结算才入账
    funding = float(np.sum(-side * qty * prices[settled] * rates[settled]))
    return (side * qty * (price - trade["entry_price"]) + funding - trade["fee_open"] - qty * price * fee) / trade["notional"]


def _trade_group(items: list[tuple[dict[str, Any], float | None, bool, float | None]]) -> dict[str, Any]:
    """一组已平仓交易：笔数、24 小时前向净收益的均值、止损离场率、胜率、盈亏比（总盈利 ÷ |总亏损|）与累计净损益。"""
    nets = [item[0]["net_pnl"] for item in items]
    forwards = [item[3] for item in items if item[3] is not None]
    wins, losses = [v for v in nets if v > 0.0], [v for v in nets if v <= 0.0]
    return {
        "n_trades": len(items),
        "avg_forward_net_return": sum(forwards) / len(forwards) if forwards else None,
        "n_forward": len(forwards),
        "exit_share_stop": sum(item[0]["exit_reason"] == cta.EXIT_STOP for item in items) / len(items) if items else None,
        "win_rate": len(wins) / len(nets) if nets else None,
        "profit_factor": sum(wins) / abs(sum(losses)) if nets and losses and sum(losses) < 0.0 else None,
        "sum_net_pnl": sum(nets),
    }


def spot_flow_audit(trades: pl.DataFrame, inputs: CtaInputs, params: CtaParams, *, n_blocked_spot: int = 0) -> dict[str, Any]:
    """阶段八的现货订单流诊断（基准成本档，只计已平仓交易；docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1）。

    每笔交易按**开仓信号柱**分组：现货 ``spot_delta_ratio`` 与方向同号的是「现货同向确认组」，其余（同号不成立、等于 0 或该柱
    现货缺失）是「仅永续背离组」。另报前 ``TOP_PROFIT_SHARE``（5%，笔数向上取整）大盈利交易里落在确认组的比例——
    ``require_spot_delta_confirm`` 会拦下背离组，这个比例就是大盈利交易的保留率。
    """
    lookup = spot_ratio_lookup(inputs.signals)
    fee = params.cost.fee_one_way
    rows: list[tuple[dict[str, Any], float | None, bool, float | None]] = []
    for trade in closed_trades(trades).iter_rows(named=True):
        ratio = lookup.get((trade["symbol"], cta._epoch_ms(trade["signal_time"])))
        confirmed = ratio is not None and (1.0 if trade["side"] == cta.LONG else -1.0) * ratio > 0.0
        rows.append((trade, ratio, confirmed, forward_net_return(trade, inputs.bars, fee)))
    rows = [(trade, ratio, confirmed, value if value is not None and math.isfinite(value) else None) for trade, ratio, confirmed, value in rows]
    confirmed_rows, perp_only_rows = [item for item in rows if item[2]], [item for item in rows if not item[2]]
    top = sorted(rows, key=lambda item: -item[0]["net_pnl"])[: (math.ceil(TOP_PROFIT_SHARE * len(rows)) if rows else 0)]
    killed = [item[0]["net_pnl"] for item in top if not item[2]]
    total_net = sum(item[0]["net_pnl"] for item in rows)
    sizes = [len(group) for group in inputs.members.values()]
    matched = inputs.spot_matches.filter(pl.col("matched")) if inputs.spot_matches is not None and inputs.spot_matches.height else None
    in_pool = pl.col("symbol").is_in(sorted({symbol for group in inputs.members.values() for symbol in group}))
    window = in_pool & (pl.col("close_time") >= params.oos_start) & (pl.col("close_time") <= params.oos_end)
    bars = inputs.signals.filter(window)
    with_spot = bars.filter(pl.col(SPOT_RATIO_COLUMN).is_not_null() & pl.col(SPOT_RATIO_COLUMN).is_not_nan())
    return {
        "require_spot_match": params.spot_match.require,
        "require_spot_delta_confirm": params.rules.require_spot_delta_confirm,
        "n_blocked_spot": n_blocked_spot,
        "n_trades": len(rows),
        "confirmed": _trade_group(confirmed_rows),
        "perp_only": _trade_group(perp_only_rows),
        "n_perp_only_missing_spot": sum(1 for item in perp_only_rows if item[1] is None),
        "top_profit_share": TOP_PROFIT_SHARE,
        "n_top_profit": len(top),
        "n_top_profit_confirmed": sum(1 for item in top if item[2]),
        "top_profit_retention": sum(1 for item in top if item[2]) / len(top) if top else None,
        "top_profit_killed_net_pnl": sum(killed),
        "top_profit_killed_share_of_net": sum(killed) / total_net if killed and total_net > 0.0 else None,
        "pool": {
            "size_min": min(sizes) if sizes else 0, "size_median": float(np.median(sizes)) if sizes else None, "size_max": max(sizes) if sizes else 0,
            "n_symbols": len({symbol for group in inputs.members.values() for symbol in group}),
        },
        "match": None if matched is None else {
            "n_pairs": int(matched.height),
            "n_multiplier_pairs": int((matched["multiplier"] != 1).sum()),
            "n_symbols": int(matched["symbol"].n_unique()),
            "ratio_median_min": _finite(matched["ratio_median"].min()) if matched.height else None,
            "ratio_median_max": _finite(matched["ratio_median"].max()) if matched.height else None,
        },
        "signal_bar_coverage": with_spot.height / bars.height if bars.height else None,
        "n_signal_bars": int(bars.height),
    }


def concentration_audit(trades: pl.DataFrame, *, listing: pl.DataFrame | None = None, top: int = TOP_SYMBOLS) -> dict[str, Any]:
    """单笔 / 单币利润集中度审计（阶段五）：按**全部**已平仓交易汇总每个合约的净损益，另列净损益最大的几笔。

    ``share_of_net`` = 该合约（或该笔）的净损益 / 全部已平仓净损益（合计不为正时为 None）；
    ``share_of_gross_profit`` = 该合约的净损益 / 各合约净损益中正部分的合计。``listing`` 是 :func:`listing_table` 的输出，
    给出时另报开仓时距首根 K 线天数的最小值 / 中位数，用来核对“剔除 180 天内次新币”是否生效。
    与 ``src/carry/pipeline.py`` 的同名函数同构（分支隔离，两边各自实现，输出结构由 ``tests/test_phase5_*`` 对照）。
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
        sum_fees=pl.col("fee_open").sum() + pl.col("fee_exit").sum(),
        sum_net_pnl=pl.col("net_pnl").sum(),
        win_rate=(pl.col("net_pnl") > 0).mean(),
        avg_holding_hours=pl.col("holding_hours").mean(),
        avg_weight=pl.col("weight").mean(),
        n_exit_stop=(pl.col("exit_reason") == cta.EXIT_STOP).sum(),
    ).sort(["sum_net_pnl", "symbol"], descending=[True, False])
    nets = by_symbol["sum_net_pnl"].to_numpy().astype(float)
    gross_profit = float(nets[nets > 0].sum())
    top_symbol = by_symbol.row(0, named=True)
    listing_days = pl.Series("_days", [], dtype=pl.Float64)
    if listing is not None and listing.height:
        joined = closed.select("symbol", "entry_time").join(listing.rename({"first_ts": "_first"}), on="symbol", how="inner")
        if joined.height:  # 开仓时距首根 K 线的天数，按 (symbol, entry_time) 贴回每笔交易
            days = joined.with_columns(((pl.col("entry_time") - pl.col("_first")).dt.total_hours() / 24.0).alias("listing_days")).drop("_first")
            listing_days = days["listing_days"]
            closed = closed.join(days, on=["symbol", "entry_time"], how="left")
    top_trades = (
        closed.with_columns(share.alias("share_of_net"))
        .select(
            "symbol", "side", "signal_time", "entry_time", "exit_time", "exit_reason", "holding_hours", "weight", "net_pnl",
            "share_of_net", *(["listing_days"] if "listing_days" in closed.columns else []),
        )
        .sort("net_pnl", descending=True)
        .head(top)
    )
    top5_trades = float(top_trades["net_pnl"].head(5).sum())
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
        "top_trade": top_trades.row(0, named=True),
        "top5_trades_share_of_net": top5_trades / total_net if total_net > 0.0 else None,
        "top_symbols": by_symbol.head(top).to_dicts(),
        "top_trades": top_trades.to_dicts(),
        "min_listing_days_at_entry": _finite(listing_days.min()) if listing_days.len() else None,
        "median_listing_days_at_entry": _median(listing_days) if listing_days.len() else None,
    }


def phase5_summary(params: CtaParams, result: cta.EngineResult) -> dict[str, Any]:
    """连续模式（阶段五）的常数与决策点计数（基准成本档）。"""
    counts = dict(result.counts) if result.counts else {}
    closed = (counts["n_disaster_stops"] + counts["n_stale_closes"] + counts["n_flat_closes"] + counts["n_flips"])
    return {
        "params": asdict(params.continuous or ContinuousParams()),
        "counts": counts,
        "in_buffer_share": counts["n_in_buffer"] / counts["n_decisions"] if counts.get("n_decisions") else None,  # 缓冲带内不动的占比
        "stop_share_of_episodes": counts["n_disaster_stops"] / closed if closed else None,  # 灾难止损离场占已结束持仓段的比例
        "n_expired_opens": int(result.n_expired_opens),
        "n_fills": int(result.fills.height) if result.fills is not None else 0,
    }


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


def _run_level(
    bars: cta.HourlyBars, btc_bars: cta.HourlyBars, signals: pl.DataFrame, members: dict[datetime, list[str]],
    btc_ret: pl.DataFrame, params: CtaParams, cost: float, *, fee_taker: float | None = None,
    entry_multipliers: dict[tuple[str, int, str], float] | None = None,
) -> _LevelResult:
    """某一档费率下的一遍完整账本（CTA + BTC 买入持有参照）及其绩效指标。``fee_taker`` 是紧急平仓的费率（Maker 专项档）。"""
    result = cta.run_engine(
        bars, signals, members, params.rules, params.sizing, params.engine, cost,
        bar_hours=params.signals.bar_hours, entry_score=params.signals.entry_score, exit_score=params.signals.exit_score,
        entry_multipliers=entry_multipliers, fee_taker=fee_taker, continuous=params.continuous,
    )
    btc = cta.run_buy_and_hold(btc_bars, cost, initial_equity=params.engine.initial_equity)
    btc_dates, btc_daily = cta.daily_equity(bars.timestamps, btc["equity"])
    return _LevelResult(
        cost=cost,
        result=result,
        metrics=cta.evaluate(result, btc_ret, periods_per_year=params.engine.periods_per_year),
        btc=btc,
        btc_metrics=cta.performance(
            btc_dates, btc_daily, initial_equity=params.engine.initial_equity, periods_per_year=params.engine.periods_per_year
        ),
    )


def _evaluate_levels(
    bars: cta.HourlyBars, btc_bars: cta.HourlyBars, signals: pl.DataFrame, members: dict[datetime, list[str]],
    btc_ret: pl.DataFrame, params: CtaParams, entry_multipliers: dict[tuple[str, int, str], float] | None = None
) -> dict[float, _LevelResult]:
    """四档成本各跑一遍完整账本（费用会影响权益，进而影响之后的定仓，所以每档独立推进而不是线性折算）。"""
    return {
        cost: _run_level(bars, btc_bars, signals, members, btc_ret, params, cost, entry_multipliers=entry_multipliers)
        for cost in params.cost.all_levels
    }


def _maker_level(
    bars: cta.HourlyBars, btc_bars: cta.HourlyBars, signals: pl.DataFrame, members: dict[datetime, list[str]],
    btc_ret: pl.DataFrame, params: CtaParams, entry_multipliers: dict[tuple[str, int, str], float] | None = None
) -> _LevelResult | None:
    """小资金 Maker 调仓专项档（阶段五；``cost.maker`` 配置了才跑）：常规调仓按 Maker 费率、紧急平仓按 Taker 费率，整条账本独立重跑。"""
    maker = params.maker_cost
    if maker is None:
        return None
    return _run_level(bars, btc_bars, signals, members, btc_ret, params, maker.fee_one_way, fee_taker=maker.fee_taker_one_way,
                      entry_multipliers=entry_multipliers)


def build_summary(
    params: CtaParams, pools: pl.DataFrame, levels: dict[float, _LevelResult], data_info: dict[str, Any], elapsed_sec: float,
    entry_multipliers: pl.DataFrame | None = None, *, maker: _LevelResult | None = None, listing: pl.DataFrame | None = None,
    inputs: CtaInputs | None = None,
) -> dict[str, Any]:
    """一次运行的汇总字典（``summary.json`` 的内容；报告与对比脚本都从它取数）。

    ``entry_multipliers`` 是外部入场权重乘数表；任何 Stage 2 规则启用时汇总多一个顶层键 ``stage2``，否则键集与 Stage 1 相同。
    阶段五的可选项同理，未启用时键集不变：``maker``（Maker 专项档账本）给出时多一个 ``maker_stress``，
    ``params.audit_concentration`` 时多一个 ``concentration``，``rules.mode == "continuous"`` 时多一个 ``phase5``。
    ``inputs``（:class:`CtaInputs`）只在启用了阶段八现货开关时需要，给出时多一个顶层键 ``spot_flow``。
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
    if base.result.short_gate is not None:  # 阶段七的大盘门控（开启时才多这一个键）
        summary["short_gate"] = dict(base.result.short_gate)
    if params.audit_concentration:  # 阶段五的可选项：未启用时键集与 Stage 1 / Stage 2 相同
        summary["concentration"] = concentration_audit(trades, listing=listing)
    if params.rules.mode == "continuous":
        summary["phase5"] = phase5_summary(params, base.result)
    if spot_used(params):  # 阶段八的现货订单流诊断（未启用时键集不变）
        if inputs is None:
            raise ValueError("启用了现货开关的配置需要 CtaInputs（inputs）：分组诊断要读带 spot_delta_ratio 的信号表")
        summary["spot_flow"] = spot_flow_audit(
            trades, inputs, params, n_blocked_spot=int((base.result.entry_counts or {}).get("n_blocked_spot", 0))
        )
    if maker is not None:
        maker_cost = params.maker_cost
        closed = closed_trades(maker.result.trades)
        summary["maker_stress"] = {
            "fee_one_way": maker.cost,
            "fee_taker_one_way": maker_cost.fee_taker_one_way if maker_cost else maker.cost,
            **{key: maker.metrics.get(key) for key in PERFORMANCE_KEYS},
            "n_trades": closed.height,
            "sum_fees": float(closed["fee_open"].sum() + closed["fee_exit"].sum()) if closed.height else 0.0,
            "sum_funding_pnl": float(closed["funding_pnl"].sum()) if closed.height else 0.0,
            "sum_net_pnl": float(closed["net_pnl"].sum()) if closed.height else 0.0,
        }
    if params.maker_cost is not None or params.audit_concentration:  # 阶段五：账本口径的累计流量（含期末未平仓的仓位）
        summary["flows"] = {
            "sum_realized_pnl": float(ledger["realized_pnl"].sum()),
            "sum_funding_pnl": float(ledger["funding_pnl"].sum()),
            "sum_fees": float(ledger["fees"].sum()),
            "sum_traded_notional": float(ledger["traded_notional"].sum()),
            "unrealized_end": float(ledger["unrealized"][-1]),
        }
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
        return repo_path_text(obj)  # 阶段十七-ENG：仓内路径记 POSIX 相对路径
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
    resolved = prune_optional(_yamlable(asdict(params)))
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数",
        "config": _yamlable(cfg),
        "resolved": resolved,
        "acceptance": summary["acceptance"],
    }
    (folder / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (folder / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(summary, params), encoding="utf-8")


def save_outputs(params: CtaParams, summary: dict[str, Any], cfg: dict[str, Any], levels: dict[float, _LevelResult],
                 pools: pl.DataFrame, signals: pl.DataFrame, spot_matches: pl.DataFrame | None = None) -> Path:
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
    if base.result.fills is not None and base.result.fills.height:  # 连续模式（阶段五）：另存逐笔成交明细
        base.result.fills.write_csv(out_dir / FILLS_FILE)
    if base.result.vol_history.height:  # 启用波动率目标缩放：另存逐决策点的 s_vol(t)
        base.result.vol_history.write_csv(out_dir / VOL_HISTORY_FILE)
    pools.write_csv(out_dir / "monthly_pools.csv")
    if spot_matches is not None and spot_matches.height:  # 阶段八：逐月永续—现货匹配表
        spot_matches.write_csv(out_dir / SPOT_MATCH_FILE)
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
    spot: pl.DataFrame | None = None,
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
        spot: 现货 1H 面板（阶段八，测试用）；缺省在配置启用了现货开关时从 ``data.spot_panel_dir`` 读取（冒烟模式用合成现货）。
    """
    con = console or make_console()
    started = time.perf_counter()
    params = load_cta_params(cfg, run_id=run_id)
    multipliers = None if entry_multipliers is None else load_entry_multipliers(entry_multipliers)
    multiplier_map = None if multipliers is None else cta.entry_multiplier_map(multipliers)
    passed = panel is not None
    if smoke:
        if panel is None:
            panel = make_synthetic_panel(
                n_symbols=SMOKE_SYMBOLS, n_hours=24 * (params.smoke_warmup_days + SMOKE_OOS_DAYS), seed=params.seed
            )
        first, last = panel["timestamp"].min(), panel["timestamp"].max()
        params = replace(
            params, panel_start=first, panel_end=last,
            oos_start=first + timedelta(days=params.smoke_warmup_days), oos_end=last,
        )
        if spot_used(params) and spot is None:  # 阶段八：合成现货与合成永续一一对应
            spot = make_synthetic_spot(panel, seed=params.seed)
    elif panel is None:
        con.print("[1/5] 读取面板 ...")
        panel = read_panel(params.panel_dir, start=params.panel_start, end=params.panel_end)
    if not smoke and spot is None and spot_used(params):  # 阶段八：只有启用了现货开关的实验才读现货面板
        con.print("      读取现货面板 ...")
        spot = read_spot_panel(params.spot_panel_dir, start=params.panel_start, end=params.panel_end)
    first, last = panel["timestamp"].min(), panel["timestamp"].max()
    if not (first <= params.oos_start and last >= params.oos_end):
        raise RuntimeError(
            f"面板时间范围 {first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
            f" {params.oos_start:%Y-%m-%d %H:%M} ~ {params.oos_end:%Y-%m-%d %H:%M}（data.start / data.end / data.oos_*）"
        )
    if spot is not None:
        spot_first, spot_last = spot["timestamp"].min(), spot["timestamp"].max()
        if not (spot_first <= params.oos_start and spot_last >= params.oos_end):
            raise RuntimeError(
                f"现货面板时间范围 {spot_first:%Y-%m-%d %H:%M} ~ {spot_last:%Y-%m-%d %H:%M} UTC 不足以覆盖样本外窗口"
                f" {params.oos_start:%Y-%m-%d %H:%M} ~ {params.oos_end:%Y-%m-%d %H:%M}（data.spot_panel_dir）"
            )
    data_info = {
        "smoke": smoke,
        "source": "synthetic" if smoke else ("调用方传入的内存面板" if passed else str(params.panel_dir)),
        "n_rows": int(panel.height),
        "n_symbols": int(panel["symbol"].n_unique()),
        "start": first.isoformat(),
        "end": last.isoformat(),
    }
    if spot is not None:  # 阶段八：用了现货面板才多出这三项
        data_info.update(
            spot_source="synthetic" if smoke else str(params.spot_panel_dir), n_spot_rows=int(spot.height),
            n_spot_symbols=int(spot["spot_symbol"].n_unique()),
        )
    con.print(
        f"[1/5] 面板就绪：{data_info['n_rows']:,} 行，{data_info['n_symbols']} 个合约，"
        f"{first:%Y-%m-%d %H:%M} ~ {last:%Y-%m-%d %H:%M} UTC" + ("（合成面板）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    if multipliers is not None:
        con.print(f"[yellow]外部入场权重乘数：{multipliers.height:,} 行；未查到或乘数 ≤ 0 的候选开仓一律跳过。[/yellow]")
    con.print(f"[2/5] 月度 Top {params.universe.top_n} 币池（{params.n_months} 次月初刷新）...")
    spot_bars, matches = spot_inputs(panel, spot, params)
    pools, members = prepare_pools(panel, params, matches=matches)
    sizes = pl.Series([len(group) for group in members.values()], dtype=pl.Int32) if members else pl.Series([], dtype=pl.Int32)
    outside = int((~pools["in_judge_mask"]).sum()) if pools.height else 0
    con.print(
        f"      币池成员数 最少 {sizes.min()} / 中位数 {sizes.median()} / 最多 {sizes.max()}，"
        f"窗口内共出现 {pools['symbol'].n_unique() if pools.height else 0} 个合约；"
        f"与裁判层“先排名后筛选”掩码不一致的成员行 {outside} 条（带 * 标记）"
    )
    con.print(f"[3/5] {params.signals.bar_hours}H 信号（ATR、TSMOM、Donchian、funding_last）...")
    signals, bars, btc_bars, btc_ret = prepare_market(panel, params, members, spot_bars=spot_bars, matches=matches)
    if params.maker_cost is not None:
        con.print(
            f"[yellow]小资金 Maker 调仓专项档：常规调仓单边 {params.maker_cost.fee_one_way:.3%}，"
            f"止损 / 缺线强平 {params.maker_cost.fee_taker_one_way:.3%}（另跑一条完整账本）。[/yellow]"
        )
    con.print(f"[4/5] 逐小时账本 × {len(params.cost.all_levels)} 档成本（{params.oos_start:%Y-%m-%d} ~ {params.oos_end:%Y-%m-%d}）...")
    levels = _evaluate_levels(bars, btc_bars, signals, members, btc_ret, params, multiplier_map)
    maker = _maker_level(bars, btc_bars, signals, members, btc_ret, params, multiplier_map)
    con.print("[5/5] 汇总完成")
    listing = listing_table(panel) if params.audit_concentration else None
    inputs = CtaInputs(pools=pools, members=members, signals=signals, bars=bars, btc_bars=btc_bars, btc_ret=btc_ret, spot_matches=matches)
    summary = build_summary(
        params, pools, levels, data_info, time.perf_counter() - started, multipliers, maker=maker, listing=listing, inputs=inputs
    )
    con.print(f"总用时 {summary['elapsed_sec']:.1f}s")
    for item in render_summary(summary, params):
        con.print(item)
    if save:
        out_dir = save_outputs(params, summary, cfg, levels, pools, signals, spot_matches=matches)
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
    sections = [performance, stress, trade_section, yearly, symbols, pools, btc_section, gates]
    if summary.get("stage2"):  # 只有启用了 Stage 2 规则才多出这一节（Stage 1 的报告不变）
        sections.append(stage2_section(summary, params))
    # 阶段五的可选项：未启用时小节与顺序都与 Stage 1 / Stage 2 相同
    if summary.get("maker_stress"):
        sections.insert(2, maker_section(summary["maker_stress"]))
    if summary.get("concentration"):
        sections.insert(6, concentration_section(summary["concentration"]))
    if summary.get("phase5"):
        sections.append(phase5_section(summary["phase5"]))
    if summary.get("short_gate"):  # 阶段七的大盘门控（开启时才多这一节）
        sections.append(short_gate_section(summary["short_gate"], summary["legs"]["short"]))
    if summary.get("spot_flow"):  # 阶段八的现货主动订单流（给了现货面板才多这一节）
        sections.append(spot_flow_section(summary["spot_flow"], params))
    return tuple(sections)


def spot_flow_section(audit: dict[str, Any], params: CtaParams) -> Section:
    """阶段八现货主动订单流的分组诊断（``data.spot_panel_dir`` 配置了且启用了现货开关才出现）。"""
    pool, match = audit["pool"], audit["match"]
    rows = [
        ("币池只收当月有已验证现货匹配的合约（universe.require_spot_match）", "开" if audit["require_spot_match"] else "关"),
        ("入场要求现货主动买卖失衡与方向同号（rules.require_spot_delta_confirm）", "开" if audit["require_spot_delta_confirm"] else "关"),
        ("被现货确认拦下的候选开仓数", str(audit["n_blocked_spot"])),
        ("当月币池成员数：最少 / 中位 / 最多", f"{pool['size_min']} / {_fmt(pool['size_median'], 1)} / {pool['size_max']}"),
        ("价格比校验：窗口（小时）/ 区间", f"{params.spot_match.window_bars} / [{params.spot_match.ratio_min:g}, {params.spot_match.ratio_max:g}]"),
        ("币池成员的 4H 信号柱里有现货柱的占比", _fmt(audit["signal_bar_coverage"], 2, pct=True)),
    ]
    if match is not None:
        rows += [
            ("逐月匹配表里已匹配的 (合约, 月) 数 / 其中乘数 ≠ 1 的", f"{match['n_pairs']} / {match['n_multiplier_pairs']}"),
            ("已匹配合约的逐月价格比中位数：最小 / 最大", f"{_fmt(match['ratio_median_min'], 4)} / {_fmt(match['ratio_median_max'], 4)}"),
        ]

    def cells(label: str, group: dict[str, Any]) -> tuple[str, ...]:
        return (
            label, str(group["n_trades"]), _fmt(group["avg_forward_net_return"], 4, pct=True), _fmt(group["exit_share_stop"], 2, pct=True),
            _fmt(group["win_rate"], 2, pct=True), _fmt(group["profit_factor"], 2), _fmt(group["sum_net_pnl"], 2, pct=True),
        )

    groups = Section(
        "分组：现货同向确认组 vs 仅永续背离组（已平仓，按开仓信号柱的现货失衡分组）",
        ("分组", "笔数", "24 小时前向净收益（均值，占名义）", "止损离场率", "胜率", "盈亏比", "累计净损益"),
        (cells("现货同向确认组", audit["confirmed"]), cells("仅永续背离组", audit["perp_only"])),
        note=(
            "现货同向确认 = 开仓信号柱上现货 spot_delta_ratio 与方向同号（做多 > 0、做空 < 0）；仅永续背离 = 其余（含等于 0 与"
            " 该柱现货缺失）。24 小时前向净收益占开仓名义的比例：24 小时内已平仓的取整笔净损益，仍持有的按第 24 小时收盘盯市"
            "（含资金费率收支、开仓费与估算的平仓费）。"
        ),
    )
    top = Section(
        "前 5% 大盈利交易的保留率（按净损益降序，笔数向上取整）",
        ("项目", "取值"),
        (
            ("前 5% 的笔数 / 其中落在现货同向确认组", f"{audit['n_top_profit']} / {audit['n_top_profit_confirmed']}"),
            ("前 5% 大盈利交易保留率", _fmt(audit["top_profit_retention"], 2, pct=True)),
            (
                "会被现货确认拦下的大盈利交易：净损益合计 / 占全部已平仓净利",
                f"{_fmt(audit['top_profit_killed_net_pnl'], 2, pct=True)} / {_fmt(audit['top_profit_killed_share_of_net'], 2, pct=True)}",
            ),
            ("仅永续背离组里该柱现货缺失的笔数", str(audit["n_perp_only_missing_spot"])),
        ),
    )
    return Section(
        "阶段八现货主动订单流（基准成本档，docs/PHASE8_AUDIT_AND_MICRO_SPEC.md 2.1）", ("项目", "取值"), tuple(rows),
        note=(
            "spot_delta_ratio 是现货 4H 柱上 (2 × 主动买入成交额 − 成交额) / 成交额，在柱闭合时才可见；永续按闭合时刻所在月份的"
            "匹配表映射到现货（同名优先，否则去掉 1000 / 1000000 前缀，并经当月初之前 30 天的价格比校验）。"
        ),
        subtables=(groups, top),
    )


def short_gate_section(gate: dict[str, Any], short_leg: dict[str, Any]) -> Section:
    """大盘体制门控做空的决策点计数（阶段七，``rules.short_btc_regime_gate`` 开启才出现）。"""
    below = gate["n_below"] / gate["n_decisions"] if gate["n_decisions"] else None
    return Section(
        "大盘体制门控做空（基准成本档，docs/PHASE7_RISK_PARITY_SPEC.md 2.1）",
        ("项目", "取值"),
        (
            ("慢速 EMA 的 4H 柱数", str(gate["ema_bars"])),
            ("4H 决策点：总数 / BTC 收在 EMA 下方", f"{gate['n_decisions']} / {gate['n_below']}（{_fmt(below, 2, pct=True)}）"),
            ("BTC 当根缺失或均线在预热期的决策点", str(gate["n_missing"])),
            ("被门控拦下的空头候选开仓数", str(gate["n_blocked"])),
            ("空头腿已平仓笔数 / 胜率 / 累计净损益", (
                f"{short_leg['n_trades']} / {_fmt(short_leg['win_rate'], 2, pct=True)} / {_fmt(short_leg['sum_net_pnl'], 2, pct=True)}"
            )),
        ),
        note=(
            "只在刚闭合的 4H 柱上 BTC 收盘低于其慢速 EMA 时才允许新开空单；已持有的空单不因 BTC 重新站上均线而强平，"
            "多单逻辑不变。空头腿的完整统计见“多空分腿”。"
        ),
    )


def maker_section(row: dict[str, Any]) -> Section:
    """小资金 Maker 调仓专项档（阶段五，``cost.maker`` 配置了才出现）。"""
    return Section(
        "小资金 Maker 调仓专项档（常规调仓按 Maker 费率、止损 / 缺线强平按 Taker 费率；整条账本独立重跑）",
        ("常规调仓单边", "紧急平仓单边", "总收益", "年化", "年化波动", "夏普", "最大回撤", "Calmar", "已平仓交易数",
         "累计费用", "累计资金费率收支"),
        ((
            f"{row['fee_one_way']:.4%}", f"{row['fee_taker_one_way']:.4%}", _fmt(row["total_return"], 2, pct=True),
            _fmt(row["ann_return"], 2, pct=True), _fmt(row["ann_vol"], 2, pct=True), _fmt(row["sharpe"], 2),
            _fmt(row["max_drawdown"], 2, pct=True), _fmt(row["calmar"], 2), str(row["n_trades"]),
            _fmt(row["sum_fees"], 2, pct=True), _fmt(row["sum_funding_pnl"], 2, pct=True),
        ),),
        note=(
            "规格书第 5 节：常规调仓永续 0.03%、止损 / 紧急平仓 0.08%。常规调仓指新开仓与趋势衰减平仓——它们同样在下一根 1H open "
            "以市价成交，按 Maker 费率计是规格书给定的乐观假设（小资金挂限价单可能成交在更差的价位），请研发团队确认。"
        ),
    )


def concentration_section(audit: dict[str, Any]) -> Section:
    """单笔 / 单币利润集中度审计小节（阶段五，``run.audit_concentration`` 开启才出现）。"""
    top, trade = audit["top_symbol"], audit["top_trade"]
    rows = [
        ("已平仓合约数 / 交易数", f"{audit['n_symbols']} / {audit['n_trades']}"),
        ("已平仓累计净损益", _fmt(audit["sum_net_pnl"], 2, pct=True)),
        ("盈利合约净损益合计 / 亏损合约净损益合计", f"{_fmt(audit['gross_profit'], 2, pct=True)} / {_fmt(audit['gross_loss'], 2, pct=True)}"),
        ("前 5 个合约占盈利合约净利合计", _fmt(audit["top5_symbols_share_of_gross_profit"], 2, pct=True)),
        ("前 5 笔交易占全部净利", _fmt(audit["top5_trades_share_of_net"], 2, pct=True)),
    ]
    if top:
        rows[3:3] = [
            ("净利最大的合约", f"{top['symbol']}（{top['n_trades']} 笔，累计净损益 {_fmt(top['sum_net_pnl'], 2, pct=True)}）"),
            ("最大单币占全部净利", _fmt(top["share_of_net"], 2, pct=True)),
            ("最大单币占盈利合约净利合计", _fmt(top["share_of_gross_profit"], 2, pct=True)),
        ]
    if trade:
        listing = ""
        if trade.get("listing_days") is not None:
            listing = f"，开仓时距首根 K 线 {trade['listing_days']:.0f} 天"
        rows.append((
            "净利最大的单笔",
            f"{trade['symbol']} {trade['side']} · {_fmt(trade['net_pnl'], 2, pct=True)} · 占全部净利 "
            f"{_fmt(trade['share_of_net'], 2, pct=True)} · {trade['exit_reason']}{listing}",
        ))
    if audit["min_listing_days_at_entry"] is not None:
        rows.append((
            "开仓时距首根 K 线天数：最小 / 中位", f"{audit['min_listing_days_at_entry']:.0f} / {_fmt(audit['median_listing_days_at_entry'], 0)}",
        ))
    return Section(
        "利润集中度审计（全部已平仓交易，基准成本档）", ("项目", "取值"), tuple(rows),
        note=(
            "占比的分母是全部已平仓净损益（或盈利合约净损益合计）；净损益合计不为正时占比记为 -。"
            "“开仓时距首根 K 线天数”核对上市门槛：币池要求合约在月初决策时已上市满 180 天。"
        ),
    )


def phase5_section(p5: dict[str, Any]) -> Section:
    """连续预测 + 惰性缓冲带的常数与决策点计数（``rules.mode == "continuous"`` 才出现）。"""
    p, c = p5["params"], p5["counts"]

    def count(key: str) -> str:
        return str(c.get(key, 0))

    return Section(
        "阶段五连续预测 + 惰性缓冲带（基准成本档，docs/PHASE5_DUAL_PILLAR_SPEC.md 2.2）",
        ("项目", "取值"),
        (
            ("得分死区 / 线性斜坡", f"{p['dead_zone']:g} / {p['ramp']:g}"),
            ("效率阻尼（er_20 达到即不阻尼 / 下限）", f"{p['er_scale']:g} / {p['er_floor']:g}"),
            ("资金费率拥挤阻尼系数", f"{p['fund_damping']:g}"),
            ("单币年化波动预算 / 年化波动下限", f"{p['coin_vol_target']:g} / {p['vol_floor']:g}"),
            ("惰性缓冲带（相对 / 绝对）", f"{p['buffer_rel']:g} / {p['buffer_abs']:g}"),
            ("最小目标权重（低于即清仓）", f"{p['min_target_weight']:g}"),
            ("灾难止损", f"{p['disaster_k_atr']:g} × ATR"),
            ("(合约, 决策点) 数 / 其中预测值非零", f"{count('n_decisions')} / {count('n_targets')}"),
            ("预测值非零但目标权重不足最小权重（空仓，不开）", f"{count('n_below_min_weight')}"),
            ("被同向冷静期置零 / σ 或 ATR 缺失不下单", f"{count('n_blocked_cooldown')} / {count('n_blocked_no_sigma')}"),
            (
                "目标有变但偏差在缓冲带内（不动）",
                f"{count('n_in_buffer')}（占 {_fmt(p5.get('in_buffer_share'), 1, pct=True)}）",
            ),
            ("因策略总杠杆上限缩放的决策点", count("n_scaled_decisions")),
            ("调仓指令：新开 / 加仓 / 减仓 / 反手 / 清仓",
             f"{count('n_opens')} / {count('n_increases')} / {count('n_reduces')} / {count('n_flips')} / {count('n_flat_closes')}"),
            ("到下一决策点仍未成交而作废的指令", str(p5["n_expired_opens"])),
            ("灾难止损离场的持仓段（占已结束持仓段）",
             f"{count('n_disaster_stops')}（{_fmt(p5.get('stop_share_of_episodes'), 1, pct=True)}）"),
            ("缺线强平的持仓段", count("n_stale_closes")),
        ),
        note=(
            "一段持仓（空仓到再次空仓，或反手）记一条交易记录；qty / weight 是这段持仓到达过的峰值。"
            "缓冲带内的目标变化不成交，是连续模式相对离散突破的主要降换手机制。"
        ),
    )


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


# 阶段八 P0-05：2023-12-01 ~ 2026-11-30 已被前七阶段反复检视，自阶段八起在报告抬头注明它是「历史研究对照窗」
RESEARCH_WINDOW_START = datetime(2023, 12, 1, tzinfo=UTC)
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


def summary_markdown(summary: dict[str, Any], params: CtaParams) -> str:
    if summary.get("smoke"):
        data_line = "**合成面板（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{summary['data']['source']}`，{summary['data']['n_rows']:,} 行，{summary['data']['n_symbols']} 个合约"
    window = summary["window"]
    phase5 = bool(summary.get("phase5") or summary.get("maker_stress") or summary.get("concentration"))
    stage = "阶段八" if summary.get("spot_flow") else "阶段七" if summary.get("short_gate") else "阶段五" if phase5 else "阶段四"
    header = [
        f"# {params.run_name} — {stage} CTA 样本外基线报告",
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
    if note := research_window_note(summary):
        header.insert(5, f"- 窗口性质：{note}")  # 紧跟「面板读取 / 样本外窗口」一行
    if summary.get("stage2"):
        items = stage2_items(params, summary["stage2"]["entry_multipliers"] is not None)
        header.append(f"- Stage 2 已启用：{'；'.join(items)}（明细见文末“Stage 2 规则与诊断”）")
    if summary.get("phase5"):  # 阶段五的可选项：未启用时抬头与 Stage 1 / Stage 2 相同
        cont = params.continuous or ContinuousParams()
        header.append(
            f"- 阶段五连续模式：得分死区 {cont.dead_zone:g} / 斜坡 {cont.ramp:g}，效率阻尼 {cont.er_floor:g}~1，拥挤阻尼 ×{cont.fund_damping:g}；"
            f"单币波动预算 {cont.coin_vol_target:.0%}，惰性缓冲带 max({cont.buffer_rel:.0%}·|w|, {cont.buffer_abs:g})，"
            f"最小目标权重 {cont.min_target_weight:g}，灾难止损 {cont.disaster_k_atr:g}×ATR；上市门槛 {params.universe.min_list_bars // 24} 天"
        )
    if summary.get("short_gate"):  # 阶段七的可选项：未启用时抬头与之前相同
        header.append(
            f"- 阶段七大盘体制门控做空：BTC 4H 收盘低于 EMA{summary['short_gate']['ema_bars']} 时才允许新开空单"
            "（已持有的空单不强平，多单逻辑不变）"
        )
    if summary.get("maker_stress"):
        header.append(
            f"- 小资金 Maker 调仓专项档：常规调仓单边 {summary['maker_stress']['fee_one_way']:.3%}，止损 / 缺线强平 "
            f"{summary['maker_stress']['fee_taker_one_way']:.3%}（另跑一条完整账本）"
        )
    if summary.get("spot_flow"):  # 阶段八的可选项：未启用时抬头与之前相同
        flow = summary["spot_flow"]
        header.append(
            f"- 阶段八现货主动订单流：币池{'只收' if flow['require_spot_match'] else '不限制'}当月有已验证现货匹配的合约；入场"
            f"{'要求' if flow['require_spot_delta_confirm'] else '不要求'}现货 4H 主动买卖失衡与方向同号"
            f"（{summary['data']['n_spot_symbols']} 个现货对，价格比校验 [{params.spot_match.ratio_min:g}, {params.spot_match.ratio_max:g}]）"
        )
    return markdown_report(header, report_sections(summary, params))


__all__ = [
    "DETAIL_FILES", "ENTRY_MULTIPLIER_COLUMNS", "FILLS_FILE", "REPORT_FILES", "RESEARCH_WINDOW_END", "RESEARCH_WINDOW_FROM_PHASE",
    "RESEARCH_WINDOW_NOTE", "RESEARCH_WINDOW_START", "VOL_HISTORY_FILE", "CtaInputs", "CtaParams",
    "MakerCost", "build_summary", "closed_trades", "concentration_audit", "config_line", "concentration_section", "leg_breakdown",
    "listing_table", "load_cta_params", "load_entry_multipliers", "make_console", "phase5_summary", "pool_history",
    "prepare_cta_inputs", "prepare_market", "prepare_pools", "prune_optional", "report_sections", "research_window_note",
    "run_phase4_cta", "save_outputs",
    "save_report", "short_gate_section", "spot_flow_audit", "spot_flow_section", "spot_inputs", "spot_ratio_lookup", "spot_used",
    "stage2_enabled", "stage2_items", "stage2_summary", "summary_markdown", "symbol_contributions", "trade_statistics",
    "yearly_multiples",
]
