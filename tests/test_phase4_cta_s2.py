"""阶段四 Stage 2 · 分支一（纯规则 CTA v2）的回归、防泄露与撮合账务测试（docs/PHASE4_STAGE2_SPEC.md 第 1–2 节）。

覆盖：
1. **Stage 1 零破坏回归**：默认参数下，信号表原有列、币池、逐小时账本、逐笔记录、止损线与整条编排的汇总，
   与 Stage 1 基线代码（提交 ``994ab1e``）算出的内容指纹逐字节相同；
2. **因果组合目标波动率缩放**：只用决策时点所在 UTC 自然日之前的完整日收盘权益；篡改当日及之后的行情，
   ``s_vol(t)`` 逐位不变；始终落在 ``[vol_scale_min, vol_scale_max]``；
3. **新指标零前视**（``delta_ratio`` / ``er_20`` / ``dist_ema20_atr``）与手算；
4. **冷静期、微观结构过滤、``crowd_multiplier=0.0``、分批止盈 + 推保本**的手算闭环；
5. ``--entry-multipliers`` 钩子、``--no-reports``、锁定配置与冒烟全链路。

撮合测试里手工构造的 4H 信号柱复用 ``tests/test_phase4_cta.py`` 的工具（``bar`` / ``breakout`` / ``signal_frame`` …）。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math

import numpy as np
import polars as pl
import pytest

from scripts.run_phase4_cta import main as cta_cli
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.cta.signals import ER_WINDOW, SignalParams, aggregate_bars, compute_signals, signal_columns
from src.cta.universe import UniverseParams, monthly_pools, pool_members
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from test_phase4_cta import (
    QV,
    SYM,
    T0,
    TRADE_ENTRY_FIELDS,
    assert_identical,
    bar,
    breakdown,
    breakout,
    flat,
    panel_from,
    signal_frame,
    tamper_future,
)

UTC = dt.timezone.utc
HOUR = dt.timedelta(hours=1)
FEE = 0.0008
NAN = float("nan")
POOL = UniverseParams(min_adv_usd=100_000_000, top_n=10)
BASELINE_BAR_COLUMNS = (
    "symbol", "bar_time", "close_time", "open", "high", "low", "close", "n_bars", "quote_volume", "last_bar_ts",
)


def stage1_signal_columns(params: SignalParams) -> tuple[str, ...]:
    """Stage 1（提交 ``994ab1e``）``signal_columns`` 的列：新增列之后的信号表在这些列上必须逐字节不变。"""
    return (
        *BASELINE_BAR_COLUMNS, "funding_last", "log_ret", "sigma", "true_range", "atr",
        *(f"momentum_{k}" for k in params.tsmom_lookbacks), "score", "donchian_high", "donchian_low",
    )


STAGE1_TRADE_COLUMNS = (
    "symbol", "side", "signal_time", "entry_time", "entry_price", "exit_time", "exit_price", "qty", "notional", "weight",
    "equity_at_entry", "crowd_mult", "adv_rank", "atr_signal", "atr_frac", "stop_initial", "stop_final", "extreme_final",
    "holding_hours", "exit_reason", "is_open", "price_pnl", "fee_open", "fee_exit", "funding_pnl", "net_pnl",
)
SUMMARY_KEYS = (
    "run_id", "run_name", "smoke", "data", "window", "config_line", "cost", "metrics", "stress", "trades", "legs", "yearly",
    "symbols", "pools", "btc_buy_and_hold", "acceptance", "gates",
)
STAGE2_CONFIGS = ("p4s2_cta_r1_slow", "p4s2_cta_r2_micro", "p4s2_cta_r3_partial_tp", "p4_cta_ls_fguard_fulltrain")
NEW_SIGNAL_COLUMNS = ("taker_buy_quote_volume", "delta_ratio", "er_20", "dist_ema20_atr")
LEDGER_VALUE_COLUMNS = [name for name in cta.LEDGER_SCHEMA if name != "timestamp"]
VOL_COLUMNS = ["n_days", "vol_ann", "scale"]
FULL_WEIGHT = 0.008 / (3.0 * 0.02)  # 默认定仓：ATR/close = 2%、k_atr = 3、单币上限不触及


# --------------------------------------------------------------------------------------
# 内容指纹：DataFrame / 汇总字典 → sha256（与行序、列序绑定；null 用位图单独编码）
# --------------------------------------------------------------------------------------
def _column_bytes(series: pl.Series) -> bytes:
    mask = series.is_null().to_numpy().astype(np.uint8).tobytes()
    if series.dtype == pl.String:
        return mask + "\x00".join("" if value is None else value for value in series.to_list()).encode("utf-8")
    if series.dtype == pl.Boolean:
        return mask + series.cast(pl.UInt8).fill_null(255).to_numpy().astype(np.uint8).tobytes()
    return mask + np.ascontiguousarray(series.cast(pl.Float64).to_numpy(), dtype="<f8").tobytes()


def frame_digest(frame: pl.DataFrame, columns=None) -> str:
    digest = hashlib.sha256()
    names = list(columns) if columns is not None else frame.columns
    digest.update("\x00".join(names).encode("utf-8"))
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(_column_bytes(frame[name]))
    return digest.hexdigest()


def object_digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def engine_world(panel: pl.DataFrame, start: dt.datetime, end: dt.datetime, *, rules=None, sizing=None, fee=FEE, signals=None, **engine):
    """合成面板上的完整链路：月度币池 → 4H 信号 → 逐小时账本（与 Stage 1 测试里的 ``world`` 同款，另可透传引擎参数）。"""
    pools = monthly_pools(panel, start, end, POOL)
    members = pool_members(pools)
    signals = compute_signals(panel, SignalParams()) if signals is None else signals
    symbols = sorted({symbol for group in members.values() for symbol in group} | {BTC_SYMBOL})
    bars = cta.build_hourly_bars(panel, symbols, start, end)
    result = cta.run_engine(
        bars, signals, members, rules or cta.RuleParams(), sizing or cta.SizingParams(), cta.EngineParams(), fee, **engine
    )
    return pools, signals, result


def golden_digests() -> dict[str, str]:
    """默认参数（以及 Stage 1 已有的参数组合）下的内容指纹。期望值由基线代码 ``994ab1e`` 算出，见 ``GOLDEN``。"""
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * 200, seed=7)
    start = panel["timestamp"].min() + dt.timedelta(days=62)
    end = panel["timestamp"].max()
    out: dict[str, str] = {}
    worlds = (
        ("default", cta.RuleParams(), cta.SizingParams(), FEE, SignalParams()),
        ("guard", cta.RuleParams(funding_crowd_guard=True), cta.SizingParams(max_coin_weight=0.2), 0.0015, SignalParams()),
        ("wide", cta.RuleParams(funding_crowd_guard=True, k_atr=4.0), cta.SizingParams(), FEE, SignalParams(
            donchian_window=60, tsmom_lookbacks=(30, 90, 240)
        )),
    )
    for name, rules, sizing, fee, signal_params in worlds:
        signals = compute_signals(panel, signal_params)
        _, _, result = engine_world(panel, start, end, rules=rules, sizing=sizing, fee=fee, signals=signals)
        out[f"{name}.signals"] = frame_digest(signals, stage1_signal_columns(signal_params))
        out[f"{name}.pools"] = frame_digest(monthly_pools(panel, start, end, POOL))
        out[f"{name}.ledger"] = frame_digest(result.ledger)
        out[f"{name}.trades"] = frame_digest(result.trades, STAGE1_TRADE_COLUMNS)
        out[f"{name}.stops"] = frame_digest(result.stops)
        out[f"{name}.equity"] = hashlib.sha256(np.ascontiguousarray(result.equity, dtype="<f8").tobytes()).hexdigest()
    # 整条编排（币池 → 信号 → 四档成本账本 → 汇总），非冒烟模式、不落盘
    cfg = load_config(REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard.yaml")
    cfg["data"] = {"start": start - dt.timedelta(days=62), "oos_start": start, "oos_end": end}
    summary = cp.run_phase4_cta(cfg, panel=panel, save=False, run_id="golden", console=cp.make_console())
    out["pipeline.summary"] = object_digest({key: summary[key] for key in SUMMARY_KEYS})
    return out


# 由提交 994ab1e 的基线代码算出（tests/test_phase4_cta_s2.py 的 golden_digests，在改动 src/ 之前运行；
# 两个独立进程的结果逐位相同）。任何让这些指纹变化的改动都意味着默认参数下的回归结果不再逐字节不变。
GOLDEN: dict[str, str] = {
    "default.signals": "5bff6ca9c449c1c1a5960b2f720d237aa77765948e50d725a6f069da2c8d0bc4",
    "default.pools": "94a629a60bde1ec1ad7ec196e97f665011b4c9bd3456a1bc6eeabde09580a558",
    "default.ledger": "931ca622e9171ba62bab0171af440280256ed4e1135c3a61e134eb6ce4b28bf4",
    "default.trades": "1c7c249679a9d635c7c4d25fbe0e1efd111a26b5d5a338fc0a0dfd0f9abeead8",
    "default.stops": "359cab100946445851e27827a25d2d43343bff77c9fe7bde246c79dfa248cca4",
    "default.equity": "79e89b2c8e1870593d306ae90bde0dc81ddbda2f14056437de1c6b2761a2ef4d",
    "guard.signals": "5bff6ca9c449c1c1a5960b2f720d237aa77765948e50d725a6f069da2c8d0bc4",
    "guard.pools": "94a629a60bde1ec1ad7ec196e97f665011b4c9bd3456a1bc6eeabde09580a558",
    "guard.ledger": "c633a24ced792007d145d647503d10eb9a1701936dd9e5f6817fae47836cf939",
    "guard.trades": "9bfa42a5718e473f54037061bf9550e8fcabd032eb107d77195cdafd7389d2f9",
    "guard.stops": "359cab100946445851e27827a25d2d43343bff77c9fe7bde246c79dfa248cca4",
    "guard.equity": "b2209afd722e658165680069110bc50cd3159cc8401c22efd922003df903f657",
    "wide.signals": "8edc14f27d8665e51bd82a03ff9524623f95ad667af449aacd9f18aca2cec658",
    "wide.pools": "94a629a60bde1ec1ad7ec196e97f665011b4c9bd3456a1bc6eeabde09580a558",
    "wide.ledger": "0d972dfb9f0e3d1a7bf467f44b777a4fc0fdfbb6159a82952eb0185f90cfd2ce",
    "wide.trades": "ebe43ebd5980e5548a8602b2dbaf35acb9bd1afecc18067a525c714bf1a9b32d",
    "wide.stops": "cf58787927d102b9fbdc2e642163d64dc49fd70e64286448104732c0145b36f6",
    "wide.equity": "be7f5cfc8ef57fe5526aecd7b0daa2162e29ccede65b6e65f9f0904ce51fa83a",
    "pipeline.summary": "10ea5c746815faa606fcc6fb2b89ac3e6361c20a33b91665080a58c763e7f306",
}


@pytest.mark.slow
def test_stage1_defaults_are_byte_identical_to_the_baseline():
    """默认参数下原有信号、账本与指标逐字节不变：内容指纹与基线代码算出的完全相同。"""
    assert golden_digests() == GOLDEN


def test_new_columns_are_appended_after_the_stage1_columns():
    """信号表 / 逐笔记录：Stage 1 的列原位不动，新增列只在表尾。"""
    columns = signal_columns()
    stage1 = list(stage1_signal_columns(SignalParams()))
    assert len(stage1) == 21 and columns[:21] == stage1 and columns[21:] == list(NEW_SIGNAL_COLUMNS)
    assert list(cta.TRADE_SCHEMA)[:26] == list(STAGE1_TRADE_COLUMNS) and list(cta.TRADE_SCHEMA)[26:] == ["partial_tp_hit"]


# --------------------------------------------------------------------------------------
# 工具：手工构造 4H 信号柱（带 Stage 2 指标）与单合约场景
# --------------------------------------------------------------------------------------
def at(hours: int) -> dt.datetime:
    return T0 + dt.timedelta(hours=hours)


def with_indicators(frame: pl.DataFrame, **columns) -> pl.DataFrame:
    """给手工信号表的指定柱填上 Stage 2 指标列：``delta_ratio={闭合小时: 值}``；没填的柱保持 null。"""
    for name, values in columns.items():
        expr = pl.col(name) if name in frame.columns else pl.lit(None, dtype=pl.Float64)
        for hour, value in values.items():
            expr = pl.when(pl.col("close_time") == at(hour)).then(pl.lit(float(value), dtype=pl.Float64)).otherwise(expr)
        frame = frame.with_columns(expr.alias(name))
    return frame


def hold_bars(hours: int, score: float = 0.5, *, close: float = 101.5) -> list[tuple]:
    """入场之后每根 4H 柱：价格不动、分数同向（既不触发趋势衰减，也不把吊灯止损线推高）。"""
    return [bar(hour + 4, close, score, high=close, low=close) for hour in range(4, hours - 4, 4)]


def run_s(
    panel: pl.DataFrame, signals: pl.DataFrame, pools: dict, start: dt.datetime, end: dt.datetime, *, rules=None, sizing=None,
    fee: float = FEE, symbols=None, **engine
) -> cta.EngineResult:
    symbols = symbols or sorted(panel["symbol"].unique().to_list())
    bars = cta.build_hourly_bars(panel, symbols, start, end)
    return cta.run_engine(
        bars, signals, pools, rules or cta.RuleParams(), sizing or cta.SizingParams(), cta.EngineParams(), fee, **engine
    )


def one_entry(*, indicators=None, rules=None, hours: int = 12, signal=None, sizing=None, **engine) -> cta.EngineResult:
    """单合约：第 4 小时闭合的柱向上突破，第 4 小时开盘以 101 建仓（之后价格回到 100，持仓到窗口末）。"""
    rows = flat(hours)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    signals = [signal or breakout(4, 100.0), *hold_bars(hours)]
    frame = with_indicators(signal_frame(SYM, signals), **(indicators or {}))
    return run_s(panel_from({SYM: rows}), frame, {T0: [SYM]}, T0, at(hours - 1), rules=rules, sizing=sizing, **engine)


def multipliers_frame(rows: list[tuple[str, int, str, float]], start: dt.datetime = T0) -> pl.DataFrame:
    return pl.DataFrame(
        {"symbol": [r[0] for r in rows], "signal_time": [start + dt.timedelta(hours=r[1]) for r in rows],
         "side": [r[2] for r in rows], "meta_mult": [r[3] for r in rows]},
        schema={"symbol": pl.String, "signal_time": cta.TS, "side": pl.String, "meta_mult": pl.Float64},
        orient="row",
    )


def tamper_window(panel: pl.DataFrame, first: dt.datetime, last: dt.datetime, seed: int) -> pl.DataFrame:
    """只篡改开盘时间在 ``[first, last]`` 内的 1H K 线（价格、成交额、资金费率）；更早与更晚的行都不动。"""
    inside = ((panel["timestamp"] >= first) & (panel["timestamp"] <= last)).to_numpy()
    rng = np.random.default_rng(seed)
    columns: list[pl.Expr | pl.Series] = []
    for name in ("open", "high", "low", "close", "mark_close", "quote_volume", "taker_buy_quote_volume"):
        shock = np.ones(panel.height)
        shock[inside] = np.exp(rng.normal(0.0, 0.3, size=int(inside.sum())))
        columns.append((pl.col(name) * shock).alias(name))
    funding = panel["funding_rate"].to_numpy().copy()
    funding[inside] = rng.uniform(-0.005, 0.005, size=int(inside.sum()))
    columns.append(pl.Series("funding_rate", funding, dtype=pl.Float64))
    return panel.with_columns(columns)


@pytest.fixture(scope="module")
def world() -> tuple[pl.DataFrame, dt.datetime, dt.datetime]:
    """40 个合约 × 200 天的合成面板；样本外窗口从第 62 天起（与黄金回归同一个面板）。"""
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * 200, seed=7)
    start = panel["timestamp"].min() + dt.timedelta(days=62)
    return panel, start, panel["timestamp"].max()


ALL_RULES = cta.RuleParams(
    funding_crowd_guard=True, cooldown_bars=6, require_delta_confirm=True, min_er_20=0.05, max_extension_atr=3.5, partial_tp_r=2.0
)
ALL_SIZING = cta.SizingParams(vol_target_ann=0.18)


# ======================================================================================
# 一、新指标：手算与零前视
# ======================================================================================
def stepped_panel(closes: list[float], takers: list[float]) -> pl.DataFrame:
    """``len(closes)`` 根 4H 柱：每根由 4 根价格恒为 ``closes[i]`` 的 1H K 线拼成；第 i 根柱的主动买入成交额合计 ``takers[i]``。"""
    rows: dict[int, tuple] = {}
    for i, close in enumerate(closes):
        for k in range(4):
            rows[4 * i + k] = (close, close, close, close, 0.0, QV)
    panel = panel_from({SYM: rows})
    taker = np.repeat(np.asarray(takers, dtype=float) / 4.0, 4)
    return panel.with_columns(pl.Series("taker_buy_quote_volume", taker, dtype=pl.Float64))


def test_new_indicators_match_hand_calculations():
    n = 40
    closes = [100.0 + 0.4 * i + (0.3 if i % 2 else 0.0) for i in range(n)]
    takers = [4 * QV * (0.3 + 0.01 * i) for i in range(n)]
    signals = compute_signals(stepped_panel(closes, takers))
    assert signals.height == n

    change = [math.nan] + [abs(closes[i] - closes[i - 1]) for i in range(1, n)]
    ema = [closes[0]]
    for i in range(1, n):
        ema.append(ema[-1] + (closes[i] - ema[-1]) * (2.0 / 21.0))  # ewm_mean(span=20, adjust=False)
    for i in range(n):
        assert signals["taker_buy_quote_volume"][i] == pytest.approx(takers[i], rel=1e-12)
        assert signals["delta_ratio"][i] == pytest.approx((2.0 * takers[i] - 4 * QV) / (4 * QV), rel=1e-12)
        if i < ER_WINDOW:
            assert signals["er_20"][i] is None
        else:
            assert signals["er_20"][i] == pytest.approx(abs(closes[i] - closes[i - ER_WINDOW]) / sum(change[i - 19 : i + 1]), rel=1e-12)
        if i < 19:
            assert signals["dist_ema20_atr"][i] is None  # EMA / ATR 不满窗：是 null，不是除以 eps 的巨值
        else:
            atr = sum(change[i - 13 : i + 1]) / 14.0
            assert signals["atr"][i] == pytest.approx(atr, rel=1e-12)
            assert signals["dist_ema20_atr"][i] == pytest.approx((closes[i] - ema[i]) / atr, rel=1e-12, abs=1e-12)
    assert [signals[name].is_null().sum() for name in ("er_20", "dist_ema20_atr")] == [20, 19]
    assert signals["delta_ratio"].null_count() == 0


def test_efficiency_ratio_is_zero_when_flat_and_one_when_straight():
    flat_signals = compute_signals(stepped_panel([100.0] * 30, [QV] * 30))
    assert flat_signals["er_20"][20:].to_list() == [0.0] * 10  # 分子为 0
    assert flat_signals["dist_ema20_atr"][20:].to_list() == [0.0] * 10  # 分子、ATR 都为 0：除以 eps 仍然是 0
    trend = compute_signals(stepped_panel([100.0 * 1.01 ** i for i in range(30)], [QV] * 30))
    assert trend["er_20"][20:].to_list() == pytest.approx([1.0] * 10, rel=1e-12)  # 净变动 = 路径长度
    # 稳定上涨里的乖离是有限的正值：EMA 滞后约占价格的 8.6%，ATR 约占 0.99% → 8 ~ 10 个 ATR
    assert 8.0 < trend["dist_ema20_atr"][29] < 10.0


def test_indicator_windows_count_retained_bars():
    rows = {h: (100.0 + h * 0.01, 100.1 + h * 0.01, 99.9 + h * 0.01, 100.05 + h * 0.01, 0.0) for h in range(4 * 30)}
    for h in (12, 13, 14):  # [12,16) 的 4H 柱整根丢弃
        del rows[h]
    signals = compute_signals(panel_from({SYM: rows}))
    assert signals.height == 29 and signals["close_time"][3] == at(20)  # 第 4 根保留柱是 [16,20)
    assert signals["er_20"].is_null().sum() == 20  # 满窗按保留下来的柱数：第 21 根保留柱（原第 22 根）才有值
    assert signals["dist_ema20_atr"].is_null().sum() == 19


@pytest.mark.parametrize("cutoff_day, seed", [(30, 0), (60, 1), (85, 2)])
@pytest.mark.slow
def test_new_indicators_are_unchanged_by_future_tampering(small_panel, cutoff_day: int, seed: int):
    """篡改 cutoff 及之后的全部 1H 行情、成交额与资金费率：cutoff 及之前闭合的柱上，新列逐位不变。"""
    first = small_panel["timestamp"].min()
    cutoff = first + dt.timedelta(days=cutoff_day, hours=13)  # 不落在 4H 边界上
    base, tampered = compute_signals(small_panel), compute_signals(tamper_future(small_panel, cutoff, seed))
    closed = pl.col("close_time") <= cutoff
    assert base.filter(closed).height > 1000
    assert_identical(base.filter(closed), tampered.filter(closed), [*NEW_SIGNAL_COLUMNS, "symbol", "close_time"])
    assert_identical(base.filter(closed), tampered.filter(closed), list(stage1_signal_columns(SignalParams())))
    # 正向对照：cutoff 之后闭合的柱确实变了（测试不是空转）
    later = pl.col("close_time") > cutoff
    for name in NEW_SIGNAL_COLUMNS:
        assert not base.filter(later)[name].equals(tampered.filter(later)[name]), name
    # 4H 聚合本身也因果：taker 求和只看柱内的 1H K 线
    bars = aggregate_bars(small_panel)
    assert_identical(bars.filter(closed), aggregate_bars(tamper_future(small_panel, cutoff, seed + 10)).filter(closed), bars.columns)


# ======================================================================================
# 二、因果组合目标波动率缩放
# ======================================================================================
def expected_scale(returns: np.ndarray, sizing: cta.SizingParams) -> tuple[int, float, float]:
    """规格书公式的独立手算：(完整日数, 年化波动, 缩放因子)。"""
    n = int(returns.size)
    if n < sizing.vol_min_days:
        return n, math.nan, 1.0
    sample = returns[-sizing.vol_lookback_days :]
    deviations = sample - sample.mean()
    ann = math.sqrt(float(np.sum(deviations * deviations) / (sample.size - 1)) * 365.0)
    if ann <= 1e-8:
        return n, ann, 1.0
    return n, ann, min(max(sizing.vol_target_ann / ann, sizing.vol_scale_min), sizing.vol_scale_max)


def test_vol_scale_matches_the_specified_formula():
    sizing = cta.SizingParams(vol_target_ann=0.18)

    def alternating(amplitude: float, n: int) -> list[float]:
        return [amplitude if i % 2 == 0 else -amplitude for i in range(n)]

    def annualized(amplitude: float, n: int) -> float:  # ±a 交替：均值 0，样本标准差 a·sqrt(n/(n−1))
        return amplitude * math.sqrt(n / (n - 1)) * math.sqrt(365.0)

    n_days, ann, scale = cta.vol_scale([], sizing)
    assert (n_days, scale) == (0, 1.0) and math.isnan(ann)  # 完整日不足：1.0，波动记 NaN
    warmup = cta.vol_scale(alternating(0.02, 19), sizing)
    assert warmup[0] == 19 and math.isnan(warmup[1]) and warmup[2] == 1.0  # 不足 vol_min_days = 20
    constant = cta.vol_scale([0.02] * 40, sizing)
    assert constant[0] == 40 and constant[2] == 1.0 and constant[1] <= 1e-8  # 收益恒定：波动约为 0 → 1.0
    off = cta.vol_scale(alternating(0.05, 30), cta.SizingParams())
    assert off[0] == 30 and math.isnan(off[1]) and off[2] == 1.0  # 未开启：恒为 1.0
    calm = cta.vol_scale(alternating(0.003, 30), sizing)
    assert calm[1] == pytest.approx(annualized(0.003, 30), rel=1e-12) and calm[2] == 1.0  # 年化约 5.8%：被上限截到 1.0
    normal = cta.vol_scale(alternating(0.02, 30), sizing)
    assert normal[1] == pytest.approx(annualized(0.02, 30), rel=1e-12)
    assert normal[2] == pytest.approx(0.18 / normal[1], rel=1e-12) and 0.25 < normal[2] < 1.0
    assert cta.vol_scale(alternating(0.05, 30), sizing)[2] == 0.25  # 年化约 97%：被下限截到 0.25
    # 只用最近 vol_lookback_days 个：前 10 天剧烈、后 30 天平静 → 波动与缩放和只有后 30 天相同
    assert cta.vol_scale(alternating(0.5, 10) + alternating(0.02, 30), sizing)[1:] == normal[1:]
    assert cta.vol_scale(alternating(0.02, 45), sizing)[0] == 45  # 完整日数按全部可用日计，不只是回看窗内的


@pytest.mark.slow
def test_vol_history_is_recomputed_from_prior_daily_closes_only(world):
    """逐决策点核对：n_days 与 s_vol 恰好等于“严格早于决策日的每日 23:00 权益”的独立重算。"""
    panel, start, end = world
    sizing = cta.SizingParams(vol_target_ann=0.18)
    _, _, result = engine_world(panel, start, end, rules=cta.RuleParams(funding_crowd_guard=True), sizing=sizing)
    history = result.vol_history
    n_hours = int((end - start) / HOUR) + 1
    assert history.height == math.ceil(n_hours / 4) == 828 and history["timestamp"][0] == start
    assert result.trades.height > 50
    assert history["n_days"].to_list() == [(t - start).days for t in history["timestamp"].to_list()]  # 只数 t 所在日之前的完整日
    warmed = history.filter(pl.col("n_days") >= sizing.vol_min_days)
    assert warmed.height > 500
    dates, daily = cta.daily_equity(result.timestamps, result.equity)  # 每个 UTC 自然日 23:00 的权益（升序）
    assert len(dates) == 138
    for row in history.iter_rows(named=True):
        closes = daily[(dates < row["timestamp"].date()).to_numpy()]  # 严格早于决策日的各日收盘
        returns = closes / np.r_[result.initial_equity, closes[:-1]] - 1.0  # 首日的前值取初始权益
        n_days, ann, scale = expected_scale(returns, sizing)
        assert row["n_days"] == n_days
        assert row["scale"] == pytest.approx(scale, rel=1e-12)
        assert row["vol_ann"] == pytest.approx(ann, rel=1e-12, nan_ok=True)
        # 引擎内部的日收益序列与从账本独立重出来的逐位相同（同一个函数、同一组输入 → 逐位相同的结果）
        n_inner, ann_inner, scale_inner = cta.vol_scale(returns, sizing)
        assert (n_inner, scale_inner) == (row["n_days"], row["scale"])
        assert (math.isnan(ann_inner) and math.isnan(row["vol_ann"])) or ann_inner == row["vol_ann"]
    assert 0.25 <= history["scale"].min() < 0.9 and history["scale"].max() <= 1.0  # 始终落在 [0.25, 1.0]
    assert (history["scale"] < 1.0).sum() > 100  # 预热期之后确实有一段已实现波动高于 18%，缩放真的被触发
    # 开仓权重不超过 min(风险定仓, 单币上限) × s_vol；决策时的分配杠杆不超过 max_gross_leverage
    trades = result.trades.join(history.rename({"timestamp": "signal_time"}), on="signal_time", how="inner")
    assert trades.height == result.trades.height
    target = (0.008 / (3.0 * trades["atr_frac"]) * trades["crowd_mult"]).clip(upper_bound=0.25)
    assert (trades["weight"] <= target * trades["scale"] + 1e-15).all() and (trades["weight"] > 0).all()
    assert result.max_alloc_gross_leverage <= 1.5
    # 前 20 个完整日是预热期：缩放恒为 1.0，账本与不开启缩放时逐位相同
    plain = engine_world(panel, start, end, rules=cta.RuleParams(funding_crowd_guard=True))[2]
    before = pl.col("timestamp") < start + dt.timedelta(days=20)
    assert_identical(plain.ledger.filter(before), result.ledger.filter(before), LEDGER_VALUE_COLUMNS)
    np.testing.assert_array_equal(plain.equity[: 20 * 24], result.equity[: 20 * 24])


@pytest.mark.slow
def test_vol_scale_only_uses_days_before_the_decision_day(world):
    """只篡改某一天盘中的行情：当天的权益路径变了，但当天的每个决策点的 s_vol 逐位不变（只用之前的完整日）；
    篡改某天 13:00 及之后的行情：此前每个决策点的 s_vol 与账本逐位不变。"""
    panel, start, end = world
    rules, sizing = cta.RuleParams(funding_crowd_guard=True), cta.SizingParams(vol_target_ann=0.18)
    _, _, base = engine_world(panel, start, end, rules=rules, sizing=sizing)
    first = panel["timestamp"].min()
    for day in (100, 140, 180):
        day_start = first + dt.timedelta(days=day)
        cutoff = day_start + dt.timedelta(hours=13)
        _, _, same_day = engine_world(tamper_window(panel, day_start + dt.timedelta(hours=2), cutoff, day), start, end, rules=rules, sizing=sizing)
        on_day = (pl.col("timestamp") >= day_start) & (pl.col("timestamp") < day_start + dt.timedelta(days=1))
        assert base.vol_history.filter(on_day).height == 6  # 当天的 6 个决策点
        assert_identical(base.vol_history.filter(on_day), same_day.vol_history.filter(on_day), VOL_COLUMNS)
        touched = (pl.col("timestamp") >= day_start + dt.timedelta(hours=2)) & (pl.col("timestamp") <= cutoff)
        assert not base.ledger.filter(touched)["equity"].equals(same_day.ledger.filter(touched)["equity"])  # 正向对照：当天盘中权益变了
        _, _, later = engine_world(tamper_future(panel, cutoff, day), start, end, rules=rules, sizing=sizing)
        before = pl.col("timestamp") < cutoff
        assert_identical(base.vol_history.filter(before), later.vol_history.filter(before), VOL_COLUMNS)
        assert_identical(base.ledger.filter(before), later.ledger.filter(before), LEDGER_VALUE_COLUMNS)
        assert later.vol_history.filter(~before).height == (199 - day) * 6 + 2  # 当天 16:00 / 20:00 两个 + 之后每天 6 个决策点


def test_vol_targeting_validation():
    with pytest.raises(ValueError, match="vol_target_ann"):
        cta.SizingParams(vol_target_ann=0.0)
    with pytest.raises(ValueError, match="vol_min_days"):
        cta.SizingParams(vol_target_ann=0.18, vol_min_days=40)
    with pytest.raises(ValueError, match="vol_scale_min"):
        cta.SizingParams(vol_target_ann=0.18, vol_scale_min=0.5, vol_scale_max=0.25)
    with pytest.raises(ValueError, match=">= 2"):
        cta.SizingParams(vol_target_ann=0.18, vol_lookback_days=1)
    cta.SizingParams(vol_lookback_days=1)  # 未开启缩放时不校验这些参数


# ======================================================================================
# 三、止损后冷静期
# ======================================================================================
def cooldown_world(*, stop_hour: int | None, cooldown_bars: int, hours: int = 44) -> cta.EngineResult:
    """第 4 小时以 101 做多（止损 95）。``stop_hour`` 给出时在该小时盘中止损；为 None 时第 8 小时开盘因趋势衰减离场。
    之后每根 4H 柱都再给同向突破信号。"""
    rows = flat(hours)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    signals = [breakout(4, 100.0)]
    if stop_hour is None:
        rows[8] = (105.0, 106.0, 104.0, 105.0, 0.0)
        signals.append(bar(8, 101.5, -0.1, high=101.5, low=101.5))  # 闭合时 S < 0：下一根 1H open 平仓
    else:
        rows[stop_hour] = (101.5, 101.5, 94.0, 95.0, 0.0)  # 盘中触及止损 95
    signals += [breakout(hour, 100.0) for hour in range(12 if stop_hour is None else 8, hours - 3, 4)]
    return run_s(panel_from({SYM: rows}), signal_frame(SYM, signals), {T0: [SYM]}, T0, at(hours - 1), rules=cta.RuleParams(cooldown_bars=cooldown_bars))


def test_cooldown_blocks_same_direction_reentry_for_the_specified_bars():
    result = cooldown_world(stop_hour=10, cooldown_bars=6)
    # 止损在第 10 小时：之后 24 小时内（第 12 / 16 / 20 / 24 / 28 / 32 小时闭合的柱）不能同向再开仓，第 36 小时才可以
    assert result.trades["entry_time"].to_list() == [at(4), at(36)]
    first, second = result.trades.row(0, named=True), result.trades.row(1, named=True)
    assert first["exit_time"] == at(10) and first["exit_reason"] == "stop" and first["exit_price"] == 95.0
    assert second["signal_time"] == at(36) and second["side"] == "long" and second["is_open"] is True
    assert result.entry_counts["n_candidates"] == 8 and result.entry_counts["n_blocked_cooldown"] == 6


@pytest.mark.parametrize("stop_hour, allowed, blocked", [(12, 16, 0), (13, 20, 1)])
def test_cooldown_expires_exactly_after_cooldown_bars(stop_hour: int, allowed: int, blocked: int):
    """冷静期按时间算：``t < 止损时刻 + cooldown_bars × 4h`` 的决策点被拦，恰好相等的那个放行。"""
    result = cooldown_world(stop_hour=stop_hour, cooldown_bars=1)
    assert result.trades["entry_time"].to_list() == [at(4), at(allowed)]
    assert result.entry_counts["n_blocked_cooldown"] == blocked


def test_cooldown_only_applies_to_stop_exits_and_the_same_direction():
    # 趋势衰减离场不触发冷静期：第 8 小时开盘平仓，第 12 小时的突破照常开仓
    decay = cooldown_world(stop_hour=None, cooldown_bars=6, hours=28)
    assert decay.trades["entry_time"].to_list() == [at(4), at(12)] and decay.trades["exit_reason"].to_list() == ["trend_decay", "open"]
    assert decay.trades["exit_time"].to_list() == [at(8), at(28)]
    assert decay.entry_counts["n_blocked_cooldown"] == 0
    # 止损之后反向信号不受限：第 10 小时止损，第 12 小时的向下突破照常开空
    rows = flat(24)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    rows[10] = (101.5, 101.5, 94.0, 95.0, 0.0)
    signals = [breakout(4, 100.0), bar(8, 101.5, 0.5, high=101.5, low=101.5), breakdown(12, 100.0), bar(16, 100.0, -0.5, high=100.0, low=100.0)]
    result = run_s(panel_from({SYM: rows}), signal_frame(SYM, signals), {T0: [SYM]}, T0, at(23), rules=cta.RuleParams(cooldown_bars=6))
    assert result.trades["side"].to_list() == ["long", "short"] and result.trades["entry_time"].to_list() == [at(4), at(12)]
    # 默认 cooldown_bars = 0：止损后下一根柱就能同向再开仓（Stage 1 行为）
    assert cooldown_world(stop_hour=10, cooldown_bars=0).trades["entry_time"].to_list() == [at(4), at(12)]
    with pytest.raises(ValueError, match="cooldown_bars"):
        cta.RuleParams(cooldown_bars=-1)


# ======================================================================================
# 四、入场过滤与 crowd_multiplier = 0
# ======================================================================================
@pytest.mark.parametrize(
    "rules, indicators, opened, blocked",
    [
        (cta.RuleParams(require_delta_confirm=True), dict(delta_ratio={4: 0.1}), True, None),
        (cta.RuleParams(require_delta_confirm=True), dict(delta_ratio={4: -0.1}), False, "n_blocked_delta"),
        (cta.RuleParams(require_delta_confirm=True), dict(delta_ratio={4: 0.0}), False, "n_blocked_delta"),  # 须严格同号
        (cta.RuleParams(require_delta_confirm=True), dict(delta_ratio={4: NAN}), False, "n_blocked_delta"),  # 缺值不开仓
        (cta.RuleParams(require_delta_confirm=True, min_er_20=0.2), dict(delta_ratio={4: 0.1}, er_20={4: 0.2}), True, None),
        (cta.RuleParams(require_delta_confirm=True, min_er_20=0.2), dict(delta_ratio={4: 0.1}, er_20={4: 0.199}), False, "n_blocked_er"),
        (cta.RuleParams(min_er_20=0.2), dict(er_20={4: NAN}), False, "n_blocked_er"),
        (cta.RuleParams(max_extension_atr=3.5), dict(dist_ema20_atr={4: 3.5}), True, None),
        (cta.RuleParams(max_extension_atr=3.5), dict(dist_ema20_atr={4: 3.6}), False, "n_blocked_extension"),  # 追高：做多被拦
        (cta.RuleParams(max_extension_atr=3.5), dict(dist_ema20_atr={4: NAN}), False, "n_blocked_extension"),
        # 三道过滤同时开：全部通过才开仓；任何一道不过都被拦（按冷静期 → 失衡 → 效率比 → 防追高的顺序判）
        (ALL_RULES, dict(delta_ratio={4: 0.3}, er_20={4: 0.5}, dist_ema20_atr={4: 1.0}), True, None),
        (ALL_RULES, dict(delta_ratio={4: 0.3}, er_20={4: 0.5}, dist_ema20_atr={4: 4.0}), False, "n_blocked_extension"),
        (ALL_RULES, dict(delta_ratio={4: 0.3}, er_20={4: 0.01}, dist_ema20_atr={4: 4.0}), False, "n_blocked_er"),
        # 过滤关闭时，同样的指标值照常开仓
        (cta.RuleParams(), dict(delta_ratio={4: -0.9}, er_20={4: 0.0}, dist_ema20_atr={4: 99.0}), True, None),
    ],
)
def test_entry_filters_pass_and_block_as_specified(rules: cta.RuleParams, indicators: dict, opened: bool, blocked):
    result = one_entry(indicators=indicators, rules=rules)
    assert (result.trades.height == 1) is opened
    if opened:
        assert result.trades["weight"].to_list() == pytest.approx([FULL_WEIGHT])  # 过滤只决定开不开，不改权重
    else:
        assert result.entry_counts[blocked] == 1
    counts = result.entry_counts
    assert counts["n_candidates"] == 1 == sum(value for key, value in counts.items() if key != "n_candidates") + int(opened)


def test_short_entries_are_filtered_symmetrically():
    def short(indicators: dict, rules: cta.RuleParams) -> bool:
        rows = flat(12)
        rows[4] = (99.0, 99.5, 98.5, 99.0, 0.0)
        signals = [breakdown(4, 100.0), *hold_bars(12, -0.5, close=99.0)]
        frame = with_indicators(signal_frame(SYM, signals), **indicators)
        return run_s(panel_from({SYM: rows}), frame, {T0: [SYM]}, T0, at(11), rules=rules).trades.height == 1

    confirm = cta.RuleParams(require_delta_confirm=True)
    assert short(dict(delta_ratio={4: -0.1}), confirm) and not short(dict(delta_ratio={4: 0.1}), confirm)
    assert not short(dict(delta_ratio={4: NAN}), confirm)
    extension = cta.RuleParams(max_extension_atr=3.5)
    assert short(dict(dist_ema20_atr={4: -3.5}), extension) and short(dict(dist_ema20_atr={4: 2.0}), extension)
    assert not short(dict(dist_ema20_atr={4: -3.6}), extension)  # 追空：做空被拦


def test_missing_indicator_columns_are_treated_as_missing_values():
    """旧的手工信号表没有 Stage 2 指标列：过滤关闭时照常开仓，过滤开启时按缺值处理（不开仓）。"""
    frame = signal_frame(SYM, [breakout(4, 100.0), *hold_bars(12)]).drop(["delta_ratio", "er_20", "dist_ema20_atr"])
    rows = flat(12)
    rows[4] = (101.0, 102.0, 100.5, 101.5, 0.0)
    pools = {T0: [SYM]}
    assert run_s(panel_from({SYM: rows}), frame, pools, T0, at(11)).trades.height == 1
    blocked = run_s(panel_from({SYM: rows}), frame, pools, T0, at(11), rules=cta.RuleParams(require_delta_confirm=True))
    assert blocked.trades.height == 0 and blocked.entry_counts["n_blocked_delta"] == 1


def test_crowd_multiplier_zero_skips_crowded_entries():
    rules = cta.RuleParams(funding_crowd_guard=True, crowd_multiplier=0.0)
    skipped = one_entry(rules=rules, signal=breakout(4, 100.0, funding_last=0.0006))
    assert skipped.trades.height == 0 and skipped.entry_counts["n_blocked_crowd_zero"] == 1
    kept = one_entry(rules=rules, signal=breakout(4, 100.0, funding_last=0.0005))  # 没有越过阈值：满仓
    assert kept.trades["weight"].to_list() == pytest.approx([FULL_WEIGHT]) and kept.entry_counts["n_blocked_crowd_zero"] == 0
    rows = flat(12)
    rows[4] = (99.0, 99.5, 98.5, 99.0, 0.0)
    signals = [breakdown(4, 100.0, funding_last=-0.00031), *hold_bars(12, -0.5, close=99.0)]
    short = run_s(panel_from({SYM: rows}), signal_frame(SYM, signals), {T0: [SYM]}, T0, at(11), rules=rules)
    assert short.trades.height == 0 and short.entry_counts["n_blocked_crowd_zero"] == 1  # 开空越过 -0.03%：同样跳过
    assert cta.RuleParams(crowd_multiplier=0.0).crowd_multiplier == 0.0  # 校验区间放宽到 [0, 1]
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="crowd_multiplier"):
            cta.RuleParams(crowd_multiplier=bad)


def test_rule_params_are_validated():
    for bad in ({"min_er_20": 1.5}, {"min_er_20": -0.1}, {"max_extension_atr": 0.0}, {"partial_tp_r": 0.0}, {"partial_tp_frac": 0.0},
                {"partial_tp_frac": 1.0}):
        with pytest.raises(ValueError):
            cta.RuleParams(**bad)
    assert cta.RuleParams(partial_tp_frac=0.25, move_stop_to_be=False).partial_tp_frac == 0.25


@pytest.mark.slow
def test_candidate_count_reconciles_with_blocks_and_entries(world):
    """合成世界上全开过滤：候选数 = 各道拦截 + 实际成交 + 作废指令。"""
    _, _, result = engine_world(world[0], world[1], world[2], rules=ALL_RULES, sizing=ALL_SIZING, fee=0.001)
    counts = result.entry_counts
    blocked = sum(value for key, value in counts.items() if key.startswith("n_blocked_"))
    assert counts["n_candidates"] > 50 and blocked > 0
    assert counts["n_candidates"] == blocked + result.trades.height + result.n_expired_opens
    plain = engine_world(world[0], world[1], world[2], fee=0.001)[2]
    assert plain.entry_counts["n_candidates"] == plain.trades.height + plain.n_expired_opens  # 默认规则：没有拦截
    assert plain.vol_history.is_empty() and plain.vol_history.columns == list(cta.VOL_HISTORY_SCHEMA)


# ======================================================================================
# 五、分批止盈 + 推保本
# ======================================================================================
def partial_world(tp_bar: tuple, later: dict[int, tuple], *, side: int = 1, rules=None, hours: int = 28) -> cta.EngineResult:
    """第 0 小时以 100 建仓（ATR 2：多头止损 94、空头止损 106，R = 6，+2R 止盈在 112 / 88）；``tp_bar`` 是第 6 小时的 1H K 线。"""
    rows = flat(hours)
    for hour, row in {**later, 6: tp_bar}.items():
        rows[hour] = row
    first = breakout(0, 100.0) if side == 1 else breakdown(0, 100.0)
    signals = [first, *[bar(hour, 100.0, 0.5 * side, high=100.0, low=100.0) for hour in range(4, hours - 3, 4)]]
    rules = rules or cta.RuleParams(partial_tp_r=2.0)
    return run_s(panel_from({SYM: rows}), signal_frame(SYM, signals), {T0: [SYM]}, T0, at(hours - 1), rules=rules)


@pytest.mark.parametrize("side, name", [(1, "long"), (-1, "short")])
def test_partial_take_profit_and_break_even_stop_close_loop(side: int, name: str):
    """+2R 平一半（限价成交、扣平仓费）→ 止损线推到保本 → 剩下一半在保本位止损离场；现金恒等式误差 < 1e-12。"""
    if side == 1:  # 止盈柱、保本离场柱，以及其间停在保本位盈利一侧（101 / 99）的 K 线
        tp_bar, be_bar, between = (100.0, 113.0, 100.0, 100.0, 0.0), (101.0, 101.5, 99.0, 100.0, 0.0), (101.0, 101.5, 100.5, 101.0, 0.0)
    else:
        tp_bar, be_bar, between = (100.0, 100.0, 87.0, 100.0, 0.0), (99.0, 101.0, 98.5, 100.0, 0.0), (99.0, 99.5, 98.5, 99.0, 0.0)
    result = partial_world(tp_bar, {7: between, 8: (*between[:4], 0.001), 9: between, 10: be_bar}, side=side)
    row = result.trades.row(0, named=True)
    qty, half, tp_price = FULL_WEIGHT / 100.0, FULL_WEIGHT / 100.0 * 0.5, (112.0 if side == 1 else 88.0)
    pnl_tp = side * half * (tp_price - 100.0)
    fee_tp, fee_be, fee_open = half * tp_price * FEE, half * 100.0 * FEE, FULL_WEIGHT * FEE
    funding = -side * half * between[3] * 0.001  # 分批止盈之后只剩一半仓位承担第 8 小时的结算
    assert row["side"] == name and row["partial_tp_hit"] is True and row["is_open"] is False
    assert row["qty"] == qty and row["notional"] == pytest.approx(FULL_WEIGHT)  # 原单口径
    assert row["price_pnl"] == pytest.approx(pnl_tp, rel=1e-15)  # 保本位离场的那一半没有价格损益
    assert row["fee_open"] == pytest.approx(fee_open, rel=1e-15) and row["fee_exit"] == pytest.approx(fee_tp + fee_be, rel=1e-15)
    assert row["funding_pnl"] == pytest.approx(funding, rel=1e-15)
    assert row["net_pnl"] == pytest.approx(pnl_tp - fee_open - fee_tp - fee_be + funding, rel=1e-15)
    assert row["exit_time"] == at(10) and row["exit_price"] == 100.0 and row["exit_reason"] == "stop"
    assert row["stop_initial"] == (94.0 if side == 1 else 106.0) and row["stop_final"] == 100.0
    # 现金恒等式：期末权益 = 1 − 开仓费 + 分批止盈落袋 − 分批平仓费 + 资金费 − 保本位平仓费
    assert abs(result.equity[-1] - (1.0 - fee_open + pnl_tp - fee_tp + funding - fee_be)) < 1e-12
    ledger = result.ledger
    sixth, eighth, tenth = (ledger.row(hour, named=True) for hour in (6, 8, 10))
    assert sixth["realized_pnl"] == pytest.approx(pnl_tp, rel=1e-15) and sixth["fees"] == pytest.approx(fee_tp, rel=1e-15)
    assert sixth["traded_notional"] == pytest.approx(half * tp_price, rel=1e-15)
    assert abs(sixth["equity"] - (1.0 - fee_open + pnl_tp - fee_tp)) < 1e-15  # 分批止盈当小时只落袋这一半
    assert eighth["funding_pnl"] == pytest.approx(funding, rel=1e-15)
    assert tenth["fees"] == pytest.approx(fee_be, rel=1e-15) and tenth["n_long"] + tenth["n_short"] == 0
    # 止损线：入场 → 第 4 小时不动的 94 → 第 6 小时分批止盈时推到保本 100（这一条没有 ATR）→ 之后保持 100
    initial = 94.0 if side == 1 else 106.0
    assert [(s["time"], s["stop"]) for s in result.stops.iter_rows(named=True)] == [(at(0), initial), (at(4), initial), (at(6), 100.0), (at(8), 100.0)]
    assert math.isnan(result.stops.row(2, named=True)["atr"]) and result.stops.row(3, named=True)["atr"] == 2.0


def test_stop_wins_when_stop_and_take_profit_are_both_touched_in_one_bar():
    """同一根 1H K 线里既触及止损又触及止盈：保守优先，整笔按止损处理，不分批。"""
    both = partial_world((100.0, 115.0, 90.0, 100.0, 0.0), {})
    row = both.trades.row(0, named=True)
    qty = FULL_WEIGHT / 100.0
    assert row["partial_tp_hit"] is False and row["exit_reason"] == "stop" and row["exit_time"] == at(6)
    assert row["exit_price"] == 94.0 and row["qty"] == qty  # min(open, P_stop)，全部数量
    assert row["price_pnl"] == pytest.approx(qty * (94.0 - 100.0), rel=1e-15) and row["fee_exit"] == pytest.approx(qty * 94.0 * FEE, rel=1e-15)
    assert row["stop_final"] == 94.0  # 没有推保本
    # 分批止盈之后，同一根 K 线里再跌到保本位也不重判止损（小时内顺序未知）：下一根才判
    same = partial_world((100.0, 115.0, 99.0, 100.0, 0.0), {7: (100.0, 100.0, 99.0, 100.0, 0.0)})
    assert same.trades["partial_tp_hit"].to_list() == [True] and same.trades["exit_time"].to_list() == [at(7)]


def test_take_profit_fills_at_the_limit_price_even_on_a_gap_and_only_once():
    """跳空高开越过止盈价：仍按保守限价 112 成交；同一笔持仓最多分批一次；推保本可以关掉。"""
    gapped = partial_world((115.0, 116.0, 114.5, 115.0, 0.0), {7: (115.0, 130.0, 114.0, 115.0, 0.0)})
    row = gapped.trades.row(0, named=True)
    half = FULL_WEIGHT / 100.0 * 0.5
    assert row["partial_tp_hit"] is True and row["price_pnl"] == pytest.approx(half * 12.0, rel=1e-15)  # 不是 115
    seventh = gapped.ledger.row(7, named=True)
    assert seventh["realized_pnl"] == 0.0 and seventh["n_long"] == 1 and seventh["gross_notional"] > 0  # 没有第二次分批
    kept = partial_world((100.0, 113.0, 100.0, 100.0, 0.0), {}, rules=cta.RuleParams(partial_tp_r=2.0, move_stop_to_be=False))
    kept_row = kept.trades.row(0, named=True)
    assert kept_row["stop_final"] == 94.0 and kept_row["partial_tp_hit"] is True and kept_row["is_open"] is True
    assert kept_row["fee_exit"] == pytest.approx(half * 112.0 * FEE, rel=1e-15)  # 期末未平仓：只扣了分批那一半的平仓费


def test_partial_take_profit_is_off_by_default_and_respects_the_fraction():
    plain = partial_world((100.0, 200.0, 100.0, 100.0, 0.0), {}, rules=cta.RuleParams())
    row = plain.trades.row(0, named=True)
    assert row["partial_tp_hit"] is False and row["price_pnl"] == 0.0 and row["fee_exit"] == 0.0 and row["is_open"] is True
    assert plain.stops["stop"].to_list() == [94.0] * 7  # 入场 + 之后每根闭合柱各一条，没有多余记录
    quarter = partial_world((100.0, 113.0, 100.0, 100.0, 0.0), {}, rules=cta.RuleParams(partial_tp_r=1.0, partial_tp_frac=0.25))
    assert quarter.trades.row(0, named=True)["price_pnl"] == pytest.approx(FULL_WEIGHT / 100.0 * 0.25 * 6.0, rel=1e-15)  # +1R 平 25%


@pytest.mark.slow
def test_accounting_identity_holds_with_partial_take_profit_on_the_synthetic_world(world):
    panel, start, end = world
    signals = compute_signals(panel, SignalParams())
    _, _, result = engine_world(panel, start, end, rules=ALL_RULES, sizing=ALL_SIZING, fee=0.001, signals=signals)
    closed = result.trades.filter(~pl.col("is_open"))
    assert int(closed["partial_tp_hit"].sum()) >= 1
    assert abs(result.equity[-1] - 1.0 - result.trades["net_pnl"].sum()) < 1e-12
    ledger = result.ledger
    np.testing.assert_allclose(ledger["equity"].to_numpy(), (ledger["cash"] + ledger["unrealized"]).to_numpy(), rtol=0, atol=1e-15)
    assert abs(ledger["cash"][-1] - (1.0 + ledger["realized_pnl"].sum() + ledger["funding_pnl"].sum() - ledger["fees"].sum())) < 1e-12
    for row in result.trades.iter_rows(named=True):
        lines = result.stops.filter((pl.col("symbol") == row["symbol"]) & (pl.col("time") >= row["entry_time"]) & (pl.col("time") <= row["exit_time"]))
        diff = np.diff(lines["stop"].to_numpy())
        assert (diff >= 0).all() if row["side"] == "long" else (diff <= 0).all()  # 推保本也是单调收紧


@pytest.mark.slow
def test_stage2_engine_is_causal_under_future_tampering(world):
    """全部 Stage 2 规则打开：篡改 cutoff 及之后的行情，此前的账本、s_vol、交易、止损线逐位不变。"""
    panel, start, end = world
    base = engine_world(panel, start, end, rules=ALL_RULES, sizing=ALL_SIZING, fee=0.001)[2]
    for cutoff_day, seed in ((100, 0), (140, 1), (180, 2)):
        cutoff = panel["timestamp"].min() + dt.timedelta(days=cutoff_day, hours=13)
        tampered = engine_world(tamper_future(panel, cutoff, seed), start, end, rules=ALL_RULES, sizing=ALL_SIZING, fee=0.001)[2]
        before = pl.col("timestamp") < cutoff
        assert_identical(base.ledger.filter(before), tampered.ledger.filter(before), LEDGER_VALUE_COLUMNS)
        assert_identical(base.vol_history.filter(before), tampered.vol_history.filter(before), VOL_COLUMNS)
        assert_identical(base.stops.filter(pl.col("time") < cutoff).sort(["time", "symbol"]), tampered.stops.filter(pl.col("time") < cutoff).sort(["time", "symbol"]), list(cta.STOP_SCHEMA))
        entered, exited = pl.col("entry_time") < cutoff, pl.col("exit_time") < cutoff
        assert base.trades.filter(entered).height > 20 and base.trades.filter(exited).height > 10
        # cutoff 之前已平仓的整条记录不变；cutoff 之前成交的只比开仓字段（它们的出场要用到 cutoff 之后的价格）
        assert_identical(base.trades.filter(exited).sort(["exit_time", "symbol"]), tampered.trades.filter(exited).sort(["exit_time", "symbol"]), [*STAGE1_TRADE_COLUMNS, "partial_tp_hit"])
        assert_identical(base.trades.filter(entered).sort(["entry_time", "symbol"]), tampered.trades.filter(entered).sort(["entry_time", "symbol"]), list(TRADE_ENTRY_FIELDS))
        assert tampered.equity[-1] != base.equity[-1] or tampered.trades.height != base.trades.height


# ======================================================================================
# 六、外部入场权重乘数钩子
# ======================================================================================
def four_symbols() -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    names = [f"S{i:02d}/USDT:USDT" for i in range(4)]
    rows = flat(12)
    rows[0] = (100.0, 100.0, 99.9, 100.0, 0.0)
    panel = panel_from({name: dict(rows) for name in names})
    signals = pl.concat([signal_frame(name, [breakout(0, 100.0)]) for name in names])
    return panel, signals, {T0: names}


def test_entry_multipliers_skip_halve_and_keep_entries():
    panel, signals, pools = four_symbols()
    a, b, c, _ = pools[T0]
    multipliers = cta.entry_multiplier_map(multipliers_frame([(a, 0, "long", 0.0), (b, 0, "long", 0.5), (c, 0, "long", 1.0)]))
    plain = run_s(panel, signals, pools, T0, at(11))
    scaled = run_s(panel, signals, pools, T0, at(11), entry_multipliers=multipliers)
    weights = dict(zip(scaled.trades["symbol"], scaled.trades["weight"].to_list(), strict=True))
    assert scaled.trades["symbol"].sort().to_list() == sorted([b, c])  # 0.0 的与查不到的都跳过
    assert weights[b] == plain.trades.row(0, named=True)["weight"] * 0.5 == pytest.approx(FULL_WEIGHT / 2)
    assert weights[c] == plain.trades.row(0, named=True)["weight"]  # 1.0：原样（逐位相同）
    assert scaled.entry_counts == {
        "n_candidates": 4, "n_blocked_cooldown": 0, "n_blocked_delta": 0, "n_blocked_er": 0, "n_blocked_extension": 0,
        "n_blocked_crowd_zero": 0, "n_blocked_no_multiplier": 1, "n_blocked_zero_multiplier": 1,
    }
    # 乘数与波动率缩放、防拥挤系数相乘；杠杆上限只按 s_vol 缩放，不按乘数缩放
    both = run_s(
        panel, signals, pools, T0, at(11), rules=cta.RuleParams(funding_crowd_guard=True), sizing=cta.SizingParams(vol_target_ann=0.18),
        entry_multipliers=cta.entry_multiplier_map(multipliers_frame([(b, 0, "long", 0.5)])),
    )
    assert both.trades["weight"].to_list() == pytest.approx([FULL_WEIGHT * 0.5])  # 前 20 个完整日 s_vol = 1.0
    assert both.trades["crowd_mult"].to_list() == [1.0]
    # 查表键含信号时刻：差一小时就对不上 → 跳过
    shifted = run_s(panel, signals, pools, T0, at(11), entry_multipliers=cta.entry_multiplier_map(multipliers_frame([(b, 1, "long", 1.0)])))
    assert shifted.trades.height == 0 and shifted.entry_counts["n_blocked_no_multiplier"] == 4


def test_entry_multipliers_are_validated(tmp_path):
    with pytest.raises(ValueError, match="缺少列"):
        cta.entry_multiplier_map(multipliers_frame([]).drop("meta_mult"))
    with pytest.raises(ValueError, match="重复"):
        cta.entry_multiplier_map(multipliers_frame([(SYM, 0, "long", 1.0), (SYM, 0, "long", 0.5)]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cta.entry_multiplier_map(multipliers_frame([(SYM, 0, "long", 1.5)]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cta.entry_multiplier_map(multipliers_frame([(SYM, 0, "long", NAN)]))
    with pytest.raises(ValueError, match="long 或 short"):
        cta.entry_multiplier_map(multipliers_frame([(SYM, 0, "buy", 1.0)]))
    # 编排层：读 Parquet（微秒精度、不带时区的时间都能对上）、只留四列、拒绝非法取值
    frame = multipliers_frame([(SYM, 0, "long", 0.5), ("B/USDT:USDT", 8, "short", 1.0)]).with_columns(pl.lit("x").alias("note"))
    path = tmp_path / "mult.parquet"
    frame.with_columns(pl.col("signal_time").cast(pl.Datetime("us", "UTC"))).write_parquet(path)
    loaded = cp.load_entry_multipliers(path)
    assert loaded.columns == list(cp.ENTRY_MULTIPLIER_COLUMNS) and loaded.schema == multipliers_frame([]).schema
    assert cta.entry_multiplier_map(loaded) == cta.entry_multiplier_map(frame)
    bad = frame.with_columns(pl.when(pl.col("side") == "long").then(-0.1).otherwise(1.0).alias("meta_mult"))
    bad.write_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cp.load_entry_multipliers(tmp_path / "bad.parquet")
    naive = frame.with_columns(pl.col("signal_time").dt.replace_time_zone(None))
    assert cta.entry_multiplier_map(cp.load_entry_multipliers(naive)) == cta.entry_multiplier_map(frame)


# ======================================================================================
# 七、配置加载、锁定配置、--no-reports 与冒烟全链路
# ======================================================================================
MINIMAL = {"data": {"start": "2024-01-01", "oos_start": "2024-03-01", "oos_end": "2024-03-31 23:00:00"}}


def test_optional_config_fields_accept_null_and_stage2_params_resolve():
    params = cp.load_cta_params({**MINIMAL, "rules": {"min_er_20": None, "max_extension_atr": None, "partial_tp_r": None}})
    assert params.rules.min_er_20 is None and params.rules.partial_tp_r is None and params.rules.cooldown_bars == 0
    assert params.sizing.vol_target_ann is None and params.sizing.vol_lookback_days == 30 and params.sizing.vol_scale_min == 0.25
    with pytest.raises(ValueError, match="不能为空"):
        cp.load_cta_params({**MINIMAL, "sizing": {"risk_per_trade": None}})  # 非可选项仍然不能为空
    assert cp.load_cta_params({**MINIMAL, "sizing": {"vol_target_ann": None}}).sizing.vol_target_ann is None  # 可选项写 null = 关闭
    parsed = cp.load_cta_params({
        **MINIMAL,
        "rules": {"cooldown_bars": "6", "require_delta_confirm": True, "min_er_20": "0.20", "max_extension_atr": "3.5", "partial_tp_r": "2.0",
                  "move_stop_to_be": False},
        "sizing": {"vol_target_ann": "0.18", "vol_lookback_days": "30", "vol_min_days": "20", "vol_scale_min": "0.25", "vol_scale_max": "1.0"},
    })
    assert (parsed.rules.cooldown_bars, parsed.rules.min_er_20, parsed.rules.max_extension_atr, parsed.rules.partial_tp_r) == (6, 0.2, 3.5, 2.0)
    assert parsed.rules.require_delta_confirm is True and parsed.rules.move_stop_to_be is False
    assert (parsed.sizing.vol_target_ann, parsed.sizing.vol_lookback_days, parsed.sizing.vol_min_days) == (0.18, 30, 20)
    assert parsed.sizing.vol_scale_min == 0.25 and parsed.sizing.vol_scale_max == 1.0


def test_locked_stage2_configs_only_differ_in_the_listed_items():
    loaded = {name: load_config(REPO_ROOT / "configs" / "cta" / f"{name}.yaml") for name in STAGE2_CONFIGS}
    run3 = load_config(REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard.yaml")

    def flatten(node: dict, prefix: str = "") -> dict:
        out: dict = {}
        for key, value in node.items():
            if isinstance(value, dict):
                out.update(flatten(value, f"{prefix}{key}."))
            else:
                out[f"{prefix}{key}"] = value
        return out

    def differing(left: dict, right: dict) -> set[str]:
        return {key for key in left.keys() | right.keys() if left.get(key, "<absent>") != right.get(key, "<absent>")}

    flat = {name: flatten(cfg) for name, cfg in loaded.items()}
    r1, r2, r3 = (flat[name] for name in STAGE2_CONFIGS[:3])
    base = flatten(run3)
    # 候选池导出配置：相对 P4-Run3 只提前 oos_start（外加 run.name）
    assert differing(base, flat["p4_cta_ls_fguard_fulltrain"]) == {"data.oos_start", "run.name"}
    assert loaded["p4_cta_ls_fguard_fulltrain"]["data"]["oos_start"] == "2023-01-01"
    # R1 相对 P4-Run3：Donchian 60、TSMOM [30,90,240]、k_atr 4、冷静期 6、目标波动 0.18；其余新增键都是默认关闭值
    assert differing(base, r1) == {
        "run.name", "signals.donchian_window", "signals.tsmom_lookbacks", "rules.k_atr", "rules.cooldown_bars", "sizing.vol_target_ann",
        "rules.require_delta_confirm", "rules.min_er_20", "rules.max_extension_atr", "rules.partial_tp_r", "rules.partial_tp_frac",
        "rules.move_stop_to_be", "sizing.vol_lookback_days", "sizing.vol_min_days", "sizing.vol_scale_min", "sizing.vol_scale_max",
    }
    assert r1["rules.require_delta_confirm"] is False and r1["rules.min_er_20"] is None and r1["rules.max_extension_atr"] is None
    assert r1["rules.partial_tp_r"] is None and r1["rules.partial_tp_frac"] == 0.5 and r1["rules.move_stop_to_be"] is True
    assert r1["sizing.vol_lookback_days"] == 30 and r1["sizing.vol_min_days"] == 20 and r1["sizing.vol_scale_min"] == 0.25 and r1["sizing.vol_scale_max"] == 1.0
    assert differing(r1, r2) == {"run.name", "rules.require_delta_confirm", "rules.min_er_20", "rules.max_extension_atr", "rules.crowd_multiplier"}
    assert differing(r2, r3) == {"run.name", "rules.partial_tp_r"}
    # 规格书 2.3 事前锁定的常数
    r1p = cp.load_cta_params(loaded["p4s2_cta_r1_slow"])
    assert r1p.signals.donchian_window == 60 and r1p.signals.tsmom_lookbacks == (30, 90, 240) and r1p.signals.vol_window == 60
    assert r1p.rules.k_atr == 4.0 and r1p.rules.cooldown_bars == 6 and r1p.rules.allow_short is True and r1p.rules.funding_crowd_guard is True
    assert r1p.rules.crowd_multiplier == 0.5 and r1p.rules.crowd_long_threshold == 0.0005 and r1p.rules.crowd_short_threshold == -0.0003
    assert (r1p.sizing.vol_target_ann, r1p.sizing.vol_lookback_days, r1p.sizing.vol_min_days, r1p.sizing.vol_scale_min, r1p.sizing.vol_scale_max) == (
        0.18, 30, 20, 0.25, 1.0
    )
    assert (r1p.sizing.risk_per_trade, r1p.sizing.max_coin_weight, r1p.sizing.max_gross_leverage, r1p.sizing.min_alloc_weight) == (0.008, 0.25, 1.5, 0.05)
    r2p, r3p = cp.load_cta_params(loaded["p4s2_cta_r2_micro"]), cp.load_cta_params(loaded["p4s2_cta_r3_partial_tp"])
    assert r2p.rules.require_delta_confirm is True and r2p.rules.min_er_20 == 0.20 and r2p.rules.max_extension_atr == 3.5 and r2p.rules.crowd_multiplier == 0.0
    assert r3p.rules.partial_tp_r == 2.0 and r3p.rules.partial_tp_frac == 0.5 and r3p.rules.move_stop_to_be is True
    for name in STAGE2_CONFIGS:  # 成本档与 Stage 1 相同；三场消融的样本外窗口、币池、引擎与信号参数一致
        resolved = cp.load_cta_params(loaded[name])
        assert resolved.cost == r1p.cost and resolved.cost.stress_levels == (0.0005, 0.0008, 0.001, 0.0015)
        assert resolved.universe == r1p.universe and resolved.engine == r1p.engine and resolved.cost.fee_one_way == 0.0008
        if name != "p4_cta_ls_fguard_fulltrain":
            assert (resolved.oos_start, resolved.oos_end, resolved.panel_start, resolved.panel_end) == (
                dt.datetime(2023, 12, 1, tzinfo=UTC), dt.datetime(2026, 11, 30, 23, tzinfo=UTC), dt.datetime(2022, 11, 1, tzinfo=UTC),
                dt.datetime(2026, 11, 30, 23, tzinfo=UTC),
            )
            assert resolved.signals == r1p.signals and resolved.sizing == r1p.sizing
        assert "macro" not in loaded[name]  # 分支配置里不能有 macro 段
        text = (REPO_ROOT / "configs" / "cta" / f"{name}.yaml").read_text(encoding="utf-8").lower()
        assert "e:" + chr(92) not in text and "/users/" not in text and "://" not in text
        assert "api_key" not in text and "secret" not in text and "token=" not in text
    assert cp.config_line(r1p) == "4H · Top 10 · 多空 · 吊灯 4×ATR · 防拥挤开（×0.5） · 目标波动 0.18"
    assert cp.config_line(r2p) == "4H · Top 10 · 多空 · 吊灯 4×ATR · 防拥挤开（×0） · 目标波动 0.18"


@pytest.mark.slow
def test_stage2_summary_section_reports_what_was_enabled(world, tmp_path):
    panel, _, _ = world
    summaries = {}
    for name in ("p4s2_cta_r1_slow", "p4s2_cta_r3_partial_tp"):
        cfg = load_config(REPO_ROOT / "configs" / "cta" / f"{name}.yaml")
        cfg["run"]["output_dir"] = str(tmp_path / name / "outputs")
        cfg["run"]["reports_dir"] = str(tmp_path / name / "reports")
        summaries[name] = cp.run_phase4_cta(cfg, panel=panel, smoke=True, run_id=name, console=cp.make_console())
    r1, r3 = summaries["p4s2_cta_r1_slow"], summaries["p4s2_cta_r3_partial_tp"]
    # 两场的 ``stage2`` 结构相同：规则、波动率目标、乘数表、候选计数、分批止盈
    for summary, partial_tp in ((r1, None), (r3, 2.0)):
        stage2, out_dir = summary["stage2"], tmp_path / summary["run_name"] / "outputs" / summary["run_name"]
        assert set(stage2) == {"rules", "vol_target", "entry_multipliers", "entries", "partial_tp"} and stage2["entry_multipliers"] is None
        assert stage2["rules"]["partial_tp_r"] == partial_tp and stage2["rules"]["cooldown_bars"] == 6 and stage2["rules"]["crowd_multiplier"] == 0.5 * (partial_tp is None)
        vol = stage2["vol_target"]
        assert vol["n_decisions"] == 24 * 138 // 4 and vol["n_decisions_warmup"] == 20 * 6
        assert vol["n_decisions_scaled_down"] + vol["n_decisions_warmup"] <= vol["n_decisions"]
        assert 0.25 <= vol["min_scale"] <= 1.0 and vol["avg_scale"] == pytest.approx(1.0) if vol["n_decisions_scaled_down"] == 0 else vol["avg_scale"] < 1.0
        assert vol["n_entries"] == summary["trades"]["n_trades"] + summary["trades"]["n_open_end"]
        assert stage2["entries"]["n_candidates"] >= summary["trades"]["n_trades"]
        assert (stage2["partial_tp"] is None) if partial_tp is None else (set(stage2["partial_tp"]) == {"n_hit_closed", "n_hit_open", "share_closed"})
        # 汇总里的计数与落盘的 s_vol 历史逐项对得上
        assert sorted(path.name for path in out_dir.iterdir()) == sorted([*cp.REPORT_FILES, *cp.DETAIL_FILES, cp.VOL_HISTORY_FILE])
        history = pl.read_csv(out_dir / cp.VOL_HISTORY_FILE)
        assert history.columns == list(cta.VOL_HISTORY_SCHEMA) and history.height == vol["n_decisions"]
        assert int((history["scale"] < 1.0).sum()) == vol["n_decisions_scaled_down"]
        assert int((history["n_days"] < 20).sum()) == vol["n_decisions_warmup"] and 0.25 <= history["scale"].min() <= history["scale"].max() <= 1.0
        stored = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert stored["stage2"] == json.loads(json.dumps(cp._jsonable(stage2)))
        markdown = (out_dir / "summary.md").read_text(encoding="utf-8")
        for heading in ("## Stage 2 规则与诊断", "## 样本外表现", "## 阶段四验收门槛 Gate 3"):
            assert heading in markdown, heading
        assert "外部入场权重乘数 | 未提供" in markdown
    # 抬头与小节如实列出启用的规则
    markdown = (tmp_path / "p4s2_cta_r3_partial_tp" / "outputs" / "p4s2_cta_r3_partial_tp" / "summary.md").read_text(encoding="utf-8")
    assert "- Stage 2 已启用：目标波动 18%；止损后冷静期 6 根 4H 柱；主动买卖失衡确认；效率比下限 0.2；防追高 3.5；拥挤仓位直接跳过；+2R 分批止盈 50%" in markdown
    assert "分批止盈 | +2R 平 50% · 推保本" in markdown and "拥挤仓位乘数 crowd_multiplier | ×0（命中即跳过）" in markdown
    r1_markdown = (tmp_path / "p4s2_cta_r1_slow" / "outputs" / "p4s2_cta_r1_slow" / "summary.md").read_text(encoding="utf-8")
    assert "- Stage 2 已启用：目标波动 18%；止损后冷静期 6 根 4H 柱" in r1_markdown and "分批止盈 | 关" in r1_markdown
    assert cp.stage2_items(cp.load_cta_params(load_config(REPO_ROOT / "configs" / "cta" / "p4s2_cta_r3_partial_tp.yaml"))) == [
        "目标波动 18%", "止损后冷静期 6 根 4H 柱", "主动买卖失衡确认", "效率比下限 0.2", "防追高 3.5", "拥挤仓位直接跳过", "+2R 分批止盈 50%",
    ]
    assert cp.stage2_items(cp.load_cta_params(load_config(REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard.yaml"))) == []


@pytest.mark.parametrize("name", STAGE2_CONFIGS[:3])
@pytest.mark.slow
def test_stage2_configs_smoke_end_to_end(world, tmp_path, name: str):
    """R1 / R2 / R3 的冒烟全链路：每一场都产生汇总与 s_vol 历史，汇总的键比 Stage 1 只多一个 ``stage2``。"""
    panel, _, _ = world
    cfg = load_config(REPO_ROOT / "configs" / "cta" / f"{name}.yaml")
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    cfg["run"]["reports_dir"] = str(tmp_path / "reports")
    summary = cp.run_phase4_cta(cfg, panel=panel, smoke=True, run_id=name, console=cp.make_console())
    assert summary["smoke"] is True and set(summary) == set(SUMMARY_KEYS) | {"created_at", "stage2", "elapsed_sec", "output_dir"}
    vol = summary["stage2"]["vol_target"]
    assert vol["n_decisions"] == 24 * 138 // 4 and vol["n_decisions_warmup"] == 20 * 6
    assert vol["n_decisions_scaled_down"] <= vol["n_decisions"] - vol["n_decisions_warmup"]
    assert summary["metrics"]["n_days"] == 138 and summary["window"]["n_months"] == 5
    assert (tmp_path / "outputs" / name / cp.VOL_HISTORY_FILE).exists() and not (tmp_path / "reports").exists()
    partial = summary["stage2"]["partial_tp"]
    if name == "p4s2_cta_r3_partial_tp":
        assert set(partial) == {"n_hit_closed", "n_hit_open", "share_closed"} and partial["n_hit_closed"] >= 0
    else:
        assert partial is None


@pytest.mark.slow
def test_stage1_config_keeps_the_plain_summary_shape(world, tmp_path):
    """Stage 1 配置（没有任何 Stage 2 规则）：汇总没有 ``stage2`` 键，报告没有 Stage 2 小节，也不写 s_vol 历史。"""
    panel, _, _ = world
    cfg = load_config(REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard.yaml")
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    summary = cp.run_phase4_cta(cfg, panel=panel, smoke=True, run_id="plain", console=cp.make_console())
    assert "stage2" not in summary  # 键集与 Stage 1 相同
    assert not (tmp_path / "outputs" / "plain" / cp.VOL_HISTORY_FILE).exists()
    markdown = (tmp_path / "outputs" / "plain" / "summary.md").read_text(encoding="utf-8")
    assert "## Stage 2 规则与诊断" not in markdown and "Stage 2 已启用" not in markdown


@pytest.mark.slow
def test_pipeline_applies_entry_multipliers_and_reports_them(world, tmp_path):
    """编排层：按 (symbol, signal_time, side) 给乘数回放——只开乘数 > 0 且查得到的信号，汇总里报告乘数表的使用情况。"""
    panel, _, _ = world
    cfg = load_config(REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard.yaml")
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    start = panel["timestamp"].min() + dt.timedelta(days=62)  # 冒烟窗口 = 面板第 62 天起
    _, _, base = engine_world(panel, start, panel["timestamp"].max(), rules=cta.RuleParams(funding_crowd_guard=True))
    trades = base.trades
    frame = trades.select("symbol", "signal_time", "side").with_columns(
        pl.when(pl.int_range(pl.len()) % 3 == 0).then(0.0).when(pl.int_range(pl.len()) % 3 == 1).then(0.5).otherwise(1.0).alias("meta_mult")
    )
    path = tmp_path / "meta_multipliers.parquet"
    frame.write_parquet(path)
    summary = cp.run_phase4_cta(cfg, panel=panel, smoke=True, run_id="replay", console=cp.make_console(), entry_multipliers=path)
    stage2 = summary["stage2"]
    assert stage2["vol_target"] is None and stage2["rules"]["cooldown_bars"] == 0  # 只提供了乘数：其余 Stage 2 规则都是关的
    values = frame["meta_mult"]
    assert stage2["entry_multipliers"] == {
        "n_rows": trades.height, "n_zero": int((values == 0.0).sum()), "n_partial": int(((values > 0.0) & (values < 1.0)).sum()),
        "n_full": int((values == 1.0).sum()), "mean_positive": pytest.approx(values.filter(values > 0.0).mean()),
    }
    assert stage2["entries"]["n_blocked_zero_multiplier"] > 0
    replayed = pl.read_csv(tmp_path / "outputs" / "replay" / "trades.csv", try_parse_dates=True)
    allowed = {(symbol, ts, side) for symbol, ts, side, mult in frame.iter_rows() if mult > 0}
    assert 0 < replayed.height <= len(allowed) < trades.height  # 被乘数过滤掉了
    assert {(row["symbol"], row["signal_time"], row["side"]) for row in replayed.iter_rows(named=True)} <= allowed


@pytest.mark.slow
def test_no_reports_writes_outputs_only(tmp_path):
    """``--no-reports``：明细照常写进 outputs/，但不写 reports/（仅用于导出 AI 训练候选池）。"""
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * 200, seed=7)
    for (year, month), part in panel.with_columns(year=pl.col("timestamp").dt.year(), month=pl.col("timestamp").dt.month()).partition_by(
        ["year", "month"], as_dict=True
    ).items():
        folder = tmp_path / "panel" / f"year={year}" / f"month={int(month):02d}"
        folder.mkdir(parents=True)
        part.drop("year", "month").write_parquet(folder / "data.parquet")
    cfg = load_config(REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard_fulltrain.yaml")
    cfg["data"]["panel_dir"] = str(tmp_path / "panel")
    cfg["data"]["oos_start"] = "2024-03-03"
    cfg["data"]["oos_end"] = "2024-07-18 23:00:00"
    cfg["run"]["output_dir"] = str(tmp_path / "outputs")
    cfg["run"]["reports_dir"] = str(tmp_path / "reports")
    config_path = tmp_path / "fulltrain.yaml"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert cta_cli(["--config", str(config_path), "--run-id", "pool", "--no-reports"]) == 0
    out_dir = tmp_path / "outputs" / "pool"
    assert sorted(path.name for path in out_dir.iterdir()) == sorted([*cp.REPORT_FILES, *cp.DETAIL_FILES])
    assert pl.read_csv(out_dir / "trades.csv").columns == list(cta.TRADE_SCHEMA)
    assert not (tmp_path / "reports").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "report_dir" not in summary and "stage2" not in summary and summary["window"]["oos_start"].startswith("2024-03-03")
    # 不带 --no-reports 的同一条命令会把汇总写进 reports/
    assert cta_cli(["--config", str(config_path), "--run-id", "pool2"]) == 0
    assert (tmp_path / "reports" / "pool2" / "summary.md").exists()
