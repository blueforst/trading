"""阶段 31A Track 2 专项测试：统一引擎账务恒等式 ≤ 1e-13、5 档成本 + 1H 触价回退 Maker、缺线 24H 强平、
8 个策略各自篡改未来行情零变化、N2 资金费结算时序防泄漏边界、6 相位（N2 其余相位 not_applicable）、
落盘 8 场 summary + trigger.json 结构复算与 GFM 表。

全部策略 / 引擎行为测试在合成面板（``_synthetic_dense``）上完成，不读真实面板；落盘校验只读
``reports/alpha_lab/phase31a_pillars``（已入库报告）。
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from src.alpha_lab import attribution as at
from src.alpha_lab import pillars_engine as pe
from src.alpha_lab import pillars_strategies as ps

ROOT = Path(__file__).resolve().parents[1]
PILLARS = ROOT / "reports" / "alpha_lab" / "phase31a_pillars"
UTC = dt.timezone.utc


# ======================================================================================
# 合成面板（200 天 × 12 合约：BTC / ETH + 10 个山寨，含月度池与市场级序列）
# ======================================================================================
def _synthetic_dense(days: int = 200, n_symbols: int = 12, seed: int = 17) -> at.DenseData:
    rng = np.random.default_rng(seed)
    hours = days * 24
    start = dt.datetime(2021, 3, 1, tzinfo=UTC)
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", *[f"C{i}/USDT:USDT" for i in range(n_symbols - 2)]]
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.012, (n_symbols, hours)), axis=1))
    open_ = close * np.exp(rng.normal(0, 0.002, (n_symbols, hours)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, (n_symbols, hours))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, (n_symbols, hours))))
    qv = np.exp(rng.normal(15, 0.5, (n_symbols, hours)))
    tb = qv * rng.uniform(0.3, 0.7, (n_symbols, hours))
    fund = np.zeros((n_symbols, hours))
    for k in range(hours):
        if (start + dt.timedelta(hours=k)).hour in (0, 8, 16):
            fund[:, k] = rng.normal(0, 0.0009, n_symbols)
    valid = np.ones((n_symbols, hours), dtype=bool)
    return at.DenseData(
        symbols=tuple(symbols), start=start, open=open_, high=high, low=low, close=close, quote_volume=qv,
        taker_buy_quote_volume=tb, funding_rate=fund, valid=valid,
    )


def _toy_pools(dense: at.DenseData) -> at.MonthlyPools:
    """一个覆盖全部窗口的月度池（含 Rank 1–20 的 ADV 名次）；仅测试用。"""
    syms = list(dense.symbols)
    ranks = {s: k + 1 for k, s in enumerate(syms)}
    stamps = [dt.datetime(2021, 3, 1, tzinfo=UTC), dt.datetime(2021, 4, 1, tzinfo=UTC), dt.datetime(2021, 5, 1, tzinfo=UTC),
              dt.datetime(2021, 6, 1, tzinfo=UTC), dt.datetime(2021, 7, 1, tzinfo=UTC), dt.datetime(2021, 8, 1, tzinfo=UTC),
              dt.datetime(2021, 9, 1, tzinfo=UTC)]
    return at.MonthlyPools(pools={s: syms for s in stamps}, ranks={s: dict(ranks) for s in stamps}, frame=None)  # type: ignore[arg-type]


def _toy_market(dense: at.DenseData, seed: int = 5) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ivrv = np.full(dense.n_hours, np.nan)
    spread = np.full(dense.n_hours, np.nan)
    ivrv[100:] = rng.normal(0.10, 0.25, dense.n_hours - 100)
    spread[100:] = rng.normal(0.0, 0.10, dense.n_hours - 100)
    return {"btc_iv_rv_spread": ivrv, "eth_btc_dvol_spread": spread}


def _all_configs() -> list[dict[str, Any]]:
    import yaml

    out = []
    for path in sorted((ROOT / "configs" / "alpha_lab").glob("p31a_*.yaml")):
        out.append(yaml.safe_load(path.read_text(encoding="utf-8")))
    return out


CONFIGS = _all_configs()
assert len(CONFIGS) == 8


# ======================================================================================
# 1. 统一引擎：恒等式、逐小时事件顺序、平均成本法、缺线强平、触价 Maker
# ======================================================================================
class _Constant:
    """一个最小策略：每小时都给一组固定目标权重（用于引擎行为测试）。"""

    run_id = "test_const"
    family = "test"
    phases = pe.PHASES
    phase = 0

    def __init__(self, weights: dict[str, float], *, hourly: bool = True) -> None:
        self.weights = weights
        self.hourly = hourly

    def reset(self) -> None: ...
    def is_decision(self, now: dt.datetime, phase: int) -> bool:
        return True if self.hourly else now.hour == phase

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        return dict(self.weights)


def test_bookkeeping_identity_and_average_cost():
    dense = _synthetic_dense(days=6, n_symbols=4)
    w = {dense.symbols[0]: 0.5, dense.symbols[1]: -0.4, dense.symbols[2]: 0.3}
    strat = _Constant(w)
    for tag, cost in pe.cost_levels().items():
        res = pe.run_backtest(dense, strat, cost, start=dense.start, end=dense.start + dt.timedelta(hours=dense.n_hours - 1), phase=0)
        assert res.identity_error <= pe.IDENTITY_TOL, (tag, res.identity_error)
        assert res.equity[-1] == pytest.approx(1.0 + res.pnl["net"], abs=1e-12)
        assert res.counts["n_fills"] > 0
        # 期末净仓 = 目标权重 × 决策权益 → 目标杠杆 ≤ Σ|w| + 尾差
        assert res.max_target_leverage == pytest.approx(sum(abs(v) for v in w.values()), abs=1e-9)


def test_average_cost_fill_semantics():
    """同向加仓加权、减仓只了结减仓部分、反手全了结再以成交价重建。"""
    pos = pe._Pos()
    assert pe._apply_fill(pos, 100.0, 1.0) == 0.0
    assert pos.avg_cost == 100.0
    assert pe._apply_fill(pos, 110.0, 2.0) == 0.0
    assert pos.avg_cost == pytest.approx(105.0)
    realized = pe._apply_fill(pos, 120.0, 1.5)
    assert realized == pytest.approx((120.0 - 105.0) * 0.5)
    assert pos.avg_cost == pytest.approx(105.0)
    realized = pe._apply_fill(pos, 90.0, -1.0)
    assert realized == pytest.approx((90.0 - 105.0) * 1.5)
    assert pos.avg_cost == 90.0 and pos.qty == -1.0
    assert pe._apply_fill(pos, 95.0, 0.0) == pytest.approx((95.0 - 90.0) * -1.0)


def test_stale_24h_force_close_uses_last_valid_close_and_taker_fee():
    dense = _synthetic_dense(days=4, n_symbols=3)
    # 让 symbol 0 从第 30 小时起连续缺线 30 小时
    for arr in (dense.open, dense.high, dense.low, dense.close, dense.quote_volume, dense.taker_buy_quote_volume, dense.funding_rate):
        arr[0, 30:60] = np.nan
    dense.valid[0, 30:60] = False
    strat = _Constant({dense.symbols[0]: 0.5})
    res = pe.run_backtest(dense, strat, pe.cost_levels()[pe.BASE_TAG], start=dense.start, end=dense.start + dt.timedelta(hours=dense.n_hours - 1))
    assert res.counts["n_stale_closes"] == 1
    fill = res.fills.filter(pl.col("kind") == "stale_close")
    assert fill.height == 1
    row = fill.row(0, named=True)
    assert row["priced_by"] == "last_close"
    assert row["fee_rate"] == pytest.approx(pe.TAKER_TIERS[1])  # 基准 Taker
    assert row["price"] == pytest.approx(float(dense.close[0, 29]))  # 最后有效 close
    assert res.identity_error <= pe.IDENTITY_TOL


def test_fill_is_deferred_while_symbol_has_no_bar():
    dense = _synthetic_dense(days=3, n_symbols=3)
    for arr in (dense.open, dense.high, dense.low, dense.close, dense.quote_volume, dense.taker_buy_quote_volume, dense.funding_rate):
        arr[1, 0:5] = np.nan
    dense.valid[1, 0:5] = False
    strat = _Constant({dense.symbols[1]: -0.3})
    res = pe.run_backtest(dense, strat, pe.cost_levels()[pe.BASE_TAG], start=dense.start, end=dense.start + dt.timedelta(hours=23))
    assert res.counts["n_deferred"] >= 5
    first = res.fills.row(0, named=True)
    assert first["time"] == dense.start + dt.timedelta(hours=5)  # 顺延到第一根有效 K 线的开盘
    assert first["price"] == pytest.approx(float(dense.open[1, 5]))


def test_touch_fallback_maker_terms():
    dense = _synthetic_dense(days=2, n_symbols=2)
    # 手工布置第 0 根 K 线：买入 low < open 触价；卖出 high > open 触价；否则回退 close
    dense.open[0, 0], dense.low[0, 0], dense.high[0, 0], dense.close[0, 0] = 100.0, 99.0, 101.0, 100.5
    dense.open[1, 0], dense.low[1, 0], dense.high[1, 0], dense.close[1, 0] = 100.0, 100.0, 101.0, 100.6  # 买入未严格击穿 low < open → 回退
    strat = _Constant({dense.symbols[0]: 0.5, dense.symbols[1]: -0.5}, hourly=False)
    maker = pe.cost_levels()[pe.MAKER]
    taker = pe.cost_levels()[pe.BASE_TAG]
    res_m = pe.run_backtest(dense, strat, maker, start=dense.start, end=dense.start + dt.timedelta(hours=1), phase=0)
    res_t = pe.run_backtest(dense, strat, taker, start=dense.start, end=dense.start + dt.timedelta(hours=1), phase=0)
    f0 = res_m.fills.filter(pl.col("symbol") == dense.symbols[0]).row(0, named=True)
    f1 = res_m.fills.filter(pl.col("symbol") == dense.symbols[1]).row(0, named=True)
    assert f0["priced_by"] == "open" and f0["fee_rate"] == pytest.approx(pe.MAKER_TOUCH_ONE_WAY) and f0["price"] == 100.0
    assert f1["priced_by"] == "open" and f1["fee_rate"] == pytest.approx(pe.MAKER_TOUCH_ONE_WAY) and f1["price"] == 100.0
    # 四档 Taker 不受触价模型影响
    t0 = res_t.fills.filter(pl.col("symbol") == dense.symbols[0]).row(0, named=True)
    assert t0["priced_by"] == "open" and t0["fee_rate"] == pytest.approx(pe.TAKER_TIERS[1])
    # 制造一个未触价回退：symbol 1 卖出（high > open 要求严格大于）→ 设 high == open
    dense.high[1, 0] = 100.0
    res_m2 = pe.run_backtest(dense, strat, maker, start=dense.start, end=dense.start + dt.timedelta(hours=1), phase=0)
    f1b = res_m2.fills.filter(pl.col("symbol") == dense.symbols[1]).row(0, named=True)
    assert f1b["priced_by"] == "close" and f1b["fee_rate"] == pytest.approx(pe.MAKER_FALLBACK_TAKER) and f1b["price"] == 100.6
    assert res_m2.counts["n_taker_fallback"] == 1 and res_m2.counts["n_maker_fills"] == 1
    assert res_m.identity_error <= pe.IDENTITY_TOL and res_m2.identity_error <= pe.IDENTITY_TOL


def test_portfolio_vol_scale_uses_closed_daily_returns():
    assert pe.portfolio_vol_scale([1.0] * 10, 0.10) == 1.0  # 不足 15 天 → 1.0
    eq = [1.0 * (1.01 ** k) for k in range(16)]
    assert pe.portfolio_vol_scale(eq, 0.10) == 1.0  # 零波动 → 1.0
    # 日收益 ±1% 交替 → 年化波动 ≈ 19.3% → 0.10 / 0.193 ≈ 0.52（在 [0.25, 1.0] 内）
    eq = 1.0 + np.array([0.01 * (-1) ** k for k in range(16)])
    expected = min(1.0, max(0.25, 0.10 / (np.std(np.diff(np.concatenate(([1.0], eq))) / np.concatenate(([1.0], eq[:-1])), ddof=1) * math.sqrt(365.0))))
    assert pe.portfolio_vol_scale(eq, 0.10) == pytest.approx(expected)
    # 大波动（日 ±10%）→ raw < 0.25 → 截断到 0.25
    eq = 1.0 + np.array([0.10 * (-1) ** k for k in range(16)])
    assert pe.portfolio_vol_scale(eq, 0.10) == pytest.approx(0.25)


def test_segment_rebases_at_segment_start():
    dates = ["2021-03-01", "2021-03-02", "2021-03-03", "2021-03-04"]
    daily = np.array([1.01, 1.02, 1.05, 1.07])
    seg = pe.segment(dates, daily, dt.date(2021, 3, 3), dt.date(2021, 3, 4))
    assert seg["n_days"] == 2
    assert seg["total_return"] == pytest.approx(1.07 / 1.02 - 1.0)


# ======================================================================================
# 2. 8 个策略：篡改未来行情零变化
# ======================================================================================
def _tampered(dense: at.DenseData, cutoff: int, market: dict[str, np.ndarray], premium: np.ndarray, seed: int = 99):
    rng = np.random.default_rng(seed)
    d2 = at.DenseData(
        symbols=dense.symbols, start=dense.start, open=dense.open.copy(), high=dense.high.copy(), low=dense.low.copy(),
        close=dense.close.copy(), quote_volume=dense.quote_volume.copy(), taker_buy_quote_volume=dense.taker_buy_quote_volume.copy(),
        funding_rate=dense.funding_rate.copy(), valid=dense.valid.copy(),
    )
    for name in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate"):
        arr = getattr(d2, name)
        arr[:, cutoff:] *= rng.uniform(0.1, 10.0, (arr.shape[0], 1))
    m2 = {k: v.copy() for k, v in market.items()}
    for k in m2:
        m2[k][cutoff:] = rng.normal(0, 50, dense.n_hours - cutoff)
    p2 = premium.copy()
    p2[:, cutoff:] = rng.normal(0, 1, p2[:, cutoff:].shape)
    return d2, m2, p2


class _Recorder(pe.StrategyBase):
    def __init__(self, inner: pe.StrategyBase) -> None:
        self.inner = inner
        self.run_id = inner.run_id
        self.family = inner.family
        self.phases = inner.phases
        self.phase = inner.phase
        self.calls: list[tuple[int, dict[str, float]]] = []

    def reset(self) -> None:
        self.inner.reset()
        self.calls = []

    def is_decision(self, now: dt.datetime, phase: int) -> bool:
        return self.inner.is_decision(now, phase)

    def decide(self, ctx: pe.DecisionContext) -> dict[str, float]:
        out = self.inner.decide(ctx)
        self.calls.append((ctx.hour_idx, dict(out)))
        return out


@pytest.mark.parametrize("cfg", CONFIGS, ids=[c["run_id"] for c in CONFIGS])
def test_every_strategy_is_unchanged_when_future_is_tampered(cfg):
    """篡改 ≥ cutoff 之后的所有行情：cutoff 之前的每一次决策目标与回放权益逐位不变（8 个候选各自成立）。"""
    dense = _synthetic_dense(days=420, n_symbols=12, seed=31)
    pools = _toy_pools(dense)
    market = _toy_market(dense)
    rng = np.random.default_rng(7)
    premium = rng.normal(0, 0.001, (dense.n_symbols, dense.n_hours))
    cutoff = 300 * 24
    s1 = _Recorder(ps.build_strategy(cfg, dense, pools, market=market, premium=premium))
    d2, m2, p2 = _tampered(dense, cutoff, market, premium)
    s2 = _Recorder(ps.build_strategy(cfg, d2, pools, market=m2, premium=p2))
    end = dense.start + dt.timedelta(hours=cutoff - 1)
    r1 = pe.run_backtest(dense, s1, pe.cost_levels()[pe.BASE_TAG], start=dense.start, end=end, phase=0)
    r2 = pe.run_backtest(d2, s2, pe.cost_levels()[pe.BASE_TAG], start=dense.start, end=end, phase=0)
    assert [h for h, _ in s1.calls] == [h for h, _ in s2.calls]
    assert len(s1.calls) > 0
    for (h1, t1), (h2, t2) in zip(s1.calls, s2.calls, strict=True):
        assert h1 == h2
        assert t1.keys() == t2.keys(), (cfg["run_id"], h1)
        for k in t1:
            assert t1[k] == t2[k], f"{cfg['run_id']} 在小时 {h1} 的 {k} 目标权重被未来行情篡改改变了：{t1[k]} != {t2[k]}"
    assert np.array_equal(r1.equity, r2.equity)
    assert r1.identity_error <= pe.IDENTITY_TOL and r2.identity_error <= pe.IDENTITY_TOL


# ======================================================================================
# 3. N2 资金费结算时序防泄漏（K31A-16、post_rev 的 T_settle + 1h 读取边界）
# ======================================================================================
def _n2_dense(days: int = 30, n_symbols: int = 8, seed: int = 41) -> at.DenseData:
    """资金费只在 0 / 8 / 16 时有值，极端合约固定为 C0（正）/ C1（负），便于精确断言。"""
    rng = np.random.default_rng(seed)
    hours = days * 24
    start = dt.datetime(2021, 3, 1, tzinfo=UTC)
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", *[f"C{i}/USDT:USDT" for i in range(n_symbols - 2)]]
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_symbols, hours)), axis=1))
    open_ = close * np.exp(rng.normal(0, 0.001, (n_symbols, hours)))
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    qv = np.full((n_symbols, hours), 1e6)
    tb = qv * 0.5
    fund = np.zeros((n_symbols, hours))
    for k in range(0, hours, 8):
        fund[2, k] = 0.0012  # C0 极端正
        fund[3, k] = -0.0012  # C1 极端负
    valid = np.ones((n_symbols, hours), dtype=bool)
    return at.DenseData(symbols=tuple(symbols), start=start, open=open_, high=high, low=low, close=close, quote_volume=qv,
                        taker_buy_quote_volume=tb, funding_rate=fund, valid=valid)


def _n2_config(variant: str) -> dict[str, Any]:
    for c in CONFIGS:
        if c["run_id"] == f"p31a_n2_settle_{variant}":
            return c
    raise AssertionError(variant)


def test_n2_post_rev_reads_settlement_rate_only_at_T_plus_1h():
    dense = _n2_dense(days=10)
    pools = _toy_pools(dense)
    cfg = _n2_config("post_rev")
    strat = ps.build_strategy(cfg, dense, pools)
    s = _Recorder(strat)
    # 从第 4 天开始回放（前 24 小时用于波动率预热）：第一个 T_settle 是 72（0 点），T+1h = 73
    start = dense.start + dt.timedelta(hours=72)
    pe.run_backtest(dense, s, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=47), phase=0)
    by_hour = dict(s.calls)
    assert 73 in by_hour
    assert by_hour[73].get("C0/USDT:USDT", 0.0) > 0.0
    assert by_hour[73].get("C1/USDT:USDT", 0.0) < 0.0
    # 篡改 ≥ T_settle + 1h（= 小时 81）的全部资金费与行情：小时 73 的决策不变
    for cutoff in (81, 89):
        d2 = _n2_dense(days=10)
        d2.funding_rate[:, cutoff:] = 0.0
        s2 = _Recorder(ps.build_strategy(cfg, d2, pools))
        pe.run_backtest(d2, s2, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=cutoff - 1 - 72), phase=0)
        assert dict(s2.calls)[73] == by_hour[73]


def test_n2_pre_drift_never_reads_settlement_rate_at_or_after_T_settle():
    dense = _n2_dense(days=10)
    pools = _toy_pools(dense)
    cfg = _n2_config("pre_drift")
    start = dense.start + dt.timedelta(hours=72)  # 预热 3 天后从 72 开始回放
    strat = ps.build_strategy(cfg, dense, pools)
    s = _Recorder(strat)
    pe.run_backtest(dense, s, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=47), phase=0)
    by_hour = dict(s.calls)
    # T−4h 的决策点：76（T=80）、84（T=88）等；T 是 8/16/24 整点，T−4 是 4/12/20/28 模 8 的整点
    assert 76 in by_hour and 84 in by_hour
    # 篡改 ≥ T_settle（小时 80）的所有费率 → 小时 76 的决策（只读 T−24 / T−16 / T−8 = 56 / 64 / 72）不变
    d2 = _n2_dense(days=10)
    for k in range(0, 240, 8):
        if k >= 80:
            d2.funding_rate[:, k] *= -3.0
    s2 = _Recorder(ps.build_strategy(cfg, d2, pools))
    pe.run_backtest(d2, s2, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=7), phase=0)
    assert dict(s2.calls)[76] == by_hour[76]
    # [T−4h, T+8h) 的全部费率改成 0.0099（T=88）：T−4h=84 的决策不能用这些 → 与未篡改一致
    base_d = _n2_dense(days=10)
    tam_d = _n2_dense(days=10)
    tam_d.funding_rate[:, 84:96] = 0.0099
    bb = _Recorder(ps.build_strategy(cfg, base_d, pools))
    tt = _Recorder(ps.build_strategy(cfg, tam_d, pools))
    pe.run_backtest(base_d, bb, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=84 - 72 - 1), phase=0)
    pe.run_backtest(tam_d, tt, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=84 - 72 - 1), phase=0)
    assert dict(tt.calls).get(84) == dict(bb.calls).get(84)


def test_n2_pre_drift_requires_premium_sign_confirmation():
    dense = _n2_dense(days=10)
    pools = _toy_pools(dense)
    cfg = _n2_config("pre_drift")
    prem = np.full((dense.n_symbols, dense.n_hours), -0.01)  # 溢价为负 → f_prev 为正的 C0 被过滤，负的 C1（与负溢价同号）做多
    start = dense.start + dt.timedelta(hours=72)
    strat = ps.build_strategy(cfg, dense, pools, premium=prem)
    s = _Recorder(strat)
    pe.run_backtest(dense, s, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=47), phase=0)
    d84 = dict(s.calls).get(84, {})
    assert d84, "pre_drift 应在小时 84（T=88）建仓"
    assert d84.get("C0/USDT:USDT", 0.0) <= 0.0  # 正费率与负溢价不同号 → 过滤
    assert d84.get("C1/USDT:USDT", 0.0) > 0.0  # 负费率与负溢价同号 → 做多
    # 溢价为正时反过来：C0 做空、C1 被过滤
    prem_pos = np.full((dense.n_symbols, dense.n_hours), 0.01)
    s3 = _Recorder(ps.build_strategy(cfg, dense, pools, premium=prem_pos))
    pe.run_backtest(dense, s3, pe.cost_levels()[pe.BASE_TAG], start=start, end=start + dt.timedelta(hours=47), phase=0)
    d84p = dict(s3.calls).get(84, {})
    assert d84p.get("C0/USDT:USDT", 0.0) < 0.0 and d84p.get("C1/USDT:USDT", 0.0) >= 0.0


# ======================================================================================
# 4. 6 相位（K31A-14）
# ======================================================================================
def test_phase_semantics_for_family_clock():
    """N2 只有相位 0；N1 六个相位都合法（4H 边界相同）；日频 N3 / N4 六个相位都重放。"""
    cfg_by_id = {c["run_id"]: c for c in CONFIGS}
    assert cfg_by_id["p31a_n2_settle_post_rev"]["family"] == "N2_funding_settlement"
    # 构造小面板跑 run_strategy 的相位表
    dense = _synthetic_dense(days=200, n_symbols=12, seed=13)
    pools = _toy_pools(dense)
    market = _toy_market(dense)
    rng = np.random.default_rng(9)
    premium = rng.normal(0, 0.001, (dense.n_symbols, dense.n_hours))
    for rid, expected_none in (("p31a_n2_settle_post_rev", True), ("p31a_n2_settle_pre_drift", True), ("p31a_n1_leadlag_catchup", False),
                               ("p31a_n3_vol_squeeze_bo", False), ("p31a_n4_btc_alt_mom", False)):
        strat = ps.build_strategy(cfg_by_id[rid], dense, pools, market=market, premium=premium)
        pack = pe.run_strategy(dense, strat, start=dense.start, end=dense.start + dt.timedelta(hours=199 * 24), phases=pe.PHASES)
        assert set(pack["phases"]) == {str(p) for p in pe.PHASES}
        for p in pe.PHASES:
            ev = pack["phases"][str(p)]
            if expected_none and p != 0:
                assert ev is None, (rid, p)
            else:
                assert ev is not None and ev["identity_error"] <= pe.IDENTITY_TOL, (rid, p)
        assert pack["identity_error_max"] <= pe.IDENTITY_TOL


# ======================================================================================
# 5. 落盘 8 场 summary + trigger（已入库报告）结构复算
# ======================================================================================
def _load_landed() -> dict[str, dict[str, Any]]:
    folder = PILLARS
    if not folder.is_dir():
        pytest.skip("reports/alpha_lab/phase31a_pillars 还没有生成")
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "runs").glob("*/summary.json"))}


def test_landed_eight_runs_and_trigger_are_consistent():
    runs = _load_landed()
    assert sorted(runs) == sorted(c["run_id"] for c in CONFIGS)
    trigger = json.loads((PILLARS / "trigger.json").read_text(encoding="utf-8"))
    assert trigger["meta"]["gate"] == "K_NEW_PILLAR31A"
    assert trigger["meta"]["n_days"] == 1918
    assert set(trigger["runs"]) == set(runs)
    thresholds = trigger["thresholds"]
    assert thresholds["sharpe_5y_08_ge"] == 0.85 and thresholds["max_turnover"] == 60.0 and thresholds["max_identity_err"] == 1e-13
    for rid, s in runs.items():
        assert s["meta"]["run_id"] == rid
        assert len(s["daily_dates"]) == 1918 and s["daily_dates"][0] == "2021-03-01" and s["daily_dates"][-1] == "2026-05-31"
        base = s["levels"][pe.BASE_TAG]
        for tag in pe.LEVEL_TAGS:
            assert tag in s["levels"]
            assert s["levels"][tag]["identity_error"] <= pe.IDENTITY_TOL
        assert s["identity_error_max"] <= pe.IDENTITY_TOL
        assert base["metrics"]["n_days"] == 1918
        assert s["correlations"]["qv3"]["median_abs"] <= 1.0 and s["correlations"]["regime_d"]["median_abs"] <= 1.0
        # 11 项检查逐项复算
        block = trigger["runs"][rid]
        c = block["checks"]
        assert len(c) == 11
        assert c["sharpe_5y_08_ge"]["value"] == pytest.approx(base["metrics"]["sharpe"])
        assert c["sharpe_5y_15_ge"]["value"] == pytest.approx(s["levels"][pe.STRESS_TAG]["metrics"]["sharpe"])
        assert c["sharpe_5y_touch_maker_ge"]["value"] == pytest.approx(s["levels"][pe.MAKER]["metrics"]["sharpe"])
        assert c["sharpe_early_08_ge"]["value"] == pytest.approx(base["segments"]["early_era"]["sharpe"])
        assert c["sharpe_recent_08_ge"]["value"] == pytest.approx(base["segments"]["recent_era"]["sharpe"])
        assert c["max_drawdown_le"]["threshold"] == pytest.approx(-0.18)
        assert c["max_turnover"]["value"] == pytest.approx(base["turnover"]["annual_one_way_turnover"])
        assert c["max_abs_rho_qv3"]["value"] == pytest.approx(s["correlations"]["qv3"]["median_abs"])
        assert c["max_abs_rho_regime_d"]["value"] == pytest.approx(s["correlations"]["regime_d"]["median_abs"])
        assert c["max_abs_rho_t3_5y"]["value"] == pytest.approx(s["correlations"]["t3_5y"]["abs"])
        assert c["max_identity_err"]["value"] == pytest.approx(s["identity_error_max"])
        n_passed = sum(1 for item in c.values() if item["passed"])
        assert block["n_passed"] == n_passed and block["passed"] == (n_passed == 11)
    passed = [rid for rid, b in trigger["runs"].items() if b["passed"]]
    assert trigger["passed_ids"] == passed
    if passed:
        assert trigger["new_pillar_best"] == max(passed, key=lambda r: (trigger["runs"][r]["sharpe_5y_08"], -list(trigger["runs"]).index(r)))
    else:
        assert trigger["new_pillar_best"] is None


def test_landed_reports_are_gfm_clean_and_sealed():
    from test_phase5_carry import assert_gfm_tables

    files = sorted((ROOT / "reports" / "alpha_lab").rglob("*.md"))
    assert len(files) >= 11  # 8 场 summary + trigger + Track 1 两份
    for path in files:
        assert_gfm_tables(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "reports" / "alpha_lab").rglob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert "2026-06-01T00:00:00" not in text.replace('"sealed_from": "2026-06-01T00:00:00+00:00"', ""), path
        dates = [d for d in text.split('"') if len(d) >= 10 and d[:4].isdigit() and d[4] == "-" and d[7] == "-"]
        late = [d for d in dates if d[:10] > "2026-05-31" and d[:10] != "2026-06-01"]
        assert late == [], (path, late[:5])


def test_landed_rm_lowest_dates_are_not_beyond_dev_window():
    for _rid, s in _load_landed().items():
        assert max(s["daily_dates"]) <= "2026-05-31"
        assert all(d <= "2026-05-31" for d in s["extra"].get("daily_dates", []))
