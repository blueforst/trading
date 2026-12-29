"""训练提速回归。仅使用合成面板和临时内存状态。"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import numpy as np
import polars as pl
import pytest

from scripts.benchmark_fast_fit import capture_fit, fingerprint, parameters
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import pipeline as ai
from src.indep_ai.universe import DensePanel


def _scenario(phase, size=48):
    rng = np.random.default_rng(202401 + phase)
    shape = size, 24 * 20
    symbols = tuple(f"S{j:03}USDT" for j in range(size))
    close = 100 * np.exp(rng.normal(0, 0.003, shape).cumsum(axis=1))
    op = np.column_stack([np.full(size, 100.0), close[:, :-1]])
    valid = rng.random(shape) > 0.025
    valid[0, :7] = False  # 未成交的开仓跨块顺延
    valid[0, 7] = True
    valid[1, :33] = False  # 初始持仓缺线强平
    valid[22, 175:290] = False  # 换月入池
    valid[-1, :] = False  # 始终空仓且没有任何有效价
    qv = np.where(valid, 2e6, np.nan)
    rate = np.where(valid & (np.arange(shape[1]) % 8 == 0), rng.normal(0, 0.00016, shape), np.nan)
    initial = datetime(2024, 1, 20, tzinfo=timezone.utc)
    dense = DensePanel(
        symbols, initial, np.where(valid, op, np.nan), np.where(valid, np.maximum(op, close), np.nan),
        np.where(valid, np.minimum(op, close), np.nan), np.where(valid, close, np.nan),
        qv, qv * 0.5, rate, valid,
    )
    pools = {initial.replace(day=1): list(symbols[:20]), initial.replace(month=2, day=1): list(symbols[10:30])}
    hours = np.repeat(np.arange(phase, dense.n_hours, 24), 30)
    preds = bt.Predictions(hours, np.tile(np.arange(30), 20), rng.normal(0, 0.007, hours.size), rng.uniform(0.005, 0.4, hours.size))
    p = parameters("p30_mlp_film_ctx", "cpu")
    rules = dataclasses.replace(p.rules, execution_watch=False)
    positions = {j: bt._Pos(last_price=100.0, stale=3) for j in range(size)}
    positions[0] = bt._Pos(last_price=100.0, w_cur=0.05)
    positions[1] = bt._Pos(qty=0.0005, avg_cost=100.0, last_price=100.0, w_cur=0.05)
    state = bt.BacktestState(positions, {0: bt._Order(0.05, initial, 0.05, bt.OPEN)}, 1.0, ())
    return (dense, pools, preds, rules, p.cost.levels[p.cost.base_tag]), state


def _run(args, phase, start, end, state, fast):
    dense = args[0]
    return bt.run_backtest(
        *args, start=dense.time_of(start), end=dense.time_of(end), init_state=state, return_state=True,
        decision_trace=[], phase_hours=(phase,) if phase else None,
        _fit_valid_index=ca.last_valid_index(dense) if fast else None,
    )


TRAIN_ONLY_SUMMARIES = ("symbols", "trace", "exposure", "review")  # 阶段三十一-B C1：训练内快速路径不构造的四个只读汇总（训练项不读）
PARTIAL_IN_FAST_PATH = ("max_mtm_leverage",)  # 阶段三十一-B C2：稀疏账本只在事件小时上取最大（训练项不读），必须 ≤ 逐小时路径的值
EQUITY_COLUMNS = ("equity", "cash", "unrealized", "gross_notional", "n_long", "n_short")
FLOW_COLUMNS = ("price_pnl", "funding_pnl", "fees", "traded")


def _same(a, b):
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if f.name in TRAIN_ONLY_SUMMARIES:
            assert y is None, f.name  # 快速路径：不构造；原路径的值由其余字段（账本 / 成交 / 决策追踪 / counts / 状态）逐位对账
            continue
        if isinstance(y, bt._TrainLedger):
            assert y.height == x.height and y.events[0] and y.events[-1]
            for column in EQUITY_COLUMNS + FLOW_COLUMNS:
                xv, yv, keep = x[column].to_numpy(), y[column].to_numpy(), y.events
                assert np.array_equal(xv[keep], yv[keep]), column  # 事件小时逐位相同
                if column in FLOW_COLUMNS:
                    assert np.all(xv[~keep] == 0.0) and np.all(yv[~keep] == 0.0), column  # 非事件小时两边都没有成交 / 结算 / 费用
                else:
                    assert np.isnan(yv[~keep]).all(), column
            continue
        if isinstance(y, bt._LazyColumn):
            assert f.name == "timestamps" and list(y.to_numpy()) == (x.to_list() if isinstance(x, pl.Series) else list(x.to_numpy())), f.name  # 稀疏账本的时间列按需生成，与逐小时账本同一根时间轴
            continue
        if f.name in PARTIAL_IN_FAST_PATH:
            assert y <= x, f.name
            continue
        if isinstance(y, np.ndarray) and np.isnan(y).any() and isinstance(b.ledger, bt._TrainLedger):
            assert f.name == "equity" and np.array_equal(x[b.ledger.events], y[b.ledger.events]) and np.isnan(y[~b.ledger.events]).all(), f.name
            continue
        if isinstance(x, (pl.DataFrame, pl.Series)):
            assert x.equals(y), f.name
        elif isinstance(x, bt.ExposureTrace):
            assert repr(vars(x)) == repr(vars(y)), f.name
        elif isinstance(x, np.ndarray):
            assert (x.shape, x.dtype, x.tobytes()) == (y.shape, y.dtype, y.tobytes()), f.name
        else:
            # 包含浮点状态、字典顺序、上一个有效价、缺线小时数、挂单和日权益。
            assert repr(x) == repr(y), f.name


@pytest.mark.parametrize("phase", range(0, 24, 4))
def test_replay_across_gaps_and_pool_change(phase):
    args, state = _scenario(phase)
    old, fast = state, state
    start, n_fills, n_stale = 0, 0, 0
    for end in (3, 29, 190, 287, 288, 479):
        a = _run(args, phase, start, end, old, False)
        b = _run(args, phase, start, end, fast, True)
        _same(a, b)
        if end == 3 and phase > 0:
            assert 0 in b.state.pending
        n_fills += b.fills.height
        n_stale += b.counts["n_stale_closes"]
        old, fast, start = a.state, b.state, end + 1
    assert n_fills > 0 and n_stale > 0
    assert fast.positions[47].stale == 483


def test_future_mask_and_price_do_not_affect_state():
    args, state = _scenario(8)
    d, *rest = args
    cutoff = 271
    prefix = _run(args, 8, 0, cutoff, state, True)
    changed = {}
    for name in ("valid", "open", "high", "low", "close", "funding_rate", "quote_volume", "taker_buy_quote_volume"):
        a = getattr(d, name).copy()
        a[:, cutoff + 1:] = False if name == "valid" else np.nan
        changed[name] = a
    tampered = dataclasses.replace(d, **changed)
    _same(prefix, _run((tampered, *rest), 8, 0, cutoff, state, True))


def test_fast_fit_default_off(monkeypatch):
    monkeypatch.delenv("TRADING_FAST_FIT", raising=False)
    assert not ca.fast_fit_enabled()
    monkeypatch.setenv("TRADING_FAST_FIT", "yes")
    with pytest.raises(ValueError, match="TRADING_FAST_FIT"):
        ca.fast_fit_enabled()


@pytest.mark.slow
@pytest.mark.parametrize("name", ["p30_mlp_adapt", "p30_mlp_film_ctx"])
def test_fit_reproduces_weights_and_predictions(name, monkeypatch):
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        p = parameters(name, "cpu")
        w = ai.build_world(p, smoke=True)
        monkeypatch.setenv("TRADING_FAST_FIT", "0")
        key = ai.world_fingerprint(w, p)
        ref = fingerprint(capture_fit(w, p, 0, 43))
        monkeypatch.setenv("TRADING_FAST_FIT", "1")
        assert ai.world_fingerprint(w, p) != key
        assert fingerprint(capture_fit(w, p, 0, 43)) == ref
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("phase", [0, 16])
def test_chunk_cost_values_and_derivatives(phase):
    torch = pytest.importorskip("torch")
    args, state = _scenario(phase)
    dense, _, _, rules, _ = args
    spec = parameters("p30_mlp_film_ctx", "cpu").cost_aware
    for start, end in ((0, 239), (240, 479)):
        ref = _run(args, phase, start, end, state, False)
        equity, unrealized, quantities = ca._state_equity(state, rules)
        trace = ref.decision_trace.filter(pl.col("has_score"))
        keys = {(int(i), dense.index_of(s)): k for k, (i, s) in enumerate(trace.select("hour_idx", "symbol").iter_rows())}
        checks = []
        for mode in (False, True):
            res = _run(args, phase, start, end, state, mode)  # 阶段三十一-B C2：快速路径的账本是稀疏账本，chunk_cost 必须读到同样的值
            if mode:
                _same(ref, res)
            scores = torch.tensor(trace["score"].to_list(), dtype=torch.float64, requires_grad=True)
            c = ca.chunk_cost(
                dense, res, res.decision_trace, keys, scores, rules, spec,
                entry_equity=equity, entry_unrealized=unrealized, carried=quantities,
                phase=phase, short_slope_fixed=True, fast_fit=mode,
            )
            assert c.exact["n_decision_fills"] > 0
            deriv = [torch.autograd.grad(v, scores, retain_graph=True)[0].numpy().tobytes() for v in (c.g, c.f)]
            checks.append((c.exact, c.g.item().hex(), c.f.item().hex(), deriv))
        assert checks[0] == checks[1]
        state = ref.state
