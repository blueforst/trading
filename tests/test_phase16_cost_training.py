"""阶段十六 Step 2（交易成本感知训练）的单测：可导账本与原始逐小时回测器在冻结预测下逐位对账、分块连续性、梯度、封存与默认关闭。"""
from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
try:
    import torch
except ModuleNotFoundError:  # 只装 CPU 依赖组合的环境（uv sync --group dev，没有 --extra indep_ai）：用到张量自动求导的用例按 needs_torch 跳过，助手照常可导入
    torch = None
import yaml

from src.config import DEV_SEALED_FROM, REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import pipeline as ai
from src.indep_ai.dataset import split_indices

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量自动求导的用例跳过")

HOUR = timedelta(hours=1)
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
START = datetime(2024, 1, 1, tzinfo=UTC)
NAMES = ("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT", "DDD/USDT:USDT")
RATE = 0.0001  # 结算小时（00 / 08 / 16 UTC）的资金费率
AAA = NAMES[0]


def _loaded(name: str = "p16_c2_net") -> ai.AiParams:
    return ai.load_params(yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8")))


def _tiny(days: int = 6, *, holes: dict[str, tuple[int, ...]] | None = None) -> bt.DensePanel:
    """四个合约的合成稠密面板（起点在 UTC 00）：确定性的价格路径，缺线小时全部数组记 NaN（资金费率也 NaN → 不结算）。"""
    n = days * 24
    h = np.arange(n)
    rng = np.random.default_rng(11)
    columns: dict[str, list[np.ndarray]] = {name: [] for name in ("open", "high", "low", "close", "funding_rate", "valid")}
    for k in range(len(NAMES)):
        close = 100.0 * (1.0 + 0.003 * np.sin(h / 5.0 + k)) * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
        opening = np.concatenate(([close[0]], close[:-1])) * (1.0 + 0.001 * np.cos(h / 3.0 + k))
        rate = np.where(h % 8 == 0, RATE * (1.0 if k % 2 == 0 else -1.0), np.nan)
        bad = np.zeros(n, dtype=bool)
        bad[list((holes or {}).get(NAMES[k], ()))] = True
        columns["open"].append(np.where(bad, np.nan, opening))
        columns["high"].append(np.where(bad, np.nan, np.maximum(opening, close) * 1.001))
        columns["low"].append(np.where(bad, np.nan, np.minimum(opening, close) * 0.999))
        columns["close"].append(np.where(bad, np.nan, close))
        columns["funding_rate"].append(np.where(bad, np.nan, rate))
        columns["valid"].append(~bad)
    shape = (len(NAMES), n)
    return bt.DensePanel(
        symbols=NAMES, start=START, **{name: np.array(values) for name, values in columns.items()},
        quote_volume=np.full(shape, 1e6), taker_buy_quote_volume=np.full(shape, 5e5),
    )


def _pools(dense: bt.DensePanel, *, drop: str | None = None, from_month: datetime | None = None) -> dict[datetime, list[str]]:
    """月初 → 当月币池：缺省四个合约都在；``drop`` 自 ``from_month`` 起退出币池。"""
    assert dense.start.hour == 0 and dense.start.day == 1
    out, month = {}, dense.start
    while month < dense.end:
        out[month] = [s for s in NAMES if not (drop == s and from_month is not None and month >= from_month)]
        month = (month + timedelta(days=32)).replace(day=1)
    return out


def _predictions(dense: bt.DensePanel, plan: dict[int, dict[str, float]]) -> bt.Predictions:
    """每个 UTC 00 决策时点、前一根 K 线有效的合约各一个分数：AAA 取计划里的分数，其余 0（去均值后留在开平门槛之内、从不交易）。"""
    hours, symbols, scores, sigmas = [], [], [], []
    for day, values in sorted(plan.items()):
        for j, symbol in enumerate(NAMES):
            hour = day * 24
            if hour >= 1 and not dense.valid[j, hour - 1]:
                continue
            hours.append(hour)
            symbols.append(j)
            scores.append(values.get(symbol, 0.0))
            sigmas.append(0.04)
    return bt.Predictions(*(np.asarray(a) for a in (hours, symbols)), np.asarray(scores, dtype=float), np.asarray(sigmas, dtype=float))


def _terms(
    dense: bt.DensePanel, pools: dict, rules: bt.TradingRules, cost: Any, preds: bt.Predictions, start: datetime, end: datetime, *,
    state: bt.BacktestState | None = None, params: ca.CostAwareParams | None = None,
) -> tuple[bt.BacktestResult, torch.Tensor, ca.ChunkCost]:
    """在 ``[start, end]`` 上做带只读决策追踪的精确回放并算交易项；``scores`` 是按决策样本顺序排列的可导去均值分数。"""
    h0, h1 = dense.hour_index(start), dense.hour_index(end)
    pick = (preds.hour_idx >= h0) & (preds.hour_idx <= h1)
    hours, symbols = preds.hour_idx[pick], preds.symbol_idx[pick]
    _, inverse = np.unique(hours, return_inverse=True)
    means = np.bincount(inverse, weights=preds.y_hat[pick]) / np.bincount(inverse)
    scores = torch.tensor(preds.y_hat[pick] - means[inverse], dtype=torch.float64, requires_grad=True)
    keys = {(int(hour), int(symbol)): k for k, (hour, symbol) in enumerate(zip(hours, symbols, strict=True))}
    entry_equity, _, carried = ca._state_equity(state, rules)
    trace: list[tuple] = []
    result = bt.run_backtest(dense, pools, preds, rules, cost, start=start, end=end, init_state=state, return_state=True, decision_trace=trace)
    terms = ca.chunk_cost(
        dense, result, result.decision_trace, keys, scores, rules, params or ca.CostAwareParams(),
        entry_equity=entry_equity, entry_unrealized=ca._state_equity(state, rules)[1], carried=carried,
    )
    return result, scores, terms


def _hand(dense: bt.DensePanel, result: bt.BacktestResult, *, entry_equity: float, carried: dict[int, float]) -> tuple[float, float, float]:
    """独立的手工账（不复用被测模块的任何算式）：逐小时按「成交后的数量」记价格路径损益（成交按成交价切断前后两段）与资金费
    （结算小时费率有限且非零、成交后的数量非零才有），按当日 0 点决策前的权益归一；返回 ``(G, F, 资金费合计)``（未除 0.01、未按天平均）。"""
    h0, h1 = dense.hour_index(result.start), dense.hour_index(result.end)
    ledger, fills = result.ledger, result.fills
    equity = ledger["equity"].to_numpy()
    hours = np.arange(h0, h1 + 1)
    day_equity = np.where(24 * (hours // 24) - 1 >= h0, equity[np.maximum(24 * (hours // 24) - 1 - h0, 0)], entry_equity)
    weight = 1.0 / day_equity
    index = np.where(dense.valid, np.arange(dense.n_hours)[None, :], -1)
    index = np.maximum.accumulate(index, axis=1)[:, max(h0 - 1, 0) : h1 + 1]  # (合约, max(h0-1,0)..h1)：截至各小时（含）最后一根有效 K 线
    rows = np.arange(dense.n_symbols)[:, None]
    marks = np.where(index >= 0, dense.close[rows, np.maximum(index, 0)], np.nan)  # marks[:, step] = 第 step 小时之前的盯市价
    if h0 == 0:  # 面板第一小时之前没有任何 K 线
        marks = np.concatenate([np.full((dense.n_symbols, 1), np.nan), marks], axis=1)
    before, after = bt.fill_quantities(fills, initial={dense.symbols[j]: q for j, q in carried.items()})
    price = fills["price"].to_numpy().astype(float)
    fee = fills["fee"].to_numpy().astype(float)
    at: dict[tuple[int, int], int] = {}
    for k, (stamp, symbol) in enumerate(zip(fills["time"], fills["symbol"], strict=True)):
        at[(dense.hour_index(stamp), dense.index_of(symbol))] = k
    quantity = dict(carried)
    gross = funding = fees = 0.0
    for step, hour in enumerate(range(h0, h1 + 1)):
        for j in sorted(set(quantity) | {j for (h, j) in at if h == hour}):
            k, old = at.get((hour, j)), quantity.get(j, 0.0)
            new = float(after[k]) if k is not None else old
            mark = float(marks[j, step]) if old != 0.0 else 0.0  # 空仓没有盯市价（面板第一根 K 线之前也没有）
            if k is not None:
                gross += weight[step] * (new * (float(marks[j, step + 1]) - price[k]) + old * (price[k] - mark))
                fees += weight[step] * fee[k]
            elif new != 0.0:
                gross += weight[step] * new * (float(marks[j, step + 1]) - mark)
            rate = dense.funding_rate[j, hour]
            if new != 0.0 and rate == rate and rate != 0.0:
                funding += weight[step] * (-new * float(dense.close[j, hour]) * float(rate))
            quantity[j] = new
    return gross + funding, fees, funding


def _assert_matches_hand(dense: bt.DensePanel, result: bt.BacktestResult, terms: ca.ChunkCost, *, entry_equity: float, carried: dict[int, float]) -> None:
    g, f, _ = _hand(dense, result, entry_equity=entry_equity, carried=carried)
    scale = terms.exact["n_days"] * ca.RETURN_SCALE
    assert terms.exact["identity_g"] <= 1e-12 and terms.exact["identity_f"] <= 1e-12
    assert abs(float(terms.g.detach()) * scale - g) <= 1e-12 * max(1.0, abs(g)), (float(terms.g) * scale, g)
    assert abs(float(terms.f.detach()) * scale - f) <= 1e-12 * max(1.0, abs(f)), (float(terms.f) * scale, f)


@pytest.fixture(scope="module")
def d0() -> tuple[bt.TradingRules, Any]:
    params = _loaded()
    return params.rules, params.cost.levels[params.cost.base_tag]


# ======================================================================================
# 一、可导账本对原始回测器：零成交、开平反手、资金费只记一次、延迟成交、退池、缺线强平、跨块持仓
# ======================================================================================
@needs_torch
def test_zero_fills_give_exactly_zero_cost_and_zero_gradient(d0):
    rules, cost = d0
    dense, pools = _tiny(3), _pools(_tiny(3))
    result, scores, terms = _terms(dense, pools, rules, cost, _predictions(dense, {0: {}, 1: {}}), START, dense.time_of(71))
    assert result.fills.height == 0
    assert float(terms.g.detach()) == 0.0 and float(terms.f.detach()) == 0.0
    (terms.f + terms.g).backward()
    assert scores.grad is not None and float(scores.grad.abs().sum()) == 0.0


@needs_torch
def test_open_reverse_exit_match_hand_accounting_and_funding_is_booked_once(d0):
    rules, cost = d0
    dense = _tiny(4)
    plan = {0: {AAA: 0.004}, 1: {AAA: -0.004}, 2: {AAA: 0.0}}  # 开多 → 反手 → 平空
    result, scores, terms = _terms(dense, _pools(dense), rules, cost, _predictions(dense, plan), START, dense.time_of(95))
    assert result.fills["kind"].to_list() == ["open", "reverse", "exit"]
    assert result.fills["symbol"].unique().to_list() == [AAA]
    _assert_matches_hand(dense, result, terms, entry_equity=rules.initial_equity, carried={})
    j = dense.index_of(AAA)
    before, after = bt.fill_quantities(result.fills)
    # 资金费只记一次：成交之后有持仓的结算小时（00 / 08 / 16 多头；24 / 32 / 40 空头；48 平仓后没有）各一笔，按成交后的数量
    expected = sum(-q * float(dense.close[j, h]) * float(dense.funding_rate[j, h]) for q, h in ((after[0], 0), (after[0], 8), (after[0], 16), (after[1], 24), (after[1], 32), (after[1], 40)))
    assert abs(float(result.ledger["funding_pnl"].sum()) - expected) <= 1e-15
    assert int((result.ledger["funding_pnl"] != 0.0).sum()) == 6
    assert terms.exact["n_decision_fills"] == 3 and terms.exact["slope_abs_sum"] > 0.0
    (0.1 * terms.f - 0.1 * terms.g).backward()
    assert float(scores.grad.abs().sum()) > 0.0


@needs_torch
def test_deferred_fill_is_booked_at_the_later_valid_open_and_stays_decision_driven(d0):
    rules, cost = d0
    dense = _tiny(3, holes={AAA: (24, 25)})  # 决策小时与下一根 K 线都缺：指令顺延到第 26 小时的开盘
    plan = {0: {AAA: 0.004}, 1: {AAA: -0.004}}
    result, scores, terms = _terms(dense, _pools(dense), rules, cost, _predictions(dense, plan), START, dense.time_of(71))
    stamps = [dense.hour_index(stamp) for stamp in result.fills["time"]]
    assert result.fills["kind"].to_list() == ["open", "reverse"] and stamps == [0, 26]
    assert result.fills["priced_by"].to_list() == ["open", "open"]
    assert result.fills["price"][1] == float(dense.open[0, 26])
    _assert_matches_hand(dense, result, terms, entry_equity=rules.initial_equity, carried={})
    assert terms.exact["n_decision_fills"] == 2
    (terms.f - terms.g).backward()
    assert float(scores.grad.abs().sum()) > 0.0


@needs_torch
def test_pool_exit_is_booked_as_a_forced_action_without_decision_gradient(d0):
    rules, cost = d0
    dense = _tiny(33)  # 1 月 1 日 ~ 2 月 2 日
    pools = _pools(dense, drop=AAA, from_month=datetime(2024, 2, 1, tzinfo=UTC))
    preds = _predictions(dense, {0: {AAA: 0.003}})
    first = _terms(dense, pools, rules, cost, preds, START, dense.time_of(31 * 24 - 1))  # 1 月整月：持仓带进 2 月
    assert first[0].fills["kind"].to_list() == ["open"] and first[2].exact["n_decision_fills"] == 1
    carried = {dense.index_of(AAA): q for j, q in ((j, pos.qty) for j, pos in first[0].state.positions.items()) if q != 0.0}
    result, scores, terms = _terms(dense, pools, rules, cost, preds, dense.time_of(31 * 24), dense.time_of(32 * 24 + 23), state=first[0].state)
    assert result.fills["kind"].to_list() == ["exit_pool"] and [dense.hour_index(t) for t in result.fills["time"]] == [31 * 24]
    assert terms.exact["n_decision_fills"] == 0 and terms.exact["n_fills"] == 1
    _assert_matches_hand(dense, result, terms, entry_equity=ca._state_equity(first[0].state, rules)[0], carried=carried)
    assert float(terms.f.detach()) > 0.0  # 退池平仓的费用照记
    (terms.f + terms.g).backward()
    assert scores.grad is not None and float(scores.grad.abs().sum()) == 0.0


@needs_torch
def test_stale_close_is_booked_at_the_last_valid_close_with_the_taker_fee(d0):
    rules, cost = d0
    dense = _tiny(4, holes={AAA: tuple(range(48, 72))})  # 连续缺线 24 小时
    preds = _predictions(dense, {0: {AAA: 0.003}})
    first = _terms(dense, _pools(dense), rules, cost, preds, START, dense.time_of(47))
    assert first[0].fills["kind"].to_list() == ["open"]
    carried = {dense.index_of(AAA): pos.qty for j, pos in first[0].state.positions.items() if pos.qty != 0.0}
    assert carried
    result, scores, terms = _terms(dense, _pools(dense), rules, cost, preds, dense.time_of(48), dense.time_of(95), state=first[0].state)
    fills = result.fills
    assert fills["kind"].to_list() == ["stale_close"] and [dense.hour_index(t) for t in fills["time"]] == [71]
    assert fills["priced_by"].to_list() == ["last_close"] and fills["price"][0] == float(dense.close[0, 47])
    assert fills["fee_rate"][0] == cost.taker_one_way and fills["qty_delta"][0] == -carried[0]
    assert terms.exact["n_decision_fills"] == 0
    _assert_matches_hand(dense, result, terms, entry_equity=ca._state_equity(first[0].state, rules)[0], carried=carried)
    (terms.f + terms.g).backward()
    assert float(scores.grad.abs().sum()) == 0.0


@needs_torch
def test_carried_position_is_a_constant_term_and_chunks_are_bit_identical_to_a_continuous_run(d0):
    rules, cost = d0
    dense, pools = _tiny(6), None
    pools = _pools(dense)
    plan = {day: {AAA: 0.003} for day in range(6)}  # 第一天开多，之后每天维持
    preds = _predictions(dense, plan)
    whole = bt.run_backtest(dense, pools, preds, rules, cost, start=START, end=dense.time_of(143), decision_trace=[])
    first = _terms(dense, pools, rules, cost, preds, START, dense.time_of(71))
    second = _terms(dense, pools, rules, cost, preds, dense.time_of(72), dense.time_of(143), state=first[0].state)
    assert whole.fills.height == 1 and second[0].fills.height == 0
    assert first[0].ledger.vstack(second[0].ledger).equals(whole.ledger)
    assert second[0].fills.equals(whole.fills.slice(1))
    carried = {dense.index_of(AAA): pos.qty for j, pos in first[0].state.positions.items() if pos.qty != 0.0}
    assert carried and second[2].exact["n_fills"] == 0 and float(second[2].g.detach()) != 0.0 and float(second[2].f.detach()) == 0.0
    _assert_matches_hand(dense, second[0], second[2], entry_equity=ca._state_equity(first[0].state, rules)[0], carried=carried)
    second[2].g.backward()  # 带进来的持仓是常量：这一块的交易项不带决策梯度
    assert float(second[1].grad.abs().sum()) == 0.0
    scale = ca.RETURN_SCALE
    total = float(first[2].g.detach()) * first[2].exact["n_days"] * scale + float(second[2].g.detach()) * second[2].exact["n_days"] * scale
    whole_g, _, _ = _hand(dense, whole, entry_equity=rules.initial_equity, carried={})
    assert abs(total - whole_g) <= 1e-12 * max(1.0, abs(whole_g))


@needs_torch
def test_perturbing_everything_after_the_chunk_leaves_its_ledger_cost_and_gradient_unchanged(d0):
    rules, cost = d0
    dense = _tiny(6)
    preds = _predictions(dense, {0: {AAA: 0.004}, 1: {AAA: -0.004}, 2: {AAA: 0.0}, 3: {AAA: 0.0}, 4: {AAA: 0.0}})
    base = _terms(dense, _pools(dense), rules, cost, preds, START, dense.time_of(71))
    base[2].f.backward()
    cut = 72
    rng = np.random.default_rng(3)
    touched = {}
    for name in ("open", "high", "low", "close"):
        array = getattr(dense, name).copy()
        array[:, cut:] *= rng.uniform(0.5, 2.0, size=array[:, cut:].shape)
        touched[name] = array
    rate = dense.funding_rate.copy()
    rate[:, cut:] = np.where(np.isfinite(rate[:, cut:]), rate[:, cut:] * -7.0 + 0.001, np.nan)
    valid = dense.valid.copy()
    valid[0, cut : cut + 30] = ~valid[0, cut : cut + 30]  # 之后的缺线 / 恢复也随意改
    later = dataclasses.replace(dense, funding_rate=rate, valid=valid, **touched)
    other = _terms(later, _pools(dense), rules, cost, preds, START, dense.time_of(71))
    other[2].f.backward()
    assert base[0].fills.equals(other[0].fills) and base[0].ledger.equals(other[0].ledger)
    assert float(base[2].g.detach()) == float(other[2].g.detach()) and float(base[2].f.detach()) == float(other[2].f.detach())
    assert torch.equal(base[1].grad, other[1].grad)


@needs_torch
def test_cost_terms_carry_gradient_and_a_zero_fee_coefficient_is_bitwise_c2_gross(d0):
    rules, cost = d0
    dense = _tiny(4)
    preds = _predictions(dense, {0: {AAA: 0.004}, 1: {AAA: -0.004}, 2: {AAA: 0.0}})

    def run(loss_of):
        _, scores, terms = _terms(dense, _pools(dense), rules, cost, preds, START, dense.time_of(95))
        loss = loss_of(scores, terms)
        loss.backward()
        return float(loss.detach()), scores.grad.clone()

    lpred = lambda scores, terms: (scores**2).sum()  # noqa: E731  监督项的替身
    fee_only = run(lambda s, t: 0.1 * t.f)
    gross_only = run(lambda s, t: -0.1 * t.g)
    c2_gross = run(lambda s, t: lpred(s, t) - 0.1 * t.g)
    c2 = run(lambda s, t: lpred(s, t) + 0.1 * t.f - 0.1 * t.g)
    c2_without_fee = run(lambda s, t: lpred(s, t) + 0.0 * t.f - 0.1 * t.g)
    c0 = run(lpred)
    assert float(fee_only[1].abs().sum()) > 0.0 and float(gross_only[1].abs().sum()) > 0.0  # 费用项给分数非零梯度
    assert c2_without_fee[0] == c2_gross[0] and torch.equal(c2_without_fee[1], c2_gross[1])  # C2 的成本系数为 0 → 损失与梯度逐位等于 C2-gross（同一批次、同一随机数）
    assert c2[0] != c2_gross[0] and not torch.equal(c2[1], c2_gross[1]) and not torch.equal(c2_gross[1], c0[1])
    torch.testing.assert_close(c2[1] - c2_gross[1], fee_only[1], rtol=1e-12, atol=1e-15)  # 梯度线性可加：C2 − C2-gross 就是费用项的梯度（只差浮点舍入）


# ======================================================================================
# 二、训练器（冒烟世界）：确定性、只读拟合段、C2 的费用系数为 0 即 C2-gross、C0-seq 不回放、非 D0 规则与封存
# ======================================================================================
@pytest.fixture(scope="module")
def ca_world() -> ai.World:
    return ai.build_world(ai.smoke_params(_loaded()), smoke=True)


def _losses(fit: Any) -> list[tuple[float, float]]:
    return [(entry["train_loss"], entry["val_loss"]) for entry in fit.info["history"]]


def _costs(fit: Any) -> list[tuple]:
    return [tuple(entry["cost"][key] for key in ("g", "f", "n_fills", "n_decision_fills", "slope_abs_sum")) for entry in fit.info["history"] if "cost" in entry]


def _yaml_diff(left: Any, right: Any, path: tuple = ()) -> set[tuple]:
    if isinstance(left, dict) and isinstance(right, dict):
        return {item for key in set(left) | set(right) if left.get(key) != right.get(key) for item in _yaml_diff(left.get(key), right.get(key), (*path, key))}
    return {path}


@pytest.mark.slow
def test_trainer_is_deterministic_and_replays_only_the_fit_segment(ca_world: ai.World, monkeypatch: pytest.MonkeyPatch) -> None:
    params = ai.smoke_params(_loaded())
    calls: list[tuple[datetime, datetime, bool]] = []
    original = bt.run_backtest

    def spy(dense, pools, preds, rules, cost, *, start, end, **kwargs):
        calls.append((start, end, kwargs.get("init_state") is None))
        return original(dense, pools, preds, rules, cost, start=start, end=end, **kwargs)

    monkeypatch.setattr(ca.bt, "run_backtest", spy)
    first = ca.fit_predict_cost_aware(ca_world, params, 0, 5)
    fold, dense = ca_world.folds[0], ca_world.dense
    fit, _, _ = split_indices(ca_world.table, ca_world.codes, 0)
    last_sample, seal = int(ca_world.table.hour_idx[fit].max()), dense.hour_index(fold.val_start)
    assert calls and all(dense.hour_index(end) <= last_sample + 23 for _, end, _ in calls)  # 回放最多读到拟合段最后一个主决策日的 23:00
    assert dense.hour_index(fold.fit_end) < seal and max(dense.hour_index(end) for _, end, _ in calls) < seal  # 绝不越过验证段第一个决策时点
    n_chunks = first.info["cost_aware"]["n_chunks"]
    flags = [flag for _, _, flag in calls]
    assert len(calls) == n_chunks * first.info["n_epochs"]  # 每块每轮恰好回放一次
    assert all(flags[k] == (k % n_chunks == 0) for k in range(len(flags)))  # 每轮从同一初始状态起，块与块之间账户连续
    registered = first.info["cost_aware"]
    assert registered["identity_max"] <= 1e-10 and registered["best"] is not None and registered["n_decision_rows"] > 0
    assert len(_costs(first)) == first.info["n_epochs"] and 1 <= first.info["best_epoch"] <= first.info["n_epochs"]
    assert np.isfinite(first.pred_test).all() and first.info["model"] == "mlp_multitask"
    monkeypatch.setattr(ca.bt, "run_backtest", original)
    second = ca.fit_predict_cost_aware(ca_world, params, 0, 5)
    np.testing.assert_array_equal(first.pred_test, second.pred_test)  # 同一种子逐位可复现
    assert _losses(first) == _losses(second) and _costs(first) == _costs(second)
    assert first.info["best_epoch"] == second.info["best_epoch"]


@pytest.mark.slow
def test_c2_with_a_zero_fee_coefficient_is_bitwise_c2_gross_in_the_trainer(ca_world: ai.World) -> None:
    names = ("p16_c2_net", "p16_c2_gross")
    diff = _yaml_diff(*(yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8")) for name in names))
    assert {path for path in diff if path[0] != "run"} == {("model", "params", "cost_aware", "lambda_fee")}
    net, gross = (ai.smoke_params(_loaded(name)) for name in names)
    zero_fee = dataclasses.replace(net, cost_aware=dataclasses.replace(net.cost_aware, lambda_fee=0.0))
    a = ca.fit_predict_cost_aware(ca_world, zero_fee, 0, 5)
    b = ca.fit_predict_cost_aware(ca_world, gross, 0, 5)
    np.testing.assert_array_equal(a.pred_test, b.pred_test)  # 同一份初始化、同一条随机数流、同一个损失与梯度 → 逐位相同
    assert _losses(a) == _losses(b) and _costs(a) == _costs(b) and a.info["best_epoch"] == b.info["best_epoch"]
    full = ca.fit_predict_cost_aware(ca_world, net, 0, 5)
    assert _losses(full) != _losses(b) and not np.array_equal(full.pred_test, b.pred_test)  # 费用项真的进了训练


@pytest.mark.slow
def test_c0_seq_skips_the_replay_while_c1_replays_exactly_once_per_chunk(ca_world: ai.World, monkeypatch: pytest.MonkeyPatch) -> None:
    original, calls = bt.run_backtest, []

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ca.bt, "run_backtest", spy)
    seq = ca.fit_predict_cost_aware(ca_world, ai.smoke_params(_loaded("p16_c0_seq")), 0, 5)
    assert not calls and seq.info["cost_aware"]["identity_max"] == 0.0
    assert seq.info["cost_aware"]["best"] is None and seq.info["cost_aware"]["last"] is None
    assert not _costs(seq) and np.isfinite(seq.pred_test).all()
    fee = ca.fit_predict_cost_aware(ca_world, ai.smoke_params(_loaded("p16_c1_fee")), 0, 5)
    assert len(calls) == fee.info["cost_aware"]["n_chunks"] * fee.info["n_epochs"]


@pytest.mark.parametrize(
    "change",
    [{"calibration": bt.Calibration()}, {"crash_guard": bt.CrashGuard()}, {"no_reversal": True}, {"decision_hours": 4}, {"signal_mode": bt.RAW}],
    ids=["D1 校准", "崩盘防线", "不反手", "4H 决策", "原始分数"],
)
@pytest.mark.slow
def test_trainer_refuses_everything_but_the_d0_rules(ca_world: ai.World, change: dict) -> None:
    params = ai.smoke_params(_loaded())
    broken = dataclasses.replace(params, rules=dataclasses.replace(params.rules, **change))
    with pytest.raises(ValueError, match="D0"):
        ca.fit_predict_cost_aware(ca_world, broken, 0, 5)


@pytest.mark.slow
def test_seal_assertion_refuses_a_chunk_reaching_into_validation(ca_world: ai.World, monkeypatch: pytest.MonkeyPatch) -> None:
    params, original = ai.smoke_params(_loaded()), ca.build_chunks
    seal = ca_world.dense.hour_index(ca_world.folds[0].val_start)

    def leaking(*args, **kwargs):  # 正常切分下最后一块止于最后一个主决策日的 23:00（离验证段第一个决策时点还差 1 小时）；人为让最后一块越过它
        chunks = original(*args, **kwargs)
        return [*chunks[:-1], dataclasses.replace(chunks[-1], end=seal)]

    monkeypatch.setattr(ca, "build_chunks", leaking)
    with pytest.raises(ValueError, match="验证 / 测试段"):
        ca.fit_predict_cost_aware(ca_world, params, 0, 5)


# ======================================================================================
# 三、默认关闭与登记
# ======================================================================================
def _yaml_of(name: str) -> dict:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


COST_AWARE_PREFIXES = ("p16_c", "p17_db_", "p18_", "p19_a", "p19_b", "p20_", "p21_", "p22_", "p23_", "p24_", "p26_", "p27_", "p28_", "p29_", "p30_", "p32_", "p34_")  # 阶段十六四份 + 阶段十七 / 十八加开关的验证配置 + 阶段十九 P1-A 三份修正版 + P1-B 三份截面损失版 + 阶段二十 11 份（C2-fix 骨架）+ 阶段二十一 8 份（p20_t2_c2_f06 骨架，降 lambda_gross）+ 阶段二十二 2 份（六时点交易项，tests/test_phase22_training.py 核对）+ 阶段二十三 6 份（Track 1 的六时点成本感知 MLP 三场与各自的并行选轮评估，tests/test_phase23_orthogonal_alpha.py 核对）+ 阶段二十四 1 份（Track 1B 的横截面注意力网络单时点成本感知训练，tests/test_phase24_cs_attn.py 核对）+ 阶段二十六 2 份（Track 2 的 72H / 168H 单时点成本感知多任务 MLP，tests/test_phase26_tracks.py 核对）+ 阶段二十七 2 份（Track 2 的 168H 量纲对齐与 336H 单时点成本感知多任务 MLP，tests/test_phase27_slow_scale.py 核对）+ 阶段二十八 3 份（Track 3 的原生多尺度多头网络单时点成本感知训练，tests/test_phase28_multiscale.py 核对）+ 阶段二十九 1 份（Track 4A 的 40 维 LightGBM，不带成本感知块，tests/test_phase29_b3_ai.py 核对） + 阶段三十二 2 份（Track 2 的多空解耦六时点成本感知 MLP 与 Track 3 的滚动 4H 因果序列 TCN 单时点成本感知训练，tests/test_phase32_arch.py 核对）+ 阶段三十四 2 份（Track 2 的 36 维六时点成本感知多任务 MLP 两场，tests/test_phase34_orth_arch.py 核对）


@pytest.mark.slow
def test_cost_aware_is_default_off_and_the_four_variants_match_the_registry() -> None:
    assert {field.name: field.default for field in dataclasses.fields(ai.AiParams)}["cost_aware"] is None
    configs = sorted(AI_DIR.glob("*.yaml"))
    assert configs
    with_block = [path.name for path in configs if "cost_aware" in (_yaml_of(path.stem).get("model") or {}).get("params") or {}]
    assert with_block and all(name.startswith(COST_AWARE_PREFIXES) for name in with_block)
    offenders = [path.name for path in configs if not path.name.startswith(COST_AWARE_PREFIXES) and ai.load_params(_yaml_of(path.stem)).cost_aware is not None]
    assert not offenders  # 其余（含已入库的 M0 / G2-0 / M2 / A1）解析后都是关闭
    assert ca.COST_VARIANTS == {"c0_seq": (0.0, 0.0), "c1_fee": (0.1, 0.0), "c2_gross": (0.0, 0.1), "c2_net": (0.1, 0.1)}
    assert {name[4:-5] for name in with_block if name.startswith("p16_c")} == set(ca.COST_VARIANTS)
    assert [name for name in with_block if name.startswith("p20_")] == [  # 阶段二十：登记第 3 节的 11 份都带 C2-fix 骨架的成本感知块（Stage 1 与交叉重放只复用预测，不训练）
        "p20_e0_base.yaml", "p20_e1_db06.yaml", "p20_e2_db08.yaml", "p20_e3_db10.yaml", "p20_e4_weak10.yaml",
        "p20_t1_c2_f03.yaml", "p20_t1_db06.yaml", "p20_t2_c2_f06.yaml", "p20_t2_db06.yaml", "p20_t3_c2_f10.yaml", "p20_t3_db06.yaml",
    ]
    assert [name for name in with_block if name.startswith("p21_")] == [  # 阶段二十一：登记第 5 节的 8 份都带骨架的成本感知块（Stage 1 四场训练；Stage 2 只复用预测、不训练）
        "p21_g03_f02.yaml", "p21_g03_f02_db06.yaml", "p21_g03_f03.yaml", "p21_g03_f03_db06.yaml",
        "p21_g05_f03.yaml", "p21_g05_f03_db06.yaml", "p21_g05_f05.yaml", "p21_g05_f05_db06.yaml",
    ]
    assert [name for name in with_block if name.startswith("p22_")] == ["p22_r1_six.yaml", "p22_r2_six.yaml"]  # 阶段二十二 P1：一场训练 + 它的并行选轮 db03 评估
    assert [name for name in with_block if name.startswith("p23_")] == [  # 阶段二十三 Track 1：三场六时点成本感知 MLP + 各自的并行选轮评估（零重训，声明这个块只为通过复用校验）；融合场的正文是 LGBM、不带
        "p23_mlp_base_v2.yaml", "p23_mlp_base_v2_r2.yaml", "p23_mlp_p.yaml", "p23_mlp_p_r2.yaml", "p23_mlp_pm.yaml", "p23_mlp_pm_r2.yaml",
    ]
    assert [name for name in with_block if name.startswith("p24_")] == ["p24_mlp_cs_attn.yaml"]  # 阶段二十四 Track 1B：一场单时点成本感知训练；融合场的正文是 LGBM、不带
    assert [name for name in with_block if name.startswith("p26_")] == ["p26_h168_mlp_28.yaml", "p26_h72_mlp_28.yaml"]  # 阶段二十六 Track 2：两场 72H / 168H 单时点成本感知训练（不写 trade_phases / select_by_trade）；融合场的正文是 LGBM、不带
    assert [name for name in with_block if name.startswith("p27_")] == ["p27_h168_mlp_scaled.yaml", "p27_h336_mlp_28.yaml"]  # 阶段二十七 Track 2：两场单时点成本感知训练（168H 量纲对齐 / 336H；不写 trade_phases / select_by_trade）；两场融合的正文是 LGBM、不带
    assert [name for name in with_block if name.startswith("p28_")] == ["p28_ms_mlp_24h.yaml", "p28_ms_mlp_28d_ablation.yaml", "p28_ms_mlp_gate.yaml"]  # 阶段二十八 Track 3：三场单时点成本感知 mlp_multiscale（head_24h / scale_gate / 28d 消融）；三场融合的正文是 LGBM、不带
    assert [name for name in with_block if name.startswith("p29_")] == []  # 阶段二十九 Track 4A：唯一的训练场 p29_lgbm_b3_24h 是 40 维 LightGBM、不带成本感知块（两个 R1_B3 格零重训、不写配置）
    assert [name for name in with_block if name.startswith("p30_")] == ["p30_mlp_adapt.yaml", "p30_mlp_film_ctx.yaml"]  # 阶段三十：Track 2B 的时间衰减成本感知 MLP + Track 3 的 FiLM × 截面上下文 MLP（三场 LGBM 与融合场的正文是 LGBM、不带）
    assert [name for name in with_block if name.startswith("p32_")] == ["p32_mlp_asym_ls.yaml", "p32_tcn_ca.yaml"]  # 阶段三十二：Track 2 的 mlp_asym_ls（六时点 + 并行选轮）与 Track 3 的 tcn_ca（Branch B：单时点 trade_phases [0]）
    assert ca.COST_VARIANTS == {"c0_seq": (0.0, 0.0), "c1_fee": (0.1, 0.0), "c2_gross": (0.0, 0.1), "c2_net": (0.1, 0.1)}
    assert {name[4:-5] for name in with_block if name.startswith("p16_c")} == set(ca.COST_VARIANTS)
    assert [name for name in with_block if name.startswith("p17_")] == ["p17_db_c0_seq.yaml"]  # 阶段十七-ENG：C0-seq 只多打开缩放后死区的验证配置
    assert (_yaml_of("p17_db_c0_seq")["model"]["params"]["cost_aware"], ai.load_params(_yaml_of("p17_db_c0_seq")).rules.deadband_post_scale) == (
        _yaml_of("p16_c0_seq")["model"]["params"]["cost_aware"], True)
    # 阶段十八 P0：C0-seq 再多打开订单复核的新基线配置（复用预测、零重训，声明这个块只为通过复用校验）；
    # 阶段十八 P1：时间块路径上的五场（M2-seq / B-shuffle / H24 / H48 / H72）同样只在新基线的执行规则上
    p18 = [
        "p18_bshuffle.yaml", "p18_fr_c0_seq_2d.yaml", "p18_fr_c0_seq_2d_ph1.yaml", "p18_fr_c0_seq_3d.yaml", "p18_fr_c0_seq_3d_ph1.yaml",
        "p18_fr_c0_seq_3d_ph2.yaml", "p18_fr_h24_3d.yaml", "p18_fr_h72_3d.yaml", "p18_h24.yaml", "p18_h48.yaml", "p18_h72.yaml", "p18_m2_seq.yaml",
        "p18_or_c0_seq.yaml",
    ]  # 降频的五场与条件触发的 D 批两场是零重训的预测复用回放：声明这个块只为通过复用校验
    assert [name for name in with_block if name.startswith("p18_")] == p18
    # 阶段十九 P1-A：三份修正版只在阶段十六对应配置上加 model.params.short_slope_fixed: true，其余逐键相同
    p19a = ["p19_a1_c1_fix.yaml", "p19_a2_c2_gross_fix.yaml", "p19_a3_c2_fix.yaml"]
    assert [name for name in with_block if name.startswith("p19_a")] == p19a
    for name, src in zip(p19a, ("p16_c1_fee", "p16_c2_gross", "p16_c2_net"), strict=True):
        got, base = ai.load_params(_yaml_of(name[:-5])), ai.load_params(_yaml_of(src))
        assert got.short_slope_fixed is True and base.short_slope_fixed is False
        assert got.cost_aware == base.cost_aware and got.model_params == base.model_params and got.rules == base.rules
        assert got.run_name == name[:-5] and got.fold_cache is True
    base_block = _yaml_of("p16_c0_seq")["model"]["params"]["cost_aware"]
    # 阶段十九 P1-B：三份截面损失配置（在 p18_or_c0_seq 上只加 cs_loss；cost_aware 块沿用 λ = 0 的纯监督声明，只为通过复用校验）
    p19b = ["p19_b1_vol.yaml", "p19_b2_ic.yaml", "p19_b3_both.yaml"]
    assert [name for name in with_block if name.startswith("p19_b")] == p19b
    for name in p19b:
        params = ai.load_params(_yaml_of(name[:-5]))
        assert (_yaml_of(name[:-5])["model"]["params"]["cost_aware"], params.rules.deadband_post_scale, params.rules.order_risk_review,
                params.rules.order_review_conservative, params.fold_cache, params.cs_loss is not None) == (base_block, True, True, True, True, True), name
        assert params.cost_aware == ai.load_params(_yaml_of("p16_c0_seq")).cost_aware and params.cost_aware.enabled is False, name
    for name in p18:
        params = ai.load_params(_yaml_of(name[:-5]))
        assert (_yaml_of(name[:-5])["model"]["params"]["cost_aware"], params.rules.deadband_post_scale, params.rules.order_risk_review, params.fold_cache) == (
            {**base_block, "shuffle_chunks": True} if name == "p18_bshuffle.yaml" else base_block, True, True, True), name
        assert params.cost_aware == ai.load_params(_yaml_of("p16_c0_seq")).cost_aware, name  # 块序开关在 TrainSchedule 里，不进这六个锁定常数
    for name, (fee, gross) in ca.COST_VARIANTS.items():
        params = ai.load_params(_yaml_of(f"p16_{name}"))
        assert params.model_kind == "mlp_multitask" and params.fold_cache and params.phase16
        assert (params.cost_aware.lambda_fee, params.cost_aware.lambda_gross) == (fee, gross)
        assert (params.cost_aware.chunk_days, params.cost_aware.return_scale) == (20, 0.01)
        assert params.cost_aware.enabled == (fee != 0.0 or gross != 0.0)
        assert params.sealed_from == DEV_SEALED_FROM
        assert "交易成本感知训练" in params.config_line() and "时间块" in params.model_detail()


def test_cost_aware_block_is_refused_for_other_model_kinds_and_unknown_keys_and_absent_when_omitted() -> None:
    cfg, net = _yaml_of("p13a_base"), _yaml_of("p16_c2_net")
    assert cfg["model"]["kind"] != "mlp_multitask"
    block = net["model"]["params"]["cost_aware"]
    with pytest.raises(ValueError, match="mlp_multitask"):
        ai.load_params({**cfg, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "cost_aware": block}}})
    with pytest.raises(ValueError, match="未约定的键"):
        ai.load_params({**net, "model": {**net["model"], "params": {**net["model"]["params"], "cost_aware": {**block, "tau": 1.0}}}})
    off = ai.load_params({**net, "model": {**net["model"], "params": {key: value for key, value in net["model"]["params"].items() if key != "cost_aware"}}})
    assert off.cost_aware is None and "交易成本感知训练" not in off.config_line()


@pytest.mark.slow
def test_fit_fold_registers_the_cost_aware_diagnostics_and_the_fold_cache_round_trips_them(ca_world: ai.World, tmp_path: Path) -> None:
    from src.indep_ai import models_mlp as mlp
    from src.indep_ai import report as rp

    params = ai.smoke_params(_loaded())
    rows, pred, row, model = ai.fit_fold(ca_world, params, 0, 5)
    assert model is None and pred.dtype == np.float64 and np.isfinite(pred).all()
    registered = row["cost_aware"]
    assert registered["n_chunks"] > 0 and registered["identity_max"] <= 1e-10 and registered["best"] is not None
    assert registered["lambda_fee"] == 0.1 and registered["lambda_gross"] == 0.1
    assert row["n_params"] == mlp.param_count(mlp.MLP_MULTITASK, row["n_features"], params.model_params) == 9637  # M0 骨架
    cache = ai.FoldCache(folder=tmp_path, fingerprint="p16-test")  # run.fold_cache 的完成标记：逐折登记原样存取
    cache.store(5, 0, rows, pred, row)
    loaded = cache.load(5, 0)
    assert loaded is not None and np.array_equal(loaded[0], rows) and np.array_equal(loaded[1], pred)
    assert loaded[2] == json.loads(json.dumps(rp.jsonable(row), ensure_ascii=False))
    assert ai.FoldCache(folder=tmp_path, fingerprint="other").load(5, 0) is None  # 指纹不同（例如 λ 不同）一律作废
    assert ai.world_fingerprint(ca_world, params) != ai.world_fingerprint(ca_world, ai.smoke_params(_loaded("p16_c2_gross")))
    m0 = ai.smoke_params(_loaded("p14_g2_p"))
    assert m0.cost_aware is None and "cost_aware" not in ai.fit_fold(ca_world, m0, 0, 5)[2]  # M0 原路径的逐折登记一个键都不多
