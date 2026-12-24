"""阶段二十二 P1（多时点奖励训练，docs/PHASE22_REGISTER.md 第 5 节）的单测：损失注释与梯度方向、``trade_phases`` / ``select_by_trade`` 的解析、
切块的小时覆盖、各相位的分块回放与连续回放逐位相符、相位日界的手工账、相位 0 的退化训练与现行路径逐位相同、六时点训练的逐相位回放与并行
选轮检查点、``--reuse-alt`` 的接线。"""
from __future__ import annotations

import dataclasses
import inspect
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
try:
    import torch
except ModuleNotFoundError:  # 只装 CPU 依赖组合的环境（uv sync --group dev，没有 --extra indep_ai）：用到张量自动求导的用例按 needs_torch 跳过，助手照常可导入
    torch = None
import yaml

import test_phase16_cost_training as T16
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import cs_loss as csl
from src.indep_ai import pipeline as ai
from src.indep_ai.dataset import split_indices

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量自动求导的用例跳过")

AI_DIR = T16.AI_DIR
START, NAMES, AAA = T16.START, T16.NAMES, T16.AAA
SIX = bt.PHASE_HOURS
REPS = ("g1", "g2", "g3")
OPEN = {AAA: 0.006}  # 去均值后 +0.0045：过 0.0030 的开仓门槛；其余合约 −0.0015 留在门槛之内


def _cfg(name: str) -> dict:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def _rules_cost(name: str = "p22_r1_six") -> tuple[bt.TradingRules, Any]:
    params = ai.load_params(_cfg(name))
    return params.rules, params.cost.levels[params.cost.base_tag]


def _predictions_at(dense: bt.DensePanel, plan: dict[int, dict[str, float]], hour: int) -> bt.Predictions:
    """每个 UTC ``hour`` 决策时点、前一根 K 线有效的合约各一个分数（取计划里的分数，其余合约 0）。"""
    hours, symbols, scores, sigmas = [], [], [], []
    for day, values in sorted(plan.items()):
        for j, symbol in enumerate(NAMES):
            h = day * 24 + hour
            if h >= 1 and not dense.valid[j, h - 1]:
                continue
            hours.append(h)
            symbols.append(j)
            scores.append(values.get(symbol, 0.0))
            sigmas.append(0.04)
    return bt.Predictions(*(np.asarray(a) for a in (hours, symbols)), np.asarray(scores, dtype=float), np.asarray(sigmas, dtype=float))


def _demeaned(preds: bt.Predictions, start: int, end: int) -> tuple[dict[tuple[int, int], int], torch.Tensor]:
    """窗口内决策样本的 ``(小时, 合约) → 行号`` 与按时点去均值的分数（与训练循环同一算式）。"""
    pick = (preds.hour_idx >= start) & (preds.hour_idx <= end)
    hours, symbols = preds.hour_idx[pick], preds.symbol_idx[pick]
    keys = {(int(h), int(s)): k for k, (h, s) in enumerate(zip(hours, symbols, strict=True))}
    _, inverse = np.unique(hours, return_inverse=True)
    means = np.bincount(inverse, weights=preds.y_hat[pick]) / np.bincount(inverse)
    return keys, torch.tensor(preds.y_hat[pick] - means[inverse], dtype=torch.float64)


def _hand_phase(dense: bt.DensePanel, result: bt.BacktestResult, *, entry_equity: float, hour: int) -> tuple[float, float]:
    """独立的手工账（不复用被测模块的任何算式；阶段十六 ``_hand`` 的相位版）：逐小时按「成交后的数量」记价格路径损益与资金费，
    按该相位当日决策前的权益归一（日界 ``(小时 − hour) // 24``）；返回 ``(G, F)``（未除 0.01、未按天平均）。"""
    h0, h1 = dense.hour_index(result.start), dense.hour_index(result.end)
    ledger, fills = result.ledger, result.fills
    equity = ledger["equity"].to_numpy()
    hours = np.arange(h0, h1 + 1)
    day_start = 24 * ((hours - hour) // 24) + hour - 1
    weight = 1.0 / np.where(day_start >= h0, equity[np.maximum(day_start - h0, 0)], entry_equity)
    index = np.where(dense.valid, np.arange(dense.n_hours)[None, :], -1)
    index = np.maximum.accumulate(index, axis=1)[:, max(h0 - 1, 0) : h1 + 1]
    rows = np.arange(dense.n_symbols)[:, None]
    marks = np.where(index >= 0, dense.close[rows, np.maximum(index, 0)], np.nan)
    before, after = bt.fill_quantities(fills, initial={})
    price = fills["price"].to_numpy().astype(float)
    fee = fills["fee"].to_numpy().astype(float)
    at: dict[tuple[int, int], int] = {}
    for k, (stamp, symbol) in enumerate(zip(fills["time"], fills["symbol"], strict=True)):
        at[(dense.hour_index(stamp), dense.index_of(symbol))] = k
    quantity: dict[int, float] = {}
    gross = fees = 0.0
    for step, h in enumerate(range(h0, h1 + 1)):
        for j in sorted(set(quantity) | {jj for (hh, jj) in at if hh == h}):
            k, old = at.get((h, j)), quantity.get(j, 0.0)
            new = float(after[k]) if k is not None else old
            mark = float(marks[j, step]) if old != 0.0 else 0.0
            if k is not None:
                gross += weight[step] * (new * (float(marks[j, step + 1]) - price[k]) + old * (price[k] - mark))
                fees += weight[step] * fee[k]
            elif new != 0.0:
                gross += weight[step] * new * (float(marks[j, step + 1]) - mark)
            rate = dense.funding_rate[j, h]
            if new != 0.0 and rate == rate and rate != 0.0:
                gross += weight[step] * (-new * float(dense.close[j, h]) * float(rate))
            quantity[j] = new
    return gross, fees


# ======================================================================================
# 一、损失注释与梯度方向（登记第 5 节「cost_aware.py 核对」）
# ======================================================================================
def test_module_docstring_states_the_numeric_loss() -> None:
    doc = ca.__doc__
    assert "C2 = Lpred + λ_f·f − λ_g·g" in doc and "λ_g·(g − f)" not in doc and "z = g − f" not in doc
    source = inspect.getsource(ca.fit_predict_cost_aware)
    assert "fee_terms.append(ca.lambda_fee * terms.f)" in source and "gross_terms.append(-ca.lambda_gross * terms.g)" in source
    assert "loss = loss + fee_term + gross_term" in source  # Lpred + λ_f·f − λ_g·g（六时点时各项再除以相位数：等权、不放大）


@needs_torch
def test_positive_fees_raise_the_loss_and_positive_gross_lowers_it() -> None:
    rules, cost = _rules_cost()
    dense = T16._tiny(6)
    pools = T16._pools(dense)
    preds = T16._predictions(dense, {day: {AAA: 0.003} for day in range(6)})
    _, scores, terms = T16._terms(dense, pools, rules, cost, preds, START, dense.time_of(143))
    lam = ca.CostAwareParams(lambda_fee=0.30, lambda_gross=0.03)
    assert terms.exact["n_fills"] > 0 and float(terms.f.detach()) > 0.0
    fee_grad = torch.autograd.grad(lam.lambda_fee * terms.f, scores, retain_graph=True)[0]
    gross_grad = torch.autograd.grad(-lam.lambda_gross * terms.g, scores, retain_graph=True)[0]
    raw_gross = torch.autograd.grad(terms.g, scores, retain_graph=True)[0]
    assert float(fee_grad.abs().sum()) > 0.0  # 正费用抬高损失：费用项对分数有非零梯度
    assert torch.equal(gross_grad, -lam.lambda_gross * raw_gross)  # 正毛收益压低损失：毛收益项的梯度 = −λ_g × ∂g


# ======================================================================================
# 二、解析与登记
# ======================================================================================
def test_trade_phases_parsing_and_declaration() -> None:
    assert ca.parse_trade_phases({}) is None and ca.parse_trade_phases({"lambda_fee": 0.3}) is None
    tp = ca.parse_trade_phases({"trade_phases": [0, 4, 8, 12, 16, 20], "select_by_trade": True})
    assert tp == ca.TradePhases(SIX, True) and tp.enabled and tp.declared() == {"hours": list(SIX), "select_by_trade": True}
    off = ca.parse_trade_phases({"trade_phases": [0]})
    assert off == ca.TradePhases((0,), False) and not off.enabled and off.declared() == {"hours": [0]}
    for bad, message in [
        ({"select_by_trade": True}, "显式声明"),
        ({"trade_phases": 0}, "列表"),
        ({"trade_phases": [0, 0]}, "互不相同"),
        ({"trade_phases": [4, 0]}, "升序"),
        ({"trade_phases": [24]}, "0 ~ 23"),
        ({"trade_phases": [True]}, "0 ~ 23"),
        ({"trade_phases": [4.0]}, "0 ~ 23"),
        ({"trade_phases": []}, "不能为空"),
        ({"trade_phases": [0], "select_by_trade": "yes"}, "true / false"),
    ]:
        with pytest.raises(ValueError, match=message):
            ca.parse_trade_phases(bad)


def test_load_params_strips_the_keys_and_refuses_wrong_combinations() -> None:
    params = ai.load_params(_cfg("p22_r1_six"))
    assert params.trade_phases == ca.TradePhases(SIX, True) and params.parallel_selection
    assert "trade_phases" not in dataclasses.asdict(params.model_params) and "select_by_trade" not in dataclasses.asdict(params.model_params)
    plain = ai.load_params(_cfg("p21_g03_f03"))
    assert plain.trade_phases is None and not plain.parallel_selection and "trade_phases" not in plain.config_line()
    assert "六时点等权" in params.config_line() and "并行选轮检查点" in params.config_line()
    assert "六时点等权" in params.model_detail() and "并行选轮检查点" in params.model_detail() and "六时点" not in plain.model_detail()
    pure = _cfg("p22_r1_six")
    pure["model"]["params"]["cost_aware"].update({"lambda_fee": 0.0, "lambda_gross": 0.0})
    with pytest.raises(ValueError, match="只配交易项打开"):
        ai.load_params(pure)
    assert "trade_phases" not in dataclasses.asdict(plain.model_params)  # 只在显式声明时从 params 剥离、进入 AiParams.trade_phases
    orphan = _cfg("p21_g03_f03")
    orphan["model"]["params"]["select_by_trade"] = True
    with pytest.raises(ValueError, match="显式声明"):
        ai.load_params(orphan)


def test_two_configs_share_the_six_reuse_sections_and_the_registered_constants() -> None:
    r1, r2 = (ai.load_params(_cfg(name)) for name in ("p22_r1_six", "p22_r2_six"))
    assert (r1.cost_aware, r1.model_params, r1.rules, r1.seeds, r1.trade_phases) == (r2.cost_aware, r2.model_params, r2.rules, r2.seeds, r2.trade_phases)
    assert (r1.cost_aware.lambda_fee, r1.cost_aware.lambda_gross) == (0.30, 0.03) and r1.cost_aware.enabled
    assert (r1.rules.entry_thresh, r1.rules.exit_thresh, r1.rules.rebalance_deadband) == (0.0020, 0.0004, 0.03)  # db03 训练档
    assert r1.short_slope_fixed and r1.rules.deadband_post_scale and r1.rules.order_risk_review and r1.rules.order_review_conservative
    assert not r1.rules.phase20 and r1.fold_cache and r1.run_name != r2.run_name and r1.output_dir == r2.output_dir
    skeleton = ai.load_params(_cfg("p21_g03_f03"))
    assert (r1.cost_aware, r1.model_params, r1.rules) == (skeleton.cost_aware, skeleton.model_params, skeleton.rules)  # 只多两个开关


# ======================================================================================
# 三、切块：小时不重不漏、最后一块的右端、各相位的决策样本
# ======================================================================================
def test_build_chunks_cover_every_hour_once_and_end_after_the_last_decision_of_any_phase() -> None:
    clock = np.arange(0, 100 * 24, 4)  # 4H 决策时钟
    clock = clock[~np.isin(clock, np.arange(40 * 24, 42 * 24, 4))]  # 挖掉两天
    panel_start_day = ca.panel_start_day(T16._tiny(2))
    six, legacy = ca.build_chunks(clock, panel_start_day, 20, phases=SIX), ca.build_chunks(clock, panel_start_day, 20)
    buckets = sorted(set(((panel_start_day + clock // 24) // 20).tolist()))  # 登记的定义：桶 = (自 1970-01-01 的天数) // 20
    assert len(six) == len(legacy) == len(buckets)  # 每个桶都有主决策 → 自成一块
    assert six[0].start == int(clock.min()) and all(b.start == a.end + 1 for a, b in zip(six[:-1], six[1:], strict=True))
    assert [chunk.start for chunk in six[1:]] == [24 * (number * 20 - panel_start_day) for number in buckets[1:]]  # 中间按桶的首日 0 点切分
    assert all(chunk.end == next_start - 1 for chunk, next_start in zip(six[:-1], [c.start for c in six[1:]], strict=True))
    assert six[-1].end == int(clock[np.isin(clock % 24, SIX)].max()) + 23 == int(clock.max()) + 23
    assert legacy[-1].end == int(clock[clock % 24 == 0].max()) + 23 < six[-1].end
    for new, old in zip(six, legacy, strict=True):
        np.testing.assert_array_equal(new.positions, old.positions)
        assert new.phase_decisions[0].tolist() == old.decisions.tolist() and len(new.phase_decisions) == 6  # 相位 0 = 阶段十六的 UTC 00 主决策
        assert (new.start, new.end) == (old.start, old.end) or new is six[-1]
        union = np.concatenate(new.phase_decisions)
        assert sum(part.size for part in new.phase_decisions) == union.size == new.decisions.size
        np.testing.assert_array_equal(np.sort(union), np.sort(new.decisions))
        for hour, part in zip(SIX, new.phase_decisions, strict=True):
            assert (clock[part] % 24 == hour).all() and (clock[part] >= new.start).all() and (clock[part] <= new.end).all()
            assert np.isin(part, new.positions).all()
    np.testing.assert_array_equal(np.sort(np.concatenate([chunk.positions for chunk in six])), np.arange(clock.size))  # 监督样本不重不漏


def test_a_bucket_without_utc00_decisions_is_a_chunk_in_six_phase_mode_and_merges_in_legacy_mode() -> None:
    rows = [day * 24 + hour for day in (0, 1, 50, 51) for hour in SIX] + [day * 24 + hour for day in (25, 26) for hour in SIX[1:]]
    clock = np.sort(np.asarray(rows))
    panel_start_day = ca.panel_start_day(T16._tiny(2))
    six, legacy = ca.build_chunks(clock, panel_start_day, 20, phases=SIX), ca.build_chunks(clock, panel_start_day, 20)
    assert len(legacy) == 2 and len(six) == 3  # 阶段十六：没有 UTC 00 主决策的桶并入前一块；六时点：有任何一个相位的主决策就自成一块
    def bucket_first_hour(day: int) -> int:  # ``day`` 所在桶的首日 0 点（自面板起点的小时下标）
        return 24 * (((panel_start_day + day) // 20) * 20 - panel_start_day)

    assert six[1].start == bucket_first_hour(25) and six[1].end == bucket_first_hour(50) - 1 and six[1].decisions.size == 10
    assert six[1].phase_decisions[0].size == 0 and all(part.size == 2 for part in six[1].phase_decisions[1:])
    assert six[2].phase_decisions[0].size == 2 and legacy[0].decisions.size == 2


# ======================================================================================
# 四、各相位的分块回放与连续回放逐位相符；相位日界的手工账
# ======================================================================================
@pytest.mark.parametrize("hour", SIX)
def test_each_phase_chunked_replays_are_bit_identical_to_a_continuous_run(hour: int) -> None:
    rules, cost = _rules_cost()
    dense = T16._tiny(8)
    pools = T16._pools(dense)
    plan = {day: {AAA: 0.006 if day % 3 else -0.006, NAMES[1]: -0.004 if day % 2 else 0.004} for day in range(7)}
    preds = _predictions_at(dense, plan, hour)
    chunks = ca.build_chunks(preds.hour_idx, ca.panel_start_day(dense), 2, phases=(hour,))
    assert len(chunks) == 4 and chunks[-1].end == 6 * 24 + hour + 23 < dense.n_hours
    whole = bt.run_backtest(dense, pools, preds, rules, cost, start=dense.time_of(chunks[0].start), end=dense.time_of(chunks[-1].end), phase_hours=(hour,), decision_trace=[])
    ledgers, fills, state = [], [], None
    for chunk in chunks:
        part = bt.run_backtest(dense, pools, preds, rules, cost, start=dense.time_of(chunk.start), end=dense.time_of(chunk.end), phase_hours=(hour,), init_state=state, return_state=True, decision_trace=[])
        ledgers.append(part.ledger)
        fills.append(part.fills)
        state = part.state
    assert sum(frame.height for frame in ledgers) == whole.ledger.height  # 无小时重复、无小时遗漏
    assert pl.concat(ledgers).equals(whole.ledger) and pl.concat(fills).equals(whole.fills)
    assert whole.fills.height > 3  # 开仓 / 反手 / 同向调仓都出现过


@pytest.mark.parametrize("hour", SIX)
@needs_torch
def test_chunk_cost_uses_the_phase_day_boundary_and_matches_a_hand_ledger(hour: int) -> None:
    rules, cost = _rules_cost()
    dense = T16._tiny(8)
    pools = T16._pools(dense)
    preds = _predictions_at(dense, {1: OPEN, 4: {**OPEN, NAMES[1]: -0.004}}, hour)
    start, end = hour, 6 * 24 + hour - 1  # 恰好六个该相位的完整交易日
    result = bt.run_backtest(dense, pools, preds, rules, cost, start=dense.time_of(start), end=dense.time_of(end), phase_hours=(hour,), decision_trace=[])
    keys, scores = _demeaned(preds, start, end)
    terms = ca.chunk_cost(dense, result, result.decision_trace, keys, scores, rules, ca.CostAwareParams(), entry_equity=rules.initial_equity, entry_unrealized=0.0, carried={}, phase=hour)
    assert result.fills.height == 2 and terms.exact["n_days"] == 6
    g, f = T16._hand(dense, result, entry_equity=rules.initial_equity, carried={})[:2] if hour == 0 else _hand_phase(dense, result, entry_equity=rules.initial_equity, hour=hour)
    assert abs(float(terms.g.detach()) * 6 * ca.RETURN_SCALE - g) <= 1e-12 * max(1.0, abs(g))
    assert abs(float(terms.f.detach()) * 6 * ca.RETURN_SCALE - f) <= 1e-12 * max(1.0, abs(f))


@needs_torch
def test_coverage_days_counts_hours_over_24_for_every_phase() -> None:
    rules, cost = _rules_cost()
    dense = T16._tiny(8)
    pools = T16._pools(dense)
    preds = _predictions_at(dense, {1: OPEN, 4: {**OPEN, NAMES[1]: -0.004}}, 0)
    start, end = 10, 4 * 24 + 19  # 右端不对齐任何相位的日界
    result = bt.run_backtest(dense, pools, preds, rules, cost, start=dense.time_of(start), end=dense.time_of(end), decision_trace=[])
    keys, scores = _demeaned(preds, start, end)
    common = dict(entry_equity=rules.initial_equity, entry_unrealized=0.0, carried={})
    index = ca.chunk_cost(dense, result, result.decision_trace, keys, scores, rules, ca.CostAwareParams(), **common)
    coverage = ca.chunk_cost(dense, result, result.decision_trace, keys, scores, rules, ca.CostAwareParams(), coverage_days=True, **common)
    assert index.exact["n_days"] == 5 and coverage.exact["n_days"] == (end - start + 1) / 24  # 相位 0 缺省数日界；验证窗上六个相位一律按覆盖小时折算
    assert float(coverage.g) == pytest.approx(float(index.g) * 5 / coverage.exact["n_days"], rel=1e-15)  # 同一笔归一损益、只换天数的尺子


# ======================================================================================
# 五、训练：退化逐位相同、六时点的逐相位回放与并行选轮
# ======================================================================================
@pytest.fixture(scope="module")
def six_world() -> ai.World:
    return ai.build_world(ai.smoke_params(ai.load_params(_cfg("p22_r1_six"))), smoke=True)


@pytest.mark.slow
def test_degenerate_single_phase_training_is_bitwise_the_current_path(six_world: ai.World) -> None:
    params = ai.smoke_params(ai.load_params(_cfg("p22_r1_six")))
    base = ca.fit_predict_cost_aware(six_world, params, 0, 5)
    degenerate = ca.fit_predict_cost_aware(six_world, params, 0, 5, trade_phases=ca.TradePhases((0,), False))
    assert type(base) is type(degenerate) and not hasattr(degenerate, "pred_test_alt")
    np.testing.assert_array_equal(base.pred_test, degenerate.pred_test)
    assert T16._losses(base) == T16._losses(degenerate) and T16._costs(base) == T16._costs(degenerate)
    assert base.info["best_epoch"] == degenerate.info["best_epoch"] and base.info["val_loss"] == degenerate.info["val_loss"]
    assert "trade_phases" not in base.info["cost_aware"] and "trade_phases" not in degenerate.info["cost_aware"]
    assert all("phases" not in entry["cost"] for entry in degenerate.info["history"])


@pytest.mark.slow
@needs_torch
def test_six_phase_training_replays_each_phase_per_chunk_and_keeps_a_parallel_checkpoint(six_world: ai.World, monkeypatch: pytest.MonkeyPatch) -> None:
    params = ai.smoke_params(ai.load_params(_cfg("p22_r1_six")))
    original, calls = bt.run_backtest, []
    real_predict, rng_ok, modes = ca._predict, [], []

    def spy(dense, pools, preds, rules, cost, *, start, end, **kwargs):
        calls.append((start, end, kwargs.get("phase_hours"), kwargs.get("init_state") is None, kwargs.get("return_state", False)))
        return original(dense, pools, preds, rules, cost, start=start, end=end, **kwargs)

    def predict_spy(model, x, device, batch=4096):
        before = torch.random.get_rng_state().clone()
        out = real_predict(model, x, device, batch)
        rng_ok.append(torch.equal(before, torch.random.get_rng_state()))
        modes.append(model.training)
        return out

    monkeypatch.setattr(ca.bt, "run_backtest", spy)
    monkeypatch.setattr(ca, "_predict", predict_spy)
    fit = ca.fit_predict_cost_aware(six_world, params, 0, 5, trade_phases=ca.TradePhases(SIX, True))
    monkeypatch.setattr(ca.bt, "run_backtest", original)
    monkeypatch.setattr(ca, "_predict", real_predict)
    fold, dense, table = six_world.folds[0], six_world.dense, six_world.table
    fit_rows, _, _ = split_indices(table, six_world.codes, 0)
    last, seal = int(table.hour_idx[fit_rows].max()), dense.hour_index(fold.val_start)
    n_chunks, n_epochs = fit.info["cost_aware"]["n_chunks"], fit.info["n_epochs"]
    training, validation = [call for call in calls if call[4]], [call for call in calls if not call[4]]
    phases_seen = {None, *[(hour,) for hour in SIX[1:]]}
    assert len(training) == 6 * n_chunks * n_epochs and len(validation) == 6 * n_epochs
    assert all(dense.hour_index(end) <= last + 23 and dense.hour_index(end) < seal for _, end, *_ in training)  # 训练内回放只读拟合段
    assert {call[2] for call in training} == phases_seen
    assert all(training[k][3] == (k % (6 * n_chunks) < 6) for k in range(len(training)))  # 每轮各相位从同一初始状态起、块与块之间账户连续
    assert all(dense.hour_index(start) == dense.hour_index(fold.val_start) and dense.hour_index(end) == dense.hour_index(fold.val_end) for start, end, *_ in validation)
    assert {call[2] for call in validation} == phases_seen and all(rng_ok) and not any(modes)  # 验证窗从空仓起、eval 模式、不动随机数
    assert isinstance(fit, ca._CsFoldFit) and fit.pred_test_alt.shape == fit.pred_test.shape and np.isfinite(fit.pred_test_alt).all()
    block = fit.info["cost_aware"]["trade_phases"]
    assert block["hours"] == list(SIX)
    sel = block["select_by_trade"]
    assert sel["huber_best_epoch"] == fit.info["best_epoch"] and 1 <= sel["alt_best_epoch"] <= n_epochs
    assert sel["diverged"] == (sel["alt_best_epoch"] != sel["huber_best_epoch"])
    assert set(sel["val_decisions"]) == {str(hour) for hour in SIX} and sum(sel["val_decisions"].values()) > 0
    assert sel["val_window"]["start"] == dense.hour_index(fold.val_start) and sel["val_window"]["end"] == dense.hour_index(fold.val_end)
    assert np.isfinite(sel["alt_best_criterion"]) and sel["criterion_at_huber_best"] is not None and sel["val_fills"] is not None
    visited = [entry["trade_select"] for entry in fit.info["history"]]
    assert len(visited) == n_epochs and all(len(part["f"]) == 6 and len(part["g"]) == 6 for part in visited)
    for entry in fit.info["history"]:
        part = entry["trade_select"]
        assert part["criterion"] == pytest.approx(entry["val_loss"] + float(np.mean([0.30 * f - 0.03 * g for f, g in zip(part["f"], part["g"], strict=True)])), rel=1e-12)
        assert set(entry["cost"]["phases"]) == {str(hour) for hour in SIX}
    earliest = min(range(n_epochs), key=lambda k: (visited[k]["criterion"], k))
    assert sel["alt_best_epoch"] == earliest + 1 and visited[earliest]["alt_best"]  # 平局取最早
    if sel["alt_best_epoch"] == sel["huber_best_epoch"]:
        np.testing.assert_array_equal(fit.pred_test, fit.pred_test_alt)  # 两种选轮同一轮：两份预测逐位相同


@pytest.mark.slow
def test_select_by_trade_needs_the_trade_term_and_cannot_pair_with_cs_loss(six_world: ai.World) -> None:
    params = ai.smoke_params(ai.load_params(_cfg("p22_r1_six")))
    pure = dataclasses.replace(params, cost_aware=dataclasses.replace(params.cost_aware, lambda_fee=0.0, lambda_gross=0.0))
    with pytest.raises(ValueError, match="只配交易项打开"):
        ca.fit_predict_cost_aware(six_world, pure, 0, 5, trade_phases=ca.TradePhases(SIX, True))
    with pytest.raises(ValueError, match="cs_loss 只配 cost_aware 的纯监督路径"):  # 两者共用同一个并行选轮预测字段：配置层就互斥
        ca.fit_predict_cost_aware(six_world, params, 0, 5, trade_phases=ca.TradePhases(SIX, True), cs_loss=dataclasses.replace(csl.CsLossParams(), lambda_ic=0.1))


# ======================================================================================
# 六、管线接线：指纹、快照、并行选轮预测的落盘与 --reuse-alt
# ======================================================================================
@pytest.mark.slow
def test_fingerprint_and_snapshot_carry_the_switches_only_when_declared(six_world: ai.World) -> None:
    params = ai.smoke_params(ai.load_params(_cfg("p22_r1_six")))
    plain = ai.smoke_params(ai.load_params(_cfg("p21_g03_f03")))
    base = ai.world_fingerprint(six_world, plain)
    assert ai.world_fingerprint(six_world, dataclasses.replace(plain, trade_phases=ca.TradePhases())) == base  # 全关逐位不变
    on = ai.world_fingerprint(six_world, params)
    assert on != base and ai.world_fingerprint(six_world, dataclasses.replace(params, trade_phases=ca.TradePhases(SIX, False))) not in (base, on)
    snapshot = ai.snapshot(_cfg("p22_r1_six"), params)
    assert "trade_phases:" in snapshot and "select_by_trade: true" in snapshot and "trade_phases" not in ai.snapshot(_cfg("p21_g03_f03"), plain)


@pytest.mark.slow
def test_smoke_pipeline_writes_alt_predictions_and_reuse_alt_reads_them(tmp_path: Path) -> None:
    cfg = _cfg("p22_r1_six")
    params = ai.smoke_params(ai.load_params(cfg))
    base_tag = params.cost.base_tag

    def sharpes(run: dict) -> dict:
        """一场汇总里三个集成组基准档的净夏普（``runs`` 块）。"""
        return {rep: run["runs"][rep]["levels"][base_tag]["metrics"]["sharpe"] for rep in REPS}

    trained = ai.run_indep_ai(cfg, smoke=True, save=True, write_report=False)
    assert "trade_selection" in trained and "cs_loss" not in trained and set(trained["trade_selection"]["alt"]) == set(REPS)
    assert trained["model"]["trade_phases"] == {"hours": list(SIX), "select_by_trade": True} and "六时点等权" in trained["model"]["detail"]
    assert "reused_alt" not in trained
    folder = Path(params.output_dir) / params.run_id
    assert all((folder / f"predictions_alt_{rep}.parquet").exists() for rep in REPS)
    alt = ai.run_indep_ai(_cfg("p22_r2_six"), smoke=True, save=False, write_report=False, reuse_preds=folder, reuse_alt=True)
    plain = ai.run_indep_ai(_cfg("p22_r2_six"), smoke=True, save=False, write_report=False, reuse_preds=folder)
    assert alt["reused_alt"] is True and "predictions_alt_" in alt["reused_predictions_from"]["dir"] and "reused_alt" not in plain
    assert sharpes(alt) == {rep: trained["trade_selection"]["alt"][rep]["levels"][base_tag]["metrics"]["sharpe"] for rep in REPS}
    assert sharpes(plain) == sharpes(trained)
    stripped = tmp_path / "no_alt"
    shutil.copytree(folder, stripped)
    for rep in REPS:
        (stripped / f"predictions_alt_{rep}.parquet").unlink()
    with pytest.raises(ValueError, match="--reuse-alt"):
        ai.run_indep_ai(_cfg("p22_r2_six"), smoke=True, save=False, write_report=False, reuse_preds=stripped, reuse_alt=True)
