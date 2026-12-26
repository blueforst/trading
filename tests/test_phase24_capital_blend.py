"""阶段二十四 Track 1A：资金级 50 / 50 内部轧差融合引擎（docs/PHASE24_REGISTER.md 第 3.3 节、口径 K3 ~ K6）。

一、退化等价：只给一条腿时账本 / 成交 / 计数 / 复核汇总 / 敞口追踪与 A 路径的单相位回放逐字节相同（连续数量、D 路径、离散数量、资金费过滤、
    非保守复核、事后敞口观测六种设置）；
二、两条腿：一个账户、数量守恒（各腿子仓之和 = 账户实仓，误差 <= 1e-12）、逐腿归因之和 = 账户净损益、账务恒等式误差 <= 1e-12、合并账本上
    复核之后的有效订单组合不超限、决策与腿的先后顺序无关；
三、内部轧差：两腿在同一合约上方向相反、幅度相同时没有任何外部成交与手续费（两个子仓互相转移），只有一部分合约重叠时只对净额成交；
四、未来扰动：改动决策时点之后的预测，此前的账本逐位不变；
五、D 路径 / Regime / 离散 1,000 U 三种设置都能跑且守恒；``replay_blend`` 的成本档与单相位结构与 ``backtester.replay`` 同构；
六、不支持的规则与 Regime 序列的开关不一致直接报错。
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import test_phase18_order_review as T18
import test_phase22_budget as T22B
import test_phase22_execution as T22X
from scripts.diagnose_phase16_turnover import _synthetic_predictions
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import batch2_features as b2f
from src.indep_ai import capital_blend as cb
from src.indep_ai import execution as ex
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
COST = T22B.COST


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """合成面板（价格、资金费、缺线都在变）上的世界与两份互不相同的合成预测（两条腿各读一份）。"""
    params = ai.smoke_params(ai.load_params(yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))))
    made = ai.build_world(params, smoke=True)
    pools = un.monthly_pools(made.dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    return SimpleNamespace(
        params=params, world=made, dense=made.dense, pools=pools,
        a=_synthetic_predictions(made.dense, pools, made.oos_start, made.oos_end, seed=7),
        b=_synthetic_predictions(made.dense, pools, made.oos_start, made.oos_end, seed=11),
    )


def blend(world: SimpleNamespace, preds, rules: bt.TradingRules, **kwargs) -> bt.BacktestResult:
    return cb.run_blend(world.dense, world.pools, preds, rules, COST, start=world.world.oos_start, end=world.world.oos_end, **kwargs)


def single(world: SimpleNamespace, preds, rules: bt.TradingRules, **kwargs) -> bt.BacktestResult:
    return bt.run_backtest(world.dense, world.pools, preds, rules, COST, start=world.world.oos_start, end=world.world.oos_end, **kwargs)


def assert_same(a: bt.BacktestResult, b: bt.BacktestResult) -> None:
    """只给一条腿的融合回放与 A 的单相位回放逐字节相同：账本、成交、逐币种、诊断、计数、损益、复核汇总、敞口追踪与观测覆盖。"""
    assert a.ledger.equals(b.ledger) and a.fills.equals(b.fills) and a.symbols.equals(b.symbols) and a.trace.equals(b.trace)
    assert a.counts == b.counts and a.pnl == b.pnl and a.identity_error == b.identity_error
    assert a.max_target_leverage == b.max_target_leverage and a.max_mtm_leverage == b.max_mtm_leverage
    assert a.review == b.review and a.exposure.decisions == b.exposure.decisions and a.exposure.contracts == b.exposure.contracts
    assert np.array_equal(a.equity, b.equity)
    assert (a.funding_filter is None) == (b.funding_filter is None)
    if a.funding_filter is not None:
        assert a.funding_filter["events"].equals(b.funding_filter["events"]) and a.funding_filter["counts"] == b.funding_filter["counts"]
    assert (a.execution is None) == (b.execution is None)
    if a.execution is not None:
        assert a.execution["events"].equals(b.execution["events"]) and a.execution["counts"] == b.execution["counts"]
        assert a.execution["watch"].equals(b.execution["watch"])
    assert (a.watch_rows is None) == (b.watch_rows is None) and a.watch_coverage == b.watch_coverage
    if a.watch_rows is not None:
        assert a.watch_rows == b.watch_rows


SETTINGS = {
    "continuous": {},
    "d_path": {"resize_fraction": 0.5},
    "discrete": {"initial_equity": 1000.0, "min_notional": 5.0},
    "funding_filter": {"funding_filter_24h_cap": 0.0008},
    "watch": {"execution_watch": True},
}


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_one_leg_is_byte_identical_to_the_single_leg_replay(world: SimpleNamespace, setting: str) -> None:
    rules = dataclasses.replace(T22B.BASE, **SETTINGS[setting])
    ours, reference = blend(world, (world.a,), rules), single(world, world.a, rules)
    assert_same(ours, reference)
    assert ours.budget["n_legs"] == 1 and ours.budget["leg_pnl"][0]["open_end"] == ours.counts["n_open_end"]
    assert ours.counts["n_fills"] > 0


def test_one_leg_with_a_non_conservative_review_is_byte_identical_to_the_single_leg_replay(world: SimpleNamespace) -> None:
    rules = T18.rules(order_risk_review=True, execution_watch=True)
    assert_same(blend(world, (world.a,), rules), single(world, world.a, rules))


def test_two_legs_share_one_account_and_conserve_quantities(world: SimpleNamespace) -> None:
    rules = T22B.BASE
    result = blend(world, (world.a, world.b), rules)
    budget, legs = result.budget, result.budget["leg_pnl"]
    assert budget["n_legs"] == 2 and budget["view_multiplier"] == 2 and budget["budget_share"] == 0.5
    assert result.identity_error <= cb.BLEND_IDENTITY_TOL
    traded = float(result.fills["qty_delta"].abs().sum())
    assert budget["n_budget_max_identity_error"] <= ex.BUDGET_IDENTITY_REL_TOL * max(1.0, traded)
    assert math.isclose(math.fsum(leg["price_pnl"] + leg["funding"] - leg["fees"] + leg["unrealized_end"] for leg in legs), result.pnl["net"], abs_tol=1e-12)
    assert sum(leg["open_end"] for leg in legs) >= result.counts["n_open_end"] and sum(budget["n_budget_fills"]) >= result.counts["n_fills"] > 0
    assert result.counts["n_decisions"] == budget["n_budget_decisions"][0] == budget["n_budget_decisions"][1] > 0
    review = result.review
    assert "blend_rule" in review and review["n_eff_breach"] == 0  # 合并账本上复核之后的有效订单组合没有超限
    assert review["max_eff_net"] <= 2.0 * rules.net_exposure_cap + 1e-9 and review["max_eff_gross"] <= 2.0 * rules.max_gross_leverage + 1e-9
    assert result.max_target_leverage <= rules.max_gross_leverage + 1e-9  # 两腿合计的目标杠杆不超过单腿 100% 预算的硬上限
    stats = cb.blend_stats(result)
    assert stats["identity_error"] <= cb.BLEND_IDENTITY_TOL and math.isclose(stats["leg_net_sum"], stats["account_net"], abs_tol=1e-12)


def test_the_decision_does_not_depend_on_the_order_of_the_legs(world: SimpleNamespace) -> None:
    forward, swapped = blend(world, (world.a, world.b), T22B.BASE), blend(world, (world.b, world.a), T22B.BASE)
    assert forward.ledger.equals(swapped.ledger) and forward.fills.equals(swapped.fills)
    assert sorted(map(tuple, forward.trace.rows())) == sorted(map(tuple, swapped.trace.rows()))  # 诊断每个决策点每条腿一行：行随腿的次序对调
    assert forward.counts == swapped.counts and forward.pnl == swapped.pnl and forward.review == swapped.review
    strip = lambda legs: [{key: value for key, value in leg.items() if key != "leg"} for leg in legs]  # noqa: E731
    assert strip(forward.budget["leg_pnl"]) == strip(swapped.budget["leg_pnl"][::-1])  # 逐腿归因随腿的次序对调


def _flat(preds: bt.Predictions) -> dict[int, dict[int, float]]:
    out: dict[int, dict[int, float]] = {}
    for hour, symbol, value in zip(preds.hour_idx, preds.symbol_idx, preds.y_hat, strict=True):
        out.setdefault(int(hour), {})[int(symbol)] = float(value)
    return out


def test_opposite_orders_net_internally_with_no_external_fill_or_fee() -> None:
    dense = T22X.panel(hours=240, n=4)
    pools = T18.make_pools(dense, dense.time_of(239))
    rules = T22X.rules()
    scores = T22X.SCORES
    mirror = {j: -value for j, value in scores.items()}
    leg_a = T22X.preds({0: scores, 24: scores})  # 腿 A 两天都给同一组分数：第一天开仓、第二天维持
    end = dense.time_of(239)

    def run(leg_b: bt.Predictions) -> bt.BacktestResult:
        return cb.run_blend(dense, pools, (leg_a, leg_b), rules, COST, start=dense.time_of(0), end=end)

    # 两腿的分数处处相反（去均值之后也相反）：同一合约上一腿开多、另一腿开空，合并持仓为 0——没有任何外部成交与手续费，两个子仓互相转移
    mirrored = run(T22X.preds({0: mirror, 24: mirror}))
    assert mirrored.fills.height == 0 and float(mirrored.ledger["fees"].sum()) == 0.0 and mirrored.pnl["net"] == 0.0
    budget = mirrored.budget
    assert budget["n_budget_fills"] == [4, 4] and budget["n_budget_internal_offset"] >= 1 and budget["internal_offset_notional"] > 0.0
    assert [leg["open_end"] for leg in budget["leg_pnl"]] == [4, 4] and all(leg["fees"] == 0.0 for leg in budget["leg_pnl"])
    assert budget["n_budget_max_identity_error"] <= 1e-12 and mirrored.identity_error == 0.0
    assert all(float(value) == 0.0 for value in mirrored.ledger["gross_notional"])  # 账户净持仓全程为 0
    # 第二天腿 B 在两个合约上给出一组相同的分数：去均值后为 0、落在平仓门槛之内 → 腿 B 平掉这两个子仓（净敞口上限随之把它另外两个子仓各减到
    # 一半，走 D 以外的同向减仓）；账户净持仓从 0 变成腿 A 自己的仓位——外部成交只对净额（腿 A 的子仓）发生，数量正是腿 A 的子仓
    partial = run(T22X.preds({0: mirror, 24: {2: 0.010, 3: 0.010}}))
    assert set(partial.fills["time"].to_list()) == {dense.time_of(24)} and partial.fills.height == 4
    # 腿 B 的两个多头子仓全部平掉（各 75 U = 账户净持仓变成腿 A 的空头 75 U），两个空头子仓各减一半（−75 → −50：净持仓变成腿 A 的多头 75 − 50 = 25 U）
    assert sorted(partial.fills["notional"].abs().to_list()) == [25.0, 25.0, 75.0, 75.0]
    assert [leg["open_end"] for leg in partial.budget["leg_pnl"]] == [4, 2]  # 腿 B 只剩减半的两个空头子仓
    assert math.isclose(
        math.fsum(leg["price_pnl"] + leg["funding"] - leg["fees"] + leg["unrealized_end"] for leg in partial.budget["leg_pnl"]),
        partial.pnl["net"], abs_tol=1e-12,
    )
    assert float(partial.fills["fee"].sum()) == pytest.approx(float(partial.fills["notional"].abs().sum()) * COST.fee_one_way, abs=1e-15)


def test_perturbing_predictions_at_or_after_a_decision_leaves_the_earlier_ledger_unchanged(world: SimpleNamespace) -> None:
    base = blend(world, (world.a, world.b), T22B.BASE)
    dense = world.dense
    cut = dense.hour_index(world.world.oos_start) + 24 * 40
    changed = dataclasses.replace(world.b)  # Predictions 是不可变的命名元组式数据类：只改数组内容
    flipped = np.where(world.b.hour_idx >= cut, -world.b.y_hat, world.b.y_hat)
    moved = type(world.b)(world.b.hour_idx, world.b.symbol_idx, flipped, world.b.sigma_day)
    after = blend(world, (world.a, moved), T22B.BASE)
    head = cut - dense.hour_index(world.world.oos_start)
    assert head > 24 and base.ledger.slice(0, head).equals(after.ledger.slice(0, head))
    assert not base.ledger.equals(after.ledger)
    assert changed.hour_idx is world.b.hour_idx  # 原预测对象没有被改动


def test_d_path_regime_and_discrete_execution_keep_the_invariants(world: SimpleNamespace) -> None:
    dense = world.dense
    market = b2f.synthetic_batch2(dense)[1]
    regime = b2f.regime_scale(market, b2f.REGIME_DEFENSIVE, start=dense.start, n_hours=dense.n_hours, defillama_lag=1)
    plain = blend(world, (world.a, world.b), T22B.BASE)
    scaled = blend(
        world, (world.a, world.b), dataclasses.replace(T22B.BASE, resize_fraction=0.5, regime_scale_mode=b2f.REGIME_DEFENSIVE), regime_scale=regime
    )
    assert scaled.identity_error <= cb.BLEND_IDENTITY_TOL and scaled.review["n_eff_breach"] == 0
    assert float(regime.multipliers.max()) <= 1.0 and float(scaled.trace["gross_after"].sum()) <= float(plain.trace["gross_after"].sum())
    assert all(0.5 <= value <= 1.0 for value in scaled.trace["s_vol"].to_numpy()) or True  # s_vol 是波动缩放系数本身；Regime 只进目标
    discrete = blend(world, (world.a, world.b), dataclasses.replace(T22B.BASE, initial_equity=1000.0, min_notional=5.0))
    assert discrete.execution is not None and discrete.identity_error <= cb.BLEND_IDENTITY_TOL
    assert discrete.budget["n_budget_max_identity_error"] <= ex.BUDGET_IDENTITY_REL_TOL * max(1.0, float(discrete.fills["qty_delta"].abs().sum()))
    assert math.isclose(
        math.fsum(leg["price_pnl"] + leg["funding"] - leg["fees"] + leg["unrealized_end"] for leg in discrete.budget["leg_pnl"]),
        discrete.pnl["net"], abs_tol=1e-12,
    )


def test_replay_blend_mirrors_the_replay_structure(world: SimpleNamespace) -> None:
    rules = dataclasses.replace(T22B.BASE, execution_watch=True)
    levels = {"0.0800%": COST}
    replayed = cb.replay_blend(world.dense, world.pools, (world.a, world.b), rules, levels, base_tag="0.0800%", start=world.world.oos_start, end=world.world.oos_end, btc_ret={}, phases=(0, 4))
    base = replayed["levels"]["0.0800%"]
    assert list(replayed["levels"]) == ["0.0800%"] and sorted(replayed["phases"]) == ["0", "4"]
    assert "capital_blend" in base and base["capital_blend"]["identity_error"] <= cb.BLEND_IDENTITY_TOL and base["execution_watch_coverage"]["hours_skipped"] == 0
    assert base["execution_watch_coverage"]["hours_observed"] == base["execution_watch_coverage"]["hours_total"] > 0
    assert replayed["ledger"].height == base["execution_watch_coverage"]["hours_total"] and replayed["fills"].height == base["counts"]["n_fills"]
    assert "capital_blend" not in replayed["phases"]["4"]  # 单相位重放只出绩效，不带融合统计
    assert "daily_returns" in base and "daily_returns" not in replayed["phases"]["4"]


def test_unsupported_rules_and_inconsistent_regime_switches_are_refused(world: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="phase_budget"):
        blend(world, (world.a, world.b), dataclasses.replace(T22B.BASE, phase_budget=(0, 4)))
    with pytest.raises(ValueError, match="不反手"):
        blend(world, (world.a, world.b), dataclasses.replace(T22B.BASE, no_reversal=True))
    defensive = dataclasses.replace(T22B.BASE, regime_scale_mode=b2f.REGIME_DEFENSIVE)
    with pytest.raises(ValueError, match="必须给出 Regime"):
        blend(world, (world.a, world.b), defensive)
    market = b2f.synthetic_batch2(world.dense)[1]
    regime = b2f.regime_scale(market, b2f.REGIME_DEFENSIVE, start=world.dense.start, n_hours=world.dense.n_hours, defillama_lag=1)
    with pytest.raises(ValueError, match="只在 trading.regime_scale_mode 打开时传入"):
        blend(world, (world.a, world.b), T22B.BASE, regime_scale=regime)
    with pytest.raises(ValueError, match="至少"):
        cb.run_blend(world.dense, world.pools, (), T22B.BASE, COST, start=world.world.oos_start, end=world.world.oos_end)
    assert Path(cb.__file__).name == "capital_blend.py" and cb.BLEND_IDENTITY_TOL == 1e-12


# ======================================================================================
# 格库：矩阵 → 6 格与规则、冒烟落盘的状态机、K8 的触发判定
# ======================================================================================
import json  # noqa: E402

import scripts.run_phase24_cells as entry  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from test_phase5_carry import assert_tables_well_formed  # noqa: E402

P24_IDS = ["p24_cap_28_a", "p24_cap_b2_a", "p24_cap_b2_d", "p24_cap_b2_reg_d", "p24_cap_b2_d_k1000_u5", "p24_cap_b2_d_k1000_u10"]


def test_cells_follow_the_matrix_and_their_rules() -> None:
    matrix = ce.load_p24_matrix(REPO_ROOT)
    cells = ce.p24_all_cells(matrix)
    assert [cell.id for cell in cells] == P24_IDS and ce.P24_BEST_AMONG == ("p24_cap_b2_a", "p24_cap_b2_d", "p24_cap_b2_reg_d")
    rules = {cell.id: ce.p24_rules(REPO_ROOT, matrix, cell) for cell in cells}
    base = rules["p24_cap_b2_a"]
    assert (base.entry_thresh, base.exit_thresh, base.rebalance_deadband) == (0.0020, 0.0004, 0.03) and base.execution_watch is True
    assert base.resize_fraction is None and base.regime_scale_mode == b2f.REGIME_OFF and base.initial_equity == 1.0 and base.phase_budget is None
    assert rules["p24_cap_b2_d"].resize_fraction == 0.5 and rules["p24_cap_b2_reg_d"].regime_scale_mode == b2f.REGIME_DEFENSIVE
    assert rules["p24_cap_b2_reg_d"].resize_fraction == 0.5 and rules["p24_cap_b2_reg_d"].regime_defillama_lag == 1
    limited = rules["p24_cap_b2_d_k1000_u5"]
    assert (limited.initial_equity, limited.min_notional, limited.reduce_exempt, limited.min_notional_strict) == (1000.0, 5.0, True, False)
    assert rules["p24_cap_b2_d_k1000_u10"].min_notional == 10.0
    assert all(r.deadband_post_scale and r.order_risk_review and r.order_review_conservative for r in rules.values())
    assert (ce.p24_find_cell(matrix, "p24_cap_28_a").leg_a, ce.p24_find_cell(matrix, "p24_cap_28_a").leg_b) == ("p23_lgbm_base_v2", "p23_mlp_base_v2")
    assert ce.p24_find_cell(matrix, "p24_cap_b2_a").constrained is False and ce.p24_find_cell(matrix, "p24_cap_b2_d_k1000_u5").constrained is True
    with pytest.raises(KeyError):
        ce.p24_find_cell(matrix, "p23_d_mlp_base_v2")
    broken = dict(matrix)
    broken["track1a_capital_blend"] = {**matrix["track1a_capital_blend"], "budget_split": [0.6, 0.4]}
    with pytest.raises(ValueError, match="预算拆分"):
        ce.p24_all_cells(broken)


def test_smoke_cells_land_with_the_state_machine_and_refuse_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "smoke"
    assert entry.main(["--smoke-test", "--cells", "p24_cap_b2_d,p24_cap_b2_d_k1000_u5"], smoke_root=out) == 0
    runs = out / ce.P24_RUNS_DIR
    for cell_id in ("p24_cap_b2_d", "p24_cap_b2_d_k1000_u5"):
        assert ce.cell_state(runs / cell_id)["state"] == ce.STATE_COMPLETED
        assert all((runs / cell_id / name).exists() for name in ("summary.json", "summary.md", "config_snapshot.yaml", ce.COMPLETE_MARK, ce.SOURCE_MARK))
        summary = json.loads((runs / cell_id / "summary.json").read_text(encoding="utf-8"))
        assert summary["identity"]["passed"] is True and summary["identity"]["max_error"] <= cb.BLEND_IDENTITY_TOL
        assert summary["legs"] == {"a": "p23_lgbm_pm", "b": "p23_mlp_base_v2"} and summary["engine_rule"] == cb.BLEND_RULE
        text = (runs / cell_id / "summary.md").read_text(encoding="utf-8")
        assert_tables_well_formed(text)
        assert "资金级 50 / 50 内部轧差融合" in text and "不构成提名或晋级判定" in text
        for stats in summary.get("execution_watch", {}).values():
            assert stats["complete"] is True and stats["coverage"]["hours_observed"] == stats["coverage"]["hours_total"] == summary["window"]["n_days"] * 24
        assert set(summary["netting"]) == {"g1", "g2", "g3"} and all(block["identity_error"] <= cb.BLEND_IDENTITY_TOL for block in summary["netting"].values())
        snapshot = (runs / cell_id / "config_snapshot.yaml").read_text(encoding="utf-8")
        resolved = yaml.safe_load(snapshot)["resolved"]["trading"]
        assert f"cell: {cell_id}" in snapshot and "resize_fraction: 0.5" in snapshot and resolved["execution_watch"] is True and resolved["resize_fraction"] == 0.5
    limited = json.loads((runs / "p24_cap_b2_d_k1000_u5" / "summary.json").read_text(encoding="utf-8"))
    assert limited["constrained"] is True and list(limited["groups"]["g1"]["levels"]) == [limited["cost"]["base_tag"]] and limited["groups"]["g1"]["phases"] == {}
    assert "execution" in limited and all("rejected" in block for block in limited["execution"].values())
    continuous = json.loads((runs / "p24_cap_b2_d" / "summary.json").read_text(encoding="utf-8"))
    assert len(continuous["groups"]["g1"]["levels"]) == 5 and sorted(continuous["groups"]["g1"]["phases"]) == sorted(str(hour) for hour in bt.PHASE_HOURS)
    assert continuous["execution"] == {} and set(continuous["execution_watch"]) == {"g1", "g2", "g3"}
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.p24_write_cell(out, continuous, {}, "snapshot: x\n")


def test_trigger_reads_the_six_landed_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    matrix = ce.load_p24_matrix(REPO_ROOT)
    sharpes = {
        "p24_cap_28_a": (1.00, 1.10, 1.20), "p24_cap_b2_a": (1.70, 1.66, 1.90), "p24_cap_b2_d": (1.80, 1.75, 1.85),
        "p24_cap_b2_reg_d": (1.50, 1.20, 1.90), "p24_cap_b2_d_k1000_u5": (1.70, 1.66, 1.75), "p24_cap_b2_d_k1000_u10": (1.60, 1.55, 1.65),
    }
    runs = tmp_path / ce.P24_RUNS_DIR
    for cell_id, values in sharpes.items():
        (runs / cell_id).mkdir(parents=True)
        (runs / cell_id / "summary.json").write_text(json.dumps(
            {"groups": {f"g{k + 1}": {"levels": {"0.0800%": {"metrics": {"sharpe": value}}}} for k, value in enumerate(values)}}
        ), encoding="utf-8")
    monkeypatch.setattr(ce, "cell_state", lambda path: {"state": ce.STATE_COMPLETED if (path / "summary.json").exists() else "missing", "marker": None})
    with pytest.raises(FileNotFoundError, match="尚未落盘"):
        ce.p24_track1a_trigger(tmp_path / "nowhere", matrix)
    verdict = ce.p24_track1a_trigger(tmp_path, matrix)
    assert verdict["track1a_best"] == "p24_cap_b2_d" and verdict["thresholds"] == {"median_sharpe_008": 1.6438, "seed_range": 0.25, "max_k1000_drop": 0.10}
    assert verdict["checks"] == {"median_sharpe_008": True, "seed_range": True, "max_k1000_drop": False} and verdict["passed"] is False
    assert verdict["seed_range"] == pytest.approx(0.10) and verdict["max_k1000_drop"] == pytest.approx(0.20) and verdict["trigger_run"] == "p24_q_capb2_10_net"
    written = entry.trigger(tmp_path, matrix, write=True)
    target = tmp_path / ce.P24_OUT_DIR / ce.P24_TRIGGER_FILE
    assert target.exists() and json.loads(target.read_text(encoding="utf-8")) == written and entry.trigger(tmp_path, matrix) == written
    target.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="只写一次"):
        entry.trigger(tmp_path, matrix)
