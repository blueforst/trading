"""阶段十六 · 换手归因与交易成本感知训练（docs/PHASE16_COST_AWARE_SPEC.md；任务书 Step 1 / Step 2）。

一、默认关闭：``trading.no_reversal`` 只改状态机的两个反手分支，其余分支与阶段十五及以前逐位相同；
二、只读决策追踪不改任何交易，逐合约的账户级约束标记与「流水线前后权重是否逐位相等」一致；
三、成交数量的精确口径（全平之后精确归零）、拆腿恒等式、持仓段与账本的净损益恒等式、触发归因的标签树；
四、不反手对照：没有反手成交、反手处改为 ``exit_flip``、配对统计自洽；
五、对账（先对账再看归因）：篡改入库汇总即拒绝；封存断言；
六、伪造一套已入库的源运行与对照运行，诊断脚本与横向对比入口走完整条链路；拒绝缺失输入；已入库报告复现。
"""
from __future__ import annotations

import copy
import dataclasses
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase10_ai_r15 as T10
from src.config import DEV_SEALED_FROM, REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p16 as cp
from src.indep_ai import pipeline as ai
from src.indep_ai import turnover as tv
from src.indep_ai import universe as un

HOUR = timedelta(hours=1)
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
D = 0.03  # rebalance_deadband


# ======================================================================================
# 冒烟世界：合成面板 + 合成样本外预测，一条原账本与一条不反手对照账本（模块内共享）
# ======================================================================================
@pytest.fixture(scope="module")
def smoke() -> SimpleNamespace:
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((AI_DIR / "p16_nr_m0.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=7)
    rules = dataclasses.replace(params.rules, no_reversal=False)
    cost = params.cost.levels[params.cost.base_tag]
    trace: list[tuple] = []
    original = bt.run_backtest(dense, pools, preds, rules, cost, start=world.oos_start, end=world.oos_end, decision_trace=trace)
    control = bt.run_backtest(dense, pools, preds, dataclasses.replace(rules, no_reversal=True), cost, start=world.oos_start, end=world.oos_end)
    return SimpleNamespace(params=params, dense=dense, pools=pools, preds=preds, rules=rules, cost=cost, original=original, control=control)


# ======================================================================================
# 一、默认关闭与字段位置
# ======================================================================================
def test_no_reversal_defaults_off_and_only_touches_the_two_reverse_branches():
    rules = bt.TradingRules()
    names = [field.name for field in dataclasses.fields(bt.TradingRules)]
    assert rules.no_reversal is False and bt.PHASE16_TRADING_KEYS == ("no_reversal",) and names.index("no_reversal") == names.index("calibration") - 1
    assert names[-11:] == [*names[names.index("no_reversal") + 1 : names.index("no_reversal") + 12]]  # 插在 calibration 之前，旧测试依赖的倒数位置不变
    with pytest.raises(ValueError, match="no_reversal"):
        bt.TradingRules(no_reversal=True)  # 不反手对照只在阶段十映射（phase10）下有意义
    on, off = bt.TradingRules(signal_mode=bt.CS_DEMEAN, no_reversal=True), bt.TradingRules(signal_mode=bt.CS_DEMEAN)
    assert on.phase10 and on.phase16 and not off.phase16 and not rules.phase16
    assert bt.decide_target(0.05, -0.01, 0.06, on) == (0.0, bt.EXIT_FLIP) and bt.decide_target(-0.05, 0.01, 0.06, on) == (0.0, bt.EXIT_FLIP)
    assert bt.decide_target(0.05, -0.01, 0.06, off) == (-0.06, bt.REVERSE) and bt.decide_target(-0.05, 0.01, 0.06, off) == (0.06, bt.REVERSE)
    for state, score, base, expected in ((0.0, 0.01, 0.06, (0.06, bt.OPEN)), (0.0, 0.0, 0.06, (0.0, bt.STAY)), (0.05, 0.0001, 0.06, (0.0, bt.EXIT)),
                                    (0.05, 0.001, 0.06, (0.05, bt.HOLD)), (0.05, 0.01, 0.10, (0.10, bt.RESIZE)), (-0.05, -0.01, 0.10, (-0.10, bt.RESIZE))):
        assert bt.decide_target(state, score, base, on) == bt.decide_target(state, score, base, off) == expected


def test_phase16_control_config_only_flips_the_one_switch_and_the_seal_stays_declared():
    source = yaml.safe_load((AI_DIR / "p14_g2_p.yaml").read_text(encoding="utf-8"))
    control = yaml.safe_load((AI_DIR / "p16_nr_m0.yaml").read_text(encoding="utf-8"))
    mine = T10.flat_config({key: value for key, value in control.items() if key != "run"})
    theirs = T10.flat_config({key: value for key, value in source.items() if key != "run"})
    assert set(mine) - set(theirs) == {"trading.no_reversal"} and {key: value for key, value in mine.items() if key != "trading.no_reversal"} == theirs
    assert mine["trading.no_reversal"] is True and "no_reversal" not in source["trading"] and control["data"]["sealed_from"] == "2026-06-01 00:00:00"
    assert control["run"]["name"] == "p16_nr_m0" and control["run"]["reuse_manifest"]["dir"] == "outputs/p14_g2_p"
    assert set(control["run"]["reuse_manifest"]["sha256"]) == {"predictions_g1.parquet", "predictions_g2.parquet", "predictions_g3.parquet", "config_snapshot.yaml", "summary.json"}
    params = ai.load_params(control)
    assert params.rules.no_reversal and "不反手对照（状态机的反手改为只平旧仓，下一次决策按原规则重新判断）" in params.config_line()
    assert "不反手" not in ai.load_params(source).config_line()
    for code in ("g2_0", "m2", "a1"):
        assert ai.load_params(yaml.safe_load((AI_DIR / f"p16_nr_{code}.yaml").read_text(encoding="utf-8"))).rules.no_reversal


# ======================================================================================
# 二、只读决策追踪
# ======================================================================================
@pytest.mark.slow
def test_decision_trace_is_read_only_and_its_constraint_flags_are_exact(smoke: SimpleNamespace):
    plain = bt.run_backtest(smoke.dense, smoke.pools, smoke.preds, smoke.rules, smoke.cost, start=smoke.original.start, end=smoke.original.end)
    assert plain.decision_trace is None and plain.fills.equals(smoke.original.fills) and plain.ledger.equals(smoke.original.ledger)
    assert plain.pnl == smoke.original.pnl and plain.counts == smoke.original.counts and plain.identity_error == smoke.original.identity_error
    trace = smoke.original.decision_trace
    assert trace is not None and trace.columns == list(bt.DECISION_TRACE_SCHEMA) and trace["hour_idx"].is_sorted()
    scaled = (pl.col("acct_net") | pl.col("acct_vol") | pl.col("acct_gross")).alias("scaled")
    for frame, before, after in ((trace.filter(pl.col("has_score")), "raw_weight", "final_weight"), (trace.filter(pl.col("final_kind") == bt.KEPT), "book_weight", "final_weight")):
        marked = frame.select(scaled, (pl.col(after) != pl.col(before)).alias("changed"))
        assert (marked["scaled"] == marked["changed"]).all()
    orders = trace.filter(pl.col("order").is_not_null())
    assert set(orders["order"].unique().to_list()) <= {bt.OPEN, bt.REVERSE, bt.EXIT, bt.EXIT_POOL, bt.RESIZE}
    assert trace.filter(pl.col("order").is_null()).filter(pl.col("final_kind").is_in([bt.OPEN, bt.REVERSE, bt.EXIT, bt.EXIT_POOL])).height == 0


def test_map_targets_stages_are_off_by_default_and_exact_when_requested():
    initial = {0: 0.15, 1: -0.05, 2: 0.0}
    rules = bt.TradingRules(net_exposure_cap=0.05, max_gross_leverage=0.5)
    flat: list[float] = [1.0] * 40
    base, info = bt.map_targets(initial, rules=rules, day_equity=flat)
    stages: dict[int, tuple[bool, bool, bool]] = {}
    again, info2 = bt.map_targets(initial, rules=rules, day_equity=flat, stages=stages)
    assert again == base and info2 == info and stages == {0: (True, False, False), 1: (False, False, False), 2: (False, False, False)}  # 净敞口上限只缩重侧
    waves = [1.0 + 0.05 * (-1) ** k for k in range(40)]  # 日收益在 ±10% 之间摆动 → s_vol 落到下限 0.25
    stages = {}
    volatile, info3 = bt.map_targets(initial, rules=bt.TradingRules(net_exposure_cap=0.05, portfolio_vol_target_ann=0.15), day_equity=waves, stages=stages)
    assert info3["s_vol"] == 0.25 and stages[0][:2] == (True, True) and stages[1] == (False, True, False) and stages[2] == (False, False, False)
    assert volatile[1] == pytest.approx(-0.0125) and bt.map_targets({0: 0.15}, rules=bt.TradingRules(), day_equity=flat, stages=None)[0] == {0: 0.15}


# ======================================================================================
# 三、数量口径、拆腿、持仓段、触发归因
# ======================================================================================
def _fills(rows: list[tuple[str, float, float]], start: datetime = datetime(2024, 8, 1, tzinfo=UTC)) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "time": [start + k * HOUR for k in range(len(rows))], "symbol": ["X/USDT:USDT"] * len(rows), "kind": [row[0] for row in rows],
            "price": [row[1] for row in rows], "qty_delta": [row[2] for row in rows], "notional": [row[1] * row[2] for row in rows],
            "fee_rate": [0.0008] * len(rows), "fee": [abs(row[1] * row[2]) * 0.0008 for row in rows], "weight": [0.05] * len(rows), "priced_by": ["open"] * len(rows),
        },
        schema=bt.FILL_SCHEMA,
    )


def test_fill_quantities_reset_exactly_after_exits_and_refuse_inconsistent_ledgers():
    fills = _fills([("open", 10.0, 0.1), ("reverse", 12.0, -0.3), ("exit", 11.0, 0.2), ("open", 11.0, 0.5)])
    before, after = bt.fill_quantities(fills)
    assert after[1] == -0.19999999999999998 and before[2] == after[1]  # 反手后的数量与回测器的目标差一个 ulp
    assert after[2] == 0.0 and before[3] == 0.0  # 全平之后精确归零（按增量累加会留下 2.8e-17 的残渣）
    naive = 0.0
    for delta in fills["qty_delta"].to_list()[:3]:
        naive += delta
    assert naive != 0.0 and abs(naive) < 1e-16
    realized = bt.fill_realized_pnl(fills)
    assert realized[0] == 0.0 and realized[1] == pytest.approx(0.2) and realized[2] == pytest.approx(0.2) and realized[3] == 0.0
    assert bt.fill_quantities(_fills([]))[0].size == 0 and bt.fill_realized_pnl(_fills([])).size == 0
    with pytest.raises(ValueError, match="从空仓建仓"):
        bt.fill_quantities(_fills([("open", 10.0, 0.1), ("open", 10.0, 0.1)]))
    with pytest.raises(ValueError, match="对不上"):
        bt.fill_quantities(_fills([("open", 10.0, 0.1), ("exit", 10.0, 0.05)]))


@pytest.mark.slow
def test_split_legs_split_a_reversal_into_two_legs_and_keep_the_identities(smoke: SimpleNamespace):
    fills = smoke.original.fills
    legs = tv.split_legs(fills)
    n_reverse = int((fills["kind"] == bt.REVERSE).sum())
    assert legs.height == fills.height + n_reverse and legs.columns == list(tv.LEG_SCHEMA)
    for column, mine in (("leg_notional", np.abs(fills["notional"].to_numpy())), ("leg_fee", fills["fee"].to_numpy()), ("leg_realized", bt.fill_realized_pnl(fills))):
        assert float(legs[column].sum()) == pytest.approx(float(mine.sum()), rel=1e-12, abs=1e-15)
    assert (legs.filter(pl.col("leg") == tv.LEG_OPEN)["leg_realized"] == 0.0).all()
    sizes = legs.group_by("fill_idx").agg(pl.len().alias("n"), pl.col("kind").first())
    assert sizes.filter(pl.col("n") == 2).height == n_reverse and set(sizes.filter(pl.col("n") == 2)["kind"].to_list()) == {bt.REVERSE}
    rev = legs.filter(pl.col("kind") == bt.REVERSE).sort("fill_idx", "leg")
    assert (rev.filter(pl.col("leg") == tv.LEG_CLOSE)["direction"].to_list() == [-value for value in rev.filter(pl.col("leg") == tv.LEG_OPEN)["direction"].to_list()])
    hand = tv.split_legs(_fills([("open", 10.0, 0.1), ("resize", 10.0, 0.05), ("reverse", 12.0, -0.45), ("exit", 11.0, 0.3)]))
    assert hand["leg"].to_list() == ["open", "open", "close", "open", "close"]
    assert hand["leg_notional"].to_list()[:4] == pytest.approx([1.0, 0.5, 0.15 * 12.0, 5.4 - 0.15 * 12.0]) and hand["leg_realized"].to_list() == pytest.approx([0.0, 0.0, 0.3, 0.0, 0.3])
    assert tv.split_legs(_fills([])).height == 0


@pytest.mark.slow
def test_holding_episodes_sum_to_the_ledger_and_cut_exactly(smoke: SimpleNamespace):
    for result in (smoke.original, smoke.control):
        episodes = tv.holding_episodes(smoke.dense, result.fills)
        assert abs(float(episodes["net_pnl"].sum()) - result.pnl["net"]) < 1e-12
        for column, key in (("price_pnl", "sum_price_pnl"), ("funding", "sum_funding"), ("fees", "sum_fees")):
            assert abs(float(episodes[column].sum()) - result.pnl[key]) < 1e-12
        kinds = result.fills["kind"]
        assert episodes.height == int((kinds == bt.OPEN).sum()) + int((kinds == bt.REVERSE).sum())
        assert int(episodes["exit_time"].is_null().sum()) == result.counts["n_open_end"] and (episodes["holding_hours"] >= 1.0).all()
        assert set(episodes["entry_kind"]) <= {bt.OPEN, bt.REVERSE} and episodes.columns == list(tv.EPISODE_SCHEMA)
    assert tv.holding_episodes(smoke.dense, _fills([])).height == 0


def _leg(kind: str, leg: str = "close", **fields: Any) -> dict[str, Any]:
    row = {
        "kind": kind, "leg": leg, "decision_hour": 10, "raw_kind": "hold", "filter_action": None, "state_weight": 0.05, "prev_target": 0.05, "w_base": 0.05,
        "prev_w_base": 0.05, "acct_net": False, "acct_vol": False, "acct_gross": False,
    }
    row.update(fields)
    return row


def _classify(rows: list[dict[str, Any]]) -> list[str]:
    types = {name: pl.Boolean if name.startswith("acct_") else pl.String if name in ("kind", "leg", "raw_kind", "filter_action") else pl.Float64 for name in rows[0]}
    types["decision_hour"] = pl.Int64
    return tv.classify_legs(pl.DataFrame(rows, schema=types), deadband=D)["trigger"].to_list()


def test_classify_legs_follows_the_registered_label_tree():
    labels = _classify([
        _leg(bt.OPEN, "open"), _leg(bt.EXIT), _leg(bt.EXIT, filter_action=bt.DEGRADE_REVERSE), _leg(bt.EXIT_FLIP), _leg(bt.REVERSE, "close"), _leg(bt.REVERSE, "open"),
        _leg(bt.EXIT_POOL), _leg(bt.STALE_CLOSE, decision_hour=None), _leg(bt.RESIZE, raw_kind=bt.RESIZE, prev_w_base=0.0), _leg(bt.RESIZE, raw_kind=bt.RESIZE, state_weight=0.0),
        _leg(bt.RESIZE, raw_kind=bt.RESIZE, prev_w_base=0.0, state_weight=0.0), _leg(bt.RESIZE, raw_kind=bt.RESIZE), _leg(bt.RESIZE, acct_vol=True),
        _leg(bt.RESIZE, state_weight=0.1), _leg(bt.RESIZE, acct_net=True, acct_gross=True, state_weight=0.1), _leg(bt.RESIZE), _leg(bt.RESIZE, decision_hour=None), _leg("mystery"),
    ])
    assert labels == [
        tv.T_OPEN, tv.T_EXIT, tv.T_EXIT_FILTER, tv.T_EXIT_FLIP, tv.T_REVERSE_CLOSE, tv.T_REVERSE_OPEN, tv.T_EXIT_POOL, tv.T_STALE, tv.T_RESIZE_STATE, tv.T_RESIZE_DRIFT,
        tv.T_RESIZE_BOTH, tv.T_RESIZE_OTHER, tv.T_RESIZE_ACCOUNT.format(causes="组合波动缩放"), tv.T_RESIZE_DRIFT_ONLY,
        tv.T_RESIZE_MULTI.format(causes="净敞口上限 + 总杠杆上限"), tv.T_RESIZE_UNKNOWN, tv.T_RESIZE_UNKNOWN, tv.T_UNMATCHED,
    ]
    assert [tv.group_of(label) for label in labels] == [
        tv.G_ACTIVE, tv.G_ACTIVE, tv.G_FORCED, tv.G_FORCED, tv.G_ACTIVE, tv.G_ACTIVE, tv.G_FORCED, tv.G_FORCED, tv.G_ACTIVE, tv.G_ACTIVE, tv.G_MULTI, tv.G_ACTIVE,
        tv.G_ACCOUNT, tv.G_ACTIVE, tv.G_MULTI, tv.G_UNKNOWN, tv.G_UNKNOWN, tv.G_UNKNOWN,
    ]


@pytest.mark.slow
def test_attach_decisions_and_aggregate_are_consistent_on_the_smoke_ledger(smoke: SimpleNamespace):
    legs = tv.classify_legs(tv.attach_decisions(tv.split_legs(smoke.original.fills), smoke.original.decision_trace, smoke.dense), deadband=D)
    block = tv.aggregate(legs, smoke.original.fills, deadband=D)
    assert block["n_label_mismatch"] == 0 and block["n_unmatched"] == 0 and all(value < 1e-12 for value in block["identity"].values())
    assert set(block["by_group"]) <= {tv.G_ACTIVE, tv.G_ACCOUNT, tv.G_MULTI, tv.G_FORCED, tv.G_UNKNOWN}
    assert sum(item["fees"] for item in block["by_group"].values()) == pytest.approx(block["fees"], rel=1e-12)
    assert sum(item["fees"] for item in block["by_trigger"].values()) == pytest.approx(block["fees"], rel=1e-12)
    stale = legs.filter(pl.col("kind") == bt.STALE_CLOSE)
    assert stale.height == int((smoke.original.fills["kind"] == bt.STALE_CLOSE).sum()) and stale["decision_hour"].null_count() == stale.height
    assert legs.filter(pl.col("label_ok").is_null()).height == legs.filter(pl.col("decision_hour").is_null()).height
    assert (legs.filter(pl.col("trigger") == tv.T_RESIZE_STATE)["wbase_change"].abs() > D).all()
    assert legs.filter(pl.col("kind") == bt.RESIZE).filter(pl.col("trigger") == tv.T_RESIZE_OTHER).height > 0


# ======================================================================================
# 四、不反手对照
# ======================================================================================
@pytest.mark.slow
def test_no_reversal_control_closes_first_and_rejudges_at_the_next_decision(smoke: SimpleNamespace):
    original, control = smoke.original, smoke.control
    flips = control.fills.filter(pl.col("kind") == bt.EXIT_FLIP)
    assert flips.height > 0 and control.fills.filter(pl.col("kind") == bt.REVERSE).height == 0
    assert control.no_reversal == {"n_exit_flip": flips.height, "rule": bt.NO_REVERSAL_RULE} and original.no_reversal is None
    first = flips.group_by("symbol").agg(pl.col("time").min())
    reversals = original.fills.filter(pl.col("kind") == bt.REVERSE).select("symbol", "time")
    assert first.join(reversals, on=["symbol", "time"], how="inner").height == first.height  # 每个合约的第一次转平仓与原账本的反手同一时点
    before, after = bt.fill_quantities(control.fills)
    for k in np.flatnonzero(control.fills["kind"].to_numpy() == bt.EXIT_FLIP):
        assert before[k] != 0.0 and after[k] == 0.0  # 转平仓之后数量精确为 0：下一次决策读到空仓
    pair = tv.compare_control(smoke.dense, original, control)
    delta = pair["delta_control_minus_original"]
    assert delta["fees"] == pytest.approx(pair["control"]["fees"] - pair["original"]["fees"]) and delta["net_pnl"] == pytest.approx(pair["control"]["net_pnl"] - pair["original"]["net_pnl"])
    assert pair["original"]["net_pnl"] == pytest.approx(original.pnl["net"]) and 0 <= pair["n_reopened_within"] <= pair["n_reversal_legs"] == int((original.fills["kind"] == bt.REVERSE).sum())
    assert pair["avoided"] >= 0.0 and pair["missed"] >= 0.0 and pair["control"]["by_kind"].get(bt.EXIT_FLIP, 0) == flips.height and bt.REVERSE not in pair["control"]["by_kind"]
    assert pair["control"]["max_drawdown_daily"] <= 0.0 and pair["reopen_hours"] == tv.REOPEN_HOURS == 24


# ======================================================================================
# 五、对账与封存
# ======================================================================================
def test_reconcile_passes_on_an_untampered_level_and_refuses_tampering(smoke: SimpleNamespace, tmp_path: Path):
    level = bt.evaluate(smoke.original, btc_ret={}, with_series=True)
    bare = tv.reconcile(smoke.original, level, fills=None, ledger=None)
    assert bare["passed"] and bare["n_checks"] >= 15 and bare["missing"] == [f"fills（{smoke.original.fills.height} 笔成交只有重放）", "ledger（逐小时权益只有重放）"]
    bad = copy.deepcopy(level)
    bad["pnl"]["sum_fees"] += 1e-6
    refused = tv.reconcile(smoke.original, bad, fills=None, ledger=None)
    assert not refused["passed"] and not refused["checks"]["pnl.sum_fees"]["ok"] and refused["checks"]["pnl.sum_fees"]["abs_diff"] == pytest.approx(1e-6)
    smoke.original.fills.write_csv(tmp_path / "fills_base_g1.csv")
    smoke.original.ledger.write_csv(tmp_path / "ledger_base_g1.csv")
    local = tv.read_local_details(tmp_path, "g1")
    full = tv.reconcile(smoke.original, level, fills=local[0], ledger=local[1])
    assert full["passed"] and full["missing"] == [] and full["n_checks"] >= bare["n_checks"] + 6
    assert tv.read_local_details(tmp_path, "g2") == (None, None)
    tampered = local[0].with_columns((pl.col("fee") * 1.001).alias("fee"))
    assert not tv.reconcile(smoke.original, level, fills=tampered, ledger=local[1])["passed"]
    assert not tv.reconcile(smoke.original, level, fills=local[0].head(3), ledger=local[1])["passed"]
    assert not tv.reconcile(smoke.original, level, fills=local[0], ledger=local[1].head(10))["passed"]


def test_load_dense_asserts_the_seal(monkeypatch: pytest.MonkeyPatch):
    frame = pl.DataFrame({"timestamp": [DEV_SEALED_FROM - HOUR, DEV_SEALED_FROM], "symbol": ["A", "A"]})
    monkeypatch.setattr(tv, "read_panel", lambda *args, **kwargs: frame)
    with pytest.raises(ValueError):
        tv.load_dense("unused", DEV_SEALED_FROM - timedelta(days=1), DEV_SEALED_FROM, sealed_from=DEV_SEALED_FROM)


# ======================================================================================
# 六、伪造一套已入库的运行：诊断脚本 + 横向对比入口 + 拒绝 + 已入库报告复现
# ======================================================================================
def _fabricated_tree(tmp_path: Path) -> Path:
    from scripts import diagnose_phase16_turnover as dg

    (tmp_path / "configs" / "indep_ai").mkdir(parents=True)
    shutil.copy(AI_DIR / "p16_nr_m0.yaml", tmp_path / "configs" / "indep_ai" / "p16_nr_m0.yaml")
    dg.smoke(tmp_path)
    fake = tmp_path / dg.SMOKE_DIR
    detail = json_loads((fake / tv.OUT_DIR / tv.DETAIL_NAME).read_text(encoding="utf-8"))
    control = json_loads((fake / tv.OUT_DIR / tv.CONTROL_NAME).read_text(encoding="utf-8"))
    for run in cp.TURNOVER_RUNS:
        detail["runs"][run["run_id"]], detail["position_episodes_check"][run["run_id"]] = detail["runs"][dg.SMOKE_SOURCE], detail["position_episodes_check"][dg.SMOKE_SOURCE]
        control["runs"][run["run_id"]] = control["runs"][dg.SMOKE_SOURCE]
    (fake / tv.OUT_DIR / tv.DETAIL_NAME).write_text(json_dumps(detail), encoding="utf-8")
    (fake / tv.OUT_DIR / tv.CONTROL_NAME).write_text(json_dumps(control), encoding="utf-8")
    return fake


json_loads, json_dumps = json.loads, lambda payload: json.dumps(payload, ensure_ascii=False)


@pytest.fixture(scope="module")
def fabricated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _fabricated_tree(tmp_path_factory.mktemp("p16_tree"))


def _assert_tables_well_formed(markdown: str) -> None:
    block: list[int] = []
    for line in markdown.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line.count("|"))
        elif block:
            assert len(set(block)) == 1, block
            block = []


def _assert_turnover_rebuild_matches(root: Path) -> None:
    landed = json_loads((root / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.json").read_text(encoding="utf-8"))
    rebuilt = cp.build_turnover_report(root, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"]["status"], gate_1_note=landed["gate_1"]["note"])
    assert landed == rebuilt and (root / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.md").read_text(encoding="utf-8") == cp.render_turnover_markdown(rebuilt)


@pytest.mark.slow
def test_turnover_diagnosis_and_report_run_on_the_fabricated_tree(fabricated: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import compare_phase16 as cli
    from scripts import diagnose_phase16_turnover as dg

    detail = json_loads((fabricated / tv.OUT_DIR / tv.DETAIL_NAME).read_text(encoding="utf-8"))
    control = json_loads((fabricated / tv.OUT_DIR / tv.CONTROL_NAME).read_text(encoding="utf-8"))
    for run in cp.TURNOVER_RUNS:
        block = detail["runs"][run["run_id"]]
        assert block["config_line"] and all(item["reconciliation"]["passed"] and item["reconciliation"]["n_checks"] >= 20 for item in block["groups"].values())
        assert all(item["passed"] for pair in control["runs"][run["run_id"]]["groups"].values() for item in (pair["control_reconciliation"],))
    assert cli.main(["--only", "turnover", "--root", str(fabricated), "--gate-1", "passed", "--gate-1-note", "pytest 通过"]) == 0
    data = json_loads((fabricated / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.json").read_text(encoding="utf-8"))
    markdown = (fabricated / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.md").read_text(encoding="utf-8")
    assert data["gate_1"] == {"status": "passed", "note": "pytest 通过"} and "Gate 1（调用方如实告知）：passed——pytest 通过" in markdown
    assert markdown.startswith("# Step 1 · 换手归因：手续费花在哪\n") and "窗口性质：历史研究对照窗" in markdown
    assert ("⚠ 主成本不是来自可避免的主动反手 / 同向调仓" in markdown) != data["verdict"]["pooled_avoidable_dominates"]
    for section in ("## 一、一页结论", "## 二、按成交动作拆账", "## 三、触发原因明细", "## 四、五组归因与账户级约束", "## 五、纯规则不反手对照", "## 六、对账", "## 七、口径说明"):
        assert section in markdown
    assert "E:" not in markdown and "outputs/p13a_dev_panels/panel" in markdown  # 入库报告里不出现本机绝对路径
    _assert_tables_well_formed(markdown)
    for item in data["verdict"]["per_run"].values():
        shares = item["shares"]
        assert item["largest"] == max(("open", "exit", "reverse", "resize", "forced"), key=lambda key: shares[key])
        assert item["avoidable_dominates"] == (shares["reverse"] + shares["resize"] > shares["open"] + shares["exit"])
    _assert_turnover_rebuild_matches(fabricated)
    printed = capsys.readouterr().out
    assert "一页结论：手续费主要花在" in printed and "不反手对照" in printed
    with pytest.raises(SystemExit):
        dg.main(["--root", str(fabricated)])  # 不给子命令也不给 --smoke-test 即报错


def test_turnover_verdict_branches() -> None:
    pair = {
        "delta_control_minus_original": {"fees": -0.1, "pre_fee_pnl": 0.0, "net_pnl": 0.0}, "avoided": 0.3, "missed": 0.2, "n_reversal_legs": 5, "n_reopened_within": 2,
        "original": {"fees": 1.0},
    }

    def groups(reverse: tuple[float, float]) -> dict[str, Any]:
        return {
            f"g{k}": {"fees": 1.0, "by_group": {}, "by_trigger": {tv.T_REVERSE_CLOSE: {"fees": share}, tv.T_OPEN: {"fees": 1.0 - share}}}
            for k, share in enumerate(reverse, start=1)
        }

    detail = {"runs": {"r": {"groups": groups((0.3, 0.4))}}}
    control = {"runs": {"r": {"groups": {"g1": copy.deepcopy(pair), "g2": copy.deepcopy(pair)}}}}
    saved = cp.TURNOVER_RUNS
    cp.TURNOVER_RUNS = ({"code": "X", "run_id": "r", "control": "c", "model": "m"},)
    try:
        verdict = cp.turnover_verdict(detail, control)
        item = verdict["per_run"]["X"]
        assert verdict["pooled_avoidable_dominates"] is False and verdict["pooled_largest"] == "open" and item["largest"] == "open"
        assert item["control"]["fees_delta_pct_median"] == -0.1 and item["control"]["net_delta_signs"] == [0] and item["control"]["n_reversal_legs"] == 10
        assert item["control"]["avoided_sum"] == pytest.approx(0.6) and item["control"]["missed_sum"] == pytest.approx(0.4)
        detail["runs"]["r"]["groups"] = groups((0.6, 0.7))
        control["runs"]["r"]["groups"]["g2"]["delta_control_minus_original"]["net_pnl"] = 0.5
        item = cp.turnover_verdict(detail, control)["per_run"]["X"]
        assert item["avoidable_dominates"] is True and item["largest"] == "reverse" and item["control"]["net_delta_signs"] == [0, 1]
    finally:
        cp.TURNOVER_RUNS = saved


@pytest.mark.slow
def test_turnover_inputs_refuse_missing_or_inconsistent_files(fabricated: Path) -> None:
    from scripts import compare_phase16 as cli

    control_path = fabricated / tv.OUT_DIR / tv.CONTROL_NAME
    saved = control_path.read_text(encoding="utf-8")
    control_path.unlink()
    with pytest.raises(FileNotFoundError, match="turnover_control.json"):
        cp.load_turnover_inputs(fabricated)
    control_path.write_text(saved, encoding="utf-8")
    detail_path = fabricated / tv.OUT_DIR / tv.DETAIL_NAME
    detail = json_loads(detail_path.read_text(encoding="utf-8"))
    detail["runs"].pop("p15_m2_mlp_384")
    detail_path.write_text(json_dumps(detail), encoding="utf-8")
    with pytest.raises(ValueError, match="p15_m2_mlp_384"):
        cp.load_turnover_inputs(fabricated)
    with pytest.raises(FileNotFoundError, match="已入库汇总"):
        cli.main(["--only", "cost-aware", "--root", str(fabricated)])  # Step 2 的报告在 Step 1 的伪造树上如实拒绝：六场不齐，不补算、不猜
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_turnover_report(fabricated, gate_1="green")


def test_landed_turnover_report_is_reproduced_from_the_landed_diagnosis() -> None:
    if not (REPO_ROOT / tv.OUT_DIR / f"{cp.TURNOVER_REPORT}.json").exists():
        pytest.skip("阶段十六 Step 1 的换手归因报告尚未入库")
    _assert_turnover_rebuild_matches(REPO_ROOT)
