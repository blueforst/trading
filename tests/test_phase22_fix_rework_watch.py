"""阶段二十二-FIX 返工批 4 · 08（千 U 执行与缓存）：连续数量路径上的全账户事后敞口观测——未测不填零。

反例（研发团队复验）：工程验收报告里「不受限的格（连续数量）没有超限小时 / 观测小时数全部是 0」不是量出来的——P1-1 的事后敞口观测只住在
离散成交引擎里，连续数量路径从来没有观测过，汇总里的 0 是 ``exposure_watch_stats(None)`` 的缺省值。

修复：默认关闭的 ``trading.execution_watch``。打开时连续数量账本也在**每个撮合小时全部成交之后、资金费结算与盯市之前**量一次净 / 总敞口，
权益分母与离散路径的成交之后复核相同（决策权益；顺延指令在非决策小时成交时取上一小时末的权益）——两条路径同一时点、同一口径。
另记覆盖：窗口内小时数 / 实际量过的 / 因权益不为正没量的；``exposure_watch_stats`` 没观测过时各项记 None，只有全覆盖才说「0 超限小时」。
历史验收报告不改写，勘误另见 docs/PHASE22FIX_ERRATA_01.md。
"""
from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase22_budget as T22B
import test_phase22_execution as T22X
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import execution as ex
from src.indep_ai import pipeline as ai

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
WATCH_COLUMNS = ("i", "net", "gross", "net_cap", "gross_cap", "over_net", "over_gross", "excess_net", "excess_gross", "hours")
START, END = datetime(2021, 3, 1, tzinfo=UTC), datetime(2021, 3, 2, tzinfo=UTC)


def _pools(dense: Any) -> dict:
    """与 test_phase22_execution.run 同一口径的币池。"""
    import test_phase18_order_review as T18

    return T18.make_pools(dense, dense.time_of(dense.close.shape[1] - 1))




def _flip_blocks(days: int) -> dict[int, dict[int, float]]:
    return {day * 24: {j: value * (1 if day % 3 else -1) for j, value in T22X.SCORES.items()} for day in range(days)}  # 开仓、反手、平仓都有


# ======================================================================================
# 一、开关：默认关闭、字段位置、关闭时逐字节不变
# ======================================================================================
def test_the_watch_switch_defaults_off_and_sits_where_no_position_lock_moves() -> None:
    assert bt.TradingRules().execution_watch is False and bt.P22FIX_TRADING_KEYS == ("execution_watch",)
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names.index("execution_watch") + 1 == names.index("phase_budget")  # 排在 P0-C / P0-B 的键之前
    assert names[names.index("min_notional") - 2:names.index("min_notional")] == ["phase_budget", "resize_fraction"]  # 旧的位置锁一个不动
    assert names[names.index("min_notional_strict") + 1] == "decision_hours" and names.index("weak_entry_filter_quantile") == names.index("decision_hours") + 1
    assert names[-8:] == list(bt.PHASE10_TRADING_KEYS)


def test_switch_off_leaves_results_snapshots_and_fingerprints_unchanged() -> None:
    dense = T22X.panel(hours=240)
    off = T22X.run(dense, T22X.preds(), T22X.rules())
    assert off.watch_rows is None and off.watch_coverage is None and off.execution is None
    assert "execution_watch_coverage" not in bt.evaluate(off, btc_ret={})
    replayed = bt.replay(dense, _pools(dense), T22X.preds(), T22X.rules(), {"0.0800%": bt.CostSpec(0.0008, 0.0008)}, base_tag="0.0800%", start=dense.time_of(0), end=dense.time_of(239), btc_ret={}, phases=())
    assert "execution_watch" not in replayed and "execution_watch_coverage" not in replayed
    cfg = yaml.safe_load((AI_DIR / "p21_g03_f03_db06.yaml").read_text(encoding="utf-8"))
    plain, watched_cfg = ai.load_params(cfg), {**cfg, "trading": {**cfg["trading"], "execution_watch": True}}
    on = ai.load_params(watched_cfg)
    assert plain.rules.execution_watch is False and on.rules.execution_watch is True
    resolved = yaml.safe_load(ai.snapshot(watched_cfg, on))["resolved"]["trading"]
    assert resolved["execution_watch"] is True and "execution_watch" not in yaml.safe_load(ai.snapshot(cfg, plain))["resolved"]["trading"]
    world = ai.build_world(ai.smoke_params(plain), smoke=True)
    base = ai.world_fingerprint(world, ai.smoke_params(plain))
    assert ai.world_fingerprint(world, ai.smoke_params(on)) != base and ai.world_fingerprint(world, ai.smoke_params(plain)) == base


# ======================================================================================
# 二、连续路径的观测：同一时点、同一分母；不改任何成交
# ======================================================================================
def test_continuous_watch_observes_every_hour_without_touching_a_single_fill() -> None:
    dense = T22X.panel(hours=480)
    blocks = _flip_blocks(20)
    reference = T22X.run(dense, T22X.preds(blocks), T22X.rules())
    watched = T22X.run(dense, T22X.preds(blocks), T22X.rules(execution_watch=True))
    assert watched.ledger.equals(reference.ledger) and watched.fills.equals(reference.fills) and watched.counts == reference.counts
    assert watched.pnl == reference.pnl and watched.identity_error == reference.identity_error and np.array_equal(watched.equity, reference.equity)
    assert watched.execution is None  # 连续数量：离散成交引擎没有被打开
    assert watched.watch_coverage == {"hours_total": 480, "hours_observed": 480, "hours_skipped": 0}  # 窗口内每个小时都量了
    frame = ex.watch_frame(watched.watch_rows)
    assert frame.columns == list(ex.EXECUTION_WATCH_SCHEMA) and frame.height <= 480
    assert (frame["over_net"] | frame["over_gross"]).all()  # 只有超限的小时有行


def test_continuous_and_discrete_watch_agree_hour_for_hour_at_the_same_point_with_the_same_equity() -> None:
    """同一份预测、同一条成交路径（离散引擎的最小名义取任何订单都过得去的极小值：成交与连续账本逐字节相同），两条路径的逐小时观测逐值相同。"""
    dense = T22X.panel(hours=480)
    blocks = _flip_blocks(20)
    tight = {"max_gross_leverage": 0.35}  # 总名义上限卡在持仓上：价格漂移把旧仓推出限外，两条路径都有几百个超限小时可比
    continuous = T22X.run(dense, T22X.preds(blocks), T22X.rules(execution_watch=True, **tight))
    discrete = T22X.run(dense, T22X.preds(blocks), T22X.rules(min_notional=1e-9, **tight))
    assert discrete.fills.drop("req_qty", "exec_note").equals(continuous.fills) and discrete.ledger.equals(continuous.ledger)
    left, right = ex.watch_frame(continuous.watch_rows), discrete.execution["watch"]
    assert left.columns == right.columns and left.height == right.height and left.height > 0
    assert left.select(WATCH_COLUMNS).equals(right.select(WATCH_COLUMNS))  # 同一小时、同一权益分母量出的净 / 总敞口与越限幅度逐值相同
    assert left["reduce_rejected"].to_list() == right["reduce_rejected"].to_list() and left["frozen"].to_list() == right["frozen"].to_list()
    assert left["reasons"].to_list() == right["reasons"].to_list()
    assert continuous.watch_coverage == {"hours_total": 480, "hours_observed": 480, "hours_skipped": 0}


def test_observe_hour_measures_after_settlement_and_counts_coverage() -> None:
    engine = ex.DiscreteExecution(ex.ExecRules(0.0, None, None, True, False, None, 0.5))  # 只观测：总名义上限 0.5，没有任何离散约束
    positions = T22X.positions(60.0)  # 1 单位 = 10 U，权益 1,000 U：总敞口 0.6 > 0.5
    engine.observe_hour(5, None, positions, 1000.0, lambda j: T22X.PRICE, opened=0, deferred=1, before=(0.6, 0.6))
    engine.observe_hour(6, None, positions, 1000.0, lambda j: T22X.PRICE, opened=1, deferred=0, before=None)  # 结算之前没量到；本小时有一笔新增风险的成交
    engine.observe_hour(7, None, positions, 0.0, lambda j: T22X.PRICE, opened=0, deferred=0, before=None)  # 权益不为正：量不了
    assert [row["hours"] for row in engine.watch] == [1, 2] and [row["i"] for row in engine.watch] == [5, 6]
    first, second = engine.watch
    assert first["over_gross"] is True and first["over_net"] is False and first["excess_gross"] == pytest.approx(100.0) and first["excess_net"] == 0.0
    assert first["reasons"] == ["old_position_over", "frozen_missing_line", "no_new_fill"] and second["reasons"] == ["new_fill_over"]  # 结算之前没超、本小时有新开成交：是新成交把敞口推过了限（不再留空）
    assert engine.coverage == {"hours_total": 3, "hours_observed": 2, "hours_skipped": 1}
    assert engine.counts["n_exposure_watch"] == 2 and engine.counts["n_exposure_watch_gross"] == 2 and engine.counts["longest_exposure_watch_hours"] == 2
    assert engine.events == [] and engine.notes == []  # 只观测：没有任何成交、事件或执行标记


def test_b_path_continuous_watch_matches_the_single_phase_a_path() -> None:
    dense = T22X.panel(hours=480)
    blocks = _flip_blocks(20)
    plain = T22X.run(dense, T22X.preds(blocks), T22X.rules(phase_budget=(0,), **T22B.MAPPED))
    watched = T22X.run(dense, T22X.preds(blocks), T22X.rules(phase_budget=(0,), execution_watch=True, **T22B.MAPPED))
    assert watched.ledger.equals(plain.ledger) and watched.fills.equals(plain.fills) and watched.budget == plain.budget
    single = T22X.run(dense, T22X.preds(blocks), T22X.rules(execution_watch=True, **T22B.MAPPED))
    assert watched.watch_rows == single.watch_rows and watched.watch_coverage == single.watch_coverage


# ======================================================================================
# 三、统计：没观测过不填零；只有全覆盖才说「0 超限小时」
# ======================================================================================
def _rows(*hours: int) -> pl.DataFrame:
    return ex.watch_frame([
        {"i": hour, "timestamp": None, "net": 0.25, "gross": 1.1, "net_cap": 0.2, "gross_cap": 1.0, "over_net": True, "over_gross": True,
         "excess_net": 50.0, "excess_gross": 100.0, "hours": (1, 2, 1)[k], "reduce_rejected": 0, "frozen": 0, "opened": 0, "reasons": ["old_position_over"]}
        for k, hour in enumerate(hours)
    ])


def test_exposure_watch_stats_never_fills_zero_for_an_unobserved_replay() -> None:
    blind = ce.exposure_watch_stats(None)
    assert blind["observed"] is False and blind["complete"] is False and blind["coverage"] is None
    assert all(blind[key] is None for key in ("hours", "hours_net", "hours_gross", "longest_hours", "max_excess", "max_abs_net", "max_gross", "by_reason"))
    full = {"hours_total": 480, "hours_observed": 480, "hours_skipped": 0}
    clean = ce.exposure_watch_stats(ex.watch_frame([]), full)
    assert clean["observed"] is True and clean["complete"] is True and clean["hours"] == 0 and clean["by_reason"] == {}  # 全覆盖、没有事件：才是 0
    partial = ce.exposure_watch_stats(ex.watch_frame([]), {"hours_total": 480, "hours_observed": 477, "hours_skipped": 3})
    assert partial["hours"] == 0 and partial["complete"] is False and partial["coverage"]["hours_skipped"] == 3  # 量过的部分没有事件，但没量完
    legacy = ce.exposure_watch_stats(ex.watch_frame([]))  # 本轮之前落盘的格：没有覆盖登记
    assert legacy["observed"] is True and legacy["complete"] is False and legacy["coverage"] is None
    eventful = ce.exposure_watch_stats(_rows(3, 4, 9), full)
    assert eventful["complete"] is True and eventful["hours"] == 3 and eventful["hours_net"] == 3 and eventful["longest_hours"] == 2
    assert eventful["max_excess"] == 100.0 and eventful["max_abs_net"] == 0.25 and eventful["max_gross"] == 1.1 and eventful["by_reason"] == {"old_position_over": 3}


def test_run_cell_records_the_continuous_watch_only_when_asked_for() -> None:
    rules = T22X.rules()
    assert "execution_watch" not in ce._rules_dict(rules) and ce._rules_dict(dataclasses.replace(rules, execution_watch=True))["execution_watch"] is True


def test_run_cell_keeps_the_watch_of_every_group_on_a_continuous_cell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """连续数量格的接线：每个集成组的观测各记一条（第一版把上一组的覆盖写掉了，只剩最后一组）。世界与重放都换成最小的替身，不读任何真实预测。"""
    from types import SimpleNamespace

    dense = SimpleNamespace(hour_index=lambda stamp: 0 if stamp == START else 23)
    world = SimpleNamespace(dense=dense, oos_start=START, oos_end=END, folds=[object()], btc_ret={}, universe=SimpleNamespace(pools={}), aux=None)
    members = {group: {"rows": np.zeros(2)} for group in ("g1", "g2", "g3")}
    worlds = SimpleNamespace(world=lambda params: world, groups=lambda obj, params, w: (members, tmp_path), prediction_sha={"OBJ": {}}, out_root=tmp_path)
    monkeypatch.setattr(ce, "object_params", lambda root, matrix, obj: SimpleNamespace(cost=SimpleNamespace(levels={"0.0800%": SimpleNamespace(fee_one_way=0.0008)}, base_tag="0.0800%"), shock_top_quantile=0.05))
    monkeypatch.setattr(ce, "object_rules", lambda root, matrix, obj: T22X.rules())
    monkeypatch.setattr(ce, "cell_rules", lambda base, cell, matrix: base)
    monkeypatch.setattr(ce.dg, "predictions_of", lambda w, member: object())
    empty, switches = pl.DataFrame(), []

    def replay(dense: Any, pools: Any, preds: Any, rules: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        switches.append(rules.execution_watch)  # 开关经 rules 传到重放
        level = {"metrics": {"sharpe": 1.0}, "turnover": {"monthly_one_way_turnover": 2.0, "one_way_traded_multiple": 10.0}}
        out: dict[str, Any] = {"levels": {"0.0800%": level}, "phases": {}, "ledger": empty, "fills": empty}
        if rules.execution_watch:
            out["execution_watch"], out["execution_watch_coverage"] = _rows(3, 4), {"hours_total": 24, "hours_observed": 24, "hours_skipped": 0}
        return out

    monkeypatch.setattr(ce.bt, "replay", replay)
    cell = ce.Cell(id="p22_b_obj", path="B", obj="OBJ", capital=1.0, min_notional=None, strict=False, identity=False)
    matrix = {"objects": {"OBJ": {"predictions": "outputs/obj", "rules": "configs/obj.yaml"}}}
    plain, _ = ce.run_cell(tmp_path, matrix, cell, worlds, log=lambda line: None)  # type: ignore[arg-type]
    assert "execution_watch" not in plain and "execution_watch" not in plain["rules"]
    watched, details = ce.run_cell(tmp_path, matrix, cell, worlds, execution_watch=True, log=lambda line: None)  # type: ignore[arg-type]
    assert switches == [False] * 3 + [True] * 3 and plain["groups"].keys() == watched["groups"].keys()
    assert watched["rules"]["execution_watch"] is True and set(watched["execution_watch"]) == {"g1", "g2", "g3"}
    assert all(row["hours"] == 2 and row["longest_hours"] == 2 and row["complete"] is True for row in watched["execution_watch"].values())  # 两条超限小时记录，全覆盖
    assert set(details) == {f"{name}_{group}" for group in members for name in ("ledger", "fills", "execution_watch")}


# ======================================================================================
# 四、只读审计入口：合并只认 78 格齐全、受限格的超限小时与入库逐条比对、勘误由数据生成
# ======================================================================================
def _cell(cell_id: str, path: str, capital: float | None, min_notional: float | None, hours: int) -> dict[str, Any]:
    return {
        "cell": cell_id, "path": path, "object": "OBJ", "capital": capital, "min_notional": min_notional, "constrained": min_notional is not None,
        "identical_to_landed": {"g1": True}, "all_identical": True, "seconds": 1.0,
        "groups": {"g1": {"hours": hours, "hours_net": hours, "hours_gross": 0, "longest_hours": 3, "max_excess": 0.25, "by_reason": {"old_position_over": hours} if hours else {},
                           "coverage": {"hours_total": 48, "hours_observed": 48, "hours_skipped": 0}, "complete": True}},
    }


def test_merge_needs_every_registered_cell_and_renders_the_erratum_from_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from scripts import audit_phase22_execution_watch as audit

    cells = [
        ce.Cell("p22_b_obj", "B", "OBJ"), ce.Cell("p22_a_obj_x", "A", "OBJ", 1000.0, None, identity=True),
        ce.Cell("p22_a_obj_k1000_u5", "A", "OBJ", 1000.0, 5.0), ce.Cell("p22_c_obj", "C", "OBJ"), ce.Cell("p22_c_obj_k1000_u5", "C", "OBJ", 1000.0, 5.0),
    ]
    monkeypatch.setattr(audit.ce, "all_cells", lambda matrix: cells)
    monkeypatch.setattr(audit.ce, "load_matrix", lambda root: {})
    monkeypatch.setitem(audit.VERIFICATION_ROWS, "A · 1,000 U · 最小名义 5 U", (7, 7, 0))  # 验收报告第 6.3 节给这个桶的数字：重放量到的要与它逐个相同
    monkeypatch.setitem(audit.VERIFICATION_RANGES, "C", (4_117, 4_363))  # C / D 报告只给了每档范围
    parts = [
        {"p22_b_obj": _cell("p22_b_obj", "B", None, None, 5), "p22_a_obj_x": _cell("p22_a_obj_x", "A", 1000.0, None, 0)},
        {"p22_a_obj_k1000_u5": _cell("p22_a_obj_k1000_u5", "A", 1000.0, 5.0, 7), "p22_c_obj": _cell("p22_c_obj", "C", None, None, 2)},
        {"p22_c_obj_k1000_u5": _cell("p22_c_obj_k1000_u5", "C", 1000.0, 5.0, 4_300)},
    ]
    with pytest.raises(FileNotFoundError, match="缺 3 个格"):
        audit.merge(tmp_path, parts[:1])
    with pytest.raises(ValueError, match="登记之外的格"):
        audit.merge(tmp_path, [*parts, {"p22_zzz": _cell("p22_zzz", "Z", None, None, 1)}])
    with pytest.raises(ValueError, match="不止一片"):
        audit.merge(tmp_path, [*parts, {"p22_b_obj": _cell("p22_b_obj", "B", None, None, 5)}])
    data = audit.merge(tmp_path, parts)
    assert data["n_cells"] == 5 and data["n_groups"] == 5 and data["all_identical_to_landed"] and data["complete"] and data["all_constrained_match_report"]
    assert set(data["by_bucket"]) == {"B · 连续数量", "A · 连续数量核对格（1,000 U）", "A · 1,000 U · 最小名义 5 U", "C · 连续数量", "C · 1,000 U · 最小名义 5 U"}
    assert data["constrained_versus_report"]["A · 1,000 U · 最小名义 5 U"] == {"basis": "exact", "report": [7, 7, 0], "measured": [7, 7, 0], "same": True}
    assert data["constrained_versus_report"]["C · 1,000 U · 最小名义 5 U"] == {"basis": "range", "report": [4_117, 4_363], "measured": [4_300, 4_300, 0], "same": True}
    text = audit.render_erratum(data)
    assert "记录码 `continuous`" in text and "不是量出来的" in text and "原样保留、不改写一个字节" in text
    assert "本次重放把 2 个路径 × 资金档 × 最小名义桶逐桶比对：1 个 A / B 桶连净 / 总拆分逐个相同 1 个，0 个只给了合计的 A / B 桶合计相同 0 个（报告只给了合计），1 个 C / D 桶落在报告给出的每档范围内 1 个" in text
    assert "仍然成立" in text and "连续数量格 2 格、2 条账本里，结算之后仍超限的小时数不为 0 的有 2 条" in text
    assert "| B · 连续数量 | 1 | 1 | 48 / 48 / 0 | 5（5 / 0） | 3 h | 0.2500 | old_position_over 5 |" in text  # 数字只来自数据
    assert "B 路径 1 格 1 条账本合计 5 小时（净 5 / 总 0），最长连续 3 h，最大越限 0.2500（权重）" in text and "C 路径 1 格 1 条账本合计 2 小时" in text
    assert "| A · 1,000 U · 最小名义 5 U | 1 | 1 | 7（7 / 0） | 3 h | 0.2 | 相同（含净 / 总拆分） |" in text
    assert "| A · 连续数量核对格（1,000 U） | 1 | 1 | 48 / 48 / 0 | 0（0 / 0） | 3 h | 0.2 U | — |" in text
    report = audit.render(data)
    assert "受限格的超限小时与验收报告第 6.3 节逐桶比对：**全部相同**（1 个 A / B 桶连净 / 总拆分逐个相同 1 个、0 个只给了合计的桶合计相同 0 个、1 个 C / D 桶落在报告给出的每档范围内 1 个）" in report
    monkeypatch.setitem(audit.VERIFICATION_ROWS, "A · 1,000 U · 最小名义 5 U", (6, 7, 0))  # 报告写的是另一个数：逐桶比对必须报不同
    monkeypatch.setitem(audit.VERIFICATION_RANGES, "C", (0, 1))  # 量到 4,300 小时，超出报告给的范围
    again = audit.merge(tmp_path, parts)
    text = audit.render_erratum(again)
    assert not again["all_constrained_match_report"] and "**不能全部确认**" in text and "逐个相同 0 个" in text and "范围内 0 个" in text
    assert "| A · 1,000 U · 最小名义 5 U | 1 | 1 | 7（7 / 0） | 3 h | 0.2 | **不同** |" in text and "**超出报告范围**" in text
    assert "受限格的超限小时与验收报告第 6.3 节逐桶比对：**有不相同**" in audit.render(again)
    monkeypatch.setitem(audit.VERIFICATION_ROWS, "A · 1,000 U · 最小名义 5 U", (7, None, None))  # 报告只给合计：合计相同即相同
    text = audit.render_erratum(audit.merge(tmp_path, parts))
    assert "相同（报告只给合计）" in text and "0 个 A / B 桶连净 / 总拆分逐个相同 0 个，1 个只给了合计的 A / B 桶合计相同 1 个（报告只给了合计）" in text
    blank = json.loads(json.dumps(parts))  # 重放时引擎还没给「新开成交把敞口推过限」起名字：空键并进 new_fill_over
    blank[0]["p22_b_obj"]["groups"]["g1"]["by_reason"] = {"": 2, "old_position_over": 3}
    assert audit.merge(tmp_path, blank)["by_bucket"]["B · 连续数量"]["by_reason"] == {"new_fill_over": 2, "old_position_over": 3}
