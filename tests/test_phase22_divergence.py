"""阶段二十二 P0-A · 预测分歧怎样变成收益分歧（docs/PHASE22_REGISTER.md 第 2 节；``src/indep_ai/divergence.py``）。

一、回测器的只读钩子（``run_backtest(..., decision_hook=...)``）：带钩子的重放与不带钩子的重放逐位相同；钩子里本组分数的当次订单与真实
    决策的有效订单组合逐合约一致；只在阶段十映射、且弱信号滤网 / 崩盘防线 / D1 校准 / 主动调仓日历都关闭的规则上有定义；
二、同一时点 2 × 2 的分解恒等式与「纯分数 / 纯状态 / 都有」的分类（手算例）；
三、首次不同的环节：固定顺序的判定（手算例）与真实小回放上的分叉段（新起 / 延续、终点、持续天数）；
四、复算对标、按份额定位、逐折剔除、本地账本复算、分数层；
五、``--smoke-test`` 走完整条链路（合成面板 + 伪造四条对象的入库运行；slow）。
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import scripts.diagnose_phase22_divergence as entry
import test_phase18_order_review as T18
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import divergence as dg

COST = bt.CostSpec(0.0008, 0.0008)


def p0_rules() -> bt.TradingRules:
    """统一 P0 执行基线的规则（G3F3-db06 的配置：阶段十映射 + 四个 P0 开关全开）。"""
    return dg.object_rules(REPO_ROOT, "G3F3-db06")


def predictions(scores_by_hour, sigma: float = 0.02) -> bt.Predictions:
    """多个决策时点上的合成预测 ``{小时: {合约: 分数}}``。"""
    flat = [(hour, j, value) for hour, scores in scores_by_hour.items() for j, value in scores.items()]
    return bt.Predictions(
        np.asarray([h for h, _, _ in flat], dtype=np.int64), np.asarray([j for _, j, _ in flat], dtype=np.int64),
        np.asarray([v for _, _, v in flat], dtype=np.float64), np.full(len(flat), sigma, dtype=np.float64),
    )


def two_groups(dense, rules: bt.TradingRules, scores: dict[str, dict[int, dict[int, float]]]) -> tuple[dg.Ledger, dg.Ledger]:
    """同一份合成面板上两条账本（各带只读决策追踪与敞口追踪）。"""
    pools = T18.make_pools(dense, dense.time_of(dense.close.shape[1] - 1))

    def ledger(name: str, blocks: dict[int, dict[int, float]]) -> dg.Ledger:
        exposure = bt.ExposureTrace()
        result = bt.run_backtest(
            dense, pools, predictions(blocks), rules, COST, start=dense.time_of(0), end=dense.time_of(dense.close.shape[1] - 1), decision_trace=[], exposure_trace=exposure
        )
        return dg.make_ledger(name, result, dense, 0, exposure.frames()["contracts"])

    x, y = (ledger(name, blocks) for name, blocks in scores.items())
    return x, y


# ======================================================================================
# 一、只读钩子
# ======================================================================================
def test_hook_is_read_only_and_reproduces_the_real_decision():
    dense = T18.make_dense()
    pools = T18.make_pools(dense, dense.time_of(239))
    rules = p0_rules()
    rng = np.random.default_rng(22)
    hours = list(range(0, 240, 24))
    groups = {name: predictions({hour: {j: float(rng.normal(0.0, 0.02)) for j in range(20)} for hour in hours}) for name in ("g1", "g2")}
    lookups = {name: item.lookup() for name, item in groups.items()}
    sink: list[dict] = []
    exposure = bt.ExposureTrace()
    hooked = bt.run_backtest(
        dense, pools, groups["g1"], rules, COST, start=dense.time_of(0), end=dense.time_of(239), exposure_trace=exposure,
        decision_hook=dg.counterfactual_hook(rules, dense, None, lookups, sink),
    )
    plain = bt.run_backtest(dense, pools, groups["g1"], rules, COST, start=dense.time_of(0), end=dense.time_of(239))
    assert dg.same_result(plain, hooked) and plain.counts["n_fills"] > 0
    assert [row["hour_idx"] for row in sink] == hours  # 每个决策点恰好一次
    check = dg.hook_self_check(sink, exposure.frames()["contracts"], "g1")
    assert check["ok"] and check["max_abs_diff"] <= 1e-12 and check["n_compared"] == int(exposure.frames()["contracts"]["tradable"].sum())
    assert any(row["g1"] != row["g2"] for row in sink)  # 换成另一组的分数后当次订单确实不同
    rows = dg.decompose(sink, sink, "g1", "g1")  # 同一组对自己：四条路径完全一样，没有任何差异
    assert all(row["kind"] == "none" and row["total"] == 0.0 and row["interaction"] == 0.0 for row in rows) and len(rows) == len(hours)


def test_hook_self_check_catches_a_wrong_vector():
    contracts = pl.DataFrame({"hour_idx": [0, 0, 24], "symbol": ["a", "b", "a"], "tradable": [True, False, True], "eff_w": [0.1, 0.3, -0.2]})
    sink = [{"hour_idx": 0, "g1": {"a": 0.1, "b": 0.9}, "g2": {}}, {"hour_idx": 24, "g1": {"a": -0.2}, "g2": {}}]
    assert dg.hook_self_check(sink, contracts, "g1") == {"n_compared": 2, "max_abs_diff": 0.0, "ok": True}  # 缺线的合约不比
    sink[0]["g1"]["a"] = 0.1000000001
    with pytest.raises(RuntimeError, match="对不上"):
        dg.hook_self_check(sink, contracts, "g1")


def test_hook_is_defined_only_on_the_plain_phase10_rules():
    dense = T18.make_dense(n=4, hours=48)
    with pytest.raises(ValueError, match="只读钩子"):  # 阶段九原映射
        dg.counterfactual_hook(bt.TradingRules(), dense, None, {}, [])
    with pytest.raises(ValueError, match="只读钩子"):  # 弱信号滤网打开
        dg.counterfactual_hook(dataclasses.replace(p0_rules(), weak_entry_filter_quantile=0.1, weak_entry_filter_lookback_days=60), dense, None, {}, [])


# ======================================================================================
# 二、同一时点 2 × 2
# ======================================================================================
def test_decomposition_identity_and_kinds_on_a_hand_example():
    same = {"a": 0.2, "b": -0.1}
    sink_x = [
        {"hour_idx": 0, "X": dict(same), "Y": {"a": 0.1, "b": -0.1}},  # 纯分数：换分数才变
        {"hour_idx": 24, "X": {"a": 0.2}, "Y": {"a": 0.05}},  # 都有：A = 0.15、B = −0.05、D = −0.1、交互向量 = A − D = 0.25
        {"hour_idx": 48, "X": {"a": 0.2}, "Y": {"a": 0.2}},  # 纯状态：本组状态上换分数不变
        {"hour_idx": 96, "X": {"a": 0.2}, "Y": {"a": 0.2}},  # 这一行在另一条账本里没有对应时点：跳过
    ]
    sink_y = [
        {"hour_idx": 0, "X": dict(same), "Y": {"a": 0.1, "b": -0.1}},
        {"hour_idx": 24, "X": {"a": 0.0}, "Y": {"a": 0.1}},
        {"hour_idx": 48, "X": {"a": 0.1}, "Y": {"a": 0.1}},
    ]
    rows = dg.decompose(sink_x, sink_y, "X", "Y")
    assert [row["hour_idx"] for row in rows] == [0, 24, 48]
    first, second, third = rows
    assert (first["kind"], first["total"], first["score_at_x"], first["state_at_y"], first["interaction"]) == ("pure_score", 0.1, 0.1, 0.0, 0.0)
    assert (second["kind"], second["total"], second["state_at_x"], second["score_at_y"]) == ("both", 0.1, pytest.approx(0.2), pytest.approx(0.1))
    assert second["score_at_x"] == pytest.approx(0.15) and second["state_at_y"] == pytest.approx(0.05)
    assert second["interaction"] == pytest.approx(0.25) and all(row["residual"] <= 1e-9 for row in rows)
    assert (third["kind"], third["total"], third["score_at_x"], third["state_at_y"], third["state_at_x"]) == ("pure_state", pytest.approx(0.1), 0.0, pytest.approx(0.1), pytest.approx(0.1))
    summary = dg.summarize_decomposition(rows)
    assert (summary["n_decisions"], summary["n_differ"], summary["kinds"]) == (3, 3, {"pure_score": 1, "pure_state": 1, "both": 1})
    assert summary["kind_shares"] == {"pure_score": 1 / 3, "pure_state": 1 / 3, "both": 1 / 3} and summary["interaction_share"] == pytest.approx(1 / 3)
    assert summary["total"]["mean"] == pytest.approx(0.1) and summary["total"]["median"] == pytest.approx(0.1)
    assert dg.summarize_decomposition([]) == {"n_decisions": 0}


def test_decomposition_raises_when_the_identity_does_not_close():
    # T = A + B 是向量恒等式，浮点上只在量级大到舍入误差超过 1e-9 时才会不闭合（组合权重不会到这个量级）
    sink_x = [{"hour_idx": 0, "X": {"a": 914420359.221927}, "Y": {"a": -702471975.5350041}}]
    sink_y = [{"hour_idx": 0, "X": {"a": 779871111.4410412}, "Y": {"a": 945257627.6459099}}]
    with pytest.raises(RuntimeError, match="不闭合"):
        dg.decompose(sink_x, sink_y, "X", "Y")


# ======================================================================================
# 三、首次不同的环节与分叉段
# ======================================================================================
def trace_row(
    raw_kind, *, raw_weight=0.1, filter_action=None, target_w=0.1, pre_label=None, order=None, order_w=None, eff_w=0.0, note=None, final_kind="open",
    has_score=True,
):
    """一条追踪行：状态机原始动作与原始目标、资金费裁决、复核前目标 / 指令、复核后最终指令（``eff_w`` 缺省 = 没有指令时的保留仓位）。"""
    return {"raw_kind": raw_kind, "raw_weight": raw_weight, "filter_action": filter_action, "target_w": target_w, "pre_label": pre_label, "order": order,
            "order_w": order_w, "eff_w": eff_w, "note": note, "final_kind": final_kind, "has_score": has_score, "score": 0.01}


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (trace_row("open", order="open", order_w=0.1, eff_w=0.1), trace_row("stay"), dg.STAGES[0]),  # 开仓门槛
        (trace_row("reverse", raw_weight=-0.1, order="reverse", order_w=-0.1, eff_w=-0.1), trace_row("hold"), dg.STAGES[0]),  # 反手的新腿也是开仓门槛
        # 同样是开仓、分数的方向相反：也是开仓门槛（不是账户级缩放）
        (trace_row("open", raw_weight=0.1, order="open", order_w=0.1, eff_w=0.1), trace_row("open", raw_weight=-0.1, order="open", order_w=-0.1, eff_w=-0.1), dg.STAGES[0]),
        (trace_row("exit", order="exit", order_w=0.0, eff_w=0.0), trace_row("hold"), dg.STAGES[1]),  # 平仓门槛
        (trace_row("resize", target_w=0.12, order="resize", order_w=0.12, eff_w=0.12), trace_row("hold"), dg.STAGES[2]),  # 调仓触发
        (trace_row("open", order="open", order_w=0.1, eff_w=0.1), trace_row("open", final_kind="stay", filter_action="block_open"), dg.STAGES[3]),  # 资金费过滤
        # 账户级缩放：复核前的目标权重就不同
        (trace_row("open", target_w=0.1, order="open", order_w=0.1, eff_w=0.1), trace_row("open", target_w=0.05, order="open", order_w=0.05, eff_w=0.05), dg.STAGES[4]),
        # 死区抑制：复核前的目标相同，一侧的调仓被缩放后死区吃掉
        (trace_row("hold", final_kind="hold", target_w=0.12, pre_label="resize", order="resize", order_w=0.12, eff_w=0.12),
         trace_row("hold", final_kind="hold", target_w=0.12), dg.STAGES[5]),
        # 订单复核：复核之前完全相同，复核把反手的新腿压到 0
        (trace_row("reverse", raw_weight=-0.1, target_w=-0.1, pre_label="reverse", order="reverse", order_w=-0.1, eff_w=-0.1),
         trace_row("reverse", raw_weight=-0.1, target_w=-0.1, pre_label="reverse", order="exit", order_w=0.0, eff_w=0.0), dg.STAGES[6]),
        # 订单复核：压缩
        (trace_row("open", pre_label="open", order="open", order_w=0.1, eff_w=0.1),
         trace_row("open", pre_label="open", order="open", order_w=0.05, eff_w=0.05, note="compressed"), dg.STAGES[6]),
        (None, trace_row("stay", order="open", order_w=0.1, eff_w=0.1), dg.STAGES[0]),  # 一侧没有这个合约的预测、另一侧开了新腿
        (None, trace_row("hold", order="exit", order_w=0.0, eff_w=0.0), dg.STAGES[7]),
    ],
)
def test_first_stage_follows_the_registered_order(x, y, expected):
    assert dg.first_stage(x, y, held_x=1.0, held_y=0.0) == expected


def test_first_stage_returns_none_when_nothing_differs():
    row = trace_row("hold", final_kind="hold", target_w=0.12, pre_label="resize", order="resize", order_w=0.12, eff_w=0.12)
    other = trace_row("hold", final_kind="hold", target_w=0.12, pre_label="resize", order="resize", order_w=0.12 + 1e-13, eff_w=0.12)
    assert dg.first_stage(row, other, held_x=0.5, held_y=0.5000001) is None  # 方向相同、指令相同、权重只差 1e-13
    assert dg.first_stage(row, dict(row), held_x=0.5, held_y=-0.5) == dg.STAGES[7]  # 持仓方向不同、逐环节都对不上 → 成交
    assert dg.first_stage(None, None, held_x=0.5, held_y=-0.5) == dg.STAGES[7]  # 两侧都没有这一行、也没有指令
    assert dg.first_stage(None, trace_row("stay"), held_x=0.5, held_y=0.5) is None  # 一侧没有这一行、另一侧没有指令、方向相同


def test_decision_stage_takes_the_earliest_stage_among_the_divergent_symbols():
    rows_x = {"a": trace_row("hold", final_kind="hold", target_w=0.12, pre_label="resize", order="resize", order_w=0.12, eff_w=0.12),
              "b": trace_row("open", order="open", order_w=0.1, eff_w=0.1)}
    rows_y = {"a": trace_row("exit", order="exit", order_w=0.0, eff_w=0.0), "b": trace_row("stay")}
    timeline = {"a": (np.array([0]), np.array([0.5])), "b": (np.array([0]), np.array([0.5]))}
    assert dg.decision_stage(rows_x, rows_y, timeline, timeline, 24) == dg.STAGES[0]  # b 的开仓门槛排在 a 的平仓门槛之前
    assert dg.decision_stage(rows_x, rows_y, timeline, timeline, 24, ["a"]) == dg.STAGES[1]
    assert dg.decision_stage(rows_x, rows_y, timeline, timeline, 24, ["zzz"]) is None


def test_find_episodes_marks_fresh_episodes_and_their_end():
    dense = T18.make_dense(n=6, hours=240)
    rules = p0_rules()
    cross = {0: 0.03, 1: 0.02, 2: -0.03, 3: -0.02}
    hours = list(range(0, 240, 24))
    # X 在第一天开出的方向与 Y 相反、之后两边都没有新预测：持仓方向一直到期末都不同
    lx, ly = two_groups(dense, rules, {"x": {0: cross}, "y": {0: {j: -value for j, value in cross.items()}}})
    symbols = dg.held_symbols({"x": lx, "y": ly})
    found = dg.find_episodes(lx, ly, symbols)
    assert len(found["episodes"]) == 1 and found["n_divergent_decisions"] == 10 and found["n_differing_decisions"] == 10 and found["order_only_decisions"] == 0
    episode = found["episodes"][0]
    assert (episode["fresh"], episode["stage"], episode["start_hour"], episode["hours"], episode["last_hour"], episode["end_hour"], episode["end"]) == (
        True, dg.STAGES[0], 0, 10, 216, None, None,
    )
    assert episode["symbols"] == sorted(symbols) and math.isclose(episode["equity_diff"], lx.equity[239] - ly.equity[239], abs_tol=1e-12)
    # Y 从第 3 天起拿到同样的分数：反手成与 X 相同的方向（保守订单复核可能先把反手的新腿压掉一两天），分叉段在方向重新相同的那个决策点结束
    lx, ly = two_groups(dense, rules, {"x": {hour: cross for hour in hours}, "y": {0: {j: -value for j, value in cross.items()}, **{hour: cross for hour in hours[2:]}}})
    found = dg.find_episodes(lx, ly, symbols)
    episode = found["episodes"][0]
    assert len(found["episodes"]) == 1 and episode["fresh"] and found["divergent_hours"] == list(range(0, 24 * episode["hours"], 24))
    assert 48 <= episode["end_hour"] <= 120 and episode["hours"] == episode["end_hour"] // 24 and episode["last_hour"] == episode["end_hour"] - 24
    assert episode["end"] == dense.time_of(episode["end_hour"]).isoformat() and not dg.state_differs(lx.timeline, ly.timeline, symbols, episode["end_hour"])
    # 同一份预测喂给两边：没有任何分歧
    lx, ly = two_groups(dense, rules, {"x": {0: cross}, "y": {0: cross}})
    assert dg.find_episodes(lx, ly, symbols) == {
        "episodes": [], "order_only_decisions": 0, "n_decisions": 10, "divergent_hours": [], "n_divergent_decisions": 0, "n_differing_decisions": 0,
    }


def test_span_change_takes_the_initial_equity_before_the_first_decision():
    dense = T18.make_dense(n=6, hours=240)
    lx, ly = two_groups(dense, p0_rules(), {"x": {0: {0: 0.03, 1: -0.03}}, "y": {0: {2: 0.03, 3: -0.03}}})
    assert lx.h0 == 0 and lx.equity[0] < 1.0  # 第一小时就有手续费
    change, fees = dg.span_change(lx, [0])
    assert math.isclose(change, lx.equity[23] - 1.0, abs_tol=1e-15) and math.isclose(fees, float(lx.fees[0:24].sum()), abs_tol=1e-15)
    assert math.isclose(dg.span_change(lx, [0, 24])[0], lx.equity[47] - 1.0, abs_tol=1e-15)  # 相邻两天望远镜求和


def test_find_episodes_requires_the_same_decision_clock():
    dense = T18.make_dense(n=6, hours=240)
    lx, ly = two_groups(dense, p0_rules(), {"x": {0: {0: 0.03, 1: -0.03}}, "y": {0: {2: 0.03, 3: -0.03}}})
    with pytest.raises(ValueError, match="决策时点不一致"):
        dg.find_episodes(lx, dataclasses.replace(ly, hours=ly.hours[:-1]), ["S00/USDT:USDT"])


def test_decision_hours_are_defined_only_for_the_daily_clock():
    dense = T18.make_dense(n=4, hours=72)
    pools = T18.make_pools(dense, dense.time_of(71))
    result = bt.run_backtest(dense, pools, predictions({0: {0: 0.03, 1: -0.03}}), p0_rules(), COST, start=dense.time_of(0), end=dense.time_of(71))
    assert dg.decision_hours(dense, result).tolist() == [0, 24, 48]
    with pytest.raises(ValueError, match="分叉诊断只在"):
        dg.decision_hours(dense, dataclasses.replace(result, rules=dataclasses.replace(result.rules, decision_stride_days=2, decision_day_phase=0)))


# ======================================================================================
# 四、复算对标、按份额定位、逐折剔除、本地账本复算、分数层
# ======================================================================================
def test_compare_with_landed_passes_only_within_tolerance():
    view = {"sharpe": 1.5, "total_return": 0.8, "net": 0.8, "fees": 0.2, "funding": 0.01, "turnover_annual": 60.0,
            "daily_dates": ["2021-03-01", "2021-03-02"], "daily_returns": [0.01, -0.02], "phases": {"0": 1.5, "4": 1.2}}
    checks = dg.compare_with_landed(view, dict(view))
    assert checks["passed"] and checks["n_checks"] == 9 and checks["max_abs_diff"] == 0.0
    assert dg.compare_with_landed(view, {**view, "sharpe": 1.5 + 5e-10})["passed"]
    with pytest.raises(RuntimeError, match="对不上"):
        dg.compare_with_landed(view, {**view, "sharpe": 1.5 + 2e-9})
    with pytest.raises(RuntimeError, match="对不上"):
        dg.compare_with_landed(view, {**view, "daily_returns": [0.01, -0.02 + 1e-8]})
    with pytest.raises(RuntimeError, match="对不上"):
        dg.compare_with_landed(view, {**view, "phases": {"0": 1.5, "4": 1.1}})
    with pytest.raises(RuntimeError, match="日历不一致"):
        dg.compare_with_landed(view, {**view, "daily_returns": [0.01]})
    assert dg.rules_match(bt.TradingRules(entry_thresh=0.003, decision_hours=24), {"entry_thresh": 0.003, "decision_hours": 24}) == []
    assert dg.rules_match(bt.TradingRules(entry_thresh=0.003, decision_hours=24), {"entry_thresh": 0.002, "decision_hours": 24, "nope": 1}) == ["entry_thresh", "nope"]


def test_locate_requires_one_stage_to_hold_both_majorities():
    def stage(name, n, share, abs_sum, abs_share):
        return {"stage": name, "n_episodes": n, "episode_share": share, "abs_equity_diff_sum": abs_sum, "abs_equity_diff_share": abs_share}

    both = [stage(dg.STAGES[0], 6, 0.6, 0.06, 0.6), stage(dg.STAGES[1], 4, 0.4, 0.04, 0.4)]
    assert dg.locate(both)["verdict"] == dg.STAGES[0]
    mixed = [stage(dg.STAGES[0], 6, 0.6, 0.04, 0.4), stage(dg.STAGES[1], 4, 0.4, 0.06, 0.6)]  # 段数与 |权益变化差| 的榜首不是同一个环节
    verdict = dg.locate(mixed)
    assert verdict["verdict"] == dg.UNLOCATED_VERDICT and verdict["top_by_episodes"]["stage"] == dg.STAGES[0] and verdict["top_by_abs_equity_diff"]["stage"] == dg.STAGES[1]
    short = [stage(dg.STAGES[0], 6, 0.6, 0.06, 0.49), stage(dg.STAGES[1], 4, 0.4, 0.0625, 0.51)]  # 段数过半、|权益变化差| 差一点
    assert dg.locate(short)["verdict"] == dg.UNLOCATED_VERDICT
    assert dg.locate([])["verdict"] == "无分叉段" and dg.locate([])["top_by_episodes"] is None


def test_stage_table_shares():
    def episode(stage, days, diff):
        return {"stage": stage, "days": days, "equity_diff": diff, "fees_diff": 0.0, "fresh": stage != dg.CARRIED}

    rows = dg.stage_table([episode(dg.STAGES[0], 10, 0.06), episode(dg.STAGES[1], 2, -0.04), episode(dg.CARRIED, 5, 1.0)])
    assert [row["stage"] for row in rows] == [dg.STAGES[0], dg.STAGES[1], dg.CARRIED]
    first, second, carried = rows
    assert (first["episode_share"], first["days_share"], first["abs_equity_diff_share"], first["median_days"]) == (0.5, 10 / 12, 0.6, 10.0)
    assert (second["equity_diff_sum"], second["abs_equity_diff_sum"]) == (-0.04, 0.04)
    assert (carried["episode_share"], carried["days_share"], carried["abs_equity_diff_share"]) == (None, None, None)  # 延续段只描述、不进份额


def test_leave_one_fold_out_and_fold_returns():
    dates = [f"2021-03-{day:02d}" for day in range(1, 11)]
    returns = {"g1": np.asarray([0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.04, -0.04, 0.05, -0.05]),
               "g2": np.asarray([0.004, -0.006, 0.024, -0.026, 0.034, -0.034, 0.044, -0.044, 0.054, -0.054]),
               "g3": np.asarray([0.002, 0.004, 0.006, 0.008, 0.01, -0.01, -0.02, -0.03, -0.04, -0.05])}
    folds = [("2021-03-01", "2021-03-05"), ("2021-03-06", "2021-03-10")]
    out = dg.leave_one_fold_out(dates, returns, folds)
    assert out["n_folds"] == 2 and [row["n_days"] for row in out["folds"]] == [5, 5]
    for row in out["folds"]:  # 每一折的极差就是这一折保留的 5 天上三组净夏普的最大值减最小值
        expected = {group: bt.sharpe_of(values[row["n_days"]:]) if row["start"] == folds[0][0] else bt.sharpe_of(values[:5]) for group, values in returns.items()}
        assert row["sharpes"] == pytest.approx(expected) and row["range"] == pytest.approx(max(expected.values()) - min(expected.values()))
    assert out["min"] == min(row["range"] for row in out["folds"]) and out["max"] == max(row["range"] for row in out["folds"])
    block = dg.fold_returns(dates, returns["g1"].tolist(), [(start, end, start, end) for start, end in folds])
    assert [item["n_days"] for item in block] == [5, 5] and math.isclose(block[0]["compound"], np.prod(1.0 + returns["g1"][:5]) - 1.0)
    assert dg.recent_sharpe(dates, returns["g1"].tolist(), start="2021-03-09") == bt.sharpe_of(returns["g1"][8:])


def test_local_ledger_view_recomputes_from_the_hourly_csv(tmp_path: Path):
    dense = T18.make_dense(n=6, hours=240)
    pools = T18.make_pools(dense, dense.time_of(239))
    rules = p0_rules()
    preds = predictions({hour: {0: 0.03, 1: -0.03} for hour in range(0, 240, 24)})
    result = bt.run_backtest(dense, pools, preds, rules, COST, start=dense.time_of(0), end=dense.time_of(239))
    folder = tmp_path / dg.DETAILS / dg.OBJECTS["G3F3-db06"]["predictions"]
    folder.mkdir(parents=True)
    result.ledger.write_csv(folder / "ledger_base_g1.csv")
    expected = bt.evaluate(result, btc_ret={}, with_series=True)
    view = dg.local_ledger_view(tmp_path, "G3F3-db06", "g1", [], initial_equity=rules.initial_equity)
    assert view["path"] == "outputs/p21_g03_f03_db06/ledger_base_g1.csv" and view["n_hours"] == 240 and view["fold_returns"] == []
    assert math.isclose(view["sharpe"], expected["metrics"]["sharpe"], abs_tol=1e-12) and view["recent_sharpe"] is None  # 2021 年的窗口没有近期段
    assert dg.local_ledger_view(tmp_path, "G3F3-db06", "g2", [], initial_equity=1.0) is None and dg.local_ledger_view(tmp_path, "G2-0-new", "g1", [], initial_equity=1.0) is None


def test_training_facts_and_score_dispersion():
    members = {
        "g1": {"rows": np.arange(4), "fold_ids": np.asarray([0, 0, 1, 1]), "pred": np.asarray([0.01, 0.02, 0.03, 0.04]),
               "member_folds": {"1": [{"best_epoch": 2}, {"best_epoch": 5}], "2": [{"best_epoch": 2}, {"best_epoch": 1}], "3": [{"best_epoch": 4}, {"best_epoch": 1}]}},
        "g2": {"rows": np.arange(4), "fold_ids": np.asarray([0, 0, 1, 1]), "pred": np.asarray([0.02, 0.01, 0.04, 0.03]), "member_folds": {}},
    }
    facts = dg.training_facts({"g1": members["g1"]})
    assert facts["g1"]["seeds"] == ["1", "2", "3"] and facts["g1"]["folds"] == [
        {"fold": 0, "best_epochs": {"1": 2, "2": 2, "3": 4}, "range": 2, "all_equal": False}, {"fold": 1, "best_epochs": {"1": 5, "2": 1, "3": 1}, "range": 4, "all_equal": False},
    ]
    assert (facts["g1"]["n_folds_equal"], facts["g1"]["range_median"], facts["g1"]["range_max"]) == (0, 3.0, 4)
    dense = T18.make_dense(n=3, hours=48)
    table = SimpleNamespace(hour_idx=np.asarray([0, 0, 24, 24]), symbols=dense.symbols, y=np.zeros(4), sigma_day=np.full(4, 0.02))
    world = SimpleNamespace(table=table, dense=dense)
    dispersion = dg.score_dispersion(world, members, entry=0.02, pairs=[("g1", "g2")])
    # 去均值：g1 = [−0.005, +0.005, −0.005, +0.005]，g2 = [+0.005, −0.005, +0.005, −0.005] → 方向相反的占比 1；两组都过不了 0.02 的门槛
    assert dispersion["g1-g2"] == {
        "n_rows": 4, "raw_corr": pytest.approx(0.6), "raw_diff_std": pytest.approx(0.01), "demeaned_pairs": 4, "opposite_sign_share": 1.0,
        "entry_cross_differs_share": 0.0,
    }
    magnitudes = dg.fold_magnitudes(world, members["g1"], 2)
    assert [item["n_rows"] for item in magnitudes] == [2, 2]
    assert magnitudes[0]["demeaned_std"] == pytest.approx(0.005) and magnitudes[1]["raw_std"] == pytest.approx(0.005)
    assert magnitudes[1]["raw_abs_median"] == pytest.approx(0.035) and magnitudes[0]["demeaned_missing"] == 0
    with pytest.raises(ValueError, match="行下标不一致"):
        dg.score_dispersion(world, {**members, "g2": {**members["g2"], "rows": np.arange(1, 5)}}, entry=0.02, pairs=[("g1", "g2")])


def test_fold_first_divergence_and_day_rows():
    dense = T18.make_dense(n=6, hours=240)
    lx, ly = two_groups(dense, p0_rules(), {"x": {hour: {0: 0.03, 1: -0.03} for hour in range(0, 240, 24)}, "y": {hour: {2: 0.03, 3: -0.03} for hour in range(72, 240, 24)}})
    symbols = dg.held_symbols({"x": lx, "y": ly})
    found = dg.find_episodes(lx, ly, symbols)
    folds = [("2021-03-01", "2021-03-05", "2021-03-01T00:00:00+00:00", "2021-03-05T00:00:00+00:00"),
             ("2021-03-06", "2021-03-10", "2021-03-06T00:00:00+00:00", "2021-03-10T00:00:00+00:00")]
    rows = dg.fold_first_divergence(found, lx, dense, folds)
    # 第 1 折：第 1 天就新起（X 持有、Y 空仓；Y 第 4 天开的是别的合约，方向向量仍然不同）；第 2 折：折初持仓方向已经不同（那一段从第 1 天延续下来）
    assert (rows[0]["carried"], rows[0]["stage"], rows[0]["n_divergent_decisions"]) == (False, dg.STAGES[0], 5)
    assert rows[0]["first_divergent"] == dense.time_of(0).isoformat()
    assert (rows[1]["carried"], rows[1]["stage"], rows[1]["n_divergent_decisions"]) == (True, dg.CARRIED, 5)
    days = dg.day_diff_rows(found, lx, ly)
    assert [row["hour_idx"] for row in days] == found["divergent_hours"] and all(row["stage"] == dg.STAGES[0] for row in days)
    assert math.isclose(sum(row["equity_diff"] for row in days), lx.equity[239] - ly.equity[239], abs_tol=1e-12)  # 10 个决策日正好铺满窗口


def test_instance_rows_list_both_sides():
    dense = T18.make_dense(n=6, hours=96)
    lx, ly = two_groups(dense, p0_rules(), {"x": {0: {0: 0.03, 1: 0.02}}, "y": {0: {0: -0.03, 1: -0.02}}})
    symbols = dg.held_symbols({"x": lx, "y": ly})
    episode = dg.find_episodes(lx, ly, symbols)["episodes"][0]
    rows = dg.instance_rows(lx, ly, episode, days=2)
    assert [(row["hour_idx"], row["symbol"]) for row in rows] == [(0, "S00/USDT:USDT"), (0, "S01/USDT:USDT"), (24, "S00/USDT:USDT"), (24, "S01/USDT:USDT")]
    first = rows[0]
    assert (first["x_score"], first["x_raw_kind"]) == (pytest.approx(0.005), "open")
    assert first["x_order"].startswith("open +") and first["x_fill"].startswith("open +")
    assert first["x_held"] == "空仓→多" and first["y_held"] == "空仓→空" and first["x_rank"] == 1 and first["y_rank"] == 2
    assert all(row["x_score"] is None and row["x_order"] is None for row in rows[2:])  # 第 2 天没有新预测、没有指令，持仓方向照旧不同


# ======================================================================================
# 五、合成面板 + 伪造入库运行的整条链路
# ======================================================================================
def _landed_files(root) -> dict:
    """仓库里本阶段报告目录下已有的文件（字节快照），用来断言冒烟不写 reports/。"""
    folder = root / dg.REPORT_DIR
    return {path: path.read_bytes() for path in folder.glob("*") if path.is_file()} if folder.exists() else {}


@pytest.mark.slow
def test_smoke_runs_the_whole_chain_and_is_deterministic(capsys, tmp_path):
    root = REPO_ROOT
    landed = _landed_files(root)  # 只取文件：同目录下的 runs/ 子目录是格的落盘区，另由 test_phase22_cells.py 的冒烟守着
    smoke_root = tmp_path / "smoke"  # 自己的临时目录：并行的 worker 互不删目录
    first = entry.smoke(root, out_root=smoke_root)
    capsys.readouterr()
    folder = smoke_root
    report = folder / dg.REPORT_DIR / dg.REPORT_NAME
    text = report.with_suffix(".md").read_text(encoding="utf-8")
    data = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert set(data["objects"]) == set(dg.OBJECTS) and data["window"]["n_folds"] == 2 and "首页直答" in text

    allowed = {*dg.STAGES, dg.UNLOCATED_VERDICT, "无分叉段"}
    assert {verdict["verdict"] for block in data["verdicts"].values() for verdict in block.values()} <= allowed
    for code, block in data["verdicts"].items():
        assert all(name in text for name in block) and code in text
    landed_after = _landed_files(root)
    assert landed_after == landed  # 冒烟不写仓库的 reports/
    for code, item in data["objects"].items():
        for group in dg.GROUPS:
            block = item["groups"][group]
            assert block["comparison"]["passed"] and block["hooked_identical"] and block["hook_self_check"]["ok"]
            assert "daily_returns" not in block["mine"] and "daily_returns" not in block["landed"]  # 入库汇总不带逐日收益序列
            assert block["landed"]["n_days"] == data["window"]["n_days"]
            assert (block["reconciliation"] is None) == (code == "G2-0-new")
        assert item["leave_one_fold_out"]["n_folds"] == 2 and len(item["magnitudes"]["g1"]) == 2
    written = {path.name for path in (folder / dg.DETAILS / dg.DETAIL_DIR).glob("*.csv")}
    expected = {f"{kind}_{code}_{x}_{y}.csv" for code in dg.OBJECTS for x, y in dg.PAIRS for kind in ("episodes", "days", "decomposition")}
    assert written == expected  # 合成噪声让每一对组都有分叉段
    second = entry.smoke(root, out_root=smoke_root)
    capsys.readouterr()
    assert report.with_suffix(".md").read_text(encoding="utf-8") == text and second["verdicts"] == first["verdicts"]
