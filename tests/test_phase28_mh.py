"""阶段二十八 Track 1：零重训信号层大小周期结合（:mod:`src.indep_ai.multi_horizon`）、回测器的大周期方向门控 ``trading.macro_gate_min_z`` /
``entry_gate``、格 ``Cell28`` 的测试（docs/PHASE28_REGISTER.md 第 3.2 节、口径 K28-2 ~ K28-4）。

覆盖：
1. ``weighted`` 的手算（截面 Z-score → 加权 → 乘回 24H 截面标准差）、成员不足 / 截面退化的时点跳过、权重与主键校验；
2. ``macro_gate``：只拦空仓新开与反手新腿（降级为只平旧仓），不拦持仓的 24H 平仓 / 维持；门控分数的截面与跳过口径；
3. 零未来泄漏：改掉 ``t > t_0`` 的全部门控分数，``t <= t_0`` 的账本与成交逐位不变（影响严格为 0.0）；
4. 全关零回归：开关关闭时 ``_rules_dict`` 没有新键、入库运行的配置快照用当前代码重新渲染逐字节相同；开关与门控分数必须同时给出；
5. 矩阵照录：6 个格、规则只改矩阵列出的键；``weighted`` 格落盘的组级预测与来源登记（SHA-256）round-trip。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import test_phase12a_quad_and_tcn as T12
import yaml
from test_phase12a_quad_and_tcn import Z_END, Z_START, z_world  # noqa: F401  z_world 是夹具

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import multi_horizon as mh
from src.indep_ai import pipeline as ai

MATRIX = ce.p28_mh_load_matrix(REPO_ROOT)
MAPPED = dict(signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15)
HOUR = dt.timedelta(hours=1)


def _z(values: list[float]) -> tuple[list[float], float]:
    n = len(values)
    mean = math.fsum(values) / n
    sigma = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    return [(v - mean) / sigma for v in values], sigma


# ======================================================================================
# 一、weighted / gate_scores 的手算与跳过规则
# ======================================================================================
def test_weighted_group_is_the_hand_calculated_zscore_blend_in_24h_units() -> None:
    a, b = [0.010, 0.030, 0.020, -0.010], [0.040, -0.020, 0.060, 0.000]
    hour = np.array([0, 0, 0, 0, 24, 24, 24], dtype=np.int64)  # 第二个时点只有 3 个成员 → 跳过
    sa, sb = np.array(a + [0.1, 0.2, 0.3]), np.array(b + [0.3, 0.2, 0.1])
    rows, blended, stats = mh.weighted_group(hour, {"h24": sa, "h168": sb}, {"h24": 0.5, "h168": 0.5}, main="h24")
    za, sigma_a = _z(a)
    zb, _ = _z(b)
    assert rows.tolist() == [0, 1, 2, 3] and stats["n_timestamps"] == 2 and stats["n_skipped_few_members"] == 1 and stats["n_timestamps_kept"] == 1
    assert stats["mean_sigma_main"] == pytest.approx(sigma_a, rel=1e-15) and stats["n_rows_in"] == 7 and stats["n_rows_out"] == 4
    for k in range(4):
        assert blended[k] == pytest.approx(sigma_a * (0.5 * za[k] + 0.5 * zb[k]), rel=1e-13, abs=1e-18)
    flat = mh.weighted_group(np.array([0, 0, 0, 0]), {"h24": sa[:4], "h168": np.full(4, 0.5)}, {"h24": 0.5, "h168": 0.5}, main="h24")
    assert flat[0].size == 0 and flat[2]["n_skipped_flat"] == 1
    with pytest.raises(ValueError, match="权重之和必须是 1"):
        mh.weighted_group(hour[:4], {"h24": sa[:4], "h168": sb[:4]}, {"h24": 0.5, "h168": 0.6}, main="h24")
    with pytest.raises(ValueError, match="正的有限数"):
        mh.weighted_group(hour[:4], {"h24": sa[:4], "h168": sb[:4]}, {"h24": -0.5, "h168": 1.5}, main="h24")
    with pytest.raises(ValueError, match="不一致"):
        mh.weighted_group(hour[:4], {"h24": sa[:4], "h168": sb[:4]}, {"h24": 0.5, "h168": 0.5}, main="h336")
    with pytest.raises(ValueError, match="没有按决策时点升序"):
        mh.weighted_group(np.array([24, 0, 0]), {"h24": np.ones(3), "h168": np.ones(3)}, {"h24": 0.5, "h168": 0.5}, main="h24")
    # 等权 Z-score 融合对非量纲源的仿射缩放不变（量纲只由 main 的标准差决定）
    scaled = mh.weighted_group(hour, {"h24": sa, "h168": sb * 7.0 + 0.3}, {"h24": 0.5, "h168": 0.5}, main="h24")
    assert float(np.abs(scaled[1] - blended).max()) == pytest.approx(0.0, abs=1e-15)
    assert mh.MH_MIN_MEMBERS == bt.CS_ZSCORE_MIN_MEMBERS == 4 and mh.MH_STD_FLOOR == bt.CS_ZSCORE_STD_FLOOR == 1e-8
    assert mh.MH_MODES == (mh.WEIGHTED, mh.MACRO_GATE) and set(mh.MH_RULES) == set(mh.MH_MODES)


def _member(rows: list[int], pred: list[float]) -> dict[str, Any]:
    return {"rows": np.array(rows), "pred": np.array(pred), "fold_ids": np.zeros(len(rows), dtype=np.int32), "training": [], "member_folds": {"42（a）": [{"fold": 0}]}}


def test_weighted_members_align_sources_on_rows_and_folds() -> None:
    hour = np.array([0, 0, 0, 0, 24, 24, 24, 24])
    left = _member([3, 1, 0, 2, 5, 4, 7, 6], [0.1, 0.3, 0.2, -0.1, 0.4, -0.2, 0.6, 0.0])
    right = _member([3, 1, 0, 2, 5, 4, 7, 6], [0.5, -0.2, 0.4, 0.1, -0.3, 0.5, 0.2, 0.1])
    merged = mh.weighted_members({"h24": left, "h168": right}, hour, weights={"h24": 0.5, "h168": 0.5}, main="h24", labels={"h24": "run_a", "h168": "run_b"})
    assert merged["rows"].tolist() == left["rows"].tolist() and merged["pred"].shape == (8,) and merged["training"] == []
    assert set(merged["member_folds"]) == {"42（a）（run_a）", "42（a）（run_b）"}
    assert merged["multi_horizon"]["mode"] == mh.WEIGHTED and merged["multi_horizon"]["sources"] == {"h24": "run_a", "h168": "run_b"}
    zl, sigma_l = _z(left["pred"][:4].tolist())
    zr, _ = _z(right["pred"][:4].tolist())
    expected = [sigma_l * (0.5 * zl[k] + 0.5 * zr[k]) for k in range(4)]
    assert merged["pred"][:4].tolist() == pytest.approx(expected, rel=1e-13)
    with pytest.raises(ValueError, match="样本行下标与"):
        mh.weighted_members({"h24": left, "h168": {**right, "rows": right["rows"][::-1]}}, hour, weights={"h24": 0.5, "h168": 0.5}, main="h24")
    with pytest.raises(ValueError, match="折号与"):
        mh.weighted_members({"h24": left, "h168": {**right, "fold_ids": right["fold_ids"] + 1}}, hour, weights={"h24": 0.5, "h168": 0.5}, main="h24")


def test_gate_scores_are_cross_sectional_zscores_and_skip_degenerate_sections() -> None:
    hour = np.array([0, 0, 0, 0, 24, 24, 24])
    symbol = np.array([0, 1, 2, 3, 0, 1, 2])
    slow = np.array([0.040, -0.020, 0.060, 0.000, 0.1, 0.2, 0.3])
    gate, stats = mh.gate_scores(hour, symbol, slow)
    z, _ = _z(slow[:4].tolist())
    assert gate == {0: {0: pytest.approx(z[0]), 1: pytest.approx(z[1]), 2: pytest.approx(z[2]), 3: pytest.approx(z[3])}}
    assert stats == {"n_timestamps": 2, "n_timestamps_gated": 1, "n_skipped_sections": 1, "n_rows": 7}
    with pytest.raises(ValueError, match="长度不一致"):
        mh.gate_scores(hour, symbol[:3], slow)


# ======================================================================================
# 二、macro_gate 只拦新开 / 反手，不拦平仓
# ======================================================================================
def _gate_rules(**extra: Any) -> bt.TradingRules:
    return bt.TradingRules(**{**MAPPED, "decision_hours": 24, "macro_gate_min_z": -0.25, **extra})


def test_phase10_decision_gate_blocks_entries_and_reversals_but_never_exits(request: pytest.FixtureRequest) -> None:
    world = request.getfixturevalue("z_world")
    dense = world.dense
    rules = _gate_rules(entry_thresh=0.0020, exit_thresh=0.0004, weight_state_mode=bt.TARGET)  # 状态读上一次的目标权重：手控 w_cur
    # 合约 0 空仓、分数 +0.010（开多）、z = −1.0（逆大周期）→ 拦；合约 1 空仓、+0.010、不在门控里 → 不拦；
    # 合约 2 持多、分数 +0.001（维持）、z = −1.0 → 不碰；合约 3 持多、分数 −0.010（反手做空）、z = +1.0（逆） → 降级只平旧仓；
    # 合约 4 持多、分数 −0.0005（按 24H 平仓）、z = +1.0 → 平仓照旧；合约 5 空仓、分数 +0.010（反手做多）、z = −1.0（逆）→ 降级只平旧仓
    now = Z_START + 10 * 24 * HOUR
    i = dense.hour_index(now)
    for j in range(7):
        dense.valid[j, i] = True
        dense.open[j, i] = dense.close[j, i] = 100.0
        dense.valid[j, i - 1] = True
        dense.close[j, i - 1] = 100.0
    # cs_demean 先去均值：六个合约的目标去均值分数之和为 +0.0205，再加一个空仓合约 6（分数 −0.0205 → 做空新开、不在门控里）让截面均值为 0，
    # 于是去均值后的分数恰是手写的值
    scores = {0: 0.010, 1: 0.010, 2: 0.001, 3: -0.010, 4: -0.0005, 5: 0.010, 6: -0.0205}
    lookup = {(i, j): (value, 0.10) for j, value in scores.items()}
    base = float(bt.base_weight(0.10, rules))
    positions = {j: bt._Pos(qty=1.0, last_price=100.0, w_cur=weight) for j, weight in ((2, base), (3, base), (4, base), (5, -base))}
    gate = {0: -1.0, 2: -1.0, 3: 1.0, 4: 1.0, 5: -1.0}  # 合约 3 / 4 的大周期向上（做空 / 维持多头都不逆）；合约 5 反手做多是逆
    events: list[tuple] = []
    trace: list[tuple] = []
    bt._phase10_decision(
        positions, {}, [0, 1, 2, 3, 4, 5, 6], lookup, i, now, 1.0, rules, [], {}, [0] * 20, dense, [], [0, 0],
        decision_trace=trace, entry_gate=gate, macro_events=events,
    )
    frame = pl.DataFrame(trace, schema=bt.DECISION_TRACE_SCHEMA, orient="row")
    kind = {dense.symbols.index(row["symbol"]): row for row in frame.to_dicts()}
    assert kind[0]["raw_kind"] == "open" and kind[0]["filter_action"] == bt.MACRO_STAY and kind[0]["final_weight"] == 0.0 and kind[0]["order"] is None
    assert kind[1]["raw_kind"] == "open" and kind[1]["filter_action"] is None and kind[1]["final_weight"] > 0.0 and kind[1]["order"] == "open"
    assert kind[2]["raw_kind"] == "hold" and kind[2]["filter_action"] is None and kind[2]["order"] is None and kind[2]["raw_weight"] == pytest.approx(base)
    assert kind[3]["raw_kind"] == "reverse" and kind[3]["filter_action"] == bt.MACRO_EXIT and kind[3]["final_weight"] == 0.0 and kind[3]["order"] == "exit"
    assert kind[4]["raw_kind"] == "exit" and kind[4]["filter_action"] is None and kind[4]["final_weight"] == 0.0 and kind[4]["order"] == "exit"
    assert kind[5]["raw_kind"] == "reverse" and kind[5]["filter_action"] == bt.MACRO_EXIT and kind[5]["final_weight"] == 0.0 and kind[5]["order"] == "exit"
    assert sorted((event[1], event[2]) for event in events) == sorted((dense.symbols[j], action) for j, action in ((0, bt.MACRO_STAY), (3, bt.MACRO_EXIT), (5, bt.MACRO_EXIT)))
    assert kind[6]["raw_kind"] == "open" and kind[6]["filter_action"] is None and kind[6]["final_weight"] < 0.0
    assert sorted(event[8] for event in events) == [-1.0, -1.0, 1.0] and events[0][7] == pytest.approx(0.010) and events[0][3] == "open"  # 事件里的分数是去均值后的
    events.clear()
    bt._phase10_decision({}, {}, [0], {(i, 0): (0.010, 0.10)}, i, now, 1.0, rules, [], {}, [0] * 20, dense, [], [0, 0], entry_gate={0: float("nan")}, macro_events=events)
    assert events == []  # 非有限的门控分数不拦
    with pytest.raises(ValueError, match="负的有限数"):
        bt.TradingRules(**{**MAPPED, "macro_gate_min_z": 0.0})
    with pytest.raises(ValueError, match="只与阶段十映射"):
        bt.TradingRules(**{**MAPPED, "signal_mode": bt.CS_ZSCORE, "macro_gate_min_z": -0.25})
    with pytest.raises(ValueError, match="只与阶段十映射"):
        bt.TradingRules(macro_gate_min_z=-0.25)
    with pytest.raises(ValueError, match="不与 phase_budget"):
        bt.TradingRules(**{**MAPPED, "macro_gate_min_z": -0.25, "phase_budget": (0,)})


def _daily_predictions(dense, *, seed: int, scale: float = 0.02) -> bt.Predictions:
    rng = np.random.default_rng(seed)
    hours = np.arange(dense.hour_index(Z_START), dense.hour_index(Z_END) + 1, 24)
    rows = [(int(h), j) for h in hours for j in range(dense.n_symbols) if rng.random() < 0.85]
    return bt.Predictions(
        hour_idx=np.array([r[0] for r in rows]), symbol_idx=np.array([r[1] for r in rows]), y_hat=rng.normal(0.0, scale, len(rows)),
        sigma_day=np.abs(rng.normal(0.04, 0.02, len(rows))) + 0.005,
    )


def _gate_of(preds: bt.Predictions, seed: int) -> dict[int, dict[int, float]]:
    """每个决策时点一份随机的慢源分数（与预测无关），截面 Z-score 作为门控。"""
    rng = np.random.default_rng(seed)
    gate: dict[int, dict[int, float]] = {}
    for hour in np.unique(preds.hour_idx):
        members = preds.symbol_idx[preds.hour_idx == hour]
        if members.size >= 4:
            z, _ = _z(rng.normal(0.0, 1.0, members.size).tolist())
            gate[int(hour)] = {int(j): float(value) for j, value in zip(members.tolist(), z, strict=True)}
    return gate


# ======================================================================================
# 三、零未来泄漏与全关零回归
# ======================================================================================
def test_macro_gate_is_strictly_causal(request: pytest.FixtureRequest) -> None:
    world = request.getfixturevalue("z_world")
    dense, pools = world.dense, world.pools
    rules = _gate_rules(entry_thresh=0.0030, exit_thresh=0.0006, deadband_post_scale=True, order_risk_review=True, order_review_conservative=True, resize_fraction=0.5)
    base = _daily_predictions(dense, seed=5)
    gate = _gate_of(base, seed=11)
    cut = dense.hour_index(Z_START + 20 * 24 * HOUR)  # t_0：第 20 个决策日
    rng = np.random.default_rng(77)
    future = {hour: ({j: -rng.uniform(0.5, 2.0) for j in members} if hour > cut else members) for hour, members in gate.items()}
    reference = bt.run_backtest(dense, pools, base, rules, T12.AI_COST, start=Z_START, end=Z_END, entry_gate=gate)
    altered = bt.run_backtest(dense, pools, base, rules, T12.AI_COST, start=Z_START, end=Z_END, entry_gate=future)
    upto = cut - dense.hour_index(Z_START) + 1
    assert upto == 20 * 24 + 1 and reference.fills.height > 20
    assert float(np.abs(altered.equity[:upto] - reference.equity[:upto]).max()) == 0.0  # 影响 == 0.0（不是近似）
    cutoff = Z_START + (cut - dense.hour_index(Z_START)) * HOUR
    assert reference.fills.filter(pl.col("time") <= cutoff).equals(altered.fills.filter(pl.col("time") <= cutoff))
    # 门控确实在起作用：全部门控分数取 −2（任何方向的新腿都逆大周期）时成交更少、拦新开 / 拦反手的计数 > 0
    block_all = {hour: {j: -2.0 for j in members} for hour, members in gate.items()}
    blocked = bt.run_backtest(dense, pools, base, rules, T12.AI_COST, start=Z_START, end=Z_END, entry_gate=block_all)
    assert blocked.macro_gate is not None and blocked.macro_gate["counts"]["n_macro_stay"] > 0 and blocked.macro_gate["events"].height == blocked.macro_gate["counts"]["n_macro_stay"] + blocked.macro_gate["counts"]["n_macro_exit"]
    assert reference.macro_gate is not None and reference.macro_gate["counts"]["n_macro_stay"] + reference.macro_gate["counts"]["n_macro_exit"] > 0
    assert blocked.fills.height < reference.fills.height
    assert reference.macro_gate["min_z"] == -0.25 and reference.macro_gate["rule"] == bt.MACRO_GATE_RULE
    # replay：各档的计数与基准档的逐笔事件；6 相位也带门控
    replayed = bt.replay(dense, pools, base, rules, {"0.0800%": T12.AI_COST}, base_tag="0.0800%", start=Z_START, end=Z_END, btc_ret={}, phases=(0, 12), entry_gate=gate)
    assert replayed["levels"]["0.0800%"]["macro_gate"]["n_macro_stay"] == reference.macro_gate["counts"]["n_macro_stay"]
    assert replayed["macro_gate_events"].height == reference.macro_gate["events"].height and set(replayed["phases"]) == {"0", "12"}


def test_macro_gate_off_is_the_legacy_path_and_old_snapshots_render_byte_for_byte(request: pytest.FixtureRequest) -> None:
    world = request.getfixturevalue("z_world")
    rules = bt.TradingRules(**MAPPED)
    assert rules.macro_gate_min_z is None and rules.phase28 is False and "macro_gate_min_z" not in ce._rules_dict(rules)
    on = dataclasses.replace(rules, macro_gate_min_z=-0.25)
    assert ce._rules_dict(on)["macro_gate_min_z"] == -0.25 and bt.PHASE28_TRADING_KEYS == ("macro_gate_min_z",)
    base = _daily_predictions(world.dense, seed=5)
    gate = _gate_of(base, seed=11)
    reference = bt.run_backtest(world.dense, world.pools, base, rules, T12.AI_COST, start=Z_START, end=Z_END)
    assert reference.macro_gate is None and "macro_gate" not in bt.evaluate(reference, btc_ret={})
    with pytest.raises(ValueError, match="打开时必须给出门控分数"):
        bt.run_backtest(world.dense, world.pools, base, on, T12.AI_COST, start=Z_START, end=Z_END)
    with pytest.raises(ValueError, match="只在 trading.macro_gate_min_z 打开时传入"):
        bt.run_backtest(world.dense, world.pools, base, rules, T12.AI_COST, start=Z_START, end=Z_END, entry_gate=gate)
    # 入库运行（没有声明该键的配置）的快照用当前代码重新渲染逐字节相同，resolved.trading 里没有新键
    for name in ("p27_h168_blend_scaled", "p23_blend_base_v2_r1", "p18_or_g2_0"):
        cfg = yaml.safe_load((REPO_ROOT / "configs/indep_ai" / f"{name}.yaml").read_text(encoding="utf-8"))
        mine = ai.snapshot(cfg, ai.load_params(cfg, run_id=name))
        assert mine == (REPO_ROOT / "reports/indep_ai" / name / "config_snapshot.yaml").read_text(encoding="utf-8"), name
        assert "macro_gate_min_z" not in yaml.safe_load(mine)["resolved"]["trading"]


# ======================================================================================
# 四、矩阵照录、格的规则与 weighted 格的落盘
# ======================================================================================
def test_module_registers_the_six_multi_horizon_cells_verbatim() -> None:
    assert ce.P28_MH_MATRIX_PATH == "docs/phase28_matrix.yaml" and ce.P28_MH_STAGE.startswith("阶段二十八")
    assert ce.P28_MH_OUT_DIR == "reports/indep_ai/phase28_mh" and ce.P28_MH_RUNS_DIR == "reports/indep_ai/phase28_mh/runs"
    assert ce.P28_MH_DETAIL_DIR == f"{ce.LOCAL_ROOT}/p28_mh_cells" and ce.P28_MH_PRIMARY == "0.0800%"
    cells = ce.p28_mh_cells(MATRIX)
    assert [cell.id for cell in cells] == ["p28_mh_24_168_eq", "p28_mh_24_168_7030", "p28_mh_24_168_336", "p28_mh_24_gate168", "p28_mh_24_gate336", "p28_mh_24_168_z100"]
    assert [cell.mode for cell in cells] == ["weighted", "weighted", "weighted", "macro_gate", "macro_gate", "weighted"]
    assert [dict(cell.weights) for cell in cells[:3]] == [{"h24": 0.5, "h168": 0.5}, {"h24": 0.7, "h168": 0.3}, {"h24": 0.5, "h168": 0.3, "h336": 0.2}]
    assert [(cell.gate_source, cell.gate_min_z) for cell in cells[3:5]] == [("h168", -0.25), ("h336", -0.25)]
    assert [cell.signal_mode for cell in cells] == ["cs_demean"] * 5 + ["cs_zscore"] and cells[5].entry_thresh == 1.0 and cells[5].exit_thresh == 0.25
    assert [cell.save_group_preds for cell in cells] == [True, True, True, False, False, True]
    assert MATRIX[ce.P28_MH_SECTION]["sources"] == {"h24": "outputs/p23_blend_base_v2_r1", "h168": "outputs/p27_h168_blend_scaled", "h336": "outputs/p27_h336_blend_28"}
    assert float(MATRIX[ce.P28_MH_SECTION]["macro_gate_threshold"]) == -0.25 and ce.P28_MH_RESIZE_FRACTION == 0.5 and ce.P28_MH_REGIME == "defensive"
    assert ce.p28_mh_find_cell(MATRIX, "p28_mh_24_gate336").gate_source == "h336"
    with pytest.raises(KeyError):
        ce.p28_mh_find_cell(MATRIX, "p28_mh_none")
    with pytest.raises(ValueError, match="mode 只能是"):
        ce.Cell28(id="x", mode="other", weights=(("h24", 1.0),), gate_source=None, gate_min_z=None)
    with pytest.raises(ValueError, match="权重必须是正数且和为 1"):
        ce.Cell28(id="x", mode="weighted", weights=(("h24", 0.5),), gate_source=None, gate_min_z=None)
    with pytest.raises(ValueError, match="gate_min_z"):
        ce.Cell28(id="x", mode="macro_gate", weights=(("h24", 1.0),), gate_source="h168", gate_min_z=0.25)


def test_cell_rules_only_change_the_registered_keys() -> None:
    plain = ai.load_params(yaml.safe_load((REPO_ROOT / ce.P28_MH_RULES_CONFIG).read_text(encoding="utf-8"))).rules
    for cell in ce.p28_mh_cells(MATRIX):
        rules = ce.p28_mh_rules(REPO_ROOT, cell)
        assert rules.signal_mode == cell.signal_mode and rules.entry_thresh == cell.entry_thresh and rules.exit_thresh == cell.exit_thresh
        assert rules.resize_fraction == 0.5 and rules.regime_scale_mode == "defensive" and rules.regime_defillama_lag == 1 and rules.execution_watch
        assert rules.macro_gate_min_z == cell.gate_min_z and rules.phase28 == (cell.mode == "macro_gate")
        unchanged = {key: value for key, value in dataclasses.asdict(plain).items() if key not in ("signal_mode", "entry_thresh", "exit_thresh", "resize_fraction", "regime_scale_mode", "regime_defillama_lag", "execution_watch", "macro_gate_min_z")}
        mine = {key: value for key, value in dataclasses.asdict(rules).items() if key in unchanged}
        assert mine == unchanged and rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative and rules.decision_hours == 24
        assert rules.funding_filter_24h_cap == 0.0008 and rules.rebalance_deadband == 0.03 and rules.net_exposure_cap == 0.20


def test_weighted_cell_writes_group_predictions_with_source_sha256(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    n, start = 40, Z_START - 90 * 24 * HOUR
    hours = np.repeat(np.arange(0, 24 * (n // 4), 24), 4).astype(np.int64)  # 10 个决策时点 × 4 个成员：每个截面都可合成
    symbols = np.tile(np.arange(4), n // 4)
    table = SimpleNamespace(start=start, symbols=["A", "B", "C", "D"], hour_idx=hours, symbol_idx=symbols, y=rng.normal(0.0, 0.05, n), sigma_day=np.full(n, 0.04))
    world = SimpleNamespace(table=table)
    cell = ce.p28_mh_find_cell(MATRIX, "p28_mh_24_168_336")
    worlds = ce.P28Worlds(REPO_ROOT, out_root=tmp_path)
    registry = {name: {"run_id": f"run_{name}", "dir": f"outputs/run_{name}", "sha256": {g: "0" * 64 for g in ("g1", "g2", "g3")}, "member_keys": {g: [f"{s}（run_{name}）" for s in (42, 1024, 2026)] for g in ("g1", "g2", "g3")}} for name in cell.sources}
    members, blend = {}, {}
    for group in ("g1", "g2", "g3"):
        merged = mh.weighted_members({name: _member(list(range(n)), rng.normal(0.0, 0.01, n).tolist()) for name in cell.sources}, hours, weights=dict(cell.weights), main="h24", labels={name: f"run_{name}" for name in cell.sources})
        members[group] = merged
        blend[group] = {**merged["multi_horizon"], "n_skipped_few_members": 1}  # 让回读核对走「不可核对」分支（这里的世界不是完整样本表）
    folder, digests = ce.p28_mh_write_group_preds(REPO_ROOT, cell, worlds, world, members, registry, blend)
    assert folder == tmp_path / ce.LOCAL_ROOT / cell.id and set(digests) == {"g1", "g2", "g3"}
    for group in ("g1", "g2", "g3"):
        path = folder / f"predictions_{group}.parquet"
        assert ai.sha256_file(path) == digests[group]
        frame = pl.read_parquet(path)
        assert frame.columns == list(ai.PREDICTION_COLUMNS) and frame.height == n
        assert frame.equals(frame.sort(["fold", "timestamp", "symbol"]))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["kind"] == ce.P28_MH_REGISTRY_KIND and summary["multi_horizon"]["mode"] == mh.WEIGHTED and summary["smoke"] is False
    assert [item["run_id"] for item in summary["multi_horizon"]["sources"]] == ["run_h24", "run_h168", "run_h336"]
    assert set(summary["runs"]["g1"]["training"]["members"]) == {f"42（a）（run_{name}）" for name in cell.sources}
    manifest = json.loads((folder / ce.P28_MH_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["written"] == {f"predictions_{g}.parquet": d for g, d in digests.items()} and manifest["reuse_gate"].startswith("not_verifiable")
    assert yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]["run"]["name"] == cell.id
    again, digests_again = ce.p28_mh_write_group_preds(REPO_ROOT, cell, worlds, world, members, registry, blend)
    assert again == folder and digests_again == digests  # 逐字节相同即复用
    members["g1"] = {**members["g1"], "pred": members["g1"]["pred"] + 1e-3}
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.p28_mh_write_group_preds(REPO_ROOT, cell, worlds, world, members, registry, blend)
    assert ce.p28_mh_summary_path(REPO_ROOT, cell) == REPO_ROOT / "reports/indep_ai/phase28_mh/runs" / cell.id / "summary.json"
