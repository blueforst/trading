"""阶段十七-ENG · 底层工程化修复（docs/PHASE17_ENG_FIX_SPEC.md；任务书 Step 2 / Step 4）。

一、``trading.deadband_post_scale`` 默认关闭、字段位置与取值校验；关闭时账本 / 成交 / 决策追踪与改动前的黄金摘要逐字节相同
    （摘要取自基线提交 ``ad633dc`` 上的未改动代码）；开启后同向调仓一律在账户级缩放之后比死区；
二、``position_episodes`` 的浮点残渣清零并与 ``turnover.holding_episodes`` 的段切分 / 逐段净损益对齐；
三、``cost_aware`` 在 λ_f = λ_g = 0 时的纯监督快速路径与完整路径（λ = 0 仍回放）等价，且不准备回放专用输入；
四、组级预测复用的汇总文案（验收遗留 L2）；
五、新运行的配置快照把仓内路径记成 POSIX 相对路径（修复 4），仓外路径与历史快照的读法不变；
六、四份零重训验证配置只换 ``run.name`` 与一个开关。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase10_ai_r15 as T10
import test_phase9_indep_ai as T9
from src.config import REPO_ROOT, repo_path_text
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import turnover as tv
from src.indep_ai import universe as un

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
HOUR = dt.timedelta(hours=1)
D = 0.03
# 基线提交 ad633dc 的未改动代码在阶段十六冒烟世界（configs/indep_ai/p16_nr_m0.yaml 的规则，no_reversal 关 / 开）上的黄金摘要
GOLDEN = {
    "mapping": {
        "ledger": 'fae13bd5a9945e5b390960fe60822d4f4a74bed44cd11abe06a5aea21687160d',
        "fills": '2efd933e836cd528a07f9ac5204f8e2e7da3072a9e6743452fd6eda8c58d4f62',
        "trace": 'd74a9daef2e298ebc6dc452f4f1718ffc86b5b908fbd598846ae4b696d894094',
        "symbols": '4b3eb195fb0387dd3b54ab73c29e2db834582fea46b6632844489fe9a77153be',
        "pnl": 'dec948707463d32cc98959ad8c17f7e0b9aa09ded2ab0e19c5deb2951cdb3b13',
        "counts": 'f2a992dce11007902f2f74f6f68a25133ec334882b79b900bbc228e25b439279',
        "n_fills": 936,
    },
    "no_reversal": {
        "ledger": 'aa5bc56b1b15e052a39b92690a8f2b90a4e4b1b9b18e125c0dd946dc3812fb33',
        "fills": 'ef1707ecd47a919f766904fca3c6bc14a38956898970dd90ff5d80b5c51ef596',
        "trace": '35fcb948a71454edb135923685c24e5a5e92675d11c027af35f8a582f21453d2',
        "symbols": '420f80b630453fd85593fd0361694557fd31f1700cd86838ce5b77971eb999af',
        "pnl": 'b2de262f79a75d7849f577f11e19816bd4b7c223ce2fb04a3aca427dc960d448',
        "counts": 'a1adb1148e1ff82041b33e9746333996ad1af26578c5ef6c5d211bf5e95ed828',
        "n_fills": 932,
    },
}
N_EPISODES = {"mapping": 264, "no_reversal": 261}  # 两条账本的持仓段数（改动前 position_episodes 因浮点残渣多切出 2 / 3 段）
P17_RUNS = {"g2_0": "p13a_base", "m0": "p14_g2_p", "m2": "p15_m2_mlp_384", "c0_seq": "p16_c0_seq"}  # 本轮验证场次 → 复用其样本外预测的源运行


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _frame_digest(frame: pl.DataFrame) -> str:
    return "empty" if frame.height == 0 else _text_digest("|".join(frame.columns) + "\n" + frame.write_csv())


@pytest.fixture(scope="module")
def smoke() -> SimpleNamespace:
    """阶段十六的冒烟世界：合成面板 + 合成样本外预测；``runs`` 是 (no_reversal, deadband_post_scale) 四种组合下的带追踪重放。"""
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((AI_DIR / "p16_nr_m0.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=7)
    cost = params.cost.levels[params.cost.base_tag]
    runs = {}
    for flip in (False, True):
        for post in (False, True):
            rules = dataclasses.replace(params.rules, no_reversal=flip, deadband_post_scale=post)
            runs[(flip, post)] = tv.traced_replay(dense, pools, preds, rules, cost, start=world.oos_start, end=world.oos_end)
    return SimpleNamespace(params=params, dense=dense, pools=pools, preds=preds, cost=cost, rules=params.rules, runs=runs)


# ======================================================================================
# 一、缩放后死区：默认关闭、字段位置、关闭时逐字节不变
# ======================================================================================
def test_deadband_post_scale_defaults_off_and_sits_right_before_no_reversal():
    rules = bt.TradingRules()
    names = [field.name for field in dataclasses.fields(bt.TradingRules)]
    assert rules.deadband_post_scale is False and not rules.phase17 and bt.PHASE17_TRADING_KEYS == ("deadband_post_scale",)
    assert names.index("deadband_post_scale") == names.index("no_reversal") - 1  # 任务书：放在 no_reversal 之前
    assert names[-12:] == [*names[names.index("deadband_post_scale") + 1 :]]  # 旧键的倒数位置全部不变
    with pytest.raises(ValueError, match="deadband_post_scale"):
        bt.TradingRules(deadband_post_scale=True)  # 阶段九原映射上没有账户级缩放，开关无意义
    on = bt.TradingRules(signal_mode=bt.CS_DEMEAN, deadband_post_scale=True)
    assert on.phase10 and on.phase17 and bt.TradingRules(signal_mode=bt.CS_DEMEAN).phase17 is False
    assert "DEADBAND_POST_SCALE_RULE" in bt.__all__ and "QTY_TOLERANCE" in bt.__all__ and bt.QTY_TOLERANCE == 1e-12


@pytest.mark.parametrize("name", ("p16_nr_m0", "p13a_base", "p14_g2_p", "p15_m2_mlp_384", "p16_c0_seq", "p9_ai_b2_lgbm"))
def test_switch_off_keeps_the_config_line_the_fingerprint_and_the_snapshot_byte_identical(name):
    cfg = yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    params = ai.load_params(cfg)
    assert params.rules.deadband_post_scale is False and "缩放后死区" not in params.config_line()
    document = yaml.safe_load(ai.snapshot(cfg, params))
    assert "deadband_post_scale" not in json.dumps(document["resolved"])  # 未声明的键不进快照
    assert "trading.deadband_post_scale" not in T10.flat_config(document["resolved"])
    if params.rules.phase10:
        turned = {**cfg, "trading": {**cfg["trading"], "deadband_post_scale": True}}
        on = ai.load_params(turned)
        assert on.rules.deadband_post_scale and "缩放后死区" in on.config_line()
        resolved = yaml.safe_load(ai.snapshot(turned, on))["resolved"]
        assert resolved["trading"]["deadband_post_scale"] is True
        assert (resolved["trading"].get("no_reversal") is cfg["trading"]["no_reversal"]) if "no_reversal" in cfg["trading"] else "no_reversal" not in resolved["trading"]
    else:
        with pytest.raises(ValueError, match="deadband_post_scale"):
            ai.load_params({**cfg, "trading": {**cfg["trading"], "deadband_post_scale": True}})


def test_p17_configs_only_flip_the_one_switch_and_declare_the_seal():
    for code, source in (("g2_0", "p13a_base"), ("m0", "p14_g2_p"), ("m2", "p15_m2_mlp_384"), ("c0_seq", "p16_c0_seq")):
        source_cfg = yaml.safe_load((AI_DIR / f"{source}.yaml").read_text(encoding="utf-8"))
        mine = yaml.safe_load((AI_DIR / f"p17_db_{code}.yaml").read_text(encoding="utf-8"))
        assert {key: value for key, value in T10.flat_config(mine).items() if key not in ("run.name", "trading.deadband_post_scale")} == {
            key: value for key, value in T10.flat_config(source_cfg).items() if key != "run.name"
        }, code
        assert mine["run"]["name"] == f"p17_db_{code}" and mine["trading"]["deadband_post_scale"] is True and "deadband_post_scale" not in source_cfg["trading"]
        assert mine["data"]["sealed_from"] == "2026-06-01 00:00:00" and ai.load_params(mine).rules.deadband_post_scale
        assert ai.load_params(mine).run_id.startswith("p17_")
    assert sorted(path.stem for path in AI_DIR.glob("p17_*.yaml")) == ["p17_db_c0_seq", "p17_db_g2_0", "p17_db_m0", "p17_db_m2"]


# ======================================================================================
# 二、开关关闭：与基线提交 ad633dc 的黄金摘要逐字节相同；开启：同向调仓一律在账户级缩放之后比死区
# ======================================================================================
def _digests(result: bt.BacktestResult) -> dict[str, Any]:
    assert result.decision_trace is not None
    return {
        "ledger": _frame_digest(result.ledger), "fills": _frame_digest(result.fills), "trace": _frame_digest(result.decision_trace),
        "symbols": _frame_digest(result.symbols), "pnl": _text_digest(repr(sorted(result.pnl.items()))),
        "counts": _text_digest(repr(sorted(result.counts.items()))), "n_fills": int(result.fills.height),
    }


def _mechanical_legs(result: bt.BacktestResult, dense: un.DensePanel) -> int:
    """阶段十六归因标签「状态机：与缩放后的仓位比较出了死区（账户级缩放随即抵消）」的腿数。"""
    return _legs(result, dense).filter(pl.col("trigger") == tv.T_RESIZE_OTHER).height


def _legs(result: bt.BacktestResult, dense: un.DensePanel) -> pl.DataFrame:
    """一份带追踪的账本的逐腿明细（含触发归因与追踪字段）。"""
    assert result.decision_trace is not None
    return tv.classify_legs(tv.attach_decisions(tv.split_legs(result.fills), result.decision_trace, dense), deadband=D)


def _cancelled_legs(result: bt.BacktestResult, dense: un.DensePanel) -> int:
    """机械自磨损的严格口径：状态机给出的同向调仓里，账户级缩放之后的目标仍在当前权重死区以内（「随即被抵消」）的腿数——
    正是开关打开后一律不再发出的那一类。"""
    resizes = _legs(result, dense).filter((pl.col("kind") == bt.RESIZE) & (pl.col("raw_kind") == bt.RESIZE))
    return int(resizes.filter((pl.col("final_weight") - pl.col("book_weight")).abs() <= D).height)


@pytest.mark.parametrize("flip, label", ((False, "mapping"), (True, "no_reversal")))
@pytest.mark.slow
def test_switch_off_reproduces_the_baseline_digests_byte_for_byte(smoke: SimpleNamespace, flip: bool, label: str):
    assert _digests(smoke.runs[(flip, False)]) == GOLDEN[label]


@pytest.mark.parametrize("flip", (False, True))
@pytest.mark.slow
def test_switch_on_resizes_only_beyond_the_post_scale_deadband(smoke: SimpleNamespace, flip: bool):
    before, after = smoke.runs[(flip, False)], smoke.runs[(flip, True)]
    trace = after.decision_trace
    resizes = trace.filter(pl.col("final_kind") == bt.RESIZE)
    sent, suppressed = resizes.filter(pl.col("order").is_not_null()), resizes.filter(pl.col("order").is_null())
    gap = (pl.col("final_weight") - pl.col("book_weight")).abs()
    assert suppressed.height > 0 and (suppressed.select(gap.alias("gap"))["gap"] <= D).all()  # 没出缩放后死区的状态机调仓被抑制
    assert after.counts["n_suppressed_resize"] == suppressed.height and "n_suppressed_resize" not in before.counts  # 账本登记被抑制的笔数（只在开关打开时）
    assert (sent.select(gap.alias("gap"))["gap"] > D).all()  # 发出去的每一笔状态机调仓都出了缩放后的死区
    assert resizes["state_weight"].abs().min() > 0.0 and set(resizes["raw_kind"].unique().to_list()) == {bt.RESIZE}
    others = trace.filter(pl.col("final_kind").is_in([bt.OPEN, bt.REVERSE, bt.EXIT, bt.EXIT_POOL, bt.EXIT_FLIP]))
    assert others["order"].is_null().sum() == 0 and (others["order"] == others["final_kind"]).all()  # 开仓 / 反手 / 平仓 / 退池照常发出
    assert _cancelled_legs(before, smoke.dense) > 0 and _cancelled_legs(after, smoke.dense) == 0  # 机械自磨损归零
    legacy = _legs(after, smoke.dense).filter(pl.col("trigger") == tv.T_RESIZE_OTHER)
    assert legacy.height < _mechanical_legs(before, smoke.dense) and (legacy.select(gap.alias("gap"))["gap"] > D).all()
    # 阶段十六的标签按「定仓权重变化 / 盯市漂移」判定：缩放后仍出死区的状态机调仓（账户级缩放在两次决策之间变了）不是空转，
    # 开关不抑制它们——它们仍然带着那个标签，验证报告把这一类单列
    assert after.identity_error < 1e-12 and after.counts["n_fills"] < before.counts["n_fills"]
    kinds = lambda result: sorted(result.fills.group_by("kind").len().sort("kind").rows())  # noqa: E731
    assert [kind for kind, _ in kinds(after)] == [kind for kind, _ in kinds(before)]  # 动作种类不变，只是少了空转的同向调仓


def _one_decision(rules: bt.TradingRules, *, state_weight: float, stale: float | None) -> tuple:
    """一个决策点的手算场景：持有 A（状态权重 ``state_weight``），A / B 的去均值分数 +0.0015 / −0.0015（A 不开不不平、B 不开），
    组合波动缩放落到下限 0.25 → 状态机要求调到 0.15，缩放后的最终目标是 0.0375。"""
    dense = T9.dense_of([*T9.bars(T9.A, [100.0] * 48), *T9.bars(T9.B, [50.0] * 48)], n_hours=48)
    j, k, i = dense.index_of(T9.A), dense.index_of(T9.B), 24
    positions = {j: bt._Pos(qty=state_weight / 100.0, last_price=100.0, w_cur=state_weight)}
    pending = {} if stale is None else {j: bt._Order(stale, dense.time_of(i), stale, bt.RESIZE)}
    lookup = {(i, j): (0.006, 0.01), (i, k): (0.003, 0.01)}
    day_equity = [1.0 + 0.10 * (-1) ** n for n in range(16)]  # 日收益大幅摆动 → s_vol = 0.25
    counts, trace = dict.fromkeys(bt.COUNT_KEYS, 0), []
    _, row = bt._phase10_decision(
        positions, pending, [j, k], lookup, i, dense.time_of(i), 1.0, rules, day_equity, {}, counts, dense, [], [0, 0], decision_trace=trace
    )
    return positions, pending, row, pl.DataFrame(trace, schema=bt.DECISION_TRACE_SCHEMA, orient="row")


@pytest.mark.parametrize("mode", (bt.TARGET, bt.MTM))
def test_a_suppressed_resize_cancels_the_stale_order_and_keeps_the_target_weight_in_target_mode(mode):
    common = {"signal_mode": bt.CS_DEMEAN, "weight_state_mode": mode, "portfolio_vol_target_ann": 0.15, "deadband_post_scale": True}
    on, off = bt.TradingRules(**common), bt.TradingRules(**{**common, "deadband_post_scale": False})
    positions, pending, row, trace = _one_decision(on, state_weight=0.03, stale=0.0375)
    assert row[-1] == 0 and pending == {}  # 不发指令；顺延未成交的旧调仓指令撤销
    assert positions[next(iter(positions))].w_cur == (0.03 if mode == bt.TARGET else pytest.approx(0.0375))  # target：保留上一次的目标权重；mtm：照常记最终目标
    mine = trace.filter(pl.col("symbol") == T9.A)
    assert mine["final_kind"].to_list() == [bt.RESIZE] and mine["order"].to_list() == [None] and mine["prev_target"].to_list() == [0.03]
    positions, pending, row, _ = _one_decision(off, state_weight=0.03, stale=0.0375)
    assert row[-1] == 1 and pending[next(iter(pending))].kind == bt.RESIZE and pending[next(iter(pending))].weight == pytest.approx(0.0375)
    assert positions[next(iter(positions))].w_cur == pytest.approx(0.0375)
    for rules in (on, off):  # 缩放后仍然出了死区（0.0375 对 0.10）：照常发出，两种模式下行为相同
        positions, pending, row, _ = _one_decision(rules, state_weight=0.10, stale=0.10)
        assert row[-1] == 1 and pending[next(iter(pending))].kind == bt.RESIZE and pending[next(iter(pending))].weight == pytest.approx(0.0375)
        assert positions[next(iter(positions))].w_cur == pytest.approx(0.0375)


# ======================================================================================
# 三、position_episodes：浮点残渣清零，与 turnover.holding_episodes 的段切分和逐段净损益对齐
# ======================================================================================
START = dt.datetime(2024, 3, 1, tzinfo=T9.UTC)


def _fills(rows: list[tuple[str, str, float]], start: dt.datetime = START) -> pl.DataFrame:
    """``(合约, 动作, 数量变动)`` → 一份成交明细；价格恒为 10、费率 0.0008，时间逐小时递增。"""
    return pl.DataFrame(
        {
            "time": [start + k * HOUR for k in range(len(rows))], "symbol": [row[0] for row in rows], "kind": [row[1] for row in rows],
            "price": [10.0] * len(rows), "qty_delta": [row[2] for row in rows], "notional": [10.0 * row[2] for row in rows],
            "fee_rate": [0.0008] * len(rows), "fee": [abs(10.0 * row[2]) * 0.0008 for row in rows], "weight": [0.05] * len(rows),
            "priced_by": ["open"] * len(rows),
        },
        schema=bt.FILL_SCHEMA,
    )


def _assert_aligned(dense: un.DensePanel, fills: pl.DataFrame, expected: int) -> None:
    """两个函数切出的持仓段：段数、开平时刻、方向逐项相同，逐段与合计的净损益误差 < 1e-12。"""
    mine, theirs = bt.position_episodes(dense, fills), tv.holding_episodes(dense, fills)
    assert mine.height == theirs.height == expected
    mine = mine.sort("symbol", "entry_time")
    theirs = theirs.sort("symbol", "entry_time")
    assert mine["symbol"].to_list() == theirs["symbol"].to_list() and mine["direction"].to_list() == theirs["direction"].to_list()
    assert mine["entry_time"].to_list() == theirs["entry_time"].to_list() and mine["exit_time"].to_list() == theirs["exit_time"].to_list()
    assert mine["holding_hours"].to_list() == theirs["holding_hours"].to_list()
    for left, right in (("price_pnl", "price_pnl"), ("funding_pnl", "funding"), ("fees", "fees"), ("unrealized_end", "unrealized_end"), ("net_pnl", "net_pnl")):
        assert np.max(np.abs(mine[left].to_numpy() - theirs[right].to_numpy())) < 1e-12, (left, right)
    assert abs(float(mine["net_pnl"].sum()) - float(theirs["net_pnl"].sum())) < 1e-12


def test_position_episodes_clears_the_float_residue_of_incremental_quantities():
    naive = 0.1 + 0.2 - 0.3
    assert naive != 0.0 and abs(naive) < 1e-16  # 按增量累加：全平之后留下 5.6e-17 的残渣
    dense = T9.dense_of([*T9.bars(T9.A, [10.0] * 48), *T9.bars(T9.B, [10.0] * 48)], n_hours=48)
    a, b = T9.A, T9.B
    # 0.1 + 0.2 − 0.3：全平后再开仓是一段新的持仓，不是上一段的「同向调仓」
    _assert_aligned(dense, _fills([(a, "open", 0.1), (a, "resize", 0.2), (a, "exit", -0.3), (a, "open", 0.2), (a, "exit", -0.2)]), 2)
    # 反手之后再平仓同样留残渣；两个合约的成交交错，段按合约各自切
    rows = [(a, "open", 0.1), (b, "open", -0.4), (a, "resize", 0.2), (a, "reverse", -0.5), (a, "exit", 0.2), (b, "exit", 0.4), (a, "open", 0.1), (b, "open", 0.3)]
    _assert_aligned(dense, _fills(rows), 5)  # A 三段（多 → 反手成空 → 平后再开多）、B 两段
    for kind in bt.EXIT_KINDS:  # 每一种明确全平的成交动作之后都精确回到空仓
        _assert_aligned(dense, _fills([(a, "open", 0.1), (a, "resize", 0.2), (a, kind, -0.3), (a, "open", 0.1)]), 2)
    _assert_aligned(dense, _fills([(a, "open", 0.1), (a, "resize", 0.2)]), 1)  # 期末仍持仓：按最后有效收盘价挂在账上
    episodes = bt.position_episodes(dense, _fills([(a, "open", 0.1), (a, "resize", 0.2), (a, "exit", -0.3), (a, "open", 0.2), (a, "exit", -0.2)]))
    assert episodes["entry_hour"].to_list() == [0, 3] and episodes["exit_hour"].to_list() == [2, 4] and episodes["n_resizes"].to_list() == [1, 0]
    assert episodes["is_open"].to_list() == [False, False] and bt.position_episodes(dense, _fills([])).height == 0


@pytest.mark.parametrize("flip, label", ((False, "mapping"), (True, "no_reversal")))
@pytest.mark.slow
def test_position_episodes_match_holding_episodes_on_the_smoke_ledgers(smoke: SimpleNamespace, flip: bool, label: str):
    for post in (False, True):
        result = smoke.runs[(flip, post)]
        _assert_aligned(smoke.dense, result.fills, N_EPISODES[label] if not post else tv.holding_episodes(smoke.dense, result.fills).height)
        episodes = bt.position_episodes(smoke.dense, result.fills)
        assert abs(float(episodes["net_pnl"].sum()) - result.pnl["net"]) < 1e-12  # 各段净损益之和 = 账本的净损益
        assert episodes["is_open"].sum() == result.counts["n_open_end"]


# ======================================================================================
# 四、cost_aware：λ_f = λ_g = 0 的纯监督快速路径与完整路径等价
# ======================================================================================
def _loaded(name: str) -> dict[str, Any]:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ca_world() -> ai.World:
    return ai.build_world(ai.smoke_params(ai.load_params(_loaded("p16_c0_seq"))), smoke=True)


@pytest.mark.slow
def test_c0_seq_fast_path_skips_the_replay_inputs_and_matches_the_full_replay_with_zero_coefficients(ca_world: ai.World, monkeypatch) -> None:
    torch = pytest.importorskip("torch")

    params = ai.smoke_params(ai.load_params(_loaded("p16_c0_seq")))
    assert params.cost_aware is not None and params.cost_aware.enabled is False  # λ_f = λ_g = 0
    fit, _, _ = ai.split_indices(ca_world.table, ca_world.codes, 0)
    mask = np.ones((fit.size, len(ca.AUX_NAMES)), dtype=bool)  # 辅助头标签全部有效（prepare_chunks 只用它算辅助头的批内下标）
    chunks = ca.build_chunks(ca_world.table.hour_idx[fit], ca.panel_start_day(ca_world.dense), params.cost_aware.chunk_days)
    fast = ca.prepare_chunks(chunks, ca_world.table, fit, mask[: fit.size], "cpu", replay=False)
    full = ca.prepare_chunks(chunks, ca_world.table, fit, mask[: fit.size], "cpu")
    assert len(fast) == len(full) == len(chunks) > 0
    for quick, whole, chunk in zip(fast, full, chunks, strict=True):
        assert quick.decisions is None and quick.group is None and quick.counts is None and quick.keys == {}
        assert quick.hours.size == quick.symbols.size == quick.sigma.size == 0 and quick.n_decisions == chunk.decisions.size
        assert quick.rows == whole.rows and quick.n_decisions == whole.n_decisions and whole.keys  # 完整路径带齐回放输入
        assert torch.equal(quick.index, whole.index) and torch.equal(quick.picks[0], whole.picks[0]) and np.array_equal(quick.picks[1], whole.picks[1])
    calls: list[int] = []
    original = bt.run_backtest

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ca.bt, "run_backtest", spy)
    quick_fit = ca.fit_predict_cost_aware(ca_world, params, 0, 5)
    assert calls == [] and quick_fit.info["cost_aware"]["n_decision_rows"] > 0 and quick_fit.info["cost_aware"]["best"] is None
    monkeypatch.setattr(ca.CostAwareParams, "enabled", property(lambda self: True))  # 强制走完整路径：λ = 0 的回放照做，交易项乘 0
    whole_fit = ca.fit_predict_cost_aware(ca_world, params, 0, 5)
    assert calls and whole_fit.info["cost_aware"]["best"] is not None and whole_fit.info["n_epochs"] == quick_fit.info["n_epochs"]
    assert np.isfinite(quick_fit.pred_test).all() and np.isfinite(whole_fit.pred_test).all()
    assert float(np.max(np.abs(quick_fit.pred_test - whole_fit.pred_test))) <= 1e-6  # 任务书：与完整路径的最大误差 <= 1e-6（监督项逐位相同）
    assert quick_fit.info["best_epoch"] == whole_fit.info["best_epoch"]
    assert quick_fit.info["cost_aware"]["n_decision_rows"] == whole_fit.info["cost_aware"]["n_decision_rows"]
    assert [entry["val_loss"] for entry in quick_fit.info["history"]] == [entry["val_loss"] for entry in whole_fit.info["history"]]


# ======================================================================================
# 五、组级预测复用的汇总文案（验收遗留 L2）与仓内相对路径（修复 4）
# ======================================================================================
def _reuse_line(summary: dict[str, Any]) -> str:
    return next(line for line in rp.summary_header(summary) if line.startswith("- 样本外预测：复用"))


def test_group_level_reuse_wording_names_the_real_granularity():
    summary = json.loads((REPO_ROOT / "reports" / "indep_ai" / "p14_g2_pd" / "summary.json").read_text(encoding="utf-8"))
    reused = summary["reused_predictions_from"]
    assert reused["granularity"] == "ensemble_group" and summary["ensemble"]["n_groups"] == 3
    line = _reuse_line(summary)
    assert f"3 个集成组级预测文件各 {reused['n_predictions_per_group']:,} 行完整" in line and "每个种子" not in line and "逐成员逐折" in line
    per_seed = json.loads(json.dumps(summary))
    per_seed["reused_predictions_from"] = {key: value for key, value in reused.items() if key not in ("granularity", "n_predictions_per_group")}
    line = _reuse_line(per_seed)
    assert f"每个种子 {reused['n_predictions_per_seed']:,} 行预测完整" in line and "集成组级" not in line  # 逐种子复用的原文不变
    assert "缩放后死区" not in "\n".join(rp.summary_header(summary))  # 老汇总没有这个键就没有这一行


def test_reused_sources_inside_the_repository_are_registered_relative(tmp_path: Path):
    inside, outside = REPO_ROOT / "outputs" / "p13a_base", tmp_path / "outputs" / "seed_run"
    assert ai.reuse_source_text(inside) == "outputs/p13a_base" and ai.reuse_source_text(outside) == outside.as_posix()
    assert ai.resolve_existing("outputs/p13a_base") == inside.resolve() and ai.resolve_sources("outputs/p13a_base") == [inside.resolve()]


def test_new_snapshots_store_in_repository_paths_as_posix_relative_paths(tmp_path: Path):
    assert repo_path_text(REPO_ROOT / "outputs" / "x") == "outputs/x" and repo_path_text(REPO_ROOT) == "."
    assert repo_path_text(Path("outputs") / "rel") in ("outputs/rel", "outputs\\rel") and repo_path_text(tmp_path / "y") == str(tmp_path / "y")  # 仓外路径原样
    from src.basis_ls import report as basis_report
    from src.carry import report as carry_report
    from src.cta import pipeline as cta_pipeline
    from src.oi_rev import report as oi_report

    for serialize in (rp.yamlable, carry_report.yamlable, oi_report.yamlable, basis_report.yamlable, cta_pipeline._yamlable):
        assert serialize({"in": REPO_ROOT / "reports" / "x", "out": tmp_path}) == {"in": "reports/x", "out": str(tmp_path)}
    for name in ("p13a_base", "p14_g2_p", "p15_m2_mlp_384", "p16_c0_seq", "p17_db_m2"):
        cfg = _loaded(name)
        document = yaml.safe_load(ai.snapshot(cfg, ai.load_params(cfg)))
        landed = REPO_ROOT / "reports" / "indep_ai" / name / "config_snapshot.yaml"
        if landed.exists():  # 原始配置段与已入库快照逐键相同：改的只是 resolved 段里路径的写法
            assert document["config"] == yaml.safe_load(landed.read_text(encoding="utf-8"))["config"], name
        resolved = document["resolved"]
        assert resolved["run"]["output_dir"] == "outputs" and resolved["run"]["reports_dir"] == "reports/indep_ai"
        assert resolved["data"]["panel_dir"] == "outputs/p13a_dev_panels/panel" and "\\" not in json.dumps(resolved)
        assert str(REPO_ROOT) not in json.dumps(resolved)  # 新快照不再嵌入机器专属的检出目录


def test_landed_path_normalization_maps_every_checkout_spelling_to_the_same_relative_path(tmp_path: Path):
    """已入库快照里嵌着生成时的检出目录：主检出、各 ``trading_wt_*``、盘符任意、分隔符任意（含 JSON 转义后的双反斜杠）的写法
    归一后都是同一个仓内相对 POSIX 路径；仓外路径、临时目录下的伪造入库树与仓内相对路径原样不动。"""
    import landed_paths as lp

    main = "E:" + "\\" + "E_workspace" + "\\" + "trading"
    escaped = "E:\\\\E_workspace\\\\trading\\\\outputs\\\\p13a_base"  # JSON 转义后的文本（每个分隔符是两个反斜杠字符）
    for spelled in (main + "\\outputs\\p13a_base", "E:/E_workspace/trading/outputs/p13a_base", escaped,
                    "E:\\E_workspace\\trading_wt_p17_base\\outputs\\p13a_base", "D:\\x\\y\\trading\\outputs\\p13a_base", str(REPO_ROOT / "outputs" / "p13a_base")):
        assert lp.normalize_text(f"- 数据：`{spelled}`，x") == "- 数据：`outputs/p13a_base`，x", spelled
    assert lp.normalize_text(json.dumps({"dir": main + "\\outputs\\p13a_base"})) == json.dumps({"dir": "outputs/p13a_base"})
    assert lp.normalize_text(f'{{"dir": "{escaped}", "n": 1}}') == '{"dir": "outputs/p13a_base", "n": 1}'
    assert lp.normalize_text(main + "\\outputs") == "outputs" and lp.normalize_text(main + "\\data\\panel  # 注释") == "data/panel  # 注释"
    assert lp.normalize_text(f"{main}\\outputs\\a 与 {main}\\reports\\b)") == "outputs/a 与 reports/b)"
    unchanged = ("E:\\E_workspace\\other\\outputs\\x", "C:\\Users\\someone\\outputs\\a", "outputs/p13a_base", main + "\\srcdata\\x", main + "\\README.md",
                 str(tmp_path / "reports" / "a" / "summary.json"), str(REPO_ROOT.parent / "elsewhere" / "outputs" / "a"))
    for text in unchanged:
        assert lp.normalize_text(text) == text, text
    twice = lp.normalize_text(main + "\\outputs\\p13a_base")
    assert lp.normalize_text(twice) == twice  # 幂等：新快照本身已是相对路径
    payload = {"dir": main + "\\outputs\\p13a_base", "nested": [1, main + "\\reports\\x", (main + "\\data\\panel",)], "n": 3}
    assert lp.normalize(payload) == {"dir": "outputs/p13a_base", "nested": [1, "reports/x", ("data/panel",)], "n": 3}
    assert lp.normalize({main + "\\outputs": 1}) == {main + "\\outputs": 1}  # 字典的键不动
    written = tmp_path / "snap.yaml"
    written.write_text(f"dir: {main}\\outputs\\p13a_base\r\nother: 1\r\n", encoding="utf-8", newline="")
    assert lp.read_normalized(written) == "dir: outputs/p13a_base\nother: 1\n"
    (tmp_path / "snap.json").write_text(json.dumps({"dir": main + "\\outputs\\p13a_base"}), encoding="utf-8")
    assert lp.load_normalized(tmp_path / "snap.json") == {"dir": "outputs/p13a_base"}


@pytest.mark.skipif(not all((REPO_ROOT / "reports" / "indep_ai" / f"p17_db_{code}" / "summary.json").exists() for code in P17_RUNS), reason="阶段十七-ENG 的四场零重训验证尚未入库")
@pytest.mark.parametrize("code", tuple(P17_RUNS))
@pytest.mark.slow
def test_p17_summaries_regenerate_byte_for_byte(code: str, tmp_path: Path):
    """四场零重训验证入库的三个汇总文件，用当前代码 + 已入库的 summary.json 重新生成后逐字节相同（新快照本身就是仓内相对路径，
    任意 ``git worktree`` 下都不需要归一化）。"""
    cfg = _loaded(f"p17_db_{code}")
    committed = REPO_ROOT / "reports" / "indep_ai" / f"p17_db_{code}"
    summary = json.loads((committed / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == f"p17_db_{code}" and summary["smoke"] is False and summary["stage"] == ai.STAGE_P17
    assert summary["deadband_post_scale"]["rebalance_deadband"] == 0.03 and set(summary["deadband_post_scale"]["n_suppressed_resize"]) == {"g1", "g2", "g3"}
    assert summary["reused_predictions_from"]["dir"] == f"outputs/{P17_RUNS[code]}" and summary["reused_predictions_from"]["granularity"] == "ensemble_group"
    params = ai.load_params(cfg, run_id=f"p17_db_{code}")
    ai.write_summary_files(tmp_path, summary, rp.summary_markdown(summary), cfg, params)
    for name in ("summary.md", "summary.json", "config_snapshot.yaml"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (committed / name).read_text(encoding="utf-8"), name
    snapshot = (committed / "config_snapshot.yaml").read_text(encoding="utf-8")
    assert "\\" not in snapshot and str(REPO_ROOT) not in snapshot
