"""Phase 30 · Track 1：清偿 Debt-5 的不对称执行状态机「慢入快出」（docs/PHASE30_REGISTER.md 第 3.4 节 / 口径 K30-4）。

覆盖面：
1. ``trading.resize_reduce_fraction`` / ``trading.open_fraction`` 默认关闭（``None``）、字段排在 ``macro_gate_min_z`` 之前（旧键的相对位置锁不动）、
   取值校验 ``(0, 1]``、只配阶段十映射、与 ``phase_budget`` 互斥、``resize_reduce_fraction`` 要求 ``resize_fraction``；未声明时不进快照 / 配置行 /
   输入指纹；``_rules_dict`` 关闭时不登记；资金级融合引擎（``capital_blend``）给出即报错。
2. 纯函数 ``_adjust_order_weight``：``open`` 只在 ``held == 0`` 时乘 ``open_fraction``；``resize`` 的减仓一侧按 ``resize_reduce_fraction``、加仓一侧按
   ``resize_fraction``；``exit`` / ``exit_flip`` / ``reverse`` / ``exit_pool`` 原样；两个开关都关闭、或 ``resize_reduce_fraction == resize_fraction`` 时
   与 ``_partial_resize`` 逐位相同。
3. 合成面板上的回放（价格恒为 1、统一 P0 执行基线）：开仓成交恰是一半、减仓调仓是全部差额、加仓调仓是一半差额、平仓是全部持仓；反手的新腿不减速、
   平仓不减速；``counts`` 的 ``resize_add`` / ``resize_reduce`` 只在开关打开时出现；汇总的 ``phase30_exec`` 块只在开关打开时存在；账务恒等式误差 ≤ 1e-13；
   订单复核核算（``_decision_plan``）与正式发单（``_phase10_decision``）对同一笔指令给出同一个权重（敞口追踪逐合约核对）；
   ``resize_reduce_fraction == resize_fraction`` 时账本 / 成交 / 权益 / 损益与只有 D 的回放逐字节相同。
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import yaml

import test_phase18_order_review as T18
import test_phase22_budget as T22
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import capital_blend as cb
from src.indep_ai import cells as ce
from src.indep_ai import pipeline as ai

AI_DIR = REPO_ROOT / "configs/indep_ai"
BASE: bt.TradingRules = T22.BASE  # C0-seq 的规则 + 缩放后死区 + 订单复核 + 保守订单复核（统一 P0 执行基线）
MAPPED = T22.MAPPED
SIFO = {"resize_fraction": 0.5, "resize_reduce_fraction": 1.0, "open_fraction": 0.5}  # 矩阵登记的「完整慢入快出」


def predictions() -> bt.Predictions:
    """四个决策日：第 1 天开多（sigma 0.02）→ 第 2 天定仓权重变小（sigma 0.2，同向减仓）→ 第 3 天变回（同向加仓）→ 第 4 天分数归零（平仓）。"""
    return T22.predictions({
        0: {0: (0.004, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)},
        24: {0: (0.004, 0.2), 1: (0.0, 0.02), 2: (0.0, 0.02)},
        48: {0: (0.004, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)},
        72: {0: (0.0, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)},
    })


@pytest.fixture(scope="module")
def world():
    dense = T18.make_dense(n=3, hours=120)
    return dense, T18.make_pools(dense, dense.time_of(119))


def fills_of(result: bt.BacktestResult) -> list[tuple[str, float]]:
    """成交序列 ``(kind, qty_delta)``。"""
    return [(str(kind), float(qty)) for kind, qty in zip(result.fills["kind"].to_list(), result.fills["qty_delta"].to_list(), strict=True)]


def evaluate(result: bt.BacktestResult) -> dict:
    return bt.evaluate(result, btc_ret={}, with_series=False)


# ======================================================================================
# 一、默认关闭、字段位置、取值校验、快照 / 配置行 / 指纹、引擎 refusal
# ======================================================================================
def test_switches_default_off_sit_before_macro_gate_and_are_validated():
    base = bt.TradingRules()
    assert base.resize_reduce_fraction is None and base.open_fraction is None and not base.phase30
    assert bt.PHASE30_TRADING_KEYS == ("resize_reduce_fraction", "open_fraction")
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names[names.index("macro_gate_min_z") - 2:names.index("macro_gate_min_z")] == list(bt.PHASE30_TRADING_KEYS)  # 排在全部新键之前
    assert names[names.index("min_notional") - 2:names.index("min_notional")] == ["phase_budget", "resize_fraction"]  # 旧位置锁不动
    assert names[names.index("macro_gate_min_z") + 1] == "pred_ema_halflife_days" and names[names.index("execution_watch") + 1] == "phase_budget"
    assert names[names.index("min_notional_strict") + 1] == "decision_hours"
    sifo = bt.TradingRules(**SIFO, **MAPPED)
    assert sifo.phase30 and bt.TradingRules(open_fraction=1.0, **MAPPED).phase30
    for key in bt.PHASE30_TRADING_KEYS:
        for wrong in (0.0, 1.5, -0.5, True, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=f"{key} 必须落在"):
                bt.TradingRules(**{key: wrong, **MAPPED})
        with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
            bt.TradingRules(**{key: 0.5})  # 阶段九原映射上没有账户级约束
        with pytest.raises(ValueError, match="不与 phase_budget"):
            bt.TradingRules(**{key: 0.5, **MAPPED, "phase_budget": [0, 4]})  # B 路径的引擎不支持这两个键
    with pytest.raises(ValueError, match="要求 trading.resize_fraction 给出"):
        bt.TradingRules(resize_reduce_fraction=1.0, **MAPPED)  # 没有开关 D 就没有「减仓一侧」可以细分
    assert not bt.TradingRules(**MAPPED).phase30 and not bt.TradingRules(resize_fraction=0.5, **MAPPED).phase30  # D 本身不打开慢入快出
    assert bt.TradingRules(resize_fraction=0.5, resize_reduce_fraction=0.5, **MAPPED).phase30


def test_undeclared_switches_stay_out_of_snapshot_config_line_and_fingerprint():
    cfg = yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.load_params(cfg)
    document = yaml.safe_load(ai.snapshot(cfg, params))
    for key in bt.PHASE30_TRADING_KEYS:
        assert key not in document["resolved"]["trading"] and key not in document["config"].get("trading", {})
    assert "慢入快出" not in params.config_line() and "慢入快出" not in ce._rules_dict(params.rules)
    on = {**cfg, "trading": {**cfg["trading"], **SIFO}}
    declared = ai.load_params(on)
    resolved = yaml.safe_load(ai.snapshot(on, declared))["resolved"]["trading"]
    assert {key: resolved[key] for key in ("resize_fraction", *bt.PHASE30_TRADING_KEYS)} == {"resize_fraction": 0.5, "resize_reduce_fraction": 1.0, "open_fraction": 0.5}
    line = declared.config_line()
    assert "慢入快出（开仓 0.5×、同向加仓 0.5×、同向减仓 1×；" in line and bt.ASYMMETRIC_EXEC_RULE in line
    only_open = ai.load_params({**cfg, "trading": {**cfg["trading"], "open_fraction": 0.5}})
    assert "慢入快出（开仓 0.5×、同向加仓 1×、同向减仓 1×；" in only_open.config_line()  # 没有 D 时两个调仓比例都记 1
    only_reduce = ai.load_params({**cfg, "trading": {**cfg["trading"], "resize_fraction": 0.5, "resize_reduce_fraction": 0.25}})
    assert "慢入快出（开仓 1×、同向加仓 0.5×、同向减仓 0.25×；" in only_reduce.config_line()
    world = ai.build_world(ai.smoke_params(params), smoke=True)
    base = ai.world_fingerprint(world, ai.smoke_params(params))
    assert ai.world_fingerprint(world, ai.smoke_params(params)) == base  # 未声明：指纹逐位不变
    assert ai.world_fingerprint(world, ai.smoke_params(declared)) != base and ai.world_fingerprint(world, ai.smoke_params(only_open)) != base
    assert ai.world_fingerprint(world, ai.smoke_params(only_reduce)) != ai.world_fingerprint(world, ai.smoke_params(declared))


def test_capital_blend_refuses_the_two_keys_instead_of_skipping_them():
    dense = T18.make_dense(n=3, hours=120)
    cb._check_rules(BASE, 1, None, dense)  # 关闭时照常
    for extra in ({"open_fraction": 0.5}, {"resize_fraction": 0.5, "resize_reduce_fraction": 1.0}):
        with pytest.raises(ValueError, match="资金级融合不支持：慢入快出"):
            cb._check_rules(dataclasses.replace(BASE, **extra), 1, None, dense)


# ======================================================================================
# 二、纯函数
# ======================================================================================
def test_adjust_order_weight_follows_the_registered_rule_and_equals_partial_resize_when_off():
    off = bt.TradingRules()
    d = bt.TradingRules(resize_fraction=0.5, **MAPPED)
    sifo = bt.TradingRules(**SIFO, **MAPPED)
    assert bt._adjust_order_weight(sifo, bt.OPEN, 0.10, 0.0) == pytest.approx(0.05)  # 空仓新开减速
    assert bt._adjust_order_weight(sifo, bt.OPEN, 0.10, 0.0) == 0.5 * 0.10
    assert bt._adjust_order_weight(sifo, bt.OPEN, 0.10, 0.02) == 0.10  # 账面已有仓位：不是「空仓新开」，不减速
    assert bt._adjust_order_weight(sifo, bt.OPEN, 0.0, 0.0) == 0.0
    assert bt._adjust_order_weight(sifo, bt.RESIZE, 0.02, 0.10) == 0.02  # 同向减仓：快出（比例 1.0 直接取目标权重，逐位 = 不减速）
    assert bt._adjust_order_weight(sifo, bt.RESIZE, -0.02, -0.10) == -0.02  # 空头同理
    assert 0.10 + 1.0 * (0.02 - 0.10) != 0.02  # 字面的 held + 1 × (weight − held) 会差 1 ulp：这就是比例 1.0 直接取目标的原因
    assert bt._adjust_order_weight(sifo, bt.RESIZE, 0.12, 0.10) == 0.10 + 0.5 * (0.12 - 0.10)  # 同向加仓：慢入（D 的比例）
    assert bt._adjust_order_weight(sifo, bt.RESIZE, 0.0, 0.10) == 0.10 + 0.5 * (0.0 - 0.10)  # 目标恰为 0：sign(weight) ≠ sign(held)，按登记不算减仓一侧
    assert bt._adjust_order_weight(sifo, bt.RESIZE, 0.10, 0.0) == 0.0 + 0.5 * (0.10 - 0.0)  # 从零起的 resize 记加仓一侧
    for label in (bt.EXIT, "exit_flip", bt.REVERSE, bt.EXIT_POOL, bt.RISK_REDUCE, bt.OPEN, bt.HOLD, bt.STAY):
        assert bt._adjust_order_weight(sifo, label, -0.07, 0.10) == -0.07  # 平仓 / 反手 / 退池 / 必要减仓：绝不减速
    for label in (bt.OPEN, bt.EXIT, bt.REVERSE, bt.EXIT_POOL):
        assert bt._adjust_order_weight(off, label, -0.07, 0.10) == -0.07 and bt._adjust_order_weight(d, label, 0.07, 0.10) == 0.07
    rng = np.random.default_rng(20261228)
    for _ in range(2_000):  # 关闭时逐位等于 _partial_resize（同一个算式）
        held, weight = float(rng.normal()), float(rng.normal())
        assert bt._adjust_order_weight(off, bt.RESIZE, weight, held) == bt._partial_resize(off, weight, held) == weight
        assert bt._adjust_order_weight(d, bt.RESIZE, weight, held) == bt._partial_resize(d, weight, held)
        assert bt._adjust_order_weight(sifo, bt.OPEN, weight, held) == (0.5 * weight if held == 0.0 else weight)
        same = bt.TradingRules(resize_fraction=0.5, resize_reduce_fraction=0.5, **MAPPED)
        assert bt._adjust_order_weight(same, bt.RESIZE, weight, held) == bt._partial_resize(same, weight, held)
        reduce_only = bt.TradingRules(resize_fraction=0.5, resize_reduce_fraction=1.0, **MAPPED)
        expected = weight if (held != 0.0 and weight * held > 0.0 and abs(weight) < abs(held)) else held + 0.5 * (weight - held)
        assert bt._adjust_order_weight(reduce_only, bt.RESIZE, weight, held) == expected


# ======================================================================================
# 三、合成面板上的回放
# ======================================================================================
def test_slow_in_fast_out_scales_open_add_reduce_exit_exactly_as_registered(world):
    dense, pools = world
    preds = predictions()
    plain = T22.run(dense, pools, preds, BASE, end=119)
    d_half = T22.run(dense, pools, preds, dataclasses.replace(BASE, resize_fraction=0.5), end=119)
    sifo = T22.run(dense, pools, preds, dataclasses.replace(BASE, **SIFO), end=119)
    base_fills, d_fills, sifo_fills = fills_of(plain), fills_of(d_half), fills_of(sifo)
    assert [kind for kind, _ in base_fills] == [bt.OPEN, bt.RESIZE, bt.RESIZE, bt.EXIT] == [kind for kind, _ in sifo_fills]
    opened, _, _, closed = (qty for _, qty in base_fills)
    assert opened == pytest.approx(0.15, abs=1e-9)  # 单币满仓：max_single_weight
    assert sifo_fills[0][1] == pytest.approx(0.5 * opened, rel=1e-12) and d_fills[0][1] == opened  # 开仓：慢入一半；只有 D 时开仓不变
    low = opened + base_fills[1][1]  # 第 2 天的约束后目标（sigma 变大 → 定仓权重变小；权重不随权益变，权益里只差手续费）
    assert sifo_fills[0][1] + sifo_fills[1][1] == pytest.approx(low, rel=1e-3)  # 同向减仓：全部差额（快出）
    assert d_fills[0][1] + d_fills[1][1] == pytest.approx(opened + 0.5 * (low - opened), rel=1e-3)  # 只有 D 时减仓也只执行一半
    high = low + base_fills[2][1]  # 第 3 天的约束后目标
    assert sifo_fills[2][1] == pytest.approx(0.5 * (high - low), rel=1e-3)  # 同向加仓：一半差额（慢入）
    assert math.fsum(qty for _, qty in sifo_fills[:3]) == pytest.approx(low + 0.5 * (high - low), rel=1e-3)  # 加仓之后 = 当前 + 一半差额（不是全程目标的一半）
    assert sifo_fills[3][1] == pytest.approx(-math.fsum(qty for _, qty in sifo_fills[:3]), rel=1e-12)  # 平仓：全部持仓（快出）
    assert math.fsum(qty for _, qty in sifo_fills) == pytest.approx(0.0, abs=1e-12)  # 期末空仓
    assert float(sifo.ledger["gross_notional"][-1]) == 0.0 and float(sifo.ledger["n_long"][-1]) == 0.0
    for result in (plain, d_half, sifo):
        assert result.identity_error <= 1e-13
    assert sifo.counts[bt.RESIZE_ADD_COUNT] == 1 and sifo.counts[bt.RESIZE_REDUCE_COUNT] == 1
    for result in (plain, d_half):
        assert bt.RESIZE_ADD_COUNT not in result.counts and bt.RESIZE_REDUCE_COUNT not in result.counts  # 关闭时 counts 逐字节不变
    block = evaluate(sifo)["phase30_exec"]
    assert {key: block[key] for key in ("open_fraction", "resize_reduce_fraction", "n_resize_add", "n_resize_reduce")} == {
        "open_fraction": 0.5, "resize_reduce_fraction": 1.0, "n_resize_add": 1, "n_resize_reduce": 1,
    } and block["rule"] == bt.ASYMMETRIC_EXEC_RULE
    assert "phase30_exec" not in evaluate(plain) and "phase30_exec" not in evaluate(d_half)
    only_open = T22.run(dense, pools, preds, dataclasses.replace(BASE, open_fraction=0.5), end=119)
    only_open_fills = fills_of(only_open)
    assert only_open_fills[0][1] == pytest.approx(0.5 * opened, rel=1e-12)  # 开仓减速
    assert math.fsum(qty for _, qty in only_open_fills[:2]) == pytest.approx(low, rel=1e-3)  # 没有 D：减仓是到自己目标的全部差额
    assert only_open_fills[2][1] == pytest.approx(high - low, rel=1e-3) and only_open_fills[3][1] == pytest.approx(-high, rel=1e-3)  # 加仓 / 平仓同理
    assert only_open.counts[bt.RESIZE_ADD_COUNT] == 1 and only_open.counts[bt.RESIZE_REDUCE_COUNT] == 1
    assert evaluate(only_open)["phase30_exec"] == {"open_fraction": 0.5, "n_resize_add": 1, "n_resize_reduce": 1, "rule": bt.ASYMMETRIC_EXEC_RULE}
    asym = fills_of(T22.run(dense, pools, preds, dataclasses.replace(BASE, resize_fraction=0.5, resize_reduce_fraction=1.0), end=119))  # 矩阵的 asym_resize 格
    assert asym[0][1] == base_fills[0][1] and asym[1][1] == base_fills[1][1]  # 开仓不减速、减仓逐位等于不减速的路径（同一状态 → 同一笔成交）
    assert asym[2][1] == pytest.approx(0.5 * base_fills[2][1], rel=1e-3) and asym[3][1] == pytest.approx(-math.fsum(qty for _, qty in asym[:3]), rel=1e-12)


def test_flip_and_exit_are_never_slowed_down(world):
    dense, pools = world
    preds = T22.predictions({
        0: {0: (0.004, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)},
        24: {0: (-0.004, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)},
        48: {0: (0.0, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)},
    })
    plain = fills_of(T22.run(dense, pools, preds, BASE, end=119))
    sifo = fills_of(T22.run(dense, pools, preds, dataclasses.replace(BASE, **SIFO), end=119))
    assert [kind for kind, _ in plain] == [bt.OPEN, bt.REVERSE, bt.EXIT] == [kind for kind, _ in sifo]
    assert sifo[0][1] == pytest.approx(0.5 * plain[0][1], rel=1e-12)  # 开仓减速
    new_leg = -plain[1][1] - plain[0][1]  # 反手里的新腿全额（权益里只差手续费）
    assert sifo[1][1] == pytest.approx(-(sifo[0][1] + new_leg), rel=1e-3)  # 反手 = 平掉自己的一半旧腿 + 全额新腿（新腿不减速）
    assert sifo[2][1] == pytest.approx(-sifo[1][1] - sifo[0][1], rel=1e-12)  # 平仓全额
    assert math.fsum(qty for _, qty in sifo) == pytest.approx(0.0, abs=1e-12)


def test_order_review_plan_and_issue_use_the_same_adjusted_weight(world):
    dense, pools = world
    trace = bt.ExposureTrace()
    sifo = T22.run(dense, pools, predictions(), dataclasses.replace(BASE, **SIFO), end=119, exposure_trace=trace)
    contracts = trace.frames()["contracts"].to_dicts()
    opens = [row for row in contracts if row["order"] == bt.OPEN]
    resizes = [row for row in contracts if row["order"] == bt.RESIZE]
    assert len(opens) == 1 and len(resizes) == 2
    assert opens[0]["pre_w"] == pytest.approx(0.5 * opens[0]["target_w"], rel=1e-12) and opens[0]["pre_w"] == pytest.approx(0.5 * 0.15, rel=1e-12)
    assert opens[0]["eff_w"] == pytest.approx(opens[0]["pre_w"], rel=1e-12) and opens[0]["note"] is None  # 复核没有改写：核算 = 发单
    by_time = sorted(resizes, key=lambda row: row["hour_idx"])
    assert by_time[0]["target_w"] < by_time[0]["retained_w"] and by_time[0]["pre_w"] == pytest.approx(by_time[0]["target_w"], rel=1e-12)  # 减仓：全部差额
    assert by_time[1]["target_w"] > by_time[1]["retained_w"] and by_time[1]["pre_w"] == pytest.approx(
        by_time[1]["retained_w"] + 0.5 * (by_time[1]["target_w"] - by_time[1]["retained_w"]), rel=1e-12,
    )  # 加仓：一半差额
    issued = {row["hour_idx"]: row["order_w"] for row in contracts if row["order_w"] is not None}
    assert issued[0] == pytest.approx(fills_of(sifo)[0][1], rel=1e-12) and issued[24] == pytest.approx(by_time[0]["pre_w"], rel=1e-12)
    assert issued[48] == pytest.approx(by_time[1]["pre_w"], rel=1e-12)
    assert math.fsum(qty for _, qty in fills_of(sifo)) == pytest.approx(0.0, abs=1e-12) and sifo.identity_error <= 1e-13


def test_reduce_fraction_equal_to_resize_fraction_reproduces_d_byte_for_byte(world):
    dense, pools = world
    preds = predictions()
    d_half = T22.run(dense, pools, preds, dataclasses.replace(BASE, resize_fraction=0.5), end=119)
    same = T22.run(dense, pools, preds, dataclasses.replace(BASE, resize_fraction=0.5, resize_reduce_fraction=0.5), end=119)
    assert same.fills.equals(d_half.fills) and same.ledger.equals(d_half.ledger) and np.array_equal(same.equity, d_half.equity)
    assert same.pnl == d_half.pnl and same.trace.equals(d_half.trace) and same.review == d_half.review and same.identity_error == d_half.identity_error
    assert {key: value for key, value in same.counts.items() if key not in (bt.RESIZE_ADD_COUNT, bt.RESIZE_REDUCE_COUNT)} == d_half.counts
    assert same.counts[bt.RESIZE_ADD_COUNT] == 1 and same.counts[bt.RESIZE_REDUCE_COUNT] == 1
    left, right = evaluate(same), evaluate(d_half)
    assert left.pop("phase30_exec") == {"resize_reduce_fraction": 0.5, "n_resize_add": 1, "n_resize_reduce": 1, "rule": bt.ASYMMETRIC_EXEC_RULE}
    left_counts, right_counts = left.pop("counts"), right.pop("counts")
    assert {key: value for key, value in left_counts.items() if key not in (bt.RESIZE_ADD_COUNT, bt.RESIZE_REDUCE_COUNT)} == right_counts
    assert left_counts[bt.RESIZE_ADD_COUNT] == 1 and left_counts[bt.RESIZE_REDUCE_COUNT] == 1
    assert left == right and "phase30_exec" not in right  # 其余读数（指标 / 损益 / 相位 / 观测）逐项相同
    with pytest.raises(ValueError, match="要求 trading.resize_fraction 给出"):
        dataclasses.replace(BASE, resize_reduce_fraction=0.5)
