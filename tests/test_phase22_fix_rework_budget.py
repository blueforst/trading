"""阶段二十二-FIX 返工批 4 · 09（千 U 执行与缓存）：B 路径离散数量成交之后，子仓回分按执行器的**实际取整差额**收口。

反例（研发团队复验清单 09）：六时点的组合账户（B）打开 ``qty_step`` 之后回放中途断言失败——``allocate_sub_positions`` 只认「比例越界」
与「浮点尾差」两种差额，而执行器对净额订单的取整（新增风险向零取整少成交最多一步、只减仓离零取整多成交最多一步）是真实的数量：
``qty_step = 1e-6`` 时比例被误判越界、函数原样返回成交前的子持仓（第 4 小时各子仓之和与账户实仓相差 25.0）；``qty_step = 1e-8`` 时
比例被夹到边界、剩下的差额又被当成浮点尾数提前返回（第 32 小时相差 4.4e-10）。「各子仓之和 = 账户实仓」的对账断言
（容差 1e-12 × 该合约累计成交数量）没有放宽一分。

修复（``allocate_sub_positions(…, step=…)``）：``step`` 给出时比例容差按步长放宽（差额 ≤ 一步 ÷ 新增风险合计），分摊之后由
``_close_allocation`` 把剩余差额确定性地归到一个子仓（这一笔动得最多、结算之后数量最大的那个，并列取下标最小的），各子仓之和
回到账户实仓；账本另记真实取整差额的收口次数与最大差额（``n_budget_rounding_closes`` / ``budget_rounding_remainder_max``，只作登记）。
连续数量路径（``step`` 为 None）的容差与尾差规则逐位不变。
"""
from __future__ import annotations

import dataclasses
import math
import sys
from typing import Any

import numpy as np
import pytest

import test_phase22_budget as T22B
import test_phase22_execution as T22X
from src.indep_ai import execution as ex

PHASES = T22B.PHASES
CLOSE_KEYS = ("n_budget_rounding_closes", "budget_rounding_remainder_max")


def _flip_blocks(days: int, *, final_flat: bool = False) -> dict[int, dict[int, float]]:
    """六时点各一份预测：子策略 k 在第 day 天按 (day + k) % 3 的正负读 SCORES（开仓、反手、同向都有）；``final_flat`` 时最后一天全部读 0（平仓）。"""
    blocks = {
        day * 24 + phase: {j: value * (1 if (day + k) % 3 else -1.0) for j, value in T22X.SCORES.items()}
        for day in range(days - int(final_flat)) for k, phase in enumerate(PHASES)
    }
    if final_flat:
        blocks.update({(days - 1) * 24 + phase: {j: 0.0 for j in T22X.SCORES} for phase in PHASES})
    return blocks


def _budget_rules(step: float | None, **changes: Any):
    return T22X.rules(phase_budget=PHASES, **({"qty_step": step} if step is not None else {}), **T22B.MAPPED, **changes)


def _sums_to(after: list[float], executed: float) -> bool:
    """「各子仓之和 = 账户实仓」：与引擎同一把尺（1e-12 × 尺度），取整后的浮点尾差不可能严格相等。"""
    return abs(math.fsum(after) - executed) <= ex.BUDGET_IDENTITY_REL_TOL * max(1.0, abs(executed))


# ======================================================================================
# 一、失败优先：B 路径打开 qty_step 之后回放走完全程、每个小时各子仓之和都等于账户实仓
# ======================================================================================
@pytest.mark.parametrize("step", [1e-9, 1e-8, 1e-6, 1e-3])
def test_b_path_with_a_quantity_step_keeps_every_sub_position_sum_equal_to_the_account(step: float) -> None:
    dense = T22X.panel(hours=480)
    result = T22X.run(dense, T22X.preds(_flip_blocks(20)), _budget_rules(step))
    budget = result.budget
    assert budget["phases"] == list(PHASES) and result.execution["qty_step"] == step and result.counts["n_fills"] > 100
    assert budget["n_budget_max_identity_error"] <= 1e-12 and result.identity_error < 1e-9  # 对账断言一路成立，账务恒等式照旧
    assert budget["n_budget_rounding_closes"] >= 100 and 0.0 < budget["budget_rounding_remainder_max"] <= step  # 真实的取整差额：最多一步
    assert budget["budget_rounding_remainder_max"] > ex.BUDGET_ROUNDING_NOISE * 100.0  # 不是分摊算术的浮点尾数——返工之前正是把它当成了尾差


def test_the_identity_assertion_is_not_relaxed_a_wrong_allocation_still_stops_the_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """把回分换回返工前的规则（丢掉步长）：第 32 小时的对账断言必须照样把回放拦下来。"""
    assert ex.BUDGET_IDENTITY_REL_TOL == 1e-12  # 容差常数一个数都没动
    original = ex.allocate_sub_positions
    monkeypatch.setattr(ex, "allocate_sub_positions", lambda before, intended, executed, **kwargs: original(before, intended, executed))
    dense = T22X.panel(hours=480)
    with pytest.raises(AssertionError, match="各子策略数量之和与真实持仓相差"):
        T22X.run(dense, T22X.preds(_flip_blocks(20)), _budget_rules(1e-8))


# ======================================================================================
# 二、回分规则：多头 / 空头 / 反手 / 部分成交 / 只减仓，取整差额确定性地落到一个子仓上
# ======================================================================================
@pytest.mark.parametrize(  # 新增风险在指令里占大头：取整差额被回分比例吸收（阶段二十二登记的等比扣），不压到任何一个子仓头上
    "before, intended, executed, expected",
    [
        ([0.0, 0.0], [0.6000004, 0.4], 1.0, [0.60000016, 0.39999984]),  # 两个多头新腿：净额订单向零取整少成交 4e-7，按幅度等比扣
        ([0.0, 0.0], [-0.6000004, -0.4], -1.0, [-0.60000016, -0.39999984]),  # 空头同理
        ([0.5, 0.0], [-0.3000004, -0.2], -0.5, [-0.30000016, -0.19999984]),  # 反手：旧仓全平（离零取整被持仓量封顶），新腿向零取整
        ([0.0, 0.0], [0.6, 0.4], 0.5 - 4e-7, [0.29999976, 0.19999984]),  # 新腿只成交一半、再被取整：仍按幅度等比
    ],
)
def test_opening_rounding_is_absorbed_by_the_registered_proportional_share(
    before: list[float], intended: list[float], executed: float, expected: list[float]
) -> None:
    ledger: dict[str, Any] = {}
    after = ex.allocate_sub_positions(before, intended, executed, step=1e-6, ledger=ledger)
    assert after == pytest.approx(expected, rel=1e-6, abs=1e-15) and _sums_to(after, executed)
    assert all(new == old or (new - old) * (target - old) > 0.0 for old, new, target in zip(before, after, intended, strict=True))  # 只朝自己指令的方向变
    assert ledger == {}  # 比例把差额吸收干净：没有单子仓收口，也就不记（分摊算术的浮点尾数不算取整差额）


@pytest.mark.parametrize(
    "before, intended, executed, expected",
    [
        ([0.6, 0.4, 0.2], [0.0, 0.2, 0.1], 0.3 - 4e-7, [0.0, 0.1999996, 0.1]),  # 只减仓离零取整多成交：持仓比目标少 4e-7，整个归到动得最多、仍有持仓的子仓
        ([0.6, 0.4], [0.6, 0.2], 0.8 - 4.4e-10, [0.6, 0.2 - 4.4e-10]),  # 比例被夹到 1 之后剩下的 4.4e-10（返工前被当成浮点尾差放过的那个）归到动过的子仓
        ([0.6, 0.4, 0.2], [0.3, 0.2, 0.1], 0.6 - 4e-7, [0.2999996, 0.2, 0.1]),  # 两个子仓减仓：归到动得最多的那个，没动的子仓一个数不变
    ],
)
def test_reduce_rounding_is_closed_on_exactly_one_sub_position(before: list[float], intended: list[float], executed: float, expected: list[float]) -> None:
    ledger: dict[str, Any] = {}
    after = ex.allocate_sub_positions(before, intended, executed, step=1e-6, ledger=ledger)
    assert after == pytest.approx(expected, rel=1e-9, abs=1e-15) and _sums_to(after, executed)
    assert sum(new != old for old, new in zip(before, after, strict=True)) == sum(new != old for old, new in zip(before, intended, strict=True))  # 没多动任何子仓
    assert all(new == old or (new - old) * (target - old) > 0.0 for old, new, target in zip(before, after, intended, strict=True))  # 只朝自己指令的方向变
    assert ledger == {"n_budget_rounding_closes": 1, "budget_rounding_remainder_max": pytest.approx(abs(executed - math.fsum(intended)), rel=1e-6, abs=1e-15)}
    assert ex.allocate_sub_positions(before, intended, executed, step=1e-6) == after  # 不给账本：分摊结果相同


def test_a_closed_sub_position_stays_exactly_closed_and_float_tails_are_not_counted() -> None:
    # 两个子仓都平掉、第三个没动：持仓比目标少 4e-7 时差额归到仍有持仓的那个（刚平掉的保持恰好 0，不留灰尘）
    after = ex.allocate_sub_positions([0.6, 0.4, 0.2], [0.0, 0.0, 0.2], 0.2 - 4e-7, step=1e-6)
    assert after[:2] == [0.0, 0.0] and after[2] == pytest.approx(0.2 - 4e-7, rel=1e-9, abs=1e-15) and _sums_to(after, 0.2 - 4e-7)
    ledger: dict[str, Any] = {}
    ex.allocate_sub_positions([0.0, 0.0], [0.6000004, 0.4], 1.0, step=1e-6, ledger=ledger)
    assert ledger == {} and ex.BUDGET_ROUNDING_NOISE == 1e-12 and ex.BUDGET_ROUNDING_NOISE > 64 * sys.float_info.epsilon  # 尾数阈值远在步长之下、浮点噪声之上


def test_continuous_allocation_keeps_its_registered_trajectory() -> None:
    """``step`` 为 None：容差、比例与尾差规则都是阶段二十二登记的那一套，离散路径的两个收口在这里都不发生。"""
    legacy_reduce = ex.allocate_sub_positions([0.6, 0.4, 0.2], [0.0, 0.2, 0.1], 0.3 - 4e-7)
    assert legacy_reduce == pytest.approx([0.0, 0.199999733, 0.099999867], rel=1e-6)  # 只减仓多成交：按各子仓剩余数量等比例缩放（不归到一个子仓）
    assert ex.allocate_sub_positions([0.6, 0.4, 0.2], [0.0, 0.2, 0.1], 0.3 - 4e-7, step=1e-6) == pytest.approx([0.0, 0.1999996, 0.1], rel=1e-6, abs=1e-15)
    tail = ex.allocate_sub_positions([0.6, 0.4], [0.6, 0.2], 0.8 - 4.4e-10)
    assert tail == [0.6, 0.2] and not _sums_to(tail, 0.8 - 4.4e-10)  # 不超过尾差阈值：原样返回（连续数量上这就是浮点尾数）
    closed = ex.allocate_sub_positions([0.6, 0.4], [0.6, 0.2], 0.8 - 4.4e-10, step=1e-8)
    assert closed == pytest.approx([0.6, 0.2 - 4.4e-10], rel=1e-9, abs=1e-15) and _sums_to(closed, 0.8 - 4.4e-10)  # 离散数量：这就是真实的取整差额
    for before, intended, executed in (([0.0, 0.0], [3.0, -1.0], 2.0), ([1.0, 1.0], [4.0, -2.0], 1.5), ([5.0, 5.0], [0.0, 0.0], 5.0)):
        assert ex.allocate_sub_positions(before, intended, executed) == ex.allocate_sub_positions(before, intended, executed, step=None, ledger=None)


def test_a_sub_that_exits_is_exactly_flat_after_the_account_level_rounding() -> None:
    """反例（返工中自查）：子策略平掉空头时账户净额订单是加多头、被当作新增风险向零取整少成交一步，按比例回分会给刚平掉的子仓留下 −1e-6 的灰尘
    （之后每次平仓都把它带进合并目标、连平掉的子仓都算持仓）。真实回放里最后一天全部读 0 之后必须一个持仓都不剩。"""
    hours, days = 480, 20
    day = (np.arange(hours) // 24)[None, :]
    prices = 1.0 + np.broadcast_to(day, (6, hours)) * (0.005 + 0.005 * np.arange(6))[:, None] + 0.001 * np.arange(6)[:, None]
    dense = dataclasses.replace(T22X.panel(hours=hours), open=prices, high=prices, low=prices, close=prices)
    for step in (1e-6, 1e-3):
        result = T22X.run(dense, T22X.preds(_flip_blocks(days, final_flat=True)), _budget_rules(step))
        assert result.counts["n_open_end"] == 0 and all(part["open_end"] == 0 for part in result.budget["sub_pnl"]) and result.pnl["unrealized_end"] == 0.0
    after = ex.allocate_sub_positions([-14.654514, 21.979381, 22.128378], [0.0, 21.979381, 22.128378], 44.107758, step=1e-6)
    assert after[0] == 0.0 and after[1:] == pytest.approx([21.979381, 22.128378 - 1e-6], rel=1e-12) and _sums_to(after, 44.107758)
    dusty = ex.allocate_sub_positions([-14.654514, 21.979381, 22.128378], [0.0, 21.979381, 22.128378], 44.107758)  # 连续数量：登记的比例规则原样不动
    assert dusty[0] == pytest.approx(-1e-6, rel=1e-6) and dusty == pytest.approx([-1e-6, 21.979381, 22.128378], rel=1e-6, abs=1e-15)


def test_a_full_close_leaves_the_account_exactly_flat_despite_step_rounding_noise() -> None:
    """反例（返工中自查，步长 1e-3）：累计成交留下的持仓比步长整数倍多几个 ulp，全平时离零取整的步长整数倍 × 步长反而比持仓小几个 ulp，
    封顶取了那个更小的数——账户留下 3.55e-15 的残仓，被 ``n_open_end`` 当成仍持仓。取整结果与持仓只差浮点噪声时直接取持仓量。"""
    assert ex.CLOSE_SNAP_REL == 64 * sys.float_info.epsilon
    for step, qty in ((1e-3, 20.805000000000004), (1e-3, 2.0810000000000003), (1e-6, 44.107759000000004), (1e-8, 9.091100000000001)):
        engine, positions = T22X.engine(0.0, qty_step=step), T22X.positions(qty, 0.0)
        fills, rows, _ = T22X.fill(engine, [(0, T22X.Order("exit", 0.0, 0.0))], positions)
        assert fills == 1 and rows[0][3] == -qty and rows[0][4] == 0.0 and positions[0].qty == 0.0  # 全平：成交数量就是持仓量，残仓恰好 0
    # 没有步长（只按最小名义过滤的受限格，qty_step = None）：取整就是原数量，封顶一个字节都不动——返工中自查出来的逐位不变要求
    engine, positions = T22X.engine(10.0), T22X.positions(20.805000000000004, 0.0)
    fills, rows, _ = T22X.fill(engine, [(0, T22X.Order("resize", 0.0, 2e-12))], positions)  # 目标只剩 2e-13 单位（名义差 2e-12 > NOTIONAL_EPS）：不得被吸附成全平
    assert fills == 1 and positions[0].qty != 0.0 and positions[0].qty == pytest.approx(2e-13, rel=1e-3) and rows[0][4] == positions[0].qty


def test_continuous_b_cell_never_sees_the_rounding_ledger() -> None:
    dense = T22X.panel(hours=480)
    result = T22X.run(dense, T22X.preds(_flip_blocks(20)), _budget_rules(None))
    assert not any(key in result.budget for key in CLOSE_KEYS) and result.execution is None


# ======================================================================================
# 三、费用、资金费与已实现损益：子仓分摊之和 = 账户（全部平掉之后已实现损益与平均成本的分摊口径无关）
# ======================================================================================
def test_sub_fees_funding_and_realized_pnl_reconcile_with_the_account() -> None:
    hours, days = 480, 20
    day = (np.arange(hours) // 24)[None, :]
    # 逐日抬升、各合约涨幅不同的撮合价（空头腿涨得比多头腿多：账户的已实现损益不为零，不会被多空抵消成 0）；资金费逐合约递增
    prices = 1.0 + np.broadcast_to(day, (6, hours)) * (0.005 + 0.005 * np.arange(6))[:, None] + 0.001 * np.arange(6)[:, None]
    funding = {(j, hour): 0.0001 * (j + 1) for j in range(4) for hour in range(hours) if hour % 8 == 0}  # 空头腿的资金费比多头腿高：多空不抵消
    dense = dataclasses.replace(T22X.panel(hours=hours, funding=funding), open=prices, high=prices, low=prices, close=prices)
    for step in (None, 1e-6):  # 连续数量与离散数量同一份预测：两条路径的分摊都对得上账户
        result = T22X.run(dense, T22X.preds(_flip_blocks(days, final_flat=True)), _budget_rules(step))
        subs = result.budget["sub_pnl"]
        assert result.counts["n_open_end"] == 0 and sum(part["open_end"] for part in subs) == 0 and result.pnl["unrealized_end"] == 0.0
        assert abs(result.pnl["sum_price_pnl"]) > 1.0 and result.pnl["sum_fees"] > 1.0 and result.pnl["sum_funding"] > 0.1  # 三项都真的不为零
        assert math.fsum(part["fees"] for part in subs) == pytest.approx(result.pnl["sum_fees"], rel=1e-12)
        assert math.fsum(part["funding"] for part in subs) == pytest.approx(result.pnl["sum_funding"], rel=1e-12, abs=1e-12)
        assert math.fsum(part["price_pnl"] for part in subs) == pytest.approx(result.pnl["sum_price_pnl"], rel=1e-9)
        assert math.fsum(part["price_pnl"] - part["fees"] + part["funding"] for part in subs) == pytest.approx(result.pnl["net"], rel=1e-9)
        flows = result.fills["qty_delta"].to_numpy() * result.fills["price"].to_numpy()
        assert -math.fsum(flows) == pytest.approx(result.pnl["sum_price_pnl"], rel=1e-9)  # 账户层面：已实现 = 卖出 − 买入，与分摊口径无关
