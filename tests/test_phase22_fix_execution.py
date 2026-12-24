"""Phase 22-FIX · P1-1 全账户事后敞口观测、P1-2 反手保证金释放与子仓分摊对账（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

反例（复查单）：
- P1-1：没有新增仓位时 ``_review_after_fills`` 直接返回，``1,000 U`` 合成案例里净敞口升到 ``20.4%`` 而 ``n_post_fill_infeasible`` 仍是 0。
- P1-2：保证金率 = 1、权益 1,000 U、原总名义 950 U 时把 ``+100`` 反手到 ``-80``，没有先释放旧腿就误拒新腿（总名义错成 850 而非 930）；
  ``stepSize = 1``、子仓 ``[1, 0]`` 目标 ``[0.8, 0]`` 时只减仓离零取整，账户实仓归 0，子仓分摊却仍返回 ``[0.8, 0]``。

全部是纯内存的确定性单测；既有的拒单与真实账务一行不改（不为通过检查凭空补成交），只新增观测、修正额度与分摊。
"""
from __future__ import annotations

import math

import pytest

from src.indep_ai import execution as ex
from test_phase22_execution import Book, Order, Pos, engine, fill, positions

PRICE = 10.0  # 1 单位 = 10 U；权益 1,000 U


def _watch(exec: ex.DiscreteExecution) -> list[dict]:
    return exec.watch


def _reasons(exec: ex.DiscreteExecution) -> list[list[str]]:
    return [row["reasons"] for row in exec.watch]


def _hour(exec: ex.DiscreteExecution, hour: int, positions_: dict[int, Pos], orders: list[tuple[int, Order]], *, frozen: int = 0, equity: float = 1000.0) -> int:
    """与 ``fill`` 同一记账回调（成交之后持仓跟着变），只是可以指定小时与缺线顺延的指令数。"""
    booker, flows = Book(), [0.0, 0.0, 0.0, 0.0]
    return exec.fill_hour(
        hour, None, orders, positions_, equity, 0.0008, symbol_of=lambda j: f"S{j}", open_of=lambda j: PRICE,
        mark_of=lambda j: PRICE, validation_price=lambda j: PRICE, book=booker, flows=flows, frozen=frozen,
    )


# ======================================================================================
# 一、P1-1：全账户事后敞口观测（成交与拒单全部结算之后）
# ======================================================================================
def test_the_audited_1000u_case_is_observed_not_patched():
    """复查单的合成案例：``+150, +100, -60 -> +146, +100, -46``，严格 5 U 门槛。减 4 U 的一腿被拒，净敞口 20.4% 超限 0.4 个百分点。"""
    exec = engine(5.0, strict=True, net_cap=0.2)
    book: list[tuple] = []

    def booker(pos: Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
        pos.qty = target_qty
        book.append((j, target_qty))

    fills = exec.fill_hour(
        0, None, [(0, Order("resize", 0.146, 146.0)), (2, Order("resize", -0.046, -46.0))], positions(15.0, 10.0, -6.0), 1000.0, 0.0008,
        symbol_of=lambda j: f"S{j}", open_of=lambda j: PRICE, mark_of=lambda j: PRICE, validation_price=lambda j: PRICE, book=booker, flows=[0.0] * 4,
    )
    assert fills == 1 and book == [(2, -4.6)]  # 只有减 14 U 的那一腿成交；减 4 U 的一腿照旧被拒，没有凭空补成交
    assert exec.counts["n_rejected_min_notional_reduce"] == 1 and exec.counts["n_post_fill_infeasible"] == 0  # 既有计数不变
    assert exec.counts["n_exposure_watch"] == 1 and exec.counts["n_exposure_watch_net"] == 1 and exec.counts["n_exposure_watch_gross"] == 0
    (row,) = exec.watch
    assert row["i"] == 0 and row["hours"] == 1 and row["over_net"] is True and row["over_gross"] is False
    assert row["net"] == pytest.approx(0.204) and row["gross"] == pytest.approx(0.296)
    assert row["excess_net"] == pytest.approx(4.0) and row["excess_gross"] == 0.0  # 越限幅度：4 U（0.4 个百分点）
    assert row["reduce_rejected"] == 1 and row["frozen"] == 0 and row["opened"] == 0
    assert row["reasons"] == ["reduce_rejected", "no_new_fill"]


def test_an_old_position_over_the_cap_without_any_order_is_observed():
    exec = engine(5.0, strict=True, net_cap=0.2)
    held = positions(25.0)  # +250 U：进场时就在限外（旧仓超限）
    assert fill(exec, [], held)[0] == 0 and held[0].qty == 25.0
    (row,) = exec.watch
    assert row["net"] == pytest.approx(0.25) and row["excess_net"] == pytest.approx(50.0) and row["reasons"] == ["old_position_over", "no_new_fill"]


def test_a_frozen_missing_line_is_named_as_the_reason():
    exec = engine(5.0, strict=True, net_cap=0.2)
    held = positions(25.0)
    assert _hour(exec, 0, held, [], frozen=1) == 0  # 这一小时的减仓指令因缺线顺延：没有可成交的指令
    (row,) = exec.watch
    assert row["frozen"] == 1 and row["reasons"] == ["old_position_over", "frozen_missing_line", "no_new_fill"]


def test_no_new_open_on_a_compliant_account_leaves_no_observation():
    exec = engine(5.0, strict=True, net_cap=0.2)
    held = positions(10.0, 5.0, -5.0)  # 净 100 U、总 200 U：都在限内
    assert fill(exec, [(0, Order("resize", 0.09, 90.0))], held)[0] == 1
    assert exec.watch == [] and exec.counts["n_exposure_watch"] == 0 and exec.counts["longest_exposure_watch_hours"] == 0


def test_the_observation_counts_consecutive_hours_and_resets_when_back_inside():
    exec = engine(5.0, strict=True, net_cap=0.2)
    held = positions(15.0, 10.0, -6.0)
    fill(exec, [(0, Order("resize", 0.146, 146.0)), (2, Order("resize", -0.046, -46.0))], held)  # 第 0 小时：净 204 U
    assert _hour(exec, 1, held, []) == 0  # 第 1 小时：没有指令，仍然超限
    assert _hour(exec, 2, held, [(0, Order("resize", 0.14, 140.0))]) == 1  # 第 2 小时：减 10 U 成交，净 194 U 回到限内
    assert _hour(exec, 3, held, []) == 0  # 第 3 小时：仍在限内
    assert [row["hours"] for row in exec.watch] == [1, 2] and [row["i"] for row in exec.watch] == [0, 1]
    assert _reasons(exec)[1] == ["old_position_over", "no_new_fill"]  # 第 1 小时没有拒单：超限是从上一小时延续下来的
    assert exec.counts["n_exposure_watch"] == 2 and exec.counts["longest_exposure_watch_hours"] == 2


# ======================================================================================
# 二、P1-2：反手先释放旧腿的保证金，再审查新腿
# ======================================================================================
def test_a_reversal_reviews_the_new_leg_against_the_margin_released_by_the_old_leg():
    exec = engine(0.0, margin_rate=1.0, net_cap=None, gross_cap=1.0)
    held = positions(10.0, 85.0)  # 原总名义 950 U（+100 / +850），权益 1,000 U、保证金率 1
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.08, -80.0))], held)
    assert fills == 1 and held[0].qty == -8.0 and held[1].qty == 85.0
    assert exec.counts["n_rejected_margin"] == 0 and exec.counts["n_post_fill_blocked"] == 0
    gross = math.fsum(abs(pos.qty) * PRICE for pos in held.values())
    assert gross == 930.0  # 反手后总名义严格 930 U（不是把旧腿 100 U 也算进去的 850）
    assert exec.exposure(held, 1000.0, lambda j: PRICE)[1] == pytest.approx(0.93)


def test_a_reversal_whose_close_leg_is_rejected_releases_nothing():
    exec = engine(50.0, strict=True, margin_rate=1.0, net_cap=None, gross_cap=1.0)
    held = positions(4.0, 85.0)  # 旧腿只有 40 U：低于严格门槛 50 U，平旧腿下不了单
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.08, -80.0))], held)
    assert fills == 0 and held[0].qty == 4.0 and rows == []  # 整张反手单作废：既不平旧也不开新，可用额度没有被虚增
    assert exec.counts["n_rejected_min_notional_reduce"] == 1 and exec.counts["n_rejected_margin"] == 0


def test_a_reversal_new_leg_beyond_the_released_margin_is_rejected_and_the_old_leg_still_closes():
    exec = engine(0.0, margin_rate=1.0, net_cap=None, gross_cap=1.0)
    held = positions(10.0, 85.0)  # 释放后可用 150 U
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.16, -160.0))], held)
    assert fills == 1 and held[0].qty == 0.0  # 新腿 160 U 超出可用额度被拒；平旧腿照常成交
    assert exec.counts["n_rejected_margin"] == 1


# ======================================================================================
# 三、P1-2：只减仓取整后，子仓分摊之和严格等于账户实仓
# ======================================================================================
@pytest.mark.parametrize(
    "before, intended, executed, expected",
    [
        ([1.0, 0.0], [0.8, 0.0], 0.0, [0.0, 0.0]),  # 复查单的反例：stepSize = 1，账户实仓被取整到 0
        ([2.0, 0.0], [1.5, 0.0], 1.0, [1.0, 0.0]),
        ([1.0, 1.0], [0.8, 0.8], 1.0, [0.5, 0.5]),  # 多减的 0.8 按比例分摊到两个子仓
        ([3.0, 1.0], [2.4, 0.8], 2.0, [1.5, 0.5]),
        ([1.0, -1.0], [0.5, -0.5], 0.0, [0.5, -0.5]),  # 内部抵消不变（相抵后的目标本来就是这个）
    ],
)
def test_sub_positions_sum_exactly_to_the_executed_account_position(before, intended, executed, expected):
    after = ex.allocate_sub_positions(before, intended, executed)
    assert after == pytest.approx(expected, abs=1e-15, rel=0.0)
    assert math.fsum(after) == executed  # 严格相等（不是容差内相等）


def test_a_float_tail_in_a_continuous_allocation_is_left_exactly_as_it_was() -> None:
    """收口只针对取整多减的实打实差额：连续数量下回分带来的浮点尾数不能触发缩放。2026-12-23 的只读重量里，按「严格相等」逐次缩放
    让 B 路径 21 个已落盘格的数字都变了（71,944 次分摊的差额最大只有 2.8e-14，首个分歧是一笔 ``exit`` 的第 16 位有效数字）。"""
    before, intended, executed = [0.3, -0.1], [0.30000000000000004, -0.1], 0.2
    legacy = [0.30000000000000004, -0.1]  # 修复前 allocate_sub_positions 的返回值（慢路径不做任何收口）：合计与实仓差 -2.8e-17
    assert math.fsum(legacy) != executed and abs(math.fsum(legacy) - executed) < 1e-15
    assert ex.allocate_sub_positions(before, intended, executed) == legacy  # 逐位相同，不缩放
    assert ex._close_allocation([0.30000000000000004, -0.1], 0.2) == legacy
    assert ex._close_allocation([0.5, 0.5], 1.0) == [0.5, 0.5]


def test_allocation_never_flips_a_sub_position_sign():
    after = ex.allocate_sub_positions([2.0, -1.0], [1.0, -0.5], 0.5)
    assert math.fsum(after) == 0.5 and after[0] >= 0.0 and after[1] <= 0.0
