"""阶段二十二 P0-B：千 U 账户的离散数量成交引擎（docs/PHASE22_REGISTER.md 第 3 节）。

纯模块部分（``src/indep_ai/execution.py``）：拆腿、步长、最小名义（精确卡线 / 差一步 / 跨线漂移）、不豁免、保证金、反手新腿失败、
同币多指令、部分成交、成交之后复核（等比减仓 / 减不动）、无约束时与连续数量账本逐笔相同。回测器层面的用例（默认关闭逐字节不变、
缺线、退池、资金费、未来扰动、成本单调、连续模式放大初始资金收益率不变）在集成之后补进同一个文件。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from src.indep_ai import execution as ex

PRICE = 10.0  # 两个合约的撮合价与校验价：1 单位 = 10 U，权益 1,000 U → 1 单位 = 0.1% 权益


@dataclass
class Pos:
    qty: float = 0.0
    last_price: float = PRICE


@dataclass(frozen=True)
class Order:
    kind: str
    weight: float
    target_notional: float


class Book:
    """与回测器 ``book`` 同一签名的记账回调：把持仓调到目标数量并记下这一笔。"""

    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def __call__(self, pos: Pos, j: int, kind: str, price: float, target_qty: float, rate: float, priced_by: str, weight: float, flows: list[float]) -> None:
        delta = target_qty - pos.qty
        pos.qty = target_qty
        self.rows.append((j, kind, price, delta, target_qty, rate, weight))
        flows[3] += abs(delta * price)


def engine(min_notional=0.0, *, qty_step=None, margin_rate=None, strict=False, net_cap=0.2, gross_cap=1.0, partial=1.0):
    return ex.DiscreteExecution(ex.ExecRules(min_notional, qty_step, margin_rate, not strict, strict, net_cap, gross_cap, partial=partial))


def fill(exec, orders, positions, *, equity=1000.0, price=PRICE, validation=PRICE, fee=0.0008, marks=None):
    """两个合约都在 ``price`` 成交、校验价 ``validation``、按 ``marks``（缺省最后有效价 10）盯市；返回 (入账笔数, 成交记录, 资金流)。"""
    booker, flows = Book(), [0.0, 0.0, 0.0, 0.0]
    last = {j: PRICE for j in positions} if marks is None else marks
    fills = exec.fill_hour(
        0, None, orders, positions, equity, fee, symbol_of=lambda j: f"S{j}", open_of=lambda j: price, mark_of=lambda j: last[j],
        validation_price=lambda j: validation, book=booker, flows=flows,
    )
    return fills, booker.rows, flows


def positions(*qtys: float) -> dict[int, Pos]:
    return {j: Pos(qty) for j, qty in enumerate(qtys)}


# --------------------------------------------------------------------------------------
# 拆腿与步长
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "current, target, expected",
    [
        (0.0, 0.5, (0.0, 0.5)),  # 空仓开仓：新增风险
        (0.5, 0.8, (0.0, 0.3)),  # 同向加仓：新增风险
        (0.5, 0.2, (-0.3, 0.0)),  # 同向减仓：只减仓
        (0.5, -0.2, (-0.5, -0.2)),  # 反手：平旧 + 开新
        (0.5, -0.5, (-0.5, -0.5)),  # 反手到等量空头
        (0.5, 0.0, (-0.5, 0.0)),  # 全平
        (-0.5, -0.8, (0.0, -0.3)),  # 空头加仓
        (-0.5, 0.3, (0.5, 0.3)),  # 空头反手
    ],
)
def test_split_order(current, target, expected):
    assert ex.split_order(current, target) == pytest.approx(expected, abs=1e-15, rel=0.0)


@pytest.mark.parametrize(
    "quantity, step, toward_zero, expected",
    [
        (0.0097, 0.003, True, 0.009),  # 非十进制步长向零取整
        (0.0097, 0.003, False, 0.012),  # 离零取整
        (-0.0097, 0.003, True, -0.009),
        (-0.0097, 0.003, False, -0.012),
        (0.009, 0.003, True, 0.009),  # 恰好落在步长整数倍上：浮点保护不舍掉一步
        (0.009, 0.003, False, 0.009),
        (0.0009, 0.003, True, 0.0),  # 差一步舍到 0
        (0.0031, 0.003, True, 0.003),
        (0.1234, 0.001, True, 0.123),  # 十进制步长
        (0.1234, 0.001, False, 0.124),
        (0.1234, None, True, 0.1234),  # 不模拟步长
        (0.0, 0.003, False, 0.0),
        (1.0, 0.1, True, 1.0),  # 1 ÷ 0.1 的浮点残渣不丢一步
        (0.3, 0.1, True, 0.3),
    ],
)
def test_round_step(quantity, step, toward_zero, expected):
    assert ex.round_step(quantity, step, toward_zero=toward_zero) == pytest.approx(expected, abs=1e-15, rel=0.0)


def test_exec_rules_validation():
    with pytest.raises(ValueError, match="min_notional"):
        ex.ExecRules(-1.0, None, None, True, False, 0.2, 1.0)
    with pytest.raises(ValueError, match="qty_step"):
        ex.ExecRules(5.0, 0.0, None, True, False, 0.2, 1.0)
    with pytest.raises(ValueError, match="qty_step"):
        ex.ExecRules(5.0, math.inf, None, True, False, 0.2, 1.0)
    with pytest.raises(ValueError, match="margin_rate"):
        ex.ExecRules(5.0, None, 0.0, True, False, 0.2, 1.0)
    with pytest.raises(ValueError, match="min_notional_strict"):
        ex.ExecRules(0.0, None, None, False, True, 0.2, 1.0)
    with pytest.raises(ValueError, match="partial"):
        ex.ExecRules(5.0, None, None, True, False, 0.2, 1.0, partial=0.0)


# --------------------------------------------------------------------------------------
# 最小名义：精确卡线、差一步、跨线漂移
# --------------------------------------------------------------------------------------
def test_exact_threshold_admitted():
    exec = engine(5.0)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.005, 5.0))], positions(0.0, 0.0))
    assert fills == 1 and rows[0][1] == "open" and rows[0][4] == 0.5  # 名义恰等于 5 U：放行
    assert exec.counts["n_rejected_min_notional"] == 0 and exec.events == []
    assert exec.notes == [(0.5, None)]


def test_one_step_below_rejected():
    exec = engine(5.0)
    fills, rows, flows = fill(exec, [(0, Order("open", 0.0049, 4.9))], positions(0.0, 0.0))
    assert fills == 0 and rows == [] and flows[3] == 0.0  # 不记手续费、不记持仓
    assert exec.counts["n_rejected_min_notional"] == 1 and exec.counts["rejected_notional"] == pytest.approx(4.9)
    assert exec.counts["n_exec_orders"] == 1 and exec.counts["n_exec_legs"] == 1
    event = exec.events[0]
    assert event[2:7] == ("S0", "open", "new", "rejected", "min_notional") and event[7] == pytest.approx(0.49) and event[8] == 0.0
    assert event[9] == PRICE and event[10] == PRICE and event[11] == pytest.approx(4.9) and event[12] == 0.0 and event[13] is False
    assert exec.notes == []  # 被拒的腿不产生成交标记


def test_drift_flag_and_open_price_check():
    # 数量按开盘价算（目标名义 ÷ 开盘价），所以按开盘价校验的名义恒等于目标名义；跨线漂移只来自校验价与开盘价之差
    exec = engine(5.0)
    fill(exec, [(0, Order("open", 0.0055, 5.5))], positions(0.0, 0.0), price=10.0, validation=9.0)  # 校验价 9：5.5 U × 0.9 = 4.95 U 被拒
    assert exec.counts["n_rejected_min_notional"] == 1 and exec.counts["n_drift_differs"] == 1 and exec.events[0][13] is True
    exec = engine(5.0)
    fill(exec, [(0, Order("open", 0.0049, 4.9))], positions(0.0, 0.0), price=10.0, validation=11.0)  # 校验价 11：4.9 U × 1.1 = 5.39 U 放行
    assert exec.counts["n_rejected_min_notional"] == 0 and exec.counts["n_drift_differs"] == 1 and exec.counts["n_post_fill_blocked"] == 0
    assert len(exec.notes) == 1 and exec.notes[0][1] is None and exec.notes[0][0] == pytest.approx(0.49)
    exec = engine(5.0)
    fill(exec, [(0, Order("open", 0.0055, 5.5))], positions(0.0, 0.0), price=9.0, validation=10.0)  # 两个价上都在门槛之上：没有漂移
    assert exec.counts["n_drift_differs"] == 0 and exec.counts["n_rejected_min_notional"] == 0


def test_reversal_new_leg_fails_closes_old_only():
    exec = engine(5.0)
    pos = positions(0.3, 0.0)  # 多头 3 U，反手指令的目标名义 -3 U：平旧 3 U、开新 3 U
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.003, -3.0))], pos)
    assert fills == 1 and pos[0].qty == 0.0  # 新腿低于门槛：只成交平旧部分
    assert [row[1] for row in rows] == ["exit_flip"] and rows[0][4] == 0.0 and rows[0][3] == pytest.approx(-0.3)
    assert exec.counts["n_rejected_min_notional"] == 1 and exec.counts["rejected_notional"] == pytest.approx(3.0)
    assert exec.notes == [(-0.3, None)]


def test_reversal_both_legs_fill_as_one_reverse():
    exec = engine(5.0)
    pos = positions(0.3, 0.0)  # 多头 3 U，反手到 -6 U：平旧 3 U（豁免）、开新 6 U（过门槛）——仍记一笔 reverse
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.006, -6.0))], pos)
    assert fills == 1 and rows[0][1] == "reverse" and pos[0].qty == pytest.approx(-0.6) and exec.events == []
    assert len(exec.notes) == 1 and exec.notes[0][1] is None and exec.notes[0][0] == pytest.approx(-0.9)


def test_reduce_only_exempt_then_strict():
    pos = positions(1.0, 0.0)  # 多头 10 U，减掉 3 U
    exec = engine(5.0)
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.007, 7.0))], pos)
    assert fills == 1 and pos[0].qty == pytest.approx(0.7) and rows[0][1] == "resize" and exec.events == []  # 缺省豁免：3 U 的减仓照常成交
    exec = engine(5.0, strict=True)
    pos = positions(1.0, 0.0)
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.007, 7.0))], pos)
    assert fills == 0 and pos[0].qty == 1.0 and rows == []  # 不豁免：3 U 的减仓被拒，残仓留在账上继续盯市
    assert exec.counts["n_rejected_min_notional_reduce"] == 1 and exec.events[0][4:7] == ("reduce", "rejected", "min_notional_reduce")
    # 残仓的名义回到门槛之上（这次要减 6 U）才减得动
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.004, 4.0))], pos)
    assert fills == 1 and pos[0].qty == pytest.approx(0.4)


def test_strict_full_close_of_residual_rejected():
    exec = engine(5.0, strict=True)
    pos = positions(0.3, 0.0)  # 残仓 3 U 低于门槛：全平的 3 U 同样被拒
    fills, rows, _ = fill(exec, [(0, Order("exit", 0.0, 0.0))], pos)
    assert fills == 0 and pos[0].qty == 0.3 and exec.counts["n_rejected_min_notional_reduce"] == 1


def test_strict_reversal_close_leg_rejected_drops_both():
    exec = engine(5.0, strict=True)
    pos = positions(0.3, 0.0)  # 反手：平旧 3 U 低于门槛被拒 → 开新部分也不下单（不能在旧仓还在时再开反向）
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.01, -10.0))], pos)
    assert fills == 0 and pos[0].qty == 0.3 and exec.counts["n_rejected_min_notional_reduce"] == 1 and exec.counts["n_rejected_min_notional"] == 0


def test_margin_insufficient():
    exec = engine(0.0, margin_rate=1.0)  # 1 倍杠杆、权益 1,000 U → 可用名义 = 1,000 − 已有 990 U = 10 U
    pos = positions(0.0, -99.0)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.06, 60.0))], pos)
    assert fills == 0 and pos[0].qty == 0.0 and exec.counts["n_rejected_margin"] == 1 and exec.counts["rejected_notional"] == pytest.approx(60.0)
    assert exec.events[0][6] == "margin"
    exec = engine(0.0, margin_rate=1.0)
    pos = positions(0.0, -99.0)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.006, 6.0))], pos)
    assert fills == 1 and pos[0].qty == pytest.approx(0.6)  # 6 U 放得下


def test_non_decimal_step_rounding():
    exec = engine(0.0, qty_step=0.003)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.0097, 0.97))], positions(0.0, 0.0))
    assert fills == 1 and rows[0][4] == pytest.approx(0.096)  # 新增风险向零取整：0.097 单位 → 0.096 单位，不为凑数放大
    assert exec.counts["rounded_notional_lost"] == pytest.approx(0.01) and exec.events == []
    exec = engine(0.0, qty_step=0.003)
    pos = positions(0.012, 0.0)  # 减掉 0.0027：离零取整到 0.003，只会多减
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.0093, 0.093))], pos)  # 目标 0.0093 单位
    assert fills == 1 and pos[0].qty == pytest.approx(0.009) and rows[0][1] == "resize" and rows[0][4] == pytest.approx(0.009)
    assert exec.counts["rounded_notional_lost"] == 0.0
    exec = engine(0.0, qty_step=0.003)
    pos = positions(0.0025, 0.0)  # 残仓 0.0025 不足一步：离零取整到 0.003 但不超过持仓 → 全平
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.00013, 0.0013))], pos)
    assert fills == 1 and pos[0].qty == 0.0
    exec = engine(0.0, qty_step=0.003)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.0029, 0.029))], positions(0.0, 0.0))
    assert fills == 0 and exec.counts["n_rounded_to_zero"] == 1 and exec.events[0][4:7] == ("new", "rounded", "qty_step")


def test_step_rounds_reversal_new_leg_to_zero():
    exec = engine(0.0, qty_step=0.1)
    pos = positions(0.25, 0.0)  # 反手到 -0.5 U：平旧 0.25、开新 -0.05 → 向零取整到 0：只成交平旧部分
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.0005, -0.5))], pos)
    assert fills == 1 and pos[0].qty == 0.0 and rows[0][1] == "exit_flip" and exec.counts["n_rounded_to_zero"] == 1


def test_step_reversal_both_legs_fill_as_one_reverse():
    exec = engine(0.0, qty_step=0.1)
    pos = positions(0.25, 0.0)  # 反手到 -5.5 U：平旧 0.25（离零取整到 0.3 → 不超过持仓 0.25）、开新 -0.55（向零取整到 -0.5）
    fills, rows, _ = fill(exec, [(0, Order("reverse", -0.0055, -5.5))], pos)
    assert fills == 1 and rows[0][1] == "reverse" and pos[0].qty == pytest.approx(-0.5) and exec.notes == [(-0.8, None)]
    assert exec.counts["rounded_notional_lost"] == pytest.approx(0.5) and exec.events == []  # 步长舍入不是部分成交


def test_same_symbol_keeps_last_order_and_multi_symbol_orders():
    # 同一撮合时点同一合约的两张指令：只保留最后一版（与回测器的挂单字典同一语义）——6 U 的平仓被 10 U 的开仓取代
    orders = [(0, Order("exit", 0.0, 0.0)), (0, Order("open", 0.01, 10.0))]
    pos = positions(0.6, 0.0)
    fills, rows, flows = fill(engine(0.0), orders, pos)
    assert fills == 1 and [row[1] for row in rows] == ["open"] and rows[0][3] == pytest.approx(0.4) and pos[0].qty == pytest.approx(1.0)
    assert flows[3] == pytest.approx(4.0)
    # 不同合约上的两张指令：先平 6 U（豁免）、再开 10 U（过门槛），逐笔各计一次名义
    orders = [(0, Order("exit", 0.0, 0.0)), (1, Order("open", 0.01, 10.0))]
    pos = positions(0.6, 0.0)
    exec = engine(5.0)
    fills, rows, flows = fill(exec, orders, pos)
    assert fills == 2 and [row[1] for row in rows] == ["exit", "open"] and pos[0].qty == 0.0 and pos[1].qty == pytest.approx(1.0)
    assert flows[3] == pytest.approx(16.0) and exec.counts["n_exec_orders"] == 2 and exec.events == []
    # 同一合约只留最后一版：从 0.6 单位到 1.0 单位是 4 U 的新增，低于门槛被拒
    exec = engine(5.0)
    pos = positions(0.6, 0.0)
    fills, rows, _ = fill(exec, [(0, Order("exit", 0.0, 0.0)), (0, Order("open", 0.01, 10.0))], pos)
    assert fills == 0 and pos[0].qty == 0.6 and exec.counts["n_rejected_min_notional"] == 1 and exec.counts["n_exec_orders"] == 1


# --------------------------------------------------------------------------------------
# 部分成交与成交之后复核
# --------------------------------------------------------------------------------------
def test_partial_fill_new_leg_only():
    exec = engine(0.0, partial=0.5)
    pos = positions(1.0, 0.0)  # 减 4 U 全额成交；另一腿开新 10 U 只成交一半
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.006, 6.0)), (1, Order("open", 0.01, 10.0))], pos)
    assert fills == 2 and pos[0].qty == pytest.approx(0.6) and pos[1].qty == pytest.approx(0.5)
    assert exec.counts["n_partial"] == 1 and exec.events[0][4:9] == ("new", "partial", "partial", 1.0, 0.5)
    assert exec.notes == [(-0.4, None), (1.0, None)]


def test_post_fill_review_cuts_gross_pro_rata():
    exec = engine(0.0)
    pos = positions(0.0, 0.0)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.6, 600.0)), (1, Order("open", -0.6, -600.0))], pos)  # 多空各 600 U：净敞口 0、总名义 1.2 倍
    assert fills == 4 and pos[0].qty == pytest.approx(50.0) and pos[1].qty == pytest.approx(-50.0)  # 各减 100 U，回到 1.0 倍
    assert [row[1] for row in rows] == ["open", "open", "risk_reduce", "risk_reduce"] and rows[2][6] == 0.0
    assert exec.counts["n_post_fill_reduce"] == 2 and exec.counts["post_fill_cut_notional"] == pytest.approx(200.0) and exec.counts["n_post_fill_infeasible"] == 0
    assert [note[1] for note in exec.notes] == [None, None, "post_fill", "post_fill"]
    assert all(event[4:7] == ("account", "post_fill_reduce", "post_fill") for event in exec.events)


def test_post_fill_review_cuts_net_same_direction_only():
    exec = engine(0.0)
    pos = positions(10.0, -5.0)  # 已有净敞口 +5%（多头 100 U、空头 50 U）；再加 200 U 多头 → 净敞口 25% 超过 20%
    fills, rows, _ = fill(exec, [(0, Order("resize", 0.3, 300.0))], pos)  # 目标名义 300 U = 新增 200 U 多头
    assert fills == 2 and pos[0].qty == pytest.approx(25.0) and pos[1].qty == -5.0  # 只减同向的新增多头 50 U
    assert exec.counts["n_post_fill_reduce"] == 1 and exec.counts["n_post_fill_infeasible"] == 0
    exec = engine(0.0)
    pos = positions(10.0, -5.0)
    fills, rows, _ = fill(exec, [(1, Order("resize", -0.15, -150.0))], pos)  # 反向的新增（加空）把净敞口压回去：不触发复核减仓
    assert fills == 1 and exec.counts["n_post_fill_reduce"] == 0 and pos[1].qty == pytest.approx(-15.0)


def test_blocked_when_account_already_over():
    exec = engine(0.0)
    pos = positions(30.0, 0.0)  # 已有净敞口 30%（缺线冻结的旧仓位），这一小时再加 10 U 多头：阻止并记录
    fills, rows, _ = fill(exec, [(1, Order("open", 0.01, 10.0))], pos)
    assert fills == 0 and rows == [] and pos[1].qty == 0.0
    assert exec.counts["n_post_fill_blocked"] == 1 and exec.events[0][4:8] == ("new", "post_fill_blocked", "post_fill", 1.0)
    # 同一账户上的空头新增会把净敞口压回去：放行；压完仍超限（旧仓位动不了）→ 如实记录仍超出的净敞口
    exec = engine(0.0)
    pos = positions(30.0, 0.0)
    fills, rows, _ = fill(exec, [(1, Order("open", -0.01, -10.0))], pos)
    assert fills == 1 and pos[1].qty == pytest.approx(-1.0) and exec.counts["n_post_fill_blocked"] == 0
    assert exec.counts["n_post_fill_infeasible"] == 1 and exec.events[-1][4:7] == ("account", "post_fill_stuck", "post_fill") and exec.events[-1][7] == pytest.approx(0.09)


def test_reduce_only_does_not_trigger_review():
    exec = engine(0.0)
    pos = positions(30.0, -1.0)  # 旧仓位缺线冻结：净敞口 30% 超限，这一小时只有另一份持仓上的减仓 → 不触发成交之后复核
    fills, rows, _ = fill(exec, [(1, Order("resize", -0.005, -5.0))], pos)
    assert fills == 1 and pos[1].qty == pytest.approx(-0.5) and exec.events == [] and exec.counts["n_post_fill_infeasible"] == 0


def test_post_fill_strict_stuck_records_residual_excess():
    # 不豁免：总名义超限只有 0.3 U，等比减到两腿各 0.15 U——都低于 5 U 下不了单；如实记录、不整腿平掉
    exec = engine(5.0, strict=True, gross_cap=0.8)
    pos = positions(0.0, 0.0)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.40015, 400.15)), (1, Order("open", -0.40015, -400.15))], pos)
    assert fills == 2 and pos[0].qty == pytest.approx(40.015) and pos[1].qty == pytest.approx(-40.015)
    assert exec.counts["n_post_fill_stuck"] == 2 and exec.counts["n_post_fill_infeasible"] == 1
    assert exec.events[-1][4:7] == ("account", "post_fill_stuck", "post_fill") and exec.events[-1][7] == pytest.approx(0.0003)


def test_post_fill_strict_redirects_share_to_executable_legs():
    # 不豁免、只看总名义：需要减 50 U；9.9 U 那一腿的份额 0.55 U 下不了单 → 890.1 U 那一腿先减 49.45 U；剩下 0.55 U 仍下不了单 → 如实记录
    exec = ex.DiscreteExecution(ex.ExecRules(5.0, None, None, False, True, None, 0.85))
    pos = positions(0.0, 0.0)
    fills, rows, _ = fill(exec, [(0, Order("open", 0.0099, 9.9)), (1, Order("open", -0.8901, -890.1))], pos)
    assert fills == 3 and pos[0].qty == pytest.approx(0.99) and pos[1].qty == pytest.approx(-84.065)
    assert exec.counts["n_post_fill_reduce"] == 1 and exec.counts["n_post_fill_stuck"] == 2 and exec.counts["n_post_fill_infeasible"] == 1
    assert exec.counts["post_fill_cut_notional"] == pytest.approx(49.45) and exec.events[-1][7] == pytest.approx(0.00055)


def test_events_match_schema():
    exec = engine(5.0, strict=True)
    fill(exec, [(0, Order("open", 0.004, 4.0))], positions(0.0, 0.0))
    assert len(exec.events[0]) == len(ex.EXECUTION_EVENT_SCHEMA) == 14
    assert set(exec.counts) == set(ex.EXECUTION_COUNT_KEYS)


# --------------------------------------------------------------------------------------
# 无约束的离散模式与连续数量账本逐笔相同
# --------------------------------------------------------------------------------------
def continuous(orders, positions, *, price=PRICE, fee=0.0008):
    """回测器原来的成交步骤：开盘按 ``目标名义 ÷ 开盘价`` 一步到位。"""
    booker, flows = Book(), [0.0, 0.0, 0.0, 0.0]
    for j, order in orders:
        target = order.target_notional / price
        if abs((target - positions[j].qty) * price) > 1e-12:
            booker(positions[j], j, order.kind, price, target, fee, "open", order.weight, flows)
    return booker.rows


def test_unconstrained_discrete_mode_matches_continuous_fills():
    orders = [
        (0, Order("open", 0.05, 50.0)), (1, Order("reverse", -0.02, -20.0)), (0, Order("resize", 0.03, 30.0)), (1, Order("exit", 0.0, 0.0)),
        (0, Order("exit_pool", 0.0, 0.0)), (1, Order("open", -0.01, -10.0)), (0, Order("exit", 0.0, 0.0)),
    ]
    reference, discrete = positions(0.0, 0.4), positions(0.0, 0.4)
    expected = continuous(orders, reference)
    exec = engine(0.0)
    got = []
    for order in orders:
        fills, rows, _ = fill(exec, [order], discrete)
        got += rows
    assert got == expected and [pos.qty for pos in discrete.values()] == [pos.qty for pos in reference.values()]
    assert exec.events == [] and exec.notes == [(row[3], None) for row in got]
    assert exec.counts["n_exec_orders"] == 6 and exec.counts["n_exec_legs"] == 6  # 目标与现状无差的两张不产生成交；反手是一条带平旧与开新两部分的腿


# ======================================================================================
# 二、回测器层面：开关、成交分支、缺线、退池、资金费、未来扰动、成本单调、放大初始资金
# ======================================================================================
import dataclasses  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402

import test_phase18_order_review as T18  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import universe as un  # noqa: E402

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
COST = bt.CostSpec(0.0008, 0.0008)
SCORES = {0: 0.010, 1: 0.008, 2: -0.010, 3: -0.008}  # 去均值后 0 / 1 做多、2 / 3 做空（σ = 0.02、四个合约时各占权益的 10%）


def rules(**changes: object) -> bt.TradingRules:
    """统一 P0 执行基线（缩放后死区 + 订单复核 + 保守订单复核）换成 1,000 U 的账户，再换上给定的开关。"""
    base = T18.rules(initial_equity=1000.0, order_risk_review=True, order_review_conservative=True)
    return dataclasses.replace(base, **changes)


def panel(hours: int = 240, n: int = 6, invalid: tuple[tuple[int, int], ...] = (), funding: dict[tuple[int, int], float] | None = None) -> un.DensePanel:
    dense = T18.make_dense(n=n, hours=hours, invalid=invalid)
    if funding:
        rates = np.zeros_like(dense.funding_rate)
        for (j, hour), rate in funding.items():
            rates[j, hour] = rate
        dense = dataclasses.replace(dense, funding_rate=rates)
    return dense


def preds(blocks: dict[int, dict[int, float]] | None = None, sigma: float = 0.02) -> bt.Predictions:
    """``{决策小时: {合约: 分数}}`` 的合成预测；缺省只在第 0 天给 ``SCORES``。"""
    blocks = {0: SCORES} if blocks is None else blocks
    flat = [(hour, j, value) for hour, scores in blocks.items() for j, value in scores.items()]
    return bt.Predictions(
        np.asarray([h for h, _, _ in flat], dtype=np.int64), np.asarray([j for _, j, _ in flat], dtype=np.int64),
        np.asarray([v for _, _, v in flat], dtype=np.float64), np.full(len(flat), sigma, dtype=np.float64),
    )


def run(dense, predictions, rules, cost=COST, pools=None, **kwargs) -> bt.BacktestResult:
    end = dense.close.shape[1] - 1
    return bt.run_backtest(
        dense, pools or T18.make_pools(dense, dense.time_of(end)), predictions, rules, cost, start=dense.time_of(0), end=dense.time_of(end), **kwargs
    )


# --------------------------------------------------------------------------------------
# 开关、字段位置与配置接线
# --------------------------------------------------------------------------------------
def test_switch_defaults_off_and_validates_its_inputs():
    base = bt.TradingRules()
    assert (base.min_notional, base.qty_step, base.margin_rate, base.reduce_exempt, base.min_notional_strict, base.phase22) == (0.0, None, None, True, False, False)
    assert bt.PHASE22_TRADING_KEYS == ("min_notional", "qty_step", "margin_rate", "reduce_exempt", "min_notional_strict")
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names.index("min_notional") == names.index("decision_hours") - 5 and names.index("min_notional_strict") == names.index("decision_hours") - 1
    assert names.index("weak_entry_filter_quantile") == names.index("decision_hours") + 1  # 阶段二十的位置锁不动
    assert names[-8:] == list(bt.PHASE10_TRADING_KEYS) and names[-9] == "funding_filter_24h_cap" and names[-10] == "crash_guard"
    for bad in (-1.0, True):
        with pytest.raises(ValueError, match="min_notional"):
            bt.TradingRules(min_notional=bad)
    for bad in (0.0, -0.001, math.inf, math.nan):
        with pytest.raises(ValueError, match="qty_step"):
            bt.TradingRules(qty_step=bad)
    with pytest.raises(ValueError, match="margin_rate"):
        bt.TradingRules(margin_rate=0.0)
    with pytest.raises(ValueError, match="min_notional_strict"):
        bt.TradingRules(min_notional=5.0, min_notional_strict=True)  # 不豁免要求 reduce_exempt: false
    with pytest.raises(ValueError, match="min_notional_strict"):
        bt.TradingRules(min_notional_strict=True, reduce_exempt=False)  # 不豁免要求 min_notional > 0
    with pytest.raises(ValueError, match="阶段十交易映射"):
        bt.TradingRules(min_notional=5.0)  # 阶段九原映射上没有离散成交
    on = rules(min_notional=5.0, min_notional_strict=True, reduce_exempt=False)
    assert on.phase22 and on.phase10 and on.phase19 and on.phase18 and on.phase17
    assert rules(qty_step=0.001).phase22 and rules(margin_rate=0.1).phase22 and not rules().phase22


def test_config_wiring_declares_the_keys_and_keeps_the_off_snapshot_unchanged():
    cfg = yaml.safe_load((AI_DIR / "p21_g03_f03_db06.yaml").read_text(encoding="utf-8"))
    off = ai.load_params(cfg)
    assert off.rules.phase22 is False and "离散数量成交" not in off.config_line()
    off_trading = yaml.safe_load(ai.snapshot(cfg, off))["resolved"]["trading"]
    assert not any(key in off_trading for key in bt.PHASE22_TRADING_KEYS)  # 未声明的键不进快照
    on_cfg = {**cfg, "trading": {**cfg["trading"], "min_notional": 5.0, "reduce_exempt": False, "min_notional_strict": True}}
    on = ai.load_params(on_cfg)
    on_trading = yaml.safe_load(ai.snapshot(on_cfg, on))["resolved"]["trading"]
    assert (on_trading["min_notional"], on_trading["reduce_exempt"], on_trading["min_notional_strict"]) == (5.0, False, True)
    assert "qty_step" not in on_trading and "margin_rate" not in on_trading  # 没有声明的键不进快照
    assert "离散数量成交" in on.config_line() and "不豁免" in on.config_line() and "5 U" in on.config_line()
    partial_cfg = {**cfg, "trading": {**cfg["trading"], "min_notional": 10.0}}  # 只声明最小名义：豁免与否仍是默认值
    partial = ai.load_params(partial_cfg)
    assert partial.rules.phase22 and partial.rules.reduce_exempt and not partial.rules.min_notional_strict
    assert "减仓豁免" in partial.config_line() and "不豁免" not in partial.config_line()


def test_default_off_leaves_the_result_unchanged():
    off = run(panel(), preds(), rules())
    assert off.execution is None and off.fills.columns == list(bt.FILL_SCHEMA)
    evaluated = bt.evaluate(off, btc_ret={})
    assert "execution" not in evaluated and off.counts["n_fills"] > 0


# --------------------------------------------------------------------------------------
# 离散成交：精确卡线 / 差一步、无约束逐字节相同、步长
# --------------------------------------------------------------------------------------
def test_engine_rejects_opens_below_the_minimum_and_admits_the_exact_threshold():
    dense = panel()
    small = run(dense, preds(), rules(min_notional=5.0, max_single_weight=0.004))  # 每腿 4 U：全部被拒
    assert small.fills.height == 0 and small.execution["counts"]["n_rejected_min_notional"] > 0 and small.execution["counts"]["n_exec_legs"] > 0
    events = small.execution["events"]
    assert set(events["action"]) == {"rejected"} and set(events["reason"]) == {"min_notional"} and set(events["leg"]) == {"new"}
    assert float(small.ledger["equity"].max()) == 1000.0 and float(small.ledger["equity"].min()) == 1000.0  # 不记持仓、不记手续费
    exact = run(dense, preds(), rules(min_notional=5.0, max_single_weight=0.005))  # 名义恰等于 5 U：放行
    assert exact.fills.height > 0 and exact.execution["counts"]["n_rejected_min_notional"] == 0 and exact.execution["events"].height == 0
    assert set(np.abs(exact.fills["notional"].to_numpy())) == {5.0}
    bigger = run(dense, preds(), rules(min_notional=5.0, max_single_weight=0.006))  # 6 U：放行
    assert bigger.fills.height == exact.fills.height and bigger.execution["events"].height == 0
    assert bt.evaluate(bigger, btc_ret={})["execution"]["min_notional"] == 5.0


def test_unconstrained_discrete_mode_is_byte_identical_to_the_continuous_ledger():
    dense = panel(hours=480)
    blocks = {day * 24: {j: value * (1 if day % 3 else -1) for j, value in SCORES.items()} for day in range(20)}  # 每三天翻转一次：开仓、反手、平仓都有
    reference = run(dense, preds(blocks), rules())
    discrete = run(dense, preds(blocks), rules(min_notional=1e-9))  # 最小名义取任何订单都过得去的极小值：引擎打开、没有实际约束
    assert discrete.ledger.equals(reference.ledger) and discrete.fills.drop("req_qty", "exec_note").equals(reference.fills)
    assert discrete.counts == reference.counts and discrete.pnl == reference.pnl and discrete.identity_error == reference.identity_error
    assert discrete.fills["req_qty"].to_numpy().tolist() == discrete.fills["qty_delta"].to_numpy().tolist()  # 请求数量 = 成交数量
    assert set(discrete.fills["exec_note"].to_list()) == {None} and discrete.execution["events"].height == 0
    counts = discrete.execution["counts"]
    assert counts["n_exec_orders"] == discrete.counts["n_fills"] and counts["n_exec_legs"] == discrete.counts["n_fills"]
    assert all(counts[key] == 0.0 for key in ex.EXECUTION_COUNT_KEYS if key.startswith(("n_rejected", "n_rounded", "n_partial", "n_post_fill", "n_drift")))


def test_step_rounds_new_risk_toward_zero_and_reductions_never_leave_more():
    stepped = run(panel(), preds(), rules(qty_step=5.0, max_single_weight=0.0123))  # 目标 12.3 U（价格 1：1 单位 = 1 U）：新增风险向零取整到 10 单位 = 10 U
    opens = stepped.fills.filter(pl.col("kind") == "open")
    assert opens.height > 0 and set(np.abs(opens["notional"].to_numpy())) == {10.0}
    assert stepped.execution["counts"]["rounded_notional_lost"] == pytest.approx(2.3 * opens.height)
    assert stepped.execution["counts"]["n_rejected_min_notional"] == 0 and stepped.execution["counts"]["n_rounded_to_zero"] == 0


# --------------------------------------------------------------------------------------
# 缺线、退池、资金费
# --------------------------------------------------------------------------------------
def test_missing_bars_defer_orders_and_stale_closes_bypass_the_engine():
    # 缺线 4 小时：第 1 天的平仓指令顺延，恢复有效后的第一根开盘经离散引擎成交
    gap = panel(invalid=[(0, hour) for hour in range(24, 28)])
    deferred = run(gap, preds({0: SCORES, 24: {0: -0.030, 1: 0.010, 2: -0.020, 3: -0.020}}), rules(min_notional=5.0))
    later = deferred.fills.filter((pl.col("symbol") == gap.symbols[0]) & (pl.col("time") > gap.time_of(0)))  # 第 0 小时的开仓之后，S00 的下一笔成交
    assert deferred.counts["n_deferred"] >= 1 and later.height >= 1 and later["time"].min() == gap.time_of(28)
    assert later.filter(pl.col("time") == gap.time_of(28))["exec_note"].null_count() == later.filter(pl.col("time") == gap.time_of(28)).height
    # 缺线 24 小时：持仓按最后有效收盘价强平（Taker 费），不经过离散引擎
    dense = panel(invalid=[(0, hour) for hour in range(24, 48)])
    result = run(dense, preds({0: SCORES}), rules(min_notional=5.0))
    assert result.counts["n_stale_closes"] == 1
    stale = result.fills.filter(pl.col("kind") == "stale_close")
    assert stale.height == 1 and stale["symbol"][0] == dense.symbols[0] and stale["priced_by"][0] == "last_close" and stale["time"][0] == dense.time_of(47)
    assert math.isnan(stale["req_qty"][0]) and stale["exec_note"][0] is None  # 请求数量记 NaN、没有执行标记
    opened = result.fills.filter(pl.col("priced_by") == "open")
    assert opened.height > 0 and opened["exec_note"].null_count() == opened.height


def test_exit_pool_goes_through_the_engine_and_funding_settles_on_engine_fills():
    dense = panel(hours=800, funding={(0, 8): 0.0001, (0, 32): 0.0001, (1, 16): -0.0002})  # 跨两天的资金费结算
    month = un.month_starts(dense.start, dense.time_of(799))[1]  # 2021-04-01：S01 退池
    pools = T18.make_pools(dense, dense.time_of(799), members={month: [symbol for k, symbol in enumerate(dense.symbols) if k != 1]})
    result = run(dense, preds(), rules(min_notional=5.0), pools=pools)
    exited = result.fills.filter(pl.col("kind") == "exit_pool")
    assert exited.height == 1 and exited["symbol"][0] == dense.symbols[1] and exited["time"][0] == month  # 退池的平仓照常成交（只减仓豁免）
    assert result.execution["counts"]["n_rejected_min_notional_reduce"] == 0
    assert float(result.fills.filter(pl.col("symbol") == dense.symbols[0])["qty_delta"][0]) == 100.0  # 四个合约各 100 U
    assert float(result.symbols.filter(pl.col("symbol") == dense.symbols[0])["funding_pnl"][0]) == pytest.approx(-100.0 * 0.0001 * 2)
    assert float(result.symbols.filter(pl.col("symbol") == dense.symbols[1])["funding_pnl"][0]) == pytest.approx(100.0 * 0.0002)
    assert float(result.ledger.filter(pl.col("timestamp") == dense.time_of(32))["funding_pnl"][0]) == pytest.approx(-0.010)
    assert float(result.ledger.filter(pl.col("timestamp") == dense.time_of(16))["funding_pnl"][0]) == pytest.approx(0.020)
    assert result.identity_error <= 1e-9
    strict = run(dense, preds(), rules(min_notional=5.0, reduce_exempt=False, min_notional_strict=True), pools=pools)
    assert strict.fills.filter(pl.col("kind") == "exit_pool").height == 1  # 100 U 的退池平仓远在门槛之上：不豁免也成交


def test_strict_mode_rejects_a_reduction_below_the_minimum_and_keeps_the_residual_marked():
    dense = panel(hours=240, funding={(1, hour): 0.0001 for hour in (10, 34, 58)})  # 残仓跨三天照常结算资金费
    pools = T18.make_pools(dense, dense.time_of(239), members={dense.time_of(0): [symbol for k, symbol in enumerate(dense.symbols) if k != 1]})
    blocks = {0: {0: 0.010, 2: -0.010}}  # 另开 S00 多、S02 空各 150 U；S01 已退池
    state = bt.BacktestState({1: bt._Pos(qty=3.0, avg_cost=1.0, last_price=1.0, w_cur=0.003)}, {}, 1000.0, ())  # 窗口开始时 S01 已有 3 U 的残仓
    exempt = run(dense, preds(blocks), rules(min_notional=5.0), pools=pools, init_state=state)
    exited = exempt.fills.filter(pl.col("kind") == "exit_pool")
    assert exited.height == 1 and exited["symbol"][0] == dense.symbols[1] and exited["time"][0] == dense.time_of(0)  # 豁免：3 U 的平仓照常成交
    assert exempt.symbols.filter(pl.col("symbol") == dense.symbols[1])["funding_pnl"][0] == 0.0 and exempt.counts["n_open_end"] == 2
    strict = run(dense, preds(blocks), rules(min_notional=5.0, reduce_exempt=False, min_notional_strict=True), pools=pools, init_state=state)
    assert "exit_pool" not in set(strict.fills["kind"]) and strict.counts["n_open_end"] == 3  # 不豁免：3 U 的减仓每个决策日都被拒，残仓留在账上继续盯市
    events = strict.execution["events"]
    assert events.height >= 1 and set(events["leg"]) == {"reduce"} and set(events["action"]) == {"rejected"} and set(events["reason"]) == {"min_notional_reduce"}
    assert strict.execution["counts"]["n_rejected_min_notional_reduce"] == events.height and float(strict.ledger["gross_notional"][-1]) == 303.0
    assert float(strict.symbols.filter(pl.col("symbol") == dense.symbols[1])["funding_pnl"][0]) == pytest.approx(-3.0 * 0.0001 * 3)
    assert float(strict.ledger.filter(pl.col("timestamp") == dense.time_of(34))["funding_pnl"][0]) == pytest.approx(-0.0003)
    assert strict.identity_error <= 1e-9


# --------------------------------------------------------------------------------------
# 未来扰动、成本单调、放大初始资金
# --------------------------------------------------------------------------------------
def test_perturbing_the_future_does_not_change_earlier_orders_or_fills():
    hours = 240
    cut = 72
    plain = panel(hours=hours)
    flipped = preds({day * 24: SCORES for day in range(4)} | {day * 24: {j: -value for j, value in SCORES.items()} for day in range(4, 10)})
    before = run(plain, flipped, rules(min_notional=5.0))
    arrays = {name: getattr(plain, name).copy() for name in ("open", "high", "low", "close")}
    for array in arrays.values():  # 第 72 小时起 S00 的价格翻倍、之后的预测全部翻转
        array[0, cut:] = 2.0
    moved = dataclasses.replace(plain, **arrays)
    after = run(moved, flipped, rules(min_notional=5.0))
    cut_time = plain.time_of(cut)
    assert before.fills.filter(pl.col("time") < cut_time).equals(after.fills.filter(pl.col("time") < cut_time))
    assert before.ledger.filter(pl.col("timestamp") < cut_time).equals(after.ledger.filter(pl.col("timestamp") < cut_time))
    assert not before.fills.filter(pl.col("time") >= cut_time).equals(after.fills.filter(pl.col("time") >= cut_time))  # 之后的成交确实不同


def test_cost_monotonicity_on_the_same_set_of_fills():
    dense = panel(hours=240)
    blocks = {0: SCORES, 48: {j: 0.0 for j in SCORES}}  # 第 0 天开仓、第 2 天全部平掉：决策只看分数，三种费率下是同一组成交
    results = [run(dense, preds(blocks), rules(min_notional=5.0), cost=bt.CostSpec(fee, fee)) for fee in (0.0002, 0.0008, 0.0020)]
    keys = [{(row["time"], row["symbol"], row["kind"]) for row in result.fills.iter_rows(named=True)} for result in results]
    assert keys[0] == keys[1] == keys[2] and len(keys[0]) > 0
    nets = [result.pnl["net"] for result in results]
    assert nets[0] > nets[1] > nets[2] and all(result.pnl["sum_fees"] == pytest.approx(result.ledger["traded"].sum() * fee) for result, fee in zip(results, (0.0002, 0.0008, 0.0020), strict=True))


def test_continuous_mode_scales_exactly_with_initial_equity():
    dense = panel(hours=480)
    blocks = {day * 24: {j: value * (1 if day % 3 else -1) for j, value in SCORES.items()} for day in range(20)}
    paths = {equity: run(dense, preds(blocks), rules(initial_equity=equity)).ledger["equity"].to_numpy() / equity for equity in (1000.0, 2000.0, 3000.0)}
    reference = paths[1000.0]
    assert np.array_equal(paths[2000.0], reference)  # 连续数量路径：初始资金同比放大，收益率不变（×2 是二进制精确缩放，逐位相同）
    assert np.allclose(paths[3000.0], reference, rtol=1e-12, atol=0.0)  # ×3 只差浮点舍入（实测相对误差 2.2e-16），不是逐位相同
    traded = {equity: run(dense, preds(blocks), rules(initial_equity=equity)).ledger["traded"].to_numpy() / equity for equity in (1000.0, 2000.0)}
    assert np.array_equal(traded[1000.0], traded[2000.0])
