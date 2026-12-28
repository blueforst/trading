"""阶段五支柱 B（Delta 中性期现资金费率套利）的回归、防泄露与账务测试（docs/PHASE5_DUAL_PILLAR_SPEC.md 第 1.1、3 节）。

覆盖：
1. **乘数配对**：``1000*`` / ``1000000*`` 永续与去前缀现货的乘数、同名优先；
2. **严格 1:1 币数对冲**：``1000PEPE`` 现货 +500% / −80% 的手算闭环，两条腿的浮盈逐小时相抵（误差 < 1e-12）；
3. **诚实账务**：买现货从现金实扣本金，四条腿全部扣费（现货 = 1.25 × 永续），空头收正资金费、结算小时开盘才建仓的不计当小时；
4. **进出规则**：最短持仓 72 小时、期现脱锚紧急退出（Taker 费率）、缺线强平（缺线腿按最后有效 close 成交，当月不再新开）、
   持仓数与现货配额上限、保证金率 < 30% 时下一小时开盘把全部配对减半；
5. **账户恒等式**：``Total_Equity = USDT_Cash + Spot_MV + Perp_UPnL`` 每小时误差为 0，``Futures_Equity`` 全程为正；
6. **零前视**：随机篡改截断时刻之后一根 K 线起的全部永续 / 现货行情与资金费率，截断时刻及之前的套利池、信号、账本与
   已了结的配对记录逐元素不变（三个截断点）；
7. 月度套利池各道门槛的因果手算、锁定配置、指标口径与分支一的对照、编排与命令行冒烟。
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

from scripts.run_phase5_carry import main as carry_cli
from src.config import REPO_ROOT, load_config
from src.carry import backtester as cb
from src.carry import metrics as cm
from src.carry import pipeline as lv
from src.carry import signals as cs
from src.carry import universe as cu
from src.carry.report import yamlable
from src.carry.spot_data import (
    PAIR_SCHEMA,
    PARTITION_FILE,
    SMOKE_HOURS,
    SPOT_COLUMNS,
    SPOT_SCHEMA,
    cast_to_spot_schema,
    make_synthetic_markets,
    pair_candidates,
    pair_multiplier,
    perp_base,
    spot_base,
    read_spot_panel,
)
from src.cta import backtester as cta  # 仅用于对照指标口径（测试可以跨分支，源码不行）
from src.cta import pipeline as cp

UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)  # 月初、8H 决策点
HOUR = dt.timedelta(hours=1)
PERP, SPOT = "X/USDT:USDT", "X/USDT"
FEE = 0.0008
COST = cb.CarryCost()  # 永续 0.0008、现货 0.001（1.25 ×）
NOTIONAL = 0.12  # 单配对目标现货权重 12% × 决策时点权益 1.0
QTY = NOTIONAL / 100.0  # 入场价 100 时的现货币数（乘数 1 时也是永续张数）
ENTRY_HOUR = 8  # 第 0 小时的决策读不到 T-1h 的信号，第一个能开仓的决策点在 T+8h
CONFIG = "configs/carry/p5_carry_y1_baseline.yaml"


def assert_tables_well_formed(text: str) -> None:
    """Markdown 里每张表的每一行竖线数都与表头相同（宽表靠肉眼核对不可靠），且没有未渲染的 LaTeX / HTML 实体。"""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].startswith("| ") and index + 1 < len(lines) and lines[index + 1].startswith("| ---"):
            width, row = lines[index].count("|"), index
            while row < len(lines) and lines[row].startswith("|"):
                assert lines[row].count("|") == width, f"第 {row + 1} 行的列数与表头不一致：{lines[row][:80]}"
                row += 1
            index = row
        else:
            index += 1
    assert not any("\\times" in raw or "&#" in raw for raw in lines), "报告里有未渲染的 LaTeX / HTML 实体"


_GFM_DELIMITER = re.compile(r"^\|(\s*:?-{3,}:?\s*\|)+\s*$")


def _gfm_cells(line: str) -> list[str]:
    body = line.strip()
    assert body.startswith("|") and body.endswith("|") and len(body) >= 2, f"表格行没有以竖线收尾：{line[:80]}"
    return re.split(r"(?<!\\)\|", body[1:-1])


def assert_gfm_tables(text: str) -> None:
    """GFM 口径的表结构检查（阶段二十九起的新报告用；``assert_tables_well_formed`` 只认 ``| ---`` 开头的分隔行、按原始竖线数，
    拦不住 ``|:---|`` 风格的表，也拦不住表头里未转义的竖线）：每张表的表头与分隔行格数相同（只数未转义的竖线——表头里的 ``|ρ|``
    必须写成 ``\\|ρ\\|``，否则表头格数多于分隔行、GFM 不认这张表）、表体每行格数与表头相同、表前是空行（紧跟列表项或段落的表头不会被
    渲染成表）。"""
    lines = text.split("\n")
    index = 0
    while index + 1 < len(lines):
        if lines[index].startswith("|") and _GFM_DELIMITER.fullmatch(lines[index + 1].strip()):
            assert index == 0 or not lines[index - 1].strip(), f"第 {index + 1} 行的表前没有空行：{lines[index - 1][:60]!r}"
            header = _gfm_cells(lines[index])
            delimiter = _gfm_cells(lines[index + 1])
            assert len(header) == len(delimiter), f"第 {index + 1} 行的表头有 {len(header)} 格、分隔行有 {len(delimiter)} 格：{lines[index][:80]}"
            row = index + 2
            while row < len(lines) and lines[row].startswith("|"):
                assert len(_gfm_cells(lines[row])) == len(header), f"第 {row + 1} 行的列数与表头不一致：{lines[row][:80]}"
                row += 1
            index = row
        else:
            index += 1


# --------------------------------------------------------------------------------------
# 手工构造配对行情
# --------------------------------------------------------------------------------------
def make_bars(
    n_hours: int,
    *,
    pairs: tuple[tuple[str, str, int], ...] = ((PERP, SPOT, 1),),
    spot: float | np.ndarray = 100.0,
    basis: float | np.ndarray = 0.0,
    signal_basis: float | np.ndarray | None = None,
    funding: dict[int, float] | None = None,
    ann7: float | np.ndarray = 0.30,
    ann3: float | np.ndarray = 0.30,
    invalid: tuple[int, ...] = (),
    start: dt.datetime = T0,
) -> cb.PairBars:
    """各配对共用一条价格路径的 :class:`cb.PairBars`：``basis`` 是永续相对 ``M × 现货`` 的溢价（开盘价、收盘价与信号共用；
    信号可另给 ``signal_basis``）。``invalid`` 里的小时两条腿都没有有效 K 线。"""
    n = len(pairs)

    def path(value: float | np.ndarray | None, default: float) -> np.ndarray:
        if value is None:
            return np.full(n_hours, default)
        return np.broadcast_to(np.asarray(value, dtype=float), (n_hours,)).copy()

    s_close, b = path(spot, 100.0), path(basis, 0.0)
    multipliers = np.array([multiplier for _, _, multiplier in pairs], dtype=float)[:, None]
    arrays = {
        "perp_open": multipliers * s_close[None, :] * (1.0 + b[None, :]),
        "perp_close": multipliers * s_close[None, :] * (1.0 + b[None, :]),
        "spot_open": np.tile(s_close, (n, 1)),
        "spot_close": np.tile(s_close, (n, 1)),
        "funding": np.zeros((n, n_hours)),
        "ann_fund_7d": np.tile(path(ann7, 0.30), (n, 1)),
        "ann_fund_3d": np.tile(path(ann3, 0.30), (n, 1)),
        "basis": np.tile(path(signal_basis, 0.0) if signal_basis is not None else b, (n, 1)),
    }
    for hour in invalid:
        for name in ("perp_open", "perp_close", "spot_open", "spot_close", "funding"):
            arrays[name][:, hour] = float("nan")
    for hour, rate in (funding or {}).items():
        arrays["funding"][:, hour] = rate
    pairs_frame = pl.DataFrame(
        {"perp_symbol": [p for p, _, _ in pairs], "spot_symbol": [s for _, s, _ in pairs], "multiplier": [m for _, _, m in pairs]},
        schema=PAIR_SCHEMA,
    )
    return cb.PairBars(pairs_frame, start, **arrays)


def run(
    bars: cb.PairBars, *, rules: cb.CarryRules | None = None, params: cb.AccountParams | None = None, cost: cb.CarryCost = COST
) -> cb.CarryResult:
    pools = {cu.month_floor(bars.start): bars.pairs["perp_symbol"].to_list()}
    return cb.run_carry_backtest(bars, pools, rules or cb.CarryRules(), params or cb.AccountParams(), cost)


def row(result: cb.CarryResult, hour: int) -> dict:
    return result.ledger.row(hour, named=True)


def many(n: int) -> tuple[tuple[str, str, int], ...]:
    return tuple((f"P{i:02d}/USDT:USDT", f"P{i:02d}/USDT", 1) for i in range(n))


def assert_identical(left: pl.DataFrame, right: pl.DataFrame) -> None:
    """逐元素完全一致：行数、null 位置与非 null 值（误差为 0；NaN 的位置也要相同）。"""
    assert left.height == right.height
    for name in left.columns:
        a, b = left[name], right[name]
        assert a.is_null().to_list() == b.is_null().to_list(), name
        if a.dtype.is_numeric():
            np.testing.assert_array_equal(a.to_numpy(), b.to_numpy(), err_msg=name)
        else:
            assert a.to_list() == b.to_list(), name


# ======================================================================================
# 一、乘数配对
# ======================================================================================
def test_pair_multiplier_follows_the_prefix_rule_and_prefers_the_same_name():
    assert perp_base("1000PEPE/USDT:USDT") == "1000PEPE" and spot_base("PEPE/USDT") == "PEPE"
    assert pair_multiplier("BTC/USDT:USDT", "BTC/USDT") == 1
    assert pair_multiplier("1000PEPE/USDT:USDT", "PEPE/USDT") == 1000
    assert pair_multiplier("1000000MOG/USDT:USDT", "MOG/USDT") == 1_000_000
    assert pair_multiplier("PEPE/USDT:USDT", "SHIB/USDT") is None  # 同名异币：对不上
    assert pair_multiplier("1000PEPE/USDT:USDT", "SHIB/USDT") is None
    pairs = pair_candidates(
        ["1000PEPE/USDT:USDT", "BTC/USDT:USDT", "1000SATS/USDT:USDT", "DOGE/USDT:USDT"],
        ["PEPE/USDT", "BTC/USDT", "1000SATS/USDT"],
    )
    assert pairs.columns == ["perp_symbol", "spot_symbol", "multiplier"]
    assert pairs.rows() == [
        ("1000PEPE/USDT:USDT", "PEPE/USDT", 1000),  # 去前缀配对，乘数 1000
        ("1000SATS/USDT:USDT", "1000SATS/USDT", 1),  # 现货就叫 1000SATS：同名优先，乘数 1
        ("BTC/USDT:USDT", "BTC/USDT", 1),
    ]


# ======================================================================================
# 二、1:1 币数对冲与账务
# ======================================================================================
def test_hundred_x_perp_hedge_cancels_a_500pct_rally_and_an_80pct_crash():
    """1000PEPE：现货从 1 涨到 6（+500%）再跌到 1.2（较峰值 −80%），现货多头与 1× 永续空头的浮盈逐小时相抵。"""
    n, rally, crash = 200, 100, 150
    spot = np.ones(n)
    spot[10 : rally + 1] = np.linspace(1.0, 6.0, rally + 1 - 10)  # 第 10~100 小时线性涨到 6
    spot[rally:crash] = 6.0
    spot[crash:] = 1.2
    result = run(make_bars(n, pairs=(("1000PEPE/USDT:USDT", "PEPE/USDT", 1000),), spot=spot))
    legs = result.fills.filter(pl.col("action") == "open")
    spot_qty = legs.filter(pl.col("leg") == "spot")["qty"][0]
    perp_qty = legs.filter(pl.col("leg") == "perp")["qty"][0]
    assert spot_qty == pytest.approx(NOTIONAL, rel=1e-15)  # 0.12 个币（入场价 1）
    assert perp_qty == pytest.approx(0.00012, rel=1e-15)  # 0.00012 张（1 张 = 1000 个币）
    assert abs(spot_qty - perp_qty * 1000) < 1e-12  # 底层币数严格 1:1
    flat = 1.0 - NOTIONAL * COST.spot_one_way - NOTIONAL * COST.fee_perp_one_way  # 初始 − 两条开仓腿的费用
    for hour in (rally, rally + 20, crash, crash + 1, n - 1):  # +500% 的峰值与 −80% 之后
        assert abs(result.equity[hour] - flat) < 1e-12, hour  # 权益不动：对冲误差 < 1e-12
        ledger = row(result, hour)
        assert ledger["n_pairs"] == 1 and ledger["carry_funding_pnl"] == 0.0
        assert abs(ledger["spot_mv"] - spot_qty * spot[hour]) < 1e-15
        assert abs(ledger["spot_mv"] - perp_qty * 1000.0 * spot[hour]) < 1e-12  # 两腿名义额相等
        assert abs(ledger["carry_unrealized"]) < 1e-12
    assert abs(spot_qty * 6.0 - 0.72) < 1e-12 and abs(spot_qty * 1.2 - 0.144) < 1e-12  # 手算：峰值 0.72、崩盘后 0.144


def test_spot_purchase_debits_cash_and_all_four_legs_are_charged():
    hours = np.arange(40)
    spot = np.where(hours >= 16, 104.0, 100.0)  # 入场 100、出场 104
    basis = np.where(hours >= 16, 103.0 / 104.0 - 1.0, 0.01)  # 永续入场 101（+1%）、出场 103（基差收敛）
    bars = make_bars(40, spot=spot, basis=basis, ann3=np.where(hours < 12, 0.30, -0.10))
    result = run(bars, rules=cb.CarryRules(min_hold_hours=1))
    trade = result.trades.row(0, named=True)
    assert trade["entry_time"] == T0 + ENTRY_HOUR * HOUR and trade["exit_time"] == T0 + 16 * HOUR
    assert trade["exit_reason"] == cb.EXIT_SIGNAL
    assert trade["entry_spot_price"] == pytest.approx(100.0) and trade["entry_perp_price"] == pytest.approx(101.0)
    assert trade["exit_spot_price"] == pytest.approx(104.0) and trade["exit_perp_price"] == pytest.approx(103.0)
    assert trade["qty_spot"] == pytest.approx(QTY, rel=1e-15) and trade["notional"] == pytest.approx(NOTIONAL)
    assert trade["fee_spot_open"] == pytest.approx(NOTIONAL * 0.001, rel=1e-15)  # 现货 = 1.25 × 永续
    assert trade["fee_perp_open"] == pytest.approx(QTY * 101.0 * FEE, rel=1e-15)
    assert trade["fee_spot_close"] == pytest.approx(QTY * 104.0 * 0.001, rel=1e-15)
    assert trade["fee_perp_close"] == pytest.approx(QTY * 103.0 * FEE, rel=1e-15)
    assert trade["spot_pnl"] == pytest.approx(QTY * 4.0, rel=1e-15)
    assert trade["perp_pnl"] == pytest.approx(QTY * (101.0 - 103.0), rel=1e-15)
    fees = NOTIONAL * 0.001 + QTY * 101.0 * FEE + QTY * 104.0 * 0.001 + QTY * 103.0 * FEE
    net = QTY * 4.0 + QTY * (101.0 - 103.0) - fees
    assert net == pytest.approx(0.00195936, rel=1e-12)  # 手算：0.0048 − 0.0024 − 0.00044064
    assert trade["net_pnl"] == pytest.approx(net, rel=1e-15)
    # 现金账：买币本金与开仓费实扣 → 平仓回笼 → 全程权益 = 初始 + 净损益
    after_open = 1.0 - NOTIONAL - NOTIONAL * 0.001 - QTY * 101.0 * FEE
    assert row(result, ENTRY_HOUR)["usdt_cash"] == pytest.approx(after_open, rel=1e-15)
    assert row(result, 15)["usdt_cash"] == pytest.approx(after_open, rel=1e-15)  # 现货持仓不进现金列
    assert row(result, 16)["usdt_cash"] == pytest.approx(1.0 + net, rel=1e-15)
    assert result.equity[-1] == pytest.approx(1.0 + net, rel=1e-15)
    assert row(result, 16)["carry_realized_pnl"] == pytest.approx(QTY * 4.0 + QTY * (101.0 - 103.0), rel=1e-15)


def test_funding_is_credited_to_the_short_but_not_on_the_entry_hour():
    qty_perp = NOTIONAL / 100.0  # 入场价 100、乘数 1
    result = run(make_bars(40, funding={8: 0.0001, 16: 0.0002}))
    before = row(result, 15)["usdt_cash"]
    assert row(result, ENTRY_HOUR)["carry_funding_pnl"] == 0.0  # 结算小时开盘才建仓：不计当小时
    assert row(result, 16)["carry_funding_pnl"] == pytest.approx(qty_perp * 100.0 * 0.0002, rel=1e-15)
    assert row(result, 16)["usdt_cash"] == pytest.approx(before + qty_perp * 100.0 * 0.0002, rel=1e-15)
    negative = run(make_bars(40, funding={16: -0.0003}))  # 负费率：空头付钱
    assert row(negative, 16)["carry_funding_pnl"] == pytest.approx(-qty_perp * 100.0 * 0.0003, rel=1e-15)
    assert row(negative, 16)["usdt_cash"] < row(negative, 15)["usdt_cash"]


def test_signal_exit_waits_for_the_minimum_holding_period():
    hours = np.arange(200)
    result = run(make_bars(200, ann3=np.where(hours < 20, 0.30, -0.10)))  # 第 20 小时起 3 天年化转负
    trade = result.trades.row(0, named=True)
    assert trade["entry_time"] == T0 + ENTRY_HOUR * HOUR
    assert trade["exit_time"] == T0 + 80 * HOUR  # 满 72 小时后的第一个 8H 决策点（8 + 72 = 80）
    assert trade["exit_reason"] == cb.EXIT_SIGNAL and trade["holding_hours"] == 72.0
    assert result.counts["n_exit_signal"] == 1
    assert row(result, 72)["n_pairs"] == 1 and row(result, 80)["n_pairs"] == 0


def test_emergency_basis_exit_uses_taker_rates():
    hours = np.arange(60)
    cost = cb.CarryCost(fee_perp_taker_one_way=0.0010)  # 紧急平仓：永续 0.10%、现货 0.125%
    result = run(make_bars(60, basis=np.where(hours >= 12, 0.05, 0.0)), cost=cost)
    trade = result.trades.row(0, named=True)
    assert trade["exit_time"] == T0 + 16 * HOUR and trade["exit_reason"] == cb.EXIT_BASIS  # 不受 72 小时限制
    assert trade["exit_perp_price"] == pytest.approx(105.0)
    assert trade["fee_spot_open"] == pytest.approx(NOTIONAL * 0.001, rel=1e-15)  # 开仓仍是常规费率
    assert trade["fee_spot_close"] == pytest.approx(QTY * 100.0 * 0.00125, rel=1e-15)
    assert trade["fee_perp_close"] == pytest.approx(QTY * 105.0 * 0.0010, rel=1e-15)
    assert trade["holding_hours"] == 8.0


def test_stale_pair_is_closed_at_the_last_valid_close_and_blocked_for_the_month():
    result = run(make_bars(80, invalid=tuple(range(12, 37))))  # 两条腿连续 25 小时没有有效 K 线：满 24 小时的下一小时开盘仍缺线
    trade = result.trades.row(0, named=True)
    assert trade["exit_time"] == T0 + 36 * HOUR and trade["exit_reason"] == cb.EXIT_STALE
    assert trade["exit_spot_price"] == pytest.approx(100.0) and trade["exit_perp_price"] == pytest.approx(100.0)
    closing = result.fills.filter(pl.col("action") == "close")
    assert closing.height == 2 and set(closing["priced_by"].to_list()) == {"last_close"}
    assert row(result, 35)["n_pairs"] == 1 and row(result, 36)["n_pairs"] == 0
    assert result.counts["n_blocked_month"] >= 4  # 第 36 小时行情恢复，之后每个 8H 决策点信号都满足，但当月不再新开仓
    assert row(result, 79)["n_pairs"] == 0 and result.trades.height == 1


def test_position_and_spot_quota_caps():
    result = run(make_bars(12, pairs=many(7)))  # 只经历第 8 小时这一个决策点
    opened = result.fills.filter((pl.col("action") == "open") & (pl.col("leg") == "spot"))["perp_symbol"].to_list()
    assert opened == [f"P{i:02d}/USDT:USDT" for i in range(5)]  # 最多同时持有 5 个配对：按 ann_fund_7d（并列）与名次分配
    fees = 5 * NOTIONAL * (COST.spot_one_way + COST.fee_perp_one_way)
    assert row(result, ENTRY_HOUR)["spot_weight"] == pytest.approx(0.60 / (1.0 - fees), rel=1e-12)  # 5 × 12% / 扣费后的权益
    assert result.counts["n_entry_signals"] == 7 and result.counts["n_blocked_positions"] == 2
    assert result.counts["n_blocked_spot_quota"] == 0
    quota = run(make_bars(12, pairs=many(7)), rules=cb.CarryRules(max_positions=7, max_total_spot_weight=0.30))
    assert row(quota, ENTRY_HOUR)["n_pairs"] == 2 and quota.counts["n_blocked_spot_quota"] == 5  # 现货配额 30%：只开得下 2 个


def test_margin_guard_halves_every_pair_at_the_next_open():
    hours = np.arange(120)
    # 第 20 小时永续相对现货跳涨 60%：空头浮亏，期货保证金权益被压到警戒线以下（信号基差保持 0，不触发期现脱锚）
    result = run(make_bars(120, pairs=many(5), basis=np.where(hours >= 20, 0.60, 0.0), signal_basis=0.0))
    assert result.ledger.filter(pl.col("margin_guard"))["timestamp"].to_list() == [T0 + 20 * HOUR]
    assert row(result, 21)["carry_n_halvings"] == 5 and row(result, 21)["n_pairs"] == 5  # 下一小时开盘全部配对减半
    halves = result.fills.filter(pl.col("action") == "halve")
    assert halves.height == 10 and result.counts["n_halvings"] == 5
    qty_open = result.fills.filter((pl.col("action") == "open") & (pl.col("leg") == "spot")).sort("perp_symbol")["qty"].to_numpy()
    qty_half = halves.filter(pl.col("leg") == "spot").sort("perp_symbol")["qty"].to_numpy()
    np.testing.assert_allclose(qty_half, qty_open * 0.5, rtol=1e-15)
    ratio = result.ledger["margin_ratio"].to_numpy()
    assert ratio[20] < 0.30 < ratio[21]  # 减半后回到警戒线之上，不再二次减半
    assert result.trades["n_halvings"].unique().to_list() == [1]
    # 现金账：卖出一半现货回笼的现金 + 买回一半永续的已实现损益 − 四条腿的费用，全部走现金
    change = row(result, 21)["usdt_cash"] - row(result, 20)["usdt_cash"]
    assert change == pytest.approx(halves.filter(pl.col("leg") == "spot")["notional"].sum() + row(result, 21)["carry_realized_pnl"] - halves["fee"].sum(), rel=1e-12)
    assert change > 0 and row(result, 21)["spot_weight"] < row(result, 20)["spot_weight"]


@pytest.mark.slow
def test_account_identity_holds_every_hour_and_futures_equity_stays_positive(carry_world):
    ledger = carry_world.result.ledger
    assert ((ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max()) == 0.0
    assert (ledger["futures_equity"] > 0.0).all()  # 保证金率跌破 30% 就减半划转，期货保证金权益不会被击穿
    np.testing.assert_array_equal(ledger["futures_equity"].to_numpy(), (ledger["usdt_cash"] + ledger["perp_upnl"]).to_numpy())
    assert lv.account_statistics(ledger, carry_world.result.counts)["max_balance_sheet_error"] == 0.0
    held = ledger.filter(pl.col("perp_gross_notional") > 0.0)
    np.testing.assert_array_equal(held["margin_ratio"].to_numpy(), (held["futures_equity"] / held["perp_gross_notional"]).to_numpy())


# ======================================================================================
# 三、月度套利池
# ======================================================================================
def test_universe_defaults_are_the_locked_values():
    params = cu.CarryUniverseParams()
    assert (params.min_list_bars, params.adv_window_bars, params.top_n, params.missing_window_bars) == (4320, 720, 15, 168)
    assert (params.min_perp_adv_usd, params.min_spot_adv_usd, params.max_missing_ratio) == (50_000_000.0, 20_000_000.0, 0.05)
    assert (params.ratio_min, params.ratio_max) == (0.85, 1.15)
    assert "上市满 180 天" in lv.config_line(lv.load_carry_params(load_config(CONFIG), run_id="y1"))


CASES: dict[str, tuple[float, float, float, int, set[int]]] = {
    # 名称: (永续成交额/小时, 现货成交额/小时, 永续价格 ÷ 现货价格, 有效 K 线数, {缺掉的倒数第几根})
    "A": (100.0, 100.0, 1.0, 72, set()),
    "H": (80.0, 80.0, 1.0, 72, set()),
    "I": (100.0, 90.0, 1.0, 72, set()),
    "B": (100.0, 100.0, 1.2, 72, set()),  # 价格比中位数 1.2 ∉ [0.85, 1.15]：同名异币错配
    "C": (100.0, 100.0, 1.0, 47, set()),  # 上市不满 48 根
    "D": (40.0, 100.0, 1.0, 72, set()),  # 永续 ADV 不足
    "E": (100.0, 10.0, 1.0, 72, set()),  # 现货 ADV 不足
    "F": (100.0, 100.0, 1.0, 72, {1}),  # 缺线率超标（月初前 6 小时的窗口里缺 1 根 = 16.7%）
    "USDC": (100.0, 100.0, 1.0, 72, set()),  # 稳定币
}


def universe_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """月初 T0 之前 3 天的历史（72 根）：A / H / I 合格，其余各因一道门槛被剔除。"""
    stamps = [T0 - (72 - hour) * HOUR for hour in range(72)]  # 2023-12-29 00:00 ~ 2023-12-31 23:00（月初前最后一根是 T0 - 1h）
    perp_rows: list[dict] = []
    spot_rows: list[dict] = []
    for name, (perp_adv, spot_adv, ratio, n_bars, gaps) in CASES.items():
        kept = [index for index in range(72) if index >= 72 - n_bars and (72 - index) not in gaps]
        for index in kept:
            stamp = stamps[index]
            perp_rows.append({"symbol": f"{name}/USDT:USDT", "timestamp": stamp, "price": 100.0 * ratio, "quote_volume": float(perp_adv)})
            spot_rows.append({"symbol": f"{name}/USDT", "timestamp": stamp, "price": 100.0, "quote_volume": float(spot_adv)})
    schema = {"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC"), "price": pl.Float64, "quote_volume": pl.Float64}
    perp = pl.DataFrame(perp_rows, schema=schema).with_columns(pl.col("price").alias("open"), pl.col("price").alias("high"), pl.col("price").alias("low"), pl.col("price").alias("close")).drop("price")
    spot = pl.DataFrame(spot_rows, schema=schema).with_columns(pl.col("price").alias("open"), pl.col("price").alias("high"), pl.col("price").alias("low"), pl.col("price").alias("close")).drop("price").rename({"symbol": "spot_symbol"})
    pairs = pair_candidates([f"{name}/USDT:USDT" for name in CASES], [f"{name}/USDT" for name in CASES])
    return perp, spot, pairs


UNIVERSE = cu.CarryUniverseParams(
    min_list_bars=48, adv_window_bars=24, min_perp_adv_usd=1500.0, min_spot_adv_usd=1500.0, top_n=2, missing_window_bars=6
)  # 日均成交额 = 24 根 × 每小时成交额：A / B / F / USDC 为 2400，H 为 1920，I 为 min(2400, 2160)，D 为 960，E 的现货为 240


def test_universe_applies_every_gate_causally():
    perp, spot, pairs = universe_frames()
    universes = cu.monthly_universes(perp, spot, pairs, T0, T0, UNIVERSE)
    reasons = dict(zip(universes["perp_symbol"].str.replace("/USDT:USDT", ""), universes["reason"].fill_null("eligible"), strict=True))
    assert reasons == {
        "A": "eligible", "H": "eligible", "I": "eligible", "B": "price_ratio", "C": "listed_lt_min_bars", "D": "adv_perp",
        "E": "adv_spot", "F": "missing", "USDC": "stablecoin",
    }
    ranked = universes.sort("pool_rank", nulls_last=True)
    assert ranked["perp_symbol"].to_list()[:3] == ["A/USDT:USDT", "I/USDT:USDT", "H/USDT:USDT"]  # 按 min(ADV) 降序
    assert ranked["pool_rank"].to_list() == [1, 2, 3, None, None, None, None, None, None]
    assert cu.pool_members(universes, UNIVERSE.top_n) == {T0: ["A/USDT:USDT", "I/USDT:USDT"]}
    a = universes.filter(pl.col("perp_symbol") == "A/USDT:USDT").row(0, named=True)
    assert a["n_bars_cum"] == 72 and a["adv_perp_usd"] == pytest.approx(2400.0) and a["pair_adv_usd"] == pytest.approx(2400.0)
    assert a["adv_spot_usd"] == pytest.approx(2400.0) and a["pool_rank"] == 1
    assert a["missing_ratio_perp"] == 0.0 and a["missing_ratio_spot"] == 0.0 and a["ratio_median"] == pytest.approx(1.0)
    assert a["bars_in_window_perp"] == 6 and a["n_matched"] == 6  # 只数月初之前 6 根可观测的 K 线
    i = universes.filter(pl.col("perp_symbol") == "I/USDT:USDT").row(0, named=True)
    assert i["pair_adv_usd"] == pytest.approx(2160.0) and i["spot_symbol"] == "I/USDT" and i["multiplier"] == 1 and i["pool_rank"] == 2
    f = universes.filter(pl.col("perp_symbol") == "F/USDT:USDT").row(0, named=True)
    assert f["bars_in_window_perp"] == 5 and f["missing_ratio_perp"] == pytest.approx(1.0 / 6.0)
    c = universes.filter(pl.col("perp_symbol") == "C/USDT:USDT").row(0, named=True)
    assert c["n_bars_cum"] == 47
    # 只有月初之后的数据变了，这个截面必须逐位不变（追加一行月初的垃圾数据、并放大之后的成交额）
    extra = pl.DataFrame({"symbol": ["A/USDT:USDT"], "timestamp": [T0], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "quote_volume": [1e9]}, schema=perp.schema)
    later = pl.concat([perp, extra]).sort(["symbol", "timestamp"])
    later_spot = pl.concat([spot, pl.DataFrame({"spot_symbol": ["A/USDT"], "timestamp": [T0], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "quote_volume": [1e9]}, schema=spot.schema)]).sort(["spot_symbol", "timestamp"])
    assert cu.monthly_universes(later, later_spot, pairs, T0, T0, UNIVERSE).equals(universes)


def test_month_starts_cover_the_window():
    assert cu.month_starts(T0, T0) == [T0]
    assert cu.month_starts(dt.datetime(2024, 1, 15, tzinfo=UTC), dt.datetime(2024, 3, 2, tzinfo=UTC)) == [
        dt.datetime(2024, 1, 1, tzinfo=UTC), dt.datetime(2024, 2, 1, tzinfo=UTC), dt.datetime(2024, 3, 1, tzinfo=UTC)
    ]
    assert cu.month_starts(dt.datetime(2024, 1, 15, tzinfo=UTC), dt.datetime(2024, 1, 20, tzinfo=UTC)) == [dt.datetime(2024, 1, 1, tzinfo=UTC)]
    assert cu.month_starts(T0, T0 - HOUR) == []


# ======================================================================================
# 四、零前视
# ======================================================================================
PRICE_COLS = ["open", "high", "low", "close"]
VOLUME_COLS = ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]


def tamper(frame: pl.DataFrame, cutoff: dt.datetime, seed: int, *, funding: bool) -> tuple[pl.DataFrame, np.ndarray]:
    """随机篡改 ``timestamp >= cutoff`` 的全部行情（价格、成交额、主动买入额、资金费率）。返回新表与被篡改行的掩码。"""
    rng = np.random.default_rng(seed)
    future = (frame["timestamp"] >= cutoff).to_numpy()
    columns: list[pl.Expr] = []
    for name in PRICE_COLS + VOLUME_COLS:
        shock = np.ones(frame.height)
        shock[future] = np.exp(rng.normal(0.0, 0.5, size=int(future.sum())))
        columns.append((pl.col(name) * shock).alias(name))
    if funding:
        rates = frame["funding_rate"].to_numpy().copy()
        rates[future] = rng.uniform(-0.005, 0.005, size=int(future.sum()))
        columns.append(pl.Series("funding_rate", rates, dtype=frame["funding_rate"].dtype))
    return frame.with_columns(columns), future


@pytest.fixture(scope="module")
def carry_world() -> SimpleNamespace:
    """合成行情上的完整链路：月度套利池 → 配对行情 → 单支柱账本。"""
    params = lv.load_carry_params(load_config(CONFIG), run_id="unit_carry")
    perp, spot = make_synthetic_markets(n_symbols=40, n_hours=SMOKE_HOURS, seed=7)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    params = replace(params, panel_start=first, panel_end=last, oos_start=first + dt.timedelta(days=200), oos_end=last)
    inputs = lv.prepare_carry_inputs(perp, spot, params)
    result = cb.run_carry_backtest(inputs.bars, inputs.pools, params.rules, params.account, params.cost.at(FEE))
    return SimpleNamespace(perp=perp, spot=spot, params=params, inputs=inputs, result=result, oos_start=params.oos_start)


@pytest.mark.parametrize("cutoff_day, seed", [(40, 0), (70, 1), (100, 2)])
@pytest.mark.slow
def test_zero_lookahead_at_three_cutoffs(carry_world, cutoff_day: int, seed: int):
    cutoff = carry_world.oos_start + dt.timedelta(days=cutoff_day, hours=13)  # 不落在 8H 决策点或月初上
    perp, perp_future = tamper(carry_world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改
    spot, spot_future = tamper(carry_world.spot, cutoff + HOUR, seed + 100, funding=False)
    assert perp_future.any() and spot_future.any() and (~perp_future).sum() > 0
    inputs = lv.prepare_carry_inputs(perp, spot, carry_world.params)
    result = cb.run_carry_backtest(inputs.bars, inputs.pools, carry_world.params.rules, carry_world.params.account, carry_world.params.cost.at(FEE))
    first = int((cutoff + HOUR - carry_world.oos_start) / HOUR)  # 第一根被篡改的 K 线在网格上的下标
    # 1) 套利池：cutoff 所在月及之前的月初截面不变
    stamp = pl.col("month_start")
    assert inputs.universes.filter(stamp <= cutoff).equals(carry_world.inputs.universes.filter(stamp <= cutoff))
    # 2) 配对行情与信号：第一根被篡改的 K 线之前逐元素相同（含 NaN 的位置）
    for name in ("perp_open", "perp_close", "spot_open", "spot_close", "funding", "ann_fund_7d", "ann_fund_3d", "basis"):
        np.testing.assert_array_equal(
            getattr(inputs.bars, name)[:, :first], getattr(carry_world.inputs.bars, name)[:, :first], err_msg=name
        )
    assert not np.array_equal(inputs.bars.spot_close[:, first:], carry_world.inputs.bars.spot_close[:, first:])  # 篡改确实改变了之后的数据
    # 3) 账本：cutoff 及之前每个小时逐元素不变（误差为 0）
    kept = pl.col("timestamp") <= cutoff
    assert result.ledger.filter(kept).height == first
    assert_identical(result.ledger.filter(kept), carry_world.result.ledger.filter(kept))
    # 4) 配对记录：在第一根被篡改的 K 线之前已了结的整条记录不变
    assert carry_world.result.trades.filter(pl.col("exit_time") < cutoff + HOUR).height >= 3
    done = pl.col("exit_time") < cutoff + HOUR
    assert_identical(
        result.trades.filter(done).sort(["perp_symbol", "entry_time"]), carry_world.result.trades.filter(done).sort(["perp_symbol", "entry_time"])
    )


# ======================================================================================
# 五、指标口径、配置与编排
# ======================================================================================
@pytest.mark.slow
def test_metrics_match_the_branch_one_definitions(carry_world):
    timestamps, equity, btc_ret = carry_world.result.timestamps, carry_world.result.equity, carry_world.inputs.btc_ret
    for hourly in (None, equity):
        mine = cm.performance(*cm.daily_equity(timestamps, equity), initial_equity=1.0, hourly_equity=hourly, btc_ret=btc_ret)
        theirs = cta.performance(*cta.daily_equity(timestamps, equity), initial_equity=1.0, hourly_equity=hourly, btc_ret=btc_ret)
        assert mine == theirs
    start, end = carry_world.oos_start, carry_world.params.oos_end
    assert cm.btc_daily_returns(carry_world.perp, "BTC/USDT:USDT", start, end).equals(cta.btc_daily_returns(carry_world.perp, "BTC/USDT:USDT", start, end))
    dates, daily = cm.daily_equity(timestamps, equity)
    assert cm.yearly_multiples(dates, daily, initial_equity=1.0) == cp.yearly_multiples(dates, daily, initial_equity=1.0)
    assert cm.evaluate(timestamps, equity, None)["n_days"] == daily.size
    assert set(cm.evaluate(timestamps, equity, None)) == set(cm.PERFORMANCE_KEYS)


def test_locked_config_has_the_spec_constants_and_no_macro():
    cfg = load_config(CONFIG)
    assert "macro" not in cfg and "macro" not in cfg["rules"] and "macro" not in cfg["universe"]
    text = (REPO_ROOT / CONFIG).read_text(encoding="utf-8")
    assert "E:\\" not in text and "http" not in text and "api_key" not in text.lower()
    params = lv.load_carry_params(cfg, run_id="y1")
    assert params.rules == cb.CarryRules(pair_spot_weight=0.12, max_total_spot_weight=0.60)
    assert params.account == cb.AccountParams(initial_equity=1.0, max_futures_leverage=2.2, margin_ratio_floor=0.30)
    assert params.universe == cu.CarryUniverseParams() and params.signals == cs.SignalParams()
    assert params.cost.stress_levels == (0.0005, 0.0008, 0.0010, 0.0015) and params.cost.spot_fee_multiple == 1.25
    assert params.cost.maker == lv.MakerTier() and params.cost.maker_cost.spot_one_way == pytest.approx(0.00075)
    assert params.cost.maker_cost.fee_perp_one_way == pytest.approx(0.0003)
    assert params.cost.maker_cost.spot_taker_one_way == pytest.approx(0.0010) and params.cost.maker_cost.perp_taker_one_way == pytest.approx(0.0008)
    assert params.cost.at(0.0015).spot_one_way == pytest.approx(0.001875) and params.cost.all_levels == (0.0005, 0.0008, 0.001, 0.0015)
    assert params.oos_start == dt.datetime(2023, 12, 1, tzinfo=UTC) and params.oos_end == dt.datetime(2026, 11, 30, 23, tzinfo=UTC)
    assert params.audit_concentration and params.n_months == 36
    for path in sorted((REPO_ROOT / "configs" / "carry").glob("*.yaml")):
        assert "macro" not in load_config(path), path


def test_params_are_validated():
    with pytest.raises(ValueError, match="pair_spot_weight"):
        cb.CarryRules(pair_spot_weight=0.70)
    with pytest.raises(ValueError, match="margin_ratio_floor"):
        cb.AccountParams(margin_ratio_floor=1.0)
    with pytest.raises(ValueError, match="费率"):
        cb.CarryCost(fee_spot_one_way=-0.1)
    with pytest.raises(ValueError, match="eval_hours"):
        cb.CarryRules(eval_hours=7)
    with pytest.raises(ValueError, match="short_window"):
        cs.SignalParams(long_window=24, short_window=48)
    with pytest.raises(ValueError, match="ratio_min"):
        cu.CarryUniverseParams(ratio_min=1.2, ratio_max=1.15)
    cfg = load_config(CONFIG)
    cfg["rules"]["unknown"] = 1
    with pytest.raises(ValueError, match="不认识"):
        lv.load_carry_params(cfg)
    with pytest.raises(ValueError, match="不认识"):
        lv.load_carry_params({**load_config(CONFIG), "macro": {"file": "x.parquet"}})  # 配置里不允许出现 macro 段


@pytest.mark.slow
def test_pipeline_smoke_writes_outputs_and_maker_tier(tmp_path):
    cfg = load_config(CONFIG)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    summary = lv.run_phase5_carry(cfg, smoke=True, run_id="unit_smoke", console=lv.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == "unit_smoke"
    assert [row["tag"] for row in summary["stress"]] == ["stress"] * 4
    assert [row["cost_one_way"] for row in summary["stress"]] == [0.0005, 0.0008, 0.001, 0.0015]
    assert summary["maker_stress"]["tag"] == "maker" and summary["maker_stress"]["cost_one_way"] == pytest.approx(0.0003)
    assert summary["maker_stress"]["fee_spot_one_way"] == pytest.approx(0.00075) and summary["maker_stress"]["n_trades"] > 0
    assert summary["concentration"]["n_trades"] == summary["trades"]["n_trades"]
    assert summary["account"]["max_balance_sheet_error"] == 0.0
    out_dir = tmp_path / "outputs" / "unit_smoke"
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(
        [*lv.REPORT_FILES, "hourly_ledger.csv", "daily_nav.csv", "trades.csv", "fills.csv", "monthly_pools.csv"]
    )
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Maker 专项档" in text and "利润集中度审计" in text and "合成行情" in text
    assert_tables_well_formed(text)


@pytest.mark.slow
def test_cli_smoke_test(tmp_path, capsys):
    assert carry_cli(["--smoke-test", "--no-save", "--config", CONFIG]) == 0
    assert "冒烟模式" in capsys.readouterr().out


def pair_trades(rows: list[tuple]) -> pl.DataFrame:
    """``(配对, 入场偏移小时, 离场偏移小时, 基差损益, 资金费, 是否未平仓, 减半次数)`` → 逐配对记录表（其余列取定值）。"""
    spot_open, perp_open = 0.00012, 0.000096
    spot_close = [0.0 if r[5] else 0.00012 for r in rows]
    perp_close = [0.0 if r[5] else 0.000096 for r in rows]
    net = [r[3] + r[4] - (spot_open + perp_open + sc + pc) for r, sc, pc in zip(rows, spot_close, perp_close, strict=True)]
    n = len(rows)
    return pl.DataFrame(
        {
            "perp_symbol": [r[0] for r in rows], "spot_symbol": [r[0].split(":")[0] for r in rows], "multiplier": [1] * n,
            "signal_time": [T0] * n, "entry_time": [T0 + r[1] * HOUR for r in rows], "entry_spot_price": [100.0] * n,
            "entry_perp_price": [100.0] * n, "exit_time": [T0 + r[2] * HOUR for r in rows], "exit_spot_price": [100.0] * n,
            "exit_perp_price": [100.0] * n, "qty_spot": [0.001] * n, "notional": [0.12] * n, "perp_notional": [0.12] * n,
            "weight": [0.12] * n, "equity_at_entry": [1.0] * n, "adv_rank": [1] * n, "entry_ann_fund_7d": [0.3] * n,
            "holding_hours": [float(r[2] - r[1]) for r in rows], "exit_reason": [cb.EXIT_SIGNAL if not r[5] else cb.EXIT_OPEN for r in rows],
            "n_halvings": [r[6] for r in rows], "is_open": [r[5] for r in rows], "spot_pnl": [r[3] / 2 for r in rows],
            "perp_pnl": [r[3] / 2 for r in rows], "funding_pnl": [r[4] for r in rows], "fee_spot_open": [spot_open] * n,
            "fee_spot_close": spot_close, "fee_perp_open": [perp_open] * n, "fee_perp_close": perp_close, "net_pnl": net,
        },
        schema=cb.PAIR_TRADE_SCHEMA,
    )


def test_detail_functions_and_yaml_snapshot():
    fees = 0.00012 + 0.00012 + 0.000096 + 0.000096  # 一进一出四条腿
    trades = pair_trades([("A/USDT:USDT", 8, 100, 0.012, 0.006, False, 0), ("B/USDT:USDT", 8, 100, -0.002, 0.002, False, 1), ("A/USDT:USDT", 200, 400, 0.004, 0.001, True, 0)])
    pnl = lv.pnl_breakdown(trades)
    assert pnl["sum_net_pnl"] == pytest.approx((0.012 + 0.006 - fees) + (-0.002 + 0.002 - fees), rel=1e-15)  # 已平仓两段
    assert pnl["sum_fees_spot"] == pytest.approx(0.00048) and pnl["sum_fees_perp"] == pytest.approx(0.000384)
    assert pnl["sum_funding_pnl"] == pytest.approx(0.008) and pnl["sum_basis_pnl"] == pytest.approx(0.010)
    assert pnl["open_net_pnl_end"] == pytest.approx(0.005 - 0.000216, rel=1e-15) and pnl["sum_fees_all"] == pytest.approx(0.000864 + 0.000216)
    assert pnl["sum_net_pnl_all"] == pytest.approx(pnl["sum_net_pnl"] + pnl["open_net_pnl_end"], rel=1e-15)
    stats = lv.carry_statistics(trades, pl.DataFrame(schema=cb.ACCOUNT_LEDGER_SCHEMA), n_months=4, initial_equity=1.0)
    assert stats["n_trades"] == 2 and stats["n_open_end"] == 1 and stats["win_rate"] == 0.5
    assert stats["n_halvings"] == 1 and stats["avg_holding_hours"] == 92.0 and np.isnan(stats["one_way_traded_multiple"])
    listing = pl.DataFrame({"perp_symbol": ["A/USDT:USDT", "B/USDT:USDT"], "first_ts": [T0 - 4320 * HOUR, T0 - 240 * HOUR]})
    audit = lv.concentration_audit(trades, "perp_symbol", listing=listing)
    a_net, total = 0.012 + 0.006 - fees, (0.012 + 0.006 - fees) + (-0.002 + 0.002 - fees)
    assert audit["top_symbol"]["symbol"] == "A/USDT:USDT" and audit["top_symbol"]["share_of_net"] == pytest.approx(a_net / total, rel=1e-15)
    assert audit["top_symbol"]["share_of_gross_profit"] == pytest.approx(1.0, rel=1e-15)
    # 开仓在第 8 小时：距上市 10 + 8/24 天与 180 + 8/24 天，最小 10⅓、中位 95⅓
    assert audit["min_listing_days_at_entry"] == pytest.approx(10.0 + 8.0 / 24.0)
    assert audit["median_listing_days_at_entry"] == pytest.approx(95.0 + 8.0 / 24.0)
    assert audit["top_trade"]["perp_symbol"] == "A/USDT:USDT" and audit["top_trade"]["net_pnl"] == pytest.approx(a_net, rel=1e-15)
    assert audit["n_symbols"] == 2 and audit["n_trades"] == 2 and audit["top_trades"][1]["perp_symbol"] == "B/USDT:USDT"
    assert lv.concentration_audit(trades.filter(pl.lit(False)), "perp_symbol")["top_symbol"] is None
    assert lv.symbol_contributions(trades)[0]["perp_symbol"] == "A/USDT:USDT"
    assert lv.universe_reasons(pl.DataFrame({"reason": ["adv_perp", "adv_perp", None, "missing"]})) == {"adv_perp": 2, "missing": 1}
    assert "perp_one_way: 0.0003" in yaml.safe_dump(yamlable(asdict(lv.MakerTier())), allow_unicode=True)
    assert yamlable({"a": {3, 1}, "b": float("nan")}) == {"a": [1, 3], "b": None}


def test_spot_health_summary_is_committed_and_small():
    folder = REPO_ROOT / "reports" / "health" / "spot_health"
    assert sorted(path.name for path in folder.iterdir()) == ["spot_health.json", "spot_health.md"]
    assert all(path.stat().st_size < 1_000_000 for path in folder.iterdir())
    health = json.loads((folder / "spot_health.json").read_text(encoding="utf-8"))
    assert {"n_rows", "n_symbols", "missing_rate", "multiplier_pairs", "n_candidate_perps"} <= set(health)
    assert health["n_symbols"] > 0 and health["n_candidate_perps"] >= health["n_symbols"]  # 个别候选在归档桶里没有窗口内的数据
    assert Path("configs/spot.yaml").exists() and load_config("configs/spot.yaml")["data"]["raw_root"] == "data/kline_spot"


# ======================================================================================
# 六、真实数据才暴露的三类问题（回归）
# ======================================================================================
def raw_legs(n_hours: int, *, perp_valid_hours, spot_rows: dict[int, float]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """原始面板行：永续价格恒为 100，只有 ``perp_valid_hours`` 里成交额为正（其余是零成交的停牌 K 线）；
    现货 ``小时 -> 收盘价``（整根 K 线平盘，缺省每小时都有，不在字典里的小时整根缺失）。"""
    stamps = [T0 + dt.timedelta(hours=h) for h in range(n_hours)]
    perp = pl.DataFrame({
        "symbol": [PERP] * n_hours, "timestamp": stamps, "open": [100.0] * n_hours, "high": [100.0] * n_hours,
        "low": [100.0] * n_hours, "close": [100.0] * n_hours,
        "funding_rate": [0.0005 if h < 8 else 0.0 for h in range(n_hours)],
        "quote_volume": [1e6 if h in perp_valid_hours else 0.0 for h in range(n_hours)],
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    hours = sorted(spot_rows)
    spot = pl.DataFrame({
        "spot_symbol": [SPOT] * len(hours), "timestamp": [stamps[h] for h in hours],
        "open": [spot_rows[h] for h in hours], "high": [spot_rows[h] for h in hours],
        "low": [spot_rows[h] for h in hours], "close": [spot_rows[h] for h in hours], "quote_volume": [1e6] * len(hours),
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    return perp, spot


def one_pair(multiplier: int = 1) -> pl.DataFrame:
    return pl.DataFrame({"perp_symbol": [PERP], "spot_symbol": [SPOT], "multiplier": [multiplier]}, schema=PAIR_SCHEMA)


def test_spot_reader_and_universe_align_microsecond_and_millisecond_timestamps(tmp_path):
    """DuckDB 读出的现货时间戳是微秒精度、永续面板是毫秒：读取后必须统一成 Schema 的毫秒，币池 join 才不会报类型不一致。"""
    part = tmp_path / "2024" / "01"
    part.mkdir(parents=True)
    stamps = [T0 + dt.timedelta(hours=h) for h in (8, 16)]
    micro = cast_to_spot_schema(pl.DataFrame({
        "timestamp": pl.Series("timestamp", stamps, dtype=pl.Datetime("us", "UTC")), "spot_symbol": [SPOT, SPOT],
        "open": [100.0, 101.0], "high": [100.0, 101.0], "low": [100.0, 101.0], "close": [100.0, 101.0], "quote_volume": [1e6, 1e6],
    }))
    assert micro.schema["timestamp"] == SPOT_SCHEMA["timestamp"] == pl.Datetime("ms", "UTC")
    micro.with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC"))).write_parquet(part / PARTITION_FILE)  # 落盘的是微秒
    out = read_spot_panel(tmp_path, columns=["timestamp", "spot_symbol", "close"])
    assert out.columns == ["timestamp", "spot_symbol", "close"] and out.height == 2  # 只投影请求的列
    assert out.schema["timestamp"] == pl.Datetime("ms", "UTC") and out["timestamp"].to_list() == stamps
    assert out["close"].to_list() == [100.0, 101.0] and read_spot_panel(tmp_path).columns == list(SPOT_COLUMNS)
    perp, spot, pairs = universe_frames()
    reference = cu.monthly_universes(perp, spot, pairs, T0, T0, UNIVERSE)
    micro_perp = perp.with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    micro_spot = spot.with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
    assert cu.monthly_universes(perp, micro_spot, pairs, T0, T0, UNIVERSE).equals(reference)  # 任意一边是微秒
    assert cu.monthly_universes(micro_perp, spot, pairs, T0, T0, UNIVERSE).equals(reference)
    assert cu.monthly_universes(micro_perp, micro_spot, pairs, T0, T0, UNIVERSE).equals(reference)


def test_pair_bars_keep_each_leg_on_its_own_valid_bars():
    """现货两列直接取自现货面板：永续停牌 / 缺线的小时里现货仍然有效，反过来也一样；基差只在两条腿同一小时都有效时有值。"""
    perp, spot = raw_legs(6, perp_valid_hours=(0, 1, 3, 4, 5), spot_rows={h: 10.0 for h in (0, 1, 2, 3, 5)})
    bars = cs.build_pair_bars(perp, spot, one_pair(multiplier=10), T0, T0 + 5 * HOUR)  # 永续第 2 小时停牌、现货第 4 小时缺线
    assert bars.perp_valid.tolist() == [[True, True, False, True, True, True]]
    assert bars.spot_valid.tolist() == [[True, True, True, True, False, True]]
    assert np.isnan(bars.perp_close[0, 2]) and bars.perp_open[0, [0, 1, 3, 4, 5]].tolist() == [100.0] * 5
    assert np.isnan(bars.spot_close[0, 4]) and bars.spot_open[0, [0, 1, 2, 3, 5]].tolist() == [10.0] * 5
    assert bars.spot_close[0, 2] == 10.0 and bars.perp_close[0, 4] == 100.0  # 各自有效的那一小时并没有缺线
    basis = bars.basis[0]
    assert [bool(np.isnan(value)) for value in basis] == [False, False, True, False, True, False] and (basis[[0, 1, 3, 5]] == 0.0).all()
    assert bars.perp_valid is bars.perp_valid and bars.spot_valid is bars.spot_valid  # 有效 K 线掩码只算一次（回放里被反复读取）


def test_dead_perp_leg_closes_at_its_last_price_while_the_live_spot_leg_fills_at_the_real_open():
    """永续从第 9 小时起停牌（零成交）而现货照常交易：现货腿按真实价格盯市，缺线强平时只有永续腿按最后有效价成交。"""
    prices = {h: 100.0 for h in range(20)}
    prices.update({h: 110.0 for h in range(20, 33)})
    prices.update({h: 130.0 for h in range(33, 40)})
    perp, spot = raw_legs(40, perp_valid_hours=range(9), spot_rows=prices)
    bars = cs.build_pair_bars(perp, spot, one_pair(), T0, T0 + 39 * HOUR)
    assert bars.perp_valid[0].tolist() == [True] * 9 + [False] * 31 and all(bars.spot_valid[0].tolist())
    result = run(bars)
    assert result.fills.filter(pl.col("action") == "open")["time"].unique().to_list() == [T0 + 8 * HOUR]
    assert row(result, 20)["spot_mv"] == pytest.approx(NOTIONAL * 1.1, rel=1e-15)  # 现货涨到 110：按真实收盘价盯市
    closing = result.fills.filter(pl.col("action") == "close")
    assert closing.height == 2 and closing["time"].unique().to_list() == [T0 + 33 * HOUR]  # 停牌满 24 小时后强平
    assert set(closing["reason"]) == {cb.EXIT_STALE} and set(closing["priced_by"]) == {"last_close", "open"}
    assert closing.filter(pl.col("leg") == "perp")["price"].to_list() == [100.0]  # 停牌的永续腿：最后有效收盘价
    assert closing.filter(pl.col("leg") == "spot")["price"].to_list() == [130.0]  # 仍在交易的现货腿：第 33 小时真实开盘价
    trade = result.trades.row(0, named=True)
    assert trade["exit_reason"] == cb.EXIT_STALE and trade["spot_pnl"] == pytest.approx(NOTIONAL / 100.0 * 30.0, rel=1e-15)
    assert trade["perp_pnl"] == 0.0 and result.counts["n_exit_stale"] == 1 and row(result, 33)["n_pairs"] == 0
