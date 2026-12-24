"""阶段八 P0 深度体检与 P1 微观结构实验的单元测试（docs/PHASE8_AUDIT_AND_MICRO_SPEC.md、docs/TASK_BRIEF_PHASE8.md 第 1.C 节）。

覆盖：
1. **P0-01**：结算小时资金费的双顺序重算逐笔手算（开盘 / 平仓落在结算小时、未平仓、成交当小时被止损），逐小时差额与权益叠加的手算；
   按顺序 A 重算的结果与 OI / CTA 两个真实引擎账本里的逐笔 ``funding_pnl`` 逐笔吻合（重算口径的地基）；
2. **P0-02**：相邻入场 ≤ 24 小时的单链事件聚类手算（含恰好 24 小时与乱序输入）、事件表与 Top 事件占比、屏蔽窗的手算；
   屏蔽后在真实 OI 引擎上重放，被屏蔽时段内没有任何开仓、其余时段的交易照旧；
3. **P0-04**：小时级最大回撤的峰 / 谷 / 恢复时刻与天数、最差单小时、最差滚动 24 小时的手算，回撤期各支柱损益恒等式；
4. **#06**：现货 4H ``spot_delta_ratio`` 的因果聚合手算、同名 / ``1000*`` / ``1000000*`` 乘数匹配与月初价格比校验、信号表追加列的对齐；
   开关默认关闭时解析结果、输入与账本与 C1 逐位相同；
5. **#08**：``btc_eth_breadth`` 只在同步出清 ≥ 2 个时触发且只买择时名单的手算、``require_spot_absorb`` 的四种取值；开关默认关闭时与 O2 逐位相同；
6. **零前视**：S1 / M1 / M2 各三个截断点，篡改之后的永续 / 现货 / metrics / 资金费率，cutoff 及之前的币池、信号（含现货列）、行情、账本与
   已了结的记录逐元素不变（误差为 0）；
7. 预登记裁决的边界、配置差异锁定、冒烟与命令行、P0 体检冒烟、横向对比、AST 四分支隔离、已入库汇总逐字节回归。
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from scripts.compare_phase8 import main as compare_cli
from scripts.run_phase4_cta import main as cta_cli
from scripts.run_phase5_portfolio import main as port_cli
from scripts.run_phase6_oirev import main as oirev_cli
from scripts.run_phase6_tri_pillar import main as tri_cli
from scripts.run_phase8_p0_audit import main as audit_cli
from src.carry import metrics as cm
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.cta import signals as csig
from src.cta import universe as cu
from src.data.synthetic import make_synthetic_panel
from src.oi_rev import backtester as ob
from src.oi_rev import metrics_data as md
from src.oi_rev import pipeline as ov
from src.oi_rev import report as orr
from src.oi_rev import signals as osig
from src.oi_rev import universe as ou
from src.portfolio import audit_p0 as p0
from src.portfolio import compare_p8 as c8
from src.portfolio import pipeline as pp
from src.portfolio import tri_pipeline as tq
from test_phase4_cta import POOL, bar, breakdown, breakout, month, universe_panel
from test_phase4_cta import flat as cta_flat
from test_phase4_cta import panel_from
from test_phase4_cta import run as cta_run_frame
from test_phase4_cta import signal_frame
from test_phase4_cta import single as cta_single
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import HOUR, PERP, T0, assert_identical, assert_tables_well_formed, tamper
from test_phase6_oi import LONG_SIGNAL
from test_phase6_oi import SHORT_SIGNAL
from test_phase6_oi import flat, run as oi_run, sig as oi_sig, signals as oi_signals
from test_phase6_oi import tamper_metrics
from test_phase6_tri_pillar import BRANCH_RULES
from landed_paths import needs_dev_window_reports
from landed_paths import normalize_text

UTC = dt.timezone.utc
TS = pl.Datetime("ms", "UTC")
SYM, OTHER = "AAA/USDT:USDT", "BBB/USDT:USDT"
CTA_SYM = "AAA/USDT:USDT"  # test_phase4_cta.single 里的合约名
BTC, ETH = "BTC/USDT:USDT", "ETH/USDT:USDT"
FEE = 0.0008
OI = "oi_rev"
C1_CONFIG = "configs/cta/p5_cta_c1_mature_r2.yaml"
O2_CONFIG = "configs/oi_rev/p6_oirev_o2_long_only.yaml"
P1_CONFIG = "configs/portfolio/p5_port_p1_carry_c1.yaml"
T2_CONFIG = "configs/portfolio/p6_port_t2_tri_pillar_o2.yaml"
S0_CONFIG = "configs/cta/p8_cta_s0_spot_matched.yaml"
S1_CONFIG = "configs/cta/p8_cta_s1_spot_confirm.yaml"
M1_CONFIG = "configs/oi_rev/p8_oirev_m1_btc_eth_timing.yaml"
M2_CONFIG = "configs/oi_rev/p8_oirev_m2_spot_absorb.yaml"
P109_CONFIG = "configs/portfolio/p8_ctrl_p1_cta09.yaml"
T2PS_CONFIG = "configs/portfolio/p8_ctrl_t2_pillar_svol.yaml"
P8_CONFIGS = (S0_CONFIG, S1_CONFIG, M1_CONFIG, M2_CONFIG, P109_CONFIG, T2PS_CONFIG)
SUMMARY_FILES = ("summary.md", "summary.json", "config_snapshot.yaml")


def at(hours: int, start: dt.datetime = T0) -> dt.datetime:
    return start + dt.timedelta(hours=hours)


def load(config: str, run_id: str = "x") -> Any:
    """按配置所在目录挑解析器（与各实验脚本同一套）。"""
    loader = {"cta/": cp.load_cta_params, "oi_rev/": ov.load_oi_params, "portfolio/": tq.load_tri_params}
    folder = next(key for key in loader if f"/{key}" in config)
    if config == P1_CONFIG or config == P109_CONFIG:
        return pp.load_portfolio_params(load_config(config), run_id=run_id)
    return loader[folder](load_config(config), run_id=run_id)


def redirected(config: str, tmp_path) -> dict[str, Any]:
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    return cfg


def config_differences(before: str, after: str) -> dict[str, tuple[Any, Any]]:
    """两份 YAML 的逐键差异（只列取值不同的键）。"""
    left, right = p0._flatten(load_config(before)), p0._flatten(load_config(after))
    return {key: (left.get(key), right.get(key)) for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)}


# ======================================================================================
# 一、P0-01：结算小时资金费的双顺序重算
# ======================================================================================
# (小时, open, close, mark_close, funding)：结算小时每 8 小时一个，另给出结算小时前一小时末的标记价
P0_PRICES = [
    (7, 99.5, 99.2, 99.0, 0.0), (8, 101.0, 100.0, 100.5, 0.001), (9, 100.0, 100.5, 100.6, 0.0),
    (15, 110.0, 109.5, 109.0, 0.0), (16, 111.0, 110.0, 110.5, -0.0005), (17, 110.0, 110.4, 110.5, 0.0),
    (19, 120.0, 119.5, 119.0, 0.0), (20, 121.0, 120.0, 120.5, 0.0002),
    (23, 130.0, 129.5, 129.0, 0.0), (24, 131.0, 130.0, 130.5, 0.001),
    (31, 140.0, 139.5, 139.0, 0.0), (32, 141.0, 140.0, 140.5, 0.001),
    (39, 150.0, 149.5, 149.0, 0.0), (40, 151.0, 150.0, 150.5, -0.0005),
]


def price_frame(rows, symbol: str = PERP) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [symbol] * len(rows), "timestamp": [at(row[0]) for row in rows], "open": [row[1] for row in rows],
            "close": [row[2] for row in rows], "mark_close": [row[3] for row in rows], "funding": [row[4] for row in rows],
        },
        schema={"symbol": pl.String, "timestamp": TS, **dict.fromkeys(("open", "close", "mark_close", "funding"), pl.Float64)},
    )


def trade_frame(rows: list[tuple]) -> pl.DataFrame:
    """(side, qty, 入场小时, 离场小时, 离场原因, is_open, funding_pnl) → P0-01 用的逐笔记录。"""
    return pl.DataFrame(
        {
            "symbol": [PERP] * len(rows), "side": [row[0] for row in rows], "qty": [float(row[1]) for row in rows],
            "entry_time": [at(row[2]) for row in rows], "exit_time": [at(row[3]) for row in rows], "exit_reason": [row[4] for row in rows],
            "is_open": [row[5] for row in rows], "funding_pnl": [float(row[6]) for row in rows],
        },
        schema={"symbol": pl.String, "side": pl.String, "qty": pl.Float64, "entry_time": TS, "exit_time": TS, "exit_reason": pl.String,
                "is_open": pl.Boolean, "funding_pnl": pl.Float64},
    )


# 五笔交易：常规离场落在结算小时；开盘建仓的那个小时就是结算小时；硬止损落在结算小时；期末未平仓；成交当小时就被止损
P0_TRADES = [
    ("long", 2.0, 4, 20, cta.EXIT_DECAY, False, -0.09),
    ("short", 3.0, 8, 9, ob.EXIT_STOP, False, 0.3),
    ("short", 1.0, 21, 24, ob.EXIT_STOP, False, 0.0),  # 21 ~ 23 小时没有结算；在 24 小时盘中被止损
    ("long", 1.0, 30, 41, cta.EXIT_OPEN, True, -0.065),
    ("long", 1.0, 16, 16, ob.EXIT_STOP, False, 0.0),
]


def test_p0_01_funding_of_both_orders_matches_a_trade_by_trade_hand_computation():
    audit = p0.funding_order_audit(trade_frame(P0_TRADES), price_frame(P0_PRICES))
    detail = audit["detail"]
    # 顺序 A：结算小时收盘结算，小时末仍持仓的仓位付；第 1 笔付 8 / 16 两个结算小时，第 2 笔付建仓的 8 小时，第 3 笔在 24 小时被止损不付
    expected_a = [-2.0 * (100.0 * 0.001 + 110.0 * -0.0005), 3.0 * 100.0 * 0.001, 0.0, -(140.0 * 0.001 + 150.0 * -0.0005), 0.0]
    # 顺序 B（开盘价）：结算发生在小时开盘瞬间，当小时内被止损 / 离场的旧仓位也付，开盘才新建的仓位不付
    expected_open = [
        -2.0 * (101.0 * 0.001 + 111.0 * -0.0005 + 121.0 * 0.0002), 0.0, 131.0 * 0.001,
        -(141.0 * 0.001 + 151.0 * -0.0005), 0.0,
    ]
    # 顺序 B（上一小时末的标记价）
    expected_mark = [
        -2.0 * (99.0 * 0.001 + 109.0 * -0.0005 + 119.0 * 0.0002), 0.0, 129.0 * 0.001,
        -(139.0 * 0.001 + 149.0 * -0.0005), 0.0,
    ]
    np.testing.assert_allclose(detail["funding_a"].to_numpy(), expected_a, rtol=0, atol=1e-15)
    np.testing.assert_allclose(detail["funding_b_open"].to_numpy(), expected_open, rtol=0, atol=1e-15)
    np.testing.assert_allclose(detail["funding_b_mark"].to_numpy(), expected_mark, rtol=0, atol=1e-15)
    assert audit["reconstruction"] == {"max_abs_error": pytest.approx(0.0, abs=1e-15), "n_failed": 0}
    assert audit["sum_funding"] == {
        "a": pytest.approx(0.145, abs=1e-15), "b_open": pytest.approx(-0.0739, abs=1e-15), "b_mark": pytest.approx(-0.0721, abs=1e-15),
    }
    # 差额 = 成员差（按 A 的估值价计）+ 估值价差；两种估值价的成员差相同
    membership = -2.0 * 120.0 * 0.0002 - 0.3 + 130.0 * 0.001
    assert audit["open"]["diff_membership"] == pytest.approx(membership, abs=1e-15) == pytest.approx(audit["mark"]["diff_membership"], abs=1e-15)
    assert audit["open"]["diff_price"] == pytest.approx(-2.0 * 0.0007 + 0.001 - 0.0005, abs=1e-15)
    assert audit["mark"]["diff_price"] == pytest.approx(2.0 * 0.0007 - 0.001 + 0.0005, abs=1e-15)
    for name, expected in (("open", -0.0739), ("mark", -0.0721)):
        assert audit[name]["diff_total"] == pytest.approx(expected - 0.145, abs=1e-15)
        assert audit[name]["diff_membership"] + audit[name]["diff_price"] == pytest.approx(audit[name]["diff_total"], abs=1e-14)
    # 受影响样本：结算小时开盘 1 笔（第 2 笔），结算小时平仓 2 笔（常规离场 1、硬止损 1），涉及 3 个结算小时
    assert audit["affected"] == {
        "n_opened_in_settlement": 1, "n_closed_in_settlement": 2, "n_closed_stop": 1, "n_closed_regular": 1, "n_trades": 3, "n_hours": 3,
    }
    assert (audit["n_trades"], audit["n_trades_with_settlement"], audit["n_payments_a"], audit["n_payments_b"]) == (5, 4, 5, 6)
    flags = detail.select("opened_in_settlement", "closed_in_settlement").to_numpy().tolist()
    assert flags == [[False, True], [True, False], [False, True], [False, False], [False, False]]
    # 逐小时差额：各结算小时上 B(开盘价) − A 的合计
    expected_hourly = {8: -0.3 - 0.002, 16: 0.001, 20: -2.0 * 121.0 * 0.0002, 24: 0.131, 32: -0.001, 40: 0.0005}
    base = int(p0._hours(pl.Series([T0], dtype=TS))[0])  # audit["hours"] 是自纪元起的小时序号
    got = {hour - base: value for hour, value in zip(audit["hours"].tolist(), audit["delta_open"].tolist(), strict=True)}
    assert got.keys() == expected_hourly.keys() and sum(got.values()) == pytest.approx(-0.2189, abs=1e-14)
    for hour, value in expected_hourly.items():
        assert got[hour] == pytest.approx(value, abs=1e-15)


def test_p0_01_overlay_adds_each_hours_difference_to_the_equity_of_that_hour():
    audit = p0.funding_order_audit(trade_frame(P0_TRADES), price_frame(P0_PRICES))
    out = p0.overlay_equity(np.ones(41), T0, audit["hours"], audit["delta_open"])
    running, expected = 0.0, np.ones(41)
    base = int(p0._hours(pl.Series([T0], dtype=TS))[0])  # audit["hours"] 是自纪元起的小时序号
    for hour, value in zip(audit["hours"].tolist(), audit["delta_open"].tolist(), strict=True):
        running += value
        expected[hour - base:] += value
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-15)  # 逐小时累加的次序不同，只差浮点末位
    assert out[7] == 1.0 and out[8] == pytest.approx(0.698, abs=1e-15) and out[20] == pytest.approx(0.6506, abs=1e-15)
    assert out[24] == pytest.approx(0.7816, abs=1e-15) and out[-1] == pytest.approx(1.0 - 0.2189, abs=1e-15)
    # 差额落在行情窗口之外的不计；空差额原样返回
    np.testing.assert_array_equal(p0.overlay_equity(np.ones(5), T0, np.zeros(0), np.zeros(0)), np.ones(5))
    np.testing.assert_array_equal(p0.overlay_equity(np.ones(5), T0, audit["hours"], audit["delta_open"]), np.ones(5))


def test_p0_01_reconstruction_flags_a_mismatch_with_the_engine_ledger():
    rows = [(*row[:6], row[6] * 1.01) for row in P0_TRADES]  # 账本记录被改动 1%
    audit = p0.funding_order_audit(trade_frame(rows), price_frame(P0_PRICES))
    assert audit["reconstruction"]["n_failed"] == 3 and audit["reconstruction"]["max_abs_error"] == pytest.approx(0.3 * 0.01, abs=1e-15)


def test_p0_01_sequence_a_recomputes_every_trade_booked_by_the_real_engines():
    """按顺序 A 逐笔重算的资金费 = 两个引擎账本里的 ``funding_pnl``（含建仓当小时结算、结算小时内被止损、开盘即离场）。"""
    # CTA 引擎：第 0 小时开盘建仓且当小时结算（付），第 8 / 16 小时结算，第 20 小时开盘信号离场
    closes, rates = {0: 101.0, 8: 103.0, 16: 102.0, 20: 104.0}, {0: 0.0001, 8: 0.0002, 16: -0.0001, 20: 0.0005}
    rows = cta_flat(28)
    for hour, close in closes.items():
        rows[hour] = (100.0, max(100.0, close), min(100.0, close), close, rates[hour])
    for side, signal in ((1, breakout(0, 100.0)), (-1, breakdown(0, 100.0))):
        result = cta_single(T0, 28, rows, [signal, bar(20, 102.0, -0.1 * side)])
        prices = price_frame([(hour, values[0], values[3], values[3], values[4]) for hour, values in sorted(rows.items())], symbol=CTA_SYM)
        audit = p0.funding_order_audit(result.trades.select(p0.TRADE_COLUMNS), prices)
        assert audit["reconstruction"]["n_failed"] == 0 and audit["reconstruction"]["max_abs_error"] < 1e-15
        trade = result.trades.row(0, named=True)
        qty = trade["qty"]
        assert trade["funding_pnl"] == pytest.approx(-side * qty * (101.0 * 0.0001 + 103.0 * 0.0002 - 102.0 * 0.0001), rel=1e-15)
        # 顺序 B：建仓的 0 小时不付、开盘离场的 20 小时要付
        assert audit["detail"]["funding_b_open"].to_list() == [
            pytest.approx(-side * qty * (100.0 * 0.0002 + 100.0 * -0.0001 + 100.0 * 0.0005), rel=1e-15)
        ]
        assert audit["affected"]["n_opened_in_settlement"] == 1 and audit["affected"]["n_closed_regular"] == 1
    # CTA 引擎：第 8 小时盘中被止损——不承担当小时的结算；顺序 B 要承担
    gap = {**rows, 8: (100.0, 100.0, 94.0, 96.0, 0.0002), 20: (100.0, 100.0, 100.0, 100.0, 0.0)}
    result = cta_single(T0, 28, gap, [breakout(0, 100.0)])
    prices = price_frame([(hour, values[0], values[3], values[3], values[4]) for hour, values in sorted(gap.items())], symbol=CTA_SYM)
    audit = p0.funding_order_audit(result.trades.select(p0.TRADE_COLUMNS), prices)
    qty = result.trades.row(0, named=True)["qty"]
    assert audit["reconstruction"]["n_failed"] == 0 and audit["affected"]["n_closed_stop"] == 1
    assert audit["detail"]["funding_a"].to_list() == [pytest.approx(-qty * 101.0 * 0.0001, rel=1e-15)]
    assert audit["detail"]["funding_b_open"].to_list() == [pytest.approx(-qty * 100.0 * 0.0002, rel=1e-15)]  # 建仓的 0 小时在顺序 B 下不付
    # OI 引擎：第 4 小时建仓并结算，8 / 12 / 16 小时结算，第 20 小时盘中硬止损；第二笔在第 52 小时开盘止盈离场
    bars = flat(80)
    for hour, rate in ((4, 0.0001), (8, 0.0003), (12, -0.0002), (16, 0.0001), (20, 0.0004), (48, 0.0002), (52, 0.0005)):
        bars[hour] = (100.0, 100.0, 100.0, 100.0, rate)
    bars[20] = (100.0, 100.0, 94.0, 100.0, 0.0004)
    bars[52] = (101.5, 101.5, 101.5, 101.5, 0.0005)
    result = oi_run(80, [oi_sig(4, **LONG_SIGNAL), oi_sig(48, **LONG_SIGNAL), oi_sig(52, close=102.0, ema_20=101.0)], bars)
    prices = price_frame([(hour, values[0], values[3], values[3] * 1.001, values[4]) for hour, values in sorted(bars.items())], symbol=SYM)
    audit = p0.funding_order_audit(result.trades.select(p0.TRADE_COLUMNS), prices)
    assert result.trades.height == 2 and audit["reconstruction"]["n_failed"] == 0 and audit["reconstruction"]["max_abs_error"] < 1e-15
    first, second = (row["qty"] for row in result.trades.iter_rows(named=True))
    assert audit["detail"]["funding_a"].to_list() == [
        pytest.approx(-first * 100.0 * (0.0001 + 0.0003 - 0.0002 + 0.0001), rel=1e-15), pytest.approx(-second * 100.0 * 0.0002, rel=1e-15),
    ]
    assert audit["detail"]["funding_b_open"].to_list() == [
        pytest.approx(-first * 100.0 * (0.0003 - 0.0002 + 0.0001 + 0.0004), rel=1e-15), pytest.approx(-second * 101.5 * 0.0005, rel=1e-15),
    ]
    assert audit["affected"] == {
        "n_opened_in_settlement": 2, "n_closed_in_settlement": 2, "n_closed_stop": 1, "n_closed_regular": 1, "n_trades": 2, "n_hours": 4,
    }


def kline_frame(rows, symbol: str = PERP) -> pl.DataFrame:
    """(小时, open, high, low, close, mark_close, funding, quote_volume) → 带 K 线有效性谓词所需三列的结算行情。"""
    return pl.DataFrame(
        {
            "symbol": [symbol] * len(rows), "timestamp": [at(row[0]) for row in rows],
            **{name: [row[index] for row in rows] for index, name in enumerate(("open", "high", "low", "close", "mark_close", "funding", "quote_volume"), start=1)},
        },
        schema={"symbol": pl.String, "timestamp": TS, **dict.fromkeys(("open", "high", "low", "close", "mark_close", "funding", "quote_volume"), pl.Float64)},
    )


DEAD_ROWS = [  # 第 8 小时零成交且收盘价缺失；第 16 / 28 小时零成交的平盘柱（价格在、资金费率在）
    (0, 100.0, 101.0, 99.0, 101.0, 100.5, 0.001, 5_000_000.0), (4, 101.0, 102.0, 100.0, 102.0, 101.5, 0.0, 5_000_000.0),
    (8, 102.0, 102.0, 102.0, None, None, 0.002, 0.0), (16, 102.0, 102.0, 102.0, 102.0, 102.0, -0.001, 0.0),
    (24, 102.0, 103.0, 101.0, 103.0, 102.5, 0.0, 5_000_000.0), (28, 103.0, 103.0, 103.0, None, None, 0.0005, 0.0),
]
DEAD_TRADES = [  # (side, qty, 入场小时, 离场小时, 离场原因, is_open, funding_pnl)
    ("long", 2.0, 0, 24, cta.EXIT_DECAY, False, 0.0),  # 持仓跨过 8 / 16 两个无效的结算小时
    ("short", 1.0, 9, 20, ob.EXIT_STOP, False, 0.0),  # 跨过 16
    ("long", 1.0, 16, 17, cta.EXIT_OPEN, False, 0.0),  # 在无效的结算小时开盘建仓：顺序 A 也要付
    ("short", 4.0, 20, 24, cta.EXIT_DECAY, False, 0.0),  # 无效的结算小时都在入场之前
    ("long", 1.0, 17, 18, cta.EXIT_OPEN, True, 0.0),  # 期末未平仓：持仓延伸到行情末尾，跨过 28
]


def test_p0_01_skipped_settlements_are_counted_by_hand_and_priced_by_the_last_valid_close():
    valid = p0.LEG_VALID["cta"]()
    skipped = p0.skipped_settlements(trade_frame(DEAD_TRADES), kline_frame(DEAD_ROWS), valid=valid)
    assert {key: value for key, value in skipped.items() if key != "detail"} == {
        "n_settlements": 5, "n_trades": 4, "n_own_close": 3, "n_unpriced": 0, "sum_amount": pytest.approx(-0.2555, abs=1e-15),
    }
    assert skipped["detail"].columns == list(p0.SKIPPED_COLUMNS) and skipped["detail"].rows() == [
        (0, PERP, "long", 2.0, at(8), 0.002, 102.0, pytest.approx(-0.408, abs=1e-15)),  # 收盘价缺失：取之前最后一根有效 K 线（第 4 小时）
        (0, PERP, "long", 2.0, at(16), -0.001, 102.0, pytest.approx(0.204, abs=1e-15)),
        (1, PERP, "short", 1.0, at(16), -0.001, 102.0, pytest.approx(-0.102, abs=1e-15)),
        (2, PERP, "long", 1.0, at(16), -0.001, 102.0, pytest.approx(0.102, abs=1e-15)),
        (4, PERP, "long", 1.0, at(28), 0.0005, 103.0, pytest.approx(-0.0515, abs=1e-15)),
    ]
    # 之前没有任何有效 K 线、当小时又没有收盘价：计入「没有任何参考价」，不进金额合计
    alone = kline_frame([(8, 102.0, 102.0, 102.0, None, None, 0.002, 0.0)])
    skipped = p0.skipped_settlements(trade_frame([("long", 2.0, 0, 12, cta.EXIT_DECAY, False, 0.0)]), alone, valid=valid)
    assert {key: value for key, value in skipped.items() if key != "detail"} == {
        "n_settlements": 1, "n_trades": 1, "n_own_close": 0, "n_unpriced": 1, "sum_amount": 0.0,
    }
    assert skipped["detail"]["ref_close"].to_list() == [None] and skipped["detail"]["amount"].to_list() == [None]
    # K 线全部有效：零结算；没有持仓、没有行情时返回同样的键
    alive_rows = [(row[0], row[1], row[2], row[3], row[4] or row[1], row[5], row[6], 5_000_000.0) for row in DEAD_ROWS]
    clean = p0.skipped_settlements(trade_frame(DEAD_TRADES), kline_frame(alive_rows), valid=valid)
    zeros = {"n_settlements": 0, "n_trades": 0, "n_own_close": 0, "n_unpriced": 0, "sum_amount": 0.0}
    assert {key: value for key, value in clean.items() if key != "detail"} == zeros and clean["detail"].columns == list(p0.SKIPPED_COLUMNS)
    for trades, prices in ((trade_frame([]), kline_frame(DEAD_ROWS)), (trade_frame(DEAD_TRADES), kline_frame([]))):
        nothing = p0.skipped_settlements(trades, prices, valid=valid)
        assert {key: value for key, value in nothing.items() if key != "detail"} == zeros


def test_p0_01_an_invalid_kline_at_a_settlement_hour_is_booked_by_nobody_and_reported_as_skipped(tmp_path):
    """引擎只给有效 K 线的小时填资金费率：零成交的平盘柱落在持仓期内时该小时的结算不入账。重算必须按同一个谓词取结算小时
    （真实数据上 O2 / M2 就是这里对不上），被跳过的那笔单独统计。"""
    bars = flat(80)
    for hour, rate in ((4, 0.0001), (8, 0.0003), (12, -0.0002), (16, 0.0001), (20, 0.0004), (48, 0.0002), (52, 0.0005)):
        bars[hour] = (100.0, 100.0, 100.0, 100.0, rate)
    bars[20] = (100.0, 100.0, 94.0, 100.0, 0.0004)
    bars[52] = (101.5, 101.5, 101.5, 101.5, 0.0005)
    dead_bars = {**bars, 8: (*bars[8][:4], 0.0003, 0.0)}  # 第 8 小时：零成交的平盘柱，资金费率仍在
    dead = panel_from({SYM: dead_bars})
    rows = [oi_sig(4, **LONG_SIGNAL), oi_sig(48, **LONG_SIGNAL), oi_sig(52, close=102.0, ema_20=101.0)]
    whole = oi_run(80, rows, dead_bars)
    alive = oi_run(80, rows, bars)
    timing = ("symbol", "side", "signal_time", "entry_time", "exit_time", "exit_reason", "holding_hours")
    assert whole.trades.height == 2 and whole.trades.select(timing).equals(alive.trades.select(timing))  # 无效 K 线不改变任何一笔的开平仓时刻
    first, second = (row["qty"] for row in whole.trades.iter_rows(named=True))
    booked, dropped = -first * 100.0 * (0.0001 - 0.0002 + 0.0001), -first * 100.0 * 0.0003
    assert whole.trades["funding_pnl"].to_list() == [pytest.approx(booked, rel=1e-15), pytest.approx(-second * 100.0 * 0.0002, rel=1e-15)]
    assert alive.trades["funding_pnl"].to_list()[0] == pytest.approx(booked + dropped, rel=1e-15)
    prices = p0.price_table(dead, [SYM], has_mark=True)
    trades = whole.trades.select(p0.TRADE_COLUMNS)
    assert p0.funding_order_audit(trades, prices)["reconstruction"]["n_failed"] == 1  # 不过滤：把引擎没有入账的结算也算进去
    audit = p0.funding_order_audit(trades, prices, valid=p0.LEG_VALID["oi"]())
    assert audit["reconstruction"] == {"max_abs_error": pytest.approx(0.0, abs=1e-15), "n_failed": 0}
    assert audit["detail"]["funding_a"].to_list()[0] == pytest.approx(booked, rel=1e-15)
    assert audit["detail"]["funding_b_open"].to_list() == [  # 顺序 B 用同一批结算小时：8 小时同样不付
        pytest.approx(-first * 100.0 * (-0.0002 + 0.0001 + 0.0004), rel=1e-15), pytest.approx(-second * 101.5 * 0.0005, rel=1e-15),
    ]
    assert audit["n_payments_a"] == 4 and audit["sum_funding"]["a"] == pytest.approx(booked - second * 100.0 * 0.0002, rel=1e-15)
    skipped = p0.skipped_settlements(trades, prices, valid=p0.LEG_VALID["oi"]())
    assert {key: value for key, value in skipped.items() if key != "detail"} == {
        "n_settlements": 1, "n_trades": 1, "n_own_close": 1, "n_unpriced": 0, "sum_amount": pytest.approx(dropped, rel=1e-15),
    }
    assert skipped["detail"].rows() == [(0, SYM, "long", first, at(8), 0.0003, 100.0, pytest.approx(dropped, rel=1e-15))]
    # 接线：体检按腿选谓词，有被跳过的结算才写逐笔明细
    for panel, result, names in ((dead, whole, {"p0_01_x_oi_skipped.csv"}), (panel_from({SYM: bars}), alive, set())):
        world = p0.World(perp=panel, spot=pl.DataFrame(), metrics=pl.DataFrame(), smoke=True, has_mark=True)
        run = p0.Run(result.timestamps, result.equity, {}, result.ledger, {"oi": result.trades}, None)
        block = p0.funding_check("X", ("oi",), run, world, tmp_path, initial_equity=1.0, periods_per_year=365)
        assert block["legs"]["oi"]["skipped"]["n_settlements"] == len(names) and block["legs"]["oi"]["skipped"]["n_own_close"] == len(names)
        assert {path.name for path in tmp_path.iterdir()} == names | {"p0_01_x_oi_trades.csv"}
        for path in tmp_path.iterdir():
            path.unlink()


# ======================================================================================
# 二、P0-02：单链事件聚类与逐次剔除重放
# ======================================================================================
def stamps(hours: list[int]) -> pl.Series:
    return pl.Series([at(hour) for hour in hours], dtype=TS)


def test_p0_02_single_chain_clustering_joins_entries_within_24_hours():
    hours = [0, 10, 40, 60, 84, 109]  # 间隔 10 / 30 / 20 / 24 / 25 小时
    assert p0.cluster_events(stamps(hours)).tolist() == [1, 1, 2, 2, 2, 3]
    order = [3, 0, 5, 1, 4, 2]  # 乱序输入：事件序号跟着各自的入场时刻走
    assert p0.cluster_events(stamps(hours)[order]).tolist() == [2, 1, 3, 1, 2, 2]
    assert p0.cluster_events(stamps([0, 24])).tolist() == [1, 1]  # 恰好 24 小时仍归入同一事件
    assert p0.cluster_events(pl.Series([at(0), at(24), at(48) + dt.timedelta(minutes=1)], dtype=TS)).tolist() == [1, 1, 2]
    assert p0.cluster_events(stamps([])).tolist() == [] and p0.cluster_events(stamps([7])).tolist() == [1]


def oi_trade_rows(rows: list[tuple]) -> pl.DataFrame:
    """(symbol, 入场小时, net_pnl, funding_pnl, exit_reason, is_open) → 事件聚类用的逐笔记录。"""
    return pl.DataFrame(
        {
            "symbol": [row[0] for row in rows], "entry_time": [at(row[1]) for row in rows], "net_pnl": [float(row[2]) for row in rows],
            "funding_pnl": [float(row[3]) for row in rows], "exit_reason": [row[4] for row in rows], "is_open": [row[5] for row in rows],
        },
        schema={"symbol": pl.String, "entry_time": TS, "net_pnl": pl.Float64, "funding_pnl": pl.Float64, "exit_reason": pl.String,
                "is_open": pl.Boolean},
    )


EVENT_TRADES = [
    (SYM, 0, 0.10, 0.0, ob.EXIT_STOP, False), (OTHER, 10, -0.02, 0.0, ob.EXIT_TP, False),
    (SYM, 40, 0.30, 0.0, ob.EXIT_TP, False), (BTC, 60, 0.05, 0.0, ob.EXIT_TIME, False),
    (OTHER, 100, -0.03, 0.0, ob.EXIT_TIME, False), (BTC, 110, 9.0, 0.0, ob.EXIT_OPEN, True),  # 期末未平仓：不参与聚类
]


def test_p0_02_event_table_counts_events_symbols_and_their_share_of_net_profit():
    events, summary = p0.event_table(oi_trade_rows(EVENT_TRADES))
    assert summary["n_trades"] == 5 and summary["n_events"] == 3
    assert events.select("event_id", "n_trades", "n_symbols", "n_stop").rows() == [(1, 2, 2, 1), (2, 2, 2, 0), (3, 1, 1, 0)]
    assert events["net_pnl"].to_list() == pytest.approx([0.08, 0.35, -0.03])
    assert [(row["start"], row["end"]) for row in events.iter_rows(named=True)] == [(at(0), at(10)), (at(40), at(60)), (at(100), at(100))]
    assert summary["sum_net_pnl"] == pytest.approx(0.40)
    share = summary["top_share"]
    assert share["top1"]["share_of_net"] == pytest.approx(0.35 / 0.40) and share["top2"]["share_of_net"] == pytest.approx(0.43 / 0.40)
    assert share["top3"]["share_of_net"] == pytest.approx(1.0) and share["top5"] == share["top10"]
    assert p0.event_windows(events, 2) == [(at(40), at(60)), (at(0), at(10))]  # 按净利降序取前 k 个事件的首末入场
    assert p0.event_windows(events, 0) == [] and p0.event_windows(events, 9) == p0.event_windows(events, 3)
    assert summary["n_largest_event"] == {"start": at(40), "end": at(60), "n_trades": 2}


def test_p0_02_masking_covers_every_signal_that_could_fill_inside_the_blocked_window():
    rows = [oi_sig(hour, **LONG_SIGNAL) for hour in (0, 1, 2, 3, 4, 5, 60, 62, 63, 64, 83, 84, 85)]
    masked, blocked = p0.mask_signal_windows(oi_signals(rows), [(at(4), at(60))])
    # 屏蔽窗 [首笔入场 − 3h, 末笔入场 + 23h] = [1, 83]：这些柱的企稳形态一律置否，窗外的原样保留
    assert blocked == 10
    assert masked.filter(pl.col("stabilize_long"))["close_time"].to_list() == [at(0), at(84), at(85)]
    short = oi_signals([oi_sig(hour, stabilize_long=False, stabilize_short=True) for hour in (10, 90)])
    assert p0.mask_signal_windows(short, [(at(4), at(60))])[0]["stabilize_short"].to_list() == [False, True]
    windows = [(at(4), at(60))]
    inside = p0.entries_in_windows(stamps([0, 3, 4, 83, 84, 100]), windows)  # 禁止入场的是 [首笔入场, 末笔入场 + 24h)
    assert inside == 2 and p0.entries_in_windows(stamps([]), windows) == 0 and p0.entries_in_windows(stamps([4]), []) == 0


def oi_run_frame(n_hours: int, frame: pl.DataFrame, bars: dict | None = None, *, rules=None, sizing=None, pools=None) -> ob.OiResult:
    """给定现成信号表（可带 spot_delta_ratio 列）的 OI 独立账本回放；``bars`` 缺省是 SYM 价格恒定在 100 的行情。"""
    world = {SYM: flat(n_hours)} if bars is None else bars
    panel = panel_from(world, start=T0)
    symbols = sorted(world)
    return ob.run_oi_backtest(
        ob.build_oi_bars(panel, symbols, T0, at(n_hours - 1)), frame, pools if pools is not None else {T0: symbols},
        rules or ob.OiRules(), sizing or ob.OiSizing(), ob.OiEngineParams(), FEE,
    )


def test_p0_02_a_masked_event_cannot_be_re_entered_on_the_real_engine_while_later_events_still_trade():
    pools, rules = {T0: [SYM, OTHER]}, ob.OiRules(allow_short=False)
    # 边界：屏蔽第 4 小时的事件（窗 [1, 27]）不碰第 28 小时的信号——它的成交 28 小时已不在禁止入场的 [4, 28) 内
    bars, rows = {SYM: flat(40), OTHER: flat(40)}, [oi_sig(4, **LONG_SIGNAL), oi_sig(28, symbol=OTHER, **LONG_SIGNAL)]
    masked, blocked = p0.mask_signal_windows(oi_signals(rows), [(at(4), at(4))])
    assert blocked == 1
    replay = oi_run_frame(40, masked, bars, rules=rules, pools=pools)
    assert replay.trades.select("symbol", "entry_time").rows() == [(OTHER, at(28))]
    assert p0.entries_in_windows(replay.trades["entry_time"], [(at(4), at(4))]) == 0
    wider, blocked = p0.mask_signal_windows(oi_signals(rows), [(at(4), at(5))])  # 窗右端再外挪 1 小时就把 28 也挡住
    assert blocked == 2 and oi_run_frame(40, wider, bars, rules=rules, pools=pools).trades.height == 0
    # 三个各自独立、都已了结的事件（间隔 56 / 140 小时）；第 60 小时那一笔止盈，是净利最大的事件
    bars = {SYM: flat(300), OTHER: flat(300)}
    bars[OTHER][64] = (101.5, 102.0, 101.5, 101.5, 0.0)
    rows = [oi_sig(4, **LONG_SIGNAL), oi_sig(60, symbol=OTHER, **LONG_SIGNAL), oi_sig(64, symbol=OTHER, close=102.0, ema_20=101.0),
            oi_sig(200, symbol=OTHER, **LONG_SIGNAL)]
    baseline = oi_run(300, rows, bars, rules=rules, pools=pools)
    assert baseline.trades.height == 3 and not baseline.trades["is_open"].any()
    events, summary = p0.event_table(baseline.trades)
    assert summary["n_events"] == 3 and events["start"].to_list() == [at(4), at(60), at(200)]
    top = p0.event_windows(events, 1)
    assert top == [(at(60), at(60))]  # 止盈的那一笔净利最大
    masked, blocked = p0.mask_signal_windows(oi_signals(rows), top)
    assert blocked == 1
    replay = oi_run_frame(300, masked, bars, rules=rules, pools=pools)
    assert replay.trades.select("symbol", "entry_time").rows() == [(SYM, at(4)), (OTHER, at(200))]
    assert p0.entries_in_windows(replay.trades["entry_time"], top) == 0
    masked, blocked = p0.mask_signal_windows(oi_signals(rows), p0.event_windows(events, 2))
    assert blocked == 2
    replay = oi_run_frame(300, masked, bars, rules=rules, pools=pools)
    assert replay.trades.select("symbol", "entry_time").rows() == [(OTHER, at(200))]
    masked, blocked = p0.mask_signal_windows(oi_signals(rows), p0.event_windows(events, 3))
    assert blocked == 3 and oi_run_frame(300, masked, bars, rules=rules, pools=pools).trades.height == 0


# ======================================================================================
# 三、P0-04：小时级最大回撤拆解
# ======================================================================================
def equity_series(values: list[float]) -> tuple[pl.Series, np.ndarray]:
    return pl.Series([at(hour) for hour in range(len(values))], dtype=TS), np.asarray(values, dtype=float)


def test_p0_04_peak_trough_recovery_and_the_worst_hour_match_a_hand_computation():
    stamps_, equity = equity_series([1.01, 1.02, 1.00, 0.98, 0.99, 1.00, 1.03, 1.02, 1.04])
    profile = p0.drawdown_profile(stamps_, equity, initial_equity=1.0)
    assert profile["max_drawdown_hourly"] == pytest.approx(0.98 / 1.02 - 1.0, rel=1e-15)  # 峰 1.02（第 1 小时末）→ 谷 0.98（第 3 小时末）
    assert (profile["peak_time"], profile["trough_time"], profile["recovery_time"]) == (at(1).isoformat(), at(3).isoformat(), at(6).isoformat())
    assert (profile["peak_equity"], profile["trough_equity"]) == (1.02, 0.98)
    assert (profile["peak_to_trough_hours"], profile["recovery_hours"]) == (2, 3)
    assert profile["peak_to_trough_days"] == pytest.approx(2 / 24) and profile["recovery_days"] == pytest.approx(3 / 24)
    assert profile["worst_hour"] == {"time": at(3).isoformat(), "return": pytest.approx(0.98 / 1.00 - 1.0, rel=1e-15)}
    assert profile["worst_24h"] is None  # 不足 25 个时点
    # 与汇总指标 max_drawdown_hourly 是同一口径（前补初始净值）
    assert profile["max_drawdown_hourly"] == pytest.approx(cm.evaluate(stamps_, equity, initial_equity=1.0)["max_drawdown_hourly"], rel=1e-12)
    # 峰值落在初始净值点上、以及一路上行（没有回撤）的两种退化情形
    low = p0.drawdown_profile(*equity_series([0.99, 0.98, 1.01]), initial_equity=1.0)
    assert (low["peak_time"], low["trough_time"], low["recovery_time"]) == (None, at(1).isoformat(), at(2).isoformat())
    assert low["max_drawdown_hourly"] == pytest.approx(-0.02, rel=1e-15) and low["peak_to_trough_hours"] == 2
    up = p0.drawdown_profile(*equity_series([1.01, 1.02, 1.03]), initial_equity=1.0)
    assert up["max_drawdown_hourly"] == 0.0 and up["recovery_hours"] == 0
    down = p0.drawdown_profile(*equity_series([1.05, 0.95, 0.97, 1.00]), initial_equity=1.0)
    assert down["peak_time"] == at(0).isoformat() and down["recovery_time"] is None and down["recovery_days"] is None


def test_p0_04_worst_rolling_day_and_the_depth_match_a_brute_force_recomputation():
    rng = np.random.default_rng(0)
    equity = 1.0 + np.cumsum(rng.normal(0.0, 0.01, size=400))
    stamps_ = pl.Series([at(hour) for hour in range(400)], dtype=TS)
    profile = p0.drawdown_profile(stamps_, equity, initial_equity=1.0)
    values = np.concatenate([[1.0], equity])
    rolling = values[24:] / values[:-24] - 1.0  # 第 j ~ j+23 小时这 24 个小时的收益
    worst = int(np.argmin(rolling))
    assert profile["worst_24h"] == {"start_time": at(worst).isoformat(), "end_time": at(worst + 23).isoformat(), "return": float(rolling[worst])}
    hourly = values[1:] / values[:-1] - 1.0
    assert profile["worst_hour"]["return"] == float(hourly.min()) and profile["worst_hour"]["time"] == at(int(np.argmin(hourly))).isoformat()
    assert profile["max_drawdown_hourly"] == pytest.approx(cm.evaluate(stamps_, equity, initial_equity=1.0)["max_drawdown_hourly"], rel=1e-12)


def hand_ledger(*, oi: bool = True) -> pl.DataFrame:
    """手搭的 6 小时统一账户账本：第 1 小时末 1.031 见顶，第 3 小时末 0.934 见底，窗口末 1.022 仍未回到峰值。"""
    zero = [0.0] * 6
    data = {
        "equity": [1.01, 1.031, 0.944, 0.934, 0.984, 1.022], "cta_realized_pnl": [0.01, 0.0, -0.05, 0.0, 0.0, 0.0],
        "cta_funding_pnl": list(zero), "cta_fees": [0.0, 0.0, 0.001, 0.0, 0.0, 0.0], "cta_unrealized": [0.0, 0.02, -0.02, -0.02, 0.03, 0.03],
        "carry_realized_pnl": [0.0, 0.0, 0.0, 0.0, 0.0, 0.04], "carry_funding_pnl": [0.0, 0.001, 0.0, 0.0, 0.0, 0.0],
        "carry_fees_spot": [0.0, 0.0, 0.0, 0.0, 0.0, 0.002], "carry_fees_perp": list(zero), "carry_unrealized": list(zero),
        "margin_ratio": [float("nan"), 3.0, 1.5, 1.2, 2.0, 2.5], "margin_guard": [False] * 6,
    }
    data["margin_guard"][3] = True
    if oi:
        data.update(
            oi_realized_pnl=[0.0, 0.0, 0.004, 0.0, 0.0, 0.0], oi_funding_pnl=list(zero), oi_fees=list(zero),
            oi_unrealized=[0.0, 0.0, 0.0, -0.01, -0.01, -0.01],
        )
    else:  # 双支柱：去掉 OI 腿的损益后权益同步下移
        data["equity"] = [value - offset for value, offset in zip(data["equity"], (0.0, 0.0, 0.004, -0.006, -0.006, -0.006), strict=True)]
    return pl.DataFrame({"timestamp": [at(hour) for hour in range(6)], **data}).with_columns(pl.col("timestamp").cast(TS))


def test_p0_04_pillar_losses_inside_the_drawdown_sum_to_the_equity_change_by_hand():
    block = p0.drawdown_block(hand_ledger(), initial_equity=1.0, daily_max_drawdown=-0.09)
    assert (block["peak_time"], block["trough_time"], block["recovery_time"]) == (at(1).isoformat(), at(3).isoformat(), None)
    assert block["max_drawdown_daily"] == -0.09 and block["max_drawdown_hourly"] == pytest.approx(0.934 / 1.031 - 1.0, rel=1e-15)
    # 回撤期 = 第 2、3 小时：CTA 已实现 −0.05 − 费用 0.001 + 浮盈变化 (0.02 → −0.02 → −0.02，合计 −0.04)；OI 已实现 +0.004 + 浮盈变化 −0.01；Carry 为 0
    assert block["pillar_pnl"] == {"cta": pytest.approx(-0.091, abs=1e-15), "carry": 0.0, "oi": pytest.approx(-0.006, abs=1e-15)}
    assert block["equity_change"] == pytest.approx(0.934 - 1.031, abs=1e-15) and block["identity_error"] < 1e-15
    assert block["pillar_share"]["cta"] == pytest.approx(-0.091 / -0.097, rel=1e-12)
    assert block["pillar_share"]["oi"] == pytest.approx(-0.006 / -0.097, rel=1e-12)
    assert sum(block["pillar_share"].values()) == pytest.approx(1.0, rel=1e-12)
    assert (block["margin_ratio_trough"], block["margin_ratio_min_in_drawdown"], block["margin_ratio_min_full"]) == (1.2, 1.2, 1.2)
    assert block["margin_guard_hours_in_drawdown"] == 1
    # 双支柱账本没有 OI 列：只有 CTA 与 Carry 两支柱，恒等式照样成立
    dual = p0.drawdown_block(hand_ledger(oi=False), initial_equity=1.0, daily_max_drawdown=None)
    assert set(dual["pillar_pnl"]) == {"cta", "carry"} and dual["identity_error"] < 1e-15 and dual["max_drawdown_daily"] is None
    assert p0.drawdown_pillars(hand_ledger(), peak_row=-1, trough_row=5) == {  # 从窗口起点到最后一行
        "cta": pytest.approx(0.01 - 0.05 - 0.001 + 0.03, abs=1e-15), "carry": pytest.approx(0.001 + 0.04 - 0.002, abs=1e-15),
        "oi": pytest.approx(0.004 - 0.01, abs=1e-15),
    }


# ======================================================================================
# 四、#06：现货 4H 主动买卖失衡与永续—现货匹配
# ======================================================================================
def spot_frame(symbol: str, rows: list[tuple], *, start: dt.datetime = T0) -> pl.DataFrame:
    """``(小时, open, high, low, close, quote_volume, taker_buy_quote_volume)`` → 与真实现货面板同列的 1H 现货 K 线。"""
    return pl.DataFrame(
        {
            "spot_symbol": [symbol] * len(rows), "timestamp": [start + dt.timedelta(hours=row[0]) for row in rows],
            **{name: [float(row[index + 1]) for row in rows] for index, name in enumerate(("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"))},
        },
        schema={"spot_symbol": pl.String, "timestamp": TS, **dict.fromkeys(cu.SPOT_COLUMNS[2:], pl.Float64)},
    )


def spot_row(hour: int, quote: float, taker: float, price: float = 1.0) -> tuple:
    return (hour, price, price, price, price, quote, taker)


SPOT_X = spot_frame(
    "X/USDT",
    [spot_row(0, 100.0, 30.0), spot_row(1, 50.0, 20.0), spot_row(2, 200.0, 120.0), spot_row(3, 50.0, 10.0),  # Σ主动买 180 / Σ成交 400
     spot_row(4, 100.0, 60.0), spot_row(5, 100.0, 60.0), spot_row(6, 100.0, 60.0), spot_row(7, 0.0, 0.0),  # 第 7 小时是无效 K 线
     spot_row(8, 100.0, 50.0), spot_row(9, 100.0, 50.0)],  # 只有 2 根有效 K 线：不足 3 根，整柱丢弃
)


def test_06_spot_delta_ratio_is_a_causal_four_hour_aggregation_by_hand():
    bars = csig.spot_delta_bars(SPOT_X)
    assert bars.columns == list(csig.SPOT_BAR_COLUMNS)
    assert bars.rows() == [("X/USDT", at(4), pytest.approx(-0.10, abs=1e-12)), ("X/USDT", at(8), pytest.approx(0.20, abs=1e-12))]
    assert osig.spot_delta_bars(SPOT_X).equals(bars)  # 两个分支各自的实现给出同一结果
    # 因果：柱闭合之后的现货 K 线随便改，这根柱的值不变
    future = (SPOT_X["timestamp"] >= at(4)).to_numpy()
    shocked = SPOT_X.with_columns([(pl.col(name) * np.where(future, 7.0, 1.0)).alias(name) for name in ("quote_volume", "taker_buy_quote_volume")])
    later = csig.spot_delta_bars(shocked)
    assert later.filter(pl.col("close_time") <= at(4)).equals(bars.filter(pl.col("close_time") <= at(4)))
    assert later.filter(pl.col("close_time") == at(8))[csig.SPOT_RATIO_COLUMN].to_list() == [pytest.approx(0.20, abs=1e-12)]  # 整柱同比例缩放不变
    tilted = SPOT_X.with_columns(pl.when(pl.col("timestamp") >= at(4)).then(pl.col("taker_buy_quote_volume") * 0.1).otherwise(pl.col("taker_buy_quote_volume")).alias("taker_buy_quote_volume"))
    assert csig.spot_delta_bars(tilted).filter(pl.col("close_time") == at(8))[csig.SPOT_RATIO_COLUMN].to_list() == [pytest.approx(-0.88, abs=1e-12)]
    # 空表与「全部无效」的现货面板不会报错
    assert csig.spot_delta_bars(SPOT_X.filter(pl.lit(False))).height == 0


def test_06_perp_to_spot_mapping_prefers_the_same_name_then_strips_1000_or_1000000():
    for module in (cu, ou):  # 两个分支各自的实现
        assert module.candidate_spot_symbols("1000PEPE/USDT:USDT") == ["1000PEPE/USDT", "PEPE/USDT"]
        assert module.candidate_spot_symbols("BTC/USDT:USDT") == ["BTC/USDT"]
        assert module.spot_multiplier("BTC/USDT:USDT", "BTC/USDT") == 1
        assert module.spot_multiplier("1000PEPE/USDT:USDT", "PEPE/USDT") == 1000
        assert module.spot_multiplier("1000000BABY/USDT:USDT", "BABY/USDT") == 1_000_000
        assert module.spot_multiplier("1000PEPE/USDT:USDT", "SHIB/USDT") is None
        pairs = module.pair_candidates(["BTC/USDT:USDT", "1000X/USDT:USDT", "1000000Y/USDT:USDT", "Z/USDT:USDT"], ["BTC/USDT", "X/USDT", "Y/USDT"])
        assert pairs.rows() == [("1000000Y/USDT:USDT", "Y/USDT", 1_000_000), ("1000X/USDT:USDT", "X/USDT", 1000), ("BTC/USDT:USDT", "BTC/USDT", 1)]
        assert module.pair_candidates(["1000X/USDT:USDT"], ["1000X/USDT", "X/USDT"]).rows() == [("1000X/USDT:USDT", "1000X/USDT", 1)]  # 同名优先
        assert module.pair_candidates(["Z/USDT:USDT"], ["BTC/USDT"]).height == 0


def perp_world(closes: dict[str, float], n_hours: int = 801, *, missing: dict[str, int] | None = None) -> pl.DataFrame:
    """``{永续: 恒定价格}`` → 0 ~ ``n_hours - 1`` 小时的真实列 1H 面板；``missing`` 给出要抽掉的小时。"""
    world = {}
    for symbol, price in closes.items():
        rows = {hour: (price, price, price, price, 0.0) for hour in range(n_hours)}
        rows.pop((missing or {}).get(symbol, -1), None)
        world[symbol] = rows
    return panel_from(world)


def flat_spot(names, n_hours: int = 801, *, skip: int = -1) -> pl.DataFrame:
    return pl.concat([spot_frame(name, [spot_row(hour, 100.0, 50.0) for hour in range(n_hours) if hour != skip]) for name in names])


FEB = dt.datetime(2024, 2, 1, tzinfo=UTC)  # 1 月有 744 小时
MATCH_CLOSES = {"1000X/USDT:USDT": 1000.0, "Q/USDT:USDT": 1.1501, "U/USDT:USDT": 0.85, "V/USDT:USDT": 1.15, "W/USDT:USDT": 1.5, "Z/USDT:USDT": 0.8499}
MATCH_SPOT = ("Q/USDT", "U/USDT", "V/USDT", "W/USDT", "X/USDT", "Z/USDT")


def test_06_monthly_spot_match_uses_only_the_prior_30_days_and_both_interval_ends_are_inclusive():
    panel = perp_world({**MATCH_CLOSES, "N/USDT:USDT": 2.0})  # N 在现货市场没有对应交易对：不进匹配表
    spot = flat_spot(MATCH_SPOT)
    matches = cu.monthly_spot_matches(panel, spot, T0, at(800))
    assert matches.columns == list(cu.SPOT_MATCH_SCHEMA)
    assert matches.select("month_start", "symbol", "spot_symbol", "multiplier", "matched", "n_matched", "ratio_median").rows() == [
        *[(T0, symbol, name, mult, False, None, None) for symbol, name, mult in (
            ("1000X/USDT:USDT", "X/USDT", 1000), ("Q/USDT:USDT", "Q/USDT", 1), ("U/USDT:USDT", "U/USDT", 1),
            ("V/USDT:USDT", "V/USDT", 1), ("W/USDT:USDT", "W/USDT", 1), ("Z/USDT:USDT", "Z/USDT", 1))],  # 1 月 1 日之前没有历史
        (FEB, "1000X/USDT:USDT", "X/USDT", 1000, True, 720, pytest.approx(1.0)),  # 1000X = 1000 × 1.0：去前缀 + 乘数
        (FEB, "Q/USDT:USDT", "Q/USDT", 1, False, 720, pytest.approx(1.1501)),  # 恰好越出上界
        (FEB, "U/USDT:USDT", "U/USDT", 1, True, 720, pytest.approx(0.85)),  # 下界 0.85 含
        (FEB, "V/USDT:USDT", "V/USDT", 1, True, 720, pytest.approx(1.15)),  # 上界 1.15 含
        (FEB, "W/USDT:USDT", "W/USDT", 1, False, 720, pytest.approx(1.5)),
        (FEB, "Z/USDT:USDT", "Z/USDT", 1, False, 720, pytest.approx(0.8499)),  # 恰好越出下界
    ]
    assert ou.monthly_spot_matches(panel, spot, T0, at(800)).equals(matches)  # 两个分支各自的实现给出同一张表
    assert cu.allowed_by_month(matches) == {FEB: ["1000X/USDT:USDT", "U/USDT:USDT", "V/USDT:USDT"]}
    assert cu.allowed_by_month(matches.filter(pl.col("matched"))) == cu.allowed_by_month(matches) and cu.allowed_by_month(matches.filter(~pl.col("matched"))) == {}
    # 统计窗口恰是 (月初 − 720h, 月初 − 1h]：永续缺第 743 小时（窗内）少 1 个匹配小时，缺第 744 小时（窗外）不少；现货缺第 24 小时（窗内）也少
    edge = perp_world({"E/USDT:USDT": 1.0, "F/USDT:USDT": 1.0, "G/USDT:USDT": 1.0}, missing={"E/USDT:USDT": 743, "F/USDT:USDT": 744})
    edge_spot = pl.concat([flat_spot(("E/USDT", "F/USDT")), flat_spot(("G/USDT",), skip=24)])
    edge_matches = cu.monthly_spot_matches(edge, edge_spot, T0, at(800)).filter(pl.col("month_start") == FEB)
    assert dict(zip(edge_matches["symbol"], edge_matches["n_matched"], strict=True)) == {"E/USDT:USDT": 719, "F/USDT:USDT": 720, "G/USDT:USDT": 719}


def test_06_monthly_spot_match_is_causal_under_tampering_after_the_month_start():
    panel, spot = perp_world(MATCH_CLOSES), flat_spot(MATCH_SPOT)
    matches = cu.monthly_spot_matches(panel, spot, T0, at(800))
    future = pl.col("timestamp") >= FEB
    for module in (cu, ou):
        shocked_perp = panel.with_columns([pl.when(future).then(pl.col(name) * 3.0).otherwise(pl.col(name)).alias(name) for name in ("open", "high", "low", "close")])
        assert module.monthly_spot_matches(shocked_perp, spot, T0, at(800)).equals(matches)
        shocked_spot = spot.with_columns([pl.when(future).then(pl.col(name) * 0.5).otherwise(pl.col(name)).alias(name) for name in ("open", "close", "quote_volume")])
        assert module.monthly_spot_matches(panel, shocked_spot, T0, at(800)).equals(matches)
    # 反过来：月初之前最后一个小时的价格变了，2 月的匹配结论就会变
    earlier = panel.with_columns(pl.when(pl.col("timestamp") == at(743)).then(2.0).otherwise(pl.col("close")).alias("close"))
    changed = cu.monthly_spot_matches(earlier, spot, T0, at(800)).filter(pl.col("month_start") == FEB)
    assert changed.filter(pl.col("symbol") == "V/USDT:USDT")["ratio_median"].to_list() == [pytest.approx(1.15)]  # 720 个里只动 1 个：中位数不动
    tilted = panel.with_columns(pl.when((pl.col("timestamp") >= at(24)) & (pl.col("timestamp") <= at(743))).then(2.0).otherwise(pl.col("close")).alias("close"))
    rows = cu.monthly_spot_matches(tilted, spot, T0, at(800)).filter(pl.col("month_start") == FEB)
    assert rows["ratio_median"].to_list() == [pytest.approx(2.0 / 1000.0), pytest.approx(2.0), pytest.approx(2.0), pytest.approx(2.0), pytest.approx(2.0), pytest.approx(2.0)]
    assert not rows["matched"].any()
    # 窗口长度与区间都是参数：按规格书给定的 720 / [0.85, 1.15] 之外也能显式收紧
    narrow = cu.monthly_spot_matches(panel, spot, T0, at(800), cu.SpotMatchParams(ratio_min=0.9, ratio_max=1.1, window_bars=240))
    feb = narrow.filter(pl.col("month_start") == FEB)
    assert feb.select("symbol", "n_matched").rows() == [("1000X/USDT:USDT", 240), ("Q/USDT:USDT", 240), ("U/USDT:USDT", 240), ("V/USDT:USDT", 240), ("W/USDT:USDT", 240), ("Z/USDT:USDT", 240)]
    assert dict(zip(feb["symbol"], feb["matched"], strict=True)) == {"1000X/USDT:USDT": True, "Q/USDT:USDT": False, "U/USDT:USDT": False, "V/USDT:USDT": False, "W/USDT:USDT": False, "Z/USDT:USDT": False}
    for bad in ({"ratio_min": 0.0}, {"ratio_min": 1.2, "ratio_max": 1.1}, {"window_bars": 0}):
        with pytest.raises(ValueError):
            cu.SpotMatchParams(**bad)


def test_06_spot_ratio_is_attached_to_each_signal_bar_by_its_own_close_time_and_month():
    spot_bars = pl.concat([  # 2 月 1 日 04:00 闭合的 4H 柱（744 ~ 747 小时）：X 主动买 80% → +0.6；V 主动买 40% → −0.2
        spot_frame("X/USDT", [spot_row(hour, 100.0, 80.0) for hour in range(744, 748)]),
        spot_frame("V/USDT", [spot_row(hour, 100.0, 40.0) for hour in range(744, 748)]),
        spot_frame("W/USDT", [spot_row(hour, 100.0, 90.0) for hour in range(744, 748)]),  # W 价格比 1.5：当月没有已验证匹配
    ])
    assert csig.spot_delta_bars(spot_bars).select("spot_symbol", csig.SPOT_RATIO_COLUMN).rows() == [("V/USDT", pytest.approx(-0.2)), ("W/USDT", pytest.approx(0.8)), ("X/USDT", pytest.approx(0.6))]
    matches = cu.monthly_spot_matches(perp_world({**MATCH_CLOSES, "N/USDT:USDT": 2.0}), flat_spot(MATCH_SPOT), T0, at(800))
    cases = [  # (永续, 闭合小时)：故意乱序，输出必须保持行序
        ("V/USDT:USDT", 748), ("1000X/USDT:USDT", 4), ("N/USDT:USDT", 748), ("1000X/USDT:USDT", 748), ("W/USDT:USDT", 748), ("U/USDT:USDT", 752),
    ]
    signals = pl.DataFrame({"symbol": [row[0] for row in cases], "close_time": stamps([row[1] for row in cases]), "score": [0.5] * len(cases)})
    outs = []
    for module in (csig, osig):  # 两个分支各自的实现
        bars = module.spot_delta_bars(spot_bars)
        out = module.add_spot_delta(signals, bars, matches)
        outs.append(out)
        assert out.columns == [*signals.columns, csig.SPOT_RATIO_COLUMN] and out.drop(csig.SPOT_RATIO_COLUMN).equals(signals)
        assert out[csig.SPOT_RATIO_COLUMN].to_list() == [pytest.approx(-0.2), None, None, pytest.approx(0.6), None, None]
        #  ^ V 已验证匹配且有现货柱      ^ 1 月没有已验证匹配   ^ 无现货交易对   ^ 1000X 匹配上       ^ 价格比越界   ^ 已匹配但该柱现货缺失
        empty = module.add_spot_delta(signals.filter(pl.lit(False)), bars, matches)
        assert empty.height == 0 and empty.columns == [*signals.columns, csig.SPOT_RATIO_COLUMN]
        assert module.add_spot_delta(signals, bars.filter(pl.lit(False)), matches)[csig.SPOT_RATIO_COLUMN].is_null().all()
        assert module.add_spot_delta(signals, bars, matches.filter(pl.lit(False)))[csig.SPOT_RATIO_COLUMN].is_null().all()
    assert outs[0].equals(outs[1])
    lookup = cp.spot_ratio_lookup(outs[0])
    assert lookup == {("1000X/USDT:USDT", int(at(748).timestamp() * 1000)): pytest.approx(0.6), ("V/USDT:USDT", int(at(748).timestamp() * 1000)): pytest.approx(-0.2)}
    assert cp.spot_ratio_lookup(signals.with_columns(pl.lit(None, dtype=pl.Float64).alias(csig.SPOT_RATIO_COLUMN))) == {}  # 现货列全是缺失


def cta_spot_run(ratio: float, *, long: bool = True, rules=None, n_hours: int = 60) -> cta.EngineResult:
    """单合约、价格恒定：第 4 小时一根向上突破（或向下突破）柱，信号柱上带给定现货失衡值。"""
    frame = signal_frame(CTA_SYM, [breakout(4, 101.0) if long else breakdown(4, 99.0)])
    frame = frame.with_columns(pl.lit(ratio, dtype=pl.Float64).alias(csig.SPOT_RATIO_COLUMN))
    return cta_run_frame(panel_from({SYM: flat(n_hours)}), frame, {T0: [SYM]}, T0, at(n_hours - 1), rules=rules)


@pytest.mark.parametrize("ratio, long, opened", [(0.3, True, True), (-0.3, True, False), (0.0, True, False), (float("nan"), True, False), (None, True, False),
                                                 (-0.3, False, True), (0.3, False, False), (0.0, False, False), (float("nan"), False, False)])
def test_06_spot_confirm_opens_only_when_the_spot_flow_has_the_trade_directions_sign(ratio, long: bool, opened: bool):
    result = cta_spot_run(ratio, long=long, rules=cta.RuleParams(require_spot_delta_confirm=True))
    assert result.entry_counts["n_candidates"] == 1 and result.entry_counts["n_blocked_spot"] == (0 if opened else 1)
    assert result.trades.height == (1 if opened else 0)
    if opened:
        assert (result.trades["side"][0], result.trades["entry_time"][0]) == (("long" if long else "short"), at(4))


def test_06_cta_engine_ignores_the_spot_column_when_the_switch_is_off_and_needs_it_when_on():
    for ratio in (0.3, -0.3, float("nan")):  # 开关关闭：信号表带不带现货列、取值是什么，账本与逐笔记录都逐位相同
        plain = cta_spot_run(ratio, rules=cta.RuleParams())  # 开关缺省关闭：即使带着现货列也视而不见
        with_column = cta_spot_run(ratio, rules=cta.RuleParams(require_spot_delta_confirm=False))
        assert "n_blocked_spot" not in plain.entry_counts and plain.entry_counts == with_column.entry_counts
        assert plain.trades.height == 1 and with_column.trades.height == 1
        assert plain.ledger.equals(with_column.ledger) and plain.trades.equals(with_column.trades)
    bare = signal_frame(CTA_SYM, [breakout(4, 101.0)])  # 没有现货列的信号表
    with pytest.raises(ValueError, match="require_spot_delta_confirm"):
        cta_run_frame(panel_from({SYM: flat(60)}), bare, {T0: [SYM]}, T0, at(59), rules=cta.RuleParams(require_spot_delta_confirm=True))
    with pytest.raises(ValueError, match="discrete"):  # 只在离散模式下实现
        cta.RuleParams(require_spot_delta_confirm=True, mode="continuous")
    assert not cta.RuleParams().require_spot_delta_confirm and not cu.SpotMatchParams().require  # 两个开关的缺省值都是关闭




def test_06_require_spot_match_is_an_eligibility_gate_applied_before_the_top_n_ranking():
    panel = universe_panel()
    target, following = month(2024, 1), month(2024, 2)
    plain = cu.monthly_pools(panel, target, target, POOL)
    assert [int(rank) for rank in plain["pool_rank"]] == list(range(1, POOL.top_n + 1)) and plain["symbol"][0] == "S00/USDT:USDT"
    late = [f"S{i:02d}/USDT:USDT" for i in (9, 10, 11)]  # 当月有已验证现货的只有成交额最小的三个：它们顶上来，名次从 1 重排
    gated = cu.monthly_pools(panel, target, target, POOL, allowed={target: late})
    assert gated.select("pool_rank", "symbol").rows() == [(1, "S09/USDT:USDT"), (2, "S10/USDT:USDT"), (3, "S11/USDT:USDT")]
    snapshot = cu.monthly_pool(panel, target, POOL)  # 不带名单的截面：S09 ~ S11 原本排在第 10 / 11 / 12 名
    assert snapshot.filter(pl.col("symbol").is_in(late)).select("symbol", "pool_rank").sort("symbol").rows() == [
        ("S09/USDT:USDT", 10), ("S10/USDT:USDT", 11), ("S11/USDT:USDT", 12),
    ]
    both = cu.monthly_pools(panel, target, following, POOL, allowed={target: late})  # 2 月没有已验证匹配的合约：该月币池为空
    assert both.filter(pl.col("month_start") == target).equals(gated) and both.filter(pl.col("month_start") == following).height == 0
    full = cu.monthly_pools(panel, target, following, POOL, allowed={target: late, following: late[::-1]})  # 名单顺序无关：名次仍按 ADV 降序
    assert full.filter(pl.col("month_start") == following).select("pool_rank", "symbol").rows() == gated.select("pool_rank", "symbol").rows()
    assert cu.monthly_pools(panel, target, target, POOL, allowed={target: []}).height == 0  # 当月一个都没有 → 币池为空
    assert cu.monthly_pools(panel, target, target, POOL, allowed={}).height == 0
    assert cu.monthly_pools(panel, target, target, POOL, allowed=None).equals(plain)


# --------------------------------------------------------------------------------------
# 合成面板上的完整链路（C1 / S0 / S1 共用同一份永续与一一对应的现货）
# --------------------------------------------------------------------------------------
def smoke_params(config: str, perp: pl.DataFrame) -> Any:
    """与各实验脚本 ``--smoke-test`` 相同的窗口替换：合成面板起点 + 预热天数 = 样本外起点。"""
    params = load(config)
    first, last = perp["timestamp"].min(), perp["timestamp"].max()
    return replace(params, panel_start=first, panel_end=last, oos_start=first + dt.timedelta(days=params.smoke_warmup_days), oos_end=last)


def cta_level(inputs, params) -> Any:
    """基准成本档的一遍完整账本（与 ``cp._evaluate_levels`` 同一入口）。"""
    return cp._run_level(inputs.bars, inputs.btc_bars, inputs.signals, inputs.members, inputs.btc_ret, params, params.cost.fee_one_way)


@pytest.fixture(scope="module")
def cta_world() -> SimpleNamespace:
    c1 = load(C1_CONFIG)
    perp = make_synthetic_panel(n_symbols=cp.SMOKE_SYMBOLS, n_hours=24 * (c1.smoke_warmup_days + cp.SMOKE_OOS_DAYS), seed=c1.seed)
    spot = cu.make_synthetic_spot(perp, seed=c1.seed)
    world = SimpleNamespace(perp=perp, spot=spot)
    for name, config in (("c1", C1_CONFIG), ("s0", S0_CONFIG), ("s1", S1_CONFIG)):
        params = smoke_params(config, perp)
        inputs = cp.prepare_cta_inputs(perp, params, spot=spot if cp.spot_used(params) else None)
        setattr(world, name, SimpleNamespace(params=params, inputs=inputs, level=cta_level(inputs, params)))
    return world


@pytest.mark.slow
def test_06_switches_off_by_default_leave_c1_bit_for_bit_unchanged(cta_world):
    c1, s0, s1 = cta_world.c1, cta_world.s0, cta_world.s1
    assert not cp.spot_used(c1.params) and c1.params.spot_match == cu.SpotMatchParams() and c1.params.spot_panel_dir is None
    assert not c1.params.rules.require_spot_delta_confirm and cp.spot_used(s0.params) and cp.spot_used(s1.params)
    assert csig.SPOT_RATIO_COLUMN not in c1.inputs.signals.columns and c1.inputs.spot_matches is None
    # 开关关闭时即使塞给它现货面板也不读：币池、信号表、行情与匹配表逐位相同，账本、逐笔记录与止损线逐元素相同
    fed = cp.prepare_cta_inputs(cta_world.perp, c1.params, spot=cta_world.spot)
    assert fed.pools.equals(c1.inputs.pools) and fed.members == c1.inputs.members and fed.spot_matches is None
    assert fed.signals.equals(c1.inputs.signals) and csig.SPOT_RATIO_COLUMN not in fed.signals.columns
    level = cta_level(fed, c1.params)
    assert_identical(level.result.ledger, c1.level.result.ledger)
    assert_identical(level.result.trades, c1.level.result.trades)
    assert_identical(level.result.stops, c1.level.result.stops)
    np.testing.assert_array_equal(level.result.equity, c1.level.result.equity)
    assert level.metrics == c1.level.metrics and level.result.entry_counts == c1.level.result.entry_counts
    assert "n_blocked_spot" not in level.result.entry_counts
    # 解析后的参数快照里没有阶段八的任何键（已入库的 config_snapshot.yaml 逐字节不变）
    resolved = cp.prune_optional(cp._yamlable(dataclasses.asdict(c1.params)))
    assert "spot_match" not in resolved and "spot_panel_dir" not in resolved and "require_spot_delta_confirm" not in resolved["rules"]
    assert "require_spot_match" not in resolved["universe"] and not any(key.startswith("spot_ratio") for key in resolved["universe"])
    # 三份配置只在现货开关与名称上不同：样本外窗口、成本、定仓、引擎与信号参数完全一致
    for other in (s0, s1):
        mine, theirs = c1.params, other.params
        assert (theirs.oos_start, theirs.oos_end, theirs.seed) == (mine.oos_start, mine.oos_end, mine.seed)
        assert (theirs.cost, theirs.sizing, theirs.engine, theirs.signals, theirs.universe) == (mine.cost, mine.sizing, mine.engine, mine.signals, mine.universe)
    assert replace(s1.params.rules, require_spot_delta_confirm=False) == c1.params.rules
    assert s0.params.rules == c1.params.rules and s0.params.spot_match == s1.params.spot_match
    assert set(config_differences(S0_CONFIG, S1_CONFIG)) == {"run.name", "rules.require_spot_delta_confirm"}
    assert set(config_differences(C1_CONFIG, S0_CONFIG)) == {
        "run.name", "data.spot_panel_dir", "universe.require_spot_match", "universe.spot_ratio_min", "universe.spot_ratio_max", "universe.spot_ratio_window_bars",
        "rules.require_spot_delta_confirm",
    }


@pytest.mark.slow
def test_06_spot_flow_audit_groups_closed_trades_by_the_spot_flow_on_their_own_signal_bar(cta_world):
    s0 = cta_world.s0
    trades, lookup = s0.level.result.trades, cp.spot_ratio_lookup(s0.inputs.signals)
    closed = cp.closed_trades(trades)
    audit = cp.spot_flow_audit(trades, s0.inputs, s0.params, n_blocked_spot=3)
    assert closed.height > 0 and audit["n_trades"] == closed.height and audit["n_blocked_spot"] == 3
    # 独立重算：每笔已平仓交易只看自己开仓信号柱上的现货失衡；与交易方向同号才是「现货同向确认组」
    rows = [(trade, lookup.get((trade["symbol"], int(trade["signal_time"].timestamp() * 1000)))) for trade in closed.iter_rows(named=True)]
    flags = [ratio is not None and (1.0 if trade["side"] == cta.LONG else -1.0) * ratio > 0.0 for trade, ratio in rows]
    assert (audit["require_spot_match"], audit["require_spot_delta_confirm"]) == (True, False)
    for name, keep in (("confirmed", True), ("perp_only", False)):
        group = [trade for (trade, _), flag in zip(rows, flags, strict=True) if flag == keep]
        nets, report = [trade["net_pnl"] for trade in group], audit[name]
        assert report["n_trades"] == len(group) and report["sum_net_pnl"] == pytest.approx(sum(nets), rel=1e-12)
        assert report["exit_share_stop"] == pytest.approx(sum(trade["exit_reason"] == cta.EXIT_STOP for trade in group) / len(group))
        assert report["win_rate"] == pytest.approx(sum(net > 0.0 for net in nets) / len(nets))
        assert report["profit_factor"] == pytest.approx(sum(net for net in nets if net > 0.0) / abs(sum(net for net in nets if net <= 0.0)))
        assert 0 < report["n_forward"] <= len(group) and report["avg_forward_net_return"] is not None
    assert audit["confirmed"]["n_trades"] + audit["perp_only"]["n_trades"] == audit["n_trades"] > 0
    missing = [1 for (trade, ratio), flag in zip(rows, flags, strict=True) if not flag and ratio is None]
    assert audit["n_perp_only_missing_spot"] == len(missing) <= audit["perp_only"]["n_trades"]
    # 前 5% 大盈利交易（笔数向上取整）里落在确认组的比例：按笔数计，不看金额
    order = sorted(range(len(rows)), key=lambda index: -rows[index][0]["net_pnl"])
    top = order[: math.ceil(cp.TOP_PROFIT_SHARE * len(rows))]
    killed = [rows[index][0]["net_pnl"] for index in top if not flags[index]]
    total = sum(trade["net_pnl"] for trade, _ in rows)
    assert audit["top_profit_share"] == 0.05 and audit["n_top_profit"] == len(top) == math.ceil(0.05 * len(rows))
    assert audit["n_top_profit_confirmed"] == len(top) - len(killed) and len(top) >= 1
    assert audit["top_profit_retention"] == pytest.approx((len(top) - len(killed)) / len(top))
    assert audit["top_profit_killed_net_pnl"] == pytest.approx(sum(killed), rel=1e-12, abs=1e-15)
    if killed and total > 0.0:
        assert audit["top_profit_killed_share_of_net"] == pytest.approx(sum(killed) / total, rel=1e-12)
    else:
        assert audit["top_profit_killed_share_of_net"] is None
    # 币池信号柱上的现货覆盖率与匹配表诊断
    members = sorted({symbol for group in s0.inputs.members.values() for symbol in group})
    window = pl.col("symbol").is_in(members) & (pl.col("close_time") >= s0.params.oos_start) & (pl.col("close_time") <= s0.params.oos_end)
    bars = s0.inputs.signals.filter(window)
    with_spot = bars.filter(pl.col(csig.SPOT_RATIO_COLUMN).is_not_null() & pl.col(csig.SPOT_RATIO_COLUMN).is_not_nan())
    assert audit["n_signal_bars"] == bars.height > 0 and audit["signal_bar_coverage"] == with_spot.height / bars.height
    assert audit["match"]["n_pairs"] == s0.inputs.spot_matches.filter(pl.col("matched")).height > 0
    assert audit["match"]["n_multiplier_pairs"] == 0 and audit["match"]["n_symbols"] == s0.inputs.spot_matches["symbol"].n_unique()
    assert (audit["pool"]["n_symbols"], audit["pool"]["size_max"], audit["pool"]["size_min"]) == (
        len(members), max(map(len, s0.inputs.members.values())), min(map(len, s0.inputs.members.values())))


# ======================================================================================
# 五、#08：BTC / ETH 大盘择时（M1）与现货承接选币（M2）
# ======================================================================================
def timing_world(n_hours: int = 80) -> dict[str, dict[int, tuple]]:
    return {symbol: flat(n_hours) for symbol in (SYM, OTHER, BTC, ETH)}


def quiet_bars(n_hours: int, *symbols, start: int = 4) -> list[dict]:
    """每个 4H 决策点一根既不触发任何信号、也不触发多单止盈的柱（价格 100、EMA 101、ATR 2）。"""
    return [oi_sig(hour, symbol=symbol) for hour in range(start, n_hours, 4) for symbol in symbols]


def timing_run(frame: pl.DataFrame, bars=None, *, n_hours: int = 80, rules=None, sizing=None, pools=None) -> ob.OiResult:
    """M1 模式的独立账本回放：当月币池缺省只有两个山寨币，BTC / ETH 不在币池里（行情与信号柱都在）。"""
    rules = rules or ob.OiRules(allow_short=False, timing_mode=ob.BTC_ETH_BREADTH)
    return oi_run_frame(n_hours, frame, bars or timing_world(n_hours), rules=rules, sizing=sizing, pools=pools or {T0: [SYM, OTHER]})


def test_08_timing_mode_buys_btc_and_eth_only_when_two_alts_flash_a_liquidation_flush_at_once():
    flush = [oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL)]
    result = timing_run(oi_signals([*flush, *quiet_bars(80, BTC, ETH)]))
    columns = ("symbol", "side", "mechanism", "entry_time", "exit_time", "exit_reason", "holding_hours")
    assert result.trades.select(columns).sort("symbol").rows() == [
        (BTC, "long", ob.MECH_TIMING, at(4), at(76), ob.EXIT_TIME, 72.0), (ETH, "long", ob.MECH_TIMING, at(4), at(76), ob.EXIT_TIME, 72.0),
    ]
    assert result.trades.sort("symbol")["weight"].to_list() == pytest.approx([0.12, 0.12])  # 各按自己这根柱的 ATR 定仓：0.6% / (2.5 × 2%)
    assert result.trades.sort("symbol")["pool_rank"].to_list() == [3, 4]  # 不在币池里：币池人数 + 名单内序号
    assert result.trades.sort("symbol")["stop_initial"].to_list() == [95.0, 95.0]
    assert (result.counts["n_timing_triggers"], result.counts["max_timing_breadth"], result.counts["n_signal_long"]) == (1, 2, 2)
    assert result.counts["n_blocked_cooldown"] == 0 and result.counts["max_positions_held"] == 2 and result.counts["n_exit_time"] == 2
    # 只有一个山寨币出信号（广度 1 < 2）：本决策点一笔都不开，山寨币上从头到尾都不开
    alone = timing_run(oi_signals([flush[0], *quiet_bars(80, BTC, ETH)]))
    assert alone.trades.height == 0 and (alone.counts["n_timing_triggers"], alone.counts["max_timing_breadth"], alone.counts["n_signal_long"]) == (0, 1, 0)
    none = timing_run(oi_signals(quiet_bars(80, SYM, OTHER, BTC, ETH)))
    assert none.trades.height == 0 and (none.counts["n_timing_triggers"], none.counts["max_timing_breadth"]) == (0, 0)
    # 广度只数「当月币池内」的信号：币池外的合约出了信号不算
    outside = timing_run(oi_signals([oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=ETH, **LONG_SIGNAL), *quiet_bars(80, BTC)]), pools={T0: [SYM]})
    assert outside.trades.height == 0 and outside.counts["max_timing_breadth"] == 1


def test_08_timing_trades_use_their_own_bar_for_sizing_stop_and_take_profit_and_the_wider_single_cap():
    bars = timing_world(80)
    bars[BTC][8] = (101.5, 101.5, 101.5, 101.5, 0.0)
    rows = [oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(80, ETH)]
    rows += [dict(row, atr_20=0.5, atr_pct=0.005) if row["close_time"] == at(4) else row for row in quiet_bars(80, BTC) if row["close_time"] != at(8)]
    rows.append(oi_sig(8, symbol=BTC, close=102.0, ema_20=101.0))  # BTC 第 8 小时收盘站上自己的 EMA20 → 下一小时开盘止盈
    result = timing_run(oi_signals(rows), bars)
    btc, eth = (result.trades.filter(pl.col("symbol") == symbol).row(0, named=True) for symbol in (BTC, ETH))
    assert btc["weight"] == pytest.approx(0.30) and eth["weight"] == pytest.approx(0.12)  # 0.6% / (2.5 × 0.5%) = 48% → 择时上限 30%
    assert (btc["atr_signal"], btc["stop_initial"]) == (0.5, 98.75) and (eth["atr_signal"], eth["stop_initial"]) == (2.0, 95.0)
    assert (btc["exit_time"], btc["exit_price"], btc["exit_reason"]) == (at(8), 101.5, ob.EXIT_TP) and (eth["exit_time"], eth["exit_reason"]) == (at(76), ob.EXIT_TIME)
    assert btc["fee_exit"] == pytest.approx(btc["qty"] * 101.5 * FEE, rel=1e-15) and btc["net_pnl"] > 0
    # 单币上限是择时专用参数：把名单缩到一个合约、把上限调低，定仓随之被封顶；总杠杆上限照旧
    rules = ob.OiRules(allow_short=False, timing_mode=ob.BTC_ETH_BREADTH, timing_symbols=(BTC,), timing_max_single_weight=0.20)
    only = timing_run(oi_signals([oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(80, BTC, ETH)]), rules=rules)
    assert only.trades.select("symbol", "weight").rows() == [(BTC, pytest.approx(0.12))]
    cut = timing_run(oi_signals([oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(80, BTC, ETH)]), sizing=ob.OiSizing(max_gross_leverage=0.15))
    assert cut.trades.sort("symbol").select("symbol", "weight").rows() == [(BTC, pytest.approx(0.12)), (ETH, pytest.approx(0.03))]
    # 名单里某个合约此刻没有闭合的柱（缺线）：跳过它，另一个照开
    missing = timing_run(oi_signals([oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(80, BTC)]))
    assert missing.trades.select("symbol").rows() == [(BTC,)] and missing.counts["n_signal_long"] == 1


def test_08_breadth_counts_signals_regardless_of_positions_and_cooldown_still_applies_to_timing_trades():
    n = 112  # 4H 决策点在 0 / 4 / 8 … 小时；留足第二次建仓后的 72 小时时间止损
    bars = timing_world(n)
    bars[BTC][5] = (100.0, 100.0, 94.0, 99.0, 0.0)  # BTC 建仓当小时跌破 95 的硬止损线
    base = [oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(n, BTC, ETH)]
    again = [oi_sig(28, **LONG_SIGNAL), oi_sig(28, symbol=OTHER, **LONG_SIGNAL)]  # 止损后 23 小时又一次同步出清
    result = timing_run(oi_signals([*base, *again]), bars, n_hours=n)
    btc, eth = (result.trades.filter(pl.col("symbol") == symbol).row(0, named=True) for symbol in (BTC, ETH))
    assert result.trades.height == 2 and (btc["exit_time"], btc["exit_price"], btc["exit_reason"]) == (at(5), 95.0, ob.EXIT_STOP)
    assert (eth["exit_time"], eth["exit_reason"]) == (at(76), ob.EXIT_TIME)
    # 第二次触发照常计数（广度只看信号，不论是否已持仓、是否在冷静期）；ETH 已持仓、BTC 还在同向冷静期里：都不再开
    assert (result.counts["n_timing_triggers"], result.counts["max_timing_breadth"], result.counts["n_blocked_cooldown"]) == (2, 2, 1)
    assert result.counts["n_signal_long"] == 3 and result.counts["n_exit_stop"] == 1 and result.counts["n_exit_time"] == 1
    # 冷静期（止损后 6 根柱 = 24 小时）过了之后的下一个决策点再触发：BTC 重新可开，ETH 仍持仓不动
    later = timing_run(oi_signals([*base, oi_sig(32, **LONG_SIGNAL), oi_sig(32, symbol=OTHER, **LONG_SIGNAL)]), bars, n_hours=n)
    assert (later.counts["n_timing_triggers"], later.counts["n_blocked_cooldown"]) == (2, 0)
    assert later.trades.filter(pl.col("symbol") == BTC).select("entry_time", "exit_time", "exit_reason").rows() == [(at(4), at(5), ob.EXIT_STOP), (at(32), at(104), ob.EXIT_TIME)]
    assert later.trades.height == 3 and later.counts["max_positions_held"] == 2
    for bad in ({"timing_mode": "btc"}, {"timing_mode": ob.BTC_ETH_BREADTH, "require_spot_absorb": True}, {"timing_symbols": ()},
                {"timing_symbols": (BTC, BTC)}, {"timing_min_breadth": 0}, {"timing_max_single_weight": 0.0}):
        with pytest.raises(ValueError):
            ob.OiRules(**bad)


def absorb_run(ratio, *, short: bool = False, rules=None) -> ob.OiResult:
    """OTHER 在第 4 小时出一根机制 A（或机制 B）信号柱，柱上带给定的现货失衡值；SYM / OTHER 都在币池里。"""
    frame = oi_signals([oi_sig(4, symbol=OTHER, **(SHORT_SIGNAL if short else LONG_SIGNAL))])
    frame = frame.with_columns(pl.lit(ratio, dtype=pl.Float64).alias(osig.SPOT_RATIO_COLUMN))
    bars, pools = {SYM: flat(60), OTHER: flat(60)}, {T0: [SYM, OTHER]}
    return oi_run_frame(60, frame, bars, rules=rules or ob.OiRules(require_spot_absorb=True), pools=pools)


@pytest.mark.parametrize("ratio, short, opened, missing", [
    (0.1, False, True, False), (-0.1, False, False, False), (0.0, False, False, False), (float("nan"), False, False, True), (None, False, False, True),
    (-0.1, True, True, False), (0.1, True, True, False), (float("nan"), True, True, False),
])
def test_08_spot_absorb_blocks_only_long_signals_whose_spot_flow_is_not_strictly_positive(ratio, short: bool, opened: bool, missing: bool):
    result = absorb_run(ratio, short=short)
    counts = result.counts
    assert counts["n_signal_short" if short else "n_signal_long"] == 1  # 信号先计数，现货承接过滤在其后
    assert counts["n_blocked_spot_absorb"] == (0 if opened else 1) and counts["n_blocked_spot_missing"] == (1 if missing else 0)
    assert result.trades.height == (1 if opened else 0)
    if opened:
        trade = result.trades.row(0, named=True)
        assert (trade["side"], trade["mechanism"], trade["entry_time"], trade["entry_price"]) == (
            "short" if short else "long", ob.MECH_SHORT if short else ob.MECH_LONG, at(4), 100.0,
        )


def test_08_oi_engine_ignores_the_spot_column_when_the_switch_is_off_and_needs_it_when_on():
    bare = absorb_run(float("nan"), rules=ob.OiRules())  # 开关缺省关闭：信号表带着全缺失的现货列也照常开仓
    assert bare.trades.height == 1 and "n_blocked_spot_absorb" not in bare.counts and "n_blocked_spot_missing" not in bare.counts
    for ratio in (0.1, -0.1, 0.0, float("nan"), None):
        fed = absorb_run(ratio, rules=ob.OiRules(require_spot_absorb=False))
        assert fed.counts == bare.counts and fed.ledger.equals(bare.ledger) and fed.trades.equals(bare.trades)
    with pytest.raises(ValueError, match="require_spot_absorb"):  # 开关打开却没给现货列
        oi_run_frame(60, oi_signals([oi_sig(4, symbol=OTHER, **LONG_SIGNAL)]), {SYM: flat(60), OTHER: flat(60)}, rules=ob.OiRules(require_spot_absorb=True), pools={T0: [SYM, OTHER]})
    assert not ob.OiRules().require_spot_absorb and ob.OiRules().timing_mode == ob.PER_COIN  # 两个开关的缺省值都是关闭
    assert (ou.SpotMatchParams().ratio_min, ou.SpotMatchParams().ratio_max, ou.SpotMatchParams().window_bars) == (0.85, 1.15, 720)  # 规格书 2.2 的锁定值
    # 默认（逐币）模式下即便给了择时名单也完全不用：与 O2 的规则逐项相同
    assert ob.OiRules(allow_short=False, timing_symbols=(BTC,), timing_min_breadth=1).timing_mode == ob.PER_COIN


# --------------------------------------------------------------------------------------
# 合成行情上的完整链路（O2 / M1 / M2 共用同一份永续、metrics 与一一对应的现货）
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def oi_world() -> SimpleNamespace:
    o2 = load(O2_CONFIG)
    perp = make_synthetic_panel(n_symbols=ov.SMOKE_SYMBOLS, n_hours=24 * (o2.smoke_warmup_days + ov.SMOKE_OOS_DAYS), seed=o2.seed)
    perp = perp.with_columns((pl.col("quote_volume") * ov.SMOKE_VOLUME_SCALE).alias("quote_volume"))
    metrics = md.make_synthetic_metrics(perp, seed=o2.seed, coupling=ov.SMOKE_METRICS_COUPLING, decay=ov.SMOKE_METRICS_DECAY)
    spot = ou.make_synthetic_spot(perp, seed=o2.seed)
    world = SimpleNamespace(perp=perp, metrics=metrics, spot=spot)
    for name, config in (("o2", O2_CONFIG), ("m1", M1_CONFIG), ("m2", M2_CONFIG)):
        params = smoke_params(config, perp)
        inputs = ov.prepare_oi_inputs(perp, metrics, params, spot=spot if ov.spot_used(params) else None)
        result = ob.run_oi_backtest(inputs.bars, inputs.signals, inputs.pools, params.rules, params.sizing, params.engine, FEE)
        setattr(world, name, SimpleNamespace(params=params, inputs=inputs, result=result))
    return world


@pytest.mark.slow
def test_08_switches_off_by_default_leave_o2_bit_for_bit_unchanged(oi_world):
    o2, m1, m2 = oi_world.o2, oi_world.m1, oi_world.m2
    assert not ov.spot_used(o2.params) and not ov.timing_used(o2.params) and o2.params.spot_panel_dir is None
    assert o2.params.rules == ob.OiRules(allow_short=False) and o2.params.spot_match == ou.SpotMatchParams()
    assert osig.SPOT_RATIO_COLUMN not in o2.inputs.signals.columns and o2.inputs.spot_matches is None
    # 开关关闭时即使塞给它现货面板也不读：币池、信号表、逐小时账本、逐笔记录与计数逐位相同
    fed = ov.prepare_oi_inputs(oi_world.perp, oi_world.metrics, o2.params, spot=oi_world.spot)
    assert fed.universes.equals(o2.inputs.universes) and fed.pools == o2.inputs.pools and fed.spot_matches is None
    assert fed.signals.equals(o2.inputs.signals) and osig.SPOT_RATIO_COLUMN not in fed.signals.columns
    assert fed.bars.symbols == o2.inputs.bars.symbols
    result = ob.run_oi_backtest(fed.bars, fed.signals, fed.pools, o2.params.rules, o2.params.sizing, o2.params.engine, FEE)
    assert_identical(result.ledger, o2.result.ledger)
    assert_identical(result.trades, o2.result.trades)
    assert_identical(result.vol_history, o2.result.vol_history)
    np.testing.assert_array_equal(result.equity, o2.result.equity)
    assert result.counts == o2.result.counts and o2.result.trades.height > 0
    assert not {"n_blocked_spot_absorb", "n_blocked_spot_missing", "n_timing_triggers", "max_timing_breadth"} & set(o2.result.counts)
    # 解析后的参数快照里没有阶段八的任何键（已入库的 config_snapshot.yaml 逐字节不变）
    resolved = ov.resolved_params(o2.params)
    assert not {"timing_mode", "timing_symbols", "timing_min_breadth", "timing_max_single_weight", "require_spot_absorb"} & set(resolved["rules"])
    assert "spot_panel_dir" not in resolved and "spot_match" not in resolved
    # 三份配置只在开关上不同：样本外窗口、成本、定仓、引擎、信号与币池口径完全一致
    for other in (m1, m2):
        mine, theirs = o2.params, other.params
        assert (theirs.oos_start, theirs.oos_end, theirs.seed, theirs.cost, theirs.sizing, theirs.engine, theirs.signals, theirs.universe) == (
            mine.oos_start, mine.oos_end, mine.seed, mine.cost, mine.sizing, mine.engine, mine.signals, mine.universe,
        )
    assert replace(m1.params.rules, timing_mode=ob.PER_COIN) == o2.params.rules and m1.params.spot_match == o2.params.spot_match
    assert replace(m2.params.rules, require_spot_absorb=False) == o2.params.rules and m2.params.spot_match == ou.SpotMatchParams()
    assert set(config_differences(O2_CONFIG, M1_CONFIG)) == {"run.name", "rules.timing_mode", "rules.timing_symbols", "rules.timing_min_breadth", "rules.timing_max_single_weight"}
    assert set(config_differences(O2_CONFIG, M2_CONFIG)) == {"run.name", "data.spot_panel_dir", "rules.require_spot_absorb", "universe.spot_ratio_min", "universe.spot_ratio_max", "universe.spot_ratio_window_bars"}
    assert m1.params.rules.timing_symbols == (BTC, ETH) and (m1.params.rules.timing_min_breadth, m1.params.rules.timing_max_single_weight) == (2, 0.30)
    # 开关打开却没给现货：明确报错
    with pytest.raises(ValueError, match="require_spot_absorb"):
        ov.prepare_oi_inputs(oi_world.perp, oi_world.metrics, m2.params, spot=None)


# ======================================================================================
# 六、零前视：三个截断点的未来扰动（S1 / M1 / M2，误差为 0）
# ======================================================================================
P8_CUTOFFS = [(30, 0), (60, 1), (90, 2)]


def tamper_spot(spot: pl.DataFrame, cutoff: dt.datetime, seed: int) -> pl.DataFrame:
    """随机篡改 ``timestamp >= cutoff`` 的全部现货 1H K 线（价格、成交额、主动买入占比），并把行序倒过来（读者不得依赖行序）。"""
    rng = np.random.default_rng(seed)
    future = (spot["timestamp"] >= cutoff).to_numpy()
    n = int(future.sum())
    price, quote = np.ones(spot.height), np.ones(spot.height)
    price[future], quote[future] = np.exp(rng.normal(0.0, 0.3, size=n)), np.exp(rng.normal(0.0, 1.0, size=n))
    share = spot["taker_buy_quote_volume"].to_numpy() / spot["quote_volume"].to_numpy()
    share[future] = rng.uniform(0.0, 1.0, size=n)
    out = spot.with_columns([(pl.col(name) * pl.Series(price)).alias(name) for name in ("open", "high", "low", "close")])
    out = out.with_columns((pl.col("quote_volume") * pl.Series(quote)).alias("quote_volume"))
    out = out.with_columns(pl.Series("taker_buy_quote_volume", out["quote_volume"].to_numpy() * share))
    return out.sort(["spot_symbol", "timestamp"], descending=[True, True])


def assert_bars_equal(before, after, first: int) -> None:
    """行情数组在第一根被篡改的 K 线之前逐元素相同（含 NaN 的位置）。"""
    assert before.symbols == after.symbols and before.start == after.start
    for name in ("open", "high", "low", "close", "funding"):
        np.testing.assert_array_equal(getattr(after, name)[:, :first], getattr(before, name)[:, :first], err_msg=name)


def assert_trades_equal(before: pl.DataFrame, after: pl.DataFrame, cutoff: dt.datetime, at_least: int) -> None:
    """在第一根被篡改的 K 线之前已了结的整条记录不变。"""
    done = pl.col("exit_time") < cutoff + HOUR
    assert before.filter(done).height >= at_least
    order = [name for name in ("symbol", "entry_time") if name in before.columns]
    assert_identical(before.filter(done).sort(order), after.filter(done).sort(order))


@pytest.mark.parametrize("cutoff_day, seed", P8_CUTOFFS)
@pytest.mark.slow
def test_zero_lookahead_s1_spot_confirm(cta_world, cutoff_day: int, seed: int):
    s1 = cta_world.s1
    cutoff = s1.params.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H 决策点或月初上
    perp, _ = tamper(cta_world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    spot = tamper_spot(cta_world.spot, cutoff + HOUR, seed + 7)  # 以及现货
    inputs = cp.prepare_cta_inputs(perp, s1.params, spot=spot)
    level = cta_level(inputs, s1.params)
    base, base_level = s1.inputs, s1.level
    first = int((cutoff + HOUR - base.bars.start) / HOUR)
    # 1) 币池与逐月匹配表：cutoff 所在月及之前的月初截面不变
    stamp = pl.col("month_start") <= cutoff
    assert inputs.pools.filter(stamp).equals(base.pools.filter(stamp))
    assert inputs.spot_matches.filter(stamp).equals(base.spot_matches.filter(stamp))
    # 2) 信号：cutoff 及之前闭合的 4H 柱（含表尾的现货列与缺失位置）逐元素相同；之后的确实变了
    shut = pl.col("close_time") <= cutoff
    assert_identical(base.signals.filter(shut), inputs.signals.filter(shut))
    assert inputs.signals.height == base.signals.height and inputs.signals.columns == base.signals.columns
    later = pl.col("close_time") >= cutoff + 4 * HOUR
    assert not inputs.signals.filter(later).equals(base.signals.filter(later))
    assert not inputs.signals.filter(later).drop(csig.SPOT_RATIO_COLUMN).equals(base.signals.filter(later).drop(csig.SPOT_RATIO_COLUMN))
    # 3) 行情与 4) 账本：cutoff 及之前每个小时逐元素不变（误差为 0）
    assert_bars_equal(base.bars, inputs.bars, first)
    kept = pl.col("timestamp") <= cutoff
    assert level.result.ledger.filter(kept).height == first
    assert_identical(base_level.result.ledger.filter(kept), level.result.ledger.filter(kept))
    # 5) 已了结的整条记录
    assert_trades_equal(base_level.result.trades, level.result.trades, cutoff, at_least=3)


def assert_oi_zero_lookahead(base, shocked, cutoff: dt.datetime, *, at_least: int) -> None:
    before, after = base.inputs, shocked.inputs
    first = int((cutoff + HOUR - before.bars.start) / HOUR)
    stamp = pl.col("month_start") <= cutoff
    # 1) 币池（与逐月匹配表）：cutoff 所在月及之前的月初截面不变
    assert after.universes.filter(stamp).equals(before.universes.filter(stamp))
    assert {key: value for key, value in after.pools.items() if key <= cutoff} == {key: value for key, value in before.pools.items() if key <= cutoff}
    if before.spot_matches is not None:
        assert after.spot_matches.filter(stamp).equals(before.spot_matches.filter(stamp))
    # 2) 信号：cutoff 及之前闭合的 4H 柱（含表尾的现货列与缺失位置）逐元素相同；之后的确实变了
    shut = pl.col("close_time") <= cutoff
    assert_identical(before.signals.filter(shut), after.signals.filter(shut))
    assert before.signals.height == after.signals.height and before.signals.columns == after.signals.columns
    later = pl.col("close_time") >= cutoff + 4 * HOUR
    assert not before.signals.filter(later).equals(after.signals.filter(later))
    # 3) 行情与 4) 账本：cutoff 及之前每个小时逐元素不变（误差为 0）
    assert_bars_equal(before.bars, after.bars, first)
    kept = pl.col("timestamp") <= cutoff
    assert shocked.result.ledger.filter(kept).height == first
    assert_identical(base.result.ledger.filter(kept), shocked.result.ledger.filter(kept))
    # 5) 已了结的整条记录
    assert_trades_equal(base.result.trades, shocked.result.trades, cutoff, at_least=at_least)


@pytest.mark.parametrize("cutoff_day, seed", P8_CUTOFFS)
@pytest.mark.parametrize("name", ["m1", "m2"])
@pytest.mark.slow
def test_zero_lookahead_m1_timing_and_m2_spot_absorb(oi_world, name: str, cutoff_day: int, seed: int):
    base = getattr(oi_world, name)
    cutoff = base.params.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H 决策点或月初上
    perp, _ = tamper(oi_world.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    metrics = tamper_metrics(oi_world.metrics, cutoff + HOUR, seed + 100)  # 以及 metrics
    spot = None if not ov.spot_used(base.params) else tamper_spot(oi_world.spot, cutoff + HOUR, seed + 7)  # 以及现货（M2）
    params = base.params
    inputs = ov.prepare_oi_inputs(perp, metrics, params, spot=spot)
    result = ob.run_oi_backtest(inputs.bars, inputs.signals, inputs.pools, params.rules, params.sizing, params.engine, FEE)
    assert_oi_zero_lookahead(base, SimpleNamespace(inputs=inputs, result=result), cutoff, at_least=3 if name == "m2" and cutoff_day >= 60 else 0)  # 合成行情里 M2 的前 3 笔在第 40 ~ 58 天了结


def test_zero_lookahead_m1_timing_trades_on_a_hand_built_market():
    n = 112
    bars = timing_world(n)
    bars[BTC][5] = (100.0, 100.0, 94.0, 99.0, 0.0)
    rows = [oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(n, BTC, ETH),
            oi_sig(60, **LONG_SIGNAL), oi_sig(60, symbol=OTHER, **LONG_SIGNAL)]
    base = timing_run(oi_signals(rows), bars, n_hours=n)
    assert base.trades.select("symbol", "entry_time", "exit_reason").rows() == [(BTC, at(4), ob.EXIT_STOP), (ETH, at(4), ob.EXIT_TIME), (BTC, at(60), ob.EXIT_OPEN)]
    cutoff = at(33)  # 不是决策点：之后每一根 K 线的价格与资金费率全部改掉
    shocked = {
        symbol: {hour: ((o * 1.5, h * 1.6, low * 1.4, c * 1.3, 0.001) if at(hour) >= cutoff + HOUR else (o, h, low, c, f)) for hour, (o, h, low, c, f) in book.items()}
        for symbol, book in bars.items()
    }
    after = timing_run(oi_signals(rows), shocked, n_hours=n)
    assert_bars_equal(ob.build_oi_bars(panel_from(bars), sorted(bars), T0, at(n - 1)), ob.build_oi_bars(panel_from(shocked), sorted(bars), T0, at(n - 1)), 34)
    kept = pl.col("timestamp") <= cutoff
    assert after.ledger.filter(kept).height == 34
    assert_identical(base.ledger.filter(kept), after.ledger.filter(kept))
    done = pl.col("exit_time") < cutoff + HOUR
    assert base.trades.filter(done).height == 1  # BTC 的止损单在 cutoff 之前已了结：整条记录不变
    assert_identical(base.trades.filter(done), after.trades.filter(done))
    assert after.trades.height == 3  # 信号是给定的：cutoff 之后的改价只改之后的成交价、止损触发与损益


def test_06_spot_ratio_does_not_depend_on_the_row_order_of_the_spot_panel():
    spot = cu.make_synthetic_spot(make_synthetic_panel(n_symbols=8, n_hours=24 * 10, seed=3), seed=3)
    base = csig.spot_delta_bars(spot)
    assert base.height > 100
    for frame in (  # 浮点求和与行序有关：聚合前先排成规范顺序，结果逐位相同
        spot.sort(["spot_symbol", "timestamp"], descending=[True, True]), spot.sort(["timestamp", "spot_symbol"]), spot.sample(fraction=1.0, shuffle=True, seed=5),
    ):
        assert csig.spot_delta_bars(frame).equals(base) and osig.spot_delta_bars(frame).equals(base)


@pytest.mark.slow
def test_08_m2_pipeline_blocks_every_long_signal_when_the_spot_never_absorbs_the_selling(oi_world):
    m2, o2 = oi_world.m2, oi_world.o2
    assert ov.spot_used(m2.params) and not ov.spot_used(o2.params) and o2.result.counts["n_signal_long"] == 4
    # 现货每根 1H K 线的主动买入占比一律压到 20%（失衡 = 2 × 0.2 − 1 = −0.5）：四个机制 A 信号全部被拦下，一笔都不开
    selling = oi_world.spot.with_columns((pl.col("quote_volume") * 0.2).alias("taker_buy_quote_volume"))
    inputs = ov.prepare_oi_inputs(oi_world.perp, oi_world.metrics, m2.params, spot=selling)
    assert inputs.signals[osig.SPOT_RATIO_COLUMN].filter(inputs.signals[osig.SPOT_RATIO_COLUMN].is_not_null()).max() < 0.0
    result = ob.run_oi_backtest(inputs.bars, inputs.signals, inputs.pools, m2.params.rules, m2.params.sizing, m2.params.engine, FEE)
    assert (result.counts["n_signal_long"], result.counts["n_blocked_spot_absorb"], result.counts["n_blocked_spot_missing"]) == (o2.result.counts["n_signal_long"],) * 2 + (0,)
    assert result.trades.height == 0 and (result.equity == 1.0).all()
    # 一律抬到 90%（失衡 = +0.8）：全部放行，账本与 O2 逐位相同（币池、定仓与离场规则都没动）
    buying = oi_world.spot.with_columns((pl.col("quote_volume") * 0.9).alias("taker_buy_quote_volume"))
    inputs = ov.prepare_oi_inputs(oi_world.perp, oi_world.metrics, m2.params, spot=buying)
    result = ob.run_oi_backtest(inputs.bars, inputs.signals, inputs.pools, m2.params.rules, m2.params.sizing, m2.params.engine, FEE)
    assert result.counts["n_blocked_spot_absorb"] == 0 and result.trades.height == o2.result.trades.height > 0
    assert_identical(result.trades, o2.result.trades)
    assert_identical(result.ledger, o2.result.ledger)
    # 币池不受这个开关影响：与 O2 的币池逐位相同
    assert m2.inputs.universes.equals(o2.inputs.universes) and m2.inputs.pools == o2.inputs.pools


# ======================================================================================
# 七、预登记裁决的边界与配置差异锁定
# ======================================================================================
PASS, KEEP = "净夏普提升 >= +0.10", "前 5% 大盈利保留率 >= 75%"


def test_verdict_s1_follows_the_pre_registered_pass_and_fail_thresholds():
    assert (c8.S1_SHARPE_GAIN_PASS, c8.S1_SHARPE_GAIN_FAIL, c8.S1_RETENTION_PASS, c8.S1_RETENTION_FAIL) == (0.10, 0.05, 0.75, 0.70)
    assert (c8.CONTINUE, c8.INSUFFICIENT, c8.STOP) == ("继续验证", "证据不足", "停止")
    ok = c8.verdict_s1(0.10, False, 0.75)  # 三道门槛都恰好踩线
    assert ok["verdict"] == c8.CONTINUE and all(ok["conditions"][name] for name in (PASS, "最大回撤不恶化", KEEP))
    assert not any(ok["conditions"][name] for name in ("净夏普提升 < +0.05", "前 5% 大盈利保留率 < 70%"))
    assert c8.verdict_s1(0.0999, False, 0.90)["verdict"] == c8.INSUFFICIENT  # 差一点到 +0.10：证据不足
    assert c8.verdict_s1(0.05, False, 0.90)["verdict"] == c8.INSUFFICIENT  # 恰好 +0.05：没触发失败判据
    stop = c8.verdict_s1(0.0499, False, 0.90)
    assert stop["verdict"] == c8.STOP and "净夏普提升 < +0.05" in stop["reason"] and "否定" in stop["reason"]
    assert c8.verdict_s1(0.30, False, 0.70)["verdict"] == c8.INSUFFICIENT  # 保留率恰好 70%
    assert c8.verdict_s1(0.30, False, 0.699)["verdict"] == c8.STOP and "前 5% 大盈利保留率 < 70%" in c8.verdict_s1(0.30, False, 0.699)["reason"]
    assert c8.verdict_s1(0.30, True, 0.90)["verdict"] == c8.INSUFFICIENT  # 回撤恶化：不通过，但不算失败
    for missing in ((None, False, 0.90), (0.30, None, 0.90), (0.30, False, None), (None, None, None)):
        assert c8.verdict_s1(*missing)["verdict"] == c8.INSUFFICIENT  # 任一项缺失：一律记不满足，不猜
    both = c8.verdict_s1(-0.01, True, 0.60)
    assert both["verdict"] == c8.STOP and both["conditions"]["净夏普提升 < +0.05"] and both["conditions"]["前 5% 大盈利保留率 < 70%"]


def test_verdict_m1_and_m2_need_both_conditions_to_continue():
    tie = c8.verdict_m1(0.77, 0.77, 0.60, 0.60)  # 追平也算「追平或超过」
    assert tie["verdict"] == c8.CONTINUE and c8.verdict_m1(1.30, 0.77, 0.90, 0.60)["verdict"] == c8.CONTINUE
    assert c8.verdict_m1(1.30, 0.77, 0.59, 0.60)["verdict"] == c8.INSUFFICIENT and "只满足其一" in c8.verdict_m1(1.30, 0.77, 0.59, 0.60)["reason"]
    assert c8.verdict_m1(0.70, 0.77, 0.90, 0.60)["verdict"] == c8.INSUFFICIENT
    assert c8.verdict_m1(0.70, 0.77, 0.59, 0.60)["verdict"] == c8.STOP and c8.verdict_m1(None, 0.77, 0.59, 0.60)["verdict"] == c8.STOP
    assert c8.verdict_m1(None, None, None, None)["verdict"] == c8.STOP and c8.verdict_m1(None, 0.77, 0.90, 0.60)["verdict"] == c8.INSUFFICIENT  # 缺失记不满足
    assert (c8.M2_STOP_RATE_DROP, c8.M2_YEARS) == (0.05, (2024, 2026))
    nav, nav_base = {2024: 1.02, 2025: 1.18, 2026: 1.01}, {2024: 1.0106, 2025: 1.1795, 2026: 1.0064}
    edge = c8.verdict_m2(0.185, 0.235, nav, nav_base)  # 硬止损占比恰好比 O2 低 5 个百分点
    assert edge["verdict"] == c8.CONTINUE and set(edge["years"]) == {2024, 2026}
    assert c8.verdict_m2(0.186, 0.235, nav, nav_base)["verdict"] == c8.INSUFFICIENT
    worse = c8.verdict_m2(0.05, 0.235, {2024: 1.0, 2026: 1.01}, nav_base)  # 2024 年净值低于 O2：只满足其一
    assert worse["verdict"] == c8.INSUFFICIENT and worse["years"][2024]["not_worse"] is False and worse["years"][2026]["not_worse"] is True
    assert c8.verdict_m2(0.30, 0.235, {2024: 1.0, 2026: 1.0}, nav_base)["verdict"] == c8.STOP
    assert c8.verdict_m2(None, 0.235, nav, nav_base)["verdict"] == c8.INSUFFICIENT and c8.verdict_m2(0.05, None, nav, nav_base)["verdict"] == c8.INSUFFICIENT
    assert c8.verdict_m2(0.05, 0.235, {}, nav_base)["verdict"] == c8.INSUFFICIENT  # 某年净值缺失：那一年记不满足
    assert {"passed", "failed", "unknown"} <= set(c8.GATE_1_STATUSES)


RUN_KEYS = ("run_id", "run_name", "output_dir", "reports_dir")


def strip_run(value: Any) -> Any:
    """解析后参数去掉运行身份（名称与输出目录，各腿自己带的也算）后的结构。"""
    if isinstance(value, dict):
        return {key: strip_run(item) for key, item in value.items() if key not in RUN_KEYS}
    return value


@pytest.mark.parametrize("base, control, key, values", [
    (P1_CONFIG, P109_CONFIG, "cta.sizing.max_gross_leverage", (1.0, 0.9)),
    (T2_CONFIG, T2PS_CONFIG, "portfolio.s_vol_source", (None, "pillar")),
], ids=["P1_09", "T2_PSVOL"])
def test_controls_differ_from_their_baselines_in_exactly_one_key(base: str, control: str, key: str, values: tuple):
    diff = config_differences(base, control)
    assert {k for k in diff if k != "run.name"} == {key} and diff[key] == values
    assert diff["run.name"] == (Path(base).stem, Path(control).stem)
    assert config_differences(control, base) == {key: (after, before) for key, (before, after) in diff.items()}  # 差异是对称的
    if key == "cta.sizing.max_gross_leverage":
        p1, p109 = load(base), load(control)
        assert (p1.cta.sizing.max_gross_leverage, p109.cta.sizing.max_gross_leverage) == values and not hasattr(p1, "oi")  # 双支柱：不挂 OI 腿
        assert replace(p109.cta.sizing, max_gross_leverage=1.0) == p1.cta.sizing
        left, right = strip_run(dataclasses.asdict(p1)), strip_run(dataclasses.asdict(p109))
        right["cta"]["sizing"]["max_gross_leverage"] = 1.0
        assert left == right  # 其余每一条参数（含 CTA 腿的现货开关，全部关闭）都与 P1 相同
        assert not cp.spot_used(p109.cta) and p109.cta.spot_panel_dir is None
    else:
        t2, t2ps = load(base), load(control)
        assert (t2.s_vol_source, t2ps.s_vol_source) == ("account", "pillar") and t2ps.oi is not None
        left, right = strip_run(dataclasses.asdict(t2)), strip_run(dataclasses.asdict(t2ps))
        right["s_vol_source"] = "account"
        assert left == right and not cp.spot_used(t2ps.cta) and not ov.spot_used(t2ps.oi)
    for path in (base, control):  # 策略配置里不得有 macro 段、绝对路径、网址或密钥
        text = (REPO_ROOT / path).read_text(encoding="utf-8").lower()
        assert "macro" not in load_config(path) and "e:\\" not in text and "c:\\" not in text and "http" not in text and "api_key" not in text, path


def test_phase8_configs_carry_no_macro_secrets_or_absolute_paths_and_reject_unknown_keys():
    for config in P8_CONFIGS:
        cfg = load_config(config)
        text = (REPO_ROOT / config).read_text(encoding="utf-8").lower()
        assert "macro" not in cfg and not any("macro" in key.lower() for key in cfg), config
        assert "e:\\" not in text and "c:\\" not in text and "api_key" not in text and "secret" not in text, config
        for path in ("data", "rules", "universe", "cta", "oi_rev", "carry", "portfolio"):
            assert "macro" not in (cfg.get(path) or {}), f"{config}:{path}"
    for config in (S0_CONFIG, S1_CONFIG, M1_CONFIG, M2_CONFIG):  # 策略配置里不得有任何网址（数据底座配置只在注释里举例代理地址）
        assert "http" not in (REPO_ROOT / config).read_text(encoding="utf-8").lower(), config
    with pytest.raises(ValueError, match="不认识"):  # 现货开关的键写错了照样报错
        cp.load_cta_params({**load_config(S1_CONFIG), "rules": {**load_config(S1_CONFIG)["rules"], "require_spot_confirm": True}})
    with pytest.raises(ValueError, match="不认识"):
        ov.load_oi_params({**load_config(M2_CONFIG), "rules": {**load_config(M2_CONFIG)["rules"], "require_spot_flow": True}})
    # 既有行为（阶段四起，本次未改动）：分支一的解析器对未知的顶层段静默忽略，不像支柱 C / 组合层那样报错。如实锁定
    # 「多写一段也不会改变任何解析后的参数」；真要收紧应由研发团队另行决定
    sneaky = dataclasses.asdict(cp.load_cta_params({**load_config(S0_CONFIG), "macro": {"file": "x.parquet"}}, run_id="x"))
    assert sneaky == dataclasses.asdict(cp.load_cta_params(load_config(S0_CONFIG), run_id="x"))
    with pytest.raises(ValueError, match="不认识"):
        ov.load_oi_params({**load_config(M1_CONFIG), "macro": {"file": "x.parquet"}})
    # 开关打开却没配现货面板目录：解析时就报错（不会悄悄退化成「没有现货」）
    for config, loader in ((S0_CONFIG, cp.load_cta_params), (S1_CONFIG, cp.load_cta_params), (M2_CONFIG, ov.load_oi_params)):
        cfg = load_config(config)
        with pytest.raises(ValueError, match="spot_panel_dir"):
            loader({**cfg, "data": {key: value for key, value in cfg["data"].items() if key != "spot_panel_dir"}}, run_id="x")
    cfg = load_config(M1_CONFIG)  # M1 不需要现货面板：去掉也不报错
    assert "spot_panel_dir" not in cfg["data"]


# ======================================================================================
# 八、P0-02 裁决、P0-03 桥接与 P0 体检冒烟
# ======================================================================================
def replays(leave_top2: float | None) -> list[dict[str, Any]]:
    return [{"k": k, "sharpe": sharpe} for k, sharpe in ((0, 1.0), (1, 0.9), (2, leave_top2), (3, 0.4))]


def test_p0_02_verdict_and_p0_03_bridge_follow_the_pre_registered_rules():
    assert (p0.O2_SHARPE_FLOOR, p0.T3_SHARPE_FLOOR, p0.EVENT_GAP, p0.MICRO_LEAVE_TOP_K) == (0.25, 0.85, dt.timedelta(hours=24), 2)
    fine = p0.leave_top_verdict(replays(0.25), replays(0.85))  # 两边都恰好踩在门槛上：不算跌破
    assert fine["dependent"] is False and not fine["o2_below_floor"] and not fine["t3_below_floor"] and "未触发" in fine["verdict"]
    assert (fine["o2_sharpe_leave_top2"], fine["t3_sharpe_leave_top2"], fine["o2_floor"], fine["t3_floor"]) == (0.25, 0.85, 0.25, 0.85)
    for o2, t3, flag in ((0.2499, 1.5, "o2_below_floor"), (1.5, 0.8499, "t3_below_floor")):
        verdict = p0.leave_top_verdict(replays(o2), replays(t3))
        assert verdict["dependent"] is True and verdict[flag] and "高度依赖" in verdict["verdict"]
    missing = p0.leave_top_verdict(replays(None), replays(None))  # 缺失同样按触发处理，不当作 0 也不放过
    assert missing["dependent"] and missing["o2_below_floor"] and missing["t3_below_floor"]
    # 各场体检用到的运行与配置一一对应，配置都在仓库里
    assert list(p0.RUNS) == ["C1", "O2", "M1", "M2", "P1", "P1_09", "T2", "T2_PSVOL", "T3", "T4", "T5"]
    assert all((REPO_ROOT / spec.config).exists() for spec in p0.RUNS.values())
    assert {spec.config for spec in p0.RUNS.values() if spec.run_id.startswith("p8_")} == {M1_CONFIG, M2_CONFIG, P109_CONFIG, T2PS_CONFIG}  # S0 / S1 不在体检范围
    assert (p0.RUNS["P1_09"].run_id, p0.RUNS["T2_PSVOL"].run_id, p0.RUNS["M1"].run_id, p0.RUNS["M2"].run_id) == ("p8_ctrl_p1_cta09", "p8_ctrl_t2_pillar_svol", "p8_oirev_m1_btc_eth_timing", "p8_oirev_m2_spot_absorb")
    assert p0.BRIDGE == (("P1", "P1_09"), ("P1_09", "T2"), ("T2", "T2_PSVOL"), ("T2_PSVOL", "T3")) and p0.P0_03_RUNS == ("P1", "P1_09", "T2", "T2_PSVOL", "T3")
    assert p0.P0_04_RUNS == ("P1", "T2", "T3", "T4", "T5") and p0.MICRO_RUNS == ("M1", "M2")
    assert p0.WINDOW_LABEL.startswith("历史研究对照窗") and "2023-12" in p0.WINDOW_LABEL and "2026-11" in p0.WINDOW_LABEL
    # 桥接表：相邻两个实验的指标增量 + 逐键配置差异（run.name 不算；整段新增的只写段名）
    changes = p0.config_changes({"run": {"name": "a"}, "cta": {"sizing": {"max_gross_leverage": 1.0}}}, {"run": {"name": "b"}, "cta": {"sizing": {"max_gross_leverage": 0.9}}, "portfolio": {"s_vol_source": "pillar"}})
    assert changes == ["cta.sizing.max_gross_leverage: 1.0 -> 0.9", "portfolio.s_vol_source: <缺省> -> pillar"]
    assert p0.config_changes({"a": 1}, {"a": 1}) == [] and p0.config_changes({"a": 1}, {}) == ["a: 1 -> <缺省>"]
    assert p0.summarize_changes(changes) == "cta.sizing.max_gross_leverage: 1.0 -> 0.9；portfolio.s_vol_source: <缺省> -> pillar"
    assert p0.summarize_changes(p0.config_changes({}, {"oi": {f"k{i}": i for i in range(5)}})) == "新增 oi 段（5 项）" and p0.summarize_changes([]) == "（无差异）"
    metrics = {code: {"sharpe": 0.50, "max_drawdown": -0.15} for code in p0.P0_03_RUNS}
    metrics["T3"] = {"sharpe": 0.76, "max_drawdown": -0.12}
    rows = p0.bridge_rows(metrics, {pair: (["x: 1 -> 2"] if pair == ("T2_PSVOL", "T3") else []) for pair in p0.BRIDGE})
    assert [(row["from"], row["to"]) for row in rows] == list(p0.BRIDGE)
    assert [row["diff_sharpe"] for row in rows] == [0.0, 0.0, 0.0, pytest.approx(0.26)] and rows[-1]["diff_max_drawdown"] == pytest.approx(0.03)
    assert rows[-1]["config_changes"] == ["x: 1 -> 2"] and rows[0]["diff_max_drawdown_hourly"] is None  # 缺一项就不算增量


@pytest.mark.slow
def test_p0_audit_smoke_runs_end_to_end_on_synthetic_data_and_never_writes_reports(tmp_path):
    reports, out_dir = tmp_path / "reports", tmp_path / "outputs"
    result = p0.run_p0_audit(REPO_ROOT, smoke=True, output_dir=out_dir, reports_dir=reports, console=ov.make_quiet_console(), write_report=True)
    assert result["smoke"] is True and result["run_id"] == p0.AUDIT_FOLDER == "phase8_p0_audit" and not reports.exists()  # 冒烟只写 outputs/
    names = {path.name for path in out_dir.iterdir()}
    assert {"p0_audit.json", "p0_audit.md"} <= names  # 汇总两件 + 体检用到的逐笔明细（重算与每次重放的 OI 逐笔记录）
    skipped = {  # 未入账结算的逐笔明细：只在该腿有被跳过的结算时才生成
        f"p0_01_{key}_{leg}_skipped.csv" for key in ("c1", "o2", "t3") for leg, item in result["p0_01"][key]["legs"].items()
        if item["skipped"]["n_settlements"]
    }
    assert names - {"p0_audit.json", "p0_audit.md"} == skipped | {
        "p0_01_c1_cta_trades.csv", "p0_01_o2_oi_trades.csv", "p0_01_t3_cta_trades.csv", "p0_01_t3_oi_trades.csv", "p0_02_m2_leave_top2_oi_trades.csv",
        *(f"p0_02_{leg}_leave_top{k}_oi_trades.csv" for leg in ("o2", "t3") for k in (1, 2, 3)),
    }
    assert json.loads((out_dir / "p0_audit.json").read_text(encoding="utf-8"))["smoke"] is True
    text = (out_dir / "p0_audit.md").read_text(encoding="utf-8")
    assert_tables_well_formed(text) and "历史研究对照窗" in text and "冒烟" in text and "p0_audit.json" not in text
    assert "P0-01 附带发现" in text and "本次体检的三本账、四条腿都没有被跳过的结算" in text  # 合成行情没有无效 K 线
    assert result["window"]["label"] == p0.WINDOW_LABEL and result["data"]["smoke"] is True
    assert set(result) == {"run_id", "created_at", "smoke", "window", "data", "baseline_check", "p0_01", "p0_02", "p0_03", "p0_04", "micro_events", "elapsed_sec"}
    assert set(result["baseline_check"]) == set(p0.RUNS)  # 冒烟没有入库汇总可核对：标为不可用，且没有任何失败项
    assert all(item == {"available": False, "max_abs_diff": None, "failed": []} for item in result["baseline_check"].values())
    # P0-01：顺序 A 重算与两个真实引擎账本里的逐笔资金费全部吻合
    assert set(result["p0_01"]) == {"c1", "o2", "t3"} and set(result["p0_01"]["t3"]["legs"]) == {"cta", "oi"} and set(result["p0_01"]["c1"]["legs"]) == {"cta"}
    assert "account" in result["p0_01"]["t3"] and "account" not in result["p0_01"]["c1"] and "account" not in result["p0_01"]["o2"]
    for block in result["p0_01"].values():
        for item in block["legs"].values():
            assert item["reconstruction"]["n_failed"] == 0 and item["reconstruction"]["max_abs_error"] <= p0.RECONSTRUCTION_TOL
            assert item["n_trades"] > 0 and item["sum_funding"]["a"] == pytest.approx(item["sum_funding"]["a"], rel=0, abs=1)
            assert set(item["skipped"]) == {"n_settlements", "n_trades", "n_own_close", "n_unpriced", "sum_amount"}
            assert item["skipped"]["n_settlements"] == item["skipped"]["n_own_close"] + item["skipped"]["n_unpriced"]
            assert item["skipped"]["n_trades"] <= item["skipped"]["n_settlements"] and item["skipped"]["n_trades"] <= item["n_trades"]
    # P0-02：不剔除 / 剔除 Top-1 / 2 / 3 四次重放；剩余事件数与预期一致，全部剔除后一笔不剩
    for key in ("o2", "t3"):
        block, n = result["p0_02"][key], result["p0_02"][key]["n_events"]
        assert [row["k"] for row in block["replays"]] == [0, 1, 2, 3]
        assert [len(row["masked_events"]) for row in block["replays"]] == [min(k, n) for k in (0, 1, 2, 3)]
        assert [row["n_events_expected"] for row in block["replays"]] == [max(n - k, 0) for k in (0, 1, 2, 3)]
        assert [row["n_events"] for row in block["replays"]] == [row["n_events_expected"] for row in block["replays"]]
        assert block["replays"][3]["n_trades"] == 0 and block["replays"][0]["n_trades"] == block["n_trades"] and len(block["top10"]) == n
    assert result["p0_02"]["verdict"]["dependent"] == (result["p0_02"]["verdict"]["o2_below_floor"] or result["p0_02"]["verdict"]["t3_below_floor"])
    # P0-03 / P0-04 / #08 事件诊断
    assert [(row["from"], row["to"]) for row in result["p0_03"]["bridge"]] == list(p0.BRIDGE) and set(result["p0_03"]["runs"]) == set(p0.P0_03_RUNS)
    assert result["p0_03"]["bridge"][0]["config_changes"] == ["cta.sizing.max_gross_leverage: 1.0 -> 0.9"]
    assert result["p0_03"]["bridge"][2]["config_changes"] == ["portfolio.s_vol_source: <缺省> -> pillar"]
    assert set(result["p0_04"]) == {"p1", "t2", "t3", "t4", "t5"} and set(result["micro_events"]) == {"o2", "m1", "m2"}
    for key, block in result["p0_04"].items():
        assert block["identity_error"] <= 1e-9 and block["hourly_identity_error"] is not None and block["hourly_identity_error"] <= 1e-9
        assert block["max_drawdown_hourly"] <= block["max_drawdown_daily"] <= 0.0 and block["peak_time"] <= block["trough_time"]
        assert set(block["pillar_pnl"]) == {"cta", "carry"} if key == "p1" else set(block["pillar_pnl"]) == {"cta", "carry", "oi"}
        assert block["recovery_time"] is None or block["recovery_time"] > block["trough_time"]
    for code in ("o2", "m1", "m2"):  # #08 的事件诊断：M1 / M2 各自剔除 Top-2 后的剩余事件数
        block = result["micro_events"][code]
        assert block["leave_top2"]["n_events"] == max(block["n_events"] - p0.MICRO_LEAVE_TOP_K, 0)
        assert (block["label"], set(block["leave_top2"])) == (code.upper(), {"n_events", "n_trades", "sharpe", "max_drawdown", "max_drawdown_hourly"})


# ======================================================================================
# 九、横向对比：只读已落盘的汇总
# ======================================================================================
REAL_REPORTS = {
    "C1": "reports/cta/p5_cta_c1_mature_r2", "O2": "reports/oi_rev/p6_oirev_o2_long_only", "P1": "reports/portfolio/p5_port_p1_carry_c1",
    "T2": "reports/portfolio/p6_port_t2_tri_pillar_o2", "T3": "reports/portfolio/p7_port_t3_rp_base",
}
# code -> (抄哪份基线汇总, 假仓库里的报告目录, 真实的阶段八配置：配置快照用它的原始配置段)
FAKE_REPORTS = {
    "S0": ("C1", "reports/cta/p8_cta_s0_spot_matched", S0_CONFIG), "S1": ("C1", "reports/cta/p8_cta_s1_spot_confirm", S1_CONFIG),
    "M1": ("O2", "reports/oi_rev/p8_oirev_m1_btc_eth_timing", M1_CONFIG), "M2": ("O2", "reports/oi_rev/p8_oirev_m2_spot_absorb", M2_CONFIG),
    "P1_09": ("P1", "reports/portfolio/p8_ctrl_p1_cta09", P109_CONFIG), "T2_PSVOL": ("T2", "reports/portfolio/p8_ctrl_t2_pillar_svol", T2PS_CONFIG),
}
GROUP = {"n_trades": 100, "avg_forward_net_return": 0.012, "n_forward": 100, "exit_share_stop": 0.2, "win_rate": 0.45, "profit_factor": 1.5, "sum_net_pnl": 0.3}


def write_fake_root(root: Path, **overrides: Any) -> dict[str, Any]:
    """用已入库的基线汇总拼出一个假仓库根：阶段八的六场实验用占位汇总（数值可用关键字覆盖），外加一份占位的 P0 体检汇总。"""
    values = {"gain": 0.20, "drawdown": None, "retention": 0.80, "m1_sharpe": 1.30, "m1_leave_top2": 0.90, "m2_stop": 10, "m2_nav": {2024: 1.02, 2026: 1.01}}
    values.update(overrides)
    for folder in REAL_REPORTS.values():
        shutil.copytree(REPO_ROOT / folder, root / folder)

    def load(code: str) -> dict[str, Any]:
        return json.loads((REPO_ROOT / REAL_REPORTS[code] / "summary.json").read_text(encoding="utf-8"))

    def put(code: str, summary: dict[str, Any]) -> None:
        folder = root / FAKE_REPORTS[code][1]
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        config = load_config(FAKE_REPORTS[code][2])
        (folder / "config_snapshot.yaml").write_text(
            yaml.safe_dump({"config": config, "resolved": {}, "acceptance": {}}, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    s0 = load("C1")
    s0["metrics"]["sharpe"] = 1.0
    s0["spot_flow"] = {
        "n_blocked_spot": 0, "n_trades": 676, "confirmed": GROUP, "perp_only": {**GROUP, "n_trades": 676, "sum_net_pnl": 0.1},
        "n_perp_only_missing_spot": 3, "top_profit_retention": values["retention"], "top_profit_killed_share_of_net": 0.05,
        "n_top_profit": 34, "n_top_profit_confirmed": round(34 * values["retention"]), "signal_bar_coverage": 0.9,
    }
    put("S0", s0)
    s1 = copy.deepcopy(s0)  # S1 = S0 把净夏普抬到 1.0 + gain（回撤可选恶化）
    s1["metrics"]["sharpe"] = 1.0 + values["gain"]
    s1["metrics"]["max_drawdown"] = values["drawdown"] if values["drawdown"] is not None else s1["metrics"]["max_drawdown"]
    s1["spot_flow"]["n_blocked_spot"] = 50
    put("S1", s1)
    for code in ("M1", "M2"):
        summary = load("O2")
        if code == "M1":
            summary["metrics"]["sharpe"], summary["timing"] = values["m1_sharpe"], {"n_timing_triggers": 3}
        else:
            summary["metrics"]["sharpe"], summary["trades"]["n_exit_stop"] = 1.10, values["m2_stop"]
            summary["spot_absorb"] = {"n_blocked_spot": 4}
            for row in summary["yearly"]:
                row["nav"] = values["m2_nav"].get(row.get("year"), row["nav"])
        put(code, summary)
    put("P1_09", load("P1"))
    put("T2_PSVOL", load("T2"))
    audit = {
        "smoke": False,
        "p0_02": {"o2": {"n_events": 61, "top_share": {"top1": {"share_of_net": 0.3}, "top2": {"share_of_net": 0.5}}, "replays": [{"k": 0, "sharpe": 0.77}, {"k": 2, "sharpe": 0.6}]}},
        "micro_events": {
            "m1": {"n_events": 20, "top2_share_of_net": 0.4, "leave_top2": {"sharpe": values["m1_leave_top2"]}},
            "m2": {"n_events": 50, "top2_share_of_net": 0.45, "leave_top2": {"sharpe": 0.7}},
        },
    }
    (root / c8.AUDIT_JSON).parent.mkdir(parents=True)
    (root / c8.AUDIT_JSON).write_text(json.dumps(audit), encoding="utf-8")
    return audit


def verdicts_of(report: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(report["verdicts"][key]["verdict"] for key in ("s1", "m1", "m2"))


@pytest.mark.slow
@needs_dev_window_reports(*REAL_REPORTS.values())
def test_comparison_reads_only_committed_summaries_and_applies_the_verdicts(tmp_path, monkeypatch, capsys):
    """历史档 · 假仓库（``write_fake_root``）直接拷贝已入库的阶段五 ~ 七五场汇总当底：来源先过元数据核验（本机登记到 2026-11-30 → skip、不读取——
    第三轮独立验收 §4）。要让它在合规检出之外的机器上重新可运行，须先把 ``write_fake_root`` 的底换成合成汇总。"""
    root = tmp_path / "fake"
    write_fake_root(root)
    report = c8.build_comparison(root, gate_1="passed", gate_1_note="全绿")
    assert [run.code for run in c8.RUNS] == ["C1", "O2", "S0", "S1", "M1", "M2", "P1", "P1_09", "T2", "T2_PSVOL", "T3"]
    assert [row["code"] for row in report["table"]] == ["S0", "S1", "M1", "M2", "P1_09", "T2_PSVOL"]
    assert [row["verdict"] for row in report["table"]] == ["对照组", c8.CONTINUE, c8.CONTINUE, c8.CONTINUE, "纯对照，不裁决", "纯对照，不裁决"]
    assert (report["audit_source"], report["gate_1"], report["gate_1_note"]) == (c8.AUDIT_JSON, "passed", "全绿")
    assert report["events"]["O2"] == {"n_events": 61, "top1_share": 0.3, "top2_share": 0.5, "leave_top2_sharpe": 0.6}
    assert report["events"]["M1"] == {"n_events": 20, "top1_share": None, "top2_share": 0.4, "leave_top2_sharpe": 0.9}
    table = {row["code"]: row for row in report["table"]}
    assert table["S1"]["n_events"] is None and table["M1"]["n_events"] == 20 and table["M2"]["n_events"] == 50
    assert (table["S1"]["baseline"], table["M1"]["baseline"], table["M2"]["baseline"], table["P1_09"]["baseline"], table["T2_PSVOL"]["baseline"]) == ("S0", "O2", "O2", "P1", "T2")
    assert all(row["stress"].count(" / ") == 4 for row in report["table"])  # 四档成本 + Maker
    assert "Top-1 事件 - / Top-2 事件 40.0%" in table["M1"]["concentration"] and "前 5 笔占净利" in table["S0"]["concentration"]
    # #08 对比表（O2 基线 / M1 / M2）：事件诊断取自体检汇总的同一套聚类与屏蔽口径
    for piece in ("| 独立事件数（相邻入场 ≤ 24 小时） | 61 | 20 | 50 |", "| Top-2 事件占全腿净利 | 50.0% | 40.0% | 45.0% |",
                  "| 剔除 Top-2 事件后的净夏普 | 0.60 | 0.90 | 0.70 |", "| 硬止损占比 | 23.5% | 23.5% | 5.5% |"):  # M1 沿用 O2 的离场统计，M2 改成 10 笔硬止损
        assert piece in c8.comparison_markdown(report), piece
    assert [(row["from"], row["to"]) for row in report["bridge"]] == list(p0.BRIDGE)
    assert report["bridge"][0]["config_changes"] == ["cta.sizing.max_gross_leverage: 1.0 -> 0.9"] and len(report["bridge"][1]["config_changes"]) > 10  # P1_09 → T2 挂上 OI 腿
    assert report["bridge"][2]["config_changes"] == ["portfolio.s_vol_source: <缺省> -> pillar"]  # T2_PSVOL → T3 那一步不止改了波动率定仓
    assert len(report["bridge"][3]["config_changes"]) > 5 and any("vol_target_ann" in item for item in report["bridge"][3]["config_changes"])
    text = c8.comparison_markdown(report)
    assert_tables_well_formed(text)
    for piece in (c8.TITLE, "历史研究对照窗", "passed（全绿）", "S1（#06 现货同向确认）结论：继续验证", "M1（#08 纯大盘择时）结论：继续验证",
                  "M2（#08 现货承接选币）结论：继续验证", "不重跑、不重算、不调参", "2026-12 之后"):
        assert piece in text, piece
    path = c8.write_report(report, tmp_path / "comparison")
    assert path.name == "comparison.md" and sorted(entry.name for entry in path.parent.iterdir()) == ["comparison.json", "comparison.md"]
    assert c8.OUT_DIR == "reports/portfolio/phase8_micro_audit"
    assert json.loads((path.parent / "comparison.json").read_text(encoding="utf-8"))["title"] == c8.TITLE
    monkeypatch.setattr(sys.modules[compare_cli.__module__], "REPO_ROOT", root)  # 命令行同样只读已落盘的汇总：把仓库根指到假仓库
    assert compare_cli(["--out-dir", "reports/cli", "--gate-1", "passed", "--gate-1-note", "全绿"]) == 0
    assert (root / "reports" / "cli" / "comparison.md").exists() and (root / "reports" / "cli" / "comparison.json").exists()
    assert "对比报告已写入" in capsys.readouterr().out
    with pytest.raises(ValueError, match="gate_1"):
        c8.build_comparison(root, gate_1="green")


@pytest.mark.parametrize("overrides, expected", [
    ({}, (c8.CONTINUE, c8.CONTINUE, c8.CONTINUE)),
    ({"gain": 0.07}, (c8.INSUFFICIENT, c8.CONTINUE, c8.CONTINUE)),  # 夏普只多 0.07：没到 +0.10，也没跌破 +0.05
    ({"gain": 0.03}, (c8.STOP, c8.CONTINUE, c8.CONTINUE)),
    ({"drawdown": -0.20}, (c8.INSUFFICIENT, c8.CONTINUE, c8.CONTINUE)),  # 回撤比 S0 的 −14.5% 更深：不通过，但不算失败
    ({"retention": 0.65}, (c8.STOP, c8.CONTINUE, c8.CONTINUE)),  # 前 5% 大盈利交易被拦掉 35%
    ({"m1_leave_top2": 0.55}, (c8.CONTINUE, c8.INSUFFICIENT, c8.CONTINUE)),  # 夏普更高但离不开前两大事件
    ({"m1_sharpe": 0.70, "m1_leave_top2": 0.50}, (c8.CONTINUE, c8.STOP, c8.CONTINUE)),
    ({"m2_stop": 40}, (c8.CONTINUE, c8.CONTINUE, c8.INSUFFICIENT)),  # 硬止损占比 21.9%：只比 O2 低 1.6pp
    ({"m2_nav": {2024: 1.0}}, (c8.CONTINUE, c8.CONTINUE, c8.INSUFFICIENT)),  # 2024 年净值低于 O2
    ({"m2_stop": 40, "m2_nav": {2024: 1.0, 2026: 1.0}}, (c8.CONTINUE, c8.CONTINUE, c8.STOP)),
], ids=["all", "s1-gain-0.07", "s1-gain-0.03", "s1-dd", "s1-retain", "m1-leave", "m1-both", "m2-stop", "m2-nav", "m2-both"])
@pytest.mark.slow
@needs_dev_window_reports(*REAL_REPORTS.values())
def test_comparison_verdicts_move_with_the_numbers(tmp_path, overrides: dict, expected: tuple):
    """历史档 · 假仓库（``write_fake_root``）直接拷贝已入库的阶段五 ~ 七五场汇总当底：来源先过元数据核验（本机登记到 2026-11-30 → skip、不读取——
    第三轮独立验收 §4）。要让它在合规检出之外的机器上重新可运行，须先把 ``write_fake_root`` 的底换成合成汇总。"""
    root = tmp_path / "fake"
    write_fake_root(root, **overrides)
    report = c8.build_comparison(root)
    assert verdicts_of(report) == expected
    assert [row["verdict"] for row in report["table"]] == ["对照组", *expected, "纯对照，不裁决", "纯对照，不裁决"]
    assert_tables_well_formed(c8.comparison_markdown(report))


@pytest.mark.slow
@needs_dev_window_reports(*REAL_REPORTS.values())
def test_comparison_without_the_audit_json_cannot_adjudicate_m1_and_rejects_smoke_inputs(tmp_path):
    """历史档 · 假仓库（``write_fake_root``）直接拷贝已入库的阶段五 ~ 七五场汇总当底：来源先过元数据核验（本机登记到 2026-11-30 → skip、不读取——
    第三轮独立验收 §4）。要让它在合规检出之外的机器上重新可运行，须先把 ``write_fake_root`` 的底换成合成汇总。"""
    root = tmp_path / "fake"
    audit = write_fake_root(root)
    (root / c8.AUDIT_JSON).unlink()
    report = c8.build_comparison(root)
    empty = {"n_events": None, "top1_share": None, "top2_share": None, "leave_top2_sharpe": None}
    assert report["audit_source"] is None and report["events"] == {"O2": empty, "M1": empty, "M2": empty}
    # 剔除 Top-2 后的净夏普无从比较：M1 记证据不足并说明原因，而不是把「缺失」当成「停止」；另两项不依赖体检汇总
    assert verdicts_of(report) == (c8.CONTINUE, c8.INSUFFICIENT, c8.CONTINUE) and "无从比较" in report["verdicts"]["m1"]["reason"]
    text = c8.comparison_markdown(report)
    assert "P0 体检汇总尚未入库" in text and "M1（#08 纯大盘择时）结论：证据不足" in text
    assert_tables_well_formed(text)
    partial = {**audit, "micro_events": {"m2": audit["micro_events"]["m2"]}}  # 体检汇总里缺 M1 的事件诊断
    assert c8.event_facts(partial, "M1") == empty and c8.event_facts(partial, "M2")["leave_top2_sharpe"] == 0.7
    assert c8.event_facts({"p0_02": {"o2": {"n_events": 5, "replays": [{"k": 0, "sharpe": 1.0}]}}}, "O2") == {**empty, "n_events": 5}
    assert c8.event_facts(None, "O2") == empty and c8.event_facts({}, "M1") == empty
    (root / c8.AUDIT_JSON).write_text(json.dumps({**audit, "smoke": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="冒烟测试"):  # 冒烟体检汇总（合成数据）不能进入对比报告
        c8.build_comparison(root)
    (root / c8.AUDIT_JSON).write_text(json.dumps(audit), encoding="utf-8")
    summary_path = root / FAKE_REPORTS["S1"][1] / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_path.write_text(json.dumps({**summary, "smoke": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="冒烟测试"):  # 冒烟实验的汇总同样不行
        c8.build_comparison(root)


# ======================================================================================
# 十、冒烟：合成行情跑通全流程，只写 outputs/
# ======================================================================================
def resolved_of(folder: Path) -> dict[str, Any]:
    return yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))["resolved"]


def smoke_outputs(tmp_path: Path) -> Path:
    assert not (tmp_path / "reports").exists()  # 冒烟模式从不写 reports/
    return tmp_path / "outputs" / "unit_smoke"


@pytest.mark.parametrize("config, spot", [(C1_CONFIG, False), (S0_CONFIG, True), (S1_CONFIG, True)], ids=["C1", "S0", "S1"])
@pytest.mark.slow
def test_cta_smoke_adds_the_spot_outputs_only_when_a_spot_switch_is_on(tmp_path, config: str, spot: bool):
    summary = cp.run_phase4_cta(redirected(config, tmp_path), smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    out_dir = smoke_outputs(tmp_path)
    assert ("spot_flow" in summary) == spot and summary["trades"]["n_trades"] > 0
    assert ("spot_matches.csv" in {path.name for path in out_dir.iterdir()}) == spot
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8")).get("spot_flow") == summary.get("spot_flow")
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert ("阶段八现货主动订单流" in text) == spot and ("现货可匹配币池" in summary["config_line"]) == spot
    assert_tables_well_formed(text)
    resolved = resolved_of(out_dir)
    assert ("spot_match" in resolved) == spot and ("spot_panel_dir" in resolved) == spot
    assert ("require_spot_delta_confirm" in resolved["rules"]) == (config == S1_CONFIG) and "require_spot_match" not in resolved["universe"]
    assert resolved.get("spot_match", {}).get("require") is (True if spot else None)  # 四个匹配键归到 spot_match 段
    assert (resolved.get("spot_match", {}).get("ratio_min"), resolved.get("spot_match", {}).get("ratio_max"), resolved.get("spot_match", {}).get("window_bars")) == ((0.85, 1.15, 720) if spot else (None, None, None))
    if not spot:  # C1：汇总键、明细文件、配置快照里都没有阶段八的任何痕迹
        assert "现货" not in summary["config_line"]
        return
    flow = summary["spot_flow"]
    assert (flow["require_spot_match"], flow["require_spot_delta_confirm"]) == (True, config == S1_CONFIG)
    assert (flow["n_blocked_spot"] > 0) == (config == S1_CONFIG)  # S0 只用匹配收紧币池，不看订单流
    assert flow["n_trades"] == summary["trades"]["n_trades"] and flow["confirmed"]["n_trades"] + flow["perp_only"]["n_trades"] == flow["n_trades"]
    assert flow["pool"]["size_max"] <= 10 and flow["match"]["n_pairs"] > 0 and 0.0 < flow["signal_bar_coverage"] <= 1.0
    assert "现货可匹配币池" in summary["config_line"] and ("现货主动订单流确认" in summary["config_line"]) == (config == S1_CONFIG)
    matches = pl.read_csv(out_dir / "spot_matches.csv")
    assert set(matches.columns) == set(cu.SPOT_MATCH_SCHEMA) and matches["matched"].any()


@pytest.mark.parametrize("config, timing", [(M1_CONFIG, True), (M2_CONFIG, False)], ids=["M1", "M2"])
@pytest.mark.slow
def test_oi_smoke_adds_only_the_section_of_the_switch_that_is_on(tmp_path, config: str, timing: bool):
    summary = ov.run_phase6_oirev(redirected(config, tmp_path), smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    out_dir = smoke_outputs(tmp_path)
    assert ("timing" in summary) == timing and ("spot_absorb" in summary) == (not timing)
    assert ("spot_matches.csv" in {path.name for path in out_dir.iterdir()}) == (not timing)
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert ("纯大盘择时" in text) == timing and ("现货主动承接过滤" in text) == (not timing) and "阶段八" in text
    assert ("纯大盘择时（同步出清 ≥ 2 个时只买 BTC / ETH）" in summary["config_line"]) == timing
    assert ("现货主动承接确认" in summary["config_line"]) == (not timing)
    assert_tables_well_formed(text)
    resolved, rules = resolved_of(out_dir), resolved_of(out_dir)["rules"]
    assert ("timing_mode" in rules) == timing and ("require_spot_absorb" in rules) == (not timing)
    assert ("spot_panel_dir" in resolved) == (not timing) and ("spot_match" in resolved) == (not timing)
    if timing:  # 合成行情里同步出清最多只有 1 个：一次都不触发，但择时诊断与名单照样落盘
        block = summary["timing"]
        assert (block["mode"], block["timing_symbols"], block["min_breadth"], block["max_single_weight"]) == (ob.BTC_ETH_BREADTH, [BTC, ETH], 2, 0.30)
        assert block["n_decisions"] > 0 and (block["n_timing_triggers"], block["max_breadth"], block["n_trades"], block["by_symbol"]) == (0, 1, 0, [])
        assert ("择时多头腿" in text) and ("多头腿（机制 A 爆仓出清）" not in text)
        assert summary["trades"]["n_trades"] == 0
    else:
        block = summary["spot_absorb"]
        assert block["n_signal_long"] >= summary["trades"]["n_trades"] > 0 and block["n_blocked_spot"] >= 0
        assert block["blocked_share"] == (block["n_blocked_spot"] / block["n_signal_long"] if block["n_signal_long"] else None)
        assert block["match"]["n_pairs"] > 0 and block["match"]["n_months"] > 0 and "多头腿（机制 A 爆仓出清）" in text
        assert rules["require_spot_absorb"] is True and (resolved["spot_match"]["ratio_min"], resolved["spot_match"]["ratio_max"]) == (0.85, 1.15)


@pytest.mark.slow
def test_portfolio_smokes_keep_both_controls_legs_spot_free(tmp_path):
    p109 = pp.run_phase5_portfolio(redirected(P109_CONFIG, tmp_path / "p109"), smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    out = smoke_outputs(tmp_path / "p109")
    assert not {"spot_flow", "oi_timing", "oi_spot_absorb"} & set(p109) and p109["trades"]["cta"]["n_trades"] > 0
    resolved = resolved_of(out)
    assert resolved["cta"]["sizing"]["max_gross_leverage"] == 0.9 and "spot_panel_dir" not in resolved["cta"] and "spot_match" not in resolved["cta"]
    assert "portfolio" not in resolved  # 双支柱没有 s_vol 口径这一段
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "阶段八" not in text and "现货主动订单流" not in text
    assert_tables_well_formed(text)
    t2ps = tq.run_phase6_tri_pillar(redirected(T2PS_CONFIG, tmp_path / "t2ps"), smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    out = smoke_outputs(tmp_path / "t2ps")
    assert t2ps["vol_parity"]["s_vol_source"] == "pillar" and not {"spot_flow", "oi_timing", "oi_spot_absorb"} & set(t2ps)
    assert "cta_vol_scale_history.csv" in {path.name for path in out.iterdir()}  # 各支柱独立波动率定仓：CTA 腿的 s_vol 历史也落盘
    resolved = resolved_of(out)
    assert resolved["portfolio"] == {"s_vol_source": "pillar"}
    for leg in ("cta", "oi_rev"):  # 两条腿都没有拿到现货面板，也没有任何阶段八的键
        assert "spot_panel_dir" not in resolved[leg] and "spot_match" not in resolved[leg]
        assert not {"require_spot_delta_confirm", "require_spot_absorb", "timing_mode"} & set(resolved[leg]["rules"])
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "阶段八" not in text and "现货主动订单流" not in text and "纯大盘择时" not in text
    assert_tables_well_formed(text)
    assert tq.spot_legs(load(T2PS_CONFIG)) == (False, False)


@pytest.mark.slow
def test_portfolio_hands_the_spot_panel_to_a_leg_only_when_that_legs_switch_is_on(tmp_path):
    cfg = redirected(T2PS_CONFIG, tmp_path / "tri")
    cfg["oi_rev"] = {**cfg["oi_rev"], "rules": {**cfg["oi_rev"]["rules"], "require_spot_absorb": True}}  # 三支柱里只给 OI 腿打开现货承接
    params = tq.load_tri_params(cfg, run_id="x")
    assert tq.spot_legs(params) == (False, True) and params.oi.spot_panel_dir is not None and params.cta.spot_panel_dir is None
    summary = tq.run_phase6_tri_pillar(cfg, smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    out = smoke_outputs(tmp_path / "tri")
    assert set(summary) & {"spot_flow", "oi_timing", "oi_spot_absorb"} == {"oi_spot_absorb"} and summary["vol_parity"]["s_vol_source"] == "pillar"
    assert summary["oi_spot_absorb"]["n_signal_long"] >= summary["trades"][OI]["n_trades"]
    resolved = resolved_of(out)
    assert resolved["oi_rev"]["rules"]["require_spot_absorb"] is True and "spot_match" in resolved["oi_rev"] and "spot_panel_dir" not in resolved["cta"]
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "现货主动承接过滤" in text and "纯大盘择时" not in text and "现货主动订单流" not in text
    assert_tables_well_formed(text)
    cfg = redirected(P109_CONFIG, tmp_path / "dual")
    cfg["cta"] = {**cfg["cta"], "rules": {**cfg["cta"]["rules"], "require_spot_delta_confirm": True}}  # 双支柱里只给 CTA 腿打开现货确认
    params = pp.load_portfolio_params(cfg, run_id="x")
    assert params.cta.spot_panel_dir is not None and params.cta.rules.require_spot_delta_confirm and not params.cta.spot_match.require
    summary = pp.run_phase5_portfolio(cfg, smoke=True, run_id="unit_smoke", console=ov.make_quiet_console())
    out = smoke_outputs(tmp_path / "dual")
    assert set(summary) & {"spot_flow", "oi_timing", "oi_spot_absorb"} == {"spot_flow"}
    flow = summary["spot_flow"]
    assert flow["require_spot_delta_confirm"] and not flow["require_spot_match"] and flow["n_trades"] == summary["trades"]["cta"]["n_trades"]
    assert flow["n_blocked_spot"] >= 0 and "spot_panel_dir" in resolved_of(out)["cta"]
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "现货主动订单流" in text and "现货主动承接过滤" not in text
    assert_tables_well_formed(text)


# ======================================================================================
# 十一、命令行、分支隔离（AST 静态断言 + 子进程导入）与已入库汇总的回归
# ======================================================================================
@pytest.mark.slow
def test_entry_scripts_smoke_test_all_six_new_configs(capsys):
    for cli, configs in ((cta_cli, (S0_CONFIG, S1_CONFIG)), (oirev_cli, (M1_CONFIG, M2_CONFIG)), (port_cli, (P109_CONFIG,)), (tri_cli, (T2PS_CONFIG,))):
        for config in configs:
            assert cli(["--smoke-test", "--no-save", "--config", config]) == 0, config
    out = capsys.readouterr().out
    assert out.count("冒烟模式") == 6


def test_audit_cli_wiring(monkeypatch, tmp_path):
    seen: dict[str, Any] = {}

    def fake(root, **kwargs):  # 只看接线：体检本体另有进程内冒烟（test_p0_audit_smoke_*）
        seen.update(root=root, **kwargs)

    module = sys.modules[audit_cli.__module__]
    monkeypatch.setattr(module, "run_p0_audit", fake)
    assert audit_cli(["--smoke-test"]) == 0  # 冒烟：体检内部只写 outputs/，reports_dir 仅作占位
    assert seen["root"] == REPO_ROOT and seen["smoke"] is True and seen["write_report"] is True
    assert seen["reports_dir"] == REPO_ROOT / "reports" / "portfolio" / p0.AUDIT_FOLDER
    assert audit_cli([]) == 0 and seen["smoke"] is False and seen["write_report"] is True  # 正式：入库到 reports/portfolio/phase8_p0_audit
    assert audit_cli(["--no-reports"]) == 0 and seen["write_report"] is False
    assert audit_cli(["--out-dir", str(tmp_path / "elsewhere")]) == 0 and seen["reports_dir"] == tmp_path / "elsewhere"
    assert audit_cli(["--out-dir", "reports/x"]) == 0 and seen["reports_dir"] == REPO_ROOT / "reports" / "x"
    assert audit_cli.__module__.startswith("scripts.") and c8.OUT_DIR == "reports/portfolio/phase8_micro_audit"


P8_SCRIPTS: dict[str, set[str]] = {
    "run_phase8_p0_audit.py": BRANCH_RULES["portfolio"],
    "compare_phase8.py": BRANCH_RULES["portfolio"],
}
P8_MODULES = [REPO_ROOT / "src" / "portfolio" / name for name in ("audit_p0.py", "compare_p8.py")] + [
    REPO_ROOT / "src" / branch / f"{name}.py"
    for branch, names in (("cta", ("universe", "signals", "backtester", "pipeline")), ("oi_rev", ("universe", "signals", "backtester", "pipeline"))) for name in names
]


@pytest.mark.parametrize("script, allowed", sorted(P8_SCRIPTS.items()))
def test_phase8_entry_scripts_touch_only_allowed_branches(script: str, allowed: set[str]):
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / script)) <= allowed


@pytest.mark.parametrize("branch", sorted(BRANCH_RULES))
@pytest.mark.slow
def test_every_branch_module_still_depends_only_on_the_shared_base_and_its_own_modules(branch: str):
    files = sorted((REPO_ROOT / "src" / branch).rglob("*.py"))
    assert files
    for path in files:  # 阶段八在分支一与支柱 C 里各自读现货面板：谁都没有去 import src/carry
        assert src_roots(imported_modules(path)) <= BRANCH_RULES[branch], f"{path}"


@pytest.mark.slow
def test_importing_the_phase8_modules_never_loads_a_forbidden_branch():
    for code, banned in (
        ("src.cta.universe, src.cta.signals, src.cta.backtester, src.cta.pipeline", ("src.carry", "src.oi_rev", "src.meta_ai", "src.portfolio")),
        ("src.oi_rev.universe, src.oi_rev.signals, src.oi_rev.backtester, src.oi_rev.pipeline", ("src.cta", "src.carry", "src.meta_ai", "src.portfolio")),
        ("src.portfolio.audit_p0, src.portfolio.compare_p8, src.portfolio.pipeline, src.portfolio.tri_pipeline", ("src.meta_ai",)),
    ):
        out = subprocess.run(
            [sys.executable, "-c", f"import sys, {code}; print(sorted(m for m in sys.modules if m.startswith({banned!r})))"],
            capture_output=True, text=True, cwd=REPO_ROOT, check=True,
        ).stdout.strip()
        assert out == "[]", code


@pytest.mark.slow
def test_phase8_modules_and_scripts_have_no_hardcoded_absolute_paths_or_archive_references():
    assert len(P8_MODULES) == 10 and all(path.exists() for path in P8_MODULES)
    slash, backslash = chr(47), chr(92)
    drives = {f"{drive}:{sep}" for drive in "EC" for sep in (slash, backslash)}
    for path in P8_MODULES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value[:3] not in drives, f"{path}: 硬编码绝对路径 {node.value}"
                assert "archive/" not in node.value and "route_a" not in node.value, f"{path}: {node.value}"
                assert "http" not in node.value.lower(), f"{path}: {node.value}"
    for script in P8_SCRIPTS:
        text = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert f"E:{backslash}" not in text and f"C:{backslash}" not in text and "archive/" not in text and "http" not in text.lower(), script
    assert len(sorted((REPO_ROOT / "src" / "oi_rev").rglob("*.py"))) == 8  # 阶段八没有给支柱 C 增减模块（阶段六的 8 + 3 = 11 断言照旧成立）


# --------------------------------------------------------------------------------------
# 已入库汇总的逐字节回归（阶段八的六场实验跑完并入伙之后才有意义）
# --------------------------------------------------------------------------------------
P8_RUNS: dict[str, tuple[str, Any, Any]] = {  # run_id -> (配置, 参数解析器, 汇总写出函数)
    "p8_cta_s0_spot_matched": (S0_CONFIG, cp.load_cta_params, cp._write_summary_files),
    "p8_cta_s1_spot_confirm": (S1_CONFIG, cp.load_cta_params, cp._write_summary_files),
    "p8_oirev_m1_btc_eth_timing": (M1_CONFIG, ov.load_oi_params, ov._write_summary_files),
    "p8_oirev_m2_spot_absorb": (M2_CONFIG, ov.load_oi_params, ov._write_summary_files),
    "p8_ctrl_p1_cta09": (P109_CONFIG, pp.load_portfolio_params, pp._write_summary_files),
    "p8_ctrl_t2_pillar_svol": (T2PS_CONFIG, tq.load_tri_params, tq._write_summary_files),
}


def p8_report_dir(run_id: str) -> Path:
    branch = "portfolio" if "ctrl" in run_id else "cta" if "cta" in run_id else "oi_rev"
    return REPO_ROOT / "reports" / branch / run_id


def p8_reports_ready() -> bool:
    return all((p8_report_dir(run_id) / "summary.json").exists() for run_id in P8_RUNS)


def phase8_reports_ready() -> bool:
    return p8_reports_ready() and (REPO_ROOT / c8.AUDIT_JSON).exists()


@pytest.mark.skipif(not p8_reports_ready(), reason="阶段八的六场实验尚未运行")
@needs_dev_window_reports(*(p8_report_dir(run_id).relative_to(REPO_ROOT).as_posix() for run_id in P8_RUNS))
@pytest.mark.parametrize("run_id", sorted(P8_RUNS))
@pytest.mark.slow
def test_phase8_summaries_regenerate_byte_for_byte(run_id: str, tmp_path):
    # 历史档 · 真实归档复现：来源先过元数据核验（本机六场登记到 2026-11-30，skip、不读取——第三轮独立验收 §4）
    """阶段八六场实验的三个汇总文件，用当前代码 + 已入库的 summary.json 重新生成后逐字节相同
    （检出目录的绝对路径归一成仓内相对路径后比对，任意 ``git worktree`` 下结论相同）。"""
    config, loader, writer = P8_RUNS[run_id]
    committed = p8_report_dir(run_id)
    summary = json.loads((committed / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == run_id and summary["smoke"] is False
    writer(tmp_path, loader(load_config(config), run_id=run_id), summary, load_config(config))
    for name in SUMMARY_FILES:
        mine, saved = ((normalize_text((folder / name).read_text(encoding="utf-8")) for folder in (tmp_path, committed)))
        assert mine == saved, f"{run_id} 的 {name}"


P8_SOURCE_FOLDERS = (  # 阶段八两条入库复现用例读到的全部运行目录（仓内相对路径）：元数据核验只解析它们各自的配置快照
    *(p8_report_dir(run_id).relative_to(REPO_ROOT).as_posix() for run_id in P8_RUNS),
    *REAL_REPORTS.values(), "reports/carry/p7_carry_y2_broad", "reports/portfolio/p7_port_t4_rp_full", "reports/portfolio/p7_port_t5_rp_long_cta",
)


@pytest.mark.skipif(not phase8_reports_ready(), reason="阶段八的体检汇总与六场实验尚未入库")
@needs_dev_window_reports(*P8_SOURCE_FOLDERS)
def test_committed_comparison_matches_what_the_current_code_generates():
    """历史档 · 真实归档复现：入库的阶段八对比报告与当前代码从入库汇总重新生成的逐行相同。适用范围：来源的配置快照都登记在开发窗内的检出上
    才运行——本机登记到 2026-11-30（含封存期），按元数据核验 skip、不读取；对比模块的读取 / 裁决 / 排版另有合成输入上的用例
    （``write_fake_root``，见上；第三轮独立验收 §4）。"""
    saved = json.loads((REPO_ROOT / c8.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    report = c8.build_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])  # Gate 1 的状态以入库的为准
    assert saved["gate_1"] == "passed" and saved["gate_1_note"] and report["audit_source"] == c8.AUDIT_JSON == saved["audit_source"]
    assert all(report["events"][code]["leave_top2_sharpe"] is not None for code in ("O2", "M1", "M2"))
    assert all(row["n_events"] is None or row["n_events"] > 0 for row in report["table"])
    text = c8.comparison_markdown(report)
    assert_tables_well_formed(text)
    committed = (REPO_ROOT / c8.OUT_DIR / "comparison.md").read_text(encoding="utf-8").splitlines()
    assert committed[0] == f"# {c8.TITLE}" and committed[2].startswith("- 窗口：")
    assert committed[:3] == text.splitlines()[:3] and committed[4:] == text.splitlines()[4:]  # 只有生成时间那一行可以不同


def research_summary(run_id: str, start: str = "2023-12-01T00:00:00+00:00", end: str = "2026-11-30T23:00:00+00:00", smoke: bool = False) -> dict:
    return {"run_id": run_id, "smoke": smoke, "window": {"oos_start": start, "oos_end": end}}


def test_research_window_note_marks_later_phases_whose_window_touches_the_research_window():
    """P0-05：阶段八及以后（run_id 的阶段号 ≥ 8）、样本外窗口碰到 2023-12 ~ 2026-11 的正式运行才注明「历史研究对照窗」；
    更早阶段、冒烟与完全落在 2026-12 之后的窗口都不标。三个报告模块各有一份同口径的实现（分支隔离，不能互相导入）。"""
    notes = set()
    for module in (cp, ov, pp, tq):
        note = module.research_window_note(research_summary("p8_cta_s1_spot_confirm"))
        assert note and "历史研究对照窗" in note and "2026-12" in note
        assert module.research_window_note(research_summary("p12_forward_mix", start="2025-01-01T00:00:00+00:00", end="2027-06-30T23:00:00+00:00")) == note
        assert module.research_window_note(research_summary("p7_port_t3_rp_base")) is None  # 阶段七及更早的入库汇总不变
        assert module.research_window_note(research_summary("phase1_baseline_v1")) is None  # 不符合 p<N>_ 约定的 run_id
        assert module.research_window_note(research_summary("p8_cta_s1_spot_confirm", smoke=True)) is None  # 合成行情的窗口不是对照窗
        assert module.research_window_note(research_summary("p9_forward", start="2026-12-01T00:00:00+00:00", end="2027-06-30T23:00:00+00:00")) is None
        notes.add(note)
    assert len(notes) == 1


@pytest.mark.skipif(not p8_reports_ready(), reason="阶段八的六场实验尚未运行")
@needs_dev_window_reports(*P8_SOURCE_FOLDERS)
def test_phase8_summaries_carry_the_research_window_label_and_earlier_phases_do_not():
    """历史档 · 真实归档复现：入库的阶段八报告带「历史研究对照窗」标注、更早阶段的不带（窗口标注函数本身另有合成汇总上的用例，见上）。
    适用范围同上一条：来源的配置快照都登记在开发窗内的检出上才运行，本机按元数据核验 skip、不读取。"""
    for run_id in P8_RUNS:
        lines = (p8_report_dir(run_id) / "summary.md").read_text(encoding="utf-8").splitlines()
        assert lines[4].startswith("- 面板读取：") and lines[5].startswith("- 窗口性质：历史研究对照窗"), run_id  # 紧跟「面板读取 / 样本外窗口」一行
        assert "历史研究对照窗" not in (p8_report_dir(run_id) / "summary.json").read_text(encoding="utf-8")  # 只注明在报告里，汇总 JSON 不变
    for folder in (*REAL_REPORTS.values(), "reports/carry/p7_carry_y2_broad", "reports/portfolio/p7_port_t4_rp_full", "reports/portfolio/p7_port_t5_rp_long_cta"):
        assert "历史研究对照窗" not in (REPO_ROOT / folder / "summary.md").read_text(encoding="utf-8"), folder


# --------------------------------------------------------------------------------------
# 真实数据才会走到的分支：有择时成交时的诊断与报告渲染（合成行情的同步出清广度最多为 1，冒烟永远没有择时成交）
# --------------------------------------------------------------------------------------
def test_08_timing_audit_and_section_render_real_timing_trades_with_string_symbols():
    n = 112
    bars = timing_world(n)
    bars[ETH][8] = (101.5, 101.5, 101.5, 101.5, 0.0)
    rows = [oi_sig(4, **LONG_SIGNAL), oi_sig(4, symbol=OTHER, **LONG_SIGNAL), *quiet_bars(n, BTC)]
    rows += [row for row in quiet_bars(n, ETH) if row["close_time"] != at(8)]
    rows.append(oi_sig(8, symbol=ETH, close=102.0, ema_20=101.0))  # ETH 第 8 小时收盘站上自己的 EMA20 → 止盈；BTC 持有到 72h 时间止损
    rules = ob.OiRules(allow_short=False, timing_mode=ob.BTC_ETH_BREADTH)
    result = timing_run(oi_signals(rows), bars, n_hours=n, rules=rules)
    assert result.trades.select("symbol", "exit_reason").sort("symbol").rows() == [(BTC, ob.EXIT_TIME), (ETH, ob.EXIT_TP)]
    audit = ov.timing_audit(result.trades, result, rules)
    assert [row["symbol"] for row in audit["by_symbol"]] == [ETH, BTC]  # group_by 的键解包成字符串（不是单元组）；顺序 = 逐笔记录里首次出现的顺序
    assert all(isinstance(row["symbol"], str) for row in audit["by_symbol"])
    eth, btc = audit["by_symbol"]
    assert (audit["n_trades"], btc["n_trades"], eth["n_trades"]) == (2, 1, 1) and (audit["n_exit_tp"], btc["n_exit_tp"], eth["n_exit_tp"]) == (1, 0, 1)
    assert (audit["n_exit_time"], eth["win_rate"], eth["n_exit_stop"]) == (1, 1.0, 0) and eth["sum_net_pnl"] > 0
    assert audit["n_trades"] == sum(row["n_trades"] for row in audit["by_symbol"]) and audit["sum_net_pnl"] == pytest.approx(btc["sum_net_pnl"] + eth["sum_net_pnl"])
    assert (audit["n_timing_triggers"], audit["max_breadth"], audit["min_breadth"], audit["max_single_weight"]) == (1, 2, 2, 0.30)
    assert json.loads(json.dumps(audit))["by_symbol"][0]["symbol"] == ETH  # 汇总要能原样写进 summary.json
    section = ov.timing_section(audit)
    text = orr.markdown_report(["# test"], [section])
    assert_tables_well_formed(text)
    assert "BTC：笔数 / 胜率 / 净损益 / 其中硬止损" in text and "ETH：笔数 / 胜率 / 净损益 / 其中硬止损" in text and "BTC / ETH / 2" in text
    assert len(orr.rich_tables([section])) == 1 and section.rows[-2][1].startswith("1 / 100.00% / ") and section.rows[-1][1].startswith("1 / 0.00% / ")  # ETH / BTC
    empty = ov.timing_audit(result.trades.filter(pl.col("mechanism") != ob.MECH_TIMING), result, rules)  # 已平仓记录里没有择时成交
    assert empty["n_trades"] == 0 and empty["by_symbol"] == [] and "BTC：笔数" not in orr.markdown_report(["# test"], [ov.timing_section(empty)])
