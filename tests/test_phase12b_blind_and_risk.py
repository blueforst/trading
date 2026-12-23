"""阶段十二-B 的测试（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md 第 5 节 Gate 1；修订 docs/PHASE12B_AMENDMENT_01.md）。

覆盖：
1. **数据适配器**：因果过滤（被剔除的行必是引擎判为无效的 K 线；成交量缺失而价格有效的行被剔除时直接报错）、同名复用断层的识别
   与拆分、资金费只按结算自身的 ``calc_time`` 挂接（含最后一小时的毫秒抖动）、封存右端、重叠窗核验的判定、对未来数据的零依赖；
2. **1000 倍合约的换算方向**（修订 2）：主线公式 ``perp_close / (multiplier × spot_close)`` 在「永续价 = 1000 × 现货价」的合成配对上
   给出 1，方向写反会得到 10^6 而被币池拒绝；
3. **开关默认关闭 = 零回归**：``carry_only`` 与 ``execution_delay_hours = 0`` 时账本、逐笔记录与阶段十二-A 的路径逐位相同（0.00e+00）；
4. **all_perp_deleverage**：合成闪崩行情下把盘后杠杆压回目标、资产负债表与归因恒等式误差 ≤ 1e-12、紧急 Taker 费率、OI 逐笔表并回；
5. **execution_delay_hours = 1**：严格在 01:00 open 成交，不读 00:00 当根的收盘价；
6. **AST 隔离**：五个分支与组合层零互相导入、零导入 ``src/data_ext`` 与 ``src/joint``；
7. 配置：阶段十二-B 的每份配置相对其基准只差登记过的键；编排层的范围开关与报告。
"""
from __future__ import annotations

import copy
import json
import re
import shutil
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import needs_dev_window_reports
import yaml

from scripts.build_p12b_ext_panels import overlap_verdict
from src.carry import backtester as cb
from src.carry import metrics as cm
from src.carry import universe as cu
from src.carry.spot_data import pair_candidates
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.data.panel_builder import PANEL_SCHEMA
from src.indep_ai import backtester as bt
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un
from src.joint import compare_p12b as cc
from src.joint import data_ext_adapter as ad
from src.joint import p12b_pipeline as pb
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from src.joint import report as jr
from src.oi_rev import backtester as ob
from src.oi_rev import pipeline as ov
from src.oi_rev import universe as ou
from src.config import REPO_ROOT, load_config
from test_phase4_cta import T0, bar, breakout, panel_from, signal_frame
from test_phase5_carry import COST, HOUR, assert_tables_well_formed, make_bars, universe_frames, UNIVERSE
from test_phase5_portfolio import FEE, SYM, hand_carry, hand_carry_inputs, hand_cta, hand_cta_inputs, no_btc, pair
from test_phase6_oi import LONG_SIGNAL, signals as oi_signals
from test_phase6_tri_pillar import OI_SYM, hand_oi, oi_signal
from test_phase12a_quad_and_tcn import A3_CONFIG, AI_COST, JOINT_CONFIGS, JOINT_DIR, MAPPED, Q0, Q1, Q2, RED_LINE_DAYS, differences, flat, hand_predictions, read, redirected
from test_data_ext_isolation import imported_roots
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase9_indep_ai import FIVE_BRANCH_RULES

UTC = T0.tzinfo
H = timedelta(hours=1)
MAKER_COST = cb.CarryCost(0.0003, 1.25, 0.0008, 0.00075, 0.001)  # 小资金 Maker 档：常规 0.03% / 0.075%，紧急 Taker 0.08% / 0.10%


# ======================================================================================
# 一、数据适配器：因果过滤、复用断层、资金费挂接、封存、重叠窗判定
# ======================================================================================
def bars(symbol: str, start, n: int, price: float, volume: float = 1.0) -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": [symbol] * n, "open_time": [start + i * H for i in range(n)],
        "open": [price] * n, "high": [price] * n, "low": [price] * n, "close": [price] * n, "volume": [volume] * n,
        "quote_volume": [price * volume] * n, "count": [1] * n, "taker_buy_volume": [0.5] * n, "taker_buy_quote_volume": [0.5 * price] * n,
    })


def test_causal_filter_drops_every_zero_volume_row_and_never_an_engine_valid_bar():
    traded, frozen, other = bars("A/USDT:USDT", T0, 3, 10.0), bars("A/USDT:USDT", T0 + 3 * H, 2, 10.0, volume=0.0), bars("B/USDT:USDT", T0, 2, 5.0)
    raw = pl.concat([traded, frozen, other])
    kept, stats = ad.drop_frozen_rows(raw)
    assert kept.height == 5 and stats["n_dropped"] == 2 and stats["n_traded_among_dropped"] == 0 and stats["n_symbols_with_dropped"] == 1
    assert kept.equals(pl.concat([traded, other]))  # 只读该行自身的成交量：保留的行一个值都不动
    # 成交量缺失但价格与成交额为正的行被剔除 = 改变了引擎看到的有效行集合：必须报错，而不是悄悄导出
    broken = raw.with_columns(pl.when(pl.col("symbol") == "B/USDT:USDT").then(None).otherwise(pl.col("volume")).alias("volume"))
    with pytest.raises(ValueError, match="仍有效的 K 线"):
        ad.drop_frozen_rows(broken)
    # 因果性：任意一行是否被剔除只取决于它自己的成交量——篡改之后的小时不改变之前小时的去留
    prefix = raw.filter(pl.col("open_time") < T0 + 3 * H)
    kept_prefix, _ = ad.drop_frozen_rows(prefix)
    assert kept_prefix.equals(kept.filter(pl.col("open_time") < T0 + 3 * H))


def test_reuse_breaks_are_split_into_old_and_new_series_and_luna_style_gaps_are_recognised():
    old = bars("LUNA/USDT", T0, 48, 0.00005)
    new = bars("LUNA/USDT", T0 + 486 * H, 24, 8.5558)  # 上一根是第 47 小时：跨 439 小时缺口之后向上跳 17 万倍（同名复用 / 面值变更）
    crash = pl.concat([bars("X/USDT", T0, 10, 1.0), bars("X/USDT", T0 + 10 * H, 10, 0.05)])  # 相邻暴跌 20 倍：真实行情，不拆
    halt = pl.concat([bars("Y/USDT", T0, 10, 1.0), bars("Y/USDT", T0 + 210 * H, 10, 0.01)])  # 跨缺口向下跳：无法与停牌跳空区分，不拆
    spot = pl.concat([old, new, crash, halt]).sort("symbol", "open_time")
    jumps = ad.price_jumps(spot)
    assert jumps.height == 3 and dict(zip(jumps.sort("symbol")["symbol"], jumps["direction"], strict=True)) == {"LUNA/USDT": "up", "X/USDT": "down", "Y/USDT": "down"}
    breaks = ad.reuse_breaks(jumps)
    assert breaks["symbol"].to_list() == ["LUNA/USDT"] and breaks["open_time"].to_list() == [T0 + 486 * H] and breaks["gap_hours"].to_list() == [439]
    split = ad.split_reuse(spot, breaks, symbol_col="symbol", time_col="open_time")
    assert split.filter(pl.col("symbol") == "LUNA_OLD/USDT").height == 48 and split.filter(pl.col("symbol") == "LUNA/USDT").height == 24
    assert split.drop("symbol").sort("open_time").equals(spot.drop("symbol").sort("open_time"))  # 改名只换标识，不换任何取值
    assert ad.old_symbol("LUNA/USDT:USDT") == "LUNA_OLD/USDT:USDT" and ad.old_symbol("COCOS/USDT") == "COCOS_OLD/USDT"
    assert ad.KNOWN_REUSE_SYMBOLS == frozenset({"LUNA/USDT", "COCOS/USDT"})
    # 断层之后的结算不挂到旧序列上；断点之前同名永续一并改名，Carry 仍能把旧永续与旧现货配成一对
    perp = bars("LUNA/USDT:USDT", T0 + 24 * H, 24, 60.0)
    mark = bars("LUNA/USDT:USDT", T0 + 24 * H, 24, 60.01).select("symbol", "open_time", "close")
    funding = pl.DataFrame({
        "symbol": ["LUNA/USDT:USDT"] * 3, "calc_time": [T0 + 32 * H, T0 + 40 * H, T0 + 16 * H],
        "funding_rate": [0.0001, -0.0002, 0.0003], "source": ["monthly", "rest", "monthly"],
    })
    panel, stats = ad.assemble_perp_panel(pl.concat([perp, bars("LUNA/USDT:USDT", T0 + 48 * H, 4, 0.01, volume=0.0)]), mark, funding, ad._rename_break_symbols(breaks, ":USDT"))
    assert dict(panel.schema) == dict(PANEL_SCHEMA) and panel.height == 24 and stats["n_dropped"] == 4
    assert set(panel["symbol"].to_list()) == {"LUNA_OLD/USDT:USDT"}
    assert panel.filter(pl.col("timestamp") == T0 + 32 * H)["funding_rate"].to_list() == [0.0001]
    assert panel.filter(pl.col("timestamp") == T0 + 40 * H)["funding_rate"].to_list() == [-0.0002]
    assert panel["mark_close"].to_list() == [60.01] * 24


def test_funding_attaches_by_its_own_calc_time_and_the_last_hour_keeps_millisecond_jitter():
    klines = bars("A/USDT:USDT", T0, 6, 10.0)
    mark = bars("A/USDT:USDT", T0, 6, 10.01).select("symbol", "open_time", "close")
    funding = pl.DataFrame({
        "symbol": ["A/USDT:USDT"] * 3,
        "calc_time": [T0 + 2 * H + timedelta(milliseconds=1), T0 + 5 * H + timedelta(milliseconds=4), T0 + 9 * H],
        "funding_rate": [0.0001, -0.0003, 0.0009], "source": ["monthly", "rest", "rest"],
    })
    no_breaks = pl.DataFrame(schema={"symbol": pl.String, "open_time": pl.Datetime("ms", "UTC")})
    panel, stats = ad.assemble_perp_panel(klines, mark, funding, no_breaks)
    assert panel.height == 6 and stats["n_dropped"] == 0 and dict(panel.schema) == dict(PANEL_SCHEMA)
    assert panel["funding_rate"].to_list() == [0.0, 0.0, 0.0001, 0.0, 0.0, -0.0003]  # 只按 calc_time 向下取整挂接；没有 K 线的结算不引入新行
    assert panel["mark_close"].to_list() == [10.01] * 6
    assert ad.funding_read_end(T0 + 5 * H) == T0 + 5 * H + timedelta(hours=1, milliseconds=-1)  # 最后一小时整小时读进来（毫秒抖动不丢结算）
    assert ad.funding_read_end(None) == ad.PANEL_END + timedelta(hours=1, milliseconds=-1) < ad.SEALED_FROM
    stamped = klines.rename({"open_time": "timestamp"}).with_columns(pl.col("timestamp").cast(PANEL_SCHEMA["timestamp"]))
    with pytest.raises(ValueError, match="同一合约同一小时出现多条"):
        ad.attach_funding(stamped, pl.concat([funding, funding.head(1)]))


def test_sealed_end_refuses_to_read_past_the_seal():
    assert ad.sealed_end(None) == ad.PANEL_END == ad.SEALED_FROM - H and ad.SEALED_FROM.isoformat() == "2026-12-01T00:00:00+00:00"
    assert ad.sealed_end(ad.SEALED_FROM.date() - timedelta(days=1)) == ad.PANEL_END  # 给日期 = 当天最后一小时
    with pytest.raises(ValueError, match="封存"):
        ad.sealed_end(ad.SEALED_FROM)
    with pytest.raises(ValueError, match="封存"):
        ad.sealed_end(ad.SEALED_FROM + 30 * 24 * H)


def test_overlap_verdict_follows_the_published_quality_report_caliber():
    def overlap(**changes: object) -> dict:
        base = {
            "max_ohlcv_mismatch": 0, "mark_close": {"n_mismatch_among_present": 0, "n_ext_null_orig_present": 0, "n_orig_null_filled_by_ext": 0},
            "only_orig": {"n_engine_valid": 0}, "funding": {"n_orig_nonzero_mismatch": 0}, "valid_rows": {"n_valid_only_ext": 0},
        }
        for key, value in changes.items():
            base[key] = {**base[key], **value} if isinstance(value, dict) else value  # type: ignore[index]
        return base

    assert overlap_verdict(overlap())["passed"]
    filled = overlap_verdict(overlap(mark_close={"n_orig_null_filled_by_ext": 16_428}))
    assert filled["passed"] and filled["original_mark_close_values_reproduced"]  # 现有面板的下载缺口被补齐：不算偏差
    assert not overlap_verdict(overlap(max_ohlcv_mismatch=1))["passed"]
    assert not overlap_verdict(overlap(mark_close={"n_mismatch_among_present": 1}))["passed"]
    assert not overlap_verdict(overlap(mark_close={"n_ext_null_orig_present": 1}))["passed"]  # 现有面板有值而导出面板丢了：偏差
    assert not overlap_verdict(overlap(only_orig={"n_engine_valid": 1}))["passed"]  # 仅现有面板有的有效行：因果过滤剔多了
    assert not overlap_verdict(overlap(funding={"n_orig_nonzero_mismatch": 5}))["passed"]


# ======================================================================================
# 二、1000 倍合约的换算方向（修订 2）：主线公式 perp_close / (multiplier × spot_close)
# ======================================================================================
def thousand_x(perp_price: float) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """把套利币池测试里的 A 这一对当成 1000 倍合约：永续改名 ``1000A/USDT:USDT``（配对乘数 1000），永续价格由参数给定。"""
    perp, spot, _ = universe_frames()
    is_a = pl.col("symbol") == "A/USDT:USDT"
    renamed = perp.with_columns(*[pl.when(is_a).then(pl.lit(perp_price)).otherwise(pl.col(name)).alias(name) for name in ("open", "high", "low", "close")])
    renamed = renamed.with_columns(pl.when(is_a).then(pl.lit("1000A/USDT:USDT")).otherwise(pl.col("symbol")).alias("symbol"))
    pairs = pair_candidates(renamed["symbol"].unique().to_list(), spot["spot_symbol"].unique().to_list())
    return renamed, spot, pairs


def test_thousand_x_perp_prices_are_1000_times_spot_and_the_mainline_ratio_is_one():
    perp, spot, pairs = thousand_x(100_000.0)  # 现货价 100 × 乘数 1000
    row = pairs.filter(pl.col("perp_symbol") == "1000A/USDT:USDT").row(0, named=True)
    assert (row["spot_symbol"], row["multiplier"]) == ("A/USDT", 1000)
    universes = cu.monthly_universes(perp, spot, pairs, T0, T0, UNIVERSE)
    mine = universes.filter(pl.col("perp_symbol") == "1000A/USDT:USDT").row(0, named=True)
    assert mine["ratio_median"] == pytest.approx(1.0, rel=1e-12) and mine["eligible"] and mine["pool_rank"] == 1  # 主线公式：配对正确 → 入池
    # 方向写反（把永续价当成现货的 1/1000 去缩放）：主线公式给出 10^-3，被币池的 [0.85, 1.15] 价格比门槛拒绝
    wrong, _, wrong_pairs = thousand_x(0.1)
    reason = cu.monthly_universes(wrong, spot, wrong_pairs, T0, T0, UNIVERSE).filter(pl.col("perp_symbol") == "1000A/USDT:USDT")["reason"][0]
    assert reason == "price_ratio"
    # 反着写公式（multiplier × perp / spot）在正确数据上得到 10^6，同样落在门槛之外
    assert 1000 * 100_000.0 / 100.0 == 1e6 and not (cu.CarryUniverseParams().ratio_min <= 1e6 <= cu.CarryUniverseParams().ratio_max)
    # 适配器审计里的乘数核对：永续价 / 现货价 的中位数是 1000，主线价格比约等于 1
    window = dict(start=T0 - 72 * H, end=T0)
    panel = perp.select("symbol", "timestamp", "close")
    spot_panel = spot.select("spot_symbol", "timestamp", "close")
    check = ad.multiplier_check(panel, spot_panel, **window)
    assert [(item["perp_symbol"], item["multiplier"], item["n_hours"]) for item in check] == [("1000A/USDT:USDT", 1000, 72)]
    assert check[0]["median_perp_over_spot"] == pytest.approx(1000.0) and check[0]["ratio_median"] == pytest.approx(1.0, rel=1e-12)


# ======================================================================================
# 三、合成闪崩行情上的四支柱账户（降杠杆开关的测试夹具）
# ======================================================================================
WIDE_CTA = replace(cta.RuleParams(), k_atr=1e4)  # 止损线放到远处：闪崩时 CTA 不被止损平掉，四条腿都留在场内
WIDE_CTA_SIZING = replace(cta.SizingParams(), risk_per_trade=0.008 * 1e4 / 3.0, max_coin_weight=0.6, max_gross_leverage=1.2)  # 定仓与原规则相同


def crash_path(n: int, crash: float, at: int = 30) -> np.ndarray:
    path = np.full(n, 100.0)
    path[at:] = 100.0 * (1.0 - crash)
    return path


def crash_run(
    n: int, crash: float, guard: qp.MarginGuard | None, *, with_ai: bool = True, missing: tuple[int, ...] = (),
    carry_cost: cb.CarryCost | None = None, fee: float = FEE, taker: float | None = None, ai_cost: bt.CostSpec | None = None,
) -> qp.QuadResult:
    """四条腿都持多（Carry 为对冲的现货多 + 永续空）的手工行情：价格恒定 100，第 30 小时起全部合约闪崩 ``crash`` 后横盘。
    ``missing`` 里的小时永续 K 线缺线。AI 腿在第 0 小时（00:00 UTC 决策点）按强预测做多。"""
    path, end = crash_path(n, crash), T0 + (n - 1) * HOUR
    carry_cost = cb.CarryCost() if carry_cost is None else carry_cost
    ai_cost = AI_COST if ai_cost is None else ai_cost
    carry_bars = make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")), spot=path)
    hours = [h for h in range(n) if h not in missing]
    panel = panel_from({SYM: {h: (float(path[h]),) * 4 + (0.0,) for h in hours}}, start=T0)
    cta_in = cp.CtaInputs(  # 与 test_phase5_portfolio.hand_cta_inputs 同一构造，只是价格带一条闪崩路径
        pools=pl.DataFrame(), members={T0: [SYM]}, signals=signal_frame(SYM, [breakout(4, 100.0, score=0.5), bar(500, 100.0, -0.5)], start=T0),
        bars=cta.build_hourly_bars(panel, [SYM], T0, end), btc_bars=cta.build_hourly_bars(panel, [], T0, end), btc_ret=no_btc(),
    )
    oi_panel = panel_from({OI_SYM: {h: (float(path[h]),) * 4 + (0.0,) for h in hours}}, start=T0)
    oi_params = hand_oi(end)
    oi_params = replace(
        oi_params, rules=replace(oi_params.rules, stop_k_atr=1e6),
        sizing=replace(oi_params.sizing, risk_per_trade=oi_params.sizing.risk_per_trade * 1e6 / oi_params.rules.stop_k_atr, max_gross_leverage=0.6),
    )
    oi_in = ov.OiInputs(
        universes=pl.DataFrame(schema=ou.POOL_SCHEMA), pools={T0: [OI_SYM]}, signals=oi_signals([oi_signal(4, OI_SYM, **LONG_SIGNAL)]),
        bars=ob.build_oi_bars(oi_panel, [OI_SYM], T0, end), btc_ret=no_btc(),
    )
    dense = un.build_dense(panel, T0, end)
    big = dict(weight_state_mode=bt.MTM, decision_hours=24, signal_mode=bt.RAW, target_vol_ann=1.5, n_eff=1.0, max_single_weight=1.0, max_gross_leverage=1.0)
    rules = bt.TradingRules(**big)
    leg = None if not with_ai else qp.AiLeg(dense, {T0: [SYM]}, hand_predictions(dense, {0: {SYM: 0.02}}), rules, ai_cost)
    return qp.run_quad(
        cta_in, hand_cta(end, WIDE_CTA, WIDE_CTA_SIZING), hand_carry_inputs(carry_bars), hand_carry(end, cb.AccountParams()), carry_cost, oi_in, oi_params,
        cta_cost=fee, cta_fee_taker=taker, oi_cost=fee, oi_fee_taker=taker, ai=leg, guard=guard,
    )
# ======================================================================================
# 四、开关默认关闭 = 零回归；all_perp_deleverage；execution_delay_hours
# ======================================================================================
def assert_same_run(left: qp.QuadResult, right: qp.QuadResult) -> None:
    """两场回放的账本、权益与四条腿的逐笔记录逐位相同（0.00e+00），且都没有降杠杆。"""
    assert left.ledger.equals(right.ledger) and np.abs(left.equity - right.equity).max() == 0.0
    assert left.cta_result.trades.equals(right.cta_result.trades) and left.cta_result.stops.equals(right.cta_result.stops)
    assert left.carry_result.trades.equals(right.carry_result.trades) and left.carry_result.fills.equals(right.carry_result.fills)
    assert left.oi_result.trades.equals(right.oi_result.trades)
    if left.ai_result is None:
        assert right.ai_result is None
    else:
        assert left.ai_result.fills.equals(right.ai_result.fills) and left.ai_result.trace.equals(right.ai_result.trace)
    assert left.deleverage is None and right.deleverage is None


@pytest.mark.parametrize("with_ai", [False, True])
def test_carry_only_guard_and_zero_delay_are_bit_for_bit_the_phase_12a_account(with_ai: bool):
    reference = crash_run(60, 0.7, None, with_ai=with_ai)  # 闪崩 70%：盘后保证金率 < 30%，原规则的「只减半 Carry」照常触发
    explicit = crash_run(60, 0.7, qp.MarginGuard(qp.CARRY_ONLY), with_ai=with_ai)
    assert_same_run(reference, explicit)
    fired = reference.carry_result.counts["margin_guard_hours"]
    assert (fired >= 1) is with_ai  # 挂了 AI 腿时闪崩 70% 让保证金率跌破 30%：原规则的「只减半 Carry」在两场里都照常触发；不挂 AI 时杠杆不够高
    if with_ai:
        assert reference.carry_result.counts["n_halvings"] >= 2 and reference.carry_result.fills.filter(pl.col("reason") == "margin_halve").height > 0
        assert reference.ai_result.fills["kind"][0] == "open" and reference.ai_result.fills["time"][0] == T0  # 缺省延迟 0：决策当刻的 open 成交
        assert set(reference.ai_result.fills["time"].dt.hour().to_list()) == {0}  # 每天 00:00 UTC 决策、00:00 成交（闪崩后第 48 小时有一笔调仓）


def deleverage_run(crash: float, n: int = 60, **kwargs) -> tuple[qp.QuadResult, qp.QuadResult]:
    """同一行情下开 / 不开 all_perp_deleverage 的两场回放（Maker 档费率：常规永续 0.03% / 现货 0.075%，紧急 Taker 0.08% / 0.10%）。"""
    costs = dict(carry_cost=MAKER_COST, fee=0.0003, taker=0.0008, ai_cost=bt.CostSpec(0.0003, 0.0008, bt.MAKER))
    return crash_run(n, crash, qp.MarginGuard(qp.DELEVERAGE_MODE), **costs, **kwargs), crash_run(n, crash, None, **costs, **kwargs)


def test_all_perp_deleverage_pulls_the_after_hours_leverage_back_to_the_target_at_taker_rates():
    result, reference = deleverage_run(0.6)
    ledger, stats = result.ledger, result.deleverage
    assert stats is not None and stats["mode"] == qp.DELEVERAGE_MODE
    assert (stats["n_triggers"], stats["n_executions"], stats["n_by_leverage"], stats["n_by_margin_ratio"], stats["n_unexecuted_end"]) == (1, 1, 1, 0, 0)
    event, = stats["events"]
    before, at, after = ledger.row(30, named=True), ledger.row(31, named=True), ledger.row(32, named=True)
    assert event["trigger_index"] == 30 and event["index"] == 31 and event["time"] == T0 + 31 * H  # 盘后触发，下一小时开盘执行
    assert ledger.head(31).equals(reference.ledger.head(31))  # 触发之前两场逐位相同
    leverage = before["perp_gross_notional"] / before["futures_equity"]
    assert leverage > 2.5 and leverage == pytest.approx(event["leverage_after_hours"]) and event["by_leverage"] and not event["by_margin_ratio"]
    assert before["margin_ratio"] == pytest.approx(event["margin_ratio_after_hours"]) and before["margin_ratio"] > 0.30 and before["margin_guard"] is False
    factor = min(1.0, 2.0 * before["futures_equity"] / before["perp_gross_notional"])
    assert event["factor"] == pytest.approx(factor, rel=1e-12) and 0.0 < factor < 1.0
    for column in ("cta_gross_notional", "carry_perp_notional", "oi_gross_notional", "ai_gross_notional"):  # 四条腿按同一系数减仓
        assert at[column] == pytest.approx(factor * before[column], rel=1e-9), column
    after_leverage = at["perp_gross_notional"] / at["futures_equity"]
    assert after_leverage <= 2.0 * (1.0 + 1e-9) and at["margin_ratio"] >= 0.40  # 盘后杠杆压回目标以内，保证金率回到 40% 以上
    assert stats["max_leverage_after_hours_post_execution"] == pytest.approx(after_leverage) and stats["n_executions_above_target"] == 0
    assert after["perp_gross_notional"] == pytest.approx(at["perp_gross_notional"])  # 减完之后横盘：不再反复触发
    # 费用口径：全部按紧急 Taker 费率（永续 0.08% / 现货 0.10%），绝不按 Maker 档的常规 0.03% / 0.075%
    fees, traded = stats["fees"], stats["traded_notional"]
    for leg in ("cta", "oi", "ai"):
        assert fees[leg] == pytest.approx(traded[leg] * 0.0008, rel=1e-12) and traded[leg] > 0.0, leg
    assert fees["carry"] == pytest.approx(traded["carry"] / 2.0 * (0.0010 + 0.0008), rel=1e-12)  # 基差为 0：现货与永续各占一半成交名义
    assert stats["fees_total"] == pytest.approx(sum(fees.values()), rel=1e-12)
    fills = result.ai_result.fills
    done = fills.filter(pl.col("kind") == qp.DELEVERAGE)
    assert done.height == 1 and (done["time"][0], done["price"][0], done["fee_rate"][0], done["priced_by"][0]) == (T0 + 31 * H, 40.0, 0.0008, "open")
    assert done["notional"][0] == pytest.approx(-(1.0 - factor) * before["ai_gross_notional"], rel=1e-9)
    assert fills.filter(pl.col("kind") != qp.DELEVERAGE)["time"].unique().to_list() == [T0] and result.ai_result.counts["n_fills"] == 1
    carry = result.carry_result.fills.filter(pl.col("reason") == qp.DELEVERAGE)
    assert carry.height == 4 and set(carry["action"]) == {cb.HALVE}  # 两个配对 × 两条腿
    rates = {leg: float(part["fee"].sum()) / float(part["notional"].sum()) for (leg,), part in carry.group_by("leg")}
    assert rates == {"spot": pytest.approx(0.0010, rel=1e-12), "perp": pytest.approx(0.0008, rel=1e-12)}
    # 取代而不是叠加：Carry 只被降杠杆减过（每对各一次），这一小时没有额外的「保证金警戒减半」
    assert ledger["carry_n_halvings"][31] == 2 and int(ledger["carry_n_halvings"].sum()) == 2
    # CTA 用自带的分批字段；OI_Rev 没有部分减仓字段，降杠杆落袋的损益与费用由联合层记账后并回它的逐笔表
    cta_trade, oi_trade = result.cta_result.trades.row(0, named=True), result.oi_result.trades.row(0, named=True)
    assert cta_trade["is_open"] and cta_trade["fee_exit"] == pytest.approx(fees["cta"], rel=1e-12)
    assert oi_trade["is_open"] and oi_trade["fee_exit"] == pytest.approx(fees["oi"], rel=1e-12)
    assert oi_trade["price_pnl"] == pytest.approx(stats["realized"]["oi"] + (40.0 - oi_trade["entry_price"]) * oi_trade["qty"] * factor, rel=1e-9)
    for trade in (cta_trade, oi_trade):
        assert trade["net_pnl"] == pytest.approx(trade["price_pnl"] - trade["fee_open"] - trade["fee_exit"] + trade["funding_pnl"], abs=1e-15)
    assert ledger["oi_traded_notional"][31] > 0.0 and ledger["oi_realized_pnl"][31] == pytest.approx(stats["realized"]["oi"], rel=1e-9)
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] <= 1e-12 and check["max_attribution_error"] <= 1e-12
    keys = qd.deleverage_account_keys(stats)  # 汇总小节的平铺键
    assert keys["deleverage_n_triggers"] == 1 and keys["deleverage_fees_cta"] == pytest.approx(fees["cta"]) and not any(isinstance(v, str) for v in keys.values())


def test_margin_ratio_trigger_replaces_the_carry_only_halving():
    result, reference = deleverage_run(0.7)
    stats = result.deleverage
    assert stats is not None and (stats["n_by_margin_ratio"], stats["n_by_leverage"]) == (1, 1)  # 闪崩 70%：两个条件都满足
    ledger = result.ledger
    assert ledger["margin_guard"][30] is True and ledger["margin_ratio"][30] < 0.30
    assert int(ledger["carry_n_halvings"].sum()) == 2 * stats["n_executions"]  # 只有降杠杆对 Carry 的减仓，没有再叠加一次减半
    assert result.carry_result.fills.filter(pl.col("reason") == "margin_halve").height == 0
    assert ledger["carry_perp_notional"][31] == pytest.approx(stats["events"][0]["factor"] * ledger["carry_perp_notional"][30], rel=1e-9)
    assert reference.carry_result.counts["n_halvings"] >= 2  # 原规则在同一段行情里只减半 Carry
    assert reference.carry_result.fills.filter(pl.col("reason") == "margin_halve").height == 2 * reference.carry_result.counts["n_halvings"]
    assert ledger["perp_gross_notional"][31] / ledger["futures_equity"][31] <= 2.0 * (1.0 + 1e-9)


def test_without_a_trigger_the_deleverage_mode_leaves_the_ledger_untouched():
    result, reference = deleverage_run(0.2)
    stats = result.deleverage
    assert stats is not None and stats["n_triggers"] == 0 and stats["events"] == [] and stats["fees_total"] == 0.0
    assert result.ledger.equals(reference.ledger) and stats["max_leverage_after_hours_at_trigger"] is None


def test_deleverage_prices_a_missing_bar_at_the_last_valid_close():
    result, _ = deleverage_run(0.6, missing=(31,))  # 执行小时永续 K 线缺线
    stats = result.deleverage
    assert stats is not None and stats["n_executions"] == 1
    done = result.ai_result.fills.filter(pl.col("kind") == qp.DELEVERAGE)
    assert done.height == 1 and (done["time"][0], done["price"][0], done["priced_by"][0]) == (T0 + 31 * H, 40.0, "last_close")
    assert result.cta_result.trades["exit_reason"].to_list() == ["open"] and result.oi_result.trades["is_open"].to_list() == [True]  # 缺线一小时：不被强平


def test_a_blown_futures_equity_closes_everything_and_still_balances():
    result = crash_run(40, 0.85, qp.MarginGuard(qp.DELEVERAGE_MODE))  # 期货保证金权益转负：减仓系数为 0，四条腿全部平掉
    stats, ledger = result.deleverage, result.ledger
    assert stats is not None and stats["n_executions"] == 1 and stats["events"][0]["factor"] == 0.0 and stats["n_positions_closed_total"] == 4
    at = ledger.row(31, named=True)
    assert at["perp_gross_notional"] == 0.0 and (at["n_pairs"], at["n_long"], at["n_ai_long"]) == (0, 0, 0)
    assert result.carry_result.trades["exit_reason"].unique().to_list() == [qp.DELEVERAGE] and not result.carry_result.trades["is_open"].any()
    assert result.cta_result.trades["exit_reason"].unique().to_list() == [qp.DELEVERAGE]
    assert set(result.ai_result.fills["kind"].to_list()) == {"open", qp.DELEVERAGE} and result.ai_result.pnl["unrealized_end"] == 0.0
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] <= 1e-12 and check["max_attribution_error"] <= 1e-12


def test_a_trigger_on_the_last_hour_is_counted_but_cannot_execute():
    result = crash_run(31, 0.6, qp.MarginGuard(qp.DELEVERAGE_MODE))
    stats = result.deleverage
    assert stats is not None and (stats["n_triggers"], stats["n_executions"], stats["n_unexecuted_end"]) == (1, 0, 1)


def dense_of(first: tuple, n: int = 48) -> un.DensePanel:
    rows = {h: (100.0, 100.0, 100.0, 100.0, 0.0) for h in range(n)}
    rows[0], rows[1] = first, (120.0, 121.0, 119.0, 120.5, 0.0)  # 00:00 当根：开盘 100；01:00 那根：开盘 120、收盘 120.5
    return un.build_dense(panel_from({SYM: rows}, start=T0), T0, T0 + (n - 1) * HOUR)


CALM, WILD = (100.0, 101.0, 99.0, 100.5, 0.0), (100.0, 400.0, 1.0, 380.0, 0.0)  # 00:00 当根的收盘 / 最高 / 最低随意改动


def delay_run(first: tuple, delay: int) -> qp.QuadResult:
    n, end, dense = 48, T0 + 47 * H, dense_of(first)
    rules = bt.TradingRules(**{**MAPPED, "decision_hours": 24, "signal_mode": bt.RAW})
    leg = qp.AiLeg(dense, {T0: [SYM]}, hand_predictions(dense, {0: {SYM: 0.02}}), rules, AI_COST, execution_delay_hours=delay)
    return qp.run_quad(
        hand_cta_inputs(n, []), hand_cta(end, cta.RuleParams()), hand_carry_inputs(make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")))),
        hand_carry(end, cb.AccountParams()), COST, cta_cost=FEE, ai=leg,
    )


def test_execution_delay_fills_at_the_01_open_and_never_reads_the_00_bar():
    on_time, delayed, later = delay_run(CALM, 0), delay_run(CALM, 1), delay_run(CALM, 2)
    first = on_time.ai_result.fills.row(0, named=True)
    assert (first["time"], first["price"], first["priced_by"]) == (T0, 100.0, "open")  # 缺省：00:00 决策、00:00 open 成交
    first = delayed.ai_result.fills.row(0, named=True)
    assert (first["time"], first["price"], first["priced_by"], first["kind"]) == (T0 + H, 120.0, "open", "open")  # 延迟 1 小时：01:00 open
    assert first["notional"] == pytest.approx(on_time.ai_result.fills["notional"][0], rel=1e-12)  # 仍按决策时点的目标名义成交
    assert first["fee"] == pytest.approx(abs(first["notional"]) * 0.0008, rel=1e-12)
    assert delayed.ai_result.fills.height == 1 and delayed.ai_result.trace.row(0) == on_time.ai_result.trace.row(0)  # 00:00 的决策本身一个数都没变
    assert delayed.ledger["ai_gross_notional"][0] == 0.0 and delayed.ledger["ai_gross_notional"][1] > 0.0
    assert delayed.ledger["ai_gross_notional"][1] == pytest.approx(abs(first["notional"]) * 120.5 / 120.0, rel=1e-12)  # 01:00 收盘价盯市
    assert (later.ai_result.fills["time"][0], later.ai_result.fills["price"][0]) == (T0 + 2 * H, 100.0)  # 延迟 2 小时：02:00 open
    # 不读 00:00 当根的收盘价：把那一根的收盘 / 最高 / 最低改得面目全非，延迟 1 小时的决策、成交与整本账逐位不变
    shaken = delay_run(WILD, 1)
    assert shaken.ai_result.fills.equals(delayed.ai_result.fills) and shaken.ai_result.trace.equals(delayed.ai_result.trace)
    assert shaken.ledger.equals(delayed.ledger) and shaken.carry_result.fills.equals(delayed.carry_result.fills)


def test_margin_guard_and_delay_params_are_validated():
    assert qp.MarginGuard(qp.CARRY_ONLY).active is False and qp.MarginGuard(qp.DELEVERAGE_MODE).active
    assert qp.MarginGuard(qp.CARRY_ONLY) == qp.MarginGuard(qp.CARRY_ONLY, 2.5, 2.0)  # 默认值即规格书 2.2 的三个数
    with pytest.raises(ValueError, match="margin_guard_mode"):
        qp.MarginGuard("yolo")
    with pytest.raises(ValueError, match="deleverage_target_leverage"):
        qp.MarginGuard(qp.DELEVERAGE_MODE, target_leverage=3.0)
    dense, rules = dense_of(CALM), bt.TradingRules(**MAPPED)
    preds = hand_predictions(dense, {0: {SYM: 0.02}})
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="非负整数"):
            qp.AiLeg(dense, {T0: [SYM]}, preds, rules, AI_COST, execution_delay_hours=bad)
# ======================================================================================
# 五、配置与 AST 隔离
# ======================================================================================
P12B = {name: JOINT_DIR / f"{name}.yaml" for name in (
    "p12b_quad_q1_vfix", "p12b_quad_q1_guard", "p12b_quad_q2_guard", "p12b_quad_q1_lag1h", "p12b_quad_q2_lag1h",
    "p12b_sens_q1_fund", "p12b_sens_q1_metrics", "p12b_sens_q1_both", "p12b_sens_q2_fund", "p12b_sens_q2_metrics", "p12b_sens_q2_both",
)}
GUARD_DIFF = {
    "carry.account.margin_guard_mode": (None, "all_perp_deleverage"), "carry.account.deleverage_trigger_leverage": (None, 2.5),
    "carry.account.deleverage_target_leverage": (None, 2.0),
}
VARIANTS = "outputs/data_revision_variants"


@pytest.mark.slow
def test_p12b_configs_differ_from_their_bases_only_in_the_registered_keys():
    q1, q2 = read(JOINT_CONFIGS[Q1]), read(JOINT_CONFIGS[Q2])
    vfix, q1g, q2g = (read(P12B[name]) for name in ("p12b_quad_q1_vfix", "p12b_quad_q1_guard", "p12b_quad_q2_guard"))
    assert differences(flat(vfix), flat(q1)) == {"run.name": ("p12a_quad_q1_ai06", "p12b_quad_q1_vfix"), "ai.trading.portfolio_vol_target_ann": (0.15, 0.09)}
    assert differences(flat(q1g), flat(vfix)) == {"run.name": ("p12b_quad_q1_vfix", "p12b_quad_q1_guard"), **GUARD_DIFF}
    assert differences(flat(q2g), flat(q2)) == {"run.name": ("p12a_quad_q2_ai10", "p12b_quad_q2_guard"), **GUARD_DIFF}
    for name, base in (("p12b_quad_q1_lag1h", q1), ("p12b_quad_q2_lag1h", q2)):
        assert differences(flat(read(P12B[name])), flat(base)) == {"run.name": (base["run"]["name"], name), "ai.execution_delay_hours": (None, 1)}
    panel = {"fund": f"{VARIANTS}/fund/panel", "both": f"{VARIANTS}/fund/panel"}
    metrics = {"metrics": f"{VARIANTS}/metrics/metrics_panel", "both": f"{VARIANTS}/metrics/metrics_panel"}
    for tag, base in (("q1", q1), ("q2", q2)):
        for kind in ("fund", "metrics", "both"):
            name, cfg = f"p12b_sens_{tag}_{kind}", read(P12B[f"p12b_sens_{tag}_{kind}"])
            expected = {"run.name": (base["run"]["name"], name), "panel_variant": (None, cfg["panel_variant"])}
            expected |= {"data.panel_dir": ("data/panel", panel[kind])} if kind in panel else {}
            expected |= {"data.metrics_panel_dir": ("data/metrics_panel", metrics[kind])} if kind in metrics else {}
            assert differences(flat(cfg), flat(base)) == expected, name
            assert cfg["ai"]["data"]["panel_dir"] == "data/panel"  # AI 段保持预测源的面板（复用的第一道闸要求逐键一致）
    for name, path in P12B.items():
        text, cfg = path.read_text(encoding="utf-8"), read(path)
        assert cfg["run"]["name"] == path.stem == name and "macro" not in cfg and not re.search(r"[A-Za-z]:[\\/][A-Za-z]", text)
        assert not [key for key in flat(cfg) if "flat" in key.lower()]  # AI 强制空仓窗口仍然只能来自命令行
        assert all(day not in text for day in RED_LINE_DAYS), name  # 历史研究对照窗里的事件日期不进配置


@pytest.mark.slow
def test_p12b_switches_parse_into_the_joint_layer_and_the_phase_12a_configs_stay_default():
    for run_id in (Q0, Q1, Q2):
        params = qd.load_quad_params(read(JOINT_CONFIGS[run_id]), run_id=run_id)
        assert params.guard is None and params.execution_delay_hours == 0 and params.panel_variant is None and params.stage == qd.STAGE
        resolved = yaml.safe_load(qd.snapshot(read(JOINT_CONFIGS[run_id]), params))["resolved"]
        assert "margin_guard" not in resolved and "execution_delay_hours" not in resolved.get("ai", {})  # 关闭时快照里不出现这两个键
    vfix = qd.load_quad_params(read(P12B["p12b_quad_q1_vfix"]), run_id="p12b_quad_q1_vfix")
    assert vfix.guard is None and vfix.execution_delay_hours == 0 and vfix.stage == qd.STAGE_P12B
    assert vfix.ai.rules.portfolio_vol_target_ann == vfix.ai.rules.target_vol_ann == 0.09  # Q1_VFIX：五个风险预算键同比例缩放
    for name in ("p12b_quad_q1_guard", "p12b_quad_q2_guard"):
        cfg, params = read(P12B[name]), qd.load_quad_params(read(P12B[name]), run_id=name)
        assert params.guard == qp.MarginGuard(qp.DELEVERAGE_MODE, 2.5, 2.0) and params.execution_delay_hours == 0
        assert params.tri.carry.account == cb.AccountParams()  # 三个保证金键由联合层解析，不进入 Carry 的 AccountParams
        assert "降杠杆" in qd.config_line(params) and "成交延迟" not in qd.config_line(params)
        assert yaml.safe_load(qd.snapshot(cfg, params))["resolved"]["margin_guard"] == {
            "mode": "all_perp_deleverage", "trigger_leverage": 2.5, "target_leverage": 2.0,
        }
        assert cfg["carry"]["account"]["margin_guard_mode"] == "all_perp_deleverage"  # 解析不改动调用方的配置字典
    for name in ("p12b_quad_q1_lag1h", "p12b_quad_q2_lag1h"):
        cfg = read(P12B[name])
        params = qd.load_quad_params(cfg, run_id=name)
        assert params.guard is None and params.execution_delay_hours == 1 and "成交延迟 1 小时" in qd.config_line(params)
        snapshot = yaml.safe_load(qd.snapshot(cfg, params))
        assert snapshot["resolved"]["ai"]["execution_delay_hours"] == 1 and snapshot["config"]["ai"]["execution_delay_hours"] == 1
    cfg, params = read(P12B["p12b_sens_q1_both"]), qd.load_quad_params(read(P12B["p12b_sens_q1_both"]), run_id="x")
    assert params.panel_variant == cfg["panel_variant"] and params.guard is None
    assert Path(params.tri.carry.perp_panel_dir).as_posix().endswith(f"{VARIANTS}/fund/panel") and Path(params.ai.panel_dir).as_posix().endswith("data/panel")


def test_inconsistent_switches_are_rejected():
    base, q0 = read(JOINT_CONFIGS[Q1]), read(JOINT_CONFIGS[Q0])
    with pytest.raises(ValueError, match="必须读同一份永续面板"):  # 换了规则腿的面板却不在 panel_variant 里说明：仍然拒绝
        qd.load_quad_params({**base, "data": {**base["data"], "panel_dir": f"{VARIANTS}/fund/panel"}}, run_id="x")
    with pytest.raises(ValueError, match="非负整数"):
        qd.load_quad_params({**base, "ai": {**base["ai"], "execution_delay_hours": -1}}, run_id="x")
    with pytest.raises(ValueError, match="不应给出 ai.execution_delay_hours"):
        qd.load_quad_params({**q0, "ai": {**q0["ai"], "execution_delay_hours": 1}}, run_id="x")
    with pytest.raises(ValueError, match="margin_guard_mode"):
        qd.load_quad_params({**base, "carry": {**base["carry"], "account": {**base["carry"]["account"], "margin_guard_mode": "yolo"}}}, run_id="x")
    with pytest.raises(ValueError, match="不认识的参数"):
        qd.load_quad_params({**base, "carry": {**base["carry"], "account": {**base["carry"]["account"], "margin_guard": "all"}}}, run_id="x")
    with pytest.raises(ValueError, match="panel_variant"):
        qd.load_quad_params({**base, "panel_variant": 1}, run_id="x")


@pytest.mark.slow
def test_five_branches_and_the_portfolio_layer_import_neither_each_other_nor_data_ext_nor_joint():
    assert set(FIVE_BRANCH_RULES) == {"cta", "carry", "meta_ai", "oi_rev", "portfolio", "indep_ai"}
    assert all("src.data_ext" not in allowed and "src.joint" not in allowed for allowed in FIVE_BRANCH_RULES.values())
    src = REPO_ROOT / "src"
    files = [path for branch in FIVE_BRANCH_RULES for path in (src / branch).rglob("*.py")]
    assert len(files) > 40
    for path in files:
        assert src_roots_of(path) <= FIVE_BRANCH_RULES[path.relative_to(src).parts[0]], path
        assert not src_roots_of(path) & {"src.data_ext", "src.joint"}, path
    joint = {path.name: src_roots_of(path) for path in (src / "joint").glob("*.py")}
    assert {name for name, roots in joint.items() if "src.data_ext" in roots} == {"data_ext_adapter.py"}  # 联合层里只有适配器读 data_ext
    for path in (REPO_ROOT / "scripts" / "build_p12b_ext_panels.py", REPO_ROOT / "scripts" / "run_phase12a_quad.py"):
        assert src_roots_of(path) <= {"src", "src.config", "src.carry", "src.indep_ai", "src.joint"}, path


def src_roots_of(path) -> set[str]:
    """文件 import 到的 ``src.*`` 顶层包（两套 AST 助手都算：``from src import x`` 与 ``from src.x import y`` 各被其一识别）。"""
    return src_roots(imported_modules(path)) | src_roots(imported_roots(path))


# ======================================================================================
# 六、编排：范围开关、盲测窗的抬头、阶段十二-B 的配置在合成行情上端到端跑通
# ======================================================================================
def test_window_kind_replaces_the_research_window_note_in_the_report_header():
    smoke = {"smoke": True, "run_id": "p12b_blind_q1", "window": {}}
    assert jr.research_window_note(smoke) is None and jr.gate_note(smoke) == "合成行情冒烟，判定没有实际意义"
    blind = {"smoke": False, "run_id": "p12b_blind_q1", "window_kind": {"label": "盲测窗", "note": "窗口性质：盲测窗", "gate_note": "盲测窗上的 Gate 3"}}
    assert jr.research_window_note(blind) == "窗口性质：盲测窗" and jr.gate_note(blind) == jr.gate_note(blind, header=True) == "盲测窗上的 Gate 3"
    research = {"smoke": False, "run_id": "p12a_quad_q1_ai06", "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00"}}
    assert jr.research_window_note(research) == jr.RESEARCH_WINDOW_NOTE
    assert jr.gate_note(research) == f"{jr.WINDOW_LABEL}上的研究对照，不构成验收"
    assert jr.gate_note(research, header=True) == f"{jr.WINDOW_LABEL}上的判定只是研究对照，不构成验收"  # 两句原话逐字保留
    early = {**research, "window": {"oos_start": "2021-02-01T00:00:00+00:00", "oos_end": "2022-11-30T23:00:00+00:00"}}
    assert jr.research_window_note(early) is None


@pytest.mark.parametrize("name, guard, delay", [("p12b_quad_q1_guard", True, 0), ("p12b_quad_q1_lag1h", False, 1)])
@pytest.mark.slow
def test_p12b_configs_run_end_to_end_on_synthetic_markets(tmp_path: Path, name: str, guard: bool, delay: int):
    cfg = redirected(P12B[name], tmp_path)
    summary = qd.run_phase12a_quad(cfg, smoke=True, run_id=name, console=ov.make_quiet_console(), stress=False, only_base=bool(delay))
    params = qd.load_quad_params(cfg, run_id=name)
    assert summary["stage"] == qd.STAGE_P12B and summary["smoke"] and summary["stress_replays"] is None and summary["zero_regression"] is None
    tags = list(summary["aggregate"]["levels"])
    assert tags == (["0.0800%"] if delay else ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"])
    assert set(summary["units"]) == {"g1", "g2", "g3"} and "window_kind" not in summary
    for unit in summary["units"]:
        block = summary["groups"][unit]["levels"]["0.0800%"]
        assert ("deleverage_n_triggers" in block["account"]) is guard and ("execution_delay" in block["ai_leg"]) is bool(delay)
        assert block["account"]["max_balance_sheet_error"] == 0.0 and block["account"]["max_attribution_error"] < 1e-12
    account = summary["aggregate"]["account"]["0.0800%"]
    assert ("deleverage_n_triggers" in account) is guard and ("deleverage_fees_cta" in account) is guard
    text = jr.summary_markdown(summary, params)
    assert_tables_well_formed(text) and "nan" not in text.lower() and "阶段十二-B" in text and "判定没有实际意义" in text
    assert ("降杠杆触发次数" in text) is guard and ("盘后全永续腿保证金警戒（all_perp_deleverage）" in text) is guard
    assert ("成交延迟（小时）" in text) is bool(delay) and ("AI 腿延迟成交" in text) is bool(delay)
    assert (summary["config_line"].count("降杠杆") == 1) is guard and ("成交延迟 1 小时" in summary["config_line"]) is bool(delay)
    assert not (tmp_path / "reports").exists()  # 冒烟只写 outputs/
    names = {path.name for path in (tmp_path / "outputs" / name).iterdir()}
    assert {"hourly_ledger.csv", "daily_nav.csv", "cta_trades.csv", "carry_trades.csv", "oi_trades.csv", "ai_monthly_pools.csv"} <= names
    assert any(file.endswith("_hourly_ledger_cost0.1000.csv") for file in names) is (not delay)  # 只跑基准档时没有其余成本档的账本
    assert any(file.startswith("deleverage_events") for file in names) is False  # 合成行情上没有触发降杠杆：不写空的逐次记录
# ======================================================================================
# 七、实验块 2 的编排：事前登记、可行性门槛、截窗指标与判决（纯函数）
# ======================================================================================
BLIND_JOINT = {  # 盲测的联合配置 → (底配置, 是否挂 AI 腿, 是否 GUARD)
    "p12b_blind_t3": ("p12a_quad_q0_rule_only", False, False), "p12b_blind_q1": ("p12b_quad_q1_vfix", True, False),
    "p12b_blind_q1_guard": ("p12b_quad_q1_guard", True, True), "p12b_blind_q2_guard": ("p12b_quad_q2_guard", True, True),
}
BLIND_AI = {"p12b_blind_b_a3": True, "p12b_blind_b_a3_seeds": False}  # 独立 AI 线配置 → 是否带集成分组
BLIND_DIR = JOINT_DIR.parent / "indep_ai"
PANELS = "outputs/data_ext_panels_2020_2026"

def assert_sections_numbered(text: str) -> None:
    """小节序号：主表从「一」起连续不重复；「X之二」副表的主表 X 必须出现在它前面（只做某一块时编号照样成立）。"""
    numerals = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十")
    heads = [line[3:].split("、")[0] for line in text.splitlines() if line.startswith("## ")]
    main = [head for head in heads if not head.endswith("之二")]
    assert main == list(numerals[:len(main)]) and len(set(heads)) == len(heads)
    assert all(heads.index(f"{head[:-2]}") < index for index, head in enumerate(heads) if head.endswith("之二"))


def test_blind_configs_change_only_the_window_and_the_data_sources_of_their_locked_bases():
    for name, (base, with_ai, _guard) in BLIND_JOINT.items():
        diff = differences(flat(read(JOINT_DIR / f"{name}.yaml")), flat(read(JOINT_DIR / f"{base}.yaml")))
        assert diff.pop("run.name") == (base, name)
        for key, folder in (("panel_dir", "panel"), ("spot_panel_dir", "spot_panel"), ("metrics_panel_dir", "metrics_panel")):
            assert diff.pop(f"data.{key}")[1] == f"{PANELS}/{folder}"
        assert {key: value for key, value in diff.items() if not key.startswith(("data.", "ai."))} == {}
        assert diff["data.start"] == ("2022-11-01", "2020-01-01") and diff["data.end"] == ("2026-11-30 23:00:00", "2022-11-30 23:00:00")
        assert diff["data.oos_start"] == ("2023-12-01", "2021-02-01") and diff["data.oos_end"] == ("2026-11-30 23:00:00", "2022-11-30 23:00:00")
        if with_ai:
            assert diff["ai.reuse_preds"] == (["outputs/p10_ai_r_b2_lgbm", "outputs/p11_ai_rb2_seeds_ext"], ["outputs/p12b_blind_b_a3_seeds"])
            assert diff["ai.run.name"] == ("p11_ai_a3_rb2_ens_fund", "p12b_blind_b_a3") and diff["ai.folds.fit_start"] == ("2023-05-01", "2020-07-01")
            assert diff["ai.folds.n_folds"] == (12, 8) and diff["ai.folds.oos_start"] == ("2023-12-01", "2021-02-01")
            assert diff["ai.folds.oos_end"] == ("2026-11-30 23:00:00", "2022-11-30 23:00:00") and diff["ai.data.end"] == ("2026-11-30 23:00:00", "2022-11-30 23:00:00")
            assert {key for key in diff if key.startswith("ai.trading")} == set()  # 交易映射、模型、窗口、币池一个数字都不改
        else:
            assert not [key for key in diff if key.startswith("ai.")] and "ai" not in diff
    a3 = flat(read(A3_CONFIG))
    for name in BLIND_AI:
        diff = differences(flat(read(BLIND_DIR / f"{name}.yaml")), a3)
        assert diff.pop("run.name") == ("p11_ai_a3_rb2_ens_fund", name) and diff["data.start"] == ("2022-11-01", "2020-01-01")
        assert diff["data.end"] == ("2026-11-30 23:00:00", "2022-11-30 23:00:00") and Path(diff["data.panel_dir"][1]).as_posix().endswith(f"{PANELS}/panel")
        assert diff["folds.fit_start"] == ("2023-05-01", "2020-07-01") and diff["folds.oos_start"] == ("2023-12-01", "2021-02-01")
        assert diff["folds.oos_end"] == ("2026-11-30 23:00:00", "2022-11-30 23:00:00") and diff["folds.n_folds"] == (12, 8)
        groups = {key: value for key, value in diff.items() if key.startswith("run.") and not key.startswith("run.ensemble_groups")}
        assert set(groups) == set()  # 种子运行只是去掉集成分组：9 个种子本身一个都不改
        assert {key for key in diff if key.startswith(("trading.", "model.", "window.", "universe.", "cost.", "diagnostics."))} == set()
    for path in (*(JOINT_DIR / f"{name}.yaml" for name in BLIND_JOINT), *(BLIND_DIR / f"{name}.yaml" for name in BLIND_AI)):
        text = path.read_text(encoding="utf-8")
        assert "macro" not in text and not re.search(r"[A-Za-z]:[\\/][A-Za-z]", text) and not [day for day in RED_LINE_DAYS if day in text]


def test_blind_registry_is_checked_against_the_locked_constants_and_the_configs_parse(tmp_path: Path):
    registry = pb.load_registry(REPO_ROOT)
    window = registry["window"]
    assert window["oos_start"] == datetime(2021, 2, 1, tzinfo=UTC) and window["scoring_end"] == datetime(2022, 10, 31, 23, tzinfo=UTC)
    assert window["replay_end"] == datetime(2022, 11, 30, 23, tzinfo=UTC) and (window["n_folds"], window["ai_n_folds"]) == (7, 8)
    assert registry["thresholds"] == pb.THRESHOLD_SPEC and registry["verdict"] == pb.VERDICT_SPEC and registry["primary"] == "B_Q1"
    assert [item["code"] for item in registry["candidates"]] == list(pb.CODES) and pb.JOINT_CODES == ("B_T3", "B_Q1", "B_Q1G", "B_Q2G")
    assert [(item["name"], item["start"].isoformat(), item["end"].isoformat(), item["scored"]) for item in registry["slices"]] == [
        (name, datetime.fromisoformat(start).replace(tzinfo=UTC).isoformat(), datetime.fromisoformat(end).replace(tzinfo=UTC).isoformat(), scored)
        for name, (start, end, scored) in pb.SLICE_SPEC.items()
    ]
    for item in registry["candidates"]:
        if item["kind"] == "joint":
            params = qd.load_quad_params(read(REPO_ROOT / item["config"]), run_id=item["run_id"])
            tri = params.tri
            assert tri.carry.oos_start == window["oos_start"] and tri.carry.oos_end == window["replay_end"] and tri.carry.panel_start == window["data_start"]
            assert tri.carry.panel_end == window["replay_end"] and tri.oi is not None  # 三条规则腿的窗口由编排层核对为同一个
            assert (params.guard is not None) is item["guard"] and params.enabled is item["ai"]
            assert Path(tri.carry.perp_panel_dir).as_posix().endswith(f"{PANELS}/panel") and params.execution_delay_hours == 0
            if item["ai"]:
                assert params.ai.folds.oos_start == window["oos_start"] and params.ai.folds.fit_start == window["ai_fit_start"]
                assert [path.name for path in params.reuse_preds] == ["p12b_blind_b_a3_seeds"]
        else:
            settings = ai.load_params(read(REPO_ROOT / item["config"]))
            assert len(settings.ensemble_groups) == 3 and settings.folds.n_folds == window["ai_n_folds"]
    folds = ai.build_folds(settings.folds)
    assert len(folds) == 8 and folds[6].test_start == datetime(2022, 8, 1, tzinfo=UTC) and folds[6].test_end == window["scoring_end"]
    assert folds[7].test_start == datetime(2022, 11, 1, tzinfo=UTC) and folds[7].test_end == window["replay_end"]  # 第 8 折：只供 FTX 补充观察
    assert (folds[7].fit_start, folds[7].fit_end, folds[7].val_start, folds[7].val_end) == tuple(
        datetime(*stamp, tzinfo=UTC) for stamp in ((2020, 7, 1), (2022, 10, 1), (2022, 10, 2), (2022, 10, 31))
    )  # 拟合段与验证段都早于原面板起点 2022-11-01：补充观察折的训练不碰旧面板
    assert all(fold.fit_end < fold.val_start <= fold.val_end < fold.test_start for fold in folds)  # 8 折都是拟合 → 验证 → 测试，中间不重叠
    assert pb.candidate(registry, "B_Q1")["run_id"] == "p12b_blind_q1" and registry["training"]["run_id"] == "p12b_blind_b_a3_seeds"
    tampered = tmp_of_registry(tmp_path, pb.REGISTRY)  # 改一个门槛就认不出来
    text = (tampered / pb.REGISTRY).read_text(encoding="utf-8").replace("fit_min_samples: 5000", "fit_min_samples: 4999")
    (tampered / pb.REGISTRY).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="事前登记常数不一致"):
        pb.load_registry(tampered)
    smoke = pb.load_registry(REPO_ROOT, smoke=True)
    assert smoke["window"]["oos_start"] == ai.SMOKE_OOS_START and smoke["thresholds"] == pb.SMOKE_THRESHOLDS  # 冒烟：合成日历 + 缩小的门槛
    assert all(item["start"] >= smoke["window"]["oos_start"] and item["end"] <= smoke["window"]["replay_end"] for item in smoke["slices"])


def tmp_of_registry(root: Path, *names: str) -> Path:
    (root / "configs" / "joint").mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy(REPO_ROOT / name, root / name)
    return root


def _month(stamp: str, *, cta: int = 10, oi: int = 20, matched: int = 10, ai_pool: int = 20) -> dict[str, Any]:
    return {"month": stamp, "cta_pool": cta, "oi_pool": oi, "carry_matched": matched, "ai_pool": ai_pool}


def _fold(k: int, start: str, end: str, fit: tuple[int, int, int] = (9000, 12, 150), val: tuple[int, int, int] = (1500, 10, 30), test: int = 8000) -> dict[str, Any]:
    keys = ("n_samples", "n_symbols", "n_days")
    return {
        "fold_id": k, "test_start": start, "test_end": end, "fit": dict(zip(keys, fit, strict=True)), "val": dict(zip(keys, val, strict=True)),
        "test": {"n_samples": test, "n_symbols": 15, "n_days": 90},
    }


STAMPS = ["2020-07-01", "2020-08-01", "2020-09-01", "2020-10-01", "2020-11-01", "2020-12-01", "2021-01-01", "2021-02-01", "2021-03-01", "2021-04-01",
          "2021-05-01", "2021-06-01", "2021-07-01", "2021-08-01"]


def _iso(stamp: str) -> str:
    return f"{stamp}T00:00:00+00:00"


def test_feasibility_defers_whole_folds_before_the_executable_start_and_only_flags_the_rest():
    registry = pb.load_registry(REPO_ROOT)
    months = [_month(_iso(stamp), cta=0 if stamp < "2021-03-01" else 10) for stamp in STAMPS]  # CTA 币池到 2021-03 才非空
    folds = [_fold(0, _iso("2021-02-01"), "2021-04-30T23:00:00+00:00"), _fold(1, _iso("2021-05-01"), "2021-07-31T23:00:00+00:00"),
             _fold(2, _iso("2021-08-01"), "2021-10-31T23:00:00+00:00", fit=(4999, 12, 150)),
             _fold(3, _iso("2022-11-01"), "2022-11-30T23:00:00+00:00")]  # 测试段起点晚于计分终点 2022-10-31 23:00
    decision = pb.feasibility(registry, months, folds)
    assert decision["executable_start"] == _iso("2021-03-01") and decision["gated_start"] == _iso("2021-03-01")
    assert decision["scoring_start"] == _iso("2021-05-01") and decision["scoring_end"] == registry["window"]["scoring_end"].isoformat()
    assert [row["scored"] for row in decision["folds"]] == [False, True, False, False] and decision["n_scored_folds"] == 1  # 第 3 折照常落在主计分窗内，只是如实标注
    assert decision["deferred"] == [{"fold_id": 0, "test_start": _iso("2021-02-01"), "reasons": ["测试段起点早于可执行起点", "CTA 币池人数 0 < 1"]}]
    assert [row["fold_id"] for row in decision["caveats"]] == [2] and decision["caveats"][0]["reasons"] == ["AI 拟合段带标签样本 4,999 < 5,000"]
    assert decision["folds"][1]["first_test_month"] == _iso("2021-05-01") and decision["folds"][2]["executable"] is False
    assert decision["supplementary"] == [  # 样本数都够、也不早于可执行起点，但晚于计分终点：只供补充观察，永不计分
        {"fold_id": 3, "test_start": _iso("2022-11-01"), "note": "测试段起点晚于计分终点：只供补充观察，永不计分"}
    ]
    assert decision["folds"][3]["executable"] is True and decision["folds"][3]["scored"] is False
    early = pb.feasibility(registry, [_month(_iso(stamp)) for stamp in STAMPS], folds)  # 四条腿一开始就都非空：第 1 折照常计分
    assert early["executable_start"] == _iso("2020-07-01") and early["gated_start"] == _iso("2021-02-01") and early["scoring_start"] == _iso("2021-02-01")
    assert early["deferred"] == [] and [row["scored"] for row in early["folds"]] == [True, True, False, False]
    assert all(not row["scored"] for row in early["folds"] if row["test_start"] > registry["window"]["scoring_end"].isoformat())
    with pytest.raises(RuntimeError, match="没有可执行起点"):
        pb.feasibility(registry, [_month(_iso(stamp), matched=0) for stamp in STAMPS], folds)  # Carry 没有任何现货匹配
    with pytest.raises(RuntimeError, match="没有任何一折可执行"):
        pb.feasibility(registry, [_month(_iso(stamp), oi=0 if stamp < "2021-05-01" else 20) for stamp in STAMPS], folds[:1])

def test_window_metrics_equal_a_replay_that_starts_at_the_window_start():
    start = datetime(2021, 2, 1, tzinfo=UTC)
    equity = np.cumprod(1.0 + np.random.default_rng(0).normal(0.0, 0.001, 24 * 100))
    stamps = pl.datetime_range(start, start + timedelta(hours=equity.size - 1), interval="1h", time_unit="ms", time_zone="UTC", eager=True)
    ledger = pl.DataFrame({"timestamp": stamps, "equity": equity})
    full = cc.window_path(ledger, start, stamps[-1], 7.0)
    assert full["base"] == 7.0 and cc.window_metrics(full)["total_return"] == pytest.approx(equity[-1] / 7.0 - 1.0)  # 起点之前没有小时：前值取初始净值
    part = cc.window_path(ledger, start + timedelta(days=40), stamps[-1], 7.0)
    base = float(equity[40 * 24 - 1])
    mine = cc.window_metrics(part)
    assert part["base"] == base and mine["n_days"] == 60 and mine["total_return"] == pytest.approx(equity[-1] / base - 1.0)
    theirs = cm.evaluate(part["timestamps"], part["equity"], initial_equity=base, periods_per_year=365)  # 与裁判层同一套函数
    assert all(mine[key] == theirs[key] for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly"))
    assert cc.window_metrics(cc.window_path(ledger, start + timedelta(days=500), start + timedelta(days=501), 1.0)) is None  # 窗口里没有小时
    result = crash_run(60, 0.6, None, with_ai=True)
    path = cc.window_path(result.ledger, T0 + 10 * H, T0 + 50 * H, 1.0)
    legs, account = cc._pillars(path), cc._account(path["frame"])
    assert legs["total_pnl"] == pytest.approx(path["equity"][-1] - path["base"], abs=1e-12)  # 窗口内权益变动 = 四腿损益之和
    assert legs["total_pnl"] == pytest.approx(sum(legs[key] for key in ("cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl")), abs=1e-12)
    assert legs["attribution_error"] <= 1e-12 and isinstance(legs["corr_ai_rules"], float) and -1.0 <= legs["corr_ai_rules"] <= 1.0
    assert 0.0 < account["min_margin_ratio"] <= 1.0 and account["max_leverage"] > 0.0 and account["max_balance_sheet_error"] <= 1e-12
    assert cc._account(path["frame"].head(0))["min_margin_ratio"] is None  # 空窗口：全是 None，不抛错
    # 窗口起点时已经有持仓：各腿的期初浮动必须扣掉，否则截窗的损益拆解对不上权益变动（崩盘切片就是这样截出来的窗口）
    ledger = result.ledger
    held = ledger.with_row_index("i").filter(pl.sum_horizontal(pl.col(name).abs() for name in cc._floating_columns(ledger)) > 1e-6)
    assert held.height > 0
    first = int(held["i"][0])
    mid = cc.window_path(ledger, ledger["timestamp"][first + 1], ledger["timestamp"][min(first + 20, ledger.height - 1)], 1.0)
    assert any(abs(value) > 1e-6 for value in mid["floating_before"].values()) and mid["base"] == float(ledger["equity"][first])
    legs = cc._pillars(mid)
    change = float(mid["equity"][-1]) - mid["base"]
    assert legs["attribution_error"] <= 1e-12 and sum(legs[key] for key in cc.PNL_KEYS[1:]) == pytest.approx(change, abs=1e-12)
    naive = qp.quad_attribution(mid["frame"], initial_equity=mid["base"])
    assert abs(change - sum(naive[key] for key in cc.PNL_KEYS[1:])) > 1e-6  # 不扣期初浮动的朴素算法确实对不上
    book = pl.DataFrame({  # 独立 AI 线的账本：t1 浮动 +0.05，t2 落袋；只截 t2 这一个小时，净损益是 0 而不是 +0.05
        "timestamp": pl.datetime_range(T0, T0 + 3 * H, interval="1h", time_unit="ms", time_zone="UTC", eager=True),
        "equity": [1.0, 1.05, 1.05, 1.05], "unrealized": [0.0, 0.05, 0.0, 0.0], "price_pnl": [0.0, 0.0, 0.05, 0.0],
        "funding_pnl": [0.0, 0.0, 0.0, 0.0], "fees": [0.0, 0.0, 0.0, 0.0],
    })
    part = cc.window_path(book, T0 + 2 * H, T0 + 3 * H, 1.0)
    flows = cc._ai_flows(part)
    assert flows == {"price_pnl": 0.05, "funding_pnl": 0.0, "fees": 0.0, "unrealized_change": -0.05, "net": 0.0}
    cc._check_identity({"run_id": "x"}, "g", "切片", part, None, flows)
    with pytest.raises(RuntimeError, match="损益拆解对不上权益变动"):
        cc._check_identity({"run_id": "x"}, "g", "切片", part, None, {**flows, "net": 0.05})


def _fake(
    code: str, sharpes: list[float | None], *, kind: str = "joint", has_ai: bool = True, guard: bool = False, mdd: float = -0.10, corr: float | None = 0.10,
    min_equity: float = 0.9, identity: float = 0.0, ret: float = 0.2, ratio: float | None = 0.5,
) -> dict[str, Any]:
    """判决函数吃的一个候选：各集成组基准档的净夏普 / 回撤 / 净收益与账户读数（None = 无法定义 / 没有仓位）。"""
    units = ["g1", "g2", "g3"] if has_ai else ["rule"]
    base = {
        unit: {
            "metrics": None if sharpe is None else {"sharpe": sharpe, "max_drawdown": mdd, "total_return": ret}, "min_equity": min_equity,
            "identity_error": identity, "account": {"min_margin_ratio": ratio},
        }
        for unit, sharpe in zip(units, sharpes, strict=True)
    }
    return {
        "code": code, "kind": kind, "has_ai": has_ai, "guard": guard, "base": base,
        "base_spread": {"sharpe": qd._spread(list(sharpes)), "total_return": qd._spread([ret] * len(units))},
        "corr": {unit: corr for unit in units}, "corr_abs": qd._spread([None if corr is None else abs(corr)] * len(units)),
    }


def test_judge_applies_the_locked_thresholds_without_rounding():
    registry = pb.load_registry(REPO_ROOT)
    three = [1.2, 1.3, 1.1]

    def world(**changes: dict[str, Any]) -> dict[str, dict[str, Any]]:
        made = {
            "B_T3": _fake("B_T3", [0.8], has_ai=False), "B_A3": _fake("B_A3", [0.5, 0.4, 0.6], kind="ai_line", ret=0.05),
            "B_Q1": _fake("B_Q1", three), "B_Q1G": _fake("B_Q1G", three, guard=True), "B_Q2G": _fake("B_Q2G", [1.5, 1.4, 1.6], guard=True),
        }
        for code, kwargs in changes.items():
            made[code] = _fake(code, kwargs.pop("sharpes"), **kwargs)
        return made

    verdict = cc.judge(registry, world())
    assert verdict["stage"] == cc.STRONG_PASS and verdict["primary"] == "B_Q1" and verdict["survival"]["passed"] and verdict["b_a3"]["positive"]
    assert {code: item["level"] for code, item in verdict["candidates"].items()} == {code: cc.STRONG_PASS for code in pb.JOINT_CODES[1:]}
    assert verdict["candidates"]["B_Q1"]["above_b_t3"] == pytest.approx(1.2 - 0.8) and verdict["b_t3_sharpe"] == 0.8
    correlated = cc.judge(registry, world(B_Q1G={"sharpes": three, "guard": True, "corr": -0.35}))  # |ρ| 的中位数 >= 0.30：条件通过
    assert correlated["candidates"]["B_Q1G"]["level"] == cc.CONDITIONAL_PASS and correlated["candidates"]["B_Q1G"]["reasons"] == ["强通过的条件未全部满足：corr_abs_lt_0.30"]
    assert correlated["stage"] == cc.STRONG_PASS  # 各判各的：阶段判决只看 B_Q1
    slower = cc.judge(registry, world(B_T3={"sharpes": [1.15], "has_ai": False}, B_Q1={"sharpes": [1.05, 1.2, 1.1], "corr": 0.0}))
    assert slower["candidates"]["B_Q1"]["strong_conditions"] == {"sharpe_ge_1": True, "above_b_t3": False, "corr_abs_lt_0.30": True}
    assert slower["stage"] == cc.CONDITIONAL_PASS and slower["candidates"]["B_Q1"]["reasons"] == ["强通过的条件未全部满足：above_b_t3"]
    band = cc.judge(registry, world(B_Q1={"sharpes": [0.6, 0.99, 0.85]}))  # 中位 0.85：高于 B_T3 的 0.80，只是不到 1.00
    assert band["stage"] == cc.CONDITIONAL_PASS and band["candidates"]["B_Q1"]["reasons"] == ["强通过的条件未全部满足：sharpe_ge_1"]
    for sharpes, why in (([0.5999, 0.5999, 0.7], "0.5999 < 0.60"), ([None, None, None], "无法定义")):  # 不四舍五入：中位 0.5999 就是 < 0.60
        failed = cc.judge(registry, world(B_Q1={"sharpes": sharpes}))
        assert failed["stage"] == failed["candidates"]["B_Q1"]["level"] == cc.ALPHA_FAIL and why in failed["candidates"]["B_Q1"]["reasons"][0]
    negative = cc.judge(registry, world(B_A3={"sharpes": [0.5, 0.4, 0.6], "kind": "ai_line", "ret": -0.0001}))  # B_A3 盲测净收益 <= 0：三个四支柱候选全部 Alpha Fail
    assert negative["b_a3"]["positive"] is False and {item["level"] for item in negative["candidates"].values()} == {cc.ALPHA_FAIL}
    assert negative["stage"] == cc.ALPHA_FAIL and "B_A3" in negative["candidates"]["B_Q1"]["reasons"][0]
    for code, kwargs, rule in (
        ("B_Q1", {"sharpes": three, "mdd": -0.30}, "日线最大回撤 > 25%"),
        ("B_A3", {"sharpes": [0.5, 0.4, 0.6], "kind": "ai_line", "min_equity": 0.0}, "爆仓（权益 <= 0）"),
        ("B_Q2G", {"sharpes": [1.5, 1.4, 1.6], "guard": True, "ratio": 0.2499}, "GUARD 模式最低保证金率 < 25%"),
        ("B_T3", {"sharpes": [0.8], "has_ai": False, "identity": 2e-10}, "账务恒等式误差 > 1e-10"),
    ):
        blown = cc.judge(registry, world(**{code: kwargs}))
        assert blown["stage"] == cc.SURVIVAL_FAIL and blown["survival"]["n_triggers"] == len(blown["survival"]["triggers"]) >= 1
        assert blown["survival"]["triggers"][0]["candidate"] == code and blown["survival"]["triggers"][0]["rule"] == rule
        assert blown["candidates"]["B_Q1"]["level"] == cc.STRONG_PASS  # 各候选的级别照判，阶段判决被一票否决盖过
    unguarded = cc.judge(registry, world(B_Q1={"sharpes": three, "ratio": 0.10}))  # 保证金率 < 25% 只对 GUARD 候选是一票否决
    assert unguarded["stage"] == cc.STRONG_PASS
    no_ratio = cc.judge(registry, world(B_Q1G={"sharpes": three, "guard": True, "ratio": None}))  # 窗口里没有永续仓位：无法定义，不触发
    assert no_ratio["survival"]["passed"]

# ======================================================================================
# 八、冒烟全链路：预检锁 → 训练一次 → 五个候选各回放一次 → 横向对比（合成行情，全部落在临时工作区）
# ======================================================================================
@pytest.fixture(scope="module")
def blind_smoke(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    workspace = tmp_path_factory.mktemp("p12b_blind_smoke")
    registry, home, hook = pb.smoke_workspace(workspace)
    lock = pb.preflight(registry, home, config_hook=hook)
    pb.train(registry, lock, home, config_hook=hook)
    return {
        "workspace": workspace, "registry": registry, "home": home, "hook": hook, "lock": lock,
        "summaries": {code: pb.replay(registry, lock, home, code, config_hook=hook) for code in pb.CODES},
    }


SEEDS = (42, 1042, 2042, 1024, 2024, 3024, 2026, 3026, 4026)


@pytest.mark.slow
def test_blind_smoke_chain_locks_then_trains_once_then_replays_each_candidate_once(blind_smoke: dict[str, Any], tmp_path: Path):
    workspace, registry, home, hook, lock = (blind_smoke[key] for key in ("workspace", "registry", "home", "hook", "lock"))
    assert lock["pnl_computed"] is False and lock["smoke"] and lock["digests"] == {}  # 预检不看盈亏；冒烟不记摘要
    assert lock["n_scored_folds"] == 2 and [row["month"][:7] for row in lock["months"]] == ["2024-07", "2024-08", "2024-09"]
    assert lock["deferred"] == [] and lock["caveats"] == [] and lock["supplementary"] == [] and pb.load_lock(home) == lock
    assert set(lock["pool_caps"]) == {"cta", "carry", "oi", "ai"} and "不足" not in pb.pool_span(lock)  # 合成行情里四条腿都满员
    text = (home / pb.PREFLIGHT_NAME).read_text(encoding="utf-8")
    assert_tables_well_formed(text) and "不含任何盈亏" in text and "可执行起点" in text
    with pytest.raises(RuntimeError, match="已存在"):
        pb.preflight(registry, home, config_hook=hook)  # 锁已存在：不重复预检
    with pytest.raises(RuntimeError, match="只跑一次"):
        pb.train(registry, lock, home, config_hook=hook)
    for code in pb.CODES:
        with pytest.raises(RuntimeError, match="只跑一次"):
            pb.replay(registry, lock, home, code, config_hook=hook)
    tampered = copy.deepcopy(registry)
    tampered["thresholds"]["ai"]["fit_min_samples"] = 1
    with pytest.raises(RuntimeError, match="登记与预检锁里的不一致"):
        pb.check_lock(tampered, lock)
    with pytest.raises(RuntimeError, match="缺少预检锁"):
        pb.load_lock(tmp_path)
    with pytest.raises(ValueError, match="未登记的候选"):
        pb.replay(registry, lock, home, "B_Q9", config_hook=hook)


@pytest.mark.slow
def test_blind_smoke_summaries_carry_the_blind_window_header_and_the_prediction_provenance(blind_smoke: dict[str, Any]):
    workspace, registry, home, summaries = (blind_smoke[key] for key in ("workspace", "registry", "home", "summaries"))
    for code, summary in summaries.items():
        kind = summary["window_kind"]
        assert kind["label"] == pb.BLIND_LABEL and "盲测窗" in kind["note"] and "判决只看" in kind["gate_note"]
        assert summary["stage"].startswith(pb.AI_STAGE_PREFIX if code == "B_A3" else qd.STAGE_P12B)
        if code != "B_A3":
            assert summary["stress_replays"] is None and summary["zero_regression"] is None
        folder = home / ("indep_ai" if code == "B_A3" else "joint") / pb.candidate(registry, code)["run_id"]
        report = (folder / "summary.md").read_text(encoding="utf-8")
        assert any(line.startswith("# ") for line in report.splitlines())
        landed = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert landed["window_kind"] == kind and (folder / "config_snapshot.yaml").exists()
        if code == "B_A3":
            assert "窗口性质：盲测窗" in report.splitlines()[0]  # AI 线报告：标题之前加盲测说明
        else:
            assert "窗口性质" not in report.splitlines()[0] and "合成行情冒烟" in report  # 冒烟不标：与历次阶段同一口径
            formal = {**landed, "smoke": False}  # 正式运行的抬头与 Gate 3 行：同一个汇总去掉冒烟标记后原样渲染
            assert jr.research_window_note(formal) == kind["note"] and jr.gate_note(formal, header=True) == kind["gate_note"]
            assert not kind["note"].startswith("窗口性质：")  # 前缀由报告抬头加，note 自己不带
            base = qd.load_quad_params(blind_smoke["hook"](load_config(REPO_ROOT / pb.candidate(registry, code)["config"])), run_id="x")
            _, smoke_params = qd.smoke_windows(base, qd.synthetic_markets(base.tri.seed))
            rendered = jr.summary_markdown(formal, smoke_params).splitlines()
            assert sum(line.startswith("- 窗口性质：") for line in rendered) == 1 and "- 窗口性质：窗口性质：" not in rendered  # 抬头只出现一次、不重复前缀
    a3 = summaries["B_A3"]
    assert a3["reused_predictions_from"]["dir"].replace("\\", "/").endswith("/p12b_blind_b_a3_seeds")
    assert len(a3["tier_ledgers"]) == 15 and all((workspace / "outputs" / "p12b_blind_b_a3" / item["file"]).exists() for item in a3["tier_ledgers"].values())
    assert sorted(path.name for path in (workspace / "outputs").iterdir()) == sorted(
        [*(pb.candidate(registry, code)["run_id"] for code in pb.CODES), registry["training"]["run_id"]]
    )
    assert all(item["done"] for item in pb.run_state(registry, home, blind_smoke["hook"]).values())
    seeds = json.loads((home / "indep_ai" / "p12b_blind_b_a3_seeds" / "summary.json").read_text(encoding="utf-8"))
    assert not seeds.get("ensemble") and list(seeds["runs"]) == [str(seed) for seed in SEEDS]  # 9 个种子各一条账本，逐种子落盘预测
    landed_seeds = sorted(path.name for path in (workspace / "outputs" / "p12b_blind_b_a3_seeds").iterdir() if path.name.startswith("predictions_"))
    assert landed_seeds == sorted(f"predictions_seed{seed}.parquet" for seed in SEEDS)  # 9 个种子逐个落盘、一个不少



@pytest.mark.slow
def test_comparison_reads_the_blind_tree_and_judges_on_the_scoring_window(blind_smoke: dict[str, Any], tmp_path: Path):
    workspace, registry, home, lock = (blind_smoke[key] for key in ("workspace", "registry", "home", "lock"))

    def build(base: Path, current: dict[str, Any]) -> dict[str, Any]:
        return cc.build_p12b_comparison(
            REPO_ROOT, home=base / "home", joint_reports=base / "home" / "joint", ai_reports=base / "home" / "indep_ai", outputs=base / "outputs",
            blocks=("blind",), registry=registry, lock=current,
        )

    report = build(workspace, lock)
    data, text = report["data"], report["markdown"]
    assert_tables_well_formed(text) and "nan" not in text.lower() and "合成行情冒烟" in text and "实验块 3" in text
    assert_sections_numbered(text)
    assert not re.search(r"[+-]0\.00%", text)  # 差值四舍五入后是 0 时不带正负号
    assert data["verdict"]["stage"] in (cc.SURVIVAL_FAIL, cc.STRONG_PASS, cc.CONDITIONAL_PASS, cc.ALPHA_FAIL)
    assert set(data["candidates"]) == set(pb.CODES) and data["check"]["pools"]["passed"] and data["check"]["provenance"]["B_A3"].endswith("p12b_blind_b_a3_seeds")
    for item in data["candidates"].values():
        assert len(item["tags"]) == 5 and list(item["slices"]) == [piece["name"] for piece in registry["slices"]] and item["identity_error_max"] <= 1e-12
        assert all(row["full_window_metrics_identical"] and row["n_hours"] > 0 for row in item["base"].values())
    assert cc.cp.write_report(report, home / "comparison").exists()  # 可落盘
    landed = json.loads((home / "comparison" / "comparison.json").read_text(encoding="utf-8"))
    assert landed["verdict"]["stage"] == data["verdict"]["stage"]
    rule = data["candidates"]["B_T3"]["base"]["rule"]
    ledger = cc.read_ledger(workspace / "outputs" / "p12b_blind_t3" / "hourly_ledger.csv")
    start, end = datetime.fromisoformat(lock["scoring_start"]), datetime.fromisoformat(lock["scoring_end"])
    before = ledger.filter(pl.col("timestamp") < start)["equity"][-1]  # 冒烟里规则三腿的合成日历比 AI 腿早一天起跑：窗口起点之前已经有一小时
    last = ledger.filter(pl.col("timestamp") <= end)["equity"][-1]
    assert rule["metrics"]["total_return"] == pytest.approx(last / before - 1.0)  # 主计分窗的指标 = 截窗权益路径重算
    clone = tmp_path / "clone"
    shutil.copytree(workspace, clone)
    broken = copy.deepcopy(lock)
    broken["months"][1]["cta_pool"] += 1
    with pytest.raises(RuntimeError, match="预检的逐月币池人数与正式回放落盘的币池截面对不上"):
        build(clone, broken)
    path = clone / "outputs" / "p12b_blind_t3" / "hourly_ledger.csv"
    tampered = pl.when(pl.int_range(pl.len()) >= 100).then(pl.col("equity") * 1.001).otherwise(pl.col("equity"))  # 之后的整段净值抬高 0.1%
    cc.read_ledger(path).with_columns(tampered.alias("equity")).write_csv(path)
    with pytest.raises(RuntimeError, match="复算的指标与入库汇总对不上"):
        build(clone, lock)


@pytest.mark.slow
@needs_dev_window_reports(*(f"reports/joint/{base}" for base in cc.SENS_BASE.values()))
def test_old_window_sections_read_landed_summaries(tmp_path: Path):
    """历史档 · 旧窗各节的读取与排版拿已入库的 12-A 两场汇总当替身（真实归档；来源登记到 2026-11-30，按元数据核验 skip、不读取——
    第三轮独立验收 §4）。盲测树上的读取与排版另有合成输入上的用例（见上）。"""
    joint, outputs = tmp_path / "reports" / "joint", tmp_path / "outputs"
    copies = {cc.sens_run_id(code, kind): base for code, base in cc.SENS_BASE.items() for kind in cc.SENS_KINDS}
    copies.update({base: base for base in cc.SENS_BASE.values()})  # 已入库的 12-A 两场：orig 的零回归对照、实验块 1 的底
    for _, new_id, _ in cc.BLOCK1:  # 实验块 1 的五场及其对照：先用已入库的 12-A 汇总当替身，核对读取与排版的代码路径
        copies[new_id] = "p12a_quad_q1_ai06" if "q1" in new_id else "p12a_quad_q2_ai10"
    for run_id, base in copies.items():
        summary = read(REPO_ROOT / "reports" / "joint" / base / "summary.json")
        summary["run_id"] = run_id
        folder = (outputs if run_id.endswith("_orig") else joint) / run_id
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        shutil.copy(REPO_ROOT / "reports" / "joint" / base / "config_snapshot.yaml", folder / "config_snapshot.yaml")
    report = cc.build_p12b_comparison(REPO_ROOT, joint_reports=joint, outputs=outputs, blocks=("old_window",))
    sens, text = report["data"]["sensitivity"], report["markdown"]
    assert sens["passed"] and not sens["void"] and sens["max_abs_diff"] == 0.0 and sens["n_values_compared"] == 540  # 2 场 × 3 组 × 5 档 × 18 项
    assert all(not any(row["gate_flips"].values()) for row in sens["rows"]) and [row["code"] for row in report["data"]["block1"]["rows"]] == [c for c, _, _ in cc.BLOCK1]
    assert_tables_well_formed(text) and "nan" not in text.lower() and "整块有效" in text and "历史研究对照窗" in text
    assert_sections_numbered(text)
    path = outputs / cc.sens_run_id("Q1", "orig") / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["groups"]["g1"]["levels"]["0.0800%"]["metrics"]["sharpe"] += 0.01  # orig 与已入库汇总差一个数：整块作废
    path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    again = cc.sensitivity_block(joint, outputs)
    assert again["void"] and again["max_abs_diff"] == pytest.approx(0.01)


def test_entry_scripts_route_steps_and_refuse_unknown_candidates(capsys: pytest.CaptureFixture[str]):
    from scripts import run_phase12b_blind

    assert run_phase12b_blind.main(["status", "--smoke-test"]) == 0  # 新建的空工作区：每一步都未完成
    assert "未完成" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        run_phase12b_blind.main(["replay", "NOPE", "--smoke-test"])
    assert error.value.code == 2
    assert run_phase12b_blind.main(["status"]) == 0  # 正式模式的状态只读
    shown = capsys.readouterr().out  # readouterr 读一次就清空：不能放进生成器里逐个词各读一次
    assert any(word in shown for word in ("未完成", "已落盘"))





