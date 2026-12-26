"""阶段二十四 Track 3：四支柱联合统一账户 ``Q_v2`` 的三项升级（docs/PHASE24_REGISTER.md 第 3.6 节 / 第 5 节，口径 K17 ~ K22）。

覆盖：
1. **跨支柱内部轧差**（``carry.account.internal_netting``，缺省关闭）：账户层面按合约配对买单与卖单、``Q_match = min(Q+, Q-)`` 的部分按
   ``2 × Q_match × P × min(r̄+, r̄-)`` 返还（各侧是成交量加权费率；回退成交与零数量不进配对池；同小时不同价即报错）；四条腿联合回放上
   CTA 买入与 AI 卖出同一合约时只有 ``usdt_cash`` / ``equity`` 各多出返还、其余每一列逐位相同，恒等式误差 ``<= 1e-13``；关闭时账本列、
   汇总键集与归因都不多出任何东西；
2. **1H 触价回退 Maker 撮合模型**（``cost.maker_fill_model: bar_touch_fallback``，缺省 ``ideal``，只在 maker 档生效）：买入 ``low < open`` /
   卖出 ``high > open`` 严格击穿才是 Maker，否则 ``close`` + Taker；K 线铺排；CTA / Carry / AI 腿的常规成交按成交价重算数量、紧急成交
   （止损）不进模型；每一根 K 线都击穿时模型与 ``ideal`` 的账本逐位相同；
3. **K18 组级预测的尾部子窗闸**（第一道闸的接受与各类拒绝；两个真实预测源上的第二道闸、SHA-256 钉值；登记容差与阶段十二-B 同值）；
4. **六份配置**：规则七段 = ``p23_ref_t3_dev`` + 保证金警戒（+ 轧差 / 撮合模型两个新键）、AI 段 = 预测源配置的尾部子窗（只差四个允许的键）
   与 K19 的三套规则 / 两档预算，全部常数与 ``docs/phase24_matrix.yaml`` 相同；
5. 编排冒烟（轧差 + 撮合模型 + 组级模式 + Regime 全开的配置在合成行情上端到端跑通，只写 ``outputs/``）。
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from src.carry import backtester as cb
from src.config import REPO_ROOT, load_config
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.indep_ai import backtester as bt
from src.indep_ai import pipeline as ai
from src.joint import quad_p24 as q24
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from src.oi_rev import pipeline as ov
from test_phase4_cta import HOUR, T0, bar, breakout, panel_from, signal_frame
from test_phase5_carry import COST, make_bars
from test_phase5_portfolio import hand_carry, hand_carry_inputs, hand_cta, hand_cta_inputs, no_btc, pair, row
from test_phase6_oi import LONG_SIGNAL
from test_phase6_tri_pillar import CTA_WEIGHT, FEE, OI_SYM, OI_WEIGHT, SYM, hand_oi, hand_oi_inputs, oi_signal
from test_phase12a_quad_and_tcn import RULE_KEYS, differences, flat, hand_dense, hand_leg, hand_predictions, read, redirected

JOINT_DIR = REPO_ROOT / "configs" / "joint"
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase24_matrix.yaml").read_text(encoding="utf-8"))["track3_joint_q_v2"]
RUNS = {run["id"]: run for run in MATRIX["mandatory_runs"]}
SOURCE_CONFIG = {"p13a_base": "p13a_base", "p23_blend_base_v2_r1": "p23_blend_base_v2_r1"}  # 预测源运行名 → 它自己的配置文件
TAIL_KEYS = {"data.start", "folds.fit_start", "folds.oos_start", "folds.n_folds"}  # K18：本场 AI 段允许与预测源不同的四个键
BUDGET_KEYS = {"target_vol_ann", "max_single_weight", "max_gross_leverage", "net_exposure_cap", "portfolio_vol_target_ann"}
FEE_COLUMNS = ("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees", "ai_fees")
EQUITY_COLUMNS = {"equity", "usdt_cash", "futures_equity", "margin_ratio", "cta_gross_leverage", "ai_gross_leverage"}  # 以权益为分母 / 含现金的账本列
TAKER = 0.0010  # 手工世界里 CTA / OI 腿的紧急 / 回退 Taker 费率（常规档仍是 FEE = 0.0008）
TOUCH = (100.0, 100.5, 99.5, 100.0)  # 上下都击穿开盘价的一根 K 线：买入 / 卖出都按 Maker 成交
needs_group_sources = pytest.mark.skipif(
    any(not (REPO_ROOT / "outputs" / source / "summary.json").exists() for source in SOURCE_CONFIG),
    reason="本机没有 p13a_base / p23_blend_base_v2_r1 的组级预测（outputs/ 不入库）",
)


# --------------------------------------------------------------------------------------
# 手工行情上的四条腿（与阶段十二-A 的「CTA 与 AI 在同一个永续上方向相反」同一组行情）
# --------------------------------------------------------------------------------------
def hand_world(
    n: int = 160, cta_bars: dict[int, tuple[float, float, float, float]] | None = None, oi_long: bool = False
) -> tuple[dict[str, Any], Any]:
    """CTA 腿第 4 小时做多 S、第 100 小时趋势衰减离场；Carry 腿持有 S / T 两对；OI 腿缺省没有信号（``oi_long`` 为真时第 4 小时做多 O）；
    AI 腿第 4 小时做空 S。

    ``cta_bars`` 给出时替换 CTA 腿在 S 上的 1H K 线 ``小时 -> (open, high, low, close)``。"""
    end = T0 + (n - 1) * HOUR
    signals = [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)]
    carry_bars = make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")), funding={16: 0.0001})
    if cta_bars is None:
        cta_inputs = hand_cta_inputs(n, signals)
    else:
        panel = panel_from({SYM: {hour: (*values, 0.0) for hour, values in cta_bars.items()}}, start=T0)
        cta_inputs = cp.CtaInputs(
            pools=pl.DataFrame(), members={T0: [SYM]}, signals=signal_frame(SYM, signals, start=T0),
            bars=cta.build_hourly_bars(panel, [SYM], T0, end), btc_bars=cta.build_hourly_bars(panel, [], T0, end), btc_ret=no_btc(),
        )
    dense = hand_dense(n, (SYM,), {16: 0.0001})
    make_leg = lambda: hand_leg(  # noqa: E731  每遍回放各建一条 AI 腿（状态不跨回放共享）
        dense, hand_predictions(dense, {4: {SYM: -0.004}}), (SYM,), decision_hours=4, signal_mode=bt.RAW
    )
    inputs = {
        "cta_inputs": cta_inputs, "cta_params": hand_cta(end, cta.RuleParams()), "carry_inputs": hand_carry_inputs(carry_bars),
        "carry_params": hand_carry(end, cb.AccountParams(max_futures_leverage=2.2)), "carry_cost": COST,
        "oi_inputs": hand_oi_inputs(n, [oi_signal(4, OI_SYM, **LONG_SIGNAL)] if oi_long else [], (OI_SYM,), funding={16: 0.0001}),
        "oi_params": hand_oi(end),
    }
    return inputs, make_leg


def run_hand(inputs: dict[str, Any], leg: qp.AiLeg | None, **switches: Any) -> qp.QuadResult:
    return qp.run_quad(
        inputs["cta_inputs"], inputs["cta_params"], inputs["carry_inputs"], inputs["carry_params"], inputs["carry_cost"],
        inputs["oi_inputs"], inputs["oi_params"], cta_cost=FEE, cta_fee_taker=TAKER, oi_cost=FEE, oi_fee_taker=TAKER, ai=leg, **switches,
    )


def book(high: list[float], low: list[float], close: list[float], symbols: tuple[str, ...] = ("A",)) -> qp._BarBook:
    return qp._BarBook(index={s: j for j, s in enumerate(symbols)}, high=np.array([high]), low=np.array([low]), close=np.array([close]))


def frame(symbol_column: str, rows: list[tuple[str, int, tuple[float, float, float]]]) -> pl.DataFrame:
    """``(合约, 小时偏移, (high, low, close))`` → :func:`qp.build_bar_touch_model` 读的 K 线表。"""
    return pl.DataFrame(
        {
            symbol_column: [r[0] for r in rows], "timestamp": [T0 + dt.timedelta(hours=r[1]) for r in rows],
            "high": [r[2][0] for r in rows], "low": [r[2][1] for r in rows], "close": [r[2][2] for r in rows],
        }
    )


def hand_model(bars: dict[int, tuple[float, float, float, float]]) -> qp.BarTouchFillModel:
    """与 :func:`hand_world` 同一组 K 线的撮合模型：S 永续按 ``bars``、T 永续与 S / T 现货都是上下击穿的 K 线、O 永续是开盘 = 最高 = 最低的 K 线。"""
    n = len(bars)
    return qp.build_bar_touch_model(
        frame(
            "symbol", [(SYM, hour, values[1:]) for hour, values in bars.items()]
            + [("T/USDT:USDT", hour, TOUCH[1:]) for hour in range(n)] + [(OI_SYM, hour, (100.0, 100.0, 100.0)) for hour in range(n)],
        ),
        frame("spot_symbol", [(name, hour, TOUCH[1:]) for name in ("S/USDT", "T/USDT") for hour in range(n)]),
        start=T0, n_hours=n,
    )


def watching_account(**switches: Any) -> qp.QuadAccount:
    carry = SimpleNamespace(
        perp_gross_notional=lambda: 0.45, cost=cb.CarryCost(), rules=cb.CarryRules(), spot_market_value=lambda: 0.40, perp_unrealized=lambda: 0.0,
        pending_opens=[], on_hour_begin=lambda t: None, bars=SimpleNamespace(start=T0),
    )
    oi = SimpleNamespace(gross_notional=lambda: 0.10, unrealized=lambda: 0.0, pending_opens=[], fee=FEE, on_hour_begin=lambda t, i: None)
    return qp.QuadAccount(carry, cb.AccountParams(max_futures_leverage=2.2), oi, **switches)


def write_source(folder: Path, config: dict[str, Any]) -> Path:
    """伪造一个预测源目录：只有第一道闸要读的 ``config_snapshot.yaml``。"""
    folder.mkdir(parents=True)
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": config}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return folder


def tail_of(config: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """预测源配置的尾部子窗（K18：``data.start`` / ``folds.fit_start`` / ``folds.oos_start`` / ``folds.n_folds`` 四个键允许不同）。"""
    tail = copy.deepcopy(config)
    tail["data"]["start"] = "2022-11-01"
    tail["folds"].update(fit_start="2022-11-01", oos_start="2023-12-01", n_folds=10)
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        tail[section][key] = value
    return tail


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ======================================================================================
# 一、跨支柱内部轧差
# ======================================================================================
def test_settle_netting_pairs_buys_and_sells_per_symbol_at_the_volume_weighted_rate_of_each_side():
    account = watching_account(netting=True)
    cash0 = account.usdt_cash
    note = account.note_fill
    note("cta", "A", 1, 2.0, 100.0, 0.0005, True, 100.0, 200.0, 0.0005)  # 买 2 @ 5 bp
    note("ai", "A", -1, 1.5, 100.0, 0.0005, True, 100.0, 150.0, 0.0005)  # 卖 1.5 @ 5 bp
    note("oi", "A", -1, 1.0, 100.0, 0.0004, True, 100.0, 100.0, 0.0004)  # 卖 1.0 @ 4 bp → 卖侧成交量加权费率 (1.5 × 5 + 1.0 × 4) / 2.5 = 4.6 bp
    note("carry", "B", -1, 3.0, 100.0, 0.0008, True, 100.0, 300.0, 0.0008)  # 另一个合约：没有对手盘
    note("oi", "C", 1, 1.0, 100.0, 0.0004, False, 100.0, 100.0, 0.0004)  # 回退（close）成交不进配对池
    note("cta", "C", 1, 0.0, 100.0, 0.0005, True, 100.0, 0.0, 0.0005)  # 零数量
    assert len(account.open_fills) == 4
    account._settle_netting()
    rebate = 400.0 * 0.00046  # 2 × min(2, 2.5) × 100 × min(5 bp, 4.6 bp)
    assert account.usdt_cash == pytest.approx(cash0 + rebate, rel=1e-15)
    stats = account.netting_stats()
    assert set(stats) == {"fee_rebate", "notional_saved", "n_hours_with_netting", "n_symbol_hours", "notional_saved_by_legs"}
    assert stats["fee_rebate"] == pytest.approx(rebate, rel=1e-15) and stats["notional_saved"] == 400.0
    assert (stats["n_hours_with_netting"], stats["n_symbol_hours"]) == (1, 1)
    assert stats["notional_saved_by_legs"] == {"cta×ai+oi": 400.0}  # 买侧只有 CTA、卖侧是 AI 与 OI
    assert account.open_fills == [] and account.netting_rebate_now == pytest.approx(rebate, rel=1e-15)
    account._settle_netting()  # 空池再结算一次：什么都不发生
    assert account.netting_rebate_now == 0.0 and account.netting_rebate_total == pytest.approx(rebate, rel=1e-15)
    account.on_hour_begin(T0 + 5 * HOUR, 5)
    account.note_fill("carry", "A", -1, 1.0, 100.0, 0.0008, True, 100.0, 100.0, 0.0008)
    assert len(account.open_fills) == 1
    account.on_hour_begin(T0 + 6 * HOUR, 6)  # 新的一小时：上小时没配对掉的成交出池（它们早已各自成交，只是没有对手）
    assert account.open_fills == [] and account.netting_rebate_now == 0.0 and account.usdt_cash == pytest.approx(cash0 + rebate, rel=1e-15)


def test_netting_refuses_two_open_fills_at_different_prices_in_one_hour():
    account = watching_account(netting=True)
    account.note_fill("cta", "A", 1, 1.0, 100.0, FEE, True, 100.0, 100.0, FEE)
    account.note_fill("ai", "A", -1, 1.0, 100.5, FEE, True, 100.5, 100.5, FEE)
    with pytest.raises(RuntimeError, match="同一撮合小时的开盘成交不同价"):
        account._settle_netting()


def test_netting_rebates_the_matched_quantity_and_changes_nothing_else():
    inputs, make_leg = hand_world()
    plain, netted = run_hand(inputs, make_leg()), run_hand(inputs, make_leg(), netting=True)
    ai_weight = 0.15 / math.sqrt(365.0) / (0.05 * math.sqrt(6.0))  # 单币波动率定仓：0.15 / √365 / (sigma_day × √N_eff)
    matched = min(CTA_WEIGHT, ai_weight) / 100.0  # 数量：CTA 买 0.1333 名义、AI 卖 0.0641 名义，配对的是较小的一侧
    saved, rebate = 2.0 * matched * 100.0, 2.0 * matched * 100.0 * FEE  # 节省名义 = 2 × Q_match × P；两侧费率相同（都是 FEE）
    assert netted.ledger.columns == list(qp.QUAD_LEDGER_SCHEMA_NETTING) == [*qp.QUAD_LEDGER_SCHEMA, *qp.NETTING_COLUMNS]
    assert plain.ledger.columns == list(qp.QUAD_LEDGER_SCHEMA) and plain.netting is None and plain.fill_model is None
    stats = netted.netting
    assert stats["fee_rebate"] == pytest.approx(rebate, rel=1e-12) and stats["notional_saved"] == pytest.approx(saved, rel=1e-12)
    assert (stats["n_hours_with_netting"], stats["n_symbol_hours"]) == (1, 1)
    assert stats["notional_saved_by_legs"] == {"cta×ai": pytest.approx(saved, rel=1e-12)}
    mine, theirs = row(netted.ledger, 4), row(plain.ledger, 4)
    assert mine["netting_fee_rebate"] == pytest.approx(rebate, rel=1e-12) and mine["netting_notional_saved"] == pytest.approx(saved, rel=1e-12)
    changed = {name for name in plain.ledger.columns if mine[name] != theirs[name]}
    assert changed == EQUITY_COLUMNS  # 成交当小时：只有含现金的权益各列（以及以权益为分母的杠杆）各多出返还；持仓与费用科目逐位相同
    assert mine["usdt_cash"] == pytest.approx(theirs["usdt_cash"] + rebate, rel=1e-15)
    assert mine["equity"] == pytest.approx(theirs["equity"] + rebate, rel=1e-15)
    assert netted.ledger["netting_fee_rebate"].sum() == pytest.approx(rebate, rel=1e-12)
    assert netted.ledger["netting_notional_saved"].sum() == pytest.approx(saved, rel=1e-12)
    assert int((netted.ledger["netting_fee_rebate"] != 0.0).sum()) == 1  # 只有第 4 小时有配对
    check = qp.quad_account_check(netted.ledger, initial_equity=1.0)
    assert set(check) == {"max_balance_sheet_error", "max_attribution_error", "max_netting_identity_error"}
    assert check["max_balance_sheet_error"] == 0.0 and check["max_netting_identity_error"] <= qp.NETTING_TOL
    assert set(qp.quad_account_check(plain.ledger, initial_equity=1.0)) == {"max_balance_sheet_error", "max_attribution_error"}
    attribution = qp.quad_attribution(netted.ledger, initial_equity=1.0)
    assert set(qp.NETTING_KEYS) <= set(attribution) and attribution["attribution_error"] <= qp.NETTING_TOL
    assert attribution["netting_identity_error"] <= qp.NETTING_TOL and attribution["netting_fee_rebate"] == pytest.approx(rebate, rel=1e-12)
    fees = sum(float(netted.ledger[column].sum()) for column in FEE_COLUMNS)
    assert attribution["netting_share_of_fees"] == pytest.approx(rebate / fees, rel=1e-12)
    plain_attribution = qp.quad_attribution(plain.ledger, initial_equity=1.0)
    assert not set(qp.NETTING_KEYS) & set(plain_attribution) and qp.netting_totals(plain.ledger, 0.0) == {}  # 关闭：键集不多出任何东西
    trade, alone = netted.cta_result.trades.row(0, named=True), plain.cta_result.trades.row(0, named=True)
    assert trade["fee_open"] == alone["fee_open"]  # 各腿自己的费用科目照旧全额扣
    assert netted.ai_result.fills["fee"].to_list() == plain.ai_result.fills["fee"].to_list()
    assert netted.ai_result.fills["notional"].to_list() == plain.ai_result.fills["notional"].to_list()


def test_the_account_watches_fills_only_when_netting_or_a_fill_model_is_on():
    quiet = watching_account()
    assert quiet.watch_fills is False and quiet.fill_terms("cta", "A", 1, T0, 100.0, FEE, TAKER) == (100.0, FEE, True)
    netting = watching_account(netting=True)
    assert netting.watch_fills is True and netting.fill_terms("cta", "A", 1, T0, 100.0, FEE, TAKER) == (100.0, FEE, True)  # 轧差自己不改价
    calls: list[tuple[Any, ...]] = []

    def terms(*args: Any, **kwargs: Any) -> tuple[float, float, bool]:
        calls.append((args, kwargs))
        return 99.0, TAKER, False

    modelled = watching_account(fill_model=qp.BarTouchFillModel(T0, book([], [], []), book([], [], [])))
    modelled.fill_model.terms = terms  # type: ignore[method-assign]
    assert modelled.watch_fills is True
    assert modelled.fill_terms("carry", "S", -1, T0 + 3 * HOUR, 100.0, 0.001, 0.0012, spot=True) == (99.0, TAKER, False)
    assert calls == [(("S", -1, 3, 100.0, 0.001, 0.0012), {"spot": True})]


# ======================================================================================
# 二、1H 触价回退 Maker 撮合模型
# ======================================================================================
def test_bar_touch_terms_follow_the_strict_touch_rule():
    perp = book([100.6, 100.5, 100.0, 100.0], [100.0, 99.5, 100.0, 100.0], [100.4, 100.0, 100.0, 100.2])
    model = qp.BarTouchFillModel(T0, perp, book([100.5], [99.5], [100.0], ("S",)))
    assert model.terms("A", 1, 0, 100.0, 0.0003, TAKER) == (100.4, TAKER, False)  # low == open：买入没有击穿 → close + Taker
    assert model.terms("A", -1, 0, 100.0, 0.0003, TAKER) == (100.0, 0.0003, True)  # high > open：卖出击穿 → open + Maker
    assert model.terms("A", 1, 1, 100.0, 0.0003, TAKER) == (100.0, 0.0003, True)  # low < open：买入击穿
    assert model.terms("A", -1, 2, 100.0, 0.0003, TAKER) == (100.0, TAKER, False)  # high == open：卖出没有击穿（回退价恰好是开盘价）
    assert model.terms("A", 1, 3, 100.0, 0.0003, TAKER) == (100.2, TAKER, False)  # 上下都没有击穿：买入回退
    assert model.terms("A", -1, 3, 100.0, 0.0003, TAKER) == (100.2, TAKER, False)  # 卖出也回退（回退价比开盘价高：对卖出是有利的）
    assert model.terms("S", 1, 0, 100.0, 0.001, 0.0012, spot=True) == (100.0, 0.001, True)  # 现货腿读现货那本 K 线
    with pytest.raises(ValueError, match="没有 Z 在第 0 小时"):
        model.terms("Z", 1, 0, 100.0, 0.0003, TAKER)
    with pytest.raises(ValueError, match="没有 A 在第 4 小时"):
        model.terms("A", 1, 4, 100.0, 0.0003, TAKER)
    broken = qp.BarTouchFillModel(T0, book([100.5, float("nan")], [99.5, 99.5], [100.0, 100.0]), book([100.5], [99.5], [100.0]))
    with pytest.raises(ValueError, match="不完整"):
        broken.terms("A", 1, 1, 100.0, 0.0003, TAKER)


def test_build_bar_touch_model_lays_out_the_two_books_on_the_replay_window():
    perp = frame("symbol", [("B", 1, (100.0, 99.0, 100.5)), ("A", 0, (100.5, 99.5, 100.0)), ("A", -1, (1.0, 1.0, 1.0)), ("A", 4, (2.0, 2.0, 2.0))])
    spot = frame("spot_symbol", [("S", 0, (100.2, 99.8, 100.0)), ("S", 2, (100.2, 99.8, 100.1))])
    model = qp.build_bar_touch_model(perp, spot, start=T0, n_hours=4)
    assert model.perp.index == {"A": 0, "B": 1} and model.spot.index == {"S": 0}
    assert model.perp.close.shape == (2, 4) and model.spot.high.shape == (1, 4)
    assert model.perp.close[0, 0] == 100.0 and np.isnan(model.perp.close[0, 1]) and np.isnan(model.perp.close[0, 3])  # 窗外（-1、4 小时）的行不进 K 线书
    assert model.perp.close[1, 1] == 100.5 and model.spot.close[0, 2] == 100.1
    assert model.terms("B", -1, 1, 100.0, 0.0003, TAKER) == (100.5, TAKER, False)  # high == open：卖出没有击穿 → close + Taker
    assert model.terms("B", 1, 1, 100.0, 0.0003, TAKER) == (100.0, 0.0003, True)  # low < open：买入击穿
    with pytest.raises(ValueError, match="没有 Z 在第 0 小时"):
        model.terms("Z", 1, 0, 100.0, 0.0003, TAKER)
    with pytest.raises(ValueError, match="B 第 0 小时 K 线不完整"):
        model.terms("B", 1, 0, 100.0, 0.0003, TAKER)  # 合约在 K 线书里，但这一小时缺线


def test_regular_fills_fall_back_to_close_plus_taker_when_the_bar_does_not_touch():
    n = 160
    bars = {hour: TOUCH for hour in range(n)}
    bars[4] = (100.0, 100.6, 100.0, 100.4)  # CTA / AI 腿成交的这一小时：low == open（买入不击穿 → 回退 close 100.4）、high > open（AI 卖出击穿）
    inputs, make_leg = hand_world(n, bars, oi_long=True)
    plain, modelled = run_hand(inputs, make_leg()), run_hand(inputs, make_leg(), fill_model=hand_model(bars))
    trade, alone = modelled.cta_result.trades.row(0, named=True), plain.cta_result.trades.row(0, named=True)
    assert alone["entry_price"] == 100.0 and alone["fee_open"] == pytest.approx(alone["notional"] * FEE, rel=1e-12)
    assert trade["entry_price"] == 100.4 and trade["notional"] == alone["notional"]  # 成交价换成 close，名义不变
    assert trade["qty"] == pytest.approx(trade["notional"] / 100.4, rel=1e-12)  # 数量按成交价重算
    assert trade["fee_open"] == pytest.approx(trade["notional"] * TAKER, rel=1e-12)  # 回退成 Taker
    assert (trade["exit_price"], trade["exit_time"]) == (100.0, alone["exit_time"])  # 第 100 小时的平仓：K 线击穿 → Maker，价格与费率不变
    assert trade["fee_exit"] == pytest.approx(trade["qty"] * 100.0 * FEE, rel=1e-12)
    fills = modelled.ai_result.fills
    assert fills["priced_by"].to_list() == ["open"] and fills["price"].to_list() == [100.0] and fills["fee_rate"].to_list() == [FEE]
    stats = modelled.fill_model
    assert set(stats) == {*qp.QUAD_PILLARS, "total"}
    cta = stats["cta"]
    assert cta["n_regular"] == 2 and cta["n_taker_fallback"] == 1 and cta["n_maker"] == 1
    assert cta["notional_regular"] == pytest.approx(trade["notional"] + trade["qty"] * trade["exit_price"], rel=1e-12)  # 名义按成交价计
    assert cta["adverse_slippage_notional"] == pytest.approx(0.4 * trade["qty"], rel=1e-12)  # 买入在更高的 close 成交：不利
    assert cta["extra_fee_vs_ideal"] == pytest.approx(trade["notional"] * (TAKER - FEE), rel=1e-12)
    assert cta["maker_fill_rate_by_count"] == 0.5
    assert cta["adverse_slippage_bps"] == pytest.approx(0.4 * trade["qty"] / cta["notional_regular"] * 1e4, rel=1e-12)
    assert (stats["ai"]["n_regular"], stats["ai"]["n_maker"], stats["ai"]["n_taker_fallback"]) == (1, 1, 0)
    perp_fills = modelled.carry_result.fills.filter(pl.col("leg") == cb.PERP).height
    assert stats["carry"]["n_regular"] == perp_fills and stats["carry"]["n_taker_fallback"] == 0  # Carry 只有永续腿进披露，现货腿不进
    oi = stats["oi"]  # OI 腿在开盘 = 最高 = 最低的 K 线上买入、72 小时后时间止损卖出：两笔都没有击穿 → 回退 close（= 开盘价）+ Taker
    assert (oi["n_regular"], oi["n_taker_fallback"], oi["n_maker"]) == (2, 2, 0)
    assert oi["adverse_slippage_notional"] == 0.0 and oi["extra_fee_vs_ideal"] == pytest.approx(2 * OI_WEIGHT * (TAKER - FEE), rel=1e-12)
    assert modelled.oi_result.trades.row(0, named=True)["fee_open"] == pytest.approx(OI_WEIGHT * TAKER, rel=1e-12)
    for key in qp.FILL_STAT_KEYS:
        assert stats["total"][key] == pytest.approx(sum(stats[leg][key] for leg in qp.QUAD_PILLARS), rel=1e-12)
    assert modelled.netting is None and plain.fill_model is None
    check = qp.quad_account_check(modelled.ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12


def test_when_every_bar_touches_the_model_reproduces_the_ideal_ledger_bit_for_bit():
    n = 160
    bars = {hour: TOUCH for hour in range(n)}
    bars[4] = (100.0, 100.6, 99.4, 100.2)  # 上下都击穿：CTA 买入与 AI 卖出都仍是 Maker
    inputs, make_leg = hand_world(n, bars)
    plain, modelled = run_hand(inputs, make_leg()), run_hand(inputs, make_leg(), fill_model=hand_model(bars))
    assert modelled.ledger.equals(plain.ledger) and modelled.cta_result.trades.equals(plain.cta_result.trades)
    assert modelled.carry_result.fills.equals(plain.carry_result.fills) and modelled.ai_result.fills.equals(plain.ai_result.fills)
    assert all(modelled.fill_model[leg]["n_taker_fallback"] == 0 for leg in (*qp.QUAD_PILLARS, "total"))
    assert modelled.fill_model["total"]["extra_fee_vs_ideal"] == 0.0


def test_urgent_exits_keep_their_price_and_fee_and_never_enter_the_model():
    n = 160
    bars = {hour: TOUCH for hour in range(n)}
    for hour in range(30, n):  # 第 30 小时跳空跌到 93：CTA 多单止损（紧急平仓）
        bars[hour] = (93.0, 93.5, 92.5, 93.0)
    inputs, make_leg = hand_world(n, bars)
    plain, modelled = run_hand(inputs, make_leg()), run_hand(inputs, make_leg(), fill_model=hand_model(bars))
    trade, alone = modelled.cta_result.trades.row(0, named=True), plain.cta_result.trades.row(0, named=True)
    assert trade["exit_reason"] == cta.EXIT_STOP and trade["exit_time"] == alone["exit_time"] and trade["exit_price"] == alone["exit_price"]
    assert trade["fee_exit"] == alone["fee_exit"] == pytest.approx(trade["qty"] * trade["exit_price"] * TAKER, rel=1e-12)
    assert (modelled.fill_model["cta"]["n_regular"], modelled.fill_model["cta"]["n_maker"]) == (1, 1)  # 只有第 4 小时的开仓进过模型
    assert modelled.cta_result.trades.height == plain.cta_result.trades.height == 1


def test_the_two_new_config_keys_default_off_and_refuse_bad_values():
    cfg = read("configs/joint/p12a_quad_q1_ai06.yaml")
    stripped, netting, maker = q24.pop_phase24_keys(cfg)
    assert netting is False and maker == qp.MAKER_IDEAL == "ideal" and stripped == cfg  # 缺省关闭：原配置一字不改
    assert "internal_netting" not in stripped["carry"]["account"] and "maker_fill_model" not in stripped["cost"]
    broken = copy.deepcopy(cfg)
    broken["carry"]["account"]["internal_netting"] = "yes"
    with pytest.raises(ValueError, match="internal_netting 只能是 true / false"):
        q24.pop_phase24_keys(broken)
    broken["carry"]["account"]["internal_netting"] = True
    broken["cost"]["maker_fill_model"] = "limit"
    with pytest.raises(ValueError, match="maker_fill_model 只能是"):
        q24.pop_phase24_keys(broken)
    assert cfg["carry"]["account"].get("internal_netting") is None  # 传进来的配置字典不被改动
    assert q24.GROUP_GATE_KEYS == ("data.start", "folds.fit_start", "folds.oos_start", "folds.n_folds") and set(q24.GROUP_GATE_KEYS) == TAIL_KEYS
    assert q24.VARIANT_TOL == qd.VARIANT_TOL == 1e-12


# ======================================================================================
# 三、K18 组级预测的尾部子窗闸
# ======================================================================================
def test_the_first_gate_accepts_a_strict_tail_of_the_source(tmp_path: Path):
    source_cfg = read(AI_DIR / "p13a_base.yaml")
    source = write_source(tmp_path / "src", source_cfg)
    tail = tail_of(source_cfg)
    theirs = ai.load_params(source_cfg, run_id="source")
    info = q24.tail_subwindow(tail, ai.load_params(tail, run_id="tail"), source, smoke=False)
    assert info == {
        "fold_offset": 11, "source_run_id": source_cfg["run"]["name"], "source_data_start": theirs.data_start.isoformat(),
        "source_window": [theirs.folds.oos_start.isoformat(), theirs.folds.oos_end.isoformat()], "source_n_folds": 21,
        "allowed_differences": list(q24.GROUP_GATE_KEYS),
    }
    landed = read(JOINT_DIR / "p24_q_base_a3.yaml")["ai"]  # 入库配置里的 AI 段就是这样一个尾部子窗（另加编排层自己的四个键）
    landed.pop("reuse_preds_sha256")
    params = qd.load_quad_params(load_config(JOINT_DIR / "p24_q_base_a3.yaml"), run_id="p24_q_base_a3")
    assert q24.tail_subwindow(params.cfg_ai, params.ai, source, smoke=False)["fold_offset"] == 11
    diff = differences(flat(landed), flat({**source_cfg, "enabled": True, "reuse_preds": ["outputs/p13a_base"], "group_preds_mode": True}))
    assert {key for key in diff if not key.startswith("trading.")} == TAIL_KEYS  # 除交易段（K19 的风险预算）外只差这四个键
    assert {key: diff[key][1] for key in TAIL_KEYS} == {"data.start": "2022-11-01", "folds.fit_start": "2022-11-01", "folds.oos_start": "2023-12-01", "folds.n_folds": 10}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"folds.fit_start": "2022-07-01"}, r"folds\.fit_start（2022-07-01 00:00:00\+00:00）必须等于 data\.start（2022-11-01 00:00:00\+00:00）"),
        ({"folds.oos_start": "2023-11-01"}, "相差 32 个自然月，不是 test_months = 3 的整数倍"),
        ({"folds.n_folds": 9}, "折数不对齐：本场 9 折 \\+ 偏移 11 ≠ 源 21 折"),
        ({"data.start": "2019-06-01", "folds.fit_start": "2019-06-01"}, "早于源运行"),
        ({"folds.oos_end": "2026-04-30 23:00:00"}, "六段里有 1 个键不一致：folds\\.oos_end（源 .* → 当前 .*2026, 4, 30, 23.*）"),  # 样本外终点不在允许不同的四个键里
    ],
)
def test_the_first_gate_refuses_everything_that_is_not_a_strict_tail(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    source_cfg = read(AI_DIR / "p13a_base.yaml")
    source = write_source(tmp_path / "src", source_cfg)
    tail = tail_of(source_cfg, **changes)
    with pytest.raises(ValueError, match=message):
        q24.tail_subwindow(tail, ai.load_params(tail, run_id="tail"), source, smoke=False)


def test_the_first_gate_refuses_a_difference_outside_the_four_allowed_keys(tmp_path: Path) -> None:
    source_cfg = read(AI_DIR / "p13a_base.yaml")
    source = write_source(tmp_path / "src", source_cfg)
    tail = tail_of(source_cfg)  # 种子整体平移（集成组跟着平移，配置本身合法）：seeds 是六段之一 → 拒绝
    tail["run"]["seeds"] = [seed + 100_000 for seed in source_cfg["run"]["seeds"]]
    tail["run"]["ensemble_groups"] = [[seed + 100_000 for seed in group] for group in source_cfg["run"]["ensemble_groups"]]
    with pytest.raises(ValueError, match="六段里有 1 个键不一致：seeds"):
        q24.tail_subwindow(tail, ai.load_params(tail, run_id="tail"), source, smoke=False)


def test_the_second_gate_refuses_sources_without_group_files_before_building_anything(tmp_path: Path) -> None:
    source_cfg = read(AI_DIR / "p13a_base.yaml")
    solo = write_source(tmp_path / "solo", {**source_cfg, "run": {k: v for k, v in source_cfg["run"].items() if k != "ensemble_groups"}})
    with pytest.raises(ValueError, match="只支持声明了 run.ensemble_groups 的预测源"):
        q24.group_predictions(SimpleNamespace(), solo, fold_offset=11, n_folds=10, expected_sha256=None, smoke=False, window=[])
    empty = write_source(tmp_path / "empty", source_cfg)  # 声明了集成组但目录里没有组级预测文件
    with pytest.raises(ValueError, match="缺少 predictions_g1.parquet"):
        q24.group_predictions(SimpleNamespace(), empty, fold_offset=11, n_folds=10, expected_sha256=None, smoke=False, window=[])


def test_sha256_of_a_file_is_the_hex_digest(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"crypto_xs_quant" * 100_000)  # 超过一个读块（1 MiB）
    assert q24.sha256_of(payload) == hashlib.sha256(b"crypto_xs_quant" * 100_000).hexdigest()


@pytest.mark.slow
@needs_group_sources
def test_the_second_gate_passes_on_the_real_blend_source_and_refuses_a_wrong_pin():
    params = qd.load_quad_params(load_config(JOINT_DIR / "p24_q_regd_10.yaml"), run_id="p24_q_regd_10")
    assert params.reuse_preds_sha256 == {f"g{k}": sha256_of(params.reuse_preds[0] / f"predictions_g{k}.parquet") for k in (1, 2, 3)}
    tri = params.tri
    perp = qd.read_panel(tri.carry.perp_panel_dir, start=tri.carry.panel_start, end=tri.carry.panel_end)
    for pinned, message in (
        ({**params.reuse_preds_sha256, "g1": "0" * 64}, "SHA-256 与配置钉的期望值不符"),
        ({**params.reuse_preds_sha256, "g9": "0" * 64}, "不是预测源的集成组"),
    ):
        with pytest.raises(ValueError, match=message):
            qd.ai_inputs(dataclasses.replace(params, reuse_preds_sha256=pinned), smoke=False, panel=perp)
    ai_in = qd.ai_inputs(params, smoke=False, panel=perp)
    assert set(ai_in.predictions) == {"g1", "g2", "g3"} and [group["id"] for group in ai_in.groups] == ["g1", "g2", "g3"]
    n_sources = 2 if "blend" in json.loads((params.reuse_preds[0] / "summary.json").read_text(encoding="utf-8")) else 1  # 融合运行：两个源各带自己的成员
    for group, seeds in zip(ai_in.groups, params.ai.ensemble_groups, strict=True):
        assert group["seeds"] == list(seeds) and sorted(m["seed"] for m in group["members"]) == sorted(seeds * n_sources)
    first = ai_in.predictions["g1"]
    n = int(first.y_hat.size)
    assert n > 0 and np.isfinite(first.y_hat).all() and (first.sigma_day > 0).all()
    for rep in ("g2", "g3"):
        assert np.array_equal(ai_in.predictions[rep].hour_idx, first.hour_idx) and np.array_equal(ai_in.predictions[rep].symbol_idx, first.symbol_idx)
    info = ai_in.provenance
    assert info["mode"] == q24.GROUP_MODE and info["fold_offset"] == 11 and (info["n_folds"], info["n_folds_source"]) == (10, 21)
    assert info["sha256"] == params.reuse_preds_sha256 and info["sha256_pinned"] is True
    assert info["n_predictions_per_group"] == n and set(info["n_predictions_per_group_source"]) == {"g1", "g2", "g3"}
    assert len(set(info["n_predictions_per_group_source"].values())) == 1 and next(iter(info["n_predictions_per_group_source"].values())) > n  # 源的全部 21 折
    assert info["allowed_differences"] == list(q24.GROUP_GATE_KEYS) and info["variant_tol"] == q24.VARIANT_TOL
    assert info["tail_subwindow"]["fold_offset"] == 11 and info["variant_check"]["max_abs_label_diff"] <= q24.VARIANT_TOL
    assert ai_in.regime is not None and ai_in.regime.mode == "defensive" and ai_in.regime.n_hours == ai_in.dense.n_hours  # R0_DEF 打开
    assert ai_in.regime_panel is not None and ai_in.regime_panel["source"].endswith("p23_dev_batch2_panel")


# ======================================================================================
# 四、六份联合配置
# ======================================================================================
def test_the_six_joint_configs_follow_the_matrix_and_the_two_templates():
    rule = read("configs/portfolio/p23_ref_t3_dev.yaml")
    guard = MATRIX["margin_guard"]
    assert (guard["margin_guard_mode"], guard["deleverage_trigger_leverage"], guard["deleverage_target_leverage"]) == ("all_perp_deleverage", 2.5, 2.0)
    assert set(RUNS) == {"p24_q_base_a3", "p24_q_bl28_06", "p24_q_regd_06", "p24_q_regd_10", "p24_q_regd_10_net", "p24_q_regd_10_net_mk"}
    assert sorted(JOINT_DIR.glob("p24_q_*.yaml")) == [JOINT_DIR / f"{run_id}.yaml" for run_id in sorted(RUNS)]  # 两个条件场都不触发：没有它们的配置
    tail_values = {"data.start": rule["data"]["start"], "folds.fit_start": rule["data"]["start"], "folds.oos_start": rule["data"]["oos_start"], "folds.n_folds": 10}
    for run_id, run in RUNS.items():
        cfg = read(JOINT_DIR / f"{run_id}.yaml")
        assert run["rule"] == "T3_ASVOL" and run["ai_source"] in SOURCE_CONFIG and cfg["panel_variant"]
        expected_rule = {key: copy.deepcopy(rule[key]) for key in RULE_KEYS}
        expected_rule["run"].update(name=run_id, reports_dir="reports/joint")
        expected_rule["carry"]["account"].update(
            margin_guard_mode=guard["margin_guard_mode"], deleverage_trigger_leverage=guard["deleverage_trigger_leverage"],
            deleverage_target_leverage=guard["deleverage_target_leverage"],
        )
        if run["internal_netting"]:
            expected_rule["carry"]["account"]["internal_netting"] = True
        if run["maker_fill_model"] != qp.MAKER_IDEAL:
            expected_rule["cost"]["maker_fill_model"] = run["maker_fill_model"]
        assert {key: cfg[key] for key in RULE_KEYS} == expected_rule, run_id
        source_cfg = read(AI_DIR / f"{SOURCE_CONFIG[run['ai_source']]}.yaml")
        section = {key: value for key, value in cfg["ai"].items() if key != "reuse_preds_sha256"}
        diff = differences(flat(section), flat({**source_cfg, "enabled": True, "reuse_preds": [f"outputs/{run['ai_source']}"], "group_preds_mode": True}))
        assert {key for key in diff if not key.startswith("trading.")} == TAIL_KEYS, run_id
        assert {key: diff[key][1] for key in TAIL_KEYS} == tail_values, run_id  # 四个允许不同的键：本场 = 规则三腿的面板读取起点 / 样本外起点 / 10 折
        preset = MATRIX["budget_presets"][run["ai_budget"]]
        expected_trading = {key: value for key, value in source_cfg["trading"].items() if key != "execution_watch"}  # 联合层没有 AI 线独立回测的事后敞口观测：不带入
        expected_trading.update({key: preset[key] for key in BUDGET_KEYS})  # K19：三套规则都只换 AI 腿风险预算的五个键
        if run["ai_rules"] != "a3_legacy":  # p23_db03_a：另开统一 P0 执行基线的三个回放开关 + 弱信号滤网 0（融合源的配置里本来就有）
            expected_trading.update(deadband_post_scale=True, order_risk_review=True, order_review_conservative=True, weak_entry_filter_quantile=0.0)
        if run["ai_rules"] == "p23_db03_d_r0def":
            expected_trading.update(resize_fraction=0.5, regime_scale_mode="defensive")  # D 路径 0.5 + R0_DEF
        assert cfg["ai"]["trading"] == expected_trading and set(BUDGET_KEYS) <= set(preset), run_id
        assert "execution_watch" not in cfg["ai"]["trading"]
        assert cfg["ai"]["reuse_preds"] == [f"outputs/{run['ai_source']}"] and cfg["ai"]["group_preds_mode"] is True and cfg["ai"]["enabled"] is True
        assert set(cfg["ai"]["reuse_preds_sha256"]) == {"g1", "g2", "g3"}
        assert all(len(digest) == 64 and digest == digest.lower() and all(c in "0123456789abcdef" for c in digest) for digest in cfg["ai"]["reuse_preds_sha256"].values())
        for rep, digest in cfg["ai"]["reuse_preds_sha256"].items():  # 钉的就是本机组级预测文件（outputs/ 不入库：本机有才核对）
            path = REPO_ROOT / "outputs" / run["ai_source"] / f"predictions_{rep}.parquet"
            assert not path.exists() or sha256_of(path) == digest, (run_id, rep)


def test_the_six_joint_configs_load_with_the_registered_switches_and_refuse_misuse():
    for run_id, run in RUNS.items():
        params = qd.load_quad_params(load_config(JOINT_DIR / f"{run_id}.yaml"), run_id=run_id)
        assert params.group_preds is True and params.internal_netting is run["internal_netting"] and params.maker_fill_model == run["maker_fill_model"]
        assert params.guard is not None and params.guard.mode == "all_perp_deleverage"
        assert params.reuse_preds == (REPO_ROOT / "outputs" / run["ai_source"],)
        assert params.reuse_preds_sha256 == {rep: digest.lower() for rep, digest in read(JOINT_DIR / f"{run_id}.yaml")["ai"]["reuse_preds_sha256"].items()}
        assert "组级预测的尾部子窗闸（K18）" in qd.config_line(params)
    assert qd.STAGE_P24 != qd.STAGE and "阶段二十四" in qd.STAGE_P24 and "Q_v2" in qd.STAGE_P24
    assert qd.load_quad_params(load_config(JOINT_DIR / "p24_q_regd_10.yaml"), run_id="p24_q_regd_10").stage == qd.STAGE_P24
    assert qd.load_quad_params(load_config(JOINT_DIR / "p24_q_regd_10.yaml"), run_id="any_name").stage == qd.STAGE_P24  # 看开关不看运行名
    assert qd.load_quad_params(load_config("configs/joint/p12a_quad_q1_ai06.yaml"), run_id="p12a_quad_q1_ai06").stage == qd.STAGE  # 旧运行的阶段标签不变
    assert qd.load_quad_params(load_config("configs/joint/p12a_quad_q1_ai06.yaml"), run_id="p24_anything").stage == qd.STAGE  # 老配置换 p24_ 运行名也不是阶段二十四
    plain = qd.load_quad_params(load_config("configs/joint/p12a_quad_q1_ai06.yaml"), run_id="x")
    assert plain.group_preds is False and plain.internal_netting is False and plain.maker_fill_model == qp.MAKER_IDEAL and "尾部子窗闸" not in qd.config_line(plain)

    def mutated(run_id: str, edit: Any) -> dict[str, Any]:
        cfg = read(JOINT_DIR / f"{run_id}.yaml")
        edit(cfg)
        return cfg

    with pytest.raises(ValueError, match="只接受一个预测源目录"):
        qd.load_quad_params(mutated("p24_q_base_a3", lambda cfg: cfg["ai"]["reuse_preds"].append("outputs/p23_blend_base_v2_r1")), run_id="x")
    with pytest.raises(ValueError, match="ai.reuse_preds_sha256 只在 ai.group_preds_mode 打开时给出"):
        qd.load_quad_params(mutated("p24_q_base_a3", lambda cfg: cfg["ai"].pop("group_preds_mode")), run_id="x")
    with pytest.raises(ValueError, match="组代号|集成组"):
        qd.load_quad_params(mutated("p24_q_base_a3", lambda cfg: cfg["ai"]["reuse_preds_sha256"].pop("g3")), run_id="x")
    with pytest.raises(ValueError, match="需要配置里有小资金 Maker 专项档"):
        qd.load_quad_params(mutated("p24_q_regd_10_net_mk", lambda cfg: cfg["cost"].pop("maker")), run_id="x")
    with pytest.raises(ValueError, match="maker_fill_model 只能是"):
        qd.load_quad_params(mutated("p24_q_regd_10_net_mk", lambda cfg: cfg["cost"].__setitem__("maker_fill_model", "touch")), run_id="x")
    with pytest.raises(ValueError, match="internal_netting 只能是 true / false"):
        qd.load_quad_params(mutated("p24_q_regd_10_net", lambda cfg: cfg["carry"]["account"].__setitem__("internal_netting", 1)), run_id="x")


# ======================================================================================
# 五、编排冒烟：轧差 + 撮合模型 + 组级模式 + Regime 全开
# ======================================================================================
@pytest.mark.slow
def test_smoke_runs_the_fully_switched_config_end_to_end_and_never_writes_reports(tmp_path: Path):
    cfg = redirected(JOINT_DIR / "p24_q_regd_10_net_mk.yaml", tmp_path)
    summary = qd.run_phase12a_quad(cfg, smoke=True, run_id="p24_unit_smoke", console=ov.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == "p24_unit_smoke" and summary["stage"] == qd.STAGE_P24
    assert summary["units"] == ["g1", "g2", "g3"] and summary["zero_regression"] is None and summary["ai"] is not None
    assert summary["ai"]["group_preds_mode"] == qd.GROUP_MODE_SMOKE and summary["ai"]["reused_predictions_from"] is None  # 冒烟：进程内训练
    text = (tmp_path / "outputs" / "p24_unit_smoke" / "summary.md").read_text(encoding="utf-8")
    assert "冒烟模式：在合成面板上把配置里的模型各训一遍" in text and "跨支柱内部轧差" in text and "bar_touch_fallback" in text
    assert set(summary["netting"]) == {"0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"}  # 轧差在每一档都生效
    assert set(summary["netting"]["maker"]) == {"netting_fee_rebate", "netting_notional_saved", "netting_share_of_fees", "netting_n_hours_with_netting", "netting_identity_error"}
    assert summary["maker_fill_model"]["model"] == "bar_touch_fallback" and set(summary["maker_fill_model"]["units"]) == set(summary["units"])
    for unit in summary["units"]:
        levels = summary["groups"][unit]["levels"]
        for tag, block in levels.items():
            assert block["account"]["netting_identity_error"] <= qp.NETTING_TOL and block["account"]["max_balance_sheet_error"] == 0.0
            path = tmp_path / "outputs" / "p24_unit_smoke" / f"{unit}_hourly_ledger_{'maker' if tag == 'maker' else 'cost' + tag.rstrip('%')}.csv"
            if not path.exists():  # 中位重复单元的基准档账本就是汇总顶层的那一份 hourly_ledger.csv
                assert unit == summary["median_unit"] and tag == "0.0800%"
                path = tmp_path / "outputs" / "p24_unit_smoke" / "hourly_ledger.csv"
            ledger = pl.read_csv(path, schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
            assert ["netting_notional_saved", "netting_fee_rebate"] == ledger.columns[-2:]  # 轧差打开：账本只多这两列
        stats = levels["maker"]["maker_fill_model"]
        assert set(stats) == {*qp.QUAD_PILLARS, "total"} and stats["total"]["n_regular"] == sum(stats[leg]["n_regular"] for leg in qp.QUAD_PILLARS)
        assert stats["total"]["n_maker"] + stats["total"]["n_taker_fallback"] == stats["total"]["n_regular"] and stats["total"]["n_regular"] > 0
        for tag in ("0.0500%", "0.0800%", "0.1000%", "0.1500%"):
            assert "maker_fill_model" not in levels[tag]  # 四个 Taker 档不挂模型（口径 K21）
    snapshot = yaml.safe_load((tmp_path / "outputs" / "p24_unit_smoke" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["resolved"]["internal_netting"] is True and snapshot["resolved"]["maker_fill_model"] == "bar_touch_fallback"
    assert snapshot["resolved"]["ai"]["group_preds_mode"] is True
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/
