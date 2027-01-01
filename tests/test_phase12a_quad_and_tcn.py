"""阶段十二-A 统一账户四支柱联合层与独立 AI 线 ``cs_zscore`` 的测试（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 3 节 Gate 1）。

覆盖：
1. **Q0 零回归**：``ai.enabled: false`` 的联合账户与三支柱原路径（``T3_ASVOL``）逐小时逐位相同——手工行情上账本与三条腿的逐笔记录
   逐位相同，合成行情上进程内零回归自检的最大偏差为 0；正式分支与已入库汇总、本地逐小时 / 逐日明细的对账（伪造入库树）；
2. **四条腿共用一张资产负债表**：``Total_Equity = USDT_Cash + Spot_MV + Perp_UPnL(四腿)`` 每小时误差为 0，
   ``equity = E0 + CTA + Carry + OI_Rev + AI`` 的归因恒等式误差 < 1e-12，四腿损益加总严格等于账户总损益；
3. **保守独立计费**：CTA 与 AI 在同一个永续上持相反方向时，两边各自按名义额收足手续费、各自结算资金费率，不轧差；
4. **2.2 × Futures_Equity 硬约束**：只等比缩减 AI 腿当次的新开 / 加仓（成交后正好顶在上限），平仓 / 减仓 / 缺线强平永不被拦截，
   Carry 绝不被强平；
5. **AI 腿与独立 AI 线逐项对账**：独立账本模式下与 ``run_backtest`` 的逐笔成交、权益、损益拆解一致（含 ``cs_zscore``）；
6. **零前视**：篡改截断时刻之后的永续 / 现货 / metrics / 资金费率，四腿账户账本、AI 成交与已了结记录在截断时刻及之前逐元素不变；
7. **``cs_zscore``**：截面均值 0 / 标准差 1、``|V_t| < 4`` 与 ``std <= 1e-8`` 的退化处理、开仓 / 维持 / 平仓真值表、严格因果；
8. **架构边界**（AST）：联合层只依赖共享底座、三条规则腿、组合层与 AI 线；五个分支与组合层都不反向导入联合层；
9. **配置**：三份联合配置的规则七段与 ``T3_ASVOL`` 逐键相同、AI 段与 ``A3`` 只差规格书列出的键；``N2_F / N2_ZF`` 与 ``R_N2``
   只差规格书列出的键；历史日期不出现在任何引擎与配置里；
10. 编排冒烟（只写 ``outputs/``、不写 ``reports/``）；
11. **横向对比只读已落盘的汇总**：先在一棵伪造的「全部实验已入库」的树上跑通全部小节并逐项核对数字，再逐项验证登记不符、
    入库产物互相矛盾时会报错；冒烟汇总带着对比模块要读的全部键（防两边结构漂移）。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import re
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY
from landed_paths import needs_dev_window_reports
from landed_paths import needs_rule_sources
import yaml

from scripts.compare_phase12a import main as compare_cli
from scripts.run_phase12a_quad import main as quad_cli
from src.carry import backtester as cb
from src.carry import metrics as cm
from src.config import REPO_ROOT, UTC, load_config
from src.cta import backtester as cta
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp9
from src.indep_ai import pipeline as ai
from src.indep_ai import report as ai_report
from src.indep_ai import universe as un
from src.joint import compare_p12a as cq
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from src.joint import report as jr
from src.oi_rev import pipeline as ov
from src.portfolio import audit_p0 as a0
from src.portfolio import audit_p11 as a11
from src.portfolio import pipeline as pp
from src.portfolio import tri_pillar as tp
from src.portfolio import tri_pipeline as tq
from test_phase4_cta import T0, bar, breakout, panel_from
from test_phase4_meta_ai import SHARED, imported_modules, src_roots
from test_phase5_carry import COST, HOUR, assert_identical, assert_tables_well_formed, make_bars, tamper
from test_phase5_portfolio import five_pairs, hand_carry, hand_carry_inputs, hand_cta, hand_cta_inputs, pair, row
from test_phase6_oi import LONG_SIGNAL, tamper_metrics
from test_phase6_tri_pillar import CTA_WEIGHT, FEE, OI_SYM, SYM, hand_oi, hand_oi_inputs, oi_signal, run_tri
from test_phase9_indep_ai import FIVE_BRANCH_RULES
from landed_paths import normalize_text

JOINT_DIR = REPO_ROOT / "configs" / "joint"
Q0, Q1, Q2 = "p12a_quad_q0_rule_only", "p12a_quad_q1_ai06", "p12a_quad_q2_ai10"
JOINT_CONFIGS = {Q0: JOINT_DIR / f"{Q0}.yaml", Q1: JOINT_DIR / f"{Q1}.yaml", Q2: JOINT_DIR / f"{Q2}.yaml"}
T3_CONFIG = "configs/portfolio/p9_ctrl_t3_acct_svol.yaml"
A3_CONFIG = "configs/indep_ai/p11_ai_a3_rb2_ens_fund.yaml"
RN2_CONFIG = "configs/indep_ai/p10_ai_r_n2_tcn100k.yaml"
N2F_CONFIG, N2ZF_CONFIG = "configs/indep_ai/p12a_ai_n2_fund.yaml", "configs/indep_ai/p12a_ai_n2_zscore_fund.yaml"
P12B_BLIND_AI_CONFIGS = (  # 阶段十二-B：盲测里 B_A3 的两份独立 AI 线配置（A3 只改窗口与折数）——9 个种子的训练运行与复用它的集成运行
    "configs/indep_ai/p12b_blind_b_a3.yaml", "configs/indep_ai/p12b_blind_b_a3_seeds.yaml",
)
RULE_KEYS = ("run", "data", "portfolio", "cta", "carry", "oi_rev", "cost")
AI_COST = bt.CostSpec(FEE, FEE)
MAPPED = dict(weight_state_mode=bt.MTM)  # 让阶段十映射开启的最小一组开关（独立账本对账用）


def flat(mapping: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def read(path: Path | str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / path if not Path(path).is_absolute() else Path(path)).read_text(encoding="utf-8"))


def hand_dense(
    n_hours: int, symbols: tuple[str, ...], funding: dict[int, float] | None = None, prices: dict[int, float] | None = None
) -> un.DensePanel:
    """价格缺省恒定在 100 的 1H 行情铺成的稠密面板（与手工 CTA / OI 腿的行情同一组价格与资金费率）；``prices`` 按小时改写价格。"""
    panel = panel_from(
        {symbol: {h: ((prices or {}).get(h, 100.0),) * 4 + ((funding or {}).get(h, 0.0),) for h in range(n_hours)} for symbol in symbols}, start=T0
    )
    return un.build_dense(panel, T0, T0 + (n_hours - 1) * HOUR)


def hand_predictions(dense: un.DensePanel, scores: dict[int, dict[str, float]], sigma: float = 0.05) -> bt.Predictions:
    """手工预测：``scores[小时][合约] = y_hat``（没给的合约当期没有预测）。"""
    hours, names, values = [], [], []
    for hour, part in scores.items():
        for symbol, value in part.items():
            hours.append(dense.hour_index(T0 + hour * HOUR))
            names.append(symbol)
            values.append(value)
    index = {symbol: j for j, symbol in enumerate(dense.symbols)}
    return bt.Predictions(np.array(hours), np.array([index[name] for name in names]), np.array(values), np.full(len(values), sigma))


def hand_leg(dense: un.DensePanel, preds: bt.Predictions, symbols: tuple[str, ...], **rules: Any) -> qp.AiLeg:
    return qp.AiLeg(dense, {T0: list(symbols)}, preds, bt.TradingRules(**{**MAPPED, **rules}), AI_COST)


def run_quad_hand(
    n_hours: int, cta_signals: list[tuple], carry_bars: cb.PairBars, ai: qp.AiLeg | None = None, oi_rows: list[dict] | None = None,
    oi_symbols: tuple[str, ...] = (SYM,), *, leverage: float = 2.2, cta_sizing: cta.SizingParams | None = None,
    prices: dict[int, float] | None = None, funding: dict[int, float] | None = None, cta_funding: dict[int, float] | None = None,
) -> qp.QuadResult:
    """与阶段六 ``run_tri`` 同一组手工行情（价格恒定 100）上的四支柱回放；``ai`` 为 None 即 Q0。"""
    end = T0 + (n_hours - 1) * HOUR
    return qp.run_quad(
        hand_cta_inputs(n_hours, cta_signals, funding=cta_funding), hand_cta(end, cta.RuleParams(), cta_sizing),
        hand_carry_inputs(carry_bars), hand_carry(end, cb.AccountParams(max_futures_leverage=leverage)), COST,
        hand_oi_inputs(n_hours, oi_rows or [], oi_symbols, prices=prices, funding=funding), hand_oi(end), cta_cost=FEE, oi_cost=FEE, ai=ai,
    )


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """合成行情上的四条腿输入：规则三腿取 Q0 配置（冒烟窗口），AI 腿用随机预测（4H 决策、cs_demean + mtm + 净敞口上限 + 组合波动缩放）。"""
    params = qd.load_quad_params(load_config(JOINT_CONFIGS[Q0]), run_id="unit_q0")
    markets, params = qd.smoke_windows(params, qd.synthetic_markets(params.tri.seed))
    tri = params.tri
    inputs = qd.rule_inputs(markets, tri)
    dense = un.build_dense(markets.perp, tri.carry.panel_start, tri.carry.panel_end)
    members = list(dense.symbols[:16])
    pools = {stamp: members for stamp in un.month_starts(tri.carry.oos_start, tri.carry.oos_end)}
    rng = np.random.default_rng(12)
    hours = np.arange(dense.hour_index(tri.carry.oos_start), dense.hour_index(tri.carry.oos_end) + 1, 4)
    rows = [(int(h), j) for h in hours for j in range(len(members)) if rng.random() < 0.85]
    preds = bt.Predictions(
        hour_idx=np.array([r[0] for r in rows]), symbol_idx=np.array([r[1] for r in rows]), y_hat=rng.normal(0.0, 0.004, len(rows)),
        sigma_day=np.abs(rng.normal(0.04, 0.02, len(rows))) + 0.005,
    )
    rules = bt.TradingRules(
        decision_hours=4, signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15
    )
    return SimpleNamespace(params=params, tri=tri, markets=markets, inputs=inputs, dense=dense, pools=pools, preds=preds, rules=rules)


def world_leg(world: SimpleNamespace, dense: un.DensePanel | None = None, **rules: Any) -> qp.AiLeg:
    return qp.AiLeg(dense if dense is not None else world.dense, world.pools, world.preds, replace(world.rules, **rules), AI_COST)


def world_level(world: SimpleNamespace, leg: qp.AiLeg | None, inputs: dict[str, Any] | None = None) -> qd.tq.TriLevel:
    tri = world.tri
    return qd.quad_level(inputs if inputs is not None else world.inputs, tri, tri.carry.cost.at(FEE), ai_leg=leg, cta_cost=FEE, oi_cost=FEE)


# ======================================================================================
# 一、Q0 零回归：不挂 AI 腿的联合账户就是 T3_ASVOL 的三支柱账户
# ======================================================================================
def test_without_the_ai_leg_every_hour_and_every_record_is_the_tri_account_bit_for_bit():
    n = 160
    carry_bars = make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")), funding={16: 0.0001})
    oi_rows = [oi_signal(4, OI_SYM, **LONG_SIGNAL), oi_signal(60, OI_SYM, close=102.0, ema_20=101.0)]
    prices, funding, cta_funding = {h: 101.0 for h in range(60, n)}, {16: 0.0001}, {16: 0.0001}
    theirs = run_tri(
        n, [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)], carry_bars, oi_rows, (OI_SYM,), prices=prices, funding=funding,
        cta_funding=cta_funding,
    )
    mine = run_quad_hand(
        n, [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)], carry_bars, None, oi_rows, (OI_SYM,), prices=prices, funding=funding,
        cta_funding=cta_funding,
    )
    assert mine.ai_result is None and mine.ai_cap is None
    assert mine.ledger.columns == list(qp.QUAD_LEDGER_SCHEMA) == [*tp.TRI_LEDGER_SCHEMA, *qp.AI_LEDGER_COLUMNS]
    assert_identical(mine.ledger.select(theirs.ledger.columns), theirs.ledger)  # 三支柱账本的每一列逐位相同
    assert np.array_equal(mine.equity, theirs.equity) and float(np.abs(mine.equity - theirs.equity).max()) == 0.0
    assert mine.cta_result.trades.equals(theirs.cta_result.trades) and mine.cta_result.stops.equals(theirs.cta_result.stops)
    assert mine.carry_result.trades.equals(theirs.carry_result.trades) and mine.carry_result.fills.equals(theirs.carry_result.fills)
    assert mine.carry_result.counts == theirs.carry_result.counts
    assert mine.oi_result.trades.equals(theirs.oi_result.trades)
    assert theirs.cta_result.trades.height > 0 and theirs.carry_result.trades.height > 0 and theirs.oi_result.trades.height > 0
    for name, dtype in qp.AI_LEDGER_COLUMNS.items():  # 不挂 AI 腿：AI 各列记 0 / 否，不是空值
        column = mine.ledger[name]
        assert (not column.any()) if dtype == pl.Boolean else (column == 0).all(), name
    assert mine.ledger["ai_gross_leverage"].is_nan().sum() == 0
    assert qp.quad_account_check(mine.ledger, initial_equity=1.0) == tp.account_check(theirs.ledger, initial_equity=1.0)
    mine_attribution = qp.quad_attribution(mine.ledger, initial_equity=1.0)
    theirs_attribution = tp.pillar_attribution(theirs.ledger, initial_equity=1.0)
    assert all(mine_attribution[key] == value for key, value in theirs_attribution.items() if key != "attribution_error")
    assert mine_attribution["attribution_error"] < 1e-15 and mine_attribution["ai_pnl"] == 0.0  # 误差本身只差求和顺序的末位


@pytest.mark.slow
def test_q0_zero_regression_check_passes_with_zero_deviation(world, tmp_path: Path):
    levels, maker = qd.replay_tiers(world.inputs, world.params, None, qd.RULE_ONLY)
    zero = qd.zero_regression(world.params, world.inputs, levels, maker, smoke=True, root=tmp_path)
    assert zero["mode"] == "smoke_in_process" and zero["passed"]
    assert zero["max_abs_equity_diff"] == 0.0 and zero["max_abs_metric_diff"] == 0.0
    assert zero["ledger_identical"] and zero["trades_identical"] and zero["reference"].startswith("T3_ASVOL")
    assert set(levels) == {0.0005, 0.0008, 0.001, 0.0015} and maker is not None and maker.tag == "maker"


@pytest.mark.slow
def test_four_legs_share_one_balance_sheet_and_sum_to_the_account_pnl(world):
    result = world_level(world, world_leg(world)).result
    ledger, leg = result.ledger, result.ai_result
    assert leg is not None and leg.fills.height > 0 and result.cta_result.trades.height > 0 and result.oi_result.trades.height > 0
    assert ledger.columns == list(qp.QUAD_LEDGER_SCHEMA) and ledger.height == world.inputs["cta"].bars.n_hours
    assert (ledger["equity"] - (ledger["usdt_cash"] + ledger["spot_mv"] + ledger["perp_upnl"])).abs().max() == 0.0
    np.testing.assert_allclose(  # 全账户永续名义是四条腿的合计（求和顺序不同，允许末位差；carry_unrealized 含现货腿的浮动，不能拿来拆 perp_upnl）
        ledger["perp_gross_notional"].to_numpy(),
        (ledger["carry_perp_notional"] + (ledger["cta_gross_notional"] + (ledger["oi_gross_notional"] + ledger["ai_gross_notional"]))).to_numpy(),
        rtol=1e-14, atol=0.0,
    )
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    attribution = qp.quad_attribution(ledger, initial_equity=1.0)
    assert sum(attribution[f"{p}_pnl"] for p in qp.QUAD_PILLARS) == pytest.approx(attribution["total_pnl"], abs=1e-12)
    assert attribution["total_pnl"] == pytest.approx(result.equity[-1] - 1.0, rel=1e-15)  # 四腿损益加总严格等于账户总损益
    assert attribution["ai_pnl"] == pytest.approx(leg.pnl["net"], rel=1e-12) and leg.identity_error < 1e-12
    for column in ("cta_fees", "carry_fees_spot", "carry_fees_perp", "oi_fees", "ai_fees"):
        assert ledger[column].sum() > 0.0, column  # 四条腿都在真实扣费
    # AI 腿自己的账：账本里的费用、资金费与成交额流量等于逐笔成交的合计
    assert ledger["ai_fees"].sum() == pytest.approx(leg.fills["fee"].sum(), rel=1e-12)
    assert ledger["ai_traded_notional"].sum() == pytest.approx(leg.fills["notional"].abs().sum(), rel=1e-12)
    assert ledger["ai_realized_pnl"].sum() == pytest.approx(leg.symbols["price_pnl"].sum(), rel=1e-12)
    assert leg.max_target_leverage <= 1.0 + 1e-12  # AI 腿自己的名义杠杆上限（相对账户总权益）
    assert leg.fills["time"].min() >= world.tri.carry.oos_start and leg.fills["time"].max() <= world.tri.carry.oos_end
    on_decision = leg.fills["time"].dt.hour() % 4 == 0
    assert leg.fills["priced_by"].unique().to_list() == ["open"] and on_decision.sum() > 0.9 * leg.fills.height
    for fill in leg.fills.filter(~on_decision).to_dicts():  # 决策时钟之外的成交只能是缺线顺延：前一个小时该合约没有有效 K 线
        j, previous = world.dense.symbols.index(fill["symbol"]), world.dense.hour_index(fill["time"] - HOUR)
        assert not world.dense.valid[j, previous]
    # 决策点上的硬约束在手工行情（价格不变）上逐笔核对，见下面的 2.2× 测试；合成行情里盘后还有一小时的漂移，这里只确认约束确实触发过
    assert result.ai_cap is not None and result.ai_cap["n_cap_decisions"] > 0 and result.ai_cap["cap_scaled_notional"] > 0.0
    daily = qp.daily_returns(result.timestamps, result.equity, ledger, initial_equity=1.0)
    account = daily["equity"].to_numpy() / np.r_[1.0, daily["equity"].to_numpy()[:-1]] - 1.0
    np.testing.assert_allclose(daily.select("cta_ret", "carry_ret", "oi_ret", "ai_ret").sum_horizontal().to_numpy(), account, rtol=0, atol=1e-12)
    corr = qp.pillar_correlation(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert corr["labels"] == ["CTA", "Carry", "OI_Rev", "AI"] and corr["n_days"] == daily.height and corr["matrix"] is not None
    matrix = np.array(corr["matrix"], dtype=float)
    assert matrix.shape == (4, 4) and np.array_equal(matrix, matrix.T) and (np.diag(matrix) == 1.0).all()
    np.testing.assert_allclose(matrix, np.corrcoef(daily.select("cta_ret", "carry_ret", "oi_ret", "ai_ret").to_numpy().T), rtol=1e-9, atol=1e-12)
    assert list(corr["pairs"]) == ["cta|carry", "cta|oi", "cta|ai", "carry|oi", "carry|ai", "oi|ai"]
    years = qp.yearly_table(result.timestamps, result.equity, ledger, initial_equity=1.0)
    nav = 1.0
    for entry in years:  # 各腿当年贡献之和 = 当年净值倍数 − 1；逐年净值连乘 = 期末权益
        assert sum(entry[f"{p}_contribution"] for p in qp.QUAD_PILLARS) == pytest.approx(entry["nav"] - 1.0, abs=1e-12)
        nav *= entry["nav"]
    assert nav == pytest.approx(result.equity[-1], rel=1e-12)
    risks = qp.pillar_risks(result.timestamps, result.equity, ledger, initial_equity=1.0)
    assert sum(risks[p]["vol_contribution"] for p in qp.QUAD_PILLARS) == pytest.approx(1.0, abs=1e-12)
    rule_only = world_level(world, None).result
    assert result.carry_result.trades.height > 0 and rule_only.ai_result is None


# ======================================================================================
# 二、保守独立计费：同一个永续上方向相反的腿各付各的
# ======================================================================================
def test_cta_and_ai_on_the_same_coin_in_opposite_directions_each_pay_full_fees_and_funding():
    n = 160
    symbols = (SYM,)
    carry_bars = make_bars(n, pairs=(pair(SYM), pair("T/USDT:USDT")), funding={16: 0.0001})
    funding = {16: 0.0001}
    dense = hand_dense(n, symbols, funding)  # AI 腿在第 4 小时做空 S（与 CTA 的多头相反）
    leg = hand_leg(dense, hand_predictions(dense, {4: {SYM: -0.004}}), symbols, decision_hours=4, signal_mode=bt.RAW)
    both = run_quad_hand(n, [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)], carry_bars, leg, funding=funding, cta_funding=funding)
    cta_only = run_quad_hand(n, [breakout(4, 100.0, score=0.5), bar(100, 100.0, -0.5)], carry_bars, None, funding=funding, cta_funding=funding)
    ai_dense = hand_dense(n, symbols, funding)
    ai_only = run_quad_hand(n, [], carry_bars, hand_leg(ai_dense, hand_predictions(ai_dense, {4: {SYM: -0.004}}), symbols, decision_hours=4, signal_mode=bt.RAW), funding=funding)
    ledger, fills = both.ledger, both.ai_result.fills
    assert fills.height == 1 and (fills["symbol"][0], fills["time"][0]) == (SYM, T0 + 4 * HOUR) and fills["qty_delta"][0] < 0.0
    ai_weight = 0.15 / math.sqrt(365.0) / (0.05 * math.sqrt(6.0))  # 单币波动率定仓：0.15 / √365 / (sigma_day × √N_eff)，远在单币上限之下
    assert fills["notional"][0] == pytest.approx(-ai_weight, rel=1e-12) and fills["fee"][0] == pytest.approx(ai_weight * FEE, rel=1e-12)
    at_open = row(ledger, 4)
    assert (at_open["n_long"], at_open["n_ai_short"], at_open["n_ai_long"]) == (1, 1, 0)  # 同一个永续上一多一空
    assert at_open["cta_gross_notional"] == pytest.approx(CTA_WEIGHT, rel=1e-12) and at_open["ai_gross_notional"] == pytest.approx(ai_weight, rel=1e-12)
    assert at_open["equity"] == pytest.approx(1.0 - (CTA_WEIGHT + ai_weight) * FEE, rel=1e-12)  # 两边的开仓费都实扣
    cta_trade, alone = both.cta_result.trades.row(0, named=True), cta_only.cta_result.trades.row(0, named=True)
    assert cta_trade["fee_open"] == alone["fee_open"] == pytest.approx(CTA_WEIGHT * FEE, rel=1e-12)
    assert fills["fee"][0] == ai_only.ai_result.fills["fee"][0]  # 有没有 CTA 的相反头寸，AI 腿的手续费一分不少
    at_settle = row(ledger, 16)
    notional = 0.09 * (1.0 - (CTA_WEIGHT + ai_weight) * FEE)
    assert at_settle["cta_funding_pnl"] == pytest.approx(-CTA_WEIGHT * 0.0001, rel=1e-12)  # 多头付
    assert at_settle["ai_funding_pnl"] == pytest.approx(ai_weight * 0.0001, rel=1e-12)  # 空头收，各算各的
    assert at_settle["carry_funding_pnl"] == pytest.approx(2 * notional * 0.0001, rel=1e-12)
    assert ai_only.ledger["ai_funding_pnl"].sum() == pytest.approx(ai_weight * 0.0001, rel=1e-12)
    assert row(ledger, 15)["ai_funding_pnl"] == 0.0 and ledger["ai_funding_pnl"].sum() == at_settle["ai_funding_pnl"]
    attribution = qp.quad_attribution(ledger, initial_equity=1.0)
    assert attribution["ai_sum_fees"] == pytest.approx(ai_weight * FEE, rel=1e-12)
    assert attribution["ai_sum_funding_pnl"] == pytest.approx(ai_weight * 0.0001, rel=1e-12)
    assert attribution["ai_pnl"] == pytest.approx(ai_weight * (0.0001 - FEE), rel=1e-12)
    assert attribution["funding_net_total"] == pytest.approx(
        -(CTA_WEIGHT * 0.0001) + 2 * notional * 0.0001 + ai_weight * 0.0001, rel=1e-12
    )
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12


# ======================================================================================
# 三、2.2 × Futures_Equity 硬约束：只缩减 AI 当次新开 / 加仓，平仓不拦，Carry 不动
# ======================================================================================
BIG_AI = dict(decision_hours=24, signal_mode=bt.RAW, target_vol_ann=1.5, n_eff=1.0, max_single_weight=1.0, max_gross_leverage=1.0)


def fake_leg_account(**state: float) -> qp.QuadAccount:
    """只挂几个回调的假引擎拼出的四支柱账户（算额度公式用）：各腿的名义 / 浮盈都由参数直接给定。"""
    carry = SimpleNamespace(
        perp_gross_notional=lambda: state.get("carry", 0.45), cost=cb.CarryCost(), rules=cb.CarryRules(),
        spot_market_value=lambda: state.get("spot", 0.40), perp_unrealized=lambda: state.get("carry_upnl", 0.0), pending_opens=[],
    )
    oi = SimpleNamespace(gross_notional=lambda: state.get("oi", 0.10), unrealized=lambda: 0.0, pending_opens=[], fee=FEE)
    ai = SimpleNamespace(
        unrealized=lambda: state.get("ai_upnl", 0.0), gross_notional=lambda: state.get("ai", 0.30),
        reserved_gross=lambda: state.get("ai", 0.30) + state.get("ai_pending", 0.0),
    )
    account = qp.QuadAccount(carry, cb.AccountParams(max_futures_leverage=state.get("leverage", 2.2)), oi, ai)
    account.usdt_cash = state.get("cash", 0.60)
    account.cta = SimpleNamespace(gross_notional=lambda: state.get("cta", 0.13), unrealized=lambda: 0.0, pending_opens=[], fee=FEE)
    return account


def test_rule_leg_room_subtracts_the_ai_leg_and_the_ai_room_is_the_post_fill_margin():
    base, quad = fake_leg_account(ai=0.0), fake_leg_account()
    assert quad.equity() == base.equity() and quad.futures_equity() == base.futures_equity()
    assert quad.ai_reserved_gross() == 0.30 and base.ai_reserved_gross() == 0.0
    futures, equity = quad.futures_equity(), quad.equity()
    assert futures == pytest.approx(0.60) and equity == pytest.approx(1.00)
    # 规则三腿的账户级额度 = 三支柱账户的公式再扣掉 AI 腿（已持仓 + 仍在排队的开仓 / 加仓）
    assert quad.cta_leverage_cap() == pytest.approx(max(2.2 * futures - 0.45 - 0.10 - 0.30, 0.0) / ((1.0 + 2.2 * FEE) * equity), rel=1e-15)
    assert base.cta_leverage_cap() == pytest.approx(max(2.2 * futures - 0.45 - 0.10, 0.0) / ((1.0 + 2.2 * FEE) * equity), rel=1e-15)
    assert quad.cta_leverage_cap() < base.cta_leverage_cap()
    assert quad.oi_leverage_cap(quad.oi) == pytest.approx(max(2.2 * futures - 0.45 - 0.13 - 0.30, 0.0) / ((1.0 + 2.2 * FEE) * equity), rel=1e-15)
    assert quad.new_perp_room() < base.new_perp_room()  # Carry 的新开额度同样扣掉 AI 腿的名义
    pending = fake_leg_account(ai_pending=0.05).cta_leverage_cap()
    assert pending == pytest.approx(max(2.2 * futures - 0.45 - 0.10 - 0.35, 0.0) / ((1.0 + 2.2 * FEE) * equity), rel=1e-15)
    floating = fake_leg_account(ai_upnl=0.02)
    assert floating.equity() == pytest.approx(1.02) and floating.futures_equity() == pytest.approx(0.62)  # AI 的浮盈进两张权益
    # AI 腿自己的额度：成交后「其它三腿 + AI」的永续名义 <= 2.2 × 成交后的期货保证金权益（本腿开仓费已预留）
    leg = SimpleNamespace(cost=AI_COST)
    plan = qp.CapPlan(fixed_gross=0.10, new_gross=0.70, fixed_traded=0.02, new_traded=0.80)
    factor = quad.cap_factor(leg, plan)
    others, gross = 0.45 + 0.13 + 0.10, 0.45 + 0.13 + 0.10 + 0.10 + factor * 0.70
    after = futures - FEE * (0.02 + factor * 0.80)
    assert 0.0 < factor < 1.0 and gross == pytest.approx(2.2 * after, rel=1e-15)  # 正好顶在上限
    assert quad.cap_factor(leg, qp.CapPlan(0.70, 0.0, 0.0, 0.0)) == 1.0  # 没有新开 / 加仓：不缩减（平仓指令不受限）
    assert quad.cap_factor(leg, qp.CapPlan(0.0, 0.01, 0.0, 0.01)) == 1.0  # 额度够：原样放行
    assert quad.cap_factor(leg, qp.CapPlan(0.10, 5.0, 0.02, 5.0)) == pytest.approx(0.5397 / 5.0088, rel=1e-3)  # 想要的越多，系数越小
    assert fake_leg_account(cash=0.20).cap_factor(leg, plan) == 0.0  # 已经超限（额度为负）：缩到 0，不出现负数
    # 同小时仍在排队的 Carry 新开配对：买现货占用现金、现货市值不进期货保证金权益——AI 的额度按成交后的权益算
    account = fake_leg_account()
    account.carry.pending_opens = [SimpleNamespace(weight=0.05, equity_at_entry=1.0)]  # 现货本金 0.05，永续名义近似相同
    carry_cost = account.carry.cost
    reserved = 0.05 * (1.0 + carry_cost.spot_one_way + carry_cost.fee_perp_one_way)
    expected = min(1.0, max(0.0, (2.2 * (futures - reserved) - (others + 0.05) - 0.10 - 2.2 * FEE * 0.02) / (0.70 + 2.2 * FEE * 0.80)))
    assert account.cap_factor(leg, plan) == pytest.approx(expected, rel=1e-15)
    assert account.cap_factor(leg, plan) < factor  # Carry 同小时还要开仓：留给 AI 的额度更小


def test_account_cap_scales_the_ai_open_to_the_remaining_room_and_leaves_the_rest_alone():
    n = 96
    symbols = (SYM,)
    carry_bars = make_bars(n, pairs=five_pairs())
    dense = hand_dense(n, symbols)
    oi_rows = [oi_signal(4, OI_SYM, **LONG_SIGNAL)]
    signals = [breakout(4, 100.0, score=0.5), bar(60, 100.0, -0.5)]
    # AI 腿第 24 小时想开 1.0×（基础权重 1.57 被单币上限截到 1.0），第 48 小时预测归零平仓；此时 CTA、Carry、OI_Rev 都已持仓
    leg = hand_leg(dense, hand_predictions(dense, {24: {SYM: 0.004}, 48: {SYM: 0.0}}), symbols, **BIG_AI)
    both = run_quad_hand(n, signals, carry_bars, leg, oi_rows, (OI_SYM,))
    alone = run_quad_hand(n, signals, carry_bars, None, oi_rows, (OI_SYM,))
    ledger, fills = both.ledger, both.ai_result.fills
    before, at_fill, at_close = row(ledger, 23), row(ledger, 24), row(ledger, 48)
    assert at_fill["carry_traded"] == 0.0 and at_close["carry_traded"] == 0.0  # Carry 在这两个小时没有开平仓
    wanted = before["equity"]  # 目标权重 1.0 × 决策时点账户权益
    others = before["carry_perp_notional"] + before["cta_gross_notional"] + before["oi_gross_notional"]
    factor = min(1.0, max(0.0, (2.2 * before["futures_equity"] - others) / (wanted * (1.0 + 2.2 * FEE))))
    assert 0.0 < factor < 1.0 and at_fill["perp_gross_notional"] > 2.2 * at_fill["futures_equity"] * 0.999
    assert fills.height == 2 and (fills["time"].to_list()) == [T0 + 24 * HOUR, T0 + 48 * HOUR]
    assert fills["notional"][0] == pytest.approx(factor * wanted, rel=1e-12) and fills["qty_delta"][0] > 0.0
    assert at_fill["ai_gross_notional"] == pytest.approx(factor * wanted, rel=1e-12)
    assert at_fill["perp_gross_notional"] == pytest.approx(2.2 * at_fill["futures_equity"], rel=1e-9)  # 成交后正好顶在上限
    assert at_fill["ai_cap_touched"] and at_fill["ai_cap_scaled_notional"] == pytest.approx((1.0 - factor) * wanted, rel=1e-12)
    assert both.ai_cap == {"n_cap_decisions": 1, "cap_scaled_notional": pytest.approx((1.0 - factor) * wanted, rel=1e-12)}
    # 只动 AI 当次新开：三条规则腿的逐笔记录与不挂 AI 腿时逐位相同（它们都在 AI 之前成交），Carry 绝不被强平
    assert both.carry_result.trades.equals(alone.carry_result.trades) and both.carry_result.counts == alone.carry_result.counts
    assert both.carry_result.counts["n_halvings"] == 0 and (ledger["n_pairs"][8:] == 5).all()  # 第 8 小时开出的 5 对全程持有
    assert both.cta_result.trades.equals(alone.cta_result.trades) and both.oi_result.trades.equals(alone.oi_result.trades)
    assert (at_fill["n_pairs"], at_fill["n_long"], at_fill["n_oi_long"]) == (5, 1, 1)
    # 平仓不被拦截：第 48 小时账户仍然顶在上限附近，AI 腿的全平指令按全部持仓名义成交
    assert fills["notional"][1] == pytest.approx(-(factor * wanted), rel=1e-12) and fills["qty_delta"][1] < 0.0
    assert at_close["ai_gross_notional"] == 0.0 and at_close["n_ai_long"] == 0 and not at_close["ai_cap_touched"]
    assert both.ai_cap["n_cap_decisions"] == 1
    traded = (ledger["cta_traded_notional"] + ledger["carry_traded"] + ledger["oi_traded_notional"] + ledger["ai_traded_notional"]) > 0.0
    ratio = (ledger["perp_gross_notional"] / ledger["futures_equity"]).filter(traded)
    assert (ratio <= 2.2 + 1e-9).all() and ratio.max() == pytest.approx(2.2, rel=1e-9)  # 有成交的每个小时都不超上限
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12
    free = run_quad_hand(n, signals, carry_bars, hand_leg(dense, hand_predictions(dense, {24: {SYM: 0.004}}), symbols, **BIG_AI), oi_rows, (OI_SYM,), leverage=100.0)
    assert free.ai_cap == {"n_cap_decisions": 0, "cap_scaled_notional": 0.0} and row(free.ledger, 24)["ai_gross_notional"] == pytest.approx(
        row(free.ledger, 23)["equity"], rel=1e-12
    )  # 额度足够时 AI 拿满自己想要的 1.0×


class FixedFactor(qp.StandaloneAccount):
    """独立账本，但 ``cap_factor`` 固定返回给定系数（只测缩减逻辑本身）。"""

    def __init__(self, factor: float) -> None:
        super().__init__(1.0)
        self.factor = factor

    def cap_factor(self, leg: qp.AiLeg, plan: qp.CapPlan) -> float:
        return self.factor


def drive(leg: qp.AiLeg, first: int, last: int) -> None:
    for hour in range(first, last + 1):
        t = T0 + hour * HOUR
        leg.on_hour_begin(t, hour)
        leg.on_decided(t, hour)
        leg.on_open_reduce(t, hour)
        leg.on_open_increase(t, hour)
        leg.on_settled(t, hour)
        leg.on_hour_end(t, hour)


CAP_NAMES = ("A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT", "D/USDT:USDT", "E/USDT:USDT")


def cap_orders(factor: float) -> tuple[dict[str, float], dict[str, float], qp.AiLeg]:
    """第 0 小时 A / B / D / E 各做多 1.0×；第 24 小时 A 加仓（sigma 0.15 → 0.10）、B 减仓（→ 0.20）、C 新开、D 反手、E 全平。
    账户换成给出固定缩减系数 ``factor`` 的假账户；返回决策前的持仓名义与决策后各指令的目标名义。"""
    a, b, c, d, e = CAP_NAMES
    dense = hand_dense(48, CAP_NAMES)
    rules = dict(  # 目标波动取 0.15 × √365：sigma_day 0.15 时权重正好 1.0（0.15 × √365 / √365 / 0.15）
        decision_hours=24, signal_mode=bt.RAW, target_vol_ann=0.15 * math.sqrt(365.0), n_eff=1.0, max_single_weight=2.0, max_gross_leverage=20.0,
    )
    index = {symbol: j for j, symbol in enumerate(dense.symbols)}
    day0, day1 = dense.hour_index(T0), dense.hour_index(T0 + 24 * HOUR)
    preds = bt.Predictions(
        hour_idx=np.array([day0] * 4 + [day1] * 5), symbol_idx=np.array([index[s] for s in (a, b, d, e, a, b, c, d, e)]),
        y_hat=np.array([0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, -0.004, 0.0]),
        sigma_day=np.array([0.15, 0.15, 0.15, 0.15, 0.10, 0.20, 0.15, 0.15, 0.15]),
    )
    leg = qp.AiLeg(dense, {T0: list(CAP_NAMES)}, preds, bt.TradingRules(**{**MAPPED, **rules}), AI_COST)
    drive(leg, 0, 23)
    held = {symbol: leg.positions[index[symbol]].qty * 100.0 if index[symbol] in leg.positions else 0.0 for symbol in CAP_NAMES}
    account = FixedFactor(factor)
    account.cash, account.points = leg.account.cash, list(leg.account.points)
    leg.bind_account(account)
    leg.on_hour_begin(T0 + 24 * HOUR, 24)
    leg.on_decided(T0 + 24 * HOUR, 24)
    pending = {symbol: leg.pending[index[symbol]].target_notional for symbol in CAP_NAMES if index[symbol] in leg.pending}
    return held, pending, leg


@pytest.mark.parametrize("factor", [0.4, 0.0])
def test_cap_scaling_rewrites_only_the_open_and_add_parts_of_the_orders(factor: float):
    a, b, c, d, e = CAP_NAMES
    held, pending, leg = cap_orders(factor)
    equity = leg.account.equity()  # 决策时点的权益（价格不变，成交前后相同）
    assert set(pending) == {a, b, c, d, e}
    assert pending[a] == pytest.approx(held[a] + factor * (1.5 * equity - held[a]), rel=1e-12)  # 加仓：只有增量被等比缩减
    assert pending[b] == pytest.approx(0.75 * equity, rel=1e-12) and pending[e] == 0.0  # 减仓 / 全平：一个比特都不动
    assert pending[c] == pytest.approx(factor * 1.0 * equity, rel=1e-12)  # 新开：等比缩减
    assert pending[d] == pytest.approx(-factor * 1.0 * equity, rel=1e-12)  # 反手：旧多头照样全平，只有新空头腿被缩减
    new_gross = (1.5 * equity - held[a]) + 1.0 * equity + 1.0 * equity
    assert leg.cap_touched_now and leg.cap_scaled_now == pytest.approx((1.0 - factor) * new_gross, rel=1e-12)
    assert leg.n_cap_hours == 1 and leg.cap_scaled_total == pytest.approx((1.0 - factor) * new_gross, rel=1e-12)
    kinds = {symbol: leg.pending[leg.index_of[symbol]].kind for symbol in CAP_NAMES}
    assert kinds == {a: bt.RESIZE, b: bt.RESIZE, c: bt.OPEN if factor > 0.0 else bt.EXIT, d: bt.REVERSE if factor > 0.0 else bt.EXIT, e: bt.EXIT}
    t = T0 + 24 * HOUR  # 开盘成交：减仓 / 全平在先、新开 / 加仓 / 反手在后，都按缩减后的目标名义成交
    leg.on_open_reduce(t, 24)
    leg.on_open_increase(t, 24)
    leg.on_settled(t, 24)
    leg.on_hour_end(t, 24)
    assert leg.pending == {}
    notionals = {symbol: leg.positions[leg.index_of[symbol]].qty * 100.0 for symbol in CAP_NAMES}
    for symbol in CAP_NAMES:
        assert notionals[symbol] == pytest.approx(pending[symbol], rel=1e-12, abs=1e-15), symbol
    assert leg.counts["n_fills"] == 9 - int(factor == 0.0) * 2  # 系数为 0 时新开与加仓都缩没了：不产生成交（全平与反手降级成的平仓照常成交）
    assert leg.account.cash == pytest.approx(1.0 - sum(fill[7] for fill in leg.fill_rows), rel=1e-12)  # 独立账本：现金只少了手续费


# ======================================================================================
# 四、AI 腿与独立 AI 线逐项对账（独立账本模式）；面板读取起点早于回放窗口
# ======================================================================================
Z_START = T0 + dt.timedelta(days=90)
Z_END = T0 + dt.timedelta(days=140) - HOUR


def z_panel(seed: int = 11) -> un.DensePanel:
    return un.build_dense(make_synthetic_panel(n_symbols=30, n_hours=24 * 150, start=T0, seed=seed), T0, T0 + dt.timedelta(hours=24 * 150 - 1))


@pytest.fixture(scope="module")
def z_world() -> SimpleNamespace:
    """稠密面板从 T0 铺起，回放窗口 [T0 + 90 天, T0 + 140 天)：账户循环的小时序号从 0 起，与面板下标相差 2,160。"""
    dense = z_panel()
    universe = un.monthly_pools(dense, Z_START, Z_END, un.UniverseParams(min_list_bars=24 * 30, min_adv_usd=1.0, top_n=20))
    rng = np.random.default_rng(3)
    hours = np.arange(dense.hour_index(Z_START) - 4, dense.hour_index(Z_END) + 1, 4)
    rows = [(int(h), j) for h in hours for j in range(dense.n_symbols) if rng.random() < 0.8]
    preds = bt.Predictions(
        hour_idx=np.array([r[0] for r in rows]), symbol_idx=np.array([r[1] for r in rows]), y_hat=rng.normal(0.0, 0.004, len(rows)),
        sigma_day=np.abs(rng.normal(0.04, 0.02, len(rows))) + 0.005,
    )
    return SimpleNamespace(dense=dense, pools=universe.pools, preds=preds, n_hours=int((Z_END - Z_START) / HOUR) + 1)


def drive_leg(leg: qp.AiLeg, start: dt.datetime, n_hours: int) -> tuple[pl.Series, np.ndarray, pl.DataFrame]:
    """按统一账户的方式驱动 AI 腿：小时序号相对回放窗口起点从 0 起编；返回（时刻、权益、独立账本的最小账本）。"""
    stamps, equity, flows, marks = [], [], [], []
    for i in range(n_hours):
        t = start + i * HOUR
        leg.on_hour_begin(t, i)
        leg.on_decided(t, i)
        leg.on_open_reduce(t, i)
        leg.on_open_increase(t, i)
        leg.on_settled(t, i)
        leg.on_hour_end(t, i)
        stamps.append(t)
        equity.append(leg.account.equity())
        flows.append((leg.flow[0], leg.flow[1], leg.flow[2], leg.funding_flow))
        marks.append((leg.unrealized(), leg.gross_notional(), sum(p.qty > 0 for p in leg.positions.values()), sum(p.qty < 0 for p in leg.positions.values())))
    equity = np.asarray(equity)
    ledger = pl.DataFrame({
        "timestamp": stamps, "equity": equity, "usdt_cash": leg.account.cash, "ai_unrealized": [m[0] for m in marks],
        "ai_gross_notional": [m[1] for m in marks], "n_ai_long": [m[2] for m in marks], "n_ai_short": [m[3] for m in marks],
        "ai_realized_pnl": [f[0] for f in flows], "ai_funding_pnl": [f[3] for f in flows], "ai_fees": [f[1] for f in flows],
        "ai_traded_notional": [f[2] for f in flows],
    })
    return pl.Series(stamps), equity, ledger


FILL_KEYS = ("time", "symbol", "kind", "fee_rate", "priced_by")
Z_RULES = {
    "A3-like": dict(signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15),
    "A3 + funding filter": dict(
        signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15, funding_filter_24h_cap=0.0008
    ),
    "cs_zscore + funding filter": dict(
        signal_mode=bt.CS_ZSCORE, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15, funding_filter_24h_cap=0.0008,
        entry_thresh=1.0, exit_thresh=0.25,
    ),
    "raw + mtm": dict(signal_mode=bt.RAW, weight_state_mode=bt.MTM),
    "4H decisions": dict(
        decision_hours=4, signal_mode=bt.CS_DEMEAN, weight_state_mode=bt.MTM, net_exposure_cap=0.20, portfolio_vol_target_ann=0.15
    ),
}


@pytest.mark.parametrize("label", sorted(Z_RULES))
@pytest.mark.slow
def test_the_ai_leg_matches_the_standalone_ai_line_trade_by_trade(z_world, label: str):
    rules = bt.TradingRules(**Z_RULES[label])
    reference = bt.run_backtest(z_world.dense, z_world.pools, z_world.preds, rules, AI_COST, start=Z_START, end=Z_END)
    leg = qp.AiLeg(z_world.dense, z_world.pools, z_world.preds, rules, AI_COST)
    stamps, equity, ledger = drive_leg(leg, Z_START, z_world.n_hours)
    mine = leg.result(start=Z_START, end=Z_END, timestamps=stamps, equity=equity, ledger=ledger)
    assert z_world.dense.hour_index(Z_START) == 24 * 90  # 面板下标与账户的小时序号确实不是一回事
    assert reference.fills.height > 100 and mine.fills.height == reference.fills.height
    mine_fills, reference_fills = mine.fills.sort(["time", "symbol"]), reference.fills.sort(["time", "symbol"])
    assert mine_fills[FILL_KEYS].equals(reference_fills[FILL_KEYS])
    assert float((mine_fills["qty_delta"] - reference_fills["qty_delta"]).abs().max()) < 1e-12
    assert float((mine_fills["notional"] - reference_fills["notional"]).abs().max()) < 1e-9
    assert mine.counts == reference.counts and mine.max_target_leverage == reference.max_target_leverage
    assert mine.max_mtm_leverage == pytest.approx(reference.max_mtm_leverage, rel=1e-12, abs=1e-15)
    assert float(np.abs(mine.equity - reference.equity).max()) < 1e-12  # 逐小时权益：独立账本的现金口径与原账本一致
    for key in reference.pnl:
        assert mine.pnl[key] == pytest.approx(reference.pnl[key], rel=1e-12, abs=1e-15), key
    assert mine.symbols.columns == reference.symbols.columns and mine.symbols.height == reference.symbols.height
    for column in ("price_pnl", "funding_pnl", "fees", "unrealized_end", "net_pnl"):
        assert float((mine.symbols[column] - reference.symbols[column]).abs().max()) < 1e-12, column
    assert mine.identity_error < 1e-12 and (mine.funding_filter is None) == (reference.funding_filter is None)
    if reference.funding_filter is not None:
        assert mine.funding_filter["counts"] == reference.funding_filter["counts"]
        assert mine.funding_filter["events"].equals(reference.funding_filter["events"])
    assert mine.trace.height == reference.trace.height
    assert float(np.nanmax(np.abs(mine.trace["s_vol"].to_numpy() - reference.trace["s_vol"].to_numpy()))) < 1e-12


def test_the_ai_leg_refuses_rules_without_the_phase10_mapping():
    dense = z_panel()
    with pytest.raises(ValueError, match="阶段十映射"):
        qp.AiLeg(dense, {T0: list(dense.symbols[:3])}, hand_predictions(dense, {}), bt.TradingRules(), AI_COST)


# ======================================================================================
# 五、零前视：篡改截断时刻之后的数据，四腿在截断时刻及之前逐元素不变
# ======================================================================================
@pytest.fixture(scope="module")
def quad_base(world) -> qd.tq.TriLevel:
    return world_level(world, world_leg(world))


@pytest.mark.parametrize("cutoff_day, seed", [(25, 0), (70, 1)])
@pytest.mark.slow
def test_future_perturbation_changes_nothing_up_to_the_cutoff(world, quad_base, cutoff_day: int, seed: int):
    cutoff = world.tri.carry.oos_start + dt.timedelta(days=cutoff_day, hours=7)  # 不落在 4H / 8H 决策点或月初上
    perp, _ = tamper(world.markets.perp, cutoff + HOUR, seed, funding=True)  # 从 cutoff 的下一根 K 线起篡改永续与资金费率
    spot, _ = tamper(world.markets.spot, cutoff + HOUR, seed + 100, funding=False)  # 以及现货行情
    metrics = tamper_metrics(world.markets.metrics, cutoff + HOUR, seed + 200)  # 以及 metrics
    tri = world.tri
    inputs = qd.rule_inputs(qd.Markets(perp=perp, spot=spot, metrics=metrics), tri)
    dense = un.build_dense(perp, tri.carry.panel_start, tri.carry.panel_end)
    mine = world_level(world, world_leg(world, dense), inputs).result
    theirs, ledger = quad_base.result, quad_base.result.ledger
    first = int((cutoff + HOUR - tri.carry.oos_start) / HOUR)
    # 1) 四腿账户账本：cutoff 及之前每个小时逐元素不变（误差为 0）
    kept = pl.col("timestamp") <= cutoff
    assert mine.ledger.filter(kept).height == first
    assert_identical(mine.ledger.filter(kept), theirs.ledger.filter(kept))
    # 2) AI 腿：cutoff 之前的成交（整条记录）与状态机的决策轨迹不变
    done = pl.col("time") <= cutoff
    assert mine.ai_result.fills.filter(done).height >= 20
    assert_identical(mine.ai_result.fills.filter(done), theirs.ai_result.fills.filter(done))
    shut = pl.col("hour_idx") <= world.dense.hour_index(cutoff)
    assert mine.ai_result.trace.filter(shut).equals(theirs.ai_result.trace.filter(shut))
    # 3) 三条规则腿的月初截面、已了结的整条记录、在 cutoff 之前闭合的 OI 信号柱不变
    stamp = pl.col("month_start") <= cutoff
    for left, right in ((inputs["carry"].universes, world.inputs["carry"].universes), (inputs["oi"].universes, world.inputs["oi"].universes)):
        assert left.filter(stamp).equals(right.filter(stamp))
    assert inputs["cta"].pools.filter(stamp).equals(world.inputs["cta"].pools.filter(stamp))
    assert inputs["oi"].signals.filter(pl.col("close_time") <= cutoff).equals(world.inputs["oi"].signals.filter(pl.col("close_time") <= cutoff))
    finished = pl.col("exit_time") < cutoff + HOUR
    closed = 0
    for left, right, key in (
        (mine.carry_result.trades, theirs.carry_result.trades, "perp_symbol"), (mine.cta_result.trades, theirs.cta_result.trades, "symbol"),
        (mine.oi_result.trades, theirs.oi_result.trades, "symbol"),
    ):
        closed += right.filter(finished).height
        assert_identical(left.filter(finished).sort([key, "entry_time"]), right.filter(finished).sort([key, "entry_time"]))
    assert closed >= 1
    assert mine.ledger["ai_unrealized"][first - 1] == ledger["ai_unrealized"][first - 1]  # cutoff 时刻 AI 腿的持仓市值不变


# ======================================================================================
# 六、cs_zscore：截面均值 0 / 标准差 1、退化处理、真值表与严格因果
# ======================================================================================
def z_of(values: list[float]) -> list[float]:
    y = np.asarray(values, dtype=float)
    return ((y - y.sum() / y.size) / math.sqrt(((y - y.mean()) ** 2).sum() / (y.size - 1))).tolist()


def test_zscore_scores_centre_and_scale_the_cross_section_and_handle_the_degenerate_cases():
    assert bt.SIGNAL_MODES == (bt.RAW, bt.CS_DEMEAN, bt.CS_ZSCORE) and bt.TradingRules().signal_mode == bt.RAW
    assert (bt.CS_ZSCORE_MIN_MEMBERS, bt.CS_ZSCORE_STD_FLOOR) == (4, 1e-8)
    assert bt.zscore_scores({}) is None and bt.zscore_scores({0: 1.0, 1: 2.0, 2: 3.0}) is None  # |V_t| < 4
    assert bt.zscore_scores({j: 0.01 for j in range(20)}) is None  # 截面全部相同：标准差为 0
    assert bt.zscore_scores({0: 0.0, 1: 1e-8, 2: -1e-8, 3: 0.0}) is None  # 样本标准差 8.2e-9，不超过 1e-8
    assert bt.zscore_scores({0: 0.0, 1: 2e-8, 2: -2e-8, 3: 0.0}) is not None  # 1.6e-8，刚过下限
    scores = {7: 1.0, 2: 2.0, 5: 3.0, 9: 4.0}
    out = bt.zscore_scores(scores)
    expected = [-1.5, -0.5, 0.5, 1.5]
    assert list(out) == [7, 2, 5, 9] and [out[j] for j in (7, 2, 5, 9)] == [pytest.approx(v / math.sqrt(5.0 / 3.0), rel=1e-12) for v in expected]
    assert bt.zscore_scores({2: 2.0, 9: 4.0, 7: 1.0, 5: 3.0}) == out  # 与字典的先后无关
    rng = np.random.default_rng(5)
    for n in (4, 5, 20, 200):  # 任意截面：均值 0、样本标准差 1
        z = np.array(list(bt.zscore_scores({j: v for j, v in enumerate(rng.normal(size=n))}).values()))
        assert abs(z.sum()) < 1e-12 and z.std(ddof=1) == pytest.approx(1.0, rel=1e-12)
    y = {j: v for j, v in enumerate(rng.normal(0.003, 0.004, 12))}
    base = bt.zscore_scores(y)
    assert bt.zscore_scores({j: 3.5 * v - 0.02 for j, v in y.items()}) == pytest.approx(base, rel=1e-9, abs=1e-12)  # 仿射不变
    assert bt.zscore_scores({j: -v for j, v in y.items()}) == pytest.approx({j: -v for j, v in base.items()}, rel=1e-12, abs=1e-15)
    with pytest.raises(ValueError, match="signal_mode"):
        bt.TradingRules(signal_mode="zscore")


def test_decision_scores_standardise_only_the_current_pool_cross_section():
    rules = bt.TradingRules(signal_mode=bt.CS_ZSCORE, entry_thresh=1.0, exit_thresh=0.25)
    assert rules.phase10 and not bt.TradingRules().phase10  # 开关开启即走阶段十映射
    lookup = {(10, 0): (1.0, 0.05), (10, 1): (2.0, 0.05), (10, 2): (3.0, 0.05), (10, 3): (4.0, 0.05), (10, 4): (99.0, 0.05), (11, 0): (-9.0, 0.05)}
    out = bt._decision_scores(lookup, [0, 1, 2, 3], 10, rules)
    assert out == {j: (pytest.approx(z, rel=1e-12), 0.05) for j, z in enumerate(z_of([1.0, 2.0, 3.0, 4.0]))}
    assert bt._decision_scores(lookup, [0, 1, 2], 10, rules) is None  # 币池里只有 3 个成员有预测
    assert bt._decision_scores(lookup, [0, 1, 2, 3], 11, rules) is None  # 时点 11 没有截面
    raw = bt._decision_scores(lookup, [0, 1], 10, bt.TradingRules())
    assert raw == {0: (1.0, 0.05), 1: (2.0, 0.05)}  # 开关关闭：原预测原样进入状态机


CS_NAMES = tuple(f"{s}/USDT:USDT" for s in "ABCDEF")
CS_DAYS: list[dict[str, float] | None] = [  # 每个决策时点（00:00 UTC）的预测截面，单位 1e-2；None 表示不足 4 个成员
    {"A": 2.0, "B": -2.0, "C": 0.6, "D": -0.6, "E": 0.05, "F": -0.05},  # 第 0 天：A z +1.51 开多，B z −1.51 开空，其余在带内不动
    {"A": 0.6, "B": -0.6, "C": -2.0, "D": 2.0, "E": -0.05, "F": 0.05},  # 第 1 天：A / B 在带内维持；C 开空、D 开多
    {"A": -2.0, "B": 2.0, "E": 0.5},  # 第 2 天：只有 3 个成员 → 当期不发信号、持仓维持
    {"A": -0.05, "B": -0.6, "C": -0.05, "D": -2.0, "E": 2.0, "F": 0.6},  # 第 3 天：A / C 的 |z| < 0.25 平仓，D 反手做空，E 开多
    {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0, "F": 1.0},  # 第 4 天：截面退化（标准差 0）→ 不发信号
    {"A": 0.5, "B": -2.0, "C": -0.5, "D": 0.05, "E": 2.0, "F": -0.05},  # 第 5 天：D 平空；B / E 维持，其余在带内
]
CS_RULES = dict(decision_hours=24, signal_mode=bt.CS_ZSCORE, entry_thresh=1.0, exit_thresh=0.25)
CS_EXPECTED = [  # (小时, 合约, 动作, 数量变动符号)
    (0, "A", "open", 1), (0, "B", "open", -1), (24, "C", "open", -1), (24, "D", "open", 1),
    (72, "A", "exit", -1), (72, "C", "exit", 1), (72, "D", "reverse", -1), (72, "E", "open", 1), (120, "D", "exit", 1),
]


def cs_run(days: list[dict[str, float] | None] | None = None, prices: dict[int, float] | None = None, extra: dict | None = None):
    """``cs_zscore`` 的独立 AI 线回放（价格缺省恒定 100）；``extra`` 是币池之外合约的预测。"""
    days = CS_DAYS if days is None else days
    n = 24 * len(days)
    dense = hand_dense(n, (CS_NAMES + ("G/USDT:USDT",)) if extra is not None else CS_NAMES, prices=prices)
    scores = {24 * k: {f"{name}/USDT:USDT": v * 0.01 for name, v in part.items()} for k, part in enumerate(days) if part}
    for hour, value in (extra or {}).items():
        scores.setdefault(hour, {})["G/USDT:USDT"] = value
    preds = hand_predictions(dense, scores)
    return bt.run_backtest(dense, {T0: list(CS_NAMES)}, preds, bt.TradingRules(**CS_RULES), AI_COST, start=T0, end=T0 + (n - 1) * HOUR)


def test_cs_zscore_truth_table_open_hold_exit_reverse_and_degenerate_days():
    result = cs_run()
    fills = [(int((t - T0) / dt.timedelta(hours=1)), s[0], k, int(np.sign(q))) for t, s, k, q in zip(
        result.fills["time"], result.fills["symbol"], result.fills["kind"], result.fills["qty_delta"], strict=True
    )]
    assert fills == CS_EXPECTED
    def zday(day: int, name: str) -> float:  # 第 day 天截面上 name 的 Z-score
        return z_of([CS_DAYS[day][s] for s in "ABCDEF"])["ABCDEF".index(name)]

    assert zday(0, "A") > 1.0 and zday(0, "B") < -1.0 and abs(zday(0, "C")) < 1.0  # |z| > 1 开仓 / 反手；带内的空仓不开
    assert 0.25 < abs(zday(1, "A")) <= 1.0 and 0.25 < abs(zday(1, "B")) <= 1.0  # 0.25 <= |z| <= 1 维持
    assert abs(zday(3, "A")) < 0.25 and abs(zday(3, "C")) < 0.25 and zday(3, "D") < -1.0 and abs(zday(5, "D")) < 0.25  # |z| < 0.25 平仓
    ledger = result.ledger
    assert result.counts["n_decisions"] == 6 and result.counts["n_orders"] == 9 and result.counts["n_fills"] == 9
    assert (row(ledger, 23)["n_long"], row(ledger, 23)["n_short"]) == (1, 1)  # A 多、B 空
    assert (row(ledger, 47)["n_long"], row(ledger, 47)["n_short"]) == (2, 2)  # 加上 D 多、C 空
    assert (row(ledger, 71)["n_long"], row(ledger, 71)["n_short"]) == (2, 2)  # 第 2 天不足 4 个成员：原样维持
    assert (row(ledger, 95)["n_long"], row(ledger, 95)["n_short"]) == (1, 2)  # 第 3 天：A / C 平、D 反手成空、E 开多 → E 多；B / D 空
    assert (row(ledger, 119)["n_long"], row(ledger, 119)["n_short"]) == (1, 2)  # 第 4 天截面退化：原样维持
    assert (row(ledger, 143)["n_long"], row(ledger, 143)["n_short"]) == (1, 1) and result.counts["n_open_end"] == 2  # 第 5 天 D 平空：剩 B 空、E 多
    assert result.identity_error < 1e-12


def test_cs_zscore_is_strictly_causal():
    base = cs_run()
    early = base.fills.filter(pl.col("time") < T0 + 72 * HOUR)
    assert early.height == 4
    # (a) 篡改第 60 小时之后的行情：此前（含第 48 小时的决策与成交）逐笔不变
    later = cs_run(prices={h: 123.0 for h in range(60, 24 * len(CS_DAYS))})
    assert later.fills.filter(pl.col("time") < T0 + 60 * HOUR).equals(base.fills.filter(pl.col("time") < T0 + 60 * HOUR))
    # (b) 改写第 3 天及之后的预测截面：第 3 天之前的成交逐笔不变
    changed = [dict(day) if day else None for day in CS_DAYS]
    for k in (3, 5):
        changed[k] = {s: -v for s, v in changed[k].items()}
    assert cs_run(changed).fills.filter(pl.col("time") < T0 + 72 * HOUR).equals(early)
    # (c) 币池之外合约的预测（哪怕极值）不进入截面：全部成交逐笔不变
    outside = cs_run(extra={24 * k: 1e3 for k in range(len(CS_DAYS))})
    assert outside.fills.equals(base.fills) and outside.counts == base.counts
    # (d) 只改当前时点之外的预测，不改变当前时点的 Z-score（逐键核对 _decision_scores）
    lookup = {(0, j): (v * 0.01, 0.05) for j, v in enumerate((2.0, -2.0, 0.6, -0.6, 0.05, -0.05))}
    lookup.update({(24, j): (99.0, 0.05) for j in range(6)})
    rules = bt.TradingRules(**CS_RULES)
    assert bt._decision_scores(lookup, list(range(6)), 0, rules) == {
        j: (pytest.approx(v, rel=1e-12), 0.05) for j, v in enumerate(z_of([2.0, -2.0, 0.6, -0.6, 0.05, -0.05]))
    }


# ======================================================================================
# 七、架构边界（AST 双向）：联合层单向依赖，五个分支与组合层都不反向导入
# ======================================================================================
JOINT_MODULES = {
    "__init__.py", "compare_p12a.py", "quad_pillar.py", "quad_pipeline.py", "report.py",
    "data_ext_adapter.py", "p12b_pipeline.py", "compare_p12b.py",  # 阶段十二-B（docs/PHASE12B_AMENDMENT_01.md 第 6 节）
    "exchange_filters.py",  # 阶段三十三 Track 1B：币安 U 本位永续逐币过滤器静态规格表（零外网、纯函数）
    "quad_p24.py",  # 阶段二十四 Track 3：组级预测的尾部子窗闸与两个新配置键（docs/PHASE24_REGISTER.md 口径 K13 / K18）
    "compare_p24.py",  # 阶段二十四：横向对比（只读；口径 K23）
    "compare_p25.py",  # 阶段二十五：横向对比与 Track 3 的三段指标 / K_CARRY（只读；docs/PHASE25_REGISTER.md 第 4 节）
    "compare_p26.py",  # 阶段二十六：横向对比、Track 1 的三段指标 / K_CARRY26、K_SLOW / K_STATARB 与容量审计（只读；docs/PHASE26_REGISTER.md 第 4 节）
    "quad_p27.py",  # 阶段二十七 Track 3：统一保证金参考键 carry.account.spot_collateral_ratio 与 K_CARRY_IDLE（docs/PHASE27_REGISTER.md 口径 K27-9 / K27-10）
    "compare_p27.py",  # 阶段二十七：横向对比、周期定律总表、Q_v3 五条晋级门禁与容量审计（只读；docs/PHASE27_REGISTER.md 第 4.2 节 K27-12 / K27-13）
    "compare_p28.py",  # 阶段二十八：Track 4 的条件场与横向对比（只读；docs/PHASE28_REGISTER.md 口径 K28-14 / K28-15 / K28-17）
    "compare_p29.py",  # 阶段二十九：Track 4 的条件场与横向对比、容量审计（只读；docs/PHASE29_REGISTER.md 口径 K29-20 ~ K29-23）
    "compare_p30.py",  # 阶段三十：Track 4 的条件场 Q_v4、四项物理体检表与横向对比、容量审计（只读；docs/PHASE30_REGISTER.md 口径 K30-14 ~ K30-18）
    "compare_p32.py",  # 阶段三十二：Track 1A / 1B / 2 / 3 的四道门槛、条件场 Q_v4 与横向对比（只读；docs/PHASE32_REGISTER.md 口径 K32-8 / K32-11 / K32-12）
    "compare_p33.py",  # 阶段三十三：横向对比与一页决策摘要（只读；docs/PHASE33_REGISTER.md 口径 K33-8 / K33-9）
    "p32fix.py",  # 阶段三十三 修订 01：Phase 32 修订重算（P32-FIX；只读；docs/PHASE33_REGISTER.md 修订 01）
    "compare_p34.py",  # 阶段三十四：横向对比与一页决策摘要（只读；docs/PHASE34_REGISTER.md 口径 K34-7 ~ K34-9；K_PAPER_V2_34 的现场核验在入口 scripts/compare_phase34.py）
}
JOINT_ALLOWED = SHARED | {"src.cta", "src.carry", "src.oi_rev", "src.portfolio", "src.indep_ai", "src.joint", "src.stat_arb"}  # 含包内互相导入；阶段二十六起联合层可单向导入纯规则子包 src.stat_arb
DATA_EXT_ADAPTER = "data_ext_adapter.py"  # 全仓库唯一允许导入 src.data_ext 的非 data_ext 模块：阶段十二-B 的只读适配器，且只对它放行
P24_JOINT_CONFIGS = (  # 阶段二十四 Track 3 的六场必跑联合运行（docs/phase24_matrix.yaml track3_joint_q_v2.mandatory_runs；条件场未触发、不落配置）
    "p24_q_base_a3", "p24_q_bl28_06", "p24_q_regd_06", "p24_q_regd_10", "p24_q_regd_10_net", "p24_q_regd_10_net_mk",
)
P25_JOINT_CONFIGS: tuple[str, ...] = ()  # 阶段二十五 Track 4 的条件联合运行 Q_v3（docs/phase25_matrix.yaml track4_joint_q_v3.conditional_runs；只落触发了的场，全部不触发时为空）
P26_JOINT_CONFIGS: tuple[str, ...] = (  # 阶段二十六 Track 4 的联合运行（docs/phase26_matrix.yaml track4a_5y_full_stress / track4b_joint_q_v3）：两场 5 年窗必跑 +
    # 触发了的 Q_v3（K_CARRY26 过线 → p26_q3_carry；K_SLOW / K_STATARB 不过线 → 没有 p26_q3_slow / p26_q3_full / p26_q3_statarb）+ 胜出候选的两个衍生场
    "p26_q_base_a3_5y", "p26_q_v2_5y", "p26_q3_carry", "p26_q3_best_mk", "p26_q3_best_5y",
)
P27_JOINT_CONFIGS: tuple[str, ...] = (  # 阶段二十七的联合运行（docs/phase27_matrix.yaml track3_idle_carry.mandatory_runs 三场必跑 + track4_dual_horizon_q_v3 触发了的条件场：K_SLOW27 / K_CARRY_IDLE 都不过线 → 只有胜出候选的触价 Maker 核验；5 年窗复用 p27_q3_carry_idle_5y）
    "p27_q3_carry_idle", "p27_q3_carry_idle_5y", "p27_q3_carry_pm75_ro", "p27_q3_best_mk",
)
P28_JOINT_CONFIGS: tuple[str, ...] = (  # 阶段二十八 Track 4 的条件联合运行 Q_v3（docs/phase28_matrix.yaml track4_joint_q_v3.conditional_runs；K_AI28 过线 3 / 19 且都是 Track 1 格 → 只有 MH_best 主替换 + 由它派生的触价 Maker 核验与 5 年窗；MS_best / MS_aux 不存在 → p28_q3_ms_replace / p28_q3_ms_aux 不触发）
    "p28_q3_mh_replace", "p28_q3_best_mk", "p28_q3_best_5y",
)
P29_JOINT_CONFIGS: tuple[str, ...] = (  # 阶段二十九 Track 4B 的条件联合运行 Q_v3（docs/phase29_matrix.yaml track4b_joint_conditional_runs；K_MACRO29 / K_AI29 不过线、K_BARBELL29 过线 → 只有 Barbell_best 的规则腿开关场 + 由它派生的触价 Maker 核验与 5 年窗；p29_q3_macro / p29_q3_r1b3 / p29_q3_full 不触发）
    "p29_q3_barbell", "p29_q3_best_mk", "p29_q3_best_5y",
)
P30_JOINT_CONFIGS: tuple[str, ...] = ()  # 阶段三十 Track 4 的条件联合运行 Q_v4（docs/phase30_matrix.yaml track4_joint_qv4.conditional_runs；只落触发了的场，全部不触发时为空——配置生成后按实际清单登记）
P33_JOINT_CONFIGS: tuple[str, ...] = ("p33_q3_perp_recent", "p33_q3_perp_5y", "p33_q3_vip0_recent", "p33_q3_vip0_5y")  # 阶段三十三 Track 1A：纯永续 3 支柱与 Q_v3 连续双窗
P32_JOINT_CONFIGS: tuple[str, ...] = ()  # 阶段三十二 Track 4 的条件联合运行 Q_v4（docs/phase32_matrix.yaml track4_joint_qv4.conditional_runs；触发条件 K_SELLOFF32 / K_ASYM32 / K_BLEND3_32 至少一轨通过，只落触发了的场，全部不触发时为空「Q_v3 卫冕」——配置生成后按实际清单登记）
P12B_JOINT_CONFIGS = (  # 阶段十二-B 登记在 configs/joint/ 下的配置与登记文件（文件名即运行名 / 用途）
    "p12b_quad_q1_vfix", "p12b_quad_q1_guard", "p12b_quad_q2_guard", "p12b_quad_q1_lag1h", "p12b_quad_q2_lag1h",
    "p12b_sens_q1_fund", "p12b_sens_q1_metrics", "p12b_sens_q1_both", "p12b_sens_q2_fund", "p12b_sens_q2_metrics", "p12b_sens_q2_both",
    "p12b_blind_registry", "p12b_blind_t3", "p12b_blind_q1", "p12b_blind_q1_guard", "p12b_blind_q2_guard",
)
P14_JOINT_CONFIGS = ("p14_t3_guard_dev", "p14_t3_guard_blind_early")  # 阶段十四-G2 的纯规则同风控对照（docs/PHASE14_G2_SPEC.md 2.3）
LOWER = ("cta", "carry", "meta_ai", "oi_rev", "portfolio", "indep_ai")


def test_joint_layer_only_depends_on_the_shared_base_rule_legs_portfolio_and_the_ai_line():
    files = sorted((REPO_ROOT / "src" / "joint").glob("*.py"))
    assert {path.name for path in files} == JOINT_MODULES
    for path in files:
        allowed = JOINT_ALLOWED | {"src.data_ext"} if path.name == DATA_EXT_ADAPTER else JOINT_ALLOWED
        assert src_roots(imported_modules(path)) <= allowed, f"{path.name} 的依赖超出允许范围"
        text = path.read_text(encoding="utf-8")
        assert "meta_ai" not in text and not re.search(r"[A-Za-z]:[\\/][A-Za-z]", text), path.name  # 不碰第四分支，不硬编码绝对路径
    adapter = next(path for path in files if path.name == DATA_EXT_ADAPTER)
    assert "src.data_ext" in src_roots(imported_modules(adapter))  # 例外不是空设：适配器确实读 data_ext


@pytest.mark.slow
def test_no_branch_shared_base_or_portfolio_file_imports_the_joint_layer():
    files = [REPO_ROOT / "src" / "config.py"]
    for name in (*LOWER, "data", "judge"):
        files += sorted((REPO_ROOT / "src" / name).rglob("*.py"))
    assert len(files) > 50
    for path in files:
        assert "src.joint" not in imported_modules(path), path
        assert not any(token in path.read_text(encoding="utf-8") for token in ("src.joint", "src/joint", "reports/joint")), path


@pytest.mark.slow
def test_five_branch_rules_are_untouched_and_the_entry_scripts_touch_only_their_own_layers():
    assert set(FIVE_BRANCH_RULES) == {"cta", "carry", "meta_ai", "oi_rev", "portfolio", "indep_ai"}
    assert all("src.joint" not in allowed for allowed in FIVE_BRANCH_RULES.values())
    for branch, allowed in FIVE_BRANCH_RULES.items():
        for path in sorted((REPO_ROOT / "src" / branch).rglob("*.py")):
            assert src_roots(imported_modules(path)) <= allowed, f"{path} 的依赖超出允许范围"
    scripts = REPO_ROOT / "scripts"
    assert src_roots(imported_modules(scripts / "run_phase12a_quad.py")) <= SHARED | {"src.indep_ai", "src.joint"}
    assert src_roots(imported_modules(scripts / "compare_phase12a.py")) <= SHARED | {"src.joint"}
    assert src_roots(imported_modules(scripts / "run_phase9_indep_ai.py")) <= SHARED | {"src.indep_ai"}  # 独立 AI 线的入口仍然不碰别的层


# ======================================================================================
# 八、配置：T3_ASVOL + A3 的逐键对照；历史日期不进引擎与配置
# ======================================================================================
RED_LINE_DAYS = ("2026-08-19", "2026-08-22", "2024-03-05", "2024-06-16", "2024-09-01")
BUDGET = ("target_vol_ann", "max_gross_leverage", "max_single_weight", "net_exposure_cap")
Q1_NEW = dict(zip(BUDGET, (0.09, 0.60, 0.09, 0.12), strict=True))
A3_VALUES = dict(zip(BUDGET, (0.15, 1.00, 0.15, 0.20), strict=True))
REUSE = ["outputs/p10_ai_r_b2_lgbm", "outputs/p11_ai_rb2_seeds_ext"]


def differences(mine: dict[str, Any], theirs: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """两份扁平化配置里取值不同的键 → ``(原来, 现在)``。"""
    return {key: (theirs.get(key), mine.get(key)) for key in mine.keys() | theirs.keys() if mine.get(key) != theirs.get(key)}


def redirected(config: Path | str, tmp_path: Path) -> dict[str, Any]:
    cfg = read(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    return cfg


@pytest.mark.parametrize("run_id", [Q0, Q1, Q2])
def test_joint_configs_are_t3_asvol_plus_the_a3_ai_leg(run_id: str):
    cfg = read(JOINT_CONFIGS[run_id])
    assert list(cfg) == [*RULE_KEYS, "ai"] and "macro" not in cfg and not re.search(r"[A-Za-z]:[\\/][A-Za-z]", json.dumps(cfg))
    rule_diff = differences(flat({k: v for k, v in cfg.items() if k != "ai"}), flat(read(T3_CONFIG)))
    assert rule_diff == {"run.name": ("p9_ctrl_t3_acct_svol", run_id), "run.reports_dir": ("reports/portfolio", "reports/joint")}
    assert not [key for key in flat(cfg) if "flat" in key.lower()]  # AI 强制空仓窗口只能来自命令行：配置里没有对应的键
    params = qd.load_quad_params(cfg, run_id=run_id)
    tri = tq.load_tri_params({key: cfg[key] for key in RULE_KEYS}, run_id=run_id)
    assert params.tri == replace(tri, reports_dir=params.tri.reports_dir)  # 规则三腿的解析结果与三支柱配置的解析结果相同
    assert params.tri.s_vol_source == "account" and params.tri.oi is not None
    if run_id == Q0:
        assert cfg["ai"] == {"enabled": False} and params.ai is None and params.reuse_preds == () and params.units == (qd.RULE_ONLY,)
        assert not params.enabled and qd.config_line(params).endswith("AI 腿未挂载（ai.enabled: false）")
        return
    assert set(cfg["ai"]) == {"enabled", "reuse_preds", *read(A3_CONFIG)} and cfg["ai"]["enabled"] is True and cfg["ai"]["reuse_preds"] == REUSE
    ai_diff = differences(flat({k: v for k, v in cfg["ai"].items() if k not in ("enabled", "reuse_preds")}), flat(read(A3_CONFIG)))
    assert ai_diff == ({f"trading.{key}": (A3_VALUES[key], Q1_NEW[key]) for key in BUDGET} if run_id == Q1 else {})
    assert params.enabled and params.units == ("g1", "g2", "g3") and [path.name for path in params.reuse_preds] == [Path(p).name for p in REUSE]
    assert params.ai.ensemble_groups == ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))
    rules = params.ai.rules
    assert {key: getattr(rules, key) for key in BUDGET} == (Q1_NEW if run_id == Q1 else A3_VALUES)
    assert (rules.decision_hours, rules.signal_mode, rules.weight_state_mode) == (24, bt.CS_DEMEAN, bt.MTM)
    assert (rules.portfolio_vol_target_ann, rules.funding_filter_24h_cap, rules.entry_thresh, rules.exit_thresh) == (0.15, 0.0008, 0.002, 0.0004)


def test_joint_configs_reject_inconsistent_or_unsupported_setups():
    cfg = read(JOINT_CONFIGS[Q1])
    with pytest.raises(ValueError, match="ai.enabled 为 true 时必须给出"):
        qd.load_quad_params({**cfg, "ai": {k: v for k, v in cfg["ai"].items() if k != "reuse_preds"}}, run_id="x")
    with pytest.raises(ValueError, match="不应给出 ai.reuse_preds"):
        qd.load_quad_params({**cfg, "ai": {"enabled": False, "reuse_preds": REUSE}}, run_id="x")
    with pytest.raises(ValueError, match="必须给出"):
        qd.load_quad_params({**cfg, "ai": {**cfg["ai"], "run": {**cfg["ai"]["run"], "ensemble_groups": None}}}, run_id="x")
    with pytest.raises(ValueError, match="s_vol"):
        qd.load_quad_params({**cfg, "portfolio": {"s_vol_source": "pillar"}}, run_id="x")
    with pytest.raises(ValueError, match="窗口必须相同"):
        qd.load_quad_params({**cfg, "ai": {**cfg["ai"], "data": {**cfg["ai"]["data"], "start": "2022-12-01"}}}, run_id="x")
    with pytest.raises(ValueError, match="样本外起点"):
        qd.load_quad_params({**cfg, "ai": {**cfg["ai"], "folds": {**cfg["ai"]["folds"], "oos_start": "2023-11-01"}}}, run_id="x")
    with pytest.raises(ValueError, match="初始净值"):
        qd.load_quad_params({**cfg, "ai": {**cfg["ai"], "trading": {**cfg["ai"]["trading"], "initial_equity": 2.0}}}, run_id="x")
    with pytest.raises(ValueError, match="不认识的参数"):
        qd.load_quad_params({**cfg, "ai": {**cfg["ai"], "macro": {}}}, run_id="x")
    with pytest.raises(ValueError, match="不认识的参数"):
        qd.load_quad_params({**cfg, "extra": 1}, run_id="x")


@pytest.mark.parametrize("path, zscore", [(N2F_CONFIG, False), (N2ZF_CONFIG, True)])
def test_n2_configs_are_rn2_plus_the_listed_switches(path: str, zscore: bool):
    cfg = read(path)
    diff = differences(flat(cfg), flat(read(RN2_CONFIG)))
    expected = {"run.name", "trading.funding_filter_24h_cap"} | ({"trading.signal_mode", "trading.entry_thresh", "trading.exit_thresh"} if zscore else set())
    assert set(diff) == expected and cfg["run"]["name"] == Path(path).stem and "macro" not in cfg
    params = ai.load_params(cfg, run_id="unit_n2")
    rules = params.rules
    assert (rules.funding_filter_24h_cap, params.seeds, params.ensemble_groups) == (0.0008, (42, 1024, 2026), None)
    assert (rules.signal_mode, rules.entry_thresh, rules.exit_thresh) == ((bt.CS_ZSCORE, 1.0, 0.25) if zscore else (bt.CS_DEMEAN, 0.002, 0.0004))
    assert (rules.decision_hours, rules.weight_state_mode, rules.net_exposure_cap, rules.portfolio_vol_target_ann, rules.max_gross_leverage) == (
        24, bt.MTM, 0.20, 0.15, 1.0,
    )
    line = params.config_line()
    assert ("cs_zscore" in line) is zscore and ("cs_demean" in line) is not zscore


def test_historical_dates_never_enter_an_engine_or_a_config():
    names = {path.stem for path in JOINT_DIR.glob("*.yaml")}
    assert names == {Q0, Q1, Q2, *P12B_JOINT_CONFIGS, *P14_JOINT_CONFIGS, *P24_JOINT_CONFIGS, *P25_JOINT_CONFIGS, *P26_JOINT_CONFIGS, *P27_JOINT_CONFIGS, *P28_JOINT_CONFIGS, *P29_JOINT_CONFIGS, *P30_JOINT_CONFIGS, *P32_JOINT_CONFIGS, *P33_JOINT_CONFIGS}  # configs/joint 下只有已登记的配置：阶段十二-A 三份 + 十二-B 清单 + 十四-G2 的两份 T3_GUARD + 阶段二十四的六场 + 阶段二十五 / 二十七触发了的 Q_v3 场 + 阶段二十六 / 二十七的其余场 + 阶段三十二触发了的 Q_v4 场
    files = sorted((REPO_ROOT / "src" / "joint").glob("*.py")) + sorted(JOINT_DIR.glob("*.yaml"))
    files += [REPO_ROOT / "src" / "indep_ai" / "backtester.py", REPO_ROOT / "src" / "indep_ai" / "report.py"]
    files += [REPO_ROOT / N2F_CONFIG, REPO_ROOT / N2ZF_CONFIG, *(REPO_ROOT / config for config in P12B_BLIND_AI_CONFIGS)]
    files += [REPO_ROOT / "scripts" / name for name in ("run_phase12b_blind.py", "compare_phase12b.py")]
    assert len(files) == len(JOINT_MODULES) + len(names) + 2 + 2 + len(P12B_BLIND_AI_CONFIGS) + 2 and all(path.exists() for path in files)
    for path in files:
        for day in RED_LINE_DAYS:
            assert day not in path.read_text(encoding="utf-8"), (path.name, day)
    script = (REPO_ROOT / "scripts" / "run_phase12a_quad.py").read_text(encoding="utf-8")  # 历史日期只出现在诊断命令行的示例里
    assert "2026-08-19/2026-08-22" in script and "--ai-flat-window" in script


# ======================================================================================
# 九、编排：冒烟只写 outputs/；正式分支的对账；只读压力重放；报告抬头的窗口性质
# ======================================================================================
TRI_DETAILS = (
    "hourly_ledger.csv", "daily_nav.csv", "cta_trades.csv", "cta_stop_history.csv", "carry_trades.csv", "carry_fills.csv",
    "cta_monthly_pools.csv", "carry_monthly_pools.csv", "oi_trades.csv", "oi_vol_scale_history.csv", "oi_monthly_pools.csv",
)
TAGS = ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"]
WINDOW = {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-11-30T23:00:00+00:00"}


@pytest.mark.slow
def test_q0_smoke_writes_outputs_but_never_reports_and_refuses_flat_windows(tmp_path: Path):
    cfg = redirected(JOINT_CONFIGS[Q0], tmp_path)
    window = (dt.datetime(2024, 8, 10, tzinfo=UTC), dt.datetime(2024, 8, 13, tzinfo=UTC))
    with pytest.raises(ValueError, match="--ai-flat-window"):  # 不挂 AI 腿：没有可以强制空仓的腿
        qd.run_phase12a_quad(cfg, smoke=True, save=False, run_id="unit_q0", console=ov.make_quiet_console(), ai_flat_windows=(window,))
    summary = qd.run_phase12a_quad(cfg, smoke=True, run_id="unit_q0", console=ov.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == "unit_q0" and summary["stage"] == qd.STAGE
    assert summary["units"] == [qd.RULE_ONLY] and summary["median_unit"] == qd.RULE_ONLY and summary["ai"] is None and summary["ai_leg"] is None
    assert summary["zero_regression"]["passed"] and summary["zero_regression"]["max_abs_equity_diff"] == 0.0
    assert summary["zero_regression"]["max_abs_metric_diff"] == 0.0 and summary["stress_replays"] is None
    assert summary["account"]["max_balance_sheet_error"] == 0.0 and summary["account"]["max_attribution_error"] < 1e-12
    assert summary["pillars"]["total_pnl"] == pytest.approx(summary["metrics"]["total_return"], abs=1e-12)
    assert summary["pillars"]["ai_pnl"] == 0.0 and summary["pillars"]["correlation"]["rule_negative_share"] is not None
    assert list(summary["aggregate"]["levels"]) == TAGS and list(summary["aggregate"]["account"]) == TAGS
    assert_comparison_keys(summary)
    gate = summary["gate_3"]
    assert list(gate["units"]) == [qd.RULE_ONLY] and gate["passed_every_unit"] == gate["units"][qd.RULE_ONLY]["passed"]
    assert gate["median_sharpe"] == summary["metrics"]["sharpe"] and gate["cost_tag"] == "0.0800%"
    out_dir = tmp_path / "outputs" / "unit_q0"
    names = sorted(path.name for path in out_dir.iterdir())
    assert set(qd.REPORT_FILES) <= set(names) and set(TRI_DETAILS) <= set(names)
    assert not [n for n in names if n.startswith(("ai_", "stress_")) or "_ai_" in n]  # 没有 AI 腿与压力重放的产物
    assert {f"rule_hourly_ledger_{code}.csv" for code in ("cost0.0500", "cost0.1000", "cost0.1500", "maker")} <= set(names)  # 其余四档的账本
    text = (out_dir / "summary.md").read_text(encoding="utf-8")
    for title in ("样本外表现", "费率压力测试", "Gate 3 正式判定", "三支柱收益归因", "账户与保证金", "分年度净值倍数与三支柱贡献", "口径说明"):
        assert title in text, title
    assert "合成行情" in text and "AI 腿未挂载" in text and "Q0 零回归自检：通过" in text and "0.00e+00" in text
    assert "AI 腿诊断" not in text and "双冲击联合压力测试" not in text and "窗口性质" not in text
    assert_tables_well_formed(text)
    assert "nan" not in text.lower()
    snapshot = yaml.safe_load((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["config"]["ai"] == {"enabled": False} and "ai" not in snapshot["resolved"]
    assert snapshot["resolved"]["portfolio"] == {"s_vol_source": "account"}
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["run_id"] == "unit_q0"
    assert not (tmp_path / "reports").exists()  # 冒烟模式不写 reports/


@pytest.mark.slow
def test_q1_smoke_trains_in_process_replays_the_flat_window_and_never_reports(tmp_path: Path):
    cfg = redirected(JOINT_CONFIGS[Q1], tmp_path)
    first = ai.SMOKE_OOS_START + dt.timedelta(days=21)
    summary = qd.run_phase12a_quad(
        cfg, smoke=True, run_id="unit_q1", console=ov.make_quiet_console(), ai_flat_windows=((first, first + dt.timedelta(days=3)),)
    )
    assert summary["smoke"] and summary["units"] == ["g1", "g2", "g3"] and summary["median_unit"] in summary["units"]
    assert summary["zero_regression"] is None and summary["ai"] is not None and summary["stress_replays"] is not None
    assert summary["ai"]["reused_predictions_from"] is None  # 冒烟：在合成面板上现场训练
    assert summary["ai"]["ensemble_groups"] == [[42, 1042, 2042], [1024, 2024, 3024], [2026, 3026, 4026]]
    assert summary["ai"]["budget"] == {**Q1_NEW, "portfolio_vol_target_ann": 0.15}
    assert_comparison_keys(summary)
    assert summary["account"]["max_balance_sheet_error"] == 0.0 and summary["account"]["max_attribution_error"] < 1e-12
    for unit in summary["units"]:
        block = summary["groups"][unit]["levels"]["0.0800%"]
        assert block["ai_leg"]["counts"]["n_fills"] > 0 and block["n_trades"]["ai"] == block["ai_leg"]["counts"]["n_fills"]
        assert block["pillars"]["ai_pnl"] == pytest.approx(block["ai_leg"]["pnl"]["net"], abs=1e-9)
        assert len(block["daily"]["returns"]) == len(block["daily"]["dates"]) == summary["metrics"]["n_days"]
        assert block["account"]["max_balance_sheet_error"] == 0.0
    stress = summary["stress_replays"]
    assert stress["cost_tag"] == "0.0800%" and set(stress["scenarios"]) == {"ai_flat", "oi_top2", "both"} and len(stress["ai_flat_windows"]) == 1
    assert stress["scenarios"]["ai_flat"] is not None and list(stress["scenarios"]["ai_flat"]["units"]) == summary["units"]
    out = tmp_path / "outputs" / "unit_q1"
    last = first + dt.timedelta(days=4)  # 窗口 [first, last)：含止日全天，共 96 小时
    for unit, block in stress["scenarios"]["ai_flat"]["units"].items():  # 窗口内没有任何开仓 / 反手 / 调仓成交；缺线顺延的平仓小时数另报
        assert block["n_ai_opened_inside"] == 0 and 0 <= block["n_ai_hours_holding_inside"] < 96, unit
        ledger = pl.read_csv(out / f"stress_ai_flat_{unit}_hourly_ledger.csv", schema_overrides={"timestamp": pl.Datetime("ms", "UTC")})
        inside = ledger.filter((pl.col("timestamp") >= first) & (pl.col("timestamp") < last))
        assert inside.height == 96 and inside["ai_gross_notional"][-1] == 0.0  # 窗口结束时 AI 腿已经空仓
        assert int((inside["ai_gross_notional"] > 0.0).sum()) == block["n_ai_hours_holding_inside"]
    assert (stress["scenarios"]["oi_top2"] is None) == (not stress["oi_windows"])  # 冒烟窗口里 OI 事件不足 2 个时如实记 None
    names = {path.name for path in out.iterdir()}
    for unit in summary["units"]:
        for tag in TAGS:
            code = "maker" if tag == "maker" else "cost" + tag.rstrip("%")
            assert f"{unit}_ai_fills_{code}.csv" in names
        assert {f"stress_ai_flat_{unit}_{part}" for part in ("hourly_ledger.csv", "ai_fills.csv", "oi_trades.csv")} <= names
    assert "ai_monthly_pools.csv" in names
    text = (out / "summary.md").read_text(encoding="utf-8")
    for title in ("四支柱收益归因", "四支柱日收益相关系数矩阵", "AI 腿诊断", "双冲击联合压力测试", "口径说明"):
        assert title in text, title
    assert "合成行情" in text and "窗口性质" not in text and "判定没有实际意义" in text
    assert_tables_well_formed(text)
    assert "nan" not in text.lower()
    last = first + dt.timedelta(days=3)  # 汇总登记展开后的半开区间 [起, 止 + 1 天)；报告里写回命令行给的 起日 ~ 止日（含止日全天）
    assert stress["ai_flat_windows"] == [[first.isoformat(), (last + dt.timedelta(days=1)).isoformat()]]
    assert f"AI 强制空仓窗口（含止日全天）来自诊断命令行：{first.date().isoformat()} ~ {last.date().isoformat()}" in text
    assert jr._last_day((last + dt.timedelta(days=1)).isoformat()) == last.date().isoformat()
    assert cq._flat_windows(stress["ai_flat_windows"]) == f"{first.date().isoformat()} ~ {last.date().isoformat()}"
    snapshot = yaml.safe_load((tmp_path / "outputs" / "unit_q1" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["config"]["ai"]["enabled"] is True and snapshot["resolved"]["ai"]["trading"]["target_vol_ann"] == 0.09
    assert snapshot["resolved"]["ai"]["run"]["ensemble_groups"] == summary["ai"]["ensemble_groups"]
    assert not (tmp_path / "reports").exists()


@pytest.mark.slow
def test_quad_cli_smoke_test(capsys):
    assert quad_cli(["--config", str(JOINT_CONFIGS[Q0]), "--smoke-test", "--no-save", "--run-id", "unit_cli"]) == 0
    out = capsys.readouterr().out
    assert "冒烟模式" in out and "Q0 零回归自检通过" in out and "口径说明" in out


def land_t3(root: Path, committed: dict[str, Any], hourly: pl.DataFrame | None = None, daily: pl.DataFrame | None = None) -> None:
    """伪造已入库的 T3_ASVOL 汇总与本地留存明细。"""
    reports = root / "reports" / "portfolio" / qd.T3_ASVOL.run_id
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "summary.json").write_text(json.dumps(committed), encoding="utf-8")
    out = root / "outputs" / qd.T3_ASVOL.run_id
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("hourly_ledger.csv", hourly), ("daily_nav.csv", daily)):
        if frame is not None:
            frame.write_csv(out / name)


@pytest.mark.slow
def test_formal_zero_regression_compares_the_committed_summary_and_the_local_details(world, tmp_path: Path):
    levels, maker = qd.replay_tiers(world.inputs, world.params, None, qd.RULE_ONLY)
    committed = {"stress": [{"tag": "stress", "cost_one_way": level.cost_perp_one_way, **{k: level.metrics.get(k) for k in a0.METRIC_KEYS}} for _, level in sorted(levels.items())]}
    committed["maker_stress"] = {"tag": "maker", **{k: maker.metrics.get(k) for k in a0.METRIC_KEYS}}
    base = levels[FEE].result
    hourly = pl.DataFrame({"timestamp": base.timestamps, "equity": base.equity})
    nav = pl.DataFrame({"date": cm.daily_equity(base.timestamps, base.equity)[0]})
    for cost, level in sorted(levels.items()):
        nav = nav.with_columns(pl.Series(f"portfolio_{cost:.4f}", cm.daily_equity(level.result.timestamps, level.result.equity)[1]))
    nav = nav.with_columns(pl.Series("portfolio_maker", cm.daily_equity(maker.result.timestamps, maker.result.equity)[1]))
    with pytest.raises(RuntimeError, match="需要已入库的 T3_ASVOL"):  # 没有已入库汇总：直接报错
        qd.zero_regression(world.params, world.inputs, levels, maker, smoke=False, root=tmp_path)
    land_t3(tmp_path, committed)
    thin = qd.zero_regression(world.params, world.inputs, levels, maker, smoke=False, root=tmp_path)  # 只有入库汇总：与汇总逐档比较
    assert thin["passed"] and thin["mode"] == "formal" and thin["committed_metrics_matched"] and thin["max_abs_metric_diff"] == 0.0
    assert thin["local"] == {"hourly_ledger": None, "daily_nav": None} and set(thin["metric_diff"]) == set(TAGS)
    land_t3(tmp_path, committed, hourly, nav)
    full = qd.zero_regression(world.params, world.inputs, levels, maker, smoke=False, root=tmp_path)
    assert full["passed"] and full["local"]["hourly_ledger"]["matched"] and full["local"]["hourly_ledger"]["max_abs_equity_diff"] == 0.0
    assert full["local"]["daily_nav"]["matched"] and set(full["local"]["daily_nav"]["levels"]) == set(TAGS)
    assert all(cell["matched"] and cell["max_abs_diff"] == 0.0 for cell in full["local"]["daily_nav"]["levels"].values())
    wrong = json.loads(json.dumps(committed))
    wrong["stress"][1]["sharpe"] += 1e-6  # 入库汇总对不上：哪怕只有 1e-6
    land_t3(tmp_path, wrong, hourly, nav)
    with pytest.raises(RuntimeError, match="Q0 零回归自检未通过"):
        qd.zero_regression(world.params, world.inputs, levels, maker, smoke=False, root=tmp_path)
    land_t3(tmp_path, committed, hourly, nav.with_columns(pl.col("portfolio_0.0008") + 1e-12))  # 本地逐日权益差一点
    with pytest.raises(RuntimeError, match="Q0 零回归自检未通过"):
        qd.zero_regression(world.params, world.inputs, levels, maker, smoke=False, root=tmp_path)
    land_t3(tmp_path, committed, hourly.head(10), nav)  # 本地逐小时账本行数不同
    with pytest.raises(RuntimeError, match="Q0 零回归自检未通过"):
        qd.zero_regression(world.params, world.inputs, levels, maker, smoke=False, root=tmp_path)


@pytest.mark.slow
def test_oi_event_windows_come_from_the_published_audit_or_an_in_process_grouping(world, tmp_path: Path):
    rule_only = world_level(world, None)
    windows, source = qd.oi_top2_windows(REPO_ROOT, smoke=True, rule_only=rule_only)
    assert source == {"source": "in_process_smoke"} and windows == a11.top_windows(rule_only.result.oi_result.trades)[2] and len(windows) == 2
    events = [["2025-02-03T04:00:00+00:00", "2025-02-03T05:00:00+00:00"], ["2024-07-05T08:00:00+00:00", "2024-07-05T08:00:00+00:00"]]
    folder = tmp_path / "reports" / "portfolio" / a11.AUDIT_FOLDER
    folder.mkdir(parents=True)
    payload = {"replays": {"own": [{"k": 1, "masked_events": events[:1]}, {"k": 2, "masked_events": events, "n_signals_blocked": 1158}]}}
    (folder / f"{a11.AUDIT_NAME}.json").write_text(json.dumps(payload), encoding="utf-8")
    windows, source = qd.oi_top2_windows(tmp_path, smoke=False, rule_only=None)
    assert [[a.isoformat(), b.isoformat()] for a, b in windows] == events
    assert source == {"source": f"reports/portfolio/{a11.AUDIT_FOLDER}/{a11.AUDIT_NAME}.json", "published_n_signals_blocked": 1158}
    with pytest.raises(RuntimeError, match="缺少阶段十一"):
        qd.oi_top2_windows(tmp_path / "empty", smoke=False, rule_only=None)
    with pytest.raises(ValueError, match="冒烟模式需要"):
        qd.oi_top2_windows(REPO_ROOT, smoke=True, rule_only=None)


@pytest.mark.slow
def test_stress_replays_mask_the_top_oi_events_and_the_ai_flat_window(world):
    params = qd.load_quad_params(read(JOINT_CONFIGS[Q1]), run_id="unit_q1")
    ai_in = qd.AiInputs(dense=world.dense, pools=world.pools, predictions={"g1": world.preds}, groups=[], provenance=None, info={}, params=params.ai)
    windows = a11.top_windows(world_level(world, None).result.oi_result.trades)[2]
    start = world.tri.carry.oos_start + dt.timedelta(days=30)
    flat = qd.flat_hours(world.dense, ((start, start + dt.timedelta(days=3)),))
    stress = qd.stress_replays(world.inputs, params, ai_in, "g1", oi_windows=windows, flat=flat)
    assert set(stress["scenarios"]) == {"ai_flat", "oi_top2", "both"} and all(block is not None for block in stress["scenarios"].values())
    top, flat_only, both = (stress["scenarios"][name] for name in ("oi_top2", "ai_flat", "both"))
    assert top["n_signals_blocked"] > 0 and top["n_ai_opened_inside"] == 0
    assert a0.entries_in_windows(top["level"].result.oi_result.trades["entry_time"], windows) == 0  # 被屏蔽时段内没有任何 OI_Rev 开仓
    assert flat_only["n_signals_blocked"] == 0 and flat_only["n_ai_opened_inside"] == 0 and both["n_signals_blocked"] == top["n_signals_blocked"]
    for block in (flat_only, both):  # 窗口内没有任何开仓成交；窗口结束时 AI 腿已经空仓（缺线顺延的平仓小时逐小时对得上）
        ledger = block["level"].result.ledger
        inside = ledger.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") < start + dt.timedelta(days=4)))
        assert block["n_ai_opened_inside"] == 0 and inside.height == 96 and inside["ai_gross_notional"][-1] == 0.0
        assert int((inside["ai_gross_notional"] > 0.0).sum()) == block["n_ai_hours_holding_inside"]
    assert a0.entries_in_windows(both["level"].result.oi_result.trades["entry_time"], windows) == 0
    assert top["level"].result.ai_result is not None and flat_only["level"].result.ai_result is not None
    assert set(top) == set(both) == {"label", "n_signals_blocked", "n_ai_opened_inside", "n_ai_hours_holding_inside", "metrics", "pillars", "level"}
    nothing = qd.stress_replays(world.inputs, params, ai_in, "g1", oi_windows=(), flat=())
    assert nothing["scenarios"] == {"ai_flat": None, "oi_top2": None, "both": None}


def test_research_window_note_recognises_phase_12a_run_ids():
    note = jr.research_window_note({"run_id": Q1, "window": WINDOW})
    assert note == jr.RESEARCH_WINDOW_NOTE == pp.RESEARCH_WINDOW_NOTE == ai_report.research_window_note({"run_id": "p12a_ai_n2_fund", "window": WINDOW})
    assert note.startswith("历史研究对照窗（P0-05") and "研究对照" in note
    assert jr.research_window_note({"run_id": Q1, "window": WINDOW, "smoke": True}) is None  # 冒烟不标
    assert jr.research_window_note({"run_id": "p7_port_t3", "window": WINDOW}) is None  # 阶段八之前不标
    assert jr.research_window_note({"run_id": "p8_p0_audit", "window": WINDOW}) is not None
    after = {"oos_start": "2026-12-01T00:00:00+00:00", "oos_end": "2027-06-30T23:00:00+00:00"}
    assert jr.research_window_note({"run_id": Q2, "window": after}) is None  # 完全落在对照窗之后
    assert jr.WINDOW_LABEL == "历史研究对照窗（2023-12-01 ~ 2026-11-30 UTC）" and len(jr.CONVENTIONS) == 6  # 抬头标注与口径说明都是常量


def test_zero_regression_reports_the_hourly_deviation_wherever_it_was_measured(tmp_path: Path):
    """报告排版用合成输入（第三轮独立验收 §4）：冒烟运行的管线汇总 + 正式形状的零回归块——逐小时偏差取自本地账本那一段；本地明细不存在时
    如实记为未核对，只剩入库指标的偏差。入库 Q0 汇总里那一块本身是正式且逐小时一致的，另见历史档用例
    ``test_landed_q0_zero_regression_block_is_formal_and_matched_hour_by_hour``（入库汇总登记到 2026-11-30，这里不读）。"""
    cfg = redirected(JOINT_CONFIGS[Q0], tmp_path)
    summary = qd.run_phase12a_quad(cfg, smoke=True, save=False, run_id=Q0, console=ov.make_quiet_console())
    summary["zero_regression"] = {  # 结构同管线正式运行的零回归块（qd.zero_regression(smoke=False) 且本地明细齐全）
        "reference": f"T3_ASVOL（{qd.T3_ASVOL.run_id}）", "mode": "formal", "max_abs_metric_diff": 0.0, "committed_metrics_matched": True,
        "metric_diff": {tag: {"sharpe": 0.0} for tag in TAGS},
        "local": {
            "hourly_ledger": {"max_abs_equity_diff": 0.0, "matched": True},
            "daily_nav": {"file": "daily_nav.csv", "levels": {tag: {"max_abs_diff": 0.0, "matched": True} for tag in TAGS}, "matched": True},
        },
        "passed": True,
    }
    zero = summary["zero_regression"]
    assert zero["passed"] and zero["mode"] == "formal" and "max_abs_equity_diff" not in zero  # 正式运行：逐小时偏差记在本地账本那一段
    params = qd.load_quad_params(cfg, run_id=Q0)
    row = [line for line in jr.summary_markdown(summary, params).splitlines() if "零回归自检 · 逐小时权益最大偏差" in line]
    assert row == ["| Q0 零回归自检 · 逐小时权益最大偏差 | 0.00e+00 |"]  # 抬头写着 0.00e+00，表里不能留一个 -
    assert "逐小时一致（最大偏差 0.00e+00；" in jr.summary_markdown(summary, params)
    without = copy.deepcopy(summary)
    without["zero_regression"]["local"] = {"hourly_ledger": None, "daily_nav": None}  # 本地明细不存在：如实记为未核对
    text = jr.summary_markdown(without, params)
    assert "| Q0 零回归自检 · 逐小时权益最大偏差 | - |" in text.splitlines()
    assert "| Q0 零回归自检 · 本地 hourly_ledger.csv / daily_nav.csv | hourly_ledger：未核对 / daily_nav：未核对 |" in text.splitlines()
    assert "逐小时一致（最大偏差 0.00e+00；" in text  # 只剩入库指标的偏差


@needs_dev_window_reports(f"reports/joint/{Q0}")
def test_landed_q0_zero_regression_block_is_formal_and_matched_hour_by_hour():
    """历史档 · 真实归档复现（适用范围：只在入库 Q0 的配置快照登记的数据右端不晚于 2026-05-31 的检出上运行；本机登记到 2026-11-30，
    按 ``needs_dev_window_reports`` 的元数据核验 skip、不读取）：入库 Q0 汇总里的零回归块是正式运行、与本地账本逐小时一致、偏差 0.00e+00。"""
    zero = landed(QUAD_REPORT["Q0"])["zero_regression"]
    assert zero["passed"] and zero["mode"] == "formal" and "max_abs_equity_diff" not in zero
    assert zero["local"]["hourly_ledger"]["max_abs_equity_diff"] == 0.0 and zero["local"]["hourly_ledger"]["matched"]


# ======================================================================================
# 十一、横向对比：只读入库汇总；先在伪造的入库树上跑通全部小节，再核对登记与交叉核对
# ======================================================================================
LANDED = REPO_ROOT / "reports"
QUAD_REPORT = {code: f"joint/{run_id}/summary.json" for code, run_id in cq.QUAD_RUNS}
AI_REPORT = {code: f"indep_ai/{run_id}/summary.json" for code, run_id in cq.AI_RUNS}
T3_SUMMARY = f"portfolio/{qd.T3_ASVOL.run_id}/summary.json"
FAKE_COSTS = {"0.0500%": 0.0005, "0.0800%": 0.0008, "0.1000%": 0.001, "0.1500%": 0.0015, "maker": 0.0003}
FAKE_DRAG = {"0.0500%": 0.00005, "0.0800%": 0.0, "0.1000%": -0.00004, "0.1500%": -0.00012, "maker": 0.00003}  # 各档相对基准档的每日净收益差
FAKE_AI_SCALE = {"Q1": 0.5, "Q2": 2.0}  # 伪造的 AI 腿日收益 = A3 各集成组日收益 × 这个倍数（只为把两条判定路径都走到）
RULE_LEGS, GROUPS, BASE = ("cta", "carry", "oi"), ("g1", "g2", "g3"), "0.0800%"
SECTION_TITLES = (
    "一、统一账户四支柱 vs T3_ASVOL", "二、5 档成本下的净夏普", "三、Gate 3 正式判定", "四、配对区块重采样：Q1 − T3_ASVOL",
    "五、Q1 的双冲击联合压力重放", "五之二、Q2 的双冲击联合压力重放", "六、四腿损益拆解", "六之二、账户内 AI 腿 vs 单独跑 A3",
    "七、账户与保证金", "八、逐年净值倍数", "八之二、Q1 / Q2 各腿对区间净值的贡献", "九、TCN 零重训复活", "九之二、TCN 复活的三个看点",
    "十、7 项 AI 有效基线", "十一、TCN 配对区块重采样", "十二、只读附录 · 表 1", "十二之二、只读附录 · 表 2", "十三、日收益相关系数矩阵",
    "十三之二、全部重复两两组合的相关系数区间", "十四、口径说明",
)


def landed(rel: str) -> dict[str, Any]:
    """仓库里已入库的汇总（随代码提交，任何克隆里都有）。"""
    return json.loads((LANDED / rel).read_text(encoding="utf-8"))


def stats_of(values: Any) -> dict[str, Any]:
    numbers = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {"median": float(np.median(numbers)), "min": min(numbers), "max": max(numbers)}


def daily_block(days: list[dt.date], returns: np.ndarray) -> dict[str, Any]:
    """由日收益铺出净值并用生产同一组函数算绩效，再取回入库用的日收益——保证入库日收益复现入库净夏普。"""
    nav = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    metrics = cm.performance(np.array(days), nav, initial_equity=1.0, hourly_equity=nav, btc_ret=None)
    return {"nav": nav, "metrics": metrics, "returns": cm.daily_returns(nav, initial_equity=1.0)}


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def fake_landed(root: Path) -> dict[str, Any]:
    """伪造一棵「阶段十二-A 全部实验已入库」的树，全部数字自洽：

    * ``T3_ASVOL``：入库汇总取自仓库，日净值换成一条合成序列（与 ``A3`` 同一窗口），指标、逐年表随之重算；本地逐日净值照此落盘；
    * ``Q0`` = ``T3_ASVOL``；``Q1`` / ``Q2`` = ``T3_ASVOL`` 各档日收益 + ``A3`` 各集成组基准档日收益 × 倍数，三个压力场景另造；
    * ``R_N2`` / ``A3``：入库汇总原样拷贝；``N2_F`` = ``R_N2`` + 资金费过滤的登记；``N2_ZF`` = ``N2_F`` + ``cs_zscore`` + 基准档日收益 × 1.25。
    """
    t3, a3, rn2 = landed(T3_SUMMARY), landed(AI_REPORT["A3"]), landed(AI_REPORT["R_N2"])
    dates = [str(day) for day in a3["runs"][GROUPS[0]]["levels"][BASE]["daily_dates"]]
    days = [dt.date.fromisoformat(day) for day in dates]
    raw = np.random.default_rng(7).normal(0.0, 1.0, len(dates))
    noise = (raw - raw.mean()) / raw.std() * 0.0045 + 0.0003  # 标准化：规则账本的净夏普由构造确定（≈ 1.27，过不了 Gate 3）
    tiers = {tag: daily_block(days, noise - FAKE_DRAG[tag]) for tag in TAGS}
    rule = {leg: {key: value for key, value in t3["pillars"].items() if key.startswith(f"{leg}_")} for leg in RULE_LEGS}
    old_total = sum(part[f"{leg}_pnl"] for leg, part in rule.items())

    def pillars(metrics: dict[str, Any], ai_pnl: float) -> dict[str, Any]:
        factor = (metrics["total_return"] - ai_pnl) / old_total
        out = {key: value * factor for part in rule.values() for key, value in part.items()}
        out.update(
            total_pnl=metrics["total_return"], ai_pnl=ai_pnl, ai_sum_realized_pnl=ai_pnl, ai_sum_funding_pnl=0.0, ai_sum_fees=0.0,
            ai_unrealized_end=0.0, attribution_error=0.0,
        )
        return out

    factor = tiers[BASE]["metrics"]["total_return"] / old_total
    t3.update(
        metrics=tiers[BASE]["metrics"], stress=[{"tag": "stress", "cost_one_way": FAKE_COSTS[tag], **tiers[tag]["metrics"]} for tag in TAGS[:4]],
        maker_stress={"tag": "maker", "cost_one_way": FAKE_COSTS["maker"], **tiers["maker"]["metrics"]},
        pillars={key: value * factor for part in rule.values() for key, value in part.items()} | {"total_pnl": tiers[BASE]["metrics"]["total_return"]},
    )
    for period in t3["yearly"]:
        mask = np.array([period["start_date"] <= day <= period["end_date"] for day in dates])
        period["nav"] = float(np.prod(1.0 + tiers[BASE]["returns"][mask]))
        period.update({f"{leg}_contribution": period[f"{leg}_contribution"] * factor for leg in RULE_LEGS})
    sharpe, mdd = t3["metrics"]["sharpe"], t3["metrics"]["max_drawdown"]
    t3["acceptance"] = {"sharpe_ge_1.5": sharpe >= 1.5, "max_drawdown_within_20pct": mdd >= -0.2, "passed": sharpe >= 1.5 and mdd >= -0.2}
    t3["gates"] = {"gate_3": t3["acceptance"]["passed"]}
    dump_json(root / "reports" / T3_SUMMARY, t3)
    columns = {f"portfolio_{FAKE_COSTS[tag]:.4f}" if tag != "maker" else "portfolio_maker": tiers[tag]["nav"] for tag in TAGS}
    (root / "outputs" / qd.T3_ASVOL.run_id).mkdir(parents=True)
    pl.DataFrame({"date": dates, **columns}).write_csv(root / "outputs" / qd.T3_ASVOL.run_id / "daily_nav.csv")
    account = {
        **t3["account"], "max_perp_gross_over_futures_equity": 1.3, "hours_perp_gross_above_cap": 0, "max_ai_gross_leverage": 0.0,
        "avg_ai_gross_leverage": 0.0, "n_cap_decisions": 0, "cap_scaled_notional": 0.0,
    }

    def gate_of(levels: dict[str, dict[str, Any]]) -> dict[str, Any]:
        sharpes = [item["metrics"]["sharpe"] for item in levels.values()]
        mdds = [item["metrics"]["max_drawdown"] for item in levels.values()]
        units = {
            unit: {"sharpe": s, "max_drawdown": m, "passed": s >= 1.5 and m >= -0.2}
            for (unit, _), s, m in zip(levels.items(), sharpes, mdds, strict=True)
        }
        med_sharpe, med_mdd = float(np.median(sharpes)), float(np.median(mdds))
        picked = min(units, key=lambda unit: abs(units[unit]["sharpe"] - med_sharpe))
        return {
            "sharpe_floor": 1.5, "max_drawdown_floor": -0.2, "cost_tag": BASE, "median_unit": picked, "median_sharpe": med_sharpe,
            "median_max_drawdown": med_mdd, "median_sharpe_range": [min(sharpes), max(sharpes)],
            "median_max_drawdown_range": [min(mdds), max(mdds)], "passed": med_sharpe >= 1.5 and med_mdd >= -0.2, "units": units,
            "passed_every_unit": all(item["passed"] for item in units.values()),
        }

    def yearly_of(returns: np.ndarray, ai_part: np.ndarray) -> list[dict[str, Any]]:
        rows = []
        for period in t3["yearly"]:
            mask = np.array([period["start_date"] <= day <= period["end_date"] for day in dates])
            ai, nav = float(np.sum(ai_part[mask])), float(np.prod(1.0 + returns[mask]))
            weights = np.array([abs(period[f"{leg}_contribution"]) for leg in RULE_LEGS])
            rows.append({
                **{key: period[key] for key in ("period", "year", "n_days", "start_date", "end_date")}, "nav": nav, "ai_contribution": ai,
                **{f"{leg}_contribution": float((nav - 1.0 - ai) * weights[j] / weights.sum()) for j, leg in enumerate(RULE_LEGS)},
            })
        return rows

    def quad_summary(
        run_id: str, levels: dict[str, dict[str, dict[str, Any]]], parts: dict[str, np.ndarray] | None, scale: float
    ) -> dict[str, Any]:
        """``levels[单元][档]`` 是各单元各档的 ``daily_block``；``parts[单元]`` 是 AI 腿在基准档的日收益（None = 不挂 AI 腿）。"""
        units, picked_levels = list(levels), {unit: levels[unit][BASE] for unit in levels}
        medians = {unit: item["metrics"]["sharpe"] for unit, item in picked_levels.items()}
        picked = min(units, key=lambda unit: abs(medians[unit] - float(np.median(list(medians.values())))))
        budget = dict(zip(BUDGET, (0.15, 1.00, 0.15, 0.20), strict=True))
        groups = {
            unit: {"levels": {
                tag: {
                    "metrics": item["metrics"], "pillars": pillars(item["metrics"], float(np.sum(parts[unit])) if parts and tag == BASE else 0.0),
                    "account": {**account, "max_ai_gross_leverage": 0.5, "avg_ai_gross_leverage": 0.3} if parts else account,
                    "daily": {"dates": dates, "returns": item["returns"].tolist()},
                } for tag, item in levels[unit].items()
            }}
            for unit in units
        }
        return {
            "run_id": run_id, "stage": qd.STAGE, "smoke": False, "units": units, "median_unit": picked, "window": t3["window"],
            "cost": {"fee_perp_one_way": FAKE_COSTS[BASE]}, "config_line": f"--config configs/joint/{run_id}.yaml",
            "metrics": picked_levels[picked]["metrics"], "pillars": groups[picked]["levels"][BASE]["pillars"],
            "account": groups[picked]["levels"][BASE]["account"], "risks": None, "ai_leg": None, "zero_regression": None,
            "stress_replays": None, "gate_3": gate_of(picked_levels), "elapsed_sec": 1.0,
            "yearly": yearly_of(picked_levels[picked]["returns"], parts[picked] if parts else np.zeros(len(dates))),
            "ai": None if parts is None else {
                "enabled": True, "model": a3["model"],
                "budget": {**(budget if scale >= 1.0 else {key: value * 0.6 for key, value in budget.items()}), "portfolio_vol_target_ann": 0.15},
                "trading": {"signal_mode": "cs_demean", "funding_filter_24h_cap": 0.0008},
                "groups": [{key: group[key] for key in ("id", "seeds")} for group in a3["ensemble"]["groups"]],
                "reused_predictions_from": {"run_id": "p10_ai_r_b2_lgbm + p11_ai_rb2_seeds_ext"},
            },
            "aggregate": {
                "units": units, "median_unit": picked,
                "levels": {tag: {key: stats_of(levels[unit][tag]["metrics"][key] for unit in units) for key in AGG_KEYS} for tag in TAGS},
                "pillars": {tag: {key: stats_of(groups[unit]["levels"][tag]["pillars"][key] for unit in units) for key in LEG_PNL} for tag in TAGS},
                "account": {tag: {key: stats_of(groups[unit]["levels"][tag]["account"][key] for unit in units) for key in account} for tag in TAGS},
            },
            "groups": groups,
        }

    q0 = quad_summary(Q0, {"rule": tiers}, None, 1.0)
    q0["zero_regression"] = {
        "reference": f"T3_ASVOL（{qd.T3_ASVOL.run_id}）", "mode": "formal", "max_abs_metric_diff": 0.0, "committed_metrics_matched": True,
        "local": {
            "hourly_ledger": {"file": "hourly_ledger.csv", "n_rows": 26304, "max_abs_equity_diff": 0.0, "matched": True},
            "daily_nav": {"file": "daily_nav.csv", "levels": {tag: {"max_abs_diff": 0.0, "matched": True} for tag in TAGS}, "matched": True},
        },
        "passed": True,
    }
    dumps = {"Q0": q0}
    ai_returns = {group: np.asarray(a3["runs"][group]["levels"][BASE]["daily_returns"], dtype=float) for group in GROUPS}
    windows, source = qd.oi_top2_windows(REPO_ROOT, smoke=False, rule_only=None)  # 与正式运行同一来源：阶段十一已公布的审计汇总
    for code, scale in FAKE_AI_SCALE.items():
        parts = {group: scale * value for group, value in ai_returns.items()}
        levels = {group: {tag: daily_block(days, tiers[tag]["returns"] + part) for tag in TAGS} for group, part in parts.items()}
        item = quad_summary(dict(cq.QUAD_RUNS)[code], levels, parts, scale)
        scenarios = {}
        for name, label in qd.SCENARIO_LABELS.items():
            cells = {
                group: daily_block(
                    days, (tiers[BASE]["returns"] if name == "ai_flat" else 0.85 * tiers[BASE]["returns"]) + (0.0 if name == "both" else part)
                )
                for group, part in parts.items()
            }
            scenarios[name] = {
                "label": label,
                "units": {
                    group: {"n_signals_blocked": 0 if name == "ai_flat" else 1158, "n_ai_opened_inside": 0, "n_ai_hours_holding_inside": index}
                    for index, group in enumerate(cells)
                },
                "metrics": {key: stats_of(cell["metrics"][key] for cell in cells.values()) for key in AGG_KEYS},
                "pillars": {key: stats_of(pillars(cell["metrics"], 0.0)[key] for cell in cells.values()) for key in LEG_PNL},
            }
        item["stress_replays"] = {
            "cost_tag": BASE, "oi_window_source": source, "oi_windows": [[first.isoformat(), last.isoformat()] for first, last in windows],
            "ai_flat_windows": [  # 联合层登记展开后的半开区间 [起, 止 + 1 天)；独立 AI 线的汇总登记命令行原样
                [first, (dt.datetime.fromisoformat(last) + dt.timedelta(days=1)).isoformat()]
                for first, last in a3["flat_window_replay"]["windows"]
            ],
            "scenarios": scenarios,
        }
        dumps[code] = item
    for code, item in dumps.items():
        dump_json(root / "reports" / QUAD_REPORT[code], item)
        snapshot = (root / "reports" / QUAD_REPORT[code]).with_name("config_snapshot.yaml")
        snapshot.write_text(yaml.safe_dump({"resolved": {"carry": {"account": {"max_futures_leverage": 2.2, "margin_ratio_floor": 0.3}}}}), encoding="utf-8")
    dump_json(root / "reports" / AI_REPORT["R_N2"], rn2)
    dump_json(root / "reports" / AI_REPORT["A3"], a3)
    n2f = copy.deepcopy(rn2)
    n2f.update(
        run_id=dict(cq.AI_RUNS)["N2_F"],
        funding_filter={"cap": 0.0008, "window_hours": 24, "hold_hours": 24, "fixed_across_cost_levels": True},
        reused_predictions_from={"dir": "outputs/p10_ai_r_n2_tcn100k", "run_id": "p10_ai_r_n2_tcn100k"},
        flat_window_replay={
            "windows": a3["flat_window_replay"]["windows"],
            "repetitions": {str(seed): a3["flat_window_replay"]["repetitions"][group] for seed, group in zip(rn2["seeds"], GROUPS, strict=True)},
        },
    )
    for seed in rn2["seeds"]:
        for tag in rn2["cost"]["order"]:
            n2f["runs"][str(seed)]["levels"][tag]["funding_filter"] = {
                "cap": 0.0008, "window_hours": 24, "n_blocked_open": 10, "n_degraded_reverse": 1, "n_missing_fallback": 0,
                "n_missing_would_block": 0, "affected_notional": 1.5,
            }
    dump_json(root / "reports" / AI_REPORT["N2_F"], n2f)
    n2zf = copy.deepcopy(n2f)
    n2zf["run_id"], n2zf["mapping"]["signal_mode"] = dict(cq.AI_RUNS)["N2_ZF"], "cs_zscore"
    for seed in rn2["seeds"]:
        level = n2zf["runs"][str(seed)]["levels"][BASE]
        cell = daily_block(days, np.asarray(level["daily_returns"], dtype=float) * 1.25)
        level["daily_returns"] = cell["returns"].tolist()
        level["metrics"].update({key: cell["metrics"][key] for key in level["metrics"] if key in cell["metrics"]})
    for key in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "total_return", "calmar", "sortino", "win_rate"):
        n2zf["aggregate"]["levels"][BASE]["metrics"][key] = stats_of(
            n2zf["runs"][str(seed)]["levels"][BASE]["metrics"][key] for seed in rn2["seeds"]
        )
    dump_json(root / "reports" / AI_REPORT["N2_ZF"], n2zf)
    return {"t3": t3, "a3": a3, "rn2": rn2, "quads": dumps}


AGG_KEYS = ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "calmar", "total_return")
LEG_PNL = ("total_pnl", "cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl")


@pytest.fixture(scope="module")
def landed_tree(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("landed")
    fake_landed(root)
    return root


@pytest.fixture
def landed_copy(landed_tree: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(landed_tree, tmp_path / "landed"))


def edit_summary(root: Path, rel: str, mutate: Any) -> None:
    """改写一棵树里的一份入库汇总（``mutate(summary)`` 就地修改）并写回。"""
    path = root / "reports" / rel
    summary = json.loads(path.read_text(encoding="utf-8"))
    mutate(summary)
    path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


def snapshot_tree(root: Path) -> dict[str, int]:
    return {path.relative_to(root).as_posix(): path.stat().st_mtime_ns for path in root.rglob("*") if path.is_file()}


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_comparison_builds_every_section_from_the_landed_summaries_and_changes_nothing(landed_tree: Path, tmp_path: Path):
    before = snapshot_tree(landed_tree)
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cq.build_p12a_comparison(landed_tree, gate_1="maybe")
    report = cq.build_p12a_comparison(landed_tree, gate_1="passed", gate_1_note="fabricated")
    data, text = report["data"], report["markdown"]
    assert snapshot_tree(landed_tree) == before and not (landed_tree / cq.OUT_DIR).exists()  # 构建报告不写、不改任何文件
    assert cq.write_report(report, tmp_path / "out") == tmp_path / "out" / "comparison.md"
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 二次返工 V2-P1-3：配对发布的版本指针
    stored = json.loads((tmp_path / "out" / "comparison.json").read_text(encoding="utf-8"))
    assert stored["gate_1"] == "passed" and stored["gate_1_note"] == "fabricated" and stored["research_window_note"] == jr.RESEARCH_WINDOW_NOTE
    assert_tables_well_formed(text)
    assert "nan" not in text.lower() and "None" not in text and "Traceback" not in text and "{cap" not in text
    for title in SECTION_TITLES:
        assert f"## {title}" in text, title
    assert jr.WINDOW_LABEL in text and "不构成验收" in text and "口径说明（工程侧确定，请研发团队确认）" in text
    quads = {code: json.loads((landed_tree / "reports" / QUAD_REPORT[code]).read_text(encoding="utf-8")) for code in QUAD_REPORT}
    rule = quads["Q0"]["groups"]["rule"]["levels"]
    for code in ("Q1", "Q2"):
        levels = {unit: quads[code]["groups"][unit]["levels"] for unit in GROUPS}
        pair = data["quad_pairs"][f"{code} − T3_ASVOL"]
        assert pair["right_source"] == f"{Q0} 的规则账本" and pair["left"] == code and pair["right"] == "T3_ASVOL"
        for label, tag in (("base", BASE), ("stress", "0.1000%")):
            sharpes = [levels[unit][tag]["metrics"]["sharpe"] for unit in GROUPS]
            item, boot = pair[label], pair[label]["bootstrap"]
            assert item["tag"] == tag and boot["point"] == pytest.approx(float(np.median(sharpes)) - rule[tag]["metrics"]["sharpe"], abs=1e-12)
            assert (boot["block_days"], boot["n_boot"], boot["seed"], boot["confidence"], boot["n_series"]) == (10, 1000, 42, 0.9, len(GROUPS) + 1)
            assert item["improved"] == (boot["point"] > 0 and boot["excludes_zero"]) and item["n_left_better"] == sum(
                value > rule[tag]["metrics"]["sharpe"] for value in sharpes
            )
        gate, sharpes = data["gate_3"][code], [levels[unit][BASE]["metrics"]["sharpe"] for unit in GROUPS]
        mdds = [levels[unit][BASE]["metrics"]["max_drawdown"] for unit in GROUPS]
        assert gate["median_sharpe"] == pytest.approx(float(np.median(sharpes))) and gate["median_max_drawdown"] == pytest.approx(float(np.median(mdds)))
        assert gate["passed"] == (gate["sharpe_ok"] and gate["mdd_ok"]) == (float(np.median(sharpes)) >= 1.5 and float(np.median(mdds)) >= -0.2)
        assert gate["text"] in text and len(gate["units"]) == len(GROUPS)
    assert data["gate_3"]["Q1"]["passed"] and not data["gate_3"]["Q2"]["passed"]  # 「通过」与「未通过」两条陈述都走到了（伪造数据按构造确定）
    assert not data["t3"]["acceptance"]["passed"] and data["gate_3"]["Q1"]["sharpe_floor"] == 1.5
    assert data["t3"]["check"]["local_daily_nav"]["max_abs_diff"] == 0.0 and data["t3"]["check"]["tiers_matched"] == TAGS
    assert not data["t3"]["acceptance"]["passed"] and data["gate_3"]["Q1"]["sharpe_floor"] == 1.5
    assert data["t3"]["check"]["local_daily_nav"]["max_abs_diff"] == 0.0 and data["t3"]["check"]["tiers_matched"] == TAGS
    a3 = landed(AI_REPORT["A3"])
    alone = {group: a3["runs"][group]["levels"][BASE]["pnl"]["net"] for group in GROUPS}
    assert data["legs"]["ai_leg"]["Q2"]["standalone"] == alone and data["check"]["quad_groups"] == [("g1", [42, 1042, 2042]), ("g2", [1024, 2024, 3024]), ("g3", [2026, 3026, 4026])]
    inside = quads["Q2"]["groups"]["g1"]["levels"][BASE]["pillars"]["ai_pnl"]
    assert data["legs"]["ai_leg"]["Q2"]["difference"]["g1"] == pytest.approx(inside - alone["g1"])
    reference = cp9.verdict_round15_baseline(cp9.load_p10_run("R_N2", dict(cq.AI_RUNS)["R_N2"], REPO_ROOT))  # 与阶段十 / 十一同一套判定
    assert data["baseline"]["models"]["R_N2"]["checks"] == reference["checks"] and data["baseline"]["models"]["R_N2"]["passed"] == reference["passed"]
    matrix = data["correlation"]["matrix"]
    assert matrix["R_N2"]["N2_F"] == pytest.approx(1.0) and matrix["N2_ZF"]["A3"] == pytest.approx(matrix["R_N2"]["A3"])  # N2_ZF 只是等比放大
    assert all(matrix[name][name] is None for name in data["correlation"]["names"]) and data["correlation"]["n_days"] == len(dates_of(a3))
    assert data["correlation"]["pairs"]["N2_F × A3"]["stats"]["n"] == 9 and set(data["correlation"]["pairs"]) == {
        "R_N2 × N2_F", "R_N2 × N2_ZF", "R_N2 × A3", "R_N2 × T3_ASVOL", "N2_F × N2_ZF", "N2_F × A3", "N2_F × T3_ASVOL",
        "N2_ZF × A3", "N2_ZF × T3_ASVOL", "A3 × T3_ASVOL",
    }
    appendix = data["appendix"]
    assert appendix["window"] == list(cp9.P11_APPENDIX_WINDOW) and appendix["replay"]["R_N2"] is None and appendix["replay"]["N2_F"] is not None
    assert appendix["replay_source"] == {"R_N2": None, "N2_F": "summary.json", "N2_ZF": "summary.json", "A3": "summary.json"}
    switches = data["check"]["ai"]
    assert switches["N2_ZF"]["signal_mode"] == "cs_zscore" and switches["R_N2"]["funding_filter_cap"] is None and switches["R_N2"]["reused_from"] is None
    assert switches["N2_F"]["reused_from"] == "p10_ai_r_n2_tcn100k" and switches["N2_F"]["funding_filter_cap"] == 0.0008
    assert data["check"]["account"] == {"max_futures_leverage": 2.2, "margin_ratio_floor": 0.3}
    # T3_ASVOL 的入库汇总没有「盘后名义 / 期货保证金权益」两项：取自与它逐小时逐位一致的 Q0；AI 腿专属的键仍记 None
    account_rows = data["account"]["runs"]
    assert account_rows["T3_ASVOL"]["max_perp_gross_over_futures_equity"] == 1.3 and account_rows["T3_ASVOL"]["hours_perp_gross_above_cap"] == 0
    assert set(data["account"]["filled_from_q0"]) == {"max_perp_gross_over_futures_equity", "hours_perp_gross_above_cap"}
    assert all(account_rows["T3_ASVOL"][key] is None for key in ("max_ai_gross_leverage", "n_cap_decisions"))
    assert account_rows["T3_ASVOL"]["min_margin_ratio"] == landed(T3_SUMMARY)["account"]["min_margin_ratio"]
    assert data["check"]["quad_ai_budget"]["Q1"] == {**Q1_NEW, "portfolio_vol_target_ann": 0.15} and data["check"]["quad_ai_budget"]["Q2"] == {
        **A3_VALUES, "portfolio_vol_target_ann": 0.15,
    }
    for code in ("N2_F", "N2_ZF"):
        item = data["conclusions"][code]
        assert item["label_a3"] == cq.correlation_label(item["rho_a3"]) and item["rho_a3"] == pytest.approx(matrix[code]["A3"])
        assert item["pair_base"] == cq.pair_text(data["ai_pairs"][f"{code} − {'R_N2' if code == 'N2_F' else 'N2_F'}"]["base"])
        assert item["category"] == ("complementary" if abs(item["rho_a3"]) < 0.30 else "duplicate" if item["rho_a3"] >= 0.70 else "in_between")
    assert data["ai_pairs"]["N2_F − R_N2"]["base"]["gain"] == pytest.approx(0.0, abs=1e-12)  # 伪造的 N2_F 与 R_N2 账本相同
    assert data["thresholds"]["bootstrap"] == {"block_days": 10, "n_boot": 1000, "seed": 42, "confidence": 0.9} and "请研发团队确认" in text
    again = cq.build_p12a_comparison(landed_tree, gate_1="passed", gate_1_note="fabricated")["markdown"]
    assert again.splitlines()[5:] == text.splitlines()[5:]  # 除去「生成时间」一行后逐行可复现


def dates_of(summary: dict[str, Any]) -> list[str]:
    return [str(day) for day in summary["runs"][summary["seeds"][0]]["levels"][BASE]["daily_dates"]]


def bump(mapping: dict[str, Any], key: str, delta: float) -> None:
    mapping[key] += delta


MISMATCHES: dict[str, tuple[str, Any, str]] = {  # 用例 → (入库汇总, 改动, 应当报出的错误文字)
    "t3-metric": (T3_SUMMARY, lambda s: bump(s["stress"][1], "sharpe", 1e-3), "与 T3_ASVOL 的入库汇总"),
    "stale-run-id": (QUAD_REPORT["Q0"], lambda s: s.update(run_id="p12a_quad_other"), "不是阶段十二-A"),
    "window": (QUAD_REPORT["Q2"], lambda s: s["window"].update(n_days=s["window"]["n_days"] - 1), "样本外窗口不一致"),
    "daily-series": (
        QUAD_REPORT["Q2"], lambda s: s["groups"]["g1"]["levels"][BASE]["daily"]["returns"].__setitem__(0, 0.5), "日收益序列与入库净夏普对不上",
    ),
    "q0-ai": (QUAD_REPORT["Q0"], lambda s: s.update(ai={"enabled": True}), "登记不符"),
    "groups": (QUAD_REPORT["Q1"], lambda s: s["ai"]["groups"][0].update(seeds=[1, 2, 3]), "集成组 .* 不一致"),
    "gate": (QUAD_REPORT["Q1"], lambda s: s["gate_3"].update(passed=not s["gate_3"]["passed"]), "Gate 3 判定与登记的门槛对不上"),
    "scenario": (QUAD_REPORT["Q1"], lambda s: s["stress_replays"]["scenarios"].update(oi_top2=None), "场景不全"),
    "smoke": (QUAD_REPORT["Q1"], lambda s: s.update(smoke=True), "冒烟测试"),
    "switch": (AI_REPORT["N2_ZF"], lambda s: s["mapping"].update(signal_mode="cs_demean"), "开关登记不符"),
    "filter-off": (AI_REPORT["N2_F"], lambda s: s.update(funding_filter=None), "开关登记不符"),
    "reuse": (AI_REPORT["N2_F"], lambda s: s.update(reused_predictions_from=None), "开关登记不符"),
    "ai-mapping": (AI_REPORT["N2_ZF"], lambda s: s["mapping"].update(net_exposure_cap=0.5), "映射与 A3 不一致"),
}


@pytest.mark.parametrize("label", sorted(MISMATCHES))
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_comparison_refuses_landed_products_that_contradict_the_registration(landed_copy: Path, label: str):
    rel, mutate, message = MISMATCHES[label]
    edit_summary(landed_copy, rel, mutate)
    with pytest.raises(ValueError, match=message):
        cq.build_p12a_comparison(landed_copy)


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_comparison_refuses_a_drifted_local_daily_nav_a_different_cap_and_a_missing_run(landed_copy: Path):
    path = landed_copy / "outputs" / qd.T3_ASVOL.run_id / "daily_nav.csv"
    frame = pl.read_csv(path)
    frame[500, "portfolio_0.0008"] *= 1.01
    frame.write_csv(path)
    with pytest.raises(ValueError, match="本地逐日净值"):
        cq.build_p12a_comparison(landed_copy)
    (landed_copy / "outputs" / qd.T3_ASVOL.run_id / "daily_nav.csv").unlink()  # 本地逐日净值不在：只跳过第二道核对，其余照做
    data = cq.build_p12a_comparison(landed_copy)["data"]
    assert data["t3"]["check"]["local_daily_nav"] is None and "本地逐日净值不在" in cq.build_p12a_comparison(landed_copy)["markdown"]
    snapshot = (landed_copy / "reports" / QUAD_REPORT["Q2"]).with_name("config_snapshot.yaml")
    snapshot.write_text(yaml.safe_dump({"resolved": {"carry": {"account": {"max_futures_leverage": 2.5, "margin_ratio_floor": 0.3}}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="账户级永续名义上限或保证金警戒线不一致"):
        cq.build_p12a_comparison(landed_copy)
    (landed_copy / "reports" / AI_REPORT["N2_F"]).unlink()
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        cq.build_p12a_comparison(landed_copy)


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_comparison_cli_writes_the_report_and_prints_the_verdicts(landed_copy: Path, capsys):
    assert compare_cli(["--root", str(landed_copy), "--gate-1", "passed", "--gate-1-note", "fabricated"]) == 0
    out = capsys.readouterr().out
    folder = landed_copy / cq.OUT_DIR
    assert sorted(path.name for path in folder.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"] and Path(out.splitlines()[0]) == folder / "comparison.md"  # 二次返工 V2-P1-3：配对发布的版本指针
    assert "Q1：Gate 3 通过" in out and "Q2：Gate 3 未通过" in out and "TCN 零重训复活" in out and "7 项 AI 有效基线全部达成：A3" in out
    text = (folder / "comparison.md").read_text(encoding="utf-8")
    assert_tables_well_formed(text) and "Gate 1（工程与因果硬门槛）：通过（passed；fabricated）" in text
    assert text.splitlines()[5:] == cq.build_p12a_comparison(landed_copy, gate_1="passed", gate_1_note="fabricated")["markdown"].splitlines()[5:]
    with pytest.raises(SystemExit):
        compare_cli(["--root", str(landed_copy), "--gate-1", "maybe"])
    empty = landed_copy / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="缺少实验汇总"):
        compare_cli(["--root", str(empty)])
    assert "Gate 1（工程与因果硬门槛）：未知（unknown）" not in text  # 入口脚本如实转告 Gate 1，不自己编结论


@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_the_r_n2_flat_window_replay_comes_from_the_local_diagnostics_product_only_when_it_matches_the_landed_run(landed_copy: Path):
    rn2 = json.loads((landed_copy / "reports" / AI_REPORT["R_N2"]).read_text(encoding="utf-8"))
    replay = json.loads((landed_copy / "reports" / AI_REPORT["N2_F"]).read_text(encoding="utf-8"))["flat_window_replay"]
    assert cq.build_p12a_comparison(landed_copy, gate_1="passed")["data"]["appendix"]["replay"]["R_N2"] is None  # 本机没有那份产物：如实记为没有做重放
    seeds = sorted(replay["repetitions"])
    assert sorted(seeds) == sorted(rn2["runs"]) == ["1024", "2026", "42"]
    local = landed_copy / cp9.DETAILS_DIR / cp9.P11_RN2_APPENDIX / "summary.json"
    dump_json(local, {"runs": rn2["runs"], "flat_window_replay": replay})  # 正式账本 = 入库的 R_N2，重放块借用 N2_F 的（同号种子、同一窗口）
    report = cq.build_p12a_comparison(landed_copy, gate_1="passed")
    source = f"{cp9.DETAILS_DIR}/{cp9.P11_RN2_APPENDIX}/summary.json"
    block = report["data"]["appendix"]["replay"]["R_N2"]
    assert report["data"]["appendix"]["replay_source"]["R_N2"] == source
    levels = [replay["repetitions"][seed]["levels"][BASE]["metrics"] for seed in seeds]
    assert {key: block["sharpe"][key] for key in ("median", "min", "max")} == pytest.approx(stats_of(item["sharpe"] for item in levels))
    assert f"| `R_N2` | {source} |" in report["markdown"] and "没有做窗口内强制空仓的重放" not in report["markdown"]
    local_product = json.loads(local.read_text(encoding="utf-8"))
    local_product["runs"][seeds[0]]["levels"][BASE]["metrics"]["sharpe"] += 0.01  # 正式账本与入库的 R_N2 对不上：这份产物不能使用
    dump_json(local, local_product)
    with pytest.raises(ValueError, match="对不上"):
        cq.build_p12a_comparison(landed_copy, gate_1="passed")


COMPARE_QUAD_KEYS = {  # 横向对比从单场汇总里读的键（冒烟汇总与正式汇总同一套结构）
    "top": {"run_id", "stage", "units", "median_unit", "window", "cost", "config_line", "metrics", "pillars", "account", "yearly", "ai", "gate_3",
            "zero_regression", "stress_replays", "aggregate", "groups"},
    "gate": {"sharpe_floor", "max_drawdown_floor", "cost_tag", "median_unit", "median_sharpe", "median_max_drawdown", "median_sharpe_range",
             "median_max_drawdown_range", "passed", "units", "passed_every_unit"},
    "scenario": {"label", "units", "metrics", "pillars"},
    "ai-account": {"max_ai_gross_leverage", "avg_ai_gross_leverage", "n_cap_decisions", "cap_scaled_notional"},
    "scenario-unit": {"label", "n_signals_blocked", "n_ai_opened_inside", "n_ai_hours_holding_inside", "metrics", "pillars"},
}


def assert_comparison_keys(summary: dict[str, Any]) -> None:
    """冒烟汇总带着横向对比要读的全部键（防单场汇总与对比模块两边结构漂移）。"""
    keys = COMPARE_QUAD_KEYS
    assert keys["top"] <= set(summary) and keys["gate"] <= set(summary["gate_3"])
    account_keys = {key for key, _, _ in cq.ACCOUNT_ROWS} - (set() if summary["ai"] is not None else keys["ai-account"])  # 不挂 AI 腿时没有 AI 项
    assert account_keys <= set(summary["account"]) and {key for key, _ in cq.LEG_ROWS} <= set(summary["pillars"])
    assert {key for key, _ in cq.DETAIL_ROWS} <= set(summary["pillars"]) and {key for key, _, _ in cq.METRICS} <= set(summary["metrics"])
    assert set(summary["groups"]) == set(summary["units"]) and set(summary["aggregate"]) == {"units", "median_unit", "levels", "pillars", "account"}
    for unit in summary["units"]:
        levels = summary["groups"][unit]["levels"]
        assert set(levels) == set(summary["aggregate"]["levels"]) == set(summary["aggregate"]["pillars"]) == set(summary["aggregate"]["account"])
        for tag, block in levels.items():
            assert {"cost_perp_one_way", "metrics", "pillars", "account", "daily"} <= set(block) and set(block["daily"]) == {"dates", "returns"}
            assert {key for key, _, _ in cq.METRICS} <= set(block["metrics"]) and account_keys <= set(block["account"])
            assert {key for key, _ in (*cq.LEG_ROWS, *cq.DETAIL_ROWS)} <= set(block["pillars"])
            # 跨重复小节只收 ACCOUNT_SPREAD_KEYS（对比模块的账户表另由各重复的完整 account 块逐项统计）
            expected = {
                "levels": {key for key, _, _ in cq.METRICS}, "pillars": set(LEG_PNL),
                "account": set(qd.ACCOUNT_SPREAD_KEYS) | (keys["ai-account"] if summary["ai"] is not None else set()),
            }
            assert set(qd.ACCOUNT_SPREAD_KEYS) <= set(summary["aggregate"]["account"][tag])
            for group, keys_ in expected.items():
                assert keys_ <= set(summary["aggregate"][group][tag]), (group, tag)
    if summary["ai"] is not None:
        assert {"enabled", "groups", "trading", "budget"} <= set(summary["ai"]) and all({"id", "seeds"} <= set(g) for g in summary["ai"]["groups"])
        replays = summary["stress_replays"]
        assert {"cost_tag", "oi_window_source", "oi_windows", "ai_flat_windows", "scenarios"} <= set(replays)
        for scenario in replays["scenarios"].values():
            if scenario is not None:
                assert keys["scenario"] <= set(scenario) and all(keys["scenario-unit"] <= set(item) for item in scenario["units"].values())


@pytest.mark.slow
def test_formal_report_saving_and_the_comparison_loader_read_a_pipeline_summary(tmp_path: Path):
    """``save_report`` 只有正式运行才会走到（与冒烟走的是同一个写盘函数，只是目标换成 ``reports/joint/<run_id>/``）：把一份冒烟专属块换成
    正式形状的管线汇总按正式方式落盘，再让横向对比的读取端读回来——管线写出的汇总就是对比模块读的那一套结构。"""
    cfg = redirected(JOINT_CONFIGS[Q0], tmp_path)
    cfg["run"]["reports_dir"] = str(tmp_path / "reports" / "joint")
    summary = qd.run_phase12a_quad(cfg, smoke=True, save=False, run_id=Q0, console=ov.make_quiet_console())
    summary["smoke"] = False
    summary["zero_regression"] = {
        "reference": f"T3_ASVOL（{qd.T3_ASVOL.run_id}）", "mode": "formal", "max_abs_metric_diff": 0.0, "committed_metrics_matched": True,
        "metric_diff": {tag: {"sharpe": 0.0} for tag in TAGS},
        "local": {
            "hourly_ledger": None,
            "daily_nav": {"file": "daily_nav.csv", "levels": {tag: {"max_abs_diff": 0.0, "matched": True} for tag in TAGS}, "matched": True},
        },
        "passed": True,
    }
    params = qd.load_quad_params(cfg, run_id=Q0)
    markdown = jr.summary_markdown(summary, params)
    assert jr.WINDOW_LABEL in markdown and "窗口性质" in markdown and "正式：与已入库的 T3_ASVOL 汇总逐档比较绩效指标" in markdown
    folder = qd.save_report(params, summary, markdown, cfg)
    assert folder == tmp_path / "reports" / "joint" / Q0
    assert sorted(path.name for path in folder.iterdir()) == ["config_snapshot.yaml", "summary.json", "summary.md"]
    assert (folder / "summary.md").read_text(encoding="utf-8") == markdown and assert_tables_well_formed(markdown) is None
    snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["resolved"]["carry"]["account"]["max_futures_leverage"] == 2.2 and snapshot["resolved"]["portfolio"] == {"s_vol_source": "account"}
    run = cq.load_quad_run("Q0", Q0, tmp_path)  # 对比模块的读取端
    assert run["units"] == [qd.RULE_ONLY] and not run["enabled"] and run["cap"] == 2.2 and run["margin_floor"] == 0.3
    assert set(run["daily"]) == set(TAGS) and run["daily"]["0.0800%"][qd.RULE_ONLY][1] == summary["groups"]["rule"]["levels"]["0.0800%"]["daily"]["returns"]
    assert run["zero_regression"]["mode"] == "formal" and run["base_tag"] == "0.0800%" and run["gate_3"]["cost_tag"] == "0.0800%"
    assert_comparison_keys(summary)


# ======================================================================================
# 十二、入库后的逐字节复现（报告只是已入库 JSON 的一种呈现：不重跑、不重训，只用当前代码重新渲染）
# ======================================================================================
P12A_AI_RUNS = ("N2_F", "N2_ZF")
P12A_AI_CONFIGS = {"N2_F": N2F_CONFIG, "N2_ZF": N2ZF_CONFIG}


def p12a_ready() -> bool:
    """阶段十二-A 五场与参照的汇总、对比报告都已入库，且本地还有横向对比要读的明细（T3_ASVOL 的逐日净值、R_N2 的只读附录产物，都不入库）。"""
    return all(
        (REPO_ROOT / "reports" / rel).exists() and (REPO_ROOT / "reports" / rel).with_name("summary.md").exists()
        for rel in (*QUAD_REPORT.values(), *AI_REPORT.values())
    ) and all(
        (REPO_ROOT / path).exists()
        for path in (f"{cq.OUT_DIR}/comparison.json", f"{cq.OUT_DIR}/comparison.md", f"outputs/{qd.T3_ASVOL.run_id}/daily_nav.csv",
                     f"{cp9.DETAILS_DIR}/{cp9.P11_RN2_APPENDIX}/summary.json")
    )


@pytest.mark.skipif(not p12a_ready(), reason="阶段十二-A 的对比报告尚未生成，或本地没有横向对比要读的明细")
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_committed_phase12a_summaries_and_comparison_regenerate_byte_for_byte():
    for code, run_id in cq.QUAD_RUNS:
        folder = REPO_ROOT / "reports" / "joint" / run_id
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        config = load_config(JOINT_CONFIGS[run_id])
        committed = (folder / "summary.md").read_text(encoding="utf-8")
        assert summary["run_id"] == run_id and not summary["smoke"] and code in ("Q0", "Q1", "Q2")
        assert jr.WINDOW_LABEL in "\n".join(committed.splitlines()[:12]) and "不构成验收" in "\n".join(committed.splitlines()[:12])
        assert_tables_well_formed(committed)
        params = qd.load_quad_params(config, run_id=run_id)  # 正式运行带 --run-id：运行名不带时间戳
        assert committed == jr.summary_markdown(summary, params)
        assert qd.snapshot(config, params) == normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
    for code in P12A_AI_RUNS:
        folder = (REPO_ROOT / "reports" / AI_REPORT[code]).parent
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        config = load_config(REPO_ROOT / P12A_AI_CONFIGS[code])
        committed = (folder / "summary.md").read_text(encoding="utf-8")
        run_id = dict(cq.AI_RUNS)[code]
        assert summary["run_id"] == run_id == folder.name and summary["smoke"] is False and summary["stage"] == ai.STAGE_P12A
        assert "历史研究对照窗" in "\n".join(committed.splitlines()[:12]) and bool(summary["flat_window_replay"])
        assert_tables_well_formed(committed)
        assert committed == ai_report.summary_markdown(summary)
        assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert (REPO_ROOT / "outputs" / run_id / "config_snapshot.yaml").exists()  # 本地明细目录还在（账本与成交不入库）
    assert not (REPO_ROOT / "reports" / "indep_ai" / cp9.P11_RN2_APPENDIX).exists()  # R_N2 的附录重放只留在本地的只读诊断产物里，不入库
    saved = json.loads((REPO_ROOT / cq.OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    report = cq.build_p12a_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])  # Gate 1 的状态与备注以入库的为准
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    lines = report["markdown"].splitlines()
    assert_tables_well_formed(report["markdown"])
    committed = (REPO_ROOT / cq.OUT_DIR / "comparison.md").read_text(encoding="utf-8").splitlines()
    assert committed[:3] == lines[:3] and committed[2].startswith("- 窗口性质：历史研究对照窗")  # 标题、空行、窗口性质
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    regenerated = json.loads(json.dumps(ai_report.jsonable(report["data"]), ensure_ascii=False))
    assert {key: value for key, value in regenerated.items() if key != "created_at"} == {
        key: value for key, value in saved.items() if key != "created_at"
    }
