"""阶段二十七 Track 3：闲置保证金机会型 Carry 10% 副档与统一保证金只读参考（docs/PHASE27_REGISTER.md 第 3.4 节、口径 K27-8 ~ K27-10）。

覆盖：
1. **副档全关零回归**：四个 ``idle_*`` 键缺省 ``None`` 时规则校验、计数键集、规则摘要与配置快照都与阶段二十六逐字节相同（已入库的 Carry 快照
   与联合运行快照按新代码重渲染逐字节复现）；没有机会型候选时开关打开账本 / 成交 / 配对记录逐位不变；
2. **机会型副档的机制**（手算世界）：低杠杆时放行 ``[0.10, 0.15)`` 区间的候选并受机会型现货封顶；账户已持永续杠杆高于 ``1.00×`` 时全部拦截
   （等于 ``1.00×`` 放行）；开关打开后全部既有持仓的 7 日年化离场线从 ``0.05`` 变成 ``0.03``；三支柱账户没有账户协议时直接报错；
3. **账务恒等式**：副档打开时 ``Total_Equity = USDT_Cash + Spot_MV + Perp_UPnL`` 每小时成立、``Futures_Equity`` 全程为正；
4. **``spot_collateral_ratio``**（只读参考）：取值校验、配置键由联合层取出（原配置不动、三支柱配置里出现即报错）、四支柱账户的
   ``futures_equity`` / ``current_perp_leverage`` / ``new_perp_room`` / ``cap_factor`` 的折算手算核对、联合回放账本行同口径、Classic（``0.0``）
   逐位零回归、已入库的阶段二十六联合配置解析与快照逐字节不变；
5. **``K_CARRY_IDLE``** 的纯函数：每条判定分支。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

from src.carry import backtester as cb
from src.carry import pipeline as lv
from src.carry import universe as cu
from src.config import REPO_ROOT
from src.portfolio import audit_p0 as a0
from src.joint import quad_p27 as q27
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from src.oi_rev import pipeline as ov
from src.portfolio import tri_pipeline as tq
from test_phase5_carry import COST, T0, HOUR, assert_identical, make_bars, many
from test_phase12a_quad_and_tcn import redirected
from test_phase24_joint_v2 import FEE, hand_world, run_hand, watching_account

IDLE = {"idle_entry_ann_fund": 0.10, "idle_exit_ann_fund_7d": 0.03, "idle_max_perp_leverage": 1.00, "idle_max_spot_weight": 0.27}
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase27_matrix.yaml").read_text(encoding="utf-8"))
IDLE_REGISTERED = MATRIX["track3_idle_carry"]["idle_tier_params"]
CARRY_CONFIG = REPO_ROOT / "configs" / "carry" / "p26_carry_t15_econ10.yaml"
JOINT_CONFIG = REPO_ROOT / "configs" / "joint" / "p26_q3_carry.yaml"


# --------------------------------------------------------------------------------------
# 手工世界
# --------------------------------------------------------------------------------------
def world(n: int = 12, main: int = 1, idle: int = 3) -> cb.PairBars:
    """``main`` 个主档配对（``ann7 = ann3 = 0.30``）+ ``idle`` 个机会型配对（``ann7 = ann3 = 0.12``）。"""
    pairs = many(main + idle)
    bars = make_bars(n, pairs=pairs)
    ann7, ann3 = np.full((len(pairs), n), 0.12), np.full((len(pairs), n), 0.12)
    ann7[:main], ann3[:main] = 0.30, 0.30
    return dataclasses.replace(bars, ann_fund_7d=ann7, ann_fund_3d=ann3)


class LeveredAccount(cb.SpotCashAccount):
    """已持永续杠杆被钉住的账户（只为了单独检验放行闸；其余都是单支柱账本的原样）。"""

    def __init__(self, engine: cb.CarryEngine, params: cb.AccountParams, leverage: float) -> None:
        super().__init__(engine, params)
        self.leverage = leverage

    def current_perp_leverage(self) -> float:
        return self.leverage


def drive(bars: cb.PairBars, rules: cb.CarryRules, leverage: float | None = None, params: cb.AccountParams | None = None):
    """与 :func:`cb.run_carry_backtest` 同一顺序推进；``leverage`` 给出时账户的已持杠杆被钉住。返回引擎与账户。"""
    params = params or cb.AccountParams()
    engine = cb.CarryEngine(bars, {cu.month_floor(bars.start): bars.pairs["perp_symbol"].to_list()}, rules, params, COST)
    account = cb.SpotCashAccount(engine, params) if leverage is None else LeveredAccount(engine, params, leverage)
    engine.account = account
    for i in range(bars.n_hours):
        t = bars.start + dt.timedelta(hours=i)
        engine.on_hour_begin(t)
        engine.on_decided(t, i)
        engine.on_open_reduce(t, i)
        engine.on_open_increase(t, i)
        engine.on_settled(t, i)
        engine.on_hour_end(t, i)
        account.close_hour(t)
    return engine, account


def idle_counts(engine: cb.CarryEngine) -> dict[str, int]:
    return {key: value for key, value in engine.counts.items() if key in cb.IDLE_COUNT_KEYS}


# ======================================================================================
# 一、副档全关零回归
# ======================================================================================
def test_idle_rules_are_all_or_none_and_validated():
    rules = cb.CarryRules(**IDLE)
    assert rules.idle_tier is True and rules.idle_entry_ann_fund == 0.10 and rules.idle_max_perp_leverage == 1.00
    bars, pools = make_bars(12), {T0: ["X/USDT:USDT"]}
    off = cb.CarryEngine(bars, pools, cb.CarryRules(), cb.AccountParams(), COST)
    on = cb.CarryEngine(bars, pools, rules, cb.AccountParams(), COST)
    assert cb.CarryRules().idle_tier is False and off.exit_line_7d == 0.05 and on.exit_line_7d == 0.03  # 开关打开后全部持仓的 7 日离场线
    for bad in ({"idle_entry_ann_fund": 0.10}, {**IDLE, "idle_max_perp_leverage": None}, {**IDLE, "idle_max_spot_weight": 0.0}, {**IDLE, "idle_exit_ann_fund_7d": -0.01}):
        with pytest.raises(ValueError):
            cb.CarryRules(**bad)
    with pytest.raises(ValueError, match="idle_entry_ann_fund 必须小于 entry_ann_fund_7d"):
        cb.CarryRules(**{**IDLE, "idle_entry_ann_fund": 0.15})
    with pytest.raises(ValueError, match="idle_max_spot_weight 不能超过 max_total_spot_weight"):
        cb.CarryRules(**{**IDLE, "max_total_spot_weight": 0.20})


def test_idle_registered_constants_match_the_matrix():
    assert {key: IDLE[key] for key in q27.IDLE_KEYS} == {key: IDLE_REGISTERED[key] for key in q27.IDLE_KEYS}
    q27.check_idle_rules({"entry_ann_fund_7d": 0.15, "entry_ann_fund_3d": 0.15, "max_positions": 5, "max_total_spot_weight": 0.45, **IDLE}, IDLE_REGISTERED)
    with pytest.raises(ValueError, match="与登记不符"):
        q27.check_idle_rules({"entry_ann_fund_7d": 0.15, "entry_ann_fund_3d": 0.15, "max_positions": 5, "max_total_spot_weight": 0.45, **IDLE, "idle_max_spot_weight": 0.30}, IDLE_REGISTERED)


def test_idle_off_keeps_counts_rule_line_and_landed_carry_snapshot_byte_identical():
    engine, _ = drive(make_bars(12, pairs=many(3)), cb.CarryRules())
    assert tuple(engine.counts) == cb.COUNT_KEYS and not any(key in engine.counts for key in cb.IDLE_COUNT_KEYS)
    params = lv.load_carry_params(yaml.safe_load(CARRY_CONFIG.read_text(encoding="utf-8")), run_id="p26_carry_t15_econ10")
    assert params.rules.idle_tier is False and params.rules.idle_entry_ann_fund is None
    landed = (REPO_ROOT / "reports" / "carry" / "p26_carry_t15_econ10" / "config_snapshot.yaml").read_text(encoding="utf-8")
    block = landed.split("\nresolved:\n", 1)[1].split("\nacceptance:", 1)[0].rstrip("\n")
    rendered = yaml.safe_dump(lv.resolved_params(params), allow_unicode=True, sort_keys=False)
    assert block == "\n".join(("  " + line if line else line) for line in rendered.splitlines())  # 已入库快照逐字节复现
    assert not any(key in lv.resolved_params(params)["rules"] for key in cb.IDLE_RULE_KEYS)
    assert "机会型" not in lv.config_line(params)
    with_idle = dataclasses.replace(params, rules=cb.CarryRules(**IDLE))
    assert all(lv.resolved_params(with_idle)["rules"][key] == IDLE[key] for key in cb.IDLE_RULE_KEYS) and "机会型副档" in lv.config_line(with_idle)


def test_idle_switch_without_candidates_changes_nothing():
    bars = make_bars(12, pairs=many(3))
    off_engine, off_account = drive(bars, cb.CarryRules())
    on_engine, on_account = drive(bars, cb.CarryRules(**IDLE))
    assert [dict(row) for row in on_account.rows] == [dict(row) for row in off_account.rows]
    assert on_engine.fill_rows == off_engine.fill_rows and on_engine.trade_rows == off_engine.trade_rows
    assert {key: on_engine.counts[key] for key in cb.COUNT_KEYS} == {key: off_engine.counts[key] for key in cb.COUNT_KEYS}
    assert idle_counts(on_engine) == dict.fromkeys(cb.IDLE_COUNT_KEYS, 0)


# ======================================================================================
# 二、机会型副档的机制
# ======================================================================================
def test_low_leverage_lets_idle_pairs_in_up_to_the_idle_spot_cap():
    rules = cb.CarryRules(pair_spot_weight=0.09, max_total_spot_weight=0.45, **IDLE)
    engine, account = drive(world(), rules)
    # 第 8 小时：主档 P00 开 1 对（现货 9%）；机会型 P01 / P02 各 9% → 排队之后 27% 恰好等于封顶，放行；P03 会到 36% > 27%，记 n_idle_blocked_spot
    assert account.rows[8]["n_pairs"] == 3 and engine.counts["n_entry_signals"] == 1
    assert idle_counts(engine) == {"n_idle_entry_signals": 3, "n_idle_blocked_leverage": 0, "n_idle_blocked_spot": 1, "n_idle_opens": 2}
    assert account.rows[8]["spot_weight"] == pytest.approx(3 * 0.09 / account.rows[8]["equity"], rel=1e-12)
    assert 0.0 < account.current_perp_leverage() < 1.00  # 已持永续名义 ÷ 期货保证金权益（Classic）
    assert math.isclose(account.current_perp_leverage(), engine.perp_gross_notional() / account.futures_equity(), rel_tol=1e-15)
    off_engine, off_account = drive(world(), cb.CarryRules(pair_spot_weight=0.09, max_total_spot_weight=0.45))
    assert off_account.rows[8]["n_pairs"] == 1 and "n_idle_entry_signals" not in off_engine.counts  # 开关关闭：同一世界只开主档那 1 对


def test_high_account_leverage_blocks_every_idle_candidate():
    rules = cb.CarryRules(pair_spot_weight=0.09, max_total_spot_weight=0.45, **IDLE)
    engine, account = drive(world(), rules, leverage=1.5)
    assert account.rows[8]["n_pairs"] == 1  # 主档不受影响
    assert idle_counts(engine) == {"n_idle_entry_signals": 3, "n_idle_blocked_leverage": 3, "n_idle_blocked_spot": 0, "n_idle_opens": 0}
    edge_engine, edge_account = drive(world(), rules, leverage=1.0)  # 等于 1.00× 放行（<=）
    assert edge_account.rows[8]["n_pairs"] == 3 and idle_counts(edge_engine)["n_idle_opens"] == 2


def test_idle_switch_lowers_the_7d_exit_line_for_every_position():
    hours = np.arange(200)
    pools = {T0: ["X/USDT:USDT"]}

    def exit_time(ann_after: float, idle: bool) -> str:
        rules = cb.CarryRules(**(IDLE if idle else {}))
        result = cb.run_carry_backtest(make_bars(200, ann7=np.where(hours < 20, 0.30, ann_after)), pools, rules, cb.AccountParams(), COST)
        trade = result.trades.row(0, named=True)
        return f"{trade['exit_time'].isoformat()} {trade['exit_reason']}"

    assert exit_time(0.04, False) == f"{(T0 + 80 * HOUR).isoformat()} {cb.EXIT_SIGNAL}"  # 关闭：0.04 < 0.05，满 72 小时后的第一个决策点退出
    assert exit_time(0.04, True) == f"{(T0 + 200 * HOUR).isoformat()} open"  # 打开：0.04 ≥ 0.03 不退出，窗口末尾（第 200 小时）仍持有
    assert exit_time(0.02, True) == f"{(T0 + 80 * HOUR).isoformat()} {cb.EXIT_SIGNAL}"  # 打开：0.02 < 0.03 退出


def test_account_without_the_leverage_protocol_is_refused_clearly():
    engine = cb.CarryEngine(make_bars(12, pairs=many(2)), {T0: ["P00/USDT:USDT"]}, cb.CarryRules(**IDLE), cb.AccountParams(), COST)
    engine.account = SimpleNamespace(equity=lambda: 1.0, new_perp_room=lambda: 10.0)
    engine.on_hour_begin(T0)
    with pytest.raises(ValueError, match="current_perp_leverage"):
        engine.on_decided(T0, 8)


# ======================================================================================
# 三、账务恒等式
# ======================================================================================
def test_account_identity_holds_every_hour_with_the_idle_tier_on():

    engine, account = drive(world(160), cb.CarryRules(pair_spot_weight=0.09, max_total_spot_weight=0.45, **IDLE))
    ledger = pl.DataFrame(account.rows, schema=cb.ACCOUNT_LEDGER_SCHEMA)
    assert ledger.height == 160 and ledger["n_pairs"].max() >= 3
    np.testing.assert_array_equal(
        ledger["equity"].to_numpy(),
        ledger["usdt_cash"].to_numpy() + ledger["spot_mv"].to_numpy() + ledger["perp_upnl"].to_numpy(),
    )
    assert (ledger["futures_equity"] > 0).all() and engine.counts["n_idle_opens"] >= 2
    gross, futures, ratio = ledger["carry_perp_notional"].to_numpy(), ledger["futures_equity"].to_numpy(), ledger["margin_ratio"].to_numpy()
    held = gross > 0.0
    np.testing.assert_allclose(ratio[held], futures[held] / gross[held], rtol=1e-15)  # Classic：保证金率 = 期货保证金权益 ÷ 已持永续名义
    assert np.isnan(ratio[~held]).all()


# ======================================================================================
# 四、统一保证金只读参考 spot_collateral_ratio
# ======================================================================================
def test_spot_collateral_ratio_is_validated_and_popped_by_the_joint_layer():
    assert qp.check_spot_collateral_ratio(0) == 0.0 and qp.check_spot_collateral_ratio(0.75) == 0.75 and qp.check_spot_collateral_ratio(0.9) == 0.9
    for bad in (-0.1, 0.91, float("nan"), True, "0.75", None):
        with pytest.raises(ValueError):
            qp.check_spot_collateral_ratio(bad)
    cfg = {"carry": {"account": {"initial_equity": 1.0, "spot_collateral_ratio": 0.75}}, "cost": {}}
    stripped, ratio = q27.pop_phase27_keys(cfg)
    assert ratio == 0.75 and "spot_collateral_ratio" not in stripped["carry"]["account"] and cfg["carry"]["account"]["spot_collateral_ratio"] == 0.75
    stripped, ratio = q27.pop_phase27_keys({"carry": {"account": {"initial_equity": 1.0}}})
    assert ratio == 0.0 and stripped == {"carry": {"account": {"initial_equity": 1.0}}}
    with pytest.raises(ValueError):
        q27.pop_phase27_keys({"carry": {"account": {"spot_collateral_ratio": 1.5}}})
    with pytest.raises(ValueError):
        q27.pop_phase27_keys({"carry": {"account": {"spot_collateral_ratio": -0.1}}})


def test_landed_phase26_joint_config_parses_to_classic_and_its_snapshot_is_unchanged():
    cfg = yaml.safe_load(JOINT_CONFIG.read_text(encoding="utf-8"))
    landed_text = (REPO_ROOT / "reports" / "joint" / "p26_q3_carry" / "config_snapshot.yaml").read_text(encoding="utf-8")
    landed = yaml.safe_load(landed_text)
    run_id = str(landed["resolved"]["cta"]["run_id"]).removesuffix("_cta")  # 落盘时的运行名带时刻后缀；按同一个名字重渲染
    params = qd.load_quad_params(cfg, run_id=run_id)
    assert params.spot_collateral_ratio == 0.0 and "spot_collateral_ratio" not in landed["resolved"]
    assert qd.snapshot(cfg, params) == landed_text  # Classic：已入库快照逐字节复现
    variant = yaml.safe_load(JOINT_CONFIG.read_text(encoding="utf-8"))
    variant["carry"]["account"]["spot_collateral_ratio"] = 0.75
    on_params = qd.load_quad_params(variant, run_id=run_id)
    assert on_params.spot_collateral_ratio == 0.75
    resolved = yaml.safe_load(qd.snapshot(variant, on_params))["resolved"]
    assert resolved["spot_collateral_ratio"] == 0.75 and "spot_collateral_ratio" not in resolved["carry"]["account"]  # 顶层登记，不进 Carry 的账户段


def test_tri_pillar_config_refuses_the_spot_collateral_key():
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "portfolio" / "p23_ref_t3_dev.yaml").read_text(encoding="utf-8"))
    cfg["carry"]["account"]["spot_collateral_ratio"] = 0.75
    with pytest.raises(ValueError):
        tq.load_tri_params(cfg)


def test_quad_account_futures_equity_leverage_and_room_follow_the_collateral_ratio():
    classic = watching_account()
    unified = watching_account(spot_collateral_ratio=0.75)
    assert classic.spot_collateral_ratio == 0.0 and classic.futures_equity() == 1.0
    assert unified.futures_equity() == pytest.approx(1.0 + 0.75 * 0.40)
    assert classic.current_perp_leverage() == pytest.approx((0.45 + 0.10) / 1.0)
    assert unified.current_perp_leverage() == pytest.approx((0.45 + 0.10) / 1.30)
    cost = cb.CarryCost()
    worst = min(cb.CarryRules().entry_basis_min, 0.0)
    assert unified.new_perp_room() == cb.perp_room(1.30, 0.45, 0.10, 2.2, cost, worst, 0.75)
    assert classic.new_perp_room() == cb.perp_room(1.0, 0.45, 0.10, 2.2, cost, worst)
    assert classic.new_perp_room() < unified.new_perp_room()
    broke = watching_account()
    broke.usdt_cash = -1.0  # 期货保证金权益不为正：杠杆记 inf
    assert broke.current_perp_leverage() == math.inf
    with pytest.raises(ValueError):
        qp.check_spot_collateral_ratio(0.95)


def test_cap_factor_reserves_only_the_unpledged_part_of_pending_spot():
    account = watching_account(spot_collateral_ratio=0.75)
    account.carry.pending_opens = [SimpleNamespace(weight=0.09, equity_at_entry=1.0)]  # 排队中的 Carry 新开：现货 0.09
    leg = SimpleNamespace(cost=SimpleNamespace(fee_one_way=FEE))
    plan = qp.CapPlan(fixed_gross=0.0, new_gross=2.5, fixed_traded=0.0, new_traded=2.5)  # 足够大的新开：缩减系数落在 (0, 1)
    got = account.cap_factor(leg, plan)
    leverage, cost = 2.2, account.carry.cost
    others = 0.45 + 0.09 + 0.10  # Carry 已持 + 排队 + OI 已持
    reserved = 0.09 * (1.0 - 0.75 + cost.spot_one_way + cost.fee_perp_one_way)
    room = leverage * (account.futures_equity() - reserved) - others
    assert got == pytest.approx(min(1.0, max(0.0, room / (2.5 + leverage * FEE * 2.5))), rel=1e-15) and 0.0 < got < 1.0
    classic = watching_account()
    classic.carry.pending_opens = list(account.carry.pending_opens)
    classic_reserved = 0.09 * (1.0 + cost.spot_one_way + cost.fee_perp_one_way)
    classic_room = leverage * (classic.futures_equity() - classic_reserved) - others
    assert classic.cap_factor(leg, plan) == pytest.approx(classic_room / (2.5 + leverage * FEE * 2.5), rel=1e-15)
    assert classic.cap_factor(leg, plan) < got  # 质押折算让排队中的 Carry 新开少占用期货保证金权益 → AI 腿额度更大


def test_joint_replay_books_the_collateral_in_the_ledger_and_classic_is_identical():
    inputs, make_leg = hand_world()
    base = run_hand(inputs, make_leg())
    classic = run_hand(inputs, make_leg(), spot_collateral_ratio=0.0)
    assert_identical(classic.ledger, base.ledger)
    unified = run_hand(inputs, make_leg(), spot_collateral_ratio=0.75)
    ledger = unified.ledger
    np.testing.assert_allclose(
        ledger["futures_equity"].to_numpy(), ledger["usdt_cash"].to_numpy() + ledger["perp_upnl"].to_numpy() + 0.75 * ledger["spot_mv"].to_numpy(), rtol=0.0, atol=1e-15
    )
    assert ledger.height == base.ledger.height and (ledger["spot_mv"] > 0.0).any()
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert max(check.values()) <= a0.RECONSTRUCTION_TOL  # 总权益与四支柱归因恒等式都不因质押折算改变
    gross, futures, ratio = ledger["perp_gross_notional"].to_numpy(), ledger["futures_equity"].to_numpy(), ledger["margin_ratio"].to_numpy()
    held = gross > 0.0
    np.testing.assert_allclose(ratio[held], futures[held] / gross[held], rtol=1e-15)
    assert np.isnan(ratio[~held]).all()
    with pytest.raises(ValueError):
        run_hand(inputs, make_leg(), spot_collateral_ratio=1.0)


def test_quad_params_and_summary_register_the_ratio_only_when_on():
    cfg = yaml.safe_load(JOINT_CONFIG.read_text(encoding="utf-8"))
    base_params = qd.load_quad_params(cfg)
    assert base_params.spot_collateral_ratio == 0.0 and "统一保证金" not in qd.config_line(base_params)
    cfg["carry"]["account"]["spot_collateral_ratio"] = 0.75
    on_params = qd.load_quad_params(cfg)
    assert on_params.spot_collateral_ratio == 0.75 and "统一保证金现货质押折算 75%" in qd.config_line(on_params)
    assert qd.config_line(base_params).count("统一保证金") == 0


# ======================================================================================
# 五、K_CARRY_IDLE 的纯函数
# ======================================================================================
def fake_summary(run_id: str, sharpes=(2.40, 2.50, 2.60), totals=(1.50, 1.50, 1.50), drawdowns=(-0.10, -0.10, -0.10), caps: int = 34) -> dict:
    units = ("g1", "g2", "g3")

    def block(sharpe: float, total: float, drawdown: float) -> dict:
        return {"metrics": {"sharpe": sharpe, "total_return": total, "max_drawdown": drawdown, "ann_return": 0.40}, "ai_leg": {"cap": {"n_cap_decisions": caps}}}

    groups = {unit: {"levels": {q27.BASE_TAG: block(sharpes[k], totals[k], drawdowns[k])}} for k, unit in enumerate(units)}

    def agg(key: str) -> dict:
        return {"median": float(np.median([groups[unit]["levels"][q27.BASE_TAG]["metrics"][key] for unit in units]))}

    return {
        "run_id": run_id, "units": list(units), "median_unit": "g1", "groups": groups,
        "aggregate": {"levels": {q27.BASE_TAG: {key: agg(key) for key in ("sharpe", "total_return", "max_drawdown", "ann_return")}}},
    }


def test_carry_idle_trigger_decides_each_registered_branch():
    matrix = q27.load_matrix27(REPO_ROOT)
    passing = q27.carry_idle_trigger(fake_summary("p27_q3_carry_idle"), fake_summary("p27_q3_carry_idle_5y", caps=34), matrix)
    assert passing["passed"] is True and all(passing["checks"].values())
    assert passing["recent"]["via_return"] is True and passing["recent"]["via_drawdown"] is True
    by_drawdown_only = q27.carry_idle_trigger(
        fake_summary("p27_q3_carry_idle", totals=(1.30, 1.40, 1.40), drawdowns=(-0.10, -0.10, -0.10)), fake_summary("p27_q3_carry_idle_5y"), matrix
    )
    assert by_drawdown_only["passed"] is True and by_drawdown_only["recent"]["via_return"] is False and by_drawdown_only["recent"]["via_drawdown"] is True
    flat_sharpe = q27.carry_idle_trigger(
        fake_summary("p27_q3_carry_idle", sharpes=(2.309, 2.309, 2.309), totals=(1.50, 1.50, 1.50)), fake_summary("p27_q3_carry_idle_5y"), matrix
    )
    assert flat_sharpe["passed"] is False and flat_sharpe["checks"]["recent_sharpe_strictly_above"] is False and flat_sharpe["recent"]["via_drawdown"] is True
    worse_both = q27.carry_idle_trigger(
        fake_summary("p27_q3_carry_idle", totals=(1.30, 1.30, 1.30), drawdowns=(-0.12, -0.12, -0.12)), fake_summary("p27_q3_carry_idle_5y"), matrix
    )
    assert worse_both["checks"]["recent_return_or_mdd"] is False and worse_both["passed"] is False
    too_many_caps = q27.carry_idle_trigger(fake_summary("p27_q3_carry_idle"), fake_summary("p27_q3_carry_idle_5y", caps=65), matrix)
    assert too_many_caps["checks"]["five_year_cap_decisions_below"] is False and too_many_caps["passed"] is False
    weak_five_year = q27.carry_idle_trigger(fake_summary("p27_q3_carry_idle"), fake_summary("p27_q3_carry_idle_5y", sharpes=(1.99, 1.99, 1.99)), matrix)
    assert weak_five_year["checks"]["five_year_sharpe_min"] is False and weak_five_year["passed"] is False
    with pytest.raises(ValueError, match="必须是"):
        q27.carry_idle_trigger(fake_summary("p26_q3_carry"), fake_summary("p27_q3_carry_idle_5y"), matrix)
    with pytest.raises(ValueError, match="不符"):
        broken = fake_summary("p27_q3_carry_idle")
        broken["aggregate"]["levels"][q27.BASE_TAG]["sharpe"]["median"] = 9.0
        q27.carry_idle_trigger(broken, fake_summary("p27_q3_carry_idle_5y"), matrix)


# ======================================================================================
# 六、编排冒烟：副档 / 质押折算各自端到端跑通（合成行情；只写 outputs/，不写 reports/）
# ======================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("name", ["p27_q3_carry_idle", "p27_q3_carry_pm75_ro"])
def test_smoke_runs_the_track3_configs_end_to_end_and_never_writes_reports(tmp_path, name: str):
    cfg = redirected(REPO_ROOT / "configs" / "joint" / f"{name}.yaml", tmp_path)
    summary = qd.run_phase12a_quad(cfg, smoke=True, run_id=f"{name}_smoke", console=ov.make_quiet_console())
    assert summary["smoke"] and summary["run_id"] == f"{name}_smoke" and summary["stage"] == qd.STAGE_P27
    assert summary["units"] == ["g1", "g2", "g3"] and summary["ai"] is not None
    snapshot = yaml.safe_load((tmp_path / "outputs" / f"{name}_smoke" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    if name == "p27_q3_carry_idle":
        assert snapshot["resolved"]["carry"]["rules"]["idle_entry_ann_fund"] == 0.10 and "spot_collateral_ratio" not in snapshot["resolved"]
        assert "spot_collateral_ratio" not in summary and "统一保证金" not in summary["config_line"]
        assert "闲置保证金机会型副档" in summary["config_line"]
    else:
        assert snapshot["resolved"]["spot_collateral_ratio"] == 0.75 and "spot_collateral_ratio" not in snapshot["resolved"]["carry"]["account"]
        assert summary["spot_collateral_ratio"] == {
            "ratio": 0.75, "read_only_reference": True, "rule": summary["spot_collateral_ratio"]["rule"],
        }
        assert "统一保证金现货质押折算 75%" in summary["config_line"] and "机会型副档" not in summary["config_line"]
    for unit in summary["units"]:
        for block in summary["groups"][unit]["levels"].values():
            assert block["account"]["max_attribution_error"] <= 1e-9  # 质押折算不改变总权益与四支柱归因恒等式
    assert not (tmp_path / "reports").exists()
