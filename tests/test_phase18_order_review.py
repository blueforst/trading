"""阶段十八 P0 · 订单复核与主动调仓日历（docs/PHASE18_REGISTER.md 第 2 / 3 节；docs/TASK_BRIEF_PHASE18_EXPOSURE_AND_LOW_TURNOVER.md 第 2 / 4 节）。

一、``trading.order_risk_review`` / ``decision_stride_days`` / ``decision_day_phase`` 默认关闭、字段位置与取值校验；关闭时账本 / 成交 / 决策追踪
    与改动前的黄金摘要逐字节相同（``tests/test_phase17_eng_fix.py`` 的黄金摘要照旧全部通过）；
二、任务书的四种合成场景 × 两种旧死区设置共 8 例在开关打开时全部合规；兼容模式保留任务书的失败样例（``phase17_exposure_repro.py --check`` 返回 1）；
三、订单复核的规则（纯函数 ``order_review.review_orders``）：受保护动作不动、先压缩加重违规的新增（反手拆成平旧腿 + 新腿）、再让可成交仓位做
    必要减仓（``risk_reduce``）、冻结仓位导致无解时只禁止加重风险；合约遍历顺序不影响结论；
四、完整逐小时回放：保留仓位合计超限时的必要减仓、冻结仓位的两种结局、顺延旧单、跨月退池、组合缩放、只读敞口追踪的四项组合；
五、联合统一账户层：订单复核与 2.2× 硬约束的 ``_apply_cap()`` 协同无冲突；
六、主动调仓日历：锚点与相位、跳过日照常做风险控制 / 退池 / 资金费 / 强平、基准档的相位敏感性写进重放结果。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase10_ai_r15 as T10
from src.config import REPO_ROOT, load_config
from src.indep_ai import backtester as bt
from src.indep_ai import order_review as orv
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import turnover as tv
from src.indep_ai import universe as un
from src.indep_ai.order_review import review_orders
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
START = dt.datetime(2021, 3, 1, tzinfo=dt.timezone.utc)  # 与 REBALANCE_ANCHOR 同一天：第 48 小时 = 2021-03-03 00:00 UTC
DECISION = 48
CAP, GROSS = 0.20, 1.00
EXIT_KINDS, EXIT_LABEL = (bt.EXIT, bt.EXIT_FLIP, bt.EXIT_POOL), bt.EXIT


def rules(**switches: object) -> bt.TradingRules:
    """C0-seq 的交易规则（p17_db_c0_seq.yaml：缩放后死区已开）再换上给定的开关。"""
    base = ai.load_params(yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))).rules
    return dataclasses.replace(base, **switches)


def make_dense(n: int = 20, hours: int = 240, invalid: tuple[tuple[int, int], ...] = ()) -> un.DensePanel:
    """价格恒为 1、资金费为零的合成稠密面板；``invalid`` 是缺线的 ``(合约, 小时)``。"""
    shape = (n, hours)
    arrays = {name: np.ones(shape) for name in ("open", "high", "low", "close")}
    valid = np.ones(shape, dtype=bool)
    for j, hour in invalid:
        for array in arrays.values():
            array[j, hour] = np.nan
        valid[j, hour] = False
    return un.DensePanel(
        symbols=tuple(f"S{k:02d}/USDT:USDT" for k in range(n)), start=START, **arrays, quote_volume=np.zeros(shape),
        taker_buy_quote_volume=np.zeros(shape), funding_rate=np.zeros(shape), valid=valid,
    )


def make_pools(dense: un.DensePanel, end: dt.datetime, members: dict[dt.datetime, list[str]] | None = None) -> dict[dt.datetime, list[str]]:
    """窗口内每个月初的币池：缺省全部合约；``members`` 给出某个月初之后的成员（之后的月份沿用最近一次给出的一组）。"""
    pools: dict[dt.datetime, list[str]] = {}
    current = list(dense.symbols)
    for stamp in un.month_starts(dense.start, end):
        current = (members or {}).get(stamp, current)
        pools[stamp] = list(current)
    return pools


def make_predictions(dense: un.DensePanel, hour: int, scores: dict[int, float], sigma: float = 0.02) -> bt.Predictions:
    return bt.Predictions(
        np.full(len(scores), hour, dtype=np.int64), np.asarray(list(scores), dtype=np.int64), np.asarray(list(scores.values()), dtype=np.float64),
        np.full(len(scores), sigma, dtype=np.float64),
    )


def held(n: int, weight: float, price: float = 1.0) -> dict[int, bt._Pos]:
    """``n`` 个合约各持有 ``weight``（占权益 1 的权重），平均成本等于现价。"""
    return {j: bt._Pos(qty=weight / price, avg_cost=price, last_price=price, w_cur=weight) for j in range(n)}


def no_predictions() -> bt.Predictions:
    return bt.Predictions(np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float64), np.array([], dtype=np.float64))


def run(dense, pools, preds, trading, *, start: int, end: int, init_state=None, exposure=False) -> bt.BacktestResult:
    trace = bt.ExposureTrace() if exposure else None
    return bt.run_backtest(
        dense, pools, preds, trading, bt.CostSpec(0.0008, 0.0008), start=dense.time_of(start), end=dense.time_of(end), init_state=init_state,
        exposure_trace=trace,
    )


def review(plan, retained, pending=None, frozen=(), net_cap: float | None = CAP, gross_cap: float = GROSS):
    """:func:`review_orders` 的测试入口；``retained`` 的值可以是权重，也可以是 :class:`bt._Pos`。"""
    weights = {j: (pos.qty * pos.last_price if isinstance(pos, bt._Pos) else pos) for j, pos in retained.items()}
    return review_orders(
        plan, retained=weights, pending=pending or {}, frozen=frozen, net_cap=net_cap, gross_cap=gross_cap, exit_kinds=EXIT_KINDS, exit_label=EXIT_LABEL,
    )


# ======================================================================================
# 一、默认关闭、字段位置、取值校验、快照与配置行
# ======================================================================================
def test_switches_default_off_and_sit_before_deadband_post_scale():
    base = bt.TradingRules()
    assert (base.order_risk_review, base.decision_stride_days, base.decision_day_phase) == (False, 1, 0) and not base.phase18
    assert bt.PHASE18_TRADING_KEYS == ("order_risk_review", "decision_stride_days", "decision_day_phase")
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names.index("order_risk_review") == names.index("deadband_post_scale") - 3  # 任务书 / CS 规格：放在 deadband_post_scale 之前
    assert names[names.index("deadband_post_scale"):] == [  # 旧键的相对位置与数量全部不变
        "deadband_post_scale", "no_reversal", "calibration", "crash_guard", "funding_filter_24h_cap", "signal_mode", "weight_state_mode",
        "net_exposure_cap", "portfolio_vol_target_ann", "portfolio_vol_lookback_days", "portfolio_vol_min_days", "portfolio_vol_scale_min",
        "portfolio_vol_scale_max",
    ]
    assert bt.TradingRules(order_risk_review=True, decision_stride_days=3, signal_mode=bt.CS_DEMEAN, decision_hours=24).phase18
    with pytest.raises(ValueError, match="order_risk_review"):
        bt.TradingRules(order_risk_review=True)  # 阶段九原映射上没有账户级约束，复核无从谈起
    with pytest.raises(ValueError, match="decision_stride_days"):
        bt.TradingRules(decision_stride_days=0)
    with pytest.raises(ValueError, match="decision_stride_days"):
        bt.TradingRules(decision_stride_days=3, signal_mode=bt.CS_DEMEAN, decision_hours=4)  # 多日步长只配 24H 决策时钟
    with pytest.raises(ValueError, match="decision_day_phase"):
        bt.TradingRules(decision_stride_days=3, decision_day_phase=3)
    with pytest.raises(ValueError, match="decision_day_phase"):
        bt.TradingRules(decision_day_phase=1)  # 相位必须落在 [0, stride) 内
    assert bt.TradingRules(decision_stride_days=3, decision_day_phase=2, signal_mode=bt.CS_DEMEAN, decision_hours=24).phase18


def test_undeclared_switches_stay_out_of_snapshot_config_line_and_fingerprint():
    cfg = yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.load_params(cfg)
    document = yaml.safe_load(ai.snapshot(cfg, params))
    for key in bt.PHASE18_TRADING_KEYS:
        assert key not in document["resolved"]["trading"] and key not in document["config"].get("trading", {})  # 未声明的键不进快照
    assert "订单复核" not in params.config_line() and "主动调仓日历" not in params.config_line()
    on = ai.load_params({**cfg, "trading": {**cfg["trading"], "order_risk_review": True, "decision_stride_days": 3, "decision_day_phase": 1}})
    resolved = yaml.safe_load(ai.snapshot({**cfg, "trading": {**cfg["trading"], "order_risk_review": True, "decision_stride_days": 3, "decision_day_phase": 1}}, on))["resolved"]
    assert (resolved["trading"]["order_risk_review"], resolved["trading"]["decision_stride_days"], resolved["trading"]["decision_day_phase"]) == (True, 3, 1)
    line = on.config_line()
    assert "订单复核" in line and "主动调仓日历" in line and bt.REBALANCE_ANCHOR.isoformat() in line


def test_compatibility_mode_keeps_the_task_brief_failures():
    """``phase17_exposure_repro.py --check`` 在兼容模式（订单复核关闭）必须照旧返回 1，并且逐项复现任务书的数字。"""
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "phase17_exposure_repro.py", "--check"], capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT,
                          env={**__import__("os").environ, "PYTHONUTF8": "1"})
    assert done.returncode == 1 and "对不上" not in done.stderr
    for text in ("20.000%", "21.500%（突破）", "100.000%", "101.500%（突破）", "22.821%（突破）", "8 例中突破上限的 5 例"):
        assert text in done.stdout, text
    fixed = subprocess.run([sys.executable, "phase17_exposure_repro.py", "--review"], capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT,
                           env={**__import__("os").environ, "PYTHONUTF8": "1"})
    assert fixed.returncode == 0 and "8 例中突破上限的 0 例" in fixed.stdout


# ======================================================================================
# 二、任务书的四种合成场景 × 两种旧死区设置：订单复核打开时 8 例全部合规
# ======================================================================================
SCENARIOS = {  # 名称 → (空头, 总名义用例, 首币波动率)
    "多头净敞口": (False, False, 0.02), "空头净敞口": (True, False, 0.02), "多空组合总名义": (False, True, 0.02), "已持有合约触发 HOLD": (False, False, 0.025),
}


def synthetic_world(name: str):
    """任务书的合成世界：首币持仓 ±11.5%，前两币信号 +0.003、其余 18 币平分 −0.006（空头翻转；总名义用例五正五负）。"""
    short, gross_case, first_sigma = SCENARIOS[name]
    dense = make_dense()
    scores = ({**{j: (0.003 if j < 5 else -0.003) for j in range(10)}, **{j: 0.0 for j in range(10, 20)}} if gross_case
              else {**{0: 0.003, 1: 0.003}, **{j: -0.006 for j in range(2, 20)}})
    if short:
        scores = {j: -value for j, value in scores.items()}
    sigma = {j: (first_sigma if j == 0 else 0.02) for j in range(20)}
    preds = bt.Predictions(np.full(20, DECISION, dtype=np.int64), np.arange(20, dtype=np.int64), np.asarray(list(scores.values())),
                           np.asarray([sigma[j] for j in range(20)]))
    position = {0: bt._Pos(qty=-0.115 if short else 0.115, avg_cost=1.0, last_price=1.0, w_cur=-0.115 if short else 0.115)}
    return dense, preds, position


@pytest.mark.parametrize("post_scale", [False, True], ids=["旧死区", "缩放后死区"])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_order_review_makes_all_eight_synthetic_cases_compliant(name: str, post_scale: bool):
    dense, preds, position = synthetic_world(name)
    pools = make_pools(dense, dense.time_of(DECISION + 23))
    state = bt.BacktestState({0: dataclasses.replace(position[0])}, {}, 1.0, ())
    trading = rules(order_risk_review=True, deadband_post_scale=post_scale)
    result = run(dense, pools, preds, trading, start=DECISION, end=DECISION, init_state=state, exposure=True)
    net, gross = result.exposure.decisions[0]["eff_net"], result.exposure.decisions[0]["eff_gross"]
    assert abs(net) <= CAP + 1e-12 and gross <= GROSS + 1e-12  # 决策价上的有效订单组合合规
    assert result.review["n_eff_breach"] == 0 and result.review["n_infeasible"] == 0
    # 成交后同样合规（只差手续费造成的分母变化：权益按成交名义 × 0.08% 略降，权重同比例略升，总名义用例约 +7 bps）
    assert abs(result.exposure.decisions[0]["post_net"]) <= CAP * (1 + 2e-3) and result.exposure.decisions[0]["post_gross"] <= GROSS * (1 + 2e-3)
    # 没有打开复核时：旧死区下前三个场景合规、HOLD 场景突破；缩放后死区下四个场景全部突破（任务书的表）
    leak = run(dense, pools, preds, rules(order_risk_review=False, deadband_post_scale=post_scale), start=DECISION, end=DECISION, init_state=state, exposure=True)
    broken = abs(leak.exposure.decisions[0]["eff_net"]) > CAP + 1e-12 or leak.exposure.decisions[0]["eff_gross"] > GROSS + 1e-12
    assert broken == (post_scale or name == "已持有合约触发 HOLD")
    assert result.review["n_pre_breach"] == int(broken) and result.review["n_review_forced"] == 0  # 加重违规的新增压一压就够：不需要穿过死区
    if name == "多空组合总名义":  # 九笔（缩放后死区：首币被抑制的 resize 不发）或十笔新开全部等比压缩，保留仓位不动
        assert result.review["n_review_compressed"] == (9 if post_scale else 0) and result.counts["n_risk_reduce"] == 0
    else:
        assert result.review["n_review_compressed"] == int(broken) and result.counts["n_risk_reduce"] == 0
    if name == "多头净敞口" and post_scale:  # 任务书给的两种修法之一：第二只限制在 8.5%
        orders = {row["symbol"]: row for row in result.exposure.frames()["contracts"].to_dicts() if row["order"] is not None}
        assert sorted(round(row["order_w"], 6) for row in orders.values()) == [0.085] and orders["S01/USDT:USDT"]["order"] == bt.OPEN
        assert orders["S01/USDT:USDT"]["note"] == orv.COMPRESSED
        first_coin = next(row for row in result.exposure.frames()["contracts"].to_dicts() if row["symbol"] == "S00/USDT:USDT")
        assert first_coin["pre_label"] is None and first_coin["eff_w"] == pytest.approx(0.115, abs=1e-12)  # 被抑制的 resize 不发，保留 11.5%


# ======================================================================================
# 三、复核规则（纯函数）
# ======================================================================================
def test_rule_compression_touches_only_the_aggravating_additions():
    items, info = review({1: (bt.OPEN, 0.10)}, {0: 0.115, 1: 0.0})
    assert items[1].label == bt.OPEN and items[1].weight == pytest.approx(0.085, abs=1e-12) and items[1].note == orv.COMPRESSED
    assert items[0].label is None and items[0].effective == 0.115  # 保留仓位不动
    assert info["before"]["net"] == pytest.approx(0.215) and info["after"] == {"net": pytest.approx(CAP, abs=1e-12), "gross": pytest.approx(CAP, abs=1e-12)}
    assert (info["n_review_compressed"], info["n_review_cut"], info["n_review_forced"], info["infeasible"]) == (1, 0, 0, False)
    items, _ = review({1: (bt.OPEN, -0.10)}, {0: -0.115, 1: 0.0})  # 空头对称
    assert items[1].weight == pytest.approx(-0.085, abs=1e-12) and items[1].note == orv.COMPRESSED


def test_rule_gross_scales_every_addition_and_keeps_the_other_side_untouched_for_net():
    plan = {j: (bt.OPEN, 0.10 if j < 5 else -0.10) for j in range(1, 10)}  # 保留的 11.5% + 9 笔各 10% = 101.5%
    items, info = review(plan, {0: 0.115, **{j: 0.0 for j in range(1, 10)}})
    assert all(abs(items[j].weight) == pytest.approx(0.10 - 0.015 / 9, abs=1e-12) for j in range(1, 10)) and items[0].label is None
    assert info["after"]["gross"] == pytest.approx(GROSS, abs=1e-12)
    items, info = review({1: (bt.OPEN, -0.10)}, {0: 0.35, 1: 0.0})  # 保留的多头自己就超限：不靠扩大空头抵消，只减多头
    assert items[1].weight == -0.10 and items[1].note is None
    assert items[0].label == orv.RISK_REDUCE and items[0].weight == pytest.approx(0.30, abs=1e-12) and items[0].note == orv.FORCED
    assert info["n_review_forced"] == 1 and info["after"]["net"] == pytest.approx(CAP, abs=1e-12)


def test_rule_reverse_is_split_into_old_leg_and_new_leg():
    # A 持空 −0.10 反手做多 +0.15，B 空仓开多 +0.10：新增 0.25，超限 0.05 → 等比压到 0.8
    items, info = review({0: (bt.REVERSE, 0.15), 1: (bt.OPEN, 0.10)}, {0: -0.10, 1: 0.0})
    assert items[0].label == bt.REVERSE and items[0].weight == pytest.approx(0.12, abs=1e-12) and items[1].weight == pytest.approx(0.08, abs=1e-12)
    # 另有两个 25% 的多头保留仓位：新增合计 25% 压到 0 也不够（超限 55%）→ 反手降级为只平旧仓、开仓撤销、保留仓位做必要减仓
    items, info = review({0: (bt.REVERSE, 0.15), 1: (bt.OPEN, 0.10)}, {0: -0.10, 1: 0.0, 2: 0.25, 3: 0.25})
    assert items[0].label == EXIT_LABEL and items[0].weight == 0.0 and items[0].note == orv.CUT  # 旧腿照常平掉
    assert items[1].label is None and items[1].note == orv.CUT
    assert [items[j].label for j in (2, 3)] == [orv.RISK_REDUCE] * 2 and items[2].weight == pytest.approx(0.10, abs=1e-12)
    assert (info["n_review_cut"], info["n_review_forced"]) == (2, 2) and info["after"]["net"] == pytest.approx(CAP, abs=1e-12)


def test_rule_protected_actions_are_never_rewritten():
    plan = {0: (bt.EXIT_POOL, 0.0), 1: (bt.EXIT, 0.0), 2: (bt.RESIZE, 0.08), 3: (bt.OPEN, 0.10)}
    items, info = review(plan, {0: 0.10, 1: 0.10, 2: 0.12, 3: 0.0})
    assert items[0].label == bt.EXIT_POOL and items[1].label == bt.EXIT and items[2].label == bt.RESIZE and items[2].weight == 0.08  # 退池 / 平仓 / 同向减仓原样
    assert items[3].label == bt.OPEN and info["n_review_compressed"] == 0  # 净敞口 −0.02 + 0.10 = 0.08，不需要压
    assert info["before"] == info["after"]


def test_rule_frozen_positions_are_left_alone_and_mark_infeasible():
    items, info = review({}, {**held(7, 0.05)}, frozen={0})  # 冻结 0.05 + 可成交 0.30：只减可成交的六个
    assert items[0].label is None and items[0].effective == 0.05 and items[0].note is None
    assert all(items[j].label == orv.RISK_REDUCE and items[j].weight == pytest.approx(0.025, abs=1e-12) for j in range(1, 7))
    assert info["n_review_forced"] == 6 and info["after"]["net"] == pytest.approx(CAP, abs=1e-12) and not info["infeasible"]
    retained = {**held(7, 0.05), 0: bt._Pos(qty=0.25, avg_cost=1.0, last_price=1.0, w_cur=0.25)}
    items, info = review({7: (bt.OPEN, 0.10)}, retained, frozen={0})  # 冻结 0.25 自己就超限：禁止新增、不做部分减仓
    assert items[7].label is None and items[7].note == orv.CUT and all(items[j].label is None for j in range(7))
    assert info["infeasible"] and info["reasons"] == ["net"] and info["n_review_frozen"] == 1 and info["n_review_forced"] == 0
    assert info["frozen"]["net"] == 0.25 and info["after"]["net"] == pytest.approx(0.55)


def test_rule_deferred_old_orders_count_once_and_can_be_compressed_or_cancelled():
    items, info = review({1: (bt.OPEN, 0.10)}, {0: 0.115, 1: 0.0, 2: 0.0}, pending={2: (bt.OPEN, 0.10)}, frozen={2})
    assert items[2].label == bt.OPEN and not items[2].carried  # 顺延旧单按合约净额计一次：与本次新开一起被压缩
    assert items[1].weight == pytest.approx(0.0425, abs=1e-12) and items[2].weight == pytest.approx(0.0425, abs=1e-12) and items[2].note == orv.COMPRESSED
    assert info["after"]["net"] == pytest.approx(CAP, abs=1e-12)
    items, info = review({}, {0: 0.05, 2: 0.0, 3: 0.05}, pending={2: (bt.OPEN, 0.10), 3: (bt.EXIT_POOL, 0.0)}, frozen={2})
    assert items[2].carried and items[2].label == bt.OPEN and items[2].weight == 0.10 and items[2].note is None  # 不超限：旧单原样留着
    assert items[3].carried and items[3].label == bt.EXIT_POOL and info["n_review_compressed"] == 0
    items, info = review({1: (bt.OPEN, 0.10)}, {0: 0.30, 1: 0.0, 2: 0.0}, pending={2: (bt.OPEN, 0.10)}, frozen={2})
    assert items[2].label is None and items[2].cancel and items[2].note == orv.CUT  # 新增压到 0 也不够：撤销旧的开仓单，保留的 30% 做必要减仓
    assert items[1].label is None and items[0].label == orv.RISK_REDUCE and items[0].weight == pytest.approx(CAP, abs=1e-12)
    assert (info["n_review_cut"], info["n_review_forced"]) == (2, 1)


def test_rule_result_does_not_depend_on_traversal_order():
    plan = {0: (bt.REVERSE, 0.15), 1: (bt.OPEN, 0.10), 2: (bt.OPEN, -0.05), 3: (bt.RESIZE, 0.09)}
    retained = {0: -0.10, 1: 0.0, 2: 0.0, 3: 0.06, 4: 0.19, 5: 0.12, 6: 0.0}
    forward = review(plan, retained, frozen={5})
    backward = review(dict(reversed(list(plan.items()))), dict(reversed(list(retained.items()))), frozen={5})
    assert backward == forward  # dict 的相等比较不看键的插入顺序
    assert forward[1]["after"]["net"] == pytest.approx(CAP, abs=1e-12) and forward[1]["after"]["gross"] <= GROSS + 1e-12
    assert [forward[0][j].label for j in (0, 1, 3)] == [EXIT_LABEL, None, orv.RISK_REDUCE] and forward[0][0].note == orv.CUT  # 反手降级、开仓与加仓撤销
    assert [forward[0][j].label for j in (2, 4, 6)] == [bt.OPEN, orv.RISK_REDUCE, None] and forward[0][5].label is None  # 反向一侧不动、冻结的 5 号不动
    assert forward[0][2].weight == -0.05 and forward[0][5].weight == 0.12 and forward[0][5].effective == 0.12


def test_rule_without_net_cap_only_checks_gross():
    items, info = review({j: (bt.OPEN, 0.25) for j in range(5)}, {j: 0.0 for j in range(5)}, net_cap=None)
    assert info["net_cap"] is None and all(items[j].weight == pytest.approx(0.20, abs=1e-12) for j in range(5)) and info["after"]["gross"] == pytest.approx(1.0, abs=1e-12)

# ======================================================================================
# 四、完整逐小时回放
# ======================================================================================
def test_kept_positions_over_the_cap_together_get_necessary_reductions():
    """7 个各 5% 的保留仓位合计 35%：账户级上限把目标缩到各 2.86%，每个都在 3 个百分点的死区以内 → 原路径一笔都不发（目标净敞口 20%、
    实际 35%）；订单复核让它们做必要减仓，成交动作 risk_reduce、费用单独标记，有效订单组合回到 20%。"""
    dense, pools = make_dense(), None
    pools = make_pools(dense, dense.time_of(DECISION + 23))
    state = lambda: bt.BacktestState(held(7, 0.05), {}, 1.0, ())  # noqa: E731
    off = run(dense, pools, no_predictions(), rules(order_risk_review=False), start=DECISION, end=DECISION + 23, init_state=state(), exposure=True)
    on = run(dense, pools, no_predictions(), rules(order_risk_review=True), start=DECISION, end=DECISION + 23, init_state=state(), exposure=True)
    assert off.fills.is_empty() and off.exposure.decisions[0]["eff_net"] == pytest.approx(0.35)
    assert bt.evaluate(off, btc_ret={})["max_net_exposure"] == pytest.approx(CAP) and "order_review" not in bt.evaluate(off, btc_ret={})  # 汇总只读目标，看不到 35%
    first = on.exposure.decisions[0]
    assert (first["target_net"], first["pre_net"], first["eff_net"]) == pytest.approx((CAP, 0.35, CAP), abs=1e-12) and first["n_forced"] == 7
    assert on.fills.height == 7 and set(on.fills["kind"].to_list()) == {orv.RISK_REDUCE} and set(on.fills["time"].dt.hour().to_list()) == {0}
    assert on.fills["weight"].to_list() == pytest.approx([0.05 * 4 / 7] * 7, abs=1e-12)
    fees = float(on.fills["fee"].sum())
    assert fees == pytest.approx(7 * 0.05 * 3 / 7 * 0.0008, rel=1e-12) and on.pnl["sum_fees"] == pytest.approx(fees)
    assert on.review["risk_reduce_fees"] == pytest.approx(fees) and on.review["risk_reduce_notional"] == pytest.approx(0.15, abs=1e-12)
    assert (on.review["n_pre_breach"], on.review["n_eff_breach"], on.review["n_review_forced"], on.review["n_infeasible"]) == (1, 0, 7, 0)
    assert on.counts["n_risk_reduce"] == 7 and on.counts["n_orders"] == 7 and on.identity_error < 1e-12
    assert 0.0 < first["post_net"] - CAP < 1e-4  # 成交后只差手续费造成的分母变化（权益略降），价格恒为 1
    assert first["mtm_net"] == pytest.approx(first["post_net"], abs=1e-12) and first["n_filled"] == 7
    notes = {(row["symbol"], row["note"]) for row in on.exposure.frames()["contracts"].to_dicts()}
    assert len(notes) == 7 and {note for _, note in notes} == {orv.FORCED}
    assert on.exposure.frames()["contracts"].columns == list(bt.EXPOSURE_CONTRACT_SCHEMA) and on.exposure.hours[0][:3] == (DECISION, first["mtm_net"], first["mtm_gross"])


def test_frozen_position_is_skipped_and_an_infeasible_decision_only_forbids_additions():
    dense = make_dense(invalid={(0, hour) for hour in range(47, 72)})  # 回放起点 48 之前已缺线 1 小时，到 71 缺满 24 小时
    pools = make_pools(dense, dense.time_of(DECISION + 23))
    frozen = run(dense, pools, no_predictions(), rules(order_risk_review=True), start=DECISION, end=DECISION + 71, init_state=bt.BacktestState(held(7, 0.05), {}, 1.0, ()), exposure=True)
    first = frozen.exposure.decisions[0]
    assert first["n_frozen"] == 1 and first["frozen_net"] == pytest.approx(0.05) and first["infeasible"] is False and first["n_forced"] == 6
    assert first["pre_net"] == pytest.approx(0.35)  # 复核前：账户级约束把目标缩到各 2.86%，全在死区内 → 一笔都不发
    at_decision = frozen.fills.filter(frozen.fills["time"] == dense.time_of(DECISION))
    assert at_decision.height == 6 and "S00/USDT:USDT" not in at_decision["symbol"].to_list() and set(at_decision["kind"].to_list()) == {orv.RISK_REDUCE}
    assert at_decision["weight"].to_list() == pytest.approx([0.025] * 6, abs=1e-12)  # 冻结的 5% 不动，可成交的 30% 减掉 15%
    stale = frozen.fills.filter(pl.col("kind") == bt.STALE_CLOSE)
    assert stale.height == 1 and stale["symbol"].to_list() == ["S00/USDT:USDT"] and stale["time"].to_list() == [dense.time_of(71)]  # 缺线 24 小时后强平（风险保护照常）
    # 冻结仓位自己就超限（30%）、没有可成交的同向仓位：无解 → 一笔都不减，只记原因
    stuck = run(dense, pools, no_predictions(), rules(order_risk_review=True), start=DECISION, end=DECISION, init_state=bt.BacktestState({0: held(1, 0.30)[0]}, {}, 1.0, ()), exposure=True)
    decision = stuck.exposure.decisions[0]
    assert decision["infeasible"] is True and decision["n_frozen"] == 1 and decision["n_forced"] == 0 and stuck.fills.is_empty()
    assert decision["eff_net"] == pytest.approx(0.30) and decision["frozen_net"] == pytest.approx(0.30)
    assert stuck.review["n_pre_breach"] == stuck.review["n_eff_breach"] == stuck.review["n_infeasible"] == 1 and stuck.counts["n_review_frozen"] == 1
    # 冻结的 60% 之外还有新开：账户级约束的净敞口上限只缩重侧（冻结仓位目标 0.28、多头新开缩到 +7%，空头新开 −15% 不缩）；冻结仓位挂着
    # 减仓单但这一小时成交不了 → 仍按真实的 60% 算：净 52%，压掉多头新开（7%）也不够、又没有可成交的多头仓位 → 无解：撤销加重违规的
    # 多头新开，空头新开原样保留，减仓单照旧排队
    preds = make_predictions(dense, DECISION, {10: 0.003, 11: -0.003})
    forbidden = run(dense, pools, preds, rules(order_risk_review=True), start=DECISION, end=DECISION, init_state=bt.BacktestState({0: held(1, 0.60)[0]}, {}, 1.0, ()), exposure=True)
    decision = forbidden.exposure.decisions[0]
    assert decision["infeasible"] is True and decision["pre_net"] == pytest.approx(0.52) and decision["eff_net"] == pytest.approx(0.45)
    assert decision["n_cut"] == 1 and decision["n_forced"] == 0 and decision["frozen_net"] == pytest.approx(0.60)
    rows = {row["symbol"]: row for row in forbidden.exposure.frames()["contracts"].to_dicts()}
    assert rows["S10/USDT:USDT"]["order"] is None and rows["S10/USDT:USDT"]["note"] == orv.CUT and rows["S10/USDT:USDT"]["pre_w"] == pytest.approx(0.07, abs=1e-12)
    assert rows["S11/USDT:USDT"]["order"] == bt.OPEN and rows["S11/USDT:USDT"]["order_w"] == pytest.approx(-0.15, abs=1e-12) and rows["S11/USDT:USDT"]["note"] is None
    assert rows["S00/USDT:USDT"]["tradable"] is False and rows["S00/USDT:USDT"]["eff_w"] == pytest.approx(0.60)  # 冻结：按真实保留权重计
    assert rows["S00/USDT:USDT"]["order"] == bt.RESIZE and rows["S00/USDT:USDT"]["order_w"] == pytest.approx(0.28, abs=1e-12)  # 受保护的减仓单照旧排队
    issued = forbidden.fills.filter(forbidden.fills["symbol"] == "S11/USDT:USDT")
    assert issued.height == 1 and issued["weight"].to_list() == pytest.approx([-0.15], abs=1e-12)


def test_pool_exit_is_protected_and_a_deferred_order_is_reviewed_as_an_old_order():
    dense = make_dense(hours=800)
    april = dt.datetime(2021, 4, 1, tzinfo=dt.timezone.utc)
    pools = make_pools(dense, dense.time_of(799), members={april: [name for name in dense.symbols if name != "S03/USDT:USDT"]})
    exited = run(dense, pools, no_predictions(), rules(order_risk_review=True), start=DECISION, end=799, init_state=bt.BacktestState(held(4, 0.05), {}, 1.0, ()), exposure=True)
    fills = exited.fills.filter(pl.col("kind") == bt.EXIT_POOL)
    assert fills.height == 1 and fills["symbol"].to_list() == ["S03/USDT:USDT"] and fills["time"].to_list() == [april] and fills["weight"].to_list() == [0.0]
    assert exited.counts["n_risk_reduce"] == 0 and exited.review["n_eff_breach"] == 0 and exited.review["n_pre_breach"] == 0  # 四个 5% 合计恰好 20%：复核一笔都不加
    # 顺延未成交的旧开仓单（缺线 48 小时、stale_hours = 72）：下一个决策点它按合约净额计入有效订单组合。
    # 手续费让权益略降、权重同比例略升 → 总名义略超 100%，它是唯一的新增 → 被等比压缩一点；再下一个决策点缺线继续顺延
    dense = make_dense(invalid={(5, hour) for hour in range(48, 96)})
    pools = make_pools(dense, dense.time_of(95))
    preds = make_predictions(dense, DECISION, {**{j: 0.003 for j in range(10)}, **{j: -0.003 for j in range(10, 20)}})
    deferred = run(dense, pools, preds, rules(order_risk_review=True, stale_hours=72), start=DECISION, end=96, exposure=True)
    rows = [row for row in deferred.exposure.frames()["contracts"].to_dicts() if row["symbol"] == "S05/USDT:USDT"]
    # pre_label / pre_w：复核之前每个合约在有效订单组合里的指令与权重——顺延的旧单在没有新指令的决策点也是有效指令，逐合约之和 = 决策行的 pre
    assert [(row["hour_idx"], row["order"], row["note"], row["pre_label"]) for row in rows] == [(48, bt.OPEN, None, bt.OPEN), (72, bt.OPEN, orv.COMPRESSED, bt.OPEN), (96, bt.OPEN, None, bt.OPEN)]
    assert abs(sum(row["pre_w"] for row in deferred.exposure.frames()["contracts"].to_dicts() if row["hour_idx"] == 72) - deferred.exposure.decisions[1]["pre_net"]) < 1e-12
    assert rows[0]["order_w"] == pytest.approx(0.05, abs=1e-12) and rows[0]["pending_w"] is None and rows[0]["tradable"] is False
    assert rows[1]["pending_w"] == pytest.approx(0.05 / 0.99924, rel=1e-9) and rows[1]["order_w"] < 0.05 and rows[1]["eff_w"] == pytest.approx(rows[1]["order_w"], abs=1e-12)
    assert rows[2]["pending_w"] == pytest.approx(rows[1]["order_w"], abs=1e-12) and rows[2]["order_w"] == pytest.approx(rows[1]["order_w"], abs=1e-12)  # 压缩后的旧单不重发
    # 被改写的旧单按压缩后的目标重新排队（n_orders = 1）；之后缺线继续顺延、不再改写
    assert deferred.exposure.decisions[1]["n_orders"] == 1 and deferred.exposure.decisions[1]["n_compressed"] == 1 and deferred.exposure.decisions[1]["eff_gross"] <= GROSS + 1e-12
    late = deferred.fills.filter(deferred.fills["symbol"] == "S05/USDT:USDT")
    assert late.height == 1 and late["time"].to_list() == [dense.time_of(96)] and late["weight"].to_list() == pytest.approx([rows[1]["order_w"]], abs=1e-12)  # 恢复可交易后按压缩后的目标成交
    # 零手续费下权益不变：三个决策点都不超限，旧单原样留着（carried）、不重发，成交权重仍是 5%
    calm = bt.run_backtest(dense, pools, preds, rules(order_risk_review=True, stale_hours=72), bt.CostSpec(0.0, 0.0), start=dense.time_of(DECISION), end=dense.time_of(96),
                           exposure_trace=bt.ExposureTrace())
    rows = [row for row in calm.exposure.frames()["contracts"].to_dicts() if row["symbol"] == "S05/USDT:USDT"]
    five = pytest.approx(0.05, abs=1e-12)
    assert [(row["hour_idx"], row["order"], row["order_w"], row["note"], row["pending_w"]) for row in rows] == [
        (48, bt.OPEN, five, None, None), (72, bt.OPEN, five, None, five), (96, bt.OPEN, five, None, five),
    ]
    assert [row["n_orders"] for row in calm.exposure.decisions] == [20, 0, 0] and calm.review["n_review_compressed"] == 0 and calm.review["n_pre_breach"] == 0
    assert calm.fills.filter(calm.fills["symbol"] == "S05/USDT:USDT")["weight"].to_list() == pytest.approx([0.05], abs=1e-12)


@pytest.fixture(scope="module")
def smoke() -> SimpleNamespace:
    """阶段十六的冒烟世界：合成面板 + 合成样本外预测；``runs`` 是订单复核关 / 开（都带敞口追踪）的两条完整账本。"""
    from scripts.diagnose_phase16_turnover import _synthetic_predictions

    cfg = yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.smoke_params(ai.load_params(cfg))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    preds = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=7)
    runs = {}
    for review_on in (False, True):
        trace = bt.ExposureTrace()
        runs[review_on] = bt.run_backtest(
            dense, pools, preds, dataclasses.replace(params.rules, order_risk_review=review_on), params.cost.levels[params.cost.base_tag],
            start=world.oos_start, end=world.oos_end, decision_trace=[], exposure_trace=trace,
        )
    return SimpleNamespace(params=params, world=world, dense=dense, pools=pools, preds=preds, runs=runs)


def test_smoke_world_invariants_and_exposure_trace(smoke: SimpleNamespace):
    dense, on, off = smoke.dense, smoke.runs[True], smoke.runs[False]
    rows = on.exposure.decisions
    assert len(rows) == int(on.trace.height) == off.counts["n_decisions"] and on.counts["n_decisions"] == off.counts["n_decisions"]
    calm = [row for row in rows if row["n_frozen"] == 0]
    assert calm and all(abs(row["eff_net"]) <= CAP + 1e-12 and row["eff_gross"] <= GROSS + 1e-12 for row in calm)  # 价格可用：有效订单组合全部合规
    assert all(row["n_frozen"] >= 1 for row in rows if row["infeasible"]) and all(row["n_frozen"] >= 1 for row in rows if abs(row["eff_net"]) > CAP + 1e-12 or row["eff_gross"] > GROSS + 1e-12)
    assert sum(row["n_compressed"] for row in rows) == on.counts["n_review_compressed"] and sum(row["n_cut"] for row in rows) == on.counts["n_review_cut"]
    assert sum(row["n_forced"] for row in rows) == on.counts["n_review_forced"] and on.identity_error < 1e-9
    review = on.review
    assert review["n_decisions"] == len(rows) and review["n_pre_breach"] >= review["n_eff_breach"]
    assert review["max_pre_net"] == pytest.approx(max(abs(row["pre_net"]) for row in rows)) and review["max_eff_net"] == pytest.approx(max(abs(row["eff_net"]) for row in rows))
    reduced = on.fills.filter(pl.col("kind") == orv.RISK_REDUCE)
    assert reduced.height == review["risk_reduce_fills"] == on.counts["n_risk_reduce"]
    assert float(reduced["fee"].sum() or 0.0) == pytest.approx(review["risk_reduce_fees"], abs=1e-15)
    marked = [row["order_w"] for row in on.exposure.frames()["contracts"].to_dicts() if row["order"] == orv.RISK_REDUCE and row["note"] == orv.FORCED]
    assert sorted(marked) == sorted(reduced["weight"].to_list())  # 每一笔必要减仓在逐合约明细里都带着复核标记
    # 四项组合逐决策都有数：约束后目标 / 复核前 / 复核后 / 真实成交后 / 小时刻；小时序列与账本的总名义一致
    assert all(row["post_equity"] is not None and row["mtm_equity"] is not None for row in rows)
    hours = on.exposure.frames()["hours"]
    ledger_gross = (on.ledger["gross_notional"] / on.ledger["equity"]).to_numpy()
    assert hours.height == on.ledger.height and np.allclose(hours["mtm_gross"].to_numpy(), ledger_gross, atol=1e-12, rtol=0)
    # 逐合约明细：每个决策点的有效权重之和 = 决策行的 eff；合规决策的复核后组合可由明细逐行重算
    contracts = on.exposure.frames()["contracts"]
    totals = contracts.group_by("hour_idx").agg(pl.col("eff_w").sum().alias("net"), pl.col("eff_w").abs().sum().alias("gross")).sort("hour_idx")
    assert np.allclose(totals["net"].to_numpy(), [row["eff_net"] for row in rows], atol=1e-12) and np.allclose(totals["gross"].to_numpy(), [row["eff_gross"] for row in rows], atol=1e-12)
    # 换手归因与持仓段在新账本上照常：risk_reduce 归强制退出组、拆腿恒等式成立、各段净损益之和 = 账本净损益
    legs = tv.classify_legs(tv.attach_decisions(tv.split_legs(on.fills), on.decision_trace, dense), deadband=on.rules.rebalance_deadband)
    aggregate = tv.aggregate(legs, on.fills, deadband=on.rules.rebalance_deadband)
    assert aggregate["n_unmatched"] == 0 and max(aggregate["identity"].values()) < 1e-12
    assert (tv.T_RISK_REDUCE in aggregate["by_trigger"]) == bool(reduced.height)
    assert float(bt.position_episodes(dense, on.fills)["net_pnl"].sum()) == pytest.approx(on.pnl["net"], abs=1e-12)
    assert off.review is None and off.exposure.decisions[0]["eff_net"] == off.exposure.decisions[0]["pre_net"]  # 关闭时没有复核，前后相同
    assert on.trace["s_vol"].min() >= on.rules.portfolio_vol_scale_min - 1e-15 and on.trace["s_vol"].max() <= 1.0 + 1e-15  # 与组合波动缩放并存


def test_fold_cache_fingerprint_separates_the_switches(smoke: SimpleNamespace):
    world, params = smoke.world, smoke.params
    base = ai.world_fingerprint(world, params)
    on = ai.world_fingerprint(world, dataclasses.replace(params, rules=dataclasses.replace(params.rules, order_risk_review=True)))
    stride = dataclasses.replace(params, rules=dataclasses.replace(params.rules, decision_stride_days=3, decision_day_phase=0))
    assert on != base and ai.world_fingerprint(world, stride) not in (base, on)
    assert ai.world_fingerprint(world, dataclasses.replace(stride, rules=dataclasses.replace(stride.rules, decision_day_phase=1))) != ai.world_fingerprint(world, stride)


# ======================================================================================
# 六、主动调仓日历
# ======================================================================================
def test_signal_day_follows_the_calendar_anchor():
    daily = bt.TradingRules(decision_hours=24)
    assert bt.signal_day(START, daily) and bt.signal_day(START - dt.timedelta(days=400), daily)  # stride = 1：每天都是主动调仓日
    for phase in range(3):
        calendar = bt.TradingRules(decision_stride_days=3, decision_day_phase=phase, signal_mode=bt.CS_DEMEAN, decision_hours=24)
        for day in range(-7, 8):  # 锚点前后同一算式、跨折连续
            moment = START + dt.timedelta(days=day)
            assert bt.signal_day(moment, calendar) == ((day % 3) == phase)
    assert bt.signal_day(START + dt.timedelta(days=31, hours=23), bt.TradingRules(decision_stride_days=2, decision_day_phase=1, signal_mode=bt.CS_DEMEAN, decision_hours=24))  # 2021-04-01 23:00


def test_skipped_days_keep_risk_control_pool_exit_funding_and_stale_close():
    """相位 0、每 3 日：2021-03-03 是跳过日。跳过日照常做账户级约束（订单复核的必要减仓）、资金费结算与缺线强平；跨月的退池也在跳过日照常发出。"""
    dense = make_dense(hours=800, invalid={(1, hour) for hour in range(45, 100)})
    dense.funding_rate[2, 50] = 0.0004
    april = dt.datetime(2021, 4, 1, tzinfo=dt.timezone.utc)  # 距锚点 31 天：31 % 3 = 1 → 相位 0 下也是跳过日
    pools = make_pools(dense, dense.time_of(799), members={april: [name for k, name in enumerate(dense.symbols) if k != 3]})
    state = bt.BacktestState(held(4, 0.05), {}, 1.0, ())
    calendar = rules(order_risk_review=True, decision_stride_days=3)
    assert not bt.signal_day(dense.time_of(DECISION), calendar) and not bt.signal_day(april, calendar)
    result = run(dense, pools, no_predictions(), calendar, start=DECISION, end=799, init_state=state, exposure=True)
    decisions = {row["hour_idx"]: row for row in result.exposure.decisions}
    assert len(decisions) == 32 and min(decisions) == DECISION and max(decisions) == 792  # 03-03 ~ 04-02 每个 00:00 UTC 都进决策（跳过日也进）
    skipped = [row for row in result.exposure.decisions if not row["signal"]]
    assert len(skipped) >= 2 and all(abs(row["eff_net"]) <= CAP + 1e-12 for row in skipped)  # 跳过日的风险控制照常
    assert decisions[DECISION]["n_forced"] == 0 and decisions[DECISION]["infeasible"] is False  # 4 × 5% = 20% 恰好合规：没有多余动作
    stale = result.fills.filter(pl.col("kind") == bt.STALE_CLOSE)
    assert stale.height == 1 and stale["time"].to_list() == [dense.time_of(71)] and not bt.signal_day(dense.time_of(71), calendar)  # 跳过日照常强平
    exited = result.fills.filter(pl.col("kind") == bt.EXIT_POOL)
    assert exited.height == 1 and exited["time"].to_list() == [april] and exited["symbol"].to_list() == ["S03/USDT:USDT"]
    assert result.ledger["funding_pnl"][50 - DECISION] != 0.0 and not bt.signal_day(dense.time_of(50), calendar)  # 跳过日照常结算资金费
    assert result.counts["n_skipped_decisions"] == len(skipped) and result.calendar == {
        "stride_days": 3, "day_phase": 0, "anchor": "2021-03-01", "n_decisions": len(result.exposure.decisions), "n_skipped_decisions": len(skipped),
    }
    evaluated = bt.evaluate(result, btc_ret={})
    assert evaluated["rebalance_calendar"] == result.calendar and "order_review" in evaluated
    signal_kinds = [bt.OPEN, bt.REVERSE, bt.EXIT, bt.EXIT_FLIP]
    assert set(result.fills["kind"].is_in(signal_kinds).to_list()) <= {False}  # 没有预测 → 没有主动信号成交


def test_replay_reports_day_phase_sensitivity_and_the_pipeline_carries_it(smoke: SimpleNamespace):
    world, dense, pools, preds, params = smoke.world, smoke.dense, smoke.pools, smoke.preds, smoke.params
    calendar = dataclasses.replace(params.rules, decision_stride_days=3, decision_day_phase=0)
    replayed = bt.replay(dense, pools, preds, calendar, params.cost.levels, base_tag=params.cost.base_tag, start=world.oos_start, end=world.oos_end, btc_ret=world.btc_ret, phases=())
    base = params.cost.base_tag
    assert set(replayed["day_phase_sensitivity"]) == {"0", "1", "2"}
    assert replayed["day_phase_sensitivity"]["0"]["metrics"] == replayed["levels"][base]["metrics"]  # 主相位就是主账本
    assert replayed["day_phase_sensitivity"]["1"]["rebalance_calendar"]["day_phase"] == 1 and replayed["day_phase_sensitivity"]["2"]["rebalance_calendar"]["n_skipped_decisions"] > 0
    assert len(replayed["day_phase_sensitivity"]["1"]["daily_returns"]) == int(replayed["day_phase_sensitivity"]["1"]["metrics"]["n_days"])
    cfg = yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))
    turned = {**cfg, "trading": {**cfg["trading"], "decision_stride_days": 3}}
    summary = ai.run_indep_ai(turned, smoke=True, save=False, console=T10.quiet())
    assert summary["rebalance_calendar"]["stride_days"] == 3 and summary["rebalance_calendar"]["day_phase"] == 0
    sensitivity = summary["day_phase_sensitivity"]
    assert set(sensitivity) == {str(unit) for unit in summary["runs"]} and all(set(item) == {"0", "1", "2"} for item in sensitivity.values())
    assert "主动调仓日历" in "\n".join(rp.summary_header(summary))
    assert all(item["0"]["rebalance_calendar"]["day_phase"] == 0 and item["2"]["rebalance_calendar"]["day_phase"] == 2 for item in sensitivity.values())
    assert summary["stage"] == ai.STAGE_P18 and "order_review" not in summary  # 只有日历打开：复核段不存在
    markdown = rp.summary_markdown(summary)
    assert "相位敏感性" in markdown and "主动调仓日历" in markdown and "订单复核" not in markdown
    assert "decision_stride_days" in yaml.safe_load(ai.snapshot(turned, ai.load_params(turned)))["resolved"]["trading"]


# ======================================================================================
# 七、新基线配置与完整流水线冒烟
# ======================================================================================
P18_BASELINES = {"g2_0": "p13a_base", "m0": "p14_g2_p", "m2": "p15_m2_mlp_384", "c0_seq": "p16_c0_seq"}


@pytest.mark.parametrize("code", list(P18_BASELINES))
def test_new_baseline_configs_only_add_the_switch(code: str):
    """p18_or_<code> 与 p17_db_<code> 的非注释正文只差 run.name 与 trading.order_risk_review: true（缩放后死区照旧打开）。"""
    before = [line for line in (AI_DIR / f"p17_db_{code}.yaml").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    after = [line for line in (AI_DIR / f"p18_or_{code}.yaml").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    added = [line for line in after if line not in before]
    assert len(added) == 2 and added[0] == f"  name: p18_or_{code}" and added[1].startswith("  order_risk_review: true")
    assert [line for line in after if line not in added] == [line for line in before if line != f"  name: p17_db_{code}"]
    params = ai.load_params(yaml.safe_load((AI_DIR / f"p18_or_{code}.yaml").read_text(encoding="utf-8")))
    assert params.rules.order_risk_review and params.rules.deadband_post_scale and params.rules.decision_stride_days == 1 and params.rules.phase18
    assert f"--reuse-preds outputs/{P18_BASELINES[code]}" in (AI_DIR / f"p18_or_{code}.yaml").read_text(encoding="utf-8")


def test_pipeline_smoke_with_order_review_registers_the_block(smoke: SimpleNamespace):
    cfg = yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))
    turned = {**cfg, "trading": {**cfg["trading"], "order_risk_review": True}}
    summary = ai.run_indep_ai(turned, smoke=True, save=False, console=T10.quiet())
    block = summary["order_review"]
    assert summary["stage"] == ai.STAGE_P18 and block["rule"] == bt.ORDER_REVIEW_RULE and (block["net_exposure_cap"], block["max_gross_leverage"]) == (CAP, GROSS)
    assert set(block["base"]) == {str(unit) for unit in summary["runs"]} and "rebalance_calendar" not in summary and "day_phase_sensitivity" not in summary
    for unit in summary["runs"]:
        item = block["base"][str(unit)]
        assert item["n_decisions"] > 0 and item["n_eff_breach"] == item["n_infeasible"] and item["n_review_forced"] == item["n_risk_reduce"]
        assert item["max_eff_net"] <= CAP + 1e-12 + 0.60 * item["n_infeasible"] and item["max_eff_gross"] <= GROSS + 1e-12 + 0.60 * item["n_infeasible"]
        assert item["n_pre_breach"] >= item["n_eff_breach"]
    markdown = rp.summary_markdown(summary)
    assert "订单复核" in markdown and "risk_reduce" in markdown and "主动调仓日历" not in markdown and "相位敏感性" not in markdown
    assert "订单复核" in "\n".join(rp.summary_header(summary))


# ======================================================================================
# 五、联合统一账户层：订单复核与 2.2× 硬约束协同
# ======================================================================================
class _ExposureLeg(qp.AiLeg):
    """每个决策点（订单复核 → 2.2× 缩减之后）记录 AI 腿的有效订单组合（只读包装，不改变任何数值）。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.exposure_log: list[tuple[dt.datetime, float, float, int, bool]] = []

    def on_decided(self, t: dt.datetime, i: int) -> None:
        super().on_decided(t, i)
        equity = self.account.equity()
        weights = {j: order.target_notional / equity for j, order in self.pending.items()}
        weights.update({j: pos.qty * pos.last_price / equity for j, pos in self.positions.items() if pos.qty != 0.0 and j not in self.pending})
        frozen = sum(1 for j, pos in self.positions.items() if pos.qty != 0.0 and not self.dense.valid[j, self.dense.hour_index(t)])
        self.exposure_log.append((t, math.fsum(weights.values()), math.fsum(abs(w) for w in weights.values()), frozen, self.cap_touched_now))


@pytest.mark.slow
def test_joint_account_order_review_coexists_with_the_cap_22x():
    cfg = load_config(REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml")
    base_params = qd.load_quad_params(cfg, run_id="p12b_quad_q1_guard")
    markets, params = qd.smoke_windows(base_params, qd.synthetic_markets(base_params.tri.seed))
    tri = params.tri
    inputs = qd.rule_inputs(markets, tri)
    dense = un.build_dense(markets.perp, tri.carry.panel_start, tri.carry.panel_end)
    members = list(dense.symbols[:16])
    pools = {stamp: members for stamp in un.month_starts(tri.carry.oos_start, tri.carry.oos_end)}

    def make_preds(seed: int, std: float) -> bt.Predictions:
        rng = np.random.default_rng(seed)
        hours = np.arange(dense.hour_index(tri.carry.oos_start), dense.hour_index(tri.carry.oos_end) + 1, 24)
        rows = [(int(h), j) for h in hours for j in range(len(members))]
        return bt.Predictions(
            hour_idx=np.array([r[0] for r in rows]), symbol_idx=np.array([r[1] for r in rows]), y_hat=rng.normal(0.0, std, len(rows)),
            sigma_day=np.abs(rng.normal(0.04, 0.02, len(rows))) + 0.005,
        )

    for seed, std, leverage in ((12, 0.012, 1.0), (13, 0.02, 2.2)):
        tri_used = tri if leverage == 2.2 else dataclasses.replace(
            tri, carry=dataclasses.replace(tri.carry, account=dataclasses.replace(tri.carry.account, max_futures_leverage=leverage))
        )
        leg = _ExposureLeg(dense, pools, make_preds(seed, std), dataclasses.replace(params.ai.rules, order_risk_review=True), bt.CostSpec(0.0008, 0.0008))
        level = qd.quad_level(inputs, tri_used, tri_used.carry.cost.at(0.0008), ai_leg=leg, cta_cost=0.0008, oi_cost=0.0008, guard=params.guard)
        result = level.result
        assert result.ai_cap is not None and result.ai_cap["n_cap_decisions"] > 0  # 2.2× 硬约束在这组行情上真实触发
        assert any(key.startswith("n_review") for key in result.ai_result.counts) and leg.exposure_log
        calm = [entry for entry in leg.exposure_log if entry[3] == 0]
        assert calm and all(abs(entry[1]) <= CAP + 1e-9 and entry[2] <= GROSS + 1e-9 for entry in calm)  # 复核之后的 2.2× 缩减只会再往小改
        check = qp.quad_account_check(result.ledger, initial_equity=1.0)
        assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] < 1e-12 and result.ai_result.identity_error < 1e-12


