"""阶段二十：`C2-fix` 降换手与压极差专项攻关的单测（docs/PHASE20_REGISTER.md）。

覆盖：
1. 弱信号滤网 ``trading.weak_entry_filter_quantile`` / ``weak_entry_filter_lookback_days``：默认关闭、字段位置、取值校验；纯函数裁决
   :func:`src.indep_ai.backtester.weak_entry_reject` 与 Phase 19 P2 纯规则对照 ②（``reject_model.rule_should_reject``）逐条一致；
2. 回测器：关闭时逐字节不变；开启时只在历史满 60 个已完成决策日之后拒绝最弱候选（空仓新开 → stay、反手 → exit），逐笔事件 /
   计数 / 决策追踪 / 评价块齐全，历史严格因果（改动之后的分数不影响之前的账本与事件）；
3. 配置：11 份 ``p20_*.yaml`` 与登记矩阵逐键相符、四个 P0 开关全开、复用校验的六段配置与预测来源逐键一致；未声明的键不进快照 / 指纹；
4. 训练侧：可导账本在订单复核之下——被复核压缩的新腿锚定在最终指令权重上、与独立手工账逐位对账、梯度按压缩比缩放；``risk_reduce``
   必要减仓不回传；交易项打开时登记 ``cost_aware.execution``；``decision_stride_days > 1`` 与弱信号滤网仍只配纯监督路径。
"""
from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl
import pytest
try:
    import torch
except ModuleNotFoundError:  # 只装 CPU 依赖组合的环境（uv sync --group dev，没有 --extra indep_ai）：用到张量自动求导的用例按 needs_torch 跳过，助手照常可导入
    torch = None
import yaml

import test_phase10_ai_r15 as T10
import test_phase16_cost_training as T16
import test_phase18_order_review as T18
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cost_aware as ca
from src.indep_ai import pipeline as ai
from src.indep_ai import reject_model as rm
from src.indep_ai import report as rp

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量自动求导的用例跳过")

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
P0_SWITCHES = ("deadband_post_scale", "order_risk_review", "order_review_conservative")
SOURCE = "p19_a3_c2_fix"
STAGE1: dict[str, tuple[float, float, float, float, int | None]] = {  # run_id → (entry, exit, deadband, 分位, 回看日)
    "p20_e0_base": (0.0020, 0.0004, 0.03, 0.0, None), "p20_e1_db06": (0.0030, 0.0004, 0.06, 0.0, None),
    "p20_e2_db08": (0.0040, 0.0004, 0.08, 0.0, None), "p20_e3_db10": (0.0050, 0.0005, 0.10, 0.0, None),
    "p20_e4_weak10": (0.0030, 0.0004, 0.06, 0.10, 60),
}
TRAINING: dict[str, float] = {"p20_t1_c2_f03": 0.3, "p20_t2_c2_f06": 0.6, "p20_t3_c2_f10": 1.0}
CROSS: dict[str, str] = {"p20_t1_db06": "p20_t1_c2_f03", "p20_t2_db06": "p20_t2_c2_f06", "p20_t3_db06": "p20_t3_c2_f10"}
WEAK, STRONG, DAYS = 0.0035, 0.0050, 75


def _cfg(run_id: str) -> dict:
    return yaml.safe_load((AI_DIR / f"{run_id}.yaml").read_text(encoding="utf-8"))


def _flat(document: dict, prefix: str = "") -> dict:
    out: dict = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def _diff(left: dict, right: dict) -> set[str]:
    a, b = _flat(left), _flat(right)
    return {key for key in set(a) | set(b) if a.get(key) != b.get(key)}


def _daily(dense, plan: dict[int, tuple[float, float]], sigma: float = 0.02) -> bt.Predictions:
    """每个 UTC 00 决策时点给前两个合约一对相反的分数（其余 18 个合约没有预测 → 截面去均值后其余合约不交易）。"""
    hours, symbols, scores, sigmas = [], [], [], []
    for day, pair in sorted(plan.items()):
        for j, value in enumerate(pair):
            hours.append(day * 24)
            symbols.append(j)
            scores.append(value)
            sigmas.append(sigma)
    arrays = [np.asarray(column, dtype=dtype) for column, dtype in ((hours, np.int64), (symbols, np.int64), (scores, np.float64), (sigmas, np.float64))]
    return bt.Predictions(*arrays)


def _world(hours: int = 24 * DAYS):
    dense = T18.make_dense(n=20, hours=hours)  # 价格恒为 1、资金费为 0：只有信号驱动的成交，盈亏只来自手续费
    pools = T18.make_pools(dense, dense.time_of(hours - 1))
    return dense, pools


def _run(dense, pools, preds, rules, hours: int = 24 * DAYS) -> bt.BacktestResult:
    return bt.run_backtest(
        dense, pools, preds, rules, bt.CostSpec(0.0008, 0.0008), start=dense.time_of(0), end=dense.time_of(hours - 1), decision_trace=[],
    )


def _plan_a() -> dict[int, tuple[float, float]]:
    """每 4 天一个循环：弱开仓日（两个弱候选）→ 空仓日 → 强开仓日 → 空仓日。"""
    pattern = {0: (WEAK, -WEAK), 1: (0.0, 0.0), 2: (STRONG, -STRONG), 3: (0.0, 0.0)}
    return {day: pattern[day % 4] for day in range(DAYS)}


def _plan_b() -> dict[int, tuple[float, float]]:
    """每天都给一对相反的弱分数并逐日翻转：第 0 天两个开仓候选，之后每天两个反手候选（|score| 全部相同）。"""
    return {day: (WEAK, -WEAK) if day % 2 == 0 else (-WEAK, WEAK) for day in range(DAYS)}


# ======================================================================================
# 一、开关、字段位置、取值校验与配置接线
# ======================================================================================
def test_weak_filter_switch_defaults_off_and_validates_its_inputs():
    base = bt.TradingRules()
    assert (base.weak_entry_filter_quantile, base.weak_entry_filter_lookback_days, base.phase20) == (0.0, 60, False)
    assert bt.PHASE20_TRADING_KEYS == ("weak_entry_filter_quantile", "weak_entry_filter_lookback_days")
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names.index("weak_entry_filter_quantile") == names.index("decision_hours") + 1  # 排在 decision_hours 之后
    assert names.index("weak_entry_filter_lookback_days") == names.index("order_review_conservative") - 1  # 排在阶段十九的键之前
    assert names[names.index("deadband_post_scale"):] == [  # 旧键的相对位置与数量全部不变
        "deadband_post_scale", "no_reversal", "calibration", "crash_guard", "funding_filter_24h_cap", "signal_mode", "weight_state_mode",
        "net_exposure_cap", "portfolio_vol_target_ann", "portfolio_vol_lookback_days", "portfolio_vol_min_days", "portfolio_vol_scale_min",
        "portfolio_vol_scale_max",
    ]
    for bad in (1.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="weak_entry_filter_quantile"):
            bt.TradingRules(weak_entry_filter_quantile=bad)
    for bad in (0, -5, True):
        with pytest.raises(ValueError, match="weak_entry_filter_lookback_days"):
            bt.TradingRules(weak_entry_filter_lookback_days=bad)
    with pytest.raises(ValueError, match="阶段十交易映射"):
        bt.TradingRules(weak_entry_filter_quantile=0.1)  # 阶段九原映射上没有候选的口径
    with pytest.raises(ValueError, match="decision_hours"):
        bt.TradingRules(weak_entry_filter_quantile=0.1, signal_mode=bt.CS_DEMEAN, decision_hours=4)  # 只配每日一个决策日
    on = bt.TradingRules(weak_entry_filter_quantile=0.1, signal_mode=bt.CS_DEMEAN, decision_hours=24)
    assert on.phase20 and on.phase10 and not on.phase19 and not on.phase18


@pytest.mark.slow
def test_weak_filter_config_wiring_keeps_the_off_paths_byte_identical():
    base_cfg = _cfg(SOURCE)
    base = ai.load_params(base_cfg)
    assert base.rules.phase20 is False and "弱信号滤网" not in base.config_line()
    off_trading = yaml.safe_load(ai.snapshot(base_cfg, base))["resolved"]["trading"]
    assert not any(key in off_trading for key in bt.PHASE20_TRADING_KEYS)  # 未声明的键不进快照
    on_cfg, on = _cfg("p20_e4_weak10"), ai.load_params(_cfg("p20_e4_weak10"))
    on_trading = yaml.safe_load(ai.snapshot(on_cfg, on))["resolved"]["trading"]
    assert (on_trading["weak_entry_filter_quantile"], on_trading["weak_entry_filter_lookback_days"]) == (0.1, 60)
    assert "弱信号滤网" in on.config_line() and "60 个已完成决策日" in on.config_line() and "10% 分位" in on.config_line()
    zero = ai.load_params(_cfg("p20_e0_base"))  # 显式写 0.0：快照只带声明过的那一个键
    zero_trading = yaml.safe_load(ai.snapshot(_cfg("p20_e0_base"), zero))["resolved"]["trading"]
    assert zero_trading["weak_entry_filter_quantile"] == 0.0 and "weak_entry_filter_lookback_days" not in zero_trading and zero.rules.phase20 is False
    # 指纹：关闭时逐位不变，开启时变化；复用校验的六段配置不看 trading 段
    world = ai.build_world(ai.smoke_params(base), smoke=True)
    fingerprint = ai.world_fingerprint(world, ai.smoke_params(base))
    quiet = dataclasses.replace(base, rules=dataclasses.replace(base.rules, weak_entry_filter_lookback_days=99))  # 关闭时回看天数也不计入
    assert fingerprint == ai.world_fingerprint(world, ai.smoke_params(quiet))
    assert ai.world_fingerprint(world, ai.smoke_params(on)) != fingerprint
    assert ai._reuse_signature(on) == ai._reuse_signature(base)  # 同一场训练、只换 trading 段（弱信号滤网）：复用照常放行
    heavier, source = ai._reuse_signature(ai.load_params(_cfg("p20_t3_c2_f10"))), ai._reuse_signature(base)
    assert {key for key in heavier if heavier[key] != source[key]} == {"model"} and heavier["model"]["cost_aware"] != source["model"]["cost_aware"]
    # 阶段二十二-FIX P0-3：交易项权重（λ_fee 0.1 对 1.0）进了复用核对——T3 不能再拿 λ 不同的那一场的预测来复用


def test_phase20_configs_match_the_registered_matrix():
    base_cfg, signature = _cfg(SOURCE), ai._reuse_signature(ai.load_params(_cfg(SOURCE)))
    common = {"run.name", *(f"trading.{key}" for key in P0_SWITCHES), "trading.weak_entry_filter_quantile"}
    for run_id, (entry, exit_, deadband, weak, lookback) in STAGE1.items():
        cfg, params, text = _cfg(run_id), ai.load_params(_cfg(run_id)), (AI_DIR / f"{run_id}.yaml").read_text(encoding="utf-8")
        trading, rules = cfg["trading"], params.rules
        assert (trading["entry_thresh"], trading["exit_thresh"], trading["rebalance_deadband"], trading.get("weak_entry_filter_lookback_days")) == (
            entry, exit_, deadband, lookback
        )
        assert (trading["weak_entry_filter_quantile"], rules.phase20) == (weak, weak > 0.0)
        assert all(trading[key] is True for key in P0_SWITCHES) and cfg["model"]["params"]["short_slope_fixed"] is True
        expected = common | ({"trading.entry_thresh"} if entry != 0.0020 else set()) | ({"trading.exit_thresh"} if exit_ != 0.0004 else set()) \
            | ({"trading.rebalance_deadband"} if deadband != 0.03 else set()) | ({"trading.weak_entry_filter_lookback_days"} if lookback else set())
        assert _diff(cfg, base_cfg) == expected, (run_id, sorted(_diff(cfg, base_cfg)))
        assert ai._reuse_signature(params) == signature  # --reuse-preds outputs/p19_a3_c2_fix 的六段配置逐键一致
        assert f"--reuse-preds outputs/{SOURCE}" in text and cfg["run"]["name"] == run_id
        assert (rules.entry_thresh, rules.exit_thresh, rules.rebalance_deadband) == (entry, exit_, deadband)
    for run_id, fee in TRAINING.items():
        cfg, params = _cfg(run_id), ai.load_params(_cfg(run_id))
        assert cfg["model"]["params"]["cost_aware"]["lambda_fee"] == fee == params.cost_aware.lambda_fee
        assert (params.cost_aware.lambda_gross, params.cost_aware.chunk_days, params.cost_aware.return_scale) == (0.1, 20, 0.01)
        assert (params.cost_aware.surrogate_tau, params.cost_aware.surrogate_tau_deadband) == (0.0004, 0.0075)
        assert all(cfg["trading"][key] is True for key in P0_SWITCHES) and cfg["model"]["params"]["short_slope_fixed"] is True
        assert params.fold_cache and params.short_slope_fixed and not params.rules.phase20
        assert _diff(cfg, base_cfg) == common | {"model.params.cost_aware.lambda_fee"}, (run_id, sorted(_diff(cfg, base_cfg)))
        assert f"--config configs/indep_ai/{run_id}.yaml" in (AI_DIR / f"{run_id}.yaml").read_text(encoding="utf-8")
    for run_id, source in CROSS.items():
        cfg, params = _cfg(run_id), ai.load_params(_cfg(run_id))
        assert _diff(cfg, _cfg(source)) == {"run.name", "trading.entry_thresh", "trading.rebalance_deadband"}, (run_id, sorted(_diff(cfg, _cfg(source))))
        assert ai._reuse_signature(params) == ai._reuse_signature(ai.load_params(_cfg(source)))  # 复用本场训练的组级预测
        assert f"--reuse-preds outputs/{source}" in (AI_DIR / f"{run_id}.yaml").read_text(encoding="utf-8")
        assert (params.rules.entry_thresh, params.rules.exit_thresh, params.rules.rebalance_deadband) == (0.0030, 0.0004, 0.06)
        assert all(cfg["trading"][key] is True for key in P0_SWITCHES)


# ======================================================================================
# 二、纯函数裁决：与 Phase 19 P2 纯规则对照 ② 逐条一致
# ======================================================================================
def test_weak_entry_reject_is_the_p2_pure_rule_including_ties_and_short_history():
    rng = np.random.default_rng(20)
    for _ in range(400):
        history = [
            [(str(kind), float(value)) for kind, value in zip(rng.choice(["open", "reverse"], size=n), np.round(np.abs(rng.normal(0.004, 0.002, n)), 5), strict=True)]
            for n in (int(rng.integers(0, 5)) for _ in range(int(rng.integers(0, 70))))
        ]
        order = rng.permutation(20)[: int(rng.integers(0, 6))]
        mine = [
            (int(j), f"S{j:02d}/USDT:USDT", str(kind), float(score))
            for j, kind, score in zip(
                order, rng.choice(["open", "reverse"], size=order.size),
                rng.choice([0.0021, 0.003, 0.003, 0.005], size=order.size) * rng.choice([-1.0, 1.0], size=order.size), strict=True,
            )
        ]
        theirs = [{"symbol_idx": j, "symbol": name, "kind": kind, "score": score} for j, name, kind, score in mine]
        got = bt.weak_entry_reject(mine, history, history_days=60, quantile=0.10)
        assert got[:2] == rm.rule_should_reject(theirs, history, history_days=60, quantile=0.10), (mine, history)
    history = [[("open", 0.0040)] for _ in range(60)]
    assert bt.weak_entry_reject([(3, "C", "open", -0.0025)], history, history_days=60, quantile=0.1) == (3, 0.004, 60)  # 不高于阈值即拒（含等于）
    assert bt.weak_entry_reject([(3, "C", "open", 0.0041)], history, history_days=60, quantile=0.1) == (None, 0.004, 60)
    assert bt.weak_entry_reject([(3, "C", "reverse", 0.0025)], history, history_days=60, quantile=0.1) == (None, None, 0)  # 同类样本为空不拒
    assert bt.weak_entry_reject([(3, "C", "open", 0.0025)], history[:-1], history_days=60, quantile=0.1) == (None, None, 0)  # 历史不足不拒
    assert bt.weak_entry_reject([], history, history_days=60, quantile=0.1) == (None, None, 0)
    mixed = [[("open", 0.0025)] for _ in range(6)] + [[("open", 0.0040)] for _ in range(54)]  # 线性插值：第 5.9 位
    threshold = 0.0025 + 0.9 * (0.0040 - 0.0025)
    tie = [(1, "B", "open", 0.0025), (0, "A", "open", -0.0025)]
    assert bt.weak_entry_reject(tie, mixed, history_days=60, quantile=0.1) == (0, pytest.approx(threshold), 60)  # 同分按合约名 / 下标
    assert bt.weak_entry_reject(tie, mixed[1:], history_days=60, quantile=0.1) == (None, None, 0)  # 少一天即不足 60 日：不拒（窗口由回测器的 deque 负责）


# ======================================================================================
# 三、回测器：关闭逐字节不变；开启后只在历史满了之后拒绝最弱候选
# ======================================================================================
@pytest.mark.slow
def test_weak_filter_is_off_by_default_and_rejects_the_weakest_open_only_after_a_full_history():
    dense, pools = _world()
    rules = ai.load_params(_cfg("p20_e4_weak10")).rules
    preds = _daily(dense, _plan_a())
    off = _run(dense, pools, preds, dataclasses.replace(rules, weak_entry_filter_quantile=0.0))
    on = _run(dense, pools, preds, rules)
    assert off.weak_filter is None and "weak_entry_filter" not in bt.evaluate(off, btc_ret={}) and on.weak_filter is not None
    events = on.weak_filter["events"]
    weak_days = [day for day in range(60, DAYS) if day % 4 == 0]
    assert events.columns == list(bt.WEAK_FILTER_SCHEMA) and events.height == len(weak_days) == 4
    assert events["hour_idx"].to_list() == [24 * day for day in weak_days] and set(events["action"]) == {bt.WEAK_STAY}
    assert set(events["symbol"]) == {"S00/USDT:USDT"} and set(events["kind"]) == {bt.OPEN} and set(events["direction"]) == {1}
    assert set(events["score"]) == {WEAK} and set(events["threshold"]) == {WEAK} and set(events["n_pooled"]) == {60} and set(events["n_history_days"]) == {60}
    assert events["weight"].to_list() == [0.15] * 4  # 弱日：历史里 30 个弱候选 + 30 个强候选，10% 分位落在弱候选上；强日不被拒
    assert on.weak_filter["counts"] == {
        "n_candidate_days": 38, "n_history_short_days": 30, "n_weak_stay": 4, "n_weak_exit": 0, "n_rejected": 4,
        "affected_notional": float(events["notional"].sum()),
    }
    opens = lambda result, symbol: result.fills.filter((pl.col("kind") == bt.OPEN) & (pl.col("symbol") == symbol))["time"].to_list()  # noqa: E731
    assert len(opens(off, "S00/USDT:USDT")) == 38 and [t for t in opens(on, "S00/USDT:USDT") if t not in opens(off, "S00/USDT:USDT")] == []
    assert len(opens(on, "S00/USDT:USDT")) == 34 and len(opens(on, "S01/USDT:USDT")) == 38  # 只有最弱的那个候选被拒，另一个照常
    row = on.decision_trace.filter((pl.col("hour_idx") == 24 * 60) & (pl.col("symbol") == "S00/USDT:USDT")).to_dicts()[0]
    assert (row["raw_kind"], row["filter_action"], row["final_kind"], row["order"]) == (bt.OPEN, bt.WEAK_STAY, bt.STAY, None)
    other = on.decision_trace.filter((pl.col("hour_idx") == 24 * 60) & (pl.col("symbol") == "S01/USDT:USDT")).to_dicts()[0]
    assert (other["raw_kind"], other["filter_action"], other["has_score"], other["order"]) == (bt.OPEN, None, True, bt.OPEN)
    evaluated = bt.evaluate(on, btc_ret={})
    assert evaluated["weak_entry_filter"] == {"quantile": 0.1, "lookback_days": 60, **on.weak_filter["counts"]}
    assert on.identity_error < 1e-12 and off.identity_error < 1e-12 and off.ledger.head(24 * 60).equals(on.ledger.head(24 * 60))  # 历史满之前逐位相同


@pytest.mark.slow
def test_weak_filter_downgrades_a_reverse_to_exit_and_skips_when_the_same_kind_pool_is_empty():
    dense, pools = _world()
    rules = ai.load_params(_cfg("p20_e4_weak10")).rules
    on = _run(dense, pools, _daily(dense, _plan_b()), rules)
    events = on.weak_filter["events"]
    # 第 60 天：S00 持空、分数转正 → 反手候选（历史里 59 天 × 2 个反手候选）被拒 → 只平旧仓；第 61 天 S00 的开仓候选找不到同类历史
    # （滚动窗口 = 第 1 ~ 60 天，里面只有反手候选）→ 按登记不拒；第 62 天起它重新成为最弱候选、每天被拒
    days = [60, *range(62, DAYS)]
    assert events.height == len(days) == 14 and events["hour_idx"].to_list() == [24 * day for day in days]
    first = events.row(0, named=True)
    assert (first["action"], first["kind"], first["symbol"], first["direction"], first["score"], first["threshold"], first["n_pooled"]) == (
        bt.WEAK_EXIT, bt.REVERSE, "S00/USDT:USDT", 1, WEAK, WEAK, 118,
    )
    assert events["action"].to_list() == [bt.WEAK_EXIT] * 2 + [bt.WEAK_STAY] * 12 and events["kind"].to_list() == [bt.REVERSE] * 2 + [bt.OPEN] * 12
    assert set(events["symbol"]) == {"S00/USDT:USDT"} and events["n_pooled"][2] == 1  # 第一笔被拒的开仓：同类历史只有第 61 天那一次开仓
    row = on.decision_trace.filter((pl.col("hour_idx") == 24 * 60) & (pl.col("symbol") == "S00/USDT:USDT")).to_dicts()[0]
    assert (row["raw_kind"], row["raw_weight"], row["filter_action"], row["final_kind"], row["order"]) == (bt.REVERSE, 0.15, bt.WEAK_EXIT, bt.EXIT, bt.EXIT)
    skipped = on.decision_trace.filter((pl.col("hour_idx") == 24 * 61) & (pl.col("symbol") == "S00/USDT:USDT")).to_dicts()[0]
    assert (skipped["raw_kind"], skipped["filter_action"], skipped["order"]) == (bt.OPEN, None, bt.OPEN)
    fills = on.fills.filter(pl.col("symbol") == "S00/USDT:USDT")
    assert fills["kind"].to_list() == [bt.OPEN] + [bt.REVERSE] * 59 + [bt.EXIT, bt.OPEN, bt.EXIT]  # 第 62 天之后一直空仓
    assert on.fills.filter(pl.col("symbol") == "S01/USDT:USDT")["kind"].to_list() == [bt.OPEN] + [bt.REVERSE] * 74  # 另一个候选照常
    counts = on.weak_filter["counts"]
    assert (counts["n_candidate_days"], counts["n_history_short_days"], counts["n_weak_stay"], counts["n_weak_exit"]) == (75, 60, 12, 2)


@pytest.mark.slow
def test_weak_filter_history_is_strictly_causal():
    dense, pools = _world()
    rules = ai.load_params(_cfg("p20_e4_weak10")).rules
    plan = _plan_a()
    changed = {**plan, **{day: ((STRONG, -STRONG) if day % 4 == 0 else (WEAK, -WEAK) if day % 4 == 2 else (0.0, 0.0)) for day in range(66, DAYS)}}
    before, after = _run(dense, pools, _daily(dense, plan), rules), _run(dense, pools, _daily(dense, changed), rules)
    cut = dense.time_of(24 * 66)
    assert before.ledger.head(24 * 66).equals(after.ledger.head(24 * 66))
    assert before.fills.filter(pl.col("time") < cut).equals(after.fills.filter(pl.col("time") < cut))
    left = before.weak_filter["events"].filter(pl.col("hour_idx") < 24 * 66)
    assert left.height == 2 and left.equals(after.weak_filter["events"].filter(pl.col("hour_idx") < 24 * 66))


def test_fill_quantities_tolerates_cancellation_after_a_compressed_reverse_but_not_real_mismatches():
    """保守订单复核把反手的新腿压到接近 0 之后只剩很小的仓位：按增量累加大数量时留下的 1e-15 量级误差，相对这个小仓位会超过 1e-12——
    对账容差的尺度改用该合约累计成交数量之和（p20_t1_c2_f03 seed 42 折 8 首次启动时就在这里误报）。回测器的持仓逐笔直接赋成目标数量。"""
    sym = "1000SHIB/USDT:USDT"
    kinds = ["open", "resize", "reverse", "reverse", "reverse", "reverse", "exit"]
    targets = [3.555231, 7.135653, -9.20833, 3.209678, -12.660318, 0.0015743446321501, 0.0]  # 最后一笔反手落到接近 0 的多头残余
    quantity, deltas = 0.0, []
    for target in targets:
        deltas.append(target - quantity)
        quantity = target

    def table(rows: list[float], names: list[str]) -> pl.DataFrame:
        return pl.DataFrame({"symbol": [sym] * len(rows), "kind": names, "qty_delta": rows})

    before, after = bt.fill_quantities(table(deltas, kinds))
    last = len(kinds) - 1
    assert after[last] == 0.0 and before[last] == pytest.approx(targets[-2], rel=1e-11)
    assert abs(before[last] + deltas[last]) > 1e-12 * max(abs(before[last]), abs(deltas[last]))  # 旧尺度（相对当前仓位）下这一笔会误报
    assert abs(before[last] + deltas[last]) <= 1e-12 * sum(abs(delta) for delta in deltas)  # 新尺度（累计成交数量之和）下在容差里
    assert before.tolist() == pytest.approx([0.0, *targets[:-1]], rel=1e-11) and after[:last].tolist() == pytest.approx(targets[:-1], rel=1e-11)
    assert bt.fill_quantities(table(deltas[1:], kinds[1:]), initial={sym: deltas[0]})[0].tolist() == pytest.approx(targets[:-1], rel=1e-11)
    for rows, names in ((deltas[:5] + deltas[6:], kinds[:5] + ["exit"]), (deltas[:6] + [deltas[6] * (1.0 - 1e-6)], kinds)):
        with pytest.raises(ValueError, match="对不上"):
            bt.fill_quantities(table(rows, names))


# ======================================================================================
# 四、训练侧：可导账本在订单复核之下
# ======================================================================================
def _quad(dense, plan: dict[int, dict[str, float]], sigma: float) -> bt.Predictions:
    """与 ``T16._predictions`` 同构（每个 UTC 00 决策时点四个合约各一个分数），只是波动率可指定。"""
    hours, symbols, scores, sigmas = [], [], [], []
    for day, values in sorted(plan.items()):
        for j, symbol in enumerate(T16.NAMES):
            hours.append(day * 24)
            symbols.append(j)
            scores.append(values.get(symbol, 0.0))
            sigmas.append(sigma)
    arrays = [np.asarray(c, dtype=d) for c, d in ((hours, np.int64), (symbols, np.int64), (scores, np.float64), (sigmas, np.float64))]
    return bt.Predictions(*arrays)


def _chunk(dense, rules, cost, preds, state, trace):
    """第二天这一个时间块的交易项（与 ``T16._terms`` 同构，但可换入改写过的决策追踪）。"""
    h0, h1 = 24, 47
    pick = (preds.hour_idx >= h0) & (preds.hour_idx <= h1)
    hours, symbols = preds.hour_idx[pick], preds.symbol_idx[pick]
    means = np.bincount(np.repeat(0, hours.size), weights=preds.y_hat[pick]) / hours.size  # 同一决策时点内去均值
    scores = torch.tensor(preds.y_hat[pick] - means, dtype=torch.float64, requires_grad=True)
    keys = {(int(hour), int(symbol)): k for k, (hour, symbol) in enumerate(zip(hours, symbols, strict=True))}
    equity, unrealized, carried = ca._state_equity(state, rules)
    result = bt.run_backtest(dense, T16._pools(dense), preds, rules, cost, start=dense.time_of(h0), end=dense.time_of(h1), init_state=state, return_state=True, decision_trace=[])
    terms = ca.chunk_cost(dense, result, trace(result), keys, scores, rules, ca.CostAwareParams(), entry_equity=equity, entry_unrealized=unrealized, carried=carried)
    return result, scores, terms, (equity, carried)


@pytest.mark.slow
@needs_torch
def test_differentiable_ledger_under_order_review_anchors_at_the_reviewed_weights():
    dense = T16._tiny(days=4)
    params = T16._loaded("p20_t1_c2_f03")
    rules, cost = params.rules, params.cost.levels[params.cost.base_tag]
    assert (rules.deadband_post_scale, rules.order_risk_review, rules.order_review_conservative, rules.entry_thresh) == (True, True, True, 0.0020)
    plan = {
        0: {T16.AAA: 0.004, T16.NAMES[1]: -0.004},  # AAA 开多 0.15、BBB 开空 0.15
        1: {T16.AAA: -0.002, T16.NAMES[1]: 0.002, T16.NAMES[2]: 0.003, T16.NAMES[3]: -0.003},  # 两个平仓 + CCC 开多、DDD 开空
    }
    preds = _quad(dense, plan, sigma=0.01)  # 波动 1% → 基础权重顶到单币上限 0.15
    day0 = bt.run_backtest(dense, T16._pools(dense), preds, rules, cost, start=dense.time_of(0), end=dense.time_of(23), return_state=True)
    result, scores, terms, book = _chunk(dense, rules, cost, preds, day0.state, lambda r: r.decision_trace)
    T16._assert_matches_hand(dense, result, terms, entry_equity=book[0], carried=book[1])
    fills = {(dense.hour_index(t), s): (k, w) for t, s, k, w in zip(result.fills["time"], result.fills["symbol"], result.fills["kind"], result.fills["weight"], strict=True)}
    # 保守复核的最坏上侧 = BBB 平仓(+0.15) + CCC 开多(+0.15) = 0.30 > 0.20：CCC 的新腿被压到 0.05；下侧同理 DDD 被压到 −0.05
    w_c, w_d = fills[(24, T16.NAMES[2])][1], fills[(24, T16.NAMES[3])][1]
    assert fills[(24, T16.NAMES[2])][0] == bt.OPEN and 0.045 < w_c < 0.055  # 保留腿按盯市权重参与最坏情形，两侧压到的幅度略有不同
    assert fills[(24, T16.NAMES[3])][0] == bt.OPEN and -0.055 < w_d < -0.045
    assert fills[(24, T16.AAA)][0] == bt.EXIT and fills[(24, T16.NAMES[1])][0] == bt.EXIT
    assert result.review["n_review_compressed"] == 2 and result.counts["n_review_compressed"] == 2
    assert terms.exact["n_decision_fills"] == 4 and terms.exact["identity_g"] <= 1e-12 and terms.exact["identity_f"] <= 1e-12
    terms.f.backward()
    plain = dataclasses.replace(rules, order_risk_review=False, order_review_conservative=False)
    _, scores_plain, terms_plain, _ = _chunk(dense, plain, cost, preds, day0.state, lambda r: r.decision_trace)
    terms_plain.f.backward()
    got, base = scores.grad[2:].clone(), scores_plain.grad[2:].clone()  # CCC、DDD 两个分数上的费用梯度
    assert got[0] > 0.0 and got[1] < 0.0 and np.allclose(got / base, [w_c / 0.15, w_d / -0.15], rtol=1e-9, atol=0.0)  # 斜率按「最终指令权重 / 原始目标权重」缩放
    # 订单复核追加的 risk_reduce 必要减仓是风控动作：数量按常量、不回传（把 CCC 的最终指令改记 risk_reduce 即不再可导，恒等式照旧成立）
    marked = result.decision_trace.with_columns(
        pl.when(pl.col("symbol") == T16.NAMES[2]).then(pl.lit(bt.RISK_REDUCE)).otherwise(pl.col("order")).alias("order")
    )
    _, scores_marked, terms_marked, _ = _chunk(dense, rules, cost, preds, day0.state, lambda r: marked)
    terms_marked.f.backward()
    assert terms_marked.exact["n_decision_fills"] == 3 and terms_marked.exact["identity_f"] <= 1e-12
    assert scores_marked.grad[2] == 0.0 and float(scores_marked.grad[3]) == pytest.approx(float(got[1]), rel=1e-12)


@pytest.fixture(scope="module")
def trained() -> dict:
    params = ai.smoke_params(T16._loaded("p20_t1_c2_f03"))
    world = ai.build_world(params, smoke=True)
    return {"params": params, "world": world, "fit": ca.fit_predict_cost_aware(world, params, 0, 5)}


@pytest.mark.slow
def test_cost_aware_training_runs_under_the_p0_execution_rules_and_registers_them(trained: dict):
    params, world, fit = trained["params"], trained["world"], trained["fit"]
    block = fit.info["cost_aware"]
    assert block["execution"] == {"deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True}
    assert block["short_slope_fixed"] is True and block["identity_max"] <= 1e-8 and (block["lambda_fee"], block["lambda_gross"]) == (0.3, 0.1)
    grad = block["grad_terms"]
    assert set(grad["median"]) == {"norm_pred", "norm_fee", "norm_gross", "clip_rate", "cos_pred_fee", "cos_pred_gross", "cos_fee_gross"}
    assert grad["n_steps"] == grad["epochs"] * block["n_chunks"] and grad["directions"]["fills"]["long"] + grad["directions"]["fills"]["short"] > 0
    again = ca.fit_predict_cost_aware(world, params, 0, 5)
    assert np.array_equal(again.pred_test, fit.pred_test) and again.info["cost_aware"] == block  # 同种子确定
    _, _, row, _ = ai.fit_fold(world, params, 0, 5)
    assert row["cost_aware"]["execution"] == block["execution"] and "grad_terms" in row["cost_aware"]
    old_rules = dataclasses.replace(params.rules, deadband_post_scale=False, order_risk_review=False, order_review_conservative=False)
    old = ca.fit_predict_cost_aware(world, dataclasses.replace(params, rules=old_rules), 0, 5)
    assert old_rules.phase20 is False and "execution" not in old.info["cost_aware"]  # 三个执行开关全关：登记与阶段十九逐字节同构
    assert not np.array_equal(old.pred_test, fit.pred_test)  # 旧执行规则下训练内回放的成交不同，预测随之不同


@pytest.mark.slow
def test_cost_aware_trading_terms_still_refuse_the_calendar_and_the_weak_filter(trained: dict):
    params, world = trained["params"], trained["world"]
    calendar = dataclasses.replace(params, rules=dataclasses.replace(params.rules, decision_stride_days=3))
    with pytest.raises(ValueError, match="纯监督路径"):
        ca.fit_predict_cost_aware(world, calendar, 0, 5)
    weak = dataclasses.replace(params, rules=dataclasses.replace(params.rules, weak_entry_filter_quantile=0.1))
    with pytest.raises(ValueError, match="weak_entry_filter"):
        ca.fit_predict_cost_aware(world, weak, 0, 5)
    pure = ca.fit_predict_cost_aware(world, dataclasses.replace(weak, cost_aware=ca.CostAwareParams(lambda_fee=0.0, lambda_gross=0.0)), 0, 5)  # 纯监督快速路径不回放：滤网可用
    assert pure.info["cost_aware"]["lambda_fee"] == 0.0 and "execution" not in pure.info["cost_aware"]


# ======================================================================================
# 五、完整流水线冒烟：登记块、报告抬头 / 小节与逐笔事件落盘
# ======================================================================================
@pytest.mark.slow
def test_pipeline_smoke_with_the_weak_filter_registers_the_block_and_saves_events(tmp_path):
    trading = {"order_review_conservative": True, "weak_entry_filter_quantile": 0.1, "weak_entry_filter_lookback_days": 10}
    cfg = T10.redirected(AI_DIR / "p18_or_c0_seq.yaml", tmp_path, trading=trading)  # 纯监督骨架：滤网只配零训练回放或纯监督路径
    summary = ai.run_indep_ai(cfg, smoke=True, console=T10.quiet())
    block, base_tag = summary["weak_entry_filter"], summary["cost"]["base_tag"]
    assert summary["stage"] == ai.STAGE_P20 and (block["quantile"], block["lookback_days"], block["rule"]) == (0.1, 10, bt.WEAK_ENTRY_FILTER_RULE)
    assert set(block["base"]) == set(summary["runs"]) and all(item["rule"] == bt.ORDER_REVIEW_CONSERVATIVE_RULE for item in summary["order_review"]["base"].values())
    files = {path.name for path in (tmp_path / "outputs" / "smoke_mlp_multitask").iterdir()}
    for unit, item in block["base"].items():
        levels = summary["runs"][unit]["levels"]
        assert item == levels[base_tag]["weak_entry_filter"] and all("weak_entry_filter" in level for level in levels.values())
        assert item["n_weak_stay"] + item["n_weak_exit"] == item["n_rejected"] and item["n_candidate_days"] >= item["n_history_short_days"]
        assert (f"weak_entry_filter_events_{unit}.csv" in files) == (item["n_rejected"] > 0)
        if item["n_rejected"]:
            events = pl.read_csv(tmp_path / "outputs" / "smoke_mlp_multitask" / f"weak_entry_filter_events_{unit}.csv")
            assert events.columns == list(bt.WEAK_FILTER_SCHEMA) and events.height == item["n_rejected"] and set(events["action"]) <= {bt.WEAK_STAY, bt.WEAK_EXIT}
            assert events["n_history_days"].min() >= 10 and (events["score"].abs() <= events["threshold"] + 1e-15).all()
    markdown = rp.summary_markdown(summary)
    assert "弱信号滤网触发统计" in markdown and "弱信号滤网：" in "\n".join(rp.summary_header(summary)) and "订单复核：" in markdown
    resolved = yaml.safe_load(ai.snapshot(cfg, ai.load_params(cfg)))["resolved"]["trading"]
    assert (resolved["weak_entry_filter_quantile"], resolved["weak_entry_filter_lookback_days"], resolved["order_review_conservative"]) == (0.1, 10, True)
    off = ai.run_indep_ai(
        T10.redirected(AI_DIR / "p18_or_c0_seq.yaml", tmp_path / "off", trading={"order_review_conservative": True}), smoke=True, save=False, console=T10.quiet(),
    )
    assert "weak_entry_filter" not in off and all("weak_entry_filter" not in level for run in off["runs"].values() for level in run["levels"].values())
    assert "弱信号滤网" not in rp.summary_markdown(off) and off["stage"] == ai.STAGE_P19  # 只有保守订单复核：仍标阶段十九


@pytest.mark.slow
def test_stage2_training_config_smoke_trains_under_the_p0_execution_rules():
    summary = ai.run_indep_ai(_cfg("p20_t1_c2_f03"), smoke=True, save=False, console=T10.quiet())
    execution = {"deadband_post_scale": True, "order_risk_review": True, "order_review_conservative": True}
    assert summary["stage"] == ai.STAGE_P20 and (summary["model"]["cost_aware"]["lambda_fee"], summary["model"]["n_params"]) == (0.3, 9637)
    for run in summary["runs"].values():
        for folds in run["training"]["members"].values():
            assert folds and all(fold["cost_aware"]["execution"] == execution and "grad_terms" in fold["cost_aware"] for fold in folds)
            assert all(fold["cost_aware"]["identity_max"] <= 1e-8 for fold in folds)
    review = summary["order_review"]
    assert set(review["base"]) == set(summary["runs"]) and all(item["rule"] == bt.ORDER_REVIEW_CONSERVATIVE_RULE for item in review["base"].values())
    assert "weak_entry_filter" not in summary and all("weak_entry_filter" not in level for run in summary["runs"].values() for level in run["levels"].values())
    markdown = rp.summary_markdown(summary)
    assert "阶段二十" in markdown and "弱信号滤网" not in markdown and summary.get("reused_predictions_from") is None
