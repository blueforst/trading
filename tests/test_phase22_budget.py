"""阶段二十二 P0-C：六时点组合账户（B）、九种子集成的重建链（C）与部分调仓（D）（docs/PHASE22_REGISTER.md 第 4 节）。

一、``trading.phase_budget`` / ``resize_fraction`` 默认关闭、字段位置与取值校验、未声明时不进快照 / 配置行 / 输入指纹；
二、回分的纯函数（拆腿、回分规则、净额动作）；
三、B 的退化等价：只给一个相位时账本 / 成交 / 计数 / 复核汇总 / 敞口追踪与 A 的单相位回放逐字节相同（连续数量、离散数量、
    非保守复核、资金费过滤四种设置；合成面板上价格、资金费与缺线都在变）；
四、B 的六时点：一个账户、每个子策略每天在自己的相位决策一次、自己的目标先过 A 的流水线、合并账本上的净敞口上限成立（总名义上限只禁止
    新增）、数量守恒、逐子策略归因之和 = 账户；子策略自己的平仓只平掉自己的仓位（其余子策略的仓位留在合并账本里）；
    相反订单在同一合约上内部净额（完全抵消时没有外部成交、两个子持仓互相转移；定仓只有一半时只对净额成交一笔）；
    不支持的参数直接报错；
五、D：部分调仓的 resize 成交恰是 A 的一半，其余成交不变；
六、C：九种子重建链在伪造的按折完成标记上逐位复现组级预测，缺标记 / 指纹不符 / 行下标不符 / 对不上入库文件都拒绝；
    已入库的两个源训练运行里 189 个标记的输入指纹就是登记的那一个（只读；本地没有这些文件时跳过）。
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

import scripts.run_phase22_cells as entry
from scripts.diagnose_phase16_turnover import _synthetic_predictions
import test_phase18_order_review as T18
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import execution as ex
from src.indep_ai import order_review as orv
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
PHASES = (0, 4, 8, 12, 16, 20)
COST = bt.CostSpec(0.0008, 0.0008)
BASE: bt.TradingRules = T18.rules(order_risk_review=True, order_review_conservative=True)  # 统一 P0 执行基线里的三个开关
MAPPED = {"signal_mode": bt.CS_DEMEAN, "weight_state_mode": bt.MTM, "decision_hours": 24}


def predictions(spec: dict[int, dict[int, tuple[float, float]]]) -> bt.Predictions:
    """多个决策时点的样本外预测：``{小时下标: {合约: (分数, sigma_day)}}``。"""
    hours, symbols, scores, sigma = [], [], [], []
    for hour, hits in spec.items():
        for j, (score, day_sigma) in hits.items():
            hours.append(hour)
            symbols.append(j)
            scores.append(score)
            sigma.append(day_sigma)
    return bt.Predictions(
        np.asarray(hours, dtype=np.int64), np.asarray(symbols, dtype=np.int64), np.asarray(scores, dtype=np.float64), np.asarray(sigma, dtype=np.float64)
    )


def shifted(preds: bt.Predictions, offset: int) -> bt.Predictions:
    """同一份合成预测整体挪到另一个 UTC 相位（六时点的每个子策略各读自己相位的预测）。"""
    return bt.Predictions(preds.hour_idx + offset, preds.symbol_idx, preds.y_hat + 0.0004 * math.sin(offset), preds.sigma_day)


@pytest.fixture(scope="module")
def matrix() -> dict:
    return ce.load_matrix(REPO_ROOT)


@pytest.fixture(scope="module")
def smoke() -> SimpleNamespace:
    """合成面板（价格、资金费、缺线都在变）上的世界：``midnight`` 是只在 UTC 00 决策的预测，``six`` 是六个相位各一份。"""
    params = ai.smoke_params(ai.load_params(yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))))
    world = ai.build_world(params, smoke=True)
    dense = world.dense
    pools = un.monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe).pools
    midnight = _synthetic_predictions(dense, pools, world.oos_start, world.oos_end, seed=7)
    parts = [midnight, *(shifted(midnight, offset) for offset in PHASES[1:])]
    six = bt.Predictions(
        np.concatenate([part.hour_idx for part in parts]), np.concatenate([part.symbol_idx for part in parts]),
        np.concatenate([part.y_hat for part in parts]), np.concatenate([part.sigma_day for part in parts]),
    )
    return SimpleNamespace(params=params, world=world, dense=dense, pools=pools, midnight=midnight, six=six)


def run(dense, pools, preds, trading, *, end, cost=COST, **kwargs) -> bt.BacktestResult:
    return bt.run_backtest(dense, pools, preds, trading, cost, start=dense.time_of(0), end=dense.time_of(end), **kwargs)


def replay(world, pools, preds, trading, **kwargs) -> bt.BacktestResult:
    return bt.run_backtest(
        world.dense, pools, preds, trading, COST, start=world.oos_start, end=world.oos_end, aux=world.aux, folds=world.folds, **kwargs
    )


def assert_same(a: bt.BacktestResult, b: bt.BacktestResult) -> None:
    """B 的单相位回放与 A 的单相位回放逐字节相同：账本、成交、逐币种、诊断、计数、损益、复核汇总与敞口追踪。"""
    assert a.ledger.equals(b.ledger) and a.fills.equals(b.fills) and a.symbols.equals(b.symbols) and a.trace.equals(b.trace)
    assert a.counts == b.counts and a.pnl == b.pnl and a.identity_error == b.identity_error
    assert a.max_target_leverage == b.max_target_leverage and a.max_mtm_leverage == b.max_mtm_leverage
    assert a.review == b.review and a.exposure.decisions == b.exposure.decisions and a.exposure.contracts == b.exposure.contracts
    assert np.array_equal(a.equity, b.equity)
    assert (a.funding_filter is None) == (b.funding_filter is None)
    if a.funding_filter is not None:
        assert a.funding_filter["events"].equals(b.funding_filter["events"]) and a.funding_filter["counts"] == b.funding_filter["counts"]
    assert (a.execution is None) == (b.execution is None)
    if a.execution is not None:
        assert a.execution["events"].equals(b.execution["events"]) and a.execution["counts"] == b.execution["counts"]


def evaluate(result: bt.BacktestResult) -> dict:
    return bt.evaluate(result, btc_ret={}, with_series=False)


# ======================================================================================
# 一、默认关闭、字段位置、取值校验、快照 / 配置行 / 指纹
# ======================================================================================
def test_switches_default_off_sit_before_decision_hours_and_are_validated():
    base = bt.TradingRules()
    assert base.phase_budget is None and base.resize_fraction is None and not base.phase22c
    assert bt.PHASE22C_TRADING_KEYS == ("phase_budget", "resize_fraction")
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names[names.index("min_notional") - 2:names.index("min_notional")] == ["phase_budget", "resize_fraction"]  # 排在 P0-B 的离散数量键之前
    assert names[names.index("min_notional_strict") + 1] == "decision_hours"  # P0-B 的位置锁不动
    single = bt.TradingRules(phase_budget=[0, 4], **MAPPED)  # YAML 列表统一成元组
    assert single.phase_budget == (0, 4) and single.phase22c
    assert bt.TradingRules(resize_fraction=0.5, **MAPPED).phase22c and bt.TradingRules(resize_fraction=1.0, **MAPPED).phase_budget is None
    for wrong in ([4, 0], [0, True], [24], [0, 0], []):  # 不是升序 / 布尔不是整数 / 超出 0 ~ 23 / 重复的相位 / 空
        with pytest.raises(ValueError, match="phase_budget 必须是 0 ~ 23"):
            bt.TradingRules(phase_budget=wrong, **MAPPED)
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(phase_budget=[0])  # 阶段九原映射上没有账户级约束
    with pytest.raises(ValueError, match="不与 resize_fraction 同时使用"):
        bt.TradingRules(phase_budget=[0], resize_fraction=0.5, **MAPPED)
    for extra in ({"no_reversal": True}, {"crash_guard": bt.CrashGuard()}, {"calibration": bt.Calibration()}, {"decision_stride_days": 2},
                  {"weak_entry_filter_quantile": 0.1, "weak_entry_filter_lookback_days": 60}):
        with pytest.raises(ValueError, match="不支持崩盘防线"):
            bt.TradingRules(phase_budget=[0], **MAPPED, **extra)
    for wrong in ({"signal_mode": bt.RAW}, {"signal_mode": bt.CS_ZSCORE}, {"weight_state_mode": bt.TARGET}, {"decision_hours": 4}):
        with pytest.raises(ValueError, match="只配 cs_demean 信号"):
            bt.TradingRules(phase_budget=[0, 4, 8, 12, 16, 20], **{**MAPPED, **wrong})
    for wrong in (0.0, 1.5, -0.5):
        with pytest.raises(ValueError, match="resize_fraction 必须在"):
            bt.TradingRules(resize_fraction=wrong, **MAPPED)
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(resize_fraction=0.5)
    assert not bt.TradingRules(**MAPPED).phase22c  # 阶段十映射本身不打开 P0-C


def test_undeclared_switches_stay_out_of_snapshot_config_line_and_fingerprint():
    cfg = yaml.safe_load((AI_DIR / "p17_db_c0_seq.yaml").read_text(encoding="utf-8"))
    params = ai.load_params(cfg)
    document = yaml.safe_load(ai.snapshot(cfg, params))
    for key in bt.PHASE22C_TRADING_KEYS:
        assert key not in document["resolved"]["trading"] and key not in document["config"].get("trading", {})  # 未声明的键不进快照
    line = params.config_line()
    assert "六时点组合账户" not in line and "部分调仓" not in line
    budget = {**cfg, "trading": {**cfg["trading"], "phase_budget": list(PHASES)}}
    on = ai.load_params(budget)
    resolved = yaml.safe_load(ai.snapshot(budget, on))["resolved"]["trading"]
    assert resolved["phase_budget"] == list(PHASES) and "resize_fraction" not in resolved
    assert "六时点组合账户（00 / 04 / 08 / 12 / 16 / 20 UTC" in on.config_line() and bt.PHASE_BUDGET_RULE in on.config_line()
    partial = {**cfg, "trading": {**cfg["trading"], "resize_fraction": 0.5}}
    d = ai.load_params(partial)
    assert yaml.safe_load(ai.snapshot(partial, d))["resolved"]["trading"]["resize_fraction"] == 0.5
    assert "部分调仓（比例 0.5" in d.config_line() and bt.RESIZE_FRACTION_RULE in d.config_line()
    world = ai.build_world(ai.smoke_params(params), smoke=True)
    base = ai.world_fingerprint(world, ai.smoke_params(params))
    assert ai.world_fingerprint(world, ai.smoke_params(on)) != base and ai.world_fingerprint(world, ai.smoke_params(d)) != base  # 只有声明时才进指纹
    assert ai.world_fingerprint(world, ai.smoke_params(ai.load_params(cfg))) == base


# ======================================================================================
# 二、回分的纯函数
# ======================================================================================
def test_split_and_allocate_follow_the_registered_rule():
    split = ex.split_sub_change
    assert split(0.0, 3.0) == (0.0, 3.0) and split(2.0, 5.0) == (0.0, 3.0)  # 开仓 / 加仓：全部是新增风险
    assert split(5.0, 2.0) == (-3.0, 0.0) and split(5.0, 0.0) == (-5.0, 0.0)  # 减仓 / 平仓：只减仓
    assert split(5.0, -2.0) == (-5.0, -2.0) and split(-4.0, 4.0) == (4.0, 4.0)  # 反手 = 全平 + 全开
    allocate = ex.allocate_sub_positions
    assert allocate([0.0, 0.0], [3.0, -1.0], 2.0) == [3.0, -1.0]  # 合并目标恰好成交：各得其目标
    assert allocate([0.0, 0.0], [2.0, -2.0], 0.0) == [2.0, -2.0]  # 相反订单完全抵消：没有外部成交，两个子持仓互相转移
    assert allocate([1.0, 1.0], [4.0, -2.0], 2.0) == [4.0, -2.0]  # 平旧 + 开新全部成交
    assert allocate([1.0, 1.0], [4.0, -2.0], 1.0) == [1.0, 0.0]  # 平旧成交、新腿被拒
    assert allocate([1.0, 1.0], [4.0, -2.0], 1.5) == pytest.approx([2.5, -1.0])  # 新腿只成交一半
    assert allocate([0.0, 0.0], [3.0, -6.0], -1.5) == pytest.approx([1.5, -3.0])  # 两个新腿按幅度等比（3 与 −6）
    assert allocate([2.0, 0.0], [0.0, 6.0], 0.0) == [0.0, 0.0]  # 只减仓照常成交、新增风险全部被拒
    assert allocate([2.0, 0.0], [0.0, 6.0], 2.0) == pytest.approx([0.0, 2.0])  # 新腿只成交了 2：减仓照常、新腿按成交后的数量回分
    assert allocate([5.0, 0.0], [-2.0, 0.0], 5.0) == [5.0, 0.0]  # 不豁免模式下整张反手作废：持仓原样
    assert allocate([5.0, 0.0], [-2.0, 0.0], 0.0) == [0.0, 0.0]  # 反手的新腿下不了单：只平旧仓
    assert allocate([5.0, 5.0], [0.0, 0.0], 5.0) == pytest.approx([2.5, 2.5])  # 两个减仓都只成交一半：按比例等比
    assert allocate([5.0, 5.0], [2.5, 2.5], 5.0) == pytest.approx([2.5, 2.5])  # 账户级减仓按子持仓数量等比回分
    assert allocate([1.0, 2.0], [1.0, 2.0], 3.0) == [1.0, 2.0] and allocate([0.5, 0.5], [0.9, 0.1], 0.8) == pytest.approx([0.7, 0.1])
    for before, intended, executed in (
        ([0.0, 0.0], [3.0, -1.0], 2.0), ([1.0, 1.0], [4.0, -2.0], 1.5), ([5.0, 5.0], [0.0, 0.0], 5.0), ([2.0, 0.0], [0.0, 6.0], 2.0),
        ([1.0, -3.0, 2.0], [-1.0, -3.0, 0.0], 0.0), ([0.5, 0.5], [0.9, 0.1], 0.8),
    ):
        after = allocate(before, intended, executed)
        assert math.fsum(after) == pytest.approx(executed, abs=1e-12, rel=0)
        assert all(new == old or (new - old) * (target - old) > 0.0 for old, new, target in zip(before, after, intended, strict=True))  # 只朝自己指令的方向变


def test_net_fill_kind_derives_from_the_merged_change():
    def order(kind: str):
        return type("Order", (), {"kind": kind})()

    assert ex._net_fill_kind([order(bt.OPEN), order(bt.OPEN)], False, 0.0, 0.5) == bt.OPEN
    assert ex._net_fill_kind([order(bt.OPEN), order(bt.EXIT_POOL)], False, 0.3, 0.0) == bt.EXIT_POOL  # 净持仓归零：退池优先
    assert ex._net_fill_kind([order(bt.EXIT_POOL), order(bt.OPEN)], False, 0.3, 0.1) == bt.RESIZE  # 一个子策略退池、别的子策略仍持有：净持仓没有归零
    assert ex._net_fill_kind([order(bt.OPEN), order(bt.OPEN)], True, 0.0, 0.5) == bt.RISK_REDUCE  # 账户级必要减仓
    assert ex._net_fill_kind([order(bt.OPEN), order(bt.OPEN)], True, 0.3, 0.0) == bt.EXIT  # 减到归零按合并变化记平仓
    assert ex._net_fill_kind([order(bt.OPEN), order(bt.OPEN)], False, 0.3, -0.2) == bt.REVERSE
    assert ex._net_fill_kind([order(bt.OPEN), order(bt.OPEN)], False, 0.3, 0.0) == bt.EXIT
    assert ex._net_fill_kind([order(bt.OPEN), order(bt.OPEN)], False, 0.3, 0.4) == bt.RESIZE


# ======================================================================================
# 三、B 的退化等价（只给一个相位 = A 的单相位回放）
# ======================================================================================
@pytest.mark.parametrize("name", ["连续数量", "离散数量", "非保守复核", "资金费过滤"])
def test_single_phase_budget_is_byte_identical_to_the_a_path_single_phase_replay(smoke, name: str):
    rules = BASE
    if name == "离散数量":
        rules = dataclasses.replace(rules, initial_equity=1000.0, min_notional=5.0)
    elif name == "非保守复核":
        rules = dataclasses.replace(rules, order_review_conservative=False)
    elif name == "资金费过滤":
        rules = dataclasses.replace(rules, funding_filter_24h_cap=0.0003)
    plain = replay(smoke.world, smoke.pools, smoke.midnight, rules)
    single = replay(smoke.world, smoke.pools, smoke.midnight, dataclasses.replace(rules, phase_budget=(0,)))
    assert plain.budget is None and single.budget is not None and single.budget["view_multiplier"] == 1
    assert_same(plain, single)
    assert plain.counts["n_fills"] > 10 and plain.counts["n_decisions"] >= 20  # 合成世界真的在交易
    assert single.budget["n_budget_decisions"] == [plain.counts["n_decisions"]] and single.budget["n_budget_fills"] == [plain.counts["n_fills"]]
    assert single.budget["sub_pnl"][0]["open_end"] == plain.counts["n_open_end"]


# ======================================================================================
# 四、B 的六时点
# ======================================================================================
def test_six_phase_budget_runs_one_account_and_keeps_the_identity(smoke):
    result = replay(smoke.world, smoke.pools, smoke.six, dataclasses.replace(BASE, phase_budget=PHASES))
    budget, level = result.budget, evaluate(result)
    n_days = int((smoke.world.dense.hour_index(smoke.world.oos_end) - smoke.world.dense.hour_index(smoke.world.oos_start) + 1 + 23) // 24)
    assert budget["phases"] == list(PHASES) and budget["budget_share"] == pytest.approx(1 / 6) and budget["view_multiplier"] == 6
    assert budget["n_budget_decisions"] == [n_days] * 6 and result.counts["n_decisions"] == 6 * n_days  # 每个子策略每天在自己的相位决策一次
    assert sum(budget["n_budget_orders"]) >= result.counts["n_orders"] >= 6 * n_days
    assert budget["n_budget_max_identity_error"] <= 1e-12 and result.identity_error < 1e-9
    # 决策时点的合并目标杠杆（账户单位）= 各决策点合并目标总名义 ÷ 相位数：每个子策略自己的目标先过 A 的流水线（按它那份预算），其余子策略的
    # 保留仓位按盯市计入——不再把「自己 + 其余」一起缩放后回减
    assert result.max_target_leverage == max(row["target_gross"] for row in result.exposure.decisions) / 6
    assert result.review["n_eff_breach"] <= result.review["n_pre_breach"] and result.review["net_cap"] == BASE.net_exposure_cap
    for row in result.exposure.decisions:  # 合并的有效订单组合：净敞口在账户级上限内（上限乘 6 判定；无解的决策点除外）；总名义不高于上限，
        if not row["infeasible"]:  # 也不高于复核之前——其余子策略的保留仓位随价格漂移造成的小幅超出只禁止新增，由它们各自的下一个决策点收缩
            assert abs(row["eff_net"]) <= 6 * BASE.net_exposure_cap + 1e-9
            assert row["eff_gross"] <= max(6 * BASE.max_gross_leverage, row["pre_gross"]) + 1e-9
    assert abs(result.pnl["sum_price_pnl"] - result.pnl["sum_fees"]) > 1e-6 and sum(budget["n_budget_fills"]) >= result.counts["n_fills"]
    assert sum(part["fees"] for part in budget["sub_pnl"]) == pytest.approx(result.pnl["sum_fees"], rel=1e-9, abs=1e-12)  # 手续费按变动幅度分摊
    assert sum(part["funding"] for part in budget["sub_pnl"]) == pytest.approx(result.pnl["sum_funding"], rel=1e-9, abs=1e-12)  # 资金费按子持仓分摊
    assert level["phase22c"]["phase_budget"]["n_budget_internal_offset"] == budget["n_budget_internal_offset"] and "resize_fraction" not in level["phase22c"]
    assert float(result.ledger["equity"][-1] - 1.0) == pytest.approx(result.pnl["net"], abs=1e-12)


def test_opposite_orders_on_one_symbol_net_internally():
    """相位 00 的子策略做多首币、相位 04 的子策略做空首币，两道指令都因缺线顺延到同一小时成交（零手续费，两次决策的权益相同）：
    同一定仓权重 → 完全抵消、没有外部成交、两个子持仓互相转移（数量守恒、各记各的）；定仓只有一半时 → 只对净额成交一笔。"""
    spec = {
        0: {0: (0.004, 0.02), 1: (0.0021, 0.02), 2: (-0.0021, 0.02), 3: (-0.004, 0.02)},
        4: {0: (-0.004, 0.02), 1: (0.004, 0.02), 2: (0.0021, 0.02), 3: (-0.0021, 0.02)},
    }
    for second_sigma, offset_fills in ((0.02, 0), (0.04, 1)):
        dense = T18.make_dense(n=4, hours=120, invalid=tuple((0, hour) for hour in range(0, 7)))  # 价格恒为 1
        pools = T18.make_pools(dense, dense.time_of(119))
        preds = predictions({0: spec[0], 4: {**spec[4], 0: (-0.004, second_sigma)}})
        result = run(dense, pools, preds, dataclasses.replace(BASE, phase_budget=PHASES), end=119, cost=bt.CostSpec(0.0, 0.0))
        budget = result.budget
        first = result.fills.filter((pl.col("symbol") == dense.symbols[0]) & (pl.col("time") == dense.time_of(7)))
        assert first.height == offset_fills and budget["n_budget_netted_fills"] == offset_fills and budget["n_budget_internal_offset"] == 1
        assert result.counts["n_fills"] == 6 + offset_fills and budget["n_budget_account_reduces"] == 0
        assert [part["open_end"] for part in budget["sub_pnl"]] == [4, 4, 0, 0, 0, 0]  # 各记各的：两个子策略各自持有四个合约
        assert result.counts["n_open_end"] == 2 + offset_fills  # 账户净持仓：首币完全抵消时不在持仓里；第 2 币在两个不同小时各成交一笔、净持仓为 0
        if offset_fills:
            assert float(first["qty_delta"][0]) == (float(bt.base_weight(0.02, BASE)) - float(bt.base_weight(second_sigma, BASE))) / 6.0
            assert first["kind"][0] == bt.OPEN
        assert budget["n_budget_max_identity_error"] <= 1e-12 and result.identity_error < 1e-12  # 各子策略数量之和 = 真实持仓
        assert budget["n_budget_internal_offset"] == 1 and budget["internal_offset_notional"] == pytest.approx(
            float(bt.base_weight(0.02, BASE)) / 6.0 + float(bt.base_weight(second_sigma, BASE)) / 6.0 - (offset_fills and float(first["qty_delta"][0]) or 0.0)
        )


def test_one_subs_exit_only_closes_its_own_position(monkeypatch):
    """相位 00 与相位 04 的子策略先后在同一份预测上建仓；第二天相位 00 在首币上的信号消失 → 只平掉自己的那一份，相位 04 的仓位原样留着：
    账户持仓减半、这一笔记成同向减仓而不是反手、没有被记成反向持仓的子策略；送到复核里的是「平仓落在其余子策略的保留仓位上」的合并目标与
    基线，复核不会再把整个合约归零（真实数据上这个缺陷让 B 的成交笔数涨到 A 的 27 倍）。"""
    dense = T18.make_dense(n=4, hours=120)
    assert dense.time_of(0).hour == 0 and dense.time_of(4).hour == 4 and dense.time_of(28).hour == 4
    pools = T18.make_pools(dense, dense.time_of(119))
    held = {0: (0.004, 0.02), 1: (0.0021, 0.02), 2: (-0.0021, 0.02), 3: (-0.004, 0.02)}
    gone = {**held, 0: (-0.002, 0.02)}  # 截面去均值后首币的分数 −0.0005：低于平仓门槛、没到反手门槛
    preds = predictions({0: held, 4: held, 24: gone, 28: held})
    seen: list[tuple] = []
    original = orv.review_orders

    def capture(plan, **kwargs):  # 只读：记下首币每次进复核时的合并目标、基线、保留仓位与结论
        items, review = original(plan, **kwargs)
        if kwargs.get("bases") and 0 in plan:
            seen.append((plan[0], kwargs["bases"][0], kwargs["retained"][0], items[0].label, items[0].effective))
        return items, review

    monkeypatch.setattr(orv, "review_orders", capture)
    result = run(dense, pools, preds, dataclasses.replace(BASE, phase_budget=PHASES), end=119, cost=bt.CostSpec(0.0, 0.0))
    weight = float(bt.base_weight(0.02, BASE))
    share = weight / 6.0
    first = result.fills.filter(pl.col("symbol") == dense.symbols[0]).sort("time")
    assert first.height == 3 and first["kind"].to_list() == [bt.OPEN, bt.RESIZE, bt.RESIZE]  # 建仓、另一份建仓（合并后是同向加仓）、只平一份
    assert abs(float(first["qty_delta"][0]) - share) < 1e-15 and abs(float(first["qty_delta"][2]) + share) < 1e-15
    assert bt.REVERSE not in result.fills["kind"].to_list() and result.counts["n_fills"] == 9
    assert [part["open_end"] for part in result.budget["sub_pnl"]] == [3, 4, 0, 0, 0, 0] and result.counts["n_open_end"] == 4
    exit_seen = [row for row in seen if row[0][0] == bt.EXIT]
    assert len(exit_seen) == 1
    _, base, retained, label, effective = exit_seen[0]
    assert base == pytest.approx(weight) and retained == pytest.approx(2 * weight) and exit_seen[0][0][1] == pytest.approx(weight)
    assert label == bt.EXIT and effective == pytest.approx(weight)  # 复核结论：平仓成交后合约上留着相位 04 的那一份
    assert [row[0] for row in seen][:2] == [(bt.OPEN, pytest.approx(weight)), (bt.OPEN, pytest.approx(2 * weight))]  # 第二份建仓的合并目标 = 两份之和
    assert [row[1] for row in seen][:2] == [0.0, pytest.approx(weight)] and seen[1][3] == bt.OPEN


@pytest.mark.parametrize("conservative", [False, True])
def test_review_with_protected_bases_only_squeezes_the_add_above_the_floor(conservative: bool):
    """``bases``：平仓 / 同向减仓之后合约上留下基线（其余子策略的保留仓位），其余指令只压「目标 − 基线」这一段新增——反手的新腿压到 0
    就降级为只平旧仓、落在基线上；必要减仓对基线是账户级的。``bases`` 缺省时（A）逐位不变。"""
    common = dict(pending={}, frozen=set(), exit_kinds=ex.EXIT_KINDS, exit_label=bt.EXIT, conservative=conservative)
    items, review = orv.review_orders({0: ("resize", 0.40)}, bases={0: 0.20}, retained={0: 0.30}, net_cap=1.2, gross_cap=0.35, **common)
    assert items[0].label == bt.RESIZE and items[0].weight == pytest.approx(0.35) and items[0].effective == pytest.approx(0.35)
    assert items[0].note == orv.COMPRESSED and review["n_review_compressed"] == 1  # 合并保留 0.30、目标 0.40：只容得下 0.05 的新增（0.20 里压掉 3/4）
    items, _ = orv.review_orders({0: ("reverse", 0.50)}, bases={0: 0.20}, retained={0: 0.10}, net_cap=0.20, gross_cap=10.0, **common)
    assert items[0] == orv.ReviewItem(bt.EXIT, pytest.approx(0.20), pytest.approx(0.20), orv.CUT, carried=False, cancel=False)
    items, review = orv.review_orders({0: (bt.EXIT, 0.20)}, bases={0: 0.20}, retained={0: 0.30, 1: 0.50}, net_cap=0.60, gross_cap=10.0, **common)
    # 净敞口 0.80 > 0.60：基线 0.20 与另一个合约的 0.50 都可减 → 同一系数 6/7；平仓自己的那一份（0.30 → 0.20）受保护
    assert items[0].label == orv.RISK_REDUCE and items[0].effective == pytest.approx(0.20 * 6 / 7)
    assert items[1].label == orv.RISK_REDUCE and items[1].effective == pytest.approx(0.50 * 6 / 7)
    assert review["forced"]["before"] == {0: pytest.approx(0.20), 1: pytest.approx(0.50)} and review["forced"].get("scale") in (None, pytest.approx(6 / 7))
    plain, review = orv.review_orders({0: (bt.EXIT, 0.20)}, retained={0: 0.30, 1: 0.50}, net_cap=0.60, gross_cap=10.0, **common)  # A 的口径：平仓归零、不进候选
    assert plain[0] == orv.ReviewItem(bt.EXIT, 0.0, 0.0, None, carried=False, cancel=False) and "forced" not in review
    if conservative:
        assert plain[1].label == orv.RISK_REDUCE and plain[1].effective == pytest.approx(0.30)  # 只能减另一个合约：0.30 + 0.30 = 0.60


def test_budget_engine_refuses_unsupported_inputs(smoke):
    rules = dataclasses.replace(BASE, phase_budget=PHASES)
    preds, world, pools = smoke.midnight, smoke.world, smoke.pools
    with pytest.raises(ValueError, match="不做单相位重放"):
        replay(world, pools, preds, rules, phase_hours=(0,))
    for kwargs, word in (
        ({"decision_trace": []}, "决策追踪"), ({"reward_probe": []}, "奖励探针"), ({"flat_windows": [(0, 24)]}, "强制空仓窗口"),
        ({"init_state": bt.BacktestState({}, {}, 1.0, ())}, "分块续跑"), ({"exposure_trace": bt.ExposureTrace()}, "外部敞口追踪"),
        ({"return_state": True}, "return_state"), ({"decision_hook": lambda *args: None}, "决策钩子"), ({"reward_reject": {0: (0,)}}, "奖励拒单"),
    ):
        with pytest.raises(ValueError, match=f"不支持：.*{word}"):
            replay(world, pools, preds, rules, **kwargs)


# ======================================================================================
# 五、D：部分调仓
# ======================================================================================
def test_partial_resize_executes_half_of_the_optional_same_direction_change():
    assert bt._partial_resize(bt.TradingRules(), 0.10, 0.04) == 0.10  # 开关关闭时原样返回
    assert bt._partial_resize(bt.TradingRules(resize_fraction=0.5, **MAPPED), 0.10, 0.04) == pytest.approx(0.07)
    dense = T18.make_dense(n=3, hours=120)  # 价格恒为 1
    pools = T18.make_pools(dense, dense.time_of(119))
    preds = predictions({0: {0: (0.004, 0.02), 1: (0.0, 0.02), 2: (0.0, 0.02)}, 24: {0: (0.004, 0.2), 1: (0.0, 0.02), 2: (0.0, 0.02)}})
    plain = run(dense, pools, preds, BASE, end=119)  # 第二天定仓权重变小 → 同向减仓（resize）
    partial = run(dense, pools, preds, dataclasses.replace(BASE, resize_fraction=0.5), end=119)
    resizes, cuts = plain.fills.filter(pl.col("kind") == bt.RESIZE), partial.fills.filter(pl.col("kind") == bt.RESIZE)
    assert resizes.height == cuts.height == 1 and resizes["time"][0] == cuts["time"][0] == dense.time_of(24)
    assert resizes["symbol"][0] == cuts["symbol"][0] == dense.symbols[0]
    assert float(cuts["qty_delta"][0]) == pytest.approx(0.5 * float(resizes["qty_delta"][0]), rel=1e-12)
    assert partial.fills.filter(pl.col("kind") != bt.RESIZE).equals(plain.fills.filter(pl.col("kind") != bt.RESIZE))  # 开仓 / 平仓 / 退池不变
    assert evaluate(partial)["phase22c"] == {"resize_fraction": 0.5} and "phase22c" not in evaluate(plain)
    assert float(plain.ledger["gross_notional"][-1]) < float(partial.ledger["gross_notional"][-1])  # D 留下了更大的敞口（只执行一半差额）


# ======================================================================================
# 六、C：九种子重建链
# ======================================================================================
@pytest.fixture(scope="module")
def nine_world(matrix) -> ai.World:
    return ai.build_world(ai.smoke_params(ce.object_params(REPO_ROOT, matrix, "G3F3-db06")), smoke=True)


def test_nine_seed_rebuild_reproduces_the_group_files_and_refuses_tampering(tmp_path, matrix, nine_world):
    world = nine_world
    entry._fabricate_nine(tmp_path, world, "G3F3-db06", matrix)
    source = tmp_path / "outputs/p21_g03_f03"
    expected = ce.TRAINING_FINGERPRINTS["outputs/p21_g03_f03"]
    rebuilt = ce.nine_seed_predictions(world, source, matrix, expected=expected)
    rows = np.concatenate([ai.split_indices(world.table, world.codes, k)[2] for k in range(len(world.folds))])
    assert rebuilt["n_markers"] == 9 * len(world.folds) and rebuilt["fingerprint"] == expected and rebuilt["group_check"].startswith("逐位复现")
    assert rebuilt["two_level_max_abs_diff"] <= 1e-15 and set(rebuilt["leave_one_out"]) == {"loo_g1", "loo_g2", "loo_g3"}
    assert rebuilt["nine"]["pred"].size == rows.size and all(member["pred"].size == rows.size for member in rebuilt["leave_one_out"].values())
    assert np.isfinite(rebuilt["nine"]["pred"]).all() and len(rebuilt["sha256"]) == 64
    (source / ai.FOLD_CACHE_DIR / "seed42_fold00.npz").unlink()
    with pytest.raises(ValueError, match="应当有"):
        ce.nine_seed_predictions(world, source, matrix, expected=expected)
    entry._fabricate_nine(tmp_path, world, "G3F3-db06", matrix)
    marker = source / ai.FOLD_CACHE_DIR / "seed42_fold00.npz"
    with np.load(marker, allow_pickle=False) as data:
        payload = {key: np.array(data[key]) for key in data.files}
    payload["fingerprint"] = np.array("0" * 32)
    np.savez(marker, **payload)
    with pytest.raises(ValueError, match="输入指纹"):
        ce.nine_seed_predictions(world, source, matrix, expected=expected)
    payload["fingerprint"], payload["rows"] = np.array(expected), payload["rows"] + 1  # 行下标与当前样本表的测试段不同
    np.savez(marker, **payload)
    with pytest.raises(ValueError, match="行下标"):
        ce.nine_seed_predictions(world, source, matrix, expected=expected)
    entry._fabricate_nine(tmp_path, world, "G3F3-db06", matrix)
    pl.read_parquet(source / "predictions_g2.parquet").with_columns(pl.col("y_hat") + 1e-9).write_parquet(source / "predictions_g2.parquet")
    with pytest.raises(ValueError, match="对不上已入库的 predictions_g2"):
        ce.nine_seed_predictions(world, source, matrix, expected=expected)
    with pytest.raises(ValueError, match="groups 与 seeds 不一致"):
        ce.nine_seed_predictions(world, source, {**matrix, "groups": matrix["groups"][:2]}, expected=expected)


def test_training_fingerprints_are_copied_from_the_register():
    text = (REPO_ROOT / "docs" / "PHASE22_REGISTER.md").read_text(encoding="utf-8")
    assert set(ce.TRAINING_FINGERPRINTS) == {"outputs/p20_t2_c2_f06", "outputs/p21_g03_f03"}
    assert all(fingerprint in text for fingerprint in ce.TRAINING_FINGERPRINTS.values())


@pytest.mark.slow
def test_landed_training_markers_carry_the_registered_fingerprint():
    """只读核对：已入库的两个源训练运行里，按折完成标记的输入指纹就是登记的那一个（本地没有这些文件时跳过）。"""
    for run_id, fingerprint in ce.TRAINING_FINGERPRINTS.items():
        folder = REPO_ROOT / run_id / ai.FOLD_CACHE_DIR
        if not folder.exists():
            pytest.skip(f"本地没有 {folder.as_posix()}")
        marks = sorted(folder.glob("seed*_fold*.npz"))
        assert len(marks) == 189
        seen = set()
        for path in marks:
            with np.load(path, allow_pickle=False) as data:
                seen.add(str(data["fingerprint"]))
        assert seen == {fingerprint}
