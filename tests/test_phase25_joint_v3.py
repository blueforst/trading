"""阶段二十五：联合统一账户层的 ``extra_ai_legs``（除主 AI 腿外再挂 1 ~ 2 条扩展 AI 腿；顶层键缺省 / 空列表 = 阶段二十四逐位相同）。

覆盖：
1. **全关零回归**：每份已入库 ``configs/joint/*.yaml`` 解析出 ``extra_ai == ()``；同一份配置「没有这个键」与「``extra_ai_legs: []``」
   解析结果相等；不挂扩展腿的冒烟运行两种写法的汇总逐键相同（除 created_at / elapsed_sec / 输出目录）、快照逐字节相同；
2. **手工行情上的 1 ~ 2 条扩展腿**：恒等式 ``equity − E0 = Σ 支柱 + Σ 轧差返还``（≤ 1e-13）；聚合 ``ai_*`` = 主腿 + Σ 扩展腿
   （用各腿自己的逐笔明细独立核对）；逐腿 ``xai_*`` 列齐全、费用非负；全账户永续名义不顶破 2.2×（额度扣其它 AI 腿）；
   保证金警戒低门槛触发时扩展腿同样等比减仓；两条腿同小时对手方向时轧差返还出现；钩子顺序 主腿 → 扩展腿（声明顺序）；
   ``ai_legs_attribution`` 的逐腿事实与相关矩阵键齐全；
3. **解析拒绝**：未知键、主腿没挂、名字重复 / 保留字 / 模式不符、budget 与五个预算键不一致、集成组与主腿不同、超过 2 条、
   ``group_preds_mode`` 缺失、币池配置与主腿相同、预测源不是一个目录、SHA-256 钉值不合法；
4. **阶段标签**：``p25_`` 前缀优先于开关标签；``p24_*`` 保持阶段二十四；
5. **编排冒烟**（慢）：一条 0.60x 扩展腿端到端跑通——组号单元 g1..g3 配对、汇总 / 快照 / 落盘文件齐全。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import REPO_ROOT, load_config
from src.indep_ai import backtester as bt
from src.joint import quad_pillar as qp
from src.joint import quad_pipeline as qd
from test_phase12a_quad_and_tcn import MAPPED, AI_COST, hand_dense, hand_predictions, read, redirected
from test_phase24_joint_v2 import hand_world, run_hand
from test_phase4_cta import T0
from test_phase6_tri_pillar import SYM

JOINT_DIR = REPO_ROOT / "configs" / "joint"
CAP_TOL = 1e-9  # 盘后名义杠杆「超过上限」的比较容差（与 quad_pipeline.CAP_TOL 同值）
FACT_KEYS = {"net_pnl", "ann_return", "ann_vol", "sharpe", "max_drawdown", "annual_one_way_turnover", "max_mtm_leverage", "n_days"}


# --------------------------------------------------------------------------------------
# 手工世界的扩展腿与配置条目
# --------------------------------------------------------------------------------------
def xai_leg(name: str, n: int, symbols: tuple[str, ...], scores: dict[int, dict[str, float]], **rules: Any) -> qp.AiLeg:
    """手工行情上的一条带名字的 AI 腿（与 test_phase12a 的 hand_leg 同一组常数；扩展腿用自己的稠密面板与月度币池）。"""
    dense = hand_dense(n, symbols, {16: 0.0001})
    return qp.AiLeg(dense, {T0: list(symbols)}, hand_predictions(dense, scores), bt.TradingRules(**{**MAPPED, **rules}), AI_COST, name=name)


def two_extra_legs(n: int = 160) -> tuple[qp.AiLeg, qp.AiLeg]:
    """两条互不相同、且与主腿不同合约的扩展腿：midcap 在 U 上第 4 小时做多、shortleg 在 V 上第 4 小时做空。"""
    return (
        xai_leg("midcap", n, ("U/USDT:USDT",), {4: {"U/USDT:USDT": 0.004}}, decision_hours=4, signal_mode=bt.RAW),
        xai_leg("shortleg", n, ("V/USDT:USDT",), {4: {"V/USDT:USDT": -0.004}}, decision_hours=4, signal_mode=bt.RAW),
    )


def budget_entry(base: dict[str, Any], name: str = "midcap_ai", budget: str = "0.60x") -> dict[str, Any]:
    """一份合法的 ``extra_ai_legs`` 条目：AI 段抄主腿，币池 Top-N 改小（不同的池），五个预算键 = 倍数 × 1.00x 基准。"""
    mult = float(budget[:-1])
    trading = dict(base["ai"]["trading"])
    trading.update({key: mult * base_value for key, base_value in zip(qd.AI_BUDGET_KEYS, qd.XAI_BUDGET_BASE, strict=True)})
    entry: dict[str, Any] = {
        "name": name, "reuse_preds": ["outputs/p10_ai_r_b2_lgbm"], "group_preds_mode": True, "budget": budget,
        "run": {**base["ai"]["run"], "name": f"xai_{name}"}, "data": dict(base["ai"]["data"]),
        "universe": {**base["ai"]["universe"], "top_n": 8}, "folds": dict(base["ai"]["folds"]), "window": dict(base["ai"]["window"]),
        "model": copy.deepcopy(base["ai"]["model"]), "trading": trading,
        "cost": copy.deepcopy(base["ai"]["cost"]), "diagnostics": dict(base["ai"]["diagnostics"]),
    }
    return entry


def cfg_with_extras(entries: list[dict[str, Any]], *, path: str = "configs/joint/p12a_quad_q1_ai06.yaml") -> dict[str, Any]:
    cfg = read(path)
    cfg["extra_ai_legs"] = entries
    return cfg


# ======================================================================================
# 一、全关零回归
# ======================================================================================
def test_every_landed_joint_config_parses_with_no_extra_ai_legs():
    """每份已入库配置解析出 ``extra_ai == ()``（``p12b_blind_registry.yaml`` 是登记册不是运行配置，本就不可解析——既有行为）。"""
    for path in sorted(JOINT_DIR.glob("*.yaml")):
        cfg = load_config(path)
        if path.name == "p12b_blind_registry.yaml":
            with pytest.raises(ValueError, match="含不认识的参数"):
                qd.load_quad_params(cfg, run_id="x")
            continue
        params = qd.load_quad_params(cfg, run_id="x")
        assert params.extra_ai == () and params.extra_sources == () and params.extra_cfg == (), path.name
        assert params.extra_budget == () and params.extra_sha256 == (), path.name


def test_the_empty_key_equals_the_missing_key_and_the_snapshot_has_no_trace():
    cfg = read("configs/joint/p12a_quad_q1_ai06.yaml")
    missing = qd.load_quad_params(cfg, run_id="x")
    empty = qd.load_quad_params({**cfg, "extra_ai_legs": []}, run_id="x")
    assert empty == missing and empty.extra_ai == ()
    plain = qd.config_line(empty)
    assert "扩展 AI 腿" not in plain and "n_legs" not in json.dumps({"k": plain})
    snapshot = qd.snapshot(cfg, empty)
    assert "extra_ai_legs" not in yaml.safe_load(snapshot)["resolved"]
    with_extras = qd.load_quad_params(cfg_with_extras([budget_entry(cfg)]), run_id="x")
    assert "扩展 AI 腿" in qd.config_line(with_extras)
    assert "extra_ai_legs" in yaml.safe_load(qd.snapshot(cfg_with_extras([budget_entry(cfg)]), with_extras))["resolved"]


def test_a_valid_pair_of_extra_leg_entries_parses_with_paired_units_and_checked_budgets():
    cfg = cfg_with_extras([budget_entry(read("configs/joint/p12a_quad_q1_ai06.yaml"), name="midcap_ai", budget="0.60x"),
                           budget_entry(read("configs/joint/p12a_quad_q1_ai06.yaml"), name="short_ai", budget="0.50x")])
    params = qd.load_quad_params(cfg, run_id="x")
    assert [name for name, _ in params.extra_ai] == ["midcap_ai", "short_ai"]  # 声明顺序保持
    assert params.extra_budget == ("0.60x", "0.50x")
    assert [source.name for source in params.extra_sources] == ["p10_ai_r_b2_lgbm", "p10_ai_r_b2_lgbm"]
    for (name, settings), budget in zip(params.extra_ai, params.extra_budget, strict=True):
        multiplier = float(budget[:-1])
        assert {key: getattr(settings.rules, key) for key in qd.AI_BUDGET_KEYS} == {
            key: multiplier * base for key, base in zip(qd.AI_BUDGET_KEYS, qd.XAI_BUDGET_BASE, strict=True)
        }
        assert settings.ensemble_groups == params.ai.ensemble_groups and settings.seeds == params.ai.seeds  # 单元 g1..g3 配对
        assert settings.run_id == f"x_xai_{name}"
    assert params.units == ("g1", "g2", "g3")
    assert "midcap_ai（预算 0.60x" in qd.config_line(params) and "short_ai（预算 0.50x" in qd.config_line(params)


@pytest.mark.parametrize(
    "edit, message",
    [
        pytest.param(lambda entry: entry.update(macro={}), r"含不认识的参数", id="unknown-key"),
        pytest.param(lambda entry: entry.update(name="Midcap"), r"名字必须匹配正则", id="bad-pattern"),
        pytest.param(lambda entry: entry.update(name="cta"), r"不许占用既有腿标签", id="reserved-cta"),
        pytest.param(lambda entry: entry.update(name="ai"), r"不许占用既有腿标签", id="reserved-ai"),
        pytest.param(lambda entry: entry.update(group_preds_mode=False), r"必须显式给出 group_preds_mode", id="group-preds-off"),
        pytest.param(lambda entry: entry.pop("group_preds_mode"), r"必须显式给出 group_preds_mode", id="group-preds-missing"),
        pytest.param(lambda entry: entry.update(reuse_preds=["outputs/a", "outputs/b"]), r"恰好一个预测源目录", id="two-sources"),
        pytest.param(lambda entry: entry.update(budget="0.6"), r"budget 必须是", id="budget-label"),
        pytest.param(lambda entry: entry.update(budget="0.60x", trading=dict(entry["trading"] | {
            "target_vol_ann": 0.15, "max_single_weight": 0.15, "max_gross_leverage": 1.0, "net_exposure_cap": 0.2, "portfolio_vol_target_ann": 0.15,
        })), r"budget .* 与 trading\.target_vol_ann", id="budget-values"),
        pytest.param(lambda entry: entry["run"].update(ensemble_groups=[[42, 1024, 1042], [2024, 2026, 2042], [3024, 3026, 4026]]),
                     r"与主 AI 腿完全相同", id="groups-differ"),  # 同一批种子换了分组：覆盖检查过、与主腿相同这条拦下
        pytest.param(lambda entry: entry["trading"].update(initial_equity=2.0), r"初始净值", id="initial-equity"),
        pytest.param(lambda entry: entry["folds"].update(oos_start="2023-11-01"), r"样本外起点", id="oos-start"),
        pytest.param(lambda entry: entry.update(universe=dict(entry["universe"], top_n=20)), r"必须与主 AI 腿不同", id="same-universe"),
        pytest.param(lambda entry: entry.update(reuse_preds_sha256={"g9": "0" * 64}), r"reuse_preds_sha256 只能是", id="sha-groups"),
        pytest.param(lambda entry: entry.update(reuse_preds_sha256={"g1": "z" * 64, "g2": "0" * 64, "g3": "0" * 64}),
                     r"reuse_preds_sha256 只能是", id="sha-digest"),
    ],
)
def test_the_loader_refuses_a_broken_extra_leg_entry(edit: Any, message: str) -> None:
    entry = budget_entry(read("configs/joint/p12a_quad_q1_ai06.yaml"))
    edit(entry)
    with pytest.raises(ValueError, match=message):
        qd.load_quad_params(cfg_with_extras([entry]), run_id="x")


def test_the_loader_refuses_duplicate_names_too_many_legs_and_a_disabled_main_leg():
    base = read("configs/joint/p12a_quad_q1_ai06.yaml")
    with pytest.raises(ValueError, match="名字重复"):
        qd.load_quad_params(cfg_with_extras([budget_entry(base), budget_entry(base)]), run_id="x")
    with pytest.raises(ValueError, match=r"最多 2 条扩展 AI 腿"):
        qd.load_quad_params(cfg_with_extras([budget_entry(base, name=f"leg{i}") for i in range(3)]), run_id="x")
    disabled = {**base, "ai": {"enabled": False}}  # 主腿没挂（ai.enabled: false）时不许给扩展腿
    with pytest.raises(ValueError, match=r"需要主 AI 腿"):
        qd.load_quad_params({**disabled, "extra_ai_legs": [budget_entry(base)]}, run_id="x")


# ======================================================================================
# 二、阶段标签
# ======================================================================================
def test_the_p25_run_id_prefix_takes_priority_and_older_labels_are_unchanged():
    cfg = read("configs/joint/p24_q_regd_10_net.yaml")  # 轧差等阶段二十四开关全开的配置
    assert qd.load_quad_params(cfg, run_id="p24_q_regd_10_net").stage == qd.STAGE_P24
    assert qd.load_quad_params(cfg, run_id="p25_q3_demo").stage == qd.STAGE_P25  # 前缀优先于开关标签
    assert "阶段二十五" in qd.STAGE_P25 and "Q_v3" in qd.STAGE_P25
    plain = qd.load_quad_params(read("configs/joint/p12a_quad_q1_ai06.yaml"), run_id="p25_plain")
    assert plain.stage == qd.STAGE_P25 and plain.extra_ai == ()
    assert qd.load_quad_params(read("configs/joint/p12a_quad_q1_ai06.yaml"), run_id="p12a_x").stage == qd.STAGE


# ======================================================================================
# 三、手工行情上的 1 ~ 2 条扩展腿：一个现金池、一条恒等式、逐腿账目
# ======================================================================================
def test_two_extra_legs_share_one_pool_and_decompose_the_ai_ledger():
    inputs, make_leg = hand_world()
    main, mid, short = make_leg(), *two_extra_legs()
    result = run_hand(inputs, main, extra_ai_legs=[("midcap", mid), ("shortleg", short)])
    ledger = result.ledger
    assert result.ai_result is not None and list(result.extra_ai_results) == ["midcap", "shortleg"]  # 声明顺序
    names = ("midcap", "shortleg")
    assert ledger.columns == [*qp.QUAD_LEDGER_SCHEMA, *qp.xai_ledger_columns(names)]  # 只在挂了扩展腿时才追加 xai 列
    for key in qp.XAI_FLOW_KEYS:  # 六个流量 / 存量列齐全
        for name in names:
            column = ledger[f"xai_{name}_{key}"]
            assert column.dtype == pl.Float64 and column.abs().sum() >= 0.0
    for name in names:  # 费用与名义非负，且第 4 小时确实开过仓
        assert (ledger[f"xai_{name}_fees"] >= 0.0).all() and (ledger[f"xai_{name}_gross_notional"] >= 0.0).all()
        assert ledger[f"xai_{name}_fees"].sum() > 0.0 and ledger[f"xai_{name}_traded_notional"].sum() > 0.0
    # 聚合 = 主腿 + Σ 扩展腿（账户内逐小时断言之外，用各腿自己的逐笔明细独立核对费用与成交名义）
    def fill_total(name: str | None, column: str) -> float:
        fills = result.ai_result.fills if name is None else result.extra_ai_results[name].fills
        return float(fills[column].abs().sum()) if column == "notional" else float(fills[column].sum())

    for column in ("ai_fees", "ai_traded_notional"):
        fill_column = "notional" if column == "ai_traded_notional" else "fee"
        assert float(ledger[column].sum()) == pytest.approx(
            fill_total(None, fill_column) + sum(fill_total(name, fill_column) for name in names), rel=1e-12, abs=1e-15
        )
    per_leg = qp.ai_legs_attribution(ledger, initial_equity=1.0, names=list(names))["legs"]
    attribution = qp.quad_attribution(ledger, initial_equity=1.0)
    assert attribution["ai_pnl"] == pytest.approx(math_sum([per_leg[key]["net_pnl"] for key in ("ai", *names)]), rel=1e-9, abs=1e-15)
    assert attribution["attribution_error"] <= 1e-13  # 恒等式：equity − E0 = Σ 四支柱（扩展腿已并入 AI 聚合）
    for name in names:  # 单腿视角重算一次：聚合 − 该腿 = 主腿 + 其余扩展腿（逐条对上；该腿自己的事实不变）
        others = math_sum([per_leg[key]["net_pnl"] for key in names if key != name])
        alone = qp.ai_legs_attribution(ledger, initial_equity=1.0, names=[name])["legs"]
        assert alone["ai"]["net_pnl"] == pytest.approx(per_leg["ai"]["net_pnl"] + others, rel=1e-9, abs=1e-15)
        assert alone[name]["net_pnl"] == pytest.approx(per_leg[name]["net_pnl"], rel=1e-12, abs=1e-15)
    positive = ledger["futures_equity"] > 0.0
    assert (ledger.filter(positive)["perp_gross_notional"] / ledger.filter(positive)["futures_equity"] <= 2.2 * (1.0 + CAP_TOL)).all()
    for name in names:  # 每条扩展腿自己的恒等式：累计净损益 −（Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动）
        extra = result.extra_ai_results[name]
        assert extra.identity_error <= 1e-9 and extra.pnl["net"] == pytest.approx(float(qp.xai_series(ledger, name)[-1]), rel=1e-12, abs=1e-15)


def math_sum(values):
    return float(np.sum(np.asarray(values, dtype=float)))


def test_netting_pairs_the_main_and_an_extra_leg_against_each_other_in_the_same_hour():
    inputs, make_leg = hand_world()
    main = make_leg()  # 主腿第 4 小时做空 S；CTA 同小时做多 S：已有的「cta×ai」配对
    mid = xai_leg("midcap", 160, (SYM,), {4: {SYM: 0.004}}, decision_hours=4, signal_mode=bt.RAW)  # 扩展腿同小时也做多 S
    plain = run_hand(inputs, make_leg(), extra_ai_legs=[("midcap", xai_leg("midcap", 160, (SYM,), {4: {SYM: 0.004}}, decision_hours=4, signal_mode=bt.RAW))])
    netted = run_hand(inputs, main, netting=True, extra_ai_legs=[("midcap", mid)])
    stats = netted.netting
    assert stats["fee_rebate"] > 0.0 and stats["n_symbol_hours"] >= 1
    assert set(stats["notional_saved_by_legs"]) == {"cta+midcap×ai"}  # 同小时同合约按买卖两侧归组：买侧 cta+midcap、卖侧 ai
    assert float(netted.ledger["netting_fee_rebate"].sum()) == pytest.approx(stats["fee_rebate"], rel=1e-12)
    check = qp.quad_account_check(netted.ledger, initial_equity=1.0)
    assert check["max_netting_identity_error"] <= qp.NETTING_TOL  # 恒等式：equity − E0 = Σ 支柱 + Σ 返还，≤ 1e-13
    assert qp.quad_attribution(netted.ledger, initial_equity=1.0)["netting_identity_error"] <= qp.NETTING_TOL
    assert plain.netting is None and "netting_fee_rebate" not in plain.ledger.columns  # 不开轧差：没有返还列
    assert plain.ledger.columns == [*qp.QUAD_LEDGER_SCHEMA, *qp.xai_ledger_columns(("midcap",))]


def test_the_low_trigger_margin_guard_scales_the_extra_legs_by_the_same_factor():
    inputs, make_leg = hand_world(oi_long=True)  # OI 腿也开仓：盘后名义杠杆更容易越过低门槛
    main, mid, short = make_leg(), *two_extra_legs()
    guard = qp.MarginGuard(mode=qp.DELEVERAGE_MODE, trigger_leverage=0.5, target_leverage=0.25)
    result = run_hand(inputs, main, guard=guard, extra_ai_legs=[("midcap", mid), ("shortleg", short)])
    assert result.deleverage is not None and result.deleverage["n_executions"] >= 1
    for name in ("midcap", "shortleg"):  # 扩展腿按同一系数等比减仓（有落袋成交、费用与名义）
        assert result.deleverage["traded_notional"][name] > 0.0 and result.deleverage["fees"][name] > 0.0
        assert result.deleverage[f"xai_{name}_n_deleverage_fills"] > 0
        event = next(row for row in result.deleverage["events"] if row[f"{name}_traded"] > 0.0)
        assert event["ai_traded"] > 0.0 and event["cta_traded"] > 0.0  # 同一次降杠杆里全部永续腿都动了


def test_hooks_drive_the_extra_legs_in_declared_order_after_the_main_leg():
    inputs, make_leg = hand_world()
    main, mid, short = make_leg(), *two_extra_legs()
    order: list[tuple[str, str]] = []

    def spy(leg: qp.AiLeg, hook: str) -> None:
        original = getattr(leg, hook)

        def wrapped(t: Any, i: int) -> None:
            order.append((hook, leg.name))
            original(t, i)

        setattr(leg, hook, wrapped)

    for leg in (main, mid, short):
        for hook in ("on_decided", "on_open_increase", "on_settled"):
            spy(leg, hook)
    run_hand(inputs, main, extra_ai_legs=[("midcap", mid), ("shortleg", short)])
    for hook in ("on_decided", "on_open_increase", "on_settled"):
        first = [name for kind, name in order if kind == hook][:3]
        assert first == ["ai", "midcap", "shortleg"], (hook, first)  # 主腿在前、扩展腿按声明顺序


def test_ai_legs_attribution_facts_and_pairwise_correlation_have_the_expected_keys():
    inputs, make_leg = hand_world()
    main, mid, short = make_leg(), *two_extra_legs()
    result = run_hand(inputs, main, extra_ai_legs=[("midcap", mid), ("shortleg", short)])
    detail = qp.ai_legs_attribution(result.ledger, initial_equity=1.0, names=("midcap", "shortleg"))
    assert set(detail["legs"]) == {"ai", "midcap", "shortleg"}
    for facts in detail["legs"].values():
        assert set(facts) == FACT_KEYS and facts["n_days"] > 0
        assert np.isfinite(facts["net_pnl"]) and np.isfinite(facts["annual_one_way_turnover"]) and facts["annual_one_way_turnover"] > 0.0
        assert facts["max_mtm_leverage"] is None or np.isfinite(facts["max_mtm_leverage"])
        for key in ("ann_return", "ann_vol", "sharpe", "max_drawdown"):
            assert facts[key] is None or np.isfinite(facts[key])
    cor = detail["pairwise_correlation"]
    assert cor["labels"] == ["CTA", "Carry", "OI_Rev", "AI", "midcap", "shortleg"]
    assert len(cor["matrix"]) == 6 and all(len(row) == 6 for row in cor["matrix"])
    for k, label in enumerate(cor["labels"]):  # 对角线 1；没有盈亏的腿（OI 腿无信号）方差为 0 → None（与 correlation_matrix 同一口径）
        assert (cor["matrix"][k][k] == 1.0) if label != "OI_Rev" else (cor["matrix"][k][k] is None)
    pillar_keys = ("cta", "carry", "oi", "ai", "midcap", "shortleg")  # pairs 的键用腿名（不是展示名）
    assert set(cor["pairs"]) == {f"{a}|{b}" for i, a in enumerate(pillar_keys) for b in pillar_keys[i + 1:]}
    assert cor["n_days"] == detail["legs"]["ai"]["n_days"]
    single = qp.ai_legs_attribution(result.ledger, initial_equity=1.0)  # 不给名字 = 主腿不单独拆分（聚合口径）
    assert set(single["legs"]) == {"ai"} and single["pairwise_correlation"]["labels"] == ["CTA", "Carry", "OI_Rev", "AI"]


def test_the_account_refuses_extra_legs_without_a_main_leg_or_with_bad_names():
    inputs, make_leg = hand_world()
    mid, short = two_extra_legs()
    with pytest.raises(ValueError, match="需要先有主 AI 腿"):
        run_hand(inputs, None, extra_ai_legs=[("midcap", mid)])
    with pytest.raises(ValueError, match="名字重复"):
        run_hand(inputs, make_leg(), extra_ai_legs=[("midcap", mid), ("midcap", short)])
    with pytest.raises(ValueError, match="不许占用既有腿标签"):
        run_hand(inputs, make_leg(), extra_ai_legs=[("cta", mid)])
    with pytest.raises(ValueError, match="必须是 AiLeg 实例"):
        run_hand(inputs, make_leg(), extra_ai_legs=[("ok", object())])


def test_the_cap_binds_when_three_ai_legs_want_more_than_the_shared_2_2x_room():
    big = dict(decision_hours=4, signal_mode=bt.RAW, target_vol_ann=3.0, n_eff=1.0, max_single_weight=1.0, max_gross_leverage=1.0)
    inputs, _make_leg = hand_world()
    legs = [
        xai_leg("ai_big", 160, (SYM,), {4: {SYM: 0.02}}, **big),
        xai_leg("mid_big", 160, ("U/USDT:USDT",), {4: {"U/USDT:USDT": 0.02}}, **big),
        xai_leg("short_big", 160, ("V/USDT:USDT",), {4: {"V/USDT:USDT": 0.02}}, **big),
    ]
    result = run_hand(inputs, legs[0], extra_ai_legs=[("mid_big", legs[1]), ("short_big", legs[2])])  # 主腿也用大预算
    ledger = result.ledger
    assert bool(ledger["ai_cap_touched"].any()) and float(ledger["ai_cap_scaled_notional"].sum()) > 0.0  # 2.2× 确实拦过
    positive = ledger["futures_equity"] > 0.0
    # 上限在决策点上成立（成交费对期货保证金权益的压缩计入额度）；盘后盯市允许成交费 / 价格漂移的小幅越限（模块文档口径 4），
    # 这里只断言越限幅度是「决策点贴着上限成交」的量级（~0.2%），不是没有约束。
    assert (ledger.filter(positive)["perp_gross_notional"] / ledger.filter(positive)["futures_equity"] <= 2.2 * 1.01).all()
    capped = [name for name, stats in result.extra_ai_cap.items() if stats["n_cap_decisions"] > 0]  # 缩的是后决策的扩展腿
    assert capped and set(result.extra_ai_cap) == {"mid_big", "short_big"}
    check = qp.quad_account_check(ledger, initial_equity=1.0)
    assert check["max_balance_sheet_error"] == 0.0 and check["max_attribution_error"] <= 1e-12


# ======================================================================================
# 四、编排冒烟（慢）：空键等价 + 一条 0.60x 扩展腿端到端
# ======================================================================================
def _run_smoke(cfg: dict[str, Any], run_id: str, tmp_path: Path, *, only_base: bool = True, stress: bool = False) -> dict[str, Any]:
    return qd.run_phase12a_quad(
        cfg, smoke=True, save=True, write_report=False, run_id=run_id, stress=stress, only_base=only_base, console=_quiet_console()
    )


def _quiet_console() -> Any:
    from src.oi_rev import pipeline as ov

    return ov.make_quiet_console()


def same(left: Any, right: Any) -> bool:
    """逐键相等（NaN 占位缺失值按相等算：两份汇总里都是 NaN 才算相同）。"""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same(one, other) for one, other in zip(left, right, strict=True))
    if isinstance(left, float) and isinstance(right, float) and left != right:
        return left != left and right != right  # nan == nan
    return left == right


@pytest.mark.slow
def test_smoke_run_with_the_empty_key_matches_the_run_without_the_key(tmp_path: Path):
    base = redirected(JOINT_DIR / "p12a_quad_q1_ai06.yaml", tmp_path)
    folder = tmp_path / "outputs" / "x25_run"  # 同一 run_id 跑两遍（解析后的参数里有运行名，快照才可比）：第二遍覆盖第一遍的落盘
    off = _run_smoke(copy.deepcopy(base), "x25_run", tmp_path)
    snapshot_bytes = (folder / "config_snapshot.yaml").read_bytes()
    ledger_bytes = (folder / "hourly_ledger.csv").read_bytes()
    empty = _run_smoke({**copy.deepcopy(base), "extra_ai_legs": []}, "x25_run", tmp_path)
    assert off["stage"] == empty["stage"] == qd.STAGE and "n_legs" not in off["ai"]  # 空键不改变任何键集
    for key in ("created_at", "elapsed_sec"):
        off.pop(key), empty.pop(key)
    assert same(empty, off)  # 汇总逐键相同（冒烟进程内训练是确定性的；NaN 占位按相同算）
    assert (folder / "config_snapshot.yaml").read_bytes() == snapshot_bytes  # 快照逐字节相同
    assert (folder / "hourly_ledger.csv").read_bytes() == ledger_bytes  # 基准档账本逐字节相同
    assert "extra_ai_legs" not in yaml.safe_load(snapshot_bytes.decode(encoding="utf-8"))["resolved"]


@pytest.mark.slow
def test_smoke_run_with_one_extra_leg_end_to_end(tmp_path: Path):
    cfg = redirected(JOINT_DIR / "p24_q_regd_10_net.yaml", tmp_path)
    cfg["extra_ai_legs"] = [budget_entry(cfg, name="midcap_ai", budget="0.60x")]  # 冒烟：组级模式退回进程内训练
    summary = _run_smoke(cfg, "p25_smoke_unit", tmp_path, only_base=False, stress=True)  # 双冲击重放也带上扩展腿
    assert summary["stage"] == qd.STAGE_P25 and summary["units"] == ["g1", "g2", "g3"]
    assert summary["ai"]["n_legs"] == 2 and summary["ai"]["group_preds_mode"] == qd.GROUP_MODE_SMOKE
    legs = summary["extra_ai_legs"]["midcap_ai"]
    assert legs["name"] == "midcap_ai" and legs["budget"] == "0.60x" and legs["source"] == "outputs/p10_ai_r_b2_lgbm"
    assert legs["budget_values"] == {key: 0.6 * base for key, base in zip(qd.AI_BUDGET_KEYS, qd.XAI_BUDGET_BASE, strict=True)}
    assert legs["regime"] is not None and legs["regime"]["mode"] == "defensive"  # 条目抄了主腿的 R0_DEF（每腿各自的 Regime）
    assert set(legs["units"]) == {"g1", "g2", "g3"} and legs["identity_error"] < 1e-6
    detail = summary["ai_legs_detail"]
    assert set(detail["legs"]) == {"ai", "midcap_ai"} and "midcap_ai" in detail["pairwise_correlation"]["labels"]
    for unit, per_tag in legs["units"].items():
        for tag, facts in per_tag.items():
            assert set(facts) >= {"net_pnl", "sharpe", "annual_one_way_turnover", "max_mtm_leverage", "identity_error"}
            assert tag in summary["groups"][unit]["levels"]
    out_dir = tmp_path / "outputs" / "p25_smoke_unit"
    assert (out_dir / "midcap_ai_monthly_pools.csv").exists()
    saved = pl.read_csv(out_dir / "hourly_ledger.csv")
    assert "xai_midcap_ai_fees" in saved.columns and "netting_fee_rebate" in saved.columns  # 轧差两列与扩展腿列并存
    tags = sorted(summary["groups"]["g1"]["levels"])
    for unit in ("g1", "g2", "g3"):
        for tag in tags:
            file_tag = tag if tag == "maker" else "cost" + tag.rstrip("%")
            assert (out_dir / f"midcap_ai_{unit}_hourly_ledger_{file_tag}.csv").exists()
            assert (out_dir / f"midcap_ai_{unit}_ai_fills_{file_tag}.csv").exists()
    snapshot = yaml.safe_load((out_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    entry = snapshot["resolved"]["extra_ai_legs"][0]
    assert entry["name"] == "midcap_ai" and entry["budget"] == "0.60x" and entry["group_preds_mode"] is True
    assert entry["universe"]["top_n"] == 8 and entry["trading"]["portfolio_vol_target_ann"] == pytest.approx(0.09)
    assert "扩展 AI 腿" in summary["config_line"] and "midcap_ai（预算 0.60x" in summary["config_line"]
    stress = summary["stress_replays"]
    assert stress is not None  # 双冲击重放端到端跑通（冒烟合成世界里没有可屏蔽的 OI 事件：三个场景都如实记 None）
