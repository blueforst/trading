"""阶段二十五 Track 1 / Track 2：名次切片、流动性参与度硬帽、短周期相位表、零重训格登记与触发判定（docs/PHASE25_REGISTER.md 第 3.2 / 3.3 / 4 节）。"""
from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase18_order_review as T18
import test_phase22_execution as T22X
from src.config import REPO_ROOT
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
BAND = {"min_list_bars": 100, "min_adv_usd": 1.0, "top_n": 55, "rank_min": 21}
STAMP = datetime(2021, 3, 1, tzinfo=UTC)


def _dense(n: int = 60, hours: int = 24 * 200, seed: int = 3) -> un.DensePanel:
    start = datetime(2021, 1, 1, tzinfo=UTC)
    panel = make_synthetic_panel(n_symbols=n, n_hours=hours, start=start, seed=seed)
    return un.build_dense(panel, start, start + timedelta(hours=hours - 1))


def _members(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(pl.col("pool_rank").is_not_null()).sort("adv_rank")


# ======================================================================================
# 一、名次切片（阶段二十五 Track 1 的币池开关）
# ======================================================================================
def test_rank_min_selects_the_adv_rank_band_and_rank_min_one_is_bit_identical() -> None:
    dense = _dense()
    plain = un.monthly_cross_section(dense, STAMP, un.UniverseParams(min_list_bars=100, min_adv_usd=1.0, top_n=55))
    band = un.monthly_cross_section(dense, STAMP, un.UniverseParams(**BAND))
    members = band.filter(pl.col("pool_rank").is_not_null())  # 截面帧仍列出全部候选合约（含未入池原因），成员行才与「Top-55 再切 21–55」逐位相同
    assert members.equals(plain.filter((pl.col("adv_rank") >= 21) & (pl.col("adv_rank") <= 55)), null_equal=True)
    assert members["adv_rank"].to_list() == members["pool_rank"].to_list() and len(members) == 35  # 60 个合约都合格：Rank 21–55 恰好 35 席
    assert members["reason"].is_null().all()
    low = band.filter(pl.col("adv_rank") <= 20)  # 名次 1–20 属于 Top-20 参照币池：切片里记「名次不够」
    assert low.height == 20 and low["pool_rank"].is_null().all() and (low["reason"] == un.REASON_RANK).all()
    assert plain.filter(pl.col("adv_rank") <= 20)["pool_rank"].to_list() == list(range(1, 21))
    assert un.monthly_cross_section(dense, STAMP, un.UniverseParams(**{**BAND, "rank_min": 1})).equals(plain, null_equal=True)
    top20 = un.monthly_pools(dense, STAMP, STAMP, un.UniverseParams(min_list_bars=100, min_adv_usd=1.0, top_n=20))
    pools = un.monthly_pools(dense, STAMP, STAMP, un.UniverseParams(**BAND))
    assert pools.pools[STAMP] == _members(band)["symbol"].to_list()
    assert not set(pools.pools[STAMP]) & set(top20.pools[STAMP])
    assert sum(un.pool_shortfall(members, 55, rank_min=21).values()) == 0 and sum(un.pool_shortfall(plain, 55).values()) == 0
    cut = pl.concat([members.head(30), band.filter(pl.col("adv_rank") > 55)], how="vertical")  # 30 席有人：缺的 5 席里 2 席记给名次 56 / 57，其余 no_candidate
    seats = un.pool_shortfall(cut, 55, rank_min=21)  # 名次 1–20 不在这张帧里（按设计不入池，不算空位原因）
    assert sum(seats.values()) == 5 and seats[un.REASON_RANK] == 2 and seats[un.REASON_NONE] == 3


def test_rank_band_audit_asserts_zero_overlap_and_lists_cold_start_months() -> None:
    dense = _dense(n=60, hours=24 * 200)
    first, last = datetime(2021, 2, 1, tzinfo=UTC), datetime(2021, 3, 31, tzinfo=UTC)
    audit = un.rank_band_audit(dense, first, last, un.UniverseParams(**BAND), un.UniverseParams(min_list_bars=100, min_adv_usd=1.0, top_n=20))
    assert [row["month"] for row in audit["months"]] == ["2021-02", "2021-03"] and audit["overlap_total"] == 0
    assert audit["members_median"] == 35 and (audit["members_min"], audit["members_max"]) == (35, 35)
    assert audit["adv"]["p10"] <= audit["adv"]["p50"] <= audit["adv"]["p90"] and audit["cold_start_months"] == []
    assert all(row["seats"] == 35 and row["overlap"] == 0 for row in audit["months"])
    thin = un.rank_band_audit(dense, first, last, un.UniverseParams(**{**BAND, "min_adv_usd": 10.0 ** 12}), un.UniverseParams(min_list_bars=100, min_adv_usd=1.0, top_n=20))  # 合成面板的日 ADV 可到 1e10
    assert thin["members_max"] == 0 and thin["cold_start_months"] == ["2021-02", "2021-03"] and thin["overlap_total"] == 0
    assert sum(thin["months"][0]["shortfall"].values()) == 35


def test_rank_min_validates_its_inputs() -> None:
    for bad in ({"rank_min": 0}, {"rank_min": 56}, {"rank_min": True}, {"rank_min": 2.5}):
        with pytest.raises(ValueError, match="rank_min"):
            un.UniverseParams(**{**BAND, **bad})
    with pytest.raises(ValueError, match="rank_min > 1"):
        un.UniverseParams(**{**BAND, "train_top_n": 60, "train_min_adv_usd": 1.0})
    assert un.UniverseParams().rank_min == 1 and "rank_min" in un.UniverseParams.__dataclass_fields__


# ======================================================================================
# 二、流动性参与度硬帽（默认关闭）
# ======================================================================================
def test_adv_cap_switch_defaults_off_sits_before_the_phase23_keys_and_validates() -> None:
    base = bt.TradingRules()
    assert base.max_adv_participation is None and base.reference_capital_usd == 100_000.0 and not base.phase25_adv_cap
    assert bt.PHASE25_TRADING_KEYS == ("max_adv_participation", "reference_capital_usd") and bt.ADV_PARTICIPATION_WINDOW_BARS == 720
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names[names.index("max_adv_participation"):names.index("regime_scale_mode")] == ["max_adv_participation", "reference_capital_usd"]
    assert names.index("regime_scale_mode") + 1 == names.index("regime_defillama_lag") and names[-8:] == list(bt.PHASE10_TRADING_KEYS)
    for bad in (0.0, -0.001, 1.5, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="max_adv_participation"):
            bt.TradingRules(max_adv_participation=bad)
    with pytest.raises(ValueError, match="reference_capital_usd"):
        bt.TradingRules(reference_capital_usd=0.0)
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(max_adv_participation=0.002)
    mapped = T18.rules()
    assert bt.TradingRules(**{**dataclasses.asdict(mapped), "max_adv_participation": 0.002}).phase25_adv_cap
    with pytest.raises(ValueError, match="不与 phase_budget"):
        dataclasses.replace(mapped, max_adv_participation=0.002, phase_budget=(0, 12))


def test_adv_caps_equal_the_universe_adv_and_only_tighten_the_base_weight() -> None:
    dense = _dense(n=60)
    rules = dataclasses.replace(T18.rules(), max_adv_participation=0.002)
    frame = un.monthly_cross_section(dense, STAMP, un.UniverseParams(**BAND))
    rows = {row["symbol"]: row["adv_usd"] for row in frame.iter_rows(named=True)}
    members = [dense.index_of(symbol) for symbol in _members(frame)["symbol"]]
    caps = bt.adv_participation_caps(dense, members, STAMP, rules)
    assert set(caps) == set(members)
    for j in members:
        expected = min(rules.max_single_weight, 0.002 * rows[dense.symbols[j]] / 100_000.0)
        assert caps[j] == expected
        assert bt.base_weight(0.02, rules, caps[j]) == min(float(bt.base_weight(0.02, rules)), caps[j])
        assert bt.base_weight(0.02, rules, None) == bt.base_weight(0.02, rules)
    with pytest.raises(ValueError):
        bt.adv_participation_caps(dense, members, dense.start - timedelta(hours=1), rules)


def test_adv_cap_shrinks_new_targets_in_a_replay_and_is_absent_when_off() -> None:
    n, hours = 6, 24 * 100
    shape = (n, hours)
    dense = un.DensePanel(  # 价格恒为 1、每根 K 线成交额 1 → 30 天 ADV = 24；面板从 2020-12-01 起，月初截面之前已有足量历史
        symbols=tuple(f"S{k:02d}/USDT:USDT" for k in range(n)), start=datetime(2020, 12, 1, tzinfo=UTC),
        **{name: np.ones(shape) for name in ("open", "high", "low", "close")},
        quote_volume=np.ones(shape), taker_buy_quote_volume=np.zeros(shape), funding_rate=np.zeros(shape), valid=np.ones(shape, dtype=bool),
    )
    end = dense.time_of(dense.n_hours - 1)
    pools = {stamp: list(dense.symbols) for stamp in un.month_starts(datetime(2021, 2, 1, tzinfo=UTC), end)}
    hour = dense.hour_index(datetime(2021, 2, 10, tzinfo=UTC))
    preds = T22X.preds({hour: {j: 0.01 if j % 2 == 0 else -0.01 for j in range(n)}})  # 去均值后 ±0.01：一半做多、一半做空（净敞口为 0）
    rules = dataclasses.replace(T18.rules(), max_adv_participation=0.002, reference_capital_usd=0.8)  # 上限 = 0.002 × 24 / 0.8 = 0.06（低于单币上限 0.15）
    off = bt.run_backtest(dense, pools, preds, dataclasses.replace(rules, max_adv_participation=None), T22X.COST, start=dense.time_of(0), end=end)
    on = bt.run_backtest(dense, pools, preds, rules, T22X.COST, start=dense.time_of(0), end=end)
    assert off.fills.height == on.fills.height == n
    assert off.fills["weight"].abs().max() > 0.06 >= on.fills["weight"].abs().max()
    assert on.counts.get(bt.ADV_CAP_COUNT_KEY) == n and bt.ADV_CAP_COUNT_KEY not in off.counts


# ======================================================================================
# 三、短周期：decision_hours < 24 的相位表
# ======================================================================================
@pytest.mark.parametrize("hours,expected,noted", [(24, bt.PHASE_HOURS, False), (4, bt.PHASE_HOURS, False), (8, (0, 8, 16), True)])
def test_phase_replays_keep_only_the_hours_that_are_decision_points(hours, expected, noted) -> None:
    dense = T18.make_dense(n=6, hours=24 * 30)
    end = dense.time_of(dense.n_hours - 1)
    rules = dataclasses.replace(T18.rules(), decision_hours=hours)
    out = bt.replay(
        dense, T18.make_pools(dense, end), T22X.preds(), rules, {"0.0800%": T22X.COST}, base_tag="0.0800%", start=dense.time_of(0), end=end,
        btc_ret={}, phases=bt.PHASE_HOURS,
    )
    assert tuple(int(hour) for hour in out["phases"]) == expected and ("phase_sensitivity" in out) is noted
    if noted:
        note = out["phase_sensitivity"]
        assert note["applicable_hours"] == [0, 8, 16] and note["not_applicable_hours"] == [4, 12, 20]
        assert note["note"].startswith("not_applicable (decision_hours < 24)")


# ======================================================================================
# 四、配置与快照
# ======================================================================================
def test_snapshots_carry_the_new_keys_only_when_declared() -> None:
    old_cfg = yaml.safe_load((AI_DIR / "p23_lgbm_base_v2.yaml").read_text(encoding="utf-8"))
    old = yaml.safe_load(ai.snapshot(old_cfg, ai.load_params(old_cfg)))["resolved"]
    assert "rank_min" not in old["universe"] and not {"max_adv_participation", "reference_capital_usd"} & set(old["trading"])
    mid = yaml.safe_load((AI_DIR / "p25_mid_lgbm_28.yaml").read_text(encoding="utf-8"))
    resolved = yaml.safe_load(ai.snapshot(mid, ai.load_params(mid)))["resolved"]
    assert resolved["universe"]["rank_min"] == 21 and resolved["universe"]["top_n"] == 55 and resolved["universe"]["min_adv_usd"] == 10_000_000
    assert resolved["trading"]["max_adv_participation"] == 0.002 and resolved["trading"]["reference_capital_usd"] == 100_000.0
    for name in ("p25_mid_lgbm_28", "p25_mid_lgbm_pm", "p25_h8_lgbm_28", "p25_h8_lgbm_pm", "p25_h4_lgbm_pm"):
        cfg = yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        assert cfg["run"]["name"] == name
        parsed = ai.load_params(cfg)
        sections = yaml.safe_load(ai.snapshot(cfg, parsed))["resolved"]
        horizon = 4 if name.startswith("p25_h4") else 8 if name.startswith("p25_h8") else 24
        assert parsed.window.hold_hours == horizon and parsed.rules.decision_hours == horizon and parsed.window.decision_hours == 4
        assert (parsed.batch2_groups is not None) == name.endswith("_pm") and parsed.model_kind == "lgbm"
        rules = parsed.rules
        assert (rules.entry_thresh, rules.exit_thresh, rules.rebalance_deadband, rules.funding_filter_24h_cap) == (0.002, 0.0004, 0.03, 0.0008)
        assert parsed.folds.purge_hours == 24 and rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative and rules.execution_watch
        assert parsed.folds.n_folds == 21 and parsed.data_end == datetime(2026, 5, 31, 23, tzinfo=UTC) and len(parsed.seeds) == 9
        if name.startswith("p25_h"):
            assert parsed.universe.rank_min == 1 and parsed.universe.top_n == 20 and rules.max_adv_participation is None
            assert "rank_min" not in sections["universe"] and "max_adv_participation" not in sections["trading"]
        else:
            assert rules.max_adv_participation == 0.002 and rules.decision_hours == 24
    with pytest.raises(ValueError, match="max_adv_participation"):
        ai.load_params({**mid, "universe": {**mid["universe"], "adv_window_bars": 336}})
    flat = {**mid, "universe": {**mid["universe"], "rank_min": 1, "top_n": 55, "min_adv_usd": 50_000_000}}
    assert "rank_min" not in yaml.safe_load(ai.snapshot(flat, ai.load_params(flat)))["resolved"]["universe"]  # 声明了但 = 1：仍不写


@pytest.mark.slow
def test_run_name_prefix_p25_takes_the_stage_label() -> None:
    cfg = yaml.safe_load((AI_DIR / "p25_h8_lgbm_28.yaml").read_text(encoding="utf-8"))  # 合成冒烟面板只有 30 个合约：名次切片 21–55 的配置冒烟不了，用 Top-20 的短周期配置
    cfg["run"]["name"] = "p25_smoke_short"
    assert ai.run_indep_ai(cfg, smoke=True, save=False)["stage"] == ai.STAGE_P25 == ce.P25_STAGE
    cfg["run"]["name"] = "p24_smoke_short"
    assert ai.run_indep_ai(cfg, smoke=True, save=False)["stage"] != ai.STAGE_P25


# ======================================================================================
# 五、零重训格的登记、规则与触发判定
# ======================================================================================
BEST = {"mid_lgbm_best": "p25_mid_28_reg_d", "short_best_run": "p25_h8_lgbm_pm"}


def test_p25_cells_follow_the_registered_matrix() -> None:
    matrix = ce.p25_load_matrix(REPO_ROOT)
    cells = ce.p25_all_cells(matrix)
    assert [cell.id for cell in cells] == [
        "p25_mid_lgbm_28", "p25_mid_lgbm_pm", "p25_mid_28_d", "p25_mid_28_reg_d", "p25_mid_pm_d", "p25_mid_pm_reg_d",
        "p25_h8_lgbm_28", "p25_h8_lgbm_pm", "p25_h4_lgbm_pm",
    ]
    assert all(cell.path == "A" and cell.mode == ce.REGIME_OFF for cell in cells if cell.id == cell.prediction_run)
    with pytest.raises(KeyError):
        ce.p25_find_cell(matrix, "p25_mid_best_k1000_u5")  # 最佳者尚未解析
    resolved = ce.p25_all_cells(matrix, best=BEST)
    assert [cell.id for cell in resolved][6:8] == ["p25_mid_best_k1000_u5", "p25_mid_best_k1000_u10"]
    assert [cell.id for cell in resolved][-2:] == ["p25_short_best_d", "p25_short_best_reg_d"] and len(resolved) == 13
    rules = lambda cell_id: ce.p25_rules(REPO_ROOT, matrix, ce.p25_find_cell(matrix, cell_id, best=BEST))  # noqa: E731
    mid = rules("p25_mid_28_reg_d")
    assert (mid.max_adv_participation, mid.reference_capital_usd, mid.resize_fraction, mid.regime_scale_mode) == (0.002, 100_000.0, 0.5, "defensive")
    assert mid.execution_watch and mid.decision_hours == 24 and mid.phase_budget is None and mid.phase23
    plain = rules("p25_mid_pm_d")
    assert plain.resize_fraction == 0.5 and plain.regime_scale_mode == ce.REGIME_OFF and plain.execution_watch
    u5 = rules("p25_mid_best_k1000_u5")
    assert (u5.initial_equity, u5.min_notional, u5.reduce_exempt, u5.min_notional_strict, u5.resize_fraction, u5.regime_scale_mode) == (
        1000.0, 5.0, True, False, 0.5, "defensive",
    )
    assert u5.max_adv_participation == 0.002  # 受限格的参考资金仍是 100,000（口径 K25-2）
    for cell_id, hours in (("p25_short_best_d", 8), ("p25_short_best_reg_d", 8)):
        assert rules(cell_id).decision_hours == hours and rules(cell_id).resize_fraction == 0.5 and rules(cell_id).max_adv_participation is None
    assert ce.P25_PRIMARY == {"mid": "0.1000%", "short": "0.0800%"} and ce.P25_TRIGGER_RUN == {"mid": "p25_q3_midcap", "short": "p25_q3_short"}


def _fake_dates() -> list[str]:
    return [str(day) for day in np.arange(np.datetime64("2021-03-01"), np.datetime64("2026-06-01"))]


def _fake_level(sharpe: float, turnover: float, dates: list[str], returns: np.ndarray, *, run: bool) -> dict[str, Any]:
    level: dict[str, Any] = {"metrics": {"sharpe": sharpe}, "daily_dates": dates, "daily_returns": returns.tolist()}
    level["turnover"] = {"monthly_one_way_turnover": turnover / 12.0} if run else {"monthly_one_way_turnover": 1.0}
    if not run:
        level["turnover_annual"] = turnover
    return level


def _fake_tree(root: Path, spec: dict[str, tuple[float, float, float, float, float]], *, reference_returns: np.ndarray | None = None) -> None:
    """``{代号: (主档夏普, 0.15% 档夏普, 年化换手, 日漂移, 随机种子)}``：训练场写 ``reports/indep_ai/<代号>``，格写各轨的 runs 目录。"""
    (root / "docs").mkdir(parents=True)
    (root / ce.P25_MATRIX_PATH).write_text((REPO_ROOT / ce.P25_MATRIX_PATH).read_text(encoding="utf-8"), encoding="utf-8")
    dates = _fake_dates()
    for code, (sharpe, stress, turnover, drift, seed) in spec.items():
        returns = np.random.default_rng(seed).normal(drift, 0.01, len(dates))
        run = code.startswith(("p25_mid_lgbm", "p25_h"))
        units = {}
        tags = ("0.0800%", "0.1000%", "0.1500%") if code.startswith("p25_mid") else ("0.0800%", "0.1500%")
        for index, shift in enumerate((0.0, 0.05, -0.05)):
            level = {tag: _fake_level((stress if tag == "0.1500%" else sharpe) + shift, turnover, dates, returns, run=run) for tag in tags}
            units[f"g{index + 1}"] = {"levels": level}
        if run:
            _write_json(root / "reports/indep_ai" / code / "summary.json", {"run_id": code, "runs": units})
        else:
            track = "mid" if code.startswith("p25_mid") else "short"
            _write_json(root / ce.P25_RUNS_DIR[track] / code / "summary.json", {"cell": code, "groups": units})
    reference_returns = np.random.default_rng(999).normal(0.0005, 0.01, len(dates)) if reference_returns is None else reference_returns
    reference = {
        f"g{index + 1}": {"levels": {tag: _fake_level(1.6, 60.0, dates, reference_returns, run=False) for tag in ("0.0800%", "0.1000%", "0.1500%")}}
        for index in range(3)
    }
    _write_json(root / ce.P23_RUNS_DIR / ce.P25_REGIME_D_RUN / "summary.json", {"cell": ce.P25_REGIME_D_RUN, "groups": reference})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


MID_SPEC = {
    "p25_mid_lgbm_28": (0.90, 0.70, 80.0, 0.004, 1), "p25_mid_lgbm_pm": (1.00, 0.75, 80.0, 0.004, 2),
    "p25_mid_28_d": (1.05, 0.80, 80.0, 0.004, 3), "p25_mid_28_reg_d": (1.20, 0.90, 80.0, 0.004, 4),
    "p25_mid_pm_d": (1.10, 0.85, 80.0, 0.004, 5), "p25_mid_pm_reg_d": (1.15, 0.88, 80.0, 0.004, 6),
    "p25_mid_best_k1000_u5": (1.15, 0.90, 80.0, 0.004, 7), "p25_mid_best_k1000_u10": (1.10, 0.90, 80.0, 0.004, 8),
}
SHORT_SPEC = {
    "p25_h8_lgbm_28": (1.20, 0.80, 120.0, 0.004, 11), "p25_h8_lgbm_pm": (1.15, 0.80, 120.0, 0.004, 12), "p25_h4_lgbm_pm": (1.10, 0.80, 120.0, 0.004, 13),
    "p25_short_best_d": (1.25, 0.80, 120.0, 0.004, 14), "p25_short_best_reg_d": (1.22, 0.80, 120.0, 0.004, 15),
}


def test_mid_trigger_picks_the_best_of_six_and_applies_k_mid(tmp_path: Path) -> None:
    _fake_tree(tmp_path, MID_SPEC)
    matrix = ce.p25_load_matrix(tmp_path)
    trigger = ce.p25_mid_trigger(tmp_path, matrix)
    assert trigger["best"]["cell"] == "p25_mid_28_reg_d" and trigger["best"]["source_run"] == "p25_mid_lgbm_28" and trigger["best"]["path"] == "D"
    assert set(trigger["candidates"]) == set(MID_SPEC) - {"p25_mid_best_k1000_u5", "p25_mid_best_k1000_u10"}
    values = trigger["values"]
    assert values["median_sharpe_010"] == pytest.approx(1.20) and values["median_sharpe_015"] == pytest.approx(0.90)
    assert values["k1000_u5_drop"] == pytest.approx(0.05) and values["k1000_u10_drop"] == pytest.approx(0.10) and values["ann_turnover"] == 80.0
    assert values["abs_corr_vs_regime_d"] < 0.20 and values["recent10_sharpe_010"] > 0.80
    assert all(trigger["checks"].values()) and trigger["passed"] and trigger["gate"] == "K_MID" and trigger["trigger_run"] == "p25_q3_midcap"
    assert trigger["thresholds"]["min_sharpe_010"] == 1.10 and trigger["thresholds"]["max_abs_corr_vs_regime_d"] == 0.50
    path = ce.p25_write_trigger(tmp_path, trigger)
    assert path == tmp_path / "reports/indep_ai/phase25_midcap/trigger.json" and json.loads(path.read_text(encoding="utf-8"))["passed"] is True
    with pytest.raises(FileExistsError):
        ce.p25_write_trigger(tmp_path, trigger)


def test_mid_trigger_fails_on_turnover_drop_and_correlation(tmp_path: Path) -> None:
    _fake_tree(tmp_path, {**MID_SPEC, "p25_mid_28_reg_d": (1.20, 0.90, 95.0, 0.004, 4)})
    matrix = ce.p25_load_matrix(tmp_path)
    trigger = ce.p25_mid_trigger(tmp_path, matrix)
    assert trigger["checks"] == {**{key: True for key in ("median_sharpe_010", "median_sharpe_015", "recent10_sharpe_010", "abs_corr_vs_regime_d")}, "turnover_and_k1000_u5": False}
    assert trigger["passed"] is False
    _fake_tree(tmp_path / "b", {**MID_SPEC, "p25_mid_best_k1000_u5": (1.05, 0.90, 80.0, 0.004, 7)})
    trigger = ce.p25_mid_trigger(tmp_path / "b", ce.p25_load_matrix(tmp_path / "b"))
    assert trigger["values"]["k1000_u5_drop"] == pytest.approx(0.15) and not trigger["checks"]["turnover_and_k1000_u5"] and not trigger["passed"]
    same = np.random.default_rng(4).normal(0.004, 0.01, 1918)  # 参照与最佳格同一条序列 → |ρ| = 1
    _fake_tree(tmp_path / "c", MID_SPEC, reference_returns=same)
    trigger = ce.p25_mid_trigger(tmp_path / "c", ce.p25_load_matrix(tmp_path / "c"))
    assert trigger["values"]["abs_corr_vs_regime_d"] == pytest.approx(1.0) and not trigger["checks"]["abs_corr_vs_regime_d"] and not trigger["passed"]


def test_short_trigger_picks_the_best_of_five_and_applies_k_short(tmp_path: Path) -> None:
    _fake_tree(tmp_path, SHORT_SPEC)
    matrix = ce.p25_load_matrix(tmp_path)
    assert ce.p25_short_best_run(tmp_path, matrix)["run"] == "p25_h8_lgbm_28"
    trigger = ce.p25_short_trigger(tmp_path, matrix)
    assert trigger["best"]["cell"] == "p25_short_best_d" and trigger["best"]["source_run"] == "p25_h8_lgbm_28"
    assert set(trigger["candidates"]) == set(SHORT_SPEC) and trigger["values"]["median_sharpe_008"] == pytest.approx(1.25)
    assert trigger["values"]["ann_turnover"] == 120.0 and trigger["values"]["median_sharpe_015"] == pytest.approx(0.80)
    assert all(trigger["checks"].values()) and trigger["passed"] and trigger["gate"] == "K_SHORT"
    _fake_tree(tmp_path / "b", {**SHORT_SPEC, "p25_short_best_d": (1.25, 0.80, 160.0, 0.004, 14)})
    trigger = ce.p25_short_trigger(tmp_path / "b", ce.p25_load_matrix(tmp_path / "b"))
    assert not trigger["checks"]["ann_turnover"] and not trigger["passed"]
    with pytest.raises(FileNotFoundError):
        ce.p25_short_trigger(tmp_path / "missing", matrix)


def test_rules_dict_hides_the_adv_cap_keys_when_the_cap_is_off() -> None:
    off = ce._rules_dict(T18.rules())
    assert "max_adv_participation" not in off and "reference_capital_usd" not in off and "execution_watch" not in off
    on = ce._rules_dict(dataclasses.replace(T18.rules(), max_adv_participation=0.002))
    assert on["max_adv_participation"] == 0.002 and on["reference_capital_usd"] == 100_000.0
