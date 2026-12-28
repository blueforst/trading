"""阶段二十九 Track 4A：Batch 3 跨市场核心特征 ``b3_core``、``R1_B3`` 因果 Regime 缩放与 ``K_AI29`` 触发判定
（docs/PHASE29_REGISTER.md 第 3.5 节、口径 K29-16 ~ K29-19）。

覆盖：
1. ``batch3_features``：读入硬断言封存（``max(timestamp) < DEV_SEALED_FROM``）、``b3_core`` 按决策时点 ``t`` 取行（没有记录的小时 NaN）、
   ``R1_B3`` 与 ``R0_DEF`` 同一套算式（8 指标，负向指标 = 1 − 分位）、零未来泄漏（扰动 t 之后的行不影响 t 及以前的序列）、合成面板契约；
2. 流水线接线：``window.batch2_feature_groups`` 追加 ``b3_core`` 的四列顺序与表格宽度、``trading.regime_scale_mode`` 的
   ``r1_b3_defensive`` 解析与快照、``data.batch3_panel_dir`` 只在需要时允许、关闭时快照 / 摘要逐字节不变、非法取值拒绝；
3. 训练场 ``p29_lgbm_b3_24h``：配置 = ``p23_lgbm_pm`` 只改运行名与特征组（口径 K29-18），40 维，9 种子 3 组，折缓存开；
4. 登记与触发判定：两个零重训格（来源 / D 路径 0.5 / ``R1_B3`` / 门槛取规则来源）、3 个候选的登记顺序、``K_AI29`` 七项检查的机械判定
   （含 ① 的对照与严格大于、⑥ 缺证不算通过）、触发判定只写一次；
5. 入库复现：落盘的 ``reports/indep_ai/phase29_b3/trigger.json`` 与三个候选汇总（训练场 + 两个格）的当前状态一致。
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from landed_paths import needs_rule_sources
from test_phase5_carry import assert_gfm_tables
from test_phase28_multiscale import FAKE_DATES, GROUPS, T3_DAYS, _fake_returns, _fake_summary, _noise, _write_fake

from src.config import REPO_ROOT
from src.indep_ai import batch2_features as b2f
from src.indep_ai import batch3_features as b3f
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import pipeline as ai
from src.indep_ai.dataset import SampleTable
from src.indep_ai.universe import DensePanel

MATRIX = yaml.safe_load((REPO_ROOT / "docs/phase29_matrix.yaml").read_text(encoding="utf-8"))
TRACK4 = MATRIX["track4_ai_and_joint_q_v3"]
HOUR = timedelta(hours=1)
N_HOURS = 500


def _dense(start: datetime = datetime(2024, 1, 1, tzinfo=UTC), n_hours: int = N_HOURS) -> DensePanel:
    """只带小时轴的最小稠密面板（1 个合约、价格恒为 100）。"""
    shape = (1, n_hours)
    return DensePanel(
        symbols=("BTC/USDT:USDT",), start=start, open=np.full(shape, 100.0), high=np.full(shape, 101.0), low=np.full(shape, 99.0),
        close=np.full(shape, 100.0), quote_volume=np.ones(shape), taker_buy_quote_volume=np.zeros(shape), funding_rate=np.zeros(shape),
        valid=np.ones(shape, dtype=bool),
    )


def _table(hour_idx: list[int], start: datetime = datetime(2024, 1, 1, tzinfo=UTC)) -> SampleTable:
    """最小样本表：只用到 ``hour_idx`` / ``symbol_idx``。"""
    n = len(hour_idx)
    return SampleTable(
        symbols=("BTC/USDT:USDT",), start=start, month_starts=(start,), symbol_idx=np.zeros(n, dtype=np.int32),
        hour_idx=np.asarray(hour_idx, dtype=np.int64), month_idx=np.zeros(n, dtype=np.int32), n_valid=np.full(n, 168), eligible=np.ones(n, dtype=bool),
        y=np.zeros(n), sigma_day=np.full(n, 0.05), seq=np.zeros((n, 6, 168), dtype=np.float32), tab=np.zeros((n, 28)),
    )


def _macro_frame(values: np.ndarray, start: datetime = datetime(2024, 1, 1, tzinfo=UTC)) -> pl.DataFrame:
    """合成纯函数宏面板（列名与 ``b3_core`` 相同）。"""
    stamps = pl.Series([start + HOUR * k for k in range(values.shape[0])], dtype=pl.Datetime("ms", "UTC"))
    return pl.DataFrame({"timestamp": stamps, **{name: values[:, k] for k, name in enumerate(b3f.B3_CORE)}})


# ======================================================================================
# 一、batch3_features：封存、b3_core 对齐、R1_B3 序列与零未来泄漏
# ======================================================================================
def test_b3_core_column_names_follow_the_matrix_and_batch2_registry() -> None:
    indicators = [item["col"] for item in TRACK4["r1_b3_indicators"]]
    assert b3f.B3_CORE == b2f.B3_CORE == ("vix_level", "dxy_chg_30d", "btc_term_slope", "defi_tvl_chg_30d")
    assert b2f.REGIME_B3_INDICATORS == (
        ("stable_mcap_chg_30d", 1.0), ("btc_iv_rv_spread", 1.0), ("btc_dvol_chg_24h", 1.0), ("cb_btc_vol_share_24h", -1.0),
        ("vix_level", -1.0), ("dxy_chg_30d", -1.0), ("btc_term_slope", 1.0), ("defi_tvl_chg_30d", 1.0),
    )
    assert [name for name, _ in b2f.REGIME_B3_INDICATORS] == indicators
    assert b2f.PACK_B3 == "b3_core" and b2f.GROUPS[b2f.PACK_B3] == b3f.B3_CORE
    assert b2f.ALLOWED_GROUPS[-1] == (b2f.PACK_P, b2f.PACK_M, b2f.PACK_B3)
    assert b2f.REGIME_MODES == ("defensive", "symmetric", "r1_b3_defensive") and b2f.REGIME_FORMULA["r1_b3_defensive"] == b2f.REGIME_FORMULA["defensive"]
    assert b2f.REGIME_MODE_LABELS["r1_b3_defensive"] == "R1_B3" and bt.REGIME_CODE["r1_b3_defensive"] == "R1_B3"
    assert b3f.LOCAL_ROOT == "outputs" and b3f.PANEL_SUBDIR == "p29_dev_batch3_panel" and b3f.PANEL_FILE == "macro_1h.parquet"
    assert b3f.default_panel_dir() == REPO_ROOT / "outputs" / "p29_dev_batch3_panel"


def test_load_macro_refuses_a_panel_that_reaches_the_seal_and_reads_only_the_registered_columns(tmp_path: Path) -> None:
    values = np.ones((4, 4))
    frame = _macro_frame(values, start=datetime(2026, 5, 31, 20, tzinfo=UTC))
    frame.write_parquet(tmp_path / b3f.PANEL_FILE)
    loaded = b3f.load_macro(tmp_path)
    assert loaded.columns == list(b3f.PANEL_COLUMNS) and loaded.height == 4
    late = _macro_frame(values[:2], start=datetime(2026, 5, 31, 23, tzinfo=UTC))
    late.write_parquet(tmp_path / b3f.PANEL_FILE)
    with pytest.raises(ValueError, match="封存"):
        b3f.load_macro(tmp_path)
    assert b3f.load_macro(tmp_path, sealed_from=datetime(2026, 7, 1, tzinfo=UTC)).height == 2  # 显式更晚的封存线可以读
    assert b3f.PANEL_FILE in b3f.panel_identity(tmp_path) and b3f.file_identity(tmp_path / b3f.PANEL_FILE)["size"] > 0
    with pytest.raises(FileNotFoundError, match="Batch 3 宏面板"):
        b3f.load_macro(tmp_path / "nowhere")


def test_attach_takes_the_row_at_the_decision_hour_and_missing_hours_are_nan() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    values = np.arange(20, dtype=np.float64).reshape(5, 4)
    macro = _macro_frame(values, start=start)
    dense = _dense(start=start, n_hours=20)
    table = _table([0, 2, 4, 7])
    out = b3f.attach(table, dense, macro)
    assert out.shape == (4, 4)
    assert np.array_equal(out[0], values[0]) and np.array_equal(out[1], values[2]) and np.array_equal(out[2], values[4])
    assert np.isnan(out[3]).all()  # 第 7 小时没有记录 → NaN
    empty = b3f.attach(_table([]), dense, macro)
    assert empty.shape == (0, 4)
    assert np.isnan(b3f.attach(table, dense, macro.clear()).astype(np.float64)).all()


def test_r1_b3_equals_the_r0_def_regime_score_plus_the_four_batch3_indicators() -> None:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    n_days = 500
    rng = np.random.default_rng(2029)
    days = [start + timedelta(days=k) for k in range(n_days)]
    market = pl.DataFrame({
        "timestamp": pl.Series(days, dtype=pl.Datetime("ms", "UTC")),
        **{name: rng.standard_normal(n_days) * 0.01 for name, _ in b2f.REGIME_INDICATORS},
        b2f.STABLE_LAG2: rng.standard_normal(n_days) * 0.01,
    })
    macro = pl.DataFrame({
        "timestamp": pl.Series(days, dtype=pl.Datetime("ms", "UTC")),
        **{name: rng.standard_normal(n_days) for name in b3f.B3_CORE},
    })
    scale = b3f.regime_scale_b3(market, macro, start=start, n_hours=n_days * 24, defillama_lag=1)
    assert scale.mode == b2f.REGIME_B3 and scale.n_hours == n_days * 24
    assert scale.multipliers.shape == (n_days * 24,) and scale.n_active.shape == (n_days * 24,)
    # 与手工：R0_DEF 的得分 + 4 个 Batch 3 指标的分位均值（同一算式），clip(0.50 + R, 0.50, 1.00)
    combined = market.join(macro, on="timestamp")
    hand = b2f.regime_scale(combined, b2f.REGIME_B3, start=start, n_hours=n_days * 24, defillama_lag=1, indicators=b2f.REGIME_B3_INDICATORS)
    assert np.array_equal(scale.multipliers, hand.multipliers) and np.array_equal(scale.scores, hand.scores, equal_nan=True)
    assert np.array_equal(scale.n_active, hand.n_active)
    # 前 90 天每个指标都不够历史（n_active = 0 → 中性得分 0.50 → 乘数 1.00 贴上限）；第一个有足够历史的时点之后 n_active 才 ≥ 2
    first_active = np.flatnonzero(scale.n_active >= 2)
    assert first_active.size and first_active[0] >= 89 * 24
    assert np.isclose(scale.scores[0], b2f.REGIME_NEUTRAL) and scale.multipliers[0] == 1.0
    # 没有 Batch 3 记录的小时那四个指标不参与：N_active = R0_DEF 的 4 个指标数
    nan_macro = macro.with_columns([pl.lit(None, dtype=pl.Float64).alias(name) for name in b3f.B3_CORE])
    only_r0 = b3f.regime_scale_b3(market, nan_macro, start=start, n_hours=n_days * 24, defillama_lag=1)
    r0 = b2f.regime_scale(market, b2f.REGIME_DEFENSIVE, start=start, n_hours=n_days * 24, defillama_lag=1)
    assert np.array_equal(only_r0.multipliers, r0.multipliers) and np.array_equal(only_r0.n_active, r0.n_active)


def test_r1_b3_is_strictly_causal_under_future_perturbation() -> None:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    n_days = 450
    rng = np.random.default_rng(7)
    base_market = pl.DataFrame({
        "timestamp": pl.Series([start + timedelta(days=k) for k in range(n_days)], dtype=pl.Datetime("ms", "UTC")),
        **{name: rng.standard_normal(n_days) * 0.01 for name, _ in b2f.REGIME_INDICATORS},
        b2f.STABLE_LAG2: rng.standard_normal(n_days) * 0.01,
    })
    base_macro = pl.DataFrame({
        "timestamp": pl.Series([start + timedelta(days=k) for k in range(n_days)], dtype=pl.Datetime("ms", "UTC")),
        **{name: rng.standard_normal(n_days) for name in b3f.B3_CORE},
    })
    cut = n_days - 50
    perturbed = base_macro.with_columns([
        pl.when(pl.col("timestamp") >= start + timedelta(days=cut)).then(pl.col(name) * 100.0 + 3.0).otherwise(pl.col(name)).alias(name) for name in b3f.B3_CORE
    ])
    first = b3f.regime_scale_b3(base_market, base_macro, start=start, n_hours=n_days * 24, defillama_lag=1)
    second = b3f.regime_scale_b3(base_market, perturbed, start=start, n_hours=n_days * 24, defillama_lag=1)
    stop = cut * 24
    assert np.array_equal(first.multipliers[:stop], second.multipliers[:stop])
    assert np.array_equal(first.scores[:stop], second.scores[:stop], equal_nan=True)
    assert not np.array_equal(first.scores[stop:], second.scores[stop:], equal_nan=True)


def test_synthetic_macro_is_deterministic_and_has_the_registered_schema() -> None:
    dense = _dense()
    first, second = b3f.synthetic_macro(dense), b3f.synthetic_macro(dense)
    assert first.columns == list(b3f.PANEL_COLUMNS) and first.height == dense.n_hours
    assert first.equals(second)
    assert np.isfinite(first[b3f.B3_CORE[0]].to_numpy()).all()
    assert np.array_equal(first["timestamp"].dt.epoch("ms").to_numpy(), (np.arange(dense.n_hours) * 3_600_000) + int(dense.start.timestamp() * 1000))


# ======================================================================================
# 二、流水线接线：开关默认关闭、快照、非法取值
# ======================================================================================
def _config(name: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "indep_ai" / f"{name}.yaml").read_text(encoding="utf-8"))


def test_the_p29_training_config_is_p23_lgbm_pm_plus_the_b3_core_group() -> None:
    base, cfg = _config("p23_lgbm_pm"), _config("p29_lgbm_b3_24h")
    assert cfg["run"]["name"] == "p29_lgbm_b3_24h"
    assert cfg["window"]["batch2_feature_groups"] == [b2f.PACK_P, b2f.PACK_M, b2f.PACK_B3]
    for section in ("data", "universe", "folds", "model", "trading", "cost", "diagnostics"):
        assert cfg[section] == base[section], section
    assert {**cfg["run"], "name": base["run"]["name"]} == base["run"]
    assert {**cfg["window"], "batch2_feature_groups": base["window"]["batch2_feature_groups"]} == base["window"]
    params = ai.load_params(cfg, run_id="p29_lgbm_b3_24h")
    assert b2f.feature_names(params.batch2_groups) == (*b2f.PER_SYMBOL_COLUMNS, *b2f.MARKET_FEATURES, *b3f.B3_CORE)
    assert len(b2f.feature_names(params.batch2_groups)) == 12 and params.batch3_panel_dir == b3f.default_panel_dir()
    assert params.rules.regime_scale_mode == "off"


def test_b3_core_and_r1_b3_are_refused_when_switches_are_off_and_the_snapshot_is_unchanged() -> None:
    base = _config("p23_blend_base_v2_r1")
    params = ai.load_params(base, run_id="p23_blend_base_v2_r1")
    assert params.batch3_panel_dir is None and params.rules.regime_scale_mode == "off"
    snapshot = ai.snapshot(base, params)
    assert "batch3_panel_dir" not in snapshot and "r1_b3_defensive" not in snapshot
    with pytest.raises(ValueError, match="batch3_panel_dir"):
        ai.load_params({**base, "data": {**base["data"], "batch3_panel_dir": "outputs/p29_dev_batch3_panel"}}, run_id="x")
    with pytest.raises(ValueError, match="regime_scale_mode"):
        ai.load_params({**base, "trading": {**base["trading"], "regime_scale_mode": "r1_b3"}}, run_id="x")
    with pytest.raises(ValueError, match="只配读表格特征的模型"):
        tcn = _config("p9_ai_n1_tcn30k")
        ai.load_params({**tcn, "window": {**tcn["window"], "batch2_feature_groups": [b2f.PACK_P, b2f.PACK_M, b2f.PACK_B3]}}, run_id="x")
    opens = {**base, "window": {**base["window"], "batch2_feature_groups": [b2f.PACK_P, b2f.PACK_M, b2f.PACK_B3]}}
    opened = ai.load_params(opens, run_id="x")
    assert opened.batch3_panel_dir == b3f.default_panel_dir() and "batch3_panel_dir" in ai.snapshot(opens, opened)
    r1 = ai.load_params({**base, "trading": {**base["trading"], "regime_scale_mode": "r1_b3_defensive"}}, run_id="x")
    assert r1.rules.regime_scale_mode == b2f.REGIME_B3 and r1.batch3_panel_dir == b3f.default_panel_dir()
    line = r1.config_line()
    assert "R1_B3" in line and "Batch 3 的 vix_level" in line


def test_r1_b3_requires_the_eight_indicator_score_not_the_four_indicator_one() -> None:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    market = pl.DataFrame({"timestamp": pl.Series([start + timedelta(days=k) for k in range(100)], dtype=pl.Datetime("ms", "UTC")),
                           **{name: np.zeros(100) for name, _ in b2f.REGIME_INDICATORS}, b2f.STABLE_LAG2: np.zeros(100)})
    with pytest.raises(ValueError, match="8 个指标"):
        b2f.regime_scale(market, b2f.REGIME_B3, start=start, n_hours=100 * 24)


# ======================================================================================
# 三、Track 4A 的登记、K_AI29 触发判定与入库复现
# ======================================================================================
def _fake_world(tmp_path: Path, specs: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    order = ce.p29_candidate_order(MATRIX)
    for index, (name, kind, folder) in enumerate(order):
        spec = {"sharpe": 1.70, "sharpe_015": 1.50, "recent_sharpe": 5.0, "turnover": 40.0, "range": 0.20} | (specs or {}).get(name, {})
        returns = _fake_returns(index, recent_sharpe=spec["recent_sharpe"])
        summary = _fake_summary(returns, kind="run" if kind == "run" else "cell", name=name, sharpe=spec["sharpe"], sharpe_015=spec["sharpe_015"], turnover=spec["turnover"])
        if kind == "cell":
            entry = next(item for item in TRACK4["track4a_ai_runs"] if item["id"] == name)
            summary["mode"] = entry["regime_mode"]
            summary["prediction_run"] = entry["source"].removeprefix("outputs/")
        if kind == "run":  # 训练场的种子组极差（三组 0.08% 档 sharpe 的 max − min）调到登记的 range，中位仍是 sharpe
            deltas = {"g1": 0.5, "g2": 0.0, "g3": -0.5}
            for group in GROUPS:
                summary["runs"][group]["levels"]["0.0800%"]["metrics"]["sharpe"] = spec["sharpe"] + spec["range"] * deltas[group]
        _write_fake(tmp_path, folder, summary)
    for counterpart, folder in ((name, ce.P29_COUNTERPART_FOLDER[name]) for name in set(ce.P29_COUNTERPART.values())):
        _write_fake(tmp_path, folder, _fake_summary(_noise(900), kind="run", name=counterpart, sharpe=1.50, sharpe_015=1.30, turnover=50.0))
    shutil_copy_configs(tmp_path)
    return {"root": tmp_path, "t3": (FAKE_DATES[-T3_DAYS:], _noise(777, T3_DAYS).tolist()), "names": [name for name, _, _ in order]}


def shutil_copy_configs(root: Path) -> None:

    target = root / "configs" / "indep_ai"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("p23_blend_base_v2_r1.yaml", "p29_lgbm_b3_24h.yaml"):
        (target / name).write_text((REPO_ROOT / "configs" / "indep_ai" / name).read_text(encoding="utf-8"), encoding="utf-8")


def _trigger(fake: dict[str, Any], evidence: dict[str, Any] | None = None, *, missing_t3: bool = False) -> dict[str, Any]:
    return ce.p29_ai29_trigger(fake["root"], MATRIX, None if missing_t3 else fake["t3"], {"status": "ok", "reason": None} if evidence is None else evidence)


def test_two_cells_and_the_training_run_are_registered_in_matrix_order() -> None:
    cells = ce.p29_cells(REPO_ROOT, MATRIX)
    assert [cell.id for cell in cells] == ["p29_ai_r1b3_24h", "p29_ai_r1b3_mh7030"]
    assert [cell.prediction_run for cell in cells] == ["p23_blend_base_v2_r1", "p28_mh_24_168_7030"]
    for cell, item in zip(cells, [entry for entry in TRACK4["track4a_ai_runs"] if entry["type"] == "zero_retrain_cell"], strict=True):
        rules = ce.p29_rules(REPO_ROOT, cell)
        assert item["source"] == f"outputs/{cell.prediction_run}" and item["regime_mode"] == cell.mode == "r1_b3_defensive"
        assert cell.path == "D" and cell.resize_fraction == item["resize_fraction"] == 0.5 and cell.hold_hours == 24 and cell.signal_mode == "cs_demean"
        assert (rules.entry_thresh, rules.exit_thresh) == (cell.entry_thresh, cell.exit_thresh) == (0.0020, 0.0004) and rules.rebalance_deadband == 0.03
        assert rules.regime_scale_mode == "r1_b3_defensive" and rules.resize_fraction == 0.5 and rules.execution_watch
        assert rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative and rules.decision_hours == 24
        assert ce.p29_summary_path(REPO_ROOT, cell).relative_to(REPO_ROOT).as_posix() == f"reports/indep_ai/phase29_b3/runs/{cell.id}/summary.json"
    assert ce.p29_candidate_order(MATRIX) == [
        ("p29_ai_r1b3_24h", "cell", ce.P29_RUNS_DIR), ("p29_ai_r1b3_mh7030", "cell", ce.P29_RUNS_DIR), ("p29_lgbm_b3_24h", "run", "reports/indep_ai"),
    ]
    assert ce.P29_COUNTERPART == {"p29_ai_r1b3_24h": "p23_blend_best_regime_d", "p29_ai_r1b3_mh7030": "p28_mh_24_168_7030", "p29_lgbm_b3_24h": "p23_lgbm_pm"}
    assert ce.P29_DETAIL_DIR == "outputs/p29_b3_cells" and ce.P29_GATE == "pass_gate_k_ai29"
    with pytest.raises(KeyError):
        ce.p29_find_cell(REPO_ROOT, MATRIX, "p29_nonexistent")


def test_ai29_trigger_passes_everything_and_breaks_ties_by_registered_order(tmp_path: Path) -> None:
    fake = _fake_world(tmp_path)
    trigger = _trigger(fake)
    assert trigger["gate"] == "K_AI29" and trigger["thresholds"] == TRACK4["pass_gate_k_ai29"]
    assert trigger["n_candidates"] == trigger["n_passed"] == 3 and set(trigger["candidates"]) == set(fake["names"])
    assert_gfm_tables(ce.p29_trigger_markdown(trigger))  # 表头里的 |ρ(T3)| 写成 \|ρ(T3)\|，否则 GFM 不认这张表
    assert trigger["AI29_best"]["candidate"] == "p29_ai_r1b3_24h"  # 三者同分 → 取登记顺序靠前的
    checks = ("sharpe_008", "beats_counterpart", "sharpe_015", "recent10_sharpe_008", "ann_turnover", "seed_range", "abs_corr_vs_t3")
    for item in trigger["candidates"].values():
        assert list(item["checks"]) == list(checks) and item["passed"] and all(item["checks"].values())
    cell = trigger["candidates"]["p29_ai_r1b3_24h"]
    assert (cell["kind"], cell["path"], cell["mode"], cell["signal_mode"], cell["source"]) == ("cell", "D", "r1_b3_defensive", "cs_demean", "p23_blend_base_v2_r1")
    assert cell["counterpart"] == "p23_blend_best_regime_d" and cell["counterpart_median_sharpe_008"] == pytest.approx(1.50)
    assert cell["t3_overlap_days"] == dict.fromkeys(GROUPS, len(fake["t3"][0]))
    train = trigger["candidates"]["p29_lgbm_b3_24h"]
    assert train["kind"] == "run" and train["path"] == "A" and train["mode"] == "off" and train["source"] == "p29_lgbm_b3_24h"
    assert train["tier"] == {"entry": 0.002, "exit": 0.0004, "deadband": 0.03}
    assert trigger["t3_reference"] == {"run": "p23_ref_t3_dev", "status": "ok", "reason": None, "n_days": T3_DAYS}


def test_ai29_trigger_drops_candidates_that_fail_any_check(tmp_path: Path) -> None:
    specs = {
        "p29_ai_r1b3_24h": {"sharpe": 1.60, "sharpe_015": 1.50, "recent_sharpe": 5.0},  # ① 未到 1.644（即使高于对照）
        "p29_ai_r1b3_mh7030": {"sharpe": 1.90, "sharpe_015": 1.30, "recent_sharpe": 5.0},  # ② 0.15% 档不过
        "p29_lgbm_b3_24h": {"sharpe": 1.70, "sharpe_015": 1.50, "recent_sharpe": 1.50},  # ③ 近 10 折不过
    }
    fake = _fake_world(tmp_path, specs)
    trigger = _trigger(fake)
    items = trigger["candidates"]
    assert trigger["n_passed"] == 0 and trigger["AI29_best"] is None
    assert items["p29_ai_r1b3_24h"]["checks"]["sharpe_008"] is False and items["p29_ai_r1b3_24h"]["checks"]["beats_counterpart"] is True
    assert items["p29_ai_r1b3_mh7030"]["checks"]["beats_counterpart"] is True and items["p29_ai_r1b3_mh7030"]["checks"]["sharpe_015"] is False
    assert items["p29_lgbm_b3_24h"]["checks"]["sharpe_008"] is True and items["p29_lgbm_b3_24h"]["checks"]["recent10_sharpe_008"] is False
    assert not any(item["passed"] for item in items.values())


def test_ai29_trigger_requires_strictly_beating_the_counterpart_and_treats_missing_t3_as_failed(tmp_path: Path) -> None:
    fake = _fake_world(tmp_path, {"p29_ai_r1b3_24h": {"sharpe": 1.50}})  # 与对照 1.50 相同：严格大于不成立
    trigger = _trigger(fake)
    assert trigger["candidates"]["p29_ai_r1b3_24h"]["checks"]["beats_counterpart"] is False and trigger["n_passed"] == 2
    assert trigger["AI29_best"]["candidate"] == "p29_ai_r1b3_mh7030"  # 24h 被 ① 否决，mh 与 lgbm 同分取靠前
    fake2 = _fake_world(tmp_path / "t2")
    missing = _trigger(fake2, {"status": "blocked_source", "reason": "sha256 mismatch"}, missing_t3=True)
    assert missing["n_passed"] == 0
    assert all(not item["checks"]["abs_corr_vs_t3"] and item["abs_corr_vs_t3"] is None and item["t3_overlap_days"] == {} for item in missing["candidates"].values())
    assert missing["t3_reference"] == {"run": "p23_ref_t3_dev", "status": "blocked_source", "reason": "sha256 mismatch", "n_days": None}


def test_ai29_trigger_refuses_a_fourth_candidate_or_overwrite(tmp_path: Path) -> None:
    fake = _fake_world(tmp_path)
    trigger = _trigger(fake)
    path = ce.p29_write_trigger(tmp_path, trigger)
    assert path == tmp_path / "reports/indep_ai/phase29_b3/trigger.json" and path.with_suffix(".md").exists()
    assert "K_AI29" in path.with_suffix(".md").read_text(encoding="utf-8") and json.loads(path.read_text(encoding="utf-8"))["AI29_best"]["candidate"] == "p29_ai_r1b3_24h"
    with pytest.raises(FileExistsError, match="只写一次"):
        ce.p29_write_trigger(tmp_path, trigger)
    with pytest.raises(KeyError):
        ce.p29_find_cell(REPO_ROOT, MATRIX, "p29_lgbm_b3_24h")  # 训练场不是格


# ======================================================================================
# 四、入库产物复现（只读已落盘文件；训练场 + 两个格 + trigger.json）
# ======================================================================================
@pytest.mark.historical
@needs_rule_sources("p23_ref_t3_dev")
def test_the_landed_trigger_is_reproduced_from_the_landed_candidate_summaries(production_rule_sources: Any) -> None:
    # ⑥ 读登记在册的真实 T3 参照：pytest 会话会把纯规则来源登记册换成合成树的空表，必须经 production_rule_sources 夹具换回生产登记册
    #（否则同一会话里只要有模块在收集期导入 compare_p9，这里就读成缺证——单跑通过、整场失败）。
    root = REPO_ROOT
    landed = json.loads((root / ce.P29_OUT_DIR / ce.P29_TRIGGER_FILE).read_text(encoding="utf-8"))
    from src.indep_ai import compare_p23 as c23

    t3, evidence = c23.rule_reference(root)
    assert t3 is not None and evidence.get("status") in (None, "ok", "blocked_source")  # landed trigger 记录当时的来源核验结果
    fresh = ce.p29_ai29_trigger(root, MATRIX, (t3["dates"], t3["returns"]) if t3 is not None else None, evidence)
    assert {key: value for key, value in fresh.items() if key not in ("t3_reference",)} == {key: value for key, value in landed.items() if key not in ("t3_reference",)}
    assert fresh["n_passed"] == landed["n_passed"] == 0 and fresh["AI29_best"] == landed["AI29_best"] is None
    for name in ("p29_ai_r1b3_24h", "p29_ai_r1b3_mh7030"):
        summary = json.loads((ce.p29_summary_path(root, ce.p29_find_cell(root, MATRIX, name))).read_text(encoding="utf-8"))
        assert summary["stage"] == ai.STAGE_P29 and summary["track"] == ce.P29_TRACK and summary["mode"] == "r1_b3_defensive"
        assert summary["rules_source_check"]["n_checked"] == 26 and summary["window"]["n_folds"] == 21 and summary["window"]["n_days"] == 1918
        assert summary["regime"]["code"] == "R1_B3" and summary["regime"]["panels"]["batch3"]["identity"][b3f.PANEL_FILE]["size"] > 0
    train = json.loads((root / "reports/indep_ai/p29_lgbm_b3_24h/summary.json").read_text(encoding="utf-8"))
    assert train["stage"] == ai.STAGE_P29 and train["run_id"] == "p29_lgbm_b3_24h" and train["window"]["n_folds"] == 21
