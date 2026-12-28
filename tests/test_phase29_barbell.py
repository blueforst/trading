"""阶段二十九 Track 3：跨体制组合层杠铃 + TradFi 压力防御（docs/PHASE29_TASK_SPEC.md 第 3 节、docs/PHASE29_REGISTER.md 第 3.4 节与口径 K29-14 / K29-15）。

覆盖：四份配置与矩阵 / 基线配置的逐键对照、三个开关的乘数公式手算（与 R0_DEF 同一得分源）、叠加包的逐支柱合成、合成行情上的叠加构造（含阶段二十四
路径逐字节不变）、门控乘数为 0 时引擎只拦新开仓、全关时配置摘要 / 快照不变、封存拒收、K_BARBELL29 的机械判定与基线核对、逐日净值读入闸门、CLI 冒烟。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

import tests.test_phase24_rule_regime as T24
from src.config import DEV_SEALED_FROM, load_config
from src.judge import metrics as mt
from src.portfolio import barbell as bb
from src.portfolio import regime as rg
from src.portfolio import tri_pipeline as tp
from src.portfolio.tri_pillar import TriPillarAccount
from tests.test_phase4_meta_ai import src_roots, imported_modules

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "portfolio"
BASE_CONFIG = "p26_t3_5y"
HOUR = dt.timedelta(hours=1)
T0 = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
SWITCH_KEYS = ("cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard", "batch3_market_panel")


def config_of(run_id: str) -> dict:
    return load_config(CONFIG_DIR / f"{run_id}.yaml")


# --------------------------------------------------------------------------------------
# 登记与配置
# --------------------------------------------------------------------------------------
def test_runs_and_gate_match_the_matrix_and_the_baseline_config() -> None:
    matrix = yaml.safe_load((REPO_ROOT / "docs" / "phase29_matrix.yaml").read_text(encoding="utf-8"))["track3_cross_regime_barbell"]
    assert matrix["baseline_reuse"] == bb.BASELINE and matrix["panel_dir"] == "outputs/p25_dev_carry_5y_panels"
    assert tuple(run["id"] for run in matrix["mandatory_runs"]) == bb.RUN_IDS
    for run in matrix["mandatory_runs"]:
        assert bb.RUNS[run["id"]] == {key: run[key] for key in ("cta_inverse_r_scale", "oi_dvol_gate_min_pct", "tradfi_guard")}
    assert matrix["pass_gate_k_barbell29"] == bb.GATE
    base = config_of(BASE_CONFIG)
    assert base["data"]["panel_dir"] == matrix["panel_dir"] + "/panel" and base["data"]["oos_start"] == "2021-03-01" and base["data"]["oos_end"] == "2026-05-31 23:00:00"
    assert (rg.OI_DVOL_INDICATOR, rg.BARBELL_TARGETS) == ("btc_dvol_chg_24h", {"cta_inverse_r_scale": ("cta",), "oi_dvol_gate_min_pct": ("oi",), "tradfi_guard": ("cta", "oi")})
    assert rg.REGIME_FORMULA[rg.CTA_INVERSE_R] == (1.50, -1.00, 0.50, 1.00) and rg.REGIME_FORMULA[rg.TRADFI_GUARD] == (0.50, 1.00, 0.50, 1.00)
    assert [(name, sign) for name, sign in rg.TRADFI_INDICATORS] == [("vix_level", -1.0), ("hy_oas_level", -1.0), ("dxy_chg_30d", -1.0)]
    assert bb.SEGMENTS == {"early_era": ("2021-03-01", "2023-11-30"), "recent_era": ("2023-12-01", "2026-05-31"), "full_5y": ("2021-03-01", "2026-05-31")} and bb.N_DAYS == 1918


def test_four_configs_are_the_baseline_plus_only_the_registered_switches() -> None:
    base = config_of(BASE_CONFIG)
    for run_id in bb.RUN_IDS:
        cfg = config_of(run_id)
        assert cfg["run"]["name"] == run_id and cfg["run"]["reports_dir"] == "reports/portfolio/phase29_barbell/runs"
        for section in ("data", "cta", "carry", "oi_rev", "cost"):
            assert cfg[section] == base[section], (run_id, section)
        stripped = {key: value for key, value in cfg["portfolio"].items() if key not in SWITCH_KEYS}
        assert stripped == base["portfolio"] and set(cfg["portfolio"]) - set(base["portfolio"]) <= set(SWITCH_KEYS), run_id
        switches = bb.RUNS[run_id]
        assert cfg["portfolio"].get("cta_inverse_r_scale", False) is switches["cta_inverse_r_scale"]
        assert cfg["portfolio"].get("oi_dvol_gate_min_pct") == switches["oi_dvol_gate_min_pct"]
        assert cfg["portfolio"].get("tradfi_guard", False) is switches["tradfi_guard"]
        assert ("batch3_market_panel" in cfg["portfolio"]) is switches["tradfi_guard"]
        params = tp.load_tri_params(cfg, run_id=run_id)
        assert params.barbell_components() == tuple(switch for switch, on in (("cta_inverse_r_scale", switches["cta_inverse_r_scale"]), ("oi_dvol_gate_min_pct", switches["oi_dvol_gate_min_pct"] is not None), ("tradfi_guard", switches["tradfi_guard"])) if on)
        assert (params.regime_scale_mode, params.regime_targets) == ("off", ())
        line = tp.config_line(params)
        for switch in params.barbell_components():
            assert rg.BARBELL_RULE[switch] in line
        if switches["oi_dvol_gate_min_pct"] is not None:
            assert "阈值 0.33" in line
    for key in SWITCH_KEYS:
        assert key not in config_of(BASE_CONFIG)["portfolio"]


def test_config_validation_errors() -> None:
    cfg = config_of("p29_t3_barbell_cta")
    with pytest.raises(ValueError, match="必须是 true / false"):
        tp.load_tri_params({**cfg, "portfolio": {**cfg["portfolio"], "cta_inverse_r_scale": "yes"}}, run_id="t")
    with pytest.raises(ValueError, match="tradfi_guard 必须是"):
        tp.load_tri_params({**cfg, "portfolio": {**cfg["portfolio"], "tradfi_guard": 1}}, run_id="t")
    for bad in (1.0, 0.0, True, "0.33"):
        with pytest.raises(ValueError, match="oi_dvol_gate_min_pct 必须是"):
            tp.load_tri_params({**cfg, "portfolio": {**cfg["portfolio"], "oi_dvol_gate_min_pct": bad}}, run_id="t")
    with pytest.raises(ValueError, match="含不认识的参数"):
        tp.load_tri_params({**cfg, "portfolio": {**cfg["portfolio"], "dvol_gate": 0.33}}, run_id="t")


# --------------------------------------------------------------------------------------
# 乘数公式与叠加包
# --------------------------------------------------------------------------------------
def market(days: int, *, seed: int = 5, indicators=rg.REGIME_INDICATORS) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24
    return pl.DataFrame(
        {
            "timestamp": pl.Series([T0 + dt.timedelta(hours=h) for h in range(n)], dtype=pl.Datetime("ms", "UTC")),
            **{name: rng.standard_normal(n) for name, _ in indicators},
        }
    )


def test_barbell_scales_follow_the_locked_formulas() -> None:
    mkt = market(420, seed=9)
    start, n_hours = T0, 420 * 24 + 5
    defensive = rg.regime_scale(mkt, "defensive", start=start, n_hours=n_hours)
    inverse = rg.barbell_scale(mkt, rg.CTA_INVERSE_R, start=start, n_hours=n_hours)
    expected_inverse = np.where(np.isfinite(defensive.scores), np.clip(1.50 - np.nan_to_num(defensive.scores), 0.50, 1.00), 1.0)
    assert inverse.mode == rg.CTA_INVERSE_R and np.allclose(inverse.multipliers, expected_inverse)
    assert np.array_equal(np.isfinite(inverse.scores), np.isfinite(defensive.scores)) and np.array_equal(inverse.n_active, defensive.n_active)
    assert (inverse.multipliers[:90 * 24] == 1.0).all() and (inverse.multipliers[-5:] == 1.0).all()  # 中性得分 0.5 → 1.0；没有记录的小时 1.0
    where = np.isfinite(defensive.scores) & (defensive.scores > 0.5)
    assert (inverse.multipliers[where] < 1.0).all() and (defensive.multipliers[where] == 1.0).all()  # 高 R_t：镜像缩 CTA、防御公式贴上限
    low = np.isfinite(defensive.scores) & (defensive.scores < 0.5)
    assert (inverse.multipliers[low] == 1.0).all() and (defensive.multipliers[low] <= 1.0).all()  # 低 R_t：镜像给满 CTA、防御公式缩（贴 0.5 的得分四舍五入后可到上限）
    gate = rg.barbell_scale(mkt, rg.OI_DVOL_GATE, start=start, n_hours=n_hours, gate_min_pct=0.33)
    detail = rg.regime_detail(mkt, indicators=((rg.OI_DVOL_INDICATOR, 1.0),))[rg.OI_DVOL_INDICATOR]
    assert set(np.unique(gate.multipliers)) <= {0.0, 1.0} and np.array_equal(np.nan_to_num(gate.scores, nan=-1.0), np.nan_to_num(np.r_[detail, np.full(5, np.nan)], nan=-1.0))
    hours = np.arange(detail.size)
    blocked = hours[np.isfinite(detail) & (detail < 0.33)]
    head = gate.multipliers[: detail.size]
    assert (head[blocked] == 0.0).all() and (head[np.isfinite(detail) & (detail >= 0.33)] == 1.0).all()
    assert (gate.multipliers[:90 * 24] == 1.0).all() and (gate.n_active[:90 * 24] == -1).all()  # 历史不足 90 日：中性放行
    assert gate.window(0, n_hours)["share_at_low"] == pytest.approx(blocked.size / n_hours)
    tradfi_market = market(420, seed=3, indicators=rg.TRADFI_INDICATORS)
    tradfi = rg.barbell_scale(tradfi_market, rg.TRADFI_GUARD, start=start, n_hours=n_hours)
    score = rg.regime_score(tradfi_market, indicators=rg.TRADFI_INDICATORS)["score"]
    assert np.allclose(tradfi.multipliers[: score.size], np.clip(0.50 + score, 0.50, 1.00)) and tradfi.mode == rg.TRADFI_GUARD
    assert (tradfi.multipliers[score.size :] == 1.0).all() and (tradfi.n_active[score.size :] == -1).all()
    with pytest.raises(ValueError, match=r"需要 \(0, 1\) 内的阈值"):
        rg.barbell_scale(mkt, rg.OI_DVOL_GATE, start=start, n_hours=n_hours)
    with pytest.raises(ValueError, match="不认识开关"):
        rg.barbell_scale(mkt, "defensive", start=start, n_hours=n_hours)


def test_future_perturbation_leaves_barbell_multipliers_before_the_cut_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rg, "REGIME_MIN_DAYS", 60)
    days, cut_day = 400, 300
    mkt = market(days, seed=11)
    edge = cut_day * 24
    tampered = mkt.with_columns(pl.when(pl.col("timestamp") >= T0 + dt.timedelta(days=cut_day)).then(99.0).otherwise(pl.col(name)).alias(name) for name, _ in rg.REGIME_INDICATORS)
    for switch in (rg.CTA_INVERSE_R, rg.OI_DVOL_GATE):
        before = rg.barbell_scale(mkt, switch, start=T0, n_hours=days * 24, gate_min_pct=0.33).multipliers
        after = rg.barbell_scale(tampered, switch, start=T0, n_hours=days * 24, gate_min_pct=0.33).multipliers
        assert np.array_equal(before[:edge], after[:edge]) and not np.array_equal(before[edge:], after[edge:])


def test_overlay_composes_per_pillar_and_keeps_the_phase24_path() -> None:
    n = 48
    scale = rg.RegimeScale(mode=rg.REGIME_DEFENSIVE, defillama_lag=1, start=T0, multipliers=np.full(n, 0.6), scores=np.full(n, np.nan), n_active=np.full(n, -1, dtype=np.int16))
    legacy = rg.RegimeOverlay(scale=scale, targets=("cta", "oi"))
    assert legacy.pillar_multipliers is None and legacy.components == () and legacy.multiplier_for("cta", 3) == 0.6 and legacy.multiplier_for("oi", 7) == 0.6
    assert legacy.multiplier_for("carry", 0) is None
    composed = rg.RegimeOverlay(scale=scale, targets=("cta", "oi"), pillar_multipliers={"cta": np.full(n, 0.25), "oi": np.full(n, 1.0)}, components=(rg.OI_DVOL_GATE,))
    assert composed.multiplier_for("cta", 0) == 0.25 and composed.multiplier_for("oi", 0) == 1.0
    account = TriPillarAccount(SimpleNamespace(), T24.cb.AccountParams(), regime_overlay=composed)
    assert account.regime_multiplier("cta", 1) == 0.25 and account.regime_multiplier("oi", 1) == 1.0 and account.regime_multiplier("carry", 1) is None
    with pytest.raises(ValueError, match="只能给目标支柱"):
        rg.RegimeOverlay(scale=scale, targets=("cta",), pillar_multipliers={"oi": np.full(n, 1.0)})
    with pytest.raises(ValueError, match="同一小时轴"):
        rg.RegimeOverlay(scale=scale, targets=("cta",), pillar_multipliers={"cta": np.full(n + 1, 1.0)})


class Bars(SimpleNamespace):
    pass


def build(run_id: str) -> tuple[rg.RegimeOverlay, dict]:
    params = tp.load_tri_params(config_of(run_id), run_id=run_id)
    bars = Bars(start=T0, n_hours=30 * 24)
    return tp.build_regime_overlay(params, bars, smoke=True)


def test_build_regime_overlay_composes_switches_on_synthetic_panels() -> None:
    n = 30 * 24
    cta, reg = build("p29_t3_barbell_cta")
    assert cta.components == (rg.CTA_INVERSE_R,) and cta.targets == ("cta",) and set(cta.pillar_multipliers) == {"cta"}
    assert cta.pillar_multipliers["cta"].shape == (n,) and reg["source"] == "synthetic" and reg["batch3_panel"] is None
    both, _ = build("p29_t3_barbell_both")
    assert both.components == (rg.CTA_INVERSE_R, rg.OI_DVOL_GATE) and both.targets == ("cta", "oi")
    assert np.array_equal(both.pillar_multipliers["cta"], cta.pillar_multipliers["cta"]) and set(np.unique(both.pillar_multipliers["oi"])) <= {0.0, 1.0}
    oi_only, _ = build("p29_t3_barbell_oi")
    assert np.array_equal(oi_only.pillar_multipliers["oi"], both.pillar_multipliers["oi"]) and oi_only.targets == ("oi",)
    guard, reg_guard = build("p29_t3_tradfi_guard")
    assert guard.components == (rg.TRADFI_GUARD,) and guard.targets == ("cta", "oi") and reg_guard["batch3_panel"]["source"] == "synthetic"
    assert np.array_equal(guard.pillar_multipliers["cta"], guard.pillar_multipliers["oi"]) and guard.pillar_multipliers["cta"].min() >= 0.5 - 1e-12
    # 阶段二十四的叠加（只开 defensive）：字段与行为与此前相同，不走逐支柱合成
    legacy_params = load_config(REPO_ROOT / "configs" / "portfolio" / "p24_t3_reg_cta.yaml")
    legacy, legacy_reg = tp.build_regime_overlay(tp.load_tri_params(legacy_params, run_id="t"), Bars(start=T0, n_hours=n), smoke=True)
    assert legacy.pillar_multipliers is None and legacy.components == () and legacy.component_scales is None and legacy_reg == {"source": "synthetic", "sha256": None, "size": None}
    assert legacy.multiplier_for("cta", 0) == legacy.scale.multipliers[0]


def test_engines_block_new_entries_on_a_zero_gate_and_scale_on_fractional_multipliers() -> None:
    n = 24
    scale = rg.RegimeScale(mode=rg.OI_DVOL_GATE, defillama_lag=1, start=T24.T4.T0, multipliers=np.zeros(n), scores=np.full(n, np.nan), n_active=np.full(n, -1, dtype=np.int16))
    blocked_cta = rg.RegimeOverlay(scale=scale, targets=("cta",), pillar_multipliers={"cta": np.zeros(n)}, components=(rg.OI_DVOL_GATE,))
    off = T24.run_cta_with_account(T24.StubAccount())
    gated = T24.run_cta_with_account(T24.StubAccount(blocked_cta))
    assert gated.trades.height == 0 and off.trades.height == 1 and gated.regime_blocked_entries == 1 and gated.regime_scaled_entries == 0
    assert off.regime_blocked_entries is None and off.regime_scaled_entries is None  # 关闭时两个只读计数都是 None
    n_oi = 80
    scale_oi = rg.RegimeScale(mode=rg.OI_DVOL_GATE, defillama_lag=1, start=T24.T6.T0, multipliers=np.zeros(n_oi), scores=np.full(n_oi, np.nan), n_active=np.full(n_oi, -1, dtype=np.int16))
    gated_oi = T24.run_oi_with_account(T24.StubAccount(rg.RegimeOverlay(scale=scale_oi, targets=("oi",), pillar_multipliers={"oi": np.zeros(n_oi)}, components=(rg.OI_DVOL_GATE,))))
    off_oi = T24.run_oi_with_account(T24.StubAccount())
    assert gated_oi.trades.height == 0 and off_oi.trades.height == 1 and gated_oi.regime_blocked_entries == 1 and off_oi.regime_blocked_entries is None
    quarter = rg.RegimeOverlay(scale=scale, targets=("cta",), pillar_multipliers={"cta": np.full(n, 0.25)}, components=(rg.CTA_INVERSE_R,))
    scaled = T24.run_cta_with_account(T24.StubAccount(quarter))
    assert scaled.trades.row(0, named=True)["weight"] == pytest.approx(0.25 * off.trades.row(0, named=True)["weight"], rel=0.0, abs=0.0) and scaled.regime_scaled_entries == 1


def test_off_summary_and_snapshot_have_no_new_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config_of(BASE_CONFIG)
    params = tp.load_tri_params(cfg, run_id=BASE_CONFIG)  # 与入库运行同一个 run_id：快照逐键对照
    assert "体制开关" not in tp.config_line(params) and "clip(1.50" not in tp.config_line(params)
    summary = {"acceptance": {"passed": False, "sharpe_ge_1.5": False, "max_drawdown_within_20pct": False}}
    monkeypatch.setattr(tp, "summary_markdown", lambda s, p: "stub")
    tp._write_summary_files(tmp_path, params, summary, cfg)
    snapshot = yaml.safe_load((tmp_path / "config_snapshot.yaml").read_text(encoding="utf-8"))
    landed = yaml.safe_load((REPO_ROOT / "reports" / "portfolio" / BASE_CONFIG / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot["resolved"] == landed["resolved"] and snapshot["config"] == landed["config"]
    assert "regime_overlay" not in json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    on_cfg = config_of("p29_t3_barbell_oi")
    on_params = tp.load_tri_params(on_cfg, run_id="t")
    tp._write_summary_files(tmp_path, on_params, summary, on_cfg)
    on = yaml.safe_load((tmp_path / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert on["resolved"]["portfolio"] == {"cta_inverse_r_scale": False, "oi_dvol_gate_min_pct": 0.33, "tradfi_guard": False, "batch3_market_panel": None}


def test_summary_block_registers_each_switch() -> None:
    params = tp.load_tri_params(config_of("p29_t3_barbell_both"), run_id="t")
    bars = Bars(start=T0, n_hours=40 * 24)
    overlay, registry = tp.build_regime_overlay(params, bars, smoke=True)

    class Level(SimpleNamespace):
        pass

    cta_res = SimpleNamespace(regime_scaled_entries=5, regime_blocked_entries=0)
    oi_res = SimpleNamespace(regime_scaled_entries=2, regime_blocked_entries=7)
    result = SimpleNamespace(cta_result=cta_res, oi_result=oi_res, timestamps=pl.Series([T0 + dt.timedelta(hours=h) for h in range(bars.n_hours)], dtype=pl.Datetime("ms", "UTC")))
    levels = {params.carry.cost.fee_perp_one_way: Level(result=result)}
    block = tp.regime_summary_block(params, levels, overlay, registry, bar_hours=4)
    assert block["mode"] == "off" and block["code"] is None and block["targets"] == ["cta", "oi"]
    assert set(block["barbell"]) == {"cta_inverse_r_scale", "oi_dvol_gate_min_pct", "n_blocked_zero"} and block["barbell"]["n_blocked_zero"] == {"cta": 0, "oi": 7}
    assert block["barbell"]["oi_dvol_gate_min_pct"]["threshold"] == 0.33 and block["barbell"]["oi_dvol_gate_min_pct"]["window"]["n_hours"] == bars.n_hours // 4
    assert block["n_scaled_entries"] == {"cta": 5, "oi": 2} and block["batch3_panel"] is None
    legacy_params = tp.load_tri_params(load_config(REPO_ROOT / "configs" / "portfolio" / "p24_t3_reg_cta.yaml"), run_id="t")
    legacy_overlay, legacy_registry = tp.build_regime_overlay(legacy_params, bars, smoke=True)
    legacy_block = tp.regime_summary_block(legacy_params, levels, legacy_overlay, legacy_registry)
    assert set(legacy_block) == {"mode", "code", "targets", "market_panel", "window", "n_scaled_entries"} and legacy_block["code"] == "R0_DEF"  # 阶段二十四的登记块键集不变


def test_batch3_panel_loader_refuses_sealed_data(tmp_path: Path) -> None:
    stamps = [T0 + dt.timedelta(hours=h) for h in range(5)] + [DEV_SEALED_FROM + dt.timedelta(hours=1)]
    frame = pl.DataFrame({"timestamp": pl.Series(stamps, dtype=pl.Datetime("ms", "UTC")), **{name: np.zeros(6) for name, _ in rg.TRADFI_INDICATORS}})
    path = tmp_path / "macro.parquet"
    frame.write_parquet(path)
    with pytest.raises(ValueError, match="封存起点"):
        rg.load_batch3_panel(path)
    clean = frame.slice(0, 5)
    clean.write_parquet(path)
    assert rg.load_batch3_panel(path).columns == ["timestamp", *(name for name, _ in rg.TRADFI_INDICATORS)]
    with pytest.raises(FileNotFoundError, match="Batch 3 宏面板"):
        rg.load_batch3_panel(tmp_path / "absent.parquet")


def test_barbell_module_is_isolated() -> None:
    path = REPO_ROOT / "src" / "portfolio" / "barbell.py"
    assert src_roots(imported_modules(path)) <= {"src", "src.config", "src.judge", "src.portfolio"}
    assert src_roots(imported_modules(REPO_ROOT / "scripts" / "run_phase29_barbell.py")) <= {"src", "src.config", "src.carry", "src.portfolio"}


# --------------------------------------------------------------------------------------
# K_BARBELL29 机械判定
# --------------------------------------------------------------------------------------
def views(early: float, recent: float, full: float, stress: float, mdd: float, calmar: float | None = None) -> dict[str, dict[str, dict]]:
    def block(sharpe: float, drawdown: float) -> dict:
        return {"sharpe": sharpe, "max_drawdown": drawdown, "calmar": calmar if calmar is not None else 0.10 / abs(drawdown), "total_return": 0.10, "ann_return": 0.10, "ann_vol": 0.08, "win_rate": 0.5, "n_days": 100}

    segments = {"early_era": block(early, mdd), "recent_era": block(recent, mdd), "full_5y": block(full, mdd)}
    return {bb.BASE_TAG: segments, bb.STRESS_TAG: {**segments, "full_5y": block(stress, mdd)}, bb.MAKER_TAG: copy.deepcopy(segments)}


def test_gate_is_mechanical_and_the_baseline_must_match_the_register() -> None:
    baseline = views(0.723, 1.344, 1.025, 0.869, -0.1394, calmar=1.025 / 0.1394)
    good = views(0.80, 1.40, 1.25, 0.90, -0.12)  # 四条全过：回撤 12% < 13.94%；5 年夏普最高 → Barbell_best
    tight = views(0.80, 1.40, 1.20, 0.90, -0.139, calmar=1.20 / 0.139)  # 回撤只浅 0.04 个百分点：仍算过 ④
    calmar_only = views(0.80, 1.40, 1.20, 0.90, -0.1395, calmar=1.20 / 0.1395)  # 回撤更深 0.01 个百分点，但卡玛 +0.598 ≥ 0.15 且 MDD ≤ 14% → ④ 过
    early_fail = views(0.723, 1.40, 1.20, 0.90, -0.12)  # ① 要求严格 >：等于基线不过
    bad = views(0.60, 1.30, 1.05, 0.80, -0.16, calmar=1.05 / 0.16)  # ① ② ③ ④ 都不过
    trigger = bb.build_trigger({"a": good, "b": calmar_only, "c": early_fail, "d": bad}, baseline, log=lambda _: None)
    assert trigger["passed_any"] is True and trigger["barbell_best"] == "a" and trigger["runs"]["b"]["passed"] is True
    assert [trigger["runs"][k]["n_passed"] for k in ("a", "b", "c", "d")] == [4, 4, 3, 0]
    assert trigger["runs"]["c"]["checks"]["1_early_sharpe_008"]["passed"] is False and trigger["runs"]["c"]["conditions"] == {"1": False, "2": True, "3": True, "4": True}
    assert trigger["runs"]["d"]["checks"]["4a_abs_mdd"]["passed"] is False and trigger["runs"]["d"]["checks"]["4b_calmar_gain"]["passed"] is False
    assert trigger["baseline_recomputed"] == pytest.approx({"beat_base_early_sharpe_008": 0.723, "beat_base_recent_sharpe_008": 1.344, "beat_base_015_5y": 0.869, "mdd_target": 0.1394})
    assert bb.evaluate_gate(tight, baseline_calmar=1.025 / 0.1394)["passed"] and bb.evaluate_gate(calmar_only, baseline_calmar=1.025 / 0.1394)["checks"]["4b_calmar_gain"]["value"] > 0.15
    shifted = copy.deepcopy(baseline)
    shifted[bb.BASE_TAG]["early_era"]["sharpe"] = 0.80
    with pytest.raises(ValueError, match="对不上"):
        bb.build_trigger({"a": good}, shifted, log=lambda _: None)
    with pytest.raises(ValueError, match="只能来自参数矩阵"):
        bb.build_trigger({"a": good}, baseline, gate={**bb.GATE, "min_full_5y_sharpe_008": 1.2}, log=lambda _: None)
    markdown = bb.trigger_markdown(trigger)
    assert "`a`" in markdown and "`Barbell_best` = `a`" in markdown and "4 / 4" in markdown and "0 / 4" in markdown


def test_load_nav_and_views_on_a_synthetic_ledger(tmp_path: Path) -> None:
    days = bb.calendar()
    assert len(days) == 1918 and days[0] == "2021-03-01" and days[-1] == "2026-05-31"
    rng = np.random.default_rng(1)
    nav = 1.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(days)))
    path = tmp_path / "daily_nav.csv"
    header = "date," + ",".join(bb.nav_column(tag) for tag in bb.TAGS)
    path.write_text(header + "\n" + "\n".join(f"{day}," + ",".join(f"{nav[k]:.12f}" for _ in bb.TAGS) for k, day in enumerate(days)) + "\n", encoding="utf-8")  # 五档同一净值
    daily = bb.load_nav(path, initial_equity=1.0)
    assert set(daily) == set(bb.TAGS) and daily[bb.BASE_TAG][0] == days and len(daily[bb.BASE_TAG][1]) == 1918
    expected = nav / np.r_[1.0, nav[:-1]] - 1.0
    assert np.allclose(daily[bb.BASE_TAG][1], expected)
    views = bb.views_by_segment(daily)
    assert views[bb.BASE_TAG]["early_era"]["n_days"] == 1005 and views[bb.BASE_TAG]["recent_era"]["n_days"] == 913 and views[bb.BASE_TAG]["full_5y"]["n_days"] == 1918
    assert views[bb.BASE_TAG]["full_5y"]["total_return"] == pytest.approx(nav[-1] - 1.0)
    assert views[bb.BASE_TAG]["full_5y"]["sharpe"] == pytest.approx(mt.performance_metrics(np.asarray(daily[bb.BASE_TAG][1]), 365)["sharpe"])
    assert views[bb.BASE_TAG]["recent_era"]["sharpe"] == pytest.approx(mt.performance_metrics(np.asarray(daily[bb.BASE_TAG][1][1005:]), 365)["sharpe"])
    path.write_text(header + "\n" + "\n".join(f"{day},{nav[k]:.12f}," + ",".join(f"{nav[k]:.12f}" for _ in range(4)) for k, day in enumerate(days[:-1])) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1,918"):
        bb.load_nav(path, initial_equity=1.0)
    path.write_text("date,portfolio_0.0008\n" + "\n".join(f"{day},{nav[k]:.12f}" for k, day in enumerate(days)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺成本档列"):
        bb.load_nav(path, initial_equity=1.0)
    with pytest.raises(FileNotFoundError, match="逐日净值"):
        bb.load_nav(tmp_path / "absent.csv", initial_equity=1.0)
    snapshot = tmp_path / "config_snapshot.yaml"
    snapshot.write_text(yaml.safe_dump({"resolved": {"carry": {"account": {"initial_equity": 1.0}}}}), encoding="utf-8")
    assert bb.initial_equity_of(snapshot) == 1.0


def test_trigger_only_reads_the_four_runs_under_the_runs_subdirectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """正式首次启动的教训：四场汇总落在 <reports-dir>/runs/<运行>/，触发步骤却按 <reports-dir>/<运行>/ 找快照（退出码 2）。锁住路径解析。"""
    from scripts import run_phase29_barbell as rpb

    reports, outputs, baseline = tmp_path / "reports", tmp_path / "outputs", tmp_path / "baseline"
    days, rng, nav_last = bb.calendar(), np.random.default_rng(7), {}
    for run_id in (*bb.RUN_IDS, bb.BASELINE):
        nav = np.cumprod(1.0 + rng.normal(0.0004, 0.01, len(days)))
        nav_last[run_id] = float(nav[-1])
        folder = outputs / run_id
        folder.mkdir(parents=True)
        (folder / "daily_nav.csv").write_text(
            "date," + ",".join(bb.nav_column(tag) for tag in bb.TAGS) + "\n" + "\n".join(f"{day}," + ",".join(f"{nav[k]:.12f}" for _ in bb.TAGS) for k, day in enumerate(days)) + "\n",
            encoding="utf-8",
        )
        (reports / rpb.RUNS_SUBDIR / run_id).mkdir(parents=True)
        (reports / rpb.RUNS_SUBDIR / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": {"carry": {"account": {"initial_equity": 1.0}}}}), encoding="utf-8")
    baseline.mkdir()
    (baseline / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": {"carry": {"account": {"initial_equity": 2.0}}}}), encoding="utf-8")
    seen: list[tuple] = []

    def fake_trigger(run_views, base_views, *, gate, log):  # 只记录调用参数（路径解析的结果），不判定
        seen.append((run_views, base_views, gate))
        return {"passed_any": False, "barbell_best": None, "runs": {}, "n_runs": 4}

    monkeypatch.setattr(rpb.bb, "build_trigger", fake_trigger)
    monkeypatch.setattr(rpb.bb, "trigger_markdown", lambda trigger: "# trigger\n")
    argv = ["--trigger-only", "--reports-dir", str(reports), "--output-dir", str(outputs), "--baseline-dir", str(baseline)]
    assert rpb.main(argv) == 0 and len(seen) == 1
    assert set(seen[0][0]) == set(bb.RUN_IDS) and set(seen[0][1]) == set(bb.TAGS) and seen[0][2] == bb.GATE
    base_full = seen[0][1][bb.BASE_TAG]["full_5y"]
    assert set(seen[0][1][bb.BASE_TAG]) == {"early_era", "recent_era", "full_5y"} and base_full["n_days"] == 1918
    assert base_full["total_return"] == pytest.approx(nav_last[bb.BASELINE] / 2.0 - 1.0)  # 基线按它自己快照里的初始权益 2.0 读
    assert json.loads((reports / bb.TRIGGER_FILE).read_text(encoding="utf-8"))["n_runs"] == 4
    assert (reports / "trigger.md").read_text(encoding="utf-8") == "# trigger\n"
    for run_id in bb.RUN_IDS:  # 把 runs/ 子目录挪平（<reports>/<运行>/）再跑一次：缺快照即退出码 2、不写触发文件
        (reports / rpb.RUNS_SUBDIR / run_id).rename(reports / run_id)
    (reports / bb.TRIGGER_FILE).unlink()
    (reports / "trigger.md").unlink()
    assert rpb.main(argv) == 2 and len(seen) == 1 and not (reports / bb.TRIGGER_FILE).exists()


# --------------------------------------------------------------------------------------
# 冒烟：入口脚本在合成行情上把四场的开关都跑通
# --------------------------------------------------------------------------------------
@pytest.mark.slow
def test_smoke_cli_runs_all_switches() -> None:
    code = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase29_barbell.py"), "--smoke"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO_ROOT, check=False
    )
    assert code.returncode == 0, code.stderr[-3000:]
    assert "冒烟完成" in code.stdout
    for run_id in bb.RUN_IDS:
        assert f"冒烟 {run_id}" in code.stdout
        assert (REPO_ROOT / "outputs" / "_p29_barbell_smoke" / run_id / "daily_nav.csv").exists()
    assert not (REPO_ROOT / "outputs" / "_p29_barbell_smoke" / "trigger.json").exists()  # 合成行情不做触发判定
