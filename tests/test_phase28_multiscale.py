"""阶段二十八 · Track 2 的 14 维跨尺度长周期特征与 LightGBM 接线（docs/PHASE28_REGISTER.md 第 3.3 节、口径 K28-5 ~ K28-7）。

覆盖面：
1. ``multiscale_features.compute``：14 维对一份带缺口的合成稠密面板逐维与纯 Python 循环的手算参考逐位一致（含窗口截断、截面中位数、
   相对 BTC、高低点位置、波动率结构比、结算网格上的资金费有效率、单期截断）、**未来扰动零偏差**（只读 ``[t − 1440h, t − 1h]``）、
   ``attach`` 的列拼接与不合格样本的 NaN 传播；
2. 流水线接线：配置解析（显式 false = 关闭）、关闭时配置快照 / 折缓存指纹 / 复用签名逐字节不变、打开时三处都多出这个键、表格宽度
   28 + 14（+ Batch 2）、非法取值与纯序列模型拒绝、融合核对按前缀忽略它、旧配置的入库快照逐字节不变；
3. 登记矩阵 ``track2_multiscale_features_and_lgbm`` 与四份配置逐键一致；
4. 冒烟端到端（slow）。
"""
from __future__ import annotations

import dataclasses
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from landed_paths import normalize_text

from src.config import DEV_SEALED_FROM, REPO_ROOT
from src.indep_ai import batch2_features as b2f
from src.indep_ai import multiscale_features as msf
from src.indep_ai import pipeline as ai
from src.indep_ai.dataset import TABLE_FEATURES

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase28_matrix.yaml").read_text(encoding="utf-8"))
TRACK2 = MATRIX["track2_multiscale_features_and_lgbm"]
RUNS = {item["id"]: item for item in TRACK2["mandatory_runs"]}
T0 = datetime(2020, 1, 1, tzinfo=UTC)
SYMBOLS = ("BTCUSDT", "AAAUSDT", "BBBUSDT")
BTC, AAA, BBB = range(len(SYMBOLS))
N_HOURS = 1500  # 决策时点 t = 1500 的 60 天窗口 [60, 1499] 完整落在面板内
WINDOW_NAME = {336: "14d", 720: "30d", 1440: "60d"}


def _config(run: str) -> dict[str, Any]:
    return yaml.safe_load((AI_DIR / f"{run}.yaml").read_text(encoding="utf-8"))


def _panel(seed: int = 0, *, n_hours: int = N_HOURS, from_hour: int = 0, base: SimpleNamespace | None = None) -> SimpleNamespace:
    """三个合约 × ``n_hours`` 小时的合成稠密面板：对数价格随机游走、高低价围绕收盘、资金费率只在结算小时非零。

    ``from_hour`` 之前的槽位原样取自 ``base``（未来扰动用：只重造 ``[from_hour, n_hours)`` 的数据，缺线图案也换掉）。"""
    rng = np.random.default_rng(seed)
    n_sym = len(SYMBOLS)
    if base is None:
        close = np.full((n_sym, n_hours), np.nan)
        high, low = np.full((n_sym, n_hours), np.nan), np.full((n_sym, n_hours), np.nan)
        valid = np.ones((n_sym, n_hours), dtype=bool)
        funding = np.zeros((n_sym, n_hours))
        start = T0
    else:
        close, high, low, valid, funding = (np.array(getattr(base, name), copy=True) for name in ("close", "high", "low", "valid", "funding_rate"))
        close[:, from_hour:], high[:, from_hour:], low[:, from_hour:] = np.nan, np.nan, np.nan
        valid[:, from_hour:] = True
        funding[:, from_hour:] = 0.0
        start = base.start
    hours = np.arange(from_hour, n_hours)
    prev = np.nan_to_num(close[:, np.maximum(hours - 1, 0)], nan=100.0)[:, 0]  # 从 ``from_hour − 1`` 的收盘接着走
    close[:, hours] = prev[:, None] * np.exp(np.cumsum(rng.standard_normal((n_sym, hours.size)) * 0.004, axis=1))
    high[:, hours] = close[:, hours] * (1.0 + np.abs(rng.standard_normal((n_sym, hours.size))) * 0.004)
    low[:, hours] = close[:, hours] * (1.0 - np.abs(rng.standard_normal((n_sym, hours.size))) * 0.004)
    settle = (hours + start.hour) % msf.FUNDING_SETTLE_HOURS == 0
    funding[:, hours] = np.where(settle[None, :], rng.standard_normal((n_sym, hours.size)) * 1e-4, 0.0)
    if base is None:
        funding[AAA, 800], funding[BBB, 1000] = 0.02, -0.03  # 单期越过 ±0.5% 截断的尖峰（BBB 的在它 30 天窗口 [780, 1499] 内）
        valid[AAA, 1400:1411] = False  # 10 天窗口内 11 根缺线（< 30%）：不触发 NaN，只是窗口和少算这几根
        valid[BBB, 1499] = False  # t − 1h 无效：高低点位置 NaN，其余不受影响
        valid[BTC, 700:760] = False  # 60 天窗口 [60, 1499] 含 60 根缺线（1380 / 1440 ≥ 0.70）：照常有数；30 天窗口不含它
        valid[AAA, 1200:1500] = False  # 从 1200 起缺线：14 天窗口 [1164, 1499] 有效率 36 / 336、结算网格 3 / 21，30 天 409 / 720，60 天 1129 / 1440 照常有数
    for array in (close, high, low, funding):
        array[~valid] = np.nan
    return SimpleNamespace(symbols=SYMBOLS, start=start, close=close, high=high, low=low, funding_rate=funding, valid=valid)


def _rows(*hours: int) -> tuple[np.ndarray, np.ndarray]:
    symbol_idx = np.repeat(np.arange(len(SYMBOLS)), len(hours)).astype(np.int64)
    hour_idx = np.tile(np.asarray(hours, dtype=np.int64), len(SYMBOLS))
    return symbol_idx, hour_idx


# --------------------------------------------------------------------------------------
# 纯 Python 循环的手算参考（口径 K28-5）
# --------------------------------------------------------------------------------------
def _span(t: int, window: int) -> list[int]:
    return list(range(max(t - window, 0), t))  # [t − W, t − 1h]，越过面板起点时按实际长度


def _n_valid(dense: SimpleNamespace, j: int, t: int, window: int) -> int:
    return int(sum(bool(dense.valid[j, k]) for k in _span(t, window)))


def _paired(dense: SimpleNamespace, j: int, t: int, window: int) -> list[int]:
    """窗口内与前一根 K 线都有效的 K 线（1H 对数收益只在相邻两根都有效时才算）。"""
    return [k for k in _span(t, window) if k >= 1 and dense.valid[j, k] and dense.valid[j, k - 1]]


def _clipped_ret(dense: SimpleNamespace, j: int, k: int) -> float:
    return min(msf.CLIP_LOG_RET, max(-msf.CLIP_LOG_RET, math.log(dense.close[j, k] / dense.close[j, k - 1])))


def _window_ret(dense: SimpleNamespace, j: int, t: int, window: int) -> float:
    if _n_valid(dense, j, t, window) / window < msf.MIN_WINDOW_VALID_RATIO:
        return math.nan
    ks = _paired(dense, j, t, window)
    return float(sum(_clipped_ret(dense, j, k) for k in ks)) if ks else math.nan


def _sigma(dense: SimpleNamespace, j: int, t: int, window: int) -> float:
    if _n_valid(dense, j, t, window) / window < msf.MIN_WINDOW_VALID_RATIO:
        return math.nan
    ks = _paired(dense, j, t, window)
    return float(np.std([_clipped_ret(dense, j, k) for k in ks], ddof=1)) if len(ks) >= 2 else math.nan


def _reference(dense: SimpleNamespace, j: int, t: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, window in msf.RET_WINDOWS.items():
        out[f"ms_ret_{name}"] = _window_ret(dense, j, t, window)
    for name in ("14d", "30d"):
        out[f"ms_btc_rel_{name}"] = out[f"ms_ret_{name}"] - _window_ret(dense, BTC, t, msf.RET_WINDOWS[name])
    for name, window in msf.POS_WINDOWS.items():
        if not dense.valid[j, t - 1] or _n_valid(dense, j, t, window) / window < msf.MIN_WINDOW_VALID_RATIO:
            out[f"ms_pos_{name}"] = math.nan
            continue
        ks = [k for k in _span(t, window) if dense.valid[j, k]]
        low_min, high_max = min(dense.low[j, k] for k in ks), max(dense.high[j, k] for k in ks)
        out[f"ms_pos_{name}"] = (dense.close[j, t - 1] - low_min) / (high_max - low_min + msf.POS_EPS)
    for name, short_w, long_w in msf.VOL_WINDOWS:
        short, long_ = _sigma(dense, j, t, short_w), _sigma(dense, j, t, long_w)
        out[f"ms_vol_ratio_{name}"] = math.log((short + msf.VOL_EPS) / (long_ + msf.VOL_EPS)) if math.isfinite(short) and math.isfinite(long_) else math.nan
    for name, window in msf.FUNDING_WINDOWS.items():
        ks = _span(t, window)
        observed = sum(bool(dense.valid[j, k]) for k in ks if (k + dense.start.hour) % msf.FUNDING_SETTLE_HOURS == 0)
        if observed / (window / msf.FUNDING_SETTLE_HOURS) < msf.MIN_WINDOW_VALID_RATIO:
            out[f"ms_fund_sum_{name}"] = math.nan
            continue
        out[f"ms_fund_sum_{name}"] = float(sum(min(msf.CLIP_FUNDING, max(-msf.CLIP_FUNDING, dense.funding_rate[j, k])) for k in ks if dense.valid[j, k]))
    return out


def _close(got: float, expected: float) -> bool:
    return (math.isnan(got) and math.isnan(expected)) or math.isclose(got, expected, rel_tol=0, abs_tol=1e-12)


# ======================================================================================
# 一、特征：手算参考、未来扰动、列拼接
# ======================================================================================
def test_fourteen_features_match_a_pure_python_reference_on_a_panel_with_gaps() -> None:
    dense = _panel()
    for t in (1500, 1440, 1000):  # 完整 60 天窗口 / 窗口左端恰好是面板起点 / 60 天窗口被面板起点截断（有效率 1000 / 1440 < 0.70）
        got = msf.compute(dense, *_rows(t), btc_symbol="BTCUSDT")
        expected = [_reference(dense, j, t) for j in range(len(SYMBOLS))]
        assert got.shape == (3, 14)
        for row in range(len(SYMBOLS)):
            for col, name in enumerate(msf.FEATURES):
                if name.startswith("ms_cs_rel_"):
                    members = sorted(item[f"ms_ret_{name[len('ms_cs_rel_'):]}"] for item in expected if math.isfinite(item[f"ms_ret_{name[len('ms_cs_rel_'):]}"]))
                    median = (members[len(members) // 2] if len(members) % 2 else 0.5 * (members[len(members) // 2 - 1] + members[len(members) // 2])) if members else math.nan
                    value = expected[row][f"ms_ret_{name[len('ms_cs_rel_'):]}"] - median
                else:
                    value = expected[row][name]
                assert _close(got[row, col], value), (t, SYMBOLS[row], name, got[row, col], value)
    btc, aaa, bbb = (dict(zip(msf.FEATURES, row.tolist(), strict=True)) for row in msf.compute(dense, *_rows(1500), btc_symbol="BTCUSDT"))
    # NaN 规则逐条落在它该落的行上
    aaa_nan = {name for name in msf.FEATURES if math.isnan(aaa[name])}
    assert aaa_nan == set(msf.FEATURES) - {"ms_ret_60d", "ms_cs_rel_60d"}, "AAA 从 1200 起缺线：14 / 30 天窗口不足全部 NaN，60 天窗口 1129 / 1440 照常有数"
    assert math.isclose(aaa["ms_ret_60d"], sum(_clipped_ret(dense, AAA, k) for k in _paired(dense, AAA, 1500, 1440)), rel_tol=0, abs_tol=1e-12)
    assert btc["ms_cs_rel_14d"] == pytest.approx(btc["ms_ret_14d"] - 0.5 * (btc["ms_ret_14d"] + bbb["ms_ret_14d"]), abs=1e-15)  # 中位数只取非 NaN 成员（这里是 BTC / BBB 两个）
    assert math.isnan(bbb["ms_pos_30d"]) and math.isnan(bbb["ms_pos_60d"]) and math.isfinite(bbb["ms_ret_30d"]) and math.isfinite(bbb["ms_vol_ratio_1d_7d"])  # t − 1h 无效只影响高低点位置
    assert math.isfinite(btc["ms_ret_60d"]) and math.isfinite(btc["ms_pos_60d"]) and math.isfinite(btc["ms_fund_sum_30d"])
    assert btc["ms_ret_60d"] == pytest.approx(sum(_clipped_ret(dense, BTC, k) for k in _paired(dense, BTC, 1500, 1440)), abs=1e-12)  # 60 天窗口含 60 根缺线（1380 / 1440 ≥ 0.70）：照常有数
    # 单期资金费截断：BBB 1000 时的 −3% 按 −0.5% 计入 7 天窗口 [1332, 1499] 之外、30 天窗口 [780, 1499] 之内
    raw = sum(dense.funding_rate[BBB, k] for k in range(780, 1500) if dense.valid[BBB, k])
    assert bbb["ms_fund_sum_30d"] == pytest.approx(raw + 0.025, abs=1e-15) and abs(raw - bbb["ms_fund_sum_30d"]) > 0.02
    # AAA 的 14 天窗口 [1164, 1499]：36 根有效（1164 ~ 1199），有效率 0.107；结算网格上 3 / 21 根有效——两条规则各自把它记成 NaN
    assert _n_valid(dense, AAA, 1500, 336) == 36 and math.isnan(aaa["ms_ret_14d"]) and math.isnan(aaa["ms_fund_sum_7d"])


def test_future_perturbation_leaves_every_feature_before_the_cut_bit_identical() -> None:
    dense = _panel()
    hours = tuple(range(1000, 1501, 50))
    symbol_idx, hour_idx = _rows(*hours)
    before = msf.compute(dense, symbol_idx, hour_idx, btc_symbol="BTCUSDT")
    perturbed = _panel(seed=7, from_hour=1250, base=dense)
    perturbed.valid[BBB, 1300:1400] = False
    perturbed.funding_rate[BBB, 1300:1400] = np.nan
    after = msf.compute(perturbed, symbol_idx, hour_idx, btc_symbol="BTCUSDT")
    kept, moved = hour_idx <= 1250, hour_idx > 1250
    assert np.array_equal(before[kept], after[kept], equal_nan=True)  # t ≤ 1250 的行只读 [t − 1440h, t − 1h]
    assert np.isfinite(before[moved]).sum() > 0 and not np.array_equal(before[moved], after[moved], equal_nan=True)


def test_attach_appends_the_columns_after_the_table_and_keeps_ineligible_rows_all_nan() -> None:
    dense = _panel()

    @dataclasses.dataclass(frozen=True)
    class Table:  # attach 只读这三项
        symbol_idx: np.ndarray
        hour_idx: np.ndarray
        tab: np.ndarray

    symbol_idx, hour_idx = _rows(1500, 1440)
    tab = np.arange(6 * 28, dtype=np.float64).reshape(6, 28)
    tab[1] = np.nan  # 不合格样本：原表整行 NaN
    attached = msf.attach(Table(symbol_idx, hour_idx, tab), dense, btc_symbol="BTCUSDT")
    assert attached.tab.shape == (6, 42) and np.array_equal(attached.tab[:, :28], tab, equal_nan=True)
    assert np.isnan(attached.tab[1]).all() and np.isfinite(attached.tab[0, 28:]).sum() >= 10
    assert np.array_equal(attached.tab[[0, 2, 4], 28:], msf.compute(dense, *_rows(1500), btc_symbol="BTCUSDT"), equal_nan=True)  # t = 1500 的三个成员 = 同一行集合上的 compute；截面中位数在同一份表的行上取
    assert msf.FEATURES == tuple(TRACK2["features"]) and len(msf.FEATURES) == TRACK2["feature_count"] == msf.FEATURE_COUNT == 14
    assert msf.LOOKBACK_MAX_HOURS == TRACK2["lookback_max_hours"] == 1440 and msf.MIN_WINDOW_VALID_RATIO == TRACK2["min_window_valid_ratio"] == 0.70


# ======================================================================================
# 二、流水线接线
# ======================================================================================
def test_the_four_track2_configs_parse_with_the_registered_switches() -> None:
    assert set(RUNS) == {"p28_base_lgbm_p168", "p28_ms_lgbm_24h", "p28_ms_lgbm_24h_pm", "p28_ms_lgbm_168h"}
    for run, spec in RUNS.items():
        params = ai.load_params(_config(run), run_id=run)
        rules = params.rules
        assert params.run_name == run and params.multiscale_features is spec["multiscale_features"] and params.phase28 is spec["multiscale_features"]
        assert params.batch2_groups == (tuple(spec["batch2_feature_groups"]) if spec["batch2_feature_groups"] else None)
        assert params.n_table_features == 28 + (14 if spec["multiscale_features"] else 0) + len(params.batch2_names)
        assert params.folds.purge_hours == 168 and params.window.hold_hours == spec["hold_hours"] and params.window.label_clip == spec["label_clip"]
        assert (rules.entry_thresh, rules.exit_thresh) == (spec["entry_thresh"], spec["exit_thresh"])
        assert params.model_kind == "lgbm" and params.train_schedule.boundary_version == "strict_v2" and params.fold_cache and params.training_curves
        assert (rules.deadband_post_scale, rules.order_risk_review, rules.order_review_conservative, rules.execution_watch) == (True, True, True, True)
        assert params.sealed_from == DEV_SEALED_FROM and rules.regime_scale_mode == "off" and rules.macro_gate_min_z is None
    assert ai.load_params(_config("p28_ms_lgbm_24h")).table_feature_names == (*TABLE_FEATURES, *msf.FEATURES)
    assert ai.load_params(_config("p28_ms_lgbm_24h_pm")).table_feature_names == (*TABLE_FEATURES, *b2f.feature_names((b2f.PACK_P, b2f.PACK_M)), *msf.FEATURES)
    assert ai.load_params(_config("p28_base_lgbm_p168")).table_feature_names == TABLE_FEATURES


def test_declared_multiscale_features_changes_the_snapshot_fingerprint_and_reuse_signature_only_when_on() -> None:
    off = _config("p28_base_lgbm_p168")  # 登记矩阵：基线显式写 false
    plain = _config("p28_base_lgbm_p168")  # 把这个键整个拿掉 = 阶段二十七及以前的配置
    plain["window"].pop("multiscale_features")
    params_off, params_plain = ai.smoke_params(ai.load_params(off, run_id="p28_base_lgbm_p168")), ai.smoke_params(ai.load_params(plain, run_id="p28_base_lgbm_p168"))
    assert ai.snapshot(plain, params_plain) == ai.snapshot(off, params_off).replace("    multiscale_features: false\n", "")  # 显式 false 只多一行登记
    assert "multiscale_features" not in ai.snapshot(plain, params_plain)
    world = ai.build_world(params_off, smoke=True)
    assert world.table.tab.shape == (world.table.n, 28)
    base, signature = ai.world_fingerprint(world, params_off, ()), ai._reuse_signature(params_off, smoke=True)
    assert not any(key.startswith("multiscale") for key in signature)
    assert ai.world_fingerprint(ai.build_world(params_plain, smoke=True), params_plain, ()) == base  # 显式 false 与不声明：指纹逐位相同
    assert ai._reuse_signature(ai.load_params(off, run_id="x")) == ai._reuse_signature(ai.load_params(plain, run_id="x"))
    labels = set()
    for run in ("p28_ms_lgbm_24h", "p28_ms_lgbm_24h_pm"):
        cfg = _config(run)
        on = ai.smoke_params(ai.load_params(cfg, run_id=run))
        snapshot = ai.snapshot(cfg, on)
        assert snapshot.count("multiscale_features: true") == 2 and "multiscale_features: false" not in snapshot  # config 与 resolved 两处都列出
        world_on = ai.build_world(on, smoke=True)
        assert world_on.table.tab.shape == (world_on.table.n, 42 + len(on.batch2_names))
        labels.add(ai.world_fingerprint(world_on, on, ()))
        assert ai._reuse_signature(on, smoke=True)["multiscale_features"] is True
        extra = world_on.table.tab[:, 28:28 + len(on.batch2_names) + 14]
        assert 0 < np.isfinite(extra[:, len(on.batch2_names):]).sum() < world_on.table.n * 14  # 追加列真有数（合成面板也有 NaN）
        assert "+14 维跨尺度长周期特征（14d / 30d / 60d 趋势" in on.config_line()
    assert len(labels) == 2 and all(label != base for label in labels)
    assert "跨尺度" not in params_off.config_line() and "跨尺度" not in ai.load_params(off, run_id="p28_base_lgbm_p168").config_line()


def test_illegal_values_of_the_switch_are_refused() -> None:
    for bad in ("yes", 1, [True]):  # 只认 YAML 的 true / false（缺省 / null 即 false）
        cfg = _config("p28_ms_lgbm_24h")
        cfg["window"]["multiscale_features"] = bad
        with pytest.raises(ValueError, match="只能是 true / false"):
            ai.load_params(cfg)
    tcn = yaml.safe_load((AI_DIR / "p9_ai_n1_tcn30k.yaml").read_text(encoding="utf-8"))  # 纯序列模型不读表格特征
    tcn["window"]["multiscale_features"] = True
    with pytest.raises(ValueError, match="只配读表格特征的模型"):
        ai.load_params(tcn)
    assert ai.load_params(_config("p28_ms_lgbm_24h")).multiscale_features is True
    assert ai.BLEND_IGNORED_PREFIXES == ("model.", "batch2", "multiscale")


def test_check_blend_config_ignores_the_multiscale_flag_between_heterogeneous_sources(tmp_path: Path) -> None:
    def source(cfg: dict[str, Any], name: str) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": cfg, "resolved": {}}, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return folder

    mine = ai.load_params(_config("p28_ms_lgbm_24h"), run_id="p28_ms_blend_24h")
    ai.check_blend_config(mine, source(_config("p28_ms_lgbm_24h"), "same"), smoke=True)  # 同构
    ai.check_blend_config(mine, source(_config("p28_base_lgbm_p168"), "off"), smoke=True)  # 一个开一个关：按前缀忽略，照常放行
    shifted = _config("p28_ms_lgbm_24h")
    shifted["folds"]["purge_hours"] = 24
    with pytest.raises(ValueError, match="--blend-preds 拒绝"):
        ai.check_blend_config(mine, source(shifted, "shifted"), smoke=True)  # 隔离带变了：拒绝


def test_old_configs_keep_their_landed_snapshots_byte_for_byte() -> None:
    for run in ("p13a_base", "p23_lgbm_base_v2", "p23_mlp_base_v2", "p27_h168_mlp_scaled", "p23_blend_base_v2_r1"):
        cfg = yaml.safe_load((AI_DIR / f"{run}.yaml").read_text(encoding="utf-8"))
        landed = (REPO_ROOT / "reports" / "indep_ai" / run / "config_snapshot.yaml").read_text(encoding="utf-8")
        assert normalize_text(ai.snapshot(cfg, ai.load_params(cfg, run_id=run))) == normalize_text(landed), run


@pytest.mark.slow
def test_smoke_runs_carry_the_multiscale_features_end_to_end(tmp_path: Path) -> None:
    out, reports = tmp_path / "out", tmp_path / "reports"

    def write(run: str, *, subdir: str) -> Path:
        cfg = _config(run)
        cfg["run"].update(output_dir=str(out / subdir), reports_dir=str(reports))
        path = tmp_path / f"{subdir}.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    from scripts.run_phase9_indep_ai import main as ai_cli

    assert ai_cli(["--config", str(write("p28_ms_lgbm_24h", subdir="a")), "--smoke-test", "--no-reports"]) == 0
    summary = json.loads((out / "a" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == ai.STAGE_P28 and summary["model"]["n_features"] == 42 and summary["config_line"].count("跨尺度长周期特征") == 1
    assert ai_cli(["--config", str(write("p28_ms_lgbm_24h_pm", subdir="b")), "--smoke-test", "--no-reports"]) == 0
    summary_pm = json.loads((out / "b" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert summary_pm["model"]["n_features"] == 50 and summary_pm["batch2"]["names"] == list(b2f.feature_names((b2f.PACK_P, b2f.PACK_M)))
    assert ai_cli(["--config", str(write("p28_base_lgbm_p168", subdir="c")), "--smoke-test", "--no-reports"]) == 0
    summary_off = json.loads((out / "c" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert summary_off["model"]["n_features"] == 28 and "跨尺度" not in summary_off["config_line"]
    # 复用闸：打开的运行复用自己的预测时签名里的 multiscale_features 与源一致，预测逐字节相同
    assert ai_cli(["--config", str(write("p28_ms_lgbm_24h", subdir="d")), "--smoke-test", "--no-reports", "--reuse-preds", str(out / "a" / "smoke_lgbm")]) == 0
    reused = json.loads((out / "d" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert reused["model"]["n_features"] == 42 and Path(reused["reused_predictions_from"]["dir"]).name == "smoke_lgbm"
    keys = ["fold", "timestamp", "symbol"]  # 落盘行序跟着各自的币池成员顺序：按键排序后比较，同一份预测逐位相同
    assert pl.read_parquet(out / "a" / "smoke_lgbm" / "predictions_g1.parquet").sort(keys).equals(
        pl.read_parquet(out / "d" / "smoke_lgbm" / "predictions_g1.parquet").sort(keys)
    )
