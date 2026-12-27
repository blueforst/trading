"""阶段二十八 · Track 2 的 14 维跨尺度长周期特征与 LightGBM 接线（docs/PHASE28_REGISTER.md 第 3.3 节、口径 K28-5 ~ K28-7）。

覆盖面：
1. ``multiscale_features.compute``：14 维对一份带缺口的合成稠密面板逐维与纯 Python 循环的手算参考逐位一致（含窗口截断、截面中位数、
   相对 BTC、高低点位置、波动率结构比、结算网格上的资金费有效率、单期截断）、**未来扰动零偏差**（只读 ``[t − 1440h, t − 1h]``）、
   ``attach`` 的列拼接与不合格样本的 NaN 传播；
2. 流水线接线：配置解析（显式 false = 关闭）、关闭时配置快照 / 折缓存指纹 / 复用签名逐字节不变、打开时三处都多出这个键、表格宽度
   28 + 14（+ Batch 2）、非法取值与纯序列模型拒绝、融合核对按前缀忽略它、旧配置的入库快照逐字节不变；
3. 登记矩阵 ``track2_multiscale_features_and_lgbm`` 与四份配置逐键一致；
4. 冒烟端到端（slow）；
5. ``mlp_multiscale``（阶段二十八 Track 3）：闭式参数量 ``55,143 / 55,434 / 53,194`` 与可训练张量逐一相等、``forward`` 的 ``[N, 11]`` 布局、
   ``scale_gate`` 的凸权重与交易列的还原算式、梯度从交易列流到门控与三个周期头（口径 K28-8）；
6. 训练接线：三个周期头的标签是登记的变换且 24H 头与 ``table.y_fit`` 同源、``split_rows`` 的 168h 跨度覆盖（``strict_v2`` 之外拒绝）、
   三场训练与三场融合配置逐键等于登记矩阵、配置装载与训练函数各自拒绝口径 K28-10 之外的组合、训练函数不读测试起点之后的稠密面板、
   冒烟端到端（slow，含融合）。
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
from src.indep_ai import blend as bld
from src.indep_ai import cost_aware as ca
from src.indep_ai import models_mlp as mlp
from src.indep_ai import models_multiscale as msm
from src.indep_ai import multiscale_features as msf
from src.indep_ai import pipeline as ai
from src.indep_ai import train_schedule as ts
from src.indep_ai.dataset import TABLE_FEATURES, forward_labels, residual_labels
from src.indep_ai.universe import HOUR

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


# ======================================================================================
# 五、mlp_multiscale：闭式参数量、输出布局、凸性与梯度流通（口径 K28-8）
# ======================================================================================
def test_closed_form_param_counts_match_the_trainable_tensors_for_the_three_registered_shapes() -> None:
    torch = pytest.importorskip("torch")
    closed = MATRIX["track3_native_multiscale_mlp"]["architecture"]["closed_form_params"]
    assert closed == {"d42_head_24h": 55_143, "d42_scale_gate": 55_434, "d28_scale_gate": 53_194}
    torch.manual_seed(0)
    for in_features, fusion, expected in ((42, msm.FUSION_HEAD_24H, 55_143), (42, msm.FUSION_SCALE_GATE, 55_434), (28, msm.FUSION_SCALE_GATE, 53_194)):
        params = msm.MsParams(fusion_mode=fusion)
        model = msm.build_multiscale(params, in_features=in_features, head_stats=([0.0] * 3, [1.0] * 3))
        assert msm.param_count(in_features, params) == expected == msm.trainable_params(model) == sum(int(p.numel()) for p in model.parameters())
    with pytest.raises(ValueError, match="head_stats"):
        msm.build_multiscale(msm.MsParams(fusion_mode=msm.FUSION_SCALE_GATE), in_features=42)  # scale_gate 必须给出三头的 (mu, std)
    assert msm.build_multiscale(msm.MsParams(), in_features=42) is not None  # head_24h 不需要
    with pytest.raises(ValueError, match="multi_horizons 只能是登记的"):
        msm.MsParams(multi_horizons=(24, 48, 72))
    with pytest.raises(ValueError, match="horizon_clips 只能是登记的"):
        msm.MsParams(horizon_clips=(0.25, 0.40, 0.60))
    with pytest.raises(ValueError, match="fusion_mode 只能是"):
        msm.MsParams(fusion_mode="gate")
    assert msm.LABEL_REACH_HOURS == 168 and msm.horizon_scale(72) == pytest.approx(math.sqrt(3.0)) and msm.horizon_scale(24) == 1.0


def test_forward_layout_gate_convexity_and_the_trade_column_formula() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    mu, std = [0.01, -0.02, 0.03], [0.2, 0.3, 0.4]
    gate = msm.build_multiscale(msm.MsParams(fusion_mode=msm.FUSION_SCALE_GATE), in_features=42, head_stats=(mu, std))
    head = msm.build_multiscale(msm.MsParams(), in_features=42)
    x = torch.randn(64, 42)
    out = gate(x)
    assert out.shape == (64, msm.N_HEADS_OUT) and (msm.TRADE_COL, msm.HORIZON_COL, msm.GATE_COL) == (0, 5, 8)
    g, p = msm.gate_weights(out), msm.horizon_predictions(out)
    assert torch.allclose(g.sum(1), torch.ones(64), atol=1e-6) and bool((g > 0).all())  # 凸权重：Σ g = 1
    assert torch.allclose(g[0], torch.full((3,), 1 / 3), atol=1e-6)  # 严格零初始化的 Linear：初始门控 [1/3, 1/3, 1/3]
    raw = p * torch.tensor(std) + torch.tensor(mu)  # 各头还原到收益单位
    assert torch.allclose(out[:, msm.TRADE_COL], ((g * raw).sum(1) - mu[0]) / std[0], atol=1e-6)  # 加权和折回 24H 头的标准化尺度
    with torch.no_grad():
        gate.gate.weight.normal_()  # 打破零初始化：门控随样本变化、仍是凸权重
    moved = msm.gate_weights(gate(x))
    assert not torch.allclose(moved[0], moved[1]) and torch.allclose(moved.sum(1), torch.ones(64), atol=1e-6)
    out_head = head(x)
    assert torch.equal(out_head[:, msm.TRADE_COL], out_head[:, msm.HORIZON_COL])  # head_24h：交易预测就是 p̂_24
    assert torch.equal(msm.gate_weights(out_head), torch.tensor([[1.0, 0.0, 0.0]]).repeat(64, 1)) and head.gate is None
    assert msm.last_shared_layer(head) is head.read_fc


def test_gradients_flow_from_the_trade_column_to_the_gate_and_every_horizon_head() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    x = torch.randn(32, 42)
    gate = msm.build_multiscale(msm.MsParams(fusion_mode=msm.FUSION_SCALE_GATE), in_features=42, head_stats=([0.0] * 3, [1.0] * 3))
    with torch.no_grad():
        gate.gate.weight.normal_()
    gate(x)[:, msm.TRADE_COL].sum().backward()
    assert float(gate.gate.weight.grad.abs().sum()) > 0 and float(gate.read_fc.weight.grad.abs().sum()) > 0
    assert bool(gate.head_ret.weight.grad.abs().sum(dim=1).gt(0).all())  # 凸权重都 > 0：交易列的梯度流到三个头
    head = msm.build_multiscale(msm.MsParams(), in_features=42)
    head(x)[:, msm.TRADE_COL].sum().backward()
    rows = head.head_ret.weight.grad.abs().sum(dim=1)
    assert float(rows[0]) > 0 and float(rows[1]) == 0 and float(rows[2]) == 0  # head_24h：交易列只是 24H 头
    head = msm.build_multiscale(msm.MsParams(), in_features=42)
    head(x)[:, msm.HORIZON_COL + 2].sum().backward()
    rows = head.head_ret.weight.grad.abs().sum(dim=1)
    assert float(rows[2]) > 0 and float(rows[0]) == 0 and float(rows[1]) == 0  # 168H 头自己的损失只到自己的那一行


# ======================================================================================
# 六、训练接线：周期头标签、168h 严格边界、配置约束、训练函数的因果性（口径 K28-9 / K28-10 / K28-11）
# ======================================================================================
def _smoke_world(run: str, **model_changes: Any) -> tuple[ai.AiParams, Any]:
    cfg = _config(run)
    cfg["model"]["params"].update(model_changes)
    params = ai.smoke_params(ai.load_params(cfg, run_id=run))
    return params, ai.build_world(params, smoke=True)


def test_horizon_targets_are_the_registered_transform_and_the_24h_head_is_table_y_fit() -> None:
    params, world = _smoke_world("p28_ms_mlp_24h")
    table, spec, schedule = world.table, params.model_params, params.train_schedule
    fit, val, test = ts.split_rows(table, world.codes, world.folds[0], schedule, 24, reach_hours=msm.LABEL_REACH_HOURS)
    rows = np.concatenate([fit, val, test])
    norm_h, mask_h, stats_h = ca.multiscale_targets(table, world.dense, spec, fit, rows)
    assert len(norm_h) == 3 and all(item.shape == rows.shape for item in norm_h) and all(item.shape == rows.shape for item in mask_h)
    def labels(hours: int) -> np.ndarray:  # 样本表只对入窗资格成立的行出标签（build_samples 的成员集合）
        return np.where(table.eligible, forward_labels(world.dense, table.symbol_idx, table.hour_idx, hours), np.nan)

    assert np.array_equal(residual_labels(table.hour_idx, labels(24)), table.y_fit, equal_nan=True)
    expected, mu, std = mlp._scale_target(table.y_fit, fit, (mlp.MAIN_CLIP_FLOOR, mlp.MAIN_CLIP_CEIL))
    assert np.array_equal(norm_h[0], (expected[rows] - mu) / (std + 1e-8), equal_nan=True) and stats_h[0] == (mu, std)  # 24H 头与 table.y_fit 同源
    for k, (hours, clip) in enumerate(zip((72, 168), (0.40, 0.50), strict=True), start=1):  # 72 / 168H 头：去均值 → 截断 → ÷√(H/24) → 拟合段标准化
        bound = clip / msm.horizon_scale(hours)
        manual, mu_h, std_h = mlp._scale_target(residual_labels(table.hour_idx, labels(hours)) / msm.horizon_scale(hours), fit, (-bound, bound))
        assert np.array_equal(norm_h[k], (manual[rows] - mu_h) / (std_h + 1e-8), equal_nan=True) and stats_h[k] == (mu_h, std_h)
        assert np.all(np.abs(manual[rows][np.isfinite(manual[rows])]) <= bound + 1e-12)
    assert all(np.array_equal(mask, np.isfinite(norm)) for mask, norm in zip(mask_h, norm_h, strict=True))
    assert bool(mask_h[0][: fit.size].all()) and bool(mask_h[0][fit.size : fit.size + val.size].all())  # 拟合 / 验证行按 24H 标签有效选出
    assert mask_h[2][: fit.size].sum() <= mask_h[1][: fit.size].sum() <= mask_h[0][: fit.size].sum()  # 跨度越长、标签缺得越多


def test_split_rows_reach_override_trims_fit_and_val_to_the_168h_label_and_refuses_legacy() -> None:
    params, world = _smoke_world("p28_ms_mlp_24h")
    table, schedule = world.table, params.train_schedule
    for fold in world.folds:
        fit0, val0, test0 = ts.split_rows(table, world.codes, fold, schedule, 24)
        fit1, val1, test1 = ts.split_rows(table, world.codes, fold, schedule, 24, reach_hours=msm.LABEL_REACH_HOURS)
        assert np.array_equal(test0, test1) and set(fit1.tolist()) <= set(fit0.tolist()) and set(val1.tolist()) <= set(val0.tolist())
        val_hour, test_hour = int((fold.val_start - table.start) / HOUR), int((fold.test_start - table.start) / HOUR)
        assert int(table.hour_idx[fit1].max()) <= val_hour - 168 - 1 and int(table.hour_idx[val1].max()) <= test_hour - 168 - 1  # t + 168h 严格早于下一段首根 K 线
        dropped = np.setdiff1d(fit0, fit1)
        assert dropped.size > 0 and np.all(table.hour_idx[dropped] + 168 >= val_hour) and np.all(table.hour_idx[dropped] + 24 < val_hour)  # 恰是 24H 标签够、168H 标签不够的样本
    with pytest.raises(ValueError, match="strict_v2"):
        ts.split_rows(table, world.codes, world.folds[0], None, 24, reach_hours=168)


BLEND_SOURCES = {
    "p28_ms_blend_24h": ("p28_ms_lgbm_24h", "p28_ms_lgbm_24h", "p28_ms_mlp_24h"),
    "p28_ms_blend_gate": ("p28_ms_lgbm_24h", "p28_ms_lgbm_24h", "p28_ms_mlp_gate"),
    "p28_ms_blend_28d_ablation": ("p28_base_lgbm_p168", "p28_base_lgbm_p168", "p28_ms_mlp_28d_ablation"),
}  # 融合配置 ID → (正文来源 = LGBM 一侧, 源 A, 源 B)


def test_the_three_track3_configs_and_three_blends_match_the_matrix_and_the_registered_switches() -> None:
    track3 = MATRIX["track3_native_multiscale_mlp"]
    arch = track3["architecture"]
    for run in track3["mandatory_gpu_runs"]:
        params = ai.load_params(_config(run["id"]), run_id=run["id"])
        spec, rules = params.model_params, params.rules
        assert params.model_kind == track3["model_kind"] == msm.MLP_MULTISCALE and params.multiscale_features is run["multiscale_features"]
        assert spec.fusion_mode == run["fusion_mode"] and msm.param_count(params.n_table_features, spec) == run["expected_params"]
        assert (spec.stem_width, spec.bottleneck_width, spec.readout_width, spec.dropout) == tuple(arch[k] for k in ("stem_width", "bottleneck_width", "readout_width", "dropout"))
        assert list(spec.multi_horizons) == arch["multi_horizons"] and list(spec.horizon_clips) == arch["horizon_clips"]
        assert (spec.horizon_aux_weight, spec.risk_aux_weight, spec.mix_sup_weight) == tuple(arch[k] for k in ("horizon_aux_weight", "risk_aux_weight", "mix_sup_weight"))
        assert params.folds.purge_hours == arch["purge_hours"] == msm.LABEL_REACH_HOURS == arch["label_reach_hours"]
        block = params.cost_aware
        assert (block.chunk_days, block.lambda_fee, block.lambda_gross, block.return_scale, block.surrogate_tau, block.surrogate_tau_deadband) == tuple(
            arch["cost_aware"][k] for k in ("chunk_days", "lambda_fee", "lambda_gross", "return_scale", "surrogate_tau", "surrogate_tau_deadband"))
        assert block.enabled and params.short_slope_fixed and params.fold_cache is run["fold_cache"] and params.training_curves
        assert params.train_schedule.boundary_version == "strict_v2" and params.window.hold_hours == 24 and params.window.label_clip == 0.25
        assert (rules.entry_thresh, rules.exit_thresh) == (0.0020, 0.0004) and rules.regime_scale_mode == "off" and rules.macro_gate_min_z is None
        assert (rules.deadband_post_scale, rules.order_risk_review, rules.order_review_conservative, rules.execution_watch) == (True, True, True, True)
        assert params.window.label_mode == "cs_residual" and params.n_table_features == (42 if run["multiscale_features"] else 28)
        assert params.model_detail().startswith("原生多尺度多头网络") and f"{run['expected_params']:,} 个可训练参数" in params.model_detail()
        assert params.model_label == ai.MODEL_LABELS[msm.MLP_MULTISCALE] and ai.EPOCH_LABELS[msm.MLP_MULTISCALE] == "训练轮"
    assert ai.MODEL_KINDS[-1] == ai.PARAM_KINDS[-1] == msm.MLP_MULTISCALE and ai.fold_code_modules(msm.MLP_MULTISCALE) == ("models_multiscale.py", "models_mlp.py", "dataset.py", "universe.py")
    assert [item["id"] for item in track3["mandatory_blends"]] == list(BLEND_SOURCES)
    for blend in track3["mandatory_blends"]:
        mine, source = _config(blend["id"]), _config(BLEND_SOURCES[blend["id"]][0])
        mine["run"].pop("name"), source["run"].pop("name")
        assert mine == source and blend["sources"] == [f"outputs/{name}" for name in BLEND_SOURCES[blend["id"]][1:]]  # 融合配置的正文 = LGBM 一侧，只改运行名
        params = ai.load_params(_config(blend["id"]), run_id=blend["id"])
        assert params.model_kind == "lgbm" and params.cost_aware is None and params.multiscale_features is ("28d" not in blend["id"])


def test_load_params_refuses_combinations_outside_k28_10() -> None:
    def broken(edit: Any) -> dict[str, Any]:
        cfg = _config("p28_ms_mlp_24h")
        edit(cfg)
        return cfg

    cases = [
        ("只配交易项打开", lambda c: c["model"]["params"]["cost_aware"].update(lambda_fee=0.0, lambda_gross=0.0)),
        ("boundary_version: strict_v2", lambda c: c["model"]["params"].pop("boundary_version")),  # 缺省 = legacy（显式写 legacy 与其他模型一样按未约定的键拒绝）
        ("purge_hours >= 168", lambda c: c["folds"].update(purge_hours=24)),
        ("hold_hours: 24", lambda c: c["window"].update(hold_hours=48)),
        ("cs_residual", lambda c: c["window"].update(label_mode="absolute")),
        ("不配训练安排三个开关", lambda c: c["model"]["params"].update(label_horizon_hours=48)),
        ("不配训练安排三个开关", lambda c: c["model"]["params"].update(sample_order="time")),
        ("不配训练安排三个开关", lambda c: c["model"]["params"]["cost_aware"].update(shuffle_chunks=True)),
        ("不配训练安排三个开关", lambda c: c["model"]["params"].update(trade_phases=[0, 4, 8, 12, 16, 20])),
        ("不配弱信号滤网", lambda c: c["trading"].update(weak_entry_filter_quantile=0.1)),
        ("主动调仓日历", lambda c: c["trading"].update(decision_stride_days=2)),
        ("单时点", lambda c: c["trading"].update(phase_budget=[0, 4, 8, 12, 16, 20])),
        ("D0 交易规则", lambda c: c["trading"].update(no_reversal=True)),
        ("D0 交易规则", lambda c: c["trading"].update(signal_mode="raw")),
        ("D0 交易规则", lambda c: c["trading"].update(calibration={"enabled": True})),
    ]
    for message, edit in cases:
        with pytest.raises(ValueError, match=message):
            ai.load_params(broken(edit))
    with pytest.raises(ValueError, match="model.kind 只能是"):
        ai.load_params(broken(lambda c: c["model"].update(kind="mlp_multiscale_v2")))
    with pytest.raises(ValueError, match="未约定"):  # MsParams 的字段集合是锁定的：M0 的 batch_size 不在其中
        ai.load_params(broken(lambda c: c["model"]["params"].update(batch_size=256)))


def test_the_trainer_refuses_the_same_combinations_before_touching_the_panel() -> None:
    params, world = _smoke_world("p28_ms_mlp_gate")
    with pytest.raises(ValueError, match="boundary_version: strict_v2"):
        ca.fit_predict_multiscale(world, dataclasses.replace(params, train_schedule=None), 0, 42)
    with pytest.raises(ValueError, match="只拟合 model.kind"):
        ca.fit_predict_multiscale(world, dataclasses.replace(params, model_kind="mlp_multitask"), 0, 42)
    with pytest.raises(ValueError, match="交易项打开"):
        ca.fit_predict_multiscale(world, dataclasses.replace(params, cost_aware=dataclasses.replace(params.cost_aware, lambda_fee=0.0, lambda_gross=0.0)), 0, 42)
    with pytest.raises(ValueError, match="hold_hours: 24"):
        ca.fit_predict_multiscale(world, dataclasses.replace(params, window=dataclasses.replace(params.window, hold_hours=72)), 0, 42)
    with pytest.raises(ValueError, match="单时点"):
        ca.fit_predict_multiscale(world, dataclasses.replace(params, rules=dataclasses.replace(params.rules, no_reversal=True)), 0, 42)


def test_the_surrogate_sigmoid_is_overflow_safe_and_unchanged_inside_the_double_range() -> None:
    """阶段二十八：55k 参数的网络在未训练的头几轮会给出 |z| 上千的分数；``math.exp`` 在 |z| > 709 时抛 OverflowError。|z| ≤ 709 仍是原式（逐位相同），
    之外取渐近值 σ(z) = exp(z)（下溢为 0）/ 1.0——既有路径从未到过这个范围，入库结果不受影响。"""
    for z in (-783.0, -1000.0):
        assert ca._sigmoid(z) == math.exp(z) == 0.0 and ca._sigmoid_prime(z) == 0.0
        assert ca._sigmoid(-z) == 1.0 and ca._sigmoid_prime(-z) == 0.0
    assert ca._sigmoid(-710.0) == math.exp(-710.0) > 0.0 and ca._sigmoid_prime(-710.0) == pytest.approx(math.exp(-710.0), rel=1e-12)  # 次正规数：仍按渐近式给值
    for z in (-709.0, -700.0, -37.0, -1.0, 0.0, 0.5, 37.0, 700.0, 709.0):
        expected = 1.0 / (1.0 + math.exp(-z))
        assert ca._sigmoid(z) == expected and ca._sigmoid_prime(z) == expected * (1.0 - expected)


def test_trainer_predictions_do_not_read_the_dense_panel_after_the_test_start() -> None:
    """训练函数只从稠密面板读标签（拟合 / 验证行按 168h 严格截断）与拟合段的时间块回放：测试段中段之后的 K 线全部换掉，预测逐位相同。"""
    params, world = _smoke_world("p28_ms_mlp_gate", device="cpu")
    dense = world.dense
    cut = dense.hour_index(world.folds[0].test_start) + 360  # 测试段中段
    rng = np.random.default_rng(1)
    close = np.array(dense.close, dtype=np.float64, copy=True)
    close[:, cut:] = np.where(np.isfinite(close[:, cut:]), close[:, cut:] * np.exp(rng.standard_normal(close[:, cut:].shape) * 0.02), np.nan)
    valid = np.array(dense.valid, copy=True)
    valid[1, cut + 50 :: 97] = False  # 零散的单小时缺线（不造出整窗全缺的样本：forward_aux_labels 对它发出 RuntimeWarning）
    perturbed = dataclasses.replace(dense, close=close, valid=valid, _cum_valid=None, _cum_qv=None, _cum_funding=None)
    assert not np.array_equal(np.nan_to_num(dense.close[:, cut:]), np.nan_to_num(perturbed.close[:, cut:]))
    before = ca.fit_predict_multiscale(world, params, 0, 42)
    after = ca.fit_predict_multiscale(dataclasses.replace(world, dense=perturbed), params, 0, 42)
    assert np.array_equal(before.pred_test, after.pred_test) and before.pred_test.dtype == np.float64 and bool(np.isfinite(before.pred_test).all())
    assert before.info["n_params"] == 55_434 and before.info["model"] == msm.MLP_MULTISCALE and before.info["cost_aware"]["identity_max"] <= 1e-8
    assert after.info["val_loss"] == before.info["val_loss"] and after.info["best_epoch"] == before.info["best_epoch"]
    assert set(before.info["multiscale"]) == {"fusion_mode", "gate_weights", "val_horizon_huber", "fit_horizon_huber", "mix_huber", "n_valid_labels", "head_stats", "label_reach_hours"}


@pytest.mark.slow
def test_smoke_runs_carry_mlp_multiscale_and_the_blends_end_to_end(tmp_path: Path) -> None:
    out, reports = tmp_path / "out", tmp_path / "reports"

    def write(run: str, *, subdir: str = "") -> Path:
        cfg = _config(run)
        cfg["run"].update(output_dir=str(out / subdir), reports_dir=str(reports))
        path = tmp_path / f"{subdir or run}.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    from scripts.run_phase9_indep_ai import main as ai_cli

    expected = {"p28_ms_mlp_24h": (55_143, 42, msm.FUSION_HEAD_24H), "p28_ms_mlp_gate": (55_434, 42, msm.FUSION_SCALE_GATE), "p28_ms_mlp_28d_ablation": (53_194, 28, msm.FUSION_SCALE_GATE)}
    for run, (n_params, width, fusion) in expected.items():
        assert ai_cli(["--config", str(write(run, subdir=run)), "--smoke-test", "--no-reports"]) == 0
        summary = json.loads((out / run / "smoke_mlp_multiscale" / "summary.json").read_text(encoding="utf-8"))
        assert summary["stage"] == ai.STAGE_P28 and summary["model"]["n_params"] == n_params and summary["model"]["n_features"] == width
        assert summary["model"]["kind"] == msm.MLP_MULTISCALE and summary["model"]["label"] == ai.MODEL_LABELS[msm.MLP_MULTISCALE]
        assert "原生多尺度多头网络：Stem" in summary["config_line"] and ("跨尺度长周期特征" in summary["config_line"]) is (width == 42)
        rows = [row for unit in summary["runs"].values() for member in ai.runs_all(unit["training"]) for row in member]
        block = summary["multiscale"]
        assert block["fusion_mode"] == fusion and block["n_runs"] == len(rows) and block["label_reach_hours"] == 168
        gate = block["gate_weights"]
        if fusion == msm.FUSION_HEAD_24H:
            assert [gate[name]["median"] for name in ("24", "72", "168")] == [1.0, 0.0, 0.0] and block["mix_huber_median"] is None
        else:
            assert all(0.0 < gate[name]["median"] < 1.0 for name in gate)
            assert all(sum(row["multiscale"]["gate_weights"]["mean"]) == pytest.approx(1.0, abs=1e-5) for row in rows)  # 逐折的均值向量是凸权重；跨折的中位数不必恰好加总为 1
            assert block["mix_huber_median"]["val"] > 0 and block["fit_horizon_huber_median"]["168"] > 0
        assert rows and all(row["multiscale"]["fusion_mode"] == fusion and "grad_terms" in row["cost_aware"] and "curve" in row for row in rows)
        assert all(row["n_fit"] > 0 and row["multiscale"]["n_valid_labels"]["168"]["fit"] <= row["n_fit"] for row in rows)
    for lgbm in ("p28_ms_lgbm_24h", "p28_base_lgbm_p168"):
        assert ai_cli(["--config", str(write(lgbm, subdir=lgbm)), "--smoke-test", "--no-reports"]) == 0
    for blend, (_, side_a, side_b) in BLEND_SOURCES.items():
        kind_a = "mlp_multiscale" if "mlp" in side_a else "lgbm"
        kind_b = "mlp_multiscale" if "mlp" in side_b else "lgbm"
        sources = f"{out / side_a / f'smoke_{kind_a}'},{out / side_b / f'smoke_{kind_b}'}"
        assert ai_cli(["--config", str(write(blend, subdir=blend)), "--smoke-test", "--no-reports", "--blend-preds", sources]) == 0
        summary = json.loads((out / blend / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
        assert summary["blend"]["mode"] == bld.BLEND_MODE and "multiscale" not in summary
        assert [source["side"] for source in summary["blend"]["sources"]] == ["A", "B"]  # 冒烟里源运行名是 smoke_<model.kind>
        assert sorted(source["run_id"] for source in summary["blend"]["sources"]) == sorted((f"smoke_{kind_a}", f"smoke_{kind_b}"))
        assert all(str(source["dir"]).replace("\\", "/").endswith(f"{side}/{f'smoke_{kind}'}") for source, side, kind in zip(summary["blend"]["sources"], (side_a, side_b), (kind_a, kind_b), strict=True))
