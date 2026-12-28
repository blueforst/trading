"""阶段二十三 · Batch 2 正交扩维、因果 Regime 缩放与异构预测融合（docs/PHASE23_REGISTER.md）。

覆盖面：
1. 联合层适配器的纯开发窗导出（T3 三套面板 + Batch 2 两张表）：锁定公式、冒烟、封存断言与导出目录闸门；
2. ``batch2_features``：因果滚动经验百分位与手算参考逐位一致、并列与缺失、符号翻转、中性回退、T−2 滞后列、**未来扰动零偏差**、
   列拼接的主键对齐、封存读取拒绝、只读统计与机械准入；
3. 回测器 ``trading.regime_scale_mode``（裁决 K5 流水线）：关闭 = 原分支逐位不变、系数乘在波动缩放上、放大时单仓截断 + 净敞口上限重跑、
   约束校验、回测层面的未来扰动（前缀不变）；
4. 流水线接线：配置解析、关闭时配置快照 / 折缓存指纹 / 复用签名逐字节不变、声明时三处都并入、非法组合拒绝、冒烟端到端；
5. 异构预测级融合：公式手算、跳过规则、主键对齐拒绝、源配置核对；
6. 纯开发窗 T3_ASVOL 参照 ``p23_ref_t3_dev`` 的登记册。
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import test_phase18_order_review as T18
import test_phase22_execution as T22X
from landed_paths import normalize_text
from src.config import DEV_SEALED_FROM, REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import batch2_features as b2f
from src.indep_ai import blend as bld
from src.indep_ai import cells as ce
from src.indep_ai import compare_p9 as c9
from src.indep_ai import pipeline as ai
from src.indep_ai.dataset import TABLE_FEATURES

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
LGBM_RUNS = {"p23_lgbm_base_v2": (None, 28), "p23_lgbm_p": (("pack_p",), 31), "p23_lgbm_pm": (("pack_p", "pack_m"), 36)}
MLP_RUNS = ("p23_mlp_base_v2", "p23_mlp_base_v2_r2", "p23_mlp_p", "p23_mlp_p_r2", "p23_mlp_pm", "p23_mlp_pm_r2")
T0 = datetime(2020, 1, 1, tzinfo=UTC)
MARKET_FEATURES = list(b2f.MARKET_COLUMNS)
INDICATORS = [name for name, _ in b2f.REGIME_INDICATORS]


def _config(run: str) -> dict[str, Any]:
    return yaml.safe_load((AI_DIR / f"{run}.yaml").read_text(encoding="utf-8"))


def _regime_rules(**changes: Any) -> bt.TradingRules:
    """统一 P0 执行基线（阶段十映射 + 缩放后死区 + 订单复核 + 保守订单复核）。"""
    return dataclasses.replace(T18.rules(), deadband_post_scale=True, order_risk_review=True, order_review_conservative=True, **changes)


def _market(days: int = 480, *, seed: int = 0, start: datetime = T0) -> pl.DataFrame:
    """``days`` 天的 1H UTC 整点市场级表：五个指标列各自独立的标准正态（``dvol_avail`` 恒为 1）。"""
    rng = np.random.default_rng(seed)
    n = days * 24
    return pl.DataFrame(
        {
            "timestamp": pl.Series([start + timedelta(hours=hour) for hour in range(n)], dtype=pl.Datetime("ms", "UTC")),
            **{name: rng.standard_normal(n) for name in MARKET_FEATURES},
            "dvol_avail": np.ones(n),
        }
    )


def _replace_where(frame: pl.DataFrame, mask: pl.Expr, columns: list[str], seed: int) -> pl.DataFrame:
    """把 ``mask`` 为真的行上 ``columns`` 的值换成新噪声（未来扰动用）。"""
    rng = np.random.default_rng(seed)
    return frame.with_columns(
        [pl.when(mask).then(pl.Series(rng.standard_normal(frame.height))).otherwise(pl.col(name)).alias(name) for name in columns]
    )


def _per_symbol(dense: Any, rng: np.random.Generator) -> pl.DataFrame:
    """每个有效 ``(合约, 小时)`` 一行的逐币种表（按合约、小时升序）：主键与三列特征。"""
    flat = np.flatnonzero(dense.valid)
    return pl.DataFrame(
        {
            "symbol": np.asarray(dense.symbols)[flat // dense.n_hours],
            "timestamp": pl.Series([dense.start + timedelta(hours=int(hour)) for hour in flat % dense.n_hours], dtype=pl.Datetime("ms", "UTC")),
            "prem_z_168h": rng.standard_normal(flat.size), "prem_chg_24h": rng.standard_normal(flat.size), "prem_range_rel_hl": rng.standard_normal(flat.size),
        }
    )


# ======================================================================================
# 一、联合层适配器：锁定公式、冒烟导出、封存与目录闸门
# ======================================================================================
def test_prem_range_rel_hl_is_the_locked_formula_with_the_two_smoothing_constants() -> None:
    from src.joint.data_ext_adapter import P23_REL_CLIP, P23_REL_DEN_EPS, P23_REL_NUM_EPS, prem_range_rel_hl

    prem = np.array([0.001, 0.002, 0.0, 5.0, 0.0, -1.0, np.nan])
    hl = np.array([0.010, 0.004, 0.0, 0.0, 1.0, 0.010, 0.010])
    got = prem_range_rel_hl(prem, hl, np.array([24, 24, 24, 24, 24, 15, 24]))
    raw = [
        np.log((0.001 + P23_REL_NUM_EPS) / (0.010 + P23_REL_DEN_EPS)),
        np.log((0.002 + P23_REL_NUM_EPS) / (0.004 + P23_REL_DEN_EPS)),
        np.log(P23_REL_NUM_EPS / P23_REL_DEN_EPS),
        np.log((5.0 + P23_REL_NUM_EPS) / P23_REL_DEN_EPS),  # 越过上限
        np.log(P23_REL_NUM_EPS / (1.0 + P23_REL_DEN_EPS)),  # 越过下限
        np.nan,  # hl_mean_24h 的有效槽位不足 16
        np.nan,  # prem_range_24h 缺失
    ]
    assert (P23_REL_NUM_EPS, P23_REL_DEN_EPS, P23_REL_CLIP) == (1e-6, 1e-4, (-6.0, 2.0))
    assert np.array_equal(np.isnan(got), np.isnan(raw))
    keep = ~np.isnan(raw)
    assert np.array_equal(got[keep], np.clip(np.asarray(raw)[keep], -6.0, 2.0))
    assert got[3] == 2.0 and got[4] == -6.0 and abs(got[2] - np.log(0.01)) < 1e-12


def test_the_p23_export_refuses_data_folders_and_the_protected_dev_panels(tmp_path: Path) -> None:
    from src.joint.data_ext_adapter import _guard_p23_out

    protected = (REPO_ROOT / "outputs/p13a_dev_panels").resolve()
    for bad in ("outputs/p13a_dev_panels", "outputs/p13a_dev_panels/panel", "data", "data/panel", "data_ext"):
        with pytest.raises(ValueError, match="导出目录不能是数据目录或受保护的面板目录"):
            _guard_p23_out(REPO_ROOT / bad, REPO_ROOT / "data_ext", protected)
    _guard_p23_out(tmp_path / "out", REPO_ROOT / "data_ext", protected)  # 一个新的输出目录放行
    from src.joint.data_ext_adapter import T3_DEV_START
    from src.config import DEV_SEALED_FROM as SEAL

    assert T3_DEV_START == datetime(2022, 11, 1, tzinfo=UTC) and SEAL == DEV_SEALED_FROM


@pytest.mark.slow
def test_both_export_targets_run_on_three_dev_months_and_assert_the_seal(tmp_path: Path) -> None:
    """冒烟窗口 2022-04-01 ~ 2022-06-30（开发窗内）：三套 T3 面板与 Batch 2 两张表的右端都不超过 2026-05-31 23:00。"""
    from scripts.build_p23_dev_panels import main as export_cli

    assert export_cli(["--smoke-test", "--out", str(tmp_path / "panels")]) == 0
    for name in ("panel", "spot_panel", "metrics_panel"):
        files = sorted((tmp_path / "panels" / "t3" / name).rglob("*.parquet"))
        assert files and all(file.stat().st_size > 0 for file in files)
    per = pl.read_parquet(tmp_path / "panels" / "batch2" / b2f.PER_SYMBOL_FILE)
    market = pl.read_parquet(tmp_path / "panels" / "batch2" / b2f.MARKET_FILE)
    from src.joint.data_ext_adapter import P23_MARKET_SCHEMA, P23_PER_SYMBOL_SCHEMA

    assert per.schema == pl.Schema(P23_PER_SYMBOL_SCHEMA) and market.schema == pl.Schema(P23_MARKET_SCHEMA)  # 逐币种：五个溢价候选 + hl_mean_24h + prem_range_rel_hl
    assert set(b2f.PER_SYMBOL_COLUMNS) | {"hl_mean_24h"} <= set(per.columns)  # 独立 AI 线只读 Pack P 三列（T−2 对照列在市场级表里）
    assert {"timestamp", *b2f.MARKET_COLUMNS} == set(market.columns)
    assert per["timestamp"].max() <= datetime(2026, 5, 31, 23, tzinfo=UTC) and market["timestamp"].max() < DEV_SEALED_FROM
    with pytest.raises(SystemExit, match="登记锁定的"):  # 正式导出的窗口不接受别的 --start / --end
        export_cli(["--target", "t3", "--start", "2022-11-02"])


# ======================================================================================
# 二、batch2_features：因果滚动百分位、Regime 得分、未来扰动、列拼接、封存读取
# ======================================================================================
def _brute_percentile(y: np.ndarray, look: int, mind: int) -> np.ndarray:
    out = np.full(y.size, np.nan)
    for d in range(y.size):
        window = [value for value in y[max(0, d - look):d] if np.isfinite(value)]
        if len(window) >= mind and np.isfinite(y[d]):
            out[d] = (sum(value < y[d] for value in window) + 0.5 * sum(value == y[d] for value in window)) / len(window)
    return out


def test_rolling_percentile_equals_a_brute_force_reference_including_ties_and_gaps() -> None:
    rng = np.random.default_rng(23)
    for look, mind in ((3, 2), (5, 1), (365, 90)):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(b2f, "REGIME_LOOKBACK_DAYS", look)
            patch.setattr(b2f, "REGIME_MIN_DAYS", mind)
            for _ in range(120):
                y = rng.standard_normal(int(rng.integers(1, 420)))
                y[rng.random(y.size) < 0.2] = np.nan
                y[y.size // 3] = y[0]  # 人为制造并列
                got, expected = b2f._rolling_percentile(y), _brute_percentile(y, look, mind)
                assert np.array_equal(np.isnan(got), np.isnan(expected))
                keep = ~np.isnan(expected)
                assert np.allclose(got[keep], expected[keep], atol=1e-15, rtol=0)
    assert np.isnan(b2f._rolling_percentile(np.array([np.nan, np.nan]))).all() and b2f._rolling_percentile(np.zeros(0)).size == 0


def _hand_market() -> pl.DataFrame:
    days = 6
    return pl.DataFrame(
        {
            "timestamp": pl.Series([T0 + timedelta(days=day) for day in range(days)], dtype=pl.Datetime("ms", "UTC")),  # 只在每天 00:00 UTC 有记录
            "stable_mcap_chg_30d": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # 严格递增：每天的历史百分位都是 1
            "btc_iv_rv_spread": [10.0, 9.0, 8.0, 7.0, 20.0, 5.0],  # 最后一天掉到窗口的最下面：百分位 0
            "btc_dvol_chg_24h": [np.nan] * days,  # 恒缺失：从不参与
            "cb_btc_vol_share_24h": [1.0, 1.0, 1.0, 1.0, 1.0, 9.0],  # 符号 −1：最后一天是窗口里最大的原值 → 带符号后最小 → 百分位 0
            "dvol_avail": [1.0] * days,
            "stable_mcap_chg_30d_lag2d": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],  # T−2 对照列：与正式列反序
        }
    )


def test_regime_score_matches_a_hand_example_with_ties_sign_flip_and_neutral_fallback() -> None:
    market = _hand_market()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(b2f, "REGIME_LOOKBACK_DAYS", 4)
        patch.setattr(b2f, "REGIME_MIN_DAYS", 2)
        score, lag2 = b2f.regime_score(market), b2f.regime_score(market, defillama_lag=2)
    # 参与的指标：第 0 天没有历史、第 1 天只有 1 个观测（< 2）→ 都不参与 → 中性 0.5；第 2 天起 x1 / x2 / x4 三个都参与
    assert score["n_active"].tolist() == [0, 0, 3, 3, 3, 3]
    # 第 2 / 3 天：x1 高于窗口里全部（1）、x2 低于窗口里全部（0）、x4 带符号后与窗口全部并列（0.5）→ (1 + 0 + 0.5) / 3 = 0.5
    # 第 4 天：x2 跳到窗口最上面（1）→ (1 + 1 + 0.5) / 3 = 5 / 6；第 5 天：x1 = 1、x2 = 0（窗口 {9, 8, 7, 20} 全部大于 5）、
    # x4 = 0（带符号后 −9 小于全部 −1：原值向上跳 = 带符号后的极低分位）→ 1 / 3
    assert np.allclose(score["score"], [0.5, 0.5, 0.5, 0.5, 5 / 6, 1 / 3])
    # T−2 用对照列（反序）：第 2 / 3 天 x1 的百分位是 0 → 1 / 6；第 4 天 (0 + 1 + 0.5) / 3 = 0.5；第 5 天三个都是 0
    assert np.allclose(lag2["score"], [0.5, 0.5, 1 / 6, 1 / 6, 0.5, 0.0]) and lag2["n_active"].tolist() == score["n_active"].tolist()
    with pytest.raises(ValueError, match="DefiLlama 的日度滞后只能是"):
        b2f.regime_score(market, defillama_lag=3)
    # 只剩一个指标参与时取中性值：x2 / x4 也恒缺失
    lonely = market.with_columns(pl.lit(np.nan).alias("btc_iv_rv_spread"), pl.lit(np.nan).alias("cb_btc_vol_share_24h"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(b2f, "REGIME_LOOKBACK_DAYS", 4)
        patch.setattr(b2f, "REGIME_MIN_DAYS", 2)
        alone = b2f.regime_score(lonely)
    assert alone["n_active"].tolist() == [0, 0, 1, 1, 1, 1] and np.allclose(alone["score"], 0.5)


def test_multipliers_follow_the_two_locked_formulas() -> None:
    score = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(b2f.regime_multiplier(score, "defensive"), [0.50, 0.75, 1.00, 1.00, 1.00])  # clip(0.50 + R, 0.50, 1.00)：R ≥ 0.50 起贴上限
    assert np.allclose(b2f.regime_multiplier(score, "symmetric"), [0.60, 0.7625, 0.925, 1.0875, 1.25])  # 0.60 + 0.65 × R ∈ [0.60, 1.25]
    assert b2f.REGIME_FORMULA == {"defensive": (0.50, 1.00, 0.50, 1.00), "symmetric": (0.60, 0.65, 0.60, 1.25), "r1_b3_defensive": (0.50, 1.00, 0.50, 1.00)}
    # ^ 阶段二十九 Track 4A 在同一张表上追加了 R1_B3（同防御式；锁定在 tests/test_phase29_b3_ai.py）
    assert (b2f.REGIME_LOOKBACK_DAYS, b2f.REGIME_MIN_DAYS, b2f.REGIME_MIN_ACTIVE, b2f.REGIME_NEUTRAL) == (365, 90, 2, 0.5)
    assert [(name, sign) for name, sign in b2f.REGIME_INDICATORS] == [
        ("stable_mcap_chg_30d", 1.0), ("btc_iv_rv_spread", 1.0), ("btc_dvol_chg_24h", 1.0), ("cb_btc_vol_share_24h", -1.0),
    ]
    with pytest.raises(ValueError, match="regime_scale_mode 只能是"):
        b2f.regime_multiplier(score, "leverage")


def test_future_perturbation_leaves_every_multiplier_before_the_cut_bit_identical() -> None:
    """未来扰动（硬停止条件）：切断日之后的全部指标值换掉 → 之前的得分与系数一个比特都不变；别的 UTC 小时的历史变了也不影响本小时；本小时的历史变了才变。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(b2f, "REGIME_MIN_DAYS", 60)
        days, cut_day = 400, 300
        n_hours, edge = days * 24, cut_day * 24
        cut = T0 + timedelta(days=cut_day)
        market = _market(days=days)
        for mode in ("defensive", "symmetric"):
            base = b2f.regime_scale(market, mode, start=T0, n_hours=n_hours)
            after = b2f.regime_scale(_replace_where(market, pl.col("timestamp") >= cut, INDICATORS, 99), mode, start=T0, n_hours=n_hours)
            assert np.array_equal(after.scores[:edge], base.scores[:edge]) and np.array_equal(after.multipliers[:edge], base.multipliers[:edge])
            assert not np.array_equal(after.multipliers[edge:], base.multipliers[edge:])  # 扰动确实改变了之后
            hour = 7
            other_hours = _replace_where(market, (pl.col("timestamp").dt.hour() != hour) & (pl.col("timestamp") < cut), INDICATORS, 7)
            shifted = b2f.regime_scale(other_hours, mode, start=T0, n_hours=n_hours)
            same_hour = np.arange(hour, edge, 24)
            assert np.array_equal(shifted.multipliers[same_hour], base.multipliers[same_hour])
            assert not np.array_equal(shifted.multipliers[np.arange(hour + 1, edge, 24)], base.multipliers[np.arange(hour + 1, edge, 24)])
            history = market.with_columns(
                pl.when(pl.col("timestamp") == cut - timedelta(days=1)).then(50.0).otherwise(pl.col("stable_mcap_chg_30d")).alias("stable_mcap_chg_30d")
            )
            moved = b2f.regime_scale(history, mode, start=T0, n_hours=n_hours)
            assert moved.scores[edge] != base.scores[edge]  # 同一小时的历史里出现一个极大值：当天的百分位被压低
            assert np.array_equal(moved.scores[: edge - 24], base.scores[: edge - 24])  # 再往前一天的历史不受影响
        assert base.multipliers[edge:].min() >= 0.60 and base.multipliers[edge:].max() <= 1.25


def test_regime_scale_maps_rows_onto_the_dense_hour_axis_and_refuses_off_mode() -> None:
    market = _market(days=10)
    scale = b2f.regime_scale(market, "defensive", start=T0, n_hours=10 * 24 + 5)
    assert (scale.mode, scale.defillama_lag, scale.n_hours) == ("defensive", 1, 245)
    assert (scale.n_active[-5:] == -1).all() and (scale.multipliers[-5:] == 1.0).all()
    assert scale.window(24 * 10, 24 * 10 + 5) == {  # 没有市场级记录的 5 个小时：回退系数 1.0 恰是 defensive 的上限
        "n_hours": 5, "mean": 1.0, "min": 1.0, "max": 1.0, "p10": 1.0, "p50": 1.0, "p90": 1.0, "share_at_low": 0.0,
        "share_at_high": 1.0, "share_neutral": 0.0, "mean_active": None,
    }
    assert scale.window(5, 5) == {"n_hours": 0}
    with pytest.raises(ValueError, match="模式为 off 时不生成序列"):
        b2f.regime_scale(market, "off", start=T0, n_hours=240)
    with pytest.raises(ValueError, match="1H UTC 整点"):
        b2f.regime_score(market.with_columns(pl.col("timestamp") + timedelta(minutes=30)))


def test_attach_aligns_per_symbol_and_market_columns_on_the_sample_keys() -> None:
    dense = T18.make_dense(n=5, hours=72)
    per, market = _per_symbol(dense, np.random.default_rng(7)), _market(days=3, start=dense.start)
    names = b2f.feature_names((b2f.PACK_P, b2f.PACK_M))
    assert names == (*b2f.PER_SYMBOL_COLUMNS, *b2f.MARKET_FEATURES) and len(names) == 8
    flat = np.flatnonzero(dense.valid)
    sym, hour = flat // dense.n_hours, flat % dense.n_hours
    got = b2f.attach(sym[::-1], hour[::-1], dense, per.sample(fraction=1.0, shuffle=True, seed=3), market, names)  # 样本行与面板行都打乱顺序
    for k, name in enumerate(b2f.PER_SYMBOL_COLUMNS):  # 逐币种列按 (合约, 小时) 取回自己的值
        assert np.array_equal(got[:, k], per[name].to_numpy()[::-1])
    assert np.array_equal(got[:, 3], market["stable_mcap_chg_30d"].to_numpy()[hour[::-1]])
    assert (got[:, 7] == 1.0).all()  # dvol_avail
    # 逐币种表里没有的 (合约, 小时)：NaN；市场级列照常有值
    missing = b2f.attach(np.array([0]), np.array([1]), dense, per.filter(pl.col("timestamp") != dense.start + timedelta(hours=1)), market, names)
    assert np.isnan(missing[0, :3]).all() and np.isfinite(missing[0, 3:]).all()
    empty = pl.DataFrame(schema={"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in b2f.PER_SYMBOL_COLUMNS}})
    assert np.isnan(b2f.attach(np.array([0]), np.array([1]), dense, empty, market, names)[0, :3]).all()
    assert b2f.attach(np.zeros(0, dtype=int), np.zeros(0, dtype=int), dense, per, market, names).shape == (0, 8)
    with pytest.raises(ValueError, match="没有这些列"):
        b2f.attach(np.array([0]), np.array([1]), dense, per, market, ("nope",))
    shifted = dataclasses.replace(dense, start=dense.start + timedelta(minutes=30))
    with pytest.raises(ValueError, match="没有落在稠密面板的小时轴上"):
        b2f.attach(np.array([0]), np.array([1]), shifted, per, market, names)
    # to_grid / to_hour_grid：整张稠密数组与 attach 逐位相同
    grid = b2f.to_grid(per, "prem_chg_24h", dense.symbols, dense.start, dense.n_hours)
    assert np.array_equal(grid[sym, hour][::-1], got[:, 1]) and np.isnan(grid[~dense.valid]).all()
    assert np.array_equal(b2f.to_hour_grid(market, "btc_dvol_chg_24h", dense.start, dense.n_hours)[hour][::-1], got[:, 5])
    with pytest.raises(ValueError, match="没有落在稠密面板的合约轴上"):  # 面板里有、稠密面板里没有的合约：拒绝，不悄悄丢行
        b2f.to_grid(per.with_columns(pl.lit("ZZZ/USDT:USDT").alias("symbol")), "prem_chg_24h", dense.symbols, dense.start, dense.n_hours)


def test_loading_refuses_a_file_that_reaches_the_sealed_start(tmp_path: Path) -> None:
    folder = tmp_path / "batch2"
    folder.mkdir()
    per = pl.DataFrame(
        {
            "symbol": ["AAA/USDT:USDT"] * 3,
            "timestamp": [datetime(2026, 5, 30, tzinfo=UTC), datetime(2026, 5, 31, 23, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC)],
            "prem_z_168h": [1.0, 2.0, 3.0], "prem_chg_24h": [0.0] * 3, "prem_range_rel_hl": [0.0] * 3,
        }
    )
    per.write_parquet(folder / b2f.PER_SYMBOL_FILE)
    with pytest.raises(ValueError, match="封存起点之后的数据"):
        b2f.load_per_symbol(folder, ("prem_z_168h",), symbols=["AAA/USDT:USDT"], start=datetime(2026, 5, 1, tzinfo=UTC), end=datetime(2026, 5, 31, 23, tzinfo=UTC))
    clean = per.head(2)
    clean.write_parquet(folder / b2f.PER_SYMBOL_FILE)
    got = b2f.load_per_symbol(folder, ("prem_z_168h",), symbols=["AAA/USDT:USDT"], start=datetime(2026, 5, 31, tzinfo=UTC))
    assert got["prem_z_168h"].to_list() == [2.0] and got.columns == ["symbol", "timestamp", "prem_z_168h"]
    keys = pl.DataFrame({"symbol": ["AAA/USDT:USDT"], "timestamp": [datetime(2026, 5, 30, tzinfo=UTC)]})
    assert b2f.load_per_symbol(folder, ("prem_z_168h",), keys=keys)["prem_z_168h"].to_list() == [1.0]
    assert b2f.load_per_symbol(folder, ("prem_z_168h",), symbols=["BBB/USDT:USDT"]).height == 0
    pl.concat([clean, clean]).write_parquet(folder / b2f.PER_SYMBOL_FILE)
    with pytest.raises(ValueError, match="有重复"):
        b2f.load_per_symbol(folder, ("prem_z_168h",))
    with pytest.raises(FileNotFoundError, match="先跑 scripts/build_p23_dev_panels.py"):
        b2f.load_market(folder)
    with pytest.raises(ValueError, match="没有这些列"):
        b2f.load_per_symbol(folder, ("hl_mean_24h_x",))
    _market(days=2).write_parquet(folder / b2f.MARKET_FILE)
    identity = b2f.panel_identity(folder)
    assert set(identity) == {b2f.PER_SYMBOL_FILE, b2f.MARKET_FILE} and all(set(item) == {"sha256", "size"} for item in identity.values())
    assert identity[b2f.MARKET_FILE] == b2f.file_identity(folder / b2f.MARKET_FILE)


def test_read_only_statistics_match_hand_values() -> None:
    x = np.array([1.0, 2.0, 2.0, 3.0, 5.0])
    y = np.array([1.0, 3.0, 2.0, 4.0, 5.0])
    assert b2f.average_ranks(x).tolist() == [1.0, 2.5, 2.5, 4.0, 5.0]
    # 并列取平均名次后的 Pearson：Σ dxdy = 9.5、Σ dx² = 9.5、Σ dy² = 10 → 9.5 / √95
    assert b2f.spearman(x, y) == pytest.approx(9.5 / np.sqrt(95.0), abs=1e-15)
    assert b2f.spearman(np.array([1.0, 1.0]), y[:2]) is None  # 名次无变异
    assert b2f.spearman(x, np.array([1.0, np.nan, 2.0, np.nan, 5.0])) is not None  # 3 个有限配对 = 缺省下限
    assert b2f.spearman(x, np.array([1.0, np.nan, 2.0, np.nan, np.nan])) is None  # 两边都有限的配对只有 2 个
    assert b2f.spearman(x, np.array([1.0, 2.0, 2.0, 3.0, 5.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="长度不一致"):
        b2f.spearman(x, y[:3])
    alternating = np.array([1.0, 0.0] * 20)  # 长期方差 0.00625（手算）：t = 0.5 / √(0.00625 / 40) = 40
    assert b2f.newey_west_t(alternating) == pytest.approx(40.0, abs=1e-9) and b2f.newey_west_t(alternating, lag=0) == pytest.approx(0.5 / np.sqrt(0.25 / 40), abs=1e-12)
    assert b2f.newey_west_t(np.ones(50)) is None and b2f.newey_west_t(np.array([1.0])) is None
    days = np.repeat(np.arange(3), 5)
    ic = b2f.daily_spearman(np.tile(x, 3), np.tile(y, 3), days, 3)
    assert np.allclose(ic, 9.5 / np.sqrt(95.0)) and np.isnan(b2f.daily_spearman(x[:4], y[:4], np.zeros(4, dtype=int), 1))[0]  # 不足 5 个成员
    assert np.isnan(b2f.daily_spearman(np.zeros(0), np.zeros(0), np.zeros(0, dtype=int), 1)).all()
    six = np.arange(1.0, 7.0)
    assert b2f.daily_spearman(six, six[::-1].copy(), np.zeros(6, dtype=int), 1)[0] == -1.0  # 6 个成员完全反序：−1
    holed_a, holed_b = six.copy(), six[::-1].copy()
    holed_a[0], holed_b[1] = np.nan, np.nan  # 各自缺一个（不同的行）：两边都有限的只剩 4 个 → NaN
    assert np.isnan(b2f.daily_spearman(holed_a, holed_b, np.zeros(6, dtype=int), 1)[0])


def test_pack_p_precheck_decides_admission_on_the_pooled_spearman_only() -> None:
    rng = np.random.default_rng(5)
    n, days = 20 * 60, 60
    rows_day, day_fold, day_era = np.repeat(np.arange(days), 20), np.arange(days) // 30, np.zeros(days, dtype=int)
    base, noise = rng.standard_normal((n, 3)), rng.standard_normal(n)
    correlated = 0.9 * base[:, 0] + 0.4 * noise  # 合并 ρ 很高
    report = b2f.pack_p_precheck(correlated, base, noise, rows_day, days, day_fold, day_era, names=("a", "b", "c"))
    assert not report["verdict"]["admitted"] and report["verdict"]["pack_p"] == list(b2f.PACK_P_IF_REJECTED)
    assert report["max_abs_rho_feature"] == "a" and report["max_abs_rho"] > 0.8 and report["verdict"]["threshold"] == 0.45
    clean = rng.standard_normal(n)
    report = b2f.pack_p_precheck(clean, base, noise, rows_day, days, day_fold, day_era, names=("a", "b", "c"))
    assert report["verdict"]["admitted"] and report["verdict"]["pack_p"] == list(b2f.PACK_P_IF_ADMITTED) and report["max_abs_rho"] < 0.45
    assert len(report["rank_ic"]["per_fold"]) == 2 and len(report["rank_ic"]["eras"]) == 3 and report["rank_ic"]["t_newey_west"] is not None
    assert report["n_rows"] == n and report["n_rows_feature_finite"] == n
    tied = np.ones(n)  # 没有变异的列：ρ 记 None，不参与 max
    report = b2f.pack_p_precheck(clean, np.column_stack([tied, base[:, 1:]]), noise, rows_day, days, day_fold, day_era, names=("a", "b", "c"))
    assert report["orthogonality"][0]["pooled_rho"] is None and report["max_abs_rho_feature"] in ("b", "c")
    everything_tied = b2f.pack_p_precheck(clean, np.column_stack([tied, tied]), noise, rows_day, days, day_fold, day_era, names=("a", "b"))
    assert everything_tied["max_abs_rho"] is None and not everything_tied["verdict"]["admitted"]
    assert b2f.PACK_P_ADMIT_RHO == 0.45 and [label for label, _, _ in b2f.ERAS] == ["2021-03 ~ 2022-11", "2022-12 ~ 2023-11", "2023-12 ~ 2026-05"]


def test_groups_parse_and_expand_in_the_registered_order() -> None:
    assert b2f.parse_groups(None) is None and b2f.parse_groups([b2f.PACK_P]) == (b2f.PACK_P,) and b2f.parse_groups([b2f.PACK_P, b2f.PACK_M]) == (b2f.PACK_P, b2f.PACK_M)
    for bad in ([], [b2f.PACK_M], [b2f.PACK_M, b2f.PACK_P], "pack_p", [b2f.PACK_P, b2f.PACK_P], {"pack_p": 1}, [1]):
        with pytest.raises(ValueError, match="window.batch2_feature_groups 只能是"):
            b2f.parse_groups(bad)
    assert b2f.feature_names(None) == () and b2f.feature_names((b2f.PACK_P,)) == b2f.PER_SYMBOL_COLUMNS
    assert b2f.feature_names((b2f.PACK_P, b2f.PACK_M)) == (*b2f.PER_SYMBOL_COLUMNS, *b2f.MARKET_FEATURES)
    assert set(b2f.GROUP_LABELS) == {b2f.PACK_P, b2f.PACK_M, b2f.PACK_B3} and b2f.default_panel_dir() == REPO_ROOT / "outputs" / b2f.PANEL_SUBDIR
    assert b2f.GROUP_LABELS[b2f.PACK_B3] == "Batch 3 跨市场核心 b3_core"  # 阶段二十九 Track 4A 追加的组（面板与拼接在 batch3_features.py）


def test_synthetic_batch2_is_deterministic_and_strictly_causal() -> None:
    dense = T18.make_dense(n=4, hours=24 * 30)
    first = b2f.synthetic_batch2(dense)
    assert all(a.equals(b) for a, b in zip(first, b2f.synthetic_batch2(dense), strict=True))
    per, market = first
    assert per.select(pl.struct("symbol", "timestamp").n_unique()).item() == per.height == int(dense.valid.sum())
    assert market.height == dense.n_hours and (market["dvol_avail"].to_numpy()[: 24 * 20] == 0.0).all()
    early, late = market.filter(pl.col("timestamp") < dense.start + timedelta(days=20)), market.filter(pl.col("timestamp") >= dense.start + timedelta(days=20))
    assert early["btc_iv_rv_spread"].is_nan().all() and late["btc_iv_rv_spread"].is_not_nan().all() and early["dvol_avail"].is_not_null().all()
    assert per["prem_range_rel_hl"].is_not_null().sum() > 0 and per["prem_z_168h"].is_nan().sum() > 0 and per["prem_z_168h"].is_not_nan().sum() > 0
    later = dataclasses.replace(dense, high=np.where(np.arange(dense.n_hours) >= 240, dense.high * 1.5, dense.high))  # 改掉第 10 天之后的行情
    before, after = b2f.synthetic_batch2(dense)[0], b2f.synthetic_batch2(later)[0]
    edge = dense.start + timedelta(hours=239)
    assert before.filter(pl.col("timestamp") <= edge).equals(after.filter(pl.col("timestamp") <= edge))
    assert not before.filter(pl.col("timestamp") > edge).equals(after.filter(pl.col("timestamp") > edge))


# ======================================================================================
# 三、回测器：trading.regime_scale_mode（裁决 K5）
# ======================================================================================
def test_the_regime_switch_defaults_off_and_keeps_the_locked_field_positions() -> None:
    base = bt.TradingRules()
    assert (base.regime_scale_mode, base.regime_defillama_lag, base.phase23) == ("off", 1, False)
    assert bt.PHASE23_TRADING_KEYS == ("regime_scale_mode", "regime_defillama_lag") and bt.REGIME_CODE == {
        "defensive": "R0_DEF", "symmetric": "R0_SYM", "r1_b3_defensive": "R1_B3",
    }
    names = list(bt.TradingRules.__dataclass_fields__)
    assert names.index("regime_scale_mode") + 1 == names.index("regime_defillama_lag") and names.index("regime_defillama_lag") + 1 == names.index("execution_watch")
    assert names.index("execution_watch") + 1 == names.index("phase_budget")  # 阶段二十二-FIX 的位置锁不动
    for bad in ({"regime_scale_mode": "leverage"}, {"regime_defillama_lag": 3}, {"regime_defillama_lag": True}, {"regime_defillama_lag": 2}):
        with pytest.raises(ValueError, match="regime_"):
            bt.TradingRules(**bad)
    with pytest.raises(ValueError, match="只与阶段十交易映射 \\+ deadband_post_scale 同时使用"):
        bt.TradingRules(regime_scale_mode="defensive")  # 阶段九原映射上没有波动缩放这一步
    with pytest.raises(ValueError, match="只与阶段十交易映射 \\+ deadband_post_scale"):
        dataclasses.replace(T18.rules(), regime_scale_mode="defensive", deadband_post_scale=False)  # 阶段十映射但没开缩放后死区
    with pytest.raises(ValueError, match="不与 phase_budget"):
        dataclasses.replace(_regime_rules(), regime_scale_mode="symmetric", phase_budget=(0, 12))
    assert _regime_rules(regime_scale_mode="symmetric", regime_defillama_lag=2).phase23


def test_map_targets_multiplies_the_regime_factor_into_the_volatility_step() -> None:
    rules = dataclasses.replace(_regime_rules(), portfolio_vol_target_ann=None, net_exposure_cap=None)
    initial = {0: 0.10, 1: -0.10, 2: 0.05}
    off, info_off = bt.map_targets(initial, rules=rules, day_equity=[])
    legacy = bt.fit_gross({j: w * bt.vol_scale([], rules)[0] for j, w in bt.cap_net_exposure(initial, rules.net_exposure_cap).items()}, rules.max_gross_leverage)
    assert off == legacy and "regime_m" not in info_off
    scaled, info = bt.map_targets(initial, rules=rules, day_equity=[], regime=0.7)
    assert scaled == pytest.approx({0: 0.07, 1: -0.07, 2: 0.035}) and info["regime_m"] == 0.7
    assert bt.map_targets(initial, rules=rules, day_equity=[], regime=1.0)[0] == off  # 关闭分支与「系数恰为 1」逐位相同
    # 放大（symmetric 的上限 1.25）：先截到 ±max_single_weight，再把净敞口上限重跑一次
    wide = dataclasses.replace(rules, max_single_weight=0.12, net_exposure_cap=0.05)
    start = {0: 0.11, 1: -0.09, 2: 0.04}
    capped = bt.cap_net_exposure(start, 0.05)  # K5 的顺序：先过净敞口上限（净 0.06 > 0.05 → 多头侧压到 0.05）
    amplified = bt.map_targets(start, rules=wide, day_equity=[], regime=1.25)[0]
    clipped = {0: min(capped[0] * 1.25, 0.12), 1: max(capped[1] * 1.25, -0.12), 2: capped[2] * 1.25}  # 再 × 1.25 并截到 ±max_single_weight
    assert amplified == bt.fit_gross(bt.cap_net_exposure(clipped, 0.05), wide.max_gross_leverage)  # 净敞口上限重跑一次，再过总名义上限
    assert abs(amplified[0]) <= 0.12 + 1e-15 and amplified[2] < clipped[2] and abs(amplified[0] - abs(amplified[1]) + amplified[2]) <= 0.05 + 1e-15  # 净敞口被压回上限
    assert capped[0] < start[0] and capped[2] < start[2] and capped[1] == start[1]  # 净敞口上限先于放大生效：只压多头侧
    assert bt.map_targets(start, rules=wide, day_equity=[], regime=1.0)[0] == bt.fit_gross(capped, wide.max_gross_leverage)  # 系数 1.0：只过原来的净敞口上限，不截断、不重跑
    stages: dict[int, tuple[bool, bool, bool]] = {}
    bt.map_targets({0: 0.11, 1: -0.09, 2: 0.04}, rules=wide, day_equity=[], regime=1.25, stages=stages)
    # 逐合约追踪（被净敞口上限改写 / 被组合波动缩放改写 / 被总杠杆上限改写）：多头侧的两个合约被第一道净敞口上限压过，空头没有；三个都被缩放；总杠杆上限没触发
    assert stages == {0: (True, True, False), 1: (False, True, False), 2: (True, True, False)}


def _unit_series(dense: Any, mode: str) -> b2f.RegimeScale:
    return b2f.RegimeScale(mode=mode, defillama_lag=1, start=dense.start, multipliers=np.ones(dense.n_hours), scores=np.full(dense.n_hours, np.nan), n_active=np.full(dense.n_hours, -1))


def test_a_unit_regime_series_reproduces_the_off_ledger_bit_for_bit() -> None:
    dense = T22X.panel(hours=24 * 40, n=6)
    predictions = T22X.preds({day * 24: T22X.SCORES for day in range(1, 39)})
    off = T22X.run(dense, predictions, _regime_rules())
    for mode in ("defensive", "symmetric"):
        same = T22X.run(dense, predictions, _regime_rules(regime_scale_mode=mode), regime_scale=_unit_series(dense, mode))
        assert off.ledger.equals(same.ledger) and off.fills.equals(same.fills)
    on = _regime_rules(regime_scale_mode="defensive")
    with pytest.raises(ValueError, match="打开时必须给出 Regime 缩放序列"):
        T22X.run(dense, predictions, on)
    with pytest.raises(ValueError, match="只在 trading.regime_scale_mode 打开时传入"):
        T22X.run(dense, predictions, _regime_rules(), regime_scale=_unit_series(dense, "defensive"))
    unit = _unit_series(dense, "defensive")
    for broken in (
        dataclasses.replace(unit, mode="symmetric"), dataclasses.replace(unit, defillama_lag=2), dataclasses.replace(unit, start=dense.start + timedelta(hours=1)),
        dataclasses.replace(unit, multipliers=np.ones(dense.n_hours - 1)),
    ):
        with pytest.raises(ValueError, match="与规则 / 稠密面板不一致"):
            T22X.run(dense, predictions, on, regime_scale=broken)


def test_backtest_with_a_real_regime_series_is_prefix_invariant_under_future_perturbation() -> None:
    """回测层面的未来扰动：Regime 序列由市场级表生成，切断日之后的指标值换掉 → 回放到切断日为止的账本逐位不变；系数变化确实进账本。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(b2f, "REGIME_MIN_DAYS", 30)
        dense = T22X.panel(hours=24 * 200, n=6)
        start, cut_day, edge = dense.start, 150, 150 * 24
        market = _market(days=200, start=start)
        future = _replace_where(market, pl.col("timestamp") >= start + timedelta(days=cut_day), INDICATORS, 3)
        scale = b2f.regime_scale(market, "defensive", start=start, n_hours=dense.n_hours)
        moved = b2f.regime_scale(future, "defensive", start=start, n_hours=dense.n_hours)
        assert np.array_equal(scale.multipliers[:edge], moved.multipliers[:edge]) and not np.array_equal(scale.multipliers[edge:], moved.multipliers[edge:])
        assert scale.multipliers[edge:].min() < 0.75 and (scale.n_active[edge:] == 4).all()
        predictions = T22X.preds({day * 24: T22X.SCORES for day in range(40, 199)})
        rules, end, pools = _regime_rules(regime_scale_mode="defensive"), start + timedelta(hours=edge - 1), T18.make_pools(dense, start + timedelta(hours=edge - 1))
        left = bt.run_backtest(dense, pools, predictions, rules, T22X.COST, start=start, end=end, regime_scale=scale)
        right = bt.run_backtest(dense, pools, predictions, rules, T22X.COST, start=start, end=end, regime_scale=moved)
        assert left.ledger.equals(right.ledger) and left.fills.equals(right.fills)
        shrunk = bt.run_backtest(dense, pools, predictions, rules, T22X.COST, start=start, end=end, regime_scale=dataclasses.replace(scale, multipliers=scale.multipliers * 0.5))
        flat = bt.run_backtest(dense, pools, predictions, rules, T22X.COST, start=start, end=end, regime_scale=_unit_series(dense, "defensive"))
        assert not shrunk.ledger.equals(left.ledger) and not left.ledger.equals(flat.ledger)
        replayed = bt.replay(
            dense, pools, predictions, rules, {"0.0800%": T22X.COST}, base_tag="0.0800%", start=start, end=end, btc_ret={}, phases=(0,), regime_scale=scale
        )
        assert replayed["regime"]["code"] == "R0_DEF" and replayed["regime"]["n_hours"] == edge and replayed["regime"]["share_at_high"] >= 0.0


def test_cells_rules_dict_hides_the_regime_keys_while_the_switch_is_off() -> None:
    assert "regime_scale_mode" not in ce._rules_dict(T18.rules()) and "regime_scale_mode" not in ce._rules_dict(_regime_rules())
    assert ce._rules_dict(_regime_rules(regime_scale_mode="symmetric"))["regime_scale_mode"] == "symmetric"


# ======================================================================================
# 四、流水线接线
# ======================================================================================
def test_the_nine_training_configs_parse_with_the_registered_switches() -> None:
    for run, (groups, width) in LGBM_RUNS.items():
        params = ai.load_params(_config(run), run_id=run)
        rules = params.rules
        assert params.batch2_groups == groups and params.n_table_features == width and params.batch2_names == b2f.feature_names(groups)
        assert (rules.deadband_post_scale, rules.order_risk_review, rules.order_review_conservative, rules.execution_watch) == (True, True, True, True)
        assert params.train_schedule.boundary_version == "strict_v2" and params.fold_cache and params.training_curves and params.model_kind == "lgbm"
        assert params.sealed_from == DEV_SEALED_FROM and rules.regime_scale_mode == "off" and params.phase23 == (groups is not None)
        assert (rules.entry_thresh, rules.exit_thresh, rules.rebalance_deadband) == (0.002, 0.0004, 0.03) and rules.weak_entry_filter_quantile == 0.0
    assert ai.load_params(_config("p23_lgbm_pm")).table_feature_names == (*TABLE_FEATURES, *b2f.feature_names((b2f.PACK_P, b2f.PACK_M)))
    for index, name in enumerate(MLP_RUNS):
        params = ai.load_params(_config(name), run_id=name)
        assert params.model_kind == "mlp_multitask" and params.short_slope_fixed and params.cost_aware.enabled and params.rules.execution_watch
        assert params.trade_phases is not None and params.trade_phases.select_by_trade and params.train_schedule.boundary_version == "strict_v2"
        assert (params.cost_aware.lambda_fee, params.cost_aware.lambda_gross) == (0.30, 0.03) and params.fold_cache and params.training_curves
        assert params.batch2_groups == (None, ("pack_p",), ("pack_p", "pack_m"))[index // 2] and params.run_name == name


def test_declared_batch2_groups_change_the_snapshot_fingerprint_and_reuse_signature_only_when_on(tmp_path: Path) -> None:
    plain = _config("p23_lgbm_base_v2")  # 把这个键整个拿掉 = 阶段二十二及以前的配置
    plain["window"].pop("batch2_feature_groups")
    declared_null = _config("p23_lgbm_base_v2")  # 登记矩阵：基线显式写 null
    params = ai.smoke_params(ai.load_params(plain))
    assert ai.snapshot(plain, params) == ai.snapshot(declared_null, params).replace("    batch2_feature_groups: null\n", "")  # 显式 null 只多一行登记
    assert "batch2_feature_groups" not in ai.snapshot(plain, params) and "batch2_panel_dir" not in ai.snapshot(plain, params)
    world = ai.build_world(params, smoke=True)
    assert world.table.tab.shape == (world.table.n, 28) and world.batch2 is None and world.regime is None and world.regime_panel is None
    base, signature = ai.world_fingerprint(world, params, ()), ai._reuse_signature(params)
    assert not any(key.startswith(("batch2", "regime")) for key in signature)
    labels = {}
    for run, (groups, width) in LGBM_RUNS.items():
        if groups is None:
            continue
        cfg = _config(run)
        on = ai.smoke_params(ai.load_params(cfg, run_id=run))
        snapshot = ai.snapshot(cfg, on)
        assert "batch2_feature_groups:\n    - pack_p" in snapshot and "batch2_feature_groups: null" not in snapshot  # config 与 resolved 两处都列出特征组
        assert "batch2_panel_dir: outputs/p23_dev_batch2_panel" in snapshot
        world_on = ai.build_world(on, smoke=True)
        assert world_on.table.tab.shape == (world_on.table.n, width) and world_on.batch2 == {"source": "synthetic", "identity": None}
        labels[run] = ai.world_fingerprint(world_on, on, ())
        signed = ai._reuse_signature(on, smoke=True)
        assert signed["batch2_feature_groups"] == list(groups) and signed["batch2_feature_names"] == list(b2f.feature_names(groups))
        assert signed["batch2_panel"] is None  # 冒烟只用合成面板：不读本地面板的一个字节，身份记 None
        assert np.isnan(world_on.table.tab[:, 28:]).sum() < world_on.table.n * width  # 追加列真有数
    assert len(set(labels.values())) == 2 and all(label != base for label in labels.values())
    # 正式运行的复用签名按面板目录现读两份 Parquet 的身份（这里用临时目录里的两个小文件代替）
    folder = tmp_path / "panel"
    folder.mkdir()
    (folder / b2f.PER_SYMBOL_FILE).write_bytes(b"x" * 11)
    (folder / b2f.MARKET_FILE).write_bytes(b"y" * 7)
    pointed = dataclasses.replace(ai.load_params(_config("p23_lgbm_p"), run_id="p"), batch2_panel_dir=folder)
    assert ai._reuse_signature(pointed)["batch2_panel"] == {
        b2f.PER_SYMBOL_FILE: {"sha256": hashlib.sha256(b"x" * 11).hexdigest(), "size": 11},
        b2f.MARKET_FILE: {"sha256": hashlib.sha256(b"y" * 7).hexdigest(), "size": 7},
    }
    regime_cfg = _config("p23_lgbm_base_v2")
    regime_cfg["trading"]["regime_scale_mode"] = "defensive"
    regime = ai.smoke_params(ai.load_params(regime_cfg, run_id="smoke_regime"))
    assert "regime_scale_mode" not in ai.snapshot(plain, params) and "regime_scale_mode: defensive" in ai.snapshot(regime_cfg, regime)
    regime_world = ai.build_world(regime, smoke=True)
    assert regime_world.regime is not None and regime_world.regime.mode == "defensive" and regime_world.regime_panel == {"source": "synthetic", "identity": None}
    assert ai.world_fingerprint(regime_world, regime, ()) != base  # 折缓存指纹：rules 段多了两个键
    assert ai._reuse_signature(regime, smoke=True) == signature  # Regime 只在回放里生效：复用签名逐位不变（同一份预测可以在它开 / 关的评估里复用）
    assert ai._reuse_signature(regime) == ai._reuse_signature(params) and not any(key.startswith("regime") for key in ai._flatten(signature))


def test_reusing_predictions_checks_the_panel_the_source_actually_read(tmp_path: Path) -> None:
    """复用闸核对的是源运行汇总里登记的面板身份（它训练时实际读的那一份），不是两次现读的互相比较。"""
    params = ai.smoke_params(ai.load_params(_config("p23_lgbm_pm"), run_id="smoke"))
    world = ai.build_world(params, smoke=True)
    identity = {b2f.PER_SYMBOL_FILE: {"sha256": "a" * 64, "size": 3}, b2f.MARKET_FILE: {"sha256": "b" * 64, "size": 4}}
    real = dataclasses.replace(world, batch2={"source": "x", "identity": identity})  # 冒烟世界换成一个读过面板的世界
    source = tmp_path / "src"
    source.mkdir()

    def write_summary(panel: dict[str, Any] | None) -> Path:
        (source / "summary.json").write_text(json.dumps({"smoke": True, "batch2": {} if panel is None else {"panel": panel}}), encoding="utf-8")
        return source

    with pytest.raises(ValueError, match="集成分组与当前配置"):  # 身份一致：面板核对放行，往下走到集成分组核对才被拦（源目录里没有预测文件）
        ai.load_reused_groups(real, params, write_summary({"source": "x", "identity": identity}), smoke=True)
    with pytest.raises(ValueError, match="不是同一份"):  # 面板重新导出过：源预测依赖的特征文件已不是它训练时读的那一份
        ai.load_reused_groups(real, params, write_summary({"identity": {**identity, b2f.MARKET_FILE: {"sha256": "c" * 64, "size": 4}}}), smoke=True)
    with pytest.raises(ValueError, match="集成分组与当前配置"):  # 源运行没读过面板（阶段二十二及以前的运行）：没有可比的对象
        ai.load_reused_groups(real, params, write_summary(None), smoke=True)
    with pytest.raises(ValueError, match="集成分组与当前配置"):  # 当前运行没读面板（融合场没有声明特征组）：同样不拦
        ai.load_reused_groups(world, params, write_summary({"identity": identity}), smoke=True)


def test_illegal_combinations_of_the_phase23_switches_are_refused() -> None:
    cfg = _config("p23_lgbm_base_v2")
    cfg["data"]["batch2_panel_dir"] = "outputs/p23_dev_batch2_panel"
    with pytest.raises(ValueError, match="data.batch2_panel_dir 只在声明了 window.batch2_feature_groups 时有意义"):
        ai.load_params(cfg)
    tcn = yaml.safe_load((AI_DIR / "p9_ai_n1_tcn30k.yaml").read_text(encoding="utf-8"))  # 纯序列模型不读表格特征
    tcn["window"]["batch2_feature_groups"] = ["pack_p"]
    with pytest.raises(ValueError, match="只配读表格特征的模型"):
        ai.load_params(tcn)
    cfg = _config("p23_lgbm_base_v2")
    cfg["trading"]["regime_defillama_lag"] = 2
    with pytest.raises(ValueError, match="只与 regime_scale_mode 同时使用"):
        ai.load_params(cfg)
    cfg["window"]["batch2_feature_groups"] = ["pack_m"]  # 只能是 null / [pack_p] / [pack_p, pack_m]
    with pytest.raises(ValueError, match="window.batch2_feature_groups 只能是"):
        ai.load_params(cfg)
    cfg = _config("p22_r1_six")  # 训练内的可导账本不传 Regime 序列：成本感知交易项打开时声明 Regime 即报错（复用预测的评估不受此限）
    cfg["trading"]["regime_scale_mode"] = "symmetric"
    with pytest.raises(ValueError, match="不与成本感知交易项"):
        ai.run_indep_ai(cfg, smoke=True, save=False, write_report=False)
    assert ai.load_params(cfg).rules.regime_scale_mode == "symmetric"  # 解析本身不拦：零重训格 / 复用预测的评估合法
    cfg["trading"]["deadband_post_scale"] = False
    with pytest.raises(ValueError, match="regime_scale_mode"):
        ai.load_params(cfg)


def test_old_configs_keep_their_landed_snapshots_byte_for_byte() -> None:
    for run in ("p13a_base", "p22_r1_six", "p18_or_c0_seq", "p16_c2_net", "p21_g03_f03_db06"):
        cfg = yaml.safe_load((AI_DIR / f"{run}.yaml").read_text(encoding="utf-8"))
        landed = normalize_text((REPO_ROOT / "reports" / "indep_ai" / run / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert normalize_text(ai.snapshot(cfg, ai.load_params(cfg, run_id=run))) == landed, run


def test_config_line_mentions_the_batch2_and_regime_switches_only_when_on() -> None:
    plain = ai.load_params(_config("p23_lgbm_base_v2"))
    assert "Batch 2" not in plain.config_line() and "Regime" not in plain.config_line()
    assert "+8 维 Batch 2 正交特征（溢价衍生 Pack P 3 / 市场级正交 Pack M 5）" in ai.load_params(_config("p23_lgbm_pm")).config_line()
    assert "+3 维 Batch 2 正交特征（溢价衍生 Pack P 3）" in ai.load_params(_config("p23_lgbm_p")).config_line()
    cfg = _config("p23_lgbm_base_v2")
    cfg["trading"].update(regime_scale_mode="symmetric")
    line = ai.load_params(cfg).config_line()
    assert "因果 Regime 缩放（R0_SYM" in line and "T−1" in line and bt.REGIME_RULE in line


@pytest.mark.slow
def test_smoke_runs_carry_the_phase23_registrations_end_to_end(tmp_path: Path) -> None:
    out, reports = tmp_path / "out", tmp_path / "reports"

    def write(run: str, *, name: str | None = None, subdir: str = "", regime: str | None = None) -> Path:
        """把一份登记配置改到临时目录（冒烟只写 outputs/ 下的临时目录与临时 reports/）。"""
        cfg = _config(run)
        cfg["run"].update(output_dir=str(out / subdir), reports_dir=str(reports))
        if name:
            cfg["run"]["name"] = name
        if regime:
            cfg["trading"]["regime_scale_mode"] = regime
        path = tmp_path / f"{name or run}.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    from scripts.run_phase9_indep_ai import main as ai_cli

    assert ai_cli(["--config", str(write("p23_lgbm_pm", subdir="a")), "--smoke-test", "--no-reports"]) == 0
    summary = json.loads((out / "a" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == ai.STAGE_P23 and summary["model"]["n_features"] == 36
    assert summary["batch2"] == {
        "groups": ["pack_p", "pack_m"], "names": list(b2f.feature_names((b2f.PACK_P, b2f.PACK_M))), "n_base": 28, "panel": {"source": "synthetic", "identity": None},
    }
    assert "regime" not in summary and all("regime" not in run for run in summary["runs"].values())
    # Step 2 的机制：同一份预测在 Regime 打开的评估里复用——Regime 是 trading 键，不在复用签名里；源汇总登记的面板身份核对通过
    assert ai_cli([
        "--config", str(write("p23_lgbm_pm", subdir="b", regime="defensive")), "--smoke-test", "--no-reports", "--reuse-preds", str(out / "a" / "smoke_lgbm"),
    ]) == 0
    reused = json.loads((out / "b" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert Path(reused["reused_predictions_from"]["dir"]).name == "smoke_lgbm" and "reused_predictions_from" not in summary
    assert reused["regime"]["code"] == "R0_DEF" and reused["batch2"] == summary["batch2"]
    keys = ["fold", "timestamp", "symbol"]  # 落盘行序跟着各自的币池成员顺序：按键排序后比较，同一份预测逐位相同
    assert pl.read_parquet(out / "a" / "smoke_lgbm" / "predictions_g1.parquet").sort(keys).equals(
        pl.read_parquet(out / "b" / "smoke_lgbm" / "predictions_g1.parquet").sort(keys)
    )
    assert ai_cli(["--config", str(write("p23_lgbm_pm", name="smoke_p23_regime", regime="symmetric")), "--smoke-test", "--no-reports"]) == 0
    summary = json.loads((out / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert summary["regime"]["code"] == "R0_SYM" and summary["regime"]["defillama_lag"] == 1
    assert all(run["regime"]["n_hours"] > 0 and run["regime"]["share_neutral"] < 1.0 for run in summary["runs"].values())
    assert ai_cli(["--config", str(write("p23_lgbm_base_v2")), "--smoke-test", "--no-reports"]) == 0
    assert ai_cli(["--config", str(write("p23_mlp_base_v2")), "--smoke-test", "--no-reports"]) == 0
    blend = write("p23_lgbm_base_v2", name="smoke_p23_blend", subdir="blend")
    assert ai_cli(["--config", str(blend), "--smoke-test", "--no-reports", "--blend-preds", f"{out / 'smoke_lgbm'},{out / 'smoke_mlp_multitask'}"]) == 0
    summary = json.loads((out / "blend" / "smoke_lgbm" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == ai.STAGE_P23 and summary["blend"]["mode"] == bld.BLEND_MODE and [source["side"] for source in summary["blend"]["sources"]] == ["A", "B"]
    assert summary["model"]["label"].startswith("异构预测级融合") and (out / "blend" / "smoke_lgbm" / "predictions_g1.parquet").exists()
    # 登记第 3.4 节「附双源路径与 SHA-256 校验」：两个源各自读到的组级预测文件的摘要随本场汇总登记，且等于源目录里那三个文件的 SHA-256
    for source, folder in zip(summary["blend"]["sources"], (out / "smoke_lgbm", out / "smoke_mlp_multitask"), strict=True):
        assert sorted(source["prediction_sha256"]) == ["g1", "g2", "g3"]
        assert source["prediction_sha256"] == {group: ai.sha256_file(folder / f"predictions_{group}.parquet") for group in ("g1", "g2", "g3")}
    assert "异构预测级融合（零重训）" in (out / "blend" / "smoke_lgbm" / "summary.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="恰好给出两个源目录"):
        ai_cli(["--config", str(blend), "--smoke-test", "--no-save", "--no-reports", "--blend-preds", str(out / "smoke_lgbm")])
    # K8：Track 2 的叠加格（D 连续 / 1,000 U 受限 / Regime 叠加）经组级复用闸读融合运行自己的组级预测。融合汇总的成员登记是「两个源的成员
    # 各带源运行名」（共 2 × 组内种子数个），闸按 blend.sources 的两个源 × 组内种子逐键核对——2026-12-25 正式运行的第一轮 Track 2 就是在这里
    # 被按单源运行（3 个成员）的口径拒绝的（零格落盘）。
    blend_dir = out / "blend" / "smoke_lgbm"
    blend_params = ai.smoke_params(ai.load_params(yaml.safe_load(blend.read_text(encoding="utf-8"))))
    world = ai.build_world(blend_params, smoke=True)
    members, info = ai.load_reused_groups(world, blend_params, blend_dir, smoke=True)
    sides = [source["run_id"] for source in summary["blend"]["sources"]]
    assert [list(block["member_folds"]) for block in members.values()] == [
        [f"{seed}（{run_id}）" for run_id in sides for seed in group] for group in blend_params.ensemble_groups
    ] and list(members) == ["g1", "g2", "g3"] and info["run_id"] == summary["run_id"]
    assert all(len(block["member_info"]) == 6 and [item["seed"] for item in block["member_info"]] == [*group, *group]
               for block, group in zip(members.values(), blend_params.ensemble_groups, strict=True))

    def broken(name: str, edit: Any) -> Path:
        """融合目录的一份副本：预测文件原样，汇总按 ``edit`` 改坏。"""
        folder = out / "broken" / name
        folder.mkdir(parents=True)
        for path in blend_dir.glob("predictions_*.parquet"):
            shutil.copy(path, folder / path.name)
        text = json.loads((blend_dir / "summary.json").read_text(encoding="utf-8"))
        edit(text)
        (folder / "summary.json").write_text(json.dumps(text, ensure_ascii=False), encoding="utf-8")
        return folder

    registry = lambda text, group="g2": text["runs"][group]["training"]["members"]  # noqa: E731
    one_short = broken("one_short", lambda text: registry(text).pop(f"{blend_params.ensemble_groups[1][0]}（{sides[1]}）"))
    with pytest.raises(ValueError, match="predictions_g2.parquet 未通过完整性校验：源汇总里没有完整的集成员折训练诊断（融合运行应为两个源的成员各带源运行名）"):
        ai.load_reused_groups(world, blend_params, one_short, smoke=True)  # 少一个成员：整道闸拒绝，不做部分复用
    wrong_side = broken("wrong_side", lambda text: registry(text).update({f"{blend_params.ensemble_groups[1][0]}（{sides[1]}）": registry(text).pop(f"{blend_params.ensemble_groups[1][0]}（{sides[0]}）")}))
    with pytest.raises(ValueError, match="两个源的成员各带源运行名"):
        ai.load_reused_groups(world, blend_params, wrong_side, smoke=True)  # 成员的源运行名与 blend.sources 登记的对不上
    single_source_look = broken("single_source_look", lambda text: text.pop("blend"))
    with pytest.raises(ValueError, match=r"源汇总里没有完整的集成员折训练诊断$"):  # 不带 blend 登记的运行仍按单源口径核对：6 个成员 ≠ 3 个
        ai.load_reused_groups(world, blend_params, single_source_look, smoke=True)
    # 闸的产物直接喂给叠加格（正式路径 P23Worlds.groups → divergence.load_groups → 这道闸；冒烟经伪造预测的注入口交进去）：能落盘、来源与 SHA-256 登记正确
    cell = next(item for item in ce.p23_all_cells(P23_MATRIX, blend_runs=("p23_blend_base_v2_r1",)) if item.id == "p23_d_blend_base_v2_r1")
    worlds = ce.P23Worlds(REPO_ROOT, smoke=True, out_root=tmp_path / "cells_from_blend")
    _, _, label = worlds.source_label(cell, P23_MATRIX)
    worlds.fabricated[label] = members
    worlds.sha[label] = {group: ai.sha256_file(blend_dir / f"predictions_{group}.parquet") for group in members}
    ce.p23_land_cell(REPO_ROOT, P23_MATRIX, cell, worlds)
    landed = json.loads((tmp_path / "cells_from_blend" / ce.P23_RUNS_DIR / cell.id / "summary.json").read_text(encoding="utf-8"))
    assert landed["prediction_run"] == "p23_blend_base_v2_r1" and landed["track"] == "2" and landed["path"] == "D" and landed["constrained"] is False
    assert landed["n_rows"] == sum(int(np.asarray(block["rows"]).size) for block in members.values())
    assert landed["prediction_sha256"] == worlds.sha[label] and set(landed["cost"]["levels"]) == {"0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"}
    assert len(landed["groups"]["g1"]["levels"]["0.0800%"]["daily_dates"]) > 0 and set(landed["groups"]["g1"]["phases"]) == {str(hour) for hour in bt.PHASE_HOURS}


# ======================================================================================
# 五、异构预测级融合
# ======================================================================================
def test_blend_group_is_the_locked_cross_sectional_formula() -> None:
    hours = np.repeat([10, 20], [5, 5])
    a = np.array([0.010, 0.011, 0.012, 0.013, 0.014, 0.0, 0.0, 0.0, 0.0, 0.0])
    b = np.array([0.020, 0.021, 0.022, 0.023, 0.024, 0.1, 0.2, 0.3, 0.4, 0.5])
    rows, blended, stats = bld.blend_group(hours, a, b)
    assert rows.tolist() == [0, 1, 2, 3, 4] and (stats["n_skipped_flat"], stats["n_timestamps_kept"], stats["n_timestamps"]) == (1, 1, 2)  # 时点 20 的 A 截面退化：跳过
    mean_a, mean_b = 0.012, 0.022
    sigma_a, sigma_b = np.sqrt(np.sum((a[:5] - mean_a) ** 2) / 4), np.sqrt(np.sum((b[:5] - mean_b) ** 2) / 4)
    expected = 0.5 * (sigma_a + sigma_b) * (0.5 * (a[:5] - mean_a) / sigma_a + 0.5 * (b[:5] - mean_b) / sigma_b)
    assert np.allclose(blended, expected, rtol=0, atol=1e-15) and abs(blended[0] - (-expected[4])) < 1e-15
    assert stats["n_rows_in"] == 10 and stats["n_rows_out"] == 5 and stats["mean_abs_sigma_gap"] == pytest.approx(abs(sigma_a - sigma_b) / (0.5 * (sigma_a + sigma_b)))
    few = bld.blend_group(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]), np.array([0.3, 0.2, 0.1]))
    assert few[0].size == 0 and few[2]["n_skipped_few_members"] == 1 and few[2]["n_rows_out"] == 0
    assert (bld.BLEND_WEIGHT_A, bt.CS_ZSCORE_MIN_MEMBERS, bt.CS_ZSCORE_STD_FLOOR) == (0.5, 4, 1e-8)
    with pytest.raises(ValueError, match="没有按决策时点升序"):
        bld.blend_group(np.array([2, 1]), np.array([0.1, 0.2]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="长度不一致"):
        bld.blend_group(np.array([1]), np.array([0.1]), np.array([0.1, 0.2]))


def test_blend_members_refuses_misaligned_sources() -> None:
    left = {"rows": np.array([2, 3, 4, 5]), "pred": np.array([0.1, 0.2, 0.3, 0.4]), "fold_ids": np.array([0, 0, 0, 0]), "member_folds": {"42": [{"fold": 0}]}, "source": "A"}
    right = {**left, "pred": np.array([0.4, 0.3, 0.2, 0.1]), "member_folds": {"7": [{"fold": 0}]}, "source": "B"}
    blended = bld.blend_members(left, right, np.array([0, 0, 10, 10, 10, 10]), left_label="p23_lgbm_base_v2", right_label="p23_mlp_base_v2")
    assert blended["rows"].tolist() == [2, 3, 4, 5] and list(blended["member_folds"]) == ["42（p23_lgbm_base_v2）", "7（p23_mlp_base_v2）"]
    assert np.allclose(blended["pred"], 0.0, atol=1e-12) and blended["blend"]["left"] == "p23_lgbm_base_v2" and blended["blend"]["right_source"] == "B"
    assert blended["training"] == [] and blended["fold_ids"].tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="样本行不一致"):
        bld.blend_members(left, {**right, "rows": np.array([2, 3, 4, 6])}, np.arange(8), left_label="a", right_label="b")
    with pytest.raises(ValueError, match="折号不一致"):
        bld.blend_members(left, {**right, "fold_ids": np.array([0, 0, 0, 1])}, np.arange(8), left_label="a", right_label="b")


def test_check_blend_config_ignores_model_and_batch2_but_not_the_sample_rows(tmp_path: Path) -> None:
    def source(cfg: dict[str, Any], name: str) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": cfg, "resolved": {}}, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return folder

    mine = ai.load_params(_config("p23_lgbm_base_v2"), run_id="p23_blend_base_v2_r1")
    ai.check_blend_config(mine, source(_config("p23_lgbm_base_v2"), "lgbm"), smoke=True)  # 同族
    ai.check_blend_config(mine, source(_config("p23_mlp_pm"), "mlp"), smoke=True)  # 异构：模型与 Batch 2 特征组都不同，照常放行
    regime = _config("p23_lgbm_base_v2")  # Regime 是 trading 键，不在复用签名里
    regime["trading"]["regime_scale_mode"] = "defensive"
    ai.check_blend_config(mine, source(regime, "regime"), smoke=True)
    assert ai.BLEND_IGNORED_PREFIXES == ("model.", "batch2", "batch3", "multiscale")  # 阶段二十九 Track 4A 追加了 Batch 3 面板键  # 阶段二十八 Track 2 追加了跨尺度特征键
    for section, key, value in (("folds", "purge_hours", 48), ("universe", "top_n", 30), ("data", "end", "2026-05-30 23:00:00")):
        shifted = _config("p23_lgbm_base_v2")
        shifted[section][key] = value
        with pytest.raises(ValueError, match="--blend-preds 拒绝"):
            ai.check_blend_config(mine, source(shifted, f"shifted_{key}"), smoke=True)  # 样本行怎么来的变了：拒绝


# ======================================================================================
# 六、纯开发窗 T3_ASVOL 参照的登记
# ======================================================================================
@pytest.mark.skipif(not (REPO_ROOT / "outputs" / c9.P23_RULE_RUN / "daily_nav.csv").exists(), reason="本机没有 p23_ref_t3_dev 的本地逐日净值")
def test_the_registered_dev_window_rule_reference_resolves_and_the_cross_window_one_stays_sealed(production_rule_sources: Any) -> None:
    data, evidence = c9.rule_reference(REPO_ROOT, run_id=c9.P23_RULE_RUN)
    assert evidence["status"] == "ok" and data is not None and evidence["source"] == f"{c9.DETAILS_DIR}/{c9.P23_RULE_RUN}/daily_nav.csv"
    dates, source = data["daily"]["dates"], c9.rule_source_verdict(REPO_ROOT, c9.P23_RULE_RUN)
    assert len(dates) == 913 and str(dates[0]) == "2023-12-01" and str(dates[-1]) == "2026-05-31"
    assert source["status"] == "within_dev_window"
    assert source["reads"] == {**dict.fromkeys(c9.RULE_SOURCE_FILES, "bytes"), "config_snapshot.yaml": "parsed"}  # 快照解析了内容；汇总与净值只读了字节算摘要
    assert str(data["window"]["oos_end"])[:10] == "2026-05-31" and data["vol_source"] == "account"
    assert c9.rule_reference(REPO_ROOT)[1]["status"] == "sealed" and c9.rule_source_verdict(REPO_ROOT, "p9_ctrl_t3_acct_svol")["status"] == "sealed"
    with pytest.raises(c9.SealedSourceError):
        c9.load_rule_run(dataclasses.replace(c9.RULE_RUNS[0], run_id="p9_ctrl_t3_acct_svol"), REPO_ROOT)


def test_the_registry_literal_holds_exactly_the_three_files_of_the_dev_window_run() -> None:
    source = Path(c9.__file__).read_text(encoding="utf-8")
    registry = next(
        node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "RULE_DEV_SOURCES"
    )
    files = ast.literal_eval(registry.value)
    assert list(files) == [c9.P23_RULE_RUN] and set(files[c9.P23_RULE_RUN]) == set(c9.RULE_SOURCE_FILES)
    assert all(set(entry) == {"sha256", "size"} and len(entry["sha256"]) == 64 for entry in files[c9.P23_RULE_RUN].values())
    assert c9._PRODUCTION_RULE_DEV_SOURCES is not None and set(c9._PRODUCTION_RULE_DEV_SOURCES) == {c9.P23_RULE_RUN}


def test_the_registered_identity_is_the_committed_bytes_not_a_working_copy() -> None:
    """登记册里两件入库文件的身份必须是「提交里的字节」的身份。2026-12-24 首次登记取的是工作区里带 CRLF 的副本（Windows 上写出的文件；git 按
    ``.gitattributes`` 的 ``* text=auto eol=lf`` 存成 LF），此后只要 git 重新检出这两个文件（2026-12-26 合并后第一次发生），身份核对就报
    ``blocked_source``、T3 相关性缺证——任何一个全新检出上都复现不了入库报告。"""
    registered = c9._PRODUCTION_RULE_DEV_SOURCES[c9.P23_RULE_RUN]
    files = c9.rule_source_files(REPO_ROOT, c9.P23_RULE_RUN)
    if shutil.which("git") is None or subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True).returncode != 0:
        pytest.skip("不在 git 检出里，无法对照提交里的字节")
    for name in ("config_snapshot.yaml", "summary.json"):
        relative = files[name].resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        blob = subprocess.run(["git", "-C", str(REPO_ROOT), "cat-file", "blob", f"HEAD:{relative}"], capture_output=True, check=True).stdout
        assert b"\r\n" not in blob, f"{name} 在提交里带着 CRLF"
        assert {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)} == registered[name], name
        if files[name].exists() and b"\r\n" not in files[name].read_bytes():  # 工作区副本是 LF 时必须与登记逐字节相同
            assert c9.file_identity(files[name]) == registered[name], name


# ======================================================================================
# 七、阶段二十三零重训格（Track 0 / Track 1 / Track 2）与 K4 / K6 / 衰减审计
# ======================================================================================
P23_MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase23_matrix.yaml").read_text(encoding="utf-8"))


def test_p23_cells_are_the_eleven_track0_cells_and_thirty_mlp_overlays_plus_five_per_blend() -> None:
    cells = ce.p23_all_cells(P23_MATRIX)
    ids = [cell.id for cell in cells]
    assert len(cells) == 41 and len(set(ids)) == 41
    assert sum(cell.track == "0" for cell in cells) == 11 and sum(cell.track == "1" for cell in cells) == 30
    assert [cell.id for cell in cells if cell.track == "0"] == [
        "p23_r0_base_g2", "p23_r0_def_g2", "p23_r0_sym_g2",
        "p23_r0_base_d_g3f3", "p23_r0_def_d_g3f3", "p23_r0_sym_d_g3f3",
        "p23_r0_base_r2", "p23_r0_def_r2", "p23_r0_sym_r2",
        "p23_r0_def_d_g3f3_t2", "p23_r0_sym_d_g3f3_t2",
    ]
    overlay = [cell.id for cell in cells if cell.track == "1"]
    for run in ("mlp_base_v2", "mlp_base_v2_r2", "mlp_p", "mlp_p_r2", "mlp_pm", "mlp_pm_r2"):
        assert overlay[overlay.index(f"p23_d_{run}"): overlay.index(f"p23_d_{run}") + 5] == [
            f"p23_d_{run}", f"p23_a_{run}_k1000_u5", f"p23_a_{run}_k1000_u10", f"p23_d_{run}_k1000_u5", f"p23_d_{run}_k1000_u10",
        ], run  # K8：MLP 家族 6 套预测各 1 格 D + 4 格受限；LGBM 不跑叠加格
    # R2 的叠加格读 R2 评估场（p23_mlp_*_r2）自己落盘的 predictions_<组>.parquet：--reuse-alt 的运行把读到的并行选轮检查点当作主预测落盘，
    # 自己的目录里没有 predictions_alt_<组>.parquet（阶段二十二已入库的 p22_r2_six 就是这样），登记的格没有一格读并行选轮文件
    assert not any(cell.alt for cell in cells) and all(
        ce.p23_prediction_source(REPO_ROOT, P23_MATRIX, cell) == (REPO_ROOT / ce.LOCAL_ROOT / cell.prediction_run, False) for cell in cells if cell.track == "1"
    )
    assert [cell.prediction_run for cell in cells if cell.track == "1"][::5] == ["p23_mlp_base_v2", "p23_mlp_base_v2_r2", "p23_mlp_p", "p23_mlp_p_r2", "p23_mlp_pm", "p23_mlp_pm_r2"]
    blends = ce.p23_all_cells(P23_MATRIX, blend_runs=("p23_blend_base_v2_r1", "p23_blend_base_v2_r2"))
    assert len(blends) == 41 + 10 and [cell.id for cell in blends if cell.track == "2"][:5] == [
        "p23_d_blend_base_v2_r1", "p23_a_blend_base_v2_r1_k1000_u5", "p23_a_blend_base_v2_r1_k1000_u10", "p23_d_blend_base_v2_r1_k1000_u5", "p23_d_blend_base_v2_r1_k1000_u10",
    ]
    # K7 的 regime_overlay（Track 0 放行后触发）：胜出融合 + 胜出模式的 A / D 两格连续数量，排在全部融合场的 5 格之后
    landed = ("p23_blend_base_v2_r1", "p23_blend_base_v2_r2")
    overlaid = ce.p23_all_cells(P23_MATRIX, blend_runs=landed, regime_blend="p23_blend_base_v2_r2", regime_mode="defensive")
    assert len(overlaid) == 41 + 12 and [(cell.id, cell.path, cell.mode, cell.prediction_run, cell.constrained) for cell in overlaid[-2:]] == [
        ("p23_blend_best_regime_a", "A", "defensive", "p23_blend_base_v2_r2", False), ("p23_blend_best_regime_d", "D", "defensive", "p23_blend_base_v2_r2", False),
    ]
    for bad in ({"regime_mode": "defensive"}, {"regime_blend": "p23_blend_base_v2_r1"}, {"regime_blend": "p23_blend_b2_r1", "regime_mode": "defensive"},
                {"regime_blend": "p23_blend_base_v2_r1", "regime_mode": "symmetric_"}):
        with pytest.raises(ValueError, match="regime_overlay"):
            ce.p23_all_cells(P23_MATRIX, blend_runs=landed, **bad)
    with pytest.raises(KeyError):
        ce.p23_find_cell(P23_MATRIX, "p23_r0_def_g3f3_t3")
    with pytest.raises(ValueError, match="重复"):
        ce.p23_all_cells(P23_MATRIX, blend_runs=("p23_mlp_base_v2",))


def test_p23_rules_carry_the_anchor_tier_path_and_the_unified_p0_baseline() -> None:
    def rules(name: str) -> bt.TradingRules:
        return ce.p23_rules(REPO_ROOT, P23_MATRIX, ce.p23_find_cell(P23_MATRIX, name))

    g2 = rules("p23_r0_base_g2")
    assert (g2.entry_thresh, g2.exit_thresh, g2.rebalance_deadband) == (0.0020, 0.0004, 0.03) and g2.resize_fraction is None and g2.order_review_conservative
    assert (g2.deadband_post_scale, g2.order_risk_review, g2.order_review_conservative, g2.execution_watch) == (True, True, True, True)
    assert (g2.regime_scale_mode, g2.regime_defillama_lag) == ("off", 1) and g2.phase10 and not g2.phase23
    dg = rules("p23_r0_def_d_g3f3")
    assert (dg.entry_thresh, dg.exit_thresh, dg.rebalance_deadband) == (0.0030, 0.0006, 0.06)  # K2：db06_p21
    assert dg.resize_fraction == 0.5 and dg.regime_scale_mode == "defensive" and dg.regime_defillama_lag == 1 and dg.phase23
    t2 = rules("p23_r0_sym_d_g3f3_t2")
    assert t2.resize_fraction == 0.5 and t2.regime_scale_mode == "symmetric" and t2.regime_defillama_lag == 2
    assert rules("p23_r0_base_r2").resize_fraction is None and rules("p23_r0_base_r2").entry_thresh == 0.0020  # 锚点路径登记为 A
    overlay = rules("p23_d_mlp_p")
    assert overlay.resize_fraction == 0.5 and overlay.entry_thresh == 0.0020 and overlay.regime_scale_mode == "off" and overlay.execution_watch
    constrained = rules("p23_a_mlp_pm_r2_k1000_u10")
    assert (constrained.initial_equity, constrained.min_notional, constrained.reduce_exempt, constrained.min_notional_strict) == (1000.0, 10.0, True, False)
    assert (rules("p23_d_mlp_base_v2_k1000_u5").resize_fraction, rules("p23_d_mlp_base_v2_k1000_u5").min_notional) == (0.5, 5.0)
    regime_blend = ce.p23_rules(  # 胜出融合 + 胜出模式的 D 路径格：融合场自己的 db03 执行档 + D 路径 + Regime 开关
        REPO_ROOT, P23_MATRIX,
        ce.p23_find_cell(P23_MATRIX, "p23_blend_best_regime_d", blend_runs=("p23_blend_base_v2_r1",), regime_blend="p23_blend_base_v2_r1", regime_mode="defensive"),
    )
    assert regime_blend.regime_scale_mode == "defensive" and regime_blend.phase23 and regime_blend.resize_fraction == 0.5 and regime_blend.execution_watch
    assert regime_blend.entry_thresh == 0.0020 and regime_blend.deadband_post_scale and regime_blend.order_review_conservative
    assert ce.p23_rules_config(ce.p23_find_cell(P23_MATRIX, "p23_r0_base_g2")) == "configs/indep_ai/p18_or_c0_seq.yaml"
    assert ce.p23_params_config(ce.p23_find_cell(P23_MATRIX, "p23_r0_base_g2")) == "configs/indep_ai/p18_or_g2_0.yaml"
    assert ce.p23_prediction_source(REPO_ROOT, P23_MATRIX, ce.p23_find_cell(P23_MATRIX, "p23_r0_base_r2")) == (REPO_ROOT / "outputs" / "p22_r1_six", True)


def test_p23_base_reference_loads_the_three_landed_sources_and_the_cross_check_refuses_a_drift() -> None:
    refs = {anchor: ce.p23_load_base_reference(REPO_ROOT, anchor) for anchor in ("g2", "d_g3f3", "r2")}
    for anchor, reference in refs.items():
        assert set(reference) == {"g1", "g2", "g3"} and all(len(block["dates"]) == 1918 for block in reference.values()), anchor
    good = {group: {"levels": {"0.0800%": {"daily_dates": refs["g2"][group]["dates"], "daily_returns": refs["g2"][group]["returns"]}}} for group in ("g1", "g2", "g3")}
    check = ce.p23_cross_check_base(REPO_ROOT, "g2", good, "0.0800%")
    assert check["max_abs_diff"] == 0.0 and check["reference"] == ce.P23_BASE_REFERENCES["g2"]
    bad = {**good, "g1": {"levels": {"0.0800%": {"daily_dates": refs["g2"]["g1"]["dates"], "daily_returns": [refs["g2"]["g1"]["returns"][0] + 1e-3, *refs["g2"]["g1"]["returns"][1:]]}}}}
    with pytest.raises(RuntimeError, match="K4 核对失败"):
        ce.p23_cross_check_base(REPO_ROOT, "g2", bad, "0.0800%")
    short = {**good, "g1": {"levels": {"0.0800%": {"daily_dates": refs["g2"]["g1"]["dates"][:-1], "daily_returns": refs["g2"]["g1"]["returns"][:-1]}}}}
    with pytest.raises(RuntimeError, match="日期向量"):
        ce.p23_cross_check_base(REPO_ROOT, "g2", short, "0.0800%")


def test_decay_audit_fullsample_scores_look_ahead_while_causal_percentiles_do_not() -> None:
    import scripts.audit_phase23_regime_decay as decay

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(b2f, "REGIME_MIN_DAYS", 30)
        market = _market(days=120, seed=5)
        cut = T0 + timedelta(days=100)
        future = _replace_where(market, pl.col("timestamp") >= cut, INDICATORS, 9)
        causal, moved = decay._causal_percentiles(market), decay._causal_percentiles(future)
        full, full_moved = decay.fullsample_scores(market), decay.fullsample_scores(future)
        before = (market["timestamp"] < cut).to_numpy()
        assert np.array_equal(np.nan_to_num(causal["score"][before], nan=-1.0), np.nan_to_num(moved["score"][before], nan=-1.0))
        assert np.array_equal(np.isnan(causal["percentiles"][:, :100, :]), np.isnan(moved["percentiles"][:, :100, :]))
        changed = np.isfinite(full["score"][before]) & np.isfinite(full_moved["score"][before])
        assert changed.any() and not np.array_equal(full["score"][before][changed], full_moved["score"][before][changed])  # 全窗分位用了未来：切断之前就变
        hand = decay._stats(causal["score"], causal["score"])
        assert hand["n"] == causal["score"].size and hand["spearman"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.slow
def test_run_phase23_cells_smoke_writes_regime_and_overlay_cells_with_the_expected_shape(tmp_path: Path) -> None:
    import scripts.run_phase23_cells as runner

    # 合成面板 + 伪造预测：Track 0 的 A 路径基准、D 路径 Regime 与 Track 1 的 D 路径叠加各一格
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "load_matrix", lambda root: P23_MATRIX)
        assert runner.main([
            "--cells", "p23_r0_base_g2,p23_r0_def_d_g3f3,p23_d_mlp_base_v2,p23_a_blend_base_v2_r1_k1000_u5,p23_blend_best_regime_a",
            "--blend-runs", "p23_blend_base_v2_r1", "--regime-blend", "p23_blend_base_v2_r1", "--regime-mode", "defensive", "--smoke-test",
        ], smoke_root=tmp_path / "smoke") == 0
    runs = tmp_path / "smoke" / ce.P23_RUNS_DIR
    landed = sorted(path.name for path in runs.iterdir())
    assert landed == ["p23_a_blend_base_v2_r1_k1000_u5", "p23_blend_best_regime_a", "p23_d_mlp_base_v2", "p23_r0_base_g2", "p23_r0_def_d_g3f3"]
    for cell_id in landed:
        assert sorted(path.name for path in (runs / cell_id).iterdir()) == ["_complete.json", "_source.json", "config_snapshot.yaml", "summary.json", "summary.md"]
        assert ce.cell_state(runs / cell_id) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
        assert (tmp_path / "smoke" / ce.P23_DETAIL_DIR / cell_id / "fills_g1.csv").exists()
    base = json.loads((runs / "p23_r0_base_g2" / "summary.json").read_text(encoding="utf-8"))
    reg = json.loads((runs / "p23_r0_def_d_g3f3" / "summary.json").read_text(encoding="utf-8"))
    over = json.loads((runs / "p23_d_mlp_base_v2" / "summary.json").read_text(encoding="utf-8"))
    assert base["kind"] == "regime" and base["mode"] == "off" and "regime" not in base and "base_cross_check" not in base
    assert reg["kind"] == "regime" and reg["mode"] == "defensive" and reg["path"] == "D" and reg["regime"]["code"] == "R0_DEF"
    assert reg["rules"]["resize_fraction"] == 0.5 and reg["path_switch"] == {"phase_budget": None, "resize_fraction": 0.5}
    assert reg["regime"]["n_hours"] > 0 and set(reg["groups"]["g1"]["phases"]) == {str(hour) for hour in bt.PHASE_HOURS}
    assert over["kind"] == "overlay" and over["path"] == "D" and over["prediction_run"] == "p23_mlp_base_v2" and over["constrained"] is False
    assert all(block.get("complete") for block in over["execution_watch"].values())
    limited = json.loads((runs / "p23_a_blend_base_v2_r1_k1000_u5" / "summary.json").read_text(encoding="utf-8"))
    assert limited["kind"] == "overlay" and limited["track"] == "2" and limited["constrained"] is True and (limited["capital"], limited["min_notional"]) == (1000.0, 5.0)
    assert limited["prediction_run"] == "p23_blend_base_v2_r1" and limited["mode"] == "off" and "regime" not in limited and set(limited["cost"]["levels"]) == {"0.0800%"}
    overlaid = json.loads((runs / "p23_blend_best_regime_a" / "summary.json").read_text(encoding="utf-8"))
    assert overlaid["kind"] == "overlay" and overlaid["track"] == "2" and overlaid["path"] == "A" and overlaid["mode"] == "defensive" and overlaid["constrained"] is False
    assert overlaid["regime"]["code"] == "R0_DEF" and overlaid["rules"]["resize_fraction"] is None and set(overlaid["groups"]["g1"]["phases"]) == {str(hour) for hour in bt.PHASE_HOURS}
    assert "叠加 Regime 模式 `defensive`" in (runs / "p23_blend_best_regime_a" / "summary.md").read_text(encoding="utf-8")
    snap = yaml.safe_load((runs / "p23_r0_def_d_g3f3" / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snap["cell"]["mode"] == "defensive" and snap["cell"]["path_switch"]["resize_fraction"] == 0.5
    assert (snap["resolved"]["trading"]["regime_scale_mode"], snap["resolved"]["trading"]["regime_defillama_lag"]) == ("defensive", 1)
    assert snap["resolved"]["trading"]["entry_thresh"] == 0.003 and snap["resolved"]["trading"]["rebalance_deadband"] == 0.06
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.p23_write_cell(tmp_path / "smoke", base, {}, "cell: {}\n")


def test_run_phase23_cells_select_and_track_two_require_blend_runs() -> None:
    import argparse

    import scripts.run_phase23_cells as runner

    def args(**kwargs: Any) -> argparse.Namespace:
        return argparse.Namespace(**{"cells": "", "track": "", "blend_runs": "", "regime_blend": "", "regime_mode": "", **kwargs})

    assert len(runner.select(P23_MATRIX, args(track="0"))) == 11 and len(runner.select(P23_MATRIX, args(track="1"))) == 30
    assert [cell.id for cell in runner.select(P23_MATRIX, args(cells="p23_r0_def_g2,p23_d_mlp_p"))] == ["p23_r0_def_g2", "p23_d_mlp_p"]
    with pytest.raises(SystemExit, match="--blend-runs"):
        runner.select(P23_MATRIX, args(track="2"))
    blends = runner.select(P23_MATRIX, args(track="2", blend_runs="p23_blend_base_v2_r1"))
    assert len(blends) == 5 and all(cell.track == "2" for cell in blends)
    overlaid = runner.select(P23_MATRIX, args(track="2", blend_runs="p23_blend_base_v2_r1", regime_blend="p23_blend_base_v2_r1", regime_mode="defensive"))
    assert len(overlaid) == 7 and [cell.id for cell in overlaid[-2:]] == ["p23_blend_best_regime_a", "p23_blend_best_regime_d"]
    with pytest.raises(ValueError, match="regime_overlay"):
        runner.select(P23_MATRIX, args(track="2", blend_runs="p23_blend_base_v2_r1", regime_mode="defensive"))  # 只给模式、不给胜出融合
    with pytest.raises(SystemExit, match="不在 Phase 23 登记的格清单里"):
        runner.select(P23_MATRIX, args(cells="p23_r0_def_g3f3_t3"))
    with pytest.raises(SystemExit):
        runner.select(P23_MATRIX, args())
