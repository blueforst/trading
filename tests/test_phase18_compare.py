"""阶段十八 P1：横向对比 ``compare_p18`` 与入口 ``scripts/compare_phase18.py`` 的测试。

纯函数逐分支手算核对（配对 Bootstrap 与 ``eval_common._paired_boot`` 逐位相同、稳定改善的四个分支、延迟估计、信号统计、降频拆分、同风险对照、
双参照判定）；以合成入库树走通整份报告与拒绝路径（含条件触发的 D 批）；入库报告的逐字节复现。
"""
from __future__ import annotations

import contextlib
import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
from landed_paths import write_rule_source
import yaml

import src.indep_ai as src_indep_ai
import test_phase14_g2 as T14
import test_phase17_compare as T17
from scripts.compare_phase18 import main as cli
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p16 as cp16
from src.indep_ai import compare_p18 as cp
from src.indep_ai import compare_p9 as c9
from src.indep_ai import eval_common as ec
from src.indep_ai import pipeline as ai
from src.indep_ai import report as ar
from src.indep_ai import train_schedule as ts
from src.indep_ai import universe as un
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

SHARED = {"src", "src.config", "src.data", "src.judge"}
GROUPS = ("g1", "g2", "g3")
TAGS = T17.TAGS
TAG = ec.BASE_TAG
DAYS = [day.strftime("%Y-%m-%d") for day in T14.P14_DAYS]


# ======================================================================================
# 一、模块登记与隔离
# ======================================================================================
def test_compare_p18_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "compare_p18.py"
    script = REPO_ROOT / "scripts" / "compare_phase18.py"
    assert module.exists() and script.exists() and "compare_p18" in src_indep_ai.__all__ and "compare_p18" in src_indep_ai.__dict__
    for name in ("compare_p18.py",):
        assert src_roots(imported_modules(REPO_ROOT / "src" / "indep_ai" / name)) <= SHARED | {"src.indep_ai"}
        texts = T17.T9.string_constants(REPO_ROOT / "src" / "indep_ai" / name)
        hits = sorted({token for token in T17.T9.OTHER_BRANCH_TOKENS + T17.T9.PORTFOLIO_TOKENS for text in texts if token in text})
        assert not hits, f"{name} 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert src_roots(imported_modules(script)) <= SHARED | {"src.indep_ai"}
    assert cp.OUT_DIR == "reports/indep_ai/phase18" and cp.REPORT == "comparison"
    assert cp.BOOT == {"block_days": 10, "n_boot": 10000, "seed": 20261215, "confidence": 0.90} and cp.RECENT == c9.P14_RECENT
    assert list(cp.RUNS) == ["G2-0", "M0", "M2", "C0-seq", *cp.TRAINING, *cp.FREQUENCY] and cp.CANDIDATES == (*cp.TRAINING, "FR-2d", "FR-3d")
    assert cp.REGISTERED_RUN == "p13a_base" and cp.RUNS["G2-0"] == "p18_or_g2_0"
    assert {code for code in cp.DIFFS} == set(cp.RUNS) - {"G2-0", "M0", "M2", "C0-seq"} | {"G2-0", "M0", "M2", "C0-seq"}
    assert set(cp.CONDITIONAL) == {"FR-H24-3d", "FR-H72-3d"} and set(cp.PHASE_TWINS) == {"FR-2d", "FR-3d"}
    assert set(cp.RISK_REFERENCE) == set(cp.CANDIDATES) | {"H48"} and cp.P2_STATUS["status"] == "deferred"


def _model(code: str, run_id: str, series: dict[str, list[float]], turnover: float = 60.0, *, net: float = 0.30, fees: float = 0.10) -> dict[str, Any]:
    """合成的一场运行：只带 compare_p18 的纯函数用得到的键（基准档的日收益、逐组指标、损益与换手）。"""
    values = {group: np.asarray(item, dtype=float) for group, item in series.items()}
    return {
        "code": code, "run_id": run_id, "seeds": list(series), "base_tag": TAG,
        "series": {TAG: {group: (DAYS[: len(item)], item.tolist()) for group, item in values.items()}},
        "seed_levels": {group: {TAG: {"sharpe": float(bt.sharpe_of(item)), "ann_return": 0.1, "max_drawdown": -0.1, "worst_month": -0.05}} for group, item in values.items()},
        "seed_pnl": {group: {TAG: {"net": net, "sum_fees": fees, "sum_funding": -0.01, "sum_price_pnl": net + fees - 0.11, "unrealized_end": 0.10}} for group in series},
        "seed_turnover_annual": {group: {TAG: turnover} for group in series},
    }


def _ci(low: float | None, high: float | None, point: float) -> dict[str, Any]:
    return {"ci_low": low, "ci_high": high, "point": point}


# ======================================================================================
# 二、配对 Bootstrap 与「稳定改善」判定
# ======================================================================================
def test_contrast_boot_equals_paired_boot_for_a_pair_of_runs() -> None:
    rng = np.random.default_rng(18)
    a = _model("A", "p18_a", {group: rng.normal(0.0006, 0.01, 600).tolist() for group in GROUPS}, 60.0)
    b = _model("B", "p18_b", {group: rng.normal(0.0002, 0.012, 600).tolist() for group in GROUPS}, 80.0)
    models = {"A": a, "B": b}
    for start in (None, DAYS[300]):
        for metric in ("sharpe", "total_return"):
            mine = cp.contrast_boot(models, {"A": 1.0, "B": -1.0}, metric=metric, start=start)
            left, right = (ec._from_day(a["series"][TAG], start), ec._from_day(b["series"][TAG], start)) if start else (a["series"][TAG], b["series"][TAG])
            ref = ec._paired_boot(left, right, metric=metric, **cp.BOOT)
            assert all(mine[key] == ref[key] for key in ("point", "ci_low", "ci_high", "n_days", "n_series", "excludes_zero", "seed", "block_days", "n_boot")), (start, metric)
            assert mine["levels"] == {"A": ref["left"], "B": ref["right"]} and mine["start"] == start
    reversed_boot = cp.contrast_boot(models, {"A": -1.0, "B": 1.0}, metric="sharpe")
    forward = cp.contrast_boot(models, {"A": 1.0, "B": -1.0}, metric="sharpe")
    assert reversed_boot["point"] == -forward["point"]  # 分位数的线性插值在取负后只到浮点误差：区间端点用 approx
    assert (reversed_boot["ci_low"], reversed_boot["ci_high"]) == pytest.approx((-forward["ci_high"], -forward["ci_low"]), abs=1e-12)
    with pytest.raises(ValueError, match="metric 只能是"):
        cp.contrast_boot(models, {"A": 1.0, "B": -1.0}, metric="calmar")  # type: ignore[arg-type]


def test_contrast_boot_interaction_shares_one_draw_and_the_cache_is_transparent() -> None:
    rng = np.random.default_rng(19)
    raw = rng.normal(0.0, 0.01, (4, 3, 500))
    models = {code: _model(code, f"p18_{code}", {group: (0.0004 * (k + 1) + raw[k, i]).tolist() for i, group in enumerate(GROUPS)}) for k, code in enumerate("ABCD")}
    models["D"] = _model("D", "p18_D", {group: (0.0016 + raw[3, i][:-7]).tolist() for i, group in enumerate(GROUPS)})  # D 少 7 天：对齐到共同日期
    weights = {"A": 1.0, "B": -1.0, "C": -1.0, "D": 1.0}  # (A − B) − (C − D)，与登记的交互效应同形
    cache: dict[Any, Any] = {}
    plain = cp.contrast_boot(models, weights, metric="sharpe")
    cached = cp.contrast_boot(models, weights, metric="sharpe", cache=cache)
    assert cache and plain == cached and plain["n_days"] == 493 and plain["n_series"] == 12 and set(plain["levels"]) == set("ABCD")
    short = {  # 对齐后的共同日期只有 493 天：成对对照要在同样的日期上算，点估计才能逐项相加
        code: {**models[code], "series": {TAG: {group: (days[:493], values[:493]) for group, (days, values) in models[code]["series"][TAG].items()}}}
        for code in "ABC"
    }
    pairs = {
        name: cp.contrast_boot({**short, "D": models["D"]}, {left: 1.0, right: -1.0}, metric="sharpe", cache=cache)
        for name, left, right in (("AB", "A", "B"), ("CD", "C", "D"))
    }
    assert len(cache) == 3 and pairs["AB"]["n_days"] == 493  # 交互对照与两个成对对照各自的场次组合各一个引擎；两个指标共用同一个
    assert plain["point"] == pytest.approx(pairs["AB"]["point"] - pairs["CD"]["point"], abs=1e-12)
    assert plain["levels"] == {**{code: pairs["AB"]["levels"][code] for code in "AB"}, **{code: pairs["CD"]["levels"][code] for code in "CD"}}
    assert plain["ci_high"] - plain["ci_low"] < (pairs["AB"]["ci_high"] - pairs["AB"]["ci_low"]) + (pairs["CD"]["ci_high"] - pairs["CD"]["ci_low"])  # 共享日期：方差不简单相加
    totals = {name: cp.contrast_boot({**short, "D": models["D"]}, {left: 1.0, right: -1.0}, metric="total_return") for name, left, right in (("AB", "A", "B"), ("CD", "C", "D"))}
    assert cp.contrast_boot(models, weights, metric="total_return", cache=cache)["point"] == pytest.approx(totals["AB"]["point"] - totals["CD"]["point"], abs=1e-12)
    assert set(cache) == {(("A", "B", "C", "D"), None), (("A", "B"), None), (("C", "D"), None)}  # 引擎按（场次组合, 起点）缓存
    assert set(cache[(("A", "B", "C", "D"), None)]["per_sample"]) == {"sharpe", "total_return"}  # 同一个引擎里两个指标都算好了


@pytest.mark.parametrize(
    ("full", "recent", "code"),
    [
        ({"sharpe": _ci(0.01, 0.20, 0.10), "total_return": _ci(0.02, 0.30, 0.15)}, {"sharpe": _ci(-0.1, 0.3, 0.05), "total_return": _ci(0.0, 0.1, 0.02)}, "stable"),
        ({"sharpe": _ci(0.01, 0.20, 0.10), "total_return": _ci(0.02, 0.30, 0.15)}, {"sharpe": _ci(-0.1, 0.3, 0.05), "total_return": _ci(0.0, 0.1, -0.02)}, "recent_worse"),
        ({"sharpe": _ci(-0.30, -0.05, -0.18), "total_return": _ci(-0.40, -0.10, -0.20)}, {"sharpe": _ci(-0.4, 0.1, -0.10), "total_return": _ci(-0.3, 0.0, -0.10)}, "regression"),
        ({"sharpe": _ci(-0.10, 0.10, 0.00), "total_return": _ci(0.02, 0.30, 0.15)}, {"sharpe": _ci(-0.1, 0.3, 0.05), "total_return": _ci(0.0, 0.1, 0.02)}, "insufficient"),
        ({"sharpe": _ci(None, None, 0.10), "total_return": _ci(0.02, 0.30, 0.15)}, {"sharpe": _ci(-0.1, 0.3, 0.05), "total_return": _ci(0.0, 0.1, 0.02)}, "insufficient"),
        ({"sharpe": _ci(-0.30, -0.05, -0.18), "total_return": _ci(-0.40, 0.10, -0.20)}, {"sharpe": _ci(-0.4, 0.1, -0.10), "total_return": _ci(-0.3, 0.0, -0.10)}, "insufficient"),
    ],
)
def test_stable_gain_has_exactly_the_registered_four_outcomes(full: dict[str, Any], recent: dict[str, Any], code: str) -> None:
    verdict = cp.stable_gain(full, recent)
    assert verdict["code"] == code and verdict["stable"] == (code == "stable") and verdict["regression"] == (code == "regression")
    assert {"稳定改善", "全期区间下界都高于 0，但近期点估计退步——不叫稳定改善", "稳定退步", "证据不足（区间跨 0）"} >= {verdict["label"]}


# ======================================================================================
# 三、延迟估计、信号统计、降频拆分、同风险对照、双参照判定（手算）
# ======================================================================================
START = datetime(2024, 8, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)


def _dense(symbols: tuple[str, ...], hours: int = 400) -> un.DensePanel:
    """开盘价 = 100 + 10 × 合约序号 + 0.1 × 小时（线性，便于手算）；资金费为零。"""
    grid = 100.0 + 10.0 * np.arange(len(symbols))[:, None] + 0.1 * np.arange(hours)[None, :]
    return un.DensePanel(
        symbols=symbols, start=START, open=grid.copy(), high=grid.copy(), low=grid.copy(), close=grid.copy(), quote_volume=np.zeros(grid.shape),
        taker_buy_quote_volume=np.zeros(grid.shape), funding_rate=np.zeros(grid.shape), valid=np.ones(grid.shape, dtype=bool),
    )


def _fills(rows: list[tuple[int, str, str, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "time": [START + hour * HOUR for hour, *_ in rows], "symbol": [symbol for _, symbol, *_ in rows], "kind": [kind for _, _, kind, *_ in rows],
            "price": [price for _, _, _, price, _ in rows], "qty_delta": [qty for *_, qty in rows], "notional": [price * qty for _, _, _, price, qty in rows],
            "fee_rate": [0.0008] * len(rows), "fee": [abs(price * qty) * 0.0008 for _, _, _, price, qty in rows], "weight": [0.1] * len(rows),
            "priced_by": ["open"] * len(rows),
        },
        schema=bt.FILL_SCHEMA,
    )


def test_delay_facts_pair_reference_and_alternative_episodes_by_hand() -> None:
    names = tuple(f"{name}/USDT:USDT" for name in "XYZW")
    dense = _dense(names)
    price = lambda j, hour: 100.0 + 10.0 * j + 0.1 * hour  # noqa: E731
    reference = _fills([  # 四个合约各一段多头：10 → 50
        (10, names[0], bt.OPEN, price(0, 10), 1.0), (50, names[0], bt.EXIT, price(0, 50), -1.0),
        (10, names[1], bt.OPEN, price(1, 10), 2.0), (50, names[1], bt.EXIT, price(1, 50), -2.0),
        (10, names[2], bt.OPEN, price(2, 10), 1.0), (50, names[2], bt.EXIT, price(2, 50), -1.0),
        (10, names[3], bt.OPEN, price(3, 10), 1.0), (50, names[3], bt.EXIT, price(3, 50), -1.0),
    ])
    alternative = _fills([  # X：晚进晚出；Y：整段错过；Z：反向（空头）；W：同点进场、晚退出
        (30, names[0], bt.OPEN, price(0, 30), 1.0), (90, names[0], bt.EXIT, price(0, 90), -1.0),
        (20, names[2], bt.OPEN, price(2, 20), -1.0), (60, names[2], bt.EXIT, price(2, 60), 1.0),
        (10, names[3], bt.OPEN, price(3, 10), 1.0), (70, names[3], bt.EXIT, price(3, 70), -1.0),
    ])
    facts = cp.delay_facts(dense, reference, alternative)
    assert facts["n_reference"] == 4 and facts["n_no_price"] == 0
    assert facts["delayed_entry"]["n"] == 1 and facts["delayed_entry"]["pnl"] == pytest.approx(1.0 * price(0, 10) * (price(0, 30) / price(0, 10) - 1.0))  # 参照段的建仓权重
    assert facts["delayed_exit"]["n"] == 2  # X 与 W
    expected_exit = 1.0 * price(0, 30) * (price(0, 90) / price(0, 50) - 1.0) + 1.0 * price(3, 10) * (price(3, 70) / price(3, 50) - 1.0)
    assert facts["delayed_exit"]["pnl"] == pytest.approx(expected_exit)
    assert facts["missed"]["n"] == 1 and facts["missed"]["pnl"] == pytest.approx(1.0 * 2.0 * price(1, 10) * (price(1, 50) / price(1, 10) - 1.0))
    assert facts["opposite"]["n"] == 1 and facts["opposite"]["pnl"] == pytest.approx(-1.0 * price(2, 10) * (price(2, 50) / price(2, 20) - 1.0))
    empty = cp.delay_facts(dense, reference, _fills([]))
    assert empty["n_reference"] == 4 and empty["missed"]["n"] == 4 and all(empty[key]["n"] == 0 for key in ("delayed_entry", "delayed_exit", "opposite"))
    assert cp.delay_facts(dense, _fills([]), alternative) == {**cp.delay_facts(dense, _fills([]), alternative)} and cp.delay_facts(dense, _fills([]), alternative)["n_reference"] == 0


def _predictions(rows: list[tuple[str, str, float]]) -> pl.DataFrame:
    frame = pl.DataFrame(
        {
            "timestamp": [datetime.fromisoformat(day).replace(tzinfo=UTC) for day, _, _ in rows], "symbol": [symbol for _, symbol, _ in rows],
            "y_hat": [value for *_, value in rows], "sigma_day": [0.02] * len(rows),
        }
    )
    return frame.with_columns(pl.col("timestamp").dt.cast_time_unit("ms"))


def test_signal_facts_rank_stability_crossing_rate_and_entry_upcrossings_by_hand(tmp_path: Path) -> None:
    days = ["2024-08-01", "2024-08-02", "2024-08-03", "2024-08-04"]
    table = [  # 每天 6 个合约的横截面均值为 0（信号 = y_hat）；第 2 天与第 1 天同序、第 3 天接近反序（Σ d² = 66 → Spearman = −31/35）、第 4 天全 0
        (0.0030, 0.0010, -0.0010, -0.0030, -0.0005, 0.0005), (0.0032, 0.0012, -0.0008, -0.0036, -0.0006, 0.0006),
        (-0.0030, -0.0010, 0.0010, 0.0030, 0.0025, -0.0025), (0.0,) * 6,
    ]
    symbols = list("ABCDEF")
    rows = [(day, symbols[j], value) for day, row in zip(days, table, strict=True) for j, value in enumerate(row)]
    path = tmp_path / "predictions_g1.parquet"
    _predictions(rows).write_parquet(path)
    facts = cp.signal_facts(path)
    assert facts["n_days"] == 4 and facts["n_rows"] == 24 and facts["n_pairs"] == 2 and facts["day_to_day_rho"] == pytest.approx(2.0 / 35.0)  # (1.0 + −31/35) / 2
    assert facts["crossing_rate"] == pytest.approx(8.0 / 24.0) and facts["mean_abs_signal"] == pytest.approx(0.032 / 24.0)
    assert facts["quantiles"]["0.5"] == pytest.approx(0.0)
    assert facts["quantiles"]["0.25"] == pytest.approx(-0.00085) and facts["quantiles"]["0.75"] == pytest.approx(0.0010)  # 第 6 / 7 个与第 18 / 19 个之间线性插值
    assert facts["entry_upcrossings"] == 2 and facts["entry_upcrossings_per_100_days"] == pytest.approx(200.0 / 24.0)  # E 与 F 在第 2 → 3 天从线下到线上
    gap = tmp_path / "gap.parquet"
    _predictions([(days[0], "A", 0.0030), (days[3], "A", 0.0031)]).write_parquet(gap)  # 两行不相邻：不算上穿
    assert cp.signal_facts(gap)["entry_upcrossings"] == 0 and cp.signal_facts(gap)["n_pairs"] == 0 and cp.signal_facts(gap)["day_to_day_rho"] is None
    first = tmp_path / "first.parquet"
    _predictions([(days[0], "A", 0.0030)]).write_parquet(first)
    assert cp.signal_facts(first)["entry_upcrossings"] == 0 and cp.signal_facts(first)["crossing_rate"] == pytest.approx(0.0)  # 单合约去均值后恒为 0


def test_frequency_facts_splits_daily_differences_by_calendar_day_and_checks_the_fee_identity() -> None:
    # 六天窗口从日历锚点 2021-03-01 起：相位 0 的信号日是第 1、3、5 天，跳过日是第 2、4、6 天
    reference_returns, alternative_returns = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06], [0.02, 0.01, 0.04, 0.02, 0.07, 0.03]
    models = {
        "C0-seq": _model("C0-seq", "p18_or_c0_seq", {group: reference_returns for group in GROUPS}),
        "FR-2d": _model("FR-2d", "p18_fr_c0_seq_2d", {group: alternative_returns for group in GROUPS}, net=0.28, fees=0.06),
    }
    legs = {"delayed_entry": {"key": "delayed_entry", "n": 3, "pnl": -0.01}, "delayed_exit": {"key": "delayed_exit", "n": 2, "pnl": 0.004},
            "missed": {"key": "missed", "n": 1, "pnl": 0.002}, "opposite": {"key": "opposite", "n": 0, "pnl": 0.0}}
    delays = lambda run_id, reference: {group: {"n_reference": 10, "n_no_price": 0, **legs} for group in GROUPS}  # noqa: E731
    assert delays("p18_fr_c0_seq_2d", "p18_or_c0_seq")["g2"]["delayed_exit"]["n"] == 2
    facts = cp.frequency_facts(models, delays, {"FR-2d": "C0-seq"})
    item = facts["FR-2d"]
    assert item["stride"] == 2 and item["phase"] == 0 and item["reference"] == "C0-seq" and item["reference_run_id"] == "p18_or_c0_seq"
    assert {key: pytest.approx(item["shift"][key], abs=1e-15) for key in cp.SHIFT_KEYS} == {
        "net": -0.02, "gross": -0.06, "fees_before": 0.10, "fees_after": 0.06, "fees_relief": 0.04, "residual": 0.0,
    }
    split = item["split"]
    assert split["signal_days"] == 3 and split["skipped_days"] == 3 and split["diff_signal_days"] == pytest.approx(0.04) and split["diff_skipped_days"] == pytest.approx(-0.06)
    assert split["diff_all"] == pytest.approx(-0.02)
    assert item["delay"]["n_reference"] == 30 and item["delay"]["delayed_entry"] == {"n": 3.0, "pnl": -0.01}
    assert cp.frequency_facts(models, delays, {"FR-2d": "C0-seq"}) == facts  # 纯函数
    shifted = {**models, "FR-2d": {**models["FR-2d"], "seed_pnl": {group: {TAG: {**models["FR-2d"]["seed_pnl"][group][TAG], "net": 0.35}} for group in GROUPS}}}
    moved = cp.frequency_facts(shifted, delays, {"FR-2d": "C0-seq"})["FR-2d"]["shift"]
    assert moved["net"] == pytest.approx(0.05) and moved["residual"] == pytest.approx(0.0, abs=1e-12)  # 费前损益 = 净损益 + 手续费：恒等式按定义成立，只剩浮点残差
    with pytest.raises(ValueError, match="没有覆盖全部集成组"):
        cp.frequency_facts(models, lambda run_id, reference: {"g1": {}}, {"FR-2d": "C0-seq"})


def test_same_risk_control_uses_historical_volatility_only() -> None:
    rng = np.random.default_rng(20)
    base = 0.002 + rng.normal(0.0, 0.01, 800)  # 年化波动约 19%：因果缩放的权重（0.78 与 1.57）远离 [0.25, 2.0] 的截断，漂移为正
    reference = _model("C0-seq", "p18_or_c0_seq", {group: base.tolist() for group in GROUPS})
    candidate = _model("FR-2d", "p18_fr_c0_seq_2d", {group: (0.5 * base).tolist() for group in GROUPS})
    out = cp.same_risk(reference, candidate)
    row = out["groups"]["g1"]
    assert row["n_days"] == 800 and row["vol_candidate"] == pytest.approx(0.5 * row["vol_reference"]) and row["constant_scale"] == pytest.approx(2.0)
    assert row["scaled_total_return_candidate"] == pytest.approx(row["total_return_reference"], abs=1e-12)  # 候选按常数放大 2 倍后与参照同一路径
    assert row["causal_sharpe_candidate"] == pytest.approx(row["causal_sharpe_reference"], abs=0.05) and row["causal_sharpe_reference"] > 0.5  # 20 日窗的波动估计有噪，另受 2.0 截断
    assert out["median"]["constant_scale"] == pytest.approx(2.0) and set(out["groups"]) == set(GROUPS)
    assert cp.same_risk({**reference, "series": {TAG: {group: (days[7:], values[7:]) for group, (days, values) in reference["series"][TAG].items()}}}, candidate)["groups"]["g1"][
        "n_days"
    ] == 793  # 只在共同日期上比较


def _levels_model(code: str, run_id: str, sharpes: Sequence[float], turnover: float) -> dict[str, Any]:
    return {
        "code": code, "run_id": run_id, "seeds": list(GROUPS), "base_tag": TAG,
        "seed_levels": {group: {TAG: {"sharpe": float(value)}} for group, value in zip(GROUPS, sharpes, strict=True)},
        "seed_turnover_annual": {group: {TAG: turnover} for group in GROUPS},
    }


def test_promotion_reports_both_references_and_names_the_divergence() -> None:
    made = {
        "G2-0-registered": _levels_model("G2-0-registered", "p13a_base", (0.97, 1.00, 1.03), 64.0), "G2-0": _levels_model("G2-0", "p18_or_g2_0", (1.10, 1.15, 1.20), 66.0),
        "M2-seq": _levels_model("M2-seq", "p18_m2_seq", (1.24, 1.26, 1.28), 85.0), "FR-2d": _levels_model("FR-2d", "p18_fr_c0_seq_2d", (1.24, 1.26, 1.28), 95.0),
    }
    for code in cp.CANDIDATES:
        made.setdefault(code, _levels_model(code, f"p18_{code}", (0.90, 0.95, 1.05), 100.0))
    recent = {code: {"sharpe": {"median": 0.9}, "total_return": {"median": 0.2}} for code in made}
    correlation = {"max_abs_median": {code: 0.1 for code in made}, "complete": True}
    promotion = cp.p18_promotion(made, recent, correlation, gate_1="passed", sealed=True)
    assert promotion["review_list"] == {"vs_registered": ["M2-seq"], "vs_new_baseline": []}  # M2-seq 对旧规则参照 +0.11 过线、对新基线 +0.02 不过
    assert set(promotion["divergence"]) == {"M2-seq"} and promotion["divergence"]["M2-seq"]["vs_new_baseline"] == ["sharpe_gain"]
    assert promotion["divergence"]["M2-seq"]["vs_registered"] == [] and "两套参照的 G2-0" in promotion["divergence"]["M2-seq"]["source"]
    assert promotion["candidates"]["FR-2d"]["vs_new_baseline"]["failed"] == ["sharpe_gain", "turnover"]  # 换手与参照无关：对两套参照都不过
    assert promotion["candidates"]["FR-2d"]["vs_registered"]["failed"] == ["turnover"]  # 对旧规则参照 +0.26 过线，只差换手
    assert promotion["candidates"]["T256"]["vs_registered"]["failed"] == ["sharpe_gain", "seed_range", "turnover"]  # 极差 0.15 高于参照的 0.06
    assert promotion["vs_registered"]["sharpe"] == pytest.approx(1.00) and promotion["vs_new_baseline"]["sharpe"] == pytest.approx(1.15)
    assert promotion["candidates"]["M2-seq"]["vs_new_baseline"]["gain"] == pytest.approx(1.26 - 1.15)
    unknown = cp.p18_promotion(made, recent, correlation, gate_1="unknown", sealed=True)
    assert unknown["review_list"] == {"vs_registered": [], "vs_new_baseline": []} and not unknown["divergence"]


def test_robustness_facts_reads_the_five_cost_tiers_six_phases_and_the_slices() -> None:
    rng = np.random.default_rng(21)
    values = rng.normal(0.0006, 0.01, 900)
    model = _model("H72", "p18_h72", {group: (values + 0.0002 * k).tolist() for k, group in enumerate(GROUPS)})
    days = model["series"][TAG]["g1"][0]
    model["series"] = {tag: {group: (days, values.tolist()) for group in GROUPS} for tag, _ in TAGS}
    sharpes = [float(bt.sharpe_of(values))] * 3
    model["seed_levels"] = {group: {tag: {"sharpe": sharpes[k]} for tag, _ in TAGS} for k, group in enumerate(GROUPS)}
    model["seed_turnover_annual"] = {group: {tag: 60.0 + 10.0 * k for k, (tag, _) in enumerate(TAGS)} for group in GROUPS}
    model["seed_pnl"] = {group: {tag: {"net": 0.28 - 0.02 * k} for k, (tag, _) in enumerate(TAGS)} for group in GROUPS}
    model["phases"] = {str(hour): {"metrics": {"sharpe": {"median": 1.0 + 0.04 * k, "min": 0.9, "max": 1.1}}} for k, hour in enumerate(bt.PHASE_HOURS)}
    facts = cp.robustness_facts(model)
    assert list(facts["cost"]) == list(cp.TIER_LABELS) == ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"]
    assert facts["cost"]["maker"]["sharpe"] == {"median": sharpes[1], "min": sharpes[0], "max": sharpes[2]} and facts["cost"]["0.1500%"]["turnover"] == pytest.approx(90.0)
    assert facts["cost"]["maker"]["net"]["median"] == pytest.approx(0.20) and facts["cost"]["0.0500%"]["net"]["median"] == pytest.approx(0.28)
    assert facts["phase_range"] == pytest.approx(0.04 * 5) and facts["phase_min"] == pytest.approx(1.0) and list(facts["phases"]) == [str(hour) for hour in bt.PHASE_HOURS]
    assert list(facts["eras"]) == [era[0] for era in c9.P13_ERAS] and list(facts["crashes"]) == [crash[0] for crash in c9.P13_CRASHES]
    assert facts["eras"][c9.P13_ERAS[0][0]]["n_days"] == 640 and facts["eras"][cp.RECENT]["n_days"] == 0 and facts["crashes"]["FTX"]["n_days"] == 11  # 只有前 900 天
    with pytest.raises(ValueError, match="成本档不是登记的五档"):
        cp.robustness_facts(_model("X", "p18_x", {group: values.tolist() for group in GROUPS}))


def test_local_facts_adds_open_counts_equity_scaled_turnover_and_review_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cp16, "useless_facts", lambda root, model: {"run_id": model["run_id"], "median": {"sharpe": 1.0}})
    hours = [START + k * HOUR for k in range(6)]
    folder = tmp_path / c9.DETAILS_DIR / "p18_x"
    folder.mkdir(parents=True)
    pl.DataFrame({"timestamp": hours, "equity": [1.0, 1.01, 1.02, 1.03, 1.04, 1.05]}).write_csv(folder / "ledger_base_g1.csv")
    pl.DataFrame({"time": [hours[1], hours[3]], "notional": [2.0, -3.0], "kind": ["open", "resize"]}).write_csv(folder / "fills_base_g1.csv")  # 名义带符号：买正卖负；单边成交名义 = |2.0| + |-3.0|
    level = {"turnover": {"one_way_traded_multiple": 5.0}, "metrics": {"n_days": 730}, "counts": {"n_review_compressed": 4, "n_review_cut": 1, "n_review_forced": 2}}
    monkeypatch.setattr(ec, "_read_summary", lambda path: {"runs": {"g1": {"levels": {TAG: level}}}})
    out = cp.local_facts(tmp_path, "p18_x", ["g1"])
    extra = out["extra"]["g1"]
    assert extra["one_way_scaled_multiple"] == pytest.approx(2.0 / 1.0 + 3.0 / 1.02)  # 成交前权益 = 上一小时末的权益
    assert extra["turnover_scaled"] == pytest.approx((2.0 + 3.0 / 1.02) / 2.0) and extra["n_opens"] == 1 and extra["n_fills"] == 2
    assert extra["review"] == {"n_review_compressed": 4, "n_review_cut": 1, "n_review_forced": 2}
    assert out["extra_median"]["n_opens"] == 1 and out["review_median"]["n_review_forced"] == 2 and out["median"]["sharpe"] == 1.0
    level["turnover"]["one_way_traded_multiple"] = 5.5
    with pytest.raises(ValueError, match="成交名义之和"):
        cp.local_facts(tmp_path, "p18_x", ["g1"])



def test_render_refuses_a_table_row_with_a_stray_pipe() -> None:
    good = "| a | b |\n| --- | --- |\n| 1 | 2 |\n\n正文里的 | 竖线不管。\n"
    assert cp._check_tables(good) == good
    for bad in ("| a | b |\n| --- | --- |\n| 1 | 2 | 3 |\n", "| a | b |\n| --- | --- |\n| 1 |\n", "| a | b |\n| --- | --- |\n| 1 | 2 | 3 | x |\n"):
        with pytest.raises(ValueError, match="列数与表头不一致"):
            cp._check_tables(bad)
    assert "|" not in "".join(cp.CONTRAST_LABELS.values())  # 对照全称进表格第一列


def test_next_step_ruling_names_the_stop_conditions_that_apply_and_the_one_that_does_not() -> None:
    def data(failed: dict[str, list[str]], review: list[str] | None = None) -> dict[str, Any]:
        stable = {"label": "证据不足（区间跨 0）", "code": "insufficient", "stable": False, "regression": False}
        down = {"label": "稳定退步", "code": "regression", "stable": False, "regression": True}
        return {
            "bootstrap": {name: {"stable": dict(down) if name == "FR-3d−C0-seq" else dict(stable)}
                          for name in ("M2-seq−C0-seq", "FR-2d−C0-seq", "FR-3d−C0-seq", "H72−H24", "H48−H24")},
            "promotion": {"review_list": {"vs_registered": [], "vs_new_baseline": review or []},
                          "candidates": {code: {"vs_new_baseline": {"failed": list(items)}} for code, items in failed.items()}},
            "conditional": {"status": "not_triggered"},
        }

    nothing_left = {code: ["sharpe_gain", "turnover"] for code in cp.CANDIDATES}
    text = cp.next_step_ruling(data(nothing_left))
    assert "没有候选通过六项核心门槛" in text and "仍只有换手未达标" not in text and "登记第 5 节第 4 条" in text and "不触发" in text
    assert "停止条件 2 生效" in text and "稳定退步（FR-3d−C0-seq），停止条件 3 生效" in text and "证据不足的对照：FR-2d−C0-seq、H72−H24、H48−H24" in text
    text = cp.next_step_ruling(data({**nothing_left, "H48": ["turnover"]}))
    assert "仍只有换手未达标的候选：H48" in text and "第 4 条" not in text
    text = cp.next_step_ruling(data(nothing_left, review=["H72", "FR-2d"]))
    assert "进入复核名单：H72、FR-2d" in text and "对正式参照（已登记的 G2-0）通过：没有候选" in text and "没有候选通过六项核心门槛" not in text


# ======================================================================================
# 四、合成入库树：十五场 + 正式参照 + Phase 17 起点四场 + 纯规则参照；条件触发的 D 批另加两场
# ======================================================================================
MADE: dict[str, tuple[tuple[float, float, float], float]] = {  # 每场构造：三组净夏普目标、月度单边换手（× 12 = 年化）
    "G2-0": ((0.72, 0.87, 1.02), 5.3), "M0": ((1.00, 1.05, 1.10), 9.5), "M2": ((1.10, 1.15, 1.20), 12.9), "C0-seq": ((1.20, 1.25, 1.30), 8.9),
    "M2-seq": ((1.32, 1.36, 1.40), 8.5), "T256": ((1.02, 1.06, 1.10), 9.0), "B-shuffle": ((1.18, 1.24, 1.30), 8.8),
    "H24": ((1.20, 1.25, 1.30), 8.0), "H48": ((1.22, 1.27, 1.32), 7.0), "H72": ((1.14, 1.19, 1.24), 6.8),
    "FR-2d": ((1.10, 1.15, 1.20), 5.0), "FR-2d-ph1": ((1.08, 1.13, 1.18), 5.0), "FR-3d": ((1.05, 1.10, 1.15), 3.5),
    "FR-3d-ph1": ((1.03, 1.08, 1.13), 3.5), "FR-3d-ph2": ((1.04, 1.09, 1.14), 3.5),
    "FR-H24-3d": ((1.12, 1.17, 1.22), 3.6), "FR-H72-3d": ((1.42, 1.47, 1.52), 3.4),
}
BASELINE_SOURCE = {"G2-0": "p13a_base", "M0": "p14_g2_p", "M2": "p15_m2_mlp_384", "C0-seq": "p16_c0_seq"}
CURVED = ("M2", *cp.TRAINING)  # 登记了同口径训练曲线的场次


def _run_of() -> dict[str, str]:
    return {**cp.RUNS, **{code: run_id for code, (run_id, _, _) in cp.CONDITIONAL.items()}}


def _snapshot(run_id: str, code: str, *, old_rule: bool = False) -> dict[str, Any]:
    source = cp.CONDITIONAL[code][2] if code in cp.CONDITIONAL else code  # D 批的配置沿用预测来源运行（复用校验要求 model 段一致）
    config = T17._snapshot(run_id, switch=code != cp.REGISTERED)["config"]
    trading, params = config["trading"], config["model"]["params"]
    if not old_rule:
        trading["order_risk_review"] = True
    if source == "M2-seq":
        params.update(hidden1=384, hidden2=256)
    if source == "T256":
        config["run"]["fold_cache"] = True
        params["sample_order"] = "time"
    if source == "B-shuffle":
        params["cost_aware"] = {"shuffle_chunks": True}
    if source in ("H24", "H48", "H72"):
        config["folds"] = {"purge_hours": 76}
        params["label_horizon_hours"] = int(source[1:])
    if source in cp.TRAINING:
        config["diagnostics"] = {"training_curves": True}
    if code in cp.CALENDARS:  # 相位 0 的配置不写 decision_day_phase（沿用缺省），与真实配置一致
        trading["decision_stride_days"] = cp.CALENDARS[code][0]
        if cp.CALENDARS[code][1]:
            trading["decision_day_phase"] = cp.CALENDARS[code][1]
    if code in cp.CONDITIONAL:
        trading["decision_stride_days"] = 3
    return {"config": config}


def _schedule_of(code: str) -> tuple[str, int | None, bool]:
    return cp.SCHEDULES[code if code in cp.SCHEDULES else cp.CONDITIONAL[code][2]] if code in (*cp.SCHEDULES, *cp.CONDITIONAL) else ("shuffle", None, False)


def _write_run(root: Path, code: str, run_id: str, series: dict[str, list[float]], turnover: float, made: dict[str, dict[str, list[float]]]) -> None:
    order, horizon, shuffle = _schedule_of(code)
    reused = None
    if code in (*cp.FREQUENCY, *cp.CONDITIONAL):
        origin = "p16_c0_seq" if code in cp.FREQUENCY else cp.CONDITIONAL[code][1]
        reused = {"dir": f"{c9.DETAILS_DIR}/{origin}", "run_id": origin, "granularity": "ensemble_group", "n_predictions_per_group": 100}
    if code in BASELINE_SOURCE:
        reused = {"dir": f"{c9.DETAILS_DIR}/{BASELINE_SOURCE[code]}", "run_id": BASELINE_SOURCE[code], "granularity": "ensemble_group", "n_predictions_per_group": 100}
    summary = T17._summary(run_id, series, turnover, deadband=None, reused=reused, suppressed=0)
    summary["stage"] = "阶段十八 P1（fixture）" if code != cp.REGISTERED else "阶段十三-A（fixture）"
    for i, group in enumerate(GROUPS):
        run = summary["runs"][group]
        values, sharpe = series[group], float(bt.sharpe_of(np.asarray(series[group])))
        for tag, _ in TAGS:  # 五档同一份日收益（入库夏普必须由日收益复现）；换手逐组差 10%
            run["levels"][tag]["metrics"]["sharpe"] = sharpe
            run["levels"][tag]["daily_dates"], run["levels"][tag]["daily_returns"] = DAYS, list(values)
            run["levels"][tag]["turnover"]["monthly_one_way_turnover"] = turnover * (1.0 + 0.1 * i)
        run["levels"][TAG]["counts"].update(n_review_compressed=5, n_review_cut=1, n_review_forced=2)
        for _seeds, folds in run["training"]["members"].items():
            for k, fold in enumerate(folds):
                fold["n_fit"] = 11000 + 40 * k
                if code in ("C0-seq", "M2-seq", "B-shuffle", "H24", "H48", "H72", *cp.CONDITIONAL):  # D 批两场照录来源 H24 / H72 的逐折登记
                    fold["cost_aware"] = {"n_chunks": 11}
                if code in (*cp.SCHEDULES, *cp.CONDITIONAL):
                    fold["train_schedule"] = {"sample_order": order, "label_horizon_hours": horizon, "shuffle_chunks": shuffle, "updates_per_epoch": 44 if code == "T256" else 11}
                    if horizon is not None:
                        fold["train_schedule"]["label_coverage"] = {
                            "fit": {"n": 11000 + 40 * k, "n_labeled": 11000 + 40 * k - 3 * horizon // 24}, "val": {"n": 3000, "n_labeled": 3000 - 3 * horizon // 24},
                            "test": {"n": 10000, "n_labeled": 10000 - 72 * horizon // 24},
                        }
                if code in CURVED:
                    fold["curve"] = {"best_epoch": 3, "best": {"fit": {"main_loss": 0.31}, "val": {"main_loss": 0.30}}}
    if code != cp.REGISTERED:
        summary["order_review"] = {
            "rule": bt.ORDER_REVIEW_RULE, "net_exposure_cap": 0.2, "max_gross_leverage": 1.0, "tol": 1e-12,
            "base": {group: {"n_decisions": 1918, "n_pre_breach": 10 + 3 * k, "n_eff_breach": 0, "n_infeasible": 0, "max_pre_net": 0.21, "max_eff_net": 0.19}
                     for k, group in enumerate(GROUPS)},
        }
    if code in (*cp.SCHEDULES, *cp.CONDITIONAL):
        summary["train_schedule"] = {
            "rule": ts.RULE_TEXT, "sample_order": order, "label_horizon_hours": horizon, "shuffle_chunks": shuffle, "purge_hours": 76 if horizon else 24,
            "units": {group: ai._schedule_unit(summary["runs"][group]) for group in GROUPS},
        }
    if code in (*cp.CALENDARS, *cp.CONDITIONAL):
        stride, phase = cp.CALENDARS.get(code) or (3, 0)
        summary["rebalance_calendar"] = {"stride_days": stride, "day_phase": phase, "anchor": bt.REBALANCE_ANCHOR.isoformat(), "base": {group: None for group in GROUPS}}
        if code in cp.PHASE_TWINS:  # 主回放汇总里登记的其余相位重放 = 单独回放的相位场（同一引擎、同一输入）
            summary["day_phase_sensitivity"] = {
                group: {
                    str(that): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(made[twin][group])))}, "pnl": {"net": 0.28}}
                    for twin, that in cp.PHASE_TWINS[code].items()
                }
                for group in GROUPS
            }
    folder = root / c9.AI_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_snapshot(run_id, code), sort_keys=False), encoding="utf-8")


def _tree(root: Path, *, conditional: bool = False) -> dict[str, dict[str, list[float]]]:
    """合成的入库树。``conditional`` 给出时另写 D 批两场，并让 H72 的日收益 = H24 的日收益 + 每日 0.0003：主比较 H72 − H24 的
    净夏普差与累计净收益差在任何一组循环区块重采样上都为正（区间下界高于 0），近期点估计也不退步 → 登记口径的稳定改善 → 条件触发。"""
    rng = np.random.default_rng(18)
    near = (datetime(2026, 6, 1) - datetime(2023, 12, 1)).days
    rule_days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range(near)]
    nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, near))
    dates = [day.strftime("%Y-%m-%d") for day in rule_days]
    (root / c9.DETAILS_DIR / c9.P13_RULE_RUN).mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": dates, c9.NAV_COLUMN: nav}).write_csv(root / c9.DETAILS_DIR / c9.P13_RULE_RUN / "daily_nav.csv")
    write_rule_source(root, c9.P13_RULE_RUN)
    (root / c9.RULE_DIR / c9.P13_RULE_RUN).mkdir(parents=True, exist_ok=True)
    (root / c9.RULE_DIR / c9.P13_RULE_RUN / "summary.json").write_text(json.dumps({
        "stress": [{"cost_one_way": 0.0008, "tag": "0.0800%", **{key: 0.1 for key in c9.METRIC_KEYS}}],
        "maker_stress": {"tag": "maker", **{key: 0.1 for key in c9.METRIC_KEYS}},
        "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": near},
        "config_line": "fixture", "metrics": {**{key: 0.1 for key in c9.METRIC_KEYS}, "total_return": float(nav[-1] - 1.0)}, "pillars": {}, "yearly": [],
    }), encoding="utf-8")
    rule = {day: value / prev - 1.0 for day, value, prev in zip(dates[1:], nav[1:], nav[:-1], strict=True)}

    def draw(targets: tuple[float, float, float]) -> dict[str, list[float]]:
        return {group: T14._returns_with_target(rng, target, -0.05, 0.05, rule) for group, target in zip(GROUPS, targets, strict=True)}

    made = {code: draw(spec[0]) for code, spec in MADE.items()}
    if conditional:
        made["H72"] = {group: [value + 0.0003 for value in made["H24"][group]] for group in GROUPS}
    made[cp.REGISTERED] = draw((0.97, 1.00, 1.03))
    for code in [*cp.RUNS, *(cp.CONDITIONAL if conditional else ())]:
        _write_run(root, code, cp.RUNS.get(code) or cp.CONDITIONAL[code][0], made[code], MADE[code][1], made)
    _write_run(root, cp.REGISTERED, cp.REGISTERED_RUN, made[cp.REGISTERED], 5.3, made)
    for code, run_id in cp.ORIGIN_RUNS.items():  # Phase 17 的四场（旧规则，只作起点）：只有入库汇总
        series = made["G2-0-registered"] if code == "G2-0" else made[code]
        (root / c9.DETAILS_DIR / run_id).mkdir(parents=True, exist_ok=True)
        summary = T17._summary(run_id, series, 5.3 if code == "G2-0" else MADE[code][1], deadband={"rule": "fixture"}, reused=None, suppressed=100)
        (root / c9.AI_DIR / run_id).mkdir(parents=True, exist_ok=True)
        (root / c9.AI_DIR / run_id / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    for code in BASELINE_SOURCE:  # 新基线四场的底稿快照（Phase 17 的旧规则：没有订单复核）
        run_id = f"p17_db_{cp.RUNS[code][7:]}"
        (root / c9.AI_DIR / run_id).mkdir(parents=True, exist_ok=True)
        (root / c9.AI_DIR / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump(_snapshot(run_id, code, old_rule=True), sort_keys=False), encoding="utf-8")
    return made


# ======================================================================================
# 五、合成入库树上的整份报告、拒绝路径、条件触发的 D 批、入口与落盘复现
# ======================================================================================
FIXED = datetime(2026, 12, 19, tzinfo=UTC)


@contextlib.contextmanager
def _fast_boot():
    """合成树上的检验不需要 10,000 次重采样：把登记的次数临时降到 400（其余常数不变），用完即还原。"""
    saved = cp.BOOT
    cp.BOOT = {**saved, "n_boot": 400}
    try:
        yield
    finally:
        cp.BOOT = saved


def _fakes(made: dict[str, dict[str, list[float]]]) -> tuple[Any, Any, Any]:
    """注入的本地事实：防空仓清单（降频 / 长跨度候选的总敞口与持仓占比更低）、信号统计、延迟估计。"""
    def code_of(run_id: str) -> str:
        return next(code for code, run in _run_of().items() if run == run_id)

    def facts(_folder: Path, run_id: str, _groups: Sequence[str]) -> dict[str, Any]:
        code = code_of(run_id)
        lowered = code in (*cp.FREQUENCY, *cp.CONDITIONAL, "H48", "H72")
        return {
            "median": {
                "avg_gross_exposure": 0.50 if lowered else 0.60, "holding_share": 0.70 if lowered else 0.80, "longest_flat_stretch_days": 3.0,
                "avg_holding_hours": 30.0, "median_holding_hours": 24.0, "net_per_traded": 0.001, "flat_days": 100.0, "n_episodes": 500,
                "sharpe": float(np.median([bt.sharpe_of(np.asarray(values)) for values in made[code].values()])),
            },
            "extra_median": {"n_opens": 400, "n_fills": 900, "one_way_scaled_multiple": 50.0, "turnover_scaled": 9.5},
            "review_median": {"n_review_compressed": 5, "n_review_cut": 1, "n_review_forced": 2},
        }

    def signals(_folder: Path, _run_id: str, _groups: Sequence[str]) -> dict[str, Any]:
        return {
            "median": {"day_to_day_rho": 0.6, "crossing_rate": 0.2, "mean_abs_signal": 0.0015, "entry_upcrossings": 1200, "entry_upcrossings_per_100_days": 3.2,
                       "n_days": 1918, "n_rows": 30000, "n_pairs": 1917},
            "quantiles": {q: 0.001 * k for k, q in enumerate(cp.QUANTILES)},
        }

    def delays(_run_id: str, _reference: str) -> dict[str, Any]:
        legs = {"delayed_entry": {"key": "delayed_entry", "n": 3, "pnl": -0.01}, "delayed_exit": {"key": "delayed_exit", "n": 2, "pnl": 0.004},
                "missed": {"key": "missed", "n": 1, "pnl": 0.002}, "opposite": {"key": "opposite", "n": 0, "pnl": 0.0}}
        return {group: {"n_reference": 10, "n_no_price": 0, **legs} for group in GROUPS}

    return facts, signals, delays


@pytest.fixture(scope="module")
def landed_p18(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], dict[str, Any], tuple[Any, Any, Any]]:
    root = tmp_path_factory.mktemp("p18_tree")
    with _fast_boot():
        made = _tree(root)
        fakes = _fakes(made)
        built = cp.build_p18_report(root, gate_1="passed", gate_1_note="fixture 通过", created_at=FIXED, facts=fakes[0], signals=fakes[1], delays=fakes[2])
    return root, made, built, fakes


def _rebuild(root: Path, fakes: tuple[Any, Any, Any], **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    with _fast_boot():
        return cp.build_p18_report(root, facts=fakes[0], signals=fakes[1], delays=fakes[2], **kwargs)


@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions_from_the_registered_runs(landed_p18) -> None:
    root, made, built, _ = landed_p18
    data, markdown = built["data"], built["markdown"]
    assert data["runs"] == cp.RUNS and data["conditional"] == {"status": "not_triggered", "runs": {}} and set(data["performance"]) == set(cp.RUNS)
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] and data["window"]["n_folds"] == 21 and data["recent"] == cp.RECENT
    assert list(data["bootstrap"]) == list(cp.CONTRASTS) and all(item["stable"]["code"] in ("stable", "recent_worse", "regression", "insufficient") for item in data["bootstrap"].values())
    main = data["bootstrap"]["M2-seq−C0-seq"]
    assert main["kind"] == "主比较" and main["full"]["sharpe"]["n_boot"] == 400 and main["full"]["sharpe"]["n_days"] == 1918 and main["recent"]["sharpe"]["n_days"] == 913
    assert main["full"]["sharpe"]["point"] == pytest.approx(data["performance"]["M2-seq"]["sharpe"]["median"] - data["performance"]["C0-seq"]["sharpe"]["median"], abs=1e-12)
    assert data["bootstrap"]["interaction"]["weights"] == {"M2-seq": 1.0, "M2": -1.0, "C0-seq": -1.0, "M0": 1.0}  # (M2-seq − M2) − (C0-seq − M0)
    for code, run_id in cp.RUNS.items():  # 绩效总览与入库汇总逐项对得上：毛盈亏 = 净盈亏 + 手续费；年化换手 = 12 × 月换手（三组 1.0 / 1.1 / 1.2 倍的中位）
        perf = data["performance"][code]
        assert perf["run_id"] == run_id and len(perf["sharpe"]["values"]) == 3 and abs(perf["gross"]["median"] - (perf["net"]["median"] + perf["fees"]["median"])) < 1e-12
        assert abs(perf["turnover"]["median"] - 12.0 * MADE[code][1] * 1.1) < 1e-9 and perf["n_opens"] == 400 and perf["turnover_scaled"] == 9.5
        assert perf["order_review"]["n_pre_breach"] == 13.0 and perf["order_review"]["n_eff_breach"] == 0.0 and set(perf["anti_flat"]) == {
            "avg_gross_exposure", "holding_share", "longest_flat_stretch_days", "avg_holding_hours", "median_holding_hours", "net_per_traded", "flat_days", "n_episodes",
        }
    review = data["promotion"]["review_list"]
    assert {"FR-2d", "FR-3d"} <= set(review["vs_new_baseline"]) and not {"M2-seq", "T256", "B-shuffle", "H48"} & set(review["vs_new_baseline"])  # 这四场换手超限
    assert set(data["promotion"]["candidates"]) == set(cp.CANDIDATES) and data["promotion"]["recent_era"] == cp.RECENT
    assert data["promotion"]["vs_new_baseline"]["run_id"] == "p18_or_g2_0" and data["promotion"]["vs_registered"]["run_id"] == "p13a_base"
    gates = data["promotion"]["candidates"]
    assert gates["FR-2d"]["vs_registered"]["gain"] == pytest.approx(gates["FR-2d"]["vs_registered"]["sharpe"] - data["promotion"]["vs_registered"]["sharpe"])
    assert gates["FR-2d"]["vs_new_baseline"]["gain"] == pytest.approx(gates["FR-2d"]["vs_new_baseline"]["sharpe"] - data["promotion"]["vs_new_baseline"]["sharpe"])
    assert data["bootstrap"]["interaction"]["full"]["sharpe"]["point"] == pytest.approx(  # (M2-seq − M2) − (C0-seq − M0)：四场同日期，点估计逐项相加
        (data["performance"]["M2-seq"]["sharpe"]["median"] - data["performance"]["M2"]["sharpe"]["median"])
        - (data["performance"]["C0-seq"]["sharpe"]["median"] - data["performance"]["M0"]["sharpe"]["median"]), abs=1e-12
    )
    assert data["correlation"]["complete"] and set(data["correlation"]["max_abs_median"]) == set(cp.RUNS)
    for code in cp.FREQUENCY:  # 降频回放：恒等式、按日历日类型的拆分、信号日 / 跳过日的天数
        item = data["frequency"][code]
        assert item["reference"] == "C0-seq" and item["reference_run_id"] == "p18_or_c0_seq" and item["shift"]["residual"] == 0.0
        assert item["shift"]["net"] == pytest.approx(item["shift"]["gross"] + item["shift"]["fees_relief"], abs=1e-12)
        split = item["split"]
        assert split["diff_all"] == pytest.approx(split["diff_signal_days"] + split["diff_skipped_days"], abs=1e-12) and split["signal_days"] + split["skipped_days"] == 1918
        assert split["signal_days"] == {"FR-2d": 959, "FR-2d-ph1": 959, "FR-3d": 640, "FR-3d-ph1": 639, "FR-3d-ph2": 639}[code]
        assert item["delay"]["n_reference"] == 30 and item["delay"]["delayed_entry"] == {"n": 3.0, "pnl": -0.01}
        group = item["shift_group"]  # 拆分各项取同一个集成组（净损益变化的跨组中位数所在的组）：中位数之间不可加，不能各项分别取
        assert item["split_group"] == group and group in GROUPS and set(item["groups"]) == set(GROUPS)
        assert item["shift"] == item["groups"][group]["shift"] and item["split"] == item["groups"][group]["split"]
        assert group == cp._pivot_group({g: {"net": item["groups"][g]["shift"]["net"]} for g in GROUPS}, "net", list(GROUPS))
        for key in cp.SHIFT_KEYS:
            assert item["shift_median"][key] == pytest.approx(ec._median_of([item["groups"][g]["shift"][key] for g in GROUPS]))
        for key in cp.SPLIT_KEYS:
            assert item["split_median"][key] == pytest.approx(ec._median_of([item["groups"][g]["split"][key] for g in GROUPS]))
        legs = {"delayed_entry": (3, -0.01), "delayed_exit": (2, 0.004), "missed": (1, 0.002), "opposite": (0, 0.0)}
        for key in cp.DELAY_KEYS:  # 延迟估计四项取同一组（合计为跨组中位数的组），并另存各项的跨组中位数
            assert item["delay"][key] == {"n": legs[key][0], "pnl": legs[key][1]}
            assert item["delay"]["median"][key] == pytest.approx({"n": legs[key][0], "pnl": legs[key][1]})
    assert data["risk"]["M2-seq"]["equal_risk"] is None and data["risk"]["M2-seq"]["reference"] == "C0-seq"
    assert data["risk"]["FR-2d"]["equal_risk"] is not None and data["risk"]["FR-2d"]["reference"] == "C0-seq" and data["risk"]["FR-2d"]["verdict"]["lower_exposure"]
    assert data["risk"]["H72"]["reference"] == "H24" and data["risk"]["H72"]["verdict"]["lower_exposure"] and data["risk"]["H72"]["equal_risk"]["median"]["n_days"] == 1918
    assert set(data["training"]) == {"M0", "M2", "C0-seq", *cp.TRAINING} and set(data["signals"]) == {"M0", "M2", "C0-seq", *cp.TRAINING}
    training = data["training"]
    assert training["C0-seq"]["fit_loss"] is None and training["M0"]["fit_loss"] is None and training["M2"]["fit_loss"]["median"] == pytest.approx(0.31)
    assert training["T256"]["updates_per_epoch"]["median"] == 44.0 and training["C0-seq"]["updates_per_epoch"]["median"] == 11.0 and training["M0"]["updates_per_epoch"]["median"] == 45.0
    assert training["M2-seq"]["schedule"] is None and training["M2-seq"]["updates_per_epoch"]["median"] == 11.0  # M2-seq 不设训练开关：步数取逐折的时间块数
    assert training["T256"]["schedule"] == {"sample_order": "time", "label_horizon_hours": None, "shuffle_chunks": False, "purge_hours": 24}
    assert training["B-shuffle"]["schedule"]["shuffle_chunks"] is True and training["H72"]["schedule"] == {"sample_order": "shuffle", "label_horizon_hours": 72, "shuffle_chunks": False, "purge_hours": 76}
    assert training["H72"]["label_coverage"]["fit"] == {"n": 9 * (21 * 11000 + 40 * 210), "n_labeled": 9 * (21 * 11000 + 40 * 210 - 21 * 9)}  # 9 个成员 × 21 折
    assert training["H72"]["signal"]["entry_upcrossings_per_100_days"] == 3.2 and training["H72"]["n_fits"] == 189 and training["H72"]["n_fits_per_group"] == 63  # 9 个成员 × 21 折；每组 3 × 21
    assert set(data["robustness"]) == set(cp.RUNS) and all(list(item["cost"]) == list(cp.TIER_LABELS) for item in data["robustness"].values())
    assert data["robustness"]["H24"]["cost"]["maker"]["sharpe"]["median"] == pytest.approx(data["performance"]["H24"]["sharpe"]["median"])
    assert data["origin"]["available"] and data["origin"]["all_match"] is False and set(data["origin"]["rows"]) == set(cp.ORIGIN_RUNS)
    assert data["origin"]["supplement"]["n_days"]["measured"] == 1918 and data["p2"]["status"] == "deferred" and data["caveats"] == list(cp.P18_CAVEATS)
    answers = data["answers"]
    assert set(answers) == {"schedule", "capacity", "frequency", "horizon", "gates", "ruling", "p2"}
    text = json.dumps(answers, ensure_ascii=False)
    assert "nan" not in text and "None" not in text and "**" not in text and "E:" not in text
    assert "保留条件七项（M2-seq 对 C0-seq）" in answers["schedule"] and "拟合段损失（最佳轮）0.3100 对 -" in answers["schedule"]
    assert "不触发" in answers["horizon"] and "不触发" in answers["ruling"] and answers["p2"].startswith("P2（原始 5 分钟序列 S0 / S1 / S2）：deferred")
    assert ("停止条件 2 生效" in answers["ruling"]) == (not main["stable"]["stable"]) and "仍只有换手未达标的候选" in answers["ruling"] and "T256" in answers["ruling"]
    assert ("进入复核名单" in answers["ruling"]) == bool(review["vs_registered"] or review["vs_new_baseline"])
    assert_tables_well_formed(markdown)
    for piece in ("## 0. 首页直答", "## 1. 全部场次", "## 2. 训练安排", "## 3. 预测跨度", "## 4. 主动调仓频率", "### 4.1 条件触发的交互对照", "## 5. G2 六项核心门槛",
                  "## 6. 稳健性复核", "## 7. 起点与方法核对", "## 8. 口径说明", "口径说明，请研发团队确认", "封存盲测集（2026-06-01 起）一个字节都没有读"):
        assert piece in markdown, piece
    assert "不触发：主比较 H72 − H24" in markdown and str(root) not in markdown and markdown.startswith(f"# {cp.STAGE}")
    for code in cp.RUNS:
        assert markdown.count(f"| {code} |") >= 6, code  # 总表、成本、相位、时代、崩盘、晋升或风险表里都有


@pytest.mark.slow
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p18, tmp_path: Path) -> None:
    root, _, _, fakes = landed_p18
    with pytest.raises(ValueError, match="gate_1 只能是"):
        _rebuild(root, fakes, gate_1="maybe")

    def broken_tree() -> Path:  # 每种破坏各用一份干净的拷贝
        target = tmp_path / f"broken{len(list(tmp_path.iterdir()))}"
        return Path(shutil.copytree(root, target))

    def edit(run_id: str, name: str, change: Any) -> Path:
        broken = broken_tree()
        path = broken / c9.AI_DIR / run_id / name
        document = yaml.safe_load(path.read_text(encoding="utf-8")) if name.endswith(".yaml") else json.loads(path.read_text(encoding="utf-8"))
        change(document)
        path.write_text(yaml.safe_dump(document, sort_keys=False) if name.endswith(".yaml") else json.dumps(document), encoding="utf-8")
        return broken

    broken = broken_tree()
    (broken / c9.AI_DIR / cp.RUNS["H48"] / "summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="缺少已入库汇总.*p18_h48"):
        _rebuild(broken, fakes, gate_1="passed")
    cases = [
        (cp.RUNS["FR-3d"], "summary.json", lambda s: s["order_review"]["base"]["g2"].__setitem__("n_eff_breach", 2), "仍有可避免的超限"),
        (cp.RUNS["FR-3d"], "summary.json", lambda s: s.__setitem__("order_review", None), "没有完整的订单复核登记块"),
        (cp.RUNS["B-shuffle"], "summary.json", lambda s: s["train_schedule"].__setitem__("shuffle_chunks", False), "训练安排登记与登记表不符"),
        (cp.RUNS["B-shuffle"], "summary.json", lambda s: s["runs"]["g1"]["training"]["members"]["42"][7].pop("train_schedule"), "逐折登记里没有训练安排"),
        (cp.RUNS["T256"], "config_snapshot.yaml", lambda s: s["config"]["model"]["params"].__setitem__("lr", 0.002), "差异不是登记的"),
        (cp.RUNS["FR-3d"], "summary.json", lambda s: s["reused_predictions_from"].__setitem__("run_id", cp.REGISTERED_RUN), "没有登记复用 p16_c0_seq"),
        (cp.RUNS["FR-2d"], "summary.json", lambda s: s["day_phase_sensitivity"]["g1"]["1"]["metrics"].__setitem__("sharpe", 9.0), "汇总里登记的相位 1 重放对不上"),
        (cp.REGISTERED_RUN, "summary.json", lambda s: s["window"].__setitem__("n_folds", 12), "样本外窗口 / 折数不一致"),
        (cp.RUNS["B-shuffle"], "summary.json", lambda s: s.pop("train_schedule"), "训练安排登记与登记表不符：None"),
        (cp.RUNS["M2-seq"], "summary.json", lambda s: s.update(train_schedule={"rule": "fixture", "sample_order": "shuffle", "label_horizon_hours": None,
                                                                              "shuffle_chunks": False, "purge_hours": 24, "units": {}}), "不应登记训练安排"),
    ]
    for run_id, name, change, message in cases:
        with pytest.raises(ValueError, match=message):
            _rebuild(edit(run_id, name, change), fakes, gate_1="passed")


@pytest.mark.slow
def test_origin_check_matches_the_brief_only_when_the_quoted_values_are_the_measured_ones(landed_p18, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _, built, fakes = landed_p18
    measured = built["data"]["origin"]
    assert measured["available"] and measured["all_match"] is False  # 合成树的读数当然不等于任务书引用值：如实记「不一致」，不报错
    keys = ("sharpe", "recent_sharpe", "turnover", "ann_return")
    assert all(row[key]["quoted"] == cp.ORIGIN_TABLE[code][k] for code, row in measured["rows"].items() for k, key in enumerate(keys))
    assert measured["supplement"]["point"]["quoted"] == cp.ORIGIN_SUPPLEMENT["point"] and measured["supplement"]["n_days"]["measured"] == 1918
    section = lambda text: text.split("## 7. 起点与方法核对")[1].split("## 8. 口径说明")[0]  # noqa: E731
    assert "存在不一致项" in section(built["markdown"]) and "（不一致）" in section(built["markdown"])
    table = {code: tuple(row[key]["measured"] for key in keys) for code, row in measured["rows"].items()}
    monkeypatch.setattr(cp, "ORIGIN_TABLE", table)
    monkeypatch.setattr(cp, "ORIGIN_SUPPLEMENT", {key: measured["supplement"][key]["measured"] for key in ("point", "ci_low", "ci_high", "n_days")})
    matched = _rebuild(root, fakes, gate_1="passed")
    assert matched["data"]["origin"]["all_match"] is True and "全部一致。" in section(matched["markdown"]) and "不一致" not in section(matched["markdown"])
    monkeypatch.setattr(cp, "ORIGIN_TABLE", {**table, "M0": (table["M0"][0] + 0.01, *table["M0"][1:])})  # 0.01 > 容差 0.0005
    data = _rebuild(root, fakes, gate_1="passed")["data"]
    assert data["origin"]["all_match"] is False and data["origin"]["rows"]["M0"]["sharpe"]["match"] is False and data["origin"]["rows"]["M0"]["turnover"]["match"] is True
    held = tmp_path / "held"
    (root / c9.DETAILS_DIR / cp.ORIGIN_RUNS["M2"]).rename(held)  # 缺本地逐日明细：如实记「无法核对」
    try:
        absent = _rebuild(root, fakes, gate_1="passed")
    finally:
        held.rename(root / c9.DETAILS_DIR / cp.ORIGIN_RUNS["M2"])
    assert absent["data"]["origin"] == {"available": False, "reason": "缺本地逐日明细：p17_db_m2", "rows": {}, "supplement": None, "all_match": None}
    assert "无法核对：缺本地逐日明细：p17_db_m2" in absent["markdown"]


@pytest.mark.slow
def test_conditional_batch_is_only_read_when_the_main_comparison_is_a_stable_gain(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path_factory.mktemp("p18_tree_triggered")
    with _fast_boot():
        made = _tree(root, conditional=True)
        fakes = _fakes(made)
        built = cp.build_p18_report(root, gate_1="passed", created_at=FIXED, facts=fakes[0], signals=fakes[1], delays=fakes[2])
    data, markdown = built["data"], built["markdown"]
    assert data["bootstrap"]["H72−H24"]["stable"] == {"label": "稳定改善", "code": "stable", "stable": True, "regression": False}
    assert data["conditional"] == {"status": "landed", "runs": {"FR-H24-3d": "p18_fr_h24_3d", "FR-H72-3d": "p18_fr_h72_3d"}}
    assert list(data["runs"]) == [*cp.RUNS, *cp.CONDITIONAL] and {"H72-3d−H24-3d", "H×F"} <= set(data["bootstrap"])
    assert data["bootstrap"]["H72-3d−H24-3d"]["kind"] == "登记对照（条件触发）" and data["bootstrap"]["H×F"]["weights"] == {"FR-H72-3d": 1.0, "FR-H24-3d": -1.0, "H72": -1.0, "H24": 1.0}
    assert data["frequency"]["FR-H72-3d"]["reference"] == "H72" and data["frequency"]["FR-H24-3d"]["reference"] == "H24"
    assert data["risk"]["FR-H24-3d"]["reference"] == "H24" and set(data["robustness"]) == set(data["runs"]) and set(data["performance"]) == set(data["runs"])
    assert "已按登记补做" in data["answers"]["ruling"] and "条件触发的 D 批（H72 − H24 是稳定改善" in data["answers"]["horizon"]
    assert "触发条件成立" in markdown and "| H72 | 每 3 日 | FR-H72-3d |" in markdown and "| H24 | 日频 | H24 |" in markdown and "不触发" not in markdown
    assert_tables_well_formed(markdown)
    text = json.dumps(data["answers"], ensure_ascii=False)
    assert "nan" not in text and "None" not in text and "**" not in text
    monkeypatch.setattr(cp, "stable_gain", lambda full, recent: {"label": "证据不足（区间跨 0）", "code": "insufficient", "stable": False, "regression": False})
    with _fast_boot(), pytest.raises(ValueError, match="不该做，却发现入库汇总"):  # 条件不成立却有 D 批的入库汇总
        cp.build_p18_report(root, gate_1="passed", created_at=FIXED, facts=fakes[0], signals=fakes[1], delays=fakes[2])
    monkeypatch.undo()
    tampered = tmp_path_factory.mktemp("p18_tree_tampered")  # 零重训回放的训练安排登记必须与预测来源完全相同（逐折登记是原样照录，没有任何新拟合）
    shutil.copytree(root, tampered, dirs_exist_ok=True)
    path = tampered / c9.AI_DIR / cp.CONDITIONAL["FR-H24-3d"][0] / "summary.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["train_schedule"]["units"]["g1"]["n_fits"] = 0
    path.write_text(json.dumps(document), encoding="utf-8")
    with _fast_boot(), pytest.raises(ValueError, match="必须与预测来源"):
        cp.build_p18_report(tampered, gate_1="passed", created_at=FIXED, facts=fakes[0], signals=fakes[1], delays=fakes[2])
    (root / c9.AI_DIR / cp.CONDITIONAL["FR-H24-3d"][0] / "summary.json").unlink()  # 触发了却没跑齐
    with _fast_boot(), pytest.raises(FileNotFoundError, match="D 批必须齐全"):
        cp.build_p18_report(root, gate_1="passed", created_at=FIXED, facts=fakes[0], signals=fakes[1], delays=fakes[2])


@pytest.mark.slow
def test_compare_phase18_cli_writes_the_report_under_the_registered_folder(landed_p18, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    root, _, _, fakes = landed_p18
    monkeypatch.setattr(cp, "local_facts", fakes[0])  # 合成树上没有本地账本 / 预测 / 稠密面板：三处本地读取走注入的结果
    monkeypatch.setattr(cp, "signal_groups", fakes[1])
    monkeypatch.setattr(cp, "make_delay_loader", lambda _root, _models: fakes[2])
    with _fast_boot():
        assert cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "fixture 通过"]) == 0
        printed = capsys.readouterr().out.replace("\\", "/")
        assert f"{str(root / cp.OUT_DIR / cp.REPORT).replace(chr(92), '/')}.md" in printed
        for piece in ("① 哪种训练安排值得保留：", "② 扩容是否有增量：", "③ 降低调仓频率：", "③ 拉长预测周期：", "④ 是否有候选通过六项：", "下一步裁决：",
                      "P2（原始 5 分钟序列 S0 / S1 / S2）：deferred"):  # 答案句自带前缀，入口不再另加「P2：」
            assert piece in printed, piece
        assert "P2：P2（" not in printed
        with pytest.raises(SystemExit):
            cli(["--gate-1", "maybe"])
        landed = json.loads((root / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
        assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["runs"] == cp.RUNS
        assert (root / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8").startswith(f"# {cp.STAGE}")
        _assert_landed_p18_rebuild_matches(root, fakes)  # 落盘复现断言先在合成入库树上演练一遍


def _assert_landed_p18_rebuild_matches(root: Path, fakes: tuple[Any, Any, Any] | None = None) -> None:
    """入库复现断言（真实入库树与合成入库树共用同一份）：重建的 JSON 除生成时间外逐键相同，Markdown 逐字节相同。
    真实入库树上要读本地账本、成交明细与组级预测，并把稠密面板装一次（约两三分钟）。"""
    landed = json.loads((root / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    if fakes is not None:
        rebuilt = _rebuild(root, fakes, gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"], created_at=datetime.fromisoformat(landed["created_at"]))
    else:
        rebuilt = cp.build_p18_report(root, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"])
    assert json.loads(json.dumps(ar.jsonable(rebuilt["data"]), ensure_ascii=False)) == landed
    assert (root / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8") == rebuilt["markdown"]
    assert_tables_well_formed(rebuilt["markdown"]) and "E:" not in rebuilt["markdown"]


@pytest.mark.skipif(
    not ((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists() and all(
        (REPO_ROOT / c9.DETAILS_DIR / run_id / "fills_base_g1.csv").exists() and (REPO_ROOT / c9.DETAILS_DIR / run_id / "predictions_g1.parquet").exists()
        for run_id in cp.RUNS.values()
    )),
    reason="阶段十八 P1 的实验报告尚未入库，或本地没有十五场运行的基准档明细与组级预测（不入库的明细）",
)
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_p18_report_is_reproduced_from_the_landed_runs() -> None:
    _assert_landed_p18_rebuild_matches(REPO_ROOT)
