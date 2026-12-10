"""报告新增指标（docs/PHASE3_STF_SPEC.md 0.3）：``realized_btc_beta``、与 BTC 日收益的相关系数、五组分层中位数年化收益。

期望值全部用独立的算术（纯 Python 循环 + ``numpy.polyfit`` / ``corrcoef``）推出，不借助被测模块的中间结果。
"""
from __future__ import annotations

import copy
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from src.config import REPO_ROOT, UTC, load_config
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.judge.metrics import periods_per_year
from src.pipeline import btc_exposure, quantile_median_summary, run_phase1

H1, H8, H24 = (dt.timedelta(hours=h) for h in (1, 8, 24))
T0 = dt.datetime(2024, 1, 2, tzinfo=UTC)  # 2024-01-02 00:00 UTC


def ledger_frame(rows: list[tuple[dt.datetime, float, float]]) -> pl.DataFrame:
    """``(入账时刻, 基准成本档净值, 该截面调仓后的敞口)`` → :func:`btc_exposure` 用到的账本列。"""
    return pl.DataFrame(
        rows,
        schema={"timestamp": pl.Datetime("ms", "UTC"), "nav": pl.Float64, "gross_exposure": pl.Float64},
        orient="row",
    )


def btc_frame(opens: dict[dt.datetime, float]) -> pl.DataFrame:
    return pl.DataFrame(
        sorted(opens.items()), schema={"timestamp": pl.Datetime("ms", "UTC"), "open": pl.Float64}, orient="row"
    )


def ols(x: list[float], y: list[float]) -> tuple[float, float]:
    """独立的 OLS：(斜率, 皮尔逊相关系数)。"""
    return float(np.polyfit(x, y, 1)[0]), float(np.corrcoef(x, y)[0, 1])


class TestBtcExposure:
    # 24H 调仓、00:00 UTC 相位：账本在 ts 入账的是 (ts − 24h + 1h, ts + 1h] 的持仓损益
    LEDGER = ledger_frame(
        [
            (T0, 1.00, 1.0),  # 首个截面：从空仓建仓，入账 0
            (T0 + H24, 1.02, 1.0),
            (T0 + 2 * H24, 0.99, 1.0),
            (T0 + 3 * H24, 1.05, 1.0),
            (T0 + 4 * H24, 1.05, 0.0),  # 最后一期的入账
        ]
    )
    # BTC 在各窗口两端（01:00 UTC，即建仓 / 平仓那根 K 线的开盘时刻）的开盘价
    OPENS = {T0 + h * H1: p for h, p in [(1, 100.0), (25, 101.0), (49, 99.0), (73, 105.0), (97, 106.0)]}

    def test_slope_and_correlation_use_the_exact_clock_window(self):
        got = btc_exposure(self.LEDGER, btc_frame(self.OPENS), 24)
        portfolio = [1.02 / 1.00 - 1, 0.99 / 1.02 - 1, 1.05 / 0.99 - 1, 1.05 / 1.05 - 1]
        btc = [101 / 100 - 1, 99 / 101 - 1, 105 / 99 - 1, 106 / 105 - 1]
        beta, corr = ols(btc, portfolio)
        assert got == {
            "realized_btc_beta": pytest.approx(beta, rel=1e-12),
            "btc_daily_return_correlation": pytest.approx(corr, rel=1e-12),
            "n_btc_days": 4,  # 建仓前入账的 0 不参与
        }
        assert beta != pytest.approx(0.0, abs=1e-3) and got["realized_btc_beta"] > 0

    def test_day_boundary_prices_are_never_used(self):
        """在每个 UTC 日边界 00:00 放上离谱的“诱饵”价：若实现误用日收盘价，斜率会完全不同。"""
        decoys = {T0 + i * H24: 50.0 * (i + 1) ** 3 for i in range(6)}
        assert btc_exposure(self.LEDGER, btc_frame({**self.OPENS, **decoys}), 24) == btc_exposure(
            self.LEDGER, btc_frame(self.OPENS), 24
        )

    def test_flat_period_is_excluded(self):
        # 第二个截面调仓后清仓：下一行入账的 0 来自空仓，与市场无关 → 该日不参与回归
        ledger = ledger_frame(
            [(T0, 1.00, 1.0), (T0 + H24, 1.02, 0.0), (T0 + 2 * H24, 1.02, 1.0), (T0 + 3 * H24, 1.04, 0.0)]
        )
        opens = {T0 + h * H1: p for h, p in [(1, 100.0), (25, 101.0), (49, 103.0), (73, 105.0)]}
        got = btc_exposure(ledger, btc_frame(opens), 24)
        beta, corr = ols([101 / 100 - 1, 105 / 103 - 1], [1.02 / 1.00 - 1, 1.04 / 1.02 - 1])
        assert got == {"realized_btc_beta": pytest.approx(beta, rel=1e-12), "btc_daily_return_correlation": pytest.approx(corr), "n_btc_days": 2}

    def test_day_without_both_btc_bars_is_excluded(self):
        opens = dict(self.OPENS)
        del opens[T0 + 49 * H1]  # 01-04 01:00 那根 BTC K 线缺失：它既是 01-04 的平仓端，又是 01-05 的建仓端
        got = btc_exposure(self.LEDGER, btc_frame(opens), 24)
        assert got["n_btc_days"] == 2  # 只剩 01-03 与 01-06
        beta, corr = ols([101 / 100 - 1, 106 / 105 - 1], [1.02 / 1.00 - 1, 0.0])
        assert got["realized_btc_beta"] == pytest.approx(beta, rel=1e-12)

    def test_multi_row_days_span_first_entry_to_last_exit(self):
        """8H 调仓：一天三行入账，窗口从当日首个有效入账区间的建仓时刻到末个入账区间的平仓时刻。"""
        ledger = ledger_frame(
            [
                (T0 - H8, 1.00, 1.0),  # 前一日 16:00：首个截面
                (T0, 1.01, 1.0),  # 00:00：(前一日的 17:00, 当日 01:00]
                (T0 + H8, 1.03, 1.0),  # 08:00
                (T0 + 2 * H8, 1.02, 1.0),  # 16:00：当日最后一行 → 当日窗口 = (前一日 17:00, 当日 17:00]
                (T0 + 3 * H8, 1.04, 0.0),  # 末行
            ]
        )
        opens = {T0 - H8 + H1: 100.0, T0 + 2 * H8 + H1: 102.0, T0 + 3 * H8 + H1: 104.0}
        got = btc_exposure(ledger, btc_frame(opens), 8)
        beta, corr = ols([102 / 100 - 1, 104 / 102 - 1], [1.02 / 1.00 - 1, 1.04 / 1.02 - 1])
        assert got == {"realized_btc_beta": pytest.approx(beta, rel=1e-12), "btc_daily_return_correlation": pytest.approx(corr), "n_btc_days": 2}

    def test_missing_inputs_give_none(self):
        for ledger, btc in ((self.LEDGER, btc_frame({})), (ledger_frame([]), btc_frame(self.OPENS))):
            assert btc_exposure(ledger, btc, 24) == {"realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0}


class TestQuantileMedianSummary:
    STAMPS = [T0, T0 + H24]
    # 两个截面、各 5 组；第 2 个截面的极端值把 G3 的均值拉高，但中位数不受影响
    QUANTILES = pl.DataFrame(
        [(ts, g, ret, 0.0) for ts, rets in zip(STAMPS, ([0.01, 0.02, 0.03, 0.04, 0.05], [0.02, 0.03, 1.00, 0.06, 0.08]), strict=True) for g, ret in enumerate(rets, 1)],
        schema={"timestamp": pl.Datetime("ms", "UTC"), "group": pl.Int32, "ret": pl.Float64, "cs_mean": pl.Float64},
        orient="row",
    )

    def test_median_and_spread(self):
        ppy = 1095.0
        got = quantile_median_summary(self.QUANTILES, ppy)
        assert got["median_ann_return"] == pytest.approx([0.015 * ppy, 0.025 * ppy, 0.515 * ppy, 0.05 * ppy, 0.065 * ppy])
        assert got["median_ann_return"][2] > max(got["median_ann_return"]) - 1e-9  # G3 的中位数确实被极端值抬高
        # 逐截面多空价差：0.05 − 0.01 = 0.04、0.08 − 0.02 = 0.06 → 中位数 0.05
        assert got["spread_median_ann_return"] == pytest.approx(0.05 * ppy)

    def test_spread_is_not_the_difference_of_medians(self):
        # 三个截面的 (G1, G5)：(1%, 5%)、(2%, 12%)、(4%, 10%) → G1 中位数 2%、G5 中位数 10%（相差 8%）；
        # 逐截面价差 4%、10%、6% → 中位数 6%。两者不相等，所以表里另列一列。
        quantiles = pl.DataFrame(
            [(T0 + i * H24, g, ret, 0.0) for i, (low, high) in enumerate([(0.01, 0.05), (0.02, 0.12), (0.04, 0.10)]) for g, ret in ((1, low), (5, high))],
            schema={"timestamp": pl.Datetime("ms", "UTC"), "group": pl.Int32, "ret": pl.Float64, "cs_mean": pl.Float64},
            orient="row",
        )
        got = quantile_median_summary(quantiles, 1095.0)
        assert got["median_ann_return"] == pytest.approx([0.02 * 1095.0, 0.10 * 1095.0])
        assert got["spread_median_ann_return"] == pytest.approx(0.06 * 1095.0)
        assert got["spread_median_ann_return"] != pytest.approx(got["median_ann_return"][1] - got["median_ann_return"][0])

    def test_empty(self):
        assert quantile_median_summary(self.QUANTILES.head(0), 1095.0) == {"median_ann_return": [], "spread_median_ann_return": None}


# --------------------------------------------------------------------------------------
# 进入阶段一报告：summary.json / summary.md 的新增项，且能从落盘明细独立复算
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("report_metrics")
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "phase1_baseline.yaml"))
    cfg["judge"]["splitter"]["train_months"] = 3
    cfg["model"]["n_estimators"] = 20
    cfg["run"]["output_dir"] = str(out / "outputs")
    cfg["run"]["reports_dir"] = str(out / "reports")
    panel = make_synthetic_panel(n_symbols=30, n_hours=24 * 170, seed=3)
    summary = run_phase1(cfg, offsets=[0], run_id="metrics", panel=panel, smoke=True)
    return summary, out / "outputs" / "metrics", panel


class TestPhase1Report:
    def test_markdown_keeps_eight_sections_and_adds_two_subtables(self, report):
        _, folder, _ = report
        lines = (folder / "summary.md").read_text(encoding="utf-8").split("\n")
        assert sum(line.startswith("## ") for line in lines) == 8  # 新表都是三级标题，不新增小节
        for section, sub in (
            ("## 样本外表现", "### 市场暴露：样本外组合日收益对 BTC 日收益（基准成本档）"),
            ("## 5 组分层年化收益", "### 5 组分层中位数年化收益与 G5−G1 多空价差（未扣成本）"),
        ):
            start = next(i for i, line in enumerate(lines) if line.startswith(section))
            end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
            assert start < lines.index(sub) < end  # 挂在对应小节之下

    def test_beta_is_recomputed_from_the_written_ledger_and_panel(self, report):
        summary, folder, panel = report
        metrics = summary["results"]["offset_0"]["metrics"]
        freq = summary["freq_hours"]
        assert metrics["n_btc_days"] > 50  # 样本外约 80 天（合成面板 170 天，前 3 个月训练）
        ledger = pl.read_csv(folder / "offset_0" / "ledger.csv", try_parse_dates=True)
        btc = {
            ts: open_
            for ts, open_ in panel.filter(pl.col("symbol") == BTC_SYMBOL).select("timestamp", "open").iter_rows()
        }
        assert len(btc) == 24 * 170

        days: dict[dt.date, dict] = {}
        previous_exposure = None
        for row in ledger.iter_rows(named=True):
            ts, day = row["timestamp"], row["timestamp"].date()
            entry = days.setdefault(day, {"nav": None, "first": None, "last": None})
            entry["nav"], entry["last"] = row["nav"], ts
            if entry["first"] is None and previous_exposure is not None and previous_exposure > 0:
                entry["first"] = ts  # 当日首个“入账的是真实持仓损益”的行
            previous_exposure = row["gross_exposure"]
        x, y = [], []
        previous_nav = None
        for day in sorted(days):
            entry = days[day]
            y.append(entry["nav"] - 1.0 if previous_nav is None else entry["nav"] / previous_nav - 1.0)
            previous_nav = entry["nav"]
            first, last = entry["first"] - dt.timedelta(hours=freq) + H1, entry["last"] + H1
            if first in btc and last in btc:
                x.append(btc[last] / btc[first] - 1.0)
        beta, corr = ols(x, y)
        assert len(x) == metrics["n_btc_days"]
        assert metrics["realized_btc_beta"] == pytest.approx(beta, rel=1e-9)
        assert metrics["btc_daily_return_correlation"] == pytest.approx(corr, rel=1e-9)

    def test_medians_are_recomputed_from_the_written_predictions(self, report):
        summary, folder, _ = report
        metrics = summary["results"]["offset_0"]["metrics"]
        ppy = periods_per_year(summary["freq_hours"])
        oos = pl.read_parquet(folder / "offset_0" / "oos_predictions.parquet")
        for prefix, target in (("", "fwd_ret"), ("net_", "net")):
            frame = oos.filter(pl.col("fwd_ret").is_finite() & pl.col("funding_hold").is_finite())
            frame = frame.with_columns(
                (pl.col("fwd_ret") - pl.col("funding_hold")).alias("net"),
                _r=pl.col("score").rank(method="average").over("timestamp"),
                _n=pl.col("score").count().over("timestamp"),
            ).with_columns(group=(5.0 * pl.col("_r") / pl.col("_n")).ceil().clip(1, 5).cast(pl.Int32))
            per_section = frame.group_by("timestamp", "group").agg(pl.col(target).mean().alias("ret")).sort("group")
            medians = [float(np.median(part["ret"].to_numpy())) * ppy for _, part in per_section.group_by("group", maintain_order=True)]
            wide = per_section.pivot(values="ret", index="timestamp", on="group").sort("timestamp")
            spread = float(np.median((wide["5"] - wide["1"]).to_numpy())) * ppy
            assert metrics[f"{prefix}quantile_median_ann_return"] == pytest.approx(medians, rel=1e-9)
            assert metrics[f"{prefix}long_short_spread_median_ann_return"] == pytest.approx(spread, rel=1e-9)

    def test_summary_json_files_are_written(self, report):
        _, folder, _ = report
        written = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        metrics = written["results"]["offset_0"]["metrics"]
        for key in (
            "realized_btc_beta", "btc_daily_return_correlation", "n_btc_days",
            "quantile_median_ann_return", "long_short_spread_median_ann_return",
            "net_quantile_median_ann_return", "net_long_short_spread_median_ann_return",
        ):
            assert key in metrics, key
        assert len(metrics["quantile_median_ann_return"]) == len(metrics["net_quantile_median_ann_return"]) == 5
