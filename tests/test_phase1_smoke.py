"""端到端冒烟测试：合成面板 → 18 因子 → 裁判层 → 滚动训练 → 多空组合 → 扣费账本 → 指标与报告。

合成数据里的收益数字没有金融含义；这里验证的是流程、口径与账务在整条链路上自洽：
样本外预测只落在测试窗内、训练窗与测试窗之间有隔离期、账本逐期等于“标的收益 − 资金费率 − 成本 × 换手”、
以及篡改未来数据不会改变此前任何一个测试月的预测。全程不访问网络、不读取本地面板。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from src.config import DEFAULT_CONFIG_PATH, REPO_ROOT, UTC, load_config
from src.data.synthetic import make_synthetic_panel
from src.judge.metrics import periods_per_year, performance_metrics
from src.pipeline import (
    backtest_predictions,
    build_samples,
    factor_ic_table,
    fit_eval_window,
    load_phase1_params,
    prepare_panel,
    previous_month_end,
    run_phase1,
    walk_forward,
)

N_DAYS = 200  # 2024-01-01 起约 6.5 个自然月；训练窗 3 个月 → 4 个测试月（4–7 月）
OFFSETS = [0, 4]
H8 = dt.timedelta(hours=8)


def _smoke_config() -> dict:
    """基线配置的缩小版：训练窗 3 个月、30 棵树，只求快速跑通全流程。"""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg["judge"]["splitter"].update(train_months=3)
    cfg["model"]["n_estimators"] = 30
    return cfg


@pytest.fixture(scope="module")
def world():
    """一次构建：参数、逐合约历史、因子，以及两个调仓相位的样本、滚动训练结果与账本。"""
    cfg = _smoke_config()
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * N_DAYS, seed=7)
    params = fit_eval_window(
        panel,
        replace(
            load_phase1_params(cfg, offsets=OFFSETS, run_id="smoke"),
            eval_start=panel["timestamp"].min(),
            eval_end=panel["timestamp"].max(),
        ),
    )
    history, factors = prepare_panel(panel, params)
    runs = {}
    for offset in OFFSETS:
        samples = build_samples(history, factors, params, offset)
        wf = walk_forward(samples, params)
        targets, backtest = backtest_predictions(wf.oos, params, offset)
        runs[offset] = SimpleNamespace(samples=samples, wf=wf, targets=targets, backtest=backtest)
    return SimpleNamespace(cfg=cfg, panel=panel, params=params, history=history, factors=factors, runs=runs)


@pytest.fixture(scope="module")
def report(world, tmp_path_factory):
    """完整入口（含落盘）的冒烟运行：汇总目录同样指到临时目录，测试绝不写进仓库的 reports/。"""
    out_dir = tmp_path_factory.mktemp("phase1_smoke")
    cfg = copy.deepcopy(world.cfg)
    cfg["run"]["output_dir"] = str(out_dir / "outputs")
    cfg["run"]["reports_dir"] = str(out_dir / "reports")
    summary = run_phase1(cfg, offsets=OFFSETS, run_id="smoke", panel=world.panel, smoke=True)
    return summary, out_dir / "outputs" / "smoke", cfg


# --------------------------------------------------------------------------------------
# 样本与切分
# --------------------------------------------------------------------------------------
class TestSamples:
    def test_only_rebalance_cross_sections_of_tradable_symbols(self, world):
        p = world.params
        for offset, run in world.runs.items():
            samples = run.samples
            assert ((samples["timestamp"].dt.hour() % p.freq_hours) == offset).all()
            assert samples["timestamp"].min() >= p.eval_start and samples["timestamp"].max() <= p.eval_end
            assert samples["tradable"].all()
            assert samples.select("timestamp", "symbol").unique().height == samples.height  # 截面内无重复合约
            # 上市满 30 天才可能入池：首个样本不早于面板起点 + 720h
            assert samples["timestamp"].min() >= world.panel["timestamp"].min() + dt.timedelta(hours=p.universe.min_list_bars)
            # 币池规模不超过 top_n
            assert samples.group_by("timestamp").len()["len"].max() <= p.universe.top_n

    def test_factors_are_standardized_within_each_cross_section(self, world):
        names = list(world.params.factor_names)
        for run in world.runs.values():
            assert set(names) <= set(run.samples.columns)
            assert np.isfinite(run.samples.select(names).to_numpy()).all()  # 缺失已填 0
            # Rank-ZScore 在每个截面内均值为 0（填 0 不改变均值）
            means = (
                run.samples.select(names + ["timestamp"]).group_by("timestamp").mean().drop("timestamp").to_numpy()
            )
            assert np.abs(means).max() < 1e-9

    def test_label_is_rank_normalized_in_minus_one_plus_one(self, world):
        for run in world.runs.values():
            samples = run.samples.filter(pl.col("label").is_not_null())
            assert samples["label"].abs().max() < 1.0
            means = samples.group_by("timestamp").agg(pl.col("label").mean().alias("m"))["m"]
            assert np.abs(means.to_numpy()).max() < 1e-9  # 截面均值恒为 0


class TestWalkForward:
    def test_folds_are_purged_and_consecutive(self, world):
        p = world.params
        for run in world.runs.values():
            folds = run.wf.folds
            assert folds.height >= 3
            assert (folds["n_train"] > 0).all() and (folds["n_test"] > 0).all()
            # 隔离期：训练窗右端 + embargo = 测试窗起点，且 embargo >= 持有期
            assert (
                folds["train_end"] + dt.timedelta(hours=p.splitter.embargo_hours) == folds["test_start"]
            ).all()
            assert p.splitter.embargo_hours >= p.label.hold_hours
            # 测试窗逐月相邻、互不重叠
            starts, ends = folds["test_start"].to_list(), folds["test_end"].to_list()
            assert starts[1:] == ends[:-1]
            # 训练窗 = 整 train_months 个自然月
            train_months = [
                (ts.year * 12 + ts.month) - (tr.year * 12 + tr.month)
                for tr, ts in zip(folds["train_start"].to_list(), starts)
            ]
            assert train_months == [p.splitter.train_months] * folds.height

    def test_oos_covers_each_test_cross_section_exactly_once(self, world):
        for run in world.runs.values():
            oos, folds = run.wf.oos, run.wf.folds
            first_test, last_test = folds["test_start"].min(), folds["test_end"].max()
            assert oos["timestamp"].min() >= first_test and oos["timestamp"].max() < last_test
            assert oos.select("timestamp", "symbol").unique().height == oos.height  # 测试窗不重叠
            expected = run.samples.filter((pl.col("timestamp") >= first_test) & (pl.col("timestamp") < last_test))
            assert_frame_equal(
                oos.select("timestamp", "symbol").sort(["timestamp", "symbol"]),
                expected.select("timestamp", "symbol").sort(["timestamp", "symbol"]),
                check_exact=True,
            )

    def test_scores_point_the_right_way(self, world):
        for run in world.runs.values():
            ic = run.wf.oos.group_by("timestamp").agg(pl.corr("score", "label", method="spearman").alias("ic"))["ic"]
            assert ic.mean() > 0.05  # 合成数据里有可学习的均值回复信号（逐截面 RankIC）

    def test_same_samples_give_same_predictions(self, world):
        for offset, run in world.runs.items():
            again = walk_forward(run.samples, world.params)
            np.testing.assert_array_equal(again.oos["score"].to_numpy(), run.wf.oos["score"].to_numpy())
            assert_frame_equal(again.folds.drop("elapsed_sec"), run.wf.folds.drop("elapsed_sec"), check_exact=True)


# --------------------------------------------------------------------------------------
# 组合与账本
# --------------------------------------------------------------------------------------
class TestLedger:
    def test_ledger_is_exactly_gross_minus_funding_minus_cost(self, world):
        fee = world.params.cost.fee_one_way
        for offset, run in world.runs.items():
            ledger = run.backtest.ledger
            assert np.allclose(
                ledger["net_ret"].to_numpy(),
                (ledger["gross_ret"] - ledger["funding_ret"] - fee * ledger["turnover"]).to_numpy(),
                rtol=0, atol=1e-15,
            )
            nav = np.cumprod(1.0 + ledger["net_ret"].to_numpy())
            np.testing.assert_allclose(ledger["nav"].to_numpy(), nav, rtol=1e-12)
            # 合成面板没有空截面：每个样本外截面都调仓，账本逐期相邻，末行是最后一期的入账
            stamps = ledger["timestamp"].to_list()
            assert all(b - a == H8 for a, b in zip(stamps, stamps[1:]))
            assert ledger["rebalanced"].to_list() == run.targets.log["rebalanced"].to_list() + [False]
            assert run.targets.log["rebalanced"].all()
            assert ledger["rebalanced"].sum() == run.wf.oos["timestamp"].n_unique()
            assert stamps[-1] == run.wf.oos["timestamp"].max() + H8
            # 评估终点给最后一个截面留出了完整的标签区间（t+1+H）
            assert world.params.eval_end == world.panel["timestamp"].max() - dt.timedelta(hours=world.params.label.horizon_hours)
            assert run.wf.oos["timestamp"].max() <= world.params.eval_end

    def test_weights_are_dollar_neutral_and_bounded(self, world):
        p = world.params.portfolio
        for run in world.runs.values():
            weights = run.targets.weights
            assert (weights["weight"].abs() > 0).all()
            per_ts = weights.group_by("timestamp").agg(
                pl.col("weight").filter(pl.col("side") == 1).sum().alias("long"),
                pl.col("weight").filter(pl.col("side") == -1).sum().alias("short"),
                (pl.col("side") == 1).sum().alias("n_long"),
                (pl.col("side") == -1).sum().alias("n_short"),
            )
            np.testing.assert_allclose(per_ts["long"].to_numpy(), p.long_gross, rtol=1e-12)
            np.testing.assert_allclose(per_ts["short"].to_numpy(), -p.short_gross, rtol=1e-12)
            assert (per_ts["n_long"] <= p.k).all() and (per_ts["n_short"] <= p.k).all()
            # 只持有当期可执行的合约，且多空不重叠
            joined = weights.join(run.wf.oos, on=["timestamp", "symbol"], how="left")
            assert joined["exec_ok"].all() and joined["weight"].is_not_null().all()
            longs = weights.filter(pl.col("side") == 1).select("timestamp", "symbol")
            shorts = weights.filter(pl.col("side") == -1).select("timestamp", "symbol")
            assert longs.join(shorts, on=["timestamp", "symbol"], how="inner").height == 0

    def test_first_cross_section_holds_top_and_bottom_k(self, world):
        k = world.params.portfolio.k
        for run in world.runs.values():
            first = run.wf.oos["timestamp"].min()
            ranked = run.wf.oos.filter((pl.col("timestamp") == first) & pl.col("exec_ok"))
            ranked = ranked.sort(["score", "symbol"], descending=[True, False])["symbol"].to_list()
            held = run.targets.weights.filter(pl.col("timestamp") == first)
            assert set(held.filter(pl.col("side") == 1)["symbol"].to_list()) == set(ranked[:k])
            assert set(held.filter(pl.col("side") == -1)["symbol"].to_list()) == set(ranked[-k:])

    def test_turnover_uses_drifted_weights(self, world):
        """换手 = Σ|w_t − w_drift_{t−1}|：第二期的换手应小于“全部推倒重来”的 2×总名义。"""
        for run in world.runs.values():
            ledger = run.backtest.ledger
            assert ledger["turnover"][0] == pytest.approx(1.0)  # 首期从空仓建仓
            assert (ledger["turnover"][1:] < 2.0 + 1e-12).all()

    def test_higher_cost_never_helps(self, world):
        for run in world.runs.values():
            stress = run.backtest.ledger
            ppy = periods_per_year(world.params.freq_hours)
            sharpes = [
                performance_metrics(
                    stress["gross_ret"] - stress["funding_ret"] - c * stress["turnover"], ppy
                )["sharpe"]
                for c in sorted(run.backtest.nav)
            ]
            assert sharpes == sorted(sharpes, reverse=True)
            assert sorted(run.backtest.nav) == [0.0005, 0.0008, 0.001, 0.0015]


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
class TestReport:
    FILES = {
        "oos_predictions.parquet", "ledger.csv", "nav.csv", "portfolio_weights.csv", "portfolio_log.csv",
        "folds.csv", "feature_importance.csv", "quantile_returns.csv", "quantile_summary.csv", "stress_test.csv",
        "single_factor_ic.csv", "yearly.csv",
    }

    def test_report_files_are_written(self, report):
        summary, folder, cfg = report
        assert {p.name for p in folder.iterdir()} == {"config_snapshot.yaml", "summary.json", "summary.md", "offset_0", "offset_4"}
        for offset in OFFSETS:
            assert {p.name for p in (folder / f"offset_{offset}").iterdir()} == self.FILES
        # 冒烟结果的指标没有实际意义：只留在不入库的 outputs/，不写进入库的汇总目录
        assert summary["output_dir"] == str(folder) and "report_dir" not in summary
        assert not (Path(cfg["run"]["reports_dir"])).exists()

    def test_real_run_writes_only_summary_files_into_the_tracked_reports_dir(self, world, tmp_path):
        cfg = copy.deepcopy(world.cfg)
        cfg["run"]["output_dir"] = str(tmp_path / "outputs")
        cfg["run"]["reports_dir"] = str(tmp_path / "reports")
        summary = run_phase1(cfg, offsets=[0], run_id="unit", panel=world.panel)  # 非 smoke：按正式运行的落盘规则
        tracked = tmp_path / "reports" / "unit"
        assert summary["report_dir"] == str(tracked) and summary["smoke"] is False
        assert {p.name for p in tracked.iterdir()} == {"summary.md", "summary.json", "config_snapshot.yaml"}
        assert "调用方传入的内存面板" in summary["data"]["source"]
        # 入库的汇总与 outputs/ 里的汇总内容一致；明细只在不入库的 outputs/ 里
        for name in ("summary.md", "summary.json", "config_snapshot.yaml"):
            assert (tracked / name).read_bytes() == (tmp_path / "outputs" / "unit" / name).read_bytes()
        assert (tmp_path / "outputs" / "unit" / "offset_0" / "ledger.csv").exists()
        assert not list(tracked.glob("*.csv")) and not list(tracked.rglob("*.parquet"))
        snapshot = yaml.safe_load((tracked / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert snapshot["config"]["run"]["reports_dir"] == cfg["run"]["reports_dir"]

    def test_summary_numbers_match_the_written_ledger_and_predictions(self, report):
        summary, folder, _ = report
        assert summary["smoke"] is True and summary["oos_offsets_hours"] == OFFSETS
        assert "synthetic" in summary["data"]["source"]
        fee, ppy = 0.0008, periods_per_year(8)
        for offset in OFFSETS:
            entry = summary["results"][f"offset_{offset}"]
            metrics = entry["metrics"]
            ledger = pl.read_csv(folder / f"offset_{offset}" / "ledger.csv", try_parse_dates=True)
            net = ledger["gross_ret"] - ledger["funding_ret"] - fee * ledger["turnover"]
            perf = performance_metrics(net, ppy)
            assert metrics["sharpe"] == pytest.approx(perf["sharpe"], rel=1e-9)
            assert metrics["max_drawdown"] == pytest.approx(perf["max_drawdown"], rel=1e-9)
            assert metrics["ann_return"] == pytest.approx(perf["ann_return"], rel=1e-9)
            oos = pl.read_parquet(folder / f"offset_{offset}" / "oos_predictions.parquet")
            ic = oos.filter(pl.col("fwd_ret").is_finite()).group_by("timestamp").agg(
                pl.corr("score", "fwd_ret", method="spearman").alias("ic")
            )["ic"]
            assert metrics["mean_rank_ic"] == pytest.approx(ic.mean(), rel=1e-9)
            assert metrics["n_cross_sections"] == ic.len()
            assert metrics["acceptance"]["rank_ic_ge_0.025"] == (ic.mean() >= 0.025)
            nav = pl.read_csv(folder / f"offset_{offset}" / "nav.csv")
            assert set(nav.columns) == {"timestamp", "nav_0.0005", "nav_0.0008", "nav_0.0010", "nav_0.0015"}
            np.testing.assert_allclose(nav["nav_0.0008"].to_numpy(), np.cumprod(1.0 + net.to_numpy()), rtol=1e-10)
            # 收益拆解：两腿按目标权重的加总 = 账本的三项简单加总；盈亏平衡成本；未调仓截面只数真正没调仓的
            legs = metrics["legs"]
            assert legs["long"]["sum_price_pnl"] + legs["short"]["sum_price_pnl"] == pytest.approx(float(ledger["gross_ret"].sum()), rel=1e-9)
            assert legs["long"]["sum_funding_paid"] + legs["short"]["sum_funding_paid"] == pytest.approx(
                float(ledger["funding_ret"].sum()), rel=1e-9
            )
            assert metrics["n_no_rebalance"] == 0 and metrics["no_rebalance_timestamps"] == []  # 账本末行是最后一期入账，不算未调仓
            assert metrics["n_cross_sections_total"] == ledger.height - 1
            assert metrics["break_even_cost_one_way"] == pytest.approx(
                float((ledger["gross_ret"] - ledger["funding_ret"]).sum() / ledger["turnover"].sum())
            )
            yearly = entry["yearly"]
            assert sum(row["n_periods"] for row in yearly) == ledger.height
            assert float(np.prod([row["net_nav"] for row in yearly])) == pytest.approx(metrics["total_return"], rel=1e-9)
        acceptance = summary["acceptance"]
        assert set(acceptance) == {
            "rank_ic_ge_0.025_all_offsets", "quantile_monotonic_all_offsets", "sharpe_ge_1.5_all_offsets",
            "max_drawdown_within_20pct_all_offsets", "positive_sharpe_all_offsets", "trend_consistent", "passed",
        }
        assert acceptance["passed"] == all(v for k, v in acceptance.items() if k != "passed")
        assert -1.0 <= summary["trend_daily_return_correlation"] <= 1.0

    def test_config_snapshot_and_markdown(self, report):
        summary, folder, cfg = report
        snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert snapshot["config"] == cfg
        assert snapshot["resolved"]["offsets"] == OFFSETS and len(snapshot["resolved"]["factor_names"]) == 18
        assert snapshot["acceptance"]["passed"] == summary["acceptance"]["passed"]
        json.loads((folder / "summary.json").read_text(encoding="utf-8"))  # 合法 JSON
        markdown = (folder / "summary.md").read_text(encoding="utf-8")
        assert "合成面板" in markdown and "| offset |" in markdown

    def test_feature_importance_lists_all_factors(self, report):
        _, folder, _ = report
        table = pl.read_csv(folder / "offset_0" / "feature_importance.csv")
        assert table.height == 18 and table["importance"].sum() == pytest.approx(1.0)
        assert set(table["group"].to_list()) == {"A", "B", "C", "D"}
        assert (table["importance"].diff().drop_nulls() <= 0).all()  # 降序

    def test_markdown_and_terminal_share_the_same_sections(self, report):
        summary, folder, _ = report
        markdown = (folder / "summary.md").read_text(encoding="utf-8")
        assert markdown.count("\n## ") == 8  # 八张表：表现、收益拆解、两腿、分年度、分层、压力测试、单因子 IC、验收
        for title in (
            "样本外表现", "收益拆解", "多空两腿拆解", "分年度净值倍数", "组分层年化收益", "成本压力测试",
            "单因子逐截面 RankIC", "阶段一验收门槛",
        ):
            assert title in markdown, title
        assert "合成面板" in markdown and "多空价差（高-低）" in markdown

    def test_single_factor_ic_table_is_descriptive_only(self, world):
        p = world.params
        samples = build_samples(world.history, world.factors, p, 0, keep_raw=True)
        assert {c for c in samples.columns if c.endswith("__raw")} == {f"{n}__raw" for n in p.factor_names}
        table = factor_ic_table(samples, p.factor_names)
        assert table.height == 18 and set(table.columns) == {
            "name", "group", "mean_rank_ic", "ic_t_stat", "mean_rank_ic_vs_funding", "n_periods",
        }
        assert table["name"].to_list() == table.sort("mean_rank_ic", descending=True)["name"].to_list()
        assert (table["n_periods"] > 0).all()
        assert table.select("mean_rank_ic", "ic_t_stat", "mean_rank_ic_vs_funding").null_count().to_numpy().sum() == 0
        assert np.array_equal(np.sign(table["ic_t_stat"].to_numpy()), np.sign(table["mean_rank_ic"].to_numpy()))
        assert table.filter(pl.col("name") == "ret_168h")["mean_rank_ic"][0] < 0  # 合成价格均值回复
        assert set(table["group"].to_list()) == {"A", "B", "C", "D"}
        # 不保留原始因子值时无法计算，明确报错；训练用的样本不含原始列
        with pytest.raises(ValueError, match="keep_raw"):
            factor_ic_table(build_samples(world.history, world.factors, p, 0), p.factor_names)
        assert not [c for c in world.runs[0].samples.columns if c.endswith("__raw")]


# --------------------------------------------------------------------------------------
# 整条链路的防泄露扰动
# --------------------------------------------------------------------------------------
def _tamper_future(panel: pl.DataFrame, cutoff: dt.datetime, seed: int) -> pl.DataFrame:
    """随机篡改 ``cutoff`` 之后全部 K 线的价格、成交量、成交笔数与资金费率。"""
    rng = np.random.default_rng(seed)
    after = np.flatnonzero((panel["timestamp"] > cutoff).to_numpy())
    price_scale = np.ones(panel.height)
    price_scale[after] = rng.uniform(0.2, 5.0, after.size)
    volume_add = np.zeros(panel.height)
    volume_add[after] = rng.uniform(1e3, 1e8, after.size)
    funding = panel["funding_rate"].to_numpy().copy()
    funding[after] = rng.normal(0.0, 0.002, after.size)
    count = panel["count"].to_numpy().copy()
    count[after] = rng.integers(0, 5000, after.size)
    return (
        panel.with_columns((pl.col(c) * price_scale).alias(c) for c in ("open", "high", "low", "close", "mark_close"))
        .with_columns(
            (pl.col(c) + volume_add).alias(c)
            for c in ("volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume")
        )
        .with_columns(pl.Series("count", count), pl.Series("funding_rate", funding))
    )


class TestPipelineIsLeakFree:
    def test_tampering_future_data_leaves_earlier_predictions_unchanged(self, world):
        """篡改 6 月 1 日之后的全部数据：此前的样本（逐列）与 4、5 两个测试月的样本外预测必须逐元素不变。"""
        p = world.params
        cutoff = dt.datetime(2024, 6, 1, tzinfo=UTC)
        safe = cutoff - dt.timedelta(hours=p.label.horizon_hours)  # 标签只看 t+1+H 以内
        history, factors = prepare_panel(_tamper_future(world.panel, cutoff, seed=99), p)
        names = list(p.factor_names)
        for offset, run in world.runs.items():
            samples = build_samples(history, factors, p, offset)
            assert_frame_equal(
                samples.filter(pl.col("timestamp") <= safe),
                run.samples.filter(pl.col("timestamp") <= safe),
                check_exact=True,
            )
            # 正向对照：篡改点之后的样本确实变了
            assert not samples.filter(pl.col("timestamp") > cutoff).select(names).equals(
                run.samples.filter(pl.col("timestamp") > cutoff).select(names)
            )
            wf = walk_forward(samples, p)
            done = wf.folds.filter(pl.col("test_end") <= cutoff)
            assert done.height >= 2  # 至少两个测试月（4、5 月）的训练完全在篡改点之前
            # 折表里的训练样本量与树数不变（test_rank_ic 是整个测试月的均值，含收益被改的末尾截面，单独在下面核对）
            fold_cols = ["fold", "train_start", "train_end", "test_start", "test_end", "n_train", "n_test", "best_iteration", "n_trees"]
            assert_frame_equal(
                done.select(fold_cols),
                run.wf.folds.filter(pl.col("test_end") <= cutoff).select(fold_cols),
                check_exact=True,
            )
            # 4 月整月 + 5 月 31 日 15:00 之前的全部样本外预测（含真实收益与标签）逐元素相同
            assert_frame_equal(
                wf.oos.filter(pl.col("timestamp") <= safe), run.wf.oos.filter(pl.col("timestamp") <= safe), check_exact=True
            )
            # 5 月 31 日最后一个截面：平仓价在 6 月 1 日之后，收益变了，但分数只依赖 t 及之前的数据
            tail = (pl.col("timestamp") > safe) & (pl.col("timestamp") < cutoff)
            assert wf.oos.filter(tail).height > 0
            assert_frame_equal(
                wf.oos.filter(tail).select("timestamp", "symbol", "score"),
                run.wf.oos.filter(tail).select("timestamp", "symbol", "score"),
                check_exact=True,
            )
            assert not wf.oos.filter(tail).select("fwd_ret").equals(run.wf.oos.filter(tail).select("fwd_ret"))
            # 篡改点之后的测试月：特征变了，预测随之改变
            assert not np.array_equal(
                wf.oos.filter(pl.col("timestamp") >= cutoff)["score"].to_numpy(),
                run.wf.oos.filter(pl.col("timestamp") >= cutoff)["score"].to_numpy(),
            )


# --------------------------------------------------------------------------------------
# 配置解析与命令行入口
# --------------------------------------------------------------------------------------
class TestParams:
    def test_baseline_config(self):
        params = load_phase1_params(load_config(DEFAULT_CONFIG_PATH))
        assert params.eval_start == dt.datetime(2022, 12, 1, tzinfo=UTC)
        assert params.offsets == (0,) and len(params.factor_names) == 18
        assert params.eval_end == previous_month_end(dt.datetime.now(UTC))
        assert params.eval_end.hour == 23 and (params.eval_end + dt.timedelta(hours=1)).day == 1
        assert params.model.lgbm.objective == "huber" and params.cost.fee_one_way == 0.0008
        assert params.reports_dir == REPO_ROOT / "reports" and params.output_dir == REPO_ROOT / "outputs"

    def test_eval_start_defaults_to_data_start_and_offsets_can_be_overridden(self):
        cfg = _smoke_config()
        del cfg["data"]["eval_start"]
        params = load_phase1_params(cfg, offsets=[0, 4])
        assert params.eval_start == dt.datetime(2022, 11, 1, tzinfo=UTC)
        assert params.offsets == (0, 4)

    @pytest.mark.parametrize(
        "mutate, message",
        [
            (lambda c: c["data"].update(eval_start="2022-10-01"), "eval_start"),
            (lambda c: c["data"].update(end="2022-11-01"), "必须晚于"),
            (lambda c: c["judge"].update(offset_hours=8), "offset"),
            (lambda c: c["judge"]["universe"].update(top_nn=10), "不认识"),
            (lambda c: c["judge"]["portfolio"].update(weighting="sqrt_vol"), "weighting"),
            (lambda c: c["judge"]["splitter"].update(embargo_hours=4), "embargo"),
            (lambda c: c["model"].update(name="xgboost"), "暂不支持"),
            (lambda c: c["model"]["params"].update(num_leaves="abc"), "literal"),
            (lambda c: c["model"]["params"].update(objective="regression"), "重复"),
            (lambda c: c["factors"].update(names=["nope"]), "未注册"),
            (lambda c: c.pop("data"), "data.start"),
        ],
    )
    def test_invalid_config_is_rejected(self, mutate, message):
        cfg = _smoke_config()
        mutate(cfg)
        with pytest.raises((ValueError, TypeError), match=message):
            load_phase1_params(cfg)

    def test_numeric_strings_are_coerced(self):
        cfg = _smoke_config()
        cfg["judge"]["universe"].update(top_n="50", min_adv_usd="3e7")
        cfg["model"]["params"].update(num_leaves="31", learning_rate="0.05")
        params = load_phase1_params(cfg)
        assert params.universe.top_n == 50 and params.universe.min_adv_usd == 3e7
        assert params.model.lgbm.num_leaves == 31 and params.model.lgbm.learning_rate == 0.05


def test_cli_smoke_test_writes_report(tmp_path):
    """`scripts/run_phase1.py --smoke-test`：真实的命令行入口、sys.path 引导与落盘路径。"""
    out_dir = tmp_path / "cli_out"
    cfg = _smoke_config()
    cfg["run"]["output_dir"] = str(out_dir)
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase1.py"), "--config", str(config_path),
         "--smoke-test", "--run-id", "cli", "--offset-hours", "4"],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "样本外表现" in completed.stdout and "冒烟模式" in completed.stdout
    assert (out_dir / "cli" / "offset_4" / "ledger.csv").exists()
    assert not (out_dir / "cli" / "offset_0").exists()
