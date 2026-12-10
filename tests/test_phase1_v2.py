"""阶段一 v2 流水线级测试（docs/PHASE1_V2_SPEC.md 第 2、4 节）。

* 消融矩阵的 5 份配置与上一级之间只差规格书指定的键（受控变量不被手误污染），解析后的参数逐项符合矩阵；
* ``freq_hours=24, hold_hours=24, embargo_hours=48`` + 净收益标签 + ``inv_vol`` + 空头负费率保护在 ``offsets=[0, 12]``
  下的端到端冒烟（合成面板，不联网、不读本地面板）：标签按净收益用独立算术重算、账本仍按标的收益与资金费率
  分别核算、保护只拦新开空仓、样本外预测里的 ``funding_last`` 严格截至 t、平滑分数与独立递推一致；
* 同一配置下篡改未来数据：此前的样本、样本外预测与持仓权重（含信号 EMA 平滑）逐元素不变；
* 报告补齐：特征增益占比、逐折 RankIC、净口径 RankIC / 五组分层、压力测试表进入 summary.md / summary.json，
  且数字能从落盘的预测与账本独立复算。
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import subprocess
import sys
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from src.config import REPO_ROOT, UTC, load_config
from src.data.synthetic import make_synthetic_panel
from src.judge.labels import LabelParams
from src.judge.metrics import performance_metrics, periods_per_year
from src.judge.portfolio import PortfolioParams, build_target_weights
from src.pipeline import (
    NET_RETURN_COL,
    backtest_predictions,
    build_samples,
    evaluate,
    fit_eval_window,
    load_phase1_params,
    portfolio_scores,
    previous_month_end,
    prepare_panel,
    run_phase1,
    walk_forward,
)

N_DAYS = 200  # 2024-01-01 起约 6.5 个自然月；训练窗 3 个月 → 测试 4 ~ 7 月（4 个测试月）
OFFSETS_8H = [0, 4]
OFFSETS_24H = [0, 12]
H24 = dt.timedelta(hours=24)
CONFIG_DIR = REPO_ROOT / "configs"
EXPERIMENTS: dict[str, str] = {
    "baseline": "phase1_baseline.yaml",
    "A": "p1v2_expA_net_label_8h.yaml",
    "B": "p1v2_expB_net_invvol_8h.yaml",
    "C": "p1v2_expC_net_24h.yaml",
    "D": "p1v2_expD_net_24h_fguard.yaml",
    "E": "p1v2_expE_net_24h_ema.yaml",
}
RUN_PHASES = {"A": OFFSETS_8H, "B": OFFSETS_8H, "C": OFFSETS_24H, "D": OFFSETS_24H, "E": OFFSETS_24H}
EMA_PARAMS = {"score_ema_alpha": 0.5}


def load(exp: str) -> dict:
    return load_config(CONFIG_DIR / EXPERIMENTS[exp])


def smoke(cfg: dict) -> dict:
    """缩小版：训练窗 3 个月、30 棵树，只求快速跑通全流程（裁判层与组合参数保持原样）。"""
    out = copy.deepcopy(cfg)
    out["judge"]["splitter"]["train_months"] = 3
    out["model"]["n_estimators"] = 30
    return out


def diff_keys(a: dict, b: dict, prefix: str = "") -> set[str]:
    """两个嵌套字典之间取值不同（或只在一侧出现）的键路径。"""
    keys: set[str] = set()
    for key in set(a) | set(b):
        path = f"{prefix}{key}"
        if key not in a or key not in b:
            keys.add(path)
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            keys |= diff_keys(a[key], b[key], f"{path}.")
        elif a[key] != b[key]:
            keys.add(path)
    return keys


def md_table(markdown: str, title: str) -> list[list[str]]:
    """标题为 ``title`` 的（二级或三级）小节里的第一张 Markdown 表：``[表头, *数据行]``（已去掉分隔线）。"""
    lines = markdown.split("\n")
    start = next(i for i, line in enumerate(lines) if line in (f"## {title}", f"### {title}"))
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows[:1] + rows[2:]


def average_rank(values: np.ndarray) -> np.ndarray:
    """升序平均秩（并列取平均），从 1 开始。"""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size)
    sorted_values = values[order]
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def rank_normalized(values: np.ndarray) -> np.ndarray:
    """``2 (rank − 0.5) / n − 1``（平均秩）。"""
    return 2.0 * (average_rank(values) - 0.5) / values.size - 1.0


# --------------------------------------------------------------------------------------
# 受控消融矩阵
# --------------------------------------------------------------------------------------
class TestAblationMatrix:
    STEPS = [  # (本级, 上一级, 相对上一级允许变化的键)
        ("A", "baseline", {"run.name", "judge.label.target_mode"}),
        ("B", "A", {"run.name", "judge.portfolio.weighting", "judge.portfolio.exit_k"}),
        ("C", "B", {"run.name", "judge.freq_hours", "judge.hold_hours", "judge.splitter.embargo_hours"}),
        ("D", "C", {"run.name", "judge.portfolio.short_min_funding"}),
        ("E", "C", {"run.name", "judge.portfolio.score_ema_alpha"}),
    ]

    @pytest.mark.parametrize("exp, parent, expected", STEPS)
    def test_each_config_differs_from_its_parent_only_in_the_specified_keys(self, exp, parent, expected):
        assert diff_keys(load(exp), load(parent)) == expected

    def test_resolved_params_follow_the_matrix(self):
        def resolved(exp: str):
            return load_phase1_params(load(exp), offsets=RUN_PHASES.get(exp, OFFSETS_8H), run_id="x")

        base, a, b, c, d, e = (resolved(name) for name in ("baseline", "A", "B", "C", "D", "E"))
        assert base.label.target_mode == "price"
        assert base.portfolio.score_ema_alpha == 1.0 and base.portfolio.short_min_funding is None
        assert a == replace(base, run_name="p1v2_expA_net_label", label=replace(base.label, target_mode="net_funding"))
        assert b == replace(a, run_name="p1v2_expB_net_invvol", portfolio=replace(a.portfolio, weighting="inv_vol", exit_k=20))
        assert c == replace(
            b,
            run_name="p1v2_expC_net_24h",
            offsets=(0, 12),
            freq_hours=24,
            label=replace(b.label, hold_hours=24),
            splitter=replace(b.splitter, embargo_hours=48),
        )
        assert d == replace(c, run_name="p1v2_expD_net_24h_fguard", portfolio=replace(c.portfolio, short_min_funding=-0.0005))
        assert e == replace(c, run_name="p1v2_expE_net_24h_ema", portfolio=replace(c.portfolio, score_ema_alpha=0.5))
        assert c.label.target_return_col == NET_RETURN_COL and base.label.target_return_col == "fwd_ret"
        assert c.label.horizon_hours == 25 and c.splitter.embargo_hours >= c.label.hold_hours

    @pytest.mark.parametrize("exp", list(RUN_PHASES))
    def test_locked_conditions_of_the_matrix(self, exp):
        raw, base = load(exp), load("baseline")
        # 锁定条件：面板与评估区间、因子集、模型与超参、币池、成本口径都与基线逐项相同
        for section in ("data", "factors", "model"):
            assert raw[section] == base[section], section
        assert raw["judge"]["universe"] == base["judge"]["universe"]
        assert raw["judge"]["cost"] == {"fee_one_way": 0.0008, "stress_levels": [0.0005, 0.0008, 0.0010, 0.0015]}
        assert raw["data"]["start"] == "2022-11-01" and raw["data"]["eval_start"] == "2022-12-01"
        assert raw["data"]["end"] is None
        params = load_phase1_params(raw, offsets=RUN_PHASES[exp], run_id="x")
        assert params.eval_start == dt.datetime(2022, 12, 1, tzinfo=UTC)
        assert params.eval_end == previous_month_end(dt.datetime.now(UTC))  # null = 上一个完整自然月的最后一小时
        assert len(params.factor_names) == 18 and params.model.name == "lgbm"
        assert params.model.lgbm.objective == "huber" and params.model.lgbm.n_estimators == 300
        assert params.label.target_mode == "net_funding"
        assert params.freq_hours == params.label.hold_hours == (8 if exp in "AB" else 24)
        assert params.portfolio.weighting == ("equal" if exp == "A" else "inv_vol")
        assert (params.portfolio.enter_k, params.portfolio.exit_k) == ((10, 15) if exp == "A" else (10, 20))
        assert params.portfolio.short_min_funding == (-0.0005 if exp == "D" else None)
        assert params.portfolio.score_ema_alpha == (0.5 if exp == "E" else 1.0)

    def test_writing_the_v2_defaults_out_changes_nothing(self):
        explicit = load("baseline")
        explicit["judge"]["label"]["target_mode"] = "price"
        explicit["judge"]["portfolio"].update(score_ema_alpha=1.0, short_min_funding=None)
        assert load_phase1_params(explicit, run_id="x") == load_phase1_params(load("baseline"), run_id="x")
        assert LabelParams().target_mode == "price"
        assert PortfolioParams().score_ema_alpha == 1.0 and PortfolioParams().short_min_funding is None

    def test_invalid_values_and_numeric_strings(self):
        def with_(section, key, value):
            cfg = smoke(load("A"))
            cfg["judge"][section][key] = value
            return cfg

        with pytest.raises(ValueError, match="target_mode"):
            load_phase1_params(with_("label", "target_mode", "net"))
        with pytest.raises(ValueError, match="score_ema_alpha"):
            load_phase1_params(with_("portfolio", "score_ema_alpha", 0.0))
        with pytest.raises(ValueError, match="score_ema_alpha"):
            load_phase1_params(with_("portfolio", "score_ema_alpha", 1.5))
        assert load_phase1_params(with_("portfolio", "score_ema_alpha", "0.5"), run_id="x").portfolio.score_ema_alpha == 0.5
        assert load_phase1_params(with_("portfolio", "short_min_funding", "-0.0005"), run_id="x").portfolio.short_min_funding == -0.0005
        assert load_phase1_params(with_("portfolio", "short_min_funding", None), run_id="x").portfolio.short_min_funding is None

        low_embargo = smoke(load("C"))
        low_embargo["judge"]["splitter"]["embargo_hours"] = 23  # < hold_hours=24
        with pytest.raises(ValueError, match="embargo"):
            load_phase1_params(low_embargo, offsets=OFFSETS_24H, run_id="x")
        with pytest.raises(ValueError, match="offset"):  # 24H 周期下相位必须落在 0..23
            load_phase1_params(smoke(load("C")), offsets=[0, 24], run_id="x")


# --------------------------------------------------------------------------------------
# 24H + 净收益标签 + inv_vol + 空头保护的端到端世界
# --------------------------------------------------------------------------------------
NEGATIVE_FUNDING_SYMBOLS = [f"S{i:03d}/USDT:USDT" for i in range(10, 20)]  # 10 个合约被注入极端负资金费率
NEGATIVE_SINCE = dt.datetime(2024, 5, 15, tzinfo=UTC)  # 样本外中途才转负：之前可以正常开空，之后只拦新开仓


def panel_with_negative_funding() -> pl.DataFrame:
    """合成面板 + 给 10 个合约的每个结算时点注入 −0.2% 的资金费率，让空头保护在整条链路上真实触发。"""
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * N_DAYS, seed=7)
    hit = (
        pl.col("symbol").is_in(NEGATIVE_FUNDING_SYMBOLS)
        & (pl.col("timestamp") >= NEGATIVE_SINCE)
        & (pl.col("timestamp").dt.hour() % 8 == 0)
    )
    return panel.with_columns(pl.when(hit).then(-0.002).otherwise(pl.col("funding_rate")).alias("funding_rate"))


@pytest.fixture(scope="module")
def world():
    """一次构建：24H / 净收益标签 / inv_vol / exit_k=20 / 空头保护的参数、逐合约历史、因子，以及两个相位的
    样本、滚动训练结果、组合与账本（另含同一份样本外预测上的 EMA 平滑变体）。"""
    cfg = smoke(load("D"))
    panel = panel_with_negative_funding()
    params = fit_eval_window(
        panel,
        replace(
            load_phase1_params(cfg, offsets=OFFSETS_24H, run_id="v2"),
            eval_start=panel["timestamp"].min(),
            eval_end=panel["timestamp"].max(),
        ),
    )
    history, factors = prepare_panel(panel, params)
    runs = {}
    for offset in OFFSETS_24H:
        samples = build_samples(history, factors, params, offset, keep_raw=True)
        wf = walk_forward(samples, params)
        targets, backtest = backtest_predictions(wf.oos, params, offset)
        smoothed = build_target_weights(portfolio_scores(wf.oos, params), replace(params.portfolio, **EMA_PARAMS))
        runs[offset] = SimpleNamespace(samples=samples, wf=wf, targets=targets, backtest=backtest, smoothed=smoothed)
    return SimpleNamespace(cfg=cfg, panel=panel, params=params, history=history, factors=factors, runs=runs)


class Test24hNetFundingPipeline:
    def test_setup_cross_sections_and_purge(self, world):
        p = world.params
        assert (p.freq_hours, p.label.hold_hours, p.splitter.embargo_hours) == (24, 24, 48)
        assert p.label.target_mode == "net_funding" and p.portfolio.short_min_funding == -0.0005
        assert p.portfolio.weighting == "inv_vol" and p.portfolio.exit_k == 20
        for offset, run in world.runs.items():
            stamps = run.samples["timestamp"]
            assert ((stamps.dt.hour() % 24) == offset).all() and (stamps.dt.minute() == 0).all()
            assert run.samples["tradable"].all() and NET_RETURN_COL in run.samples.columns
            assert "funding_last__raw" in run.samples.columns
            folds = run.wf.folds
            assert folds.height >= 3
            assert (folds["train_end"] + dt.timedelta(hours=48) == folds["test_start"]).all()
            # Purge：每个训练窗内的样本，其标签区间右端（t + 1 + 24h）都早于测试窗起点
            for fold in folds.iter_rows(named=True):
                train = run.samples.filter(
                    (pl.col("timestamp") >= fold["train_start"]) & (pl.col("timestamp") < fold["train_end"])
                )
                assert train.height > 0 and train["label_end_ts"].max() < fold["test_start"]
                assert train["label_end_ts"].max() <= fold["train_end"] + dt.timedelta(hours=25)

    def test_label_is_the_rank_normalized_net_return(self, world):
        eps = world.params.label.eps
        for run in world.runs.values():
            samples = run.samples
            net = samples["fwd_ret"] - samples["funding_hold"].fill_null(0.0)
            np.testing.assert_array_equal(samples[NET_RETURN_COL].to_numpy(), net.to_numpy())  # 缺失位置相同
            # 首个与最后一个样本外截面：用独立算术从 net_fwd_ret / sigma_vol 重算标签
            for ts in (run.wf.oos["timestamp"].min(), run.wf.oos["timestamp"].max()):
                rows = samples.filter((pl.col("timestamp") == ts) & pl.col("label").is_not_null())
                # 标签非空 ⇔ 可交易且收益与 sigma_vol 有效；被剔除的样本不影响截面统计
                assert rows.height >= 20
                assert rows.height == samples.filter(pl.col("timestamp") == ts)["label"].is_not_null().sum()
                z = (rows[NET_RETURN_COL].to_numpy() - np.median(rows[NET_RETURN_COL].to_numpy())) / np.maximum(
                    rows["sigma_vol"].to_numpy(), eps
                )
                np.testing.assert_allclose(rows["label"].to_numpy(), rank_normalized(z), rtol=0, atol=1e-12)
            # 训练目标确实变了：样本外区间里，净口径标签与标的收益口径的标签并不相同
            oos = run.wf.oos.select("timestamp").unique()
            frames = []
            for row in oos.sort("timestamp", descending=True).head(20).iter_rows(named=True):
                rows = samples.filter(pl.col("timestamp") == row["timestamp"])
                price_z = (rows["fwd_ret"].to_numpy() - np.median(rows["fwd_ret"].to_numpy())) / np.maximum(
                    rows["sigma_vol"].to_numpy(), eps
                )
                frames.append(rows["label"].to_numpy() - rank_normalized(price_z))
            assert np.concatenate(frames).astype(bool).sum() > 0

    def test_ledger_books_price_return_and_funding_separately(self, world):
        p = world.params
        for run in world.runs.values():
            ledger = run.backtest.ledger
            expected = ledger["gross_ret"] - ledger["funding_ret"] - p.cost.fee_one_way * ledger["turnover"]
            np.testing.assert_allclose(ledger["net_ret"].to_numpy(), expected.to_numpy(), rtol=0, atol=1e-15)
            # 首个样本外截面 t0 从空仓建仓：t0 + 24h 入账的一期损益 = Σ w·fwd_ret 与 Σ w·funding_hold（目标权重）
            t0 = run.wf.oos["timestamp"].min()
            weights = run.targets.weights.filter(pl.col("timestamp") == t0).select("symbol", "weight")
            joined = weights.join(run.wf.oos.filter(pl.col("timestamp") == t0), on="symbol", how="left")
            row = ledger.filter(pl.col("timestamp") == t0 + H24).row(0, named=True)
            assert row["gross_ret"] == pytest.approx(float((joined["weight"] * joined["fwd_ret"]).sum()), abs=1e-15)
            assert row["funding_ret"] == pytest.approx(float((joined["weight"] * joined["funding_hold"]).sum()), abs=1e-15)
            # 最后一个截面（已有净收益为负的合约被持有）：同一等式成立，且资金费率入账的量级不可忽略
            t_last = run.wf.oos["timestamp"].max()
            weights = run.targets.weights.filter(pl.col("timestamp") == t_last).select("symbol", "weight")
            joined = weights.join(run.wf.oos.filter(pl.col("timestamp") == t_last), on="symbol", how="left")
            row = ledger.rows(named=True)[-1]
            assert row["timestamp"] == t_last + H24
            assert row["gross_ret"] == pytest.approx(float((joined["weight"] * joined["fwd_ret"]).sum()), abs=1e-15)
            assert row["funding_ret"] == pytest.approx(float((joined["weight"] * joined["funding_hold"]).sum()), abs=1e-15)
            assert abs(row["funding_ret"]) > 1e-4  # 账本里确实有资金费率入账
            stamps = ledger["timestamp"].to_list()
            assert all(b - a == H24 for a, b in zip(stamps[:-1], stamps[1:], strict=True))
            assert stamps[-1] == run.wf.oos["timestamp"].max() + H24

    def test_guard_blocks_only_new_shorts(self, world):
        p = world.params.portfolio
        for run in world.runs.values():
            weights, oos = run.targets.weights, run.wf.oos
            assert run.targets.rank_scores is not None and run.targets.rank_scores["no_enter_short"].any()
            shorts = weights.filter(pl.col("side") == -1).select("timestamp", "symbol")
            joined = shorts.join(oos.select("timestamp", "symbol", "funding_last"), on=["timestamp", "symbol"], how="left")
            assert joined["funding_last"].is_not_null().all()
            banned = joined.filter(pl.col("funding_last") < p.short_min_funding)
            # 费率被拦的合约若出现在空头持仓里，必定是上一截面已持有的空头（延续持仓），绝不是新开仓
            previous = shorts.select("symbol", (pl.col("timestamp") + H24).alias("timestamp"))
            assert banned.join(previous, on=["timestamp", "symbol"], how="anti").height == 0
            assert banned.height > 0  # 确有“已持有 + 费率转负”后继续按 exit_k 管理的空头
            # 候选被拦导致空头不足 k 个的截面确实存在；多头合计不变，空头合计不超过 short_gross，单币受上限约束
            per_ts = weights.group_by("timestamp").agg(
                pl.col("weight").filter(pl.col("side") == 1).sum().alias("long"),
                pl.col("weight").filter(pl.col("side") == -1).sum().alias("short"),
                (pl.col("side") == -1).sum().alias("n_short"),
            )
            assert (per_ts["n_short"] < p.k).any()
            np.testing.assert_allclose(per_ts["long"].to_numpy(), p.long_gross, rtol=0, atol=1e-12)
            assert (per_ts["short"].to_numpy() >= -p.short_gross - 1e-12).all()
            assert (shorts.join(weights, on=["timestamp", "symbol"], how="left")["weight"].abs() <= p.max_abs_weight + 1e-12).all()

    def test_funding_last_in_oos_is_strictly_backward_looking(self, world):
        """样本外预测里的 funding_last = 该合约在 t 及之前最近一次非零结算的资金费率（直接对照面板核对）。"""
        settled = (
            world.panel.filter(pl.col("funding_rate") != 0)
            .select("symbol", "timestamp", pl.col("funding_rate").alias("last_settled"))
            .sort("timestamp")
        )
        for run in world.runs.values():
            oos = run.wf.oos
            left = oos.select("timestamp", "symbol", "funding_last").sort("timestamp")
            with warnings.catch_warnings():  # 两侧均已显式排序；Polars 无法校验分组内的有序性而告警
                warnings.simplefilter("ignore", UserWarning)
                checked = left.join_asof(settled, on="timestamp", by="symbol", strategy="backward")
            assert_frame_equal(
                checked.select("funding_last"), checked.select(pl.col("last_settled").alias("funding_last")), check_exact=True
            )
            # 与标准化之后进入模型的 funding_last 因子不是一回事：这里传给组合层的是原始数值
            assert oos["funding_last"].abs().max() < 0.01

    def test_guard_without_the_raw_funding_column_is_rejected(self, world):
        samples = build_samples(world.history, world.factors, world.params, 0)  # keep_raw=False
        with pytest.raises(ValueError, match="funding_last__raw"):
            walk_forward(samples, world.params)

    def test_smoothed_scores_match_an_independent_recursion(self, world):
        """EMA 平滑分数 = 逐截面用样本外分数独立做的递推；未平滑时权重随之不同（测试不是空转）。"""
        alpha = EMA_PARAMS["score_ema_alpha"]
        schema = {"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "rank_score": pl.Float64}
        for run in world.runs.values():
            state: dict[str, float] = {}
            expected: list[tuple] = []
            for (ts,), part in run.wf.oos.sort(["timestamp", "symbol"]).group_by("timestamp", maintain_order=True):
                eligible = part.filter(pl.col("exec_ok") & pl.col("sigma_vol").is_finite() & (pl.col("sigma_vol") > 0))
                scores = dict(zip(eligible["symbol"], eligible["score"], strict=True))
                state = {s: v if s not in state else alpha * v + (1 - alpha) * state[s] for s, v in scores.items()}
                expected.extend((ts, s, state[s]) for s in scores)
            reference = pl.DataFrame(expected, schema=schema, orient="row")
            assert_frame_equal(run.smoothed.rank_scores.select("timestamp", "symbol", "rank_score"), reference, check_exact=True)
            changed = run.smoothed.weights.select("timestamp", "symbol", "side")
            assert changed.height > 0 and not changed.equals(run.targets.weights.select("timestamp", "symbol", "side"))

    def test_gate_2_follows_the_training_target_basis(self, world):
        run = world.runs[0]
        net = evaluate(run.wf.oos, run.targets, run.backtest, world.params)[0]
        price = evaluate(
            run.wf.oos, run.targets, run.backtest, replace(world.params, label=replace(world.params.label, target_mode="price"))
        )[0]
        # net_funding：验收看净口径
        assert net["acceptance"]["rank_ic_ge_0.025"] == (net["net_rank_ic"] >= 0.025)
        assert net["acceptance"]["quantile_monotonic"] == net["net_quantile_monotonic"]
        # price：与 v1 相同，看标的收益口径
        assert price["acceptance"]["rank_ic_ge_0.025"] == (price["mean_rank_ic"] >= 0.025)
        assert price["acceptance"]["quantile_monotonic"] == price["quantile_monotonic"]
        # 口径切换只影响验收判定，不影响汇报的数字本身
        for key in ("mean_rank_ic", "net_rank_ic", "quantile_monotonic", "net_quantile_monotonic", "sharpe"):
            assert net[key] == price[key]


# --------------------------------------------------------------------------------------
# 整条链路的防泄露扰动（24H + 净收益标签 + 空头保护 + EMA 平滑）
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


class TestPipelineIsLeakFreeUnderV2:
    def test_tampering_future_data_leaves_earlier_samples_predictions_and_weights_unchanged(self, world):
        """篡改 6 月 1 日之后的全部数据：此前的样本（逐列，含净收益标签与原始 funding_last）、样本外预测、
        持仓权重与平滑分数逐元素不变；之后的样本与权重确实改变。"""
        p = world.params
        cutoff = dt.datetime(2024, 6, 1, tzinfo=UTC)
        safe = cutoff - dt.timedelta(hours=p.label.horizon_hours)  # 标签只看 t + 1 + 24h 以内
        names = list(p.factor_names)
        history, factors = prepare_panel(_tamper_future(world.panel, cutoff, seed=99), p)
        before = lambda frame: frame.filter(pl.col("timestamp") <= safe)  # noqa: E731
        after = lambda frame: frame.filter(pl.col("timestamp") > cutoff)  # noqa: E731
        for offset, run in world.runs.items():
            samples = build_samples(history, factors, p, offset, keep_raw=True)
            assert_frame_equal(before(samples), before(run.samples), check_exact=True)
            assert not after(samples).select(names).equals(after(run.samples).select(names))
            wf = walk_forward(samples, p)
            assert_frame_equal(before(wf.oos), before(run.wf.oos), check_exact=True)  # 含 score、label、funding_last
            # 5 月 31 日的截面：平仓价与持仓期资金费率落在篡改点之后，收益与标签变了，但分数与 funding_last 只依赖 t 及之前
            tail = (pl.col("timestamp") > safe) & (pl.col("timestamp") < cutoff)
            assert wf.oos.filter(tail).height > 0
            same_cols = ["timestamp", "symbol", "score", "funding_last", "sigma_vol"]
            assert_frame_equal(wf.oos.filter(tail).select(same_cols), run.wf.oos.filter(tail).select(same_cols), check_exact=True)
            changed_cols = ["fwd_ret", "funding_hold", "label"]
            assert not wf.oos.filter(tail).select(changed_cols).equals(run.wf.oos.filter(tail).select(changed_cols))
            targets, _ = backtest_predictions(wf.oos, p, offset)
            smoothed = build_target_weights(portfolio_scores(wf.oos, p), replace(p.portfolio, **EMA_PARAMS))
            for got, base in ((targets, run.targets), (smoothed, run.smoothed)):
                assert_frame_equal(before(got.weights), before(base.weights), check_exact=True)
                assert_frame_equal(before(got.rank_scores), before(base.rank_scores), check_exact=True)
                assert after(got.weights).height > 0 and not after(got.weights).equals(after(base.weights))
            fold_cols = ["fold", "train_start", "train_end", "test_start", "test_end", "n_train", "n_test", "n_trees"]
            done = wf.folds.filter(pl.col("test_end") <= cutoff)
            assert done.height >= 2  # 4、5 两个测试月的训练完全在篡改点之前
            assert_frame_equal(done.select(fold_cols), run.wf.folds.filter(pl.col("test_end") <= cutoff).select(fold_cols), check_exact=True)


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def report(world, tmp_path_factory):
    """完整入口（含落盘）的冒烟运行：两个目录都指到临时目录，测试绝不写进仓库的 reports/。"""
    out_dir = tmp_path_factory.mktemp("phase1_v2")
    cfg = copy.deepcopy(world.cfg)
    cfg["run"]["output_dir"] = str(out_dir / "outputs")
    cfg["run"]["reports_dir"] = str(out_dir / "reports")
    summary = run_phase1(cfg, offsets=OFFSETS_24H, run_id="v2", panel=world.panel, smoke=True)
    return summary, out_dir / "outputs" / "v2", cfg


class TestV2Report:
    def test_output_files(self, report):
        summary, folder, _ = report
        assert {p.name for p in folder.iterdir()} == {"config_snapshot.yaml", "summary.json", "summary.md", "offset_0", "offset_12"}
        for offset in OFFSETS_24H:
            files = {p.name for p in (folder / f"offset_{offset}").iterdir()}
            assert "rank_scores.csv" in files and len(files) == 13  # v1 的 12 个明细 + rank_scores.csv
            assert (folder / f"offset_{offset}" / "rank_scores.csv").read_text(encoding="utf-8").startswith("timestamp,symbol,score,rank_score,no_enter_short")
        assert summary["smoke"] is True and "report_dir" not in summary  # 冒烟汇总不写进入库目录

    def test_markdown_adds_the_required_tables_without_new_sections(self, report):
        _, folder, _ = report
        markdown = (folder / "summary.md").read_text(encoding="utf-8")
        assert markdown.count("\n## ") == 8  # 小节数不变：新表都挂在既有小节下（三级标题）
        assert "- 训练目标：资金费率后净收益 net_fwd_ret（judge.label.target_mode=net_funding）；持有期 24h" in markdown
        assert "inv_vol，enter_k/exit_k = 10/20，空头新开仓 funding_last 下限 = -0.0005" in markdown
        assert "信号 EMA" not in markdown  # 本配置未启用平滑
        # ① 各相位特征增益占比：全量 18 个因子，按平均 gain 降序
        for offset in OFFSETS_24H:
            header, *body = md_table(markdown, f"特征增益占比（offset {offset}，跨折平均 gain 占比，和为 1）")
            assert header == ["因子", "组", "平均增益占比"] and len(body) == 18
            shares = [float(row[2].rstrip("%")) for row in body]
            assert shares == sorted(shares, reverse=True) and sum(shares) == pytest.approx(100.0, abs=0.5)
            assert {row[1] for row in body} == {"A", "B", "C", "D"}
        # ② 逐折样本外 RankIC：汇总统计 + 紧凑明细
        header, *body = md_table(markdown, "逐折样本外 RankIC 汇总（每个测试月一折）")
        assert header == ["offset", "口径", "折数", "均值", "中位数", "最小", "最大", "正折占比"]
        assert [(row[0], row[1]) for row in body] == [
            (str(o), label) for o in OFFSETS_24H for label in ("标的收益 fwd_ret", "净收益 net_fwd_ret")
        ]
        header, *detail = md_table(markdown, "逐折样本外 RankIC 明细")
        assert header == ["折", "测试窗", "RankIC (offset 0)", "净 RankIC (offset 0)", "RankIC (offset 12)", "净 RankIC (offset 12)"]
        n_folds = {int(row[2]) for row in body}
        assert len(n_folds) == 1 and len(detail) == n_folds.pop() and detail[0][1] == "2024-04"
        # ③ 净口径的 RankIC 与五组分层
        header, *_ = md_table(markdown, "样本外表现（单边成本 0.08% + 真实资金费率）")
        assert header[:6] == ["offset", "样本外区间", "截面数", "RankIC", "净 RankIC", "IC t"] and "净分层单调" in header
        header, *body = md_table(markdown, "资金费率后净收益口径（net_fwd_ret = fwd_ret − funding_hold）")
        assert header == ["offset", "G1", "G2", "G3", "G4", "G5", "多空价差（高-低）", "净 RankIC", "净 IC t", "净 IC>0", "分层单调"]
        assert [row[0] for row in body] == ["0", "12"]
        # ④ 验收门槛注明判定口径，并单列 Gate 2 / Gate 3
        _, *body = md_table(markdown, "阶段一验收门槛（docs/PHASE1_SPEC.md 5.2）")
        labels = [row[0] for row in body]
        assert sum("RankIC ≥ 0.025" in label and "净收益 net_fwd_ret" in label for label in labels) == 1
        assert sum(label.startswith("Gate 2") for label in labels) == 1
        assert sum(label.startswith("Gate 3") for label in labels) == 1
        assert "offset=0 与 offset=12 均为正夏普" in labels

    def test_summary_json_numbers_can_be_recomputed_from_the_written_details(self, report):
        _, folder, _ = report
        written = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert written["target_mode"] == "net_funding" and written["freq_hours"] == 24
        assert written["oos_offsets_hours"] == OFFSETS_24H
        ppy = periods_per_year(24)
        for offset in OFFSETS_24H:
            entry = written["results"][f"offset_{offset}"]
            metrics = entry["metrics"]
            detail = folder / f"offset_{offset}"
            oos = pl.read_parquet(detail / "oos_predictions.parquet")
            assert "funding_last" in oos.columns
            valid = oos.filter(pl.col("fwd_ret").is_finite() & pl.col("funding_hold").is_finite()).with_columns(
                (pl.col("fwd_ret") - pl.col("funding_hold")).alias("net")
            )

            def ic_of(target: str, frame: pl.DataFrame = valid) -> pl.Series:
                return frame.group_by("timestamp").agg(pl.corr("score", target, method="spearman").alias("ic"))["ic"]

            price_ic, net_ic = ic_of("fwd_ret"), ic_of("net")
            assert metrics["mean_rank_ic"] == pytest.approx(price_ic.mean(), rel=1e-9)
            assert metrics["net_rank_ic"] == pytest.approx(net_ic.mean(), rel=1e-9) == pytest.approx(metrics["net_ic"]["mean_rank_ic"], rel=1e-9)
            assert metrics["net_ic"]["ic_t_stat"] == pytest.approx(
                net_ic.mean() / net_ic.std(ddof=1) * np.sqrt(net_ic.len()), rel=1e-9
            )
            # 五组分层：价格口径与净口径的年化收益都能从样本外预测重算（按分数升序分组）
            groups = valid.with_columns(
                _r=pl.col("score").rank(method="average").over("timestamp"), _n=pl.col("score").count().over("timestamp")
            ).with_columns(group=(5.0 * pl.col("_r") / pl.col("_n")).ceil().clip(1, 5).cast(pl.Int32))
            # 每组：先取各截面内的组均值，再在截面上平均（截面等权），最后 × 每年期数
            for key, col in (("quantile_ann_return", "fwd_ret"), ("net_quantile_ann_return", "net")):
                per_ts = groups.group_by("timestamp", "group").agg(pl.col(col).mean().alias("ret"))
                ann = per_ts.group_by("group").agg(pl.col("ret").mean()).sort("group")["ret"].to_numpy() * ppy
                np.testing.assert_allclose(metrics[key], ann, rtol=1e-9)
            # Gate 2 按净口径判定；价格口径的分层单调性另列
            assert metrics["acceptance"]["rank_ic_ge_0.025"] == (net_ic.mean() >= 0.025)
            assert metrics["acceptance"]["quantile_monotonic"] == metrics["net_quantile_monotonic"]
            assert isinstance(metrics["quantile_monotonic"], bool)
            # 压力测试表：各成本档的夏普 / 回撤能从账本重算
            ledger = pl.read_csv(detail / "ledger.csv", try_parse_dates=True)
            gross, funding, turn = (ledger[c].to_numpy() for c in ("gross_ret", "funding_ret", "turnover"))
            stress = {row["cost_one_way"]: row for row in entry["stress"]}
            assert sorted(stress) == [0.0005, 0.0008, 0.001, 0.0015]
            for cost, row in stress.items():
                perf = performance_metrics(gross - funding - cost * turn, ppy, turnover=turn)
                assert row["sharpe"] == pytest.approx(perf["sharpe"], rel=1e-9)
                assert row["max_drawdown"] == pytest.approx(perf["max_drawdown"], rel=1e-9)
            assert metrics["sharpe"] == pytest.approx(stress[0.0008]["sharpe"], rel=1e-9)
            # 逐折明细与汇总
            folds_csv = pl.read_csv(detail / "folds.csv", try_parse_dates=True)
            n_folds = folds_csv.height
            assert len(entry["folds"]) == n_folds
            assert entry["fold_rank_ic"]["n_folds"] == entry["fold_net_rank_ic"]["n_folds"] == n_folds
            for row, saved in zip(entry["folds"], folds_csv.iter_rows(named=True), strict=True):
                assert row["fold"] == saved["fold"] and row["n_trees"] == saved["n_trees"] == 30
                window = (pl.col("timestamp") >= dt.datetime.fromisoformat(row["test_start"])) & (
                    pl.col("timestamp") < dt.datetime.fromisoformat(row["test_end"])
                )
                assert row["test_rank_ic"] == pytest.approx(ic_of("fwd_ret", valid.filter(window)).mean(), rel=1e-9)
                assert row["test_net_rank_ic"] == pytest.approx(ic_of("net", valid.filter(window)).mean(), rel=1e-9)
                assert row["test_rank_ic"] == pytest.approx(saved["test_rank_ic"], rel=1e-9)
            for key, col in (("fold_rank_ic", "test_rank_ic"), ("fold_net_rank_ic", "test_net_rank_ic")):
                values, stats = folds_csv[col].to_numpy(), entry[key]
                assert stats["mean"] == pytest.approx(values.mean(), rel=1e-9)
                assert stats["median"] == pytest.approx(np.median(values)) and stats["min"] == pytest.approx(values.min())
                assert stats["max"] == pytest.approx(values.max()) and stats["positive_rate"] == pytest.approx((values > 0).mean())
            # 特征增益占比：全量 18 个、降序、和为 1，与落盘的明细一致
            importance = pl.read_csv(detail / "feature_importance.csv")
            shares = [row["importance"] for row in entry["feature_importance"]]
            assert len(shares) == 18 and sum(shares) == pytest.approx(1.0)
            assert shares == pytest.approx(importance["importance"].to_list(), rel=1e-12)
            assert shares == sorted(shares, reverse=True)
            assert [row["name"] for row in entry["feature_importance"]] == importance["name"].to_list()
        acceptance = written["acceptance"]
        assert written["gates"] == {
            "gate_2": acceptance["rank_ic_ge_0.025_all_offsets"] and acceptance["quantile_monotonic_all_offsets"],
            "gate_3": (
                acceptance["sharpe_ge_1.5_all_offsets"]
                and acceptance["max_drawdown_within_20pct_all_offsets"]
                and acceptance["positive_sharpe_all_offsets"]
                and acceptance["trend_consistent"]
            ),
        }
        snapshot = yaml.safe_load((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert snapshot["resolved"]["label"]["target_mode"] == "net_funding"
        assert snapshot["resolved"]["portfolio"]["short_min_funding"] == -0.0005


def test_cli_smoke_test_with_the_24h_guard_config(tmp_path):
    """真实的命令行入口：24H + 净收益标签 + inv_vol + 空头保护，两个相位 0 / 12。"""
    out_dir = tmp_path / "cli_out"
    cfg = smoke(load("D"))
    cfg["run"]["output_dir"] = str(out_dir)
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase1.py"), "--config", str(config_path),
         "--smoke-test", "--run-id", "cli", "--offset-hours", "0", "12"],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "样本外表现" in completed.stdout and "逐折样本外 RankIC 汇总" in completed.stdout
    assert "特征增益占比（offset 0" in completed.stdout
    for offset in OFFSETS_24H:
        assert (out_dir / "cli" / f"offset_{offset}" / "rank_scores.csv").exists()
