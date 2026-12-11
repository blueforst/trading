"""防泄露扰动测试（强制闸门，AGENTS.md 铁律 4）：篡改截断时刻及之后的全部价格、成交量与资金费率，
此前时刻的结果必须逐元素完全一致（误差为 0）。

覆盖共享底座的两层——两个策略分支（纯规则 CTA、AI Meta-Labeling）都建立在它们之上，任何一层的改动都要过这道闸门：
1. **数据层**（``src/data/``）：单币 Parquet → 全市场面板的构建与读取（``build_panel`` / ``read_panel``）；
   宏观日线的状态与 1H 对齐的扰动测试在 ``tests/test_macro_alignment.py``；
2. **裁判层**（``src/judge/``）：币池历史量与币池掩码 → 波动率缩放 → 执行延迟标签 → Rank 标签 → Purged 切分
   → Top-K 目标权重 → 回测账本，从面板一路走到净值。

同时检查“前缀不变性”：只提供截断时刻及之前的数据，算出的结果必须与用全量数据算出的在此前完全相同。
各分支自己的信号与撮合链路的扰动测试在各自的测试文件里（纯规则 CTA 见 ``tests/test_phase4_cta.py``）。

约定：标签与账本在时刻 t 的值本来就要用到 ``(t, t+1+H]`` 的价格，所以对它们要求的是“标签区间右端早于截断时刻”
的行逐位不变，而不是“信号时刻早于截断时刻”的行。
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.data.panel_builder import PANEL_COLUMNS, build_panel, read_panel
from src.data.synthetic import make_synthetic_panel
from src.judge.backtester import CostParams, run_backtest
from src.judge.labels import LabelParams, add_forward_returns, add_rank_labels, add_volatility_scale, rebalance_mask
from src.judge.portfolio import PortfolioParams, build_target_weights
from src.judge.splitter import WalkForwardParams, walk_forward_folds
from src.judge.universe import UniverseParams, add_symbol_history, add_universe_mask

PRICE_COLS = ["open", "high", "low", "close", "mark_close"]
VOLUME_COLS = ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]
HOUR = dt.timedelta(hours=1)
FREQ, HOLD = 8, 8  # 8H 调仓（00 / 08 / 16 UTC）、持有 8 小时
UNIVERSE = UniverseParams(min_adv_usd=20_000_000, top_n=20)
LABELS = LabelParams(hold_hours=HOLD, target_mode="net_funding")
WALK = WalkForwardParams(train_months=1, embargo_hours=24, test_months=1)
PORTFOLIO = PortfolioParams(k=3, enter_k=3, exit_k=5, min_universe=8)
COST = CostParams()
BACKWARD_COLS = [  # 只依赖同一合约 t 及之前的行
    "n_bars_cum", "adv_usd", "is_stablecoin", "price_valid", "bars_in_window", "missing_ratio", "adv_rank", "tradable",
    "log_ret_1h", "sigma_vol",
]
LABEL_COLS = ["fwd_ret", "funding_hold", "net_fwd_ret", "label"]  # 依赖 (t, t+1+H] 的价格与资金费率
LEDGER_COLS = ["gross_ret", "funding_ret", "turnover", "rebalanced", "n_long", "n_short", "gross_exposure", "net_ret", "nav"]


def tamper_future(panel: pl.DataFrame, cutoff: dt.datetime, rng: np.random.Generator) -> pl.DataFrame:
    """篡改 ``cutoff`` 及之后所有行的 OHLCV 与资金费率（不动 timestamp / symbol 与行序）。"""
    future = (panel["timestamp"] >= cutoff).to_numpy()
    n_future = int(future.sum())

    def shock(sigma: float) -> np.ndarray:
        multiplier = np.ones(panel.height)
        multiplier[future] = np.exp(rng.normal(0.0, sigma, n_future))
        return multiplier

    funding = panel["funding_rate"].to_numpy().copy()
    funding[future] = rng.uniform(-0.005, 0.005, n_future)  # 把非结算小时的 0 也改成随机值
    count = panel["count"].to_numpy().copy()
    count[future] = rng.integers(1, 99999, n_future)
    return panel.with_columns(
        [(pl.col(col) * shock(0.3)).alias(col) for col in PRICE_COLS]
        + [(pl.col(col) * shock(1.0)).alias(col) for col in VOLUME_COLS]
        + [
            pl.Series("funding_rate", funding, dtype=pl.Float64),
            pl.Series("count", count, dtype=pl.Int64),
        ]
    )


def assert_identical(expected: pl.DataFrame, actual: pl.DataFrame, cols: list[str], keys: tuple[str, ...] = ("timestamp", "symbol")) -> None:
    """逐元素完全一致：行键相同，null 位置相同，非 null 数值误差为 0（NaN 视为缺失）。"""
    assert expected.height == actual.height
    for name in keys:
        assert expected[name].to_list() == actual[name].to_list()
    for col in cols:
        left, right = expected[col], actual[col]
        assert left.is_null().to_list() == right.is_null().to_list(), f"{col}: 缺失位置不一致"
        left, right = left.drop_nulls(), right.drop_nulls()
        if left.dtype.is_numeric():
            np.testing.assert_array_equal(left.to_numpy(), right.to_numpy(), err_msg=col)  # 误差为 0
        else:
            assert left.to_list() == right.to_list(), col


def cutoffs(panel: pl.DataFrame, rng: np.random.Generator, k: int = 3) -> list[dt.datetime]:
    """第 45 ~ 85 天之间的 k 个整点（任意小时，不落在调仓相位、日界或月界上）。"""
    stamps = sorted(panel["timestamp"].unique().to_list())
    return [stamps[i] for i in rng.choice(np.arange(45 * 24, 85 * 24), size=k, replace=False)]


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    # 40 个合约 × 100 天（2024-01-01 起，跨 4 个自然月）：含 BTC、稳定币、中途上市 / 下架、随机缺线、4H 结算等情形
    return make_synthetic_panel(n_symbols=40, n_hours=24 * 100, seed=11).sort(["symbol", "timestamp"])


# --------------------------------------------------------------------------------------
# 数据层：单币 Parquet → 全市场面板
# --------------------------------------------------------------------------------------
def write_raw_store(root: Path, panel: pl.DataFrame) -> Path:
    """按 kline_data 的落盘布局写单币按月 Parquet：``<root>/raw/binance/<symbol_id>/1h/<YYYY>/<MM>/data.parquet``。"""
    frame = panel.with_columns(year=pl.col("timestamp").dt.year(), month=pl.col("timestamp").dt.month())
    for (symbol, _, _), part in frame.partition_by(["symbol", "year", "month"], as_dict=True).items():
        symbol_dir = symbol.replace("/", "").replace(":", "_")  # 与 kline_data.sanitize_symbol_id 一致
        out = root / "raw" / "binance" / symbol_dir / "1h" / str(part["year"][0]) / f"{part['month'][0]:02d}" / "data.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        part.drop("year", "month").with_columns(pl.col("timestamp").dt.replace_time_zone(None)).write_parquet(out)
    return root


def test_built_panel_is_unchanged_by_future_tampering(panel, tmp_path):
    """单币 Parquet 里 cutoff 及之后的行全部改掉再重建面板：cutoff 之前的行（全部列）逐位不变。"""
    cutoff = cutoffs(panel, np.random.default_rng(11), k=1)[0]
    clean, tampered = tmp_path / "clean", tmp_path / "tampered"
    build_panel(write_raw_store(tmp_path / "raw_clean", panel), clean)
    build_panel(write_raw_store(tmp_path / "raw_tampered", tamper_future(panel, cutoff, np.random.default_rng(3))), tampered)

    before = read_panel(clean, end=cutoff - HOUR)
    assert before.height > 20_000
    assert_identical(before, read_panel(tampered, end=cutoff - HOUR), PANEL_COLUMNS)
    # 正向对照：cutoff 及之后的行确实变了（测试不是空转）
    after = read_panel(clean, start=cutoff), read_panel(tampered, start=cutoff)
    assert after[0].height == after[1].height > 0
    for col in (*PRICE_COLS, *VOLUME_COLS, "funding_rate", "count"):
        assert not after[0][col].equals(after[1][col]), col


# --------------------------------------------------------------------------------------
# 裁判层：币池 → 标签 → 切分 → 权重 → 账本
# --------------------------------------------------------------------------------------
def judge_chain(panel: pl.DataFrame) -> dict:
    """面板 → 币池 → 波动率缩放 → 执行延迟标签 → Rank 标签 → Purged 切分 → Top-K 目标权重 → 回测账本。

    分数是纯后视的“过去 24 个调仓截面的对数收益取负”，只用 t 及之前的价格，不借助任何模型。
    """
    history = add_symbol_history(panel.sort(["symbol", "timestamp"]), UNIVERSE)
    grid = add_universe_mask(history.filter(rebalance_mask(FREQ, 0)), history, UNIVERSE)
    labelled = add_rank_labels(add_forward_returns(add_volatility_scale(grid, LABELS), history, LABELS), LABELS)
    scores = labelled.with_columns(
        score=-(pl.col("close").log() - pl.col("close").log().shift(24).over("symbol")),
        exec_ok=pl.col("fwd_ret").is_not_null(),
    )
    targets = build_target_weights(scores.select("timestamp", "symbol", "score", "tradable", "exec_ok"), PORTFOLIO)
    result = run_backtest(
        targets.weights, labelled.select("timestamp", "symbol", "fwd_ret", "funding_hold"), COST, freq_hours=FREQ
    )
    return {
        "grid": labelled,
        "folds": walk_forward_folds(labelled["timestamp"], WALK, hold_hours=LABELS.hold_hours),
        "weights": targets.weights,
        "ledger": result.ledger,
        "nav": result.nav,
    }


@pytest.fixture(scope="module")
def base(panel) -> dict:
    chain = judge_chain(panel)
    assert chain["grid"].filter(pl.col("tradable")).height > 1000 and chain["weights"].height > 500
    assert len(chain["folds"]) == 3 and chain["ledger"].height > 250  # 2 ~ 4 月各一个测试窗；每个调仓截面一行账本
    return chain


def assert_prefix_identical(base: dict, other: dict, cutoff: dt.datetime, *, truncated: bool) -> None:
    """``other``（篡改未来或截断后的链路）在 cutoff 之前必须与 ``base`` 逐位相同。

    篡改不改变行结构，所以 cutoff 之前的权重与账本整行可比。截断会拿走 cutoff 之后的 K 线：链路里的 ``exec_ok``
    （“本期可以建仓和平仓”，即 ``fwd_ret`` 有效）要用到平仓那根 K 线是否存在，所以标签区间越过 cutoff 的截面
    输入已经不同——对这些截面只比较输入完全落在 cutoff 之前的部分：权重与账本行都要求 ``t + 1 + H < cutoff``
    （该行的调仓与上一期持仓损益用到的 K 线都不晚于 cutoff）。
    """
    horizon = dt.timedelta(hours=HOLD + 1)
    before, safe = pl.col("timestamp") < cutoff, pl.col("label_end_ts") < cutoff
    settled = pl.col("timestamp") < cutoff - horizon
    decided = settled if truncated else before  # 权重与账本行在 cutoff 之前可比的范围
    assert base["grid"].filter(before).height > 500 and base["grid"].filter(safe).height > 500
    assert base["weights"].filter(decided).height > 100 and base["ledger"].filter(decided).height > 100
    assert_identical(base["grid"].filter(before), other["grid"].filter(before), BACKWARD_COLS)
    assert_identical(base["grid"].filter(safe), other["grid"].filter(safe), LABEL_COLS)
    assert_identical(base["weights"].filter(decided), other["weights"].filter(decided), ["weight"])
    assert_identical(base["ledger"].filter(decided), other["ledger"].filter(decided), LEDGER_COLS, keys=("timestamp",))
    kept = int((base["ledger"]["timestamp"] < cutoff - (horizon if truncated else dt.timedelta(0))).sum())
    for cost, nav in base["nav"].items():
        np.testing.assert_array_equal(nav[:kept], other["nav"][cost][:kept])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_judge_chain_is_unchanged_by_future_tampering(panel, base, seed):
    """篡改 cutoff 及之后的全部价格、成交量、资金费率：币池、波动率、标签、权重与账本在 cutoff 之前逐位不变。"""
    rng = np.random.default_rng(seed)
    for cutoff in cutoffs(panel, rng):
        tampered = judge_chain(tamper_future(panel, cutoff, rng))
        assert_prefix_identical(base, tampered, cutoff, truncated=False)
        assert base["folds"] == tampered["folds"]  # 切分只由样本出现过的自然月决定
        # 正向对照：标签区间越过 cutoff 的行、cutoff 之后的币池排名与账本确实被改动（测试不是空转）
        risky = ~(pl.col("label_end_ts") < cutoff)
        assert base["grid"].filter(risky).height > 0
        crossing = base["grid"].filter(risky).select("fwd_ret", "funding_hold")
        assert not crossing.equals(tampered["grid"].filter(risky).select("fwd_ret", "funding_hold"))
        after = pl.col("timestamp") >= cutoff
        assert not base["grid"].filter(after)["adv_rank"].equals(tampered["grid"].filter(after)["adv_rank"])
        assert not base["ledger"].filter(after).equals(tampered["ledger"].filter(after))
        assert base["nav"][COST.fee_one_way][-1] != tampered["nav"][COST.fee_one_way][-1]


def test_prefix_invariance_of_the_judge_chain(panel, base):
    """只给 cutoff 及之前的数据：后视量、标签、权重、账本与切分在 cutoff 之前都与全量计算完全相同。"""
    for cutoff in cutoffs(panel, np.random.default_rng(7)):
        truncated = judge_chain(panel.filter(pl.col("timestamp") <= cutoff))
        assert_prefix_identical(base, truncated, cutoff, truncated=True)
        assert len(truncated["folds"]) < len(base["folds"])  # 没有出现只有未来月份才有的折
        assert truncated["folds"] == base["folds"][: len(truncated["folds"])]


def test_tampering_itself_changes_future_rows(panel: pl.DataFrame):
    cutoff = panel["timestamp"][int(panel.height * 0.8)]
    tampered = tamper_future(panel, cutoff, np.random.default_rng(5))
    for col in (*PRICE_COLS, *VOLUME_COLS, "funding_rate", "count"):
        future_only = pl.col("timestamp") >= cutoff
        assert not tampered.filter(future_only)[col].equals(panel.filter(future_only)[col]), col
    # 截断时刻之前的行未被触碰
    past = pl.col("timestamp") < cutoff
    assert tampered.filter(past).equals(panel.filter(past))
