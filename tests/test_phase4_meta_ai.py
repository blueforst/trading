"""阶段四 Stage 2 · 分支二（AI Meta-Labeling + 因果前向 HMM）的隔离、防泄露与口径测试（docs/PHASE4_STAGE2_SPEC.md 第 3 节）。

覆盖：
1. **分支隔离**：AST 静态扫描 ``src/cta/`` 与 ``src/meta_ai/``（及两个入口脚本），断言互无跨分支 import，
   ``src.*`` 的依赖只落在共享底座与各自分支；子进程里导入一个分支不会加载另一个分支；
2. **与分支一逐位一致**：独立重算的 4H 柱与共用指标在同一面板上和 ``src.cta.signals`` 逐元素逐位相同；
3. **16 个特征零前视**：篡改 cutoff 及之后的全部 1H 行情、成交量、资金费率与宏观日线，cutoff 之前的特征逐位不变；
   连同逐折 HMM 与 Walk-Forward 预测一起做端到端扰动；
4. **HMM**：前向过滤的前缀不变性与零前视、对照“枚举全部状态序列”的独立参照、EM 一步对照未缩放的 Baum-Welch 参照、
   对数似然单调、按 ``er_20`` 均值锁定状态编号（防 label switching）；
5. **Purged Walk-Forward**：跨折未平仓单绝不进训练集（``exit_time < T_k`` 严格小于）、HMM 只用 ``T_k`` 之前的 BTC 柱；
6. **口径与锁定**：指标 / 映射 / AUC / Brier 手算、LightGBM 超参与配置等于规格书锁定值、确定性、宏观 22:00 UTC 对齐；
7. ``run_phase4_meta_ai.py --smoke-test`` 端到端冒烟（文件接口链路，10 秒内，不写 ``outputs/`` 与 ``reports/``）。

生成候选池时复用分支一的引擎（测试可以同时导入两个分支，分支代码自己不行）。
"""
from __future__ import annotations

import ast
import datetime as dt
import io
import itertools
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml
from rich.console import Console
from sklearn.metrics import roc_auc_score

from scripts.run_phase4_meta_ai import _smoke_config, main as ai_cli, smoke_test
from src.config import REPO_ROOT, load_config, resolve_path
from src.cta import backtester as cta
from src.cta import pipeline as cp
from src.cta import signals as cs
from src.cta.universe import UniverseParams, monthly_pools, pool_members
from src.data.macro import MacroParams, add_macro_states, align_macro_hourly, make_synthetic_macro
from src.data.synthetic import BTC_SYMBOL, make_synthetic_panel
from src.meta_ai import features as mf
from src.meta_ai import hmm as mh
from src.meta_ai import pipeline as mp
from src.meta_ai import train as mt

UTC = dt.timezone.utc
HOUR = dt.timedelta(hours=1)
POOL = UniverseParams(min_adv_usd=100_000_000, top_n=10)
A1_CONFIG = REPO_ROOT / "configs" / "meta_ai" / "p4s2_ai_a1_filter.yaml"
A2_CONFIG = REPO_ROOT / "configs" / "meta_ai" / "p4s2_ai_a2_sizing.yaml"
RUN3_CONFIG = REPO_ROOT / "configs" / "cta" / "p4_cta_ls_fguard.yaml"
LOCKED_MODEL = dict(  # 规格书 3.4 逐项锁定的 LightGBM 超参
    objective="binary", max_depth=3, num_leaves=7, min_child_samples=40, learning_rate=0.03, n_estimators=150, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1,
)
LOCKED_HMM = dict(n_states=2, max_iter=50, tol=1e-6, seed=42, var_floor=1e-6)
VOL_KEYS = {
    "sizing.vol_target_ann": 0.18, "sizing.vol_lookback_days": 30, "sizing.vol_min_days": 20, "sizing.vol_scale_min": 0.25,
    "sizing.vol_scale_max": 1.0,
}
SIGNED_FEATURES = (  # 翻转方向后恰好取负的 10 个特征（breakout_atr 换的是通道的另一侧，不在此列）
    "tsmom_score_signed", "side_sign", "dist_ema20_atr_signed", "delta_ratio_signed", "cvd_div_12", "funding_signed",
    "funding_pct_rank_180", "btc_trend_align", "macro_qqq_z_signed",
)
UNSIGNED_FEATURES = ("er_20", "er_60", "atr_pct_rank_180", "vol_expansion_20", "macro_vix_z")


def quiet_console() -> Console:
    return Console(file=io.StringIO(), width=250)


def flat(cfg: dict, prefix: str = "") -> dict:
    out: dict[str, object] = {}
    for key, value in cfg.items():
        out.update(flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {f"{prefix}{key}": value})
    return out


def assert_same(a: pl.DataFrame, b: pl.DataFrame, columns=None) -> None:
    """两个表的指定列逐元素逐位相同（null 对 null、NaN 对 NaN）。"""
    names = list(columns) if columns is not None else a.columns
    assert a.height == b.height, f"行数不同：{a.height} vs {b.height}"
    for name in names:
        x, y = a[name], b[name]
        if x.dtype.is_float():
            assert np.array_equal(x.to_numpy(), y.to_numpy(), equal_nan=True), f"列 {name} 不相同"
        else:
            assert x.eq_missing(y).all(), f"列 {name} 不相同"


def values(frame: pl.DataFrame, column: str) -> np.ndarray:
    """浮点列 → numpy（null 记 NaN）。"""
    return frame[column].to_numpy().astype(float)


def exactly(a, b) -> bool:
    """逐位相同（NaN 对 NaN 也算相同；pytest.approx 不把 NaN 当相等）。"""
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


def signal_us(frame: pl.DataFrame) -> np.ndarray:
    return frame["signal_time"].cast(mf.TS_US).dt.epoch("us").to_numpy().astype(np.int64)


# --------------------------------------------------------------------------------------
# 合成世界：候选池（分支一 P4-Run3 规则）+ 4H 柱表 + 15 个特征 + 宏观日线
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def world() -> SimpleNamespace:
    panel = make_synthetic_panel(n_symbols=40, n_hours=24 * 200, seed=7)
    first, last = panel["timestamp"].min(), panel["timestamp"].max()
    start = first + dt.timedelta(days=32)  # 候选池从第 32 天起跑：样本外起点之前的候选单充当预热期训练集
    oos_start = first + dt.timedelta(days=62)
    pools = monthly_pools(panel, start, last, POOL)
    members = pool_members(pools)
    signals = cs.compute_signals(panel, cs.SignalParams())
    symbols = sorted({symbol for group in members.values() for symbol in group} | {BTC_SYMBOL})
    bars = cta.build_hourly_bars(panel, symbols, start, last)
    result = cta.run_engine(
        bars, signals, members, cta.RuleParams(funding_crowd_guard=True), cta.SizingParams(), cta.EngineParams(), 0.0008
    )
    macro_params = MacroParams(file=REPO_ROOT / "outputs" / "unused_macro.parquet", start=(first - dt.timedelta(days=120)).date(), end=last.date())
    macro = add_macro_states(make_synthetic_macro(macro_params, seed=11), macro_params)
    frame = mp.prepare_candidates(result.trades.select(mp.CANDIDATE_COLUMNS))
    table = mf.symbol_table(panel, symbols, mf.BarParams())
    btc_time_us, btc_obs = mf.btc_observations(table, BTC_SYMBOL)
    return SimpleNamespace(
        panel=panel, first=first, last=last, start=start, oos_start=oos_start, window_end=last + HOUR, trades=result.trades,
        symbols=symbols, macro_params=macro_params, macro=macro, frame=frame, table=table,
        enriched=mf.attach_features(frame, table, macro, btc_symbol=BTC_SYMBOL), btc_time_us=btc_time_us, btc_obs=btc_obs,
    )


def run_wf(frame: pl.DataFrame, world: SimpleNamespace) -> mt.WalkForwardResult:
    """合成世界上的 Walk-Forward（预热期候选单不到 100 笔，所以把降级门槛降到 20 让模型真的被训练）。"""
    return mt.walk_forward(frame, world.btc_time_us, world.btc_obs, world.oos_start, world.window_end, wf=mt.WalkForwardParams(min_train_samples=20))


def tamper_panel(panel: pl.DataFrame, cutoff: dt.datetime, seed: int = 3) -> pl.DataFrame:
    """篡改 ``timestamp >= cutoff`` 的全部 1H 行情：价格整体跳变、成交额与主动买入额放大 / 缩小、资金费率变号放大。"""
    rng = np.random.default_rng(seed)
    names = panel["symbol"].unique().to_list()
    price = {name: float(rng.uniform(0.5, 1.8)) for name in names}
    volume = {name: float(rng.uniform(0.1, 9.0)) for name in names}
    touched = pl.col("timestamp") >= cutoff

    def scaled(column: str, mapping: dict[str, float]) -> pl.Expr:
        return pl.when(touched).then(pl.col(column) * pl.col("symbol").replace_strict(mapping, default=1.0)).otherwise(pl.col(column))

    return panel.with_columns(
        *[scaled(column, price).alias(column) for column in ("open", "high", "low", "close")],
        *[scaled(column, volume).alias(column) for column in ("quote_volume", "taker_buy_quote_volume")],
        pl.when(touched).then(-pl.col("funding_rate") * 7.0).otherwise(pl.col("funding_rate")).alias("funding_rate"),
    )


def tamper_macro(daily: pl.DataFrame, cutoff: dt.datetime, seed: int = 5) -> pl.DataFrame:
    """篡改 cutoff 之后才可见的宏观日线（交易日 D 的日线在 D 22:00 UTC 才可见）。"""
    rng = np.random.default_rng(seed)
    factor = {name: float(rng.uniform(0.5, 1.6)) for name in daily["name"].unique().to_list()}
    visible_after = (pl.col("date").cast(pl.Datetime("us")) + pl.duration(hours=22)) > cutoff.replace(tzinfo=None)
    return daily.with_columns(
        *[
            pl.when(visible_after).then(pl.col(column) * pl.col("name").replace_strict(factor, default=1.0)).otherwise(pl.col(column))
            .alias(column)
            for column in ("open", "high", "low", "close", "adj_close")
        ]
    )


def tampered_world(world: SimpleNamespace, cutoff: dt.datetime) -> SimpleNamespace:
    """把 cutoff 之后的一切（1H 行情、资金费率、宏观日线）全部篡改后的特征表与 BTC 观测。"""
    table = mf.symbol_table(tamper_panel(world.panel, cutoff), world.symbols, mf.BarParams())
    macro = add_macro_states(tamper_macro(world.macro, cutoff), world.macro_params)
    btc_time_us, btc_obs = mf.btc_observations(table, BTC_SYMBOL)
    return SimpleNamespace(
        frame=mf.attach_features(world.frame, table, macro, btc_symbol=BTC_SYMBOL), btc_time_us=btc_time_us, btc_obs=btc_obs,
    )


# --------------------------------------------------------------------------------------
# 1. 分支隔离
# --------------------------------------------------------------------------------------
BRANCHES = {"src.cta": REPO_ROOT / "src" / "cta", "src.meta_ai": REPO_ROOT / "src" / "meta_ai"}
SHARED = {"src", "src.config", "src.data", "src.judge"}


def imported_modules(path: Path) -> set[str]:
    """文件里出现的全部被导入模块（相对导入按文件所在的包解析成绝对模块名；``from x import y`` 同时记 ``x.y``）。"""
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = list(path.relative_to(REPO_ROOT).with_suffix("").parts[:-1])
            base = package[: len(package) - node.level + 1]  # level = 1 是当前包，2 是上一级，依此类推
            module = ".".join([*base, node.module] if node.module else base)
            out.add(module)
            out.update(f"{module}.{alias.name}" for alias in node.names)
    return out


def src_roots(modules: set[str]) -> set[str]:
    """``src.*`` 模块的顶层包（``src.cta.signals`` → ``src.cta``）。"""
    return {".".join(name.split(".")[:2]) for name in modules if name == "src" or name.startswith("src.")}


@pytest.mark.parametrize("branch", sorted(BRANCHES))
def test_branches_never_import_each_other(branch):
    """AST 静态断言：每个分支的 ``src.*`` 依赖只落在共享底座（config / data / judge）与它自己，绝不跨分支。"""
    other = "src.meta_ai" if branch == "src.cta" else "src.cta"
    files = sorted(BRANCHES[branch].rglob("*.py"))
    assert files
    for path in files:
        roots = src_roots(imported_modules(path))
        assert other not in roots, f"{path} 导入了另一个分支"
        assert roots <= SHARED | {branch}, f"{path} 的依赖超出共享底座与自身分支：{roots}"


@pytest.mark.parametrize(
    "script, own",
    (
        ("run_phase4_cta.py", "src.cta"), ("compare_cta.py", "src.cta"), ("compare_phase4_s2.py", "src.cta"),
        ("run_phase4_meta_ai.py", "src.meta_ai"),
    ),
)
def test_entry_scripts_each_touch_only_their_own_branch(script, own):
    """入口脚本至多依赖一个分支（双分支对比脚本也只属于分支一：分支二的数字经 JSON 文件读入）。"""
    roots = src_roots(imported_modules(REPO_ROOT / "scripts" / script))
    assert roots <= SHARED | {own}, f"{script} 的依赖：{roots}"


@pytest.mark.parametrize("first, other", (("src.cta.pipeline", "src.meta_ai"), ("src.meta_ai.pipeline", "src.cta")))
@pytest.mark.slow
def test_importing_one_branch_never_loads_the_other(first, other):
    """子进程里只导入一个分支：另一个分支的任何模块都不应出现在 ``sys.modules`` 里。"""
    code = f"import sys, {first}; print([m for m in sys.modules if m == {other!r} or m.startswith({other + '.'!r})])"
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "[]"


def test_branch_configs_cannot_override_the_macro_alignment():
    """分支配置里没有 macro 段：宏观对齐口径只在共享配置 configs/base.yaml 里声明。"""
    files = sorted((REPO_ROOT / "configs" / "cta").glob("*.yaml")) + sorted((REPO_ROOT / "configs" / "meta_ai").glob("*.yaml"))
    assert A1_CONFIG in files and A2_CONFIG in files
    for path in files:
        assert "macro" not in load_config(path), f"{path.name} 出现了 macro 段"


# --------------------------------------------------------------------------------------
# 2. 与分支一逐位一致
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("lookbacks, donchian", (((18, 60, 180), 20), ((30, 90, 240), 60)))
@pytest.mark.slow
def test_bars_and_shared_indicators_are_bit_identical_to_the_cta_branch(world, lookbacks, donchian):
    cta_params = cs.SignalParams(tsmom_lookbacks=lookbacks, donchian_window=donchian)
    ours = mf.BarParams(tsmom_lookbacks=lookbacks, donchian_window=donchian)
    assert_same(cs.aggregate_bars(world.panel, cta_params), mf.aggregate_bars(world.panel, ours))
    theirs = cs.compute_signals(world.panel, cta_params)
    mine = mf.add_indicators(mf.aggregate_bars(world.panel, ours), ours)
    assert list(theirs.columns) == list(cs.signal_columns(cta_params)) and len(theirs.columns) == 25
    assert set(theirs.columns) <= set(mine.columns)  # 分支一的每一列在这里都有同名、逐位相同的对应列
    assert_same(theirs, mine, theirs.columns)


def test_bar_params_reject_bad_values():
    with pytest.raises(ValueError, match="tsmom_lookbacks"):
        mf.BarParams(tsmom_lookbacks=(18, 18))
    with pytest.raises(ValueError, match="整除"):
        mf.BarParams(bar_hours=5)


# --------------------------------------------------------------------------------------
# 3. 新增指标的手算
# --------------------------------------------------------------------------------------
def test_midrank_pct_hand_example_with_ties_and_missing():
    got = mf.midrank_pct(np.array([3.0, 1.0, 2.0, 2.0, 5.0, 4.0]), 3)
    assert np.isnan(got[:2]).all()
    assert got[2:] == pytest.approx([0.5, 2.0 / 3.0, 2.5 / 3.0, 0.5])  # 窗口 [3,1,2] [1,2,2] [2,2,5] [2,5,4]
    gapped = mf.midrank_pct(np.array([3.0, np.nan, 2.0, 2.0, 5.0, 4.0]), 3)
    assert np.isnan(gapped[:4]).all() and gapped[4:] == pytest.approx([2.5 / 3.0, 0.5])  # 含缺失的窗口一律 NaN
    assert np.isnan(mf.midrank_pct(np.array([1.0, 2.0]), 3)).all()  # 不满窗


@pytest.mark.slow
def test_new_indicators_match_hand_formulas(world):
    part = world.table.filter(pl.col("symbol") == "S005/USDT:USDT").sort("bar_time")
    close, atr = part["close"].to_numpy(), part["atr"].to_numpy()
    delta, log_ret = part["delta_ratio"].to_numpy(), part["log_ret"].to_numpy()
    quote, funding = part["quote_volume"].to_numpy(), part["funding_last"].to_numpy()
    atr_pct = atr / close

    def midrank(series: np.ndarray, t: int) -> float:
        window = series[t - 179 : t + 1]
        return (np.sum(window < series[t]) + 0.5 * np.sum(window == series[t])) / 180

    for t in (300, 777, 1100):
        assert part["er_60"][t] == pytest.approx(abs(close[t] - close[t - 60]) / np.abs(np.diff(close[t - 60 : t + 1])).sum(), rel=1e-12)
        assert part["atr_pct"][t] == pytest.approx(atr[t] / close[t], rel=1e-15)
        dz = (delta[t] - delta[t - 11 : t + 1].mean()) / delta[t - 11 : t + 1].std(ddof=1)
        rz = (log_ret[t] - log_ret[t - 11 : t + 1].mean()) / log_ret[t - 11 : t + 1].std(ddof=1)
        assert part["cvd_divergence"][t] == pytest.approx(dz - rz, rel=1e-12)
        assert part["vol_expansion_20"][t] == pytest.approx(quote[t] / quote[t - 19 : t + 1].mean(), rel=1e-12)
        assert part["atr_pct_rank_180"][t] == pytest.approx(midrank(atr_pct, t))
        assert part["funding_pct_rank_180"][t] == pytest.approx(midrank(funding, t))
        assert 0.0 < part["atr_pct_rank_180"][t] <= 1.0 and 0.0 < part["funding_pct_rank_180"][t] <= 1.0


@pytest.mark.slow
def test_new_indicators_are_null_before_their_windows_fill_and_never_explode(world):
    per_symbol = world.table.filter(pl.col("symbol") == "S005/USDT:USDT").sort("bar_time")
    first_atr = next(i for i, value in enumerate(per_symbol["atr"].to_list()) if value is not None)
    assert all(value is None for value in per_symbol["er_60"][:60]) and per_symbol["er_60"][60] is not None
    assert all(value is None for value in per_symbol["atr_pct_rank_180"][: first_atr + 179])
    assert per_symbol["atr_pct_rank_180"][first_atr + 179] is not None
    assert all(value is None for value in per_symbol["vol_expansion_20"][:19]) and per_symbol["vol_expansion_20"][19] is not None
    assert world.table["vol_expansion_20"].max() < 10.0  # 不满窗的均值被 max_horizontal 跳过时会退化成除以 eps 的巨值
    assert world.table.select(pl.col("atr_pct").is_null().sum() == pl.col("atr").is_null().sum()).item()


# --------------------------------------------------------------------------------------
# 16 个特征的接线与手算恒等式
# --------------------------------------------------------------------------------------
@pytest.mark.slow
def test_feature_wiring_against_the_indicator_table(world):
    frame = world.enriched
    table = world.table.with_columns(pl.col("close_time").cast(mf.TS_US))
    d = values(frame, "side_sign")
    own = frame.select("symbol", pl.col("signal_time").cast(mf.TS_US).alias("close_time")).join(table, on=["symbol", "close_time"], how="left")
    assert own["close"].null_count() == 0  # 每笔候选单都找到了自己的信号柱
    close = own["close"].to_numpy()
    assert values(frame, "tsmom_score_signed") == pytest.approx(d * own["score"].to_numpy(), rel=0, abs=0)
    assert (d == np.where(frame["side"] == "long", 1.0, -1.0)).all()
    breakout = np.where(d > 0, close - own["donchian_high"].to_numpy(), own["donchian_low"].to_numpy() - close) / own["atr"].to_numpy()
    assert values(frame, "breakout_atr") == pytest.approx(breakout, rel=0, abs=0)
    assert values(frame, "breakout_atr").min() >= 0.0  # 候选单都是突破单：收盘在通道之外
    assert values(frame, "dist_ema20_atr_signed") == pytest.approx(d * own["dist_ema20_atr"].to_numpy(), rel=0, abs=0)
    for name in ("er_20", "er_60", "atr_pct_rank_180", "vol_expansion_20"):
        assert exactly(values(frame, name), own[name].to_numpy()), name
    assert values(frame, "delta_ratio_signed") == pytest.approx(d * own["delta_ratio"].to_numpy(), rel=0, abs=0)
    assert values(frame, "cvd_div_12") == pytest.approx(d * own["cvd_divergence"].to_numpy(), rel=0, abs=0)
    assert values(frame, "funding_signed") == pytest.approx(d * own["funding_last"].to_numpy(), rel=0, abs=0)
    assert values(frame, "funding_pct_rank_180") == pytest.approx(d * (own["funding_pct_rank_180"].to_numpy() - 0.5), rel=0, abs=0)
    btc = table.filter(pl.col("symbol") == BTC_SYMBOL).select("close_time", pl.col("score").alias("btc_score"))
    joined = frame.select(pl.col("signal_time").cast(mf.TS_US).alias("close_time")).join(btc, on="close_time", how="left")
    assert values(frame, "btc_trend_align") == pytest.approx(d * joined["btc_score"].to_numpy(), rel=0, abs=0)
    aligned = align_macro_hourly(world.macro, frame["signal_time"]).with_columns(pl.col("timestamp").cast(mf.TS_US))
    macro = frame.select(pl.col("signal_time").cast(mf.TS_US)).join(aligned, left_on="signal_time", right_on="timestamp", how="left")
    assert macro.height == frame.height
    assert exactly(values(frame, "macro_qqq_z_signed"), d * macro["qqq_ret_5d_z"].to_numpy())
    assert exactly(values(frame, "macro_vix_z"), macro["vix_log_z"].to_numpy())
    assert set(mf.FEATURES) == set(mf.TABLE_FEATURES) | {mf.HMM_FEATURE} and len(mf.FEATURES) == 16
    assert list(frame.columns[-len(mf.TABLE_FEATURES) :]) == list(mf.TABLE_FEATURES)  # 15 个特征按固定顺序追加在表尾


def test_signed_features_flip_with_side_and_unsigned_do_not(world):
    flipped = mf.attach_features(
        world.frame.with_columns(pl.when(pl.col("side") == "long").then(pl.lit("short")).otherwise(pl.lit("long")).alias("side")),
        world.table, world.macro, btc_symbol=BTC_SYMBOL,
    )
    for name in SIGNED_FEATURES:
        assert exactly(values(flipped, name), -values(world.enriched, name)), name
    for name in UNSIGNED_FEATURES:
        assert exactly(values(flipped, name), values(world.enriched, name)), name
    assert set(SIGNED_FEATURES + UNSIGNED_FEATURES + ("breakout_atr",)) == set(mf.TABLE_FEATURES)
    assert (values(flipped, "breakout_atr") < 0.0).all()  # 反过来看：收盘价在另一侧通道的内侧


def test_btc_candidate_sees_its_own_trend_score(world):
    bar = world.table.filter((pl.col("symbol") == BTC_SYMBOL) & pl.col("score").is_not_null()).sort("bar_time").row(500, named=True)
    cand = pl.DataFrame({"symbol": [BTC_SYMBOL, BTC_SYMBOL], "side": ["long", "short"], "signal_time": [bar["close_time"]] * 2})
    out = mf.attach_features(cand, world.table, world.macro, btc_symbol=BTC_SYMBOL)
    assert out["btc_trend_align"].to_list() == out["tsmom_score_signed"].to_list()
    assert out["btc_trend_align"][0] == pytest.approx(bar["score"], rel=0, abs=0)


def test_attach_features_rejects_unknown_bars_and_sides(world):
    good = world.frame.select("symbol", "side", "signal_time").head(1)
    with pytest.raises(ValueError, match="找不到闭合时刻等于 signal_time"):
        mf.attach_features(good.with_columns((pl.col("signal_time") + HOUR).alias("signal_time")), world.table, None, btc_symbol=BTC_SYMBOL)
    with pytest.raises(ValueError, match="long / short"):
        mf.attach_features(good.with_columns(pl.lit("buy").alias("side")), world.table, None, btc_symbol=BTC_SYMBOL)
    with pytest.raises(ValueError, match="缺少列"):
        mf.attach_features(good.drop("side"), world.table, None, btc_symbol=BTC_SYMBOL)
    assert mf.attach_features(good, world.table, None, btc_symbol=BTC_SYMBOL)["macro_vix_z"][0] is None  # 不给宏观日线：两个宏观特征为 null
    assert mf.feature_matrix(world.enriched.head(3).with_columns(pl.lit(None).alias("hmm_chop_prob"))).shape == (3, 16)


def test_macro_features_follow_the_22utc_rule(world):
    """交易日 D 的宏观日线在 D 22:00 UTC 才可见：D 日 20:00 闭合的信号柱用不到它，次日 00:00 的才用得到。"""
    day, previous, symbol = dt.date(2024, 3, 13), dt.date(2024, 3, 12), "S005/USDT:USDT"
    cand = pl.DataFrame(
        {"symbol": [symbol] * 2, "side": ["long", "short"],
         "signal_time": [dt.datetime(2024, 3, 13, 20, tzinfo=UTC), dt.datetime(2024, 3, 14, tzinfo=UTC)]},
        schema_overrides={"signal_time": pl.Datetime("ms", "UTC")},
    )
    out = mf.attach_features(cand, world.table, world.macro, btc_symbol=BTC_SYMBOL)

    def state(name: str, date: dt.date):
        column = "qqq_ret_5d_z" if name == "QQQ" else "vix_log_z"
        return world.macro.filter((pl.col("name") == name) & (pl.col("date") == date))[column][0]

    assert state("QQQ", day) != state("QQQ", previous) and state("VIX", day) != state("VIX", previous)  # 两天确实不同
    assert out["macro_qqq_z_signed"].to_list() == [state("QQQ", previous), -state("QQQ", day)]  # 第二笔是空单：带方向符号
    assert out["macro_vix_z"].to_list() == [state("VIX", previous), state("VIX", day)]
    # 22:00 整点可见、21:59:59.999999 不可见：共享底座对齐函数的口径原样传到特征里
    late = align_macro_hourly(world.macro, [dt.datetime(2024, 3, 13, 21, 59, 59, 999999, tzinfo=UTC)])["vix_log_z"][0]
    sharp = align_macro_hourly(world.macro, [dt.datetime(2024, 3, 13, 22, tzinfo=UTC)])["vix_log_z"][0]
    assert late == state("VIX", previous) and sharp == state("VIX", day)


@pytest.mark.parametrize("offset_days, hour", ((12, 0), (47, 8), (95, 16)))
def test_features_have_zero_lookahead(world, offset_days, hour):
    """篡改 cutoff 及之后的全部 1H 行情 / 成交额 / 资金费率与宏观日线，cutoff 及之前的 15 个特征逐位不变。"""
    cutoff = world.oos_start + dt.timedelta(days=offset_days, hours=hour)
    tampered = tampered_world(world, cutoff).frame
    before, after = world.enriched.filter(pl.col("signal_time") <= cutoff), tampered.filter(pl.col("signal_time") <= cutoff)
    assert before.height >= 20
    assert_same(before, after, mf.TABLE_FEATURES)
    later, tampered_later = world.enriched.filter(pl.col("signal_time") > cutoff), tampered.filter(pl.col("signal_time") > cutoff)
    assert later.height >= 5 and any(  # 扰动确实改变了 cutoff 之后的特征
        not np.array_equal(values(later, name), values(tampered_later, name), equal_nan=True) for name in mf.TABLE_FEATURES
    )


@pytest.mark.parametrize("offset_days", (12, 60))
@pytest.mark.slow
def test_walk_forward_predictions_have_zero_lookahead(world, offset_days):
    """端到端：篡改 cutoff 之后的一切，cutoff 及之前的样本外候选单的 HMM 概率与盈利概率逐位不变。"""
    cutoff = world.oos_start + dt.timedelta(days=offset_days)
    other = tampered_world(world, cutoff)
    base = run_wf(world.enriched, world)
    tampered = mt.walk_forward(other.frame, other.btc_time_us, other.btc_obs, world.oos_start, world.window_end, wf=mt.WalkForwardParams(min_train_samples=20))
    keep = signal_us(world.enriched) <= mt.epoch_us(cutoff)
    assert (base.fold == tampered.fold).all()
    for name in ("p", "hmm_chop_prob"):
        assert np.array_equal(getattr(base, name)[keep], getattr(tampered, name)[keep], equal_nan=True), name
    assert not np.array_equal(base.p[~keep], tampered.p[~keep], equal_nan=True)  # cutoff 之后的预测确实变了


# --------------------------------------------------------------------------------------
# 4. HMM
# --------------------------------------------------------------------------------------
def regime_series(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """两体制合成观测：状态 1 = 趋势（收益漂移大、波动大、er 高），状态 0 = 震荡。返回 (观测 [n, 3], 真实状态)。"""
    rng = np.random.default_rng(seed)
    truth = np.zeros(n, dtype=int)
    for t in range(1, n):
        truth[t] = truth[t - 1] if rng.random() < 0.97 else 1 - truth[t - 1]
    trend = truth == 1
    ret = np.where(trend, 0.004, 0.0) + rng.normal(0.0, 1.0, n) * np.where(trend, 0.006, 0.0015)
    er = np.where(trend, 0.55, 0.25) + rng.normal(0.0, 0.06, n)
    return np.column_stack([ret, np.full(n, 0.004), er]), truth


def density(z: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """独立写法的对角高斯密度（线性空间），输入是标准化后的观测。"""
    diff = z[:, None, :] - means[None, :, :]
    return np.exp(-0.5 * (diff * diff / variances[None, :, :]).sum(axis=2)) / np.sqrt(2.0 * np.pi * variances[None, :, :]).prod(axis=2)


def brute_force_filter(x: np.ndarray, model: mh.GaussianHmm) -> np.ndarray:
    """独立参照：对每个时点枚举全部 ``2^(t+1)`` 条状态序列，按前缀路径的联合概率之比算 P(State_t = chop | x_1..x_t)。"""
    start = mh.stationary_distribution(model.transition)
    emission = density((x - model.center) / model.scale, model.means, model.variances)
    emission[np.isnan(x).any(axis=1)] = 1.0  # 缺失观测：没有更新
    out = np.empty(len(x))
    for t in range(len(x)):
        num = den = 0.0
        for path in itertools.product((0, 1), repeat=t + 1):
            weight = start[path[0]] * emission[0, path[0]]
            for i in range(1, t + 1):
                weight *= model.transition[path[i - 1], path[i]] * emission[i, path[i]]
            den += weight
            if path[t] == 0:
                num += weight
        out[t] = num / den
    return out


def unscaled_baum_welch_step(z, means, variances, transition, initial):
    """独立参照：教科书式不带缩放的 Baum-Welch（样本很短，不会下溢）。返回更新后的 (means, variances, A, pi) 与对数似然。"""
    emission = density(z, means, variances)
    n, k = len(z), 2
    alpha = np.zeros((n, k))
    alpha[0] = initial * emission[0]
    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ transition) * emission[t]
    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = transition @ (emission[t + 1] * beta[t + 1])
    total = alpha[-1].sum()
    gamma = alpha * beta / total
    xi = np.zeros((k, k))
    for t in range(n - 1):
        xi += alpha[t][:, None] * transition * (emission[t + 1] * beta[t + 1])[None, :] / total
    new_means = (gamma.T @ z) / gamma.sum(axis=0)[:, None]
    new_variances = (gamma.T @ (z * z)) / gamma.sum(axis=0)[:, None] - new_means * new_means
    return new_means, new_variances, xi / gamma[:-1].sum(axis=0)[:, None], gamma[0], float(np.log(total))


def test_forward_filter_matches_the_brute_force_reference():
    x, _ = regime_series(10, seed=2)
    model = mh.fit_hmm(x)
    assert mh.chop_probability(x, model) == pytest.approx(brute_force_filter(x, model), rel=1e-10, abs=1e-12)
    gapped = x.copy()
    gapped[[3, 6]] = np.nan
    assert mh.chop_probability(gapped, model) == pytest.approx(brute_force_filter(gapped, model), rel=1e-10, abs=1e-12)


def test_log_emissions_match_a_linear_space_density():
    x, _ = regime_series(30, seed=4)
    model = mh.fit_hmm(x)
    reference = np.log(density((x - model.center) / model.scale, model.means, model.variances))
    assert mh.log_emissions(x, model) == pytest.approx(reference, rel=1e-12, abs=1e-12)
    center, scale = mh.standardizer(x)
    assert (center == x.mean(axis=0)).all() and (scale == x.std(axis=0, ddof=1)).all()
    assert mh.standardizer(np.ones((5, 3)))[1].tolist() == [1.0, 1.0, 1.0]  # 标准差为 0 的维记 1.0


def test_em_step_matches_the_unscaled_baum_welch_reference():
    z, _ = regime_series(40, seed=6)
    z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=1)
    rng = np.random.default_rng(9)
    means, variances = rng.normal(size=(2, 3)), rng.uniform(0.5, 2.0, size=(2, 3))
    transition = np.array([[0.8, 0.2], [0.3, 0.7]])
    initial = np.array([0.6, 0.4])
    got = mh._em_step(z, means, variances, transition, initial, 0.0)
    reference = unscaled_baum_welch_step(z, means, variances, transition, initial)
    for name, a, b in zip(("means", "variances", "transition", "initial", "log_likelihood"), got, reference, strict=True):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), name


def test_em_log_likelihood_never_decreases():
    x, _ = regime_series(500, seed=8)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    rng = np.random.default_rng(42)
    means, variances = z[rng.choice(500, size=2, replace=False)].copy(), np.tile(z.var(axis=0), (2, 1)) + 1e-6
    transition, initial = np.full((2, 2), 0.1), np.full(2, 0.5)
    np.fill_diagonal(transition, 0.9)
    history = []
    for _ in range(30):
        means, variances, transition, initial, log_likelihood = mh._em_step(z, means, variances, transition, initial, 1e-6)
        history.append(log_likelihood)
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False)) and history[-1] > history[0] + 1.0


def test_forward_filter_has_zero_lookahead_and_is_prefix_invariant():
    """篡改 cutoff 之后的观测，截止 cutoff 的概率逐位不变；只喂前缀得到的最后一步与全程递推逐位相同（说明没有反向平滑）。"""
    x, _ = regime_series(400, seed=10)
    model = mh.fit_hmm(x)
    full = mh.forward_filter(x, model)
    for cutoff in (5, 120, 399):
        tampered = x.copy()
        tampered[cutoff + 1 :] = tampered[cutoff + 1 :] * 7.0 + 3.0
        assert np.array_equal(full[: cutoff + 1], mh.forward_filter(tampered, model)[: cutoff + 1])
        assert np.array_equal(full[: cutoff + 1], mh.forward_filter(x[: cutoff + 1], model))
    assert np.allclose(full.sum(axis=1), 1.0) and np.isfinite(full).all()


@pytest.mark.parametrize("seed", (0, 1, 2, 3, 4))
@pytest.mark.slow
def test_state_labels_are_locked_by_the_er_mean(seed):
    """换不同的数据种子（EM 的初始化随之不同），0 号状态恒为低效率的 chop，过滤概率与真实体制一致。"""
    x, truth = regime_series(1500, seed=seed)
    model = mh.fit_hmm(x)
    assert model.state_mean(mh.CHOP, mh.ER_DIMENSION) < model.state_mean(mh.TREND, mh.ER_DIMENSION)
    assert model.state_mean(mh.CHOP, 0) < model.state_mean(mh.TREND, 0)
    assert ((mh.chop_probability(x, model) > 0.5) == (truth == 0)).mean() > 0.9
    assert model.n_obs == 1500 and 1 <= model.n_iter <= LOCKED_HMM["max_iter"]
    assert np.allclose(model.transition.sum(axis=1), 1.0) and (model.variances >= LOCKED_HMM["var_floor"]).all()
    stationary = mh.stationary_distribution(model.transition)
    assert stationary == pytest.approx(stationary @ model.transition, abs=1e-12) and stationary.sum() == pytest.approx(1.0)


def test_missing_rows_only_advance_the_state():
    x, _ = regime_series(300, seed=12)
    model = mh.fit_hmm(x)
    gapped = x.copy()
    gapped[100:130] = np.nan  # 连续 30 步没有观测
    alpha = mh.forward_filter(gapped, model)
    assert np.isfinite(alpha).all() and np.allclose(alpha.sum(axis=1), 1.0)
    expected = alpha[99]
    for _ in range(30):  # 每一步只做一步预测 alpha @ A
        expected = expected @ model.transition
    assert alpha[129] == pytest.approx(expected, abs=1e-12)  # 逐步归一化只带来舍入级差异


def test_hmm_params_are_validated_and_no_smoother_exists():
    with pytest.raises(ValueError, match="n_states"):
        mh.HmmParams(n_states=3)
    with pytest.raises(ValueError, match="max_iter"):
        mh.HmmParams(max_iter=0)
    with pytest.raises(ValueError, match="至少要有 2"):
        mh.fit_hmm(np.full((1, 3), np.nan))
    assert mh.HmmParams() == mh.HmmParams(**LOCKED_HMM)
    assert not [name for name in dir(mh) if "viterbi" in name.lower() or "smooth" in name.lower()]  # 模块里没有 Viterbi / 平滑器


# --------------------------------------------------------------------------------------
# 5. Purged Walk-Forward
# --------------------------------------------------------------------------------------
def test_fold_bounds_on_the_locked_window_are_twelve_quarters():
    bounds = mt.fold_bounds(dt.datetime(2023, 12, 1, tzinfo=UTC), dt.datetime(2026, 12, 1, tzinfo=UTC))
    assert [t0 for t0, _ in bounds] == [
        dt.datetime(2023, 12, 1, tzinfo=UTC), dt.datetime(2024, 3, 1, tzinfo=UTC), dt.datetime(2024, 6, 1, tzinfo=UTC),
        dt.datetime(2024, 9, 1, tzinfo=UTC), dt.datetime(2024, 12, 1, tzinfo=UTC), dt.datetime(2025, 3, 1, tzinfo=UTC),
        dt.datetime(2025, 6, 1, tzinfo=UTC), dt.datetime(2025, 9, 1, tzinfo=UTC), dt.datetime(2025, 12, 1, tzinfo=UTC),
        dt.datetime(2026, 3, 1, tzinfo=UTC), dt.datetime(2026, 6, 1, tzinfo=UTC), dt.datetime(2026, 9, 1, tzinfo=UTC),
    ]
    assert bounds[-1][1] == dt.datetime(2026, 12, 1, tzinfo=UTC)
    assert all(t1 == bounds[i + 1][0] for i, (_, t1) in enumerate(bounds[:-1]))  # 首尾相接
    mid = mt.fold_bounds(dt.datetime(2024, 3, 3, tzinfo=UTC), dt.datetime(2024, 7, 19, tzinfo=UTC))
    assert mid == [(dt.datetime(2024, 3, 3, tzinfo=UTC), dt.datetime(2024, 6, 3, tzinfo=UTC)), (dt.datetime(2024, 6, 3, tzinfo=UTC), dt.datetime(2024, 7, 19, tzinfo=UTC))]
    with pytest.raises(ValueError, match="终点必须晚于起点"):
        mt.fold_bounds(dt.datetime(2024, 1, 1, tzinfo=UTC), dt.datetime(2024, 1, 1, tzinfo=UTC))


def test_purged_train_mask_is_strictly_before_the_fold_boundary():
    boundary = mt.epoch_us(dt.datetime(2024, 6, 1, tzinfo=UTC))
    may = mt.epoch_us(dt.datetime(2024, 5, 1, tzinfo=UTC))
    signal = np.array([may] * 4 + [boundary])
    exit_ = np.array([mt.epoch_us(dt.datetime(2024, 5, 9, tzinfo=UTC)), boundary, boundary - 1, boundary + 1, boundary + 2])
    closed = np.zeros(5, dtype=bool)
    # 折前已平仓的留下；恰好在 T_k 平仓、跨过 T_k、信号就在 T_k 的都踢出
    assert mt.purged_train_mask(signal, exit_, closed, boundary).tolist() == [True, False, True, False, False]
    assert mt.purged_train_mask(signal[:1], exit_[:1], np.array([True]), boundary).tolist() == [False]  # 未平仓的一律踢出


@pytest.mark.slow
def test_straddling_trades_never_enter_a_training_set(world):
    base = run_wf(world.enriched, world)
    bounds = mt.fold_bounds(world.oos_start, world.window_end)
    t2 = bounds[1][0]
    indexed = world.enriched.with_row_index("_row")
    early = indexed.filter(
        (pl.col("exit_time") < t2 - 2 * HOUR) & (pl.col("signal_time") < t2 - 3 * HOUR) & ~pl.col("is_open")
    )
    row = int(early["_row"][-1])
    assert row in set(base.train_index[1].tolist())  # 改之前：它在第 2 折的训练集里
    exits = {"straddle": t2 + HOUR, "exact": t2, "just_before": t2 - HOUR}
    for name, moment in exits.items():
        edited = world.enriched.with_columns(
            pl.when(pl.int_range(pl.len()) == row).then(pl.lit(moment)).otherwise(pl.col("exit_time")).alias("exit_time")
        )
        result = run_wf(edited, world)
        inside = row in set(result.train_index[1].tolist())
        assert inside == (name == "just_before"), name  # 跨过 T_k 与恰好 T_k 平仓的都进不了
        assert result.folds[1]["n_purged"] == base.folds[1]["n_purged"] + (0 if inside else 1)
    # 每一折：训练行全部满足 signal_time < T_k 且 exit_time < T_k 且已平仓；测试行全部落在 [T_k, T_{k+1})；训练与测试不相交
    signal, exits, is_open = signal_us(world.enriched), world.enriched["exit_time"].cast(mf.TS_US).dt.epoch("us").to_numpy(), world.enriched["is_open"].to_numpy()
    covered = []
    for k, ((t0, t1), train, test) in enumerate(zip(bounds, base.train_index, base.test_index, strict=True)):
        assert (signal[train] < mt.epoch_us(t0)).all() and (exits[train] < mt.epoch_us(t0)).all() and not is_open[train].any()
        assert ((signal[test] >= mt.epoch_us(t0)) & (signal[test] < mt.epoch_us(t1))).all()
        assert not set(train.tolist()) & set(test.tolist())
        assert all(set(train.tolist()) <= set(later.tolist()) for later in base.train_index[k + 1 :])  # Expanding：之后的折只多不少
        covered += test.tolist()
    in_window = (signal >= mt.epoch_us(world.oos_start)) & (signal < mt.epoch_us(world.window_end))
    assert sorted(covered) == np.nonzero(in_window)[0].tolist()  # 各折测试集恰好铺满样本外窗口，不重不漏
    assert (base.fold > 0).sum() == int(in_window.sum()) and set(np.unique(base.fold)) == set(range(len(bounds) + 1))


def test_each_fold_hmm_is_fitted_only_on_bars_before_the_fold_start(world):
    result = run_wf(world.enriched, world)
    for (t0, _), info, model in zip(mt.fold_bounds(world.oos_start, world.window_end), result.folds, result.hmms, strict=True):
        history = world.btc_obs[world.btc_time_us < mt.epoch_us(t0)]
        complete = int(np.isfinite(history).all(axis=1).sum())
        assert model is not None and model.n_obs == complete and info["hmm"]["n_obs"] == complete
        assert info["hmm"]["available"] and info["hmm"]["state_er_mean"][0] < info["hmm"]["state_er_mean"][1]
        assert info["n_purged"] >= 0 and info["test_start"] == t0.isoformat()


@pytest.mark.slow
def test_walk_forward_is_deterministic(world):
    first, second = run_wf(world.enriched, world), run_wf(world.enriched, world)
    assert np.array_equal(first.p, second.p, equal_nan=True) and np.array_equal(first.hmm_chop_prob, second.hmm_chop_prob, equal_nan=True)
    assert [row["fallback"] for row in first.folds] == [row["fallback"] for row in second.folds]
    assert (first.p[np.isfinite(first.p)] >= 0.0).all() and (first.p[np.isfinite(first.p)] <= 1.0).all()
    assert np.isnan(first.p[signal_us(world.enriched) < mt.epoch_us(world.oos_start)]).all()  # 预热期候选单没有样本外预测


def test_fold_fallbacks_follow_the_spec():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(150, 16))
    y = np.r_[np.ones(60, dtype=int), np.zeros(90, dtype=int)]
    model, base_rate, reason = mt.fit_fold(x, y, min_train_samples=100)
    assert model is not None and reason is None and base_rate == pytest.approx(0.4)
    model, base_rate, reason = mt.fit_fold(x[:40], y[:40], min_train_samples=100)
    assert model is None and reason == "insufficient" and base_rate == pytest.approx(1.0)
    model, base_rate, reason = mt.fit_fold(x[:40], np.ones(40, dtype=int), min_train_samples=10)
    assert model is None and reason == "single_class" and base_rate == 1.0
    model, base_rate, reason = mt.fit_fold(x[:0], y[:0], min_train_samples=10)
    assert model is None and reason == "empty" and base_rate == 0.5
    nan_x = x.copy()
    nan_x[:10, 3] = np.nan  # 缺失特征由 LightGBM 原生处理，不报错
    assert mt.fit_fold(nan_x, y, min_train_samples=100)[2] is None


def test_lightgbm_uses_the_locked_hyperparameters_and_is_deterministic():
    params = mt.ModelParams()
    assert asdict(params) == LOCKED_MODEL == params.kwargs()
    estimator = mt.make_model(params)
    assert {key: estimator.get_params()[key] for key in LOCKED_MODEL} == LOCKED_MODEL
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 16))
    x[rng.random(x.shape) < 0.1] = np.nan
    y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=300) > 0).astype(int)
    a, _, _ = mt.fit_fold(x, y, params, 100)
    b, _, _ = mt.fit_fold(x, y, params, 100)
    assert np.array_equal(a.predict_proba(x)[:, 1], b.predict_proba(x)[:, 1])
    assert a.booster_.num_trees() == 150 and estimator.max_depth == 3 and estimator.n_estimators == 150
    with pytest.raises(ValueError, match="objective"):
        mt.ModelParams(objective="regression")
    with pytest.raises(ValueError, match="min_train_samples"):
        mt.WalkForwardParams(min_train_samples=0)


# --------------------------------------------------------------------------------------
# 6. 指标与映射
# --------------------------------------------------------------------------------------
def test_roc_auc_and_brier_match_hand_and_sklearn():
    assert mt.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert mt.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert mt.roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    # 手算：正样本 (0.1, 0.4) 对负样本 (0.1, 0.7) → 0.5 + 0 + 1 + 0 = 1.5，除以 4 对
    assert mt.roc_auc([0, 1, 1, 0], [0.1, 0.1, 0.4, 0.7]) == pytest.approx(0.375)
    assert mt.roc_auc([1, 1, 1], [0.2, 0.3, 0.9]) is None and mt.roc_auc([], []) is None
    assert mt.brier_score([0, 1], [0.2, 0.6]) == pytest.approx(0.1) and mt.brier_score([], []) is None
    rng = np.random.default_rng(3)
    y = (rng.random(400) < 0.4).astype(int)
    p = np.round(rng.random(400), 2)  # 大量并列
    assert mt.roc_auc(y, p) == pytest.approx(roc_auc_score(y, p))
    masked = p.copy()
    masked[:5] = np.nan
    assert mt.roc_auc(y, masked) == pytest.approx(roc_auc_score(y[5:], p[5:]))  # 缺失的预测被剔除


def test_calibration_and_importance_tables():
    rows = mt.calibration_table([0, 0, 1, 0, 1, 0, 1, 1, 0, 1], np.arange(10) / 10.0)
    assert [(row["n"], row["win_rate"]) for row in rows] == [(2, 0.0), (2, 0.5), (2, 0.5), (2, 1.0), (2, 0.5)]
    assert (rows[2]["p_lo"], rows[2]["p_hi"], rows[2]["mean_p"], rows[2]["gap"]) == pytest.approx((0.4, 0.5, 0.45, 0.05))
    # 预测概率全部相同（整段都是降级折）：只有一档
    single = mt.calibration_table([0, 1], [0.4, 0.4])
    assert len(single) == 1 and single[0] == pytest.approx(dict(bin=1, n=2, p_lo=0.4, p_hi=0.4, mean_p=0.4, win_rate=0.5, gap=0.1))
    assert mt.calibration_table([], []) == []

    class Fake:
        def __init__(self, gain):
            self.booster_ = SimpleNamespace(feature_importance=lambda importance_type: np.array(gain))

    features = ("a", "b", "c", "d")
    table = mt.importance_table([Fake([1.0, 3.0, 0.0, 0.0]), Fake([2.0, 2.0, 0.0, 0.0]), None], features)
    assert [(row["feature"], row["mean_gain_share"]) for row in table] == [("b", 0.625), ("a", 0.375), ("c", 0.0), ("d", 0.0)]
    assert all(row["n_folds"] == 2 for row in table) and mt.importance_table([None], features)[0]["mean_gain_share"] == 0.0
    summary = mt.oos_summary([0, 1, 1, 0], [0.25, 0.75, 0.75, 0.25])  # 完美分类：AUC 1，Brier = 2 × (0.25² + 0.25²) / 4
    assert summary == {"n": 4, "n_positive": 2, "base_rate": 0.5, "mean_p": 0.5, "auc": 1.0, "brier": 0.0625}


def test_mapping_formulas_match_the_spec():
    hard, linear = mt.MappingParams("hard_filter", threshold=0.38), mt.MappingParams("linear", floor=0.30, span=0.25)
    p = np.array([0.0, 0.3799, 0.38, 0.30, 0.425, 0.55, 0.99, np.nan])
    assert hard.apply(p).tolist() == [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    assert linear.apply(p) == pytest.approx([0.0, 0.3196, 0.32, 0.0, 0.5, 1.0, 1.0, 0.0])  # 缺失的概率按 0 处理（不开仓）
    with pytest.raises(ValueError, match="mapping 只能是"):
        mt.MappingParams("step", threshold=0.5)
    with pytest.raises(ValueError, match="hard_filter 需要"):
        mt.MappingParams("hard_filter", threshold=None)
    with pytest.raises(ValueError, match="linear 需要"):
        mt.MappingParams("linear", floor=0.3, span=0.0)


def test_locked_configs_match_the_spec():
    a1, a2 = mp.load_meta_params(load_config(A1_CONFIG)), mp.load_meta_params(load_config(A2_CONFIG))
    assert asdict(a1.model) == LOCKED_MODEL == asdict(a2.model)
    assert asdict(a1.hmm) == LOCKED_HMM == asdict(a2.hmm)
    assert a1.walk_forward.min_train_samples == 100 == a2.walk_forward.min_train_samples
    assert a1.mapping == mt.MappingParams("hard_filter", threshold=0.38)
    assert a2.mapping == mt.MappingParams("linear", floor=0.30, span=0.25)
    assert a1.oos_start == dt.datetime(2023, 12, 1, tzinfo=UTC) and a1.oos_end == dt.datetime(2026, 11, 30, 23, tzinfo=UTC)
    assert len(mt.fold_bounds(a1.oos_start, a1.oos_end + HOUR)) == 12  # 锁定窗口恰好 12 折
    assert a1.candidates == resolve_path("outputs/p4_cta_ls_fguard_fulltrain/trades.csv") and a1.candidates.name == "trades.csv"
    assert a1.base_config == resolve_path("configs/base.yaml") and a1.reports_dir == resolve_path("reports/meta_ai")
    assert a1.btc_symbol == BTC_SYMBOL and (a1.bars.tsmom_lookbacks, a1.bars.donchian_window) == ((18, 60, 180), 20)
    assert "硬过滤 p ≥ 0.38" in mp.config_line(a1) and "线性缩放 (0.3, 0.55)" in mp.config_line(a2)


def test_replay_sections_equal_run3_plus_vol_targeting():
    """两份分支二配置的回放段 = P4-Run3 + 组合目标波动率缩放；A1 与 A2 只差 run.name 与映射。"""
    run3, a1, a2 = flat(load_config(RUN3_CONFIG)), flat(load_config(A1_CONFIG)), flat(load_config(A2_CONFIG))
    common = (
        set(VOL_KEYS) | {"data.candidates", "data.base_config", "meta_ai.walk_forward.min_train_samples", "meta_ai.mapping.kind"}
        | {f"meta_ai.hmm.{key}" for key in LOCKED_HMM} | {f"meta_ai.model.{key}" for key in LOCKED_MODEL}
    )
    for got, mapping_keys in ((a1, {"meta_ai.mapping.threshold"}), (a2, {"meta_ai.mapping.floor", "meta_ai.mapping.span"})):
        assert {key for key in run3 if got.get(key) != run3[key]} == {"run.name", "run.reports_dir"}  # P4-Run3 的其余键原样保留
        assert set(got) - set(run3) == common | mapping_keys
        assert {key: got[key] for key in VOL_KEYS} == VOL_KEYS
        assert got["run.reports_dir"] == "reports/meta_ai" and got["data.candidates"] == "outputs/p4_cta_ls_fguard_fulltrain/trades.csv"
    assert {key for key in set(a1) | set(a2) if a1.get(key) != a2.get(key)} == {
        "run.name", "meta_ai.mapping.kind", "meta_ai.mapping.threshold", "meta_ai.mapping.floor", "meta_ai.mapping.span"
    }
    # 分支一的读取器能直接解析这份配置（回放侧）：交易规则、信号、币池与 P4-Run3 完全相同，定仓只多出波动率目标
    replay, run3_params = cp.load_cta_params(load_config(A1_CONFIG)), cp.load_cta_params(load_config(RUN3_CONFIG))
    assert replay.rules == run3_params.rules and replay.signals == run3_params.signals and replay.universe == run3_params.universe
    assert replay.engine == run3_params.engine and replay.cost == run3_params.cost
    assert asdict(replay.sizing) == {**asdict(run3_params.sizing), **{key.split(".")[-1]: value for key, value in VOL_KEYS.items()}}


def test_meta_config_loader_rejects_a_macro_section_and_missing_keys():
    cfg = load_config(A1_CONFIG)
    with pytest.raises(ValueError, match="macro"):
        mp.load_meta_params({**cfg, "macro": {}})
    with pytest.raises(ValueError, match="mapping"):
        mp.load_meta_params({**cfg, "meta_ai": {key: value for key, value in cfg["meta_ai"].items() if key != "mapping"}})
    with pytest.raises(ValueError, match="candidates"):
        mp.load_meta_params({**cfg, "data": {key: value for key, value in cfg["data"].items() if key != "candidates"}})


# --------------------------------------------------------------------------------------
# 7. 候选表、只读诊断与端到端编排
# --------------------------------------------------------------------------------------
def test_load_candidates_reads_the_cta_trade_ledger(world, tmp_path):
    path = tmp_path / "trades.csv"
    world.trades.write_csv(path)  # 分支一落盘的真实格式
    got = mp.load_candidates(path)
    assert got.columns == list(mp.CANDIDATE_COLUMNS) and got.height == world.trades.height
    assert got.schema["signal_time"] == pl.Datetime("ms", "UTC") and got.schema["is_open"] == pl.Boolean
    assert_same(got, world.trades.select(mp.CANDIDATE_COLUMNS))
    frame = mp.prepare_candidates(got)
    assert frame.filter(pl.col("is_open"))["label"].is_nan().all()
    closed = frame.filter(~pl.col("is_open"))
    assert values(closed, "label").tolist() == (values(closed, "net_pnl") > 0).astype(float).tolist()
    assert frame.sort(["signal_time", "symbol", "side"]).equals(frame)
    with pytest.raises(ValueError, match="重复"):
        mp.load_candidates(pl.concat([got, got.head(1)]))
    with pytest.raises(ValueError, match="缺少列"):
        mp.load_candidates(got.drop("exit_time"))
    with pytest.raises(ValueError, match="long / short"):
        mp.load_candidates(got.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("buy")).otherwise(pl.col("side")).alias("side")))


def test_selection_stats_and_tail_audit_hand_example():
    pnl = [0.050, 0.040, 0.035, 0.020, 0.010, 0.004, 0.000, -0.002, -0.003, -0.006, -0.020, 0.032]
    mult = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    frame = pl.DataFrame(
        {
            "symbol": ["A"] * 12 + ["B"], "side": ["long"] * 13,
            "signal_time": [dt.datetime(2024, 1, 1, tzinfo=UTC) + HOUR * i for i in range(13)],
            "net_pnl": pnl + [0.5], "is_open": [False] * 12 + [True], "meta_mult": mult + [1.0],
        },
        schema_overrides={"signal_time": pl.Datetime("ms", "UTC")},
    )
    selection = mp.selection_stats(frame)  # 期末未平仓的那一笔不参与
    assert selection["skipped"] == {"n": 5, "win_rate": 0.6, "avg_net_pnl": pytest.approx(0.089 / 5), "sum_net_pnl": pytest.approx(0.089)}
    assert selection["passed"]["n"] == 7 and selection["passed"]["win_rate"] == pytest.approx(4 / 7)
    assert selection["passed"]["sum_net_pnl"] == pytest.approx(0.071)
    audit = mp.tail_audit(frame)
    assert audit["n_closed"] == 12 and audit["top_count"] == 1  # ceil(5% × 12) = 1
    assert audit["top_5pct"]["n_big"] == 1 and audit["top_5pct"]["kept"]["n"] == 1 and audit["top_5pct"]["killed"]["n"] == 0
    big = audit["above_3pct"]  # 0.050（放行）、0.040（跳过）、0.035（放行）、0.032（跳过）
    assert big["n_big"] == 4 and big["sum_net_pnl"] == pytest.approx(0.157)
    assert big["kept"]["n"] == 2 and big["kept"]["sum_net_pnl"] == pytest.approx(0.085)
    assert big["killed"]["n"] == 2 and big["killed"]["sum_net_pnl"] == pytest.approx(0.072)
    assert big["killed"]["avg_net_pnl"] == pytest.approx(0.036)
    assert audit["union"]["n_big"] == 4  # 前 5% 的大盈利单都落在 > +3% 里
    assert mp.tail_audit(frame.filter(pl.col("is_open"))) == {"n_closed": 0}
    losers = frame.filter(pl.col("net_pnl") <= 0.0)
    assert mp.tail_audit(losers)["top_5pct"]["n_big"] == 0  # 全是亏损单：前 5% 里没有任何“大盈利单”
    stats = mp.mapping_stats(np.array([0.0, 0.5, 1.0, 1.0]))
    assert stats == {"n_rows": 4, "n_zero": 1, "n_partial": 1, "n_full": 2, "mean_positive": pytest.approx(2.5 / 3)}


def local_config(world, tmp_path: Path, config: Path) -> dict:
    """把锁定配置的窗口与产物目录改到合成世界 / 临时目录（规则、模型、映射等其余全部不动）。"""
    cfg = load_config(config)
    cfg["run"] = {**cfg["run"], "output_dir": str(tmp_path / "outputs"), "reports_dir": str(tmp_path / "reports")}
    cfg["data"] = {
        **cfg["data"], "start": world.first.isoformat(), "end": world.last.isoformat(),
        "oos_start": world.oos_start.isoformat(), "oos_end": world.last.isoformat(),
    }
    return cfg


@pytest.mark.slow
def test_pipeline_end_to_end_writes_outputs_and_report(tmp_path, world):
    cfg = local_config(world, tmp_path, A1_CONFIG)
    path = tmp_path / "trades.csv"
    world.trades.write_csv(path)
    diagnostics = mp.run_phase4_meta_ai(cfg, candidates=path, panel=world.panel, macro_daily=world.macro, run_id="unit_a1", console=quiet_console())
    out_dir, report_dir = tmp_path / "outputs" / "unit_a1", tmp_path / "reports" / "unit_a1"
    assert sorted(p.name for p in out_dir.iterdir()) == sorted([*mp.DETAIL_FILES, *mp.REPORT_FILES])
    assert sorted(p.name for p in report_dir.iterdir()) == sorted(mp.REPORT_FILES)
    assert (out_dir / "ai_diagnostics.json").read_bytes() == (report_dir / "ai_diagnostics.json").read_bytes()  # 两处逐字节相同
    # 分支一的读取器能直接吃这份乘数表（文件接口）
    multipliers = cp.load_entry_multipliers(out_dir / "meta_multipliers.parquet")
    cta.entry_multiplier_map(multipliers)
    assert multipliers.height == diagnostics["mapping_stats"]["n_rows"] == diagnostics["candidates_pool"]["n_oos"]
    predictions = pl.read_parquet(out_dir / "oos_predictions.parquet")
    assert predictions.height == multipliers.height and (predictions["fold"] > 0).all()
    assert set(mf.FEATURES) <= set(predictions.columns) and predictions["hmm_chop_prob"].null_count() == 0
    threshold = diagnostics["params"]["mapping"]["threshold"]
    assert (predictions["meta_mult"] == (predictions["p"] >= threshold).cast(pl.Float64)).all()
    closed = predictions.filter(~pl.col("is_open"))
    assert (closed["label"] == (closed["net_pnl"] > 0).cast(pl.Float64)).all()
    report = json.loads((report_dir / "ai_diagnostics.json").read_text(encoding="utf-8"))
    json.dumps(report, allow_nan=False)  # 入库的汇总里没有 NaN / Inf
    assert report["output_dir"] == str(out_dir) and report["report_dir"] == str(report_dir) and not report["smoke"]
    assert len(report["folds"]) == report["window"]["n_folds"] == 2 and report["features"] == list(mf.FEATURES)
    assert {"skipped", "passed"} == set(report["selection"]) and "kept" in report["tail_audit"]["union"]
    assert report["candidates_pool"]["n_warmup"] > 0 and report["candidates_pool"]["n_oos_open"] == int(predictions["is_open"].sum())
    text = (report_dir / "ai_diagnostics.md").read_text(encoding="utf-8")
    assert "肥尾审计" in text and "逐折 Purged Walk-Forward" in text and "硬过滤 p ≥ 0.38" in text


@pytest.mark.slow
def test_pipeline_without_save_writes_nothing(tmp_path, world):
    diagnostics = mp.run_phase4_meta_ai(
        local_config(world, tmp_path, A2_CONFIG), candidates=world.trades, panel=world.panel, macro_daily=world.macro,
        run_id="unit_a2", save=False, console=quiet_console(),
    )
    assert "output_dir" not in diagnostics and list(tmp_path.iterdir()) == []
    assert diagnostics["params"]["mapping"] == {"kind": "linear", "threshold": None, "floor": 0.3, "span": 0.25}
    assert diagnostics["run_name"] == "p4s2_ai_a2_sizing" and diagnostics["smoke"] is False


def test_smoke_mode_needs_candidates_from_the_cli():
    with pytest.raises(ValueError, match="冒烟模式必须提供候选交易表"):
        mp.run_phase4_meta_ai(load_config(A1_CONFIG), smoke=True, console=quiet_console())


def test_smoke_config_only_redirects_the_output_dir(tmp_path):
    cfg = load_config(A2_CONFIG)
    smoke_cfg = yaml.safe_load(_smoke_config(cfg, tmp_path).read_text(encoding="utf-8"))
    before, after = flat(cfg), flat(smoke_cfg)
    assert {key for key in before if before[key] != after[key]} == {"run.output_dir"}
    assert after["run.output_dir"] == str(tmp_path) and set(after) == set(before)


def _tree_stamp(root: Path) -> dict[str, int]:
    """目录下全部文件 → 修改时间（纳秒）；目录不存在时为空。"""
    return {str(path.relative_to(root)): path.stat().st_mtime_ns for path in root.rglob("*") if path.is_file()} if root.exists() else {}


@pytest.mark.slow
def test_cli_smoke_test_runs_the_whole_file_interface_under_ten_seconds():
    """整条文件接口链路（分支一导出候选池 → 训练 → 分支一带乘数回放）10 秒内跑通，且不往 outputs/ 与 reports/ 写任何东西。"""
    stamps = {name: _tree_stamp(REPO_ROOT / name) for name in ("outputs", "reports")}
    started = time.perf_counter()
    assert ai_cli(["--config", str(A1_CONFIG), "--smoke-test"]) == 0
    elapsed = time.perf_counter() - started
    assert elapsed < 10.0, f"冒烟耗时 {elapsed:.1f}s"
    assert {name: _tree_stamp(REPO_ROOT / name) for name in stamps} == stamps


@pytest.mark.slow
def test_cli_smoke_test_reports_the_replay():
    diagnostics = smoke_test(A2_CONFIG, run_id="smoke_a2", console=quiet_console())
    replay = diagnostics["smoke_replay"]
    assert replay["entry_multipliers"]["n_rows"] == diagnostics["mapping_stats"]["n_rows"] > 0
    assert replay["n_trades"] <= replay["n_candidates"] and diagnostics["window"]["n_folds"] == 2
    assert diagnostics["smoke"] is True and "report_dir" not in diagnostics
