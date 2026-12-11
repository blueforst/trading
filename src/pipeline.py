"""端到端流程编排（实验层）。脚本入口见 ``scripts/run_phase1.py``。

流程：面板 → 18 因子 → 裁判层（币池 / 标签 / 切分）→ 滚动训练（Purged Walk-Forward）→ 样本外预测
→ Top-K 多空组合 → 回测账本（资金费率 + 漂移权重 + 四档成本压力测试）→ 指标与报告。

所有口径都来自锁定的裁判层（``src/judge/``）；本模块只负责把各步串起来并落盘报告，不做任何调参。
训练目标口径（标的收益 / 资金费率后净收益）以及可选的信号平滑、空头负费率保护都由裁判层参数决定
（docs/PHASE1_V2_SPEC.md 第 1 节），这里只负责接线与汇报。
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
import yaml
from rich.console import Console
from rich.table import Table

from .config import UTC, get_section, parse_utc, resolve_path
from .data.panel_builder import read_panel
from .data.synthetic import make_synthetic_panel
from .factors.phase1_seed import register_phase1_factors
from .factors.registry import REGISTRY, PreprocessParams, compute_factors, cross_sectional_transform
from .judge import backtester as bt
from .judge import labels as lb
from .judge import metrics as mt
from .judge import portfolio as pf
from .judge import splitter as sp
from .judge import universe as un
from .models.lgbm_ranker import LGBMModel, LGBMParams

BTC_SYMBOL = "BTC/USDT:USDT"
NET_RETURN_COL = "net_fwd_ret"  # 资金费率后净收益 r − F（训练目标口径之一，也是并列汇报的指标口径）
N_GROUPS = 5
RANK_IC_FLOOR = 0.025  # 验收门槛（docs/PHASE1_SPEC.md 5.2）
SHARPE_FLOOR = 1.5
MAX_DRAWDOWN_FLOOR = -0.20
SMOKE_SYMBOLS = 60
SMOKE_HOURS = 24 * 460

FOLD_SCHEMA: dict[str, pl.DataType] = {
    "fold": pl.Int32,
    "train_start": pl.Datetime("us", "UTC"),
    "train_end": pl.Datetime("us", "UTC"),
    "test_start": pl.Datetime("us", "UTC"),
    "test_end": pl.Datetime("us", "UTC"),
    "n_train": pl.Int64,
    "n_test": pl.Int64,
    "n_test_valid": pl.Int64,
    "best_iteration": pl.Int64,
    "n_trees": pl.Int64,
    "test_rank_ic": pl.Float64,
    "test_net_rank_ic": pl.Float64,
    "elapsed_sec": pl.Float64,
}
FOLD_DETAIL_COLS: tuple[str, ...] = (
    "fold", "test_start", "test_end", "n_train", "n_test", "n_trees", "test_rank_ic", "test_net_rank_ic"
)
FOLD_HIDDEN_COLS: tuple[str, ...] = (
    "train_start", "train_end", "n_test_valid", "best_iteration", "elapsed_sec",
)  # 逐折明细里不写进运行汇总的过程列（FOLD_SCHEMA 去掉它们即 FOLD_DETAIL_COLS）


def fold_details(folds: pl.DataFrame) -> pl.DataFrame:
    """写进运行汇总的逐折明细：去掉过程列，其余列全部保留（阶段三的折表有它自己的列，同样适用）。"""
    return folds.drop([col for col in FOLD_HIDDEN_COLS if col in folds.columns])


# --------------------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    name: str = "lgbm"
    lgbm: LGBMParams = LGBMParams()


@dataclass(frozen=True)
class Phase1Params:
    panel_dir: Path
    eval_start: datetime  # 评估（训练 / 回测）起点；之前的数据只作指标预热
    eval_end: datetime  # 评估终点（含）
    offsets: tuple[int, ...]  # 调仓相位（小时）
    freq_hours: int
    label: lb.LabelParams
    universe: un.UniverseParams
    splitter: sp.WalkForwardParams
    portfolio: pf.PortfolioParams
    cost: bt.CostParams
    factor_names: tuple[str, ...]
    preprocess: PreprocessParams
    model: ModelConfig
    run_name: str
    run_id: str
    seed: int
    output_dir: Path  # 全部产物（明细 + 汇总），不入库
    reports_dir: Path  # 只存运行汇总，随代码入库
    btc_symbol: str = BTC_SYMBOL


def previous_month_end(now: datetime) -> datetime:
    """上一个完整自然月的最后一小时（资金费率只有月度归档，当月数据不完整）。"""
    return datetime(now.year, now.month, 1, tzinfo=UTC) - timedelta(hours=1)


def _section(cls: type, mapping: Any) -> dict[str, Any]:
    """配置段 → 数据类构造参数：按字段声明的标量类型转换（YAML 里写成字符串也能被纠正），未知键报错。"""
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, dict):
        raise ValueError(f"配置段必须是映射，得到 {type(mapping).__name__}")
    spec = cls.__dataclass_fields__
    unknown = sorted(set(mapping) - set(spec))
    if unknown:
        raise ValueError(f"配置段含 {cls.__name__} 不认识的参数: {unknown}")
    out = dict(mapping)
    for key, value in out.items():
        kind = spec[key].type
        if kind == "int":
            out[key] = int(value)
        elif kind == "float":
            out[key] = float(value)
        elif kind == "float | None" and value is not None:
            out[key] = float(value)
    return out


def load_phase1_params(
    cfg: dict, *, offsets: Sequence[int] | None = None, run_id: str | None = None
) -> Phase1Params:
    """把 YAML 配置解析成参数对象（各数据类的构造函数负责校验）。"""
    run = get_section(cfg, "run", default={}) or {}
    data = get_section(cfg, "data", default={}) or {}
    judge = get_section(cfg, "judge", default={}) or {}
    factors = get_section(cfg, "factors", default={}) or {}
    model_sec = get_section(cfg, "model", default={}) or {}

    data_start = parse_utc(data.get("start"))
    if data_start is None:
        raise ValueError("配置缺少 data.start")
    eval_start = parse_utc(data.get("eval_start"), default=data_start)
    if eval_start < data_start:
        raise ValueError("data.eval_start 不能早于 data.start")
    eval_end = parse_utc(data.get("end")) or previous_month_end(datetime.now(UTC))
    if eval_end <= eval_start:
        raise ValueError("data.end 必须晚于评估起点 data.eval_start")

    seed = int(run.get("seed", 42))
    model_name = str(model_sec.get("name", "lgbm"))
    if model_name != "lgbm":
        raise ValueError(f"暂不支持的模型: {model_name}")
    extra = _section(LGBMParams, model_sec.get("params"))
    duplicated = sorted(set(extra) & {"objective", "n_estimators", "early_stopping_rounds", "seed"})
    if duplicated:
        raise ValueError(f"model.params 里不应重复给出 model 顶层参数: {duplicated}")
    lgbm = LGBMParams(
        objective=str(model_sec.get("objective", "huber")),
        n_estimators=int(model_sec.get("n_estimators", 300)),
        early_stopping_rounds=int(model_sec.get("early_stopping_rounds", 0)),
        seed=seed,
        **extra,
    )
    universe = _section(un.UniverseParams, judge.get("universe"))
    universe["stablecoin_bases"] = frozenset(universe.get("stablecoin_bases", un.DEFAULT_STABLECOIN_BASES))
    winsor = factors.get("winsor") or {}
    register_phase1_factors(REGISTRY)
    cost = judge.get("cost") or {}

    params = Phase1Params(
        panel_dir=resolve_path(data.get("panel_dir", "data/panel")),
        eval_start=eval_start,
        eval_end=eval_end,
        offsets=tuple(int(o) for o in offsets) if offsets else (int(judge.get("offset_hours", 0)),),
        freq_hours=int(judge.get("freq_hours", 8)),
        label=lb.LabelParams(
            hold_hours=int(judge.get("hold_hours", 8)),
            exec_price=str(judge.get("exec_price", "open")),
            **_section(lb.LabelParams, {k: v for k, v in (judge.get("label") or {}).items() if k != "exec_price"}),
        ),
        universe=un.UniverseParams(**universe),
        splitter=sp.WalkForwardParams(**_section(sp.WalkForwardParams, judge.get("splitter"))),
        portfolio=pf.PortfolioParams(**_section(pf.PortfolioParams, judge.get("portfolio"))),
        cost=bt.CostParams(
            fee_one_way=float(cost.get("fee_one_way", 0.0008)),
            stress_levels=tuple(float(c) for c in cost.get("stress_levels", bt.CostParams().stress_levels)),
        ),
        factor_names=tuple(REGISTRY.resolve(factors.get("names"))),
        preprocess=PreprocessParams(
            n_mad=float(winsor.get("n_mad", 3.0)), mad_scale=float(winsor.get("mad_scale", 1.0))
        ),
        model=ModelConfig(name=model_name, lgbm=lgbm),
        run_name=str(run.get("name", "phase1_baseline")),
        run_id=run_id or f"{str(run.get('name', 'phase1_baseline'))}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        seed=seed,
        output_dir=resolve_path(run.get("output_dir", "outputs")),
        reports_dir=resolve_path(run.get("reports_dir", "reports")),
    )
    if not 1 <= params.freq_hours <= 24:
        raise ValueError("judge.freq_hours 必须在 1..24 之间")
    if params.splitter.embargo_hours < params.label.hold_hours:
        raise ValueError(
            f"judge.splitter.embargo_hours={params.splitter.embargo_hours} 必须 >= judge.hold_hours={params.label.hold_hours}"
        )
    for offset in params.offsets:  # 校验每个相位
        lb.rebalance_mask(params.freq_hours, int(offset))
    return params


# --------------------------------------------------------------------------------------
# 各步骤
# --------------------------------------------------------------------------------------
def fit_eval_window(panel: pl.DataFrame, params: Phase1Params) -> Phase1Params:
    """评估终点最多到“面板最后一根 K 线往前一个标签区间”（``t + 1 + H``）。

    这样末尾的调仓截面一定有平仓价与持仓期资金费率；数据不够完整的最后几个截面不进入样本。
    """
    last_usable = panel["timestamp"].max() - timedelta(hours=params.label.horizon_hours)
    return replace(params, eval_end=min(params.eval_end, last_usable))


def prepare_panel(panel: pl.DataFrame, params: Phase1Params) -> tuple[pl.DataFrame, pl.DataFrame]:
    """返回 ``(逐合约历史 + 波动率缩放, 因子表)``。两者与调仓相位无关，所有 offset 共用。"""
    history = lb.add_volatility_scale(un.add_symbol_history(panel, params.universe), params.label)
    factors = compute_factors(panel, names=list(params.factor_names), btc_symbol=params.btc_symbol)
    return history, factors


def build_samples(
    history: pl.DataFrame, factors: pl.DataFrame, params: Phase1Params, offset_hours: int, *, keep_raw: bool = False
) -> pl.DataFrame:
    """某个调仓相位下的样本：调仓截面 ∩ 可交易币池，带执行收益、资金费率、标签与截面标准化后的因子。

    ``keep_raw=True`` 时额外保留标准化之前的原始因子值（列名后缀 ``__raw``），供单因子诊断使用；
    启用空头负费率保护时，组合层需要的原始 ``funding_last`` 也取自这里。
    ``judge.label.target_mode="net_funding"`` 时样本另含 ``net_fwd_ret``，且 ``label`` 由它计算。
    """
    names = list(params.factor_names)
    grid = history.filter(
        lb.rebalance_mask(params.freq_hours, offset_hours)
        & (pl.col("timestamp") >= params.eval_start)
        & (pl.col("timestamp") <= params.eval_end)
    )
    grid = un.add_universe_mask(grid, history, params.universe)
    grid = lb.add_forward_returns(grid, history, params.label)
    grid = grid.join(factors, on=["timestamp", "symbol"], how="left")
    grid = grid.filter(pl.col("tradable")).with_columns(
        exec_ok=(pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite()).fill_null(False)
    )
    grid = lb.add_rank_labels(grid, params.label)
    if keep_raw:
        grid = grid.with_columns(pl.col(name).alias(f"{name}{RAW_SUFFIX}") for name in names)
    # 截面标准化只在 U_t 内部做（grid 已筛选到可交易样本）
    return cross_sectional_transform(grid, names, params.preprocess).sort(["timestamp", "symbol"])


RAW_SUFFIX = "__raw"
FACTOR_IC_SCHEMA: dict[str, pl.DataType] = {
    "name": pl.String,
    "group": pl.String,
    "mean_rank_ic": pl.Float64,
    "ic_t_stat": pl.Float64,
    "mean_rank_ic_vs_funding": pl.Float64,
    "n_periods": pl.Int64,
}


def factor_ic_table(samples: pl.DataFrame, factor_names: Sequence[str], *, raw_suffix: str = RAW_SUFFIX) -> pl.DataFrame:
    """单因子逐截面 RankIC：对执行收益率、以及对持仓期累计资金费率。

    这是**全样本（含训练期）的描述统计**，只用于理解样本外结果的来源，不参与训练与选币。
    """
    cols = [f"{name}{raw_suffix}" for name in factor_names]
    missing = [c for c in cols if c not in samples.columns]
    if missing:
        raise ValueError(f"样本缺少原始因子列: {missing}（build_samples 需要 keep_raw=True）")
    frame = samples.filter(
        pl.col("fwd_ret").is_finite()
        & pl.col("funding_hold").is_finite()
        & pl.all_horizontal([pl.col(c).is_finite() for c in cols])
    )
    ret_rank = pl.col("fwd_ret").rank(method="average")
    funding_rank = pl.col("funding_hold").rank(method="average")
    grouped = frame.group_by("timestamp").agg(
        [pl.corr(pl.col(c).rank(method="average"), ret_rank).alias(c) for c in cols]
        + [pl.corr(pl.col(c).rank(method="average"), funding_rank).alias(f"{c}{raw_suffix}") for c in cols]
    )
    rows: list[dict[str, Any]] = []
    for name, col in zip(factor_names, cols):
        ic = grouped[col].drop_nulls()
        ic_funding = grouped[f"{col}{raw_suffix}"].drop_nulls()
        mean, std = float(ic.mean()) if ic.len() else None, float(ic.std()) if ic.len() > 1 else None
        rows.append(
            {
                "name": name,
                "mean_rank_ic": mean,
                "ic_t_stat": mean / std * math.sqrt(ic.len()) if mean is not None and std else None,
                "mean_rank_ic_vs_funding": float(ic_funding.mean()) if ic_funding.len() else None,
                "n_periods": int(ic.len()),
            }
        )
    table = pl.DataFrame(
        rows,
        schema={"name": pl.String, "mean_rank_ic": pl.Float64, "ic_t_stat": pl.Float64,
                "mean_rank_ic_vs_funding": pl.Float64, "n_periods": pl.Int64},
        orient="row",
    )
    return (
        table.join(REGISTRY.describe().select("name", "group"), on="name", how="left")
        .select(list(FACTOR_IC_SCHEMA))
        .sort("mean_rank_ic", descending=True)
    )


def make_model(params: Phase1Params) -> LGBMModel:
    return LGBMModel(params.model.lgbm, params.factor_names)


@dataclass
class WalkForwardResult:
    oos: pl.DataFrame  # 各测试窗拼接的样本外预测
    folds: pl.DataFrame  # 每折的训练 / 测试区间、样本量、轮数与测试窗 RankIC
    feature_importance: pl.DataFrame  # 各因子在所有折上的平均增益占比（单行）


def walk_forward(samples: pl.DataFrame, params: Phase1Params) -> WalkForwardResult:
    """Purged Walk-Forward 滚动训练：每折只用训练窗内的样本拟合，在测试窗上打分。"""
    names = list(params.factor_names)
    # 空头负费率保护要把严格截至 t 的原始 funding_last 带进样本外预测（绝不能换成未来的 funding_hold）
    carry: dict[str, str] = {}
    if params.portfolio.short_min_funding is not None:
        raw = f"funding_last{RAW_SUFFIX}"
        if raw not in samples.columns:
            raise ValueError(
                f"short_min_funding 需要样本里的原始 {raw} 列：factors.names 须包含 funding_last，"
                "且 build_samples 须 keep_raw=True"
            )
        carry = {raw: "funding_last"}
    X = samples.select(names).to_numpy()
    y = samples["label"].to_numpy()
    exec_ok = np.isfinite(samples["fwd_ret"].to_numpy())
    stamps = samples["timestamp"].to_numpy()
    folds = sp.walk_forward_folds(samples["timestamp"], params.splitter, hold_hours=params.label.hold_hours)
    if not folds:
        raise RuntimeError(f"样本覆盖的自然月不足以构成一个训练窗（需要超过 {params.splitter.train_months} 个月）")
    oos_parts: list[pl.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    importance_parts: list[pl.DataFrame] = []
    for fold in folds:
        started = time.perf_counter()
        flags = samples.select(sp.train_mask(fold).alias("train"), sp.test_mask(fold).alias("test")).to_numpy()
        train_idx, test_idx = flags[:, 0].astype(bool), flags[:, 1].astype(bool)
        train_idx &= np.isfinite(y)  # 训练样本必须有标签
        row: dict[str, Any] = {
            "fold": fold.index,
            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "n_train": int(train_idx.sum()),
            "n_test": int(test_idx.sum()),
            "n_test_valid": int((test_idx & exec_ok).sum()),
            "best_iteration": None,
            "n_trees": 0,
            "test_rank_ic": None,
            "test_net_rank_ic": None,
            "elapsed_sec": None,
        }
        if row["n_train"] == 0 or row["n_test"] == 0:
            raise RuntimeError(f"第 {fold.index} 折没有可用的训练或测试样本（{fold.train_start} ~ {fold.test_end}）")
        model = make_model(params).fit(X[train_idx], y[train_idx], timestamps=stamps[train_idx])
        scores = model.predict(X[test_idx])
        test_frame = samples.filter(pl.Series(test_idx))
        part = test_frame.select("timestamp", "symbol", "fwd_ret", "funding_hold", "sigma_vol", "exec_ok", "label", *carry)
        if carry:
            part = part.rename(carry)
        part = part.with_columns(pl.Series("score", scores))
        oos_parts.append(part)
        # 测试窗 RankIC：标的收益口径，以及资金费率后净收益口径（逐截面秩相关的测试窗均值）
        ic = mt.rank_ic_table(part)["rank_ic"]
        net_ic = mt.rank_ic_table(part.with_columns(lb.net_return_expr().alias(NET_RETURN_COL)), target_col=NET_RETURN_COL)[
            "rank_ic"
        ]
        row.update(
            best_iteration=model.best_iteration,
            n_trees=model.n_trees_used,
            test_rank_ic=float(ic.mean()) if ic.len() else None,
            test_net_rank_ic=float(net_ic.mean()) if net_ic.len() else None,
            elapsed_sec=time.perf_counter() - started,
        )
        fold_rows.append(row)
        importance_parts.append(pl.DataFrame(model.feature_importance()))
    oos = pl.concat(oos_parts).sort(["timestamp", "symbol"])
    importance = pl.concat(importance_parts).select(pl.col(n).mean().alias(n) for n in names)
    return WalkForwardResult(oos=oos, folds=pl.from_dicts(fold_rows, schema=FOLD_SCHEMA), feature_importance=importance)


def portfolio_scores(oos: pl.DataFrame, params: Phase1Params) -> pl.DataFrame:
    """组合层的输入：样本外分数与可执行标记（样本外预测都已通过币池筛选，一律 ``tradable``）。

    启用空头负费率保护时带上 :func:`walk_forward` 带出的原始 ``funding_last``：严格截至 t，不含未来资金费率。
    """
    cols = ["timestamp", "symbol", "score", "exec_ok", "sigma_vol"]
    if params.portfolio.short_min_funding is not None:
        cols.append("funding_last")
    return oos.select(cols).with_columns(pl.lit(True, dtype=pl.Boolean).alias("tradable"))


def backtest_predictions(
    oos: pl.DataFrame, params: Phase1Params, offset_hours: int
) -> tuple[pf.PortfolioTargets, bt.BacktestResult]:
    """用样本外分数构建组合并走裁判层账本（时间轴包含没有任何样本的调仓时点）。"""
    if oos.height == 0:
        raise RuntimeError("没有样本外预测，无法回测")
    targets = pf.build_target_weights(portfolio_scores(oos, params), params.portfolio)
    timeline = lb.rebalance_timeline(oos["timestamp"].min(), oos["timestamp"].max(), params.freq_hours, offset_hours)
    backtest = bt.run_backtest(
        targets.weights,
        oos.select("timestamp", "symbol", "fwd_ret", "funding_hold"),
        params.cost,
        freq_hours=params.freq_hours,
        timeline=timeline,
    )
    return targets, backtest


def leg_breakdown(oos: pl.DataFrame, weights: pl.DataFrame) -> dict[str, dict[str, float]]:
    """多空两腿的标的收益与资金费率（按目标权重、逐期简单加总；``sum_funding_paid > 0`` 表示付息）。"""
    joined = weights.join(oos, on=["timestamp", "symbol"], how="left")
    out: dict[str, dict[str, float]] = {}
    for name, side in (("long", 1), ("short", -1)):
        leg = joined.filter(pl.col("side") == side)
        out[name] = {
            "n_positions": int(leg.height),
            "sum_price_pnl": float((leg["weight"] * leg["fwd_ret"].fill_null(0.0)).sum()),
            "sum_funding_paid": float((leg["weight"] * leg["funding_hold"].fill_null(0.0)).sum()),
            "avg_period_return": float(leg["fwd_ret"].mean()) if leg.height else float("nan"),
            "avg_period_funding": float(leg["funding_hold"].mean()) if leg.height else float("nan"),
        }
    return out


YEARLY_SCHEMA: dict[str, pl.DataType] = {
    "year": pl.Int32,
    "n_periods": pl.Int64,
    "price_only_nav": pl.Float64,
    "after_funding_nav": pl.Float64,
    "net_nav": pl.Float64,
    "sum_price_pnl": pl.Float64,
    "sum_funding_paid": pl.Float64,
    "sum_cost": pl.Float64,
}


def yearly_table(ledger: pl.DataFrame, fee: float) -> pl.DataFrame:
    """按 UTC 自然年的净值倍数（标的收益 / 扣资金费率后 / 再扣基准成本后）与三项的逐期简单加总。"""
    net = pl.col("gross_ret") - pl.col("funding_ret") - fee * pl.col("turnover")
    return (
        ledger.group_by(pl.col("timestamp").dt.year().alias("year"))
        .agg(
            pl.len().alias("n_periods"),
            (1.0 + pl.col("gross_ret")).product().alias("price_only_nav"),
            (1.0 + pl.col("gross_ret") - pl.col("funding_ret")).product().alias("after_funding_nav"),
            (1.0 + net).product().alias("net_nav"),
            pl.col("gross_ret").sum().alias("sum_price_pnl"),
            pl.col("funding_ret").sum().alias("sum_funding_paid"),
            (-fee * pl.col("turnover")).sum().alias("sum_cost"),
        )
        .select(list(YEARLY_SCHEMA))
        .sort("year")
    )


def btc_exposure(ledger: pl.DataFrame, btc_open: pl.DataFrame, freq_hours: int) -> dict[str, Any]:
    """样本外组合日收益对 BTC 日收益的 OLS 回归斜率与相关系数（docs/PHASE3_STF_SPEC.md 0.3）。

    * 组合日收益：基准成本档净值按 UTC 自然日分组的日收益，与 :func:`trend_correlation` 用的是同一列；
    * BTC 日收益取与当日入账损益**完全相同的时钟窗口**。账本在 ``ts`` 入账的是 ``(ts − H + 1h, ts + 1h]`` 的持仓损益
      （上一截面 ``ts − H`` 的信号在 ``ts − H + 1h`` 开盘建仓、``ts + 1h`` 开盘平仓），所以某日的窗口是
      ``(当日首个有效入账时刻 − H + 1h, 当日末个有效入账时刻 + 1h]``，两端取 BTC 永续在该时刻那根 K 线的开盘价；
    * “有效”指入账的是真实持仓损益（上一行调仓后的敞口 > 0）：建仓之前与空仓期间入账的 0 与市场无关，不参与回归；
      窗口任一端没有 BTC K 线的日子也不参与。

    返回 ``realized_btc_beta``（= cov / var(BTC)）、``btc_daily_return_correlation`` 与参与回归的交易日数 ``n_btc_days``。
    """
    none = {"realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0}
    if ledger.height == 0 or btc_open.height == 0:
        return none
    step, hour = timedelta(hours=freq_hours), timedelta(hours=1)
    us = pl.Datetime("us", "UTC")
    # 本行入账的损益来自上一行调仓后的持仓（gross_exposure 是调仓后的敞口，其损益记在下一行）
    active = ledger.with_columns(_active=(pl.col("gross_exposure").shift(1).fill_null(0.0) > 0)).filter(pl.col("_active"))
    windows = active.group_by(pl.col("timestamp").dt.date().alias("date")).agg(
        pl.col("timestamp").min().alias("_first"), pl.col("timestamp").max().alias("_last")
    )
    btc = btc_open.select(pl.col("timestamp").cast(us).alias("_ts"), pl.col("open").cast(pl.Float64).alias("_px"))
    pairs = (
        daily_returns(ledger)
        .join(windows, on="date", how="inner")
        .select(
            "date",
            pl.col("daily_ret").alias("portfolio_ret"),
            (pl.col("_first").cast(us) - step + hour).alias("_in"),
            (pl.col("_last").cast(us) + hour).alias("_out"),
        )
        .join(btc.rename({"_ts": "_in", "_px": "_px_in"}), on="_in", how="left")
        .join(btc.rename({"_ts": "_out", "_px": "_px_out"}), on="_out", how="left")
        .filter((pl.col("_px_in") > 0) & (pl.col("_px_out") > 0))
        .with_columns(btc_ret=pl.col("_px_out") / pl.col("_px_in") - 1.0)
        .sort("date")
    )
    x = pairs["btc_ret"].to_numpy().astype(float)
    y = pairs["portfolio_ret"].to_numpy().astype(float)
    n = int(x.size)
    if n < 2:
        return dict(none, n_btc_days=n)
    xc, yc = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
    return {
        "realized_btc_beta": sxy / sxx if sxx > 0 else None,
        "btc_daily_return_correlation": sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None,
        "n_btc_days": n,
    }


def quantile_median_summary(quantiles: pl.DataFrame, ppy: float) -> dict[str, Any]:
    """各分组逐期收益的中位数 × 每年期数，以及逐期多空价差（最高组 − 最低组）的中位数 × 每年期数。

    与均值表互补：均值受少数极端合约影响大，中位数不受；分组方式与 :func:`src.judge.metrics.quantile_returns` 相同。
    """
    if quantiles.height == 0:
        return {"median_ann_return": [], "spread_median_ann_return": None}
    medians = quantiles.group_by("group").agg(pl.col("ret").median()).sort("group")["ret"].to_numpy() * ppy
    spread = mt.long_short_spread(quantiles)
    return {
        "median_ann_return": medians.tolist(),
        "spread_median_ann_return": float(np.median(spread) * ppy) if spread.size else None,
    }


def evaluate(
    oos: pl.DataFrame,
    targets: pf.PortfolioTargets,
    backtest: bt.BacktestResult,
    params: Phase1Params,
    *,
    btc_open: pl.DataFrame | None = None,
) -> tuple[dict[str, Any], pl.DataFrame, pl.DataFrame]:
    """样本外指标与验收门槛的逐项判定。返回 ``(指标字典, 分层明细, 成本压力测试表)``。

    RankIC 与五组分层按两种口径并列汇报：标的收益 ``fwd_ret``（与 v1 可比）和资金费率后净收益 ``net_fwd_ret``。
    验收门槛（Gate 2）按训练目标的口径判定：``target_mode="price"`` 看 ``fwd_ret``，``"net_funding"`` 看 ``net_fwd_ret``。
    除五组分层均值外，另给出各分组逐期收益的中位数年化与 G5−G1 多空价差（docs/PHASE3_STF_SPEC.md 0.3）。

    Args:
        btc_open: BTC 永续的 ``(timestamp, open)``，用于计算 ``realized_btc_beta``（见 :func:`btc_exposure`）；缺省不给时该项为 None。
    """
    ppy = mt.periods_per_year(params.freq_hours)
    valid = oos.filter(pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite())
    valid_net = valid.with_columns(lb.net_return_expr().alias(NET_RETURN_COL))
    ic = mt.ic_summary(mt.rank_ic_table(valid)["rank_ic"], ppy)
    net_ic = mt.ic_summary(mt.rank_ic_table(valid_net, target_col=NET_RETURN_COL)["rank_ic"], ppy)
    quantiles = mt.quantile_returns(valid, n_groups=N_GROUPS)
    quantile_summary = mt.quantile_summary(quantiles, ppy)
    spread = mt.performance_metrics(mt.long_short_spread(quantiles), ppy)
    net_quantiles = mt.quantile_returns(valid_net, n_groups=N_GROUPS, target_col=NET_RETURN_COL)
    net_quantile_summary = mt.quantile_summary(net_quantiles, ppy)
    net_spread = mt.performance_metrics(mt.long_short_spread(net_quantiles), ppy)
    stress = mt.stress_table(backtest)
    base = stress.filter(pl.col("cost_one_way") == params.cost.fee_one_way).row(0, named=True)
    monotonic = mt.quantile_monotonic(quantile_summary)
    net_monotonic = mt.quantile_monotonic(net_quantile_summary)
    gate_ic, gate_monotonic = (net_ic, net_monotonic) if params.label.target_mode == "net_funding" else (ic, monotonic)
    median = quantile_median_summary(quantiles, ppy)
    net_median = quantile_median_summary(net_quantiles, ppy)

    # 诚实扣费：标的收益、资金费率净收支、摩擦成本三项分别列示
    ledger = backtest.ledger
    gross = ledger["gross_ret"]
    funding = ledger["funding_ret"]
    # 账本末行是最后一期的入账，不是调仓截面；未调仓的截面（没有任何样本，如全市场停摆）只出现在时间轴上
    sections = ledger.head(max(ledger.height - 1, 0))
    skipped = sections.filter(~pl.col("rebalanced"))
    price_only = mt.performance_metrics(gross, ppy)
    after_funding = mt.performance_metrics(gross - funding, ppy)
    exposure = btc_exposure(ledger, btc_open, params.freq_hours) if btc_open is not None else {
        "realized_btc_beta": None, "btc_daily_return_correlation": None, "n_btc_days": 0
    }
    metrics: dict[str, Any] = {
        "oos_start": oos["timestamp"].min(),
        "oos_end": oos["timestamp"].max(),
        "n_oos_rows": int(oos.height),
        "n_valid_rows": int(valid.height),
        "n_cross_sections": ic["n_periods"],
        "universe_size_median": float(valid.group_by("timestamp").len()["len"].median()),
        "mean_rank_ic": ic["mean_rank_ic"],
        "std_rank_ic": ic["std_rank_ic"],
        "icir": ic["icir"],
        "icir_annualized": ic["icir_annualized"],
        "ic_t_stat": ic["ic_t_stat"],
        "ic_positive_rate": ic["ic_positive_rate"],
        "net_rank_ic": net_ic["mean_rank_ic"],
        "net_ic": net_ic,  # 净收益口径的完整 RankIC 汇总（键同上：std / icir / t / 正占比）
        "quantile_ann_return": quantile_summary["ann_ret"].to_list(),
        "quantile_mean_excess": quantile_summary["mean_excess"].to_list(),
        "quantile_excess_t_stat": quantile_summary["excess_t_stat"].to_list(),
        "quantile_monotonic": monotonic,
        "quantile_median_ann_return": median["median_ann_return"],
        "long_short_spread_median_ann_return": median["spread_median_ann_return"],
        "long_short_spread_ann_return": spread["ann_return"],
        "long_short_spread_sharpe": spread["sharpe"],
        "net_quantile_ann_return": net_quantile_summary["ann_ret"].to_list(),
        "net_quantile_mean_excess": net_quantile_summary["mean_excess"].to_list(),
        "net_quantile_excess_t_stat": net_quantile_summary["excess_t_stat"].to_list(),
        "net_quantile_monotonic": net_monotonic,
        "net_quantile_median_ann_return": net_median["median_ann_return"],
        "net_long_short_spread_median_ann_return": net_median["spread_median_ann_return"],
        "net_long_short_spread_ann_return": net_spread["ann_return"],
        "net_long_short_spread_sharpe": net_spread["sharpe"],
        # 市场暴露：样本外组合日收益对 BTC 日收益（未给 BTC 价格时为 None）
        "realized_btc_beta": exposure["realized_btc_beta"],
        "btc_daily_return_correlation": exposure["btc_daily_return_correlation"],
        "n_btc_days": exposure["n_btc_days"],
        "n_ledger_periods": int(ledger.height),
        "n_cross_sections_total": int(sections.height),
        "n_no_rebalance": int(skipped.height),
        "no_rebalance_timestamps": skipped["timestamp"].to_list(),
        "avg_turnover": base["avg_turnover"],
        "daily_turnover": base["avg_turnover"] * 24.0 / params.freq_hours,
        "sum_gross_ret": float(gross.sum()),
        "sum_funding_ret": float(funding.sum()),
        "sum_cost_ret": float(-(params.cost.fee_one_way * ledger["turnover"]).sum()),
        "break_even_cost_one_way": float((gross - funding).sum() / ledger["turnover"].sum())
        if ledger["turnover"].sum() > 0
        else None,
        "legs": leg_breakdown(oos, targets.weights),
        "price_only": {k: price_only[k] for k in ("ann_return", "sharpe", "max_drawdown")},
        "after_funding": {k: after_funding[k] for k in ("ann_return", "sharpe", "max_drawdown")},
        "total_return": base["total_return"],
        "ann_return": base["ann_return"],
        "ann_vol": base["ann_vol"],
        "sharpe": base["sharpe"],
        "sortino": base["sortino"],
        "max_drawdown": base["max_drawdown"],
        "calmar": base["calmar"],
        "win_rate": base["win_rate"],
    }
    metrics["acceptance"] = {
        "rank_ic_ge_0.025": bool(gate_ic["mean_rank_ic"] >= RANK_IC_FLOOR),
        "quantile_monotonic": bool(gate_monotonic),
        "sharpe_ge_1.5": bool(base["sharpe"] >= SHARPE_FLOOR),
        "max_drawdown_within_20pct": bool(base["max_drawdown"] >= MAX_DRAWDOWN_FLOOR),
        "positive_sharpe": bool(base["sharpe"] > 0),
    }
    return metrics, quantiles, stress


@dataclass
class OffsetResult:
    offset_hours: int
    n_samples: int
    wf: WalkForwardResult
    targets: pf.PortfolioTargets
    backtest: bt.BacktestResult
    metrics: dict[str, Any]
    quantiles: pl.DataFrame
    stress: pl.DataFrame
    factor_ic: pl.DataFrame  # 单因子逐截面 RankIC（全样本，描述性）
    yearly: pl.DataFrame  # 分年度净值倍数与三项拆解
    elapsed_sec: float


def run_offset(
    history: pl.DataFrame, factors: pl.DataFrame, params: Phase1Params, offset_hours: int, *, console: Console | None = None
) -> OffsetResult:
    """单个调仓相位的完整流程：样本 → 滚动训练 → 组合 → 账本 → 指标。"""
    con = console or Console(quiet=True)
    started = time.perf_counter()
    samples = build_samples(history, factors, params, offset_hours, keep_raw=True)
    con.print(
        f"  [offset={offset_hours}] 样本 {samples.height:,} 行，"
        f"可交易合约中位数 {samples.group_by('timestamp').len()['len'].median():.0f}，"
        f"样本区间 {samples['timestamp'].min():%Y-%m-%d} ~ {samples['timestamp'].max():%Y-%m-%d}"
    )
    factor_ic = factor_ic_table(samples, params.factor_names)
    wf = walk_forward(samples, params)
    con.print(f"  [offset={offset_hours}] {wf.folds.height} 折滚动训练完成，样本外预测 {wf.oos.height:,} 行")
    targets, backtest = backtest_predictions(wf.oos, params, offset_hours)
    btc_open = history.filter(pl.col("symbol") == params.btc_symbol).select("timestamp", "open")
    metrics, quantiles, stress = evaluate(wf.oos, targets, backtest, params, btc_open=btc_open)
    return OffsetResult(
        offset_hours=offset_hours,
        n_samples=int(samples.height),
        wf=wf,
        targets=targets,
        backtest=backtest,
        metrics=metrics,
        quantiles=quantiles,
        stress=stress,
        factor_ic=factor_ic,
        yearly=yearly_table(backtest.ledger, params.cost.fee_one_way),
        elapsed_sec=time.perf_counter() - started,
    )


# --------------------------------------------------------------------------------------
# 汇总与落盘
# --------------------------------------------------------------------------------------
def daily_returns(ledger: pl.DataFrame) -> pl.DataFrame:
    """按 UTC 自然日的日收益（当日最后一期净值相对前一日）。"""
    return (
        ledger.group_by(pl.col("timestamp").dt.date().alias("date"))
        .agg(pl.col("nav").last())
        .sort("date")
        .with_columns((pl.col("nav") / pl.col("nav").shift(1).fill_null(1.0) - 1.0).alias("daily_ret"))
    )


def trend_correlation(results: Sequence[OffsetResult]) -> float | None:
    """各调仓相位日收益的相关系数（少于两个相位时为 None）。"""
    if len(results) < 2:
        return None
    daily = [daily_returns(r.backtest.ledger).rename({"daily_ret": f"ret_{r.offset_hours}"}) for r in results]
    merged = daily[0]
    for frame in daily[1:]:
        merged = merged.join(frame, on="date", how="inner")
    cols = [c for c in merged.columns if c.startswith("ret_")]
    return float(np.corrcoef([merged[c].to_numpy() for c in cols])[0, 1])


def fold_ic_summary(folds: pl.DataFrame, col: str) -> dict[str, Any]:
    """逐折样本外 RankIC 的汇总：折数、均值、中位数、最小、最大与正折占比（缺失的折不计）。"""
    values = folds[col].drop_nulls().to_numpy()
    if values.size == 0:
        return {"n_folds": 0, "mean": None, "median": None, "min": None, "max": None, "positive_rate": None}
    return {
        "n_folds": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "positive_rate": float((values > 0).mean()),
    }


def build_summary(params: Phase1Params, results: Sequence[OffsetResult], data_info: dict[str, Any]) -> dict[str, Any]:
    """一次运行的汇总：逐相位指标、跨相位验收判定与数据概况。"""
    all_of = lambda key: all(r.metrics["acceptance"][key] for r in results)  # noqa: E731
    correlation = trend_correlation(results)
    acceptance = {
        "rank_ic_ge_0.025_all_offsets": all_of("rank_ic_ge_0.025"),
        "quantile_monotonic_all_offsets": all_of("quantile_monotonic"),
        "sharpe_ge_1.5_all_offsets": all_of("sharpe_ge_1.5"),
        "max_drawdown_within_20pct_all_offsets": all_of("max_drawdown_within_20pct"),
        "positive_sharpe_all_offsets": all_of("positive_sharpe"),
        "trend_consistent": bool(len(results) >= 2 and correlation is not None and correlation > 0),
    }
    acceptance["passed"] = bool(all(acceptance.values()))
    return {
        "run_id": params.run_id,
        "run_name": params.run_name,
        "created_at": datetime.now(UTC),
        "smoke": data_info.get("source") == "synthetic",
        "data": data_info,
        "freq_hours": params.freq_hours,
        "target_mode": params.label.target_mode,  # Gate 2（RankIC 与分层单调）按它判定的收益口径
        "oos_offsets_hours": [r.offset_hours for r in results],
        "trend_daily_return_correlation": correlation,
        "results": {
            f"offset_{r.offset_hours}": {
                "metrics": r.metrics,
                "yearly": r.yearly.to_dicts(),
                "stress": r.stress.to_dicts(),
                "folds": fold_details(r.wf.folds).to_dicts(),
                "fold_rank_ic": fold_ic_summary(r.wf.folds, "test_rank_ic"),
                "fold_net_rank_ic": fold_ic_summary(r.wf.folds, "test_net_rank_ic"),
                # 不提供特征重要性的模型（如阶段三的深度模型）留空列表
                "feature_importance": importance_table(r).select("name", "group", "importance").to_dicts()
                if r.wf.feature_importance.width
                else [],
                "n_samples": r.n_samples,
                "elapsed_sec": r.elapsed_sec,
            }
            for r in results
        },
        "acceptance": acceptance,
        # Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，不在这里
        "gates": {
            "gate_2": acceptance["rank_ic_ge_0.025_all_offsets"] and acceptance["quantile_monotonic_all_offsets"],
            "gate_3": (
                acceptance["sharpe_ge_1.5_all_offsets"]
                and acceptance["max_drawdown_within_20pct_all_offsets"]
                and acceptance["positive_sharpe_all_offsets"]
                and acceptance["trend_consistent"]
            ),
        },
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return str(obj)


def _yamlable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _yamlable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yamlable(v) for v in obj]
    if isinstance(obj, (frozenset, set)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    return obj


def nav_frame(result: bt.BacktestResult) -> pl.DataFrame:
    """各成本档的净值序列（与账本等长）。"""
    return pl.DataFrame({"timestamp": result.ledger["timestamp"], **{f"nav_{c:.4f}": result.nav[c] for c in sorted(result.nav)}})


def importance_table(result: OffsetResult) -> pl.DataFrame:
    """因子平均增益占比（跨折），按占比降序。"""
    frame = result.wf.feature_importance
    return (
        frame.unpivot(on=frame.columns, variable_name="name", value_name="importance")
        .join(REGISTRY.describe(), on="name", how="left")
        .sort("importance", descending=True)
    )


REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")


def _write_summary_files(
    folder: Path,
    params: Phase1Params,
    results: Sequence[OffsetResult],
    summary: dict[str, Any],
    cfg: dict[str, Any],
    *,
    render: Callable[[Any, Sequence[OffsetResult], dict[str, Any]], str] | None = None,
) -> None:
    """写运行汇总的三个文件（入库的 ``reports/<run_id>/`` 与本地产物目录共用）。

    ``render`` 生成 ``summary.md``，缺省是阶段一的 :func:`summary_markdown`；其他模型可以传入自己的排版函数。
    """
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数；offsets 为命令行覆盖后的调仓相位",
        "config": _yamlable(cfg),
        "resolved": _yamlable(asdict(params)),
        "acceptance": summary["acceptance"],
    }
    (folder / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (folder / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text((render or summary_markdown)(params, results, summary), encoding="utf-8")


def save_report(
    params: Phase1Params,
    results: Sequence[OffsetResult],
    summary: dict[str, Any],
    cfg: dict[str, Any],
    *,
    render: Callable[[Any, Sequence[OffsetResult], dict[str, Any]], str] | None = None,
    folder: Path | None = None,
) -> Path:
    """把运行汇总（``REPORT_FILES``）写入 ``<reports_dir>/<run_id>/``，返回该目录。

    该目录随代码一起提交、推送（AGENTS.md 第 4、5 节），所以这里**只写汇总文件**；
    账本、预测、持仓等明细一律留在不入库的 ``outputs/<run_id>/``。

    ``folder`` 指定写入目录（缺省 ``<reports_dir>/<run_id>/``）。阶段三把同一份汇总另写一份到 ``outputs/<run_id>/`` 时用它，
    而不是改写 ``params.reports_dir``——否则两份 ``config_snapshot.yaml`` 里的 ``run.reports_dir`` 会不一样。
    """
    folder = params.reports_dir / params.run_id if folder is None else folder
    _write_summary_files(folder, params, results, summary, cfg, render=render)
    return folder


def save_outputs(
    params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any], cfg: dict[str, Any]
) -> Path:
    """把汇总与各相位的明细写入 ``<output_dir>/<run_id>/``（不入库），返回该目录。"""
    out_dir = params.output_dir / params.run_id
    _write_summary_files(out_dir, params, results, summary, cfg)
    for r in results:
        folder = out_dir / f"offset_{r.offset_hours}"
        folder.mkdir(exist_ok=True)
        r.wf.oos.write_parquet(folder / "oos_predictions.parquet")
        r.backtest.ledger.write_csv(folder / "ledger.csv")
        nav_frame(r.backtest).write_csv(folder / "nav.csv")
        r.targets.weights.write_csv(folder / "portfolio_weights.csv")
        r.targets.log.write_csv(folder / "portfolio_log.csv")
        if r.targets.rank_scores is not None:  # 仅启用信号平滑 / 空头保护时有
            r.targets.rank_scores.write_csv(folder / "rank_scores.csv")
        r.wf.folds.write_csv(folder / "folds.csv")
        importance_table(r).write_csv(folder / "feature_importance.csv")
        r.quantiles.write_csv(folder / "quantile_returns.csv")
        mt.quantile_summary(r.quantiles, mt.periods_per_year(params.freq_hours)).write_csv(folder / "quantile_summary.csv")
        r.stress.write_csv(folder / "stress_test.csv")
        r.factor_ic.write_csv(folder / "single_factor_ic.csv")
        r.yearly.write_csv(folder / "yearly.csv")
    return out_dir


# --------------------------------------------------------------------------------------
# 终端汇总与 Markdown 报告（同一份数据，两种渲染）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Section:
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    left: tuple[str, ...] = ()  # 左对齐的列，其余右对齐
    note: str = ""
    subtables: tuple[Section, ...] = ()  # 同一小节内的附加表（Markdown 里是三级标题，不新增小节）


def _fmt(value: Any, digits: int = 4, *, pct: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value * 100:.{digits}f}%" if pct else f"{value:.{digits}f}"


def _pass(flag: bool) -> str:
    return "通过" if flag else "未通过"


def _headline_section(params: Phase1Params, results: Sequence[OffsetResult], *, per: str = "月") -> Section:
    rows = []
    for r in results:
        m = r.metrics
        rows.append(
            (
                str(r.offset_hours),
                f"{m['oos_start']:%Y-%m-%d} ~ {m['oos_end']:%Y-%m-%d}",
                f"{m['n_cross_sections']:,}",
                _fmt(m["mean_rank_ic"]),
                _fmt(m["net_rank_ic"]),
                _fmt(m["ic_t_stat"], 2),
                _fmt(m["ic_positive_rate"], 1, pct=True),
                "是" if m["quantile_monotonic"] else "否",
                "是" if m["net_quantile_monotonic"] else "否",
                _fmt(m["ann_return"], 2, pct=True),
                _fmt(m["ann_vol"], 1, pct=True),
                _fmt(m["sharpe"], 2),
                _fmt(m["max_drawdown"], 2, pct=True),
                _fmt(m["daily_turnover"], 2, pct=True),
            )
        )
    return Section(
        title=f"样本外表现（单边成本 {params.cost.fee_one_way:.2%} + 真实资金费率）",
        header=("offset", "样本外区间", "截面数", "RankIC", "净 RankIC", "IC t", "IC>0", "分层单调", "净分层单调",
                "年化收益", "年化波动", "夏普", "最大回撤", "日均换手"),
        rows=tuple(rows),
        left=("offset", "样本外区间", "分层单调", "净分层单调"),
        note="IC = 逐截面 Spearman 秩相关；日均换手 = 每期双边权重变动之和 × 每天期数。"
        "RankIC / IC t / IC>0 / 分层单调按标的收益 fwd_ret 计（与 v1 可比）；"
        "“净”按资金费率后净收益 net_fwd_ret = fwd_ret − funding_hold 计。",
        subtables=(*_fold_sections(results, per=per), _btc_exposure_section(results)),
    )


def _btc_exposure_section(results: Sequence[OffsetResult]) -> Section:
    """样本外组合对 BTC 的市场暴露（docs/PHASE3_STF_SPEC.md 0.3）：检验策略是否真正脱离“做空高波山寨 Beta”。"""
    rows = [
        (
            str(r.offset_hours),
            _fmt(m["realized_btc_beta"], 3),
            _fmt(m["btc_daily_return_correlation"], 3),
            str(m["n_btc_days"]),
        )
        for r in results
        for m in (r.metrics,)
    ]
    return Section(
        title="市场暴露：样本外组合日收益对 BTC 日收益（基准成本档）",
        header=("offset", "realized_btc_beta", "与 BTC 日收益相关系数", "参与回归的交易日数"),
        rows=tuple(rows),
        left=("offset",),
        note="realized_btc_beta = 组合日收益对 BTC 日收益的 OLS 回归斜率 cov(r_p, r_BTC) / var(r_BTC)；"
        "相关系数为两者的皮尔逊相关。组合日收益 = 基准成本档净值按 UTC 自然日的日收益；BTC 日收益取与当日入账损益"
        "相同的时钟窗口（首个有效入账区间的建仓时刻 → 末个有效入账区间的平仓时刻）上 BTC 永续开盘价的变化；"
        "空仓期与缺 BTC K 线的日子不参与。",
    )


def _test_window(row: dict[str, Any]) -> str:
    """折的测试窗（``test_end`` 不含）：单月显示 ``YYYY-MM``，多月显示 ``YYYY-MM ~ YYYY-MM``。"""
    start, end = row["test_start"], row["test_end"]
    last = sp.add_months(end.year, end.month, -1)
    single = (last[0], last[1]) == (start.year, start.month)
    return f"{start:%Y-%m}" if single else f"{start:%Y-%m} ~ {last[0]:04d}-{last[1]:02d}"


def _fold_sections(results: Sequence[OffsetResult], *, per: str = "月") -> tuple[Section, Section]:
    """逐折样本外 RankIC：汇总统计与紧凑明细（标的收益 / 净收益两种口径并列）。``per`` 是一折覆盖的时间单位。"""
    stats = {
        r.offset_hours: (fold_ic_summary(r.wf.folds, "test_rank_ic"), fold_ic_summary(r.wf.folds, "test_net_rank_ic"))
        for r in results
    }
    rows = []
    for r in results:
        for label, s in zip(("标的收益 fwd_ret", "净收益 net_fwd_ret"), stats[r.offset_hours], strict=True):
            rows.append(
                (
                    str(r.offset_hours),
                    label,
                    str(s["n_folds"]),
                    _fmt(s["mean"]),
                    _fmt(s["median"]),
                    _fmt(s["min"]),
                    _fmt(s["max"]),
                    _fmt(s["positive_rate"], 1, pct=True),
                )
            )
    summary = Section(
        title=f"逐折样本外 RankIC 汇总（每个测试{per}一折）",
        header=("offset", "口径", "折数", "均值", "中位数", "最小", "最大", "正折占比"),
        rows=tuple(rows),
        left=("offset", "口径"),
        note=f"每折取该测试{per}内各截面 RankIC 的均值，再在折之间统计。",
    )
    header: tuple[str, ...] = ("折", "测试窗")
    for r in results:
        header += (f"RankIC (offset {r.offset_hours})", f"净 RankIC (offset {r.offset_hours})")
    tables = {r.offset_hours: {row["fold"]: row for row in r.wf.folds.iter_rows(named=True)} for r in results}
    rows = []
    for i in range(max(r.wf.folds.height for r in results)):
        first = next(tables[o][i] for o in tables if i in tables[o])
        cells = [str(i), _test_window(first)]
        for r in results:
            row = tables[r.offset_hours].get(i)
            cells += ["-" if row is None else _fmt(row["test_rank_ic"]), "-" if row is None else _fmt(row["test_net_rank_ic"])]
        rows.append(tuple(cells))
    detail = Section(
        title="逐折样本外 RankIC 明细",
        header=header,
        rows=tuple(rows),
        left=("折", "测试窗"),
    )
    return summary, detail


def _cost_section(results: Sequence[OffsetResult]) -> Section:
    """标的收益 → 扣资金费率 → 再扣摩擦成本 的逐项列示（AGENTS.md 铁律 5）。"""
    rows = []
    for r in results:
        m = r.metrics
        rows.append(
            (
                str(r.offset_hours),
                _fmt(m["price_only"]["ann_return"], 2, pct=True),
                _fmt(m["price_only"]["sharpe"], 2),
                _fmt(m["after_funding"]["ann_return"], 2, pct=True),
                _fmt(m["after_funding"]["sharpe"], 2),
                _fmt(m["ann_return"], 2, pct=True),
                _fmt(m["sharpe"], 2),
                _fmt(m["sum_funding_ret"], 2, pct=True),
                _fmt(m["sum_cost_ret"], 2, pct=True),
                _fmt(m["break_even_cost_one_way"], 3, pct=True),
                str(m["n_no_rebalance"]),
            )
        )
    return Section(
        title="收益拆解（基准成本档）",
        header=("offset", "标的收益", "夏普", "扣资金费率后", "夏普", "再扣摩擦成本后", "夏普",
                "累计资金费率付息", "累计摩擦成本", "盈亏平衡单边成本", "未调仓截面"),
        rows=tuple(rows),
        left=("offset",),
        note="年化列为复利年化；累计列为逐期简单加总（付息 / 支出为负贡献）；盈亏平衡 = 扣资金费率后的累计收益 / 累计换手，"
             "即令净收益为零的单边成本。",
    )


def _leg_section(results: Sequence[OffsetResult]) -> Section:
    rows = []
    for r in results:
        for name, label in (("long", "多头"), ("short", "空头")):
            leg = r.metrics["legs"][name]
            rows.append(
                (
                    str(r.offset_hours),
                    label,
                    f"{leg['n_positions']:,}",
                    _fmt(leg["avg_period_return"], 4, pct=True),
                    _fmt(leg["avg_period_funding"], 4, pct=True),
                    _fmt(leg["sum_price_pnl"], 2, pct=True),
                    _fmt(leg["sum_funding_paid"], 2, pct=True),
                )
            )
    return Section(
        title="多空两腿拆解",
        header=("offset", "腿", "持仓次数", "平均每期标的收益", "平均每期资金费率", "累计标的收益", "累计资金费率付息"),
        rows=tuple(rows),
        left=("offset", "腿"),
        note="按目标权重逐期简单加总；累计资金费率付息 > 0 表示该腿净付息（空头腿做空负费率合约时付息）。",
    )


def _yearly_section(results: Sequence[OffsetResult]) -> Section:
    rows = [
        (
            str(r.offset_hours),
            str(row["year"]),
            f"{row['n_periods']:,}",
            f"{row['price_only_nav']:.3f}x",
            f"{row['after_funding_nav']:.3f}x",
            f"{row['net_nav']:.3f}x",
            _fmt(row["sum_funding_paid"], 2, pct=True),
            _fmt(row["sum_cost"], 2, pct=True),
        )
        for r in results
        for row in r.yearly.iter_rows(named=True)
    ]
    return Section(
        title="分年度净值倍数（基准成本档）",
        header=("offset", "年份", "期数", "标的收益", "扣资金费率后", "净值", "Σ资金费率付息", "Σ摩擦成本"),
        rows=tuple(rows),
        left=("offset", "年份"),
        note="倍数为该 UTC 自然年内的复利净值（期初 = 1）；Σ 为逐期简单加总。",
    )


def _quantile_section(results: Sequence[OffsetResult]) -> Section:
    rows = [
        (
            str(r.offset_hours),
            *[_fmt(v, 1, pct=True) for v in r.metrics["quantile_ann_return"]],
            _fmt(r.metrics["long_short_spread_ann_return"], 1, pct=True),
        )
        for r in results
    ]
    return Section(
        title=f"{N_GROUPS} 组分层年化收益（第 {N_GROUPS} 组分数最高）",
        header=("offset", *[f"G{i}" for i in range(1, N_GROUPS + 1)], "多空价差（高-低）"),
        rows=tuple(rows),
        left=("offset",),
        note="按样本外分数在币池内升序分组；收益为标的收益率（未扣资金费率与成本）的均值 × 每年期数。",
        subtables=(_net_quantile_section(results), _quantile_median_section(results)),
    )


def _quantile_median_section(results: Sequence[OffsetResult]) -> Section:
    """各分组逐期收益的中位数年化与 G5−G1 多空价差（与均值表同一分组；均值受极端合约影响大，中位数不受）。"""
    rows = []
    for r in results:
        for label, prefix in (("标的收益 fwd_ret", ""), ("净收益 net_fwd_ret", "net_")):
            m = r.metrics
            rows.append(
                (
                    str(r.offset_hours),
                    label,
                    *[_fmt(v, 1, pct=True) for v in m[f"{prefix}quantile_median_ann_return"]],
                    _fmt(m[f"{prefix}long_short_spread_median_ann_return"], 1, pct=True),
                )
            )
    return Section(
        title=f"{N_GROUPS} 组分层中位数年化收益与 G{N_GROUPS}−G1 多空价差（未扣成本）",
        header=("offset", "口径", *[f"G{i}" for i in range(1, N_GROUPS + 1)], f"多空价差 G{N_GROUPS}−G1"),
        rows=tuple(rows),
        left=("offset", "口径"),
        note="分组方式与上表相同；各组的值为该组逐截面收益的中位数 × 每年期数，"
        f"多空价差为逐截面“第 {N_GROUPS} 组收益 − 第 1 组收益”的中位数 × 每年期数（不等于两个中位数之差）。",
    )


def _net_quantile_section(results: Sequence[OffsetResult]) -> Section:
    """同一分组下的资金费率后净收益：五组净年化、净 RankIC 与净分层单调性。"""
    rows = [
        (
            str(r.offset_hours),
            *[_fmt(v, 1, pct=True) for v in r.metrics["net_quantile_ann_return"]],
            _fmt(r.metrics["net_long_short_spread_ann_return"], 1, pct=True),
            _fmt(r.metrics["net_rank_ic"]),
            _fmt(r.metrics["net_ic"]["ic_t_stat"], 2),
            _fmt(r.metrics["net_ic"]["ic_positive_rate"], 1, pct=True),
            "是" if r.metrics["net_quantile_monotonic"] else "否",
        )
        for r in results
    ]
    return Section(
        title="资金费率后净收益口径（net_fwd_ret = fwd_ret − funding_hold）",
        header=("offset", *[f"G{i}" for i in range(1, N_GROUPS + 1)], "多空价差（高-低）",
                "净 RankIC", "净 IC t", "净 IC>0", "分层单调"),
        rows=tuple(rows),
        left=("offset", "分层单调"),
        note="分组方式与上表相同；收益为扣除持仓期资金费率后的净收益（未扣摩擦成本）的均值 × 每年期数。",
    )


def _stress_section(results: Sequence[OffsetResult]) -> Section:
    levels = sorted({float(c) for r in results for c in r.stress["cost_one_way"].to_list()})
    rows = []
    for r in results:
        cells = []
        for c in levels:
            row = r.stress.filter(pl.col("cost_one_way") == c).row(0, named=True)
            cells.append(f"{_fmt(row['sharpe'], 2)} / {_fmt(row['max_drawdown'], 1, pct=True)}")
        rows.append((str(r.offset_hours), *cells))
    return Section(
        title="成本压力测试（夏普 / 最大回撤）",
        header=("offset", *[f"{c:.2%}" for c in levels]),
        rows=tuple(rows),
        left=("offset",),
        note="各档单边成本均已扣除真实资金费率。",
    )


def _factor_ic_section(results: Sequence[OffsetResult], hold_hours: int) -> Section:
    """单因子逐截面 RankIC：按第一个相位的 IC 降序排列各因子。"""
    first = results[0].factor_ic.sort("mean_rank_ic", descending=True)
    header: tuple[str, ...] = ("因子", "组")
    for r in results:
        header += (f"IC (offset {r.offset_hours})", "IC t", "对资金费率 IC")
    tables = {r.offset_hours: {row["name"]: row for row in r.factor_ic.iter_rows(named=True)} for r in results}
    rows = []
    for name in first["name"]:
        cells = [name, tables[results[0].offset_hours][name]["group"]]
        for r in results:
            row = tables[r.offset_hours][name]
            cells += [_fmt(row["mean_rank_ic"]), _fmt(row["ic_t_stat"], 1), _fmt(row["mean_rank_ic_vs_funding"])]
        rows.append(tuple(cells))
    return Section(
        title="单因子逐截面 RankIC（全样本，含训练期，仅作描述）",
        header=header,
        rows=tuple(rows),
        left=("因子", "组"),
        note=f"对象为 {hold_hours}H 执行收益率（IC）与持仓期累计资金费率（对资金费率 IC）；不参与训练与选币。",
        subtables=_importance_sections(results),
    )


def _importance_sections(results: Sequence[OffsetResult]) -> tuple[Section, ...]:
    """各相位的特征增益占比（跨折平均 gain 占比，全量因子，降序）。"""
    return tuple(
        Section(
            title=f"特征增益占比（offset {r.offset_hours}，跨折平均 gain 占比，和为 1）",
            header=("因子", "组", "平均增益占比"),
            rows=tuple(
                (row["name"], row["group"], _fmt(row["importance"], 2, pct=True))
                for row in importance_table(r).iter_rows(named=True)
            ),
            left=("因子", "组"),
        )
        for r in results
    )


def _acceptance_section(params: Phase1Params, summary: dict[str, Any], *, title: str = "阶段一验收门槛（docs/PHASE1_SPEC.md 5.2）") -> Section:
    offsets = summary["oos_offsets_hours"]
    basis = "净收益 net_fwd_ret" if params.label.target_mode == "net_funding" else "标的收益 fwd_ret"
    pair = " 与 ".join(f"offset={o}" for o in offsets)
    labels = {
        "rank_ic_ge_0.025_all_offsets": f"全历史滚动样本外平均 RankIC ≥ 0.025（各相位；{basis}口径）",
        "quantile_monotonic_all_offsets": f"五组分层收益单调递增（各相位；{basis}口径）",
        "sharpe_ge_1.5_all_offsets": f"扣除 {params.cost.fee_one_way:.2%} 成本与资金费率后夏普 ≥ 1.5（各相位）",
        "max_drawdown_within_20pct_all_offsets": "最大回撤 ≤ 20%（各相位）",
        "positive_sharpe_all_offsets": f"{pair} 均为正夏普",
        "trend_consistent": f"{pair} 趋势一致（日收益相关系数 > 0）",
    }
    rows = []
    for key, label in labels.items():
        flag = bool(summary["acceptance"][key])
        note = _fmt(summary["trend_daily_return_correlation"], 3) if key == "trend_consistent" else ""
        rows.append((label, _pass(flag), note))
    rows.append(("Gate 2：信号质量（RankIC 与分层单调两项）", _pass(bool(summary["gates"]["gate_2"])), ""))
    rows.append(("Gate 3：策略净值（夏普、回撤、正夏普、趋势一致四项）", _pass(bool(summary["gates"]["gate_3"])), ""))
    rows.append(("总体（第 2、3 条）", _pass(bool(summary["acceptance"]["passed"])), ""))
    return Section(
        title=title,
        header=("门槛", "结果", "备注"),
        rows=tuple(rows),
        left=("门槛",),
        note="第 1 条（防泄露与账务单元测试全绿）由 pytest 判定，不在此表内。",
    )


def evaluation_sections(params: Phase1Params, results: Sequence[OffsetResult], *, per: str = "月") -> list[Section]:
    """与模型无关的评估小节：样本外表现、收益拆解、多空两腿、分年度、五组分层、成本压力测试。

    只要 ``results`` 带有各相位的指标与逐折 RankIC（阶段一的 LightGBM、阶段三的深度模型都一样），就能复用，
    保证不同模型的样本外评估与报告是同一套口径、同一套排版。
    """
    return [
        _headline_section(params, results, per=per),
        _cost_section(results),
        _leg_section(results),
        _yearly_section(results),
        _quantile_section(results),
        _stress_section(results),
    ]


def report_sections(params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> list[Section]:
    """终端汇总与 Markdown 报告共用的各张表。"""
    return [
        *evaluation_sections(params, results),
        _factor_ic_section(results, params.label.hold_hours),
        _acceptance_section(params, summary),
    ]


def _rich_table(section: Section) -> Table:
    table = Table(title=section.title, box=None, title_style="bold")
    for col in section.header:
        table.add_column(col, justify="left" if col in section.left else "right", overflow="fold")
    for row in section.rows:
        table.add_row(*row)
    return table


def render_summary(params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> list[Table]:
    """终端汇总用的 rich 表格（各小节及其附加表）。"""
    tables: list[Table] = []
    for section in report_sections(params, results, summary):
        tables.append(_rich_table(section))
        tables.extend(_rich_table(sub) for sub in section.subtables if sub.rows)
    return tables


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _portfolio_label(portfolio: pf.PortfolioParams) -> str:
    """组合关键参数：加权方式、缓冲带，以及启用时的信号平滑与空头保护（负费率 / 高波动 / 极值跳过）。"""
    text = f"{portfolio.weighting}，enter_k/exit_k = {portfolio.enter_k}/{portfolio.exit_k}"
    if portfolio.score_ema_alpha < 1.0:
        text += f"，信号 EMA α = {portfolio.score_ema_alpha:g}"
    if portfolio.short_min_funding is not None:
        text += f"，空头新开仓 funding_last 下限 = {portfolio.short_min_funding:g}"
    if portfolio.short_max_vol_rank is not None:
        text += f"，空头新开仓波动率百分位上限 = {portfolio.short_max_vol_rank:g}"
    if portfolio.short_rank_skip:
        text += f"，做空跳过预测分最低的前 {portfolio.short_rank_skip} 名"
    return text


def summary_markdown(params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> str:
    """与终端汇总同内容的 Markdown 报告。"""
    if summary.get("smoke"):
        data_line = "**合成面板（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{summary['data']['source']}`，{summary['data']['n_rows']:,} 行"
    target = (
        "资金费率后净收益 net_fwd_ret（judge.label.target_mode=net_funding）"
        if params.label.target_mode == "net_funding"
        else "标的收益 fwd_ret（judge.label.target_mode=price）"
    )
    parts = [
        f"# {params.run_name} — 样本外基线报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 调仓周期 {params.freq_hours}H，相位 {list(params.offsets)}；评估区间 {params.eval_start:%Y-%m-%d} ~ {params.eval_end:%Y-%m-%d}（UTC）",
        f"- 模型：{params.model.name} / {params.model.lgbm.objective}，{params.model.lgbm.n_estimators} 轮，"
        f"训练窗 {params.splitter.train_months} 月 + 隔离 {params.splitter.embargo_hours}h + 测试 {params.splitter.test_months} 月",
        f"- 训练目标：{target}；持有期 {params.label.hold_hours}h；组合：{_portfolio_label(params.portfolio)}",
    ]
    return markdown_report(parts, report_sections(params, results, summary))


def markdown_report(header: Sequence[str], sections: Sequence[Section]) -> str:
    """把标题行与各小节排成 Markdown：每个小节一个二级标题 + 表格，附加表以三级标题挂在所属小节下。"""
    parts = list(header)
    for section in sections:
        parts += ["", f"## {section.title}", ""]
        if section.note:
            parts += [section.note, ""]
        parts.append(_md_table(section.header, section.rows))
        for sub in section.subtables:
            if not sub.rows:
                continue
            parts += ["", f"### {sub.title}", ""]
            if sub.note:
                parts += [sub.note, ""]
            parts.append(_md_table(sub.header, sub.rows))
    parts.append("")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------------------
def make_console() -> Console:
    """终端汇总用的输出对象。

    输出被重定向（写日志文件）时按 220 列排版，避免宽表被逐列截断；终端编码不了的字符用 ``?`` 代替而不是抛异常
    （Windows 上 GBK 代码页的管道输出）。
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    console = Console()
    if not console.is_terminal:
        console.width = 220
    return console


def run_phase1(
    cfg: dict[str, Any],
    *,
    offsets: Sequence[int] | None = None,
    run_id: str | None = None,
    panel: pl.DataFrame | None = None,
    smoke: bool = False,
    save: bool = True,
    console: Console | None = None,
) -> dict[str, Any]:
    """跑完整流程并（默认）落盘，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/*.yaml`` 读出的配置。
        offsets: 覆盖配置里的调仓相位（如 ``[0, 4]``）。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        panel: 直接给入面板（测试用）；缺省从 ``data.panel_dir`` 读取。
        smoke: 冒烟模式——用合成面板跑通全流程，评估区间取面板的时间范围。
        save: 是否落盘。明细与汇总写入 ``outputs/<run_id>/``（不入库）；正式运行的汇总另写入
            ``reports/<run_id>/``（随代码入库），冒烟模式的汇总没有实际意义，只留在 ``outputs/``。
        console: rich 输出对象；缺省新建。
    """
    con = console or make_console()
    started = time.perf_counter()
    params = load_phase1_params(cfg, offsets=offsets, run_id=run_id)
    panel_passed = panel is not None
    if smoke:
        if panel is None:
            panel = make_synthetic_panel(n_symbols=SMOKE_SYMBOLS, n_hours=SMOKE_HOURS, seed=params.seed)
        params = replace(params, eval_start=panel["timestamp"].min(), eval_end=panel["timestamp"].max())
    elif panel is None:
        con.print("[1/4] 读取面板 ...")
        panel = read_panel(params.panel_dir, end=params.eval_end)
    params = fit_eval_window(panel, params)
    if params.eval_end < params.eval_start:
        raise RuntimeError("面板时间范围不足以覆盖评估区间（data.start ~ data.end）")
    if smoke:
        source = "synthetic"
    else:
        source = f"调用方传入的内存面板（{panel.height:,} 行）" if panel_passed else str(params.panel_dir)
    data_info = {
        "source": source,
        "n_rows": int(panel.height),
        "n_symbols": int(panel["symbol"].n_unique()),
        "start": panel["timestamp"].min(),
        "end": panel["timestamp"].max(),
    }
    con.print(
        f"[1/4] 面板就绪：{data_info['n_rows']:,} 行，{data_info['n_symbols']} 个合约，"
        f"{data_info['start']:%Y-%m-%d %H:%M} ~ {data_info['end']:%Y-%m-%d %H:%M} UTC"
        + ("（合成面板）" if smoke else "")
    )
    if smoke:
        con.print("[yellow]冒烟模式：合成数据只用于验证流程跑通，以下指标与验收判定没有实际意义。[/yellow]")
    con.print(f"[2/4] 计算逐合约历史与 {len(params.factor_names)} 个因子 ...")
    history, factors = prepare_panel(panel, params)
    results: list[OffsetResult] = []
    for i, offset in enumerate(params.offsets, start=1):
        con.print(f"[3/4] 调仓相位 offset={offset}（{i}/{len(params.offsets)}）")
        results.append(run_offset(history, factors, params, offset, console=con))
    summary = build_summary(params, results, data_info)
    con.print(f"[4/4] 汇总完成，总用时 {time.perf_counter() - started:.1f}s")
    for item in render_summary(params, results, summary):
        con.print(item)
    if save:
        out_dir = save_outputs(params, results, summary, cfg)
        report_dir = None if smoke else save_report(params, results, summary, cfg)
        con.print(f"全部产物已写入 {out_dir}（不入库）")
        if report_dir is not None:
            con.print(f"运行汇总已写入 {report_dir}（随代码入库）")
        # 两处都写完之后再记录路径，保证入库的 summary.json 与 outputs/ 里的逐字节相同
        summary["output_dir"] = str(out_dir)
        if report_dir is not None:
            summary["report_dir"] = str(report_dir)
    return summary

