"""端到端流程编排（实验层）。脚本入口见 ``scripts/run_phase1.py``。

流程：面板 → 18 因子 → 裁判层（币池 / 标签 / 切分）→ 滚动训练（Purged Walk-Forward）→ 样本外预测
→ Top-K 多空组合 → 回测账本（资金费率 + 漂移权重 + 四档成本压力测试）→ 指标与报告。

所有口径都来自锁定的裁判层（``src/judge/``）；本模块只负责把各步串起来并落盘报告，不做任何调参。
"""
from __future__ import annotations

import json
import math
import time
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
    "elapsed_sec": pl.Float64,
}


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
    output_dir: Path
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
    history: pl.DataFrame, factors: pl.DataFrame, params: Phase1Params, offset_hours: int
) -> pl.DataFrame:
    """某个调仓相位下的样本：调仓截面 ∩ 可交易币池，带执行收益、资金费率、标签与截面标准化后的因子。"""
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
    # 截面标准化只在 U_t 内部做（grid 已筛选到可交易样本）
    return cross_sectional_transform(grid, names, params.preprocess).sort(["timestamp", "symbol"])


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
            "elapsed_sec": None,
        }
        if row["n_train"] == 0 or row["n_test"] == 0:
            raise RuntimeError(f"第 {fold.index} 折没有可用的训练或测试样本（{fold.train_start} ~ {fold.test_end}）")
        model = make_model(params).fit(X[train_idx], y[train_idx], timestamps=stamps[train_idx])
        scores = model.predict(X[test_idx])
        test_frame = samples.filter(pl.Series(test_idx))
        part = test_frame.select("timestamp", "symbol", "fwd_ret", "funding_hold", "sigma_vol", "exec_ok", "label")
        part = part.with_columns(pl.Series("score", scores))
        oos_parts.append(part)
        ic = mt.rank_ic_table(part)["rank_ic"]
        row.update(
            best_iteration=model.best_iteration,
            n_trees=model.n_trees_used,
            test_rank_ic=float(ic.mean()) if ic.len() else None,
            elapsed_sec=time.perf_counter() - started,
        )
        fold_rows.append(row)
        importance_parts.append(pl.DataFrame(model.feature_importance()))
    oos = pl.concat(oos_parts).sort(["timestamp", "symbol"])
    importance = pl.concat(importance_parts).select(pl.col(n).mean().alias(n) for n in names)
    return WalkForwardResult(oos=oos, folds=pl.from_dicts(fold_rows, schema=FOLD_SCHEMA), feature_importance=importance)


def backtest_predictions(
    oos: pl.DataFrame, params: Phase1Params, offset_hours: int
) -> tuple[pf.PortfolioTargets, bt.BacktestResult]:
    """用样本外分数构建组合并走裁判层账本（时间轴包含没有任何样本的调仓时点）。"""
    if oos.height == 0:
        raise RuntimeError("没有样本外预测，无法回测")
    scores = oos.select("timestamp", "symbol", "score", "exec_ok", "sigma_vol").with_columns(
        pl.lit(True, dtype=pl.Boolean).alias("tradable")
    )
    targets = pf.build_target_weights(scores, params.portfolio)
    timeline = lb.rebalance_timeline(oos["timestamp"].min(), oos["timestamp"].max(), params.freq_hours, offset_hours)
    backtest = bt.run_backtest(
        targets.weights,
        oos.select("timestamp", "symbol", "fwd_ret", "funding_hold"),
        params.cost,
        freq_hours=params.freq_hours,
        timeline=timeline,
    )
    return targets, backtest


def evaluate(
    oos: pl.DataFrame, backtest: bt.BacktestResult, params: Phase1Params
) -> tuple[dict[str, Any], pl.DataFrame, pl.DataFrame]:
    """样本外指标与验收门槛的逐项判定。返回 ``(指标字典, 分层明细, 成本压力测试表)``。"""
    ppy = mt.periods_per_year(params.freq_hours)
    valid = oos.filter(pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite())
    ic = mt.ic_summary(mt.rank_ic_table(valid)["rank_ic"], ppy)
    quantiles = mt.quantile_returns(valid, n_groups=N_GROUPS)
    quantile_summary = mt.quantile_summary(quantiles, ppy)
    spread = mt.performance_metrics(mt.long_short_spread(quantiles), ppy)
    stress = mt.stress_table(backtest)
    base = stress.filter(pl.col("cost_one_way") == params.cost.fee_one_way).row(0, named=True)
    monotonic = mt.quantile_monotonic(quantile_summary)

    # 诚实扣费：标的收益、资金费率净收支、摩擦成本三项分别列示
    ledger = backtest.ledger
    gross = ledger["gross_ret"]
    funding = ledger["funding_ret"]
    price_only = mt.performance_metrics(gross, ppy)
    after_funding = mt.performance_metrics(gross - funding, ppy)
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
        "quantile_ann_return": quantile_summary["ann_ret"].to_list(),
        "quantile_mean_excess": quantile_summary["mean_excess"].to_list(),
        "quantile_excess_t_stat": quantile_summary["excess_t_stat"].to_list(),
        "quantile_monotonic": monotonic,
        "long_short_spread_ann_return": spread["ann_return"],
        "long_short_spread_sharpe": spread["sharpe"],
        "n_ledger_periods": int(ledger.height),
        "n_no_rebalance": int((~ledger["rebalanced"]).sum()),
        "avg_turnover": base["avg_turnover"],
        "daily_turnover": base["avg_turnover"] * 24.0 / params.freq_hours,
        "sum_gross_ret": float(gross.sum()),
        "sum_funding_ret": float(funding.sum()),
        "sum_cost_ret": float(-(params.cost.fee_one_way * ledger["turnover"]).sum()),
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
        "rank_ic_ge_0.025": bool(ic["mean_rank_ic"] >= RANK_IC_FLOOR),
        "quantile_monotonic": bool(monotonic),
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
    elapsed_sec: float


def run_offset(
    history: pl.DataFrame, factors: pl.DataFrame, params: Phase1Params, offset_hours: int, *, console: Console | None = None
) -> OffsetResult:
    """单个调仓相位的完整流程：样本 → 滚动训练 → 组合 → 账本 → 指标。"""
    con = console or Console(quiet=True)
    started = time.perf_counter()
    samples = build_samples(history, factors, params, offset_hours)
    con.print(
        f"  [offset={offset_hours}] 样本 {samples.height:,} 行，"
        f"可交易合约中位数 {samples.group_by('timestamp').len()['len'].median():.0f}，"
        f"样本区间 {samples['timestamp'].min():%Y-%m-%d} ~ {samples['timestamp'].max():%Y-%m-%d}"
    )
    wf = walk_forward(samples, params)
    con.print(f"  [offset={offset_hours}] {wf.folds.height} 折滚动训练完成，样本外预测 {wf.oos.height:,} 行")
    targets, backtest = backtest_predictions(wf.oos, params, offset_hours)
    metrics, quantiles, stress = evaluate(wf.oos, backtest, params)
    return OffsetResult(
        offset_hours=offset_hours,
        n_samples=int(samples.height),
        wf=wf,
        targets=targets,
        backtest=backtest,
        metrics=metrics,
        quantiles=quantiles,
        stress=stress,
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
        "oos_offsets_hours": [r.offset_hours for r in results],
        "trend_daily_return_correlation": correlation,
        "results": {f"offset_{r.offset_hours}": {"metrics": r.metrics, "n_samples": r.n_samples, "elapsed_sec": r.elapsed_sec} for r in results},
        "acceptance": acceptance,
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


def save_outputs(
    params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any], cfg: dict[str, Any]
) -> Path:
    """把配置快照、汇总与各相位的明细写入 ``<output_dir>/<run_id>/``，返回该目录。"""
    out_dir = params.output_dir / params.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "note": "config 为运行时读取的原始配置；resolved 为解析后的全部参数；offsets 为命令行覆盖后的调仓相位",
        "config": _yamlable(cfg),
        "resolved": _yamlable(asdict(params)),
        "acceptance": summary["acceptance"],
    }
    (out_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(params, results, summary), encoding="utf-8")
    for r in results:
        folder = out_dir / f"offset_{r.offset_hours}"
        folder.mkdir(exist_ok=True)
        r.wf.oos.write_parquet(folder / "oos_predictions.parquet")
        r.backtest.ledger.write_csv(folder / "ledger.csv")
        nav_frame(r.backtest).write_csv(folder / "nav.csv")
        r.targets.weights.write_csv(folder / "portfolio_weights.csv")
        r.targets.log.write_csv(folder / "portfolio_log.csv")
        r.wf.folds.write_csv(folder / "folds.csv")
        importance_table(r).write_csv(folder / "feature_importance.csv")
        r.quantiles.write_csv(folder / "quantile_returns.csv")
        mt.quantile_summary(r.quantiles, mt.periods_per_year(params.freq_hours)).write_csv(folder / "quantile_summary.csv")
        r.stress.write_csv(folder / "stress_test.csv")
    return out_dir


def _fmt(value: Any, digits: int = 4, *, pct: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value * 100:.{digits}f}%" if pct else f"{value:.{digits}f}"


def _pass(flag: bool) -> str:
    return "通过" if flag else "未通过"


def _headline_table(results: Sequence[OffsetResult], fee: float) -> Table:
    table = Table(title=f"样本外表现（单边成本 {fee:.2%} + 真实资金费率）", box=None, title_style="bold")
    for col in ("offset", "样本外区间", "截面数", "RankIC", "IC t", "IC>0", "分层单调", "年化收益", "年化波动", "夏普", "最大回撤", "日均换手"):
        table.add_column(col, justify="right" if col not in ("offset", "样本外区间", "分层单调") else "left")
    for r in results:
        m = r.metrics
        table.add_row(
            str(r.offset_hours),
            f"{m['oos_start']:%Y-%m-%d} ~ {m['oos_end']:%Y-%m-%d}",
            f"{m['n_cross_sections']:,}",
            _fmt(m["mean_rank_ic"]),
            _fmt(m["ic_t_stat"], 2),
            _fmt(m["ic_positive_rate"], 1, pct=True),
            "是" if m["quantile_monotonic"] else "否",
            _fmt(m["ann_return"], 2, pct=True),
            _fmt(m["ann_vol"], 1, pct=True),
            _fmt(m["sharpe"], 2),
            _fmt(m["max_drawdown"], 2, pct=True),
            _fmt(m["daily_turnover"], 2, pct=True),
        )
    return table


def _cost_table(results: Sequence[OffsetResult]) -> Table:
    """标的收益 → 扣资金费率 → 再扣摩擦成本 的逐项年化（基准成本档）。"""
    table = Table(title="收益拆解（年化，基准成本档）", box=None, title_style="bold")
    for col in ("offset", "标的收益（不含费）", "夏普", "扣资金费率后", "夏普", "再扣摩擦成本后", "夏普", "累计资金费率净收支", "累计摩擦成本"):
        table.add_column(col, justify="left" if col == "offset" else "right")
    for r in results:
        m = r.metrics
        table.add_row(
            str(r.offset_hours),
            _fmt(m["price_only"]["ann_return"], 2, pct=True),
            _fmt(m["price_only"]["sharpe"], 2),
            _fmt(m["after_funding"]["ann_return"], 2, pct=True),
            _fmt(m["after_funding"]["sharpe"], 2),
            _fmt(m["ann_return"], 2, pct=True),
            _fmt(m["sharpe"], 2),
            _fmt(m["sum_funding_ret"], 2, pct=True),
            _fmt(m["sum_cost_ret"], 2, pct=True),
        )
    return table


def _quantile_table(results: Sequence[OffsetResult]) -> Table:
    table = Table(title=f"{N_GROUPS} 组分层年化收益（按分数升序，第 {N_GROUPS} 组分数最高）", box=None, title_style="bold")
    table.add_column("offset")
    for i in range(1, N_GROUPS + 1):
        table.add_column(f"G{i}", justify="right")
    table.add_column("多空价差（高-低）", justify="right")
    for r in results:
        values = r.metrics["quantile_ann_return"]
        table.add_row(str(r.offset_hours), *[_fmt(v, 1, pct=True) for v in values], _fmt(r.metrics["long_short_spread_ann_return"], 1, pct=True))
    return table


def _stress_table(results: Sequence[OffsetResult]) -> Table:
    table = Table(title="成本压力测试（夏普 / 最大回撤）", box=None, title_style="bold")
    table.add_column("offset")
    levels = sorted({float(c) for r in results for c in r.stress["cost_one_way"].to_list()})
    for c in levels:
        table.add_column(f"{c:.2%}", justify="right")
    for r in results:
        cells = []
        for c in levels:
            row = r.stress.filter(pl.col("cost_one_way") == c).row(0, named=True)
            cells.append(f"{_fmt(row['sharpe'], 2)} / {_fmt(row['max_drawdown'], 1, pct=True)}")
        table.add_row(str(r.offset_hours), *cells)
    return table


def _acceptance_table(summary: dict[str, Any]) -> Table:
    labels = {
        "rank_ic_ge_0.025_all_offsets": "全历史滚动样本外平均 RankIC ≥ 0.025（各相位）",
        "quantile_monotonic_all_offsets": "五组分层收益单调递增（各相位）",
        "sharpe_ge_1.5_all_offsets": "扣除 0.08% 成本与资金费率后夏普 ≥ 1.5（各相位）",
        "max_drawdown_within_20pct_all_offsets": "最大回撤 ≤ 20%（各相位）",
        "positive_sharpe_all_offsets": "offset=0 与 offset=4 均为正夏普",
        "trend_consistent": "两个相位趋势一致（日收益相关系数 > 0）",
    }
    table = Table(title="阶段一验收门槛（docs/PHASE1_SPEC.md 5.2）", box=None, title_style="bold")
    table.add_column("门槛")
    table.add_column("结果", justify="right")
    for key, label in labels.items():
        value = summary["acceptance"][key]
        note = _pass(bool(value))
        if key == "trend_consistent":
            corr = summary["trend_daily_return_correlation"]
            note = f"{_pass(bool(value))}（日收益相关系数 {_fmt(corr, 3)}）"
        table.add_row(label, note)
    table.add_row("总体（未含防泄露单测，见 pytest）", _pass(bool(summary["acceptance"]["passed"])))
    return table


def render_summary(params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> list[Table]:
    fee = params.cost.fee_one_way
    return [
        _headline_table(results, fee),
        _cost_table(results),
        _quantile_table(results),
        _stress_table(results),
        _acceptance_table(summary),
    ]


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def summary_markdown(params: Phase1Params, results: Sequence[OffsetResult], summary: dict[str, Any]) -> str:
    """与终端汇总同内容的 Markdown 报告。"""
    fee = params.cost.fee_one_way
    head = [
        (
            str(r.offset_hours), f"{r.metrics['oos_start']:%Y-%m-%d} ~ {r.metrics['oos_end']:%Y-%m-%d}",
            f"{r.metrics['n_cross_sections']:,}", _fmt(r.metrics["mean_rank_ic"]), _fmt(r.metrics["icir_annualized"], 2),
            _fmt(r.metrics["ic_t_stat"], 2), "是" if r.metrics["quantile_monotonic"] else "否",
            _fmt(r.metrics["ann_return"], 2, pct=True), _fmt(r.metrics["ann_vol"], 1, pct=True),
            _fmt(r.metrics["sharpe"], 2), _fmt(r.metrics["max_drawdown"], 2, pct=True),
            _fmt(r.metrics["daily_turnover"], 2, pct=True),
        )
        for r in results
    ]
    cost = [
        (
            str(r.offset_hours), _fmt(r.metrics["price_only"]["ann_return"], 2, pct=True), _fmt(r.metrics["price_only"]["sharpe"], 2),
            _fmt(r.metrics["after_funding"]["ann_return"], 2, pct=True), _fmt(r.metrics["after_funding"]["sharpe"], 2),
            _fmt(r.metrics["ann_return"], 2, pct=True), _fmt(r.metrics["sharpe"], 2),
            _fmt(r.metrics["sum_funding_ret"], 2, pct=True), _fmt(r.metrics["sum_cost_ret"], 2, pct=True),
        )
        for r in results
    ]
    quant = [
        (str(r.offset_hours), *[_fmt(v, 1, pct=True) for v in r.metrics["quantile_ann_return"]],
         _fmt(r.metrics["long_short_spread_ann_return"], 1, pct=True))
        for r in results
    ]
    levels = sorted({float(c) for r in results for c in r.stress["cost_one_way"].to_list()})
    stress_rows = []
    for r in results:
        cells = []
        for c in levels:
            row = r.stress.filter(pl.col("cost_one_way") == c).row(0, named=True)
            cells.append(f"{_fmt(row['sharpe'], 2)} / {_fmt(row['max_drawdown'], 1, pct=True)}")
        stress_rows.append((str(r.offset_hours), *cells))
    flags = {
        "rank_ic_ge_0.025_all_offsets": "平均 RankIC ≥ 0.025（各相位）",
        "quantile_monotonic_all_offsets": "五组分层收益单调递增（各相位）",
        "sharpe_ge_1.5_all_offsets": "夏普 ≥ 1.5（各相位）",
        "max_drawdown_within_20pct_all_offsets": "最大回撤 ≤ 20%（各相位）",
        "positive_sharpe_all_offsets": "两个相位均为正夏普",
        "trend_consistent": "两个相位趋势一致（日收益相关系数 > 0）",
    }
    accept = [
        (label, _pass(bool(summary["acceptance"][key])),
         _fmt(summary["trend_daily_return_correlation"], 3) if key == "trend_consistent" else "")
        for key, label in flags.items()
    ]
    accept.append(("总体（未含防泄露单测，见 pytest）", _pass(bool(summary["acceptance"]["passed"])), ""))
    if summary.get("smoke"):
        data_line = "**合成面板（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{summary['data']['source']}`，{summary['data']['n_rows']:,} 行"
    parts = [
        f"# {params.run_name} — 样本外基线报告",
        "",
        f"- run_id：`{params.run_id}`",
        f"- 数据：{data_line}",
        f"- 调仓周期 {params.freq_hours}H，相位 {list(params.offsets)}；评估区间 {params.eval_start:%Y-%m-%d} ~ {params.eval_end:%Y-%m-%d}（UTC）",
        f"- 模型：{params.model.name} / {params.model.lgbm.objective}，{params.model.lgbm.n_estimators} 轮，"
        f"训练窗 {params.splitter.train_months} 月 + 隔离 {params.splitter.embargo_hours}h + 测试 {params.splitter.test_months} 月",
        "",
        f"## 样本外表现（单边成本 {fee:.2%} + 真实资金费率）",
        "",
        _md_table(
            ("offset", "样本外区间", "截面数", "RankIC", "ICIR(年化)", "IC t", "分层单调", "年化收益", "年化波动", "夏普", "最大回撤", "日均换手"),
            head,
        ),
        "",
        "## 收益拆解（年化；累计列为逐期简单加总）",
        "",
        _md_table(
            ("offset", "标的收益", "夏普", "扣资金费率后", "夏普", "再扣摩擦成本后", "夏普", "累计资金费率净收支", "累计摩擦成本"),
            cost,
        ),
        "",
        f"## {N_GROUPS} 组分层年化收益（第 {N_GROUPS} 组分数最高）",
        "",
        _md_table(("offset", *[f"G{i}" for i in range(1, N_GROUPS + 1)], "多空价差（高-低）"), quant),
        "",
        "## 成本压力测试（夏普 / 最大回撤）",
        "",
        _md_table(("offset", *[f"{c:.2%}" for c in levels]), stress_rows),
        "",
        "## 阶段一验收门槛（docs/PHASE1_SPEC.md 5.2）",
        "",
        _md_table(("门槛", "结果", "备注"), accept),
        "",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------------------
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
    """跑完整流程并（默认）落盘报告，返回汇总字典（见 :func:`build_summary`）。

    Args:
        cfg: ``configs/*.yaml`` 读出的配置。
        offsets: 覆盖配置里的调仓相位（如 ``[0, 4]``）。
        run_id: 输出子目录名；缺省为 ``<run_name>_<UTC 时间>``。
        panel: 直接给入面板（测试用）；缺省从 ``data.panel_dir`` 读取。
        smoke: 冒烟模式——用合成面板跑通全流程，评估区间取面板的时间范围。
        save: 是否写入 ``outputs/<run_id>/``。
        console: rich 输出对象；缺省新建。
    """
    con = console or Console()
    started = time.perf_counter()
    params = load_phase1_params(cfg, offsets=offsets, run_id=run_id)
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
    data_info = {
        "source": "synthetic" if smoke else str(params.panel_dir),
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
        con.print(f"报告已写入 {out_dir}")
        summary["output_dir"] = str(out_dir)
    return summary
