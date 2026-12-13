"""【独立 AI 线 · 端到端流水线】样本盘点与单场模型实验（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 2 ~ 4 节）。

脚本入口见 ``scripts/run_phase9_sample_inventory.py`` 与 ``scripts/run_phase9_indep_ai.py``。本模块只做工程编排：
全部常数来自 ``configs/indep_ai/*.yaml``（规格书锁定的值），不提供任何调参入口。

一场实验的流程
--------------
1. 只读本地 ``data/panel/``，铺成稠密数组；每月初按严格因果口径刷新成熟 Top-20 币池；
2. 在 4H 决策时钟上构造全部候选样本：168h 输入窗口的 6 通道序列与 28 维表格特征、24H 含资金费标签、入窗资格；
3. 12 折严格 Purged 滚动切分；对 3 个固定种子 ``[42, 1024, 2026]`` 各训练 12 折并拼接样本外预测
   （TCN 每折只在拟合段上估计序列标准化统计量）；
4. 每个种子用同一套成本感知滞后死区交易映射做 5 档成本的完整独立重放，另在基准档上做 6 相位日频敏感性重放；
5. 汇总：主表第 2 列报中位种子、第 3 列报 3 种子中位数与 ``[min, max]`` 区间，逐折 ``best_epoch``、集中度与冲击日诊断。

产物分两处
----------
* ``outputs/<run_id>/``（不入库）：各折样本外预测、基准档账本与成交明细、TCN 权重 ``*.pt``；
* ``reports/indep_ai/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。
  样本盘点落在 ``reports/indep_ai/phase9_sample_inventory/``。

冒烟（``--smoke-test``）用合成面板跑通同一条流程（日历缩短、TCN 只训 2 轮），只写 ``outputs/``，不写 ``reports/``。

阶段十 Round 1.5（docs/PHASE10_AI_R15_SPEC.md）
----------------------------------------------
* 5 个默认关闭的开关（``window.label_mode`` 与 ``trading`` 的 4 个映射开关）全部来自配置；开关全关时与阶段九逐位一致；
* ``--reuse-preds <dir>``：只当 ``data / universe / folds / window（含 label_mode）/ model / seeds`` 六段配置与源目录
  ``config_snapshot.yaml`` 逐键一致、且全部种子的预测文件完整（行数、决策时点、合约、折号、真实标签都与当前样本表逐一相同，
  预测与波动全部有限）时才复用样本外预测、跳过训练；任何一项不符立即报错拒绝。复用的运行在 ``summary.json`` 里登记
  ``reused_predictions_from``，逐折训练诊断照抄源运行的入库汇总（那正是产出这份预测的训练）。
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from rich.console import Console

from ..config import REPO_ROOT, UTC, parse_utc, resolve_path
from ..data.panel_builder import read_panel
from ..data.synthetic import make_synthetic_panel
from ..judge import metrics as mt
from . import backtester as bt
from . import models_tree as tr
from . import report as rp
from .dataset import (
    LABEL_ABSOLUTE, N_FEATURES, SPLIT_TEST, SampleTable, WindowParams, FoldParams, build_folds, build_samples, fold_row,
    sample_inventory, split_codes, split_indices, seq_statistics, standardize_seq,
)
from .models_tcn import TCN, TcnParams, param_count, peak_rss_mb, save_tcn, train_tcn_fold
from .universe import DENSE_COLUMNS, HOUR, DensePanel, UniverseParams, UniverseResult, build_dense, monthly_pools

INVENTORY_RUN_ID = "phase9_sample_inventory"
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
MODEL_LABELS: dict[str, str] = {tr.RIDGE: "B1 岭回归", tr.LGBM: "B2 LightGBM", tr.CATBOOST: "B3 CatBoost", TCN: "因果 TCN"}
EPOCH_LABELS: dict[str, str] = {tr.RIDGE: "迭代", tr.LGBM: "提升轮", tr.CATBOOST: "提升轮", TCN: "训练轮"}
MODEL_KINDS: tuple[str, ...] = (tr.RIDGE, tr.LGBM, tr.CATBOOST, TCN)
SEEDS: tuple[int, ...] = (42, 1024, 2026)
SMOKE_START = datetime(2024, 1, 1, tzinfo=UTC)  # 冒烟日历：合成面板 2024-01-01 起，拟合 2024-07-01 起，样本外 2024-07-20 ~ 2024-09-19
SMOKE_FIT_START = datetime(2024, 7, 1, tzinfo=UTC)
SMOKE_OOS_START = datetime(2024, 7, 20, tzinfo=UTC)
SMOKE_OOS_END = datetime(2024, 9, 19, 23, tzinfo=UTC)
SMOKE_PANEL: dict[str, Any] = {"n_symbols": 30, "n_hours": 24 * 263, "start": SMOKE_START, "seed": 7}
TCN_PARAM_KEYS: tuple[str, ...] = (
    "channels", "batch_size", "eval_batch_size", "max_epochs", "patience", "lr", "weight_decay", "grad_clip", "t_max", "eta_min",
    "dropout", "huber_delta", "device",
)
STAGE_P10 = "阶段十独立 AI 线 Round 1.5"  # 任一阶段十开关开启的运行：summary["stage"]，报告抬头的标题取自它
PHASE10_WINDOW_KEYS: tuple[str, ...] = ("label_mode",)  # 阶段十新增的 window 键（默认值 = 阶段九原口径）
REUSE_SECTIONS: tuple[str, ...] = ("data", "universe", "folds", "window", "model", "seeds")  # --reuse-preds 逐键核对的六段配置
PREDICTION_COLUMNS: tuple[str, ...] = ("timestamp", "symbol", "fold", "y_true", "y_hat", "sigma_day")


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
def _section(cfg: dict[str, Any], name: str, allowed: set[str] | None = None) -> dict[str, Any]:
    node = cfg.get(name)
    if not isinstance(node, dict):
        raise ValueError(f"配置缺少 `{name}` 段")
    if allowed is not None and (extra := set(node) - allowed):
        raise ValueError(f"`{name}` 段有未约定的键: {sorted(extra)}")
    return node


@dataclass(frozen=True)
class CostParams:
    """永续单边四档（含基准）与小资金 Maker 专项档（常规调仓 / 缺线强平）。"""

    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker_one_way: float = 0.0003
    maker_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if min(self.fee_one_way, *self.stress_levels, self.maker_one_way, self.maker_taker_one_way) < 0:
            raise ValueError("费率必须 >= 0")
        if self.fee_one_way not in self.stress_levels:
            raise ValueError("基准 fee_one_way 必须是 stress_levels 之一")

    @property
    def base_tag(self) -> str:
        return f"{self.fee_one_way:.4%}"

    @property
    def levels(self) -> dict[str, bt.CostSpec]:
        return bt.cost_levels(self.fee_one_way, self.stress_levels, self.maker_one_way, self.maker_taker_one_way)

    @property
    def order(self) -> list[str]:
        return [f"{cost:.4%}" for cost in sorted(self.stress_levels)] + [bt.MAKER]


@dataclass(frozen=True)
class AiParams:
    run_name: str
    run_id: str
    seeds: tuple[int, ...]
    output_dir: Path
    reports_dir: Path
    panel_dir: Path
    data_start: datetime
    data_end: datetime
    btc_symbol: str
    universe: UniverseParams
    window: WindowParams
    folds: FoldParams
    model_kind: str
    model_params: Any
    rules: bt.TradingRules
    cost: CostParams
    shock_top_quantile: float

    @property
    def n_days(self) -> int:
        return int((self.folds.oos_end.date() - self.folds.oos_start.date()).days) + 1

    @property
    def model_label(self) -> str:
        return MODEL_LABELS[self.model_kind]

    @property
    def phase10(self) -> bool:
        """任一阶段十开关开启（残差标签或 4 个交易映射开关之一）；全关时这场运行与阶段九同口径。"""
        return self.rules.phase10 or self.window.label_mode != LABEL_ABSOLUTE

    def config_line(self) -> str:
        """报告抬头里的模型与交易规则一行（阶段十开关全关时与阶段九逐字符相同）。"""
        rules = self.rules
        switches = []
        if rules.signal_mode != bt.RAW:
            switches.append("预测单时点去均值（cs_demean）")
        if rules.weight_state_mode != bt.TARGET:
            switches.append("状态机读盯市权重（mtm）")
        if rules.net_exposure_cap is not None:
            switches.append(f"净敞口上限 {rules.net_exposure_cap:.2f}")
        if rules.portfolio_vol_target_ann is not None:
            switches.append(
                f"组合波动目标 {rules.portfolio_vol_target_ann:.0%}（最近 {rules.portfolio_vol_lookback_days} 个已闭合日收益、"
                f"至少 {rules.portfolio_vol_min_days} 天，缩放系数截断 [{rules.portfolio_vol_scale_min:g}, {rules.portfolio_vol_scale_max:.2f}]）"
            )
        label = f"标签 {self.window.label_mode}（单时间戳横截面去均值）；" if self.window.label_mode != LABEL_ABSOLUTE else ""
        mapping = f"交易映射：{rules.decision_hours}H 决策，" + ("、".join(switches) + "，" if switches else "")
        return (
            f"{self.model_label}（{self.model_detail()}）；种子 {list(self.seeds)}；{label}{mapping}"
            f"开仓/反手门槛 ±{rules.entry_thresh:.4%}、维持门槛 ±{rules.exit_thresh:.4%}、"
            f"防抖死区 {rules.rebalance_deadband:.2f}，单币波动率定仓（目标波动 {rules.target_vol_ann:.0%}、N_eff {rules.n_eff:g}、"
            f"单币上限 {rules.max_single_weight:.2f}），账户总杠杆上限 {rules.max_gross_leverage:.2f}，缺线 {rules.stale_hours}h 强平"
        )

    def model_detail(self) -> str:
        name = self.model_kind
        if name == TCN:
            p: TcnParams = self.model_params
            return f"C={p.channels}，{param_count(p.channels):,} 个可训练参数，AdamW lr={p.lr:g} / wd={p.weight_decay:g}，batch={p.batch_size}，≤{p.max_epochs} 轮，早停耐心 {p.patience}"
        if name == tr.RIDGE:
            return f"alpha={self.model_params.alpha:g}，折内中位数填补 + 标准化 + 截断 ±{self.window.table_clip:g}"
        if name == tr.LGBM:
            p: tr.LgbmParams = self.model_params
            return f"Huber(alpha={p.alpha:g})，lr={p.learning_rate:g}，leaves={p.num_leaves}，depth={p.max_depth}，≤{p.n_estimators} 轮，早停 {p.early_stopping_rounds}"
        p: tr.CatBoostParams = self.model_params
        return f"{p.loss_function}，lr={p.learning_rate:g}，depth={p.depth}，l2={p.l2_leaf_reg:g}，≤{p.iterations} 轮，早停 {p.early_stopping_rounds}"

def _datetime(value: Any, name: str) -> datetime:
    parsed = parse_utc(value)
    if parsed is None:
        raise ValueError(f"{name} 必须是日期或日期时间")
    return parsed


def _model_params(model: dict[str, Any]) -> tuple[str, Any]:
    kind = str(model.get("kind"))
    if kind not in MODEL_KINDS:
        raise ValueError(f"model.kind 只能是 {MODEL_KINDS} 之一，得到 {kind!r}")
    spec: dict[str, Any] = {
        tr.RIDGE: (tr.RidgeParams, {"alpha"}), tr.LGBM: (tr.LgbmParams, set(tr.LgbmParams.__dataclass_fields__)),
        tr.CATBOOST: (tr.CatBoostParams, set(tr.CatBoostParams.__dataclass_fields__)), TCN: (TcnParams, set(TCN_PARAM_KEYS)),
    }[kind]
    values = _section(model, "params", spec[1])
    return kind, spec[0](**values)


def load_params(cfg: dict[str, Any], *, run_id: str | None = None) -> AiParams:
    """把一份 AI 实验配置解析成 :class:`AiParams`（未约定的键直接报错）。"""
    run = _section(cfg, "run", {"name", "seeds", "output_dir", "reports_dir"})
    data = _section(cfg, "data", {"panel_dir", "start", "end", "btc_symbol"})
    universe = _section(cfg, "universe", set(UniverseParams.__dataclass_fields__))
    folds = _section(cfg, "folds", set(FoldParams.__dataclass_fields__))
    window = _section(cfg, "window", set(WindowParams.__dataclass_fields__))
    model = _section(cfg, "model", {"kind", "params"})
    trading = _section(cfg, "trading", set(bt.TradingRules.__dataclass_fields__))
    cost = _section(cfg, "cost", {"fee_one_way", "stress_levels", "maker"})
    diagnostics = _section(cfg, "diagnostics", {"shock_top_quantile"})
    kind, model_params = _model_params(model)
    seeds = tuple(int(seed) for seed in run.get("seeds", SEEDS))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("run.seeds 必须是一组互不相同的整数")
    maker = _section(cost, "maker", {"one_way", "taker_one_way"})
    name = str(run["name"])
    bases = universe.get("stablecoin_bases")
    quantile = float(diagnostics.get("shock_top_quantile", 0.05))
    if not 0.0 < quantile < 0.5:
        raise ValueError("diagnostics.shock_top_quantile 必须在 (0, 0.5) 内")
    return AiParams(
        run_name=name, run_id=run_id or name, seeds=seeds, output_dir=resolve_path(run["output_dir"]),
        reports_dir=resolve_path(run["reports_dir"]), panel_dir=resolve_path(data["panel_dir"]),
        data_start=_datetime(data["start"], "data.start"), data_end=_datetime(data["end"], "data.end"),
        btc_symbol=str(data.get("btc_symbol", "BTC/USDT:USDT")),
        universe=UniverseParams(
            min_list_bars=int(universe["min_list_bars"]), adv_window_bars=int(universe["adv_window_bars"]),
            min_adv_usd=float(universe["min_adv_usd"]), top_n=int(universe["top_n"]),
            missing_window_bars=int(universe["missing_window_bars"]), max_missing_ratio=float(universe["max_missing_ratio"]),
            stablecoin_bases=frozenset(str(base) for base in bases) if bases is not None else UniverseParams().stablecoin_bases,
        ),
        window=WindowParams(**window),
        folds=FoldParams(
            fit_start=_datetime(folds["fit_start"], "folds.fit_start"), oos_start=_datetime(folds["oos_start"], "folds.oos_start"),
            oos_end=_datetime(folds["oos_end"], "folds.oos_end"), test_months=int(folds["test_months"]), n_folds=int(folds["n_folds"]),
            val_days=int(folds["val_days"]), purge_hours=int(folds["purge_hours"]),
        ),
        model_kind=kind, model_params=model_params, rules=bt.TradingRules(**trading),
        cost=CostParams(
            fee_one_way=float(cost["fee_one_way"]), stress_levels=tuple(float(c) for c in cost["stress_levels"]),
            maker_one_way=float(maker["one_way"]), maker_taker_one_way=float(maker["taker_one_way"]),
        ),
        shock_top_quantile=quantile,
    )


def smoke_params(params: AiParams) -> AiParams:
    """冒烟用的参数：合成面板的短日历（2 折 × 1 个月），TCN 只训 2 轮；其余常数与正式配置相同。"""
    model_params = params.model_params
    if params.model_kind == TCN:
        model_params = dataclasses.replace(model_params, max_epochs=2, patience=1)
    return dataclasses.replace(
        params, data_start=SMOKE_START, data_end=SMOKE_OOS_END, run_id=f"smoke_{params.model_kind}",
        folds=FoldParams(
            fit_start=SMOKE_FIT_START, oos_start=SMOKE_OOS_START, oos_end=SMOKE_OOS_END, test_months=1, n_folds=2, val_days=10,
            purge_hours=params.folds.purge_hours,
        ),
        model_params=model_params,
    )


# --------------------------------------------------------------------------------------
# 数据世界
# --------------------------------------------------------------------------------------
@dataclass
class World:
    dense: DensePanel
    universe: UniverseResult
    table: SampleTable
    folds: list[Any]
    codes: np.ndarray
    btc_ret: dict[date, float]
    info: dict[str, Any]

    @property
    def oos_start(self) -> datetime:
        return self.folds[0].test_start

    @property
    def oos_end(self) -> datetime:
        return self.folds[-1].test_end


def build_world(params: AiParams, *, smoke: bool) -> World:
    """读面板 → 稠密数组 → 月度币池 → 候选样本 → 折切分（只读本地 ``data/panel/``，零新下载）。"""
    started = time.perf_counter()
    if smoke:
        panel, source = make_synthetic_panel(**SMOKE_PANEL), "synthetic"
    else:
        panel = read_panel(params.panel_dir, start=params.data_start, end=params.data_end, columns=list(DENSE_COLUMNS))
        source = str(params.panel_dir)
    dense = build_dense(panel, params.data_start, params.data_end)
    n_rows = panel.height
    del panel
    universe = monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe)
    table = build_samples(dense, universe.pools, params.folds.fit_start, params.folds.oos_end, params.window)
    folds = build_folds(params.folds)
    codes = split_codes(table, folds)
    btc_ret = bt.btc_daily_returns(dense, params.btc_symbol, folds[0].test_start, folds[-1].test_end)
    info = {
        "source": source, "n_rows": int(n_rows), "n_symbols": int(dense.n_symbols), "n_hours": int(dense.n_hours),
        "build_seconds": time.perf_counter() - started,
    }
    return World(dense=dense, universe=universe, table=table, folds=folds, codes=codes, btc_ret=btc_ret, info=info)


def window_info(params: AiParams, world: World) -> dict[str, Any]:
    return {
        "panel_start": params.data_start.isoformat(), "panel_end": params.data_end.isoformat(),
        "oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_days": params.n_days,
        "n_months": len(world.folds) * params.folds.test_months, "n_folds": len(world.folds), "fit_start": params.folds.fit_start.isoformat(),
        "n_test_windows": int((world.codes == SPLIT_TEST).any(axis=1).sum()),
    }

# --------------------------------------------------------------------------------------
# 样本盘点
# --------------------------------------------------------------------------------------
def run_sample_inventory(
    cfg: dict[str, Any], *, smoke: bool = False, save: bool = True, console: Console | None = None, write_report: bool = True,
) -> dict[str, Any]:
    """先出 12 折样本盘点：正式运行落盘到 ``reports/indep_ai/phase9_sample_inventory/``，冒烟只写 ``outputs/``。"""
    params = smoke_params(load_params(cfg)) if smoke else load_params(cfg)
    con = console or rp.make_console()
    con.print("[1/2] 读取面板、刷新月度币池并构造全部候选样本 ...")
    world = build_world(params, smoke=smoke)
    con.print(f"      {world.info['n_rows']:,} 行 / {world.info['n_symbols']} 个合约，{world.table.n:,} 个候选样本（{world.info['build_seconds']:.1f} 秒）")
    inventory = sample_inventory(world.table, world.universe, world.folds, params.window, params.universe.top_n)
    summary = {
        "run_id": INVENTORY_RUN_ID, "smoke": smoke, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {key: world.info[key] for key in ("source", "n_rows", "n_symbols")}, "window": window_info(params, world),
        "top_n": params.universe.top_n, "folds": [dict(fold_row(fold), fold_id=fold.index) for fold in world.folds],
    }
    for table in rp.rich_tables(rp.inventory_sections(inventory, folds=world.folds, top_n=params.universe.top_n)):
        con.print(table)
    if save:
        markdown = rp.inventory_markdown(inventory, summary=summary, folds=world.folds, top_n=params.universe.top_n)
        payload = json.dumps(rp.jsonable({"summary": summary, "inventory": inventory}), ensure_ascii=False, indent=2)
        out_dir = params.output_dir / (f"smoke_{INVENTORY_RUN_ID}" if smoke else INVENTORY_RUN_ID)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sample_inventory.json").write_text(payload, encoding="utf-8")
        if not smoke:
            (out_dir / "sample_inventory.md").write_text(markdown, encoding="utf-8")
            if write_report:
                report_dir = params.reports_dir / INVENTORY_RUN_ID
                report_dir.mkdir(parents=True, exist_ok=True)
                (report_dir / "sample_inventory.md").write_text(markdown, encoding="utf-8")
                (report_dir / "sample_inventory.json").write_text(payload, encoding="utf-8")
                (report_dir / "config_snapshot.yaml").write_text(snapshot(cfg, params), encoding="utf-8")
                con.print(f"      样本盘点已写入 {report_dir}（随代码入库）")
    return {"summary": summary, "inventory": inventory}


# --------------------------------------------------------------------------------------
# 逐折训练与样本外预测
# --------------------------------------------------------------------------------------
def fit_fold(world: World, params: AiParams, fold: int, seed: int):
    """训练第 ``fold`` 折：返回 ``(测试行下标, 测试段预测, 训练诊断, 模型)``。"""
    table = world.table
    fit, val, test = split_indices(table, world.codes, fold)
    clip, spec, target = params.window.label_clip, params.model_params, table.y_fit  # 训练目标：绝对标签或单时点残差标签
    if params.model_kind == TCN:  # 序列标准化统计量只在本折拟合段上估计
        mu, sigma = seq_statistics(table.seq, fit)
        result = train_tcn_fold(standardize_seq(table.seq, mu, sigma, params.window), target, fit, val, test, table.hour_idx, spec, seed, label_clip=clip)
    elif params.model_kind == tr.RIDGE:
        result = tr.fit_predict_ridge(table.tab, target, fit, val, test, spec, seed, label_clip=clip, table_clip=params.window.table_clip)
    elif params.model_kind == tr.LGBM:
        result = tr.fit_predict_lgbm(table.tab, target, fit, val, test, spec, seed, label_clip=clip)
    else:
        result = tr.fit_predict_catboost(table.tab, target, fit, val, test, spec, seed, label_clip=clip)
    info = result.info
    row = {
        "fold": fold, "n_fit": int(fit.size), "n_val": int(val.size), "n_test": int(test.size), "best_epoch": info["best_epoch"],
        "n_epochs": info["n_epochs"], "val_loss": info.get("val_loss", info.get("best_val_loss")),
        "seconds": info.get("seconds", info.get("train_seconds")), "peak_gpu_mb": info.get("peak_gpu_mb"),
        "peak_rss_mb": info.get("peak_rss_mb") or peak_rss_mb(),
        **{key: info.get(key) for key in ("device", "torch_version", "cuda_version", "device_name")},
    }
    return test, result.pred_test, row, result.model


def _diagnostics(table: SampleTable, rows: np.ndarray, pred: np.ndarray, fold_ids: np.ndarray) -> dict[str, Any]:
    """样本外预测诊断：全局与逐折的 RankIC / ICIR / RMSE（未截断标签，锁定裁判层的 IC 定义）。

    ``cs_residual`` 模式（``table.y_residual`` 不为 None）另报对残差标签的 ``rank_ic_residual`` 与 ``rmse_residual``：
    残差只在一个时间戳内减去同一个常数，按单时间戳排序与对绝对收益的 RankIC 逐位相等；``rank_ic`` / ``rmse`` 仍是对绝对收益的。
    """
    residual = table.y_residual is not None
    columns = {"timestamp": table.hour_idx[rows], "score": pred, "fwd_ret": table.y[rows], "fold": fold_ids}
    if residual:
        columns["res_ret"] = table.y_residual[rows]
    frame = pl.DataFrame(columns).filter(
        pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite() & pl.col("score").is_not_null() & pl.col("score").is_finite()
    )

    def block(part: pl.DataFrame, target: str = "fwd_ret") -> dict[str, Any]:
        ic = mt.rank_ic_table(part, target_col=target)
        error = part["score"] - part[target]
        return {
            "n": int(part.height), "n_sections": int(ic.height), "rank_ic": mt.ic_summary(ic["rank_ic"], 365.0),
            "rmse": float(np.sqrt((error**2).mean())) if part.height else None,
        }

    folds = []
    for (k,), part in frame.group_by("fold", maintain_order=True):
        item = block(part)
        row = {"fold": int(k), "n": item["n"], "n_sections": item["n_sections"], "rank_ic": item["rank_ic"]["mean_rank_ic"], "rmse": item["rmse"]}
        if residual:
            extra = block(part, "res_ret")
            row.update(rank_ic_residual=extra["rank_ic"]["mean_rank_ic"], rmse_residual=extra["rmse"])
        folds.append(row)
    out = {"global": block(frame), "folds": folds}
    if residual:
        extra = block(frame, "res_ret")
        out["global"].update(rank_ic_residual=extra["rank_ic"], rmse_residual=extra["rmse"])
    return out


def run_seed(
    world: World, params: AiParams, seed: int, *, con: Console, out_dir: Path | None = None, reused: dict[str, Any] | None = None
) -> dict[str, Any]:
    """一个种子的 12 折滚动训练 → 拼接样本外预测 → 5 档成本 + 6 相位重放 → 诊断。

    ``reused`` 给出时（:func:`load_reused_predictions` 已校验的 ``{rows, pred, fold_ids, training, source}``）跳过训练，
    直接用源运行的样本外预测做同样的重放与诊断。
    """
    if reused is not None:
        rows, pred, fold_ids, training = reused["rows"], reused["pred"], reused["fold_ids"], reused["training"]
        con.print(f"      seed {seed}: 复用 {reused['source']} 的样本外预测（{rows.size:,} 行；六段配置逐键一致，未重新训练）")
    else:
        rows_all, pred_all, fold_ids, training = [], [], [], []
        for k in range(len(world.folds)):
            rows, pred, row, model = fit_fold(world, params, k, seed)
            rows_all.append(rows)
            pred_all.append(pred)
            fold_ids.append(np.full(rows.size, k, dtype=np.int32))
            training.append(row)
            if model is not None and out_dir is not None:
                save_tcn(model, out_dir / f"weights_seed{seed}_fold{k:02d}.pt")
            con.print(
                f"      seed {seed} 折 {k:>2}: 拟合 {row['n_fit']:>7,} / 验证 {row['n_val']:>6,} / 测试 {row['n_test']:>6,}，"
                f"最佳 {EPOCH_LABELS[params.model_kind]} {row['best_epoch'] if row['best_epoch'] is not None else '-'}，{row['seconds']:.1f} 秒"
            )
        rows, pred, fold_ids = np.concatenate(rows_all), np.concatenate(pred_all), np.concatenate(fold_ids)
    table = world.table
    preds = bt.Predictions(table.hour_idx[rows], table.symbol_idx[rows], pred, table.sigma_day[rows])
    replayed = bt.replay(
        world.dense, world.universe.pools, preds, params.rules, params.cost.levels, base_tag=params.cost.base_tag, start=world.oos_start,
        end=world.oos_end, btc_ret=world.btc_ret, phases=bt.PHASE_HOURS, shock_top_quantile=params.shock_top_quantile,
    )
    return {
        "levels": replayed["levels"], "phases": replayed["phases"], "diagnostics": _diagnostics(table, rows, pred, fold_ids),
        "training": {"folds": training}, "ledger": replayed["ledger"], "fills": replayed["fills"], "rows": rows, "pred": pred,
        "fold_ids": fold_ids,
    }

# --------------------------------------------------------------------------------------
# 汇总（中位种子 + 种子区间）
# --------------------------------------------------------------------------------------
def _stats(values: list[Any], pick: int) -> dict[str, Any]:
    """一组种子上的 ``{median, min, max, median_seed}``；``pick`` 是中位种子在种子列表里的下标。"""
    numbers = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not numbers:
        return {"median": None, "min": None, "max": None, "median_seed": None}
    chosen = values[pick]
    return {
        "median": float(np.median(numbers)), "min": min(numbers), "max": max(numbers),
        "median_seed": float(chosen) if chosen is not None and np.isfinite(chosen) else None,
    }


def median_seed(runs: dict[str, Any], seeds: tuple[int, ...], base_tag: str) -> int:
    """基准成本档净夏普居中的那个种子（3 个种子取中间；并列时取较小的种子）。"""
    def key(seed: int) -> tuple[float, int]:
        sharpe = runs[str(seed)]["levels"][base_tag]["metrics"]["sharpe"]
        return (sharpe if sharpe is not None and np.isfinite(sharpe) else -np.inf, seed)

    return sorted(seeds, key=key)[len(seeds) // 2]


def aggregate(
    runs: dict[str, Any], seeds: tuple[int, ...], pick_seed: int, order: list[str], phases: list[str], *, phase10: bool = False
) -> dict[str, Any]:
    """各成本档 / 各相位 / 分年度 / 预测诊断在种子上的中位数与区间。``phase10`` 时每档另带 ``risk``（盯市杠杆、净敞口、波动缩放）。"""
    pick = seeds.index(pick_seed)
    run_list = [runs[str(seed)] for seed in seeds]

    def stats_of(getter: Any) -> dict[str, Any]:
        return _stats([getter(run) for run in run_list], pick)

    levels: dict[str, Any] = {}
    for tag in order:
        def level(run: dict[str, Any], tag: str = tag) -> dict[str, Any]:
            return run["levels"][tag]

        levels[tag] = {
            "metrics": {key: stats_of(lambda run, key=key: level(run)["metrics"].get(key)) for key in bt.PERFORMANCE_KEYS},
            "pnl": {key: stats_of(lambda run, key=key: level(run)["pnl"].get(key)) for key in ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net")},
            "turnover": {key: stats_of(lambda run, key=key: level(run)["turnover"].get(key)) for key in ("monthly_one_way_turnover", "daily_one_way_turnover", "one_way_traded_multiple")},
            "concentration": {
                f"top{k}_share_of_net": stats_of(lambda run, k=k: (level(run)["concentration"][f"top{k}"] or {}).get("share_of_net"))
                for k in (1, 3)
            },
            "shock": {key: stats_of(lambda run, key=key: level(run)["shock"].get(key)) for key in ("leave_sharpe", "leave_best_days_sharpe", "n_shocks")},
            "max_identity_error": max(abs(float(level(run)["identity_error"])) for run in run_list),
        }
        if phase10:
            levels[tag]["risk"] = {
                "max_mtm_leverage": stats_of(lambda run: level(run)["max_mtm_leverage"]),
                "max_target_leverage": stats_of(lambda run: level(run)["max_target_leverage"]),
                "max_net_exposure": stats_of(lambda run: level(run).get("max_net_exposure")),
                "s_vol_min": stats_of(lambda run: (level(run).get("vol_scale") or {}).get("min")),
                "s_vol_mean": stats_of(lambda run: (level(run).get("vol_scale") or {}).get("mean")),
            }
    phase_stats = {
        hour: {"metrics": {key: stats_of(lambda run, key=key, hour=hour: run["phases"][hour]["metrics"].get(key)) for key in bt.PERFORMANCE_KEYS}}
        for hour in phases
    }
    template = run_list[pick]["levels"][order[0]]["yearly"]
    yearly = [
        {
            "year": row["year"], "period": row["period"], "n_days": row["n_days"],
            "nav": stats_of(lambda run, index=index: run["levels"][order[0]]["yearly"][index]["nav"]),
        }
        for index, row in enumerate(template)
    ]
    diagnostics = {
        key: stats_of(lambda run, key=key: run["diagnostics"]["global"]["rank_ic"][key])
        for key in ("mean_rank_ic", "icir", "ic_t_stat", "ic_positive_rate")
    }
    diagnostics["rmse"] = stats_of(lambda run: run["diagnostics"]["global"]["rmse"])
    if "rank_ic_residual" in run_list[pick]["diagnostics"]["global"]:  # cs_residual：对残差标签的 RankIC / RMSE
        diagnostics["mean_rank_ic_residual"] = stats_of(lambda run: run["diagnostics"]["global"]["rank_ic_residual"]["mean_rank_ic"])
        diagnostics["rmse_residual"] = stats_of(lambda run: run["diagnostics"]["global"]["rmse_residual"])
    return {"levels": levels, "phases": phase_stats, "yearly": yearly, "diagnostics": diagnostics}


def _model_info(params: AiParams, run: dict[str, Any]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "kind": params.model_kind, "label": params.model_label, "epoch_label": EPOCH_LABELS[params.model_kind],
        "detail": params.model_detail(), "params": dataclasses.asdict(params.model_params), "n_features": N_FEATURES,
        "n_params": None, "device": None, "torch_version": None, "cuda_version": None, "device_name": None,
    }
    if params.model_kind == TCN:
        first = run["training"]["folds"][0]
        info.update(
            n_params=param_count(params.model_params.channels), device=first.get("device"), torch_version=first.get("torch_version"),
            cuda_version=first.get("cuda_version"), device_name=first.get("device_name"),
        )
    return info


def build_summary(
    params: AiParams, world: World, inventory: dict[str, Any], runs: dict[str, Any], *, smoke: bool, reused: dict[str, Any] | None = None
) -> dict[str, Any]:
    """一场实验的汇总字典（可直接 ``json.dumps``；逐小时账本、成交明细与预测数组另存 ``outputs/``）。

    阶段十开关开启的运行另带 ``stage`` / ``mapping``（或 ``label_mode``）；``reused`` 给出时登记 ``reused_predictions_from``。
    开关全关的运行不带这些键，与阶段九入库汇总的结构相同。
    """
    base, order = params.cost.base_tag, params.cost.order
    phases = [str(hour) for hour in bt.PHASE_HOURS]
    public = {str(seed): {key: runs[str(seed)][key] for key in ("levels", "phases", "diagnostics", "training")} for seed in params.seeds}
    picked = median_seed(public, params.seeds, base)
    summary: dict[str, Any] = {
        "run_id": params.run_id, "run_name": params.run_name, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": smoke, "data": {key: world.info[key] for key in ("source", "n_rows", "n_symbols")},
        "window": window_info(params, world), "config_line": params.config_line(),
        "cost": {
            "fee_one_way": params.cost.fee_one_way, "stress_levels": list(params.cost.stress_levels), "base_tag": base, "order": order,
            "levels": {tag: {"fee_one_way": spec.fee_one_way, "taker_one_way": spec.taker_one_way} for tag, spec in params.cost.levels.items()},
        },
        "model": _model_info(params, runs[str(params.seeds[0])]), "seeds": list(params.seeds), "median_seed": picked,
        "phase_order": phases, "folds": [dict(fold_row(fold), fold_id=fold.index) for fold in world.folds],
        "inventory": {"totals": inventory["totals"]}, "runs": public,
        "aggregate": aggregate(public, params.seeds, picked, order, phases, phase10=params.rules.phase10),
    }
    rules = params.rules
    if rules.phase10:
        summary["stage"] = STAGE_P10
        summary["mapping"] = {
            "decision_hours": rules.decision_hours, "signal_mode": rules.signal_mode, "weight_state_mode": rules.weight_state_mode,
            "net_exposure_cap": rules.net_exposure_cap, "portfolio_vol_target_ann": rules.portfolio_vol_target_ann,
            "portfolio_vol_lookback_days": rules.portfolio_vol_lookback_days, "portfolio_vol_min_days": rules.portfolio_vol_min_days,
            "portfolio_vol_scale_min": rules.portfolio_vol_scale_min, "portfolio_vol_scale_max": rules.portfolio_vol_scale_max,
        }
    if params.window.label_mode != LABEL_ABSOLUTE:
        summary["stage"] = STAGE_P10
        summary["label_mode"] = params.window.label_mode
    if reused is not None:
        summary["reused_predictions_from"] = reused
    return summary

# --------------------------------------------------------------------------------------
# 落盘与端到端入口
# --------------------------------------------------------------------------------------
def snapshot(cfg: dict[str, Any], params: AiParams) -> str:
    window = dataclasses.asdict(params.window)
    trading = dataclasses.asdict(params.rules)
    declared_window = any(key in cfg["window"] for key in PHASE10_WINDOW_KEYS)
    declared_trading = any(key in cfg["trading"] for key in bt.PHASE10_TRADING_KEYS)
    # 阶段十新增的键只在该配置声明了它们时才列入 resolved：阶段九的配置与快照都没有这些键（缺省值即原行为），
    # 这样用当前代码重新渲染阶段九的快照仍逐字节相同
    if not declared_window:
        for key in PHASE10_WINDOW_KEYS:
            window.pop(key)
    if not declared_trading:
        for key in bt.PHASE10_TRADING_KEYS:
            trading.pop(key)
    resolved = {
        "run": {"name": params.run_name, "seeds": list(params.seeds), "output_dir": params.output_dir, "reports_dir": params.reports_dir},
        "data": {"panel_dir": params.panel_dir, "start": params.data_start, "end": params.data_end, "btc_symbol": params.btc_symbol},
        "universe": dataclasses.asdict(params.universe), "window": window,
        "folds": dataclasses.asdict(params.folds), "model": {"kind": params.model_kind, **dataclasses.asdict(params.model_params)},
        "trading": trading, "cost": dataclasses.asdict(params.cost),
        "diagnostics": {"shock_top_quantile": params.shock_top_quantile},
    }
    note = "config 为运行时读取的原始配置；resolved 为解析后的全部参数（冒烟运行时 resolved 是缩短后的合成日历）"
    if declared_window or declared_trading:
        note += "；阶段十新增的 window / trading 键只在该配置声明了它们时才列入 resolved"
    document = {"note": note, "config": cfg, "resolved": resolved}
    return yaml.safe_dump(rp.yamlable(document), allow_unicode=True, sort_keys=False)


def write_summary_files(folder: Path, summary: dict[str, Any], markdown: str, cfg: dict[str, Any], params: AiParams) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(rp.jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(markdown, encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(snapshot(cfg, params), encoding="utf-8")


def save_outputs(
    params: AiParams, world: World, summary: dict[str, Any], runs: dict[str, Any], cfg: dict[str, Any], markdown: str,
) -> Path:
    """把样本外预测、基准档账本与成交明细写进 ``outputs/<run_id>/``（不入库），TCN 权重已在逐折训练时写入。"""
    out_dir = params.output_dir / params.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    table = world.table
    for seed in params.seeds:
        run = runs[str(seed)]
        rows = run["rows"]
        pl.DataFrame(
            {
                "timestamp": pl.Series([table.start + int(hour) * HOUR for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
                "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": run["fold_ids"], "y_true": table.y[rows],
                "y_hat": run["pred"], "sigma_day": table.sigma_day[rows],
            }
        ).write_parquet(out_dir / f"predictions_seed{seed}.parquet")
        run["ledger"].write_csv(out_dir / f"ledger_base_seed{seed}.csv")
        run["fills"].write_csv(out_dir / f"fills_base_seed{seed}.csv")
    write_summary_files(out_dir, summary, markdown, cfg, params)
    return out_dir


# --------------------------------------------------------------------------------------
# --reuse-preds：样本外预测复用的严格校验（规格书第 2 节）
# --------------------------------------------------------------------------------------
def resolve_existing(path: str | Path) -> Path:
    """把 ``--reuse-preds`` 给出的目录解析成绝对路径：相对路径依次按「当前工作目录 → 仓库根目录」。"""
    folder = Path(path)
    if folder.is_absolute():
        return folder
    return Path.cwd() / folder if (Path.cwd() / folder).exists() else (REPO_ROOT / folder).resolve()


def _reuse_signature(params: AiParams) -> dict[str, Any]:
    """``--reuse-preds`` 逐键核对的六段配置：解析后的有效取值（未声明的键按默认值补齐），所以阶段九没写 ``label_mode``
    的配置与显式写 ``absolute`` 的配置算相同。"""
    universe = dataclasses.asdict(params.universe)
    universe["stablecoin_bases"] = sorted(universe["stablecoin_bases"])
    return {
        "data": {
            "panel_dir": os.path.normcase(os.path.normpath(str(params.panel_dir))), "start": params.data_start,
            "end": params.data_end, "btc_symbol": params.btc_symbol,
        },
        "universe": universe, "folds": dataclasses.asdict(params.folds), "window": dataclasses.asdict(params.window),
        "model": {"kind": params.model_kind, **dataclasses.asdict(params.model_params)}, "seeds": list(params.seeds),
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            out.update(_flatten(item, path))
        else:
            out[path] = item
    return out


def check_reuse_config(params: AiParams, source: Path) -> None:
    """第一道闸：当前配置与源目录 ``config_snapshot.yaml`` 原始配置的 ``data / universe / folds / window / model / seeds``
    六段逐键比较（按解析后的有效取值）。任何一键不同立即报错拒绝。"""
    path = source / "config_snapshot.yaml"
    if not path.exists():
        raise ValueError(f"--reuse-preds 拒绝：{source} 里没有 config_snapshot.yaml，无法核对配置")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        raise ValueError(f"--reuse-preds 拒绝：{path} 的 config 段不是配置映射")
    mine, theirs = _flatten(_reuse_signature(params)), _flatten(_reuse_signature(load_params(config, run_id="reuse_source")))
    differing = sorted(key for key in mine.keys() | theirs.keys() if key not in mine or key not in theirs or mine[key] != theirs[key])
    if differing:
        raise ValueError(
            f"--reuse-preds 拒绝：{source.as_posix()} 的配置与当前配置在六段里有 {len(differing)} 个键不一致："
            + "、".join(f"{key}（源 {theirs.get(key)!r} → 当前 {mine.get(key)!r}）" for key in differing)
        )


def load_reused_predictions(
    world: World, params: AiParams, source: Path, *, smoke: bool
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """第二道闸：每个种子的预测文件都要完整——行数等于当前样本外币种窗口数，决策时点、合约顺序、折号、真实标签与当前样本表
    逐一相同，预测与波动全部有限，源汇总里有完整的逐折训练诊断。返回 ``{seed: {rows, pred, fold_ids, training, source}}`` 与登记信息。"""
    path = source / "summary.json"
    if not path.exists():
        raise ValueError(f"--reuse-preds 拒绝：{source} 里没有 summary.json，无法核对预测的来源与逐折训练诊断")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke") != smoke:
        kind = "冒烟" if smoke else "正式"
        raise ValueError(f"--reuse-preds 拒绝：{path.name} 来自另一类运行（冒烟标记 {summary.get('smoke')!r}），不能用于本次{kind}运行")
    table = world.table
    tests = [split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    stamps = [table.start + int(hour) * HOUR for hour in table.hour_idx[rows]]
    names = [table.symbols[j] for j in table.symbol_idx[rows]]
    truth = table.y[rows]
    out: dict[int, dict[str, Any]] = {}
    for seed in params.seeds:
        path = source / f"predictions_seed{seed}.parquet"
        if not path.exists():
            raise ValueError(f"--reuse-preds 拒绝：{source.as_posix()} 里缺少 {path.name}")
        try:
            frame = pl.read_parquet(path, columns=list(PREDICTION_COLUMNS))
        except Exception as error:  # noqa: BLE001 - 任何读取失败都按「文件不完整」拒绝
            raise ValueError(f"--reuse-preds 拒绝：{path.name} 读不出预期的列 {list(PREDICTION_COLUMNS)}") from error
        pred = frame["y_hat"].to_numpy().astype(np.float64)
        sigma = frame["sigma_day"].to_numpy().astype(np.float64)
        problems: list[str] = []
        if frame.height != rows.size:
            problems.append(f"行数 {frame.height:,} ≠ 当前样本外币种窗口数 {rows.size:,}")
        else:
            if frame["timestamp"].to_list() != stamps:
                problems.append("决策时点与当前样本表不一致")
            if frame["symbol"].to_list() != names:
                problems.append("合约顺序与当前样本表不一致")
            if frame["fold"].to_list() != fold_ids.tolist():
                problems.append("折号与当前样本表不一致")
            saved = frame["y_true"].to_numpy().astype(np.float64)
            if not bool(((saved == truth) | (np.isnan(saved) & np.isnan(truth))).all()):
                problems.append("真实标签与当前面板算出的标签不一致（面板或标签口径变过）")
        problems += [f"{name} 有 {int((~np.isfinite(values)).sum()):,} 个非有限值" for name, values in (("y_hat", pred), ("sigma_day", sigma)) if not np.isfinite(values).all()]
        folds = ((summary.get("runs") or {}).get(str(seed)) or {}).get("training", {}).get("folds")
        if not isinstance(folds, list) or len(folds) != len(world.folds):
            problems.append("源汇总里没有完整的逐折训练诊断")
        if problems:
            raise ValueError(f"--reuse-preds 拒绝：{path.name} 未通过完整性校验：" + "；".join(problems))
        out[seed] = {"rows": rows, "pred": pred, "fold_ids": fold_ids, "training": folds, "source": source.as_posix()}
    info = {
        "dir": source.as_posix(), "run_id": summary.get("run_id"), "created_at": summary.get("created_at"),
        "n_predictions_per_seed": int(rows.size), "config_sections": list(REUSE_SECTIONS),
    }
    return out, info


def run_indep_ai(
    cfg: dict[str, Any], *, smoke: bool = False, save: bool = True, run_id: str | None = None, console: Console | None = None,
    write_report: bool = True, reuse_preds: str | Path | None = None,
) -> dict[str, Any]:
    """跑一场 AI 模型实验（3 个固定种子各 12 折）。冒烟只写 ``outputs/``；正式运行另把汇总写进 ``reports/indep_ai/<run_id>/``。

    ``reuse_preds`` 给出源目录时先过两道闸（:func:`check_reuse_config` 六段配置逐键一致、:func:`load_reused_predictions`
    预测文件完整），通过后复用那里的样本外预测、跳过训练；任何一项不符立即报错拒绝。
    """
    started = time.perf_counter()
    formal = load_params(cfg)
    params = smoke_params(formal) if smoke else load_params(cfg, run_id=run_id)
    con = console or rp.make_console()
    source = resolve_existing(reuse_preds) if reuse_preds is not None else None
    if source is not None:
        check_reuse_config(formal, source)
        con.print(f"      --reuse-preds：data / universe / folds / window / model / seeds 六段配置与 {source.as_posix()} 逐键一致")
    con.print(f"[1/4] 读取面板、刷新月度币池并构造全部候选样本（{params.model_label}，{params.run_id}）...")
    world = build_world(params, smoke=smoke)
    inventory = sample_inventory(world.table, world.universe, world.folds, params.window, params.universe.top_n)
    con.print(
        f"      {world.info['n_rows']:,} 行 / {world.info['n_symbols']} 个合约，{world.table.n:,} 个候选样本"
        f"（{world.info['build_seconds']:.1f} 秒）；样本外币种窗口 {inventory['totals']['test']['n_windows']:,}"
    )
    reused: dict[int, dict[str, Any]] = {}
    provenance = None
    if source is not None:
        reused, provenance = load_reused_predictions(world, params, source, smoke=smoke)
    if reused:
        con.print(f"[2/4] 复用 {source.as_posix()} 已校验的样本外预测（{len(params.seeds)} 个种子，跳过训练）...")
    else:
        con.print(f"[2/4] {len(world.folds)} 折滚动训练 × {len(params.seeds)} 个种子 ...")
    out_dir = None
    if save:
        out_dir = params.output_dir / params.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
    runs = {str(seed): run_seed(world, params, seed, con=con, out_dir=out_dir, reused=reused.get(seed)) for seed in params.seeds}
    con.print("[3/4] 汇总（中位种子 + 种子区间）...")
    summary = build_summary(params, world, inventory, runs, smoke=smoke, reused=provenance)
    summary["elapsed_sec"] = time.perf_counter() - started
    markdown = rp.summary_markdown(summary)
    for table in rp.rich_tables(rp.summary_sections(summary)):
        con.print(table)
    con.print("[4/4] 落盘 ...")
    if save:
        out_dir = save_outputs(params, world, summary, runs, cfg, markdown)
        if not smoke and write_report:
            write_summary_files(params.reports_dir / params.run_id, summary, markdown, cfg, params)
            con.print(f"      汇总已写入 {params.reports_dir / params.run_id}（随代码入库）；明细在 {out_dir}（不入库）")
    return summary


__all__ = [
    "AiParams", "CostParams", "INVENTORY_RUN_ID", "MODEL_KINDS", "MODEL_LABELS", "PREDICTION_COLUMNS", "REPORT_FILES", "REUSE_SECTIONS",
    "SEEDS", "SMOKE_OOS_END", "SMOKE_OOS_START", "SMOKE_PANEL", "SMOKE_START", "STAGE_P10", "World", "aggregate", "build_summary",
    "build_world", "check_reuse_config", "fit_fold", "load_params", "load_reused_predictions", "median_seed", "resolve_existing",
    "run_indep_ai", "run_sample_inventory", "run_seed", "save_outputs", "smoke_params", "snapshot", "window_info", "write_summary_files",
]