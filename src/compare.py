"""受控消融实验的横向对比（docs/PHASE1_V2_SPEC.md 第 3 节、docs/PHASE3_STF_SPEC.md 第 5 节、docs/PHASE3_V2_SPEC.md 第 3 节）。
脚本入口见 ``scripts/compare_runs.py``。

读取 ``reports/<run_id>/summary.json``，生成统一口径的横向对比报告 ``comparison.md`` / ``comparison.json``。
本模块只做汇总与排版：不重跑任何实验、不重算回测、不做调参。三个对比矩阵（:data:`MATRICES`）：

* ``phase1_v2``（缺省）：阶段一基线 ``phase1_baseline_v1`` + Exp A~E 共 6 个实验；
* ``phase3``：阶段一基线 + ``p1v2_expE_net_24h_ema``（阶段一最优）+ ``p3_stf_s2_only``（P3-Run1）+
  ``p3_stf_pretrain_s1s2``（P3-Run2），另给出 ``realized_btc_beta``、分年度净值与阶段三的逐折训练概况；
* ``phase3_v2``：Exp E + P3-Run1 / P3-Run2（阶段三 v1）+ ``p35_stf_volscaled`` / ``p35_stf_pnl_loss`` / ``p35_stf_pnl_guarded``
  （P3.5-Run1 / Run2 / Run3），另给出五分位年化收益的均值与中位数、多空分腿的价格 PnL 与资金费率付息、各折最佳轮的分布，
  以及在 P3.5-Run2 样本外预测上重放的空头毒区诊断表（由调用方经 ``build_report(diagnostic=...)`` 传入）。

补算与标注
----------
* 阶段一基线的汇总（v1 格式）里没有净收益口径的 RankIC / 五组分层，也没有成本压力测试表。该次运行按规格不重跑，
  所以这几项在本地还留有其不入库明细（``outputs/<run_id>/``）时据其补算，并在报告里用 † 标明；明细不在时显示 ``-``。
* ``realized_btc_beta`` 是后来才加进报告的：基线与 Exp E 的汇总里没有，同样从本地明细（逐期账本 + 本地面板的 BTC 开盘价）
  补算并标 †；阶段三两次运行的汇总里直接有。
* Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，汇总文件里没有，只能由调用方通过命令行如实告知；
  Gate 2 / Gate 3 取自各实验汇总里的验收判定。
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from .config import resolve_path
from .judge import metrics as mt

REPORT_FILES: tuple[str, ...] = ("comparison.md", "comparison.json")
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
STRESS_COSTS: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
LOW_COST = 0.0005  # “0.05% 成本档净夏普”
N_GROUPS = 5
MARK = "†"  # 取自本地 outputs/ 明细补算的数值
SUPPLEMENTED_KEYS: tuple[str, ...] = ("net_rank_ic", "net_quantile_ann_return", "net_quantile_monotonic", "stress")
EXPOSURE_KEYS: tuple[str, ...] = ("realized_btc_beta", "btc_daily_return_correlation", "n_btc_days")  # 市场暴露三项
DEFAULT_PANEL_DIR = "data/panel"
DIAGNOSTIC_SOURCE = "p35_stf_pnl_loss"  # 空头毒区诊断复用的样本外预测（P3.5-Run2）
DIAGNOSTIC_SKIP = 5  # 诊断里“跳过底部极值”的 skip
V2_SUPPLEMENTED_KEYS: tuple[str, ...] = ("net_quantile_median_ann_return", "net_long_short_spread_median_ann_return")
VAL_METRIC_NAMES: dict[str, str] = {"rank_ic": "验证集 RankIC", "ls_net_sharpe": "验证集多空净收益夏普"}
LEGS: tuple[tuple[str, str], ...] = (("long", "多头腿"), ("short", "空头腿"))
GATE_LABELS: tuple[tuple[str, str], ...] = (
    ("rank_ic_ge_0.025_all_offsets", "RankIC ≥ 0.025（各相位）"),
    ("quantile_monotonic_all_offsets", "五组分层单调（各相位）"),
    ("sharpe_ge_1.5_all_offsets", "扣 0.08% 成本与资金费率后夏普 ≥ 1.5（各相位）"),
    ("max_drawdown_within_20pct_all_offsets", "最大回撤 ≤ 20%（各相位）"),
    ("positive_sharpe_all_offsets", "各相位均为正夏普"),
    ("trend_consistent", "各相位趋势一致（日收益相关系数 > 0）"),
)


@dataclass(frozen=True)
class Experiment:
    run_id: str
    label: str
    change: str  # 相对上一级的唯一变量


@dataclass(frozen=True)
class Matrix:
    """一个对比矩阵：哪些实验、报告标题、默认输出目录。"""

    key: str
    title: str
    experiments: tuple[Experiment, ...]
    out_dir: str
    stage3: bool  # 是否附带 realized_btc_beta、分年度净值与阶段三训练概况
    v2: bool = False  # 阶段三 v2：另带五分位中位数、多空分腿、最佳轮分布与空头毒区诊断


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("phase1_baseline_v1", "基线对照", "—（阶段一基线，不重跑）"),
    Experiment("p1v2_expA_net_label_8h", "Exp A", "训练目标改为资金费率后净收益"),
    Experiment("p1v2_expB_net_invvol_8h", "Exp B", "A + 反波动率加权 + 缓冲带 exit_k=20"),
    Experiment("p1v2_expC_net_24h", "Exp C", "B + 调仓与持有期降频到 24H（隔离期 48h）"),
    Experiment("p1v2_expD_net_24h_fguard", "Exp D", "C + 空头极端负费率保护（-0.05%）"),
    Experiment("p1v2_expE_net_24h_ema", "Exp E", "C + 信号 EMA 平滑（α=0.5）"),
)

PHASE3_EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("phase1_baseline_v1", "基线对照", "—（阶段一基线，不重跑）"),
    Experiment("p1v2_expE_net_24h_ema", "Exp E", "阶段一最优：LightGBM 18 因子（24H + inv_vol + EMA α=0.5），不重跑"),
    Experiment("p3_stf_s2_only", "P3-Run1", "Crypto-STF 时空多任务 + 宏观 FiLM（纯 Stage 2，无预训练）"),
    Experiment("p3_stf_pretrain_s1s2", "P3-Run2", "P3-Run1 + 每折 Stage 1 全市场 Masked Patch 预训练"),
)

PHASE3_V2_EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("p1v2_expE_net_24h_ema", "Exp E", "阶段一最优：LightGBM 18 因子（24H + inv_vol + EMA α=0.5），不重跑"),
    Experiment("p3_stf_s2_only", "P3-Run1", "阶段三 v1：RankNorm + IC Loss，stride 2h、lr 1e-3、dropout 0.15、按验证集 RankIC 早停"),
    Experiment("p3_stf_pretrain_s1s2", "P3-Run2", "阶段三 v1：P3-Run1 + 每折 Stage 1 全市场 Masked Patch 预训练"),
    Experiment(
        "p35_stf_volscaled", "P3.5-Run1",
        "相对 P3-Run1：修训练动力学（stride 6h、lr 2e-4、dropout 0.25、wd 0.03、轮数上限 12）+ 非对称波动率缩放目标"
        " + 按验证集多空净收益夏普早停；仍是 IC + Huber，无空头保护",
    ),
    Experiment(
        "p35_stf_pnl_loss", "P3.5-Run2",
        "相对 P3.5-Run1：主头损失换成 portfolio_pnl（τ=0.25、方差惩罚 0.05、下行惩罚 0.15、Huber 0.25）；无空头保护",
    ),
    Experiment(
        "p35_stf_pnl_guarded", "P3.5-Run3",
        "相对 P3.5-Run2：复用其样本外预测（不训练），只开双空头保护（funding_last ≥ -0.03% 且 σ 百分位 ≤ 80% 才新开空）",
    ),
)

MATRICES: dict[str, Matrix] = {
    "phase1_v2": Matrix(
        "phase1_v2", "阶段一 v2 受控消融横向对比（基线对照 + Exp A~E）", EXPERIMENTS, "reports/phase1_v2_ablation", stage3=False
    ),
    "phase3": Matrix(
        "phase3",
        "阶段三 Crypto-STF 受控实验横向对比（阶段一基线 + Exp E + P3-Run1 + P3-Run2）",
        PHASE3_EXPERIMENTS,
        "reports/phase3_stf_ablation",
        stage3=True,
    ),
    "phase3_v2": Matrix(
        "phase3_v2",
        "阶段三 v2 受控消融横向对比（Exp E + P3-Run1 / P3-Run2 + P3.5-Run1 / Run2 / Run3）",
        PHASE3_V2_EXPERIMENTS,
        "reports/phase3_v2_ablation",
        stage3=True,
        v2=True,
    ),
}


# --------------------------------------------------------------------------------------
# 读取与补算
# --------------------------------------------------------------------------------------
def supplement_from_outputs(folder: Path, freq_hours: int) -> dict[str, Any]:
    """从一次运行的不入库明细里补算 v1 汇总没有的几项（净收益口径 RankIC / 五组分层、成本压力测试表）。

    ``folder`` 是 ``outputs/<run_id>/offset_<h>/``；文件不全时返回空字典。算法直接调用裁判层的指标函数，
    与 v2 实验写进汇总的口径完全相同。
    """
    out: dict[str, Any] = {}
    predictions, stress_csv = folder / "oos_predictions.parquet", folder / "stress_test.csv"
    if predictions.exists():
        oos = pl.read_parquet(predictions, columns=["timestamp", "score", "fwd_ret", "funding_hold"])
        valid = oos.filter(pl.col("fwd_ret").is_finite() & pl.col("funding_hold").is_finite()).with_columns(
            (pl.col("fwd_ret") - pl.col("funding_hold")).alias("net_fwd_ret")
        )
        ppy = mt.periods_per_year(freq_hours)
        ic = mt.rank_ic_table(valid, target_col="net_fwd_ret")["rank_ic"]
        out["net_rank_ic"] = float(ic.mean()) if ic.len() else None
        summary = mt.quantile_summary(mt.quantile_returns(valid, n_groups=N_GROUPS, target_col="net_fwd_ret"), ppy)
        out["net_quantile_ann_return"] = summary["ann_ret"].to_list()
        out["net_quantile_monotonic"] = mt.quantile_monotonic(summary)
    if stress_csv.exists():
        out["stress"] = pl.read_csv(stress_csv).to_dicts()
    return out


def _load_phase(
    summary: dict[str, Any], offset: int, *, outputs_dir: Path | None, run_id: str, freq_hours: int
) -> dict[str, Any]:
    """一个相位的全部对比指标；v1 汇总缺的项用本地明细补（并记录哪些是补的）。"""
    entry = summary["results"][f"offset_{offset}"]
    metrics = entry["metrics"]
    net_ic: dict[str, Any] = metrics.get("net_ic") or {}
    phase: dict[str, Any] = {
        "offset_hours": offset,
        "net_rank_ic": metrics.get("net_rank_ic"),
        "price_rank_ic": metrics.get("mean_rank_ic"),
        "net_ic_t_stat": net_ic.get("ic_t_stat"),
        "net_ic_positive_rate": net_ic.get("ic_positive_rate"),
        "price_ic_t_stat": metrics.get("ic_t_stat"),
        "price_ic_positive_rate": metrics.get("ic_positive_rate"),
        "quantile_ann_return": metrics.get("quantile_ann_return"),
        "quantile_monotonic": metrics.get("quantile_monotonic"),
        "net_quantile_ann_return": metrics.get("net_quantile_ann_return"),
        "net_quantile_monotonic": metrics.get("net_quantile_monotonic"),
        "price_only_ann_return": metrics["price_only"]["ann_return"],
        "after_funding_ann_return": metrics["after_funding"]["ann_return"],
        "after_funding_sharpe": metrics["after_funding"]["sharpe"],
        "net_ann_return": metrics["ann_return"],
        "net_sharpe": metrics["sharpe"],
        "max_drawdown": metrics["max_drawdown"],
        "break_even_cost_one_way": metrics.get("break_even_cost_one_way"),
        "sum_funding_ret": metrics["sum_funding_ret"],
        "sum_cost_ret": metrics["sum_cost_ret"],
        "daily_turnover": metrics["daily_turnover"],
        "n_no_rebalance": metrics.get("n_no_rebalance"),
        "stress": entry.get("stress"),
        "fold_net_rank_ic": entry.get("fold_net_rank_ic"),
    }
    phase["supplemented_from_outputs"] = []
    if outputs_dir is not None and any(phase.get(key) is None for key in SUPPLEMENTED_KEYS):
        extra = supplement_from_outputs(outputs_dir / run_id / f"offset_{offset}", freq_hours)
        for key in SUPPLEMENTED_KEYS:
            if phase.get(key) is None and extra.get(key) is not None:
                phase[key] = extra[key]
                phase["supplemented_from_outputs"].append(key)
    sharpes = {round(float(row["cost_one_way"]), 6): row for row in phase["stress"] or []}
    phase["low_cost_net_sharpe"] = sharpes[LOW_COST]["sharpe"] if LOW_COST in sharpes else None
    phase["stress_net_sharpe"] = {f"{cost:.4f}": sharpes[cost]["sharpe"] for cost in STRESS_COSTS if cost in sharpes}
    return phase


def _config(resolved: dict[str, Any]) -> dict[str, Any]:
    label = resolved.get("label") or {}
    portfolio = resolved.get("portfolio") or {}
    return {
        "freq_hours": resolved.get("freq_hours"),
        "hold_hours": label.get("hold_hours"),
        "embargo_hours": (resolved.get("splitter") or resolved.get("split") or {}).get("embargo_hours"),  # 阶段三的键是 split
        "target_mode": label.get("target_mode") or "price",  # v1 的快照里没有这个键：即 price
        "weighting": portfolio.get("weighting"),
        "enter_k": portfolio.get("enter_k"),
        "exit_k": portfolio.get("exit_k"),
        "score_ema_alpha": portfolio.get("score_ema_alpha", 1.0),
        "short_min_funding": portfolio.get("short_min_funding"),
    }


def config_line(config: dict[str, Any]) -> str:
    """“频率与关键改动摘要”，如 ``8H · net_funding · inv_vol · 10/20 · EMA α=0.5 · 空头保护 -0.05%``。"""
    parts = []
    if config.get("freq_hours") is not None:
        parts.append(f"{config['freq_hours']}H")
    parts.append(str(config.get("target_mode") or "price"))
    if config.get("weighting"):
        parts.append(str(config["weighting"]))
    if config.get("enter_k") is not None:
        parts.append(f"{config['enter_k']}/{config.get('exit_k')}")
    if config.get("score_ema_alpha") is not None and config["score_ema_alpha"] < 1.0:
        parts.append(f"EMA α={config['score_ema_alpha']:g}")
    if config.get("short_min_funding") is not None:
        parts.append(f"空头保护 {config['short_min_funding']:.2%}")
    return " · ".join(parts)


def _gates(summary: dict[str, Any], gate_1: str) -> dict[str, Any]:
    """Gate 2 / Gate 3 取自该实验汇总里的验收判定；Gate 1 是调用方告知的 pytest 结果。"""
    acceptance = summary["acceptance"]
    return {
        "gate_1": gate_1,
        "gate_2": bool(acceptance["rank_ic_ge_0.025_all_offsets"] and acceptance["quantile_monotonic_all_offsets"]),
        "gate_3": bool(
            acceptance["sharpe_ge_1.5_all_offsets"]
            and acceptance["max_drawdown_within_20pct_all_offsets"]
            and acceptance["positive_sharpe_all_offsets"]
            and acceptance["trend_consistent"]
        ),
        "detail": {key: bool(value) for key, value in acceptance.items() if key != "passed"},
    }


def _read_summary(exp: Experiment, reports_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """读取一个实验的汇总（必需）与配置快照里的 ``resolved`` 段（可选）。"""
    summary_path = reports_dir / exp.run_id / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"缺少实验汇总: {summary_path}（该实验尚未运行，或 run_id 不符）")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    snapshot_path = reports_dir / exp.run_id / "config_snapshot.yaml"
    resolved: dict[str, Any] = {}
    if snapshot_path.exists():
        resolved = (yaml.safe_load(snapshot_path.read_text(encoding="utf-8")) or {}).get("resolved") or {}
    return summary, resolved


def load_experiment(exp: Experiment, reports_dir: Path, outputs_dir: Path | None, gate_1: str) -> dict[str, Any]:
    """读取一个实验的汇总（必需）与配置快照（可选），逐相位整理对比指标。"""
    summary, resolved = _read_summary(exp, reports_dir)
    config = _config(resolved)
    if config["freq_hours"] is None:
        config["freq_hours"] = summary.get("freq_hours")
    if config["freq_hours"] is None:
        raise ValueError(f"{exp.run_id}: 无法确定调仓周期（summary.json 与 config_snapshot.yaml 里都没有 freq_hours）")
    offsets = [int(offset) for offset in summary["oos_offsets_hours"]]
    phases = [
        _load_phase(summary, offset, outputs_dir=outputs_dir, run_id=exp.run_id, freq_hours=int(config["freq_hours"]))
        for offset in offsets
    ]
    return {
        "run_id": exp.run_id,
        "label": exp.label,
        "change": exp.change,
        "config": config,
        "config_line": config_line(config),
        "offsets": offsets,
        "trend_daily_return_correlation": summary.get("trend_daily_return_correlation"),
        "gate_2_basis": "net_fwd_ret" if config["target_mode"] == "net_funding" else "fwd_ret",
        "gates": _gates(summary, gate_1),
        "phases": {f"offset_{phase['offset_hours']}": phase for phase in phases},
        "summary_path": str(reports_dir / exp.run_id / "summary.json"),
    }


def supplement_exposure(folder: Path, freq_hours: int, btc_open: pl.DataFrame | None) -> dict[str, Any]:
    """从落盘的逐期账本补算 ``realized_btc_beta`` 等市场暴露指标（汇总生成于报告新增这项之前的旧运行）。

    ``folder`` 是 ``outputs/<run_id>/offset_<h>/``；账本或 BTC 价格缺失时返回空字典。算法直接调用
    :func:`src.pipeline.btc_exposure`，与 v2 / 阶段三实验写进汇总的口径完全相同。
    """
    ledger_csv = folder / "ledger.csv"
    if btc_open is None or btc_open.is_empty() or not ledger_csv.exists():
        return {}
    from .pipeline import btc_exposure  # 惰性导入：会带起 LightGBM / sklearn

    ledger = pl.read_csv(ledger_csv, try_parse_dates=True)
    if not {"timestamp", "nav", "gross_exposure"} <= set(ledger.columns):
        return {}
    return btc_exposure(ledger, btc_open, freq_hours)


def _btc_open_loader(panel_dir: Path) -> Callable[[datetime, datetime], pl.DataFrame | None]:
    """返回 ``(start, end) → BTC 永续 (timestamp, open)`` 的读取函数：按需读一次本地面板，面板不存在时返回 ``None``。

    ``[start, end]`` 是样本外信号时刻的范围；账本在 ``ts`` 入账的持仓用到 ``ts + 1h`` 的开盘价，最后一个信号 ``end``
    的持仓到 ``end + 24h`` 才平仓，所以多读到 ``end + 26h``（调仓周期最长 24H）。
    """
    cache: dict[tuple[datetime, datetime], pl.DataFrame | None] = {}

    def load(start: datetime, end: datetime) -> pl.DataFrame | None:
        if (start, end) not in cache:
            from .data.panel_builder import read_panel
            from .pipeline import BTC_SYMBOL

            try:
                frame = read_panel(
                    panel_dir,
                    start=start - timedelta(hours=1),
                    end=end + timedelta(hours=26),
                    columns=["symbol", "timestamp", "open"],
                )
            except FileNotFoundError:
                cache[start, end] = None
            else:
                cache[start, end] = frame.filter(pl.col("symbol") == BTC_SYMBOL).select("timestamp", "open")
        return cache[start, end]

    return load


def _stage1_label(pretrain: dict[str, Any]) -> str:
    if not pretrain.get("enabled"):
        return "未启用（纯 Stage 2）"
    return f"每折 {pretrain['epochs']} 轮（步长 {pretrain['stride_hours']}h，遮挡 {pretrain['mask_ratio']:.0%} 的 Patch）"


def load_stage3_experiment(
    exp: Experiment, reports_dir: Path, outputs_dir: Path | None, gate_1: str, *, panel_dir: Path | None = None
) -> dict[str, Any]:
    """:func:`load_experiment` 的阶段三版本：每个相位另带市场暴露、样本外起止与分年度净值，阶段三的运行另带训练概况。

    汇总里没有 ``realized_btc_beta`` 的旧运行，在本地还留有明细时从逐期账本 + 面板的 BTC 开盘价补算并标 †。
    """
    loaded = load_experiment(exp, reports_dir, outputs_dir, gate_1)
    summary, resolved = _read_summary(exp, reports_dir)
    freq_hours = int(loaded["config"]["freq_hours"])
    load_btc = _btc_open_loader(panel_dir or resolve_path(resolved.get("panel_dir") or DEFAULT_PANEL_DIR))
    for key, phase in loaded["phases"].items():  # 键与汇总里的 results 相同：offset_<h>
        entry = summary["results"][key]
        metrics = entry["metrics"]
        phase.update({key: metrics.get(key) for key in EXPOSURE_KEYS})
        phase["oos_start"], phase["oos_end"] = metrics.get("oos_start"), metrics.get("oos_end")
        phase["yearly"] = entry.get("yearly")
        if phase["realized_btc_beta"] is None and outputs_dir is not None and phase["oos_start"] and phase["oos_end"]:
            btc_open = load_btc(datetime.fromisoformat(phase["oos_start"]), datetime.fromisoformat(phase["oos_end"]))
            extra = supplement_exposure(outputs_dir / exp.run_id / key, freq_hours, btc_open)
            if extra.get("realized_btc_beta") is not None:
                phase.update({key: extra[key] for key in EXPOSURE_KEYS})
                phase["supplemented_from_outputs"] = [*phase["supplemented_from_outputs"], "realized_btc_beta"]
    info = summary.get("phase3")  # 阶段三的运行汇总多出的一节
    if info:
        pretrain = info["pretrain"]
        loaded["training"] = {
            "n_parameters": int(info["model"]["n_parameters"]),
            "device": info.get("device_name") or info.get("device"),
            "n_folds": int(info["n_folds"]),
            "elapsed_min": info["elapsed_sec"] / 60.0,
            "peak_vram_mib": info["peak_vram_mib"],
            "max_epochs": info["train"]["max_epochs"],
            "patience": info["train"]["patience"],
            "stage1": _stage1_label(pretrain),
            "folds": {key: value.get("folds") or [] for key, value in summary["results"].items()},
        }
    return loaded


def supplement_quantile_median(folder: Path, freq_hours: int) -> dict[str, Any]:
    """从样本外预测补算五分位年化收益的中位数（汇总生成于新增这项之前的旧运行）。

    ``folder`` 是 ``outputs/<run_id>/offset_<h>/``；文件缺失时返回空字典。分组与 :func:`src.pipeline.quantile_median_summary`
    相同：按 ``net_fwd_ret`` 分五组、各组等权的逐期收益取中位数再乘每年期数，与 v2 / 阶段三实验写进汇总的口径完全相同。
    """
    path = folder / "oos_predictions.parquet"
    if not path.exists():
        return {}
    from .pipeline import quantile_median_summary  # 惰性导入：pipeline 会带起 LightGBM / sklearn

    oos = pl.read_parquet(path, columns=["timestamp", "score", "fwd_ret", "funding_hold"])
    valid = oos.filter(pl.col("fwd_ret").is_finite() & pl.col("funding_hold").is_finite()).with_columns(
        (pl.col("fwd_ret") - pl.col("funding_hold")).alias("net_fwd_ret")
    )
    medians = quantile_median_summary(mt.quantile_returns(valid, n_groups=N_GROUPS, target_col="net_fwd_ret"), mt.periods_per_year(freq_hours))
    return {"net_quantile_median_ann_return": medians["median_ann_return"], "net_long_short_spread_median_ann_return": medians["spread_median_ann_return"]}


def epoch_distribution(folds: list[dict[str, Any]]) -> dict[str, Any]:
    """各折最佳轮的分布：``counts`` 是 ``{最佳轮: 折数}``（键升序），另给出最佳轮为 1 的折数、中位数与实际训练的总轮数。"""
    best = sorted(int(row["best_epoch"]) for row in folds)
    if not best:
        return {"n_folds": 0, "counts": {}, "n_best_epoch_1": 0, "median_best_epoch": None, "total_epochs_run": 0}
    counts = Counter(best)
    return {
        "n_folds": len(best),
        "counts": {str(epoch): counts[epoch] for epoch in sorted(counts)},
        "n_best_epoch_1": counts[1],
        "median_best_epoch": float(statistics.median(best)),
        "total_epochs_run": sum(int(row["epochs_run"]) for row in folds),
    }


def load_v2_experiment(
    exp: Experiment, reports_dir: Path, outputs_dir: Path | None, gate_1: str, *, panel_dir: Path | None = None
) -> dict[str, Any]:
    """:func:`load_stage3_experiment` 的阶段三 v2 版本：每个相位另带五分位年化中位数、多空价差与多空分腿，训练概况另带最佳轮的分布。

    汇总里没有中位数的旧运行（Exp E），在本地还留有明细时从样本外预测补算并标 †。
    """
    loaded = load_stage3_experiment(exp, reports_dir, outputs_dir, gate_1, panel_dir=panel_dir)
    summary, _ = _read_summary(exp, reports_dir)
    freq_hours = int(loaded["config"]["freq_hours"])
    for key, phase in loaded["phases"].items():
        metrics = summary["results"][key]["metrics"]
        phase.update({name: metrics.get(name) for name in ("net_long_short_spread_ann_return", "net_long_short_spread_sharpe", "legs")})
        for name in V2_SUPPLEMENTED_KEYS:
            phase[name] = metrics.get(name)
        if outputs_dir is not None and phase["net_quantile_median_ann_return"] is None:
            extra = supplement_quantile_median(outputs_dir / exp.run_id / key, freq_hours)
            for name in V2_SUPPLEMENTED_KEYS:
                if phase[name] is None and extra.get(name) is not None:
                    phase[name] = extra[name]
                    phase["supplemented_from_outputs"] = [*phase["supplemented_from_outputs"], name]
    info = summary.get("phase3") or {}
    if info and "training" in loaded:
        first = f"offset_{loaded['offsets'][0]}"  # 各相位的折表是同一批训练：取第一个相位
        folds = loaded["training"]["folds"].get(first) or []
        reused = info.get("reused_predictions")
        reused = reused if isinstance(reused, dict) else None  # 落盘的汇总把 None 写成字符串 "None"
        loaded["training"].update(
            val_metric=info["train"].get("val_metric") or "rank_ic",  # 阶段三 v1 的汇总里没有这个键：即 rank_ic
            n_folds_trained=info.get("n_folds_trained", info["n_folds"]),
            reused_predictions=reused,
            # 复用的运行没有训练：折表里的显存峰值是被复用那次训练的记录，这里不当作本次运行的开销来报
            peak_vram_mib=None if reused else loaded["training"]["peak_vram_mib"],
            best_epoch=epoch_distribution(folds),
        )
    return loaded


def build_report(
    reports_dir: Path,
    outputs_dir: Path | None,
    *,
    gate_1: str = "unknown",
    gate_1_note: str = "",
    matrix: str = "phase1_v2",
    panel_dir: Path | None = None,
    diagnostic: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """一个对比矩阵（:data:`MATRICES`）的横向对比。任何一个实验的汇总缺失都会报错。

    ``matrix="phase3"`` 时每个相位另带市场暴露、分年度净值与阶段三训练概况；``panel_dir`` 指明补算 BTC 开盘价用的本地面板。
    ``matrix="phase3_v2"`` 另带五分位年化中位数、多空分腿与各折最佳轮的分布；``diagnostic`` 是空头毒区诊断的重放结果
    （:func:`src.phase3.short_guard_diagnostic` 的返回值），缺省为 ``None``：报告如实写明没有重放、不显示诊断表。
    """
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    if matrix not in MATRICES:
        raise ValueError(f"matrix 必须是 {tuple(MATRICES)} 之一，得到 {matrix!r}")
    spec = MATRICES[matrix]
    loader = load_v2_experiment if spec.v2 else load_stage3_experiment if spec.stage3 else load_experiment
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc),
        "reports_dir": str(reports_dir),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "experiments": [
            loader(exp, reports_dir, outputs_dir, gate_1, **({"panel_dir": panel_dir} if spec.stage3 else {}))
            for exp in spec.experiments
        ],
    }
    if spec.stage3:  # 阶段一的对比报告保持原样，不多出任何键
        report["matrix"], report["title"] = spec.key, spec.title
    if spec.v2:
        report["short_guard_diagnostic"] = diagnostic
    return report


# --------------------------------------------------------------------------------------
# 排版
# --------------------------------------------------------------------------------------
def _num(value: Any, digits: int = 4, *, pct: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value * 100:.{digits}f}%" if pct else f"{value:.{digits}f}"


def _flag(value: Any) -> str:
    """布尔或 ``passed`` / ``failed`` → 通过 / 未通过；其余（如未告知的 Gate 1）→ 未判定。"""
    if value is True or value == "passed":
        return "通过"
    if value is False or value == "failed":
        return "未通过"
    return "未判定"


def _yes_no(value: Any) -> str:
    if value is True:
        return "是"
    if value is False:
        return "否"
    return "-"


def _cell(phase: dict[str, Any], key: str, text: str) -> str:
    """补算来的数值加 †（缺失仍显示 ``-``）。"""
    return text + MARK if key in phase["supplemented_from_outputs"] and text != "-" else text


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


MAIN_HEADER: list[str] = [
    "实验", "run_id", "频率与关键改动", "相位", "净 RankIC", "价格 RankIC",
    "标的年化", "扣资金费率后夏普", "净年化", "净夏普", "最大回撤", "净夏普（0.05% 档）", "盈亏平衡单边成本",
    "Σ资金费率付息", "Σ摩擦成本", "日均换手", "相位日收益相关系数", "Gate 1", "Gate 2", "Gate 3",
]


def _main_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        gates = exp["gates"]
        for phase in exp["phases"].values():
            rows.append(
                [
                    exp["label"],
                    f"`{exp['run_id']}`",
                    exp["config_line"],
                    str(phase["offset_hours"]),
                    _cell(phase, "net_rank_ic", _num(phase["net_rank_ic"])),
                    _num(phase["price_rank_ic"]),
                    _num(phase["price_only_ann_return"], 2, pct=True),
                    _num(phase["after_funding_sharpe"], 2),
                    _num(phase["net_ann_return"], 2, pct=True),
                    _num(phase["net_sharpe"], 2),
                    _num(phase["max_drawdown"], 2, pct=True),
                    _cell(phase, "stress", _num(phase["low_cost_net_sharpe"], 2)),
                    _num(phase["break_even_cost_one_way"], 3, pct=True),
                    _num(phase["sum_funding_ret"], 2, pct=True),
                    _num(phase["sum_cost_ret"], 2, pct=True),
                    _num(phase["daily_turnover"], 2, pct=True),
                    _num(exp["trend_daily_return_correlation"], 3),
                    _flag(gates["gate_1"]),
                    _flag(gates["gate_2"]),
                    _flag(gates["gate_3"]),
                ]
            )
    return rows


def _gate_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        detail = exp["gates"]["detail"]
        rows.append(
            [exp["label"], f"`{exp['run_id']}`", exp["gate_2_basis"]]
            + [_flag(detail.get(key)) for key, _ in GATE_LABELS]
            + [_flag(exp["gates"]["gate_2"]), _flag(exp["gates"]["gate_3"])]
        )
    return rows


def _quantile_rows(report: dict[str, Any], *, net: bool) -> list[list[str]]:
    rows = []
    suffix = "net_" if net else ""
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            values = phase[f"{suffix}quantile_ann_return"] or [None] * N_GROUPS
            cells = [
                _cell(phase, f"{suffix}quantile_ann_return", _num(v, 1, pct=True)) if net else _num(v, 1, pct=True)
                for v in values
            ]
            rows.append([exp["label"], str(phase["offset_hours"]), *cells, _yes_no(phase[f"{suffix}quantile_monotonic"])])
    return rows


def _stress_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            sharpes = phase["stress_net_sharpe"]
            rows.append(
                [exp["label"], str(phase["offset_hours"])]
                + [_cell(phase, "stress", _num(sharpes.get(f"{cost:.4f}"), 2)) for cost in STRESS_COSTS]
                + [str(phase["n_no_rebalance"] if phase["n_no_rebalance"] is not None else "-")]
            )
    return rows


def _ic_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            fold = phase["fold_net_rank_ic"] or {}
            rows.append(
                [
                    exp["label"],
                    str(phase["offset_hours"]),
                    _cell(phase, "net_rank_ic", _num(phase["net_ic_t_stat"], 2)),
                    _num(phase["net_ic_positive_rate"], 1, pct=True),
                    _num(phase["price_ic_t_stat"], 2),
                    _num(phase["price_ic_positive_rate"], 1, pct=True),
                    str(fold.get("n_folds", "-")),
                    _num(fold.get("mean")),
                    _num(fold.get("median")),
                    _num(fold.get("positive_rate"), 1, pct=True),
                ]
            )
    return rows


# --------------------------------------------------------------------------------------
# 阶段三对比矩阵的排版
# --------------------------------------------------------------------------------------
def _exposure_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            rows.append(
                [
                    exp["label"],
                    f"`{exp['run_id']}`",
                    str(phase["offset_hours"]),
                    _cell(phase, "realized_btc_beta", _num(phase.get("realized_btc_beta"), 3)),
                    _cell(phase, "realized_btc_beta", _num(phase.get("btc_daily_return_correlation"), 3)),  # 与 beta 同一次补算
                    str(phase.get("n_btc_days") or "-"),
                ]
            )
    return rows


def _years(report: dict[str, Any]) -> list[int]:
    return sorted(
        {row["year"] for exp in report["experiments"] for phase in exp["phases"].values() for row in phase.get("yearly") or []}
    )


def _year_label(report: dict[str, Any], year: int) -> str:
    """样本外首尾两年只含区间内的月份：``2023-12``、``2026-01~11``。"""
    starts = [datetime.fromisoformat(p["oos_start"]) for exp in report["experiments"] for p in exp["phases"].values() if p.get("oos_start")]
    ends = [datetime.fromisoformat(p["oos_end"]) for exp in report["experiments"] for p in exp["phases"].values() if p.get("oos_end")]
    if not starts or not ends:
        return str(year)
    if year == min(starts).year:
        return f"{year}-{min(starts).month:02d}"
    if year == max(ends).year:
        return f"{year}-01~{max(ends).month:02d}"
    return str(year)


def _yearly_rows(report: dict[str, Any], years: list[int]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            by_year = {row["year"]: row for row in phase.get("yearly") or []}
            cells = []
            for year in years:
                row = by_year.get(year)
                cells += [_num(row[key], 3) if row else "-" for key in ("price_only_nav", "after_funding_nav", "net_nav")]
            full = math.prod(row["net_nav"] for row in by_year.values()) if by_year else None  # 各年净净值倍数连乘 = 全期
            rows.append([exp["label"], f"`{exp['run_id']}`", str(phase["offset_hours"]), *cells, _num(full, 3)])
    return rows


def _resource_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for exp in report["experiments"]:
        if info := exp.get("training"):
            rows.append(
                [
                    exp["label"],
                    f"`{exp['run_id']}`",
                    f"{info['n_parameters']:,}",
                    str(info["device"]),
                    str(info["n_folds"]),
                    f"{info['max_epochs']} / {info['patience']}",
                    _num(info["elapsed_min"], 1),
                    _num(info["peak_vram_mib"], 0),
                    info["stage1"],
                ]
            )
    return rows


def _test_window(row: dict[str, Any]) -> str:
    """折的测试窗，与各运行汇总里的写法一致（``test_end`` 不含）。汇总里是 ISO 字符串，这里转回日期再交给同一个排版函数。"""
    from .pipeline import _test_window as label  # 惰性导入：pipeline 会带起 LightGBM / sklearn

    dates = {key: datetime.fromisoformat(row[key]) for key in ("test_start", "test_end")}
    return label({**row, **dates})


FOLD_HEADER: list[str] = [
    "实验", "相位", "折", "测试窗", "训练截面", "验证截面", "Stage 1 轮数", "最优轮 / 轮数", "验证 RankIC", "样本外净 RankIC",
]
QUANTILE_MEAN_MEDIAN_HEADER: list[str] = ["实验", "相位", *[f"G{i} {name}" for i in range(1, N_GROUPS + 1) for name in ("均值", "中位数")], "单调"]
G1_HEADER: list[str] = [
    "实验", "相位", "G1 年化均值", "G1 年化中位数", "G1 均值 − 中位数", "G5 年化均值", "G5 年化中位数",
    "多空价差年化均值", "多空价差年化中位数",
]
LEG_HEADER: list[str] = ["实验", "相位", *[f"{label}累计{name}" for _, label in LEGS for name in ("价格 PnL", "资金费率付息")]]
EPOCH_HEADER: list[str] = [
    "实验", "run_id", "折数", "最佳轮分布", "最佳轮 = 1 的折数", "最佳轮中位数", "实际训练总轮数", "轮数上限 / 耐心", "早停指标", "说明",
]
DIAGNOSTIC_HEADER: list[str] = [
    "设置", "相位", "skip", "空头新开空条件", "净夏普", "净年化", "最大回撤", "累计资金费率付息",
    "空头腿累计价格 PnL", "空头腿累计资金费率付息", "多头腿累计价格 PnL",
]


def _fold_rows(report: dict[str, Any]) -> list[list[str]]:
    """逐折训练概况。训练窗口的起止不在汇总的折表里（见 ``pipeline.FOLD_HIDDEN_COLS``），所以这里列训练 / 验证截面数。

    阶段三 v2 的矩阵另带一列：早停指标在最优轮上的取值（阶段三 v1 的汇总里没有这一项，显示 ``-``）。
    """
    extra = report.get("matrix") == "phase3_v2"
    rows = []
    for exp in report["experiments"]:
        for offset, folds in (exp.get("training") or {}).get("folds", {}).items():
            for row in folds:
                rows.append(
                    [
                        exp["label"],
                        offset.removeprefix("offset_"),
                        str(row["fold"]),
                        _test_window(row),
                        f"{row['n_train_sections']:,}",
                        f"{row['n_valid_sections']:,}",
                        str(row["pretrain_epochs"] or "-"),
                        f"{row['best_epoch']} / {row['epochs_run']}",
                        _num(row["valid_rank_ic"]),
                        _num(row["test_net_rank_ic"]),
                        *([_num(row.get("valid_metric"))] if extra else []),
                    ]
                )
    return rows


def _quantile_median_rows(report: dict[str, Any]) -> list[list[str]]:
    """五分位年化收益的均值与中位数（资金费率后净收益口径，未扣成本），逐组并排。"""
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            means = phase["net_quantile_ann_return"] or [None] * N_GROUPS
            medians = phase["net_quantile_median_ann_return"] or [None] * N_GROUPS
            cells = [
                cell
                for mean, median in zip(means, medians, strict=True)
                for cell in (
                    _cell(phase, "net_quantile_ann_return", _num(mean, 1, pct=True)),
                    _cell(phase, "net_quantile_median_ann_return", _num(median, 1, pct=True)),
                )
            ]
            rows.append([exp["label"], str(phase["offset_hours"]), *cells, _yes_no(phase["net_quantile_monotonic"])])
    return rows


def _g1_rows(report: dict[str, Any]) -> list[list[str]]:
    """空头端 G1（分数最低的一组）与多空价差（G5 − G1）：均值与中位数并排。"""
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            means = phase["net_quantile_ann_return"] or [None] * N_GROUPS
            medians = phase["net_quantile_median_ann_return"] or [None] * N_GROUPS
            gap = means[0] - medians[0] if means[0] is not None and medians[0] is not None else None
            spread_median = phase.get("net_long_short_spread_median_ann_return")
            rows.append(
                [
                    exp["label"],
                    str(phase["offset_hours"]),
                    _cell(phase, "net_quantile_ann_return", _num(means[0], 1, pct=True)),
                    _cell(phase, "net_quantile_median_ann_return", _num(medians[0], 1, pct=True)),
                    _num(gap, 1, pct=True),
                    _cell(phase, "net_quantile_ann_return", _num(means[-1], 1, pct=True)),
                    _cell(phase, "net_quantile_median_ann_return", _num(medians[-1], 1, pct=True)),
                    _num(phase.get("net_long_short_spread_ann_return"), 1, pct=True),
                    _cell(phase, "net_long_short_spread_median_ann_return", _num(spread_median, 1, pct=True)),
                ]
            )
    return rows


def _leg_rows(report: dict[str, Any]) -> list[list[str]]:
    """多空分腿的累计价格 PnL 与累计资金费率付息（逐期简单加总；付息 > 0 表示净付息）。"""
    rows = []
    for exp in report["experiments"]:
        for phase in exp["phases"].values():
            legs = phase.get("legs") or {}
            cells = [_num((legs.get(side) or {}).get(name), 2, pct=True) for side, _ in LEGS for name in ("sum_price_pnl", "sum_funding_paid")]
            rows.append([exp["label"], str(phase["offset_hours"]), *cells])
    return rows


def _epoch_rows(report: dict[str, Any]) -> list[list[str]]:
    """各折最佳轮的分布（只统计一次：各相位的折表是同一批训练）。"""
    rows = []
    for exp in report["experiments"]:
        if not (info := exp.get("training")):
            continue
        spread = info["best_epoch"]
        reused = info["reused_predictions"]
        note = f"复用 `{reused['source_run_id']}` 的样本外预测，未训练" if reused else f"本次训练 {info['n_folds_trained']} / {spread['n_folds']} 折"
        rows.append(
            [
                exp["label"],
                f"`{exp['run_id']}`",
                str(spread["n_folds"]),
                " · ".join(f"第 {epoch} 轮 × {count}" for epoch, count in spread["counts"].items()) or "-",
                str(spread["n_best_epoch_1"]),
                _num(spread["median_best_epoch"], 1),
                str(spread["total_epochs_run"]),
                f"{info['max_epochs']} / {info['patience']}",
                VAL_METRIC_NAMES.get(info["val_metric"], info["val_metric"]),
                note,
            ]
        )
    return rows


def _guard_label(row: dict[str, Any]) -> str:
    """空头新开空的条件：``无``，或 funding_last 下限与 σ 百分位上限。"""
    conditions = []
    if row["short_min_funding"] is not None:
        conditions.append(f"funding_last ≥ {row['short_min_funding']:.2%}")
    if row["short_max_vol_rank"] is not None:
        conditions.append(f"σ 百分位 ≤ {row['short_max_vol_rank']:.0%}")
    return " 且 ".join(conditions) + " 才新开空" if conditions else "无"


def _diagnostic_rows(report: dict[str, Any]) -> list[list[str]]:
    rows = []
    for row in (report.get("short_guard_diagnostic") or {}).get("rows") or []:
        metrics = row["metrics"]
        legs = metrics.get("legs") or {}
        rows.append(
            [
                row["setting"],
                str(row["offset_hours"]),
                str(row["short_rank_skip"]),
                _guard_label(row),
                _num(metrics["sharpe"], 2),
                _num(metrics["ann_return"], 2, pct=True),
                _num(metrics["max_drawdown"], 2, pct=True),
                _num(metrics["sum_funding_ret"], 2, pct=True),
                _num((legs.get("short") or {}).get("sum_price_pnl"), 2, pct=True),
                _num((legs.get("short") or {}).get("sum_funding_paid"), 2, pct=True),
                _num((legs.get("long") or {}).get("sum_price_pnl"), 2, pct=True),
            ]
        )
    return rows


def _diagnostic_section(report: dict[str, Any]) -> list[str]:
    """空头毒区诊断（docs/PHASE3_V2_SPEC.md 第 3 节）：排在报告最后。没有重放结果时如实写明。"""
    info = report.get("short_guard_diagnostic") or {}
    rows = info.get("rows") or []
    settings = len({row["setting"] for row in rows}) or 4  # 规格书定义的四组；没有重放结果时也按四组命名这一节
    head = [
        "",
        f"## 空头毒区诊断：在 P3.5-Run2 样本外预测上重放 {settings} 组组合层设置（零重训）",
        "",
        "同一批样本外分数只换组合层。`skip` = 做空时跳过预测分最低的前几名：被跳过的不再新开空，已持有的在下次调仓平仓；"
        "“空头新开空条件”为 `无` 即不保护。成本、调仓周期与账本口径与正式运行完全相同（基准单边 0.08% + 真实资金费率），"
        "所以 `skip=0` 的两组就是 P3.5-Run2 与 P3.5-Run3 本身。累计资金费率付息 > 0 表示净付息；分腿的累计价格 PnL 未扣交易成本。",
        "",
    ]
    if not rows:
        return [*head, "没有重放结果：生成报告时未提供（需要本地 `outputs/p35_stf_pnl_loss/` 与面板；`--no-outputs` 时不重放）。", ""]
    return [*head, _table(DIAGNOSTIC_HEADER, _diagnostic_rows(report)), ""]


def stage3_markdown(report: dict[str, Any]) -> str:
    gate_1 = report["gate_1"]
    gate_1_line = f"Gate 1（防泄露与账务单元测试全绿）：{_flag(gate_1['status'])}"
    if gate_1["note"]:
        gate_1_line += f"（{gate_1['note']}）"
    if gate_1["status"] == "unknown":
        gate_1_line += "——生成报告时未提供 pytest 结果（``--gate1`` / ``--gate1-note``）"
    years = _years(report)
    labels = [_year_label(report, year) for year in years]
    resources, folds = _resource_rows(report), _fold_rows(report)
    v2 = report.get("matrix") == "phase3_v2"  # 阶段三 v2 的矩阵：在阶段三的排版上多出几张表
    if v2:  # 没有阶段一基线：对比对象是阶段三 v1 的两次运行与 P3.5 的三次运行
        subjects = [
            "- 对比对象：Exp E（阶段一最优：LightGBM 18 因子，24H + inv_vol + EMA α=0.5）与阶段三 v1 的 P3-Run1 / P3-Run2 按规格"
            "不重跑；P3.5-Run1 / Run2 / Run3 的 Crypto-STF 模型只输出 `(timestamp, symbol, score)`，从组合到账本与阶段一共用"
            "同一套裁判层（`inv_vol`、`enter_k=10 / exit_k=20`、`EMA α=0.5`、基准单边 0.08%）。P3.5-Run3 不训练：复用 "
            "P3.5-Run2 的样本外预测，只把组合层换成带双空头保护的版本。",
            "- Gate 2 口径：六个实验的训练目标都是资金费率后净收益，按 `net_fwd_ret` 判定。Gate 3 = 净夏普 ≥ 1.5、"
            "最大回撤 ≤ 20%、各相位正夏普且趋势一致。",
            "- 裁判层口径提示：P3.5 的三次运行使用修复 `cap_weights()` 多币触顶重分配之后的裁判层；Exp E 与 P3-Run1 / P3-Run2 "
            "的入库汇总生成于修复之前、按规格不重跑。修复只改变单币权重触顶的那些截面（影响量级见 `PROGRESS.md`）。",
            f"- 带 {MARK} 的数值取自本地 `outputs/<run_id>/` 的落盘明细补算（该次运行的汇总文件里没有这一项），没有明细时显示 `-`。"
            "Exp E 的汇总生成于新增五分位中位数之前：这一项按它的样本外预测补算。",
        ]
    else:
        subjects = [
            "- 对比对象：阶段一基线（8H、价格口径标签）与 Exp E（阶段一最优：LightGBM 18 因子，24H + inv_vol + EMA α=0.5）按规格"
            "不重跑；P3-Run1 / P3-Run2 的 Crypto-STF 模型只输出 `(timestamp, symbol, score)`，从组合到账本与阶段一共用同一套"
            "裁判层（`inv_vol`、`enter_k=10 / exit_k=20`、`EMA α=0.5`、基准单边 0.08%）。",
            "- Gate 2 口径：基线按标的收益 `fwd_ret`（v1 的判定）；Exp E 与 P3-Run1 / Run2 的训练目标是资金费率后净收益，按 "
            "`net_fwd_ret` 判定。Gate 3 = 净夏普 ≥ 1.5、最大回撤 ≤ 20%、各相位正夏普且趋势一致。",
            f"- 带 {MARK} 的数值取自本地 `outputs/<run_id>/` 的落盘明细补算（该次运行的汇总文件里没有这一项），没有明细时显示 `-`。"
            "`realized_btc_beta` 是后来加进报告的指标：基线与 Exp E 的汇总里没有，按逐期账本 + 本地面板的 BTC 开盘价补算。",
        ]
    parts = [
        f"# {report['title']}",
        "",
        f"- 生成时间：{report['created_at']:%Y-%m-%d %H:%M} UTC；数据来源：`{report['reports_dir']}` 下各实验的 `summary.json`。",
        f"- {gate_1_line}。",
        "- 口径：标的年化 = 不含资金费率与成本；扣资金费率后 = 再扣真实资金费率；净年化 / 净夏普 / 最大回撤 = 再扣单边 0.08% 成本"
        "（基准档，按漂移权重计换手）。累计资金费率付息 > 0 表示净付息，累计摩擦成本为负贡献，均为逐期简单加总；"
        "日均换手 = 每期双边权重变动之和 × 每天期数；盈亏平衡单边成本 = 令净收益为零的单边成本。",
        *subjects,
        "",
        "## 主对比表（实验 × 相位）",
        "",
        _table(MAIN_HEADER, _main_rows(report)),
        "",
        "## 市场暴露：样本外组合日收益对 BTC 日收益（基准成本档）",
        "",
        "`realized BTC beta` = 样本外组合日收益对 BTC 日收益的 OLS 回归斜率，用来检验策略是否真正脱离“做空高波山寨 Beta”。",
        "",
        _table(
            ["实验", "run_id", "相位", "realized BTC beta", "与 BTC 日收益相关系数", "参与回归的交易日数"],
            _exposure_rows(report),
        ),
        "",
        "## 分年度净值倍数（标的 / 扣资金费率后 / 再扣单边 0.08% 成本）",
        "",
        "首尾两年只含样本外区间内的月份；全期净净值 = 各年净净值倍数的连乘。",
        "",
        _table(
            ["实验", "run_id", "相位", *[f"{label} {name}" for label in labels for name in ("标的", "扣资金费率后", "净")], "全期净净值"],
            _yearly_rows(report, years),
        ),
        "",
        "## 验收判定明细",
        "",
        _table(
            ["实验", "run_id", "Gate 2 的收益口径", *[label for _, label in GATE_LABELS], "Gate 2", "Gate 3"],
            _gate_rows(report),
        ),
        "",
        "## 五组分层年化收益（按样本外分数升序分组，第 5 组分数最高；资金费率后净收益口径，未扣成本）",
        "",
        _table(["实验", "相位", *[f"G{i}" for i in range(1, N_GROUPS + 1)], "单调"], _quantile_rows(report, net=True)),
    ]
    if v2:
        parts += [
            "",
            "## 五分位年化收益：均值 vs 中位数（资金费率后净收益口径，未扣成本）",
            "",
            "均值受少数极端合约影响大，中位数不受：同一组的均值明显高于中位数，说明少数大涨的合约（对空头一侧即被轧空）把均值拉高了。",
            "",
            _table(QUANTILE_MEAN_MEDIAN_HEADER, _quantile_median_rows(report)),
            "",
            "## 空头端 G1 与多空价差：均值 vs 中位数",
            "",
            "G1 = 分数最低的一组（做空候选端）；多空价差 = G5 − G1 的逐期收益差。",
            "",
            _table(G1_HEADER, _g1_rows(report)),
            "",
            "## 多空分腿：累计价格 PnL 与资金费率付息（逐期简单加总，未扣交易成本）",
            "",
            _table(LEG_HEADER, _leg_rows(report)),
        ]
    parts += [
        "",
        "## 成本压力测试（扣真实资金费率后的净夏普）与未调仓截面数",
        "",
        _table(["实验", "相位", *[f"{cost:.2%}" for cost in STRESS_COSTS], "未调仓截面"], _stress_rows(report)),
        "",
        "## RankIC 细节与逐折汇总（阶段一每月一折、阶段三每季度一折；净收益口径）",
        "",
        _table(
            ["实验", "相位", "净 IC t", "净 IC>0", "价格 IC t", "价格 IC>0", "折数", "折均值", "折中位数", "正折占比"],
            _ic_rows(report),
        ),
    ]
    if resources:  # 只有阶段三的运行汇总带训练信息
        parts += [
            "",
            "## 阶段三训练概况（每折可选 Stage 1 → Stage 2；早停指标见“各折最佳 Epoch 分布”一节）"
            if v2
            else "## 阶段三训练概况（每折可选 Stage 1 → Stage 2，按验证集 24H 净 RankIC 早停）",
            "",
            _table(
                ["实验", "run_id", "参数量", "设备", "折数", "轮数上限 / 耐心", "总用时（分钟）", "显存峰值 (MiB)", "Stage 1 预训练"],
                resources,
            ),
            "",
            _table([*FOLD_HEADER, *(["验证集早停指标"] if v2 else [])], folds),
        ]
        if v2:
            parts += [
                "",
                "## 各折最佳 Epoch 分布（确认 1-Epoch 瞬时过拟合是否缓解）",
                "",
                "最佳轮 = 早停指标最高的那一轮。“最佳轮 = 1 的折数”越多，说明越多折在第一轮之后就不再有可泛化的改进；"
                "各相位的折表是同一批训练，这里只统计一次。",
                "",
                _table(EPOCH_HEADER, _epoch_rows(report)),
            ]
        else:
            parts.append("")
    if v2:
        parts += _diagnostic_section(report)
    return "\n".join(parts)


def comparison_markdown(report: dict[str, Any]) -> str:
    if report.get("matrix") in ("phase3", "phase3_v2"):  # 阶段三的对比矩阵有自己的排版；阶段一的报告保持原样
        return stage3_markdown(report)
    gate_1 = report["gate_1"]
    gate_1_line = f"Gate 1（防泄露与账务单元测试全绿）：{_flag(gate_1['status'])}"
    if gate_1["note"]:
        gate_1_line += f"（{gate_1['note']}）"
    if gate_1["status"] == "unknown":
        gate_1_line += "——生成报告时未提供 pytest 结果（``--gate1`` / ``--gate1-note``）"
    parts = [
        "# 阶段一 v2 受控消融横向对比（基线对照 + Exp A~E）",
        "",
        f"- 生成时间：{report['created_at']:%Y-%m-%d %H:%M} UTC；数据来源：`{report['reports_dir']}` 下各实验的 `summary.json`。",
        f"- {gate_1_line}。",
        "- 口径：标的年化 = 不含资金费率与成本；扣资金费率后 = 再扣真实资金费率；净年化 / 净夏普 / 最大回撤 = 再扣单边 0.08% 成本"
        "（基准档，按漂移权重计换手）。累计资金费率付息 > 0 表示净付息，累计摩擦成本为负贡献，均为逐期简单加总；"
        "日均换手 = 每期双边权重变动之和 × 每天期数；盈亏平衡单边成本 = 令净收益为零的单边成本。",
        "- Gate 2 口径：基线按标的收益 `fwd_ret`（v1 的判定）；Exp A~E 的训练目标是资金费率后净收益，按 `net_fwd_ret` 判定。"
        "Gate 3 = 净夏普 ≥ 1.5、最大回撤 ≤ 20%、各相位正夏普且趋势一致。",
        f"- 带 {MARK} 的数值取自本地 `outputs/<run_id>/` 的落盘明细补算（该次运行的汇总文件里没有这一项），没有明细时显示 `-`。",
        "",
        "## 主对比表（实验 × 相位）",
        "",
        _table(MAIN_HEADER, _main_rows(report)),
        "",
        "## 验收判定明细",
        "",
        _table(
            ["实验", "run_id", "Gate 2 的收益口径", *[label for _, label in GATE_LABELS], "Gate 2", "Gate 3"],
            _gate_rows(report),
        ),
        "",
        "## 五组分层年化收益（按样本外分数升序分组，第 5 组分数最高；未扣成本）",
        "",
        "标的收益口径 `fwd_ret`：",
        "",
        _table(["实验", "相位", *[f"G{i}" for i in range(1, N_GROUPS + 1)], "单调"], _quantile_rows(report, net=False)),
        "",
        "资金费率后净收益口径 `net_fwd_ret`：",
        "",
        _table(["实验", "相位", *[f"G{i}" for i in range(1, N_GROUPS + 1)], "单调"], _quantile_rows(report, net=True)),
        "",
        "## 成本压力测试（扣真实资金费率后的净夏普）与未调仓截面数",
        "",
        _table(["实验", "相位", *[f"{cost:.2%}" for cost in STRESS_COSTS], "未调仓截面"], _stress_rows(report)),
        "",
        "## RankIC 细节与逐折汇总（每个测试月一折，净收益口径）",
        "",
        _table(
            ["实验", "相位", "净 IC t", "净 IC>0", "价格 IC t", "价格 IC>0", "折数", "折均值", "折中位数", "正折占比"],
            _ic_rows(report),
        ),
        "",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(value) for value in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    return obj


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写 ``comparison.json`` 与 ``comparison.md``（内容与 :func:`comparison_markdown` 一致），返回输出目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Markdown 用原始对象渲染（时间戳保留为 datetime），JSON 先转成可序列化的基本类型；两者来自同一份数据
    (out_dir / "comparison.json").write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "comparison.md").write_text(comparison_markdown(report), encoding="utf-8")
    return out_dir
