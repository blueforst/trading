"""受控消融实验的横向对比（docs/PHASE1_V2_SPEC.md 第 3 节）。脚本入口见 ``scripts/compare_runs.py``。

读取 ``reports/<run_id>/summary.json``（阶段一基线 ``phase1_baseline_v1`` + Exp A~E 共 6 个实验），生成统一口径的
横向对比报告 ``comparison.md`` / ``comparison.json``。本模块只做汇总与排版：不重跑任何实验、不重算回测、不做调参。

* 阶段一基线的汇总（v1 格式）里没有净收益口径的 RankIC / 五组分层，也没有成本压力测试表。该次运行按规格不重跑，
  所以这几项在本地还留有其不入库明细（``outputs/<run_id>/``）时据其补算，并在报告里用 † 标明；明细不在时显示 ``-``。
* Gate 1（防泄露与账务单元测试全绿）由 pytest 判定，汇总文件里没有，只能由调用方通过命令行如实告知；
  Gate 2 / Gate 3 取自各实验汇总里的验收判定。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from .judge import metrics as mt

REPORT_FILES: tuple[str, ...] = ("comparison.md", "comparison.json")
GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")
STRESS_COSTS: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
LOW_COST = 0.0005  # “0.05% 成本档净夏普”
N_GROUPS = 5
MARK = "†"  # 取自本地 outputs/ 明细补算的数值
SUPPLEMENTED_KEYS: tuple[str, ...] = ("net_rank_ic", "net_quantile_ann_return", "net_quantile_monotonic", "stress")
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


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("phase1_baseline_v1", "基线对照", "—（阶段一基线，不重跑）"),
    Experiment("p1v2_expA_net_label_8h", "Exp A", "训练目标改为资金费率后净收益"),
    Experiment("p1v2_expB_net_invvol_8h", "Exp B", "A + 反波动率加权 + 缓冲带 exit_k=20"),
    Experiment("p1v2_expC_net_24h", "Exp C", "B + 调仓与持有期降频到 24H（隔离期 48h）"),
    Experiment("p1v2_expD_net_24h_fguard", "Exp D", "C + 空头极端负费率保护（-0.05%）"),
    Experiment("p1v2_expE_net_24h_ema", "Exp E", "C + 信号 EMA 平滑（α=0.5）"),
)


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
        "embargo_hours": (resolved.get("splitter") or {}).get("embargo_hours"),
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


def load_experiment(exp: Experiment, reports_dir: Path, outputs_dir: Path | None, gate_1: str) -> dict[str, Any]:
    """读取一个实验的汇总（必需）与配置快照（可选），逐相位整理对比指标。"""
    summary_path = reports_dir / exp.run_id / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"缺少实验汇总: {summary_path}（该实验尚未运行，或 run_id 不符）")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    resolved: dict[str, Any] = {}
    snapshot_path = reports_dir / exp.run_id / "config_snapshot.yaml"
    if snapshot_path.exists():
        resolved = (yaml.safe_load(snapshot_path.read_text(encoding="utf-8")) or {}).get("resolved") or {}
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
        "summary_path": str(summary_path),
    }


def build_report(
    reports_dir: Path, outputs_dir: Path | None, *, gate_1: str = "unknown", gate_1_note: str = ""
) -> dict[str, Any]:
    """6 个实验的横向对比（见 :data:`EXPERIMENTS`）。任何一个实验的汇总缺失都会报错。"""
    if gate_1 not in GATE_1_STATUSES:
        raise ValueError(f"gate_1 必须是 {GATE_1_STATUSES} 之一，得到 {gate_1!r}")
    return {
        "created_at": datetime.now(timezone.utc),
        "reports_dir": str(reports_dir),
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "experiments": [load_experiment(exp, reports_dir, outputs_dir, gate_1) for exp in EXPERIMENTS],
    }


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


def comparison_markdown(report: dict[str, Any]) -> str:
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
