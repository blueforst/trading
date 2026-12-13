"""【独立 AI 线 · 报告渲染】单场汇总、样本盘点与横向对比共用的小节模型和格式化工具。

分支隔离（``src/indep_ai`` 不得导入 ``src/carry``），所以这里独立实现一份与 ``src/carry/report.py`` 同构的渲染函数；
本模块不含任何计算口径，只负责把已经算好的汇总排成终端表格与 Markdown。
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rich.console import Console
from rich.table import Table

from ..config import UTC


@dataclass(frozen=True)
class Section:
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


DASH = "-"


def make_console() -> Console:
    """终端汇总用的输出对象：输出被重定向时按 220 列排版；终端编码不了的字符用 ``?`` 代替而不是抛异常。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    console = Console()
    if not console.is_terminal:
        console.width = 220
    return console


def blank(value: Any) -> bool:
    """None / NaN / Inf 一律视为缺失。"""
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def fmt(value: Any, digits: int = 4, *, pct: bool = False, dash: str = DASH) -> str:
    """数值 → 定宽文本；缺失记作 ``dash``。"""
    if blank(value):
        return dash
    return f"{value:.{digits}%}" if pct else f"{value:.{digits}f}"


def pct(value: Any, digits: int = 2) -> str:
    return fmt(value, digits, pct=True)


def mult(value: Any, digits: int = 4) -> str:
    """倍数：``1.6648x``。"""
    text = fmt(value, digits)
    return f"{text}x" if text != DASH else text


def span(stats: dict[str, Any] | None, render, key: str = "median") -> str:
    """``中位 [最小, 最大]``：``stats`` 须有 ``median`` / ``min`` / ``max``（或由 ``key`` 指定中位口径）。"""
    if not stats or blank(stats.get(key)):
        return DASH
    return f"{render(stats[key])} [{render(stats['min'])}, {render(stats['max'])}]"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def markdown_report(header: Sequence[str], sections: Sequence[Section]) -> str:
    parts = list(header)
    for section in sections:
        parts += ["", f"## {section.title}", ""]
        if section.note:
            parts += [section.note, ""]
        if section.rows:
            parts.append(md_table(section.header, section.rows))
    parts.append("")
    return "\n".join(parts)


def rich_tables(sections: Sequence[Section]) -> list[Table]:
    tables: list[Table] = []
    for section in sections:
        table = Table(title=section.title, box=None)
        for name in section.header:
            table.add_column(name, justify="right")
        if section.note:
            table.caption = section.note
        for row in section.rows:
            table.add_row(*row)
        tables.append(table)
    return tables


def jsonable(obj: Any) -> Any:
    """汇总字典 → 可直接 ``json.dumps`` 的结构（NaN / Inf 记 null，时间记 ISO 串，集合与 numpy 标量转内置类型）。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def yamlable(obj: Any) -> Any:
    """汇总字典 / 参数 → 可直接 ``yaml.safe_dump`` 的结构：路径记字符串，集合排序，NaN / Inf 记 null。"""
    if isinstance(obj, dict):
        return {str(k): yamlable(v) for k, v in obj.items()}
    if isinstance(obj, (frozenset, set)):
        return yamlable(sorted(obj, key=repr))
    if isinstance(obj, (list, tuple)):
        return [yamlable(v) for v in obj]
    if isinstance(obj, np.generic):
        return yamlable(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    return obj


def clock(value: Any) -> str:
    """ISO 时间串或 datetime → ``YYYY-MM-DD HH:MM``。"""
    iso = value.isoformat() if hasattr(value, "isoformat") else str(value)
    return iso[:16].replace("T", " ")


# --------------------------------------------------------------------------------------
# 窗口标注（阶段八 P0-05；与分支一 / 支柱 B / 支柱 C / 组合层各份实现同一口径）
# --------------------------------------------------------------------------------------
RESEARCH_WINDOW_START = datetime(2023, 12, 1, tzinfo=UTC)  # 历史研究对照窗，自阶段八起在报告抬头注明
RESEARCH_WINDOW_END = datetime(2026, 11, 30, 23, tzinfo=UTC)
RESEARCH_WINDOW_FROM_PHASE = 8  # run_id 按仓库约定形如 p8_*、p9_* …（样本盘点是 phase9_*），取其中的阶段号
RESEARCH_WINDOW_NOTE = (
    "历史研究对照窗（P0-05：2023-12 ~ 2026-11 已被前七阶段反复检视，不再视为未见样本外；本报告的结论只是研究对照，"
    "假说的最终裁决留待 2026-12 之后的新增前向数据）"
)


def research_window_note(summary: dict[str, Any]) -> str | None:
    """阶段八及以后的正式运行，样本外窗口碰到「历史研究对照窗」时，返回报告抬头用的窗口性质说明。

    冒烟（合成行情）、更早阶段的运行与完全落在对照窗之后的窗口返回 None。只影响 Markdown 报告的抬头：汇总 JSON 与任何计算都不变。
    ``run_id`` 取阶段号：形如 ``p9_*``，或样本盘点的 ``phase9_sample_inventory``。
    """
    if summary.get("smoke"):
        return None
    phase = re.match(r"(?:p|phase)(\d+)_", str(summary.get("run_id") or ""))
    if phase is None or int(phase.group(1)) < RESEARCH_WINDOW_FROM_PHASE:
        return None
    start = datetime.fromisoformat(str(summary["window"]["oos_start"]))
    end = datetime.fromisoformat(str(summary["window"]["oos_end"]))
    return RESEARCH_WINDOW_NOTE if start <= RESEARCH_WINDOW_END and end >= RESEARCH_WINDOW_START else None


# --------------------------------------------------------------------------------------
# 单场汇总（3 种子：中位种子 + [min, max] 区间）
# --------------------------------------------------------------------------------------
STAGE_P9 = "阶段九独立 AI 线首轮"  # 没有 summary["stage"] 的运行（阶段九入库汇总与全部冒烟）
RENDER = {"pct": pct, "num": lambda value: fmt(value, 2), "num3": lambda value: fmt(value, 3), "int": lambda value: fmt(value, 0)}
METRIC_ROWS: tuple[tuple[str, str, str], ...] = (
    ("total_return", "总收益", "pct"), ("ann_return", "净年化", "pct"), ("ann_vol", "年化波动", "pct"), ("sharpe", "净夏普", "num"),
    ("sortino", "索提诺", "num"), ("max_drawdown", "日线最大回撤", "pct"), ("max_drawdown_hourly", "小时级最大回撤", "pct"),
    ("calmar", "Calmar", "num"), ("win_rate", "日胜率", "pct"), ("worst_quarter", "最差季度", "pct"), ("worst_month", "最差月份", "pct"),
)
PNL_ROWS: tuple[tuple[str, str, str], ...] = (
    ("sum_price_pnl", "Σ价格损益", "pct"), ("sum_funding", "Σ资金费收支（+ 为收入）", "pct"), ("sum_fees", "Σ费用", "pct"),
)
LEVEL_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker（常规 0.03% / 强平 0.08%）"}
SPLIT_LABELS: tuple[tuple[str, str], ...] = (("fit", "拟合"), ("val", "验证"), ("test", "测试"))
REMOVED_LABELS: tuple[tuple[str, str], ...] = (
    ("removed_listing", "历史不足 180 天"), ("removed_missing", "缺线超标（月初）"), ("removed_adv", "成交额不足 5,000 万"),
    ("removed_rank", "名次不够 Top-20"), ("removed_no_candidate", "没有候选"), ("removed_window_invalid", "缺线超标（入窗不合格）"),
    ("removed_label_missing", "标签缺失"), ("removed_purge", "24h 跨界隔离"),
)


def _level_stats(aggregate: dict[str, Any], tag: str, group: str, key: str) -> dict[str, Any] | None:
    return ((aggregate.get("levels") or {}).get(tag) or {}).get(group, {}).get(key)


def summary_sections(summary: dict[str, Any]) -> tuple[Section, ...]:
    """单场汇总的全部小节（终端表格与 Markdown 共用）。"""
    base = summary["cost"]["base_tag"]
    aggregate, runs = summary["aggregate"], summary["runs"]
    seed = summary["median_seed"]
    base_run = runs[str(seed)]["levels"][base]
    sections: list[Section] = []
    rows = [(label, RENDER[kind](base_run["metrics"][key]), span(_level_stats(aggregate, base, "metrics", key), RENDER[kind]))
            for key, label, kind in (*METRIC_ROWS, ("n_days", "交易日数", "int"), ("realized_btc_beta", "realized BTC beta", "num3"),
                                     ("btc_daily_return_correlation", "BTC 日收益相关系数", "num3"))]
    rows += [(label, RENDER[kind](base_run["pnl"][key]), span(_level_stats(aggregate, base, "pnl", key), RENDER[kind])) for key, label, kind in PNL_ROWS]
    rows.append(("月均单边换手", pct(base_run["turnover"]["monthly_one_way_turnover"]),
                 span(_level_stats(aggregate, base, "turnover", "monthly_one_way_turnover"), pct)))
    rows += _mapping_rows(summary, base_run)
    sections.append(Section(
        f"样本外表现（统一交易映射，基准成本档 + 真实资金费率；第 2 列是中位种子 {seed} 自己的取值，第 3 列是 3 个种子的中位数与 [min, max]）",
        ("指标", f"中位种子 {seed}", "3 种子中位数 [min, max]"), tuple(rows),
        note="净夏普在日权益序列（UTC 每日 23:00）上按 365 天年化；小时级最大回撤按逐小时权益（含初始权益点）计算。"
        "换手 = 成交的订单名义（单边，初始净值单位）/ 月数。",
    ))
    sections.append(Section(
        "成本压力测试（每档都完整独立重放一条账本；每格：3 种子中位数 [min, max]）",
        ("档位", "永续单边", "缺线强平", "净夏普", "净年化", "日线最大回撤", "小时级最大回撤", "月均单边换手", "Σ费用"),
        tuple(
            (LEVEL_LABELS.get(tag, tag), pct(summary["cost"]["levels"][tag]["fee_one_way"], 4), pct(summary["cost"]["levels"][tag]["taker_one_way"], 4),
             span(_level_stats(aggregate, tag, "metrics", "sharpe"), RENDER["num"]), span(_level_stats(aggregate, tag, "metrics", "ann_return"), pct),
             span(_level_stats(aggregate, tag, "metrics", "max_drawdown"), pct),
             span(_level_stats(aggregate, tag, "metrics", "max_drawdown_hourly"), pct),
             span(_level_stats(aggregate, tag, "turnover", "monthly_one_way_turnover"), pct),
             span(_level_stats(aggregate, tag, "pnl", "sum_fees"), pct))
            for tag in summary["cost"]["order"]
        ),
        note="四档永续单边的缺线强平费率与常规调仓相同；Maker 专项档常规调仓 0.03%、缺线强平 0.08%（Taker）。各档均已扣除真实资金费率。",
    ))
    sections.append(Section(
        "6 相位日频敏感性（基准成本档；同一份样本外预测，只在每天固定的一个 UTC 小时决策）",
        ("决策 UTC 小时", "净夏普", "净年化", "日线最大回撤", "小时级最大回撤", "交易日数"),
        tuple(
            (f"{int(hour):02d}:00", span(_phase_stats(aggregate, hour, "sharpe"), RENDER["num"]), span(_phase_stats(aggregate, hour, "ann_return"), pct),
             span(_phase_stats(aggregate, hour, "max_drawdown"), pct), span(_phase_stats(aggregate, hour, "max_drawdown_hourly"), pct),
             str(runs[str(seed)]["phases"][hour]["metrics"]["n_days"]))
            for hour in summary["phase_order"]
        ),
        note=_phase_note(summary),
    ))
    sections.append(Section(
        "分年度净值倍数（基准成本档；每格：3 种子中位数 [min, max]）",
        ("区间", "天数", "净值倍数"), tuple(
            (row["period"], str(row["n_days"]), span(row["nav"], mult)) for row in aggregate["yearly"]
        ),
    ))
    diagnostics = aggregate["diagnostics"]
    global_ic = runs[str(seed)]["diagnostics"]["global"]
    sections.append(Section(
        "预测诊断（全部样本外拼接，未截断的真实标签；第 2 列是中位种子，第 3 列是 3 种子中位数 [min, max]）",
        ("指标", f"中位种子 {seed}", "3 种子中位数 [min, max]"), tuple([
            ("4H 截面数（至少 1 个标签与预测都有效的配对）", str(global_ic["n_sections"]), "-"),
            ("其中 IC 有定义的截面数（截面内有差异）", str(global_ic["rank_ic"]["n_periods"]), "-"),
            ("RankIC（逐截面 Spearman 的均值）", fmt(global_ic["rank_ic"]["mean_rank_ic"], 4), span(diagnostics["mean_rank_ic"], lambda v: fmt(v, 4))),
            ("ICIR（逐截面）", fmt(global_ic["rank_ic"]["icir"], 3), span(diagnostics["icir"], lambda v: fmt(v, 3))),
            ("IC t 统计量", fmt(global_ic["rank_ic"]["ic_t_stat"], 2), span(diagnostics["ic_t_stat"], lambda v: fmt(v, 2))),
            ("IC 为正的截面占比", pct(global_ic["rank_ic"]["ic_positive_rate"], 1), span(diagnostics["ic_positive_rate"], lambda v: pct(v, 1))),
            ("RMSE" if "rank_ic_residual" not in global_ic else "RMSE（对绝对标签）",
             pct(global_ic["rmse"], 3), span(diagnostics["rmse"], lambda v: pct(v, 3))),
        ] + _residual_rows(global_ic, diagnostics)),
    ))
    sections.extend(_fold_sections(summary))
    sections.append(Section(
        "单币集中度与冲击日（基准成本档；第 2 列是中位种子，第 3 列是 3 种子中位数 [min, max]）",
        ("指标", f"中位种子 {seed}", "3 种子中位数 [min, max]"), (
            ("有过盈亏的合约数", str(base_run["concentration"]["n_symbols"]), "-"),
            ("净损益为正的种子数（右侧的占比只在这些种子上计算）", f"{_positive_net(runs, base)} / {len(runs)}", "-"),
            ("Top-1 贡献币种 / 占全部净损益", _top_coin(base_run, 1), span(_level_stats(aggregate, base, "concentration", "top1_share_of_net"), pct)),
            ("Top-3 贡献币种 / 占全部净损益", _top_coin(base_run, 3), span(_level_stats(aggregate, base, "concentration", "top3_share_of_net"), pct)),
            ("冲击日门槛（日收益 95% 分位）", pct(base_run["shock"]["threshold_return"], 2), "-"),
            ("剔除最赚钱 2 个冲击后的剩余净夏普", fmt(base_run["shock"]["leave_sharpe"], 2), span(_level_stats(aggregate, base, "shock", "leave_sharpe"), RENDER["num"])),
            ("剔除单日收益最高的 2 天后的净夏普", fmt(base_run["shock"]["leave_best_days_sharpe"], 2), span(_level_stats(aggregate, base, "shock", "leave_best_days_sharpe"), RENDER["num"])),
        ),
        note="冲击日 = 日净收益落在全样本最高 5% 的日子；相邻（自然日连续）的冲击日聚成一个冲击，按簇内复利收益排序。"
        "净损益合计不为正时占比记 -。",
    ))
    sections.append(Section(
        "账本核对与执行统计（基准成本档；3 个种子的范围）",
        ("项目", "取值"), (
            ("期末净值 − 初始净值 − (Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动) 的最大绝对误差", _max_text(runs, "identity_error", tag=base)),
            (f"{(summary.get('mapping') or {}).get('decision_hours', 4)}H 决策点数 / 发出指令 / 成交",
             _count_text(runs, ("n_decisions", "n_orders", "n_fills"), tag=base)),
            ("缺线强平次数 / 退池平仓次数 / 顺延成交的小时数", _count_text(runs, ("n_stale_closes", "n_exit_pool", "n_deferred"), tag=base)),
            ("决策时点目标杠杆最高 / 盯市名义杠杆最高", _max_text(runs, "max_target_leverage", "max_mtm_leverage", digits=4, tag=base)),
            ("期末未平仓合约数", _count_text(runs, ("n_open_end",), tag=base)),
        ),
        note="发出指令包含两类最终没有成交的指令：缺线顺延期间被同一合约的新指令取代，以及持仓因缺线超过 24h 被强平后作废的指令；"
        "成交只计指令成交，缺线强平另计。",
    ))
    return tuple(sections)


def _phase_stats(aggregate: dict[str, Any], hour: str, key: str) -> dict[str, Any] | None:
    return aggregate["phases"][hour]["metrics"][key]


def _phase_note(summary: dict[str, Any]) -> str:
    if (summary.get("mapping") or {}).get("decision_hours") == 24:
        return (
            "每格：3 种子中位数 [min, max]。主回测每天只在 00:00 UTC 决策一次（即 00:00 相位），本表把这一个决策时点平移到每天固定的"
            "另一个 UTC 小时；各相位的净夏普差异越大，结果对决策时点的选择越敏感。"
        )
    return "每格：3 种子中位数 [min, max]。4H 决策共 6 个相位，相邻相位的净夏普差异越大，结果对决策时点的重叠方式越敏感。"


def _residual_rows(global_ic: dict[str, Any], diagnostics: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``cs_residual`` 的两行：对残差标签的 RankIC（按单时点排序与对绝对收益的 RankIC 逐位相等）与 RMSE；``absolute`` 模式为空。"""
    if "rank_ic_residual" not in global_ic:
        return []
    return [
        ("RankIC（对残差标签；残差只在一个时间戳内减同一个常数，按单时点排序与上面的 RankIC 逐位相等）",
         fmt(global_ic["rank_ic_residual"]["mean_rank_ic"], 4), span(diagnostics.get("mean_rank_ic_residual"), lambda v: fmt(v, 4))),
        ("RMSE（对残差标签）", pct(global_ic["rmse_residual"], 3), span(diagnostics.get("rmse_residual"), lambda v: pct(v, 3))),
    ]


def _fold_error_cells(fold: dict[str, Any]) -> tuple[str, ...]:
    """逐折诊断表里 RMSE 一侧的格子：``absolute`` 只有对绝对标签的 RMSE，``cs_residual`` 另带残差 RankIC 与残差 RMSE。"""
    absolute = pct(fold["rmse"], 3)
    if "rank_ic_residual" not in fold:
        return (absolute,)
    return (fmt(fold["rank_ic_residual"], 4), absolute, pct(fold["rmse_residual"], 3))


def _mapping_rows(summary: dict[str, Any], base_run: dict[str, Any]) -> list[tuple[str, str, str]]:
    """阶段十映射开启的运行在主表里多出的三行：盯市杠杆、约束后净敞口、组合波动缩放。开关全关（没有 ``mapping`` 段）时为空。"""
    mapping = summary.get("mapping")
    if not mapping:
        return []
    aggregate = summary["aggregate"]
    rows = [(
        "盯市名义杠杆最高（逐小时 Σ abs(持仓 × 最新价) / 权益）", fmt(base_run["max_mtm_leverage"], 4),
        span(_level_stats(aggregate, summary["cost"]["base_tag"], "risk", "max_mtm_leverage"), lambda value: fmt(value, 4)),
    )]
    if mapping.get("net_exposure_cap") is not None:
        rows.append((
            f"约束后净敞口绝对值最高（Σ 多 − Σ 空；上限 {mapping['net_exposure_cap']:.2f}）", fmt(base_run.get("max_net_exposure"), 4),
            span(_level_stats(aggregate, summary["cost"]["base_tag"], "risk", "max_net_exposure"), lambda value: fmt(value, 4)),
        ))
    if mapping.get("portfolio_vol_target_ann") is not None:
        scale = base_run.get("vol_scale") or {}
        middle = (
            f"{fmt(scale.get('min'), 4)} / {fmt(scale.get('median'), 4)} / {fmt(scale.get('mean'), 4)}；"
            f"{pct(scale['n_scaled'] / scale['n_decisions'], 1) if scale.get('n_decisions') else DASH}"
        )
        rows.append((
            f"组合波动缩放 s_vol：最小 / 中位 / 均值；缩放生效（s_vol < 1）的决策点占比（目标 {mapping['portfolio_vol_target_ann']:.0%}）",
            middle,
            span(_level_stats(aggregate, summary["cost"]["base_tag"], "risk", "s_vol_min"), lambda value: fmt(value, 4)) + "（各种子 s_vol 的最小值）",
        ))
    return rows


def _top_coin(run: dict[str, Any], k: int) -> str:
    block = run["concentration"][f"top{k}"]
    if not block or not block["symbols"]:
        return DASH
    share = block["share_of_net"]
    names = " / ".join(block["symbols"][:3])
    return f"{names}（{pct(block['net_pnl'])}" + (f"，占 {pct(share, 1)}）" if not blank(share) else "）")


def _positive_net(runs: dict[str, Any], tag: str) -> int:
    """基准档净损益为正的种子数：集中度占比的分母是净损益，净损益不为正的种子没有占比。"""
    return sum(1 for run in runs.values() if (run["levels"][tag]["pnl"].get("net") or 0.0) > 0.0)


def _max_text(runs: dict[str, Any], *keys: str, tag: str, digits: int = 3) -> str:
    """成本档 ``tag`` 上各键在种子上的范围（全部相同只写一个数）。必须按基准档取数：成本档顺序以 0.05% 开头，``levels`` 的第一档不是基准档。"""
    values = [[float(run["levels"][tag][key]) for key in keys] for run in runs.values()]
    if not values:
        return DASH
    cells = []
    for column in zip(*values, strict=True):
        low, high = min(column), max(column)
        cells.append(fmt(low, digits) if low == high else f"{fmt(low, digits)} ~ {fmt(high, digits)}")
    return " / ".join(cells)


def _count_text(runs: dict[str, Any], keys: tuple[str, ...], *, tag: str) -> str:
    values = [[int(run["levels"][tag]["counts"][key]) for key in keys] for run in runs.values()]
    cells = []
    for column in zip(*values, strict=True):
        low, high = min(column), max(column)
        cells.append(str(low) if low == high else f"{low} ~ {high}")
    return " / ".join(cells)

def _fold_sections(summary: dict[str, Any]) -> list[Section]:
    seed, runs = summary["median_seed"], summary["runs"]
    fold_ic = {row["fold"]: row for row in runs[str(seed)]["diagnostics"]["folds"]}
    training = {row["fold"]: row for row in runs[str(seed)]["training"]["folds"]}
    residual = any("rank_ic_residual" in row for row in fold_ic.values())  # cs_residual：另报对残差标签的 IC / RMSE
    epochs = summary["model"]["epoch_label"]  # TCN 记训练轮次，树模型记早停后的提升迭代数
    sections = [Section(
        f"逐折诊断（中位种子 {seed}；样本外，未截断标签）",
        ("折", "测试窗口", "样本数", "RankIC", *(("RankIC（残差）", "RMSE（绝对）", "RMSE（残差）") if residual else ("RMSE",)),
         f"最佳{epochs}", f"跑满{epochs}数", "验证损失", "训练耗时（秒）", "显存峰值（MB）"),
        tuple(
            (str(k), f"{clock(fold['test_start'])[:10]} ~ {clock(fold['test_end'])[:10]}", str(fold_ic[k]["n"]),
             fmt(fold_ic[k]["rank_ic"], 4), *_fold_error_cells(fold_ic[k]),
             fmt(training[k]["best_epoch"], 0), fmt(training[k]["n_epochs"], 0),
             fmt(training[k]["val_loss"], 6), fmt(training[k]["seconds"], 1), fmt(training[k]["peak_gpu_mb"], 0))
            for k, fold in enumerate(summary["folds"])
        ),
        note="样本数 = 标签与预测都有效的测试币种窗口数（测试段不因标签缺失剔除标的，所以可能少于样本盘点里的测试币种窗口数）。",
    )]
    rows = []
    for that in summary["seeds"]:
        folds = runs[str(that)]["training"]["folds"]
        if any(row["best_epoch"] is None for row in folds):  # B1 岭回归是解析解：没有早停，不出这一节
            return sections
        best = [int(row["best_epoch"]) for row in folds]
        first = sum(1 for value in best if value == 1)
        ordered = sorted(best)
        middle = ordered[len(ordered) // 2] if len(ordered) % 2 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2
        rows.append((
            str(that), " ".join(str(value) for value in best), f"{first} / {len(best)}（{pct(first / len(best), 0)}）", fmt(middle, 1),
            fmt(np.mean([row["n_epochs"] for row in folds]), 1), fmt(sum(row["seconds"] for row in folds), 1),
            fmt(max((row["peak_gpu_mb"] or 0.0) for row in folds), 0), fmt(max((row["peak_rss_mb"] or 0.0) for row in folds), 0),
        ))
    sections.append(Section(
        f"过拟合与容量诊断（全部种子 × 折；{epochs}）",
        ("种子", f"逐折最佳{epochs}", f"第 1 个{epochs}即最优的折数", f"最佳{epochs}中位数", f"平均跑过的{epochs}数",
         "训练耗时合计（秒）", "显存峰值（MB）", "进程内存峰值（MB）"), tuple(rows),
        note=f"「第 1 个{epochs}即最优」= 验证损失在第一个{epochs}就最低、之后再未改善的折数；超过半数说明容量相对样本过剩。"
        "进程内存峰值是整场运行以来的峰值常驻内存（单调不减）。",
    ))
    return sections


def summary_header(summary: dict[str, Any]) -> list[str]:
    """单场汇总 Markdown 的抬头（含 P0-05「窗口性质」一行；阶段十的运行另标阶段、标签口径与预测复用来源）。"""
    data, window = summary["data"], summary["window"]
    if summary.get("smoke"):
        data_line = "**合成行情（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{data['source']}`，{data['n_rows']:,} 行 / {data['n_symbols']} 个合约"
    extra: list[str] = []  # 紧跟「面板读取 / 样本外窗口」一行之后
    if summary.get("label_mode"):
        extra.append(
            "- 标签口径：训练与早停用单时间戳横截面去均值的残差标签（`cs_residual`，截断到 ±0.25）；"
            "样本外诊断与逐小时交易账本仍用未截断的真实价格与真实资金费率"
        )
    if reused := summary.get("reused_predictions_from"):
        extra.append(
            f"- 样本外预测：复用 `{reused['dir']}`（run_id `{reused['run_id']}`）的预测文件，本场没有重新训练；"
            f"复用前已核对 {' / '.join(reused['config_sections'])} 六段配置逐键一致，且每个种子 "
            f"{reused['n_predictions_per_seed']:,} 行预测完整（逐折训练诊断照抄源运行）"
        )
    if note := research_window_note(summary):
        extra.insert(0, f"- 窗口性质：{note}")
    return [
        f"# {summary['run_name']} — {summary.get('stage') or STAGE_P9}样本外报告（{summary['model']['label']}）",
        "",
        f"- run_id：`{summary['run_id']}`",
        f"- 数据：{data_line}（零新下载，只读本地面板）",
        f"- 面板读取：{clock(window['panel_start'])} ~ {clock(window['panel_end'])} UTC；样本外窗口：{clock(window['oos_start'])} ~ "
        f"{clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折滚动训练）。样本外起点之前的数据只作拟合与预热",
        *extra,
        f"- 模型：{summary['config_line']}",
        f"- 成本：永续单边 {summary['cost']['fee_one_way']:.3%}（基准；压力测试 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}"
        "，另加小资金 Maker 专项档）+ 真实资金费率",
    ]


def summary_markdown(summary: dict[str, Any]) -> str:
    return markdown_report(summary_header(summary), summary_sections(summary))


# --------------------------------------------------------------------------------------
# 样本盘点
# --------------------------------------------------------------------------------------
def inventory_sections(inventory: dict[str, Any], *, folds: list[Any], top_n: int) -> tuple[Section, ...]:
    """12 折样本盘点的全部小节：逐折盘点、剔除拆解、逐月币池。"""
    rows_out = inventory["folds"]
    sections = []
    rows = []
    for fold, info in zip(folds, rows_out, strict=True):
        split = info["splits"]
        rows.append((
            str(fold.index), f"{clock(fold.test_start)[:10]} ~ {clock(fold.test_end)[:10]}", f"{clock(fold.val_start)[:10]} ~ {clock(fold.val_end)[:16]}",
            f"{clock(fold.fit_start)[:10]} ~ {clock(fold.fit_end)[:16]}", fmt(info["candidates_avg"], 1), fmt(info["qualified_avg"], 1),
            f"{info['members_min']} ~ {info['members_max']}",
            *(f"{split[name]['n_sections']} / {split[name]['n_windows']:,}" for name, _ in SPLIT_LABELS),
        ))
    totals = inventory["totals"]
    rows.append(("合计", "-", "-", "-", "-", "-", "-", *(f"{totals[name]['n_sections']} / {totals[name]['n_windows']:,}" for name, _ in SPLIT_LABELS)))
    sections.append(Section(
        "逐折盘点（币种窗口数 = 决策时点 × 合约；每格是「独立 4H 截面数 / 币种窗口数」）",
        ("折", "测试窗口", "验证窗口", "拟合窗口", "月均候选币数", "月均合格币数", "币池大小（最小 ~ 最大）",
         *(f"{label}：4H 截面 / 币种窗口" for _, label in SPLIT_LABELS)), tuple(rows),
        note="候选币数与合格币数按各折测试窗口内的月初截面平均；验证 / 拟合窗口写的是决策时点的闭区间（均已剔除 24h 跨界隔离带）。"
        "「4H 截面数」是该分区内至少有 1 个可用币种窗口的决策时点数（拟合 / 验证段另要求标签有效）。",
    ))
    rows = []
    for fold, info in zip(folds, rows_out, strict=True):
        for name, label in SPLIT_LABELS:
            s = info["splits"][name]
            rows.append((
                str(fold.index) if name == "fit" else "", label, str(s["n_clock"]), f"{s['upper_bound']:,}",
                *(f"{s[key]:,}" for key, _ in REMOVED_LABELS), f"{s['n_windows']:,}", str(s["identity_error"]),
            ))
    rows.append((
        "合计", "-", str(sum(totals[name]["n_clock"] for name, _ in SPLIT_LABELS)),
        f"{sum(totals[name]['upper_bound'] for name, _ in SPLIT_LABELS):,}",
        *(f"{sum(totals[name][key] for name, _ in SPLIT_LABELS):,}" for key, _ in REMOVED_LABELS),
        f"{sum(totals[name]['n_windows'] for name, _ in SPLIT_LABELS):,}", "0",
    ))
    sections.append(Section(
        f"剔除拆解（每行一条漏斗：上限 + 隔离带 = 实际使用 + 各项剔除；上限 = 分区 4H 时点数 × top_n {top_n}）",
        ("折", "分区", "4H 时点数", "上限（时点数 × top_n）", *(label for _, label in REMOVED_LABELS), "实际使用", "闭合误差"), tuple(rows),
        note="「4H 时点数」是分区日历上的全部决策时点（含没有一个可用币种窗口的时点，所以可以比上一张表的 4H 截面数多）。"
        "币池空位五项按「分区时点 ∪ 隔离带时点」统计；「24h 跨界隔离」是隔离带 (分区末, 下一分区起点) 里的全部币种窗口。"
        "测试段不因标签缺失剔除标的，所以测试行的「标签缺失」恒为 0。闭合误差按构造恒为 0。",
    ))
    sections.append(Section(
        "逐月币池（每月初只用月初之前的历史筛选）",
        ("月初 (UTC)", "候选合约数", "合格合约数", "币池成员数", "空位：上市不足 180 天", "空位：缺线超标", "空位：成交额不足",
         "空位：名次不够", "空位：没有候选"),
        tuple(
            (clock(month["month_start"])[:10], str(month["candidates"]), str(month["qualified"]), str(month["members"]),
             str(month["removed_listing"]), str(month["removed_missing"]), str(month["removed_adv"]), str(month["removed_rank"]),
             str(month["removed_no_candidate"]))
            for month in inventory["months"]
        ),
        note=f"候选合约 = 截至月初前一小时至少有一根有效 K 线的非稳定币合约；空位 = top_n {top_n} − 币池成员数，按 ADV 降序记给最接近入围的未入池合约。",
    ))
    return tuple(sections)


def inventory_markdown(inventory: dict[str, Any], *, summary: dict[str, Any], folds: list[Any], top_n: int) -> str:
    header = [
        "# 阶段九独立 AI 线：12 折真实样本盘点",
        "",
        f"- run_id：`{summary['run_id']}`",
        f"- 数据：`{summary['data']['source']}`，{summary['data']['n_rows']:,} 行 / {summary['data']['n_symbols']} 个合约（零新下载，只读本地面板）",
        f"- 面板读取：{clock(summary['window']['panel_start'])} ~ {clock(summary['window']['panel_end'])} UTC；样本外窗口："
        f"{clock(summary['window']['oos_start'])} ~ {clock(summary['window']['oos_end'])} UTC（{summary['window']['n_days']} 天，"
        f"{summary['window']['n_folds']} 折）；拟合段起点 {clock(summary['window']['fit_start'])} UTC",
    ]
    if note := research_window_note(summary):
        header.insert(5, f"- 窗口性质：{note}")  # 紧跟「面板读取 / 样本外窗口」一行
    return markdown_report(header, inventory_sections(inventory, folds=folds, top_n=top_n))


__all__ = [
    "DASH", "RESEARCH_WINDOW_END", "RESEARCH_WINDOW_FROM_PHASE", "RESEARCH_WINDOW_NOTE", "RESEARCH_WINDOW_START", "STAGE_P9", "Section",
    "blank", "clock", "fmt", "inventory_markdown", "inventory_sections", "jsonable", "make_console", "markdown_report", "md_table", "mult",
    "pct", "research_window_note", "rich_tables", "span", "summary_header", "summary_markdown", "summary_sections", "yamlable",
]
