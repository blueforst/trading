"""【RULE_EXP · 报告渲染】单场汇总与横向对比共用的小节模型和格式化工具（不含任何计算口径）。

分支隔离（本包不得导入其他分支），所以这里独立实现一份与 CS_BASIS 包的报告模块同构的渲染函数。
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from rich.console import Console
from rich.table import Table

from ..config import UTC, repo_path_text

Block = tuple[str, str, list[str], list[list[str]]]  # 一张表：(标题, 说明, 表头, 行)


@dataclass(frozen=True)
class Section:
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    note: str = ""


DASH = "-"
STAGE = "阶段十九-R 纯规则新支柱快筛 RULE_EXP"
STAGE_DIR = "reports/rule_exp"  # 单场汇总的入库目录（与四份配置的 run.reports_dir 相同）
RESEARCH_WINDOW_START = datetime(2023, 12, 1, tzinfo=UTC)  # 历史研究对照窗，自阶段八起在报告抬头注明
RESEARCH_WINDOW_END = datetime(2026, 11, 30, 23, tzinfo=UTC)
RESEARCH_WINDOW_NOTE = (
    "历史研究对照窗（P0-05：2023-12 ~ 2026-11 已被此前各阶段反复检视，不再视为未见样本外；本报告的结论只是研究对照，"
    "假说的最终裁决留待 2026-12 之后的新增前向数据）"
)
DEV_WINDOW_NOTE = (
    "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，与 AI 线 21 折开发验证窗严格同窗）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
    "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。"
)
LEVEL_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker（常规 0.03% / 止损与强平 0.08%）"}
METRIC_ROWS: tuple[tuple[str, str, str], ...] = (
    ("total_return", "总收益", "pct"), ("ann_return", "净年化", "pct"), ("ann_vol", "年化波动", "pct"), ("sharpe", "净夏普", "num"),
    ("sortino", "索提诺", "num"), ("max_drawdown", "日线最大回撤", "pct"), ("max_drawdown_hourly", "小时级最大回撤", "pct"),
    ("calmar", "Calmar", "num"), ("win_rate", "日胜率", "pct"), ("worst_quarter", "最差季度", "pct"), ("worst_month", "最差月份", "pct"),
    ("realized_btc_beta", "realized BTC beta", "num3"), ("btc_daily_return_correlation", "BTC 日收益相关系数", "num3"),
)
PNL_ROWS: tuple[tuple[str, str], ...] = (
    ("sum_price_pnl", "Σ价格损益"), ("sum_funding", "Σ资金费收支（+ 为收入）"), ("sum_fees", "Σ费用"), ("unrealized_end", "期末浮动盈亏"),
)
FILL_LABELS: dict[str, str] = {
    "open": "开仓", "add": "滚仓加仓", "reverse": "反手", "exit": "信号平仓", "exit_pool": "退池平仓", "resize": "同向调仓",
    "stop": "止损离场", "stale_close": "缺线强平",
}
RENDER: dict[str, Any]  # 在格式化函数定义之后赋值（见本文件下方）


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


def fmt(value: Any, digits: int = 4, *, pct_: bool = False, dash: str = DASH) -> str:
    """数值 → 定宽文本；缺失记作 ``dash``。"""
    if blank(value):
        return dash
    return f"{value:.{digits}%}" if pct_ else f"{value:.{digits}f}"


def pct(value: Any, digits: int = 2) -> str:
    return fmt(value, digits, pct_=True)


def mult(value: Any, digits: int = 4) -> str:
    """倍数：``1.6648x``。"""
    text = fmt(value, digits)
    return f"{text}x" if text != DASH else text


def signed(value: Any, digits: int = 3) -> str:
    return DASH if blank(value) else f"{float(value):+.{digits}f}"


RENDER = {"pct": pct, "num": lambda value: fmt(value, 2), "num3": lambda value: fmt(value, 3), "int": lambda value: fmt(value, 0),
          "pct3": lambda value: pct(value, 3), "num4": lambda value: fmt(value, 4)}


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


def markdown_blocks(header: Sequence[str], blocks: Sequence[Block]) -> str:
    parts = list(header)
    for title, note, table_header, rows in blocks:
        parts += ["", f"## {title}", ""]
        if note:
            parts += [note, ""]
        if rows:
            parts.append(md_table(table_header, rows))
        else:
            parts.append("（没有可报告的行）")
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
    if isinstance(obj, bool) or isinstance(obj, int):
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
        return repo_path_text(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    return obj


def clock(value: Any) -> str:
    """ISO 时间串或 datetime → ``YYYY-MM-DD HH:MM``。"""
    iso = value.isoformat() if hasattr(value, "isoformat") else str(value)
    return iso[:16].replace("T", " ")


def window_notes(summary: dict[str, Any]) -> list[str]:
    """报告抬头的「窗口性质」两行：样本外窗口碰到历史研究对照窗时注明 P0-05；开发验证窗按 AGENTS.md 第 6 节注明数据三分区。"""
    if summary.get("smoke"):
        return []
    start = datetime.fromisoformat(str(summary["window"]["score_start"]))
    end = datetime.fromisoformat(str(summary["window"]["score_end"]))
    notes = []
    if start <= RESEARCH_WINDOW_END and end >= RESEARCH_WINDOW_START:
        notes.append(f"- 窗口性质：{RESEARCH_WINDOW_NOTE}")
    notes.append(f"- 窗口性质：{DEV_WINDOW_NOTE}")
    return notes


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def write_yaml(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(yamlable(document), allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")


def _count(value: Any) -> str:
    return DASH if value is None else f"{int(value):,}"


COVERAGE_LABELS: dict[str, str] = {
    "n_rows": "币种时点数", "n_clock": "决策时点数", "avg_valid_per_clock": "每个决策时点的平均可计算成员数", "n_skipped_clock": "信号不可用而整点跳过的决策时点数",
    "frac_usable": "信号可计算的币种时点占比", "first_signal": "第一个可用信号的决策时点（UTC）",
    "frac_gate": "OI 闸门（oi_chg > 0）通过占比（可计算成员内）", "n_long_signal": "滚动 Z-score 为正的币种时点数", "n_short_signal": "滚动 Z-score 为负的币种时点数",
    "n_compressed": "处于低波压缩的币种时点数", "n_breakout": "发生唐奇安突破的币种时点数", "n_trigger": "低波压缩 × 突破的触发数",
    "n_trigger_gated": "其中通过 OI 闸门的触发数", "n_trigger_long": "其中向上突破", "n_trigger_short": "其中向下突破",
}


def _coverage_value(key: str, value: Any) -> str:
    if key == "first_signal":
        return clock(value) if value else DASH
    return fmt(value, 3) if key.startswith(("frac", "avg")) else _count(value)


def summary_sections(summary: dict[str, Any]) -> tuple[Section, ...]:
    """单场汇总的全部小节（终端表格与 Markdown 共用）。"""
    base = summary["cost"]["base_tag"]
    run, activity = summary["levels"][base], summary["levels"][base]["activity"]
    metrics, counts = run["metrics"], run["counts"]
    rows = [(label, RENDER[kind](metrics.get(key))) for key, label, kind in (*METRIC_ROWS, ("n_days", "交易日数", "int"))]
    rows += [(label, pct(run["pnl"].get(key))) for key, label in PNL_ROWS]
    rows += [
        ("净损益（价格 + 资金费 − 费用 + 期末浮动）", pct(run["pnl"].get("net"))),
        ("年化单边换手（月度单边换手 × 12；初始净值单位的成交名义 ÷ 年数）", fmt(run["turnover"]["annual_one_way_turnover"], 1)),
        ("年化单边换手（按成交前权益折算的成交名义 ÷ 年数）", fmt(run["turnover"]["annual_one_way_turnover_equity_scaled"], 1)),
    ]
    sections = [Section(
        "样本外表现（基准成本档 + 真实资金费率；单条账本，没有种子）", ("指标", "取值"), tuple(rows),
        note="净夏普在日权益序列（UTC 每日 23:00）上按 365 天年化；小时级最大回撤按逐小时权益（含初始权益点）计算。",
    )]
    levels = summary["levels"]
    sections.append(Section(
        "成本压力测试（每档都完整独立重放一条账本）",
        ("档位", "常规单边", "止损 / 强平", "净夏普", "净年化", "日线最大回撤", "小时级最大回撤", "年化换手（单边）", "年化换手（按权益）", "Σ费用"),
        tuple(
            (LEVEL_LABELS[tag], pct(summary["cost"]["levels"][tag]["fee_one_way"], 4), pct(summary["cost"]["levels"][tag]["taker_one_way"], 4),
             fmt(levels[tag]["metrics"].get("sharpe"), 2), pct(levels[tag]["metrics"].get("ann_return")), pct(levels[tag]["metrics"].get("max_drawdown")),
             pct(levels[tag]["metrics"].get("max_drawdown_hourly")), fmt(levels[tag]["turnover"]["annual_one_way_turnover"], 1),
             fmt(levels[tag]["turnover"]["annual_one_way_turnover_equity_scaled"], 1), pct(levels[tag]["pnl"].get("sum_fees"), 3))
            for tag in summary["cost"]["order"]
        ),
        note="四档永续单边的止损 / 缺线强平费率与常规调仓相同；Maker 专项档常规调仓 0.03%、止损 / 缺线强平 0.08%（Taker）。各档均已扣除真实资金费率。",
    ))

    def legs(tag: str, kind: str) -> str:
        return _count(levels[tag]["activity"]["fills_by_kind"].get(kind, {}).get("n"))

    def leg_fees(tag: str, kind: str) -> str:
        return pct(levels[tag]["activity"]["fills_by_kind"].get(kind, {}).get("fees", 0.0), 3)

    sections.append(Section(
        "成交结构随成本档的变化（止损与滚仓加仓两条腿的费用）",
        ("档位", "开仓笔数", "滚仓加仓笔数", "止损离场笔数", "其中开仓腿费用", "其中加仓腿费用", "其中止损腿费用", "净损益"),
        tuple(
            (LEVEL_LABELS[tag], legs(tag, "open"), legs(tag, "add"), legs(tag, "stop"), leg_fees(tag, "open"), leg_fees(tag, "add"), leg_fees(tag, "stop"),
             pct(levels[tag]["pnl"].get("net")))
            for tag in summary["cost"]["order"]
        ),
        note="费用是初始净值单位；净损益 = 价格 + 资金费 − 费用 + 期末浮动。成本档只改变费用、不改变信号；仓位按当刻权益定仓，"
             "极端情况下个别指令会因各档权益的细小差异落在防抖死区的不同一侧，成交笔数因此按档如实列出。",
    ))
    rows = [
        ("持仓小时占比", pct(activity["share_hours_with_position"], 1)),
        ("平均总敞口（有持仓小时的 Σ 名义 ÷ 权益）", fmt(activity["mean_gross_exposure"], 4)),
        ("同上，中位数", fmt(activity["median_gross_exposure"], 4)),
        ("最长连续空仓（天）", fmt(activity["longest_flat_streak_days"], 2)),
        ("首笔开仓时刻（UTC）", clock(activity["first_entry"]) if activity["first_entry"] else DASH),
        ("开仓笔数（含反手）/ 已平仓持仓段 / 期末未平仓", " / ".join(_count(activity[key]) for key in ("n_entries", "n_episodes_closed", "n_episodes_open_end"))),
        ("每 1× 成交的净收益（净损益 ÷ 单边成交倍数）", pct(activity["net_per_traded_multiple"], 3)),
        ("持仓段胜率（净损益 > 0 的占比）", pct(activity["win_rate"], 1)),
        ("盈亏比（平均盈利 ÷ 平均亏损）", fmt(activity["payoff_ratio"], 2)),
        ("平均持仓时长（小时）", fmt(activity["mean_episode_hours"], 1)),
    ]
    sections.append(Section(
        "防空仓清单（基准成本档）", ("项目", "取值"), tuple(rows),
        note="持仓段 = 从空仓到下一次空仓（含期间的加仓与调仓），净损益 = 价格损益 + 资金费 − 费用；胜率与盈亏比只看已平仓的持仓段。",
    ))
    sections.append(Section(
        "成交按腿拆分（基准成本档）", ("腿", "成交笔数", "成交名义（初始净值单位）", "费用"),
        tuple((FILL_LABELS.get(kind, kind), _count(item["n"]), fmt(item["notional"], 4), pct(item["fees"], 4)) for kind, item in activity["fills_by_kind"].items()),
        note="止损离场与缺线强平按该档的 Taker 费率计，其余腿按该档的常规单边费率计。",
    ))
    sections.append(Section(
        "分年度净值倍数（基准成本档）", ("区间", "天数", "净值倍数"), tuple((row["period"], str(row["n_days"]), mult(row["nav"])) for row in run["yearly"]),
    ))
    pool, coverage = summary["pool"], summary["coverage"]
    kind = summary["strategy"]["kind"]
    skipped, average = _count(coverage.get("n_skipped_clock")), fmt(coverage.get("avg_valid_per_clock"), 3)
    coverage_note = {
        "smart_ls": "覆盖只描述数据：大户持仓比（`m5_top_ls_pos_close`）在 2022-12 之前基本缺失、5m metrics 的小时聚合在 2021-12 之前只有 BTC，"
                    "所以 2021-12 之前只有 BTC 算得出滚动 Z-score（截面只有 1 个成员）、2021-12 ~ 2022-11 大部分决策时点没有可计算成员；"
                    f"全窗 {skipped} 个决策时点整点跳过，平均每个时点 {average} 个成员可计算。",
        "resid_mom": "覆盖只描述数据：残差动量只用价格，不受 5m metrics 覆盖影响；"
                     f"平均每个决策时点 {average} 个成员可计算，成员不足 {summary['strategy']['min_members']} 个而整点跳过的决策时点 {skipped} 个。",
        "squeeze": "覆盖只描述数据：低波压缩与唐奇安突破只用价格，平均每个决策时点 "
                   f"{average} 个成员可计算；OI 闸门用的 5m metrics 在 2021-12 之前只有 BTC，这段时期只有 BTC 的触发可能通过闸门"
                   f"（全窗 {_count(coverage.get('n_trigger'))} 个触发里 {_count(coverage.get('n_trigger_gated'))} 个通过）。",
    }[kind]
    sections.append(Section(
        "币池与信号覆盖（全部决策时点）", ("项目", "取值"), (
            ("月度币池：月数 / 平均成员数 / 最小 ~ 最大", f"{pool['n_months']} / {fmt(pool['members_avg'], 1)} / {pool['members_min']} ~ {pool['members_max']}"),
            *((COVERAGE_LABELS.get(key, key), _coverage_value(key, value)) for key, value in coverage.items()),
        ),
        note=coverage_note + "不做任何补算或剔除，门槛照常在全部计分日上判定。",
    ))
    errors = [block["identity_error"] for block in levels.values()]
    sections.append(Section(
        "账本核对与执行统计（基准成本档；恒等式误差取 5 档里的最大值）", ("项目", "取值"), (
            ("期末净值 − 初始净值 − (Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动) 的绝对误差（5 档最大）", signed(max(errors), 12)),
            ("决策点数 / 发出指令 / 成交", " / ".join(_count(counts[key]) for key in ("n_decisions", "n_orders", "n_fills"))),
            ("缺线强平次数 / 退池平仓次数 / 顺延成交的小时数", " / ".join(_count(counts[key]) for key in ("n_stale_closes", "n_exit_pool", "n_deferred"))),
            ("决策时点的目标总名义最高（初始净值单位） / 盯市名义杠杆最高（对当刻权益；含决策之间的漂移）", f"{fmt(run['max_target_leverage'], 4)} / {fmt(run['max_mtm_leverage'], 4)}"),
            ("期末未平仓合约数", _count(counts["n_open_end"])),
        ),
        note="恒等式误差要求 < 1e-9。账户级约束只在决策时点作用于目标权重，两次决策之间的价格漂移可以使盯市名义杠杆高于上限。",
    ))
    return tuple(sections)


def summary_header(summary: dict[str, Any]) -> list[str]:
    """单场汇总 Markdown 的抬头（含 P0-05「窗口性质」与开发验证池两行）。"""
    data, window = summary["data"], summary["window"]
    data_line = "**合成行情（冒烟测试，指标无实际意义）**" if summary.get("smoke") else (
        f"`{data['panel_dir']}`（扩展面板 `{data['aux_panel_dir']}`），{data['n_rows']:,} 行 / {data['n_symbols']} 个合约"
    )
    return [
        f"# {summary['run_name']} — {STAGE}样本外报告（{summary['strategy']['label']}）",
        "",
        f"- run_id：`{summary['run_id']}`",
        f"- 数据：{data_line}（零新下载，只读开发验证面板；入口断言 max(timestamp) < {clock(summary['data']['sealed_from'])} UTC）",
        f"- 面板读取：{clock(window['panel_start'])} ~ {clock(window['panel_end'])} UTC；计分窗口：{clock(window['score_start'])} ~ "
        f"{clock(window['score_end'])} UTC（{window['n_days']} 天）。计分起点之前的数据只作币池、信号与波动预热",
        *window_notes(summary),
        f"- 信号与交易：{summary['config_line']}",
        f"- 成本：永续单边 {summary['cost']['fee_one_way']:.3%}（基准；压力测试 {' / '.join(f'{c:.2%}' for c in summary['cost']['stress_levels'])}"
        "，另加小资金 Maker 专项档）+ 真实资金费率",
    ]


def summary_markdown(summary: dict[str, Any]) -> str:
    return markdown_report(summary_header(summary), summary_sections(summary))


__all__ = [
    "Block", "COVERAGE_LABELS", "DASH", "DEV_WINDOW_NOTE", "FILL_LABELS", "LEVEL_LABELS", "METRIC_ROWS", "RENDER", "RESEARCH_WINDOW_NOTE", "STAGE",
    "STAGE_DIR", "Section", "blank", "clock", "fmt", "jsonable", "make_console", "markdown_blocks", "markdown_report", "md_table", "mult", "pct",
    "rich_tables", "signed", "summary_header", "summary_markdown", "summary_sections", "window_notes", "write_json", "write_yaml", "yamlable",
]
