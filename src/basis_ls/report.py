"""【CS_BASIS · 报告渲染】单场汇总与横向对比共用的小节模型和格式化工具（不含任何计算口径）。

分支隔离（本包不得导入其他分支），所以这里独立实现一份与 ``src/indep_ai/report.py`` 同构的渲染函数。
"""
from __future__ import annotations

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
STAGE = "阶段十五-A 纯规则新支柱 CS_BASIS"
STAGE_DIR = "reports/basis_ls"  # 单场汇总的入库目录（与三份配置的 run.reports_dir 相同）
RESEARCH_WINDOW_START = datetime(2023, 12, 1, tzinfo=UTC)  # 历史研究对照窗，自阶段八起在报告抬头注明
RESEARCH_WINDOW_END = datetime(2026, 11, 30, 23, tzinfo=UTC)
RESEARCH_WINDOW_NOTE = (
    "历史研究对照窗（P0-05：2023-12 ~ 2026-11 已被前七阶段反复检视，不再视为未见样本外；本报告的结论只是研究对照，"
    "假说的最终裁决留待 2026-12 之后的新增前向数据）"
)
DEV_WINDOW_NOTE = (
    "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，与 AI 线 21 折开发验证窗严格同窗）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
    "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。"
)
LEVEL_LABELS: dict[str, str] = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker（常规 0.03% / 强平 0.08%）"}
METRIC_ROWS: tuple[tuple[str, str, str], ...] = (
    ("total_return", "总收益", "pct"), ("ann_return", "净年化", "pct"), ("ann_vol", "年化波动", "pct"), ("sharpe", "净夏普", "num"),
    ("sortino", "索提诺", "num"), ("max_drawdown", "日线最大回撤", "pct"), ("max_drawdown_hourly", "小时级最大回撤", "pct"),
    ("calmar", "Calmar", "num"), ("win_rate", "日胜率", "pct"), ("worst_quarter", "最差季度", "pct"), ("worst_month", "最差月份", "pct"),
    ("realized_btc_beta", "realized BTC beta", "num3"), ("btc_daily_return_correlation", "BTC 日收益相关系数", "num3"),
)
PNL_ROWS: tuple[tuple[str, str], ...] = (
    ("sum_price_pnl", "Σ价格损益"), ("sum_funding", "Σ资金费收支（+ 为收入）"), ("sum_fees", "Σ费用"), ("unrealized_end", "期末浮动盈亏"),
)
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


def span(stats: dict[str, Any] | None, render, key: str = "median") -> str:
    """``中位 [最小, 最大]``。"""
    if not stats or blank(stats.get(key)):
        return DASH
    return f"{render(stats[key])} [{render(stats['min'])}, {render(stats['max'])}]"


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
        parts.append(md_table(table_header, rows))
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
        return repo_path_text(obj)  # 阶段十七-ENG：仓内路径记 POSIX 相对路径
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


def _signed(value: Any, digits: int = 4) -> str:
    return DASH if blank(value) else f"{float(value):+.{digits}f}"


def summary_sections(summary: dict[str, Any]) -> tuple[Section, ...]:
    """单场汇总的全部小节（终端表格与 Markdown 共用）。"""
    base = summary["cost"]["base_tag"]
    run, trading = summary["levels"][base], summary["trading"]
    metrics, counts = run["metrics"], run["counts"]
    rows = [(label, RENDER[kind](metrics.get(key))) for key, label, kind in (*METRIC_ROWS, ("n_days", "交易日数", "int"))]
    rows += [(label, pct(run["pnl"].get(key))) for key, label in PNL_ROWS]
    rows += [
        ("净损益（价格 + 资金费 − 费用 + 期末浮动）", pct(run["pnl"].get("net"))),
        ("年化单边换手（月度单边换手 × 12）", fmt(run["turnover"]["annual_one_way_turnover"], 1)),
        ("月均单边换手", pct(run["turnover"]["monthly_one_way_turnover"])),
    ]
    sections = [Section(
        "样本外表现（基准成本档 + 真实资金费率；单条账本，没有种子）", ("指标", "取值"), tuple(rows),
        note="净夏普在日权益序列（UTC 每日 23:00）上按 365 天年化；小时级最大回撤按逐小时权益（含初始权益点）计算。"
        "换手 = 成交的订单名义（单边，初始净值单位）/ 月数。",
    )]
    sections.append(Section(
        "成本压力测试（每档都完整独立重放一条账本）",
        ("档位", "永续单边", "缺线强平", "净夏普", "净年化", "日线最大回撤", "小时级最大回撤", "年化单边换手", "Σ费用"),
        tuple(
            (LEVEL_LABELS.get(tag, tag), pct(summary["cost"]["levels"][tag]["fee_one_way"], 4), pct(summary["cost"]["levels"][tag]["taker_one_way"], 4),
             fmt(summary["levels"][tag]["metrics"].get("sharpe"), 2), pct(summary["levels"][tag]["metrics"].get("ann_return")),
             pct(summary["levels"][tag]["metrics"].get("max_drawdown")), pct(summary["levels"][tag]["metrics"].get("max_drawdown_hourly")),
             fmt(summary["levels"][tag]["turnover"]["annual_one_way_turnover"], 1), pct(summary["levels"][tag]["pnl"].get("sum_fees")))
            for tag in summary["cost"]["order"]
        ),
        note="四档永续单边的缺线强平费率与常规调仓相同；Maker 专项档常规调仓 0.03%、缺线强平 0.08%（Taker）。各档均已扣除真实资金费率。",
    ))
    sections.append(Section(
        trading["phase_title"], (trading["phase_label"], "净夏普", "净年化", "日线最大回撤", "小时级最大回撤", "年化单边换手", "交易日数"),
        tuple(
            (label, fmt(summary["phases"][label]["metrics"].get("sharpe"), 2), pct(summary["phases"][label]["metrics"].get("ann_return")),
             pct(summary["phases"][label]["metrics"].get("max_drawdown")), pct(summary["phases"][label]["metrics"].get("max_drawdown_hourly")),
             fmt(summary["phases"][label]["turnover"]["annual_one_way_turnover"], 1), str(summary["phases"][label]["metrics"].get("n_days")))
            for label in trading["phase_order"]
        ),
        note=trading["phase_note"],
    ))
    sections.append(Section(
        "分年度净值倍数（基准成本档）", ("区间", "天数", "净值倍数"),
        tuple((row["period"], str(row["n_days"]), mult(row["nav"])) for row in run["yearly"]),
    ))
    pool, coverage, scale = summary["pool"], summary["coverage"], run["vol_scale"]
    concentration = run["concentration"]

    def top(k: int) -> str:
        block = concentration[f"top{k}"]
        if not block or not block["symbols"]:
            return DASH
        share = block["share_of_net"]
        return f"{' / '.join(block['symbols'][:3])}（{pct(block['net_pnl'])}" + (f"，占 {pct(share, 1)}）" if not blank(share) else "）")

    sections.append(Section(
        "币池、信号覆盖与执行统计（基准成本档）", ("项目", "取值"), (
            ("月度币池：月数 / 平均成员数 / 最小 ~ 最大", f"{pool['n_months']} / {fmt(pool['members_avg'], 1)} / {pool['members_min']} ~ {pool['members_max']}"),
            ("决策时钟上的时点数 / 其中有效得分合约不足门槛而跳过的时点数", f"{coverage['n_clock']} / {coverage['n_skipped_clock']}"),
            ("每个时点的平均有效得分合约数（S_t 的成员数）", fmt(coverage["avg_valid_per_clock"], 2)),
            ("币种窗口数 / 资金费 Z-score 有效占比 / 基差 Z-score 有效占比 / 复合得分有效占比",
             f"{coverage['n_rows']:,} / {pct(coverage['frac_z_funding'], 1)} / {pct(coverage['frac_z_basis'], 1)} / {pct(coverage['frac_score'], 1)}"),
            ("有过盈亏的合约数", str(concentration["n_symbols"])),
            ("Top-1 贡献币种 / 占全部净损益", top(1)),
            ("Top-3 贡献币种 / 占全部净损益", top(3)),
            ("冲击日门槛（日收益 95% 分位）", pct(run["shock"]["threshold_return"], 2)),
            ("剔除最赚钱 2 个冲击后的剩余净夏普", fmt(run["shock"]["leave_sharpe"], 2)),
        ),
        note="跳过的时点 = 该时点有效得分合约数不足 signals.min_members（已有持仓顺延、不开新仓）。",
    ))
    sections.append(Section(
        "账本核对与执行统计（基准成本档）", ("项目", "取值"), (
            ("期末净值 − 初始净值 − (Σ价格损益 + Σ资金费 − Σ费用 + 期末浮动) 的绝对误差", _signed(run["identity_error"], 12)),
            (f"{trading['rebalance_hours']}H 决策点数 / 发出指令 / 成交", " / ".join(str(counts[key]) for key in ("n_decisions", "n_orders", "n_fills"))),
            ("缺线强平次数 / 退池平仓次数 / 顺延成交的小时数", " / ".join(str(counts[key]) for key in ("n_stale_closes", "n_exit_pool", "n_deferred"))),
            ("决策时点目标杠杆最高 / 盯市名义杠杆最高", f"{fmt(run['max_target_leverage'], 4)} / {fmt(run['max_mtm_leverage'], 4)}"),
            ("约束后净敞口绝对值最高（Σ 多 − Σ 空）", fmt(run["max_net_exposure"], 4)),
            (f"组合波动缩放 s_vol：最小 / 中位 / 均值；缩放生效（s_vol < 1）的决策点占比（目标 {trading['portfolio_vol_target_ann']:.0%}）",
             f"{fmt(scale['min'], 4)} / {fmt(scale['median'], 4)} / {fmt(scale['mean'], 4)}；{pct(scale['n_scaled'] / scale['n_decisions'], 1) if scale['n_decisions'] else DASH}"),
            ("期末未平仓合约数", str(counts["n_open_end"])),
        ),
        note="恒等式误差要求 < 1e-9。发出指令包含两类最终没有成交的指令：缺线顺延期间被同一合约的新指令取代，以及持仓因缺线超过 24h 被强平后作废的指令。",
    ))
    return tuple(sections)


def summary_header(summary: dict[str, Any]) -> list[str]:
    """单场汇总 Markdown 的抬头（含 P0-05「窗口性质」与开发验证池两行）。"""
    data, window = summary["data"], summary["window"]
    data_line = "**合成行情（冒烟测试，指标无实际意义）**" if summary.get("smoke") else (
        f"`{data['panel_dir']}`（扩展面板 `{data['aux_panel_dir']}`），{data['n_rows']:,} 行 / {data['n_symbols']} 个合约"
    )
    return [
        f"# {summary['run_name']} — {STAGE}样本外报告（{summary['signals']['label']}）",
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(__import__("json").dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def write_yaml(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(yamlable(document), allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")


__all__ = [
    "Block", "DASH", "DEV_WINDOW_NOTE", "LEVEL_LABELS", "METRIC_ROWS", "RENDER", "RESEARCH_WINDOW_NOTE", "STAGE", "Section", "blank", "clock",
    "fmt", "jsonable", "make_console", "markdown_blocks", "markdown_report", "md_table", "mult", "pct", "rich_tables", "span", "summary_header",
    "summary_markdown", "summary_sections", "window_notes", "write_json", "write_yaml", "yamlable",
]
