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

from ..config import UTC, repo_path_text
from .dataset import AUX_GROUPS, AUX_GROUP_LABELS, AUX_GROUP_NAMES  # 阶段十三-A2 的扩展特征维度组（只取组名与维数用于报告，不含计算）
from .grid_5m import VALUE_COLUMNS, WINDOW_HOURS, WINDOW_SLOTS  # 阶段十五-B：5 分钟网格的通道名与窗口槽数（只用于覆盖率报告的排版）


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
    """汇总字典 / 参数 → 可直接 ``yaml.safe_dump`` 的结构：路径记字符串（仓内路径记 POSIX 相对路径，阶段十七-ENG 起），集合排序，
    NaN / Inf 记 null。"""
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
    ``run_id`` 取阶段号：形如 ``p9_*``，或样本盘点的 ``phase9_sample_inventory``；阶段号后可以带字母、数字后缀（``p12a_*``、``p13a2_*``）。
    """
    if summary.get("smoke"):
        return None
    phase = re.match(r"(?:p|phase)(\d+)(?:[a-z]+\d*)?_", str(summary.get("run_id") or ""))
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


def _units(summary: dict[str, Any]) -> tuple[str, int]:
    """汇总里重复单元的名称与个数：单模型运行是「种子」，阶段十一的集成运行是「集成组」（g1 / g2 …）。"""
    return ("集成组" if summary.get("ensemble") else "种子"), len(summary["runs"])


def summary_sections(summary: dict[str, Any]) -> tuple[Section, ...]:
    """单场汇总的全部小节（终端表格与 Markdown 共用）。阶段十一的新小节只在汇总带有对应的键时出现。"""
    base = summary["cost"]["base_tag"]
    aggregate, runs = summary["aggregate"], summary["runs"]
    seed = summary["median_seed"]
    base_run = runs[str(seed)]["levels"][base]
    unit, count = _units(summary)
    mid = f"中位{unit} {seed}"
    spread = f"{count} {unit}中位数 [min, max]"
    sections: list[Section] = []
    rows = [(label, RENDER[kind](base_run["metrics"][key]), span(_level_stats(aggregate, base, "metrics", key), RENDER[kind]))
            for key, label, kind in (*METRIC_ROWS, ("n_days", "交易日数", "int"), ("realized_btc_beta", "realized BTC beta", "num3"),
                                     ("btc_daily_return_correlation", "BTC 日收益相关系数", "num3"))]
    rows += [(label, RENDER[kind](base_run["pnl"][key]), span(_level_stats(aggregate, base, "pnl", key), RENDER[kind])) for key, label, kind in PNL_ROWS]
    rows.append(("月均单边换手", pct(base_run["turnover"]["monthly_one_way_turnover"]),
                 span(_level_stats(aggregate, base, "turnover", "monthly_one_way_turnover"), pct)))
    rows += _mapping_rows(summary, base_run)
    sections.append(Section(
        f"样本外表现（统一交易映射，基准成本档 + 真实资金费率；第 2 列是{mid} 自己的取值，第 3 列是 {count} 个{unit}的中位数与 [min, max]）",
        ("指标", mid, spread), tuple(rows),
        note="净夏普在日权益序列（UTC 每日 23:00）上按 365 天年化；小时级最大回撤按逐小时权益（含初始权益点）计算。"
        "换手 = 成交的订单名义（单边，初始净值单位）/ 月数。",
    ))
    sections.append(Section(
        f"成本压力测试（每档都完整独立重放一条账本；每格：{spread}）",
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
            if hour in runs[str(seed)]["phases"] else  # 阶段二十五 Track 2：decision_hours < 24 时不是决策点的相位没有重放（口径 K25-4），如实标注
            (f"{int(hour):02d}:00", "不适用", "不适用", "不适用", "不适用", "0")
            for hour in summary["phase_order"]
        ),
        note=_phase_note(summary),
    ))
    sections.append(Section(
        f"分年度净值倍数（基准成本档；每格：{spread}）",
        ("区间", "天数", "净值倍数"), tuple(
            (row["period"], str(row["n_days"]), span(row["nav"], mult)) for row in aggregate["yearly"]
        ),
    ))
    diagnostics = aggregate["diagnostics"]
    global_ic = runs[str(seed)]["diagnostics"]["global"]
    sections.append(Section(
        f"预测诊断（全部样本外拼接，未截断的真实标签；第 2 列是中位{unit}，第 3 列是 {count} {unit}中位数 [min, max]）",
        ("指标", mid, spread), tuple([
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
        f"单币集中度与冲击日（基准成本档；第 2 列是中位{unit}，第 3 列是 {count} {unit}中位数 [min, max]）",
        ("指标", mid, spread), (
            ("有过盈亏的合约数", str(base_run["concentration"]["n_symbols"]), "-"),
            (f"净损益为正的{unit}数（右侧的占比只在这些{unit}上计算）", f"{_positive_net(runs, base)} / {len(runs)}", "-"),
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
        f"账本核对与执行统计（基准成本档；{count} 个{unit}的范围）",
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
    sections.extend(_phase11_sections(summary, unit, count))
    sections.extend(_phase15_sections(summary))
    sections.extend(_phase30_sections(summary))  # 阶段三十：FiLM 诊断 / 时间衰减权重登记（汇总里没有对应键时不出）
    sections.extend(_phase16_sections(summary))
    sections.extend(_phase18_sections(summary))
    sections.extend(_phase20_sections(summary))
    return tuple(sections)


def _phase20_sections(summary: dict[str, Any]) -> list[Section]:
    """阶段二十的小节（汇总里没有对应键时不出）：弱信号滤网在基准成本档的触发统计（只描述，不参与任何裁决）。"""
    block = summary.get("weak_entry_filter")
    if not block:
        return []
    base = summary["cost"]["base_tag"]
    unit, count = _units(summary)
    blocks = [(summary["runs"][str(that)]["levels"].get(base) or {}).get("weak_entry_filter") or {} for that in summary["seeds"]]

    def row(label: str, key: str, render) -> tuple[str, str]:
        return (label, _spread([item.get(key) for item in blocks], render))

    return [Section(
        f"弱信号滤网触发统计（阶段二十；基准成本档；每格：{count} {unit}中位数 [min, max]）",
        ("项目", "取值"), (
            row("有可选新腿候选的决策日数", "n_candidate_days", lambda v: fmt(v, 0)),
            row("其中历史不足回看天数、按登记不拒的决策日数", "n_history_short_days", lambda v: fmt(v, 0)),
            row("空仓新开被拒绝的次数", "n_weak_stay", lambda v: fmt(v, 0)),
            row("反手降级为只平旧仓的次数", "n_weak_exit", lambda v: fmt(v, 0)),
            row("受影响名义（初始净值单位）", "affected_notional", lambda v: fmt(v, 4)),
        ),
        note=block["rule"] + f"。分位 {block['quantile']:g}、回看 {block['lookback_days']} 个已完成决策日；历史在本条回放内积累、当日决策做完之后才追加，"
        "五档成本与六个相位各自独立积累。被拒的空仓新开连同它待成交的开仓指令一并撤销；逐笔事件（时点、合约、动作、方向、分数、阈值）"
        "随明细落盘（`weak_entry_filter_events_<重复单元>.csv`）。",
    )]


def _phase30_sections(summary: dict[str, Any]) -> list[Section]:
    """阶段三十的小节（汇总里没有对应键时不出）：Track 3 体制内化 FiLM 的只读诊断（跨种子 × 折），Track 2 树模型的拟合段时间衰减权重登记。"""
    sections: list[Section] = []
    if block := summary.get("film_ctx"):
        groups = block.get("test", {}).get("groups", {})
        labels = {"vol_ratio_ge_1": "高波动突变（原始 mkt_vol_ratio ≥ 1.0）", "vol_ratio_lt_1": "低波动（< 1.0）", "breadth_gt_0_7": "V 反广度 > 0.7",
                  "breadth_lt_0_3": "广度 < 0.3", "all": "全部截面"}
        alpha_mean, alpha_max = block["cs_alpha_abs_mean"], block["cs_alpha_abs_max"]
        sections.append(Section(
            "体制内化 FiLM 的只读诊断（阶段三十 Track 3；测试段；跨种子 × 折）",
            ("分组", "截面数", "γ 截面均值（中位）", "γ 时序 std（中位）", "β 截面均值（中位）", "β 时序 std（中位）", "同截面 std"),
            tuple(
                (labels.get(name, name), fmt(item.get("n_sections"), 0), fmt(item.get("gamma_mean"), 4), fmt(item.get("gamma_time_std"), 4),
                 fmt(item.get("beta_mean"), 4), fmt(item.get("beta_time_std"), 4), fmt(item.get("cross_sectional_std"), 1))
                for name, item in groups.items()
            ),
            note=f"abs(tanh(cs_alpha))：重复单元中位 {alpha_mean['median']:.4f}（全部折 [min, max] = [{alpha_mean['min']:.4f}, {alpha_mean['max']:.4f}]），"
                 f"最大 {alpha_max['median']:.4f}（[{alpha_max['min']:.4f}, {alpha_max['max']:.4f}]）；新增参数 {block['n_params_added']}（cs_alpha[96] + Linear(5 → 128)，全零初始化）。"
                 + block.get("note", "") + "。只描述、不参与任何裁决。",
        ))
    if block := summary.get("time_decay"):
        sections.append(Section(
            f"拟合段指数时间衰减权重（阶段三十 Track 2；半衰期 {block['half_life_days']:g} 天；跨种子 × 折）",
            ("项目", "中位", "min", "max"), tuple(
                (label, fmt(block[key]["median"], 4), fmt(block[key]["min"], 4), fmt(block[key]["max"], 4))
                for key, label in (("w_min", "拟合段最小权重"), ("w_max", "拟合段最大权重"), ("w_mean", "拟合段均值权重"))
            ),
            note="w = 2^(−Δt / H)，Δt = fold.fit_end − 样本决策时刻；按拟合段均值归一为 1.0；只给拟合段的 sample_weight，早停的验证段不加权。只描述。",
        ))
    return sections


def _phase18_sections(summary: dict[str, Any]) -> list[Section]:
    """阶段十八的小节（汇总里没有对应键时不出）：订单复核的账本级汇总，与主动调仓日历的基准档相位敏感性。"""
    sections: list[Section] = []
    if block := summary.get("order_review"):
        rows = []
        for unit in (str(that) for that in summary["seeds"]):
            item = block["base"].get(unit)
            if item is None:
                continue
            rows.append((
                unit, str(item["n_decisions"]), f"{item['n_pre_breach']} → {item['n_eff_breach']}", str(item["n_infeasible"]),
                f"{item['max_pre_net']:.4f} → {item['max_eff_net']:.4f}", f"{item['max_pre_gross']:.4f} → {item['max_eff_gross']:.4f}",
                f"{item['n_review_compressed']} / {item['n_review_cut']}", str(item["n_review_forced"]),
                f"{item['risk_reduce_fills']} / {item['risk_reduce_notional']:.4f} / {item['risk_reduce_fees']:.4f}",
            ))
        sections.append(Section(
            "订单复核（阶段十八 P0；基准成本档；决策价上的有效订单组合 = 真实保留仓位 + 有效订单）",
            ("重复单元", "决策点数", "超限决策点数 复核前 → 后", "其中冻结导致无解", "最大 |净敞口| 前 → 后", "最大总名义 前 → 后",
             "压缩 / 撤销的新增笔数", "必要减仓笔数", "必要减仓：成交 / 名义 / 手续费"), tuple(rows),
            note=block["rule"] + f"；净敞口上限 {block['net_exposure_cap']}、总名义上限 {block['max_gross_leverage']}、容差 {block['tol']:g}。"
            "冻结导致无解的决策点只禁止加重风险、不做部分减仓；必要减仓的成交动作记 risk_reduce，手续费在这里单列。",
        ))
    if summary.get("day_phase_sensitivity"):
        rows = []
        for phase in sorted({str(that) for item in summary["day_phase_sensitivity"].values() if item for that in item}):
            for unit, item in summary["day_phase_sensitivity"].items():
                if not item:
                    continue
                level = item.get(phase)
                if level is None:
                    continue
                rows.append((
                    phase, unit, fmt(level["metrics"]["sharpe"], 3), pct(level["metrics"]["ann_return"]), pct(level["metrics"]["max_drawdown"]),
                    pct(12.0 * float(level["turnover"]["monthly_one_way_turnover"]), 1), f"{level['pnl']['net']:.4f}",
                ))
        calendar = summary.get("rebalance_calendar") or {}
        sections.append(Section(
            f"主动调仓日历的相位敏感性（基准成本档；每 {calendar.get('stride_days', '-')} 个自然日只有相位那一天读预测，锚点 {calendar.get('anchor', '-')} UTC；"
            f"主结果取相位 {calendar.get('day_phase', '-')}，其余相位各一条完整重放）",
            ("相位", "重复单元", "净夏普", "净年化", "日线最大回撤", "年化单边换手", "净盈亏"), tuple(rows),
            note="相位 = (决策日期 − 锚点) % 步长；跳过日仍执行退池、账户级约束、顺延挂单的成交、资金费与缺线保护。",
        ))
    if block := summary.get("train_schedule"):  # 阶段十八 P1：训练安排（只描述；三个开关全关时没有这个键）
        def span(item: Any) -> str:
            return "-" if item is None else f"{item['median']:g} [{item['min']:g}, {item['max']:g}]"

        rows = []
        for unit, part in block["units"].items():
            coverage = part.get("label_coverage")
            rows.append((
                unit, str(part["n_fits"]), span(part["updates_per_epoch"]), span(part["best_epoch"]), span(part["cumulative_steps"]),
                "-" if coverage is None else " / ".join(
                    pct(coverage[name]["n_labeled"] / coverage[name]["n"]) if coverage[name]["n"] else "-" for name in ("fit", "val", "test")
                ),
            ))
        sections.append(Section(
            f"训练安排（阶段十八 P1；样本次序 {block['sample_order']}；主标签跨度 {block['label_horizon_hours'] or '24（不换标签）'} 小时；"
            f"时间块的块序 {'打乱' if block['shuffle_chunks'] else '时间顺序'}；隔离带 {block['purge_hours']} 小时）",
            ("重复单元", "拟合次数", "每轮更新步数 中位 [min, max]", "最佳轮 中位 [min, max]", "累计更新步数 中位 [min, max]", "H 标签有效占比 拟合 / 验证 / 测试"),
            tuple(rows), note=block["rule"],
        ))
    return sections


def _phase16_sections(summary: dict[str, Any]) -> list[Section]:
    """阶段十六的小节（汇总里没有对应键时不出）：不反手对照的登记——各账本里反手转平仓的成交笔数（基准成本档）。"""
    block = summary.get("no_reversal")
    sections: list[Section] = []
    if block:
        base, runs = summary["cost"]["base_tag"], summary["runs"]
        rows = []
        for unit in (str(that) for that in summary["seeds"]):
            level = runs[unit]["levels"].get(base) or {}
            rows.append((unit, str(int((level.get("no_reversal") or {}).get("n_exit_flip", 0))), str(int((level.get("counts") or {}).get("n_fills", 0)))))
        sections.append(Section(
            "不反手对照（阶段十六；基准成本档）",
            ("重复单元", "反手转平仓（exit_flip）的成交笔数", "全部成交笔数"), tuple(rows),
            note=block["rule"] + "；纯规则对照：预测与其余交易规则不变，只改状态机的两个反手分支。",
        ))
    return sections + _phase16_cost_sections(summary)


def _phase16_cost_sections(summary: dict[str, Any]) -> list[Section]:
    """阶段十六 Step 2 的小节（汇总里没有逐折登记时不出）：交易成本感知训练在最佳轮上的交易项（只描述，不进任何计分）。"""
    base_runs, rows = summary["runs"], []
    config = summary.get("model", {}).get("cost_aware")
    for unit, run in base_runs.items():
        training = run.get("training") or {}
        pools = [(unit, training.get("folds") or []), *((f"{unit}·{member}", folds) for member, folds in (training.get("members") or {}).items())]
        for label, folds in pools:
            for fold in folds:
                cost = fold.get("cost_aware")
                if not cost:
                    continue
                best = cost.get("best") or {}
                rows.append((
                    label, str(fold["fold"]), str(cost["n_chunks"]), str(cost["n_decision_rows"]), f"{cost['identity_max']:.1e}",
                    f"{best.get('g', float('nan')):.3f}", f"{best.get('f', float('nan')):.3f}", str(best.get("n_decision_fills", "-")), f"{best.get('slope_abs_sum', float('nan')):.1f}",
                ))
    if not rows or not config:
        return []
    return [Section(
        "交易成本感知训练（阶段十六 Step 2；拟合段时间块回放，只描述）",
        ("重复单元（集成组另列各成员）", "折", "时间块数", "主决策样本数", "可导账本恒等式误差上限", "最佳轮 g = G/0.01", "最佳轮 f = F/0.01", "其中决策驱动的成交笔数", "代理斜率绝对值之和"), tuple(rows),
        note=(
            f"每 {config['chunk_days']} 个自然日一块、按时间顺序逐块一步；λ_f = {config['lambda_fee']:g}、λ_g = {config['lambda_gross']:g}，"
            f"代理温度 τ = {config['surrogate_tau']:g} / τ_d = {config['surrogate_tau_deadband']:g}。g / f 是拟合段回放的逐日平均损益率（初始净值单位）"
            "除以 0.01，只描述训练目标，不是样本外绩效；样本外绩效只来自原逐小时回测器的独立重放。"
        ),
    )]


def _phase15_sections(summary: dict[str, Any]) -> list[Section]:
    """阶段十五-B 的两节（汇总里没有对应键时不出）：同口径训练曲线，与「无法估计的附加列」的单列告警。"""
    sections: list[Section] = []
    curves = summary.get("training_curves")
    if curves:
        early = curves.get("early_stopping")  # 阶段三十 D01：文案只在新渲染的 scale_gate 汇总上切换（阶段二十八已入库的汇总没有这个键，旧文案逐字节复现）
        rows = []
        for fold, block in curves["by_fold"].items():
            fit_mid = (block["fit_main"] or {}).get("median")
            val_mid = (block["val_main"] or {}).get("median")
            rows.append((
                str(fold), span(block["fit_main"], lambda value: fmt(value, 6)), span(block["val_main"], lambda value: fmt(value, 6)),
                fmt(None if fit_mid is None or val_mid is None else val_mid - fit_mid, 6), span(block["best_epoch"], lambda value: fmt(value, 1)),
                fmt((block["n_epochs"] or {}).get("median"), 1), str(block["n"]),
                *((span(block.get("fit_mix"), lambda value: fmt(value, 6)), span(block.get("val_mix"), lambda value: fmt(value, 6))) if early else ()),
            ))
        gap = curves.get("median_gap_val_minus_fit") or {}
        header = ("折", "拟合段主任务损失（跨种子中位 [min, max]）", "验证段主任务损失（跨种子中位 [min, max]）", "中位之差（验证 − 拟合）",
                  "最佳轮（中位 [min, max]）", "跑过轮数（中位）", "种子数")
        if early:
            header = ("折", "拟合段 24H 主头损失（跨种子中位 [min, max]）", "验证段 24H 主头损失（跨种子中位 [min, max]）", "中位之差（验证 − 拟合）",
                      "最佳轮（中位 [min, max]）", "跑过轮数（中位）", "种子数", "拟合段 mix_huber（跨种子中位 [min, max]）",
                      "验证段 mix_huber（跨种子中位 [min, max]）")
        tail = (
            "损失与早停盯的是同一份 float32 目标；拟合段损失是训练结束后在同一轮权重、关闭 Dropout 时回算的，不是训练态的逐批平均。"
            if not early else
            f"{early['text']}；表中「24H 主头损失」= {early['main_loss_column']}；mix_huber = {early['mix_huber_column']}，跨全部拟合的中位：拟合段 "
            f"{fmt((curves.get('median_fit_mix') or {}).get('median'), 6)}、验证段 {fmt((curves.get('median_val_mix') or {}).get('median'), 6)}；"
            "拟合段损失是训练结束后在同一轮权重、关闭 Dropout 时回算的，不是训练态的逐批平均。"
        )
        sections.append(Section(
            "同口径训练曲线（阶段十五-B；eval 模式、同一轮权重，" + ("最佳轮上的 24H 主头 SmoothL1 与融合输出 mix_huber）" if early else "最佳轮上的主任务 SmoothL1）"),
            header, tuple(rows),
            note=f"跨全部种子 × 折（{curves['n_runs']} 次拟合）：拟合段中位 {fmt((curves.get('median_fit_main') or {}).get('median'), 6)}、"
            f"验证段中位 {fmt((curves.get('median_val_main') or {}).get('median'), 6)}、逐个「验证 − 拟合」的中位 {fmt(gap.get('median'), 6)} "
            f"[{fmt(gap.get('min'), 6)}, {fmt(gap.get('max'), 6)}]；最佳轮 = 第 1 轮的 {curves.get('n_first_epoch_best')} / {curves['n_runs']}，"
            f"早停（未跑满 {curves.get('max_epochs')} 轮）的 {curves.get('n_early_stopped')} / {curves['n_runs']}。" + tail,
        ))
    unestimatable = summary.get("unestimatable_columns")
    if unestimatable is not None:
        if unestimatable["columns"]:
            rows = tuple(
                (fold, str(len(block["columns"])), "、".join(block["columns"]), f"{block['n_runs_with']} / {block['n_runs']}")
                for fold, block in unestimatable["by_fold"].items()
            )
            headline = "、".join(unestimatable["columns"])
        else:
            rows, headline = (("全部", "0", "无", "-"),), "无"
        sections.append(Section(
            "无法估计的附加列（拟合段整列缺失 → 对全部行固定填 0.0；单列告警）",
            ("折", "列数", "列名", "出现的种子数 / 该折种子数"), rows,
            note=f"{unestimatable.get('rule') or ''}全场出现过的列：{headline}。",
        ))
    minute = summary.get("minute_branch")
    if minute:  # 阶段十五-B 第二批：分钟分支的结构登记（只描述）
        parts, fields, grid = minute["n_params_by_branch"], minute["receptive_fields"], minute["grid"]
        empty = minute["n_empty_minute_window"]
        sections.append(Section(
            "分钟分支（阶段十五-B 第二批；双分支因果 TCN）",
            ("项目", "取值"), (
                ("分钟分支输入视图", f"{minute['view']}：{minute['view_label']}"),
                ("可训练参数量：分支 A 小时行情 / 分支 B 分钟网格 / 融合层与任务头", f"{parts['hour']:,} / {parts['minute']:,} / {parts['fusion_and_heads']:,}"),
                ("感受野：分支 A（小时）/ 分支 B（槽）", f"{fields['hour_hours']}h / {fields['minute_slots']} 槽（分钟窗口 288 槽）"),
                ("等效批量 / 梯度累积步数", f"{minute['batch_size']} / {minute['accum_steps']}"),
                ("5 分钟网格：行数 / 合约数 / 首末槽", f"{grid.get('n_rows', 0):,} / {grid.get('n_symbols', 0):,} / {grid.get('first', '-')} ~ {grid.get('last', '-')}"),
                ("整窗全屏蔽（分钟分支输出固定为 0）的样本数：拟合 / 验证 / 测试（第一个重复单元的全部折合计）",
                 f"{empty['fit']:,} / {empty['val']:,} / {empty['test']:,}"),
            ),
            note="分支 C 是原始 28 维表格特征（不带第一批的 6 个聚合特征）；三路表征拼接后经融合层接与 M0 相同的 5 个线性头。",
        ))
    return sections


def _median_of(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


def _spread(values: list[Any], render) -> str:
    """阶段十一小节的 ``中位 [最小, 最大]``：各重复单元先各自加总、再跨重复单元取中位数（缺失的单元不参与，全部缺失记 -）。"""
    known = [float(value) for value in values if not blank(value)]
    if not known:
        return DASH
    return f"{render(_median_of(known))} [{render(min(known))}, {render(max(known))}]"


def _signed(value: float) -> str:
    """带符号的净值单位金额。"""
    return f"{value:+.4f}"


_BLEND_NAMES = {"lgbm": "LightGBM", "catboost": "CatBoost"}  # 阶段十三-A 双树集成的子模型显示名（成员键 ``<子模型>:<种子>`` 的前缀）


def _member_seeds(group: dict[str, Any]) -> str:
    """集成组的成员一栏：单模型集成只列种子；双树集成的成员带 ``model`` 键，按子模型分别列（LightGBM 42 / 7 ; CatBoost 42 / 7）。"""
    members = group["members"]
    if not any("model" in member for member in members):
        return " / ".join(str(member["seed"]) for member in members)
    parts = []
    for kind in dict.fromkeys(member["model"] for member in members):
        seeds = " / ".join(str(member["seed"]) for member in members if member["model"] == kind)
        parts.append(f"{_BLEND_NAMES[kind]} {seeds}")
    return " ; ".join(parts)


def _trained_label(group: str, key: str) -> str:
    """训练诊断一栏的对象名：``集成组 · 种子``，双树集成的成员键带子模型前缀（``集成组 · LightGBM 42``）。"""
    kind, _, seed = key.partition(":")
    return f"{group} · {_BLEND_NAMES[kind]} {seed}" if seed else f"{group} · {key}"


def _count(values: list[Any]) -> str:
    """整数计数：各重复单元相同时只写一个数，否则写最小 ~ 最大。"""
    known = sorted({int(value) for value in values})
    return str(known[0]) if len(known) == 1 else f"{known[0]} ~ {known[-1]}"


def _phase11_sections(summary: dict[str, Any], unit: str, count: int) -> list[Section]:
    """阶段十一的三类新小节，只在汇总带有对应的键时出现（阶段九 / 阶段十的汇总没有这些键，渲染逐字节不变）。

    1. 资金费过滤专项对账（``trading.funding_filter_24h_cap`` 开启）：每条被拦截指令的 24h 反事实损益，按方向拆分；
    2. 持仓段按历史 24h 方向资金费负担分桶的归因（只读诊断 ``read_only``）；
    3. 集成组成员表（``run.ensemble_groups`` 声明时）。
    """
    base, runs = summary["cost"]["base_tag"], summary["runs"]
    units = [str(that) for that in summary["seeds"]]
    levels = [runs[that]["levels"][base] for that in units]
    spread = f"{count} {unit}中位数 [min, max]"
    sections: list[Section] = []
    if any("funding_filter" in level for level in levels):
        filters = [level.get("funding_filter") or {} for level in levels]
        parts = [f.get("reconciliation") for f in filters]
        n_triggers = [int(f.get("n_blocked_open", 0)) + int(f.get("n_degraded_reverse", 0)) for f in filters]
        tested = any(n_triggers)  # 全期触发 0 次 = 无有效检验（规格书 2.3.4：禁止事后下调阈值重跑）

        def cell(part: str, key: str, render) -> str:
            return _spread([p[part][key] if p and key in p[part] else None for p in parts], render)

        def count_row(label: str, key: str) -> tuple[str, str, str, str]:
            return (label, *(cell(part, key, lambda v: fmt(v, 0)) for part in ("long", "short", "total")))

        money = (
            ("受影响名义（初始净值单位）", "affected_notional", lambda v: fmt(v, 4)),
            ("少成交的开仓名义 / 月", "foregone_notional_monthly", lambda v: fmt(v, 4)),
            ("反事实价格损益", "price_pnl", _signed),
            ("反事实资金费净收支（+ 为收入）", "funding_pnl", _signed),
            ("反事实手续费（一进一出，+ 为支出）", "fees", _signed),
            ("反事实期末浮动", "unrealized_end", _signed),
            ("反事实净损益（价格 + 资金费 − 手续费 + 期末浮动）", "net_pnl", _signed),
        )
        rows = [
            ("决策窗口内有缺线小时槽、沿用原决策的候选数", DASH, DASH, _count([f.get("n_missing_fallback", 0) for f in filters])),
            ("其中负担本已越过阈值的候选数", DASH, DASH, _count([f.get("n_missing_would_block", 0) for f in filters])),
            count_row("空仓新开被拦截的次数", "n_blocked_open"),
            count_row("反手降级为只平旧仓的次数", "n_degraded_reverse"),
            *(
                (label, cell("long", key, render), cell("short", key, render), cell("total", key, render)) if tested else (label, DASH, DASH, DASH)
                for label, key, render in money
            ),
        ]
        block = summary["funding_filter"]
        sections.append(Section(
            f"资金费过滤专项对账（历史 {block['window_hours']}h 方向资金费负担 ≥ {block['cap']:.4%} 时：空仓新开被拦截、反手只平旧仓；"
            f"基准成本档；每格：{spread}{'' if tested else '；全期触发 0 次：无有效检验'}）",
            ("项目", "做多", "做空", "合计"), tuple(rows),
            note="阈值在全部成本档上相同（过滤只看资金费，不看手续费）；被拦截的空仓新开连同它待成交的开仓指令一并撤销。"
            f"反事实 = 假设被拦截的新腿照常成交：在窗口内第一根有效 K 线的开盘价建仓，持有 {block['hold_hours']} 小时后在开盘价了结"
            "（了结价无效或越出面板时按最后有效收盘价挂着、计「期末浮动」），期间按真实结算付资金费、手续费一进一出两笔；"
            "窗口内始终没有有效 K 线的指令不会成交（各损益为 0）。反事实净损益为正 = 过滤放弃了收益，为负 = 过滤避开了亏损；"
            "它只衡量被拦截指令自己的 24h 损益，过滤开关前后两条账本的总差异见横向对比。"
            "各分量在同一个重复单元内可加（价格 + 资金费 − 手续费 + 期末浮动 = 净损益），表里的中位数跨重复单元取、未必可加。"
            + ("" if tested else "全期没有任何一条指令越过阈值，过滤未被有效检验；按规格书不得事后下调阈值重跑。"),
        ))
    guards = [level.get("crash_guard") for level in levels]
    if any(guards):  # 阶段十三-A 的崩盘防线（trading.crash_guard 开启）：逐笔拦截计数与受影响名义（只描述，不参与任何裁决）
        guard = (summary.get("upgrade") or {}).get("crash_guard") or {}

        def guard_row(label: str, key: str, render) -> tuple[str, str]:
            return (label, _spread([block.get(key) if block else None for block in guards], render))

        sections.append(Section(
            f"崩盘防线触发统计（基准成本档；每格：{spread}）",
            ("项目", "取值"), (
                guard_row("新开多被拦截的次数", "n_block_open", lambda v: fmt(v, 0)),
                guard_row("反手做多降级为只平旧仓的次数", "n_degrade_reverse", lambda v: fmt(v, 0)),
                guard_row("撤销顺延做多指令的次数", "n_cancel_pending", lambda v: fmt(v, 0)),
                guard_row("其中命中「24h 收益率」条件的次数", "n_hit_drop", lambda v: fmt(v, 0)),
                guard_row("其中命中「相对 72h 高点回撤」条件的次数", "n_hit_drawdown", lambda v: fmt(v, 0)),
                guard_row("其中命中「标记价对指数价偏离」条件的次数", "n_hit_depeg", lambda v: fmt(v, 0)),
                guard_row("受影响名义（初始净值单位）", "affected_notional", lambda v: fmt(v, 4)),
            ),
            note=f"只用决策时点之前已闭合的 {guard.get('window_hours', 72)}h 窗口：24h 收益率 ≤ {guard.get('drop_24h', 0):.0%}、相对 72h 高点回撤 ≤ "
                 f"{guard.get('drawdown_72h', 0):.0%}、或标记价对指数价的偏离 ≥ {guard.get('depeg', 0):.0%}，任一触发即拦下该标的新方向为做多的开仓"
                 "（保持空仓），反手做多降级为只平旧仓，未成交的做多建腿指令撤销；空头开仓与已有多仓的退出不经过这道防线。命中次数按条件分别计"
                 "（同一条指令可命中多个条件）；阈值在全部成本档上相同。逐笔事件（时间、合约、动作、触发时的跌幅 / 回撤 / 偏离）随明细落盘"
                 "（`crash_guard_events_<集成组>.csv`），三大崩盘切片里的拦截见横向对比。",
        ))
    holders = [level["funding_buckets"] for level in levels if "funding_buckets" in level]
    if holders:

        def column(key: str, k: int | None = None) -> list[float | None]:
            """各重复单元在第 ``k`` 档上的取值（``k`` 为 None = 全部持仓段的合计）；平均持仓小时在合计时按段数加权。"""
            out: list[float | None] = []
            for table in holders:
                parts = table["buckets"] if k is None else [table["buckets"][k]]
                n = sum(part["n_episodes"] for part in parts)
                if key == "n_episodes":
                    out.append(float(n))
                elif key == "avg_holding_hours":
                    out.append(
                        math.fsum((part["avg_holding_hours"] or 0.0) * part["n_episodes"] for part in parts) / n if n else None  # 空档位没有均值
                    )
                else:
                    out.append(math.fsum(part[key] for part in parts))
            return out

        columns = (
            ("avg_holding_hours", "平均持仓小时", lambda v: fmt(v, 1)), ("price_pnl", "Σ价格损益", _signed), ("funding_pnl", "Σ资金费", _signed),
            ("fees", "Σ手续费", lambda v: fmt(v, 4)), ("unrealized_end", "期末浮动", _signed), ("net_pnl", "Σ净损益", _signed),
        )
        rows = []
        for k, label in enumerate(holders[0]["labels"]):
            count = column("n_episodes", k)
            rows.append((
                label, _spread(count, lambda v: fmt(v, 0)),
                _spread([c / n if n else None for c, n in zip(count, column("n_episodes"), strict=True)], lambda v: pct(v, 1)),
                *(_spread(column(key, k), render) for key, _, render in columns),
            ))
        rows.append((
            "合计", _spread(column("n_episodes"), lambda v: fmt(v, 0)),
            _spread([1.0 if n else None for n in column("n_episodes")], lambda v: pct(v, 1)),
            *(_spread(column(key), render) for key, _, render in columns),
        ))
        sections.append(Section(
            f"持仓段按历史 {holders[0]['hours']}h 方向资金费负担分桶的归因（只读诊断；基准成本档；每格：{spread}）",
            (f"历史 {holders[0]['hours']}h 方向资金费负担", "持仓段数", "段数占比", *(name for _, name, _ in columns)),
            tuple(rows),
            note="持仓段 = 同一合约从净持仓由 0 变为非 0（新开仓或反手新腿）到回到 0 的连续区间（期间的同向调仓并进同一段）；"
            "归属档位 = 建仓所在决策时点之前 24h（不含该时点）该合约已结算资金费率之和 × 段方向，负值（收息一方）落在第一档。"
            f"回看窗口内有缺线小时槽的持仓段：{_count([t['n_missing'] for t in holders])} 段（照常分桶，负担只按已有的费率求和）。"
            "各分量在同一个重复单元内可加（价格 + 资金费 − 手续费 + 期末浮动 = 净损益），表里的中位数跨重复单元取、未必可加；本表只读，不改任何交易。",
        ))
    if summary.get("ensemble"):
        rows = []
        for group in summary["ensemble"]["groups"]:
            run = runs[group["id"]]
            rows.append((
                group["id"], _member_seeds(group),
                _spread([m["rank_ic"] for m in group["members"]], lambda v: fmt(v, 4)), fmt(run["diagnostics"]["global"]["rank_ic"]["mean_rank_ic"], 4),
                " / ".join(sorted({m["source"] or "本场训练" for m in group["members"]})),
            ))
        blend = bool(summary.get("upgrade", {}).get("blend"))  # 阶段十三-A 双树集成：两个子模型各自等权平均、去均值后 50% + 50% 合成
        sections.append(Section(
            "集成组（两个子模型各自的原始预测等权平均后先在决策时点内去均值、再 50% + 50% 合成，然后做状态机；每组一条账本）" if blend
            else "集成组（原始预测等权平均后再做横截面去均值与状态机；每组一条账本）",
            ("集成组", "成员（子模型 种子）" if blend else "成员种子", "成员 RankIC 中位 [min, max]", "集成 RankIC", "预测来源"), tuple(rows),
            note=("成员 RankIC = 各子模型各成员种子单独的样本外 RankIC（两个子模型的全部成员合在一起取中位与区间）；"
                  "集成 RankIC = 合成后的预测在同一批样本外截面上的 RankIC。" if blend else
                  "成员 RankIC = 各成员种子单独的样本外 RankIC；集成 RankIC = 等权平均后的预测在同一批样本外截面上的 RankIC。")
            + "集成重复组的计分与原始单模型的 3 种子计分分开列出，不替换原计分。",
        ))
    if appendix := summary.get("flat_window_replay"):
        rows = tuple(
            (
                str(that), f"{float(tag.rstrip('%')) / 100:.2%}", fmt(level["metrics"]["sharpe"], 2),
                fmt(runs[str(that)]["levels"][tag]["metrics"]["sharpe"], 2),
                pct(level["metrics"]["total_return"]), pct(runs[str(that)]["levels"][tag]["metrics"]["total_return"]),
                pct(level["metrics"]["ann_vol"]), pct(level["metrics"]["max_drawdown"]), fmt(level["max_gross_inside"], 4),
            )
            for that in summary["seeds"] for tag, level in appendix["repetitions"][str(that)]["levels"].items()
        )
        sections.append(Section(
            "只读附录：窗口内强制空仓的完整重放（"
            + "、".join(f"{start[:10]} ~ {end[:10]}" for start, end in appendix["windows"]) + "；窗口来自诊断命令行，不是规则）",
            (unit, "成本档", "强制空仓后净夏普", "原账本净夏普", "强制空仓后净收益", "原账本净收益", "强制空仓后年化波动",
             "强制空仓后日线最大回撤", "窗口内最大持仓名义"), rows,
            note="窗口之内每个决策点都强制空仓（全部持仓平掉、不建任何新仓），窗口之外一切照旧，其后的仓位、权益路径与组合波动缩放都随"
            "重放自然演变；这是规格书 4.3.4 的「完整重放」，与把这几天从日收益序列里删掉的「删日重算」是两回事（后者见横向对比）。"
            "本表只读：不改正式账本，不进入任何裁决与计分；窗口不写在任何配置或策略规则里。",
        ))
    return sections


def _phase_stats(aggregate: dict[str, Any], hour: str, key: str) -> dict[str, Any] | None:
    return aggregate["phases"][hour]["metrics"][key]


def _phase_note(summary: dict[str, Any]) -> str:
    unit, count = _units(summary)
    spread = f"每格：{count} {unit}中位数 [min, max]。"
    if (summary.get("mapping") or {}).get("decision_hours") == 24:
        return (
            f"{spread}主回测每天只在 00:00 UTC 决策一次（即 00:00 相位），本表把这一个决策时点平移到每天固定的"
            "另一个 UTC 小时；各相位的净夏普差异越大，结果对决策时点的选择越敏感。"
        )
    if summary.get("phase_sensitivity"):  # 阶段二十五 Track 2：decision_hours < 24 时被跳过的相位表（口径 K25-4）
        note = summary["phase_sensitivity"]
        return (
            f"{spread}{(summary.get('mapping') or {}).get('decision_hours')}H 决策的日频相位重放只在它的整数倍 UTC 小时"
            f"（{', '.join(f'{int(hour):02d}' for hour in note['applicable_hours'])}）才有决策点；其余相位"
            f"（{', '.join(f'{int(hour):02d}' for hour in note['not_applicable_hours'])}）没有重放，记 {note['note']}（不补算、不进入任何判定）。"
        )
    return f"{spread}4H 决策共 6 个相位，相邻相位的净夏普差异越大，结果对决策时点的重叠方式越敏感。"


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
            span(_level_stats(aggregate, summary["cost"]["base_tag"], "risk", "s_vol_min"), lambda value: fmt(value, 4)) + f"（各{_units(summary)[0]} s_vol 的最小值）",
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
    unit, count = _units(summary)
    seed, runs = summary["median_seed"], summary["runs"]
    epochs = summary["model"]["epoch_label"]  # TCN 记训练轮次，树模型记早停后的提升迭代数
    ensemble = summary.get("ensemble")
    # 逐折诊断列的对象：单模型运行是中位种子；集成运行是每一个集成组（等权平均后的预测，没有自己的训练折）
    ic_runs = [(str(seed), runs[str(seed)])] if not ensemble else [(g["id"], runs[g["id"]]) for g in ensemble["groups"]]
    fold_ic = [(name, {row["fold"]: row for row in run["diagnostics"]["folds"]}) for name, run in ic_runs]
    residual = any("rank_ic_residual" in row for _, rows in fold_ic for row in rows.values())  # cs_residual：另报对残差标签的 IC / RMSE
    # 训练诊断的对象：单模型运行是全部种子；集成运行是各组的全部成员种子
    trained = [(str(that), runs[str(that)]["training"]["folds"]) for that in summary["seeds"]]
    if ensemble:
        trained = [(_trained_label(g["id"], that), folds) for g in ensemble["groups"] for that, folds in runs[g["id"]]["training"]["members"].items()]
    losses = any("train_loss" in row for _, folds in trained for row in folds)  # 阶段十一只读诊断：TCN 另记最佳轮上的训练损失
    training = {} if ensemble else {row["fold"]: row for row in runs[str(seed)]["training"]["folds"]}  # 集成组没有自己的训练折
    lead = ("折", "集成组 · 折")[bool(ensemble)]
    sections = [Section(
        f"逐折诊断（中位{unit} {seed}；样本外，未截断标签）" if not ensemble else "逐折诊断（各集成组等权平均后的预测；样本外，未截断标签）",
        (lead, "测试窗口", "样本数", "RankIC", *(("RankIC（残差）", "RMSE（绝对）", "RMSE（残差）") if residual else ("RMSE",)),
         *((f"最佳{epochs}", f"跑满{epochs}数", "验证损失", *(("训练损失",) if losses else ()), "训练耗时（秒）", "显存峰值（MB）") if training else ())),
        tuple(
            (str(k) if not ensemble else f"{name} · {k}", f"{clock(fold['test_start'])[:10]} ~ {clock(fold['test_end'])[:10]}", str(rows[k]["n"]),
             fmt(rows[k]["rank_ic"], 4), *_fold_error_cells(rows[k]),
             *((fmt(training[k]["best_epoch"], 0), fmt(training[k]["n_epochs"], 0), fmt(training[k]["val_loss"], 6),
                *((fmt(training[k]["train_loss"], 6),) if losses else ()), fmt(training[k]["seconds"], 1), fmt(training[k]["peak_gpu_mb"], 0))
               if training else ()))
            for name, rows in fold_ic for k, fold in enumerate(summary["folds"])
        ),
        note="样本数 = 标签与预测都有效的测试币种窗口数（测试段不因标签缺失剔除标的，所以可能少于样本盘点里的测试币种窗口数）。",
    )]
    if any(row["best_epoch"] is None for _, folds in trained for row in folds):  # B1 岭回归是解析解：没有早停，不出这一节
        return sections
    rows = []
    for name, folds in trained:
        best = [int(row["best_epoch"]) for row in folds]
        first = sum(1 for value in best if value == 1)
        middle = _median_of(best)
        rows.append((
            name, " ".join(str(value) for value in best), f"{first} / {len(best)}（{pct(first / len(best), 0)}）", fmt(middle, 1),
            fmt(np.mean([row["n_epochs"] for row in folds]), 1), fmt(sum(row["seconds"] for row in folds), 1),
            fmt(max((row["peak_gpu_mb"] or 0.0) for row in folds), 0), fmt(max((row["peak_rss_mb"] or 0.0) for row in folds), 0),
            *((fmt(_median_of([row["train_loss"] for row in folds]), 6), fmt(_median_of([row["val_loss"] for row in folds]), 6)) if losses else ()),
        ))
    sections.append(Section(
        f"过拟合与容量诊断（全部{unit} × 折；{epochs}）",
        (("种子", "集成组 · 种子")[bool(ensemble)], f"逐折最佳{epochs}", f"第 1 个{epochs}即最优的折数", f"最佳{epochs}中位数", f"平均跑过的{epochs}数",
         "训练耗时合计（秒）", "显存峰值（MB）", "进程内存峰值（MB）",
         *((f"最佳{epochs}上的训练损失（逐折中位数）", f"最佳{epochs}上的验证损失（逐折中位数）") if losses else ())), tuple(rows),
        note=f"「第 1 个{epochs}即最优」= 验证损失在第一个{epochs}就最低、之后再未改善的折数；超过半数说明容量相对样本过剩。"
        "进程内存峰值是整场运行以来的峰值常驻内存（单调不减）。"
        + (f"训练 / 验证损失 = 各折最佳{epochs}上的训练集 / 验证集损失（阶段十一只读诊断）。" if losses else ""),
    ))
    return sections


def summary_header(summary: dict[str, Any]) -> list[str]:
    """单场汇总 Markdown 的抬头（含 P0-05「窗口性质」一行；阶段十的运行另标阶段、标签口径与预测复用来源；阶段十一的运行另标
    资金费过滤、预测集成与只读诊断）。"""
    data, window = summary["data"], summary["window"]
    if summary.get("smoke"):
        data_line = "**合成行情（冒烟测试，指标无实际意义）**"
    else:
        data_line = f"`{data['source']}`，{data['n_rows']:,} 行 / {data['n_symbols']} 个合约"
    extra: list[str] = []  # 紧跟「面板读取 / 样本外窗口」一行之后
    if summary.get("label_mode"):
        extra.append(
            "- 标签口径：训练与早停用单时间戳横截面平均名次的高斯分位标签（`cs_rank_gauss`：平均名次映射到分位后取 `Φ⁻¹`、截断到 ±2.5，"
            "尺度 = 逐折拟合段横截面标准差的中位数）；样本外诊断与逐小时交易账本仍用未截断的真实价格与真实资金费率"
            if summary["label_mode"] == "cs_rank_gauss" else
            "- 标签口径：训练与早停用 `cs_residual` 残差标签在同一决策时点内对 `vol_168h` 截面正交化后的残差 `y⊥`（`cs_vol_orth`，截断到 ±0.25；"
            "成员不足 4 或波动率截面方差近零的时点退回标准残差）；样本外诊断与逐小时交易账本仍用未截断的真实价格与真实资金费率"
            if summary["label_mode"] == "cs_vol_orth" else
            "- 标签口径：训练与早停用单时间戳横截面去均值的残差标签（`cs_residual`，截断到 ±0.25）；"
            "样本外诊断与逐小时交易账本仍用未截断的真实价格与真实资金费率"
        )
    if reused := summary.get("reused_predictions_from"):
        checked = f"复用前已核对 {' / '.join(reused['config_sections'])} 六段配置逐键一致，"
        if reused.get("granularity") == "ensemble_group":  # 阶段十四-G2 起的组级复用：源运行只落盘了每个集成组的等权平均预测，没有逐种子文件
            n_groups = int((summary.get("ensemble") or {}).get("n_groups") or 0)
            rows = int(reused.get("n_predictions_per_group") or reused["n_predictions_per_seed"])
            unit = f"{n_groups} 个集成组级预测文件各 {rows:,} 行完整" if n_groups else f"集成组级预测文件各 {rows:,} 行完整"
            copied = "逐成员逐折训练诊断照抄源运行"
        else:
            unit = f"每个种子 {reused['n_predictions_per_seed']:,} 行预测完整"
            copied = "逐折训练诊断照抄源运行"
        extra.append(
            f"- 样本外预测：复用 `{reused['dir']}`（run_id `{reused['run_id']}`）的预测文件，本场没有重新训练；{checked}且{unit}（{copied}）"
        )
    if block := summary.get("deadband_post_scale"):  # 阶段十七-ENG：缩放后死区的登记（开关关闭时没有这个键）
        extra.append(
            f"- 缩放后死区：{block['rule']}（`trading.deadband_post_scale: true`；调仓死区 {block['rebalance_deadband']:g}，全部成本档相同）"
        )
    if block := summary.get("regime"):  # 阶段二十三 Track 0：因果 Regime 缩放的登记（开关关闭时没有这个键）
        extra.append(
            f"- 因果 Regime 缩放（`trading.regime_scale_mode: {block['mode']}`，{block['code']}；DefiLlama 滞后 T−{block['defillama_lag']}）："
            f"{block['rule']}"
        )
    if block := summary.get("batch2"):  # 阶段二十三 Track 1：Batch 2 正交特征的登记（开关关闭时没有这个键）
        extra.append(
            f"- Batch 2 正交特征（`window.batch2_feature_groups: {block['groups']}`）：在 {block['n_base']} 维之后追加 {len(block['names'])} 列 "
            f"（{' / '.join(block['names'])}）；面板 `{block['panel']['source']}`"
            + ("" if block["panel"].get("identity") is None else "，两份 Parquet 的 SHA-256 进折缓存指纹与复用签名")
        )
    if block := summary.get("blend"):  # 阶段二十三 Track 2：异构预测级融合的登记（只有 --blend-preds 的运行才有）
        left, right = block["sources"][0], block["sources"][1]
        kept = "、".join(f"{rep} {stats['n_rows_out']:,} 行" for rep, stats in block["groups"].items())
        skipped = sum(stats["n_skipped_few_members"] + stats["n_skipped_flat"] for stats in block["groups"].values())
        extra.append(
            f"- 异构预测级融合（零重训）：A = `{left['run_id']}` + B = `{right['run_id']}` 的组级预测；{block['rule']}；"
            f"两个源各自与当前配置核对了面板 / 币池 / 切分 / 窗口 / 种子（模型与 Batch 2 特征组允许不同）并过了组级预测的完整性校验；"
            f"融合后保留 {kept}，跳过 {skipped} 个时点"
        )
    if block := summary.get("order_review"):  # 阶段十八 P0：订单复核的登记（开关关闭时没有这个键）
        extra.append(
            f"- 订单复核：{block['rule']}（`trading.order_risk_review: true`；净敞口上限 {block['net_exposure_cap']}、总名义上限 "
            f"{block['max_gross_leverage']}、容差 {block['tol']:g}，全部成本档相同）"
        )
    if block := summary.get("weak_entry_filter"):  # 阶段二十：弱信号滤网的登记（开关关闭时没有这个键）
        extra.append(
            f"- 弱信号滤网：{block['rule']}（`trading.weak_entry_filter_quantile: {block['quantile']:g}`、回看 {block['lookback_days']} 个已完成决策日；"
            "全部成本档相同；只作开仓风控，不改训练标签）"
        )
    if block := summary.get("rebalance_calendar"):  # 阶段十八：主动调仓日历（decision_stride_days > 1）
        extra.append(
            f"- 主动调仓日历：每 {block['stride_days']} 个自然日只有相位 {block['day_phase']} 那一天读预测、走状态机（锚点 {block['anchor']} UTC，跨折连续）；"
            "其余日子只做风险控制（退池、账户级约束、顺延挂单的成交、资金费与缺线保护）。主结果取该相位，基准档另报全部相位。"
        )
    if note := research_window_note(summary):
        extra.insert(0, f"- 窗口性质：{note}")
    if block := summary.get("funding_filter"):
        extra.append(
            f"- 资金费过滤：开仓决策时点之前 {block['window_hours']}h（不含该时点）的方向资金费负担 ≥ {block['cap']:.4%} 时，空仓新开被拦截、"
            "反手降级为只平旧仓（阈值在全部成本档上相同；只作开仓风控，不改训练标签，账本仍按真实结算计费）"
        )
    if block := summary.get("ensemble"):
        extra.append(
            f"- 预测集成：{block['n_groups']} 组不重叠的成员种子各自把**原始预测**等权平均后再做横截面去均值、进状态机，每组一条账本"
            "（集成组的计分与原始单模型的种子计分分开列出，不互相替换）"
        )
    if summary.get("read_only_diagnostics"):
        extra.append("- 只读诊断：持仓段按历史资金费负担分桶的归因（只读，不改任何交易；TCN 另记最佳轮上的逐折训练损失）")
    if block := summary.get("upgrade"):  # 阶段十三-A：升级开关的登记（关着的子项不写）
        if pool := block["train_pool"]:
            extra.append(
                f"- 训练 / 交易币池解耦：训练池取月度 Top {pool['top_n']}（30 天日均成交额 ≥ {pool['min_adv_usd']:,.0f} 美元），交易池仍是 "
                f"Top {pool['trade_top_n']}（≥ {pool['trade_min_adv_usd']:,.0f} 美元）；样本行按训练池构造，测试段只保留交易池成员的行"
            )
        if guard := block["crash_guard"]:
            extra.append(
                f"- 崩盘防线：只用决策时点之前已闭合的数据，{guard['window_hours']}h 内 24h 跌幅 ≤ {guard['drop_24h']:.0%}、72h 高点回撤 ≤ "
                f"{guard['drawdown_72h']:.0%}、或标记价对指数价的偏离 ≥ {guard['depeg']:.1%} 的合约，新方向为做多的开仓被拦截（保持空仓）、"
                "反手做多降级为只平旧仓、未成交的做多建腿指令撤销（阈值在全部成本档上相同；只作开仓风控，不改训练标签；空头开仓不经过这道防线）"
            )
        if feats := block["extended_features"]:
            ranks = f"，排名特征的参照池 = {'训练池（样本表在决策时点的全部行）' if feats['cs_rank_pool'] == 'train' else '交易池成员'}"
            if "feature_groups" in block:  # 阶段十三-A2：只列选中的维度组（登记的就是选中的），另点名未选入的组
                chosen = " / ".join(f"{AUX_GROUP_LABELS[name]} {len(AUX_GROUPS[name])}" for name in block["feature_groups"])
                skipped = "、".join(f"{AUX_GROUP_LABELS[name]} {len(AUX_GROUPS[name])}" for name in AUX_GROUP_NAMES if name not in block["feature_groups"])
                extra.append(
                    f"- 扩展特征：在 {feats['n_base']} 维之上加 {feats['n_extended']} 维（{chosen}）{ranks if 'cs_rank' in block['feature_groups'] else ''}；"
                    f"未选入的维度组：{skipped or '无'}（`window.extended_feature_groups`）"
                )
            else:
                extra.append(
                    f"- 扩展特征：在 {feats['n_base']} 维之上加 {feats['n_extended']} 维（BTC 相对强弱 4 / 横截面排名 6 / 期现基差 4 / 5 分钟微结构 6）"
                    f"{ranks}"
                )
        if months := block.get("rolling_fit_months"):  # 阶段十三-A2：滑动训练窗
            extra.append(
                f"- 滑动训练窗：每折的拟合段只取验证段起点之前 {months} 个自然月（`max(folds.fit_start, val_start − {months} 个月)`；"
                "历史不足的折自然截断在拟合起点），拟合段右端与验证段不变；逐折的实际拟合段起点见逐折样本盘点"
            )
        if tiers := block.get("tier_weights"):  # 阶段十三-A2：训练池分层样本加权
            extra.append(
                f"- 训练池分层加权：拟合与早停同权——样本所在月份的交易池成员权重 {tiers['trade_pool']:g}、只在训练扩展池里的样本权重 "
                f"{tiers['extra_pool']:g}（判定只看样本所在月份、用月初之前的历史因果构建的币池；早停盯的是加权后的验证损失）"
            )
        if blend := block["blend"]:
            extra.append(
                f"- 双树集成：LightGBM 与 CatBoost 两个子模型各自的原始预测等权平均后先在决策时点内横截面去均值，再按 "
                f"{blend['weight']:.0%} + {1.0 - blend['weight']:.0%} 合成（标签 `{block['label_mode']}`），然后进状态机"
            )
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


# --------------------------------------------------------------------------------------
# 阶段十五-B：入池样本的 5 分钟 metrics 覆盖率（规格书 3.1「先看覆盖再训练」；只描述）
# --------------------------------------------------------------------------------------
COVERAGE_SELECTIONS: dict[str, str] = {
    "trade_utc00": "Top-20 交易池成员 × 每日 UTC 00 决策时点（主比较口径）", "trade_4h": "Top-20 交易池成员 × 全部 4H 决策时点",
    "train_4h": "训练池（样本表全部行）× 全部 4H 决策时点",
}
COVERAGE_SPLIT: dict[str, str] = {"fit": "样本外起点前（拟合专用期）", "test": "样本外窗内"}
COVERAGE_FOLD_SPLIT: dict[str, str] = {"fit": "拟合", "val": "验证", "test": "测试"}  # 逐折表：与训练完全相同的折内分区
COVERAGE_COLUMNS: tuple[str, ...] = (
    "样本数", "整窗全屏蔽样本", "任一通道有效槽", "任一通道有效小时", *(f"{name} 有效槽 / 有效小时" for name in VALUE_COLUMNS),
)


def _coverage_row(n: int, empty: int, slots: dict[str, int], hours: dict[str, int]) -> tuple[str, ...]:
    """一行覆盖率：占比的分母是该组样本的 288 × 样本数（槽）或 24 × 样本数（小时）。"""

    def ratio(count: int, per: int) -> str:
        return DASH if n == 0 else f"{100.0 * count / (per * n):.1f}%"

    return (
        f"{n:,}", f"{empty:,}", ratio(slots["any"], WINDOW_SLOTS), ratio(hours["any"], WINDOW_HOURS),
        *(f"{ratio(slots[name], WINDOW_SLOTS)} / {ratio(hours[name], WINDOW_HOURS)}" for name in VALUE_COLUMNS),
    )


def _monthly_rows(block: dict[str, Any], months: list[str], split: str) -> list[tuple[str, ...]]:
    rows = []
    for k, month in enumerate(months):
        if block["n"][k]:
            rows.append((
                month, COVERAGE_SPLIT[split], *_coverage_row(
                    block["n"][k], block["n_empty_window"][k],
                    {**{name: block[name]["valid_slots"][k] for name in VALUE_COLUMNS}, "any": block["any"]["valid_slots"][k]},
                    {**{name: block[name]["hours_any"][k] for name in VALUE_COLUMNS}, "any": block["any"]["hours_any"][k]},
                ),
            ))
    return rows


def _totals_row(label: str, split: str, totals: dict[str, Any]) -> tuple[str, ...]:
    return (label, COVERAGE_SPLIT[split], *_totals_cells(totals))


def coverage_markdown(report: dict[str, Any]) -> str:
    """阶段十五-B 的 ``metrics_5m`` 覆盖率报告（:func:`src.indep_ai.grid_5m.coverage_report` 的结果 → Markdown）。"""
    coverage, grid, window = report["coverage"], report["grid"], report["window"]
    lines = [
        "# 阶段十五-B · 入池样本的 5 分钟 metrics 覆盖率（只描述）", "",
        f"- 生成时间：{report['created_at']}",
        f"- 数据：面板 `{report['data']['source']}`（{report['data']['n_rows']:,} 行 / {report['data']['n_symbols']} 个合约，{clock(window['panel_start'])} ~ "
        f"{clock(window['panel_end'])} UTC）；严格 5 分钟网格 `{grid['source']}`（{grid['n_rows']:,} 行 / {grid['n_symbols']} 个合约，"
        f"{clock(grid['first'])} ~ {clock(grid['last'])}）",
        f"- 样本外窗：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折）；"
        "窗口性质：开发验证窗，按 AGENTS.md 第 6 节属于开发与内部验证池，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读",
        f"- 口径：样本表里全部 {coverage['n_eligible']:,} 个入窗样本，每个取决策时刻 t 的分钟窗口 [t − 24h, t)（{WINDOW_SLOTS} 个槽）；"
        f"{coverage['note']}。本报告只读面板与网格导出产物，不训练、不回测、不进任何计分",
        "",
    ]
    main = coverage["selections"]["trade_utc00"]
    rows = [row for split in COVERAGE_SPLIT for row in _monthly_rows(main[split], coverage["months"], split)]
    lines += [
        f"## 1. {COVERAGE_SELECTIONS['trade_utc00']}：逐月 × 样本外起点前 / 样本外窗内", "",
        md_table(("月", "分区", *COVERAGE_COLUMNS), rows), "",
    ]
    number = 2
    for name, per_fold in (coverage.get("folds") or {}).items():
        lines += [
            f"## {number}. {COVERAGE_SELECTIONS[name]}：逐折 × 拟合 / 验证 / 测试", "",
            "分区与训练完全相同（同一套切分给出的每折行下标；拟合 / 验证只收训练目标有效的入窗样本，测试段在训练 / 交易币池解耦时只收交易池成员）。"
            "每一折的「拟合」行就是模型在这一折里拿去拟合（也是估计分钟通道均值 / 标准差）的全部样本。", "",
            md_table(
                ("折", "测试窗起", "测试窗止", "分区", *COVERAGE_COLUMNS),
                [
                    (str(fold["fold"] + 1), str(fold["test_start"])[:10], str(fold["test_end"])[:10], label, *_totals_cells(fold[split]))
                    for fold in per_fold for split, label in COVERAGE_FOLD_SPLIT.items()
                ],
            ), "",
        ]
        number += 1
    rows = [
        _totals_row(COVERAGE_SELECTIONS[name], split, block[f"slice_{split}"])
        for name, block in coverage["selections"].items() for split in COVERAGE_SPLIT
        if split == "test" or block[f"slice_{split}"]["n"]
    ]
    lines += [
        f"## {number}. {coverage['slice']['start']} ~ {coverage['slice']['end']} 完整覆盖补充切片", "",
        f"切片整个落在样本外窗内，所以只列「{COVERAGE_SPLIT['test']}」的行；它不缩短主计分窗。", "",
        md_table(("选样", "分区", *COVERAGE_COLUMNS), rows), "",
        f"## {number + 1}. 全窗汇总（三种选样 × 分区）", "",
        md_table(
            ("选样", "分区", *COVERAGE_COLUMNS),
            [_totals_row(COVERAGE_SELECTIONS[name], split, {**_flatten_counts(block[split])}) for name, block in coverage["selections"].items() for split in COVERAGE_SPLIT],
        ), "",
    ]
    return "\n".join(lines) + "\n"


def _totals_cells(totals: dict[str, Any]) -> tuple[str, ...]:
    """一组汇总计数的覆盖率各格（不带行首的标签列）。"""
    return _coverage_row(
        totals["n"], totals["n_empty_window"], {**{name: totals[name]["valid_slots"] for name in VALUE_COLUMNS}, "any": totals["any"]["valid_slots"]},
        {**{name: totals[name]["hours_any"] for name in VALUE_COLUMNS}, "any": totals["any"]["hours_any"]},
    )


def _flatten_counts(block: dict[str, Any]) -> dict[str, Any]:
    """把逐月统计（每个键是逐月列表）汇总成与 ``_slice_totals`` 同构的一组数。"""
    out: dict[str, Any] = {"n": int(sum(block["n"])), "n_empty_window": int(sum(block["n_empty_window"]))}
    for name in (*VALUE_COLUMNS, "any"):
        out[name] = {"valid_slots": int(sum(block[name]["valid_slots"])), "hours_any": int(sum(block[name]["hours_any"]))}
    return out


__all__ = [
    "COVERAGE_COLUMNS", "COVERAGE_SELECTIONS", "COVERAGE_SPLIT", "DASH", "RESEARCH_WINDOW_END", "RESEARCH_WINDOW_FROM_PHASE", "RESEARCH_WINDOW_NOTE", "RESEARCH_WINDOW_START", "STAGE_P9", "Section",
    "blank", "clock", "coverage_markdown", "fmt", "inventory_markdown", "inventory_sections", "jsonable", "make_console", "markdown_report", "md_table", "mult",
    "pct", "research_window_note", "rich_tables", "span", "summary_header", "summary_markdown", "summary_sections", "yamlable",
]
