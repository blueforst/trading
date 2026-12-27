"""【统计套利 · 报告】运行汇总的 Markdown（``summary.md``）与终端分段输出；全部由汇总 JSON 插值，不写死任何数字。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MAKER = "maker"


def _num(value: Any, digits: int = 3, signed: bool = False) -> str:
    return "—" if value is None else format(float(value), f"+.{digits}f" if signed else f".{digits}f")


def _pct(value: Any, digits: int = 2, signed: bool = False) -> str:
    return "—" if value is None else (format(float(value), f"+.{digits}%") if signed else format(float(value), f".{digits}%"))


def _int(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}"


def _table(header: tuple[str, ...] | list[str], rows: list[tuple[str, ...]], *, left: int = 1) -> list[str]:
    """Markdown 表：前 ``left`` 列左对齐，其余右对齐。"""
    lines = ["| " + " | ".join(header) + " |", "|" + ":---|" * left + "---:|" * (len(header) - left)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _tier_order(tags: list[str]) -> list[str]:
    return sorted(tags, key=lambda tag: (tag == MAKER, float(tag.rstrip("%")) / 100.0 if tag != MAKER else 0.0))


def summary_markdown(summary: Mapping[str, Any]) -> str:
    """运行汇总的 Markdown（``summary.md``）。"""
    levels, base_tag = summary["levels"], summary["cost"]["base_tag"]
    base = levels[base_tag]
    regime = summary["regime"]
    regime_text = "无" if regime is None else f"{regime['code']}（缩放过的决策点 {_int(regime['n_scaled'])} / {_int(regime['n_decisions'])}）"
    maker_fills = _int(levels[MAKER]["counts"]["n_maker_fills"]) if MAKER in levels else "—"
    top3 = base["concentration"]["top3"]
    rows: list[str] = []
    rows += [f"# 统计套利 · `{summary['run_id']}` · {summary['config_line']}", ""]
    if summary.get("cell"):  # Regime 叠加格：来源运行与外部 Regime 的代号由包外的入口写进汇总
        rows.append(f"- 格 `{summary['cell']}`（阶段二十六 Track 3）：来源运行 `{summary['source_run']}`，Regime 乘数 `{summary['regime']['code']}` 在包外算好传入")
    rows += [
        f"- 阶段：{summary['stage']}" + ("（合成行情冒烟，指标没有实际意义）" if summary["smoke"] else ""),
        f"- 样本外窗：{summary['window']['oos_start'][:10]} ~ {summary['window']['oos_end'][:10]}（{_int(summary['window']['n_days'])} 天，{_int(summary['window']['n_decisions'])} 个决策点）；"
        f"面板 `{summary['data']['source']}`（{summary['data']['start'][:10]} ~ {summary['data']['end'][:10]}，封存盲测集一个字节都没有读）",
        f"- 币池：月度成熟币池成员数最少 {_int(summary['universe']['pool_size_min'])} / 中位 {_num(summary['universe']['pool_size_median'], 1)} / 最多 {_int(summary['universe']['pool_size_max'])}，"
        f"窗口内进过池子的合约 {_int(summary['universe']['n_pool_symbols'])} 个",
        f"- 信号：`{summary['signals']['kind']}`"
        + (f"（K = {summary['signals']['n_components']}）" if summary["signals"]["n_components"] is not None else "")
        + f"，主相位 {_int(summary['signals']['n_signal_hours'])} 个决策时点 × 平均每时点 {_num(summary['signals']['mean_rows_per_hour'], 1)} 个信号"
        f"（信号表 {_int(summary['signals']['n_rows'])} 行，含敏感性相位）",
        f"- Regime 叠加：{regime_text}",
        "",
        "## 各成本档（5 年全期）",
        "",
    ]
    rows += _table(
        ("成本档", "净夏普", "年化收益", "累计净收益", "日线最大回撤", "小时最大回撤", "年化单边换手", "价格损益", "资金费", "手续费", "期末浮动", "恒等式误差"),
        [
            (
                tag, _num(block["metrics"]["sharpe"]), _pct(block["metrics"]["ann_return"]), _pct(block["metrics"]["total_return"], signed=True),
                _pct(block["metrics"]["max_drawdown"]), _pct(block["metrics"]["max_drawdown_hourly"]), f"{_num(block['turnover']['annual_one_way_turnover'], 1)}×",
                _num(block["pnl"]["sum_price_pnl"], 4, signed=True), _num(block["pnl"]["sum_funding"], 4, signed=True), _num(-block["pnl"]["sum_fees"], 4, signed=True),
                _num(block["pnl"]["unrealized_end"], 4, signed=True), f"{block['identity_error']:.1e}",
            )
            for tag, block in ((tag, levels[tag]) for tag in _tier_order(list(levels)))
        ],
    )
    rows += ["", "## 分段（基准档，日权益按段起点重新基化）", ""]
    rows += _table(
        ("段", "天数", "净夏普", "年化收益", "累计净收益", "日线最大回撤"),
        [(summary["segments"][k]["label"], _int(part["n_days"]), _num(part["sharpe"]), _pct(part["ann_return"]), _pct(part["total_return"], signed=True), _pct(part["max_drawdown"]))
         for k, part in ((k, base["segments"][k]) for k in base["segments"])],
    )
    rows += ["", "## 相位敏感性（基准档，只描述）", ""]
    rows += _table(
        ("相位", "净夏普", "累计净收益", "日线最大回撤", "年化单边换手"),
        [(phase, _num(block["sharpe"]), _pct(block["total_return"], signed=True), _pct(block["max_drawdown"]), f"{_num(block['annual_one_way_turnover'], 1)}×")
         for phase, block in summary["phases"].items()],
    )
    counts = base["counts"]
    rows += [
        "", "## 基准档的执行计数与敞口", "",
        f"- 决策点 {_int(counts['n_decisions'])}（没有信号的 {_int(counts['n_skipped'])}）、指令 {_int(counts['n_orders'])}、成交 {_int(counts['n_fills'])}"
        f"（Maker 档按开盘成交 {maker_fills} 笔）、缺线顺延 {_int(counts['n_deferred'])}；",
        f"- 退池平仓 {_int(counts['n_exit_pool'])}、超时平仓 {_int(counts['n_exit_time'])}、缺线强平 {_int(counts['n_stale_closes'])}、资金费拦截的新开 {_int(counts['n_funding_blocked'])}；",
        f"- 决策时点最大总杠杆 {_num(base['max_target_leverage'])} / 盯市最大 {_num(base['max_mtm_leverage'])}，决策时点最大净敞口 {_num(base['max_net_exposure'])} / 盯市最大 {_num(base['max_mtm_net_exposure'])}；",
        f"- 组合波动缩放：缩放过的决策点 {_int(base['vol_scale']['n_scaled'])} / {_int(base['vol_scale']['n_decisions'])}，最小 {_num(base['vol_scale']['min'])}、中位 {_num(base['vol_scale']['median'])}；"
        f"逐币种净损益 Top-3 占比 {_pct(top3['share_of_net'] if top3 else None)}。",
        "",
    ]
    return "\n".join(rows)


def report_sections(summary: Mapping[str, Any]) -> list[str]:
    """终端里另打印的几行（汇总的抬头与基准档的关键指标）。"""
    base = summary["levels"][summary["cost"]["base_tag"]]
    return [
        summary["config_line"],
        f"基准档 {summary['cost']['base_tag']}：净夏普 {_num(base['metrics']['sharpe'])}，累计净收益 {_pct(base['metrics']['total_return'], signed=True)}，"
        f"日线最大回撤 {_pct(base['metrics']['max_drawdown'])}，年化单边换手 {_num(base['turnover']['annual_one_way_turnover'], 1)}×，恒等式误差 {base['identity_error']:.1e}",
    ]


__all__ = ["report_sections", "summary_markdown"]
