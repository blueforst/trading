"""【独立 AI 线 · 阶段十六】横向对比与报告：Step 1 换手归因（:func:`build_turnover_report`）与 Step 2 交易成本感知训练第一批
（:func:`build_cost_aware_report`）。

只读：Step 1 的报告只读诊断脚本落盘的两份汇总（``turnover_detail.json``：四条源账本的归因；``turnover_control.json``：不反手对照的
配对统计），不重放、不重算；缺任何一份即报错（阶段十六的任务书要求归因之前先对账，对账不过的账本在诊断脚本那里就已经报错）。
Step 2 的报告只读六场（`G2-0` / `C0` 与第一批四场）的入库汇总与本地基准档明细：六项判定、配对 Bootstrap、相关性与时代切片沿用
阶段十四 / 十五已入库的同一套函数（:mod:`src.indep_ai.compare_p9`），只新增「无用交易」统计与暴露判读。
规格书：docs/PHASE16_COST_AWARE_SPEC.md 第 2 / 5 节。全部数字从汇总与明细里取，报告文字只做插值。
"""
from __future__ import annotations

import dataclasses
import json
import statistics

import numpy as np
import polars as pl
import yaml
from datetime import datetime, timezone
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..config import DEV_SEALED_FROM
from . import backtester as bt
from . import compare_p9 as c9
from . import cost_aware as ca
from .report import clock, fmt, md_table, pct
from .turnover import (
    ACCOUNT_CAUSES, CONTROL_NAME, DETAIL_NAME, G_ACCOUNT, G_ACTIVE, G_FORCED, G_MULTI, G_UNKNOWN, OUT_DIR,
    T_EXIT, T_EXIT_FILTER, T_EXIT_FLIP, T_EXIT_POOL, T_OPEN, T_REVERSE_CLOSE, T_REVERSE_OPEN, T_RESIZE_OTHER, T_STALE, group_of,
)

STAGE = "阶段十六 换手归因与交易成本感知训练"
TURNOVER_REPORT = "turnover_attribution"  # reports/indep_ai/phase16_cost_aware/turnover_attribution.{md,json}
P16_RUN_PREFIX = "p16_"
# Step 1 的四条源账本与各自的不反手对照（都是已入库的运行；对照只换 trading.no_reversal 一个开关）
TURNOVER_RUNS: tuple[dict[str, str], ...] = (
    {"code": "G2-0", "run_id": "p13a_base", "control": "p16_nr_g2_0", "model": "P13_BASE：LightGBM（3 组 × 3 种子集成）"},
    {"code": "M0", "run_id": "p14_g2_p", "control": "p16_nr_m0", "model": "G2-P：多任务 MLP 28 维 → 96 → 64，5 个头（9,637 参数）"},
    {"code": "M2", "run_id": "p15_m2_mlp_384", "control": "p16_nr_m2", "model": "多任务 MLP 384 → 256（112,261 参数）"},
    {"code": "A1", "run_id": "p15_a1_mlp_192_micro", "control": "p16_nr_a1", "model": "多任务 MLP 192 → 128 + 6 维 5m 聚合特征（32,709 参数）"},
)
KIND_LABELS: dict[str, str] = {"open": "开仓", "reverse": "反手（平旧腿 + 建新腿）", "resize": "同向调仓", "exit": "平仓", "exit_flip": "不反手对照的转平仓", "exit_pool": "退池", "stale_close": "缺线强平"}
GROUP_ORDER: tuple[str, ...] = (G_ACTIVE, G_ACCOUNT, G_MULTI, G_FORCED, G_UNKNOWN)


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def load_turnover_inputs(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """读诊断脚本落盘的两份汇总；缺文件、缺任何一场的归因或对照即报错。"""
    folder = Path(root) / OUT_DIR
    detail_path, control_path = folder / DETAIL_NAME, folder / CONTROL_NAME
    if not detail_path.exists():
        raise FileNotFoundError(f"缺少 {detail_path.as_posix()}：先跑 scripts/diagnose_phase16_turnover.py sources")
    if not control_path.exists():
        raise FileNotFoundError(f"缺少 {control_path.as_posix()}：先跑 scripts/diagnose_phase16_turnover.py controls")
    detail = json.loads(detail_path.read_text(encoding="utf-8"))
    control = json.loads(control_path.read_text(encoding="utf-8"))
    for run in TURNOVER_RUNS:
        if run["run_id"] not in detail.get("runs", {}):
            raise ValueError(f"{DETAIL_NAME} 里没有 {run['run_id']} 的归因")
        if run["run_id"] not in control.get("runs", {}):
            raise ValueError(f"{CONTROL_NAME} 里没有 {run['run_id']} 的不反手对照配对")
    return detail, control


def _shares(block: Mapping[str, Any]) -> dict[str, float]:
    fees = float(block["fees"]) if block["fees"] else 1.0
    by_trigger = block["by_trigger"]

    def share(*labels: str) -> float:
        return sum(float(by_trigger[name]["fees"]) for name in labels if name in by_trigger) / fees

    return {
        "open": share(T_OPEN), "exit": share(T_EXIT, T_EXIT_FILTER), "reverse": share(T_REVERSE_CLOSE, T_REVERSE_OPEN),
        "resize": sum(float(item["fees"]) for label, item in by_trigger.items() if label.startswith("同向调仓")) / fees,
        "resize_mechanical": share(T_RESIZE_OTHER), "forced": share(T_EXIT_POOL, T_STALE),
        "filter_exit_flip": share(T_EXIT_FILTER, T_EXIT_FLIP),
        **{group: float(block["by_group"].get(group, {"fees": 0.0})["fees"]) / fees for group in GROUP_ORDER},
    }


def turnover_verdict(detail: Mapping[str, Any], control: Mapping[str, Any]) -> dict[str, Any]:
    """一页结论的判定（纯函数，单测逐分支覆盖）。

    每条账本取三个集成组的手续费占比中位数，回答三件事：
    1. 手续费主要花在哪（开仓 / 平仓 / 反手 / 同向调仓 / 强制退出 五类里占比最大的一类）；
    2. 主成本是否来自「可避免的主动反手 / 同向调仓」（反手 + 同向调仓的占比是否超过开仓 + 平仓的占比；不是就在报告里显著标出）；
    3. 同向调仓里有多少是机械调仓（状态机拿流水线之前的定仓权重去比账户级缩放后的仓位，出了死区、随即被缩回去）。
    不反手对照只描述：对照相对原账本的手续费 / 税前盈亏 / 净盈亏变化的方向与幅度，以及逐段配对的避亏 / 少赚。"""
    runs: dict[str, Any] = {}
    keys = ("open", "exit", "reverse", "resize", "resize_mechanical", "forced", "filter_exit_flip", *GROUP_ORDER)
    for run in TURNOVER_RUNS:
        blocks = list(detail["runs"][run["run_id"]]["groups"].values())
        per_group = [_shares(block) for block in blocks]
        shares = {key: _median([item[key] for item in per_group]) for key in keys}
        pairs = control["runs"][run["run_id"]]["groups"]
        deltas = [pair["delta_control_minus_original"] for pair in pairs.values()]
        runs[run["code"]] = {
            "shares": shares,
            "largest": max(("open", "exit", "reverse", "resize", "forced"), key=lambda key: shares[key]),
            "avoidable_dominates": bool(shares["reverse"] + shares["resize"] > shares["open"] + shares["exit"]),
            "control": {
                "fees_delta_median": _median([float(item["fees"]) for item in deltas]),
                "pre_fee_pnl_delta_median": _median([float(item["pre_fee_pnl"]) for item in deltas]),
                "net_pnl_delta_median": _median([float(item["net_pnl"]) for item in deltas]),
                "avoided_sum": float(sum(pair["avoided"] for pair in pairs.values())),
                "missed_sum": float(sum(pair["missed"] for pair in pairs.values())),
                "n_reversal_legs": int(sum(pair["n_reversal_legs"] for pair in pairs.values())),
                "n_reopened_within": int(sum(pair["n_reopened_within"] for pair in pairs.values())),
                "fees_delta_pct_median": _median([float(item["fees"]) / float(pair["original"]["fees"]) for item, pair in zip(deltas, pairs.values(), strict=True)]),
                "net_delta_signs": sorted({int(np.sign(float(item["net_pnl"]))) for item in deltas}),
                "pre_fee_delta_signs": sorted({int(np.sign(float(item["pre_fee_pnl"]))) for item in deltas}),
            },
        }
    pooled = {key: _median([runs[code]["shares"][key] for code in runs]) for key in keys}
    return {
        "per_run": runs,
        "pooled_shares": pooled,
        "pooled_largest": max(("open", "exit", "reverse", "resize", "forced"), key=lambda key: pooled[key]),
        "pooled_avoidable_dominates": bool(pooled["reverse"] + pooled["resize"] > pooled["open"] + pooled["exit"]),
    }


LARGEST_LABELS: dict[str, str] = {"open": "开仓", "exit": "平仓", "reverse": "反手", "resize": "同向调仓", "forced": "强制退出"}
CATEGORY_LABELS: dict[str, str] = {"open": "开仓", "exit": "信号平仓（含过滤降级的平仓）", "reverse": "反手（平旧腿 + 建新腿）", "resize": "同向调仓", "forced": "强制退出（退池 + 缺线强平）"}
WINDOW_NOTE = "窗口性质：历史研究对照窗（开发与内部验证池；2021-03 ~ 2026-05 的开发验证窗同属开发期对照，不是未见样本外的证据）"


def _pct(value: float, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def _signed(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:+.{digits}f}"


def _plain(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _rel(path: str) -> str:
    """面板目录按仓库根目录写成相对路径（入库报告里不出现本机绝对路径）。"""
    parts = Path(path).parts
    return "/".join(parts[parts.index("outputs"):]) if "outputs" in parts else path


def _stamp(iso: str) -> str:
    """ISO 时间 → ``2021-03-01 23:00``（整点省略时刻）。"""
    head, _, tail = iso[:16].partition("T")
    return head if tail in ("00:00", "") else f"{head} {tail}"


def build_turnover_report(root: Path, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "") -> dict[str, Any]:
    """Step 1 报告的数据（JSON 的内容）：四条源账本的归因 + 不反手对照 + 一页结论 + 对账结果。``gate_1`` 是调用方如实告知的
    Gate 1 结论（pytest 全绿、Ruff 零新增告警；缺省 unknown），只记录、不自行判定。"""
    if gate_1 not in ("passed", "failed", "unknown"):
        raise ValueError(f"gate_1 只能是 passed / failed / unknown，得到 {gate_1!r}")
    detail, control = load_turnover_inputs(Path(root))
    runs = []
    for run in TURNOVER_RUNS:
        attribution = detail["runs"][run["run_id"]]
        runs.append({
            "code": run["code"], "run_id": run["run_id"], "control_run_id": run["control"], "model": run["model"],
            "config_line": attribution["config_line"], "attribution": attribution, "control": control["runs"][run["run_id"]],
        })
    return {
        "created_at": (created_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"), "stage": STAGE, "step": "Step 1 · 换手归因",
        "spec": "docs/PHASE16_COST_AWARE_SPEC.md 第 2 节", "window": detail["window"], "data": detail["data"], "window_note": WINDOW_NOTE,
        "gate_1": {"status": gate_1, "note": gate_1_note},
        "runs": runs, "verdict": turnover_verdict(detail, control), "position_episodes_check": detail["position_episodes_check"],
        "reconciliation": {
            run["code"]: {rep: {"passed": block["reconciliation"]["passed"], "n_checks": block["reconciliation"]["n_checks"], "identity": block["identity"]}
                          for rep, block in detail["runs"][run["run_id"]]["groups"].items()}
            for run in TURNOVER_RUNS
        },
    }


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(":" + "-" * 3 for _ in header) + " |", *("| " + " | ".join(row) + " |" for row in rows)]


def render_turnover_markdown(data: Mapping[str, Any]) -> str:
    """Step 1 报告的 Markdown（与 JSON 同源；只插值，不含任何计算）。"""
    verdict, runs = data["verdict"], data["runs"]
    pooled = verdict["pooled_shares"]
    lines = [
        f"# {data['step']}：手续费花在哪", "", f"> {data['window_note']}", "",
        f"- 生成时间：{data['created_at']}；规格书：{data['spec']}；阶段：{data['stage']}",
        f"- 数据：面板 `{_rel(data['data']['panel'])}`，{_stamp(data['data']['panel_start'])} ~ {_stamp(data['data']['panel_end'])} UTC（开发与内部验证池，"
        f"封存起点 {_stamp(data['data']['sealed_from'])}，零读取）；样本外窗口 {_stamp(data['window']['oos_start'])} ~ {_stamp(data['window']['oos_end'])} UTC，"
        f"{data['window']['n_folds']} 折 × {data['window']['n_months'] // data['window']['n_folds']} 个月，拟合起点 {_stamp(data['window']['fit_start'])}；"
        f"基准成本档 0.08%，初始净值 1",
        f"- Gate 1（调用方如实告知）：{data['gate_1']['status']}" + (f"——{data['gate_1']['note']}" if data["gate_1"]["note"] else ""), "",
        "## 一、一页结论", "",
        f"- **手续费主要花在哪**（四条账本 × 三个集成组的手续费占比中位数）：开仓 {_pct(pooled['open'])}、平仓 {_pct(pooled['exit'])}、"
        f"反手 {_pct(pooled['reverse'])}（平旧腿 + 建新腿）、同向调仓 {_pct(pooled['resize'])}、强制退出 {_pct(pooled['forced'])}——"
        f"占比最大的一类是「{LARGEST_LABELS[verdict['pooled_largest']]}」。",
    ]
    if verdict["pooled_avoidable_dominates"]:
        lines.append(f"- **主成本来自可避免的主动反手 / 同向调仓**：反手 + 同向调仓合计 {_pct(pooled['reverse'] + pooled['resize'])}，高于开仓 + 平仓的 {_pct(pooled['open'] + pooled['exit'])}。")
    else:
        lines.append(
            f"- **⚠ 主成本不是来自可避免的主动反手 / 同向调仓**：反手 + 同向调仓合计 {_pct(pooled['reverse'] + pooled['resize'])}，低于开仓 + 平仓的 "
            f"{_pct(pooled['open'] + pooled['exit'])}——手续费的大头是开仓 / 平仓本身的换手（开仓、平仓的成交名义各占约三分之一），不是反手；"
            f"同向调仓里另有 {_pct(pooled['resize_mechanical'])} 是机械调仓（见第四节）。"
        )
    lines += ["", "各账本的手续费占比（三个集成组的中位数）：", ""]
    rows = []
    for run in runs:
        shares = verdict["per_run"][run["code"]]["shares"]
        rows.append([f"`{run['code']}`", *(_pct(shares[key]) for key in ("open", "exit", "reverse", "resize", "resize_mechanical", "forced", G_ACCOUNT))])
    lines += _table(["账本", "开仓", "平仓", "反手", "同向调仓", "其中机械调仓", "强制退出", "账户级约束"], rows)
    lines += ["", "**纯规则不反手对照**（同一份预测、同一条规则，只把状态机的反手改成先平旧仓、下一次决策再判断；对照 − 原账本，三个集成组的中位数）：", ""]
    rows = []
    for run in runs:
        item = verdict["per_run"][run["code"]]["control"]
        rows.append([
            f"`{run['code']}`", _signed(item["fees_delta_median"]), _signed(item["pre_fee_pnl_delta_median"]), _signed(item["net_pnl_delta_median"]),
            str(item["n_reversal_legs"]), str(item["n_reopened_within"]), _signed(item["avoided_sum"]), _signed(item["missed_sum"]),
        ])
    lines += _table(["账本", "手续费变化", "税前盈亏变化", "净盈亏变化", "原账本反手新腿段数", "对照 24h 内重开", "避亏（Σ）", "少赚（Σ）"], rows)
    savings = [verdict["per_run"][run["code"]]["control"] for run in runs]
    signs = {sign for item in savings for sign in item["net_delta_signs"]}
    if signs == {-1}:
        direction = "四条账本的净盈亏都下降"
    elif signs == {1}:
        direction = "四条账本的净盈亏都上升"
    else:
        direction = "净盈亏的变化方向不一（三个集成组里有升有降）"
    ratios = [item["avoided_sum"] / item["missed_sum"] for item in savings if item["missed_sum"] > 0.0]
    lines += [
        "",
        f"- **不反手对照怎么读**：对照只省下原手续费的 {_pct(-max(item['fees_delta_pct_median'] for item in savings))} ~ "
        f"{_pct(-min(item['fees_delta_pct_median'] for item in savings))}（各账本三组中位数"
        + (f"；{len(savings)} 条账本的手续费全部下降）" if all(item["fees_delta_pct_median"] < 0.0 for item in savings) else "；各账本有升有降）") + f"；{direction}；"
        f"逐段配对里避亏与少赚同量级（Σ 避亏 / Σ 少赚 = {min(ratios):.2f} ~ {max(ratios):.2f}）——反手不是系统性的亏损来源，"
        "把反手改成「先平、下一次决策再判断」没有稳定改善净结果。",
    ]
    lines += ["", "## 二、按成交动作拆账（基准成本档 0.08%，初始净值 1）", ""]
    for run in runs:
        lines.append(f"### `{run['code']}`（{run['run_id']}）")
        lines.append("")
        rows = []
        for rep, block in run["attribution"]["groups"].items():
            for kind, item in block["by_kind"].items():
                rows.append([rep, KIND_LABELS.get(kind, kind), str(item["n_fills"]), _plain(item["notional"], 2), _pct(item["share_notional"]), _plain(item["fees"]), _pct(item["share_fees"]), _plain(item["median_notional_per_fill"])])
            rows.append([rep, "**合计**", str(block["n_fills"]), _plain(block["notional"], 2), "100.0%", _plain(block["fees"]), "100.0%", ""])
        lines += _table(["组", "成交动作", "笔数", "成交名义", "名义占比", "手续费", "手续费占比", "单笔中位名义"], rows)
        lines.append("")
    lines += ["## 三、触发原因明细", ""]
    for run in runs:
        lines.append(f"### `{run['code']}`")
        lines.append("")
        rows = []
        for rep, block in run["attribution"]["groups"].items():
            for label, item in block["by_trigger"].items():
                rows.append([rep, group_of(label), label, str(item["n_fills"]), _plain(item["notional"], 3), _plain(item["fees"]), _pct(item["share_fees"]), _signed(item["realized"]), _plain(item["median_notional_per_fill"], 4)])
        lines += _table(["组", "五组", "触发原因", "笔数", "成交名义", "手续费", "手续费占比", "了结的价格损益", "单笔中位名义"], rows)
        lines.append("")
    lines += ["## 四、五组归因与账户级约束", ""]
    for run in runs:
        lines.append(f"### `{run['code']}`")
        lines.append("")
        rows = []
        for rep, block in run["attribution"]["groups"].items():
            for group in GROUP_ORDER:
                if group in block["by_group"]:
                    item = block["by_group"][group]
                    rows.append([rep, group, str(item["n_fills"]), _plain(item["notional"], 3), _plain(item["fees"]), _pct(item["share_fees"]), _signed(item["realized"])])
        lines += _table(["组", "五组", "笔数", "成交名义", "手续费", "手续费占比", "了结的价格损益"], rows)
        rows = []
        for rep, block in run["attribution"]["groups"].items():
            for name, _ in (*ACCOUNT_CAUSES, ("state_machine_with_account_scaling", "")):
                item = block["account_causes"][name]
                label = "状态机调仓的目标另被账户级约束改写" if name == "state_machine_with_account_scaling" else name
                rows.append([rep, label, str(item["n_fills"]), _plain(item["fees"])])
        lines += ["", "同向调仓里起作用的账户级约束（一笔可以同时被多种约束改写）：", ""]
        lines += _table(["组", "约束", "笔数", "手续费"], rows)
        lines.append("")
    lines += ["## 五、纯规则不反手对照（逐集成组；对照 − 原账本）", ""]
    for run in runs:
        lines.append(f"### `{run['code']}`（原账本 `{run['run_id']}`，对照 `{run['control_run_id']}`）")
        lines.append("")
        rows = []
        for rep, pair in run["control"]["groups"].items():
            before, after = pair["original"], pair["control"]
            rows.append([
                rep, str(before["n_fills"]), str(after["n_fills"]), _plain(before["notional"], 1), _plain(after["notional"], 1), _plain(before["fees"]), _plain(after["fees"]),
                _signed(before["pre_fee_pnl"]), _signed(after["pre_fee_pnl"]), _signed(before["net_pnl"]), _signed(after["net_pnl"]), _pct(-before["max_drawdown_daily"]), _pct(-after["max_drawdown_daily"]),
            ])
        lines += _table(["组", "笔数（原）", "笔数（对照）", "成交名义（原）", "成交名义（对照）", "手续费（原）", "手续费（对照）", "税前盈亏（原）", "税前盈亏（对照）", "净盈亏（原）", "净盈亏（对照）", "日线最大回撤（原）", "日线最大回撤（对照）"], rows)
        rows = []
        for rep, pair in run["control"]["groups"].items():
            rows.append([
                rep, str(pair["n_reversal_legs"]), str(pair["n_reopened_within"]), str(pair["n_reversal_long"]), _signed(pair["orig_legs_net"]), _signed(pair["ctrl_matched_net"]),
                _signed(pair["avoided"]), _signed(pair["missed"]),
            ])
        lines += ["", "逐段配对（原账本每一段由反手建新腿开始的持仓段 vs 对照账本 24 小时内在同一合约上重开的那一段）：", ""]
        lines += _table(["组", "反手新腿段数", "对照 24h 内重开", "其中做多段", "原新腿段净损益 Σ", "对照重开段净损益 Σ", "避亏 Σ", "少赚 Σ"], rows)
        rows = [[rep, ", ".join(f"{KIND_LABELS.get(kind, kind)} {count}" for kind, count in pair["control"]["by_kind"].items())] for rep, pair in run["control"]["groups"].items()]
        lines += ["", "对照账本的成交动作分布：", ""]
        lines += _table(["组", "动作 × 笔数"], rows)
        lines.append("")
    lines += ["## 六、对账（先对账再看归因）", ""]
    rows = []
    for code, groups in data["reconciliation"].items():
        for rep, item in groups.items():
            rows.append([f"`{code}`", rep, "通过" if item["passed"] else "**未通过**", str(item["n_checks"]), f"{item['identity']['notional']:.1e}", f"{item['identity']['fees']:.1e}", f"{item['identity']['realized']:.1e}"])
    lines += _table(["账本", "组", "对账", "对账项", "拆腿恒等式 · 名义", "拆腿恒等式 · 费用", "拆腿恒等式 · 了结损益"], rows)
    rows = []
    for run in runs:
        for rep, item in data["position_episodes_check"].get(run["run_id"], {}).items():
            rows.append([
                f"`{run['code']}`", rep, str(item["position_episodes_n"]), str(item["opens_plus_reverses"]), str(item["position_episodes_open_end"]), str(item["ledger_open_end"]),
                str(item["holding_episodes_n"]), str(item["holding_episodes_open_end"]), f"{abs(item['holding_episodes_net_sum'] - item['ledger_net']):.1e}",
            ])
    lines += ["", "持仓段切分的精确性核对（只描述；阶段十六的配对统计只用右半边的精确口径）：", ""]
    lines += _table(["账本", "组", "既有 `position_episodes` 段数", "开仓 + 反手次数", "既有切分 · 期末仍持仓", "账本 `n_open_end`", "`holding_episodes` 段数", "精确切分 · 期末仍持仓", "Σ 段净损益与账本 net 之差（绝对值）"], rows)
    lines += [
        "", "## 七、口径说明", "",
        "- **先对账再看归因**：每条源账本都用本地已落盘的组级样本外预测在基准成本档上带只读决策追踪重放一遍，与入库汇总（损益五项、成交名义、逐日收益、七个计数、窗口首末）"
        "及本地成交 / 账本明细逐项核对，全部通过才做归因；任何一项对不上直接报错。反手比例来自逐笔成交明细，不从汇总均值推断。",
        "- **拆腿**：反手 = 平旧腿（`|成交前数量| × 价`）+ 建新腿（这笔成交的名义 − 平旧腿）；同向加仓只有建新腿，同向减仓与全平只有平旧腿；手续费按腿的名义分摊，"
        "了结的价格损益按账本的平均成本口径全部记在平旧腿上。减仓腿了结的损益会改变剩余持仓的成本，所以只有各桶之和才是整条账本的已实现价格损益，"
        "单看某一桶的正负不代表这一类交易本身的盈亏。",
        "- **触发归因**：把每一腿挂到同一合约、不晚于成交时刻的最近一条带指令的决策记录（指令标签与成交动作逐一核对，对不上的单列为「未匹配」）。"
        "同向调仓再分：状态机要求调仓（定仓权重变化 / 盯市漂移 / 两者）、状态机与缩放后的仓位比较出了死区（机械调仓）、账户级约束（净敞口上限 / 组合波动缩放 / "
        "总杠杆上限逐合约的精确标记）、多因素；退池与缺线强平是强制退出，资金费过滤降级的反手只平不开。",
        "- **机械调仓**（「与缩放后的仓位比较出了死区」）：状态机拿流水线之前的定仓权重去比账户级缩放之后的仓位，差出死区就发调仓指令，账户级约束随即把新目标缩回去，"
        "只剩一笔很小的成交。它是映射层状态机与账户级约束的交互造成的，不是信号本身的换手；本轮只如实归因，不改任何规则（保护性规则不得为了改善换手而关闭），"
        "是否修订映射规则留待研发团队裁定。",
        "- **不反手对照**是纯规则的反事实：同一份预测、同一条规则，只把反手改成先平旧仓（`exit_flip`）、下一次决策按原规则重新判断是否开新仓；逐段配对只衡量"
        "「反手的那条新腿 vs 延后到下一次决策再开」的差别，不是两条账本的总差异。",
        "- **只读诊断里的一处既有工程债务（本轮不改，请研发团队裁定）**：`backtester.position_episodes`（阶段十一 / 十四只读诊断用的持仓段切分）按增量累加数量，"
        "反手之后再平仓会留下 1e-13 量级的浮点残渣，使一部分全平不被识别为回到空仓（第六节第二张表：既有切分的段数少于开仓 + 反手次数、期末仍持仓段数多于账本的"
        " `n_open_end`）。阶段十六的配对统计另用精确口径的 `turnover.holding_episodes`（段数 = 开仓 + 反手次数，各段净损益之和与账本 `net` 之差见下表），"
        "不依赖它；阶段十一 / 十四已入库诊断里的持仓段个数与持仓时长受此影响，损益归因不受影响。",
        "",
    ]
    return "\n".join(lines) + "\n"


# ======================================================================================
# Step 2：交易成本感知训练第一批（C0-seq / C1 / C2-gross / C2）的横向对比
# ======================================================================================
COST_REPORT = "comparison"  # reports/indep_ai/phase16_cost_aware/comparison.{md,json}
# (代号, run_id)：唯一参照 G2-0、同一骨架的原训练 C0（= G2-P）与第一批四场（规格书 3；四场与 C0 只差训练目标 / 优化步的切法）
COST_RUNS: tuple[tuple[str, str], ...] = (
    ("G2-0", "p13a_base"), ("C0", "p14_g2_p"), ("C0-seq", "p16_c0_seq"), ("C1", "p16_c1_fee"), ("C2-gross", "p16_c2_gross"), ("C2", "p16_c2_net"),
)
COST_BASE, COST_MLP_BASE = "G2-0", "C0"
COST_CANDIDATES: tuple[str, ...] = ("C0-seq", "C1", "C2-gross", "C2")
# 代号 → (λ_f, λ_g)：与 cost_aware.COST_VARIANTS（配置名 → λ）的登记逐项一致，测试锁定
COST_CODE_OF_VARIANT: dict[str, str] = {"c0_seq": "C0-seq", "c1_fee": "C1", "c2_gross": "C2-gross", "c2_net": "C2"}
COST_VARIANTS: dict[str, tuple[float, float]] = {COST_CODE_OF_VARIANT[name]: (float(fee), float(gross)) for name, (fee, gross) in ca.COST_VARIANTS.items()}
COST_PAIRS: tuple[tuple[str, str, str], ...] = (  # (左侧, 右侧, 说明)：规格书 5 的配对对照，C2 对 C2-gross 是主对照
    ("C2", "C2-gross", "主对照：净损益项里的费用成分（同一初始化、同一条随机数流）"),
    ("C2", "C0-seq", "净损益项相对只做分块顺序训练"),
    ("C1", "C0-seq", "纯费用项相对只做分块顺序训练"),
    ("C0-seq", "C0", "分块顺序训练相对原小批量训练（同样的监督项）"),
)
COST_CANDIDATE_VS_BASE: tuple[tuple[str, str], ...] = tuple((code, COST_BASE) for code in COST_CANDIDATES)  # 四个候选各对唯一参照 G2-0
P16_PROMOTION: dict[str, float] = dict(c9.P14_PROMOTION)  # 任务书：晋级核对沿用原 G2 六项门槛，唯一参照 G2-0
P16_CHECKS: tuple[tuple[str, str], ...] = c9.P14_CHECKS
P16_BOOT: dict[str, Any] = dict(c9.P14_BOOT)  # 10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间
P16_RECENT = c9.P14_RECENT  # 2023-12 ~ 2026-05
EXPOSURE_DROP = 0.05  # 「改善是否来自暴露下降」的机械判读：平均总敞口或持仓小时占比下降超过 5%（口径说明里登记）
COST_LOCKED: dict[str, Any] = dataclasses.asdict(ca.CostAwareParams())  # 四份配置登记的常数（与 cost_aware 的缺省值逐项一致）


def _read_cost_summary(root: Path, run_id: str) -> dict[str, Any]:
    return c9._read_summary(Path(root) / c9.AI_DIR / run_id / "summary.json")


def load_p16_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一场阶段十六 Step 2 运行（或只读参照）的入库汇总：:func:`src.indep_ai.compare_p9.load_p15_run` 的全部内容，外加交易成本感知
    训练的登记——汇总 ``model.cost_aware`` 块与每个成员、每一折的 ``cost_aware`` 登记（块数、恒等式误差上限、最佳轮的 g / f）。"""
    run = c9.load_p15_run(code, run_id, root)
    summary = _read_cost_summary(Path(root), run_id)
    folds: dict[str, Any] = {}
    for group in run["seeds"]:
        for member, items in ((summary["runs"][group].get("training") or {}).get("members") or {}).items():
            folds[str(member)] = [
                {"fold": item.get("fold"), "best_epoch": item.get("best_epoch"), "n_epochs": item.get("n_epochs"), "val_loss": item.get("val_loss"), "registered": item.get("cost_aware") is not None,
                 **{key: (item.get("cost_aware") or {}).get(key) for key in ("n_chunks", "n_decision_rows", "identity_max")}, "best": (item.get("cost_aware") or {}).get("best")}
                for item in items
            ]
    run.update(
        cost_aware=(summary.get("model") or {}).get("cost_aware"), cost_folds=folds,
        calibration_block=summary.get("calibration"), upgrade_block=summary.get("upgrade"),
    )
    return run


def cost_registration(run: dict[str, Any]) -> dict[str, Any] | None:
    """一场运行登记的交易成本感知常数（关闭时 None）。"""
    return run["cost_aware"]


def check_p16_cost_runs(models: dict[str, dict[str, Any]], root: Path) -> dict[str, Any]:
    """受控实验自洽核对（阶段十六 Step 2）：窗口 / 折数 / 映射 / 集成分组 / 封存声明 / D0 状态机常数 / MLP 骨架常数 / 成本感知登记逐场
    核对，任何一项对不上直接报错；返回 ``{window, kinds, sealed, runs, cost_aware}``。"""
    if list(models) != [code for code, _ in COST_RUNS]:
        raise ValueError(f"阶段十六 Step 2 的实验集合不是登记的 {[code for code, _ in COST_RUNS]}")
    windows = {(m["window"]["oos_start"], m["window"]["oos_end"], m["window"]["n_folds"]) for m in models.values()}
    if len(windows) != 1:
        raise ValueError("各场的样本外窗口 / 折数不一致，不能同台对比")
    window = next(iter(models.values()))["window"]
    if (str(window["oos_start"])[:10], str(window["oos_end"])[:10], int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"样本外窗口 {window['oos_start']} ~ {window['oos_end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    base_mapping = models[COST_BASE]["mapping"]
    if (base_mapping.get("decision_hours"), base_mapping.get("signal_mode"), base_mapping.get("weight_state_mode"),
            base_mapping.get("net_exposure_cap"), base_mapping.get("portfolio_vol_target_ann")) != (24, "cs_demean", "mtm", 0.20, 0.15):
        raise ValueError(f"交易映射不是锁定的 24H 决策 + cs_demean + mtm + 净敞口上限 0.20 + 组合波动目标 0.15：{base_mapping}")
    details: dict[str, Any] = {"window": dict(window), "kinds": {}, "sealed": True, "runs": {}, "cost_aware": {}}
    for code, run in models.items():
        want_kind = "lgbm" if code == COST_BASE else "mlp_multitask"
        if run["kind"] != want_kind:
            raise ValueError(f"{code} 的模型 {run['kind']!r} 不是登记的 {want_kind!r}")
        if run["mapping"] != base_mapping:
            raise ValueError(f"{code} 的交易映射与 G2-0 不一致：{run['mapping']}")
        if [tuple(g["seeds"]) for g in run["ensemble"]["groups"]] != list(c9.P11_LOCKED_GROUPS):
            raise ValueError(f"{code} 的集成分组与锁定的三组不符")
        if (run["funding_filter_block"] or {}).get("cap") != c9.P11_FUNDING_CAP:
            raise ValueError(f"{code} 的资金费过滤阈值不是沿用的 {c9.P11_FUNDING_CAP}")
        if run["calibration_block"] or (run["upgrade_block"] or {}).get("crash_guard"):
            raise ValueError(f"{code} 登记了 D1 校准或崩盘防线：成本感知训练只在 D0 规则上定义")
        if run.get("reused_predictions_from") is not None:
            raise ValueError(f"{code} 应为本场训练（无预测复用），却登记了复用来源 {run['reused_predictions_from']}")
        snapshot = yaml.safe_load((Path(root) / c9.AI_DIR / run["run_id"] / "config_snapshot.yaml").read_text(encoding="utf-8"))["config"]
        data, trading = snapshot.get("data") or {}, snapshot.get("trading") or {}
        if str(data.get("sealed_from", ""))[:10] != DEV_SEALED_FROM.date().isoformat() or str(data.get("end", ""))[:10] != c9.P13_DEV_END:
            raise ValueError(f"{run['run_id']} 的配置没有把数据右端封在 {c9.P13_DEV_END}（sealed_from = {DEV_SEALED_FROM.isoformat()}）")
        if data.get("panel_dir") != f"{c9.DETAILS_DIR}/p13a_dev_panels/panel":  # 阶段九的隔离锁：本模块的字符串常量里不得出现其他分支产物的路径记号
            raise ValueError(f"{run['run_id']} 的面板目录 {data.get('panel_dir')!r} 不是 data_ext 导出的开发验证面板")
        if run["window"].get("panel_end") and datetime.fromisoformat(str(run["window"]["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run['run_id']} 的样本外窗口右端 {run['window']['panel_end']} 不在封存起点之前")
        if trading.get("rebalance_deadband") != 0.03 or float(trading.get("entry_thresh", 0)) != 0.002 or float(trading.get("exit_thresh", 0)) != 0.0004:
            raise ValueError(f"{run['run_id']} 的 D0 状态机常数不是锁定的 0.0020 / 0.0004 / 0.03")
        if trading.get("no_reversal"):
            raise ValueError(f"{run['run_id']} 打开了不反手对照：成本感知训练第一批全部在原状态机上")
        model_block = snapshot.get("model") or {}
        registered = run["cost_aware"]
        want = None if code in (COST_BASE, COST_MLP_BASE) else {**COST_LOCKED, "lambda_fee": COST_VARIANTS[code][0], "lambda_gross": COST_VARIANTS[code][1]}
        if registered != want:
            raise ValueError(f"{code} 的交易成本感知登记 {registered} 与登记的常数 {want} 不符")
        declared = (model_block.get("params") or {}).get("cost_aware")  # 配置快照里声明的常数块必须与汇总登记逐项相同
        if declared != want:
            raise ValueError(f"{code} 的配置快照里声明的交易成本感知常数 {declared} 与登记的常数 {want} 不符")
        if want_kind.startswith("mlp_"):
            params = {key: value for key, value in (model_block.get("params") or {}).items() if key != "cost_aware"}
            if model_block.get("kind") != want_kind or params != c9.P14_MLP_PARAMS_LOCKED:
                raise ValueError(f"{run['run_id']} 的 MLP 骨架超参不是 G2-P 锁定的：{model_block.get('kind')} {params}")
            if int(run.get("n_params") or 0) != c9.P14_N_PARAMS[want_kind] or int(run.get("n_features") or 0) != 28:
                raise ValueError(f"{run['run_id']} 的参数量 / 输入宽度 {run.get('n_params')} / {run.get('n_features')} 不是 M0 骨架的 9637 / 28")
            if want is not None:  # 只有登记了交易成本感知训练的场才有逐成员逐折登记（C0 是原训练，没有）
                members = run["cost_folds"]
                complete = sorted(members) == sorted(str(seed) for group in c9.P11_LOCKED_GROUPS for seed in group) and all(len(items) == c9.P13_N_FOLDS for items in members.values())
                if not complete or any(not item["registered"] for items in members.values() for item in items):
                    raise ValueError(f"{run['run_id']} 的逐成员逐折成本感知登记不完整（应 9 个成员 × {c9.P13_N_FOLDS} 折）")
                worst = max(item["identity_max"] or 0.0 for items in members.values() for item in items)
                replayed = registered["lambda_fee"] != 0.0 or registered["lambda_gross"] != 0.0  # C0-seq 不回放：恒等式误差恒为 0、没有最佳轮交易项
                if not worst <= 1e-8 or (not replayed and worst != 0.0):
                    raise ValueError(f"{run['run_id']} 的可导账本恒等式误差上限 {worst:.3e} 超过 1e-8（或 C0-seq 竟有回放）")
                if any((item["best"] is None) != (not replayed) for items in members.values() for item in items):
                    raise ValueError(f"{run['run_id']} 的逐折登记里最佳轮交易项的有无与其 λ 不符")
        details["kinds"][code] = run["kind"]
        details["runs"][code] = {"reuse": None, "n_params": run.get("n_params"), "n_features": run.get("n_features")}
        details["cost_aware"][code] = registered
    return details


def p16_promotion(
    models: dict[str, dict[str, Any]], eras: dict[str, dict[str, Any]], correlation: dict[str, Any], *, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """任务书的晋级核对：原 G2 六项核心标准（唯一参照 G2-0），算式与 :func:`src.indep_ai.compare_p9.p15_promotion` / ``p14_promotion``
    逐项相同；达标只入复核名单，封存盲测集照旧封存。"""
    base = c9.p15_levels(models[COST_BASE])
    base.update(recent_sharpe=eras[COST_BASE][P16_RECENT]["sharpe"]["median"], sharpe_floor=None if base["sharpe"] is None else base["sharpe"] + P16_PROMOTION["sharpe_gain"])
    out: dict[str, Any] = {"base": base, "recent_era": P16_RECENT, "sealed": sealed, "gate_1": gate_1, "candidates": {}}
    for code in COST_CANDIDATES:
        levels = c9.p15_levels(models[code])
        recent = eras[code][P16_RECENT]["sharpe"]["median"]
        gain = None if levels["sharpe"] is None or base["sharpe"] is None else levels["sharpe"] - base["sharpe"]
        rho = correlation["max_abs_median"][code]
        checks = {
            "sharpe_gain": {"label": f"21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +{P16_PROMOTION['sharpe_gain']:.2f}", "value": gain,
                            "threshold": P16_PROMOTION["sharpe_gain"], "passed": gain is not None and gain >= P16_PROMOTION["sharpe_gain"]},
            "recent_sharpe": {"label": f"{c9.P15_RECENT_LABEL} 子时代 0.08% 档中位净夏普 ≥ {P16_PROMOTION['recent_sharpe']:.2f}", "value": recent,
                              "threshold": P16_PROMOTION["recent_sharpe"], "passed": recent is not None and recent >= P16_PROMOTION["recent_sharpe"]},
            "seed_range": {"label": "种子组净夏普极差（max − min）低于 G2-0", "value": levels["spread"], "threshold": base["spread"],
                           "passed": levels["spread"] is not None and base["spread"] is not None and levels["spread"] < base["spread"]},
            "turnover": {"label": f"21 折年化单边换手 ≤ {P16_PROMOTION['turnover_max']:.1f}×", "value": levels["turnover"],
                         "ceiling": P16_PROMOTION["turnover_max"], "passed": levels["turnover"] is not None and levels["turnover"] <= P16_PROMOTION["turnover_max"]},
            "corr": {"label": f"与 T3_ASVOL 日收益相关性 abs(ρ) ≤ {P16_PROMOTION['abs_corr']:.2f}（重叠窗 {c9.P13_RULE_SEGMENT}）", "value": rho,
                     "threshold": P16_PROMOTION["abs_corr"], "passed": correlation["complete"] and rho is not None and rho <= P16_PROMOTION["abs_corr"]},
            "gate_1": {"label": "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过", "value": gate_1, "sealed": sealed,
                       "passed": gate_1 == "passed" and sealed},
        }
        n_core = sum(1 for check in checks.values() if check["passed"])
        out["candidates"][code] = {
            "sharpe": levels["sharpe"], "recent_sharpe": recent, "spread": levels["spread"], "turnover": levels["turnover"], "gain_vs_g2_0": gain,
            "checks": checks, "n_core_passed": n_core, "review": n_core == len(checks),
        }
    out["review_list"] = [code for code in COST_CANDIDATES if out["candidates"][code]["review"]]
    return out



def _longest_run(mask: np.ndarray) -> int:
    """布尔序列里最长的连续 True 段长度。"""
    if not mask.size:
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[0::2]).max()) if edges.size else 0


def episode_hours(fills: pl.DataFrame, end: datetime) -> np.ndarray:
    """一份成交明细里每一段持仓的小时数：段从开仓或反手建新腿的成交起，到回到空仓或再次反手的那笔成交止（与
    :func:`src.indep_ai.turnover.holding_episodes` 同一切法；数量取 :func:`src.indep_ai.backtester.fill_quantities` 的精确口径），
    期末仍持仓的段记到 ``end``。"""
    if fills.height == 0:
        return np.zeros(0, dtype=np.int64)
    before, after = bt.fill_quantities(fills)
    times = fills["time"].to_list()
    open_since: dict[str, datetime | None] = {}
    out: list[float] = []
    for k, name in enumerate(fills["symbol"].to_list()):
        fresh = after[k] != 0.0 and (before[k] == 0.0 or after[k] * before[k] < 0.0)  # 反手：旧腿在同一笔成交里了结、新腿同时建立
        if name in open_since:
            out.append((times[k] - open_since[name]).total_seconds() / 3600.0)
            del open_since[name]
        if fresh:
            open_since[name] = times[k]
    out.extend((end - stamp).total_seconds() / 3600.0 for stamp in open_since.values())
    return np.asarray(sorted(out), dtype=np.float64)


USELESS_KEYS: tuple[tuple[str, str], ...] = (  # (键, 表头)：任务书「改善是否来自更少的无用交易」要求的统计
    ("pre_fee_pnl", "税前损益"), ("fees", "手续费"), ("funding", "资金费"), ("net", "净损益"),
    ("fee_share_of_pre_fee", "手续费 / 税前损益"), ("max_drawdown", "日线最大回撤"), ("avg_gross_exposure", "平均总敞口"),
    ("flat_days", "空仓天数"), ("longest_flat_stretch_days", "最长连续空仓（天）"), ("avg_holding_hours", "平均持仓小时"),
    ("net_per_traded", "单位成交净损益（每 1× 单边成交）"), ("turnover_per_exposure", "单位敞口换手"), ("turnover", "年化单边换手"), ("sharpe", "净夏普"),
)


def useless_facts(root: Path, model: dict[str, Any]) -> dict[str, Any]:
    """一场运行基准档的「无用交易」统计（逐集成组 + 跨组中位数）：汇总里的损益 / 回撤，本地逐小时账本的敞口与空仓，本地成交明细的
    持仓段；账本与成交明细读之前先与入库汇总交叉核对（最终权益、手续费、资金费、成交名义、成交笔数对不上即报错；成交明细的行数 =
    汇总的 ``n_fills`` + ``n_stale_closes``，缺线强平在汇总里单独计数）。"""
    folder = Path(root) / c9.DETAILS_DIR / model["run_id"]
    summary = _read_cost_summary(Path(root), model["run_id"])
    groups: dict[str, Any] = {}
    for group in model["seeds"]:
        level = summary["runs"][group]["levels"][c9.BASE_TAG]
        ledger = pl.read_csv(folder / f"ledger_base_{group}.csv", try_parse_dates=True)
        fills = pl.read_csv(folder / f"fills_base_{group}.csv", try_parse_dates=True)
        pnl = level["pnl"]
        checks = {
            "final_equity": abs(float(ledger["equity"][-1]) - 1.0 - float(pnl["net"])), "fees": abs(float(ledger["fees"].sum()) - float(pnl["sum_fees"])),
            "funding": abs(float(ledger["funding_pnl"].sum()) - float(pnl["sum_funding"])), "traded": abs(float(ledger["traded"].sum()) - float(level["turnover"]["one_way_traded_multiple"])),
        }
        booked = int(level["counts"]["n_fills"]) + int(level["counts"]["n_stale_closes"])  # 成交明细 = 开盘成交 + 缺线强平（后者在汇总里单独计数）
        if any(not (value <= 1e-9) for value in checks.values()) or fills.height != booked:
            raise ValueError(f"{model['run_id']} 的 {group} 组本地账本 / 成交明细与入库汇总对不上：{checks}，成交 {fills.height} 对 {booked}")
        flat = ledger.select((pl.col("n_long") == 0) & (pl.col("n_short") == 0)).to_series().to_numpy()
        exposure = (ledger["gross_notional"] / ledger["equity"]).to_numpy()
        hours = episode_hours(fills, ledger["timestamp"][-1])
        fees, net = float(pnl["sum_fees"]), float(pnl["net"])
        pre_fee = net + fees
        turnover = 12.0 * float(level["turnover"]["monthly_one_way_turnover"])
        groups[group] = {
            "pre_fee_pnl": pre_fee, "fees": fees, "funding": float(pnl["sum_funding"]), "net": net, "price_pnl": float(pnl["sum_price_pnl"]) + float(pnl["unrealized_end"]),
            "fee_share_of_pre_fee": fees / pre_fee if pre_fee > 0.0 else None, "max_drawdown": float(level["metrics"]["max_drawdown"]),
            "sharpe": float(level["metrics"]["sharpe"]), "turnover": turnover,
            "avg_gross_exposure": float(exposure.mean()), "flat_hours": int(flat.sum()), "flat_days": float(flat.sum()) / 24.0, "flat_share": float(flat.mean()),
            "holding_share": 1.0 - float(flat.mean()), "longest_flat_stretch_days": _longest_run(flat) / 24.0,
            "n_episodes": int(hours.size), "avg_holding_hours": float(hours.mean()) if hours.size else None, "median_holding_hours": float(np.median(hours)) if hours.size else None,
            "one_way_traded_multiple": float(level["turnover"]["one_way_traded_multiple"]), "net_per_traded": net / float(level["turnover"]["one_way_traded_multiple"]),
            "turnover_per_exposure": turnover / float(exposure.mean()) if float(exposure.mean()) > 0.0 else None, "n_fills": int(fills.height), "n_hours": int(ledger.height),
        }
    keys = [key for key, _ in USELESS_KEYS] + ["flat_share", "holding_share", "median_holding_hours", "price_pnl", "n_episodes", "one_way_traded_multiple", "n_fills"]
    return {"run_id": model["run_id"], "groups": groups, "median": {key: c9._median_of([groups[g][key] for g in model["seeds"]]) for key in keys}}


P16_EXPOSURE_RULE = (
    f"「改善」= 左侧 0.08% 档跨组中位净夏普高于右侧；「暴露下降」= 平均总敞口或持仓小时占比的跨组中位数相对下降超过 {EXPOSURE_DROP:.0%}"
    "（判读阈值由工程侧登记，见口径说明；只描述，不进入判定）"
)


def p16_exposure_verdict(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """「改善是否来自暴露下降」的机械判读（纯函数）：输入是两场 :func:`useless_facts` 的 ``median`` 块。"""
    gain = None if left["sharpe"] is None or right["sharpe"] is None else float(left["sharpe"]) - float(right["sharpe"])
    exposed = None if not left["avg_gross_exposure"] or not right["avg_gross_exposure"] else float(left["avg_gross_exposure"]) / float(right["avg_gross_exposure"]) - 1.0
    holding = None if not right["holding_share"] else float(left["holding_share"]) / float(right["holding_share"]) - 1.0
    lower = (exposed is not None and exposed <= -EXPOSURE_DROP) or (holding is not None and holding <= -EXPOSURE_DROP)
    if gain is None:
        text = "无法判定（缺净夏普）"
    elif gain <= 0.0:
        text = "没有改善（净夏普不高于对照）"
    elif lower:
        text = "有改善，且伴随暴露下降"
    else:
        text = "有改善，但不是来自暴露下降（总敞口与持仓占比都没有明显下降）"
    return {"sharpe_gain": gain, "exposure_change": exposed, "holding_share_change": holding, "lower_exposure": lower, "verdict": text, "rule": P16_EXPOSURE_RULE}


def p16_bootstrap(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """任务书的配对对照：每个对照两侧的 3 组基准档日收益共用同一组循环区块重采样（10 天 × 10,000 次 × 种子 20261215），
    净夏普差与净收益差的 90% 置信区间（与阶段十四 / 十五的 :func:`src.indep_ai.compare_p9._paired_boot` 同一函数、同一口径）；
    另给四个候选各对唯一参照 G2-0 的同一组统计。"""
    def series(code: str) -> dict[str, tuple[list[str], list[float]]]:
        return {group: models[code]["daily"][group] for group in models[code]["seeds"]}

    settings = {key: int(P16_BOOT[key]) if key != "confidence" else float(P16_BOOT[key]) for key in ("block_days", "n_boot", "seed", "confidence")}
    pairs: dict[str, Any] = {}
    for left, right, note in COST_PAIRS:
        pairs[f"{left} vs {right}"] = {
            "left": left, "right": right, "note": note,
            **{metric: c9._paired_boot(series(left), series(right), metric=metric, **settings) for metric in ("sharpe", "total_return")},
        }
    versus_base = {code: {metric: c9._paired_boot(series(code), series(COST_BASE), metric=metric, **settings) for metric in ("sharpe", "total_return")} for code in COST_CANDIDATES}
    return {"pairs": pairs, "vs_base": versus_base, **settings}



def _turnover_summary(root: Path) -> dict[str, Any] | None:
    """Step 1 报告的一页结论（只读已落盘的 turnover_attribution.json；缺文件记 None，首页直答「见 Step 1 报告」）。"""
    path = Path(root) / OUT_DIR / f"{TURNOVER_REPORT}.json"
    if not path.exists():
        return None
    verdict = json.loads(path.read_text(encoding="utf-8")).get("verdict") or {}
    return {"pooled_shares": verdict.get("pooled_shares"), "pooled_avoidable_dominates": verdict.get("pooled_avoidable_dominates"),
            "control": {code: block.get("control") for code, block in (verdict.get("per_run") or {}).items()}}


def p16_route_verdict(promotion: Mapping[str, Any], models: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """首页问题 ④「保留哪条路线」的机械规则（纯函数）：六项全过的候选进复核名单（封存盲测集照旧封存，不等于提名）；
    否则四个候选都不提名，现役路线保留 G2-0 与 C0 里 0.08% 档跨组中位净夏普较高的一方。"""
    review = list(promotion["review_list"])
    def sharpe(code: str) -> float:
        value = c9.p15_levels(dict(models[code]))["sharpe"]
        return float(value) if value is not None else float("-inf")

    incumbent = max((COST_BASE, COST_MLP_BASE), key=sharpe)
    if review:
        text = f"进入复核名单：{'、'.join(review)}（六项全过；封存盲测集照旧封存，不等于提名）"
    else:
        text = f"四个候选都不提名；保留现役路线 `{incumbent}`（G2-0 与 C0 里 0.08% 档跨组中位净夏普较高的一方）"
    return {"review_list": review, "incumbent": incumbent, "any_review": bool(review), "verdict": text}


def _cost_fit_facts(model: Mapping[str, Any]) -> dict[str, Any]:
    """一场运行的训练登记摘要：每折块数的中位数、可导账本恒等式误差上限的最大值、最佳轮 g / f / 决策驱动成交数 / 轮数的跨成员中位数。"""
    items = [item for folds in model["cost_folds"].values() for item in folds]
    if not items:
        return {}
    best = [item["best"] for item in items if item.get("best")]
    return {
        "n_chunks_median": c9._median_of([item["n_chunks"] for item in items if item.get("n_chunks") is not None]),
        "identity_max": max((item["identity_max"] or 0.0) for item in items),
        "best_g_median": c9._median_of([b["g"] for b in best]), "best_f_median": c9._median_of([b["f"] for b in best]),
        "best_decision_fills_median": c9._median_of([b["n_decision_fills"] for b in best]),
        "best_epoch_median": c9._median_of([int(f["best_epoch"]) for folds in (model.get("member_best_epoch") or {}).values() for f in folds if f["best_epoch"] is not None]),
        "epochs_median": c9._median_of([int(item["n_epochs"]) for item in items if item.get("n_epochs") is not None]),
    }


def _interval(item: Mapping[str, Any] | None, percent: bool = False) -> str:
    """点估计 [90% 区间]；净收益差默认是小数（1 = +100%），首页按百分比显示。"""
    if item is None or item.get("ci_low") is None or item.get("ci_high") is None:
        return c9.DASH
    render = pct if percent else fmt
    return f"{render(item['point'], 1 if percent else 3)} [{render(item['ci_low'], 1 if percent else 3)}, {render(item['ci_high'], 1 if percent else 3)}]"


def build_cost_aware_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
) -> dict[str, Any]:
    """只读已入库的汇总与本地明细，生成阶段十六 Step 2 的横向对比（任务书 Step 2e）；返回 ``{"markdown", "data"}``。

    数据来源：`G2-0` / `C0` 两条只读参照与第一批四场的入库汇总（日收益序列就在汇总里）；与 `T3_ASVOL` 的相关性读它的本地逐日净值
    （先与入库汇总交叉核对）；「无用交易」统计读各场本地基准档账本与成交明细（读前与入库汇总交叉核对）；首页问题 ① 读 Step 1 已落盘的
    换手归因。不重跑、不重训、不调参；晋级只按任务书登记的原 G2 六项门槛判定。任何一场没有入库汇总即报错（不补算、不猜）。
    """
    if gate_1 not in c9.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {c9.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(timezone.utc)).isoformat()
    missing = [run_id for _, run_id in COST_RUNS if not (root / c9.AI_DIR / run_id / "summary.json").exists()]
    if missing:
        raise FileNotFoundError(f"缺少已入库汇总：{', '.join(missing)}（阶段十六 Step 2 的六场必须齐全，不补算、不猜）")
    models = {code: load_p16_run(code, run_id, root) for code, run_id in COST_RUNS}
    facts = check_p16_cost_runs(models, root)
    window = facts["window"]
    rule_runs = {run.code: run for run in c9.RULE_RUNS}
    if rule_runs[c9.P13_RULE_ANCHOR].run_id != c9.P13_RULE_RUN:
        raise ValueError("T3_ASVOL 的 run_id 登记不符")
    t3 = c9.load_rule_run(rule_runs[c9.P13_RULE_ANCHOR], root)
    rules: dict[str, Any] = {}
    rules[c9.P13_RULE_SEGMENT] = None if t3["daily"] is None else {
        "dates": t3["daily"]["dates"][1:], "returns": (t3["daily"]["nav"][1:] / t3["daily"]["nav"][:-1] - 1.0).tolist(), "source": t3["daily_source"],
    }
    correlation = c9.p13_correlation(models, rules)
    eras = {code: c9.p13_slices(model, c9.P13_ERAS) for code, model in models.items()}
    crashes = {code: c9.p13_slices(model, c9.P13_CRASHES) for code, model in models.items()}
    bootstrap = p16_bootstrap(models)
    useless = {code: useless_facts(root, model) for code, model in models.items()}
    exposure = {f"{left} vs {right}": p16_exposure_verdict(useless[left]["median"], useless[right]["median"]) for left, right, _ in COST_PAIRS}
    promotion = p16_promotion(models, eras, correlation, gate_1=gate_1, sealed=facts["sealed"])
    gate_components = c9.p14_gate_1_components(root, models, gate_1=gate_1)
    route = p16_route_verdict(promotion, models)
    fits = {code: _cost_fit_facts(model) for code, model in models.items()}
    data: dict[str, Any] = {
        "created_at": created, "gate_1": gate_1, "gate_1_note": gate_1_note, "window": window, "codes": list(models),
        "candidates": list(COST_CANDIDATES), "base": COST_BASE, "mlp_base": COST_MLP_BASE,
        "window_note": "开发验证窗（2021-03-01 ~ 2026-05-31 23:00 UTC，21 个等长 3 月折）：按 AGENTS.md 第 6 节属于开发与内部验证池，"
        "上面的任何结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）一个字节都没有读。",
        "facts": facts, "runs": {code: c9._p11_public(model) for code, model in models.items()},
        "rules": {c9.P13_RULE_ANCHOR: {key: value for key, value in t3.items() if key not in ("daily",)}},
        "eras": eras, "crashes": crashes, "correlation": correlation, "bootstrap": bootstrap, "useless": useless, "exposure": exposure,
        "gate_components": gate_components, "promotion": promotion, "route": route, "fits": fits, "turnover": _turnover_summary(root),
        "thresholds": {"promotion": P16_PROMOTION, "bootstrap": P16_BOOT, "exposure_drop": EXPOSURE_DROP, "mlp_params": c9.P14_MLP_PARAMS_LOCKED,
                       "cost_aware": COST_LOCKED, "variants": {code: list(value) for code, value in COST_VARIANTS.items()}},
        "caveats": list(COST_CAVEATS),
    }
    data["answers"] = p16_cost_answers(data)  # 首页四问的直答（纯函数，文字只做插值）
    return {"markdown": render_cost_markdown(data), "data": data}



COST_CAVEATS: tuple[str, ...] = (
    "口径说明，请研发团队确认——规格书与任务书的原件不在仓库的 docs/ 里，以下是工程侧实现时取的口径：",
    "① 代理温度 τ = 0.0004（= 平仓门槛 exit_thresh）、τ_deadband = 0.0075（= 0.25 × 调仓死区 0.03）；材料只写了「事先登记的平滑代理」，没有给数值。",
    "② 「mean(f)」取块内逐日 (F_d / E_d) / 0.01 的算术平均（每天先按当日 0 点决策前的权益归一，再按天平均），不是按成交笔数平均；g 同理。",
    "③ 一块一步：监督项把整块的 4H 五头样本作为一个批（不打乱、不切小批），交易项与之同一步；早停仍只看验证段主任务 Huber（不含交易项）；C0-seq 同样分块同一步但不回放。",
    "④ 梯度只经「决策驱动且按开盘成交」的成交数量（线性化 t(s) = t0 + (∂t/∂s)(s − s0)）；退池、缺线强平、资金费 / 崩盘防线裁决只记账不回传；块边界截断梯度；账户级缩放按常数比例折算斜率，不做「若不触发上限」的反事实；没有虚拟腿。",
    "⑤ 时间块是 20 个自然日的日历桶；最后一块止于最后一个 UTC 00 主决策日的 23:00，回放会读到 purge 区（fit_end, val_start）内的小时——信息面与最后一个训练标签的 24H 窗口一致，绝不越过验证段第一个决策时点（训练器有断言）。",
    "⑥ C2 = Lpred − 0.1·(g − f) 实现为 Lpred + 0.1·f − 0.1·g；系数直接乘在已是 0.01 单位的 g / f 上；C2 的费用系数为 0 时损失与梯度逐位等于 C2-gross（单测锁定）。",
    "⑦ 「改善是否来自暴露下降」的判读阈值（平均总敞口或持仓小时占比相对下降 ≥ 5%）由工程侧登记，只描述、不进入判定。",
    "⑧ 本对比的全部数字来自各场已入库汇总与本地基准档账本 / 成交明细（读前交叉核对）；样本外绩效只来自原始逐小时回测器的独立重放，训练里的 g / f 只是训练目标。",
    "⑨ 四个候选无论成败都在全部表格里列出；判定只用任务书登记的原 G2 六项门槛、唯一参照 G2-0，不看任何事后指标。",
)


def p16_cost_answers(data: Mapping[str, Any]) -> dict[str, Any]:
    """首页四问的直答（纯函数，文字只做插值）：① 手续费花在哪（Step 1）；② 成本感知训练带来多少增量；③ 改善是否来自暴露下降；
    ④ 保留哪条路线。"""
    turnover, promotion, bootstrap, exposure, route = data["turnover"], data["promotion"], data["bootstrap"], data["exposure"], data["route"]
    shares = (turnover or {}).get("pooled_shares")
    if shares:
        control = turnover.get("control") or {}
        deltas = [block["fees_delta_pct_median"] for block in control.values() if (block or {}).get("fees_delta_pct_median") is not None]
        span = f"不反手对照的手续费变化为 {min(deltas):+.1%} ~ {max(deltas):+.1%}" if deltas else "不反手对照尚未落盘"
        swap, turn = pct(shares["reverse"] + shares["resize"], 1), pct(shares["open"] + shares["exit"], 1)
        fee = (
            f"{len(control)} 条账本、{len(c9.P11_LOCKED_GROUPS)} 个集成组中位数的再中位：开仓 {pct(shares['open'], 1)} / 平仓 {pct(shares['exit'], 1)} / 反手 {pct(shares['reverse'], 1)} / "
            f"同向调仓 {pct(shares['resize'], 1)}（其中机械调仓 {pct(shares['resize_mechanical'], 1)}）/ 强制退出 {pct(shares['forced'], 1)}（各类占比是逐账本、逐集成组取中位数后再取中位数，合计不必恰为 100%）。"
            + (f"⚠ 主成本来自可避免的主动反手 / 同向调仓：反手 + 同向调仓合计 {swap}，高于开仓 + 平仓的 {turn}。" if turnover.get("pooled_avoidable_dominates")
               else f"⚠ 主成本不是来自可避免的主动反手 / 同向调仓：反手 + 同向调仓合计 {swap}，低于开仓 + 平仓的 {turn}——手续费的大头是开仓 / 平仓本身的换手；{span}。")
        )
    else:
        fee = "见 Step 1 报告 `turnover_attribution.md`（本报告生成时它尚未落盘）。"
    pairs = {}
    for key, block in bootstrap["pairs"].items():
        pairs[key] = {metric: {"text": _interval(block[metric], percent=metric == "total_return"), "direction": c9.p15_direction(block[metric])} for metric in ("sharpe", "total_return")}
    increment = {
        code: {"sharpe": promotion["candidates"][code]["sharpe"], "gain_vs_g2_0": promotion["candidates"][code]["gain_vs_g2_0"],
               "vs_g2_0": pairs_vs(bootstrap["vs_base"][code]), "n_core_passed": promotion["candidates"][code]["n_core_passed"]}
        for code in COST_CANDIDATES
    }
    main = pairs["C2 vs C2-gross"]["sharpe"]
    return {
        "fee": fee, "pairs": pairs, "increment": increment,
        "fee_text": f"手续费花在哪：{fee}",
        "increment_text": (
            f"成本感知训练的增量：主对照 `C2` 对 `C2-gross` 净夏普差 {main['text']}（{main['direction']}）；"
            + "；".join(f"`{left}` 对 `{right}` 净夏普差 {pairs[f'{left} vs {right}']['sharpe']['text']}（{pairs[f'{left} vs {right}']['sharpe']['direction']}）" for left, right, _ in COST_PAIRS[1:])
            + "；四个候选对唯一参照 `G2-0`：" + "、".join(f"`{code}` {increment[code]['vs_g2_0']['sharpe']['text']}" for code in COST_CANDIDATES)
            + "。六项核心通过项数：" + "、".join(f"`{code}` {increment[code]['n_core_passed']} / 6" for code in COST_CANDIDATES) + "。"
        ),
        "exposure": {key: block["verdict"] for key, block in exposure.items()},
        "exposure_text": "改善是否来自暴露下降：" + "；".join(f"`{key.replace(' vs ', '` 对 `')}`：{block['verdict']}" for key, block in exposure.items()) + "。判读只比较两侧净夏普的大小，不代表候选本身为正。",
        "route": route["verdict"],
    }


def pairs_vs(block: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """对唯一参照的一组统计：每个指标的 ``点估计 [90% 区间]`` 与机械判读。"""
    return {metric: {"text": _interval(block[metric], percent=metric == "total_return"), "direction": c9.p15_direction(block[metric])} for metric in ("sharpe", "total_return")}


def _med(values: list[Any], render) -> str:
    return c9._median_text(values, render)


def render_cost_markdown(data: Mapping[str, Any]) -> str:
    """阶段十六 Step 2 横向对比的 Markdown：首页四问直答，之后是总表、时代 / 崩盘切片、相关性、无用交易统计、训练诊断、六项判定与口径说明。"""
    models, window, promotion, bootstrap = data["runs"], data["window"], data["promotion"], data["bootstrap"]
    codes, created, gate = data["codes"], data["created_at"], data["gate_1"]
    answers = data["answers"]
    groups = " / ".join(f"[{', '.join(str(seed) for seed in group)}]" for group in c9.P11_LOCKED_GROUPS)
    lines: list[str] = [
        "# 阶段十六 Step 2 · 交易成本感知训练第一批横向对比（C0-seq / C1 / C2-gross / C2，参照 G2-0 与 C0）", "",
        f"- 窗口性质：{data['window_note']}",
        f"- 样本外窗口：{clock(window['oos_start'])} ~ {clock(window['oos_end'])} UTC（{window['n_days']} 天，{window['n_folds']} 折滚动训练）；"
        f"全部实验同为 3 组不重叠 3 种子 {groups} 的集成，每格是跨组中位数 [min, max]。",
        f"- 生成时间：{created}",
        f"- Gate 1（工程与因果硬门槛）：{c9._gate_text(gate, data['gate_1_note'])}",
        "- 数据来源：`G2-0` 取阶段十三-A 已入库的 `P13_BASE`、`C0` 取阶段十四已入库的 `G2-P`（只读复用，不重跑）；第一批四场为本轮 GPU 顺序训练"
        f"（21 折 × 9 种子各 189 次拟合，各只跑一次、零调参）。与 `T3_ASVOL` 的相关性读它的本地逐日净值 `{c9.DETAILS_DIR}/{c9.P13_RULE_RUN}/daily_nav.csv`"
        "（读前与入库汇总交叉核对）；「无用交易」统计读各场本地基准档账本与成交明细（读前交叉核对）。本报告不重跑、不重训、不调参。",
        "- 判定：任务书的晋级核对 = 原 G2 六项核心标准、唯一参照 `G2-0`；达标只入复核名单，封存盲测集（2026-06-01 起）照旧封存。"
        "**四个候选无论成败都在下面全部表格里列出。**", "",
        "## 一页摘要", "",
        f"**① {answers['fee_text']}**", "",
        f"**② {answers['increment_text']}**", "",
        f"**③ {answers['exposure_text']}**", "",
        f"**④ 保留哪条路线：{answers['route']}。**", "",
    ]
    header = ["候选", "0.08% 档中位净夏普 [min, max]", "对 G2-0 净夏普差 [90% 区间]", "对 G2-0 全窗复利净收益差 [90% 区间]", f"{c9.P15_RECENT_LABEL} 子时代净夏普", "六项通过"]
    rows = []
    for code in COST_CANDIDATES:
        cand, item = promotion["candidates"][code], data["answers"]["increment"][code]
        recent = "—" if cand["recent_sharpe"] is None else fmt(cand["recent_sharpe"], 3)
        rows.append([f"`{code}`", _med([models[code]["seed_levels"][g][c9.BASE_TAG]["sharpe"] for g in models[code]["seeds"]], lambda v: fmt(v, 3)),
                     item["vs_g2_0"]["sharpe"]["text"], item["vs_g2_0"]["total_return"]["text"], recent, f"{cand['n_core_passed']} / 6"])
    lines += ["### 候选对唯一参照 G2-0", "", md_table(header, rows), ""]
    rows = []
    for key, block in bootstrap["pairs"].items():
        rows.append([f"`{block['left']}` 对 `{block['right']}`", block["note"], answers["pairs"][key]["sharpe"]["text"], answers["pairs"][key]["sharpe"]["direction"],
                     answers["pairs"][key]["total_return"]["text"], answers["pairs"][key]["total_return"]["direction"]])
    lines += ["### 配对对照（10 天循环区块 × 10,000 次、种子 20261215、90% 区间；跨组中位数之差）", "",
              md_table(["对照", "说明", "净夏普差 [90% 区间]", "判读", "全窗复利净收益差 [90% 区间]", "判读"], rows), ""]
    rows = [[key.replace(" vs ", " 对 "), f"{fmt(block['sharpe_gain'], 3)}", pct(block["exposure_change"], 1), pct(block["holding_share_change"], 1), block["verdict"]] for key, block in data["exposure"].items()]
    lines += ["### 改善是否来自暴露下降（左对右；总敞口与持仓小时占比的相对变化）", "",
              md_table(["对照", "净夏普差", "平均总敞口变化", "持仓小时占比变化", "判读"], rows), "", f"判读规则：{P16_EXPOSURE_RULE}。", "",
              "## 1. 六场总表（基准成本档 0.08%；5 档成本的净夏普）", ""]
    header = ["代号", "模型", *[tag for tag, _ in c9.LEVELS], "种子组极差", "日线最大回撤", "年化收益", "年化单边换手", "手续费拖拽 / 年", "RankIC"]
    rows = []
    for code in codes:
        model = models[code]
        cells = [_med([model["seed_levels"][g][tag]["sharpe"] for g in model["seeds"]], lambda v: fmt(v, 2)) for tag, _ in c9.LEVELS]
        base = [model["seed_levels"][g][c9.BASE_TAG] for g in model["seeds"]]
        kind = "LightGBM" if model["kind"] == "lgbm" else f"多任务 MLP（{int(model.get('n_params') or 0):,} 参数）"
        rows.append([f"`{code}`", kind, *cells, fmt(max(b["sharpe"] for b in base) - min(b["sharpe"] for b in base), 3),
                     _med([b["max_drawdown"] for b in base], lambda v: pct(v, 1)), _med([b["ann_return"] for b in base], lambda v: pct(v, 1)),
                     _med([model["seed_turnover_annual"][g][c9.BASE_TAG] for g in model["seeds"]], lambda v: fmt(v, 1)),
                     _med([c9._fee_drag(model, g) for g in model["seeds"]], lambda v: fmt(v, 3)),
                     _med([model["seed_rank_ic"][g] for g in model["seeds"]], lambda v: fmt(v, 3))])
    lines += [md_table(header, rows), "", "## 2. 三段时代与三大崩盘切片（基准档；净夏普与复利净收益都是跨组中位 [min, max]）", ""]
    for name, start, end in (*c9.P13_ERAS, *c9.P13_CRASHES):
        rows = []
        for code in codes:
            block = (data["eras"] if (name, start, end) in c9.P13_ERAS else data["crashes"])[code][name]
            gains = [item["total_return"] for item in block["groups"].values()]
            rows.append([f"`{code}`", f"{fmt(block['sharpe']['median'], 3)} [{fmt(block['sharpe']['min'], 2)}, {fmt(block['sharpe']['max'], 2)}]" if block["sharpe"]["median"] is not None else "—",
                         f"{pct(block['total_return']['median'], 1)} [{pct(min(gains), 1)}, {pct(max(gains), 1)}]", str(block["n_days"])])
        lines += [f"### {name}（{start} ~ {end}）", "", md_table(["代号", "净夏普", "净收益", "天数"], rows), ""]
    rows = []
    for code in codes:
        block = data["correlation"]["segments"][c9.P13_RULE_SEGMENT]
        item = block[code] if block else None
        rows.append([f"`{code}`", "—" if item is None or item["median"] is None else fmt(item["median"], 3), "—" if item is None or item["max_abs"] is None else fmt(item["max_abs"], 3),
                     "—" if item is None else str(item["n_days"]), "—" if item is None or not item["window"] else f"{item['window'][0]} ~ {item['window'][1]}"])
    lines += ["## 3. 与 T3_ASVOL 的日收益相关性（重叠窗见表）", "", md_table(["代号", "ρ 跨组中位", "max abs(ρ)", "共同天数", "重叠窗"], rows), "",
              "## 4. 「改善是否来自更少的无用交易」统计（基准档；跨组中位数；单位为初始净值）", ""]
    header = ["代号", *[label for _, label in USELESS_KEYS], "持仓段数"]
    rows = []
    for code in codes:
        median = data["useless"][code]["median"]
        cells = [_useless_cell(median[key], key) for key, _ in USELESS_KEYS]
        rows.append([f"`{code}`", *cells, str(int(median["n_episodes"] or 0))])
    lines += [md_table(header, rows), ""]
    header = ["对照（左 − 右）", *[label for _, label in USELESS_KEYS]]
    rows = []
    for left, right, _ in COST_PAIRS:
        a, b = data["useless"][left]["median"], data["useless"][right]["median"]
        cells = []
        for key, _ in USELESS_KEYS:
            if a[key] is None or b[key] is None:
                cells.append("—")
            else:
                cells.append(_useless_cell(a[key] - b[key], key))
        rows.append([f"`{left}` − `{right}`", *cells])
    lines += [md_table(header, rows), "", "## 5. 训练诊断（只描述：拟合段时间块回放的登记，不是样本外绩效）", ""]
    header = ["代号", "λ_f", "λ_g", "每折块数（中位）", "恒等式误差上限（最大）", "最佳轮 g = G/0.01（中位）", "最佳轮 f = F/0.01（中位）", "决策驱动成交数（中位）", "最佳轮（中位）", "训练轮数（中位）"]
    rows = []
    for code in codes:
        fit, registered = data["fits"][code], data["facts"]["cost_aware"][code]
        if not fit or not registered:
            rows.append([f"`{code}`", "—", "—", "—", "—", "—", "—", "—", _num(fit.get("best_epoch_median"), 1), _num(fit.get("epochs_median"), 1)])
            continue
        traded = registered["lambda_fee"] != 0.0 or registered["lambda_gross"] != 0.0  # C0-seq 不回放：没有交易项
        rows.append([
            f"`{code}`", fmt(registered["lambda_fee"], 1), fmt(registered["lambda_gross"], 1), str(int(fit["n_chunks_median"] or 0)), f"{fit['identity_max']:.1e}",
            _num(fit["best_g_median"]) if traded else "—", _num(fit["best_f_median"]) if traded else "—",
            _num(fit["best_decision_fills_median"], 0) if traded else "—", _num(fit.get("best_epoch_median"), 1), _num(fit.get("epochs_median"), 1),
        ])
    tree = [code for code in codes if models[code]["kind"] == "lgbm"]
    note = f"{'、'.join(f'`{code}`' for code in tree)} 是树模型，「最佳轮 / 训练轮数」指带早停的提升轮数。" if tree else ""
    lines += [md_table(header, rows), "", *([note, ""] if tree else []), "## 6. 晋级核对（原 G2 六项核心标准，唯一参照 G2-0）", ""]
    base = promotion["base"]
    lines += [f"参照 `G2-0`：0.08% 档中位净夏普 {fmt(base['sharpe'], 3)}（门槛 ≥ {fmt(base['sharpe_floor'], 3)}）、{c9.P15_RECENT_LABEL} 子时代 {fmt(base['recent_sharpe'], 3)}、"
              f"种子组极差 {fmt(base['spread'], 3)}、年化换手 {fmt(base['turnover'], 1)}×。", ""]
    header = ["候选", *[label for _, label in P16_CHECKS], "通过项数", "结论"]
    rows = []
    for code in COST_CANDIDATES:
        cand = promotion["candidates"][code]
        rows.append([f"`{code}`", *[_check_cell(cand["checks"][key]) for key, _ in P16_CHECKS], f"{cand['n_core_passed']} / 6", "入复核名单" if cand["review"] else "不入复核名单"])
    lines += [
        md_table(header, rows), "",
        "Gate 1 的分项证据：账本恒等式最大误差 " + "、".join(f"`{code}` {item['max_identity_error']:.1e}" for code, item in data["gate_components"]["identity_error"].items())
        + f"；分项核对{'通过' if data['gate_components']['passed'] else '未通过'}（gate_1 = {gate}）。", "",
        "## 7. 口径说明", "", *[f"- {item}" for item in data["caveats"]], "",
    ]
    return "\n".join(lines)


def _num(value: Any, digits: int = 3) -> str:
    return "—" if value is None else fmt(float(value), digits)


def _useless_cell(value: Any, key: str) -> str:
    """「无用交易」统计的一个单元格：占比与回撤用百分数；「单位成交净损益」只有千分位量级，用 4 位小数；其余 2 位。"""
    if value is None:
        return "—"
    if key in ("fee_share_of_pre_fee", "max_drawdown"):
        return pct(value, 1)
    return fmt(float(value), 4 if key == "net_per_traded" else 2)


def _check_cell(check: Mapping[str, Any]) -> str:
    value = check.get("value")
    shown = "—" if value is None else (value if isinstance(value, str) else fmt(float(value), 3))
    if isinstance(value, str):  # Gate 1 一栏是状态文字，没有数值门槛
        return f"{'✓' if check['passed'] else '✗'} {shown}"
    limit = check.get("threshold", check.get("ceiling"))
    return f"{'✓' if check['passed'] else '✗'} {shown}（门槛 {fmt(float(limit), 3) if isinstance(limit, (int, float)) else '—'}）"


__all__ = [
    "COST_BASE", "COST_CANDIDATES", "COST_PAIRS", "COST_REPORT", "COST_RUNS", "COST_VARIANTS", "GROUP_ORDER", "KIND_LABELS", "P16_BOOT", "P16_PROMOTION",
    "P16_RUN_PREFIX", "STAGE", "TURNOVER_REPORT", "TURNOVER_RUNS", "WINDOW_NOTE", "build_cost_aware_report", "build_turnover_report", "check_p16_cost_runs",
    "episode_hours", "load_p16_run", "load_turnover_inputs", "p16_bootstrap", "p16_cost_answers", "p16_exposure_verdict", "p16_promotion", "p16_route_verdict",
    "render_cost_markdown", "render_turnover_markdown", "turnover_verdict", "useless_facts"
]
