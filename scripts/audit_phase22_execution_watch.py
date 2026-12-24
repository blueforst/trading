#!/usr/bin/env python
"""阶段二十二-FIX 返工 08：78 个已落盘格的事后敞口观测只读审计（连续数量与离散数量同一时点、同一权益分母；未测不填零）。

背景：工程验收报告（reports/engineering/phase22_fix_verification.md）写「不受限的格（连续数量）没有超限小时 / 观测小时数全部是 0」，
那不是量出来的——P1-1 的观测只住在离散成交引擎里。本入口把 ``trading.execution_watch`` 打开后重放每一格（重放只读：不改任何入库产物、
不写 outputs/），记录每格每组的覆盖（窗口内小时数 / 实际量过 / 没量）与结算之后仍超限的小时，并核对基准档的净夏普 / 总收益 / 最大回撤 /
账务恒等式误差 / 成交笔数与入库汇总逐项相同（观测不改任何成交）。合并后写 reports/engineering/ 下的报告与勘误 docs/PHASE22FIX_ERRATA_01.md
（勘误的数字全部取自合并数据）。

用法（三片并行，再合并；约 25 分钟）：
    uv run python scripts/audit_phase22_execution_watch.py --shard 0/3 --out outputs/_p22fix_watch/shard0.json
    uv run python scripts/audit_phase22_execution_watch.py --merge outputs/_p22fix_watch/shard*.json
    uv run python scripts/audit_phase22_execution_watch.py --smoke-test     # 合成面板走一遍链路，只写 outputs/_p22fix_watch_smoke/
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import execution as ex  # noqa: E402

OUT_DIR = "reports/engineering"
REPORT = "phase22_fix_execution_watch"
ERRATUM = "PHASE22FIX_ERRATA_01"
WATCH_KEYS = ("hours", "hours_net", "hours_gross", "longest_hours", "max_excess", "max_abs_net", "max_gross", "by_reason")
SAME_KEYS = ("sharpe", "total_return", "max_drawdown")
# 验收报告第 6.3 节受限各行的超限小时（小时, 净, 总）：净 / 总没有分开写的记 None；不豁免格并进同一资金档（报告里单列一行）
VERIFICATION_ROWS: dict[str, tuple[int, int | None, int | None]] = {
    "A · 1,000 U · 最小名义 5 U": (26_058 + 6_860, 25_872 + 6_857, 188 + 3),
    "A · 1,000 U · 最小名义 10 U": (25_888 + 6_808, 25_692 + 6_805, 198 + 3),
    "A · 2,000 U · 最小名义 5 U": (14_880, None, None),
    "A · 2,000 U · 最小名义 10 U": (14_719, None, None),
    "A · 3,000 U · 最小名义 5 U": (15_075, None, None),
    "A · 3,000 U · 最小名义 10 U": (14_676, None, None),
    "B · 1,000 U · 最小名义 5 U": (5_860, 5_724, 138),
    "B · 1,000 U · 最小名义 10 U": (7_649, 7_593, 56),
    "B · 2,000 U · 最小名义 5 U": (5_961, 5_837, 129),
    "B · 2,000 U · 最小名义 10 U": (5_860, 5_724, 138),
    "B · 3,000 U · 最小名义 5 U": (5_990, 5_837, 153),
    "B · 3,000 U · 最小名义 10 U": (5_866, 5_749, 117),
}
VERIFICATION_RANGES: dict[str, tuple[int, int]] = {"C": (4_117, 4_363), "D": (8_218, 8_398)}  # 报告只写了「每档 4,117 ~ 4,363」「每档 8,218 ~ 8,398」
CONTINUOUS_RULE = "连续数量格的事后敞口观测此前从未做过：验收报告里「不受限的格没有超限小时」是 `exposure_watch_stats(None)` 的缺省值，不是测量结果"


def bucket_of(row: dict[str, Any]) -> str:
    """路径 × 账户桶：受限格按资金档 × 最小名义（不豁免格并进同一档）；收益率不变核对格（连续数量、账户放大到 1,000 U）单列；其余是连续数量格。"""
    if row["min_notional"] is not None:
        return f"{row['path']} · {row['capital']:,.0f} U · 最小名义 {row['min_notional']:g} U"
    if row["capital"] is not None:
        return f"{row['path']} · 连续数量核对格（{row['capital']:,.0f} U）"
    return f"{row['path']} · 连续数量"


def measure(root: Path, matrix: dict[str, Any], worlds: ce.Worlds, cell: ce.Cell) -> dict[str, Any]:
    """只读重放一格（观测打开）：返回覆盖、超限小时与「和入库汇总逐项相同」的核对结果。"""
    started = time.perf_counter()
    landed = json.loads((root / ce.RUNS_DIR / cell.id / "summary.json").read_text(encoding="utf-8"))
    summary, _ = ce.run_cell(root, matrix, cell, worlds, execution_watch=True, log=lambda line: None)
    base = landed["cost"]["base_tag"]
    same: dict[str, bool] = {}
    groups: dict[str, Any] = {}
    for group, block in summary["groups"].items():
        mine, theirs = block["levels"][base], landed["groups"][group]["levels"][base]
        same[group] = all(
            (mine["metrics"][key] == theirs["metrics"][key]) if key in SAME_KEYS else (mine.get(key) == theirs.get(key))
            for key in (*SAME_KEYS, "identity_error")
        ) and mine["counts"]["n_fills"] == theirs["counts"]["n_fills"]
        stats = (summary.get("execution") or {}).get(group, {}).get("exposure_watch") or (summary.get("execution_watch") or {}).get(group)
        assert stats is not None and stats["observed"] is True, (cell.id, group)
        groups[group] = {key: stats[key] for key in WATCH_KEYS} | {"coverage": stats["coverage"], "complete": stats["complete"]}
    return {
        "cell": cell.id, "path": cell.path, "object": cell.obj, "capital": None if cell.capital is None else float(cell.capital),
        "min_notional": cell.min_notional, "identity": bool(cell.identity), "groups": groups, "identical_to_landed": same, "all_identical": all(same.values()),
        "seconds": round(time.perf_counter() - started, 1),
    }


def merge(root: Path, parts: list[dict[str, Any]]) -> dict[str, Any]:
    """合并各片：78 格齐全才成立；按路径 × 账户汇总覆盖与超限小时；受限格的合计与验收报告第 6.3 节逐桶比对。"""
    matrix = ce.load_matrix(root)
    expected = [cell.id for cell in ce.all_cells(matrix)]
    rows: dict[str, dict[str, Any]] = {}
    for part in parts:
        for cell_id, row in part.items():
            if cell_id in rows:
                raise ValueError(f"{cell_id} 在不止一片里出现")
            rows[cell_id] = row
    missing = sorted(set(expected) - set(rows))
    if missing:
        raise FileNotFoundError(f"缺 {len(missing)} 个格的观测：{missing[:5]}")
    extra = sorted(set(rows) - set(expected))
    if extra:
        raise ValueError(f"登记之外的格：{extra}")

    totals: dict[str, dict[str, Any]] = {}
    for cell_id in expected:
        row = rows[cell_id]
        entry = totals.setdefault(bucket_of(row), {
            "cells": 0, "groups": 0, "hours_total": 0, "hours_observed": 0, "hours_skipped": 0, "hours": 0, "hours_net": 0, "hours_gross": 0,
            "longest_hours": 0, "max_excess": 0.0, "by_reason": defaultdict(int), "complete": True,
        })
        entry["cells"] += 1
        for stats in row["groups"].values():
            entry["groups"] += 1
            coverage = stats["coverage"] or {}
            for key in ("hours_total", "hours_observed", "hours_skipped"):
                entry[key] += int(coverage.get(key, 0))
            entry["hours"] += int(stats["hours"] or 0)
            entry["hours_net"] += int(stats["hours_net"] or 0)
            entry["hours_gross"] += int(stats["hours_gross"] or 0)
            entry["longest_hours"] = max(entry["longest_hours"], int(stats["longest_hours"] or 0))
            entry["max_excess"] = max(entry["max_excess"], float(stats["max_excess"] or 0.0))
            entry["complete"] = entry["complete"] and bool(stats["complete"])
            for reason, count in (stats["by_reason"] or {}).items():
                entry["by_reason"][reason] += int(count)
    for entry in totals.values():
        entry["by_reason"] = dict(sorted(entry["by_reason"].items()))
        if "" in entry["by_reason"]:  # 重放时引擎还没给「新开成交把敞口推过限」起名字：这个空键就是它
            entry["by_reason"]["new_fill_over"] = entry["by_reason"].pop("")
    changed = sorted(cell_id for cell_id in expected if not rows[cell_id]["all_identical"])
    versus: dict[str, dict[str, Any]] = {}  # 受限格的超限小时与验收报告第 6.3 节逐桶比对（A / B 连净 / 总拆分，C / D 只核范围）
    for name, entry in totals.items():
        path = name.split(" · ")[0]
        if name in VERIFICATION_ROWS:
            report = VERIFICATION_ROWS[name]
            same = entry["hours"] == report[0] and all(part is None or part == measured for part, measured in zip(report[1:], (entry["hours_net"], entry["hours_gross"]), strict=True))
            versus[name] = {"basis": "exact", "report": list(report), "measured": [entry["hours"], entry["hours_net"], entry["hours_gross"]], "same": same}
        elif "最小名义" in name and path in VERIFICATION_RANGES:  # 只核受限格：连续数量格不在验收报告的受限表里
            low, high = VERIFICATION_RANGES[path]
            versus[name] = {"basis": "range", "report": [low, high], "measured": [entry["hours"], entry["hours_net"], entry["hours_gross"]], "same": low <= entry["hours"] <= high}
    return {
        "constrained_versus_report": versus, "all_constrained_match_report": bool(versus) and all(item["same"] for item in versus.values()),
        "n_cells": len(expected), "n_groups": sum(len(rows[cell_id]["groups"]) for cell_id in expected),
        "all_identical_to_landed": not changed, "cells_differing_from_landed": changed,
        "complete": all(entry["complete"] for entry in totals.values()),
        "hours_total": sum(entry["hours_total"] for entry in totals.values()), "hours_observed": sum(entry["hours_observed"] for entry in totals.values()),
        "hours_skipped": sum(entry["hours_skipped"] for entry in totals.values()),
        "by_bucket": {name: dict(entry) for name, entry in totals.items()}, "cells": {cell_id: rows[cell_id] for cell_id in expected},
    }


def _split(versus: dict[str, Any]) -> tuple[list[Any], list[Any], list[Any]]:
    """逐桶比对结果按报告给出的粒度分三类：连净 / 总拆分都有的 A / B 桶、只给了合计的 A 2,000 / 3,000 U 桶、只给了范围的 C / D 桶。"""
    exact = [item for item in versus.values() if item["basis"] == "exact"]
    return [item for item in exact if item["report"][1] is not None], [item for item in exact if item["report"][1] is None], [item for item in versus.values() if item["basis"] == "range"]


def _reasons(entry: dict[str, Any]) -> str:
    return "、".join(f"{reason} {count:,}" for reason, count in entry["by_reason"].items()) or "—"


def render(data: dict[str, Any]) -> str:
    split = _split(data["constrained_versus_report"])
    lines = [
        "# 阶段二十二-FIX 返工 08：78 个已落盘格的事后敞口观测（只读重放，连续数量与离散数量同一时点、同一权益分母）", "",
        "生成：`scripts/audit_phase22_execution_watch.py`。重放时打开 `trading.execution_watch`（默认关闭）：每个撮合小时**全部成交之后、资金费结算与盯市之前**",
        "以实际持仓量一次全账户净 / 总敞口，权益分母与离散路径的成交之后复核相同（决策权益；顺延指令在非决策小时成交时取上一小时末的权益）。",
        "重放本身只读（不改任何入库产物、不写 `outputs/`）；三片合并后只写 `reports/engineering/` 下的这一对报告与 `docs/PHASE22FIX_ERRATA_01.md`。", "",
        f"- 格数 {data['n_cells']}，集成组 / 账本 {data['n_groups']} 条；基准档的净夏普 / 总收益 / 最大回撤 / 账务恒等式误差 / 成交笔数与入库汇总逐项相同："
        f"**{'是（全部）' if data['all_identical_to_landed'] else '否：' + '、'.join(data['cells_differing_from_landed'][:5])}**（观测不改任何成交）。",
        f"- 覆盖：窗口内小时合计 {data['hours_total']:,}，实际量过 {data['hours_observed']:,}，没量 {data['hours_skipped']:,}"
        f"（权益不为正的小时量不了）——**{'全覆盖' if data['complete'] else '没有全覆盖：没量完的组不能说 0 超限小时'}**。",
        f"- 受限格的超限小时与验收报告第 6.3 节逐桶比对：**{'全部相同' if data['all_constrained_match_report'] else '有不相同'}**"
        f"（{len(split[0])} 个 A / B 桶连净 / 总拆分逐个相同 {sum(item['same'] for item in split[0])} 个、{len(split[1])} 个只给了合计的桶合计相同 "
        f"{sum(item['same'] for item in split[1])} 个、{len(split[2])} 个 C / D 桶落在报告给出的每档范围内 {sum(item['same'] for item in split[2])} 个）。",
        "", "## 按路径 × 账户", "",
        "| 路径 · 账户 | 格数 | 账本 | 小时（窗口 / 量过 / 没量） | 超限小时（净 / 总） | 最长连续 | 最大越限 | 原因 |",
        "| :--- | ---: | ---: | --- | --- | ---: | ---: | :--- |",
    ]
    for name, entry in data["by_bucket"].items():
        lines.append(
            f"| {name} | {entry['cells']} | {entry['groups']} | {entry['hours_total']:,} / {entry['hours_observed']:,} / {entry['hours_skipped']:,} | "
            f"{entry['hours']:,}（{entry['hours_net']:,} / {entry['hours_gross']:,}） | {entry['longest_hours']} h | {entry['max_excess']:,.4f} | {_reasons(entry)} |"
        )
    lines += ["", "## 逐格（各集成组 / 账本）", "", "| 格 | 路径 | 组 | 小时（窗口 / 量过 / 没量） | 超限小时（净 / 总） | 最长连续 | 最大越限 | 与入库相同 |", "| :--- | :---: | :---: | --- | --- | ---: | ---: | :---: |"]
    for cell_id, row in data["cells"].items():
        for group, stats in row["groups"].items():
            coverage = stats["coverage"] or {}
            lines.append(
                f"| `{cell_id}` | {row['path']} | {group} | {int(coverage.get('hours_total', 0)):,} / {int(coverage.get('hours_observed', 0)):,} / "
                f"{int(coverage.get('hours_skipped', 0)):,} | {stats['hours']:,}（{stats['hours_net']:,} / {stats['hours_gross']:,}） | {stats['longest_hours']} h | "
                f"{stats['max_excess']:,.4f} | {'是' if row['identical_to_landed'][group] else '否'} |"
            )
    lines += [
        "", "读法：超限小时是**结算之后**全账户实际净敞口 / 总敞口越过上限的小时（净敞口上限 20%、总名义上限 1×，按账户资金档计价），只观测、不补成交；",
        "连续数量格此前从未观测过——验收报告里「不受限的格没有超限小时」一句以本表为准（勘误见 docs/PHASE22FIX_ERRATA_01.md）。",
        "越限幅度 `max_excess` 的单位是账户计价单位（连续数量格是初始净值 1 上的权重差，受限格与收益率不变核对格是 USDT）。",
        "原因：`old_position_over` 结算之前就已超限 / `reduce_rejected` 只减仓被拒 / `frozen_missing_line` 缺线顺延 / `cut_infeasible` 等比减仓压不回去 /",
        "`no_new_fill` 本小时没有新开成交 / `new_fill_over` 是本小时的新开成交把敞口推过了限。",
    ]
    return "\n".join(lines) + "\n"


def render_erratum(data: dict[str, Any]) -> str:
    """勘误 01（记录码 ``continuous``）：验收报告的「不受限的格没有超限小时」未经测量；全部数字取自合并后的测量数据，不手抄。"""
    continuous = {name: entry for name, entry in data["by_bucket"].items() if "最小名义" not in name and "核对格" not in name}
    identity = {name: entry for name, entry in data["by_bucket"].items() if "核对格" in name}
    constrained = {name: entry for name, entry in data["by_bucket"].items() if "最小名义" in name}
    per_path: dict[str, dict[str, Any]] = {}
    for name, entry in continuous.items():
        total = per_path.setdefault(name.split(" · ")[0], {"cells": 0, "groups": 0, "hours": 0, "hours_net": 0, "hours_gross": 0, "longest": 0, "max": 0.0})
        total["cells"] += entry["cells"]
        total["groups"] += entry["groups"]
        for key in ("hours", "hours_net", "hours_gross"):
            total[key] += entry[key]
        total["longest"] = max(total["longest"], entry["longest_hours"])
        total["max"] = max(total["max"], entry["max_excess"])
    n_continuous = sum(entry["cells"] for entry in continuous.values())
    n_continuous_groups = sum(entry["groups"] for entry in continuous.values())
    with_events = sum(1 for cell in data["cells"].values() if cell["min_notional"] is None and not cell.get("identity") for stats in cell["groups"].values() if stats["hours"])
    versus = data["constrained_versus_report"]
    exact, totals_only, ranged = _split(versus)
    lines = [
        "# 阶段二十二-FIX 勘误 01：验收报告里「不受限的格没有超限小时」未经测量（记录码 `continuous`）", "",
        "状态：**勘误**。历史验收报告 `reports/engineering/phase22_fix_verification.md` 原样保留、不改写一个字节；与本文冲突之处以本文为准。",
        "来源：研发团队 GLM 复验与剩余问题清单第 08 项（2026-12-23）；修复与测量属阶段二十二-FIX 返工批 4。",
        "数字全部由 `scripts/audit_phase22_execution_watch.py --merge` 从测量数据生成（`reports/engineering/phase22_fix_execution_watch.{md,json}`），不手抄。", "",
        "## 1. 被勘误的表述", "",
        "| 位置 | 原文 | 问题 |",
        "| :--- | :--- | :--- |",
        "| 验收报告第 4.1 节「在 78 个已落盘格上的只读重量」 | 不受限的格观测小时数全部是 0 | 不是量出来的 |",
        "| 验收报告第 6.3 节表 A / C / D / B 的「不受限」四行 | 超限小时 0、最长连续 —、最大越限 — | 同上 |",
        "| 验收报告第 6.3 节读法 | 不受限的格（连续数量）没有超限小时 | 同上 |", "",
        "## 2. 原因", "",
        f"{CONTINUOUS_RULE}。",
        "", "P1-1 的事后敞口观测（`DiscreteExecution._observe_exposure`）只在离散成交引擎 `fill_hour` 的末尾量一次；连续数量格（`trading.min_notional` 与",
        "`trading.qty_step` 都没有打开）根本不经过离散引擎，观测表为空。汇总里 `exposure_watch` 的「0 超限小时」是 `exposure_watch_stats(None)` 在没有观测时",
        "填进去的缺省值——它把「没有量过」和「量过、没有事件」写成了同一个数。", "",
        "## 3. 修复（默认关闭的开关，不改任何成交）", "",
        "- `trading.execution_watch`（缺省 `false`）：打开时连续数量账本也在**每个撮合小时全部成交之后、资金费结算与盯市之前**以实际持仓量一次全账户",
        "  净 / 总敞口——与离散路径的成交之后复核同一时点、同一权益分母（决策权益；顺延指令在非决策小时成交时取上一小时末的权益）。B 路径（六时点组合账户）",
        "  同一时点观测，只给一个相位时与 A 的单相位回放逐字节相同。",
        "- 另记覆盖：窗口内小时数 / 实际量过的小时数 / 因权益不为正没量的小时数。`exposure_watch_stats` 没观测过时各项记 `None`、`observed` 为 `false`；",
        "  只有全覆盖（没量的小时为 0）才说「0 超限小时」。开关关闭时账本 / 成交 / 快照 / 指纹逐位不变。",
        "- 测试：`tests/test_phase22_fix_rework_watch.py`——开关位置与关闭时逐字节不变、连续路径观测不改任何成交、连续与离散逐小时逐值相同、",
        "  `observe_hour` 单元、B 单相位 = A、没观测不填零、`run_cell` 每个集成组各记一条、合并只认登记的格、勘误由数据生成。", "",
        "## 4. 测量结果（只读重放 78 格，观测打开、重放不落盘）", "",
        f"- 格数 {data['n_cells']}，集成组 / 账本 {data['n_groups']} 条；基准档的净夏普 / 总收益 / 最大回撤 / 账务恒等式误差 / 成交笔数与入库汇总逐项相同：",
        f"  **{'是（全部）' if data['all_identical_to_landed'] else '否：' + '、'.join(data['cells_differing_from_landed'])}**（观测不改任何成交）。",
        f"- 覆盖：窗口内小时合计 {data['hours_total']:,}，实际量过 {data['hours_observed']:,}，没量 {data['hours_skipped']:,}——"
        f"**{'全覆盖' if data['complete'] else '没有全覆盖：没量完的组不能说 0 超限小时'}**。",
        f"- 连续数量格 {n_continuous} 格、{n_continuous_groups} 条账本里，结算之后仍超限的小时数不为 0 的有 {with_events} 条"
        f"（另有一个收益率不变核对格：连续数量、账户放大到 1,000 U）。", "",
        "| 路径 · 账户 | 格数 | 账本 | 小时（窗口 / 量过 / 没量） | 超限小时（净 / 总） | 最长连续 | 最大越限（权重） | 原因 |",
        "| :--- | ---: | ---: | --- | --- | ---: | ---: | :--- |",
    ]
    for name, entry in continuous.items():
        lines.append(
            f"| {name} | {entry['cells']} | {entry['groups']} | {entry['hours_total']:,} / {entry['hours_observed']:,} / {entry['hours_skipped']:,} | "
            f"{entry['hours']:,}（{entry['hours_net']:,} / {entry['hours_gross']:,}） | {entry['longest_hours']} h | {entry['max_excess']:,.4f} | {_reasons(entry)} |"
        )
    for name, entry in identity.items():
        lines.append(
            f"| {name} | {entry['cells']} | {entry['groups']} | {entry['hours_total']:,} / {entry['hours_observed']:,} / {entry['hours_skipped']:,} | "
            f"{entry['hours']:,}（{entry['hours_net']:,} / {entry['hours_gross']:,}） | {entry['longest_hours']} h | {entry['max_excess']:,.1f} U | {_reasons(entry)} |"
        )
    lines += [
        "", "连续数量格的账户计价单位是初始净值 1，越限幅度是权重差（净敞口上限 0.20、总名义上限 1.0）；核对格与受限格的越限幅度是 USDT。",
        "受限格的最小名义档与验收报告第 6.3 节逐桶比对：", "",
        "| 路径 · 账户 | 格数 | 账本 | 超限小时（净 / 总） | 最长连续 | 最大越限（U） | 与验收报告第 6.3 节 |",
        "| :--- | ---: | ---: | --- | ---: | ---: | :--- |",
    ]
    for name, entry in constrained.items():
        item = versus[name]
        note = (("相同（含净 / 总拆分）" if item["report"][1] is not None else "相同（报告只给合计）") if item["same"] else "**不同**") if item["basis"] == "exact" else (
            f"在报告范围 {item['report'][0]:,} ~ {item['report'][1]:,} 内" if item["same"] else "**超出报告范围**"
        )
        lines.append(
            f"| {name} | {entry['cells']} | {entry['groups']} | {entry['hours']:,}（{entry['hours_net']:,} / {entry['hours_gross']:,}） | {entry['longest_hours']} h | "
            f"{entry['max_excess']:,.1f} | {note} |"
        )
    lines += [
        "", "## 5. 结论", "",
        f"1. 验收报告第 6.3 节受限各行（最小名义 5 U / 10 U，不豁免格并进同一档）的数字{'仍然成立' if data['all_constrained_match_report'] else '**不能全部确认**'}："
        f"本次重放把 {len(versus)} 个路径 × 资金档 × 最小名义桶逐桶比对：{len(exact)} 个 A / B 桶连净 / 总拆分逐个相同 "
        f"{sum(item['same'] for item in exact)} 个，{len(totals_only)} 个只给了合计的 A / B 桶合计相同 {sum(item['same'] for item in totals_only)} 个"
        f"（报告只给了合计），{len(ranged)} 个 C / D 桶落在报告给出的每档范围内 {sum(item['same'] for item in ranged)} 个（报告只给了范围）。",
        "2. 连续数量格的超限小时不是 0：" + "；".join(
            f"{path} 路径 {total['cells']} 格 {total['groups']} 条账本合计 {total['hours']:,} 小时（净 {total['hours_net']:,} / 总 {total['hours_gross']:,}），"
            f"最长连续 {total['longest']} h，最大越限 {total['max']:,.4f}（权重）" for path, total in per_path.items()
        ) + "。" + "；".join(
            f"收益率不变核对格 {name.split(' · ')[0]} 路径 {entry['cells']} 格 {entry['groups']} 条账本合计 {entry['hours']:,} 小时，最大越限 {entry['max_excess']:,.1f} U"
            for name, entry in identity.items()
        ) + "。",
        "3. 这些数字只描述执行引擎在连续数量下的既有行为（价格漂移把旧仓推出限外、成交之后没有补仓），**不构成对任何策略的判断**，也不改变任何已入库的绩效。",
        "4. 「0 超限小时」今后只能在全覆盖、确实量过之后出现；没观测过的汇总格记 `null`。", "",
        "## 6. 记录", "",
        "- 记录码：`continuous`（连续数量路径的事后敞口观测与覆盖）。",
        "- 命令：`uv run python scripts/audit_phase22_execution_watch.py --shard K/3 --out …`（K = 0, 1, 2，只读重放）→ `--merge`（写报告与本文）；",
        "  `--smoke-test` 用合成面板走一遍链路（只写 `outputs/`）。",
        "- 测量日期：2026-12-23；引擎：分支 `fix/p22-engineering-hardening` 返工批 4（`trading.execution_watch` 默认关闭）。",
    ]
    return "\n".join(lines) + "\n"


def write_pair(root: Path, data: dict[str, Any], markdown: str) -> Path:
    folder = Path(root) / OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{REPORT}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{REPORT}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def smoke(root: Path) -> dict[str, Any]:
    """合成面板走一遍链路：连续与离散两条路径同一份预测，覆盖齐全、逐小时观测相同。只写 outputs/_p22fix_watch_smoke/。"""
    import numpy as np

    sys.path.insert(0, str(Path(root) / "tests"))
    import test_phase18_order_review as T18  # noqa: E402  合成世界与 tests/test_phase22_execution 同一套

    dense = T18.make_dense(n=6, hours=240)
    pools = T18.make_pools(dense, dense.time_of(239))
    hours = np.asarray([h for h in (0, 24, 48, 72) for _ in range(4)], dtype=np.int64)
    symbols = np.asarray([j for _ in (0, 24, 48, 72) for j in range(4)], dtype=np.int64)
    scores = np.asarray([(0.010, 0.008, -0.010, -0.008)[j] * (1 if h else -1) for h in (0, 24, 48, 72) for j in range(4)], dtype=np.float64)
    preds = bt.Predictions(hours, symbols, scores, np.full(hours.size, 0.02))
    base = T18.rules(initial_equity=1000.0, order_risk_review=True, order_review_conservative=True)
    rules = dataclasses.replace(base, execution_watch=True, max_gross_leverage=0.35)
    cost = bt.CostSpec(0.0008, 0.0008)
    continuous = bt.run_backtest(dense, pools, preds, rules, cost, start=dense.time_of(0), end=dense.time_of(239))
    discrete = bt.run_backtest(dense, pools, preds, dataclasses.replace(rules, execution_watch=False, min_notional=1e-9), cost, start=dense.time_of(0), end=dense.time_of(239))
    left, right = ex.watch_frame(continuous.watch_rows), discrete.execution["watch"]
    assert continuous.ledger.equals(discrete.ledger) and left.height == right.height and left.height > 0
    assert continuous.watch_coverage == {"hours_total": 240, "hours_observed": 240, "hours_skipped": 0}
    data = {"smoke": True, "hours_total": 240, "hours_observed": 240, "hours_skipped": 0, "hours_over": left.height, "continuous_discrete_equal": left.equals(right)}
    folder = Path(root) / "outputs" / "_p22fix_watch_smoke"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "smoke.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十二-FIX 返工 08：78 个已落盘格的事后敞口观测只读审计")
    parser.add_argument("--shard", default="", help="K/N：只读重放第 K 片格（观测打开），结果写到 --out")
    parser.add_argument("--out", default="", help="--shard 的结果文件（JSON）")
    parser.add_argument("--merge", nargs="*", default=[], help="合并各片 JSON，写 reports/engineering/phase22_fix_execution_watch.{json,md} 与 docs/PHASE22FIX_ERRATA_01.md")
    parser.add_argument("--cells", default="", help="只跑这些格（逗号分隔）")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板走一遍链路，只写 outputs/_p22fix_watch_smoke/")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录")
    args = parser.parse_args(argv)
    root = Path(args.root)
    if args.smoke_test:
        data = smoke(root)
        print(json.dumps(data, ensure_ascii=False))
        return 0
    if args.shard:
        index, count = (int(piece) for piece in args.shard.split("/"))
        matrix = ce.load_matrix(root)
        worlds = ce.Worlds(root, matrix)
        cells = ce.all_cells(matrix)[index::count]
        if args.cells:
            wanted = set(args.cells.split(","))
            cells = [cell for cell in ce.all_cells(matrix) if cell.id in wanted]
        results: dict[str, Any] = {}
        for cell in cells:
            row = measure(root, matrix, worlds, cell)
            results[cell.id] = row
            over = sum(int(stats["hours"] or 0) for stats in row["groups"].values())
            print(f"[{cell.id}] {row['seconds']} s，超限小时 {over}，与入库相同 {row['all_identical']}", flush=True)
        if not args.out:
            raise SystemExit("--shard 需要 --out")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8", newline="\n")
        print("done", args.shard, len(results))
        return 0
    if args.merge:
        parts = [json.loads(Path(name).read_text(encoding="utf-8")) for name in args.merge]
        data = merge(root, parts)
        path = write_pair(root, data, render(data))
        erratum = Path(root) / "docs" / f"{ERRATUM}.md"
        erratum.write_text(render_erratum(data), encoding="utf-8", newline="\n")
        print(path)
        print(erratum)
        print(f"cells={data['n_cells']} identical={data['all_identical_to_landed']} complete={data['complete']} hours {data['hours_observed']:,}/{data['hours_total']:,} "
              f"constrained_match_report={data['all_constrained_match_report']}")
        return 0
    parser.error("给出 --shard K/N --out 文件、--merge 文件… 或 --smoke-test 之一")
    return 0


if __name__ == "__main__":
    sys.exit(main())
