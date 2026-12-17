#!/usr/bin/env python
"""阶段十六横向对比入口（docs/PHASE16_COST_AWARE_SPEC.md；任务书 Step 1 / Step 2）。

只读已入库的汇总与两份只读诊断汇总，不重跑、不重训、不调参：

* ``--only turnover``（Step 1）：读 ``reports/indep_ai/phase16_cost_aware/turnover_detail.json`` 与 ``turnover_control.json``
  （由 ``scripts/diagnose_phase16_turnover.py`` 的 ``sources`` / ``controls`` 生成），写 ``turnover_attribution.md`` 与
  ``turnover_attribution.json``——一页结论（手续费花在哪、主成本是否来自可避免的主动反手 / 同向调仓）、按成交动作拆账、触发原因明细、
  五组归因与账户级约束、不反手对照、对账结果、口径说明；
* ``--only cost-aware``（Step 2）：交易成本感知训练第一批 ``C0-seq / C1 / C2-gross / C2`` 对 ``G2-0`` 与 ``C0``（= G2-P）的横向对比与判定，
  写 ``comparison.md`` 与 ``comparison.json``。

用法：
    uv run python scripts/compare_phase16.py --only turnover
    uv run python scripts/compare_phase16.py                  # Step 2 落地后：turnover + cost-aware 两份都写
    # 如实告知 Gate 1（pytest 全绿与 Ruff 零新增告警）的结论
    uv run python scripts/compare_phase16.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（结论见报告，不与程序错误混淆）。缺少任何一份诊断汇总、或某一场的归因 / 对照缺失直接报错。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p16 as cp  # noqa: E402


def write_pair(root: Path, stem: str, data: dict, markdown: str) -> Path:
    """把一份对比的 JSON 与 Markdown 写到 ``reports/indep_ai/phase16_cost_aware/<stem>.{json,md}``，返回 Markdown 路径。"""
    import json

    folder = Path(root) / cp.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{stem}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十六横向对比入口：换手归因（Step 1）与交易成本感知训练（Step 2）")
    parser.add_argument("--only", choices=("turnover", "cost-aware", "all"), default="all", help="只写哪一份报告；缺省两份都写")
    parser.add_argument(
        "--gate-1", choices=("passed", "failed", "unknown"), default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零新增告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if args.only in ("turnover", "all"):
        data = cp.build_turnover_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
        print(write_pair(Path(args.root), cp.TURNOVER_REPORT, data, cp.render_turnover_markdown(data)))
        verdict = data["verdict"]
        shares = verdict["pooled_shares"]
        print(
            "一页结论：手续费主要花在"
            f"开仓 {shares['open']:.1%} / 平仓 {shares['exit']:.1%} / 反手 {shares['reverse']:.1%} / 同向调仓 {shares['resize']:.1%}"
            f"（其中机械调仓 {shares['resize_mechanical']:.1%}）/ 强制退出 {shares['forced']:.1%}；"
            + ("主成本来自可避免的主动反手 / 同向调仓" if verdict["pooled_avoidable_dominates"] else "⚠ 主成本不是来自可避免的主动反手 / 同向调仓")
        )
        for run in data["runs"]:
            item = verdict["per_run"][run["code"]]["control"]
            print(
                f"  {run['code']}：不反手对照 手续费 {item['fees_delta_median']:+.4f}、税前盈亏 {item['pre_fee_pnl_delta_median']:+.4f}、"
                f"净盈亏 {item['net_pnl_delta_median']:+.4f}（对照 − 原账本，三组中位数）；反手新腿 {item['n_reversal_legs']} 段，"
                f"24h 内重开 {item['n_reopened_within']} 段；避亏 Σ {item['avoided_sum']:+.4f}、少赚 Σ {item['missed_sum']:+.4f}"
            )
    if args.only in ("cost-aware", "all"):
        built = cp.build_cost_aware_report(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
        print(write_pair(Path(args.root), cp.COST_REPORT, built["data"], built["markdown"]))
        answers = built["data"]["answers"]
        print(f"② {answers['increment_text']}")
        print(f"③ {answers['exposure_text']}")
        print(f"④ 保留哪条路线：{answers['route']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
