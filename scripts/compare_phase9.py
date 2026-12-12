#!/usr/bin/env python
"""阶段九横向对比：Part A 纯规则线 2×2 归因封口 + Part B 独立 AI 线首轮六模型对照
（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 1.2 / 4.3 / 5 节；任务书一.3、二.5）。

只读已入库的运行汇总（`reports/<branch>/<run_id>/summary.json` 与配置快照），不重跑、不重算回测、不调参，生成两张报告
（各自含 `comparison.md` / `comparison.json`）：

* `reports/portfolio/phase9_rule_2x2/`：T2 / T2_PSVOL / T3_ASVOL / T3 的 2×2 归因矩阵与交互项（T3_ASVOL 为纯对照，不裁决）；
* `reports/indep_ai/phase9_ai_round1/`：B1–B3 + N1–N3 汇总对照、共同日期区块重采样的净夏普差、与 T3 的相关性 / T3 亏损区间里的
  同期表现，以及三条预登记裁决。

入库汇总里没有各场纯规则实验的日收益序列与最差自然月，这两项读各场本地逐日净值 `outputs/<run_id>/daily_nav.csv`
（不入库的明细）的基准成本档，并与入库汇总交叉核对。缺某场实验的汇总时直接报错；只有 T3 的本地逐日净值缺失时，相关各格记 -。

用法：
    uv run python scripts/compare_phase9.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase9.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：两张报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少某场实验的汇总时直接报错。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p9 as cp  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段九横向对比：纯规则 2×2 归因封口 + 独立 AI 线首轮六模型对照（只读入库汇总）")
    parser.add_argument(
        "--gate-1", choices=cp.GATE_1_STATUSES, default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)

    reports = cp.build_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    for part, out_dir in (("rule", cp.RULE_OUT_DIR), ("ai", cp.AI_OUT_DIR)):
        path = cp.write_report(reports[part], Path(args.root) / out_dir)
        print(f"{part}: {path}")
    verdicts = reports["ai"]["data"]["verdicts"]
    print(f"有效基线成立：{'是' if verdicts['valid_baseline']['passed'] else '否'}；N2 扩容支持：{'是' if verdicts['n2_expansion']['passed'] else '否'}；"
          f"容量过拟合信号：{'触发' if verdicts['capacity_overfit']['signal'] else '未触发'}；下一轮方向：{verdicts['next_step']['priority']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
