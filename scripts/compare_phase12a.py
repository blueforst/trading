#!/usr/bin/env python
"""阶段十二-A 横向对比：统一账户四支柱（T3_ASVOL + A3）与 TCN 零重训复活（docs/PHASE12A_QUAD_AND_TCN_SPEC.md 第 1.4 / 2.3 节；任务书）。

只读已入库的运行汇总与本地明细，不重跑、不重训、不调参，生成 `reports/joint/phase12a_quad_and_tcn/comparison.md` / `comparison.json`：

* 任务一：`Q0`（零回归自检）/ `Q1`（AI 0.60×）/ `Q2`（AI 1.00×）对 `T3_ASVOL` 的同台对照（5 档成本）、Gate 3、
  `Q1 − T3_ASVOL` / `Q2 − T3_ASVOL` 在 0.08% 与 0.10% 档的 10 天循环区块配对重采样（B = 1000，种子 42，90% 置信区间）、
  双冲击联合压力重放、四腿逐年损益拆解、账户保证金率 / 永续名义杠杆 / `2.2×` 触限计数；
* 任务二：`N2_F` / `N2_ZF` 对 `R_N2` 与 `A3` 的 7 项 AI 有效基线、6 相位、配对重采样、只读附录（「删日重算」与「完整重放」分表），
  以及它们与 `A3` 及 `T3_ASVOL` 的日收益相关系数矩阵。

`T3_ASVOL` 的日收益取 `Q0` 入库汇总里的规则账本（零回归自检保证逐小时逐位一致），读入时另与它的本地逐日净值
`outputs/<run_id>/daily_nav.csv` 核对。缺任何一场实验的汇总、或开关 / 集成组 / 成本档 / 窗口与登记对不上时直接报错。

用法：
    uv run python scripts/compare_phase12a.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase12a.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（Gate 3 是否达标见报告与终端摘要，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.joint import compare_p12a as cq  # noqa: E402

GATE_1_STATUSES = ("passed", "failed", "unknown")  # 与 src/indep_ai/compare_p9.py 的 GATE_1_STATUSES 同一组取值（入口脚本不直接依赖 AI 线）


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十二-A 横向对比：统一账户四支柱 Gate 3 + TCN 零重训复活（只读入库汇总）")
    parser.add_argument(
        "--gate-1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    report = cq.build_p12a_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cq.write_report(report, Path(args.root) / cq.OUT_DIR))
    data = report["data"]
    for code in ("Q1", "Q2"):
        gate = data["gate_3"][code]
        print(
            f"{code}：Gate 3 {'通过' if gate['passed'] else '未通过'}（跨集成组中位净夏普 {gate['median_sharpe']:.2f}、"
            f"中位日线最大回撤 {gate['median_max_drawdown']:.2%}）；{cq.pair_text(data['quad_pairs'][f'{code} − T3_ASVOL']['base'])}"
        )
    passed = data["baseline"]["passed"]
    print(
        "TCN 零重训复活："
        + "；".join(f"{code} {cq.pair_text(data['ai_pairs'][name]['base'])}" for code, name in (("N2_F", "N2_F − R_N2"), ("N2_ZF", "N2_ZF − N2_F")))
        + f"；7 项 AI 有效基线全部达成：{'、'.join(passed) if passed else '没有一场'}；"
        + "；".join(f"{code} {data['conclusions'][code]['reading']}" for code in ("N2_F", "N2_ZF"))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
