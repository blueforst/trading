#!/usr/bin/env python
"""阶段十二-B 横向对比：实盘风控补丁、延迟压测、数据修订敏感性与早期历史盲测判决（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md；
修订 docs/PHASE12B_AMENDMENT_01.md；任务书 docs/TASK_BRIEF_PHASE12B.md）。

只读已入库的运行汇总、预检锁与本地逐小时账本，不重跑、不重训、不调参，生成
`reports/joint/phase12b_blind_and_risk/comparison.md` / `comparison.json`：

* 修订 3（旧窗数据修订敏感性）：`orig` / `fund` / `metrics` / `both` 四个变体在历史研究对照窗上的 `Q1` / `Q2`——`orig` 与已入库的
  12-A 汇总逐档逐组逐项必须恰好为 0 偏差，否则整块作废；
* 实验块 1：`Q1_VFIX` 对 `Q1`、`Q1_GUARD` / `Q2_GUARD` 对各自的底、`Q1_LAG1H` / `Q2_LAG1H` 对 `Q1` / `Q2`；
* 实验块 2（盲测）：五个候选在主计分窗（截到窗口的权益路径）上的 5 档成本指标、四腿贡献与相关性、三大崩盘切片体检，以及按事前
  锁死的门槛给出的判决（Survival Fail / Strong Pass / Conditional Pass / Alpha Fail；阶段总判决以 `B_Q1` 为准）。

用法：
    uv run python scripts/compare_phase12b.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed；ruff 零告警"
    uv run python scripts/compare_phase12b.py --only old-window      # 旧窗的实验落盘后、盲测开跑之前先核对读取与排版（盲测解封前的只读检查）
    uv run python scripts/compare_phase12b.py --only blind

退出码：报告写完即为 0（判决如何见报告与终端摘要，不与程序错误混淆）。缺任何一场的汇总、本地账本或预检锁，或与登记对不上时直接报错。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.joint import compare_p12b as cb  # noqa: E402

GATE_1_STATUSES = ("passed", "failed", "unknown")  # 与 src/indep_ai/compare_p9.py 的 GATE_1_STATUSES 同一组取值
CHOICES = {"old-window": ("old_window",), "blind": ("blind",), "all": cb.BLOCKS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十二-B 横向对比：风控补丁 / 延迟压测 / 数据修订敏感性 / 早期历史盲测判决（只读）")
    parser.add_argument(
        "--gate-1", choices=GATE_1_STATUSES, default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--only", choices=sorted(CHOICES), default="all", help="只生成哪一块：old-window（修订 3 + 实验块 1）/ blind（盲测与判决）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    report = cb.build_p12b_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note, blocks=CHOICES[args.only])
    print(cb.cp.write_report(report, Path(args.root) / cb.OUT_DIR))
    data = report["data"]
    if "blind" in data["blocks"]:
        verdict = data["verdict"]
        print(f"盲测阶段判决：{verdict['stage']}（主候选 {verdict['primary']}；三个四支柱候选各判各的）")
        for code, item in verdict["candidates"].items():
            sharpe = "-" if item["sharpe"] is None else f"{item['sharpe']:.4f}"
            rho = "-" if item["corr_abs_median"] is None else f"{item['corr_abs_median']:.4f}"
            print(f"  {code}：{item['level']}；中位净夏普 {sharpe}；对 B_T3 的差 {item['above_b_t3']}；abs(ρ) 中位数 {rho}；{'；'.join(item['reasons']) or '-'}")
        print(f"  生存底线：{'未触发' if verdict['survival']['passed'] else '触发'}；B_A3 盲测净收益（三组中位）{verdict['b_a3']['total_return_median']}")
    if "old_window" in data["blocks"]:
        sens = data["sensitivity"]
        print(f"修订 3：orig 对已入库 12-A 汇总的最大偏差 {sens['max_abs_diff']!r}（{sens['n_values_compared']:,} 个数值）——{'整块有效' if sens['passed'] else '整块作废'}")
        for row in sens["rows"]:
            print(f"  {row['code']}：" + "；".join(
                f"{kind} 基准档中位净夏普 {cb._num(item['median_sharpe'])}、Gate 3 {'通过' if item['gate_3_passed'] else '未通过'}"
                f"{'（翻转）' if row['gate_flips'][kind] else ''}" for kind, item in row["variants"].items() if kind != "orig"
            ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
