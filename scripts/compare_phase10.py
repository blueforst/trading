#!/usr/bin/env python
"""阶段十横向对比：独立 AI 线 Round 1.5（交易映射修复 + 横截面残差标签对照；docs/PHASE10_AI_R15_SPEC.md 第 3 节；任务书一.3、二.4）。

只读已入库的运行汇总，不重跑、不重算回测、不调参，生成 `reports/indep_ai/phase10_ai_r15/comparison.md` / `comparison.json`：

* 七场阶段十运行（Group M：`M_B1 / M_B2 / M_B3 / M_N2`；Group R：`R_B2 / R_B3 / R_N2`）与阶段九参照 `B1 / B2 / B3 / N2` 的同台对照；
* 映射修复前后（Group M 对阶段九原版：净夏普、年化波动、BTC beta、换手、回撤、盯市杠杆）；
* 三条预登记裁决：映射修复有效性、Round 1.5 有效基线、残差标签增益（R − M 的净夏普差与 10 天循环区块重采样的 90% 置信区间）；
* 与现役最优纯规则 `T3_ASVOL` 及 `T3` 的日收益相关系数、`T3_ASVOL` 亏损日 / 最差月份 / 最大回撤期里的同期表现，
  以及（仅当有模型通过有效基线时）50/50 事前等波动拼合的只读诊断。

`T3_ASVOL` / `T3` 的日收益取自本地逐日净值 `outputs/<run_id>/daily_nav.csv`（不入库的明细，与入库汇总交叉核对）；
缺某场 AI 实验的汇总时直接报错，缺 `T3_ASVOL` 的本地逐日净值时互补性各格记 -（三条裁决照常）。

用法：
    uv run python scripts/compare_phase10.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase10.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少某场实验的汇总、或七场的映射开关 / 标签口径对不上登记时直接报错。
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
    parser = argparse.ArgumentParser(description="阶段十横向对比：Group M / Group R 七场 + 阶段九参照 + 纯规则 T3_ASVOL / T3（只读入库汇总）")
    parser.add_argument(
        "--gate-1", choices=cp.GATE_1_STATUSES, default="unknown",
        help="Gate 1（pytest 全绿与 Ruff 零告警）的结论，由调用方如实告知；缺省 unknown",
    )
    parser.add_argument("--gate-1-note", default="", help="Gate 1 结论的依据原文（如 pytest 的通过数）")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    report = cp.build_p10_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.P10_OUT_DIR))
    verdicts = report["data"]["verdicts"]
    baseline, gain = verdicts["valid_baseline"], verdicts["residual_gain"]["summary"]
    print(
        f"裁决 1 映射修复：{'有效' if verdicts['mapping_repair']['passed'] else '未完全有效'}；"
        f"裁决 2 有效基线：{'成立（' + '、'.join(baseline['passed']) + '）' if baseline['passed'] else '不成立'}"
        f"（{baseline['n_passed']} / {len(verdicts['valid_baseline']['models'])} 场）；"
        f"裁决 3 残差标签增益：0.08% 档点估计为正 {gain['base']['n_positive']} / {verdicts['residual_gain']['n_pairs']}、"
        f"区间不含 0 {gain['base']['n_ci_excluding_zero']} / {verdicts['residual_gain']['n_pairs']}；"
        f"0.10% 档点估计为正 {gain['stress']['n_positive']} / {verdicts['residual_gain']['n_pairs']}、"
        f"区间不含 0 {gain['stress']['n_ci_excluding_zero']} / {verdicts['residual_gain']['n_pairs']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
