#!/usr/bin/env python
"""阶段十一横向对比：独立 AI 线双路归因（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md 第 4 节；任务书第 3 节）。

只读已入库的运行汇总，不重跑、不重训、不调参，生成 `reports/indep_ai/phase11_dual_audit/comparison.md` / `comparison.json`：

* 六场阶段十一运行（`A0 / A1 / A2 / A3` 的预测集成 × 资金费过滤 2×2、`R_N2 / R_N3` 配对）与参照 `R_B2` 的同台对照；
* 五组配对（`A1 − A0`、`A2 − A0`、`A3 − A1`、`A3 − A2`、`R_N3 − R_N2`）的中位净夏普差与 10 天循环区块重采样的 90% 置信区间；
* 7 项 AI 有效基线与逐组「继续 / 证据不足 / 停止」；预测集成归因、资金费过滤的账本对账与逐笔反事实专项对账；
* `R_N3` 对 `R_N2` 的配对保留标准与训练遥测（耗时、显存、逐折损失）；
* 三项只读诊断：持仓段按历史 24h 资金费负担分桶的归因、预测幅值分布与 ±0.20% 死区拦截率、6 相位中位净夏普的均值与极值；
* 冲击依赖（`shock_days`）与 `2026-08-19 ~ 22` 只读附录（「删日重算」与「完整重放」分表）、`2024-09-01` 共同活跃期诊断；
* 与现役最优纯规则 `T3_ASVOL` 的逐种子互补性，以及（仅当有组通过有效基线时）50/50 事前等波动拼合的只读诊断。

`T3_ASVOL` 的日收益取自本地逐日净值 `outputs/<run_id>/daily_nav.csv`；只读诊断 #2 另读各场本地的样本外预测与基准档账本，
`R_N2` 的附录「完整重放」读本地只读诊断产物——都不入库，读前都与入库汇总交叉核对。缺某场 AI 实验的汇总时直接报错；
缺本地明细时对应各格记 -（其余各节照常）。

用法：
    uv run python scripts/compare_phase11.py
    # 如实告知 Gate 1（工程与因果硬门槛）的结论
    uv run python scripts/compare_phase11.py --gate-1 passed --gate-1-note "uv run pytest -q → <测试数> passed"

退出码：报告写完即为 0（裁决见报告，不与程序错误混淆）。缺少某场实验的汇总、或六场的开关 / 模型配置 / 种子对不上登记，
或 `A0` 与已入库的 `R_B2` 对不上时直接报错。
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
    parser = argparse.ArgumentParser(description="阶段十一横向对比：预测集成 × 资金费过滤 2×2 + R_N3 配对 + 只读诊断（只读入库汇总）")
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

    report = cp.build_p11_comparison(Path(args.root), gate_1=args.gate_1, gate_1_note=args.gate_1_note)
    print(cp.write_report(report, Path(args.root) / cp.P11_OUT_DIR))
    data = report["data"]
    baseline, conclusions, pairs = data["baseline"], data["conclusions"], data["pairs"]
    interaction = pairs["A3 − A1"]["base"]["improved"] and pairs["A3 − A2"]["base"]["improved"]
    print(
        f"A1 预测集成：{data['ensemble']['text']}；A2 资金费过滤：{data['funding']['verdict']}；"
        f"A3 交互：{'0.08% 档相对 A1 与 A2 都有区间不含 0 的改善' if interaction else '0.08% 档没有同时相对 A1 与 A2 取得显著改善'}；"
        f"R_N3：{data['n3']['text']}；7 项 AI 有效基线："
        f"{'成立（' + '、'.join(baseline['passed']) + '）' if baseline['passed'] else '不成立'}"
        f"（{baseline['n_passed']} / {len(baseline['models'])} 组）；逐组结论："
        + "、".join(f"{code} {conclusions[code]['verdict']}" for code in data["codes"])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
