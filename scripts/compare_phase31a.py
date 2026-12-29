"""Phase 31A Track 3 入口：汇总已入库的 Track 1 / Track 2 报告 → 主决策报告

``reports/alpha_lab/phase31a_scout/report.{json,md}``（① AI 盈利行为 + 行为族归因、② 16 探针残差审计 + Phase 31B
架构决策矩阵、③ 8 个新支柱盲筛 + `K_NEW_PILLAR31A` 判定 + 正交相关矩阵、④ 封存零越界核验）。

只读已入库 JSON，不读面板、不跑回测。

用法::

    python scripts/compare_phase31a.py --reports-root reports/alpha_lab

缺省 ``--reports-root`` 为仓库内 ``reports/alpha_lab``；也可传主仓绝对路径只读。产物写到 ``<reports-root>/phase31a_scout/report.{json,md}``。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.alpha_lab import attribution as at  # noqa: E402
from src.alpha_lab import compare_p31a as cp  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 31A 主决策报告（只读汇总 Track 1 / Track 2）")
    parser.add_argument("--reports-root", default=str(_ROOT / "reports" / "alpha_lab"),
                        help="reports/alpha_lab 目录（含 phase31a_scout / phase31a_pillars）")
    parser.add_argument("--out-dir", default=None, help="输出目录（缺省 <reports-root>/phase31a_scout）")
    args = parser.parse_args(argv)
    root = Path(args.reports_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else root / cp.SCOUT_REL
    report = cp.build_report(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    at.write_json(out_dir / "report.json", report)
    (out_dir / "report.md").write_text(cp.render_report_md(report), encoding="utf-8", newline="\n")
    c = report["conclusion"]
    print(
        f"[compare31a] 写入 {out_dir.relative_to(_ROOT).as_posix() if out_dir.is_relative_to(_ROOT) else out_dir.as_posix()}/report.{{json,md}}；"
        f"新支柱通过 {c['pillars_passed']}/{c['pillars_total']}；残差最强族 {c['residual_top_group']}（{c['residual_top_probe']}）；"
        f"封存核验 {'通过' if c['sealed_ok'] else '未通过'}；恒等式最大误差 {c['identity_error_max']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
