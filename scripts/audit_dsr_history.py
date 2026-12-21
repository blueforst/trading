#!/usr/bin/env python
"""DSR（Deflated Sharpe Ratio，Bailey & López de Prado 2014）历史体检入口：Phase 9 ~ 20 入库运行的只读统计审计。

只读已落盘的产物：``reports/indep_ai/<run_id>/config_snapshot.yaml``（先认定 21 折开发窗）与认定后的 ``summary.json``（基准成本档 0.08% 的
逐集成组日收益）；配置快照不是 21 折开发窗的汇总（Phase 9 ~ 12 的 12 折旧汇总、Phase 12-B 盲测汇总）一个字节都不打开，封存盲测集
（``2026-06-01`` 起）一个字节都不读。不重跑、不调参、不改任何阈值，也不改写任何历史报告，只写
``reports/indep_ai/dsr_audit/summary.md`` 与 ``.json``：试验池统计（``n_raw`` / ``n_eff`` / ``sr_var_daily`` 与纳入清单）、体检名单
（``G2-0-new`` / ``C0-seq`` / ``C1-fix`` / ``C2-fix`` / ``B3`` 与阶段二十的 ``E2`` / ``T2`` / ``T2-db06`` / ``T3`` / ``T1-db06``）的
PSR、DSR(N_eff)、DSR(N_raw)、偏度、峰度与 ``DSR(N_eff) ≥ 0.95`` 的通过情况、逐集成组明细、未纳入清单与口径说明。

用法：
    uv run python scripts/audit_dsr_history.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import dsr  # noqa: E402


def write_pair(root: Path, data: dict, markdown: str) -> Path:
    """把审计报告的 JSON 与 Markdown 写到 ``reports/indep_ai/dsr_audit/summary.{json,md}``，返回 Markdown 路径。"""
    folder = Path(root) / dsr.OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{dsr.REPORT}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = folder / f"{dsr.REPORT}.md"
    path.write_text(markdown, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DSR（Deflated Sharpe Ratio）历史体检：Phase 9 ~ 20 入库运行的只读统计审计")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    built = dsr.build_dsr_audit(Path(args.root))
    print(write_pair(Path(args.root), built["data"], built["markdown"]))
    data, pool = built["data"], built["data"]["pool"]
    print(
        f"n_runs={pool['n_runs']} n_raw={pool['n_raw']} n_eff={pool['n_eff']:.4f} sr_var_daily={pool['sr_var_daily']:.6e} "
        f"E[max](annual): n_raw {pool['expected_max_sr']['n_raw']['annual']:.4f} / n_eff {pool['expected_max_sr']['n_eff']['annual']:.4f} "
        f"| passed DSR(N_eff) >= {data['threshold']:.2f}: {data['n_passed']} / {data['n_strategies']} (DSR(N_raw): {data['n_passed_nraw']})"
    )
    for strategy in data["strategies"]:
        print(
            f"{strategy['code']:8s} {strategy['run_id']:16s} {strategy['unit']} SR={strategy['sr_annual']:.3f} skew={strategy['skew']:+.3f} "
            f"kurt={strategy['kurt']:.2f} PSR={strategy['psr']:.4f} DSR(N_eff)={strategy['dsr_neff']:.4f} DSR(N_raw)={strategy['dsr_nraw']:.4f} "
            f"{'PASS' if strategy['passed'] else 'FAIL'} ({strategy['n_passed']}/{strategy['n_units']} groups)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
