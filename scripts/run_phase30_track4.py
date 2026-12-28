#!/usr/bin/env python
"""阶段三十 Track 4：条件触发的机械判定与条件场配置的生成（docs/PHASE30_REGISTER.md 第 3.7 节 / 第 5 节、口径 K30-14）。

只读三份触发判定：``reports/indep_ai/phase30_exec/trigger.json``（``K_EXEC30``）、``reports/indep_ai/phase30_adapt/trigger.json``（``K_ADAPT30``）、
``reports/indep_ai/phase30_film/trigger.json``（``K_FILM30``）和已落盘的联合运行，按登记第 3.7 节机械决定哪些条件场触发；未触发的不补跑、触发了的必须
跑齐。不重跑、不调参、不改任何阈值。配置生成在 :mod:`src.joint.compare_p30`（``plan_state30`` / ``make_config30``）。

用法：
    uv run python scripts/run_phase30_track4.py --plan            只读：打印触发清单与每一场的落盘状态（不写任何文件）
    uv run python scripts/run_phase30_track4.py --make-configs    为触发了、但还没有配置的条件场生成 configs/joint/<名>.yaml（只生成不存在的）
    uv run python scripts/run_phase30_track4.py --make-configs --only p30_q4_adapt    只生成这一场（_mk / _5y 要等近期窗场落盘才派生）
启动各场（串行、只跑一次、Classic）：uv run python scripts/run_phase12a_quad.py --config configs/joint/<名>.yaml --run-id <名> --no-stress
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.joint import compare_p30 as cp  # noqa: E402


def _best(block: dict | None) -> str:
    return "无" if not block else str(block.get("cell"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段三十 Track 4：条件触发的机械判定与条件场配置生成")
    parser.add_argument("--plan", action="store_true", help="只读：打印触发清单与落盘状态")
    parser.add_argument("--make-configs", action="store_true", help="为触发了、但还没有配置的条件场生成配置（只生成不存在的）")
    parser.add_argument("--only", default="", help="与 --make-configs 连用：只生成逗号分隔的这几个条件场（都必须在触发清单里）")
    parser.add_argument("--root", default=str(_ROOT), help="仓库根目录")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if not (args.plan or args.make_configs):
        parser.error("需要 --plan 或 --make-configs")
    root = Path(args.root)
    state = cp.plan_state30(root)
    trigger = state["trigger"]
    print(
        f"K_EXEC30：过线 {state['exec'].get('n_passed')} / {state['exec'].get('n_candidates')}（24H 组 {trigger['exec']}，Exec_best {_best(trigger['Exec_best'])}）；"
        f"K_ADAPT30：过线 {state['adapt'].get('n_passed')} / {state['adapt'].get('n_candidates')}（{trigger['adapt']}，Adapt_best {_best(trigger['Adapt_best'])}）；"
        f"K_FILM30：过线 {state['film'].get('n_passed')} / {state['film'].get('n_candidates')}（{trigger['film']}，Film_best {_best(trigger['Film_best'])}）\n"
        f"近期窗 Classic Q_v4 已落盘 {state['classic']}，胜出 {state['best']}；触发清单 {state['plan']}"
        + (f"；未落盘的 p30_q4_* 目录 {state['stale']}" if state["stale"] else "")
    )
    for name, status in state["status"].items():
        print(f"  {name}: {status}（{cp.Q4_LABELS[name]}）")
    if args.only:
        wanted = [item.strip() for item in args.only.split(",") if item.strip()]
        unknown = [name for name in wanted if name not in state["plan"]]
        if unknown or not args.make_configs:
            parser.error(f"--only 只能列触发清单里的条件场并对 --make-configs 使用：不在清单里的是 {unknown}")
        for name in wanted:
            if state["status"][name] == "pending":
                print("wrote", cp.make_config30(root, name, state).as_posix())
    elif args.make_configs:
        for name in state["plan"]:
            if state["status"][name] == "pending":
                print("wrote", cp.make_config30(root, name, state).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
