#!/usr/bin/env python
"""阶段十二-B 实验块 2：2020–2022 早期历史零调参终极盲测的四步流水线（docs/PHASE12B_BLIND_TEST_AND_RISK_SPEC.md 第 3 节；
修订 docs/PHASE12B_AMENDMENT_01.md 第 4、5 节；任务书 docs/TASK_BRIEF_PHASE12B.md）。

绝对零调参、先立及格线再开箱。每一步都只读上一步落盘的东西，任何一步对不上直接报错（非零退出码）：

1. `preflight`：在适配器导出的面板上盘点逐月的四条腿币池人数、Carry 的现货匹配、OI_Rev 的有效 metrics 覆盖与 AI 每折的样本数
   ——不回放任何交易、不看任何盈亏——按事前登记的门槛定出可执行起点与主计分窗，写 `blind_window_lock.json` 与
   `blind_preflight.md`（已存在即拒绝），同时把登记文件、各候选配置与三套面板的 SHA-256 一起锁进去；
2. `train`：B_A3 的 9 个种子各训一遍（只训练一次）；
3. `replay <候选代号|all>`：五个候选各回放一次（B_A3 与四个联合候选都复用上一步的预测，零重训）；预检之后登记、配置或面板
   有任何一个字节的改动，或者该候选已经跑过，直接报错；
4. 横向对比与判决在 `scripts/compare_phase12b.py`（只读已落盘的汇总与本地账本）。

封存：导出面板右端硬性截在 2022-11-30 23:00 UTC；实验块 3（前向观测）不在本阶段范围内，本脚本不读取 2026-12 之后的任何数据。

用法：
    uv run python scripts/run_phase12b_blind.py preflight
    uv run python scripts/run_phase12b_blind.py train
    uv run python scripts/run_phase12b_blind.py replay B_T3        # 依次 B_T3 / B_A3 / B_Q1 / B_Q1G / B_Q2G，各只跑一次
    uv run python scripts/run_phase12b_blind.py replay all
    uv run python scripts/run_phase12b_blind.py status             # 只读：各步是否已经落盘
    uv run python scripts/run_phase12b_blind.py --smoke-test all   # 合成行情把四步与横向对比跑进 outputs/_smoke_p12b_blind/<时间戳>/

全部规则常数只来自登记文件与各候选配置，本脚本不提供任何调参入口。退出码：流程跑完即为 0（判决如何见横向对比报告，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import compare_p9 as cp  # noqa: E402
from src.joint import compare_p12b as cb  # noqa: E402
from src.joint import p12b_pipeline as pb  # noqa: E402

STEPS = ("preflight", "train", "replay", "status", "all")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段十二-B 实验块 2：早期历史零调参终极盲测（预检锁 → 训练一次 → 五个候选各回放一次）")
    parser.add_argument("step", choices=STEPS, help="preflight / train / replay <代号…|all> / status / all")
    parser.add_argument("codes", nargs="*", help="replay 的候选代号（B_T3 / B_A3 / B_Q1 / B_Q1G / B_Q2G）或 all")
    parser.add_argument("--smoke-test", action="store_true", help="合成行情把四步与横向对比跑进临时工作区（不读本地面板、不写 reports/）")
    args = parser.parse_args(argv)
    if args.smoke_test:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = REPO_ROOT / "outputs" / "_smoke_p12b_blind"
        base.mkdir(parents=True, exist_ok=True)  # 每次调用一个独立的工作区（同一秒里跑两次也不撞名）
        workspace = Path(tempfile.mkdtemp(prefix=f"{stamp}_", dir=base))
        registry, home, hook = pb.smoke_workspace(workspace)
    else:
        registry, home, hook = pb.load_registry(REPO_ROOT), REPO_ROOT / pb.REPORT_DIR, None
    con = make_console()

    def status() -> None:
        state = pb.run_state(registry, home, hook)
        for name, item in state.items():
            con.print(f"  {'已落盘' if item['done'] else '未完成'}  {name}  {item['folders']}")

    def do_preflight() -> dict:
        if home.joinpath(pb.LOCK_NAME).exists():
            raise RuntimeError(f"{(home / pb.LOCK_NAME).as_posix()} 已存在：预检锁一经产出即锁定，不重复预检（只读现状请用 status）")
        con.print(f"[preflight] 盲测预检（只看币池与样本数，不看任何盈亏）→ {home.as_posix()} ...")
        lock = pb.preflight(registry, home, console=con, config_hook=hook)
        con.print(
            f"[preflight] 可执行起点 {lock['executable_start'][:10]}；主计分窗 {lock['scoring_start'][:10]} ~ {lock['scoring_end'][:10]}"
            f"（{lock['n_scored_folds']} 折计分，{len(lock['deferred'])} 折顺延，{len(lock['caveats'])} 折如实标注，{len(lock['supplementary'])} 折只供补充观察）"
        )
        return lock

    def do_train(lock: dict) -> None:
        con.print("[train] B_A3 的 9 个种子（只训练一次）...")
        pb.train(registry, lock, home, console=con, config_hook=hook)

    def do_replay(lock: dict, codes: list[str]) -> None:
        for code in codes:
            con.print(f"[replay] {code} ...")
            pb.replay(registry, lock, home, code, console=con, config_hook=hook)

    if args.step == "status":
        status()
        return 0
    codes = list(pb.CODES) if args.step == "replay" and args.codes == ["all"] else args.codes
    if args.step == "replay" and (not codes or any(code not in pb.CODES for code in codes)):
        parser.error(f"replay 要给出候选代号（{pb.CODES}）或 all")
    if args.step == "preflight":
        do_preflight()
    elif args.step == "train":
        do_train(pb.load_lock(home))
    elif args.step == "replay":
        do_replay(pb.load_lock(home), codes)
    else:  # all：预检 → 训练 → 五个候选；冒烟时再把横向对比在同一份产物上跑一遍
        lock = do_preflight()
        do_train(lock)
        do_replay(lock, list(pb.CODES))
        if args.smoke_test:
            report = cb.build_p12b_comparison(
                REPO_ROOT, home=home, joint_reports=home / "joint", ai_reports=home / "indep_ai", outputs=workspace / "outputs",
                blocks=("blind",), registry=registry, lock=lock,
            )
            con.print(f"[compare] 冒烟的横向对比（数字没有实际意义）→ {cp.write_report(report, home / 'comparison_smoke').as_posix()}")
    status()
    con.print("完成。" + ("" if not args.smoke_test else f"（冒烟工作区 {workspace.as_posix()}，不入库）"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
