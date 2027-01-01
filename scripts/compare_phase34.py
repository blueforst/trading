#!/usr/bin/env python
"""阶段三十四横向对比与一页决策摘要入口（docs/PHASE34_REGISTER.md 口径 K34-9；docs/phase34_matrix.yaml `track4_delivery`）。

只读已落盘的产物：Track 1A 的五个千 U 执行格、Track 1B 的八场纯永续联合矩阵、Track 2 的五场训练与四个融合格（含物理体检与 DSR 试验池）。
不重跑训练、不调参、不改任何阈值；写 reports/joint/phase34_smallcap_orth_paperv2/comparison.md 与 .json。消费的每一格先过完成标记 + SHA-256 校验
（fail-closed），失败即非零退出且不覆盖上一版正式报告。

Track 3 的 ``K_PAPER_V2_34`` 五项（安全扫描 / ``src/paper`` 零改动 / 两份模板离线冒烟闭环 / 会计恒等式 / 篡改拦截与幂等重放）在本入口里**现场核验**
（:func:`paper_v2_gate`），结果传给 :func:`src.joint.compare_p34.build_p34_report`——联合层按 AST 隔离锁不导入模拟盘 v2 包，所以这一段放在脚本层。

用法：
    uv run python scripts/compare_phase34.py --record-tests outputs/_gate1/p34.json -- -m "not historical" -n 3 --dist loadgroup -q
    uv run python scripts/compare_phase34.py --gate-1 passed --test-record outputs/_gate1/p34.json
    uv run python scripts/compare_phase34.py --gate-1 unknown --gate-1-note "<依据原文>"
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import compare_phase22 as gate  # noqa: E402
from scripts import compare_phase33 as previous  # noqa: E402
from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai import eval_common as ec  # noqa: E402
from src.joint import compare_p34 as cp34  # noqa: E402

RECORD_TOOL = "scripts/compare_phase34.py --record-tests"
# 矩阵 track4_delivery.new_test_files：三份新测试文件全部进必测范围（叠加在阶段三十三及之前的必测范围之上）
CRITICAL_GLOBS: tuple[str, ...] = (*previous.CRITICAL_GLOBS, "tests/test_phase34_smallcap_exec.py", "tests/test_phase34_orth_arch.py", "tests/test_phase34_paper_v2.py")
PAPER_V2_SMOKE_HOURS = 48  # 与 tests/test_phase34_paper_v2.py 的端到端用例同一时长（合成世界 263 天，只回放样本外前 48 小时）
PAPER_V2_ITEMS: tuple[str, ...] = ("①", "②", "③", "④", "⑤")


# --------------------------------------------------------------------------------------
# Track 3：K_PAPER_V2_34 的五项现场核验
# --------------------------------------------------------------------------------------
def legacy_paper_untouched(root: Path, *, base: str = cp34.P34_BASE_COMMIT) -> dict[str, Any]:
    """② ``src/paper/`` 0 字节变动：相对分支起点 ``base`` 与工作树（``HEAD`` 与未提交改动）都没有任何 diff；``reports/paper/`` 同样干净。
    两道 ``git diff --stat`` 同时盯 ``src/paper`` 与 ``reports/paper``（返工 P0-2d：已提交的改动工作树是干净的，只有 diff 对 base 才抓得到）。"""

    def git(*args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode not in (0, 1) and args[0] != "diff":
            raise RuntimeError(f"git {' '.join(args)} 失败：{proc.stderr.strip()[:200]}")
        return proc.stdout.strip()

    guarded = ("--", "src/paper", "reports/paper")
    vs_base, vs_head, status = git("diff", "--stat", base, *guarded), git("diff", "--stat", "HEAD", *guarded), git("status", "--porcelain", *guarded)
    return {"ok": not vs_base and not vs_head and not status, "base": base, "diff_vs_base": vs_base[:400], "diff_vs_head": vs_head[:400], "status_porcelain": status[:400]}


def _flip_one_byte(path: Path) -> None:
    """把 ``equity_close`` 后的第一个数字改成另一个数字（篡改 1 字节）。"""
    text = path.read_text(encoding="utf-8")
    i = text.index('"equity_close":') + len('"equity_close":')
    path.write_text(text[:i] + ("9" if text[i] != "9" else "8") + text[i + 1:], encoding="utf-8", newline="\n")


def _flip_one_byte_binary(path: Path) -> None:
    """把文件里第一个 ASCII 数字换成另一个数字（文本模型 / 清单都适用）；没有数字就异或第一个字节（二进制 npz / pt）。"""
    data = bytearray(path.read_bytes())
    index = next((i for i, byte in enumerate(data) if 48 <= byte <= 57), None)
    if index is None:
        data[0] ^= 0xFF
    else:
        data[index] = (data[index] - 48 + 1) % 10 + 48
    path.write_bytes(bytes(data))


def _refused(call: Any, *args: Any, **kwargs: Any) -> tuple[bool, str]:
    try:
        call(*args, **kwargs)
    except (RuntimeError, ValueError) as exc:
        return True, f"{type(exc).__name__}: {exc}"[:160]
    return False, "没有拒绝"


def paper_v2_gate(root: Path, *, smoke_root: Path | None = None) -> dict[str, Any]:
    """``K_PAPER_V2_34`` 五项现场核验：① AST / 正则安全扫描 0 违规；② ``src/paper/`` 0 字节变动；③ 两份模板离线 ``--smoke-test`` 闭环全通
    （冻结 → 回放 → 哈希链入账 → 校验）；④ 双影子账本逐小时会计恒等式误差 ≤ ``1e-10``；⑤ 哈希链篡改拦截、清单 / 快照绑定与 ``--replay-booked``
    幂等重放全部通过。冒烟在 ``outputs/_paper_v2/_compare_smoke``（不入库）里现场重跑；没有 ``torch`` 的环境如实记「不可判定」（不算通过）。"""
    try:
        from src.paper_v2 import config_v2 as cf
        from src.paper_v2 import freeze_v2 as fz
        from src.paper_v2 import reporter_v2 as rp
        from src.paper_v2 import runner_v2 as runner
        from src.paper_v2 import safety as pv_safety
    except ImportError as exc:  # pragma: no cover - 只在没有 torch 的环境里走到
        return {"passed": False, "unavailable": True, "reason": f"paper_v2 不可导入（{exc}）：五项全部不可判定、不算通过", "checks": [cp34._check(name, False, None, None) for name in PAPER_V2_ITEMS], "n_passed": 0}
    tol = float(cp34.load_matrix(root)["track3_paper_v2"]["identity_tol"])
    violations = pv_safety.scan_sources(pv_safety.package_sources(root))
    c1 = cp34._check("① AST / 正则安全扫描 0 违规（禁令记号 / 网络与进程模块导入 / 行情路径白名单 / 主机名）", not violations, violations, 0,
                     scanned=[path.relative_to(root).as_posix() for path in pv_safety.package_sources(root)])
    legacy = legacy_paper_untouched(root)
    c2 = cp34._check(f"② src/paper/ 0 字节变动（相对分支起点 {cp34.P34_BASE_COMMIT} 与工作树；reports/paper/ 同样干净）", legacy["ok"], legacy, None)
    smoke_root = root / "outputs" / "_paper_v2" / "_compare_smoke" if smoke_root is None else smoke_root
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    smoke_root.mkdir(parents=True)
    smokes: dict[str, Any] = {}
    for name in cp34.PAPER_GATE_CONFIGS:
        cfg = cf.load_yaml_v2(root / "configs" / "paper_v2" / f"{name}.yaml", root=root)
        ws = smoke_root / name
        result = runner.run_smoke(cfg, ws, n_hours=PAPER_V2_SMOKE_HOURS)
        status, booked, expect = result["status"], result["booked"], result["expect"]
        ledger = ws / rp.LEDGER_NAME
        lines = len(ledger.read_text(encoding="utf-8").splitlines())
        closed = (
            result["n_hours"] == PAPER_V2_SMOKE_HOURS and booked == {"n_existing": 0, "n_appended": PAPER_V2_SMOKE_HOURS, "n_records": PAPER_V2_SMOKE_HOURS, "last_hash": status["last_hash"]}
            and status["legs_enabled"] == list(cfg.legs_enabled) and status["legs_enabled"] == expect["legs_enabled"] and status["manifest_sha256"] == expect["manifest_sha256"]
            and status["legs"][rp.A_LABEL].keys() == set(cfg.legs_enabled) and status["n_hours"] == PAPER_V2_SMOKE_HOURS and lines == PAPER_V2_SMOKE_HOURS
            and json.loads((ws / rp.STATUS_JSON).read_text(encoding="utf-8"))["last_hash"] == status["last_hash"] and result["frozen"]["in_features"] == 28
            and result["frozen"]["model_kind"] == cfg.model_kind and result["frozen"]["members"] == [member.name for member in cfg.members]
        )
        frozen = fz.load_frozen_v2(ws / "frozen_v2", sealed_from=cfg.sealed_from)
        closed = closed and all(dt.datetime.fromisoformat(member.train_max_ts) < cfg.sealed_from for member in frozen.members) and runner.verify_chain(cfg, ws)["ok"]
        # ⑤ 幂等重放：零追加、逐条哈希相同、账本字节不变、链仍完整
        before = ledger.read_bytes()
        replayed = runner.replay_booked(cfg, ws)
        idempotent = (replayed["appended"] == 0 and replayed["n_matched"] == replayed["n_booked"] == PAPER_V2_SMOKE_HOURS and replayed["last_hash"] == status["last_hash"]
                      and replayed["manifest_sha256"] == expect["manifest_sha256"] and ledger.read_bytes() == before and runner.verify_chain(cfg, ws)["ok"])
        # ⑤ 篡改拦截：账本改 1 字节 → 校验与重放都拒；清单绑定：冻结成员改 1 字节 → 读回拒；配置改过 → 与账本绑定的快照不符即拒
        tampered = smoke_root / f"{name}_tampered"
        shutil.copytree(ws, tampered)
        _flip_one_byte(tampered / rp.LEDGER_NAME)
        chain_refused, chain_msg = _refused(runner.verify_chain, cfg, tampered)
        replay_refused, replay_msg = _refused(runner.replay_booked, cfg, tampered)
        forged = smoke_root / f"{name}_forged"
        shutil.copytree(ws, forged)
        member_files = sorted((forged / "frozen_v2" / fz.MEMBER_DIR).glob("*.*"), key=lambda path: path.stat().st_size)
        _flip_one_byte_binary(member_files[0])
        manifest_refused, manifest_msg = _refused(fz.load_frozen_v2, forged / "frozen_v2", sealed_from=cfg.sealed_from)
        snapshot_refused, snapshot_msg = _refused(runner.bound_snapshot_sha, dataclasses.replace(cfg, capital=cfg.capital + 1.0), ws)
        shutil.rmtree(tampered)
        shutil.rmtree(forged)
        smokes[name] = {
            "workspace": ws.relative_to(root).as_posix(), "legs_enabled": list(cfg.legs_enabled), "capital": cfg.capital, "n_hours": result["n_hours"], "booked": booked, "closed_loop_ok": bool(closed),
            "identity_max_abs_error": status["identity_max_abs_error"], "identity_ok": status["identity_max_abs_error"] is not None and float(status["identity_max_abs_error"]) <= tol,
            "manifest_sha256": status["manifest_sha256"], "last_hash": status["last_hash"], "train_max_ts": [member.train_max_ts for member in frozen.members], "sealed_from": cfg.sealed_from.isoformat(),
            "maker_fill_rate_b": status.get("maker_fill_rate_b"), "accounts": {key: {"n_hours": value.get("n_hours")} for key, value in (status.get("accounts") or {}).items()},
            "replay_booked": {**replayed, "idempotent": bool(idempotent)},
            "tamper": {"chain_1_byte_refused": chain_refused, "chain_message": chain_msg, "replay_refused": replay_refused, "replay_message": replay_msg,
                       "frozen_member_1_byte_refused": manifest_refused, "member_file": member_files[0].name, "manifest_message": manifest_msg,
                       "changed_config_refused": snapshot_refused, "snapshot_message": snapshot_msg},
        }
    c3 = cp34._check(f"③ 离线 --smoke-test 对 3 支柱 $1k 与 4 支柱 $2k 全通（冻结 → 回放 → 哈希链入账 → 校验；各 {PAPER_V2_SMOKE_HOURS} 小时）",
                     all(item["closed_loop_ok"] for item in smokes.values()), {name: {"closed_loop_ok": item["closed_loop_ok"], "n_hours": item["n_hours"]} for name, item in smokes.items()}, None)
    worst = max(float(item["identity_max_abs_error"]) for item in smokes.values() if item["identity_max_abs_error"] is not None) if any(item["identity_max_abs_error"] is not None for item in smokes.values()) else None
    c4 = cp34._check(f"④ 双影子账本逐小时会计恒等式误差 ≤ {tol:g}", worst is not None and worst <= tol and all(item["identity_ok"] for item in smokes.values()),
                     {name: item["identity_max_abs_error"] for name, item in smokes.items()}, tol)
    c5 = cp34._check("⑤ 哈希链篡改拦截（改 1 字节即拒）、清单 / 快照绑定与 --replay-booked 幂等重放全部通过",
                     all(item["replay_booked"]["idempotent"] and all(item["tamper"][key] for key in ("chain_1_byte_refused", "replay_refused", "frozen_member_1_byte_refused", "changed_config_refused")) for item in smokes.values()),
                     {name: {"idempotent": item["replay_booked"]["idempotent"], **{key: item["tamper"][key] for key in ("chain_1_byte_refused", "replay_refused", "frozen_member_1_byte_refused", "changed_config_refused")}} for name, item in smokes.items()}, None)
    return cp34._finish_gate({"checks": [c1, c2, c3, c4, c5], "smokes": smokes, "smoke_root": smoke_root.relative_to(root).as_posix(), "identity_tol": tol, "identity_worst": worst}, 5, "K_PAPER_V2_34")


def summary_text(data: dict[str, Any]) -> list[str]:
    t1a, t1b, t2, t2c, t3 = data["t1a"], data["t1b"], data["t2"], data["t2c"], data["t3"]
    paper_text = "不可判定 / 未做" if t3 is None or t3.get("unavailable") else f"{t3['n_passed']} / 5（{'PASS' if t3['passed'] else 'FAIL'}）"
    return [
        f"K_SC_EXEC34 AI 独立格：skip_unaffordable {t1a['gates']['p34_exec_skip_u']['n_passed']} / 5、skip_and_reallocate {t1a['gates']['p34_exec_realloc_u']['n_passed']} / 5；"
        f"联合 Q_v3_perp 四项 {t1b['gate']['n_passed']} / 4（{'PASS' if t1b['gate']['passed'] else 'FAIL'}）；主模式 {t1a['primary']['primary_mode']}（{t1a['primary']['rule']}）。",
        f"K_ORTH34：分支 A {t2['gates']['A']['n_passed']} / 6、分支 B 机制体检 {t2['gates']['B_standalone']['n_passed']} / 4、叠加准入 {t2['gates']['B_overlay']['n_passed']} / 5；Track 2C：{t2c['verdict']}。",
        f"K_PAPER_V2_34：{paper_text}；封存核验{'零越界' if data['sealed'] else '未通过'}。",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段三十四 千 U 执行破壁 × 第二代正交 AI × 离线模拟盘 v2 的横向对比与一页决策摘要")
    parser.add_argument("--gate-1", choices=("passed", "failed", "unknown"), default="unknown")
    parser.add_argument("--gate-1-note", default="", help="Gate 1 = failed / unknown 时的依据原文")
    parser.add_argument("--test-record", type=Path, default=None, help="Gate 1 v4 测试记录（只与 --gate-1 passed 同时给）")
    parser.add_argument("--record-tests", type=Path, default=None, metavar="PATH", help="在当前检出上实跑 pytest 并写 Gate 1 v4 测试记录（参数写在 -- 之后）")
    parser.add_argument("--dry-run", action="store_true", help="干跑：不写报告、不要求 strict（缺证只打印），用于落盘前的结构检查")
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    root = Path(args.root)
    if args.record_tests is not None:
        pytest_args = [arg for arg in args.pytest_args if arg != "--"]
        if not pytest_args:
            gate.refuse("--record-tests 需要给 pytest 的参数（写在 -- 之后）")
        record = gate.record_tests(root, args.record_tests, pytest_args, tool=RECORD_TOOL, critical=CRITICAL_GLOBS)
        kind_text = "官方范围" if record["kind"] == "official" else "诊断记录（不能声明 passed）"
        tree_text = "有未提交改动" if record["dirty"] else "干净检出"
        print(f"测试记录 {args.record_tests.as_posix()}：{kind_text}，提交 {record['commit'][:12]}（{tree_text}），{record['pytest']['counts']}，Ruff {record['ruff']['status']}")
        for reason in record["ineligible_reasons"]:
            print(f"  不能用来声明 passed：{reason}")
        return 0
    gate_1, gate_1_note = args.gate_1, args.gate_1_note
    if gate_1 == "passed":
        if args.gate_1_note:
            gate.refuse("Gate 1 = passed 的依据只能来自测试记录（--test-record），不接受手写的 --gate-1-note")
        if args.test_record is None:
            gate.refuse(f"Gate 1 = passed 需要真实测试记录：先跑 {RECORD_TOOL}，再用 --test-record 指向它")
        gate_1_note = gate.gate_note(gate.load_test_record(root, args.test_record, tool=RECORD_TOOL, critical=CRITICAL_GLOBS), tool=RECORD_TOOL)
    elif args.test_record is not None:
        gate.refuse("--test-record 只与 --gate-1 passed 同时给；failed / unknown 的依据写在 --gate-1-note")
    paper_gate = paper_v2_gate(root)
    if args.dry_run:
        built = cp34.build_p34_report(root, gate_1=gate_1, gate_1_note=gate_1_note, strict=False, paper_gate=paper_gate)
        print("\n".join(summary_text(built["data"])))
        print(f"干跑：报告未写入（{len(built['markdown'].splitlines())} 行）。")
        return 0
    built = cp34.build_p34_report(root, gate_1=gate_1, gate_1_note=gate_1_note, paper_gate=paper_gate)
    print(ec.write_report(built, root / cp34.OUT_DIR))
    for line in summary_text(built["data"]):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
