"""Phase 22-FIX · P2（二）对比入口的 Gate 1 结论必须关联真实测试记录与提交哈希（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

反例（复查单）：``scripts/compare_phase22.py`` 允许随手传 ``--gate-1 passed`` 与一句手写的依据原文，报告里的「Gate 1 通过」没有任何测试记录可查。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import compare_phase22 as entry

HEAD = "0123456789abcdef0123456789abcdef01234567"
COUNTS = {"passed": 2065, "failed": 0, "errors": 0, "skipped": 1, "xfailed": 0, "xpassed": 0, "deselected": 0}
VALID: dict[str, Any] = {
    "tool": entry.RECORD_TOOL, "commit": HEAD, "dirty": False, "recorded_at": "2026-12-23T04:00:00+00:00",
    "pytest": {"command": ["-n", "3", "--dist", "loadgroup", "-m", "not historical"], "exit_code": 0, "counts": COUNTS, "summary_error": "", "tail": []},
    "ruff": {"status": "ok", "exit_code": 1, "findings": [f"src/judge/j{i}.py: {entry.RUFF_BASELINE[0]}" for i in range(6)]},
}


def _record(tmp_path: Path, **changes: Any) -> Path:
    record = json.loads(json.dumps(VALID))
    for key, value in changes.items():
        if "." in key:
            outer, inner = key.split(".")
            record[outer][inner] = value
        else:
            record[key] = value
    path = tmp_path / "gate1.json"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return path


def _refused(argv: list[str], capsys: pytest.CaptureFixture[str], piece: str) -> None:
    with pytest.raises(SystemExit) as stopped:
        entry.main(argv)
    assert stopped.value.code == 2 and piece in capsys.readouterr().err


def test_the_pytest_summary_line_is_parsed_and_a_missing_one_is_refused() -> None:
    full = dict(COUNTS, failed=12)
    assert entry.parse_pytest_summary("...\n12 failed, 2065 passed, 1 skipped in 2204.26s (0:36:44)\n") == full
    assert entry.parse_pytest_summary("=============== 2 passed, 3 warnings in 0.12s ===============\n") == dict(COUNTS, passed=2, skipped=0)
    assert entry.parse_pytest_summary("1 error, 5 passed, 3 deselected in 9.5s\n") == dict(COUNTS, passed=5, errors=1, skipped=0, deselected=3)
    with pytest.raises(ValueError, match="汇总行"):  # 进程被杀、收集阶段崩溃：没有汇总行就不能登记
        entry.parse_pytest_summary("collected 2066 items\nINTERNALERROR> Traceback (most recent call last):\n")
    with pytest.raises(ValueError, match="空输出"):
        entry.parse_pytest_summary("")


def test_only_the_locked_ruff_baseline_passes() -> None:
    text = "src\\judge\\ledger.py:12:5: B905 zip() without an explicit strict= parameter\nsrc/indep_ai/new.py:1:1: F401 unused import\nAll checks failed!\n"
    findings = entry.ruff_findings(text)
    assert findings == [("src/judge/ledger.py", "B905"), ("src/indep_ai/new.py", "F401")]
    assert entry.ruff_verdict(findings) == "新增告警：src/indep_ai/new.py:F401" and entry.ruff_verdict([]) == "ok"
    assert entry.ruff_verdict([("src/judge/a.py", "B905"), ("src/judge/b.py", "B905")]) == "ok"


def test_gate_1_passed_is_refused_without_a_record_tied_to_the_current_clean_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(entry, "git_head", lambda root: HEAD)
    _refused(["--root", str(tmp_path), "--gate-1", "passed"], capsys, "真实测试记录")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--gate-1-note", "pytest 通过"], capsys, "不接受手写")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(tmp_path / "absent.json")], capsys, "不在")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path, tool="手写"))], capsys, "不是")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path, commit="f" * 40))], capsys, "不是当前检出的 HEAD")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path, dirty=True))], capsys, "未提交代码改动")
    failed = str(_record(tmp_path, **{"pytest.counts": dict(COUNTS, failed=1, passed=2064)}))
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", failed], capsys, "失败 / 错误")
    none_passed = str(_record(tmp_path, **{"pytest.counts": dict(COUNTS, passed=0, skipped=2066)}))
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", none_passed], capsys, "没有通过项")
    no_summary = str(_record(tmp_path, **{"pytest.summary_error": "末行不是汇总行"}))
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", no_summary], capsys, "失败 / 错误")
    lint = str(_record(tmp_path, **{"ruff.status": "新增告警：src/indep_ai/x.py:F401"}))
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", lint], capsys, "Ruff")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path, **{"ruff.status": "unavailable"}))], capsys, "Ruff")


def test_a_valid_record_drives_the_gate_and_writes_the_evidence_into_the_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: dict[str, Any] = {}

    def build(root: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"data": {"answers": {key: "答" for key in entry.QUESTIONS}, "decisions": {"keep": [], "stop": []}}, "markdown": ""}

    monkeypatch.setattr(entry, "git_head", lambda root: HEAD)
    monkeypatch.setattr(entry.cp, "build_p22_report", build)
    monkeypatch.setattr(entry.ec, "write_report", lambda built, folder: folder.as_posix())
    assert entry.main(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path))]) == 0
    assert seen["gate_1"] == "passed"
    note = seen["gate_1_note"]
    assert "2065 passed、0 failed、0 error" in note and "1 skipped，不计入 passed" in note and HEAD[:12] in note and "干净检出" in note
    assert "uv run pytest -n 3 --dist loadgroup -m not historical" in note and "既有 6 条 B905" in note
    assert entry.main(["--root", str(tmp_path), "--gate-1", "unknown", "--gate-1-note", "没跑"]) == 0 and seen["gate_1"] == "unknown" and seen["gate_1_note"] == "没跑"
    capsys.readouterr()


def test_record_tests_runs_pytest_and_ruff_and_stamps_the_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], Any]] = []

    def run(command: list[str], **kwargs: Any):
        calls.append((command, kwargs))
        if command[1:4] == ["-m", "pytest", "-q"]:
            kwargs["stdout"].write("...\n12 failed, 2065 passed, 1 skipped in 2204.26s (0:36:44)\n")  # pytest 的输出写进入口给的真实文件句柄
            return SimpleNamespace(returncode=1)
        raise FileNotFoundError("uvx")

    monkeypatch.setattr(entry, "git_head", lambda root: HEAD)
    monkeypatch.setattr(entry, "git_dirty", lambda root: True)
    out = tmp_path / "records" / "gate1.json"
    record = entry.record_tests(tmp_path, out, ["-q"], run=run)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(record, default=str)) and record["commit"] == HEAD and record["dirty"] is True
    assert record["pytest"]["counts"] == dict(COUNTS, failed=12) and record["pytest"]["exit_code"] == 1 and record["pytest"]["command"] == ["-q"]
    assert record["ruff"]["status"] == "unavailable" and "FileNotFoundError" in record["ruff"]["error"]
    assert [command for command, _ in calls] == [[entry.sys.executable, "-m", "pytest", "-q"], ["uvx", "ruff", "check", "--output-format", "concise", "."]]
    assert all(kwargs["cwd"] == tmp_path and kwargs["stdin"] == entry.subprocess.DEVNULL for _, kwargs in calls)
    pytest_call = calls[0][1]  # 无窗口启动：标准流是真实文件 / 空句柄，不是管道（xdist 给 worker 复制管道句柄会以 WinError 6 崩掉）
    assert pytest_call["stderr"] == entry.subprocess.STDOUT and "capture_output" not in pytest_call and pytest_call.get("creationflags") == entry.DETACHED.get("creationflags")
