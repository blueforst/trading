"""Phase 22-FIX · P2（二）→ 返工 04：对比入口的 Gate 1 结论必须关联一份站得住的测试记录（docs/PHASE22FIX_TASK_SPEC.md；GLM 复验清单 04）。

反例（复验清单）：隔离 Git 仓库里两条测试一过一败，只跑通过的那条 → 记录器照记、读取器照收；跑完再改工作树（HEAD 不变）→ 旧记录仍被接受；
pytest 结束钩子把退出码改成 3、汇总行仍是全过 → 仍被接受；给 Ruff 判定 7 条同目录 B905 → 返回 ok。

一份记录要能声明 ``passed``：官方范围（``-m "not historical"`` + 不改变范围的运行选项，额外筛选只能出诊断记录）、应收 = 实跑（测试 ID 逐个比对，
含反泄漏用例）、退出码为零且无失败、提交与工作树在开始 / 结束 / 消费三个时点都对得上、Ruff 恰好只有锁定目录既有的 6 条（文件、行、列）。
返工复验 C 起应收清单还必须出自一次可信的收集并与源码静态清点对上账、必测项逐 ID 实际通过（``tests/test_phase22_fix_rework2_gate1.py``）。
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import compare_phase22 as entry
from src.config import REPO_ROOT

OFFICIAL = ["-m", "not historical", "-n", "3", "--dist", "loadgroup", "-q"]
ANTI = [f"tests/test_anti_leakage.py::test_leak_{index}" for index in range(5)]
IDS = sorted(ANTI + [f"tests/test_mod{index // 50}.py::test_{index % 50}" for index in range(2060)] + ["tests/test_historical_only.py::test_skip"])  # 5 + 2060 + 1 = 2066，按字典序
COUNTS = {"passed": 2065, "failed": 0, "errors": 0, "skipped": 1, "xfailed": 0, "xpassed": 0, "deselected": 0}
SKIPPED, REASON = "tests/test_historical_only.py::test_skip", "optional material missing"
VALID: dict[str, Any] = {
    "tool": entry.RECORD_TOOL, "record_version": entry.RECORD_VERSION, "kind": "official", "diagnostic_reasons": [],
    "commit": "0123456789abcdef0123456789abcdef01234567", "head_end": "0123456789abcdef0123456789abcdef01234567", "dirty": False, "dirty_end": False,
    "recorded_at": "2026-12-23T04:00:00+00:00",
    "environment": {
        "python": "3.12.16", "platform": "fixture", "pytest": "9.2.0", "workers": "3", "sanitised": {}, "plugins": ["xdist"], "addopts": "-ra -p no:asyncio",
        "repo_env": {}, "locale_env": {"PYTHONUTF8": "1"},
    },
    "pytest": {
        "command": OFFICIAL, "exit_code": 0, "counts": COUNTS, "summary_error": "", "tail": [],
        "summary_line": "1 skipped, 2065 passed in 2204.26s (0:36:44)",
        "n_expected": len(IDS), "n_ran": len(IDS), "missing": [], "extra": [], "skipped": [SKIPPED], "xfailed": [], "failed": [], "errored": [],
        "coverage": {"anti_leakage": 5, "historical_only_files": ["test_historical_only.py"], "files_without_tests": []},
        "scope": {"ok": True, "files": 44, "test_functions": 2066, "historical_marked": 0},
        "critical": {"files": ["tests/test_anti_leakage.py"], "n_ids": 5, "not_passed": [], "skipped": {}},
        "expected_ids": IDS, "historical_ids": [], "n_everything": len(IDS),
    },
    "ruff": {"status": "ok", "exit_code": 1, "findings": [f"{path}:{line}:{col}: {code}" for path, line, col, code in sorted(entry.RUFF_BASELINE)]},
    "eligible": True, "ineligible_reasons": [],
}
HEAD = VALID["commit"]
KIND = {"skipped": "pytest.skip", "xfailed": "pytest.xfail"}


def fake_junit(outcomes: dict[str, str]) -> str:
    """按逐项结果拼一份 JUnit XML（记录器那边是从 pytest 写出的 XML 读出逐项结果；这里反过来给一份自洽的记录造 XML）。"""
    rows = []
    for nodeid, outcome in outcomes.items():
        parts = nodeid.split("::")
        head = f'    <testcase classname="{".".join([parts[0][:-3].replace("/", "."), *parts[1:-1]])}" name="{parts[-1]}" time="0.010"'
        if outcome == "passed":
            rows.append(head + " />")
        elif outcome in KIND:
            rows.append(head + f'><skipped type="{KIND[outcome]}" message="{REASON}" /></testcase>')
        else:
            rows.append(head + '><failure message="assert 1 + 1 == 3">assert 1 + 1 == 3</failure></testcase>')
    return '<?xml version="1.0" encoding="utf-8"?>\n<testsuites name="pytest tests">\n  <testsuite name="pytest" errors="0" failures="0" skipped="1" tests="1">\n' + "\n".join(rows) + "\n  </testsuite>\n</testsuites>\n"


def _derive(tested: dict[str, Any]) -> None:
    """以记录里的各结果清单为准，重算逐项结果、脱敏 JUnit XML、跳过原因与两份 SHA-256（清单改了，派生字段跟着改）。"""
    outcomes = {nodeid: "passed" for nodeid in tested["expected_ids"]}
    for name, outcome in (("skipped", "skipped"), ("xfailed", "xfailed"), ("failed", "failed"), ("errored", "error")):
        for nodeid in tested[name]:
            outcomes[nodeid] = outcome
    tested["outcomes"] = dict(sorted(outcomes.items()))
    tested["junit_xml"] = fake_junit(outcomes)
    tested["junit_sha256"] = entry._sha256(tested["junit_xml"])
    tested["skipped_reasons"] = {nodeid: REASON for nodeid in (*tested["skipped"], *tested["xfailed"])}
    everything = sorted([*tested["expected_ids"], *tested["historical_ids"]])
    tested["n_everything"] = len(everything)
    tested["everything_sha256"] = entry._sha256("\n".join(everything))


_derive(VALID["pytest"])
VALID["pytest"]["expected_sha256"] = entry._sha256("\n".join(IDS))


def _record(tmp_path: Path, *, derive: bool = True, **changes: Any) -> Path:
    """一份自洽的测试记录；``changes`` 改的是记录里的字段。``derive`` 为真时各结果清单改了、派生字段（逐项结果 / JUnit XML / 跳过原因）跟着重算——
    被拒绝的原因是「判定」；为假时只改写下来的字段——被拒绝的原因是「与 JUnit XML 重算的对不上」（篡改记录的反例）。"""
    record = json.loads(json.dumps(VALID))
    for key, value in changes.items():
        parts = key.split(".")
        node = record
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    if derive:
        _derive(record["pytest"])
    path = tmp_path / "gate1.json"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return path


def _refused(argv: list[str], capsys: pytest.CaptureFixture[str], *pieces: str) -> None:
    with pytest.raises(SystemExit) as stopped:
        entry.main(argv)
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert all(piece in err for piece in pieces), err


def _accepted(argv: list[str]) -> None:
    assert entry.main(argv) == 0  # 消费端的拒绝一律是退出码 2


@pytest.fixture
def clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entry, "git_head", lambda root: HEAD)
    monkeypatch.setattr(entry, "git_dirty", lambda root: False)


def test_the_pytest_summary_line_is_parsed_and_a_missing_one_is_refused() -> None:
    full = dict(COUNTS, failed=12)
    assert entry.parse_pytest_summary("...\n12 failed, 2065 passed, 1 skipped in 2204.26s (0:36:44)\n") == full
    assert entry.parse_pytest_summary("=============== 2 passed, 3 warnings in 0.12s ===============\n") == dict(COUNTS, passed=2, skipped=0)
    assert entry.parse_pytest_summary("1 error, 5 passed, 3 deselected in 9.5s\n") == dict(COUNTS, passed=5, errors=1, skipped=0, deselected=3)
    with pytest.raises(ValueError, match="汇总行"):  # 进程被杀、收集阶段崩溃：没有汇总行就不能登记
        entry.parse_pytest_summary("collected 2066 items\nINTERNALERROR> Traceback (most recent call last):\n")
    with pytest.raises(ValueError, match="空输出"):
        entry.parse_pytest_summary("")


@pytest.mark.parametrize(
    "args, kind",
    [
        (OFFICIAL, "official"), (["-m", "not historical", "-q", "-p", "no:cacheprovider", "--basetemp", "C:/t", "-o", "tmp_path_retention_policy=failed"], "official"),
        (["-q"], "diagnostic"),  # 没有 -m：整个仓库（含 historical 层）
        (["-m", "not historical", "-q", "tests/test_anti_leakage.py"], "diagnostic"),  # 选跑
        (["-m", "not historical", "-k", "phase22", "-q"], "diagnostic"),
        (["-m", "not historical", "-x", "-q"], "diagnostic"),  # 遇错即停：后面的用例可能没跑
        (["-m", "not historical", "--lf", "-q"], "diagnostic"),
        (["-m", "not slow", "-q"], "diagnostic"),
        (["-m", "not historical", "--deselect", "tests/test_a.py::t", "-q"], "diagnostic"),
        (["-m", "not historical", "--dist", "load", "-n", "2", "-q"], "diagnostic"),  # 不是 loadgroup：运行选项本身也不合规
        (["-m", "not historical", "-n", "many", "-q"], "diagnostic"),
    ],
)
def test_only_the_official_scope_makes_an_official_record(args: list[str], kind: str) -> None:
    verdict, reasons = entry.classify_command(args)
    assert verdict == kind and bool(reasons) == (kind == "diagnostic"), (verdict, reasons)


def test_only_the_exact_ruff_baseline_passes() -> None:
    text = "".join(f"{path}:{line}:{col}: B905 zip() without an explicit strict= parameter\n" for path, line, col, _ in sorted(entry.RUFF_BASELINE))
    findings = entry.ruff_findings(text)
    assert len(findings) == 6 and entry.ruff_verdict(findings) == "ok"
    seven = [("src/judge/backtester.py", 69, 16, "B905")] * 7  # 复验清单的原例：同目录的 7 条 B905
    assert "新增告警" in entry.ruff_verdict(seven)
    assert "新增告警" in entry.ruff_verdict([*entry.RUFF_BASELINE, ("src/judge/backtester.py", 95, 16, "B905")])
    assert "基线不符" in entry.ruff_verdict([finding for finding in entry.RUFF_BASELINE if finding[:2] != ("src/judge/backtester.py", 91)])  # 少一条
    moved = {("src/judge/backtester.py", 92, 62, "B905") if finding[:2] == ("src/judge/backtester.py", 91) else finding for finding in entry.RUFF_BASELINE}
    assert entry.ruff_verdict(moved) != "ok"  # 同一条告警挪了一行：也不是基线
    assert "新增告警" in entry.ruff_verdict([*entry.RUFF_BASELINE, ("src/indep_ai/new.py", 1, 1, "F401")])
    assert entry.ruff_findings("src\\judge\\ledger.py:12:5: B905 zip()\nsrc/indep_ai/new.py:1:1: F401 unused import\nAll checks failed!\n") == [
        ("src/judge/ledger.py", 12, 5, "B905"), ("src/indep_ai/new.py", 1, 1, "F401"),
    ]


@pytest.mark.parametrize(
    "changes, piece",
    [
        ({"tool": "手写"}, "不是"), ({"record_version": 1}, "不是"), ({"kind": "diagnostic", "diagnostic_reasons": ["-k phase22"]}, "诊断记录"),
        ({"commit": "f" * 40}, "不是当前检出的 HEAD"), ({"head_end": "f" * 40}, "HEAD 变了"), ({"dirty": True}, "未提交代码改动"), ({"dirty_end": True}, "未提交代码改动"),
        ({"pytest.exit_code": 3}, "退出码 3"), ({"pytest.exit_code": None}, "退出码 None"),
        ({"pytest.counts": dict(COUNTS, failed=1, passed=2064)}, "失败 / 错误"), ({"pytest.counts": dict(COUNTS, errors=2, passed=2063)}, "失败 / 错误"),
        ({"pytest.counts": dict(COUNTS, passed=0, skipped=2066)}, "没有通过项"), ({"pytest.summary_error": "末行不是汇总行"}, "末行不是汇总行"),
        ({"pytest.collection_error": "collect-only 崩了"}, "应收测试清单没有采到"),
        ({"pytest.scope.ok": False}, "对上账"),
        ({"pytest.n_expected": 0, "pytest.expected_ids": [], "pytest.n_ran": 0, "pytest.missing": IDS, "pytest.skipped": [], "pytest.counts": dict(COUNTS, passed=0, skipped=0)}, "应收清单为空"),
        ({"pytest.skipped": [ANTI[0], IDS[-1]], "pytest.counts": dict(COUNTS, passed=2064, skipped=2)}, "必测项里有 1 个没有实际通过"),
        ({"pytest.critical.not_passed": [ANTI[0]]}, "必测项清单与应收 ID"),
        ({"pytest.missing": IDS[:2], "pytest.n_ran": len(IDS) - 2}, "缺料"), ({"pytest.extra": ["tests/test_new.py::x"], "pytest.n_ran": len(IDS) + 1}, "不在应收清单"),
        ({"pytest.coverage.anti_leakage": 0}, "没有反泄漏用例"), ({"pytest.coverage.files_without_tests": ["test_orphan.py"]}, "test_orphan.py"),
        ({"pytest.counts": dict(COUNTS, passed=2000)}, "对不上"), ({"pytest.expected_ids": IDS[:-1]}, "对不上"),
        ({"ruff.findings": VALID["ruff"]["findings"] + ["src/judge/backtester.py:95:16: B905"]}, "Ruff"),
        ({"ruff.findings": VALID["ruff"]["findings"][:5]}, "Ruff"), ({"ruff.status": "unavailable", "ruff.findings": []}, "Ruff"),
    ],
)
def test_gate_1_passed_is_refused_by_a_record_that_cannot_carry_it(
    tmp_path: Path, clean: None, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], piece: str
) -> None:
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path, **changes))], capsys, piece)


def test_gate_1_passed_needs_a_record_for_the_clean_current_checkout(tmp_path: Path, clean: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    _refused(["--root", str(tmp_path), "--gate-1", "passed"], capsys, "真实测试记录")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--gate-1-note", "pytest 通过"], capsys, "不接受手写")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(tmp_path / "absent.json")], capsys, "不在")
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(tmp_path / "broken.json")], capsys, "不在")
    monkeypatch.setattr(entry, "git_dirty", lambda root: True)  # 记录本身没问题，消费的时候工作区被改了
    _refused(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path))], capsys, "消费这份记录时工作区")


def test_a_valid_record_drives_the_gate_and_writes_the_evidence_into_the_note(
    tmp_path: Path, clean: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def build(root: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"data": {"answers": {key: "答" for key in entry.QUESTIONS}, "decisions": {"keep": [], "stop": []}}, "markdown": ""}

    monkeypatch.setattr(entry.cp, "build_p22_report", build)
    monkeypatch.setattr(entry.ec, "write_report", lambda built, folder: folder.as_posix())
    assert entry.main(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(_record(tmp_path))]) == 0
    assert seen["gate_1"] == "passed"
    note = seen["gate_1_note"]
    assert "应收 2066 个测试全部完成：2065 passed、0 failed、0 error（1 skipped，不计入 passed）" in note
    assert "含反泄漏用例 5 条，1 个测试文件整文件属于 historical 层" in note and HEAD[:12] in note and "开始、结束与消费时都是这个提交" in note
    assert "必测项 5 个 ID（反泄漏、资金、恢复、封存与记录器自身）全部实际通过" in note and "出自一次带标记的可信收集" in note
    assert "uv run pytest -m not historical -n 3 --dist loadgroup -q" in note and "既有的 6 条 B905" in note
    assert entry.main(["--root", str(tmp_path), "--gate-1", "unknown", "--gate-1-note", "没跑"]) == 0 and seen["gate_1"] == "unknown" and seen["gate_1_note"] == "没跑"
    capsys.readouterr()


def test_record_tests_runs_pytest_and_ruff_and_stamps_both_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], Any]] = []
    state = {"head": HEAD}

    def run(command: list[str], **kwargs: Any):
        calls.append((command, kwargs))
        if command[1:4] == ["-m", "pytest", "-q"]:
            kwargs["stdout"].write("...\n12 failed, 2065 passed, 1 skipped in 2204.26s (0:36:44)\n")  # pytest 的输出写进入口给的真实文件句柄
            state["head"] = "f" * 40  # 跑完之后 HEAD 变了
            return type("Done", (), {"returncode": 1})()
        raise FileNotFoundError("uvx")

    monkeypatch.setattr(entry, "git_head", lambda root: state["head"])
    monkeypatch.setattr(entry, "git_dirty", lambda root: True)
    out = tmp_path / "records" / "gate1.json"
    record = entry.record_tests(tmp_path, out, ["-q"], run=run)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(record, default=str))
    assert record["kind"] == "diagnostic" and record["diagnostic_reasons"] and record["commit"] == HEAD and record["head_end"] == "f" * 40
    assert record["dirty"] is True and record["dirty_end"] is True and record["pytest"]["counts"] == dict(COUNTS, failed=12) and record["pytest"]["exit_code"] == 1
    assert record["ruff"]["status"] == "unavailable" and "FileNotFoundError" in record["ruff"]["error"] and record["eligible"] is False
    assert "HEAD 变了" in " ".join(record["ineligible_reasons"]) and record["pytest"]["n_expected"] == 0  # 诊断记录不采应收清单
    commands = [command for command, _ in calls]
    assert len(commands) == 2 and commands[0][:4] == [entry.sys.executable, "-m", "pytest", "-q"] and commands[0][4].startswith("--junitxml=")  # 诊断记录不采应收清单
    assert commands[1] == ["uvx", "ruff", "check", "--output-format", "concise", "."]
    assert all(kwargs["cwd"] == tmp_path and kwargs["stdin"] == entry.subprocess.DEVNULL for _, kwargs in calls)
    pytest_call = calls[0][1]  # 无窗口启动：标准流是真实文件 / 空句柄，不是管道（xdist 给 worker 复制管道句柄会以 WinError 6 崩掉）
    assert pytest_call["stderr"] == entry.subprocess.STDOUT and "capture_output" not in pytest_call and pytest_call.get("creationflags") == entry.DETACHED.get("creationflags")


# --------------------------------------------------------------------------------------
# 真跑：同一个干净提交上的正例，与复验清单的四类反例（隔离的临时 Git 仓库）
# --------------------------------------------------------------------------------------
PASSING = "def test_selected():\n    assert True\n\n\ndef test_other():\n    assert 1 + 1 == 2\n"
ANTI_FILE = "def test_no_future_leak():\n    assert True\n"
HOOK = "import os\n\n\ndef pytest_sessionfinish(session, exitstatus):\n    if os.getenv('SIMULATE_NONZERO'):\n        session.exitstatus = 3\n"


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
        check=True, capture_output=True,
    )


def _commit(root: Path, name: str, text: str) -> None:
    (root / "tests" / name).write_text(text, encoding="utf-8", newline="\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", name)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / "tests").mkdir()
    (tmp_path / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8", newline="\n")
    _commit(tmp_path, "test_gate_temp.py", PASSING)
    _commit(tmp_path, "test_anti_leakage.py", ANTI_FILE)
    _commit(tmp_path, "conftest.py", HOOK)
    return tmp_path


def _record_real(repo: Path, name: str, args: list[str]) -> tuple[Path, dict[str, Any]]:
    path = repo.parent / f"{name}.json"
    return path, entry.record_tests(repo, path, args, ruff_baseline=frozenset())


OFFICIAL_REAL = ["-m", "not historical", "-q", "-p", "no:cacheprovider"]

@pytest.mark.slow
def test_a_real_run_of_the_official_scope_on_a_clean_commit_is_accepted(repo: Path) -> None:
    path, record = _record_real(repo, "official", OFFICIAL_REAL)
    assert record["kind"] == "official" and record["eligible"] and record["ineligible_reasons"] == []
    assert (record["commit"] == record["head_end"]) and record["dirty"] is False and record["dirty_end"] is False
    assert record["pytest"]["exit_code"] == 0 and record["pytest"]["counts"]["passed"] == 3 and record["pytest"]["n_expected"] == record["pytest"]["n_ran"] == 3
    assert record["pytest"]["missing"] == [] and record["pytest"]["coverage"]["anti_leakage"] == 1
    assert record["pytest"]["expected_ids"] == sorted(record["pytest"]["expected_ids"]) and record["environment"]["pytest"] and record["environment"]["workers"] == "1"
    loaded = entry.load_test_record(repo, path, ruff_baseline=frozenset())  # 同一个干净提交：接受
    assert "应收 3 个测试全部完成：3 passed、0 failed、0 error（无跳过）" in entry.gate_note(loaded)


@pytest.mark.slow
def test_a_selected_run_only_makes_a_diagnostic_record(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """复验清单 04 的原例一：两条测试里只跑通过的那条。"""
    path, record = _record_real(repo, "selected", ["-m", "not historical", "-q", "-p", "no:cacheprovider", "tests/test_anti_leakage.py::test_no_future_leak"])
    assert record["pytest"]["counts"]["passed"] == 1 and record["pytest"]["exit_code"] == 0 and record["pytest"]["n_expected"] == 0
    assert record["kind"] == "diagnostic" and record["eligible"] is False and any("节点" in reason for reason in record["ineligible_reasons"])
    with pytest.raises(SystemExit) as stopped:
        entry.load_test_record(repo, path, ruff_baseline=frozenset())
    assert stopped.value.code == 2 and "诊断记录不能声明 passed" in capsys.readouterr().err


@pytest.mark.slow
def test_a_nonzero_exit_is_refused_even_when_the_summary_says_everything_passed(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """复验清单 04 的原例二：结束钩子把退出码改成 3，汇总行仍然全过、ID 也齐。"""
    monkeypatch.setenv("SIMULATE_NONZERO", "1")
    path, record = _record_real(repo, "nonzero", OFFICIAL_REAL)
    assert record["pytest"]["counts"]["passed"] == 3 and record["pytest"]["exit_code"] == 3 and record["pytest"]["n_ran"] == 3
    assert any("退出码 3" in reason for reason in record["ineligible_reasons"])
    with pytest.raises(SystemExit):
        entry.load_test_record(repo, path, ruff_baseline=frozenset())
    assert "退出码 3（非零一律拒绝" in capsys.readouterr().err


@pytest.mark.slow
def test_a_record_goes_stale_when_the_working_tree_or_the_commit_moves_after_the_run(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """复验清单 04 的原例三：跑完之后改工作树但保持 HEAD，旧记录不能再被接受；提交之后 HEAD 变了同样不行。"""
    path, _ = _record_real(repo, "stale", OFFICIAL_REAL)
    (repo / "tests" / "test_gate_temp.py").write_text(PASSING.replace("1 + 1 == 2", "1 + 1 == 3"), encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit):
        entry.load_test_record(repo, path, ruff_baseline=frozenset())
    assert "消费这份记录时工作区有未提交的代码改动" in capsys.readouterr().err
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "edit")
    with pytest.raises(SystemExit):
        entry.load_test_record(repo, path, ruff_baseline=frozenset())
    assert "不是当前检出的 HEAD" in capsys.readouterr().err


@pytest.mark.slow
def test_a_failing_test_inside_the_official_scope_is_refused(repo: Path) -> None:
    _commit(repo, "test_gate_temp.py", PASSING.replace("1 + 1 == 2", "1 + 1 == 3"))
    _, record = _record_real(repo, "failing", OFFICIAL_REAL)
    assert record["pytest"]["counts"]["failed"] == 1 and record["pytest"]["failed"] == ["tests/test_gate_temp.py::test_other"] and not record["eligible"]


@pytest.mark.slow
def test_seven_b905_in_the_locked_directory_fail_the_real_ruff_check(repo: Path) -> None:
    """复验清单 04 的原例四：同目录 7 条 B905——真实 Ruff、真实基线，不再返回 ok。"""
    (repo / "src" / "judge").mkdir(parents=True)
    (repo / "src" / "judge" / "backtester.py").write_text("".join(f"def f{index}(a, b):\n    return list(zip(a, b))\n" for index in range(7)), encoding="utf-8", newline="\n")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    (repo / "pyproject.toml").write_text(pyproject[pyproject.index("[tool.ruff]") : pyproject.index("[tool.pytest.ini_options]")], encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "lint")
    _, record = _record_real(repo, "ruff", OFFICIAL_REAL)
    assert len(record["ruff"]["findings"]) == 7 and record["ruff"]["status"].startswith("新增告警") and not record["eligible"]
    assert any("Ruff" in reason for reason in record["ineligible_reasons"])
