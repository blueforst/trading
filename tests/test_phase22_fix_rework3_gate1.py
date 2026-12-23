"""Phase 22-FIX 第三轮独立验收 · P1：Gate 证据——测试记录消费端的全量交叉对账、脱敏 JUnit 留档、必测范围的自动约束。

反例（第三轮独立验收任务书 §5；独立验收方在返工复验的候选提交上实测）：``record_problems`` 把「实跑过、又不在任何非通过清单里」的测试 ID 默认记成
通过，于是**清空 ``pytest.skipped`` 与 ``pytest.critical.not_passed``、只保留汇总计数里的 ``skipped: 1``** 的一份记录会被接受；来源隔离测试
``tests/test_phase22_fix_rework2_sources.py`` 的 8 个用例也不在必测范围（``CRITICAL_FILES``）里。

修后：
* 记录里内嵌脱敏后的 JUnit XML（另在记录旁边留一份 ``*.junit.xml``），消费端**只**从这份 XML 重算逐项结果，再核对记录里的每一张清单、计数、
  汇总行与 SHA-256——上面那份记录在「跳过清单」「必测项清单」两处对不上，拒绝；自洽的正常记录照旧接受；
* 必测范围由通配式推出（Phase 22-FIX 家族的测试文件整体在内），``tests/landed_paths.py`` 里每一个打 historical 标记的装饰器都必须登记在
  记录器的静态清点名单里——今后新增一个这样的测试文件或装饰器，不可能再漏登记。
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import landed_paths
from scripts import compare_phase22 as entry
from test_phase22_fix_gate1 import ANTI, COUNTS, HEAD, HOOK, PASSING, _commit, _git, _record
from test_phase22_fix_rework2_gate1 import ANTI_SKIP, ANTI_SKIPPED, _record_counting

SKIPPED = "tests/test_historical_only.py::test_skip"  # 夹具里唯一一条可选跳过（不在必测文件里）
CRITICAL_SKIP = {"pytest.skipped": [ANTI[0]], "pytest.counts": dict(COUNTS, passed=2064, skipped=2)}  # 必测项里的一条被跳过（计数照实：2 skipped）


@pytest.fixture
def clean(monkeypatch: pytest.MonkeyPatch) -> None:  # 消费端眼中的「当前检出」：提交与记录相同、工作区干净
    monkeypatch.setattr(entry, "git_head", lambda root: HEAD)
    monkeypatch.setattr(entry, "git_dirty", lambda root: False)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """隔离的临时 Git 仓库：两条普通用例 + 一条反泄漏用例 + 一个把退出码留痕的 conftest。"""
    _git(tmp_path, "init", "-q")
    (tmp_path / "tests").mkdir()
    (tmp_path / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8", newline="\n")
    _commit(tmp_path, "test_gate_temp.py", PASSING)
    _commit(tmp_path, "test_anti_leakage.py", "def test_no_future_leak():\n    assert True\n")
    _commit(tmp_path, "conftest.py", HOOK)
    return tmp_path


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _consistent(tmp_path: Path, **build: Any) -> Path:
    """一份自洽的测试记录（各结果清单改了，派生字段跟着重算）。返工复验版的夹具没有 ``derive``：那时直接按旧夹具造——本文件的用例要能在
    基线提交上取到「原版会放行」的失败签名。"""
    if "derive" in inspect.signature(_record).parameters:
        return _record(tmp_path, derive=True, **build)
    return _record(tmp_path, **build)


def _tampered(tmp_path: Path, *, build: dict[str, Any] | None = None, **changes: Any) -> Path:
    """先造一份自洽的记录，再只改写下来的字段（``a.b`` 形式；值为 ``...`` 表示删掉这个键）——逐项结果 / JUnit XML / 跳过原因这些派生字段原样不动：
    这就是篡改一份记录。"""
    path = _consistent(tmp_path, **(build or {}))
    record = _load(path)
    for key, value in changes.items():
        parts = key.split(".")
        node: Any = record
        for part in parts[:-1]:
            node = node[part]
        if value is ...:
            del node[parts[-1]]
        else:
            node[parts[-1]] = value
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return path


def _accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entry.cp, "build_p22_report", lambda root, **kwargs: {"data": {"answers": {key: "答" for key in entry.QUESTIONS}, "decisions": {"keep": [], "stop": []}}, "markdown": ""})
    monkeypatch.setattr(entry.ec, "write_report", lambda built, folder: folder.as_posix())
    assert entry.main(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(tmp_path / "gate1.json")]) == 0  # 消费端的拒绝一律是退出码 2


def _refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str], path: Path, *pieces: str) -> None:
    with pytest.raises(SystemExit) as stopped:
        entry.main(["--root", str(tmp_path), "--gate-1", "passed", "--test-record", str(path)])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert all(piece in err for piece in pieces), err


def test_consumer_recomputes_from_the_junit_and_refuses_a_record_with_cleared_skip_lists(tmp_path: Path, clean: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """任务书 §5 的反例：必测项里的一条被跳过，如实写的记录被拒绝；把 ``pytest.skipped`` 与 ``pytest.critical.not_passed`` 两张清单清空、只保留
    汇总计数里的 ``skipped: 1``——修前这份记录被接受（「实跑过又不在任何非通过清单里」被默认记成通过），修后逐项结果只从留档的 JUnit XML
    重算，两张清单都对不上，拒绝。没有跳过的正常记录照旧接受。"""
    _consistent(tmp_path)
    _accepted(tmp_path, monkeypatch)  # 正常记录照旧接受
    _refusal(tmp_path, capsys, _consistent(tmp_path, **CRITICAL_SKIP), "必测项里有 1 个没有实际通过")
    path = _tampered(tmp_path, build=CRITICAL_SKIP, **{"pytest.skipped": [], "pytest.critical.not_passed": []})
    assert _load(path)["pytest"]["counts"]["skipped"] == 2  # 汇总计数照实留着 2 个跳过（可选的 1 个 + 必测项的 1 个）
    _refusal(tmp_path, capsys, path, "skipped 清单", "必测项")


@pytest.mark.parametrize(
    "edit, pieces",
    [
        (lambda tested: tested.update(skipped=[]), ("skipped 清单",)),
        (lambda tested: tested["skipped_reasons"].clear(), ("跳过原因",)),
        (lambda tested: tested["outcomes"].update({SKIPPED: "passed"}), ("逐项结果清单",)),
        (lambda tested: tested.pop("junit_xml"), ("没有留档的 JUnit XML",)),
        (lambda tested: tested.update(junit_xml=tested["junit_xml"].replace(' type="pytest.skip"', ' type="pytest.xfail"')), ("SHA-256",)),
        (lambda tested: tested.update(junit_xml="<testsuites />"), ("SHA-256", "逐项结果清单")),
        (lambda tested: tested.update(junit_xml="<testsuites>"), ("读不出",)),
        (lambda tested: tested.update(counts=dict(COUNTS, passed=2066, skipped=0)), ("汇总行的计数",)),
        (lambda tested: tested.update(summary_line="2066 passed in 2204.26s (0:36:44)"), ("汇总行",)),
        (lambda tested: tested.update(summary_line="collected 2066 items"), ("汇总行",)),
        (lambda tested: tested.update(n_ran=2065), ("实跑个数",)),
        (lambda tested: tested["expected_ids"].append(ANTI[0]), ("重复",)),
        (lambda tested: tested.update(expected_sha256="0" * 64), ("SHA-256",)),
        (lambda tested: tested.update(historical_ids=None), ("historical ID 清单",)),
        (lambda tested: tested.update(missing=[ANTI[0]]), ("缺料清单",)),
        (lambda tested: tested.update(extra=["tests/test_new.py::x"]), ("不在应收清单",)),
        (lambda tested: tested["coverage"].update(anti_leakage=4), ("覆盖情况",)),
        (lambda tested: tested.update(xfailed=[ANTI[0]]), ("xfailed 清单",)),
    ],
)
def test_every_derived_field_of_the_record_must_match_what_the_junit_recomputes(
    tmp_path: Path, clean: None, capsys: pytest.CaptureFixture[str], edit: Callable[[dict[str, Any]], None], pieces: tuple[str, ...]
) -> None:
    """逐项交叉对账：记录里每一张派生的清单 / 计数 / 汇总行 / 哈希，只改一处、别的都不动，就必须被拒绝并说清楚是哪一处。"""
    path = _consistent(tmp_path)
    record = _load(path)
    edit(record["pytest"])
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    _refusal(tmp_path, capsys, path, *pieces)


def test_the_sidecar_junit_must_be_the_same_copy_as_the_embedded_one(tmp_path: Path, clean: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """记录旁边留档的 ``*.junit.xml`` 给验收方独立重算用：不在，按内嵌的那份核；在，就必须与内嵌的是同一份字节。"""
    path = _consistent(tmp_path)
    sidecar = path.with_suffix(".junit.xml")
    _accepted(tmp_path, monkeypatch)
    sidecar.write_text(_load(path)["pytest"]["junit_xml"], encoding="utf-8", newline="\n")
    _accepted(tmp_path, monkeypatch)
    sidecar.write_text(sidecar.read_text(encoding="utf-8").replace(' type="pytest.skip"', ' type="pytest.xfail"'), encoding="utf-8", newline="\n")
    _refusal(tmp_path, capsys, path, "留档的 JUnit XML")


def test_critical_scope_is_derived_from_globs_so_new_fix_family_files_cannot_be_forgotten(tmp_path: Path) -> None:
    """必测范围由通配式推出：Phase 22-FIX 家族（``tests/test_phase22_fix*.py``）整体在内，豁免必须写明原因；来源隔离与本轮的两个测试文件都在其中。"""
    assert entry.critical_files(entry._ROOT) == entry.CRITICAL_FILES
    family = sorted(path.name for path in (entry._ROOT / "tests").glob("test_phase22_fix*.py"))
    assert {"test_phase22_fix_rework2_sources.py", "test_phase22_fix_rework3_batch2.py", "test_phase22_fix_rework3_gate1.py"} <= set(family)
    for name in family:
        assert f"tests/{name}" in entry.CRITICAL_FILES or (name in entry.CRITICAL_EXEMPT and entry.CRITICAL_EXEMPT[name]), name
    assert entry.CRITICAL_FILES[0] == entry.ANTI_LEAKAGE and len(set(entry.CRITICAL_FILES)) == len(entry.CRITICAL_FILES)
    assert "tests/test_phase15b_mlp_5m.py" not in entry.CRITICAL_FILES  # 没装 torch 的环境里会整文件跳过：不是必测项
    (tmp_path / "tests").mkdir()
    for name in ("test_anti_leakage.py", "test_phase22_fix_future.py", "test_phase4_cta.py", "test_phase22_fix.py"):
        (tmp_path / "tests" / name).write_text("def test_x():\n    assert True\n", encoding="utf-8")
    assert entry.critical_files(tmp_path) == ("tests/test_anti_leakage.py", "tests/test_phase22_fix.py", "tests/test_phase22_fix_future.py")


def test_every_historical_marking_decorator_in_landed_paths_is_registered_and_marks_historical(tmp_path: Path) -> None:
    """静态清点只认 ``NEEDS_DECORATORS`` 里的装饰器名：``tests/landed_paths.py`` 里每一个以 ``needs_`` 开头的装饰器都必须在名单里（反之名单里
    也不能有不存在的名字），而且真的给用例打上 historical 标记——否则它标记的用例会被当成「非 historical 却不在应收里」，或者悄悄混进 Gate 1 档。"""
    tree = ast.parse((entry._ROOT / "tests" / "landed_paths.py").read_text(encoding="utf-8"))
    names = sorted(node.name for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("needs_"))
    assert names and set(names) == set(entry.NEEDS_DECORATORS) and set(entry.MARK_NAMES) == {"historical", *names}

    def dummy() -> None:
        pass

    for index, name in enumerate(names):
        factory, takes_argument = getattr(landed_paths, name), bool(inspect.signature(getattr(landed_paths, name)).parameters)
        marked = (factory("x") if takes_argument else factory())(dummy)
        assert "historical" in [mark.name for mark in marked.pytestmark], name
        source = f"from landed_paths import {name}\n\n\n@{name}('x')\n" if takes_argument else f"from landed_paths import {name}\n\n\n@{name}()\n"
        (tmp_path / "tests").mkdir(exist_ok=True)
        (tmp_path / "tests" / f"test_scope_{index}.py").write_text(source + "def test_archived():\n    assert True\n", encoding="utf-8")
        assert entry.static_scope(tmp_path)[f"tests/test_scope_{index}.py"] == ({"test_archived"}, {"test_archived"}), name


def test_desensitisation_removes_machine_paths_and_the_xml_still_parses(tmp_path: Path) -> None:
    """留档的 JUnit XML 里不留账号名与机器目录（检出目录 / 用户目录 / 系统临时目录换成记号），换出来的记号不含 XML 的特殊字符，仍能解析。"""
    root = tmp_path / "trading_wt_x"
    nodeid = "tests/test_a.py::test_x[file%None]"
    xml = (
        '<testsuites><testsuite><testcase classname="tests.test_a" name="test_x[file%None]">'
        f'<skipped type="pytest.skip" message="本地明细 {root.as_posix()}/outputs/x 不在；{Path.home().as_posix()}/AppData/Local/Temp/pytest-of-user/y 不在" />'
        "</testcase></testsuite></testsuites>"
    )
    text = entry.desensitise(xml, root)
    assert root.name not in text and Path.home().name not in text and "[repo]" in text and "[home]" in text
    assert entry.junit_outcomes(None, text, known=[nodeid]) == {nodeid: "skipped"}


@pytest.mark.slow
def test_a_real_record_embeds_a_desensitised_junit_and_leaves_the_same_copy_beside_it(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """真跑一次记录器（隔离的临时 Git 仓库，唯一的反泄漏用例标成跳过）：记录里内嵌脱敏后的 JUnit XML，逐项结果与它重算的逐个相同，登记的
    SHA-256 相符，不含仓库路径 / 用户目录 / 账号名；记录旁边留一份逐字节相同的 ``*.junit.xml``。把它改掉一个字节，消费端拒绝。"""
    _commit(repo, "test_anti_leakage.py", ANTI_SKIP)
    record, _ = _record_counting(repo, "junit")
    tested = record["pytest"]
    junit = tested["junit_xml"]
    assert junit and tested["junit_sha256"] == hashlib.sha256(junit.encode("utf-8")).hexdigest()
    assert str(repo).replace("\\", "/") not in junit.replace("\\", "/") and Path.home().name not in junit
    assert tested["outcomes"] == entry.junit_outcomes(None, junit, known=[*tested["expected_ids"], *tested["extra"]])
    assert tested["outcomes"][ANTI_SKIPPED] == "skipped" and tested["skipped_reasons"] == {ANTI_SKIPPED: "optional material missing"}
    assert "2 passed, 1 skipped" in tested["summary_line"]  # pytest 的汇总行原文照记
    assert entry.parse_pytest_summary(tested["summary_line"])["skipped"] == 1
    sidecar = repo.parent / "junit.junit.xml"
    assert sidecar.read_text(encoding="utf-8") == junit
    sidecar.write_text(junit.replace(' type="pytest.skip"', ' type="pytest.xfail"'), encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit) as stopped:
        entry.load_test_record(repo, repo.parent / "junit.json", ruff_baseline=frozenset())
    assert stopped.value.code == 2 and "留档的 JUnit XML" in capsys.readouterr().err
