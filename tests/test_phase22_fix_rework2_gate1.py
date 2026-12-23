"""Phase 22-FIX 返工复验 · 阻断项 C：正式 Gate 的测试记录器——环境净化、单次可信收集与静态对账、必测项逐 ID 通过。

反例（GLM 复验任务书第二节 C；独立临时 Git 仓库 + 真实 pytest）：

* 环境带 ``PYTEST_ADDOPTS=-k "not test_bad"``：应收、实跑同时缩成 4 个，记录的生成与消费都接受；
* 唯一的反泄漏用例标成跳过：2 过 1 跳过，生成与消费都接受；
* conftest 在收集阶段悄悄反选（环境净化管不到的那一类）：应收与实跑同样一起缩水。


修后：给 pytest 子进程的环境去掉会改变选择范围的环境变量并记录生效配置；应收出自一次带标记的可信收集（收集探针
``scripts/gate1_collect.py``：反选之前的完整清单 + 全部收集钩子跑完之后剩下的清单），并与 pytest 自己的反选计数、仓库源码的静态清点对账
（不经过 pytest、不受环境影响）；反泄漏、资金、恢复、封存与记录器自身
（``CRITICAL_FILES``）的每个应收 ID 都必须实际通过，跳过 / xfail / 缺料都不行。原有的四类反例（显式选跑、非零退出、前后提交与工作树
变化、Ruff 基线）照旧在 ``tests/test_phase22_fix_gate1.py`` 里。
"""
from __future__ import annotations

import importlib.metadata
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import compare_phase22 as entry
from test_phase22_fix_gate1 import ANTI_FILE, HOOK, PASSING, _commit, _git

OFFICIAL = ["-m", "not historical", "-q", "-p", "no:cacheprovider"]
BUSINESS = "def test_bad():\n    assert 1 + 1 == 3\n\n\ndef test_good():\n    assert 1 + 1 == 2\n"
ANTI_SKIP = "import pytest\n\n\n@pytest.mark.skip(reason='optional material missing')\ndef test_no_future_leak():\n    assert True\n"
DESELECT = "\n\ndef pytest_collection_modifyitems(config, items):\n    items[:] = [item for item in items if 'test_bad' not in item.name]\n"
BROKEN = "import no_such_module_for_sure\n\n\ndef test_never_collected():\n    assert True\n"
HISTORICAL = "import pytest\n\npytestmark = pytest.mark.historical\n\n\ndef test_archived():\n    assert True\n"
ANTI_SKIPPED = "tests/test_anti_leakage.py::test_no_future_leak"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """隔离的临时 Git 仓库：两条普通用例 + 一条反泄漏用例 + 一个把退出码留痕的 conftest。"""
    _git(tmp_path, "init", "-q")
    (tmp_path / "tests").mkdir()
    (tmp_path / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8", newline="\n")
    _commit(tmp_path, "test_gate_temp.py", PASSING)
    _commit(tmp_path, "test_anti_leakage.py", ANTI_FILE)
    _commit(tmp_path, "conftest.py", HOOK)
    return tmp_path


def _record_counting(repo: Path, name: str) -> tuple[dict[str, Any], list[list[str]]]:
    """真实跑一次记录器，同时记下启动过的全部子进程命令。"""
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        calls.append(list(command))
        return subprocess.run(command, **kwargs)

    path = repo.parent / f"{name}.json"
    return entry.record_tests(repo, path, OFFICIAL, run=run, ruff_baseline=frozenset()), calls


@pytest.mark.slow
def test_c_an_environment_filter_shrinks_neither_the_expected_set_nor_the_ran_set(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """复验 C 的第二行：同一提交、同一官方命令，环境带 ``-k "not test_bad"``——应收与实跑都不得跟着缩水，那条失败的用例要如实跑出来。"""
    _commit(repo, "test_business.py", BUSINESS)
    monkeypatch.setenv("PYTEST_ADDOPTS", '-k "not test_bad"')
    record, _ = _record_counting(repo, "envfilter")
    assert record["environment"]["sanitised"] == {"PYTEST_ADDOPTS": '-k "not test_bad"'}  # 生效配置：去掉的原值写进记录
    assert record["pytest"]["n_expected"] == record["pytest"]["n_ran"] == 5
    assert record["pytest"]["failed"] == ["tests/test_business.py::test_bad"] and record["pytest"]["counts"]["passed"] == 4
    assert record["eligible"] is False and record["pytest"]["critical"]["not_passed"] == []
    with pytest.raises(SystemExit) as stopped:
        entry.load_test_record(repo, repo.parent / "envfilter.json", ruff_baseline=frozenset())
    assert stopped.value.code == 2 and "失败 / 错误" in capsys.readouterr().err


@pytest.mark.slow
def test_c_a_skipped_anti_leakage_test_cannot_carry_gate_1(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """复验 C 的第三行：唯一的反泄漏用例标成跳过——必测项必须逐 ID 实际通过，跳过要单列并带原因。"""
    _commit(repo, "test_anti_leakage.py", ANTI_SKIP)
    record, _ = _record_counting(repo, "skipanti")
    assert (record["pytest"]["counts"]["passed"], record["pytest"]["counts"]["skipped"]) == (2, 1) and record["pytest"]["exit_code"] == 0
    assert record["pytest"]["skipped"] == [ANTI_SKIPPED] and record["pytest"]["skipped_reasons"] == {ANTI_SKIPPED: "optional material missing"}
    assert record["pytest"]["critical"]["not_passed"] == [ANTI_SKIPPED] and record["eligible"] is False
    with pytest.raises(SystemExit) as stopped:
        entry.load_test_record(repo, repo.parent / "skipanti.json", ruff_baseline=frozenset())
    assert stopped.value.code == 2 and "必测项里有 1 个没有实际通过" in capsys.readouterr().err


@pytest.mark.slow
def test_c_a_conftest_that_deselects_at_collection_time_is_refused_by_the_trusted_collection(repo: Path) -> None:
    """环境净化管不到的一类：conftest 在收集阶段反选——实跑「全过」了，但可信收集记下了反选前的完整清单与全部收集钩子跑完之后剩下的清单，
    两者之差就是它删掉的那条。"""
    _commit(repo, "test_business.py", BUSINESS)
    (repo / "tests" / "conftest.py").write_text(HOOK + DESELECT, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "deselect")
    record, _ = _record_counting(repo, "deselect")
    assert record["pytest"]["n_ran"] == 4 and record["pytest"]["counts"]["passed"] == 4  # 实跑确实缩水了，而且是「全过」
    assert "收集阶段有 1 个应收 ID 被反选或删掉" in record["pytest"]["collection_error"] and "tests/test_business.py::test_bad" in record["pytest"]["collection_error"]
    assert record["pytest"]["n_expected"] == 0 and record["eligible"] is False


@pytest.mark.slow
def test_c_a_module_that_fails_to_import_is_a_collection_error_not_a_smaller_scope(repo: Path) -> None:
    _commit(repo, "test_broken.py", BROKEN)
    record, _ = _record_counting(repo, "broken")
    assert "收集异常" in record["pytest"]["collection_error"] and record["pytest"]["n_expected"] == 0 and record["eligible"] is False


@pytest.mark.slow
def test_c_the_trusted_collection_is_one_run_that_carries_the_markers(repo: Path) -> None:
    """应收清单、非历史子集与「整文件属于 historical 层」都出自同一次带标记的收集：只起一次 ``--collect-only``，并与 pytest 自己的反选计数一致。"""
    _commit(repo, "test_history_only.py", HISTORICAL)
    record, calls = _record_counting(repo, "markers")
    assert record["eligible"] and record["pytest"]["n_expected"] == record["pytest"]["n_ran"] == 3
    assert record["pytest"]["coverage"] == {"anti_leakage": 1, "historical_only_files": ["test_history_only.py"], "files_without_tests": []}
    assert record["pytest"]["scope"] == {"ok": True, "files": 3, "test_functions": 4, "historical_marked": 1}
    collects = [command for command in calls if "--collect-only" in command]
    assert len(collects) == 1 and entry.COLLECT_PLUGIN in collects[0] and collects[0][-2:] == ["-m", entry.GATE_MARKER]


def test_c_the_effective_configuration_is_recorded_from_the_environment_and_the_installed_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """生效配置：去掉的环境变量、仓库自读的 ``PYTEST_*``、决定子进程输出编码的那几个变量、已安装的 pytest 插件入口点、ini 的 ``addopts``。"""
    for name in entry.SELECTION_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTEST_PLUGINS", "somewhere.plugin")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p no:cacheprovider")
    monkeypatch.setenv("PYTEST_MAX_WORKERS", "5")
    monkeypatch.setenv("PYTHONUTF8", "1")
    env, facts = entry.child_environment(tmp_path)
    assert facts["sanitised"] == {"PYTEST_PLUGINS": "somewhere.plugin", "PYTEST_ADDOPTS": "-p no:cacheprovider"}
    assert not set(entry.SELECTION_ENV) & set(env) and env["PYTHONPATH"].split(os.pathsep)[0] == str(entry._ROOT)
    assert facts["repo_env"] == {"PYTEST_MAX_WORKERS": "5"}
    assert facts["locale_env"] == {name: os.environ[name] for name in entry.LOCALE_ENV if name in os.environ} and facts["locale_env"]["PYTHONUTF8"] == "1"
    # 已安装的 pytest 插件入口点：独立地从各个发行版的元数据里再数一遍，与记录逐个相同（不写死某一个插件——2026-12-24 在没有 torch 的 Linux 环境里
    # anyio 不存在，写死 `anyio` 的断言在那里失败）；pytest-xdist 是开发依赖，哪种环境都装着。
    installed = {point.name for distribution in importlib.metadata.distributions() for point in distribution.entry_points if point.group == "pytest11"}
    assert facts["plugins"] is not None and set(facts["plugins"]) == installed and {"xdist", "xdist.looponfail"} <= installed and facts["addopts"] is None
    assert entry.child_environment(entry._ROOT)[1]["addopts"] == "-ra -p no:asyncio"


def test_c_static_scope_counts_test_functions_and_historical_marks_from_the_source(tmp_path: Path) -> None:
    """静态清点（AST，不导入、不运行）：模块级与 ``Test*`` 类里的 ``test_*`` 函数、其中带 ``historical`` 标记的（装饰器，或模块级 / 类里的 pytestmark）；
    应收清单必须与它对得上。整文件没被采到的文件（``collect_ignore`` 之类）静态清点看不见，由覆盖检查认出来。"""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_mixed.py").write_text(
        "import pytest\nfrom landed_paths import needs_rule_sources\n\n\ndef test_plain():\n    assert True\n\n\n"
        "@needs_rule_sources('x')\ndef test_archived():\n    assert True\n\n\nclass TestGroup:\n    @pytest.mark.historical\n    def test_inside(self):\n        assert True\n\n"
        "    def test_inside_too(self):\n        assert True\n\n\n"
        "    @pytest.mark.parametrize('args', [OFFICIAL, ['-m', 'not historical', '-q']])\n    def test_words_only(self, args):\n        assert True\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_old.py").write_text("import pytest\n\npytestmark = pytest.mark.historical\n\n\ndef test_a():\n    assert True\n\n\ndef test_b():\n    assert True\n", encoding="utf-8")
    (tmp_path / "tests" / "test_class_mark.py").write_text(
        "import pytest\n\n\nclass TestArchived:\n    pytestmark = pytest.mark.historical\n\n    def test_x(self):\n        assert True\n\n\ndef test_live():\n    assert True\n",
        encoding="utf-8",
    )
    assert entry.static_scope(tmp_path) == {
        "tests/test_class_mark.py": ({"test_live", "test_x"}, {"test_x"}),  # 类里的 pytestmark 只管这一层
        # test_words_only 的参数化表里有字符串 "not historical"：字面量不是标记
        "tests/test_mixed.py": ({"test_plain", "test_archived", "test_inside", "test_inside_too", "test_words_only"}, {"test_archived", "test_inside"}),
        "tests/test_old.py": ({"test_a", "test_b"}, {"test_a", "test_b"}),
    }
    expected = [
        "tests/test_mixed.py::TestGroup::test_inside_too", "tests/test_mixed.py::TestGroup::test_words_only[args0]", "tests/test_mixed.py::TestGroup::test_words_only[args1]",
        "tests/test_mixed.py::test_plain[1]", "tests/test_mixed.py::test_plain[2]", "tests/test_class_mark.py::test_live",
    ]
    everything = [*expected, "tests/test_mixed.py::TestGroup::test_inside", "tests/test_mixed.py::test_archived", "tests/test_old.py::test_a", "tests/test_old.py::test_b",
                  "tests/test_class_mark.py::TestArchived::test_x"]
    assert entry.scope_problems(tmp_path, expected, everything) == []
    without = lambda name: [nodeid for nodeid in expected if name not in nodeid]  # noqa: E731 - 把某个测试函数的应收 ID 全部筛掉
    assert entry.scope_problems(tmp_path, without("test_words_only"), everything) == ["tests/test_mixed.py：源码里有 3 个非 historical 测试函数，应收只有 2 个 ID（缺 test_words_only）"]
    assert entry.scope_problems(tmp_path, without("test_inside_too"), everything) == ["tests/test_mixed.py：源码里有 3 个非 historical 测试函数，应收只有 2 个 ID（缺 test_inside_too）"]
    assert entry.scope_problems(tmp_path, without("test_plain"), everything) == ["tests/test_mixed.py：源码里有 3 个非 historical 测试函数，应收只有 2 个 ID（缺 test_plain）"]
    assert entry.scope_problems(tmp_path, without("test_live"), everything) == ["tests/test_class_mark.py：源码里有 1 个非 historical 测试函数，应收只有 0 个 ID（缺 test_live）"]
    assert entry.scope_problems(tmp_path, [*expected, "tests/test_mixed.py::test_ghost"], everything) == ["应收 ID 对不上源码：tests/test_mixed.py::test_ghost"]
    assert entry.scope_problems(tmp_path, [*expected, "tests/test_mixed.py::test_archived"], everything) == ["带 historical 标记的测试函数出现在应收里：tests/test_mixed.py::test_archived"]
    assert entry.scope_problems(tmp_path, [*expected, "tests/test_old.py::test_a"], everything) == ["带 historical 标记的测试函数出现在应收里：tests/test_old.py::test_a"]
    assert entry.scope_problems(tmp_path, [*expected, "tests/test_class_mark.py::TestArchived::test_x"], everything) == [
        "带 historical 标记的测试函数出现在应收里：tests/test_class_mark.py::test_x"
    ]
    ignored = [nodeid for nodeid in everything if not nodeid.startswith("tests/test_class_mark.py::")]  # 整文件被 collect_ignore：一条都没采到
    assert entry.scope_problems(tmp_path, expected[:-1], ignored) == []  # 静态清点看不见它……
    assert entry._coverage(tmp_path, expected[:-1], ignored) == {"anti_leakage": 0, "historical_only_files": ["test_old.py"], "files_without_tests": ["test_class_mark.py"]}  # ……覆盖检查看得见
    assert entry.static_scope(tmp_path)["tests/test_mixed.py"][0] - {"test_plain", "test_archived", "test_inside", "test_inside_too", "test_words_only"} == set()


def test_c_the_critical_files_exist_and_start_with_the_anti_leakage_suite() -> None:
    scope = entry.static_scope(entry._ROOT)  # 全仓静态清点只做一次（约 2 ~ 3 秒）：不在循环里对每个必测文件重做一遍
    for name in entry.CRITICAL_FILES:
        assert (entry._ROOT / name).is_file() and scope[name][0], name
    assert entry.CRITICAL_FILES[0] == entry.ANTI_LEAKAGE and len(set(entry.CRITICAL_FILES)) == len(entry.CRITICAL_FILES)
    assert "tests/test_phase15b_mlp_5m.py" not in entry.CRITICAL_FILES  # 没装 torch 的环境里会整文件跳过：不是必测项
