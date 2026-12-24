"""Phase 22-FIX · P2-3 并行测试的显卡分组与用例结束后的显存回收（docs/PHASE22FIX_TASK_SPEC.md）的回归测试。

只用带显存统计的假 ``torch.cuda`` 与内存里的用例对象，不初始化显卡。
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import conftest  # tests/conftest.py：pytest 以 conftest 为模块名登记的插件
from src.config import REPO_ROOT


# --------------------------------------------------------------------------------------
# P2-3 · 并行测试：显卡分组的登记与用例结束后的显存回收
# --------------------------------------------------------------------------------------
MB = 2**20


class _FakeCuda:
    """只带显存统计的假 ``torch.cuda``：不初始化显卡。"""

    def __init__(self, reserved: float, allocated: float, peak: float) -> None:
        self.reserved, self.allocated, self.peak, self.calls = reserved, allocated, peak, []

    def is_initialized(self) -> bool:
        return True

    def memory_reserved(self) -> float:
        return self.reserved

    def memory_allocated(self) -> float:
        return self.allocated

    def max_memory_allocated(self) -> float:
        return self.peak

    def empty_cache(self) -> None:
        self.calls.append("empty_cache")
        self.reserved = self.allocated


@pytest.mark.parametrize(
    ("reserved", "allocated", "peak", "expected"),
    [
        (66 * MB, 65 * MB, 65 * MB, []),  # 峰值一直在空闲水位（CUDA 上下文本身约 65 MB）：不回收
        (96 * MB, 65 * MB, 65 * MB, []),  # 空闲保留段 31 MB 不到回收线、峰值也低：不回收
        (96 * MB, 64 * MB, 65 * MB, ["gc", "empty_cache"]),  # 当场就有 ≥ 32 MB 的空闲保留段
        (66 * MB, 65 * MB, 750 * MB, ["gc"]),  # 用过大块显存、收完垃圾没有空闲保留段
        (96 * MB, 65 * MB, 750 * MB, ["gc"]),  # 用过大块显存、收完垃圾空闲保留段不足 32 MB
        (2_168 * MB, 65 * MB, 750 * MB, ["gc", "empty_cache"]),  # 阶段十冒烟用例留下的 2.1 GB 空闲保留段
    ],
)
def test_cached_gpu_memory_is_released_only_after_a_test_that_used_a_large_block(
    monkeypatch: pytest.MonkeyPatch, reserved: float, allocated: float, peak: float, expected: list[str]
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(conftest.gc, "collect", lambda: calls.append("gc"))
    cuda = _FakeCuda(reserved, allocated, peak)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    conftest._release_cached_gpu_memory()
    assert calls + cuda.calls == expected


def test_without_a_cuda_context_nothing_is_collected(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(conftest.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setitem(sys.modules, "torch", None)  # torch 还没被导入的 worker
    conftest._release_cached_gpu_memory()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    conftest._release_cached_gpu_memory()
    assert calls == []


def test_registered_cuda_tests_exist_and_only_they_join_the_group() -> None:
    """登记粒度是测试函数：登记册里的（文件, 函数）必须真实存在、没有空登记（AST 清点登记的那几个文件，不收集测试集）；收集时只有这些用例
    打上 gpu 分组标记——同一文件里没登记的函数、没登记的文件里的用例都不进分组。"""
    defined: dict[str, set[str]] = {}
    for name in sorted(conftest.CUDA_TESTS):
        tree = ast.parse((REPO_ROOT / "tests" / name).read_text(encoding="utf-8"))
        defined[name] = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    unknown = {name: sorted(functions - defined[name]) for name, functions in conftest.CUDA_TESTS.items() if functions - defined[name]}
    assert unknown == {}, "登记册里有不存在的测试函数"
    assert all(conftest.CUDA_TESTS.values()) and conftest.GPU_TEST_FILES == frozenset(conftest.CUDA_TESTS)

    class _Item:
        def __init__(self, path: Path, name: str) -> None:
            self.path, self.name, self.originalname, self.marks = path, name, name.split("[")[0], []

        def add_marker(self, mark: Any) -> None:
            self.marks.append(mark)

    class _Worker:  # worker 进程：xdist 把 numprocesses 置成 None，只认它注入的 workerinput
        workerinput: dict[str, Any] = {}

        def getoption(self, name: str, default: Any = None) -> Any:
            return None

    gpu_file = REPO_ROOT / "tests" / "test_phase22_training.py"
    function = "test_degenerate_single_phase_training_is_bitwise_the_current_path"
    items = [
        _Item(gpu_file, function + "[a]"),  # 登记过的函数：参数化用例同进同出
        _Item(gpu_file, "test_a_pure_config_test_in_the_same_file"),  # 同一个文件里没登记的函数
        _Item(REPO_ROOT / "tests" / "test_phase22_fix.py", function),  # 没登记的文件里的同名函数
    ]
    conftest.pytest_collection_modifyitems(_Worker(), items)
    grouped = [item.name for item in items if any(mark.name == "xdist_group" and mark.args == (conftest.GPU_GROUP,) for mark in item.marks)]
    assert grouped == [function + "[a]"]
    assert conftest._parallel_run(_Worker()) is True


def test_a_test_outside_the_group_that_uses_the_gpu_fails_and_names_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """返工复验 · 测试精简：守卫逐用例比对分配器计数——分组之外的用例在已经初始化的上下文里成交过分配、或本进程第一次初始化了 CUDA，收尾报错
    并点名用例；两条用例之间（模块级夹具的准备）的显卡使用记在下一条头上；分组里的用例用过显卡不报错；报错之后状态复位，下一条干净的用例
    照常通过。显卡状态由替身按调用顺序给出，不初始化显卡。"""
    monkeypatch.setattr(conftest, "_LAST", {"alloc": 100, "init": True, "started": True})
    monkeypatch.setattr(conftest, "CUDA_TESTS", {"test_gpu_file.py": frozenset({"test_trains"})})
    states: list[dict[str, Any]] = []
    monkeypatch.setattr(conftest, "_cuda_state", lambda: states.pop(0))

    def run(file: str, function: str, *, state: dict[str, Any] | None = None, read_at_setup: bool = False) -> None:
        path = REPO_ROOT / "tests" / file
        request = SimpleNamespace(
            config=SimpleNamespace(), path=path, node=SimpleNamespace(nodeid=f"tests/{file}::{function}", path=path, name=function)
        )
        generator = conftest._gpu_turn.__wrapped__(request)
        if read_at_setup:  # 本进程第一条用例：准备时先读一次（区间从现在起算）
            states.append(state)
        next(generator)
        states.append(state or dict(conftest._LAST, started=False))  # 缺省：这条用例的区间里显卡没动
        next(generator, None)

    with pytest.raises(pytest.fail.Exception, match="用了显卡：把 test_plain.py::test_reads_a_config 登记"):
        run("test_plain.py", "test_reads_a_config", state={"alloc": 105, "init": True, "started": True})  # 已初始化的上下文里成交了 5 次分配
    run("test_plain.py", "test_clean_after_a_failure")  # 报错之后状态复位
    run("test_gpu_file.py", "test_trains", state={"alloc": 130, "init": True, "started": True})  # 分组里的用例：成交 25 次分配，不报错
    run("test_plain.py", "test_after_the_group")
    conftest._LAST["init"] = False  # 本进程还没初始化过 CUDA
    with pytest.raises(pytest.fail.Exception, match="用了显卡：把 test_plain.py::test_initialises_cuda 登记"):
        run("test_plain.py", "test_initialises_cuda", state={"alloc": 130, "init": True, "started": True})
    monkeypatch.setattr(conftest, "_LAST", {"alloc": 0, "init": False, "started": False})
    run(  # 收集期的初始化不算在第一条用例头上：准备时读到 7 次分配，收尾还是 7 次
        "test_plain.py", "test_the_first_test_in_the_process", state={"alloc": 7, "init": True, "started": True}, read_at_setup=True
    )


def test_tests_sharing_a_heavy_module_fixture_join_one_group_and_the_registry_names_real_module_fixtures() -> None:
    """返工复验 · 测试精简：模块级夹具建一遍要好几秒的测试文件（``HEAVY_MODULES``）里，用到模块级夹具的用例归入同一个 xdist 分组（夹具只建一遍），
    没用到的不受影响；gpu 分组的用例也用到同一个模块级夹具时，其余用例跟着进 gpu 分组（否则夹具还是被建两遍）；每个用例只带一个分组标记。
    登记册里的文件必须真实存在且确有模块级夹具（AST 核对，不收集整个测试集）。"""

    class _Item:
        def __init__(self, path: Path, fixtures: dict[str, str], gpu: bool = False) -> None:
            gpu_function = "test_views_differ_only_through_the_minute_branch"  # test_phase15b_mlp_5m.py 里登记为用显卡的函数
            self.path, self.name, self.originalname, self.marks = path, "test_x", gpu_function if gpu else "test_x", []
            self.fixturenames = tuple(fixtures)
            self._fixtureinfo = SimpleNamespace(name2fixturedefs={name: [SimpleNamespace(scope=scope)] for name, scope in fixtures.items()})

        def add_marker(self, mark: Any) -> None:
            self.marks.append(mark)

    class _Worker:  # worker 进程：xdist 把 numprocesses 置成 None，只认它注入的 workerinput
        workerinput: dict[str, Any] = {}

        def getoption(self, name: str, default: Any = None) -> Any:
            return None

    def file(name: str) -> Path:
        return REPO_ROOT / "tests" / name

    items = [
        _Item(file("test_phase22_compare.py"), {"landed_p22": "module", "tmp_path": "function"}),  # 重的模块级夹具：归组
        _Item(file("test_phase22_compare.py"), {"tmp_path": "function"}),  # 同一个文件里没用到模块级夹具的用例：不归组
        _Item(file("test_plain.py"), {"landed_p22": "module", "tmp_path": "function"}),  # 没登记的文件：不归组
        _Item(file("test_phase15b_mlp_5m.py"), {"p15_world": "module"}, gpu=True),  # gpu 分组的用例也在用 p15_world
        _Item(file("test_phase15b_mlp_5m.py"), {"p15_world": "module", "tmp_path": "function"}),  # 跟着进 gpu 分组
        _Item(file("test_phase15b_mlp_5m.py"), {"dual_world": "module"}),  # gpu 分组的用例没用到 dual_world：留在文件的分组里
    ]
    conftest.pytest_collection_modifyitems(_Worker(), items)
    groups = [[mark.args for mark in item.marks if mark.name == "xdist_group"] for item in items]
    assert groups == [
        [(conftest.HEAVY_MODULES["test_phase22_compare.py"],)], [], [], [(conftest.GPU_GROUP,)], [(conftest.GPU_GROUP,)],
        [(conftest.HEAVY_MODULES["test_phase15b_mlp_5m.py"],)],
    ]
    with_module_fixtures: set[str] = set()
    for path in (REPO_ROOT / "tests").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and any(
                isinstance(decorator, ast.Call) and getattr(decorator.func, "attr", None) == "fixture"
                and any(keyword.arg == "scope" and getattr(keyword.value, "value", None) == "module" for keyword in decorator.keywords)
                for decorator in node.decorator_list
            ):
                with_module_fixtures.add(path.name)
    assert set(conftest.HEAVY_MODULES) <= with_module_fixtures, f"登记的文件里没有模块级夹具：{set(conftest.HEAVY_MODULES) - with_module_fixtures}"


# --------------------------------------------------------------------------------------
# 返工 10（GLM 复验清单）：没持锁的收尾不得依赖平台模块；锁在两种操作系统上都可用、可定位
# --------------------------------------------------------------------------------------
_CHILD_LOCK = (
    "import os, sys\n"
    "handle = open(sys.argv[1], 'a+b')\n"
    "if os.name == 'nt':\n"
    "    import msvcrt\n"
    "    handle.seek(0)\n"
    "    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)\n"
    "else:\n"
    "    import fcntl\n"
    "    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "print('locked')\n"
)


def _child_locks(path: Path) -> bool:
    done = subprocess.run([sys.executable, "-c", _CHILD_LOCK, str(path)], capture_output=True, text=True, timeout=60)
    return done.returncode == 0 and "locked" in done.stdout


def test_a_teardown_without_the_lock_needs_no_platform_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """复验清单 10 的原例：无 GPU、无并行、没有 msvcrt 的 Linux 上，第一个普通数据用例收尾就报 ImportError。"""
    monkeypatch.setitem(sys.modules, "msvcrt", None)  # import msvcrt 在这里是 ImportError
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setattr(conftest, "_TURN", {"handle": None})
    conftest._release_gpu()
    turn = conftest._gpu_turn.__wrapped__  # 不在 gpu 分组里的用例：整条夹具（含收尾）都不碰平台模块
    plain = REPO_ROOT / "tests" / "test_plain.py"
    monkeypatch.setattr(conftest, "_LAST", {**conftest._LAST})  # 嵌套跑一遍夹具不许改掉本进程真实的区间起点
    request = SimpleNamespace(
        config=SimpleNamespace(), path=plain, node=SimpleNamespace(nodeid="tests/test_plain.py::test_x", path=plain, name="test_x")
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    next(turn(request))
    next(turn(request), None)


def test_the_gpu_lock_is_exclusive_across_processes_and_names_its_holder_when_it_times_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(conftest, "_gpu_lock_path", lambda: lock)
    note = lock.with_name(lock.name + ".holder")
    monkeypatch.setattr(conftest, "_TURN", {"handle": None})
    monkeypatch.setattr(conftest, "GPU_LOCK_POLL_SEC", 0.05)
    conftest._acquire_gpu()
    first = conftest._TURN["handle"]
    try:
        assert first is not None and f"pid {os.getpid()}" in note.read_text(encoding="utf-8")  # 持锁进程在记录文件里留了字
        assert not _child_locks(lock)  # 另一个进程此刻拿不到
        monkeypatch.setenv("PYTEST_GPU_LOCK_TIMEOUT_SEC", "0.2")
        started = time.perf_counter()
        with pytest.raises(TimeoutError, match=f"pid {os.getpid()}") as caught:  # 同一进程的另一把句柄同样互斥；超时点名持锁进程
            conftest._acquire_gpu()
        assert time.perf_counter() - started >= 0.2 and lock.as_posix() in str(caught.value) and conftest._TURN["handle"] is first
    finally:
        conftest._release_gpu()
    assert conftest._TURN["handle"] is None and not note.exists() and _child_locks(lock)  # 放锁之后别的进程立刻拿得到
    conftest._release_gpu()  # 没持锁再放一次：无事发生
