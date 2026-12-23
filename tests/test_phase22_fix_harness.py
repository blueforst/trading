"""Phase 22-FIX · P2-3 并行测试的显卡分组与用例结束后的显存回收（docs/PHASE22FIX_TASK_SPEC.md）的回归测试。

只用带显存统计的假 ``torch.cuda`` 与内存里的用例对象，不初始化显卡。
"""
from __future__ import annotations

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


def test_every_registered_gpu_file_exists_and_only_they_join_the_group() -> None:
    assert sorted(name for name in conftest.GPU_TEST_FILES if not (REPO_ROOT / "tests" / name).exists()) == []

    class _Item:
        def __init__(self, path: Path) -> None:
            self.path, self.marks = path, []

        def add_marker(self, mark: Any) -> None:
            self.marks.append(mark)

    class _Worker:  # worker 进程：xdist 把 numprocesses 置成 None，只认它注入的 workerinput
        workerinput: dict[str, Any] = {}

        def getoption(self, name: str, default: Any = None) -> Any:
            return None

    items = [_Item(REPO_ROOT / "tests" / name) for name in sorted(conftest.GPU_TEST_FILES | {"test_phase22_fix.py"})]
    conftest.pytest_collection_modifyitems(_Worker(), items)
    grouped = [item.path.name for item in items if any(mark.name == "xdist_group" and mark.args == (conftest.GPU_GROUP,) for mark in item.marks)]
    assert grouped == sorted(conftest.GPU_TEST_FILES)
    assert conftest._parallel_run(_Worker()) is True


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
    request = SimpleNamespace(
        config=SimpleNamespace(), path=REPO_ROOT / "tests" / "test_plain.py", node=SimpleNamespace(nodeid="tests/test_plain.py::test_x")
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
