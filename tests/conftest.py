"""pytest 公共夹具。仓库根目录已通过 pyproject 的 ``pythonpath`` 加入 ``sys.path``。"""
from __future__ import annotations

import importlib.util
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from src.data.synthetic import make_synthetic_panel

# --------------------------------------------------------------------------------------
# 并行运行里的显卡（阶段二十二-FIX P2-3，docs/PHASE22FIX_TASK_SPEC.md）
#
# AGENTS.md 的安排：PyTorch 的训练与冒烟跑在 RTX 3060 6G 上，训练期间不要在这张卡上并发别的任务。pytest-xdist 的每个 worker 是独立
# 进程，各有各的 CUDA 上下文，而 torch 的缓存分配器只向显卡申请、几乎不归还：2026-12-22 实测 6 个 worker 同时在显卡上训练把卡占满
# （5,912 / 6,144 MiB）。2026-12-23 逐用例记录（``PYTEST_GPU_MEM_LOG``）查清了三层原因，并行运行时相应做三件事——
# 1. 会初始化 CUDA 的测试文件（``GPU_TEST_FILES``）全部归入同一个 xdist 分组 ``gpu``：并行必须用 ``--dist loadgroup``，同一组的用例
#    只由一个 worker 执行，整次运行只有一个 CUDA 上下文（其他 worker 分摊纯规则 / 对比 / 只读用例）。分组名是 worker 进程自己在收集
#    结束时从用例的 ``xdist_group`` 标记算出来的，而 worker 里的 ``numprocesses`` 被 xdist 置成 None——给用例打标记的条件必须同时认
#    主进程的 ``-n`` 与 worker 的 ``workerinput``，否则 worker 报上去的分组名全是空、``loadgroup`` 退化成逐条平均分配。
# 2. gpu 分组的用例在 worker 里整条持有一把跨进程的独占锁（夹具开头拿、收尾最后放）：同一台机器上另一次并行的运行、分组之外
#    第一次初始化 CUDA 的进程，同一时刻也只有一个在显卡上训练。分组之外的用例初始化了 CUDA 时收尾报错并点名文件
#    （``GPU_TEST_FILES`` 漏登记）。
# 3. 用过大块显存的用例（峰值已分配 ≥ ``GPU_HEAVY_BYTES``）结束后先做垃圾回收、再把分配器留下的空闲保留段还给显卡：一条阶段十
#    冒烟用例峰值已分配 750 MB、保留 2,168 MB，此前 worker 会带着这 2.3 GB 跑完整个会话。峰值一直在空闲水位（CUDA 上下文本身
#    约 65 MB）的用例不回收——2026-12-23 实测 593 个用过显卡的用例里 583 个属于这一类，逐用例 ``gc.collect()`` 只是白付时间。
# 用例用的设备与串行运行完全相同（不屏蔽显卡：把 torch 用例赶到 CPU 既慢，又让在 CUDA 上生成的黄金摘要失效）。串行运行不装锁。
# 诊断开关 ``PYTEST_GPU_MEM_LOG``（见 :func:`_gpu_memory_note`）每个用过显卡的用例要多花约 2 秒，只用于查显存；计时与登记
# 测试记录时不要打开（2026-12-23 实测：打开时 Gate 1 档多出约 20 分钟）。
# --------------------------------------------------------------------------------------
GPU_TEST_FILES: frozenset[str] = frozenset({  # 文件名：这些文件里的用例会训练 torch 模型或把张量送上显卡
    "test_phase4_meta_ai.py", "test_phase9_indep_ai.py", "test_phase10_ai_r15.py", "test_phase11_dual_audit.py",
    "test_phase12a_quad_and_tcn.py", "test_phase13a_ai_upgrade.py", "test_phase13a2_precision_upgrade.py", "test_phase14_g2.py",
    "test_phase15b_mlp_5m.py", "test_phase16_cost_aware.py", "test_phase16_cost_training.py", "test_phase17_eng_fix.py",
    "test_phase18_exposure_audit.py", "test_phase18_order_review.py", "test_phase18_train_schedule.py", "test_phase19_p0.py",
    "test_phase19_p1b.py", "test_phase20_c2_turnover.py", "test_phase21_grad_balance.py", "test_phase22_training.py",
    "test_phase22_fix_boundary.py",
})
GPU_GROUP = "gpu"
GPU_LOCK_NAME = "crypto_xs_quant_gpu.lock"  # 系统临时目录：所有 worker、worktree 与并行的另一次运行共用同一把锁
GPU_RELEASE_BYTES = 32 * 2**20  # 用例结束后空闲的保留段超过这个数才回收
GPU_HEAVY_BYTES = 256 * 2**20  # 用例的峰值已分配到这个数才算用过显卡的大块内存：只有这类用例结束后才做完整的垃圾回收
_TURN: dict[str, Any] = {"handle": None}
_CURRENT: dict[str, Any] = {"file": None, "stray": False}  # 正在跑的用例所在文件；它是否在 gpu 分组之外初始化了 CUDA

# 不要给 CUDA 缓存分配器设取整档位（PYTORCH_CUDA_ALLOC_CONF=roundup_power2_divisions=…）：它确实能减少碎片，但 2026-12-23 实测会改变
# CUDA 上 TCN 冒烟的数值（阶段十 M_N2 的黄金摘要随档位变化），碰不得。减少 worker 常驻显存只靠用例结束后归还空闲的保留段
# （:func:`_release_cached_gpu_memory`）。另：这个环境变量里出现非法项时 torch 不报配置错误，而是 c10_cuda.dll 初始化失败
# （OSError WinError 1114），很容易误判成环境问题。


GPU_LOCK_POLL_SEC = 0.25
GPU_LOCK_TIMEOUT_SEC = 3600.0  # 等锁的上限（环境变量 PYTEST_GPU_LOCK_TIMEOUT_SEC 可改）：到点报错并点名持锁的进程，不在那里无声无息地等


def _gpu_lock_path() -> Path:
    return Path(tempfile.gettempdir()) / GPU_LOCK_NAME


def _lock_byte(handle: Any) -> None:
    """非阻塞地独占锁一个字节（锁的是文件偏移 0 的那一个字节）：Windows 用 ``msvcrt.locking``，其余平台用 ``fcntl.flock``。
    只在真的要拿锁时才导入平台模块——没持锁的收尾路径（串行运行、不碰显卡的用例、没有 msvcrt 的 Linux）不经过这里。"""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_byte(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _gpu_lock_note_path() -> Path:
    """持锁进程的记录文件（锁文件旁边）：Windows 的字节锁是强制锁，锁着的时候连读锁文件都会被拒，记录不能写在锁文件里。"""
    path = _gpu_lock_path()
    return path.with_name(path.name + ".holder")


def _lock_holder() -> str:
    """持锁进程留在记录文件里的那行字：等锁超时时点名用。"""
    try:
        return _gpu_lock_note_path().read_text(encoding="utf-8").strip() or "（持锁进程没有留字）"
    except OSError:
        return "（没有持锁进程的记录）"


def _acquire_gpu() -> None:
    """阻塞式独占锁：别的进程正在用显卡时在这里轮询等待；拿到之后把自己的进程号与时刻写在锁文件里（偏移 1 起）。
    超过 ``GPU_LOCK_TIMEOUT_SEC`` 仍在等即抛 :class:`TimeoutError`，带上锁文件路径与持锁进程，便于定位。"""
    handle = _gpu_lock_path().open("a+b")
    try:
        waited, limit = 0.0, float(os.environ.get("PYTEST_GPU_LOCK_TIMEOUT_SEC", GPU_LOCK_TIMEOUT_SEC))
        while True:
            try:
                _lock_byte(handle)
                break
            except OSError:
                if waited >= limit:
                    raise TimeoutError(
                        f"等显卡锁超过 {limit:.0f} 秒：{_gpu_lock_path().as_posix()} 由另一个进程持着（{_lock_holder()}）"
                    ) from None
                time.sleep(GPU_LOCK_POLL_SEC)
                waited += GPU_LOCK_POLL_SEC
        _gpu_lock_note_path().write_text(f"pid {os.getpid()} 自 {time.strftime('%Y-%m-%d %H:%M:%S')} 起持锁", encoding="utf-8")
    except BaseException:
        handle.close()
        raise
    _TURN["handle"] = handle


def _release_gpu() -> None:
    handle = _TURN["handle"]
    if handle is None:
        return  # 没持锁（串行运行、不碰显卡的用例）：什么都不导入、什么都不做
    _TURN["handle"] = None
    try:
        _unlock_byte(handle)
    finally:
        handle.close()
        try:
            _gpu_lock_note_path().unlink(missing_ok=True)
        except OSError:
            pass


def _install_gpu_turn() -> None:
    """给 ``torch.cuda._lazy_init`` 套上钩子：CUDA 在本进程的**第一次**初始化之前先排队拿锁（收集期、分组之外的用例 …），并记下
    这次初始化是不是发生在 gpu 分组之外。

    钩子只在尚未初始化时拿锁。``torch.cuda`` 的统计 API（``memory_stats`` / ``memory_reserved`` …）每次都会再调一次 ``_lazy_init``，
    要是每次调用都拿锁，用例收尾里「先放锁、再统计」的顺序就会把锁悄悄拿回去、再也不放（2026-12-23 实测 GPU worker 因此几乎
    全程持锁，别的 worker 一直等）。按用例的持锁在夹具 :func:`_gpu_turn` 里做。"""
    import torch

    original = torch.cuda._lazy_init

    def lazy_init(*args: Any, **kwargs: Any) -> Any:
        if not torch.cuda.is_initialized() and _TURN["handle"] is None:
            _acquire_gpu()
        before = torch.cuda.is_initialized()
        result = original(*args, **kwargs)
        if not before and _CURRENT["file"] is not None and _CURRENT["file"] not in GPU_TEST_FILES:
            _CURRENT["stray"] = True  # 用例结束时的夹具收尾据此报错
        return result

    torch.cuda._lazy_init = lazy_init


class _TorchLockInstaller:
    """torch 第一次被导入后再装钩子：只跑纯规则用例的运行 / worker 不白付 torch 的导入时间。"""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if name != "torch":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("torch")
        if spec is not None and spec.loader is not None:
            original_exec = spec.loader.exec_module

            def exec_module(module: Any) -> None:
                original_exec(module)
                _install_gpu_turn()

            spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def pytest_configure(config: pytest.Config) -> None:
    workers = int(config.getoption("numprocesses", default=0) or 0)
    # worker 缺省不超过 3 个：GPU 用例归在同一个分组、只由一个 worker 串行执行，这条链是整次运行的关键路径，其余用例分给另外两个
    # worker 已经盖得住（实测耗时见 docs/PHASE22FIX_TASK_SPEC.md 的验收报告 reports/engineering/phase22_fix_verification.md）
    limit = int(os.environ.get("PYTEST_MAX_WORKERS", "3"))
    if workers > limit:
        raise pytest.UsageError(
            f"并行 worker 缺省不超过 {limit} 个（收到 -n {workers}）：GPU 用例由一个 worker 串行执行，更多的 worker 不会更快、只会多占内存；"
            "确实需要时用环境变量 PYTEST_MAX_WORKERS 放宽"
        )
    if workers > 1 and config.getoption("dist", default="no") != "loadgroup":
        raise pytest.UsageError(
            f"并行运行（-n {workers}）必须用 --dist loadgroup：会初始化 CUDA 的测试文件归在同一个分组里、只由一个 worker 执行，"
            "整次运行只有一个 CUDA 上下文；--dist worksteal 会让多个 worker 各建一份 CUDA 上下文"
        )
    if "PYTEST_XDIST_WORKER" in os.environ:
        sys.meta_path.insert(0, _TorchLockInstaller())


def _parallel_run(config: pytest.Config) -> bool:
    """是否并行运行：主进程看 ``-n`` 的数量；worker 进程里 xdist 把 ``numprocesses`` 置成 None，改看它注入的 ``workerinput``。"""
    return int(config.getoption("numprocesses", default=0) or 0) > 1 or hasattr(config, "workerinput")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # 分组名由 worker 在收集结束时从各用例的标记算出（xdist remote.py 的 pytest_collection_finish），所以标记必须在每个进程里都打上。
    if _parallel_run(config):
        grouped = [item for item in items if os.path.basename(str(item.path)) in GPU_TEST_FILES]
        for item in grouped:
            item.add_marker(pytest.mark.xdist_group(GPU_GROUP))
        if not hasattr(config, "workerinput"):
            print(f"\n[gpu] {len(grouped)} 个用例归入分组 {GPU_GROUP!r}（一个 worker、一个 CUDA 上下文）", file=sys.stderr, flush=True)


def _release_cached_gpu_memory() -> None:
    """用例结束：真的用过大块显存的用例（峰值已分配 ≥ ``GPU_HEAVY_BYTES``）才先收掉循环引用里的死张量、再把分配器留着的空闲保留段
    还给显卡（``torch.cuda.empty_cache``）；或者当场就有 ≥ ``GPU_RELEASE_BYTES`` 的空闲保留段。其余用例直接返回，不付 ``gc.collect()``。"""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() < GPU_RELEASE_BYTES and torch.cuda.max_memory_allocated() < GPU_HEAVY_BYTES:
        return
    gc.collect()
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() >= GPU_RELEASE_BYTES:
        torch.cuda.empty_cache()


def _gpu_memory_note(nodeid: str) -> None:
    """诊断（环境变量 ``PYTEST_GPU_MEM_LOG`` 指向一个 jsonl 时才记）：用过显卡的用例结束时，本进程 torch 的已分配 / 已保留与
    峰值，连同操作系统看到的本进程独占显存各记一行——用来找出把 worker 的显存攒高的用例。

    每一行要起一个 PowerShell 取性能计数器，实测约 2 秒：只用来查显存，计时或登记测试记录（``--record-tests``）时不要打开。"""
    path = os.environ.get("PYTEST_GPU_MEM_LOG")
    torch = sys.modules.get("torch")
    if not path or torch is None or not torch.cuda.is_initialized():
        return
    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    record = {
        "nodeid": nodeid, "pid": os.getpid(),
        "alloc_mb": round(allocated / 2**20, 1), "reserved_mb": round(reserved / 2**20, 1),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1), "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    try:
        out = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples"
                f" | Where-Object {{ $_.InstanceName -like 'pid_{os.getpid()}_*' }} | Measure-Object -Property CookedValue -Sum"
                " | ForEach-Object { [math]::Round($_.Sum / 1MB) }",
            ],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        record["os_mb"] = round(float(out)) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        record["os_mb"] = None
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@pytest.fixture(autouse=True)
def _gpu_turn(request: pytest.FixtureRequest):
    """并行运行的 worker 里：gpu 分组的用例整条持锁（训练期间别的进程不进显卡），其余用例不拿锁；收尾先回收空闲保留段、记显存，
    **最后**才放锁。"""
    _CURRENT.update(file=os.path.basename(str(request.path)), stray=False)
    if hasattr(request.config, "workerinput") and _CURRENT["file"] in GPU_TEST_FILES:
        _acquire_gpu()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    yield
    try:
        if torch is not None and torch.cuda.is_initialized():
            _release_cached_gpu_memory()  # 分配器只留不还：用例之间把空闲的保留段还给显卡
            _gpu_memory_note(request.node.nodeid)
    finally:
        _release_gpu()  # 最后放锁：下一个要用显卡的用例（任何进程）重新排队
    if _CURRENT["stray"]:
        _CURRENT["stray"] = False
        pytest.fail(f"用例在 gpu 分组之外初始化了 CUDA：把 {_CURRENT['file']!r} 加进 tests/conftest.py 的 GPU_TEST_FILES", pytrace=False)


# --------------------------------------------------------------------------------------
# 合成入库树里的纯规则参照（阶段二十二-FIX 返工 05）
#
# compare_p9.rule_source_verdict 只认登记在册的可信开发期专用来源：三件文件（配置快照 / 入库汇总 / 本地逐日净值）的大小与 SHA-256 与登记
# 逐一相同，才打开内容。pytest 临时目录下由测试自己拼出来的参照在这里登记：session 级 autouse 夹具把查登记册的那一步换成「合成树首次被核验时
# 记下当时的身份」——之后文件被改过照样拒绝。真实检出不走这条路；要验严格路径的用例用 strict_rule_sources 换回只查登记册的实现。
# 夹具是 session 级的：模块级夹具（比如 test_phase22_compare 的 landed_p22）在任何一个用例的函数级夹具之前就会装配，那时也要认合成树。
# --------------------------------------------------------------------------------------
_RULE_SOURCES = "src.indep_ai.compare_p9"


@pytest.fixture(scope="session", autouse=True)
def _fixture_rule_sources(request: pytest.FixtureRequest) -> Iterator[None]:
    module = sys.modules.get(_RULE_SOURCES)  # 用例模块在收集期就导入了 compare_p9；没有导入的会话（比如只跑纯规则用例）什么都不用做
    if module is None:
        yield
        return
    base = Path(request.config._tmp_path_factory.getbasetemp()).resolve()  # type: ignore[attr-defined]
    cache: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    def lookup(root: Path, run_id: str) -> dict[str, dict[str, Any]] | None:
        resolved = Path(root).resolve()
        if not resolved.is_relative_to(base) or run_id in module.RULE_DEV_SOURCES:
            return module._strict_rule_source(resolved, run_id)
        return cache.setdefault((resolved.as_posix(), run_id), {name: module.file_identity(path) for name, path in module.rule_source_files(resolved, run_id).items()})

    patcher = pytest.MonkeyPatch()
    patcher.setattr(module, "_registered_source", lookup)
    registry: dict[str, dict[str, dict[str, Any]]] = {}
    patcher.setattr(module, "RULE_DEV_SOURCES", registry)
    request.addfinalizer(patcher.undo)
    yield


@pytest.fixture
def strict_rule_sources(monkeypatch: pytest.MonkeyPatch) -> Any:
    """换回只查登记册的严格实现（合成树不自动登记）；用例里用 ``c9.RULE_DEV_SOURCES[run_id] = …`` 登记可信来源，用例结束登记册清空。"""
    module = sys.modules[_RULE_SOURCES]
    monkeypatch.setattr(module, "_registered_source", module._strict_rule_source)
    yield module
    module.RULE_DEV_SOURCES.clear()


@pytest.fixture(scope="session")
def small_panel():
    """约 30 个合约 × 100 天的合成 1H 面板（会话级复用）。"""
    return make_synthetic_panel(n_symbols=30, n_hours=24 * 100, seed=1)
