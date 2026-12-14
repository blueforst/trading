"""断点续传的归档下载器：按清单下载 → 大小 / zip CRC / 解析校验 →（按策略）sha256 核对 → 原子落盘 → 状态入库。

* 断点续传以「状态为 ok 且文件仍在、大小一致」为准；崩溃在落盘与入库之间的文件，重跑时直接从磁盘重新校验，不再下载。
* ``--force`` 忽略状态全部重下。桶里有键但 GET 404 记 ``missing``；重试耗尽或内容不合规记 ``failed``，都不中断其余文件。
* Binance 会事后重写历史归档：状态库记下每个归档的内容身份（桶 ETag 的 MD5），重新列举清单后用 :func:`bucket_updated` 认出
  「桶里已经是另一个版本」的归档；默认只报告不重下（保持已落盘数据的可复现性），``--refresh-updated`` 才更新，``--verify`` 给老记录补身份。
* 同一数据源同时只有一个采集进程：用锁文件登记 PID，第二个进程直接拒绝启动（跨进程守住并发 ≤ 4 路）。
* 数据盘剩余空间低于 ``min_free_gb`` 或总容量的 ``min_free_frac`` 时自动暂停，每 60 s 复查一次，恢复后继续。
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import polars as pl

from .config import DataExtConfig
from .http import HttpError, HttpClient
from .parsers import ArchiveError, csv_member, parse_funding_csv, parse_kline_csv, parse_metrics_csv
from .state import StateStore
from .vision import DATASETS, SOURCE, ArchiveRef

Validator = Callable[[bytes, ArchiveRef], int]  # 返回归档里的行数；内容不合规时抛 ArchiveError
UTC = timezone.utc
GIB = 1024**3
STATUS_OK, STATUS_MISSING, STATUS_FAILED = "ok", "missing", "failed"


class DiskLow(RuntimeError):
    def __init__(self, free: int, total: int, need_bytes: int, path: Path) -> None:
        super().__init__(f"{path} 剩余 {free / GIB:.1f} GiB / 共 {total / GIB:.1f} GiB，低于暂停线 {need_bytes / GIB:.1f} GiB")
        self.free, self.total, self.need_bytes = free, total, need_bytes


def check_disk(path: Path, *, min_free_gb: float, min_free_frac: float, usage: Any | None = None) -> tuple[int, int]:
    """剩余空间低于 ``min_free_gb`` 或总容量的 ``min_free_frac`` 时抛 :class:`DiskLow`。"""
    usage = usage or shutil.disk_usage(str(path))
    need = max(min_free_gb * GIB, min_free_frac * usage.total)
    if usage.free < need:
        raise DiskLow(usage.free, usage.total, need, path)
    return usage.free, usage.total


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT = 仍在运行
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class SourceLock:
    """同一数据源的进程互斥锁（锁文件里登记 PID；持锁进程已不在时视为陈旧锁并接管）。"""

    def __init__(self, lock_dir: Path, source: str) -> None:
        self.path, self.source, self._fd = lock_dir / f"{source}.lock", source, None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                self._fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self._fd, str(os.getpid()).encode())
                return
            except FileExistsError:
                try:
                    pid = int(self.path.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid and pid_alive(pid):  # 持锁进程还活着（即使是本进程再次申请）一律拒绝
                    raise RuntimeError(f"数据源 {self.source} 已有采集进程在运行（PID {pid}，锁文件 {self.path}）") from None
                self.path.unlink(missing_ok=True)  # 陈旧锁：持有进程已退出
        raise RuntimeError(f"无法取得数据源 {self.source} 的锁：{self.path}")

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
            self.path.unlink(missing_ok=True)

    def __enter__(self) -> "SourceLock":
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def sha256_hex(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def in_sample(key: str, frac: float) -> bool:
    """按对象键确定性抽样（重跑时核对同一批文件）。"""
    return int(hashlib.sha1(key.encode()).hexdigest()[:12], 16) / 16**12 < frac
def _validate_metrics(blob: bytes, ref: ArchiveRef) -> int:
    frame, stats = parse_metrics_csv(csv_member(blob))
    if stats.symbols and stats.symbols != (ref.symbol,):
        raise ArchiveError(f"归档内 symbol 列 {stats.symbols} 与目录名 {ref.symbol} 不一致")
    return frame.height


def _validate_klines(blob: bytes, ref: ArchiveRef) -> int:
    frame, _ = parse_kline_csv(csv_member(blob))
    if DATASETS[ref.dataset].freq == "monthly":  # 月度归档的 K 线必须属于该月（防错档）
        month = pl.from_epoch(frame["open_time_ms"], time_unit="ms")
        inside = ((month.dt.year() * 12 + month.dt.month() - 1) == int(ref.period[:4]) * 12 + int(ref.period[5:7]) - 1).sum()
        if int(inside) == 0:
            raise ArchiveError(f"整份归档的 K 线都不属于 {ref.period}")
    return frame.height


def validator_for(dataset: str) -> Validator:
    """下载时的内容校验：解析成功才算有效（zip CRC 在读取成员时校验），metrics 另核对 symbol 列。"""
    if dataset == "metrics_5m":
        return _validate_metrics
    if dataset == "um_funding_rate":
        return lambda blob, ref: parse_funding_csv(csv_member(blob))[0].height
    return _validate_klines


def dest_path(cfg: DataExtConfig, ref: ArchiveRef) -> Path:
    return cfg.raw_dir(ref.dataset) / ref.symbol / ref.file_name


def bucket_updated(refs: Iterable[ArchiveRef], known: dict[str, dict[str, Any]]) -> list[ArchiveRef]:
    """桶里已经是另一个版本、本地还是旧版本的归档：状态 ok、两边都记着内容身份（桶 ETag 的 MD5）且不相同。

    Binance 会事后重写历史归档（2026-12 实测：一批 metrics 日度归档在下载 40 分钟后被重写，取值与标签的对应关系都变了），
    文件大小不变时只看磁盘发现不了。身份未记录的（老状态库，可用 ``ingest.py --verify`` 补）不在这里判断。
    """
    return [
        ref for ref in refs
        if (record := known.get(ref.key)) and record["status"] == STATUS_OK and record.get("etag") and ref.etag_md5 and record["etag"] != ref.etag_md5
    ]


def verify_local_identity(
    cfg: DataExtConfig, dataset: str, refs: list[ArchiveRef], state: StateStore, *, log: Callable[[str], None] = print, workers: int = 4,
) -> dict[str, int]:
    """给状态库里还没记内容身份的归档补记：读本地文件算 MD5，与清单里的桶 ETag 比对。不联网、不改磁盘上的归档。

    返回 ``n_checked / n_same / n_updated / n_unreadable / n_no_etag``：``n_updated`` 是「桶里已经是另一个版本」的个数——
    本地那份的身份照样记下（之后 :func:`bucket_updated` 认得出它），要不要换成新版本由 ``--refresh-updated`` 决定。
    """
    known = state.ok_keys(dataset)

    def one(ref: ArchiveRef) -> tuple[ArchiveRef, str | None]:
        try:
            return ref, hashlib.md5(dest_path(cfg, ref).read_bytes()).hexdigest()  # noqa: S324 - 只用来比对桶里的 ETag，不是安全用途
        except OSError as e:
            log(f"[verify] 读不了 {ref.key}: {e}")
            return ref, None

    todo = [ref for ref in refs if (r := known.get(ref.key)) and r["status"] == STATUS_OK and not r.get("etag")]
    result = {"n_checked": 0, "n_same": 0, "n_updated": 0, "n_unreadable": 0, "n_no_etag": 0}
    pairs: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(4, workers))) as pool:
        for ref, digest in pool.map(one, [ref for ref in todo if ref.etag_md5]):
            result["n_checked"] += 1
            if digest is None:
                result["n_unreadable"] += 1
                continue
            pairs.append((ref.key, digest))
            result["n_same" if digest == ref.etag_md5 else "n_updated"] += 1
    result["n_no_etag"] = len(todo) - result["n_checked"]
    state.set_etag(dataset, pairs)
    log(f"[verify] {dataset}：{result['n_checked']:,} 个归档与桶里的 ETag 比对——相同 {result['n_same']:,}、桶里已重写 {result['n_updated']:,}、"
        f"读不了 {result['n_unreadable']}；桶里没有 MD5 形式 ETag 的 {result['n_no_etag']:,} 个记不了身份")
    return result


@dataclass(frozen=True)
class FileResult:
    key: str
    status: str
    size: int | None = None
    n_rows: int | None = None
    sha256: str | None = None
    checksum_verified: bool = False
    downloaded: bool = False  # 本次从网络下载（False = 从磁盘重新校验通过）
    error: str = ""
    fetched_at: str = ""
    etag: str | None = None  # 这份内容对应的桶 ETag（MD5 形式；_check 已核对一致）


@dataclass
class IngestSummary:
    dataset: str
    n_planned: int = 0
    n_ok: int = 0
    n_missing: int = 0
    n_failed: int = 0
    n_downloaded: int = 0
    n_checksum_verified: int = 0
    n_rows: int = 0
    n_bucket_updated: int = 0  # 桶里已经是另一个版本、本地还是旧版本的归档数（默认不重下）
    elapsed_sec: float = 0.0
    paused_sec: float = 0.0
    interrupted: bool = False
    started_at: str = ""
    finished_at: str = ""
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_failed == 0 and not self.interrupted

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ok"] = self.ok
        out["failures"] = out["failures"][:50]
        return out


def plan_tasks(refs: Iterable[ArchiveRef], known: dict[str, dict[str, Any]], dest_of: Callable[[ArchiveRef], Path], *, force: bool = False) -> list[ArchiveRef]:
    """需要处理的归档：状态不是 ok、或文件已不在 / 大小与记录不符的（``force`` 时全部）。保持输入顺序（即下载优先级）。"""
    out: list[ArchiveRef] = []
    for ref in refs:
        record = known.get(ref.key)
        if not force and record and record["status"] == STATUS_OK:
            try:
                if dest_of(ref).stat().st_size == (record.get("size") or -1):
                    continue
            except OSError:
                pass
        out.append(ref)
    return out


class ArchiveIngestor:
    """单数据源的断点续传下载器；一个实例顺序处理多个数据集，全程共用 :class:`HttpClient` 的并发闸门。"""

    def __init__(
        self, cfg: DataExtConfig, client: HttpClient, state: StateStore, *, force: bool = False, refresh_updated: bool = False,
        log: Callable[[str], None] = print,
        sleeper: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
        disk_usage: Callable[[str], Any] | None = None, pause_sec: float = 60.0, progress_every_sec: float = 20.0,
        check_every: int = 1000, commit_every: int = 200, outage_window: int = 100, outage_failures: int = 60,
        outage_sleep_sec: float = 60.0, outage_sleep_cap_sec: float = 600.0, outage_max_requeues: int = 3,
    ) -> None:
        self.cfg, self.client, self.state, self.force = cfg, client, state, force
        self.refresh_updated = refresh_updated
        self._log, self._sleep, self._clock = log, sleeper, clock
        self._disk_usage = disk_usage or shutil.disk_usage
        self.paused_sec = 0.0
        self.outage_window, self.outage_failures, self.outage_max_requeues = outage_window, outage_failures, outage_max_requeues
        self.outage_sleep_sec, self.outage_sleep_cap_sec = outage_sleep_sec, outage_sleep_cap_sec
        self.pause_sec, self.progress_every_sec, self.check_every, self.commit_every = pause_sec, progress_every_sec, check_every, commit_every

    # -- 单个归档 -----------------------------------------------------------------------
    def _verify_checksum(self, ref: ArchiveRef, sha: str) -> bool:
        policy = self.cfg.checksum_policy(ref.dataset, DATASETS[ref.dataset].freq)
        if policy == "never" or ref.checksum is None:
            return False
        if policy == "sample" and not in_sample(ref.key, self.cfg.checksum_sample_frac):
            return False
        text = self.client.get(ref.checksum, source=SOURCE)
        if not text or not text.strip():
            return False
        expected = text.decode("ascii", "replace").split()[0].lower()
        if expected != sha:
            raise ArchiveError(f"sha256 与 .CHECKSUM 不符：本地 {sha[:12]}…，官方 {expected[:12]}…")
        return True

    def _check(self, blob: bytes, ref: ArchiveRef) -> tuple[int, str, bool]:
        if ref.size is not None and len(blob) != ref.size:
            raise ArchiveError(f"大小不符：收到 {len(blob)} 字节，桶里记录 {ref.size}")
        if ref.etag_md5 and hashlib.md5(blob).hexdigest() != ref.etag_md5:  # noqa: S324 - 只用来比对桶里的 ETag，不是安全用途
            raise ArchiveError(f"MD5 与桶里的 ETag 不符：本地 {hashlib.md5(blob).hexdigest()}，桶里 {ref.etag_md5}")  # noqa: S324
        n_rows = validator_for(ref.dataset)(blob, ref)
        sha = sha256_hex(blob)
        return n_rows, sha, self._verify_checksum(ref, sha)

    def _process(self, ref: ArchiveRef) -> FileResult:
        dest, fetched_at = dest_path(self.cfg, ref), datetime.now(UTC).isoformat(timespec="seconds")
        blob: bytes | None = None
        if dest.exists() and not self.force:  # 上次崩溃在落盘与入库之间：从磁盘重新校验，不再下载
            try:
                blob = dest.read_bytes()
                n_rows, sha, verified = self._check(blob, ref)
                return FileResult(ref.key, STATUS_OK, len(blob), n_rows, sha, verified, False, "", fetched_at, etag=ref.etag_md5)
            except (ArchiveError, OSError):
                blob = None
                dest.unlink(missing_ok=True)  # 磁盘上的文件已不可信，重下
        try:
            blob = self.client.get(ref.url, source=SOURCE)
        except HttpError as e:
            return FileResult(ref.key, STATUS_FAILED, error=f"{type(e).__name__}: {e}"[:300], fetched_at=fetched_at)
        if blob is None:
            return FileResult(ref.key, STATUS_MISSING, fetched_at=fetched_at)
        try:
            n_rows, sha, verified = self._check(blob, ref)
        except (ArchiveError, HttpError) as e:
            return FileResult(ref.key, STATUS_FAILED, error=f"{type(e).__name__}: {e}"[:300], fetched_at=fetched_at)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.part.{threading.get_ident()}")
        tmp.write_bytes(blob)
        os.replace(tmp, dest)  # 同一卷上的原子改名：磁盘上只会出现完整的归档
        return FileResult(ref.key, STATUS_OK, len(blob), n_rows, sha, verified, True, "", fetched_at, etag=ref.etag_md5)
    # -- 主流程 -------------------------------------------------------------------------
    def _wait_for_disk(self) -> None:
        paused = 0.0
        while True:
            try:
                check_disk(self.cfg.root, min_free_gb=self.cfg.min_free_gb, min_free_frac=self.cfg.min_free_frac,
                           usage=self._disk_usage(str(self.cfg.root)))
                return
            except DiskLow as e:
                if paused == 0.0:
                    self._log(f"[ingest] 磁盘空间不足，自动暂停下载：{e}（每 {self.pause_sec:.0f}s 复查一次）")
                self._sleep(self.pause_sec)
                self.paused_sec += self.pause_sec

    def _flush(self, dataset: str, buffer: list[FileResult]) -> None:
        if buffer:
            self.state.upsert(dataset, [asdict(r) for r in buffer])
            buffer.clear()

    def _account(self, summary: IngestSummary, res: FileResult) -> None:
        if res.status == STATUS_OK:
            summary.n_ok += 1
            summary.n_rows += res.n_rows or 0
            summary.n_downloaded += int(res.downloaded)
            summary.n_checksum_verified += int(res.checksum_verified)
        elif res.status == STATUS_MISSING:
            summary.n_missing += 1
        else:
            summary.n_failed += 1
            summary.failures.append((res.key, res.error))

    def _progress(self, summary: IngestSummary, elapsed: float) -> None:
        done, total = summary.n_ok + summary.n_missing + summary.n_failed, max(summary.n_planned, 1)
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else float("inf")
        self._log(
            f"[ingest] {summary.dataset} {done:,}/{total:,}（{done / total:.1%}）ok={summary.n_ok:,} missing={summary.n_missing:,} "
            f"failed={summary.n_failed:,} {rate:.1f} 个/秒 预计剩余 {eta / 60:.1f} 分钟"
        )
        payload = {**summary.as_dict(), "n_done": done, "n_total": total, "rate_per_sec": rate, "eta_sec": eta,
                   "updated_at": datetime.now(UTC).isoformat(timespec="seconds"), "max_in_flight": self.client.max_in_flight}
        path = self.cfg.manifest_dir / f"{summary.dataset}_progress.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def ingest(self, dataset: str, refs: list[ArchiveRef], *, window_per_worker: int = 64) -> IngestSummary:
        """按 ``refs`` 的顺序（即下载优先级）下载一个数据集；返回汇总（有失败或被中断时 ``ok`` 为 False）。

        来源疑似中断的保护：最近 ``outage_window`` 个结果里失败达到 ``outage_failures`` 个（断网 / 被限流 / 代理掉线）时，
        暂停 ``outage_sleep_sec``（逐次翻倍）后把这些失败归档放回队首重试（每个归档最多重排 ``outage_max_requeues`` 次），
        不会在断网期间把整份清单刷成失败。
        """
        self.cfg.root.mkdir(parents=True, exist_ok=True)
        summary = IngestSummary(dataset=dataset, started_at=datetime.now(UTC).isoformat(timespec="seconds"), paused_sec=0.0)
        known = self.state.ok_keys(dataset)
        tasks = plan_tasks(refs, known, lambda ref: dest_path(self.cfg, ref), force=self.force)
        updated = bucket_updated(refs, known)
        summary.n_bucket_updated = len(updated)
        if self.refresh_updated:  # 桶里已重写的归档重新下载：清单里的新 ETag 会让 _process 发现磁盘上的旧文件对不上而重下
            planned = {ref.key for ref in tasks}
            tasks += [ref for ref in updated if ref.key not in planned]
        summary.n_planned = len(tasks)
        workers = self.client.gate(SOURCE).workers
        self._log(f"[ingest] {dataset}：清单 {len(refs):,} 个归档，本次待处理 {len(tasks):,}（并发 {workers}，"
                  f"{'强制重下' if self.force else '断点续传'}）"
                  + (f"；{len(updated):,} 个归档在本地下载之后被 Binance 重写（{'本次更新' if self.refresh_updated else '未更新，加 --refresh-updated 才会重下'}）"
                     if updated else ""))
        if tasks:
            self.paused_sec = 0.0
            self._wait_for_disk()
            buffer: list[FileResult] = []
            deferred: list[tuple[ArchiveRef, FileResult]] = []  # 暂缓定案的失败（可能被放回队列重试）
            requeues: dict[str, int] = {}
            recent: deque[bool] = deque(maxlen=self.outage_window)
            outage_sleep, queue = self.outage_sleep_sec, deque(tasks)
            t0, last, seen = self._clock(), self._clock(), 0
            with ThreadPoolExecutor(max_workers=workers) as pool:

                def drain(batch: deque[ArchiveRef], outage_sleep: float) -> float:
                    nonlocal seen, last
                    pending: dict[Future, ArchiveRef] = {}
                    while batch or pending:
                        while batch and not summary.interrupted and len(pending) < workers * window_per_worker:  # 有界在途窗口：按优先级入队
                            ref = batch.popleft()
                            pending[pool.submit(self._process, ref)] = ref
                        if not pending:
                            break
                        try:
                            done, _ = wait(set(pending))
                        except KeyboardInterrupt:
                            summary.interrupted = True
                            for fut in pending:
                                fut.cancel()
                            done = {fut for fut in pending if not fut.cancelled()}
                        for fut in done:
                            ref = pending.pop(fut)
                            try:
                                res = fut.result()
                            except Exception as e:  # _process 不应抛错；兜底以免中断整体
                                res = FileResult(ref.key, STATUS_FAILED, error=f"{type(e).__name__}: {e}"[:300])
                            if res.status == STATUS_FAILED:
                                deferred.append((ref, res))
                                recent.append(True)
                            else:
                                self._account(summary, res)
                                buffer.append(res)
                                recent.append(False)
                            seen += 1
                            if seen % self.check_every == 0:
                                self._flush(dataset, buffer)
                                if not summary.interrupted:
                                    self._wait_for_disk()
                            if len(buffer) >= self.commit_every:
                                self._flush(dataset, buffer)
                        if summary.interrupted:
                            continue
                        if len(recent) == recent.maxlen:
                            if sum(recent) >= self.outage_failures:
                                outage_sleep = self._requeue(dataset, deferred, requeues, recent, batch, outage_sleep)
                            elif not any(recent):
                                outage_sleep = self.outage_sleep_sec  # 连续恢复正常：冷却时长复位
                        if self._clock() - last >= self.progress_every_sec:
                            self._progress(summary, self._clock() - t0)
                            last = self._clock()
                    return outage_sleep

                outage_sleep = drain(queue, outage_sleep)
                # 来源在触发阈值之前就恢复时，队列里留下的失败归档再给一次机会（重排次数没用完的那些）
                retry = deque(ref for ref, _ in deferred if requeues.get(ref.key, 0) < self.outage_max_requeues)
                if retry and not summary.interrupted and 2 * sum(recent) <= len(recent):
                    deferred[:] = [(ref, res) for ref, res in deferred if requeues.get(ref.key, 0) >= self.outage_max_requeues]
                    self._log(f"[ingest] {dataset}：来源已恢复，收尾重试 {len(retry)} 个失败归档")
                    drain(retry, outage_sleep)
            for _ref, res in deferred:  # 没能恢复的失败在这里定案
                self._account(summary, res)
                buffer.append(res)
            self._flush(dataset, buffer)
            summary.elapsed_sec = self._clock() - t0
        summary.paused_sec = self.paused_sec
        summary.finished_at = datetime.now(UTC).isoformat(timespec="seconds")
        self._progress(summary, summary.elapsed_sec or 1e-9)
        for key, error in summary.failures[:10]:
            self._log(f"[ingest]   FAILED {key}: {error}")
        state = "中断" if summary.interrupted else ("完成" if summary.ok else "有失败")
        self._log(f"[ingest] {dataset} {state}：ok={summary.n_ok:,} missing={summary.n_missing:,} failed={summary.n_failed:,} "
                  f"rows={summary.n_rows:,} 用时 {summary.elapsed_sec:.0f}s 暂停 {summary.paused_sec:.0f}s")
        return summary

    def _requeue(
        self, dataset: str, deferred: list[tuple[ArchiveRef, FileResult]], requeues: dict[str, int], recent: deque[bool],
        queue: deque[ArchiveRef], outage_sleep: float,
    ) -> float:
        """来源疑似中断：暂停后把失败归档放回队首（超过重排次数的留给最后定案），返回下一次的暂停时长。"""
        back: list[ArchiveRef] = []
        kept: list[tuple[ArchiveRef, FileResult]] = []
        for ref, res in deferred:
            if requeues.get(ref.key, 0) < self.outage_max_requeues:
                requeues[ref.key] = requeues.get(ref.key, 0) + 1
                back.append(ref)
            else:
                kept.append((ref, res))
        deferred[:] = kept
        n_failed, window = sum(recent), len(recent)
        recent.clear()
        self._log(f"[ingest] {dataset}：最近 {window} 个结果里失败 {n_failed} 个，来源疑似中断——暂停 {outage_sleep:.0f}s 后把 "
                  f"{len(back)} 个失败归档放回队首重试")
        self._sleep(outage_sleep)
        self.paused_sec += outage_sleep
        queue.extendleft(reversed(back))
        return min(self.outage_sleep_cap_sec, outage_sleep * 2)
