"""下载状态的持久化（SQLite，标准库）：断点续传以「文件已落盘且状态为 ok」为准，另存大小 / 行数 / sha256 / 错误 / 内容身份。

写入只发生在采集进程的主线程（工作线程只返回结果），读取方（覆盖率 / 质检报告）可在采集进行中并发读。

``etag`` 是本地文件内容对应的桶 ETag（MD5 形式）：Binance 会事后重写历史归档，重新列举清单时拿它比对，
才能发现「本地那份已经不是桶里的最新版本」（只看本地文件大小发现不了同样大小的重写）。
"""
from __future__ import annotations

import hashlib
import shutil
import sqlite3
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
create table if not exists archives (
    dataset text not null,
    key text not null,
    status text not null,            -- ok | failed | missing（桶里有键但 GET 404）
    size integer,
    n_rows integer,
    sha256 text,
    error text,
    fetched_at text,
    checksum_verified integer default 0,  -- 1 = 已与桶里的 .CHECKSUM 核对 sha256 一致
    etag text,                       -- 本地文件内容对应的桶 ETag（MD5 形式）；空 = 身份未记录（--verify 可补）
    primary key (dataset, key)
);
create index if not exists archives_status on archives (dataset, status);
"""
COLUMNS = ("key", "status", "size", "n_rows", "sha256", "checksum_verified", "error", "etag")


class StateStore:
    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(str(path), check_same_thread=False)
        self._con.execute("pragma journal_mode=wal")
        self._con.execute("pragma synchronous=normal")
        self._con.executescript(SCHEMA)
        present = {row[1] for row in self._con.execute("pragma table_info(archives)")}
        if "etag" not in present:  # 老库补列：已有的记录身份未记录（--verify 可补）
            self._con.execute("alter table archives add column etag text")
        self._con.commit()

    def ok_keys(self, dataset: str) -> dict[str, dict[str, Any]]:
        """某数据集全部状态记录：``key → {status, size, n_rows, sha256, checksum_verified, error, etag}``。"""
        with self._lock:
            rows = self._con.execute(f"select {', '.join(COLUMNS)} from archives where dataset = ?", (dataset,)).fetchall()
        return {
            r[0]: {"status": r[1], "size": r[2], "n_rows": r[3], "sha256": r[4], "checksum_verified": bool(r[5]), "error": r[6], "etag": r[7]}
            for r in rows
        }

    def all_keys(self) -> dict[str, dict[str, dict[str, Any]]]:
        """全部数据集的状态记录：``dataset → key → 记录``（与 :meth:`ok_keys` 同一形状）。"""
        with self._lock:
            rows = self._con.execute(f"select dataset, {', '.join(COLUMNS)} from archives").fetchall()
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(r[0], {})[r[1]] = {
                "status": r[2], "size": r[3], "n_rows": r[4], "sha256": r[5], "checksum_verified": bool(r[6]), "error": r[7], "etag": r[8]
            }
        return out

    def upsert(self, dataset: str, records: Iterable[dict[str, Any]]) -> int:
        """批量写入 / 更新状态记录（``key`` / ``status`` 必填，其余可省）。"""
        rows = [
            (dataset, r["key"], r["status"], r.get("size"), r.get("n_rows"), r.get("sha256"), r.get("error"), r.get("fetched_at"),
             int(bool(r.get("checksum_verified"))), r.get("etag"))
            for r in records
        ]
        if not rows:
            return 0
        with self._lock:
            self._con.executemany(
                "insert into archives (dataset, key, status, size, n_rows, sha256, error, fetched_at, checksum_verified, etag) "
                "values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "on conflict (dataset, key) do update set status = excluded.status, size = excluded.size, n_rows = excluded.n_rows, "
                "sha256 = excluded.sha256, error = excluded.error, fetched_at = excluded.fetched_at, "
                "checksum_verified = excluded.checksum_verified, etag = excluded.etag",
                rows,
            )
            self._con.commit()
        return len(rows)

    def set_etag(self, dataset: str, pairs: Iterable[tuple[str, str]]) -> int:
        """只补记内容身份（``--verify`` 用），不改状态与其他字段。"""
        rows = [(etag, dataset, key) for key, etag in pairs]
        if not rows:
            return 0
        with self._lock:
            self._con.executemany("update archives set etag = ? where dataset = ? and key = ?", rows)
            self._con.commit()
        return len(rows)

    def set_checksum_verified(self, dataset: str, keys: Iterable[str]) -> int:
        """只补记「已与桶里的 .CHECKSUM 核对一致」（阶段二十二-A 的 ``--verify-checksums`` 用），不改状态与其他字段。"""
        rows = [(dataset, key) for key in keys]
        if not rows:
            return 0
        with self._lock:
            self._con.executemany("update archives set checksum_verified = 1 where dataset = ? and key = ?", rows)
            self._con.commit()
        return len(rows)

    def forget(self, dataset: str) -> None:
        with self._lock:
            self._con.execute("delete from archives where dataset = ?", (dataset,))
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()


# --------------------------------------------------------------------------------------
# 只读快照（阶段二十二-FIX 返工 01）
# --------------------------------------------------------------------------------------
class StateMissing(RuntimeError):
    """状态库不在，或库是空的 / 没有 ``archives`` 表：没有任何登记可供核对——这是缺证，不是「核对 0 项、一切正常」。"""


class StateBusy(RuntimeError):
    """复制期间状态库被别的进程改写：这份快照前后不一致，不能当证据。"""


SIDECARS = ("-wal", "-shm", "-journal")  # SQLite 的伴生文件：WAL / 共享内存 / 回滚日志（掉盘或被杀之后可能留在盘上）


@dataclass(frozen=True)
class StateSnapshot:
    """状态库某一时刻的只读快照：全部记录 + 读到的每个文件的身份（大小与 SHA-256）。原件一个字节没有被打开过写句柄。"""

    records: dict[str, dict[str, dict[str, Any]]]
    identity: dict[str, dict[str, int | str]] = field(default_factory=dict)


def read_snapshot(path: str | Path, *, workdir: Path | None = None) -> StateSnapshot:
    """只读地取一份状态库快照：把 ``path`` 与它的 ``-wal`` / ``-shm`` / ``-journal`` 伴生文件复制到临时目录，在**副本**上打开并读出全部记录。

    :class:`StateStore` 的构造函数会建库、设 WAL、迁移表结构——直接在原库上打开就等于写恢复依据。这里原文件只被顺序读取两遍
    （复制前后各取一次大小与修改时间，变了即 :class:`StateBusy`），WAL 回放只发生在副本上，所以掉盘后留下的 ``-wal`` 里的记录同样读得到。
    库不在、是空库或没有 ``archives`` 表即 :class:`StateMissing`；不是 SQLite 文件则原样抛 ``sqlite3.DatabaseError``。"""
    path = Path(path)
    if not path.exists():
        raise StateMissing(f"状态库不在：{path.as_posix()}")
    with tempfile.TemporaryDirectory(prefix="batch2-state-", dir=workdir) as temp:
        copies: dict[str, Path] = {}
        identity: dict[str, dict[str, int | str]] = {}
        for suffix in ("", *SIDECARS):
            source = path.with_name(path.name + suffix)
            if not source.exists():
                continue
            before = source.stat()
            blob = source.read_bytes()
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(blob) != after.st_size:
                raise StateBusy(f"状态库 {source.name} 在复制期间被改写：快照前后不一致")
            copies[suffix] = Path(temp) / source.name
            copies[suffix].write_bytes(blob)
            identity[suffix or "db"] = {"size": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "mtime_ns": after.st_mtime_ns}
        probe = sqlite3.connect(str(copies[""]))  # 先看副本里本来有什么表：下面的构造函数会建表，不能让它把「空库」补成「有表」
        try:
            tables = {row[0] for row in probe.execute("select name from sqlite_master where type = 'table'")}
        finally:
            probe.close()
        if "archives" not in tables:
            raise StateMissing(f"状态库 {path.as_posix()} 是空库（没有 archives 表）：没有任何登记")
        store = StateStore(copies[""])  # 只在副本上打开
        try:
            records = store.all_keys()
        finally:
            store.close()
            shutil.rmtree(temp, ignore_errors=True)  # Windows：句柄全部关闭之后再清，副本不留在临时盘
    return StateSnapshot(records=records, identity=identity)
