"""下载状态的持久化（SQLite，标准库）：断点续传以「文件已落盘且状态为 ok」为准，另存大小 / 行数 / sha256 / 错误。

写入只发生在采集进程的主线程（工作线程只返回结果），读取方（覆盖率 / 质量报告）可在采集进行中并发读。
"""
from __future__ import annotations

import sqlite3
import threading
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
    primary key (dataset, key)
);
create index if not exists archives_status on archives (dataset, status);
"""


class StateStore:
    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(str(path), check_same_thread=False)
        self._con.execute("pragma journal_mode=wal")
        self._con.execute("pragma synchronous=normal")
        self._con.executescript(SCHEMA)
        self._con.commit()

    def ok_keys(self, dataset: str) -> dict[str, dict[str, Any]]:
        """某数据集全部状态记录：``key → {status, size, n_rows, sha256, checksum_verified, error}``。"""
        with self._lock:
            rows = self._con.execute(
                "select key, status, size, n_rows, sha256, checksum_verified, error from archives where dataset = ?", (dataset,)
            ).fetchall()
        return {
            r[0]: {"status": r[1], "size": r[2], "n_rows": r[3], "sha256": r[4], "checksum_verified": bool(r[5]), "error": r[6]}
            for r in rows
        }

    def upsert(self, dataset: str, records: Iterable[dict[str, Any]]) -> int:
        """批量写入 / 更新状态记录（``key`` / ``status`` 必填，其余可省）。"""
        rows = [
            (dataset, r["key"], r["status"], r.get("size"), r.get("n_rows"), r.get("sha256"), r.get("error"), r.get("fetched_at"),
             int(bool(r.get("checksum_verified"))))
            for r in records
        ]
        if not rows:
            return 0
        with self._lock:
            self._con.executemany(
                "insert into archives (dataset, key, status, size, n_rows, sha256, error, fetched_at, checksum_verified) "
                "values (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "on conflict (dataset, key) do update set status = excluded.status, size = excluded.size, n_rows = excluded.n_rows, "
                "sha256 = excluded.sha256, error = excluded.error, fetched_at = excluded.fetched_at, "
                "checksum_verified = excluded.checksum_verified",
                rows,
            )
            self._con.commit()
        return len(rows)

    def forget(self, dataset: str) -> None:
        with self._lock:
            self._con.execute("delete from archives where dataset = ?", (dataset,))
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()
