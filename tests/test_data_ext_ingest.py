"""data_ext 断点续传下载器：离线（内存里的假归档服务器）验证下载、校验、原子落盘、续传、损坏重下、磁盘护栏与进程互斥。"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from src.data_ext.config import DataExtConfig
from src.data_ext.http import HttpClient, HttpError, Response
from src.data_ext.ingest import (
    DiskLow, ArchiveIngestor, SourceLock, bucket_updated, check_disk, dest_path, in_sample, plan_tasks, validator_for, verify_local_identity,
)
from src.data_ext.state import StateStore
from src.data_ext.vision import ArchiveRef, archive_key
from test_data_ext_parsers import KLINE_HEADER, METRICS_HEADER, kline_rows, zipped

T0 = 1_577_836_800_000  # 2020-01-01 00:00:00 UTC
FUND = "um_funding_rate"


def make_cfg(root: Path, **overrides) -> DataExtConfig:
    fields = dict(
        root=root, reports_dir=root / "reports" / "data_ext", main_repo_root=root, proxy=None, timeout_sec=10, max_attempts=2,
        rate_per_sec=1e6, rest_rate_per_sec=1e6, funding_rate_per_sec=1e6, backoff_base_sec=0.0, backoff_cap_sec=0.0, workers=2,
        cpu_threads=2, min_free_gb=1.0, min_free_frac=0.05, start=date(2020, 1, 1), end=date(2026, 11, 30),
        core_start=date(2022, 11, 1), checksum_monthly="sample", checksum_daily="sample", checksum_sample_frac=0.0,
    )
    return DataExtConfig(**{**fields, **overrides})


def funding_zip(symbol: str, period: str, n: int = 90, rate: float = 0.0001) -> bytes:
    body = "calc_time,funding_interval_hours,last_funding_rate\n" + "".join(f"{T0 + i * 28_800_000},8,{rate}\n" for i in range(n))
    return zipped(body.encode(), f"{symbol}-fundingRate-{period}.csv")


def metrics_zip(symbol: str, day: str, inner_symbol: str | None = None) -> bytes:
    rows = "".join(f"{day} {h:02d}:{m:02d}:00,{inner_symbol or symbol},100.5,{100.5 * 50},1.2,1.3,1.4,{0.5 + m / 100}\n"
                   for h in range(24) for m in (0, 30))
    return zipped(METRICS_HEADER + ("\n" + rows).encode(), f"{symbol}-metrics-{day}.csv")


def kline_zip(symbol: str, period: str, n: int = 720) -> bytes:
    return zipped(KLINE_HEADER + ("\n" + kline_rows([T0 + i * 3_600_000 for i in range(n)]).decode()).encode(), f"{symbol}-1h-{period}.csv")


class Clock:
    """虚拟时钟：所有退避 / 冷却 / 暂停的睡眠只推进时间并记账，测试不会被真实的 sleep 拖慢。"""

    def __init__(self) -> None:
        self.now, self.slept = 100.0, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += max(0.0, seconds)


class FakeServer:
    """内存里的归档服务器：``key → bytes``；记下每个 key 被请求的次数与在途峰值；``down`` 时一律 503。"""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs, self.hits, self.in_flight, self.peak, self.down = blobs, {}, 0, 0, False

    def fetch(self, parsed) -> Response:
        key = unquote(parsed.path).lstrip("/")
        self.hits[key] = self.hits.get(key, 0) + 1
        if self.down:
            return Response(503, b"", {})
        if key.endswith(".CHECKSUM"):
            body = f"{hashlib.sha256(self.blobs[key[: -len('.CHECKSUM')]]).hexdigest()}  file.zip".encode()
        elif key in self.blobs:
            body = self.blobs[key]
        else:
            return Response(404, b"", {})
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        self.in_flight -= 1
        return Response(200, body, {"content-length": str(len(body))})


def ref(dataset: str, symbol: str, period: str, blob: bytes | None) -> ArchiveRef:
    """与真实清单一致的归档引用：大小与 MD5（ETag）来自归档字节，旁边有 CHECKSUM。"""
    key = archive_key(dataset, symbol, period)
    return ArchiveRef(dataset, symbol, period, key, None if blob is None else len(blob), "2026-12-01T00:00:00.000Z", True,
                      None if blob is None else hashlib.md5(blob).hexdigest())


def build(root: Path, blobs: dict[str, bytes], **cfg_overrides) -> SimpleNamespace:
    cfg = make_cfg(root, **cfg_overrides)
    server, clock = FakeServer(blobs), Clock()
    client = HttpClient(fetch=server.fetch, workers=cfg.workers, rate_per_sec=1e6, max_attempts=cfg.max_attempts, backoff_base=0.0,
                        backoff_cap=0.0, clock=clock, sleeper=clock.sleep, rng=lambda: 1.0)
    state = StateStore(cfg.state_path)
    ingestor = ArchiveIngestor(cfg, client, state, log=lambda message: None, sleeper=clock.sleep)
    return SimpleNamespace(cfg=cfg, server=server, state=state, ingestor=ingestor, clock=clock)


def funding_refs(blobs: dict[str, bytes]) -> list[ArchiveRef]:
    return [ref(FUND, "BTCUSDT", key[-11:-4], blob) for key, blob in blobs.items()]


def test_downloads_validates_and_writes_atomically(tmp_path):
    blobs = {archive_key(FUND, "BTCUSDT", f"2020-0{month}"): funding_zip("BTCUSDT", f"2020-0{month}") for month in (1, 2)}
    env, refs = build(tmp_path, blobs), funding_refs(blobs)
    summary = env.ingestor.ingest(FUND, refs)
    assert summary.ok and (summary.n_ok, summary.n_downloaded, summary.n_rows, summary.n_failed) == (2, 2, 180, 0)
    for item in refs:
        path = dest_path(env.cfg, item)
        assert path.read_bytes() == blobs[item.key] and not list(path.parent.glob("*.part.*"))  # 只有完整文件，没有半截临时文件
    records = env.state.ok_keys(FUND)
    assert all(records[key]["status"] == "ok" and records[key]["sha256"] == hashlib.sha256(blobs[key]).hexdigest() for key in blobs)
    assert plan_tasks(refs, records, lambda item: dest_path(env.cfg, item)) == []  # 续传：没有待处理
    assert env.ingestor.ingest(FUND, refs).n_planned == 0


def test_lost_or_truncated_files_are_downloaded_again(tmp_path):
    keys = [archive_key(FUND, "BTCUSDT", f"2020-0{month}") for month in (1, 2, 3)]
    blobs = {key: funding_zip("BTCUSDT", key[-11:-4]) for key in keys}
    env, refs = build(tmp_path, blobs), funding_refs(blobs)
    assert env.ingestor.ingest(FUND, refs).n_ok == 3
    dest_path(env.cfg, refs[0]).unlink()  # 文件丢了
    dest_path(env.cfg, refs[1]).write_bytes(dest_path(env.cfg, refs[1]).read_bytes()[:-40])  # 文件被截断
    before = dict(env.server.hits)
    summary = env.ingestor.ingest(FUND, refs)
    assert summary.n_planned == 2 and summary.n_ok == 2
    assert [key for key in keys if env.server.hits[key] > before.get(key, 0)] == keys[:2]


def test_file_written_before_a_crash_is_revalidated_from_disk_without_downloading(tmp_path):
    key = archive_key(FUND, "BTCUSDT", "2020-01")
    blob = funding_zip("BTCUSDT", "2020-01")
    env, item = build(tmp_path, {key: blob}), ref(FUND, "BTCUSDT", "2020-01", blob)
    dest_path(env.cfg, item).parent.mkdir(parents=True)
    dest_path(env.cfg, item).write_bytes(blob)  # 已落盘但状态库里还没有记录
    summary = env.ingestor.ingest(FUND, [item])
    assert summary.n_ok == 1 and summary.n_downloaded == 0 and key not in env.server.hits
    assert env.state.ok_keys(FUND)[key]["status"] == "ok"


def test_missing_and_corrupt_archives_are_recorded_without_stopping_the_rest(tmp_path):
    good, tampered = funding_zip("BTCUSDT", "2020-01"), funding_zip("ETHUSDT", "2020-01")
    env = build(tmp_path, {archive_key(FUND, "BTCUSDT", "2020-01"): good, archive_key(FUND, "ETHUSDT", "2020-01"): tampered})
    refs = [ref(FUND, "BTCUSDT", "2020-01", good),
            ref(FUND, "ETHUSDT", "2020-01", good),  # 清单里的 MD5 与实际内容不符（被改坏的对象）
            ref(FUND, "SOLUSDT", "2020-01", None)]  # 桶里有键但 GET 404
    summary = env.ingestor.ingest(FUND, refs)
    assert (summary.n_ok, summary.n_missing, summary.n_failed) == (1, 1, 1) and not summary.ok
    records = env.state.ok_keys(FUND)
    assert records[refs[1].key]["status"] == "failed" and "MD5" in records[refs[1].key]["error"]
    assert records[refs[2].key]["status"] == "missing" and not dest_path(env.cfg, refs[1]).exists()  # 坏文件不落盘


def test_size_mismatch_and_checksum_policies(tmp_path):
    key, blob = archive_key(FUND, "BTCUSDT", "2020-01"), funding_zip("BTCUSDT", "2020-01")
    env = build(tmp_path, {key: blob}, checksum_monthly="always")
    wrong_size = ArchiveRef(FUND, "BTCUSDT", "2020-01", key, len(blob) + 5, None, True, hashlib.md5(blob).hexdigest())
    summary = env.ingestor.ingest(FUND, [wrong_size])
    assert summary.n_failed == 1 and "大小不符" in summary.failures[0][1]
    item = ref(FUND, "BTCUSDT", "2020-01", blob)
    assert env.ingestor.ingest(FUND, [item]).n_checksum_verified == 1  # 策略 always：逐个取 .CHECKSUM 核对 sha256
    assert env.state.ok_keys(FUND)[key]["checksum_verified"] and env.server.hits[key + ".CHECKSUM"] == 1
    env.server.blobs[key] = funding_zip("BTCUSDT", "2020-01", rate=0.0002)  # 内容换了但清单里的 MD5 没变 → 必须被拦下
    env.ingestor.force = True
    summary = env.ingestor.ingest(FUND, [item])
    assert summary.n_failed == 1 and "MD5" in summary.failures[0][1]
    never = build(tmp_path / "never", {key: blob}, checksum_monthly="never")
    never.ingestor.ingest(FUND, [item])
    assert key + ".CHECKSUM" not in never.server.hits and not never.state.ok_keys(FUND)[key]["checksum_verified"]


def test_checksum_mismatch_against_published_file_is_detected(tmp_path):
    key, blob = archive_key(FUND, "BTCUSDT", "2020-01"), funding_zip("BTCUSDT", "2020-01")
    env = build(tmp_path, {key: blob}, checksum_monthly="always")
    original = env.server.fetch

    def lying_checksum(parsed):  # 假服务器发布的 .CHECKSUM 与归档内容不一致
        response = original(parsed)
        return Response(200, ("0" * 64 + "  file.zip").encode(), {}) if parsed.path.endswith(".CHECKSUM") else response

    env.ingestor.client._fetch_override = lying_checksum
    summary = env.ingestor.ingest(FUND, [ref(FUND, "BTCUSDT", "2020-01", blob)])
    assert summary.n_failed == 1 and "sha256 与 .CHECKSUM 不符" in summary.failures[0][1]


def test_in_flight_requests_never_exceed_the_worker_cap(tmp_path):
    blobs = {archive_key(FUND, "BTCUSDT", f"2020-{month:02d}"): funding_zip("BTCUSDT", f"2020-{month:02d}") for month in range(1, 13)}
    env = build(tmp_path, blobs, workers=3)
    assert env.ingestor.ingest(FUND, funding_refs(blobs)).n_ok == 12
    assert 1 <= env.server.peak <= 3


def test_source_outage_pauses_and_requeues_instead_of_burning_the_list(tmp_path):
    blobs = {archive_key(FUND, "BTCUSDT", f"2020-{month:02d}"): funding_zip("BTCUSDT", f"2020-{month:02d}") for month in range(1, 13)}
    env = build(tmp_path, blobs, workers=1)
    env.ingestor.outage_window, env.ingestor.outage_failures = 4, 3
    calls, original = [], env.server.fetch

    def flaky(parsed):  # 前 30 次请求（每次失败用掉 2 个尝试，即前 15 次尝试）全部 503，随后恢复
        calls.append(1)
        return Response(503, b"", {}) if len(calls) <= 30 else original(parsed)

    env.ingestor.client._fetch_override = flaky
    summary = env.ingestor.ingest(FUND, funding_refs(blobs))
    assert summary.ok and summary.n_ok == 12 and summary.n_failed == 0 and summary.paused_sec >= 60.0
    assert all(record["status"] == "ok" for record in env.state.ok_keys(FUND).values())


def test_permanent_outage_gives_up_after_bounded_requeues(tmp_path):
    blobs = {archive_key(FUND, "BTCUSDT", f"2020-{month:02d}"): funding_zip("BTCUSDT", f"2020-{month:02d}") for month in range(1, 6)}
    env = build(tmp_path, blobs, workers=1)
    env.ingestor.outage_window, env.ingestor.outage_failures, env.ingestor.outage_sleep_sec = 4, 3, 1.0
    env.server.down = True
    summary = env.ingestor.ingest(FUND, funding_refs(blobs))
    assert not summary.ok and summary.n_failed == 5  # 每个归档 1 次首试 + 最多 3 次重排，每次 2 个尝试后定案
    assert max(env.server.hits.values()) == (1 + env.ingestor.outage_max_requeues) * 2


def test_disk_guard_pauses_and_resumes(tmp_path):
    blob = funding_zip("BTCUSDT", "2020-01")
    env, item = build(tmp_path, {archive_key(FUND, "BTCUSDT", "2020-01"): blob}), None
    item = ref(FUND, "BTCUSDT", "2020-01", blob)
    gib = 1024**3
    low, high = SimpleNamespace(free=40 * gib, total=1000 * gib), SimpleNamespace(free=900 * gib, total=1000 * gib)
    answers = [low, low]
    env.ingestor._disk_usage = lambda path: answers.pop(0) if answers else high
    summary = env.ingestor.ingest(FUND, [item])
    assert summary.ok and summary.paused_sec == pytest.approx(120.0) and env.clock.slept == [60.0, 60.0]
    with pytest.raises(DiskLow):
        check_disk(tmp_path, min_free_gb=100.0, min_free_frac=0.2, usage=low)  # 剩 40 GiB < 100 GiB 且 < 20%
    check_disk(tmp_path, min_free_gb=100.0, min_free_frac=0.2, usage=high)


def test_metrics_validator_rejects_a_foreign_symbol_and_klines_outside_their_month(tmp_path):
    blob = metrics_zip("BTCUSDT", "2026-11-30", inner_symbol="ETHUSDT")
    with pytest.raises(ValueError, match="symbol"):
        validator_for("metrics_5m")(blob, ref("metrics_5m", "BTCUSDT", "2026-11-30", blob))
    good = metrics_zip("BTCUSDT", "2026-11-30")
    assert validator_for("metrics_5m")(good, ref("metrics_5m", "BTCUSDT", "2026-11-30", good)) == 48
    bars = kline_zip("BTCUSDT", "2020-01")
    assert validator_for("um_klines_1h")(bars, ref("um_klines_1h", "BTCUSDT", "2020-01", bars)) == 720
    with pytest.raises(ValueError, match="不属于"):
        validator_for("um_klines_1h")(bars, ref("um_klines_1h", "BTCUSDT", "2026-01", bars))


def test_source_lock_is_exclusive_and_takes_over_a_stale_lock(tmp_path):
    lock_dir = tmp_path / "locks"
    with SourceLock(lock_dir, "vision"):
        assert (lock_dir / "vision.lock").read_text() == str(os.getpid())
        with pytest.raises(RuntimeError, match="PID"):
            SourceLock(lock_dir, "vision").acquire()  # 同一数据源的第二个进程被拒绝
        with SourceLock(lock_dir, "fapi"):  # 不同数据源互不影响
            pass
    assert not (lock_dir / "vision.lock").exists()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (lock_dir / "vision.lock").write_text(str(dead.pid))  # 持锁进程已退出：陈旧锁
    with SourceLock(lock_dir, "vision"):
        assert (lock_dir / "vision.lock").read_text() == str(os.getpid())


def test_sampling_is_deterministic_and_state_survives_reopen(tmp_path):
    assert in_sample("a", 0.5) == in_sample("a", 0.5) and not in_sample("anything", 0.0) and in_sample("anything", 1.0)
    state = StateStore(tmp_path / "state.sqlite")
    state.upsert("d", [{"key": "k1", "status": "ok", "size": 3, "n_rows": 1, "checksum_verified": True}])
    state.close()
    reopened = StateStore(tmp_path / "state.sqlite")
    assert reopened.ok_keys("d") == {
        "k1": {"status": "ok", "size": 3, "n_rows": 1, "sha256": None, "checksum_verified": True, "error": None, "etag": None},
    }
    assert isinstance(HttpError("u", "m"), RuntimeError)


def test_state_store_migrates_an_old_database_and_keeps_the_content_identity(tmp_path):
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)  # 加 etag 列之前建的老库
    con.executescript(
        "create table archives (dataset text not null, key text not null, status text not null, size integer, n_rows integer, sha256 text, "
        "error text, fetched_at text, checksum_verified integer default 0, primary key (dataset, key));"
        "insert into archives values ('d', 'k0', 'ok', 3, 1, 'x', null, null, 1);"
    )
    con.commit()
    con.close()
    state = StateStore(path)
    assert state.ok_keys("d") == {"k0": {"status": "ok", "size": 3, "n_rows": 1, "sha256": "x", "checksum_verified": True, "error": None, "etag": None}}
    state.upsert("d", [{"key": "k1", "status": "ok", "etag": "def"}])
    assert state.set_etag("d", [("k0", "abc"), ("no-such-key", "zzz")]) == 2  # 不存在的键不影响
    state.close()
    assert {key: record["etag"] for key, record in StateStore(path).ok_keys("d").items()} == {"k0": "abc", "k1": "def"}


def test_rewritten_archives_are_recognised_by_content_identity_and_refreshed_only_on_request(tmp_path):
    key = archive_key(FUND, "BTCUSDT", "2020-01")
    old = funding_zip("BTCUSDT", "2020-01")
    env = build(tmp_path, {key: old})
    assert env.ingestor.ingest(FUND, funding_refs({key: old})).n_ok == 1
    assert env.state.ok_keys(FUND)[key]["etag"] == hashlib.md5(old).hexdigest()
    # Binance 事后重写了这份历史归档（真实数据里同样大小的重写也有，所以按内容身份判断，不按文件大小）
    new = funding_zip("BTCUSDT", "2020-01", rate=0.0002)
    env.server.blobs[key] = new
    refs = funding_refs({key: new})
    assert [item.key for item in bucket_updated(refs, env.state.ok_keys(FUND))] == [key]
    hits = dict(env.server.hits)
    summary = env.ingestor.ingest(FUND, refs)  # 默认只报告、不重下：已落盘的数据保持可复现
    assert (summary.n_planned, summary.n_downloaded, summary.n_bucket_updated) == (0, 0, 1)
    assert env.server.hits[key] == hits[key] and dest_path(env.cfg, refs[0]).read_bytes() == old
    env.ingestor.refresh_updated = True
    summary = env.ingestor.ingest(FUND, refs)
    assert (summary.n_planned, summary.n_downloaded, summary.n_ok) == (1, 1, 1)
    assert dest_path(env.cfg, refs[0]).read_bytes() == new and env.state.ok_keys(FUND)[key]["etag"] == hashlib.md5(new).hexdigest()
    assert bucket_updated(refs, env.state.ok_keys(FUND)) == []  # 已经是桶里的版本
    # 老状态库没记身份：判断不了；--verify 读本地文件补记（不联网）
    env.state.set_etag(FUND, [(key, "")])
    assert bucket_updated(refs, env.state.ok_keys(FUND)) == []
    result = verify_local_identity(env.cfg, FUND, refs, env.state, log=lambda message: None, workers=2)
    assert result == {"n_checked": 1, "n_same": 1, "n_updated": 0, "n_unreadable": 0, "n_no_etag": 0}
    assert env.state.ok_keys(FUND)[key]["etag"] == hashlib.md5(new).hexdigest()
    newest = funding_zip("BTCUSDT", "2020-01", n=80)
    env.server.blobs[key] = newest
    latest = funding_refs({key: newest}) + [replace(refs[0], etag_md5=None, key=archive_key(FUND, "ETHUSDT", "2020-01"))]  # 后者：桶里没有 MD5 形式的 ETag
    env.state.upsert(FUND, [{"key": latest[1].key, "status": "ok"}])
    env.state.set_etag(FUND, [(key, "")])
    result = verify_local_identity(env.cfg, FUND, latest, env.state, log=lambda message: None, workers=2)
    assert (result["n_checked"], result["n_same"], result["n_updated"], result["n_no_etag"]) == (1, 0, 1, 1)
    assert [item.key for item in bucket_updated(latest, env.state.ok_keys(FUND))] == [key]  # 本地那份的身份已记下：认得出桶里又变了
    dest_path(env.cfg, refs[0]).unlink()
    env.state.set_etag(FUND, [(key, "")])
    result = verify_local_identity(env.cfg, FUND, latest, env.state, log=lambda message: None, workers=2)
    assert (result["n_checked"], result["n_unreadable"], result["n_updated"]) == (1, 1, 0) and env.state.ok_keys(FUND)[key]["etag"] in ("", None)
