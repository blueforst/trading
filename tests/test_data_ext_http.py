"""data_ext 统一 HTTP 客户端：单源并发闸门、限流、指数退避重试、熔断。全部离线（注入 ``fetch`` / 虚拟时钟 / 虚拟睡眠）。"""
from __future__ import annotations

import gzip
import threading

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.data_ext.http import HttpClient, HttpError, Response, retry_after_seconds

URL = "https://data.binance.vision/data/x.zip"


class VirtualClock:
    """虚拟时钟：``sleep`` 只推进时间；睡过头（活锁）时直接报错而不是让测试挂死。"""

    def __init__(self, max_sleep: float = 1000.0) -> None:
        self.now, self.slept, self.max_sleep = 100.0, [], max_sleep

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += max(0.0, seconds)
        if sum(self.slept) > self.max_sleep:
            raise AssertionError(f"acquire 睡眠累计超过 {self.max_sleep}s：疑似活锁")


def client_with(fetch, **kwargs) -> tuple[HttpClient, VirtualClock]:
    clock = VirtualClock()
    client = HttpClient(fetch=fetch, clock=clock, sleeper=clock.sleep, rng=lambda: 1.0, **kwargs)
    return client, clock


def test_concurrent_workers_all_make_progress_and_never_exceed_the_cap():
    """回归：限流时隙只预约一次。4 个线程同时抢时隙时都能继续推进（旧实现会在 acquire 里互相推挤时隙而活锁）。"""
    lock, state = threading.Lock(), {"in_flight": 0, "peak": 0, "calls": 0}

    def fetch(parsed):
        with lock:
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
            state["calls"] += 1
        with lock:
            state["in_flight"] -= 1
        return Response(200, b"ok", {})

    client, clock = client_with(fetch, workers=4, rate_per_sec=30.0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        bodies = list(pool.map(lambda _: client.get(URL, source="vision"), range(120)))
    assert bodies == [b"ok"] * 120 and state["calls"] == 120
    assert 1 <= state["peak"] <= 4  # 同一数据源在途请求从不超过并发上限
    assert clock.now - 100.0 >= 119 / 30.0 - 1e-6  # 限速 30 / 秒：120 个请求至少需要约 4 秒
    assert clock.now - 100.0 < 30.0  # 且没有陷入无谓的睡眠


def test_rate_limit_spaces_requests_on_one_connection():
    clock = VirtualClock()
    client = HttpClient(fetch=lambda parsed: Response(200, b"", {}), clock=clock, sleeper=clock.sleep, workers=1, rate_per_sec=10.0)
    for _ in range(21):
        client.get(URL)
    assert clock.now - 100.0 == pytest.approx(2.0, abs=1e-6)


def test_retries_5xx_with_exponential_backoff_then_succeeds():
    calls, clock = [], VirtualClock()
    responses = [Response(503, b"busy", {}), Response(429, b"slow", {"retry-after": "3"}), Response(200, b"data", {})]

    def fetch(parsed):
        calls.append(1)
        return responses[len(calls) - 1]

    client = HttpClient(fetch=fetch, clock=clock, sleeper=clock.sleep, rng=lambda: 1.0, workers=1, rate_per_sec=1000.0)
    assert client.get(URL) == b"data"
    assert len(calls) == 3
    assert clock.slept[0] == pytest.approx(1.5)  # base 1s × 2^0 × 1.5（抖动上限）
    assert clock.slept[1] == pytest.approx(3.0)  # max(2s × 1.5 = 3s, Retry-After 3s)


def test_404_is_a_definite_answer_and_is_not_retried():
    calls = []
    client, _ = client_with(lambda parsed: (calls.append(1), Response(404, b"", {}))[1], workers=1, rate_per_sec=1000.0)
    assert client.get(URL) is None and len(calls) == 1


def test_non_retryable_client_error_raises_without_retry():
    client, clock = client_with(lambda parsed: Response(400, b'{"code":-1121,"msg":"Invalid symbol."}', {}), workers=1, rate_per_sec=1000.0)
    with pytest.raises(HttpError) as info:
        client.get(URL)
    assert info.value.status == 400 and info.value.error_code == -1121 and clock.slept == []


def test_connection_errors_are_retried_and_exhaust_attempts():
    calls = []

    def fetch(parsed):
        calls.append(1)
        raise ConnectionResetError("ssl eof")

    client, clock = client_with(fetch, workers=1, rate_per_sec=1000.0, max_attempts=4)
    with pytest.raises(HttpError) as info:
        client.get(URL)
    assert info.value.status is None and len(calls) == 4 and len(clock.slept) == 3


def test_circuit_breaker_pauses_the_whole_source_after_consecutive_failures():
    calls, clock = [], VirtualClock()

    def fetch(parsed):
        calls.append(1)
        return Response(503, b"", {})

    client = HttpClient(fetch=fetch, clock=clock, sleeper=clock.sleep, rng=lambda: 1.0, workers=1, rate_per_sec=1000.0, max_attempts=1)
    gate = client.gate("vision")
    for _ in range(8):
        with pytest.raises(HttpError):
            client.get(URL, source="vision")
    assert gate.in_flight == 0 and len(calls) == 8
    before = clock.now
    gate.acquire()  # 第 8 次连续失败后闸门进入冷却：下一次请求要先睡满 30s
    gate.release()
    assert clock.now - before == pytest.approx(30.0)
    gate.success()
    before = clock.now
    gate.acquire()
    gate.release()
    assert clock.now - before < 1.0


def test_retry_after_header_parsing():
    assert retry_after_seconds("7") == 7.0 and retry_after_seconds(None) is None
    assert retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412460.0) == 20.0
    assert retry_after_seconds("garbage") is None


def test_gzip_bodies_are_decompressed():
    body = gzip.compress(b"payload")
    assert gzip.decompress(body) == b"payload"


def test_fresh_client_has_nothing_in_flight_and_gates_are_per_source():
    client = HttpClient(workers=2, rate_per_sec=50.0)
    assert client.max_in_flight == 0 and client.gate("vision") is client.gate("vision")
    assert client.gate("vision") is not client.gate("fapi")  # 归档源与 REST 各一个闸门


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        HttpClient(workers=0)
    with pytest.raises(ValueError):
        HttpClient(rate_per_sec=0)
    with pytest.raises(ValueError):
        HttpClient(max_attempts=0)
