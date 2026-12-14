"""统一 HTTP 客户端：单数据源并发闸门（同一数据源同时最多 ``workers`` 路请求）+ 令牌桶限流 + 指数退避重试 + 熔断冷却。

* 每个线程对每个主机保持一条 keep-alive 连接（经 HTTP 代理时用 CONNECT 隧道）；实测 4 路 keep-alive 约 27 个归档 / 秒，
  每次新建连接的 ``urllib`` 只有约 17 个 / 秒。
* 可重试：连接层异常（SSL EOF / 超时 / 截断）与 HTTP 403 / 408 / 429 / 5xx；404 是确定结果（归档不存在），直接返回 ``None``。
* 退避：``base * 2^attempt`` 的 0.5 ~ 1.5 倍抖动，封顶 ``cap``；响应带 ``Retry-After`` 时取两者较大值。
* 熔断：同一数据源连续失败达到阈值时整体暂停一段时间（30 s 起、逐次翻倍，封顶 10 分钟），成功即复位。
"""
from __future__ import annotations

import gzip
import http.client
import json
import random
import ssl
import threading
import time
import zlib
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from datetime import timezone
from typing import Any, Callable
from urllib.parse import urlsplit

USER_AGENT = "crypto-xs-quant-data-ext/0.1 (+https://github.com/blueforst/trading)"
RETRYABLE_STATUS = frozenset({403, 408, 429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    """重试耗尽后的最后一次错误（``status`` 为 None 表示连接层异常）。"""

    def __init__(self, url: str, message: str, status: int | None = None, body: bytes = b"") -> None:
        super().__init__(f"{message}（{url}）")
        self.url, self.status, self.body = url, status, body

    @property
    def error_code(self) -> int | None:
        """REST 错误体 ``{"code": -1121, ...}`` 里的代码（不是 JSON 时为 ``None``）。"""
        try:
            payload = json.loads(self.body)
            return int(payload["code"]) if isinstance(payload, dict) and "code" in payload else None
        except (ValueError, TypeError):
            return None


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    headers: dict[str, str]  # 键统一小写


class SourceGate:
    """一个数据源的统一闸门：并发上限 + 令牌桶限流 + 熔断冷却。``clock`` / ``sleeper`` 供测试注入。"""

    def __init__(
        self, workers: int, rate_per_sec: float, *, breaker_threshold: int = 8, cool_down_sec: float = 30.0,
        cool_down_cap_sec: float = 600.0, clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if workers < 1:
            raise ValueError("workers 必须 >= 1")
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec 必须为正")
        self.workers, self.rate_per_sec = workers, float(rate_per_sec)
        self._sem = threading.BoundedSemaphore(workers)
        self._interval = 1.0 / float(rate_per_sec)
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self._in_flight = 0
        self._failures = 0
        self._paused_until = 0.0
        self._cool = cool_down_sec
        self._threshold, self._cool_down, self._cap = breaker_threshold, cool_down_sec, cool_down_cap_sec
        self._clock, self._sleeper = clock, sleeper

    def acquire(self) -> None:
        """先等熔断暂停结束并预约一个限流时隙，再占一个并发名额（两步都不在持有名额时睡眠）。"""
        while True:  # 1) 熔断暂停：睡到暂停结束再复查
            with self._lock:
                paused = self._paused_until - self._clock()
            if paused <= 0:
                break
            self._sleeper(paused)
        with self._lock:  # 2) 预约一个限流时隙（只预约这一次，睡到自己的时隙即可，不回头重新预约）
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        if slot > now:
            self._sleeper(slot - now)
        self._sem.acquire()  # 3) 占一个并发名额
        with self._lock:
            self._in_flight += 1

    def release(self) -> None:
        with self._lock:
            self._in_flight -= 1
        self._sem.release()

    def success(self) -> None:
        with self._lock:
            self._failures, self._cool = 0, self._cool_down

    def failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self._threshold:
                self._paused_until = max(self._paused_until, self._clock()) + self._cool
                self._cool = min(self._cap, self._cool * 2)

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight


def retry_after_seconds(value: str | None, now: float | None = None) -> float | None:
    """``Retry-After`` 响应头（秒数或 HTTP 日期）→ 秒；没有或解析不了返回 ``None``。"""
    if not value:
        return None
    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        at = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if at is None:
        return None
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    return max(0.0, at.timestamp() - (now if now is not None else time.time()))


class HttpClient:
    """带闸门的 GET 客户端。``fetch(parsed) -> Response`` 可注入（测试不联网）；缺省用每线程一条 keep-alive 的 ``https`` 连接。"""

    def __init__(
        self, *, proxy: str | None = None, timeout_sec: int = 60, workers: int = 4, rate_per_sec: float = 30.0,
        max_attempts: int = 6, backoff_base: float = 1.0, backoff_cap: float = 60.0,
        fetch: Callable[[Any], Response] | None = None, clock: Callable[[], float] = time.perf_counter,  # perf_counter 在 Windows 上也是高精度
        sleeper: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts 必须 >= 1")
        if int(workers) < 1 or float(rate_per_sec) <= 0:
            raise ValueError("workers 必须 >= 1 且 rate_per_sec 必须为正")
        self.proxy, self.timeout_sec = proxy, int(timeout_sec)
        self.workers, self.rate_per_sec = int(workers), float(rate_per_sec)
        self.max_attempts, self._base, self._cap = int(max_attempts), float(backoff_base), float(backoff_cap)
        self._fetch_override, self._clock, self._sleeper, self._rng = fetch, clock, sleeper, rng
        self._gates: dict[str, SourceGate] = {}
        self._gates_lock = threading.Lock()
        self._local = threading.local()
        self._context = ssl.create_default_context()

    # -- 闸门 ---------------------------------------------------------------------------
    def gate(self, source: str = "default", *, workers: int | None = None, rate_per_sec: float | None = None) -> SourceGate:
        with self._gates_lock:
            if source not in self._gates:
                self._gates[source] = SourceGate(
                    workers or self.workers, rate_per_sec or self.rate_per_sec, clock=self._clock, sleeper=self._sleeper
                )
            return self._gates[source]

    @property
    def max_in_flight(self) -> int:
        """任一数据源此刻在途请求数的最大值（资源红线：不得超过 ``workers``）。"""
        return max((gate.in_flight for gate in self._gates.values()), default=0)

    # -- 连接 ---------------------------------------------------------------------------
    def _connection(self, parsed: Any) -> http.client.HTTPSConnection:
        conns: dict[tuple[str, int], http.client.HTTPSConnection] = getattr(self._local, "conns", None) or {}
        self._local.conns = conns
        key = (parsed.hostname, parsed.port or 443)
        conn = conns.get(key)
        if conn is None:
            if self.proxy:
                proxy = urlsplit(self.proxy)
                conn = http.client.HTTPSConnection(proxy.hostname, proxy.port or 80, timeout=self.timeout_sec, context=self._context)
                conn.set_tunnel(key[0], key[1])
            else:
                conn = http.client.HTTPSConnection(key[0], key[1], timeout=self.timeout_sec, context=self._context)
            conns[key] = conn
        return conn

    def _drop(self, parsed: Any) -> None:
        conns: dict[Any, http.client.HTTPSConnection] = getattr(self._local, "conns", None) or {}
        key = (parsed.hostname, parsed.port or 443)
        conn = conns.pop(key, None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        for conn in (getattr(self._local, "conns", None) or {}).values():
            conn.close()
        self._local.conns = {}

    def _fetch_once(self, parsed: Any) -> Response:
        target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        try:
            conn = self._connection(parsed)
            conn.request("GET", target, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            fields = {k.lower(): v for k, v in resp.getheaders()}
        except Exception:
            self._drop(parsed)  # 连接已不可信：丢弃，下次重连
            raise
        if resp.will_close:
            self._drop(parsed)
        length = fields.get("content-length")
        if length is not None and len(body) != int(length):
            self._drop(parsed)
            raise OSError(f"响应被截断：收到 {len(body)} 字节，Content-Length 为 {length}")
        if fields.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        return Response(resp.status, body, fields)

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        delay = min(self._cap, self._base * (2**attempt))
        delay *= 0.5 + self._rng()  # 0.5 ~ 1.5 倍抖动
        wait = retry_after_seconds(retry_after)
        return min(2 * self._cap, max(delay, wait)) if wait is not None else delay

    # -- 请求 ---------------------------------------------------------------------------
    def get(self, url: str, *, source: str = "default") -> bytes | None:
        """GET：200 返回响应体，404 返回 ``None``（归档不存在是确定结果），其余按策略重试，耗尽后抛 :class:`HttpError`。"""
        error: HttpError | None = None
        for attempt in range(self.max_attempts):
            gate = self.gate(source)
            parsed = urlsplit(url)
            resp: Response | None = None
            gate.acquire()
            try:
                resp = (self._fetch_override or self._fetch_once)(parsed)
            except (OSError, http.client.HTTPException, ValueError, zlib.error) as e:  # 连接层异常 / 截断 / 解压失败
                error = HttpError(url, f"{type(e).__name__}: {e}")
                resp = None
            finally:
                gate.release()
            if resp is not None:
                if resp.status == 200:
                    gate.success()
                    return resp.body
                if resp.status == 404:
                    gate.success()
                    return None
                error = HttpError(url, f"HTTP {resp.status}", resp.status, resp.body)
                if resp.status not in RETRYABLE_STATUS:
                    break
            gate.failure()
            if attempt == self.max_attempts - 1:
                break
            self._sleeper(self._backoff(attempt, resp.headers.get("retry-after") if resp is not None else None))
        assert error is not None
        raise error

    def get_json(self, url: str, *, source: str = "default") -> Any:
        return json.loads(self.get(url, source=source))
