"""阶段十三-B：Q1_GUARD 只读前瞻模拟盘（docs/PHASE13B_PAPER_RUNNER_SPEC.md）。

一、安全边界：``src/paper/`` 与入口脚本的 AST / 正则扫描（零私钥、零鉴权头、零下单路径、接口白名单、导入白名单）；
二、冻结模型的封存校验：伪造清单（训练数据右端、标签右端、封存起点、冒烟标记、配置哈希、模型文件哈希）一律拒绝启动；
三、行情层：接口白名单、分页窗口、缓存合并、已入账小时冻结、就绪判定、合成面板 → 前瞻缓存的往返；
四、账本 B（分批被动 Maker 模拟）：保守成交、未成交转 Taker、紧急单、资金费结算例外、自有降杠杆、恒等式误差 <= 1e-10；
五、订单流重建：CTA / OI_Rev 持仓表逐段对账、未平仓段的浮动损益口径、降杠杆切割的算术；
六、哈希链日志：防篡改、只追加、重算变短即拒绝；
七、离线冒烟（零外网请求）与 ``--once`` 的幂等性、入口脚本的参数校验、运行器配置的 UTC 解释。
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import io
import json
import math
import re
import shutil
import socket
import subprocess
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.carry import backtester as cb
from src.config import FORWARD_SEALED_FROM, REPO_ROOT, UTC, load_config
from src.cta import backtester as ctb
from src.indep_ai import backtester as bt
from src.indep_ai import dataset as ds
from src.indep_ai import models_tree as tr
from src.indep_ai import universe as un
from src.joint import quad_pipeline as qd
from src.oi_rev import backtester as ob
from src.paper import market_feed as feed
from src.paper import model_freeze as freeze
from src.paper import reporter as rp
from src.paper import runner
from src.paper import shadow_ledger as sl

HOUR = timedelta(hours=1)
PAPER_DIR = REPO_ROOT / "src" / "paper"
ENTRY = REPO_ROOT / "scripts" / "run_paper_q1_guard.py"
CONFIG = REPO_ROOT / "configs" / "paper" / "paper_q1_guard.yaml"
X = "X/USDT:USDT"
T0 = datetime(2026, 12, 1, 0, tzinfo=UTC)


# ======================================================================================
# 一、安全边界（AST / 正则）
# ======================================================================================
PUBLIC_PATHS: frozenset[str] = frozenset({
    "/fapi/v1/klines", "/fapi/v1/markPriceKlines", "/api/v3/klines", "/fapi/v1/fundingRate", "/ticker/bookTicker",
    *(f"/futures/data/{name}" for name in (
        "openInterestHist", "takerlongshortRatio", "topLongShortAccountRatio", "topLongShortPositionRatio", "globalLongShortAccountRatio",
    )),
})
FORBIDDEN_TEXT: tuple[str, ...] = (
    "x-mbx-apikey", "api_key", "api_secret", "apisecret", "hmac", "signature=", "private_key", "privatekey", "listenkey", "ed25519",
    "userdatastream", "os.environ", "getenv", "keyring", ".pem", "subprocess", "os.system", "popen",
)
FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "requests", "ccxt", "websocket", "websockets", "aiohttp", "httpx", "boto3", "paramiko", "cryptography", "subprocess", "ctypes",
)
STDLIB_ALLOWED: frozenset[str] = frozenset({  # 顶层包名
    "__future__", "collections", "concurrent", "copy", "dataclasses", "datetime", "hashlib", "json", "math", "pathlib", "statistics", "threading", "time",
    "typing", "urllib",
})
SRC_ALLOWED: frozenset[str] = frozenset({
    "src.carry", "src.carry.spot_data", "src.carry.metrics", "src.carry.backtester", "src.config", "src.cta", "src.cta.backtester", "src.data.ingest",
    "src.data.panel_builder", "src.indep_ai", "src.indep_ai.universe", "src.indep_ai.dataset", "src.indep_ai.models_tree", "src.indep_ai.pipeline",
    "src.indep_ai.backtester", "src.joint", "src.joint.data_ext_adapter", "src.joint.quad_pipeline", "src.joint.quad_pillar", "src.oi_rev", "src.oi_rev.backtester",
    "src.oi_rev.metrics_data", *(f"src.paper.{name}" for name in ("market_feed", "model_freeze", "reporter", "runner", "shadow_ledger")),
})


def _sources() -> list[tuple[Path, str]]:
    files = sorted(PAPER_DIR.glob("*.py")) + [ENTRY]
    assert len(files) == 7, [path.name for path in files]  # 包里 6 个模块 + 入口脚本；新增模块自动进入本节的扫描
    return [(path, path.read_text(encoding="utf-8")) for path in files]


def test_the_package_has_exactly_the_four_spec_modules_plus_the_runner():
    assert sorted(path.name for path in PAPER_DIR.glob("*.py")) == [
        "__init__.py", "market_feed.py", "model_freeze.py", "reporter.py", "runner.py", "shadow_ledger.py",
    ]


@pytest.mark.parametrize("forbidden", FORBIDDEN_TEXT)
def test_no_private_key_auth_header_or_process_spawning_anywhere(forbidden: str):
    for path, text in _sources():
        assert forbidden not in text.lower(), f"{path.name} 里出现了被禁止的文本 {forbidden!r}"


def test_no_network_or_system_library_is_imported():
    for path, text in _sources():
        for node in ast.walk(ast.parse(text)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            )
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN_IMPORTS, f"{path.name} 导入了 {name}"


@pytest.mark.slow
def test_every_url_path_in_the_sources_is_on_the_public_read_only_whitelist():
    pattern = re.compile(r"""["'](/(?:fapi|api|sapi|papi|dapi|vapi|ticker|futures)/[^"'\s]*)["']""")
    for path, text in _sources():
        found = set(pattern.findall(text))
        assert found - {feed.DATA_ROOT} <= PUBLIC_PATHS, f"{path.name} 里出现了白名单之外的接口路径 {found - PUBLIC_PATHS}"
    assert set(feed.ALLOWED_PATHS) == PUBLIC_PATHS and len(PUBLIC_PATHS) == 10  # 白名单本身也锁死：只读行情 + bookTicker，没有任何交易 / 账户接口
    assert feed.ALLOWED_HOSTS == ("fapi.binance.com", "api.binance.com")
    for path in feed.ALLOWED_PATHS:  # 白名单里每一项都是 urlparse 意义下的 path（否则 get_json 会把合法请求当成白名单之外拒掉）
        assert path.startswith("/") and "://" not in path and urllib.parse.urlparse(f"https://fapi.binance.com{path}").path == path
    client = feed.RestClient(fetch=lambda url: b"[]")
    for base in feed.ALLOWED_HOSTS:
        for path in ("/ticker/bookTicker", *(f"/futures/data/{name}" for name in ("openInterestHist", "takerlongshortRatio"))):
            client.get_json(f"https://{base}{path}?symbol=BTCUSDT")


def test_relative_imports_stay_inside_the_shared_base_the_ai_line_and_the_joint_engine():
    for path in list(PAPER_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and node.names:
                assert all(alias.name.split(".")[0] in STDLIB_ALLOWED | {"polars", "numpy", "lightgbm"} for alias in node.names), path.name
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module.split(".")[0] in STDLIB_ALLOWED | {"polars", "numpy", "lightgbm"}, f"{path.name}: {node.module}"
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                module = node.module or ""
                if node.level == 2:
                    targets = [f"src.{module}"]
                else:
                    assert node.level == 1, f"{path.name}: 只允许相对导入到 src 这一层"
                    targets = [f"src.paper.{module}"] if module else [f"src.paper.{alias.name}" for alias in node.names]
                for target in targets:
                    assert target in SRC_ALLOWED, f"{path.name} 导入了 {target}（只允许共享底座、独立 AI 线与联合层引擎）"


def test_rest_client_refuses_anything_outside_the_whitelist():
    client = feed.RestClient(fetch=lambda url: b"[]")
    assert client.get_json("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT") == []
    for url in (
        "https://fapi.binance.com/fapi/v1/order", "https://api.binance.com/api/v3/order", "https://fapi.binance.com/fapi/v2/account",
        "https://fapi.binance.com/fapi/v2/positionRisk", "https://fapi.binance.com/sapi/v1/capital/withdraw/apply",
        "http://fapi.binance.com/fapi/v1/klines", "https://evil.example.com/fapi/v1/klines", "https://fapi.binance.com.evil.com/fapi/v1/klines",
    ):
        with pytest.raises(ValueError, match="白名单"):
            client.get_json(url)
    assert client.n_requests == 1


def test_rest_client_retries_transient_failures_with_backoff():
    calls: list[str] = []
    errors = iter([feed.urllib.error.HTTPError("u", 429, "slow", {"Retry-After": "3"}, None), TimeoutError("t")])

    def flaky(url: str) -> bytes:
        calls.append(url)
        error = next(errors, None)
        if error is not None:
            raise error
        return b'{"ok": 1}'

    sleeps: list[float] = []
    client = feed.RestClient(retries=2, fetch=flaky, sleep=sleeps.append, default_rate=1e9)
    assert client.get_json("https://fapi.binance.com/ticker/bookTicker") == {"ok": 1}
    assert len(calls) == 3 and [slept for slept in sleeps if slept > 1e-3] == [3.0, 2.0]  # Retry-After 优先，其次是指数退避
    fatal = feed.RestClient(retries=3, fetch=lambda url: (_ for _ in ()).throw(feed.urllib.error.HTTPError("u", 400, "bad", None, io.BytesIO(b"oops"))))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        fatal.get_json("https://fapi.binance.com/fapi/v1/klines")
    with pytest.raises(ValueError):
        feed.RestClient(workers=0)


def test_rest_client_retries_malformed_json_bodies_and_names_the_endpoint():
    """阶段十七-ENG S5：HTTP 200 但响应体不是 JSON（网关 / 代理的错误页、被截断的响应）按临时故障指数退避重试；重试用尽时抛带接口路径的
    ``RuntimeError``（以前 ``JSONDecodeError`` 直接穿透：不重试，``sync_forward`` 的 ``except RuntimeError`` 也接不住，定时任务只留下一段没有
    接口与标的上下文的回溯）。"""
    bodies = iter([b"<html>502 Bad Gateway</html>", b'{"ok": ', b'{"ok": 1}'])
    sleeps: list[float] = []
    client = feed.RestClient(retries=2, fetch=lambda url: next(bodies), sleep=sleeps.append, default_rate=1e9)
    assert client.get_json("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT") == {"ok": 1}
    assert client.n_requests == 3 and [slept for slept in sleeps if slept > 1e-3] == [1.0, 2.0]
    fatal = feed.RestClient(retries=1, fetch=lambda url: b"<html>maintenance</html>", sleep=sleeps.append, default_rate=1e9)
    with pytest.raises(RuntimeError, match=r"GET /fapi/v1/klines 失败：响应不是合法 JSON（.*maintenance") as caught:
        fatal.get_json("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT")
    assert fatal.n_requests == 2 and isinstance(caught.value.__cause__, ValueError)


# ======================================================================================
# 三、行情层
# ======================================================================================
def _perp(rows: list[tuple[datetime, float, float, float, float, float]], symbol: str = X) -> pl.DataFrame:
    """(timestamp, open, high, low, close, funding) → 行情查找用的永续面板（成交额 1.0：每根都是有效 K 线）。"""
    return pl.DataFrame({
        "timestamp": pl.Series([row[0] for row in rows], dtype=pl.Datetime("ms", "UTC")), "symbol": [symbol] * len(rows),
        **{name: [row[index] for row in rows] for index, name in enumerate(("open", "high", "low", "close", "funding_rate"), start=1)},
        "quote_volume": [1.0] * len(rows), "taker_buy_quote_volume": [0.5] * len(rows),
    })


def _spot(rows: list[tuple[datetime, float, float, float, float]], symbol: str = "X/USDT") -> pl.DataFrame:
    return pl.DataFrame({
        "timestamp": pl.Series([row[0] for row in rows], dtype=pl.Datetime("ms", "UTC")), "spot_symbol": [symbol] * len(rows),
        **{name: [row[index] for row in rows] for index, name in enumerate(("open", "high", "low", "close"), start=1)},
    })


def _kline_row(open_time: datetime, volume: float = 1.0) -> list:
    stamp = feed.to_ms(open_time)
    return [stamp, "100", "101", "99", "100.5", str(volume), stamp + feed.HOUR_MS - 1, "1200", 10, "6", "600", "0"]


def _five(symbol: str, start: datetime, hours: int, complete: int) -> pl.DataFrame:
    """``hours`` 个小时的 5 分钟样本：前 ``complete`` 个小时每个 12 个样本齐全，其后的小时各缺到只剩 3 个。"""
    rows = []
    for hour in range(hours):
        count = feed.SAMPLES_PER_HOUR if hour < complete else 3
        rows += [(symbol, start + HOUR * hour + timedelta(minutes=5 * k), 100.0 + k, 1.0, 1.0, 1.0, 1.0, 1.0) for k in range(count)]
    return pl.DataFrame(rows, schema=feed.FIVE_SCHEMA, orient="row")


def test_window_and_clock_helpers_refuse_naive_datetimes_and_a_start_before_the_seal():
    with pytest.raises(ValueError, match="带时区"):
        feed.Window(datetime(2026, 12, 1), T0 + 5 * HOUR, T0 + 6 * HOUR)
    with pytest.raises(ValueError, match="封存起点"):
        feed.Window(T0 - HOUR, T0 + 5 * HOUR, T0 + 6 * HOUR)
    with pytest.raises(ValueError, match="还没有任何"):
        feed.Window(T0 + 5 * HOUR, T0, T0 + 6 * HOUR)
    with pytest.raises(ValueError, match="now 不能早于"):
        feed.Window(T0, T0 + 5 * HOUR, T0 + 5 * HOUR)
    with pytest.raises(ValueError, match="已入账"):
        feed.Window(T0, T0 + 5 * HOUR, T0 + 6 * HOUR, frozen_until=T0 + 9 * HOUR)
    assert feed.Window(T0, T0 + 5 * HOUR, T0 + 6 * HOUR, frozen_until=T0 + 5 * HOUR).frozen_until == T0 + 5 * HOUR
    with pytest.raises(ValueError, match="带时区"):
        feed.to_ms(datetime(2026, 12, 1))
    with pytest.raises(ValueError, match="带时区"):
        feed.closed_hour_end(datetime(2026, 12, 14, 14, 31))
    assert feed.to_ms(T0) == int(T0.timestamp() * 1000)
    assert feed.to_ms(datetime(1970, 1, 1, 1, tzinfo=UTC)) == feed.HOUR_MS and feed.from_ms(feed.HOUR_MS + 123) == datetime(1970, 1, 1, 1, 0, 0, 123000, tzinfo=UTC)
    assert feed.closed_hour_end(datetime(2026, 12, 14, 14, 31, tzinfo=UTC)) == datetime(2026, 12, 14, 13, tzinfo=UTC)
    assert feed.month_starts(T0 + 40 * 24 * HOUR, T0 + 100 * 24 * HOUR) == [  # 2027-01-10 ~ 2027-03-11
        datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC), datetime(2027, 3, 1, tzinfo=UTC),
    ]


def test_paged_windows_never_exceed_limit_times_step_and_tile_the_window():
    seen: list[str] = []

    class Fake:
        n_requests = 0

        def get_json(self, url: str, *, group: str = "default") -> list:
            seen.append(url)
            return []

    end = T0 + 2000 * HOUR - timedelta(milliseconds=1)
    feed.paged(Fake(), feed.FAPI, feed.PERP_KLINES, {"symbol": "BTCUSDT"}, step_ms=feed.HOUR_MS, limit=1500, start_ms=feed.to_ms(T0), end_ms=feed.to_ms(end))
    assert len(seen) == 2
    pages = [dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query)) for url in seen]
    assert [int(page["limit"]) for page in pages] == [1500, 1500]
    assert int(pages[0]["endTime"]) == feed.to_ms(T0) + 1500 * feed.HOUR_MS - 1  # /futures/data/* 在窗口内记录多于 limit 时只返回最后 limit 条
    assert int(pages[1]["startTime"]) == int(pages[0]["endTime"]) + 1 and int(pages[1]["endTime"]) == feed.to_ms(end)


def test_raw_records_become_cache_tables_and_fresh_values_override_cached_ones():
    klines = feed.kline_rows([_kline_row(T0), _kline_row(T0 + HOUR, volume=0.0)])
    assert klines.columns == list(feed.RAW_SCHEMA) and klines["close"].to_list() == [100.5, 100.5]
    assert feed.kline_rows([]).height == 0
    funding = feed.funding_rows([{"fundingTime": feed.to_ms(T0 + 8 * HOUR) + 123, "fundingRate": "0.0001"}])
    assert funding["calc_time"][0] == T0 + 8 * HOUR + timedelta(milliseconds=123)
    merged = feed.merge_raw(klines.head(1), feed.kline_rows([_kline_row(T0), _kline_row(T0 + HOUR)]), "open_time", feed.RAW_SCHEMA)
    assert merged["open_time"].to_list() == [T0, T0 + HOUR] and merged.height == 2
    revised = feed.kline_rows([_kline_row(T0)])
    revised = revised.with_columns(pl.lit(99.0).alias("close"))
    assert feed.merge_raw(klines, revised, "open_time", feed.RAW_SCHEMA)["close"].to_list() == [99.0, 100.5]  # 后取回的覆盖
    assert feed.merge_raw(None, feed.kline_rows([]), "open_time", feed.RAW_SCHEMA).height == 0
    five_a = _five("A", T0, 2, 1).with_columns(pl.lit(5.0).alias("sum_open_interest"))
    five_b = five_a.with_columns(pl.lit(7.0).alias("sum_open_interest")).head(8)  # 新值只到前 8 个时刻
    merged = feed.merge_five(five_a, five_b)
    assert merged.columns == list(feed.FIVE_SCHEMA) and merged["symbol"].unique().to_list() == ["A"]  # 合并后 symbol 列不能丢
    assert merged["sum_open_interest"].to_list() == [7.0] * 8 + [5.0] * 7  # 15 行：新值覆盖前 8 个时刻
    assert feed.merge_five(five_a, five_b.head(0)).height == 15 and feed.merge_five(five_a.head(0), five_b).height == 8


def test_complete_metrics_hour_and_sync_cursor_freeze_everything_already_booked():
    five = _five("A", T0, 4, 2)  # T0、T0+1h 齐全；T0+2h、T0+3h 各只有 3 个样本
    assert feed.complete_metrics_hour(five) == T0 + HOUR and feed.complete_metrics_hour(five.head(0)) is None
    window = feed.Window(T0, T0 + 10 * HOUR, T0 + 11 * HOUR)
    assert feed.sync_cursor(klines := feed.kline_rows([_kline_row(T0 + hour * HOUR) for hour in range(4)]), "open_time", feed.HOUR_MS, window) == T0 + 4 * HOUR
    assert feed.sync_cursor(five, "create_time", feed.STEP_5M_MS, window) == T0 + 2 * HOUR
    frozen = feed.Window(T0, T0 + 10 * HOUR, T0 + 11 * HOUR, frozen_until=T0 + 5 * HOUR)
    assert feed.sync_cursor(klines, "open_time", feed.HOUR_MS, frozen) == T0 + 6 * HOUR  # 已入账到 T0+5h：从它的下一小时起续传
    assert feed.sync_cursor(five, "create_time", feed.STEP_5M_MS, frozen) == T0 + 6 * HOUR
    assert feed.sync_cursor(feed.kline_rows([]), "open_time", feed.HOUR_MS, frozen) == T0  # 新进入候选池的标的：整段补齐
    assert feed.sync_cursor(feed.kline_rows([_kline_row(T0 + hour * HOUR) for hour in range(11)]), "open_time", feed.HOUR_MS, frozen) == T0 + 11 * HOUR


def test_kline_and_funding_caches_become_panel_rows_with_causal_funding_and_zombie_rows_dropped():
    klines = feed.kline_rows([_kline_row(T0), _kline_row(T0 + HOUR, volume=0.0), _kline_row(T0 + 2 * HOUR, volume=0.0), _kline_row(T0 + 8 * HOUR)])
    marks = feed.mark_rows([[feed.to_ms(T0), "200", "201", "199", "100.6", "1", feed.to_ms(T0) + 3599999]])
    funding = feed.funding_rows([{"fundingTime": feed.to_ms(T0 + 8 * HOUR) + 123, "fundingRate": "0.0001"}])
    rows = feed.perp_panel_rows(X, klines, marks, funding, start=T0, end=T0 + 9 * HOUR)
    assert rows.columns == list(feed.PANEL_SCHEMA) and rows["timestamp"].to_list() == [T0, T0 + 8 * HOUR]
    assert rows["funding_rate"].to_list() == [0.0, 0.0001] and rows["mark_close"].to_list() == [100.6, None]  # 结算按 calc_time 向下取整挂小时
    with pytest.raises(ValueError, match="多条资金费结算"):
        feed.perp_panel_rows(X, klines, marks, feed.funding_rows([
            {"fundingTime": feed.to_ms(T0 + 8 * HOUR) + 123, "fundingRate": "0.0001"}, {"fundingTime": feed.to_ms(T0 + 8 * HOUR) + 456, "fundingRate": "0.0001"},
        ]), start=T0, end=T0 + 9 * HOUR)
    assert feed.perp_panel_rows(X, klines, marks, funding, start=T0 + 20 * HOUR, end=T0 + 21 * HOUR).height == 0


def test_hourly_metrics_aggregation_is_strictly_causal_and_waits_for_the_full_window():
    rows = []
    for hour in range(2):
        base = T0 + hour * HOUR
        rows += [("A", base, 100.0, 1.0, 2.0, 3.0, 4.0, 1.5), ("A", base + timedelta(minutes=5), 101.0, 1.0, 0.0, 3.0, 4.0, 2.5),  # 比率列 0 = 无效样本
                 ("A", base + timedelta(minutes=55), 102.0, 1.1, 2.2, None, 4.4, 3.5), ("A", base + HOUR, 999.0, 9.9, 9.9, 9.9, 9.9, 9.9)]  # (H+1):00 归下一小时
    five = pl.DataFrame(rows, schema=feed.FIVE_SCHEMA, orient="row")
    full = feed.aggregate_metrics_hourly(five, data_end=T0 + HOUR + timedelta(minutes=50))
    assert full["timestamp"].to_list() == [T0] and full["n_samples_5m"].to_list() == [3]  # 第二个小时的 H:55 晚于 data_end：窗口不完整，不出行
    assert full["oi_contracts"].to_list() == [102.0] and full["top_ls_pos_ratio"].to_list() == [3.0]  # 每列取最后一个有效值；0 与 None 跳过
    assert full["top_ls_acc_ratio"].to_list() == [2.2] and full["all_ls_acc_ratio"].to_list() == [4.4]
    assert full["taker_ls_vol_ratio"].to_list() == [2.5]  # taker 取有效值的均值：(1.5 + 3.5) / 2
    assert feed.aggregate_metrics_hourly(five.head(0), data_end=T0).height == 0


@pytest.mark.slow
def test_synthetic_panels_round_trip_through_the_forward_cache(tmp_path: Path):
    markets = qd.synthetic_markets(seed=3)
    start = markets.perp["timestamp"].max() - 71 * HOUR
    window = feed.Window(start, start + 47 * HOUR, start + 49 * HOUR, sealed_from=start)
    counts = feed.cache_from_frames(tmp_path, markets.perp, markets.spot, markets.metrics, window)
    inside = lambda frame: frame.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= window.last_closed))  # noqa: E731
    valid = inside(markets.perp).filter(un.is_valid_bar()).height  # 无效 K 线（占位行）在拆回面板时被剔除
    assert 0 < valid == counts["klines_perp"] == counts["klines_mark"] <= 40 * 48 and counts["klines_spot"] > 0
    assert counts["metrics_5m"] == 12 * inside(markets.metrics).height
    forward = feed.load_forward(tmp_path, window)
    keys = ["timestamp", "symbol"]
    assert_frame_equal(forward.perp.sort(keys), inside(markets.perp).filter(un.is_valid_bar()).select(forward.perp.columns).sort(keys), check_dtypes=False)
    spot_keys = ["timestamp", "spot_symbol"]
    assert_frame_equal(forward.spot.sort(spot_keys), inside(markets.spot).select(forward.spot.columns).sort(spot_keys), check_dtypes=False)
    positive = inside(markets.metrics).filter(pl.all_horizontal([pl.col(alias) > 0 for alias in feed.METRIC_ALIASES.values()]))
    assert positive.height > 0  # 12 份复制的样本聚合回原值（taker 均值只差浮点尾差）；列值不是正数的小时没有有效样本，不出行
    assert_frame_equal(
        forward.metrics.drop("n_samples_5m").sort(keys), positive.drop("n_samples_5m").select(forward.metrics.drop("n_samples_5m").columns).sort(keys),
        check_dtypes=False, rel_tol=1e-12, abs_tol=1e-15,
    )
    assert (forward.metrics["n_samples_5m"] == 12).all()
    assert forward.gaps["max_gap_hours"].max() >= 0 and forward.gaps.height == forward.perp["symbol"].n_unique()
    short = feed.load_forward(tmp_path, feed.Window(start + 10 * HOUR, start + 47 * HOUR, start + 49 * HOUR, sealed_from=start))
    assert short.perp["timestamp"].min() >= start + 10 * HOUR and short.perp.height < forward.perp.height  # 窗口外的缓存行不会被读出来


def _write_symbol_cache(cache: Path, vision: str, last_kline: datetime, complete_until: datetime | None) -> None:
    clock = T0 + 10 * HOUR
    feed.write_cache(cache / "klines_perp" / f"{vision}.parquet", feed.kline_rows([_kline_row(T0 + HOUR * k) for k in range(int((last_kline - T0) / HOUR) + 1)]))
    five = _five("A", T0, int((clock - T0) / HOUR) + 1, 0 if complete_until is None else int((complete_until - T0) / HOUR) + 1)
    feed.write_cache(cache / "metrics_5m" / f"{vision}.parquet", five.with_columns(pl.lit(vision).alias("symbol")))


def test_readiness_only_advances_past_hours_whose_data_has_arrived(tmp_path: Path):
    clock, cache = T0 + 10 * HOUR, tmp_path / "forward"
    _write_symbol_cache(cache, "AAAUSDT", clock, clock)  # 到齐
    _write_symbol_cache(cache, "BBBUSDT", clock - HOUR, clock)  # 最新一根 K 线还没出
    _write_symbol_cache(cache, "CCCUSDT", clock - 3 * HOUR, clock - 3 * HOUR)  # 停更 3 小时
    _write_symbol_cache(cache, "DDDUSDT", clock, None)  # K 线在走、metrics 一个小时都没齐：不参与
    feed.write_cache(cache / "klines_spot" / "AAAUSDT.parquet", feed.kline_rows([_kline_row(T0 + HOUR * k) for k in range(11)]))
    candidates = feed.Candidates(perp=("AAA/USDT:USDT", "BBB/USDT:USDT", "CCC/USDT:USDT", "DDD/USDT:USDT"), spot=("AAA/USDT",), month_start=T0)
    ready = feed.sync_readiness(tmp_path, candidates, feed.Window(T0, clock, clock + HOUR))
    assert ready.clock_end == clock and ready.last_closed == clock - HOUR and ready.lag_hours == 1.0
    assert [row["symbol"] for row in ready.stalled] == ["CCC/USDT:USDT"] and ready.stalled[0]["lag_hours"] == 3.0
    slow = feed.Candidates(perp=("CCC/USDT:USDT",), spot=(), month_start=T0)
    waiting = feed.sync_readiness(tmp_path, slow, feed.Window(T0, clock, clock + HOUR))
    assert waiting.last_closed == clock - 3 * HOUR and waiting.stalled == ()  # 所有序列都落后超过阈值：一个也不算停更，窗口整体等
    assert feed.sync_readiness(tmp_path, candidates, feed.Window(T0, clock, clock + HOUR), stale_hours=1.0).last_closed == clock - HOUR
    with pytest.raises(RuntimeError, match="无法回放"):
        feed.sync_readiness(tmp_path, feed.Candidates(perp=("ZZZ/USDT:USDT",), spot=(), month_start=T0), feed.Window(T0, clock, clock + HOUR))


_METRIC_PAYLOADS: dict[str, list[tuple[str, Any]]] = {  # 接口路径 → [(字段, 取值)]：taker 比率的时间戳比归档时标早 5 分钟（2026-12-14 实测）
    feed.DATA_ROOT + "openInterestHist": [("sumOpenInterest", lambda k: 1e6 + k), ("sumOpenInterestValue", lambda k: 50.0 * (1e6 + k))],
    feed.DATA_ROOT + "topLongShortAccountRatio": [("longShortRatio", lambda k: 2.0)],
    feed.DATA_ROOT + "topLongShortPositionRatio": [("longShortRatio", lambda k: 3.0)],
    feed.DATA_ROOT + "globalLongShortAccountRatio": [("longShortRatio", lambda k: 1.0)],
    feed.DATA_ROOT + "takerlongshortRatio": [("buySellRatio", lambda k: 1.0 + 0.01 * k)],
}


def _ceil_ms(value: int, step: int) -> int:
    return -(-value // step) * step


class _RestShaped:
    """REST 形状的假服务器（零外网）：按官方接口的记录格式应答——K 线 12 列字符串、标记价 K 线 7 列、资金费 ``{fundingTime, fundingRate}``、
    5 分钟 metrics ``{symbol, timestamp, <字段>}``（``openInterestHist`` 一个接口同时给持仓量与持仓额两个字段）。"""

    workers = 2

    def __init__(self) -> None:
        self.n_requests, self.paths = 0, []

    def get_json(self, url: str, *, group: str = "default") -> list[dict[str, Any]]:
        parsed = urllib.parse.urlparse(url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        self.n_requests, start, end = self.n_requests + 1, int(query["startTime"]), int(query["endTime"])
        self.paths.append(parsed.path)
        if parsed.path in (feed.PERP_KLINES, feed.SPOT_KLINES, feed.MARK_KLINES):
            rows = []
            for k, stamp in enumerate(range(_ceil_ms(start, feed.HOUR_MS), end + 1, feed.HOUR_MS)):
                if parsed.path == feed.MARK_KLINES:
                    rows.append([stamp, "99", "101", "99", f"{100 + k}", stamp + feed.HOUR_MS - 1, "0", 0, "0", "0", "0"])
                else:  # 官方 12 列：开盘时间、OHLC、成交量、收盘时间、成交额、笔数、主动买入量、主动买入额、忽略
                    rows.append([stamp, "99", "101", "99", f"{100 + k}", "12.5", stamp + feed.HOUR_MS - 1, "1250", 7, "6", "600"])
            return rows  # type: ignore[return-value]  # K 线接口返回的是列表的列表
        if parsed.path == feed.FUNDING:
            stamps = range(_ceil_ms(start, 8 * feed.HOUR_MS), end + 1, 8 * feed.HOUR_MS)
            return [{"symbol": query["symbol"], "fundingTime": stamp, "fundingRate": "0.0001"} for stamp in stamps]
        route = next((item for item in feed.METRIC_SOURCES.values() if item[0] == parsed.path), None)
        assert route is not None, parsed.path
        lag = feed.TAKER_LAG_MS if parsed.path == feed.METRIC_SOURCES[feed.TAKER][0] else 0
        rows = []
        for k, stamp in enumerate(range(_ceil_ms(start, feed.STEP_5M_MS), end + 1, feed.STEP_5M_MS)):
            row: dict[str, Any] = {"symbol": query["symbol"], "timestamp": stamp - lag}
            for field, value in _METRIC_PAYLOADS[parsed.path]:
                row[field] = f"{value(k)}"
            rows.append(row)
        return rows


def test_forward_sync_runs_offline_against_rest_shaped_payloads(tmp_path: Path):
    """2026-12-15 首次真实补齐在 ``series_rows`` 上崩溃（毫秒整数与 ``timedelta`` 相加）：整条 REST 解析路径必须在离线测试里走通。"""
    start = T0
    window = feed.Window(start, start + 6 * HOUR, start + 7 * HOUR)
    candidates = feed.Candidates(perp=("AAA/USDT:USDT",), spot=("AAA/USDT",), month_start=start)
    client = _RestShaped()
    summary = feed.sync_forward(client, tmp_path, candidates, window, log=lambda *_: None)
    assert summary["n_perp"] == 1 and summary["n_spot"] == 1 and summary["unavailable"] == [] and summary["n_marks_missing"] == 0
    assert summary["n_rows"] == {"n_klines": 14, "n_marks": 7, "n_funding": 1, "n_metrics": 84} and client.n_requests == 10
    five = feed.read_cache(tmp_path / "forward" / "metrics_5m" / "AAAUSDT.parquet", feed.FIVE_SCHEMA)
    assert five.height == 84 and five["symbol"].unique().to_list() == ["AAA/USDT:USDT"]
    assert five["sum_open_interest"].to_list() == [1e6 + k for k in range(84)] and five["sum_open_interest_value"].to_list() == [50.0 * (1e6 + k) for k in range(84)]
    assert five["count_toptrader_long_short_ratio"].unique().to_list() == [2.0] and five["count_long_short_ratio"].unique().to_list() == [1.0]
    assert five[feed.TAKER].head(1).to_list() == [None]  # 它的 REST 时间戳比归档时标早 5 分钟：第一个时标的那条落在取窗之前
    assert five[feed.TAKER].to_list()[1:] == pytest.approx([1.0 + 0.01 * k for k in range(1, 84)])  # 归档时标 s 上的值 = REST 时间戳 s − 5m 的那条
    assert feed.series_rows([{"timestamp": feed.to_ms(start), "buySellRatio": "1.5"}], "buySellRatio")["create_time"][0] == start
    shifted = feed.series_rows([{"timestamp": feed.to_ms(start), "buySellRatio": "1.5"}], "buySellRatio", lag_ms=feed.TAKER_LAG_MS)
    assert shifted["create_time"][0] == start + timedelta(minutes=5) and shifted["value"][0] == 1.5
    ready = feed.sync_readiness(tmp_path, candidates, window)
    assert ready.last_closed == start + 6 * HOUR and ready.stalled == ()
    forward = feed.load_forward(tmp_path, window)
    assert forward.perp.height == 7 and forward.perp["mark_close"].to_list() == [100.0 + k for k in range(7)]
    assert forward.perp["funding_rate"].to_list() == [0.0001] + [0.0] * 6
    assert forward.metrics.height == 7 and forward.metrics["n_samples_5m"].unique().to_list() == [12]
    assert forward.metrics["oi_contracts"].to_list() == [1e6 + 12 * (hour + 1) - 1 for hour in range(7)]
    assert forward.metrics["taker_ls_vol_ratio"].to_list() == pytest.approx(
        [sum(1.0 + 0.01 * k for k in range(1, 12)) / 11] + [sum(1.0 + 0.01 * k for k in range(12 * hour, 12 * (hour + 1))) / 12 for hour in range(1, 7)]
    )


class _BrokenSymbol(_RestShaped):
    """某个接口上每个请求都出同一种错的假服务器（``error`` 为空时是 HTTP 400 的「REST 不认」）。"""

    def __init__(self, path: str, error: BaseException | None) -> None:
        super().__init__()
        self.broken, self.error = path, error

    def get_json(self, url: str, *, group: str = "default") -> list[dict[str, Any]]:
        if urllib.parse.urlparse(url).path == self.broken:
            if self.error is None:
                raise RuntimeError("GET /fapi/v1/klines 失败：HTTP 400 b'Invalid symbol'")
            raise self.error
        return super().get_json(url, group=group)


def test_forward_sync_names_the_symbol_before_it_aborts_and_still_registers_unavailable_symbols(tmp_path: Path):
    """阶段十七-ENG S5：同步失败终止运行前，日志里留下出错的标的与异常类型（任何异常类型都留）；REST 不认的标的照旧登记为 ``unavailable``。"""
    start = T0
    window = feed.Window(start, start + 6 * HOUR, start + 7 * HOUR)
    candidates = feed.Candidates(perp=("AAA/USDT:USDT", "BBB/USDT:USDT"), spot=("AAA/USDT", "BBB/USDT"), month_start=start)
    lines: list[str] = []
    with pytest.raises(RuntimeError, match="响应不是合法 JSON"):
        feed.sync_forward(_BrokenSymbol(feed.PERP_KLINES, RuntimeError("GET /fapi/v1/klines 失败：响应不是合法 JSON（Expecting value）")), tmp_path, candidates, window, log=lines.append)
    assert len(lines) == 1 and lines[0].startswith(
        "[feed] AAA/USDT:USDT（AAAUSDT）同步失败（RuntimeError），本次运行终止、没有追加任何小时：GET /fapi/v1/klines 失败：响应不是合法 JSON"
    )
    lines.clear()
    with pytest.raises(KeyError, match="boom"):  # 不是 RuntimeError 的异常同样先留日志再原样抛出
        feed.sync_forward(_BrokenSymbol(feed.MARK_KLINES, KeyError("boom")), tmp_path, candidates, window, log=lines.append)
    assert len(lines) == 1 and lines[0].startswith("[feed] AAA/USDT:USDT（AAAUSDT）同步失败（KeyError），本次运行终止、没有追加任何小时：'boom'")
    lines.clear()
    # 前两次失败时线程池里其余标的照旧跑完（缓存已写），换一个空目录让现货 K 线真的发请求
    summary = feed.sync_forward(_BrokenSymbol(feed.SPOT_KLINES, None), tmp_path / "fresh", candidates, window, log=lines.append)
    assert len(summary["unavailable"]) == 2 and not any("同步失败" in line for line in lines)


def test_forward_candidates_and_snapshot_helpers(tmp_path: Path):
    stamps = [T0 + HOUR * k for k in range(24 * 200)]
    panel = pl.concat([_perp([(stamp, 100.0, 101.0, 99.0, 100.0, 0.0) for stamp in stamps], symbol=f"S{index:02d}/USDT:USDT") for index in range(6)])
    candidates = feed.forward_candidates(panel, ["S00/USDT", "S01/USDT"], month_start=T0 + 24 * 199 * HOUR, min_adv_usd=1.0, top_n=3, listing_slack_bars=1440)
    assert candidates.month_start == T0 + 24 * 199 * HOUR and len(candidates.perp) == 3 and candidates.spot == ("S00/USDT", "S01/USDT")
    with pytest.raises(ValueError, match="没有"):
        feed.forward_candidates(panel.head(0), [], month_start=T0, min_adv_usd=1.0, top_n=3)
    path = tmp_path / "snaps.jsonl"
    books = {"perp": {"A/USDT:USDT": {"bidPrice": "1.0", "bidQty": "2", "askPrice": "1.1", "askQty": "3", "exchange_ts_utc": None}}, "spot": {}}
    assert feed.append_snapshots(path, T0 + timedelta(minutes=1), books, {"perp": ["A/USDT:USDT", "B/USDT:USDT"], "spot": ["A/USDT"]}) == 1
    assert feed.append_snapshots(path, T0 + timedelta(minutes=31), books, {"perp": ["A/USDT:USDT"]}) == 0  # 同一执行小时不重复写
    assert feed.append_snapshots(path, T0 + HOUR + timedelta(minutes=1), books, {"perp": ["A/USDT:USDT"]}) == 1
    snapshots = feed.load_snapshots(path)
    assert [row["ts_utc"][:16] for row in snapshots] == [(T0 + timedelta(minutes=1)).isoformat()[:16], (T0 + HOUR + timedelta(minutes=1)).isoformat()[:16]]
    assert feed.limit_lookup(snapshots, "perp", "A/USDT:USDT", T0)["ts_utc"] == "2026-12-01T00:01:00.000+00:00"
    assert feed.limit_lookup(snapshots, "perp", "A/USDT:USDT", T0 + 5 * HOUR) is None and feed.limit_lookup(snapshots, "spot", "A/USDT:USDT", T0) is None
    stats = rp.book_ticker_stats(snapshots)
    assert stats["sampled_at_utc"] == snapshots[-1]["ts_utc"] and stats["perp"]["n"] == 1
    assert stats["perp"]["spread_bps"] == {"median": (1.1 - 1.0) / 2.1 * 2e4, "min": (1.1 - 1.0) / 2.1 * 2e4, "max": (1.1 - 1.0) / 2.1 * 2e4}
    assert stats["perp"]["top_depth_usdt"]["median"] == pytest.approx(2.0) and rp.book_ticker_stats([]) == {}


# ======================================================================================
# 七（上）、运行器配置与入口脚本的参数校验
# ======================================================================================
def test_paper_config_times_are_interpreted_as_utc_and_paths_stay_inside_the_repo():
    params = runner.load_paper_params()
    assert params.forward_start == FORWARD_SEALED_FROM == datetime(2026, 12, 1, tzinfo=UTC)  # 本机是 UTC+8：按本机时区解释会变成 11-30 16:00
    assert params.warmup_start == datetime(2026, 1, 1, tzinfo=UTC) and params.warmup_start < params.forward_start
    assert params.base_config == REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml" == REPO_ROOT / freeze.SOURCE_CONFIG
    assert params.home == REPO_ROOT / "outputs" / "paper_q1_guard" and params.reports_dir == REPO_ROOT / "reports" / "paper"
    assert (params.initial_equity_usd, params.proxy, params.workers, params.candidate_top_n) == (10000.0, None, 4, 80)
    assert (params.alert_max_leverage, params.alert_min_margin_ratio, params.alert_max_gap_hours, params.alert_max_clock_skew) == (2.2, 0.35, 2.0, 120.0)


def test_paper_config_rejects_unknown_keys_and_a_window_that_breaks_the_seal(tmp_path: Path):
    text = CONFIG.read_text(encoding="utf-8")

    def load(replacements: tuple[tuple[str, str], ...]) -> Path:
        body = text
        for old, new in replacements:
            assert old in body, old
            body = body.replace(old, new)
        path = tmp_path / "paper.yaml"
        path.write_text(body, encoding="utf-8", newline="\n")
        return path

    with pytest.raises(ValueError, match="未约定的键"):
        runner.load_paper_params(load([("  data_ext: data_ext", "  data_ext: data_ext\n  extra: 1")]))
    with pytest.raises(ValueError, match="未约定的键"):
        runner.load_paper_params(load([("    max_clock_skew_sec: 120", "    max_clock_skew_sec: 120\n    extra: 1")]))
    with pytest.raises(ValueError, match="早于实盘前瞻封存起点"):
        runner.load_paper_params(load([('forward_start: "2026-12-01 00:00:00"', 'forward_start: "2026-11-30 00:00:00"')]))
    with pytest.raises(ValueError, match="warmup_start 早于 forward_start"):
        runner.load_paper_params(load([('warmup_start: "2026-01-01 00:00:00"', 'warmup_start: "2027-01-01 00:00:00"')]))
    with pytest.raises(ValueError, match="未约定的键"):
        runner.load_paper_params(load([("alerts:", "alerting:")]))
    shifted = runner.load_paper_params(load([('forward_start: "2026-12-01 00:00:00"', 'forward_start: "2026-12-01 08:00:00+08:00"')]))
    assert shifted.forward_start == FORWARD_SEALED_FROM  # 带偏移的写法先换算成 UTC 再比较


def _entry():
    spec = importlib.util.spec_from_file_location("run_paper_q1_guard", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entry_script_rejects_meaningless_flag_combinations(capsys):
    entry = _entry()
    for argv in (
        [], ["--live-bookticker"], ["--proxy", "http://127.0.0.1:7897"], ["--smoke-test", "--once"], ["--smoke-test", "--freeze-models"],
        ["--smoke-test", "--catchup-from", "2026-12-01"], ["--smoke-test", "--live-bookticker"], ["--live-bookticker", "--freeze-models"],
        ["--smoke-test", "--replay-booked"], ["--replay-booked", "--live-bookticker"], ["--replay-booked", "--once"],
        ["--replay-booked", "--freeze-models"], ["--replay-booked", "--catchup-from", "2026-12-01"],
    ):
        with pytest.raises(SystemExit) as raised:
            entry.main(argv)
        assert raised.value.code == 2
    capsys.readouterr()


def test_entry_script_smoke_path_reports_to_the_console_and_never_writes_reports(monkeypatch, tmp_path: Path, capsys):
    entry = _entry()
    monkeypatch.setattr(entry, "REPO_ROOT", tmp_path)
    seen: dict[str, Any] = {}

    def fake_run_smoke(params: Any, workspace: Path, *, log: Any) -> dict[str, Any]:
        seen["workspace"] = workspace
        return {
            "smoke": True, "window": {"scale": 10000.0, "forward_start": "a", "last_closed": "b", "n_hours": 3}, "alerts": [],
            "strategy": {"ledger": "nowhere/ledger.jsonl"}, "ledger_log": {"n_records": 3, "n_appended": 3},
            "accounts": {"g1": {"taker": {"equity_end": 10001.0, "total_return": 0.0001}, "maker": {"equity_end": 10002.0}, "net_effect_usdt": 1.0}},
        }

    monkeypatch.setattr(entry.runner, "run_smoke", fake_run_smoke)
    assert entry.main(["--smoke-test"]) == 0
    out = capsys.readouterr().out
    assert Path(seen["workspace"]).is_dir() and Path(seen["workspace"]).parent == tmp_path / "outputs" / "_smoke_paper"
    assert "冒烟工作区" in out and "Taker 基准期末权益 10,001.00 USDT" in out and "告警 0 条" in out and "汇总已写入" not in out
    assert not (tmp_path / "reports").exists()


# ======================================================================================
# 四、账本 B：分批被动 Maker 模拟
# ======================================================================================
FEES = sl.Fees(perp_taker=0.0008, spot_taker=0.0010, perp_maker=0.0003, spot_maker=0.00075)
NO_GUARD = sl.Guard(trigger_leverage=1e9, target_leverage=1.0, margin_ratio_floor=-1.0)


def _order(
    hour: int, *, side: int = 1, qty: float = 0.002, price: float = 100.0, leg: str = "cta", market: str = sl.PERP, symbol: str = X,
    kind: str = "open", emergency: bool = False, rank: int = 2,
) -> sl.Order:
    return sl.Order(T0 + hour * HOUR, leg, market, symbol, side, qty, price, kind, emergency, rank)


def _bars(rows: list[tuple[int, float, float, float, float, float]]) -> sl.Bars:
    """(hour, open, high, low, close, funding) → 只有 X 一个永续合约的行情。"""
    return sl.Bars(_perp([(T0 + row[0] * HOUR, *row[1:]) for row in rows]), _spot([]))


def test_bar_lookups_return_exactly_the_row_at_that_hour_whatever_the_dtype_or_the_machine_zone():
    rows = [(T0 + k * HOUR, 100.0 + k, 101.0 + k, 99.0 + k, 100.5 + k, 0.0001 * (k % 2)) for k in range(12) if k != 2]  # 第 2 小时缺线
    spot = [(T0 + k * HOUR, 2.0 + k, 2.2 + k, 1.8 + k, 2.1 + k) for k in range(3)]
    for unit in ("ms", "us", "ns"):
        bars = sl.Bars(_perp(rows).with_columns(pl.col("timestamp").cast(pl.Datetime(unit, "UTC"))), _spot(spot))
        for k in range(12):  # 本机是 UTC+8：时刻若被按本机时区解释，取到的会是 8 小时前的那一根（前 8 个小时直接取不到）
            if k == 2:
                assert bars.bar(sl.PERP, X, T0 + 2 * HOUR) is None and bars.funding(X, T0 + 2 * HOUR) is None
                continue
            assert bars.bar(sl.PERP, X, T0 + k * HOUR) == (100.0 + k, 101.0 + k, 99.0 + k, 100.5 + k)
            assert bars.funding(X, T0 + k * HOUR) == pytest.approx(0.0001 * (k % 2))
        assert bars.last_close_before(sl.PERP, X, T0 + 2 * HOUR) == 101.5 and bars.last_close_before(sl.PERP, X, T0) is None
        assert bars.bar(sl.SPOT, "X/USDT", T0 + HOUR) == (3.0, 3.2, 2.8, 3.1)
    bars = sl.Bars(_perp(rows), _spot(spot))
    assert bars.bar(sl.PERP, "Y/USDT:USDT", T0) is None and bars.bar(sl.SPOT, "X/USDT", T0 + 9 * HOUR) is None
    assert bars.funding(X, T0 + 4 * HOUR) == 0.0
    with pytest.raises(ValueError, match="带时区"):
        bars.bar(sl.PERP, X, datetime(2026, 12, 1))
    with pytest.raises(ValueError, match="带时区"):
        bars.last_close_before(sl.PERP, X, datetime(2026, 12, 1))
    zombie = _perp(rows).with_columns(pl.when(pl.int_range(pl.len()) % 3 == 0).then(0.0).otherwise(pl.col("open")).alias("open"))
    assert sl.Bars(zombie, _spot(spot)).bar(sl.PERP, X, T0) is None and sl.Bars(zombie, _spot(spot)).bar(sl.PERP, X, T0 + HOUR) is not None


def test_a_resting_order_fills_as_maker_only_when_price_trades_strictly_through_it():
    shadow = sl.simulate([_order(0)], _bars([(0, 100.0, 101.0, 100.0, 100.5, 0.0)]), start=T0, end=T0, fees=FEES, guard=NO_GUARD)
    fill = shadow.fills.row(0, named=True)
    assert fill["how"] == "taker_fallback" and fill["price"] == 100.5 and fill["rate"] == 0.0008 and fill["price_a"] == 100.0  # low == 挂单价：不算穿透
    assert (shadow.stats["n_orders"], shadow.stats["n_maker"], shadow.stats["n_fallback"], shadow.stats["n_emergency"]) == (1, 0, 1, 0)
    assert shadow.stats["chase_cost"] == pytest.approx(0.002 * 0.5) and shadow.stats["price_effect"] == pytest.approx(-0.001)
    assert shadow.stats["fee_saved"] == 0.0 and shadow.ledger["equity"][0] == pytest.approx(1.0 - 0.002 * 100.5 * 0.0008)
    assert shadow.stats["identity_error"] <= 1e-10
    maker = sl.simulate([_order(0)], _bars([(0, 100.0, 101.0, 99.5, 100.5, 0.0)]), start=T0, end=T0, fees=FEES, guard=NO_GUARD)
    assert maker.fills.row(0, named=True)["how"] == "maker" and maker.fills["fee"].to_list() == [pytest.approx(0.002 * 100.0 * 0.0003)]
    assert maker.stats["n_maker"] == 1 and maker.stats["fee_saved"] == pytest.approx(0.2 * 0.0005)
    assert maker.ledger["equity"][0] == pytest.approx(1.0 - 0.00006 + 0.002 * 0.5) and maker.stats["identity_error"] <= 1e-10
    sell = sl.simulate([_order(0, side=-1)], _bars([(0, 100.0, 100.0, 99.0, 99.5, 0.0)]), start=T0, end=T0, fees=FEES, guard=NO_GUARD)
    assert sell.fills.row(0, named=True)["how"] == "taker_fallback" and sell.fills["price"].to_list() == [99.5]  # high == 挂单价：不算穿透
    touched = sl.simulate([_order(0, side=-1)], _bars([(0, 100.0, 100.5, 99.0, 99.5, 0.0)]), start=T0, end=T0, fees=FEES, guard=NO_GUARD)
    assert touched.fills.row(0, named=True)["how"] == "maker" and touched.stats["price_effect"] == 0.0 and touched.stats["fee_saved"] == pytest.approx(0.2 * 0.0005)


def test_emergency_orders_are_always_taker_at_the_baseline_price_and_live_quotes_set_the_resting_price():
    bars = _bars([(0, 100.0, 101.0, 98.0, 99.0, 0.0)])  # 即使行情深度穿透挂单价
    shadow = sl.simulate([_order(0, emergency=True, price=97.0, kind="stop", rank=1)], bars, start=T0, end=T0, fees=FEES, guard=NO_GUARD)
    assert shadow.fills.row(0, named=True)["how"] == "taker_emergency" and shadow.fills["price"].to_list() == [97.0]
    assert shadow.fills["fee"].to_list() == [pytest.approx(0.002 * 97.0 * 0.0008)] and shadow.stats["n_emergency"] == 1 and shadow.stats["fee_saved"] == 0.0
    quoted = sl.simulate([_order(0)], _bars([(0, 100.0, 101.0, 99.5, 100.5, 0.0)]), start=T0, end=T0, fees=FEES, guard=NO_GUARD, limit=lambda order: (99.0, "book"))
    assert quoted.fills.row(0, named=True)["how"] == "taker_fallback" and quoted.fills["price"].to_list() == [100.5]  # 买一 99.0 没被穿透
    hit = sl.simulate([_order(0)], _bars([(0, 100.0, 101.0, 98.5, 100.5, 0.0)]), start=T0, end=T0, fees=FEES, guard=NO_GUARD, limit=lambda order: (99.0, "book"))
    assert hit.fills.row(0, named=True)["how"] == "maker:book" and hit.fills["price"].to_list() == [99.0]
    assert hit.stats["price_effect"] == pytest.approx(0.002 * (100.0 - 99.0)) and hit.stats["identity_error"] <= 1e-10


def test_funding_settles_on_positions_held_at_the_end_of_the_hour_except_carry_pairs_opened_that_hour():
    bars = _bars([(0, 100.0, 101.0, 99.5, 101.0, 0.001), (1, 101.0, 102.0, 100.0, 102.0, 0.001), (2, 102.0, 103.0, 101.0, 102.0, 0.0)])
    cta = sl.simulate([_order(0)], bars, start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=NO_GUARD)
    assert cta.ledger["funding_pnl"].to_list() == [pytest.approx(-0.002 * 101.0 * 0.001), pytest.approx(-0.002 * 102.0 * 0.001), 0.0]
    assert cta.ledger["funding_pnl"].to_list()[0] == pytest.approx(-0.002 * 101.0 * 0.001)  # CTA / OI_Rev / AI：本小时开盘建仓的仓位也计当小时结算
    carry = sl.simulate([_order(0, leg="carry")], bars, start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=NO_GUARD)
    assert carry.ledger["funding_pnl"].to_list() == [0.0, pytest.approx(-0.002 * 102.0 * 0.001), 0.0]  # Carry 引擎：开盘才建仓的配对不计当小时结算
    short = sl.simulate([_order(0, side=-1, leg="ai")], bars, start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=NO_GUARD)
    assert short.ledger["funding_pnl"].to_list()[1] == pytest.approx(0.002 * 102.0 * 0.001)
    closing = sl.simulate([_order(0), _order(1, side=-1, kind="exit", rank=1)], bars, start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=NO_GUARD)
    assert closing.ledger["funding_pnl"].to_list() == [pytest.approx(-0.002 * 101.0 * 0.001), 0.0, 0.0]  # 结算小时开盘就平掉：先成交后结算，不计
    for book in (cta, carry, short, closing):
        assert book.stats["identity_error"] <= 1e-10


def test_spot_legs_move_real_cash_and_the_shadow_book_cuts_its_own_leverage_only_when_the_baseline_did_not():
    spot = sl.Bars(_perp([]), _spot([(T0, 2.0, 2.2, 1.8, 2.1), (T0 + HOUR, 2.1, 2.3, 2.0, 2.2)]))
    order = _order(0, qty=0.5, price=2.0, leg="carry", market=sl.SPOT, symbol="X/USDT")
    shadow = sl.simulate([order], spot, start=T0, end=T0 + HOUR, fees=FEES, guard=NO_GUARD)
    fee = 0.5 * 2.0 * 0.00075
    assert shadow.fills["how"].to_list() == ["maker"] and shadow.ledger["cash"].to_list() == [pytest.approx(-fee)] * 2
    assert shadow.ledger["spot_mv"].to_list() == [pytest.approx(1.05), pytest.approx(1.1)] and shadow.ledger["carry_spot_mv"].to_list() == [pytest.approx(1.05), pytest.approx(1.1)]
    assert shadow.ledger["equity"].to_list() == [pytest.approx(1.0 - fee + 0.05), pytest.approx(1.0 - fee + 0.1)] and shadow.stats["identity_error"] <= 1e-10
    guard = sl.Guard(trigger_leverage=1.5, target_leverage=1.0, margin_ratio_floor=-1.0)
    bars = _bars([(0, 100.0, 101.0, 99.5, 100.0, 0.0), (1, 100.0, 101.0, 99.5, 100.0, 0.0), (2, 100.0, 101.0, 99.5, 100.0, 0.0)])
    big = [_order(0, qty=0.03)]  # 名义 3.0：盘后杠杆 3× 超过 1.5×
    own = sl.simulate(big, bars, start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=guard)
    cut = own.fills.filter(pl.col("how") == "own_deleverage")
    assert own.stats["n_own_deleverage"] == 1 and cut["time"].to_list() == [T0 + HOUR] and cut["rate"].to_list() == [0.0008]
    assert cut["emergency"].to_list() == [True] and cut["qty"][0] == pytest.approx(0.03 * (1.0 - 1.0 / 3.0), rel=1e-3)  # 减到 1.0×：f = Futures / Gross
    assert own.ledger["leverage"].to_list()[2] == pytest.approx(1.0, rel=1e-2) and own.stats["identity_error"] <= 1e-10
    both = sl.simulate(big + [_order(1, side=-1, qty=0.02, kind="deleverage", emergency=True, rank=0)], bars, start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=guard)
    assert both.stats["n_own_deleverage"] == 0  # 账本 A 在同一小时自己降了杠杆：两边数量相同，B 不再重复减
    for bad in ({"initial_equity": 0.0}, {"initial_equity": -1.0}):
        with pytest.raises(ValueError):
            sl.simulate([_order(0)], bars, start=T0, end=T0, fees=FEES, guard=guard, **bad)
    with pytest.raises(ValueError):
        sl.simulate([_order(0)], bars, start=T0, end=T0 - HOUR, fees=FEES, guard=guard)
    with pytest.raises(ValueError, match="之外"):
        sl.simulate([_order(5)], bars, start=T0, end=T0, fees=FEES, guard=guard)
    with pytest.raises(RuntimeError, match="没有这一小时的 K 线"):
        sl.simulate([_order(2)], _bars([(0, 100.0, 101.0, 99.5, 100.0, 0.0), (1, 100.0, 101.0, 99.5, 100.0, 0.0)]), start=T0, end=T0 + 2 * HOUR, fees=FEES, guard=NO_GUARD)  # 非紧急单却落在缺线的小时
    cfg = load_config(REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml")
    assert sl.fees_from(qd.load_quad_params(cfg).tri.carry.cost) == FEES


# ======================================================================================
# 五、订单流重建（CTA / OI_Rev 的持仓表 → 逐笔成交）与账本 A 的期末持仓
# ======================================================================================
def _px(hour: int) -> float:
    return 100.0 + 5.0 * hour


def _price_bars(missing: int = 4) -> sl.Bars:
    return _bars([(k, _px(k), _px(k) + 1.0, _px(k) - 1.0, _px(k) + 0.5, 0.0) for k in range(10) if k != missing])


def _trade(**changes: Any) -> dict[str, Any]:
    row = {
        "symbol": X, "side": "long", "entry_time": T0 + HOUR, "exit_time": T0 + 6 * HOUR, "qty": 0.01, "entry_price": 105.0, "exit_price": 130.0,
        "exit_reason": "exit", "is_open": False, "price_pnl": 0.0, "fee_exit": 0.0, "partial_tp_hit": False,
    }
    return {**row, **changes}


TRADE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "side": pl.String, "entry_time": pl.Datetime("ms", "UTC"), "exit_time": pl.Datetime("ms", "UTC"), "qty": pl.Float64,
    "entry_price": pl.Float64, "exit_price": pl.Float64, "exit_reason": pl.String, "is_open": pl.Boolean, "price_pnl": pl.Float64,
    "fee_exit": pl.Float64, "partial_tp_hit": pl.Boolean,
}


def _trades(*rows: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=TRADE_SCHEMA)


def test_position_cuts_are_pure_arithmetic_and_respect_the_entry_and_exit_boundaries():
    trades = _trades(_trade(), _trade(symbol="Y/USDT:USDT", entry_time=T0 + 3 * HOUR, qty=0.02, exit_time=T0 + 3 * HOUR + timedelta(minutes=30)))
    events = [{"time": T0 + 3 * HOUR, "factor": 0.5}, {"time": T0 + 5 * HOUR, "factor": 0.5}, {"time": T0 + 9 * HOUR, "factor": 0.0}]
    cuts = sl.position_cuts(trades, events)
    assert cuts == {(X, T0 + HOUR): [(T0 + 3 * HOUR, 0.005), (T0 + 5 * HOUR, 0.0025)]}  # 这一刻才开仓的不在内、此前已平掉的不在内、平仓之后的不在内
    assert sl.position_cuts(trades, []) == {} and sl.position_cuts(_trades().head(0), events) == {}


def test_position_orders_reconcile_with_the_engine_trade_table_including_deleverage_cuts():
    bars, events = _price_bars(), [{"time": T0 + 3 * HOUR, "factor": 0.5}]
    cut_pnl, cut_fee = 0.005 * (115.0 - 105.0), 0.005 * 115.0 * 0.0008  # 降杠杆按 Taker 费率
    exit_pnl, exit_fee = 0.005 * (130.0 - 105.0), 0.005 * 130.0 * 0.0004
    trades = _trades(_trade(price_pnl=cut_pnl + exit_pnl, fee_exit=cut_fee + exit_fee))
    orders = sl._position_orders("cta", trades, ctb.URGENT_EXITS, events, bars, fee=0.0004, fee_taker=0.0008)
    assert [(order.time, order.side, order.qty, order.price, order.kind, order.emergency, order.rank) for order in orders] == [
        (T0 + 3 * HOUR, -1, 0.005, 115.0, sl.DELEVERAGE, True, 0), (T0 + 6 * HOUR, -1, 0.005, 130.0, "exit", False, 1),
        (T0 + HOUR, 1, 0.01, 105.0, "open", False, 2),
    ]
    stop = sl._position_orders(
        "cta", _trades(_trade(exit_reason=ctb.EXIT_STOP, price_pnl=cut_pnl + exit_pnl, fee_exit=cut_fee + 0.005 * 130.0 * 0.0008)), ctb.URGENT_EXITS,
        events, bars, fee=0.0004, fee_taker=0.0008,
    )
    assert [(order.kind, order.emergency) for order in stop][:2] == [(sl.DELEVERAGE, True), (ctb.EXIT_STOP, True)]
    floating = 0.005 * (_px(8) + 0.5 - 105.0)  # 未平仓段：引擎把 price_pnl 记成剩余数量按最新价的浮动损益，fee_exit 只有切割的费用
    open_orders = sl._position_orders(
        "oi", _trades(_trade(is_open=True, exit_reason="open", exit_time=T0 + 10 * HOUR, exit_price=_px(8) + 0.5, price_pnl=cut_pnl + floating, fee_exit=cut_fee)),
        ob.URGENT_EXITS, events, bars, fee=0.0004, fee_taker=0.0008,
    )
    assert [order.kind for order in open_orders] == ["deleverage", "open"]
    stale_cut = 0.005 * (_px(3) + 0.5 - 105.0)  # 降杠杆落在缺线的小时：按之前最后一根有效收盘价成交
    stale_price = sl._position_orders(
        "cta", _trades(_trade(price_pnl=stale_cut + exit_pnl, fee_exit=0.005 * (_px(3) + 0.5) * 0.0008 + exit_fee)), ctb.URGENT_EXITS,
        [{"time": T0 + 4 * HOUR, "factor": 0.5}], _price_bars(), fee=0.0004, fee_taker=0.0008,
    )
    assert stale_price[0].price == _px(3) + 0.5 and stale_price[0].time == T0 + 4 * HOUR
    for forged in (
        _trades(_trade(price_pnl=cut_pnl + exit_pnl + 1e-6, fee_exit=cut_fee + exit_fee)),
        _trades(_trade(price_pnl=cut_pnl + exit_pnl, fee_exit=cut_fee + exit_fee - 1e-6)),
        _trades(_trade(qty=0.02, price_pnl=cut_pnl + exit_pnl, fee_exit=cut_fee + exit_fee)),
    ):
        with pytest.raises(RuntimeError, match="对不上引擎记录"):
            sl._position_orders("cta", forged, ctb.URGENT_EXITS, events, bars, fee=0.0004, fee_taker=0.0008)
    with pytest.raises(NotImplementedError, match="分批止盈"):
        sl._position_orders("cta", _trades(_trade(partial_tp_hit=True)), ctb.URGENT_EXITS, events, bars, fee=0.0004, fee_taker=0.0008)
    assert sl._position_orders("cta", _trades().head(0), ctb.URGENT_EXITS, events, bars, fee=0.0004, fee_taker=0.0008) == []


def _markets() -> qd.Markets:
    empty = pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String})
    return qd.Markets(
        perp=_perp([(T0 + k * HOUR, _px(k), _px(k) + 1.0, _px(k) - 1.0, _px(k) + 0.5, 0.0) for k in range(9)]), spot=_spot([(T0 + k * HOUR, 2.0, 2.1, 1.9, 2.0) for k in range(9)]),
        metrics=empty,
    )


def test_order_stream_sorts_every_leg_into_one_hourly_reduce_before_increase_schedule():
    carry = pl.DataFrame([
        {"time": T0 + HOUR, "perp_symbol": X, "spot_symbol": "X/USDT", "leg": "spot", "action": cb.OPEN, "side": "buy", "qty": 0.5, "price": 2.0, "notional": 1.0, "fee": 0.0005, "reason": None, "priced_by": "open"},
        {"time": T0 + HOUR, "perp_symbol": X, "spot_symbol": "X/USDT", "leg": "perp", "action": cb.CLOSE, "side": "buy", "qty": 0.5, "price": 105.0, "notional": 52.5, "fee": 0.04, "reason": cb.EXIT_BASIS, "priced_by": "open"},
        {"time": T0 + HOUR, "perp_symbol": X, "spot_symbol": "X/USDT", "leg": "perp", "action": cb.OPEN, "side": "sell", "qty": 0.5, "price": 105.0, "notional": 52.5, "fee": 0.04, "reason": None, "priced_by": "last_close"},
    ], schema=cb.FILL_SCHEMA, orient="row")
    ai = pl.DataFrame({"time": [T0 + HOUR] * 3, "symbol": [X] * 3, "kind": [bt.OPEN, sl.STALE, sl.DELEVERAGE], "price": [105.0] * 3, "qty_delta": [0.01, -0.02, 0.0], "priced_by": ["open"] * 3})
    trades = _trades(_trade(price_pnl=0.25, fee_exit=0.00052))  # 没有降杠杆：整段 0.01 从 105 拿到 130
    result = SimpleNamespace(
        carry_result=SimpleNamespace(fills=carry), ai_result=SimpleNamespace(fills=ai), cta_result=SimpleNamespace(trades=trades),
        oi_result=SimpleNamespace(trades=_trades().head(0)), deleverage={"events": []}, cta_cost=0.0004, cta_fee_taker=0.0008, oi_cost=0.0004,
        oi_fee_taker=0.0008,
    )
    orders = sl.order_stream(result, _markets())
    assert [(order.time, order.rank, order.leg, order.market, order.symbol, order.side, order.qty, order.kind, order.emergency) for order in orders] == [
        (T0 + HOUR, 1, "ai", sl.PERP, X, -1, 0.02, sl.STALE, True),  # 缺线强平：紧急单
        (T0 + HOUR, 1, "carry", sl.PERP, X, 1, 0.5, f"{cb.CLOSE}:{cb.EXIT_BASIS}", True),  # 基差紧急平仓
        (T0 + HOUR, 2, "ai", sl.PERP, X, 1, 0.01, bt.OPEN, False),
        (T0 + HOUR, 2, "carry", sl.PERP, X, -1, 0.5, cb.OPEN, True),  # 按非开盘价成交的缺线腿：紧急单
        (T0 + HOUR, 2, "carry", sl.SPOT, "X/USDT", 1, 0.5, cb.OPEN, False),
        (T0 + HOUR, 2, "cta", sl.PERP, X, 1, 0.01, "open", False),  # 数量为 0 的 AI 成交不进订单流
        (T0 + 6 * HOUR, 1, "cta", sl.PERP, X, -1, 0.005 * 2, "exit", False),
    ]
    cut_pnl, cut_fee = 0.005 * (115.0 - 105.0), 0.005 * 115.0 * 0.0008
    with_cut = SimpleNamespace(**{**vars(result), "cta_result": SimpleNamespace(
        trades=_trades(_trade(price_pnl=cut_pnl + 0.005 * 25.0, fee_exit=cut_fee + 0.005 * 130.0 * 0.0004)),
    ), "deleverage": {"events": [{"time": T0 + 3 * HOUR, "factor": 0.5}]}})
    cut = [order for order in sl.order_stream(with_cut, _markets()) if order.time == T0 + 3 * HOUR]
    assert [(order.rank, order.leg, order.side, order.qty, order.price, order.kind, order.emergency) for order in cut] == [
        (0, "cta", -1, 0.005, 115.0, sl.DELEVERAGE, True),
    ]


# ======================================================================================
# 六、哈希链日志与逐小时记录
# ======================================================================================
def test_hash_chain_detects_tampering_and_only_ever_appends_new_hours(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    records = [{"utc_ts": (T0 + hour * HOUR).isoformat(), "equity": 1.0 + hour * 1e-3, "note": "中文|带竖线"} for hour in range(5)]
    log = rp.update_ledger(path, records)
    assert (log["n_existing"], log["n_appended"], log["n_records"]) == (0, 5, 5) and re.fullmatch(r"[0-9a-f]{64}", log["last_hash"])
    text = path.read_text(encoding="utf-8")
    assert "\r" not in text and len(text.splitlines()) == 5
    first = json.loads(text.splitlines()[0])
    body = {key: value for key, value in first.items() if key not in ("hash", "prev_hash")}
    assert first["prev_hash"] == rp.GENESIS
    assert first["hash"] == rp.record_hash(body, rp.GENESIS)
    assert json.loads(text.splitlines()[1])["prev_hash"] == first["hash"]
    assert rp.record_hash(body, rp.GENESIS) != rp.record_hash({**body, "equity": body["equity"] + 1e-12}, rp.GENESIS)
    again = rp.update_ledger(path, records)  # 幂等：同样的记录再并入，一条都不新增，文件一个字节都不动
    assert (again["n_appended"], again["n_records"], again["last_hash"]) == (0, 5, log["last_hash"])
    assert path.read_text(encoding="utf-8") == text
    six = [*records, {**records[-1], "utc_ts": (T0 + 5 * HOUR).isoformat()}]
    grown = rp.update_ledger(path, six)
    assert (grown["n_appended"], grown["n_records"]) == (1, 6) and len(rp.verify_chain(path.read_text(encoding="utf-8"))) == 6
    assert path.read_text(encoding="utf-8").startswith(text)
    lines = path.read_text(encoding="utf-8").splitlines()
    with pytest.raises(RuntimeError, match="比已有日志"):  # 行情缓存或冻结模型变了，重算出的账本反而更短
        rp.update_ledger(path, records[:3])
    with pytest.raises(RuntimeError, match="不一致"):  # 历史上的某一条重算后变了
        rp.update_ledger(path, [{**record, "equity": 2.0} if index == 2 else record for index, record in enumerate(six)])
    assert path.read_text(encoding="utf-8").splitlines() == lines  # 两次拒绝都没有写进任何字节
    for index in (0, 3, 5):  # 改写任意一条：它之后的整条链都对不上
        forged = list(lines)
        row = json.loads(forged[index])
        forged[index] = rp._dump({**row, "equity": row["equity"] + 1e-12})
        with pytest.raises(RuntimeError, match="哈希链对不上"):
            rp.verify_chain("\n".join(forged) + "\n")
    with pytest.raises(RuntimeError, match="对不上"):
        rp.verify_chain("\n".join(lines[:2] + lines[3:]))  # 抽掉中间一条
    with pytest.raises(RuntimeError, match="无法解析"):
        rp.verify_chain(lines[0] + "\nnot json\n")
    cleaned = rp.clean({"a": float("nan"), "b": float("inf"), "c": np.float64(1.5), "d": np.int64(2), "e": T0, "f": [None, True]})
    assert cleaned == {"a": None, "b": None, "c": 1.5, "d": 2, "e": str(T0), "f": [None, True]}
    assert rp.verify_chain(path.read_text(encoding="utf-8"))[0]["hash"] == first["hash"]


def test_hour_records_hold_both_ledgers_orders_and_fills_and_nothing_that_depends_on_the_run():
    def view(step: float) -> pl.DataFrame:
        values = {name: [0, 0] for name in rp.VIEW}
        values.update(timestamp=[T0, T0 + HOUR], equity=[1.0, 1.0 + step], fees=[0.0, 0.001 * step], n_long=[0, 1])
        return pl.DataFrame(values, schema=rp.VIEW)

    def shadow(step: float) -> SimpleNamespace:
        ledger = pl.DataFrame({"n_orders": [1, 0], "n_maker": [1, 0], "n_fallback": [0, 0], "chase_cost": [0.0, step]})
        fills = pl.DataFrame({"time": [T0], "leg": ["cta"], "market": [sl.PERP], "symbol": [X], "side": [1], "qty": [0.002], "price": [100.0], "how": ["maker"]})
        return SimpleNamespace(ledger=ledger, fills=fills)

    def unit(name: str, step: float) -> runner.UnitReplay:
        return runner.UnitReplay(unit=name, result=None, orders=[_order(0)], shadow=shadow(step), taker=view(step), maker=view(2 * step), identity=0.0)

    records = runner.hour_records([unit("g1", 0.001), unit("g2", 0.003)])
    assert [record["utc_ts"] for record in records] == [T0.isoformat(), (T0 + HOUR).isoformat()]
    assert sorted(records[0]) == ["accounts", "fills", "orders", "utc_ts"]  # 没有生成时间、代码版本或路径
    first = records[0]["accounts"]["g1"]
    assert len(first["taker"]) == len(first["maker"]) == len(runner.VIEW_KEYS)
    assert first["taker"][runner.VIEW_KEYS.index("equity")] == 1.0 and first["maker"][runner.VIEW_KEYS.index("equity")] == 1.0
    assert records[1]["accounts"]["g1"]["maker"][runner.VIEW_KEYS.index("equity")] == pytest.approx(1.002)
    assert first["maker_exec"] == [1, 1, 0, 0.0] and records[0]["orders"]["g1"] == [["cta", sl.PERP, X, 1, 0.002, 100.0, "open", False]]
    assert records[0]["fills"]["g2"] == [["cta", sl.PERP, X, 1, 0.002, 100.0, "maker"]]
    assert records[1]["orders"] == records[1]["fills"] == {} and all(isinstance(value, (int, float)) for value in first["taker"])
    assert json.dumps(records, ensure_ascii=False) == json.dumps(runner.hour_records([unit("g1", 0.001), unit("g2", 0.003)]), ensure_ascii=False)
    dust = unit("g1", 0.001)
    dust.maker = dust.maker.with_columns(pl.when(pl.int_range(pl.len()) == 1).then(float("nan")).otherwise(pl.col("equity")).alias("equity"))
    assert runner.hour_records([dust, unit("g2", 0.003)])[1]["accounts"]["g1"]["maker"][runner.VIEW_KEYS.index("equity")] is None  # 非有限值记 null
    late = unit("g2", 0.003)
    late.taker = late.taker.with_columns(pl.col("timestamp") + HOUR)
    with pytest.raises(RuntimeError, match="时间戳"):
        runner.hour_records([unit("g1", 0.001), late])


def test_ai_positions_are_net_quantity_episodes_with_average_cost_and_dust_is_dropped():
    fills = pl.DataFrame({
        "time": [T0 + hour * HOUR for hour in (0, 1, 2, 3, 6, 8)], "symbol": [X] * 6,
        "qty_delta": [0.1, 0.2, -0.1, -0.2, 2.0, -3.0], "price": [10.0, 12.0, 14.0, 14.0, 20.0, 22.0],  # 0.1 + 0.2 − 0.1 − 0.2 = 5.6e-17
    }).with_columns(pl.col("time").cast(pl.Datetime("ms", "UTC")))
    other = fills.head(2).with_columns(pl.lit("Y/USDT:USDT").alias("symbol"))
    rows = {(row["symbol"], row["side"]): row for row in rp._ai_episodes(pl.concat([fills, other]))}
    assert set(rows) == {(X, "short"), ("Y/USDT:USDT", "long")}  # X 在第 3 小时全平后只剩浮点残渣：不算持仓
    assert rows[(X, "short")] == {
        "leg": "ai", "market": "perp", "symbol": X, "side": "short", "qty": 1.0, "entry_price": 22.0,  # 反手：新腿以这一笔的价格重新建仓
        "entry_time": str(T0 + 8 * HOUR), "last_price": 22.0,
    }
    assert rows[("Y/USDT:USDT", "long")]["qty"] == pytest.approx(0.3)
    assert rows[("Y/USDT:USDT", "long")]["entry_price"] == pytest.approx(3.4 / 0.3) and rows[("Y/USDT:USDT", "long")]["entry_time"] == str(T0)  # 加仓：平均成本
    events = [{"time": T0 + 3 * HOUR, "factor": 0.5}]
    result = SimpleNamespace(
        deleverage={"events": events}, cta_result=SimpleNamespace(trades=_trades(_trade(is_open=True, exit_reason="open"))),
        oi_result=SimpleNamespace(trades=_trades().head(0)), carry_result=SimpleNamespace(trades=_trades().head(0)),
        ai_result=SimpleNamespace(fills=fills.filter(pl.col("time") >= T0 + 6 * HOUR)),
    )
    positions = rp.open_positions(result)
    assert [(row["leg"], row["qty"]) for row in positions] == [("ai", 1.0), ("cta", 0.005)]  # CTA 的数量是降杠杆之后的剩余数量
    result.deleverage = None
    assert [row["qty"] for row in rp.open_positions(result) if row["leg"] == "cta"] == [0.01]


def test_open_ai_positions_show_the_window_end_close_and_fall_back_to_the_last_fill():
    """阶段十三-A2 的看板修正（docs/PHASE13A2_SPEC.md 5）：未平仓 AI 持仓的「最新价」= 窗口期末最新一根**有效**收盘价；
    该合约没有收盘价（或调用方没给面板）才回退到最后一笔成交价。只改显示：成交表、账本与权益都不经过它。"""
    y = "Y/USDT:USDT"
    fills = pl.DataFrame({
        "time": [T0, T0 + HOUR, T0 + 24 * HOUR, T0], "symbol": [X, X, X, y], "qty_delta": [0.1, 0.1, -0.05, 0.2], "price": [10.0, 12.0, 14.0, 5.0],
    }).with_columns(pl.col("time").cast(pl.Datetime("ms", "UTC")))
    last_closed = T0 + 30 * HOUR

    def panel(*rows: tuple[datetime, str, float]) -> pl.DataFrame:
        return pl.DataFrame({"timestamp": [row[0] for row in rows], "symbol": [row[1] for row in rows], "close": [row[2] for row in rows]},
                            schema={"timestamp": pl.Datetime("ms", "UTC"), "symbol": pl.String, "close": pl.Float64})

    perp = panel(  # 行故意乱序：期末那一根是 NaN，不能当收盘价，要取它之前最近的一根有效收盘（29h 的 20.0）
        (T0 + 28 * HOUR, X, 19.0), (last_closed, X, float("nan")), (last_closed, "Z/USDT:USDT", 7.0), (T0 + 29 * HOUR, X, 20.0),
        (last_closed + HOUR, X, 99.0),  # 窗口之后的行不取
    )
    closes = rp.latest_closes(perp, [X, y, "Z/USDT:USDT"], last_closed)
    assert closes == {X: 20.0, "Z/USDT:USDT": 7.0} and rp.latest_closes(perp, [], last_closed) == {}  # y 不在面板里：没有收盘价
    assert rp.latest_closes(panel((T0 + 30 * HOUR, X, 21.0)), [X], last_closed) == {X: 21.0}  # 期末那一根本身有效：含右端
    rows = {row["symbol"]: row for row in rp._ai_episodes(fills, closes)}
    assert rows[X]["last_price"] == 20.0 and rows[X]["entry_price"] == 11.0 and rows[X]["qty"] == pytest.approx(0.15)  # 平均成本 (10×0.1 + 12×0.1)/0.2
    assert rows[y]["last_price"] == 5.0  # 没有收盘价：回退到最后一笔成交价
    assert {row["symbol"]: row["last_price"] for row in rp._ai_episodes(fills)} == {X: 14.0, y: 5.0}  # 不给收盘价：原行为不变
    empty = SimpleNamespace(trades=_trades())
    result = SimpleNamespace(deleverage=None, cta_result=empty, oi_result=empty, carry_result=empty, ai_result=SimpleNamespace(fills=fills))
    shown = rp.open_positions(result, closes=closes)
    assert [(row["symbol"], row["last_price"]) for row in shown] == [(X, 20.0), (y, 5.0)]  # 按腿、合约排序：X 在前
    assert [row["last_price"] for row in rp.open_positions(result)] == [14.0, 5.0]
    unit = runner.UnitReplay(unit="g1", result=result, orders=[], shadow=None, taker=None, maker=None, identity=0.0)
    assert [(row["unit"], row["symbol"], row["last_price"]) for row in runner.positions_of([unit], perp=perp, last_closed=last_closed)] == [
        ("g1", X, 20.0), ("g1", y, 5.0),
    ]
    assert [row["last_price"] for row in runner.positions_of([unit])] == [14.0, 5.0]
    assert [row["last_price"] for row in runner.positions_of([unit], perp=perp)] == [14.0, 5.0]  # 没给窗口右端：同样回退
    assert fills.height == 4 and fills["price"].to_list() == [10.0, 12.0, 14.0, 5.0]  # 成交表原样：没有任何数字被改写


@pytest.mark.slow
def test_a_booked_replay_report_says_it_did_not_sync_and_does_not_alert_on_clock_lag(smoke):
    """``--replay-booked`` 的看板：如实写明本次没有同步、只读重放已入账的小时；窗口右端故意停在最后一个已入账小时，所以不报「数据滞后」。"""
    summary = copy.deepcopy(smoke["first"])
    common = dict(accounts=summary["accounts"], gaps=pl.DataFrame(schema=feed.GAP_SCHEMA), max_gap_hours=2.0, max_leverage=1.5, min_margin_ratio=0.3)
    last_closed, late = datetime.fromisoformat(summary["window"]["last_closed"]), datetime.fromisoformat(summary["generated_at"])
    lagged = rp.collect_alerts(**common, last_closed=last_closed, now=late + 12 * HOUR)
    assert any(row["item"] == "数据滞后" for row in lagged)  # 同步过的运行：窗口落后时钟 12 小时要报
    quiet = rp.collect_alerts(**common, last_closed=last_closed, now=late + 12 * HOUR, clock_lag=False)
    assert all(row["item"] != "数据滞后" for row in quiet) and [row for row in lagged if row["item"] != "数据滞后"] == quiet  # 其余告警照报
    replayed = {**copy.deepcopy(summary), "smoke": False, "alerts": quiet, "data": {**summary["data"], "sync": None}}
    text = rp.status_markdown(replayed)
    assert "只读重放已入账小时（本地行情缓存，零外网请求）" in text and "本次未同步：只读重放已入账的小时" in text
    assert "真实前瞻" not in text and "离线冒烟" not in text and "数据滞后" not in text
    synced = {**replayed, "alerts": lagged, "data": {**replayed["data"], "sync": {"n_perp": 3, "n_spot": 2, "n_requests": 5, "elapsed_sec": 1.5, "unavailable": []}}}
    formal = rp.status_markdown(synced)
    assert "真实前瞻（Binance 公共只读 REST）" in formal and "3 个永续 + 2 个现货；REST 不认 0 个；5 次请求，2 秒" in formal and "数据滞后" in formal
    assert "离线冒烟：无外网请求" in rp.status_markdown(summary)  # 冒烟的原文不变


# ======================================================================================
# 七（下）、离线冒烟：零外网请求、``--once`` 的幂等性、冻结模型的封存校验
# ======================================================================================
@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """整个模块只冒烟一次（约 12 秒）：期间把 socket 的连接入口全部封死，任何外网请求都会让冒烟失败。"""
    workspace = tmp_path_factory.mktemp("paper_smoke")
    params = runner.load_paper_params()
    landed = REPO_ROOT / "reports" / "paper"
    before = sorted(path.name for path in landed.iterdir()) if landed.exists() else None
    connect, create = socket.socket.connect, socket.create_connection

    def blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("离线冒烟不允许任何外网请求")

    socket.socket.connect, socket.create_connection = blocked, blocked
    try:
        first = runner.run_smoke(params, workspace, log=lambda *args: None)
    finally:
        socket.socket.connect, socket.create_connection = connect, create
    return {"workspace": workspace, "params": params, "first": first, "reports_before": before}


def _smoke_settings(smoke: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], datetime]:
    first, workspace = smoke["first"], smoke["workspace"]
    panel_start = datetime.fromisoformat(first["window"]["warmup"][0])
    cfg = runner.smoke_config(
        load_config(smoke["params"].base_config), panel_dir=workspace / "home" / "market_cache" / "warmup" / "panel", panel_start=panel_start,
        fit_start=panel_start + timedelta(days=runner.SMOKE_FIT_DAYS),
    )
    return cfg, first, datetime.fromisoformat(first["window"]["sealed_from"])


@pytest.mark.slow
def test_offline_smoke_runs_the_whole_pipeline_without_network_or_touching_reports(smoke):
    first, workspace, scale = smoke["first"], smoke["workspace"], 10000.0
    window = first["window"]
    assert first["smoke"] is True and first["git_commit"] == freeze.git_commit()
    assert window["scale"] == scale and window["forward_start"] == "2024-10-27T00:00:00+00:00" and window["last_closed"] == "2024-12-03T23:00:00+00:00"
    assert window["n_hours"] == 38 * 24 == first["ledger_log"]["n_records"] == first["ledger_log"]["n_appended"]
    assert first["units"] == ["g1", "g2", "g3"] and first["strategy"]["sealed_from"] == window["sealed_from"] == window["forward_start"]
    assert first["strategy"]["train_end_utc"] == "2024-10-26T23:00:00+00:00" and first["strategy"]["label_horizon_end_utc"] < first["strategy"]["sealed_from"]
    assert first["data"]["sync"] is None and first["data"]["book_ticker"] is None and first["data"]["gaps"]["worst"] == []
    assert first["data"]["feature_skew_check"]["n_pairs_common"] >= 800 and first["data"]["feature_skew_check"]["max_abs_feature_gap"] == 0.0
    for unit, account in first["accounts"].items():
        taker, maker, execution = account["taker"], account["maker"], account["execution"]
        assert taker["n_hours"] == maker["n_hours"] == 912, unit
        assert abs(taker["legs"]["total_pnl"] - (taker["equity_end"] - scale)) <= 1e-6 * scale
        assert abs(math.fsum(taker["legs"][f"{leg}_pnl"] for leg in ("cta", "carry", "oi", "ai")) - taker["legs"]["total_pnl"]) <= 1e-6 * scale
        assert execution["identity_error_b_minus_a"] <= 1e-10 and execution["maker_fill_rate"] == 1.0 and execution["n_fallback"] == 0
        assert execution["n_orders"] == execution["n_maker"] + execution["n_emergency"] and execution["n_own_deleverage"] == 0
        assert account["net_effect_usdt"] == pytest.approx(maker["equity_end"] - taker["equity_end"])
        assert account["net_effect_usdt"] == pytest.approx(execution["fee_saved"] * scale, abs=1e-6 * scale)  # 追赶回放没有追价单：净效应就是手续费节约
        assert maker["fees_total"] < taker["fees_total"] and maker["max_leverage_after_hours"] == pytest.approx(taker["max_leverage_after_hours"], rel=1e-2)
    assert first["alerts"] == [] and first["positions"] and all(abs(row["qty"]) > rp.QTY_DUST for row in first["positions"])
    landed = REPO_ROOT / "reports" / "paper"
    assert (sorted(path.name for path in landed.iterdir()) if landed.exists() else None) == smoke["reports_before"]  # 冒烟不写仓库的 reports/
    text = (workspace / "reports" / rp.SUMMARY_NAME).read_text(encoding="utf-8")
    assert "\r" not in text and json.loads(text, parse_constant=lambda token: pytest.fail(f"汇总里出现了 {token}"))["accounts"] == first["accounts"]


@pytest.mark.slow
def test_rerunning_once_appends_nothing_and_reproduces_both_ledgers_bit_for_bit(smoke, tmp_path: Path):
    first, workspace = smoke["first"], smoke["workspace"]
    second = runner.run_smoke(smoke["params"], workspace, resume=True, write_reports=False, log=lambda *args: None)
    assert second["ledger_log"] == {**first["ledger_log"], "n_existing": 912, "n_appended": 0}
    assert second["accounts"] == first["accounts"] and second["positions"] == first["positions"] and second["window"] == first["window"]
    assert second["strategy"] == first["strategy"] and second["data"]["feature_skew_check"] == first["data"]["feature_skew_check"]
    assert len(rp.verify_chain((workspace / "home" / rp.LEDGER_NAME).read_text(encoding="utf-8"))) == 912
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        runner.run_smoke(smoke["params"], tmp_path / "empty", resume=True, write_reports=False, log=lambda *args: None)
    for guarded in (REPO_ROOT / "reports", REPO_ROOT / "reports" / "paper" / "x", REPO_ROOT / "data"):
        with pytest.raises(ValueError, match="不能写进"):
            runner.run_smoke(smoke["params"], guarded, log=lambda *args: None)


def _forge(smoke: dict[str, Any], name: str, mutate: Any) -> Path:
    home = smoke["workspace"] / "home"
    target = home / f"frozen_{name}"
    shutil.copytree(home / "frozen_models", target)
    manifest = json.loads((target / freeze.MANIFEST).read_text(encoding="utf-8"))
    mutate(manifest, target)
    (target / freeze.MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return target


def _edit(key: str, value: Any) -> Any:
    def mutate(manifest: dict[str, Any], target: Path) -> None:
        manifest[key] = value

    return mutate


def _first_model(manifest: dict[str, Any], target: Path) -> tuple[dict[str, Any], Path]:
    info = manifest["models"][next(iter(manifest["models"]))]
    return info, target / info["file"]


@pytest.mark.parametrize(
    "name, mutate, message",
    [
        ("train_end_at_seal", _edit("train_end_utc", "2024-10-27T00:00:00+00:00"), "不早于封存起点"),
        ("train_end_after_seal", _edit("train_end_utc", "2024-10-27T01:00:00+00:00"), "不早于封存起点"),
        ("label_horizon_after_seal", _edit("label_horizon_end_utc", "2024-10-27T01:00:00+00:00"), "标签右端"),
        ("other_seal", _edit("sealed_from", "2024-10-28T00:00:00+00:00"), "封存起点"),
        ("smoke_flag", _edit("smoke", False), "冒烟标记"),
        ("source_config", _edit("source_config_sha256", "0" * 64), "p12b_quad_q1_guard.yaml"),
        ("model_sha", lambda manifest, target: _first_model(manifest, target)[0].__setitem__("sha256", "0" * 64), "模型文件"),
        ("model_file", lambda manifest, target: _first_model(manifest, target)[1].write_bytes(b"broken"), "模型文件"),
        ("model_set", lambda manifest, target: manifest["models"].pop(next(iter(manifest["models"]))), "种子清单"),
    ],
)
@pytest.mark.slow
def test_a_forged_freeze_manifest_never_starts_the_runner(smoke, name: str, mutate: Any, message: str):
    cfg, _, seal = _smoke_settings(smoke)
    with pytest.raises(ValueError, match=message):
        freeze.load_frozen(_forge(smoke, name, mutate), cfg, sealed_from=seal, smoke=True)


@pytest.mark.slow
def test_formal_runs_refuse_smoke_models_and_the_freeze_happens_only_once(smoke):
    cfg, first, seal = _smoke_settings(smoke)
    models = smoke["workspace"] / "home" / "frozen_models"
    with pytest.raises(ValueError, match="冒烟标记"):
        freeze.load_frozen(models, cfg, sealed_from=seal, smoke=False)
    with pytest.raises(ValueError, match="封存起点"):
        freeze.load_frozen(models, cfg, sealed_from=seal + HOUR, smoke=True)  # 运行的封存起点必须与冻结时一致
    frozen = freeze.load_frozen(models, cfg, sealed_from=seal, smoke=True)
    assert sorted(frozen.models) == sorted(frozen.manifest["seeds"]) and frozen.groups == ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))
    assert frozen.manifest["table_features"] == list(ds.TABLE_FEATURES) and len(frozen.manifest["table_features"]) == 28
    assert frozen.manifest["fit"]["n_rows"] > 0 and frozen.manifest["val"]["n_rows"] > 0 and frozen.manifest["smoke"] is True
    tampered = {**cfg, "ai": {**cfg["ai"], "model": {**cfg["ai"]["model"], "params": {**cfg["ai"]["model"]["params"], "num_leaves": 31}}}}  # 冻结之后改了超参：拒绝启动
    with pytest.raises(ValueError, match="配置"):
        freeze.load_frozen(models, tampered, sealed_from=seal, smoke=True)
    with pytest.raises(FileExistsError, match="冻结只做一次"):
        freeze.train_and_freeze(freeze.freeze_plan(cfg, sealed_from=seal), models, log=lambda *args: None, smoke_model=runner.SMOKE_MODEL)
    with pytest.raises(FileNotFoundError, match="freeze-models"):
        freeze.load_frozen(models.parent / "nowhere", cfg, sealed_from=seal, smoke=True)


def test_the_real_freeze_plan_trains_only_on_data_before_the_forward_seal():
    cfg = load_config(REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml")
    plan = freeze.freeze_plan(cfg)
    assert plan.sealed_from == FORWARD_SEALED_FROM and plan.train_end_utc == datetime(2026, 11, 30, 23, tzinfo=UTC)
    assert plan.settings.sealed_from == FORWARD_SEALED_FROM and plan.settings.data_end == plan.train_end_utc
    fold = plan.fold
    assert (fold.val_start, fold.val_end, fold.fit_end, fold.fit_start) == (
        datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 11, 30, tzinfo=UTC), datetime(2026, 10, 31, tzinfo=UTC), datetime(2023, 5, 1, tzinfo=UTC),
    )
    assert fold.test_start == FORWARD_SEALED_FROM and plan.settings.model_kind == tr.LGBM
    assert plan.config["run"]["ensemble_groups"] == [[42, 1042, 2042], [1024, 2024, 3024], [2026, 3026, 4026]]
    with pytest.raises(ValueError, match="ensemble_groups"):
        freeze.freeze_plan({**cfg, "ai": {**cfg["ai"], "run": {**cfg["ai"]["run"], "ensemble_groups": None}}})
    later = freeze.freeze_plan(cfg, sealed_from=FORWARD_SEALED_FROM + 10 * 24 * HOUR)  # 封存起点推后：训练数据右端仍不越过配置的面板终点
    assert later.train_end_utc == datetime(2026, 11, 30, 23, tzinfo=UTC)


@pytest.mark.slow
def test_status_markdown_renders_every_section_from_the_json_with_balanced_tables(smoke):
    summary = smoke["first"]
    text = rp.status_markdown(summary)
    for heading in (
        "# Q1_GUARD 只读前瞻模拟盘 · 状态看板", "## 1. 区间覆盖与数据完整性", "## 2. 双影子账本绩效对比", "## 3. 四腿归因与当前虚拟持仓",
        "## 4. 实时盘口", "## 5. 告警栏", "## 6. 口径说明",
    ):
        assert heading in text
    assert "离线冒烟（合成行情）" in text and "100% 只读、零私钥、零下单接口" in text and "无告警" in text
    width = None
    for line in text.splitlines():  # 每张表的每一行竖线数相同；括号成对（单元格里不会有竖线）
        assert line.count("（") == line.count("）") and line.count("[") == line.count("]") and line.count("`") % 2 == 0, line
        if line.startswith("|"):
            assert width in (None, line.count("|")), line
            width = line.count("|")
        else:
            width = None
    g1 = summary["accounts"]["g1"]
    assert f"| g1 | Taker 基准 | {g1['taker']['equity_end']:,.0f} | {g1['taker']['total_return']:.2%} |" in text  # 数字全部来自 JSON
    assert f"{summary['window']['n_hours']:,} 个闭合小时" in text and summary["ledger_log"]["last_hash"][:16] in text
    assert f"{summary['data']['feature_skew_check']['n_pairs_common']:,} 个币种窗口" in text
    rendered = (smoke["workspace"] / "reports" / rp.STATUS_NAME).read_text(encoding="utf-8")
    assert rendered == text and "\r" not in rendered


def test_runner_helpers_and_paper_windows():
    candidates = feed.Candidates(perp=("A/USDT:USDT",), spot=("A/USDT",), month_start=T0)
    positions = [
        {"leg": "carry", "market": "perp+spot", "symbol": "B/USDT:USDT / B/USDT"}, {"leg": "cta", "market": "perp", "symbol": "C/USDT:USDT"},
        {"leg": "ai", "market": "perp", "symbol": "D/USDT:USDT"},
    ]
    assert runner.snapshot_symbols(candidates, positions) == {
        "perp": {"A/USDT:USDT", "B/USDT:USDT", "C/USDT:USDT", "D/USDT:USDT"}, "spot": {"A/USDT", "B/USDT"},
    }
    books = {"perp": {name: {"exchange_ts_utc": (T0 + timedelta(seconds=second)).isoformat()} for name, second in (("A", 5), ("B", 7))}, "spot": {"A/USDT": {}}}
    assert runner.clock_skew(books, T0 + timedelta(seconds=10)) == 4.0 and runner.clock_skew({"perp": {}, "spot": {}}, T0) is None
    blocks = [
        {"a": 1.0, "b": None, "n": 3, "legs": {"x": 1.0, "y": 3.0}}, {"a": 3.0, "b": None, "n": 9, "legs": {"x": 5.0, "y": None}},
        {"a": float("nan"), "b": 8.0, "n": 5, "legs": {"x": 3.0, "y": 7.0}},
    ]
    assert runner._median_block(blocks) == {"a": 2.0, "b": 8.0, "n": 5, "legs": {"x": 3.0, "y": 5.0}} and runner._median_value([None, "x", True]) is None
    params = qd.load_quad_params(load_config(REPO_ROOT / "configs" / "joint" / "p12b_quad_q1_guard.yaml"))
    last = FORWARD_SEALED_FROM + 335 * HOUR
    paper = runner.paper_windows(params, panel_start=datetime(2026, 1, 1, tzinfo=UTC), forward_start=FORWARD_SEALED_FROM, last_closed=last)
    for part in (paper.tri.cta, paper.tri.carry, paper.tri.oi):
        assert (part.panel_start, part.panel_end, part.oos_start, part.oos_end) == (datetime(2026, 1, 1, tzinfo=UTC), last, FORWARD_SEALED_FROM, last)
    assert paper.guard == params.guard and paper.units == ("g1", "g2", "g3") and paper.reuse_preds == params.reuse_preds
    assert paper.ai.data_start == datetime(2026, 1, 1, tzinfo=UTC) and paper.ai.data_end == last and paper.ai.sealed_from is None
    assert paper.ai.folds.oos_start == FORWARD_SEALED_FROM and paper.ai.folds.n_folds == 1
    assert paper.tri.cta.sizing == params.tri.cta.sizing and paper.tri.carry.account == params.tri.carry.account  # 规则常数原样不动
    assert runner._shown(REPO_ROOT / "outputs" / "x" / "ledger.jsonl") == "outputs/x/ledger.jsonl"


def test_git_commit_is_read_from_dot_git_without_spawning_a_process(tmp_path: Path):
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    if done.returncode == 0:
        assert freeze.git_commit() == done.stdout.strip()
    assert freeze.git_commit(tmp_path) == "unknown"
    (tmp_path / "repo").mkdir()
    real = tmp_path / "gitdir"
    (real / "refs" / "heads").mkdir(parents=True)
    (real / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (real / "refs" / "heads" / "main").write_text("ab" * 20 + "\n", encoding="utf-8")
    (tmp_path / "repo" / ".git").write_text(f"gitdir: {real.as_posix()}\n", encoding="utf-8")  # worktree：.git 是一个指向 gitdir 的文件
    assert freeze.git_commit(tmp_path / "repo") == "ab" * 20
    (real / "HEAD").write_text("c" * 40 + "\n", encoding="utf-8")  # 游离 HEAD
    assert freeze.git_commit(tmp_path / "repo") == "c" * 40


def test_the_feature_consistency_check_keys_windows_by_absolute_time_across_different_panel_starts():
    """训练面板从 data.start 起、模拟盘面板从预热起点起：两侧稠密面板的 hour_idx 各算各的，共有的币种窗口只能按决策的绝对时刻对上。"""
    from src.data.synthetic import make_synthetic_panel

    start, seal = datetime(2023, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC)
    full = make_synthetic_panel(n_symbols=30, n_hours=24 * 365, start=start, seed=7)
    assert full["timestamp"].max() == seal - HOUR
    later = full.filter(pl.col("timestamp") >= datetime(2023, 10, 1, tzinfo=UTC))  # 模拟盘面板：预热起点晚了 9 个月
    frozen = SimpleNamespace(sealed_from=seal, settings=SimpleNamespace(universe=un.UniverseParams(min_list_bars=24 * 30), window=ds.WindowParams()))
    check = freeze.feature_skew_check(frozen, full, later)
    assert check["window"] == [(seal - timedelta(days=8)).isoformat(), (seal - timedelta(days=1)).isoformat()]
    assert check["n_pairs_train"] == check["n_pairs_paper"] == check["n_pairs_common"] > 0  # 落空（0 个）就是这个体检最不该出现的结局
    assert check["n_only_train"] == check["n_only_paper"] == 0
    assert check["n_eligibility_mismatch"] == 0 and check["n_nan_pattern_mismatch"] == 0 and check["max_abs_feature_gap"] <= 1e-9
    assert rp.skew_alerts(check) == [] and "体检落空" not in rp._skew_text(check) and "入窗资格不一致 0 个" in rp._skew_text(check)
    # 体检落空、对不上：都不能当作「通过」，要进告警栏
    empty = {**check, "n_pairs_common": 0, "n_only_train": check["n_pairs_train"], "n_only_paper": check["n_pairs_paper"], "n_eligibility_mismatch": None}
    assert len(rp.skew_alerts(empty)) == 1 and "体检落空" in rp.skew_alerts(empty)[0] and "**体检落空**" in rp._skew_text(empty)
    assert rp.skew_alerts({**check, "n_eligibility_mismatch": 3}) and rp.skew_alerts({**check, "max_abs_feature_gap": 1e-6})
    assert "特征最大绝对差 1.00e-06" in rp._skew_text({**check, "max_abs_feature_gap": 1e-6}) and rp.skew_alerts(None) == []
