"""data_ext REST：K 线尾部把「已下架 / 未上线」如实归为不可用；资金费率历史必须带 ``startTime`` 向后翻页才能取到全历史。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs

from src.data_ext.http import HttpClient, Response
from src.data_ext.rest import fetch_funding_history, fetch_tails, latest_snapshot
from test_data_ext_build import HOUR, T0, rest_rows
from test_data_ext_ingest import make_cfg

UTC = timezone.utc
AS_OF = datetime(2026, 12, 13, 16, 0, 0, tzinfo=UTC)
FUNDING_STEP = 28_800_000
quiet = lambda message: None  # noqa: E731


def client_for(handler) -> HttpClient:
    return HttpClient(fetch=handler, workers=2, rate_per_sec=1e6, max_attempts=2, backoff_base=0.0, backoff_cap=0.0)


def rejected(code: int) -> Response:
    return Response(400, json.dumps({"code": code, "msg": "Invalid symbol"}).encode(), {})


class FundingApi:
    """模仿 ``/fapi/v1/fundingRate``：不带 ``startTime`` 时每个合约只给最近 500 条；带 ``startTime`` 时按 ``limit`` 向后翻。"""

    def __init__(self, history: dict[str, list[dict]], errors: dict[str, int] | None = None) -> None:
        self.history, self.errors, self.urls = history, errors or {}, []

    def __call__(self, parsed) -> Response:
        query = parse_qs(parsed.query)
        symbol = query["symbol"][0]
        self.urls.append(parsed.path + "?" + parsed.query)
        if symbol in self.errors:
            return rejected(self.errors[symbol])
        rows = self.history.get(symbol, [])
        if "startTime" in query:
            rows = [row for row in rows if row["fundingTime"] >= int(query["startTime"][0])]
            page = rows[: int(query["limit"][0])]
        else:
            page = rows[-500:]
        return Response(200, json.dumps(page).encode(), {})


def funding_rows(symbol: str, n: int, start_ms: int = T0) -> list[dict]:
    return [
        {"symbol": symbol, "fundingTime": start_ms + i * FUNDING_STEP, "fundingRate": f"{0.0001 + i * 1e-7:.8f}",
         "markPrice": "" if i % 2 else "50000.50000000", "rateType": "Regular"}
        for i in range(n)
    ]


def test_funding_history_pages_forward_and_reaches_the_full_history(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    api = FundingApi(
        {"BTCUSDT": funding_rows("BTCUSDT", 2300), "ETHUSDT": funding_rows("ETHUSDT", 100), "NEWCOINUSDT": funding_rows("NEWCOINUSDT", 7, T0 + FUNDING_STEP)},
        {"DELISTEDUSDT": -1121, "PENDINGUSDT": -1122, "BROKENUSDT": -1000},
    )
    result = fetch_funding_history(
        cfg, client_for(api), ["BTCUSDT", "ETHUSDT", "NEWCOINUSDT", "DELISTEDUSDT", "PENDINGUSDT", "BROKENUSDT"], log=quiet, as_of=AS_OF,
    )
    assert (result.n_ok, result.n_rows, result.n_unavailable) == (3, 2407, 2)  # 往回翻的写法在这里只会拿到 500 + 100 + 7 条
    assert result.unavailable == ["DELISTEDUSDT", "PENDINGUSDT"] and [name for name, _ in result.failures] == ["BROKENUSDT"]
    assert not result.ok and result.as_dict()["failures"] == [("BROKENUSDT", "HTTP 400 code=-1000")]
    saved = json.loads((result.snapshot_dir / "BTCUSDT.json").read_text(encoding="utf-8"))
    times = [row["fundingTime"] for row in saved]
    assert len(times) == 2300 and times == sorted(times) and not (result.snapshot_dir / "DELISTEDUSDT.json").exists()
    assert api.urls and all("startTime=" in url for url in api.urls)  # 每一次请求都从窗口起点向后翻
    starts = [int(parse_qs(url.split("?")[1])["startTime"][0]) for url in api.urls if "BTCUSDT" in url]
    assert starts == [T0, T0 + 999 * FUNDING_STEP + 1, T0 + 1999 * FUNDING_STEP + 1]  # 1000 条一页共三页：游标 = 上一页末条（第 999 / 1999 条）+ 1
    meta = latest_snapshot(cfg, "um_funding_rate")[1]
    assert meta["pagination"] == "forward by startTime, 1000 per page" and meta["start_ms"] == T0
    assert meta["end_ms"] == int(AS_OF.timestamp() * 1000) and meta["unavailable"] == ["DELISTEDUSDT", "PENDINGUSDT"]


def test_funding_history_for_a_symbol_without_any_settlement_is_an_empty_file(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    api = FundingApi({"EMPTYUSDT": []})
    result = fetch_funding_history(cfg, client_for(api), ["EMPTYUSDT"], log=quiet, as_of=AS_OF)
    assert (result.n_ok, result.n_rows, result.ok) == (1, 0, True) and json.loads((result.snapshot_dir / "EMPTYUSDT.json").read_text()) == []


class KlineApi:
    def __init__(self, errors: dict[str, int] | None = None) -> None:
        self.errors, self.urls = errors or {}, []

    def __call__(self, parsed) -> Response:
        query = parse_qs(parsed.query)
        symbol = query.get("symbol", query.get("pair"))[0]
        self.urls.append(parsed.path + "?" + parsed.query)
        if symbol in self.errors:
            return rejected(self.errors[symbol])
        start, end = int(query["startTime"][0]), int(query["endTime"][0])
        times = [t for t in (start + i * HOUR for i in range(1000)) if t <= end]  # 月初到快照时刻的每一根 1H K 线
        return Response(200, json.dumps(rest_rows(times)).encode(), {})


def test_tails_count_symbols_rest_rejects_as_unavailable_not_failures(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    api = KlineApi({"DELISTEDUSDT": -1121, "PENDINGUSDT": -1122})
    result = fetch_tails(cfg, client_for(api), "um_klines_1h", ["BTCUSDT", "DELISTEDUSDT", "PENDINGUSDT"], log=quiet, as_of=AS_OF)
    month_start = int(datetime(2026, 12, 1, tzinfo=UTC).timestamp() * 1000)
    assert result.ok and (result.n_ok, result.n_unavailable, result.n_rows) == (1, 2, 12 * 24 + 17)  # 12 天零 16 小时
    assert result.unavailable == ["DELISTEDUSDT", "PENDINGUSDT"] and not (result.snapshot_dir / "DELISTEDUSDT.json").exists()
    meta = latest_snapshot(cfg, "um_klines_1h")[1]
    assert meta["start_ms"] == month_start and meta["end_ms"] == int(AS_OF.timestamp() * 1000) and meta["unavailable"] == result.unavailable
    assert api.urls[0] == f"/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={month_start}&endTime={meta['end_ms']}&limit=1500"
    pairs = KlineApi()
    assert fetch_tails(cfg, client_for(pairs), "um_index_price_1h", ["BTCUSDT"], log=quiet, as_of=AS_OF).n_ok == 1
    assert "pair=BTCUSDT" in pairs.urls[0]  # 指数价格 K 线的标的参数名是 pair
