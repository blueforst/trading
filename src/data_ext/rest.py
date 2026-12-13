"""Binance 合约 / 现货 REST 公开接口：只用来补「月度归档还没发布的当前月」尾部与拉取元数据。

* K 线类尾部：``/fapi/v1/klines`` / ``markPriceKlines`` / ``premiumIndexKlines`` / ``indexPriceKlines``（现货走
  ``/api/v3/klines``），每次请求覆盖当前月至今；只保留已收盘的 K 线（``available_time <= 快照时刻``）。
* 资金费率：``/fapi/v1/fundingRate`` 可以一路翻回 2020 年，并且新记录带 ``markPrice``（结算时的标记价格，归档里没有）；
  ``/fapi/v1/fundingInfo`` 只是**当前**规则快照（结算周期与费率上下限），历史变更记录在免费渠道不可得。
* REST 只认当前有效的 symbol：本月内已下架的合约拿不到尾部，要等它的月度归档发布。每个快照目录带 ``as_of`` 元数据，
  原始 JSON 原样落盘（``<dataset>/raw/rest/<UTC 时间戳>/<SYMBOL>.json``），读取层据此判断哪些行已收盘。
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from .build import (
    PRICE_ONLY, BuildSummary, _kline_stats_row, _merge_stats, kline_frame, load_stats, partition_path, stats_path, unified_symbol,
)
from .config import DataExtConfig
from .discover import load_manifest
from .http import HttpError, HttpClient
from .parsers import HOUR_MS, KLINE_COLUMNS, KlineStats, kline_from_strings
from .state import StateStore
from .util import write_json_atomic, write_parquet_atomic

UTC = timezone.utc
FAPI = "https://fapi.binance.com"
SPOT_API = "https://api.binance.com"
REST_SOURCE = "fapi"
FUNDING_SOURCE = "fapi_funding"  # 资金费率历史单独限速（该接口的配额比 K 线紧）
TAIL_ENDPOINTS: dict[str, tuple[str, str, int, str]] = {  # dataset → (base, path, 单页上限, 标的参数名)
    "um_klines_1h": (FAPI, "/fapi/v1/klines", 1500, "symbol"),
    "um_mark_price_1h": (FAPI, "/fapi/v1/markPriceKlines", 1500, "symbol"),
    "um_premium_index_1h": (FAPI, "/fapi/v1/premiumIndexKlines", 1500, "symbol"),
    "um_index_price_1h": (FAPI, "/fapi/v1/indexPriceKlines", 1500, "pair"),  # 指数价格 K 线的标的参数名是 pair
    "spot_klines_1h": (SPOT_API, "/api/v3/klines", 1000, "symbol"),
}
INVALID_SYMBOL_CODE = -1121  # REST 不认这个 symbol（已下架）
INVALID_STATUS_CODE = -1122  # Invalid symbol status（如已公告尚未上线的 PENDING_TRADING）


def unavailable_code(error: str | None) -> bool:
    """REST 明确表示这个标的现在取不到（已下架或尚未交易）：不算失败，如实计数。"""
    return any(f"code={code}" in (error or "") for code in (INVALID_SYMBOL_CODE, INVALID_STATUS_CODE))


SNAPSHOT_META = "snapshot.json"


@dataclass(frozen=True)
class RestResult:
    dataset: str
    snapshot_dir: Path
    as_of: str
    n_symbols: int
    n_ok: int
    n_unavailable: int  # REST 已不认这个 symbol（已下架，或已公告尚未上线）
    n_rows: int
    failures: list[tuple[str, str]] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)  # 被 REST 拒绝的标的名单（它们要等月度归档发布）

    @property
    def ok(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(ok=self.ok, snapshot_dir=str(self.snapshot_dir), failures=out["failures"][:50], unavailable=out["unavailable"][:400])
        return out


def server_time_ms(client: HttpClient) -> int:
    return int(client.get_json(f"{FAPI}/fapi/v1/time", source=REST_SOURCE)["serverTime"])


def epoch_ms(value: datetime | date) -> int:
    """UTC 日期 / 时刻 → 毫秒纪元（整数运算，不经浮点）。"""
    moment = value if isinstance(value, datetime) else datetime(value.year, value.month, value.day, tzinfo=UTC)
    return int(moment.timestamp()) * 1000 + moment.microsecond // 1000


def _month_start_ms(as_of: datetime) -> int:
    return epoch_ms(as_of.replace(day=1, hour=0, minute=0, second=0, microsecond=0))


def fetch_tails(
    cfg: DataExtConfig, client: HttpClient, dataset: str, symbols: list[str], *, log: Any = print, as_of: datetime | None = None,
) -> RestResult:
    """拉取一批标的在当前月（月初至 ``as_of``）的 1H K 线尾部，原始行落盘为一个快照目录。"""
    as_of = as_of or datetime.now(UTC)
    stamp = as_of.strftime("%Y%m%dT%H%M%SZ")
    out_dir = cfg.raw_dir(dataset) / "rest" / stamp
    base, path, limit, param = TAIL_ENDPOINTS[dataset]
    start_ms, end_ms = _month_start_ms(as_of), int(as_of.timestamp() * 1000)

    def one(symbol: str) -> tuple[str, list[list[Any]] | None, str | None]:
        rows: list[list[Any]] = []
        cursor = start_ms
        try:
            while True:  # 按时间窗取（月初至今），满一页就接着翻
                page = client.get_json(
                    f"{base}{path}?{param}={symbol}&interval=1h&startTime={cursor}&endTime={end_ms}&limit={limit}", source=REST_SOURCE
                )
                if not isinstance(page, list) or not page:
                    break
                rows.extend(page)
                if len(page) < limit:
                    break
                cursor = int(page[-1][0]) + 1
        except HttpError as e:
            return symbol, None, f"HTTP {e.status} code={e.error_code}"
        return symbol, rows, None

    n_ok = n_rows = 0
    unavailable: list[str] = []
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=client.gate(REST_SOURCE).workers) as pool:
        for symbol, rows, error in pool.map(one, symbols):
            if rows is None:
                if unavailable_code(error):
                    unavailable.append(symbol)
                else:
                    failures.append((symbol, error or ""))
                continue
            write_json_atomic(rows, out_dir / f"{symbol}.json")
            n_ok, n_rows = n_ok + 1, n_rows + len(rows)
    write_json_atomic(
        {"dataset": dataset, "endpoint": f"{base}{path}", "as_of": as_of.isoformat(timespec="seconds"), "start_ms": start_ms,
         "end_ms": end_ms, "symbols": symbols, "unavailable": unavailable}, out_dir / SNAPSHOT_META,
    )
    result = RestResult(dataset, out_dir, as_of.isoformat(timespec="seconds"), len(symbols), n_ok, len(unavailable), n_rows, failures, unavailable)
    log(f"[rest] {dataset}：{len(symbols)} 个标的，成功 {n_ok}、REST 不认（已下架）{len(unavailable)}、失败 {len(failures)}，"
        f"{n_rows:,} 行 → {out_dir}")
    return result


def latest_snapshot(cfg: DataExtConfig, dataset: str) -> tuple[Path, dict[str, Any]] | None:
    """最新一个 REST 快照目录及其元数据（没有时为 ``None``）。"""
    root = cfg.raw_dir(dataset) / "rest"
    candidates = sorted(path for path in root.glob("*/") if (path / SNAPSHOT_META).exists()) if root.exists() else []
    if not candidates:
        return None
    return candidates[-1], json.loads((candidates[-1] / SNAPSHOT_META).read_text(encoding="utf-8"))
def fetch_funding_history(
    cfg: DataExtConfig, client: HttpClient, symbols: list[str], *, log: Any = print, as_of: datetime | None = None,
) -> RestResult:
    """逐合约从窗口起点向后翻页拉取全部资金费率结算记录（``fundingTime`` / ``fundingRate`` / ``markPrice`` / ``rateType``）。

    该接口两种翻页方式的上限不同（2026-12-13 实测 BTCUSDT）：不带 ``startTime``、只给 ``endTime`` 往回翻时每个合约最多返回最近
    500 条；带 ``startTime`` 向后翻时每页最多 1000 条、可以一路回到 2020 年。所以一律用 ``startTime`` 从窗口起点向后翻。
    配额比 K 线紧，单独用 :data:`FUNDING_SOURCE` 闸门限速；按 ``fundingTime`` 去重升序。
    """
    as_of = as_of or datetime.now(UTC)
    out_dir = cfg.raw_dir("um_funding_rate") / "rest" / as_of.strftime("%Y%m%dT%H%M%SZ")
    client.gate(FUNDING_SOURCE, rate_per_sec=cfg.funding_rate_per_sec)
    start_ms, end_ms, limit = epoch_ms(cfg.start), epoch_ms(as_of), 1000

    def one(symbol: str) -> tuple[str, list[dict[str, Any]] | None, str | None]:
        seen: dict[int, dict[str, Any]] = {}
        cursor = start_ms
        try:
            for _ in range(200):  # 200 页 × 1000 条远超任何合约的结算次数，只用来防御接口不推进时死循环
                page = client.get_json(f"{FAPI}/fapi/v1/fundingRate?symbol={symbol}&startTime={cursor}&limit={limit}", source=FUNDING_SOURCE)
                if not isinstance(page, list) or not page:
                    break
                for item in page:
                    seen.setdefault(int(item["fundingTime"]), item)
                last = int(page[-1]["fundingTime"])
                if len(page) < limit or last >= end_ms or last + 1 <= cursor:
                    break
                cursor = last + 1
        except HttpError as e:
            return symbol, None, f"HTTP {e.status} code={e.error_code}"
        return symbol, [seen[stamp] for stamp in sorted(seen)], None

    n_ok = n_rows = 0
    unavailable: list[str] = []
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=client.gate(FUNDING_SOURCE).workers) as pool:
        for symbol, rows, error in pool.map(one, symbols):
            if rows is None:
                if unavailable_code(error):
                    unavailable.append(symbol)
                else:
                    failures.append((symbol, error or ""))
                continue
            write_json_atomic(rows, out_dir / f"{symbol}.json")
            n_ok, n_rows = n_ok + 1, n_rows + len(rows)
    write_json_atomic(
        {"dataset": "um_funding_rate", "endpoint": f"{FAPI}/fapi/v1/fundingRate", "as_of": as_of.isoformat(timespec="seconds"),
         "start_ms": start_ms, "end_ms": end_ms, "pagination": "forward by startTime, 1000 per page", "symbols": symbols,
         "unavailable": unavailable},
        out_dir / SNAPSHOT_META,
    )
    result = RestResult(
        "um_funding_rate", out_dir, as_of.isoformat(timespec="seconds"), len(symbols), n_ok, len(unavailable), n_rows, failures, unavailable
    )
    log(f"[rest] um_funding_rate：{len(symbols)} 个标的，成功 {n_ok}、REST 不认（已下架）{len(unavailable)}、失败 {len(failures)}，"
        f"{n_rows:,} 条结算记录 → {out_dir}")
    return result


def fetch_funding_info(cfg: DataExtConfig, client: HttpClient, *, as_of: datetime | None = None) -> list[dict[str, Any]]:
    """``/fapi/v1/fundingInfo``：当前结算周期与费率上下限的规则快照（只是此刻的状态，不是历史变更记录）。"""
    as_of = as_of or datetime.now(UTC)
    rules = client.get_json(f"{FAPI}/fapi/v1/fundingInfo", source=REST_SOURCE)
    write_json_atomic(
        {"as_of": as_of.isoformat(timespec="seconds"), "note": "当前规则快照；历史变更记录在免费渠道不可获得", "rules": rules},
        cfg.raw_dir("um_funding_rate") / "rules" / f"fundingInfo_{as_of.strftime('%Y%m%dT%H%M%SZ')}.json",
    )
    return rules


def rest_rows_to_frame(rows: list[list[Any]]) -> pl.DataFrame:
    """REST K 线行 → 与归档解析相同的中间表（官方 12 列布局，字段都是字符串）。"""
    frame = pl.DataFrame([[str(value) for value in row[:12]] for row in rows], schema=dict.fromkeys(KLINE_COLUMNS, pl.String), orient="row")
    return kline_from_strings(frame)[0]


def build_tail_partitions(cfg: DataExtConfig, dataset: str, *, log: Any = print) -> BuildSummary:
    """用最新 REST 快照构建当前月的分区（只含已收盘的 K 线）；该月月度归档已就绪的标的以月度归档为准，这里跳过。"""
    summary, price_only = BuildSummary(dataset), dataset in PRICE_ONLY
    snapshot = latest_snapshot(cfg, dataset)
    if snapshot is None:
        log(f"[build] {dataset}：没有 REST 快照，跳过尾部")
        return summary
    snap_dir, meta = snapshot
    period, end_ms = meta["as_of"][:7], int(meta["end_ms"])
    known = StateStore(cfg.state_path).ok_keys(dataset)
    monthly = {
        (symbol, month) for symbol, month, key in load_manifest(cfg, dataset).select("symbol", "period", "key").iter_rows()
        if month == period and (known.get(key) or {}).get("status") == "ok"
    }
    stats = load_stats(cfg, dataset)
    rest_built = {
        (symbol, month) for symbol, month, source in zip(stats["symbol"], stats["period"], stats["source"], strict=True)
        if month == period and source == "rest"
    }
    rows_out: list[dict[str, Any]] = []
    for path in sorted(snap_dir.glob("*.json")):
        if path.name == SNAPSHOT_META:
            continue
        symbol = path.stem
        target = partition_path(cfg, dataset, period, symbol)
        if (symbol, period) in monthly:
            summary.n_skipped += 1
            continue
        if (symbol, period) in rest_built and target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
            summary.n_skipped += 1
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not rows:
            summary.n_skipped += 1  # 本月 REST 没有返回任何 K 线（如已进入交割结算的合约）：没有可构建的行
            continue
        try:
            frame = rest_rows_to_frame(rows).filter(pl.col("open_time_ms") + HOUR_MS <= end_ms)  # 只保留已收盘的 K 线
            if frame.height == 0:
                summary.n_skipped += 1
                continue
            parsed = KlineStats(
                header=False, n_rows=frame.height, n_open_time_us=0, n_close_time_us=0, n_unsorted=0, n_dup_open_time=0, n_bad_time=0,
                close_offset_ms=HOUR_MS - 1,
            )
            out = kline_frame(frame, unified_symbol(dataset, symbol), price_only=price_only, source="rest")
            write_parquet_atomic(out, target)
            rows_out.append(_kline_stats_row(dataset, symbol, period, parsed, out.height, "rest"))
        except Exception as e:  # 单个标的的快照解析 / 写盘失败不中断整体
            summary.n_failed += 1
            summary.failures.append((f"{symbol} {period}", f"{type(e).__name__}: {e}"[:200]))
    summary.n_built, summary.n_rows = len(rows_out), sum(int(row["n_rows"]) for row in rows_out)
    if rows_out:
        write_parquet_atomic(_merge_stats(stats, rows_out), stats_path(cfg, dataset))
    log(f"[build] {dataset} 尾部 {period}：新建分区 {summary.n_built}、已由月度归档覆盖 / 已是最新 / 本月无数据 {summary.n_skipped}、"
        f"失败 {summary.n_failed}")
    return summary
