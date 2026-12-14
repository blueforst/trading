"""Binance Vision（``data.binance.vision``）归档桶：数据集定义、对象键规则、S3 ``ListObjectsV2`` 列举。

对象键形如 ``data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-11.zip``（旁边有 ``.zip.CHECKSUM``，内容是 sha256）；
metrics 只有日度归档 ``data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-11-30.zip``，没有月度归档。
先列举桶拿到「实际存在哪些归档」的清单，再按清单下载：不靠逐日 404 试探，覆盖率报告里的「缺失」也因此是确定的。
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

from .http import HttpClient

CDN_ORIGIN = "https://data.binance.vision"  # 归档直链 = 域名 + 对象键（对象键本身以 data/ 开头）
LIST_ENDPOINT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PAGE_SIZE = 1000
SOURCE = "vision"  # 归档与列举同属一个数据源，共用同一个并发闸门


@dataclass(frozen=True)
class DatasetSpec:
    market: str  # um | spot
    freq: str  # monthly | daily
    name: str  # 归档目录名
    interval: str | None  # K 线类数据集的周期；资金费率与 metrics 为 None


DATASETS: dict[str, DatasetSpec] = {
    "um_klines_1h": DatasetSpec("um", "monthly", "klines", "1h"),
    "spot_klines_1h": DatasetSpec("spot", "monthly", "klines", "1h"),
    "um_mark_price_1h": DatasetSpec("um", "monthly", "markPriceKlines", "1h"),
    "um_premium_index_1h": DatasetSpec("um", "monthly", "premiumIndexKlines", "1h"),
    "um_index_price_1h": DatasetSpec("um", "monthly", "indexPriceKlines", "1h"),
    "um_funding_rate": DatasetSpec("um", "monthly", "fundingRate", None),
    "metrics_5m": DatasetSpec("um", "daily", "metrics", None),
}
KEY_PARTS_RE = re.compile(r"([^/]+)-([A-Za-z0-9]+)-(\d{4}-\d{2}(?:-\d{2})?)\.(zip|zip\.CHECKSUM)$")
MONTHLY_DATASETS: tuple[str, ...] = tuple(name for name, spec in DATASETS.items() if spec.freq == "monthly")


def market_prefix(market: str) -> str:
    """归档路径里的市场前缀（与 :func:`src.data.ingest.market_prefix` 一致）。"""
    market = market.lower()
    if market in ("um", "future", "futures", "swap"):
        return "futures/um"
    if market == "cm":
        return "futures/cm"
    if market == "spot":
        return "spot"
    raise ValueError(f"Unsupported Binance Vision market: {market}")


def dataset_prefix(dataset: str, symbol: str | None = None) -> str:
    """数据集（可再限定到单个标的）在桶里的前缀。周期目录只出现在标的目录之下，所以列数据集下的标的时不带周期。"""
    spec = DATASETS[dataset]
    parts = ["data", market_prefix(spec.market), spec.freq, spec.name]
    if symbol is not None:
        parts.append(symbol)
        if spec.interval:
            parts.append(spec.interval)
    return "/".join(parts) + "/"


def file_stem(dataset: str, symbol: str, period: str) -> str:
    """归档文件名（不含 ``.zip``）：K 线类用周期（``BTCUSDT-1h-2026-11``），其余用数据集名（``BTCUSDT-fundingRate-2026-11``）。"""
    spec = DATASETS[dataset]
    return f"{symbol}-{spec.interval or spec.name}-{period}"


def archive_key(dataset: str, symbol: str, period: str) -> str:
    return dataset_prefix(dataset, symbol) + file_stem(dataset, symbol, period) + ".zip"


def archive_url(key: str) -> str:
    """归档直链：``https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-11.zip``。"""
    return f"{CDN_ORIGIN}/{key}"


def checksum_url(key: str) -> str:
    return f"{CDN_ORIGIN}/{key}.CHECKSUM"


def parse_key(key: str) -> tuple[str, str, bool] | None:
    """对象键 → ``(标的, 周期, 是否 CHECKSUM)``；不是归档对象（如 ``.README.txt``）返回 ``None``。

    标取自文件名前缀（K 线类键的上一级目录是周期 ``1h`` 而不是标的）：``…/BTCUSDT/1h/BTCUSDT-1h-2026-11.zip``。
    """
    match = KEY_PARTS_RE.search(key)
    return (match.group(1), match.group(3), match.group(4) == "zip.CHECKSUM") if match else None


@dataclass(frozen=True)
class ArchiveRef:
    """归档桶里的一个 zip 对象。``symbol`` 是归档目录名（``BTCUSDT``），``period`` 是 ``YYYY-MM`` 或 ``YYYY-MM-DD``。"""

    dataset: str
    symbol: str
    period: str
    key: str
    size: int | None
    last_modified: str | None
    has_checksum: bool
    etag_md5: str | None = None  # 桶里 ETag 给出的内容 MD5（见 :func:`content_md5`），下载后据此校验

    @property
    def url(self) -> str:
        return archive_url(self.key)

    @property
    def checksum(self) -> str | None:
        return checksum_url(self.key) if self.has_checksum else None

    @property
    def file_name(self) -> str:
        return file_stem(self.dataset, self.symbol, self.period) + ".zip"


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    last_modified: str | None
    etag: str | None = None  # 单段上传对象的 ETag 就是内容 MD5（分段上传的带 ``-``，不能当 MD5 用）


def content_md5(etag: str | None) -> str | None:
    """ETag 是 32 位十六进制（单段上传）时返回它，可当作内容的 MD5 用来校验下载；否则 ``None``。"""
    text = (etag or "").strip().strip('"')
    return text.lower() if re.fullmatch(r"[0-9a-fA-F]{32}", text) else None


def _tag(elem: Any) -> str:
    return elem.tag.rsplit("}", 1)[-1]


def _list_page(client: HttpClient, prefix: str, delimiter: str | None, token: str | None) -> tuple[list[ObjectInfo], list[str], str | None]:
    """ListObjectsV2 的一页：返回 ``(对象, 子目录名, 下一页 token)``。"""
    params: dict[str, str] = {"list-type": "2", "prefix": prefix, "max-keys": str(PAGE_SIZE)}
    if delimiter:
        params["delimiter"] = delimiter
    if token:
        params["continuation-token"] = token
    root = ET.fromstring(client.get(f"{LIST_ENDPOINT}?{urlencode(params)}", source=SOURCE))
    objects: list[ObjectInfo] = []
    dirs: list[str] = []
    next_token: str | None = None
    for elem in root:
        tag = _tag(elem)
        if tag == "Contents":
            fields = {_tag(child): child.text for child in elem}
            objects.append(ObjectInfo(fields.get("Key", ""), int(fields.get("Size") or 0), fields.get("LastModified"), fields.get("ETag")))
        elif tag == "CommonPrefixes":
            prefix_text = next((child.text for child in elem if _tag(child) == "Prefix"), None)
            if prefix_text:
                dirs.append(prefix_text.rstrip("/").rsplit("/", 1)[-1])
        elif tag == "NextContinuationToken":
            next_token = elem.text
    return objects, dirs, next_token


def list_objects(client: HttpClient, prefix: str, *, delimiter: str | None = None) -> list[ObjectInfo]:
    """逐页列举一个前缀下的全部对象（``delimiter='/'`` 时每页只有一级子目录，对象列表为空）。"""
    token: str | None = None
    out: list[ObjectInfo] = []
    while True:
        objects, _, token = _list_page(client, prefix, delimiter, token)
        out.extend(objects)
        if token is None:
            return out


def list_symbol_dirs(client: HttpClient, dataset: str) -> list[str]:
    """数据集下留有归档的全部标的目录名（含已下架），升序。"""
    _, dirs, token = _list_page(client, dataset_prefix(dataset), "/", None)
    while token is not None:
        _, more, token = _list_page(client, dataset_prefix(dataset), "/", token)
        dirs.extend(more)
    return sorted(set(dirs))


def list_archives(client: HttpClient, dataset: str, symbol: str) -> list[ArchiveRef]:
    """一个标的在某数据集下的全部 zip 归档（附带桶里记录的大小 / 修改时间与是否有 CHECKSUM）。"""
    zips: dict[str, ObjectInfo] = {}
    checksums: set[str] = set()
    for obj in list_objects(client, dataset_prefix(dataset, symbol)):
        parsed = parse_key(obj.key)
        if parsed is None:
            continue
        if parsed[2]:
            checksums.add(obj.key[: -len(".CHECKSUM")])
        else:
            zips[obj.key] = obj
    return [
        ArchiveRef(dataset, parsed[0], parsed[1], key, obj.size, obj.last_modified, key in checksums, content_md5(obj.etag))
        for key, obj in sorted(zips.items())
        if (parsed := parse_key(key)) is not None
    ]
