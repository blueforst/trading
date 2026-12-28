"""【数据扩展底座 · Batch 3】Phase 29 Track 1 四大免费跨市场数据源的采集、封存截断与落盘（docs/PHASE29_REGISTER.md 第 3.2 节、口径 K29-2 ~ K29-7）。

四个源全部零 API Key，时间一律 UTC，只落 ``2026-06-01`` 之前的数据（``2026-06-01`` 起是封存盲测集）：

* ``fred``：FRED 六条 TradFi 宏观日频序列（``VIXCLS / DGS10 / DGS2 / DTWEXBGS / BAMLH0A0HYM2 / NASDAQCOM``），每条序列一个采集单元；
  ``available_time = obs_date + 2 个自然日 00:00 UTC``（正式），另留 ``available_time_sens = obs_date + 3 个自然日``；
* ``cm``：Binance COIN-M 季度交割合约（``^(BTCUSD|ETHUSD)_\\d{6}$``）与永续（``BTCUSD_PERP / ETHUSD_PERP``）1H 月度归档，
  每个归档都与桶里的 ``.CHECKSUM`` 核对 sha256；``available_time = open_time + 1h``；
* ``funding``：Deribit ``BTC-PERPETUAL / ETH-PERPETUAL`` 小时资金费（``get_funding_rate_history``，每页 720 小时、两端都含），
  ``available_time = timestamp``；
* ``defillama``：DefiLlama 全网 / Ethereum / Solana TVL 与全网 DEX 现货成交量（四个端点各一个单元），响应里封存线之后的行在内存里按日期
  丢弃后才落盘；``available_time = snap_date + 1 个自然日 00:00 UTC``（正式），另留 ``available_time_sens = snap_date + 2 个自然日``。

落盘根 ``data_ext/batch3/``：原始快照在 ``raw/``，规范化长表在每个数据集目录（每个序列 / 合约 / 品种 / 端点一个 Parquet），逐单元的状态在
``_state.sqlite``（断点续传只补状态不是 ``ok`` / ``missing`` 的单元）。采集分两步：先下载（可续传，只写状态与原始快照），再从原始快照
**整体重建**长表（每次从零重建、逐文件原子写，结果与下载顺序无关）。每一处落盘与读回都先过 :func:`assert_before_seal`；出现封存线
之后的记录直接抛 :class:`SealBreach`，不落盘。

采集（:func:`download_units`）、HTTP 客户端、状态库、原子写、发布锁、发布日志与内容证据这些与数据集无关的叶子全部复用
:mod:`src.data_ext.batch2`；数据集相关的发布层（带证据的发布日志、两次改名切换、覆盖缩减 / 丢键拒发布、只读闸门、显式恢复与清理）按
「每个数据集一份落地规格」:class:`Landing` 表驱动地移植在本模块里，口径与 Batch 2 第三轮独立验收后的版本相同；``batch2.py`` 零改动。
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qs

import polars as pl

from ..config import DEV_SEALED_FROM, UTC
from .batch2 import (
    COMPLETE, HOUR_MS, Handler, IngestSettings, PARTIAL, PUBLISH_FORMAT, LEFTOVER_PREFIXES, LEFTOVER_ROLES, PublicationBusy, PublicationInterrupted,
    PublishRefused, RawCheck, SealBreach as SealBreach, SETTLED_STATUSES, STATUS_FAILED, STATUS_MISSING, STATUS_OK, TS, UNAVAILABLE, Unit, _build_stamp, _canonical_keys,
    _candidates_text, _content_digest, _deterministic_zip, _download, _evidenced, _folder_facts, _intact, _keys_digest, _load_journal, _manifest_problems,
    _move_aside, _now, _premium_csv, _raw_intact, _readable_rows, _remove, _rename_dir, _rows, _same_coverage, _sizes, _write_journal, assert_before_seal,
    dataset_dir, epoch_ms, hourly_pages, landing_summary, lock_busy, publication_lock, publish_journal, raw_dir, source_status,
    staging_area, state_path, unit_counts,
)
from .batch2 import _stamp  # noqa: E402 - 分页单元键里的时间戳格式与 Batch 2 相同
from .build import kline_frame
from .config import DataExtConfig
from .http import HttpClient, Response
from .ingest import sha256_hex
from .parsers import ArchiveError, csv_member, parse_kline_csv
from .state import StateBusy, StateMissing, StateSnapshot, StateStore, read_snapshot
from .util import count_files, dir_size_bytes, write_json_atomic, write_parquet_atomic
from .vision import CDN_ORIGIN, SOURCE as VISION_SOURCE, _list_page, list_objects

BATCH3_DIR = "batch3"
FRED_FIRST = datetime(2019, 1, 1, tzinfo=UTC)
CM_FIRST = datetime(2020, 9, 1, tzinfo=UTC)
DEV_START = datetime(2020, 1, 1, tzinfo=UTC)
DEV_END = datetime(2026, 5, 31, 23, tzinfo=UTC)
SEALED_FIRST_DATE = DEV_SEALED_FROM.date()
DEV_LAST_DATE = SEALED_FIRST_DATE - timedelta(days=1)
CM_FIRST_MONTH, CM_LAST_MONTH = "2020-09", "2026-05"
DAY_MS = 86_400_000

SOURCES: tuple[str, ...] = ("fred", "cm", "funding", "defillama")
DATASET_OF: dict[str, str] = {
    "fred": "fred_macro_1d", "cm": "binance_cm_quarterly_1h",
    "funding": "deribit_perp_funding_1h", "defillama": "defillama_onchain_1d",
}
SOURCE_OF: dict[str, str] = {dataset: source for source, dataset in DATASET_OF.items()}

FRED_ENDPOINT = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SERIES: tuple[str, ...] = ("VIXCLS", "DGS10", "DGS2", "DTWEXBGS", "BAMLH0A0HYM2", "NASDAQCOM")
FRED_LAG_DAYS, FRED_SENS_LAG_DAYS, FRED_RATE_PER_SEC = 2, 3, 2.0
CM_PREFIX = "data/futures/cm/monthly/klines/"
CM_QUARTERLY = re.compile(r"^(BTCUSD|ETHUSD)_\d{6}$")
CM_PERP = re.compile(r"^(BTCUSD|ETHUSD)_PERP$")
CM_RATE_PER_SEC = 30.0  # 归档源沿用 configs/data_ext.yaml 的 rate_per_sec（闸门在客户端上设置）
CM_DTE_RANGE = (14.0, 180.0)  # 有效合约的剩余到期天数闭区间（避开交割最后两周的基差收敛噪音）
CM_BASIS_CLIP = 1.50  # 年化基差的截断
CM_DELIVERY_HOUR = 8  # Binance COIN-M 季度合约的交割时刻：交割日 08:00 UTC
FUNDING_ENDPOINT = "https://www.deribit.com/api/v2/public/get_funding_rate_history"
FUNDING_INSTRUMENTS: tuple[str, ...] = ("BTC-PERPETUAL", "ETH-PERPETUAL")
FUNDING_PAGE_HOURS = 720  # 闭区间 [a, a + 719h]：恰 720 行（接口两端都含；实测不截断）
FUNDING_RATE_PER_SEC = 4.0
LLAMA_ENDPOINTS: dict[str, str] = {
    "total_tvl": "https://api.llama.fi/v2/historicalChainTvl",
    "eth_tvl": "https://api.llama.fi/v2/historicalChainTvl/Ethereum",
    "sol_tvl": "https://api.llama.fi/v2/historicalChainTvl/Solana",
    "dex_vol": "https://api.llama.fi/overview/dexs?excludeTotalDataChart=false&excludeTotalDataChartBreakdown=true",
}
LLAMA_LAG_DAYS, LLAMA_SENS_LAG_DAYS, LLAMA_RATE_PER_SEC = 1, 2, 2.0


@dataclass(frozen=True)
class SourceSpec:
    """一个源的登记常数（与 docs/phase29_matrix.yaml 的 ``track1_batch3_external_data.sources`` 逐项一致，测试锁定）。"""

    dataset: str
    start: datetime
    end: datetime
    granularity: str  # "1h" | "1d"
    lag_days: int  # 正式因果滞后（自然日；小时频源为 0，含义写在 causal_lag 里）
    sensitivity_lag_days: int  # 敏感性对照列的滞后（自然日）
    rate_per_sec: float
    causal_lag: str


SPECS: dict[str, SourceSpec] = {
    "fred": SourceSpec(DATASET_OF["fred"], FRED_FIRST, datetime(2026, 5, 31, 23, tzinfo=UTC), "1d", FRED_LAG_DAYS, FRED_SENS_LAG_DAYS, FRED_RATE_PER_SEC, "2d"),
    "cm": SourceSpec(DATASET_OF["cm"], CM_FIRST, DEV_END, "1h", 0, 0, CM_RATE_PER_SEC, "1h_closed_bar"),
    "funding": SourceSpec(DATASET_OF["funding"], DEV_START, DEV_END, "1h", 0, 0, FUNDING_RATE_PER_SEC, "exact_timestamp"),
    "defillama": SourceSpec(DATASET_OF["defillama"], DEV_START, datetime(2026, 5, 31, 23, tzinfo=UTC), "1d", LLAMA_LAG_DAYS, LLAMA_SENS_LAG_DAYS, LLAMA_RATE_PER_SEC, "1d"),
}

# --------------------------------------------------------------------------------------
# 落地规格（每个数据集一份）
# --------------------------------------------------------------------------------------
FRED_SCHEMA: dict[str, pl.DataType] = {"series": pl.String, "obs_date": pl.Date, "value": pl.Float64, "available_time": TS, "available_time_sens": TS}
CM_SCHEMA: dict[str, pl.DataType] = {
    "contract": pl.String, "open_time": TS, "close_time": TS, "available_time": TS,
    "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64,
}
FUNDING_SCHEMA: dict[str, pl.DataType] = {
    "instrument": pl.String, "stamp": TS, "available_time": TS, "interest_1h": pl.Float64, "interest_8h": pl.Float64, "index_price": pl.Float64,
}
LLAMA_SCHEMA: dict[str, pl.DataType] = {"name": pl.String, "snap_date": pl.Date, "value": pl.Float64, "available_time": TS, "available_time_sens": TS}


@dataclass(frozen=True)
class Landing:
    """一个数据集的落地规格：唯一键、Schema、时间列（封存断言与排序）、分组列（每组一个 Parquet ``<组>.parquet``）与原始快照后缀。
    状态库的键恒为 ``<组>/<名>``，原始快照恒在 ``raw/<数据集>/<组>/<名><后缀>``（:meth:`unit_of_key` 与各 ``*_units`` 的键规则互逆）。"""

    dataset: str
    keys: tuple[str, ...]
    schema: dict[str, pl.DataType]
    stamp: str
    label: str
    suffix: str  # 原始快照后缀；``""`` 表示路径由 ``raw_of`` 给出
    raw_of: Callable[[str, str], str] | None = None  # (组, 名) → 原始快照相对 ``raw/<数据集>/`` 的路径；缺省 ``<组>/<名><后缀>``

    def raw_rel(self, label: str, name: str) -> str:
        return self.raw_of(label, name) if self.raw_of else f"{label}/{name}{self.suffix}"

    def unit_of_key(self, key: str) -> Unit | None:
        label, slash, name = key.partition("/")
        if not slash or not label or not name or "/" in name:
            return None
        return Unit(self.dataset, key, "", f"raw/{self.dataset}/{self.raw_rel(label, name)}", label, name if self.raw_of else "")

    def partition(self, key: str) -> str:
        return f"{key.split('/', 1)[0]}.parquet"

    def landed(self, frames: list[pl.DataFrame]) -> pl.DataFrame:
        """一组原始页解析结果 → 落盘时的样子：按唯一键去重保留最后一条、按时间列升序、统一成登记的 Schema。"""
        out = frames[0] if len(frames) == 1 else pl.concat(frames, how="vertical")
        out = out.unique(subset=list(self.keys), keep="last", maintain_order=True).sort([self.stamp, self.label])
        return out.select([pl.col(name).cast(dtype) for name, dtype in self.schema.items()])


LANDING: dict[str, Landing] = {
    DATASET_OF["fred"]: Landing(DATASET_OF["fred"], ("series", "obs_date"), FRED_SCHEMA, "obs_date", "series", ".csv"),
    DATASET_OF["cm"]: Landing(DATASET_OF["cm"], ("contract", "open_time"), CM_SCHEMA, "open_time", "contract", "", raw_of=lambda contract, period: f"{contract}/{contract}-1h-{period}.zip"),
    DATASET_OF["funding"]: Landing(DATASET_OF["funding"], ("instrument", "stamp"), FUNDING_SCHEMA, "stamp", "instrument", ".json"),
    DATASET_OF["defillama"]: Landing(DATASET_OF["defillama"], ("name", "snap_date"), LLAMA_SCHEMA, "snap_date", "name", ".json"),
}


def batch3_root(data_ext_root: str | Path) -> Path:
    return Path(data_ext_root) / BATCH3_DIR


def manifest_dir(root: Path) -> Path:
    return root / "_manifest"


def summary_path(root: Path) -> Path:
    return manifest_dir(root) / "batch3_ingest_summary.json"


# --------------------------------------------------------------------------------------
# 解析器（原始响应 → 规范化长表）；每一步都先在内存里丢弃封存线之后的记录
# --------------------------------------------------------------------------------------
def _shift_days(column: str, lag_days: int) -> pl.Expr:
    # Date 的物理表示是自纪元的天数：先放宽到 Int64 再乘 86,400,000 毫秒（Int32 会溢出）
    return pl.from_epoch(pl.col(column).cast(pl.Int64) * DAY_MS + lag_days * DAY_MS, time_unit="ms").dt.replace_time_zone("UTC").cast(TS)


def _daily_frame(label: str, column: str, rows: list[tuple[str, date, float]], schema: dict[str, pl.DataType], lag_days: int, sens_days: int, what: str) -> pl.DataFrame:
    frame = pl.DataFrame(
        {label: [row[0] for row in rows], column: [row[1] for row in rows], "value": [row[2] for row in rows]},
        schema={label: pl.String, column: pl.Date, "value": pl.Float64},
    )
    out = frame.with_columns(_shift_days(column, lag_days).alias("available_time"), _shift_days(column, sens_days).alias("available_time_sens"))
    out = out.unique(subset=[label, column], keep="last", maintain_order=True).sort([column, label])
    assert_before_seal(out[column], what=what)
    return out.select([pl.col(field).cast(dtype) for field, dtype in schema.items()])


def truncate_fred(blob: bytes, series: str) -> tuple[bytes, int]:
    """FRED CSV 响应 → ``(截断后的 CSV, 被丢弃的封存行数)``：只保留 ``observation_date`` 早于封存线的行，落盘的原始快照就是截断后的文本。"""
    lines = blob.decode("utf-8-sig").splitlines()
    head = lines[0].split(",") if lines else []
    if len(head) < 2 or head[0] != "observation_date" or head[1] != series:
        raise ValueError(f"FRED {series} 的响应表头不是 observation_date,{series}：{lines[:1]}")
    kept, dropped = [lines[0]], 0
    for line in lines[1:]:
        if not line.strip():
            continue
        if date.fromisoformat(line.split(",", 1)[0]) >= SEALED_FIRST_DATE:
            dropped += 1  # 封存线之后的观测在内存里丢弃
            continue
        kept.append(line)
    return ("\n".join(kept) + "\n").encode("utf-8"), dropped


def parse_fred_csv(blob: bytes, series: str) -> pl.DataFrame:
    """（已截断的）FRED CSV → 长表。表头必须是 ``observation_date,<series>``；FRED 的缺值记号 ``.`` 与解析不了的值跳过（不虚构观测）。"""
    rows = [row for row in csv.reader(io.StringIO(blob.decode("utf-8-sig"))) if row]
    if not rows or rows[0][:2] != ["observation_date", series]:
        raise ValueError(f"FRED {series} 的 CSV 表头不是 observation_date,{series}：{rows[:1]}")
    out: list[tuple[str, date, float]] = []
    for row in rows[1:]:
        if len(row) != 2:
            raise ValueError(f"FRED {series} 的 CSV 行不是 2 列：{row}")
        try:
            value = float(row[1])
        except ValueError:
            continue
        out.append((series, date.fromisoformat(row[0]), value))
    return _daily_frame("series", "obs_date", out, FRED_SCHEMA, FRED_LAG_DAYS, FRED_SENS_LAG_DAYS, f"FRED {series}")


def cm_expiry(contract: str) -> datetime:
    """季度合约代码 → 交割时刻（交割日 08:00 UTC）。"""
    if not CM_QUARTERLY.fullmatch(contract):
        raise ValueError(f"不是季度交割合约代码：{contract}")
    return datetime(2000 + int(contract[-6:-4]), int(contract[-4:-2]), int(contract[-2:]), CM_DELIVERY_HOUR, tzinfo=UTC)


def parse_cm_zip(blob: bytes, contract: str, period: str) -> pl.DataFrame:
    """COIN-M 季度 / 永续合约的月度 1H 归档 → 长表（zip 自带 CRC32；整份归档的 K 线都必须属于该月）。"""
    frame, _ = parse_kline_csv(csv_member(blob))
    out = kline_frame(frame, contract, price_only=False).drop("source")
    year, month = int(period[:4]), int(period[5:7])
    if not bool(((out["open_time"].dt.year() * 12 + out["open_time"].dt.month() - 1) == year * 12 + month - 1).all()):
        raise ArchiveError(f"归档 {contract}-1h-{period} 里有不属于该月的 K 线（防错档）")
    assert_before_seal(out["open_time"], what=f"COIN-M 归档 {contract}-1h-{period}")
    return out.select(
        pl.col("symbol").alias("contract"), *[pl.col(name) for name in ("open_time", "close_time", "available_time", "open", "high", "low", "close", "volume")]
    ).select([pl.col(name).cast(dtype) for name, dtype in CM_SCHEMA.items()])


def truncate_funding(blob: bytes, instrument: str) -> tuple[bytes, int]:
    """Deribit ``get_funding_rate_history`` 的一页 ``{"result": [{"timestamp", "interest_1h", "interest_8h", "index_price", ...}, ...]}`` →
    ``(截断后的列表 JSON, 被丢弃的封存行数)``。响应报错或带 ``continuation``（页被截断）直接报错。"""
    payload = json.loads(blob)
    if not isinstance(payload, dict) or payload.get("error") or payload.get("continuation") or not isinstance(payload.get("result"), list):
        raise ValueError(f"Deribit {instrument} 的响应不是成功结果或带 continuation：{str(payload)[:160]}")
    seal, kept, dropped = epoch_ms(DEV_SEALED_FROM), [], 0
    for item in payload["result"]:
        stamp = int(item["timestamp"])
        if stamp >= seal:
            dropped += 1
            continue
        if stamp % HOUR_MS:
            raise ValueError(f"Deribit {instrument} 的时间戳 {stamp} 不在整点边界上")
        kept.append({"timestamp": stamp, "interest_1h": float(item["interest_1h"]), "interest_8h": float(item["interest_8h"]), "index_price": float(item["index_price"])})
    return json.dumps(kept).encode("utf-8"), dropped


def parse_funding_page(blob: bytes, instrument: str) -> pl.DataFrame:
    """（已截断的）Deribit 资金费页 → 长表：``stamp = available_time = timestamp``（口径 K29-5：该小时的小时资金在 timestamp 已知）。"""
    items = json.loads(blob)
    if not isinstance(items, list):
        raise ValueError(f"Deribit {instrument} 的快照不是列表")
    rows = [(int(item["timestamp"]), float(item["interest_1h"]), float(item["interest_8h"]), float(item["index_price"])) for item in items]
    frame = pl.DataFrame(
        {"instrument": [instrument] * len(rows), "stamp_ms": [row[0] for row in rows], "interest_1h": [row[1] for row in rows],
         "interest_8h": [row[2] for row in rows], "index_price": [row[3] for row in rows]},
        schema={"instrument": pl.String, "stamp_ms": pl.Int64, "interest_1h": pl.Float64, "interest_8h": pl.Float64, "index_price": pl.Float64},
    )
    stamp = pl.from_epoch(pl.col("stamp_ms"), time_unit="ms").dt.replace_time_zone("UTC").cast(TS)
    out = frame.with_columns(stamp.alias("stamp"), stamp.alias("available_time")).unique(subset=["stamp"], keep="last", maintain_order=True).sort("stamp")
    assert_before_seal(out["stamp"], what=f"Deribit {instrument} 资金费")
    return out.select([pl.col(name).cast(dtype) for name, dtype in FUNDING_SCHEMA.items()])


def truncate_defillama(blob: bytes, name: str) -> tuple[bytes, int]:
    """DefiLlama 整表响应 → ``(截断后的 JSON, 被丢弃的封存行数)``。

    ``total_tvl / eth_tvl / sol_tvl`` 是 ``[{"date": 纪元秒, "tvl": x}, ...]``；``dex_vol`` 是带 ``totalDataChart: [[纪元秒, 成交量], ...]`` 的字典，
    其余键都是「当前」统计量（封存之后的信息），落盘的原始快照只留截断后的图表。只按 ``date`` 与封存线比较，封存线之后的数值不取。"""
    payload = json.loads(blob)
    seal = epoch_ms(DEV_SEALED_FROM) // 1000
    if name == "dex_vol":
        chart = payload.get("totalDataChart") if isinstance(payload, dict) else None
        if not isinstance(chart, list):
            raise ValueError(f"DefiLlama {name} 的响应里没有 totalDataChart：{str(payload)[:160]}")
        kept = [item for item in chart if int(str(item[0])) < seal]
        return json.dumps({"totalDataChart": kept}).encode("utf-8"), len(chart) - len(kept)
    if not isinstance(payload, list):
        raise ValueError(f"DefiLlama {name} 的响应不是列表：{str(payload)[:160]}")
    kept = [{"date": int(str(item["date"])), "tvl": float(item["tvl"])} for item in payload if int(str(item["date"])) < seal]
    return json.dumps(kept).encode("utf-8"), len(payload) - len(kept)


def parse_defillama(blob: bytes, name: str) -> pl.DataFrame:
    """（已截断的）DefiLlama 快照 → 长表：``snap_date`` 是 UTC 00:00 的纪元秒所在的日期，``available_time = snap_date + lag 天 00:00 UTC``。"""
    payload = json.loads(blob)
    chart = payload.get("totalDataChart") if name == "dex_vol" else payload
    if not isinstance(chart, list):
        raise ValueError(f"DefiLlama {name} 的快照不是列表")
    rows: list[tuple[str, date, float]] = []
    for item in chart:
        seconds, value = (int(str(item[0])), float(item[1])) if name == "dex_vol" else (int(str(item["date"])), float(item["tvl"]))
        if seconds % 86_400:
            raise ValueError(f"DefiLlama {name} 的快照时间戳 {seconds} 不在 UTC 00:00 边界上")
        rows.append((name, datetime.fromtimestamp(seconds, tz=UTC).date(), value))
    return _daily_frame("name", "snap_date", rows, LLAMA_SCHEMA, LLAMA_LAG_DAYS, LLAMA_SENS_LAG_DAYS, f"DefiLlama {name}")


def _parse_of(landing: Landing) -> Callable[[Unit, bytes], pl.DataFrame]:
    parsers: dict[str, Callable[[Unit, bytes], pl.DataFrame]] = {
        DATASET_OF["fred"]: lambda unit, blob: parse_fred_csv(blob, unit.symbol),
        DATASET_OF["cm"]: lambda unit, blob: parse_cm_zip(blob, unit.symbol, unit.period),
        DATASET_OF["funding"]: lambda unit, blob: parse_funding_page(blob, unit.symbol),
        DATASET_OF["defillama"]: lambda unit, blob: parse_defillama(blob, unit.symbol),
    }
    return parsers[landing.dataset]


# --------------------------------------------------------------------------------------
# 采集单元与计划
# --------------------------------------------------------------------------------------
def fred_units(*, series: tuple[str, ...] = FRED_SERIES, start: datetime | None = None, end: datetime | None = None) -> list[Unit]:
    spec = SPECS["fred"]
    low, high = (start or spec.start).date(), (end or spec.end).date()
    return [
        Unit(spec.dataset, f"{name}/all", f"{FRED_ENDPOINT}?id={name}&cosd={low:%Y-%m-%d}&coed={high:%Y-%m-%d}", f"raw/{spec.dataset}/{name}/all.csv", name)
        for name in series
    ]


def cm_contract_dirs(client: HttpClient) -> tuple[list[str], list[str]]:
    """S3 ``data/futures/cm/monthly/klines/`` 下匹配登记正则的合约目录：(季度交割合约, 永续)，各自升序。"""
    _, dirs, token = _list_page(client, CM_PREFIX, "/", None)
    while token is not None:
        _, more, token = _list_page(client, CM_PREFIX, "/", token)
        dirs.extend(more)
    names = sorted(set(dirs))
    return [name for name in names if CM_QUARTERLY.fullmatch(name)], [name for name in names if CM_PERP.fullmatch(name)]


def cm_archive_months(client: HttpClient, contract: str) -> list[str]:
    """一个合约在桶里留有的 1H 月度归档（只取登记窗口 ``2020-09 ~ 2026-05`` 里的月份；之后的月份一个字节不取）。"""
    pattern = re.compile(rf"{re.escape(contract)}-1h-(\d{{4}}-\d{{2}})\.zip$")
    months = {match.group(1) for obj in list_objects(client, f"{CM_PREFIX}{contract}/1h/") if (match := pattern.fullmatch(obj.key.rsplit("/", 1)[-1]))}
    return sorted(month for month in months if CM_FIRST_MONTH <= month <= CM_LAST_MONTH)


def cm_unit(contract: str, period: str) -> Unit:
    key = f"{CM_PREFIX}{contract}/1h/{contract}-1h-{period}.zip"
    return Unit(SPECS["cm"].dataset, f"{contract}/{period}", f"{CDN_ORIGIN}/{key}", f"raw/{SPECS['cm'].dataset}/{contract}/{contract}-1h-{period}.zip", contract, period)


def cm_units(client: HttpClient | None = None, contracts: Iterable[str] | None = None, months: Mapping[str, Iterable[str]] | None = None) -> list[Unit]:
    """COIN-M 季度合约 + 永续的采集单元：每个 (合约, 自然月) 一个归档。给了 ``client`` 就按 S3 列举取桶里实际有的月份；
    没给（离线核对）时 ``contracts`` / ``months`` 必须给全。"""
    if client is None:
        if contracts is None or months is None:
            raise ValueError("cm_units：不联网时必须给出 contracts 与 months")
        return [cm_unit(contract, period) for contract in sorted(contracts) for period in sorted(set(months[contract]))]
    quarterly, perps = cm_contract_dirs(client)
    return [cm_unit(contract, period) for contract in [*quarterly, *perps] for period in cm_archive_months(client, contract)]


def funding_units(*, instruments: tuple[str, ...] = FUNDING_INSTRUMENTS, start: datetime | None = None, end: datetime | None = None) -> list[Unit]:
    spec, units = SPECS["funding"], []
    for instrument in instruments:
        for low, high in hourly_pages(start or spec.start, end or spec.end, FUNDING_PAGE_HOURS):
            name = f"{_stamp(low)}_{_stamp(high)}"
            query = f"instrument_name={instrument}&start_timestamp={epoch_ms(low)}&end_timestamp={epoch_ms(high)}"
            units.append(Unit(spec.dataset, f"{instrument}/{name}", f"{FUNDING_ENDPOINT}?{query}", f"raw/{spec.dataset}/{instrument}/{name}.json", instrument, start=low, end=high))
    return units


def defillama_units(*, names: tuple[str, ...] = tuple(LLAMA_ENDPOINTS)) -> list[Unit]:
    spec = SPECS["defillama"]
    return [Unit(spec.dataset, f"{name}/all", LLAMA_ENDPOINTS[name], f"raw/{spec.dataset}/{name}/all.json", name) for name in names]


def plan_units(source: str, client: HttpClient | None = None, state: StateStore | None = None) -> list[Unit]:
    """一个源的采集计划（采集与只读核对共用同一份）。``cm`` 的计划来自 S3 列举；不联网的只读核对没有列举时，计划 = 状态库里已登记的单元。"""
    if source == "fred":
        return fred_units()
    if source == "funding":
        return funding_units()
    if source == "defillama":
        return defillama_units()
    if source == "cm":
        if client is not None:
            return cm_units(client)
        if state is None:
            raise ValueError("plan_units：cm 不联网时必须给状态库")
        landing = LANDING[SPECS["cm"].dataset]
        units = [landing.unit_of_key(key) for key in sorted(state.ok_keys(landing.dataset))]
        if any(unit is None for unit in units):
            raise ValueError("状态库里有不是 cm 采集单元的键")
        return [unit for unit in units if unit is not None]
    raise ValueError(f"未登记的源：{source!r}")


# --------------------------------------------------------------------------------------
# 下载处理器
# --------------------------------------------------------------------------------------
def fred_handler(client: HttpClient) -> Handler:
    def handle(unit: Unit) -> tuple[bytes | None, int]:
        blob = client.get(unit.url, source="fred")
        if blob is None:
            raise ValueError(f"{unit.key}：HTTP 404（这一序列本应存在）")
        truncated, _ = truncate_fred(blob, unit.symbol)
        return truncated, parse_fred_csv(truncated, unit.symbol).height
    return handle


def cm_handler(client: HttpClient) -> Handler:
    """月度归档：GET zip（404 → ``missing``）→ GET 同名 ``.CHECKSUM`` 核对 sha256 → 解析校验。没有 ``.CHECKSUM`` 或核对不上都不是 ``ok``。"""

    def handle(unit: Unit) -> tuple[bytes | None, int]:
        blob = client.get(unit.url, source=VISION_SOURCE)
        if blob is None:
            return None, 0
        text = client.get(unit.url + ".CHECKSUM", source=VISION_SOURCE)
        parts = text.decode("ascii", "replace").split() if text else []
        if not parts:
            raise ArchiveError(f"桶里没有 {unit.key}.CHECKSUM，无法核对")
        digest = sha256_hex(blob)
        if parts[0].lower() != digest:
            raise ArchiveError(f"sha256 与 .CHECKSUM 不符：收到 {digest[:12]}…，官方 {parts[0][:12]}…（{unit.key}）")
        return blob, parse_cm_zip(blob, unit.symbol, unit.period).height, True
    return handle


def _page(client: HttpClient, gate: str, truncate: Callable[[bytes, str], tuple[bytes, int]], parse: Callable[[bytes, str], pl.DataFrame]) -> Handler:
    """REST 单元：GET → 在内存里截断 → 解析（解析器自带封存断言）→ 原样落盘截断后的响应。404 在这里不是确定结果，按失败处理。"""

    def handle(unit: Unit) -> tuple[bytes | None, int]:
        blob = client.get(unit.url, source=gate)
        if blob is None:
            raise ValueError(f"{unit.key}：HTTP 404（这一页本应存在）")
        truncated, _ = truncate(blob, unit.symbol)
        return truncated, parse(truncated, unit.symbol).height
    return handle


def funding_handler(client: HttpClient) -> Handler:
    return _page(client, "deribit", truncate_funding, parse_funding_page)


def defillama_handler(client: HttpClient) -> Handler:
    return _page(client, "llama", truncate_defillama, parse_defillama)


HANDLERS: dict[str, Callable[[HttpClient], Handler]] = {"fred": fred_handler, "cm": cm_handler, "funding": funding_handler, "defillama": defillama_handler}

# --------------------------------------------------------------------------------------
# 内容证据与发布层（口径与 batch2 相同，按 Landing 表驱动）
# --------------------------------------------------------------------------------------
EVIDENCE_FIELDS = ("size", "sha256", "n_rows", "n_keys", "keys_sha256")


def _facts(frame: pl.DataFrame, keys: tuple[str, ...]) -> dict[str, Any]:
    canon = _canonical_keys(frame, list(keys))
    return {"n_rows": frame.height, "n_keys": canon.height, "keys_sha256": _keys_digest(canon)}


def folder_evidence(folder: Path, landing: Landing) -> dict[str, dict[str, Any]]:
    """一个目录的内容证据：每个 Parquet 的相对路径 → :data:`EVIDENCE_FIELDS`（读不出 / 缺键列的文件后三项记 ``None``）。"""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.rglob("*.parquet")):
        blob = path.read_bytes()
        fact: dict[str, Any] = {"size": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "n_rows": None, "n_keys": None, "keys_sha256": None}
        try:
            fact.update(_facts(pl.read_parquet(io.BytesIO(blob)), landing.keys))
        except Exception:  # noqa: BLE001 - polars 对坏文件抛哪一种异常由它决定，这里只关心「读不出」
            pass
        out[path.relative_to(folder).as_posix()] = fact
    return out


def _same_content(evidence: Mapping[str, Mapping[str, Any]], registered: Mapping[str, Mapping[str, Any]] | None) -> bool:
    if not registered or set(evidence) != set(registered):
        return False
    return all(all(evidence[rel][field] == registered[rel][field] for field in EVIDENCE_FIELDS) for rel in evidence)


def _folder_keys(folder: Path, landing: Landing) -> dict[str, pl.DataFrame]:
    names = list(landing.keys)
    out: dict[str, pl.DataFrame] = {}
    for path in sorted(folder.rglob("*.parquet")):
        try:
            out[path.relative_to(folder).as_posix()] = pl.read_parquet(path, columns=names).unique().sort(names)
        except Exception:  # noqa: BLE001 - 读不出来的文件不是「上一版好数据」
            pass
    return out


def _lost_keys(keys: tuple[str, ...], old: dict[str, pl.DataFrame], new: dict[str, pl.DataFrame]) -> dict[str, dict[str, Any]]:
    names = list(keys)
    out: dict[str, dict[str, Any]] = {}
    for rel, frame in old.items():
        missing = frame.join(new[rel], on=names, how="anti") if rel in new else frame
        if missing.height:
            out[rel] = {"n_lost": int(missing.height), "n_old": int(frame.height), "n_new": int(new[rel].height) if rel in new else 0, "first_keys": [str(value) for value in missing.row(0)]}
    return out


def raw_evidence(root: Path, landing: Landing, snapshot: StateSnapshot | None = None) -> tuple[dict[str, dict[str, Any]] | None, str]:
    """从可信原始页推出「这个源现在应当落成的内容」（逐文件行数 / 唯一键数 / 键摘要）。任何一个 ``ok`` 单元的原始页不可信或解析不了都推不出完整证据。"""
    ok = {key: record for key, record in (snapshot or read_snapshot(state_path(root))).records.get(landing.dataset, {}).items() if record.get("status") == STATUS_OK}
    if not ok:
        return None, "状态库里没有 ok 的单元"
    groups: dict[str, list[pl.DataFrame]] = {}
    parse = _parse_of(landing)
    for key, record in sorted(ok.items()):
        unit = landing.unit_of_key(key)
        if unit is None:
            return None, f"状态库里的键 {key} 不是这个源的采集单元"
        if problem := _raw_intact(root, record, unit):
            return None, f"原始页不可信：{key}（{problem}）"
        try:
            frame = parse(unit, (root / unit.raw_rel).read_bytes())
        except Exception as error:  # noqa: BLE001 - 解析器抛哪一种异常由它决定，这里只关心「推不出」
            return None, f"原始页解析不了：{key}（{type(error).__name__}: {str(error)[:80]}）"
        groups.setdefault(unit.symbol, []).append(frame)
    return {f"{label}.parquet": _facts(landing.landed(frames), landing.keys) for label, frames in sorted(groups.items())}, ""


def _registered_scope(landing: Landing, records: Mapping[str, Mapping[str, Any]]) -> dict[str, int] | None:
    ok = {key: record for key, record in records.items() if record.get("status") == STATUS_OK}
    if not ok:
        return None
    rows: dict[str, int] = {}
    for key, record in ok.items():
        rel = landing.partition(key)
        rows[rel] = rows.get(rel, 0) + int(record.get("n_rows") or 0)
    return rows


def _legacy_problem(root: Path, landing: Landing, snapshot: StateSnapshot | None) -> str:
    """没有可循的发布日志时，正式目录与「状态库里 ``ok`` 单元的成功范围」对不上的原因（空串 = 一致；只读 Parquet 元数据）。"""
    target = dataset_dir(root, landing.dataset)
    if not target.exists():
        return "正式目录不在"
    if snapshot is None:
        try:
            snapshot = read_snapshot(state_path(root))
        except (StateBusy, StateMissing, sqlite3.DatabaseError) as error:
            return f"状态库读不出（{type(error).__name__}: {error}），无从核对正式目录"
    scope = _registered_scope(landing, snapshot.records.get(landing.dataset, {}))
    if scope is None:
        return "状态库里没有 ok 的单元，无从核对正式目录"
    rows, unreadable = _readable_rows(target)
    if unreadable:
        return f"{len(unreadable)} 个 Parquet 读不出（如 {unreadable[0]}）"
    if set(rows) != set(scope):
        return f"文件集合与状态库里 ok 单元应当落成的分区对不上（如 {sorted(set(rows) ^ set(scope))[:3]}）"
    if odd := sorted(rel for rel in rows if rows[rel] != scope[rel]):
        return f"{len(odd)} 个分区的行数与状态库登记的不同（如 {odd[0]}：目录里 {rows[odd[0]]} 行，登记 {scope[odd[0]]} 行）"
    return ""


def _candidates(root: Path, landing: Landing, record: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    target, area = dataset_dir(root, landing.dataset), staging_area(root, landing.dataset)
    named = {str(record[key]): role for key, role in (("retired", "旧版目录"), ("staging", "新版本暂存")) if record is not None and record.get(key)}
    out = [_folder_facts(root, target, "正式目录", record)] if target.exists() else []
    for path in sorted(area.iterdir()) if area.exists() else []:
        if path.is_dir():
            role = named.get(path.relative_to(root).as_posix()) or next((label for prefix, label in LEFTOVER_ROLES if path.name.startswith(prefix)), "暂存")
            out.append(_folder_facts(root, path, role, record))
    return out


def publication_state(root: Path, landing: Landing, *, snapshot: StateSnapshot | None = None) -> dict[str, Any]:
    """只读判断一个数据集的发布状态（口径同 ``batch2.publication_state``：``readable`` / ``settled`` / ``status`` / ``candidates`` / ``empty``）。"""
    dataset = landing.dataset
    journal, target, area = publish_journal(root, dataset), dataset_dir(root, dataset), staging_area(root, dataset)
    leftovers = sorted(path.name for path in area.glob("retired-*")) if area.exists() else []
    record, unreadable = _load_journal(journal)
    if journal.exists() and record is None:
        problem = _legacy_problem(root, landing, snapshot)
        return {
            "status": "unreadable", "detail": unreadable, "leftovers": leftovers, "readable": not problem and not leftovers,
            "settled": False, "evidenced": False, "problem": problem, "empty": False, "has_previous": False, "candidates": _candidates(root, landing, None),
        }
    if record is None:
        problem = "" if not target.exists() and not leftovers else _legacy_problem(root, landing, snapshot)
        empty = not target.exists() and not leftovers
        where = "正式目录不在：还没有落盘" if empty else "正式目录不在" if not target.exists() else "正式目录与状态库登记的成功范围一致" if not problem else problem
        return {
            "status": "interrupted" if leftovers else "unregistered", "detail": f"没有发布日志，{where}" + (f"，暂存区留着旧版目录 {leftovers[:3]}" if leftovers else ""),
            "leftovers": leftovers, "readable": not problem and not empty, "settled": not leftovers and not problem and not empty, "evidenced": False,
            "problem": problem, "empty": empty, "has_previous": False, "candidates": _candidates(root, landing, None),
        }
    state, old, new = record["state"], record.get("old"), record["new"]
    evidenced = _evidenced(record)
    out: dict[str, Any] = {
        "leftovers": leftovers, "evidenced": evidenced, "problem": "", "empty": False,
        "has_previous": evidenced and isinstance(record.get("old_evidence"), dict),
        "candidates": _candidates(root, landing, record),
    }
    if state == "committed" and _intact(target, new):
        if not leftovers:
            return {**out, "status": "clean", "detail": "", "readable": True, "settled": True}
        return {**out, "status": "interrupted", "detail": f"已提交，但旧版目录 {leftovers[:3]} 还没清掉", "readable": True, "settled": True}
    if state == "committed":
        return {
            **out, "status": "modified", "readable": False, "settled": False,
            "detail": "正式目录与发布日志登记的当前版本不一致（发布之后被外部增删或改写）" + (f"；暂存区留着旧版目录 {leftovers[:3]}" if leftovers else ""),
        }
    return {
        **out, "status": "interrupted", "readable": target.exists() and (_intact(target, old) or _intact(target, new)), "settled": False,
        "detail": f"发布停在 {state}：正式目录{'在位' if target.exists() else '不在'}，暂存 {record.get('staging')}，旧版 {record.get('retired')}",
    }


def assert_readable(root: Path, landing: Landing) -> dict[str, Any]:
    """读回之前的只读闸门：正式目录必须是一份完整的版本才放行；否则抛 :class:`PublicationInterrupted`，不动任何目录。"""
    state = publication_state(root, landing)
    if not state["readable"] and not state["empty"]:
        hint = "要读上一版须显式要求（load_batch3(root, dataset, previous=True)），且只读经过验证的副本；" if state["has_previous"] else ""
        raise PublicationInterrupted(
            f"{landing.dataset} 的正式目录现在不是一份完整的版本（{state['status']}：{state['detail']}），读取之前先恢复。"
            f"读取与只读核对都不修复、不删除任何目录；{_candidates_text(state['candidates'])}。{hint}"
            "恢复是独立步骤：下一次采集该源之前自动做，或显式运行 scripts/data_ext/ingest_batch3.py --recover-publication"
        )
    return state


def verify_formal(root: Path, landing: Landing, *, snapshot: StateSnapshot | None = None) -> dict[str, Any]:
    """深核验：正式目录是不是一份**验证过的完整版本**（与发布日志登记的当前版本逐文件内容相同，或与可信原始页应当落成的内容逐分区相同）。"""
    dataset = landing.dataset
    journal, target = publish_journal(root, dataset), dataset_dir(root, dataset)
    record, unreadable = _load_journal(journal)
    state = publication_state(root, landing, snapshot=snapshot)
    out: dict[str, Any] = {"verified": False, "basis": "", "detail": "", "evidence": None, "version": None, "in_flight": bool(record) and record["state"] != "committed"}
    if not target.exists():
        return {**out, "detail": "正式目录不在"}
    evidence = folder_evidence(target, landing)
    out["evidence"] = evidence
    if _evidenced(record):
        out["version"] = record.get("published_at")
        if _same_content(evidence, record["new_evidence"]):
            return {**out, "verified": True, "basis": "journal"}
        return {**out, "detail": f"正式目录与发布日志登记的当前版本内容不同（{state['status']}：{state['detail']}）"}
    expected, problem = raw_evidence(root, landing, snapshot)
    if expected is None:
        return {**out, "detail": f"没有带证据的发布日志可循（{unreadable or '日志不在，或只有大小没有内容证据'}），可信原始页又推不出证据：{problem}"}
    problems = _same_coverage(evidence, expected)
    if problems:
        return {**out, "detail": f"没有带证据的发布日志可循，正式目录与可信原始页应当落成的内容对不上（{len(problems)} 处，如 {problems[0]}）"}
    return {**out, "verified": True, "basis": "raw"}


@dataclass(frozen=True)
class PublicationCheck:
    """一个源的只读发布检查（``--check-publication``）：``exit_code`` 0 = 正式目录是一份验证过的完整版本；3 = 不是 / 缺证 / 发布停在半途 / 另一个进程正在发布。"""

    source: str
    dataset: str
    exit_code: int
    basis: str
    detail: str
    state: dict[str, Any]


def check_publication(root: Path, dataset: str) -> PublicationCheck:
    """只读核验正式目录（内容级），供下游强制调用：不新建、不改写任何文件（发布锁只探不取）。"""
    landing = LANDING[dataset]
    state = {key: value for key, value in publication_state(root, landing).items() if key != "candidates"}
    if lock_busy(root, dataset):
        return PublicationCheck(SOURCE_OF[dataset], dataset, 3, "", "另一个进程正在重建 / 切换 / 恢复 / 清理这个源：现在不能判定正式版本", state)
    proof = verify_formal(root, landing)
    if not proof["verified"]:
        return PublicationCheck(SOURCE_OF[dataset], dataset, 3, proof["basis"], proof["detail"], state)
    if proof["in_flight"]:
        return PublicationCheck(SOURCE_OF[dataset], dataset, 3, proof["basis"], f"发布停在半途（{state['status']}：{state['detail']}）：先 --recover-publication", state)
    return PublicationCheck(SOURCE_OF[dataset], dataset, 0, proof["basis"], "", state)


def _orphan_problem(root: Path, landing: Landing, folder: Path, snapshot: StateSnapshot | None = None) -> str | None:
    rows, unreadable = _readable_rows(folder)
    if unreadable:
        return f"{len(unreadable)} 个 Parquet 读不出（如 {unreadable[0]}）"
    if not rows:
        return "没有 Parquet"
    try:
        snapshot = snapshot or read_snapshot(state_path(root))
    except (StateBusy, StateMissing, sqlite3.DatabaseError) as error:
        return f"状态库读不出（{type(error).__name__}: {error}）"
    scope = _registered_scope(landing, snapshot.records.get(landing.dataset, {}))
    if scope is None:
        return "状态库里没有 ok 的单元"
    if set(rows) != set(scope):
        return f"文件集合与状态库里 ok 单元对不上（如 {sorted(set(rows) ^ set(scope))[:3]}）"
    registered = sum(scope.values())
    if sum(rows.values()) != registered:
        return f"行数合计 {sum(rows.values())} 与状态库里 ok 单元登记的 {registered} 不同"
    expected, problem = raw_evidence(root, landing, snapshot)
    if expected is None:
        return f"可信原始页推不出应当落成的内容（{problem}），确认不了这份副本"
    if odd := _same_coverage(folder_evidence(folder, landing), expected):
        return f"与可信原始页应当落成的内容对不上：{odd[0]}"
    return None


def recover_publication(root: Path, dataset: str, *, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """把一次中断的发布收尾（口径同 ``batch2.recover_publication``：先验证「唯一完整的副本」再原子改名；不删除任何目录）。"""
    landing = LANDING[dataset]
    journal, area = publish_journal(root, dataset), staging_area(root, dataset)
    target = dataset_dir(root, dataset)
    tell = log or (lambda message: None)
    with publication_lock(root, dataset):
        record, unreadable = _load_journal(journal)
        if journal.exists() and record is None:
            raise RuntimeError(f"{dataset} 的发布日志读不出或不完整（{unreadable}）：不动任何目录，请人工检查 {journal.as_posix()}")
        if record is None:
            orphans = sorted(area.glob("retired-*")) if area.exists() else []
            if not orphans:
                return {"action": "none"}
            names = [path.name for path in orphans]
            if target.exists():
                tell(f"[publish] {dataset}：正式目录在位，暂存区留着 {len(orphans)} 个没有发布日志的旧版目录 {names[:3]}：不删除（显式清理：--cleanup-publication）")
                return {"action": "orphans_kept", "kept": names}
            try:
                snapshot = read_snapshot(state_path(root))
            except (StateBusy, StateMissing, sqlite3.DatabaseError) as error:
                raise RuntimeError(f"{dataset} 的正式目录不在，状态库又读不出（{type(error).__name__}: {error}）：不动任何目录，请人工检查 {area.as_posix()}") from error
            problems = {path.name: problem for path in orphans if (problem := _orphan_problem(root, landing, path, snapshot))}
            if problems or len({_content_digest(path) for path in orphans}) != 1:
                why = "；".join(f"{name}：{problem}" for name, problem in problems.items()) or "各份内容不同"
                raise RuntimeError(f"{dataset} 的正式目录不在，暂存区有 {len(orphans)} 个没有发布日志的旧版目录，确认不了唯一完整的副本（{why}）：不动任何目录，请人工检查 {area.as_posix()}")
            evidence = folder_evidence(orphans[0], landing)
            _rename_dir(orphans[0], target)
            _write_journal(journal, {
                "format": PUBLISH_FORMAT, "dataset": dataset, "state": "committed", "target": target.relative_to(root).as_posix(),
                "staging": "", "retired": "", "old": None, "new": {rel: fact["size"] for rel, fact in evidence.items()}, "old_rows": {}, "new_rows": _rows(target),
                "old_evidence": None, "new_evidence": evidence, "n_rows": sum(fact["n_rows"] or 0 for fact in evidence.values()),
                "first": None, "last": None, "built_at": None, "published_at": None, "recovered_at": _now(), "recovery": "restored_orphan（依据可信原始页）",
            })
            tell(f"[publish] {dataset}：没有发布日志、正式目录不在——{orphans[0].name} 与可信原始页应当落成的内容逐分区相同，原子地换回正式目录并登记（其余 {len(orphans) - 1} 份内容相同，留着）")
            return {"action": "restored_orphan", "kept": names[1:], "basis": "raw"}
        if not _evidenced(record):
            raise RuntimeError(f"{dataset} 的发布中断在哪一步判不出（发布日志没有逐文件内容证据，是第 {record.get('format')} 版）：不动任何目录，请人工检查 {journal.as_posix()}")
        state = record["state"]
        staging, retired = (root / record[key] if record.get(key) else None for key in ("staging", "retired"))

        def matches(folder: Path | None, registered: Any) -> bool:
            return folder is not None and folder.exists() and _same_content(folder_evidence(folder, landing), registered)

        def reseated(note: str, action: str) -> dict[str, Any]:
            record.update(
                state="committed", new=record["old"], new_evidence=record["old_evidence"], new_rows=dict(record.get("old_rows") or {}),
                old=None, old_evidence=None, old_rows={}, n_rows=sum((record.get("old_rows") or {}).values()), first=None, last=None,
                published_at=None, recovered_at=_now(), recovery=action, cleanup={"removed": [], "kept": [], "error": ""},
            )
            _write_journal(journal, record)
            tell(f"[publish] {dataset}：{note}")
            return {"action": action}

        if state == "committed" and matches(target, record["new_evidence"]):
            tell(f"[publish] {dataset}：发布已提交，新版完整在位（旧版目录与暂存不删，显式清理：--cleanup-publication）")
            return {"action": "already_published"}
        if matches(target, record["new_evidence"]):
            record.update(state="committed", recovered_at=_now())
            _write_journal(journal, record)
            tell(f"[publish] {dataset}：第二次改名其实已经完成：按已提交收尾，新版在位（旧版目录不删，显式清理：--cleanup-publication）")
            return {"action": "kept_new"}
        if matches(target, record["old_evidence"]):
            return reseated("切换还没开始：上一版原样在位，发布登记改为重新登记上一版（还没发布的暂存不删，显式清理：--cleanup-publication）", "abandoned_build")
        if record["old"] is None and not target.exists():
            journal.unlink(missing_ok=True)
            tell(f"[publish] {dataset}：切换还没开始：丢弃发布登记，上一版（「还没有版本」）原样在位（还没发布的暂存不删，显式清理：--cleanup-publication）")
            return {"action": "abandoned_build"}
        if matches(retired, record["old_evidence"]) and not target.exists():
            _rename_dir(retired, target)
            return reseated("切换中断在两次改名之间：旧版目录与发布日志登记的上一版逐文件内容相同，原子地换回正式目录并重新登记（新版暂存不删）", "restored_previous")
        if matches(retired, record["old_evidence"]) and target.exists():
            aside = _move_aside(target, area, "damaged")
            _rename_dir(retired, target)
            return reseated(f"正式目录与发布日志登记的两版都对不上：挪到 {aside.name} 留查，把验证过的上一版换回正式目录并重新登记", "restored_previous")
        if state == "committed" and target.exists() and (retired is None or not retired.exists()):
            tell(f"[publish] {dataset}：正式目录与发布日志登记的当前版本不一致（发布之后被外部改动）")
            return {"action": "modified_outside_publish"}
        raise RuntimeError(f"{dataset} 的发布中断在哪一步判不出（日志状态 {state}）：不动任何目录，请人工检查 {journal.as_posix()}")


def cleanup_publication(root: Path, dataset: str, *, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """显式清理暂存区（口径同 ``batch2.cleanup_publication``：三道闸过不了就一个都不删）。"""
    landing, area, tell = LANDING[dataset], staging_area(root, dataset), log or (lambda message: None)
    entries = sorted(area.iterdir()) if area.exists() else []
    names = [path.name for path in entries]
    proof: dict[str, Any] = {"basis": ""}
    try:
        with publication_lock(root, dataset):
            journal = publish_journal(root, dataset)
            record, unreadable = _load_journal(journal)
            if journal.exists() and record is None:
                reason = f"发布日志读不出（{unreadable}）：分不清有没有停在半途的发布"
            elif record is not None and record["state"] != "committed":
                reason = f"上一次发布停在 {record['state']}、还没收尾：先 --recover-publication"
            else:
                reason = ""
            if reason:
                tell(f"[publish] {dataset}：{reason}；暂存区不清理" + (f"，{len(names)} 个条目原样保留" if names else ""))
                return {"removed": [], "kept": names, "refused": [reason], "basis": ""}
            proof = verify_formal(root, landing)
            if not proof["verified"]:
                reason = f"正式目录不是一份验证过的完整版本（{proof['detail']}）"
                tell(f"[publish] {dataset}：{reason}；暂存区不清理" + (f"，{len(names)} 个条目原样保留" if names else ""))
                return {"removed": [], "kept": names, "refused": [reason], "basis": proof["basis"]}
            removed, kept = [], []
            for path in entries:
                if not path.name.startswith(LEFTOVER_PREFIXES):
                    kept.append(path.name)
                    continue
                try:
                    _remove(path)
                except OSError as error:
                    tell(f"[publish] {dataset}：{path.name} 删不掉（{type(error).__name__}: {str(error)[:120]}），留着")
                    kept.append(path.name)
                    continue
                if path.exists():
                    tell(f"[publish] {dataset}：{path.name} 删除之后目录还在，留着（不记「已移除」）")
                    kept.append(path.name)
                    continue
                removed.append(path.name)
    except PublicationBusy as error:
        tell(f"[publish] {dataset}：{error}")
        return {"removed": [], "kept": names, "refused": [str(error)], "basis": ""}
    if removed:
        tell(f"[publish] {dataset}：正式目录是一份验证过的完整版本（依据 {proof['basis']}），清掉暂存区里用不到的 {removed}")
    return {"removed": removed, "kept": kept, "refused": [], "basis": proof["basis"]}


def _discard_retired(root: Path, landing: Landing, target: Path, retired: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"removed": [], "kept": [], "error": ""}
    if not retired.exists():
        return out | {"note": "没有旧版目录可删"}
    out["kept"] = [retired.name]
    if record.get("old") is None:
        return out | {"error": "日志登记没有上一版，却多出一个旧版目录"}
    problems = [
        f"{name}和发布日志登记的内容证据对不上" for name, folder, registered in (("正式目录", target, record["new_evidence"]), ("旧版目录", retired, record["old_evidence"]))
        if not _same_content(folder_evidence(folder, landing), registered)
    ]
    if problems:
        return out | {"error": "；".join(problems) + "：不能确认换上去的是登记过的那一版"}
    try:
        _remove(retired)
    except OSError as error:
        return out | {"error": f"{type(error).__name__}: {str(error)[:200]}"}
    if retired.exists():
        return out | {"error": "删除之后目录还在"}
    return {"removed": [retired.name], "kept": [], "error": ""}


def _refusal_text(dataset: str, shrunk: dict[str, Any], lost: dict[str, Any], staged: str) -> str:
    if shrunk:
        head = next(iter(shrunk))
        text = f"重建 {dataset} 的覆盖比上一版小（{len(shrunk)} 个文件，如 {head}：{shrunk[head][0]} → {shrunk[head][1]} 行）"
        text += f"；另丢 {sum(item['n_lost'] for item in lost.values())} 个上一版已有的键（history_lost）" if lost else ""
        return text + f"：不发布，上一版原样保留，重建结果留在 {staged}"
    head = next(iter(lost))
    return (
        f"重建 {dataset} 行数不减、却丢了上一版已有的 {sum(item['n_lost'] for item in lost.values())} 个键（history_lost；{len(lost)} 个文件，"
        f"如 {head}：{lost[head]['first_keys']}）：不发布，上一版原样保留，重建结果留在 {staged}"
    )


def _current_rows(root: Path, landing: Landing) -> dict[str, int]:
    target = dataset_dir(root, landing.dataset)
    return _readable_rows(target)[0] if target.exists() else {}


def _publish(
    root: Path, landing: Landing, staging: Path, expected: set[str], *, n_rows: int, first: Any, last: Any, stamp: str,
) -> dict[str, Any]:
    """把暂存里的新版本切换到正式目录（口径同 ``batch2._publish``：先登记证据再两次改名；覆盖缩减 / 丢键即 :class:`PublishRefused`）。"""
    dataset = landing.dataset
    target, journal = dataset_dir(root, dataset), publish_journal(root, dataset)
    new_rows, old_rows = _sizes(staging), _current_rows(root, landing)
    lost = _lost_keys(landing.keys, _folder_keys(target, landing) if target.exists() else {}, _folder_keys(staging, landing))
    publication: dict[str, Any] = {
        "published": True, "kept_previous": False, "reason": "", "staged": None, "rows": new_rows, "previous_rows": old_rows,
        "n_rows": int(n_rows), "first": None if first is None else str(first), "last": None if last is None else str(last), "shrunk": {}, "lost_keys": lost,
    }
    shrunk = {rel: [old, new_rows.get(rel)] for rel, old in old_rows.items() if new_rows.get(rel) is None or new_rows[rel] < old}
    if shrunk or lost:
        refused = staging.with_name(f"refused-{stamp}")
        _rename_dir(staging, refused)
        publication.update(published=False, kept_previous=True, reason="coverage_shrink" if shrunk else "history_lost", staged=refused.relative_to(root).as_posix(), shrunk=shrunk, lost_keys=lost)
        write_json_atomic(publication, refused.with_suffix(".json"))
        publication["staged"] = refused.relative_to(root).as_posix()
        raise PublishRefused(_refusal_text(dataset, shrunk, lost, publication["staged"]), publication)
    if not expected and not target.exists():
        shutil.rmtree(staging, ignore_errors=True)
        publication.update(published=False, reason="nothing_to_publish")
    else:
        retired = staging_area(root, dataset) / f"retired-{stamp}"
        record: dict[str, Any] = {
            "format": PUBLISH_FORMAT, "dataset": dataset, "state": "prepared",
            "target": target.relative_to(root).as_posix(), "staging": staging.relative_to(root).as_posix(), "retired": retired.relative_to(root).as_posix(),
            "old": _sizes(target) if target.exists() else None, "new": _sizes(staging), "old_rows": old_rows, "new_rows": new_rows,
            "old_evidence": folder_evidence(target, landing) if target.exists() else None, "new_evidence": folder_evidence(staging, landing),
            "n_rows": publication["n_rows"], "first": publication["first"], "last": publication["last"], "built_at": _now(),
        }
        _write_journal(journal, record)
        record["state"] = "switching"
        _write_journal(journal, record)
        try:
            if target.exists():
                _rename_dir(target, retired)
            _rename_dir(staging, target)
        except BaseException:
            if not target.exists() and retired.exists():
                _rename_dir(retired, target)  # 新版本没能就位：把上一版换回去
            shutil.rmtree(staging, ignore_errors=True)
            journal.unlink(missing_ok=True)
            raise
        record.update(state="committed", published_at=_now())
        _write_journal(journal, record)
        record["cleanup"] = _discard_retired(root, landing, target, retired, record)
        _write_journal(journal, record)
        publication["published_at"] = record["published_at"]
        publication["cleanup"] = record["cleanup"]
    return {
        "n_rows": publication["n_rows"], "first": publication["first"], "last": publication["last"],
        "parquet_files": len(new_rows) if publication["published"] else count_files(target, ".parquet"),
        "parquet_bytes": dir_size_bytes(target), "publication": publication,
    }


def _rebuild(root: Path, landing: Landing, expected: set[str], write: Callable[[Path], tuple[int, Any, Any]]) -> dict[str, Any]:
    """在独立暂存目录里整体重建（``write(staging)`` 返回 ``(行数, 最早, 最晚)``），写完核对文件集合，再经 :func:`_publish` 切换到正式目录。"""
    dataset = landing.dataset
    with publication_lock(root, dataset):
        recover_publication(root, dataset)
        area, stamp = staging_area(root, dataset), _build_stamp()
        for stale in sorted(area.glob("build-*")) if area.exists() else []:
            try:
                _remove(stale)
            except OSError:
                pass
        staging = area / f"build-{stamp}"
        staging.mkdir(parents=True)
        try:
            n_rows, first, last = write(staging)
            written = set(_sizes(staging))
            if written != expected:
                raise RuntimeError(f"重建 {dataset} 写出 {len(written)} 个 Parquet、预期 {len(expected)} 个（缺 {sorted(expected - written)[:3]}、多 {sorted(written - expected)[:3]}）：放弃发布，上一版原样保留")
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return _publish(root, landing, staging, expected, n_rows=n_rows, first=first, last=last, stamp=stamp)


# --------------------------------------------------------------------------------------
# 重建、采集与汇总
# --------------------------------------------------------------------------------------
def _ok_units(state: StateStore, units: list[Unit]) -> list[Unit]:
    known = state.ok_keys(units[0].dataset)
    return [unit for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK]


def build_landed(root: Path, state: StateStore, units: list[Unit]) -> dict[str, Any]:
    """从原始页重建每个组一个 Parquet（``<组>.parquet``）：只收 ``ok`` 的单元，``missing`` / ``failed`` 的如实缺席。"""
    landing = LANDING[units[0].dataset]
    parse = _parse_of(landing)
    groups: dict[str, list[Unit]] = {}
    for unit in _ok_units(state, units):
        groups.setdefault(unit.symbol, []).append(unit)

    def write(staging: Path) -> tuple[int, Any, Any]:
        rows, first, last = 0, None, None
        for label, members in sorted(groups.items()):
            frame = landing.landed([parse(unit, (root / unit.raw_rel).read_bytes()) for unit in members])
            assert_before_seal(frame[landing.stamp], what=f"{landing.dataset} {label}")
            write_parquet_atomic(frame, staging / f"{label}.parquet")
            rows += frame.height
            lo, hi = frame[landing.stamp].min(), frame[landing.stamp].max()
            first, last = (lo if first is None else min(first, lo)), (hi if last is None else max(last, hi))
        return rows, first, last

    return _rebuild(root, landing, {f"{label}.parquet" for label in groups}, write)


def source_summary(source: str, units: list[Unit], state: StateStore, root: Path, landing_result: Mapping[str, Any], *, download: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """一个源的采集摘要（四个判断分开记：``raw_valid`` / ``plan_complete`` / ``published`` / ``researchable``；全部单元失败 = ``UNAVAILABLE``）。"""
    dataset, landing = DATASET_OF[source], LANDING[DATASET_OF[source]]
    known = state.ok_keys(dataset)
    errors = [{"key": unit.key, "error": known[unit.key].get("error")} for unit in units if known.get(unit.key, {}).get("status") == STATUS_FAILED]
    status = source_status(unit_counts(units, known))
    failed = sorted((download or {}).get("download_retry_failed", []))
    published = bool((landing_result.get("publication") or {}).get("published"))
    readable = bool(publication_state(root, landing)["readable"])
    return {
        "dataset": dataset, "status": status, "unavailable": status == UNAVAILABLE, **unit_counts(units, known),
        "n_checksum_verified": sum(1 for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK and known[unit.key].get("checksum_verified")),
        **landing_result,
        "partial_download": status != COMPLETE, "plan_complete": status == COMPLETE, "raw_valid": not failed, "published": published, "researchable": readable,
        "version": "current" if published else "previous" if readable else None,
        "download_retry_failed": len(failed), "download_retry_failed_keys": failed[:20], "raw_refetch": int((download or {}).get("n_raw_refetch", 0)),
        "raw_bytes": dir_size_bytes(raw_dir(root, dataset)) if raw_dir(root, dataset).exists() else 0, "n_errors": len(errors), "errors": errors[:20],
        "built_at": _now(),
    }


def ingest_source(source: str, client: HttpClient, state: StateStore, root: Path, units: list[Unit], settings: IngestSettings) -> dict[str, Any]:
    """下载（可续传）→ 重建 → 发布。发布被拒（:class:`PublishRefused`）时不发布，摘要如实登记「已部分下载 / 保留了上一版」。"""
    dataset = DATASET_OF[source]
    download = _download(state, root, units, HANDLERS[source](client), settings.workers if source == "cm" else 1, settings)
    try:
        landing = build_landed(root, state, units)
    except PublishRefused as refused:
        landing = {**landing_summary(dataset_dir(root, dataset), n_rows=sum(refused.info["previous_rows"].values())), "publication": dict(refused.info)}
    return source_summary(source, units, state, root, landing, download=download)


def make_batch3_client(cfg: DataExtConfig) -> HttpClient:
    """沿用数据扩展底座的 HTTP 客户端（退避、重试、熔断与 ``configs/data_ext.yaml`` 的网络设置完全一致）；四个源各自一个闸门。"""
    client = HttpClient(
        proxy=cfg.proxy, timeout_sec=cfg.timeout_sec, workers=cfg.workers, rate_per_sec=cfg.rate_per_sec,
        max_attempts=cfg.max_attempts, backoff_base=cfg.backoff_base_sec, backoff_cap=cfg.backoff_cap_sec,
    )
    client.gate(VISION_SOURCE, workers=cfg.workers, rate_per_sec=cfg.rate_per_sec)
    for gate, spec in (("fred", "fred"), ("deribit", "funding"), ("llama", "defillama")):
        client.gate(gate, workers=1, rate_per_sec=SPECS[spec].rate_per_sec)
    return client


def write_ingest_summary(root: Path, summaries: Mapping[str, dict[str, Any]], *, proxy_used: bool, smoke: bool = False) -> dict[str, Any]:
    """把各源摘要并入 ``_manifest/batch3_ingest_summary.json``。``complete`` 只说下载；``usable`` 才是「新版本可用」：每一源要么这一轮的重建已发布
    且正式目录可研究，要么整源「免费渠道不可获得」（弹性降级，单列在 ``degraded`` 里）；其余情形（发布被拒、已部分下载）``usable`` 为 False。"""
    path = summary_path(root)
    merged: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sources = {**(merged.get("sources") or {}), **summaries}
    degraded = [source for source in SOURCES if source in sources and sources[source].get("unavailable")]
    usable = all(
        source in sources and (bool(sources[source].get("published")) and bool(sources[source].get("researchable")) or bool(sources[source].get("unavailable")))
        for source in SOURCES
    )
    out: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "smoke": smoke,
        "proxy_used": bool(proxy_used) or bool(merged.get("proxy_used")),
        "window": {"start": DEV_START.isoformat(), "end": DEV_END.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()},
        "complete": all(sources.get(source, {}).get("status") == COMPLETE for source in SOURCES),
        "usable": usable, "degraded": degraded, "n_degraded": len(degraded),
        "sources": {source: sources[source] for source in SOURCES if source in sources},
    }
    write_json_atomic(out, path)
    return out


def export_manifests(root: Path, state: StateStore) -> dict[str, int]:
    """把状态表里四个数据集的逐采集单元记录导出成 ``_manifest/<source>.parquet``（只读状态表、不改它）。"""
    counts: dict[str, int] = {}
    for source, dataset in DATASET_OF.items():
        records = state.ok_keys(dataset)
        frame = pl.DataFrame({
            "key": list(records), **{name: [record.get(name) for record in records.values()] for name in ("status", "size", "n_rows", "sha256", "checksum_verified", "error")},
        })
        write_parquet_atomic(frame, manifest_dir(root) / f"{source}.parquet")
        counts[source] = frame.height
    return counts


# --------------------------------------------------------------------------------------
# 只读读回
# --------------------------------------------------------------------------------------
def landing_files(root: Path, dataset: str) -> list[Path]:
    """正式目录下的全部 Parquet。读之前只过一道只读闸门（:func:`assert_readable`）；这个数据集还什么都没有时是空列表。"""
    state = assert_readable(root, LANDING[dataset])
    return [] if state["empty"] else sorted(dataset_dir(root, dataset).glob("*.parquet"))


def _load_landed(landing: Landing, files: list[Path], where: str) -> pl.DataFrame:
    if not files:
        raise FileNotFoundError(f"{landing.dataset} 还没有落盘（{where}）")
    frame = pl.concat([pl.read_parquet(path) for path in files], how="vertical")
    frame = frame.select([pl.col(name).cast(dtype) for name, dtype in landing.schema.items()]).sort([landing.stamp, landing.label])
    assert_before_seal(frame[landing.stamp], what=f"Batch 3 {landing.dataset}")
    return frame


def read_batch3(root: Path, dataset: str, *, previous: bool = False) -> tuple[pl.DataFrame, dict[str, Any]]:
    """只读读回一个数据集的长表及其来源说明 ``(长表, 来源)``。正式目录不是一份完整的版本时默认拒绝；``previous=True`` 只读经证据验证过的上一版。"""
    landing = LANDING[dataset]
    state = publication_state(root, landing)
    record, _ = _load_journal(publish_journal(root, dataset))
    brief = {key: state[key] for key in ("status", "detail", "readable", "settled", "leftovers")}
    if state["readable"] or state["empty"]:
        folder = dataset_dir(root, dataset)
        provenance: dict[str, Any] = {"source": "formal", "version": record.get("published_at") if _evidenced(record) else None, "fallback_reason": None, "publication": brief}
        return _load_landed(landing, sorted(folder.glob("*.parquet")), folder.as_posix()), provenance
    if not previous:
        assert_readable(root, landing)
    record = record if _evidenced(record) and isinstance(record.get("old_evidence"), dict) else None
    area = staging_area(root, dataset)
    copies = sorted(area.glob("retired-*")) if record is not None and area.exists() else []
    for path in copies:
        if _same_content(folder_evidence(path, landing), record["old_evidence"]):
            provenance = {"source": "previous", "version": {"retired": path.name, "replaced_at": record.get("built_at")}, "fallback_reason": f"{state['status']}：{state['detail']}", "publication": brief}
            return _load_landed(landing, sorted(path.glob("*.parquet")), path.as_posix()), provenance
    left = sorted(path.name for path in area.glob("retired-*")) if area.exists() else []
    why = "没有带证据的发布日志可循" if record is None else f"暂存区里的旧版目录 {left} 与日志登记的上一版内容对不上"
    raise PublicationInterrupted(
        f"{dataset} 的正式目录现在不是一份完整的版本（{state['status']}：{state['detail']}），也没有一份与发布日志登记的上一版内容相同的副本可读（{why}）；"
        f"{_candidates_text(state['candidates'])}。恢复是独立步骤：下一次采集该源之前自动做，或显式运行 scripts/data_ext/ingest_batch3.py --recover-publication"
    )


def load_batch3(root: Path, dataset: str, *, previous: bool = False) -> pl.DataFrame:
    """只读读回一个数据集的长表（来源说明见 :func:`read_batch3`）：统一成登记的 Schema、按时间列升序，并断言不越封存线。"""
    return read_batch3(root, dataset, previous=previous)[0]


def _missing_check(source: str, n_planned: int, reason: str, identity: Mapping[str, Any] | None = None) -> RawCheck:
    return RawCheck(source, DATASET_OF[source], n_planned, 0, (), (reason,), {}, dict(identity or {}))


def check_raw(root: Path, units: list[Unit], snapshot: StateSnapshot, *, source: str = "", summary: Mapping[str, Any] | None = None) -> RawCheck:
    """只读核对一个源（口径同 ``batch2.check_raw``）：状态取自快照、不联网、不写任何文件；计划 / 状态库 / 清单 / 汇总 / 发布状态交叉核对。"""
    if not units:
        return _missing_check(source or "fred", 0, "计划为空：没有任何单元可核对", snapshot.identity)
    dataset = units[0].dataset
    source = SOURCE_OF[dataset]
    landing = LANDING[dataset]
    known = snapshot.records.get(dataset, {})
    planned, recorded = {unit.key for unit in units}, set(known)
    counts = unit_counts(units, known)
    evidence: list[str] = []
    if len(planned) != len(units):
        evidence.append(f"计划里有重复键：{len(units) - len(planned)} 个")
    unrecorded = sorted(planned - recorded)
    if unrecorded:
        evidence.append(f"计划与记录不符：{len(unrecorded)} 个计划单元未下载（状态库里没有记录，如 {unrecorded[0]}）")
    if stale := sorted(recorded - planned):
        evidence.append(f"计划与记录不符：状态库里有 {len(stale)} 个记录不在计划内（如 {stale[0]}）")
    if odd := sorted(key for key, record in known.items() if record.get("status") not in (STATUS_OK, STATUS_MISSING, STATUS_FAILED)):
        evidence.append(f"状态库里有 {len(odd)} 条状态不是 ok / missing / failed 的记录（如 {odd[0]}：{known[odd[0]].get('status')!r}）")
    failed_units = [unit for unit in units if known.get(unit.key, {}).get("status") == STATUS_FAILED]
    if failed_units:
        evidence.append(f"计划未完成：{len(failed_units)} 个单元失败未解（如 {failed_units[0].key}）——存在未解失败，不能判定全量健康")
    ok_units = [unit for unit in units if known.get(unit.key, {}).get("status") == STATUS_OK]
    if not ok_units:
        evidence.append(f"预期非空却核对 0 项：{len(units)} 个计划单元里状态为 ok 的是 0 个（missing {counts['n_missing']} / failed {counts['n_failed']} / 未登记 {len(unrecorded)}）")
    problems = tuple((unit.key, problem) for unit in ok_units if (problem := _raw_intact(root, known[unit.key], unit)) is not None)
    manifest = manifest_dir(root) / f"{source}.parquet"
    if not manifest.exists():
        evidence.append(f"缺证：逐单元清单 _manifest/{source}.parquet 不在")
    else:
        try:
            listed = pl.read_parquet(manifest)
        except Exception:  # noqa: BLE001 - 只关心「读不出来」
            listed = None
        if listed is None:
            evidence.append(f"缺证：逐单元清单 _manifest/{source}.parquet 读不出")
        else:
            evidence.extend(_manifest_problems(listed, known))
    entry = ((summary or {}).get("sources") or {}).get(source)
    if summary is None:
        evidence.append(f"缺证：汇总 {summary_path(root).as_posix()} 读不出或不在")
    elif entry is None:
        evidence.append(f"汇总与状态库不符：汇总里没有 {source} 的登记")
    else:
        if entry.get("n_ok") != counts["n_ok"] or entry.get("n_units") != len(units):
            evidence.append(f"汇总与状态库不符：汇总登记 {entry.get('n_units')} 个单元 / ok {entry.get('n_ok')}，计划 {len(units)} 个 / 状态库 ok {counts['n_ok']}")
        landed = count_files(dataset_dir(root, dataset), ".parquet")
        if entry.get("parquet_files") is not None and int(entry["parquet_files"]) != landed:
            evidence.append(f"汇总与状态库不符：汇总登记 {entry['parquet_files']} 个 Parquet，正式目录里有 {landed} 个")
    publication = publication_state(root, landing, snapshot=snapshot)
    if publication["status"] not in SETTLED_STATUSES or not publication["readable"]:
        evidence.append(f"上一次发布没有完成，或正式目录不是一份完整的版本（{publication['status']}）：{publication['detail']}（只读核对不修复）")
    return RawCheck(source, dataset, len(units), len(ok_units), problems, tuple(evidence), counts, snapshot.identity)


def check_raw_cli(cfg: DataExtConfig, sources: Iterable[str], *, out: Callable[[str], None] = print) -> tuple[list[RawCheck], int]:
    """``--check-raw``：全程只读（状态库连 ``-wal`` 一起复制到临时副本再读）；``cm`` 的计划离线取自状态库里已登记的单元。"""
    root = batch3_root(cfg.root)
    checks: list[RawCheck] = []
    for source in sources:
        try:
            snapshot = read_snapshot(state_path(root))  # 状态库连 -wal 一起复制到临时副本再读，不在原库上开连接
            summary_path_ = summary_path(root)
            summary = json.loads(summary_path_.read_text(encoding="utf-8")) if summary_path_.exists() else None
            if source == "cm":
                landing = LANDING[DATASET_OF["cm"]]
                units = [landing.unit_of_key(key) for key in sorted(snapshot.records.get(landing.dataset, {}))]
                if any(unit is None for unit in units):
                    raise ValueError("状态库里有不是 cm 采集单元的键")
                units = [unit for unit in units if unit is not None]
            else:
                units = plan_units(source)
            checks.append(check_raw(root, units, snapshot, summary=summary))
        except (StateBusy, StateMissing, sqlite3.DatabaseError, ValueError) as error:
            checks.append(_missing_check(source, 0, f"状态库读不出或计划不成形（{type(error).__name__}: {str(error)[:120]}）"))
        for problem in checks[-1].problems:
            out(f"[{source}] 不符：{problem[0]}（{problem[1]}）")
        for line in checks[-1].evidence:
            out(f"[{source}] 缺证：{line}")
        out(f"[{source}] 原始文件核对：{'健康' if checks[-1].healthy else '未通过'}（核对 {checks[-1].n_checked} / 计划 {checks[-1].n_planned}，退出码 {checks[-1].exit_code}）")
    return checks, max((check.exit_code for check in checks), default=3)


def check_publication_cli(cfg: DataExtConfig, sources: Iterable[str], *, out: Callable[[str], None] = print) -> tuple[list[PublicationCheck], int]:
    root = batch3_root(cfg.root)
    checks = [check_publication(root, DATASET_OF[source]) for source in sources]
    for check in checks:
        out(f"[{check.source}] 正式目录核验：{'是验证过的完整版本' if check.exit_code == 0 else '不是'}（依据 {check.basis or '无'}{'：' + check.detail if check.detail else ''}，退出码 {check.exit_code}）")
    return checks, max((check.exit_code for check in checks), default=3)


# --------------------------------------------------------------------------------------
# 离线冒烟（``--smoke-test``）：合成世界 + 注入的 ``fetch``，零外网请求
# --------------------------------------------------------------------------------------
SMOKE_DIR = "outputs/_p29_smoke"
SMOKE_FROM = datetime(2024, 5, 1, tzinfo=UTC)
SMOKE_FUNDING_END = datetime(2024, 6, 10, 23, tzinfo=UTC)
SMOKE_LIST_HOST = "s3-ap-northeast-1.amazonaws.com"
SMOKE_CONTRACTS: dict[str, tuple[str, ...]] = {"BTCUSD_241227": ("2024-05", "2024-06"), "ETHUSD_241227": ("2024-05", "2024-06"), "BTCUSD_PERP": ("2024-05", "2024-06")}


@dataclass
class SmokeWorld:
    """合成世界：FRED 六条序列、S3 上三个合约各两个月的归档、Deribit 两页资金费、DefiLlama 四个端点；另有两类故意不合规的单元。"""

    missing: set[tuple[str, str]]  # 桶里没有的 (合约, YYYY-MM)：GET 404 → 状态 missing
    bad_checksum: set[tuple[str, str]]  # .CHECKSUM 与内容不符的归档：状态 failed
    calls: list[str] = field(default_factory=list)
    seal_rows_dropped: dict[str, int] = field(default_factory=dict)


def _smoke_fred(series: str) -> bytes:
    days = (SEALED_FIRST_DATE + timedelta(days=10) - FRED_FIRST.date()).days + 1  # 终点越过封存线 10 天：这些行必须被丢弃
    base = {"VIXCLS": 15.0, "DGS10": 4.0, "DGS2": 4.5, "DTWEXBGS": 100.0, "BAMLH0A0HYM2": 3.0, "NASDAQCOM": 18000.0}[series]
    lines = [f"observation_date,{series}"]
    for day in range(days):
        stamp = FRED_FIRST.date() + timedelta(days=day)
        if day == 3:
            lines.append(f"{stamp.isoformat()},.")  # FRED 的缺值记号：解析时跳过
        else:
            lines.append(f"{stamp.isoformat()},{base * (1.0 + 1e-4 * (day % 50)):.6f}")
    return ("\n".join(lines) + "\n").encode()


def _smoke_cm_zip(contract: str, period: str) -> bytes:
    return _deterministic_zip(f"{contract}-1h-{period}.csv", _premium_csv(period, 60000.0 if contract.startswith("BTC") else 3000.0))


def _smoke_listing(prefix: str, delimiter: bool) -> bytes:
    if delimiter:
        body = "".join(f"<CommonPrefixes><Prefix>{CM_PREFIX}{contract}/</Prefix></CommonPrefixes>" for contract in SMOKE_CONTRACTS)
    else:
        contract = prefix[len(CM_PREFIX):].split("/", 1)[0]
        body = "".join(
            f"<Contents><Key>{CM_PREFIX}{contract}/1h/{contract}-1h-{period}.zip</Key><Size>1000</Size></Contents>"
            f"<Contents><Key>{CM_PREFIX}{contract}/1h/{contract}-1h-{period}.zip.CHECKSUM</Key><Size>95</Size></Contents>"
            for period in (*SMOKE_CONTRACTS[contract], "2026-06", "2026-11")  # 封存线之后的月份也在桶里：计划必须不取
        )
    return f"<?xml version='1.0' encoding='UTF-8'?><ListBucketResult><IsTruncated>false</IsTruncated>{body}</ListBucketResult>".encode()


def smoke_fetch(world: SmokeWorld) -> Callable[[Any], Response]:
    """注入 ``HttpClient(fetch=…)`` 的离线路由：按主机与路径把请求分给四个源的 mock，其余一律 404。"""

    def fetch(parsed: Any) -> Response:
        world.calls.append(parsed.path)
        query = parse_qs(parsed.query)
        host = parsed.netloc.lower()
        if host == "fred.stlouisfed.org" and parsed.path == "/graph/fredgraph.csv":
            return Response(200, _smoke_fred(query["id"][0]), {})
        if host == SMOKE_LIST_HOST:  # ListObjectsV2：带 delimiter 的是合约目录列举，否则是某合约 1h/ 下的对象列举
            prefix = query["prefix"][0]
            return Response(200, _smoke_listing(prefix, "delimiter" in query), {})
        if host == "data.binance.vision" and parsed.path.startswith(f"/{CM_PREFIX}"):
            parts = parsed.path.strip("/").split("/")
            contract, name = parts[5], parts[-1]
            checksum = name.endswith(".CHECKSUM")
            period = name[len(f"{contract}-1h-"):-len(".zip.CHECKSUM" if checksum else ".zip")]
            if (contract, period) in world.missing:
                return Response(404, b"", {})
            payload = _smoke_cm_zip(contract, period)
            if not checksum:
                return Response(200, payload, {})
            digest = "0" * 64 if (contract, period) in world.bad_checksum else sha256_hex(payload)
            return Response(200, f"{digest}  {contract}-1h-{period}.zip\n".encode(), {})
        if host == "www.deribit.com" and parsed.path == "/api/v2/public/get_funding_rate_history":
            low, high = int(query["start_timestamp"][0]), int(query["end_timestamp"][0])
            rows = [
                {"timestamp": stamp, "index_price": 60000.0, "interest_8h": 1e-4, "interest_1h": 1.25e-5 * (1 if (stamp // HOUR_MS) % 3 else -1), "prev_index_price": 60000.0}
                for stamp in range(low, high + 1, HOUR_MS)
            ]
            return Response(200, json.dumps({"jsonrpc": "2.0", "result": rows, "usIn": 0, "usOut": 0, "usDiff": 0, "testnet": False}).encode(), {})
        if host == "api.llama.fi":
            days = (SEALED_FIRST_DATE + timedelta(days=10) - SMOKE_FROM.date()).days + 1
            if parsed.path == "/overview/dexs":
                chart = [[int((SMOKE_FROM + timedelta(days=day)).timestamp()), 1e9 * (1.0 + 0.01 * day)] for day in range(days)]
                return Response(200, json.dumps({"totalDataChart": chart, "total24h": 1e10, "total7d": 7e10}).encode(), {})
            rows = [{"date": int((SMOKE_FROM + timedelta(days=day)).timestamp()), "tvl": 4e10 * (1.0 + 1e-3 * day)} for day in range(days)]
            return Response(200, json.dumps(rows).encode(), {})
        return Response(404, b"", {})

    return fetch


def smoke_client(world: SmokeWorld, cfg: DataExtConfig) -> HttpClient:
    """冒烟客户端：闸门与限速和正式采集相同，请求全部走 :func:`smoke_fetch`，不睡眠、不重试。"""
    client = HttpClient(workers=cfg.workers, rate_per_sec=cfg.rate_per_sec, max_attempts=1, fetch=smoke_fetch(world), sleeper=lambda seconds: None)
    client.gate(VISION_SOURCE, workers=cfg.workers, rate_per_sec=cfg.rate_per_sec)
    for gate, rate in (("fred", FRED_RATE_PER_SEC), ("deribit", FUNDING_RATE_PER_SEC), ("llama", LLAMA_RATE_PER_SEC)):
        client.gate(gate, workers=1, rate_per_sec=rate)
    return client


def run_smoke(cfg: DataExtConfig, out_dir: str | Path = SMOKE_DIR) -> dict[str, Any]:
    """离线冒烟：合成世界 + 注入 ``fetch``，走完「计划 → 下载 → 封存断言 → 落盘 → 读回 → 续跑」全链路，只写 ``out_dir``。"""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    world = SmokeWorld(missing={("ETHUSD_241227", "2024-06")}, bad_checksum={("BTCUSD_PERP", "2024-06")})
    root = out_dir / BATCH3_DIR
    client, state = smoke_client(world, cfg), StateStore(state_path(root))
    settings = IngestSettings(workers=cfg.workers, min_free_gb=0.0, min_free_frac=0.0, log=lambda message: None, sleeper=lambda seconds: None)
    summaries = {
        "fred": ingest_source("fred", client, state, root, fred_units(), settings),
        "cm": ingest_source("cm", client, state, root, plan_units("cm", client=client), settings),
        "funding": ingest_source("funding", client, state, root, funding_units(start=SMOKE_FROM, end=SMOKE_FUNDING_END), settings),
        "defillama": ingest_source("defillama", client, state, root, defillama_units(), settings),
    }
    write_ingest_summary(root, summaries, proxy_used=False, smoke=True)
    assert export_manifests(root, state) == {"fred": 6, "cm": 6, "funding": 4, "defillama": 4}, "逐单元清单的行数应等于各源的采集单元数（资金费 984 小时切 2 页 × 2 品种）"
    fred, cm, funding, llama = (summaries[name] for name in SOURCES)
    assert (fred["status"], fred["n_ok"], fred["n_rows"], fred["last"]) == (COMPLETE, 6, 6 * ((DEV_LAST_DATE - FRED_FIRST.date()).days), str(DEV_LAST_DATE)), fred
    assert (cm["status"], cm["n_ok"], cm["n_missing"], cm["n_failed"]) == (PARTIAL, 4, 1, 1), cm  # 6 个归档：1 个 missing、1 个 .CHECKSUM 不符
    assert (funding["status"], funding["n_rows"], funding["first"], funding["last"]) == (COMPLETE, 2 * 984, "2024-05-01 00:00:00+00:00", "2024-06-10 23:00:00+00:00"), funding
    assert (llama["status"], llama["n_rows"], llama["last"]) == (COMPLETE, 4 * ((DEV_LAST_DATE - SMOKE_FROM.date()).days + 1), str(DEV_LAST_DATE)), llama
    landed = {name: load_batch3(root, DATASET_OF[name]) for name in SOURCES}
    assert landed["fred"]["obs_date"].max() == DEV_LAST_DATE and landed["fred"]["available_time"].max() == datetime(2026, 6, 2, tzinfo=UTC), landed["fred"].tail(2)
    assert landed["cm"]["open_time"].max() < DEV_SEALED_FROM and "ETHUSD_241227-1h-2024-06" not in {unit.key for unit in plan_units("cm", client=client)}
    assert landed["funding"]["stamp"].max() < DEV_SEALED_FROM and landed["defillama"]["snap_date"].max() == DEV_LAST_DATE
    for path in raw_dir(root, DATASET_OF["cm"]).rglob("*.zip"):
        assert not path.name.endswith(("2026-06.zip", "2026-11.zip")), path
    snapshots = list(raw_dir(root, DATASET_OF["defillama"]).glob("*/all.json"))
    assert len(snapshots) == 4, snapshots
    for path in snapshots:  # 落盘的原始快照里没有任何封存线之后的行
        payload = json.loads(path.read_bytes())
        seconds = [int(item[0]) for item in payload["totalDataChart"]] if isinstance(payload, dict) else [int(item["date"]) for item in payload]
        assert max(seconds) < epoch_ms(DEV_SEALED_FROM) // 1000, path
    for p in raw_dir(root, DATASET_OF["funding"]).rglob("*.json"):
        assert max(int(item["timestamp"]) for item in json.loads(p.read_bytes())) < epoch_ms(DEV_SEALED_FROM), p
    fred_raw = list(raw_dir(root, DATASET_OF["fred"]).rglob("*.csv"))
    assert len(fred_raw) == 6 and all(max(line.split(",", 1)[0] for line in p.read_text(encoding="utf-8").splitlines()[1:]) < "2026-06-01" for p in fred_raw)
    checks = [check_publication(root, DATASET_OF[name]) for name in SOURCES]
    assert [check.exit_code for check in checks] == [0, 0, 0, 0], checks
    # 续跑：已了结的单元不再请求，只有 failed 的那一个归档重试（zip + .CHECKSUM 共 2 次 + S3 列举）
    before = landed["cm"].height
    again = ingest_source("cm", client, state, root, plan_units("cm", client=client), settings)
    assert again["n_rows"] == before and load_batch3(root, DATASET_OF["cm"]).height == before, again
    state.close()
    return summaries


__all__ = [
    "BATCH3_DIR", "DATASET_OF", "FRED_SERIES", "FUNDING_INSTRUMENTS", "FUNDING_PAGE_HOURS", "LANDING", "LLAMA_ENDPOINTS", "SPECS", "SOURCES", "SOURCE_OF", "SmokeWorld",
    "Landing", "PublicationCheck", "SourceSpec", "assert_readable", "batch3_root", "build_landed", "check_publication", "check_publication_cli", "check_raw",
    "check_raw_cli", "cleanup_publication", "cm_archive_months", "cm_contract_dirs", "cm_expiry", "cm_unit", "cm_units", "defillama_units", "export_manifests",
    "folder_evidence", "fred_units", "funding_units", "ingest_source", "load_batch3", "make_batch3_client", "manifest_dir", "parse_cm_zip", "parse_defillama",
    "parse_fred_csv", "parse_funding_page", "plan_units", "publication_state", "raw_evidence", "read_batch3", "recover_publication", "run_smoke", "smoke_client",
    "smoke_fetch", "source_summary", "summary_path", "truncate_defillama", "truncate_fred", "truncate_funding", "verify_formal", "write_ingest_summary", "landing_files",
]
