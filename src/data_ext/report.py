"""入库报告的渲染：``DATA_COVERAGE_REPORT.md`` / ``DATA_QUALITY_REPORT.md`` / ``USAGE_FOR_RESEARCH_AGENT.md`` 与同名 JSON。

报告里的每一个数字都来自落盘的清单 / 状态库 / 构建、REST、回补与质检汇总，渲染时先插值再断言，不手写任何统计值。各数据集的
「当前状态」只用下面六种口径之一——**接口可访问不等于已下载**：

* ``已完整下载并验证``：归档桶里列得出、且落在下载窗口内的全部归档都已落盘并通过完整性校验与质检；
* ``已部分下载``：窗口内还有没下载成功或失败的归档；
* ``正在下载``：采集仍在进行（没有失败，只是还没跑完）；
* ``仅完成接口验证``：只确认了接口 / 归档存在，没有落盘；
* ``免费渠道不可获得``：公开免费渠道没有这份数据（附原因）；
* ``按计划暂缓（Batch 2 或二期）``：本轮不在范围内。
"""
from __future__ import annotations

import json
import re
from calendar import monthrange
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from .backfill import BACKFILL_SOURCE, backfill_dataset, backfill_path
from .config import DataExtConfig
from .discover import load_manifest, load_registry, period_date
from .http import HttpClient
from .quality import FROZEN_MIN_HOURS, LONG_GAP_MS, PLACEHOLDER_MAX_ROWS, QC_DIR, _jsonable, coverage_after_backfill, run_quality
from .state import StateStore
from .util import dir_size_bytes, write_bytes_atomic, write_json_atomic
from .vision import DATASETS, archive_key, archive_url

UTC = timezone.utc
STATUS_COMPLETE, STATUS_PARTIAL, STATUS_DOWNLOADING = "已完整下载并验证", "已部分下载", "正在下载"
STATUS_API_ONLY, STATUS_UNAVAILABLE, STATUS_DEFERRED = "仅完成接口验证", "免费渠道不可获得", "按计划暂缓（Batch 2 或二期）"
STATUSES: tuple[str, ...] = (STATUS_COMPLETE, STATUS_PARTIAL, STATUS_DOWNLOADING, STATUS_API_ONLY, STATUS_UNAVAILABLE, STATUS_DEFERRED)
COVERAGE_REPORT, QUALITY_REPORT, USAGE_REPORT = "DATA_COVERAGE_REPORT.md", "DATA_QUALITY_REPORT.md", "USAGE_FOR_RESEARCH_AGENT.md"
LONG_GAP_HOURS = LONG_GAP_MS // 3_600_000

DATASET_TITLES: dict[str, str] = {
    "um_klines_1h": "USDT 永续 1H 成交 K 线", "spot_klines_1h": "对应现货 1H 成交 K 线", "um_mark_price_1h": "USDT 永续 1H 标记价格 K 线",
    "um_premium_index_1h": "USDT 永续 1H 溢价指数 OHLC", "um_index_price_1h": "USDT 永续 1H 指数价格 OHLC",
    "um_funding_rate": "USDT 永续资金费率原始结算表", "metrics_5m": "USDT 永续 5 分钟 metrics（原始粒度）",
}
DATASET_ORDER: tuple[str, ...] = (
    "um_klines_1h", "spot_klines_1h", "um_mark_price_1h", "um_premium_index_1h", "um_index_price_1h", "um_funding_rate", "metrics_5m",
)
SUITABILITY: dict[str, str] = {
    "um_klines_1h": "适用。``available_time = open_time + 1h``；``as_of=`` 取「当时只知道什么」。注意已下架合约的冻结占位行（成交量 0）",
    "spot_klines_1h": "适用。``available_time = open_time + 1h``；没有成交的小时与停牌期间没有行（缺口，REST 也没有、无法回补），不补行；停牌 / 故障前最后一根的 ``close_time`` 会提前（质量报告 2.2）",
    "um_mark_price_1h": "适用。``available_time = open_time + 1h``；已下架合约同样有冻结占位行",
    "um_premium_index_1h": "适用。``available_time = open_time + 1h``；归档有空洞，REST 回补行以 ``source`` 区分；可为负",
    "um_index_price_1h": "适用。``available_time = open_time + 1h``；注意同名符号被新资产复用（如 LUNA）",
    "um_funding_rate": "适用。``calc_time`` 是实际结算时刻，费率到这一刻才确定；结算周期逐段反推，不假设 8 小时",
    "metrics_5m": "适用，但请用 ``reader.metrics_hourly()``（锁定的严格因果聚合）。原始行 ``create_time`` 的标签口径有两种（记区间开始 / 记区间结束），"
    "不能当成精确的可用时刻",
}
INCREMENTAL: dict[str, str] = {
    "monthly": "支持：重跑 discover → ingest（只取新归档）→ tail（当月）→ build；分区按「月 / 标的」幂等重建",
    "funding": "支持：月度归档增量 + REST 全历史重取（约 35 分钟）；``build.py --datasets um_funding_rate``",
    "daily": "支持：重跑 discover 列出新的日度归档 → ingest → build；某个月的日度归档没到齐时该月分区不重建",
}


# -- 格式化 ---------------------------------------------------------------------------
def _int(value: Any) -> str:
    return "n/a" if value is None else f"{int(value):,}"


def _pct(value: Any, digits: int = 2) -> str:
    return "n/a" if value is None else f"{100 * float(value):.{digits}f}%"


def _size(value: Any) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if value >= 1024**3:
        return f"{value / 1024**3:,.2f} GiB"
    return f"{value / 1024**2:,.1f} MiB" if value >= 1024**2 else f"{value / 1024:,.1f} KiB"


def _dt(value: Any) -> str:
    """ISO 字符串 / datetime → ``YYYY-MM-DD HH:MM``（UTC）；``None`` → ``n/a``。"""
    if value is None:
        return "n/a"
    text = value.isoformat() if isinstance(value, datetime) else str(value)
    return text[:16].replace("T", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    """Markdown 表；单元格里的竖线与换行会破坏表格，一律替换掉。每个表的列数由表头决定，行内列数不对直接报错。"""

    def cell(value: Any) -> str:
        return "n/a" if value is None else str(value).replace("|", "/").replace("\n", " ")

    lines = ["| " + " | ".join(cell(h) for h in headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"表格列数不一致：表头 {len(headers)} 列，这一行 {len(row)} 列：{row}")
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return lines


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _registry_summary(registry: pl.DataFrame) -> dict[str, Any]:
    perps, spots = registry.filter(pl.col("market") == "um"), registry.filter(pl.col("market") == "spot")
    return {
        "n_perps": perps.height, "n_perps_by_status": {str(k): int(v) for k, v in sorted(perps.group_by("exchange_status").len().iter_rows())},
        "n_perps_trading": int(perps["is_trading"].sum()), "n_perps_with_spot": int(perps["spot_symbol"].is_not_null().sum()),
        "n_perps_with_multiplier": int((perps["spot_multiplier"] > 1).sum()),
        "n_spots": spots.height, "n_spots_by_status": {str(k): int(v) for k, v in sorted(spots.group_by("exchange_status").len().iter_rows())},
        "n_perps_with_onboard_date": int(perps["onboard_date"].is_not_null().sum()),
    }


def bucket_updates(listed: pl.DataFrame, state: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """窗口内的归档里：本地按内容记了身份的个数、其中「桶里已经是另一个版本」的个数（身份 = 桶 ETag 的 MD5）。"""
    etags = dict(zip(listed["key"].to_list(), listed["etag_md5"].to_list(), strict=True))
    pairs = [(record.get("etag"), etags.get(key)) for key in listed["key"].to_list() if (record := state.get(key) or {}).get("status") == "ok"]
    known = [pair for pair in pairs if pair[0] and pair[1]]
    return len(known), sum(a != b for a, b in known)


def late_modifications(listed: pl.DataFrame, freq: str, grace_days: int = 2) -> dict[str, Any]:
    """归档桶里在所属周期结束 ``grace_days`` 天之后还被修改过的归档：交易所会批量重写历史归档，这里把它量出来。"""
    start = pl.col("period").str.strptime(pl.Date, "%Y-%m" if freq == "monthly" else "%Y-%m-%d")
    end = start.dt.offset_by("1mo") - pl.duration(days=1) if freq == "monthly" else start  # 周期结束：月度 = 当月最后一天，日度 = 当天
    modified = pl.col("last_modified").str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d")
    late = listed.select(pl.col("period"), end.alias("end"), modified.alias("modified")).filter(pl.col("modified") > pl.col("end") + pl.duration(days=grace_days))
    by_period = dict(sorted(Counter(late["period"].str.slice(0, 7).to_list()).items(), key=lambda item: -item[1]))
    return {
        "grace_days": grace_days, "n_listed": listed.height, "n_late_modified": late.height,
        "late_modified_min": str(late["modified"].min()) if late.height else None, "late_modified_max": str(late["modified"].max()) if late.height else None,
        "late_by_period": dict(list(by_period.items())[:8]), "n_periods_with_late": len(by_period),
    }


def collect_coverage(cfg: DataExtConfig, quality: dict[str, Any], backfill: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """逐数据集汇总清单 / 状态库 / 构建 / REST / 回补 / 质检 / 磁盘占用，并判定六选一的状态。"""
    registry = load_registry(cfg)
    discovery = _load_json(cfg.manifest_dir / "discovery_summary.json")
    datasets: dict[str, Any] = {}
    for dataset in DATASET_ORDER:
        manifest = load_manifest(cfg, dataset)
        state = StateStore(cfg.state_path).ok_keys(dataset)
        in_window = [cfg.start <= period_date(period) <= cfg.end for period in manifest["period"].to_list()]
        keys = manifest["key"].to_list()
        listed = [key for key, keep in zip(keys, in_window, strict=True) if keep]
        counts = Counter((state.get(key) or {}).get("status") or "unprocessed" for key in listed)
        rows = sum(int((state.get(key) or {}).get("n_rows") or 0) for key in listed)
        verified = sum(int(bool((state.get(key) or {}).get("checksum_verified"))) for key in listed)
        identity, updated = bucket_updates(manifest.filter(pl.Series(in_window, dtype=pl.Boolean)), state)
        qc_klines = (quality.get("klines") or {}).get(dataset)
        qc_metrics = quality.get("metrics") if dataset == "metrics_5m" else None
        qc_funding = quality.get("funding") if dataset == "um_funding_rate" else None
        qc = qc_klines or qc_metrics or qc_funding or {}
        folder = cfg.dataset_dir(dataset)
        raw_bytes = dir_size_bytes(cfg.raw_dir(dataset)) if cfg.raw_dir(dataset).exists() else 0
        extra = backfill_path(cfg.root, dataset)
        extra_bytes = extra.stat().st_size if extra.exists() else 0
        total_bytes = dir_size_bytes(folder) if folder.exists() else 0
        if counts["unprocessed"] and not counts["failed"]:
            status = STATUS_DOWNLOADING
        elif counts["unprocessed"] or counts["failed"] or counts["missing"]:
            status = STATUS_PARTIAL  # 「桶里列出但取不到」同样是没下载成功，不能写成「已完整下载」
        elif qc_klines is not None or qc_metrics is not None or dataset == "um_funding_rate" and quality.get("funding"):
            status = STATUS_COMPLETE
        else:
            status = STATUS_PARTIAL  # 归档都在，但还没质检：不写成「已验证」
        info = (discovery.get("datasets") or {}).get(dataset) or {}
        datasets[dataset] = {
            "title": DATASET_TITLES[dataset], "status": status, "granularity": "5 分钟" if dataset == "metrics_5m" else "1 小时" if dataset != "um_funding_rate" else "逐次结算",
            "n_symbols_registry": registry.filter(pl.col("market") == DATASETS[dataset].market).height,
            "n_symbols_with_data": qc.get("n_symbols"),
            "first_time": qc.get("first_open_time") or qc.get("first_create_time") or qc.get("first_calc_time"),
            "last_time": qc.get("last_open_time") or qc.get("last_create_time") or qc.get("last_calc_time"),
            "n_rows": qc.get("n_events") if qc_funding else qc.get("n_rows"),
            "missing_ratio": (qc_klines or {}).get("missing_ratio") if qc_klines else (qc_metrics or {}).get("missing_ratio"),
            "bucket": {
                "n_dirs": info.get("n_dirs"), "n_target_symbols": info.get("n_target_symbols"), "n_archives_total": info.get("n_archives"),
                "n_symbols_with_archives": info.get("n_symbols_with_archives"), "first_period": info.get("first_period"), "last_period": info.get("last_period"),
                "total_bytes": info.get("total_bytes"), "n_without_checksum": info.get("n_without_checksum"), "n_without_etag_md5": info.get("n_without_etag_md5"),
                "n_outside_window": len(keys) - len(listed),
            },
            "window": {"n_listed": len(listed), "n_ok": counts["ok"], "n_missing": counts["missing"], "n_failed": counts["failed"],
                       "n_unprocessed": counts["unprocessed"], "n_checksum_verified": verified, "n_rows_archives": rows,
                       "n_identity_known": identity, "n_bucket_updated": updated},
            "rewrites": late_modifications(manifest.filter(pl.Series(in_window, dtype=pl.Boolean)), DATASETS[dataset].freq),
            "rest": _load_json(cfg.manifest_dir / f"{dataset}_tail_summary.json"),
            "build": _load_json(cfg.manifest_dir / f"{dataset}_build_summary.json"),
            "backfill": backfill.get(dataset), "quality": qc_klines or qc_metrics, "funding": qc_funding,
            "disk": {"raw_bytes": raw_bytes, "backfill_bytes": extra_bytes, "total_bytes": total_bytes,
                     "partition_bytes": max(total_bytes - raw_bytes - extra_bytes, 0)},
        }
        if status == STATUS_COMPLETE:
            assert not (counts["unprocessed"] or counts["failed"] or counts["missing"]), (dataset, dict(counts))  # 「已完整下载并验证」的前提
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "window": {"start": cfg.start.isoformat(), "end": cfg.end.isoformat(), "core_start": cfg.core_start.isoformat()},
        "registry": _registry_summary(registry), "datasets": datasets, "funding_quality": quality.get("funding"),
        "kline_cross_mismatch": (quality.get("panel_crosscheck") or {}).get("n_mismatch_rows"),  # K 线类：与主仓库更早下载的那一批是否逐列一致
        "disk_total_bytes": sum(item["disk"]["total_bytes"] for item in datasets.values()),
        "statuses": list(STATUSES),
    }
STATUS_MEANING: dict[str, str] = {
    STATUS_COMPLETE: "归档桶里列得出、且落在下载窗口内的全部归档都已落盘，通过完整性校验（zip CRC + 字节数 + ETag MD5 + 抽样 sha256）与质检",
    STATUS_PARTIAL: "窗口内还有没下载成功、失败，或桶里列出但取不到的归档，或者归档已齐但尚未质检",
    STATUS_DOWNLOADING: "采集仍在进行（没有失败，只是还没跑完）",
    STATUS_API_ONLY: "只确认了接口 / 归档存在，没有落盘",
    STATUS_UNAVAILABLE: "公开免费渠道没有这份数据（见「不可得清单」的阻塞原因）",
    STATUS_DEFERRED: "本轮不在范围内",
}
NOT_AVAILABLE: tuple[tuple[str, str, str], ...] = (
    ("历史资金费率上下限（cap / floor）变更记录", STATUS_UNAVAILABLE,
     "``/fapi/v1/fundingInfo`` 只给**当前**规则，官方公告没有结构化的历史版本。已落盘当前规则快照；历史上的费率极值只能从实际结算里观察"),
    ("更早的结算时刻标记价", STATUS_UNAVAILABLE,
     "REST ``fundingRate`` 的 ``markPrice`` 字段在 {mark_first} 之前为空。可用 ``um_mark_price_1h`` 的小时级标记价格近似"),
    ("已下架合约的官方上线日期", STATUS_UNAVAILABLE,
     "``exchangeInfo`` 只含在架合约，归档桶也没有上线时间。已用「首根 K 线时间」代替并单独成列，不冒充官方日期"),
    ("带时间戳的历史 ``exchangeInfo`` / 上下架公告", STATUS_UNAVAILABLE,
     "没有官方历史快照。上下架时间只能从首末有效 K 线推断（见 ``symbol_lifecycle`` 表）"),
    ("早于 2020-09-01 的 5 分钟 metrics", STATUS_UNAVAILABLE, "Binance 归档桶的 metrics 日度归档从 2020-09-01 才开始"),
    ("现货的持仓量 / 多空比 metrics", STATUS_UNAVAILABLE, "Binance 只发布 U 本位合约的 metrics，现货没有对应归档"),
    ("被重写之前的归档原样", STATUS_UNAVAILABLE,
     "交易所会事后重写归档桶里的历史文件，也不保留发布记录：某一版归档只有在它被重写之前下载过才拿得到（质量报告第 7 节）"),
)
DEFERRED: tuple[tuple[str, str], ...] = (
    ("Deribit DVOL、DefiLlama", "Batch 2"),
    ("OKX / Bybit 的 1H K 线（跨交易所，需显式符号映射）", "Batch 2"),
    ("Binance 5 分钟 K 线（动态 Top-50 并集，先估算磁盘）", "Batch 2"),
    ("逐笔成交（aggTrades）、盘口深度、bookTicker、实时守护进程、杂项爬虫", "任务书明确不在本轮范围"),
)


def render_coverage(coverage: dict[str, Any]) -> list[str]:
    c, r = coverage, coverage["registry"]
    w = c["window"]
    kline_note = "K 线类归档与主仓库更早下载的那一批在现有面板范围内逐列一致（质量报告第 9 节）；" if c.get("kline_cross_mismatch") == 0 else ""
    lines = [
        "# 数据覆盖报告（data_ext）", "",
        f"> 生成时间：{c['generated_at']}（UTC）。下载窗口：{w['start']} ~ {w['end']}（核心完整窗自 {w['core_start']} 起）；"
        "窗口末尾里归档还没发布的当月数据来自 REST 快照。全部时间均为 UTC。", "",
        "## 1. 状态口径（六选一）", "",
        "**接口可访问不等于已下载。** 每个数据集的状态只看落盘并通过校验的归档，不看接口是否通。", "",
    ]
    lines += _table(["状态", "含义"], [[status, STATUS_MEANING[status]] for status in STATUSES])
    lines += ["", "## 2. 逐数据集覆盖", "",
              "* 「标的数」是磁盘上实际有数据的标的数（含已下架）；「总记录数」是清洗后 Parquet 的行数（资金费率为结算条数）。",
              "* 「缺口比例」：K 线类是首末 K 线之间应当有、实际没有的小时占比（冻结占位行算有行）；metrics 是去重后 5 分钟槽位的缺口占比。"
              "「回补后仍缺」是再用 REST 定点回补之后仍然缺的小时数。",
              "* 「磁盘占用」含原始归档、清洗后分区与状态 / 清单文件。",
              "* 归档的发布有延迟（月度归档在次月发布，metrics 日度归档在次日陆续发布）：窗口末尾里归档桶尚未发布的不算缺口，也不计入「窗口内归档」——"
              "月度数据集的当月尾巴已由 REST 快照补上，metrics 的最后一天在下次增量更新时补上（见第 9 节）。",
              "* **历史归档不是发布后就不变的**：Binance 会事后重写归档桶里的历史文件（各数据集的「归档的修改时间」一栏量出了规模）。"
              + kline_note + "metrics 上实测过主仓库下载之后当晚就被重写、取值随之变化的例子（质量报告第 7 节）。data_ext 落盘的是下载当时的版本；"
              "`ingest.py` 每次都会报出「本地下载之后又被重写」的归档数，默认不重下（已落盘的数据保持可复现），`--refresh-updated` 才换成桶里的新版本。", ""]
    rows = []
    for name, d in c["datasets"].items():
        backfill = d["backfill"] or {}
        remaining = backfill.get("remaining_hours") if backfill else None
        rows.append([
            f"**{name}**", d["title"], _int(d["n_symbols_with_data"]), _dt(d["first_time"]), _dt(d["last_time"]), d["granularity"], _int(d["n_rows"]),
            _pct(d["missing_ratio"], 4), _int(remaining), _size(d["disk"]["total_bytes"]),
            INCREMENTAL["daily" if name == "metrics_5m" else "funding" if name == "um_funding_rate" else "monthly"], d["status"],
        ])
    lines += _table(["数据集", "内容", "标的数", "最早时间", "最新时间", "粒度", "总记录数", "缺口比例", "回补后仍缺（小时）", "磁盘占用", "自动增量更新", "当前状态"], rows)
    lines += ["", "## 3. 逐数据集明细", ""]
    for name, d in c["datasets"].items():
        bucket, window, disk, rest, build = d["bucket"], d["window"], d["disk"], d["rest"] or {}, d["build"] or {}
        fmt = (d["quality"] or {}).get("format") or {}
        key = archive_key(name, "<SYMBOL>", "<YYYY-MM-DD>" if name == "metrics_5m" else "<YYYY-MM>")
        source = f"* 数据源：Binance Vision 归档桶（官方公开归档，直链形如 `{archive_url(key)}`）"
        if name == "um_funding_rate":
            source += "；另用 Binance 公开 REST `/fapi/v1/fundingRate` 取全历史做交叉核对、补结算标记价与当月尾部"
        elif name != "metrics_5m":
            source += "；当月尾部来自 Binance 公开 REST 快照"
        lines += [f"### {name} — {d['title']}", "", f"**当前状态：{d['status']}**", "", source,
                  f"* 标的：注册表内 {d['n_symbols_registry']} 个，归档桶里留有该数据集归档的 {_int(bucket['n_symbols_with_archives'])} 个，磁盘上有数据的 {_int(d['n_symbols_with_data'])} 个",
                  f"* 归档桶：目录 {bucket['n_dirs']} 个、目标标的 {bucket['n_target_symbols']} 个；归档 {_int(bucket['n_archives_total'])} 个"
                  f"（{bucket['first_period']} ~ {bucket['last_period']}，{_size(bucket['total_bytes'])}），其中落在下载窗口外的 {_int(bucket['n_outside_window'])} 个"
                  f"（窗口 {w['start']} 起才下载）；没有 CHECKSUM 的 {_int(bucket['n_without_checksum'])} 个、桶里没有 MD5 的 {_int(bucket['n_without_etag_md5'])} 个", ""]
        lines += _table(
            ["窗口内归档", "已下载", "桶里列出但取不到", "下载失败", "尚未处理", "sha256 抽样核对", "归档内行数"],
            [[_int(window["n_listed"]), _int(window["n_ok"]), _int(window["n_missing"]), _int(window["n_failed"]), _int(window["n_unprocessed"]),
              _int(window["n_checksum_verified"]), _int(window["n_rows_archives"])]],
        )
        if name == "metrics_5m" and str(bucket.get("last_period") or "") < w["end"]:
            lines += ["", f"归档桶里最新的一天是 {bucket['last_period']}：它之后到窗口末日 {w['end']} 的日度归档在生成本报告时（{c['generated_at'][:16]} UTC）"
                      f"还没有发布，这几天的 5 分钟行目前不在磁盘上；下次运行 ``discover.py → ingest.py`` 会自动补上。"]
        rw = d.get("rewrites") or {}
        if rw.get("n_listed"):
            unknown = window["n_ok"] - window["n_identity_known"]
            lines += ["", f"归档更新检测：已下载的 {_int(window['n_ok'])} 个归档里 {_int(window['n_identity_known'])} 个按内容记了身份（与桶里 ETag 的 MD5 一致）"
                      + (f"，其余 {_int(unknown)} 个还没记（运行 ``ingest.py --verify`` 补上）" if unknown else "")
                      + f"；**其中 {_int(window['n_bucket_updated'])} 个在下载之后又被 Binance 重写**"
                      + ("，本地不是桶里的最新版本（运行 ``ingest.py --refresh-updated`` 才会更新，更新会改变历史取值）。"
                         if window["n_bucket_updated"] else "，本地就是桶里的当前版本。"), "",
                      f"归档的修改时间：{_int(rw['n_late_modified'])} 个（{_pct(rw['n_late_modified'] / rw['n_listed'], 1)}）归档在所属周期结束 "
                      f"{rw['grace_days']} 天之后还被修改过"
                      + (f"（修改日期 {_dt(rw['late_modified_min'])} ~ {_dt(rw['late_modified_max'])}；最多的几个周期："
                         + "、".join(f"{period} {_int(n)}" for period, n in rw["late_by_period"].items()) + "）。交易所会批量重写历史数据。"
                         if rw["n_late_modified"] else "。")]
        if rest:
            lines += ["", f"REST：{rest.get('as_of', 'n/a')} 的快照，{rest.get('n_symbols', 'n/a')} 个标的中成功 {_int(rest.get('n_ok'))}、"
                      f"REST 已不认（已下架 / 尚未上线）{_int(rest.get('n_unavailable'))}、失败 {_int(len(rest.get('failures') or []))}，"
                      f"{_int(rest.get('n_rows'))} 行。被 REST 拒绝的标的要等月度归档发布。"]
        funding = d.get("funding") or {}
        if funding:
            lines += ["", f"清洗后结算表：{funding['n_symbols']} 个合约、{_int(funding['n_events'])} 条结算（月度归档 {_int(funding['n_from_archive'])} 条、"
                      f"仅 REST {_int(funding['n_rest_only'])} 条）；与 REST 重叠的 {_int(funding['n_rest_compared'])} 条中对不上 "
                      f"{_int(funding['n_rest_mismatched'])} 条。"]
        elif build or fmt or (d["quality"] or {}).get("n_partitions") is not None:
            if name == "metrics_5m":
                lines += ["", f"清洗后分区：{_int((d['quality'] or {}).get('n_partitions'))} 个（按标签所在月 / 标的）；"
                          f"构建失败 {_int((build or {}).get('n_failed'))}、待下载 {_int((build or {}).get('n_pending'))}。"]
            else:
                lines += ["", f"清洗后分区：月度归档 {_int(fmt.get('n_partitions_monthly'))} 个、当月尾部 {_int(fmt.get('n_partitions_rest'))} 个；"
                          f"构建失败 {_int(build.get('n_failed'))}、待下载 {_int(build.get('n_pending'))}。"]
        if d["backfill"]:
            b = d["backfill"]
            lines += ["", f"归档空洞的 REST 回补：{_int(b['n_gaps'])} 段缺口共 {_int(b['n_missing_hours'])} 小时，取回 {_int(b['n_rows_backfilled'])} 小时"
                      f"（补齐 {_int(b['n_gaps_filled'])} 段、部分补到 {_int(b['n_gaps_partial'])} 段、REST 也无数据 {_int(b['n_gaps_empty'])} 段、"
                      f"已下架取不到 {_int(b['n_unavailable'])} 段、失败 {_int(b['n_failures'])}），缺口两端一致性 "
                      f"{_int(b['boundary'].get('n_equal'))} / {_int(b['boundary'].get('n_compared'))}。回补行 ``source = '{BACKFILL_SOURCE}'``。"]
        lines += ["", f"磁盘：原始归档 {_size(disk['raw_bytes'])}、清洗后分区 {_size(disk['partition_bytes'])}、回补 {_size(disk['backfill_bytes'])}，合计 {_size(disk['total_bytes'])}", ""]
    lines += ["## 4. 标的注册表（防幸存者偏差）", "",
              f"* USDT 永续：{r['n_perps']} 个（在架交易中 {r['n_perps_trading']} 个）。按交易所状态："
              + "、".join(f"{status} {_int(n)}" for status, n in r["n_perps_by_status"].items()) + "。",
              "* 归档桶里留有 K 线、但 ``exchangeInfo`` 里已经查不到的合约标为 ``ARCHIVED``——它们只有归档桶还记得，全部保留在注册表与数据里。",
              f"* 对应现货：{r['n_spots']} 个 ``<BASE>USDT`` 交易对（{r['n_perps_with_spot']} 个永续有现货对应，其中 {r['n_perps_with_multiplier']} 个带 ``1000`` / ``1000000`` 面值前缀，"
              "如 ``1000PEPE`` 永续对应 ``PEPEUSDT`` 现货；乘数记在注册表 ``spot_multiplier`` 列）。现货状态："
              + "、".join(f"{status} {_int(n)}" for status, n in r["n_spots_by_status"].items()) + "。",
              f"* ``onboard_date`` 只有在架合约才有（{r['n_perps_with_onboard_date']} 个）；已下架合约该列为空，请用 ``symbol_lifecycle`` 表里的首根 K 线时间。", "",
              "## 5. 存储统计", ""]
    lines += _table(
        ["数据集", "原始归档", "清洗后分区", "REST 回补", "合计"],
        [[name, _size(d["disk"]["raw_bytes"]), _size(d["disk"]["partition_bytes"]), _size(d["disk"]["backfill_bytes"]), _size(d["disk"]["total_bytes"])]
         for name, d in c["datasets"].items()] + [["**合计**", "", "", "", _size(c["disk_total_bytes"])]],
    )
    lines += ["", f"落盘根目录：``data_ext/``（已在 ``.gitignore``，不入库）。合计 {_size(c['disk_total_bytes'])}。", "",
              "## 6. 是否适用于无未来函数回测", ""]
    lines += _table(["数据集", "说明"], [[f"**{name}**", SUITABILITY[name]] for name in c["datasets"]])
    lines += ["", "## 7. 免费渠道不可获得", ""]
    lines += _unavailable_table(coverage.get("funding_quality"))
    lines += ["", "## 8. 按计划暂缓", ""]
    lines += _table(["数据", "安排"], [[item, plan] for item, plan in DEFERRED])
    lines += ["", "## 9. 增量更新", "", "```bash",
              "uv run --extra ingest python scripts/data_ext/discover.py --proxy http://127.0.0.1:7897   # 重新列举归档桶（新月份 / 新合约 / 新发布的日度归档）",
              "uv run --extra ingest python scripts/data_ext/ingest.py  --proxy http://127.0.0.1:7897   # 断点续传：只下载还没有的归档",
              "uv run --extra ingest python scripts/data_ext/tail.py    --proxy http://127.0.0.1:7897   # 当月尾部 + 资金费率全历史 + 当前规则快照",
              "uv run --extra ingest python scripts/data_ext/build.py                               # 幂等重建有变化的分区",
              "uv run --extra ingest python scripts/data_ext/report.py --proxy http://127.0.0.1:7897   # 质检 → 归档空洞回补 → 重写三份报告",
              "```", "",
              "`ingest.py` 与 `build.py` 可以随时中断再重跑；磁盘可用空间低于 100 GB 或 20% 时下载自动暂停并报告。", ""]
    return lines
ANOMALY_MEANING: dict[str, str] = {
    "off_grid": "结算时刻离整点超过 2 秒（归档里的毫秒抖动，原样保留，不四舍五入到整点）",
    "irregular_gap": "相邻两次结算的差值离整小时超过 5 分钟",
    "missed_settlements": "孤立的差值是此前确认周期的整数倍：中间漏了结算记录（归档缺条或交易所漏结算）",
    "unknown_interval": "孤立的整小时差值，但不属于 {1, 2, 4, 8} 小时",
    "transient": "孤立的规则差值（连续不足 3 个）：偶发的一次提前 / 推迟结算，不改变周期",
    "published_mismatch": "归档文件里公布的结算周期与相邻差值对不上（公布值滞后于实际变更）",
}


def _unavailable_table(funding: dict[str, Any] | None) -> list[str]:
    first = (funding or {}).get("mark_price_first")  # datetime（质检直接给的）或 ISO 字符串（从 JSON 读回的）
    rows = [[item, status, reason.format(mark_first=_dt(first)[:10] if first is not None else "更早期")] for item, status, reason in NOT_AVAILABLE]
    return _table(["数据", "状态", "阻塞原因与替代办法"], rows)


def _metrics_cross_numbers(mx: dict[str, Any]) -> str:
    """metrics 面板交叉核对的数字（摘要、第 7 / 8 节与用法文档共用同一句）。"""
    verdict = "逐键逐列完全一致" if mx["exact_match"] else "**不一致**"
    return (
        f"现有面板 {_int(mx['n_main_symbols'])} 个合约、{_dt(mx['window'][0])} ~ {_dt(mx['window'][1])} 的范围内，两边都有的 {_int(mx['n_both'])} 行里"
        f"不一致 {_int(mx['n_mismatch_rows'])} 行，仅现有面板有 {_int(mx['n_only_main'])} 行、仅 data_ext 有 {_int(mx['n_only_ext'])} 行——{verdict}"
    )


def _pairs(pairs: list[tuple[str, Any]]) -> list[str]:
    return _table(["项目", "数值"], [[name, value] for name, value in pairs])


def _episode_rows(episodes: list[dict[str, Any]]) -> list[list[Any]]:
    """全市场同步缺口表的行；没有时段时给一行「无」（空表在 Markdown 里不渲染）。"""
    return [[_dt(row["start"]), _dt(row["end"]), _int(row["hours"]), _pct(row["min_coverage"]), _int(row["min_present"])] for row in episodes] \
        or [["无", "", "", "", ""]]


def _sym_rows(items: list[dict[str, Any]], *columns: str) -> list[list[Any]]:
    """逐标的表：时间列写成 ``YYYY-MM-DD HH:MM``，幅度列写成百分比。"""

    def cell(name: str, value: Any) -> Any:
        if value is None:
            return None
        if name in ("max_abs_return", "missing_ratio"):
            return _pct(value, 4)
        if isinstance(value, datetime) or isinstance(value, str) and len(value) > 10 and value[:4].isdigit() and "T" in value:
            return _dt(value)
        return value

    return [[cell("symbol", item.get("symbol")), *[cell(name, item.get(name)) for name in columns]] for item in items]


def render_klines_quality(lines: list[str], klines: dict[str, Any], backfill: dict[str, dict[str, Any]]) -> None:
    lines += ["## 2. K 线类数据集", "",
              f"* 「缺口」= 某标的首末 K 线之间应当有、实际没有的小时；≥ {LONG_GAP_HOURS} 小时的单列为「停牌 / 中断」，其余是「短缺口」。只统计，不补行。",
              f"* 「冻结」= 与上一根完全相同（带成交量的数据集另加成交量）的连续段；连续 ≥ {FROZEN_MIN_HOURS} 小时才算「长冻结」。只统计，不剔除。",
              "* 逐标的缺口合计与逐小时「在市但无行」合计在每个数据集上都相等（质检时断言），两套口径互为校验。", ""]
    rows = []
    for name, q in klines.items():
        b = backfill.get(name) or {}
        rows.append([f"**{name}**", _int(q["n_symbols"]), _int(q["n_rows"]), _int(q["n_missing"]), _int(q["n_missing_long"]), _int(q["n_missing_short"]),
                     _pct(q["missing_ratio"], 4), _int(b.get("remaining_hours")) if b else "未回补", _int(q["n_off_hour"]),
                     _int(q["n_close_time_off_hour"]), _int(q["n_symbols_close_time_off_hour"]), _int(q["n_ohlc_invalid"]), _int(q["n_price_null"])])
    lines += _table(["数据集", "标的数", "行数", "缺口（小时）", "其中停牌 / 中断", "其中短缺口", "缺口比例", "回补后仍缺（小时）", "非整点行",
                     "close_time 不在整点边界", "涉及标的数", "OHLC 不合法行", "空价格行"], rows)
    lines += ["", "### 2.1 零成交、冻结占位行、极端收益", ""]
    rows = []
    for name, q in klines.items():
        rows.append([
            f"**{name}**", f"{_int(q['n_zero_volume'])}（{_pct(q['zero_volume_ratio'])}）" if q["n_zero_volume"] is not None else "无成交量列",
            _int(q["n_symbols_frozen_24h"]), _int(q["n_frozen_hours"]), _int(q["n_symbols_placeholder_tail"]), _int(q["n_placeholder_tail_rows"]),
            _int(q["n_extreme_return"]), _int(q["n_symbols_extreme_return"]), len(q["suspect_unit_change_or_symbol_reuse"]),
        ])
    lines += _table(
        ["数据集", "零成交 K 线", "长冻结的标的数", "长冻结小时数", "尾部至今仍是冻结占位行的标的数", "尾部冻结占位行数", "1H 收盘变动超过 50% 的行数", "涉及标的数",
         "疑似单位变更 / 符号复用的标的数"],
        rows,
    )
    for name, q in klines.items():
        lines += ["", f"#### {name}", "",
                  "* 冻结最长的标的（``last_valid`` 是最后一根有成交 / 未冻结的 K 线；``tail`` 是序列尾部连续冻结的小时数）：", ""]
        lines += _table(["标的", "最长冻结（小时）", "首根 K 线", "最后有效 K 线", "尾部冻结（小时）", "长冻结合计（小时）"],
                        _sym_rows(q["frozen_top"], "longest_frozen_hours", "first_open_time", "last_valid_open_time", "tail_frozen_hours", "n_frozen_hours"))
        lines += ["", "* 缺口最大的标的：", ""]
        lines += _table(["标的", "缺口（小时）", "停牌 / 中断段数", "停牌 / 中断小时", "短缺口小时"],
                        _sym_rows(q["missing_top"], "n_missing", "n_gaps_long", "n_missing_long", "n_missing_short"))
        if q.get("returns_checked", True):
            lines += ["", "* 极端收益最多的标的：", ""]
            lines += _table(["标的", "变动超过 50% 的行数", "最大小时变动"], _sym_rows(q["extreme_top"], "n_extreme_return", "max_abs_return"))
        else:
            lines += ["", "* 溢价指数可正可负、围绕 0 波动，相邻两根的变化比例没有意义，不做极端收益与符号复用检查。"]
        if q["suspect_unit_change_or_symbol_reuse"]:
            lines += ["", "* 相邻两根收盘价变动超过 10 倍——疑似面值单位变更或同名符号被新资产复用，使用前必须逐个核对：", ""]
            lines += _table(["标的", "变动超过 50% 的行数", "最大小时变动"], _sym_rows(q["suspect_unit_change_or_symbol_reuse"], "n_extreme_return", "max_abs_return"))
        lines += ["", "* 按交易所状态（状态取自采集当天的 ``exchangeInfo``；``ARCHIVED`` = 已彻底下架、``exchangeInfo`` 里查不到）：", ""]
        lines += _table(["交易所状态", "标的数", "尾部是冻结占位行", "缺口（小时）", "其中最晚的最后有效 K 线"],
                        [[row["exchange_status"], _int(row["n_symbols"]), _int(row["n_placeholder_tail"]), _int(row["n_missing"]), _dt(row["latest_last_valid"])]
                         for row in q["by_exchange_status"]])
        lines += ["", "* 全市场同步缺口（覆盖率低于 98% 的连续时段；覆盖率 = 该小时有行的标的数 / 当时在市的标的数；只按月度归档与当月尾部分区统计，"
                  "不含 REST 回补行）：", ""]
        lines += _table(["开始", "结束", "小时数", "最低覆盖率", "最少有行标的数"], _episode_rows(q["coverage_episodes"]))
        if q.get("coverage_episodes_after_backfill") is not None:
            lines += ["", f"* 并入 REST 回补行之后（读取入口默认看到的数据），覆盖率仍低于 98% 的连续时段共 "
                      f"{_int(q['n_hours_coverage_below_98pct_after_backfill'])} 小时（回补前 {_int(q['n_hours_coverage_below_98pct'])} 小时）：", ""]
            lines += _table(["开始", "结束", "小时数", "最低覆盖率", "最少有行标的数"], _episode_rows(q["coverage_episodes_after_backfill"]))
    flagged = {name: q for name, q in klines.items() if q["n_close_time_unusual_hours"]}
    lines += ["", "### 2.2 ``close_time`` 不在整点边界的行", "",
              "``close_time`` 应等于 ``open_time + 1h − 1 毫秒``。现货在停牌 / 故障前后的最后一根 K 线会提前收盘（``close_time`` 是最后一笔成交的时刻），"
              "所以现货里有少量这样的行；UM 的四个序列没有。它们是真实的交易所事件，只标注、不修改；``available_time`` 仍记 ``open_time + 1h``（保守取值）。"
              "逐小时明细在 ``_manifest/quality/<dataset>_close_time.parquet``。", ""]
    if flagged:
        lines += _table(
            ["数据集", "K 线开始时间", "行数", "标的数", "close_time − open_time（秒）最小", "最大"],
            [[f"**{name}**", _dt(row["open_time"]), _int(row["n_rows"]), _int(row["n_symbols"]),
              "n/a" if row["min_offset_ms"] is None else f"{row['min_offset_ms'] / 1000:,.1f}",
              "n/a" if row["max_offset_ms"] is None else f"{row['max_offset_ms'] / 1000:,.1f}"]
             for name, q in flagged.items() for row in q["close_time_unusual_top"]],
        )
        if any(q["n_close_time_unusual_hours"] > len(q["close_time_unusual_top"]) for q in flagged.values()):
            lines += ["", "（每个数据集只列行数最多的 30 个小时。）"]
    else:
        lines += ["五个数据集都没有这样的行。"]


def render_quality(quality: dict[str, Any], coverage: dict[str, Any]) -> list[str]:
    """质量报告（任务 1 的审计结果放在 ``quality['metrics_panel_audit']``）。"""
    klines, funding, metrics = quality.get("klines") or {}, quality.get("funding") or {}, quality.get("metrics")
    backfill = {name: d["backfill"] for name, d in coverage["datasets"].items() if d["backfill"]}
    audit = quality.get("metrics_panel_audit") or {}
    lines = [
        "# 数据质量报告（data_ext）", "",
        f"> 生成时间：{quality.get('generated_at', 'n/a')}（UTC）。所有数字来自 ``data_ext/binance/_manifest/quality/`` 下的逐标的质检表与汇总 JSON；"
        "质检只统计、不修改数据。逐标的明细表（Parquet）见同目录，研究方可直接读取。", "",
        "## 1. 结论摘要", "",
    ]
    for name, q in klines.items():
        b = backfill.get(name) or {}
        lines.append(
            f"* **{name}**：{q['n_symbols']} 个标的、{_int(q['n_rows'])} 行；缺口 {_int(q['n_missing'])} 小时（停牌 / 中断 {_int(q['n_missing_long'])}、"
            f"短缺口 {_int(q['n_missing_short'])}）" + (f"，REST 回补后仍缺 {_int(b['remaining_hours'])} 小时" if b else "（未做 REST 回补）")
            + f"；长冻结 {q['n_symbols_frozen_24h']} 个标的、{_int(q['n_frozen_hours'])} 小时；非整点行 {_int(q['n_off_hour'])}、OHLC 不合法行 "
            f"{_int(q['n_ohlc_invalid'])}、close_time 不在整点边界 {_int(q['n_close_time_off_hour'])} 行（{q['n_symbols_close_time_off_hour']} 个标的）。"
        )
    if funding:
        lines.append(
            f"* **um_funding_rate**：{funding['n_symbols']} 个合约、{_int(funding['n_events'])} 条结算；与 REST 重叠的 {_int(funding['n_rest_compared'])} 条中"
            f"对得上 {_int(funding['n_rest_matched'])} 条、对不上 {_int(funding['n_rest_mismatched'])} 条；确认周期段 {_int(funding['n_interval_segments'])} 个、"
            f"周期变化 {_int(funding['n_interval_changes'])} 次。"
        )
    if metrics:
        lines.append(
            f"* **metrics_5m**：{metrics['n_symbols']} 个标的、{_int(metrics['n_rows'])} 行；去重后缺口 {_int(metrics['n_missing'])} 个 5 分钟槽位"
            f"（{_pct(metrics['missing_ratio'], 4)}），重复行 {_int(metrics['n_duplicate_rows'])}。"
        )
    mx = (metrics or {}).get("panel_crosscheck")
    if mx:
        lines.append(f"* data_ext 自己下载的 5 分钟归档经读取入口聚合成 1H 后，与主仓库现有 ``data/metrics_panel`` 逐键逐列核对：{_metrics_cross_numbers(mx)}。")
    cross = quality.get("panel_crosscheck")
    if cross:
        lines.append(
            f"* 与主仓库现有 ``data/panel`` 在同一 ``(symbol, timestamp)`` 上逐列核对：共同 {_int(cross['n_both'])} 行，OHLCV 不一致 "
            f"{_int(cross['n_mismatch_rows'])} 行；标记收盘价不一致 {_int(cross['mark']['n_mismatch'])} 行。"
        )
    lines.append("")
    if klines:
        render_klines_quality(lines, klines, backfill)
    lines += ["", "## 3. 下架覆盖与「最后有效时间」", "",
              "**已下架合约的归档在 Binance 归档桶里不会停止**：下架之后仍按小时发布冻结的占位行（OHLC 不变、成交量为 0），可以持续数年"
              "（FTT、RAY 自 2022-11 下架至今仍是占位行）。因此：", "",
              "* 归档的最后一行、注册表里的 ``last_kline_period`` 都**不是**下架时间；",
              "* 带成交量的序列用 ``last_traded_open_time``（最后一根有成交的 K 线）作为最后有效时间；其余序列用 ``last_valid_open_time``"
              "（末行减去尾部冻结）；",
              "* 这张表在 ``_manifest/quality/symbol_lifecycle.parquet``：每个永续标的的交易所状态、上线日期（仅限在架合约）、四个价格序列各自的首行 / 末行 / 最后有效时间；",
              "* 做市值 / 成交额筛选时请先过滤 ``volume > 0``；标记价、溢价指数、指数价格没有成交量，用 ``last_valid_open_time`` 截断每个标的的尾部，"
              "或至少排除「与上一行完全相同」的行。主仓库现有 ``data/panel`` 来自同一批归档，同样含这些占位行。", ""]
    if klines:
        lines += _table(["数据集", "长冻结的标的数", "尾部至今仍是冻结占位行的标的数", "尾部冻结占位行数", "占全部行的比例"],
                        [[f"**{name}**", _int(q["n_symbols_frozen_24h"]), _int(q["n_symbols_placeholder_tail"]), _int(q["n_placeholder_tail_rows"]),
                          _pct(q["n_placeholder_tail_rows"] / q["n_rows"], 2)] for name, q in klines.items()])
    align = quality.get("alignment")
    if align and align.get("by_series"):
        lines += ["", "## 4. 四个永续价格序列的时间对齐", "",
                  f"核心窗 {align['window'][0]} ~ {align['window'][1]}，永续成交价与其余三个序列按 ``(symbol, open_time)`` 对齐（冻结占位行与 REST 回补行也算有行）：", ""]
        lines += _table(["序列", "两边都有行的小时", "只有成交价有行", "只有该序列有行"],
                        [[row["series"], _int(row["n_both"]), _int(row["n_only_klines"]), _int(row["n_only_series"])] for row in align["by_series"]])
        lines += ["", "只有一方有行的主要来源：已下架合约的占位行在各序列里停止的时间不同、停牌期间成交价没有行而标记价 / 指数价仍有行、"
                  "归档空洞。逐标的数字见 ``_manifest/quality/series_alignment.parquet``。**不要假设四个序列在同一小时上天然对齐，连接前请各自取齐。**"]
    if backfill:
        lines += ["", "## 5. 归档空洞的 REST 回补", "",
                  "Binance 的静态归档有整段空洞（REST 同一时段有数据）。按质检缺口逐段向 REST 取回，只收严格落在缺口内的行，单独落盘并标注 "
                  f"``source = '{BACKFILL_SOURCE}'``，不覆盖归档。每段请求两端各多取一根归档里已有的相邻 K 线，用来核对两个来源在同一根上是否一致。", ""]
        lines += _table(["数据集", "缺口段", "缺口小时", "回补小时", "回补后仍缺", "补齐的段", "部分补到的段", "REST 也无数据的段", "已下架取不到的段", "失败", "两端一致性（一致 / 比对）"],
                        [[f"**{name}**", _int(b["n_gaps"]), _int(b["n_missing_hours"]), _int(b["n_rows_backfilled"]), _int(b["remaining_hours"]),
                          _int(b["n_gaps_filled"]), _int(b["n_gaps_partial"]), _int(b["n_gaps_empty"]), _int(b["n_unavailable"]), _int(b["n_failures"]),
                          f"{_int(b['boundary'].get('n_equal'))} / {_int(b['boundary'].get('n_compared'))}"] for name, b in backfill.items()])
        lines += ["", "「REST 也无数据」是交易所确实没有这根 K 线（停牌、故障、合约尚未上线）；「回补后仍缺」= 缺口小时 − 回补小时，只统计、不补行。", "",
                  "回补行的行级核对（与归档分区同一套口径）。与归档分区同一 ``(标的, open_time)`` 的回补行一律丢弃——回补文件是读取时直接并进来的，"
                  "重叠会让读取结果出重复行；回补行内部出现重复键则直接报错：", ""]
        lines += _table(
            ["数据集", "回补行", "非整点", "close_time 不在整点边界", "OHLC 不合法", "与归档重叠而丢弃"],
            [[f"**{name}**", *(_int((b.get("rows") or {}).get(key)) for key in ("n_rows", "n_off_hour", "n_close_time_off_hour", "n_ohlc_invalid")),
              _int(b.get("n_discarded_in_archive"))] for name, b in backfill.items()],
        )
        spot = backfill.get("spot_klines_1h")
        if spot and spot["n_rows_backfilled"] == 0 and spot["n_gaps"] == spot["n_gaps_empty"]:
            lines += ["", "现货的缺口 REST 也取不到：没有成交的小时现货不发布 K 线（冷门交易对的单小时缺口），停牌 / 下架期间与全市场故障期间同样没有——"
                      "这些是交易所侧真实的缺线，不是归档丢失，所以现货的回补为 0。"]
    if funding:
        lines += ["", "## 6. 资金费率", ""]
        lines += _pairs([
            ("合约数 / 结算条数", f"{funding['n_symbols']} / {_int(funding['n_events'])}"),
            ("来源：归档 / 仅 REST", f"{_int(funding['n_from_archive'])} / {_int(funding['n_rest_only'])}（仅 REST 的主要是当月尾部）"),
            ("与 REST 交叉核对", f"重叠 {_int(funding['n_rest_compared'])} 条，对得上 {_int(funding['n_rest_matched'])} 条，对不上 {_int(funding['n_rest_mismatched'])} 条"),
            ("结算时刻标记价", f"{_int(funding['n_mark_price'])} 条（{_dt(funding['mark_price_first'])} ~ {_dt(funding['mark_price_last'])}；"
             f"自首条标记价起的覆盖比例 {_pct(funding['mark_price_coverage_since_first'])}）"),
            ("结算周期（按合约最近一段确认周期）", "、".join(f"{key} 小时: {_int(n)} 个" for key, n in funding["symbols_by_latest_interval_h"].items() if key != "-1")
             + f"；未确认: {_int(funding['symbols_by_latest_interval_h'].get('-1', 0))} 个"),
            ("确认周期段 / 周期变化", f"{_int(funding['n_interval_segments'])} 段 / {_int(funding['n_interval_changes'])} 次"
             "（漏结算、离整点抖动会把同一周期的段打断后另起一段，所以段数多于「合约数 + 变化次数」）"),
            ("按周期变化次数分合约", "、".join(f"{key} 次: {_int(n)} 个" for key, n in funding["symbols_by_n_changes"].items())),
            ("费率最小 / 最大 / 均值", f"{funding['rate_min']:.6f} / {funding['rate_max']:.6f} / {funding['rate_mean']:.6f}；为零 {_pct(funding['rate_share_zero'])}、为负 {_pct(funding['rate_share_negative'])}"),
            ("按当前上限衡量会超限的历史结算", f"{_int(funding['n_above_current_cap'])} 条（只比较了 fundingInfo 里有特殊上限的 {_int(funding['n_symbols_with_cap_info'])} 个合约；历史上限无免费来源）"),
        ])
        lines += ["", "周期变化的方向（上次确认周期 → 新确认周期）：", ""]
        lines += _table(["变化", "次数"], [[key, _int(n)] for key, n in funding["change_transitions"].items()])
        lines += ["", "周期变化次数最多的合约：", ""]
        lines += _table(["合约", "周期变化次数"], _sym_rows(funding.get("n_changes_by_symbol_top", []), "n_changes"))
        lines += ["", "逐年平均费率：", ""]
        lines += _table(["年份", "结算条数", "平均费率"], [[year, _int(item["n"]), f"{item['mean']:.6f}"] for year, item in funding["rate_by_year"].items()])
        lines += ["", "异常标注（只标注，不修改；判定规则见 ``src/data_ext/funding.py``）：", ""]
        lines += _table(["异常类型", "条数", "含义"], [[kind, _int(n), ANOMALY_MEANING.get(kind, "")] for kind, n in funding["anomalies_by_type"].items()])
        lines += ["", f"共 {funding['n_symbols_with_anomalies']} 个合约至少有一条异常；逐条明细在 ``um_funding_rate/funding_anomalies.parquet``，"
                  "事件表的 ``anomalies`` 列也带同样的标注。", "",
                  "**不可得**：历史上的费率上下限（cap / floor）变更记录没有免费来源，``fundingInfo`` 只是当前规则快照；"
                  + (f"REST 的 ``markPrice`` 自 {_dt(funding['mark_price_first'])} 起才有值，更早为空。" if funding.get("mark_price_first")
                     else "这份结算表里 REST 的 ``markPrice`` 全部为空。")]
    if metrics:
        lines += ["", "## 7. metrics 5 分钟", ""]
        hourly = metrics["hourly"]
        mx = metrics.get("panel_crosscheck")
        lines += _pairs([
            ("标的数 / 行数", f"{metrics['n_symbols']} / {_int(metrics['n_rows'])}（清洗后 {_int(metrics['n_rows_built'])} 行，分区 {metrics['n_partitions']} 个，其中含确定缺失文件的 {_int(metrics['n_incomplete_partitions'])} 个）"),
            ("时间范围", f"{_dt(metrics['first_create_time'])} ~ {_dt(metrics['last_create_time'])}"),
            ("缺口（去重后的 5 分钟槽位）", f"{_int(metrics['n_missing'])}（{_pct(metrics['missing_ratio'], 4)}），涉及 {_int(metrics['n_symbols_with_missing'])} 个标的"),
            ("重复行（同一个文件里同一 ``create_time`` 出现两次）/ 非整点行 / 标签日期与所属文件不同的行", f"{_int(metrics['n_duplicate_rows'])} / {_int(metrics['n_off_grid'])} / {_int(metrics['n_label_other_day'])}"),
            ("1H 聚合面板", f"{_int(hourly['n_rows'])} 行、{hourly['n_symbols']} 个标的（由读取入口 ``metrics_hourly`` 按月聚合得到）"),
            ("1H 持仓量长冻结", f"{hourly['n_symbols_oi_frozen_24h']} 个标的、{_int(hourly['n_oi_frozen_hours'])} 小时"),
            ("1H 持仓量环比跳变超过 50%", f"{_int(hourly['n_oi_jumps'])} 次、{hourly['n_symbols_oi_jumps']} 个标的"),
            ("与现有 ``data/metrics_panel`` 的交叉核对（只读）", _metrics_cross_numbers(mx) if mx else "未运行（主仓库里没有 ``data/metrics_panel``）"),
        ])
        if mx and not mx["exact_match"]:
            lines += _render_metrics_cross_details(mx)
        lines += ["", "逐列（原始 5 分钟行；空字符串记缺失，不记 0）：", ""]
        lines += _table(["指标", "缺失行", "缺失比例", "非有限值", "非正值", "最小值", "中位数", "最大值"],
                        [[row["metric"], _int(row["n_null"]), _pct(row["n_null"] / row["n_rows"], 2), _int(row["n_nonfinite"]), _int(row["n_nonpositive"]),
                          f"{row['value_min']:.6g}", f"{row['value_median']:.6g}", f"{row['value_max']:.6g}"] for row in metrics["columns"]])
        lines += ["", "缺口最大的标的：", ""]
        lines += _table(["标的", "缺口槽位", "重复行", "缺口比例"], _sym_rows(metrics["missing_top"], "n_missing", "n_duplicate_rows", "missing_ratio"))
        lines += ["", "1H 持仓量冻结最长的标的：", ""]
        lines += _table(["标的", "最长冻结（小时）", "长冻结段数", "有行小时数"], _sym_rows(hourly["frozen_top"], "longest_oi_frozen_hours", "n_oi_frozen_runs", "n_hours"))
    else:
        lines += ["", "## 7. metrics 5 分钟", "", "未运行（``report.py --no-metrics`` 或 ``metrics_5m`` 还没有构建出分区）。", ""]
    lines += ["", "## 8. 现有 ``data/metrics_panel`` 对原始归档的审计（任务 1）", ""]
    lines += _render_audit(audit, (metrics or {}).get("panel_crosscheck"))
    lines += ["", "## 9. 与主仓库现有 ``data/panel`` 的交叉核对（只读）", ""]
    lines += _render_crosscheck(cross)
    lines += ["", "## 10. 免费渠道不可获得", ""]
    lines += _unavailable_table(funding)
    lines += [""]
    return lines


def _render_metrics_cross_details(mx: dict[str, Any]) -> list[str]:
    """metrics 面板交叉核对不一致时才展开：逐列的不一致行与差异幅度、仅一方有的键、按月份的分布、差异的来源对照。"""
    sides: dict[str, dict[str, int]] = {}
    for row in mx["only_main_top"]:
        sides.setdefault(row["symbol"], {})["n_only_main"] = row["len"]
    for row in mx["only_ext_top"]:
        sides.setdefault(row["symbol"], {})["n_only_ext"] = row["len"]
    lines = [
        "", "与现有 ``data/metrics_panel`` 不一致的地方（两边都有的键逐列比；范围外 data_ext 多出的行不计）：", "",
        *_table(["列", "不一致行", "其中一侧为空", "最大绝对差", "相对差中位数"],
                [[name, _int(n), _int(mx["null_vs_value"].get(name)), f"{mx['max_abs_diff'].get(name, float('nan')):.6g}",
                  _pct(mx["rel_diff_median"].get(name), 3)] for name, n in mx["mismatches"].items() if n] or [["无", "0", "0", "", ""]]),
        "", "仅一方有的键（按合约）：", "",
        *_table(["合约", "仅现有面板有的行", "仅 data_ext 有的行"],
                _sym_rows([{"symbol": symbol, "n_only_main": 0, "n_only_ext": 0, **counts} for symbol, counts in sides.items()], "n_only_main",
                           "n_only_ext")),
    ]
    if mx.get("mismatch_by_month"):
        lines += ["", "不一致的键按月份：", "", *_table(["月份", "不一致行"], [[month, _int(n)] for month, n in mx["mismatch_by_month"].items()])]
    if mx.get("only_ext_ranges"):
        lines += ["", "仅 data_ext 有的键集中在：", "",
                  *_table(["合约", "行", "最早", "最晚"], [[r["symbol"], _int(r["len"]), _dt(r["first"]), _dt(r["last"])] for r in mx["only_ext_ranges"]])]
    if mx.get("provenance"):
        lines += _render_metrics_provenance(mx["provenance"], mx)
    return lines


def _missing_breakdown(prov: dict[str, Any]) -> str:
    """主仓库缺的日度归档是什么（单独一条）：下架之后的占位快照，还是真有数据的日度归档。只陈述事实。"""
    n_placeholder, n_data = prov.get("n_main_missing_placeholder") or 0, prov.get("n_main_missing_with_data") or 0
    if not prov.get("n_main_missing_classified"):
        return ""
    where = ""
    if prov.get("n_placeholder_after_last_bar") is not None:
        n_after = prov["n_placeholder_after_last_bar"]
        where = "全部在合约最后一根有效 K 线之后，" if n_after == n_placeholder else f"其中 {_int(n_after)} 个在合约最后一根有效 K 线之后，"
    zero = "持仓量为 0 的" if prov.get("n_placeholder_oi_zero") == n_placeholder else "多数持仓量为 0 的"
    real = "、".join(f"{row['symbol']} {_int(row['len'])} 个（{row['first']} ~ {row['last']}）" for row in prov.get("main_missing_with_data_top") or [])
    return (
        f"* 打开 data_ext 那份来看主仓库缺的 {_int(n_placeholder + n_data)} 个日度归档：**{_int(n_placeholder)} 个是下架之后的占位快照**"
        f"（{where}每天只有 1 ~ {PLACEHOLDER_MAX_ROWS} 行、{zero}日度文件）"
        + (f"；一天里不止 {PLACEHOLDER_MAX_ROWS} 行、真有数据的是 {_int(n_data)} 个（{real}）。" if n_data else "。")
    )


def _render_metrics_provenance(prov: dict[str, Any], mx: dict[str, Any]) -> list[str]:
    """差异从哪来：主仓库现有面板的输入（data/metrics_raw）相对归档桶清单的来源对照。只陈述事实，不判断哪一版正确。"""
    top = "、".join(f"{row['symbol']} {_int(row['len'])}" for row in prov["main_missing_top"][:5])
    lines = ["", "**差异从哪来**（主仓库现有面板的输入 ``data/metrics_raw`` 对归档桶清单的来源对照，只读）：", ""]
    lines.append(
        f"* 主仓库那份共 {_int(prov['n_main_files'])} 个日度归档（{_int(prov['n_symbols_main'])} 个合约），下载于 {_dt(prov['main_downloaded'][0])} ~ "
        f"{_dt(prov['main_downloaded'][1])}（本地修改时间）；归档桶在同一时间范围给这些合约列出 {_int(prov['n_listed'])} 个，两边都有的 "
        f"{_int(prov['n_both'])} 个，**主仓库缺 {_int(prov['n_main_missing'])} 个**" + (f"（按合约数：{top}）" if top else "") + "。"
        + (f"其余合约在同一时间范围里还有 {_int(prov['n_listed_outside_scope'])} 个归档，主仓库从没下载过、也不在现有面板的范围内，不计。"
           if prov.get("n_listed_outside_scope") else "")
    )
    lines.append(_missing_breakdown(prov))
    n_rewritten = prov["n_rewritten_after_main"]
    if n_rewritten:
        days, stamps, kind = prov["rewritten_days"], prov["rewritten_last_modified"], prov["rewrite_kind"]
        lines += [
            f"* 两边都有的里面，**{_int(n_rewritten)} 个在归档桶里的最后修改时间晚于主仓库那份的下载时间——Binance 在主仓库下载之后重写了这些历史归档**"
            f"（数据日 {days[0]} ~ {days[1]}；最后修改 {_dt(stamps[0])} ~ {_dt(stamps[1])}）。data_ext 落盘的是重写后的当前版本"
            "（下载时逐个与桶里的 ETag、.CHECKSUM 核对过）。",
            "* 打开其中 " + _int(prov["n_classified"]) + " 个文件逐行比对：" + _rewrite_kinds(kind),
        ]
    else:
        lines.append("* 两边都有的归档里，没有发现主仓库下载之后被重写的。")
    same, extra = mx.get("mismatch_source") or {}, mx.get("only_ext_source") or {}

    def explained(counts: dict[str, int]) -> int:
        return sum(n for key, n in counts.items() if key != "unattributed")

    lines.append(
        f"* 按原始文件归因（所在小时当天的日度归档，0 点另看前一天）：不一致的 {_int(mx['n_mismatch_rows'])} 行里 {_int(explained(same))} 行、"
        f"仅 data_ext 有的 {_int(mx['n_only_ext'])} 行里 {_int(explained(extra))} 行落在「被重写」或「主仓库缺」的文件上；"
        f"对不上的分别 {_int(same.get('unattributed', 0))} / {_int(extra.get('unattributed', 0))} 行"
        + (f"（不一致的行里：{_attribution(same)}；仅 data_ext 有的行里：{_attribution(extra)}）。" if same or extra else "。")
    )
    return lines


SOURCE_LABEL = {"rewritten": "所在归档被重写", "missing": "所在归档主仓库缺", "rewritten+missing": "所在归档既有被重写又有缺失", "unattributed": "对不上"}


def _attribution(counts: dict[str, int]) -> str:
    return "、".join(f"{SOURCE_LABEL.get(key, key)} {_int(n)}" for key, n in counts.items() if n)


def _rewrite_kinds(kind: dict[str, int]) -> str:
    """被重写的文件逐个比对后的分类一句话。"""
    parts = []
    if kind.get("label set differs"):
        parts.append(f"{_int(kind['label set differs'])} 个标签集合不同")
    parts += [
        f"{_int(kind.get('row order only', 0))} 个只是行序不同（取值与标签的对应关系不变）",
        f"{_int(kind.get('values shifted one step later', 0))} 个取值整体错后一格（新文件里标签 T 的那一行 = 旧文件里 T−5 分钟的那一行）",
    ]
    if kind.get("other"):
        parts.append(f"另有 {_int(kind['other'])} 个其他")
    if kind.get("unreadable"):
        parts.append(f"{_int(kind['unreadable'])} 个打不开")
    return "；".join(parts) + "。"


def _render_metrics_verdict(mx: dict[str, Any]) -> list[str]:
    """交叉核对的结论：一致时说明可以替代现有面板；不一致时说清来源、影响范围与该怎么用。"""
    if mx["exact_match"]:
        return ["所以研究脚本可以直接调用只读入口 ``reader.metrics_hourly()``，得到与现有面板同口径、覆盖全市场（含已下架合约）、时间范围更长的 "
                f"1H 面板（现有面板只覆盖 {mx['n_main_symbols']} 个合约）。"]
    prov = mx.get("provenance") or {}
    same, extra = mx.get("mismatch_source") or {}, mx.get("only_ext_source") or {}
    unexplained = same.get("unattributed", 0) + extra.get("unattributed", 0)
    lines = ["**data_ext 的 1H 聚合与现有面板不一致：弄清楚下面的原因之前，不要整段拿它替代现有面板。**"]
    n_rewritten, n_missing = prov.get("n_rewritten_after_main", 0), prov.get("n_main_missing", 0)
    if not (n_rewritten or n_missing):
        return lines + ["差异不能由「归档被重写」或「主仓库缺文件」解释（主仓库的原始归档目录不存在，或两边文件一致），需要另行核查。"]
    days = prov.get("rewritten_days") or ["n/a", "n/a"]
    lines.append(
        "差异的来源在**数据源**，不在聚合规则（这里是审计用的同一个聚合函数）："
        + (f"主仓库下载原始归档之后，Binance 重写了 {_int(n_rewritten)} 个日度归档（数据日 {days[0]} ~ {days[1]}），data_ext 落盘的是重写后的版本；"
           if n_rewritten else "")
        + (f"另有 {_int(n_missing)} 个日度归档主仓库当初没有下载到（其中真有数据的是 {_int(prov.get('n_main_missing_with_data') or 0)} 个"
           + ("，其余是下架之后的占位快照" if prov.get("n_main_missing_placeholder") else "") + "）。" if n_missing else "")
        + ("按原始文件归因，没有对不上的行。" if not unexplained else f"按原始文件归因后仍有 {_int(unexplained)} 行对不上，需要另行核查。")
    )
    advice = ["(1) 需要与已入库结果逐字节可比的研究，继续用现有面板；"]
    if n_rewritten:
        detail = ""
        if mx["rel_diff_median"].get("oi_contracts") is not None:
            detail = f"；持仓量相对差中位数 {_pct(mx['rel_diff_median']['oi_contracts'], 3)}"
        if mx["rel_diff_median"].get("taker_ls_vol_ratio") is not None:
            detail += f"、主动买卖比 {_pct(mx['rel_diff_median']['taker_ls_vol_ratio'], 2)}"
        n_rewritten_rows = same.get("rewritten", 0) + same.get("rewritten+missing", 0)  # 只有这些行是「取到哪一个快照」造成的
        advice.append(
            f"(2) 新研究用 ``reader.metrics_hourly()`` 时，{days[0]} ~ {days[1]} 这一段有一部分小时的 1H 取值与现有面板不同——相差的是「小时内最后一个有效样本」"
            f"取到哪一个 5 分钟快照（{_int(n_rewritten_rows)} 行，占 {_pct(n_rewritten_rows / max(mx['n_both'], 1), 2)}{detail}）；"
        )
    if mx["n_only_ext"] and not extra.get("unattributed"):
        gaps = "、".join(f"{row['symbol']} {row['first'][:10]} ~ {row['last'][:10]}" for row in mx["only_ext_ranges"][:3])
        advice.append(f"(3) 现有面板缺的 {_int(mx['n_only_ext'])} 个小时（{gaps}）可以直接从读取入口取"
                      + (f"；另有 {_int(same['missing'])} 行不一致出在缺文件旁边的小时" if same.get("missing") else "") + "；")
    lines.append(
        "交易所不保留归档的原始发布记录，**重写前后哪一版为准没有免费渠道可以判定**，请研发团队确认口径："
        + "".join(advice).rstrip("；") + "。"
    )
    return lines


def _render_audit(audit: dict[str, Any], mx: dict[str, Any] | None = None) -> list[str]:
    if not audit:
        return ["未运行（``scripts/data_ext/audit.py``）。"]
    lines = [
        f"用主仓库自己的原始归档（``data/metrics_raw``，即现有面板的输入）按锁定的聚合规则重算 1H 面板，与现有 ``data/metrics_panel`` 逐键逐列比对"
        f"（{audit['n_symbols_audited']} 个合约，现有面板 {_int(audit['n_panel_rows'])} 行，重算 {_int(audit['n_rebuilt_rows'])} 行，"
        f"原始 {_int(audit['n_raw_rows'])} 行 / {_int(audit['n_files'])} 个文件）：", "",
    ]
    lines += _pairs([
        ("逐键逐列完全一致", "**是**" if audit.get("exact_match") else "**否**"),
        ("仅现有面板有 / 仅重算有的键", f"{_int(audit['n_only_panel'])} / {_int(audit['n_only_rebuilt'])}"),
        ("逐列不一致行数", "、".join(f"{name} {_int(n)}" for name, n in audit["mismatches"].items())),
    ])
    lines += [
        "",
        ("结论：现有面板的每一行都能由原始归档按锁定规则逐键逐列复现，没有加工错误。" if audit.get("exact_match")
         else "**结论：重算结果与现有面板不一致，需要研发团队核查后再使用。**"),
    ]
    if mx:
        lines += [
            "",
            "换用 data_ext **独立下载、独立解析**的全市场 5 分钟归档、经读取入口 ``metrics_hourly`` 聚合，再与现有面板按 ``(symbol, timestamp)`` 逐列比对："
            + _metrics_cross_numbers(mx) + "。",
            *_render_metrics_verdict(mx),
        ]
    lines += [
        "", "1H 聚合本身有信息损失（只有原始 5 分钟粒度才保留）：", "",
    ]
    lines += _pairs([
        ("持仓量小时内的相对波动", f"均值 {_pct(audit['oi_move_mean'])}、中位数 {_pct(audit['oi_move_p50'])}、P95 {_pct(audit['oi_move_p95'])}"
         f"（均值被少数剧烈小时拉高，请以中位数 / P95 为准）；超过 1% 的小时占 {_pct(audit['oi_move_gt1pct_share'])}"),
        ("主动买卖比的方差有多少在小时之内", f"{_pct(audit['taker_within_variance_share'], 2)}（1H 聚合取均值，小时内的变化被抹平）"),
        ("原始行里的缺失", "、".join(f"{name} {_int(n)}" for name, n in audit["null_rows"].items()) + "（空字符串，聚合时按「无值」处理，不记 0）"),
    ])
    lines += [
        "", "**时间语义**：", "",
        f"* ``create_time`` 标签：含次日 ``00:00:00`` 标签的文件 {_int(audit['files_next_day_label'])} 个、缺当日 ``00:00:00`` 的 {_int(audit['files_without_own_midnight'])} 个"
        f"（共 {_int(audit['n_files'])} 个文件）——两种口径并存：多数文件是 ``00:00 ~ 23:55``（标签记区间开始），少数合约的文件是 ``00:05 ~ 次日 00:00``"
        f"（标签记区间结束）；不在 5 分钟整点上的行 {_int(audit['rows_off_grid'])} 条。Binance 在 2026-06-25 前后还整体改过一次，所以不能把它当成精确的可用时刻。",
        f"* 落在 ``[H:00, H:55]`` 防泄露窗口之外的样本 {_int(audit['n_outside_window'])} 条、去重去掉 {_int(audit['n_duplicates_removed'])} 条：聚合规则只取"
        " ``(H+1):00`` 之前的样本，无论标签记的是开始还是结束，小时 H 的全部指标都在 ``H+1:00`` 之前已发生。",
        "* 滞后对齐（主流币 1H 收益对 1H 持仓量变动的相关系数，lag 0 明显高于相邻滞后，说明现有面板的小时标签与 K 线对齐）：", "",
    ]
    lines += _table(["合约", "lag -1", "lag 0", "lag +1"],
                    [[symbol, f"{values['-1']:.3f}", f"**{values['0']:.3f}**", f"{values['1']:.3f}"] for symbol, values in audit["lag_correlations"].items()])
    return lines


def _render_crosscheck(cross: dict[str, Any] | None) -> list[str]:
    if not cross:
        return ["未运行。"]
    klines = "、".join(f"{name} {_int(cross[f'mm_{name}'])}" for name in ("open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"))
    funding = cross["funding"]
    best = "settled_in_same_hour" if funding["settled_in_same_hour"]["n_main_rate_differs"] <= funding["settled_in_previous_hour"]["n_main_rate_differs"] else "settled_in_previous_hour"
    settled = "同一小时" if best == "settled_in_same_hour" else "上一小时"
    rate = funding[best]
    verdict = "完全一致" if cross["n_mismatch_rows"] == 0 and cross["mark"]["n_mismatch"] == 0 else "存在不一致，需要研发团队核查"
    missed, rest_only = _int(rate.get("n_ext_extra_nonzero_rate")), _int(rate["n_ext_extra_rest_only"])
    backfill = int(cross.get("n_only_ext_backfill") or 0)
    if rate["n_main_missing_in_ext"] == 0 and rate["n_main_rate_differs"] == 0:
        funding_verdict = (
            "现有面板 ``funding_rate`` 列的非零值都能被 data_ext 逐行复现；但该列只来自月度归档，**归档缺条的结算在现有面板里是 0**"
            f"——有 {missed} 个小时 data_ext 记录了非零结算而现有面板是 0（其中 {rest_only} 个的结算记录只来自 REST）；"
            "其余「现有面板记 0、data_ext 有结算」的小时是费率本身为 0 的结算，两边一致。data_ext 用 REST 补上了这些结算（``source = 'rest'``）。"
        )
    else:
        funding_verdict = f"现有面板 ``funding_rate`` 列有 {_int(rate['n_main_missing_in_ext'])} 行在 data_ext 找不到同小时结算、" \
                          f"{_int(rate['n_main_rate_differs'])} 行数值不一致，需要研发团队核查。"
    only_ext = f"{_int(cross['n_only_ext'])} / {_int(cross['n_only_ext_symbols'])}"
    if backfill:
        only_ext += f"（其中 {_int(backfill)} 个是 REST 回补的小时：月度归档有空洞，现有面板同一小时缺行）"
    return [
        f"窗口 {cross['window'][0][:10]} ~ {cross['window'][1][:10]}（右端不含）：现有面板 {_int(cross['n_main_rows'])} 行、{cross['n_main_symbols']} 个标的，"
        f"data_ext 同窗 {_int(cross['n_ext_rows'])} 行（含 REST 回补 {backfill:,} 行）、{cross['n_ext_symbols']} 个标的，按 ``(symbol, timestamp)`` 全外连接。", "",
    ] + _pairs([
        ("两边都有的键", _int(cross["n_both"])),
        ("仅现有面板有的键 / 涉及标的数", f"{_int(cross['n_only_main'])} / {_int(cross['n_only_main_symbols'])}"),
        ("仅 data_ext 有的键 / 涉及标的数", only_ext),
        ("OHLCV 与成交笔数、主动买卖量逐列不一致的行", klines),
        ("标记收盘价（``mark_close``）", f"现有面板有值 {_int(cross['mark']['n_main_with_mark'])} 行，data_ext 同键有值 {_int(cross['mark']['n_key_in_ext'])} 行，"
         f"不一致 {_int(cross['mark']['n_mismatch'])} 行，仅现有面板有 {_int(cross['mark']['n_only_main'])} 行"),
        ("资金费率：现有面板里非零的行", f"{_int(rate['n_main_nonzero'])} 行；按「结算时刻落在{settled}」挂法：data_ext 同小时缺结算 "
         f"{_int(rate['n_main_missing_in_ext'])} 行、数值不一致 {_int(rate['n_main_rate_differs'])} 行"),
        ("资金费率：现有面板记 0、data_ext 有结算的小时", f"{_int(rate['n_ext_extra'])} 个（其中费率非零 {missed} 个——现有面板漏记的结算；"
         f"{rest_only} 个的结算记录只来自 REST、月度归档里没有）"),
    ]) + [
        "", f"结论：K 线与标记收盘价{verdict}。现有面板的 ``funding_rate`` 列挂在**结算时刻所在的那根 K 线**上。", funding_verdict, "",
        "仅一方有的键来自两边标的范围与下载窗口的差异，以及 data_ext 并入的 REST 回补行；标的名单见 ``data_quality.json`` 的 "
        "``panel_crosscheck.only_*_symbols``。", "",
    ]


USAGE_BLOCKS: tuple[tuple[str, str], ...] = (
    ("只读入口与标的注册表", r'''from src.data_ext.reader import DataExtReader

reader = DataExtReader("data_ext")      # 只读；默认最多 4 线程、8 GB 内存上限
print(reader.available)                 # 磁盘上有分区的数据集
registry = reader.registry()            # 标的注册表：永续 + 现货
'''),
    ("1H K 线：取窗、严格因果", r'''from datetime import datetime, timezone

import polars as pl

bars = reader.klines("um_klines_1h", start="2024-01-01", end="2024-01-31", symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"])
print(bars.columns)                     # open_time / close_time / available_time / OHLCV / … / source

# 严格因果：只要在该时刻已经收盘的 K 线（available_time <= as_of）
cutoff = datetime(2024, 1, 1, 8, tzinfo=timezone.utc)
known = reader.klines("um_klines_1h", start="2024-01-01", as_of=cutoff, symbols=["BTC/USDT:USDT"])
assert known.filter(pl.col("available_time") > cutoff).height == 0
'''),
    ("冻结占位行与回补行", r'''traded = bars.filter(pl.col("volume") > 0)     # 去掉已下架合约的冻结占位行（成交量 0、价格不变）

archive_only = reader.klines("um_premium_index_1h", start="2026-06-01", end="2026-06-30", include_backfill=False)
with_backfill = reader.klines("um_premium_index_1h", start="2026-06-01", end="2026-06-30")
print(with_backfill["source"].value_counts())   # monthly / rest / rest_backfill
'''),
    ("资金费率", r'''events = reader.funding(start="2024-01-01", end="2024-12-31", symbols=["BTC/USDT:USDT"])
print(events.columns)   # calc_time, funding_rate, interval_inferred_h, interval_segment_h, anomalies, mark_price_rest, …
changes = reader.funding_table("funding_changes")      # 周期变化：symbol, prev_interval_h, interval_h, effective_from
anomalies = reader.funding_table("funding_anomalies")  # 逐条异常：symbol, calc_time, type, detail
'''),
    ("metrics", r'''hourly = reader.metrics_hourly(start="2024-01-01", end="2024-01-31", symbols=["BTC/USDT:USDT", "ETH/USDT:USDT"])
print(hourly.columns)   # timestamp, symbol, oi_contracts, oi_value_usd, top_ls_acc_ratio, …, n_samples_5m

raw = reader.metrics_5m(start="2024-01-01", end="2024-01-01", symbols=["BTC/USDT:USDT"])   # 原始 5 分钟行，未去重
'''),
    ("生命周期与质检表", r'''quality = "data_ext/binance/_manifest/quality"
lifecycle = pl.read_parquet(f"{quality}/symbol_lifecycle.parquet")        # 上市 / 下架 / 最后有效时间
gaps = pl.read_parquet(f"{quality}/um_premium_index_1h_gaps.parquet")     # 逐标的缺口明细
status = registry.select("symbol", "exchange_status", "spot_symbol", "spot_multiplier")
'''),
)


def _usage_metrics_cross(mx: dict[str, Any] | None, rewrites: dict[str, Any]) -> list[str]:
    """用法文档里关于 metrics 的两句：与现有面板核对的结果与该怎么用；归档会被事后重写。"""
    lines: list[str] = []
    if mx:
        prov = mx.get("provenance") or {}
        rewritten = mx["exact_match"] is False and bool(prov.get("n_rewritten_after_main"))
        days = prov.get("rewritten_days") or ["", ""]
        lines.append(
            "* 真实数据核对：data_ext 自己下载的归档经它聚合后，对现有 ``data/metrics_panel`` 逐键逐列核对——" + _metrics_cross_numbers(mx)
            + "（质量报告第 7、8 节）。"
            + ("需要与已入库结果逐字节可比的研究继续用现有面板；其余研究可以直接用读取入口，但 "
               f"{days[0]} ~ {days[1]} 这一段有一部分小时的 1H 取值与现有面板不同（差一个 5 分钟快照）。" if rewritten else "")
        )
    if rewrites.get("n_late_modified"):
        lines.append(
            f"* **Binance 会事后重写历史归档**：metrics 的日度归档里有 {_int(rewrites['n_late_modified'])} 个（{_pct(rewrites['n_late_modified'] / rewrites['n_listed'], 1)}）"
            f"在数据日 2 天之后还被修改过（{_dt(rewrites['late_modified_min'])} ~ {_dt(rewrites['late_modified_max'])}），主仓库现有面板的一部分就是这样对不上的。"
            "data_ext 落盘的是下载当时的版本；``ingest.py`` 每次都会报出「本地下载之后又被重写」的归档数，默认不重下，``--refresh-updated`` "
            "才换成桶里的新版本——那会改变历史取值，先经研发团队确认。"
        )
    return lines


def render_usage(coverage: dict[str, Any], quality: dict[str, Any]) -> list[str]:
    c = coverage
    datasets = c["datasets"]
    klines = quality.get("klines") or {}
    funding = quality.get("funding") or {}
    cross = quality.get("panel_crosscheck") or {}
    mx = (quality.get("metrics") or {}).get("panel_crosscheck")
    done = [name for name, d in datasets.items() if d["status"] == STATUS_COMPLETE]
    downloading = [name for name, d in datasets.items() if d["status"] == STATUS_DOWNLOADING]
    # 「最后一个完整自然月」取归档清单的最后月份（下载窗口用 --through-yesterday 延长到昨天时，窗口终点并不是月末）
    last_month = ((datasets.get("um_klines_1h") or {}).get("bucket") or {}).get("last_period")
    if not last_month:  # 清单里没有月度归档的月份（只列举过 metrics）：窗口末日不是月末时，它所在的月不算完整月
        end = date.fromisoformat(c["window"]["end"])
        last_month = end.strftime("%Y-%m") if end.day == monthrange(end.year, end.month)[1] else (end.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    year, month = int(last_month[:4]), int(last_month[5:7])
    month_end, next_start = f"{last_month}-{monthrange(year, month)[1]:02d}", date(year + (month == 12), month % 12 + 1, 1).isoformat()
    lines = [
        "# data_ext 数据使用说明（面向研究 Agent）", "",
        f"> 生成时间：{c['generated_at']}（UTC）。本文件里的每一段代码都按顺序在同一个进程里实际跑过（见 ``tests/test_data_ext_quality.py``）。", "",
        "## 0. 一分钟了解", "",
        f"* 落盘位置 ``data_ext/``（不入库）；下载窗口 {c['window']['start']} ~ {c['window']['end']}，窗口末尾里归档还没发布的当月数据来自 REST 快照。全部 UTC。",
        f"* 已完整下载并验证：{'、'.join(done) or '无'}" + (f"；仍在下载：{'、'.join(downloading)}。" if downloading else "。"),
        f"* 永续 {c['registry']['n_perps']} 个（含已下架）、现货 {c['registry']['n_spots']} 个；已下架合约全部保留，**没有幸存者偏差**。",
        "* 读取入口 ``src/data_ext/reader.py`` 只读、不改写任何文件；返回 Polars 长表。",
        "* **只能依赖共享底座**：按 AGENTS.md，策略分支（``src/cta`` / ``src/meta_ai`` / ``src/carry`` / ``src/oi_rev`` / ``src/indep_ai``）不得导入"
        " ``src/data_ext``。要用这批数据，请先由研发团队决定是否把它并入共享底座 ``src/data/``，或在研究脚本里直接调用读取入口。", "",
        "## 1. 代码示例", "",
        "下面 6 段代码按顺序执行（后面的段落用到前面定义的 ``reader`` / ``registry`` / ``bars`` / ``pl``）。", "",
    ]
    for title, code in USAGE_BLOCKS:
        lines += [f"### {title}", "", "```python", code.rstrip("\n"), "```", ""]
    lines += [
        "## 2. 时间语义与对齐注意事项（务必逐条对照）", "",
        "### 2.1 K 线", "",
        "* ``open_time`` 是开盘时间，``available_time = open_time + 1h`` 是这根 K 线收盘、数据真正可用的时刻。在 ``open_time`` 时刻的决策"
        "只能用 ``available_time <= open_time`` 的行；直接用 ``as_of=`` 最不容易出错。``close_time`` 是归档发布的收盘时间，原样保留：UM 的四个序列恒为"
        "开盘 + 1 小时 − 1 毫秒；**现货在停牌 / 故障前后的最后一根会提前收盘**（``close_time`` 是最后一笔成交的时刻，质量报告 2.2 列出了全部小时），"
        "这些小时的成交量与可用时间要单独看待。",
    ]
    if cross:
        same = cross["funding"]["settled_in_same_hour"]
        funding_note = (
            "现有面板的 ``funding_rate`` 列挂在**结算时刻所在的那根 K 线**上，它的非零值 data_ext 都能复现。"
            if same["n_main_missing_in_ext"] == 0 and same["n_main_rate_differs"] == 0
            else "现有面板 ``funding_rate`` 列与「结算时刻所在的那根 K 线」不完全对得上，见质量报告第 9 节。"
        )
        lines.append(
            f"* ``open_time`` 与主仓库现有 ``data/panel`` 的 ``timestamp`` 是同一个时刻：核心窗内两边共同 {_int(cross['n_both'])} 个键，OHLCV 逐列不一致 "
            f"{_int(cross['n_mismatch_rows'])} 行。{funding_note}但该列只来自月度归档，有 {_int(same.get('n_ext_extra_nonzero_rate'))} 个小时 data_ext 记录了非零结算"
            f"而它是 0（现有面板漏记，见质量报告第 9 节）。"
        )
    lines += [
        "* ``source`` 列：``monthly`` = 月度归档；``rest`` = 当月尾部（K 线）或 REST 独有的结算（资金费率）；``rest_backfill`` = 归档空洞的 REST 定点回补。"
        "三者取值口径一致（缺口两端、重叠结算都核对过），但**当月尾部会随快照更新**，月度归档发布后以归档为准重建。",
        "* **已下架合约的冻结占位行**：下架后归档仍按小时发布「价格不变、成交量为 0」的行，可持续数年。永续成交价里这样的行占 "
        + "、".join(f"{_pct(q['n_placeholder_tail_rows'] / q['n_rows'])}" for name, q in klines.items() if name == "um_klines_1h")
        + "。做筛选 / 估值前先过滤 ``volume > 0``；标记价、溢价指数、指数价格没有成交量，用 ``symbol_lifecycle`` 表的 ``*_last_valid`` 截断尾部。",
        "* 现货与永续的对应：注册表 ``spot_symbol`` / ``spot_multiplier``。``1000PEPE`` 永续的价格是现货 ``PEPE`` 的 **1000 倍**、数量是现货的 1/1000，不可直接比较；价格比一律按主线公式 ``perp_close / (multiplier × spot_close)``（``src/carry/universe.py``）计算，约等于 1 才说明配对正确（方向写反会得到 10^6）。",
        "* 溢价指数是有符号的（围绕 0 波动）；归档有整段空洞，空洞里的行来自 REST 回补，带 ``source`` 标注。",
        "* 同名符号可能被新资产复用（如现货 ``LUNA/USDT``、指数价格 ``LUNAUSDT``），或面值单位变更：质检表里 "
        "``suspect_unit_change_or_symbol_reuse`` 为真的标的，使用前必须逐个核对，做收益时要在 discontinuity 处截断。", "",
        "### 2.2 资金费率", "",
        "* ``calc_time`` 是毫秒级的实际结算时刻（带毫秒抖动，原样保留），结算费率到这一刻才确定；跨过结算时刻持有的仓位按 "
        "``费率 × 结算标记价 × 持仓`` 结算。``mark_price_rest`` 是 REST 给出的结算时刻标记价"
        + (f"（{_dt(funding['mark_price_first'])[:10]} 起才有，更早为空）" if funding.get("mark_price_first") else "") + "。",
    ]
    if funding:
        lines.append(
            f"* **不要假设 8 小时**：{funding['n_symbols']} 个合约里有 {funding['n_interval_changes']} 次结算周期变化，按合约最近一段确认周期分布为 "
            + "、".join(f"{key} 小时 {_int(n)} 个" for key, n in funding["symbols_by_latest_interval_h"].items() if key != "-1")
            + "。用 ``interval_segment_h``（所在确认段的周期）或 ``prev_gap_ms``，不要写死每天 3 次。"
        )
    lines += [
        "* ``funding_interval_hours_published`` 是归档文件公布的周期，可能在周期变更后滞后；``interval_inferred_h`` 才是相邻两次结算的实际差值。"
        "``anomalies`` 列带逐条标注（漏结算、离整点、公布值不符等），只标注不修改，请按需过滤。",
        "* 历史上的费率上下限（cap / floor）变更记录没有免费来源；``fundingInfo`` 快照只是当前规则。", "",
        "### 2.3 metrics", "",
        "* 请用 ``reader.metrics_hourly()``：严格照搬锁定的因果聚合（小时 H 只用 ``[H:00, H:55]`` 的样本，去重规则同现有面板），列名与现有 "
        "``data/metrics_panel`` 一致，并在 ``H+1:00`` 之前零泄露。取窗两端只会返回窗口完整的小时。",
        *_usage_metrics_cross(mx, (coverage.get("datasets") or {}).get("metrics_5m", {}).get("rewrites") or {}),
        "* 原始 5 分钟行 ``create_time`` 是归档标签，两种口径并存（多数文件 ``00:00 ~ 23:55`` 记区间开始，少数合约 ``00:05 ~ 次日 00:00`` 记区间结束），"
        "Binance 在 2026-06-25 前后还整体改过一次，**不能当成精确的可用时刻**。``metrics_5m()`` 不去重：同一个日度文件里同一个 "
        "``(symbol, create_time)`` 可能出现两次（2020 ~ 2021 年的文件里常见）。分区按标签所在月存放，按 ``year= / month=`` 目录直读也不会漏掉月初的行。",
        "* 1H 聚合有信息损失（主动买卖比的小时内方差约九成被抹平，持仓量小时内波动中位数见质量报告）；需要更细粒度时直接用 5 分钟行并自行去重。", "",
        "### 2.4 样本外纪律", "",
        f"* {month_end}（最后一个完整自然月）及之前的数据与主仓库现有面板重叠（K 线与资金费率自 {c['window']['core_start']} 起）；其中样本外窗口 "
        f"2023-12-01 ~ {month_end} 是 AGENTS.md 所说的「历史研究对照窗」，不是未见样本外的证据。",
        f"* {next_start} 起的数据（归档与 REST 快照）是真正的新增前向数据：按 AGENTS.md，假说的最终裁决要留给 2026-12 之后的前向数据，"
        "**不要拿它调参、选阈值或挑种子**。", "",
        "## 3. 不要做的事", "",
        "* 不要改写 ``data_ext/`` 下的任何文件；读取入口是只读的，质检与报告也都只读。",
        "* 不要用全历史的均值 / 标准差做标准化；横截面统计量只在单一时间戳内计算。",
        "* 不要用 ``open_time`` 时刻的收盘价成交；不要把缺失当成 0（缺线不补行，``null`` 就是「交易所没发布」）。",
        "* 不要绕过 ``src/data_ext`` 直接读原始 zip：时间戳单位（毫秒 / 微秒）、表头有无、空字符串都要经解析层归一。",
        "* 不要在 ``configs/data_ext.yaml`` 里写任何策略参数；它只有数据接入、资源上限、时间范围与路径。", "",
        "## 4. 文件布局", "",
        "```", "data_ext/binance/",
        "  um_klines_1h/            year=YYYY/month=MM/<SYMBOL>.parquet   清洗后分区（zstd）",
        "    raw/<SYMBOL>/*.zip       原始月度归档（未改动）",
        "    raw/rest/<UTC 时间戳>/   当月尾部的 REST 原始响应 + snapshot.json",
        "    raw/rest_backfill/<UTC 时间戳>/  归档空洞回补的 REST 原始响应（每个标的一个 JSON）",
        "    rest_backfill.parquet    归档空洞的 REST 回补行（source = 'rest_backfill'）",
        "  spot_klines_1h/ um_mark_price_1h/ um_premium_index_1h/ um_index_price_1h/   同上",
        "  um_funding_rate/         funding_rate.parquet + funding_intervals / funding_changes / funding_anomalies",
        "    raw/rest/<UTC 时间戳>/   REST 全历史结算记录（每个标的一个 JSON）+ snapshot.json；raw/rules/ 是 fundingInfo 规则快照",
        "  metrics_5m/              year=YYYY/month=MM/<SYMBOL>.parquet   create_time 落在该月的行（按标签所在月分区）",
        "  _manifest/               symbols.parquet（注册表）、<dataset>.parquet（归档清单）、各步骤汇总 JSON、quality/（质检表）、discover / audit 日志",
        "  _state.sqlite            下载状态（断点续传的依据）",
        "  _logs/                   ingest / build / tail / report 日志",
        "```", "",
        "## 5. 命令速查", "",
        "```bash",
        "uv run --extra ingest python scripts/data_ext/discover.py --proxy http://127.0.0.1:7897",
        "uv run --extra ingest python scripts/data_ext/ingest.py   --proxy http://127.0.0.1:7897 [--datasets um_klines_1h …] [--symbols BTCUSDT …] [--verify] [--refresh-updated]",
        "uv run --extra ingest python scripts/data_ext/tail.py     --proxy http://127.0.0.1:7897 [--skip-funding]",
        "uv run --extra ingest python scripts/data_ext/build.py    [--datasets …] [--symbols …] [--force]",
        "uv run --extra ingest python scripts/data_ext/report.py   --proxy http://127.0.0.1:7897 [--no-metrics] [--no-backfill]",
        "uv run --extra ingest python scripts/data_ext/audit.py    --main-repo-root .          # 现有 metrics_panel 对主仓库原始归档的审计",
        "```", "",
        "``--extra ingest`` 与主仓库的数据构建是同一套环境（不另装依赖；``data_ext`` 本身只用到 polars / duckdb，不需要 torch）。"
        "代理只通过 ``--proxy`` 或 ``network.proxy`` 传入，不写死；海外源直连可用时不传 ``--proxy``。", "",
    ]
    return lines


def check_markdown(text: str) -> None:
    """渲染后的自检：代码围栏成对；每个表格的行列数一致、表格前有空行（否则紧跟在列表项后面的表不会被渲染成表）；数据集状态只用六种口径。"""
    fences = [line for line in text.split("\n") if line.startswith("```")]
    assert len(fences) % 2 == 0, "代码围栏不成对"
    lines, width = text.split("\n"), None
    for number, line in enumerate(lines, start=1):
        if line.startswith("|"):
            assert number == 1 or not lines[number - 2].strip() or lines[number - 2].startswith("|"), f"第 {number} 行的表格前缺少空行：{line[:80]}"
            cells = line.count("|")
            if width is None:
                width = cells
            assert cells == width, f"第 {number} 行表格列数与表头不一致：{line[:80]}"
        else:
            width = None
    for status in re.findall(r"当前状态：([^*|\s]+)", text):
        assert status in STATUSES, f"状态口径不合法：{status}"


def write_reports(cfg: DataExtConfig, coverage: dict[str, Any], quality: dict[str, Any]) -> dict[str, Path]:
    """三份 Markdown + 两份 JSON 写到 ``reports/data_ext/``（随代码入库；这里只有汇总，没有明细或大文件）。"""
    out = cfg.reports_dir
    out.mkdir(parents=True, exist_ok=True)
    coverage = {key: value for key, value in coverage.items() if not key.startswith("_")}
    quality = {key: value for key, value in quality.items() if not key.startswith("_")}
    files = {
        COVERAGE_REPORT: "\n".join(render_coverage(coverage)) + "\n",
        QUALITY_REPORT: "\n".join(render_quality(quality, coverage)) + "\n",
        USAGE_REPORT: "\n".join(render_usage(coverage, quality)) + "\n",
    }
    paths: dict[str, Path] = {}
    for name, text in files.items():
        check_markdown(text)
        paths[name] = write_bytes_atomic(text.encode("utf-8"), out / name)
    paths["data_coverage.json"] = write_json_atomic(coverage, out / "data_coverage.json")
    paths["data_quality.json"] = write_json_atomic(quality, out / "data_quality.json")
    return paths


def _episode_dicts(episodes: pl.DataFrame) -> list[dict[str, Any]]:
    """全市场同步缺口（``coverage_episodes`` 的输出）→ JSON 友好的列表，按小时数降序取前 20 段。"""
    return [
        {"start": _jsonable(a), "end": _jsonable(b), "hours": int(c), "min_coverage": float(d), "min_present": int(e)}
        for a, b, c, d, e in episodes.sort("hours", descending=True).head(20).iter_rows()
    ] if episodes.height else []


def build_reports(cfg: DataExtConfig, *, client: HttpClient | None = None, log: Any = print, with_metrics: bool = True) -> dict[str, Any]:
    """质检 →（可选）归档空洞的 REST 回补 → 覆盖汇总 → 三份报告。返回同时写入 ``data_quality.json`` 的字典。"""
    quality = run_quality(cfg, log=log, with_panel=True, with_metrics=with_metrics)
    backfill: dict[str, dict[str, Any]] = {}
    if client is not None:
        for dataset in quality["klines"]:
            backfill[dataset] = backfill_dataset(cfg, client, dataset, log=log).as_dict()
    quality["backfill"] = backfill
    for dataset, item in quality["klines"].items():  # 并入回补行之后的全市场覆盖（读取入口默认看到的数据）
        archive = pl.read_parquet(cfg.manifest_dir / QC_DIR / f"{dataset}_hourly_coverage.parquet")
        _, episodes = coverage_after_backfill(archive, cfg.dataset_dir(dataset))
        item["n_hours_coverage_below_98pct_after_backfill"] = int(episodes["hours"].sum()) if episodes.height else 0
        item["coverage_episodes_after_backfill"] = _episode_dicts(episodes)
    quality["metrics_panel_audit"] = _load_json(cfg.manifest_dir / "metrics_panel_audit.json")
    coverage = collect_coverage(cfg, quality, backfill)
    paths = write_reports(cfg, coverage, quality)
    log(f"[report] 已写入 {len(paths)} 个文件 → {cfg.reports_dir}：" + "、".join(name for name in paths if name.endswith(".md")))
    return {**quality, "statuses": {name: item["status"] for name, item in coverage["datasets"].items()}}
