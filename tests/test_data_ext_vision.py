"""data_ext 对象键规则与归档桶列举（S3 ListObjectsV2 的分页、CHECKSUM 标记、ETag 里的内容 MD5），以及配置校验与资源上限。"""
from __future__ import annotations

from argparse import Namespace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

from src.data_ext.cli import make_client, make_config
from src.data_ext.config import DEFAULT_CONFIG_PATH, REPO_ROOT, WORKER_CAP, load_data_ext_config, previous_month_end
from src.data_ext.vision import (
    DATASETS, LIST_ENDPOINT, archive_key, archive_url, checksum_url, content_md5, dataset_prefix, list_archives, list_symbol_dirs, market_prefix,
    parse_key,
)

NOW = datetime(2026, 12, 14, 8, tzinfo=timezone.utc)
XML_HEAD = '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
XML_TAIL = "</ListBucketResult>"


def content(key: str, size: int, etag: str | None = None) -> str:
    return f"<Contents><Key>{key}</Key><Size>{size}</Size><LastModified>2026-12-01T00:00:00.000Z</LastModified><ETag>{etag}</ETag></Contents>"


KLINES = "data/futures/um/monthly/klines/"
BTC = f"{KLINES}BTCUSDT/1h/"
PAGE_1 = XML_HEAD + "<IsTruncated>true</IsTruncated><NextContinuationToken>tok-1</NextContinuationToken>" + content(
    BTC + "BTCUSDT-1h-2026-11.zip", 1234, "&quot;0123456789ABCDEF0123456789ABCDEF&quot;"
) + content(BTC + "BTCUSDT-1h-2026-11.zip.CHECKSUM", 80, "&quot;aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&quot;") + content(BTC + ".README.txt", 10) + XML_TAIL
PAGE_2 = XML_HEAD + "<IsTruncated>false</IsTruncated>" + content(BTC + "BTCUSDT-1h-2026-10.zip", 900, "&quot;ffffffffffffffffffffffffffff-2&quot;") + XML_TAIL
DIRS_1 = XML_HEAD + "<IsTruncated>true</IsTruncated><NextContinuationToken>dirs-1</NextContinuationToken>" + f"<CommonPrefixes><Prefix>{KLINES}ETHUSDT/</Prefix></CommonPrefixes>" + XML_TAIL
DIRS_2 = XML_HEAD + "<IsTruncated>false</IsTruncated>" + f"<CommonPrefixes><Prefix>{KLINES}BTCUSDT/</Prefix></CommonPrefixes>" + XML_TAIL


class FakeBucket:
    def __init__(self, pages: dict[tuple[str, str | None], str]) -> None:
        self.pages, self.urls = pages, []

    def get(self, url: str, source: str | None = None) -> str:
        self.urls.append(url)
        query = parse_qs(urlparse(url).query)
        return self.pages[(query["prefix"][0], query.get("continuation-token", [None])[0])]


def test_object_key_rules():
    assert dataset_prefix("um_klines_1h") == KLINES and dataset_prefix("um_klines_1h", "BTCUSDT") == BTC
    assert dataset_prefix("spot_klines_1h") == "data/spot/monthly/klines/" and dataset_prefix("metrics_5m", "BTCUSDT") == "data/futures/um/daily/metrics/BTCUSDT/"
    assert dataset_prefix("um_funding_rate", "BTCUSDT") == "data/futures/um/monthly/fundingRate/BTCUSDT/"
    assert market_prefix("cm") == "futures/cm" and market_prefix("spot") == "spot"
    with pytest.raises(ValueError, match="Unsupported"):
        market_prefix(".options")
    key = archive_key("um_klines_1h", "BTCUSDT", "2026-11")
    assert key == BTC + "BTCUSDT-1h-2026-11.zip" and archive_url(key) == f"https://data.binance.vision/{key}"  # 只有一个 data/
    assert checksum_url(key) == f"https://data.binance.vision/{key}.CHECKSUM"
    assert archive_key("um_funding_rate", "BTCUSDT", "2026-11").endswith("/BTCUSDT-fundingRate-2026-11.zip")
    assert archive_key("metrics_5m", "BTCUSDT", "2026-11-30").endswith("/BTCUSDT-metrics-2026-11-30.zip")
    assert parse_key(key) == ("BTCUSDT", "2026-11", False) and parse_key(key + ".CHECKSUM") == ("BTCUSDT", "2026-11", True)
    assert parse_key(BTC + ".README.txt") is None and parse_key(KLINES + "BTCUSDT-1h-2026-11.zip") == ("BTCUSDT", "2026-11", False)
    assert DATASETS["um_index_price_1h"].name == "indexPriceKlines" and DATASETS["spot_klines_1h"].market == "spot"


def test_listing_follows_pagination_and_flags_checksums():
    bucket = FakeBucket({(BTC, None): PAGE_1, (BTC, "tok-1"): PAGE_2})
    refs = list_archives(bucket, "um_klines_1h", "BTCUSDT")
    assert [(ref.symbol, ref.period) for ref in refs] == [("BTCUSDT", "2026-10"), ("BTCUSDT", "2026-11")]
    november, october = refs[1], refs[0]
    assert (november.size, november.last_modified, november.has_checksum, november.etag_md5) == (1234, "2026-12-01T00:00:00.000Z", True, "0123456789abcdef0123456789abcdef")
    assert (october.has_checksum, october.etag_md5) == (False, None)  # 分段上传的 ETag 带「-」，不能当 MD5 用
    assert november.file_name == "BTCUSDT-1h-2026-11.zip" and november.url == archive_url(november.key) and november.checksum == checksum_url(november.key)
    assert october.checksum is None and refs[0].dataset == "um_klines_1h"
    first, second = (parse_qs(urlparse(url).query) for url in bucket.urls)
    assert bucket.urls[0].startswith(LIST_ENDPOINT) and first["list-type"] == ["2"] and first["max-keys"] == ["1000"]
    assert "continuation-token" not in first and second["continuation-token"] == ["tok-1"] and second["prefix"] == [BTC]
    assert content_md5('"0123456789abcdef0123456789abcdef"') == "0123456789abcdef0123456789abcdef"
    assert content_md5("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA") == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert content_md5("abc-2") is None and content_md5(None) is None and content_md5("") is None


def test_listing_symbol_dirs_walks_every_page():
    bucket = FakeBucket({(KLINES, None): DIRS_1, (KLINES, "dirs-1"): DIRS_2})
    assert list_symbol_dirs(bucket, "um_klines_1h") == ["BTCUSDT", "ETHUSDT"]  # 已下架的目录同样列出来
    assert all(parse_qs(urlparse(url).query)["delimiter"] == ["/"] for url in bucket.urls)


def write_config(tmp_path: Path, **overrides) -> Path:
    """仓库配置 + 覆盖项（段名 → 要改的键值，或整段替换）。"""
    body = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for section, values in overrides.items():
        if isinstance(values, dict):
            body.setdefault(section, {}).update(values)
        else:
            body[section] = values
    path = tmp_path / "data_ext.yaml"
    path.write_text(yaml.safe_dump(body, allow_unicode=True), encoding="utf-8")
    return path


def test_repository_config_only_holds_ingestion_settings_and_resource_caps():
    cfg = load_data_ext_config(DEFAULT_CONFIG_PATH, now=NOW)
    assert (cfg.start, cfg.end, cfg.core_start) == (date(2020, 1, 1), date(2026, 11, 30), date(2022, 11, 1))
    assert (cfg.workers, cfg.cpu_threads, cfg.min_free_gb, cfg.min_free_frac) == (WORKER_CAP, 4, 100.0, 0.2)  # 资源硬上限
    assert (cfg.rate_per_sec, cfg.rest_rate_per_sec, cfg.funding_rate_per_sec) == (30.0, 10.0, 1.5) and cfg.proxy is None
    assert cfg.root == REPO_ROOT / "data_ext" and cfg.reports_dir == REPO_ROOT / "reports" / "data_ext" and cfg.main_repo_root == REPO_ROOT
    assert (cfg.checksum_monthly, cfg.checksum_daily, cfg.checksum_sample_frac) == ("sample", "sample", 0.02)
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    assert "macro" not in text and "label" not in text and "threshold" not in text  # 不含任何策略 / 口径参数
    assert previous_month_end(NOW) == date(2026, 11, 30) and previous_month_end(datetime(2026, 3, 1, tzinfo=timezone.utc)) == date(2026, 2, 28)


def test_unknown_keys_and_out_of_range_resources_are_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="macro"):
        load_data_ext_config(write_config(tmp_path, macro={"window": 20}), now=NOW)
    with pytest.raises(ValueError, match="network 含不认识的键"):
        load_data_ext_config(write_config(tmp_path, network={"max_workers": 8}), now=NOW)
    with pytest.raises(ValueError, match="resources 含不认识的键"):
        load_data_ext_config(write_config(tmp_path, resources={"gpu": True}), now=NOW)
    path = write_config(tmp_path)
    for workers in (0, WORKER_CAP + 1):
        with pytest.raises(ValueError, match="workers 必须在 1"):
            load_data_ext_config(path, workers=workers, now=NOW)
    with pytest.raises(ValueError, match="cpu_threads"):
        load_data_ext_config(write_config(tmp_path, resources={"cpu_threads": 8}), now=NOW)
    with pytest.raises(ValueError, match="checksum"):
        load_data_ext_config(write_config(tmp_path, checksum={"monthly": "sometimes"}), now=NOW)
    with pytest.raises(ValueError, match="sample_frac"):
        load_data_ext_config(write_config(tmp_path, checksum={"sample_frac": 1.5}), now=NOW)
    with pytest.raises(ValueError, match="max_attempts"):
        load_data_ext_config(write_config(tmp_path, network={"max_attempts": 0}), now=NOW)
    with pytest.raises(ValueError, match="start <= core_start <= end"):
        load_data_ext_config(write_config(tmp_path, window={"core_start": "2027-01-01"}), now=NOW)


def test_window_end_defaults_to_the_last_complete_month_and_cli_wins(tmp_path: Path, monkeypatch):
    path = write_config(tmp_path)
    cfg = load_data_ext_config(path, now=NOW)
    assert cfg.end == date(2026, 11, 30) and cfg.root == (REPO_ROOT / "data_ext")  # window.end 为空 = 上一个完整自然月
    assert load_data_ext_config(write_config(tmp_path, window={"end": "2026-10-31", "start": "2021-01-01", "core_start": None}), now=NOW).end == date(2026, 10, 31)
    monkeypatch.setenv("DATA_EXT_ROOT", str(tmp_path / "from_env"))
    monkeypatch.setenv("DATA_EXT_MAIN_REPO_ROOT", str(tmp_path / "main_from_env"))
    from_env = load_data_ext_config(path, now=NOW)
    assert from_env.root == (tmp_path / "from_env").resolve() and from_env.main_repo_root == (tmp_path / "main_from_env").resolve()
    explicit = load_data_ext_config(path, root=tmp_path / "from_cli", proxy="http://127.0.0.1:7897", workers=1, main_repo_root=tmp_path / "m", now=NOW)
    assert explicit.root == (tmp_path / "from_cli").resolve() and explicit.proxy == "http://127.0.0.1:7897" and explicit.workers == 1
    assert explicit.main_repo_root == (tmp_path / "m").resolve()
    assert load_data_ext_config(write_config(tmp_path, network={"proxy": "http://127.0.0.1:7897"}), now=NOW).proxy == "http://127.0.0.1:7897"
    monkeypatch.delenv("DATA_EXT_ROOT")
    monkeypatch.delenv("DATA_EXT_MAIN_REPO_ROOT")


def test_through_yesterday_extends_the_window_to_yesterday_and_client_gates_are_capped(tmp_path: Path):
    path = write_config(tmp_path, storage={"root": "data_ext"})
    args = Namespace(config=str(path), root=str(tmp_path / "r"), proxy=None, workers=None, main_repo_root=None, through_yesterday=True)
    cfg = make_config(args)
    today = datetime.now(timezone.utc).date()
    assert cfg.end in (today - timedelta(days=1), today - timedelta(days=2)) and cfg.root == (tmp_path / "r").resolve()  # 跨午夜也成立
    args.through_yesterday = False
    plain = make_config(args)
    assert plain.end == previous_month_end(datetime.now(timezone.utc))
    client = make_client(cfg)
    assert client.gate("vision").workers == WORKER_CAP and client.gate("fapi").workers == WORKER_CAP
