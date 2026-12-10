"""数据接入的离线单元测试：不访问网络、不依赖 kline_data（下载器与归档列举均注入假实现）。"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import ingest as ig

UTC = dt.timezone.utc


def _cfg(raw_root: Path, **overrides) -> ig.IngestConfig:
    base = dict(
        raw_root=raw_root,
        start=dt.datetime(2022, 12, 1, tzinfo=UTC),
        end=dt.datetime(2026, 12, 10, 13, tzinfo=UTC),
    )
    base.update(overrides)
    return ig.IngestConfig(**base)


class TestSymbolHelpers:
    def test_roundtrip(self):
        assert ig.to_vision_symbol("BTC/USDT:USDT") == "BTCUSDT"
        assert ig.from_vision_symbol("BTCUSDT") == "BTC/USDT:USDT"
        assert ig.from_vision_symbol("1000PEPEUSDT") == "1000PEPE/USDT:USDT"

    @pytest.mark.parametrize(
        "name",
        ["BTCUSDT_230929", "BTCUSD_PERP", "AERGOUSDTSETTLED", "1000BONKUSDC", "1000SHIBBUSD", "BTCU", "USDT", "BTCUSD1"],
    )
    def test_non_perp_archive_names_rejected(self, name):
        assert ig.from_vision_symbol(name) is None

    def test_storage_dir_to_symbol(self):
        # 与 kline_data.sanitize_symbol_id 的约定一致：'BTC/USDT:USDT' -> 'BTCUSDT_USDT'
        assert ig.symbol_id_to_symbol("BTCUSDT_USDT") == "BTC/USDT:USDT"
        assert ig.symbol_id_to_symbol("BTCUSDT") is None  # 现货目录
        assert ig.symbol_id_to_symbol("_USDT") is None
        assert ig.symbol_id_to_symbol("BTCUSDT_") is None


class TestPlanJob:
    MONTHS = [(y, m) for y in range(2022, 2027) for m in range(1, 13) if (2022, 12) <= (y, m) <= (2026, 11)]

    def test_start_trimmed_to_first_archive_month(self):
        cfg = _cfg(Path("x"))
        months = [(2024, 3)] + [m for m in self.MONTHS if m > (2024, 3)]
        job, reason = ig.plan_job(cfg, "X", months, None)
        assert reason == "" and job is not None
        assert job.start == dt.datetime(2024, 3, 1, tzinfo=UTC)
        assert job.end == cfg.end

    def test_delisted_symbol_ends_at_last_archive_month(self):
        cfg = _cfg(Path("x"))
        job, _ = ig.plan_job(cfg, "X", [(2023, 5), (2023, 6), (2024, 9)], None)
        assert job is not None
        assert job.start == dt.datetime(2023, 5, 1, tzinfo=UTC)
        assert job.end == dt.datetime(2024, 9, 30, 23, tzinfo=UTC)

    def test_recently_delisted_keeps_current_range(self):
        cfg = _cfg(Path("x"))
        job, _ = ig.plan_job(cfg, "X", [(2026, 11)], None)
        assert job is not None and job.end == cfg.end

    def test_no_archive_in_range(self):
        cfg = _cfg(Path("x"))
        assert ig.plan_job(cfg, "X", [(2021, 5)], None) == (None, "no_archive_in_range")
        assert ig.plan_job(cfg, "X", [], None) == (None, "no_archive_in_range")

    def test_listing_unavailable_disables_trimming(self):
        cfg = _cfg(Path("x"))
        job, _ = ig.plan_job(cfg, "X", None, None)
        assert job is not None and job.start == cfg.start and job.end == cfg.end

    def test_resume_from_month_start_of_previous_end(self):
        cfg = _cfg(Path("x"))
        prev = {"ok": True, "end": "2026-11-05T10:00:00+00:00"}
        job, reason = ig.plan_job(cfg, "X", self.MONTHS, prev)
        assert job is not None
        assert job.start == dt.datetime(2026, 11, 1, tzinfo=UTC)

    def test_fresh_data_is_up_to_date(self):
        cfg = _cfg(Path("x"), fresh_hours=24)
        prev = {"ok": True, "end": "2026-12-09T23:00:00+00:00"}
        assert ig.plan_job(cfg, "X", self.MONTHS, prev) == (None, "up_to_date")

    def test_delisted_symbol_already_complete_is_up_to_date(self):
        cfg = _cfg(Path("x"))
        prev = {"ok": True, "end": "2024-09-30T23:00:00+00:00"}
        assert ig.plan_job(cfg, "X", [(2023, 5), (2024, 9)], prev) == (None, "up_to_date")

    def test_force_ignores_previous_status(self):
        cfg = _cfg(Path("x"), force=True)
        prev = {"ok": True, "end": "2026-12-09T23:00:00+00:00"}
        job, _ = ig.plan_job(cfg, "X", self.MONTHS, prev)
        assert job is not None and job.start == cfg.start

    def test_failed_previous_run_is_retried(self):
        cfg = _cfg(Path("x"))
        job, _ = ig.plan_job(cfg, "X", [(2026, 11)], {"ok": False, "end": "2026-11-30T23:00:00+00:00"})
        assert job is not None and job.start == dt.datetime(2026, 11, 1, tzinfo=UTC)


class TestDiscoverSymbols:
    def test_union_and_exclusion_of_other_contract_types(self, monkeypatch):
        def fake_fetch(**kwargs):
            btc = ig.SymbolMeta("BTC/USDT:USDT", "BTCUSDT", "BTC", "TRADING", None, "exchange")
            old = ig.SymbolMeta("OLD/USDT:USDT", "OLDUSDT", "OLD", "SETTLING", None, "exchange")
            return [btc, old], {"AAPLUSDT"}  # AAPLUSDT 属于其他合约类型

        monkeypatch.setattr(ig, "fetch_exchange_symbols", fake_fetch)
        monkeypatch.setattr(ig, "list_vision_symbols", lambda **kw: ["BTCUSDT", "OLDUSDT", "GONEUSDT", "AAPLUSDT", "BTCUSDT_230929"])
        metas = ig.discover_symbols(source="union")
        symbols = {m.symbol: m for m in metas}
        assert set(symbols) == {"BTC/USDT:USDT", "OLD/USDT:USDT", "GONE/USDT:USDT"}
        assert symbols["BTC/USDT:USDT"].source == "both"
        assert symbols["GONE/USDT:USDT"].source == "vision"
        assert symbols["GONE/USDT:USDT"].status is None

    def test_exchange_failure_falls_back_to_vision(self, monkeypatch, capsys):
        def boom(**kwargs):
            raise OSError("network down")

        monkeypatch.setattr(ig, "fetch_exchange_symbols", boom)
        monkeypatch.setattr(ig, "list_vision_symbols", lambda **kw: ["ETHUSDT"])
        metas = ig.discover_symbols(source="union")
        assert [m.symbol for m in metas] == ["ETH/USDT:USDT"]

    def test_all_sources_failing_raises(self, monkeypatch):
        def boom(**kwargs):
            raise OSError("network down")

        monkeypatch.setattr(ig, "fetch_exchange_symbols", boom)
        monkeypatch.setattr(ig, "list_vision_symbols", boom)
        with pytest.raises(RuntimeError):
            ig.discover_symbols(source="union")

    def test_invalid_source(self):
        with pytest.raises(ValueError):
            ig.discover_symbols(source="nope")


class TestIngestorOffline:
    def _make(self, tmp_path: Path, archives: dict[str, list[tuple[int, int]]]):
        calls: list[tuple[str, dt.datetime, dt.datetime]] = []

        class FakeDownloader:
            def download_klines(self, **kw):
                calls.append((kw["symbol"], kw["start_time"], kw["end_time"]))
                ts = pd.date_range(kw["start_time"], kw["end_time"], freq="1h", tz="UTC")
                return pd.DataFrame({"timestamp": ts})

        cfg = _cfg(tmp_path, start=dt.datetime(2024, 1, 1, tzinfo=UTC), end=dt.datetime(2026, 12, 10, 13, tzinfo=UTC))

        def lister(vision_symbol: str):
            for symbol, months in archives.items():
                if ig.to_vision_symbol(symbol) == vision_symbol:
                    return months
            return []

        def discover():
            return [
                ig.SymbolMeta(s, ig.to_vision_symbol(s), s.split("/")[0], "TRADING", None, "config") for s in archives
            ]

        ingestor = ig.Ingestor(cfg, downloader_factory=FakeDownloader, month_lister=lister, symbol_discoverer=discover)
        return ingestor, calls

    def test_run_then_resume(self, tmp_path, capsys):
        archives = {
            "AAA/USDT:USDT": [(2024, 3), (2024, 4), (2026, 11)],
            "BBB/USDT:USDT": [(2021, 1)],  # 区间内没有归档
            "CCC/USDT:USDT": [(2026, 11)],
        }
        ingestor, calls = self._make(tmp_path, archives)
        first = ingestor.run()
        assert first.ok and first.n_discovered == 3
        assert first.n_downloaded == 2 and first.skipped == {"no_archive_in_range": 1}
        # 起点裁剪到第一个有归档的月份；当月仍交易则下载到配置终点（线程并发，调用顺序不定）
        aaa = next(c for c in calls if c[0] == "AAA/USDT:USDT")
        assert aaa[1] == dt.datetime(2024, 3, 1, tzinfo=UTC)
        assert aaa[2] == ingestor.cfg.end

        # 第二次运行：数据已覆盖到终点前 24 小时内 → 全部 up_to_date，不再下载
        second = ingestor.run()
        assert second.n_downloaded == 0
        assert second.skipped == {"no_archive_in_range": 1, "up_to_date": 2}

        status = json.loads((tmp_path / "ingest_status.json").read_text(encoding="utf-8"))
        record = status["symbols"]["AAA/USDT:USDT"]
        assert record["status"] == "up_to_date" and record["rows"] > 0  # 覆盖区间保留，状态标记为已最新
        assert (tmp_path / "universe.csv").exists()

    def test_incremental_resume(self, tmp_path):
        archives = {"AAA/USDT:USDT": [(2024, 3), (2026, 11)]}
        ingestor, calls = self._make(tmp_path, archives)
        ingestor.status_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "symbols": {
                        "AAA/USDT:USDT": {"ok": True, "status": "ok", "end": "2026-10-20T10:00:00+00:00"}
                    },
                }
            ),
            encoding="utf-8",
        )
        summary = ingestor.run()
        assert summary.n_downloaded == 1
        assert calls[0][1] == dt.datetime(2026, 10, 1, tzinfo=UTC)  # 从上次结束所在月份的月初增量拉取

    def test_download_failure_is_recorded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ig.time, "sleep", lambda seconds: None)  # 重试退避不真正等待
        archives = {"AAA/USDT:USDT": [(2026, 11)]}

        class Boom:
            def download_klines(self, **kw):
                raise RuntimeError("boom")

        cfg = _cfg(tmp_path, start=dt.datetime(2024, 1, 1, tzinfo=UTC), max_attempts=2)
        ingestor = ig.Ingestor(
            cfg,
            downloader_factory=Boom,
            month_lister=lambda v: archives.get("AAA/USDT:USDT"),
            symbol_discoverer=lambda: [
                ig.SymbolMeta("AAA/USDT:USDT", "AAAUSDT", "AAA", "TRADING", None, "config")
            ],
        )
        summary = ingestor.run()
        assert not summary.ok and summary.n_downloaded == 0
        assert summary.failures and "boom" in summary.failures[0][1]
        status = json.loads((tmp_path / "ingest_status.json").read_text(encoding="utf-8"))
        assert status["symbols"]["AAA/USDT:USDT"]["ok"] is False
