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


class TestPlanJobs:
    MONTHS = [(y, m) for y in range(2022, 2027) for m in range(1, 13) if (2022, 12) <= (y, m) <= (2026, 11)]

    @staticmethod
    def _one(cfg, months, prev=None):
        jobs, reason = ig.plan_jobs(cfg, "X", months, prev)
        assert reason == "" and len(jobs) == 1
        return jobs[0]

    def test_start_trimmed_to_first_archive_month(self):
        cfg = _cfg(Path("x"))
        job = self._one(cfg, [(2024, 3)] + [m for m in self.MONTHS if m > (2024, 3)])
        assert job.symbol == "X"
        assert job.start == dt.datetime(2024, 3, 1, tzinfo=UTC)
        assert job.end == cfg.end

    def test_delisted_symbol_ends_at_last_archive_month(self):
        job = self._one(_cfg(Path("x")), [(2023, 5), (2023, 6), (2024, 9)])
        assert job.start == dt.datetime(2023, 5, 1, tzinfo=UTC)
        assert job.end == dt.datetime(2024, 9, 30, 23, tzinfo=UTC)

    def test_recently_delisted_keeps_current_range(self):
        job = self._one(_cfg(Path("x")), [(2026, 11)])
        assert job.end == _cfg(Path("x")).end

    def test_no_archive_in_range(self):
        cfg = _cfg(Path("x"))
        assert ig.plan_jobs(cfg, "X", [(2021, 5)], None) == ([], "no_archive_in_range")
        assert ig.plan_jobs(cfg, "X", [], None) == ([], "no_archive_in_range")

    def test_listing_unavailable_disables_trimming(self):
        job = self._one(_cfg(Path("x")), None)
        assert job.start == _cfg(Path("x")).start and job.end == _cfg(Path("x")).end

    def test_resume_from_month_start_of_previous_end(self):
        prev = {"ok": True, "start": "2022-12-01T00:00:00+00:00", "end": "2026-11-05T10:00:00+00:00"}
        job = self._one(_cfg(Path("x")), self.MONTHS, prev)
        assert job.start == dt.datetime(2026, 11, 1, tzinfo=UTC)

    def test_fresh_data_is_up_to_date(self):
        prev = {"ok": True, "start": "2022-12-01T00:00:00+00:00", "end": "2026-12-09T23:00:00+00:00"}
        assert ig.plan_jobs(_cfg(Path("x")), "X", self.MONTHS, prev) == ([], "up_to_date")

    def test_backfills_earlier_history_when_config_start_moves_back(self):
        prev = {"ok": True, "start": "2024-03-01T00:00:00+00:00", "end": "2026-12-09T23:00:00+00:00"}
        jobs, reason = ig.plan_jobs(_cfg(Path("x")), "X", self.MONTHS, prev)
        assert reason == "" and len(jobs) == 1  # 数据已最新，只回补更早的历史
        assert jobs[0].start == dt.datetime(2022, 12, 1, tzinfo=UTC)
        assert jobs[0].end == dt.datetime(2024, 2, 29, 23, tzinfo=UTC)

    def test_backfill_and_incremental_together(self):
        prev = {"ok": True, "start": "2024-03-01T00:00:00+00:00", "end": "2026-11-05T10:00:00+00:00"}
        jobs, _ = ig.plan_jobs(_cfg(Path("x")), "X", self.MONTHS, prev)
        assert [(j.start, j.end) for j in jobs] == [
            (dt.datetime(2022, 12, 1, tzinfo=UTC), dt.datetime(2024, 2, 29, 23, tzinfo=UTC)),
            (dt.datetime(2026, 11, 1, tzinfo=UTC), _cfg(Path("x")).end),
        ]

    def test_delisted_symbol_already_complete_is_up_to_date(self):
        prev = {"ok": True, "start": "2023-05-01T00:00:00+00:00", "end": "2024-09-30T23:00:00+00:00"}
        assert ig.plan_jobs(_cfg(Path("x")), "X", [(2023, 5), (2024, 9)], prev) == ([], "up_to_date")

    def test_force_ignores_previous_status(self):
        cfg = _cfg(Path("x"), force=True)
        prev = {"ok": True, "start": "2024-03-01T00:00:00+00:00", "end": "2026-12-09T23:00:00+00:00"}
        job = self._one(cfg, self.MONTHS, prev)
        assert job.start == cfg.start and job.end == cfg.end

    def test_failed_previous_run_is_retried(self):
        job = self._one(_cfg(Path("x")), [(2026, 11)], {"ok": False, "start": None, "end": None})
        assert job.start == dt.datetime(2026, 11, 1, tzinfo=UTC)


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
                        "AAA/USDT:USDT": {
                            "ok": True,
                            "status": "ok",
                            "start": "2024-03-01T00:00:00+00:00",
                            "end": "2026-10-20T10:00:00+00:00",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        summary = ingestor.run()
        assert summary.n_downloaded == 1
        assert calls[0][1] == dt.datetime(2026, 10, 1, tzinfo=UTC)  # 从上次结束所在月份的月初增量拉取

    def test_backfill_downloads_only_missing_head(self, tmp_path):
        archives = {"AAA/USDT:USDT": [(2024, 3), (2026, 11)]}
        ingestor, calls = self._make(tmp_path, archives)
        ingestor.status_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "symbols": {
                        "AAA/USDT:USDT": {
                            "ok": True,
                            "status": "ok",
                            "start": "2024-06-01T00:00:00+00:00",
                            "end": "2026-12-09T23:00:00+00:00",  # 已是最新
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        summary = ingestor.run()
        assert summary.n_downloaded == 1 and len(calls) == 1
        assert calls[0][1] == dt.datetime(2024, 3, 1, tzinfo=UTC)  # 只回补 2024-03 ~ 2024-05
        assert calls[0][2] == dt.datetime(2024, 5, 31, 23, tzinfo=UTC)
        record = json.loads((tmp_path / "ingest_status.json").read_text(encoding="utf-8"))["symbols"]["AAA/USDT:USDT"]
        assert record["start"] == "2024-03-01T00:00:00+00:00"
        assert record["end"] == "2026-12-09T23:00:00+00:00"  # 原有终点保持不变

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
