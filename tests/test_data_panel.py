"""面板构建 / 读取 / 体检的单元测试：在临时目录里伪造 kline_data 的落盘布局，不依赖网络。"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from src.data.panel_builder import (
    PANEL_COLUMNS,
    PANEL_SCHEMA,
    build_panel,
    panel_health,
    read_panel,
)
from src.data.synthetic import BTC_SYMBOL, STABLE_SYMBOL, make_synthetic_panel

UTC = dt.timezone.utc
T0 = dt.datetime(2024, 1, 1, tzinfo=UTC)
N_HOURS = 24 * 46  # 2024-01-01 ~ 2024-02-15


def _symbol_dir(symbol: str) -> str:
    """与 kline_data.sanitize_symbol_id 一致：'BTC/USDT:USDT' -> 'BTCUSDT_USDT'。"""
    return symbol.replace("/", "").replace(":", "_")


def _bars(symbol: str, drop_hours: tuple[int, ...] = (), funding: float = 1e-4):
    rows = []
    for h in range(N_HOURS):
        if h in drop_hours:
            continue
        ts = T0 + dt.timedelta(hours=h)
        price = 100.0 + h
        rows.append(
            {
                "timestamp": ts.replace(tzinfo=None),
                "open": price,
                "high": price + 1.0,
                "low": price - 1.0,
                "close": price + 0.5,
                "volume": 1000.0,
                "quote_volume": 100_000.0,
                "count": 10,
                "taker_buy_volume": 500.0,
                "taker_buy_quote_volume": 50_000.0,
                "mark_close": price + 0.4,
                "funding_rate": funding if ts.hour % 8 == 0 else 0.0,
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("ms")), pl.col("count").cast(pl.Int64))


def _write_raw(root: Path, symbol: str, frame: pl.DataFrame):
    frame = frame.with_columns(year=pl.col("timestamp").dt.year(), month=pl.col("timestamp").dt.month())
    for key, part in frame.partition_by(["year", "month"], as_dict=True).items():
        out = root / "raw" / "binance" / _symbol_dir(symbol) / "1h" / str(int(key[0])) / f"{int(key[1]):02d}" / "data.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        part.drop("year", "month").write_parquet(out)


@pytest.fixture
def raw_store(tmp_path: Path) -> Path:
    root = tmp_path / "kline"
    _write_raw(root, BTC_SYMBOL, _bars(BTC_SYMBOL))
    _write_raw(root, "ETH/USDT:USDT", _bars("ETH/USDT:USDT", drop_hours=(5, 500)))  # 缺两根 K 线
    _write_raw(root, STABLE_SYMBOL, _bars(STABLE_SYMBOL, funding=0.0))
    # 现货目录（无下划线）不属于合约面板，必须被忽略
    _write_raw(root, "BTC/USDT", _bars("BTC/USDT"))
    return root


class TestBuildPanel:
    def test_layout_schema_and_sorting(self, raw_store: Path, tmp_path: Path):
        panel = tmp_path / "panel"
        report = build_panel(raw_store, panel)
        assert (panel / "year=2024" / "month=1" / "data.parquet").exists()
        assert (panel / "year=2024" / "month=2" / "data.parquet").exists()
        assert report.n_partitions == 2 and report.n_symbols == 3
        assert report.n_rows == N_HOURS * 3 - 2
        assert report.first_ts == T0 and report.last_ts == T0 + dt.timedelta(hours=N_HOURS - 1)

        df = read_panel(panel)
        assert df.columns == PANEL_COLUMNS
        assert dict(df.schema) == dict(PANEL_SCHEMA)
        assert df.equals(df.sort(["timestamp", "symbol"]))
        assert set(df["symbol"].unique()) == {BTC_SYMBOL, "ETH/USDT:USDT", STABLE_SYMBOL}
        assert df.filter(pl.col("symbol") == BTC_SYMBOL).height == N_HOURS

    def test_date_filter_is_utc_exact(self, raw_store: Path, tmp_path: Path):
        """回归测试：DuckDB 会话时区为本地时区时，timestamp 过滤会出现 8 小时偏移。"""
        panel = tmp_path / "panel"
        build_panel(raw_store, panel)
        start, end = T0 + dt.timedelta(hours=10), T0 + dt.timedelta(hours=33)
        df = read_panel(panel, start=start, end=end, columns=["timestamp", "symbol", "close"])
        assert df.columns == ["timestamp", "symbol", "close"]
        assert df["timestamp"].min() == start and df["timestamp"].max() == end
        assert df.height == 24 * 3
        assert df.select(pl.col("close").sum()).item() == sum(
            sum(100.0 + h + 0.5 for h in range(10, 34)) for _ in range(3)
        )

    def test_duplicates_removed_and_missing_columns_filled(self, raw_store: Path, tmp_path: Path):
        panel = tmp_path / "panel"
        extra = _bars("DUP/USDT:USDT")
        # 同一文件内重复的 (symbol, timestamp)，后一条 close 不同 → 保留最后一条
        duplicated = pl.concat([extra, extra.head(1).with_columns(pl.col("close") + 99.0)], how="vertical")
        # 第二个合约只写基础 6 列，扩展列应补 null
        basic = _bars("BASIC/USDT:USDT").select("timestamp", "open", "high", "low", "close", "volume")
        _write_raw(raw_store, "DUP/USDT:USDT", duplicated)
        _write_raw(raw_store, "BASIC/USDT:USDT", basic)
        report = build_panel(raw_store, panel)
        assert report.duplicates_removed == 1
        df = read_panel(panel)
        first = df.filter((pl.col("symbol") == "DUP/USDT:USDT") & (pl.col("timestamp") == T0))
        assert first.height == 1 and first["close"][0] == pytest.approx(100.0 + 0.5 + 99.0)
        basic_rows = df.filter(pl.col("symbol") == "BASIC/USDT:USDT")
        assert basic_rows.height == N_HOURS
        assert basic_rows["funding_rate"].null_count() == N_HOURS
        assert basic_rows["count"].null_count() == N_HOURS

    def test_prune_removes_stale_partitions(self, raw_store: Path, tmp_path: Path):
        panel = tmp_path / "panel"
        stale = panel / "year=2023" / "month=12" / "data.parquet"
        stale.parent.mkdir(parents=True)
        _bars("OLD/USDT:USDT").write_parquet(stale)
        build_panel(raw_store, panel)
        assert not (panel / "year=2023").exists()
        # 窄区间重建时，区间外的分区也会被清掉
        build_panel(raw_store, panel, start=T0 + dt.timedelta(hours=24 * 40), prune=True)
        assert not (panel / "year=2024" / "month=1").exists()
        assert (panel / "year=2024" / "month=2").exists()

    def test_missing_raw_store_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            build_panel(tmp_path / "nope", tmp_path / "panel")
        with pytest.raises(FileNotFoundError):
            read_panel(tmp_path / "nope_panel")


class TestPanelHealth:
    def test_health_numbers(self, raw_store: Path, tmp_path: Path):
        _, df = build_panel(raw_store, tmp_path / "panel", return_frame=True)
        health = panel_health(df)
        assert health.n_symbols == 3
        assert health.n_rows == N_HOURS * 3 - 2
        assert health.n_duplicate_keys == 0
        assert health.n_invalid_price_rows == 0
        assert health.grid_hours == N_HOURS * 3
        assert health.missing_rate == pytest.approx(2 / (N_HOURS * 3))
        assert health.n_symbols_missing_gt_5pct == 0
        settlements = sum(1 for h in range(N_HOURS) if (T0 + dt.timedelta(hours=h)).hour % 8 == 0)
        assert health.funding_nonzero_rows == settlements * 2  # 稳定币合约资金费率恒为 0
        eth = health.per_symbol.filter(pl.col("symbol") == "ETH/USDT:USDT")
        assert eth["rows"][0] == N_HOURS - 2 and eth["missing_rate"][0] == pytest.approx(2 / N_HOURS)
        stable = health.per_symbol.filter(pl.col("symbol") == STABLE_SYMBOL)
        assert stable["funding_nonzero_rows"][0] == 0
        assert set(health.monthly.columns) >= {"year", "month", "rows", "symbols", "active_rows", "funding_nonzero_rows", "symbols_without_funding"}
        assert health.n_dead_rows == 0 and health.n_dead_symbols == 0 and health.n_zero_volume_rows == 0
        # 1 月整月 K 线完整（>= 600 根）的稳定币合约没有非零资金费率 → 计入；2 月不足 600 根 → 不计入
        assert health.monthly["symbols_without_funding"].to_list() == [1, 0]

    @pytest.mark.parametrize("dead_from_hour, n_dead_symbols", [(600, 1), (1100, 0)])
    def test_dead_contract_rows(self, dead_from_hour: int, n_dead_symbols: int):
        """下架后的僵尸 K 线：价格有效但成交额为 0。"""
        dead = (
            _bars("DEAD/USDT:USDT")
            .with_columns(
                pl.when(pl.int_range(pl.len()) >= dead_from_hour)
                .then(0.0)
                .otherwise(pl.col("quote_volume"))
                .alias("quote_volume")
            )
            .with_columns(pl.lit("DEAD/USDT:USDT").alias("symbol"))
        )
        live = _bars(BTC_SYMBOL).with_columns(pl.lit(BTC_SYMBOL).alias("symbol"))
        health = panel_health(
            pl.concat([live, dead]).with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
        )
        row = health.per_symbol.filter(pl.col("symbol") == "DEAD/USDT:USDT")
        assert row["dead_rows"][0] == N_HOURS - dead_from_hour
        assert row["last_active_ts"][0] == T0 + dt.timedelta(hours=dead_from_hour - 1)
        assert row["zero_volume_rows"][0] == N_HOURS - dead_from_hour
        assert health.n_dead_rows == N_HOURS - dead_from_hour
        assert health.n_zero_volume_rows == N_HOURS - dead_from_hour
        assert health.n_invalid_price_rows == 0
        assert health.n_dead_symbols == n_dead_symbols  # 最后一根有成交的 K 线早于面板终点 7 天以上才算已下架


class TestSyntheticPanel:
    def test_schema_and_structure(self):
        df = make_synthetic_panel(n_symbols=12, n_hours=24 * 60, seed=3)
        assert df.columns == PANEL_COLUMNS
        assert dict(df.schema) == dict(PANEL_SCHEMA)
        assert df.equals(df.sort(["timestamp", "symbol"]))
        symbols = df["symbol"].unique().to_list()
        assert BTC_SYMBOL in symbols and STABLE_SYMBOL in symbols
        btc = df.filter(pl.col("symbol") == BTC_SYMBOL)
        assert btc.height == 24 * 60  # BTC 不缺线
        # 资金费率只出现在结算整点
        nonzero = df.filter(pl.col("funding_rate") != 0)
        assert nonzero.height > 0
        assert nonzero.filter(pl.col("symbol") != "S002/USDT:USDT").select(
            ((pl.col("timestamp").dt.hour() % 8) == 0).all()
        ).item()

    def test_deterministic(self):
        a = make_synthetic_panel(n_symbols=10, n_hours=24 * 30, seed=5)
        b = make_synthetic_panel(n_symbols=10, n_hours=24 * 30, seed=5)
        assert a.equals(b)
        assert not a.equals(make_synthetic_panel(n_symbols=10, n_hours=24 * 30, seed=6))
