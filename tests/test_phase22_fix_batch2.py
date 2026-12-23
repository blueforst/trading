"""Phase 22-FIX · P1-3（一 / 二）Batch 2 续传校验与重建的原子性（docs/PHASE22FIX_TASK_SPEC.md）的反例回归测试。

反例（复查单）：续传只查状态库，原始文件被移走或损坏仍然跳过并报 ok；重建先删除旧 Parquet 再写新文件，中途抛错或掉盘上一版直接丢失。

全部用本地假下载器（``b2.smoke_world``）与故障注入：移走文件、截短、改内容、分页解析抛错。不触网。
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from src.data_ext import batch2 as b2
from src.data_ext.batch2 import StateStore
from test_data_ext_batch2 import _client, _settings

SYMBOLS = {"AAA/USDT:USDT": "AAAUSDT", "BBB/USDT:USDT": "BBBUSDT", "CCC/USDT:USDT": "CCCUSDT"}


def _coinbase_world(tmp_path: Path) -> tuple[b2.StateStore, Path, list[b2.Unit]]:
    """一个已经落盘的 Coinbase 冒烟落盘区：60 天 = 每个标的 5 页，共 10 个分页单元（不是官方计划的 346 个）。

    下面三条重建用例断言的是「整目录切换 / 半途失败保留上一版 / 文件数不对就放弃」——与计划大小无关；此前每条都把官方计划
    的 346 个单元逐个下载落盘（实测各 7 ~ 8 秒，占日常档总耗时的约十分之一）。计划大小有关系的用例（``--check-raw`` 的计划 / 状态库 /
    清单三方核对）仍然用官方计划。"""
    world = b2.smoke_world(tmp_path / "world")
    root = tmp_path / "batch2"
    state = StateStore(b2.state_path(root))
    units = b2.coinbase_units(start=datetime(2020, 7, 1, tzinfo=UTC), end=datetime(2020, 8, 29, 23, tzinfo=UTC))
    assert len(units) == 10 and len({unit.symbol for unit in units}) == 2
    b2.ingest_coinbase(_client(b2.smoke_fetch(world)), state, root, units, _settings())
    return state, root, units


def _premium_world(tmp_path: Path) -> tuple[b2.StateStore, Path, list[b2.Unit], object, object]:
    world = b2.smoke_world(tmp_path / "world")
    root = tmp_path / "batch2"
    state = StateStore(b2.state_path(root))
    units = b2.premium_units(b2.dev_panel_pairs(world.panel_dir), SYMBOLS)
    return state, root, units, _client(b2.smoke_fetch(world)), world


def _requested(units: list[b2.Unit], calls: list[str]) -> set[str]:
    """假下载器收到请求里出现的单元键（每个单元一或两次请求：归档 + ``.CHECKSUM``）。"""
    return {unit.key for unit in units for call in calls if unit.key in call}


def test_resume_refetches_only_the_units_whose_raw_file_was_moved_or_damaged(tmp_path: Path) -> None:
    state, root, units, client, world = _premium_world(tmp_path)
    first = b2.ingest_premium(client, state, root, units, _settings())
    ok = [unit for unit in units if state.ok_keys("binance_um_premium_1h")[unit.key]["status"] == b2.STATUS_OK]
    missing = [unit for unit in units if state.ok_keys("binance_um_premium_1h")[unit.key]["status"] == b2.STATUS_MISSING]
    failed = [unit for unit in units if state.ok_keys("binance_um_premium_1h")[unit.key]["status"] == b2.STATUS_FAILED]
    assert (len(ok), len(missing), len(failed)) == (3, 1, 1)
    (root / ok[0].raw_rel).unlink()  # 移走一个
    truncated = root / ok[1].raw_rel
    truncated.write_bytes(truncated.read_bytes()[:-7])  # 截短一个：状态表仍是 ok
    lines: list[str] = []
    world.calls.clear()
    again = b2.ingest_premium(client, state, root, units, _settings(log=lines.append))
    assert _requested(units, world.calls) == {ok[0].key, ok[1].key, failed[0].key} and len(world.calls) == 6  # 只重取两个受损的 + 原本失败的
    assert not any(unit.key in call for unit in missing for call in world.calls)  # 真实无归档（missing）如实保留，不再请求
    assert any("原始文件" in line and "重新获取" in line for line in lines)
    assert (again["n_ok"], again["n_missing"], again["n_failed"]) == (first["n_ok"], first["n_missing"], first["n_failed"])
    assert all(b2._raw_intact(root, state.ok_keys("binance_um_premium_1h")[unit.key], unit) is None for unit in ok[:2])
    tampered = root / ok[2].raw_rel  # 同样大小、内容被改：哈希对不上
    blob = bytearray(tampered.read_bytes())
    blob[0] ^= 0xFF
    tampered.write_bytes(bytes(blob))
    record = state.ok_keys("binance_um_premium_1h")[ok[2].key]
    assert b2._raw_intact(root, record, ok[2]) == "SHA-256 与登记的不同"
    assert b2._raw_intact(root, {**record, "sha256": None}, ok[2]) == "状态表没有登记 SHA-256"
    assert b2._raw_intact(root, {**record, "size": record["size"] + 1}, ok[2]) == f"大小 {record['size']} 与登记的 {record['size'] + 1} 不符"
    world.calls.clear()
    b2.ingest_premium(client, state, root, units, _settings(log=lambda message: None))
    assert _requested(units, world.calls) == {ok[2].key, failed[0].key}


def test_a_rebuild_that_fails_halfway_keeps_the_previous_version_readable(tmp_path: Path) -> None:
    state, root, units = _coinbase_world(tmp_path)
    dataset = b2.DATASET_OF["coinbase"]
    target = b2.dataset_dir(root, dataset)
    before = {path.name: path.read_bytes() for path in target.glob("*.parquet")}
    assert before, "冒烟世界应当写出至少一个 Parquet"
    bad = units[len(units) // 2]

    def parse(unit: b2.Unit):  # 故障注入：某一页解析抛错
        if unit is bad:
            raise ValueError("分页解析抛错")
        return b2.parse_coinbase_candles((root / unit.raw_rel).read_bytes(), unit.symbol)

    with pytest.raises(ValueError, match="分页解析抛错"):
        b2.build_pages(root, state, units, parse)
    assert {path.name: path.read_bytes() for path in target.glob("*.parquet")} == before  # 上一版原样可读
    assert not list(root.glob(f"{dataset}.*"))  # 临时目录与挪开的旧版都已清掉，不留半截
    assert b2.landing_summary(target, n_rows=0)["parquet_files"] == len(before)


def test_a_premium_rebuild_that_hits_a_corrupt_archive_keeps_the_previous_version(tmp_path: Path) -> None:
    state, root, units, client, _ = _premium_world(tmp_path)
    b2.ingest_premium(client, state, root, units, _settings())
    target = b2.dataset_dir(root, b2.DATASET_OF["premium"])
    b2.build_premium(root, state, units)
    before = {path.relative_to(target).as_posix(): path.read_bytes() for path in target.rglob("*.parquet")}
    assert before
    damaged = next(unit for unit in units if state.ok_keys("binance_um_premium_1h")[unit.key]["status"] == b2.STATUS_OK)
    (root / damaged.raw_rel).write_bytes(b"PK\x03\x04 not a zip any more")  # 故障注入：一个 ok 归档的内容损坏
    with pytest.raises(Exception):  # noqa: B017 - 解析器抛哪一种异常由实现决定，这里只关心上一版没有丢
        b2.build_premium(root, state, units)
    assert {path.relative_to(target).as_posix(): path.read_bytes() for path in target.rglob("*.parquet")} == before
    assert not list(root.glob(f"{b2.DATASET_OF['premium']}.*"))


def test_a_successful_rebuild_swaps_the_whole_directory(tmp_path: Path) -> None:
    state, root, units = _coinbase_world(tmp_path)
    dataset = b2.DATASET_OF["coinbase"]
    target = b2.dataset_dir(root, dataset)
    (target / "stale.parquet").write_bytes(b"stale")  # 旧目录里的多余文件：整目录切换之后不在了
    landing = b2.build_pages(root, state, units, lambda unit: b2.parse_coinbase_candles((root / unit.raw_rel).read_bytes(), unit.symbol))
    assert not (target / "stale.parquet").exists() and landing["parquet_files"] == len({unit.symbol for unit in units})
    assert not list(root.glob(f"{dataset}.*"))


def test_a_rebuild_with_the_wrong_file_count_gives_up_the_swap(tmp_path: Path) -> None:
    """文件集合与预期不一致：放弃发布，上一版保留，暂存清掉。"""
    state, root, _units = _coinbase_world(tmp_path)
    target = b2.dataset_dir(root, b2.DATASET_OF["coinbase"])
    before = {path.name: path.read_bytes() for path in target.glob("*.parquet")}
    def write(staging: Path) -> tuple[int, None, None]:
        b2.write_parquet_atomic(pl.DataFrame({"a": [1]}), staging / "data.parquet")
        return 1, None, None

    with pytest.raises(RuntimeError, match="预期 99 个.*放弃发布"):
        b2._rebuild(root, b2.DATASET_OF["coinbase"], {f"{index}.parquet" for index in range(99)}, write)
    assert {path.name: path.read_bytes() for path in target.glob("*.parquet")} == before
    assert not list(root.glob(f"{b2.DATASET_OF['coinbase']}.*")) and not list(b2.staging_area(root, b2.DATASET_OF["coinbase"]).glob("build-*"))


def test_check_raw_reports_only_the_damaged_ok_units(tmp_path: Path) -> None:
    """只读核对（``ingest_batch2.py --check-raw``）：完好的 ok 单元不报；丢失 / 截短各自报出原因；状态库一个字节不改。"""
    state, root, units, client, _ = _premium_world(tmp_path)
    b2.ingest_premium(client, state, root, units, _settings())
    path = b2.state_path(root)
    before = {name: path.with_name(path.name + name).read_bytes() for name in ("", "-wal") if path.with_name(path.name + name).exists()}
    assert b2.check_raw(root, units, b2.read_snapshot(path)).problems == ()  # 连接还开着：登记都在 WAL 里，照样读得到
    known = state.ok_keys("binance_um_premium_1h")
    ok = [unit for unit in units if known[unit.key]["status"] == b2.STATUS_OK]
    (root / ok[0].raw_rel).unlink()
    blob = b"PK\x03\x04 tampered: another length"
    (root / ok[1].raw_rel).write_bytes(blob)
    check = b2.check_raw(root, units, b2.read_snapshot(path))
    assert check.problems == ((ok[0].key, "原始文件不在"), (ok[1].key, f"大小 {len(blob)} 与登记的 {known[ok[1].key]['size']} 不符"))
    assert check.exit_code == 1 and not check.healthy
    assert state.ok_keys("binance_um_premium_1h") == known
    assert {name: path.with_name(path.name + name).read_bytes() for name in before if path.with_name(path.name + name).exists()} == before
