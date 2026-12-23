"""Phase 22-FIX 返工复验 · 阻断项 A / B：读回不修复、发布按唯一键核对历史覆盖、只读核对核对清单与未解失败。

反例（GLM 复验任务书第二节，全部在本机复现过）：

* A：两次改名之间掉盘且发布日志丢失——``publication_state`` 判 ``interrupted``，随后的 ``load_batch2`` 却经 ``recover_publication`` 把暂存区里
  唯一的旧版目录 ``retired-*`` 删掉，旧文件从 1 份变成 0 份；
* B：Coinbase 两轮各 345 行——第二轮丢了第 1 页、补回了第 3 页，逐文件行数不减，照常发布；``--check-raw`` 对有 ``failed`` 单元的计划、
  对键全错的逐单元清单都返回 0。

全部用本地假下载器与故障注入，不触网。可恢复文件在每次失败前后逐项比对（路径、大小、SHA-256）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from src.data_ext import batch2 as b2
from src.data_ext import state as st
from test_data_ext_batch2 import _settings
from test_phase22_fix_rework_batch2 import DATASET, UTC, _Crash, _Pages, _check, _rows, _tree, _world

START = datetime(2024, 1, 1, tzinfo=UTC)
LANDED = f"{DATASET}/BTC-USD.parquet"


# --------------------------------------------------------------------------------------
# 夹具
# --------------------------------------------------------------------------------------
def _btc(folder: Path, pages: int) -> tuple[Path, b2.StateStore, list[b2.Unit]]:
    """``pages`` 页 BTC（每页一根 K 线，页宽 300 小时）已经发布：正式目录里恰有一份 BTC-USD.parquet。"""
    units = b2.coinbase_units(products=("BTC-USD",), start=START, end=START + timedelta(hours=300 * (pages - 1)))
    assert len(units) == pages
    root = folder / "batch2"
    state = b2.StateStore(b2.state_path(root))
    b2.ingest_coinbase(_Pages(units), state, root, units, _settings())
    return root, state, units


def _copies(root: Path) -> dict[str, str]:
    """全部可恢复副本：正式目录与暂存区里的每一个 Parquet → SHA-256（失败前后逐项比对用）。"""
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*.parquet"))}


def _staged(root: Path) -> dict[str, str]:
    """暂存区里的全部文件 → SHA-256（键是相对 Batch 2 根目录的路径，与 :func:`_tree` 同一套键）。"""
    area = b2.staging_area(root, DATASET)
    return {f"{b2.STAGING_DIR}/{DATASET}/{name}": digest for name, digest in _copies(area).items()} if area.exists() else {}


def _moved_aside(root: Path, name: str = "retired-example") -> Path:
    """两次改名之间掉盘：正式目录已经改名进了暂存区，新版本还没就位。"""
    area = b2.staging_area(root, DATASET)
    area.mkdir(parents=True, exist_ok=True)
    b2._rename_dir(b2.dataset_dir(root, DATASET), area / name)
    return area / name


def _crash_before(destination: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """下一次把目录改名到 ``destination`` 时硬中断。"""
    real = os.replace

    def replace(src: Any, dst: Any, *rest: Any) -> None:
        if Path(dst) == destination:
            raise _Crash
        real(src, dst, *rest)

    monkeypatch.setattr(b2.os, "replace", replace)


def _parse(root: Path) -> Any:
    return lambda unit: b2.parse_coinbase_candles((root / unit.raw_rel).read_bytes(), unit.symbol)


# --------------------------------------------------------------------------------------
# A · 读回不做破坏性清理；恢复是独立步骤，先验证唯一完整副本再原子恢复
# --------------------------------------------------------------------------------------
def test_a_read_keeps_the_only_old_copy_when_the_crash_happened_between_renames_and_the_journal_was_lost(tmp_path: Path) -> None:
    """阻断项 A 的原例：两次改名之间掉盘、发布日志丢失——``publication_state`` 判 interrupted；读回不得把唯一的旧版目录清掉。"""
    root, state, _ = _btc(tmp_path, 2)
    old = _copies(root)
    assert list(old) == [LANDED]
    _moved_aside(root)
    b2.publish_journal(root, DATASET).unlink()
    before = _tree(root)
    assert b2.publication_state(root, DATASET)["status"] == "interrupted"
    for _ in range(2):  # 连续读取两次：两次都拒绝、两次之后旧版都还在
        with pytest.raises(b2.PublicationInterrupted, match="retired-example"):
            b2.landing_files(root, DATASET)
        with pytest.raises(b2.PublicationInterrupted, match="retired-example"):
            b2.load_batch2(root, DATASET)
        assert _tree(root) == before
    assert _copies(root) == {f"{b2.STAGING_DIR}/{DATASET}/retired-example/BTC-USD.parquet": old[LANDED]}
    state.close()


def test_an_unreadable_journal_is_a_refusal_on_read_and_on_recovery_not_a_licence_to_clean(tmp_path: Path) -> None:
    """发布日志截断：读、恢复、清理三件事都拒绝，旧版目录原样留着。"""
    root, state, _ = _btc(tmp_path, 2)
    digest = _copies(root)[LANDED]
    _moved_aside(root)
    journal = b2.publish_journal(root, DATASET)
    journal.write_text(journal.read_text(encoding="utf-8")[:40], encoding="utf-8")
    before = _tree(root)
    assert b2.publication_state(root, DATASET)["status"] == "unreadable"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="发布日志读不出"):
            b2.load_batch2(root, DATASET)
        with pytest.raises(RuntimeError, match="不动任何目录"):
            b2.recover_publication(root, DATASET)
        assert _tree(root) == before
    assert _copies(root) == {f"{b2.STAGING_DIR}/{DATASET}/retired-example/BTC-USD.parquet": digest}
    assert b2.cleanup_publication(root, DATASET)["removed"] == []  # 证据不全时保留全部候选：清理也不动
    assert _tree(root) == before
    state.close()


def test_an_unreadable_journal_with_an_intact_target_and_no_leftovers_still_reads(tmp_path: Path) -> None:
    """日志读不出、但正式目录在位、暂存区没有候选：读回照常（目录改名是原子的，在位的正式目录就是一份完整的版本）。"""
    root, state, _ = _btc(tmp_path, 2)
    b2.publish_journal(root, DATASET).write_text("{", encoding="utf-8")
    before = _tree(root)
    assert b2.publication_state(root, DATASET)["status"] == "unreadable"
    assert b2.load_batch2(root, DATASET).height == 2 and _tree(root) == before
    state.close()


@pytest.mark.parametrize("identical", [True, False], ids=["内容相同", "内容不同"])
def test_several_orphan_old_copies_are_restored_only_when_they_are_one_identical_complete_version(tmp_path: Path, identical: bool) -> None:
    """多个没有发布日志的旧版目录：内容两两相同、且与状态库登记的成功范围一致才算「唯一完整的一份」；不同就判不出，读与恢复都不动任何目录。"""
    root, state, _ = _btc(tmp_path, 2)
    digest = _copies(root)[LANDED]
    first = _moved_aside(root, "retired-one")
    second = first.with_name("retired-two")
    shutil.copytree(first, second)
    if not identical:
        pl.read_parquet(second / "BTC-USD.parquet").with_columns((pl.col("volume") + 1.0).alias("volume")).write_parquet(second / "BTC-USD.parquet")
    b2.publish_journal(root, DATASET).unlink()
    before = _tree(root)
    with pytest.raises(b2.PublicationInterrupted):
        b2.load_batch2(root, DATASET)
    assert _tree(root) == before
    if identical:
        assert b2.recover_publication(root, DATASET)["action"] == "restored_orphan"
        assert _rows(root) == {"BTC-USD.parquet": 2} and _copies(root)[LANDED] == digest
        assert second.exists() and b2.load_batch2(root, DATASET).height == 2  # 另一份照旧留着：清理是独立步骤
        assert b2.cleanup_publication(root, DATASET)["removed"] == ["retired-two"] and not second.exists()
    else:
        with pytest.raises(RuntimeError, match="不动任何目录"):
            b2.recover_publication(root, DATASET)
        assert _tree(root) == before
    state.close()


def test_an_orphan_old_copy_that_does_not_match_the_registered_success_range_is_not_restored(tmp_path: Path) -> None:
    """唯一的旧版目录却与状态库登记的成功范围对不上（少了一个文件 / 行数不同）：不能确认是完整副本，恢复拒绝、原样保留。"""
    root, state, units = _btc(tmp_path, 2)
    state.upsert(DATASET, [{"key": units[1].key, "status": b2.STATUS_OK, "size": 10, "n_rows": 5, "sha256": "0" * 64}])
    _moved_aside(root)
    b2.publish_journal(root, DATASET).unlink()
    before = _tree(root)
    with pytest.raises(RuntimeError, match="行数合计 2 与状态库里 ok 单元登记的 6 不同"):
        b2.recover_publication(root, DATASET)
    assert _tree(root) == before
    state.close()


def test_recovery_verifies_the_unique_complete_copy_and_restores_it_without_deleting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """带日志的中断（两次改名之间）：读回拒绝且不动任何目录；恢复把验证过的上一版原子地换回去，新版暂存留到显式清理。"""
    root, state, units = _world(tmp_path)
    target = b2.dataset_dir(root, DATASET)
    _crash_before(target, monkeypatch)
    with pytest.raises(_Crash):
        b2.build_pages(root, state, units, _parse(root))
    monkeypatch.undo()
    assert LANDED not in _copies(root) and b2.publication_state(root, DATASET)["status"] == "interrupted"
    before = _tree(root)
    with pytest.raises(b2.PublicationInterrupted):
        b2.load_batch2(root, DATASET)
    assert _tree(root) == before
    assert b2.recover_publication(root, DATASET)["action"] == "restored_previous"
    assert _rows(root) == {"BTC-USD.parquet": 2} and b2.load_batch2(root, DATASET)["product"].n_unique() == 1
    kept = _staged(root)
    assert any("ETH-USD.parquet" in name for name in kept) and all(before[name][1] == digest for name, digest in kept.items())  # 新版暂存还在，一个字节没变
    assert b2.cleanup_publication(root, DATASET)["removed"] and not _staged(root)  # 清理是独立步骤：显式触发才删
    assert _rows(root) == {"BTC-USD.parquet": 2}
    state.close()


def test_a_damaged_target_with_a_verified_old_copy_is_moved_aside_not_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """已提交、旧版目录还没清掉时正式目录损坏：读回拒绝；恢复把损坏的目录挪进暂存区（不删）、换回验证过的上一版。"""
    root, state, units = _world(tmp_path)
    real = shutil.rmtree
    monkeypatch.setattr(b2.shutil, "rmtree", lambda path, *a, **k: None if Path(path).name.startswith("retired-") else real(path, *a, **k))
    b2.build_pages(root, state, units, _parse(root))
    monkeypatch.undo()
    assert b2.publication_state(root, DATASET)["status"] == "interrupted"  # 已提交，旧版目录还没清掉
    (b2.dataset_dir(root, DATASET) / "ETH-USD.parquet").write_bytes(b"not a parquet any more")
    before = _tree(root)
    damaged_before = {Path(name).name: facts[1] for name, facts in before.items() if name.startswith(f"{DATASET}/")}
    with pytest.raises(b2.PublicationInterrupted):
        b2.load_batch2(root, DATASET)
    assert _tree(root) == before
    assert b2.recover_publication(root, DATASET)["action"] == "restored_previous"
    assert _rows(root) == {"BTC-USD.parquet": 2} and b2.load_batch2(root, DATASET)["product"].n_unique() == 1
    staged = _staged(root)
    assert all("/damaged-" in name for name in staged) and {Path(name).name: digest for name, digest in staged.items()} == damaged_before  # 整个挪进暂存区，内容原样
    assert b2.cleanup_publication(root, DATASET)["removed"] and not _staged(root)
    state.close()


# --------------------------------------------------------------------------------------
# B · 发布按唯一键核对历史覆盖；只读核对核对清单与未解失败
# --------------------------------------------------------------------------------------
class _Rows:
    """假的 Coinbase 客户端：每页返回 ``rows[url]`` 里各根 K 线（纪元秒）；``fail`` 里的 URL 报离线。"""

    def __init__(self, rows: dict[str, list[int]]) -> None:
        self.rows, self.fail = rows, set()

    def get(self, url: str, **_: Any) -> bytes:
        if url in self.fail or url not in self.rows:
            raise OSError("synthetic offline")
        return json.dumps([[stamp, 1.0, 2.0, 1.0, 2.0, 3.0] for stamp in self.rows[url]]).encode()


def _pages_of(count: int) -> list[b2.Unit]:
    units = b2.coinbase_units(products=("BTC-USD",), start=START, end=START + timedelta(hours=300 * count - 1))
    assert [unit.start for unit in units] == [START + timedelta(hours=300 * k) for k in range(count)]
    return units


def _world_of(tmp_path: Path, units: list[b2.Unit]) -> tuple[Path, b2.StateStore]:
    root = tmp_path / "batch2"
    return root, b2.StateStore(b2.state_path(root))


def _summary_of(root: Path) -> dict[str, Any]:
    return json.loads(b2.summary_path(root).read_text(encoding="utf-8"))


def _landed(root: Path, state: b2.StateStore, summary: dict[str, Any]) -> None:
    """按正式采集入口的落盘顺序写汇总、导清单。"""
    b2.write_ingest_summary(root, {"coinbase": summary}, proxy_used=False)
    b2.export_manifests(root, state)


def test_b_a_rebuild_that_swaps_pages_at_an_equal_row_count_loses_history_and_is_refused(tmp_path: Path) -> None:
    """复验 B.1 的原例（缩成 3 页）：第二轮丢了第 1 页、补回了第 3 页，行数 2 → 2 不减，但 2024-01-01 00:00 UTC 没了。"""
    units = _pages_of(3)
    pages = _Rows({unit.url: [int(unit.start.timestamp())] for unit in units})
    pages.fail = {units[2].url}
    root, state = _world_of(tmp_path, units)
    first = b2.ingest_coinbase(pages, state, root, units, _settings())
    assert first["status"] == b2.PARTIAL and _rows(root) == {"BTC-USD.parquet": 2}
    before = _copies(root)
    (root / units[0].raw_rel).unlink()
    pages.fail = {units[0].url}  # 第 1 页原始文件丢失、补取失败；第 3 页这次成功
    again = b2.ingest_coinbase(pages, state, root, units, _settings())
    assert again["publication"]["kept_previous"] is True and again["publication"]["reason"] == "history_lost"
    lost = {"BTC-USD.parquet": {"n_lost": 1, "n_old": 2, "n_new": 2, "first_keys": ["BTC-USD", "2024-01-01 00:00:00+00:00"]}}
    assert again["publication"]["lost_keys"] == lost and again["publication"]["shrunk"] == {}
    assert _rows(root) == {"BTC-USD.parquet": 2} and _copies(root)[LANDED] == before[LANDED]  # 上一版逐字节保留
    assert [str(stamp) for stamp in b2.load_batch2(root, DATASET)["open_time"]] == ["2024-01-01 00:00:00+00:00", "2024-01-13 12:00:00+00:00"]
    staged = root / again["publication"]["staged"]
    assert b2._rows(staged) == {"BTC-USD.parquet": 2} and staged.with_suffix(".json").exists()  # 新增的那一页另存在暂存里
    with pytest.raises(b2.PublishRefused, match="history_lost") as refused:
        b2.build_pages(root, state, units, _parse(root))
    assert refused.value.info["lost_keys"] == lost
    state.close()


def test_b_more_rows_with_a_gap_in_history_are_refused(tmp_path: Path) -> None:
    """行数增加但历史有缺口：2 → 3 行，丢的却是 2024-01-01 00:00 UTC 那一根。"""
    units = _pages_of(2)
    pages = _Rows({unit.url: [int(unit.start.timestamp())] for unit in units})
    root, state = _world_of(tmp_path, units)
    assert b2.ingest_coinbase(pages, state, root, units, _settings())["status"] == b2.COMPLETE
    for unit in units:
        (root / unit.raw_rel).unlink()
    pages.fail = {units[0].url}
    pages.rows[units[1].url] = [int(units[1].start.timestamp()) + 3600 * k for k in range(3)]  # 第 2 页重取：这次多给两根
    lost = {"BTC-USD.parquet": {"n_lost": 1, "n_old": 2, "n_new": 3, "first_keys": ["BTC-USD", "2024-01-01 00:00:00+00:00"]}}
    again = b2.ingest_coinbase(pages, state, root, units, _settings())
    assert again["publication"]["kept_previous"] and again["publication"]["reason"] == "history_lost"
    assert again["publication"]["shrunk"] == {} and again["publication"]["lost_keys"] == lost
    with pytest.raises(b2.PublishRefused, match="history_lost") as refused:  # 直接重建同样拒绝
        b2.build_pages(root, state, units, _parse(root))
    assert refused.value.info["shrunk"] == {} and refused.value.info["lost_keys"] == lost
    assert _rows(root) == {"BTC-USD.parquet": 2}
    state.close()


def _wrong_keys(frame: pl.DataFrame) -> pl.DataFrame:  # 行数不变、键全错（各不相同，免得先撞上「键重复」那一条）
    return frame.with_columns(pl.Series("key", [f"BTC-USD/wrong-{index}" for index in range(frame.height)]))


def _duplicate_key(frame: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([frame, frame.head(1)])


def _other_status(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.when(pl.col("key") == frame["key"][0]).then(pl.lit("failed", dtype=pl.String)).otherwise(pl.col("status")).alias("status"))


@pytest.mark.parametrize(
    "break_it, piece", [(_wrong_keys, "清单里有 2 个键不在状态库里"), (_duplicate_key, "清单键重复"), (_other_status, "逐键字段不同")],
    ids=["键全错", "键重复", "逐键状态不同"],
)
def test_b_check_raw_refuses_a_manifest_that_no_longer_matches_the_state(tmp_path: Path, break_it: Any, piece: str) -> None:
    """复验 B.3 的原例：清单行数不变、键全错——只读核对不能凭「清单条数 = 状态库条数」放行。"""
    units = _pages_of(2)
    root, state = _world_of(tmp_path, units)
    _landed(root, state, b2.ingest_coinbase(_Pages(units), state, root, units, _settings()))
    manifest = b2.manifest_dir(root) / "coinbase.parquet"
    break_it(pl.read_parquet(manifest)).write_parquet(manifest)
    before = _tree(root)
    check = b2.check_raw(root, units, st.read_snapshot(b2.state_path(root)), summary=_summary_of(root))
    assert not check.healthy and check.exit_code == 3 and any(piece in line for line in check.evidence), check.evidence
    assert _tree(root) == before
    state.close()


def test_b_check_raw_never_calls_a_plan_with_unresolved_failures_healthy(tmp_path: Path) -> None:
    """复验 B.2 的原例（正式计划 346 页 × 每页一行——入口只按正式计划核对）：一轮里有 1 个 failed 单元，按正式顺序写汇总、导清单——只读核对
    不得报通过。"""
    units = b2.coinbase_units()  # 入口按正式计划（346 页 × 每页一根）核对
    pages = _Rows({unit.url: [int(unit.start.timestamp())] for unit in units})
    pages.fail = {units[2].url}
    root, state = _world_of(tmp_path, units)
    _landed(root, state, b2.ingest_coinbase(pages, state, root, units, _settings()))
    before = _tree(root)
    code, text = _check(root.parent, "coinbase")
    assert code == 3 and "失败未解" in text and "结论：缺证" in text and _tree(root) == before
    assert "完整 345 / 真实无归档 0 / 失败 1 / 未下载 0" in text
    pages.fail = set()
    _landed(root, state, b2.ingest_coinbase(pages, state, root, units, _settings()))  # 补齐之后才是通过
    code, text = _check(root.parent, "coinbase")
    assert code == 0 and "结论：通过" in text and "完整 346 / 真实无归档 0 / 失败 0 / 未下载 0" in text
    state.close()


def test_b_check_raw_tells_a_real_missing_archive_from_a_failure_and_from_not_downloaded(tmp_path: Path) -> None:
    """真实无归档（missing）是确定结果、不碍健康；失败（failed）与未下载（未登记）都让核对不能判定全量健康。"""
    from test_phase22_fix_batch2 import _premium_world

    state, root, units, client, _ = _premium_world(tmp_path)  # AAA / BBB 在 2024-05、2024-06 都有，CCC 只在 2024-06；BBB 2024-06 桶里没有
    summary = b2.ingest_premium(client, state, root, units, _settings())
    b2.write_ingest_summary(root, {"premium": summary}, proxy_used=False)
    b2.export_manifests(root, state)
    known = state.ok_keys("binance_um_premium_1h")
    ok = [unit for unit in units if known[unit.key]["status"] == b2.STATUS_OK]
    missing = [unit for unit in units if known[unit.key]["status"] == b2.STATUS_MISSING]
    failed = [unit for unit in units if known[unit.key]["status"] == b2.STATUS_FAILED]
    assert (len(ok), len(missing), len(failed)) == (3, 1, 1)
    snapshot, summary = st.read_snapshot(b2.state_path(root)), _summary_of(root)
    check = b2.check_raw(root, units, snapshot, summary=summary)
    assert check.problems == () and check.exit_code == 3
    assert any("失败未解" in line and failed[0].key in line for line in check.evidence)  # 失败未解：不能判定全量健康
    assert not any(missing[0].key in line for line in check.evidence)  # 真实无归档（missing）是确定结果，不是缺证
    extra = b2.premium_units([("DDD/USDT:USDT", "2024-05")], {"DDD/USDT:USDT": "DDDUSDT"})
    check = b2.check_raw(root, [*units, *extra], snapshot, summary=summary)  # 计划里多一个状态库里没有记录的单元：未下载
    assert any("1 个计划单元未下载" in line and extra[0].key in line for line in check.evidence), check.evidence
    state.upsert("binance_um_premium_1h", [{"key": failed[0].key, "status": b2.STATUS_OK, "size": 10, "n_rows": 0, "sha256": "0" * 64}])
    b2.export_manifests(root, state)
    check = b2.check_raw(root, units, st.read_snapshot(b2.state_path(root)), summary=summary)  # 状态改成 ok、原始文件却不在：是核验出的不符
    assert check.exit_code == 1 and check.problems == ((failed[0].key, "原始文件不在"),)
    state.close()
