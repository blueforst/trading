"""Phase 22-FIX 返工 · 批 1（GLM 复验清单 01 / 02）：只读 ``--check-raw`` 与「失败不覆盖上版」的回归测试。

反例（复验清单，全部在本机复现过）：标为只读的 ``--check-raw`` 在状态库丢失时新建 SQLite、重写汇总与四份清单、建日志目录，核对 0 项却退出码 0；
补下载失败后重建仍照常发布，同名 Parquet 从 2 行缩到 1 行、乃至被整目录删掉。

全部用本地假下载器与故障注入，不触网；状态库只经 :func:`src.data_ext.state.read_snapshot` 的临时副本读取。
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from src.data_ext import batch2 as b2
from src.data_ext import state as st
from test_data_ext_batch2 import _settings

ROOT = Path(__file__).resolve().parents[1]
DATASET = b2.DATASET_OF["coinbase"]
UTC = timezone.utc


def _tree(root: Path) -> dict[str, tuple[int, str]]:
    """目录下全部文件的 相对路径 → (大小, SHA-256)：逐项比较「之前 / 之后」。"""
    out: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            blob = path.read_bytes()
            out[path.relative_to(root).as_posix()] = (len(blob), hashlib.sha256(blob).hexdigest())
    return out


class _Pages:
    """假的 Coinbase 客户端：每页 ``rows`` 根 K 线；``fail`` 里的 URL 一律报离线。"""

    def __init__(self, units: list[b2.Unit], fail: set[str] | None = None) -> None:
        self.fail = set(fail or ())
        self.bodies = {unit.url: json.dumps([[int(unit.start.timestamp()), 1.0, 2.0, 1.0, 2.0, 3.0]]).encode() for unit in units}  # 每页一根 K 线

    def get(self, url: str, **_: Any) -> bytes:
        if url in self.fail or url not in self.bodies:
            raise OSError("synthetic offline")
        return self.bodies[url]


def _landed_world(folder: Path, units: list[b2.Unit], pages: _Pages) -> tuple[Path, b2.StateStore, dict[str, Any]]:
    """一份落盘的世界：下载、重建、写汇总、导清单（与正式采集入口的落盘顺序一致）。"""
    root = folder / "batch2"
    state = b2.StateStore(b2.state_path(root))
    summary = b2.ingest_coinbase(pages, state, root, units, _settings())
    b2.write_ingest_summary(root, {"coinbase": summary}, proxy_used=False)
    b2.export_manifests(root, state)
    return root, state, summary


def _check(root: Path, *sources: str) -> tuple[int, str]:
    """真实 CLI 的只读核对（``--root`` 指向 data_ext 根目录）。"""
    from scripts.data_ext import ingest_batch2 as cli

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["--config", str(ROOT / "configs" / "data_ext.yaml"), "--root", str(root), "--sources", *sources, "--check-raw"])
    return code, out.getvalue()


@pytest.fixture(scope="module")
def healthy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """完整落盘的 Coinbase 世界（登记窗口的全部页），连接已关闭。"""
    folder = tmp_path_factory.mktemp("healthy")
    units = b2.coinbase_units()
    root, state, _ = _landed_world(folder, units, _Pages(units))
    state.close()
    return root


def _copy(root: Path, tmp_path: Path) -> Path:
    return shutil.copytree(root, tmp_path / "batch2")


N_UNITS = len(b2.coinbase_units())


def test_check_raw_cli_is_healthy_and_writes_nothing_on_an_intact_world(healthy: Path, tmp_path: Path) -> None:
    root = _copy(healthy, tmp_path)
    before = _tree(root)
    code, text = _check(root.parent, "coinbase")
    assert code == 0 and "结论：通过" in text and f"逐个核验 {N_UNITS} 个" in text
    assert _tree(root) == before and not (root / "_logs").exists()  # 一个文件都没新建、没改写；日志目录也没有建


def test_check_raw_cli_on_an_empty_disk_reports_missing_evidence_and_creates_nothing(tmp_path: Path) -> None:
    root = tmp_path / "nowhere" / "batch2"
    code, text = _check(root.parent, "coinbase")
    assert code == 3 and "状态库不在" in text and "结论：缺证" in text
    assert not root.parent.exists()


def test_check_raw_cli_reports_missing_evidence_when_the_state_db_is_lost(healthy: Path, tmp_path: Path) -> None:
    """复验清单 01 的原例：库丢了，汇总写着 complete、别的源还有清单记录——只核 Coinbase 也不能改写它们。"""
    root = _copy(healthy, tmp_path)
    (root / "_state.sqlite").unlink()
    summary = b2.summary_path(root)
    summary.write_text(json.dumps({"complete": True, "prior_tag": "fixture", "sources": {name: {"status": b2.COMPLETE} for name in b2.SOURCES}}))
    deribit = b2.manifest_dir(root) / "deribit.parquet"
    pl.DataFrame({"key": ["prior_record"], "status": ["ok"]}).write_parquet(deribit)
    before = _tree(root)
    code, text = _check(root.parent, "coinbase")
    assert code == 3 and "状态库不在" in text
    after = _tree(root)
    assert set(after) == set(before) and after == before  # 状态库没有被重建；汇总、Deribit 清单与其余清单逐字节不变
    assert json.loads(summary.read_text(encoding="utf-8"))["prior_tag"] == "fixture" and pl.read_parquet(deribit).height == 1


def test_check_raw_cli_reports_a_plan_that_no_longer_matches_the_records(tmp_path: Path) -> None:
    """部分状态：库里只登记了计划的一部分（首轮流到一半），核对必须报「计划与记录不符」。"""
    units = b2.coinbase_units()
    root, state, _ = _landed_world(tmp_path, units[:100], _Pages(units))
    state.close()
    before = _tree(root)
    code, text = _check(root.parent, "coinbase")
    assert code == 3 and "计划与记录不符" in text and "状态库 ok 100" in text and "结论：缺证" in text
    assert _tree(root) == before


def test_check_raw_cli_reports_a_damaged_raw_file_without_touching_it(healthy: Path, tmp_path: Path) -> None:
    root = _copy(healthy, tmp_path)
    raw = sorted((root / "raw" / DATASET).rglob("*.json"))[0]
    raw.write_bytes(raw.read_bytes()[:-5])  # 截短：大小对不上
    before = _tree(root)
    code, text = _check(root.parent, "coinbase")
    assert code == 1 and "不符 1 个" in text and f"{raw.parent.name}/{raw.stem}：大小" in text and "结论：未通过" in text
    assert _tree(root) == before  # 损坏的文件本身也没被改动


def test_the_read_only_snapshot_sees_records_left_in_the_wal_and_never_touches_the_original(tmp_path: Path) -> None:
    units = b2.coinbase_units(products=("BTC-USD",), start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 15, tzinfo=UTC))
    root = tmp_path / "batch2"
    state = b2.StateStore(b2.state_path(root))
    b2.ingest_coinbase(_Pages(units), state, root, units, _settings())
    assert (root / "_state.sqlite-wal").exists()  # 连接没关：最近的写入只在 WAL 里
    before = _tree(root)
    snapshot = st.read_snapshot(b2.state_path(root))
    assert set(snapshot.identity) >= {"db", "-wal"} and set(snapshot.records[DATASET]) == {unit.key for unit in units}
    assert _tree(root) == before  # 原库、WAL、原始页一个字节没变
    assert [path.name for path in tmp_path.iterdir()] == ["batch2"]  # 临时副本已经清掉
    state.close()


def test_an_empty_or_missing_state_db_is_missing_evidence_not_an_empty_check(tmp_path: Path) -> None:
    path = tmp_path / "_state.sqlite"
    with pytest.raises(st.StateMissing, match="不在"):
        st.read_snapshot(path)
    path.write_bytes(b"")
    with pytest.raises(st.StateMissing, match="空库"):
        st.read_snapshot(path)
    path.write_bytes(b"this is not a database at all")
    with pytest.raises(Exception) as caught:  # noqa: B017 - sqlite3.DatabaseError 的具体子类由实现决定
        st.read_snapshot(path)
    assert "DatabaseError" in type(caught.value).__name__
    check = b2.check_raw(tmp_path, [], st.StateSnapshot({}, {}), source="coinbase")  # 空计划：同样不能报健康
    assert not check.healthy and check.exit_code == 3 and check.n_checked == 0


# --------------------------------------------------------------------------------------
# 02 · 补下载失败 / 发布中断：上一版好数据始终完整可读
# --------------------------------------------------------------------------------------
def _btc(days: int = 15) -> list[b2.Unit]:
    return b2.coinbase_units(products=("BTC-USD",), start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, days, tzinfo=UTC))


def _eth() -> list[b2.Unit]:
    return b2.coinbase_units(products=("ETH-USD",), start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 15, tzinfo=UTC))


def _rows(root: Path) -> dict[str, int]:
    return b2._rows(b2.dataset_dir(root, DATASET))


def _parse(root: Path) -> Any:
    return lambda unit: b2.parse_coinbase_candles((root / unit.raw_rel).read_bytes(), unit.symbol)


def _world(folder: Path) -> tuple[Path, b2.StateStore, list[b2.Unit]]:
    """上一版（只有 BTC）已经发布，ETH 的两页已下载、还没重建。"""
    btc, eth = _btc(), _eth()
    root = folder / "batch2"
    state = b2.StateStore(b2.state_path(root))
    b2.ingest_coinbase(_Pages(btc), state, root, btc, _settings())
    b2.download_units(
        state, root, eth, b2.page_handler(_Pages(btc + eth), "coinbase", lambda unit, blob: b2.parse_coinbase_candles(blob, unit.symbol)),
        workers=1, min_free_gb=0, min_free_frac=0, log=lambda _: None,
    )
    return root, state, btc + eth


def _restarted(root: Path, expected: dict[str, int]) -> None:
    """「重启」：先按发布日志恢复，再读回——读到的只能是完整的一版。返工复验 A 起读回自己不修复、不删除：恢复与清理是两个独立的步骤，
    暂存区要等显式清理之后才不留旧版目录与半截。"""
    b2.recover_publication(root, DATASET)
    assert _rows(root) == expected and b2.load_batch2(root, DATASET)["product"].n_unique() == len(expected)
    assert b2.publication_state(root, DATASET)["readable"] is True
    b2.cleanup_publication(root, DATASET)
    assert b2.publication_state(root, DATASET)["status"] == "clean"
    area = b2.staging_area(root, DATASET)
    assert not area.exists() or not [path for path in area.iterdir() if path.name.startswith(("retired-", "build-"))]


def test_a_failed_refetch_keeps_the_previous_landing_and_records_it(tmp_path: Path) -> None:
    """复验清单 02 的原例：两页各一行，一页补取失败——状态如实是「已部分下载」，同名 Parquet 不能从 2 行缩成 1 行。"""
    units = _btc()
    assert len(units) == 2
    root = tmp_path / "batch2"
    state = b2.StateStore(b2.state_path(root))
    first = b2.ingest_coinbase(_Pages(units), state, root, units, _settings())
    assert first["publication"]["published"] and first["partial_download"] is False and first["download_retry_failed"] == 0
    assert _rows(root) == {"BTC-USD.parquet": 2}
    (root / units[0].raw_rel).unlink()  # 原始页丢失
    again = b2.ingest_coinbase(_Pages(units, fail={units[0].url}), state, root, units, _settings())
    assert (again["status"], again["n_ok"], again["n_failed"]) == (b2.PARTIAL, 1, 1)
    assert again["partial_download"] is True and again["download_retry_failed"] == 1 and again["download_retry_failed_keys"] == [units[0].key]
    assert again["raw_refetch"] == 1 and again["n_rows"] == 2 and again["publication"]["kept_previous"] is True
    assert again["publication"]["reason"] == "coverage_shrink" and again["publication"]["shrunk"] == {"BTC-USD.parquet": [2, 1]}
    assert _rows(root) == {"BTC-USD.parquet": 2}  # 正式目录还是上一版
    staged = root / again["publication"]["staged"]
    assert b2._rows(staged) == {"BTC-USD.parquet": 1} and staged.with_suffix(".json").exists()  # 部分成果留在独立的暂存目录
    assert b2.load_batch2(root, DATASET).height == 2 and b2.publication_state(root, DATASET)["status"] == "clean"
    assert b2.check_raw(root, units, st.read_snapshot(b2.state_path(root))).evidence  # 库里那条 failed 让只读核对报缺证，而不是健康
    state.close()


def test_a_refetch_failure_that_would_empty_the_dataset_refuses_to_publish(tmp_path: Path) -> None:
    """复验清单 02 的原例：唯一一页丢失、补取失败——重建从 1 个文件变成 0 个的那一步必须被拒绝。"""
    units = b2.coinbase_units(products=("BTC-USD",), start=datetime(2024, 1, 1, tzinfo=UTC), end=datetime(2024, 1, 1, tzinfo=UTC))
    root = tmp_path / "batch2"
    state = b2.StateStore(b2.state_path(root))
    b2.ingest_coinbase(_Pages(units), state, root, units, _settings())
    before = {path.name: path.read_bytes() for path in b2.dataset_dir(root, DATASET).glob("*.parquet")}
    assert len(before) == 1

    def offline(_: b2.Unit) -> Any:
        raise OSError("synthetic offline")

    (root / units[0].raw_rel).unlink()
    report: dict[str, Any] = {}
    results, _ = b2.download_units(state, root, units, offline, workers=1, min_free_gb=0, min_free_frac=0, log=lambda _: None, report=report)
    assert results[0].status == b2.STATUS_FAILED and state.ok_keys(DATASET)[units[0].key]["status"] == b2.STATUS_FAILED
    assert report["raw_refetch"] == [units[0].key]  # 这一次失败就是「重取失败」的记录点；之后它只是一条普通的 failed
    with pytest.raises(b2.PublishRefused, match="覆盖比上一版小") as refused:
        b2.build_pages(root, state, units, offline)
    assert refused.value.info["shrunk"] == {"BTC-USD.parquet": [1, None]}
    summary = b2.ingest_coinbase(_Pages(units, fail={units[0].url}), state, root, units, _settings())
    assert summary["status"] == b2.UNAVAILABLE and summary["publication"]["kept_previous"] and summary["download_retry_failed"] == 0
    assert {path.name: path.read_bytes() for path in b2.dataset_dir(root, DATASET).glob("*.parquet")} == before  # 两次都没动上一版
    _restarted(root, {"BTC-USD.parquet": 1})
    state.close()


class _Crash(BaseException):
    """模拟掉盘 / 断电：被测代码的 ``except BaseException`` 也拦不住的硬中断。"""


@pytest.mark.parametrize(
    "where, expected",
    [
        ("parse", {"BTC-USD.parquet": 2}), ("journal_prepared", {"BTC-USD.parquet": 2}), ("before_first_rename", {"BTC-USD.parquet": 2}),
        ("between_renames", {"BTC-USD.parquet": 2}), ("after_second_rename", {"BTC-USD.parquet": 2, "ETH-USD.parquet": 2}),
        ("before_cleanup", {"BTC-USD.parquet": 2, "ETH-USD.parquet": 2}), ("cleanup_fails", {"BTC-USD.parquet": 2, "ETH-USD.parquet": 2}),
    ],
)
def test_a_publish_interrupted_anywhere_leaves_a_complete_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, expected: dict[str, int]
) -> None:
    """解析、发布日志落盘、两次改名前后、清理旧版各中断一次：「重启」后读到的必须是完整的旧版或完整的新版。"""
    root, state, units = _world(tmp_path)
    target = b2.dataset_dir(root, DATASET)
    real_replace, real_rmtree, real_journal = os.replace, shutil.rmtree, b2._write_journal

    def replace(src: Any, dst: Any, *rest: Any) -> None:
        if (where == "before_first_rename" and Path(src) == target) or (where == "between_renames" and Path(dst) == target):
            raise _Crash
        real_replace(src, dst, *rest)

    def rmtree(path: Any, *rest: Any, **options: Any) -> None:
        if where == "before_first_rename":
            raise _Crash  # 回滚之后的清理也没来得及做
        if where == "before_cleanup" and Path(path).name.startswith("retired-") and Path(path).exists():
            raise _Crash
        if where == "cleanup_fails" and Path(path).name.startswith("retired-"):
            return None  # 旧版目录里有文件被占用：删不掉，但不算出错
        real_rmtree(path, *rest, **options)

    def journal(path: Any, record: Any) -> None:
        if (where == "journal_prepared" and record["state"] == "switching") or (where == "after_second_rename" and record["state"] == "committed"):
            raise _Crash
        real_journal(path, record)

    def parse(unit: b2.Unit) -> Any:
        if where == "parse" and unit.symbol == "ETH-USD":
            raise ValueError("解析抛错")
        return _parse(root)(unit)

    with monkeypatch.context() as patched:
        patched.setattr(b2.os, "replace", replace)
        patched.setattr(b2.shutil, "rmtree", rmtree)
        patched.setattr(b2, "_write_journal", journal)
        if where == "parse":
            with pytest.raises(ValueError, match="解析抛错"):
                b2.build_pages(root, state, units, parse)
        elif where == "cleanup_fails":
            b2.build_pages(root, state, units, parse)
            assert b2.publication_state(root, DATASET)["status"] == "interrupted"  # 新版已在位，旧版目录还没清掉
        else:
            with pytest.raises(_Crash):
                b2.build_pages(root, state, units, parse)
    _restarted(root, expected)
    state.close()


def test_a_publish_journal_that_cannot_place_the_crash_is_left_alone(tmp_path: Path) -> None:
    root = tmp_path / "batch2"
    b2.publish_journal(root, DATASET).parent.mkdir(parents=True)
    b2.publish_journal(root, DATASET).write_text(json.dumps({
        "state": "switching", "target": DATASET, "staging": f"{b2.STAGING_DIR}/{DATASET}/gone", "retired": f"{b2.STAGING_DIR}/{DATASET}/gone-too",
        "old": {"BTC-USD.parquet": 10}, "new": {"BTC-USD.parquet": 20},
    }))  # 三个目录都不在、哪一版都对不上：断在哪一步判不出
    with pytest.raises(RuntimeError, match="读取之前先恢复"):
        b2.load_batch2(root, DATASET)  # 读回不修复：只读闸门拒绝，候选副本一个都动不了
    assert b2.publication_state(root, DATASET)["status"] == "interrupted" and b2.publish_journal(root, DATASET).exists()
    with pytest.raises(RuntimeError, match="判不出"):
        b2.recover_publication(root, DATASET)  # 显式恢复也判不出断在哪一步：同样不动任何目录
    assert b2.publish_journal(root, DATASET).exists()


def test_a_build_whose_file_set_differs_from_the_plan_is_not_published(tmp_path: Path) -> None:
    root, state, units = _world(tmp_path)
    before = _rows(root)

    def write(staging: Path) -> tuple[int, None, None]:
        b2.write_parquet_atomic(pl.DataFrame({"a": [1]}), staging / "BTC-USD.parquet")  # 少写了 ETH
        return 1, None, None

    with pytest.raises(RuntimeError, match="预期 2 个.*放弃发布"):
        b2._rebuild(root, DATASET, {"BTC-USD.parquet", "ETH-USD.parquet"}, write)
    assert _rows(root) == before
    area = b2.staging_area(root, DATASET)
    assert not area.exists() or not list(area.glob("build-*"))
    state.close()


def test_a_landing_from_before_this_fix_is_kept_and_its_coverage_is_read_from_disk(tmp_path: Path) -> None:
    """返工之前落的盘没有发布日志：覆盖范围直接读正式目录，同样受「不缩减」保护。"""
    root, state, units = _world(tmp_path)
    assert b2.publish_journal(root, DATASET).exists()  # 上一版是带日志发布的
    b2.publish_journal(root, DATASET).unlink()  # 摆成返工之前的落盘形态
    b2.recover_publication(root, DATASET)
    assert b2._current_rows(root, DATASET) == {"BTC-USD.parquet": 2}
    for unit in units:
        (root / unit.raw_rel).unlink()
    state.upsert(DATASET, [{"key": unit.key, "status": b2.STATUS_FAILED, "error": "synthetic"} for unit in units])
    with pytest.raises(b2.PublishRefused):
        b2.build_pages(root, state, units, _parse(root))
    assert _rows(root) == {"BTC-USD.parquet": 2}
    # 第三轮独立验收：没有发布日志、状态库里又没有一个 ok 的单元时，正式目录无从核对——不再「目录在位就是 clean」，而是 unregistered 且不可读（缺证）
    after = b2.publication_state(root, DATASET)
    assert after["status"] == "unregistered" and not after["readable"] and "没有 ok 的单元" in after["problem"], after
    state.close()
