"""Phase 22-FIX 第三轮独立验收 · P0：清理和恢复必须先核实正式版本；读取、采集退出码和发布结果要一致。

反例（任务书第 2、3 节，全部在本机于基线 ``603b808`` 上复现过，见 ``docs/PHASE22FIX_REWORK3_RECORD.md``）：

* A1：正式目录是空壳、发布日志丢失、暂存区留着唯一的完整旧版——``interrupted`` 与 ``settled=True`` 同时成立，``--cleanup-publication`` 把唯一
  完整旧版删掉、退出码 0、提示「正式目录完整在位」，随后读回报 ``FileNotFoundError``；
* A2：正式目录里的 BTC 文件被换成同字节数的无效内容——清理照样删旧版、退出码 0，读回报 ``ComputeError``，``--check-raw`` 仍是 0；
* A3：时间键整体平移一小时、行数不变的副本放进旧版目录——恢复判 ``restored_orphan``，两条原始时间键全部不见；
* B1：正式目录少一个标的（状态 ``modified``）却 ``readable=True``，读回无异常返回 173 行；
* B2：下载 346 / 失败 0、发布被拒（``history_lost``）、上一版保住——采集退出码 0，汇总写「已完整下载并验证」。

修后：发布日志带逐文件内容证据（大小 / SHA-256 / 行数 / 唯一键摘要），恢复、清理、提交后的自动删除只认证据；没有日志可循时读回闸门比状态库
登记的成功范围，恢复旧版副本比可信原始页应当落成的内容；每源一把发布锁；四个判断（原始文件有效 / 计划完成 / 已发布 / 可研究）分开记，
发布被拒即退出码 1。全部用本地假下载器与故障注入，不触网；连续两次失败前后逐项比对候选的相对路径、大小与内容摘要。
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from scripts.data_ext import ingest_batch2 as cli
from src.data_ext import batch2 as b2
from src.data_ext.config import load_data_ext_config
from test_data_ext_batch2 import _settings
from test_phase22_fix_rework2_batch2 import _Rows, _moved_aside, _pages_of, _summary_of, _tree, _world_of

ROOT = Path(__file__).resolve().parents[1]
DATASET = b2.DATASET_OF["coinbase"]
CONFIG = ROOT / "configs" / "data_ext.yaml"
CLEANUP = ["--sources", "coinbase", "--cleanup-publication"]
RECOVER = ["--sources", "coinbase", "--recover-publication"]
INGEST = ["--sources", "coinbase"]
CHECK_PUBLICATION = ["--sources", "coinbase", "--check-publication"]


class _Plan:
    """任务书「共同准备」里的假下载：``coinbase_units()`` 的计划，每页一根 K 线（时间为该页起点，OHLCV = 1、2、1、2、3）。"""

    def __init__(self, units: list[b2.Unit]) -> None:
        self.units = units
        self.rows: dict[str, list[int]] = {unit.url: [int(unit.start.timestamp())] for unit in units}
        self.fail: set[str] = set()

    def get(self, url: str, **_: Any) -> bytes:
        if url in self.fail or url not in self.rows:
            raise OSError("synthetic offline")
        return json.dumps([[stamp, 1.0, 2.0, 1.0, 2.0, 3.0] for stamp in self.rows[url]]).encode()


def _run(folder: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str], pages: _Plan | None = None) -> tuple[int, str]:
    """真实 CLI：只替换配置（根目录、磁盘余量）与网络客户端。"""
    out = io.StringIO()
    cfg = load_data_ext_config(CONFIG, root=folder / "data_ext")
    with monkeypatch.context() as patched:
        patched.setattr(cli, "make_config", lambda args: replace(cfg, min_free_gb=0.0, min_free_frac=0.0))
        patched.setattr(cli, "make_batch2_client", lambda config: pages)
        with contextlib.redirect_stdout(out):
            code = cli.main(arguments)
    return code, out.getvalue()


def _world_of_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, units: list[b2.Unit] | None = None) -> tuple[Path, _Plan]:
    """按任务书的共同准备落盘：完整计划（缺省 346 页）经真实 CLI 下载、重建、写汇总、导清单。"""
    pages = _Plan(units or b2.coinbase_units())
    code, text = _run(tmp_path, monkeypatch, INGEST, pages)
    assert code == 0, text
    return tmp_path / "data_ext" / "batch2", pages


def _state(root: Path) -> dict[str, Any]:
    state = b2.publication_state(root, DATASET)
    return {key: state[key] for key in ("status", "readable", "settled", "leftovers")}


def _scene(root: Path) -> dict[str, tuple[int, str]]:
    """Batch 2 根目录下每一个 Parquet（正式目录、暂存区里的候选、清单）的 相对路径 → (大小, SHA-256)。"""
    return {name: facts for name, facts in _tree(root).items() if name.endswith(".parquet")}


def _keep_retired(monkeypatch: pytest.MonkeyPatch) -> None:
    """让提交之后的自动删除删不掉旧版目录（旧版留在暂存区）。"""
    real = shutil.rmtree
    monkeypatch.setattr(b2.shutil, "rmtree", lambda path, *a, **k: None if Path(path).name.startswith("retired-") else real(path, *a, **k))


def _second_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pages: _Plan) -> Path:
    """再发布一次（内容相同），旧版留在暂存区：返回这个 ``retired-*``。补丁只在这两次发布期间生效。"""
    with monkeypatch.context() as patched:
        _keep_retired(patched)
        code, text = _run(tmp_path, patched, INGEST, pages)
    assert code == 0, text
    retired = sorted(b2.staging_area(tmp_path / "data_ext" / "batch2", DATASET).glob("retired-*"))
    assert len(retired) == 1, retired
    return retired[0]


def _digests(folder: Path) -> dict[str, str]:
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.rglob("*.parquet"))}


# --------------------------------------------------------------------------------------
# A1 / A2 · 清理必须先核实正式版本
# --------------------------------------------------------------------------------------
def test_a1_cleanup_keeps_the_only_complete_old_copy_when_the_formal_dir_is_an_empty_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = _world_of_plan(tmp_path, monkeypatch)
    formal, area = b2.dataset_dir(root, DATASET), b2.staging_area(root, DATASET)
    shutil.copytree(formal, area / "retired-example")
    b2.publish_journal(root, DATASET).unlink()
    for path in formal.glob("*.parquet"):
        path.unlink()
    old = _digests(area / "retired-example")
    assert len(old) == 2 and _state(root) == {"status": "interrupted", "readable": False, "settled": False, "leftovers": ["retired-example"]}
    for _ in range(2):  # 连续两次：非零退出、保留现场、提示不再说「正式目录完整在位」
        before = _scene(root)
        code, text = _run(tmp_path, monkeypatch, CLEANUP)
        assert code == 3 and "'removed': []" in text and "'kept': ['retired-example']" in text and "退出码 3" in text, text
        assert "正式目录不是一份验证过的完整版本" in text and "正式目录完整在位" not in text
        assert _scene(root) == before
        with pytest.raises(b2.PublicationInterrupted, match="retired-example"):
            b2.load_batch2(root, DATASET)
        assert _scene(root) == before
    assert _digests(area / "retired-example") == old and not list(formal.glob("*.parquet"))
    assert _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 3


def test_a2_cleanup_recognises_a_same_size_corruption_of_the_formal_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    retired = _second_publish(tmp_path, monkeypatch, pages)
    btc = b2.dataset_dir(root, DATASET) / "BTC-USD.parquet"
    good, size = btc.read_bytes(), btc.stat().st_size
    btc.write_bytes(bytes(size))
    assert btc.stat().st_size == size
    for _ in range(2):
        before = _scene(root)
        code, text = _run(tmp_path, monkeypatch, CLEANUP)
        assert code == 3 and "'removed': []" in text and "内容不同" in text and _scene(root) == before, text
    assert retired.exists() and _digests(retired)["BTC-USD.parquet"] == hashlib.sha256(good).hexdigest()
    assert _run(tmp_path, monkeypatch, ["--sources", "coinbase", "--check-raw"])[0] == 3  # 基线是 0
    assert _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 3
    code, text = _run(tmp_path, monkeypatch, RECOVER)  # 原始页本身完好：恢复把验证过的上一版换回去，损坏的目录挪开、不删
    assert code == 0 and btc.read_bytes() == good, text
    assert b2.load_batch2(root, DATASET)["product"].n_unique() == 2 and _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 0
    assert len(list(b2.staging_area(root, DATASET).glob("damaged-*"))) == 1
# --------------------------------------------------------------------------------------
# A3 · 没有发布日志的旧版副本：只认可信原始页应当落成的内容
# --------------------------------------------------------------------------------------
def _shifted(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        (pl.col("open_time") + timedelta(hours=1)).alias("open_time"), (pl.col("close_time") + timedelta(hours=1)).alias("close_time"),
        (pl.col("available_time") + timedelta(hours=1)).alias("available_time"),
    )


def test_a3_recovery_does_not_pick_a_copy_whose_time_keys_were_shifted(tmp_path: Path) -> None:
    units = _pages_of(2)
    pages = _Rows({unit.url: [int(unit.start.timestamp())] for unit in units})
    root, state = _world_of(tmp_path, units)
    b2.ingest_coinbase(pages, state, root, units, _settings())
    state.close()
    formal = b2.dataset_dir(root, DATASET)
    original = pl.read_parquet(formal / "BTC-USD.parquet")
    aside = _moved_aside(root)  # 正式目录挪进暂存区当旧版，再把里面换成「同名文件、同样行数、时间键各平移一小时」的候选
    shifted = _shifted(original)
    shifted.write_parquet(aside / "BTC-USD.parquet")
    candidate = (aside / "BTC-USD.parquet").read_bytes()
    b2.publish_journal(root, DATASET).unlink()
    assert shifted.height == original.height and [str(stamp) for stamp in shifted["open_time"]] != [str(stamp) for stamp in original["open_time"]]
    for _ in range(2):
        before = _tree(root)
        with pytest.raises(RuntimeError, match="确认不了唯一完整的副本.*键的取值不同.*不动任何目录"):
            b2.recover_publication(root, DATASET)
        assert _tree(root) == before
        with pytest.raises(b2.PublicationInterrupted):
            b2.load_batch2(root, DATASET)
        assert _tree(root) == before
    assert not formal.exists() and (aside / "BTC-USD.parquet").read_bytes() == candidate
    b2.write_parquet_atomic(original, aside / "BTC-USD.parquet")  # 对照：键与可信原始页一致的副本才被换回，并连同内容证据一起登记
    outcome = b2.recover_publication(root, DATASET)
    assert outcome["action"] == "restored_orphan" and outcome["basis"] == "raw" and not aside.exists()
    assert [str(stamp) for stamp in b2.load_batch2(root, DATASET)["open_time"]] == [str(stamp) for stamp in original["open_time"]]
    record = json.loads(b2.publish_journal(root, DATASET).read_text(encoding="utf-8"))
    assert record["state"] == "committed" and b2._evidenced(record) and record["recovery"].startswith("restored_orphan")
    assert record["new_evidence"]["BTC-USD.parquet"] == {**b2._frame_facts(original, DATASET), "size": (formal / "BTC-USD.parquet").stat().st_size,
                                                          "sha256": hashlib.sha256((formal / "BTC-USD.parquet").read_bytes()).hexdigest()}


# --------------------------------------------------------------------------------------
# B1 / B2 · 读取、采集退出码和发布结果要一致
# --------------------------------------------------------------------------------------
def test_b1_read_refuses_by_default_when_a_symbol_is_missing_from_the_formal_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    (b2.dataset_dir(root, DATASET) / "BTC-USD.parquet").unlink()
    assert _state(root) == {"status": "modified", "readable": False, "settled": False, "leftovers": []}
    with pytest.raises(b2.PublicationInterrupted, match="modified"):
        b2.load_batch2(root, DATASET)
    with pytest.raises(b2.PublicationInterrupted):  # 显式要上一版也没有：提交之后旧版已按证据删掉，没有副本可读
        b2.load_batch2(root, DATASET, previous=True)
    assert _run(tmp_path, monkeypatch, ["--sources", "coinbase", "--check-raw"])[0] == 3
    assert _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 3
    assert _run(tmp_path, monkeypatch, INGEST, pages)[0] == 0  # 再采集一次把缺的标的补回来：发布成功，两样都在
    frame = b2.load_batch2(root, DATASET)
    assert frame.height == 346 and frame["product"].n_unique() == 2 and _state(root)["status"] == "clean"


def test_read_can_explicitly_fall_back_to_a_verified_previous_copy_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    retired = _second_publish(tmp_path, monkeypatch, pages)
    built_at = json.loads(b2.publish_journal(root, DATASET).read_text(encoding="utf-8"))["built_at"]
    (b2.dataset_dir(root, DATASET) / "BTC-USD.parquet").unlink()
    with pytest.raises(b2.PublicationInterrupted, match="previous=True"):
        b2.load_batch2(root, DATASET)
    frame, provenance = b2.read_batch2(root, DATASET, previous=True)  # 显式要求：读经过验证的上一版，来源说明记下版本与回退原因
    assert frame.height == 346 and provenance["source"] == "previous" and provenance["version"] == {"retired": retired.name, "replaced_at": built_at}
    assert provenance["fallback_reason"].startswith("modified：") and provenance["publication"]["status"] == "modified"
    blob = (retired / "BTC-USD.parquet").read_bytes()
    (retired / "BTC-USD.parquet").write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))  # 副本被改过一个比特（大小不变）：不再是「验证过的上一版」
    with pytest.raises(b2.PublicationInterrupted, match="内容相同的副本"):
        b2.read_batch2(root, DATASET, previous=True)
    (retired / "BTC-USD.parquet").write_bytes(blob)
    assert _run(tmp_path, monkeypatch, RECOVER)[0] == 0  # 恢复把验证过的上一版换回正式目录并重新登记
    frame, provenance = b2.read_batch2(root, DATASET)
    assert provenance["source"] == "formal" and provenance["fallback_reason"] is None and frame.height == 346


def test_b2_a_refused_publication_exits_non_zero_and_the_summary_does_not_call_the_new_version_usable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    first = pages.units[0]
    assert first.symbol == "BTC-USD" and len(pages.units) == 346
    (root / first.raw_rel).unlink()
    pages.rows[first.url] = [int(first.start.timestamp()) + 3600]  # 补取成功，但返回同一页起点后一小时的有效 K 线：旧键消失
    code, text = _run(tmp_path, monkeypatch, INGEST, pages)
    assert code == 1 and "本轮重建没有发布" in text and "退出码 1" in text, text  # 基线是退出码 0
    source = _summary_of(root)["sources"]["coinbase"]
    assert (source["status"], source["n_ok"], source["n_failed"]) == (b2.COMPLETE, 346, 0)
    assert (source["raw_valid"], source["plan_complete"], source["published"], source["researchable"], source["version"]) == (True, True, False, True, "previous")
    assert _summary_of(root)["usable"] is False and source["publication"]["reason"] == "history_lost"
    assert "原始文件有效 True / 下载计划完成 True / 这一轮已发布 False / 正式目录当前可研究 True" in text
    landed = b2.load_batch2(root, DATASET)  # 在位的是完整的上一版
    assert landed.height == 346 and str(landed["open_time"].min()) == "2020-07-01 00:00:00+00:00"
    assert _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 0
    (root / first.raw_rel).unlink()
    pages.rows[first.url] = [int(first.start.timestamp()), int(first.start.timestamp()) + 3600]  # 补回原键、保留新增键：成功发布
    code, text = _run(tmp_path, monkeypatch, INGEST, pages)
    assert code == 0, text
    source = _summary_of(root)["sources"]["coinbase"]
    assert (source["published"], source["version"], source["n_rows"]) == (True, "current", 347)
    btc_keys = [str(stamp) for stamp in b2.load_batch2(root, DATASET).filter(pl.col("product") == "BTC-USD")["open_time"][:2]]
    assert btc_keys == ["2020-07-01 00:00:00+00:00", "2020-07-01 01:00:00+00:00"]
    area = b2.staging_area(root, DATASET)
    assert len([path for path in area.glob("refused-*") if path.is_dir()]) == 1 and len(list(area.glob("refused-*.json"))) == 1  # 被拒绝的重建留到显式清理
    code, text = _run(tmp_path, monkeypatch, CLEANUP)
    assert code == 0 and not list(area.iterdir()), text
    assert _run(tmp_path, monkeypatch, ["--sources", "coinbase", "--check-raw"])[0] == 0


def test_cleanup_has_a_positive_case_and_reports_only_what_it_really_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    retired = _second_publish(tmp_path, monkeypatch, pages)
    _keep_retired(monkeypatch)  # 旧版目录里的文件被占用：删不掉
    code, text = _run(tmp_path, monkeypatch, CLEANUP)
    assert code == 3 and "'removed': []" in text and "'kept': ['%s']" % retired.name in text and "删除之后目录还在" in text, text
    assert retired.exists()
    monkeypatch.undo()
    code, text = _run(tmp_path, monkeypatch, CLEANUP)
    assert code == 0 and f"'removed': ['{retired.name}']" in text and "依据 journal" in text and not retired.exists(), text
    (b2.staging_area(root, DATASET) / "notes").mkdir()  # 不认识的条目：一律留着、如实报退出码 3
    code, text = _run(tmp_path, monkeypatch, CLEANUP)
    assert code == 3 and "'kept': ['notes']" in text and (b2.staging_area(root, DATASET) / "notes").exists()


# --------------------------------------------------------------------------------------
# 发布证据、发布锁、两处自动删除、返工之前的落盘形态
# --------------------------------------------------------------------------------------
def test_the_publish_journal_carries_per_file_content_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = _world_of_plan(tmp_path, monkeypatch)
    formal = b2.dataset_dir(root, DATASET)
    record = json.loads(b2.publish_journal(root, DATASET).read_text(encoding="utf-8"))
    assert record["format"] == b2.PUBLISH_FORMAT == 2 and record["state"] == "committed" and record["old"] is None
    assert record["cleanup"] == {"removed": [], "kept": [], "error": "", "note": "没有旧版目录可删"}
    assert sorted(record["new_evidence"]) == ["BTC-USD.parquet", "ETH-USD.parquet"] == sorted(path.name for path in formal.glob("*.parquet"))
    for rel, fact in record["new_evidence"].items():  # 字节身份与业务覆盖都登记了，且与盘上的文件逐项相同
        blob = (formal / rel).read_bytes()
        frame = pl.read_parquet(formal / rel)
        lines = "\n".join(f"{frame['product'][0]}|{int(stamp.timestamp() * 1000)}" for stamp in sorted(frame["open_time"].to_list()))
        assert (fact["size"], fact["sha256"]) == (len(blob), hashlib.sha256(blob).hexdigest())
        assert (fact["n_rows"], fact["n_keys"], fact["keys_sha256"]) == (173, 173, hashlib.sha256(lines.encode()).hexdigest())
    assert b2.verify_formal(root, DATASET) | {"evidence": None} == {
        "verified": True, "basis": "journal", "detail": "", "version": record["published_at"], "in_flight": False, "evidence": None,
    }


def test_another_process_holding_the_publication_lock_means_nothing_is_touched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    retired = _second_publish(tmp_path, monkeypatch, pages)

    def busy(handle: int) -> None:
        raise OSError(13, "synthetic: the lock is held elsewhere")

    monkeypatch.setattr(b2, "_lock_byte", busy)
    before = _scene(root)
    with pytest.raises(b2.PublicationBusy, match="一个目录都不动"):
        b2.recover_publication(root, DATASET)
    state = b2.StateStore(b2.state_path(root))
    with pytest.raises(b2.PublicationBusy):
        b2.build_pages(root, state, pages.units, lambda unit: b2.parse_coinbase_candles((root / unit.raw_rel).read_bytes(), unit.symbol))
    state.close()
    outcome = b2.cleanup_publication(root, DATASET)
    assert outcome["removed"] == [] and outcome["kept"] == [retired.name] and "另一个进程" in outcome["refused"][0]
    assert _scene(root) == before and retired.exists()
    assert _run(tmp_path, monkeypatch, CLEANUP)[0] == 3 and _run(tmp_path, monkeypatch, RECOVER)[0] == 3
    assert "另一个进程" in _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[1] and _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 3
    assert b2.lock_busy(root, DATASET) is True and _scene(root) == before
    monkeypatch.undo()
    assert b2.lock_busy(root, DATASET) is False and _scene(root) == before  # 探锁只读：不新建、不改写任何文件
    assert _run(tmp_path, monkeypatch, RECOVER)[0] == 0 and _run(tmp_path, monkeypatch, CLEANUP)[0] == 0 and not retired.exists()


def test_a_journal_stuck_mid_publication_is_not_a_verified_version_until_recovered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = _world_of_plan(tmp_path, monkeypatch)
    journal = b2.publish_journal(root, DATASET)
    record = json.loads(journal.read_text(encoding="utf-8"))
    record["state"] = "switching"  # 第二次改名其实已经完成、日志还停在半途（掉盘后的形态）
    b2._write_journal(journal, record)
    assert _state(root) == {"status": "interrupted", "readable": True, "settled": False, "leftovers": []}
    code, text = _run(tmp_path, monkeypatch, CHECK_PUBLICATION)
    assert code == 3 and "发布停在半途" in text
    code, text = _run(tmp_path, monkeypatch, CLEANUP)
    assert code == 3 and "先 --recover-publication" in text
    code, text = _run(tmp_path, monkeypatch, RECOVER)
    assert code == 0 and "'action': 'kept_new'" in text, text
    assert _state(root)["status"] == "clean" and _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 0


def test_the_two_automatic_deletions_only_remove_what_the_evidence_covers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, pages = _world_of_plan(tmp_path, monkeypatch)
    area, target = b2.staging_area(root, DATASET), b2.dataset_dir(root, DATASET)
    stale, refused = area / "build-stale", area / "refused-old"
    (stale / "part").mkdir(parents=True)
    (stale / "part" / "BTC-USD.parquet").write_bytes(b"half-written")
    refused.mkdir()
    (refused / "BTC-USD.parquet").write_bytes(b"refused earlier")
    assert _run(tmp_path, monkeypatch, INGEST, pages)[0] == 0  # 重建开始：上次崩溃留下的 build-* 被清掉；refused-* 不动
    assert not stale.exists() and refused.exists()
    retired = _second_publish(tmp_path, monkeypatch, pages)
    record = json.loads(b2.publish_journal(root, DATASET).read_text(encoding="utf-8"))
    good_target, good_retired = (target / "BTC-USD.parquet").read_bytes(), (retired / "BTC-USD.parquet").read_bytes()
    flip = lambda blob: blob[:-1] + bytes([blob[-1] ^ 1])  # noqa: E731 - 大小不变、内容变了一个比特
    (retired / "BTC-USD.parquet").write_bytes(flip(good_retired))
    outcome = b2._discard_retired(root, DATASET, target, retired, record)
    assert outcome["removed"] == [] and outcome["kept"] == [retired.name] and "旧版目录和发布日志登记的内容证据对不上" in outcome["error"]
    (retired / "BTC-USD.parquet").write_bytes(good_retired)
    (target / "BTC-USD.parquet").write_bytes(flip(good_target))
    outcome = b2._discard_retired(root, DATASET, target, retired, record)
    assert outcome["removed"] == [] and "正式目录和发布日志登记的内容证据对不上" in outcome["error"]
    (target / "BTC-USD.parquet").write_bytes(good_target)
    with monkeypatch.context() as patched:
        patched.setattr(b2, "_remove", lambda path: (_ for _ in ()).throw(OSError(32, "synthetic: file in use")))
        outcome = b2._discard_retired(root, DATASET, target, retired, record)
    assert outcome["removed"] == [] and outcome["kept"] == [retired.name] and "file in use" in outcome["error"] and retired.exists()
    assert b2._discard_retired(root, DATASET, target, retired, record) == {"removed": [retired.name], "kept": [], "error": ""} and not retired.exists()


def test_a_landing_without_a_journal_is_readable_only_while_it_matches_the_registered_success_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = _world_of_plan(tmp_path, monkeypatch)
    b2.publish_journal(root, DATASET).unlink()  # 摆成返工之前落的盘（真盘现在就是这个形态：没有发布日志）
    assert _state(root) == {"status": "unregistered", "readable": True, "settled": True, "leftovers": []}
    before = _tree(root)
    code, text = _run(tmp_path, monkeypatch, CHECK_PUBLICATION)
    assert code == 0 and "可信原始页" in text and _tree(root) == before  # 只读：没有新建或改写任何文件
    code, text = _run(tmp_path, monkeypatch, ["--sources", "coinbase", "--check-raw"])
    assert code == 0 and "不证明正式目录" in text and _tree(root) == before
    (b2.dataset_dir(root, DATASET) / "ETH-USD.parquet").unlink()
    assert _state(root) == {"status": "unregistered", "readable": False, "settled": False, "leftovers": []}
    with pytest.raises(b2.PublicationInterrupted, match="文件集合"):
        b2.load_batch2(root, DATASET)
    assert _run(tmp_path, monkeypatch, CHECK_PUBLICATION)[0] == 3 and _run(tmp_path, monkeypatch, ["--sources", "coinbase", "--check-raw"])[0] == 3
    assert _run(tmp_path, monkeypatch, CLEANUP)[0] == 3

