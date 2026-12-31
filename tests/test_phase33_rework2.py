"""阶段三十三二次退回返工（docs/PHASE33_REWORK_TICKET_V2.md）· 真实入口 + 故障注入用例。

每一项都先在返工前的代码 ``55c73bf``（= ``7f13da1`` 的代码）上取失败签名，再在修后代码上通过（``outputs/_p33_rework2/old_code_signature.log``）：

* **V2-P0-1** 真实 ``run_indep_ai`` 入口（非 ``smoke_`` 运行名、最小合成面板落成按月分区、``fold_cache: true``、3 组 × 3 种子）真实训练到首折并落盘、
  再断点续跑——单进程与多进程（``workers > 1``）都覆盖；3 组分别 ``AAA / BBB / CCC``、全部缺 ``fingerprint`` / 空串 / 非字符串 → ``RuntimeError``；
  测试替身不再用 ``*extra`` 吞参数。
* **V2-P0-2** 退化核对绑定输入 SHA-256、完整列集合、空目录首次启动先建核对格再放行。
* **V2-P0-3** 逐位对账记录：双空载荷 / 缺耗时 → ``INCOMPLETE``、FAIL-CLOSED、不打印成功字样、不覆写旧记录。
* **V2-P0-4** ``compare_p33`` 按登记方案读取每格必需的资金档 / 费率档 / 组 / 时点；矩阵键与内容互换拒绝出报告。
* **V2-P1-1 ~ P1-4** 明细清单进生成依据、恢复持锁核验；预测相关键集对称 + 并列平均秩；``compare_p32`` 完整必需清单 + 报告双文件一致发布；
  资不抵债不污染 ``original``、不靠幸存组判胜。
* **第三节** 修订 5 的两种单位对照表、``_held_at`` 的数量容差、SUMMARY 的订正文案。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from scripts import compare_phase33 as entry33
from scripts import run_phase32_cells as r32
from scripts import run_phase32_fast_fit_record as ffr
from src.config import REPO_ROOT
from src.data.synthetic import make_synthetic_panel
from src.indep_ai import backtester as bt
from src.indep_ai import cells as ce
from src.indep_ai import eval_common as ec
from src.indep_ai import pipeline as ai
from src.joint import compare_p32 as cp
from src.joint import compare_p33 as cp33
from src.joint import p32fix
from src.joint import quad_pillar as qp
from tests import test_phase10_ai_r15 as T10
from tests.p33_synthetic import SMALL_BOOT, registered_continuous_summary, registered_t2_summary, synthetic_matrix, synthetic_p33_root

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
SEEDS = list(range(1, 10))
GROUPS_OF = {seed: f"g{(seed - 1) // 3 + 1}" for seed in SEEDS}
RUN_NAME = "t33rework2_foldcache"
FINGERPRINT_ERROR = r"fingerprint|指纹"


# ======================================================================================
# 公用：合成面板落成按月分区、真实入口的配置
# ======================================================================================
def _write_panel(folder: Path, panel: pl.DataFrame) -> None:
    """把 ``make_synthetic_panel`` 的长表面板写成 ``read_panel`` 认的按月分区（``year=*/month=*/data.parquet``）。"""
    months = panel.select(pl.col("timestamp").dt.year().alias("y"), pl.col("timestamp").dt.month().alias("m")).unique().sort(["y", "m"])
    for year, month in months.iter_rows():
        part = panel.filter((pl.col("timestamp").dt.year() == year) & (pl.col("timestamp").dt.month() == month))
        target = folder / f"year={year}" / f"month={month:02d}"
        target.mkdir(parents=True, exist_ok=True)
        part.write_parquet(target / "data.parquet")


@pytest.fixture(scope="session")
def panel_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("panel") / "panel"
    _write_panel(folder, make_synthetic_panel(**ai.SMOKE_PANEL))
    return folder


def _cfg(root: Path, panel: Path, *, run_name: str = RUN_NAME) -> dict[str, Any]:
    """阶段九 B1 岭回归的配置换成：合成面板、冒烟的短日历（非冒烟入口：运行名不带 ``smoke_``）、3 组 × 3 种子、开折缓存。"""
    return T10.redirected(
        AI_DIR / "p9_ai_b1_ridge.yaml", root,
        run={"name": run_name, "seeds": list(SEEDS), "ensemble_groups": [SEEDS[0:3], SEEDS[3:6], SEEDS[6:9]], "fold_cache": True},
        data={"panel_dir": str(panel), "start": ai.SMOKE_START.isoformat(), "end": ai.SMOKE_OOS_END.isoformat(), "sealed_from": "2024-09-20T00:00:00+00:00"},
        folds={"fit_start": ai.SMOKE_FIT_START.isoformat(), "oos_start": ai.SMOKE_OOS_START.isoformat(), "oos_end": ai.SMOKE_OOS_END.isoformat(),
               "test_months": 1, "n_folds": 2, "val_days": 10},
    )


def _strip(value: Any) -> Any:
    """去掉计时 / 进程内存字段后的深拷贝（续跑命中的折不训练，``seconds`` 必然不同；子进程的 ``peak_rss_mb`` 随进程而异）。"""
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items()
                if key not in ("seconds", "elapsed_sec", "created_at", "build_seconds", "wall", "timing", "peak_rss_mb", "peak_gpu_mb")}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    return value


def _markers(root: Path, run_name: str = RUN_NAME) -> list[Path]:
    return sorted((root / "outputs" / run_name / ai.FOLD_CACHE_DIR).glob("*.npz"))


def _members_of(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """汇总 ``ensemble.groups[*].members`` 里的全部成员登记（集成路径把 ``fold_cache`` 登记随成员落盘）。"""
    return [member for group in summary["ensemble"]["groups"] for member in group["members"]]


def _fingerprints(summary: dict[str, Any]) -> dict[int, str]:
    """汇总里每个成员登记的 ``fold_cache.fingerprint``。"""
    return {int(member["seed"]): member["fold_cache"]["fingerprint"] for member in _members_of(summary)}


def _hits(summary: dict[str, Any]) -> tuple[int, int]:
    hits = trained = 0
    for member in _members_of(summary):
        hits += int(member["fold_cache"]["hits"])
        trained += int(member["fold_cache"]["trained"])
    return hits, trained


@pytest.fixture(scope="module")
def single_process(tmp_path_factory: pytest.TempPathFactory, panel_dir: Path) -> dict[str, Any]:
    """单进程真实入口：首跑（全部训练）+ 续跑（全部命中）；两次的账本读数逐位相同。"""
    root = tmp_path_factory.mktemp("sp")
    cfg = _cfg(root, panel_dir)
    first = ai.run_indep_ai(cfg, smoke=False, save=True, write_report=False, console=T10.quiet())
    assert len(_markers(root)) == 18 and _hits(first) == (0, 18), "首跑：18 个 (种子, 折) 全部训练并落盘"
    second = ai.run_indep_ai(cfg, smoke=False, save=True, write_report=False, console=T10.quiet())
    assert _hits(second) == (18, 0), "续跑：18 个 (种子, 折) 全部命中、零训练"
    assert _strip(first["runs"]) == _strip(second["runs"])
    return {"root": root, "cfg": cfg, "first": first, "second": second}


# ======================================================================================
# 一、V2-P0-1 · 真实入口的指纹锁定 + 全部种子一致断言
# ======================================================================================
@pytest.mark.slow
def test_v2p01_real_entry_locks_one_fingerprint_for_all_nine_members(single_process: dict[str, Any]) -> None:
    prints = _fingerprints(single_process["first"])
    assert set(prints.values()) == set(_fingerprints(single_process["second"]).values())  # 续跑沿用同一个输入指纹（标记才命中）
    (fingerprint,) = set(prints.values())
    assert isinstance(fingerprint, str) and len(fingerprint) == 32 and int(fingerprint, 16) >= 0  # BLAKE2b 32 位十六进制
    assert prints == _fingerprints(single_process["second"]) == {seed: fingerprint for seed in SEEDS}
    assert _members_of(single_process["first"])[0]["fold_cache"]["fingerprint"] == fingerprint
    assert {int(member["seed"]) for member in _members_of(single_process["first"])} == set(SEEDS)  # 九个成员都登记了


@pytest.mark.slow
def test_v2p01_real_entry_multi_process_trains_and_resumes(tmp_path: Path, panel_dir: Path, single_process: dict[str, Any]) -> None:
    cfg = _cfg(tmp_path, panel_dir, run_name=f"{RUN_NAME}_mp")
    first = ai.run_indep_ai(cfg, smoke=False, save=True, write_report=False, console=T10.quiet(), workers=3)
    assert len(_markers(tmp_path, f"{RUN_NAME}_mp")) == 18 and _hits(first) == (0, 18) and first["workers"] == 3
    second = ai.run_indep_ai(cfg, smoke=False, save=True, write_report=False, console=T10.quiet(), workers=3)
    assert _hits(second) == (18, 0)
    assert _strip(first["runs"]) == _strip(second["runs"]) == _strip(single_process["first"]["runs"])  # 多进程与单进程、首跑与续跑逐位相同
    assert set(_fingerprints(first).values()) == set(_fingerprints(second).values()) and len(set(_fingerprints(second).values())) == 1  # 首跑与续跑锁定的是同一个输入指纹（运行名进参数，另一场运行的指纹本就不同）


def _tag_members(tag: Any, *, how: str = "value") -> Any:
    """把真实 ``seed_predictions`` 的返回包一层：按种子所在的小组改写 / 删掉 / 置空成员登记的指纹。"""

    def tagged(world: Any, params: Any, seed: int, **kwargs: Any) -> dict[str, Any]:
        out = tag(world, params, seed, **kwargs)
        block = out.get("fold_cache")
        assert isinstance(block, dict), "开了折缓存的训练必须给成员登记 fold_cache"
        if how == "value":
            block["fingerprint"] = {"g1": "a" * 32, "g2": "b" * 32, "g3": "c" * 32}[GROUPS_OF[seed]]
        elif how == "blank":
            block["fingerprint"] = ""
        elif how == "whitespace":
            block["fingerprint"] = "   "
        elif how == "number":
            block["fingerprint"] = 12345
        elif how == "missing":
            block.pop("fingerprint")
        elif how == "one_missing":
            if seed == 7:
                block.pop("fingerprint")
        else:
            raise AssertionError(how)
        return out

    return tagged


@pytest.mark.slow
@pytest.mark.parametrize("how", ["value", "missing", "blank", "whitespace", "number"])
def test_v2p01_single_process_entry_refuses_mixed_or_blank_fingerprints(
    tmp_path: Path, panel_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str,
) -> None:
    real = ai.seed_predictions
    monkeypatch.setattr(ai, "seed_predictions", _tag_members(real, how=how))
    with pytest.raises(RuntimeError, match=FINGERPRINT_ERROR):
        ai.run_indep_ai(_cfg(tmp_path, panel_dir), smoke=False, save=True, write_report=False, console=T10.quiet())


class _InlinePool:
    """替身进程池：在当前进程里原样调用子进程入口 ``_seed_worker``（作业字典与真实 ``parallel_seeds`` 下发的完全相同）。"""

    def __init__(self, max_workers: int, mp_context: Any) -> None:
        pass

    def __enter__(self) -> _InlinePool:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def map(self, fn: Any, jobs: list[dict[str, Any]]) -> list[dict[Any, dict[str, Any]]]:
        return [fn(job) for job in jobs]


@pytest.mark.slow
@pytest.mark.parametrize("how", ["value", "missing", "blank"])
def test_v2p01_multi_process_entry_refuses_mixed_or_blank_fingerprints(
    tmp_path: Path, panel_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str,
) -> None:
    monkeypatch.setattr(ai, "ProcessPoolExecutor", _InlinePool)
    monkeypatch.setattr(ai, "seed_predictions", _tag_members(ai.seed_predictions, how=how))
    with pytest.raises(RuntimeError, match=FINGERPRINT_ERROR):
        ai.run_indep_ai(_cfg(tmp_path, panel_dir), smoke=False, save=True, write_report=False, console=T10.quiet(), workers=3)


def _members(fingerprints: dict[int, Any], *, size: int = 9) -> dict[int, dict[str, Any]]:
    out = {}
    for seed in range(1, size + 1):
        out[seed] = {"rows": np.arange(3), "pred": np.zeros(3), "fold_ids": np.zeros(3, dtype=np.int64), "training": []}
        value = fingerprints.get(seed, "fp" * 16)
        if value is not None:
            if isinstance(value, dict):
                out[seed]["fold_cache"] = value
            else:
                out[seed]["fold_cache"] = {"format": ai.FOLD_CACHE_FORMAT, "fingerprint": value, "hits": 0, "trained": 1, "retired": []}
    return out


@pytest.mark.parametrize(
    "broken",
    [
        {seed: {"format": ai.FOLD_CACHE_FORMAT, "hits": 0, "trained": 1, "retired": []} for seed in range(1, 10)},  # 九个成员的登记块都没有 fingerprint 键
        {seed: {"fingerprint": None} for seed in range(1, 10)},
        {seed: {"fingerprint": ""} for seed in range(1, 10)},
        {seed: {"fingerprint": "  "} for seed in range(1, 10)},
        {seed: {"fingerprint": 12345} for seed in range(1, 10)},
        {seed: {"fingerprint": b"ab"} for seed in range(1, 10)},
    ],
    ids=["missing", "none", "empty", "blank", "int", "bytes"],
)
@pytest.mark.parametrize("expected", [None, "fp" * 16], ids=["no_lock", "locked"])
def test_v2p01_blank_or_missing_fingerprint_is_refused_even_when_all_nine_agree(broken: dict[int, Any], expected: str | None) -> None:
    """九个成员同样残缺（旧写法 ``str(None)`` 之后九个 "None" 相等 → 放行）：不管有没有锁定指纹都拒绝。"""
    with pytest.raises(RuntimeError, match=FINGERPRINT_ERROR):
        ai.assert_member_fingerprints(_members(broken), SEEDS, what="集成组 g1", expected=expected)


def test_v2p01_empty_registration_block_counts_as_absent() -> None:
    """``fold_cache: {}``（没有任何登记内容）= 没有登记：关缓存 / 复用预测时放行；开缓存的新训练（锁定了指纹）同样拒绝。"""
    empty = _members({seed: {} for seed in SEEDS})
    assert all(member["fold_cache"] == {} for member in empty.values())
    assert ai.assert_member_fingerprints(empty, SEEDS, what="x") is None
    with pytest.raises(RuntimeError, match=FINGERPRINT_ERROR):
        ai.assert_member_fingerprints(empty, SEEDS, what="x", expected="fp" * 16)


def test_v2p01_positive_controls_are_not_killed() -> None:
    good = _members({})
    assert ai.assert_member_fingerprints(good, SEEDS, what="x") == "fp" * 16  # 九个同一非空指纹：返回它
    assert ai.assert_member_fingerprints(good, SEEDS, what="x", expected="fp" * 16) == "fp" * 16  # 等于启动时锁定的指纹
    assert ai.assert_member_fingerprints(_members({seed: None for seed in SEEDS}), SEEDS, what="x") is None  # 关缓存 / 复用预测：全部没有登记，放行
    with pytest.raises(RuntimeError, match=FINGERPRINT_ERROR):
        ai.assert_member_fingerprints(good, SEEDS, what="x", expected="ab" * 16)  # 与锁定指纹不同
    with pytest.raises(RuntimeError, match=FINGERPRINT_ERROR):
        ai.assert_member_fingerprints(_members({seed: None for seed in SEEDS}), SEEDS, what="x", expected="ab" * 16)  # 新训练却没有任何登记


def test_v2p01_test_double_signature_matches_world_fingerprint() -> None:
    """测试替身的签名必须与真函数一致（旧替身的 ``*extra`` 吞掉了 ``run_indep_ai`` 传错的第 4 个位置参数）。"""
    import inspect

    real = inspect.signature(ai.world_fingerprint)
    source = (REPO_ROOT / "tests" / "test_phase32_hardening.py").read_text(encoding="utf-8")
    assert "def fake_world_fingerprint(" in source and "*extra" not in source.split("def fake_world_fingerprint(")[1].split("->")[0]
    for name in ("flags",):
        assert name in real.parameters
    assert list(real.parameters) == ["world", "params", "flags"]


# ======================================================================================
# 二、V2-P0-2 · 退化核对：完整列集合 + 输入 SHA-256 绑定 + 空目录首次启动
# ======================================================================================
def _tranche1_tree(root: Path, *, ref_sharpe: float = 1.5, mine_sharpe: float = 1.5) -> None:
    """合成树：核对格 ``p32_tranche1_check`` 与基线 REGIME_D 各有 summary.json + 三组 fills / ledger（缺省逐位相同）。"""
    for mine in (True, False):
        runs = root / (Path(ce.P32_TRACK_DIRS["1a"]) / "runs" / r32.P32_TRANCHE1 if mine else Path(r32.P32_REGIME_D_DIR) / r32.P32_REGIME_D)
        sharpe = mine_sharpe if mine else ref_sharpe
        level = {"metrics": {"sharpe": sharpe}, "daily_returns": [0.0, 0.0], "daily_dates": ["2024-01-01", "2024-01-02"]}
        runs.mkdir(parents=True, exist_ok=True)
        (runs / "summary.json").write_text(json.dumps({"cell": runs.name, "groups": {g: {"levels": {"0.0800%": level}} for g in cp.GROUPS}}), encoding="utf-8")
        details = root / (Path(ce.LOCAL_ROOT) / ce.P32_TRACK_DETAILS["1a"] / r32.P32_TRANCHE1 if mine else Path(r32.P32_REGIME_D_DETAIL) / r32.P32_REGIME_D)
        details.mkdir(parents=True, exist_ok=True)
        fills = pl.DataFrame({"time": [datetime(2024, 1, 1, tzinfo=UTC)] * 4, "price": [100.0, 101.0, 102.0, 103.0], "qty_delta": [0.1, -0.1, 0.2, -0.2]})
        ledger = pl.DataFrame({"time": [datetime(2024, 1, 1, tzinfo=UTC)] * 4, "equity": [1.0, 1.01, 1.02, 1.03]})
        for group in cp.GROUPS:
            fills.write_csv(details / f"fills_{group}.csv")
            ledger.write_csv(details / f"ledger_{group}.csv")


def _mine_detail(root: Path, name: str) -> Path:
    return root / ce.LOCAL_ROOT / ce.P32_TRACK_DETAILS["1a"] / r32.P32_TRANCHE1 / name


def test_v2p02_check_tranche1_requires_the_full_baseline_column_set(tmp_path: Path) -> None:
    _tranche1_tree(tmp_path)
    good = r32.check_tranche1(tmp_path, log=lambda _line: None)
    assert good["verdict"] == "IDENTICAL" and len(good["inputs"]) == 14  # 双方 2 份 summary + 3 组 × (fills, ledger) × 2 方
    assert set(good["inputs"]) == set(cp.tranche1_inputs(tmp_path)) and all(len(value) == 64 for value in good["inputs"].values())
    assert all(entry["fills_missing_columns"] == [] and entry["ledger_missing_columns"] == [] for entry in good["groups"].values())
    pl.read_csv(_mine_detail(tmp_path, "fills_g1.csv")).drop("price").write_csv(_mine_detail(tmp_path, "fills_g1.csv"))  # 故障注入：候选成交表删掉 price 列
    report = r32.check_tranche1(tmp_path, log=lambda _line: None)
    assert report["verdict"] == "DIFFERENT" and report["groups"]["g1"]["fills_identical"] is False and report["groups"]["g1"]["fills_missing_columns"] == ["price"]
    assert report["groups"]["g2"]["identical"] is True and report["groups"]["g3"]["identical"] is True
    _tranche1_tree(tmp_path)
    pl.read_csv(_mine_detail(tmp_path, "ledger_g2.csv")).with_columns(pl.lit(0.0).alias("extra")).write_csv(_mine_detail(tmp_path, "ledger_g2.csv"))
    pl.read_csv(_mine_detail(tmp_path, "fills_g3.csv")).with_columns(pl.lit(1.0).alias("note")).write_csv(_mine_detail(tmp_path, "fills_g3.csv"))
    report = r32.check_tranche1(tmp_path, log=lambda _line: None)  # 候选多出的列不碍事（B 路径本来就有 phase22c 等多出的键 / 列）
    assert report["verdict"] == "IDENTICAL" and report["groups"]["g2"]["ledger_extra_columns"] == ["extra"] and report["groups"]["g3"]["fills_extra_columns"] == ["note"]


def test_v2p02_retry_and_report_entry_refuse_a_changed_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reached: list[str] = []

    def sentinel(root: Path) -> None:
        reached.append("worlds")
        raise RuntimeError("退化核对已放行")

    monkeypatch.setattr(ce, "P32Worlds", sentinel)
    (tmp_path / "docs").mkdir()
    shutil.copy(REPO_ROOT / ce.P32_MATRIX_PATH, tmp_path / ce.P32_MATRIX_PATH)
    _tranche1_tree(tmp_path)
    assert r32.main(["--root", str(tmp_path), "--check-tranche1"]) == 0  # 记录落盘：绑定 8 个输入文件的 SHA-256
    record = json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))
    assert record["verdict"] == "IDENTICAL" and record["inputs"] == cp.tranche1_inputs(tmp_path)
    with pytest.raises(RuntimeError, match="已放行"):
        r32.main(["--root", str(tmp_path), "--track", "1b"])  # 正例：输入一个字节没动 → 放行
    assert reached == ["worlds"] and cp.check_tranche1_record(tmp_path)["verdict"] == "IDENTICAL"
    _tranche1_tree(tmp_path, mine_sharpe=1.4)  # 故障注入：核对格的 g1 净夏普被改（记录还是旧的）
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert stopped.value.code == 2 and reached == ["worlds"]  # 不重试、不碰其余格
    with pytest.raises(ValueError, match="SHA-256"):
        cp.check_tranche1_record(tmp_path)  # 正式报告入口同样拒绝
    _tranche1_tree(tmp_path, ref_sharpe=1.6)  # 故障注入：基线 g1 被改
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert stopped.value.code == 2 and reached == ["worlds"]
    with pytest.raises(ValueError, match="SHA-256"):
        cp.check_tranche1_record(tmp_path)
    _tranche1_tree(tmp_path)
    blob = bytearray(_mine_detail(tmp_path, "fills_g2.csv").read_bytes())
    blob[blob.index(b"100.0")] = ord("9")  # 成交明细改一个字节
    _mine_detail(tmp_path, "fills_g2.csv").write_bytes(bytes(blob))
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert stopped.value.code == 2 and reached == ["worlds"]
    with pytest.raises(ValueError, match="fills_g2.csv"):
        cp.check_tranche1_record(tmp_path)
    # 旧记录没有 inputs：就地重做核对——输入完好时放行（如实标注 recomputed），输入被改过时同样拒绝
    _tranche1_tree(tmp_path)
    assert r32.main(["--root", str(tmp_path), "--check-tranche1"]) == 0
    record = json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))
    (tmp_path / r32.P32_CHECK_PATH).write_text(json.dumps({key: value for key, value in record.items() if key != "inputs"}), encoding="utf-8")
    live = cp.check_tranche1_record(tmp_path)
    assert live["verdict"] == "IDENTICAL" and live["legacy_record_recomputed"] is True and live["inputs"] == cp.tranche1_inputs(tmp_path)
    with pytest.raises(RuntimeError, match="已放行"):
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert reached == ["worlds", "worlds"]
    _tranche1_tree(tmp_path, ref_sharpe=1.6)
    with pytest.raises(ValueError, match="就地重做的核对不是 IDENTICAL"):
        cp.check_tranche1_record(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert stopped.value.code == 2 and reached == ["worlds", "worlds"]


def _fake_landing(order: list[str], *, mine_sharpe: float = 1.5) -> Any:
    def land(root: Path, cell: Any, worlds: Any, *, log: Any = print) -> Path:
        order.append(cell.id)
        if cell.id == r32.P32_TRANCHE1:
            _tranche1_tree(root, mine_sharpe=mine_sharpe)
        return root / "runs" / cell.id

    return land


def _fresh_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for path in sorted(tmp_path.rglob("*"), reverse=True):
        if path.is_file() and "docs" not in path.parts:
            path.unlink()


def test_v2p02_first_run_lands_the_check_cell_first_and_gates_before_any_other_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "docs").mkdir()
    shutil.copy(REPO_ROOT / ce.P32_MATRIX_PATH, tmp_path / ce.P32_MATRIX_PATH)
    monkeypatch.setattr(ce, "P32Worlds", lambda root: object())
    order: list[str] = []
    monkeypatch.setattr(ce, "p32_land_cell", _fake_landing(order))
    assert r32.main(["--root", str(tmp_path), "--track", "1a"]) == 0  # 空目录首次启动：不再因记录缺失死锁
    assert order[0] == r32.P32_TRANCHE1 and len(order) > 1  # 先单独落地核对格，核对通过后其余格才依次落盘
    record = json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))
    assert record["verdict"] == "IDENTICAL" and len(record["inputs"]) == 14
    # 核对格与基线不同：第一个格落地后立刻核对 → 退出 2，任何其余格都不跑
    _fresh_root(tmp_path, monkeypatch)
    for path in sorted(tmp_path.rglob("*"), reverse=True):
        if path.is_dir() and "docs" not in path.parts:
            path.rmdir()
    order.clear()
    monkeypatch.setattr(ce, "p32_land_cell", _fake_landing(order, mine_sharpe=0.2))
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--track", "1a"])
    assert stopped.value.code == 2 and order == [r32.P32_TRANCHE1]
    assert json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))["verdict"] == "DIFFERENT"
    # 没有核对格可建（--track 1b）：空目录仍是退出 2，一个格都不跑
    _fresh_root(tmp_path, monkeypatch)  # 记录随其它文件一起清掉：空目录
    order.clear()
    with pytest.raises(SystemExit) as stopped:
        r32.main(["--root", str(tmp_path), "--track", "1b"])
    assert stopped.value.code == 2 and order == []
    # 核对格已落盘（完成标记在）、只是记录被删：不论本次选的是哪条 track，先补做核对，通过后才继续跑其余格
    _tranche1_tree(tmp_path)
    runs = tmp_path / ce.P32_TRACK_DIRS["1a"] / "runs" / r32.P32_TRANCHE1
    (runs / "summary.md").write_text("# 合成" + chr(10), encoding="utf-8")
    (runs / "config_snapshot.yaml").write_text("cell: synthetic" + chr(10), encoding="utf-8")
    (runs / ce.COMPLETE_MARK).write_text(json.dumps({"artifacts": ce._digests(runs), "source": ce._digest(runs / "summary.json")}), encoding="utf-8")
    assert ce.cell_state(runs)["state"] == ce.STATE_COMPLETED
    monkeypatch.setattr(ce, "p32_land_cell", _fake_landing(order, mine_sharpe=1.5))
    assert r32.main(["--root", str(tmp_path), "--track", "1b"]) == 0
    assert order[0] != r32.P32_TRANCHE1 and json.loads((tmp_path / r32.P32_CHECK_PATH).read_text(encoding="utf-8"))["verdict"] == "IDENTICAL"


# ======================================================================================
# 三、V2-P0-3 · 逐位对账记录：显式契约、残缺判 INCOMPLETE、FAIL-CLOSED 不打印成功字样
# ======================================================================================
from tests.test_phase32_hardening import _bench as _good_bench

_ABSENT = object()


def _hollow_bench(bench: Path, *, hash_keys: tuple[str, ...] = ("rows",), seconds: Any = _ABSENT, payload: Any = None, c_hash_keys: tuple[str, ...] | None = None) -> None:
    """残缺的 bench 产物：两侧汇总只留 ``hash_keys`` 里的指纹键、耗时缺省 / 取 ``seconds``、pkl 两侧都写 ``payload``（缺省空字典）；计时门文件齐全。"""
    payload = {} if payload is None else payload
    bench.mkdir(parents=True, exist_ok=True)
    seed, fold = ffr.PARITY_SEED, ffr.PARITY_FOLD
    full = {"rows": "r", "pred": "p", "alt": "a", "diag": "g", "params": "n"}
    tag_map: dict[str, Any] = {}
    for model in ffr.MODELS:
        for tag_b, tag_c, _ in ffr.PARITY_TAGS[model]:
            for mode, tag, keys in (("B", tag_b, hash_keys), ("C", tag_c, c_hash_keys or hash_keys)):
                summary: dict[str, Any] = {"hashes": {str(seed): {str(fold): {key: (full.get(key) or "") for key in keys}}}, "peak_gpu_mb_max": 100}
                if seconds is not _ABSENT:
                    summary["fold_seconds"] = {str(seed): {str(fold): seconds}}
                (bench / f"summary_{model}_{mode}_{tag}.json").write_text(json.dumps(summary), encoding="utf-8")
                name = f"fp_{model}_{mode}_{tag}_{seed}_fold{fold}.pkl"
                with (bench / name).open("wb") as handle:
                    pickle.dump(payload, handle)
                tag_map[name] = {"parity": True}
    (bench / "tag_map.json").write_text(json.dumps(tag_map), encoding="utf-8")
    seconds = {str(s): {str(f): 20.0 + f for f in ffr.GATE_FOLDS} for s in ffr.GATE_SEEDS}
    (bench / f"summary_{ffr.MODELS[1]}_tcn_warmup.json").write_text(json.dumps({"fold_seconds": seconds, "n_procs": 3, "peak_gpu_mb_max": 5000}), encoding="utf-8")
    (bench / f"summary_{ffr.MODELS[1]}_tcn_B1.json").write_text(json.dumps({"fold_seconds": {"42": {"10": 40.0}}, "peak_gpu_mb_max": 3000}), encoding="utf-8")


_FULL_HASHES = ("rows", "pred", "alt", "diag", "params")


def _good_payload(model: str) -> tuple:
    probs = None if not ffr.PKL_REQUIRES_PROBABILITY[model] else np.full(12, 0.5)
    return (np.arange(12), np.zeros(12), np.ones(12), {"best_epoch": 1}, {"head.weight": ("f4", (4,), b"\x00" * 16)}, probs, probs)


def test_v2p03_two_hollow_sides_are_incomplete_never_identical(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "root"
    out = root / ffr.OUT_PATH
    out.parent.mkdir(parents=True)
    good = tmp_path / "good"
    _good_bench(good)
    capsys.readouterr()
    assert ffr.main(["--bench", str(good), "--root", str(root)]) == 0  # 正例：齐全的产物照常落盘、打印三次 ALL IDENTICAL
    text = capsys.readouterr().out
    assert text.count("ALL IDENTICAL") == 3 and "FAIL-CLOSED" not in text
    landed = out.read_bytes()
    record = json.loads(landed.decode("utf-8"))
    assert record["required_summary_hash_keys"] == list(_FULL_HASHES) and record["required_pkl_items"] == list(ffr.PKL_ITEMS) and ffr.record_problems(record) == []
    cases = {
        "hollow": dict(hash_keys=("rows",), payload={}),  # 两条路径都只剩 hashes["42"]["10"]["rows"]、没有耗时、pkl 两侧都是 {}
        "seconds_absent": dict(hash_keys=_FULL_HASHES, payload="good"),
        "seconds_nan": dict(hash_keys=_FULL_HASHES, payload="good", seconds=float("nan")),
        "seconds_zero": dict(hash_keys=_FULL_HASHES, payload="good", seconds=0.0),
        "seconds_negative": dict(hash_keys=_FULL_HASHES, payload="good", seconds=-1.0),
        "seconds_none": dict(hash_keys=_FULL_HASHES, payload="good", seconds=None),
        "c_side_missing_keys": dict(hash_keys=_FULL_HASHES, payload="good", seconds=10.0, c_hash_keys=("rows", "pred")),
        "empty_params": dict(hash_keys=_FULL_HASHES, seconds=10.0, payload=(np.arange(12), np.zeros(12), np.ones(12), {}, {}, np.full(12, 0.5), np.full(12, 0.5))),
        "empty_tuple": dict(hash_keys=_FULL_HASHES, seconds=10.0, payload=()),
        "one_sided_blank_hash": dict(hash_keys=_FULL_HASHES, payload="good", seconds=10.0, c_hash_keys=(*_FULL_HASHES[:4], "")),
    }
    for name, kwargs in cases.items():
        bad = tmp_path / name
        payload = kwargs.pop("payload")
        if payload == "good":
            _good_bench(bad)
            for path in bad.glob("fp_*.pkl"):
                path.unlink()  # 下面按模型重写成完整的七元载荷
        _hollow_bench(bad, payload=payload, **kwargs)
        if payload == "good":
            for path in bad.glob("fp_*.pkl"):
                model = "p32_mlp_asym_ls" if "asym" in path.name else "p32_tcn_ca"
                with path.open("wb") as handle:
                    pickle.dump(_good_payload(model), handle)
        capsys.readouterr()
        assert ffr.main(["--bench", str(bad), "--root", str(root)]) == 1, name
        text = capsys.readouterr().out
        assert "ALL IDENTICAL" not in text and text.startswith("FAIL-CLOSED"), (name, text)
        assert out.read_bytes() == landed and not list(out.parent.glob("*.writing")), name  # 上一版正式记录原样保留
        built = ffr.build(bad, root)
        assert all(item["verdict"] == "INCOMPLETE" for item in built["parity"]), (name, [item["verdict"] for item in built["parity"]])
        assert all(item["problems"] for item in built["parity"]), name
        assert ffr.record_problems(built), name


def test_v2p03_timing_gate_failure_prints_no_success_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "root"
    (root / ffr.OUT_PATH).parent.mkdir(parents=True)
    partial = tmp_path / "partial"
    _good_bench(partial, drop_seed=2042)  # 三对对账都齐全，只有计时门少一个种子
    capsys.readouterr()
    assert ffr.main(["--bench", str(partial), "--root", str(root)]) == 1
    text = capsys.readouterr().out
    assert "ALL IDENTICAL" not in text and text.startswith("FAIL-CLOSED: ") and "计时门种子 / 折不全" in text
    assert not (root / ffr.OUT_PATH).exists()


def test_v2p03_declared_contracts_match_the_real_bench_artifacts() -> None:
    """契约与真 bench 产物的键名一致（realfold_bench_p32.py 的 fp_hashes 前五项、fingerprint(fp) 的七元）。"""
    assert ffr.REQUIRED_SUMMARY_HASHES == ("rows", "pred", "alt", "diag", "params") and len(ffr.PKL_ITEMS) == 7
    assert ffr.PKL_REQUIRES_PROBABILITY == {"p32_mlp_asym_ls": True, "p32_tcn_ca": False}
    assert ffr.pkl_problems({}, "p32_mlp_asym_ls", "x") and ffr.pkl_problems((), "p32_mlp_asym_ls", "x")
    assert not ffr.pkl_problems(_good_payload("p32_mlp_asym_ls"), "p32_mlp_asym_ls", "x") and not ffr.pkl_problems(_good_payload("p32_tcn_ca"), "p32_tcn_ca", "x")
    no_prob = list(_good_payload("p32_mlp_asym_ls"))
    no_prob[5] = None
    assert any("sq 缺失" in problem for problem in ffr.pkl_problems(tuple(no_prob), "p32_mlp_asym_ls", "x"))
    assert ffr.positive_seconds(0.0) is None and ffr.positive_seconds(-1.0) is None and ffr.positive_seconds(float("nan")) is None and ffr.positive_seconds(None) is None
    assert ffr.positive_seconds(True) is None and ffr.positive_seconds("1.0") is None and ffr.positive_seconds(1.5) == 1.5


# ======================================================================================
# 四、V2-P0-4 · 登记方案驱动的读数与判定 + 矩阵键 / 内容一致；V2-P1-4 · 资不抵债边界
# ======================================================================================
@pytest.fixture(scope="module")
def t2_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("t2")
    synthetic_p33_root(root)
    return root


def test_v2p04_positive_control_builds_the_report_with_registered_check_counts(t2_root: Path) -> None:
    assert cp33._matrix_problems(json.loads((t2_root / cp33.MATRIX_PATH).read_text(encoding="utf-8"))) == []
    built = cp33.build_p33_report(t2_root, extra_diagnostics=False, boot=SMALL_BOOT)
    gates = built["data"]["gates"]
    for cell_id in cp33.T2A_CELLS[1:]:
        assert gates[cell_id]["n_checks"] == gates[cell_id]["expected_checks"] == 9 and gates[cell_id]["registered_capitals"] == [1000, 2000, 3000]
        assert gates[cell_id]["gate_capitals"] == [1000, 2000]  # $3k 只登记落盘、不进判定
    assert gates["p33_ai_short80_regd"]["n_checks"] == gates["p33_ai_short80_regd"]["expected_checks"] == 6 and gates["p33_ai_short80_regd"]["registered_capitals"] == [2000]
    assert built["data"]["joint_gate"]["conservative"]["not_adjudicable"] == 0 and built["data"]["joint_gate"]["conservative"]["any_insolvent"] is False
    assert built["data"]["joint_gate"]["conservative"]["losses"] + built["data"]["joint_gate"]["conservative"]["wins"] == 24
    assert set(built["data"]["registry"]) == set(cp33.T2A_CELLS + cp33.T2B_CELLS)


def test_v2p04_dropping_the_1k_tier_and_the_20_utc_hour_cannot_flip_a_fail_into_a_pass(tmp_path: Path) -> None:
    # 完整登记：ex_top5 的 2k 档 / 五个时点都过，只有 20 UTC（0.2 < 0.959）、1k 两档（不优于基准）、1k 被拒占比三项不过 → FAIL
    ex = registered_t2_summary("p33_ai_ex_top5", cap_sharpe={"2000": 1.35, "1000": 1.0}, phase_sharpe={"20": 0.2}, rejected=0.05)
    root = tmp_path / "full"
    summaries = synthetic_p33_root(root, **{"p33_ai_ex_top5": ex})
    base = summaries["p33_ai_base_sc"]
    gate = cp33._gate_t2(ex, base, cell_id="p33_ai_ex_top5")
    assert gate["passed"] is False and gate["n_checks"] == 9
    failed = [check["name"] for check in gate["checks"] if not check["ok"]]
    assert failed == ["1000 U 0.08% Taker 严格优于基准", "1000 U 0.02% Maker 严格优于基准", "连续 6 时点最差 ≥ 0.959", "1k 被拒名义占比 < 3.0% 且低于基准"], failed
    # 故障注入：删掉 1000 U 资金档 + 删掉三组的 20 UTC——其余检查全部会过；登记核验必须拒绝（而不是把 9 项缩成 6 项判 PASS）
    tampered = registered_t2_summary("p33_ai_ex_top5", cap_sharpe={"2000": 1.35}, phase_sharpe={"20": 0.2}, rejected=0.05, drop_capitals=(1000,), drop_hours=("20",))
    problems = cp33.registry_problems("p33_ai_ex_top5", tampered)
    assert any("1000" in problem for problem in problems) and any("'20'" in problem for problem in problems), problems
    with pytest.raises(ValueError, match="1000"):
        cp33._gate_t2(tampered, base, cell_id="p33_ai_ex_top5")
    with pytest.raises(ValueError, match="20"):
        cp33._t2_facts(tampered, "p33_ai_ex_top5")
    seal = cp33._seal_check({"p33_ai_ex_top5": tampered}, registry={"p33_ai_ex_top5": "p33_ai_ex_top5"})
    assert seal["sealed"] is False and len(seal["problems"]) >= 4  # 1k 缺资金档 + 三组各缺 20 UTC
    out_dir = root / cp33.OUT_DIR
    synthetic_p33_root(root, **{"p33_ai_ex_top5": tampered})
    (out_dir / "comparison.md").write_text("上一版正式报告" + chr(10), encoding="utf-8")
    with pytest.raises(ValueError, match="登记方案缺证"):
        cp33.build_p33_report(root, extra_diagnostics=False, boot=SMALL_BOOT)
    with pytest.raises(ValueError, match="登记方案缺证"):
        entry33.main(["--root", str(root)])
    assert (out_dir / "comparison.md").read_text(encoding="utf-8") == "上一版正式报告" + chr(10)  # 旧正式报告保留
    # 基准同样受登记约束；只登记 $2k 的 short80 没有 $1k 项是登记允许的（正例）
    assert any("3000" in problem for problem in cp33.registry_problems("p33_ai_base_sc", registered_t2_summary("p33_ai_base_sc", drop_capitals=(3000,))))  # 基准缺 $3k 同样是缺证
    with pytest.raises(ValueError, match="3000"):
        cp33._gate_t2(summaries["p33_ai_no_halfstep"], registered_t2_summary("p33_ai_base_sc", drop_capitals=(3000,)), cell_id="p33_ai_no_halfstep")
    assert cp33.registry_problems("p33_ai_short80_regd", registered_t2_summary("p33_ai_short80_regd")) == []
    assert any("g3" in problem for problem in cp33.registry_problems("p33_ai_conc_neff4", registered_t2_summary("p33_ai_conc_neff4", drop_groups=("g3",))))  # 缺一个集成组
    with pytest.raises(ValueError, match="g3"):
        cp33._gate_t2(registered_t2_summary("p33_ai_conc_neff4", drop_groups=("g3",)), summaries["p33_ai_base_sc"], cell_id="p33_ai_conc_neff4")
    with pytest.raises(ValueError, match="maker_002"):  # 缺一档登记费率档
        cp33._gate_t2(registered_t2_summary("p33_ai_no_halfstep", drop_tiers=("maker_002",)), summaries["p33_ai_base_sc"], cell_id="p33_ai_no_halfstep")
    with pytest.raises(ValueError, match="20"):  # 基准被删掉一个时点同样拒绝（不是只查候选）
        cp33._gate_t2(summaries["p33_ai_no_halfstep"], registered_t2_summary("p33_ai_base_sc", drop_hours=("20",)), cell_id="p33_ai_no_halfstep")


def test_v2p04_rejected_share_is_read_only_from_the_registered_capital(tmp_path: Path) -> None:
    summaries = synthetic_p33_root(tmp_path / "rej")
    # 有登记资金档的格：取判定资金档里最先登记的一档（Track 2A 五格 $1k；只登记 $2k 的 short80 取 $2k）
    for cell_id in cp33.T2A_CELLS:
        facts = cp33._t2_facts(summaries[cell_id], cell_id)
        assert facts["rejected_share_capital"] == (2000 if cell_id == "p33_ai_short80_regd" else 1000) and facts["rejected_share"] == pytest.approx(0.01)
        assert str(facts["rejected_share_capital"]) in facts["rejected_share_note"]
    # Phase 32 收口遗产的四格登记 capitals=()：没有拒单这项读数，如实记 None 并写明原因——不在读数处临时挑一个落了的资金档
    for cell_id in cp33.T2B_CELLS:
        cell = ce.p33_find_cell(cell_id)
        if cell.capitals:
            continue
        facts = cp33._t2_facts(summaries[cell_id], cell_id)
        assert facts["rejected_share"] is None and facts["rejected_share_capital"] is None and "没有受限格" in facts["rejected_share_note"]
        assert facts["n_groups"] == 3 and facts["phases_min"] is not None  # 其余读数照常
    # 故障注入：给登记 capitals=() 的格凭空塞一份 1,000 U 受限档——登记核验列为「多出未登记的资金档」，报告拒绝生成
    tcn = registered_t2_summary("p33_tcn_zscore")
    tcn["constrained"] = {"1000": summaries["p33_ai_base_sc"]["constrained"]["1000"]}
    assert any("多出未登记" in problem for problem in cp33.registry_problems("p33_tcn_zscore", tcn))
    root = tmp_path / "extra"
    synthetic_p33_root(root, **{"p33_tcn_zscore": tcn})
    with pytest.raises(ValueError, match="登记方案缺证"):
        cp33.build_p33_report(root, extra_diagnostics=False, boot=SMALL_BOOT)
    # 故障注入：登记资金档在、但某一组的拒单统计不是有限数——拒绝读数，不把这一组剔掉少算
    bad = registered_t2_summary("p33_ai_ex_top5")
    bad["constrained"]["1000"]["groups"]["g2"]["execution"][cp33.T2_TAGS[0]]["rejected"]["share_of_requested"] = None
    with pytest.raises(ValueError, match="拒单占比缺失"):
        cp33._t2_facts(bad, "p33_ai_ex_top5")


def test_v2p04_swapped_matrix_records_are_refused_and_keep_the_old_report(tmp_path: Path) -> None:
    root = tmp_path / "swap"
    synthetic_p33_root(root)
    matrix = json.loads((root / cp33.MATRIX_PATH).read_text(encoding="utf-8"))
    a, b = cp33.run_id_of("recent", "q3", 1000, "binance_usdm"), cp33.run_id_of("recent", "perp", 1000, "binance_usdm")
    matrix["runs"][a], matrix["runs"][b] = matrix["runs"][b], matrix["runs"][a]  # 整份记录互换、保留原字典键
    problems = cp33._matrix_problems(matrix)
    assert len(problems) == 4 and all(any(needle in problem for problem in problems) for needle in ("id 字段", "拼出的是")), problems  # 两条互换记录各两项
    (root / cp33.MATRIX_PATH).write_text(json.dumps(matrix), encoding="utf-8")
    out_dir = root / cp33.OUT_DIR
    (out_dir / "comparison.md").write_text("上一版正式报告" + chr(10), encoding="utf-8")
    with pytest.raises(ValueError, match="核验失败"):
        cp33.build_p33_report(root, extra_diagnostics=False, boot=SMALL_BOOT)
    with pytest.raises(ValueError, match="核验失败"):
        entry33.main(["--root", str(root)])
    assert (out_dir / "comparison.md").read_text(encoding="utf-8") == "上一版正式报告" + chr(10)
    # 纯永续档出现 Carry 盈亏 / carry_enabled 与 strategy 不一致 / 单改 id 字段：各自都被拦下
    for needle, mutate in (("carry_pnl=0.5", lambda rec: rec["groups"]["g1"]["levels"]["0.0800%"].__setitem__("carry_pnl", 0.5)),
                           ("纯永续档必须全为 0.0", lambda rec: rec["vip0_maker"]["g1"].__setitem__("carry_pnl", 0.5)),
                           ("carry_enabled", lambda rec: rec.__setitem__("carry_enabled", True)),
                           ("id 字段", lambda rec: rec.__setitem__("id", "t1b_5y_perp_k1000_binance_usdm")),
                           ("拼出的是", lambda rec: rec.__setitem__("capital", 2000))):
        matrix = json.loads(json.dumps(synthetic_matrix()))
        mutate(matrix["runs"][b])
        assert any(needle in problem for problem in cp33._matrix_problems(matrix)), needle
    assert cp33._matrix_problems(synthetic_matrix()) == []


# ---- V2-P1-4 · 资不抵债边界 ----
def _matrix_with_insolvent(perp_groups: tuple[str, ...] = ("g1", "g2"), survivor: float = 2.0) -> dict[str, Any]:
    matrix = synthetic_matrix()
    rec = matrix["runs"][cp33.run_id_of("recent", "perp", 1000, "binance_usdm")]
    for group in cp33.GROUPS:
        for block in (rec["groups"][group]["levels"]["0.0800%"], rec["groups"][group]["levels"]["maker"], rec["vip0_maker"][group]):
            corrected = block["filter_audit"]["conservative_equity"]
            if group in perp_groups:
                corrected["insolvent"] = True
                corrected["conservative"] = {"total_return": None, "ann_return": None, "sharpe": None, "max_drawdown": None}
            else:
                corrected["insolvent"] = False
                corrected["conservative"]["sharpe"] = survivor
    return matrix


def test_v2p14_insolvent_groups_are_flagged_and_cannot_win_on_survivors() -> None:
    matrix = _matrix_with_insolvent()
    rec = matrix["runs"][cp33.run_id_of("recent", "perp", 1000, "binance_usdm")]
    med = cp33._conservative_med(rec, "0.0800%", "sharpe")
    assert med["any_insolvent"] is True and med["insolvent_groups"] == ["g1", "g2"] and med["median"] == 2.0 and med["n_groups"] == 1
    gate = cp33._joint_gate(matrix)
    cells = [item for item in gate["conservative"]["cells"] if item["window"] == "recent" and item["capital"] == 1000 and item["profile"] == "binance_usdm"]
    assert len(cells) == 3 and all(item["win"] is False and item["adjudicable"] is False and item["any_insolvent"] is True for item in cells)  # 幸存组 2.0 > Q_v3 也不判胜
    assert all(item["insolvent_groups"]["perp"] == ["g1", "g2"] for item in cells)
    cons = gate["conservative"]
    assert cons["any_insolvent"] is True and cons["not_adjudicable"] == 3 and cons["losses"] + cons["wins"] == 21 and cons["n"] == 24
    wins = [item for item in gate["criteria"][0]["items"] if item["kind"] == "wins"][0]
    assert wins["value"] == sum(item["win"] for item in wins["cells"]) and all(not item["win"] for item in wins["cells"] if item["any_insolvent"])
    clean = cp33._joint_gate(synthetic_matrix())
    assert clean["conservative"]["not_adjudicable"] == 0 and clean["conservative"]["any_insolvent"] is False and clean["conservative"]["losses"] + clean["conservative"]["wins"] == 24


def test_v2p14_original_metrics_survive_an_insolvent_correction() -> None:
    from tests.test_phase33_smallcap import _blocked, _cta_trades, _hourly_ledger

    audit = qp._SmallcapFilterAudit("binance_usdm", 1000.0)
    ledger = _hourly_ledger([1000.0, 1010.0, 1010.0, 1010.0, 1010.0])
    out = audit.conservative_equity(ledger, {"cta": _cta_trades([_blocked(0, 1, 2000.0)])}, initial_equity=1000.0)
    assert out["insolvent"] is True and out["conservative"]["sharpe"] is None and out["conservative"]["total_return"] is None  # 修正序列破产：保守读数如实为空
    assert out["original"]["sharpe"] is not None and out["original"]["total_return"] == pytest.approx(0.01)  # 原始序列正常：不再被顺带置空
    flat = audit.conservative_equity(_hourly_ledger([1000.0] * 5), {"cta": _cta_trades([_blocked(0, 1, 2000.0)])}, initial_equity=1000.0)
    assert flat["insolvent"] is True and flat["original"]["total_return"] == 0.0  # 原始序列自身 ≤ 0 才置空；恒 1000 不是破产


# ======================================================================================
# 五、V2-P1-1 · 明细清单进生成依据、恢复持锁核验、历史格补记、报告按实际状态措辞
# ======================================================================================
def _legacy_land(root: Path, runs: Path, detail: Path, summary: dict[str, Any], details: dict[str, pl.DataFrame], markdown: str = "# 合成格\n") -> Path:
    """按原子落盘器**之前**的分步写法落一格：明细 → summary.json → 只记源结果摘要的 _source.json → 报告 / 快照 → 完成标记（不含明细清单）。"""
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    ce._write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    ce._write_atomic(runs / ce.SOURCE_MARK, json.dumps({"cell": summary["cell"], "source": ce._digest(runs / "summary.json"), "written_at": "2026-12-30T00:00:00+00:00"}) + "\n")
    (runs / "summary.md").write_text(markdown, encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text("cell: synthetic\n", encoding="utf-8", newline="\n")
    return ce._seal_cell(runs)


def _consistent_details(rng: np.random.Generator) -> tuple[dict[str, pl.DataFrame], dict[str, float]]:
    """连续路径的一组明细（ledger 3 行 + fills 2 行）与它们在汇总里应当登记的聚合读数。"""
    fees = rng.uniform(0.01, 0.05, size=3)
    ledger = pl.DataFrame({"fees": fees, "price_pnl": [0.4, -0.1, 0.3], "funding_pnl": [0.01, -0.01, 0.005], "traded": [10.0, 20.0, 12.5]})
    fills = pl.DataFrame({"fee": [fees.sum() * 0.6, fees.sum() * 0.4], "price": [100.0, 101.0]})
    return {"ledger_g1": ledger, "fills_g1": fills}, {"sum_fees": float(ledger["fees"].sum()), "sum_price_pnl": float(ledger["price_pnl"].sum()),
                                                       "sum_funding": float(ledger["funding_pnl"].sum()), "traded_multiple": float(ledger["traded"].sum())}


def test_v2p11_atomic_landing_registers_details_in_the_source_mark(tmp_path: Path) -> None:
    root = tmp_path
    runs, detail = root / ce.P33_T2A_DIR / "p33_ai_base_sc", root / ce.P33_T2A_DETAIL / "p33_ai_base_sc"
    summary = registered_t2_summary("p33_ai_base_sc")
    ce.write_cell_atomic(root, runs, detail, summary, {"fills_g1": pl.DataFrame({"a": [1.0]})}, ce.p33_cell_markdown(summary), "cell: x\n")
    written = json.loads((runs / ce.SOURCE_MARK).read_text(encoding="utf-8"))
    marker = json.loads((runs / ce.COMPLETE_MARK).read_text(encoding="utf-8"))
    assert written["details"] == marker["details"] == {"fills_g1.csv": {"sha256": hashlib.sha256((detail / "fills_g1.csv").read_bytes()).hexdigest(), "size": (detail / "fills_g1.csv").stat().st_size}}
    assert written["detail_dir"] == marker["detail_dir"] == f"{ce.P33_T2A_DETAIL}/p33_ai_base_sc"
    assert ce.cell_state(runs)["state"] == ce.STATE_COMPLETED


def test_v2p11_interrupted_landing_recovers_the_detail_manifest_under_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path
    runs, detail = root / ce.P33_T2B_DIR / "p33_tcn_zscore", root / ce.P33_T2B_DETAIL / "p33_tcn_zscore"
    summary = registered_t2_summary("p33_tcn_zscore")
    details = {"fills_g1": pl.DataFrame({"a": [1.0, 2.0]}), "ledger_g1": pl.DataFrame({"equity": [1.0, 1.01]})}
    real_seal = ce._seal_cell
    monkeypatch.setattr(ce, "_seal_cell", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("进程在入库目录切换之后、完成标记之前被杀")))
    with pytest.raises(RuntimeError, match="被杀"):
        ce.write_cell_atomic(root, runs, detail, summary, details, ce.p33_cell_markdown(summary), "cell: x\n")
    monkeypatch.setattr(ce, "_seal_cell", real_seal)
    assert not (runs / ce.COMPLETE_MARK).exists() and ce.cell_state(runs)["state"] == ce.STATE_RECOVERABLE  # 中断现场：三件套在、生成依据在、没有完成标记
    # 恢复持同一把写格锁：锁被别人占着立即拒绝、一个字节不动
    with ce.exclusive_lock(ce.cell_lock_path(root, ce.P33_T2B_DETAIL, "p33_tcn_zscore"), who="另一个写者"):
        with pytest.raises(ce.CellLockBusy, match="recover_cell"):
            ce.recover_cell(root, {}, runs)
    assert not (runs / ce.COMPLETE_MARK).exists()
    sealed = ce.recover_cell(root, {}, runs)
    assert sealed == runs and ce.cell_state(runs) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
    marker = json.loads((runs / ce.COMPLETE_MARK).read_text(encoding="utf-8"))
    written = json.loads((runs / ce.SOURCE_MARK).read_text(encoding="utf-8"))
    assert marker["details"] == written["details"] and set(marker["details"]) == {"fills_g1.csv", "ledger_g1.csv"} and marker["detail_dir"] == written["detail_dir"]
    assert cp.verify_landed_cell(root, ce.P33_T2B_DIR, "p33_tcn_zscore", require_details=True) == runs  # 恢复之后明细校验没有丢
    assert cp.landed_cell_trust(root, ce.P33_T2B_DIR, "p33_tcn_zscore")["details"] == cp.DETAIL_VERIFIED


def test_v2p11_interrupted_landing_with_a_tampered_detail_refuses_to_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path
    runs, detail = root / ce.P33_T2B_DIR / "p33_tcn_zscore", root / ce.P33_T2B_DETAIL / "p33_tcn_zscore"
    summary = registered_t2_summary("p33_tcn_zscore")
    details = {"fills_g1": pl.DataFrame({"a": [1.0, 2.0]}), "ledger_g1": pl.DataFrame({"equity": [1.0, 1.01]})}
    real_seal = ce._seal_cell
    monkeypatch.setattr(ce, "_seal_cell", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("被杀")))
    with pytest.raises(RuntimeError, match="被杀"):
        ce.write_cell_atomic(root, runs, detail, summary, details, ce.p33_cell_markdown(summary), "cell: x\n")
    monkeypatch.setattr(ce, "_seal_cell", real_seal)
    pl.DataFrame({"a": [1.0, 2.0, 3.0]}).write_csv(detail / "fills_g1.csv")  # 中断之后明细被改（多了一行）
    with pytest.raises(ValueError, match="明细与生成依据登记的清单不符"):
        ce.recover_cell(root, {}, runs)
    assert not (runs / ce.COMPLETE_MARK).exists() and ce.cell_state(runs)["state"] == ce.STATE_RECOVERABLE
    (detail / "stray.csv").write_text("x\n", encoding="utf-8")  # 多出来的文件同样被拒
    with pytest.raises(ValueError, match="多出来的文件"):
        ce.recover_cell(root, {}, runs)
    assert not (runs / ce.COMPLETE_MARK).exists()


def test_v2p11_verify_landed_cell_distinguishes_verified_details_from_legacy_markers(tmp_path: Path) -> None:
    root = tmp_path
    runs, detail = root / ce.P33_T2A_DIR / "p33_ai_base_sc", root / ce.P33_T2A_DETAIL / "p33_ai_base_sc"
    details, aggregates = _consistent_details(np.random.default_rng(3))
    summary = registered_t2_summary("p33_ai_base_sc")
    for group in cp33.GROUPS:  # 三组明细相同（合成交叉核验用）
        details[f"ledger_{group}"], details[f"fills_{group}"] = details["ledger_g1"], details["fills_g1"]
        summary["groups"][group]["levels"][ce.P33_PRIMARY].update(aggregates)
    _legacy_land(root, runs, detail, summary, details, ce.p33_cell_markdown(summary))
    trust = cp.landed_cell_trust(root, ce.P33_T2A_DIR, "p33_ai_base_sc")
    assert trust["artifacts"] == "verified" and trust["details"] == cp.DETAIL_LEGACY and trust["detail_manifest_backfill"] is None  # 历史标记：三件套通过、明细未核验
    assert cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc") == runs  # 缺省只核验登记过的（向后兼容）
    with pytest.raises(ValueError, match="不含明细清单"):
        cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc", require_details=True)
    assert cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc", details=False) == runs
    cells = [(cid, folder, detail_dir) for cid, folder, detail_dir in cp33.TRACK2_DETAIL_CELLS]
    out = cp33.backfill_detail_manifests(root, cells[:1], note="测试补记")  # 交叉核验通过 → 补记进两份标记
    assert list(out["registered"]) == ["p33_ai_base_sc"] and out["registered"]["p33_ai_base_sc"]["n_details"] == 6
    marker, written = (json.loads((runs / name).read_text(encoding="utf-8")) for name in (ce.COMPLETE_MARK, ce.SOURCE_MARK))
    assert marker["details"] == written["details"] and set(marker["details"]) == {f"{stem}_{g}.csv" for stem in ("fills", "ledger") for g in cp33.GROUPS}
    assert marker["detail_manifest_backfill"]["note"] == "测试补记" and "交叉核验" in marker["detail_manifest_backfill"]["method"]
    assert marker["source"] == written["source"] == ce._digest(runs / "summary.json") and "summary.json" in marker["artifacts"]  # 三件套的摘要原样不动
    trust = cp.landed_cell_trust(root, ce.P33_T2A_DIR, "p33_ai_base_sc")
    assert trust["details"] == cp.DETAIL_VERIFIED and trust["detail_manifest_backfill"]["note"] == "测试补记" and ce.cell_state(runs)["state"] == ce.STATE_COMPLETED
    assert cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc", require_details=True) == runs
    with pytest.raises(FileExistsError, match="重复补记"):  # 底层写口：已有清单的格拒绝重复补记
        ce.register_detail_manifest(root, runs, detail, note="再来一次", method="x")
    assert cp33.backfill_detail_manifests(root, cells[:1], note="再来一次") == {**cp33.backfill_detail_manifests(root, cells[:1], note="再来一次"), "registered": {}}
    assert cp33.backfill_detail_manifests(root, cells[:1], note="再来一次")["skipped_already_registered"] == ["p33_ai_base_sc"]  # 批量口：已有清单原样跳过
    blob = bytearray((detail / "fills_g2.csv").read_bytes())
    blob[-2] ^= 0x01
    (detail / "fills_g2.csv").write_bytes(bytes(blob))  # 补记之后再改明细：立刻被拦下
    with pytest.raises(ValueError, match="明细与完成标记登记的清单不符"):
        cp.verify_landed_cell(root, ce.P33_T2A_DIR, "p33_ai_base_sc")
    (detail / "extra.csv").write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="清单不符"):
        cp.landed_cell_trust(root, ce.P33_T2A_DIR, "p33_ai_base_sc")


def test_v2p11_backfill_is_all_or_nothing_and_refuses_inconsistent_details(tmp_path: Path) -> None:
    root = tmp_path
    cells = cp33.TRACK2_DETAIL_CELLS
    rng = np.random.default_rng(5)
    for cell_id, folder, detail_dir in cells[:3]:
        details, aggregates = _consistent_details(rng)
        summary = registered_t2_summary(cell_id)
        for group in cp33.GROUPS:
            details[f"ledger_{group}"], details[f"fills_{group}"] = details["ledger_g1"], details["fills_g1"]
            summary["groups"][group]["levels"][ce.P33_PRIMARY].update(aggregates)
        _legacy_land(root, root / folder / cell_id, root / detail_dir / cell_id, summary, details, ce.p33_cell_markdown(summary))
    # 故障注入：第三格的汇总被登记成另一个手续费（明细与封存汇总不一致）→ 三格一个都不补记
    third = root / cells[2][1] / cells[2][0] / "summary.json"
    summary = json.loads(third.read_text(encoding="utf-8"))
    summary["groups"]["g1"]["levels"][ce.P33_PRIMARY]["sum_fees"] += 0.001
    third.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (root / cells[2][1] / cells[2][0] / ce.SOURCE_MARK).write_text(json.dumps({"cell": cells[2][0], "source": ce._digest(third), "written_at": "x"}) + "\n", encoding="utf-8")
    ce._seal_cell(root / cells[2][1] / cells[2][0])
    with pytest.raises(ValueError, match="没有全部通过"):
        cp33.backfill_detail_manifests(root, cells[:3], note="x")
    for cell_id, folder, _ in cells[:3]:
        assert "details" not in json.loads((root / folder / cell_id / ce.COMPLETE_MARK).read_text(encoding="utf-8")), cell_id
    assert any("sum_fees" in problem for problem in cp33.detail_summary_problems(cells[2][0], summary, root / cells[2][2] / cells[2][0]))


def test_v2p11_report_wording_follows_the_actual_detail_trust(tmp_path: Path) -> None:
    root = tmp_path / "legacy"
    _synthetic_root_like_legacy(root)
    built = cp33.build_p33_report(root, extra_diagnostics=False, boot=SMALL_BOOT)
    line = built["markdown"].splitlines()[3]
    assert "不含明细清单" in line and "未核验明细哈希" in line and "全部通过完成标记 + 三件套 SHA-256" in line, line
    assert "含明细）" not in line and built["data"]["input_trust"]["legacy_manifest"] == sorted(cp33.T2A_CELLS + cp33.T2B_CELLS)
    out = cp33.backfill_detail_manifests(root, cp33.TRACK2_DETAIL_CELLS, note="返工 2 补记")
    assert len(out["registered"]) == 10
    built = cp33.build_p33_report(root, extra_diagnostics=False, boot=SMALL_BOOT)
    line = built["markdown"].splitlines()[3]
    assert "明细清单 SHA-256 全部核验通过（10 / 10 格" in line and "补记" in line and "交叉核验" in line, line
    assert built["data"]["input_trust"]["details_verified"] == sorted(cp33.T2A_CELLS + cp33.T2B_CELLS) and built["data"]["input_trust"]["legacy_manifest"] == []
    line = built["markdown"].splitlines()[3]
    assert "其中全部 10 个历史格的完成标记原不含明细清单" in line, line
    # worst_short 诊断还读 Phase 32 的两格：明细目录没有清单核验 → 输入核验一行必须如实写「未经清单核验」，不能笼统说「含明细」
    orth = built["data"]["orth"]
    orth["worst_short_detail_trust"] = {"p33_asym_sqgate_orth": cp.DETAIL_VERIFIED, "p33_asym_orth_ctrl": cp.DETAIL_VERIFIED,
                                        "p32_mlp_asym_sqgate": "阶段三十二明细目录无清单核验", "p32_mlp_asym_unif_short": "阶段三十二明细目录无清单核验"}
    line = cp33._trust_line(built["data"])
    assert "Phase 32 的 p32_mlp_asym_sqgate, p32_mlp_asym_unif_short 明细目录没有清单" in line and "未经清单核验" in line, line
    assert "读的 4 格明细全部经清单核验" not in line and "含明细）" not in line, line
    orth["worst_short_detail_trust"] = {code: cp.DETAIL_VERIFIED for code in orth["worst_short_detail_trust"]}
    line = cp33._trust_line(built["data"])
    assert "读的 4 格明细全部经清单核验" in line and "未经清单核验" not in line, line


def _synthetic_root_like_legacy(root: Path) -> None:
    """与 :func:`synthetic_p33_root` 相同的十格 / 矩阵 / 连续运行，但十格按旧写法落（明细与汇总聚合一致、完成标记不含明细清单）。"""
    (root / cp33.MATRIX_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / cp33.MATRIX_PATH).write_text(json.dumps(synthetic_matrix()), encoding="utf-8")
    rng = np.random.default_rng(11)
    for cell_id in (*cp33.T2A_CELLS, *cp33.T2B_CELLS):
        cell = ce.p33_find_cell(cell_id)
        details, aggregates = _consistent_details(rng)
        summary = registered_t2_summary(cell_id)
        for group in cp33.GROUPS:
            details[f"ledger_{group}"], details[f"fills_{group}"] = details["ledger_g1"], details["fills_g1"]
            summary["groups"][group]["levels"][ce.P33_PRIMARY].update(aggregates)
        _legacy_land(root, root / cell.directory / cell_id, root / cell.detail_dir / cell_id, summary, details, ce.p33_cell_markdown(summary))
    for window in cp33.WINDOWS:
        for strategy in cp33.STRATEGIES:
            rid = cp33.CONTINUOUS_RUN_OF[(window, strategy)]
            path = root / "reports" / "joint" / rid / "summary.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(registered_continuous_summary(window, 1.5 if strategy == "q3" else 1.6, carry=strategy == "q3")), encoding="utf-8")


# ======================================================================================
# 六、V2-P1-2 · 预测相关键集对称 + 并列平均秩；V2-P1-3 · compare_p32 完整必需清单 + 报告双文件一致发布
# ======================================================================================
def _tied_predictions(root: Path, run: str, *, shift: int = 0, extra_rows: int = 0) -> None:
    """合成一份**并列很多**的组级预测：每个决策时点 12 个合约的 y_hat 只取 [1, 1, 1, 2] 四个值按合约轮转（``shift`` 让两侧的并列结构错开），
    行序按 ``run`` 的字母序打乱；``extra_rows`` 给出时右侧多出几行（右侧独有的键）。"""
    stamps = [datetime(2024, 1, 1, h, tzinfo=UTC) + timedelta(days=d) for d in range(6) for h in (0, 4, 8, 12, 16, 20)]
    pattern = np.array([1.0, 1.0, 1.0, 2.0])
    for group in cp.GROUPS:
        n = len(stamps) * 12
        symbols = np.array([f"S{m}" for _ in stamps for m in range(12)])
        y_hat = pattern[(np.arange(n) + shift) % 4]
        frame = pl.DataFrame({"timestamp": [s for s in stamps for _ in range(12)], "symbol": symbols, "fold": [0] * n, "y_true": 0.0, "y_hat": y_hat})
        frame = frame.sample(fraction=1.0, shuffle=True, seed=sum(ord(ch) for ch in run))
        if extra_rows:
            frame = pl.concat([frame, frame[:extra_rows].with_columns(pl.lit("X/EXTRA").alias("symbol"))])
        (root / ce.LOCAL_ROOT / run).mkdir(parents=True, exist_ok=True)
        frame.write_parquet(root / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet")


def test_v2p12_aligned_order_refuses_right_side_extra_keys() -> None:
    probe = [(0, 1, "A"), (0, 1, "B"), (0, 1, "C")]
    assert cp._aligned_order(probe, list(reversed(probe)), "r", "g1") == [2, 1, 0]  # 正例：同一键集合、行序不同 → 正确对齐
    with pytest.raises(ValueError, match="不对称.*多 1 条"):
        cp._aligned_order(probe, [*probe, (0, 2, "Z")], "r", "g1")  # 右侧独有键：旧写法静默丢掉
    with pytest.raises(ValueError, match="不对称.*缺 1 条"):
        cp._aligned_order([*probe, (0, 2, "Z")], probe, "r", "g1")
    with pytest.raises(ValueError, match="有重复"):
        cp._aligned_order(probe, [probe[0], *probe], "r", "g1")


def test_v2p12_prediction_corr_18_uses_average_ranks_and_is_invariant_to_row_order(tmp_path: Path) -> None:
    x = np.array([1.0, 1.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    order = [3, 1, 0, 2]
    assert np.array_equal(cp._avg_ranks(x), [2.0, 2.0, 2.0, 4.0])
    assert not np.isclose(np.corrcoef(cp._rank(x), cp._rank(y))[0, 1], np.corrcoef(cp._rank(x[order]), cp._rank(y[order]))[0, 1])  # 旧 _rank：并列值随输入顺序分秩 → 调序后相关波动
    assert np.corrcoef(cp._avg_ranks(x), cp._avg_ranks(y))[0, 1] == np.corrcoef(cp._avg_ranks(x[order]), cp._avg_ranks(y[order]))[0, 1]  # 并列平均秩：严格不变
    _tied_predictions(tmp_path, "aaa", shift=0)
    _tied_predictions(tmp_path, "bbb", shift=1)
    _tied_predictions(tmp_path, "ccc", shift=2)
    runs = {"A": "aaa", "B": "bbb", "C": "ccc"}
    first = cp.prediction_corr_18(tmp_path, runs)
    for run in runs.values():  # 整份随机重排行序
        for group in cp.GROUPS:
            path = tmp_path / ce.LOCAL_ROOT / run / f"predictions_{group}.parquet"
            pl.read_parquet(path).sample(fraction=1.0, shuffle=True, seed=99).write_parquet(path)
    second = cp.prediction_corr_18(tmp_path, runs)
    assert first["pairs"].keys() == second["pairs"].keys()
    for pair, block in first["pairs"].items():
        assert block["cells"] == second["pairs"][pair]["cells"], pair  # 逐格严格相同（不再随行序波动）
        assert all(value in (1.0, -1.0) or abs(value) < 1.0 for value in block["cells"].values())
    # 手算一格：平均秩 Pearson 与函数输出逐位相同
    frame_a = pl.read_parquet(tmp_path / ce.LOCAL_ROOT / "aaa" / "predictions_g1.parquet")
    frame_b = pl.read_parquet(tmp_path / ce.LOCAL_ROOT / "bbb" / "predictions_g1.parquet")
    keys_a = list(zip(frame_a["fold"].to_list(), frame_a["timestamp"].to_list(), frame_a["symbol"].to_list(), strict=True))
    keys_b = list(zip(frame_b["fold"].to_list(), frame_b["timestamp"].to_list(), frame_b["symbol"].to_list(), strict=True))
    lookup = {key: i for i, key in enumerate(keys_b)}
    hour = datetime(2024, 1, 3, 12, tzinfo=UTC)
    idx = [i for i, key in enumerate(keys_a) if key[1] == hour]
    xa = np.asarray(frame_a["y_hat"].to_list())[idx]
    xb = np.asarray(frame_b["y_hat"].to_list())[[lookup[keys_a[i]] for i in idx]]
    assert second["pairs"]["A|B"]["cells"]["g1@12"] == pytest.approx(float(np.corrcoef(cp._avg_ranks(xa), cp._avg_ranks(xb))[0, 1]), rel=1e-12, abs=1e-14)
    _tied_predictions(tmp_path, "bbb", shift=1, extra_rows=5)  # 右侧多出 5 个独有键：拒绝（不再静默丢掉）
    with pytest.raises(ValueError, match="不对称"):
        cp.prediction_corr_18(tmp_path, runs)


def test_v2p13_build_p32_report_strict_refuses_missing_asym_tcn_derived_cells_or_fast_fit(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    shutil.copy(REPO_ROOT / ce.P32_MATRIX_PATH, tmp_path / ce.P32_MATRIX_PATH)
    assert set(cp.MANDATORY_P32) == set(cp.OBJECTS) - set(cp.CONDITIONAL_CELLS) and {"ASYM", "TCN", "p32_mlp_asym_dir", "p32_blend_lgbm_tcn_regd", "p32_blend3_eq_regd"} <= set(cp.MANDATORY_P32)
    assert "p32_blend3_asym_regd" not in cp.MANDATORY_P32 and not set(cp.R2_CELLS) & set(cp.MANDATORY_P32)
    with pytest.raises(FileNotFoundError) as missing:
        cp.build_p32_report(tmp_path, strict=True)  # 空目录：必跑清单里的全部对象都要点名（旧清单不含 ASYM / TCN / 派生格）
    text = str(missing.value)
    assert all(code in text for code in ("ASYM", "TCN", "p32_mlp_asym_dir", "p32_blend_lgbm_tcn_regd", "p32_blend3_eq_regd", "p32_tranche1_check"))
    for code in cp.MANDATORY_P32:  # 全部必跑对象的 summary.json 都在（空文件也算落盘）→ 轮到逐位对账记录：不在就拒绝，不回退成空字典
        obj = cp.OBJECTS[code]
        (tmp_path / obj["folder"] / obj["id"]).mkdir(parents=True, exist_ok=True)
        (tmp_path / obj["folder"] / obj["id"] / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="逐位对账记录.*不在或无效"):
        cp.build_p32_report(tmp_path, strict=True)
    with pytest.raises(ValueError, match="记录为空"):
        cp.build_p32_report(tmp_path, strict=True, fast_fit={})
    real = json.loads((REPO_ROOT / cp.FAST_FIT_RECORD).read_text(encoding="utf-8"))
    assert cp.fast_fit_problems(real) == []  # 已入库的逐位对账记录有效
    hollow = copy.deepcopy(real)
    hollow["parity"][0]["verdict"], hollow["parity"][0]["pkl_compared"] = "INCOMPLETE", True
    hollow["parity"][1]["mode_c_seconds"] = None
    hollow["timing_gate"]["seeds_complete"] = False
    problems = cp.fast_fit_problems(hollow)
    assert any("INCOMPLETE" in problem for problem in problems) and any("mode_c_seconds=None" in problem for problem in problems) and any("种子" in problem for problem in problems)
    with pytest.raises(ValueError, match="不在或无效"):
        cp.build_p32_report(tmp_path, strict=True, fast_fit=hollow)


def _report(text: str) -> dict[str, Any]:
    return {"markdown": f"# {text}\n\n正文\n", "data": {"text": text}}


def test_v2p13_write_report_publishes_a_pair_with_a_version_pointer_and_never_tears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "reports" / "x"
    assert ec.verify_report_pair(out) == {"pointer": False, "paired": None, "report_version": None}  # 还没发布：无从核对（不假称一致）
    ec.write_report(_report("v1"), out)
    assert sorted(p.name for p in out.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 发布锁不落在报告目录里
    pointer = json.loads((out / ec.REPORT_VERSION_FILE).read_text(encoding="utf-8"))
    assert pointer["json_sha256"] == hashlib.sha256((out / "comparison.json").read_bytes()).hexdigest()
    assert pointer["markdown_sha256"] == hashlib.sha256((out / "comparison.md").read_bytes()).hexdigest() and len(pointer["report_version"]) == 16
    assert ec.verify_report_pair(out) == {"pointer": True, "paired": True, "report_version": pointer["report_version"], "published_at": pointer["published_at"]}
    # 第二次 os.replace（Markdown）失败：JSON 回滚到上一版，不留「新 JSON + 旧 Markdown」
    old_json, old_md = (out / "comparison.json").read_bytes(), (out / "comparison.md").read_bytes()
    real_replace = os.replace
    state = {"n": 0}

    def flaky_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith("comparison.md") and state["n"] == 0:
            state["n"] += 1
            raise OSError("模拟：Markdown 替换失败")
        real_replace(src, dst)

    monkeypatch.setattr(ec.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="Markdown 替换失败"):
        ec.write_report(_report("v2"), out)
    monkeypatch.setattr(ec.os, "replace", real_replace)
    assert (out / "comparison.json").read_bytes() == old_json and (out / "comparison.md").read_bytes() == old_md  # 回滚：两份都还是 v1
    assert ec.verify_report_pair(out)["paired"] is True and not list(out.glob("*.writing")) and not list(out.glob("*.previous"))
    fresh = tmp_path / "reports" / "fresh"  # 首次发布就失败：没有上一版 → 删掉刚换上的 JSON，目录里不留半对
    state["n"] = 0
    monkeypatch.setattr(ec.os, "replace", flaky_replace)
    with pytest.raises(OSError):
        ec.write_report(_report("v0"), fresh)
    monkeypatch.setattr(ec.os, "replace", real_replace)
    assert not (fresh / "comparison.json").exists() and not (fresh / "comparison.md").exists() and not list(fresh.glob("*.writing"))
    state["n"] = 1
    ec.write_report(_report("v2"), out)  # 第二次发布成功：指针指向新一对
    assert json.loads((out / "comparison.json").read_text(encoding="utf-8"))["text"] == "v2" and ec.verify_report_pair(out)["paired"] is True
    (out / "comparison.md").write_text("# 被改过\n", encoding="utf-8")  # 发布之后 Markdown 被改：指针立刻对不上
    assert ec.verify_report_pair(out)["paired"] is False
    with ec._publish_lock(out):  # 发布锁被占：第二个写者立即拒绝、一个字节不动
        with pytest.raises(ce.CellLockBusy, match="write_report"):
            ec.write_report(_report("v3"), out)
    assert json.loads((out / "comparison.json").read_text(encoding="utf-8"))["text"] == "v2"


# ======================================================================================
# 七、第三节 · 修订 5 两种单位的对照表、_held_at 的数量容差、SUMMARY 的订正文案
# ======================================================================================
def test_v2_docs_trigger_day_two_units_table_matches_hand_arithmetic() -> None:
    returns_c = [0.01, 0.02, -0.01]
    returns_r = [0.005, 0.0, 0.01]
    nav_c = np.cumprod([1.0 + value for value in returns_c]) * 1.0
    nav_r = np.cumprod([1.0 + value for value in returns_r]) * 1.0
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    hours = [datetime(2024, 1, d, h, tzinfo=UTC) for d in (1, 2, 3) for h in range(4)]
    ledger_c = pl.DataFrame({"timestamp": hours, "equity": [float(nav_c[d]) for d in range(3) for _ in range(4)]})
    ledger_r = pl.DataFrame({"timestamp": hours, "equity": [float(nav_r[d]) for d in range(3) for _ in range(4)]})
    daily_c = {"g1": (dates, returns_c), "g2": (dates, returns_c)}
    daily_r = {"g1": (dates, returns_r), "g2": (dates, returns_r)}
    days = {"dates": dates, "trigger": [True, False, True]}
    out = p32fix.trigger_day_two_units(daily_c, daily_r, {"g1": ledger_c, "g2": ledger_c}, {"g1": ledger_r, "g2": ledger_r}, days, initial_equity=1.0)
    assert out["n_trigger_days"] == 2 and sorted(out["groups"]) == ["g1", "g2"]
    x = out["groups"]["g1"]
    # 直接相加：Σ_触发日 r = (0.01 − 0.005) + (−0.01 − 0.01) = −0.015 → −150 bp
    assert x["direct_sum_bp"]["delta"] == pytest.approx(-150.0) and x["direct_sum_bp"]["cell"] == pytest.approx(0.0) and x["direct_sum_bp"]["ref"] == pytest.approx(150.0)
    # 初始净值贡献：Σ_触发日 (E_d − E_{d−1})，两边各自按自己的日初净值
    expected_c = (nav_c[0] - 1.0) + (nav_c[2] - nav_c[1])
    expected_r = (nav_r[0] - 1.0) + (nav_r[2] - nav_r[1])
    assert x["nav_contribution_bp"]["cell"] == pytest.approx(expected_c * 1e4) and x["nav_contribution_bp"]["ref"] == pytest.approx(expected_r * 1e4)
    assert x["nav_contribution_bp"]["delta"] == pytest.approx((expected_c - expected_r) * 1e4) and x["nav_contribution_bp"]["delta"] != pytest.approx(-150.0)
    assert x["nav_identity_max_abs"] <= 1e-12 and x["nav_start_min"] == 1.0 and x["nav_start_max"] == pytest.approx(nav_c[1])
    bad = {"g1": ledger_c.with_columns(pl.lit(1.05).alias("equity"))}  # 账本权益与汇总 daily_returns 对不上 → 拒绝
    with pytest.raises(AssertionError, match="对不上"):
        p32fix.trigger_day_two_units(daily_c, daily_r, bad, {"g1": ledger_r}, days, initial_equity=1.0)
    with pytest.raises(ValueError, match="日期向量与参照不一致"):
        p32fix.trigger_day_two_units({"g1": (dates, returns_c)}, {"g1": (dates[::-1], returns_r)}, {"g1": ledger_c}, {"g1": ledger_r}, days, initial_equity=1.0)
    source = (REPO_ROOT / "src" / "joint" / "p32fix.py").read_text(encoding="utf-8")
    build_body, render_body = source.split("def render_p32fix")
    assert "trigger_day_two_units(" in build_body and "trigger_day_table" in build_body and "trigger_day_table" in render_body  # build 算出的对照表由 render 列出


def test_v2_docs_held_at_ignores_one_ulp_residuals() -> None:
    from tests.test_phase33_smallcap import _held_at

    when = datetime(2024, 3, 1, tzinfo=UTC)
    # BTC 已平仓却留 1-ULP 尾差 ~1e-17（Linux Polars 下的真实现象，如 -1.73e-18）：按 QTY_TOLERANCE 判零 → 不算持仓；ETH 仍持有
    fills = pl.DataFrame({"time": [datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC)] * 2,
                          "symbol": ["BTC", "BTC", "ETH", "ETH"], "qty_delta": [0.1, -0.1 + 2e-17, 0.2, -0.05]})
    net = fills.filter(pl.col("time") < when).group_by("symbol").agg(pl.col("qty_delta").sum().alias("net")).sort("symbol")
    assert abs(float(net["net"][0])) < bt.QTY_TOLERANCE and float(net["net"][0]) != 0.0  # BTC：非零尾差但小于容差
    assert _held_at(fills, when) == {"ETH"} and _held_at(fills[:2], when) == set()


def test_v2_docs_summary_names_the_baseline_groups_for_the_exit_at_h_bucket() -> None:
    text = (REPO_ROOT / "docs" / "PHASE33_SUMMARY.md").read_text(encoding="utf-8")
    line = next(item for item in text.splitlines() if "EXIT_AT_H" in item)
    assert "`REGIME_D` 基线 `g1 / g2 / g3` 分别为 `-176.3 / -201.2 / -210.4 bp`" in line and "M3 / CTRL / sqgate 三组" not in line
    landed = json.loads((REPO_ROOT / "reports" / "joint" / "phase32_arch_breakthrough" / "comparison_p32fix.json").read_text(encoding="utf-8"))
    buckets = landed["fixes"]["selloff"]["cells"]["p32_selloff_open50_regd"]["reconcile"]["groups"]
    assert [round(buckets[g]["buckets_bp"]["EXIT_AT_H"], 1) for g in ("g1", "g2", "g3")] == [-176.3, -201.2, -210.4]  # 文案数字由落盘 JSON 来
