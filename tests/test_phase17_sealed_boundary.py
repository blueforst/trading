"""阶段十七-ENG 补充包 S1：``T3_GUARD`` 对比的封存边界——降杠杆触发次数与交叉核对的右端不超过 ``2026-05-31 23:00 UTC``，
封存区（``2026-06-01`` 起）的账本行一行都不读（docs/PHASE17_ENG_SUPPLEMENT_SPEC.md S1）。

阶段二十二-FIX 第三轮独立验收（封存隔离覆盖测试调用链）：生产入口与测试共用同一道来源核验（``compare_p12b.p14_source_verdicts``）——

* 登记（入库配置快照的 ``config.data.end``）越过开发窗右端的来源在打开任何入库汇总之前拒绝（合成材料里把两个开发窗运行登记成 ``2026-11-30``，
  与真机上这两场一样）；
* 通过核验的来源登记在窗内，但文件可以物理越过封存线：账本一律只读到封存起点前最后一小时，封存区的行（缺省 / 垃圾 / 高杠杆合法行）与入库汇总里
  封存月份的数字换成什么都不影响结果；
* 真机上六场的逐字复现是真实归档复现：``historical`` 档，来源核验不通过即 skip 并写明每个来源的判词，不靠原机恰好有六份文件就去读。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import DEV_SEALED_FROM, REPO_ROOT, UTC
from src.indep_ai import report as ar
from src.indep_ai.eval_common import SealedSourceError
from src.joint import compare_p12b as cb
from landed_paths import needs_p14_sources, p14_source_refusal

SEAL_END = DEV_SEALED_FROM - timedelta(hours=1)  # 2026-05-31 23:00 UTC
HOURLY = {"timestamp": pl.Datetime("ms", "UTC"), "equity": pl.Float64, "perp_gross_notional": pl.Float64, "futures_equity": pl.Float64, "margin_ratio": pl.Float64, "margin_guard": pl.Boolean}
GARBAGE = "2026-06-01T00:00:00.000+0000,SEALED\nnot,a,ledger\nthis,must,never,be,parsed\n"
START_DEV, END_DEV = datetime(2023, 12, 1, tzinfo=UTC), SEAL_END  # 开发对照窗：登记的回放终点恰是封存起点前最后一小时
PHYSICAL_END = datetime(2026, 11, 30, 23, tzinfo=UTC)  # 开发窗三个运行的账本「物理上」一直写到封存线之后：合成的跨窗材料（真机上这两场的登记也到这里）
START_EARLY, END_EARLY = datetime(2021, 2, 1, tzinfo=UTC), datetime(2022, 11, 30, 23, tzinfo=UTC)
GUARD = {"mode": "all_perp_deleverage", "trigger_leverage": 2.5, "target_leverage": 2.0}
# run_id -> (入库目录, 是否联合层多集成组, 登记的回放起点, 登记的回放终点, 有无保证金警戒, 重复单元)；登记的终点都在开发窗内
RUNS: dict[str, tuple[str, bool, datetime, datetime, bool, list[str]]] = {
    "p9_ctrl_t3_acct_svol": ("reports/portfolio", False, START_DEV, END_DEV, False, ["rule"]),
    "p14_t3_guard_dev": ("reports/joint", False, START_DEV, END_DEV, True, ["rule"]),
    "p12b_quad_q1_guard": ("reports/joint", True, START_DEV, END_DEV, True, ["g1", "g2", "g3"]),
    "p12b_blind_t3": ("reports/joint", False, START_EARLY, END_EARLY, False, ["rule"]),
    "p14_t3_guard_blind_early": ("reports/joint", False, START_EARLY, END_EARLY, True, ["rule"]),
    "p12b_blind_q1_guard": ("reports/joint", True, START_EARLY, END_EARLY, True, ["g1", "g2", "g3"]),
}
DEV_RUNS = ("p9_ctrl_t3_acct_svol", "p14_t3_guard_dev", "p12b_quad_q1_guard")
Rows = dict[str, list[datetime] | np.ndarray]


def _path(stamps: list[datetime], phase: float) -> Rows:
    """一条确定性的合成权益路径与账户列；第 1000 / 5000 / 9000 小时盘后杠杆超过 2.5×（触发线）。"""
    k = np.arange(len(stamps))
    equity = np.exp(np.cumsum(0.0004 * np.sin(0.37 * k + phase)))
    gross = 1.0 + 0.2 * np.sin(k / 97.0 + phase) + np.isin(k, [1000, 5000, 9000]) * 2.5
    futures = equity * (1.0 + 0.01 * phase)
    ratio = np.where(gross > 0.0, futures / np.where(gross > 0.0, gross, 1.0), np.nan)
    return {
        "timestamp": list(stamps), "equity": equity, "perp_gross_notional": gross, "futures_equity": futures, "margin_ratio": ratio,
        "margin_guard": (gross > 0.0) & (ratio < 0.3),
    }


def _frame(rows: Rows, until: datetime | None = None) -> pl.DataFrame:
    keep = np.array([True] * len(rows["timestamp"])) if until is None else np.array([stamp <= until for stamp in rows["timestamp"]])
    data: dict[str, object] = {"timestamp": [stamp for stamp, k in zip(rows["timestamp"], keep, strict=True) if k]}
    data.update({key: value[keep] for key, value in rows.items() if key != "timestamp"})
    return pl.DataFrame(data, schema=HOURLY)


def _trigger_count(rows: Rows, until: datetime) -> int:
    """独立于被测代码重数：引擎规则 = 盘后 Perp_Gross > 0 且（保证金率 < 30% 或 Perp_Gross / Futures_Equity > 2.5）。"""
    count = 0
    for k, stamp in enumerate(rows["timestamp"]):  # type: ignore[assignment]
        if stamp > until:
            continue
        gross, futures = float(rows["perp_gross_notional"][k]), float(rows["futures_equity"][k])
        count += int(gross > 0.0 and (float(rows["margin_ratio"][k]) < 0.3 or (futures > 0.0 and gross / futures > 2.5)))
    return count


def _ledger_text(rows: Rows, sealed: str) -> str:
    """``sealed``：``clean`` 整本 / ``absent`` 截到封存起点前一小时 / ``garbage`` 其后是解析不了的文本 / ``extreme`` 其后是高杠杆的合法行。"""
    if sealed == "clean" or rows["timestamp"][-1] <= SEAL_END:  # 回放不越过封存起点的账本：封存区之后本来就没有行
        return _frame(rows).write_csv()
    head = _frame(rows, SEAL_END).write_csv()
    if sealed == "absent":
        return head
    if sealed == "garbage":
        return head + GARBAGE
    tail = [k for k, stamp in enumerate(rows["timestamp"]) if stamp > SEAL_END]  # type: ignore[assignment]
    extreme: Rows = {
        "timestamp": [rows["timestamp"][k] for k in tail], "equity": np.full(len(tail), 1e9), "perp_gross_notional": np.full(len(tail), 99.0),
        "futures_equity": np.ones(len(tail)), "margin_ratio": np.full(len(tail), 0.01), "margin_guard": np.ones(len(tail), dtype=bool),
    }
    return head + _frame(extreme).write_csv().split("\n", 1)[1]


def _daily(rows: Rows) -> dict[str, list]:
    closes: dict[str, list[float]] = {}
    for stamp, equity in zip(rows["timestamp"], rows["equity"], strict=True):  # type: ignore[assignment]
        closes.setdefault(stamp.date().isoformat(), []).append(float(equity))
    dates = sorted(closes)
    return {"dates": dates, "returns": [closes[d][-1] / (closes[p][-1] if p else 1.0) - 1.0 for d, p in zip(dates, [""] + dates[:-1], strict=True)]}


def _yearly(rows: Rows) -> list[dict]:
    stamps: list[datetime] = rows["timestamp"]  # type: ignore[assignment]
    out = []
    for year in sorted({stamp.year for stamp in stamps}):
        in_year = [(k, float(equity)) for k, (stamp, equity) in enumerate(zip(stamps, rows["equity"], strict=True)) if stamp.year == year]
        before = [float(equity) for stamp, equity in zip(stamps, rows["equity"], strict=True) if stamp.year < year]
        out.append({"year": year, "nav": in_year[-1][1] / (before[-1] if before else 1.0), "end_date": stamps[in_year[-1][0]].date().isoformat()})
    return out


def _landed(run_id: str, paths: dict[str, Rows], joint: bool, start: datetime, end: datetime, guard: bool) -> dict:
    """一份伪造的入库汇总：登记的回放窗上的指标、逐日收益（联合层逐集成组；开发窗三个运行的账本物理上写到了封存线之后，逐日收益也随之越过）、
    逐年净值（纯规则）与触发次数。"""
    summary: dict = {"run_id": run_id, "window": {"oos_start": start.isoformat(), "oos_end": end.isoformat()}}
    if joint:
        summary["units"], summary["median_unit"], summary["pillars"], summary["groups"] = list(paths), "g2", {"ai_pnl": 0.5}, {}
        for unit, rows in paths.items():
            summary["groups"][unit] = {"levels": {cb.P14_GUARD_BASE: {
                "metrics": cb.window_metrics(cb.window_path(_frame(rows), start, end, 1.0)), "daily": _daily(rows),
                "account": {"deleverage_n_triggers": _trigger_count(rows, end)},
            }}}
    else:
        rows = paths["rule"]
        summary["metrics"], summary["yearly"] = cb.window_metrics(cb.window_path(_frame(rows), start, end, 1.0)), _yearly(rows)
        if guard:
            summary["account"] = {"deleverage_n_triggers": _trigger_count(rows, end)}
    return summary


def _snapshot(start: datetime, end: datetime, guard: bool) -> str:
    resolved = {"carry": {"account": {"initial_equity": 1.0}}, "margin_guard": GUARD if guard else None}
    return yaml.safe_dump({"config": {"data": {"start": start.date().isoformat(), "end": end.isoformat()}}, "resolved": resolved})


def _tree(root: Path, sealed: str, *, registered: dict[str, datetime] | None = None) -> dict[str, dict[str, Rows]]:
    """合成世界：每个运行的账本写到它的「物理终点」（开发窗三个运行一直写到封存线之后），入库汇总与配置快照登记的是开发窗内的回放窗。
    ``registered`` 另给某些运行指定登记的数据右端（比如 ``2026-11-30``：越过开发窗右端的来源）。"""
    paths: dict[str, dict[str, Rows]] = {}
    for run_id, (folder, joint, start, end, guard, units) in RUNS.items():
        physical = PHYSICAL_END if start == START_DEV else end
        paths[run_id] = {unit: _path([start + timedelta(hours=k) for k in range(int((physical - start).total_seconds() // 3600) + 1)], 0.3 * i) for i, unit in enumerate(units)}
        (root / folder / run_id).mkdir(parents=True)
        (root / "outputs" / run_id).mkdir(parents=True)
        for unit, rows in paths[run_id].items():
            name = "hourly_ledger.csv" if unit == ("g2" if joint else "rule") else f"{unit}_hourly_ledger_cost0.0800.csv"
            (root / "outputs" / run_id / name).write_text(_ledger_text(rows, sealed), encoding="utf-8", newline="\n")
        (root / folder / run_id / "summary.json").write_text(json.dumps(ar.jsonable(_landed(run_id, paths[run_id], joint, start, end, guard))), encoding="utf-8")
        (root / folder / run_id / "config_snapshot.yaml").write_text(_snapshot(start, (registered or {}).get(run_id, end), guard), encoding="utf-8")
    return paths


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, datetime | None, datetime | None]]:
    """包住 ``read_ledger``：记下每本账本的 run_id、传入的 ``until`` 与读进来的最后一小时（多次调用只包真正的原函数一层）。"""
    seen: list[tuple[str, datetime | None, datetime | None]] = []
    original = getattr(cb.read_ledger, "_unspyed", cb.read_ledger)

    def read_ledger(path: Path, *, until: datetime | None = None) -> pl.DataFrame:
        frame = original(path, until=until)
        seen.append((Path(path).parent.name, until, frame["timestamp"].max() if frame.height else None))
        return frame

    read_ledger._unspyed = original  # type: ignore[attr-defined]
    monkeypatch.setattr(cb, "read_ledger", read_ledger)
    return seen


def _without(text: str, prefix: str) -> str:
    return "\n".join(line for line in text.split("\n") if not line.startswith(prefix))


class Probe(Exception):
    """反例探针：有人打开入库汇总或本地账本时立刻抛出。"""


def _probe(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """包住 ``Path.open``：记下每一次打开的文件；入库汇总（``summary.json``）与本地账本（``.csv``）一打开就抛 :class:`Probe`。"""
    opened: list[str] = []
    real = Path.open

    def spy(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        opened.append(self.as_posix())
        if self.name == "summary.json" or self.suffix == ".csv":
            raise Probe(self.as_posix())
        return real(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    return opened


def test_prefix_reader_stops_at_the_seal_and_never_parses_sealed_rows(tmp_path):
    stamps = [DEV_SEALED_FROM + timedelta(hours=k) for k in (-3, -2, -1, 0, 1, 2)]
    rows = _path(stamps, 0.0)
    (tmp_path / "clean.csv").write_text(_ledger_text(rows, "clean"), encoding="utf-8")
    expected = pl.read_csv(tmp_path / "clean.csv", schema_overrides=HOURLY).filter(pl.col("timestamp") <= SEAL_END)
    assert expected.height == 3 and expected["timestamp"].max() == SEAL_END
    for sealed in ("absent", "garbage", "extreme"):
        path = tmp_path / f"{sealed}.csv"
        path.write_text(_ledger_text(rows, sealed), encoding="utf-8")
        got = cb.read_ledger(path, until=SEAL_END)
        assert got.equals(expected) and got.schema == expected.schema, sealed
    assert cb.read_ledger(tmp_path / "clean.csv", until=SEAL_END).equals(expected)
    assert cb.read_ledger(tmp_path / "clean.csv", until=stamps[0] - timedelta(hours=1)).height == 0
    unsorted = tmp_path / "unsorted.csv"
    unsorted.write_text(_ledger_text({**rows, "timestamp": [stamps[0], stamps[2], stamps[1]] + stamps[3:]}, "absent"), encoding="utf-8")
    with pytest.raises(ValueError, match="严格升序"):
        cb.read_ledger(unsorted, until=SEAL_END)


def _poison_landed(root: Path) -> None:
    """入库汇总里覆盖封存月份的数字（2026-06-01 起的逐日收益、结束在封存线之后的逐年净值）一律换成垃圾：它们不得影响结果。"""
    for run_id, (folder, joint, *_rest) in RUNS.items():
        path = root / folder / run_id / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        if joint:
            for unit in summary["groups"].values():
                daily = unit["levels"][cb.P14_GUARD_BASE]["daily"]
                daily["returns"] = [None if date >= DEV_SEALED_FROM.date().isoformat() else value for date, value in zip(daily["dates"], daily["returns"], strict=True)]
        else:
            summary["yearly"] = [dict(item, nav=None) if str(item["end_date"]) >= DEV_SEALED_FROM.date().isoformat() else item for item in summary["yearly"]]
        path.write_text(json.dumps(summary), encoding="utf-8")


@pytest.mark.slow
def test_t3_guard_comparison_never_reads_rows_at_or_after_the_seal(tmp_path, monkeypatch):
    """合成跨窗材料：开发窗三个运行的账本与入库逐日收益物理上越过了封存线；封存区的行换成什么都不影响结果，账本一律只读到封存起点前最后一小时。"""
    built: dict[str, tuple[dict, list, dict]] = {}
    for sealed in ("clean", "absent", "garbage", "extreme"):
        root = tmp_path / sealed
        paths = _tree(root, sealed)
        if sealed == "extreme":
            _poison_landed(root)
        seen = _spy(monkeypatch)
        data = cb.build_p14_t3_guard_comparison(root)["data"]
        data.pop("created_at")
        built[sealed] = (json.loads(json.dumps(ar.jsonable(data))), list(seen), paths)
    for sealed in ("absent", "garbage", "extreme"):
        assert built[sealed][0] == built["clean"][0], sealed
    data, seen, paths = built["extreme"]
    assert {run_id: verdict["status"] for run_id, verdict in data["sources"].items()} == dict.fromkeys(RUNS, "within_dev_window")
    assert {run_id for run_id, _, _ in seen} == set(RUNS)
    for run_id, until, last in seen:  # 每一本账本都显式截到封存起点前最后一小时；读进来的最后一小时不晚于登记的回放终点
        assert until == SEAL_END and last == RUNS[run_id][3], (run_id, until, last)
    for run_id in DEV_RUNS:  # 这些账本物理上一直写到了封存线之后
        assert all(rows["timestamp"][-1] == PHYSICAL_END for rows in paths[run_id].values()), run_id
    for key in ("dev", "blind_early"):
        rows = data["windows"][key]["rows"]
        assert [row["label"] for row in rows] == ["T3_ASVOL", "T3_GUARD", "Q1_GUARD"]
        for row in rows:
            _, joint, _, end, guard, units = RUNS[row["run_id"]]
            assert row["ledger_read_until"] == end.isoformat() and "crosses_seal" not in row
            triggers = row["deleverage_triggers_by_unit"]
            if guard:
                assert triggers == {unit: _trigger_count(paths[row["run_id"]][unit], end) for unit in units}
            else:
                assert triggers is None
            assert {unit: part["scope"] for unit, part in row["cross_check"].items()} == dict.fromkeys(units, "full_window")
            assert ("ai_pillars" in row) == joint
    assert data["seal_end"] == SEAL_END.isoformat()
    markdown = cb.build_p14_t3_guard_comparison(tmp_path / "clean")["markdown"]
    assert "2026-05-31 23:00 UTC" in markdown and "`p9_ctrl_t3_acct_svol` within_dev_window（登记的数据右端 2026-05-31）" in markdown


@pytest.mark.slow
def test_t3_guard_comparison_refuses_numbers_that_disagree_with_the_landed_summary(tmp_path):
    def fresh(name: str) -> Path:
        root = tmp_path / name  # 每个反例各建一棵新树：合成树的来源在首次核验时登记身份，改过的汇总要在登记之前改
        _tree(root, "absent")
        return root

    def tampered(run_id: str, mutate) -> Path:
        root = fresh(f"summary-{run_id}")
        path = root / RUNS[run_id][0] / run_id / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        mutate(summary)
        path.write_text(json.dumps(summary), encoding="utf-8")
        return root

    for run_id, mutate, expected in (
        ("p12b_quad_q1_guard", lambda s: s["groups"]["g1"]["levels"][cb.P14_GUARD_BASE]["daily"]["returns"].__setitem__(0, 0.5), "入库逐日收益"),
        ("p9_ctrl_t3_acct_svol", lambda s: s["yearly"][1].__setitem__("nav", 9.0), "入库逐年净值"),
        ("p14_t3_guard_dev", lambda s: s["account"].__setitem__("deleverage_n_triggers", 7), "降杠杆触发次数"),
    ):
        with pytest.raises(ValueError, match=expected):
            cb.build_p14_t3_guard_comparison(tampered(run_id, mutate))
    for index, (run_id, longer) in enumerate((("p12b_quad_q1_guard", False), ("p14_t3_guard_blind_early", True))):  # 账本短了三小时 / 长于登记的回放窗三小时
        root = fresh(f"ledger-{index}")
        ledger = root / "outputs" / run_id / "hourly_ledger.csv"
        text = ledger.read_text(encoding="utf-8")
        extra = _frame(_path([END_EARLY + timedelta(hours=k) for k in (1, 2, 3)], 0.0)).write_csv().split("\n", 1)[1]
        ledger.write_text(text + extra if longer else "\n".join(text.rstrip("\n").split("\n")[:-3]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="最后一小时.*与入库汇总登记的回放终点.*对不上"):
            cb.build_p14_t3_guard_comparison(root)
    assert cb.build_p14_t3_guard_comparison(fresh("intact"))["data"]["windows"]["blind_early"]["rows"][1]["label"] == "T3_GUARD"


@pytest.mark.slow
def test_t3_guard_comparison_refuses_sources_registered_past_the_dev_window_before_opening_anything(tmp_path, monkeypatch):
    """拒绝：两个开发窗运行登记的数据右端是 ``2026-11-30``（与真机上这两场一样）——入库汇总与本地账本一个都不打开，只解析配置快照。"""
    root = tmp_path / "tree"
    _tree(root, "absent", registered={"p9_ctrl_t3_acct_svol": PHYSICAL_END, "p12b_quad_q1_guard": PHYSICAL_END})
    opened = _probe(monkeypatch)
    with pytest.raises(SealedSourceError) as refused:
        cb.build_p14_t3_guard_comparison(root)
    text = str(refused.value)
    assert "p9_ctrl_t3_acct_svol（sealed）" in text and "p12b_quad_q1_guard（sealed）" in text and "2026-11-30" in text and "p14_t3_guard_dev" not in text
    assert opened and all(Path(name).name == "config_snapshot.yaml" for name in opened), opened


def test_the_landed_reproduction_case_shares_the_source_gate_and_never_opens_a_sealed_summary(tmp_path, monkeypatch):
    """任务书第 4 节的最小复现：空的对比文件、六个空账本占位（存在性检查通过）、合成 T3 配置（右端 ``2026-11-30``）、占位汇总。
    生产入口与复现用例的装饰器先过同一道核验：第一个请求不再是 ``summary.json``。"""
    root = tmp_path
    (root / cb.P14_GUARD_DIR).mkdir(parents=True)
    (root / cb.P14_GUARD_DIR / "comparison.json").write_text("{}", encoding="utf-8")
    for run_id, (folder, _, start, end, guard, units) in RUNS.items():
        (root / folder / run_id).mkdir(parents=True)
        (root / "outputs" / run_id).mkdir(parents=True)
        for unit in units:
            name = "hourly_ledger.csv" if unit == "rule" else f"{unit}_hourly_ledger_cost0.0800.csv"
            (root / "outputs" / run_id / name).write_text("", encoding="utf-8")
        (root / folder / run_id / "summary.json").write_text("placeholder", encoding="utf-8")
        (root / folder / run_id / "config_snapshot.yaml").write_text(
            _snapshot(start, PHYSICAL_END if run_id in ("p9_ctrl_t3_acct_svol", "p12b_quad_q1_guard") else end, guard), encoding="utf-8"
        )
    opened = _probe(monkeypatch)
    with pytest.raises(SealedSourceError):
        cb.build_p14_t3_guard_comparison(root)
    reason = p14_source_refusal(root)  # 复现用例的装饰器（skip 原因）出自同一个函数
    assert reason.startswith("p9_ctrl_t3_acct_svol（sealed）") and "p12b_quad_q1_guard（sealed）" in reason
    assert opened and all(Path(name).name == "config_snapshot.yaml" for name in opened), opened
    marks = {mark.name for mark in test_landed_t3_guard_report_numbers_are_reproduced_from_verified_sources.pytestmark}
    assert {"historical", "skipif"} <= marks  # 日常档与 Gate 1 档都不选它；来源核验不通过时是 skip、不是读


def _numbers(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in (
        "label", "run_id", "units", "units_stats", "stored_window", "ledger_read_until", "sharpe", "max_drawdown", "min_margin_ratio", "max_leverage",
        "n_deleverage_triggers", "deleverage_triggers_by_unit",
    )}


@needs_p14_sources()
@pytest.mark.slow
def test_landed_t3_guard_report_numbers_are_reproduced_from_verified_sources():
    """真实归档复现（``historical`` 档）：六场的入库汇总与本地逐小时账本逐项复算，数字与已入库报告相同。只有六场都通过来源核验才会运行——
    实际读取的来源逐个登记在 ``data["sources"]``；本机 ``p9_ctrl_t3_acct_svol`` 与 ``p12b_quad_q1_guard`` 登记到 ``2026-11-30``，按封存红线 skip。"""
    folder = REPO_ROOT / "reports" / "joint" / "phase14_t3_guard"
    if not (folder / "comparison.json").exists():
        pytest.skip("需要已入库的 phase14_t3_guard 对比报告")
    report = cb.build_p14_t3_guard_comparison(REPO_ROOT)
    mine, landed = report["data"], json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert {run_id: verdict["status"] for run_id, verdict in mine["sources"].items()} == dict.fromkeys(RUNS, "within_dev_window")
    for key, block in mine["windows"].items():
        assert [_numbers(row) for row in block["rows"]] == [_numbers(row) for row in landed["windows"][key]["rows"]], key

