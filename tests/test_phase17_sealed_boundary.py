"""阶段十七-ENG 补充包 S1：``T3_GUARD`` 对比的封存边界——降杠杆触发次数与交叉核对截到 ``2026-05-31 23:00 UTC``，
封存区（``2026-06-01`` 起）的账本行一行都不读（docs/PHASE17_ENG_SUPPLEMENT_SPEC.md S1）。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from src.config import DEV_SEALED_FROM, REPO_ROOT, UTC
from src.indep_ai import report as ar
from src.joint import compare_p12b as cb

SEAL_END = DEV_SEALED_FROM - timedelta(hours=1)  # 2026-05-31 23:00 UTC
HOURLY = {"timestamp": pl.Datetime("ms", "UTC"), "equity": pl.Float64, "perp_gross_notional": pl.Float64, "futures_equity": pl.Float64, "margin_ratio": pl.Float64, "margin_guard": pl.Boolean}
GARBAGE = "2026-06-01T00:00:00.000+0000,SEALED\nnot,a,ledger\nthis,must,never,be,parsed\n"
START_DEV, END_DEV, END_DEV_STORED = datetime(2023, 12, 1, tzinfo=UTC), DEV_SEALED_FROM - timedelta(hours=1), datetime(2026, 11, 30, 23, tzinfo=UTC)
START_EARLY, END_EARLY_STORED = datetime(2021, 2, 1, tzinfo=UTC), datetime(2022, 11, 30, 23, tzinfo=UTC)
GUARD = {"mode": "all_perp_deleverage", "trigger_leverage": 2.5, "target_leverage": 2.0}
# run_id -> (入库目录, 是否联合层多集成组, 回放起点, 入库回放终点, 有无保证金警戒, 重复单元)
RUNS: dict[str, tuple[str, bool, datetime, datetime, bool, list[str]]] = {
    "p9_ctrl_t3_acct_svol": ("reports/portfolio", False, START_DEV, END_DEV_STORED, False, ["rule"]),
    "p14_t3_guard_dev": ("reports/joint", False, START_DEV, END_DEV, True, ["rule"]),
    "p12b_quad_q1_guard": ("reports/joint", True, START_DEV, END_DEV_STORED, True, ["g1", "g2", "g3"]),
    "p12b_blind_t3": ("reports/joint", False, START_EARLY, END_EARLY_STORED, False, ["rule"]),
    "p14_t3_guard_blind_early": ("reports/joint", False, START_EARLY, END_EARLY_STORED, True, ["rule"]),
    "p12b_blind_q1_guard": ("reports/joint", True, START_EARLY, END_EARLY_STORED, True, ["g1", "g2", "g3"]),
}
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
    """一份伪造的入库汇总：全回放窗的指标、逐日收益（联合层逐集成组）、逐年净值（纯规则）与触发次数。"""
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


def _tree(root: Path, sealed: str) -> dict[str, dict[str, Rows]]:
    paths: dict[str, dict[str, Rows]] = {}
    for run_id, (folder, joint, start, end, guard, units) in RUNS.items():
        paths[run_id] = {unit: _path([start + timedelta(hours=k) for k in range(int((end - start).total_seconds() // 3600) + 1)], 0.3 * i) for i, unit in enumerate(units)}
        (root / folder / run_id).mkdir(parents=True)
        (root / "outputs" / run_id).mkdir(parents=True)
        for unit, rows in paths[run_id].items():
            name = "hourly_ledger.csv" if unit == ("g2" if joint else "rule") else f"{unit}_hourly_ledger_cost0.0800.csv"
            (root / "outputs" / run_id / name).write_text(_ledger_text(rows, sealed), encoding="utf-8", newline="\n")
        (root / folder / run_id / "summary.json").write_text(json.dumps(ar.jsonable(_landed(run_id, paths[run_id], joint, start, end, guard))), encoding="utf-8")
        resolved = {"carry": {"account": {"initial_equity": 1.0}}, "margin_guard": GUARD if guard else None}
        (root / folder / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"resolved": resolved}), encoding="utf-8")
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
    """入库汇总里覆盖封存月份的数字（全窗指标、2026-06-01 起的逐日收益、2026 年的逐年净值、全窗触发次数、四腿损益）一律换成垃圾。"""
    for run_id, (folder, joint, _, end, _, _) in RUNS.items():
        if end <= SEAL_END:
            continue
        path = root / folder / run_id / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        if joint:
            for unit in summary["groups"].values():
                level = unit["levels"][cb.P14_GUARD_BASE]
                level["daily"]["returns"] = [None if date >= DEV_SEALED_FROM.date().isoformat() else value for date, value in zip(level["daily"]["dates"], level["daily"]["returns"], strict=True)]
                level["metrics"], level["account"] = None, None
            summary["metrics"], summary["pillars"] = None, None
        else:
            summary["yearly"] = [dict(item, nav=None) if str(item["end_date"]) >= DEV_SEALED_FROM.date().isoformat() else item for item in summary["yearly"]]
            summary["metrics"] = None
        path.write_text(json.dumps(summary), encoding="utf-8")


@pytest.mark.slow
def test_t3_guard_comparison_never_reads_rows_at_or_after_the_seal(tmp_path, monkeypatch):
    built: dict[str, tuple[dict, list]] = {}
    for sealed in ("clean", "absent", "garbage", "extreme"):
        root = tmp_path / sealed
        paths = _tree(root, sealed)
        if sealed == "extreme":
            _poison_landed(root)
        seen = _spy(monkeypatch)
        data = cb.build_p14_t3_guard_comparison(root)["data"]
        data.pop("created_at")
        built[sealed] = (json.loads(json.dumps(ar.jsonable(data))), list(seen), paths)
    for sealed in ("absent", "garbage", "extreme"):  # 封存区的账本行与入库汇总里封存月份的数字换成什么都不影响结果
        assert built[sealed][0] == built["clean"][0], sealed
    data, seen, paths = built["extreme"]
    assert {run_id for run_id, _, _ in seen} == set(RUNS)
    for run_id, until, last in seen:  # 读进来的每一本账本都不晚于封存起点前一小时；越过封存起点的运行显式带 until
        assert last <= SEAL_END and (until == SEAL_END) == (RUNS[run_id][3] > SEAL_END), (run_id, until, last)
    for key in ("dev", "blind_early"):
        rows = data["windows"][key]["rows"]
        assert [row["label"] for row in rows] == ["T3_ASVOL", "T3_GUARD", "Q1_GUARD"]
        for row in rows:
            crosses = row["crosses_seal"]
            _, joint, _, end, guard, units = RUNS[row["run_id"]]
            assert crosses == (end > SEAL_END) and row["ledger_read_until"] == min(end, SEAL_END).isoformat()
            if guard:
                assert row["deleverage_triggers_by_unit"] == {unit: _trigger_count(paths[row["run_id"]][unit], min(end, SEAL_END)) for unit in units}
            else:
                assert row["deleverage_triggers_by_unit"] is None
            assert {unit: part["scope"] for unit, part in row["cross_check"].items()} == dict.fromkeys(units, "sealed_truncated" if crosses else "full_window")
            assert ("ai_pillars" in row) == (joint and not crosses)
    assert data["seal_end"] == SEAL_END.isoformat()
    assert "2026-05-31 23:00 UTC" in cb.build_p14_t3_guard_comparison(tmp_path / "clean")["markdown"]


@pytest.mark.slow
def test_t3_guard_comparison_refuses_numbers_that_disagree_before_the_seal(tmp_path):
    root = tmp_path / "tree"
    _tree(root, "absent")

    def tamper(run_id: str, mutate, expected: str) -> None:
        path = root / RUNS[run_id][0] / run_id / "summary.json"
        text = path.read_text(encoding="utf-8")
        summary = json.loads(text)
        mutate(summary)
        path.write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(ValueError, match=expected):
            cb.build_p14_t3_guard_comparison(root)
        path.write_text(text, encoding="utf-8")

    for run_id, mutate, expected in (
        ("p12b_quad_q1_guard", lambda s: s["groups"]["g1"]["levels"][cb.P14_GUARD_BASE]["daily"]["returns"].__setitem__(0, 0.5), "入库逐日收益"),
        ("p9_ctrl_t3_acct_svol", lambda s: s["yearly"][1].__setitem__("nav", 9.0), "入库逐年净值"),
        ("p14_t3_guard_dev", lambda s: s["account"].__setitem__("deleverage_n_triggers", 7), "降杠杆触发次数"),
    ):
        tamper(run_id, mutate, expected)
    ledger = root / "outputs" / "p12b_quad_q1_guard" / "hourly_ledger.csv"  # 越过封存起点的运行：账本必须覆盖到封存起点前的最后一小时
    text = ledger.read_text(encoding="utf-8")
    ledger.write_text("\n".join(text.rstrip("\n").split("\n")[:-3]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="封存起点前的最后一小时"):
        cb.build_p14_t3_guard_comparison(root)


@pytest.mark.slow
def test_landed_t3_guard_report_is_reproduced_with_the_seal_truncated():
    folder = REPO_ROOT / "reports" / "joint" / "phase14_t3_guard"
    if not (folder / "comparison.json").exists() or not all((REPO_ROOT / "outputs" / run_id / "hourly_ledger.csv").exists() for run_id in RUNS):
        pytest.skip("需要已入库的 phase14_t3_guard 对比与六场的本地账本（不入库明细）")
    report = cb.build_p14_t3_guard_comparison(REPO_ROOT)
    landed = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    mine = json.loads(json.dumps(ar.jsonable(report["data"])))
    mine.pop("created_at")
    landed.pop("created_at")
    assert mine == landed
    assert _without(report["markdown"], "- 生成时间") == _without((folder / "comparison.md").read_text(encoding="utf-8"), "- 生成时间")
    assert landed["seal_end"] == SEAL_END.isoformat()
    for block in landed["windows"].values():
        for row in block["rows"]:
            assert row["crosses_seal"] == (row["stored_window"]["oos_end"] > SEAL_END.isoformat())
