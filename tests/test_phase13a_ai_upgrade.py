"""阶段十三-A：独立 AI 线特征、币池与风控升级（docs/PHASE13A_AI_UPGRADE_SPEC.md）。

一、Phase 13 封存红线（AGENTS.md 第 6 节；docs/PHASE13_AGENTS_PATCH.md）：常量、数据入口断言、制度文档；
二、开发验证面板导出 ``build_p13a_dev_panels`` 与微结构扩展面板（规格书 2.2）；
三、默认关闭零回归（基线 4f78472 上抓取的黄金摘要）+ 训练 / 交易币池解耦；
四、崩盘防线：只看已闭合数据、只拦新方向为做多的开仓、反手降级、顺延指令撤销、空头不受限，决策那一根及之后的数据不可见；
五、20 维扩展特征的手算值、分块逐位不变、严格因果（扰动测试），横截面排名与排序高斯标签；
六、双树集成与特征重要性（规格书 3 实验 3 / 4.5）；
七、四份配置相对 A3 父配置只差登记过的键、全开关冒烟与报告；
八、横向对比（规格书第 4 ~ 5 节）在伪造的入库树上的手算核对、拒绝路径、趋势背离与命令行入口。
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
from landed_paths import write_rule_source
import yaml

from src.config import DEV_SEALED_FROM, FORWARD_SEALED_FROM, REPO_ROOT, UTC, assert_sealed, load_config, sealed_end
from src.data.panel_builder import read_panel
from src.data.synthetic import make_synthetic_panel
from src.data_ext.build import KLINE_SCHEMA, METRICS_SCHEMA
from src.data_ext.funding import EVENTS_SCHEMA
from src.data_ext.parsers import METRIC_COLUMNS
from src.data_ext.reader import aggregate_metrics_hourly
from src.indep_ai import backtester as bt
from src.indep_ai import dataset as ds
from src.indep_ai import models_tree as tr
from src.indep_ai import pipeline as ai
from src.indep_ai import universe as un
from src.joint import data_ext_adapter as adapter

HOUR = timedelta(hours=1)
DAY = 24 * HOUR
MINUTE = timedelta(minutes=1)
A3_CONFIG = REPO_ROOT / "configs" / "indep_ai" / "p11_ai_a3_rb2_ens_fund.yaml"
P13_CONFIGS = sorted((REPO_ROOT / "configs" / "indep_ai").glob("p13*.yaml"))
LAST_DEV_HOUR = datetime(2026, 5, 31, 23, tzinfo=UTC)


# ======================================================================================
# 一、Phase 13 封存红线
# ======================================================================================
def test_seal_constants_match_the_institutional_patch():
    assert DEV_SEALED_FROM == datetime(2026, 6, 1, tzinfo=UTC)
    assert FORWARD_SEALED_FROM == datetime(2026, 12, 1, tzinfo=UTC)
    assert adapter.SEALED_FROM == FORWARD_SEALED_FROM  # 阶段十二-B 的封存起点就是实盘前瞻封存区
    assert adapter.DEV_SEALED_FROM is DEV_SEALED_FROM and adapter.DEV_PANEL_END == LAST_DEV_HOUR


def test_sealed_end_accepts_the_last_hour_and_refuses_the_seal_and_later():
    assert sealed_end(LAST_DEV_HOUR, DEV_SEALED_FROM) == LAST_DEV_HOUR
    assert sealed_end(date(2026, 5, 31), DEV_SEALED_FROM) == LAST_DEV_HOUR  # 只给日期：取当天 23:00（含）
    assert sealed_end(datetime(2026, 5, 31, 23), DEV_SEALED_FROM) == LAST_DEV_HOUR  # naive 值按 UTC 处理
    shifted = datetime(2026, 6, 1, 0, 30, tzinfo=timezone(timedelta(hours=1)))  # 2026-05-31 23:30 UTC：先换算成 UTC 再比较
    assert sealed_end(shifted, DEV_SEALED_FROM) == LAST_DEV_HOUR + timedelta(minutes=30)
    with pytest.raises(ValueError):  # 2026-06-01 01:00 UTC+1 就是封存起点本身
        sealed_end(datetime(2026, 6, 1, 1, tzinfo=timezone(timedelta(hours=1))), DEV_SEALED_FROM)
    for bad in (DEV_SEALED_FROM, date(2026, 6, 1), datetime(2026, 12, 31, 23, tzinfo=UTC), None):
        with pytest.raises(ValueError):
            sealed_end(bad, DEV_SEALED_FROM)


def _stamps(*hours: datetime) -> pl.DataFrame:
    return pl.DataFrame({"timestamp": pl.Series(hours, dtype=pl.Datetime("ms", "UTC")), "symbol": ["X/USDT:USDT"] * len(hours)})


def test_assert_sealed_rejects_a_frame_that_reaches_the_seal():
    good = _stamps(LAST_DEV_HOUR - 5 * HOUR, LAST_DEV_HOUR)
    assert assert_sealed(good, DEV_SEALED_FROM, "panel") is None
    assert assert_sealed(good.head(0), DEV_SEALED_FROM, "空表") is None
    with pytest.raises(ValueError, match="封存起点之后"):
        assert_sealed(pl.concat([good, _stamps(DEV_SEALED_FROM)]), DEV_SEALED_FROM, "panel")
    with pytest.raises(ValueError, match="封存起点之后"):
        assert_sealed(_stamps(datetime(2026, 11, 30, 23, tzinfo=UTC)), DEV_SEALED_FROM, "panel")
    with pytest.raises(TypeError):
        assert_sealed([LAST_DEV_HOUR], DEV_SEALED_FROM, "not a frame")
    other = pl.DataFrame({"ts": [datetime(2026, 6, 1, tzinfo=UTC)]})
    with pytest.raises(ValueError, match="max\\(ts\\)"):
        assert_sealed(other, DEV_SEALED_FROM, "aux", column="ts")


def test_the_dev_seal_is_stricter_than_the_phase_12b_seal():
    assert adapter.dev_sealed_end(None) == LAST_DEV_HOUR
    assert adapter.dev_sealed_end(date(2026, 3, 15)) == datetime(2026, 3, 15, 23, tzinfo=UTC)
    late = datetime(2026, 11, 30, 23, tzinfo=UTC)
    assert adapter.sealed_end(late) == late  # 阶段十二-B 的读取右端：这份导出对它合法
    with pytest.raises(ValueError, match="越过封存起点"):
        adapter.dev_sealed_end(late)  # 阶段十三-A 的开发验证池：同一天已经越界
    with pytest.raises(ValueError, match="越过封存起点"):
        adapter.dev_sealed_end(DEV_SEALED_FROM)
    assert adapter.assert_dev_sealed(_stamps(LAST_DEV_HOUR), "dev panel") is None
    with pytest.raises(ValueError, match="封存起点之后"):
        adapter.assert_dev_sealed(_stamps(DEV_SEALED_FROM), "dev panel")


def test_agents_md_carries_the_three_partitions_and_the_code_level_clause():
    text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for token in (
        "## 6. 防泄露与样本外纪律", "2020-01-01 00:00 ~ 2026-05-31 23:00", "2026-06-01 00:00 ~ 2026-11-30 23:00", "`2026-12-01 00:00` 起",
        "开发与内部验证池（Dev / Validation Pool）", "封存盲测集（Locked Blind Holdout）", "实盘前瞻封存区（Forward Paper / Live Seal）",
        "DEV_SEALED_FROM", "max(timestamp) < sealed_from", "--unseal-blind-holdout", "不再作为新模型的盲测验收窗",
    ):
        assert token in text, token
    # 阶段十二-B 一行的旧表述已按只读前瞻例外调和：不再留下一句与新条款直接矛盾的「任何报告都不得读取」
    assert text.count("起的数据封存：任何面板、审计与报告都不得读取") == 0
    assert text.count("除阶段十三-B 的只读前瞻模拟盘") == 1
    section = text[text.index("## 6. "):]
    rows = [line.count("|") for line in section.splitlines() if line.startswith("|")]
    assert len(rows) >= 5 and len(set(rows)) == 1  # 表格每行的竖线数一致


@pytest.mark.parametrize("path", P13_CONFIGS, ids=[path.stem for path in P13_CONFIGS])
def test_p13_configs_declare_the_dev_seal_and_stay_inside_the_dev_pool(path: Path):
    cfg = load_config(path)
    assert cfg["data"]["sealed_from"] in (DEV_SEALED_FROM, DEV_SEALED_FROM.isoformat(), DEV_SEALED_FROM.strftime("%Y-%m-%d %H:%M:%S")), path.name
    params = ai.load_params(cfg, run_id="unit")
    assert params.sealed_from == DEV_SEALED_FROM
    assert params.data_end < DEV_SEALED_FROM and params.folds.oos_end < DEV_SEALED_FROM
    assert yaml.safe_load(ai.snapshot(cfg, params))["resolved"]["data"]["sealed_from"] == DEV_SEALED_FROM.isoformat()


def _panel_dir(root: Path, start: datetime, n_hours: int) -> Path:
    panel = make_synthetic_panel(n_symbols=30, n_hours=n_hours, start=start, seed=3)
    folder = root / "panel"
    adapter.write_monthly(panel, folder, file_name="data.parquet")
    return folder


def _cfg(folder: Path, **data: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config(A3_CONFIG))
    cfg["run"].update(name="p13_unit", output_dir=str(folder.parent / "outputs"), reports_dir=str(folder.parent / "reports"))
    cfg["data"] = {
        "panel_dir": str(folder), "start": "2026-04-01", "end": "2026-05-31 23:00:00", "btc_symbol": "BTC/USDT:USDT",
        "sealed_from": DEV_SEALED_FROM.isoformat(), **data,
    }
    cfg["folds"] = {
        "fit_start": "2026-04-20", "oos_start": "2026-05-01", "oos_end": "2026-05-31 23:00:00",
        "test_months": 1, "n_folds": 1, "val_days": 10, "purge_hours": 24,
    }
    return cfg


def test_a_sealed_run_reads_only_inside_the_dev_pool_and_refuses_to_cross_the_seal(tmp_path: Path):
    folder = _panel_dir(tmp_path, datetime(2026, 4, 1, tzinfo=UTC), 24 * 70)  # 合成面板一直铺到 2026-06-09：封存之后也有行
    cfg = _cfg(folder)
    params = ai.load_params(cfg, run_id="unit")
    assert params.sealed_from == DEV_SEALED_FROM
    world = ai.build_world(params, smoke=False)
    assert world.dense.end > LAST_DEV_HOUR and world.info["n_rows"] > 0  # 窗口右端是 2026-05-31 23:00 之后的第一个整点
    assert world.dense.time_of(world.dense.n_hours - 1) == LAST_DEV_HOUR
    with pytest.raises(ValueError, match="data.end"):  # 读取窗口越过封存起点：读面板之前就拒绝
        ai.build_world(ai.load_params(_cfg(folder, end="2026-06-02 23:00:00"), run_id="unit"), smoke=False)
    with pytest.raises(ValueError, match="data.end"):
        ai.build_world(ai.load_params(_cfg(folder, end="2026-06-01 00:00:00"), run_id="unit"), smoke=False)


def test_the_in_memory_panel_of_a_sealed_run_is_asserted_too(tmp_path: Path):
    panel = make_synthetic_panel(n_symbols=30, n_hours=24 * 61, start=datetime(2026, 4, 1, tzinfo=UTC), seed=3)
    params = ai.load_params(_cfg(tmp_path / "unused"), run_id="unit")
    world = ai.build_world(params, smoke=False, panel=panel)
    assert world.info["source"] == str(params.panel_dir) and world.dense.n_hours == 24 * 61
    leaked = pl.concat([panel, panel.tail(3).with_columns(pl.col("timestamp") + pl.duration(days=63))])
    with pytest.raises(ValueError, match="传入的内存面板"):
        ai.build_world(params, smoke=False, panel=leaked)
    with pytest.raises(ValueError, match="传入的内存面板"):  # 显式传入的 sealed_from 同样生效
        ai.build_world(dataclasses.replace(params, sealed_from=None), smoke=False, panel=leaked, sealed_from=DEV_SEALED_FROM)


def test_unsealed_runs_and_pre_phase_13_configs_are_untouched(tmp_path: Path):
    cfg = copy.deepcopy(load_config(A3_CONFIG))
    params = ai.load_params(cfg, run_id="unit")
    assert params.sealed_from is None and "sealed_from" not in yaml.safe_load(ai.snapshot(cfg, params))["resolved"]["data"]
    declared = copy.deepcopy(cfg)
    declared["data"]["sealed_from"] = DEV_SEALED_FROM.isoformat()
    sealed = ai.load_params(declared, run_id="unit")
    assert sealed.sealed_from == DEV_SEALED_FROM
    assert "sealed_from" in yaml.safe_load(ai.snapshot(declared, sealed))["resolved"]["data"]
    assert ai._reuse_signature(params) == ai._reuse_signature(sealed)  # 封存只是入口断言，不是预测的身份：不进复用核对


@pytest.mark.parametrize("name", ["p13_unit", "p14_unit", "p99_x"])
def test_phase_13_plus_runs_must_declare_the_dev_seal(name: str, tmp_path: Path):
    cfg = _cfg(tmp_path / "nope")
    cfg["run"]["name"] = name
    cfg["data"].pop("sealed_from")
    with pytest.raises(ValueError, match="必须显式声明 sealed_from"):
        ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())
    cfg["data"]["sealed_from"] = "2026-07-01 00:00:00"  # 声明了但不是制度锁定的那一个：同样拒绝
    with pytest.raises(ValueError, match="必须显式声明 sealed_from"):
        ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())


@pytest.mark.parametrize("name", ["p11_unit", "p12b_unit", "p9_unit", "unit"])
def test_older_run_names_need_no_seal(name: str):
    cfg = copy.deepcopy(load_config(A3_CONFIG))
    cfg["run"]["name"] = name
    assert ai.load_params(cfg, run_id="unit").sealed_from is None
    cfg["data"]["sealed_from"] = DEV_SEALED_FROM.isoformat()  # 旧阶段的运行也可以自愿声明：声明了就同样断言
    assert ai.load_params(cfg, run_id="unit").sealed_from == DEV_SEALED_FROM


@pytest.mark.slow
def test_a_sealed_smoke_run_goes_through_end_to_end_and_reports_the_seal(tmp_path: Path):
    cfg = _cfg(tmp_path / "unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=ai.rp.make_console())
    assert summary["smoke"] and summary["run_id"].startswith("smoke_")
    sealed = yaml.safe_load(ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg))))["resolved"]["data"]["sealed_from"]
    assert sealed == DEV_SEALED_FROM.isoformat()  # 快照里按 ISO 串落盘


def test_the_real_aux_panel_path_reads_the_monthly_partitions_and_asserts_the_seal(tmp_path: Path):
    """正式运行从磁盘读按月分区的扩展面板（冒烟走合成扩展面板，覆盖不到这条路径）：读到的值与写下的逐位相同、没有记录的槽位是 NaN，
    读到封存起点之后的记录直接报错。"""
    start, n_hours = datetime(2026, 4, 1, tzinfo=UTC), 24 * 20
    panel = make_synthetic_panel(n_symbols=8, n_hours=n_hours, start=start, seed=5)
    folder = _panel_dir(tmp_path, start, n_hours)
    values = {"premium_close": 0.001, "index_close": 99.0, "m5_oi_close": 123.0, "m5_oi_min_step_chg": 0.5, "m5_taker_ratio_q90_q10": 0.25,
              "m5_top_ls_acc_close": 1.5, "m5_global_ls_acc_close": 2.5, "m5_top_ls_pos_close": 3.5}
    kept = sorted(panel["symbol"].unique().to_list())[:3]  # 只给前三个合约扩展记录，其余整行 NaN
    aux = panel.filter(pl.col("symbol").is_in(kept)).select("symbol", "timestamp").with_columns(
        *[pl.lit(value, dtype=pl.Float64).alias(name) for name, value in values.items()],
        pl.lit(0.002, dtype=pl.Float64).alias("premium_high"), pl.lit(0.0005, dtype=pl.Float64).alias("premium_low"),
    )
    adapter.write_monthly(aux, tmp_path / "aux_panel", file_name="aux.parquet")
    cfg = _cfg(folder, aux_panel_dir=str(tmp_path / "aux_panel"))
    cfg["window"]["extended_features"] = True
    params = ai.load_params(cfg, run_id="unit")
    assert params.needs_aux and params.aux_panel_dir == tmp_path / "aux_panel"
    dense = un.build_dense(panel, params.data_start, params.data_end)
    mark = panel.select("symbol", "timestamp", "mark_close")
    loaded = ai.load_aux(dense, params, smoke=False, mark=mark)
    for name, value in values.items():
        column = loaded.column(name)
        assert np.nanmax(column) == np.nanmin(column) == value  # 有记录的两个合约处处是写下的值
    missing = [k for k, symbol in enumerate(dense.symbols) if symbol not in kept]
    assert len(missing) >= 5 and all(np.isnan(loaded.column(name)[missing]).all() for name in values)
    assert not np.isnan(loaded.mark_close).all() and np.isnan(loaded.mark_close[~dense.valid]).all()  # 标记价取自面板，缺线处 NaN
    leaked = aux.tail(1).with_columns(pl.lit(DEV_SEALED_FROM).cast(panel.schema["timestamp"]).alias("timestamp"))
    adapter.write_monthly(leaked, tmp_path / "aux_panel", file_name="leak.parquet")  # 读取窗口右端恰好是封存起点：这一行会被读到
    with pytest.raises(ValueError, match="扩展面板"):
        ai.load_aux(dense, dataclasses.replace(params, data_end=DEV_SEALED_FROM), smoke=False, mark=mark)


# ======================================================================================
# 二、开发验证面板导出（规格书 2.2）：微结构小时聚合、封存、断层改名与落盘读回
# ======================================================================================
FIVE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String, "create_time": pl.Datetime("ms", "UTC"), "file_day": pl.Date, "row_in_file": pl.Int32,
    **{name: pl.Float64 for name in METRIC_COLUMNS},
}
T0 = datetime(2021, 5, 10, tzinfo=UTC)  # 小时 H
MICRO_EQUIVALENCE = (  # (微结构聚合的列, 锁定 1H 聚合的列)：都取该小时最后一条有效记录 / 有效值的均值
    ("m5_oi_close", "oi_value_usd"), ("m5_taker_ratio_mean", "taker_ls_vol_ratio"), ("m5_top_ls_acc_close", "top_ls_acc_ratio"),
    ("m5_top_ls_pos_close", "top_ls_pos_ratio"), ("m5_global_ls_acc_close", "all_ls_acc_ratio"),
)


def _five(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=FIVE_SCHEMA, orient="row")


def _sample(symbol: str, ts: datetime, k: int, **values: float | None) -> tuple:
    """一条 5m metrics 记录：OI = (100 + k) 百万张、OI 价值 = 50 倍、大户 / 全局多空比 2 / 3 / 1、主动成交比 1 + 0.1k；``values`` 覆盖个别指标。"""
    base: dict[str, float | None] = {
        "sum_open_interest": 1e6 * (100 + k), "sum_open_interest_value": 5e7 * (100 + k), "count_toptrader_long_short_ratio": 2.0,
        "sum_toptrader_long_short_ratio": 3.0, "count_long_short_ratio": 1.0, "sum_taker_long_short_vol_ratio": 1.0 + 0.1 * k,
    }
    merged = base | values
    return (symbol, ts, ts.date(), k, *(merged[name] for name in METRIC_COLUMNS))


def test_micro_hourly_aggregation_matches_hand_values_and_the_locked_hourly_rule():
    frame = _five(
        [_sample("A/USDT:USDT", T0 + 5 * k * MINUTE, k) for k in range(12)]
        + [
            _sample("A/USDT:USDT", T0 + HOUR, 0),  # 下一小时的整点样本：不属于 H
            _sample("A/USDT:USDT", T0 + 10 * MINUTE, 1, **dict.fromkeys(METRIC_COLUMNS)),  # 重复 (symbol, create_time)：有效列更少，落选
            _sample("A/USDT:USDT", T0 + 20 * MINUTE, 4, sum_open_interest=0.0, sum_open_interest_value=0.0),  # 重复且 OI 无效：落选
        ]
    )
    hourly, stats = adapter.aggregate_micro_hourly(frame)
    assert hourly.columns == ["symbol", "timestamp", *adapter.MICRO_COLUMNS] and hourly.height == 1
    row = hourly.row(0, named=True)
    taker = np.array([1.0 + 0.1 * k for k in range(12)])
    top, mid, low = taker.max(), np.median(taker), taker.min()
    assert row["symbol"] == "A/USDT:USDT" and row["timestamp"] == T0
    assert row["m5_oi_close"] == 5e7 * 111.0  # 最后一条有效记录
    assert row["m5_oi_min_step_chg"] == pytest.approx(1.0 / 110.0)  # 相邻 5m 单步 1/100 … 1/110 的最小值
    assert row["m5_taker_ratio_mean"] == pytest.approx(taker.mean())
    assert row["m5_taker_ratio_q90_q10"] == pytest.approx(np.quantile(taker, 0.9) - np.quantile(taker, 0.1))  # 线性插值分位数
    assert row["m5_taker_ratio_skew_proxy"] == pytest.approx(((top - mid) - (mid - low)) / (top - low + 1e-8))
    assert (row["m5_top_ls_acc_close"], row["m5_top_ls_pos_close"], row["m5_global_ls_acc_close"]) == (2.0, 3.0, 1.0)
    assert stats == {"n_raw_rows": 15, "n_outside_window": 0, "n_duplicates_removed": 2, "n_hours": 1, "n_hours_below_min_samples": 1}
    locked, locked_stats = aggregate_metrics_hourly(frame)  # 与锁定的 1H 聚合走同一套前置步骤
    assert locked_stats["n_duplicates_removed"] == stats["n_duplicates_removed"] and locked.height == 2  # 1H 聚合对 H+1:00 那 1 条也出行
    theirs = locked.filter(pl.col("timestamp") == T0).row(0, named=True)
    assert (theirs["n_samples_5m"], theirs["oi_value_usd"], theirs["taker_ls_vol_ratio"]) == (12, row["m5_oi_close"], row["m5_taker_ratio_mean"])
    assert (theirs["top_ls_acc_ratio"], theirs["top_ls_pos_ratio"], theirs["all_ls_acc_ratio"]) == (2.0, 3.0, 1.0)


def test_micro_hourly_aggregation_agrees_with_the_locked_hourly_rule_on_random_data():
    rng = np.random.default_rng(13)
    rows: list[tuple] = []
    for day in range(3):
        for k in range(288):
            for symbol in ("A/USDT:USDT", "B/USDT:USDT"):
                if rng.random() < 0.05:
                    continue
                values = [float(rng.lognormal(10, 0.02)), float(rng.lognormal(16, 0.02)), float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.5, 3.0)),
                          float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.6, 1.8))]
                if rng.random() < 0.05:
                    values[int(rng.integers(0, 6))] = 0.0
                ts = T0 + timedelta(days=day) + 5 * k * MINUTE
                rows.append((symbol, ts, ts.date(), k, *values))
                if rng.random() < 0.02:
                    rows.append((symbol, ts, ts.date(), k + 1000, *(None for _ in METRIC_COLUMNS)))
    frame = _five(rows)
    hourly, stats = adapter.aggregate_micro_hourly(frame)
    locked, locked_stats = aggregate_metrics_hourly(frame)
    assert stats["n_duplicates_removed"] == locked_stats["n_duplicates_removed"] > 0 and stats["n_hours_below_min_samples"] == 0
    joined = hourly.join(locked, on=["symbol", "timestamp"], how="left")
    assert joined.height == hourly.height == 3 * 24 * 2 and locked.height >= hourly.height  # 1H 聚合对不足 6 条的小时也出行
    for mine, theirs in MICRO_EQUIVALENCE:
        for a, b in zip(joined[mine], joined[theirs], strict=True):
            assert (a is None and b is None) or abs(a - b) <= 1e-12 * max(1.0, abs(b)), (mine, a, b)
    deduped, _ = adapter._locked_micro_window(frame)
    stamps = {int(hour): datetime.fromtimestamp(hour / 1000, tz=UTC) for hour in deduped["_hour"].unique().to_list()}
    worst = 0.0
    for (symbol, hour), part in deduped.group_by(["symbol", "_hour"]):
        values = part["sum_taker_long_short_vol_ratio"].drop_nulls().to_numpy()
        if values.size >= 2:  # q90 − q10：逐小时与 numpy 的线性插值分位数一致
            mine = hourly.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == stamps[int(hour)]))
            assert mine.height == 1
            worst = max(worst, abs(mine["m5_taker_ratio_q90_q10"][0] - (np.quantile(values, 0.9) - np.quantile(values, 0.1))))
    assert worst <= 1e-12


def test_micro_hours_with_fewer_than_six_valid_records_are_dropped_and_steps_need_exact_adjacency():
    frame = _five(
        [_sample("A/USDT:USDT", T0 + 5 * k * MINUTE, k) for k in range(5)]  # 只有 5 条有效记录：整小时不出行
        + [_sample("B/USDT:USDT", T0 + 5 * k * MINUTE, k) for k in (0, 1, 3, 4, 5, 6)]  # 缺了 :10：:05 与 :15 相隔 10 分钟，不算相邻 5m
    )
    hourly, stats = adapter.aggregate_micro_hourly(frame)
    assert hourly.height == 1 and stats["n_hours_below_min_samples"] == 1 and stats["n_hours"] == 1
    row = hourly.row(0, named=True)
    assert row["symbol"] == "B/USDT:USDT" and row["m5_oi_close"] == 5e7 * 106.0
    assert row["m5_oi_min_step_chg"] == pytest.approx(1.0 / 105.0)  # :15→:20 … :25→:30 里的最小单步；:05→:15 跨了缺口，不计
    empty, zero = adapter.aggregate_micro_hourly(_five([]))
    assert empty.shape == (0, 10) and empty.schema == adapter.MICRO_SCHEMA and set(zero.values()) == {0}


class _MicroReader:
    """只实现 ``metrics_5m`` 的假日读取器：按调用顺序吐出预先准备的月份行（用完后返回空表），并记下每次的取窗。"""

    def __init__(self, frames: list[pl.DataFrame]) -> None:
        self.frames, self.calls = frames, []

    def metrics_5m(self, *, start: datetime, end: datetime) -> pl.DataFrame:
        self.calls.append((start, end))
        return self.frames.pop(0) if self.frames else pl.DataFrame(schema=FIVE_SCHEMA)


def test_read_micro_hourly_reads_month_by_month_inside_the_dev_pool():
    may = T0.replace(day=1)
    rows = [_sample("A/USDT:USDT", may + 5 * k * MINUTE, k) for k in range(12)] + [_sample("A/USDT:USDT", T0 + 5 * k * MINUTE, k) for k in range(12)]
    reader = _MicroReader([_five(rows)])
    hourly, totals = adapter.read_micro_hourly(reader, start=may, end="2026-05-31 23:00:00")
    assert hourly.height == 2 and totals["n_raw_rows"] == 24 and totals["n_hours"] == 2
    last = lambda day: day.replace(hour=23) + 59 * MINUTE + timedelta(seconds=59, milliseconds=999)  # noqa: E731 - 当月最后一个小时的最末一毫秒
    assert reader.calls[:2] == [(may, last(may.replace(day=31))), (datetime(2021, 6, 1, tzinfo=UTC), last(datetime(2021, 6, 30, tzinfo=UTC)))]
    assert len(reader.calls) == 61 and reader.calls[-1] == (datetime(2026, 5, 1, tzinfo=UTC), last(datetime(2026, 5, 31, tzinfo=UTC)))  # 2021-05 ~ 2026-05
    assert [ts for ts in hourly["timestamp"]] == [may, T0]


def test_read_micro_hourly_refuses_to_read_past_the_dev_seal_and_drops_incomplete_hours():
    sealed_row = _five([_sample("A/USDT:USDT", datetime(2026, 6, 1, tzinfo=UTC), k) for k in range(12)])
    with pytest.raises(ValueError, match="封存被破坏"):
        adapter.read_micro_hourly(_MicroReader([sealed_row]), start=datetime(2026, 5, 31, 23, tzinfo=UTC), end=None)
    reader = _MicroReader([sealed_row])
    with pytest.raises(ValueError, match="越过封存起点"):
        adapter.read_micro_hourly(reader, start=T0, end="2026-06-01 00:00:00")  # 右端越过开发验证池：一个字节都不读
    assert reader.calls == []
    may = T0.replace(day=1)
    rows = [_sample("A/USDT:USDT", may + 5 * k * MINUTE, k) for k in range(12)] + [_sample("A/USDT:USDT", T0 + 5 * k * MINUTE, k) for k in range(12)]
    hourly, _ = adapter.read_micro_hourly(_MicroReader([_five(rows)]), start=may + 30 * MINUTE, end="2021-05-31 23:00:00")
    assert [ts for ts in hourly["timestamp"]] == [T0]  # 05-01 00:00 这个小时的 [00:00, 00:55] 没有整个落在窗口里：不出行


def _lay_out(root: Path, dataset: str, frame: pl.DataFrame, time_col: str) -> None:
    """按 data_ext 的分区布局写盘：``binance/<dataset>/year=YYYY/month=MM/<VISION_SYMBOL>.parquet``（K 线类带 source，metrics 带 5m 溯源列）。"""
    schema = METRICS_SCHEMA if dataset == "metrics_5m" else KLINE_SCHEMA
    stamped = frame.with_columns(_year=pl.col(time_col).dt.year(), _month=pl.col(time_col).dt.month())
    for (symbol, year, month), part in stamped.partition_by(["symbol", "_year", "_month"], as_dict=True).items():  # type: ignore[union-attr]
        folder = root / "binance" / dataset / f"year={year}" / f"month={month:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        typed = part.drop("_year", "_month").select(
            [pl.col(name).cast(dtype, strict=False) if name in part.columns else pl.lit(None, dtype=dtype).alias(name) for name, dtype in schema.items()]
        )
        typed.write_parquet(folder / f"{symbol.split('/')[0]}USDT.parquet")


START = datetime(2021, 5, 1, tzinfo=UTC)
END = datetime(2021, 5, 31, 23, tzinfo=UTC)
HOURS = [START + h * HOUR for h in range(31 * 24)]
STRAY = datetime(2026, 6, 1, tzinfo=UTC)  # 封存之后的一条野行：每个数据集都放一条，导出时一个都不该被读到
FROZEN_HOUR = datetime(2021, 5, 15, 5, tzinfo=UTC)  # AAA 的一行零成交占位
BREAK = datetime(2021, 5, 12, tzinfo=UTC)  # LUNA 现货同名复用断层的起点


def _klines(symbol: str, stamps: list[datetime], close: list[float]) -> pl.DataFrame:
    n = len(stamps)
    frame = pl.DataFrame(
        {
            "symbol": symbol, "open_time": pl.Series([*stamps, STRAY], dtype=KLINE_SCHEMA["open_time"]), "open": [*close, close[-1]],
            "high": [c * 1.01 for c in close] + [close[-1]], "low": [c * 0.99 for c in close] + [close[-1]], "close": [*close, close[-1]],
            "volume": [10.0] * (n + 1), "count": [5] * (n + 1), "taker_buy_volume": [5.0] * (n + 1), "source": "monthly",
        }
    )
    return frame.with_columns(quote_volume=pl.col("close") * pl.col("volume"), taker_buy_quote_volume=pl.col("close") * pl.col("taker_buy_volume"))


def _prices(root: Path, dataset: str, symbol: str, close: list[float], high: list[float] | None = None, low: list[float] | None = None) -> None:
    """一份价格类 K 线数据集（标记价 / 指数价 / 溢价指数）：``high`` / ``low`` 不给时按收盘价占位（导出只读这三类数据集的 close）。"""
    ups, downs = high or close, low or close
    frame = pl.DataFrame(
        {"symbol": symbol, "open_time": [*HOURS, STRAY], "open": [*close, close[-1]], "high": [*ups, ups[-1]], "low": [*downs, downs[-1]],
         "close": [*close, close[-1]], "source": "monthly"}
    )
    _lay_out(root, dataset, frame, "open_time")


def _fake_data_ext(root: Path) -> None:
    """两个永续（AAA 全程有成交、含一行零成交占位；LUNA 在 05-12 被新资产同名复用）+ 现货 + 标记价 / 指数价 / 溢价指数 + 5m metrics + 资金费。"""
    aaa_close = [100.0 + h for h in range(len(HOURS))]
    aaa = _klines("AAA/USDT:USDT", HOURS, aaa_close).with_columns(  # 05-15 05:00：已下架式的零成交占位行（价格照旧、量与额都是 0）
        pl.when(pl.col("open_time") == FROZEN_HOUR).then(0.0).otherwise(pl.col(name)).alias(name)
        for name in ("volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume")
    )
    luna = _klines("LUNA/USDT:USDT", HOURS, [1.0] * len(HOURS))
    _lay_out(root, "um_klines_1h", pl.concat([aaa, luna], how="vertical"), "open_time")
    old_luna = [stamp for stamp in HOURS if stamp < BREAK - DAY]  # 05-11 整天缺线（缺口 25 小时），05-12 起收盘价 × 50：断层
    new_luna = [stamp for stamp in HOURS if stamp >= BREAK]
    spot_luna = _klines("LUNA/USDT", [*old_luna, *new_luna], [1.0] * len(old_luna) + [50.0] * len(new_luna))
    _lay_out(root, "spot_klines_1h", pl.concat([_klines("AAA/USDT", HOURS, [1.0] * len(HOURS)), spot_luna], how="vertical"), "open_time")
    premium = [0.0001 + h * 1e-6 for h in range(len(HOURS))]
    for symbol, close in (("AAA/USDT:USDT", aaa_close), ("LUNA/USDT:USDT", [1.0] * len(HOURS))):
        _prices(root, "um_mark_price_1h", symbol, [c * 1.0005 for c in close])
        _prices(root, "um_index_price_1h", symbol, close)
        _prices(root, "um_premium_index_1h", symbol, premium, high=[p * 2.0 for p in premium], low=[p / 2.0 for p in premium])
    rows: list[tuple] = []
    for stamp in HOURS:
        for symbol, count in (("AAA/USDT:USDT", 12), ("LUNA/USDT:USDT", 5)):  # LUNA 每小时只有 5 条：微结构字段整行 NaN
            rows += [_sample(symbol, stamp + 5 * k * MINUTE, k) for k in range(count)]
    _lay_out(root, "metrics_5m", _five(rows), "create_time")
    funding = pl.DataFrame(
        {"symbol": ["AAA/USDT:USDT", "LUNA/USDT:USDT", "AAA/USDT:USDT"], "calc_time": [HOURS[24], HOURS[55], STRAY],
         "funding_rate": [0.0001, -0.0002, 0.01], "source": "monthly"}
    )
    (root / "binance" / "um_funding_rate").mkdir(parents=True)
    funding.cast({name: dtype for name, dtype in EVENTS_SCHEMA.items() if name in funding.columns}).write_parquet(
        root / "binance" / "um_funding_rate" / "funding_rate.parquet"
    )


@pytest.fixture(scope="module")
def dev_export(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """一次导出（合成 data_ext → 两套面板），本节的几个用例共用。"""
    root = tmp_path_factory.mktemp("p13a_data_ext")
    out = root / "dev_panels"
    _fake_data_ext(root)
    audit = adapter.build_p13a_dev_panels(root, out, start=START)
    return {
        "root": root, "out": out, "audit": audit, "panel": read_panel(out / "panel", start=START, end=LAST_DEV_HOUR),
        "aux": ds.read_aux_panel(out / "aux_panel", start=START, end=LAST_DEV_HOUR),
    }


@pytest.mark.slow
def test_dev_export_seals_both_panels_at_the_dev_boundary(dev_export: dict[str, Any]):
    audit, panel, aux = (dev_export[key] for key in ("audit", "panel", "aux"))
    assert audit["window"] == {"start": START.isoformat(), "end": LAST_DEV_HOUR.isoformat(), "sealed_from": DEV_SEALED_FROM.isoformat()}
    assert audit["seal"]["sealed_from"] == DEV_SEALED_FROM.isoformat()
    for name in ("perp", "aux"):
        assert audit["seal"][name]["last"] == END.isoformat() and audit["seal"][name]["n_rows_outside_window"] == 0
        assert audit["seal"][name]["n_rows"] == 31 * 24 * 2 - 1 and audit["seal"][name]["n_symbols"] == 3
    assert adapter.assert_dev_sealed(panel, "panel") is None and adapter.assert_dev_sealed(aux, "aux") is None
    assert panel["timestamp"].max() == aux["timestamp"].max() == END and STRAY >= DEV_SEALED_FROM  # 封存起点及之后的野行一条都没有进来
    assert audit["read_back_rows"] == {"perp": panel.height, "aux": aux.height}
    assert set(audit["partitions"]) == set(adapter.P13_SUBDIRS) and sorted(path.name for path in dev_export["out"].iterdir()) == ["aux_panel", "panel"]


@pytest.mark.slow
def test_dev_export_reuses_the_causal_rules_of_phase_12b(dev_export: dict[str, Any]):
    audit, panel = dev_export["audit"], dev_export["panel"]
    assert panel["symbol"].unique().sort().to_list() == ["AAA/USDT:USDT", "LUNA/USDT:USDT", "LUNA_OLD/USDT:USDT"]
    new, old = (panel.filter(pl.col("symbol") == symbol) for symbol in ("LUNA/USDT:USDT", "LUNA_OLD/USDT:USDT"))
    assert old.height == 11 * 24 and old["timestamp"].max() == BREAK - HOUR and new.height == 20 * 24 and new["timestamp"].min() == BREAK
    assert audit["reuse_breaks"]["n_breaks"] == 1 and audit["reuse_breaks"]["renamed_before_break"] == ["LUNA_OLD/USDT"]
    aaa = panel.filter(pl.col("symbol") == "AAA/USDT:USDT")
    assert aaa.height == 31 * 24 - 1 and not aaa["timestamp"].is_in([FROZEN_HOUR]).any()  # 零成交占位行：缺线
    assert audit["frozen_rows"]["n_dropped"] == 1 and audit["frozen_rows"]["n_traded_among_dropped"] == 0
    assert aaa.filter(pl.col("timestamp") == HOURS[24])["funding_rate"].to_list() == [0.0001]  # 每条结算按自身 calc_time 挂小时
    assert old.filter(pl.col("timestamp") == HOURS[55])["funding_rate"].to_list() == [-0.0002]  # 断层之前的结算跟着改名后的旧序列走
    assert float(panel["funding_rate"].abs().sum()) == pytest.approx(0.0003)  # 封存之后的那条野结算没有被读进来
    assert float(aaa.filter(pl.col("timestamp") == HOURS[27])["mark_close"][0]) == pytest.approx(127.0 * 1.0005)


@pytest.mark.slow
def test_dev_export_aux_panel_is_keyed_on_the_panel_and_keeps_missing_as_null(dev_export: dict[str, Any]):
    audit, panel, aux = (dev_export[key] for key in ("audit", "panel", "aux"))
    assert aux.columns == list(adapter.AUX_SCHEMA) and aux.height == panel.height
    assert aux.join(panel, on=["symbol", "timestamp"], how="anti").height == 0  # 主键就是 panel 的 (symbol, timestamp)
    assert aux["symbol"].unique().sort().to_list() == panel["symbol"].unique().sort().to_list()  # 断层改名同样作用在 aux 上
    row = aux.filter((pl.col("symbol") == "AAA/USDT:USDT") & (pl.col("timestamp") == HOURS[27])).row(0, named=True)
    assert row["premium_close"] == pytest.approx(0.0001 + 27e-6) and row["premium_high"] == pytest.approx(2 * (0.0001 + 27e-6))
    assert row["premium_low"] == pytest.approx((0.0001 + 27e-6) / 2) and row["index_close"] == 127.0
    assert row["m5_oi_close"] == 5e7 * 111.0 and row["m5_taker_ratio_mean"] == pytest.approx(1.55) and row["m5_top_ls_pos_close"] == 3.0
    luna = aux.filter(pl.col("symbol").str.starts_with("LUNA"))
    assert luna.select(adapter.MICRO_COLUMNS).null_count().to_dicts()[0] == dict.fromkeys(adapter.MICRO_COLUMNS, 31 * 24)  # 每小时只有 5 条：整行 NaN
    assert luna["premium_close"].null_count() == 0 and luna["index_close"].null_count() == 0
    assert audit["micro_5m"] == {
        "n_raw_rows": 31 * 24 * 17, "n_outside_window": 0, "n_duplicates_removed": 0, "n_hours": 31 * 24, "n_hours_below_min_samples": 31 * 24,
    }
    assert audit["aux_coverage"]["m5_oi_close"] == {"n_non_null": 31 * 24 - 1, "first": START.isoformat()}
    assert audit["aux_coverage"]["index_close"]["n_non_null"] == 31 * 24 * 2 - 1


@pytest.mark.slow
def test_dev_export_refuses_the_seal_and_data_directories_and_reexports_cleanly(dev_export: dict[str, Any]):
    root, out, audit = (dev_export[key] for key in ("root", "out", "audit"))
    with pytest.raises(ValueError, match="越过封存起点"):
        adapter.build_p13a_dev_panels(root, out, start=START, end="2026-06-01 00:00:00")
    with pytest.raises(ValueError, match="读取右端不能早于起点"):
        adapter.build_p13a_dev_panels(root, out, start=END, end="2021-05-01 23:00:00")
    with pytest.raises(ValueError, match="导出目录不能是数据目录"):
        adapter.build_p13a_dev_panels(root, root, start=START)  # 导出目录就是 data_ext 根目录：拒绝
    again = adapter.build_p13a_dev_panels(root, out, start=START, end=END)  # 再导一次：两个子目录先清掉再写
    assert again["read_back_rows"] == audit["read_back_rows"] and again["partitions"] == audit["partitions"]
    assert again["window"]["end"] == END.isoformat() and again["seal"]["sealed_from"] == DEV_SEALED_FROM.isoformat()



# ======================================================================================
# 三、默认关闭零回归 + 训练 / 交易币池解耦
# ======================================================================================
import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from statistics import NormalDist  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import test_phase10_ai_r15 as T10  # noqa: E402
import test_phase9_indep_ai as P9  # noqa: E402
from scripts.compare_phase13a import main as compare_cli  # noqa: E402
from src.indep_ai import compare_p9 as cp  # noqa: E402
from src.indep_ai import report as rp  # noqa: E402
from test_phase4_meta_ai import imported_modules  # noqa: E402

sym, bars, dense_of, predictions, merge, w_sigma = T10.sym, T10.bars, T10.dense_of, T10.predictions, T10.merge, T10.w_sigma
quiet, flat_config, key_differences = T10.quiet, T10.flat_config, T10.key_differences
frame_digest, json_digest, text_digest, nan_equal, tamper, tampered_world = (
    T10.frame_digest, T10.json_digest, T10.text_digest, T10.nan_equal, T10.tamper, T10.tampered_world,
)
CAL0, N_HOURS, H0, SHARED = T10.START, T10.N_HOURS, T10.T0, T10.SHARED  # H0 = 2024-03-01（第一节的 T0 是微结构测试里的 2021-05-10）
COST = bt.CostSpec(0.0008, 0.0008)
FIT_START, OOS_START, OOS_END, FOLD_PARAMS, MARCH = T10.FIT_START, T10.OOS_START, T10.OOS_END, T10.FOLD_PARAMS, T10.MARCH
BTC = "BTC/USDT:USDT"
AI_DIR = A3_CONFIG.parent
GUARD = {"drop_24h": -0.25, "drawdown_72h": -0.35, "depeg": 0.03}  # 规格书 3 实验 1 锁定的三道阈值


def stable(summary: dict[str, Any]) -> dict[str, Any]:
    """去掉随进程变化的字段后的深拷贝：时间戳、计时、进程内存峰值（含集成成员的逐折诊断）、成员预测来源。"""
    out = copy.deepcopy({key: value for key, value in T10.stable_summary(summary).items() if key != "reused_predictions_from"})
    for run in out["runs"].values():
        for folds in run["training"].get("members", {}).values():
            for fold in folds:
                fold.pop("seconds", None)
                fold.pop("peak_rss_mb", None)
    for group in out.get("ensemble", {}).get("groups", []):
        for member in group["members"]:
            member.pop("source", None)
    return out


def smoke_of(path: Path) -> tuple[dict[str, Any], str]:
    """一份配置的离线冒烟（合成面板，不落任何文件）与其配置快照文本（冒烟口径）。"""
    cfg = copy.deepcopy(load_config(path))
    cfg["run"].update(output_dir="p13_golden_unused", reports_dir="p13_golden_unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
    return summary, ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg)))


# 基线 4f78472（任何阶段十三-A 改动之前）上抓取的 SHA-256 黄金值：A3（P13_BASE 的父配置）与 CatBoost 单模型两份冒烟的汇总与配置快照。
GOLDEN_BASELINE = "4f7847290112a387b8237e206bb4c681d574ee64"  # 抓取所在提交（阶段十三-B 收工，任何阶段十三-A 改动之前）
GOLDEN: dict[str, str] = {
    "smoke_p11_ai_a3_rb2_ens_fund_summary": "df3c86ecf506f4585a3ce8aebc658df407ec281be34932001c22577ec550728e",
    "smoke_p11_ai_a3_rb2_ens_fund_snapshot": "b763f9bd6ac058f8ed306f4ab314965ff0fdca03d2bc4acde856b296949161ef",
    "smoke_p10_ai_r_b3_catboost_summary": "257986c8fb38f4636a87c96882bd43598df3ea95bc94e611e93c493a95f0e020",
    "smoke_p10_ai_r_b3_catboost_snapshot": "3c401de3c504d1c2b148fefedfadad4b929cba54da8a175d1d7601bdafec8989",
}


def test_the_phase13_switches_default_off_and_validate_their_values():
    rules = bt.TradingRules()
    assert rules.crash_guard is None and not rules.phase13 and bt.PHASE13_TRADING_KEYS == ("crash_guard",)
    names = [field.name for field in dataclasses.fields(bt.TradingRules)]
    assert names[-8:] == list(bt.PHASE10_TRADING_KEYS) and names[-10] == "crash_guard" and names[-9] == "funding_filter_24h_cap"  # 新键排在阶段十一的键之前
    assert bt.TradingRules(**{**T10.ALL_ON, "crash_guard": bt.CrashGuard(**GUARD)}).phase13
    with pytest.raises(ValueError, match="只与阶段十交易映射同时使用"):
        bt.TradingRules(crash_guard=bt.CrashGuard())  # 阶段九原映射上不允许开崩盘防线
    for bad in ({"drop_24h": 0.25}, {"drawdown_72h": 0.0}, {"depeg": 0.0}, {"drop_24h": -1.5}):
        with pytest.raises(ValueError, match="crash_guard"):
            bt.CrashGuard(**bad)
    assert bt.CRASH_GUARD_HOURS == 72 and dataclasses.asdict(bt.CrashGuard()) == GUARD  # 默认阈值就是规格书锁定值
    window = ds.WindowParams()
    assert not window.extended_features and window.cs_rank_pool == ds.CS_RANK_TRAIN and window.label_mode == ds.LABEL_ABSOLUTE
    assert ds.feature_names(False) == ds.TABLE_FEATURES and ds.feature_width(False) == 28 and ds.feature_width(True) == 48
    assert ds.AUX_FEATURES == (*ds.BTC_REL_FEATURES, *ds.CS_RANK_FEATURES, *ds.BASIS_FEATURES, *ds.MICRO_FEATURES)
    for bad in ({"cs_rank_pool": "all"}, {"cs_rank_pool": ds.CS_RANK_TRADE}, {"label_mode": "cs_rank"}):
        with pytest.raises(ValueError):
            ds.WindowParams(**bad)
    universe = un.UniverseParams()
    assert universe.train_top_n is None and universe.train_min_adv_usd is None  # 默认关闭：训练池就是交易池
    for bad in ({"train_top_n": 10}, {"train_min_adv_usd": 2.0e7}):  # 只给一个：拒绝
        with pytest.raises(ValueError, match="同时"):
            un.UniverseParams(**bad)
    for bad in ({"train_top_n": 10, "train_min_adv_usd": 2.0e7}, {"train_top_n": 30, "train_min_adv_usd": 6.0e7}):  # 训练池比交易池窄：拒绝
        with pytest.raises(ValueError, match="超集"):
            un.UniverseParams(**bad)
    wide = un.UniverseParams(train_top_n=50, train_min_adv_usd=2.0e7)
    assert wide.train_top_n == 50 and wide.train_min_adv_usd == 2.0e7 and wide.top_n == 20 and wide.min_adv_usd == 5.0e7


@pytest.mark.slow
def test_the_incumbent_a3_and_catboost_smokes_are_bit_identical_to_the_baseline():
    out: dict[str, str] = {}
    for name in ("p11_ai_a3_rb2_ens_fund", "p10_ai_r_b3_catboost"):
        summary, snapshot = smoke_of(AI_DIR / f"{name}.yaml")
        resolved = yaml.safe_load(snapshot)["resolved"]
        assert not {"upgrade", "feature_importance"} & set(summary) and "crash_guard" not in resolved["trading"]
        assert not {"train_top_n", "train_min_adv_usd"} & set(resolved["universe"]) and "extended_features" not in resolved["window"]
        assert "aux_panel_dir" not in resolved["data"] and "feature_importance" not in resolved.get("diagnostics", {})
        assert summary["stage"] != ai.STAGE_P13 and all("crash_guard" not in level for run in summary["runs"].values() for level in run["levels"].values())
        out[f"smoke_{name}_summary"] = json_digest(stable(summary))
        out[f"smoke_{name}_snapshot"] = text_digest(snapshot.replace(str(REPO_ROOT), "<ROOT>"))
    assert out == GOLDEN and not (REPO_ROOT / "p13_golden_unused").exists()  # save=False：不落任何文件


@pytest.mark.slow
def test_p13_base_with_all_switches_off_is_the_a3_run_on_the_smoke_calendar():
    base, a3 = smoke_of(AI_DIR / "p13a_base.yaml")[0], smoke_of(A3_CONFIG)[0]
    assert base["stage"] == ai.STAGE_P13 and "upgrade" in base  # 对照组只换阶段抬头并登记「全关」
    assert base["upgrade"] == {"train_pool": None, "crash_guard": None, "extended_features": None, "label_mode": "cs_residual", "blend": None}
    core = ("model", "seeds", "median_seed", "phase_order", "folds", "inventory", "runs", "aggregate", "cost", "ensemble", "funding_filter", "mapping",
            "label_mode", "window")
    assert {key: stable(base)[key] for key in core} == {key: stable(a3)[key] for key in core}  # 数值核心逐位相同
    assert base["run_name"] == "p13a_base" and a3["run_name"] == "p11_ai_a3_rb2_ens_fund"


# --------------------------------------------------------------------------------------
# 训练 / 交易币池解耦
# --------------------------------------------------------------------------------------
TRADE = un.UniverseParams(min_list_bars=24 * 60, adv_window_bars=24 * 10, min_adv_usd=5.0e5, top_n=4)
WIDE = dataclasses.replace(TRADE, top_n=10)  # 训练池：同一套上市 / 缺线 / 成交额条件，只放宽名次


def decoupled_world(panel: pl.DataFrame | None = None) -> Any:
    """冒烟台历上的解耦世界：交易池 Top 4、训练池 Top 10（同一门槛）。"""
    panel = panel if panel is not None else make_synthetic_panel(**ai.SMOKE_PANEL)
    dense = un.build_dense(panel, CAL0, CAL0 + timedelta(hours=N_HOURS - 1))
    universe = un.monthly_pools(dense, FIT_START, OOS_END, TRADE)
    train = un.monthly_pools(dense, FIT_START, OOS_END, WIDE)
    window = ds.WindowParams(label_mode=ds.LABEL_RESIDUAL)
    table = ds.build_samples(dense, train.pools, FIT_START, OOS_END, window, trade_pools=universe.pools)
    folds = ds.build_folds(FOLD_PARAMS)
    return SimpleNamespace(dense=dense, universe=universe, train=train, table=table, folds=folds, codes=ds.split_codes(table, folds), window=window)


@pytest.fixture(scope="module")
def _decoupled() -> Any:
    return decoupled_world()


def test_the_train_pool_is_a_strict_superset_of_the_trade_pool(_decoupled) -> None:
    world = _decoupled
    sizes = [(len(world.train.pools[stamp]), len(world.universe.pools[stamp])) for stamp in world.universe.pools]
    assert all(wide >= narrow for wide, narrow in sizes) and any(wide > narrow for wide, narrow in sizes), sizes
    for stamp, members in world.universe.pools.items():
        assert set(members) <= set(world.train.pools[stamp]) and members == sorted(members, key=world.train.pools[stamp].index)


def test_the_sample_table_is_laid_out_on_the_train_pool_and_flags_the_trade_rows(_decoupled) -> None:
    world, table = _decoupled, _decoupled.table
    assert table.in_trade_pool is not None and table.in_trade_pool.dtype == bool
    for m, stamp in enumerate(table.month_starts):
        rows = np.flatnonzero(table.month_idx == m)
        laid = {table.symbols[j] for j in table.symbol_idx[rows]}
        assert laid == set(world.train.pools[stamp])  # 每个月铺的是训练池的全部成员
        flagged = {table.symbols[j] for j in table.symbol_idx[rows[table.in_trade_pool[rows]]]}
        assert flagged == set(world.universe.pools[stamp])
        assert rows[table.in_trade_pool[rows]].size == len(world.universe.pools[stamp]) * (rows.size // len(world.train.pools[stamp]))
    for k in range(len(world.folds)):  # 测试段只收交易池的行；拟合 / 验证段用训练池的全部行
        fit, val, test = ds.split_indices(table, world.codes, k)
        plain = ds.split_indices(dataclasses.replace(table, in_trade_pool=None), world.codes, k)
        in_test = world.codes[:, k] == ds.SPLIT_TEST
        assert table.in_trade_pool[test].all() and test.size < plain[2].size and np.isin(test, plain[2]).all()
        assert not table.in_trade_pool[fit].all() and not table.in_trade_pool[val].all() and fit.size + val.size > 0
        assert np.array_equal(plain[0], fit) and np.array_equal(plain[1], val)  # 测试段少掉的恰好是交易池之外、入窗合格的那些行
        assert plain[2].size == test.size + int((in_test & ~table.in_trade_pool & table.eligible).sum())


def test_the_decoupled_inventory_funnel_closes_and_counts_the_trade_pool(_decoupled) -> None:
    world, table = _decoupled, _decoupled.table
    inventory = ds.sample_inventory(table, world.universe, world.folds, world.window, TRADE.top_n, train=ds.TrainPools(world.train, WIDE.top_n))
    for row in inventory["folds"]:
        for name in ("fit", "val", "test"):
            block = row["splits"][name]
            assert block["identity_error"] == 0 and block["pool_size_avg"] <= WIDE.top_n
            assert block["upper_bound"] == block["n_clock"] * WIDE.top_n  # 上限按训练池的 Top-N 计
            if name == "test":
                in_test = (world.codes[:, row["fold_id"]] == ds.SPLIT_TEST)
                assert block["removed_not_trade_pool"] == int((in_test & ~table.in_trade_pool).sum()) > 0
                assert block["n_windows"] == int((in_test & table.in_trade_pool & table.eligible).sum()) and block["trade_pool_size_avg"] <= TRADE.top_n
            else:
                assert block["removed_not_trade_pool"] == 0 and block["n_windows"] == int(
                    ((world.codes[:, row["fold_id"]] == {"fit": ds.SPLIT_FIT, "val": ds.SPLIT_VAL}[name]) & table.eligible & np.isfinite(table.y_fit)).sum()
                ) and "trade_pool_size_avg" not in block
    totals = inventory["totals"]
    assert totals["test"]["removed_not_trade_pool"] == sum(row["splits"]["test"]["removed_not_trade_pool"] for row in inventory["folds"])
    assert all("trade_pool_size_avg" not in row["splits"][name] for row in inventory["folds"] for name in ("fit", "val"))
    assert all(info["train_members"] >= info["members"] for info in inventory["months"]) and any(info["train_members"] > info["members"] for info in inventory["months"])
    with pytest.raises(ValueError, match="漏斗不闭合"):  # 按训练池铺的样本表必须配训练池的盘点：只给交易池时上限对不上，直接报错
        ds.sample_inventory(table, world.universe, world.folds, world.window, TRADE.top_n)


@pytest.mark.slow
def test_without_decoupling_the_table_and_inventory_are_the_phase9_ones() -> None:
    panel = make_synthetic_panel(**ai.SMOKE_PANEL)
    world = decoupled_world(panel)
    dense = world.dense
    plain = ds.build_samples(dense, world.universe.pools, FIT_START, OOS_END, world.window)
    same_pool = ds.build_samples(
        dense, world.train.pools, FIT_START, OOS_END, world.window, trade_pools={stamp: members for stamp, members in world.train.pools.items()}
    )
    assert plain.in_trade_pool is None and plain.y_rank_gauss is None and plain.tab.shape[1] == 28
    assert same_pool.in_trade_pool.all()  # 训练池 == 交易池（解耦退化为不解耦）
    narrow = ds.build_samples(dense, world.universe.pools, FIT_START, OOS_END, world.window, trade_pools=world.universe.pools)
    for name in ("symbol_idx", "hour_idx", "month_idx", "n_valid", "eligible", "y", "sigma_day", "seq", "tab", "y_residual"):
        left, right = getattr(narrow, name), getattr(plain, name)
        assert (np.array_equal(left, right) if left.dtype == bool else nan_equal(left, right)), name
    assert narrow.in_trade_pool.all()
    inventory = ds.sample_inventory(narrow, world.universe, world.folds, world.window, TRADE.top_n, train=ds.TrainPools(world.universe, TRADE.top_n))
    reference = ds.sample_inventory(plain, world.universe, world.folds, world.window, TRADE.top_n)
    assert "train_members" not in reference["months"][0] and "removed_not_trade_pool" not in reference["totals"]["test"]
    assert all(row["splits"][name].pop("removed_not_trade_pool") == 0 for row in inventory["folds"] for name in ("fit", "val", "test"))
    assert all(row["splits"]["test"].pop("trade_pool_size_avg") is not None for row in inventory["folds"])
    assert all(info.pop("train_members") == info["members"] for info in inventory["months"])
    assert all(inventory["totals"][name].pop("removed_not_trade_pool") == 0 for name in ("fit", "val", "test"))
    assert inventory == reference


# ======================================================================================
# 四、崩盘防线（规格书 3 实验 1）：只看已闭合数据、只拦新方向为做多的开仓
# ======================================================================================
def aux_of(dense: Any, **columns: dict[str, list[float]]) -> Any:
    """手搭的扩展面板：``columns`` 给出 ``{列名: {合约: 逐小时取值}}``，没有给出的合约 / 小时一律 NaN。"""
    shape = (dense.n_symbols, dense.n_hours)
    out = {}
    for name in ds.AUX_COLUMNS:
        arr = np.full(shape, np.nan)
        for symbol, values in columns.get(name, {}).items():
            j = dense.index_of(symbol)
            arr[j, : len(values)] = values  # type: ignore[assignment]
        out[name] = arr
    return ds.AuxPanel(**out)


def crash_path(drop_to: float = 60.0) -> list[float]:
    """48h 起在 24h 内从 100 跌到 ``drop_to``（第 71 小时收在 ``drop_to``），之后横着。"""
    return [100.0 if h < 48 else max(drop_to, 100.0 - (100.0 - drop_to) * (h - 47) / 24.0) for h in range(144)]


def crash_world() -> tuple[Any, dict, Any, Any]:
    """144 小时的行情：防线每一种情形各放在一个合约上，决策点在第 48、72 小时（成交在该小时的开盘）。"""
    names = [sym(k) for k in range(1, 16)]
    A, E, G, D, R1, R2, P, Q, S, S2, S3, X1, X2, R3 = names[:14]
    paths = {name: [100.0] * 144 for name in names}
    for name in (A, R1, S):
        paths[name] = crash_path()
    paths[G] = [100.0 if h < 10 else 64.0 for h in range(144)]  # 72h 高点回撤 −36%，24h 跌幅为 0
    for name in (P, Q, R3):
        paths[name] = [value if not 72 <= h < 96 else None for h, value in enumerate(paths[name])]  # 第 72 小时起连续缺线，指令顺延
    dense = dense_of([row for name in names for row in bars(name, paths[name])], n_hours=144)
    mark = {name: [value if value is not None else np.nan for value in paths[name]] for name in names}  # 标记价 = 指数价 = 成交价：没有脱锚
    index = {name: [value if value is not None else 100.0 for value in paths[name]] for name in names}
    mark[D] = [100.0] * 71 + [104.0] + [100.0] * 72  # 决策前最后一根：标记价高出指数价 4%
    for name in (P, R3):
        mark[name] = [100.0] * 95 + [104.0] + [100.0] * 48  # 缺线期间标记价脱锚（防线只读扩展面板，不要求 K 线有效）
        index[name] = [100.0] * 144
    aux = aux_of(dense, mark_close=mark, index_close=index)
    big = w_sigma(0.05)
    at48 = [(R1, -0.01), (R2, -0.01), (R3, -0.01), (X1, 0.01), (X2, 0.01)]
    at72 = [(name, 0.01) for name in (A, E, G, D, R1, R2, P, Q, R3)] + [(name, -0.01) for name in (S, S2, S3)]
    at96 = [(X1, 0.01), (X2, 0.01), (S2, -0.01), (S3, -0.01), (S, -0.01)]  # 第 96 小时只给已有持仓续上同向信号：决策块里有预测才会运行
    preds = merge(*(predictions(dense, name, [hour], [value], [big]) for hour, group in ((48, at48), (72, at72), (96, at96)) for name, value in group))
    rules = bt.TradingRules(**{**T10.ALL_ON, "crash_guard": bt.CrashGuard(**GUARD)})
    return dense, {MARCH: names}, preds, (rules, aux)


def run_crash(**overrides: Any) -> Any:
    dense, pools, preds, (rules, aux) = crash_world()
    return bt.run_backtest(dense, pools, preds, dataclasses.replace(rules, **overrides), COST, start=H0, end=H0 + 143 * HOUR, aux=aux)


def kinds_at(result: Any) -> dict[str, list[tuple[str, int]]]:
    """成交按合约归并：``{合约: [(动作, 成交所在的小时), ...]}``。"""
    out: dict[str, list[tuple[str, int]]] = {symbol: [] for symbol in crash_world()[0].symbols}  # 场景里的每个合约都有一项；没有成交的是空列表
    for row in result.fills.sort("time").iter_rows(named=True):
        out.setdefault(row["symbol"], []).append((row["kind"], int((row["time"] - H0) / HOUR)))
    return out


A, E, G, D, R1, R2, P, Q, S, S2, S3, X1, X2, R3 = (sym(k) for k in range(1, 15))  # 场景里的 14 个合约


def crash_actions(result: Any) -> dict[str, tuple[Any, bool, bool, bool]]:
    """防线事件按合约归并：``{合约: (小时, 动作, 命中 24h 跌幅, 命中回撤, 命中脱锚)}``（P / R3 的顺延指令事件在第 96 小时，一个合约可能有两条）。"""
    rows = result.crash_guard["events"].sort(["symbol", "hour"]).iter_rows(named=True)
    return {row["symbol"]: (row["hour"], row["action"], row["hit_drop"], row["hit_drawdown"], row["hit_depeg"]) for row in rows}


def test_the_guard_blocks_new_longs_and_degrades_reverses_but_leaves_shorts_alone():
    on, off = run_crash(), run_crash(crash_guard=None)
    assert on.crash_guard is not None and off.crash_guard is None
    assert on.crash_guard["thresholds"] == GUARD and on.crash_guard["window_hours"] == 72
    events = on.crash_guard["events"]
    assert list(events.columns) == list(bt.CRASH_SCHEMA) and events.height == 4 and set(events["hour"].unique().to_list()) == {72}
    assert on.crash_guard["counts"] == {
        "n_block_open": 3, "n_degrade_reverse": 1, "n_cancel_pending": 0, "n_hit_drop": 2, "n_hit_drawdown": 3, "n_hit_depeg": 1,
        "affected_notional": pytest.approx(sum(float(row["notional"]) for row in events.iter_rows(named=True))),
    }
    assert crash_actions(on) == {
        A: (72, bt.BLOCK_OPEN, True, True, False), G: (72, bt.BLOCK_OPEN, False, True, False), D: (72, bt.BLOCK_OPEN, False, False, True),
        R1: (72, bt.DEGRADE_REVERSE, True, True, False),
    }
    guarded, unguarded = kinds_at(on), kinds_at(off)
    assert guarded.get(A) == [] and unguarded[A] == [("open", 72)]  # 空仓新开多仓被拦截：保持空仓
    assert guarded.get(G) == [] and unguarded[G] == [("open", 72)] and guarded.get(D) == [] and unguarded[D] == [("open", 72)]
    assert guarded[E] == [("open", 72)] == unguarded[E]  # 没有触发的合约照常开多
    assert [kind for kind, _ in guarded[R1]] == ["open", "exit"] and [kind for kind, _ in unguarded[R1]] == ["open", "reverse"]  # 反手做多降级为只平旧仓
    assert guarded[R1][1][1] == 72 and [kind for kind, _ in guarded[R2]] == ["open", "reverse"] == [kind for kind, _ in unguarded[R2]]
    assert guarded[S] == [("open", 72)] == unguarded[S] and guarded[S2] == [("open", 72)] and guarded[S3] == [("open", 72)]  # 做空崩盘中的合约不经过这道防线
    assert guarded[X1] == [("open", 48)] and guarded[X2] == [("open", 48)] and guarded[R3] == unguarded[R3] == [("open", 48), ("stale_close", 95)]
    # 锁定的 24h 缺线作废：第 72 小时顺延的建腿指令（P / Q / R3 的反手）活不到第 96 小时的决策点，两种运行里都没有它们的成交，防线也看不到它们
    assert guarded[P] == unguarded[P] == guarded[Q] == unguarded[Q] == [] and on.crash_guard["counts"]["n_cancel_pending"] == 0
    assert on.ledger.height == off.ledger.height and on.identity_error < 1e-10 and off.identity_error < 1e-10
    assert on.ledger.filter(pl.col("timestamp") < H0 + 72 * HOUR).equals(off.ledger.filter(pl.col("timestamp") < H0 + 72 * HOUR))
    assert not on.ledger.filter(pl.col("timestamp") < H0 + 73 * HOUR).equals(off.ledger.filter(pl.col("timestamp") < H0 + 73 * HOUR))
    assert not on.ledger.equals(off.ledger) and on.pnl["net"] != off.pnl["net"]


def test_a_deferred_long_order_that_survives_to_the_next_decision_is_cancelled_or_degraded():
    on, off = run_crash(stale_hours=48), run_crash(stale_hours=48, crash_guard=None)  # 缺线作废放宽到 48h：顺延指令活到第 96 小时的决策点
    assert on.rules.stale_hours == 48
    assert on.crash_guard["counts"] == {
        "n_block_open": 3, "n_degrade_reverse": 2, "n_cancel_pending": 1, "n_hit_drop": 2, "n_hit_drawdown": 3, "n_hit_depeg": 3,
        "affected_notional": pytest.approx(sum(float(row["notional"]) for row in on.crash_guard["events"].iter_rows(named=True))),
    }
    assert on.crash_guard["events"].filter(pl.col("hour") == 96).select("symbol", "action").rows() == [(P, bt.CANCEL_PENDING), (R3, bt.DEGRADE_REVERSE)]
    guarded, unguarded = kinds_at(on), kinds_at(off)
    assert guarded[P] == [] and unguarded[P] == [("open", 96)]  # 未成交的做多开仓指令被撤销
    assert [kind for kind, _ in guarded[R3]] == ["open", "exit"] and [kind for kind, _ in unguarded[R3]] == ["open", "reverse"]  # 未成交的反手做多降级为只平旧仓
    assert guarded[R3][1][1] == unguarded[R3][1][1] == 96
    assert guarded[Q] == [("open", 96)] == unguarded[Q]  # 没有触发的顺延指令照常成交
    assert crash_actions(run_crash()) == {A: (72, bt.BLOCK_OPEN, True, True, False), G: (72, bt.BLOCK_OPEN, False, True, False),
                                          D: (72, bt.BLOCK_OPEN, False, False, True), R1: (72, bt.DEGRADE_REVERSE, True, True, False)}
    assert on.identity_error < 1e-10 and off.identity_error < 1e-10


def test_the_guard_never_sees_the_decision_bar_or_later():
    dense, pools, preds, (rules, aux) = crash_world()
    pristine = run_crash()  # 自己另建一份行情：下面篡改的是第一份
    rng = np.random.default_rng(11)
    edge = 72
    noisy = ds.AuxPanel(**{name: getattr(aux, name).copy() for name in ds.AUX_COLUMNS})
    for name in ds.AUX_COLUMNS:  # 决策那一根及之后的扩展数据全部改掉（缺线槽位保持 NaN）
        block = getattr(noisy, name)
        later = block[:, edge:]
        block[:, edge:] = np.where(np.isfinite(later), 50.0 + rng.normal(0.0, 1.0, size=later.shape), np.nan)
    original = dense.close[:, edge:].copy()
    for field in ("open", "high", "low", "close"):  # 决策那一根及之后的行情全部改掉
        arr = getattr(dense, field)
        later = arr[:, edge:]
        arr[:, edge:] = np.where(np.isfinite(later), later * rng.uniform(0.5, 1.5, size=later.shape), np.nan)
    assert not nan_equal(dense.close[:, edge:], original)
    tampered = bt.run_backtest(dense, pools, preds, rules, COST, aux=noisy, start=H0, end=H0 + 143 * HOUR)
    events = tampered.crash_guard["events"]
    assert events.filter(pl.col("hour") < edge).equals(pristine.crash_guard["events"].filter(pl.col("hour") < edge))
    assert tampered.ledger.filter(pl.col("timestamp") < H0 + edge * HOUR).equals(pristine.ledger.filter(pl.col("timestamp") < H0 + edge * HOUR))
    assert tampered.fills.filter(pl.col("time") < H0 + edge * HOUR).equals(pristine.fills.filter(pl.col("time") < H0 + edge * HOUR))
    assert not tampered.ledger.equals(pristine.ledger)  # 决策那一根的开盘价被改掉：成交价与之后的账本都变了


# ======================================================================================
# 五、20 维扩展特征与排序高斯标签（规格书 3 实验 2 / 3）
# ======================================================================================
L = 30  # 手算用的窗口长度（oi_chg_24h 要回看 25 个槽位，所以至少 25）


def aux_dense(n_hours: int = 40) -> Any:
    """三个合约（BTC、X、Y）的平价行情，只用来给扩展面板搭小时轴。"""
    return dense_of([row for name in ("BTC/USDT:USDT", "X/USDT:USDT", "Y/USDT:USDT") for row in bars(name, [100.0] * n_hours)], n_hours=n_hours)


def test_extended_features_match_hand_values_and_keep_missing_as_nan():
    dense = aux_dense()
    x, y = dense.index_of("X/USDT:USDT"), dense.index_of("Y/USDT:USDT")
    premium = 0.0001 * (np.arange(L) + 1.0)
    tail = 0.1 + 0.001 * np.arange(L)
    step = -0.01 * (np.arange(L) % 7)
    oi = 1.0e6 * (1.0 + 0.01 * np.arange(L))
    top_pos = 2.0 * (1.0 + 0.005 * np.arange(L))
    holes = {"m5_oi_close": -25, "index_close": -1, "premium_close": -3}  # Y：各挖一个槽位

    def column(name: str) -> np.ndarray:
        arr = np.full((3, 40), np.nan)
        arr[x, :L] = {"premium_close": premium, "index_close": np.full(L, 100.0), "mark_close": np.full(L, 101.0), "m5_oi_close": oi,
                      "m5_oi_min_step_chg": step, "m5_taker_ratio_q90_q10": tail, "m5_top_ls_acc_close": np.full(L, 1.2),
                      "m5_global_ls_acc_close": np.full(L, 1.0), "m5_top_ls_pos_close": top_pos}[name]
        if name in holes:
            arr[y, :L] = arr[x, :L]
            arr[y, L + holes[name]] = np.nan
        return arr

    aux = ds.AuxPanel(**{name: column(name) for name in ds.AUX_COLUMNS})
    feats = {name: np.array([0.05, 0.10]) for name in ds.TABLE_FEATURES}
    feats.update(ret_24h=np.array([0.05, 0.10]), ret_72h=np.array([0.20, -0.10]), ret_168h=np.array([0.30, 0.40]), vol_24h=np.array([0.02, 0.04]))
    btc = np.full((1, ds.N_FEATURES), np.nan)
    at = ds.TABLE_FEATURES.index
    btc[0, at("ret_24h")], btc[0, at("ret_72h")], btc[0, at("ret_168h")], btc[0, at("vol_24h")] = 0.01, 0.02, 0.03, 0.01
    out = ds.extended_features(dense, aux, np.array([x, y]), np.array([L, L]), feats, (np.array([L]), btc), ds.WindowParams(window_bars=L, min_valid_bars=1))
    assert out.shape == (2, 20) and list(ds.AUX_FEATURES[:4]) == ["ret_24h_rel_btc", "ret_72h_rel_btc", "ret_168h_rel_btc", "vol_24h_rel_btc"]
    got = {name: out[:, k] for k, name in enumerate(ds.AUX_FEATURES)}
    assert got["ret_24h_rel_btc"].tolist() == [pytest.approx(0.04), pytest.approx(0.09)] and got["ret_72h_rel_btc"].tolist() == [pytest.approx(0.18), pytest.approx(-0.12)]
    assert got["ret_168h_rel_btc"].tolist() == [pytest.approx(0.27), pytest.approx(0.37)]
    assert got["vol_24h_rel_btc"].tolist() == [pytest.approx(2.0), pytest.approx(4.0)]
    assert got["basis_1h"][0] == pytest.approx(0.003) and got["basis_1h"][1] == pytest.approx(0.003)  # Y 缺的是第 3 个槽位，不在末尾
    assert got["basis_24h_mean"][0] == pytest.approx(float(premium[-24:].mean()))
    assert got["basis_72h_z"][0] == pytest.approx(float((premium[-1] - premium.mean()) / (premium.std(ddof=1) + 1e-8)))
    kept = np.delete(premium, L - 3)
    assert got["basis_72h_z"][1] == pytest.approx(float((premium[-1] - kept.mean()) / (kept.std(ddof=1) + 1e-8)))  # Y 缺的槽位不参与均值与标准差
    assert got["mark_index_spread_1h"][0] == pytest.approx(0.01) and np.isnan(got["mark_index_spread_1h"][1])  # 末尾没有指数价：缺失
    assert got["oi_chg_4h"].tolist() == [pytest.approx(oi[-1] / oi[-5] - 1.0)] * 2 and got["oi_chg_24h"][0] == pytest.approx(oi[-1] / oi[-25] - 1.0)
    assert np.isnan(got["oi_chg_24h"][1])  # 第 25 个槽位缺线：24h 变化缺失，4h 变化照常
    assert got["oi_5m_max_drop_24h"][0] == pytest.approx(step[-24:].min()) == pytest.approx(-0.06)
    assert got["taker_5m_tail_imb_24h"][0] == pytest.approx(float(tail[-24:].mean())) and got["ls_top_pos_chg_24h"][0] == pytest.approx(top_pos[-1] / top_pos[-25] - 1.0)
    assert got["ls_smart_retail_div_24h"][0] == pytest.approx(math.log(1.2))
    assert np.isnan(out[:, ds.AUX_FEATURES.index("cs_rank_ret_24h")]).all()  # 横截面排名留给 build_samples 对整张表计算
    feats_one = {name: values[:1] for name, values in feats.items()}
    clipped = ds.extended_features(  # 比值截到下限；BTC 相对收益不截断
        dense, aux, np.array([x]), np.array([L]), {**feats_one, "vol_24h": np.array([0.001]), "ret_24h": np.array([50.0])}, (np.array([L]), btc),
        ds.WindowParams(window_bars=L, min_valid_bars=1),
    )
    assert clipped[0, 3] == pytest.approx(0.1) and clipped[0, 0] == pytest.approx(50.0 - 0.01)  # vol 比值截到下限；BTC 相对收益不截断


def extended_table(dense: Any, pools: dict, *, aux: Any, **window: Any) -> Any:
    return ds.build_samples(dense, pools, FIT_START, OOS_END, ds.WindowParams(extended_features=True, **window), aux=aux, btc_symbol=BTC)


@pytest.fixture(scope="module")
def panel_world() -> tuple[Any, Any]:
    """合成面板上的完整世界（默认币池与 28 维窗口）与由行情确定性生成的扩展面板。"""
    panel = make_synthetic_panel(**ai.SMOKE_PANEL)
    world = T10.build_world(panel)
    return world, ds.synthetic_aux(world.dense)


@pytest.mark.slow
def test_extended_features_are_chunk_invariant_causal_and_only_see_their_own_window(panel_world, monkeypatch: pytest.MonkeyPatch) -> None:
    world, aux = panel_world
    dense, pools = world.dense, world.universe.pools
    whole = extended_table(dense, pools, aux=aux)
    assert whole.tab.shape == (whole.n, 48) and whole.y_rank_gauss is None and whole.in_trade_pool is None
    base = ds.build_samples(dense, pools, FIT_START, OOS_END, ds.WindowParams())  # 28 维原样：扩展开关不改变任何一维原特征
    for name in ("symbol_idx", "hour_idx", "eligible", "y", "sigma_day", "seq"):  # 开关只追加列：原特征、标签、序列与资格逐位不变
        left, right = getattr(whole, name), getattr(base, name)
        assert (np.array_equal(left, right) if left.dtype == bool else nan_equal(left, right)), name
    assert nan_equal(whole.tab[:, :28], base.tab)
    monkeypatch.setattr(ds, "FEATURE_CHUNK_ROWS", 7)
    chunked = extended_table(dense, pools, aux=aux)
    for name in ("tab", "seq", "y", "sigma_day"):
        assert nan_equal(getattr(chunked, name), getattr(whole, name)), name
    ranks = whole.tab[:, 28 + len(ds.BTC_REL_FEATURES):28 + len(ds.BTC_REL_FEATURES) + 6]
    eligible = whole.eligible
    assert np.isfinite(ranks[eligible]).any(axis=0).all() and np.isnan(ranks[~eligible]).all()
    for k, source in enumerate(ds.CS_RANK_SOURCES):  # 排名特征在同一个决策时点内严格单调于源特征
        for start, stop in ds._blocks(whole.hour_idx):
            rows = np.arange(start, stop)
            rows = rows[np.isfinite(whole.tab[rows, ds.TABLE_FEATURES.index(source)]) & eligible[rows]]
            order = np.argsort(whole.tab[rows, ds.TABLE_FEATURES.index(source)], kind="stable")
            assert np.all(np.diff(ranks[rows[order], k]) >= 0.0) and ranks[rows, k].min() >= 0.0 and ranks[rows, k].max() <= 1.0
    cutoff = T10.CUTOFFS[1]
    other = T10.build_world(tamper(world.panel, cutoff))  # 截止时刻及之后的行情、成交额、资金费率全部篡改，缺线格局不变
    later = extended_table(other.dense, other.universe.pools, aux=ds.synthetic_aux(other.dense))
    assert tuple(other.dense.symbols) == tuple(dense.symbols) and later.n == whole.n
    stamps = np.array([whole.start + int(h) * HOUR for h in whole.hour_idx])  # 每个样本的决策时刻
    keep = stamps < cutoff
    assert keep.any() and not keep.all()
    for name in ("tab", "seq", "sigma_day", "eligible"):  # 截止时刻之前的决策时点：特征、序列、波动与资格逐位不变
        left, right = getattr(whole, name)[keep], getattr(later, name)[keep]
        assert (np.array_equal(left, right) if left.dtype == bool else nan_equal(left, right)), name
    labelled = stamps + 24 * HOUR < cutoff  # 标签要看 t + 24h：整个标签窗口都在截止时刻之前的行才必须不变
    assert labelled.any() and nan_equal(whole.y[labelled], later.y[labelled]) and not nan_equal(whole.y[keep], later.y[keep])


def test_cross_section_ranks_and_rank_gauss_labels_match_hand_values():
    hour = np.array([0, 0, 0, 0, 4, 4, 8, 8, 8])
    values = np.array([3.0, 1.0, 3.0, np.nan, 5.0, 5.0, 10.0, 20.0, np.nan])
    ranks = ds.cross_section_ranks(values, hour)
    assert nan_equal(ranks, np.array([0.75, 0.0, 0.75, np.nan, 0.5, 0.5, 0.0, 1.0, np.nan]))  # [3, 1, 3]：名次 2.5 / 1 / 2.5 → (名次 − 1) / 2
    members = np.array([True, True, False, True, True, True, True, False, True])
    assert nan_equal(ds.cross_section_ranks(values, hour, members), np.array([1.0, 0.0, np.nan, np.nan, 0.5, 0.5, np.nan, np.nan, np.nan]))  # 不在参照池里的行记 NaN
    assert np.isnan(ds.cross_section_ranks(np.array([1.0, np.nan]), np.array([0, 0]))).all()  # 成员不足 2 个：该时点不参与
    labels = ds.rank_gauss_labels(np.array([0, 0, 0]), np.array([0.30, 0.10, 0.20]))
    normal = NormalDist()
    assert labels.tolist() == [pytest.approx(normal.inv_cdf(5 / 6)), pytest.approx(normal.inv_cdf(1 / 6)), pytest.approx(0.0)]
    assert ds.rank_gauss_labels(np.array([0, 0]), np.array([0.2, 0.2])).tolist() == [0.0, 0.0]  # 并列取平均名次
    wide = ds.rank_gauss_labels(np.zeros(1001), np.arange(1001.0))
    assert wide.min() == pytest.approx(-ds.GAUSS_CLIP) and wide.max() == pytest.approx(ds.GAUSS_CLIP) and wide[500] == 0.0
    assert np.isnan(ds.rank_gauss_labels(np.array([0, 0]), np.array([0.1, np.nan])).tolist()).all()
    y = np.array([0.1, 0.3, 0.2, 0.4, 0.4, 0.4, np.nan, 0.9])
    hours = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    assert ds.rank_gauss_scale(hours, y, np.arange(8)) == pytest.approx(float(np.median([np.std([0.1, 0.3, 0.2], ddof=1), 0.0])))  # 只有一个有效标签的时点不参与
    with pytest.raises(ValueError, match="拟合段没有任何"):
        ds.rank_gauss_scale(hours, y, np.array([6]))


@pytest.mark.slow
def test_the_rank_label_and_the_rank_feature_reference_pool_follow_the_registered_switches(_decoupled) -> None:
    world = _decoupled
    gauss = ds.build_samples(world.dense, world.train.pools, FIT_START, OOS_END, ds.WindowParams(label_mode=ds.LABEL_RANK_GAUSS), trade_pools=world.universe.pools)
    assert gauss.y_rank_gauss is not None and gauss.y_residual is None and gauss.y_fit is gauss.y_rank_gauss
    assert np.array_equal(np.isfinite(gauss.y_rank_gauss), np.isfinite(world.table.y_residual))  # 两种横截面标签的成员口径相同
    assert np.nanmax(np.abs(gauss.y_rank_gauss)) <= ds.GAUSS_CLIP
    aux = ds.synthetic_aux(world.dense)
    train_ranked = ds.build_samples(world.dense, world.train.pools, FIT_START, OOS_END, ds.WindowParams(extended_features=True), trade_pools=world.universe.pools, aux=aux, btc_symbol=BTC)
    trade_ranked = ds.build_samples(
        world.dense, world.train.pools, FIT_START, OOS_END, ds.WindowParams(extended_features=True, cs_rank_pool=ds.CS_RANK_TRADE), trade_pools=world.universe.pools,
        aux=aux, btc_symbol=BTC,
    )
    for k, source in enumerate(ds.CS_RANK_SOURCES):  # 参照池 = 交易池：每个时点交易池成员的排名恰好铺满 [0, 1]，且顺序与按训练池排名一致
        col = 28 + len(ds.BTC_REL_FEATURES) + k
        src = train_ranked.tab[:, ds.TABLE_FEATURES.index(source)]
        for start, stop in ds._blocks(train_ranked.hour_idx):
            rows = np.arange(start, stop)
            picked = rows[train_ranked.in_trade_pool[rows] & np.isfinite(src[rows]) & train_ranked.eligible[rows]]
            if picked.size >= 2:
                assert trade_ranked.tab[picked, col].min() == 0.0 and trade_ranked.tab[picked, col].max() == 1.0
                assert np.all(np.diff(train_ranked.tab[picked, col][np.argsort(src[picked], kind="stable")]) >= 0.0)
        outside = ~train_ranked.in_trade_pool
        assert np.isnan(trade_ranked.tab[outside, col]).all() and np.isfinite(train_ranked.tab[outside, col]).any()


# ======================================================================================
# 六、双树集成与特征重要性（规格书 3 实验 3 / 4.5）
# ======================================================================================
@pytest.mark.slow
def test_blend_predictions_demean_each_sub_model_within_the_timestamp_and_mix_fifty_fifty(panel_world, tmp_path: Path) -> None:
    table = panel_world[0].table
    rng = np.random.default_rng(3)
    rows = np.flatnonzero(np.isfinite(table.y))[:600]
    hour = table.hour_idx[rows]
    picked = rows[np.isin(hour, [h for h in np.unique(hour) if (hour == h).sum() >= 3])]  # 每个时点 >= 3 个成员：去均值有定义
    member = lambda value: {"rows": picked, "pred": rng.normal(0.0, 0.01, picked.size) + value, "fold_ids": np.zeros(picked.size, dtype=int),  # noqa: E731
                            "training": [{"fold": 0, "best_epoch": int(value)}], "source": None}
    lgbm = ai.ensemble_predictions(table, [member(k) for k in range(3)], seeds=(42, 1042, 2042))
    cat = ai.ensemble_predictions(table, [member(10 + k) for k in range(3)], seeds=(42, 1042, 2042))
    out = ai.blend_predictions(table, lgbm, cat)
    stamps = table.hour_idx[np.asarray(lgbm["rows"])]
    expected = 0.5 * ds.residual_labels(stamps, np.asarray(lgbm["pred"])) + 0.5 * ds.residual_labels(stamps, np.asarray(cat["pred"]))
    assert np.array_equal(out["pred"], expected) and np.isfinite(out["pred"]).all()
    assert np.array_equal(out["rows"], lgbm["rows"]) and np.array_equal(out["fold_ids"], lgbm["fold_ids"]) and out["training"] == [] and out["source"] is None
    assert list(out["member_folds"]) == ["lgbm:42", "lgbm:1042", "lgbm:2042", "catboost:42", "catboost:1042", "catboost:2042"]
    assert all(isinstance(folds, list) and len(folds) == 1 for folds in out["member_folds"].values())  # 扁平结构：与单模型集成组的 members 同构
    assert out["member_folds"]["lgbm:1042"] == [{"fold": 0, "best_epoch": 1}] and out["member_folds"]["catboost:2042"] == [{"fold": 0, "best_epoch": 12}]
    tilted = ai.blend_predictions(table, lgbm, cat, weight=0.3)
    assert np.array_equal(tilted["pred"], 0.3 * ds.residual_labels(stamps, np.asarray(lgbm["pred"])) + 0.7 * ds.residual_labels(stamps, np.asarray(cat["pred"])))
    short = dict(lgbm, rows=lgbm["rows"][:-1], pred=lgbm["pred"][:-1], fold_ids=lgbm["fold_ids"][:-1])
    with pytest.raises(ValueError, match="行不一致"):
        ai.blend_predictions(table, short, cat)
    assert ai.BLEND_MEMBERS == (tr.LGBM, tr.CATBOOST) and ai.BLEND_WEIGHT == 0.5 and tr.BLEND in ai.MODEL_KINDS
    with pytest.raises(ValueError, match="--reuse-preds 不支持"):  # 双树集成的成员预测不落盘：没有可复用的样本外预测文件
        ai.run_indep_ai(copy.deepcopy(load_config(AI_DIR / "p13a_f3_rank_blend.yaml")), smoke=True, save=False, console=quiet(), reuse_preds=tmp_path)
    params = ai.smoke_params(ai.load_params(load_config(AI_DIR / "p13a_f3_rank_blend.yaml")))
    assert params.model_kind == tr.BLEND and isinstance(params.model_params, tr.BlendParams)
    with pytest.raises(ValueError, match="不拟合集成"):
        ai.fit_fold(panel_world[0], params, 0, 42)  # fit_fold 只拟合单个子模型


def test_feature_importance_shares_average_over_every_sub_model_seed_and_fold() -> None:
    wide = SimpleNamespace(model_kind=tr.BLEND, window=ds.WindowParams(extended_features=True))
    unit = lambda index: [1.0 if k == index else 0.0 for k in range(48)]  # noqa: E731
    folds_of = lambda *vectors: [{"fold": k, "feature_importance": unit(v)} for k, v in enumerate(vectors)]  # noqa: E731
    public = {"g1": {"training": {"folds": [], "members": {
        "lgbm:42": folds_of(0, 0), "lgbm:1042": folds_of(1), "catboost:42": folds_of(2, 47), "catboost:7": [{"fold": 0, "best_epoch": 1}],
    }}}}
    out = ai._feature_importance(wide, public)
    assert out["names"] == list(ds.feature_names(True)) and out["n_models"] == {"lgbm": 3, "catboost": 2}
    assert out["by_model"]["lgbm"] == [(2.0 / 3 if k == 0 else 1.0 / 3 if k == 1 else 0.0) for k in range(48)]
    assert out["by_model"]["catboost"] == [0.5 if k in (2, 47) else 0.0 for k in range(48)]
    assert out["mean"] == pytest.approx([(2.0 / 5 if k == 0 else 1.0 / 5 if k == 1 else 1.0 / 5 if k in (2, 47) else 0.0) for k in range(48)])
    assert sum(out["mean"]) == pytest.approx(1.0) and sum(out["by_model"]["catboost"]) == pytest.approx(1.0)
    unit28 = lambda index: [1.0 if k == index else 0.0 for k in range(28)]  # noqa: E731
    single = ai._feature_importance(
        SimpleNamespace(model_kind=tr.LGBM, window=ds.WindowParams()),
        {"42": {"training": {"folds": [{"fold": 0, "feature_importance": unit28(3)}, {"fold": 1, "feature_importance": unit28(4)}]}}},
    )
    assert single["by_model"] == {"lgbm": [0.5 if k in (3, 4) else 0.0 for k in range(28)]} and single["n_models"] == {"lgbm": 2} and len(single["mean"]) == 28
    with pytest.raises(RuntimeError, match="没有任何一折带 gain 占比"):
        ai._feature_importance(SimpleNamespace(model_kind=tr.RIDGE, window=ds.WindowParams()), {"42": {"training": {"folds": [{"fold": 0}]}}})


# ======================================================================================
# 七、四份配置的登记、全开关冒烟与报告
# ======================================================================================
WINDOW_KEYS = {"run.name", "data.panel_dir", "data.start", "data.end", "data.sealed_from", "folds.fit_start", "folds.oos_start", "folds.oos_end", "folds.n_folds"}
F1_KEYS = WINDOW_KEYS | {"data.aux_panel_dir", "universe.train_top_n", "universe.train_min_adv_usd"}
F2_KEYS = F1_KEYS | {"window.extended_features", "window.cs_rank_pool", "diagnostics.feature_importance"}
F3_KEYS = F2_KEYS | {"model.kind", "window.label_mode"}
REGISTERED: dict[str, tuple[set[str], tuple[str, ...]]] = {  # 相对父配置允许出现的全部差异键：登记的扁平键 + 允许的嵌套前缀
    "p13a_base": (WINDOW_KEYS, ()),
    "p13a_f1_pool_guard": (F1_KEYS, ("trading.crash_guard.",)),
    "p13a_f2_rich_features": (F2_KEYS, ("trading.crash_guard.",)),
    "p13a_f3_rank_blend": (F3_KEYS, ("trading.crash_guard.", "model.params.")),
}
P13_STEMS = tuple(sorted(REGISTERED))
GROUP_SEEDS = ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))  # 四组实验共用同一套 3×3 种子集成（规格书 3）


def registered_keys(stem: str, *frames: dict[str, Any]) -> set[str]:
    keys, prefixes = REGISTERED[stem]
    return keys | {key for frame in frames for key in frame if key.startswith(prefixes)}


@pytest.mark.parametrize("stem", P13_STEMS)
def test_p13_configs_differ_from_the_a3_parent_only_in_the_registered_keys(stem: str) -> None:
    parent, child = load_config(A3_CONFIG), load_config(AI_DIR / f"{stem}.yaml")
    old, new = flat_config(parent), flat_config(child)
    diff = key_differences(old, new)
    assert diff == registered_keys(stem, old, new), sorted(diff ^ registered_keys(stem, old, new))
    assert new["run.name"] == stem and child["run"]["seeds"] == [seed for group in GROUP_SEEDS for seed in group]
    assert child["run"]["ensemble_groups"] == [list(group) for group in GROUP_SEEDS]
    # 开发验证窗（AGENTS.md 第 6.1 节）：面板右端与样本外右端都是 2026-05-31 23:00 UTC，21 个等长 3 月折恰好铺满 2021-03 ~ 2026-05
    assert new["data.end"] == new["folds.oos_end"] == "2026-05-31 23:00:00" and new["data.sealed_from"] == "2026-06-01 00:00:00"
    assert new["data.start"] == "2020-01-01" and new["folds.fit_start"] == "2020-07-01" and new["folds.oos_start"] == "2021-03-01"
    assert new["folds.n_folds"] == 21 and new["folds.test_months"] == 3 and new["folds.val_days"] == 30 and new["folds.purge_hours"] == 24
    assert new["data.panel_dir"] == "outputs/p13a_dev_panels/panel"  # 只读 data_ext 导出的开发验证面板，不覆盖 data/
    if stem != "p13a_base":
        assert child["trading"]["crash_guard"] == {"enabled": True, **GUARD} and new["universe.train_top_n"] == 50 and new["universe.train_min_adv_usd"] == 20_000_000
        assert new["universe.top_n"] == 20 and new["universe.min_adv_usd"] == 50_000_000 and new["data.aux_panel_dir"] == "outputs/p13a_dev_panels/aux_panel"
    if stem in ("p13a_f2_rich_features", "p13a_f3_rank_blend"):
        assert new["window.extended_features"] is True and new["window.cs_rank_pool"] == "train" and new["diagnostics.feature_importance"] is True
    if stem == "p13a_f3_rank_blend":
        b3 = flat_config(load_config(AI_DIR / "p10_ai_r_b3_catboost.yaml"))
        assert new["model.kind"] == tr.BLEND and new["window.label_mode"] == "cs_rank_gauss"
        assert {key.removeprefix("model.params.lgbm."): value for key, value in new.items() if key.startswith("model.params.lgbm.")} == {
            key.removeprefix("model.params."): value for key, value in old.items() if key.startswith("model.params.")
        }  # LightGBM 子模型沿用 B2 的锁定超参（就是 A3 自己那一套）
        assert {key.removeprefix("model.params.catboost."): value for key, value in new.items() if key.startswith("model.params.catboost.")} == {
            key.removeprefix("model.params."): value for key, value in b3.items() if key.startswith("model.params.")
        }  # CatBoost 子模型沿用 B3 的锁定超参


@pytest.mark.parametrize("stem", P13_STEMS)
def test_p13_configs_have_no_macro_section_no_absolute_path_and_no_secret(stem: str) -> None:
    cfg = load_config(AI_DIR / f"{stem}.yaml")
    flat = flat_config(cfg)
    assert "macro" not in cfg and not any("macro" in key.lower() for key in flat)
    for key, value in flat.items():
        assert not any(word in key.lower() for word in ("secret", "password", "api_key", "token")), key
        if isinstance(value, str):
            assert not re.match(r"^[A-Za-z]:[\\/]|^/|^file:", value), (stem, key, value)
            assert "secret" not in value.lower() and "password" not in value.lower(), (stem, key, value)


@pytest.mark.parametrize("stem", P13_STEMS)
def test_p13_params_carry_the_dev_seal_and_exactly_the_registered_switches(stem: str) -> None:
    cfg = load_config(AI_DIR / f"{stem}.yaml")
    params = ai.load_params(cfg, run_id=stem)
    on = {key: key in flat_config(cfg) for key in ("universe.train_top_n", "trading.crash_guard.enabled", "window.extended_features", "diagnostics.feature_importance")}
    decoupled, guard, extended, importance = (on[key] for key in ("universe.train_top_n", "trading.crash_guard.enabled", "window.extended_features", "diagnostics.feature_importance"))
    blend = params.model_kind == tr.BLEND
    assert params.sealed_from == DEV_SEALED_FROM and params.data_end == datetime(2026, 5, 31, 23, tzinfo=UTC)
    assert len(ai.build_folds(params.folds)) == 21 and ai.build_folds(params.folds)[0].test_start == datetime(2021, 3, 1, tzinfo=UTC)
    assert params.phase13 == (decoupled or guard or extended or blend or params.window.label_mode == ds.LABEL_RANK_GAUSS)
    assert params.needs_aux == (guard or extended) and (params.aux_panel_dir is not None) == (guard or extended)
    assert params.aux_panel_dir == (REPO_ROOT / "outputs" / "p13a_dev_panels" / "aux_panel") if params.aux_panel_dir is not None else True
    assert (params.universe.train_top_n, params.universe.train_min_adv_usd) == ((50, 20_000_000.0) if decoupled else (None, None))
    assert (params.rules.crash_guard == bt.CrashGuard(**GUARD)) if guard else params.rules.crash_guard is None
    assert params.rules.phase10 and params.rules.decision_hours == 24 and params.rules.funding_filter_24h_cap == 0.0008
    assert params.window.extended_features is extended and params.window.cs_rank_pool == ds.CS_RANK_TRAIN
    assert params.window.label_mode == ("cs_rank_gauss" if blend else "cs_residual") and params.feature_importance is importance
    assert params.ensemble_groups == GROUP_SEEDS and params.repetitions == ("g1", "g2", "g3") and isinstance(params.model_params, tr.BlendParams) is blend
    trading = dataclasses.asdict(params.rules)
    assert {key: trading[key] for key in T10.LOCKED_TRADING} == T10.LOCKED_TRADING
    snapshot = yaml.safe_load(ai.snapshot(cfg, params))["resolved"]
    assert datetime.fromisoformat(snapshot["data"]["sealed_from"]) == DEV_SEALED_FROM and ("aux_panel_dir" in snapshot["data"]) is (guard or extended)
    assert ("train_top_n" in snapshot["universe"]) is decoupled and ("crash_guard" in snapshot["trading"]) is guard
    assert ("extended_features" in snapshot["window"]) is extended and ("cs_rank_pool" in snapshot["window"]) is extended
    assert snapshot["window"].get("label_mode") == ("cs_rank_gauss" if blend else "cs_residual") and ("feature_importance" in snapshot.get("diagnostics", {})) is importance
    line = params.config_line()
    assert "24H 决策" in line and "资金费负担过滤" in line and "原始预测等权集成" in line
    assert ("崩盘 / 脱锚接飞刀防线" in line) is guard and ("训练池 Top-50" in line) is decoupled and ("+20 维扩展特征" in line) is extended
    assert ("等权集成（50% LightGBM" in line) is blend and ("cs_rank_gauss" in line) is blend


@pytest.fixture(scope="module")
def p13_smokes() -> dict[str, dict[str, Any]]:
    return {stem: smoke_of(AI_DIR / f"{stem}.yaml")[0] for stem in P13_STEMS}


@pytest.mark.slow
def test_each_p13_smoke_registers_exactly_its_switches(p13_smokes) -> None:
    for stem, summary in p13_smokes.items():
        later = stem != "p13a_base"
        extended, blend = stem in ("p13a_f2_rich_features", "p13a_f3_rank_blend"), stem == "p13a_f3_rank_blend"
        assert summary["stage"] == ai.STAGE_P13 and summary["run_name"] == stem and summary["smoke"] is True
        upgrade = summary["upgrade"]
        assert upgrade["train_pool"] == ({"top_n": 50, "min_adv_usd": 20_000_000.0, "trade_top_n": 20, "trade_min_adv_usd": 50_000_000.0} if later else None)
        assert upgrade["crash_guard"] == ({**GUARD, "window_hours": 72} if later else None)
        assert upgrade["extended_features"] == ({"n_base": 28, "n_extended": 20, "names": list(ds.AUX_FEATURES), "cs_rank_pool": "train"} if extended else None)
        assert upgrade["blend"] == ({"members": ["lgbm", "catboost"], "weight": 0.5, "demeaned_within": "decision_timestamp"} if blend else None)
        assert upgrade["label_mode"] == ("cs_rank_gauss" if blend else "cs_residual")
        assert ("feature_importance" in summary) is extended and summary["model"]["n_features"] == (48 if extended else 28)
        assert summary["seeds"] == ["g1", "g2", "g3"] and summary["ensemble"]["n_groups"] == 3 and summary["funding_filter"]["cap"] == 0.0008
        totals = summary["inventory"]["totals"]["test"]
        assert ("removed_not_trade_pool" in totals) is later and totals["n_windows"] == p13_smokes["p13a_base"]["inventory"]["totals"]["test"]["n_windows"]
        for run in summary["runs"].values():
            for level in run["levels"].values():
                assert level["identity_error"] < 1e-9 and ("crash_guard" in level) is later
                if later:  # 事件数 = 三类动作之和；命中数可以大于事件数（同一事件可以同时命中多道防线）
                    counts = level["crash_guard"]
                    assert set(counts) == set(bt.CRASH_COUNT_KEYS) and all(value >= 0 for value in counts.values())
                    assert counts["n_block_open"] + counts["n_degrade_reverse"] + counts["n_cancel_pending"] <= sum(
                        counts[key] for key in ("n_hit_drop", "n_hit_drawdown", "n_hit_depeg")
                    )
                    if extended or stem == "p13a_f1_pool_guard":
                        assert counts["n_hit_depeg"] == 0  # 合成扩展面板的标记价 = 指数价：脱锚一道从不触发


def tables_are_well_formed(markdown: str) -> bool:
    """每张 Markdown 表（连续以 ``|`` 开头的行）里各行的竖线数一致（单元格里的 ``|`` 会把一行拆坏）。"""
    widths: list[int] = []

    def flush() -> bool:
        nonlocal widths
        ok = len(set(widths)) == 1
        widths = []
        return ok

    for line in markdown.splitlines():
        if line.startswith("|"):
            widths.append(line.count("|"))
        elif widths and not flush():
            return False
    return not widths or flush()


@pytest.mark.slow
def test_the_p13_smoke_reports_render_exactly_the_registered_blocks(p13_smokes) -> None:
    base, f1 = (rp.summary_markdown(p13_smokes[stem]) for stem in ("p13a_base", "p13a_f1_pool_guard"))
    f2, f3 = (rp.summary_markdown(p13_smokes[stem]) for stem in ("p13a_f2_rich_features", "p13a_f3_rank_blend"))
    for text in (base, f1, f2, f3):
        assert f"— {ai.STAGE_P13}样本外报告" in text and tables_are_well_formed(text)
    assert "样本外报告（B2 LightGBM）样本外报告" not in base  # 抬头不重复「样本外报告」
    assert "样本外报告（B2 LightGBM）" in base and "样本外报告（B2 LightGBM + B3 CatBoost 等权集成）" in f3
    words = ("崩盘防线：", "训练 / 交易币池解耦：", "扩展特征：", "双树集成：", "cs_rank_gauss")
    assert not any(word in base for word in words)  # 对照组：四个开关全关，一行都不写
    assert all(word in text for word in words[:2] for text in (f1, f2, f3)) and all(word in text for word in words[:3] for text in (f2, f3))
    assert "扩展特征" not in f1 and "双树集成" not in f1 and "双树集成" not in f2 and "cs_rank_gauss" not in f2
    bullets = [line for line in f3.splitlines() if line.startswith("- ")]
    assert any(line.startswith("- 标签口径：训练与早停用单时间戳横截面平均名次的高斯分位标签（`cs_rank_gauss`") for line in bullets)
    assert any(line.startswith("- 训练 / 交易币池解耦：训练池取月度 Top 50（30 天日均成交额 ≥ 20,000,000 美元），交易池仍是 Top 20（≥ 50,000,000 美元）") for line in bullets)
    assert any(line.startswith("- 崩盘防线：只用决策时点之前已闭合的数据，72h 内 24h 跌幅 ≤ -25%、72h 高点回撤 ≤ -35%、或标记价对指数价的偏离 ≥ 3.0%") for line in bullets)
    assert any(line.startswith("- 扩展特征：在 28 维之上加 20 维（BTC 相对强弱 4 / 横截面排名 6 / 期现基差 4 / 5 分钟微结构 6），排名特征的参照池 = 训练池") for line in bullets)
    assert any(line.startswith("- 双树集成：LightGBM 与 CatBoost 两个子模型各自的原始预测等权平均后先在决策时点内横截面去均值，再按 50% + 50% 合成") for line in bullets)
    assert "集成组（两个子模型各自的原始预测等权平均后先在决策时点内去均值、再 50% + 50% 合成，然后做状态机；每组一条账本）" in f3
    assert "LightGBM 42 / 1042 / 2042 ; CatBoost 42 / 1042 / 2042" in f3 and "g1 · LightGBM 42" in f3 and "g3 · CatBoost 4026" in f3
    assert "成员（子模型 种子）" in f3 and "原始预测等权平均后再做横截面去均值与状态机" in f1 and "g1 · 42" in f1  # 单模型集成的原文不变
    assert "阶段十三-A 独立 AI 线特征、币池与风控升级" not in rp.summary_markdown(smoke_of(A3_CONFIG)[0])  # A3 自己仍标阶段十一


@pytest.mark.slow
def test_the_f3_smoke_writes_the_crash_events_with_closed_ledgers_and_the_gain_shares(tmp_path: Path) -> None:
    cfg = T10.redirected(AI_DIR / "p13a_f3_rank_blend.yaml", tmp_path)
    summary = ai.run_indep_ai(cfg, smoke=True, console=quiet())
    out = tmp_path / "outputs" / "smoke_lgbm_catboost_blend"  # 冒烟的运行目录按模型命名（与阶段十一的 smoke_lgbm 同一规则）
    files = sorted(path.name for path in out.iterdir())
    assert {"crash_guard_events_g1.csv", "predictions_g1.parquet", "ledger_base_g1.csv", "fills_base_g1.csv"} <= set(files)  # 逐笔事件表只在没有事件时不落盘
    assert not any(name.startswith("seed") for name in files) and not (tmp_path / "reports").exists()  # 冒烟不写 reports/；集成组没有逐种子文件
    events = pl.read_csv(out / "crash_guard_events_g1.csv")
    base = summary["runs"]["g1"]["levels"][summary["cost"]["base_tag"]]
    assert events.columns == list(bt.CRASH_SCHEMA) and events.height == sum(
        base["crash_guard"][key] for key in ("n_block_open", "n_degrade_reverse", "n_cancel_pending")
    ) and events.height > 0
    ledger = pl.read_csv(out / "ledger_base_g1.csv")
    assert base["identity_error"] < 1e-9 and ledger.height > 0 and set(ledger.columns) == set(bt.LEDGER_SCHEMA)
    importance = summary["feature_importance"]
    n_folds = len(summary["folds"])
    assert importance["n_models"] == {"lgbm": 9 * n_folds, "catboost": 9 * n_folds} and len(importance["mean"]) == len(importance["names"]) == 48
    assert sum(importance["mean"]) == pytest.approx(1.0) and min(importance["mean"]) >= 0.0 and set(importance["by_model"]) == {"lgbm", "catboost"}
    for run in summary["runs"].values():  # 每个成员种子的每一折都带一份 48 维 gain 占比
        assert all("feature_importance" in fold for folds in run["training"]["members"].values() for fold in folds)
        assert all(math.isclose(sum(fold["feature_importance"]), 1.0) for folds in run["training"]["members"].values() for fold in folds)
    for stem in ("p13a_base", "p13a_f1_pool_guard"):  # 没开只读诊断的配置：任何一折都不带 gain 占比，汇总里也没有这个键
        summary = p13_smoke(stem)
        assert "feature_importance" not in summary and all("feature_importance" not in fold for run in summary["runs"].values() for folds in run["training"]["members"].values() for fold in folds)


def p13_smoke(stem: str) -> dict[str, Any]:
    return smoke_of(AI_DIR / f"{stem}.yaml")[0]


def script_roots(script: str) -> set[str]:
    """子进程里导入一个入口脚本后，``sys.modules`` 里出现过的 ``src.*`` 顶层包：导入期的真实依赖闭包。"""
    code = f"import sys; sys.path.insert(0, 'scripts'); import {script[:-3]}; print(sorted(set(m.split('.')[1] for m in sys.modules if m.startswith('src.'))))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=True).stdout.strip()
    return {f"src.{name}" for name in ast.literal_eval(out)}


@pytest.mark.slow
def test_the_panel_export_script_stays_inside_the_joint_layer_and_never_touches_the_ai_line() -> None:
    static = {name.removeprefix("scripts.") for name in imported_modules(REPO_ROOT / "scripts" / "build_p13a_dev_panels.py") if name.startswith(("src.", "scripts.src."))}
    assert "src.joint.data_ext_adapter" in static and {".".join(name.split(".")[:2]) for name in static} <= SHARED | {"src.joint", "src.carry"}
    roots = script_roots("build_p13a_dev_panels.py")  # 运行期闭包与阶段十二-B 的导出脚本相同：共享底座 + 联合层（连带 carry / oi_rev）+ 适配器读的 data_ext
    assert roots == (SHARED - {"src"}) | {"src.joint", "src.carry", "src.oi_rev", "src.data_ext"}  # 运行期闭包只列顶层子包


# ======================================================================================
# 八、横向对比（规格书第 4 ~ 5 节）：在伪造的入库树上手算核对
# ======================================================================================
P13_TAGS = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")
P13_TAG_FACTOR = dict(zip(P13_TAGS, (0.9, 1.0, 0.85, 0.7, 1.1), strict=True))
P13_DAYS = [datetime(2021, 3, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2021, 3, 1)).days)]
T3_DAYS = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 6, 1) - datetime(2023, 12, 1)).days)]  # 登记在开发窗内的 T3 产物
BLIND_DAYS = [datetime(2021, 2, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2022, 12, 1) - datetime(2021, 2, 1)).days)]
P13_MADE = {  # 每场的构造参数：三个集成组的净夏普目标、与规则日收益的 β（β = 0.315 时相关性约 0.3）、月度单边换手、LUNA 切片净收益
    "P13_BASE": {"sharpe": (0.80, 0.90, 1.00), "beta": 0.12, "turnover": 3.0, "luna": -0.10},
    "P13_F1": {"sharpe": (1.05, 1.10, 1.15), "beta": 0.12, "turnover": 3.4, "luna": -0.05},
    "P13_F2": {"sharpe": (1.30, 1.35, 1.50), "beta": 0.315, "turnover": 4.2, "luna": -0.04},
    "P13_F3": {"sharpe": (0.95, 1.00, 1.05), "beta": 0.12, "turnover": 3.0, "luna": -0.09},
}


def _p13_returns(rng: np.random.Generator, beta: float, luna: float, target: float, rule: dict[str, float]) -> list[float]:
    """一段日收益：与规则重叠的日子 = β × 规则日收益 + 噪声，其余是噪声；LUNA 切片覆写成复利净收益约 ``luna``；再整体平移一个常数
    漂移，使全窗净夏普恰为 ``target``（二分求解；平移量很小，LUNA 切片的净收益只在千分位上变）。"""
    days = [day.strftime("%Y-%m-%d") for day in P13_DAYS]
    raw = np.array([beta * rule.get(day, 0.0) + rng.normal(0.0, 0.01) for day in days])
    window = [k for k, day in enumerate(days) if "2022-05-07" <= day <= "2022-05-18"]
    raw[window] = (1.0 + luna) ** (1.0 / len(window)) - 1.0
    low, high = -0.01, 0.01
    for _ in range(200):
        mid = 0.5 * (low + high)
        if bt.sharpe_of(raw + mid) < target:
            low = mid
        else:
            high = mid
    return (raw + 0.5 * (low + high)).tolist()


def _p13_level_block(sharpe: float, turnover: float, fees: float, crash: dict[str, int] | None) -> dict[str, Any]:
    block = {
        "metrics": {**{key: 0.01 for key in cp.SEED_KEYS}, "sharpe": sharpe, "ann_return": 0.1 * sharpe, "max_drawdown": -0.05 * sharpe},
        "pnl": {"sum_price_pnl": 0.3, "sum_funding": 0.0, "sum_fees": fees, "unrealized_end": 0.0, "net": 0.3 - fees},
        "turnover": {"monthly_one_way_turnover": turnover, "daily_one_way_turnover": turnover / 30.0, "one_way_traded_multiple": turnover * 12.0},
        "shock": {}, "funding_filter": None, "identity_error": 0.0, "counts": {},
    }
    if crash is not None:
        block["crash_guard"] = {"n_block_open": crash["block"], "n_degrade_reverse": crash["degrade"], "n_cancel_pending": 0, "n_hit_drop": crash["block"] + crash["degrade"],
                                "n_hit_drawdown": crash["block"], "n_hit_depeg": 0, "affected_notional": 0.01 * (crash["block"] + crash["degrade"])}
    return block


def _p13_tree(root: Path) -> dict[str, Any]:
    """伪造的「阶段十三-A 四场已入库」仓库：四场运行的汇总与配置快照、本地的逐笔防线事件，`T3_ASVOL` 的入库汇总与本地逐日净值，以及
    `B_A3` 的入库汇总。返回构造用的日收益与规则序列供手算核对。"""
    rng = np.random.default_rng(13)
    # 规则序列先按原先的长度（到 2026-12-01）抽满再截到开发窗右端：随机流与其后的全部构造逐位相同；T3 产物的登记与物理边界都在开发窗内
    near_nav = (1.0 + np.cumsum(rng.normal(0.0005, 0.01, (datetime(2026, 12, 1) - datetime(2023, 12, 1)).days)))[:len(T3_DAYS)]
    early_nav = 1.0 + np.cumsum(rng.normal(0.0003, 0.01, len(BLIND_DAYS)))
    rule_near = dict(zip([day.strftime("%Y-%m-%d") for day in T3_DAYS], near_nav.tolist(), strict=True))
    rule_early = dict(zip([day.strftime("%Y-%m-%d") for day in BLIND_DAYS], early_nav.tolist(), strict=True))
    near = {day: value / prev - 1.0 for day, value, prev in zip(list(rule_near)[1:], list(rule_near.values())[1:], list(rule_near.values())[:-1], strict=True)}
    early = {day: value / prev - 1.0 for day, value, prev in zip(list(rule_early)[1:], list(rule_early.values())[1:], list(rule_early.values())[:-1], strict=True)}
    made: dict[str, dict[str, list[float]]] = {}
    for code, spec in P13_MADE.items():
        made[code] = {group: _p13_returns(rng, spec["beta"], spec["luna"], target, near) for group, target in zip(("g1", "g2", "g3"), spec["sharpe"], strict=True)}
    for k, (code, run_id) in enumerate(cp.P13_RUNS):
        spec, runs = P13_MADE[code], {}
        for n, group in enumerate(("g1", "g2", "g3")):
            returns = made[code][group]
            sharpe = bt.sharpe_of(np.asarray(returns))
            crash = None if code == "P13_BASE" else {"block": 10 + 10 * k, "degrade": k}
            levels = {tag: _p13_level_block(sharpe * P13_TAG_FACTOR[tag], spec["turnover"], 0.02 + 0.01 * k, crash) for tag in P13_TAGS}
            levels["0.0800%"].update(daily_dates=[day.strftime("%Y-%m-%d") for day in P13_DAYS], daily_returns=returns)
            runs[group] = {
                "levels": levels, "training": {"folds": [], "members": {f"lgbm:{42 + 1000 * n}": [{"fold": 0, "best_epoch": 5}]}},
                "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05 + 0.01 * k, "icir": 0.2 + 0.01 * k, "n_periods": 10}},
                                "folds": []},
                "phases": {}, "pnl": levels["0.0800%"]["pnl"],
            }
        importance = None
        if code in ("P13_F2", "P13_F3"):
            names = list(ds.feature_names(True))
            share = [0.5 / 28] * 28 + [0.5 / 20] * 20
            importance = {"names": names, "mean": share, "by_model": {"lgbm": share, **({"catboost": share} if code == "P13_F3" else {})}, "n_models": {"lgbm": 63}}
        on = {"P13_BASE": (False, False, False, False), "P13_F1": (True, True, False, False), "P13_F2": (True, True, True, False), "P13_F3": (True, True, True, True)}[code]
        summary = {
            "run_id": run_id, "run_name": run_id, "smoke": False, "stage": ai.STAGE_P13, "seeds": ["g1", "g2", "g3"], "median_seed": "g2",
            "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(P13_DAYS), "n_folds": 21},
            "cost": {"order": list(P13_TAGS), "base_tag": "0.0800%"}, "phase_order": [], "model": {"kind": tr.BLEND if on[3] else tr.LGBM, "label": code, "detail": "fixture",
                                                                                                     "n_params": None, "params": {"x": 1.0}},
            "aggregate": {"levels": {tag: {"metrics": {"sharpe": 0.0}} for tag in P13_TAGS}, "phases": {}, "diagnostics": {}, "yearly": []},
            "mapping": {"decision_hours": 24, "signal_mode": "cs_demean"}, "funding_filter": {"cap": 0.0008, "window_hours": 24},
            "ensemble": {"n_groups": 3, "groups": [{"id": g, "seeds": list(seeds), "members": [{"seed": s, "source": None, "rank_ic": 0.05, "n_predictions": 1} for s in seeds]}
                                                    for g, seeds in zip(("g1", "g2", "g3"), cp.P11_LOCKED_GROUPS, strict=True)]},
            "upgrade": {
                "train_pool": {**cp.P13_TRAIN_POOL} if on[0] else None, "crash_guard": {**GUARD, "window_hours": 72} if on[1] else None,
                "extended_features": {"n_base": 28, "n_extended": 20, "names": list(ds.AUX_FEATURES), "cs_rank_pool": "train"} if on[2] else None,
                "label_mode": "cs_rank_gauss" if on[3] else "cs_residual",
                "blend": {"members": ["lgbm", "catboost"], "weight": 0.5, "demeaned_within": "decision_timestamp"} if on[3] else None,
            },
            "feature_importance": importance, "inventory": {"totals": {}}, "runs": runs,
        }
        P9._write_json(root / cp.AI_DIR / run_id / "summary.json", summary)
        config = {"data": {"panel_dir": "outputs/p13a_dev_panels/panel", "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00"},
                  "window": {}, "trading": {"entry_thresh": 0.002, "exit_thresh": 0.0004}, "universe": {}}
        (root / cp.AI_DIR / run_id / "config_snapshot.yaml").write_text(yaml.safe_dump({"config": config}), encoding="utf-8")
        if code != "P13_BASE":
            folder = root / cp.DETAILS_DIR / run_id
            folder.mkdir(parents=True)
            crash = {"block": 10 + 10 * k, "degrade": k}
            for group in ("g1", "g2", "g3"):
                rows = [(datetime(2022, 5, 10, tzinfo=UTC) + timedelta(hours=n), n, "X/USDT:USDT", "block_open" if n < crash["block"] else "degrade_reverse", 0.05, 0.05,
                        -0.3, -0.4, None, n < crash["block"], True, False) for n in range(crash["block"] + crash["degrade"])]
                pl.DataFrame(rows, schema=bt.CRASH_SCHEMA, orient="row").write_csv(folder / f"crash_guard_events_{group}.csv")
    # T3_ASVOL：入库汇总 + 本地逐日净值（2023-12-01 ~ 2026-05-31，登记与物理边界都在开发窗内）
    nav = near_nav
    write_rule_source(root, cp.P13_RULE_RUN)
    P9._write_json(root / cp.RULE_DIR / cp.P13_RULE_RUN / "summary.json", {
        "config_line": "fixture", "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(T3_DAYS)},
        "metrics": {**{key: 0.0 for key in cp.METRIC_KEYS}, "total_return": float(nav[-1] - 1.0)},
        "stress": [{**{key: 0.0 for key in cp.METRIC_KEYS}, "cost_one_way": 0.0005, "tag": "stress"}], "maker_stress": {**{key: 0.0 for key in cp.METRIC_KEYS}, "cost_one_way": 0.0003, "tag": "maker"},
        "pillars": {}, "yearly": [],
    })
    folder = root / cp.DETAILS_DIR / cp.P13_RULE_RUN
    folder.mkdir(parents=True)
    (folder / "daily_nav.csv").write_text("date,portfolio_0.0008\n" + "".join(f"{day:%Y-%m-%d},{float(value)!r}\n" for day, value in zip(T3_DAYS, nav, strict=True)), encoding="utf-8")
    # B_A3：盲测窗上的 A3（入库汇总，基准档日收益）
    blind_runs = {}
    for n, group in enumerate(("g1", "g2", "g3")):
        returns = [0.0002 + 0.0001 * n + 0.002 * value for value in list(early.values())[: len(BLIND_DAYS) - 1]]  # 2021 为正、2022 为负
        hole = [k for k, day in enumerate(BLIND_DAYS[1:]) if "2022-05-07" <= day.strftime("%Y-%m-%d") <= "2022-05-18"]
        for k in hole:
            returns[k] = 0.90 ** (1.0 / len(hole)) - 1.0  # LUNA 切片同样亏 10%：与 P13_BASE 的方向一致
        blind_runs[group] = {"levels": {"0.0800%": _p13_level_block(bt.sharpe_of(np.asarray(returns)), 3.0, 0.02, None) | {"daily_dates": [d.strftime("%Y-%m-%d") for d in BLIND_DAYS[1:]], "daily_returns": returns}, "0.1000%": _p13_level_block(1.0, 3.0, 0.02, None)},
                             "training": {"folds": []}, "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05, "icir": 0.2}}, "folds": []}, "phases": {}}
    P9._write_json(root / cp.AI_DIR / cp.P13_BLIND_AI[1] / "summary.json", {
        "run_id": cp.P13_BLIND_AI[1], "seeds": ["g1", "g2", "g3"], "median_seed": "g2", "window": {"oos_start": "2021-02-01T00:00:00+00:00", "oos_end": "2022-11-30T23:00:00+00:00", "n_days": len(BLIND_DAYS)},
        "cost": {"order": ["0.0800%", "0.1000%"], "base_tag": "0.0800%"}, "phase_order": [], "model": {"kind": "lgbm", "label": "B_A3", "detail": "fixture", "n_params": None, "params": {"x": 1.0}},
        "aggregate": {"levels": {tag: {"metrics": {}} for tag in ("0.0800%", "0.1000%")}, "phases": {}, "diagnostics": {}, "yearly": []}, "runs": blind_runs,
    })
    return {"made": made, "near": near, "early": early}


@pytest.fixture(scope="module")
def landed_p13(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p13_landed")
    return root, _p13_tree(root)


@pytest.mark.slow
def test_p13_comparison_matches_hand_computed_numbers_and_the_registered_verdicts(landed_p13) -> None:
    root, made = landed_p13
    report = cp.build_p13_comparison(root, gate_1="passed", gate_1_note="1234 passed")
    data, markdown = report["data"], report["markdown"]
    assert data["codes"] == [code for code, _ in cp.P13_RUNS] and data["facts"]["window"]["n_folds"] == 21 and data["gate_1"] == "passed"
    days = [day.strftime("%Y-%m-%d") for day in P13_DAYS]
    luna = next(name for name, _, _ in cp.P13_CRASHES if name == "LUNA")
    luna_medians: dict[str, float] = {}
    for code, spec in P13_MADE.items():
        values = [data["runs"][code]["seed_levels"][group]["0.0800%"]["sharpe"] for group in ("g1", "g2", "g3")]
        assert float(np.median(values)) == pytest.approx(spec["sharpe"][1], abs=1e-9) and max(values) - min(values) == pytest.approx(spec["sharpe"][2] - spec["sharpe"][0], abs=1e-6)
        per_group = [float(np.prod(1.0 + np.asarray([v for d, v in zip(days, made["made"][code][group], strict=True) if "2022-05-07" <= d <= "2022-05-18"])) - 1.0)
                     for group in ("g1", "g2", "g3")]
        luna_medians[code] = float(np.median(per_group))
        assert data["crashes"][code][luna]["total_return"]["median"] == pytest.approx(luna_medians[code], abs=1e-12)
        assert data["crashes"][code][luna]["n_days"] == 12 and data["crashes"][code]["519"]["n_days"] == 14 and data["crashes"][code]["FTX"]["n_days"] == 11
        assert sum(data["eras"][code][name]["n_days"] for name, _, _ in cp.P13_ERAS) == len(P13_DAYS)  # 三段时代恰好铺满开发窗
        table = dict(zip(days, made["made"][code]["g1"], strict=True))
        pairs = [(table[day], value) for day, value in made["near"].items() if day in table]
        left, right = (np.asarray([pair[k] for pair in pairs]) for k in (0, 1))
        near = data["correlation"]["segments"][cp.P13_RULE_SEGMENT][code]
        assert near["groups"]["g1"] == pytest.approx(float(np.corrcoef(left, right)[0, 1]), abs=1e-12) and near["n_days"] == len(pairs)
        assert near["window"] == ["2023-12-02", "2026-05-31"] and data["correlation"]["complete"]  # 只在四场与 T3_ASVOL 的重叠窗上：收益日从 12-02 起
        assert data["correlation"]["max_abs_median"][code] == pytest.approx(abs(near["median"]), abs=1e-15) and list(data["correlation"]["segments"]) == [cp.P13_RULE_SEGMENT]
        assert data["runs"][code]["seed_turnover_annual"]["g1"]["0.0800%"] == pytest.approx(12.0 * spec["turnover"])
    promotion = data["promotion"]
    assert promotion["nominated"] == ["P13_F1"] and {code: item["n_passed"] for code, item in promotion["candidates"].items()} == {"P13_F1": 6, "P13_F2": 3, "P13_F3": 4}
    f2, f3 = promotion["candidates"]["P13_F2"]["checks"], promotion["candidates"]["P13_F3"]["checks"]
    assert [f2[key]["passed"] for key in f2] == [True, False, True, False, False, True]  # 极差 0.20 不低于基准的 0.20；换手 50.4 > 41.4；相关性 ≈ 0.30
    assert [f3[key]["passed"] for key in f3] == [False, True, False, True, True, True]  # 夏普只提升 0.10；LUNA 只减亏约 10%
    assert f3["sharpe_gain"]["value"] == pytest.approx(0.10, abs=1e-6) and f2["corr"]["value"] > 0.20 and f2["turnover"]["value"] == pytest.approx(50.4)
    assert promotion["candidates"]["P13_F1"]["checks"]["luna_loss_cut"]["value"] == pytest.approx((luna_medians["P13_F1"] - luna_medians["P13_BASE"]) / -luna_medians["P13_BASE"])
    assert promotion["candidates"]["P13_F1"]["checks"]["luna_loss_cut"]["value"] > 0.40  # 构造的是 −5% 对 −10%
    assert promotion["base"]["luna_return"] == pytest.approx(-0.10, abs=0.01) and data["trend"]["consistent"] is True and not data["trend"]["divergent"]
    assert data["crash_blocks"]["P13_F1"][luna]["total"] == {"block_open": 60, "degrade_reverse": 3, "cancel_pending": 0}  # 每组 20 + 1 条，三组合计
    assert data["crash_blocks"]["P13_F2"][luna]["n_events"] == 96 and data["crash_blocks"]["P13_F3"]["FTX"]["n_events"] == 0  # 伪造的事件全在 LUNA 切片里
    top = data["importance"]["P13_F3"]["top"]
    assert [row["group"] for row in top] == ["BTC 相对"] * 4 + ["横截面排名"] * 6 + ["期现基差"] * 4 + ["5m 微结构"]
    assert data["importance"]["P13_F2"]["extended_share"] == pytest.approx(0.5) and data["importance"]["P13_F3"]["top_share"] == pytest.approx(0.375)
    assert tables_are_well_formed(markdown)
    for title in ("## 1. 21 折全窗总表", "## 2. 三段时代稳定性拆解", "## 3. 三大历史崩盘切片", "## 4. 与纯规则 T3_ASVOL 的日收益相关性",
                  "## 5. 特征重要性 Top-15 · P13_F2", "## 5. 特征重要性 Top-15 · P13_F3", "## 6. P13_BASE 对盲测窗 B_A3 的趋势核对",
                  "## 7. 事前登记晋级判定", "## 7b. 逐项判定", "## 8. 5m 微结构特征的覆盖（扩展面板各时代内的非空占比）",
                  "## 8b. 空仓月份与早停折（基准档；只描述，不进入任何判定）", "## 9. 口径说明"):
        assert title in markdown, title
    assert data["aux_coverage"] is None and f"本地扩展面板 `{cp.P13_AUX_DIR}` 不在" in markdown  # 伪造的入库树没有本地扩展面板：明说缺失
    assert data["flat"] == {code: None for code in cp.P13_CANDIDATES + (cp.P13_BASE,)}  # 没有本地账本：四场都记 -，不编造
    assert "| P13_BASE | - | - | - | - | - |" in markdown
    assert "提名 `P13_F1` 作为 Phase 14 一次性解封盲测的候选冠军" in markdown and "没有趋势背离" in markdown and "✓ 提名" not in markdown
    assert "`P13_F1` 6 / 6" in markdown and "| P13_F2 | 3 / 6 | 不提名 |" in markdown and "✗ 0.100" in markdown  # F3 的夏普提升 0.10
    unknown = cp.build_p13_comparison(root)["data"]["promotion"]  # Gate 1 未知：第 6 项不通过，F1 只剩 5 项
    assert unknown["nominated"] == [] and unknown["candidates"]["P13_F1"]["n_passed"] == 5


@pytest.mark.slow
def test_p13_comparison_refuses_inconsistent_inputs_and_flags_a_trend_divergence(landed_p13) -> None:
    root, _ = landed_p13
    folder = root / cp.AI_DIR / "p13a_f2_rich_features"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    original = copy.deepcopy(summary)
    summary["upgrade"]["extended_features"]["cs_rank_pool"] = "trade"
    P9._write_json(folder / "summary.json", summary)
    with pytest.raises(ValueError, match="参照池"):
        cp.build_p13_comparison(root)
    summary = copy.deepcopy(original)
    summary["window"]["n_folds"] = 12
    P9._write_json(folder / "summary.json", summary)
    with pytest.raises(ValueError, match="样本外窗口 / 折数不一致"):
        cp.build_p13_comparison(root)
    P9._write_json(folder / "summary.json", original)
    events = root / cp.DETAILS_DIR / "p13a_f1_pool_guard" / "crash_guard_events_g2.csv"
    text = events.read_text(encoding="utf-8")
    events.write_text("\n".join(text.splitlines()[:-1]) + "\n", encoding="utf-8")  # 少一行：与入库汇总的计数对不上
    with pytest.raises(ValueError, match="条事件对不上"):
        cp.build_p13_comparison(root)
    events.write_text(text, encoding="utf-8")
    blind = root / cp.AI_DIR / cp.P13_BLIND_AI[1] / "summary.json"
    original_blind = blind.read_bytes()
    payload = json.loads(blind.read_text(encoding="utf-8"))
    for group in ("g1", "g2", "g3"):  # B_A3 两个日历段都改成负收益：趋势背离
        returns = [-abs(value) - 0.001 for value in payload["runs"][group]["levels"]["0.0800%"]["daily_returns"]]
        payload["runs"][group]["levels"]["0.0800%"]["daily_returns"] = returns
        payload["runs"][group]["levels"]["0.0800%"]["metrics"]["sharpe"] = bt.sharpe_of(np.asarray(returns))
    P9._write_json(blind, payload)
    data = cp.build_p13_comparison(root)["data"]
    assert data["trend"]["divergent"] and data["trend"]["consistent"] is False and any(row["same_sign"] is False for row in data["trend"]["windows"])
    assert "**净收益异号，出现趋势背离（停止条件触发，请研发团队裁定）**" in cp.build_p13_comparison(root)["markdown"]
    blind.write_bytes(original_blind)


@pytest.mark.slow
def test_the_p13_compare_cli_writes_both_reports_and_prints_the_verdicts(landed_p13, capsys) -> None:
    root, _ = landed_p13
    assert compare_cli(["--root", str(root), "--gate-1", "passed", "--gate-1-note", "1234 passed"]) == 0
    out = root / cp.P13_OUT_DIR
    assert sorted(path.name for path in out.iterdir()) == ["comparison.json", "comparison.md", "comparison.version.json"]  # 二次返工 V2-P1-3：配对发布的版本指针
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "1234 passed" and data["promotion"]["nominated"] == ["P13_F1"]
    assert "series" not in json.dumps(data) and "daily_returns" not in json.dumps(data)  # 进 JSON 的部分不带逐组日收益序列
    printed = capsys.readouterr().out
    assert "提名 P13_F1" in printed and "没有趋势背离" in printed and "P13_F2 3 / 6" in printed and "中位 ρ" in printed
    assert tables_are_well_formed((out / "comparison.md").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_p13_coverage_reads_the_local_aux_panel_and_names_the_sparse_columns(landed_p13) -> None:
    root, _ = landed_p13
    folder = root / cp.P13_AUX_DIR / "year=2021" / "month=05"
    folder.mkdir(parents=True)

    def stamp(year: int, month: int, day: int = 1) -> datetime:
        return datetime(year, month, day, tzinfo=UTC)

    rows = [  # (时间戳, m5_oi_close, m5_taker_ratio_q90_q10, m5_top_ls_pos_close, m5_global_ls_acc_close)
        (stamp(2020, 6), 1.0, 1.0, 1.0, 1.0), (stamp(2020, 6, 2), 1.0, 1.0, 1.0, 1.0), (stamp(2020, 6, 3), 1.0, 1.0, 1.0, 1.0),  # 三段时代之外：不计
        (stamp(2021, 5), None, None, None, None), (stamp(2021, 5, 2), None, None, None, None), (stamp(2021, 5, 3), None, None, None, None),
        (stamp(2021, 5, 4), None, None, None, None), (stamp(2021, 6), 1.0, 1.0, None, 1.0),  # 第一段：5 行里只有 1 行有值，头部仓位比整列缺失
        (stamp(2022, 12), 1.0, 1.0, 1.0, 1.0), (stamp(2022, 12, 2), 1.0, 1.0, 1.0, 1.0),  # 第二段：齐全
        (stamp(2024, 1), 1.0, None, None, 1.0), (stamp(2024, 1, 2), 1.0, None, 1.0, 1.0),  # 第三段：taker 整列缺失、头部仓位比一半
    ]
    names = [name for name, _ in cp.P13_AUX_COLUMNS]
    frame = pl.DataFrame({"timestamp": [row[0] for row in rows], **{name: [row[k + 1] for row in rows] for k, name in enumerate(names)}},
                         schema={"timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in names}})
    frame.write_parquet(folder / "aux.parquet")
    try:
        coverage = cp.load_aux_coverage(root)
        report = cp.build_p13_comparison(root)
    finally:
        for path in sorted((root / cp.P13_AUX_DIR).rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        (root / cp.P13_AUX_DIR).rmdir()
    first, second, third = (coverage[name] for name, _, _ in cp.P13_ERAS)
    assert [first["n_rows"], second["n_rows"], third["n_rows"]] == [5, 2, 2]
    assert [first[name] for name in names] == pytest.approx([0.2, 0.2, 0.0, 0.2]) and [second[name] for name in names] == pytest.approx([1.0] * 4)
    assert [third[name] for name in names] == pytest.approx([1.0, 0.0, 0.5, 1.0])
    assert report["data"]["aux_coverage"] == coverage
    markdown = report["markdown"]
    section = markdown[markdown.index("## 8. 5m 微结构特征"):markdown.index("## 9. 口径说明")]
    assert ("第一段时代里非空占比不足 50.00% 的列：`m5_oi_close`（20.00%）、`m5_taker_ratio_q90_q10`（20.00%）、`m5_top_ls_pos_close`（0.00%）、"
            "`m5_global_ls_acc_close`（20.00%）" in section) and "口径说明，请研发团队确认" in section
    assert "| 20.00% | 20.00% | 0.00% | 20.00% |" in section and "| 100.00% | 0.00% | 50.00% | 100.00% |" in section and tables_are_well_formed(markdown)
    assert not (root / cp.P13_AUX_DIR).exists()
    assert cp.load_aux_coverage(root) is None  # 面板不在：明说缺失，不报错


@pytest.mark.slow
def test_p13_flat_facts_read_the_local_ledgers_fills_and_predictions(landed_p13) -> None:
    root, _ = landed_p13
    folder = root / cp.DETAILS_DIR / "p13a_base"
    folder.mkdir(parents=True)
    stamps = [datetime(2021, 3, 1, tzinfo=UTC) + timedelta(hours=h) for h in range(48)] + [datetime(2021, 4, 1, tzinfo=UTC) + timedelta(hours=h) for h in range(24)]
    held = {"g1": [1] * 48 + [0] * 24, "g2": [0] * 48 + [2] * 24, "g3": [3] * 72}  # 各组持仓的小时数（0 = 空仓）
    fill_months = {"g1": ["2021-03"], "g2": ["2021-04"], "g3": ["2021-03", "2021-04"]}
    scores = {"g1": [0.0005, -0.0005], "g2": [0.003, -0.003], "g3": [0.03, -0.03]}  # 两个合约、同一时点：去均值后就是它们本身
    for group in ("g1", "g2", "g3"):
        pl.DataFrame({"timestamp": stamps, "n_long": held[group], "n_short": 0}).write_csv(folder / f"ledger_base_{group}.csv")
        pl.DataFrame({"time": [f"{month}-01T00:00:00.000+0000" for month in fill_months[group]]}).write_csv(folder / f"fills_base_{group}.csv")
        pl.DataFrame({"timestamp": [stamps[0]] * 2, "fold": [0, 0], "y_hat": scores[group]}).write_parquet(folder / f"predictions_{group}.parquet")
    try:
        report = cp.build_p13_comparison(root)
    finally:
        for path in sorted(folder.iterdir()):
            path.unlink()
        folder.rmdir()
    flat = report["data"]["flat"]
    assert [code for code, facts in flat.items() if facts is None] == list(cp.P13_CANDIDATES)  # 其余三场没有本地明细：记 None
    base = flat["P13_BASE"]
    assert base["flat_hour_share"] == pytest.approx({"median": 1 / 3, "min": 0.0, "max": 2 / 3}) and base["entry_thresh"] == 0.002
    assert [base["seeds"][group]["no_fill_months"] for group in ("g1", "g2", "g3")] == [["2021-04"], ["2021-03"], []]
    assert base["no_fill_months_any"] == ["2021-03", "2021-04"] and base["no_fill_months_all"] == []  # 没有一个月是三组都空仓的
    assert base["below_entry_folds"] == ["折 0"] and base["early_stop_folds"] == ["折 0"]  # 伪造的汇总没有折窗登记：记折号
    markdown = report["markdown"]
    assert "| P13_BASE | 33.33% [0.00%, 66.67%] | 2021-03 ~ 2021-04 | - | 折 0 | 折 0 |" in markdown and tables_are_well_formed(markdown)
    assert cp._month_ranges(["2023-08", "2023-07", "2023-11", "2024-02"]) == "2023-07 ~ 2023-08、2023-11、2024-02" and cp._month_ranges([]) == "-"
    assert cp.load_flat_facts(root, cp.load_p13_run(cp.P13_BASE, "p13a_base", root), 0.002) is None  # 明细已清走：明说缺失，不报错


def p13_comparison_ready() -> bool:
    """阶段十三-A 四场的汇总与横向对比报告都已入库，本地还有 `T3_ASVOL` 的逐日净值、四场的基准档账本与开发面板的扩展面板（都不入库）。"""
    return all(
        (REPO_ROOT / path).exists()
        for path in (
            *(f"{cp.P13_OUT_DIR}/comparison.{suffix}" for suffix in ("md", "json")), f"{cp.DETAILS_DIR}/{cp.P13_RULE_RUN}/daily_nav.csv",
            *(f"{cp.AI_DIR}/{run_id}/summary.md" for _, run_id in cp.P13_RUNS), *(f"{cp.DETAILS_DIR}/{run_id}/ledger_base_g1.csv" for _, run_id in cp.P13_RUNS),
            str(cp.P13_AUX_DIR),
        )
    )


@pytest.mark.skipif(not p13_comparison_ready(), reason="阶段十三-A 的对比报告尚未生成，或本地没有它要读的明细")
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_committed_phase13_summaries_and_comparison_regenerate_byte_for_byte():
    for _code, run_id in cp.P13_RUNS:
        folder = REPO_ROOT / cp.AI_DIR / run_id
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        config = load_config(AI_DIR / f"{run_id}.yaml")
        committed = (folder / "summary.md").read_text(encoding="utf-8")
        assert summary["run_id"] == run_id and summary["smoke"] is False and summary["stage"] == ai.STAGE_P13
        assert summary["window"]["n_folds"] == 21 and summary["window"]["oos_start"].startswith("2021-03-01T00:00")  # 21 折开发验证窗
        assert datetime.fromisoformat(summary["window"]["panel_end"]) == datetime.fromisoformat(summary["window"]["oos_end"]) + timedelta(hours=0) < DEV_SEALED_FROM  # 面板与样本外都止于封存起点之前
        assert "历史研究对照窗" in "\n".join(committed.splitlines()[:8])  # 正式报告的抬头注明 P0-05（窗口碰到 2023-12 ~ 2026-11）
        assert tables_are_well_formed(committed)
        assert committed == rp.summary_markdown(summary)
        assert ai.snapshot(config, ai.load_params(config, run_id=run_id)) == T10.normalize_text((folder / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert (REPO_ROOT / cp.DETAILS_DIR / run_id / "config_snapshot.yaml").exists()  # 本地明细目录还在（预测与账本不入库）
    saved = json.loads((REPO_ROOT / cp.P13_OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    report = cp.build_p13_comparison(REPO_ROOT, gate_1=saved["gate_1"], gate_1_note=saved["gate_1_note"])  # Gate 1 的状态与备注以入库的为准
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    lines = report["markdown"].splitlines()
    assert tables_are_well_formed(report["markdown"])
    committed = (REPO_ROOT / cp.P13_OUT_DIR / "comparison.md").read_text(encoding="utf-8").splitlines()
    assert committed[:3] == lines[:3] and committed[2].startswith("- 窗口性质：")  # 标题、空行、窗口性质
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    regenerated = json.loads(json.dumps(rp.jsonable(report["data"]), ensure_ascii=False))
    assert {key: value for key, value in regenerated.items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}


@pytest.mark.slow
def test_the_p13_compare_script_touches_only_the_shared_base_and_indep_ai() -> None:
    assert script_roots("compare_phase13a.py") <= SHARED | {"src.indep_ai"} and "src.indep_ai" in script_roots("compare_phase13a.py")
