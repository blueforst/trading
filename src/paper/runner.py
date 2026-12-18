"""【Q1_GUARD 只读前瞻模拟盘 · 编排】命令行各步骤的端到端流程（docs/PHASE13B_PAPER_RUNNER_SPEC.md 第 4 节）。

入口脚本 ``scripts/run_paper_q1_guard.py``；运行参数在 ``configs/paper/paper_q1_guard.yaml``，策略与 AI 线常数全部来自它指向的联合配置
``configs/joint/p12b_quad_q1_guard.yaml``（本模块不改其中任何一项）。

一次运行（``--catchup-from`` 与 ``--once`` 是同一条流程，前者只是首次把整个前瞻窗口补齐）
------------------------------------------------------------------------------------------
1. **冻结模型**（``--freeze-models``，只做一次）：:func:`src.paper.model_freeze.train_and_freeze`；之后每次运行都先
   :func:`src.paper.model_freeze.load_frozen` 校验（训练数据右端早于封存起点、配置与模型哈希一致），不过即拒绝启动；
2. **预热**：``data_ext/`` 经只读适配器导出到 ``<home>/market_cache/warmup/``（只做一次，右端是前瞻起点前一小时）；
3. **前瞻同步**：确定当月候选标的，经 Binance 公共 REST 续传 K 线 / 资金费 / metrics（幂等，只补缺口）；
4. **基准回放**（账本 A）：在「预热 + 前沿」的合并行情上，用联合层既有引擎按 ``Q1_GUARD`` 的锁定配置从零起步回放
   ``[前瞻起点, 最新闭合小时]``，AI 腿用冻结模型推理；每个集成组各一条账本；
5. **Maker 影子账本**（账本 B）：把账本 A 的成交整理成统一订单流（逐段与引擎记录对账），按被动挂单优先重放；
6. **盘口**（``--live-bookticker``）：给持仓池 + 候选池采一次 ``bookTicker``（同一执行小时不重复写）；
7. **日志与看板**：整条账本从头重算，与 ``ledger.jsonl`` 的哈希链逐条比对后只追加新小时；写入库汇总。

离线冒烟（``--smoke-test``）
---------------------------
合成行情上走同一条流程：把合成面板写成预热分区与前瞻原始缓存、在合成日历上冻结一次模型，全程零外网请求，
产物写调用方给的工作区（不写 ``reports/``）。
"""
from __future__ import annotations

import copy
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ..config import (
    FORWARD_SEALED_FROM,
    REPO_ROOT,
    UTC,
    assert_sealed,
    load_config,
    resolve_path,
)
from ..data.panel_builder import read_panel
from ..indep_ai import dataset as ds
from ..indep_ai import models_tree as tr
from ..indep_ai import universe as un
from ..joint import data_ext_adapter as adapter
from ..joint import quad_pillar as qp
from ..joint import quad_pipeline as qd
from . import market_feed as feed
from . import model_freeze as freeze
from . import reporter as rp
from . import shadow_ledger as sl

CONFIG = "configs/paper/paper_q1_guard.yaml"
STRATEGY = "Q1_GUARD"
SNAPSHOTS = "bookticker_snapshots.jsonl"
RUN_KEYS: tuple[str, ...] = ("name", "base_config", "home", "reports_dir", "data_ext")
REST_KEYS: tuple[str, ...] = ("proxy", "timeout_sec", "retries", "max_workers", "data_rate_per_sec", "default_rate_per_sec")
CANDIDATE_KEYS: tuple[str, ...] = ("min_adv_usd", "top_n", "listing_slack_bars")
ALERT_KEYS: tuple[str, ...] = ("max_leverage", "min_margin_ratio", "max_gap_hours", "max_clock_skew_sec")
PAPER_KEYS: tuple[str, ...] = ("warmup_start", "forward_start", "initial_equity_usd", "rest", "candidates", "alerts")
SMOKE_MODEL = tr.LgbmParams(n_estimators=20, early_stopping_rounds=5)  # 冒烟冻结用的缩短版超参（只影响冒烟）
SMOKE_SEED = 11
SMOKE_FORWARD_DAYS = 300  # 冒烟日历：合成行情起点（2024-01-01）之后第 300 天作为「前瞻起点」
SMOKE_FIT_DAYS = 180  # 冒烟日历上冻结训练的拟合段起点：合成行情之后第 180 天（第一个月度币池在 2024-07-01）
VIEW_KEYS: tuple[str, ...] = tuple(name for name in rp.VIEW if name != "timestamp")
EXEC_KEYS: tuple[str, ...] = ("n_orders", "n_maker", "n_fallback", "chase_cost")  # 账本 B 该小时的成交统计（流量）
LEG_KEYS: tuple[str, ...] = ("cta_pnl", "carry_pnl", "oi_pnl", "ai_pnl", "total_pnl", "funding_net_total", "fees_total")


def _section(cfg: dict[str, Any], name: str, allowed: tuple[str, ...]) -> dict[str, Any]:
    node = cfg.get(name)
    if not isinstance(node, dict):
        raise ValueError(f"配置缺少 `{name}` 段")  # noqa: TRY004 - 配置错误统一抛 ValueError（缺段与多余键同一类，调用方按它识别配置问题）
    if extra := set(node) - set(allowed):
        raise ValueError(f"`{name}` 段有未约定的键: {sorted(extra)}")
    return node


@dataclass(frozen=True)
class PaperParams:
    """运行器的全部参数（策略常数不在这里，在 ``base_config`` 指向的联合配置里）。"""

    name: str
    base_config: Path
    home: Path
    reports_dir: Path
    data_ext: Path
    warmup_start: datetime
    forward_start: datetime
    initial_equity_usd: float
    proxy: str | None
    timeout: float
    retries: int
    workers: int
    data_rate: float
    default_rate: float
    candidate_min_adv_usd: float
    candidate_top_n: int
    listing_slack_bars: int
    alert_max_leverage: float
    alert_min_margin_ratio: float
    alert_max_gap_hours: float
    alert_max_clock_skew: float


def load_paper_params(path: str | Path = CONFIG) -> PaperParams:
    """解析运行器配置（未约定的键直接报错），并核对前瞻起点不早于实盘前瞻封存起点。"""
    cfg = load_config(path)
    run, paper = _section(cfg, "run", RUN_KEYS), _section(cfg, "paper", PAPER_KEYS)
    rest, candidates, alerts = _section(paper, "rest", REST_KEYS), _section(paper, "candidates", CANDIDATE_KEYS), _section(paper, "alerts", ALERT_KEYS)
    params = PaperParams(
        name=str(run["name"]), base_config=resolve_path(run["base_config"]), home=resolve_path(run["home"]), reports_dir=resolve_path(run["reports_dir"]),
        data_ext=resolve_path(run["data_ext"]), warmup_start=_utc(paper["warmup_start"]), forward_start=_utc(paper["forward_start"]),
        initial_equity_usd=float(paper["initial_equity_usd"]),
        proxy=rest.get("proxy") or None, timeout=float(rest["timeout_sec"]), retries=int(rest["retries"]), workers=int(rest["max_workers"]),
        data_rate=float(rest["data_rate_per_sec"]), default_rate=float(rest["default_rate_per_sec"]),
        candidate_min_adv_usd=float(candidates["min_adv_usd"]), candidate_top_n=int(candidates["top_n"]),
        listing_slack_bars=int(candidates["listing_slack_bars"]),
        alert_max_leverage=float(alerts["max_leverage"]), alert_min_margin_ratio=float(alerts["min_margin_ratio"]),
        alert_max_gap_hours=float(alerts["max_gap_hours"]), alert_max_clock_skew=float(alerts["max_clock_skew_sec"]),
    )
    if params.forward_start < FORWARD_SEALED_FROM:
        raise ValueError(f"paper.forward_start {params.forward_start.isoformat()} 早于实盘前瞻封存起点 {FORWARD_SEALED_FROM.isoformat()}")
    if params.warmup_start >= params.forward_start or params.initial_equity_usd <= 0:
        raise ValueError("需要 warmup_start 早于 forward_start，且 initial_equity_usd > 0")
    return params


def _utc(value: Any) -> datetime:
    """配置里的时间：不带时区的按 UTC 解释（仓库里的面板、账本与 Binance 接口一律 UTC，绝不能落成本机时区）。"""
    parsed = datetime.fromisoformat(str(value))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def paper_windows(params: qd.QuadParams, *, panel_start: datetime, forward_start: datetime, last_closed: datetime) -> qd.QuadParams:
    """把锁定配置的窗口换成模拟盘窗口：面板 ``[panel_start, last_closed]``、回放 ``[forward_start, last_closed]``、从零起步。"""
    def fix(part: Any) -> Any:
        return replace(part, panel_start=panel_start, panel_end=last_closed, oos_start=forward_start, oos_end=last_closed)

    tri = replace(params.tri, cta=fix(params.tri.cta), carry=fix(params.tri.carry), oi=None if params.tri.oi is None else fix(params.tri.oi))
    assert params.ai is not None
    folds = ds.FoldParams(
        fit_start=forward_start, oos_start=forward_start, oos_end=last_closed, test_months=1, n_folds=1,
        val_days=params.ai.folds.val_days, purge_hours=params.ai.folds.purge_hours,
    )
    return replace(params, tri=tri, ai=replace(params.ai, data_start=panel_start, data_end=last_closed, sealed_from=None, folds=folds))


# --------------------------------------------------------------------------------------
# 回放：账本 A（Taker 基准）与账本 B（分批 Maker 模拟）
# --------------------------------------------------------------------------------------
@dataclass
class UnitReplay:
    """一个集成组的两条账本：账本 A 的引擎结果与统一订单流、账本 B 的重放结果、两条账本的逐小时视图与两账本权益差的核对。"""

    unit: str
    result: Any  # quad_pillar.QuadResult
    orders: list[sl.Order]
    shadow: sl.Shadow
    taker: pl.DataFrame
    maker: pl.DataFrame
    identity: float  # |（账本 B − 账本 A 的期末权益）−（成交价差效应 + 手续费节约）|，初始净值单位


def replay_unit(
    paper: qd.QuadParams, inputs: dict[str, Any], ai_in: qd.AiInputs, markets: qd.Markets, unit: str, bars: sl.Bars, *, start: datetime,
    end: datetime, limit: sl.Limit | None = None,
) -> UnitReplay:
    """账本 A（基准档，与 ``replay_tiers`` 的基准档同一组调用，AI 腿用冻结模型推理）→ 统一订单流 → 账本 B。

    两条账本的关系在这里核对：账本 B 没有自己触发降杠杆时，权益差 = 成交价差效应 + 手续费节约 + 追价单的费基差
    （转 Taker 的单子按收盘价名义付 Taker 费，账本 A 的同一笔按开盘价名义计），误差不超过 ``IDENTITY_TOL``。
    """
    if paper.guard is None:
        raise ValueError(f"模拟盘只支持挂了全永续腿保证金警戒的 {STRATEGY}（carry.account.margin_guard_mode: all_perp_deleverage）")
    tri, cost = paper.tri, paper.tri.carry.cost
    fee, tag = cost.fee_perp_one_way, qd.tier_tag(cost.fee_perp_one_way)
    level = qd.quad_level(
        inputs, tri, cost.at(fee), ai_leg=qd.make_leg(ai_in.params, ai_in, unit, qd.ai_cost(tri, tag, fee)), cta_cost=fee, oi_cost=fee, tag=tag,
        guard=paper.guard,
    )
    result = level.result
    orders = sl.order_stream(result, markets)
    shadow = sl.simulate(
        orders, bars, start=start, end=end, fees=sl.fees_from(cost),
        guard=sl.Guard(paper.guard.trigger_leverage, paper.guard.target_leverage, tri.carry.account.margin_ratio_floor), limit=limit,
    )
    taker, maker = rp.baseline_view(result.ledger), rp.shadow_view(shadow.ledger)
    if taker.height != maker.height or not taker["timestamp"].equals(maker["timestamp"]):
        raise RuntimeError(f"{unit}：两条账本的逐小时时间戳不一致（{taker.height} vs {maker.height} 行）")
    gap = float(shadow.stats["equity_end"]) - float(taker["equity"][-1])
    identity = abs(gap - (shadow.stats["price_effect"] + shadow.stats["fee_saved"] + shadow.stats["fallback_fee_effect"]))
    if shadow.stats["n_own_deleverage"] == 0 and identity > sl.IDENTITY_TOL:
        raise RuntimeError(
            f"{unit}：账本 B − 账本 A 的权益差 {gap:.6e} 与「成交价差效应 + 手续费节约 + 追价单费基差」对不上（误差 {identity:.3e}）"
        )
    return UnitReplay(unit=unit, result=result, orders=orders, shadow=shadow, taker=taker, maker=maker, identity=identity)


def hour_records(replays: Sequence[UnitReplay]) -> list[dict[str, Any]]:
    """逐小时日志记录：两条账本的完整逐小时视图（按 :data:`VIEW_KEYS` 的顺序）+ 该小时各集成组的订单（账本 A）与成交（账本 B）。

    记录里只有数据——不含生成时间、代码版本或路径：同一份行情缓存与冻结模型必须重算出逐位相同的记录，哈希链才有意义。
    """
    if [name for name in rp.VIEW if name != "timestamp"] != list(VIEW_KEYS):
        raise AssertionError("VIEW_KEYS 必须是账本视图去掉 timestamp 之后的列序")
    for item in replays:
        if list(item.taker.columns) != list(rp.VIEW) or list(item.maker.columns) != list(rp.VIEW):
            raise RuntimeError(f"{item.unit}：账本视图的列序与 VIEW 不一致")
        if not item.taker["timestamp"].equals(replays[0].taker["timestamp"]):
            raise RuntimeError(f"集成组 {item.unit} 的逐小时时间戳与 {replays[0].unit} 不一致")
    tables = []
    for item in replays:
        orders: dict[datetime, list[list[Any]]] = defaultdict(list)
        fills: dict[datetime, list[list[Any]]] = defaultdict(list)
        for order in item.orders:
            orders[order.time].append([order.leg, order.market, order.symbol, order.side, order.qty, order.price, order.kind, order.emergency])
        for row in item.shadow.fills.iter_rows(named=True):
            fills[row["time"]].append([row["leg"], row["market"], row["symbol"], int(row["side"]), row["qty"], row["price"], row["how"]])
        # 逐行迭代（不依赖行索引的返回类型）：视图行 = (timestamp, *VIEW_KEYS)，账本 B 的成交统计行按 EXEC_KEYS 取
        tables.append(
            (item, orders, fills, item.taker.iter_rows(), item.maker.iter_rows(), item.shadow.ledger.select(EXEC_KEYS).iter_rows())
        )
    records: list[dict[str, Any]] = []
    while True:
        hours = []
        for item, scheduled, executed, taker_rows, maker_rows, exec_rows in tables:
            taker, maker, stats = next(taker_rows, None), next(maker_rows, None), next(exec_rows, None)
            if taker is None or maker is None or stats is None:
                return records
            hours.append((item, scheduled, executed, taker, maker, stats))
        stamp = hours[0][3][0]
        accounts: dict[str, Any] = {}
        orders, fills = {}, {}
        for item, scheduled, executed, taker, maker, stats in hours:
            accounts[item.unit] = {
                "taker": [rp.clean(value) for value in taker[1:]], "maker": [rp.clean(value) for value in maker[1:]],
                "maker_exec": [rp.clean(value) for value in stats],
            }
            if scheduled.get(stamp):
                orders[item.unit] = scheduled[stamp]
            if executed.get(stamp):
                fills[item.unit] = executed[stamp]
        records.append({"utc_ts": stamp.isoformat(), "accounts": accounts, "orders": orders, "fills": fills})


def _median_value(values: Sequence[Any]) -> float | None:
    picked = [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)]
    return statistics.median(picked) if picked else None


def _median_block(blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """跨集成组中位数：数值键在有限值上取中位数（一个有限值都没有的键取第一组；整数键保持整数），四腿归因逐腿同样处理，其余键取第一组。"""
    out: dict[str, Any] = {}
    for key, value in blocks[0].items():
        if key == "legs":
            out[key] = {name: _median_value([block["legs"][name] for block in blocks]) for name in value}
            continue
        picked = _median_value([block[key] for block in blocks])
        if picked is None:
            out[key] = value
        elif isinstance(value, int) and not isinstance(value, bool) and picked.is_integer():
            out[key] = int(picked)
        else:
            out[key] = picked
    return out


def account_summaries(replays: Sequence[UnitReplay], *, scale: float, periods_per_year: int) -> dict[str, Any]:
    """各集成组两条账本的全窗摘要（USDT 口径）+ 账本 B 的成交统计与相对账本 A 的净效应。"""
    accounts: dict[str, Any] = {}
    for item in replays:
        engine = qp.quad_attribution(item.result.ledger, initial_equity=1.0)
        shadow = rp.shadow_attribution(item.shadow)
        taker = rp.account_block(
            item.taker, scale=scale, initial_equity=1.0, periods_per_year=periods_per_year, attribution={key: engine[key] for key in LEG_KEYS}
        )
        maker = rp.account_block(
            item.maker, scale=scale, initial_equity=1.0, periods_per_year=periods_per_year,
            attribution={**shadow, "funding_net_total": item.shadow.stats["funding"]},
        )
        stats, regular = item.shadow.stats, item.shadow.stats["n_orders"] - item.shadow.stats["n_emergency"]
        accounts[item.unit] = {
            "taker": taker, "maker": maker,
            "execution": {
                "n_orders": int(stats["n_orders"]), "n_emergency": int(stats["n_emergency"]), "n_maker": int(stats["n_maker"]),
                "n_fallback": int(stats["n_fallback"]), "n_own_deleverage": int(stats["n_own_deleverage"]),
                "maker_fill_rate": stats["n_maker"] / regular if regular else None,
                "chase_cost": stats["chase_cost"], "fee_saved": stats["fee_saved"], "price_effect": stats["price_effect"],
                "fallback_fee_effect": stats["fallback_fee_effect"], "identity_error_b_minus_a": item.identity,
            },
            "net_effect_usdt": maker["equity_end"] - taker["equity_end"],
        }
    return accounts


def positions_of(
    replays: Sequence[UnitReplay], *, perp: pl.DataFrame | None = None, last_closed: datetime | None = None
) -> list[dict[str, Any]]:
    """各集成组账本 A 期末仍持有的虚拟仓位（初始净值单位），带集成组标记。

    给出 ``perp``（回放用的永续行情面板）与 ``last_closed`` 时，未平仓 AI 持仓的 ``last_price`` 是窗口期末的最新有效收盘价
    （:func:`src.paper.reporter.latest_closes`；只改看板的显示，不改任何账本数字）；不给时回退到各合约最后一笔成交价。"""
    closes = None
    if perp is not None and last_closed is not None:
        symbols = [
            symbol for item in replays if item.result is not None and item.result.ai_result is not None
            for symbol in item.result.ai_result.fills["symbol"].unique()
        ]
        closes = rp.latest_closes(perp, symbols, last_closed)
    return sorted(
        ({**row, "unit": item.unit} for item in replays for row in rp.open_positions(item.result, closes=closes)),
        key=lambda row: (row["unit"], row["leg"], row["symbol"]),
    )


def snapshot_symbols(candidates: feed.Candidates, positions: Sequence[dict[str, Any]]) -> dict[str, set[str]]:
    """盘口采样的标的：当月候选池 + 当前持仓池（Carry 的一对配对各取一边）。"""
    wanted = {"perp": set(candidates.perp), "spot": set(candidates.spot)}
    for row in positions:
        if row["market"] == "perp":
            wanted["perp"].add(row["symbol"])
        elif row["market"] == "perp+spot":
            perp, spot = row["symbol"].split(" / ")
            wanted["perp"].add(perp)
            wanted["spot"].add(spot)
    return wanted


def clock_skew(books: dict[str, dict[str, dict[str, Any]]], now: datetime) -> float | None:
    """本机时钟减交易所时钟（秒），取永续盘口里交易所时间戳的中位数；接口没给时间戳时返回 ``None``。"""
    stamps = [datetime.fromisoformat(row["exchange_ts_utc"]).timestamp() for row in books.get("perp", {}).values() if row.get("exchange_ts_utc")]
    return now.timestamp() - statistics.median(stamps) if stamps else None


def _shown(path: Path) -> str:
    """汇总里登记的路径：仓库内的相对路径，仓库外的原样。"""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _quote(hit: dict[str, Any] | None, side: int) -> tuple[float, str] | None:
    """实时模式下常规单的挂单价：执行小时内最早的盘口里，买单取买一、卖单取卖一；没有快照返回 ``None``（回落到开盘价）。"""
    return None if hit is None else (float(hit["bidPrice"] if side > 0 else hit["askPrice"]), "book")


def replay_and_report(
    params: PaperParams, cfg: dict[str, Any], home: Path, frozen: freeze.Frozen, window: feed.Window, *, panel_start: datetime,
    warmup_start: datetime, now: datetime, sync: dict[str, Any] | None, candidates: feed.Candidates | None, stalled: Sequence[dict[str, Any]],
    smoke: bool, reports_dir: Path | None, after_replay: Callable[[Sequence[UnitReplay]], dict[str, Any] | None] | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """合并行情 → 两条账本 → 哈希链日志 → 汇总与看板（正式前瞻与离线冒烟共用的一条路径）。

    ``after_replay`` 在两条账本算完之后调用（盘口采样要用到期末持仓），返回的小节写进汇总的 ``data.book_ticker``；它只影响之后执行小时的
    挂单价，不改本次回放的任何数字。
    """
    started = time.perf_counter()
    markets, forward = feed.load_markets(home, warmup_start=warmup_start, window=window)
    log(
        f"[replay] 行情就绪：永续 {markets.perp.height:,} 行 / {markets.perp['symbol'].n_unique()} 个合约，现货 {markets.spot.height:,} 行 / "
        f"{markets.spot['spot_symbol'].n_unique()} 个现货对，metrics {markets.metrics.height:,} 行，{panel_start:%Y-%m-%d %H:%M} ~ "
        f"{markets.perp['timestamp'].max():%Y-%m-%d %H:%M} UTC"
    )
    paper = paper_windows(qd.load_quad_params(cfg), panel_start=panel_start, forward_start=window.forward_start, last_closed=window.last_closed)
    inputs = qd.rule_inputs(markets, paper.tri)
    ai_in = freeze.paper_ai_inputs(frozen, markets.perp, panel_start=panel_start, first=window.forward_start, last=window.last_closed)
    snapshots = feed.load_snapshots(home / SNAPSHOTS)
    limit = (lambda order: _quote(feed.limit_lookup(snapshots, order.market, order.symbol, order.time), order.side)) if snapshots else None
    bars = sl.Bars(markets.perp, markets.spot)
    replays = [
        replay_unit(paper, inputs, ai_in, markets, unit, bars, start=window.forward_start, end=window.last_closed, limit=limit)
        for unit in paper.units
    ]
    for item in replays:
        log(
            f"[replay] {item.unit}：账本 A 期末权益 {float(item.taker['equity'][-1]) * params.initial_equity_usd:,.2f} USDT，"
            f"账本 B {item.shadow.stats['equity_end'] * params.initial_equity_usd:,.2f} USDT（订单 {item.shadow.stats['n_orders']:.0f} 笔，"
            f"Maker 成交 {item.shadow.stats['n_maker']:.0f} 笔，转 Taker {item.shadow.stats['n_fallback']:.0f} 笔，"
            f"两账本权益差核对误差 {item.identity:.1e}）"
        )
    # ---- 训练 / 推理特征一致性：训练面板（封存之前）再读一遍，与模拟盘的合并面板各算一遍 28 维特征 ----
    book = after_replay(replays) if after_replay is not None else None
    train_perp = read_panel(
        frozen.settings.panel_dir, start=frozen.settings.data_start, end=frozen.settings.data_end, columns=list(un.DENSE_COLUMNS)
    )
    assert_sealed(train_perp, frozen.sealed_from, "冻结训练面板复核")
    skew = freeze.feature_skew_check(frozen, train_perp, markets.perp)
    # ---- 哈希链日志：整条账本重算后与已有记录逐条比对，只追加新小时 ----
    ledger_log = rp.update_ledger(home / rp.LEDGER_NAME, hour_records(replays))
    accounts = account_summaries(replays, scale=params.initial_equity_usd, periods_per_year=paper.tri.carry.periods_per_year)
    positions = positions_of(replays, perp=markets.perp, last_closed=window.last_closed)
    gaps = forward.gaps
    extra = [
        f"{row['market']} {row['symbol']} 的行情停在 {row['ready']}（落后 {row['lag_hours']:g} 小时），缺线由各腿既有的 stale 保护处理"
        for row in stalled
    ]
    skew_sec = (book or {}).get("clock_skew_sec")
    if book and book.get("error"):
        extra.append(f"bookTicker 采样失败（{book['error'][:120]}）：挂单价回落到该小时开盘价")
    if skew_sec is not None and abs(skew_sec) > params.alert_max_clock_skew:
        extra.append(f"本机时钟与交易所时钟相差 {skew_sec:+.0f} 秒")
    extra.extend(rp.skew_alerts(skew))  # 一致性体检落空或对不上都不能当作「通过」
    alerts = rp.collect_alerts(
        accounts=accounts, gaps=gaps, max_gap_hours=params.alert_max_gap_hours, max_leverage=params.alert_max_leverage,
        min_margin_ratio=params.alert_min_margin_ratio, last_closed=window.last_closed, now=now, extra=extra,
        clock_lag=sync is not None or smoke,  # 只读重放（没有同步）的窗口右端故意停在最后一个已入账小时：不报「数据滞后」
    )
    summary: dict[str, Any] = {
        "generated_at": now.isoformat(timespec="seconds"), "git_commit": freeze.git_commit(), "smoke": smoke,
        "strategy": {
            "name": STRATEGY, "config": _shown(params.base_config), "config_sha256": freeze.sha256_file(params.base_config),
            "frozen_at": frozen.manifest["created_at"], "train_end_utc": frozen.train_end_utc.isoformat(),
            "label_horizon_end_utc": frozen.manifest["label_horizon_end_utc"], "sealed_from": frozen.sealed_from.isoformat(),
            "manifest_sha256": freeze.sha256_file(home / "frozen_models" / freeze.MANIFEST),
            "ensemble_groups": [list(group) for group in frozen.groups], "ledger": _shown(home / rp.LEDGER_NAME),
        },
        "window": {
            "forward_start": window.forward_start.isoformat(), "last_closed": window.last_closed.isoformat(), "n_hours": int(replays[0].taker.height),
            "warmup": [warmup_start.isoformat(), (window.forward_start - feed.HOUR).isoformat()], "scale": params.initial_equity_usd,
            "sealed_from": window.sealed_from.isoformat(),
            "frozen_until": window.frozen_until.isoformat() if window.frozen_until is not None else None,
            "periods_per_year": int(paper.tri.carry.periods_per_year),
        },
        "units": list(paper.units),
        "data": {
            "sync": sync,
            "candidates": None if candidates is None else {
                "month_start": candidates.month_start.isoformat(), "n_perp": len(candidates.perp), "n_spot": len(candidates.spot),
                "stalled": [dict(row) for row in stalled],
            },
            "gaps": {
                "n_symbols_with_gap": int(gaps.filter(pl.col("max_gap_hours") > params.alert_max_gap_hours).height),
                "max_gap_hours": params.alert_max_gap_hours, "max_gap_overall": float(gaps["max_gap_hours"].max()) if gaps.height else 0.0,
                "worst": [
                    {key: row[key] for key in ("symbol", "n_hours_missing", "max_gap_hours")}
                    for row in gaps.filter(pl.col("max_gap_hours") > params.alert_max_gap_hours).head(5).to_dicts()
                ],
            },
            "feature_skew_check": skew, "book_ticker": book, "n_rows": {
                "perp": int(markets.perp.height), "perp_forward": int(forward.perp.height), "spot_forward": int(forward.spot.height),
                "metrics_forward": int(forward.metrics.height),
            },
            "elapsed_replay_sec": time.perf_counter() - started,
        },
        "accounts": accounts,
        "median": {
            "taker": _median_block([account["taker"] for account in accounts.values()]),
            "maker": _median_block([account["maker"] for account in accounts.values()]),
        },
        "positions": positions, "alerts": alerts, "ledger_log": ledger_log,
    }
    markdown = rp.status_markdown(summary)
    if reports_dir is not None:
        saved = rp.save_reports(reports_dir, summary, markdown)
        log(f"[paper] 汇总已写入 {saved[0]} 与 {saved[1]}")
    return summary


# --------------------------------------------------------------------------------------
# 正式前瞻运行
# --------------------------------------------------------------------------------------
def _rest(params: PaperParams, proxy: str | None) -> feed.RestClient:
    return feed.RestClient(
        proxy=proxy or params.proxy, timeout=params.timeout, retries=params.retries, workers=params.workers, data_rate=params.data_rate,
        default_rate=params.default_rate,
    )


def _active_of(previous: feed.Candidates | None, candidates: feed.Candidates) -> feed.Candidates:
    """某个月实际要同步 / 判定就绪的标的集合：第一个月就是它自己的候选池，之后每个月并上个月的候选池。"""
    if previous is None:
        return candidates
    return feed.Candidates(
        perp=tuple(sorted(set(previous.perp) | set(candidates.perp))), spot=tuple(sorted(set(previous.spot) | set(candidates.spot))),
        month_start=candidates.month_start,
    )


def _month_candidates(params: PaperParams, window: feed.Window) -> list[tuple[feed.Candidates, feed.Candidates]]:
    """窗口里每个月初的 ``(候选池, 并上上个月之后的标的集合)``（只读本地缓存，不发任何请求）。"""
    months = feed.monthly_candidates(
        params.home, warmup_start=params.warmup_start, window=window, min_adv_usd=params.candidate_min_adv_usd, top_n=params.candidate_top_n,
        listing_slack_bars=params.listing_slack_bars,
    )
    out, previous = [], None
    for candidates in months:
        out.append((candidates, _active_of(previous, candidates)))
        previous = candidates
    return out


def sync_months(
    params: PaperParams, client: feed.RestClient, window: feed.Window, *, log: Any = print
) -> tuple[dict[str, Any], feed.Candidates, feed.Readiness]:
    """逐月前瞻同步，返回同步摘要、最近两个月的候选并集与就绪判定。

    每个月的候选标的在「预热 + 已同步的前几个月」上定；同步范围再并上个月的候选池——月初换池时，旧成员的平仓那一根 K 线也要有
    （下个月初的币池截面要求上市满 180 天，上个月的候选池要求上市满 120 天，已经把它全部盖住）。
    """
    parts, active = [], None
    for _, active in _month_candidates(params, window):
        parts.append(feed.sync_forward(client, params.home / "market_cache", active, window, log=log))
    assert active is not None
    rows: dict[str, int] = {}
    for part in parts:
        for key, value in part["n_rows"].items():
            rows[key] = rows.get(key, 0) + int(value)
    sync = {
        "n_perp": len(active.perp), "n_spot": len(active.spot), "n_requests": client.n_requests,
        "elapsed_sec": math.fsum(part["elapsed_sec"] for part in parts), "n_rows": rows,
        "unavailable": [row for part in parts for row in part["unavailable"]],
        "months": [{"month_start": part["month_start"], "n_rows": part["n_rows"], "n_unavailable": len(part["unavailable"])} for part in parts],
    }
    return sync, active, feed.sync_readiness(params.home / "market_cache", active, window)


def replay_booked_window(
    params: PaperParams, *, now: datetime, frozen_until: datetime
) -> tuple[feed.Window, feed.Candidates, feed.Readiness]:
    """只读重放（``--replay-booked``）的窗口：右端就是哈希链日志里最后一个已入账的小时；候选标的与就绪判定都只读本地缓存，零外网请求。

    就绪判定时钟取已入账的右端（而不是当前时钟），所以判定结果与当初入账那一次相同；缓存对不上、重放不到已入账的右端时直接报错
    （重算出的账本会比日志短，:func:`src.paper.reporter.update_ledger` 同样会拒绝）。
    """
    window = feed.Window(params.forward_start, frozen_until, now, frozen_until=frozen_until)
    _, active = _month_candidates(params, window)[-1]
    ready = feed.sync_readiness(params.home / "market_cache", active, window)
    window = replace(window, last_closed=ready.last_closed)
    if window.last_closed != frozen_until:
        raise RuntimeError(
            f"本地行情缓存只能重放到 {window.last_closed.isoformat()}，够不到已入账的最后一个小时 {frozen_until.isoformat()}：缓存变了，拒绝重放"
        )
    return window, active, ready


def run_paper(
    params: PaperParams, *, now: datetime | None = None, catchup_from: datetime | None = None, freeze_models: bool = False, live: bool = False,
    replay_booked: bool = False, proxy: str | None = None, log: Any = print,
) -> dict[str, Any]:
    """正式前瞻运行（``--catchup-from`` 与 ``--once`` 是同一条流程，前者只是第一次把整个前瞻窗口补齐）。

    顺序：冻结（``freeze_models``，只做一次）→ 冻结模型校验 → 预热 → 前瞻同步（已入账的小时之后才续传）→ 就绪判定 → 两条账本 →
    （``live``）盘口采样 → 哈希链日志 → 汇总与看板。任何一步不符都抛错终止，不带着问题往下走。

    ``replay_booked``（``--replay-booked``）是只读重放：不同步、零外网请求，用本地已入账的行情缓存把账本重放到日志里最后一个已入账小时，
    重新生成汇总与看板（只用于看板显示口径的修正；哈希链日志逐条比对、不追加任何小时）。
    """
    if replay_booked and (freeze_models or catchup_from is not None or live):
        raise ValueError("--replay-booked 只读重放已入账的小时：不能与 --freeze-models / --catchup-from / --live-bookticker 同用")
    started = time.perf_counter()
    now = (now or datetime.now(UTC)).astimezone(UTC)
    if catchup_from is not None:
        catchup_from = feed.from_ms(feed.to_ms(catchup_from.astimezone(UTC) if catchup_from.tzinfo else catchup_from.replace(tzinfo=UTC)))
        if catchup_from != params.forward_start:
            raise ValueError(
                f"--catchup-from 只接受前瞻起点 {params.forward_start.isoformat()}（收到 {catchup_from.isoformat()}）：模拟盘从零起步，不能从半路开始记账"
            )
    cfg = load_config(params.base_config)
    model_dir = params.home / "frozen_models"
    if freeze_models:
        freeze.train_and_freeze(freeze.freeze_plan(cfg), model_dir, log=log)
    frozen = freeze.load_frozen(model_dir, cfg)
    ledger_path = params.home / rp.LEDGER_NAME
    kept = rp.verify_chain(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else []
    frozen_until = datetime.fromisoformat(kept[-1]["utc_ts"]) if kept else None
    if frozen_until is not None and frozen_until < params.forward_start:
        raise RuntimeError(f"日志里已入账的最后一个小时 {frozen_until.isoformat()} 早于前瞻起点，日志与配置不一致，拒绝继续")
    feed.ensure_warmup(params.home, params.data_ext, start=params.warmup_start, end=params.forward_start - feed.HOUR, log=log)
    sync = None
    if replay_booked:
        if frozen_until is None:
            raise RuntimeError("哈希链日志里还没有任何已入账的小时，没有可重放的窗口：请先 --catchup-from 补齐前瞻窗口")
        window, candidates, ready = replay_booked_window(params, now=now, frozen_until=frozen_until)
        log(
            f"[feed] 只读重放：不同步、零外网请求，回放到最后一个已入账小时 {window.last_closed:%Y-%m-%d %H:%M} UTC"
            f"（就绪判定落后 {ready.lag_hours:g} 小时；停更的序列 {len(ready.stalled)} 条）"
        )
    else:
        client = _rest(params, proxy)
        window = feed.Window(params.forward_start, feed.closed_hour_end(now), now, frozen_until=frozen_until)
        sync, candidates, ready = sync_months(params, client, window, log=log)
        window = replace(window, last_closed=ready.last_closed)
        log(
            f"[feed] 就绪判定：本次回放到 {window.last_closed:%Y-%m-%d %H:%M} UTC（时钟上最新闭合小时 {ready.clock_end:%m-%d %H:%M}，"
            f"落后 {ready.lag_hours:g} 小时；停更的序列 {len(ready.stalled)} 条）"
        )

    def after_replay(replays: Sequence[UnitReplay]) -> dict[str, Any] | None:
        """``--live-bookticker``：回放之后（持仓已知）给「当月候选池 + 当前持仓池」采一次盘口，供之后执行小时的挂单价使用。"""
        if not live:
            return None
        snapshots_path = params.home / SNAPSHOTS
        try:  # 盘口采样是可选步骤：失败不推翻已经重算并追加好的账本，如实登记告警，挂单价回落到该小时开盘价
            books = feed.book_ticker(client)
        except RuntimeError as error:
            log(f"[book] bookTicker 采样失败：{error}")
            return {"error": str(error)[:300], "n_snapshots": len(feed.load_snapshots(snapshots_path)), "n_written": 0, "clock_skew_sec": None}
        written = feed.append_snapshots(snapshots_path, now, books, snapshot_symbols(candidates, positions_of(replays)))
        snapshots = feed.load_snapshots(snapshots_path)
        log(f"[book] bookTicker 快照本次写入 {written} 条，累计 {len(snapshots)} 条")
        return {
            **rp.book_ticker_stats(snapshots), "n_snapshots": len(snapshots), "n_written": written, "clock_skew_sec": clock_skew(books, now),
        }

    summary = replay_and_report(
        params, cfg, params.home, frozen, window, panel_start=params.warmup_start, warmup_start=params.warmup_start, now=now, sync=sync,
        candidates=candidates, stalled=ready.stalled, smoke=False, reports_dir=params.reports_dir, after_replay=after_replay, log=log,
    )
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary


# --------------------------------------------------------------------------------------
# 离线冒烟
# --------------------------------------------------------------------------------------
def smoke_config(cfg: dict[str, Any], *, panel_dir: Path, panel_start: datetime, fit_start: datetime) -> dict[str, Any]:
    """冒烟用的 AI 线配置：只改三处——训练面板换成合成预热分区、面板起点与拟合段起点换成合成日历；其余键逐字不变。"""
    out = copy.deepcopy(cfg)
    out["ai"]["data"]["panel_dir"] = str(panel_dir)
    out["ai"]["data"]["start"] = panel_start.isoformat()
    out["ai"]["folds"]["fit_start"] = fit_start.isoformat()
    return out


def run_smoke(
    params: PaperParams, workspace: Path, *, now: datetime | None = None, write_reports: bool = True, resume: bool = False, log: Any = print
) -> dict[str, Any]:
    """离线冒烟（``--smoke-test``）：合成行情上走同一条流程，全程零外网请求。

    合成面板在前瞻起点之前的部分写成预热分区（与适配器导出同一个布局），之后的部分拆回前瞻原始缓存；AI 腿在合成日历上冻结一次
    （缩短版超参）；然后回放、记账、出看板。产物写 ``workspace``（不写仓库的 ``reports/``）。
    ``resume=True`` 时工作区必须已经冒烟过一次：不重建缓存、不再冻结，只把回放再跑一遍（幂等性测试用：日志一条都不应新增）。
    """
    workspace = Path(workspace).resolve()
    for guarded in (REPO_ROOT / "reports", REPO_ROOT / "data", REPO_ROOT / "data_ext"):
        if workspace == guarded.resolve() or guarded.resolve() in workspace.parents:
            raise ValueError(f"冒烟测试的产物不能写进 {guarded.as_posix()}：请给一个仓库外或 outputs/ 下的临时工作区")
    started = time.perf_counter()
    cfg = load_config(params.base_config)
    home = workspace / "home"
    markets = qd.synthetic_markets(SMOKE_SEED)
    panel_start = markets.perp["timestamp"].min()
    forward_start = panel_start + timedelta(days=SMOKE_FORWARD_DAYS)
    last_closed = markets.perp["timestamp"].max()
    now = now or (last_closed + feed.HOUR + timedelta(minutes=5))
    window = feed.Window(forward_start, last_closed, now, sealed_from=forward_start)
    warm = home / "market_cache" / "warmup"
    smoke_cfg = smoke_config(cfg, panel_dir=warm / "panel", panel_start=panel_start, fit_start=panel_start + timedelta(days=SMOKE_FIT_DAYS))
    if not resume:
        before = pl.col("timestamp") <= forward_start - feed.HOUR
        partitions = {
            "panel": adapter.write_monthly(markets.perp.filter(before), warm / "panel", file_name="data.parquet"),
            "spot_panel": adapter.write_monthly(markets.spot.filter(before), warm / "spot_panel", file_name="data.parquet", hive=False),
            "metrics_panel": adapter.write_monthly(markets.metrics.filter(before), warm / "metrics_panel", file_name="part.parquet"),
        }
        adapter.save_audit(
            {"smoke": True, "window": {"start": panel_start.isoformat(), "end": (forward_start - feed.HOUR).isoformat()}, "partitions": partitions},
            warm / "adapter_audit.json",
        )
        cached = feed.cache_from_frames(home / "market_cache", markets.perp, markets.spot, markets.metrics, window)
        log(
            f"[smoke] 合成行情：预热 {panel_start:%Y-%m-%d} ~ {forward_start - feed.HOUR:%Y-%m-%d %H:%M}，前瞻 {forward_start:%Y-%m-%d} ~ "
            f"{last_closed:%Y-%m-%d %H:%M} UTC；前瞻原始缓存 {cached}"
        )
        freeze.train_and_freeze(freeze.freeze_plan(smoke_cfg, sealed_from=forward_start), home / "frozen_models", log=log, smoke_model=SMOKE_MODEL)
    frozen = freeze.load_frozen(home / "frozen_models", smoke_cfg, sealed_from=forward_start, smoke=True)
    summary = replay_and_report(  # 回放用的仍是原样的联合配置（规则三腿与 AI 腿读同一份内存面板）；合成日历只进了冻结那一步
        params, cfg, home, frozen, window, panel_start=panel_start, warmup_start=panel_start, now=now, sync=None, candidates=None, stalled=(),
        smoke=True, reports_dir=workspace / "reports" if write_reports else None, log=log,
    )
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary


__all__ = [
    "CONFIG",
    "LEG_KEYS",
    "SMOKE_FIT_DAYS",
    "SMOKE_FORWARD_DAYS",
    "SMOKE_MODEL",
    "SNAPSHOTS",
    "STRATEGY",
    "VIEW_KEYS",
    "PaperParams",
    "UnitReplay",
    "account_summaries",
    "clock_skew",
    "hour_records",
    "load_paper_params",
    "paper_windows",
    "positions_of",
    "replay_and_report",
    "replay_unit",
    "run_paper",
    "run_smoke",
    "smoke_config",
    "snapshot_symbols",
    "sync_months",
]
