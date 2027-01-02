"""【模拟盘 v2 · reporter_v2】Schema v2 逐小时哈希链 ``ledger_v2.jsonl`` 与 ``status_v2.{json,md}`` 同源渲染（docs/PHASE34_REGISTER.md 口径 K34-6）。

* 每行记录都带 ``schema_version: 2``、``manifest_sha256``（冻结清单）、``config_snapshot_sha256``（配置快照）、``legs_enabled``、``prev_hash``、``hash``；
  ``hash = SHA-256(规范化记录 + prev_hash)``，创世 ``prev_hash`` 为 64 个 0。:func:`verify_chain_v2` 逐行重算，任何一行对不上即 ``RuntimeError``
  （账本被改写或损坏）；另核对每行的 schema / 清单哈希 / 快照哈希 / 腿集合与期望一致。
* :func:`update_ledger_v2` 只追加：已有的小时逐条比对哈希（必须一致），重算出的账本比已有日志短即拒绝覆盖。
* :func:`build_status_v2` / :func:`status_markdown_v2` 是同源纯函数：按实际 ``legs_enabled`` 动态渲染 3 支柱或 4 支柱表格、离散拒单与 Maker 成交率统计。
零网络、零 ``src/paper`` 依赖。
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.paper_v2 import config_v2 as cf

SCHEMA_VERSION = cf.SCHEMA_VERSION
GENESIS = "0" * 64
LEDGER_NAME = "ledger_v2.jsonl"
STATUS_JSON, STATUS_MD = "status_v2.json", "status_v2.md"
A_LABEL, B_LABEL = "A_taker_0.08_discrete", "B_vip0_0.02_touch_discrete"
ACCOUNTS: tuple[tuple[str, str], ...] = ((A_LABEL, "a"), (B_LABEL, "b"))


def _default(value: Any) -> Any:
    if isinstance(value, (datetime, np.datetime64)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def clean(value: Any) -> Any:
    """落盘 / 入链之前的规范化：非有限浮点记 ``None``，numpy 标量转 Python 标量，嵌套逐层处理。"""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, np.datetime64)):
        return str(value)
    return value


def dump(record: Mapping[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_default)


def record_hash(record: Mapping[str, Any], prev_hash: str) -> str:
    return hashlib.sha256((dump(record) + prev_hash).encode("utf-8")).hexdigest()


def _chain_problems(record: Mapping[str, Any], number: int, *, expect: Mapping[str, Any] | None) -> list[str]:
    problems: list[str] = []
    if record.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"第 {number} 行 schema_version {record.get('schema_version')!r} ≠ {SCHEMA_VERSION}")
    if expect is not None:
        for key in ("manifest_sha256", "config_snapshot_sha256"):
            if record.get(key) != expect.get(key):
                problems.append(f"第 {number} 行 {key} 与当前冻结 / 快照不符")
        if list(record.get("legs_enabled") or ()) != list(expect.get("legs_enabled") or ()):
            problems.append(f"第 {number} 行 legs_enabled 与当前配置不符")
    return problems


def verify_chain_v2(text: str, *, expect: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """逐行校验已有日志的哈希链（可选：核对每行绑定的清单哈希 / 快照哈希 / 腿集合）；任何一处对不上即 ``RuntimeError``。"""
    records: list[dict[str, Any]] = []
    prev = GENESIS
    number = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        number += 1
        try:
            record = json.loads(line)
            stored, prev_stored = record.pop("hash"), record.pop("prev_hash")
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"账本第 {number} 行无法解析（{error}）") from error
        problems = _chain_problems(record, number, expect=expect)
        if prev_stored != prev or record_hash(record, prev) != stored:
            problems.append(f"账本第 {number} 行与哈希链对不上：日志被改写或损坏，拒绝继续")
        if problems:
            raise RuntimeError("；".join(problems))
        record.update(prev_hash=prev_stored, hash=stored)
        records.append(record)
        prev = stored
    return records


def update_ledger_v2(path: Path, records: Sequence[Mapping[str, Any]], *, expect: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """把重算出的整条账本并入 ``ledger_v2.jsonl``：已有的小时逐条比对哈希（必须一致），只追加新小时；重算比已有短即拒绝覆盖。
    ``expect`` 给出每行都必须绑定的 ``manifest_sha256`` / ``config_snapshot_sha256`` / ``legs_enabled``。"""
    kept = verify_chain_v2(path.read_text(encoding="utf-8"), expect=expect) if path.exists() else []
    if len(records) < len(kept):
        raise RuntimeError(f"重算出的账本（{len(records)} 条）比已有日志（{len(kept)} 条）短：行情缓存或冻结模型变了，拒绝覆盖")
    prev, fresh = GENESIS, []
    for index, record in enumerate(records):
        body = {"schema_version": SCHEMA_VERSION, **clean(dict(record))}
        if expect is not None:
            for key in ("manifest_sha256", "config_snapshot_sha256", "legs_enabled"):
                body[key] = list(expect[key]) if key == "legs_enabled" else expect[key]
        digest = record_hash(body, prev)
        if index < len(kept):
            if digest != kept[index]["hash"]:
                raise RuntimeError(f"第 {index + 1} 条记录（{body.get('utc_ts')}）与已有日志不一致：账本被改写过，或重算不再逐位可复现，拒绝追加")
        else:
            fresh.append({**body, "prev_hash": prev, "hash": digest})
        prev = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(dump(row) + "\n" for row in fresh)
    return {"n_existing": len(kept), "n_appended": len(fresh), "n_records": len(kept) + len(fresh), "last_hash": prev}


def _max_drawdown(equity: Sequence[float]) -> float:
    peak, worst = -math.inf, 0.0
    for value in equity:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1.0) if peak > 0 else worst
    return worst


def _sharpe(returns: Sequence[float]) -> float | None:
    values = np.asarray(returns, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    sd = float(values.std(ddof=1))
    return float(values.mean() / sd * math.sqrt(365.0)) if sd > 0 else None


def _empty_leg() -> dict[str, Any]:
    return {"pnl": 0.0, "fees": 0.0, "funding_pnl": 0.0, "spot_pnl": 0.0, "notional_traded": 0.0, "n_fills": 0, "n_maker": 0, "n_taker": 0, "n_rejected": 0, "rejected_notional": 0.0}


def build_status_v2(records: Sequence[Mapping[str, Any]], *, config: Mapping[str, Any], manifest_sha256: str, config_snapshot_sha256: str) -> dict[str, Any]:
    """由整条账本（已校验的记录）与配置渲染汇总 JSON（Markdown 由同一份 JSON 渲染）。纯永续下没有 carry 腿，``carry_*`` 恒 0。"""
    legs = [str(leg) for leg in config["legs_enabled"]]
    capital = float(config["capital"])
    last_day: dict[str, float] = {"a": {}, "b": {}}
    equity: dict[str, list[float]] = {"a": [], "b": []}
    agg: dict[str, dict[str, Any]] = {key: {leg: _empty_leg() for leg in legs} for _, key in ACCOUNTS}
    account_tot: dict[str, dict[str, float]] = {key: {"fees": 0.0, "funding_pnl": 0.0, "spot_pnl": 0.0} for _, key in ACCOUNTS}
    rejected: dict[str, dict[str, dict[str, Any]]] = {key: {} for _, key in ACCOUNTS}
    maker: dict[str, dict[str, int]] = {"b": {}}
    identity_error, hours = 0.0, []
    for record in records:
        hours.append(str(record["utc_ts"]))
        day = str(record["utc_ts"])[:10]
        for _, key in ACCOUNTS:
            block = record[key]
            equity[key].append(float(block["equity_close"]))
            last_day[key][day] = float(block["equity_close"])
            identity_error = max(identity_error, abs(float(block["identity_error"])))
            account_tot[key]["fees"] += float(block["fees"])
            account_tot[key]["funding_pnl"] += float(block["funding_pnl"])
            account_tot[key]["spot_pnl"] += float(block.get("spot_pnl", 0.0))
            for leg, row in block.get("legs", {}).items():
                if leg not in agg[key]:
                    continue
                for name, value in row.items():
                    agg[key][leg][name] = agg[key][leg].get(name, 0) + (value if value is not None else 0)
            for fill in block.get("fills", []):
                if key == "b":
                    entry = maker["b"].setdefault(str(fill["symbol"]), {"n_fills": 0, "n_maker": 0})
                    entry["n_fills"] += 1
                    entry["n_maker"] += int(fill["how"] == "maker")
            for reject in block.get("rejects", []):
                entry = rejected[key].setdefault(str(reject["symbol"]), {"n_rejected": 0, "rejected_notional": 0.0})
                entry["n_rejected"] += 1
                entry["rejected_notional"] += float(reject["notional"])
    days = sorted(last_day["a"])

    def returns(key: str) -> list[float]:
        return [last_day[key][day] / capital - 1.0 if i == 0 else last_day[key][day] / last_day[key][days[i - 1]] - 1.0 for i, day in enumerate(days)]

    status: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "generated_at": datetime.now(timezone.utc).isoformat(), "name": config["name"], "legs_enabled": legs,
        "manifest_sha256": manifest_sha256, "config_snapshot_sha256": config_snapshot_sha256, "capital": capital,
        "exchange_filter_profile": config["exchange_filter_profile"], "maker_tier": config["maker_tier"], "affordability_mode": config.get("affordability_mode"),
        "taker_one_way": config["taker_one_way"], "maker_one_way": config["maker_one_way"],
        "n_hours": len(records), "first_utc_ts": hours[0] if hours else None, "last_utc_ts": hours[-1] if hours else None,
        "identity_max_abs_error": identity_error, "identity_tol": 1e-10,
        "accounts": {label: {**account_tot[key], "equity_last": equity[key][-1] if equity[key] else capital, "gross_exposure_last": float(records[-1][key]["gross_exposure"]) if records else 0.0,
                             "daily_sharpe": _sharpe(returns(key)), "daily_max_drawdown": _max_drawdown(equity[key])} for label, key in ACCOUNTS},
        "legs": {label: agg[key] for label, key in ACCOUNTS},
        "maker_fill_rate_b": (math.fsum(v["n_maker"] for v in maker["b"].values()) / math.fsum(v["n_fills"] for v in maker["b"].values())) if maker["b"] and math.fsum(v["n_fills"] for v in maker["b"].values()) > 0 else None,
        "maker_by_symbol_b": maker["b"], "rejected_by_symbol": {label: rejected[key] for label, key in ACCOUNTS},
        "last_hash": records[-1]["hash"] if records else GENESIS,
    }
    return status


def _fmt(value: Any, spec: str = ",.2f") -> str:
    return "—" if value is None else format(float(value), spec)


def status_markdown_v2(status: Mapping[str, Any]) -> str:
    """与 :func:`build_status_v2` 同源的看板（按实际 ``legs_enabled`` 动态渲染 3 / 4 支柱表格）。"""
    legs = [str(leg) for leg in status["legs_enabled"]]
    title = "纯永续 3 支柱" if legs == list(cf.LEGS_PERP) else "4 支柱"
    a, b = status["accounts"][A_LABEL], status["accounts"][B_LABEL]
    lines = [f"# 模拟盘 v2 · {status['name']}（{title}，Schema {status['schema_version']}）", ""]
    lines.append(f"- 腿集合：{', '.join(legs)}；本金 {status['capital']:,.0f} U；过滤器 `{status['exchange_filter_profile']}`；Maker 档 `{status['maker_tier']}`"
                 f"（{status['maker_one_way']:.2%}，Taker {status['taker_one_way']:.2%}）；可执行预算守卫 `{status.get('affordability_mode')}`")
    lines.append(f"- 账本 A = `{A_LABEL}`；账本 B = `{B_LABEL}`（同一小时 low < open 买 / high > open 卖按 Maker，否则 close + Taker 回退）")
    lines.append(f"- 小时数 {status['n_hours']}（{status['first_utc_ts']} ~ {status['last_utc_ts']}）；会计恒等式最大误差 {status['identity_max_abs_error']:.3e}（容差 {status['identity_tol']:g}）")
    lines.append(f"- 期末权益：A {_fmt(a['equity_last'])} U / B {_fmt(b['equity_last'])} U；日频夏普 A {_fmt(a['daily_sharpe'], '.3f')} / B {_fmt(b['daily_sharpe'], '.3f')}；"
                 f"最大回撤 A {_fmt(a['daily_max_drawdown'], '.2%')} / B {_fmt(b['daily_max_drawdown'], '.2%')}")
    lines.append(f"- 账本 B Maker 成交率（按成交笔数）：{_fmt(status['maker_fill_rate_b'], '.2%')}；账本 A 全部按 Taker 成交")
    lines.append(f"- 冻结清单 `{status['manifest_sha256'][:16]}`；配置快照 `{status['config_snapshot_sha256'][:16]}`；账本末哈希 `{status['last_hash'][:16]}`")
    lines += ["", "## 逐腿归因（本窗口累计，U）", "",
              "| 账本 | 腿 | 盈亏 | 其中现货 | 资金费 | 手续费 | 成交名义 | 成交笔数（Maker / Taker） | 拒单笔数 | 拒单名义 |", "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label in (A_LABEL, B_LABEL):
        for leg in legs:
            row = status["legs"][label].get(leg) or _empty_leg()
            lines.append(f"| {label} | {leg} | {_fmt(row['pnl'])} | {_fmt(row['spot_pnl'])} | {_fmt(row['funding_pnl'])} | {_fmt(row['fees'])} | {_fmt(row['notional_traded'], ',.0f')} | "
                         f"{int(row['n_fills'])}（{int(row['n_maker'])} / {int(row['n_taker'])}） | {int(row['n_rejected'])} | {_fmt(row['rejected_notional'])} |")
    lines += ["", "## 离散拒单（按合约）", "", "| 合约 | 账本 A 拒单笔数（名义 U） | 账本 B 拒单笔数（名义 U） |", "|:---|---:|---:|"]
    symbols = sorted(set(status["rejected_by_symbol"][A_LABEL]) | set(status["rejected_by_symbol"][B_LABEL]))
    for symbol in symbols:
        cells = []
        for label in (A_LABEL, B_LABEL):
            row = status["rejected_by_symbol"][label].get(symbol) or {"n_rejected": 0, "rejected_notional": 0.0}
            cells.append(f"{int(row['n_rejected'])}（{_fmt(row['rejected_notional'])}）")
        lines.append(f"| {symbol} | {cells[0]} | {cells[1]} |")
    if not symbols:
        lines.append("| （无） | 0 | 0 |")
    lines += ["", "## 账本 B Maker 成交（按合约）", "", "| 合约 | 成交笔数 | 其中 Maker |", "|:---|---:|---:|"]
    for symbol in sorted(status["maker_by_symbol_b"]):
        row = status["maker_by_symbol_b"][symbol]
        lines.append(f"| {symbol} | {int(row['n_fills'])} | {int(row['n_maker'])} |")
    if not status["maker_by_symbol_b"]:
        lines.append("| （无） | 0 | 0 |")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "SCHEMA_VERSION", "GENESIS", "LEDGER_NAME", "STATUS_JSON", "STATUS_MD", "A_LABEL", "B_LABEL", "ACCOUNTS", "clean", "dump", "record_hash", "verify_chain_v2",
    "update_ledger_v2", "build_status_v2", "status_markdown_v2",
]
