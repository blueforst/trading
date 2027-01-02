#!/usr/bin/env python
"""【联合统一账户 · 阶段三十四 Track 1B】千 U 实盘因果可执行预算守卫 × 纯永续 ``Q_v3_perp`` 八场矩阵入口（docs/PHASE34_REGISTER.md 口径 K34-2）。

在 2 个窗口（近期 913d / 5Y 1,918d）× 3 档本金（``$1,000 / $2,000``；``$1,000`` 另加 ``binance_usdm_u10`` 压力档）× 3 档费率（``0.08%`` Taker /
``0.03%`` 触价 Maker / ``0.02%`` VIP0 触价 Maker）上完整重放 ``Q_v3_perp``（纯永续 3 支柱，``configs/joint/p33_q3_perp_*.yaml`` 机械派生，零调参），
AI 腿打开 ``trading.affordability_mode``：``primary_mode`` × 6 场 + ``secondary_mode`` × 2 场（``{recent, 5y} × {1000 binance_usdm}``）。
主 / 次模式由 Track 1A 的五格按 ``K_SC_EXEC34`` AI 五项机械选定（:func:`src.joint.compare_p34.primary_mode`）；选不出（五格未落盘）即拒绝运行。

每场完整汇总写 ``outputs/p34_t1b/<运行名>/summary.json``（不入库）；本脚本把紧凑读数（与阶段三十三 ``filter_matrix.json`` 同一结构 + 守卫统计块）
累计写入 ``reports/joint/phase34_smallcap_orth_paperv2/exec_matrix.json``（随代码入库；每场完成即在独占锁内原子更新，断点续跑跳过已完成场次）。
全部新读数右边界断言 ``<= 2026-05-31``；不读封存盲测集 / 实盘前瞻封存区，不发外网请求。

用法::

    uv run python scripts/run_phase34_joint.py --list
    uv run python scripts/run_phase34_joint.py --only t34_recent_perp_k1000_binance_usdm_skip --workers 1
    uv run python scripts/run_phase34_joint.py --split 0/2
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.carry.report import make_console  # noqa: E402
from src.indep_ai.cells import CellLockBusy, exclusive_lock  # noqa: E402
from src.joint import compare_p34 as cp34  # noqa: E402
from src.joint.quad_pipeline import run_phase12a_quad  # noqa: E402

OUT_ROOT = "outputs/p34_t1b"
MATRIX_PATH = cp34.EXEC_MATRIX_PATH
MATRIX_LOCK = f"{cp34.OUT_DIR}/.exec_matrix.lock"
DEV_END = "2026-05-31"
BASES = {"recent": "configs/joint/p33_q3_perp_recent.yaml", "5y": "configs/joint/p33_q3_perp_5y.yaml"}
VIP0 = {"perp_one_way": 0.0002, "spot_one_way": 0.00075, "perp_taker_one_way": 0.0008, "spot_taker_one_way": 0.001}
MODE_SHORT = {cp34.AFFORD_SKIP: "skip", cp34.AFFORD_REALLOC: "realloc"}


def run_id_of(window: str, capital: int, profile: str, mode: str) -> str:
    return f"t34_{window}_perp_k{capital}_{profile}_{MODE_SHORT[mode]}"


def all_specs(root: Path) -> list[dict[str, Any]]:
    """八场：primary_mode × primary_grid（6）+ secondary_mode × secondary_grid（2），网格取自 docs/phase34_matrix.yaml。"""
    picked = cp34.primary_mode(root)
    grid = cp34.load_matrix(root)["track1_smallcap_exec"]["joint_matrix"]
    out: list[dict[str, Any]] = []
    for mode, key in ((picked["primary_mode"], "primary_grid"), (picked["secondary_mode"], "secondary_grid")):
        for item in grid[key]:
            spec = {"window": item["window"], "capital": int(item["capital"]), "profile": item["profile"], "mode": mode, "role": key.split("_")[0]}
            spec["id"] = run_id_of(spec["window"], spec["capital"], spec["profile"], mode)
            out.append(spec)
    return out


def build_cfg(spec: dict[str, Any]) -> dict[str, Any]:
    """由基准 YAML 机械派生这一场的配置：只改运行名 / 输出目录 / 四腿 initial_equity / 过滤器档案 / 守卫模式 / stress_levels（与阶段三十三同一派生法）。"""
    cfg = copy.deepcopy(yaml.safe_load((_ROOT / BASES[spec["window"]]).read_text(encoding="utf-8")))
    cfg["run"]["name"] = spec["id"]
    cfg["run"]["output_dir"] = f"{OUT_ROOT}"
    cfg["run"]["reports_dir"] = f"{OUT_ROOT}_reports"
    capital = float(spec["capital"])
    cfg["cta"]["engine"]["initial_equity"] = capital
    cfg["carry"]["account"]["initial_equity"] = capital
    if "oi_rev" in cfg:
        cfg["oi_rev"]["engine"]["initial_equity"] = capital
    cfg["ai"]["trading"]["initial_equity"] = capital
    cfg["ai"]["trading"]["exchange_filter_profile"] = spec["profile"]
    cfg["ai"]["trading"]["affordability_mode"] = spec["mode"]  # 阶段三十四 Track 1B：AI 腿的因果可执行预算守卫（与独立 AI 线单源同算）
    cfg["smallcap_filter_profile"] = spec["profile"]
    cfg["cost"]["stress_levels"] = []
    cfg["cost"]["maker_fill_model"] = "bar_touch_fallback"
    cfg["cost"]["maker_vip0"] = dict(VIP0)
    cfg["carry"]["enabled"] = False  # 纯永续 3 支柱
    return cfg


def _digest_record(spec: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """从完整汇总提取紧凑读数（与阶段三十三 ``run_phase33_joint._digest_record`` 同一结构，另记 ``mode`` / ``role``；只摘录、不改任何数值）。"""
    groups: dict[str, Any] = {}
    for group, block in summary["groups"].items():
        levels = {}
        for tag, level in block["levels"].items():
            levels[tag] = {
                "sharpe": level["metrics"]["sharpe"], "ann_return": level["metrics"]["ann_return"],
                "max_drawdown": level["metrics"]["max_drawdown"], "total_return": level["metrics"]["total_return"],
                "min_margin_ratio": level["account"].get("min_margin_ratio"), "deleverage_n_triggers": level["account"].get("deleverage_n_triggers"),
                "carry_pnl": level["pillars"].get("carry_pnl"), "spot_fees": level["pillars"].get("carry_sum_fees_spot"),
                "attribution_error": level["pillars"].get("attribution_error"),
                "ai_execution": None if level.get("ai_execution") is None else {k: v for k, v in level["ai_execution"].items() if k != "by_symbol"},
                "filter_audit": level.get("filter_audit"),
                "daily_dates": level["daily"]["dates"], "daily_returns": level["daily"]["returns"],
            }
        groups[group] = {"levels": levels}
    vip0: dict[str, Any] = {}
    if "vip0_maker" in summary:
        for group, block in summary["vip0_maker"]["groups"].items():
            vip0[group] = {
                "metrics": block["metrics"], "account": {"min_margin_ratio": block["account"].get("min_margin_ratio"), "deleverage_n_triggers": block["account"].get("deleverage_n_triggers")},
                "carry_pnl": block["pillars"].get("carry_pnl"), "attribution_error": block["pillars"].get("attribution_error"),
                "ai_execution": None if block.get("ai_execution") is None else {k: v for k, v in block["ai_execution"].items() if k != "by_symbol"},
                "filter_audit": block.get("filter_audit"), "daily_dates": block["daily"]["dates"], "daily_returns": block["daily"]["returns"],
            }
        vip0["cost_perp_one_way"] = summary["vip0_maker"]["cost_perp_one_way"]
    right = max(str(d)[:10] for d in (
        *[day for group in groups.values() for level in group["levels"].values() for day in level["daily_dates"]],
        *[day for name, block in vip0.items() if name != "cost_perp_one_way" for day in block["daily_dates"]],
    ))
    if right > DEV_END:
        raise RuntimeError(f"{spec['id']}：日收益右边界 {right} > {DEV_END}（封存核验失败）")
    if float(summary.get("elapsed_sec", 0.0)) <= 0.0:
        raise RuntimeError(f"{spec['id']}：汇总没有 elapsed_sec")
    guards = [level["ai_execution"].get("affordability_guard") for group in groups.values() for level in group["levels"].values() if level["ai_execution"]]
    if any(guard is None or guard.get("mode") != spec["mode"] for guard in guards):
        raise RuntimeError(f"{spec['id']}：AI 腿汇总里没有守卫统计块或模式与场次不符（期望 {spec['mode']}）")
    return {
        "id": spec["id"], "window": spec["window"], "strategy": "perp", "capital": spec["capital"], "profile": spec["profile"], "mode": spec["mode"], "role": spec["role"],
        "elapsed_sec": float(summary["elapsed_sec"]), "median_unit": summary.get("median_unit"), "groups": groups, "vip0_maker": vip0,
        "config_line": summary.get("config_line"), "right_boundary": right, "carry_enabled": False,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.writing")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def update_matrix(root: Path, records: dict[str, Any], *, wait: float = 0.0, poll: float = 0.5) -> Path:
    """把 ``records`` 合并进矩阵文件：在 ``.exec_matrix.lock`` 的独占锁内「读 → 合并 → 原子替换」（多进程并发写互斥；锁被持有则按 ``wait`` 轮询）。"""
    path = root / MATRIX_PATH
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        try:
            with exclusive_lock(root / MATRIX_LOCK, who="update_matrix"):
                current: dict[str, Any] = {"stage": cp34.STAGE, "dev_end": DEV_END, "primary_mode": None, "secondary_mode": None, "runs": {}}
                if path.is_file():
                    current = json.loads(path.read_text(encoding="utf-8"))
                current["runs"].update(records)
                modes = {rec["id"]: rec for rec in records.values()}
                current["primary_mode"] = next((rec["mode"] for rec in modes.values() if rec["role"] == "primary"), current.get("primary_mode"))
                current["secondary_mode"] = next((rec["mode"] for rec in modes.values() if rec["role"] == "secondary"), current.get("secondary_mode"))
                current["n_runs"] = len(current["runs"])
                _atomic_write(path, json.dumps(current, ensure_ascii=False, indent=1) + "\n")
                return path
        except CellLockBusy:
            if time.monotonic() >= deadline:
                raise
            time.sleep(poll)


def _run_one(spec: dict[str, Any]) -> tuple[dict[str, Any], str]:
    started = time.perf_counter()
    cfg = build_cfg(spec)
    summary = run_phase12a_quad(cfg, run_id=spec["id"], console=make_console(), save=True, write_report=True, stress=False)
    record = _digest_record(spec, summary)
    record["wall_sec"] = time.perf_counter() - started
    return record, spec["id"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="列出全部场次与完成状态")
    parser.add_argument("--only", default="", help="逗号分隔的场次代号")
    parser.add_argument("--split", default="", help="分片 i/n：只跑排序后下标 mod n == i 的场次")
    parser.add_argument("--root", type=Path, default=_ROOT)
    parser.add_argument("--force", action="store_true", help="已完成场次也重跑（默认跳过）")
    args = parser.parse_args(argv)
    specs = all_specs(args.root)
    path = args.root / MATRIX_PATH
    done = set(json.loads(path.read_text(encoding="utf-8")).get("runs", {})) if path.is_file() else set()
    if args.list:
        for spec in specs:
            print(f"{spec['id']:<52} {spec['role']:<9} {'done' if spec['id'] in done else 'pending'}")
        return 0
    todo = [spec for spec in specs if args.force or spec["id"] not in done]
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = wanted - {spec["id"] for spec in specs}
        if unknown:
            raise SystemExit(f"不在矩阵场次清单里：{sorted(unknown)}")
        todo = [spec for spec in todo if spec["id"] in wanted]
    if args.split:
        index, total = (int(part) for part in args.split.split("/"))
        todo = [spec for i, spec in enumerate(sorted(todo, key=lambda s: s["id"])) if i % total == index]
    print(f"Track 1B 矩阵：{len(specs)} 场，已完成 {len(done)}，本进程待跑 {len(todo)}", flush=True)
    if not todo:
        return 0
    if len(todo) == 1:
        record, name = _run_one(todo[0])
        update_matrix(args.root, {name: record}, wait=120)
        print(f"[{name}] 完成：{record['elapsed_sec']:.1f}s → {path.as_posix()}", flush=True)
        return 0
    workers = int(os.environ.get("P34_WORKERS", "1"))
    if workers <= 1:
        for spec in todo:
            record, name = _run_one(spec)
            update_matrix(args.root, {name: record}, wait=120)
            print(f"[{name}] 完成：{record['elapsed_sec']:.1f}s", flush=True)
        return 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, spec) for spec in todo]
        for future in futures:
            record, name = future.result()
            update_matrix(args.root, {name: record}, wait=120)
            print(f"[{name}] 完成：{record['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
