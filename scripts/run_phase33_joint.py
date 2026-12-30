#!/usr/bin/env python
"""【联合统一账户 · 阶段三十三 Track 1B】千 U 实盘逐币交易所过滤器矩阵入口（docs/PHASE33_REGISTER.md 口径 K33-3）。

在 2 个窗口（近期 913d / 5Y 1,918d）× 2 个策略（``Q_v3`` 含 Carry / ``Q_v3_perp`` 纯永续 3 支柱）× 3 档本金
（``$1,000 / $2,000 / $3,000 U``；``$1,000`` 另加测 ``binance_usdm_u10`` 压力档）× 3 档费率（``0.08%`` Taker /
``0.03%`` 触价 Maker / ``0.02%`` VIP0 触价 Maker）上完整重放统一账户（每个格的配置都由基准 YAML 机械派生，零调参）：
只改 ``run.name`` / ``run.output_dir`` / ``run.reports_dir``、四腿的 ``initial_equity``、``carry.enabled``、
``smallcap_filter_profile`` 与 ``cost.stress_levels``（清空 → 每场只跑 0.08% + 0.03% Maker + 0.02% VIP0 三档）。

每场完整汇总写 ``outputs/p33_t1b/<运行名>/summary.json``（不入库）；本脚本把紧凑读数（逐组逐档指标、保证金率、降杠杆
次数、AI 腿拒单 / 残余、逐腿过滤审计、保守修正净值）累计写入 ``reports/joint/phase33_smallcap_perp/filter_matrix.json``
（随代码入库；每场完成即原子更新，断点续跑跳过已完成场次）。全部新读数右边界断言 ≤ 2026-05-31；不读封存盲测集 /
实盘前瞻封存区，不发外网请求。

用法::

    uv run python scripts/run_phase33_joint.py --list
    uv run python scripts/run_phase33_joint.py --only t1b_recent_q3_k1000 --workers 1
    uv run python scripts/run_phase33_joint.py --split 0/3      # 分片：0,1,2 三片并发（各跑 1/3 的场次）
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
from src.joint.quad_pipeline import run_phase12a_quad  # noqa: E402

OUT_ROOT = "outputs/p33_t1b"
MATRIX_PATH = "reports/joint/phase33_smallcap_perp/filter_matrix.json"
MATRIX_LOCK = "reports/joint/phase33_smallcap_perp/.filter_matrix.lock"  # update_matrix 的独占锁（--split 多进程并发写互斥）
DEV_END = "2026-05-31"
BASES = {  # (窗口, 策略) → 基准配置（p33_q3_perp_*: carry.enabled false；p33_q3_vip0_*: Q_v3 含 Carry + VIP0 读数）
    ("recent", "q3"): "configs/joint/p33_q3_vip0_recent.yaml",
    ("recent", "perp"): "configs/joint/p33_q3_perp_recent.yaml",
    ("5y", "q3"): "configs/joint/p33_q3_vip0_5y.yaml",
    ("5y", "perp"): "configs/joint/p33_q3_perp_5y.yaml",
}
CAPITALS = (1000, 2000, 3000)
VIP0 = {"perp_one_way": 0.0002, "spot_one_way": 0.00075, "perp_taker_one_way": 0.0008, "spot_taker_one_way": 0.001}


def run_id_of(window: str, strategy: str, capital: int, profile: str) -> str:
    return f"t1b_{window}_{strategy}_k{capital}_{profile}"


def all_specs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for window in ("recent", "5y"):
        for strategy in ("q3", "perp"):
            for capital in CAPITALS:
                profiles = ["binance_usdm"] + (["binance_usdm_u10"] if capital == 1000 else [])
                for profile in profiles:
                    out.append({"window": window, "strategy": strategy, "capital": capital, "profile": profile, "id": run_id_of(window, strategy, capital, profile)})
    return out


def build_cfg(spec: dict[str, Any]) -> dict[str, Any]:
    """由基准 YAML 机械派生这一场的配置：只改运行名 / 输出目录 / 四腿 initial_equity / smallcap_filter_profile / stress_levels。"""
    cfg = copy.deepcopy(yaml.safe_load((_ROOT / BASES[(spec["window"], spec["strategy"])]).read_text(encoding="utf-8")))
    cfg["run"]["name"] = spec["id"]
    cfg["run"]["output_dir"] = f"{OUT_ROOT}"
    cfg["run"]["reports_dir"] = f"{OUT_ROOT}_reports"
    capital = float(spec["capital"])
    cfg["cta"]["engine"]["initial_equity"] = capital
    cfg["carry"]["account"]["initial_equity"] = capital
    if "oi_rev" in cfg:
        cfg["oi_rev"]["engine"]["initial_equity"] = capital
    cfg["ai"]["trading"]["initial_equity"] = capital
    cfg["ai"]["trading"]["exchange_filter_profile"] = spec["profile"]  # AI 腿在线离散成交（阶段三十三 Track 1B）
    cfg["smallcap_filter_profile"] = spec["profile"]  # 规则三腿只读审计 + AI 腿离散过滤器
    cfg["cost"]["stress_levels"] = []  # 只跑 0.08% 基准档 + 0.03% 触价 Maker + 0.02% VIP0 触价 Maker
    cfg["cost"]["maker_fill_model"] = "bar_touch_fallback"
    cfg["cost"]["maker_vip0"] = dict(VIP0)
    if spec["strategy"] == "perp":
        cfg["carry"]["enabled"] = False
    else:
        cfg["carry"]["enabled"] = True
    return cfg


def _digest_record(spec: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """从完整汇总提取紧凑读数（不改任何数值，只摘录）。"""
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
                "daily_dates": level["daily"]["dates"], "daily_returns": level["daily"]["returns"],  # 日收益留给逐窗 LOYO（返工单 R2-4：双窗剔除最优单年）
            }
        groups[group] = {"levels": levels}
    vip0 = {}
    if "vip0_maker" in summary:
        for group, block in summary["vip0_maker"]["groups"].items():
            vip0[group] = {
                "metrics": block["metrics"], "account": {"min_margin_ratio": block["account"].get("min_margin_ratio"), "deleverage_n_triggers": block["account"].get("deleverage_n_triggers")},
                "carry_pnl": block["pillars"].get("carry_pnl"), "attribution_error": block["pillars"].get("attribution_error"),
                "ai_execution": None if block.get("ai_execution") is None else {k: v for k, v in block["ai_execution"].items() if k != "by_symbol"},
                "filter_audit": block.get("filter_audit"),  # 返工单 R1-4：VIP0 档同样摘录逐腿过滤审计与保守修正净值
                "daily_dates": block["daily"]["dates"], "daily_returns": block["daily"]["returns"],
            }
        vip0["cost_perp_one_way"] = summary["vip0_maker"]["cost_perp_one_way"]
    right = max(str(d)[:10] for d in (
        *[day for group in groups.values() for level in group["levels"].values() for day in level["daily_dates"]],
        *[day for name, block in vip0.items() if name != "cost_perp_one_way" for day in block["daily_dates"]],  # VIP0 档的日历同样进封存核验
    ))
    if right > DEV_END:
        raise RuntimeError(f"{spec['id']}：日收益右边界 {right} > {DEV_END}（封存核验失败）")
    if float(summary.get("elapsed_sec", 0.0)) <= 0.0:
        raise RuntimeError(f"{spec['id']}：汇总没有 elapsed_sec")
    return {
        "id": spec["id"], "window": spec["window"], "strategy": spec["strategy"], "capital": spec["capital"], "profile": spec["profile"],
        "elapsed_sec": float(summary["elapsed_sec"]), "median_unit": summary.get("median_unit"), "groups": groups, "vip0_maker": vip0,
        "config_line": summary.get("config_line"), "right_boundary": right, "carry_enabled": bool(summary.get("config_line", "").find("Carry 已关闭") < 0),
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.writing")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def update_matrix(root: Path, records: dict[str, Any], *, wait: float = 0.0, poll: float = 0.5) -> Path:
    """把 ``records`` 合并进矩阵文件（返工单 R1-4）：在 ``.filter_matrix.lock`` 的独占锁内「读 → 合并 → 原子替换」，``--split`` 多进程
    并发写不再互相静默覆盖。锁被别的进程持有：缺省立即抛 :class:`CellLockBusy`；``wait > 0`` 时最多等这么多秒（轮询 ``poll`` 秒）。"""
    path = root / MATRIX_PATH
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        try:
            with exclusive_lock(root / MATRIX_LOCK, who="update_matrix"):
                current: dict[str, Any] = {"stage": "阶段三十三 Track 1B 千 U 逐币交易所过滤器矩阵", "dev_end": DEV_END, "runs": {}}
                if path.is_file():
                    current = json.loads(path.read_text(encoding="utf-8"))
                current.setdefault("runs", {}).update(records)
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
    specs = all_specs()
    path = args.root / MATRIX_PATH
    done = set(json.loads(path.read_text(encoding="utf-8")).get("runs", {})) if path.is_file() else set()
    if args.list:
        for spec in specs:
            print(f"{spec['id']:<44} {'done' if spec['id'] in done else 'pending'}")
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
    workers = int(os.environ.get("P33_WORKERS", "1"))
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
