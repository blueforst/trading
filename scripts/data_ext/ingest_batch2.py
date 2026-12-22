#!/usr/bin/env python
"""Phase 22-A · Batch 2 免费正交数据源采集：四个源落盘到 ``data_ext/batch2/``（docs/PHASE22A_REGISTER.md 第 3 节）。

用法：
    uv run python scripts/data_ext/ingest_batch2.py --smoke-test                    # 离线冒烟（mock，零外网请求），只写 outputs/_p22a_smoke/
    uv run python scripts/data_ext/ingest_batch2.py --proxy http://127.0.0.1:7897   # 正式采集：四个源（断点续传）
    uv run python scripts/data_ext/ingest_batch2.py --sources premium               # 只跑归档源（data.binance.vision 直连即可）
    uv run python scripts/data_ext/ingest_batch2.py --sources coinbase defillama deribit --proxy http://127.0.0.1:7897
    uv run python scripts/data_ext/ingest_batch2.py --sources premium --verify-checksums   # 只核对：重新取 .CHECKSUM 比对并补记 checksum_verified
* 源 1（premiumIndexKlines）的标的清单来自开发面板 ``outputs/p13a_dev_panels/panel``（``--panel-dir``，只读），经 Batch 1 的标的注册表
  （``--registry``，默认 ``<data_ext 根>/binance/_manifest/symbols.parquet``）映射成归档目录名；只拉面板里出现过的 (标的, 自然月)。
* 本机直连 Coinbase / Deribit 不通（WinError 10051），三个 REST 源需要 ``--proxy``；归档源沿用 ``configs/data_ext.yaml`` 的网络设置。
* 断点续传：中断后原命令重跑只补状态不是 ``ok`` / ``missing`` 的单元；长表每次从原始快照整体重建。
* 封存线（``2026-06-01 00:00 UTC``）之后的数据不落盘（DefiLlama 的整表响应在内存里按日期截断后才写）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.batch2 import (  # noqa: E402
    BATCH2_DIR, COMPLETE, DATASET_OF, SOURCES, SMOKE_DIR, STATUS_OK, INGESTORS, IngestSettings, SealBreach, StateStore, batch2_root, check_raw,
    coinbase_units, defillama_unit, deribit_units, dev_panel_pairs, export_manifests, load_symbol_map, make_batch2_client, manifest_dir, premium_units,
    run_smoke, state_path,
    summary_path, verify_premium_checksums, write_ingest_summary,
)
from src.data_ext.cli import Log, base_parser, describe, fail, make_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Phase 22-A · Batch 2 免费正交数据源采集（四类源 → data_ext/batch2/）")
    parser.add_argument(
        "--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES),
        help="要采集的源（默认全部，按 premium → coinbase → defillama → deribit 处理）",
    )
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟：合成面板 + mock 响应，零外网请求，只写 outputs/_p22a_smoke/")
    parser.add_argument("--panel-dir", default="outputs/p13a_dev_panels/panel", help="开发面板（只读；源 1 的标的清单）")
    parser.add_argument("--registry", default=None, help="Batch 1 标的注册表 symbols.parquet（默认 <data_ext 根>/binance/_manifest/）")
    parser.add_argument(
        "--verify-checksums", action="store_true",
        help="只核对（只对 --sources premium 生效）：对已 ok 的归档逐个重新取桶里的 .CHECKSUM 与状态表里的 sha256 比对，一致的补记 checksum_verified；"
             "不下载、不重建、不改任何落盘数据；有不一致或取不到 .CHECKSUM 时退出码 1",
    )
    parser.add_argument(
        "--check-raw", action="store_true",
        help="只读核对：对状态为 ok 的每个采集单元核验原始文件还在、大小与 SHA-256 都与状态表登记的一致（不联网、不下载、不改任何落盘数据）；"
             "有不符的退出码 1",
    )
    args = parser.parse_args(argv)
    cfg = make_config(args)
    if args.smoke_test:
        summaries = run_smoke(cfg)
        for source in SOURCES:
            summary = summaries[source]
            print(f"[smoke] {source}: {summary['status']}（ok {summary['n_ok']} / missing {summary['n_missing']} / failed {summary['n_failed']}，"
                  f"{summary['n_rows']} 行，{summary['first']} ~ {summary['last']}）")
        print(f"[smoke] 通过：计划 → 下载 → 封存断言 → 落盘 → 读回 → 续跑全链路跑通，只写 {SMOKE_DIR}/")
        return 0

    root = batch2_root(cfg.root)
    log = Log(root / "_logs" / "ingest_batch2.log")
    describe(cfg, log)
    log(f"[batch2] root={root.as_posix()} sources={args.sources}")
    registry = Path(args.registry) if args.registry else cfg.manifest_dir / "symbols.parquet"
    client, state = make_batch2_client(cfg), StateStore(state_path(root))
    settings = IngestSettings(workers=cfg.workers, min_free_gb=cfg.min_free_gb, min_free_frac=cfg.min_free_frac, log=log)
    summaries: dict[str, dict] = {}
    incomplete, verify_bad, raw_bad = False, False, False
    for source in args.sources:
        if source == "premium":
            pairs = dev_panel_pairs(_ROOT / args.panel_dir)
            units = premium_units(pairs, load_symbol_map(registry, {symbol for symbol, _ in pairs}))
        elif source == "coinbase":
            units = coinbase_units()
        elif source == "deribit":
            units = deribit_units()
        else:
            units = [defillama_unit()]  # 单次请求、零分页：恰好一个采集单元
        if args.check_raw:  # 只读核对（阶段二十二-FIX P1-3）：不联网、不下载、不改任何落盘数据
            problems = check_raw(root, units)
            known = state.ok_keys(units[0].dataset) if units else {}
            settled = sum(1 for record in known.values() if record.get("status") == STATUS_OK)
            log(f"[{source}] 原始文件核对：状态为 ok 的单元 {settled} 个，原始文件丢失 / 大小或 SHA-256 与状态表不符 {len(problems)} 个")
            for key, problem in problems[:10]:
                log(f"[{source}] {key}：{problem}")
            raw_bad = raw_bad or bool(problems)
            continue
        if args.verify_checksums:  # 只核对：不下载、不重建
            if source == "premium":
                outcome = verify_premium_checksums(client, state, units, workers=cfg.workers, log=log)
                verify_bad = verify_bad or outcome["n_mismatched"] > 0 or outcome["n_unavailable"] > 0
                for key in outcome["mismatches"]:
                    log(f"[{source}] .CHECKSUM 与状态表里的 sha256 不一致：{key}")
                known = state.ok_keys(DATASET_OF["premium"])
                path = summary_path(root)
                entry = dict(((json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}).get("sources") or {}).get("premium") or {})
                if entry:
                    entry["n_checksum_verified"] = sum(1 for unit in units if known.get(unit.key, {}).get("status") == "ok" and known[unit.key].get("checksum_verified"))
                    entry["checksum_reverify"] = outcome
                    write_ingest_summary(root, {"premium": entry}, proxy_used=bool(cfg.proxy))
                    export_manifests(root, state)
                    log(f"[{source}] 已记核对结果 {entry['n_checksum_verified']} / {entry['n_ok']}，汇总与逐单元清单已更新")
            continue
        log(f"[{source}] 计划 {len(units)} 个采集单元")
        summary = INGESTORS[source](client, state, root, units, settings)
        summaries[source] = summary
        incomplete = incomplete or summary["status"] != COMPLETE
        log(f"[{source}] {summary['status']}：ok {summary['n_ok']} / missing {summary['n_missing']} / failed {summary['n_failed']}，"
            f"行数 {summary['n_rows']}，{summary['first']} ~ {summary['last']}，Parquet {summary['parquet_bytes'] / 1024 ** 2:.1f} MiB")
        for error in summary["errors"][:5]:
            log(f"[{source}] 失败示例 {error['key']}: {error['error']}")
    total = write_ingest_summary(root, summaries, proxy_used=bool(cfg.proxy))
    log(f"[batch2] 逐单元清单：{export_manifests(root, state)}（{manifest_dir(root).as_posix()}/<source>.parquet）")
    log(f"[batch2] 汇总 {summary_path(root).as_posix()}：complete={total['complete']}（{BATCH2_DIR}/ 下四类源）")
    return 1 if incomplete or verify_bad or raw_bad else 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except SealBreach as error:  # 登记的停止条件：封存断言失败，不落盘、保留诊断
        exit_code = fail(f"[batch2] 封存断言失败，已停止：{error}", code=2)
    raise SystemExit(exit_code)
