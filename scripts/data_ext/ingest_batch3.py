#!/usr/bin/env python
"""Phase 29 Track 1 · Batch 3 免费跨市场数据源采集：四个源落盘到 ``data_ext/batch3/``（docs/PHASE29_REGISTER.md 第 3.2 节、口径 K29-2 ~ K29-7）。

用法：
    uv run python scripts/data_ext/ingest_batch3.py --smoke-test                                  # 离线冒烟（mock，零外网请求），只写 outputs/_p29_smoke/
    uv run python scripts/data_ext/ingest_batch3.py --proxy http://127.0.0.1:7897                 # 正式采集：四个源（断点续传）
    uv run python scripts/data_ext/ingest_batch3.py --sources cm                                   # 只跑 COIN-M 季度合约归档（data.binance.vision 直连即可）
    uv run python scripts/data_ext/ingest_batch3.py --sources fred funding defillama --proxy http://127.0.0.1:7897
    uv run python scripts/data_ext/ingest_batch3.py --sources fred --check-raw                    # 只读核对原始文件：不证明正式版本（退出码 0 健康 / 1 不符 / 3 缺证）
    uv run python scripts/data_ext/ingest_batch3.py --sources fred --check-publication            # 只读核对正式目录是不是一份验证过的完整版本（退出码 0 是 / 3 不是）
    uv run python scripts/data_ext/ingest_batch3.py --sources fred --recover-publication          # 显式恢复：把中断的发布收尾（先验证唯一完整副本、再原子改名；不删除任何目录）
    uv run python scripts/data_ext/ingest_batch3.py --sources fred --cleanup-publication          # 显式清理：正式目录是验证过的完整版本时，删掉暂存区里用不到的目录
* 断点续传：中断后原命令重跑只补状态不是 ``ok`` / ``missing`` 的单元；长表每次从原始快照整体重建。
* 发布：重建先写独立暂存目录，逐文件行数盖住上一版的成功范围、且上一版已有的唯一键一个都不少，才带发布日志（先登记逐文件内容证据）
  两次改名切换到正式目录；覆盖缩减 / 丢键时不发布，上一版原样保留（退出码 1）。发布中断后，下一次采集该源之前先按日志恢复；读回自己
  不修复、不删除——正式目录不是一份完整的版本时直接拒绝。
* 弹性降级：某源全部单元失败（重试耗尽 / 403 / 429）→ 状态「免费渠道不可获得」，汇总单列 ``degraded``，不阻塞其余源；其余情形
  （发布被拒、已部分下载）汇总 ``usable`` 为 False、退出码 1。
* 封存线（``2026-06-01 00:00 UTC``）之后的数据不落盘：四个源的响应都在内存里按日期截断后才写原始快照。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 资源红线（须在导入 polars 之前）

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ext.batch3 import (  # noqa: E402
    DATASET_OF, LANDING, SOURCES, SMOKE_DIR, IngestSettings, SealBreach, StateStore, batch3_root, check_publication_cli, check_raw_cli, cleanup_publication,
    export_manifests, ingest_source, make_batch3_client, manifest_dir, plan_units, publication_state, recover_publication, run_smoke, state_path, summary_path,
    write_ingest_summary,
)
from src.data_ext.cli import Log, base_parser, describe, fail, make_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Phase 29 Track 1 · Batch 3 免费跨市场数据源采集（FRED / COIN-M 季度合约 / Deribit 资金费 / DefiLlama → data_ext/batch3/）")
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES), help="要采集的源（默认全部，按 fred → cm → funding → defillama 处理）")
    parser.add_argument("--smoke-test", action="store_true", help="离线冒烟：合成世界 + mock 响应，零外网请求，只写 outputs/_p29_smoke/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-raw", action="store_true", help="只读核对原始文件（不联网、不写任何文件）：退出码 0 健康 / 1 不符 / 3 缺证；不证明正式版本")
    mode.add_argument("--recover-publication", action="store_true", help="显式恢复：按发布日志把中断的发布收尾（先验证唯一完整的副本、再原子改名）；不删除任何目录")
    mode.add_argument("--cleanup-publication", action="store_true", help="显式清理：正式目录是验证过的完整版本时，删掉暂存区里用不到的目录；否则一个都不删")
    mode.add_argument("--check-publication", action="store_true", help="只读核对（内容级）：正式目录是不是一份验证过的完整版本。退出码 0 = 是；3 = 不是 / 缺证 / 停在半途")
    args = parser.parse_args(argv)
    cfg = make_config(args)
    if args.smoke_test:
        summaries = run_smoke(cfg)
        for source in SOURCES:
            summary = summaries[source]
            print(f"[smoke] {source}: {summary['status']}（ok {summary['n_ok']} / missing {summary['n_missing']} / failed {summary['n_failed']}，{summary['n_rows']} 行，{summary['first']} ~ {summary['last']}）")
        print(f"[smoke] 通过：计划 → 下载 → 封存断言 → 落盘 → 读回 → 续跑全链路跑通，只写 {SMOKE_DIR}/")
        return 0
    root = batch3_root(cfg.root)
    if args.check_raw:
        _, code = check_raw_cli(cfg, args.sources)
        return code
    if args.check_publication:
        _, code = check_publication_cli(cfg, args.sources)
        return code
    if args.recover_publication or args.cleanup_publication:
        code = 0
        for source in args.sources:
            dataset, lines, action = DATASET_OF[source], [], "恢复" if args.recover_publication else "清理"
            try:
                outcome = (recover_publication if args.recover_publication else cleanup_publication)(root, dataset, log=lines.append)
            except (RuntimeError, OSError) as error:
                outcome, lines = None, [*lines, f"[publish] {dataset}：{action}没有做——{type(error).__name__}: {error}"]
            state = publication_state(root, LANDING[dataset])
            for line in lines:
                print(line)
            done = outcome is not None and ((state["settled"] or state["empty"]) if args.recover_publication else not outcome["refused"] and not outcome["kept"])
            print(
                f"[{source}] {action}：{outcome}；发布状态 {state['status']}"
                + (f"（{state['detail']}）" if state["detail"] else "（已提交，正式目录与发布日志登记一致）")
                + ("" if done else f"——{'发布还没有收尾' if args.recover_publication else '暂存区没有清干净'}，退出码 3")
            )
            code = max(code, 0 if done else 3)
        return code

    log = Log(root / "_logs" / "ingest_batch3.log")
    describe(cfg, log)
    log(f"[batch3] root={root.as_posix()} sources={args.sources} proxy={'是' if cfg.proxy else '直连'}")
    client, state = make_batch3_client(cfg), StateStore(state_path(root))
    settings = IngestSettings(workers=cfg.workers, min_free_gb=cfg.min_free_gb, min_free_frac=cfg.min_free_frac, log=log)
    summaries: dict[str, dict] = {}
    incomplete, refused, degraded = False, [], []
    for source in args.sources:
        try:
            units = plan_units(source, client=client, state=state)
        except RuntimeError as error:  # S3 列举失败等：该源这一轮无法规划，如实记录、不阻塞其余源
            log(f"[{source}] 计划没有做成——{type(error).__name__}: {error}")
            continue
        log(f"[{source}] 计划 {len(units)} 个采集单元")
        try:
            summary = ingest_source(source, client, state, root, units, settings)
        except RuntimeError as error:  # 发布中断判不出 / 证据不全 / 发布锁被另一个进程持有：不重建、不切换，如实报告
            log(f"[{source}] 重建 / 发布没有做——{type(error).__name__}: {error}")
            state.close()
            return 1
        summaries[source] = summary
        incomplete = incomplete or not summary["plan_complete"]
        refused = refused + ([] if summary["published"] else [source])
        degraded = degraded + ([source] if summary["unavailable"] else [])
        log(f"[{source}] {summary['status']}：ok {summary['n_ok']} / missing {summary['n_missing']} / failed {summary['n_failed']}，"
            f"行数 {summary['n_rows']}，{summary['first']} ~ {summary['last']}，Parquet {summary['parquet_bytes'] / 1024 ** 2:.1f} MiB")
        log(f"[{source}] 四个判断：原始文件有效 {summary['raw_valid']} / 下载计划完成 {summary['plan_complete']} / 这一轮已发布 {summary['published']} / "
            f"正式目录当前可研究 {summary['researchable']}")
        for error in summary["errors"][:5]:
            log(f"[{source}] 失败示例 {error['key']}: {error['error']}")
        if summary["publication"].get("kept_previous"):
            log(f"[{source}] 上一版保留（{summary['publication']['reason']}）：{summary['publication'].get('shrunk') or ''}"
                f"{summary['publication'].get('lost_keys') or ''}；重建结果留在 {summary['publication'].get('staged')}。本轮重建没有发布（退出码 1）")
    total = write_ingest_summary(root, summaries, proxy_used=bool(cfg.proxy))
    log(f"[batch3] 逐单元清单：{export_manifests(root, state)}（{manifest_dir(root).as_posix()}/<source>.parquet）")
    log(f"[batch3] 汇总 {summary_path(root).as_posix()}：complete={total['complete']} / usable={total['usable']} / degraded={total['degraded']}")
    if degraded:
        log(f"[batch3] 免费渠道不可获得（弹性降级，对应列将记 NaN）：{degraded}")
    if refused:
        log(f"[batch3] 本轮重建没有发布的源：{refused}（上一版保留）——采集结果不能当作新版本使用")
    state.close()
    return 1 if incomplete or refused else 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except SealBreach as error:  # 登记的停止条件：封存断言失败，不落盘、保留诊断
        exit_code = fail(f"[batch3] 封存断言失败，已停止：{error}", code=2)
    raise SystemExit(exit_code)
