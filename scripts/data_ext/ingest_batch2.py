#!/usr/bin/env python
"""Phase 22-A · Batch 2 免费正交数据源采集：四个源落盘到 ``data_ext/batch2/``（docs/PHASE22A_REGISTER.md 第 3 节）。

用法：
    uv run python scripts/data_ext/ingest_batch2.py --smoke-test                    # 离线冒烟（mock，零外网请求），只写 outputs/_p22a_smoke/
    uv run python scripts/data_ext/ingest_batch2.py --proxy http://127.0.0.1:7897   # 正式采集：四个源（断点续传）
    uv run python scripts/data_ext/ingest_batch2.py --sources premium               # 只跑归档源（data.binance.vision 直连即可）
    uv run python scripts/data_ext/ingest_batch2.py --sources coinbase defillama deribit --proxy http://127.0.0.1:7897
    uv run python scripts/data_ext/ingest_batch2.py --sources premium --verify-checksums   # 联网核对：重新取 .CHECKSUM 比对并补记 checksum_verified（会写状态表 / 汇总 / 清单）
    uv run python scripts/data_ext/ingest_batch2.py --sources premium coinbase --check-raw  # 只读核对原始文件：不证明正式版本（退出码 0 健康 / 1 不符 / 3 缺证）
    uv run python scripts/data_ext/ingest_batch2.py --sources coinbase --check-publication  # 只读核对正式目录是不是一份验证过的完整版本（退出码 0 是 / 3 不是）
    uv run python scripts/data_ext/ingest_batch2.py --sources coinbase --recover-publication  # 显式恢复：把中断的发布收尾（先验证唯一完整副本、再原子改名；不删除任何目录）
    uv run python scripts/data_ext/ingest_batch2.py --sources coinbase --cleanup-publication  # 显式清理：正式目录是验证过的完整版本时，删掉暂存区里用不到的目录；否则一个都不删
* 源 1（premiumIndexKlines）的标的清单来自开发面板 ``outputs/p13a_dev_panels/panel``（``--panel-dir``，只读），经 Batch 1 的标的注册表
  （``--registry``，默认 ``<data_ext 根>/binance/_manifest/symbols.parquet``）映射成归档目录名；只拉面板里出现过的 (标的, 自然月)。
* 本机直连 Coinbase / Deribit 不通（WinError 10051），三个 REST 源需要 ``--proxy``；归档源沿用 ``configs/data_ext.yaml`` 的网络设置。
* 断点续传：中断后原命令重跑只补状态不是 ``ok`` / ``missing`` 的单元；长表每次从原始快照整体重建。
* 发布（Phase 22-FIX 返工 02）：重建先写独立暂存目录 ``_staging/<dataset>/``，逐文件行数盖住上一版的成功范围才带发布日志
  （``_publish/<dataset>.json``）两次改名切换到正式目录；补取失败、覆盖缩减时不发布，上一版原样保留，重建结果留在 ``_staging/<dataset>/refused-*``。
  发布中断后，下一次采集该源之前先按日志恢复（也可以显式运行 ``--recover-publication``）；**读回自己不修复、不删除**——正式目录不是
  一份完整的版本时直接拒绝并列出候选副本。恢复只做「先验证唯一完整的副本、再原子改名」，旧版 / 中断 / 被拒绝的暂存目录都留着，
  由 ``--cleanup-publication`` 显式清理（返工复验 A）。
* 发布前按每个源的实际唯一键核对历史覆盖（返工复验 B）：上一版已有的键（溢价：标的 × 分区内时间戳；分页源：标的 / 币种 × 时间戳；
  独立快照：日期）新版本一个都不能少——行数不减也挡不住「补回另一页、旧页消失」；丢键同样不发布（``history_lost``）。
* ``--check-raw``（Phase 22-FIX 返工 01）：状态库连 ``-wal`` 一起复制到临时副本再读，不在原库上开连接；库不在、核对 0 项、计划与
  状态库 / 清单 / 汇总对不上、清单的键集合或逐键字段与状态库不同、计划里还有失败未解的单元（真实无归档 ``missing`` 不算）、上次发布
  未完成，一律记缺证并退出码 3，不输出健康。它只证明原始文件与登记一致，**不证明正式版本**。
* 发布证据（Phase 22-FIX 第三轮独立验收）：发布日志在改名之前登记新旧两版每个 Parquet 的大小 / SHA-256 / 行数 / 唯一键摘要，恢复、清理与
  提交后的自动删除都只认这份证据（大小相同而内容不同的改动认得出来）；没有日志可循时（返工之前落的盘）读回闸门比「正式目录 vs 状态库
  登记的成功范围」（只读元数据），恢复旧版副本与清理前的核验比「可信原始页应当落成的内容」。每个源一把发布锁：另一个进程在重建 / 切换 /
  恢复 / 清理时拿不到锁，本进程一个目录都不动。显式清理要过三道（拿得到锁、没有停在半途或读不出的日志、正式目录是验证过的完整版本），
  过不了就一个都不删、退出码 3。
* 四个判断分开记（汇总逐源 ``raw_valid`` / ``plan_complete`` / ``published`` / ``researchable``）：原始文件有效、下载计划完成、这一批已发布、
  当前可研究不是一回事。重建被拒（覆盖缩减 / 丢键）时上一版保留、采集退出码 1、汇总顶层 ``usable`` 为 False——自动化凭退出码就知道
  新结果不能用；要用正式版本，下游另行强制调用 ``--check-publication``（``--check-raw`` 只管原始文件）。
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
    DATASET_OF, SOURCES, SMOKE_DIR, INGESTORS, IngestSettings, SealBreach, StateStore, batch2_root,
    export_manifests, make_batch2_client, manifest_dir, plan_units,
    run_smoke, state_path,
    summary_path, verify_premium_checksums, write_ingest_summary, check_publication_cli, check_raw_cli, cleanup_publication, publication_state,
    recover_publication,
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify-checksums", action="store_true",
        help="联网核对（只对 --sources premium 生效）：对已 ok 的归档逐个重新取桶里的 .CHECKSUM 与状态表里的 sha256 比对，一致的补记 checksum_verified；"
             "不下载、不重建；注意它会写盘（状态表、汇总与逐单元清单）",
    )
    mode.add_argument(
        "--check-raw", action="store_true",
        help="只读核对：对状态为 ok 的每个采集单元核验原始文件还在、大小与 SHA-256 都与状态表登记的一致；不联网、不下载、不写日志、不建库、"
             "不导清单，原盘上不新建或改写任何文件。退出码 0 = 全部健康，1 = 核验出不符，3 = 缺证（状态库不在 / 核对 0 项 / 计划与记录对不上 / "
             "清单与状态库不符 / 计划里还有失败未解的单元 / 上次发布未完成）",
    )
    mode.add_argument(
        "--recover-publication", action="store_true",
        help="显式恢复：按发布日志把中断的发布收尾——先验证唯一完整的副本（逐文件内容与发布日志登记的证据相同；没有日志可循时与可信原始页应当落成的"
             "内容相同）、再原子改名；不联网、不下载、不重建、不删除任何目录（旧版 / 中断 / 被拒绝的暂存目录留给 --cleanup-publication）。"
             "判不出、证据不全、另一个进程正持有发布锁时不动任何目录、退出码 3",
    )
    mode.add_argument(
        "--cleanup-publication", action="store_true",
        help="显式清理：只在①拿得到发布锁（没有别的进程在重建 / 切换 / 恢复）、②没有停在半途或读不出的发布日志、③正式目录是一份验证过的完整版本"
             "（与发布日志登记的当前版本逐文件内容相同，或与可信原始页应当落成的内容逐分区相同）时，才删掉暂存区里用不到的旧版 / 中断 / 被拒绝的暂存 /"
             "挪开的损坏目录；其余情形一个都不删、退出码 3。删不掉的不记「已移除」。不联网、不下载、不重建",
    )
    mode.add_argument(
        "--check-publication", action="store_true",
        help="只读核对（内容级）：正式目录是不是一份验证过的完整版本——供下游在 --check-raw 之外强制调用（--check-raw 只管原始文件，不证明正式版本）。"
             "不联网、不新建、不改写任何文件。退出码 0 = 是；3 = 不是 / 缺证 / 发布停在半途 / 另一个进程正在发布",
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
    registry = Path(args.registry) if args.registry else cfg.manifest_dir / "symbols.parquet"
    if args.check_raw:  # 只读核对原始文件（阶段二十二-FIX 返工 01）：在建日志、建状态库、迁移表结构之前就分流
        _, code = check_raw_cli(cfg, args.sources, panel_dir=_ROOT / args.panel_dir, registry=registry)
        return code
    if args.check_publication:  # 只读核对正式目录（第三轮独立验收）：同样在建日志、建状态库之前分流
        _, code = check_publication_cli(cfg, args.sources)
        return code
    if args.recover_publication or args.cleanup_publication:  # 显式恢复 / 清理（返工复验 A）：不联网，同样在建日志、建状态库之前分流
        code = 0
        for source in args.sources:
            dataset, lines, action = DATASET_OF[source], [], "恢复" if args.recover_publication else "清理"
            try:
                outcome = (recover_publication if args.recover_publication else cleanup_publication)(root, dataset, log=lines.append)
            except (RuntimeError, OSError) as error:  # 判不出 / 证据不全 / 发布锁被另一个进程持有：不动任何目录，如实报告、非零退出
                outcome, lines = None, [*lines, f"[publish] {dataset}：{action}没有做——{type(error).__name__}: {error}"]
            state = publication_state(root, dataset)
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

    log = Log(root / "_logs" / "ingest_batch2.log")
    describe(cfg, log)
    log(f"[batch2] root={root.as_posix()} sources={args.sources}")
    client, state = make_batch2_client(cfg), StateStore(state_path(root))
    settings = IngestSettings(workers=cfg.workers, min_free_gb=cfg.min_free_gb, min_free_frac=cfg.min_free_frac, log=log)
    summaries: dict[str, dict] = {}
    incomplete, verify_bad, refused = False, False, []
    for source in args.sources:
        units = plan_units(source, panel_dir=_ROOT / args.panel_dir, registry=registry)
        if args.verify_checksums:  # 联网核对：不下载、不重建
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
        try:
            summary = INGESTORS[source](client, state, root, units, settings)
        except RuntimeError as error:  # 发布中断判不出 / 证据不全 / 发布锁被另一个进程持有：不重建、不切换，如实报告
            log(f"[{source}] 重建 / 发布没有做——{type(error).__name__}: {error}")
            state.close()
            return 1
        summaries[source] = summary
        incomplete = incomplete or not summary["plan_complete"]
        refused = refused + ([] if summary["published"] else [source])
        log(f"[{source}] {summary['status']}：ok {summary['n_ok']} / missing {summary['n_missing']} / failed {summary['n_failed']}，"
            f"行数 {summary['n_rows']}，{summary['first']} ~ {summary['last']}，Parquet {summary['parquet_bytes'] / 1024 ** 2:.1f} MiB")
        log(f"[{source}] 四个判断：原始文件有效 {summary['raw_valid']} / 下载计划完成 {summary['plan_complete']} / 这一轮已发布 {summary['published']} / "
            f"正式目录当前可研究 {summary['researchable']}")
        for error in summary["errors"][:5]:
            log(f"[{source}] 失败示例 {error['key']}: {error['error']}")
        if summary["publication"].get("kept_previous"):
            log(f"[{source}] 上一版保留（{summary['publication']['reason']}）：{summary['publication'].get('shrunk') or ''}"
                f"{summary['publication'].get('lost_keys') or ''}；重建结果留在 {summary['publication'].get('staged')}。"
                f"本轮重建没有发布：采集结果不能当作新版本使用（退出码 1）")
    total = write_ingest_summary(root, summaries, proxy_used=bool(cfg.proxy))
    log(f"[batch2] 逐单元清单：{export_manifests(root, state)}（{manifest_dir(root).as_posix()}/<source>.parquet）")
    log(f"[batch2] 汇总 {summary_path(root).as_posix()}：complete={total['complete']}（下载，batch2/ 下四类源）/ "
        f"usable={total['usable']}（四类源都已发布且正式目录可研究）")
    if refused:
        log(f"[batch2] 本轮重建没有发布的源：{refused}（上一版保留）——采集结果不能当作新版本使用")
    state.close()
    return 1 if incomplete or verify_bad or refused else 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except SealBreach as error:  # 登记的停止条件：封存断言失败，不落盘、保留诊断
        exit_code = fail(f"[batch2] 封存断言失败，已停止：{error}", code=2)
    raise SystemExit(exit_code)
