#!/usr/bin/env python
"""【离线千 U 实盘级只读模拟盘 v2 · 阶段三十四 Track 3】命令行入口（docs/PHASE34_REGISTER.md 口径 K34-6）。

三种模式（全部离线、零外网请求、零读写 ``outputs/paper_*`` 与 ``reports/paper/``）::

    --smoke-test      合成行情端到端闭环：config_snapshot.yaml → freeze_v2 → replay → ledger_v2.jsonl（哈希链入账）→ verify_chain → status_v2.{json,md}
    --replay-booked   只读重放已入账的小时：按账本绑定的冻结清单与配置快照重建、重新回放同样多个小时并逐条比对哈希；零追加
    --verify-chain    只校验哈希链与绑定（清单哈希 / 快照哈希 / 腿集合）

用法::

    uv run python scripts/run_paper_v2.py --config configs/paper_v2/q_v3_perp_k1000.yaml --smoke-test --workspace outputs/_paper_v2/q_v3_perp_k1000
    uv run python scripts/run_paper_v2.py --config configs/paper_v2/q_v3_perp_k1000.yaml --replay-booked --workspace ...
    uv run python scripts/run_paper_v2.py --config configs/paper_v2/q_v3_perp_k1000.yaml --verify-chain --workspace ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.paper_v2 import config_v2 as cf  # noqa: E402
from src.paper_v2 import runner_v2 as runner  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--replay-booked", action="store_true")
    mode.add_argument("--verify-chain", action="store_true")
    parser.add_argument("--workspace", type=Path, default=None, help="账本工作区（缺省取配置 run.workspace；不得落在 outputs/paper* 或 reports/paper 下）")
    parser.add_argument("--hours", type=int, default=None, help="--smoke-test：只回放前 N 小时（缺省整段冒烟样本外窗口）")
    args = parser.parse_args(argv)
    cfg = cf.load_yaml_v2(args.config)
    if args.smoke_test:
        result = runner.run_smoke(cfg, args.workspace, n_hours=args.hours)
        status = result["status"]
        print(f"[smoke] {cfg.name}：腿 {', '.join(cfg.legs_enabled)}；{result['n_hours']} 小时入账（新增 {result['booked']['n_appended']}）；"
              f"恒等式最大误差 {status['identity_max_abs_error']:.2e}；期末权益 A {status['accounts']['A_taker_0.08_discrete']['equity_last']:.2f} / "
              f"B {status['accounts']['B_vip0_0.02_touch_discrete']['equity_last']:.2f}；Maker 成交率 B {status['maker_fill_rate_b']}")
        print(f"[smoke] 冻结清单 {result['frozen']['manifest_sha256'][:16]}（{result['frozen']['model_kind']}：{', '.join(result['frozen']['members'])}）；链尾 {status['last_hash'][:16]}")
        print(f"[smoke] 工作区 {result['workspace']}")
        return 0
    if args.replay_booked:
        result = runner.replay_booked(cfg, args.workspace)
        print(f"[replay-booked] {result['n_booked']} 条已入账记录全部逐位复现（{result['n_matched']} 条哈希一致，零追加）；链尾 {result['last_hash'][:16]}")
        return 0
    result = runner.verify_chain(cfg, args.workspace)
    print(f"[verify-chain] {result['n_records']} 条记录哈希链与绑定全部通过；链尾 {result['last_hash'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
