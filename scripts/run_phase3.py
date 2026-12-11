#!/usr/bin/env python
"""一键运行阶段三 Crypto-STF 时空多任务模型（docs/PHASE3_STF_SPEC.md）：

面板 + 宏观日线 → 内存常驻数据集 → 逐折（可选 Stage 1 全市场 Masked Patch 预训练 → Stage 2 多任务训练）→ 测试窗推理
→ 锁定裁判层（Top-K 多空 + 信号 EMA + 资金费率账本 + 四档成本压力测试）→ 报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：全部明细——配置快照、样本外预测、逐期账本、四档成本净值、持仓、分层、压力测试、
  逐折训练概况，以及 `checkpoints/fold_XX.pt`（每折最优权重）与 `fold_oos/`（每折样本外预测）；
* `reports/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

模型与训练超参只来自配置文件，本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase3.py --config configs/p3_stf_s2_only.yaml --run-id p3_stf_s2_only
    uv run python scripts/run_phase3.py --config configs/p3_stf_pretrain_s1s2.yaml --run-id p3_stf_pretrain_s1s2
    uv run python scripts/run_phase3.py --config configs/p3_stf_pretrain_s1s2.yaml --run-id p3_stf_pretrain_s1s2 --resume   # 中断后续训
    uv run python scripts/run_phase3.py --smoke-test                    # 合成面板 20 币、T=64、2 轮、2 折（不读本地数据）
    uv run python scripts/run_phase3.py --config configs/p35_stf_pnl_guarded.yaml --run-id p35_stf_pnl_guarded \\
        --reuse-predictions outputs/p35_stf_pnl_loss                    # 复用另一次运行的样本外预测，只重跑裁判层与报告

退出码：流程跑完即为 0（验收门槛是否达标见终端汇总与 summary.json，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.phase3 import run_phase3  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段三 Crypto-STF 时空多任务模型（季度扩展滚动 12 折，含资金费率与成本的裁判层账本）"
    )
    parser.add_argument("--config", default="configs/p3_stf_s2_only.yaml", help="项目配置文件")
    parser.add_argument(
        "--offset-hours", type=int, nargs="+", default=None,
        help="评估相位（小时），覆盖配置；可给多个，如 `--offset-hours 0 12`",
    )
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板与合成宏观数据跑通全流程（不读取本地数据）")
    parser.add_argument("--resume", action="store_true", help="续训：指纹一致的已完成折读回检查点与样本外预测，不重新训练")
    parser.add_argument(
        "--reuse-predictions", default=None, metavar="DIR",
        help="复用另一次运行的样本外预测（它的 outputs/<run_id>/ 目录）：指纹须与当前配置一致（只有 judge.portfolio / judge.cost "
             "可以不同），只重跑裁判层回测与报告，不训练",
    )
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0（默认 auto：有 CUDA 就用 GPU）")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    args = parser.parse_args(argv)

    run_phase3(
        load_config(args.config),
        offsets=args.offset_hours,
        run_id=args.run_id,
        smoke=args.smoke_test,
        save=not args.no_save,
        resume=args.resume,
        device=args.device,
        reuse_predictions=args.reuse_predictions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
