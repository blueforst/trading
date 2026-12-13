#!/usr/bin/env python
"""运行阶段九 / 阶段十独立 AI 线的一组模型（B1 / B2 / B3 / N1 / N2 / N3，docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 2 ~ 4 节；
阶段十 Round 1.5 见 docs/PHASE10_AI_R15_SPEC.md）。

只读本地 `data/panel/`（零新下载）。一份配置 = 一组模型：固定 3 个种子 [42, 1024, 2026] 各做 12 折严格 Purged 滚动训练并
拼接样本外预测，再用同一套成本感知滞后死区交易映射做 5 档成本的完整独立重放与 6 相位日频敏感性重放
（阶段十的 5 个映射开关默认关闭，只在 `configs/indep_ai/p10_ai_*.yaml` 里开启）。
全部常数只来自配置文件（规格书锁定的值），本脚本不提供任何调参入口；每组正式实验只跑一次。

产物分两处：
* `outputs/<run_id>/`（不入库）：各折样本外预测、基准档账本与成交明细、TCN 权重 `*.pt`；
* `reports/indep_ai/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

用法：
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_b1_ridge.yaml --run-id p9_ai_b1_ridge
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_n2_tcn100k.yaml --smoke-test
    # 阶段十 M_N2：六段配置与 outputs/p9_ai_n2_tcn100k 逐键一致、预测文件完整时复用其样本外预测（不重新训练）
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_m_n2_tcn100k.yaml --run-id p10_ai_m_n2_tcn100k --reuse-preds outputs/p9_ai_n2_tcn100k

退出码：流程跑完即为 0（研究结论见终端汇总、summary.json 与 scripts/compare_phase9.py / scripts/compare_phase10.py，
不与程序错误混淆）。`--reuse-preds` 校验不过时抛出异常（非零退出码），不会带着错误的预测继续跑。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.indep_ai.pipeline import MODEL_LABELS, run_indep_ai  # noqa: E402
from src.indep_ai.report import make_console  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立 AI 线：一组模型 × 3 个固定种子 × 12 折滚动训练 + 逐小时净仓位回放")
    parser.add_argument("--config", default="configs/indep_ai/p9_ai_b1_ridge.yaml", help="模型配置文件（configs/indep_ai/*.yaml）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为配置里的 run.name")
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument(
        "--reuse-preds", default=None, metavar="DIR",
        help="复用某次运行目录（如 outputs/p9_ai_n2_tcn100k）的样本外预测并跳过训练；data / universe / folds / window / model / seeds "
             "六段配置与源目录 config_snapshot.yaml 逐键不一致，或预测文件不完整时立即报错拒绝",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    print(f"模型：{MODEL_LABELS.get(str(cfg.get('model', {}).get('kind')), cfg.get('model', {}).get('kind'))}")
    run_indep_ai(
        cfg, smoke=args.smoke_test, save=not args.no_save, run_id=args.run_id, console=make_console(), write_report=not args.no_reports,
        reuse_preds=args.reuse_preds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
