#!/usr/bin/env python
"""运行阶段九 / 阶段十 / 阶段十一独立 AI 线的一组模型（B1 / B2 / B3 / N1 / N2 / N3，docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 2 ~ 4 节；
阶段十 Round 1.5 见 docs/PHASE10_AI_R15_SPEC.md；阶段十一双路归因见 docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md）。

只读本地 `data/panel/`（零新下载）。一份配置 = 一组模型：固定 3 个种子 [42, 1024, 2026] 各做 12 折严格 Purged 滚动训练并
拼接样本外预测，再用同一套成本感知滞后死区交易映射做 5 档成本的完整独立重放与 6 相位日频敏感性重放
（阶段十的 5 个映射开关与阶段十一的 2 个开关都默认关闭，只在各自的配置里开启）。
全部常数只来自配置文件（规格书锁定的值），本脚本不提供任何调参入口；每组正式实验只跑一次。

阶段十一的两个默认关闭的开关（`configs/indep_ai/p11_ai_*.yaml`）：
* `trading.funding_filter_24h_cap`：开仓决策时点之前 24h 的方向资金费负担越过阈值时空仓新开被拦截、反手降级为只平旧仓；
* `run.ensemble_groups`：把 `run.seeds` 分成互不重叠的几组，各组把**原始预测**等权平均后再去均值、进状态机，每组一条账本。

`--read-only-diagnostics` 另算三项只读诊断（不改任何交易）：基准档持仓段按历史 24h 方向资金费负担分桶的归因、
TCN 逐折训练损失、以及资金费过滤开启时逐笔反事实的过滤专项对账。

产物分两处：
* `outputs/<run_id>/`（不入库）：各折样本外预测、基准档账本与成交明细、TCN 权重 `*.pt`、只读诊断的持仓段明细；
* `reports/indep_ai/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。

用法：
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_b1_ridge.yaml --run-id p9_ai_b1_ridge
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p9_ai_n2_tcn100k.yaml --smoke-test
    # 阶段十 M_N2：六段配置与 outputs/p9_ai_n2_tcn100k 逐键一致、预测文件完整时复用其样本外预测（不重新训练）
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_m_n2_tcn100k.yaml --run-id p10_ai_m_n2_tcn100k --reuse-preds outputs/p9_ai_n2_tcn100k
    # 阶段十一 2×2：A0 复用 R_B2 的 3 个种子预测并带只读诊断；A1 另外复用新增 6 个种子（逗号分隔，并集必须恰好覆盖 run.seeds），
    # 按 3 组做原始预测等权集成；四格都带只读附录的强制空仓重放（窗口只来自这条命令行，不写进任何配置）
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_a0_rb2_ctrl.yaml \
        --reuse-preds outputs/p10_ai_r_b2_lgbm --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p11_ai_a1_rb2_ens.yaml \
        --reuse-preds outputs/p10_ai_r_b2_lgbm,outputs/p11_ai_rb2_seeds_ext --read-only-diagnostics --flat-window-replay 2026-08-19/2026-08-22
    # 阶段十一 R_N2 的附录重放：阶段十的入库运行没有这份只读产物，用它自己的配置与预测另跑一份只读诊断（不写 reports/）
    uv run python scripts/run_phase9_indep_ai.py --config configs/indep_ai/p10_ai_r_n2_tcn100k.yaml --run-id p11_diag_r_n2_appendix \
        --reuse-preds outputs/p10_ai_r_n2_tcn100k --flat-window-replay 2026-08-19/2026-08-22 --no-reports

退出码：流程跑完即为 0（研究结论见终端汇总、summary.json 与 scripts/compare_phase9.py / scripts/compare_phase10.py /
scripts/compare_phase11.py，不与程序错误混淆）。`--reuse-preds` 校验不过时抛出异常（非零退出码），不会带着错误的预测继续跑。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.indep_ai.pipeline import MODEL_LABELS, parse_flat_windows, run_indep_ai  # noqa: E402
from src.indep_ai.report import make_console  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立 AI 线：一组模型 × 固定种子 × 12 折滚动训练 + 逐小时净仓位回放")
    parser.add_argument("--config", default="configs/indep_ai/p9_ai_b1_ridge.yaml", help="模型配置文件（configs/indep_ai/*.yaml）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为配置里的 run.name")
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-reports", action="store_true", help="只写 outputs/，不写 reports/")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    parser.add_argument(
        "--reuse-preds", default=None, metavar="DIR[,DIR...]",
        help="复用一个或多个运行目录（如 outputs/p9_ai_n2_tcn100k；多个目录用逗号分隔）的样本外预测并跳过训练；每个源目录的 "
             "data / universe / folds / window / model / seeds 六段配置与其 config_snapshot.yaml 逐键一致、预测文件完整，且全部源目录的种子"
             "取并集后恰好覆盖 run.seeds，任何一项不满足立即报错拒绝",
    )
    parser.add_argument(
        "--reuse-alt", action="store_true",
        help="阶段二十二 P1：与 --reuse-preds 的单源组级复用一起用，改读源目录的 predictions_alt_<组>.parquet（并行选轮检查点的组级预测）；"
             "不新增配置键、不改配置快照，汇总登记 reused_alt",
    )
    parser.add_argument(
        "--blend-preds", default=None, metavar="DIR_A,DIR_B",
        help="阶段二十三 Track 2：恰好两个源运行目录（如 outputs/p23_lgbm_base_v2,outputs/p23_mlp_base_v2；逗号分隔，左 A / 右 B）的组级预测 "
             "predictions_<组>.parquet 在每个决策时点的截面上各做 Z-score 后 50 / 50 融合，不训练；两个源的面板 / 币池 / 切分 / 窗口 / 种子 "
             "必须与当前配置逐键一致（模型与 Batch 2 特征组允许不同），预测文件过与 --reuse-preds 相同的完整性校验；融合后的预测随本场落盘",
    )
    parser.add_argument(
        "--read-only-diagnostics", action="store_true",
        help="另算只读诊断（不改任何交易）：基准档持仓段按历史 24h 方向资金费负担分桶的损益归因、TCN 逐折训练损失、"
             "资金费过滤开启时逐笔反事实的过滤专项对账",
    )
    parser.add_argument(
        "--flat-window-replay", default=None, metavar="起日/止日[,起日/止日...]",
        help="只读附录（规格书 4.3.4 的「完整重放」）：给定自然日窗口（含止日，如 2026-08-19/2026-08-22）内强制空仓后，"
             "用同一份样本外预测在 0.08% 与 0.10% 两档各完整重放一遍，结果单列在汇总里；窗口不进入任何配置、策略规则或正式计分",
    )
    parser.add_argument(
        "--workers", type=int, default=1, metavar="N",
        help="阶段二十一 P0：有训练时把 run.seeds 按原顺序切成 N 段（至多种子数），每段交给一个子进程并行（Windows spawn；"
             "子进程只读重建样本后调用同一个逐种子函数，结果按原始种子顺序合并，逐位不变；默认 1 = 原有单进程循环）。"
             "不新增配置键、不改配置快照；--reuse-preds 复用预测或只有 1 个种子时不生效",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    print(f"模型：{MODEL_LABELS.get(str(cfg.get('model', {}).get('kind')), cfg.get('model', {}).get('kind'))}")
    run_indep_ai(
        cfg, smoke=args.smoke_test, save=not args.no_save, run_id=args.run_id, console=make_console(), write_report=not args.no_reports,
        reuse_preds=args.reuse_preds, read_only=args.read_only_diagnostics,
        flat_windows=parse_flat_windows(args.flat_window_replay) if args.flat_window_replay else (), workers=args.workers,
        reuse_alt=args.reuse_alt, blend_preds=args.blend_preds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
