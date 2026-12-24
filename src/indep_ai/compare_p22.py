"""【独立 AI 线 · 阶段二十二】横向对比与实验报告（只读；docs/PHASE22_REGISTER.md 第 6 ~ 7 节）。

只读已落盘的产物：78 个格的入库汇总与配置快照（``reports/indep_ai/phase22_execution_stability/runs/<格>/``）、A 路径连续数量与 P1 的入库汇总
（``p21_g03_f03_db06`` / ``p20_t2_db06`` / ``p21_g03_f03`` / ``p22_r1_six`` / ``p22_r2_six``）、Phase 19 的 P0 重放汇总（新基线 G2-0 与 ``C0-seq``
的冻结预测在 P0 回测器上的重放）、已登记的正式参照 G2-0（``p13a_base``）、P0-A 的分歧诊断（``p0a_divergence.json``）、各格基准档的本地账本 /
成交明细（防空仓清单，读前与入库汇总交叉核对）、``T3_ASVOL`` 的本地逐日净值（相关性，读前交叉核对）与 21 折开发池的全部入库汇总（DSR 试验池，
经 ``dsr`` 模块的快照认定规则）。不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错（登记第 6.5 节的停止条件）。

首页四问（任务书）：① 种子差异主要在哪一步被放大；② 统一账户分批执行扣费后改善了多少；③ 1,000 U 实际有多少订单受阻、哪些仍仅是估算；
④ 多时点奖励与选轮各自带来什么增量。
配对统计沿用登记第 6.2 节：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间（与阶段十八 ~ 二十一同一引擎）。G2 六项核心门槛两套参照并列
（正式参照 = ``p13a_base`` 入库汇总；新基线 = ``p18_or_g2_0`` 在 P0 回测器上的重放）。
"""
from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import DEV_SEALED_FROM
from ..judge import metrics as mt
from . import cells as ce
from . import compare_p19 as c19
from . import compare_p20 as c20
from . import compare_p21 as c21
from . import compare_p9 as c9
from . import dsr
from . import eval_common as ec
from . import pipeline as ai

STAGE = "阶段二十二 千 U 永续合约执行与 AI 稳定性修复 · 横向对比"
OUT_DIR = "reports/indep_ai/phase22_execution_stability"
RUNS_DIR = f"{OUT_DIR}/runs"
REPORT = "comparison"
P0A_REPORT = "p0a_divergence"
BASE_TAG: str = c20.BASE_TAG
BOOT: dict[str, Any] = dict(c20.BOOT)
RECENT: str = c20.RECENT
RECENT_START, RECENT_END = c20.RECENT_START, c20.RECENT_END
LEVEL_TAGS: tuple[str, ...] = c20.LEVEL_TAGS
TURNOVER_CAP = float(ec.G2_PROMOTION["turnover_max"])
DSR_PASS = float(dsr.DSR_PASS)
PHASE_FLOOR_TARGET = 0.90  # 6 相位下限的观察目标（只观察、不进判定）
FOLD_MONTHS = 3  # 登记的切分：每折 3 个自然月，21 折精确铺满 2021-03 ~ 2026-05
IDENTITY_TOL = 1e-9  # 账务恒等式（按资金档归一）的上限（登记第 6.4 节）
DEV_DAYS = (ec.DEV_END_DATE - date.fromisoformat(c9.P13_DEV_START)).days + 1  # 开发验证窗的日历天数：1,918
DEV_CALENDAR: tuple[str, ...] = tuple((date.fromisoformat(c9.P13_DEV_START) + timedelta(days=offset)).isoformat() for offset in range(DEV_DAYS))
COMPOUND_TOL = 1e-9  # 日收益复利与入库总收益的容差（逐日连乘的舍入误差实测在 1e-14 量级）
EQUIVALENT_TOL = 1e-12  # 最小名义 / 资金档相同的两个受限格（同一情景）基准档日收益的最大绝对差
# 全部格显式沿用的统一 P0 执行开关里落在回测规则上的三个（第四个 short_slope_fixed 在训练参数里）
P0_SWITCHES: tuple[str, ...] = ("deadband_post_scale", "order_risk_review", "order_review_conservative")

# 格清单（docs/phase22_matrix.yaml 的机器可读登记；:func:`check_inputs` 核对两者逐项相同）
PHASES: tuple[int, ...] = (0, 4, 8, 12, 16, 20)  # B：六时点等权风险预算
N_PHASES = len(PHASES)
RESIZE_FRACTION = 0.5  # D：部分调仓的比例
CAPITALS: tuple[float, ...] = (1000.0, 2000.0, 3000.0)  # 资金档（USDT）；1,000 是主账户
MIN_NOTIONALS: tuple[float, ...] = (5.0, 10.0)  # 假设最小开仓名义（USDT，全市场统一；人为压力假设）
MAIN_CAPITAL = 1000.0
# 风险预算不变（任务书：不得靠抬高风险预算补回收益）：目标总敞口上限 1×、单币 15%、净敞口上限 20%
CONTRACT_CAP, CONTRACT_SINGLE, CONTRACT_NET_CAP = 1.0, 0.15, 0.2
IDENTITY_CELL = "p22_a_g3f3_k1000_cont"  # 连续数量、1,000 U 的收益率不变核对格
N_REPLAY_CELLS = 78
N_GROUPS = 3  # 登记的集成组数（docs/phase22_matrix.yaml 的 groups：三个互斥种子组，组名 g1 ~ g3）
NINE_GROUP = "g9"  # C 路径：九份单种子预测平均成的一条账本
# 返工 07（数据与模型边界）——进入报告的每一份汇总先过两道：
#   * 来源可信 ``current_reports``：格的落盘状态必须是 completed（完成标记 ``sealed``，或与随代码入库的历史产物清单逐件相同的 ``legacy``），
#     否则一个字节都不读（:func:`load_cells`）；入库运行的汇总由 Gate 1 记录的「消费时工作区干净」保证与提交逐字节相同；
#   * 内容自洽：集成组与成本档的期望来自登记矩阵与模块常数、实际集合逐一相同（``drop_group``）；日收益与日期一对一（``trailing_zero``）；
#     每一档登记的指标由该档的日收益重算、与入库登记逐项相同，缺必需指标即拒绝（``fake_sharpe``；返工复验 D 起不再只核基准档）。
METRIC_TOL = 1e-9  # 日收益重算的指标与入库登记的最大绝对差（入库与重算出自同一裁判层公式时实测为 0）
RECOMPUTED: tuple[str, ...] = ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "win_rate")  # performance_metrics 里能由日收益重算的指标
# 返工复验 D：带日收益序列的**每一个**成本档都重算展示指标（此前只核基准档）。入库汇总里的档必须登记这些指标、缺一项即拒绝，不再「没有就跳过」；
# Phase 19 P0 重放的紧凑结构（档里只有平铺标量）只有 replay_view 展示的、能由日收益重算的那几个
REQUIRED_METRICS: tuple[str, ...] = (*RECOMPUTED, "total_return")
REPLAY_REQUIRED: tuple[str, ...] = ("sharpe", "total_return", "ann_return", "ann_vol", "max_drawdown")

# 入库运行（代码 → run_id）：A 路径连续数量的两条对象与 P1 的三场
# （R0 = 骨架 p21_g03_f03 的训练结果；R1 = 六时点交易项那一场训练在 db03 档的评估；R2 = 同一场训练的并行选轮检查点在 db03 档的评估）
LANDED: dict[str, str] = {
    "G3F3-db06": "p21_g03_f03_db06", "T2-db06": "p20_t2_db06", "R0": "p21_g03_f03", "R1-db03": "p22_r1_six", "R2-db03": "p22_r2_six",
}
P1_TRAINING = "p22_r1_six"  # R1 与 R2 出自同一场训练
P1_RUNS: tuple[str, ...] = ("R1-db03", "R2-db03")  # 落在 DSR 试验池扫描面上的两场（同一场训练的两个评估档）
TRAINED_RUNS: tuple[str, ...] = ("R0", "R1-db03")  # 有逐折训练登记的两场（R2 复用 R1 的检查点，没有自己的训练登记）
REF_RUNS: dict[str, str] = {"G2-0-new": "p18_or_g2_0", "C0-seq": "p16_c0_seq"}  # Phase 19 P0 重放里的参照
REGISTERED = "G2-0-registered"
REGISTERED_RUN = "p13a_base"
# 连续数量的格（代码 → 格）：B / C / D 三条路径、2 × 2 互换的两格与 P1 的两个 db06 复验格
CONTINUOUS: dict[str, str] = {
    "B-G3F3": "p22_b_g3f3", "B-T2": "p22_b_t2", "B-G2": "p22_b_g2", "C-G3F3": "p22_c_g3f3", "C-T2": "p22_c_t2", "D-G3F3": "p22_d_g3f3",
    "D-T2": "p22_d_t2", "G3F3-db06e4": "p22_x_g3f3_x4", "T2-db06e6": "p22_x_t2_x6", "R1-db06": "p22_r1_db06", "R2-db06": "p22_r2_db06",
}
CANDIDATES: tuple[str, ...] = ("B-G3F3", "B-T2", "B-G2", "C-G3F3", "C-T2", "D-G3F3", "D-T2", "R1-db03", "R1-db06", "R2-db03", "R2-db06")
SINGLE_LEDGER: tuple[str, ...] = ("C-G3F3", "C-T2")  # 只有一条账本：种子组极差记「不适用」，不记通过
TABLE_CODES: tuple[str, ...] = (REGISTERED, *REF_RUNS, "G3F3-db06", "T2-db06", "R0", *P1_RUNS, *CONTINUOUS)
# 对象 → 它在 A 路径连续数量上的参照代码（已入库结果或补充格，不重跑）；受限格所属的连续数量格：路径 → 对象 → 代码
OBJECT_A: dict[str, str] = {
    "G3F3-db06": "G3F3-db06", "T2-db06": "T2-db06", "G2-0-new": "G2-0-new", "G3F3-db06e4": "G3F3-db06e4", "T2-db06e6": "T2-db06e6", "R1-db06": "R1-db06",
    "R2-db06": "R2-db06",
}
PATH_CODE: dict[str, dict[str, str]] = {
    "B": {"G3F3-db06": "B-G3F3", "T2-db06": "B-T2", "G2-0-new": "B-G2"}, "C": {"G3F3-db06": "C-G3F3", "T2-db06": "C-T2"}, "D": {"G3F3-db06": "D-G3F3", "T2-db06": "D-T2"},
}
# 登记的主检验（第 6.2 节；全部 8 bp）。主检验 ②（1,000 U 历史规则完整时的受限 A − 连续 A）缺数据、本轮不执行，不在表里。
MAIN_1, MAIN_3, MAIN_4 = "① B−A（G3F3-db06，连续数量）", "③ R1−R0（db03）", "④ R2−R1（db03）"
MAIN_CONTRASTS: dict[str, dict[str, float]] = {
    MAIN_1: {"B-G3F3": 1.0, "G3F3-db06": -1.0}, MAIN_3: {"R1-db03": 1.0, "R0": -1.0}, MAIN_4: {"R2-db03": 1.0, "R1-db03": -1.0},
}
# 只作诊断的配对（第 6.2 节）：B − A 的另两个对象、C − A、D − A、B − D、2 × 2 的两格、R1 / R2 两个档位对新基线与现役路线 C0-seq
DIAGNOSTIC_CONTRASTS: dict[str, dict[str, float]] = {
    "B−A（T2-db06，连续数量）": {"B-T2": 1.0, "T2-db06": -1.0},
    "B−A（G2-0-new，连续数量）": {"B-G2": 1.0, "G2-0-new": -1.0},
    "C−A（G3F3-db06）": {"C-G3F3": 1.0, "G3F3-db06": -1.0},
    "C−A（T2-db06）": {"C-T2": 1.0, "T2-db06": -1.0},
    "D−A（G3F3-db06）": {"D-G3F3": 1.0, "G3F3-db06": -1.0},
    "D−A（T2-db06）": {"D-T2": 1.0, "T2-db06": -1.0},
    "B−D（G3F3-db06）": {"B-G3F3": 1.0, "D-G3F3": -1.0},
    "B−D（T2-db06）": {"B-T2": 1.0, "D-T2": -1.0},
    "2 × 2：G3F3-db06e4 − G3F3-db06（同一预测，exit 0.0006 → 0.0004）": {"G3F3-db06e4": 1.0, "G3F3-db06": -1.0},
    "2 × 2：T2-db06e6 − T2-db06（同一预测，exit 0.0004 → 0.0006）": {"T2-db06e6": 1.0, "T2-db06": -1.0},
    "R1-db06 − A（G3F3-db06）": {"R1-db06": 1.0, "G3F3-db06": -1.0},
    "R2-db06 − A（G3F3-db06）": {"R2-db06": 1.0, "G3F3-db06": -1.0},
    **{f"{code} − G2-0-new（db06）": {code: 1.0, "G2-0-new": -1.0} for code in ("R1-db06", "R2-db06")},
    **{f"{code} − G2-0-new（db03）": {code: 1.0, "G2-0-new": -1.0} for code in P1_RUNS},
    **{f"{code} − C0-seq（db06）": {code: 1.0, "C0-seq": -1.0} for code in ("R1-db06", "R2-db06")},
    **{f"{code} − C0-seq（db03）": {code: 1.0, "C0-seq": -1.0} for code in P1_RUNS},
}
# 受限格的受阻订单统计（基准档跨组中位数）：键 → summary["execution"][组] 里的路径
BLOCKED_KEYS: tuple[tuple[str, ...], ...] = (
    ("n_orders_requested",), ("requested_notional",), ("fills", "count"), ("rejected", "count"), ("rejected", "notional"), ("rejected", "share_of_requested"),
    ("rounded", "count"), ("rounded", "rounded_notional_lost"), ("blocked", "count"), ("post_fill", "reduce"), ("post_fill", "stuck"), ("post_fill", "infeasible"),
    ("post_fill", "cut_notional"), ("drift_differs",), ("residual", "hours"), ("residual", "episodes"), ("residual", "max_run_hours"), ("residual", "max_notional"),
    ("effective", "gross_mean"), ("effective", "abs_net_mean"),
)
# B 的子策略统计（基准档跨组中位数）：levels[档]["phase22c"]["phase_budget"] 里的键（名义与误差另按资金档归一 / 取最大）
BUDGET_KEYS: tuple[str, ...] = ("n_budget_netted_fills", "n_budget_internal_offset", "n_budget_account_reduces")
# P0-A 的对象 → 本报告的视图代码
P0A_VIEW: dict[str, str] = {"G3F3": "R0", "G3F3-db06": "G3F3-db06", "T2-db06": "T2-db06", "G2-0-new": "G2-0-new"}
ENTRY_STAGE = "分数过开仓门槛"
POOL_KEYS: tuple[str, ...] = ("n_runs", "n_raw", "n_eff", "sr_var_daily", "expected_max_sr")
POOL_UNTIL = "阶段二十二"  # 第七项的试验池只计本阶段及更早入库的运行：之后入库的运行不改变已入库报告的逐字节复现

P22_CAVEATS: tuple[str, ...] = (
    "① 两条参照：`vs_registered` = 已登记的正式参照 G2-0（`p13a_base` 入库汇总，旧死区旧规则），`vs_new_baseline` = 同回测器上的新基线 G2-0"
    "（Phase 19 `p0_replay.json` 里 `p18_or_g2_0` 的 P0 重放）；两套判定分歧时逐项列出，不切换参照。",
    "② 配对 Bootstrap：10 天循环区块 × 10,000 次 × 种子 20261215 × 90% 区间；各场各集成组基准档日收益对齐同一日历，同一次抽样所有场次与集成组共享日期，"
    "先各组重算指标再取跨组中位数之差。「稳定改善 / 稳定退步 / 证据不足」沿用阶段十八 ~ 二十一的登记口径，只描述、不进任何判定；"
    "`C`（一条账本）与单组格按单序列对三组中位数配对。",
    "③ 年化单边换手：G2 第 4 项用原初始净值口径（成交名义之和 ÷ 初始净值 ÷ 年数）；受限格的账本单位是 USDT，损益与恒等式按 1,000 / 2,000 / 3,000 归一，"
    "换手已按各自的初始权益归一。按成交前权益折算的换手另列在防空仓清单。",
    "④ 第七项观察门槛（Diagnostic Gate 7）只观察、不作一票否决：试验池 = `dsr.summarize_dev_trial_pool` 的 21 折开发池全部入库运行 × 集成组；"
    "本阶段只有 `p22_r1_six`（训练）与 `p22_r2_six`（并行选轮的 db03 评估，同一场训练）落在扫描面上，78 个零训练的执行重放格不在试验池里。"
    "修正口径把 `p22_r2_six` 的三条序列折算回同一场训练；扫描口径的其余重复（历史各阶段对同一份预测的多次重放）沿用试验池自己的 N_eff 折算，本报告不改它。",
    "⑤ 与 `T3_ASVOL` 的日收益相关性只在重叠窗（2023-12 ~ 2026-05）上计算：参照只认来源可核（入库配置快照登记的数据右端不晚于 2026-05-31）且物理止于"
    "开发窗的产物，读任何汇总 / 逐日净值之前先核验来源与物理时间边界；没有这样的产物时标「T3 相关性缺证（无合规开发窗产物）」并暂停依赖它的第 5 项"
    "判定，严禁从跨窗文件现切一段充当合规输入。开发验证窗按 AGENTS.md 第 6 节"
    "属于开发与内部验证池，本报告所有结论都只是开发期对照，不是未见样本外的证据；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）"
    "一个字节都没有读。",
    "⑥ 受限格的全部常数（最小名义 5 U / 10 U、只减仓豁免 / 不豁免）都是人为压力假设：数量步长、最小数量、保证金档位与过滤器的历史生效情况本阶段都没有"
    "历史参数（`qty_step` / `margin_rate` 为空 = 未模拟），名义校验价取撮合小时之前最后一根有效收盘价（按开盘价结论不同的决策点另报 `drift_differs`）；"
    "所以「1,000 U 实际有多少订单受阻」只是情景诊断，不是真实成交验收。主检验 ②（1,000 U 历史规则完整时的受限 A − 连续 A）缺数据、本轮不执行。"
    "最小名义 / 资金档相同的两个受限格是同一情景的两次独立落盘（第 2 节逐对列出，基准档日收益逐位相同），不当成两份独立证据。",
    "⑦ B（六时点组合账户）：每个子策略只动自己的 1/n 风险预算，到期子策略的数量乘 n、权益取账户权益后进入「子账户视图」，它的目标先过与 A 同一次"
    "限仓流水线（净敞口上限 → 波动缩放 → 总名义上限，都按它那份预算；波动缩放读合并账户的日权益），再把自己的指令与其余子策略的保留仓位、未成交建腿"
    "合成合并的有效账本交订单复核（含保守复核）：账户级上限乘相位数判定，只压各道指令超出受保护基线的新增（基线 = 其余子策略的保留仓位 + 自己不退出的"
    "旧仓位；子策略自己的平仓只平掉自己的那一份）。同一合约上各子策略的指令先内部净额、只对净额做一次外部成交与计费，必要减仓是账户级指令、按子持仓"
    "数量等比回分。成交种类按合并持仓的变化记：一个子策略在别的子策略已持有的合约上开仓或加仓，账户层面是同向加仓、记成 resize（只有其余子策略都空仓时"
    "才记 open），所以 B 的 resize 笔数不是状态机的调仓笔数。B 成交明细的 `weight` 列口径不统一：同一合约只有一张子策略指令时记该指令在子账户视图里的权重"
    "（= 账户权重 × 相位数），多张指令内部净额成交时记账户单位的权重；入库汇总与本文的数字都不读这一列。净敞口上限由复核保证；总名义上限只禁止新增——其余子策略的保留仓位随价格漂移造成的小幅超出由它们各自的下一个决策点收缩，"
    "小时末的总名义 / 权益也可能超过 1×（另报）。B 不做单相位重放（只给一个相位的 B 与 A 的单相位回放逐字节相同）。",
    "⑧ 逐子策略的已实现价格损益按各自的平均成本归因、手续费与资金费按子持仓的变动幅度分摊，只作登记：各子策略的已实现价格损益之和不等于账户的"
    "已实现价格损益（内部净额在子策略之间换手时成本基准不同），账务恒等式只在账户层面断言。",
    "⑨ 逐折表按登记的切分日历（每折 3 个自然月，从 2021-03-01 起 21 折）把基准档日收益切成 21 段，每段是三个集成组的净夏普中位数 [min, max]；"
    "执行档与全部风险预算（目标总敞口 1×、单币 15%、净敞口 20%）在全部格里与登记逐项核对。",
    "⑩ 防空仓清单（平均总敞口、持仓小时占比、最长空仓、按成交前权益折算的换手）读各格基准档的本地账本 / 成交明细（不入库），读前与入库汇总核对；"
    "本机没有这些明细时整段记缺失，不猜数。",
    "⑪ 输入的两道核验（返工 07）：格的落盘状态必须是 completed（完成标记，或与随代码入库的历史产物清单逐件相同）才读；集成组与成本档的期望来自登记矩阵、"
    "实际集合逐一相同；日收益与日期一对一；基准档的净夏普 / 年化收益 / 年化波动 / 最大回撤 / 索提诺 / 卡玛 / 胜率 / 总收益 / 天数由日收益按锁定裁判层公式重算，"
    "与入库登记逐项相同（容差 1e-9，实测逐位相同）。非基准档的指标与换手读入库登记（另由本地成交明细交叉核对），不重算。",
)

_summary = c20._summary


# --------------------------------------------------------------------------------------
# 读取与核对（登记第 6.5 节的停止条件）
# --------------------------------------------------------------------------------------
def _day(value: Any) -> str:
    return str(value)[:10]


def _yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少配置快照：{path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return document if isinstance(document, dict) else {}


def constrained_cells(matrix: Mapping[str, Any]) -> list[dict[str, Any]]:
    """全部受限格与收益率不变核对格的清单（登记顺序）：格、路径、对象、资金档、最小名义、是否不豁免，以及它在连续数量上的参照代码。"""
    out: list[dict[str, Any]] = []
    for cell in ce.all_cells(matrix):
        if cell.identity:
            out.append({"cell": cell.id, "path": cell.path, "object": cell.obj, "capital": cell.capital, "min_notional": None, "strict": False, "identity": True,
                        "reference": OBJECT_A[cell.obj]})
        elif cell.constrained:
            reference = OBJECT_A[cell.obj] if cell.path == "A" else PATH_CODE[cell.path][cell.obj]
            out.append({"cell": cell.id, "path": cell.path, "object": cell.obj, "capital": cell.capital, "min_notional": cell.min_notional, "strict": cell.strict,
                        "identity": False, "reference": reference})
    return out


def expected_groups(matrix: Mapping[str, Any], *, nine: bool = False) -> list[str]:
    """登记的集成组名（返工 07）：C 路径是一条九种子账本（``g9``），其余是格清单 ``groups`` 登记的三个互斥种子组 ``g1 ~ g3``。"""
    if nine:
        return [NINE_GROUP]
    if len(matrix["groups"]) != N_GROUPS:
        raise ValueError(f"格清单 {ce.MATRIX_PATH} 登记了 {len(matrix['groups'])} 个集成组，与对比模块登记的 {N_GROUPS} 个不一致")
    return [f"g{k}" for k in range(1, N_GROUPS + 1)]


def check_groups(label: str, actual: Sequence[Any], expected: Sequence[str]) -> None:
    """``drop_group``：集成组的实际集合必须与登记逐一相同（顺序也相同）——少一组、多一组或换名都会改变跨组中位数与排序。"""
    got = [str(group) for group in actual]
    if got != [str(group) for group in expected]:
        raise ValueError(f"drop_group：{label} 的集成组 {got} 不是登记的 {list(expected)}（少一组会改变跨组中位数与排序）")


def check_cost_tiers(label: str, cost: Mapping[str, Any], expected: Sequence[str]) -> None:
    """成本档的实际集合必须与登记逐一相同，基准档是登记的 :data:`BASE_TAG`。"""
    got, base = [str(tag) for tag in cost["levels"]], str(cost["base_tag"])
    if got != [str(tag) for tag in expected] or base != BASE_TAG:
        raise ValueError(f"{label} 的成本档 {got} / 基准档 {base} 不是登记的 {list(expected)} / {BASE_TAG}")


def cell_markers(root: Path, matrix: Mapping[str, Any]) -> dict[str, str]:
    """78 格的落盘标记（格 → ``sealed`` / ``legacy``）：任何一格不是 completed 即拒绝（``current_reports``），不读它的汇总。"""
    markers: dict[str, str] = {}
    for cell in ce.all_cells(matrix):
        state = ce.cell_state(root / RUNS_DIR / cell.id)
        if state["state"] == ce.STATE_MISSING:
            raise FileNotFoundError(f"current_reports：缺格 {cell.id}（落盘状态 missing），不是 {ce.STATE_COMPLETED}：不读取它的汇总")
        if state["state"] != ce.STATE_COMPLETED:
            raise ValueError(
                f"current_reports：格 {cell.id} 的落盘状态是 {state['state']}（{state['marker']}），不是 {ce.STATE_COMPLETED}：不读取它的汇总"
            )
        markers[cell.id] = str(state["marker"])
    return markers


def load_cells(root: Path, *, markers: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """78 个格的入库汇总（格 → ``summary.json``）；缺任何一格即报错。读任何一格之前先核落盘状态（返工 07，:func:`cell_markers`）：
    完成标记在且三件套与标记逐件相同（``sealed``），或与随代码入库的历史产物清单逐件相同（``legacy``）——未完成 / 落盘后被改过 /
    来源不明的格一个字节都不读。``markers`` 是调用方**刚刚**核过一遍的落盘标记（:func:`build_p22_report` 同一次装配里不再把 78 × 3 个文件
    重新哈希一遍）；没给就自己核。"""
    matrix = ce.load_matrix(root)
    if markers is None:
        cell_markers(root, matrix)
    cells: dict[str, dict[str, Any]] = {}
    for cell in ce.all_cells(matrix):
        summary = ec._read_summary(root / RUNS_DIR / cell.id / "summary.json")
        if str(summary.get("cell")) != cell.id:
            raise ValueError(f"{cell.id} 的汇总 cell 是 {summary.get('cell')!r}")
        cells[cell.id] = summary
    extra = sorted({path.name for path in (root / RUNS_DIR).iterdir() if path.is_dir()} - set(cells))
    if extra:
        raise FileNotFoundError(f"格目录里多出登记之外的格：{extra}")
    return cells


def _check_calendar(section: Mapping[str, Any], label: str) -> None:
    """一份快照的折日历与封存：每折 3 个自然月、21 折、2021-03-01 ~ 2026-05-31，数据右端封在 2026-05-31、sealed_from = 2026-06-01。"""
    folds, data = section.get("folds") or {}, section.get("data") or {}
    got = (int(folds.get("test_months") or 0), int(folds.get("n_folds") or 0), _day(folds.get("oos_start")), _day(folds.get("oos_end")))
    if got != (FOLD_MONTHS, c9.P13_N_FOLDS, c9.P13_DEV_START, c9.P13_DEV_END):
        raise ValueError(f"{label}的折日历 {got} 不是登记的每折 {FOLD_MONTHS} 个自然月的 {c9.P13_N_FOLDS} 折开发验证窗")
    if _day(data.get("end")) != c9.P13_DEV_END or _day(data.get("sealed_from")) != DEV_SEALED_FROM.date().isoformat():
        raise ValueError(f"{label}的数据右端 {data.get('end')} / 封存起点 {data.get('sealed_from')} 与登记不符")


def _check_daily_series(label: str, dates: Sequence[Any], returns: Sequence[Any], total_return: Any) -> str:
    """一条日收益序列的严格核验（任何一项不符直接报错），返回末日：起止日期严格是 ``2021-03-01 ~ 2026-05-31``、恰好 1,918 天、与开发验证窗的
    日历逐日相同（无重复、无缺口、不乱序）、全部有限，且逐日复利与该档入库的总收益一致。"""
    days = [str(day)[:10] for day in dates]
    if len(returns) != len(days):  # 返工 07：日期与日收益一对一——尾部多出 / 缺少的 0 不许靠 zip 截断混过去
        raise ValueError(
            f"trailing_zero：{label} 的日收益 {len(returns)} 个与日期 {len(days)} 个不是一对一（尾部多出 / 缺少 {abs(len(returns) - len(days))} 个）"
        )
    if len(days) != DEV_DAYS:
        raise ValueError(f"{label} 的日收益天数 {len(days)} 不是开发验证窗的 {DEV_DAYS} 天")
    try:
        values = np.asarray([float(value) for value in returns], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} 的日收益含无法解析的数值") from error
    if days[0] != DEV_CALENDAR[0] or days[-1] != DEV_CALENDAR[-1]:
        raise ValueError(
            f"{label} 的日收益起止 {days[0]} ~ {days[-1]} 不是严格的 {DEV_CALENDAR[0]} ~ {DEV_CALENDAR[-1]}"
            + (f"（末日 {days[-1]} 越过封存起点）" if days[-1] > DEV_CALENDAR[-1] else "")
        )
    if days != list(DEV_CALENDAR):  # 起止与天数都已核对：与日历不同只能是重复或乱序（有缺口 / 多出日期必然先在起止或天数上暴露）
        where = next(i for i, (got, want) in enumerate(zip(days, DEV_CALENDAR, strict=True)) if got != want)
        kind = "有重复日期" if len(set(days)) != len(days) else "乱序"
        raise ValueError(f"{label} 的日收益日历{kind}：第 {where + 1} 个日期 {days[where]}，应为 {DEV_CALENDAR[where]}")
    if not np.isfinite(values).all():
        raise ValueError(f"{label} 的日收益含 NaN / Inf")
    compounded = float(np.prod(1.0 + values)) - 1.0
    if ec._blank(total_return) or abs(compounded - float(total_return)) > COMPOUND_TOL:
        raise ValueError(f"{label} 的日收益复利总收益 {compounded!r} 与入库的 {total_return!r} 对不上")
    return days[-1]


def recomputed_metrics(returns: Sequence[Any]) -> dict[str, Any]:
    """由日收益重算基准档的绩效（返工 07）：年化收益 / 波动 / 净夏普 / 索提诺 / 最大回撤 / 卡玛 / 胜率走锁定裁判层 ``performance_metrics``
    （365 天年化），总收益 = 逐日复利，天数 = 序列长度。"""
    values = np.asarray([float(value) for value in returns], dtype=float)
    base = mt.performance_metrics(values, 365.0)
    return {key: float(base[key]) for key in RECOMPUTED} | {"total_return": float(np.prod(1.0 + values) - 1.0), "n_days": int(values.size)}


def verify_series_metrics(label: str, block: Mapping[str, Any], *, required: Sequence[str] | None = None) -> dict[str, Any]:
    """``fake_sharpe``（返工 07 / 复验 D）：入库登记的指标必须与 ``block["daily_returns"]`` 重算逐项相同（容差 :data:`METRIC_TOL`）——排名用的净夏普不再
    只信汇总里的数字。带日收益序列的档必须登记必需的指标：入库汇总的结构是 :data:`REQUIRED_METRICS`，P0 重放那种平铺标量的档是
    :data:`REPLAY_REQUIRED`——缺一项（键不在 / null）直接拒绝。只核对能由日收益重算的那些（小时级回撤 / 最差月份 / BTC 敞口另有所依）。返回重算值。"""
    metrics = block.get("metrics")
    recorded: Mapping[str, Any] = block if metrics is None else metrics
    needed = tuple(required or (REQUIRED_METRICS if metrics is not None else REPLAY_REQUIRED))
    again = recomputed_metrics(block["daily_returns"])
    absent = [key for key in needed if key not in recorded or recorded[key] is None]
    if absent:
        raise ValueError(f"fake_sharpe：{label} 没有登记必需的指标 {absent}（带日收益序列的档必须登记 {list(needed)}）")
    for key, value in again.items():
        if key not in recorded:
            continue
        have = recorded[key]
        missing = have is None or (isinstance(have, float) and math.isnan(have))
        if (missing and not math.isnan(value)) or (not missing and (not isinstance(have, (int, float)) or abs(float(have) - value) > METRIC_TOL)):
            raise ValueError(f"fake_sharpe：{label} 入库的 {key} {have!r} 与日收益重算的 {value!r} 对不上")
    return again


def _has_series(block: Mapping[str, Any]) -> bool:
    series = block.get("daily_returns")
    if series is None:
        return False
    try:  # 列表与 ndarray 同一口径（ndarray 不能直接取 not）
        return len(series) > 0
    except TypeError:
        return False


def require_series(label: str, by_tag: Mapping[str, Any], tags: Sequence[str]) -> None:
    """登记了成本档却没有日收益序列：起止 / 天数 / 指标都无从核验，直接拒绝（不是跳过）。"""
    for tag in tags:
        if not _has_series(by_tag[tag]):
            raise ValueError(f"{label}里，{tag} 档没有日收益序列，起止 / 天数 / 指标都无从核验")


def verify_tier_metrics(label: str, by_tag: Mapping[str, Any], tags: Sequence[str]) -> int:
    """一个集成组里 ``tags`` 的每一档都由日收益重算指标（返工复验 D；连续数量格五档、受限格只有基准档）；缺序列先拒绝。返回核验过的序列条数。"""
    for tag in tags:
        if not _has_series(by_tag[tag]):
            raise ValueError(f"fake_sharpe：{label} {tag} 档没有日收益序列，指标无从重算")
        verify_series_metrics(f"{label} {tag} 档", by_tag[tag])
    return len(tags)


def _seal_record(label: str, right_edge: Any, series: Sequence[tuple[str, Sequence[Any], Sequence[Any], Any]]) -> dict[str, Any]:
    """一份输入的封存核验记录：登记的面板 / 窗口右端必须早于封存起点 ``2026-06-01``；它的每条逐组逐档日收益序列都实际核验过（一条都没有即
    漏检，报错）。记录核验过的条数与最晚的末日，:func:`seal_verdict` 只用这些实际核验结果产出 ``sealed``。"""
    if right_edge is None or datetime.fromisoformat(str(right_edge)) >= DEV_SEALED_FROM:
        raise ValueError(f"{label} 的右端 {right_edge} 越过了封存起点，或没有登记可核验的右端")
    if not series:
        raise ValueError(f"{label} 没有任何逐组逐档的日收益序列，封存核验漏检")
    ends = [_check_daily_series(name, dates, returns, total) for name, dates, returns, total in series]
    return {"label": label, "right_edge": str(right_edge)[:10], "n_series": len(series), "max_end": max(ends)}


def seal_verdict(records: Sequence[Mapping[str, Any]], expected: int) -> dict[str, Any]:
    """封存核验的动态结论：只有每一份进入报告的输入都留有核验记录（份数与登记的 ``expected`` 相同）、每份的右端与每条序列的末日都不晚于
    ``2026-05-31``，``sealed`` 才是 True；任何一份漏检即 False——绝不硬编码。"""
    checked = [dict(record) for record in records]
    sealed = len(checked) == expected and bool(checked) and all(str(record["max_end"]) <= c9.P13_DEV_END for record in checked)
    return {
        "sealed": sealed, "expected_inputs": expected, "checked_inputs": len(checked),
        "n_series": sum(int(record["n_series"]) for record in checked),
        "max_end": max((str(record["max_end"]) for record in checked), default=None),
        "inputs": [{key: record[key] for key in ("label", "right_edge", "n_series", "max_end")} for record in checked],
    }


def _identity_error(block: Mapping[str, Any], label: str, capital: float = 1.0) -> float:
    """阶段二十二-FIX P1-4：一格 / 一场的账务恒等式误差必须登记在册、是有限的非负实数，再按资金档归一。

    旧写法 ``float(block.get("identity_error") or 0.0)`` 把缺证（键不在 / null）当成 0 放行：缺了这一项的账本等于没有核过账务恒等式。"""
    if "identity_error" not in block or block["identity_error"] is None:
        raise ValueError(f"{label} 没有登记账务恒等式误差（identity_error）")
    raw = block["identity_error"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{label} 的账务恒等式误差不是数：{raw!r}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{label} 的账务恒等式误差不是有限数：{raw!r}")
    if value < 0.0:
        raise ValueError(f"{label} 的账务恒等式误差为负：{raw!r}")
    return value / capital


def _check_cell(
    root: Path, cell: ce.Cell, summary: Mapping[str, Any], matrix: Mapping[str, Any], shares: dict[str, tuple[Any, ...]], seals: list[dict[str, Any]],
) -> tuple[float, int]:
    """一个格的登记核对，返回（按资金档归一的账务恒等式最大误差，重算过指标的序列条数）（任何一项不符直接报错）；它的逐组逐档日收益另做封存核验并留记录，
    每一档登记的指标都由该档的日收益重算（返工复验 D）。"""
    cell_id = cell.id
    window = summary["window"]
    if (_day(window["start"]), _day(window["end"]), int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
        raise ValueError(f"{cell_id} 的窗口 {window['start']} ~ {window['end']} / {window['n_folds']} 折不是登记的 21 折开发验证窗")
    if summary.get("stage") != ai.STAGE_P22 or str(summary.get("path")) != cell.path or str(summary.get("object")) != cell.obj:
        raise ValueError(f"{cell_id} 的阶段标注 / 路径 / 对象不是登记的 {ai.STAGE_P22} / {cell.path} / {cell.obj}")
    rules, switches, capital = summary["rules"], summary["switches"], float(summary["capital"])
    if float(rules.get("weak_entry_filter_quantile") or 0.0) != 0.0:
        raise ValueError(f"{cell_id} 登记了弱信号滤网，但格清单里滤网是关闭的")
    if not all(switches.get(key) is True for key in P0_SWITCHES):
        raise ValueError(f"{cell_id} 没有显式打开统一 P0 执行开关：{switches}")
    if (float(rules["max_gross_leverage"]), float(rules["max_single_weight"]), float(rules["net_exposure_cap"])) != (CONTRACT_CAP, CONTRACT_SINGLE, CONTRACT_NET_CAP):
        raise ValueError(f"{cell_id} 的风险预算变了：总敞口上限 {rules['max_gross_leverage']} / 单币 {rules['max_single_weight']} / 净敞口上限 {rules['net_exposure_cap']}")
    tier = [float(value) for value in matrix["objects"][cell.obj]["tier"]]
    if [float(rules["entry_thresh"]), float(rules["exit_thresh"]), float(rules["rebalance_deadband"])] != tier:
        raise ValueError(f"{cell_id} 的执行档与登记的 {tier} 不同")
    single = cell.constrained or cell.identity
    tags = [BASE_TAG] if single else list(LEVEL_TAGS)
    check_groups(f"格 {cell_id}", summary["groups"], expected_groups(matrix, nine=cell.path == "C"))
    check_cost_tiers(cell_id, summary["cost"], tags)
    if float(summary["cost"]["fee_one_way"]) != float(matrix["constrained_cost_level"]):
        raise ValueError(f"{cell_id} 的基准档手续费 {summary['cost']['fee_one_way']} 与格清单登记的 {matrix['constrained_cost_level']} 不同")
    identity = max(_identity_error(block["levels"][tag], f"{cell_id} 的 {group} / {tag} 档", capital) for group, block in summary["groups"].items() for tag in tags)
    if (cell.constrained or cell.identity) and (float(rules["initial_equity"]) != capital or capital != float(cell.capital)):
        raise ValueError(f"{cell_id} 的资金档 {capital} 与规则里的初始权益 / 登记不一致")
    if not single and (float(rules["initial_equity"]) != 1.0 or capital != 1.0):
        raise ValueError(f"{cell_id}（连续数量）的初始权益不是 1")
    if cell.constrained and (
        float(rules["min_notional"]) != float(cell.min_notional) or bool(rules["min_notional_strict"]) != cell.strict or bool(rules["reduce_exempt"]) != (not cell.strict)
    ):
        raise ValueError(f"{cell_id} 的最小名义 {rules['min_notional']} / 不豁免 {rules['min_notional_strict']} 与登记的 {cell.min_notional} / {cell.strict} 不同")
    if sorted(summary["execution"]) != (sorted(summary["groups"]) if cell.constrained else []):
        raise ValueError(f"{cell_id} 的受阻订单统计与「受限格只做基准档」不符：{sorted(summary['execution'])}")
    switch = summary.get("path_switch") or {}
    if cell.path == "B" and (
        switch.get("phase_budget") != list(PHASES) or [int(hour) for hour in (rules.get("phase_budget") or ())] != list(PHASES) or rules.get("resize_fraction") is not None
    ):
        raise ValueError(f"{cell_id}（B）的路径开关不是登记的六时点 {list(PHASES)}：{switch}")
    if cell.path == "D" and (
        switch.get("resize_fraction") != RESIZE_FRACTION or float(rules.get("resize_fraction")) != RESIZE_FRACTION or switch.get("phase_budget") is not None
    ):
        raise ValueError(f"{cell_id}（D）的路径开关不是登记的比例 {RESIZE_FRACTION}：{switch}")
    if cell.path in ("A", "C") and (switch.get("phase_budget") is not None or switch.get("resize_fraction") is not None):
        raise ValueError(f"{cell_id}（{cell.path}）只换预测或资金，不该带路径开关：{switch}")
    source = str(summary["reused_predictions_from"])
    if cell.path == "C":
        entry = matrix["objects"][cell.obj]
        training = str(entry.get("training") or entry["predictions"])
        nine = summary.get("nine_seed") or {}
        if nine.get("n_markers") != 9 * c9.P13_N_FOLDS or nine.get("fingerprint") != ce.TRAINING_FINGERPRINTS[training]:
            raise ValueError(f"{cell_id}（C）不是一条九种子账本，或按折完成标记的个数 / 输入指纹与登记不符：{nine.get('n_markers')} / {nine.get('fingerprint')}")
        if source != training or not str(nine.get("group_check", "")).startswith("逐位复现") or sorted(summary["prediction_sha256"]) != ["g9"]:
            raise ValueError(f"{cell_id}（C）的九份预测没有从登记的源训练 {training} 逐位复现已入库的组级预测")
        key, kind = (training, "nine-seed"), "nine-seed"
    else:
        if source != str(matrix["objects"][cell.obj]["predictions"]):
            raise ValueError(f"{cell_id} 的预测来源 {source} 与格清单登记的不同")
        key = (source, tuple(sorted((group, str(digest)) for group, digest in summary["prediction_sha256"].items())))
        kind = "groups"
    if shares.setdefault((cell.obj, kind), key) != key:  # C 的九种子重建（来源 = 训练目录）与同一对象的组级预测分开核对
        raise ValueError(f"{cell.obj} 在不同格上的预测指纹或来源不一致：{shares[(cell.obj, kind)]} 对 {key}")
    snapshot = _yaml(root / RUNS_DIR / cell_id / "config_snapshot.yaml")
    block = snapshot.get("cell") or {}
    if (str(block.get("cell")), str(block.get("path")), str(block.get("object")), float(block.get("capital"))) != (cell_id, cell.path, cell.obj, capital):
        raise ValueError(f"{cell_id} 的配置快照格定义与汇总不一致：{block}")
    _check_calendar(snapshot.get("resolved") or {}, f"{cell_id} 的快照 ")
    for group, by_tag in summary["groups"].items():
        require_series(f"格 {cell_id} 的 {group} 组", by_tag["levels"], tags)
    seals.append(_seal_record(
        f"格 {cell_id}", window["end"],
        [(f"格 {cell_id} 的 {group} 组 {tag} 档", block["daily_dates"], block["daily_returns"], block["metrics"].get("total_return"))
         for group, by_tag in summary["groups"].items() for tag in tags for block in (by_tag["levels"][tag],)],
    ))
    verified = sum(verify_tier_metrics(f"格 {cell_id} 的 {group} 组", by_tag["levels"], tags) for group, by_tag in summary["groups"].items())  # 返工 07 / 复验 D
    if cell.identity:
        checks = summary.get("identity_check") or {}
        if sorted(checks) != sorted(summary["groups"]):
            raise ValueError(f"{cell_id}（收益率不变核对）没有对每个集成组核对：{sorted(checks)}")
        for group, item in checks.items():
            if float(item["max_rel_daily_return_diff"]) > 1e-12 or float(item["sharpe_diff"]) > 1e-9:
                raise ValueError(f"{cell_id} 的 {group} 组放大初始资金后收益率变了：{item}")
    return identity, verified


def equivalent_cells(registered: Mapping[str, ce.Cell], cells: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """最小名义 / 资金档相同的两个受限格是同一情景的两次独立落盘（本轮没有数量步长与最小数量、只按名义判定；权益与最小名义放大同一倍数后逐位
    相同）：逐组核对基准档日收益逐位相同，返回对照清单——它们互为核对，不是两份独立证据（不豁免的补充格与收益率不变核对格不参与）。"""
    same: dict[tuple[str, str, float], list[ce.Cell]] = {}
    for cell in registered.values():
        if cell.constrained and not cell.strict and not cell.identity:
            same.setdefault((cell.path, cell.obj, cell.min_notional / cell.capital), []).append(cell)
    out: list[dict[str, Any]] = []
    for (path, obj, ratio), members in sorted(same.items()):
        for first, second in itertools.combinations(members, 2):
            one, two = cells[first.id], cells[second.id]
            tag = str(one["cost"]["base_tag"])
            worst = 0.0
            for group, block in one["groups"].items():
                mine = [float(value) for value in block["levels"][tag]["daily_returns"]]
                theirs = [float(value) for value in two["groups"][group]["levels"][tag]["daily_returns"]]
                if len(mine) != len(theirs):
                    raise ValueError(f"{first.id} 与 {second.id} 是同一情景（最小名义 / 资金档 {ratio:.2%}），日收益天数却不同：{len(mine)} / {len(theirs)}")
                worst = max(worst, max((abs(a - b) for a, b in zip(mine, theirs, strict=True)), default=0.0))
            if worst > EQUIVALENT_TOL:
                raise ValueError(f"{first.id} 与 {second.id} 是同一情景（最小名义 / 资金档 {ratio:.2%}），基准档日收益却对不上（最大绝对差 {worst:.3e}）")
            out.append({"cell": first.id, "twin": second.id, "path": path, "object": obj, "ratio": ratio, "max_abs_diff": worst})
    return out


def check_run_series(run_id: str, summary: Mapping[str, Any], groups_expected: Sequence[str], label: str) -> tuple[float, dict[str, Any], int]:
    """一场入库运行（A 路径 / P1 / 正式参照）的集成组、成本档、逐档指标重算、账务恒等式与封存核验记录：返回（账务恒等式最大误差，封存核验记录，
    重算过指标的序列条数）。带日收益序列的每一档都重算（返工复验 D）——五档成本各有各的序列。"""
    check_groups(label, summary["seeds"], groups_expected)  # 返工 07：集成组与成本档的期望来自登记
    check_cost_tiers(label, {"levels": summary["cost"]["order"], "base_tag": summary["cost"]["base_tag"]}, LEVEL_TAGS)
    tags = [str(tag) for tag in summary["cost"]["order"]]
    for group in summary["seeds"]:
        require_series(f"{run_id} 的 {group} 组", summary["runs"][group]["levels"], tags)
    identity = max(_identity_error(summary["runs"][g]["levels"][t], f"{run_id} 的 {g} / {t} 档") for g in summary["seeds"] for t in tags)
    if identity > IDENTITY_TOL:
        raise ValueError(f"{run_id} 的账务恒等式最大误差 {identity:.3e} 超过 {IDENTITY_TOL:.0e}")
    seal = _seal_record(
        label, summary["window"]["panel_end"],
        [(f"{run_id} 的 {group} 组 {tag} 档", block["daily_dates"], block["daily_returns"], block["metrics"].get("total_return"))
         for group in summary["seeds"] for tag in tags for block in (summary["runs"][group]["levels"][tag],)],
    )
    verified = sum(verify_tier_metrics(f"{run_id} 的 {group} 组", summary["runs"][group]["levels"], tags) for group in summary["seeds"])
    return identity, seal, verified


def check_inputs(
    root: Path, cells: Mapping[str, Mapping[str, Any]], matrix: Mapping[str, Any], landed: Mapping[str, Mapping[str, Any]], *,
    markers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """登记核对（任何一项不符直接报错）：格清单与模块常数逐项相同、78 格齐全、窗口 / 折数 / 封存 / 折日历、阶段标注、路径开关（B 的六时点、D 的
    比例、C 的一条账本与重建链）、同一对象各路径的预测指纹一致、恒等式、资金档与风险预算、收益率不变核对；入库运行的窗口 / 封存 / 折日历 /
    复用来源 / 训练开关；最小名义 / 资金档相同的受限格是同一情景，逐组日收益逐位相同。每份输入的逐组逐档日收益另做严格核验（起止 / 1,918 天 / 日历 /
    有限 / 复利一致）并留封存核验记录（``seal_records``），``sealed`` 由 :func:`seal_verdict` 在报告装配时按实际核验结果产出。"""
    got = (
        list(matrix["phases"]), float(matrix["resize_fraction"]), [float(value) for value in matrix["capital"]], [float(value) for value in matrix["min_notional"]],
        len(matrix["groups"]), float(matrix["constrained_cost_level"]),
    )
    if (
        got != (list(PHASES), RESIZE_FRACTION, list(CAPITALS), list(MIN_NOTIONALS), N_GROUPS, float(str(BASE_TAG).rstrip("%")) / 100.0)
        or str(matrix["identity_cell"]["id"]) != IDENTITY_CELL
    ):
        raise ValueError(f"格清单 {ce.MATRIX_PATH} 与对比模块登记的常数不一致：{got} / {matrix['identity_cell']['id']}")
    registered = {cell.id: cell for cell in ce.all_cells(matrix)}
    if set(cells) != set(registered):
        raise FileNotFoundError(f"格不是登记的 {len(registered)} 个：缺 {sorted(set(registered) - set(cells))}，多 {sorted(set(cells) - set(registered))}")
    if markers is None:  # 返工 07：来源可信（load_cells 读之前已核过一次，这里留记录）；调用方刚核过就不重复哈希
        markers = cell_markers(root, matrix)
    groups_expected = expected_groups(matrix)
    shares: dict[str, tuple[Any, ...]] = {}
    seals: list[dict[str, Any]] = []
    identity_max = 0.0
    n_verified = 0
    for cell_id, cell in registered.items():
        identity, verified = _check_cell(root, cell, cells[cell_id], matrix, shares, seals)
        identity_max, n_verified = max(identity_max, identity), n_verified + verified
    if identity_max > IDENTITY_TOL:
        raise ValueError(f"格的账务恒等式（按资金档归一）最大误差 {identity_max:.3e} 超过 {IDENTITY_TOL:.0e}")
    equivalent = equivalent_cells(registered, cells)
    for code, run_id in LANDED.items():
        summary = landed[code]
        window = summary["window"]
        if (_day(window["oos_start"]), _day(window["oos_end"]), int(window["n_folds"])) != (c9.P13_DEV_START, c9.P13_DEV_END, c9.P13_N_FOLDS):
            raise ValueError(f"{run_id} 的窗口不是登记的 21 折开发验证窗")
        if datetime.fromisoformat(str(window["panel_end"])) >= DEV_SEALED_FROM:
            raise ValueError(f"{run_id} 的面板右端 {window['panel_end']} 越过了封存起点")
        identity, seal, verified = check_run_series(run_id, summary, groups_expected, f"入库运行 {run_id}")
        _check_calendar(_yaml(root / ec.AI_DIR / run_id / "config_snapshot.yaml").get("config") or {}, f"{run_id} 的快照 ")
        identity_max, n_verified = max(identity_max, identity), n_verified + verified
        seals.append(seal)
    declared = {"hours": list(PHASES), "select_by_trade": True}
    for run_id in (LANDED["R1-db03"], LANDED["R2-db03"]):
        snapshot = _yaml(root / ec.AI_DIR / run_id / "config_snapshot.yaml").get("config") or {}
        params = (snapshot.get("model") or {}).get("params") or {}
        if params.get("trade_phases") != list(PHASES) or params.get("select_by_trade") is not True or (snapshot.get("run") or {}).get("fold_cache") is not True:
            raise ValueError(f"{run_id} 的配置没有登记六时点交易项 / 并行选轮 / 按折完成标记")
    one, two = landed["R1-db03"], landed["R2-db03"]
    if one.get("stage") != ai.STAGE_P22 or one["model"].get("trade_phases") != declared or "trade_selection" not in one or one.get("reused_predictions_from"):
        raise ValueError(f"{LANDED['R1-db03']} 不是登记的那一场六时点交易项训练（阶段标注 / 声明 / 选轮登记 / 预测复用）")
    if two.get("stage") != ai.STAGE_P22 or two["model"].get("trade_phases") != declared or two.get("reused_alt") is not True:
        raise ValueError(f"{LANDED['R2-db03']} 不是用 --reuse-alt 评估同一场训练的并行选轮检查点")
    reused = two.get("reused_predictions_from") or {}  # 入库汇总的 dir 带中文注释（outputs/p22_r1_six（predictions_alt_<组>.parquet，…）），按 run_id / alt / 前缀核对
    if (
        reused.get("run_id") != LANDED["R1-db03"] or reused.get("alt") is not True or reused.get("granularity") != "ensemble_group"
        or not str(reused.get("dir", "")).startswith(f"{c9.DETAILS_DIR}/{LANDED['R1-db03']}")
    ):
        raise ValueError(f"{LANDED['R2-db03']} 没有复用 {LANDED['R1-db03']} 的并行选轮预测：{reused}")
    return {
        "n_cells": len(cells), "identity_max": identity_max, "window": dict(cells[IDENTITY_CELL]["window"]), "seal_records": seals,
        "identity_check": cells[IDENTITY_CELL].get("identity_check") or {},
        "equivalent": equivalent,  # 最小名义 / 资金档相同的受限格（同一情景的两次独立落盘）
        "trust": {  # 返工 07 的记录：来源可信（格的落盘标记）、期望的集成组与成本档、重算过指标的序列条数
            "current_reports": {"sealed": sum(1 for marker in markers.values() if marker == "sealed"), "legacy": sum(1 for marker in markers.values() if marker == "legacy")},
            "groups": groups_expected, "cost_tiers": list(LEVEL_TAGS), "base_tag": BASE_TAG, "series_verified": int(n_verified), "metric_tol": METRIC_TOL,
            "required_metrics": list(REQUIRED_METRICS),  # 带日收益序列的每一档必须登记、且与重算逐项相同的指标（返工复验 D）
        },
    }


def load_p0a(root: Path) -> dict[str, Any]:
    """P0-A 的分歧诊断汇总（首页第 ① 问的证据链来自它，不重算）。"""
    path = root / OUT_DIR / f"{P0A_REPORT}.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少 P0-A 的分歧诊断汇总：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [code for code in P0A_VIEW if code not in data.get("objects", {})]
    if missing:
        raise ValueError(f"P0-A 的诊断汇总缺少对象：{missing}")
    return data


# --------------------------------------------------------------------------------------
# 视图：格与入库运行的统一视图（跨组汇总 + 逐组基准档日收益）
# --------------------------------------------------------------------------------------
def cell_view(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一个格的入库汇总的视图：受限格的账本单位是 USDT，损益按资金档归一；换手取格汇总里的 ``turnover_annual``（已按初始权益归一）。"""
    capital, base_tag = float(summary["capital"]), str(summary["cost"]["base_tag"])

    def level(group: str, tag: str) -> Mapping[str, Any]:
        block = summary["groups"][group]["levels"][tag]
        return {
            "metrics": block["metrics"],
            "pnl": {key: (None if block["pnl"].get(key) is None else float(block["pnl"][key]) / capital) for key in ("net", "sum_fees", "sum_funding")},
            "turnover": {"monthly_one_way_turnover": None if block.get("turnover_annual") is None else float(block["turnover_annual"]) / 12.0},
            "identity_error": None if block.get("identity_error") is None else float(block["identity_error"]) / capital,
        }

    return c20._view(
        str(summary["cell"]), summary["window"], list(summary["groups"]), [str(tag) for tag in summary["cost"]["levels"]], base_tag, level,
        lambda g: {str(hour): block["metrics"].get("sharpe") for hour, block in summary["groups"][g]["phases"].items()},
        lambda g: (summary["groups"][g]["levels"][base_tag]["daily_dates"], summary["groups"][g]["levels"][base_tag]["daily_returns"]),
    )


def cell_local_facts(root: Path, summary: Mapping[str, Any], detail_dir: str = ce.DETAIL_DIR) -> dict[str, Any] | None:
    """一个格基准档的防空仓清单（与 :func:`src.indep_ai.compare_p20.local_facts` 同口径）：平均总敞口、持仓小时占比、最长空仓、按成交前权益
    折算的年化换手与成交明细行数（逐组 + 跨组中位数）。读本地账本 / 成交明细前先与入库汇总交叉核对（成交名义之和 = 入库换手的名义之和、
    期末权益 − 初始权益 = 净损益、明细行数 = 入库成交笔数 + 缺线强平笔数），对不上直接报错；明细不在本机时返回 None。
    ``detail_dir`` 是本地明细目录（缺省阶段二十二自己的；阶段二十三的格在 :data:`cells.P23_DETAIL_DIR`）。"""
    cell_id, capital, base_tag = str(summary["cell"]), float(summary["capital"]), str(summary["cost"]["base_tag"])
    groups = [str(g) for g in summary["groups"]]
    folder = root / detail_dir / cell_id
    if not all((folder / f"{name}_{g}.csv").exists() for g in groups for name in ("ledger", "fills")):
        return None
    out: dict[str, Any] = {}
    for group in groups:
        ledger = pl.read_csv(folder / f"ledger_{group}.csv", try_parse_dates=True).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
        fills = pl.read_csv(folder / f"fills_{group}.csv", try_parse_dates=True).with_columns(pl.col("time").cast(pl.Datetime("ms", "UTC")))
        level = summary["groups"][group]["levels"][base_tag]
        equity = ledger["equity"].to_numpy().astype(np.float64)
        flat = ((ledger["n_long"] == 0) & (ledger["n_short"] == 0)).to_numpy()
        gross = ledger["gross_notional"].to_numpy().astype(np.float64)
        stamps = ledger["timestamp"].to_list()
        before = np.concatenate(([capital], equity[:-1]))  # 成交前权益 = 上一小时末的权益（第一个小时是初始权益）
        hours = np.rint(np.asarray([(stamp - stamps[0]).total_seconds() / 3600.0 for stamp in fills["time"].to_list()])).astype(int) if fills.height else np.zeros(0, dtype=int)
        notional = np.abs(fills["notional"].to_numpy().astype(np.float64)) if fills.height else np.zeros(0)
        if hours.size and (hours.min() < 0 or hours.max() >= equity.size):
            raise ValueError(f"{cell_id} 的 {group} 组有成交落在账本的小时轴之外")
        scale = max(1.0, capital)
        traded, net = float(level["turnover"]["one_way_traded_multiple"]), float(level["pnl"]["net"])
        if abs(float(notional.sum()) - traded) > 1e-9 * scale:
            raise ValueError(f"{cell_id} 的 {group} 组成交名义之和 {float(notional.sum())} 与入库汇总的 {traded} 对不上")
        if abs(float(equity[-1]) - capital - net) > 1e-9 * scale:
            raise ValueError(f"{cell_id} 的 {group} 组账本期末权益 {float(equity[-1])} 与入库净损益 {net} 对不上")
        counts = level.get("counts") or {}
        booked = int(counts.get("n_fills") or 0) + int(counts.get("n_stale_closes") or 0)
        if fills.height != booked:
            raise ValueError(
                f"{cell_id} 的 {group} 组成交明细 {fills.height} 行与入库成交笔数 {int(counts.get('n_fills') or 0)} + 缺线强平 {int(counts.get('n_stale_closes') or 0)} 对不上"
            )
        scaled = float((notional / before[hours]).sum()) if hours.size else 0.0
        n_days = int(level["metrics"]["n_days"])
        out[group] = {
            "avg_gross_exposure": float(np.mean(np.divide(gross, equity, out=np.zeros_like(gross), where=equity > 0.0))),
            "holding_share": 1.0 - float(flat.mean()), "longest_flat_stretch_days": c20._longest_run(flat) / 24.0,
            "turnover_scaled": scaled / (n_days / 365.0) if n_days else None, "n_fills": int(fills.height),
        }
    return {"groups": out, "median": {key: ec._median_of([out[g][key] for g in groups]) for key in c20.LOCAL_KEYS}}


def fold_windows() -> list[tuple[str, str, str]]:
    """21 折的日历（登记的切分：每折 3 个自然月，从 2021-03-01 起精确铺满开发验证窗）→ [(名称, 起, 止)]（日收益的闭区间端点）。"""
    start = date.fromisoformat(c9.P13_DEV_START)
    year, month = start.year, start.month
    out: list[tuple[str, str, str]] = []
    for k in range(c9.P13_N_FOLDS):
        first, last = (month - 1 + FOLD_MONTHS) // 12, (month - 1 + FOLD_MONTHS) % 12 + 1
        stop = date(year + first, last, 1) - timedelta(days=1)
        out.append((f"折{k + 1:02d}", f"{year:04d}-{month:02d}-01", stop.isoformat()))
        year, month = year + first, last
    if out[-1][2] != c9.P13_DEV_END:
        raise ValueError(f"按每折 {FOLD_MONTHS} 个月切出的最后一折止于 {out[-1][2]}，没有铺满开发验证窗的 {c9.P13_DEV_END}")
    return out


def fold_facts(view: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """一场（或一格）基准档日收益的逐折统计：每折各集成组的净夏普 / 累计净收益的跨组中位数 [min, max] 与天数。"""
    out: dict[str, dict[str, Any]] = {}
    for name, start, end in fold_windows():
        per_group = {group: ec._slice_stats(dates, values, start, end) for group, (dates, values) in view["daily"].items()}
        out[name] = {**{key: ec._across_groups(per_group, key) for key in ("n_days", "sharpe", "total_return")}, "start": start, "end": end}
    return out


# --------------------------------------------------------------------------------------
# 统计：G2 六项（双参照）、6 相位下限、第七项观察门槛
# --------------------------------------------------------------------------------------
def p22_promotion(
    views: Mapping[str, Mapping[str, Any]], registered: Mapping[str, Any], correlation: Mapping[str, Any], *, gate_1: str = "unknown", sealed: bool = False,
) -> dict[str, Any]:
    """G2 六项核心门槛（纯函数 :func:`src.indep_ai.eval_common.g2_core_checks`，未舍入数值），两套参照并列。``C`` 只有一条账本：第 3 项
    （种子组极差）记「不适用」且不记通过。"""
    thresholds = dict(ec.G2_PROMOTION)
    bases = {
        "vs_registered": {"run_id": REGISTERED_RUN, **c20._core(registered)},
        "vs_new_baseline": {"run_id": REF_RUNS["G2-0-new"], **c20._core(views["G2-0-new"])},
    }
    evidence = dict(correlation.get("evidence") or {})
    suspended = not bool(correlation.get("complete"))  # 没有合规的开发窗 T3 产物：依赖它的第 5 项只能暂停判定，不记通过也不记未过
    suspension: dict[str, Any] = {
        "active": suspended, "item": "corr", "label": evidence.get("label") or c19.T3_MISSING_EVIDENCE,
        "status": evidence.get("status") or "missing", "reason": evidence.get("reason") or "",
    }
    out: dict[str, Any] = {
        "recent_era": RECENT, "sealed": sealed, "gate_1": gate_1, "thresholds": thresholds, "candidates": {}, "divergence": {}, "item_divergence": {},
        "review_list": {}, "pending_review": {}, "suspension": suspension, "single_ledger": list(SINGLE_LEDGER), **bases,
    }
    for name, base in bases.items():
        for cand in CANDIDATES:
            stats = c20._core(views[cand])
            gain = None if stats["sharpe"] is None or base["sharpe"] is None else stats["sharpe"] - base["sharpe"]
            rho = (correlation.get("by_code", {}).get(cand) or {}).get("max_abs")
            checks = ec.g2_core_checks(
                gain=gain, recent=stats["recent_sharpe"], spread=stats["spread"], base_spread=base["spread"], turnover=stats["turnover"],
                rho=rho, correlation_complete=bool(correlation.get("complete")), gate_1=gate_1, sealed=sealed, thresholds=thresholds,
                recent_label=c9.P15_RECENT_LABEL, overlap_label=c9.P13_RULE_SEGMENT,
            )
            if cand in SINGLE_LEDGER:  # 一条账本：极差没有定义——不适用 / 无法完整判定，不记通过
                checks["seed_range"] = {**checks["seed_range"], "passed": False, "not_applicable": True}
            if suspended:
                checks["corr"] = {**checks["corr"], "suspended": True}
            passed = sum(1 for check in checks.values() if check["passed"])
            pending = [key for key, check in checks.items() if check.get("suspended")]  # 暂停判定的项：不在「未过」里，也不在「通过」里
            out["candidates"].setdefault(cand, {})[name] = {
                "sharpe": stats["sharpe"], "recent_sharpe": stats["recent_sharpe"], "spread": stats["spread"], "turnover": stats["turnover"],
                "gain": gain, "checks": checks, "n_core_passed": passed, "passed": passed == len(checks), "pending": pending,
                "n_core_judged": len(checks) - len(pending),
                "failed": [key for key, check in checks.items() if not check["passed"] and not check.get("suspended")],
            }
        out["review_list"][name] = [cand for cand in CANDIDATES if out["candidates"][cand][name]["passed"]]
        out["pending_review"][name] = [cand for cand in CANDIDATES if out["candidates"][cand][name]["pending"] and not out["candidates"][cand][name]["failed"]]
    for cand in CANDIDATES:
        left, right = out["candidates"][cand]["vs_registered"], out["candidates"][cand]["vs_new_baseline"]
        if left["passed"] != right["passed"]:
            out["divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": c20.DIVERGENCE_SOURCE}
        elif left["failed"] != right["failed"]:
            out["item_divergence"][cand] = {"vs_registered": left["failed"], "vs_new_baseline": right["failed"], "source": c20.DIVERGENCE_SOURCE}
    return out


def phase_floor(view: Mapping[str, Any]) -> float | None:
    """6 相位下限：6 个相位各自跨组中位净夏普的最小值（B 不做单相位、缺相位记 None）。"""
    values = [value for value in view["phases"].values() if ec._blank(value) is False]
    return float(min(values)) if len(values) == N_PHASES and len(view["phases"]) == N_PHASES else None


def gate7_block(scan: Mapping[str, Any], pool: Mapping[str, Any]) -> dict[str, Any]:
    """第七项观察门槛（登记第 6.3 节）：扫描口径的试验池与两场逐集成组的 DSR；另给修正口径——把同一场训练的另一个评估档
    （``p22_r2_six`` 的三条序列）折算回去之后的试验池与 DSR。只观察、不作一票否决。"""
    run_ids = {code: LANDED[code] for code in P1_RUNS}
    by_code = c21.gate7_facts(scan, pool, run_ids)
    corrected_scan = {"included": [run for run in scan["included"] if run["run_id"] != LANDED["R2-db03"]], "skipped": scan["skipped"]}
    corrected = dsr.trial_pool_summary(corrected_scan)
    corrected_code = c21.gate7_facts(corrected_scan, corrected, {"R1-db03": LANDED["R1-db03"]})  # R2 折算回 R1，修正口径下不单独评估
    return {
        "threshold": DSR_PASS, "pool": {key: pool[key] for key in POOL_KEYS} | {"n_days": pool["window"]["n_days"]},
        "n_passed": sum(by_code[code]["passed"] for code in P1_RUNS), "n_all_groups_passed": sum(by_code[code]["all_groups_passed"] for code in P1_RUNS),
        "n_passed_nraw": sum(by_code[code]["passed_nraw"] for code in P1_RUNS), "by_code": by_code,
        "independent_trainings": 1, "evaluation_variants": len(P1_RUNS), "duplicate_series_in_scan": 3 * (len(P1_RUNS) - 1),
        "replay_cells_outside_pool": N_REPLAY_CELLS,
        "corrected": {
            "folded_run": LANDED["R2-db03"], "pool": {key: corrected[key] for key in POOL_KEYS} | {"n_days": corrected["window"]["n_days"]},
            "by_code": {code: {key: corrected_code[code][key] for key in ("dsr_neff", "dsr_nraw", "passed", "passed_nraw", "all_groups_passed")} for code in corrected_code},
        },
    }


# --------------------------------------------------------------------------------------
# 证据：P0-A 的分歧诊断、B 的子策略、C 的重建链、受限格的受阻订单、P1 的训练登记
# --------------------------------------------------------------------------------------
def p0a_facts(p0a: Mapping[str, Any], views: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """首页第 ① 问的证据（全部取自 P0-A 的诊断汇总，不重算）：每条对象三对组合计的各环节新起段数 / 天数 / 绝对权益差份额、逐对判读、
    对开仓门槛跨越不同的行、组间原始预测相关、三个种子同一轮早停的折数与最佳轮极差，以及本报告视图里的三组净夏普与极差。"""
    out: dict[str, Any] = {}
    for code, block in p0a["objects"].items():
        view = views[P0A_VIEW[code]]
        stages: dict[str, dict[str, float]] = {}
        for pair_block in block["pairs"].values():
            for stage in pair_block["stages"]:
                part = stages.setdefault(str(stage["stage"]), {"n_episodes": 0.0, "days": 0.0, "abs_equity_diff_share": 0.0})
                part["n_episodes"] += float(stage["n_episodes"])
                part["days"] += float(stage["days"])
                part["abs_equity_diff_share"] += float(stage["abs_equity_diff_share"]) / len(block["pairs"])
        n_episodes = math.fsum(part["n_episodes"] for part in stages.values())
        n_days = math.fsum(part["days"] for part in stages.values())
        top = max(stages, key=lambda name: stages[name]["n_episodes"])
        entry = stages.get(ENTRY_STAGE)
        verdicts = {pair: str(item["verdict"]) for pair, item in p0a["verdicts"][code].items()}
        ranges = [int(fold["range"]) for group in block["training"].values() for fold in group["folds"]]
        out[code] = {
            "view": P0A_VIEW[code], "verdicts": verdicts, "n_verdict_entry": sum(1 for verdict in verdicts.values() if verdict == ENTRY_STAGE),
            "top_stage": top, "top_stage_episode_share": stages[top]["n_episodes"] / n_episodes if n_episodes else None,
            "entry": {**entry, "episode_share": entry["n_episodes"] / n_episodes, "days_share": entry["days"] / n_days} if entry and n_episodes and n_days else None,
            "stages": stages, "n_episodes": n_episodes, "n_days_divergent": n_days,
            "n_divergent_decisions": {pair: int(pair_block["n_divergent_decisions"]) for pair, pair_block in block["pairs"].items()},
            "n_decisions": {pair: int(pair_block["n_decisions"]) for pair, pair_block in block["pairs"].items()},
            "entry_cross_differs": {pair: float(item["entry_cross_differs_share"]) for pair, item in block["score_dispersion"].items()},
            "raw_corr": {pair: float(item["raw_corr"]) for pair, item in block["score_dispersion"].items()},
            "same_best_epoch_folds": {group: sum(1 for fold in item["folds"] if fold["all_equal"]) for group, item in block["training"].items()},
            "n_folds_per_group": {group: len(item["folds"]) for group, item in block["training"].items()},
            "best_epoch_range_median": ec._median_of([float(value) for value in ranges]),
            "sharpe": view["sharpe"], "spread": view["spread"], "group_sharpes": dict(view["group_sharpes"]), "n_pairs": len(verdicts),
        }
    return out


def budget_facts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """B 的一个格（基准档）：逐子策略决策 / 指令 / 成交归因 / 损益归因（跨组中位数，损益按资金档归一）、净额与内部抵消、账户级必要减仓、
    数量守恒误差、决策时点的目标杠杆与小时末总名义 / 权益的最大值（各取基准档各组的最大值）。"""
    base_tag, capital = str(summary["cost"]["base_tag"]), float(summary["capital"])
    levels = [block["levels"][base_tag] for block in summary["groups"].values()]
    rows = [level["phase22c"]["phase_budget"] for level in levels]
    n_subs = len(rows[0]["sub_pnl"])

    def median(getter: Any, scale: float = 1.0) -> float | None:
        return ec._median_of([float(getter(row)) / scale for row in rows])

    return {
        "capital": capital, "n_subs": n_subs,
        "subs": [
            {
                "phase": int(rows[0]["sub_pnl"][k]["phase"]), "decisions": median(lambda row, k=k: row["n_budget_decisions"][k]),
                "orders": median(lambda row, k=k: row["n_budget_orders"][k]), "fills": median(lambda row, k=k: row["n_budget_fills"][k]),
                "price_pnl": median(lambda row, k=k: row["sub_pnl"][k]["price_pnl"], capital), "funding": median(lambda row, k=k: row["sub_pnl"][k]["funding"], capital),
                "fees": median(lambda row, k=k: row["sub_pnl"][k]["fees"], capital), "open_end": median(lambda row, k=k: row["sub_pnl"][k]["open_end"]),
            }
            for k in range(n_subs)
        ],
        "median": {
            **{key: median(lambda row, key=key: row[key]) for key in BUDGET_KEYS},
            "internal_offset_notional": median(lambda row: row["internal_offset_notional"], capital),
            "account_reduce_notional": median(lambda row: row["account_reduce_notional"], capital),
            "n_budget_max_identity_error": max(float(row["n_budget_max_identity_error"]) for row in rows),
        },
        "max_target_leverage": max(float(level["max_target_leverage"]) for level in levels),
        "max_mtm_leverage": max(float(level["max_mtm_leverage"]) for level in levels),
        "max_sub_symbol_weight": max(float(row["max_sub_symbol_weight"]) for row in rows),
    }


def nine_facts(summary: Mapping[str, Any], view: Mapping[str, Any]) -> dict[str, Any]:
    """C 的一个格：重建链的登记（指纹 / 标记数 / 逐位复现）、两级平均与直接九份平均的最大绝对差、九种子账本的基准档读数、
    留一组的三个八种子集成（基准档各重放一次，只作敏感性）。"""
    nine = summary["nine_seed"]
    loo = {name: part["level"] for name, part in nine["leave_one_out"].items()}
    sharpes = [float(part["metrics"]["sharpe"]) for part in loo.values()]
    return {
        "fingerprint": nine["fingerprint"], "n_markers": nine["n_markers"], "group_check": nine["group_check"], "two_level_max_abs_diff": nine["two_level_max_abs_diff"],
        "seeds": [int(seed) for seed in nine["seeds"]], "sharpe": view["sharpe"], "recent_sharpe": view["recent_sharpe"], "total_return": view["total_return"],
        "ann_vol": view["ann_vol"], "turnover": view["turnover"], "fees": view["fees"],
        "loo": {name: {"sharpe": float(part["metrics"]["sharpe"]), "total_return": float(part["metrics"]["total_return"]), "turnover_annual": float(part["turnover_annual"])}
                for name, part in loo.items()},
        "loo_range": max(sharpes) - min(sharpes) if sharpes else None,
    }


def _nested_median(rows: Sequence[Mapping[str, Any]], path: Sequence[str]) -> float | None:
    values: list[Any] = []
    for row in rows:
        value: Any = row
        for key in path:
            value = value.get(key) if isinstance(value, Mapping) else None
        values.append(value)
    return ec._median_of(values)


def blocked_facts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """一个受限格的受阻订单（基准档跨组中位数）：请求订单、拒单（名义占比与按动作）、舍到 0、阻止、成交之后复核、残仓与有效敞口。"""
    rows = list(summary["execution"].values())
    kinds: dict[str, dict[str, float]] = {}
    for row in rows:
        for kind, part in row["rejected"]["by_kind"].items():
            entry = kinds.setdefault(str(kind), {"count": 0.0, "notional": 0.0})
            entry["count"] += float(part["count"]) / len(rows)
            entry["notional"] += float(part["notional"]) / len(rows)
    return {
        "capital": float(summary["capital"]), "min_notional": float(summary["min_notional"]), "strict": bool(summary["min_notional_strict"]),
        "qty_step": summary["qty_step"], "margin_rate": summary["margin_rate"],
        **{"/".join(path): _nested_median(rows, path) for path in BLOCKED_KEYS},
        "order_notional": {key: ec._median_of([float(row["order_notional"][key]) for row in rows if row["order_notional"].get(key) is not None]) for key in ("p10", "p50", "p90")},
        "rejected_by_kind": kinds,
        "simulated": sorted(key for key in ("qty_step", "margin_rate") if summary[key] is not None),
    }


def training_facts(summary: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """一场训练的登记：阶段二十同口径的逐折摘要（验证损失 / 最佳轮 / 轮数 / 耗时 / 梯度诊断）加六时点交易项与并行选轮的登记——两种选轮的
    轮次与是否分歧、交易项准则在两种选轮上的差、验证窗每个相位的决策 / 成交样本数（都取逐折中位数）。没有并行选轮登记的场次（R0）
    这些键为 None。"""
    out = dict(c20.training_facts(summary, run_id))
    rows = c20._fold_rows(summary)
    picks = [((row.get("cost_aware") or {}).get("trade_phases") or {}).get("select_by_trade") for row in rows]
    picks = [pick for pick in picks if pick]
    out.update({
        "n_diverged": None, "diverged_share": None, "huber_best_median": None, "trade_best_median": None, "criterion_gain_median": None,
        "val_decisions": None, "val_fills": None, "workers": int(summary.get("workers") or 1),
        "n_epochs_median": ec._median_of([float(row["n_epochs"]) for row in rows if row.get("n_epochs") is not None]),  # R0 也有：逐折训练诊断对两场同口径
        "val_loss_median": ec._median_of([float(row["val_loss"]) for row in rows if row.get("val_loss") is not None]),
    })
    if not picks:
        return out
    gains = [
        float(pick["criterion_at_huber_best"]) - float(pick["alt_best_criterion"]) for pick in picks
        if pick.get("criterion_at_huber_best") is not None and pick.get("alt_best_criterion") is not None
    ]

    def per_phase(key: str) -> dict[str, float | None]:
        values = {str(hour): [(pick.get(key) or {}).get(str(hour)) for pick in picks] for hour in PHASES}
        return {hour: ec._median_of([float(value) for value in items if value is not None]) for hour, items in values.items()}

    out.update({
        "n_diverged": sum(1 for pick in picks if pick["diverged"]), "diverged_share": sum(1 for pick in picks if pick["diverged"]) / len(picks),
        "huber_best_median": ec._median_of([float(pick["huber_best_epoch"]) for pick in picks]),
        "trade_best_median": ec._median_of([float(pick["alt_best_epoch"]) for pick in picks]), "criterion_gain_median": ec._median_of(gains),
        "val_decisions": per_phase("val_decisions"), "val_fills": per_phase("val_fills"),
    })
    return out


# --------------------------------------------------------------------------------------
# 报告装配
# --------------------------------------------------------------------------------------
def build_p22_report(
    root: Path | str | None = None, *, created_at: datetime | None = None, gate_1: str = "unknown", gate_1_note: str = "",
    replay: dict[str, Any] | None = None, boot: dict[str, Any] | None = None, t3: dict[str, Any] | None = None,
    scan: dict[str, Any] | None = None, p0a: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只读生成阶段二十二横向对比报告（``comparison.md`` / ``comparison.json``），返回 ``{"markdown", "data"}``。

    数据来源：78 个格的入库汇总与配置快照、A 路径与 P1 的入库汇总、Phase 19 的 ``p0_replay.json``、``p13a_base`` 的入库汇总、
    P0-A 的 ``p0a_divergence.json``、各格基准档的本地账本 / 成交明细（防空仓清单）、``T3_ASVOL`` 本地逐日净值（相关性）与 21 折开发池的
    入库汇总（DSR 试验池）。不重跑、不调参、不改任何阈值；缺任何一份、任何一项核对不符即报错。"""
    if gate_1 not in ec.GATE_1_STATUSES:
        raise ValueError(f"gate_1 只能是 {ec.GATE_1_STATUSES}，收到 {gate_1!r}")
    root = Path(c9.REPO_ROOT if root is None else root)
    created = (created_at or datetime.now(UTC)).isoformat()
    matrix = ce.load_matrix(root)
    markers = cell_markers(root, matrix)  # 落盘状态只核一次：读汇总之前，随后交给 check_inputs 留记录
    cells = load_cells(root, markers=markers)
    landed = {code: _summary(root, run_id) for code, run_id in LANDED.items()}
    checked = check_inputs(root, cells, matrix, landed, markers=markers)
    replay_data = c20.load_p0_replay(root) if replay is None else replay
    registered_summary = _summary(root, REGISTERED_RUN)
    seals = list(checked["seal_records"])
    groups_expected = expected_groups(matrix)
    n_verified = int(checked["trust"]["series_verified"])
    for run_id in REF_RUNS.values():  # P0 重放只有基准档的逐组日收益
        aggregate = replay_data["runs"][run_id]["aggregate"]
        check_groups(f"P0 重放 {run_id}", aggregate["groups"], groups_expected)
        check_cost_tiers(f"P0 重放 {run_id}", {"levels": aggregate["levels"], "base_tag": BASE_TAG}, LEVEL_TAGS)
        seals.append(_seal_record(
            f"P0 重放 {run_id}", replay_data["runs"][run_id]["window"]["oos_end"],
            [(f"{run_id} 的 {group} 组基准档", aggregate["per_group"][group]["daily_dates"], aggregate["per_group"][group]["daily_returns"],
              aggregate["per_group"][group]["levels"][BASE_TAG]["total_return"]) for group in aggregate["groups"]],
        ))
        for group in aggregate["groups"]:
            verify_series_metrics(f"P0 重放 {run_id} 的 {group} 组基准档", {**aggregate["per_group"][group]["levels"][BASE_TAG], "daily_returns": aggregate["per_group"][group]["daily_returns"]})
            n_verified += 1
    _identity, seal, verified = check_run_series(REGISTERED_RUN, registered_summary, groups_expected, f"正式参照 {REGISTERED_RUN}")
    seals.append(seal)
    n_verified += verified
    seal = seal_verdict(seals, expected=len(cells) + len(LANDED) + len(REF_RUNS) + 1)
    settings = {key: int(value) if key != "confidence" else float(value) for key, value in (BOOT if boot is None else boot).items()}
    views: dict[str, dict[str, Any]] = {code: cell_view(cells[cell_id]) for code, cell_id in CONTINUOUS.items()}
    views.update({code: c20.summary_view(landed[code]) for code in LANDED})
    views.update({code: c20.replay_view(replay_data["runs"][run_id]) for code, run_id in REF_RUNS.items()})
    views[REGISTERED] = c20.summary_view(registered_summary)
    constrained = constrained_cells(matrix)
    for item in constrained:  # 受限格与核对格各成一个视图（代码 = 格名）
        views[item["cell"]] = cell_view(cells[item["cell"]])
    t3_data, t3_evidence = c19.rule_reference(root) if t3 is None else (t3, {"status": "ok", "reason": "", "label": None, "source": t3["source"]})
    seal["rule_reference"] = {key: t3_evidence[key] for key in ("status", "reason", "label")}
    correlation = c20.correlation_facts(views, t3_data, CANDIDATES, evidence=t3_evidence)
    promotion = p22_promotion(views, views[REGISTERED], correlation, gate_1=gate_1, sealed=seal["sealed"])
    engines: dict[tuple[tuple[str, ...], str | None], dict[str, Any]] = {}

    def contrast(weights: Mapping[str, float]) -> dict[str, Any]:
        def block(metric: str, start: str | None) -> dict[str, Any]:
            return c20.paired_contrast(views, weights, metric=metric, start=start, boot=settings, cache=engines)

        entry: dict[str, Any] = {
            "weights": dict(weights),
            "full": {metric: block(metric, None) for metric in ("sharpe", "total_return")},
            "recent": {metric: block(metric, RECENT_START) for metric in ("sharpe", "total_return")},
        }
        entry["stable"] = c19.stable_gain(entry["full"], entry["recent"])
        return entry

    contrasts = {name: contrast(weights) for name, weights in MAIN_CONTRASTS.items()}
    contrasts.update({name: contrast(weights) for name, weights in DIAGNOSTIC_CONTRASTS.items()})
    constrained_contrasts = {f"{item['cell']} − {item['reference']}": contrast({item["cell"]: 1.0, item["reference"]: -1.0}) for item in constrained if not item["identity"]}
    # R2 复用 R1 那一场训练的并行选轮检查点，没有自己的逐折训练登记（--reuse-preds 不训练）
    training = {code: training_facts(landed[code], LANDED[code]) for code in TRAINED_RUNS}
    scan_data = dsr.scan_dev_runs(root, until=POOL_UNTIL) if scan is None else scan
    pool = dsr.trial_pool_summary(scan_data)
    gate7 = gate7_block(scan_data, pool)
    local: dict[str, Any] = {code: cell_local_facts(root, cells[cell_id]) for code, cell_id in CONTINUOUS.items()}
    local.update({code: c20.local_facts(root, run_id, landed[code]) for code, run_id in LANDED.items()})
    local.update({code: c20._replay_local(replay_data["runs"][run_id]) for code, run_id in REF_RUNS.items()})
    local[REGISTERED] = c20.local_facts(root, REGISTERED_RUN, registered_summary)
    local.update({item["cell"]: cell_local_facts(root, cells[item["cell"]]) for item in constrained})
    budget = {code: budget_facts(cells[cell_id]) for code, cell_id in CONTINUOUS.items() if code.startswith("B-")}
    budget.update({item["cell"]: budget_facts(cells[item["cell"]]) for item in constrained if item["path"] == "B"})
    flat = {code: c20.anti_flat(views[code], local.get(code)) for code in views}
    blocked = {item["cell"]: blocked_facts(cells[item["cell"]]) for item in constrained if not item["identity"]}
    identity = next(item for item in constrained if item["identity"])
    data: dict[str, Any] = {
        "created_at": created, "stage": STAGE, "gate_1": gate_1, "gate_1_note": gate_1_note, "sealed": seal["sealed"], "seal_check": seal,
        "window": checked["window"], "recent": RECENT, "boot": settings, "turnover_cap": TURNOVER_CAP, "n_cells": checked["n_cells"],
        "identity_max": checked["identity_max"], "landed": dict(LANDED), "p1_training": P1_TRAINING, "ref_runs": dict(REF_RUNS),
        "registered_run": {"code": REGISTERED, "run_id": REGISTERED_RUN}, "continuous": dict(CONTINUOUS), "candidates": list(CANDIDATES),
        "single_ledger": list(SINGLE_LEDGER), "phases": list(PHASES), "resize_fraction": RESIZE_FRACTION, "capital_tiers": list(CAPITALS),
        "min_notionals": list(MIN_NOTIONALS), "main_capital": MAIN_CAPITAL,
        "contract": {"gross_cap": CONTRACT_CAP, "single_cap": CONTRACT_SINGLE, "net_cap": CONTRACT_NET_CAP},
        "constrained": constrained, "phase_floor_target": PHASE_FLOOR_TARGET,
        "identity": {"cell": identity["cell"], "reference": identity["reference"], "checks": checked["identity_check"]},
        "equivalent_cells": checked["equivalent"],
        "input_trust": {**checked["trust"], "series_verified": n_verified},
        "main_contrasts": {name: dict(weights) for name, weights in MAIN_CONTRASTS.items()},
        "diagnostic_contrasts": {name: dict(weights) for name, weights in DIAGNOSTIC_CONTRASTS.items()},
        "bootstrap": contrasts, "constrained_bootstrap": constrained_contrasts,
        "kpi": {code: c20._kpi(views[code]) for code in views}, "table_codes": list(TABLE_CODES),
        "phase_floor": {code: phase_floor(views[code]) for code in (*CANDIDATES, "G3F3-db06", "T2-db06", "G2-0-new", "C0-seq", REGISTERED)},
        "promotion": promotion,
        "correlation": {
            "complete": correlation["complete"], "segment": correlation["segment"], "by_code": correlation["by_code"], "evidence": correlation["evidence"],
            "rule": {"source": (t3_data or {}).get("source"), "n_days": len((t3_data or {}).get("returns") or [])},
        },
        "budget": budget,
        "nine": {code: nine_facts(cells[cell_id], views[code]) for code, cell_id in CONTINUOUS.items() if code.startswith("C-")},
        "blocked": blocked,
        "p0a": p0a_facts(p0a if p0a is not None else load_p0a(root), views),
        "training": training,
        "anti_flat": flat, "local_facts_complete": {code: local.get(code) is not None for code in flat},
        "gate7": gate7,
        "robustness": {code: c20.robustness_facts(views[code]) for code in TABLE_CODES},
        "folds": {code: fold_facts(views[code]) for code in TABLE_CODES},
        "caveats": list(P22_CAVEATS),
    }
    data["identity"]["kpi"] = data["kpi"][identity["cell"]]
    data["answers"] = p22_answers(data)
    data["decisions"] = p22_decisions(data)
    return {"markdown": render_p22_markdown(data), "data": data}


# --------------------------------------------------------------------------------------
# 首页四问与建议清单（纯函数；数字全部由 data 插值，不手打、不加粗）
# --------------------------------------------------------------------------------------
def p22_answers(data: Mapping[str, Any]) -> dict[str, str]:
    """首页四问（登记第 6.3 节；纯函数，数字全部来自 ``data``）。"""
    plain, ci, pct = c19._plain, c19._ci, c20._pct
    kpi, boot, blocked, budget, p0a, nine = data["kpi"], data["bootstrap"], data["blocked"], data["budget"], data["p0a"], data["nine"]
    phases = [str(hour) for hour in data["phases"]]

    def kp(code: str, key: str, digits: int = 3) -> str:
        return plain((kpi.get(code) or {}).get(key), digits)

    def diff(name: str, window: str = "full") -> str:
        return ci(boot[name][window]["sharpe"]) if name in boot else "-"

    def verdict(name: str) -> str:
        return (boot.get(name) or {}).get("stable", {}).get("label", "-")

    # ① 种子差异主要在哪一步被放大（证据取自 P0-A 的诊断汇总，不重算；结论句跟着数据走，不预设）
    chain = []
    for code in P0A_VIEW:  # 四条对象：R0 的训练运行（db03）与三条 A 路径对象
        fact = p0a[code]
        same = sum(fact["same_best_epoch_folds"].values())
        total = sum(fact["n_folds_per_group"].values())
        entry = fact["entry"] or {}
        chain.append(
            f"{code} 三对组合计 {fact['n_verdict_entry']} / {fact['n_pairs']} 对的判读是「{ENTRY_STAGE}」（这一步占新起段的 "
            f"{pct(entry.get('episode_share'), 0)}、分歧天数的 {pct(entry.get('days_share'), 0)}、绝对权益差的 {pct(entry.get('abs_equity_diff_share'), 0)}），"
            f"组间原始预测相关 {plain(min(fact['raw_corr'].values()))} ~ {plain(max(fact['raw_corr'].values()))}、对开仓门槛跨越不同的行 "
            f"{pct(min(fact['entry_cross_differs'].values()), 1)} ~ {pct(max(fact['entry_cross_differs'].values()), 1)}，三个种子同一轮早停 {same} / {total} 个"
            f"「组 × 折」、最佳轮极差中位 {plain(fact['best_epoch_range_median'], 1)} 轮；三组净夏普 {' / '.join(plain(value, 4) for value in fact['group_sharpes'].values())}、"
            f"极差 {plain(fact['spread'])}"
        )
    tops = {code: p0a[code]["top_stage"] for code in p0a}
    if set(tops.values()) == {ENTRY_STAGE}:
        lead = f"四条对象新起段数最多的环节都是「{ENTRY_STAGE}」——种子差异主要在分数过开仓门槛这一步被放大，不在持仓状态本身（P0-A 逐决策点对齐，不重算）"
    else:
        lead = "各对象新起段数最多的环节：" + "、".join(f"{code}「{stage}」" for code, stage in tops.items()) + "（不全部是分数过开仓门槛；P0-A 逐决策点对齐，不重算）"
    loo = "、".join(
        f"{data['continuous'][code]} 净夏普 {plain(nine[code]['sharpe'])}（近 10 折 {plain(nine[code]['recent_sharpe'])}、年化单边换手 "
        f"{plain(nine[code]['turnover'], 1)}×），留一组的三个八种子集成 {plain(nine[code]['loo_range'])} 的极差" for code in SINGLE_LEDGER
    )
    answers: dict[str, str] = {
        "seed": (
            lead + "：" + "；".join(chain)
            + f"。把九份单种子预测平均成一条账本（C）之后极差记「不适用」——{loo}；C 改变的是集成方式（九份等权平均对三组各自的等权平均），"
            "没有改变单种子预测本身的离散，C 对 A 的配对增量见第 4.2 节。"
        )
    }
    # ② 统一账户分批执行扣费后改善了多少
    parts = []
    for code, ref, name in (("B-G3F3", "G3F3-db06", MAIN_1), ("B-T2", "T2-db06", "B−A（T2-db06，连续数量）"), ("B-G2", "G2-0-new", "B−A（G2-0-new，连续数量）")):
        facts, med = budget[code], budget[code]["median"]
        parts.append(
            f"{code} 对 {ref}：净夏普 {kp(code, 'sharpe')} 对 {kp(ref, 'sharpe')}，累计净收益 {pct(kpi[code]['total_return'], 1)} 对 {pct(kpi[ref]['total_return'], 1)}，"
            f"手续费 {kp(code, 'fees')} 对 {kp(ref, 'fees')}，年化单边换手 {kp(code, 'turnover', 1)}× 对 {kp(ref, 'turnover', 1)}×，年化波动 {pct(kpi[code]['ann_vol'], 1)} 对 "
            f"{pct(kpi[ref]['ann_vol'], 1)}；全期净夏普差 {diff(name)}，近 10 折 {diff(name, 'recent')}，{verdict(name)}；净额成交 {plain(med['n_budget_netted_fills'], 0)} 笔、"
            f"内部抵消 {plain(med['n_budget_internal_offset'], 0)} 次（名义 {plain(med['internal_offset_notional'], 4)}）、账户级必要减仓 "
            f"{plain(med['n_budget_account_reduces'], 0)} 笔；决策时点目标杠杆最大 {plain(facts['max_target_leverage'])}、小时末总名义 / 权益最大 {plain(facts['max_mtm_leverage'])}"
        )
    constrained_b = [item for item in data["constrained"] if item["path"] == "B" and item["capital"] == data["main_capital"] and not item["identity"]]
    answers["budget"] = (
        "统一账户分批执行（B）在连续数量上的扣费后读数（基准档 0.08%，跨组中位数）：" + "；".join(parts) + "。1,000 U 的 B 受限格（8 bp）："
        + "、".join(f"{item['cell']} 净夏普 {kp(item['cell'], 'sharpe')} 对连续 {kp(item['reference'], 'sharpe')}" for item in constrained_b)
        + "。B 没有把六条净值平均、也没有放大账户：每个子策略只动自己的 1/6 风险预算，目标先过自己的限仓流水线，订单复核在合并的有效账本上做；"
        "内部净额只减少同一合约上的重复成交，账户层面的费用仍然是全部外部成交的费用。"
    )
    # ③ 1,000 U 实际有多少订单受阻、哪些仍仅是估算
    rows = []
    for item in data["constrained"]:
        if item["capital"] != data["main_capital"] or item["identity"]:
            continue
        facts = blocked[item["cell"]]
        rows.append(
            f"{item['cell']}（{item['path']} · {item['object']}，{facts['min_notional']:g} U{'，不豁免' if facts['strict'] else ''}）请求订单 "
            f"{plain(facts['n_orders_requested'], 0)} 笔，拒单 {plain(facts['rejected/count'], 0)} 笔（名义占比 {pct(facts['rejected/share_of_requested'], 2)}）、舍到 0 "
            f"{plain(facts['rounded/count'], 0)} 笔、阻止 {plain(facts['blocked/count'], 0)} 笔、成交之后复核减仓 {plain(facts['post_fill/reduce'], 0)} 笔 / 减不动 "
            f"{plain(facts['post_fill/stuck'], 0)} 笔、残仓 {plain(facts['residual/hours'], 0)} 小时，净夏普 {kp(item['cell'], 'sharpe')} 对连续 {kp(item['reference'], 'sharpe')}"
        )
    simulated = sorted({cell for cell, facts in blocked.items() if facts["simulated"]})
    identity = data["identity"]
    identity_diff = max((float(item["max_rel_daily_return_diff"]) for item in identity["checks"].values()), default=0.0)
    answers["blocked"] = (
        "1,000 U、8 bp 的受限格（跨组中位数；路径 × 对象 × 5 U / 10 U，另含两格不豁免与 P1 的四格受限复核）：" + "；".join(rows)
        + f"。连续数量放大到 1,000 U 的核对格 {identity['cell']} 与已入库的 1.0 账本逐日收益率一致（最大相对误差 {identity_diff:.1e}、净夏普 "
        f"{plain(identity['kpi']['sharpe'])}）。模拟了数量步长或保证金的格：{'、'.join(simulated) or '没有'}。这些数字仍然是估算：最小名义 5 U / 10 U、"
        "只减仓豁免 / 不豁免都是人为压力假设，数量步长、最小数量、保证金档位与过滤器的历史生效情况都没有历史参数，名义校验价取撮合小时之前最后一根有效收盘价；"
        "所以「实际有多少订单受阻」只是情景诊断，不是真实成交验收；主检验 ②（1,000 U 历史规则完整时的受限 A − 连续 A）缺数据、本轮不执行。"
    )
    # ④ 多时点奖励与选轮各自带来什么增量
    one, zero = data["training"]["R1-db03"], data["training"]["R0"]  # R2 复用 R1 那一场训练，没有自己的训练登记
    decisions = " / ".join(plain(one["val_decisions"][hour], 0) for hour in phases) if one["val_decisions"] else "-"
    fills = " / ".join(plain(one["val_fills"][hour], 0) for hour in phases) if one["val_fills"] else "-"
    answers["reward"] = (
        f"六时点交易项（R1 对 R0，都是 db03 档）：全期净夏普差 {diff(MAIN_3)}，近 10 折 {diff(MAIN_3, 'recent')}，{verdict(MAIN_3)}；R1 净夏普 "
        f"{kp('R1-db03', 'sharpe')}、近 10 折 {kp('R1-db03', 'recent_sharpe')}、极差 {kp('R1-db03', 'spread')}、年化单边换手 {kp('R1-db03', 'turnover', 1)}×，R0 依次 "
        f"{kp('R0', 'sharpe')} / {kp('R0', 'recent_sharpe')} / {kp('R0', 'spread')} / {kp('R0', 'turnover', 1)}×。并行选轮（R2 对 R1，同一场训练的检查点，db03）："
        f"全期净夏普差 {diff(MAIN_4)}，近 10 折 {diff(MAIN_4, 'recent')}，{verdict(MAIN_4)}；R2 净夏普 {kp('R2-db03', 'sharpe')}、近 10 折 "
        f"{kp('R2-db03', 'recent_sharpe')}、极差 {kp('R2-db03', 'spread')}、年化单边换手 {kp('R2-db03', 'turnover', 1)}×。训练登记：{one['n_fits']} 次拟合里两种选轮"
        f"分歧 {plain(one['n_diverged'], 0)} 次（{pct(one['diverged_share'], 1)}），Huber 选轮中位第 {plain(one['huber_best_median'], 1)} 轮、交易项选轮中位第 "
        f"{plain(one['trade_best_median'], 1)} 轮，交易项准则在交易项选轮上的改善中位 {plain(one['criterion_gain_median'], 4)}；验证窗每相位决策样本中位 "
        f"{decisions}、成交样本中位 {fills}（00 / 04 / 08 / 12 / 16 / 20 UTC）；训练合计 {plain((one['train_seconds'] or 0.0) / 3600.0, 2)} 小时、`--workers "
        f"{one['workers']}`；最佳轮中位 R0 第 {plain((zero['best_epoch'] or {}).get('median'), 1)} 轮、R1 第 {plain((one['best_epoch'] or {}).get('median'), 1)} 轮。"
        f"db06 复验档：R1 对 A {diff('R1-db06 − A（G3F3-db06）')}、R2 对 A {diff('R2-db06 − A（G3F3-db06）')}（都只作诊断）。"
    )
    return answers


def p22_decisions(data: Mapping[str, Any]) -> dict[str, Any]:
    """建议清单（纯函数）：保留 = 进入复核名单的候选（对任一参照 G2 六项全过）；停止 = 登记口径「稳定退步」的配对；待补数据 = 主检验 ② 的
    历史规则与受限格缺的历史参数（只是清单，没有数字）。"""
    promo, boot = data["promotion"], data["bootstrap"]
    keep = sorted({cand for name in promo["review_list"] for cand in promo["review_list"][name]})
    suspension = promo.get("suspension") or {}
    needed = [
        "1,000 U 历史规则完整时的受限 A − 连续 A（主检验 ②）：各合约逐时期的最小名义 / 数量步长 / 保证金档位与只减仓豁免的历史生效情况",
        "受限格的数量步长、最小数量与保证金率（本轮都未模拟）",
        "实盘前瞻封存区（2026-12-01 起）的前向观测按登记留待策略与风控定型之后",
    ]
    if suspension.get("active"):  # 没有合规的开发窗 T3 产物：复核名单暂停判定，只列出其余各项全过、待补判的候选
        needed.insert(0, "来源可核（入库配置快照登记的数据右端不晚于 2026-05-31）且物理止于开发窗的 T3_ASVOL 产物——补齐之前 G2 第 5 项只能暂停判定")
    return {
        "keep": keep,
        "suspended": {
            "label": suspension.get("label"), "reason": suspension.get("reason"),
            "pending_review": sorted({cand for name in promo.get("pending_review", {}) for cand in promo["pending_review"][name]}),
        } if suspension.get("active") else None,
        "stop": sorted(name for name, entry in boot.items() if entry["stable"].get("regression")),
        "data_needed": needed,
        "note": "保留 / 停止都只是复核建议，不构成提名或晋级判定；现役路线不因本报告改变；封存盲测集与实盘前瞻封存区一个字节都没有读。",
    }


# --------------------------------------------------------------------------------------
# Markdown 渲染
# --------------------------------------------------------------------------------------
CONTRAST_HEADER: tuple[str, str] = (
    "| 对照 | 全期净夏普差 [90% 区间] | 全期累计净收益差 [90% 区间] | 近 10 折净夏普差 | 近 10 折累计净收益差 [90% 区间] | 判读 |",
    "| :--- | :--- | :--- | :--- | :--- | :--- |",
)


def _source_of(data: Mapping[str, Any], code: str) -> str:
    if code in data["landed"]:
        return f"入库 `{data['landed'][code]}`"
    if code in data["ref_runs"]:
        return f"P0 重放 `{data['ref_runs'][code]}`"
    if code == data["registered_run"]["code"]:
        return f"正式参照 `{data['registered_run']['run_id']}`"
    return f"格 `{data['continuous'][code]}`"


def _failed(entry: Mapping[str, Any]) -> str:
    labels = dict(c20.FAILED_LABELS)
    if entry.get("checks", {}).get("seed_range", {}).get("not_applicable"):
        labels["seed_range"] = "种子组极差（不适用）"
    text = "、".join(labels.get(key, key) for key in entry["failed"]) or "无"
    pending = list(entry.get("pending") or [])
    if pending:  # 暂停判定的项（没有合规参照）：不记未过，如实标出
        text += "；" + "、".join(f"{labels.get(key, key)}（暂停：缺证）" for key in pending)
    return text


def _ci_pct(block: Mapping[str, Any]) -> str:
    point = c19._finite(block.get("point"))
    if point is None:
        return "-"
    low, high = c19._finite(block.get("ci_low")), c19._finite(block.get("ci_high"))
    return f"{float(point):+.2%}" if low is None or high is None else f"{float(point):+.2%} [{float(low):+.2%}, {float(high):+.2%}]"


def _contrast_row(name: str, entry: Mapping[str, Any]) -> str:
    full, recent = entry["full"], entry["recent"]
    return (
        f"| {name} | {c19._ci(full['sharpe'])} | {_ci_pct(full['total_return'])} | {c19._ci(recent['sharpe'])} | {_ci_pct(recent['total_return'])} | "
        f"{entry['stable'].get('label', '-')} |"
    )


def _pct1(value: Any) -> str:
    return c20._pct(value, 1)


def _sub_row(name: str, capital: float, part: Mapping[str, Any]) -> str:
    plain = c19._plain
    return (
        f"| {name} | {capital:g} | {part['phase']:02d} | {plain(part['decisions'], 1)} | {plain(part['orders'], 0)} | {plain(part['fills'], 0)} | "
        f"{plain(part['price_pnl'])} | {plain(part['funding'])} | {plain(part['fees'])} | {plain(part['open_end'], 1)} |"
    )


SUB_HEADER: tuple[str, str] = (
    "| 格 | 资金 | 相位（UTC） | 决策点 | 指令 | 成交归因笔数 | 已实现价格损益 | 资金费 | 手续费 | 期末持仓 |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
)


def _seal_line(data: Mapping[str, Any]) -> str:
    """封存核验的实际结果（``sealed`` 只由它产出）：核验过的输入份数、逐组逐档日收益条数、最晚末日，以及 T3 参照的证据状态。"""
    seal, evidence = data["seal_check"], data["correlation"].get("evidence") or {}
    state = evidence.get("status") or "missing"
    return (
        f"- 封存核验（`sealed` = {data['sealed']}）：{seal['checked_inputs']} / {seal['expected_inputs']} 份输入的 {seal['n_series']:,} 条逐组逐档日收益序列"
        f"全部实际核验（起止严格 {c9.P13_DEV_START} ~ {c9.P13_DEV_END}、{DEV_DAYS} 天、无重复 / 缺口 / 乱序、全部有限、复利与入库总收益一致），"
        f"最晚末日 {seal['max_end']}；T3 相关性参照的证据状态 `{state}`"
        + (f"：{evidence['label']}（{evidence['reason']}）" if state != "ok" else f"（来源 {evidence.get('source')}）") + "。"
    )


def render_p22_markdown(data: Mapping[str, Any]) -> str:
    plain, pct, span = c19._plain, c20._pct, c19._span
    kpi, boot, promo, gate7 = data["kpi"], data["bootstrap"], data["promotion"], data["gate7"]
    answers, decisions, blocked, budget = data["answers"], data["decisions"], data["blocked"], data["budget"]
    lines: list[str] = [
        f"# {STAGE}", "",
        "> 窗口性质：历史研究对照窗——21 折开发验证窗 2021-03-01 ~ 2026-05-31（1,918 天），按 AGENTS.md 第 6 节属于开发与内部验证池。",
        "> 只读对比：零调参，不重跑任何格或训练；封存盲测集（2026-06-01 起）与实盘前瞻封存区（2026-12-01 起）一个字节都没有读。",
        f"> 生成时间 {data['created_at']}；Gate 1：{ec.GATE_1_LABELS[data['gate_1']]}{('（' + data['gate_1_note'] + '）') if data['gate_1_note'] else ''}；"
        f"账务恒等式最大误差（按资金档归一）{data['identity_max']:.3e}。", "",
        "## 0. 首页直答（任务书四问）", "",
        f"- ① 种子差异主要在哪一步被放大：{answers['seed']}", "",
        f"- ② 统一账户分批执行扣费后改善了多少：{answers['budget']}", "",
        f"- ③ 1,000 U 实际有多少订单受阻、哪些仍仅是估算：{answers['blocked']}", "",
        f"- ④ 多时点奖励与选轮各自带来什么增量：{answers['reward']}", "",
        "### 建议清单", "",
        "- 建议保留（进入复核名单，对任一参照 G2 六项全过）：" + ("、".join(f"`{code}`" for code in decisions["keep"]) or "没有") + "；",
        "- 建议停止（登记口径「稳定退步」的配对）：" + ("、".join(f"`{name}`" for name in decisions["stop"]) or "没有") + "；",
        "- 待补数据：" + "；".join(decisions["data_needed"]) + "。",
        f"- {decisions['note']}", "",
        "## 1. 连续数量的候选与参照（基准档 0.08%，跨组中位数）", "",
        "| 代码 | 来源 | 净夏普 | 近 10 折 | 极差 | 年化单边换手 | 累计净收益 | 年化波动 | 日线最大回撤 | 最差月 | 手续费 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code in data["table_codes"]:
        view = kpi[code]
        spread = "不适用" if code in SINGLE_LEDGER else plain(view["spread"])  # 一条账本没有极差
        lines.append(
            f"| {code} | {_source_of(data, code)} | {plain(view['sharpe'])} | {plain(view['recent_sharpe'])} | {spread} | {plain(view['turnover'], 1)}× | "
            f"{pct(view['total_return'], 1)} | {pct(view['ann_vol'], 1)} | {pct(view['max_drawdown'], 1)} | {pct(view['worst_month'], 1)} | {plain(view['fees'])} |"
        )
    lines += [
        "", f"近 10 折 = {data['recent']}；`C` 只有一条账本，极差记「不适用」；换手是原初始净值口径（上限 {data['turnover_cap']:.0f}×）；"
        "受限格的损益已按各自的初始权益归一。", "",
        "## 2. 三个资金档的受限格（8 bp）：净夏普与受阻订单（跨组中位数）", "",
        "| 格 | 路径 · 对象 | 资金 | 最小名义 | 净夏普 | 连续参照的净夏普 | 请求订单 | 拒单（名义占比） | 舍到 0 | 阻止 | 复核减仓 / 减不动 | 残仓小时 |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in data["constrained"]:
        if item["identity"]:
            continue
        facts = blocked[item["cell"]]
        lines.append(
            f"| {item['cell']} | {item['path']} · {item['object']} | {facts['capital']:g} | {facts['min_notional']:g} U{'（不豁免）' if facts['strict'] else ''} | "
            f"{plain(kpi[item['cell']]['sharpe'])} | {plain(kpi[item['reference']]['sharpe'])} | {plain(facts['n_orders_requested'], 0)} | "
            f"{plain(facts['rejected/count'], 0)}（{pct(facts['rejected/share_of_requested'], 1)}） | {plain(facts['rounded/count'], 0)} | {plain(facts['blocked/count'], 0)} | "
            f"{plain(facts['post_fill/reduce'], 0)} / {plain(facts['post_fill/stuck'], 0)} | {plain(facts['residual/hours'], 0)} |"
        )
    identity = data["identity"]
    lines += [
        f"| {identity['cell']} | A · 收益率不变核对 | {data['capital_tiers'][0]:g} | 未模拟（连续数量） | {plain(identity['kpi']['sharpe'])} | "
        f"{plain(kpi[identity['reference']]['sharpe'])} | — | — | — | — | — | — |", "",
        "受限对连续的配对区间见第 4.3 节；最小名义 5 U / 10 U 与只减仓豁免 / 不豁免都是人为压力假设（口径说明 ⑥）。", "",
    ]
    twins = data.get("equivalent_cells") or []
    if twins:  # 同一情景的两次独立落盘：如实标注，不当成两份独立证据
        worst = max(float(item["max_abs_diff"]) for item in twins)
        lines += [
            "最小名义 / 资金档相同的两个受限格是同一情景的两次独立落盘（本轮没有数量步长与最小数量、只按名义判定；权益与最小名义放大同一倍数后逐位相同）："
            + "、".join(f"`{item['cell']}` 与 `{item['twin']}`（最小名义 / 权益 {pct(item['ratio'], 2)}）" for item in twins)
            + f"的基准档日收益逐组逐位相同（最大绝对差 {worst:.1e}）——互为核对，不是两份独立证据。", "",
        ]
    lines += [
        "## 3. G2 六项核心门槛（两套参照并列）与观察项", "",
        "| 候选 | 正式参照：净夏普提升 / 近期 / 极差 / 换手 / 相关 | 通过 | 未过 | 新基线：通过 | 未过 | 6 相位下限 | DSR(N_eff) | DSR(N_raw) |",
        "| :--- | :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: |",
    ]
    for cand in data["candidates"]:
        left, right = promo["candidates"][cand]["vs_registered"], promo["candidates"][cand]["vs_new_baseline"]
        g7 = gate7["by_code"].get(cand) or {}
        floor = "不适用（B 不做单相位）" if cand.startswith("B-") else plain(data["phase_floor"].get(cand))
        spread = "不适用" if cand in SINGLE_LEDGER else plain(left["spread"])
        lines.append(
            f"| {cand} | {plain(left['gain'])} / {plain(left['recent_sharpe'])} / {spread} / {plain(left['turnover'], 1)}× / "
            f"{plain(left['checks']['corr']['value'])} | {left['n_core_passed']} / 6 | {_failed(left)} | {right['n_core_passed']} / 6 | {_failed(right)} | "
            f"{floor} | {plain(g7.get('dsr_neff'), 4)} | {plain(g7.get('dsr_nraw'), 4)} |"
        )
    pool, corrected, n_p1_runs = gate7["pool"], gate7["corrected"], len(P1_RUNS)
    lines += [
        "",
        "正式参照 = `p13a_base`（旧死区旧规则）的入库汇总；新基线 = `p18_or_g2_0` 在 P0 回测器上的重放；`C` 的第 3 项记「不适用」，不记通过；"
        f"第七项与 6 相位下限（目标 ≥ {data['phase_floor_target']:.2f}）只观察、不进判定；DSR 两列只有落在试验池扫描面上的两场有值。", "",
        f"复核名单：对正式参照{c20._have(promo['review_list']['vs_registered'])}，对新基线{c20._have(promo['review_list']['vs_new_baseline'])}；"
        f"两套判定通过与否分歧的候选 {len(promo['divergence'])} 个、未过项不同的 {len(promo['item_divergence'])} 个（JSON 里逐项列出）。",
        f"第七项观察门槛：中位集成组 DSR(N_eff) ≥ {gate7['threshold']:.2f} 的候选 {gate7['n_passed']} / {n_p1_runs}、三个集成组全过 "
        f"{gate7['n_all_groups_passed']} / {n_p1_runs}；DSR(N_raw) 过线 {gate7['n_passed_nraw']} / {n_p1_runs}。",
        f"试验池披露——扫描口径（只计 {POOL_UNTIL} 及更早阶段入库的运行，之后入库的运行不改变本文的复现）：{pool['n_runs']} 场、n_raw {pool['n_raw']}、"
        f"n_eff {pool['n_eff']:.4f}、sr_var_daily {pool['sr_var_daily']:.3e}；"
        f"修正口径（把同一场训练的另一个评估档 `{corrected['folded_run']}` 的 {gate7['duplicate_series_in_scan']} 条序列折算回去）：{corrected['pool']['n_runs']} 场、"
        f"n_raw {corrected['pool']['n_raw']}、n_eff {corrected['pool']['n_eff']:.4f}；本阶段独立训练 {gate7['independent_trainings']} 场、评估档 "
        f"{gate7['evaluation_variants']} 个；{gate7['replay_cells_outside_pool']} 个零训练的执行重放格不进试验池（压力场景与重复回放不是独立训练证据）；"
        "漏计项：历史各阶段对同一份预测的多次重放没有逐场折算，沿用试验池自己的 N_eff。", "",
        f"## 4. 登记对照的配对 Bootstrap（{data['boot']['block_days']} 天循环区块 × {data['boot']['n_boot']:,} 次 × 种子 {data['boot']['seed']} × "
        f"{data['boot']['confidence']:.0%}）", "",
        "### 4.1 主检验（8 bp）", "", *CONTRAST_HEADER,
    ]
    lines += [_contrast_row(name, boot[name]) for name in data["main_contrasts"]]
    lines += ["", "主检验 ②（1,000 U 历史规则完整时的受限 A − 连续 A）缺数据、本轮不执行；5 U / 10 U 的假设情景只作诊断、不代替它。", "",
              "### 4.2 只作诊断的配对", "", *CONTRAST_HEADER]
    lines += [_contrast_row(name, boot[name]) for name in data["diagnostic_contrasts"]]
    lines += ["", "### 4.3 受限对连续（每个「路径 × 对象 × 资金档 × 最小名义」一格）", "", *CONTRAST_HEADER]
    lines += [_contrast_row(name, entry) for name, entry in data["constrained_bootstrap"].items()]
    lines += ["", "## 5. 各路径的细节", "",
              "### 5.1 B（六时点组合账户）：逐子策略（跨组中位数；损益按资金档归一）", "", *SUB_HEADER]
    lines += [_sub_row(code, facts["capital"], part) for code, facts in budget.items() for part in facts["subs"]]
    lines += [
        "",
        "| 格 | 净额成交笔数 | 内部抵消（名义） | 账户级必要减仓（名义） | 数量守恒最大误差 | 决策时点目标杠杆（合并目标 ÷ 相位数） | 小时末总名义 / 权益最大 | 子策略单币权重最大 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, facts in budget.items():
        med = facts["median"]
        lines.append(
            f"| {code} | {plain(med['n_budget_netted_fills'], 0)} | {plain(med['n_budget_internal_offset'], 0)}（{plain(med['internal_offset_notional'], 4)}） | "
            f"{plain(med['n_budget_account_reduces'], 0)}（{plain(med['account_reduce_notional'], 4)}） | {med['n_budget_max_identity_error']:.3e} | "
            f"{plain(facts['max_target_leverage'])} | {plain(facts['max_mtm_leverage'])} | {plain(facts['max_sub_symbol_weight'])} |"
        )
    lines += [
        "", "### 5.2 C（九种子集成）", "",
        "| 格 | 标记数 / 输入指纹 | 两级平均最大绝对差 | 九种子净夏普 | 近 10 折 | 累计净收益 | 年化单边换手 | 留 g1 | 留 g2 | 留 g3 | 八种子集成的极差 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, facts in data["nine"].items():
        lines.append(
            f"| {data['continuous'][code]} | {facts['n_markers']} / `{facts['fingerprint'][:12]}` | {facts['two_level_max_abs_diff']:.3e} | {plain(facts['sharpe'])} | "
            f"{plain(facts['recent_sharpe'])} | {pct(facts['total_return'], 1)} | {plain(facts['turnover'], 1)}× | "
            + " | ".join(plain(facts['loo'][f"loo_g{k}"]["sharpe"]) for k in (1, 2, 3)) + f" | {plain(facts['loo_range'])} |"
        )
    lines += [
        "", f"### 5.3 D（部分调仓，比例 {data['resize_fraction']:g}）", "",
        "| 格 | 净夏普 | 年化波动 | 年化单边换手 | 手续费 | A 路径净夏普 | A 路径年化波动 | A 路径换手 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, ref in (("D-G3F3", "G3F3-db06"), ("D-T2", "T2-db06")):
        lines.append(
            f"| {data['continuous'][code]} | {plain(kpi[code]['sharpe'])} | {pct(kpi[code]['ann_vol'], 1)} | {plain(kpi[code]['turnover'], 1)}× | {plain(kpi[code]['fees'])} | "
            f"{plain(kpi[ref]['sharpe'])} | {pct(kpi[ref]['ann_vol'], 1)} | {plain(kpi[ref]['turnover'], 1)}× |"
        )
    lines += [
        "", "### 5.4 P1：六时点交易项与并行选轮的训练登记（逐折中位数）", "",
        "| 场 | 拟合次数 | 两种选轮分歧 | Huber 选轮中位轮 | 交易项选轮中位轮 | 交易项准则改善中位 | 验证窗每相位决策样本 | 验证窗每相位成交样本 | 轮数中位 | 验证损失中位 | 子进程 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code in TRAINED_RUNS:
        facts = data["training"][code]
        pick = " / ".join(plain(facts["val_decisions"][str(hour)], 0) for hour in data["phases"]) if facts["val_decisions"] else "-"
        fill = " / ".join(plain(facts["val_fills"][str(hour)], 0) for hour in data["phases"]) if facts["val_fills"] else "-"
        lines.append(
            f"| {code}（`{facts['run_id']}`） | {facts['n_fits']} | {plain(facts['n_diverged'], 0)}（{pct(facts['diverged_share'], 1)}） | "
            f"{plain(facts['huber_best_median'], 1)} | {plain(facts['trade_best_median'], 1)} | {plain(facts['criterion_gain_median'], 4)} | {pick} | {fill} | "
            f"{plain(facts['n_epochs_median'], 1)} | {plain(facts['val_loss_median'])} | {facts['workers']} |"
        )
    lines += [
        "",
        f"验证窗每相位的样本按 {' / '.join(f'{hour:02d}' for hour in data['phases'])} UTC 排列；R0 是骨架 `{data['landed']['R0']}` 的训练结果（没有并行选轮，"
        f"这些列记「-」）；`{data['landed']['R2-db03']}` 复用 `{data['landed']['R1-db03']}` 那一场训练的并行选轮检查点，没有自己的训练登记，不单列。",
        "", "## 6. 观察项（只描述、不进判定）", "",
    ]
    for code in data["table_codes"]:
        rob, flat = data["robustness"][code], data["anti_flat"][code]
        phase_text = " / ".join(plain(rob["phases"].get(str(hour))) for hour in data["phases"]) if rob["phases"] else "不做单相位"
        lines.append(
            f"- {code}：五档净夏普 " + " / ".join(plain(rob["cost"][tag]["sharpe"]) for tag in LEVEL_TAGS if tag in rob["cost"]) + "；6 相位 "
            + phase_text + f"；平均总敞口 {plain(flat['avg_gross_exposure'])}、持仓小时占比 {pct(flat['holding_share'], 1)}、最长空仓 "
            f"{plain(flat['longest_flat_stretch_days'], 1)} 天、按成交前权益折算的换手 {plain(flat['turnover_scaled'], 1)}×、成交 {plain(flat['n_fills'], 0)} 笔"
            + ("" if data["local_facts_complete"].get(code) else "（本地明细缺失）")
        )
    lines += [
        "", "### 6.1 三段时代与三大崩盘切片（累计净收益，跨组中位 [min, max]）", "",
        "| 代码 | " + " | ".join(name for name, _, _ in c9.P13_ERAS) + " | " + " | ".join(name for name, _, _ in c9.P13_CRASHES) + " |",
        "| :--- | " + " | ".join("---:" for _ in (*c9.P13_ERAS, *c9.P13_CRASHES)) + " |",
    ]
    for code in data["table_codes"]:
        rob = data["robustness"][code]
        cells_ = [span(rob["eras"][name]["total_return"], _pct1) for name, _, _ in c9.P13_ERAS]
        cells_ += [span(rob["crashes"][name]["total_return"], _pct1) for name, _, _ in c9.P13_CRASHES]
        lines.append(f"| {code} | " + " | ".join(cells_) + " |")
    windows = fold_windows()
    lines += [
        "", "### 6.2 逐折净夏普（基准档日收益按登记的切分日历切成 21 折；跨组中位 [min, max]）", "",
        "| 代码 | " + " | ".join(name for name, _, _ in windows) + " |",
        "| :--- | " + " | ".join("---:" for _ in windows) + " |",
    ]
    for code in data["table_codes"]:
        lines.append(f"| {code} | " + " | ".join(span(data["folds"][code][name]["sharpe"], plain) for name, _, _ in windows) + " |")
    identity_diff = max((float(item["max_rel_daily_return_diff"]) for item in identity["checks"].values()), default=0.0)
    identity_sharpe = max((float(item["sharpe_diff"]) for item in identity["checks"].values()), default=0.0)
    lines += [
        "", "## 7. 登记核对（任何一项不符都会让报告拒绝生成）", "",
        f"- {data['n_cells']} 个格齐全；账务恒等式按资金档归一后的最大误差 {data['identity_max']:.3e}（上限 {IDENTITY_TOL:.0e}）；"
        "受限格只做基准档、连续数量格做全部成本档，阶段标注、路径开关（B 六时点 / D 比例 / C 一条账本）与格清单逐项相同。",
        f"- 风险预算：全部格的目标总敞口上限 {data['contract']['gross_cap']:g}×、单币 {data['contract']['single_cap']:.0%}、净敞口上限 "
        f"{data['contract']['net_cap']:.0%}，执行档与格清单逐项相同；统一 P0 执行开关全部显式打开，弱信号滤网关闭。",
        f"- 收益率不变核对：{identity['cell']}（连续数量、{data['capital_tiers'][0]:g} U）对已入库的 1.0 账本，{len(identity['checks'])} 个集成组的日收益最大相对误差 "
        f"{identity_diff:.1e}、净夏普差 {identity_sharpe:.1e}。",
        "- 预测指纹：同一对象在各路径、各资金档上的预测文件逐字节相同；C 的 189 个按折完成标记只有登记的那一个输入指纹，九份单种子预测按三个互斥种子"
        "一组的等权平均逐位复现已入库的组级预测。",
        f"- 入库运行的窗口 / 封存 / 折日历与登记一致；`{data['landed']['R2-db03']}` 用 `--reuse-alt` 复用 `{data['landed']['R1-db03']}` 的并行选轮预测；"
        "P0-A 的诊断汇总四条对象齐全。",
        _seal_line(data),
        "", "## 8. 口径说明", "",
    ]
    lines += [f"- {text}" for text in data["caveats"]] + [""]
    return "\n".join(lines)
