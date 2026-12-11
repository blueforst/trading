"""【分支二 · AI Meta-Labeling / 体制识别】——在纯规则 CTA 的候选交易之上学习“何时信、信多少”。

与分支一（``src/cta/``）共用同一份数据面板（``configs/base.yaml`` + ``src/data/``）与同一套锁定的裁判口径
（``src/judge/`` 的指标定义、成本压力测试，以及防泄露闸门 ``tests/test_anti_leakage.py``）。**两个分支互不导入**，
只经文件衔接：分支二读分支一导出的候选交易表 ``trades.csv``，产出 ``meta_multipliers.parquet`` 交给
``scripts/run_phase4_cta.py --entry-multipliers`` 回放统一账本（``tests/test_phase4_meta_ai.py`` 有 AST 静态断言锁定）。

模块（docs/PHASE4_STAGE2_SPEC.md 第 3 节；配置在 ``configs/meta_ai/``）
----------------------------------------------------------------------
* :mod:`src.meta_ai.features`：独立重算 4H 柱与趋势指标（须与 ``src.cta.signals`` 逐位相同）+ 16 个严格因果特征；
* :mod:`src.meta_ai.hmm`：纯 NumPy 的 2 态对角高斯 HMM——训练窗内 EM 拟合、按 ``er_20`` 均值锁定状态编号、
  测试期只做 Forward-Only 前向过滤（严禁 Viterbi / 前向-后向平滑）；
* :mod:`src.meta_ai.train`：12 折季度 Purged Expanding Walk-Forward（训练集严格满足 ``signal_time < T_k`` 且
  ``exit_time < T_k``）+ 锁定超参的 LightGBM + AUC / Brier / 校准分箱 / 特征重要性；
* :mod:`src.meta_ai.pipeline`：端到端编排与诊断报告（脚本入口 ``scripts/run_phase4_meta_ai.py``）。

两个分支必须在同样的样本外窗口、同样的成本档上对照；AI 分支必须显著跑赢纯规则分支才允许胜出（见根目录 AGENTS.md
与规格书第 4 节）。全部常数由规格书事前锁定，零搜参。
"""
