"""【独立 AI 线 · 端到端流水线】样本盘点与单场模型实验（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 第 2 ~ 4 节）。

脚本入口见 ``scripts/run_phase9_sample_inventory.py`` 与 ``scripts/run_phase9_indep_ai.py``。本模块只做工程编排：
全部常数来自 ``configs/indep_ai/*.yaml``（规格书锁定的值），不提供任何调参入口。

一场实验的流程
--------------
1. 只读本地 ``data/panel/``，铺成稠密数组；每月初按严格因果口径刷新成熟 Top-20 币池；
2. 在 4H 决策时钟上构造全部候选样本：168h 输入窗口的 6 通道序列与 28 维表格特征、24H 含资金费标签、入窗资格；
3. 12 折严格 Purged 滚动切分；对 3 个固定种子 ``[42, 1024, 2026]`` 各训练 12 折并拼接样本外预测
   （TCN 每折只在拟合段上估计序列标准化统计量）；
4. 每个种子用同一套成本感知滞后死区交易映射做 5 档成本的完整独立重放，另在基准档上做 6 相位日频敏感性重放；
5. 汇总：主表第 2 列报中位种子、第 3 列报 3 种子中位数与 ``[min, max]`` 区间，逐折 ``best_epoch``、集中度与冲击日诊断。

产物分两处
----------
* ``outputs/<run_id>/``（不入库）：各折样本外预测、基准档账本与成交明细、TCN 权重 ``*.pt``；
* ``reports/indep_ai/<run_id>/``（随代码入库）：运行汇总 ``summary.md`` / ``summary.json`` / ``config_snapshot.yaml``。
  样本盘点落在 ``reports/indep_ai/phase9_sample_inventory/``。

冒烟（``--smoke-test``）用合成面板跑通同一条流程（日历缩短、TCN 只训 2 轮），只写 ``outputs/``，不写 ``reports/``。

阶段十 Round 1.5（docs/PHASE10_AI_R15_SPEC.md）
----------------------------------------------
* 5 个默认关闭的开关（``window.label_mode`` 与 ``trading`` 的 4 个映射开关）全部来自配置；开关全关时与阶段九逐位一致；
* ``--reuse-preds <dir>``：只当 ``data / universe / folds / window（含 label_mode）/ model / seeds`` 六段配置与源目录
  ``config_snapshot.yaml`` 逐键一致、且全部种子的预测文件完整（行数、决策时点、合约、折号、真实标签都与当前样本表逐一相同，
  预测与波动全部有限）时才复用样本外预测、跳过训练；任何一项不符立即报错拒绝。复用的运行在 ``summary.json`` 里登记
  ``reused_predictions_from``，逐折训练诊断照抄源运行的入库汇总（那正是产出这份预测的训练）。

阶段十一（docs/PHASE11_DUAL_LINE_AUDIT_SPEC.md）
------------------------------------------------
* ``trading.funding_filter_24h_cap``（默认 ``null``）与 ``run.ensemble_groups``（默认不写）是两个默认关闭的开关，全关时与阶段十逐位一致，
  汇总与快照也不多出任何键；
* **原始预测等权集成**：``run.seeds`` 列出全部成员种子，``run.ensemble_groups`` 把它们分成互不重叠的几组（锁定为 3 组 × 3 种子）。
  每组先在 ``(折号, 决策时点, 合约)`` 主键上断言各成员的预测完全一致（无缺失、无重复、不多不少），再对**原始预测**取等权算术平均
  （``math.fsum``：与成员顺序、行顺序都无关），然后才送进 ``cs_demean`` 与交易状态机，每组只产生一条账本。汇总里的「重复单元」
  于是是集成组（代号 ``g1 / g2 …``）：``summary["seeds"]`` 列的是这些代号，成员种子与各组的集成诊断在 ``summary["ensemble"]``；
  各成员自己的逐折训练诊断照录在 ``runs[组代号]["training"]["members"]``；
* ``--reuse-preds`` 可以给出多个源目录（逗号分隔）：每个源目录各自过两道闸，全部源目录的种子取并集后必须恰好覆盖 ``run.seeds``；
* ``read_only=True``（命令行 ``--read-only-diagnostics``）额外输出只读诊断：基准档成交明细切成的持仓段按历史 24h 方向资金费负担
  分桶的损益归因、TCN 逐折训练损失，以及落盘的持仓段明细；资金费过滤开启时另有逐笔反事实的过滤专项对账表。三者都不改任何交易。

阶段十三（docs/PHASE13A_AI_UPGRADE_SPEC.md；AGENTS.md 第 6 节）
---------------------------------------------------------------
* **封存断言**：配置 ``data.sealed_from``（``p13_*`` 及以后阶段的运行必须声明，且等于 ``DEV_SEALED_FROM``）给出后，面板读取窗口的右端
  与读到的面板都必须严格早于它，否则在数据入口直接 ``ValueError``；阶段十二及以前的配置没有这个键，不经过断言，数值与快照逐位不变。

阶段十三-A2（docs/PHASE13A2_SPEC.md）
-------------------------------------
* 三个默认关闭的开关：``folds.rolling_fit_months``（滑动训练窗）、``universe.train_tier_weights``（训练池分层样本加权，拟合与早停同权）、
  ``window.extended_feature_groups``（只追加选中的扩展特征维度组）；截面 Z-score 信号 ``trading.signal_mode: cs_zscore`` 沿用阶段十二-A 的实现。
  全关时走阶段十三-A 原代码路径，阶段九 ~ 十三-A 已入库的汇总与快照逐字节复现（新键只在该配置声明了它们时才写进快照的 resolved 段）。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
import time
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from rich.console import Console

from ..config import (
    DEV_SEALED_FROM,
    REPO_ROOT,
    UTC,
    assert_sealed,
    parse_utc,
    repo_path_text,
    resolve_path,
)
from ..data.panel_builder import read_panel
from ..data.synthetic import make_synthetic_panel
from ..judge import metrics as mt
from . import backtester as bt
from . import batch2_features as b2f
from . import batch3_features as b3f
from . import blend as bld
from . import multi_horizon as mh
from . import multiscale_features as msf
from . import xsec_struct as xsf
from . import cost_aware as ca
from . import cs_loss as csl
from . import grid_5m as g5
from . import models_asym_ls as als
from . import models_cs_attn as csa
from . import models_film_ctx as fc
from . import models_mlp as mlp
from . import models_multiscale as msm
from . import models_tcn_ca as tca
from . import models_tcn_dual as dual
from . import models_tree as tr
from . import report as rp
from . import train_schedule as ts
from .dataset import (
    AUX_GROUP_LABELS,
    AUX_GROUP_NAMES,
    AUX_GROUPS,
    LABEL_ABSOLUTE,
    LABEL_RANK_GAUSS,
    LABEL_RESIDUAL,
    LABEL_VOL_ORTH,
    N_CHANNELS,
    SPLIT_TEST,
    TABLE_FEATURES,
    FoldParams,
    SampleTable,
    TrainPools,
    WindowParams,
    build_aux,
    build_folds,
    build_samples,
    extended_names,
    feature_names,
    fold_row,
    forward_aux_labels,
    rank_gauss_scale,
    read_aux_panel,
    residual_labels,
    sample_inventory,
    seq_statistics,
    split_codes,
    split_indices,
    standardize_seq,
    synthetic_aux,
)
from .models_tcn import (
    TCN,
    TcnParams,
    param_count,
    peak_rss_mb,
    save_tcn,
    train_tcn_fold,
)
from .universe import (
    DENSE_COLUMNS,
    HOUR,
    DensePanel,
    TierWeights,
    UniverseParams,
    UniverseResult,
    build_dense,
    monthly_pools,
)

CS_ATTN = csa.CS_ATTN  # 阶段二十四 Track 1B 的横截面注意力多任务网络（model.kind: mlp_cs_attn）
FILM_CTX = fc.MLP_FILM_CTX  # 阶段三十 Track 3 的体制内化 FiLM × 截面上下文 MLP（model.kind: mlp_film_ctx）
TCN_DUAL = dual.TCN_DUAL  # 阶段十五-B 第二批的双分支因果 TCN（model.kind: tcn_dual）
ASYM_LS = als.MLP_ASYM_LS  # 阶段三十二 Track 2 的多空解耦 + 路径 / 终点双挤空头网络（model.kind: mlp_asym_ls）
TCN_CA = tca.TCN_CA  # 阶段三十二 Track 3 的成本感知滚动 4H 因果序列 TCN（model.kind: tcn_ca）
P32_MODEL_KINDS: tuple[str, ...] = (ASYM_LS, TCN_CA)  # 阶段三十二的两个新架构：只定义在交易项打开的时间块成本感知路径上

INVENTORY_RUN_ID = "phase9_sample_inventory"
REPORT_FILES: tuple[str, ...] = ("summary.md", "summary.json", "config_snapshot.yaml")
MODEL_LABELS: dict[str, str] = {tr.RIDGE: "B1 岭回归", tr.LGBM: "B2 LightGBM", tr.CATBOOST: "B3 CatBoost", TCN: "因果 TCN",
                                tr.BLEND: "B2 LightGBM + B3 CatBoost 等权集成", mlp.MLP_SINGLE: "G2-S 单任务 MLP",
                                mlp.MLP_MULTITASK: "G2-P 多任务 MLP", dual.TCN_DUAL: "阶段十五-B 双分支因果 TCN",
                                csa.CS_ATTN: "阶段二十四 横截面注意力多任务网络", msm.MLP_MULTISCALE: "阶段二十八 原生多尺度多头网络",
                                fc.MLP_FILM_CTX: "阶段三十 体制内化 FiLM × 截面上下文 MLP",
                                ASYM_LS: "阶段三十二 多空解耦 + 路径/终点双挤空头网络", TCN_CA: "阶段三十二 成本感知滚动 4H 因果序列 TCN"}
EPOCH_LABELS: dict[str, str] = {tr.RIDGE: "迭代", tr.LGBM: "提升轮", tr.CATBOOST: "提升轮", TCN: "训练轮", tr.BLEND: "提升轮",
                                mlp.MLP_SINGLE: "训练轮", mlp.MLP_MULTITASK: "训练轮", dual.TCN_DUAL: "训练轮", csa.CS_ATTN: "训练轮",
                                msm.MLP_MULTISCALE: "训练轮", fc.MLP_FILM_CTX: "训练轮", ASYM_LS: "训练轮", TCN_CA: "训练轮"}
MODEL_KINDS: tuple[str, ...] = (tr.RIDGE, tr.LGBM, tr.CATBOOST, TCN, tr.BLEND, mlp.MLP_SINGLE, mlp.MLP_MULTITASK, dual.TCN_DUAL, csa.CS_ATTN, msm.MLP_MULTISCALE,
                                ASYM_LS, TCN_CA, fc.MLP_FILM_CTX)  # 阶段三十的登记断言锁定了 mlp_film_ctx 的末位：阶段三十二的两个新架构插在它之前（登记只按成员判定，与次序无关）
MLP_KINDS: tuple[str, ...] = mlp.MLP_KINDS
PARAM_KINDS: tuple[str, ...] = (*MLP_KINDS, dual.TCN_DUAL, csa.CS_ATTN, msm.MLP_MULTISCALE, ASYM_LS, TCN_CA, fc.MLP_FILM_CTX)  # 参数量另与逐折登记的实际可训练张量元素总数核对的模型；末位同 MODEL_KINDS
BLEND_MEMBERS: tuple[str, ...] = (tr.LGBM, tr.CATBOOST)  # 双树集成的两个子模型
BLEND_WEIGHT = 0.5  # 50% LightGBM + 50% CatBoost（规格书 3 实验 3 锁定）
SEEDS: tuple[int, ...] = (42, 1024, 2026)
SMOKE_START = datetime(2024, 1, 1, tzinfo=UTC)  # 冒烟日历：合成面板 2024-01-01 起，拟合 2024-07-01 起，样本外 2024-07-20 ~ 2024-09-19
SMOKE_FIT_START = datetime(2024, 7, 1, tzinfo=UTC)
SMOKE_OOS_START = datetime(2024, 7, 20, tzinfo=UTC)
SMOKE_OOS_END = datetime(2024, 9, 19, 23, tzinfo=UTC)
SMOKE_PANEL: dict[str, Any] = {"n_symbols": 30, "n_hours": 24 * 263, "start": SMOKE_START, "seed": 7}
TCN_PARAM_KEYS: tuple[str, ...] = (
    "channels", "batch_size", "eval_batch_size", "max_epochs", "patience", "lr", "weight_decay", "grad_clip", "t_max", "eta_min",
    "dropout", "huber_delta", "device",
)
STAGE_P10 = "阶段十独立 AI 线 Round 1.5"  # 任一阶段十开关开启的运行：summary["stage"]，报告抬头的标题取自它
STAGE_P11 = "阶段十一独立 AI 线双路归因"  # 任一阶段十一开关开启的运行
STAGE_P12A = "阶段十二-A 独立 AI 线 R_N2 零重训复活检验"  # run.name 以 p12a_ 开头或开启 cs_zscore 的运行（只改报告抬头的阶段标注）
STAGE_P13 = "阶段十三-A 独立 AI 线特征、币池与风控升级"  # 任一阶段十三-A 开关开启的运行
STAGE_P13A2 = "阶段十三-A2 独立 AI 线三点精准手术"  # 任一阶段十三-A2 开关开启、或 run.name 以 p13a2_ 开头的运行（只改报告抬头的阶段标注）
STAGE_P14 = "阶段十四-G2 第二代 AI 量化研究"  # run.name 以 p14_ 开头的运行（阶段十四的抬头标注；不改变阶段九 ~ 十三的任何数值）
STAGE_P15 = "阶段十五-B 多任务 MLP 扩容与 5 分钟时序验证"  # run.name 以 p15_ 开头的运行（只改报告抬头的阶段标注）
STAGE_P16 = "阶段十六 换手归因与交易成本感知训练"  # run.name 以 p16_ 开头的运行（只改报告抬头的标注；不改任何数值）
STAGE_P17 = "阶段十七-ENG 缩放后死区修复的零重训验证"  # run.name 以 p17_ 开头的运行（只改报告抬头的标注；不改任何数值）
STAGE_P18 = "阶段十八 执行敞口核查与低换手模型研究"  # run.name 以 p18_ 开头、或打开订单复核 / 主动调仓日历的运行（只改报告抬头的标注；不改任何数值）
STAGE_P19 = "阶段十九 交易奖励函数与持仓决策（24H 双路径增量价值）"  # run.name 以 p19_ 开头、或打开保守订单复核的运行（只改报告抬头的标注）
STAGE_P20 = "阶段二十 C2-fix 降换手与压极差专项攻关"  # run.name 以 p20_ 开头、或打开弱信号滤网的运行（只改报告抬头的标注；不改任何数值）
STAGE_P21 = "阶段二十一 梯度平衡治本（降 lambda_gross 压极差）与多进程训练提速"  # run.name 以 p21_ 开头的运行（只改报告抬头的标注；不改任何数值）
STAGE_P22 = "阶段二十二 千 U 永续合约执行与 AI 稳定性修复"  # run.name 以 p22_ 开头、或打开离散数量成交的运行（只改报告抬头的标注；不改任何数值）
STAGE_P23 = "阶段二十三 Batch 2 正交扩维、因果 Regime 缩放与异构预测融合"  # run.name 以 p23_ 开头、或打开 Batch 2 特征组 / Regime 缩放的运行（只改报告抬头的标注；不改任何数值）
STAGE_P25 = "阶段二十五 正交新支柱扩张（中市值 / 短周期 / Carry 扩容）与多支柱联合统一账户 Q_v3"  # run.name 以 p25_ 开头的运行：运行名前缀优先于开关标签（研发团队裁决，规格书 Step 0；只改报告抬头的标注）
STAGE_P26 = "阶段二十六 慢周期 72H / 168H 异构 AI、干净版 Carry 10%、PCA / OU 统计套利与 5 年 Q_v2 / Q_v3 大考"  # run.name 以 p26_ 开头的运行：运行名前缀优先于开关标签（研发团队裁决，口径 K26-16；只改报告抬头的标注）
STAGE_P27 = "阶段二十七 168H / 72H 量纲修复、量纲对齐 168H MLP 与 336H 周期探顶、闲置保证金机会型 Carry 10%、双周期 AI Q_v3 双窗大考与容量审计"  # run.name 以 p27_ 开头的运行：运行名前缀优先于开关标签（docs/PHASE27_REGISTER.md 口径 K27-14；只改报告抬头的标注）
STAGE_P28 = "阶段二十八 零重训信号层大小周期融合、14 维跨尺度长周期特征与适度扩容（~55k）原生多尺度神经网络 mlp_multiscale"  # run.name 以 p28_ 开头的运行：运行名前缀优先（docs/PHASE28_REGISTER.md 口径 K28-16；只改报告抬头的标注）
STAGE_P29 = "阶段二十九 跨市场正交数据源（Batch 3）、纯规则宏观 / 衍生品择时、跨体制组合杠铃、R1_B3 跨市场 Regime 缩放与 Q_v3 条件运行"  # run.name 以 p29_ 开头的运行：运行名前缀优先（docs/PHASE29_REGISTER.md 口径 K29-22；只改报告抬头的标注）
STAGE_P30 = "阶段三十 架构重构第一弹：外审缺陷清零、慢入快出不对称执行、月度滚动与指数时间衰减、体制内化 FiLM MLP 与 Q_v4 条件运行"  # run.name 以 p30_ 开头的运行：运行名前缀优先（docs/PHASE30_REGISTER.md；只改报告抬头的标注）
STAGE_P32 = "阶段三十二 纯架构突破旗舰轮：多批分时与暴跌防线、多空解耦与挤空风控、原始序列 TCN 第三家族"  # run.name 以 p32_ 开头的运行：运行名前缀优先（docs/PHASE32_REGISTER.md；只改报告抬头的标注）
STAGE_P33 = "阶段三十三 千 U 纯永续实盘化与小资金专属增益（纯永续 3 支柱 / 逐币币安过滤器 / 弃大市值与空头缩放 / p_sq 正交化 / tcn cs_zscore）"  # run.name 以 p33_ 开头的运行：运行名前缀优先（docs/PHASE33_REGISTER.md；只改报告抬头的标注）
STAGE_P34 = "阶段三十四 15 小时旗舰实盘与架构双轨轮（因果可执行预算守卫 / 8 维内生结构特征 / cs_vol_orth 波动率正交标签 / 离线模拟盘 v2）"  # run.name 以 p34_ 开头的运行：运行名前缀优先（docs/PHASE34_REGISTER.md；只改报告抬头的标注）
PHASE28_WINDOW_KEY = msf.WINDOW_KEY  # 阶段二十八 Track 2 的 window 键（同样单独解析、挂在 AiParams 上；口径 K28-7）
PHASE34_WINDOW_KEY = xsf.WINDOW_KEY  # 阶段三十四 Track 2 开关 A 的 window 键（同样单独解析、挂在 AiParams 上；口径 K34-3）
PHASE23_WINDOW_KEY = "batch2_feature_groups"  # 阶段二十三 Track 1 的 window 键（WindowParams 住在锁定的 dataset.py 里：单独解析、挂在 AiParams 上；口径 K9）
PHASE23_DATA_KEYS: tuple[str, ...] = ("batch2_panel_dir",)  # 阶段二十三新增的 data 键（缺省 outputs/p23_dev_batch2_panel；特征组关闭时 None）
PHASE29_DATA_KEYS: tuple[str, ...] = ("batch3_panel_dir",)  # 阶段二十九 Track 4A 新增的 data 键（缺省 outputs/p29_dev_batch3_panel；b3_core 与 R1_B3 都关闭时 None）
BLEND_MODE = bld.BLEND_MODE  # 阶段二十三 Track 2：--blend-preds 的性质（两个源运行的组级预测做截面 Z-score 50 / 50 融合，不训练）
BLEND_IGNORED_PREFIXES: tuple[str, ...] = ("model.", "batch2", "batch3", "multiscale")  # 融合的两个源在这些键上允许不同（模型、Batch 2 / 3 特征组、跨尺度长周期特征——正是「异构」）
PHASE10_WINDOW_KEYS: tuple[str, ...] = ("label_mode",)  # 阶段十新增的 window 键（默认值 = 阶段九原口径）
PHASE13_WINDOW_KEYS: tuple[str, ...] = ("extended_features", "cs_rank_pool")  # 阶段十三-A 新增的 window 键（默认值 = 关闭）
PHASE13_UNIVERSE_KEYS: tuple[str, ...] = ("train_top_n", "train_min_adv_usd")  # 阶段十三-A 新增的 universe 键（默认值 = 不解耦）
PHASE13_DATA_KEYS: tuple[str, ...] = ("aux_panel_dir",)  # 阶段十三-A 新增的 data 键（缺省 None = 不读扩展面板）
PHASE15_DATA_KEYS: tuple[str, ...] = ("grid_5m_dir",)  # 阶段十五-B 第二批新增的 data 键（缺省 None；model.kind: tcn_dual 必给）
PHASE13_DIAGNOSTIC_KEYS: tuple[str, ...] = ("feature_importance",)  # 阶段十三-A 新增的 diagnostics 键（缺省 False）
PHASE13A2_FOLD_KEYS: tuple[str, ...] = ("rolling_fit_months",)  # 阶段十三-A2 新增的 folds 键（缺省 None = 扩张窗）
PHASE13A2_UNIVERSE_KEYS: tuple[str, ...] = ("train_tier_weights",)  # 阶段十三-A2 新增的 universe 键（缺省 None = 等权）
PHASE25_UNIVERSE_KEYS: tuple[str, ...] = ("rank_min",)  # 阶段二十五 Track 1 新增的 universe 键（缺省 1 = 不切片；快照只在配置声明且 > 1 时写入）
PHASE13A2_WINDOW_KEYS: tuple[str, ...] = ("extended_feature_groups",)  # 阶段十三-A2 新增的 window 键（缺省 None = 全部 20 维）
TIER_WEIGHT_KEYS: tuple[str, ...] = ("trade_pool", "extra_pool")  # universe.train_tier_weights 里允许的键
WEIGHTED_MODELS: tuple[str, ...] = (tr.LGBM, tr.CATBOOST, tr.BLEND)  # 分层样本权重只定义在这几类模型上（岭回归与 TCN 不加权）
PHASE30_FOLD_KEYS: tuple[str, ...] = ("time_decay_half_life_days",)  # 阶段三十 Track 2 新增的 folds 键（缺省 None = 等权；docs/PHASE30_REGISTER.md 口径 K30-6）
DECAY_MODELS: tuple[str, ...] = (tr.LGBM, mlp.MLP_MULTITASK, fc.MLP_FILM_CTX)  # 指数时间衰减只定义在 LightGBM 与带 cost_aware 块的 MLP 上（口径 K30-6）
PHASE15_RUN_KEYS: tuple[str, ...] = ("fold_cache",)  # 阶段十五-B 新增的 run 键（缺省 False = 不写按折完成标记、不续跑）
PHASE15_DIAGNOSTIC_KEYS: tuple[str, ...] = ("training_curves",)  # 阶段十五-B 新增的 diagnostics 键（缺省 False = 不记同口径训练曲线）
FOLD_CACHE_DIR = "fold_cache"  # outputs/<run_id>/fold_cache/：按 (种子, 折) 的完成标记
FOLD_CACHE_FORMAT = 3  # 按折完成标记的文件内格式：2 = 带文件内元数据（P0-3）；3 = 另带主预测 / 对照预测 / 逐折训练登记的哈希（返工 11）
RETIRED_FORMATS: tuple[int, ...] = (2,)  # 已知的旧格式（没有内容哈希）：不报错，移到 legacy_unknown/ 保留、不再续用
LEGACY_CACHE_DIR = "legacy_unknown"  # fold_cache/legacy_unknown/：旧版来源不明的标记单独保留，禁止静默续接
STALE_CACHE_DIR = "stale"  # fold_cache/stale/：输入指纹不同的标记（参数改过的另一个实验）移到这里
REQUIRED_CACHE_ARRAYS: dict[tuple[str, bool], tuple[str, ...]] = {  # 修订 01 Part B P1-1：按 (model.kind, 并行选轮) 声明的按折完成标记必需数组
    (ASYM_LS, False): ("squeeze",),  # mlp_asym_ls 的测试段挤空概率（主检查点）
    (ASYM_LS, True): ("squeeze", "squeeze_alt"),  # 并行选轮（select_by_trade / cs_loss）时另必含对照检查点的挤空概率
}
PROBABILITY_ARRAYS: tuple[str, ...] = ("squeeze", "squeeze_alt")  # 必须是与测试段行号等长、全有限、落在 [0, 1] 的一维 float64
PHASE_RUN_ID = re.compile(r"^p(\d+)(?:[a-z]+\d*)?_")  # run.name 的阶段号：p12a_ / p13a_ / p13a2_ 这类带字母、数字后缀的阶段名都认
CRASH_GUARD_KEYS: tuple[str, ...] = ("enabled", "drop_24h", "drawdown_72h", "depeg")  # trading.crash_guard 里允许的键
REUSE_SECTIONS: tuple[str, ...] = ("data", "universe", "folds", "window", "model", "seeds")  # --reuse-preds 逐键核对的六段配置
REUSE_MODE = "frozen_predictions_replay"  # --reuse-preds 的性质：冻结预测后按当前执行参数回放（不是续训同一实验）
PREDICTION_COLUMNS: tuple[str, ...] = ("timestamp", "symbol", "fold", "y_true", "y_hat", "sigma_day")
RUN_KEYS: tuple[str, ...] = ("name", "seeds", "output_dir", "reports_dir", "ensemble_groups", "reuse_manifest", "fold_cache")  # run 段允许的键（最后一项阶段十四-G2 新增）
REUSE_MANIFEST_KEYS: tuple[str, ...] = ("dir", "sha256")  # run.reuse_manifest 里允许的键：预测源目录 + 文件 SHA-256 指纹表
ENSEMBLE_MIN_MEMBERS = 2  # 一个集成重复组至少有几个成员
GROUP_PREFIX = "g"  # 集成重复组的代号：g1 / g2 / g3（汇总里 runs 的键）


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
def _section(cfg: dict[str, Any], name: str, allowed: set[str] | None = None) -> dict[str, Any]:
    node = cfg.get(name)
    if not isinstance(node, dict):
        raise ValueError(f"配置缺少 `{name}` 段")
    if allowed is not None and (extra := set(node) - allowed):
        raise ValueError(f"`{name}` 段有未约定的键: {sorted(extra)}")
    return node


@dataclass(frozen=True)
class CostParams:
    """永续单边四档（含基准）与小资金 Maker 专项档（常规调仓 / 缺线强平）。"""

    fee_one_way: float = 0.0008
    stress_levels: tuple[float, ...] = (0.0005, 0.0008, 0.0010, 0.0015)
    maker_one_way: float = 0.0003
    maker_taker_one_way: float = 0.0008

    def __post_init__(self) -> None:
        if min(self.fee_one_way, *self.stress_levels, self.maker_one_way, self.maker_taker_one_way) < 0:
            raise ValueError("费率必须 >= 0")
        if self.fee_one_way not in self.stress_levels:
            raise ValueError("基准 fee_one_way 必须是 stress_levels 之一")

    @property
    def base_tag(self) -> str:
        return f"{self.fee_one_way:.4%}"

    @property
    def levels(self) -> dict[str, bt.CostSpec]:
        return bt.cost_levels(self.fee_one_way, self.stress_levels, self.maker_one_way, self.maker_taker_one_way)

    @property
    def order(self) -> list[str]:
        return [f"{cost:.4%}" for cost in sorted(self.stress_levels)] + [bt.MAKER]


@dataclass(frozen=True)
class AiParams:
    run_name: str
    run_id: str
    seeds: tuple[int, ...]
    output_dir: Path
    reports_dir: Path
    panel_dir: Path
    data_start: datetime
    data_end: datetime
    btc_symbol: str
    universe: UniverseParams
    window: WindowParams
    folds: FoldParams
    model_kind: str
    model_params: Any
    rules: bt.TradingRules
    cost: CostParams
    shock_top_quantile: float
    ensemble_groups: tuple[tuple[int, ...], ...] | None = None  # 阶段十一：原始预测等权集成的分组（None = 不集成，每个种子各一条账本）
    sealed_from: datetime | None = None  # 阶段十三：数据入口的封存断言（配置 data.sealed_from；None = 阶段十二及以前的运行，不断言）
    aux_panel_dir: Path | None = None  # 阶段十三-A：扩展特征面板（扩展特征或崩盘防线开启时必给）
    feature_importance: bool = False  # 阶段十三-A：逐折记录树模型的 gain 占比（只读诊断，不改任何交易）
    training_curves: bool = False  # 阶段十五-B：diagnostics.training_curves，逐折记录同口径（eval 模式）训练曲线的摘要
    fold_cache: bool = False  # 阶段十五-B：run.fold_cache，按 (种子, 折) 落盘完成标记与输入指纹，支持断点续跑
    grid_5m_dir: Path | None = None  # 阶段十五-B 第二批：严格 5 分钟时间网格目录（data.grid_5m_dir；model.kind: tcn_dual 必给）
    cost_aware: ca.CostAwareParams | None = None  # 阶段十六：交易成本感知训练的常数（model.params.cost_aware；None = 关闭 = 阶段十五及以前的原路径）
    reuse_manifest: dict[str, Any] | None = None  # 阶段十四-G2：复用已有预测源目录与文件 SHA-256 指纹（配置里显式声明，启动前校验）
    train_schedule: ts.TrainSchedule | None = None  # 阶段十八 P1：训练安排的三个开关（None = 全关 = 阶段十七及以前的原路径）
    short_slope_fixed: bool = False  # 阶段十九 P0：持空代理梯度符号修正（model.params.short_slope_fixed；缺省 false = 阶段十六原行为，只配 cost_aware）
    cs_loss: csl.CsLossParams | None = None  # 阶段十九 P1-B：横截面损失开关（model.params.cs_loss；None = 关闭 = 阶段十六原路径）
    trade_phases: ca.TradePhases | None = None  # 阶段二十二 P1：训练交易项的相位与并行选轮开关（model.params.trade_phases / select_by_trade；None = 关闭 = 单时点原路径）
    batch2_groups: tuple[str, ...] | None = None  # 阶段二十三 Track 1：window.batch2_feature_groups 解析后的特征组（None = 关闭）
    batch2_panel_dir: Path | None = None  # 阶段二十三：Batch 2 开发特征面板目录（特征组关闭时 None；Regime 缩放打开时缺省同上）
    multiscale_features: bool = False  # 阶段二十八 Track 2：window.multiscale_features 解析后的开关（False = 关闭 = 阶段二十七及以前的原路径）
    xsec_struct: bool = False  # 阶段三十四 Track 2 开关 A：window.xsec_struct_features 解析后的开关（False = 关闭 = 阶段三十三及以前的原路径）
    batch3_panel_dir: Path | None = None  # 阶段二十九 Track 4A：Batch 3 开发宏面板目录（b3_core 特征组与 R1_B3 都关闭时 None；打开时缺省 outputs/p29_dev_batch3_panel）

    @property
    def parallel_selection(self) -> bool:
        """训练函数会返回并行选轮对照的测试预测（阶段十九 P1-B 的 cs_loss / 阶段二十二 P1 的 select_by_trade）。"""
        return getattr(self, "cs_loss", None) is not None or (
            getattr(self, "trade_phases", None) is not None and self.trade_phases.select_by_trade
        )

    @property
    def phase15(self) -> bool:
        """任一阶段十五-B 开关开启（同口径训练曲线 / 按折完成标记）；全关时走阶段十四原代码路径。"""
        return self.training_curves or self.fold_cache

    @property
    def phase16(self) -> bool:
        """任一阶段十六开关开启（不反手对照 / 交易成本感知训练）；全关时走阶段十五及以前的原代码路径。"""
        return self.rules.no_reversal or self.cost_aware is not None

    @property
    def n_table_features(self) -> int:
        """表格特征的真实列数（28 维 + 实际追加的扩展特征列 + 阶段二十三的 Batch 2 特征列 + 阶段二十八的 14 维跨尺度长周期特征列）。"""
        return len(TABLE_FEATURES) + len(self.n_extended) + len(self.batch2_names) + (msf.FEATURE_COUNT if self.multiscale_features else 0) + (xsf.N_XSEC_STRUCT if self.xsec_struct else 0)

    @property
    def table_feature_names(self) -> tuple[str, ...]:
        return feature_names(self.window.extended_features, self.window.extended_feature_groups) + self.batch2_names + (msf.FEATURES if self.multiscale_features else ()) + (xsf.FEATURES if self.xsec_struct else ())

    @property
    def batch2_names(self) -> tuple[str, ...]:
        """阶段二十三 Track 1：实际追加的 Batch 2 特征列（``window.batch2_feature_groups`` 关闭时为空）。"""
        return b2f.feature_names(self.batch2_groups)

    @property
    def phase23(self) -> bool:
        """任一阶段二十三开关开启（Batch 2 特征组 / 因果 Regime 缩放）；全关时与阶段二十二-FIX 逐位一致。"""
        return self.batch2_groups is not None or self.rules.phase23

    @property
    def phase28(self) -> bool:
        """任一阶段二十八开关开启（14 维跨尺度长周期特征）；全关时与阶段二十七及以前逐位一致。"""
        return self.multiscale_features

    @property
    def n_days(self) -> int:
        return int((self.folds.oos_end.date() - self.folds.oos_start.date()).days) + 1

    @property
    def n_months(self) -> float:
        """样本外窗口的月数（30.4375 天 / 月，与换手口径相同）。"""
        return self.n_days / 30.4375

    @property
    def model_label(self) -> str:
        return MODEL_LABELS[self.model_kind]

    @property
    def phase10(self) -> bool:
        """任一阶段十开关开启（残差标签或 4 个交易映射开关之一）；全关时这场运行与阶段九同口径。"""
        return self.rules.phase10 or self.window.label_mode != LABEL_ABSOLUTE

    @property
    def phase11(self) -> bool:
        """任一阶段十一开关开启（历史资金费负担过滤或原始预测等权集成）。"""
        return self.rules.phase11 or self.ensemble_groups is not None

    @property
    def phase13(self) -> bool:
        """任一阶段十三-A / A2 开关开启（训练池解耦 / 崩盘防线 / 扩展特征 / 排序高斯标签 / 双树集成 / 滑动窗 / 分层加权 / 特征分组）；全关时与阶段十二逐位一致。"""
        return (
            self.universe.train_top_n is not None or self.rules.phase13 or self.window.extended_features
            or self.window.label_mode == LABEL_RANK_GAUSS or self.model_kind == tr.BLEND or self.phase13a2
        )

    @property
    def phase13a2(self) -> bool:
        """任一阶段十三-A2 开关开启（滑动训练窗 / 训练池分层加权 / 扩展特征分组）。"""
        return (
            self.folds.rolling_fit_months is not None or self.universe.train_tier_weights is not None
            or self.window.extended_feature_groups is not None
        )

    @property
    def phase14(self) -> bool:
        """阶段十四-G2 的决策线 D1 校准开启（``trading.calibration``）；或三个 MLP 语音（G2-S / G2-P）。"""
        return self.rules.phase14 or self.model_kind in ("mlp_single", "mlp_multitask")

    @property
    def n_extended(self) -> tuple[str, ...]:
        """实际追加的扩展特征列（``extended_features`` 关闭时为空；开启且未分组时是全部 20 维，分组时只有选中的维度组）。"""
        return extended_names(self.window.extended_feature_groups) if self.window.extended_features else ()

    @property
    def needs_aux(self) -> bool:
        """要不要读扩展面板：扩展特征、崩盘防线或阶段三十四的 8 维结构特征（基差两维读 premium_close）开启时才读。"""
        return self.window.extended_features or self.rules.crash_guard is not None or self.xsec_struct

    @property
    def repetitions(self) -> tuple[str, ...]:
        """汇总里各个重复单元的键：单模型是种子编号，集成是该组的代号（``g1 / g2 …``）。"""
        if self.ensemble_groups is None:
            return tuple(str(seed) for seed in self.seeds)
        return tuple(f"{GROUP_PREFIX}{k + 1}" for k in range(len(self.ensemble_groups)))

    def config_line(self) -> str:
        """报告抬头里的模型与交易规则一行（阶段十 / 阶段十一开关全关时与阶段九逐字符相同）。"""
        rules = self.rules
        switches = []
        if rules.signal_mode == bt.CS_ZSCORE:  # 阶段十二-A：门槛是 Z-score 的倍数，下面按 σ 写出
            switches.append(
                f"预测单时点横截面 Z-score（cs_zscore；至少 {bt.CS_ZSCORE_MIN_MEMBERS} 个有效预测且样本标准差 > {bt.CS_ZSCORE_STD_FLOOR:g}）"
            )
        elif rules.signal_mode != bt.RAW:
            switches.append("预测单时点去均值（cs_demean）")
        if rules.weight_state_mode != bt.TARGET:
            switches.append("状态机读盯市权重（mtm）")
        if rules.net_exposure_cap is not None:
            switches.append(f"净敞口上限 {rules.net_exposure_cap:.2f}")
        if rules.portfolio_vol_target_ann is not None:
            switches.append(
                f"组合波动目标 {rules.portfolio_vol_target_ann:.0%}（最近 {rules.portfolio_vol_lookback_days} 个已闭合日收益、"
                f"至少 {rules.portfolio_vol_min_days} 天，缩放系数截断 [{rules.portfolio_vol_scale_min:g}, {rules.portfolio_vol_scale_max:.2f}]）"
            )
        if rules.funding_filter_24h_cap is not None:
            switches.append(
                f"历史 {bt.FUNDING_FILTER_HOURS}h 方向资金费负担过滤（阈值 {rules.funding_filter_24h_cap:.4%}，全部成本档不变）"
            )
        if rules.calibration is not None:  # 阶段十四-G2 D1
            cal = rules.calibration
            switches.append(
                f"决策线 D1 因果线性收益校准（折前只用更早测试折、同一 UTC 小时、t+24h ≤ T_test 的截面，beta 截断 "
                f"[{cal.beta_min:g}, {cal.beta_max:g}]，冷启动 {cal.min_days} 天且 {cal.min_samples} 样本否则 beta=1）"
            )
        if rules.crash_guard is not None:  # 阶段十三-A
            guard = rules.crash_guard
            switches.append(
                f"崩盘 / 脱锚接飞刀防线（已闭合 {bt.CRASH_GUARD_HOURS}h 窗口：24h 收益 ≤ {guard.drop_24h:.0%}、72h 回撤 ≤ {guard.drawdown_72h:.0%}、"
                f"标记-指数脱锚 ≥ {guard.depeg:.0%}；只拦新开多仓）"
            )
        if rules.no_reversal:  # 阶段十六不反手对照（默认关闭：关闭时这一行不存在，旧配置的 config_line 逐字节不变）
            switches.append("不反手对照（状态机的反手改为只平旧仓，下一次决策按原规则重新判断）")
        if rules.deadband_post_scale:  # 阶段十七-ENG 缩放后死区（默认关闭：关闭时这一行不存在）
            switches.append(f"缩放后死区（同向调仓的死区比较在账户级缩放之后，差不超过 {rules.rebalance_deadband:g} 不发指令）")
        if rules.order_risk_review:  # 阶段十八 P0 订单复核（默认关闭：关闭时这一行不存在）
            switches.append("订单复核（账户级约束之后检查最后一版有效订单：先压缩加重违规的新增，再让可成交仓位做必要减仓；冻结仓位不动）")
        if rules.order_review_conservative:  # 阶段十九 P0 保守订单复核（默认关闭：关闭时这一行不存在）
            switches.append("保守订单复核（不读当小时有效性；未确认订单不释放额度，按最坏上/下侧与总名义最坏情形检查）")
        if rules.decision_stride_days > 1:  # 阶段十八 主动调仓日历（默认关闭：关闭时这一行不存在）
            switches.append(
                f"主动调仓日历（每 {rules.decision_stride_days} 个自然日只有相位 {rules.decision_day_phase} 读预测、走状态机，锚点 "
                f"{bt.REBALANCE_ANCHOR.isoformat()} UTC；其余日子只做风险控制）"
            )
        if rules.phase20:  # 阶段二十 弱信号滤网（默认关闭：关闭时这一行不存在）
            switches.append(
                f"弱信号滤网（有可选新腿候选的决策日，|score| 最小的候选不高于过去 {rules.weak_entry_filter_lookback_days} 个已完成决策日里同 kind "
                f"候选 |score| 的 {rules.weak_entry_filter_quantile:.0%} 分位即拒绝该笔新腿；历史不足 {rules.weak_entry_filter_lookback_days} 日不拒）"
            )
        if rules.phase22:  # 阶段二十二 P0-B 离散数量成交（默认关闭：关闭时这一行不存在）
            switches.append(
                f"离散数量成交（新增风险的最小名义 {rules.min_notional:g} U、只减仓{'不豁免' if rules.min_notional_strict else '豁免'}"
                + (f"、数量步长 {rules.qty_step:g}" if rules.qty_step is not None else "") + (f"、保证金率 {rules.margin_rate:g}" if rules.margin_rate is not None else "")
                + "；成交之后按实际持仓复核净敞口与总名义）"
            )
        if rules.exchange_filter_profile is not None:  # 阶段三十三 Track 1B 逐币交易所过滤器（默认关闭）
            switches.append(f"逐币交易所过滤器（档案 {rules.exchange_filter_profile}；离散成交按逐币 minNotional / stepSize，只减仓 reduceOnly 豁免）")
        if rules.exclude_top_adv_k > 0:  # 阶段三十三 Track 2A（默认关闭）
            switches.append(f"月初剔除 ADV 前 {rules.exclude_top_adv_k} 名（严格因果 30d adv_rank；已持仓退池）")
        if float(rules.short_weight_scale) != 1.0:  # 阶段三十三 Track 2B（默认关闭）
            switches.append(f"空头初始权重 × {rules.short_weight_scale:g}（map_targets 之前；多头与平仓不变）")
        if rules.phase_budget is not None:  # 阶段二十二 P0-C 的 B（默认关闭：关闭时这一行不存在）
            switches.append(f"六时点组合账户（{' / '.join(f'{hour:02d}' for hour in rules.phase_budget)} UTC；{bt.PHASE_BUDGET_RULE}）")
        if rules.resize_fraction is not None:  # 阶段二十二 P0-C 的 D
            switches.append(f"部分调仓（比例 {rules.resize_fraction:g}；{bt.RESIZE_FRACTION_RULE}）")
        if rules.phase30:  # 阶段三十 Track 1 的慢入快出（默认关闭：关闭时这一行不存在）
            switches.append(
                f"慢入快出（开仓 {format(rules.open_fraction, 'g') if rules.open_fraction is not None else '1'}×、"
                f"同向加仓 {format(rules.resize_fraction, 'g') if rules.resize_fraction is not None else '1'}×、"
                f"同向减仓 {format(rules.resize_reduce_fraction, 'g') if rules.resize_reduce_fraction is not None else format(rules.resize_fraction, 'g') if rules.resize_fraction is not None else '1'}×；"
                f"{bt.ASYMMETRIC_EXEC_RULE}）"
            )
        if rules.phase23:  # 阶段二十三 Track 0 的因果 Regime 缩放（默认关闭：关闭时这一行不存在）
            switches.append(
                f"因果 Regime 缩放（{bt.REGIME_CODE[rules.regime_scale_mode]}；{b2f.regime_rule(rules.regime_scale_mode)}；DefiLlama 滞后 T−{rules.regime_defillama_lag}）"
            )
        if rules.phase_budget_allow_regime_resize:  # 阶段三十二 Track 1A（默认关闭：关闭时这一行不存在）
            switches.append("多批分时组合账户兼容 Regime 缩放与部分调仓（phase_budget_allow_regime_resize：R0_DEF 系数与 resize_fraction 同一步进每个到期子策略的目标）")
        if rules.selloff:  # 阶段三十二 Track 1B 的因果暴跌防线（默认关闭：关闭时这一行不存在）
            switches.append(
                f"因果暴跌防线（决策时点 BTC 168h 收益 < {rules.selloff_btc_7d_thresh:.0%} 时空仓新开的目标权重乘 {rules.selloff_open_fraction:g}；{bt.SELLOFF_RULE}）"
            )
        if rules.pred_ema_halflife_days is not None:  # 阶段二十七 Track 1 因果预测平滑（默认关闭：关闭时这一行不存在）
            switches.append(f"因果预测平滑（半衰期 {rules.pred_ema_halflife_days:g} 天；{bt.PRED_EMA_RULE}）")
        if self.cost_aware is not None:  # 阶段十六交易成本感知训练（默认关闭：关闭时这一行不存在）
            switches.append(f"交易成本感知训练（{self.cost_aware.chunk_days} 日时间块逐块一步，λ_f = {self.cost_aware.lambda_fee:g}、λ_g = {self.cost_aware.lambda_gross:g}"
                            + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "）")
        if getattr(self, "cs_loss", None) is not None:  # 阶段十九 P1-B 横截面损失（默认关闭：关闭时这一行不存在）
            switches.append(self.cs_loss_text())
        if self.trade_phases_text():  # 阶段二十二 P1 六时点交易项 / 并行选轮（默认关闭：关闭时这一行不存在）
            switches.append(self.trade_phases_text())
        if self.window.label_mode == LABEL_RANK_GAUSS:
            label = "标签 cs_rank_gauss（单时间戳横截面排序高斯化，折内缩放）；"
        else:
            label = f"标签 {self.window.label_mode}（单时间戳横截面去均值）；" if self.window.label_mode != LABEL_ABSOLUTE else ""
        if self.universe.train_top_n is not None:
            switches.append(
                f"训练池 Top-{self.universe.train_top_n}（ADV ≥ {self.universe.train_min_adv_usd / 1e6:.0f}M）与交易池 Top-{self.universe.top_n} 解耦"
            )
        if self.window.extended_features:
            ranks = f"横截面排名参照池 {self.window.cs_rank_pool}"
            if self.window.extended_feature_groups is None:  # 阶段十三-A：全部 20 维（原文不变）
                detail = f"（{ranks}）"
            else:  # 阶段十三-A2：只列选中的维度组
                picked = [f"{AUX_GROUP_LABELS[name]} {len(AUX_GROUPS[name])}" for name in self.window.extended_feature_groups]
                detail = f"（{' / '.join(picked)}" + (f"；{ranks}" if "cs_rank" in self.window.extended_feature_groups else "") + "）"
            switches.append(f"+{len(self.n_extended)} 维扩展特征{detail}")
        if self.batch2_groups is not None:  # 阶段二十三 Track 1（默认关闭：关闭时这一行不存在）
            picked = " / ".join(f"{b2f.GROUP_LABELS[group]} {len(b2f.GROUPS[group])}" for group in self.batch2_groups)
            source = "Batch 2 / 3" if b2f.PACK_B3 in self.batch2_groups else "Batch 2"  # 阶段二十九 Track 4A：组里带 b3_core 时连 Batch 3 一起点名
            switches.append(f"+{len(self.batch2_names)} 维 {source} 正交特征（{picked}）")
        if self.multiscale_features:  # 阶段二十八 Track 2（默认关闭：关闭时这一行不存在）
            switches.append(f"+{msf.FEATURE_COUNT} 维跨尺度长周期特征（14d / 30d / 60d 趋势、截面相对强弱、相对 BTC、高低点位置、波动率结构比、资金费拥挤度；只读 [t − 1440h, t − 1h]）")
        if self.xsec_struct:  # 阶段三十四 Track 2 开关 A（默认关闭：关闭时这一行不存在）
            switches.append(f"+{xsf.N_XSEC_STRUCT} 维内生结构特征（相对 BTC / ETH 的 168H Beta 与残差、4H 领涨差、24H 下影线与路径效率、24H 基差均值与 72H 基差 Z；只读 [t − 168h, t − 1h]）")
        if self.folds.rolling_fit_months is not None:  # 阶段十三-A2
            switches.append(f"滑动训练窗 {self.folds.rolling_fit_months} 个自然月（历史不足的折截断在 folds.fit_start）")
        if self.folds.time_decay_half_life_days is not None:  # 阶段三十 Track 2（默认关闭：关闭时这一行不存在）
            switches.append(
                f"拟合段指数时间衰减（w = 2^(−Δt / {self.folds.time_decay_half_life_days:g} 天)，Δt = fold.fit_end − 样本决策时刻；"
                f"权重均值归一为 1，验证段等权）"
            )
        if self.universe.train_tier_weights is not None:
            tiers = self.universe.train_tier_weights
            switches.append(f"训练池分层加权（交易池 {tiers.trade_pool:g} / 扩展池 {tiers.extra_pool:g}，拟合与早停同权）")
        groups = self.ensemble_groups
        if groups is None:
            ensemble = ""
        else:
            sizes = {len(group) for group in groups}
            size = f" {sizes.pop()} 种子" if len(sizes) == 1 else ""
            ensemble = f"；{len(groups)} 组不重叠{size}原始预测等权集成 {[list(group) for group in groups]}"
        mapping = f"交易映射：{rules.decision_hours}H 决策，" + ("、".join(switches) + "，" if switches else "")
        thresholds = (
            f"开仓/反手门槛 |z| > {rules.entry_thresh:g}σ、平仓门槛 |z| < {rules.exit_thresh:g}σ、"
            if rules.signal_mode == bt.CS_ZSCORE
            else f"开仓/反手门槛 ±{rules.entry_thresh:.4%}、维持门槛 ±{rules.exit_thresh:.4%}、"
        )
        return (
            f"{self.model_label}（{self.model_detail()}）；种子 {list(self.seeds)}{ensemble}；{label}{mapping}"
            f"{thresholds}"
            f"防抖死区 {rules.rebalance_deadband:.2f}，单币波动率定仓（目标波动 {rules.target_vol_ann:.0%}、N_eff {rules.n_eff:g}、"
            f"单币上限 {rules.max_single_weight:.2f}），账户总杠杆上限 {rules.max_gross_leverage:.2f}，缺线 {rules.stale_hours}h 强平"
        )

    def cs_loss_text(self) -> str:
        """阶段十九 P1-B 横截面损失开关的文字描述（关闭时返回空串）。"""
        cs = getattr(self, "cs_loss", None)
        if cs is None or not cs.enabled:
            return ""
        parts = []
        if cs.vol_weight_mode == csl.VOL_INV_SIGMA:
            parts.append(f"波动率倒数截面加权主头（u = 1 / clip(σ, {csl.SIGMA_MIN:g}, {csl.SIGMA_MAX:g})，同一决策时点内归一为均值 1）")
        if cs.lambda_ic > 0.0:
            parts.append(f"截面 Pearson IC 损失 λ_ic = {cs.lambda_ic:g}（有效截面 ≥ {csl.IC_MIN_MEMBERS} 成员）")
        return "横截面损失（" + "，".join(parts) + "）"

    def trade_phases_text(self) -> str:
        """阶段二十二 P1 训练交易项的相位开关与并行选轮的文字描述（关闭时返回空串）。"""
        tp = getattr(self, "trade_phases", None)
        if tp is None or not tp.enabled:
            return ""
        parts = []
        if tp.hours != (0,):
            label = "六时点等权" if len(tp.hours) == 6 else f"{len(tp.hours)} 时点等权"
            parts.append(f"训练交易项{label}（UTC {' / '.join(f'{hour:02d}' for hour in tp.hours)}，各相位独立的日频训练账本）")
        if tp.select_by_trade:
            parts.append("并行选轮检查点（验证主任务 Huber + 同尺度交易项实际回放最小的已访问轮次，平局取最早）")
        return "；".join(parts)

    def model_detail(self) -> str:
        name = self.model_kind
        if name == TCN:
            p: TcnParams = self.model_params
            return f"C={p.channels}，{param_count(p.channels):,} 个可训练参数，AdamW lr={p.lr:g} / wd={p.weight_decay:g}，batch={p.batch_size}，≤{p.max_epochs} 轮，早停耐心 {p.patience}"
        if name in MLP_KINDS:
            p: mlp.MlpParams = self.model_params
            heads = mlp.n_heads(name)
            return (
                f"共享主干 {self.n_table_features}→{p.hidden1}→{p.hidden2}（LayerNorm+GELU+Dropout {p.dropout:g}，{mlp.param_count(name, self.n_table_features, p):,} 参数，"
                f"{heads} 个线性头），AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                + (
                    f"{self.cost_aware.chunk_days} 日时间块逐块一步（交易项 λ_f={self.cost_aware.lambda_fee:g} / λ_g={self.cost_aware.lambda_gross:g}，"
                    f"代理温度 τ={self.cost_aware.surrogate_tau:g} / τ_d={self.cost_aware.surrogate_tau_deadband:g}"
                    + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "），"
                    if self.cost_aware is not None else f"batch={p.batch_size}，"
                )
                + f"≤{p.max_epochs} 轮早停耐心 {p.patience}，SmoothL1 beta={p.smooth_l1_beta:g}" + (f"，辅助头权重 {p.aux_weight:g}" if name == mlp.MLP_MULTITASK else "")
                + (f"；{self.cs_loss_text()}" if getattr(self, "cs_loss", None) is not None else "")
                + (f"；{self.trade_phases_text()}" if self.trade_phases_text() else "")
            )
        if name == msm.MLP_MULTISCALE:  # 阶段二十八 Track 3（口径 K28-8）
            p: msm.MsParams = self.model_params
            gated = p.fusion_mode == msm.FUSION_SCALE_GATE
            fusion_note = "凸门控 softmax(Linear(96, 3)) 融合三头" if gated else "交易预测 = 24H 头"
            stop_note = "验证段三头 Huber 的算术平均" if gated else "验证段 24H 头 Huber"
            return (
                f"原生多尺度多头网络：Stem {self.n_table_features}→{p.stem_width}（LayerNorm+GELU+Dropout {p.dropout:g}）→ Pre-LN 瓶颈残差块 "
                f"{p.stem_width}→{p.bottleneck_width}→{p.stem_width} → Readout {p.stem_width}→{p.readout_width}，三个周期头 {list(p.multi_horizons)}"
                f" + 4 个风险辅助头（{fusion_note}），"
                f"{msm.param_count(self.n_table_features, p):,} 个可训练参数；AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                + (
                    f"{self.cost_aware.chunk_days} 日时间块逐块一步（交易项 λ_f={self.cost_aware.lambda_fee:g} / λ_g={self.cost_aware.lambda_gross:g}，"
                    f"代理温度 τ={self.cost_aware.surrogate_tau:g} / τ_d={self.cost_aware.surrogate_tau_deadband:g}"
                    + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "），"
                    if self.cost_aware is not None else ""
                )
                + f"≤{p.max_epochs} 轮早停耐心 {p.patience}（{stop_note}），"
                f"grad_clip {p.grad_clip:g}，SmoothL1 beta={p.smooth_l1_beta:g}，周期头权重 {p.horizon_aux_weight:g} / 风险辅助头权重 {p.risk_aux_weight:g}"
                + (f" / 交易项监督权重 {p.mix_sup_weight:g}" if gated else "")
            )
        if name == csa.CS_ATTN:  # 阶段二十四 Track 1B
            p: csa.CsAttnParams = self.model_params
            return (
                f"横截面注意力多任务网络：Stem {self.n_table_features}→{p.stem_dim}（LayerNorm+GELU+Dropout {p.dropout:g}），1 层 pre-LN 多头自注意力"
                f"（{p.num_heads} 头、无位置编码、置换等变，注意力权重与残差各 Dropout {p.dropout:g}），FFN {p.stem_dim}→{p.ffn_hidden}→{p.stem_dim}，"
                f"LN_out 后 {csa.N_HEADS_OUT} 个线性头，{csa.cs_attn_param_count(self.n_table_features, p):,} 个可训练参数；"
                f"AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                + (
                    f"{self.cost_aware.chunk_days} 日时间块逐块一步（交易项 λ_f={self.cost_aware.lambda_fee:g} / λ_g={self.cost_aware.lambda_gross:g}，"
                    f"代理温度 τ={self.cost_aware.surrogate_tau:g} / τ_d={self.cost_aware.surrogate_tau_deadband:g}"
                    + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "），"
                    if self.cost_aware is not None else ""
                )
                + f"≤{p.max_epochs} 轮早停耐心 {p.patience}，grad_clip {p.grad_clip:g}，SmoothL1 beta={p.smooth_l1_beta:g}，辅助头权重 {p.aux_weight:g}"
            )
        if name == fc.MLP_FILM_CTX:  # 阶段三十 Track 3
            p: mlp.MlpParams = self.model_params
            decay = self.folds.time_decay_half_life_days
            return (
                f"体制内化 FiLM × 截面上下文 MLP：M0 主干 {self.n_table_features}→{p.hidden1}→{p.hidden2}（LayerNorm+GELU+Dropout {p.dropout:g}），"
                f"第一层后接跨币种截面上下文残差 h1 + tanh(cs_alpha[{p.hidden1}])·(h1 − 截面均值)、第二层后接 FiLM 调制 "
                f"(1 + {fc.MOD_SCALE:g}·tanh γ)·h2 + {fc.MOD_SCALE:g}·tanh β（γ / β = Linear({fc.CTX_DIM} → {2 * p.hidden2})(c_t)，两个新增部件全零初始化），"
                f"5 维市场上下文 {' / '.join(fc.CTX_NAMES)}（同一决策时点的原始特征上算、折内 z-score 截断 ±{fc.CTX_CLIP:g}），"
                f"{fc.film_ctx_param_count(self.n_table_features, p):,} 个可训练参数；AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                + (
                    f"{self.cost_aware.chunk_days} 日时间块逐块一步（交易项 λ_f={self.cost_aware.lambda_fee:g} / λ_g={self.cost_aware.lambda_gross:g}，"
                    f"代理温度 τ={self.cost_aware.surrogate_tau:g} / τ_d={self.cost_aware.surrogate_tau_deadband:g}"
                    + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "），"
                    if self.cost_aware is not None else ""
                )
                + f"≤{p.max_epochs} 轮早停耐心 {p.patience}（验证段 24H 主头 Huber），grad_clip {p.grad_clip:g}，SmoothL1 beta={p.smooth_l1_beta:g}，辅助头权重 {p.aux_weight:g}"
                + (f"；拟合段指数时间衰减半衰期 {decay:g} 天" if decay is not None else "")
                + (f"；{self.trade_phases_text()}" if self.trade_phases_text() else "")
            )
        if name == ASYM_LS:  # 阶段三十二 Track 2（口径 K32-4 / K32-5）
            p: als.AsymLsParams = self.model_params
            return (
                f"多空解耦 + 路径 / 终点双挤空头网络：共享 {self.n_table_features}→{p.hidden_shared} → 多头分支 {p.hidden_shared}→{p.hidden_branch} 与空头分支 "
                f"{p.hidden_shared}→{p.hidden_branch}（LayerNorm+GELU+Dropout {p.dropout:g}），ŷ_dir = s_L − s_S，head_squeeze 挂在空头分支隐表示上，"
                f"4 个辅助头接 concat(h_L, h_S)；挤空标签 e_sq = 1[(y_res_raw > {p.endpoint_gt:.0%}) or (mup_24h > {p.path_mup_gt:.0%})]，"
                f"主损失 mean((1 + {p.asym_right_weight - 1.0:g}·e_sq·1[ŷ_dir.detach() < y])·SmoothL1) + {p.squeeze_loss_weight:g} × BCE(pos_weight ≤ {p.squeeze_pos_weight_cap:g})，"
                f"{als.param_count(self.n_table_features, p):,} 个可训练参数；AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                + (
                    f"{self.cost_aware.chunk_days} 日时间块逐块一步（交易项 λ_f={self.cost_aware.lambda_fee:g} / λ_g={self.cost_aware.lambda_gross:g}，"
                    f"代理温度 τ={self.cost_aware.surrogate_tau:g} / τ_d={self.cost_aware.surrogate_tau_deadband:g}"
                    + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "），"
                    if self.cost_aware is not None else ""
                )
                + f"≤{p.max_epochs} 轮早停耐心 {p.patience}（验证段主头 Huber），grad_clip {p.grad_clip:g}，SmoothL1 beta={p.smooth_l1_beta:g}，辅助头权重 {p.aux_weight:g}；"
                f"评估期 M3 门控 κ={p.gate_kappa:g}、拟合段分位 {p.gate_fit_quantile:.0%}"
                + (f"；{self.trade_phases_text()}" if self.trade_phases_text() else "")
            )
        if name == TCN_CA:  # 阶段三十二 Track 3（口径 K32-6）
            p: tca.TcnCaParams = self.model_params
            return (
                f"成本感知滚动 4H 因果序列 TCN：table.seq [6, 168] → [6, {tca.SEQ_BARS}]（每块有效小时 ≥ {tca.MIN_VALID_PER_BAR}，折内 fit 段标准化截断 ±5；零 28 维表格列），"
                f"Conv1d({tca.IN_CHANNELS}, {p.channels}, 1) + {len(tca.DILATIONS)} 个因果扩张残差块（k={p.kernel_size}，dilations {'/'.join(str(d) for d in tca.DILATIONS)}，"
                f"感受野 {tca.RECEPTIVE_FIELD_BARS} 柱 = {tca.RECEPTIVE_FIELD_BARS * tca.BAR_HOURS}h）+ concat(末柱, 掩码均值) → Linear({2 * p.channels}, {p.readout_hidden}) → LN → GELU → Dropout {p.dropout:g} → 5 头，"
                f"{tca.param_count(p):,} 个可训练参数；AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                + (
                    f"{self.cost_aware.chunk_days} 日时间块逐块一步（交易项 λ_f={self.cost_aware.lambda_fee:g} / λ_g={self.cost_aware.lambda_gross:g}，"
                    f"代理温度 τ={self.cost_aware.surrogate_tau:g} / τ_d={self.cost_aware.surrogate_tau_deadband:g}"
                    + ("，持空代理梯度符号已修正" if getattr(self, "short_slope_fixed", False) else "") + "），"
                    if self.cost_aware is not None else ""
                )
                + f"≤{p.max_epochs} 轮早停耐心 {p.patience}（验证段主头 Huber），grad_clip {p.grad_clip:g}，SmoothL1 beta={p.smooth_l1_beta:g}，辅助头权重 {p.aux_weight:g}"
                + (f"；{self.trade_phases_text()}" if self.trade_phases_text() else "")
            )
        if name == TCN_DUAL:  # 阶段十五-B 第二批
            p: dual.DualParams = self.model_params
            return (
                f"分支 A 小时行情 [6, 168] C={p.channels_hour}（5 个因果残差块，感受野 {dual.RECEPTIVE_FIELD_HOUR}h）+ 分支 B 分钟网格 [8, 288] "
                f"C={p.channels_minute}（7 个因果残差块，感受野 {dual.RECEPTIVE_FIELD_MINUTE} 槽；{g5.VIEW_LABELS[p.minute_view]}）+ 分支 C 原始 28 维表格，"
                f"融合层 {p.fusion}，{dual.param_count(p):,} 个可训练参数，{dual.N_HEADS} 个线性头；AdamW lr={p.lr:g} / wd={p.weight_decay:g}，"
                f"等效批量 {p.batch_size}（梯度累积 {p.accum_steps} 步），≤{p.max_epochs} 轮早停耐心 {p.patience}，SmoothL1 beta={p.smooth_l1_beta:g}，"
                f"辅助头权重 {p.aux_weight:g}；执行口径（研发团队 2026-12-17）：输入张量留在 CPU 逐微批 pin_memory 送设备，CUDA 训练前向"
                f"{'bf16 autocast' if p.mixed_precision else 'float32'}，cudnn.benchmark {'开' if p.cudnn_benchmark else '关'}，确定性算法"
                f"{'开' if p.deterministic else '关'}，评估 float32、批量 {dual.EVAL_BATCH}；S0 或整批空窗时分钟分支短路"
            )
        if name == tr.RIDGE:
            return f"alpha={self.model_params.alpha:g}，折内中位数填补 + 标准化 + 截断 ±{self.window.table_clip:g}"
        if name == tr.LGBM:
            p: tr.LgbmParams = self.model_params
            return f"Huber(alpha={p.alpha:g})，lr={p.learning_rate:g}，leaves={p.num_leaves}，depth={p.max_depth}，≤{p.n_estimators} 轮，早停 {p.early_stopping_rounds}"
        if name == tr.BLEND:
            p: tr.BlendParams = self.model_params
            return (
                f"50% LightGBM（Huber(alpha={p.lgbm.alpha:g})，lr={p.lgbm.learning_rate:g}，leaves={p.lgbm.num_leaves}，depth={p.lgbm.max_depth}，"
                f"≤{p.lgbm.n_estimators} 轮）+ 50% CatBoost（{p.catboost.loss_function}，lr={p.catboost.learning_rate:g}，depth={p.catboost.depth}，"
                f"≤{p.catboost.iterations} 轮）；两者各自在决策时点内横截面去均值后等权合成"
            )
        p: tr.CatBoostParams = self.model_params
        return f"{p.loss_function}，lr={p.learning_rate:g}，depth={p.depth}，l2={p.l2_leaf_reg:g}，≤{p.iterations} 轮，早停 {p.early_stopping_rounds}"

def _datetime(value: Any, name: str) -> datetime:
    parsed = parse_utc(value)
    if parsed is None:
        raise ValueError(f"{name} 必须是日期或日期时间")
    return parsed


def _model_params(model: dict[str, Any]) -> tuple[str, Any]:
    kind = str(model.get("kind"))
    if kind not in MODEL_KINDS:
        raise ValueError(f"model.kind 只能是 {MODEL_KINDS} 之一，得到 {kind!r}")
    if kind == tr.BLEND:  # 阶段十三-A：双树集成，两个子模型各用自己锁定的超参
        values = _section(model, "params", set(BLEND_MEMBERS))
        return kind, tr.BlendParams(lgbm=tr.LgbmParams(**_section(values, "lgbm", set(tr.LgbmParams.__dataclass_fields__))),
                                    catboost=tr.CatBoostParams(**_section(values, "catboost", set(tr.CatBoostParams.__dataclass_fields__))))
    spec: dict[str, Any] = {
        tr.RIDGE: (tr.RidgeParams, {"alpha"}), tr.LGBM: (tr.LgbmParams, set(tr.LgbmParams.__dataclass_fields__)),
        tr.CATBOOST: (tr.CatBoostParams, set(tr.CatBoostParams.__dataclass_fields__)), TCN: (TcnParams, set(TCN_PARAM_KEYS)),
        mlp.MLP_SINGLE: (mlp.MlpParams, set(mlp.MlpParams.__dataclass_fields__)),
        mlp.MLP_MULTITASK: (mlp.MlpParams, set(mlp.MlpParams.__dataclass_fields__)),
        dual.TCN_DUAL: (dual.DualParams, set(dual.DualParams.__dataclass_fields__)),  # 阶段十五-B 第二批
        csa.CS_ATTN: (csa.CsAttnParams, set(csa.CsAttnParams.__dataclass_fields__)),  # 阶段二十四 Track 1B
        msm.MLP_MULTISCALE: (msm.MsParams, set(msm.MsParams.__dataclass_fields__)),  # 阶段二十八 Track 3
        fc.MLP_FILM_CTX: (mlp.MlpParams, set(mlp.MlpParams.__dataclass_fields__)),  # 阶段三十 Track 3：与 M0 同一组训练超参
        ASYM_LS: (als.AsymLsParams, set(als.AsymLsParams.__dataclass_fields__)),  # 阶段三十二 Track 2：训练超参与 M0 同值 + 损失 / 门控常数
        TCN_CA: (tca.TcnCaParams, set(tca.TcnCaParams.__dataclass_fields__)),  # 阶段三十二 Track 3：训练超参与 M0 同值 + 网络常数
    }[kind]
    values = _section(model, "params", spec[1])
    return kind, spec[0](**values)


CALIBRATION_KEYS: tuple[str, ...] = ("enabled", "beta_min", "beta_max", "min_days", "min_samples", "hour")  # trading.calibration 里允许的键


def _calibration(value: Any) -> bt.Calibration | None:
    """``trading.calibration``（阶段十四-G2，D1 决策线因果线性校准）：``enabled: false`` 或缺省即关闭（None）；
    开启时所有常数沿用规格书 3.1 的锁定值（只核对、不调参）。"""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("trading.calibration 必须是映射（如 {enabled: true}）")
    if set(value) - set(CALIBRATION_KEYS):
        raise ValueError(f"trading.calibration 段有未约定的键: {sorted(set(value) - set(CALIBRATION_KEYS))}")
    if "enabled" not in value:
        raise ValueError("trading.calibration 必须显式写出 enabled")
    if not value.get("enabled", False):
        return None
    locked = bt.Calibration()
    params = bt.Calibration(
        beta_min=float(value.get("beta_min", locked.beta_min)), beta_max=float(value.get("beta_max", locked.beta_max)),
        min_days=int(value.get("min_days", locked.min_days)), min_samples=int(value.get("min_samples", locked.min_samples)),
        hour=int(value.get("hour", locked.hour)),
    )
    if params != locked:
        raise ValueError(f"trading.calibration 的常数只能沿用规格书锁定值 {locked}，得到 {params}")
    return params


def _crash_guard(value: Any) -> bt.CrashGuard | None:
    """``trading.crash_guard``：``enabled: false`` 或缺省即关闭（None）；开启时另带的阈值只能是与规格书锁定值相同的三个键。"""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("trading.crash_guard 必须是映射（如 {enabled: true}）")
    if set(value) - set(CRASH_GUARD_KEYS):
        raise ValueError(f"trading.crash_guard 段有未约定的键: {sorted(set(value) - set(CRASH_GUARD_KEYS))}")
    if not value.get("enabled", False):
        return None
    if "enabled" not in value:
        raise ValueError("trading.crash_guard 必须显式写出 enabled")
    return bt.CrashGuard(**{key: item for key, item in value.items() if key != "enabled"})


def _ensemble_groups(value: Any, seeds: tuple[int, ...]) -> tuple[tuple[int, ...], ...] | None:
    """``run.ensemble_groups``（阶段十一）：把 ``run.seeds`` 分成互不重叠的几组；缺省 / null 即不集成。"""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("run.ensemble_groups 必须是二维整数列表，如 [[42, 1042, 2042], ...]")
    groups = tuple(tuple(int(seed) for seed in group) for group in value)
    if not groups:
        raise ValueError("run.ensemble_groups 不能是空列表（不集成就不要写这个键）")
    seen: list[int] = []
    for group in groups:
        if len(group) < ENSEMBLE_MIN_MEMBERS or len(set(group)) != len(group):
            raise ValueError(f"run.ensemble_groups 的每一组至少要有 {ENSEMBLE_MIN_MEMBERS} 个互不相同的种子，得到 {list(group)}")
        seen += group
    if len(set(seen)) != len(seen):
        raise ValueError("run.ensemble_groups 的各组之间不得重叠")
    if set(seen) != set(seeds):
        raise ValueError(f"run.ensemble_groups 必须恰好覆盖 run.seeds：分组里的种子 {sorted(set(seen))}，run.seeds {sorted(set(seeds))}")
    return groups


def _rolling_months(value: Any) -> int | None:
    """``folds.rolling_fit_months``：缺省 / null 即扩张窗；给出时必须是正整数（规格书 2.1 锁定 24）。"""
    if value is None:
        return None
    months = int(value)
    if isinstance(value, bool) or months != value or months < 1:
        raise ValueError(f"folds.rolling_fit_months 必须是正整数或 null，得到 {value!r}")
    return months


def _half_life_days(value: Any) -> float | None:
    """``folds.time_decay_half_life_days``（阶段三十 Track 2）：缺省 / null 即等权；给出时必须是正的有限数（规格书 4.1 锁定 540.0）。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"folds.time_decay_half_life_days 必须是 > 0 的有限数或 null（等权），得到 {value!r}")
    return float(value)


def _feature_groups(value: Any) -> tuple[str, ...] | None:
    """``window.extended_feature_groups``：登记过的维度组名的非空子集 → 固定先后 ``btc_rel → cs_rank → basis → micro_5m``。

    缺省 / null 即全部 4 组 20 维（阶段十三-A 原行为）。写成什么先后都一样：列序只由 :data:`AUX_GROUP_NAMES` 定。
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"window.extended_feature_groups 必须是维度组名的列表（{AUX_GROUP_NAMES} 的非空子集），得到 {value!r}")
    groups = tuple(str(name) for name in value)
    if not groups or len(set(groups)) != len(groups) or set(groups) - set(AUX_GROUP_NAMES):
        raise ValueError(f"window.extended_feature_groups 必须是 {AUX_GROUP_NAMES} 的非空子集（不重复），得到 {list(groups)!r}")
    return tuple(name for name in AUX_GROUP_NAMES if name in groups)


def _window_bool(value: Any, key: str) -> bool:
    """单独解析的 window 布尔开关（阶段二十八 / 三十四）：只能是 true / false（缺省 / null 即 false）。"""
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"window.{key} 只能是 true / false，得到 {value!r}")
    return value


def _multiscale_flag(value: Any) -> bool:
    """``window.multiscale_features``：只能是 true / false（缺省 / null 即 false）。"""
    return _window_bool(value, PHASE28_WINDOW_KEY)


def _tier_weights(value: Any) -> TierWeights | None:
    """``universe.train_tier_weights``：缺省 / null 即等权；给出时恰好是 ``{trade_pool, extra_pool}`` 两个正数（规格书 2.2 锁定 1.0 / 0.3）。"""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != set(TIER_WEIGHT_KEYS):
        raise ValueError(f"universe.train_tier_weights 必须恰好是 {{{', '.join(TIER_WEIGHT_KEYS)}}} 两个正数，得到 {value!r}")
    return TierWeights(trade_pool=float(value["trade_pool"]), extra_pool=float(value["extra_pool"]))


def _reuse_manifest(value: Any) -> dict[str, Any] | None:
    """``run.reuse_manifest``（阶段十四-G2）：> ``{"dir": 预测源目录, "sha256": {文件名: 64 位十六进制 SHA-256}}``；缺省 / null 即 None。

    声明了它的运行在启动前逐文件校验 SHA-256（配置快照、汇总与预测文件），任何一字节不符立即报错拒绝；它不在六段配置签名里。
    """
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != set(REUSE_MANIFEST_KEYS):
        raise ValueError(f"run.reuse_manifest 必须恰好是 {{{', '.join(REUSE_MANIFEST_KEYS)}}}，得到 {value!r}")
    folder = str(value["dir"])
    table = value["sha256"]
    if not folder.strip() or not isinstance(table, dict) or not table:
        raise ValueError("run.reuse_manifest 的 dir 必须是非空路径、sha256 必须是非空映射")
    digest: dict[str, str] = {}
    for name, item in table.items():
        text = str(item).strip().lower()
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ValueError(f"run.reuse_manifest.sha256 的文件名必须是预测源目录下的裸文件名，得到 {name!r}")
        if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
            raise ValueError(f"run.reuse_manifest.sha256[{name!r}] 不是 64 位十六进制 SHA-256：{item!r}")
        digest[str(name)] = text
    return {"dir": folder, "sha256": digest}


def _cost_aware(value: Any) -> ca.CostAwareParams:
    """``model.params.cost_aware``（阶段十六）：键只能是 :class:`src.indep_ai.cost_aware.CostAwareParams` 的字段；缺省 / null 即 None。"""
    if value is None:
        return None
    fields = set(ca.CostAwareParams.__dataclass_fields__)
    if not isinstance(value, dict):
        raise ValueError(f"model.params.cost_aware 必须是只含 {sorted(fields)} 的映射，得到 {value!r}")
    if extra := set(value) - fields:
        raise ValueError(f"model.params.cost_aware 段有未约定的键: {sorted(extra)}")
    return ca.CostAwareParams(**value)


TRADE_SELECTION_RULE = (
    "并行选轮检查点：在同一条训练轨迹已访问的轮次里取「验证主任务 Huber + 同尺度交易项实际回放」最小的轮次（平局取最早）；"
    "验证窗从空仓起、只用已有的验证窗、eval 模式、不带梯度；主检查点仍按验证主任务 Huber 早停，两种方式不按测试结果拼接，只描述"
)


def _trade_phases_declared(params: AiParams) -> dict[str, Any]:
    """阶段二十二 P1：训练交易项的相位与并行选轮开关只在声明时进入 model 段（指纹 / 快照 / 复用核对）；关闭时没有这个键。"""
    tp = getattr(params, "trade_phases", None)
    return {} if tp is None or not tp.enabled else {"trade_phases": tp.declared()}


def _cs_loss(value: Any) -> csl.CsLossParams | None:
    """``model.params.cs_loss``（阶段十九 P1-B）：键只能是 :class:`src.indep_ai.cs_loss.CsLossParams` 的字段；缺省 / null / 全关即 None。"""
    if value is None:
        return None
    fields = set(csl.CsLossParams.__dataclass_fields__)
    if not isinstance(value, dict):
        raise ValueError(f"model.params.cs_loss 必须是只含 {sorted(fields)} 的映射，得到 {value!r}")
    if extra := set(value) - fields:
        raise ValueError(f"model.params.cs_loss 段有未约定的键: {sorted(extra)}")
    parsed = csl.CsLossParams(**value)
    return parsed if parsed.enabled else None


def load_params(cfg: dict[str, Any], *, run_id: str | None = None) -> AiParams:
    """把一份 AI 实验配置解析成 :class:`AiParams`（未约定的键直接报错）。"""
    run = _section(cfg, "run", set(RUN_KEYS))
    data = _section(
        cfg, "data", {"panel_dir", "start", "end", "btc_symbol", "sealed_from", *PHASE13_DATA_KEYS, *PHASE15_DATA_KEYS, *PHASE23_DATA_KEYS, *PHASE29_DATA_KEYS}
    )
    universe = _section(cfg, "universe", set(UniverseParams.__dataclass_fields__))
    folds = _section(cfg, "folds", set(FoldParams.__dataclass_fields__))
    window = dict(_section(cfg, "window", {*WindowParams.__dataclass_fields__, PHASE23_WINDOW_KEY, PHASE28_WINDOW_KEY, PHASE34_WINDOW_KEY}))  # 阶段二十三 / 二十八 / 三十四的键单独解析（口径 K9 / K28-7 / K34-3）
    batch2_groups = None  # 阶段二十三 Track 1：None = 关闭（缺省或显式 null）
    if PHASE23_WINDOW_KEY in window:
        batch2_groups = b2f.parse_groups(window.pop(PHASE23_WINDOW_KEY))
    multiscale = _multiscale_flag(window.pop(PHASE28_WINDOW_KEY, False))  # 阶段二十八 Track 2：False = 关闭（缺省或显式 false）
    xsec = _window_bool(window.pop(PHASE34_WINDOW_KEY, False), PHASE34_WINDOW_KEY)  # 阶段三十四 Track 2 开关 A：False = 关闭（缺省或显式 false）
    model = _section(cfg, "model", {"kind", "params"})
    raw_params = _section(_section(cfg, "model"), "params")
    schedule = ts.parse(raw_params)  # 阶段十八 P1：训练安排的三个开关（全缺省时 None，下面的一切与阶段十七及以前逐字节相同）
    if schedule is not None:  # 三个键不进 MlpParams / CostAwareParams：它们的锁定常数与已入库汇总的 model 段不变
        model = {**model, "params": ts.strip(raw_params)}
    cost_aware = None
    short_slope_fixed = raw_params.get("short_slope_fixed", False)  # 阶段十九 P0：持空代理梯度符号修正（缺省 false；只在显式写出时从 params 剥离）
    if "short_slope_fixed" in raw_params:
        if not isinstance(short_slope_fixed, bool):
            raise ValueError(f"model.params.short_slope_fixed 只能是 true / false，得到 {short_slope_fixed!r}")
        model = {**model, "params": {key: value for key, value in model["params"].items() if key != "short_slope_fixed"}}
    if "cost_aware" in model["params"]:  # 阶段十六：交易成本感知训练的常数块（只配 mlp_multitask）
        model = {**model, "params": {key: value for key, value in model["params"].items() if key != "cost_aware"}}
        cost_aware = _cost_aware(ts.strip(raw_params)["cost_aware"])
    cs_loss = None  # 阶段十九 P1-B：横截面损失（只在 configs 显式声明 cs_loss 时解析；关闭时 None = 阶段十六原路径）
    if "cs_loss" in raw_params:
        cs_loss = _cs_loss(raw_params["cs_loss"])
        model = {**model, "params": {key: value for key, value in model["params"].items() if key != "cs_loss"}}
    if short_slope_fixed and cost_aware is None:
        raise ValueError("model.params.short_slope_fixed 只配 model.params.cost_aware 存在的训练（阶段十六的交易成本感知训练）")
    trade_phases = ca.parse_trade_phases(raw_params)  # 阶段二十二 P1：两个键都没有时 None（单时点原路径）
    if trade_phases is not None:
        model = {**model, "params": {key: value for key, value in model["params"].items() if key not in ("trade_phases", "select_by_trade")}}
        if trade_phases.enabled and (cost_aware is None or not cost_aware.enabled):
            raise ValueError("model.params.trade_phases / select_by_trade 只配交易项打开的 model.params.cost_aware 训练（λ_f / λ_g > 0）")
    trading = _section(cfg, "trading", set(bt.TradingRules.__dataclass_fields__))
    cost = _section(cfg, "cost", {"fee_one_way", "stress_levels", "maker"})
    diagnostics = _section(cfg, "diagnostics", {"shock_top_quantile", *PHASE13_DIAGNOSTIC_KEYS, *PHASE15_DIAGNOSTIC_KEYS})
    kind, model_params = _model_params(model)
    p34_label = str(window.get("label_mode", LABEL_ABSOLUTE)) == LABEL_VOL_ORTH  # 阶段三十四 Track 2 开关 B：cs_vol_orth 标签
    if (xsec or p34_label) and kind not in (tr.LGBM, mlp.MLP_MULTITASK):  # 登记解释 4.2 / 4.3：两个开关只配登记的两族模型
        raise ValueError(f"window.{PHASE34_WINDOW_KEY} / window.label_mode: {LABEL_VOL_ORTH} 只配 model.kind: lgbm / mlp_multitask，得到 {kind!r}")
    if (xsec or p34_label) and (batch2_groups is not None or multiscale or window.get("extended_features")):
        raise ValueError(f"window.{PHASE34_WINDOW_KEY} / window.label_mode: {LABEL_VOL_ORTH} 不配扩展特征 / Batch 2 特征组 / 跨尺度长周期特征（2×2 单变量矩阵只改 1 ~ 2 个架构变量）")
    if trading.get("max_adv_participation") is not None and int(universe.get("adv_window_bars", bt.ADV_PARTICIPATION_WINDOW_BARS)) != bt.ADV_PARTICIPATION_WINDOW_BARS:
        raise ValueError(f"trading.max_adv_participation 的因果 ADV 窗口固定为 {bt.ADV_PARTICIPATION_WINDOW_BARS} 小时：universe.adv_window_bars 必须与它相同")
    if cost_aware is not None and kind not in (mlp.MLP_MULTITASK, csa.CS_ATTN, msm.MLP_MULTISCALE, fc.MLP_FILM_CTX, *P32_MODEL_KINDS):
        raise ValueError(f"model.params.cost_aware 只支持 model.kind: mlp_multitask（M0 骨架）、mlp_cs_attn（阶段二十四）、mlp_multiscale（阶段二十八）、mlp_film_ctx（阶段三十）、mlp_asym_ls / tcn_ca（阶段三十二），得到 {kind!r}")
    if kind in P32_MODEL_KINDS:  # 阶段三十二 Track 2 / 3（口径 K32-4 ~ K32-7）：只配交易项打开的时间块成本感知训练（多时点 / 并行选轮 / 曲线登记可用）；其余组合声明即报错
        if cost_aware is None or not cost_aware.enabled:
            raise ValueError(f"model.kind: {kind} 只配交易项打开的 model.params.cost_aware 训练（λ_f / λ_g > 0）")
        if (schedule is not None and (schedule.sample_order != ts.SAMPLE_SHUFFLE or schedule.label_horizon_hours is not None or schedule.shuffle_chunks)) \
                or cs_loss is not None:
            raise ValueError(f"model.kind: {kind} 不配训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）/ cs_loss")
        if float(trading.get("weak_entry_filter_quantile") or 0.0) > 0.0 or int(trading.get("decision_stride_days", 1)) > 1:
            raise ValueError(f"model.kind: {kind} 不配弱信号滤网 / 主动调仓日历")
        if window.get("extended_features") or window.get("extended_feature_groups") or batch2_groups is not None or multiscale:
            raise ValueError(f"model.kind: {kind} 不配扩展特征 / Batch 2 特征组 / 跨尺度长周期特征（{'只用 28 维表格特征' if kind == ASYM_LS else '只读原始序列，零 28 维表格列'}）")
        if str(window.get("label_mode", LABEL_ABSOLUTE)) != LABEL_RESIDUAL or int(window.get("hold_hours", WindowParams().hold_hours)) != 24:
            raise ValueError(f"model.kind: {kind} 只配 window.label_mode: cs_residual 与 window.hold_hours: 24（主任务与辅助标签都是 M0 的同一组目标）")
        if trading.get("selloff_open_fraction") is not None or trading.get("phase_budget") is not None:
            raise ValueError(f"model.kind: {kind} 不配 trading.selloff_open_fraction / trading.phase_budget（训练内回放只定义在 A 路径的 D0 规则上）")
    if kind == fc.MLP_FILM_CTX:  # 阶段三十 Track 3（口径 K30-12）：只配交易项打开的成本感知训练（多时点 / 并行选轮 / 曲线登记可用）；其余组合声明即报错
        if cost_aware is None or not cost_aware.enabled:
            raise ValueError("model.kind: mlp_film_ctx 只配交易项打开的 model.params.cost_aware 训练（λ_f / λ_g > 0）")
        if (schedule is not None and (schedule.sample_order != ts.SAMPLE_SHUFFLE or schedule.label_horizon_hours is not None or schedule.shuffle_chunks)) \
                or cs_loss is not None:
            raise ValueError("model.kind: mlp_film_ctx 不配训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）/ cs_loss")
        if float(trading.get("weak_entry_filter_quantile") or 0.0) > 0.0 or int(trading.get("decision_stride_days", 1)) > 1:
            raise ValueError("model.kind: mlp_film_ctx 不配弱信号滤网 / 主动调仓日历")
        if window.get("extended_features") or window.get("extended_feature_groups") or batch2_groups is not None or multiscale:
            raise ValueError("model.kind: mlp_film_ctx 只定义在 28 维表格特征上（不配扩展特征 / Batch 2 特征组 / 跨尺度长周期特征）")
    if kind == csa.CS_ATTN:  # 阶段二十四 Track 1B（口径 K11）：只配交易项打开的单时点成本感知训练；多时点 / 截面损失 / 训练安排 / 曲线登记声明即报错
        if cost_aware is None or not cost_aware.enabled:
            raise ValueError("model.kind: mlp_cs_attn 只配交易项打开的 model.params.cost_aware 训练（λ_f / λ_g > 0，单时点 utc00）")
        if (schedule is not None and (schedule.sample_order != ts.SAMPLE_SHUFFLE or schedule.label_horizon_hours is not None or schedule.shuffle_chunks)) \
                or cs_loss is not None or trade_phases is not None:  # boundary_version 不在此列：任务书登记的就是 strict_v2
            raise ValueError("model.kind: mlp_cs_attn 不配训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）/ cs_loss / trade_phases / select_by_trade")
        if float(trading.get("weak_entry_filter_quantile") or 0.0) > 0.0 or int(trading.get("decision_stride_days", 1)) > 1:
            raise ValueError("model.kind: mlp_cs_attn 不配弱信号滤网 / 主动调仓日历")
        if diagnostics.get("training_curves", False):
            raise ValueError("model.kind: mlp_cs_attn 不登记 diagnostics.training_curves")
    if kind == msm.MLP_MULTISCALE:  # 阶段二十八 Track 3（口径 K28-10）：只配交易项打开的单时点成本感知训练 + strict_v2；其余组合声明即报错
        if cost_aware is None or not cost_aware.enabled:
            raise ValueError("model.kind: mlp_multiscale 只配交易项打开的 model.params.cost_aware 训练（λ_f / λ_g > 0，单时点 utc00）")
        if schedule is None or schedule.boundary_version != ts.BOUNDARY_STRICT_V2:
            raise ValueError("model.kind: mlp_multiscale 只配 model.params.boundary_version: strict_v2（168H 头的标签必须严格落在本段内）")
        if schedule.sample_order != ts.SAMPLE_SHUFFLE or schedule.label_horizon_hours is not None or schedule.shuffle_chunks \
                or cs_loss is not None or trade_phases is not None:
            raise ValueError("model.kind: mlp_multiscale 不配训练安排三个开关（sample_order / label_horizon_hours / shuffle_chunks）/ cs_loss / trade_phases / select_by_trade")
        if int(folds["purge_hours"]) < msm.LABEL_REACH_HOURS:
            raise ValueError(f"model.kind: mlp_multiscale 要求 folds.purge_hours >= {msm.LABEL_REACH_HOURS}（盖住 168H 头的标签），得到 {folds['purge_hours']}")
        if int(window.get("hold_hours", WindowParams().hold_hours)) != msm.SCALE_BASE_HOURS:
            raise ValueError("model.kind: mlp_multiscale 只配 window.hold_hours: 24（交易预测是 24H 量纲；72 / 168H 只是辅助头）")
        if str(window.get("label_mode", LABEL_ABSOLUTE)) != LABEL_RESIDUAL:
            raise ValueError("model.kind: mlp_multiscale 只配 window.label_mode: cs_residual（三个周期头的标签都是同一决策时点内去均值的残差）")
        if float(trading.get("weak_entry_filter_quantile") or 0.0) > 0.0 or int(trading.get("decision_stride_days", 1)) > 1:
            raise ValueError("model.kind: mlp_multiscale 不配弱信号滤网 / 主动调仓日历")
        if trading.get("phase_budget") is not None:
            raise ValueError("model.kind: mlp_multiscale 只配单时点 utc00（不配 trading.phase_budget）")
        if float(trading.get("decision_hours", 24)) != 24 or str(trading.get("signal_mode") or bt.CS_DEMEAN) != bt.CS_DEMEAN \
                or trading.get("calibration") is not None or trading.get("crash_guard") is not None or trading.get("no_reversal"):
            raise ValueError("model.kind: mlp_multiscale 只配 D0 交易规则（每日 UTC 00 决策、cs_demean、无 D1 校准、无崩盘防线、不反手关闭）")
    if cs_loss is not None:  # 阶段十九 P1-B：横截面损失只配 C0-seq 骨架的纯监督训练（λ_f = λ_g = 0）
        if cost_aware is None or cost_aware.enabled:
            raise ValueError("model.params.cs_loss 只配 cost_aware 的纯监督路径（λ_f = λ_g = 0，C0-seq 骨架）")
        if kind != mlp.MLP_MULTITASK:
            raise ValueError(f"model.params.cs_loss 只支持 model.kind: mlp_multitask，得到 {kind!r}")
        if schedule is not None:
            raise ValueError("model.params.cs_loss 只配未打开训练安排开关的 C0-seq 骨架（sample_order / label_horizon_hours / shuffle_chunks 必须缺省）")
        if short_slope_fixed:
            raise ValueError("model.params.cs_loss 只配 short_slope_fixed: false 的纯监督路径")
        if str(window.get("label_mode", LABEL_ABSOLUTE)) != LABEL_RESIDUAL:
            raise ValueError("model.params.cs_loss 只配 window.label_mode: cs_residual（C0-seq 骨架的残差标签）")
    ts.validate(  # 阶段十八 P1：训练安排三个开关的取值与组合（全关时什么都不要求）
        schedule, model_kind=kind, mlp_kinds=mlp.MLP_KINDS, hold_hours=int(window.get("hold_hours", WindowParams().hold_hours)),
        purge_hours=int(folds["purge_hours"]), label_mode=str(window.get("label_mode", LABEL_ABSOLUTE)), cost_aware=cost_aware,
    )
    seeds = tuple(int(seed) for seed in run.get("seeds", SEEDS))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("run.seeds 必须是一组互不相同的整数")
    maker = _section(cost, "maker", {"one_way", "taker_one_way"})
    name = str(run["name"])
    bases = universe.get("stablecoin_bases")
    quantile = float(diagnostics.get("shock_top_quantile", 0.05))
    if not 0.0 < quantile < 0.5:
        raise ValueError("diagnostics.shock_top_quantile 必须在 (0, 0.5) 内")
    crash_guard = _crash_guard(trading.get("crash_guard"))
    calibration = _calibration(trading.get("calibration"))
    trading = {
        key: value for key, value in trading.items() if key not in (*bt.PHASE13_TRADING_KEYS, *bt.PHASE14_TRADING_KEYS)
    }
    rules = bt.TradingRules(**trading, crash_guard=crash_guard, calibration=calibration)
    aux_dir = resolve_path(data["aux_panel_dir"]) if data.get("aux_panel_dir") is not None else None
    tiers = _tier_weights(universe.get("train_tier_weights"))
    if tiers is not None and kind not in WEIGHTED_MODELS:  # 分层样本权重只定义在树模型上（规格书 2.2：LGBMRegressor / CatBoostRegressor）
        raise ValueError(f"universe.train_tier_weights 只支持 {WEIGHTED_MODELS}，得到 model.kind = {kind!r}（岭回归与 TCN 不加权）")
    if "extended_feature_groups" in window:  # 阶段十三-A2：null 即缺省（全部 20 维）
        window["extended_feature_groups"] = _feature_groups(window["extended_feature_groups"])
    if (rules.phase13 or window.get("extended_features") or xsec) and aux_dir is None:
        raise ValueError("data.aux_panel_dir：扩展特征、崩盘防线或 8 维结构特征开启时必须给出扩展面板目录（scripts/build_p13a_dev_panels.py 的 aux_panel/）")
    grid_dir = resolve_path(data["grid_5m_dir"]) if data.get("grid_5m_dir") is not None else None
    if kind == dual.TCN_DUAL and grid_dir is None:
        raise ValueError("data.grid_5m_dir：model.kind: tcn_dual 必须给出严格 5 分钟时间网格目录（scripts/build_p15_5m_grid.py 的导出目录）")
    if grid_dir is not None and kind != dual.TCN_DUAL:
        raise ValueError(f"data.grid_5m_dir 只对 model.kind: tcn_dual 有意义，得到 {kind!r}")
    batch2_dir = resolve_path(data["batch2_panel_dir"]) if data.get("batch2_panel_dir") is not None else None
    if batch2_groups is None and batch2_dir is not None:
        raise ValueError("data.batch2_panel_dir 只在声明了 window.batch2_feature_groups 时有意义（阶段二十三 Track 1）")
    if batch2_groups is not None and batch2_dir is None:
        batch2_dir = b2f.default_panel_dir()  # 缺省面板目录 outputs/p23_dev_batch2_panel
    if batch2_groups is not None and kind == TCN:  # 纯序列模型不读表格特征：追加列对它没有意义
        raise ValueError(f"window.batch2_feature_groups 只配读表格特征的模型（岭回归 / 树模型 / MLP / 双分支 TCN），得到 model.kind = {kind!r}")
    batch3_dir = resolve_path(data["batch3_panel_dir"]) if data.get("batch3_panel_dir") is not None else None
    needs_batch3 = (batch2_groups is not None and b2f.PACK_B3 in batch2_groups) or rules.regime_scale_mode == b2f.REGIME_B3  # 阶段二十九 Track 4A
    if not needs_batch3 and batch3_dir is not None:
        raise ValueError(
            f"data.batch3_panel_dir 只在 window.batch2_feature_groups 含 {b2f.PACK_B3!r} 或 trading.regime_scale_mode: {b2f.REGIME_B3!r} 时有意义（阶段二十九 Track 4A）"
        )
    if needs_batch3 and batch3_dir is None:
        batch3_dir = b3f.default_panel_dir()  # 缺省宏面板目录 outputs/p29_dev_batch3_panel
    if multiscale and kind == TCN:
        raise ValueError(f"window.{PHASE28_WINDOW_KEY} 只配读表格特征的模型（岭回归 / 树模型 / MLP / 双分支 TCN），得到 model.kind = {kind!r}")
    half_life = _half_life_days(folds.get("time_decay_half_life_days"))
    if half_life is not None:  # 阶段三十 Track 2（口径 K30-6）：只定义在 LightGBM 与带 cost_aware 块的 MLP 上；与分层样本加权互斥
        if kind not in DECAY_MODELS:
            raise ValueError(f"folds.time_decay_half_life_days 只支持 {DECAY_MODELS}，得到 model.kind = {kind!r}（其余模型类别等权）")
        if kind != tr.LGBM and (cost_aware is None or not cost_aware.enabled):
            raise ValueError("folds.time_decay_half_life_days 在 MLP 上只配交易项打开的 model.params.cost_aware 训练（时间块路径才有样本权重）")
        if tiers is not None:
            raise ValueError("folds.time_decay_half_life_days 不与 universe.train_tier_weights 同时使用（两种拟合段样本加权会混杂，规格书 4.1）")
    return AiParams(
        run_name=name, run_id=run_id or name, seeds=seeds, output_dir=resolve_path(run["output_dir"]),
        reports_dir=resolve_path(run["reports_dir"]), panel_dir=resolve_path(data["panel_dir"]),
        data_start=_datetime(data["start"], "data.start"), data_end=_datetime(data["end"], "data.end"),
        btc_symbol=str(data.get("btc_symbol", "BTC/USDT:USDT")),
        universe=UniverseParams(
            min_list_bars=int(universe["min_list_bars"]), adv_window_bars=int(universe["adv_window_bars"]),
            min_adv_usd=float(universe["min_adv_usd"]), top_n=int(universe["top_n"]),
            missing_window_bars=int(universe["missing_window_bars"]), max_missing_ratio=float(universe["max_missing_ratio"]),
            stablecoin_bases=frozenset(str(base) for base in bases) if bases is not None else UniverseParams().stablecoin_bases,
            train_top_n=None if universe.get("train_top_n") is None else int(universe["train_top_n"]),
            train_min_adv_usd=None if universe.get("train_min_adv_usd") is None else float(universe["train_min_adv_usd"]),
            train_tier_weights=tiers,
            rank_min=int(universe["rank_min"]) if universe.get("rank_min") is not None else UniverseParams().rank_min,  # 阶段二十五：缺省 1 = 不切片
        ),
        window=WindowParams(**window),
        folds=FoldParams(
            fit_start=_datetime(folds["fit_start"], "folds.fit_start"), oos_start=_datetime(folds["oos_start"], "folds.oos_start"),
            oos_end=_datetime(folds["oos_end"], "folds.oos_end"), test_months=int(folds["test_months"]), n_folds=int(folds["n_folds"]),
            val_days=int(folds["val_days"]), purge_hours=int(folds["purge_hours"]),
            rolling_fit_months=_rolling_months(folds.get("rolling_fit_months")),
            time_decay_half_life_days=half_life,
        ),
        model_kind=kind, model_params=model_params, rules=rules,
        cost=CostParams(
            fee_one_way=float(cost["fee_one_way"]), stress_levels=tuple(float(c) for c in cost["stress_levels"]),
            maker_one_way=float(maker["one_way"]), maker_taker_one_way=float(maker["taker_one_way"]),
        ),
        shock_top_quantile=quantile, ensemble_groups=_ensemble_groups(run.get("ensemble_groups"), seeds),
        sealed_from=_datetime(data["sealed_from"], "data.sealed_from") if "sealed_from" in data else None,
        aux_panel_dir=aux_dir, feature_importance=bool(diagnostics.get("feature_importance", False)),
        reuse_manifest=_reuse_manifest(run.get("reuse_manifest")),
        training_curves=bool(diagnostics.get("training_curves", False)), fold_cache=bool(run.get("fold_cache", False)),
        grid_5m_dir=grid_dir, cost_aware=cost_aware, train_schedule=schedule, short_slope_fixed=short_slope_fixed, cs_loss=cs_loss,
        trade_phases=trade_phases, batch2_groups=batch2_groups, batch2_panel_dir=batch2_dir, multiscale_features=multiscale, xsec_struct=xsec,
        batch3_panel_dir=batch3_dir,
    )


def with_label_horizon(world: World, params: AiParams) -> World:
    """阶段十八 P1：``model.params.label_horizon_hours`` 打开时把样本表换成 H 小时主标签（:func:`src.indep_ai.train_schedule.horizon_table`，
    ×24 / H、同一决策时点去均值）；拟合 / 验证段于是只收 H 标签有效的样本，测试段照旧对全部入窗样本出预测，样本外预测的 ``y_true`` 与
    RankIC / RMSE 诊断也都对着 H 标签。关闭时原样返回同一个对象（逐字节不变的原路径）。"""
    schedule = getattr(params, "train_schedule", None)
    if schedule is None or schedule.label_horizon_hours is None:
        return world
    ts.check_purge(params.folds.purge_hours, schedule.label_horizon_hours)
    if [fold.fit_end for fold in world.folds] != [fold.fit_end for fold in build_folds(params.folds)]:  # 折切分必须与这份参数的隔离带一致
        raise ValueError("with_label_horizon：样本表的折切分不是按这份参数的 folds 生成的（隔离带不同），不能只换标签")
    return dataclasses.replace(world, table=ts.horizon_table(world.dense, world.table, schedule.label_horizon_hours))


def smoke_params(params: AiParams) -> AiParams:
    """冒烟用的参数：合成面板的短日历（2 折 × 1 个月），TCN 只训 2 轮；其余常数与正式配置相同。"""
    model_params = params.model_params
    if params.model_kind == TCN:
        model_params = dataclasses.replace(model_params, max_epochs=2, patience=1)
    if params.model_kind in MLP_KINDS or params.model_kind in (TCN_DUAL, csa.CS_ATTN, msm.MLP_MULTISCALE, fc.MLP_FILM_CTX, *P32_MODEL_KINDS):  # 冒烟只跑 2 轮（正式配置的超参不变）
        model_params = dataclasses.replace(model_params, max_epochs=2, patience=1)
    return dataclasses.replace(
        params, data_start=SMOKE_START, data_end=SMOKE_OOS_END, run_id=f"smoke_{params.model_kind}",
        folds=FoldParams(
            fit_start=SMOKE_FIT_START, oos_start=SMOKE_OOS_START, oos_end=SMOKE_OOS_END, test_months=1, n_folds=2, val_days=10,
            purge_hours=params.folds.purge_hours, rolling_fit_months=params.folds.rolling_fit_months,
            time_decay_half_life_days=params.folds.time_decay_half_life_days,
        ),
        model_params=model_params,
    )


# --------------------------------------------------------------------------------------
# 数据世界
# --------------------------------------------------------------------------------------
@dataclass
class World:
    dense: DensePanel
    universe: UniverseResult
    table: SampleTable
    folds: list[Any]
    codes: np.ndarray
    btc_ret: dict[date, float]
    info: dict[str, Any]
    aux: Any = None  # 阶段十三-A：扩展面板（AuxPanel；扩展特征或崩盘防线开启时才有，否则 None）
    train: TrainPools | None = None  # 阶段十三-A：训练池（训练 / 交易币池解耦时才有，否则 None；universe 始终是交易池）

    grid: Any = None  # 阶段十五-B 第二批：严格 5 分钟时间网格（grid_5m.Grid5m；model.kind: tcn_dual 时才有，否则 None）

    batch2: Any = None  # 阶段二十三 Track 1：Batch 2 面板的登记（{"source", "identity"}；特征组关闭时 None）
    regime: Any = None  # 阶段二十三 Track 0：因果 Regime 缩放序列（batch2_features.RegimeScale；trading.regime_scale_mode 关闭时 None）
    selloff_returns: Any = None  # 阶段三十二 Track 1B：因果 BTC 168h 收益序列（backtester.causal_btc_168h_returns；trading.selloff_open_fraction 关闭时 None）
    regime_panel: Any = None  # 阶段二十三 Track 0：市场级面板的登记（{"source", "identity"}；关闭时 None）

    @property
    def oos_start(self) -> datetime:
        return self.folds[0].test_start

    @property
    def oos_end(self) -> datetime:
        return self.folds[-1].test_end


def load_aux(dense: DensePanel, params: AiParams, *, smoke: bool, mark: pl.DataFrame | None) -> Any:
    """阶段十三-A 的扩展面板 → :class:`src.indep_ai.dataset.AuxPanel`（与 ``dense`` 同一合约顺序与小时轴）。

    正式运行读 ``data.aux_panel_dir``（按月分区）并像面板一样断言 ``max(timestamp) < sealed_from``，标记价取自面板的 ``mark_close``；
    合成面板（冒烟或调用方传入内存面板）没有扩展数据，用由行情确定性生成的 :func:`src.indep_ai.dataset.synthetic_aux`。
    """
    if mark is None:
        return synthetic_aux(dense)
    if params.aux_panel_dir is None:
        raise ValueError("data.aux_panel_dir：扩展特征或崩盘防线开启时必须给出扩展特征面板目录")
    frame = read_aux_panel(params.aux_panel_dir, start=params.data_start, end=params.data_end)
    if params.sealed_from is not None:
        assert_sealed(frame, params.sealed_from, f"扩展面板 {params.aux_panel_dir}")
    joined = mark.select("symbol", "timestamp", "mark_close").join(frame, on=["symbol", "timestamp"], how="left")
    return build_aux(dense, joined)


def build_world(
    params: AiParams, *, smoke: bool, panel: pl.DataFrame | None = None, sealed_from: datetime | None = None
) -> World:
    """读面板 → 稠密数组 → 月度币池 → 候选样本 → 折切分（只读本地 ``data/panel/``，零新下载）。

    ``panel`` 给出时直接用它铺稠密数组（阶段十二-A 的联合层冒烟：四条腿共用同一份合成行情）；缺省行为不变。

    阶段十三的封存断言（AGENTS.md 第 6.3 节）：``sealed_from``（或配置里的 ``data.sealed_from``）给出时，面板读取窗口的右端必须
    严格早于它，读到的面板（含调用方传入的内存面板）也要断言 ``max(timestamp) < sealed_from``；违反时直接 ``ValueError``。
    没有封存声明的运行（阶段十二及以前的全部配置）不经过这两道断言，数值与快照逐位不变。

    阶段十三-A（开关开启时才有动作，全关时走原代码路径）：训练 / 交易币池解耦时样本表按训练池铺行（``World.train``，
    ``world.universe`` 仍是交易池）；扩展特征或崩盘防线开启时另读扩展面板（``World.aux``）。
    """
    seal = sealed_from or params.sealed_from
    if seal is not None and params.data_end >= seal:
        raise ValueError(f"data.end = {params.data_end.isoformat()} 越过封存起点 {seal.isoformat()}：此后的数据已封存，不读取（AGENTS.md 第 6 节）")
    started = time.perf_counter()
    columns = list(DENSE_COLUMNS) + (["mark_close"] if params.needs_aux else [])
    in_memory = panel is not None or smoke  # 内存面板 / 合成面板：没有导出的扩展数据，5 分钟网格由行情确定性生成
    mark = None
    if panel is not None:
        source = "synthetic" if smoke else str(params.panel_dir)
        if seal is not None:
            assert_sealed(panel, seal, "传入的内存面板")
        mark = None  # 内存面板 / 合成面板没有扩展数据：扩展面板由行情合成
    elif smoke:
        panel, source = make_synthetic_panel(**SMOKE_PANEL), "synthetic"
    else:
        panel = read_panel(params.panel_dir, start=params.data_start, end=params.data_end, columns=columns)
        source = repo_path_text(params.panel_dir) if params.run_name.startswith(("p25_", "p26_", "p27_", "p28_", "p29_")) else str(params.panel_dir)  # 阶段二十五 / 二十六：新汇总统一记仓库相对路径（Step 0）；更早的运行照旧
        if seal is not None:
            assert_sealed(panel, seal, f"面板 {source}")
    dense = build_dense(panel, params.data_start, params.data_end)
    n_rows = panel.height
    if params.needs_aux and not smoke:
        mark = panel.select("symbol", "timestamp", "mark_close")
    del panel
    aux = load_aux(dense, params, smoke=smoke, mark=mark) if params.needs_aux else None
    universe = monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, params.universe)
    train = None
    if params.universe.train_top_n is not None:  # 训练池：同一套上市 / 缺线条件，更宽的 ADV 门槛与更大的 Top-N
        # 训练池自己的参数里不再带分层权重（它是 Top-50 对自己，没有「扩展池」可言；样本权重在 fit_fold 里按交易池成员标记另算）
        wide = dataclasses.replace(
            params.universe, min_adv_usd=params.universe.train_min_adv_usd, top_n=params.universe.train_top_n, train_tier_weights=None
        )
        pools_ = monthly_pools(dense, params.folds.fit_start, params.folds.oos_end, wide)
        for stamp, members in universe.pools.items():  # 交易池必须是训练池的子集（否则交易池成员会没有样本行）
            if not set(members) <= set(pools_.pools[stamp]):
                raise RuntimeError(f"{stamp:%Y-%m} 的交易池有成员不在训练池里：{sorted(set(members) - set(pools_.pools[stamp]))}")
        train = TrainPools(universe=pools_, top_n=params.universe.train_top_n)
    table = build_samples(
        dense, train.universe.pools if train else universe.pools, params.folds.fit_start, params.folds.oos_end, params.window,
        trade_pools=universe.pools if train else None, aux=aux, btc_symbol=params.btc_symbol,
    )
    batch2, regime, regime_panel = None, None, None
    if params.batch2_groups is not None:  # 阶段二十三 Track 1：Batch 2 特征列追加在样本表上（dataset.py 零改动；开关关闭时这一段不存在）
        table, batch2 = with_batch2(table, dense, params, smoke=smoke)
    if params.multiscale_features:  # 阶段二十八 Track 2：14 维跨尺度长周期特征列追加在样本表上（只读 dense；开关关闭时这一段不存在）
        table = msf.attach(table, dense, btc_symbol=params.btc_symbol)
    if params.xsec_struct:  # 阶段三十四 Track 2 开关 A：8 维跨币 / 路径 / 基差结构特征列追加在样本表上（只读 dense 与扩展面板的 premium_close；开关关闭时这一段不存在）
        table = xsf.attach(table, dense, aux.premium_close, btc_symbol=params.btc_symbol)
    if params.rules.phase23:  # 阶段二十三 Track 0：因果 Regime 缩放序列（开关关闭时 None）
        regime, regime_panel = load_regime(dense, params, smoke=smoke)
    grid = None
    if params.model_kind == TCN_DUAL:  # 阶段十五-B 第二批：只读 outputs/ 下的 5 分钟网格导出产物（像面板一样断言 max(timestamp) < sealed_from）
        used = np.unique(table.symbol_idx)
        grid = (
            g5.synthetic_grid_5m(dense, used) if in_memory else g5.load_grid_5m(
                params.grid_5m_dir, dense, symbols=used, start=params.data_start, end=params.data_end, sealed_from=seal
            )
        )
    folds = build_folds(params.folds)
    codes = split_codes(table, folds)
    btc_ret = bt.btc_daily_returns(dense, params.btc_symbol, folds[0].test_start, folds[-1].test_end)
    info = {
        "source": source, "n_rows": int(n_rows), "n_symbols": int(dense.n_symbols), "n_hours": int(dense.n_hours),
        "build_seconds": time.perf_counter() - started,
        **({"grid_5m": dict(grid.info)} if grid is not None else {}),
    }
    return World(
        dense=dense, universe=universe, table=table, folds=folds, codes=codes, btc_ret=btc_ret, info=info, aux=aux, train=train, grid=grid,
        batch2=batch2, regime=regime, regime_panel=regime_panel,
        selloff_returns=bt.causal_btc_168h_returns(dense, params.btc_symbol) if params.rules.selloff else None,  # 阶段三十二 Track 1B（开关关闭时 None）
    )


def _batch2_folder(params: AiParams) -> Path:
    """Batch 2 开发特征面板目录：特征组或 Regime 缩放打开时才有意义（配置给了就用配置的，否则是登记的缺省目录）。"""
    return params.batch2_panel_dir if params.batch2_panel_dir is not None else b2f.default_panel_dir()


def with_batch2(table: SampleTable, dense: DensePanel, params: AiParams, *, smoke: bool) -> tuple[SampleTable, dict[str, Any]]:
    """阶段二十三 Track 1（口径 K9 / K10）：把 ``window.batch2_feature_groups`` 展开的 Batch 2 特征列追加到 ``SampleTable.tab`` 之后。

    冒烟用由合成行情确定性生成的面板；正式运行只读 ``outputs/p23_dev_batch2_panel/``（整份文件与读回的行都断言 ``max(timestamp) < sealed_from``），
    逐币种列只读回样本表里出现的 ``(合约, 决策时点)`` 主键。原表整行为 NaN 的不合格样本，追加列同样为 NaN。返回新样本表与面板登记
    （``{"source", "identity"}``；``identity`` 是两份 Parquet 的字节数与 SHA-256，进折缓存指纹与复用签名）。
    """
    names = params.batch2_names
    per_names = [name for name in names if name in b2f.PER_SYMBOL_COLUMNS]
    market_names = [name for name in names if name in b2f.MARKET_FEATURES]
    seal = params.sealed_from or DEV_SEALED_FROM
    if smoke:
        per_symbol, market = b2f.synthetic_batch2(dense)
        registry = {"source": "synthetic", "identity": None}
    else:
        folder = _batch2_folder(params)
        keys = pl.DataFrame({
            "symbol": [table.symbols[j] for j in table.symbol_idx],
            "timestamp": pl.Series([table.start + HOUR * int(hour) for hour in table.hour_idx], dtype=pl.Datetime("ms", "UTC")),
        }).unique()
        per_symbol = b2f.load_per_symbol(folder, per_names, sealed_from=seal, keys=keys) if per_names else _empty_per_symbol()
        market = b2f.load_market(folder, sealed_from=seal) if market_names else _empty_market()
        registry = {"source": repo_path_text(folder), "identity": b2f.panel_identity(folder)}
    b2_names = [name for name in names if name not in b3f.B3_CORE]  # Batch 3 的列不在这两份面板里（组里没有它时就是全部列名，调用逐位不变）
    extra = b2f.attach(table.symbol_idx, table.hour_idx, dense, per_symbol, market, b2_names)
    extra[np.isnan(table.tab).all(axis=1)] = np.nan
    if b2f.PACK_B3 in params.batch2_groups:  # 阶段二十九 Track 4A（口径 K29-16）：b3_core 4 列按决策时点 t 取宏面板 timestamp = t 的行，列序 = batch2_names
        macro, registry["batch3"] = _load_macro_panel(dense, params, smoke=smoke)
        more = b3f.attach(table, dense, macro)
        more[np.isnan(table.tab).all(axis=1)] = np.nan
        columns = {**{name: extra[:, k] for k, name in enumerate(b2_names)}, **dict(zip(b3f.B3_CORE, more.T, strict=True))}
        extra = np.stack([columns[name] for name in names], axis=1)
    return dataclasses.replace(table, tab=np.concatenate([table.tab, extra], axis=1)), registry


def _empty_per_symbol() -> pl.DataFrame:
    return pl.DataFrame(schema={"symbol": pl.String, "timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in b2f.PER_SYMBOL_COLUMNS}})


def _empty_market() -> pl.DataFrame:
    return pl.DataFrame(schema={"timestamp": pl.Datetime("ms", "UTC"), **{name: pl.Float64 for name in b2f.MARKET_COLUMNS}})


def load_regime(dense: DensePanel, params: AiParams, *, smoke: bool) -> tuple[Any, dict[str, Any]]:
    """阶段二十三 Track 0（登记第 3.2 (B) 节、口径 K5）：由市场级面板生成与 ``dense`` 同一小时轴的 Regime 缩放序列。

    冒烟用合成面板；正式运行只读 ``outputs/p23_dev_batch2_panel/market_1h.parquet``（断言 ``max(timestamp) < sealed_from``）。
    返回 ``(RegimeScale, 市场级面板登记)``。
    """
    if smoke:
        market, registry = b2f.synthetic_batch2(dense)[1], {"source": "synthetic", "identity": None}
    else:
        folder = _batch2_folder(params)
        market = b2f.load_market(folder, sealed_from=params.sealed_from or DEV_SEALED_FROM)
        registry = {"source": repo_path_text(folder), "identity": {b2f.MARKET_FILE: b2f.file_identity(folder / b2f.MARKET_FILE)}}
    rules = params.rules
    if rules.regime_scale_mode == b2f.REGIME_B3:  # 阶段二十九 Track 4A（口径 K29-16）：R1_B3 = R0_DEF 的 4 个指标 + Batch 3 宏面板的 4 个，同一套算式
        macro, batch3 = _load_macro_panel(dense, params, smoke=smoke)
        registry = {**registry, "batch3": batch3}
        return (
            b3f.regime_scale_b3(market, macro, start=dense.start, n_hours=dense.n_hours, defillama_lag=rules.regime_defillama_lag),
            registry,
        )
    return (
        b2f.regime_scale(market, rules.regime_scale_mode, start=dense.start, n_hours=dense.n_hours, defillama_lag=rules.regime_defillama_lag),
        registry,
    )


def _load_macro_panel(dense: DensePanel, params: AiParams, *, smoke: bool) -> tuple[pl.DataFrame, dict[str, Any]]:
    """阶段二十九 Track 4A：Batch 3 开发宏面板（``macro_1h.parquet``）与它的登记 ``{"source", "identity"}``；冒烟用合成面板、身份记 ``None``。
    正式运行只读 ``data.batch3_panel_dir``（缺省 ``outputs/p29_dev_batch3_panel``），读入硬断言封存。"""
    if smoke:
        return b3f.synthetic_macro(dense), {"source": "synthetic", "identity": None}
    folder = params.batch3_panel_dir if params.batch3_panel_dir is not None else b3f.default_panel_dir()
    return b3f.load_macro(folder, sealed_from=params.sealed_from or DEV_SEALED_FROM), {"source": repo_path_text(folder), "identity": b3f.panel_identity(folder)}


def window_info(params: AiParams, world: World) -> dict[str, Any]:
    return {
        "panel_start": params.data_start.isoformat(), "panel_end": params.data_end.isoformat(),
        "oos_start": world.oos_start.isoformat(), "oos_end": world.oos_end.isoformat(), "n_days": params.n_days,
        "n_months": len(world.folds) * params.folds.test_months, "n_folds": len(world.folds), "fit_start": params.folds.fit_start.isoformat(),
        "n_test_windows": int((world.codes == SPLIT_TEST).any(axis=1).sum()),
    }

# --------------------------------------------------------------------------------------
# 样本盘点
# --------------------------------------------------------------------------------------
def run_sample_inventory(
    cfg: dict[str, Any], *, smoke: bool = False, save: bool = True, console: Console | None = None, write_report: bool = True,
) -> dict[str, Any]:
    """先出 12 折样本盘点：正式运行落盘到 ``reports/indep_ai/phase9_sample_inventory/``，冒烟只写 ``outputs/``。"""
    params = smoke_params(load_params(cfg)) if smoke else load_params(cfg)
    con = console or rp.make_console()
    con.print("[1/2] 读取面板、刷新月度币池并构造全部候选样本 ...")
    world = build_world(params, smoke=smoke)
    con.print(f"      {world.info['n_rows']:,} 行 / {world.info['n_symbols']} 个合约，{world.table.n:,} 个候选样本（{world.info['build_seconds']:.1f} 秒）")
    inventory = sample_inventory(
        world.table, world.universe, world.folds, params.window, params.universe.top_n, train=world.train
    )
    summary = {
        "run_id": INVENTORY_RUN_ID, "smoke": smoke, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {key: world.info[key] for key in ("source", "n_rows", "n_symbols")}, "window": window_info(params, world),
        "top_n": params.universe.top_n, "folds": [dict(fold_row(fold), fold_id=fold.index) for fold in world.folds],
    }
    for table in rp.rich_tables(rp.inventory_sections(inventory, folds=world.folds, top_n=params.universe.top_n)):
        con.print(table)
    if save:
        markdown = rp.inventory_markdown(inventory, summary=summary, folds=world.folds, top_n=params.universe.top_n)
        payload = json.dumps(rp.jsonable({"summary": summary, "inventory": inventory}), ensure_ascii=False, indent=2)
        out_dir = params.output_dir / (f"smoke_{INVENTORY_RUN_ID}" if smoke else INVENTORY_RUN_ID)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sample_inventory.json").write_text(payload, encoding="utf-8")
        if not smoke:
            (out_dir / "sample_inventory.md").write_text(markdown, encoding="utf-8")
            if write_report:
                report_dir = params.reports_dir / INVENTORY_RUN_ID
                report_dir.mkdir(parents=True, exist_ok=True)
                (report_dir / "sample_inventory.md").write_text(markdown, encoding="utf-8")
                (report_dir / "sample_inventory.json").write_text(payload, encoding="utf-8")
                (report_dir / "config_snapshot.yaml").write_text(snapshot(cfg, params), encoding="utf-8")
                con.print(f"      样本盘点已写入 {report_dir}（随代码入库）")
    return {"summary": summary, "inventory": inventory}


# --------------------------------------------------------------------------------------
# 逐折训练与样本外预测
# --------------------------------------------------------------------------------------
def tier_weights(table: SampleTable, tiers: TierWeights | None) -> np.ndarray | None:
    """阶段十三-A2 的分层样本权重（规格书 2.2）：交易池成员（:attr:`SampleTable.in_trade_pool`，当月因果构建的 Top-20）取 ``trade_pool``，
    只在训练扩展池里的行取 ``extra_pool``。判定只看样本所在月份的币池（月初只用月初之前的历史构建），严格因果。

    ``tiers`` 为 None（开关关闭）时返回 None：调用方走不加权的原路径，逐位不变。训练 / 交易币池没有解耦时没有「扩展池」可言，直接报错。
    """
    if tiers is None:
        return None
    if table.in_trade_pool is None:
        raise ValueError("universe.train_tier_weights 需要先解耦训练 / 交易币池（universe.train_top_n 与 train_min_adv_usd）")
    return np.where(table.in_trade_pool, tiers.trade_pool, tiers.extra_pool)


def time_decay_weights(hour_idx: np.ndarray, fit: np.ndarray, fit_end: datetime, panel_start: datetime, half_life_days: float | None) -> np.ndarray | None:
    """阶段三十 Track 2 的拟合段指数时间衰减权重（规格书 4.1 节 / 口径 K30-6）：``w_raw = 2^(−Δt / H)``，``Δt = (fold.fit_end − t_i) / 86400 s``，
    ``t_i`` 是样本的决策时刻（面板起点 + ``hour_idx`` 小时）；再按拟合段均值归一为 1.0。只返回拟合段（与 ``fit`` 等长）的权重；验证段与
    测试段恒为等权 1.0（不经过这里）。断言 ``Δt ≥ 0``（拟合段的决策时刻都不晚于 ``fit_end``）、权重全部有限且 > 0、均值恰为 1.0（1e-12）。
    ``half_life_days`` 为 None（开关关闭）时返回 None：调用方走不加权的原路径，逐位不变。"""
    if half_life_days is None:
        return None
    stamps = np.asarray(hour_idx, dtype=np.int64)[np.asarray(fit, dtype=np.int64)]
    delta_seconds = np.asarray([(fit_end - (panel_start + index * HOUR)).total_seconds() for index in stamps], dtype=np.float64)
    if delta_seconds.size and float(delta_seconds.min()) < 0.0:
        raise ValueError(f"拟合段有决策时刻晚于 fold.fit_end（Δt 最小 {float(delta_seconds.min()) / 86400.0:.6f} 天）：时间衰减权重要求 Δt ≥ 0")
    raw = np.power(2.0, -delta_seconds / 86400.0 / float(half_life_days))
    weights = raw / raw.mean()
    if not (np.isfinite(weights).all() and (weights > 0.0).all() and abs(float(weights.mean()) - 1.0) <= 1e-12):
        raise ValueError(f"时间衰减权重必须是有限正数且均值恰为 1.0（得到均值 {float(weights.mean())!r}）")
    return weights


def fit_fold(
    world: World, params: AiParams, fold: int, seed: int, *, telemetry: bool = False, importance: bool = False,
    aux_labels: dict[str, np.ndarray] | None = None,
):
    """训练第 ``fold`` 折：返回 ``(测试行下标, 测试段预测, 训练诊断, 模型)``。

    ``telemetry`` 为真（阶段十一的只读诊断开关）时，TCN 的训练诊断另带最佳训练轮上的 ``train_loss``（规格书 3.2 的训练遥测）；
    缺省不带，已入库的阶段九 / 阶段十汇总结构不变。``importance`` 为真（阶段十三-A 的只读诊断）时，LightGBM / CatBoost 的训练诊断
    另带各特征的 gain 占比 ``feature_importance``（需要 :func:`src.indep_ai.models_tree.gain_share`）。
    ``cs_rank_gauss`` 标签的折内缩放在这里乘上（只看本折拟合段的标签）。

    阶段十三-A2：``universe.train_tier_weights`` 开启时树模型的拟合段与早停验证段同权（:func:`tier_weights`），逐折诊断另带
    ``tier_counts`` / ``weight_sum_fit`` / ``weight_sum_val`` / ``val_loss_weighted``（只描述）；关闭时这些键都不出现。
    """
    table = world.table
    schedule = getattr(params, "train_schedule", None)  # 阶段十八 P1：训练安排（None = 全关；旧测试的轻量参数对象没有这个属性 → 关闭）
    fit, val, test = ts.split_rows(  # 阶段二十二-FIX P0-1：带版本的边界切分；阶段二十八：mlp_multiscale 的标签跨度按 168h 严格截断（口径 K28-10）
        table, world.codes, world.folds[fold], schedule, params.window.hold_hours,
        reach_hours=msm.LABEL_REACH_HOURS if params.model_kind == msm.MLP_MULTISCALE else None,
    )
    clip, spec, target = params.window.label_clip, params.model_params, table.y_fit  # 训练目标：绝对 / 残差 / 排序高斯标签
    cost_aware = getattr(params, "cost_aware", None)  # 阶段十六：交易成本感知训练（旧测试的轻量参数对象没有这个属性 → 关闭）
    if params.window.label_mode == LABEL_RANK_GAUSS:  # Z 值 × 折内尺度 = 原始 24H 标签在拟合段各决策时点横截面标准差的中位数（回到收益量纲）
        target = target * rank_gauss_scale(table.hour_idx, table.y, fit)
    weight = tier_weights(table, params.universe.train_tier_weights)
    if weight is not None and params.model_kind not in WEIGHTED_MODELS:
        raise ValueError(f"分层样本权重只定义在 {WEIGHTED_MODELS} 上，得到 {params.model_kind!r}")
    half_life = getattr(getattr(params, "folds", None), "time_decay_half_life_days", None)  # 旧测试的轻量参数对象没有 folds → 关闭
    decay = (  # 阶段三十 Track 2：拟合段指数时间衰减权重（开关关闭时 None = 原路径；与分层权重互斥，load_params 已校验）
        None if half_life is None
        else time_decay_weights(table.hour_idx, fit, world.folds[fold].fit_end, world.dense.start, half_life)
    )
    if params.model_kind == TCN:  # 序列标准化统计量只在本折拟合段上估计
        mu, sigma = seq_statistics(table.seq, fit)
        result = train_tcn_fold(standardize_seq(table.seq, mu, sigma, params.window), target, fit, val, test, table.hour_idx, spec, seed, label_clip=clip)
    elif params.model_kind == tr.RIDGE:
        result = tr.fit_predict_ridge(table.tab, target, fit, val, test, spec, seed, label_clip=clip, table_clip=params.window.table_clip)
    elif params.model_kind in (tr.LGBM, tr.CATBOOST):
        fitter = tr.fit_predict_lgbm if params.model_kind == tr.LGBM else tr.fit_predict_catboost
        result = fitter(  # 阶段三十 Track 2：时间衰减只给拟合段 sample_weight，早停的验证段不加权（eval_weight=None，规格书 4.1）
            table.tab, target, fit, val, test, spec, seed, label_clip=clip, return_model=importance,
            sample_weight=decay if decay is not None else None if weight is None else weight[fit], eval_weight=None if (weight is None or decay is not None) else weight[val],
        )
    elif params.model_kind == msm.MLP_MULTISCALE:  # 阶段二十八 Track 3：原生多尺度多头网络的时间块成本感知训练（单时点）
        result = ca.fit_predict_multiscale(world, params, fold, seed, curves=getattr(params, "training_curves", False))
    elif params.model_kind in MLP_KINDS and cost_aware is not None or params.model_kind in (csa.CS_ATTN, fc.MLP_FILM_CTX, *P32_MODEL_KINDS):  # 阶段十六 / 阶段三十 Track 3 / 阶段三十二：按时间块训练，交易项经可导账本回传
        if aux_labels is None:
            aux_labels = forward_aux_labels(world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours)
        result = ca.fit_predict_cost_aware(
            world, params, fold, seed, curves=getattr(params, "training_curves", False), cs_loss=getattr(params, "cs_loss", None),
            trade_phases=getattr(params, "trade_phases", None), decay=decay, aux_labels=aux_labels,
        )
    elif params.model_kind in MLP_KINDS:
        aux_targets = None
        if params.model_kind == mlp.MLP_MULTITASK:
            if aux_labels is None:  # 调用方没有预先算好时现算（与跨种子重复计算的结果逐位相同）
                aux_labels = forward_aux_labels(world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours)
            aux_targets = {name: values for name, values in aux_labels.items()}
        result = mlp.fit_predict_mlp(
            table.tab, target, aux_targets, fit, val, test, spec, params.model_kind, seed,
            label_clip=clip, table_clip=params.window.table_clip,
            feature_names=getattr(params, "table_feature_names", None), curves=getattr(params, "training_curves", False),
            sample_order=None if schedule is None else schedule.sample_order,  # 阶段十八 P1：None = 缺省的打乱次序（逐位不变）
        )
    elif params.model_kind == TCN_DUAL:  # 阶段十五-B 第二批：三路输入都只在本折拟合段上估计标准化统计量（先差分与标准化，再构造视图）
        mu, sigma = seq_statistics(table.seq, fit)
        rows = np.concatenate([fit, val, test])
        raw, masks = g5.minute_windows(world.grid, table.symbol_idx[rows], table.hour_idx[rows])
        gmu, gsigma = g5.grid_statistics(raw, masks, np.arange(fit.size))
        shown = g5.minute_branch_input(
            g5.standardize_grid(raw, masks, gmu, gsigma, eps=params.window.std_eps, clip=params.window.std_clip), masks, spec.minute_view
        )
        if aux_labels is None:
            aux_labels = forward_aux_labels(world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours)
        result = dual.fit_predict_dual(
            standardize_seq(table.seq, mu, sigma, params.window), shown, table.tab, target, aux_labels, fit, val, test, spec, seed,
            label_clip=clip, table_clip=params.window.table_clip,
            feature_names=getattr(params, "table_feature_names", None), curves=getattr(params, "training_curves", False),
        )
    else:
        raise ValueError(f"fit_fold 只拟合单个模型，不拟合集成 {params.model_kind!r}（集成在 run_indep_ai 里逐个子模型调用）")
    info = result.info
    row = {
        "fold": fold, "n_fit": int(fit.size), "n_val": int(val.size), "n_test": int(test.size), "best_epoch": info["best_epoch"],
        "n_epochs": info["n_epochs"], "val_loss": info.get("val_loss", info.get("best_val_loss")),
        "seconds": info.get("seconds", info.get("train_seconds")), "peak_gpu_mb": info.get("peak_gpu_mb"),
        "peak_rss_mb": info.get("peak_rss_mb") or peak_rss_mb(),
        **{key: info.get(key) for key in ("device", "torch_version", "cuda_version", "device_name")},
    }
    if weight is not None:  # 阶段十三-A2：分层权重的逐折登记（交易池 / 扩展池的样本数与权重和；早停实际盯的加权验证损失）
        trade = table.in_trade_pool
        row["tier_counts"] = {
            "fit_trade": int(trade[fit].sum()), "fit_extra": int(fit.size - trade[fit].sum()),
            "val_trade": int(trade[val].sum()), "val_extra": int(val.size - trade[val].sum()),
        }
        row["weight_sum_fit"], row["weight_sum_val"] = float(weight[fit].sum()), float(weight[val].sum())
        row["val_loss_weighted"] = info.get("val_loss_weighted")
    if decay is not None and cost_aware is None:  # 阶段三十 Track 2：树模型的逐折权重登记（只描述；成本感知路径的登记在 cost_aware 块里）
        row["time_decay"] = {
            "half_life_days": float(params.folds.time_decay_half_life_days), "w_min": float(decay.min()), "w_max": float(decay.max()),
            "w_mean": float(decay.mean()), "n_fit": int(decay.size),
        }
    if "film_ctx" in info:  # 阶段三十 Track 3：体制内化 FiLM 的只读诊断（只描述）
        row["film_ctx"] = info["film_ctx"]
    history, best = info.get("history"), info.get("best_epoch")
    if telemetry and history and best:  # TCN：最佳训练轮上的训练损失（树模型没有逐轮历史，不记）
        row["train_loss"] = history[int(best) - 1]["train_loss"]
    phase15 = getattr(params, "phase15", False)  # 阶段十五-B 的登记只在阶段十五的配置上出现；其余配置的逐折诊断一个键都不多
    if phase15 and getattr(params, "training_curves", False) and info.get("curve_best") is not None:  # 同口径训练曲线的摘要（逐轮主任务 / 总损失 + 最佳轮明细）
        row["curve"] = curve_digest(info)
    if phase15 and info.get("all_nan_columns"):  # 拟合段整列缺失、对全部行固定填 0.0 的附加列（单列告警）
        row["unestimatable_columns"] = list(info["all_nan_feature_names"] or info["all_nan_columns"])
    if (phase15 or cost_aware is not None) and params.model_kind in PARAM_KINDS:  # 实际可训练张量元素总数与真实输入宽度（训练函数里已与闭式核对相等）
        row["n_params"], row["n_features"] = int(info["n_params"]), int(info["n_features"])
    if cost_aware is not None:  # 阶段十六：交易成本感知训练的逐折登记（只描述）
        row["cost_aware"] = info["cost_aware"]
    if "multiscale" in info:  # 阶段二十八 Track 3：门控诊断的逐折登记（只描述；口径 K28-10）
        row["multiscale"] = info["multiscale"]
    if "cs_loss" in info:  # 阶段十九 P1-B：横截面损失的逐折登记（只描述）
        row["cs_loss"] = info["cs_loss"]
    if getattr(result, "pred_test_alt", None) is not None:  # 并行选轮对照的测试预测另传（不进 row 登记）：阶段十九 P1-B 的 cs_loss / 阶段二十二 P1 的 select_by_trade
        row["_cs_loss_alt_pred"] = result.pred_test_alt
    if "asym_ls" in info:  # 阶段三十二 Track 2：拟合段因果常数 τ_fit,80 / c_fit 与样本外挤空头诊断（只描述）
        row["asym_ls"] = info["asym_ls"]
    if "tcn_ca" in info:  # 阶段三十二 Track 3：聚合 / 标准化的逐折登记（只描述）
        row["tcn_ca"] = info["tcn_ca"]
    if getattr(result, "squeeze_prob", None) is not None:  # 阶段三十二 Track 2：测试段每一行的挤空概率（主 / 并行检查点各一份；不进 row 登记）
        row["_squeeze_prob"], row["_squeeze_prob_alt"] = result.squeeze_prob, result.squeeze_prob_alt
    if schedule is not None:  # 阶段十八 P1：训练安排的逐折登记（只描述）——每轮更新步数（时间块路径 = 块数；小批量路径 = ⌈样本数 / 批大小⌉）与 H 标签的覆盖
        row["train_schedule"] = {
            "sample_order": schedule.sample_order, "label_horizon_hours": schedule.label_horizon_hours, "shuffle_chunks": schedule.shuffle_chunks,
            "updates_per_epoch": int(info["cost_aware"]["n_chunks"]) if cost_aware is not None else (
                (int(fit.size) + int(spec.batch_size) - 1) // int(spec.batch_size) if hasattr(spec, "batch_size") else 1
            ),  # 树模型一轮 = 一次提升 = 一次更新（没有批大小）
        }
        if schedule.label_horizon_hours is not None:
            row["train_schedule"]["label_coverage"] = ts.label_coverage(table, fit, val, test)
        if schedule.boundary_version != ts.BOUNDARY_LEGACY:  # 阶段二十二-FIX P0-1：严格边界切分只在打开时登记（关闭时逐折诊断逐字节不变）
            row["train_schedule"][ts.BOUNDARY_KEY] = schedule.boundary_version
    if phase15 and params.model_kind == TCN_DUAL:  # 分钟分支视图与整窗全屏蔽的样本数（只描述）；被短路掉的训练微批数（工程提速，只描述）
        row["minute_view"], row["n_empty_minute_window"] = info.get("minute_view"), info.get("n_empty_minute_window")
        row["n_minute_skipped_batches"] = info.get("n_minute_skipped_batches")
    if importance and result.model is not None:
        row["feature_importance"] = tr.gain_share(result.model, params.model_kind).tolist()
    return test, result.pred_test, row, result.model


def _diagnostics(table: SampleTable, rows: np.ndarray, pred: np.ndarray, fold_ids: np.ndarray) -> dict[str, Any]:
    """样本外预测诊断：全局与逐折的 RankIC / ICIR / RMSE（未截断标签，锁定裁判层的 IC 定义）。

    ``cs_residual`` 模式（``table.y_residual`` 不为 None）另报对残差标签的 ``rank_ic_residual`` 与 ``rmse_residual``：
    残差只在一个时间戳内减去同一个常数，按单时间戳排序与对绝对收益的 RankIC 逐位相等；``rank_ic`` / ``rmse`` 仍是对绝对收益的。
    """
    residual = table.y_residual is not None
    columns = {"timestamp": table.hour_idx[rows], "score": pred, "fwd_ret": table.y[rows], "fold": fold_ids}
    if residual:
        columns["res_ret"] = table.y_residual[rows]
    frame = pl.DataFrame(columns).filter(
        pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite() & pl.col("score").is_not_null() & pl.col("score").is_finite()
    )

    def block(part: pl.DataFrame, target: str = "fwd_ret") -> dict[str, Any]:
        ic = mt.rank_ic_table(part, target_col=target)
        error = part["score"] - part[target]
        return {
            "n": int(part.height), "n_sections": int(ic.height), "rank_ic": mt.ic_summary(ic["rank_ic"], 365.0),
            "rmse": float(np.sqrt((error**2).mean())) if part.height else None,
        }

    folds = []
    for (k,), part in frame.group_by("fold", maintain_order=True):
        item = block(part)
        row = {"fold": int(k), "n": item["n"], "n_sections": item["n_sections"], "rank_ic": item["rank_ic"]["mean_rank_ic"], "rmse": item["rmse"]}
        if residual:
            extra = block(part, "res_ret")
            row.update(rank_ic_residual=extra["rank_ic"]["mean_rank_ic"], rmse_residual=extra["rmse"])
        folds.append(row)
    out = {"global": block(frame), "folds": folds}
    if residual:
        extra = block(frame, "res_ret")
        out["global"].update(rank_ic_residual=extra["rank_ic"], rmse_residual=extra["rmse"])
    return out


def curve_digest(info: dict[str, Any]) -> dict[str, Any]:
    """逐折同口径训练曲线的入库摘要（阶段十五-B，规格书 1.2）。

    逐轮的拟合段 / 验证段主任务损失与总损失（训练态的 ``train_loss`` 另列；各取 8 位小数），另带最佳轮（验证主任务损失最低）上的明细：
    主任务 / 各辅助头 / 总损失与有效样本数。完整的逐轮逐头曲线只留在训练函数的返回值里，不入库。
    """

    def column(entries: list[dict[str, Any]], side: str | None, key: str) -> list[float | None]:
        out = []
        for entry in entries:
            block = entry if side is None else entry.get(side)
            value = None if not block or block.get(key) is None else round(float(block[key]), 8)
            out.append(value)
        return out

    history, best = info.get("history") or [], info.get("curve_best") or {}
    return {
        "epochs": len(history), "best_epoch": best.get("epoch"),
        "fit_main": column(history, "fit", "main_loss"), "val_main": column(history, "val", "main_loss"),
        "fit_total": column(history, "fit", "total_loss"), "val_total": column(history, "val", "total_loss"),
        "train_loss": column(history, None, "train_loss"),
        "best": {
            side: {
                "main_loss": best[side].get("main_loss"), "total_loss": best[side].get("total_loss"),
                "n_main": best[side].get("n_main"), "n_main_finite": best[side].get("n_main_finite"),
                "aux_losses": best[side].get("aux_losses"), "n_aux": best[side].get("n_aux"),
                **({"mix_loss": best[side].get("mix_loss")} if "mix_loss" in best[side] else {}),  # 阶段三十 D01：scale_gate 的融合输出对 24H 的 Huber（只在这种运行上出现）
            }
            for side in ("fit", "val") if side in best
        },
    }


def fold_code_modules(kind: str) -> tuple[str, ...]:
    """按折完成标记的输入指纹里计入源码的模块（阶段十五-B）：只哈希**这一类模型的训练路径**会用到的模块——模型本身、数据集
    （切分 / 标签 / 折内标准化）与稠密面板（第二批另加 5 分钟网格模块）。编排、报告与横向对比这些只搬运参数的模块不在其内，
    所以给别的模型类别加代码不会让正在续跑的折作废；训练路径上的任何一行改动都会让指纹变化。"""
    shared = ("dataset.py", "universe.py")
    if kind == TCN:
        return ("models_tcn.py", *shared)
    if kind in MLP_KINDS:
        return ("models_mlp.py", *shared)
    if kind == csa.CS_ATTN:  # 阶段二十四 Track 1B：横截面注意力网络借用 models_mlp 的预测 / 缩放助手
        return ("models_cs_attn.py", "models_mlp.py", *shared)
    if kind == msm.MLP_MULTISCALE:  # 阶段二十八 Track 3：原生多尺度网络借用 models_mlp 的预测 / 缩放助手
        return ("models_multiscale.py", "models_mlp.py", *shared)
    if kind == fc.MLP_FILM_CTX:  # 阶段三十 Track 3：FiLM × 截面上下文网络借用 models_mlp 的主干 / 预测 / 缩放助手
        return ("models_film_ctx.py", "models_mlp.py", *shared)
    if kind == ASYM_LS:  # 阶段三十二 Track 2（口径 K32-4）：多空解耦网络借用 models_mlp 的预测 / 缩放助手
        return ("models_asym_ls.py", "models_mlp.py", *shared)
    if kind == TCN_CA:  # 阶段三十二 Track 3（口径 K32-6）：残差块来自 models_tcn，预测 / 缩放助手来自 models_mlp
        return ("models_tcn_ca.py", "models_tcn.py", "models_mlp.py", *shared)
    if kind == TCN_DUAL:
        return ("models_tcn_dual.py", "models_tcn.py", "grid_5m.py", *shared)
    return ("models_tree.py", *shared)


def _training_cost(params: AiParams) -> dict[str, Any]:
    """阶段二十二-FIX P0-3：成本感知训练的交易项在训练里实际按它回放的基准成本档（``cost.base_tag`` 指向的那一档）。非成本感知的
    运行不计入——它们的指纹与阶段十五及以前逐位相同。"""
    if params.cost_aware is None:
        return {}
    return {"training_cost": {"base_tag": params.cost.base_tag, **dataclasses.asdict(params.cost.levels[params.cost.base_tag])}}


def _training_execution_modules(params: AiParams) -> tuple[str, ...]:
    """成本感知训练在可导账本里逐块精确回放时用到的执行模块源码（阶段二十二-FIX P0-3）：可导交易层与回测器始终计入；订单复核、
    离散数量成交只在对应开关打开时计入（关闭时模块列表与此前逐位相同）。"""
    names = ["cost_aware.py", "backtester.py"]
    if params.rules.order_risk_review:
        names.append("order_review.py")
    if params.rules.discrete:
        names.append("execution.py")
        if params.rules.exchange_filter_profile is not None:
            names.append("exchange_filters.py")
    return tuple(names)


def world_fingerprint(world: World, params: AiParams, flags: Sequence[Any] = ()) -> str:
    """一次运行里全部折的输入指纹（BLAKE2b，32 位十六进制）：样本表的全部模型输入数组、稠密面板数组、折切分、全部参数、
    运行期诊断开关，以及这一类模型训练路径上的模块源码（:func:`fold_code_modules`；第二批另有 5 分钟网格数组）。任何一项变了
    指纹就变，旧的按折完成标记一律作废，绝不把不同输入上的折拼在一起。"""
    h = hashlib.blake2b(digest_size=16)

    def add_array(name: str, array: Any) -> None:
        if array is None:
            h.update(f"{name}:None;".encode())
            return
        values = np.asarray(array)
        h.update(f"{name}:{values.dtype.str}:{values.shape};".encode())
        if values.size == 0:
            return
        if values.dtype.kind in "OUSU":
            h.update("\x00".join(str(item) for item in values.ravel().tolist()).encode())
        else:
            h.update(memoryview(values if values.flags.c_contiguous else np.ascontiguousarray(values)).cast("B"))

    table = world.table
    h.update(repr((table.symbols, table.start, table.month_starts)).encode())
    for name in ("symbol_idx", "hour_idx", "month_idx", "n_valid", "eligible", "y", "sigma_day", "seq", "tab", "y_residual", "in_trade_pool", "y_rank_gauss"):
        add_array(name, getattr(table, name))
    if getattr(table, "y_vol_orth", None) is not None:  # 阶段三十四 Track 2 开关 B：cs_vol_orth 的 y⊥ 只在非 None 时计入，关闭时指纹逐位不变（口径 K34-4）
        add_array("y_vol_orth", table.y_vol_orth)
    add_array("codes", world.codes)
    dense = world.dense
    h.update(repr((dense.symbols, dense.start)).encode())
    for name in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "funding_rate", "valid"):
        add_array(name, getattr(dense, name))
    h.update(repr([fold_row(fold) for fold in world.folds]).encode())
    rules = dataclasses.asdict(params.rules)
    if not params.rules.no_reversal:  # 阶段十六的新键关闭时不计入：指纹与阶段十五及以前逐位相同，已落盘的按折完成标记不作废
        rules.pop("no_reversal")
    if not params.rules.deadband_post_scale:  # 阶段十七-ENG 的新键同理（关闭时不计入，指纹逐位不变）
        rules.pop("deadband_post_scale")
    if not params.rules.order_risk_review:  # 阶段十八 P0 的新键同理
        rules.pop("order_risk_review")
    if not params.rules.order_review_conservative:  # 阶段十九 P0 的保守订单复核：关闭时不计入，指纹逐位不变
        rules.pop("order_review_conservative", None)
    if not params.rules.phase20:  # 阶段二十的弱信号滤网：关闭时两个键都不计入，指纹逐位不变
        rules.pop("weak_entry_filter_quantile", None)
        rules.pop("weak_entry_filter_lookback_days", None)
    if not params.rules.phase22:  # 阶段二十二 P0-B 的离散数量成交：关闭时五个键都不计入，指纹逐位不变（exchange_filter_profile 另有自己的键）
        for key in bt.PHASE22_TRADING_KEYS:
            rules.pop(key, None)
    if not params.rules.execution_watch:  # 阶段二十二-FIX 返工 08 的事后敞口观测：关闭时不计入，指纹逐位不变
        rules.pop("execution_watch", None)
    if not params.rules.phase23:  # 阶段二十三 Track 0 的两个键：关闭时不计入，指纹逐位不变
        for key in bt.PHASE23_TRADING_KEYS:
            rules.pop(key, None)
    if params.rules.phase_budget is None:  # 阶段二十二 P0-C 的两个键：关闭时不计入，指纹逐位不变
        rules.pop("phase_budget", None)
    if params.rules.resize_fraction is None:
        rules.pop("resize_fraction", None)
    if params.rules.pred_ema_halflife_days is None:  # 阶段二十七 Track 1 的因果预测平滑：关闭时不计入，指纹逐位不变
        rules.pop("pred_ema_halflife_days", None)
    if params.rules.macro_gate_min_z is None:  # 阶段二十八 Track 1 的大周期方向门控：关闭时不计入，指纹逐位不变
        rules.pop("macro_gate_min_z", None)
    for key in bt.PHASE30_TRADING_KEYS:  # 阶段三十 Track 1 的慢入快出：关闭时不计入，指纹逐位不变
        if getattr(params.rules, key) is None:
            rules.pop(key, None)
    if not params.rules.phase_budget_allow_regime_resize:  # 阶段三十二 Track 1A / 1B 的三个键：默认关闭时不计入，指纹逐位不变（口径 K32-1）
        rules.pop("phase_budget_allow_regime_resize", None)
    if params.rules.selloff_open_fraction is None:
        for key in ("selloff_open_fraction", "selloff_btc_7d_thresh"):
            rules.pop(key, None)
    if params.rules.exchange_filter_profile is None:  # 阶段三十三 Track 1B：关闭时不计入，指纹逐位不变
        rules.pop("exchange_filter_profile", None)
    if params.rules.exclude_top_adv_k == 0:  # 阶段三十三 Track 2A：关闭时不计入，指纹逐位不变
        rules.pop("exclude_top_adv_k", None)
    if float(params.rules.short_weight_scale) == 1.0:  # 阶段三十三 Track 2B：关闭时不计入，指纹逐位不变
        rules.pop("short_weight_scale", None)
    if params.rules.affordability_mode is None:  # 阶段三十四 Track 1A：因果可执行预算守卫关闭时不计入，指纹逐位不变
        rules.pop("affordability_mode", None)
    folds_declared = dataclasses.asdict(params.folds)
    if params.folds.time_decay_half_life_days is None:  # 阶段三十 Track 2 的指数时间衰减：关闭时不计入，指纹逐位不变（口径 K30-6）
        for key in PHASE30_FOLD_KEYS:
            folds_declared.pop(key, None)
    if params.rules.decision_stride_days == 1:  # 主动调仓日历关闭时两个键都不计入
        rules.pop("decision_stride_days")
        rules.pop("decision_day_phase")
    schedule = getattr(params, "train_schedule", None)  # 阶段十八 P1：训练安排打开时指纹才计入它的键与 train_schedule.py 的源码（全关时逐位不变）
    h.update(json.dumps(rp.yamlable({
        "window": dataclasses.asdict(params.window), "universe": dataclasses.asdict(params.universe), "folds": folds_declared,
        "rules": rules, "seeds": list(params.seeds), "model_kind": params.model_kind,
        "model_params": {**dataclasses.asdict(params.model_params), **ts.declared(schedule),
                         **({"short_slope_fixed": True} if getattr(params, "short_slope_fixed", False) else {}),
                         **({"cs_loss": dataclasses.asdict(params.cs_loss)} if getattr(params, "cs_loss", None) is not None else {}),
                         **_trade_phases_declared(params)},
        **_batch2_declared(params, world),  # 阶段二十三 Track 1：Batch 2 特征组关闭时是空字典，指纹逐位不变
        **({"multiscale_features": True} if params.multiscale_features else {}),  # 阶段二十八 Track 2：关闭时没有这个键，指纹逐位不变（追加列本身已进 tab）
        **({PHASE34_WINDOW_KEY: True} if params.xsec_struct else {}),  # 阶段三十四 Track 2 开关 A：关闭时没有这个键，指纹逐位不变（追加列本身已进 tab）
        "run_name": params.run_name, "flags": list(flags),
        "training_curves": params.training_curves,  # 逐折登记里带不带曲线摘要取决于它
        "cost_aware": None if params.cost_aware is None else {
            **dataclasses.asdict(params.cost_aware), **ts.declared_cost_aware(schedule),
            **({"fast_fit": True} if ca.fast_fit_enabled() else {}),
            **_training_cost(params),  # 阶段二十二-FIX P0-3：交易项在训练里实际按它回放的基准成本档
        },
    }), sort_keys=True, ensure_ascii=False).encode())
    if getattr(world, "grid", None) is not None:  # 阶段十五-B 第二批：5 分钟网格数组同样是模型输入
        add_array("grid_keys", world.grid.keys)
        add_array("grid_values", world.grid.values)
        add_array("grid_masks", world.grid.masks)
    folder = Path(__file__).parent
    # 阶段十六：交易成本感知训练的训练路径另含可导交易层与回测器；关闭时模块列表与阶段十五及以前逐位相同
    for name in fold_code_modules(params.model_kind) + (() if params.cost_aware is None else _training_execution_modules(params)) + (
        ("cs_loss.py",) if getattr(params, "cs_loss", None) is not None else ()
    ) + (
        ("train_schedule.py",) if params.model_kind in mlp.MLP_KINDS or params.model_kind == csa.CS_ATTN or schedule is not None else ()
    ) + (  # 阶段二十三：Batch 2 特征列的拼接出自 batch2_features.py，特征组声明时它的源码同样计入指纹（Regime 序列只在回放里读，不进这里）
        ("batch2_features.py",) if params.batch2_groups is not None else ()
    ) + (  # 阶段二十九：b3_core 列的拼接出自 batch3_features.py，组里声明了它时源码同样计入指纹
        ("batch3_features.py",) if params.batch2_groups is not None and b2f.PACK_B3 in params.batch2_groups else ()
    ) + (  # 阶段二十八：跨尺度特征的拼接出自 multiscale_features.py，开关打开时它的源码同样计入指纹
        ("multiscale_features.py",) if params.multiscale_features else ()
    ) + (  # 阶段三十四：8 维结构特征的拼接出自 xsec_struct.py，开关打开时它的源码同样计入指纹
        ("xsec_struct.py",) if params.xsec_struct else ()
    ):  # 阶段十八 P1：MLP 的训练路径（models_mlp.py）引用 train_schedule.py 的常数，它的源码同样计入指纹
        h.update(name.encode())
        h.update((folder / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _batch2_declared(params: AiParams, world: World | None, *, smoke: bool = False) -> dict[str, Any]:
    """阶段二十三 Track 1（口径 K9）：Batch 2 特征组关闭时是空字典（折缓存指纹与复用签名逐位不变）；打开时并入特征组名、特征列名与
    面板两份 Parquet 的身份（字节数 + SHA-256）。``world`` 给出时用样本世界建表时登记的身份；没有 ``world`` 时（复用签名的逐键核对）
    冒烟记 ``None``（冒烟只用合成面板，不读本地面板的一个字节），正式运行按面板目录现读。"""
    if params.batch2_groups is None:
        return {}
    out: dict[str, Any] = {"batch2_feature_groups": list(params.batch2_groups), "batch2_feature_names": list(params.batch2_names)}
    if world is not None and world.batch2 is not None:
        out["batch2_panel"] = world.batch2["identity"]
    elif smoke:
        out["batch2_panel"] = None
    else:
        out["batch2_panel"] = b2f.panel_identity(_batch2_folder(params))
    if b2f.PACK_B3 in params.batch2_groups:  # 阶段二十九 Track 4A：组里带 b3_core 时另并入 Batch 3 宏面板的身份（没有它时没有这个键，指纹逐位不变）
        if world is not None and world.batch2 is not None and world.batch2.get("batch3") is not None:
            out["batch3_panel"] = world.batch2["batch3"]["identity"]
        elif smoke:
            out["batch3_panel"] = None
        else:
            out["batch3_panel"] = b3f.panel_identity(params.batch3_panel_dir or b3f.default_panel_dir())
    return out


def _check_reuse_panel(world: World, summary: dict[str, Any], source: Path) -> None:
    """阶段二十三 Track 1（口径 K9）：源运行如果读过 Batch 2 面板，它汇总里登记的面板身份（``batch2.panel.identity``）必须与当前运行
    读的那一份逐字节相同——面板重新导出过而源预测没重算的，在这里拒绝。当前运行没读面板（融合场没有声明特征组）时没有可比的对象，不拦。"""
    recorded = ((summary.get("batch2") or {}).get("panel") or {}).get("identity")
    current = (world.batch2 or {}).get("identity")
    if recorded is not None and current is not None and recorded != current:
        raise ValueError(
            f"复用拒绝：{source.as_posix()} 读的 Batch 2 面板与当前面板不是同一份（源登记 {recorded}，当前 {current}）"
            "——面板重新导出过，源预测依赖的特征文件已不是它训练时读的那一份"
        )


def _rows_digest(rows: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(rows, dtype=np.int64).tobytes(), digest_size=16).hexdigest()


def _float_digest(values: Any) -> str:
    """预测数组的 BLAKE2b（32 位十六进制）：按 float64 的字节算，npz 里存的就是这些字节（写与读算出的哈希逐位相同）。"""
    return hashlib.blake2b(np.ascontiguousarray(values, dtype=np.float64).tobytes(), digest_size=16).hexdigest()


def _text_digest(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def fold_marker_problems(
    meta: Any, rows: Any, pred: Any, alt: Any, *, seed: int, fold: int, fingerprint: str,
    expected: np.ndarray | None = None, window: tuple[datetime, datetime] | None = None, alt_required: bool = False,
    row: Any = None, stored_fingerprint: Any = None,
) -> list[str]:
    """按折完成标记的强校验（阶段二十二-FIX P0-3 → 返工 11）：文件内元数据与数组逐项核对，返回全部不符项（空列表 = 通过）。
    写入前（:meth:`FoldCache.store`）与读回时（:meth:`FoldCache.load` / :meth:`FoldCache.load_alt` 共用的
    :meth:`FoldCache._validated`）走的是这同一套校验。

    ``expected`` / ``window`` 给出时另与当前样本表对照：第 ``fold`` 折测试段的样本表行号与首末决策时点。校验不只看文件名——
    把 seed 42 fold 0 的标记复制成 seed 1042 fold 1 的名字，元数据里的种子与折号对不上，一律拒绝。
    返工 11 另核对三样内容的哈希：主预测（换成别的同样长度的有限数组、打乱顺序、整体缩放都算被改过）、并行选轮对照预测
    （同上）与逐折训练登记（``row``：最佳轮、拟合行数这些登记项被改过）；文件里另存的那份输入指纹也要与元数据一致。
    行号这一折的测试段对照当前样本表，所以命中标记读回的行号与 ``--reuse-preds`` 重放时按当前样本表算出的测试段行号必然相同。
    """
    if not isinstance(meta, dict):
        return ["文件内没有元数据（旧版来源不明的标记）"]
    problems: list[str] = []
    if meta.get("format") != FOLD_CACHE_FORMAT:
        problems.append(f"格式版本 {meta.get('format')!r} 不是 {FOLD_CACHE_FORMAT}")
    if meta.get("seed") != int(seed) or meta.get("fold") != int(fold):
        problems.append(f"文件名是 seed {seed} fold {fold}，元数据登记的是 seed {meta.get('seed')} fold {meta.get('fold')}（放错了位置）")
    if meta.get("fingerprint") != fingerprint:
        problems.append("输入指纹不同")
    if stored_fingerprint is not None and str(stored_fingerprint) != fingerprint:
        problems.append("文件里另存的输入指纹与元数据不符")
    rows, pred = np.asarray(rows), np.asarray(pred)
    if rows.dtype != np.int64 or rows.ndim != 1:
        problems.append(f"行号数组不是一维 int64（{rows.dtype.str} {rows.shape}）")
    if rows.size != meta.get("n_rows") or meta.get("rows_hash") != _rows_digest(rows):
        problems.append("行号的长度或哈希与元数据不符（行号被改过 / 截断过）")
    if pred.shape != (rows.size,) or meta.get("n_pred") != int(pred.size):
        problems.append(f"预测长度 {pred.size} 与行号数 {rows.size} / 元数据登记的 {meta.get('n_pred')} 不符")
    if pred.dtype != np.float64 or not bool(np.isfinite(pred).all()):
        problems.append("预测不全是有限的 float64")
    if meta.get("pred_hash") != _float_digest(pred):
        problems.append("主预测被改过、换过或顺序被打乱（哈希与元数据不符）")
    has_alt = alt is not None
    if has_alt != bool(meta.get("has_alt")):
        problems.append("并行选轮对照预测的有无与元数据不符")
    if has_alt and (np.asarray(alt).shape != (rows.size,) or np.asarray(alt).dtype != np.float64 or not bool(np.isfinite(np.asarray(alt)).all())):
        problems.append("并行选轮对照预测不是与行号等长的有限 float64")
    if has_alt and meta.get("alt_hash") != _float_digest(alt):
        problems.append("并行选轮对照预测被改过、换过或顺序被打乱（哈希与元数据不符）")
    if alt_required and not (has_alt and meta.get("alt_selection")):
        problems.append("本次运行并行选轮，标记里没有并行选轮产出的对照预测")
    if row is not None and meta.get("row_hash") != _text_digest(str(row)):
        problems.append("逐折训练登记被改过（哈希与元数据不符）")
    if rows.size:
        if expected is not None and not np.array_equal(rows, expected):
            problems.append("行号与当前样本表这一折的测试段不一致（样本 / 切分变过，或不是这一折）")
        if (meta.get("rows_first"), meta.get("rows_last")) != (int(rows[0]), int(rows[-1])):
            problems.append("测试段首末行号与元数据不符")
        if window is not None and (meta.get("test_start"), meta.get("test_end")) != (window[0].isoformat(), window[1].isoformat()):
            problems.append("测试段首末决策时点与当前折不符")
    return problems


def required_cache_arrays(params: AiParams) -> tuple[str, ...]:
    """修订 01 Part B P1-1：按 ``(model.kind, 并行选轮)`` 显式声明的按折完成标记必需数组——``mlp_asym_ls`` 必含 ``squeeze``（主检查点的测试段
    挤空概率），并行选轮（``select_by_trade`` / ``cs_loss``）时另含 ``squeeze_alt``；其余模型没有必需数组。读回时缺任一数组、或数组不是与
    测试段行号等长的有限概率（落在 ``[0, 1]``），一律判 cache miss 拒绝复用（移到 ``stale/``、重新训练）。"""
    return REQUIRED_CACHE_ARRAYS.get((params.model_kind, bool(params.parallel_selection)), ())


def _required_array_problem(data: Mapping[str, Any], name: str, rows: Any) -> str | None:
    """必需数组 ``name`` 的校验（修订 01 Part B P1-1）：缺失 / 不是与测试段行号等长的一维 float64 / 含非有限值 / 概率落在 ``[0, 1]`` 之外
    → 返回问题描述；合格返回 ``None``。写入前与读回时同一套。"""
    values = data.get(name)
    if values is None:
        return f"缺必需数组 {name}（这一类模型的完成标记必须带它）"
    array = np.asarray(values)
    if array.ndim != 1 or array.shape[0] != np.asarray(rows).size:
        return f"必需数组 {name} 不是与测试段行号等长的一维数组（形状 {array.shape}）"
    if array.dtype != np.float64:
        return f"必需数组 {name} 不是 float64（{array.dtype.str}）"
    if not bool(np.isfinite(array).all()):
        return f"必需数组 {name} 含非有限值"
    if name in PROBABILITY_ARRAYS and (float(array.min()) < 0.0 or float(array.max()) > 1.0):
        return f"必需数组 {name} 落在 [0, 1] 之外（最小 {float(array.min())}、最大 {float(array.max())}）"
    return None


@dataclass(frozen=True)
class FoldCache:
    """按 ``(种子, 折)`` 落盘的完成标记（阶段十五-B 任务书 0.3：支持断点续跑）。

    ``outputs/<run_id>/fold_cache/seed<种子>_fold<折>.npz`` 里是测试段样本外预测、逐折训练登记、本次运行的输入指纹，以及文件内
    元数据（格式 3）：种子、折号、测试段首末决策时点与首末行号、行号哈希与长度、预测长度、是否带并行选轮对照预测，以及
    **主预测 / 对照预测 / 逐折训练登记三样内容的哈希**（阶段二十二-FIX 返工 11）。写入前与读回时走同一套校验
    （:func:`fold_marker_problems`）并与当前样本表这一折的测试段行号对照，任何一项不符即报错拒绝——写入前不合法的标记不落盘，
    读回时放错位置、被改过（含预测被换成同样长度的别的有限数组、顺序被打乱）、损坏或半截一律拒绝续用，不静默重训。
    ``load`` 与 ``load_alt`` 读的是同一份强校验后的内容。两类标记不报错但也不再续用，移到单独的子目录保留并登记原因：输入指纹
    不同的（另一个实验 / 参数改过 → ``stale/``）、旧版来源不明没有元数据的与旧格式 2 没有内容哈希的（→ ``legacy_unknown/``）。
    文件先写临时名再原子改名，最终名字下只会出现完整的标记。
    """

    folder: Path
    fingerprint: str
    expected: tuple[np.ndarray, ...] = ()  # 各折测试段的样本表行号；直接构造而没有给出时只做文件内自洽校验
    windows: tuple[tuple[datetime, datetime], ...] = ()  # 各折测试段的首末决策时点
    alt_required: bool = False  # 本次运行并行选轮：每个标记都必须带对照预测
    required_arrays: tuple[str, ...] = ()  # 修订 01 Part B P1-1：按 (model.kind, 并行选轮) 声明的必需数组（见 required_cache_arrays）；缺任一或校验失败 = cache miss
    retired: list[str] = field(default_factory=list)  # 本次运行被移走的标记（原因逐条），调用方打印并登记

    @classmethod
    def open(cls, out_dir: Path | None, world: World, params: AiParams, *flags: Any, fingerprint: str | None = None) -> FoldCache | None:
        """``fingerprint`` 给出时直接沿用（修订 01 Part B P0-1：一次运行只算一次输入指纹、透传给全部种子 / 折，不中途重读源码产生混合指纹）；
        没给时才在这里现算。"""
        if out_dir is None or not getattr(params, "fold_cache", False) or params.run_id.startswith("smoke_"):
            return None
        return cls(
            folder=out_dir / FOLD_CACHE_DIR, fingerprint=world_fingerprint(world, params, flags) if fingerprint is None else str(fingerprint),
            expected=tuple(split_indices(world.table, world.codes, int(fold.index))[2] for fold in world.folds),
            windows=tuple((fold.test_start, fold.test_end) for fold in world.folds),
            alt_required=bool(params.parallel_selection), required_arrays=required_cache_arrays(params),
        )

    def path(self, seed: int, fold: int) -> Path:
        return self.folder / f"seed{seed}_fold{fold:02d}.npz"

    def _read(self, seed: int, fold: int) -> dict[str, Any] | None:
        path = self.path(seed, fold)
        if not path.exists():
            return None
        try:
            with path.open("rb") as handle, np.load(handle, allow_pickle=False) as data:
                return {name: np.array(data[name]) for name in data.files}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:  # 最终名字下出现半截 / 损坏的标记
            raise ValueError(f"按折完成标记 {path.as_posix()} 是损坏或半截的文件，拒绝续用：{error}；请把它移出后重跑") from error

    def _retire(self, seed: int, fold: int, meta: dict[str, Any], sub: str, reason: str) -> None:
        """把不再续用的标记移到单独的子目录（保留、不删除）：这一折按没有标记处理，重新训练后另写新的标记。"""
        source = self.path(seed, fold)
        target = self.folder / sub / (source.name if sub == LEGACY_CACHE_DIR else f"{source.stem}.{str(meta.get('fingerprint'))[:8]}.npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)
        self.retired.append(f"{source.name} → {sub}/{target.name}：{reason}")

    def _validated(self, seed: int, fold: int) -> dict[str, Any] | None:
        """读回 ``(种子, 折)`` 的完成标记并强校验——``load`` 与 ``load_alt`` 共用的唯一读口（返工 11）：没有 / 已移走返回 None；
        放错位置、被改过、损坏一律报错拒绝。指纹不同的移到 ``stale/``；没有元数据或旧格式（没有内容哈希）的移到 ``legacy_unknown/``。"""
        data = self._read(seed, fold)
        if data is None:
            return None
        if "meta" not in data:
            self._retire(seed, fold, {}, LEGACY_CACHE_DIR, "旧版来源不明的标记（没有文件内元数据，无法核验种子 / 折号 / 行号）")
            return None
        try:
            meta = json.loads(str(data["meta"]))
        except ValueError as error:
            raise ValueError(f"按折完成标记 {self.path(seed, fold).as_posix()} 的元数据读不出，拒绝续用：{error}") from error
        if isinstance(meta, dict) and (meta.get("seed"), meta.get("fold")) != (int(seed), int(fold)):
            raise ValueError(
                f"按折完成标记 {self.path(seed, fold).name} 放错了位置：文件名是 seed {seed} fold {fold}，元数据登记的是 "
                f"seed {meta.get('seed')} fold {meta.get('fold')}，拒绝续用；请把它移出后重跑"
            )
        if not isinstance(meta, dict) or meta.get("fingerprint") != self.fingerprint:
            self._retire(seed, fold, meta if isinstance(meta, dict) else {}, STALE_CACHE_DIR, f"输入指纹不同（标记来自另一个实验或参数改过：{str(meta.get('fingerprint') if isinstance(meta, dict) else '?')[:8]} ≠ 本次 {self.fingerprint[:8]}）")
            return None
        if isinstance(meta, dict) and meta.get("format") in RETIRED_FORMATS:
            self._retire(seed, fold, meta, LEGACY_CACHE_DIR, f"旧格式 {meta.get('format')} 的标记（没有主预测 / 对照预测 / 逐折训练登记的哈希，无法核验内容没被换过）")
            return None
        problems = fold_marker_problems(
            meta, data.get("rows"), data.get("pred"), data.get("pred_alt"), seed=seed, fold=fold, fingerprint=self.fingerprint,
            expected=self.expected[fold] if len(self.expected) > fold else None,
            window=self.windows[fold] if len(self.windows) > fold else None, alt_required=self.alt_required,
            row=data.get("row"), stored_fingerprint=data.get("fingerprint"),
        )
        if problems:
            raise ValueError(f"按折完成标记 {self.path(seed, fold).as_posix()} 未通过完整性校验，拒绝续用：" + "；".join(problems) + "；请把它移出后重跑")
        for name in self.required_arrays:  # 修订 01 Part B P1-1：必需数组缺失或不是等长的有限 [0, 1] 概率 → 判 cache miss（移到 stale/、重新训练），绝不带着残缺标记复用
            problem = _required_array_problem(data, name, data["rows"])
            if problem:
                self._retire(seed, fold, meta, STALE_CACHE_DIR, problem)
                return None
        return data

    def load(self, seed: int, fold: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        """读回 ``(种子, 折)`` 的完成标记：没有 / 已移走返回 None；放错位置、被改过、损坏一律报错拒绝。"""
        data = self._validated(seed, fold)
        if data is None:
            return None
        return np.array(data["rows"]), np.array(data["pred"]), json.loads(str(data["row"]))

    def marker_keys(self, seed: int, fold: int) -> tuple[str, ...] | None:
        """阶段三十二 Track 2：完成标记里有哪些数组键（经同一套强校验；没有标记返回 None）——调用方据此决定能不能从标记里读回挤空概率。"""
        data = self._validated(seed, fold)
        return None if data is None else tuple(sorted(data))

    def store(
        self, seed: int, fold: int, rows: np.ndarray, pred: np.ndarray, row: dict[str, Any], *, pred_alt: np.ndarray | None = None,
        squeeze: np.ndarray | None = None, squeeze_alt: np.ndarray | None = None,
    ) -> None:
        """写出一个完成标记。写入前先过与读回时同一套校验（返工 11）：主预测 / 对照预测不全、行号不是当前样本表这一折的测试段，
        一律拒绝落盘——最终名字下不会出现不合法的标记。"""
        self.folder.mkdir(parents=True, exist_ok=True)
        final = self.path(seed, fold)
        tmp = final.with_name(final.name + ".writing")
        rows = np.asarray(rows, dtype=np.int64)
        window = self.windows[fold] if len(self.windows) > fold else (None, None)
        text = json.dumps(rp.jsonable(row), ensure_ascii=False)
        meta: dict[str, Any] = {  # 文件内元数据（阶段二十二-FIX P0-3 → 返工 11）：读回时逐项强校验
            "format": FOLD_CACHE_FORMAT, "seed": int(seed), "fold": int(fold), "fingerprint": self.fingerprint,
            "test_start": None if window[0] is None else window[0].isoformat(), "test_end": None if window[1] is None else window[1].isoformat(),
            "rows_first": None if rows.size == 0 else int(rows[0]), "rows_last": None if rows.size == 0 else int(rows[-1]),
            "n_rows": int(rows.size), "rows_hash": _rows_digest(rows), "n_pred": int(np.asarray(pred).size),
            "has_alt": pred_alt is not None, "alt_selection": bool(self.alt_required),
            "pred_hash": _float_digest(pred),  # 返工 11：三样内容的哈希——主预测、对照预测、逐折训练登记
            "alt_hash": None if pred_alt is None else _float_digest(pred_alt), "row_hash": _text_digest(text),
            **({"squeeze_hash": _float_digest(squeeze)} if squeeze is not None else {}),  # 阶段三十二 Track 2：挤空概率的内容哈希（只有 mlp_asym_ls 的标记有）
            **({"squeeze_alt_hash": _float_digest(squeeze_alt)} if squeeze_alt is not None else {}),
        }
        if squeeze is not None:
            if np.asarray(squeeze).shape != (rows.size,) or not np.all(np.isfinite(np.asarray(squeeze, dtype=np.float64))):
                raise ValueError("按折完成标记的挤空概率必须是与测试段同行数的一维有限数组，拒绝落盘")
            if squeeze_alt is not None and np.asarray(squeeze_alt).shape != (rows.size,):
                raise ValueError("按折完成标记的并行检查点挤空概率必须与测试段同行数")
        for name in self.required_arrays:  # 修订 01 Part B P1-1：这一类模型必需的数组没有产出、或不是等长的有限 [0, 1] 概率，拒绝落盘（否则下次启动必然 cache miss）
            problem = _required_array_problem(
                {"rows": rows, "squeeze": None if squeeze is None else np.asarray(squeeze, dtype=np.float64), "squeeze_alt": None if squeeze_alt is None else np.asarray(squeeze_alt, dtype=np.float64)},
                name, rows,
            )
            if problem:
                raise ValueError(f"按折完成标记 {final.as_posix()} 写入前校验不通过，拒绝落盘：{problem}")
        pred = np.asarray(pred, dtype=np.float64)
        payload: dict[str, Any] = {
            "rows": rows, "pred": pred, "row": np.array(text), "fingerprint": np.array(self.fingerprint),
            "meta": np.array(json.dumps(meta, ensure_ascii=False)),
        }
        if pred_alt is not None:  # 阶段十九 P1-B：并行选轮对照的逐折测试预测（与主选轮预测同存一份，指纹一致才读）
            payload["pred_alt"] = np.asarray(pred_alt, dtype=np.float64)
        if squeeze is not None:  # 阶段三十二 Track 2：测试段挤空概率（主 / 并行检查点）与主预测同存一份
            payload["squeeze"] = np.asarray(squeeze, dtype=np.float64)
            if squeeze_alt is not None:
                payload["squeeze_alt"] = np.asarray(squeeze_alt, dtype=np.float64)
        problems = fold_marker_problems(  # 写入前校验（alt_required 由调用方按本次运行另行把关）
            meta, payload["rows"], payload["pred"], payload.get("pred_alt"), seed=seed, fold=fold, fingerprint=self.fingerprint,
            expected=self.expected[fold] if len(self.expected) > fold else None, window=window if window != (None, None) else None,
            row=payload["row"], stored_fingerprint=payload["fingerprint"],
        )
        if problems:
            raise ValueError(f"按折完成标记 {final.as_posix()} 写入前校验不通过，拒绝落盘：" + "；".join(problems))
        np.savez(tmp, **payload)
        os.replace(tmp.with_name(tmp.name + ".npz"), final)

    def load_squeeze(self, seed: int, fold: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """阶段三十二 Track 2：读回同一完成标记里的挤空概率（主 / 并行检查点）。与 :meth:`load` 走同一套强校验，另核对内容哈希；
        被改过、损坏一律拒绝；这个标记没有挤空概率返回 ``(None, None)``。"""
        data = self._validated(seed, fold)
        if data is None or "squeeze" not in data:
            return None, None
        meta = json.loads(str(data["meta"]))
        if meta.get("squeeze_hash") != _float_digest(data["squeeze"]):
            raise ValueError(f"按折完成标记 {self.path(seed, fold).as_posix()} 的挤空概率内容哈希不符，拒绝续用")
        alt = None
        if "squeeze_alt" in data:
            if meta.get("squeeze_alt_hash") != _float_digest(data["squeeze_alt"]):
                raise ValueError(f"按折完成标记 {self.path(seed, fold).as_posix()} 的并行检查点挤空概率内容哈希不符，拒绝续用")
            alt = np.array(data["squeeze_alt"], dtype=np.float64)
        return np.array(data["squeeze"], dtype=np.float64), alt

    def load_alt(self, seed: int, fold: int) -> np.ndarray | None:
        """阶段十九 P1-B：读回并存进同一完成标记的并行选轮对照预测。与 :meth:`load` 走同一套强校验（返工 11：主预测、行号、
        对照预测、训练登记任何一样被改过都拒绝，不再只看长度与有限性）；没有 / 已移走 / 这个标记没有对照预测返回 None。"""
        data = self._validated(seed, fold)
        if data is None or "pred_alt" not in data:
            return None
        return np.array(data["pred_alt"], dtype=np.float64)



def seed_predictions(
    world: World, params: AiParams, seed: int, *, con: Console, out_dir: Path | None = None, reused: dict[str, Any] | None = None,
    telemetry: bool = False, importance: bool = False, aux_labels: dict[str, np.ndarray] | None = None, fingerprint: str | None = None,
) -> dict[str, Any]:
    """一个种子的 12 折滚动训练 → 拼接样本外预测：``{rows, pred, fold_ids, training, source}``。

    ``fingerprint``（修订 01 Part B P0-1）：一次运行只算一次的输入指纹，由 :func:`run_indep_ai` 透传给全部种子 / 折；没给时
    :meth:`FoldCache.open` 才现算。

    ``reused`` 给出时（:func:`load_reused_predictions` 已校验的 ``{rows, pred, fold_ids, training, source}``）跳过训练，
    直接用源运行的样本外预测；``telemetry`` 为真（阶段十一只读诊断）时 TCN 的逐折训练诊断另带最佳训练轮上的 ``train_loss``；
    ``importance`` 为真（阶段十三-A 只读诊断）时树模型的逐折训练诊断另带各特征的 gain 占比。
    """
    if reused is not None:
        rows, pred, fold_ids, training = reused["rows"], reused["pred"], reused["fold_ids"], reused["training"]
        con.print(f"      seed {seed}: 复用 {reused['source']} 的样本外预测（{rows.size:,} 行；六段配置逐键一致，未重新训练）")
        return {"rows": rows, "pred": pred, "fold_ids": fold_ids, "training": training, "source": reused["source"]}
    rows_all, pred_all, fold_ids, training, alt_all = [], [], [], [], []
    squeeze_all, squeeze_alt_all = [], []  # 阶段三十二 Track 2：测试段挤空概率（主 / 并行检查点；其余模型恒为 None）
    hits = trained = 0  # 阶段二十二-FIX P0-3：按折完成标记的命中 / 重新训练计数（随种子结果登记）
    retired: list[str] = []
    cache = FoldCache.open(out_dir, world, params, telemetry, importance, fingerprint=fingerprint)  # run.fold_cache 开启时才有；否则 None（原代码路径）
    for k in range(len(world.folds)):
        hit = None if cache is None else cache.load(seed, k)
        if cache is not None and cache.retired:  # 不再续用的标记已移走：原因逐条打印，不静默
            for note in cache.retired:
                con.print(f"      seed {seed} 折 {k:>2}: 按折完成标记不再续用——{note}")
            retired.extend(cache.retired)
            cache.retired.clear()
        alt_pred = None
        squeeze = squeeze_alt = None  # 阶段三十二 Track 2：测试段挤空概率（主 / 并行检查点；其余模型恒为 None）
        if hit is not None:
            rows, pred, row, model = *hit, None
            hits += 1
            if cache is not None and params.parallel_selection:
                alt_pred = cache.load_alt(seed, k)
            if cache is not None and "squeeze" in (cache.marker_keys(seed, k) or ()):
                squeeze, squeeze_alt = cache.load_squeeze(seed, k)
        else:
            rows, pred, row, model = fit_fold(
                world, params, k, seed, telemetry=telemetry, importance=importance, aux_labels=aux_labels
            )
            trained += 1
            alt_pred = row.pop("_cs_loss_alt_pred", None)  # 并行选轮对照的测试预测（不进 row 登记）
            squeeze, squeeze_alt = row.pop("_squeeze_prob", None), row.pop("_squeeze_prob_alt", None)  # 阶段三十二 Track 2：挤空概率（不进 row 登记）
            if cache is not None:
                cache.store(seed, k, rows, pred, row, pred_alt=alt_pred, squeeze=squeeze, squeeze_alt=squeeze_alt)
        if params.parallel_selection and alt_pred is None:
            raise RuntimeError(f"并行选轮开启但折 {k} 没有对照预测（旧折缓存或训练函数未返回）")
        rows_all.append(rows)
        pred_all.append(pred)
        alt_all.append(alt_pred)
        squeeze_all.append(squeeze)
        squeeze_alt_all.append(squeeze_alt)
        fold_ids.append(np.full(rows.size, k, dtype=np.int32))
        training.append(row)
        if model is not None and out_dir is not None and params.model_kind == TCN:  # 只有 TCN 有权重可存；树模型的返回值只供 gain 占比
            save_tcn(model, out_dir / f"weights_seed{seed}_fold{k:02d}.pt")
        if hit is not None:
            con.print(f"      seed {seed} 折 {k:>2}: 命中按折完成标记（输入指纹 {cache.fingerprint[:8]} 一致），跳过训练")
        con.print(
            f"      seed {seed} 折 {k:>2}: 拟合 {row['n_fit']:>7,} / 验证 {row['n_val']:>6,} / 测试 {row['n_test']:>6,}，"
            f"最佳 {EPOCH_LABELS[params.model_kind]} {row['best_epoch'] if row['best_epoch'] is not None else '-'}，{row['seconds']:.1f} 秒"
        )
    rows, pred, fold_ids = np.concatenate(rows_all), np.concatenate(pred_all), np.concatenate(fold_ids)
    pred_alt = None if not alt_all or all(item is None for item in alt_all) else np.concatenate(alt_all)
    out = {"rows": rows, "pred": pred, "fold_ids": fold_ids, "training": training, "source": None}
    if pred_alt is not None:  # 并行选轮开启（阶段十九 P1-B 的 cs_loss / 阶段二十二 P1 的 select_by_trade）时才带对照预测
        out["pred_alt"] = pred_alt
    if squeeze_all and all(item is not None for item in squeeze_all):  # 阶段三十二 Track 2（mlp_asym_ls）：与 pred 同行序的挤空概率
        out["squeeze_prob"] = np.concatenate(squeeze_all)
        out["squeeze_prob_alt"] = None if any(item is None for item in squeeze_alt_all) else np.concatenate(squeeze_alt_all)
    elif any(name in required_cache_arrays(params) for name in PROBABILITY_ARRAYS):  # 修订 01 Part B P1-1：这一类模型必须有挤空概率，缺了就是残缺（不静默省略）
        missing = [k for k, item in enumerate(squeeze_all) if item is None]
        raise RuntimeError(f"seed {seed}：{params.model_kind} 的挤空概率在折 {missing} 缺失（命中了残缺的按折完成标记或训练函数未返回），拒绝拼装")
    if cache is not None:  # 阶段二十二-FIX P0-3：完成标记的使用情况随种子结果登记（没有完成标记的运行不带这个键）
        out["fold_cache"] = {"format": FOLD_CACHE_FORMAT, "fingerprint": cache.fingerprint, "hits": hits, "trained": trained, "retired": retired}
    return out


def _demean_by_hour(hour_idx: np.ndarray, values: np.ndarray, *, min_members: int = 2) -> np.ndarray:
    """按小时下标分组做横截面去均值；某个时点有效成员不足 ``min_members`` 个时该时点全部记 NaN。"""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if hour_idx.size == 0:
        return out
    _, inverse = np.unique(hour_idx, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    finite = np.isfinite(values)
    counts = np.bincount(inverse, weights=finite.astype(np.float64), minlength=n_groups)
    sums = np.bincount(inverse, weights=np.where(finite, values, 0.0), minlength=n_groups)
    ok_group = counts >= min_members
    means = np.where(ok_group, sums / np.maximum(counts, 1.0), np.nan)
    ok_row = ok_group[inverse] & finite
    out[ok_row] = values[ok_row] - means[inverse[ok_row]]
    return out


def calibration_cutoff(params: AiParams) -> tuple[bool, int]:
    """决策线 D1 校准的因果截止口径（阶段二十二-FIX 返工 06）：``model.params.boundary_version: strict_v2`` 打开时严格
    ``t + H < T_test(k)``，H 是 :func:`src.indep_ai.train_schedule.label_reach`（主标签的实际跨度）；否则是历史口径
    ``t + hold_hours <= T_test(k)``（逐位不变）。返回 ``(是否严格, H)``。"""
    schedule = getattr(params, "train_schedule", None)  # 旧测试的轻量参数对象没有这个属性 → 关闭
    strict = schedule is not None and schedule.boundary_version == ts.BOUNDARY_STRICT_V2
    return strict, ts.label_reach(schedule, params.window.hold_hours)


def calibrate_fold_betas(
    table: SampleTable, folds: Sequence[Any], member: dict[str, Any], calibration: bt.Calibration, *, hold_hours: int = 24,
    hours: Sequence[int] = bt.PHASE_HOURS, horizon_hours: int = 24, strict: bool = False,
) -> tuple[dict[tuple[int, int], float], dict[str, Any]]:
    """阶段十四-G2 · 决策线 D1 的折前因果校准斜率（docs/PHASE14_G2_SPEC.md 3.1）。

    对第 k 折，只用**更早测试折**（``fold_ids < k``）的样本外预测与真实 24H 含资金费标签，且只取与当前决策同一 UTC 小时
    （主回测 00:00；6 相位回放各自的小时）的有效截面；因果截止 ``t + hold_hours <= T_test(k)``（绝不读取落在第 k 折内的价格或资金费）。

    ``strict``（阶段二十二-FIX 返工 06，``strict_v2`` 打开时由 :func:`calibration_cutoff` 给出）：截止改为严格 ``t + horizon_hours < T_test(k)``。
    历史口径的 ``<=`` 恰好放进了 ``t + H == T_test(k)`` 的那个决策时点——它的标签用到第 k 折首小时那根 K 线的开盘价，是否有效又取决于那整
    小时的成交额；主标签换成 H 小时时同理要按实际跨度截止。严格截止下每个 (折, 小时) 另记 ``fitted`` 与 ``fallback``（冷启动不足即
    ``"cold_start"``、``beta = 1.0``），``info["cutoff"]`` 记 ``d1_calibration`` 登记与被截止挡在外面的样本数。关闭时登记字典逐键不变。

    逐决策时点等权：``s`` 是该时点内横截面去均值的预测，``y_res`` 是同截面去均值的真实 24H 含资金费收益::

        beta_k = clip( mean_t mean_i(s * y_res) / (mean_t mean_i(s^2) + 1e-12), beta_min, beta_max )

    冷启动：更早且满足截止的有效决策日（截面所在自然日数）``>= min_days``（60）且有效样本数 ``>= min_samples``（600）才拟合，
    否则 ``beta_k = 1.0``（等价 D0）。折内固定不更新。返回 ``({(折号, UTC 小时): beta}, 登记字典)``。
    """
    rows = np.asarray(member["rows"])
    pred = np.asarray(member["pred"], dtype=np.float64)
    fold_ids = np.asarray(member["fold_ids"], dtype=np.int64)
    hour_idx = table.hour_idx[rows]
    y = table.y[rows]
    s_all = _demean_by_hour(hour_idx, pred)
    y_all = _demean_by_hour(hour_idx, y)
    valid = np.isfinite(s_all) & np.isfinite(y_all)
    # 逐决策时点（小时下标）聚合一次：该时点有效行数、s*y 与 s^2 的时点内均值
    unique_hours, inverse = np.unique(hour_idx, return_inverse=True)
    n_ts = int(unique_hours.size)
    n_valid = np.bincount(inverse, weights=valid.astype(np.float64), minlength=n_ts).astype(np.int64)
    sy = np.bincount(inverse, weights=np.where(valid, s_all * y_all, 0.0), minlength=n_ts)
    ss = np.bincount(inverse, weights=np.where(valid, s_all * s_all, 0.0), minlength=n_ts)
    good = n_valid >= 2  # 与去均值同口径：少于 2 个成员的截面不参与
    num_ts = np.where(good, sy / np.maximum(n_valid, 1), 0.0)
    den_ts = np.where(good, ss / np.maximum(n_valid, 1), 0.0)
    ts_fold = np.full(n_ts, -1, dtype=np.int64)
    ts_fold[inverse] = fold_ids
    hour_of_day = ((table.start.hour + unique_hours) % 24).astype(np.int64)
    reach = int(horizon_hours)
    betas: dict[tuple[int, int], float] = {}
    by_hour: dict[str, Any] = {}
    excluded_rows = 0
    for h in hours:
        per_fold: list[dict[str, Any]] = []
        cov: list[int] = []
        for k, fold in enumerate(folds):
            cutoff = int((fold.test_start - table.start).total_seconds() // 3600)
            earlier = good & (hour_of_day == int(h)) & (ts_fold < k)
            if strict:  # 已知信息截止：t + H < T_test(k)，标签与它的有效性所依赖的最后一根 K 线严格早于第 k 折的首根 K 线
                sel = earlier & (unique_hours + reach < cutoff)
                outside = earlier & (unique_hours + reach >= cutoff)
            else:
                sel = earlier & (unique_hours + int(hold_hours) <= cutoff)
                outside = np.zeros_like(sel)
            # 同一自然日只会有一个 h 点的决策时点；days 直接取自然日数为防万一按唯一 (day) 数
            days = int(np.unique(unique_hours[sel] // 24).size) if sel.any() else 0
            samples = int(n_valid[sel].sum())
            fitted = days >= calibration.min_days and samples >= calibration.min_samples
            if fitted:
                numer = float(num_ts[sel].mean())
                denom = float(den_ts[sel].mean())
                beta = float(np.clip(numer / (denom + bt.CALIBRATION_EPS), calibration.beta_min, calibration.beta_max))
                cov.append(int(k))
            else:
                beta = 1.0
            betas[(int(k), int(h))] = beta
            entry: dict[str, Any] = {"fold": int(k), "beta": beta, "n_days": days, "n_samples": samples}
            if strict:  # 冷启动不足时显式回退；被截止挡在外面的截面（历史口径会收的）另记数量
                entry.update(fitted=fitted, fallback="" if fitted else "cold_start", n_cutoff_rows=int(n_valid[outside].sum()))
                excluded_rows += entry["n_cutoff_rows"]
            per_fold.append(entry)
        by_hour[str(int(h))] = {"folds": per_fold, "coverage_folds": cov}
    info = {
        "enabled": True, "params": dataclasses.asdict(calibration), "hours": [int(h) for h in hours],
        "hold_hours": int(hold_hours), "by_hour": by_hour,
        "coverage": {key: len(block["coverage_folds"]) for key, block in by_hour.items()},
        "n_folds": len(folds),
    }
    if strict:
        info["cutoff"] = {
            "code": "d1_calibration", "boundary_version": ts.BOUNDARY_STRICT_V2, "rule": f"t + {reach}h < T_test(k)", "horizon_hours": reach,
            "n_cutoff_rows": int(excluded_rows),
        }
    return betas, info


def calibration_for(params: AiParams, table: SampleTable, folds: Sequence[Any], member: dict[str, Any]) -> tuple[dict[tuple[int, int], float] | None, dict[str, Any] | None]:
    """D1 没开返回 ``(None, None)``；开了按 :func:`calibration_cutoff` 的口径校准（``strict_v2`` → 严格截止 + 主标签的实际跨度）。"""
    if params.rules.calibration is None:
        return None, None
    strict, reach = calibration_cutoff(params)
    return calibrate_fold_betas(
        table, folds, member, params.rules.calibration, hold_hours=params.window.hold_hours, hours=bt.PHASE_HOURS,
        horizon_hours=reach if strict else int(params.window.hold_hours), strict=strict,
    )


def evaluate_predictions(
    world: World, params: AiParams, member: dict[str, Any], *, read_only: bool = False,
    flat_windows: Sequence[tuple[datetime, datetime]] = (),
) -> dict[str, Any]:
    """一份样本外预测（单种子，或一个集成组平均后的预测）→ 5 档成本 + 6 相位重放 → 诊断。

    阶段十一的两个只读块只在该开关开启时出现：资金费过滤开启时基准档带逐笔反事实的过滤专项对账（``reconciliation``）；
    ``read_only`` 为真时基准档另带按历史 24h 方向资金费负担分桶的持仓段归因（``funding_buckets``），持仓段明细随 ``episodes`` 返回；
    ``flat_windows`` 给出时另做窗口内强制空仓的完整重放（:func:`flat_window_replay`，只读附录，不影响上面的正式账本）。
    """
    table, base_tag = world.table, params.cost.base_tag
    preds = bt.Predictions(table.hour_idx[member["rows"]], table.symbol_idx[member["rows"]], member["pred"], table.sigma_day[member["rows"]])
    betas, calibration_info = (None, None)
    if params.rules.calibration is not None:  # 阶段十四-G2 的 D1：折前因果线性校准的斜率（按折 × UTC 小时；返工 06：strict_v2 下严格截止）
        betas, calibration_info = calibration_for(params, table, world.folds, member)
    replayed = bt.replay(
        world.dense, world.universe.pools, preds, params.rules, params.cost.levels, base_tag=base_tag, start=world.oos_start,
        end=world.oos_end, btc_ret=world.btc_ret, phases=bt.PHASE_HOURS, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
        calibration_betas=betas, folds=world.folds, regime_scale=world.regime, selloff_returns=world.selloff_returns,
    )
    run: dict[str, Any] = {
        "levels": replayed["levels"], "phases": replayed["phases"],
        "diagnostics": _diagnostics(table, member["rows"], member["pred"], member["fold_ids"]),
        # 集成组没有自己的训练折：folds 为空，各成员种子的逐折训练诊断照录在 members（单模型运行没有这个键）
        "training": {"folds": member["training"], **({"members": member["member_folds"]} if "member_folds" in member else {})},
        "ledger": replayed["ledger"], "fills": replayed["fills"],
        "rows": member["rows"], "pred": member["pred"], "fold_ids": member["fold_ids"],
    }
    if calibration_info is not None:
        run["calibration"] = calibration_info
    if "regime" in replayed:  # 阶段二十三 Track 0：Regime 序列在回放窗口上的只读描述（开关关闭时没有这个键）
        run["regime"] = replayed["regime"]
    if "day_phase_sensitivity" in replayed:  # 阶段十八：主动调仓日历的相位敏感性（基准档，全部相位各一条完整重放；开关关闭时没有这个键）
        run["day_phase_sensitivity"] = replayed["day_phase_sensitivity"]
    if "phase_sensitivity" in replayed:  # 阶段二十五 Track 2：decision_hours < 24 时被跳过的相位表（口径 K25-4；24H 决策的运行没有这个键）
        run["phase_sensitivity"] = replayed["phase_sensitivity"]
    base = run["levels"][base_tag]
    if params.rules.funding_filter_24h_cap is not None:  # 过滤专项对账：每条被拦截的开仓 / 反手新腿的 24 小时反事实（规格书 2.3.4）
        run["funding_filter_events"] = replayed["funding_filter_events"]
        run["funding_filter_counterfactual"] = bt.filter_counterfactual(
            world.dense, run["funding_filter_events"], hold_hours=params.window.hold_hours, fee_one_way=params.cost.fee_one_way
        )
        base["funding_filter"]["reconciliation"] = bt.filter_reconciliation(run["funding_filter_counterfactual"], n_months=params.n_months)
    if params.rules.crash_guard is not None:  # 阶段十三-A：基准档的逐笔崩盘防线事件（对比报告统计崩盘切片的拦截次数；各档计数已在 levels 里）
        run["crash_guard_events"] = replayed["crash_guard_events"]
    if params.rules.phase20:  # 阶段二十：基准档的逐笔弱信号滤网事件（只读对账用；各档计数已在 levels 里）
        run["weak_entry_filter_events"] = replayed["weak_entry_filter_events"]
    if params.rules.selloff:  # 阶段三十二 Track 1B：基准档的逐笔暴跌防线事件（363 日账单用；各档计数已在 levels 里）
        run["selloff_events"] = replayed["selloff_events"]
    if params.rules.discrete:  # 阶段二十二 P0-B / 阶段三十三 Track 1B：基准档的逐笔离散成交事件（只读对账用；各档计数已在 levels 里）
        run["execution_events"] = replayed["execution_events"]
        run["execution_watch"] = replayed["execution_watch"]  # 阶段二十二-FIX P1-1：结算之后仍超限的小时（各档计数已在 levels 里；逐小时明细另存 outputs/）
    if read_only:  # 只读诊断 #1：基准档的全部新开仓与反手新腿按开仓决策时刻的历史方向资金费负担分桶（规格书 2.4）
        run["episodes"] = bt.position_episodes(world.dense, replayed["fills"])
        base["funding_buckets"] = bt.funding_bucket_attribution(world.dense, run["episodes"], decision_hours=params.rules.decision_hours)
    if flat_windows:  # 只读附录（规格书 4.3.4 的「完整重放」）：窗口内强制空仓后在基准档与 0.10% 压力档各完整重放一遍
        run["flat_window_replay"] = flat_window_replay(world, params, member, flat_windows)
    return run


def run_seed(
    world: World, params: AiParams, seed: int, *, con: Console, out_dir: Path | None = None, reused: dict[str, Any] | None = None,
    telemetry: bool = False, read_only: bool = False, flat_windows: Sequence[tuple[datetime, datetime]] = (), importance: bool = False,
    aux_labels: dict[str, np.ndarray] | None = None, fingerprint: str | None = None,
) -> dict[str, Any]:
    """一个种子的 12 折滚动训练 → 拼接样本外预测 → 5 档成本 + 6 相位重放 → 诊断。

    ``reused`` 给出时（:func:`load_reused_predictions` 已校验的 ``{rows, pred, fold_ids, training, source}``）跳过训练，
    直接用源运行的样本外预测做同样的重放与诊断。
    """
    member = seed_predictions(
        world, params, seed, con=con, out_dir=out_dir, reused=reused, telemetry=telemetry, importance=importance, aux_labels=aux_labels,
        fingerprint=fingerprint,
    )
    run = evaluate_predictions(world, params, member, read_only=read_only, flat_windows=flat_windows)
    if member.get("fold_cache") is not None:  # 阶段二十二-FIX P0-3：按折完成标记的命中 / 重新训练 / 隔离情况随这个种子的登记进汇总
        run["fold_cache"] = member["fold_cache"]
    if member.get("pred_alt") is not None:  # 阶段十九 P1-B：并行选轮对照的完整重放（同规则、同档成本）
        run["cs_loss_alt"] = evaluate_predictions(world, params, {**member, "pred": member["pred_alt"]}, read_only=read_only, flat_windows=flat_windows)
    return run


# --------------------------------------------------------------------------------------
# 阶段十一：原始预测等权集成（规格书 2.2）
# --------------------------------------------------------------------------------------
def prediction_keys(table: SampleTable, member: dict[str, Any]) -> list[tuple[int, int, str]]:
    """一份样本外预测逐行的主键 ``(折号, 决策时点的小时下标, 合约)``。"""
    rows = np.asarray(member["rows"])
    return list(
        zip(member["fold_ids"].tolist(), table.hour_idx[rows].tolist(), (table.symbols[j] for j in table.symbol_idx[rows]), strict=True)
    )


def ensemble_predictions(table: SampleTable, members: Sequence[dict[str, Any]], *, seeds: Sequence[int]) -> dict[str, Any]:
    """一个集成组的原始预测等权平均：先校验主键，再平均，返回与单种子 :func:`seed_predictions` 同构的一份预测。

    严格校验：每份预测自己的主键 ``(fold_id, timestamp, symbol)`` 没有重复；各份的主键集合与第一份**完全一致**（无缺失、无多余），
    行的先后次序可以不同（按键对齐）；各份同一行上的 ``sigma_day`` 逐位相同。任何一项不符立即报错，不做任何插补或丢弃。
    平均用 ``math.fsum``（精确求和后只舍入一次），所以结果与成员的输入顺序、行顺序都无关、逐位可复现；平均的是**原始预测**，
    ``cs_demean`` 与交易状态机在之后的重放里才见到它。每组只产生这一份预测、一条账本。
    """
    if len(members) < ENSEMBLE_MIN_MEMBERS or len(members) != len(seeds):
        raise ValueError(f"一个集成组至少要有 {ENSEMBLE_MIN_MEMBERS} 个成员，得到 {len(members)} 个（种子 {list(seeds)}）")
    keys = [prediction_keys(table, member) for member in members]
    reference = sorted(keys[0])
    if len(set(reference)) != len(reference):
        raise ValueError(
            f"集成拒绝：种子 {seeds[0]} 的预测主键 (折号, 决策时点, 合约) 有重复"
            f"（{len(reference):,} 行里只有 {len(set(reference)):,} 个不同的键）"
        )
    for seed, values in zip(seeds[1:], keys[1:], strict=True):
        if len(set(values)) != len(values):
            raise ValueError(f"集成拒绝：种子 {seed} 的预测主键 (折号, 决策时点, 合约) 有重复")
        if sorted(values) != reference:
            missing, extra = len(set(reference) - set(values)), len(set(values) - set(reference))
            raise ValueError(f"集成拒绝：种子 {seed} 的预测主键与种子 {seeds[0]} 不一致（缺 {missing:,} 条、多 {extra:,} 条）")
    orders = [sorted(range(len(values)), key=values.__getitem__) for values in keys]  # 各份预测按主键对齐所需的行置换
    sigmas = [table.sigma_day[np.asarray(member["rows"])[order]] for member, order in zip(members, orders, strict=True)]
    if any(not np.array_equal(sigma, sigmas[0]) for sigma in sigmas[1:]):
        raise ValueError("集成拒绝：各成员同一行上的 sigma_day 不一致（它们本该来自同一张样本表）")
    columns = [np.asarray(member["pred"], dtype=np.float64)[order] for member, order in zip(members, orders, strict=True)]
    averaged = np.array([math.fsum(column[k] for column in columns) / len(columns) for k in range(len(reference))], dtype=np.float64)
    first = np.asarray(members[0]["rows"])[orders[0]]
    out = {
        "rows": first, "pred": averaged, "fold_ids": np.asarray(members[0]["fold_ids"])[orders[0]],
        "training": [],
        "member_folds": {str(seed): list(member["training"]) for seed, member in zip(seeds, members, strict=True)},
        "source": None,
    }
    for extra in ("squeeze_prob", "squeeze_prob_alt"):  # 阶段三十二 Track 2：成员都带挤空概率时按同一行置换等权平均（其余模型没有这个键）
        present = [member.get(extra) is not None for member in members]
        if not any(present):
            continue
        if not all(present):  # 修订 01 Part B P1-1：集成阶段缺任一成员概率直接报错，不静默省略
            missing = [seed for seed, has in zip(seeds, present, strict=True) if not has]
            raise RuntimeError(f"集成拒绝：成员 {missing} 缺 {extra}（这一组其余成员都有），不静默省略地拼装")
        parts = [np.asarray(member[extra], dtype=np.float64)[order] for member, order in zip(members, orders, strict=True)]
        out[extra] = np.array([math.fsum(part[k] for part in parts) / len(parts) for k in range(len(reference))], dtype=np.float64)
    return out


def assert_member_fingerprints(
    members: Mapping[Any, Mapping[str, Any]], seeds: Sequence[Any], *, what: str, expected: str | None = None,
) -> str | None:
    """修订 01 Part B P0-1 → 二次返工 V2-P0-1：集成组装前强断言**全部**参与集成的成员种子的 ``fold_cache.fingerprint`` 严格完全一致。

    * 有的成员没有完成标记登记（复用预测 / 没开折缓存）而有的有 → :class:`RuntimeError`（混合来源）；
    * 任一个登记的指纹不是非空字符串（缺键 / ``None`` / 空串 / 全空白 / 非字符串）→ :class:`RuntimeError`（旧写法 ``str(...)`` 把 ``None`` 转成
      ``"None"``，九个成员同缺也被放行）；
    * ``expected`` 给出时（开折缓存的新训练：:func:`run_indep_ai` 启动时锁定的一次性输入指纹）每个登记都必须等于它，全部成员都没有登记同样拒绝；
    * 全部没有登记且没有 ``expected``（关缓存 / ``--reuse-preds``）返回 ``None``，否则返回那个共同指纹。"""
    marks = {seed: (members[seed] or {}).get("fold_cache") for seed in seeds}
    present = {seed: bool(item) for seed, item in marks.items()}
    if not any(present.values()):
        if expected is not None:
            raise RuntimeError(f"{what}：本次运行锁定了输入指纹 {expected[:8]}，但成员 {sorted(seeds)} 都没有按折完成标记登记（fold_cache.fingerprint）——新训练必须有登记，拒绝集成")
        return None
    if not all(present.values()):
        raise RuntimeError(f"{what}：成员 {sorted(seed for seed, has in present.items() if not has)} 没有按折完成标记登记，而其余成员有——混合来源，拒绝集成")
    prints: dict[Any, str] = {}
    for seed in seeds:
        value = (marks[seed] or {}).get("fingerprint")
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"{what}：成员 {seed} 的 fold_cache.fingerprint 不是非空字符串（{value!r}）——缺失 / None / 空串 / 非字符串一律拒绝，不再被 str() 转成 'None' 放行")
        prints[seed] = value
    if len(set(prints.values())) != 1:
        raise RuntimeError(f"{what}：成员的 fold_cache.fingerprint 不一致（{prints}）——一次运行里出现了混合输入指纹，拒绝集成")
    common = next(iter(prints.values()))
    if expected is not None and common != expected:
        raise RuntimeError(f"{what}：成员登记的输入指纹 {common[:8]} 与启动时锁定的 {expected[:8]} 不同（运行中途改了源码或参数，或成员来自另一个实验），拒绝集成")
    return common


def assert_all_seed_fingerprints(
    members_by_seed: Mapping[Any, Mapping[str, Any]], seeds: Sequence[Any], *, kind: str, fingerprints: Mapping[str, str],
) -> str | None:
    """二次返工 V2-P0-1：集成组装前对**每个模型的全部预期种子**（不只逐个 3 种子小组）做一次全局一致断言，并校验等于启动时锁定的
    ``fingerprints[kind]``——三个小组各自内部一致、组与组之间却是 ``AAA / BBB / CCC`` 的混合指纹同样被拦下。"""
    expected = fingerprints.get(kind)
    return assert_member_fingerprints(members_by_seed, seeds, what=f"{kind} 的全部 {len(seeds)} 个种子", expected=expected)


# --------------------------------------------------------------------------------------
# 阶段十三-A：LightGBM / CatBoost 异构双树集成（规格书 3 实验 3）
# --------------------------------------------------------------------------------------
def blend_predictions(
    table: SampleTable, lgbm: dict[str, Any], catboost: dict[str, Any], *, weight: float = BLEND_WEIGHT
) -> dict[str, Any]:
    """双树集成：LightGBM 与 CatBoost 两份集成预测各自在决策时点内横截面去均值后按 ``weight`` 等权合成（``50% + 50%``）。

    两份预测必须来自同一批行（同一个样本表、同样的测试段）：行下标逐位相同，否则报错。去均值只在同一决策时点的行里做
    （:func:`src.indep_ai.dataset.residual_labels`，有效成员不足 2 个的时点记 NaN；训练 / 交易币池解耦时测试段只有交易池的行，
    所以就是「在交易池内去均值」），之后 ``signal_mode: cs_demean`` 再去一次均值只差浮点噪声。返回与单种子 :func:`seed_predictions`
    同构的一份预测；训练诊断照录两个子模型各自的成员折。
    """
    if not np.array_equal(np.asarray(lgbm["rows"]), np.asarray(catboost["rows"])):
        raise ValueError("双树集成拒绝：LightGBM 与 CatBoost 两份集成预测的行不一致")
    hour = table.hour_idx[np.asarray(lgbm["rows"])]
    scores = weight * residual_labels(hour, np.asarray(lgbm["pred"], dtype=np.float64)) + (1.0 - weight) * residual_labels(
        hour, np.asarray(catboost["pred"], dtype=np.float64)
    )
    return {
        "rows": lgbm["rows"], "pred": scores, "fold_ids": lgbm["fold_ids"], "training": [],
        # 逐成员训练折的键写成 ``<子模型>:<种子>``（扁平结构：每个值都是该成员的逐折列表，与单模型集成组的 members 同构）
        "member_folds": {
            f"{kind}:{seed}": folds for kind, part in ((tr.LGBM, lgbm), (tr.CATBOOST, catboost)) for seed, folds in part["member_folds"].items()
        },
        "source": None,
    }


# --------------------------------------------------------------------------------------
# 阶段十一只读附录：窗口内强制空仓的完整重放（规格书 4.3.4）
# --------------------------------------------------------------------------------------
APPENDIX_METRICS: tuple[str, ...] = ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "total_return", "calmar")
APPENDIX_STRESS = 0.001  # 附录重放的两档：基准档与 0.10% 压力档


def parse_flat_windows(text: str) -> tuple[tuple[datetime, datetime], ...]:
    """命令行 ``--flat-window-replay`` 的文本 → ``[(起日, 止日), ...]``：每个窗口写成 ``YYYY-MM-DD/YYYY-MM-DD``（含止日全天），
    多个窗口用逗号或分号分隔。窗口只用于只读附录的重放，不进入任何配置、策略规则或正式计分。"""
    windows: list[tuple[datetime, datetime]] = []
    for item in re.split(r"[,;，；]", str(text).strip()):
        item = item.strip()
        if not item:
            continue
        parts = [part.strip() for part in re.split(r"\s*(?:/|~|to)\s*", item)]
        if len(parts) != 2:
            raise ValueError(f"--flat-window-replay 的窗口 {item!r} 无法解析（应写成 起日/止日，如 2026-08-19/2026-08-22）")
        first, last = (parse_utc(part) for part in parts)
        if first is None or last is None or last < first:
            raise ValueError(f"--flat-window-replay 的窗口 {item!r} 不是合法的「起日/止日」区间")
        windows.append((first, last))
    if not windows:
        raise ValueError("--flat-window-replay 至少要给出一个窗口（写成 起日/止日，如 2026-08-19/2026-08-22）")
    return tuple(windows)


def flat_window_replay(
    world: World, params: AiParams, member: dict[str, Any], windows: Sequence[tuple[datetime, datetime]]
) -> dict[str, Any]:
    """只读诊断（规格书 4.3.4 的「完整重放」）：把 ``windows``（含两端的自然日）里的每个决策点改成强制空仓后，用同一份样本外
    预测在基准档与 0.10% 压力档各完整重放一遍——窗口之内全部持仓平掉、不建任何新仓，窗口之外一切照旧，其后的仓位、权益路径
    与组合波动缩放都随重放自然演变（与只把这几天从日收益序列里删掉的「删日重算」是两回事，两张表分开列）。

    窗口只能来自诊断命令行，配置里没有对应的键；正式账本、裁决与计分都不经过这里。窗口内不得出现任何开仓 / 反手成交，否则报错；
    窗口起点发不出平仓指令的合约（缺线）按引擎既有规则顺延到第一根有效 K 线或 24 小时后强平，残留的持仓名义只作诊断量记录。
    """
    table, dense, pools = world.table, world.dense, world.universe.pools
    hours = [
        (dense.hour_index(first), dense.hour_index(last + (HOUR * 24 if last.hour == 0 and last.minute == 0 else HOUR)))
        for first, last in windows
    ]  # 止日给的是自然日（00:00）时含该日全天；给了带时刻的止点时只到该时刻
    preds = bt.Predictions(table.hour_idx[member["rows"]], table.symbol_idx[member["rows"]], member["pred"], table.sigma_day[member["rows"]])
    wanted = {params.cost.base_tag, f"{APPENDIX_STRESS:.4%}"}
    levels: dict[str, Any] = {}
    for tag in sorted(wanted):
        result = bt.run_backtest(
            dense, pools, preds, params.rules, params.cost.levels[tag], start=world.oos_start, end=world.oos_end, flat_windows=hours,
            aux=world.aux, regime_scale=world.regime,
        )
        inside, opened = np.zeros(result.ledger.height, dtype=bool), 0
        for first, last in hours:
            stamps = result.ledger["timestamp"]
            inside |= ((stamps >= dense.time_of(first)) & (stamps < dense.time_of(last))).to_numpy()
            fills = result.fills.filter((pl.col("time") >= dense.time_of(first)) & (pl.col("time") < dense.time_of(last)))
            opened += int(fills["kind"].is_in(["open", "reverse"]).sum())
        if opened:
            raise RuntimeError(f"强制空仓窗口内仍有 {opened} 笔开仓 / 反手成交，重放没有生效")
        gross = result.ledger["gross_notional"].filter(pl.Series(inside))
        gross_inside = float(gross.abs().max()) if gross.len() else 0.0
        flat = bt.evaluate(result, btc_ret=world.btc_ret, shock_top_quantile=params.shock_top_quantile, with_series=True)
        levels[tag] = {
            "metrics": {key: flat["metrics"].get(key) for key in APPENDIX_METRICS},
            "pnl": {key: flat["pnl"].get(key) for key in ("sum_price_pnl", "sum_funding", "sum_fees", "net")},
            "monthly_one_way_turnover": flat["turnover"]["monthly_one_way_turnover"], "n_fills": int(result.counts["n_fills"]),
            "max_mtm_leverage": result.max_mtm_leverage, "n_hours_inside": int(inside.sum()), "max_gross_inside": gross_inside,
            "n_hours_with_gross_inside": int((gross > 0.0).sum()), "n_opened_inside": opened,
            "daily_dates": flat["daily_dates"], "daily_returns": flat["daily_returns"],
        }
    return {"levels": levels}


# --------------------------------------------------------------------------------------
# 汇总（中位重复单元 + 区间）
# --------------------------------------------------------------------------------------
def _stats(values: list[Any], pick: int) -> dict[str, Any]:
    """一组种子上的 ``{median, min, max, median_seed}``；``pick`` 是中位种子在种子列表里的下标。"""
    numbers = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not numbers:
        return {"median": None, "min": None, "max": None, "median_seed": None}
    chosen = values[pick]
    return {
        "median": float(np.median(numbers)), "min": min(numbers), "max": max(numbers),
        "median_seed": float(chosen) if chosen is not None and np.isfinite(chosen) else None,
    }


def median_seed(runs: dict[str, Any], seeds: tuple[int, ...], base_tag: str) -> int:
    """基准成本档净夏普居中的那个种子（3 个种子取中间；并列时取较小的种子）。"""
    def key(seed: int) -> tuple[float, int]:
        sharpe = runs[str(seed)]["levels"][base_tag]["metrics"]["sharpe"]
        return (sharpe if sharpe is not None and np.isfinite(sharpe) else -np.inf, seed)

    return sorted(seeds, key=key)[len(seeds) // 2]


def aggregate(
    runs: dict[str, Any], seeds: tuple[int, ...], pick_seed: int, order: list[str], phases: list[str], *, phase10: bool = False
) -> dict[str, Any]:
    """各成本档 / 各相位 / 分年度 / 预测诊断在种子上的中位数与区间。``phase10`` 时每档另带 ``risk``（盯市杠杆、净敞口、波动缩放）。"""
    pick = seeds.index(pick_seed)
    run_list = [runs[str(seed)] for seed in seeds]

    def stats_of(getter: Any) -> dict[str, Any]:
        return _stats([getter(run) for run in run_list], pick)

    levels: dict[str, Any] = {}
    for tag in order:
        def level(run: dict[str, Any], tag: str = tag) -> dict[str, Any]:
            return run["levels"][tag]

        levels[tag] = {
            "metrics": {key: stats_of(lambda run, key=key: level(run)["metrics"].get(key)) for key in bt.PERFORMANCE_KEYS},
            "pnl": {key: stats_of(lambda run, key=key: level(run)["pnl"].get(key)) for key in ("sum_price_pnl", "sum_funding", "sum_fees", "unrealized_end", "net")},
            "turnover": {key: stats_of(lambda run, key=key: level(run)["turnover"].get(key)) for key in ("monthly_one_way_turnover", "daily_one_way_turnover", "one_way_traded_multiple")},
            "concentration": {
                f"top{k}_share_of_net": stats_of(lambda run, k=k: (level(run)["concentration"][f"top{k}"] or {}).get("share_of_net"))
                for k in (1, 3)
            },
            "shock": {key: stats_of(lambda run, key=key: level(run)["shock"].get(key)) for key in ("leave_sharpe", "leave_best_days_sharpe", "n_shocks")},
            "max_identity_error": max(abs(float(level(run)["identity_error"])) for run in run_list),
        }
        if phase10:
            levels[tag]["risk"] = {
                "max_mtm_leverage": stats_of(lambda run: level(run)["max_mtm_leverage"]),
                "max_target_leverage": stats_of(lambda run: level(run)["max_target_leverage"]),
                "max_net_exposure": stats_of(lambda run: level(run).get("max_net_exposure")),
                "s_vol_min": stats_of(lambda run: (level(run).get("vol_scale") or {}).get("min")),
                "s_vol_mean": stats_of(lambda run: (level(run).get("vol_scale") or {}).get("mean")),
            }
    phase_stats: dict[str, Any] = {}
    for hour in phases:
        if hour in run_list[pick]["phases"]:
            phase_stats[hour] = {"metrics": {key: stats_of(lambda run, key=key, hour=hour: run["phases"][hour]["metrics"].get(key)) for key in bt.PERFORMANCE_KEYS}}
        else:  # 阶段二十五 Track 2：decision_hours < 24 时不是决策点的相位没有重放（口径 K25-4），如实标注、不补算
            if any(hour in run["phases"] for run in run_list):
                raise RuntimeError(f"相位 {hour} 只在部分集成组里重放")
            phase_stats[hour] = {"metrics": {}, "status": bt.PHASE_NOT_APPLICABLE}
    template = run_list[pick]["levels"][order[0]]["yearly"]
    yearly = [
        {
            "year": row["year"], "period": row["period"], "n_days": row["n_days"],
            "nav": stats_of(lambda run, index=index: run["levels"][order[0]]["yearly"][index]["nav"]),
        }
        for index, row in enumerate(template)
    ]
    diagnostics = {
        key: stats_of(lambda run, key=key: run["diagnostics"]["global"]["rank_ic"][key])
        for key in ("mean_rank_ic", "icir", "ic_t_stat", "ic_positive_rate")
    }
    diagnostics["rmse"] = stats_of(lambda run: run["diagnostics"]["global"]["rmse"])
    if "rank_ic_residual" in run_list[pick]["diagnostics"]["global"]:  # cs_residual：对残差标签的 RankIC / RMSE
        diagnostics["mean_rank_ic_residual"] = stats_of(lambda run: run["diagnostics"]["global"]["rank_ic_residual"]["mean_rank_ic"])
        diagnostics["rmse_residual"] = stats_of(lambda run: run["diagnostics"]["global"]["rmse_residual"])
    return {"levels": levels, "phases": phase_stats, "yearly": yearly, "diagnostics": diagnostics}


def _schedule_unit(run: dict[str, Any]) -> dict[str, Any]:
    """阶段十八 P1：一个重复单元的训练安排摘要（只描述）——逐折（集成组取各成员的中位数）与全体的每轮更新步数、最佳轮与累计步数
    （最佳轮 × 每轮更新步数）的中位数与范围；H 标签打开时另带三段样本里标签有效的样本数合计。"""
    training = run["training"]
    members: dict[Any, Any] = training.get("members") or {"": training.get("folds") or []}
    by_fold: dict[int, list[dict[str, Any]]] = {}
    for folds in members.values():
        for row in folds or []:
            if (row or {}).get("train_schedule"):
                by_fold.setdefault(int(row["fold"]), []).append(row)

    def spread(rows: list[dict[str, Any]], pick: Any) -> dict[str, float]:
        values = [float(pick(row)) for row in rows]
        return {"median": float(np.median(values)), "min": min(values), "max": max(values)}

    def steps(row: dict[str, Any]) -> float:
        return float(row["best_epoch"]) * float(row["train_schedule"]["updates_per_epoch"])

    every = [row for rows in by_fold.values() for row in rows]
    folds = [
        {
            "fold": k, "n_fit": spread(rows, lambda row: row["n_fit"]), "updates_per_epoch": spread(rows, lambda row: row["train_schedule"]["updates_per_epoch"]),
            "best_epoch": spread(rows, lambda row: row["best_epoch"]), "cumulative_steps": spread(rows, steps),
        }
        for k, rows in sorted(by_fold.items())
    ]
    out: dict[str, Any] = {
        "n_fits": len(every), "folds": folds, "updates_per_epoch": spread(every, lambda row: row["train_schedule"]["updates_per_epoch"]) if every else None,
        "best_epoch": spread(every, lambda row: row["best_epoch"]) if every else None, "cumulative_steps": spread(every, steps) if every else None,
    }
    if every and every[0]["train_schedule"].get("label_coverage"):  # H 标签的三段覆盖：全部拟合的样本数合计（测试段缺标签的样本照常出预测）
        out["label_coverage"] = {
            part: {
                "n": int(sum(int(row["train_schedule"]["label_coverage"][part]["n"]) for row in every)),
                "n_labeled": int(sum(int(row["train_schedule"]["label_coverage"][part]["n_labeled"]) for row in every)),
            }
            for part in ("fit", "val", "test")
        }
    return out


def multiscale_summary(params: AiParams, public: dict[str, Any]) -> dict[str, Any]:
    """阶段二十八 Track 3：跨 ``种子 × 折`` 的门控诊断（只描述；口径 K28-10）。每折测试段的 ``[g_24, g_72, g_168]`` 均值 → 逐列的
    中位数与 ``[min, max]``；另给逐列均值的标准差的中位数、最佳轮上三个周期头的验证 Huber 的中位数与标签有效数。"""
    rows = [row for unit in public.values() for member in runs_all(unit["training"]) for row in member if row.get("multiscale")]
    horizons = [str(hours) for hours in msm.MULTISCALE_HORIZONS]
    if not rows:
        return {"fusion_mode": params.model_params.fusion_mode, "n_runs": 0, "gate_weights": {}, "rule": msm.RULE_TEXT}
    means = np.array([row["multiscale"]["gate_weights"]["mean"] for row in rows], dtype=np.float64)
    stds = np.array([row["multiscale"]["gate_weights"]["std"] for row in rows], dtype=np.float64)

    def column(values: np.ndarray, k: int) -> dict[str, float]:
        return {"median": float(np.median(values[:, k])), "min": float(values[:, k].min()), "max": float(values[:, k].max())}

    def huber_median(key: str) -> dict[str, float | None]:
        """最佳轮上三个周期头的 Huber 在全部 ``种子 × 折`` 上的中位数（某头有缺失读数时记 None）。"""
        lists = [row["multiscale"][key] for row in rows if row["multiscale"].get(key) is not None]
        out: dict[str, float | None] = {}
        for k, name in enumerate(horizons):
            values = [item[k] for item in lists if item[k] is not None and math.isfinite(item[k])]
            out[name] = float(np.median(values)) if lists and len(values) == len(lists) else None
        return out

    mix = [row["multiscale"]["mix_huber"] for row in rows if row["multiscale"].get("mix_huber") is not None]
    gate_split = [row["multiscale"]["gate_weights"] for row in rows]  # 阶段三十 D02：拆分口径只在每个逐折登记都带它时才汇总（阶段二十八的旧登记没有，汇总逐字节不变）
    dispersion = (
        {
            "cross_sectional_std_mean": {name: float(np.median([g["cross_sectional_std_mean"][k] for g in gate_split])) for k, name in enumerate(horizons)},
            "temporal_mean_std": {name: float(np.median([g["temporal_mean_std"][k] for g in gate_split])) for k, name in enumerate(horizons)},
            "std_note": ca.GATE_STD_NOTE,
        }
        if all(
            "cross_sectional_std_mean" in g and "temporal_mean_std" in g
            and len(g["cross_sectional_std_mean"]) == len(horizons) and len(g["temporal_mean_std"]) == len(horizons)
            for g in gate_split
        ) else {}
    )
    return {
        "fusion_mode": params.model_params.fusion_mode,
        "n_runs": len(rows),
        "gate_weights": {name: column(means, k) for k, name in enumerate(horizons)},
        "gate_std_median": {name: float(np.median(stds[:, k])) for k, name in enumerate(horizons)},
        **dispersion,
        "val_horizon_huber_median": huber_median("val_horizon_huber"),
        "fit_horizon_huber_median": huber_median("fit_horizon_huber"),
        "mix_huber_median": {side: (float(np.median([item[side] for item in mix if item[side] is not None])) if mix and all(item[side] is not None for item in mix) else None)
                             for side in ("fit", "val")} if mix else None,
        "n_valid_labels": {
            name: {"fit": int(sum(row["multiscale"]["n_valid_labels"][name]["fit"] for row in rows)),
                   "val": int(sum(row["multiscale"]["n_valid_labels"][name]["val"] for row in rows))}
            for name in horizons
        },
        "label_reach_hours": int(msm.LABEL_REACH_HOURS),
        "rule": msm.RULE_TEXT,
    }


def _model_info(params: AiParams, run: dict[str, Any]) -> dict[str, Any]:
    schedule = getattr(params, "train_schedule", None)  # 阶段十八 P1：训练安排打开时 model 段才多出它的键（全关时逐字节不变）
    info: dict[str, Any] = {
        "kind": params.model_kind, "label": params.model_label, "epoch_label": EPOCH_LABELS[params.model_kind],
        "detail": params.model_detail(), "params": {**dataclasses.asdict(params.model_params), **ts.declared(schedule),
                                                    **({"short_slope_fixed": True} if getattr(params, "short_slope_fixed", False) else {}),
                                                    **_trade_phases_declared(params)},
        "n_features": params.n_table_features,  # 阶段二十三起含 Batch 2 特征列（关闭时与原表达式逐值相同）
        **({} if params.cost_aware is None else {"cost_aware": {**dataclasses.asdict(params.cost_aware), **ts.declared_cost_aware(schedule)}}),  # 阶段十六：关闭时没有这个键
        **({} if getattr(params, "cs_loss", None) is None else {"cs_loss": dataclasses.asdict(params.cs_loss)}),  # 阶段十九 P1-B：关闭时没有这个键
        **_trade_phases_declared(params),  # 阶段二十二 P1：关闭时没有这个键
        "n_params": None, "device": None, "torch_version": None, "cuda_version": None, "device_name": None,
    }
    if params.model_kind == TCN or params.model_kind in PARAM_KINDS:
        folds = run["training"]["folds"] or next(iter(run["training"]["members"].values()), [])  # 集成组没有自己的折：看第一个成员
        first = folds[0]
        if params.model_kind == TCN:
            n_params = param_count(params.model_params.channels)
        elif params.model_kind == TCN_DUAL:
            n_params = dual.param_count(params.model_params)
        elif params.model_kind == csa.CS_ATTN:  # 阶段二十四 Track 1B：横截面注意力网络的闭式参数量（矩阵 expected_params）
            n_params = csa.cs_attn_param_count(params.n_table_features, params.model_params)
        elif params.model_kind == msm.MLP_MULTISCALE:  # 阶段二十八 Track 3：原生多尺度网络的闭式参数量
            n_params = msm.param_count(params.n_table_features, params.model_params)
        elif params.model_kind == fc.MLP_FILM_CTX:  # 阶段三十 Track 3：FiLM × 截面上下文网络的闭式参数量（矩阵 expected_params 10,501）
            n_params = fc.film_ctx_param_count(params.n_table_features, params.model_params)
        elif params.model_kind == ASYM_LS:  # 阶段三十二 Track 2：多空解耦网络的闭式参数量（恰 13,015）
            n_params = als.param_count(params.n_table_features, params.model_params)
        elif params.model_kind == TCN_CA:  # 阶段三十二 Track 3：滚动 4H 因果序列 TCN 的闭式参数量（恰 16,365）
            n_params = tca.param_count(params.model_params)
        else:
            n_params = mlp.param_count(params.model_kind, params.n_table_features, params.model_params)
        if params.model_kind in PARAM_KINDS and getattr(params, "phase15", False):  # 闭式参数量 = 实际可训练张量元素总数（逐折登记的 n_params）
            actual = {row["n_params"] for folds in runs_all(run["training"]) for row in folds if row.get("n_params") is not None}
            if actual and actual != {n_params}:
                raise RuntimeError(f"{params.model_kind} 的实际参数量 {sorted(actual)} 与闭式 {n_params} 不一致")
        info.update(
            n_params=n_params, device=first.get("device"), torch_version=first.get("torch_version"),
            cuda_version=first.get("cuda_version"), device_name=first.get("device_name"),
        )
    return info


def _feature_importance(params: AiParams, public: dict[str, Any]) -> dict[str, Any]:
    """阶段十三-A 的只读诊断：树模型各特征的 gain 占比在全部 ``(子模型, 种子, 折)` 上的平均。

    ``names`` 是特征列的顺序；``by_model`` 逐子模型（单模型运行只有它自己那一项）；``mean`` 是全部子模型合在一起的平均
    （双树集成的 LightGBM 与 CatBoost 各占一半权重，规格书 4.5 的「跨折平均 gain 占比」）。CatBoost 没有 gain 接口，
    它的占比来自 ``PredictionValuesChange``（见 :func:`src.indep_ai.models_tree.gain_share`）。
    """
    names = list(feature_names(params.window.extended_features, params.window.extended_feature_groups))
    vectors: dict[str, list[np.ndarray]] = {}

    def collect(folds: list[dict[str, Any]], kind: str) -> None:
        for fold in folds:
            if "feature_importance" in fold:
                vectors.setdefault(kind, []).append(np.asarray(fold["feature_importance"], dtype=np.float64))

    for run in public.values():
        collect(run["training"]["folds"], params.model_kind)
        for key, folds in (run["training"].get("members") or {}).items():  # 双树集成的成员键是 ``<子模型>:<种子>``
            collect(folds, key.partition(":")[0] if params.model_kind == tr.BLEND else params.model_kind)
    if not vectors:
        raise RuntimeError("diagnostics.feature_importance 开启了，但没有任何一折带 gain 占比（只有 LightGBM / CatBoost 有定义）")
    by_model = {kind: np.nanmean(np.vstack(items), axis=0).tolist() for kind, items in vectors.items()}
    overall = np.nanmean(np.vstack([np.vstack(items) for items in vectors.values()]), axis=0)
    return {"names": names, "by_model": by_model, "mean": overall.tolist(), "n_models": {kind: len(items) for kind, items in vectors.items()}}


def is_phase13(params: AiParams) -> bool:
    """阶段十三-A 的运行：任一升级开关开启，或运行名是 ``p13<字母>_`` 形式的对照组（P13_BASE 开关全关，同样登记并标阶段）；
    ``p13a2_`` 这类带数字后缀的阶段名（十三-A2）同样算，阶段抬头的标注见 :func:`is_phase13a2`。"""
    return params.phase13 or re.match(r"^p13[a-z]+\d*_", params.run_name) is not None


def is_phase13a2(params: AiParams) -> bool:
    """阶段十三-A2 的运行：任一十三-A2 开关开启（滑动窗 / 分层加权 / 特征分组），或运行名以 ``p13a2_`` 开头。"""
    return params.phase13a2 or params.run_name.startswith("p13a2_")


def runs_all(training: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """一个重复单元的全部逐折训练登记：集成组是各成员种子的折列表，单模型是它自己的折列表。"""
    members = training.get("members") or {"": training.get("folds") or []}
    return [list(member) for member in members.values()]


def film_ctx_summary(params: AiParams, public: dict[str, Any]) -> dict[str, Any]:
    """阶段三十 Track 3：跨 ``种子 × 折`` 的 FiLM 只读诊断汇总（口径 K30-12）。``abs(tanh(cs_alpha))`` 的均值 / 最大值：先对每个重复单元的折取中位、
    再对重复单元取中位（另给全体折的 ``[min, max]``）；测试段按原始市场上下文分组的 ``gamma`` / ``beta``：组内截面均值与时序标准差各取全体折的中位。"""
    rows = [row for unit in public.values() for member in runs_all(unit["training"]) for row in member if row.get("film_ctx")]
    if not rows:
        return {"n_runs": 0, "ctx_names": list(fc.CTX_NAMES), "rule": fc.__doc__.split("\n")[0] if fc.__doc__ else ""}
    units = [unit for unit in public.values() if any(row.get("film_ctx") for member in runs_all(unit["training"]) for row in member)]

    def two_level(key: str) -> dict[str, float]:
        values = np.array([float(row["film_ctx"][key]) for row in rows], dtype=np.float64)
        per_unit = [float(np.median([float(row["film_ctx"][key]) for member in runs_all(unit["training"]) for row in member if row.get("film_ctx")])) for unit in units]
        return {"median": float(np.median(per_unit)), "min": float(values.min()), "max": float(values.max())}

    def group(name: str) -> dict[str, Any]:
        parts = [row["film_ctx"]["test"]["groups"][name] for row in rows]
        finite = {key: [part[key] for part in parts if part.get(key) is not None] for key in ("gamma_mean", "gamma_time_std", "beta_mean", "beta_time_std")}

        def med(key: str) -> float | None:
            return float(np.median(finite[key])) if finite[key] else None

        return {"n_sections": int(sum(int(part["n_sections"]) for part in parts)), "gamma_mean": med("gamma_mean"), "gamma_time_std": med("gamma_time_std"),
                "beta_mean": med("beta_mean"), "beta_time_std": med("beta_time_std"), "cross_sectional_std": 0.0}

    return {
        "n_runs": len(rows), "n_params_added": int(rows[0]["film_ctx"]["n_params_added"]), "ctx_names": list(fc.CTX_NAMES),
        "cs_alpha_abs_mean": two_level("cs_alpha_abs_mean"), "cs_alpha_abs_max": two_level("cs_alpha_abs_max"),
        "standardization": {key: [float(v) for v in np.median(np.array([row["film_ctx"]["standardization"][key] for row in rows], dtype=np.float64), axis=0)]
                            for key in ("mean", "std")},
        "test": {"n_sections": int(sum(int(row["film_ctx"]["test"]["n_sections"]) for row in rows)),
                 "groups": {name: group(name) for name in rows[0]["film_ctx"]["test"]["groups"]}},
        "note": "gamma / beta 是 FiLM 实际的调制量 0.5·tanh(·)（每个截面先对 64 维取均值）；分组用原始上下文：mkt_vol_ratio ≥ 1.0 为高波动突变、"
                "mkt_breadth_24h > 0.7 / < 0.3 为 V 反广度两极；c_t 跨币共享，同截面 std 恒为 0，这里只报时序 std（总体）",
    }


def time_decay_summary(public: dict[str, Any]) -> dict[str, Any]:
    """阶段三十 Track 2：树模型逐折登记的拟合段时间衰减权重汇总（跨 ``种子 × 折`` 的 w_min / w_max / w_mean 的中位与 ``[min, max]``；只描述）。"""
    rows = [row for unit in public.values() for member in runs_all(unit["training"]) for row in member if row.get("time_decay")]
    if not rows:
        return {"n_runs": 0}
    out: dict[str, Any] = {"n_runs": len(rows), "half_life_days": float(rows[0]["time_decay"]["half_life_days"])}
    for key in ("w_min", "w_max", "w_mean"):
        values = np.array([float(row["time_decay"][key]) for row in rows], dtype=np.float64)
        out[key] = {"median": float(np.median(values)), "min": float(values.min()), "max": float(values.max())}
    return out


def training_curves_summary(params: AiParams, public: dict[str, Any]) -> dict[str, Any] | None:
    """同口径训练曲线的汇总（阶段十五-B，规格书 1.2）：逐折在种子上的中位数与区间，另给跨全部 ``种子 × 折`` 的整体统计。
    没有任何逐折曲线（开关关闭或预测是复用的）时返回 None。"""
    rows = [row for unit in public.values() for member in runs_all(unit["training"]) for row in member if row.get("curve")]
    if not rows:
        return None

    def stats(part: list[dict[str, Any]], pick) -> dict[str, Any]:
        return _stats([pick(row) for row in part], 0)

    by_fold: dict[str, Any] = {}
    for fold in sorted({int(row["fold"]) for row in rows}):
        part = [row for row in rows if int(row["fold"]) == fold]
        by_fold[str(fold)] = {
            "n": len(part), "n_fit": stats(part, lambda row: row["n_fit"]), "n_val": stats(part, lambda row: row["n_val"]),
            **{key: stats(part, lambda row, side=side: (row["curve"]["best"].get(side) or {}).get("main_loss"))
               for key, side in (("fit_main", "fit"), ("val_main", "val"))},
            **{key: stats(part, lambda row, side=side: (row["curve"]["best"].get(side) or {}).get("total_loss"))
               for key, side in (("fit_total", "fit"), ("val_total", "val"))},
            "best_epoch": stats(part, lambda row: row["curve"].get("best_epoch")),
            "n_epochs": stats(part, lambda row: row.get("n_epochs")),
        }
    max_epochs = int(getattr(params.model_params, "max_epochs", 0) or 0)
    scale_gate = params.model_kind == msm.MLP_MULTISCALE and params.model_params.fusion_mode == msm.FUSION_SCALE_GATE
    has_mix = scale_gate and all("mix_loss" in ((row["curve"]["best"].get(side) or {})) for row in rows for side in ("fit", "val"))
    if scale_gate:  # 阶段三十 D01：scale_gate 的主任务列是 24H 主头的 Huber，早停盯的是三头 Huber 的算术平均——另列融合输出对 24H 的 mix_huber
        for fold_name, block in by_fold.items():
            part = [row for row in rows if str(row["fold"]) == fold_name]
            if has_mix:
                block["fit_mix"], block["val_mix"] = (stats(part, lambda row, side=side: row["curve"]["best"][side]["mix_loss"]) for side in ("fit", "val"))
    return {
        "basis": (
            "eval 模式（Dropout 关闭）、同一轮权重、折内标准化尺度的 SmoothL1；主任务列是 24H 主头的 Huber，早停依据 = 24H / 72H / 168H 三头验证 Huber 的"
            "算术平均（val_loss）——不是主任务列" if scale_gate else
            "eval 模式（Dropout 关闭）、同一轮权重、折内标准化尺度的 SmoothL1；与早停用的是同一份 float32 目标"
        )
        + ("；双分支 TCN 的拟合段曲线只在恢复最优权重之后算一次（curve_best），验证段逐轮照记" if params.model_kind == TCN_DUAL else ""),
        **({
            "early_stopping": {  # 阶段三十 D01：只在新渲染的 scale_gate 汇总里出现（阶段二十八已入库的汇总没有这个键，旧文案逐字节复现）
                "criterion": "mean of the 24H / 72H / 168H validation Huber",
                "text": "早停依据 = 24H / 72H / 168H 三头验证 Huber 的算术平均（val_loss），与表中 24H 主头损失不是同一个量",
                "main_loss_column": "24H 头的 Huber（不是早停量）", "mix_huber_column": "融合输出（三头凸门控还原到 24H 尺度）对 24H 标签的 Huber（mix_huber）",
            },
            "median_fit_mix": _stats([(row["curve"]["best"].get("fit") or {}).get("mix_loss") for row in rows], 0),
            "median_val_mix": _stats([(row["curve"]["best"].get("val") or {}).get("mix_loss") for row in rows], 0),
        } if has_mix else {}),
        "n_runs": len(rows), "max_epochs": max_epochs,
        "by_fold": by_fold,
        "median_fit_main": _stats([(row["curve"]["best"].get("fit") or {}).get("main_loss") for row in rows], 0),
        "median_val_main": _stats([(row["curve"]["best"].get("val") or {}).get("main_loss") for row in rows], 0),
        "median_gap_val_minus_fit": _stats([
            None if (row["curve"]["best"].get("fit") or {}).get("main_loss") is None or (row["curve"]["best"].get("val") or {}).get("main_loss") is None
            else row["curve"]["best"]["val"]["main_loss"] - row["curve"]["best"]["fit"]["main_loss"] for row in rows
        ], 0),
        "n_first_epoch_best": sum(1 for row in rows if row["curve"].get("best_epoch") == 1),
        "n_early_stopped": sum(1 for row in rows if max_epochs and (row.get("n_epochs") or 0) < max_epochs),
        "best_epoch": _stats([row["curve"].get("best_epoch") for row in rows], 0),
    }


def unestimatable_summary(params: AiParams, public: dict[str, Any]) -> dict[str, Any] | None:
    """拟合段整列缺失（估计不出填补 / 标准化统计量、对全部行固定填 0.0）的附加列：按折列出，并给出全部种子上出现过的列。"""
    rows = [row for unit in public.values() for member in runs_all(unit["training"]) for row in member if row.get("unestimatable_columns")]
    if not rows:
        return None
    by_fold: dict[str, Any] = {}
    for fold in sorted({int(row["fold"]) for row in rows}):
        part = [row for row in rows if int(row["fold"]) == fold]
        names = sorted({name for row in part for name in row["unestimatable_columns"]})
        by_fold[str(fold)] = {"columns": names, "n_runs": len(part), "n_runs_with": sum(1 for row in part if row["unestimatable_columns"])}
    return {"columns": sorted({name for row in rows for name in row["unestimatable_columns"]}), "by_fold": by_fold,
            "rule": "折内仅用拟合段估计中位数填补与标准化统计量；拟合段整列缺失的列对全部行固定填 0.0（不按覆盖率筛币或删月份）"}


def build_summary(
    params: AiParams, world: World, inventory: dict[str, Any], runs: dict[str, Any], *, smoke: bool, reused: dict[str, Any] | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    """一场实验的汇总字典（可直接 ``json.dumps``；逐小时账本、成交明细与预测数组另存 ``outputs/``）。

    阶段十开关开启的运行另带 ``stage`` / ``mapping``（或 ``label_mode``）；阶段十一开关开启的运行另带 ``funding_filter`` /
    ``ensemble``（``stage`` 记阶段十一；``read_only`` 为真时另带 ``read_only_diagnostics``）；阶段十三-A 开关开启的运行另带 ``upgrade``
    （``stage`` 记阶段十三-A；``diagnostics.feature_importance`` 开启时另带 ``feature_importance``）；``reused`` 给出时登记
    ``reused_predictions_from``。开关全关的运行不带这些键，与阶段九入库汇总的结构相同。
    """
    base, order = params.cost.base_tag, params.cost.order
    phases = [str(hour) for hour in bt.PHASE_HOURS]
    # 重复单元：单模型运行是种子编号本身（int，中位种子并列时按整数大小定先后——与阶段九 / 阶段十逐位相同），集成运行是组代号
    units: tuple[Any, ...] = params.seeds if params.ensemble_groups is None else params.repetitions
    public = {
        str(unit): {
            **{name: runs[str(unit)][name] for name in ("levels", "phases", "diagnostics", "training")},
            **({"regime": runs[str(unit)]["regime"]} if "regime" in runs[str(unit)] else {}),  # 阶段二十三 Track 0：开关关闭时没有这个键
        }
        for unit in units
    }
    picked = median_seed(public, units, base)
    summary: dict[str, Any] = {
        "run_id": params.run_id, "run_name": params.run_name, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "smoke": smoke, "data": {key: world.info[key] for key in ("source", "n_rows", "n_symbols")},
        "window": window_info(params, world), "config_line": params.config_line(),
        "cost": {
            "fee_one_way": params.cost.fee_one_way, "stress_levels": list(params.cost.stress_levels), "base_tag": base, "order": order,
            "levels": {tag: {"fee_one_way": spec.fee_one_way, "taker_one_way": spec.taker_one_way} for tag, spec in params.cost.levels.items()},
        },
        "model": _model_info(params, runs[str(units[0])]),
        # seeds / median_seed：单模型运行是种子编号（与阶段九 / 阶段十的入库汇总同结构），集成运行是各集成组的代号（g1 / g2 …）
        "seeds": list(units), "median_seed": picked,
        "phase_order": phases, "folds": [dict(fold_row(fold), fold_id=fold.index) for fold in world.folds],
        "inventory": {"totals": inventory["totals"]}, "runs": public,
        "aggregate": aggregate(public, units, picked, order, phases, phase10=params.rules.phase10),
    }
    if "phase_sensitivity" in runs[str(units[0])]:  # 阶段二十五 Track 2：decision_hours < 24 的相位表标注（口径 K25-4；24H 决策的运行没有这个键）
        summary["phase_sensitivity"] = runs[str(units[0])]["phase_sensitivity"]
    rules = params.rules
    if rules.phase10:
        summary["stage"] = STAGE_P10
        summary["mapping"] = {
            "decision_hours": rules.decision_hours, "signal_mode": rules.signal_mode, "weight_state_mode": rules.weight_state_mode,
            "net_exposure_cap": rules.net_exposure_cap, "portfolio_vol_target_ann": rules.portfolio_vol_target_ann,
            "portfolio_vol_lookback_days": rules.portfolio_vol_lookback_days, "portfolio_vol_min_days": rules.portfolio_vol_min_days,
            "portfolio_vol_scale_min": rules.portfolio_vol_scale_min, "portfolio_vol_scale_max": rules.portfolio_vol_scale_max,
        }
    if params.batch2_groups is not None:  # 阶段二十三 Track 1：Batch 2 正交特征的登记（开关关闭时没有这个键）
        summary["batch2"] = {
            "groups": list(params.batch2_groups), "names": list(params.batch2_names), "n_base": len(TABLE_FEATURES) + len(params.n_extended),
            "panel": world.batch2,
        }
    if rules.phase23:  # 阶段二十三 Track 0：因果 Regime 缩放的登记（开关关闭时没有这个键）
        summary["regime"] = {
            "mode": rules.regime_scale_mode, "code": bt.REGIME_CODE[rules.regime_scale_mode], "defillama_lag": rules.regime_defillama_lag,
            "rule": b2f.regime_rule(rules.regime_scale_mode), "panel": world.regime_panel,
        }
    if params.window.label_mode != LABEL_ABSOLUTE:
        summary["stage"] = STAGE_P10
        summary["label_mode"] = params.window.label_mode
    if rules.funding_filter_24h_cap is not None:  # 阶段十一：历史资金费负担过滤
        summary["stage"] = STAGE_P11
        summary["funding_filter"] = {
            "cap": rules.funding_filter_24h_cap, "window_hours": bt.FUNDING_FILTER_HOURS, "hold_hours": params.window.hold_hours,
            "fixed_across_cost_levels": True,
        }
    if rules.no_reversal:  # 阶段十六：不反手对照的登记（每条账本里反手转平仓的次数另在各档的 no_reversal 里；开关关闭时没有这个键）
        summary["no_reversal"] = {
            "rule": bt.NO_REVERSAL_RULE,
            "n_exit_flip": {str(unit): int(((runs[str(unit)]["levels"].get(base) or {}).get("no_reversal") or {}).get("n_exit_flip", 0)) for unit in units},
        }
    if rules.deadband_post_scale:  # 阶段十七-ENG：缩放后死区的登记（开关关闭时没有这个键）
        summary["deadband_post_scale"] = {
            "rule": bt.DEADBAND_POST_SCALE_RULE, "rebalance_deadband": rules.rebalance_deadband,
            "n_suppressed_resize": {str(unit): int(((runs[str(unit)]["levels"].get(base) or {}).get("counts") or {}).get("n_suppressed_resize", 0)) for unit in units},
        }
    if rules.order_risk_review:  # 阶段十八 P0：订单复核的登记（各重复单元基准档的账本级汇总；开关关闭时没有这个键）
        summary["order_review"] = {
            "rule": bt.ORDER_REVIEW_RULE, "net_exposure_cap": rules.net_exposure_cap, "max_gross_leverage": rules.max_gross_leverage,
            "tol": bt.REVIEW_TOL,
            "base": {str(unit): (runs[str(unit)]["levels"].get(base) or {}).get("order_review") for unit in units},
        }
    if rules.phase20:  # 阶段二十：弱信号滤网的登记（各重复单元基准档的触发计数；开关关闭时没有这个键）
        summary["weak_entry_filter"] = {
            "rule": bt.WEAK_ENTRY_FILTER_RULE, "quantile": rules.weak_entry_filter_quantile, "lookback_days": rules.weak_entry_filter_lookback_days,
            "base": {str(unit): (runs[str(unit)]["levels"].get(base) or {}).get("weak_entry_filter") for unit in units},
        }
    if rules.decision_stride_days > 1:  # 阶段十八：主动调仓日历的登记与基准档的相位敏感性（开关关闭时没有这个键）
        summary["rebalance_calendar"] = {
            "stride_days": rules.decision_stride_days, "day_phase": rules.decision_day_phase, "anchor": bt.REBALANCE_ANCHOR.isoformat(),
            "base": {str(unit): (runs[str(unit)]["levels"].get(base) or {}).get("rebalance_calendar") for unit in units},
        }
        summary["day_phase_sensitivity"] = {str(unit): runs[str(unit)].get("day_phase_sensitivity") for unit in units}
    schedule = getattr(params, "train_schedule", None)
    if schedule is not None:  # 阶段十八 P1：训练安排的登记（开关关闭时没有这个键）；逐折登记另在各重复单元的 training.folds[*].train_schedule
        summary["train_schedule"] = {
            "rule": ts.RULE_TEXT, "sample_order": schedule.sample_order, "label_horizon_hours": schedule.label_horizon_hours,
            "shuffle_chunks": schedule.shuffle_chunks, "purge_hours": params.folds.purge_hours,
            "units": {str(unit): _schedule_unit(runs[str(unit)]) for unit in units},
        }
    if params.ensemble_groups is not None:  # 阶段十一：原始预测等权集成（每组的成员种子、预测来源与逐成员 RankIC）
        summary["stage"] = STAGE_P11
        summary["ensemble"] = {
            "averaging": "raw_equal_weight", "n_groups": len(params.repetitions),
            "groups": [
                {"id": rep, "seeds": list(group), "members": runs[rep]["members"]}
                for rep, group in zip(params.repetitions, params.ensemble_groups, strict=True)
            ],
        }
    if is_phase13(params):  # 阶段十三-A：升级开关的登记（关着的子项记 None；开关全关的对照组 P13_BASE 同样登记）
        summary["stage"] = STAGE_P13
        summary["upgrade"] = {
            "train_pool": None if params.universe.train_top_n is None else {
                "top_n": params.universe.train_top_n, "min_adv_usd": params.universe.train_min_adv_usd, "trade_top_n": params.universe.top_n,
                "trade_min_adv_usd": params.universe.min_adv_usd,
            },
            "crash_guard": None if rules.crash_guard is None else {**dataclasses.asdict(rules.crash_guard), "window_hours": bt.CRASH_GUARD_HOURS},
            "extended_features": None if not params.window.extended_features else {
                "n_base": len(TABLE_FEATURES), "n_extended": len(params.n_extended), "names": list(params.n_extended),
                "cs_rank_pool": params.window.cs_rank_pool,
            },
            "label_mode": params.window.label_mode,
            "blend": None if params.model_kind != tr.BLEND else {
                "members": list(BLEND_MEMBERS), "weight": BLEND_WEIGHT, "demeaned_within": "decision_timestamp",
            },
        }
        if is_phase13a2(params):  # 阶段十三-A2：三个手术开关的登记（关着的记 None；逐折的实际拟合段起点见 summary["folds"]）
            summary["upgrade"].update(
                rolling_fit_months=params.folds.rolling_fit_months,
                tier_weights=None if params.universe.train_tier_weights is None else dataclasses.asdict(params.universe.train_tier_weights),
                feature_groups=None if params.window.extended_feature_groups is None else list(params.window.extended_feature_groups),
            )
    if params.rules.calibration is not None or params.run_name.startswith("p14_"):
        base_calibration = None
        for unit_name in [str(u) for u in (params.seeds if params.ensemble_groups is None else params.repetitions)]:
            block = runs.get(unit_name) or {}
            if block.get("calibration") is not None:
                base_calibration = block["calibration"]
                break
        summary["stage"] = STAGE_P14
        summary["calibration"] = None if base_calibration is None else {
            "enabled": True, "params": base_calibration["params"], "hold_hours": base_calibration["hold_hours"],
            "hours": base_calibration["hours"], "n_folds": base_calibration["n_folds"],
            "by_unit": {
                str(unit_name): (runs.get(str(unit_name)) or {}).get("calibration")
                for unit_name in (params.seeds if params.ensemble_groups is None else params.repetitions)
            } if params.rules.calibration is not None else None,
        }
    if params.feature_importance:
        summary["feature_importance"] = _feature_importance(params, public)
    if params.phase15 or params.run_name.startswith("p15_"):  # 阶段十五-B：同口径训练曲线与「无法估计的附加列」的汇总（开关关闭时没有）
        curves = training_curves_summary(params, public) if params.training_curves else None
        if curves is not None:
            summary["training_curves"] = curves
        unestimatable = unestimatable_summary(params, public)
        if params.model_kind in PARAM_KINDS:  # 一列都没有时也登记（报告里如实写「无」）
            summary["unestimatable_columns"] = unestimatable or {
                "columns": [], "by_fold": {},
                "rule": "折内仅用拟合段估计中位数填补与标准化统计量；拟合段整列缺失的列对全部行固定填 0.0（不按覆盖率筛币或删月份）",
            }
    if params.model_kind == msm.MLP_MULTISCALE:  # 阶段二十八 Track 3：门控诊断（只描述；口径 K28-10）
        summary["multiscale"] = multiscale_summary(params, public)
    if params.model_kind == fc.MLP_FILM_CTX:  # 阶段三十 Track 3：体制内化 FiLM 的只读诊断汇总（只描述；口径 K30-12）
        summary["film_ctx"] = film_ctx_summary(params, public)
    if params.folds.time_decay_half_life_days is not None and params.model_kind in (tr.LGBM, tr.CATBOOST):  # 阶段三十 Track 2：树模型的权重登记汇总
        summary["time_decay"] = time_decay_summary(public)
    if params.model_kind == TCN_DUAL:  # 阶段十五-B 第二批：分钟分支的结构登记（只描述；整窗全屏蔽的样本数按第一个重复单元的逐折登记合计）
        spec: dual.DualParams = params.model_params
        folds = runs_all(runs[str(units[0])]["training"])
        empty = {
            split: int(sum((row.get("n_empty_minute_window") or {}).get(split, 0) for row in folds[0]))
            for split in ("fit", "val", "test")
        }
        skipped = [row.get("n_minute_skipped_batches") or {} for row in folds[0]]
        summary["minute_branch"] = {
            "view": spec.minute_view, "view_label": g5.VIEW_LABELS[spec.minute_view], "n_params_by_branch": {
                "hour": dual.branch_param_count(spec.channels_hour, N_CHANNELS, len(dual.DILATIONS_HOUR)),
                "minute": dual.branch_param_count(spec.channels_minute, g5.N_GRID_CHANNELS, len(dual.DILATIONS_MINUTE)),
                "fusion_and_heads": dual.param_count(spec) - dual.branch_param_count(spec.channels_hour, N_CHANNELS, len(dual.DILATIONS_HOUR))
                - dual.branch_param_count(spec.channels_minute, g5.N_GRID_CHANNELS, len(dual.DILATIONS_MINUTE)),
            },
            "receptive_fields": {"hour_hours": dual.RECEPTIVE_FIELD_HOUR, "minute_slots": dual.RECEPTIVE_FIELD_MINUTE},
            "grid": world.grid.info, "n_empty_minute_window": empty,
            "accum_steps": spec.accum_steps, "batch_size": spec.batch_size,
            # 工程提速（研发团队 2026-12-17，只描述）：执行口径与被短路掉的训练微批数（第一个重复单元的逐折登记合计）
            "execution": {"mixed_precision": spec.mixed_precision, "cudnn_benchmark": spec.cudnn_benchmark, "deterministic": spec.deterministic,
                          "eval_batch": dual.EVAL_BATCH},
            "n_minute_skipped_batches": {
                key: int(sum(item.get(key, 0) for item in skipped)) for key in ("fit", "fit_total")
            } if any(skipped) else None,
        }
    if any(runs[str(unit)].get("cs_loss_alt") is not None for unit in units):  # 并行选轮对照的完整重放（只描述）：阶段十九 P1-B 的 cs_loss / 阶段二十二 P1 的 select_by_trade
        alt_blocks = {
            str(unit): {
                "levels": runs[str(unit)]["cs_loss_alt"]["levels"],
                "phases": runs[str(unit)]["cs_loss_alt"]["phases"],
                "diagnostics": runs[str(unit)]["cs_loss_alt"]["diagnostics"],
            }
            for unit in units
        }
        if getattr(params, "cs_loss", None) is not None:
            summary["cs_loss"] = {
                "rule": csl.RULE_TEXT, "params": None if getattr(params, "cs_loss", None) is None else dataclasses.asdict(params.cs_loss),
                "alt": alt_blocks,
            }
        else:  # 阶段二十二 P1：按交易项并行选轮的对照（汇总键另起，阶段十九的登记逐字节不变）
            summary["trade_selection"] = {"rule": TRADE_SELECTION_RULE, "params": params.trade_phases.declared(), "alt": alt_blocks}
    if read_only:
        summary["read_only_diagnostics"] = True
    if reused is not None:
        summary["reused_predictions_from"] = reused
    if params.reuse_manifest is not None and summary.get("smoke"):
        summary["reuse_manifest"] = params.reuse_manifest
    return summary

# --------------------------------------------------------------------------------------
# 落盘与端到端入口
# --------------------------------------------------------------------------------------
def strip_phase13_keys(cfg: dict[str, Any], sections: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """从快照的 ``{"universe", "window", "trading"}`` 三段里去掉该配置没有声明的阶段十三-A 开关键（就地修改并返回）。

    缺省值即原行为：老配置与快照都没有这些键，联合层的快照函数（顶层编排包调用本函数）与 AI 线自己的 :func:`snapshot` 都经这里，
    用当前代码重新渲染阶段九 ~ 十二的快照仍逐字节相同。阶段十三-A2 的 ``universe`` / ``window`` 键（``train_tier_weights`` /
    ``extended_feature_groups``）同理；``folds`` 段见 :func:`fold_section`。
    """
    declared = {name: cfg.get(name) or {} for name in ("window", "trading", "universe")}
    for key in PHASE13_WINDOW_KEYS:
        if key not in declared["window"]:
            sections["window"].pop(key)
    for key in PHASE13_UNIVERSE_KEYS:
        if key not in declared["universe"]:
            sections["universe"].pop(key)
    for key in bt.PHASE13_TRADING_KEYS:
        if key not in declared["trading"]:
            sections["trading"].pop(key)
    for key in bt.PHASE14_TRADING_KEYS:
        if key not in declared["trading"]:
            sections["trading"].pop(key)
    for key in bt.PHASE16_TRADING_KEYS:  # 阶段十六的新键同理（缺省关闭时快照与阶段十五及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE17_TRADING_KEYS:  # 阶段十七-ENG 的新键同理
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE18_TRADING_KEYS:  # 阶段十八的新键同理（订单复核 / 主动调仓日历）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE19_TRADING_KEYS:  # 阶段十九 P0 的新键同理（保守订单复核）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE20_TRADING_KEYS:  # 阶段二十的新键同理（弱信号滤网）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE22_TRADING_KEYS:  # 阶段二十二的新键同理（离散数量成交）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE22C_TRADING_KEYS:  # 阶段二十二 P0-C 的新键同理（六时点组合账户 / 部分调仓）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.P22FIX_TRADING_KEYS:  # 阶段二十二-FIX 返工 08 的新键同理（事后敞口观测）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE23_TRADING_KEYS:  # 阶段二十三 Track 0 的两个键同理（因果 Regime 缩放）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in PHASE13A2_WINDOW_KEYS:
        if key not in declared["window"]:
            sections["window"].pop(key, None)
    for key in PHASE13A2_UNIVERSE_KEYS:
        if key not in declared["universe"]:
            sections["universe"].pop(key, None)
    for key in bt.PHASE25_TRADING_KEYS:  # 阶段二十五 Track 1 的新键同理（默认关闭时快照与阶段二十四及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE27_TRADING_KEYS:  # 阶段二十七 Track 1 的新键同理（因果预测平滑；默认关闭时快照与阶段二十六及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE28_TRADING_KEYS:  # 阶段二十八 Track 1 的新键同理（大周期方向门控；默认关闭时快照与阶段二十七及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE30_TRADING_KEYS:  # 阶段三十 Track 1 的新键同理（慢入快出；默认关闭时快照与阶段二十九及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE32_TRADING_KEYS:  # 阶段三十二 Track 1 的新键同理（多批 × Regime 兼容 / 因果暴跌防线；默认关闭时快照与阶段三十一及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE33_TRADING_KEYS:  # 阶段三十三的新键同理（默认关闭时快照与阶段三十二及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in bt.PHASE34_TRADING_KEYS:  # 阶段三十四 Track 1A 的新键同理（因果可执行预算守卫；默认关闭时快照与阶段三十三及以前逐字节相同）
        if key not in declared["trading"]:
            sections["trading"].pop(key, None)
    for key in PHASE25_UNIVERSE_KEYS:  # rank_min 只在配置声明了它且 > 1 时写进快照（规格书 1.1：缺省不出现）
        if declared["universe"].get(key, 1) in (None, 1):
            sections["universe"].pop(key, None)
    return sections


def fold_section(cfg: dict[str, Any], folds: FoldParams) -> dict[str, Any]:
    """配置快照的 ``folds`` 段：阶段十三-A2 的 ``rolling_fit_months`` 与阶段三十的 ``time_decay_half_life_days`` 只在该配置声明了它时才列入
    （AI 线与联合层的快照函数共用）。"""
    out = dataclasses.asdict(folds)
    if "rolling_fit_months" not in (cfg.get("folds") or {}):
        out.pop("rolling_fit_months", None)
    if "time_decay_half_life_days" not in (cfg.get("folds") or {}):  # 阶段三十 Track 2：未声明时快照与阶段二十九及以前逐字节相同
        out.pop("time_decay_half_life_days", None)
    return out


def resolved_switch_sections(cfg: dict[str, Any], params: AiParams) -> dict[str, dict[str, Any]]:
    """AI 线配置快照里随开关走的 ``{"universe", "window", "trading"}`` 三段。

    阶段十 / 十一 / 十三-A 新增的键只在该配置（``cfg`` 的同名段）声明了它们时才列入：缺省值即原行为，老配置与快照都没有这些键。
    """
    window, trading, universe = dataclasses.asdict(params.window), dataclasses.asdict(params.rules), dataclasses.asdict(params.universe)
    declared = {name: cfg.get(name) or {} for name in ("window", "trading", "universe")}
    if not any(key in declared["window"] for key in PHASE10_WINDOW_KEYS):
        for key in PHASE10_WINDOW_KEYS:
            window.pop(key)
    if not any(key in declared["trading"] for key in bt.PHASE10_TRADING_KEYS):
        for key in bt.PHASE10_TRADING_KEYS:
            trading.pop(key)
    if not any(key in declared["trading"] for key in bt.PHASE11_TRADING_KEYS):
        for key in bt.PHASE11_TRADING_KEYS:
            trading.pop(key)
    if PHASE23_WINDOW_KEY in declared["window"]:  # 阶段二十三 Track 1：只在该配置声明了它时列入（显式 null 也列，记关闭）
        window[PHASE23_WINDOW_KEY] = None if params.batch2_groups is None else list(params.batch2_groups)
    if PHASE28_WINDOW_KEY in declared["window"]:  # 阶段二十八 Track 2：只在该配置声明了它时列入（显式 false 也列，记关闭）
        window[PHASE28_WINDOW_KEY] = params.multiscale_features
    if PHASE34_WINDOW_KEY in declared["window"]:  # 阶段三十四 Track 2 开关 A：只在该配置声明了它时列入（显式 false 也列，记关闭）
        window[PHASE34_WINDOW_KEY] = params.xsec_struct
    return strip_phase13_keys(cfg, {"universe": universe, "window": window, "trading": trading})


def snapshot(cfg: dict[str, Any], params: AiParams) -> str:
    declared_window = any(key in cfg["window"] for key in PHASE10_WINDOW_KEYS)
    declared_trading = any(key in cfg["trading"] for key in bt.PHASE10_TRADING_KEYS)
    declared_filter = any(key in cfg["trading"] for key in bt.PHASE11_TRADING_KEYS)
    declared_groups = "ensemble_groups" in cfg["run"]
    declared_manifest = "reuse_manifest" in cfg["run"]
    declared_calibration = "calibration" in cfg["trading"]
    # 阶段十 / 十一 / 十三-A 新增的键只在该配置声明了它们时才列入 resolved（见 resolved_switch_sections）
    sections = resolved_switch_sections(cfg, params)
    universe, window, trading = sections["universe"], sections["window"], sections["trading"]
    run: dict[str, Any] = {"name": params.run_name, "seeds": list(params.seeds), "output_dir": params.output_dir, "reports_dir": params.reports_dir}
    if declared_groups:
        run["ensemble_groups"] = [list(group) for group in params.ensemble_groups or ()]
    if declared_manifest:
        run["reuse_manifest"] = params.reuse_manifest
    if params.fold_cache:  # 阶段十五-B：run / diagnostics 的新键同样只在该配置声明了它们时才列入 resolved
        run["fold_cache"] = True
    if declared_calibration:
        trading["calibration"] = None if params.rules.calibration is None else dataclasses.asdict(params.rules.calibration)
    data: dict[str, Any] = {"panel_dir": params.panel_dir, "start": params.data_start, "end": params.data_end, "btc_symbol": params.btc_symbol}
    if params.sealed_from is not None:  # 阶段十三新增的键只在该配置声明了它时才列入 resolved
        data["sealed_from"] = params.sealed_from
    if params.aux_panel_dir is not None:
        data["aux_panel_dir"] = params.aux_panel_dir
    if params.grid_5m_dir is not None:  # 阶段十五-B 第二批的新键同理
        data["grid_5m_dir"] = params.grid_5m_dir
    if params.batch2_groups is not None:  # 阶段二十三 Track 1 的新键同理
        data["batch2_panel_dir"] = params.batch2_panel_dir
    if params.batch3_panel_dir is not None:  # 阶段二十九 Track 4A 的新键同理
        data["batch3_panel_dir"] = params.batch3_panel_dir
    diagnostics: dict[str, Any] = {"shock_top_quantile": params.shock_top_quantile}
    if params.feature_importance:
        diagnostics["feature_importance"] = True
    if params.training_curves:
        diagnostics["training_curves"] = True
    resolved = {
        "run": run,
        "data": data,
        "universe": universe, "window": window,
        "folds": fold_section(cfg, params.folds), "model": {"kind": params.model_kind, **dataclasses.asdict(params.model_params),
                                                             **ts.declared(getattr(params, "train_schedule", None)),
                                                             **({"short_slope_fixed": True} if getattr(params, "short_slope_fixed", False) else {}),
                                                             **({} if params.cost_aware is None else {"cost_aware": {
                                                                 **dataclasses.asdict(params.cost_aware),
                                                                 **ts.declared_cost_aware(getattr(params, "train_schedule", None)),
                                                             }}),
                                                             **({} if getattr(params, "cs_loss", None) is None else {"cs_loss": dataclasses.asdict(params.cs_loss)}),
                                                             **_trade_phases_declared(params)},
        "trading": trading, "cost": dataclasses.asdict(params.cost),
        "diagnostics": diagnostics,
    }
    note = "config 为运行时读取的原始配置；resolved 为解析后的全部参数（冒烟运行时 resolved 是缩短后的合成日历）"
    if declared_window or declared_trading:
        note += "；阶段十新增的 window / trading 键只在该配置声明了它们时才列入 resolved"
    if declared_filter or declared_groups:
        note += "；阶段十一新增的 trading / run 键同样只在该配置声明了它们时才列入 resolved"
    if params.phase13:
        note += "；阶段十三-A 新增的 universe / window / trading / data / diagnostics 键同样只在该配置声明了它们时才列入 resolved"
    if params.phase13a2:
        note += "；阶段十三-A2 新增的 folds / universe / window 键同理"
    if params.phase15:
        note += "；阶段十五-B 新增的 run / diagnostics 键同理"
    document = {"note": note, "config": cfg, "resolved": resolved}
    return yaml.safe_dump(rp.yamlable(document), allow_unicode=True, sort_keys=False)


def write_summary_files(folder: Path, summary: dict[str, Any], markdown: str, cfg: dict[str, Any], params: AiParams) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(rp.jsonable(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(markdown, encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(snapshot(cfg, params), encoding="utf-8")


def save_outputs(
    params: AiParams, world: World, summary: dict[str, Any], runs: dict[str, Any], cfg: dict[str, Any], markdown: str,
) -> Path:
    """把样本外预测、基准档账本与成交明细写进 ``outputs/<run_id>/``（不入库），TCN 权重已在逐折训练时写入。

    文件名里的重复单元：单模型是 ``seed<种子>``，集成组是 ``g<组号>``。阶段十一的只读明细（逐笔过滤事件、逐笔反事实、持仓段）
    与阶段十三-A 的逐笔崩盘防线事件只在对应的开关开启时才落盘。
    """
    out_dir = params.output_dir / params.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    table = world.table
    for unit in params.repetitions:
        run = runs[unit]
        key = unit if params.ensemble_groups is not None else f"seed{unit}"  # 文件名：单模型 seed<种子>（与阶段九 / 十相同），集成组 g<组号>
        rows = run["rows"]
        pl.DataFrame(
            {
                "timestamp": pl.Series([table.start + int(hour) * HOUR for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
                "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": run["fold_ids"], "y_true": table.y[rows],
                "y_hat": run["pred"], "sigma_day": table.sigma_day[rows],
            }
        ).write_parquet(out_dir / f"predictions_{key}.parquet")
        alt = run.get("cs_loss_alt")
        if alt is not None:  # 阶段十九 P1-B：并行选轮对照的组级 / 种子级测试预测（不入库）
            rows_alt = alt["rows"]
            pl.DataFrame(
                {
                    "timestamp": pl.Series([table.start + int(hour) * HOUR for hour in table.hour_idx[rows_alt]], dtype=pl.Datetime("ms", "UTC")),
                    "symbol": [table.symbols[j] for j in table.symbol_idx[rows_alt]], "fold": alt["fold_ids"], "y_true": table.y[rows_alt],
                    "y_hat": alt["pred"], "sigma_day": table.sigma_day[rows_alt],
                }
            ).write_parquet(out_dir / f"predictions_alt_{key}.parquet")
        for name, frame_key in (("squeeze_prob", "squeeze_prob"), ("squeeze_prob_alt", "squeeze_prob_alt")):  # 阶段三十二 Track 2：组级挤空概率（不入库）
            if run.get(frame_key) is not None:
                pl.DataFrame({
                    "timestamp": pl.Series([table.start + int(hour) * HOUR for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
                    "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": run["fold_ids"], "p_sq": run[frame_key],
                }).write_parquet(out_dir / f"squeeze_probs{'' if name == 'squeeze_prob' else '_alt'}_{key}.parquet")
        run["ledger"].write_csv(out_dir / f"ledger_base_{key}.csv")
        run["fills"].write_csv(out_dir / f"fills_base_{key}.csv")
        for name in (
            "funding_filter_events", "funding_filter_counterfactual", "episodes", "crash_guard_events", "weak_entry_filter_events", "execution_events", "execution_watch",
            "selloff_events",
        ):
            if run.get(name) is not None and run[name].height:
                run[name].write_csv(out_dir / f"{name}_{key}.csv")
    write_summary_files(out_dir, summary, markdown, cfg, params)
    return out_dir


# --------------------------------------------------------------------------------------
# --reuse-preds：样本外预测复用的严格校验（规格书第 2 节）
# --------------------------------------------------------------------------------------
def resolve_existing(path: str | Path) -> Path:
    """把 ``--reuse-preds`` 给出的目录解析成绝对路径：相对路径依次按「当前工作目录 → 仓库根目录」。"""
    folder = Path(path)
    if folder.is_absolute():
        return folder
    return Path.cwd() / folder if (Path.cwd() / folder).exists() else (REPO_ROOT / folder).resolve()


def reuse_source_text(source: Path) -> str:
    """``--reuse-preds`` 源目录的落盘文本（阶段十七-ENG）：仓库根目录内的记 POSIX 相对路径（与检出位置无关），
    仓库之外的原样记 ``as_posix()``。只影响新运行写进汇总的来源登记。"""
    text = repo_path_text(source)
    return text if not Path(text).is_absolute() else source.as_posix()


def resolve_sources(reuse_preds: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """``--reuse-preds`` 的源目录列表（保持先后、去重）：一个路径，或用逗号 / 分号分隔的多个路径（阶段十一的集成要从几个运行
    目录各取一部分种子的预测）。"""
    if reuse_preds is None:
        return []
    parts = [reuse_preds] if isinstance(reuse_preds, (str, Path)) else list(reuse_preds)
    out: list[Path] = []
    for part in parts:
        out += [resolve_existing(piece.strip()) for piece in re.split(r"[,;]+", str(part)) if piece.strip()]
    return list(dict.fromkeys(out))


def _reuse_signature(params: AiParams, *, smoke: bool = False) -> dict[str, Any]:
    """``--reuse-preds`` 逐键核对的六段配置：解析后的有效取值（未声明的键按默认值补齐），所以阶段九没写 ``label_mode``
    的配置与显式写 ``absolute`` 的配置算相同。

    阶段二十三（口径 K9）：``window.batch2_feature_groups`` 声明时另并入特征组、特征列名与 Batch 2 面板两份 Parquet 的身份（冒烟只用合成
    面板，身份记 ``None``、不读本地文件）。``trading`` 段的 Regime 缩放键不在这里：它只在回放里生效，同一份预测可以在 Regime
    开 / 关的两套评估里复用（源运行读过的面板是否仍是当前这一份，另由 :func:`_check_reuse_panel` 按源汇总的登记核对）。"""
    universe = dataclasses.asdict(params.universe)
    universe["stablecoin_bases"] = sorted(universe["stablecoin_bases"])
    folds = dataclasses.asdict(params.folds)
    if params.folds.time_decay_half_life_days is None:  # 阶段三十 Track 2：关闭时该键不进复用签名（已入库运行的签名逐位不变，口径 K30-6）
        for key in PHASE30_FOLD_KEYS:
            folds.pop(key, None)
    return {
        "data": {
            "panel_dir": os.path.normcase(os.path.normpath(str(params.panel_dir))), "start": params.data_start,
            "end": params.data_end, "btc_symbol": params.btc_symbol,
        },
        "universe": universe, "folds": folds, "window": dataclasses.asdict(params.window),
        "model": {"kind": params.model_kind, **dataclasses.asdict(params.model_params), **ts.declared(getattr(params, "train_schedule", None)),
                  **({"short_slope_fixed": True} if getattr(params, "short_slope_fixed", False) else {}),
                  **({"cs_loss": dataclasses.asdict(params.cs_loss)} if getattr(params, "cs_loss", None) is not None else {}),
                  **_trade_phases_declared(params), **_training_signature(params)},  # 阶段二十二-FIX P0-3：交易项权重与训练基准成本档同属训练配置
        "seeds": list(params.seeds),
        # 阶段二十三：Batch 2 特征组关闭时是空字典（已入库运行的复用签名逐位不变）；打开时并入特征组、特征列名与面板身份
        **_batch2_declared(params, None, smoke=smoke),
        **({"multiscale_features": True} if params.multiscale_features else {}),  # 阶段二十八：关闭时没有这个键，签名逐位不变；融合核对按前缀忽略它
        **({PHASE34_WINDOW_KEY: True} if params.xsec_struct else {}),  # 阶段三十四：关闭时没有这个键，签名逐位不变
    }


def _training_signature(params: AiParams) -> dict[str, Any]:
    """阶段二十二-FIX P0-3：预测的产出方式里与交易成本有关的训练常数——交易项权重（``model.params.cost_aware``）与训练基准成本档。
    成本感知关闭时两项都是 None（阶段十五及以前的配置按默认值补齐后算相同）。"""
    training_cost = _training_cost(params)
    return {
        "cost_aware": None if params.cost_aware is None else dataclasses.asdict(params.cost_aware),
        "training_cost": None if not training_cost else training_cost["training_cost"],
    }


def _cost_block(params: AiParams) -> dict[str, Any]:
    return {
        "fee_one_way": params.cost.fee_one_way, "stress_levels": list(params.cost.stress_levels),
        "maker_one_way": params.cost.maker_one_way, "maker_taker_one_way": params.cost.maker_taker_one_way,
    }


def _reuse_labels(params: AiParams, source: Path) -> dict[str, Any]:
    """阶段二十二-FIX P0-3：``--reuse-preds`` 是「冻结预测后按当前执行参数回放」，不是续训同一实验。预测由源目录的**训练**配置产出
    （``train_config``：模型与训练常数，已在六段里逐键核对一致），本次运行自己的是**执行**配置（``eval_config``：交易映射与成本档）；
    两者在执行段上的差异逐键列出（如 db03 执行档训练 → db06 执行档复验）。"""
    source_params = load_params(_source_config(source), run_id="reuse_source")
    mine, theirs = dataclasses.asdict(params.rules), dataclasses.asdict(source_params.rules)
    mine_cost, theirs_cost = _cost_block(params), _cost_block(source_params)
    differences: dict[str, Any] = {
        f"rules.{key}": {"train": theirs.get(key), "eval": mine.get(key)} for key in sorted(mine.keys() | theirs.keys()) if mine.get(key) != theirs.get(key)
    }
    differences.update({f"cost.{key}": {"train": theirs_cost[key], "eval": mine_cost[key]} for key in mine_cost if mine_cost[key] != theirs_cost[key]})
    return {
        "mode": REUSE_MODE,
        "train_config": rp.jsonable({
            "model": {"kind": source_params.model_kind, **dataclasses.asdict(source_params.model_params)}, **_training_signature(source_params),
        }),
        "eval_config": rp.jsonable({"rules": mine, **_cost_block(params)}),
        "execution_differences": rp.jsonable(differences),
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            out.update(_flatten(item, path))
        else:
            out[path] = item
    return out


def _source_config(source: Path) -> dict[str, Any]:
    path = source / "config_snapshot.yaml"
    if not path.exists():
        raise ValueError(f"--reuse-preds 拒绝：{source} 里没有 config_snapshot.yaml，无法核对配置")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        raise ValueError(f"--reuse-preds 拒绝：{path} 的 config 段不是配置映射")
    return config


def check_reuse_config(params: AiParams, source: Path, *, seeds_may_differ: bool = False, smoke: bool = False) -> tuple[int, ...]:
    """第一道闸：当前配置与源目录 ``config_snapshot.yaml`` 原始配置的 ``data / universe / folds / window / model / seeds``
    六段逐键比较（按解析后的有效取值），返回源目录的种子。任何一键不同立即报错拒绝。

    ``seeds_may_differ`` 为真（给出了多个源目录）时，只要求源目录的种子是当前 ``run.seeds`` 的子集——多个源目录的种子取并集后
    必须恰好覆盖当前配置（见 :func:`load_reused_members`）；单个源目录仍然要求种子逐项相同。

    ``smoke`` 为真时 Batch 2 面板身份两边都记 ``None``（合成面板）：冒烟的复用不读本地面板。
    """
    mine, theirs = _flatten(_reuse_signature(params, smoke=smoke)), _flatten(
        _reuse_signature(load_params(_source_config(source), run_id="reuse_source"), smoke=smoke)
    )
    source_seeds, current_seeds = tuple(theirs.pop("seeds")), mine.pop("seeds")
    if seeds_may_differ:
        extra = sorted(set(source_seeds) - set(current_seeds))
        if extra:
            raise ValueError(f"--reuse-preds 拒绝：{source.as_posix()} 的 run.seeds 里有 {extra} 不在当前配置的 run.seeds 中")
    elif list(source_seeds) != list(current_seeds):
        theirs["seeds"], mine["seeds"] = list(source_seeds), list(current_seeds)  # 落到下面的逐键差异报告里
    differing = sorted(key for key in mine.keys() | theirs.keys() if key not in mine or key not in theirs or mine[key] != theirs[key])
    if differing:
        raise ValueError(
            f"--reuse-preds 拒绝：{source.as_posix()} 的配置与当前配置在六段里有 {len(differing)} 个键不一致："
            + "、".join(f"{key}（源 {theirs.get(key)!r} → 当前 {mine.get(key)!r}）" for key in differing)
        )
    return source_seeds


def load_reused_predictions(
    world: World, params: AiParams, source: Path, *, smoke: bool
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """第二道闸：每个种子的预测文件都要完整——行数等于当前样本外币种窗口数，决策时点、合约顺序、折号、真实标签与当前样本表
    逐一相同，预测与波动全部有限，源汇总里有完整的逐折训练诊断。返回 ``{seed: {rows, pred, fold_ids, training, source}}`` 与登记信息。"""
    path = source / "summary.json"
    if not path.exists():
        raise ValueError(f"--reuse-preds 拒绝：{source} 里没有 summary.json，无法核对预测的来源与逐折训练诊断")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke") != smoke:
        kind = "冒烟" if smoke else "正式"
        raise ValueError(f"--reuse-preds 拒绝：{path.name} 来自另一类运行（冒烟标记 {summary.get('smoke')!r}），不能用于本次{kind}运行")
    _check_reuse_panel(world, summary, source)  # 阶段二十三：源运行读过的 Batch 2 面板必须仍是当前这一份
    table = world.table
    tests = [split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    stamps = [table.start + int(hour) * HOUR for hour in table.hour_idx[rows]]
    names = [table.symbols[j] for j in table.symbol_idx[rows]]
    truth = table.y[rows]
    out: dict[int, dict[str, Any]] = {}
    for seed in params.seeds:
        path = source / f"predictions_seed{seed}.parquet"
        if not path.exists():
            raise ValueError(f"--reuse-preds 拒绝：{source.as_posix()} 里缺少 {path.name}")
        try:
            frame = pl.read_parquet(path, columns=list(PREDICTION_COLUMNS))
        except Exception as error:  # noqa: BLE001 - 任何读取失败都按「文件不完整」拒绝
            raise ValueError(f"--reuse-preds 拒绝：{path.name} 读不出预期的列 {list(PREDICTION_COLUMNS)}") from error
        pred = frame["y_hat"].to_numpy().astype(np.float64)
        sigma = frame["sigma_day"].to_numpy().astype(np.float64)
        problems: list[str] = []
        if frame.height != rows.size:
            problems.append(f"行数 {frame.height:,} ≠ 当前样本外币种窗口数 {rows.size:,}")
        else:
            if frame["timestamp"].to_list() != stamps:
                problems.append("决策时点与当前样本表不一致")
            if frame["symbol"].to_list() != names:
                problems.append("合约顺序与当前样本表不一致")
            if frame["fold"].to_list() != fold_ids.tolist():
                problems.append("折号与当前样本表不一致")
            saved = frame["y_true"].to_numpy().astype(np.float64)
            if not bool(((saved == truth) | (np.isnan(saved) & np.isnan(truth))).all()):
                problems.append("真实标签与当前面板算出的标签不一致（面板或标签口径变过）")
        problems += [f"{name} 有 {int((~np.isfinite(values)).sum()):,} 个非有限值" for name, values in (("y_hat", pred), ("sigma_day", sigma)) if not np.isfinite(values).all()]
        folds = ((summary.get("runs") or {}).get(str(seed)) or {}).get("training", {}).get("folds")
        if not isinstance(folds, list) or len(folds) != len(world.folds):
            problems.append("源汇总里没有完整的逐折训练诊断")
        if problems:
            raise ValueError(f"--reuse-preds 拒绝：{path.name} 未通过完整性校验：" + "；".join(problems))
        out[seed] = {"rows": rows, "pred": pred, "fold_ids": fold_ids, "training": folds, "source": reuse_source_text(source)}
    info = {
        "dir": reuse_source_text(source), "run_id": summary.get("run_id"), "created_at": summary.get("created_at"),
        "n_predictions_per_seed": int(rows.size), "config_sections": list(REUSE_SECTIONS),
        **_reuse_labels(params, source),
    }
    return out, info


def sha256_file(path: Path) -> str:
    """文件的 SHA-256（十六进制小写）；文件不存在直接报错。"""
    import hashlib

    if not path.exists():
        raise FileNotFoundError(f"缺少文件 {path.as_posix()}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_reuse_manifest(params: AiParams, root: Path) -> dict[str, Any]:
    """阶段十四-G2：``run.reuse_manifest`` 的文件 SHA-256 指纹校验（启动前）。任何文件缺失或一字节不符立即报错拒绝。

    返回登记信息 ``{"dir", "n_files", "sha256"}``（含每个已校验文件的指纹）。缺省（None）返回 ``{}``。
    """
    if params.reuse_manifest is None:
        return {}
    folder = params.reuse_manifest["dir"]
    base = Path(folder) if Path(folder).is_absolute() else resolve_existing(folder)
    verified: dict[str, str] = {}
    for name, expected in sorted(params.reuse_manifest["sha256"].items()):
        path = base / name
        if not path.exists():
            raise ValueError(f"reuse_manifest 拒绝：{base.as_posix()} 里缺少 {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"reuse_manifest 拒绝：{path.as_posix()} 的 SHA-256 是 {actual}，与配置登记的 {expected} 不符（源文件改过一字节即拒绝复用）"
            )
        verified[name] = actual
    return {"dir": base.as_posix(), "n_files": len(verified), "sha256": verified}


def check_blend_config(params: AiParams, source: Path, *, smoke: bool = False) -> None:
    """阶段二十三 Track 2 的第一道闸：融合的源运行与当前配置在「样本行怎么来的」上逐键一致——面板、币池、切分、窗口（Batch 2 特征组
    除外）与种子；模型与 Batch 2 特征组允许不同（正是「异构」）。任何一键不同立即报错拒绝。``smoke`` 同 :func:`check_reuse_config`。"""
    mine, theirs = _flatten(_reuse_signature(params, smoke=smoke)), _flatten(
        _reuse_signature(load_params(_source_config(source), run_id="reuse_source"), smoke=smoke)
    )
    differing = sorted(
        key for key in mine.keys() | theirs.keys()
        if not key.startswith(BLEND_IGNORED_PREFIXES) and (key not in mine or key not in theirs or mine[key] != theirs[key])
    )
    if differing:
        raise ValueError(
            f"--blend-preds 拒绝：{source.as_posix()} 的配置与当前配置在面板 / 币池 / 切分 / 窗口 / 种子上有 {len(differing)} 个键不一致："
            + "、".join(f"{key}（源 {theirs.get(key)!r} → 当前 {mine.get(key)!r}）" for key in differing)
        )


def load_reused_groups(
    world: World, params: AiParams, source: Path, *, smoke: bool, alt: bool = False
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """第二道闸（阶段十四-G2，组级预测复用）：一次运行的样本外预测已经按集成组落盘（``predictions_g1.parquet`` …），
    复用时直接取各组的**原始等权平均预测**，跳过逐种子训练与 ``ensemble_predictions`` 聚合。

    前置条件：当前配置的 ``run.ensemble_groups`` 与源汇总 ``summary["ensemble"]["groups"]`` 逐组逐种子一致（组代号 ``g1 / g2 …``
    按同一顺序），源 ``model.kind`` 与 ``model.params`` 与当前一致（已在 :func:`check_reuse_config` 的六段里逐键核对）；每个组的预测文件
    完整——行数等于当前样本外币种窗口数，决策时点、合约顺序、折号、真实标签与当前样本表逐一相同，预测与波动全部有限；源汇总里
    每组带完整的集成员折训练诊断。任何一项不符立即报错拒绝。返回 ``({组代号: {rows, pred, fold_ids, training, member_folds, source}},
    登记信息)``，结构与 :func:`seed_predictions` + :func:`ensemble_predictions` 的产物同构。

    ``alt`` 为真（阶段二十二 P1 的 ``--reuse-alt``）时读并行选轮检查点的 ``predictions_alt_<组>.parquet``（其余校验相同），登记信息另带 ``alt``。
    源是融合运行时（汇总带 ``blend``，阶段二十三 Track 2）：成员登记是两个源的成员各带自己的源运行名，按 ``blend.sources`` 的两个源 × 组内种子
    逐键核对（:func:`src.indep_ai.blend.blend_members`），其余校验相同——Track 2 的零重训叠加格（D 路径 / 1,000 U 受限 / Regime 叠加）从这里读融合预测。
    """
    path = source / "summary.json"
    if not path.exists():
        raise ValueError(f"--reuse-preds 拒绝：{source} 里没有 summary.json，无法核对预测的来源与逐折训练诊断")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke") != smoke:
        kind = "冒烟" if smoke else "正式"
        raise ValueError(f"--reuse-preds 拒绝：{path.name} 来自另一类运行（冒烟标记 {summary.get('smoke')!r}），不能用于本次{kind}运行")
    _check_reuse_panel(world, summary, source)  # 阶段二十三：源运行读过的 Batch 2 面板必须仍是当前这一份
    ensemble = summary.get("ensemble") or {}
    groups = ensemble.get("groups") or []
    if params.ensemble_groups is None:
        raise ValueError("--reuse-preds 的组级复用只支持声明了 run.ensemble_groups 的配置（单模型运行没有 predictions_g<组>.parquet）")
    if [tuple(int(s) for s in group["seeds"]) for group in groups] != [tuple(group) for group in params.ensemble_groups]:
        raise ValueError(
            f"--reuse-preds 拒绝：{source.as_posix()} 的集成分组与当前配置的 run.ensemble_groups 不一致："
            f"源 {[group['seeds'] for group in groups]} vs 当前 {[list(group) for group in params.ensemble_groups]}"
        )
    table = world.table
    tests = [split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    stamps = [table.start + int(hour) * HOUR for hour in table.hour_idx[rows]]
    names = [table.symbols[j] for j in table.symbol_idx[rows]]
    truth = table.y[rows]
    keys = pl.DataFrame(
        {"timestamp": pl.Series(stamps, dtype=pl.Datetime("ms", "UTC")), "symbol": names, "fold": fold_ids, "_order": np.arange(rows.size, dtype=np.int64)}
    )
    out: dict[str, dict[str, Any]] = {}
    prefix = "predictions_alt_" if alt else "predictions_"
    for rep in params.repetitions:
        path = source / f"{prefix}{rep}.parquet"
        if not path.exists():
            raise ValueError(f"--reuse-preds 拒绝：{source.as_posix()} 里缺少 {path.name}")
        try:
            frame = pl.read_parquet(path, columns=list(PREDICTION_COLUMNS))
        except Exception as error:  # noqa: BLE001 - 任何读取失败都按「文件不完整」拒绝
            raise ValueError(f"--reuse-preds 拒绝：{path.name} 读不出预期的列 {list(PREDICTION_COLUMNS)}") from error
        problems: list[str] = []
        if frame.height != rows.size:
            problems.append(f"行数 {frame.height:,} ≠ 当前样本外币种窗口数 {rows.size:,}")
            aligned = None
        else:
            # 组级预测文件按 (折号, 时点, 合约) 升序落盘，与样本表的币池成员顺序不同：按键对齐回样本表行序，并断言无缺、无重
            aligned = keys.join(frame, on=["timestamp", "symbol", "fold"], how="left").sort("_order")
            aligned = aligned.drop("_order")
            if aligned.height != rows.size or aligned["y_hat"].null_count() or aligned["sigma_day"].null_count():
                problems.append("预测主键（折号, 时点, 合约）与当前样本表不一致：有缺失或重复")
            else:
                saved_truth = aligned["y_true"].to_numpy().astype(np.float64)
                if not bool(((saved_truth == truth) | (np.isnan(saved_truth) & np.isnan(truth))).all()):
                    problems.append("真实标签与当前面板算出的标签不一致（面板或标签口径变过）")
                pred = aligned["y_hat"].to_numpy().astype(np.float64)
                sigma = aligned["sigma_day"].to_numpy().astype(np.float64)
                problems += [f"{name} 有 {int((~np.isfinite(values)).sum()):,} 个非有限值" for name, values in (("y_hat", pred), ("sigma_day", sigma)) if not np.isfinite(values).all()]
        block = (summary.get("runs") or {}).get(rep) or {}
        training, members = block.get("training") or {}, (block.get("training") or {}).get("members")
        blend = summary.get("blend") or None
        multi_horizon = summary.get("multi_horizon") or None
        if multi_horizon is not None:  # 阶段二十八 Track 1：多周期加权融合格落盘的组级预测（口径 K28-2）：成员登记是全部源的成员各带源运行名
            sides = multi_horizon.get("sources") or []
            wanted = sorted(
                f"{key}（{item.get('run_id')}）" for item in sides for key in ((item.get("member_keys") or {}).get(rep) or [])
            )
            if multi_horizon.get("mode") != mh.WEIGHTED or len(sides) < 2 or not wanted or not isinstance(members, dict) or sorted(members) != wanted:
                problems.append("源汇总里没有完整的集成员折训练诊断（多周期融合应为全部源的成员各带源运行名）")
        elif blend is not None:
            # 阶段二十三 Track 2：融合运行的成员登记是两个源的成员各带自己的源运行名（blend.blend_members：「<种子>（<源运行名>）」，
            # 共 2 × 组内种子数个）——按汇总登记的两个源逐键核对，不多不少
            sides = [str(item.get("run_id")) for item in blend.get("sources") or []]
            wanted = sorted(f"{seed}（{run_id}）" for run_id in sides for seed in params.ensemble_groups[params.repetitions.index(rep)])
            if blend.get("mode") != bld.BLEND_MODE or len(sides) != 2 or not isinstance(members, dict) or sorted(members) != wanted:
                problems.append("源汇总里没有完整的集成员折训练诊断（融合运行应为两个源的成员各带源运行名）")
        elif not isinstance(members, dict) or len(members) != len(params.ensemble_groups[params.repetitions.index(rep)]):
            problems.append("源汇总里没有完整的集成员折训练诊断")
        if problems:
            raise ValueError(f"--reuse-preds 拒绝：{path.name} 未通过完整性校验：" + "；".join(problems))
        assert aligned is not None
        pred = aligned["y_hat"].to_numpy().astype(np.float64)
        group_entry = next((item for item in groups if str(item.get("id")) == rep), groups[params.repetitions.index(rep)])
        out[rep] = {
            "rows": rows, "pred": pred, "fold_ids": fold_ids, "training": training.get("folds") or [],
            "member_folds": members or {}, "source": reuse_source_text(source),
            "member_info": [
                {
                    "seed": int(item["seed"]), "source": item.get("source") or reuse_source_text(source),
                    "n_predictions": item.get("n_predictions"), "rank_ic": item.get("rank_ic"),
                }
                for item in group_entry.get("members", [])
            ],
        }
    info = {
        "dir": reuse_source_text(source), "run_id": summary.get("run_id"), "created_at": summary.get("created_at"),
        "n_predictions_per_seed": int(rows.size), "n_predictions_per_group": int(rows.size),
        "config_sections": list(REUSE_SECTIONS), "granularity": "ensemble_group",
        **_reuse_labels(params, source),
    }
    if alt:
        info["alt"] = True
        info["dir"] = reuse_source_text(source) + "（predictions_alt_<组>.parquet，并行选轮检查点）"
    return out, info


def load_reused_members(
    world: World, params: AiParams, source_seeds: Sequence[tuple[Path, tuple[int, ...]]], *, smoke: bool
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """第二道闸（可以多源）：对每个 ``(源目录, 该目录的种子)`` 各过一遍 :func:`load_reused_predictions`，合成 ``{seed: 预测}``。

    多个源目录的种子不得重复（同一个种子在两处都有预测时无法判断该用哪一份，直接拒绝），取并集后必须恰好覆盖当前配置的
    ``run.seeds``——``--reuse-preds`` 不做部分复用。单个源目录的登记信息与原来相同；多个源目录时 ``dir`` / ``run_id`` 用
    ``; `` / `` + `` 连起来，另带逐源的 ``sources``。
    """
    members: dict[int, dict[str, Any]] = {}
    infos: list[dict[str, Any]] = []
    for source, seeds in source_seeds:
        part, info = load_reused_predictions(world, dataclasses.replace(params, seeds=tuple(seeds)), source, smoke=smoke)
        for seed, item in part.items():
            if seed in members:
                raise ValueError(f"--reuse-preds 拒绝：种子 {seed} 在多个源目录里都有预测（{members[seed]['source']} 与 {source.as_posix()}）")
            members[seed] = item
        infos.append(info)
    missing = [seed for seed in params.seeds if seed not in members]
    if missing:
        raise ValueError(f"--reuse-preds 拒绝：种子 {missing} 的预测不在任何源目录里（--reuse-preds 不做部分复用）")
    if len(infos) == 1:
        return members, infos[0]
    return members, {
        "dir": "; ".join(str(info["dir"]) for info in infos), "run_id": " + ".join(str(info["run_id"]) for info in infos),
        "created_at": max(str(info["created_at"]) for info in infos), "n_predictions_per_seed": infos[0]["n_predictions_per_seed"],
        "config_sections": list(REUSE_SECTIONS),
        "sources": [{key: info[key] for key in ("dir", "run_id", "created_at")} for info in infos],
        "mode": REUSE_MODE, "train_config": [info["train_config"] for info in infos],  # 每个源目录各自的训练配置
        "eval_config": infos[0]["eval_config"],
        "execution_differences": {str(info["run_id"]): info["execution_differences"] for info in infos},
    }


# --------------------------------------------------------------------------------------
# 阶段二十一 P0：--workers 多进程种子并行（docs/PHASE21_REGISTER.md 第 4 节；训练数学与随机数序列不变）
# --------------------------------------------------------------------------------------
class _WorkerConsole(Console):
    """子进程的输出对象：与 :func:`src.indep_ai.report.make_console` 同样的设置（输出被重定向时按 220 列排版），标准输出改成行缓冲，
    每行带 ``worker<序号>:`` 前缀——几个子进程的逐折进度交错落到同一个日志时仍能分辨。"""

    def __init__(self, index: int) -> None:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="replace", line_buffering=True)
        super().__init__()
        if not self.is_terminal:
            self.width = 220
        self._index = index

    def print(self, *objects: Any, **kwargs: Any) -> None:
        super().print(f"worker{self._index}:", *objects, sep="", **kwargs)


def seed_slices(seeds: Sequence[int], workers: int) -> tuple[tuple[int, ...], ...]:
    """把 ``run.seeds`` 按原顺序切成连续的若干段（每段交给一个子进程）：段数 = ``min(workers, 种子数)``，各段长度相差不超过 1、
    长的在前（9 个种子、3 个进程 = 每段 3 个，恰好对应 3 个集成组）。"""
    count = max(1, min(int(workers), len(seeds)))
    size, extra = divmod(len(seeds), count)
    out, start = [], 0
    for index in range(count):
        stop = start + size + (1 if index < extra else 0)
        out.append(tuple(seeds[start:stop]))
        start = stop
    return tuple(out)


def _seed_worker(job: dict[str, Any]) -> dict[Any, dict[str, Any]]:
    """子进程入口：按主进程同样的方式解析配置、只读重建 ``world``，再对分到的种子调用与单进程循环**同一个**函数，返回 ``{种子: 结果}``
    （``kind == "blend"`` 时键是 ``(子模型, 种子)``）。种子、确定性算法与 cuBLAS 工作区都在逐折训练函数内部按 (种子, 折) 设置，主进程没有
    需要在子进程复现的全局状态；``run.fold_cache`` 开启时完成标记写进同一个 ``fold_cache`` 目录，各子进程的 (种子, 折) 互不重叠。"""
    cfg, run_id, smoke = job["cfg"], job["run_id"], bool(job["smoke"])
    params = load_params(cfg, run_id=run_id)
    if smoke:  # 与主进程同一步：合成面板的短日历（运行名 smoke_<模型> 由主进程传来，原样沿用）
        params = smoke_params(params)
    params = dataclasses.replace(params, run_id=run_id)
    out_dir = None if not job["save"] else params.output_dir / params.run_id
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    con = _WorkerConsole(int(job["index"]))
    read_only, flat_windows = bool(job["read_only"]), tuple(job["flat_windows"])
    con.print(f"      读取面板并构造样本（worker {job['index']}：种子 {list(job['seeds'])}）...")
    world = with_label_horizon(build_world(params, smoke=smoke), params)
    out: dict[Any, dict[str, Any]] = {}
    fingerprints = job.get("fingerprints") or {}  # 修订 01 Part B P0-1：主进程算好的一次性输入指纹（按模型种类），子进程只沿用、不重算
    if job["kind"] == "blend":
        for kind in BLEND_MEMBERS:
            sub = dataclasses.replace(params, model_kind=kind, model_params=getattr(params.model_params, kind))
            for seed in job["seeds"]:
                out[(kind, seed)] = seed_predictions(
                    world, sub, seed, con=con, out_dir=out_dir, telemetry=read_only, importance=params.feature_importance, fingerprint=fingerprints.get(kind),
                )
        return out
    aux_labels = None
    if params.model_kind in (mlp.MLP_MULTITASK, TCN_DUAL, csa.CS_ATTN, *P32_MODEL_KINDS):  # 辅助标签与种子无关：与主进程一样一次算好、全部种子共用（逐位相同）
        aux_labels = forward_aux_labels(world.dense, world.table.symbol_idx, world.table.hour_idx, window=params.window.hold_hours)
    for seed in job["seeds"]:
        if job["kind"] == "single":
            out[seed] = run_seed(
                world, params, seed, con=con, out_dir=out_dir, telemetry=read_only, read_only=read_only, flat_windows=flat_windows,
                importance=params.feature_importance, aux_labels=aux_labels, fingerprint=fingerprints.get(params.model_kind),
            )
        else:
            out[seed] = seed_predictions(
                world, params, seed, con=con, out_dir=out_dir, telemetry=read_only, importance=params.feature_importance, aux_labels=aux_labels,
                fingerprint=fingerprints.get(params.model_kind),
            )
    return out


def parallel_seeds(
    cfg: dict[str, Any], params: AiParams, *, smoke: bool, workers: int, kind: str, save: bool = True, read_only: bool = False,
    flat_windows: Sequence[tuple[datetime, datetime]] = (), fingerprints: Mapping[str, str] | None = None,
) -> dict[Any, dict[str, Any]]:
    """阶段二十一 P0：把 ``run.seeds`` 按 :func:`seed_slices` 切段，交给 ``ProcessPoolExecutor``（显式 ``spawn``，Windows 兼容）并行训练，
    结果按原始种子顺序合并。``kind``：``"ensemble"`` = 集成成员的样本外预测、``"single"`` = 单模型路径的整场（训练 + 重放）、
    ``"blend"`` = 双树集成的逐种子子模型。任一子进程抛错时异常在主进程重新抛出；已写出的按折完成标记保留，原命令重跑即续跑。"""
    if kind not in ("ensemble", "single", "blend"):
        raise ValueError(f"kind 只能是 ensemble / single / blend，得到 {kind!r}")
    parts = seed_slices(params.seeds, workers)
    jobs = [
        {"cfg": cfg, "run_id": params.run_id, "smoke": smoke, "seeds": part, "kind": kind, "save": save, "read_only": read_only,
         "flat_windows": tuple(flat_windows), "index": index, "fingerprints": dict(fingerprints or {})}  # P0-1：一次性输入指纹随作业下发
        for index, part in enumerate(parts, 1)
    ]
    merged: dict[Any, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        for part in pool.map(_seed_worker, jobs):
            merged.update(part)
    if kind == "blend":
        return {(member, seed): merged[(member, seed)] for member in BLEND_MEMBERS for seed in params.seeds}
    return {seed: merged[seed] for seed in params.seeds}


def run_indep_ai(
    cfg: dict[str, Any], *, smoke: bool = False, save: bool = True, run_id: str | None = None, console: Console | None = None,
    write_report: bool = True, reuse_preds: str | Path | Sequence[str | Path] | None = None, read_only: bool = False,
    flat_windows: Sequence[tuple[datetime, datetime]] = (), workers: int = 1, reuse_alt: bool = False,
    blend_preds: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """跑一场 AI 模型实验（固定种子各 12 折；配置了 ``run.ensemble_groups`` 时另按组做原始预测等权集成，每个集成组一条账本）。
    冒烟只写 ``outputs/``；正式运行另把汇总写进 ``reports/indep_ai/<run_id>/``。

    ``reuse_preds`` 给出一个或多个源目录时先过两道闸（:func:`check_reuse_config` 六段配置逐键一致、:func:`load_reused_predictions`
    预测文件完整），通过后复用那里的样本外预测、跳过训练；多个源目录的种子取并集后必须恰好覆盖 ``run.seeds``。任何一项不符
    立即报错拒绝。``read_only`` 为真时另算只读诊断（持仓段按历史资金费负担分桶的归因、TCN 逐折训练损失），不改任何交易；
    ``flat_windows`` 给出时另做窗口内强制空仓的完整重放（只读附录，汇总里单列，正式账本与计分不变）。
    ``reuse_alt``（阶段二十二 P1 的 ``--reuse-alt``，命令行开关、不新增 YAML 键）为真时组级复用改读源目录的并行选轮检查点
    ``predictions_alt_<组>.parquet``（只支持单源组级复用；其余校验相同），汇总登记 ``reused_alt``。

    ``blend_preds``（阶段二十三 Track 2 的 ``--blend-preds DIR_A DIR_B``，命令行开关、不新增 YAML 键）恰好给出两个源目录时走异构预测级融合：
    两个源运行与当前配置在面板 / 币池 / 切分 / 窗口（Batch 2 特征组除外）/ 种子上逐键一致（:func:`check_blend_config`），各集成组的组级预测
    先经与 ``--reuse-preds`` 相同的完整性闸（:func:`load_reused_groups`），再在每个决策时点的截面上做 Z-score 50 / 50 融合
    (:mod:`src.indep_ai.blend`)，不训练；融合后的 ``predictions_<组>.parquet`` 随本场落盘，汇总登记 ``blend``。不与 ``--reuse-preds`` 同用。

    ``workers > 1``（阶段二十一 P0，命令行 ``--workers``）且有训练时（``--reuse-preds`` 复用预测、或只有 1 个种子时不生效）：把 ``run.seeds``
    按原顺序切成连续的若干段交给子进程并行（:func:`parallel_seeds`，口径见 docs/PHASE21_REGISTER.md 第 4 节），每段在子进程里只读重建
    ``world`` 后调用与单进程循环同一个函数，结果按原始种子顺序合并，再走原有的集成与回放；``workers == 1``（默认）走完全不变的单进程循环。
    不新增配置键，训练数学与随机数序列不变。
    """
    started = time.perf_counter()
    if int(workers) < 1:
        raise ValueError(f"workers 必须 >= 1，得到 {workers!r}")
    formal = load_params(cfg)
    if (phase := PHASE_RUN_ID.match(formal.run_name)) and int(phase.group(1)) >= 13 and formal.sealed_from != DEV_SEALED_FROM:
        raise ValueError(
            f"{formal.run_name} 是 Phase 13+ 的运行：data 段必须显式声明 sealed_from = {DEV_SEALED_FROM.isoformat()}"
            "（开发验证池的右端之外是封存盲测集；AGENTS.md 第 6.3 节）"
        )
    params = smoke_params(formal) if smoke else load_params(cfg, run_id=run_id)
    con = console or rp.make_console()
    sources = resolve_sources(reuse_preds)
    if sources and formal.model_kind == tr.BLEND:
        raise ValueError("--reuse-preds 不支持 lgbm_catboost_blend：双树集成的成员预测不落盘，没有可复用的样本外预测文件")
    blend_sources = resolve_sources(blend_preds) if blend_preds else []  # 阶段二十三 Track 2：缺省不走融合
    if blend_sources:
        if len(blend_sources) != 2:
            raise ValueError(f"--blend-preds 恰好给出两个源目录（左 A / 右 B），得到 {len(blend_sources)} 个")
        if sources:
            raise ValueError("--blend-preds 不与 --reuse-preds 同时使用")
        if formal.ensemble_groups is None:
            raise ValueError("--blend-preds 只支持声明了 run.ensemble_groups 的配置（融合的是组级预测 predictions_<组>.parquet）")
    for source in blend_sources:
        check_blend_config(formal, source, smoke=smoke)
        con.print(f"      --blend-preds：面板 / 币池 / 切分 / 窗口 / 种子与 {source.as_posix()} 逐键一致（模型与 Batch 2 特征组允许不同）")
    verified_manifest = verify_reuse_manifest(formal, Path.cwd())
    if verified_manifest:
        con.print(
            f"      run.reuse_manifest：{verified_manifest['n_files']} 个文件的 SHA-256 与登记一致（{verified_manifest['dir']}）"
        )
    for source in sources:
        check_reuse_config(formal, source, seeds_may_differ=len(sources) > 1, smoke=smoke)
        con.print(f"      --reuse-preds：data / universe / folds / window / model / seeds 六段配置与 {source.as_posix()} 逐键一致")
    con.print(f"[1/4] 读取面板、刷新月度币池并构造全部候选样本（{params.model_label}，{params.run_id}）...")
    if not sources and params.rules.phase23 and params.cost_aware is not None and params.cost_aware.enabled:
        raise ValueError(
            "trading.regime_scale_mode 不与成本感知交易项（model.params.cost_aware 的 λ_f / λ_g > 0）同时使用：Regime 系数只在回放里生效，"
            "不进训练内的可导账本（零重训格与 --reuse-preds 复用预测的评估不受此限）"
        )
    world = build_world(params, smoke=smoke)
    world = with_label_horizon(world, params)  # 阶段十八 P1：H 小时主标签（全关时原样返回）
    inventory = sample_inventory(
        world.table, world.universe, world.folds, params.window, params.universe.top_n, train=world.train
    )
    con.print(
        f"      {world.info['n_rows']:,} 行 / {world.info['n_symbols']} 个合约，{world.table.n:,} 个候选样本"
        f"（{world.info['build_seconds']:.1f} 秒）；样本外币种窗口 {inventory['totals']['test']['n_windows']:,}"
    )
    reused: dict[int, dict[str, Any]] = {}
    provenance = None
    reused_groups: dict[str, dict[str, Any]] = {}
    if sources:  # 每个源目录的种子取自它自己的配置快照（上面已逐键核对），并集必须恰好覆盖当前配置的 run.seeds
        if formal.ensemble_groups is not None and len(sources) == 1:
            source = sources[0]
            source_ensemble = json.loads((source / "summary.json").read_text(encoding="utf-8")).get("ensemble")
            prefix = "predictions_alt_" if reuse_alt else "predictions_"
            if reuse_alt and not (source_ensemble and all((source / f"{prefix}{rep}.parquet").exists() for rep in formal.repetitions)):
                raise ValueError(f"--reuse-alt 拒绝：{source.as_posix()} 里没有完整的 {prefix}<组>.parquet（源运行必须开了并行选轮并落盘组级预测）")
            if source_ensemble and all((source / f"{prefix}{rep}.parquet").exists() for rep in formal.repetitions):
                # 阶段十四-G2：组级预测复用（源运行只落盘了每组的等权平均预测，没有逐种子文件）——六段配置已逐键一致
                reused_groups, provenance = load_reused_groups(world, params, source, smoke=smoke, alt=reuse_alt)
            else:
                reused, provenance = load_reused_members(
                    world, params, [(source, check_reuse_config(formal, source, seeds_may_differ=False, smoke=smoke))], smoke=smoke
                )
        else:
            reused, provenance = load_reused_members(
                world, params,
                [(source, check_reuse_config(formal, source, seeds_may_differ=len(sources) > 1, smoke=smoke)) for source in sources], smoke=smoke,
            )
    blend_groups: list[tuple[Path, dict[str, dict[str, Any]], dict[str, Any]]] = []
    if blend_sources:  # 阶段二十三 Track 2：两个源运行各自的组级预测（与 --reuse-preds 同一道完整性闸：行数、决策时点、合约、折号、真实标签逐一对齐当前样本表）
        for source in blend_sources:
            groups, info = load_reused_groups(world, params, source, smoke=smoke, alt=reuse_alt)
            prefix = "predictions_alt_" if reuse_alt else "predictions_"  # 登记第 3.4 节「附双源路径与 SHA-256 校验」：读到的每个组级预测文件的摘要随本场汇总登记
            info["prediction_sha256"] = {group: sha256_file(source / f"{prefix}{group}.parquet") for group in groups}
            blend_groups.append((source, groups, info))
    if reused_groups:
        where = "、".join(source.as_posix() for source in sources)
        con.print(f"[2/4] 复用 {where} 已校验的组级样本外预测（{len(reused_groups)} 个集成组，跳过训练）...")
    elif blend_groups:
        con.print(
            f"[2/4] 异构预测级融合：{blend_groups[0][2]['dir']} + {blend_groups[1][2]['dir']} 的组级预测"
            f"（{len(blend_groups[0][1])} 个集成组，不训练）..."
        )
    elif reused:
        where = "、".join(source.as_posix() for source in sources)
        con.print(f"[2/4] 复用 {where} 已校验的样本外预测（{len(params.seeds)} 个种子，跳过训练）...")
    else:
        con.print(f"[2/4] {len(world.folds)} 折滚动训练 × {len(params.seeds)} 个种子 ...")
    out_dir = None
    if save:
        out_dir = params.output_dir / params.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
    aux_labels = None
    if params.model_kind in (mlp.MLP_MULTITASK, TCN_DUAL, csa.CS_ATTN, *P32_MODEL_KINDS) and not reused_groups and not reused and not blend_groups:  # 辅助标签与种子无关：一次算好，全部种子共用（逐位相同）
        aux_labels = forward_aux_labels(world.dense, world.table.symbol_idx, world.table.hour_idx, window=params.window.hold_hours)
    parallel = int(workers) > 1 and not sources and not blend_groups and len(params.seeds) > 1  # 阶段二十一 P0：多进程种子并行只在有训练时生效（复用 / 融合没有训练）
    if int(workers) > 1 and not parallel:
        con.print(f"      --workers {workers} 不生效（复用预测或只有 1 个种子，没有可并行的训练），按单进程顺序执行")
    if parallel:
        parts = seed_slices(params.seeds, workers)
        con.print(
            f"      --workers {workers}：按种子切成 {len(parts)} 段 {[list(part) for part in parts]}，每段一个子进程"
            "（只读重建样本后训练；结果按原始种子顺序合并）"
        )
    runs: dict[str, Any] = {}
    # 修订 01 Part B P0-1：一次运行只在这里算一次输入指纹（按模型种类；没有训练、没开折缓存或冒烟时不算），透传给全部种子 / 折 / 子进程，
    # 集成组装前再强断言全部成员的 fold_cache.fingerprint 严格一致——源码在运行中途被改动也不会拼出混合指纹的集成
    fingerprints: dict[str, str] = {}
    if save and getattr(params, "fold_cache", False) and not params.run_id.startswith("smoke_") and not sources and not reused_groups and not blend_groups:
        kinds = BLEND_MEMBERS if params.model_kind == tr.BLEND else (params.model_kind,)
        for kind in kinds:
            sub = params if kind == params.model_kind else dataclasses.replace(params, model_kind=kind, model_params=getattr(params.model_params, kind))
            fingerprints[kind] = world_fingerprint(world, sub, flags=(read_only, params.feature_importance))  # 二次返工 V2-P0-1：flags 必须按关键字给（旧写法多传一个位置参数，开缓存的新训练在首折前 TypeError）
        con.print(f"      输入指纹一次性锁定：{ {kind: value[:8] for kind, value in fingerprints.items()} }（全部种子 / 折沿用）")
    if params.ensemble_groups is None:
        runs = (
            {
                str(seed): run for seed, run in parallel_seeds(
                    cfg, params, smoke=smoke, workers=workers, kind="single", save=save, read_only=read_only, flat_windows=flat_windows,
                    fingerprints=fingerprints,
                ).items()
            }
            if parallel
            else {
                str(seed): run_seed(
                    world, params, seed, con=con, out_dir=out_dir, reused=reused.get(seed), telemetry=read_only, read_only=read_only,
                    flat_windows=flat_windows, importance=params.feature_importance, aux_labels=aux_labels,
                    fingerprint=fingerprints.get(params.model_kind),
                )
                for seed in params.seeds
            }
        )
        assert_all_seed_fingerprints({int(seed): run for seed, run in runs.items()}, params.seeds, kind=params.model_kind, fingerprints=fingerprints)
    elif blend_groups:  # 阶段二十三 Track 2：两个源运行同一集成组的组级预测 → 截面 Z-score 50 / 50 融合，每组一条账本
        left_source, left_groups, left_info = blend_groups[0]
        right_source, right_groups, right_info = blend_groups[1]
        for rep in params.repetitions:
            blended = bld.blend_members(
                left_groups[rep], right_groups[rep], world.table.hour_idx, left_label=str(left_info["run_id"]), right_label=str(right_info["run_id"])
            )
            runs[rep] = evaluate_predictions(world, params, blended, read_only=read_only, flat_windows=flat_windows)
            runs[rep]["members"] = [
                *({**item, "side": "A", "source": item.get("source") or left_info["dir"]} for item in left_groups[rep]["member_info"]),
                *({**item, "side": "B", "source": item.get("source") or right_info["dir"]} for item in right_groups[rep]["member_info"]),
            ]
            runs[rep]["blend"] = blended["blend"]
            con.print(
                f"      集成组 {rep}：{left_info['run_id']} + {right_info['run_id']} 的组级预测在每个决策时点的截面上各做 Z-score 后 "
                f"{bld.BLEND_WEIGHT_A:.0%} + {1.0 - bld.BLEND_WEIGHT_A:.0%} 融合（{blended['rows'].size:,} 行保留，"
                f"{blended['blend']['n_skipped_few_members']} 个时点成员不足、{blended['blend']['n_skipped_flat']} 个时点截面退化）→ 一条账本"
            )
    elif params.model_kind == tr.BLEND:  # 阶段十三-A：两个子模型各按种子取齐样本外预测，逐组各自等权平均、去均值后 50% + 50% 合成
        members: dict[tuple[str, int], dict[str, Any]] = (
            parallel_seeds(cfg, params, smoke=smoke, workers=workers, kind="blend", save=save, read_only=read_only, fingerprints=fingerprints) if parallel else {}
        )
        if not parallel:
            for kind in BLEND_MEMBERS:
                sub = dataclasses.replace(params, model_kind=kind, model_params=getattr(params.model_params, kind))
                con.print(f"      {MODEL_LABELS[kind]}：{len(params.seeds)} 个种子 × {len(world.folds)} 折 ...")
                for seed in params.seeds:
                    members[(kind, seed)] = seed_predictions(
                        world, sub, seed, con=con, out_dir=out_dir, telemetry=read_only, importance=params.feature_importance, fingerprint=fingerprints.get(kind),
                    )
        for kind in BLEND_MEMBERS:  # 二次返工 V2-P0-1：每个子模型的全部种子先做一次全局断言（不逐个 3 种子小组放行）
            assert_all_seed_fingerprints({seed: members[(kind, seed)] for seed in params.seeds}, params.seeds, kind=kind, fingerprints=fingerprints)
        for rep, group in zip(params.repetitions, params.ensemble_groups, strict=True):
            for kind in BLEND_MEMBERS:  # 修订 01 Part B P0-1：每个子模型的成员指纹都必须一致
                assert_member_fingerprints({seed: members[(kind, seed)] for seed in group}, group, what=f"集成组 {rep}（{kind}）")
            averaged = {kind: ensemble_predictions(world.table, [members[(kind, seed)] for seed in group], seeds=group) for kind in BLEND_MEMBERS}
            blend = blend_predictions(world.table, averaged[tr.LGBM], averaged[tr.CATBOOST])
            runs[rep] = evaluate_predictions(world, params, blend, read_only=read_only, flat_windows=flat_windows)
            runs[rep]["members"] = [
                {
                    "seed": seed, "model": kind, "source": members[(kind, seed)]["source"],
                    "n_predictions": int(np.asarray(members[(kind, seed)]["rows"]).size), "rank_ic": _member_rank_ic(world.table, members[(kind, seed)]),
                    # 与单模型路径同一写法：只有开了折缓存才登记（关闭时摘要与返工前逐字节相同）
                    **({"fold_cache": members[(kind, seed)]["fold_cache"]} if members[(kind, seed)].get("fold_cache") is not None else {}),
                }
                for kind in BLEND_MEMBERS for seed in group
            ]
            con.print(
                f"      集成组 {rep}：LightGBM 与 CatBoost 各自把种子 {list(group)} 的原始预测等权平均后在决策时点内去均值，"
                f"再按 {BLEND_WEIGHT:.0%} + {1.0 - BLEND_WEIGHT:.0%} 合成（{blend['rows'].size:,} 行，主键逐条一致）→ 一条账本"
            )
    elif reused_groups:  # 阶段十四-G2：组级样本外预测直接复用，跳过逐种子训练与等权平均（每组一条账本）
        for rep in params.repetitions:
            ensemble = reused_groups[rep]
            runs[rep] = evaluate_predictions(world, params, ensemble, read_only=read_only, flat_windows=flat_windows)
            runs[rep]["members"] = [
                {
                    "seed": int(item["seed"]), "source": item.get("source"), "n_predictions": int(item.get("n_predictions") or np.asarray(ensemble["rows"]).size),
                    "rank_ic": item.get("rank_ic"),
                }
                for item in ensemble["member_info"]
            ]
            con.print(f"      集成组 {rep}：复用组级等权平均预测（{ensemble['rows'].size:,} 行）→ 一条账本")
    else:  # 阶段十一：先取齐每个成员种子的样本外预测，再逐组做原始预测等权平均（主键校验不过就报错，不会带着错位的预测往下走）
        members = (
            parallel_seeds(cfg, params, smoke=smoke, workers=workers, kind="ensemble", save=save, read_only=read_only, fingerprints=fingerprints)
            if parallel
            else {
                seed: seed_predictions(world, params, seed, con=con, out_dir=out_dir, reused=reused.get(seed), telemetry=read_only,
                                       importance=params.feature_importance, aux_labels=aux_labels, fingerprint=fingerprints.get(params.model_kind))
                for seed in params.seeds
            }
        )
        assert_all_seed_fingerprints(members, params.seeds, kind=params.model_kind, fingerprints=fingerprints)  # 二次返工 V2-P0-1：全部种子一次全局断言 + 等于锁定指纹
        for rep, group in zip(params.repetitions, params.ensemble_groups, strict=True):
            assert_member_fingerprints(members, group, what=f"集成组 {rep}")  # 修订 01 Part B P0-1：成员指纹不一致直接 RuntimeError
            ensemble = ensemble_predictions(world.table, [members[seed] for seed in group], seeds=group)
            runs[rep] = evaluate_predictions(world, params, ensemble, read_only=read_only, flat_windows=flat_windows)
            if ensemble.get("squeeze_prob") is not None:  # 阶段三十二 Track 2：组级等权平均的挤空概率随账本落盘（squeeze_probs_<组>.parquet）
                runs[rep]["squeeze_prob"], runs[rep]["squeeze_prob_alt"] = ensemble["squeeze_prob"], ensemble.get("squeeze_prob_alt")
            if all(members[seed].get("pred_alt") is not None for seed in group):  # 阶段十九 P1-B：并行选轮对照的集成组预测与重放
                alt_members = [{**members[seed], "pred": members[seed]["pred_alt"]} for seed in group]
                alt_ensemble = ensemble_predictions(world.table, alt_members, seeds=group)
                runs[rep]["cs_loss_alt"] = evaluate_predictions(world, params, alt_ensemble, read_only=read_only, flat_windows=flat_windows)
            runs[rep]["members"] = [
                {
                    "seed": seed, "source": members[seed]["source"], "n_predictions": int(np.asarray(members[seed]["rows"]).size),
                    "rank_ic": _member_rank_ic(world.table, members[seed]),
                    **({"fold_cache": members[seed]["fold_cache"]} if members[seed].get("fold_cache") is not None else {}),
                }
                for seed in group
            ]
            con.print(f"      集成组 {rep}：种子 {list(group)} 的原始预测等权平均（{ensemble['rows'].size:,} 行，主键逐条一致）→ 一条账本")
    con.print("[3/4] 汇总（中位重复单元 + 区间）...")
    summary = build_summary(params, world, inventory, runs, smoke=smoke, reused=provenance, read_only=read_only)
    if reuse_alt:
        summary["reused_alt"] = True
    if blend_groups:  # 阶段二十三 Track 2：融合的登记（模型一栏改标融合本身；kind 保留配置里的取值，供既有的读取路径使用）
        left_info, right_info = blend_groups[0][2], blend_groups[1][2]
        summary["blend"] = {
            "mode": bld.BLEND_MODE, "rule": bld.BLEND_RULE, "weight_a": bld.BLEND_WEIGHT_A,
            "min_members": bt.CS_ZSCORE_MIN_MEMBERS, "std_floor": bt.CS_ZSCORE_STD_FLOOR,
            "sources": [{"side": "A", **left_info}, {"side": "B", **right_info}],
            "groups": {rep: runs[rep]["blend"] for rep in params.repetitions},
        }
        summary["model"] = {
            **summary["model"], "label": "异构预测级融合（截面 Z-score 50 / 50）",
            "detail": f"A = {left_info['run_id']} + B = {right_info['run_id']}（零重训）",
        }
    if is_phase13(params):  # 阶段十三-A 的运行（含开关全关的对照组 P13_BASE）在抬头标阶段十三-A；十三-A2 的手术另标
        summary["stage"] = STAGE_P13A2 if is_phase13a2(params) else STAGE_P13
    elif summary.get("stage") != STAGE_P11 and (  # 阶段十一的运行（开关登记为关的对照臂 A0、只换种子 / 通道数的配对场）在报告抬头同样标阶段十一，不冒充阶段十的运行
        params.run_name.startswith("p11_") or any(key in cfg.get("trading", {}) for key in bt.PHASE11_TRADING_KEYS)
    ):
        summary["stage"] = STAGE_P11
    if not is_phase13(params) and (
        params.run_name.startswith("p12a_") or params.rules.signal_mode == bt.CS_ZSCORE
    ):  # 阶段十二-A 的运行在抬头标阶段十二-A
        summary["stage"] = STAGE_P12A
    if flat_windows:  # 只读附录：窗口内强制空仓的完整重放（窗口来自诊断命令行，单列在汇总里，不进任何计分）
        summary["flat_window_replay"] = {
            "windows": [(first.isoformat(), last.isoformat()) for first, last in flat_windows],
            "repetitions": {unit: runs[unit]["flat_window_replay"] for unit in params.repetitions},
        }
    if params.run_name.startswith("p14_"):  # 阶段十四-G2：抬头标阶段十四（只改标注，不改任何数值；旧运行名不走这里）
        summary["stage"] = STAGE_P14
    if params.run_name.startswith("p15_") or params.phase15:  # 阶段十五-B：抬头标阶段十五-B（只改标注；扩展特征等开关开启时也不标成十三）
        summary["stage"] = STAGE_P15
    if params.run_name.startswith("p16_"):  # 阶段十六：抬头标阶段十六（只改标注，不改任何数值）
        summary["stage"] = STAGE_P16
    if params.run_name.startswith("p17_"):  # 阶段十七-ENG：抬头标阶段十七（只改标注，不改任何数值）
        summary["stage"] = STAGE_P17
    if params.run_name.startswith("p18_") or params.rules.phase18:  # 阶段十八：抬头标阶段十八（只改标注，不改任何数值）
        summary["stage"] = STAGE_P18
    if params.run_name.startswith("p19_") or params.rules.phase19:  # 阶段十九：抬头标阶段十九（只改标注，不改任何数值）
        summary["stage"] = STAGE_P19
    if params.run_name.startswith("p20_") or params.rules.phase20:  # 阶段二十：抬头标阶段二十（只改标注，不改任何数值）
        summary["stage"] = STAGE_P20
    if params.run_name.startswith("p21_"):  # 阶段二十一：抬头标阶段二十一（只改标注，不改任何数值）
        summary["stage"] = STAGE_P21
    if params.run_name.startswith("p22_") or params.rules.phase22:  # 阶段二十二：抬头标阶段二十二（只改标注，不改任何数值）
        summary["stage"] = STAGE_P22
    if params.run_name.startswith("p23_") or params.phase23 or blend_groups:  # 阶段二十三：抬头标阶段二十三（只改标注，不改任何数值）
        summary["stage"] = STAGE_P23
    if params.run_name.startswith("p25_"):  # 阶段二十五：运行名前缀优先于开关标签（研发团队裁决，规格书 Step 0；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P25
    if params.run_name.startswith("p26_"):  # 阶段二十六：运行名前缀优先于开关标签（口径 K26-16；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P26
    if params.run_name.startswith("p27_"):  # 阶段二十七：运行名前缀优先于开关标签（口径 K27-14；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P27
    if params.run_name.startswith("p28_"):  # 阶段二十八：运行名前缀优先于开关标签（口径 K28-16；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P28
    if params.run_name.startswith("p29_"):  # 阶段二十九：运行名前缀优先于开关标签（口径 K29-22；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P29
    if params.run_name.startswith("p33_"):  # 阶段三十三：运行名前缀优先
        summary["stage"] = STAGE_P33
    if params.run_name.startswith("p30_"):  # 阶段三十：运行名前缀优先于开关标签（旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P30
    if params.run_name.startswith("p32_"):  # 阶段三十二：运行名前缀优先于开关标签（docs/PHASE32_REGISTER.md；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P32
    if params.run_name.startswith("p33_"):  # 阶段三十三：运行名前缀优先于开关标签（docs/PHASE33_REGISTER.md；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P33
    if params.run_name.startswith("p34_"):  # 阶段三十四：运行名前缀优先于开关标签（docs/PHASE34_REGISTER.md；旧运行名不走这里，不改任何数值）
        summary["stage"] = STAGE_P34
    if parallel:  # 阶段二十一 P0：登记本场训练实际使用的子进程数（只登记来源；单进程运行的汇总没有这个键，旧汇总逐字节不变）
        summary["workers"] = len(parts)
    summary["elapsed_sec"] = time.perf_counter() - started
    markdown = rp.summary_markdown(summary)
    for table in rp.rich_tables(rp.summary_sections(summary)):
        con.print(table)
    con.print("[4/4] 落盘 ...")
    if save:
        out_dir = save_outputs(params, world, summary, runs, cfg, markdown)
        if not smoke and write_report:
            write_summary_files(params.reports_dir / params.run_id, summary, markdown, cfg, params)
            con.print(f"      汇总已写入 {params.reports_dir / params.run_id}（随代码入库）；明细在 {out_dir}（不入库）")
    return summary


def _member_rank_ic(table: SampleTable, member: dict[str, Any]) -> float | None:
    """一个集成成员自己的样本外 RankIC（逐截面 Spearman 的均值；只读描述，用来对照集成后的 RankIC）。"""
    rank_ic = _diagnostics(table, member["rows"], member["pred"], member["fold_ids"])["global"]["rank_ic"]["mean_rank_ic"]
    return None if rank_ic is None or not np.isfinite(rank_ic) else float(rank_ic)


__all__ = [
    "AiParams", "BLEND_MEMBERS", "BLEND_WEIGHT", "CALIBRATION_KEYS", "CostParams", "GROUP_PREFIX", "INVENTORY_RUN_ID", "CS_ATTN", "FILM_CTX", "PHASE30_FOLD_KEYS", "DECAY_MODELS", "MLP_KINDS", "MODEL_KINDS", "MODEL_LABELS",
    "PHASE13A2_FOLD_KEYS", "PHASE13A2_UNIVERSE_KEYS", "PHASE13A2_WINDOW_KEYS", "PHASE13_DATA_KEYS", "PHASE13_DIAGNOSTIC_KEYS",
    "PHASE13_UNIVERSE_KEYS", "PHASE13_WINDOW_KEYS", "PHASE23_DATA_KEYS", "PHASE23_WINDOW_KEY", "PHASE25_UNIVERSE_KEYS", "PHASE29_DATA_KEYS", "PHASE_RUN_ID",
    "PREDICTION_COLUMNS", "REPORT_FILES",
    "REUSE_SECTIONS", "RUN_KEYS", "SEEDS",
    "SMOKE_OOS_END", "SMOKE_OOS_START", "SMOKE_PANEL", "SMOKE_START", "STAGE_P10", "STAGE_P11", "STAGE_P12A", "STAGE_P13", "STAGE_P13A2", "STAGE_P19", "STAGE_P20",
    "STAGE_P21", "STAGE_P22", "STAGE_P23", "STAGE_P25", "STAGE_P26", "STAGE_P27", "STAGE_P28", "STAGE_P29", "STAGE_P30", "STAGE_P32", "ASYM_LS", "TCN_CA", "P32_MODEL_KINDS",
    "TIER_WEIGHT_KEYS", "WEIGHTED_MODELS",
    "World", "aggregate", "blend_predictions", "build_summary", "build_world", "check_reuse_config", "ensemble_predictions",
    "evaluate_predictions", "fit_fold", "fold_section",
    "is_phase13", "is_phase13a2",
    "REUSE_MANIFEST_KEYS", "STAGE_P14", "calibrate_fold_betas", "calibration_cutoff", "calibration_for",
    "check_blend_config", "load_params", "load_regime", "load_reused_groups", "load_reused_members", "load_reused_predictions", "median_seed", "prediction_keys",
    "resolve_existing", "resolve_sources", "resolved_switch_sections", "run_indep_ai", "run_sample_inventory", "run_seed", "save_outputs",
    "seed_predictions", "seed_slices", "parallel_seeds", "with_batch2",
    "sha256_file", "smoke_params", "snapshot", "strip_phase13_keys", "tier_weights", "time_decay_weights", "time_decay_summary", "film_ctx_summary", "verify_reuse_manifest",
    "window_info", "write_summary_files",
]