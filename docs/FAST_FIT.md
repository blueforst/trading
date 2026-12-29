# Phase 30 成本感知训练提速验证

本补丁基于 blueforst/trading 的 `feat/p30-arch-v3-adaptation-exec`，提交 `a8e96d6b17cfc89613d18e259445b4c04560817b`。默认关闭。仅对合成数据做过 CPU 验证，尚未在原机 RTX 3060 的三进程环境或真实开发窗验收。没有触发正式训练或读取封存行情。

## 依据

在两份 Phase 30 的 summary.json 中，对 21 折 × 9 个种子的每个拟合，累加实际训练轮数乘以分块数，再乘以六个交易时点。结果不含验证选轮与训练后的评估。

| 配置 | 原机总耗时 | 训练分块回放次数 | 最后 7 折占各次拟合累计秒数 |
| --- | ---: | ---: | ---: |
| p30_mlp_adapt | 24,658 秒 | 778,074 | 50.7% |
| p30_mlp_film_ctx | 30,025 秒 | 813,450 | 55.5% |

三进程的拟合时间会重叠，最后一列只表示计算量的分布。原机抽样利用率出自 `docs/PHASE30_REGISTER.md`。另在单线程 CPU 的 30 合约合成 FiLM 第 2 折用 cProfile 测得，fit_fold 用时 3.119 秒，其中 48 次 run_backtest 合计 2.248 秒。此占比受性能分析工具和样本影响。

## 改动

- 每小时照常处理持仓和挂单。对空仓且没有挂单的历史合约，在下一次决策前和块末按截至当时的最后有效 K 线更新价格与缺线计数。涉及资金的运算保留原字典顺序。
- 在没有 ADV 硬帽时批量计算基础权重。交易成本计算只取当前块所需的历史下标，并将跨块带入持仓的逐个数组运算合并。
- 仅通过 `fit_predict_cost_aware` 和训练内选轮传入加速参数。独立评估仍用原回放。训练回放含离散撮合、外部决策钩子、敞口追踪或事后观测时保留原逐小时路径。新旧模式的折缓存指纹分开。
- 保留六个交易时点、成交与资金费规则、训练目标、折划分和种子。只验证了表中的两种模型。

## 使用方法

先在独立工作树应用补丁。训练指纹包括源码，即使默认关闭，直接修改正在续跑的工作树也可能使旧折缓存失效。示例采用 PowerShell，假设补丁在原仓库根目录。

```powershell
$patch = (Resolve-Path .\trading-fast-fit.patch).Path
git worktree add --detach ..\trading-fast-fit a8e96d6b17cfc89613d18e259445b4c04560817b
Set-Location ..\trading-fast-fit
git apply --check $patch
git apply $patch
uv run --extra indep_ai python -m pytest -q tests/test_fast_fit_replay.py tests/test_anti_leakage.py
uv run --extra indep_ai python scripts/benchmark_fast_fit.py --smoke-test --device cuda --rounds 6
uv run --extra indep_ai python scripts/benchmark_fast_fit.py --smoke-test --device cuda --rotating --rounds 4
```

若检查失败，先核对本地是否已取到对应提交以及工作树版本。基准脚本自行切换两种模式，退出时还原环境。每个模型先各预热一次，之后按 AB、BA 交替，计时包括单折训练、验证和预测，不含构造市场面板与事后对账。CUDA 在计时两端同步。任一结果与对照不一致就终止。

只在验收后，在独立的训练进程中设置 `$env:TRADING_FAST_FIT = "1"`，Windows 派生的子进程会继承。恢复时执行 `Remove-Item Env:TRADING_FAST_FIT`。切换前结束当次工作，避免混用缓存。正式采用前仍需按仓库要求跑完整 Gate 1。本补丁不要求重跑已经结案的正式实验。

## 本次验证

Python 3.12.16、PyTorch 2.11.0 CPU、NumPy 2.3.5、Polars 1.40.1。单进程，PyTorch、Polars 和 BLAS 均使用一个线程。固定 seed 42、折下标 1、两轮训练。下表为每条路径单折墙钟耗时的中位数。

| 合成面板 | 模型 | 对照轮数 | 原路径 | 加速路径 | 耗时下降 |
| --- | --- | ---: | ---: | ---: | ---: |
| 30 合约 × 6,312 小时 | MLP Adapt | 6 | 1.9736 秒 | 1.5831 秒 | 19.8% |
| 30 合约 × 6,312 小时 | FiLM | 6 | 1.5595 秒 | 1.3641 秒 | 12.5% |
| 90 合约 × 9,528 小时 | MLP Adapt | 4 | 6.5991 秒 | 5.2115 秒 | 21.0% |
| 90 合约 × 9,528 小时 | FiLM | 4 | 6.7096 秒 | 5.6059 秒 | 16.4% |

两种面板都按月选择最多 20 个合约。90 合约样本让各合约的期望成交额相同，以增加名次轮换。该样本在原版和加速版的辅助标签计算中都触发了 `dataset.py` 的 `All-NaN slice encountered` 警告，出现在 24 小时最低价全为空的窗口。代码按原逻辑将缺失标签记为 NaN，本补丁未修改标签或屏蔽警告。此组用于性能压力对照。

- 两个基准逐次比对测试行、主预测、并行选轮预测和模型 state_dict 的底层字节，以及除耗时和峰值内存外的训练登记。另用 seed 44 在默认合成面板的第 2 折与未打补丁的原始代码比对，两种模型均一致。
- 定向检查共 18 项通过。其中 12 项新增测试覆盖六时点的跨块挂单、退池、换月、断线及强平、未来行情扰动、交易项与梯度、模式与缓存隔离，以及 seed 43 的两种模型训练。另有 6 项仓库原防泄露测试。
- 训练热区的改善不能直接换算成整个正式实验的节省时长。先在原机复测，特别留意三进程共享 GPU 时的等待及内存峰值。未经验证请保持默认关闭。
