# Phase 31B · 剖析热点占比（修订 2：逐小时循环的尾部到底有多贵）

- cProfile（折 10 / 折 20、种子 42、1 轮，带剖析开销，只看占比）；share = tottime / 总剖析时间，selected 里 = cumtime / 总剖析时间。

## 1. 关键函数的累计占比

| 函数 | B_fold10 | C0_fold10 | C1_fold10 | C1_fold0 | C2_fold10 | C2_fold20 |
|:---|---:|---:|---:|---:|---:|---:|
| `run_backtest` | 67.1%（23.29s，348 次） | 63.0%（18.45s，348 次） | 53.9%（12.45s，348 次） | 35.3%（3.30s，144 次） | 50.5%（9.89s，348 次） | 54.8%（18.67s，624 次） |
| `_phase10_decision` | 33.9%（11.77s，6,936 次） | 35.3%（10.33s，6,936 次） | 25.7%（5.92s，6,936 次） | 15.4%（1.43s，2,904 次） | 30.4%（5.95s，6,936 次） | 30.9%（10.52s，12,408 次） |
| `_review_orders_conservative` | 18.4%（6.38s，6,936 次） | 21.8%（6.38s，6,936 次） | 13.0%（3.01s，6,936 次） | 6.2%（0.58s，2,904 次） | 15.7%（3.07s，6,936 次） | 15.7%（5.35s，12,408 次） |
| `_worst_case` | 14.1%（4.88s，197,135 次） | 16.7%（4.89s，197,135 次） | 7.9%（1.83s，95,956 次） | 2.9%（0.27s，24,431 次） | 9.6%（1.88s，95,956 次） | 9.4%（3.19s，158,188 次） |
| `chunk_cost` | 10.0%（3.47s，348 次） | 9.6%（2.81s，348 次） | 11.9%（2.75s，348 次） | 8.8%（0.82s，144 次） | 13.1%（2.57s，348 次） | 14.0%（4.78s，624 次） |
| `forward_aux_labels` | 4.1%（1.42s，2 次） | 4.9%（1.44s，2 次） | 6.2%（1.44s，2 次） | 15.5%（1.45s，2 次） | 3.8%（0.74s，1 次） | 2.2%（0.74s，1 次） |
| `run_backward` | 9.6%（3.32s，228 次） | 10.6%（3.11s，228 次） | 13.2%（3.04s，228 次） | 11.0%（1.02s，88 次） | 14.9%（2.91s，228 次） | 16.0%（5.45s，412 次） |
| `from_rows` | 1.9%（0.65s，2,401 次） | 2.2%（0.66s，2,401 次） | 2.2%（0.51s，1,357 次） | 1.8%（0.17s，564 次） | 1.8%（0.35s，1,009 次） | 1.7%（0.59s，1,781 次） |
| `_train_events` | — | — | — | — | 2.1%（0.41s，7,293 次） | 2.3%（0.78s，13,056 次） |
| `_restore_flat_marks` | — | 0.6%（0.17s，7,284 次） | 0.7%（0.16s，7,284 次） | 0.2%（0.01s，3,048 次） | 1.6%（0.31s，51,428 次） | 2.5%（0.84s，108,864 次） |
| `vol_scale` | 1.4%（0.50s，6,936 次） | 1.8%（0.52s，6,936 次） | 2.1%（0.48s，6,936 次） | 1.8%（0.16s，2,904 次） | 2.3%（0.45s，6,936 次） | 2.4%（0.82s，12,408 次） |

## 2. 自身耗时前 15（每个剖析各取前 15）

### B_fold10（总剖析时间 34.69s，54,667,553 次调用）

| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | `run_backtest` | backtester.py:1763 | 348 | 5.48 | 15.8% | 23.29 |
| 2 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | ~:0 | 228 | 3.32 | 9.6% | 3.32 |
| 3 | `_worst_case` | order_review.py:306 | 197,135 | 2.51 | 7.2% | 4.88 |
| 4 | `<built-in method builtins.abs>` | ~:0 | 20,560,738 | 1.55 | 4.5% | 1.55 |
| 5 | `chunk_cost` | cost_aware.py:342 | 348 | 1.25 | 3.6% | 3.47 |
| 6 | `<built-in method math.fsum>` | ~:0 | 712,620 | 1.12 | 3.2% | 3.10 |
| 7 | `_phase10_decision` | backtester.py:1473 | 6,936 | 1.00 | 2.9% | 11.77 |
| 8 | `forward_aux_labels` | dataset.py:558 | 2 | 0.93 | 2.7% | 1.42 |
| 9 | `<built-in method torch.tensor>` | ~:0 | 4,929 | 0.82 | 2.4% | 0.82 |
| 10 | `weight` | order_review.py:297 | 3,925,149 | 0.78 | 2.3% | 1.06 |
| 11 | `<built-in method builtins.max>` | ~:0 | 4,456,006 | 0.68 | 2.0% | 0.70 |
| 12 | `<genexpr>` | backtester.py:2118 | 2,173,099 | 0.66 | 1.9% | 0.82 |
| 13 | `<built-in method from_rows>` | ~:0 | 2,401 | 0.65 | 1.9% | 0.65 |
| 14 | `<genexpr>` | backtester.py:1300 | 2,272,631 | 0.56 | 1.6% | 0.56 |
| 15 | `base_weight` | backtester.py:666 | 123,910 | 0.55 | 1.6% | 1.34 |

### C0_fold10（总剖析时间 29.28s，52,810,782 次调用）

| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | ~:0 | 228 | 3.11 | 10.6% | 3.11 |
| 2 | `run_backtest` | backtester.py:1763 | 348 | 2.66 | 9.1% | 18.45 |
| 3 | `_worst_case` | order_review.py:306 | 197,135 | 2.51 | 8.6% | 4.89 |
| 4 | `<built-in method builtins.abs>` | ~:0 | 20,560,738 | 1.56 | 5.3% | 1.56 |
| 5 | `<built-in method math.fsum>` | ~:0 | 712,620 | 1.10 | 3.8% | 2.67 |
| 6 | `chunk_cost` | cost_aware.py:342 | 348 | 0.96 | 3.3% | 2.81 |
| 7 | `forward_aux_labels` | dataset.py:558 | 2 | 0.94 | 3.2% | 1.44 |
| 8 | `_phase10_decision` | backtester.py:1473 | 6,936 | 0.93 | 3.2% | 10.33 |
| 9 | `weight` | order_review.py:297 | 3,925,149 | 0.78 | 2.7% | 1.06 |
| 10 | `<built-in method torch.tensor>` | ~:0 | 4,929 | 0.73 | 2.5% | 0.73 |
| 11 | `<built-in method builtins.max>` | ~:0 | 4,456,006 | 0.68 | 2.3% | 0.70 |
| 12 | `<built-in method from_rows>` | ~:0 | 2,401 | 0.66 | 2.2% | 0.66 |
| 13 | `<genexpr>` | backtester.py:2118 | 2,173,099 | 0.46 | 1.6% | 0.62 |
| 14 | `_review_orders_conservative` | order_review.py:344 | 6,936 | 0.45 | 1.5% | 6.38 |
| 15 | `<method 'get' of 'dict' objects>` | ~:0 | 3,302,971 | 0.44 | 1.5% | 0.44 |

### C1_fold10（总剖析时间 23.07s，30,531,275 次调用）

| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | ~:0 | 228 | 3.04 | 13.2% | 3.04 |
| 2 | `run_backtest` | backtester.py:1763 | 348 | 2.48 | 10.8% | 12.45 |
| 3 | `_worst_case` | order_review.py:306 | 95,956 | 1.13 | 4.9% | 1.83 |
| 4 | `chunk_cost` | cost_aware.py:342 | 348 | 0.97 | 4.2% | 2.75 |
| 5 | `forward_aux_labels` | dataset.py:558 | 2 | 0.94 | 4.1% | 1.44 |
| 6 | `<built-in method math.fsum>` | ~:0 | 538,524 | 0.87 | 3.8% | 2.09 |
| 7 | `<built-in method builtins.abs>` | ~:0 | 9,360,790 | 0.75 | 3.2% | 0.75 |
| 8 | `_phase10_decision` | backtester.py:1473 | 6,936 | 0.67 | 2.9% | 5.92 |
| 9 | `<built-in method torch.tensor>` | ~:0 | 4,929 | 0.63 | 2.7% | 0.63 |
| 10 | `<built-in method from_rows>` | ~:0 | 1,357 | 0.51 | 2.2% | 0.51 |
| 11 | `<genexpr>` | backtester.py:2120 | 2,173,099 | 0.46 | 2.0% | 0.62 |
| 12 | `_review_orders_conservative` | order_review.py:346 | 6,936 | 0.44 | 1.9% | 3.01 |
| 13 | `<genexpr>` | backtester.py:1300 | 2,272,631 | 0.36 | 1.5% | 0.36 |
| 14 | `<built-in method _io.open_code>` | ~:0 | 787 | 0.35 | 1.5% | 0.35 |
| 15 | `<built-in method builtins.max>` | ~:0 | 2,148,653 | 0.34 | 1.5% | 0.35 |

### C1_fold0（总剖析时间 9.32s，8,908,374 次调用）

| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | ~:0 | 88 | 1.02 | 11.0% | 1.02 |
| 2 | `forward_aux_labels` | dataset.py:558 | 2 | 0.96 | 10.2% | 1.45 |
| 3 | `run_backtest` | backtester.py:1763 | 144 | 0.72 | 7.7% | 3.30 |
| 4 | `<built-in method _io.open_code>` | ~:0 | 787 | 0.38 | 4.0% | 0.38 |
| 5 | `chunk_cost` | cost_aware.py:342 | 144 | 0.31 | 3.3% | 0.82 |
| 6 | `<built-in method math.fsum>` | ~:0 | 249,426 | 0.28 | 3.0% | 0.58 |
| 7 | `_register_to_dispatcher` | custom_ops.py:607 | 9 | 0.23 | 2.5% | 0.20 |
| 8 | `residual_labels` | dataset.py:475 | 4 | 0.21 | 2.3% | 0.44 |
| 9 | `_phase10_decision` | backtester.py:1473 | 2,904 | 0.18 | 2.0% | 1.43 |
| 10 | `_worst_case` | order_review.py:306 | 24,431 | 0.17 | 1.9% | 0.27 |
| 11 | `<built-in method from_rows>` | ~:0 | 564 | 0.17 | 1.8% | 0.17 |
| 12 | `<built-in method torch._C._nn.linear>` | ~:0 | 1,260 | 0.15 | 1.6% | 0.15 |
| 13 | `<built-in method torch.tensor>` | ~:0 | 2,012 | 0.14 | 1.5% | 0.14 |
| 14 | `<built-in method builtins.abs>` | ~:0 | 1,645,683 | 0.14 | 1.5% | 0.14 |
| 15 | `<built-in method marshal.loads>` | ~:0 | 787 | 0.13 | 1.4% | 0.13 |

### C2_fold10（总剖析时间 19.57s，22,545,856 次调用）

| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | ~:0 | 228 | 2.91 | 14.9% | 2.91 |
| 2 | `run_backtest` | backtester.py:1911 | 348 | 1.21 | 6.2% | 9.89 |
| 3 | `_worst_case` | order_review.py:306 | 95,956 | 1.15 | 5.9% | 1.88 |
| 4 | `chunk_cost` | cost_aware.py:342 | 348 | 0.93 | 4.8% | 2.57 |
| 5 | `_phase10_decision` | backtester.py:1477 | 6,936 | 0.67 | 3.4% | 5.95 |
| 6 | `<built-in method builtins.abs>` | ~:0 | 7,887,269 | 0.64 | 3.3% | 0.64 |
| 7 | `<built-in method torch.tensor>` | ~:0 | 4,929 | 0.54 | 2.7% | 0.54 |
| 8 | `forward_aux_labels` | dataset.py:558 | 1 | 0.49 | 2.5% | 0.74 |
| 9 | `_review_orders_conservative` | order_review.py:346 | 6,936 | 0.44 | 2.2% | 3.07 |
| 10 | `<built-in method math.fsum>` | ~:0 | 267,996 | 0.39 | 2.0% | 0.90 |
| 11 | `<built-in method _io.open_code>` | ~:0 | 787 | 0.36 | 1.8% | 0.36 |
| 12 | `<built-in method from_rows>` | ~:0 | 1,009 | 0.35 | 1.8% | 0.35 |
| 13 | `<built-in method builtins.max>` | ~:0 | 2,026,351 | 0.34 | 1.7% | 0.35 |
| 14 | `_restore_flat_marks` | backtester.py:1752 | 51,428 | 0.31 | 1.6% | 0.31 |
| 15 | `<built-in method torch._C._nn.linear>` | ~:0 | 3,094 | 0.29 | 1.5% | 0.29 |

### C2_fold20（总剖析时间 34.07s，39,594,368 次调用）

| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | `<method 'run_backward' of 'torch._C._EngineBase' objects>` | ~:0 | 412 | 5.45 | 16.0% | 5.45 |
| 2 | `run_backtest` | backtester.py:1911 | 624 | 2.57 | 7.6% | 18.67 |
| 3 | `_worst_case` | order_review.py:306 | 158,188 | 1.95 | 5.7% | 3.19 |
| 4 | `chunk_cost` | cost_aware.py:342 | 624 | 1.66 | 4.9% | 4.78 |
| 5 | `_phase10_decision` | backtester.py:1477 | 12,408 | 1.22 | 3.6% | 10.52 |
| 6 | `<built-in method torch.tensor>` | ~:0 | 8,835 | 1.19 | 3.5% | 1.19 |
| 7 | `<built-in method builtins.abs>` | ~:0 | 13,816,148 | 1.12 | 3.3% | 1.12 |
| 8 | `_restore_flat_marks` | backtester.py:1752 | 108,864 | 0.84 | 2.5% | 0.84 |
| 9 | `_review_orders_conservative` | order_review.py:346 | 12,408 | 0.79 | 2.3% | 5.35 |
| 10 | `<built-in method math.fsum>` | ~:0 | 494,148 | 0.74 | 2.2% | 1.74 |
| 11 | `<built-in method from_rows>` | ~:0 | 1,781 | 0.59 | 1.7% | 0.59 |
| 12 | `<built-in method builtins.max>` | ~:0 | 3,465,657 | 0.59 | 1.7% | 0.61 |
| 13 | `forward_aux_labels` | dataset.py:558 | 1 | 0.49 | 1.4% | 0.74 |
| 14 | `_train_events` | backtester.py:1870 | 13,056 | 0.49 | 1.4% | 0.78 |
| 15 | `<method 'get' of 'dict' objects>` | ~:0 | 3,483,575 | 0.48 | 1.4% | 0.48 |

