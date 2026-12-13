"""数据扩展底座（data_ext）：在锁定的共享底座（``src/data/``、``src/judge/``）之外，以 0 元预算采集 Binance 官方归档与
公开接口的高价值历史数据，落盘到 ``data_ext/<source>/<dataset>/``（不入库）。

边界
----
* 只做采集、清洗、质检与只读读取，不含任何策略参数；时间一律 UTC，缺线不补行、不后向填充、不把缺失当零值。
* 可以依赖共享底座的命名 / 发现小工具（:mod:`src.data.ingest`），**不得导入任何策略分支**（cta / meta_ai / carry /
  oi_rev / indep_ai / portfolio）；策略分支同样不得导入本包（各分支自己的 AST 隔断测试会拦住）。
* ``kline_data`` 只支持 K 线（且丢弃 ``close_time``、把资金费率并进 K 线并补 0），不提供 metrics / 溢价指数 / 指数价格 /
  原始资金费率表，所以这里用标准库 ``http.client`` 直连归档，统一经过 :mod:`src.data_ext.http` 的单源并发闸门。
"""
