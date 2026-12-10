"""数据层：对接 kline_data 的数据接入、全市场面板构建、面板读取与合成数据。

注意：``ingest`` 依赖外部库 ``kline_data``（可选依赖，``uv sync --extra ingest``），
只有在真正下载时才导入；其余模块只读写本地 Parquet。
"""
