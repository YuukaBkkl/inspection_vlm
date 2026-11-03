"""postprocess：结果解析与报告封装层。

- parser  将模型英文原始输出解析为结构化 JSON（宽松解析 + 字段兜底）
- report  结构化结果 -> 中文巡检报告封装 -> 落盘 outputs/
"""
