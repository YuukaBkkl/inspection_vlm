"""postprocess：结果解析与报告封装层。

- parser  将模型英文原始输出解析为结构化 JSON（宽松解析 + 字段兜底）
- report  ReportWriter：流水线结果落盘为独立运行目录
          outputs/runs/<run_id>/{results.jsonl, report.md, evidence/}
"""
