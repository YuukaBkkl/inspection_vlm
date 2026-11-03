"""模型输出解析器：英文自由文本 -> 结构化 JSON。

设计要点（小模型输出格式错误率高，必须宽松解析 + 兜底）：
- 优先提取 JSON 块；失败则按 output_schema 逐字段正则抽取；
- 解析失败不抛异常，置 model_status="parse_error" 并保留 raw_text；
- 首版仅单任务 schema，见 configs/tasks.yaml。
"""


def parse_output(raw_text: str, task: str = "safety_inspection") -> dict:
    """解析单帧模型输出，返回统一结构化结果。"""
    # TODO: JSON 提取 -> 字段校验 -> 兜底默认值
    raise NotImplementedError
