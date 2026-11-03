"""报告封装与存储：结构化结果 -> 中文巡检报告 -> 落盘。

语言策略落地处：模型侧英文输出在此映射/组织为中文报告；
原始英文结果与结构化 JSON 一并留存，保证可回溯。
"""

import json
from pathlib import Path


def save_result(result: dict, results_dir: str | Path) -> Path:
    """单帧结构化结果落盘（JSON），返回文件路径。"""
    # TODO: 按时间分目录，文件名含 frame_id
    raise NotImplementedError


def build_report(results: list[dict], reports_dir: str | Path) -> Path:
    """按时间段/巡检任务汇总多帧结果，生成中文巡检报告（Markdown）。"""
    # TODO: 中文映射表 + 分级汇总（风险等级、事件清单）
    raise NotImplementedError
