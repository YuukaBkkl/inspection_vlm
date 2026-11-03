"""帧数据结构：全流水线（采集 -> 推理 -> 结果处理）间传递的统一载体。"""

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class FrameItem:
    """单帧及其元数据。

    image 为 OpenCV BGR 格式的 numpy 数组；
    BGR -> RGB -> PIL 交给模型的工作由推理层负责，采集层不感知模型。

    时间字段有四套表达，互补不重复：
    - timestamp    ISO 8601 墙钟字符串，真实时间字符串，便于直接落盘 JSON
    - wall_sec     1970 年 1 月 1 日 00:00:00 到现实世界的秒 墙钟 Unix epoch 秒（time.time() 的值），浮点，便于 sampler 做算术
    - video_sec    视频内时间（frame_id / fps），仅本地视频 / 摄像头有意义；
                   RTSP 流无固定 FPS 时为 None，不影响其他流的采样判断
    - enqueue_sec  入队时刻的 wall_sec，推理线程取出时用于计算 Queue Wait Time

    四者默认值确保任意 VideoSource 可独立选择填充哪些，不强制。
    """

    frame_id: int
    image: np.ndarray
    source: str = ""
    timestamp: str = ""               # ISO 8601 墙钟 ，真实时间字符串
    wall_sec: float | None = None     # 1970 年 1 月 1 日 00:00:00 到现实世界的秒 墙钟 epoch 秒（time.time()）
    video_sec: float | None = None    # 视频内秒（frame_id / fps）
    enqueue_sec: float | None = None  # 入队时刻的墙钟 epoch 秒（time.time()），用于计算队列等待
    extra: dict = field(default_factory=dict)   # 预留：筛选得分等扩展元数据

    @staticmethod
    def now_iso() -> str:
        """取当前墙钟的 ISO 8601 字符串（不含微秒，毫秒级）。"""
        return datetime.now().replace(microsecond=0).isoformat()
