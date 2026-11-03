"""视频源基类：统一封装 cv2.VideoCapture 的打开、读取、关闭。"""

from abc import ABC, abstractmethod

import numpy as np

from robot_inspection_vlm.frame.frame_item import FrameItem


class VideoSource(ABC):
    """所有视频源的抽象基类。

    约定：read() 返回的图像为 OpenCV BGR 格式的 numpy 数组，
    由子类负责记录时间戳与帧编号等元数据并封装为 FrameItem。
    """

    def __init__(self, source: str | int) -> None:
        # source：视频文件路径、摄像头索引或 RTSP URL
        self._source = source
        self._cap = None
        self._frame_id = 0

    @abstractmethod
    def open(self) -> None:
        """打开视频源，失败时抛出异常。"""
        raise NotImplementedError

    @abstractmethod
    def read(self) -> FrameItem | None:
        """读取一帧并封装为 FrameItem；视频结束或读取失败时返回 None。"""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """释放视频源资源。"""
        raise NotImplementedError

    @property
    def frame_size(self) -> tuple[int, int]:
        """返回最近读取帧的 (width, height)，用于日志与调试。"""
        raise NotImplementedError
