"""本地视频文件源：按文件播放节奏逐帧读取。"""

import time

import cv2

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)


class VideoFileSource(VideoSource):
    """本地视频文件输入，source 为视频文件路径。"""

    def __init__(self, source: str) -> None:
        super().__init__(source)
        self._fps: float | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开视频文件：{self._source}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or None
        self._frame_id = 0
        self._sampler_reset_needed = False   # 告知 sampler 视频切换了
        logger.info("打开视频 %s  fps=%s", self._source, self._fps)

    def read(self) -> FrameItem | None:
        if self._cap is None:
            raise RuntimeError("视频源未打开，请先调用 open()")

        ok, image = self._cap.read()
        if not ok or image is None:
            return None

        self._frame_id += 1
        wall_sec = time.time()
        video_sec = self._frame_id / self._fps if self._fps else None

        return FrameItem(
            frame_id=self._frame_id,
            image=image,
            source=str(self._source),
            timestamp=FrameItem.now_iso(),
            wall_sec=wall_sec,
            video_sec=video_sec,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("关闭视频 %s", self._source)

    @property
    def fps(self) -> float | None:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)
