"""摄像头设备源：本地 USB / 板载摄像头输入。"""

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem


class CameraSource(VideoSource):
    """摄像头设备输入，source 为设备索引（如 0）。"""

    def open(self) -> None:
        # TODO: cv2.VideoCapture(self._source)，校验 isOpened
        raise NotImplementedError

    def read(self) -> FrameItem | None:
        # TODO: cap.read() -> FrameItem（记录 frame_id / timestamp）
        raise NotImplementedError

    def close(self) -> None:
        # TODO: cap.release()
        raise NotImplementedError
