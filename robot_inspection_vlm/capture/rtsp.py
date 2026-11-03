"""RTSP 网络流源：需处理断线重连、解码延迟与缓冲区积压。

实现要点（待实现阶段落实）：
- 网络断开后自动重连（指数退避），重连期间返回 None 由上层决定是否丢帧；
- cv2 自带内部缓冲，读取前可尝试清缓冲（如 grab() 快速消费），避免画面滞后。
"""

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem


class RtspSource(VideoSource):
    """RTSP 网络流输入，source 为 rtsp:// URL。"""

    def open(self) -> None:
        # TODO: cv2.VideoCapture(self._source, cv2.CAP_FFMPEG)
        raise NotImplementedError

    def read(self) -> FrameItem | None:
        # TODO: 读帧 + 断线重连逻辑
        raise NotImplementedError

    def close(self) -> None:
        # TODO: cap.release()
        raise NotImplementedError
