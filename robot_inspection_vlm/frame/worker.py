"""采集 worker：采集线程的执行主体。

职责链：打开视频源 -> 逐帧读取 -> 实时节拍对齐 -> 时间采样（可选）
-> 内容筛选（可选）-> 入队 -> EOF 或 stop -> 关闭视频源 -> capture_done。

时间采样（sampler）与内容筛选（selector）均可单独关闭：
- 仅 sampler：按固定时间间隔抽帧（原有行为）；
- 仅 selector：逐帧做 EVLM 直方图相关性筛选，入队速率由内容变化决定；
- 两者同时开启：先按时间闸门过滤，再做内容去重。

实时节拍模拟（pace_realtime）：
本地视频 cv2 会高速读完所有帧（~2s 读完 8s 视频），导致 wall_sec
无法反映视频内时间。pace_realtime=true 时按 frame.video_sec 对齐墙钟
时间，使采样判断基于视频内时间而非读帧速度。

摄像头 / RTSP 源本身已是实时，pace_realtime 设 false 即可跳过对齐。
核心循环逻辑对所有视频源一致，无需分源实现。
"""

import time
import threading

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.frame.sampler import IntervalSampler
from robot_inspection_vlm.frame.selector import BaseSelector
from robot_inspection_vlm.pipeline.queues import DropOldestQueue
from robot_inspection_vlm.utils.logger import get_logger
from robot_inspection_vlm.utils.stats import PipelineStats

logger = get_logger(__name__)


class CaptureWorker:
    """采集线程单元：从视频源读帧、采样、内容筛选、入队。"""

    def __init__(self, source: VideoSource, sampler: IntervalSampler | None,
                 frames_queue: DropOldestQueue,
                 stop_event: threading.Event,
                 capture_done: threading.Event,
                 pace_realtime: bool = True,
                 stats: PipelineStats | None = None,
                 selector: BaseSelector | None = None,
                 model_ready: threading.Event | None = None) -> None:
        self._source = source
        self._sampler = sampler
        self._selector = selector
        self._frames_queue = frames_queue
        self._stop_event = stop_event
        self._capture_done = capture_done
        self._pace_realtime = pace_realtime #是否让视频流模拟实时流
        self._stats = stats
        self._model_ready = model_ready

    def run(self) -> None:
        """线程主循环：等待模型就绪 -> open -> 读帧 -> 节拍对齐 -> 采样 -> 筛选 -> 入队，直到 EOF 或 stop。"""
        # 等待推理线程完成模型加载，避免加载期间采集线程提前入队导致队列积压或早期丢帧
        if self._model_ready is not None:
            while not self._stop_event.is_set():
                if self._model_ready.wait(timeout=0.1):
                    break
            if self._stop_event.is_set():
                self._capture_done.set()
                return

        try:
            self._source.open()
            if self._stats:
                self._stats.set_capture_start(time.time())
            start_wall = time.perf_counter()    # ← 循环开始前，只执行一次
            while not self._stop_event.is_set():
                frame = self._source.read()
                if frame is None:
                    break

                if self._stats:
                    self._stats.record_capture()

                # 实时节拍对齐：本地视频高速读完时按 video_sec 对齐墙钟
                # 使用 stop_event.wait 替代 time.sleep，确保 stop() 时可立即唤醒退出
                if self._pace_realtime and frame.video_sec is not None:
                    expected = start_wall + frame.video_sec  # ← 绝对时间点，不是"当前时间 + X"
                    now = time.perf_counter()           # ← 当前墙钟
                    if expected > now:
                        if self._stop_event.wait(timeout=expected - now):
                            break

                if self._sampler is not None and not self._sampler.should_sample(frame):
                    continue

                if self._selector is not None:
                    selector_start = time.perf_counter()
                    keep = self._selector.select(frame)
                    if self._stats:
                        self._stats.record_selector(
                            time.perf_counter() - selector_start, keep
                        )
                    if not keep:
                        continue

                # 写入入队时间戳，推理线程据此计算 Queue Wait Time
                frame.enqueue_sec = time.time()
                self._frames_queue.put(frame)
                if self._stats:
                    self._stats.record_sample()
        except Exception:
            logger.exception("采集线程异常")
            self._stop_event.set()
            raise
        finally:
            self._source.close()
            if self._stats:
                self._stats.set_capture_end(time.time())
            self._capture_done.set()

    def stop(self) -> None:
        """置位停止标志，线程在当前帧读入后退出。"""
        self._stop_event.set()
