"""推理 worker：推理线程的执行主体。

职责链：从 frames 队列取 FrameItem -> 用英文 prompt 调用引擎
-> 封装推理结果（含帧元数据与原始文本）-> 回调 result_handler。

result_handler 为可注入的后处理钩子：本阶段内联调用（postprocess 写 JSONL +
证据帧 + 报告），回调同时接收结果字典与原始帧，便于保存证据图。
"""

import queue
import time
import threading
from collections.abc import Callable

from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.inference.base import InferenceEngine
from robot_inspection_vlm.utils.logger import get_logger
from robot_inspection_vlm.utils.stats import PipelineStats

logger = get_logger(__name__)


class InferenceWorker:
    """消费 frames 队列、串行推理的线程单元。"""

    def __init__(self, engine: InferenceEngine, frames_queue,
                 prompt: str, result_handler: Callable[[dict, FrameItem], None] | None,
                 stop_event: threading.Event,
                 capture_done: threading.Event,
                 stats: PipelineStats | None = None) -> None:
        self._engine = engine
        self._frames_queue = frames_queue
        self._prompt = prompt          # 首版单任务：全局一个英文 prompt
        self._result_handler = result_handler
        self._stop_event = stop_event
        self._capture_done = capture_done
        self._stats = stats

    def run(self) -> None:
        """线程主循环：load 一次模型，循环取帧推理，直到 stop 或 EOF。"""
        try:
            self._engine.load()
            while not self._stop_event.is_set():
                try:
                    frame = self._frames_queue.get(timeout=0.1)
                except queue.Empty:
                    if self._capture_done.is_set():
                        break
                    continue
                self._process(frame)
        finally:
            # 无论正常退出还是异常，都通知其他线程停止
            self._stop_event.set()

    def _process(self, frame: FrameItem) -> None:
        """单帧推理 + 结果回调；推理失败记录日志并跳过该帧。

        延迟计时语义：
        - queue_wait: 入队到出队（get 返回）的等待，在 get 之后立即记录；
        - e2e: 采集到推理完成的总耗时，在推理结束后记录。
        """
        # queue_wait 在出队时立即计算，不包含推理时间
        dequeue_sec = time.time()
        queue_wait = (dequeue_sec - frame.enqueue_sec) if frame.enqueue_sec is not None else 0.0

        try:
            result = self._engine.infer([frame.image], self._prompt)
        except Exception as e:
            logger.error("推理失败 frame_id=%d: %s", frame.frame_id, e)
            return

        # e2e 在推理完成后计算，包含队列等待 + 推理耗时
        finish_sec = time.time()
        e2e = (finish_sec - frame.wall_sec) if frame.wall_sec is not None else 0.0

        if self._stats:
            self._stats.record_inference(result.elapsed_sec, queue_wait, e2e)

        record = self.make_result(frame, result, queue_wait, e2e, dequeue_sec, finish_sec)
        if self._result_handler:
            self._result_handler(record, frame)

    def stop(self) -> None:
        """置位停止标志，线程在当前帧推理结束后退出。"""
        self._stop_event.set()

    @staticmethod
    def make_result(frame: FrameItem, result, queue_wait: float, e2e: float,
                    dequeue_sec: float, finish_sec: float) -> dict:
        """组装单帧推理结果：帧元数据 + 模型输出 + 延迟指标。

        JSONL 可读性设计：字段按"身份 -> 时间戳 -> 延迟 -> 输出 -> 状态"
        分组排列，便于人工查看与后续 parser 消费。
        """
        return {
            # —— 帧身份 ——
            "frame_id": frame.frame_id,
            "source": frame.source,
            # —— 时间戳（ISO 可读 + epoch 可算） ——
            "timestamp": frame.timestamp,
            "wall_sec": frame.wall_sec,
            "video_sec": frame.video_sec,
            "enqueue_sec": frame.enqueue_sec,
            "dequeue_sec": round(dequeue_sec, 3),
            "finish_sec": round(finish_sec, 3),
            # —— 延迟指标（秒） ——
            "inference_latency_sec": round(result.elapsed_sec, 3),
            "queue_wait_sec": round(queue_wait, 3),
            "e2e_latency_sec": round(e2e, 3),
            # —— 模型输出 ——
            "text": result.text,
            # —— 状态 ——
            "model_status": "success",
        }
