"""流水线 runner：组装采集线程与推理线程，管理生命周期与优雅退出。

线程模型（2 线程 1 队列）：
- 采集线程（CaptureWorker）：VideoSource.read() -> 节拍对齐 -> sampler(可选) -> selector(可选) -> frames_queue.put()
- 推理线程（InferenceWorker）：frames_queue.get() -> engine.infer() -> result_handler()

runner 仅负责线程生命周期管理：创建两个 Worker、启停线程、running 检查。
采集循环与推理循环分别封装在 frame/worker.py 和 inference/worker.py 中。

优雅退出协议：
- 正常 EOF：采集线程读完视频 -> capture_done.set() -> 推理线程发现队列空 -> 退出
- 停止信号：stop_event.set() -> 采集线程立即退出 -> 推理线程完成当前帧后退出
- 异常：任一线程抛异常 -> stop_event.set() -> 其他线程退出 -> 异常向上传播
"""

import threading
from collections.abc import Callable

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.frame.sampler import IntervalSampler
from robot_inspection_vlm.frame.selector import BaseSelector
from robot_inspection_vlm.frame.worker import CaptureWorker
from robot_inspection_vlm.inference.base import InferenceEngine
from robot_inspection_vlm.inference.detector import BaseDetector
from robot_inspection_vlm.inference.worker import InferenceWorker
from robot_inspection_vlm.pipeline.queues import DropOldestQueue
from robot_inspection_vlm.utils.logger import get_logger
from robot_inspection_vlm.utils.stats import PipelineStats

logger = get_logger(__name__)


class PipelineRunner:
    """主线程入口：组装采集/推理双线程并管理启停。

    内部创建 CaptureWorker 和 InferenceWorker 并注入共享事件与统计器，
    外部只需提供视频源、采样器、引擎、队列和结果回调。
    """

    def __init__(self, source: VideoSource, sampler: IntervalSampler | None,
                 engine: InferenceEngine, prompt: str,
                 result_handler: Callable[[dict, FrameItem], None] | None,
                 frames_queue: DropOldestQueue,
                 pace_realtime: bool = True,
                 stats: PipelineStats | None = None,
                 selector: BaseSelector | None = None,
                 detector: BaseDetector | None = None,
                 prompts: dict[str, str] | None = None,
                 infer_full_on_detection: bool = False) -> None:
        self._stop_event = threading.Event()
        self._capture_done = threading.Event()
        self._model_ready = threading.Event()
        self._error_lock = threading.Lock()
        self._errors: list[Exception] = []

        self._capture_worker = CaptureWorker(
            source=source, sampler=sampler, selector=selector,
            frames_queue=frames_queue,
            stop_event=self._stop_event, capture_done=self._capture_done,
            pace_realtime=pace_realtime, stats=stats,
            model_ready=self._model_ready,
        )
        self._inference_worker = InferenceWorker(
            engine=engine, frames_queue=frames_queue, prompt=prompt,
            result_handler=result_handler,
            stop_event=self._stop_event, capture_done=self._capture_done,
            stats=stats, model_ready=self._model_ready,
            detector=detector, prompts=prompts,
            infer_full_on_detection=infer_full_on_detection,
        )

        self._capture_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._running = False

    def start(self) -> None:
        """启动推理线程与采集线程。"""
        if self._running:
            raise RuntimeError("流水线已启动，不可重复 start()")

        self._stop_event.clear()
        self._capture_done.clear()
        self._model_ready.clear()
        with self._error_lock:
            self._errors.clear()
        self._running = True

        # 先启推理线程（内部 load 模型并置位 model_ready），再启采集线程
        self._worker_thread = threading.Thread(
            target=self._run_worker, args=(self._inference_worker.run,),
            name="inference-worker",
        )
        self._worker_thread.start()
        self._capture_thread = threading.Thread(
            target=self._run_worker, args=(self._capture_worker.run,),
            name="capture",
        )
        self._capture_thread.start()

    def _run_worker(self, target: Callable[[], None]) -> None:
        """包装线程入口：捕获异常、触发全局停止并记录错误，供主线程传播。"""
        try:
            target()
        except Exception as exc:
            with self._error_lock:
                self._errors.append(exc)
            self._stop_event.set()

    def stop(self, join_timeout: float = 5.0) -> None:
        """通知各线程停止并 join，保证有序退出。"""
        self._stop_event.set()
        self._capture_worker.stop()
        self._inference_worker.stop()
        if self._capture_thread:
            self._capture_thread.join(timeout=join_timeout)
        if self._worker_thread:
            self._worker_thread.join(timeout=join_timeout)
        self._running = False

    @property
    def running(self) -> bool:
        """检查是否仍在运行：running 标志为真 且 至少一个线程存活。

        双线程自然退出（EOF 或 stop）后 running 返回 False，
        主循环得以正常结束，避免死循环。若任一线程异常退出，
        待双线程都结束后将首个异常向上传播到主线程。
        """
        if not self._running:
            return False
        threads_alive = bool(
            (self._capture_thread and self._capture_thread.is_alive())
            or (self._worker_thread and self._worker_thread.is_alive())
        )
        if not threads_alive:
            self._running = False
            with self._error_lock:
                if self._errors:
                    raise self._errors[0]
        return threads_alive
