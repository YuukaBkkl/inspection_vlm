"""推理 worker：推理线程的执行主体。

职责链：从 frames 队列取 FrameItem -> 用英文 prompt 调用引擎
-> 封装推理结果（含帧元数据与原始文本）-> 回调 result_handler。

result_handler 为可注入的后处理钩子：本阶段内联调用（postprocess 写 JSONL +
证据帧 + 报告），回调同时接收结果字典与原始帧，便于保存证据图。
"""

from dataclasses import replace
import queue
import time
import threading
from collections.abc import Callable

from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.inference.base import InferenceEngine
from robot_inspection_vlm.inference.detector import BaseDetector, DetectionResult
from robot_inspection_vlm.utils.logger import get_logger
from robot_inspection_vlm.utils.stats import PipelineStats

logger = get_logger(__name__)


class InferenceWorker:
    """消费 frames 队列、串行推理的线程单元。"""

    def __init__(self, engine: InferenceEngine, frames_queue,
                 prompt: str, result_handler: Callable[[dict, FrameItem], None] | None,
                 stop_event: threading.Event,
                 capture_done: threading.Event,
                 stats: PipelineStats | None = None,
                 model_ready: threading.Event | None = None,
                 detector: BaseDetector | None = None,
                 prompts: dict[str, str] | None = None,
                 infer_full_on_detection: bool = False) -> None:
        self._engine = engine
        self._frames_queue = frames_queue
        self._prompt = prompt          # 兜底英文 prompt
        self._prompts = dict(prompts or {})
        self._result_handler = result_handler
        self._stop_event = stop_event
        self._capture_done = capture_done
        self._stats = stats
        self._model_ready = model_ready
        self._detector = detector
        self._infer_full_on_detection = infer_full_on_detection

    def run(self) -> None:
        """线程主循环：load 一次模型，置位 model_ready，循环取帧推理，直到 stop 或 EOF。"""
        try:
            if self._detector is not None:
                self._detector.load()
            self._engine.load()
            if self._model_ready is not None:
                self._model_ready.set()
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

    def _prompt_for(self, task: str) -> str:
        """按任务名取 prompt，未配置时回退默认 prompt。"""
        return self._prompts.get(task, self._prompt)

    def _run_vlm_and_emit(
        self,
        frame: FrameItem,
        image,
        task: str,
        mode: str,
        dequeue_sec: float,
        queue_wait: float,
        yolo_latency_sec: float | None = None,
        detection: DetectionResult | None = None,
        roi_index: int | None = None,
    ) -> None:
        """执行单次 VLM 推理、记录统计并回调 result_handler。"""
        ref_size = (
            (frame.image.shape[1], frame.image.shape[0])
            if mode == "roi" else None
        )
        try:
            result = self._engine.infer(
                [image], self._prompt_for(task),
                mode=mode, task=task, reference_size=ref_size,
            )
        except Exception as e:
            logger.error("推理失败 frame_id=%d task=%s: %s", frame.frame_id, task, e)
            return

        finish_sec = time.time()
        e2e = (finish_sec - frame.wall_sec) if frame.wall_sec is not None else 0.0

        if self._stats:
            self._stats.record_inference(result.elapsed_sec, queue_wait, e2e)

        record = self.make_result(
            frame, result, queue_wait, e2e, dequeue_sec, finish_sec,
            task=task, mode=mode,
            yolo_latency_sec=yolo_latency_sec,
            detection=detection, roi_index=roi_index,
        )
        if self._result_handler:
            target_frame = (
                replace(frame, image=image)
                if image is not frame.image else frame
            )
            self._result_handler(record, target_frame)

    def _process(self, frame: FrameItem) -> None:
        """单帧检测 + 条件路由 VLM 推理 + 结果回调。

        延迟计时语义：
        - queue_wait: 入队到出队（get 返回）的等待，在 get 之后立即记录；
        - e2e: 采集到推理完成的总耗时，在推理结束后记录。
        """
        dequeue_sec = time.time()
        queue_wait = (dequeue_sec - frame.enqueue_sec) if frame.enqueue_sec is not None else 0.0

        detections: list[DetectionResult] = []
        yolo_latency: float | None = None
        if self._detector is not None:
            try:
                det_out = self._detector.detect(frame.image)
                detections = det_out.detections
                yolo_latency = det_out.elapsed_sec
                if self._stats:
                    self._stats.record_detector(yolo_latency, len(detections))
            except Exception as e:
                logger.error("YOLO-seg 检测失败 frame_id=%d: %s", frame.frame_id, e)

        if detections:
            if self._infer_full_on_detection:
                self._run_vlm_and_emit(
                    frame, frame.image,
                    task="safety_inspection", mode="full",
                    dequeue_sec=dequeue_sec, queue_wait=queue_wait,
                    yolo_latency_sec=yolo_latency,
                )
            for roi_idx, det in enumerate(detections):
                if det.roi_image is not None:
                    image, mode = det.roi_image, "roi"
                else:
                    image, mode = frame.image, "full"
                self._run_vlm_and_emit(
                    frame, image,
                    task="insulator_defect", mode=mode,
                    dequeue_sec=dequeue_sec, queue_wait=queue_wait,
                    yolo_latency_sec=yolo_latency,
                    detection=det, roi_index=roi_idx,
                )
        else:
            self._run_vlm_and_emit(
                frame, frame.image,
                task="safety_inspection", mode="full",
                dequeue_sec=dequeue_sec, queue_wait=queue_wait,
                yolo_latency_sec=yolo_latency,
            )

    def stop(self) -> None:
        """置位停止标志，线程在当前帧推理结束后退出。"""
        self._stop_event.set()

    @staticmethod
    def make_result(
        frame: FrameItem,
        result,
        queue_wait: float,
        e2e: float,
        dequeue_sec: float,
        finish_sec: float,
        task: str = "safety_inspection",
        mode: str = "full",
        yolo_latency_sec: float | None = None,
        detection: DetectionResult | None = None,
        roi_index: int | None = None,
    ) -> dict:
        """组装单帧/单 ROI 推理结果：帧元数据 + 检测信息 + 模型输出 + 延迟指标。"""
        record = {
            # —— 帧身份 ——
            "frame_id": frame.frame_id,
            "source": frame.source,
            "task": task,
            "crop_mode": mode,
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
        if yolo_latency_sec is not None:
            record["yolo_latency_sec"] = round(yolo_latency_sec, 4)
        if detection is not None:
            record["roi_index"] = roi_index
            record["yolo_class"] = detection.class_name
            record["yolo_conf"] = round(detection.confidence, 4)
            record["bbox"] = list(detection.bbox)
        return record
