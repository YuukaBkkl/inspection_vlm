"""流水线性能统计：线程安全的计数器，记录采集/采样/筛选/推理/延迟/丢帧指标。

设计原则：
- 计数器只累加，不覆盖，由最终 summary() 统一换算；
- 多线程并发写入用锁保护，读端 summary() 也用锁保证快照一致性；
- GPU 内存不在运行时记录，在 summary() 结束时一次性查询。
"""

import threading

from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)


class PipelineStats:
    """流水线各环节的计数与延迟累加器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.capture_count = 0            # 采集帧总数
        self.sample_count = 0             # 采样入队帧数
        self.selector_count = 0           # 经过内容筛选器的帧数
        self.selector_time_sum = 0.0      # 内容筛选耗时累加（秒）
        self.selector_kept_count = 0      # 内容筛选判定保留的帧数
        self.detector_count = 0           # 经过目标检测的帧数
        self.detector_time_sum = 0.0      # 目标检测耗时累加（秒）
        self.insulator_frames = 0         # 检出目标的关键帧数
        self.roi_count = 0                # 检出并送检的 ROI 总数
        self.inference_count = 0          # 成功推理帧数
        self.inference_latency_sum = 0.0  # 推理耗时累加（秒）
        self.queue_wait_sum = 0.0         # 队列等待累加（秒）
        self.e2e_latency_sum = 0.0        # 端到端延迟累加（秒）
        self.capture_start_sec: float | None = None  # 采集开始（open 完成时）
        self.capture_end_sec: float | None = None     # 采集结束（capture_done 前）

    def record_capture(self) -> None:
        """采集线程每读一帧调用一次。"""
        with self._lock:
            self.capture_count += 1

    def record_sample(self) -> None:
        """采集线程每采样入队一帧调用一次。"""
        with self._lock:
            self.sample_count += 1

    def record_selector(self, latency: float, kept: bool) -> None:
        """内容筛选器每处理一帧调用一次，latency 为本次耗时（秒）。"""
        with self._lock:
            self.selector_count += 1
            self.selector_time_sum += latency
            if kept:
                self.selector_kept_count += 1

    def set_capture_start(self, sec: float) -> None:
        """采集阶段开始时刻（source.open() 之后）。"""
        with self._lock:
            self.capture_start_sec = sec

    def set_capture_end(self, sec: float) -> None:
        """采集阶段结束时刻（capture_done.set() 之前）。"""
        with self._lock:
            self.capture_end_sec = sec

    def record_detector(self, latency: float, num_rois: int) -> None:
        """目标检测每处理一帧调用一次，latency 为本次耗时（秒）。"""
        with self._lock:
            self.detector_count += 1
            self.detector_time_sum += latency
            if num_rois > 0:
                self.insulator_frames += 1
                self.roi_count += num_rois

    def record_inference(self, latency: float, queue_wait: float, e2e: float) -> None:
        """推理线程每成功推理一帧调用一次。

        参数均为秒：latency 为推理耗时，queue_wait 为入队到出队的等待，
        e2e 为采集到推理完成的总耗时。
        """
        with self._lock:
            self.inference_count += 1
            self.inference_latency_sum += latency
            self.queue_wait_sum += queue_wait
            self.e2e_latency_sum += e2e

    def summary(self, dropped: int) -> dict:
        """返回汇总指标字典，供日志打印与落盘。

        dropped: 队列丢帧数（来自 DropOldestQueue）
        capture_fps / keyframe_fps 的分母为采集阶段时长（capture_end - capture_start），
        而非流水线总墙钟，以反映真实的采集与入队速率。

        selector_fps 为纯处理耗时换算的吞吐（处理帧数 / 累计耗时），
        用于评估筛选算法本身的处理能力，与视频解码速度无关。
        """
        with self._lock:
            n = self.inference_count
            cap = self.capture_count
            samp = self.sample_count
            selector_count = self.selector_count
            selector_time = self.selector_time_sum
            selector_kept = self.selector_kept_count
            detector_count = self.detector_count
            detector_time = self.detector_time_sum
            insulator_frames = self.insulator_frames
            roi_count = self.roi_count

            avg_infer = self.inference_latency_sum / n if n else 0
            avg_det_ms = (detector_time / detector_count * 1000) if detector_count else 0
            avg_queue = self.queue_wait_sum / n if n else 0
            avg_e2e = self.e2e_latency_sum / n if n else 0

            capture_dur = (
                self.capture_end_sec - self.capture_start_sec
                if self.capture_start_sec and self.capture_end_sec
                else 0
            )

        # GPU 内存查询：仅在 summary 时一次性读取
        gpu_mem = 0
        gpu_mem_peak = 0
        try:
            import torch
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.memory_allocated() / 1024**3  # GB
                gpu_mem_peak = torch.cuda.max_memory_allocated() / 1024**3
        except Exception:
            pass

        return {
            # —— 采集与筛选（核心吞吐） ——
            "capture_duration_sec": round(capture_dur, 2),
            "capture_fps": round(cap / capture_dur, 2) if capture_dur else 0,
            "keyframe_fps": round(samp / capture_dur, 2) if capture_dur else 0,
            "selector_kept": selector_kept,
            "selector_fps": round(selector_count / selector_time, 1) if selector_time else 0,
            # —— 目标检测（YOLO-seg） ——
            "detector_latency_avg_ms": round(avg_det_ms, 2),
            "insulator_frames": insulator_frames,
            "roi_count": roi_count,
            # —— 推理与延迟 ——
            "inference_count": n,
            "inference_latency_avg_sec": round(avg_infer, 3),
            "e2e_latency_avg_sec": round(avg_e2e, 3),
            "queue_wait_avg_sec": round(avg_queue, 3),
            # —— 队列与资源 ——
            "dropped_frames": dropped,
            "gpu_mem_gb": round(gpu_mem, 3),
            "gpu_mem_peak_gb": round(gpu_mem_peak, 3),
        }
