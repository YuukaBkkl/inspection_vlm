"""PipelineRunner 并发与同步行为单元测试（使用轻量 Mock 源与引擎）。"""

import time
import unittest

import numpy as np

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.inference.base import InferenceEngine, InferenceResult
from robot_inspection_vlm.pipeline.queues import DropOldestQueue
from robot_inspection_vlm.pipeline.runner import PipelineRunner


class _FakeSource(VideoSource):
    """可控帧序列的测试视频源。"""

    def __init__(self, num_frames: int = 3, frame_interval_sec: float = 0.05) -> None:
        super().__init__("fake://source")
        self._num_frames = num_frames
        self._frame_interval_sec = frame_interval_sec
        self._idx = 0
        self.open_time: float | None = None

    def open(self) -> None:
        self.open_time = time.perf_counter()
        self._idx = 0

    def read(self) -> FrameItem | None:
        if self._idx >= self._num_frames:
            return None
        self._idx += 1
        return FrameItem(
            frame_id=self._idx,
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            source="fake",
            wall_sec=time.time(),
            video_sec=self._idx * self._frame_interval_sec,
        )

    def close(self) -> None:
        pass


class _FakeEngine(InferenceEngine):
    """可模拟加载耗时或加载异常的测试推理引擎。"""

    def __init__(self, load_delay: float = 0.0, fail_on_load: bool = False) -> None:
        self._load_delay = load_delay
        self._fail_on_load = fail_on_load
        self.load_done_time: float | None = None

    def load(self) -> None:
        if self._load_delay > 0:
            time.sleep(self._load_delay)
        if self._fail_on_load:
            raise RuntimeError("模拟模型加载失败")
        self.load_done_time = time.perf_counter()

    def infer(
        self,
        images: list[np.ndarray],
        prompt: str,
        mode: str = "full",
        task: str | None = None,
        reference_size: tuple[int, int] | None = None,
    ) -> InferenceResult:
        return InferenceResult(text="ok", elapsed_sec=0.01, num_images=len(images))


class TestPipelineRunner(unittest.TestCase):
    """验证 model_ready 同步、异常传播与可中断睡眠。"""

    def test_capture_waits_for_model_ready(self) -> None:
        source = _FakeSource(num_frames=3, frame_interval_sec=0.02)
        engine = _FakeEngine(load_delay=0.25)
        results: list[dict] = []
        queue = DropOldestQueue(maxsize=2)

        runner = PipelineRunner(
            source=source,
            sampler=None,
            engine=engine,
            prompt="Describe",
            result_handler=lambda rec, _frame: results.append(rec),
            frames_queue=queue,
            pace_realtime=True,
        )
        runner.start()
        while runner.running:
            time.sleep(0.05)

        self.assertIsNotNone(source.open_time)
        self.assertIsNotNone(engine.load_done_time)
        self.assertGreaterEqual(source.open_time, engine.load_done_time)
        self.assertEqual(len(results), 3)
        self.assertEqual(queue.dropped, 0)

    def test_worker_exception_propagates_to_main_thread(self) -> None:
        source = _FakeSource(num_frames=5)
        engine = _FakeEngine(fail_on_load=True)
        queue = DropOldestQueue(maxsize=4)

        runner = PipelineRunner(
            source=source,
            sampler=None,
            engine=engine,
            prompt="Describe",
            result_handler=None,
            frames_queue=queue,
            pace_realtime=False,
        )
        runner.start()
        with self.assertRaisesRegex(RuntimeError, "模拟模型加载失败"):
            while runner.running:
                time.sleep(0.05)

        self.assertIsNone(source.open_time)

    def test_pace_realtime_stop_is_interruptible(self) -> None:
        source = _FakeSource(num_frames=5, frame_interval_sec=5.0)
        engine = _FakeEngine()
        queue = DropOldestQueue(maxsize=4)

        runner = PipelineRunner(
            source=source,
            sampler=None,
            engine=engine,
            prompt="Describe",
            result_handler=None,
            frames_queue=queue,
            pace_realtime=True,
        )
        runner.start()
        time.sleep(0.15)
        stop_start = time.perf_counter()
        runner.stop(join_timeout=1.0)
        stop_elapsed = time.perf_counter() - stop_start

        self.assertLess(stop_elapsed, 0.5)


if __name__ == "__main__":
    unittest.main()
