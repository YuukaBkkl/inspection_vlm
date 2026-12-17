"""YOLO-seg 检测路由、ROI 裁剪与多 ROI 报告落盘单元测试。"""

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from robot_inspection_vlm.capture.base import VideoSource
from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.inference.base import InferenceEngine, InferenceResult
from robot_inspection_vlm.inference.detector import (
    BaseDetector,
    DetectionResult,
    DetectorOutput,
    extract_roi,
)
from robot_inspection_vlm.inference.smolvlm_engine import (
    estimate_tile_count,
    select_adaptive_edge,
)
from robot_inspection_vlm.pipeline.queues import DropOldestQueue
from robot_inspection_vlm.pipeline.runner import PipelineRunner
from robot_inspection_vlm.postprocess.report import ReportWriter
from robot_inspection_vlm.utils.stats import PipelineStats


class _SingleFrameSource(VideoSource):
    def __init__(self, image: np.ndarray) -> None:
        super().__init__("fake://single")
        self._image = image
        self._sent = False

    def open(self) -> None:
        self._sent = False

    def read(self) -> FrameItem | None:
        if self._sent:
            return None
        self._sent = True
        return FrameItem(
            frame_id=1,
            image=self._image,
            source="fake",
            wall_sec=time.time(),
            video_sec=0.0,
        )

    def close(self) -> None:
        pass


class _RecordingEngine(InferenceEngine):
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], str, str, str | None]] = []

    def load(self) -> None:
        pass

    def infer(
        self,
        images: list[np.ndarray],
        prompt: str,
        mode: str = "full",
        task: str | None = None,
        reference_size: tuple[int, int] | None = None,
    ) -> InferenceResult:
        self.calls.append((images[0].shape, prompt, mode, task))
        return InferenceResult(text=f"res:{task}:{mode}", elapsed_sec=0.01, num_images=len(images))


class _FakeDetector(BaseDetector):
    def __init__(self, detections: list[DetectionResult]) -> None:
        self._detections = detections

    def load(self) -> None:
        pass

    def detect(self, image_bgr: np.ndarray) -> DetectorOutput:
        return DetectorOutput(detections=self._detections, elapsed_sec=0.005)


class TestDetectorRouting(unittest.TestCase):
    """验证 extract_roi、任务路由、infer_full_on_detection 与多 ROI 证据图命名。"""

    def test_extract_roi_with_padding_and_mask(self) -> None:
        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:50, 30:50] = 1

        roi_plain = extract_roi(img, bbox=(20, 20, 60, 60), padding=0.1, apply_mask=False)
        self.assertEqual(roi_plain.shape, (48, 48, 3))
        self.assertTrue(np.all(roi_plain == 255))

        roi_masked = extract_roi(
            img, bbox=(20, 20, 60, 60), padding=0.1, mask=mask, apply_mask=True
        )
        self.assertEqual(roi_masked.shape, (48, 48, 3))
        self.assertEqual(int(roi_masked[0, 0, 0]), 0)
        self.assertEqual(int(roi_masked[20, 20, 0]), 255)

    def test_routing_with_and_without_detection(self) -> None:
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        roi = np.zeros((40, 50, 3), dtype=np.uint8)
        prompts = {
            "safety_inspection": "prompt_safety",
            "insulator_defect": "prompt_defect",
        }

        # 1) 有检测结果且 infer_full_on_detection=False：仅推理 ROI
        engine = _RecordingEngine()
        detector = _FakeDetector([
            DetectionResult(bbox=(10, 10, 60, 50), confidence=0.9, class_name="insulator", roi_image=roi)
        ])
        records: list[dict] = []
        runner = PipelineRunner(
            source=_SingleFrameSource(img),
            sampler=None,
            engine=engine,
            prompt="fallback",
            result_handler=lambda rec, _f: records.append(rec),
            frames_queue=DropOldestQueue(maxsize=4),
            pace_realtime=False,
            detector=detector,
            prompts=prompts,
            infer_full_on_detection=False,
        )
        runner.start()
        while runner.running:
            time.sleep(0.02)

        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(engine.calls[0], ((40, 50, 3), "prompt_defect", "roi", "insulator_defect"))
        self.assertEqual(records[0]["task"], "insulator_defect")
        self.assertEqual(records[0]["roi_index"], 0)

        # 2) 无检测结果：回退整图 safety_inspection
        engine2 = _RecordingEngine()
        detector2 = _FakeDetector([])
        records2: list[dict] = []
        runner2 = PipelineRunner(
            source=_SingleFrameSource(img),
            sampler=None,
            engine=engine2,
            prompt="fallback",
            result_handler=lambda rec, _f: records2.append(rec),
            frames_queue=DropOldestQueue(maxsize=4),
            pace_realtime=False,
            detector=detector2,
            prompts=prompts,
        )
        runner2.start()
        while runner2.running:
            time.sleep(0.02)

        self.assertEqual(len(engine2.calls), 1)
        self.assertEqual(engine2.calls[0], ((100, 120, 3), "prompt_safety", "full", "safety_inspection"))
        self.assertEqual(records2[0]["task"], "safety_inspection")

    def test_infer_full_on_detection_and_report_evidence_names(self) -> None:
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        roi = np.ones((30, 30, 3), dtype=np.uint8) * 128
        engine = _RecordingEngine()
        detector = _FakeDetector([
            DetectionResult(bbox=(10, 10, 40, 40), confidence=0.88, class_name="vase", roi_image=roi)
        ])
        stats = PipelineStats()

        with tempfile.TemporaryDirectory() as tmpdir:
            writer = ReportWriter(runs_dir=Path(tmpdir), run_id="test_run")
            runner = PipelineRunner(
                source=_SingleFrameSource(img),
                sampler=None,
                engine=engine,
                prompt="fallback",
                result_handler=writer.on_result,
                frames_queue=DropOldestQueue(maxsize=4),
                pace_realtime=False,
                stats=stats,
                detector=detector,
                prompts={"safety_inspection": "s", "insulator_defect": "d"},
                infer_full_on_detection=True,
            )
            runner.start()
            while runner.running:
                time.sleep(0.02)

            summary = stats.summary(dropped=0)
            report_path = writer.finish(summary)
            self.assertTrue(report_path.exists())
            self.assertTrue((writer.run_dir / "evidence" / "frame_000001.jpg").exists())
            self.assertTrue((writer.run_dir / "evidence" / "frame_000001_roi_0.jpg").exists())
            self.assertEqual(summary["insulator_frames"], 1)
            self.assertEqual(summary["roi_count"], 1)


class TestAdaptiveProcessor(unittest.TestCase):
    """验证 4 档自适应 longest_edge 选择与防反超降档保护。"""

    def test_four_tiers_without_reference(self) -> None:
        self.assertEqual(select_adaptive_edge(300, 200), 512)
        self.assertEqual(select_adaptive_edge(800, 600), 1024)
        self.assertEqual(select_adaptive_edge(1200, 900), 1536)
        self.assertEqual(select_adaptive_edge(1800, 1200), 2048)
        self.assertEqual(select_adaptive_edge(4000, 1382), 2048)

    def test_downgrade_when_roi_tiles_exceed_full_frame(self) -> None:
        # 2560x1600 @2048 -> 13 tiles; 1600x1600 @2048 -> 17 tiles（反超整图）
        full_tiles = estimate_tile_count(2560, 1600, 2048)
        self.assertEqual(full_tiles, 13)
        self.assertEqual(estimate_tile_count(1600, 1600, 2048), 17)

        # 触发降档：1536 -> 3x3+1 = 10 tiles <= 13
        edge = select_adaptive_edge(1600, 1600, reference_size=(2560, 1600))
        self.assertEqual(edge, 1536)
        self.assertLessEqual(estimate_tile_count(1600, 1600, edge), full_tiles)


if __name__ == "__main__":
    unittest.main()
