"""目标检测与 ROI 分割模块：基于 YOLO-seg 检测绝缘子并裁剪局部 ROI。

职责边界：
- 仅在推理线程内调用（load 一次常驻显存，detect 串行执行）；
- 输入与输出图像均为 OpenCV BGR numpy 数组，不感知 VLM 与任务 prompt；
- 通过 config 控制目标类别过滤、Top-K 截断、ROI 外扩与掩码去背景开关。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time

import cv2
import numpy as np

from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DetectionResult:
    """单个检测目标的结构化信息。"""

    bbox: tuple[int, int, int, int]     # (x1, y1, x2, y2) 原图整数像素坐标
    confidence: float
    class_name: str
    roi_image: np.ndarray | None = None  # 裁剪后的 BGR ROI 图像（未裁剪时为 None）


@dataclass
class DetectorOutput:
    """单帧检测输出：按置信度降序截断后的目标列表及检测耗时。"""

    detections: list[DetectionResult]
    elapsed_sec: float


class BaseDetector(ABC):
    """目标检测/分割器抽象基类。"""

    @abstractmethod
    def load(self) -> None:
        """加载检测模型到目标设备，仅在线程启动时调用一次。"""
        raise NotImplementedError

    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> DetectorOutput:
        """对单帧 BGR 图像执行检测，返回过滤并排序后的目标列表。"""
        raise NotImplementedError


def extract_roi(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: float = 0.1,
    mask: np.ndarray | None = None,
    apply_mask: bool = False,
) -> np.ndarray:
    """按 bbox 外扩裁剪 BGR 图像，可选利用分割掩码将背景置黑。"""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pad_x = int(bw * padding)
    pad_y = int(bh * padding)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)

    roi = image_bgr[cy1:cy2, cx1:cx2].copy()
    if apply_mask and mask is not None and roi.size > 0:
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(
                mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
            )
        roi_mask = mask[cy1:cy2, cx1:cx2] > 0
        roi[~roi_mask] = 0
    return roi


class YOLOSegDetector(BaseDetector):
    """基于 Ultralytics YOLO-seg 的绝缘子检测与 ROI 分割器。"""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        conf_threshold: float = 0.25,
        target_classes: list[str] | None = None,
        max_rois: int = 1,
        crop_roi: bool = True,
        roi_padding: float = 0.1,
        apply_mask: bool = False,
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._conf_threshold = conf_threshold
        self._target_classes = (
            {c.strip().lower() for c in target_classes}
            if target_classes else None
        )
        self._max_rois = max(1, max_rois)
        self._crop_roi = crop_roi
        self._roi_padding = roi_padding
        self._apply_mask = apply_mask
        self._model = None

    def load(self) -> None:
        """加载 YOLO-seg 权重；CUDA 不可用时回退 CPU。"""
        if self._model is not None:
            raise RuntimeError("检测模型已加载，load() 只允许调用一次")

        import torch
        from ultralytics import YOLO

        if self._device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA 不可用，YOLO-seg 回退到 CPU")
            self._device = "cpu"

        logger.info("加载 YOLO-seg 模型 %s -> %s", self._model_path, self._device)
        self._model = YOLO(self._model_path)

    def detect(self, image_bgr: np.ndarray) -> DetectorOutput:
        """执行 YOLO-seg 推理，按类别过滤、置信度降序取 Top-K 并提取 ROI。"""
        if self._model is None:
            raise RuntimeError("检测模型尚未加载，请先调用 load()")

        start = time.perf_counter()
        results = self._model.predict(
            source=image_bgr,
            conf=self._conf_threshold,
            device=self._device,
            verbose=False,
        )
        result = results[0]

        candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray | None]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy_list = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy().astype(int)
            masks_data = (
                result.masks.data.cpu().numpy()
                if result.masks is not None else None
            )
            names = result.names or {}

            for idx, (box, conf, cls_id) in enumerate(zip(xyxy_list, confs, clss)):
                cls_name = str(names.get(int(cls_id), cls_id))
                if self._target_classes is not None and cls_name.lower() not in self._target_classes:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                if x2 <= x1 or y2 <= y1:
                    continue
                mask = masks_data[idx] if masks_data is not None else None
                candidates.append((float(conf), (x1, y1, x2, y2), cls_name, mask))

        # 按置信度降序取 Top-K
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:self._max_rois]

        detections: list[DetectionResult] = []
        for conf, bbox, cls_name, mask in selected:
            roi_image = (
                extract_roi(
                    image_bgr,
                    bbox=bbox,
                    padding=self._roi_padding,
                    mask=mask,
                    apply_mask=self._apply_mask,
                )
                if self._crop_roi else None
            )
            detections.append(
                DetectionResult(
                    bbox=bbox,
                    confidence=conf,
                    class_name=cls_name,
                    roi_image=roi_image,
                )
            )

        elapsed = time.perf_counter() - start
        return DetectorOutput(detections=detections, elapsed_sec=elapsed)
