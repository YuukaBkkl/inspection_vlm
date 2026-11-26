"""基于内容的帧筛选：复现 EVLM 的 RGB 直方图相关性算法。

论文依据：EVLM (IEEE EDGE 2026) Algorithm 1 Phase 1 与 Section V-E。
- 每帧计算 RGB 3D 直方图（512 bins），展平后做 L2 归一化；
- 与"最近一次被保留的关键帧"直方图 h_prev 计算 Pearson 相关系数 ρ；
- ρ < τ 时保留当前帧并更新 h_prev，否则丢弃且 h_prev 不变；
- 第一帧无条件保留并初始化 h_prev。

实现假设（论文未明确，复现时自行约定）：
1. 512 bins 按 RGB 三通道各 8 bins 划分，即 8×8×8；
2. 直方图标准差为 0 时 Pearson 相关系数无定义，取 ρ = 0.0（倾向保留）；
3. 返回的帧索引为 OpenCV 解码顺序的 0 基索引。

筛选只做廉价 CPU 计算，不在此层调用任何模型。
"""

import time

import cv2
import numpy as np

from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)

# 论文参数：τ = 0.95，512 bins（8×8×8）。默认值仅作接口兜底，流水线从 config 注入。
DEFAULT_THRESHOLD = 0.95
DEFAULT_BINS_PER_CHANNEL = 8
_PIXEL_RANGE = (0, 256)   # 每个通道的像素取值区间 [0, 256)


class BaseSelector:
    """帧筛选器抽象接口。"""

    def select(self, frame: FrameItem) -> bool:
        """返回 True 表示该帧值得送入推理队列。

        frame: FrameItem，筛选结论可写入 frame.extra（如 hist_corr）。
        """
        raise NotImplementedError


def _rgb_histogram(image_bgr: np.ndarray, bins_per_channel: int) -> np.ndarray:
    """计算 BGR 图像的 3D RGB 直方图并展平。

    OpenCV 默认 BGR，需先转 RGB；范围按通道展开为 [0,256)×3。
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("图像为空，无法计算直方图")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"期望 HxWx3 的 BGR 图像，实际 shape={image_bgr.shape}")

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hist = cv2.calcHist(
        [rgb], [0, 1, 2], None,
        [bins_per_channel] * 3,
        list(_PIXEL_RANGE) * 3,
    )
    return hist.flatten()


def _l2_normalize(hist: np.ndarray) -> np.ndarray:
    """直方图 L2 归一化；全零直方图原样返回，避免除零。"""
    hist = hist.astype(np.float64)
    norm = np.linalg.norm(hist)
    if norm <= 0:
        return hist
    return hist / norm


def _pearson_correlation(current: np.ndarray, reference: np.ndarray) -> float:
    """计算两个等长向量的 Pearson 相关系数。

    任一向量的标准差为 0 时相关系数无定义，返回 0.0（视为不相关，倾向保留）。
    """
    if current.shape != reference.shape:
        raise ValueError(
            f"直方图维度不一致：{current.shape} vs {reference.shape}"
        )

    current_centered = current - current.mean()
    reference_centered = reference - reference.mean()
    denominator = np.linalg.norm(current_centered) * np.linalg.norm(reference_centered)
    if denominator <= 0:
        return 0.0
    return float(np.dot(current_centered, reference_centered) / denominator)


class HistogramSelector(BaseSelector):
    """EVLM 直方图相关性筛选器：保留与最近保留帧差异足够的帧。

    有状态对象：内部维护 h_prev，只随"被保留帧"更新。
    视频源切换或跳转后需调用 reset()。
    """

    def __init__(self, threshold: float = DEFAULT_THRESHOLD,
                 bins_per_channel: int = DEFAULT_BINS_PER_CHANNEL) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold 应在 [0,1]，实际 {threshold}")
        if bins_per_channel <= 0:
            raise ValueError(f"bins_per_channel 应为正数，实际 {bins_per_channel}")

        self._threshold = threshold
        self._bins_per_channel = bins_per_channel
        self._ref_hist: np.ndarray | None = None

    def select(self, frame: FrameItem) -> bool:
        """筛选单帧；相关系数写入 frame.extra["hist_corr"]（首帧为 None）。"""
        keep, corr = self.select_image(frame.image)
        frame.extra["hist_corr"] = corr
        return keep

    def select_image(self, image_bgr: np.ndarray) -> tuple[bool, float | None]:
        """对裸 BGR 图像做筛选，返回 (是否保留, 相关系数)。

        首帧无参考直方图，无条件保留并初始化 h_prev；
        被丢弃的帧不会更新 h_prev。
        """
        hist = _l2_normalize(_rgb_histogram(image_bgr, self._bins_per_channel))

        if self._ref_hist is None:
            self._ref_hist = hist
            return True, None

        corr = _pearson_correlation(hist, self._ref_hist)
        if corr < self._threshold:
            self._ref_hist = hist
            return True, corr
        return False, corr

    def reset(self) -> None:
        """清空参考直方图（视频源切换 / 跳转后调用）。"""
        self._ref_hist = None


def filter_video(
    video_path: str,
    threshold: float = DEFAULT_THRESHOLD,
    bins_per_channel: int = DEFAULT_BINS_PER_CHANNEL,
) -> tuple[list, list]:
    """离线筛选视频关键帧（EVLM 复现入口）。

    Returns:
        keyframes: 保留帧的 BGR 图像列表
        indices:   原始视频中对应的 0 基帧索引

    记录并打印总帧数、保留帧数、耗时与保留率。
    视频无法打开抛 RuntimeError，无可解码帧抛 ValueError。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    selector = HistogramSelector(threshold=threshold, bins_per_channel=bins_per_channel)
    keyframes: list = []
    indices: list = []
    total = 0
    start = time.perf_counter()

    try:
        while True:
            ok, image = cap.read()
            if not ok or image is None:
                break
            keep, _ = selector.select_image(image)
            if keep:
                keyframes.append(image)
                indices.append(total)   # 当前帧解码顺序的 0 基索引
            total += 1
    finally:
        cap.release()

    elapsed = time.perf_counter() - start
    if total == 0:
        raise ValueError(f"视频无可解码帧：{video_path}")

    retention = len(keyframes) / total * 100
    logger.info(
        "帧筛选完成：视频=%s 总帧数=%d 保留帧数=%d 保留率=%.2f%% 耗时=%.3fs",
        video_path, total, len(keyframes), retention, elapsed,
    )
    return keyframes, indices
