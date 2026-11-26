"""EVLM 帧筛选复现验证脚本：合成用例 + 真实视频参数实验。

合成用例覆盖任务文档 Step 2：
- 第一帧无条件保留；
- 完全相同的帧被丢弃；
- 颜色分布明显不同的帧被保留；
- 连续相似帧始终与"最近保留帧"比较；
- 被丢弃的帧不更新参考直方图。

真实视频覆盖 Step 3 / Step 4：data/videos 下全部视频，τ ∈ {0.90, 0.95, 0.98}，
输出总帧数、保留帧数、保留率与耗时。

运行方式（仓库根目录）：
    python scripts/frame_filter_test.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from robot_inspection_vlm.frame.frame_item import FrameItem                 # noqa: E402
from robot_inspection_vlm.frame.selector import (                           # noqa: E402
    HistogramSelector,
    _l2_normalize,
    _pearson_correlation,
    _rgb_histogram,
    filter_video,
)

# 任务文档规定的参数实验取值
EXPERIMENT_THRESHOLDS = (0.90, 0.95, 0.98)
VIDEO_GLOB = "*.mp4"

# 合成用例使用的颜色（OpenCV BGR）
RED_BGR = (0, 0, 255)
BLUE_BGR = (255, 0, 0)
ORANGE_BGR = (0, 128, 255)

# 合成图片尺寸：直方图与尺寸无关，取小图即可
IMAGE_SIZE = 64


def load_config() -> dict:
    with open(REPO_ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check(name: str, condition: bool, detail: str = "") -> bool:
    """打印单条用例结果，返回是否通过。"""
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))
    return bool(condition)


def solid_image(bgr: tuple[int, int, int]) -> np.ndarray:
    """生成纯色 BGR 图像。"""
    return np.full((IMAGE_SIZE, IMAGE_SIZE, 3), bgr, dtype=np.uint8)


def mostly_image(base: tuple[int, int, int], accent: tuple[int, int, int],
                 accent_fraction: float) -> np.ndarray:
    """以 base 为底色、按像素比例混入 accent 颜色，用于构造"相似但不相同"的帧。"""
    image = solid_image(base)
    flat = image.reshape(-1, 3)
    flat[: int(flat.shape[0] * accent_fraction)] = accent
    return image


def as_frame(image: np.ndarray, frame_id: int) -> FrameItem:
    return FrameItem(frame_id=frame_id, image=image)


def correlation(image_a: np.ndarray, image_b: np.ndarray, bins: int) -> float:
    """独立计算两张图片的直方图 Pearson 相关（用于校验参考帧状态）。"""
    hist_a = _l2_normalize(_rgb_histogram(image_a, bins))
    hist_b = _l2_normalize(_rgb_histogram(image_b, bins))
    return _pearson_correlation(hist_a, hist_b)


def test_synthetic(threshold: float, bins: int) -> bool:
    """Step 2：基础正确性用例。"""
    ok = True

    # 1) 首帧无条件保留
    selector = HistogramSelector(threshold=threshold, bins_per_channel=bins)
    first = as_frame(solid_image(RED_BGR), 1)
    kept = selector.select(first)
    ok &= check("首帧无条件保留", kept and first.extra["hist_corr"] is None,
                f"kept={kept} corr={first.extra['hist_corr']}")

    # 2) 完全相同帧丢弃
    second = as_frame(solid_image(RED_BGR), 2)
    kept = selector.select(second)
    ok &= check("完全相同的帧被丢弃", not kept,
                f"corr={second.extra['hist_corr']:.4f}")

    # 3) 颜色分布明显不同帧保留
    third = as_frame(solid_image(BLUE_BGR), 3)
    kept = selector.select(third)
    ok &= check("颜色分布明显不同的帧被保留", kept,
                f"corr={third.extra['hist_corr']:.4f}")

    # 4) 连续相似帧：始终与最近保留帧比较
    selector = HistogramSelector(threshold=threshold, bins_per_channel=bins)
    base = solid_image(RED_BGR)
    selector.select(as_frame(base, 1))
    similar_a = mostly_image(RED_BGR, ORANGE_BGR, 0.02)
    similar_b = mostly_image(RED_BGR, ORANGE_BGR, 0.05)
    kept_a = selector.select(as_frame(similar_a, 2))
    kept_b = selector.select(as_frame(similar_b, 3))
    ok &= check("连续相似帧均被丢弃（与最近保留帧比较）",
                not kept_a and not kept_b)

    # 5) 被丢弃帧不更新参考直方图
    # A 保留；A1 与 A 高度相似（丢弃）；X 与 A1 相关 >= τ、与 A 相关 < τ。
    # 若参考帧被错误更新为 A1，X 会被丢弃；正确实现下 X 必须保留。
    selector = HistogramSelector(threshold=threshold, bins_per_channel=bins)
    frame_a = solid_image(RED_BGR)
    frame_a1 = mostly_image(RED_BGR, ORANGE_BGR, 0.10)
    frame_x = mostly_image(RED_BGR, ORANGE_BGR, 0.30)

    keep_a = selector.select(as_frame(frame_a, 1))
    keep_a1 = selector.select(as_frame(frame_a1, 2))
    x = as_frame(frame_x, 3)
    keep_x = selector.select(x)

    corr_x_a = correlation(frame_x, frame_a, bins)
    corr_x_a1 = correlation(frame_x, frame_a1, bins)
    ok &= check("被丢弃帧不更新参考直方图",
                keep_a and not keep_a1 and keep_x
                and abs(x.extra["hist_corr"] - corr_x_a) < 1e-6,
                f"corr(X,A)={corr_x_a:.4f} corr(X,A1)={corr_x_a1:.4f} "
                f"recorded={x.extra['hist_corr']:.4f}")

    # 6) 视频无法打开时抛异常
    missing = REPO_ROOT / "data" / "videos" / "__not_exist__.mp4"
    try:
        filter_video(str(missing), threshold=threshold, bins_per_channel=bins)
        ok &= check("无法打开视频时抛出 RuntimeError", False)
    except RuntimeError:
        ok &= check("无法打开视频时抛出 RuntimeError", True)

    return ok


def run_video_experiment(selector_cfg: dict, video_dir: Path) -> bool:
    """Step 3 / Step 4：真实视频 + 多阈值参数实验。"""
    videos = sorted(video_dir.glob(VIDEO_GLOB))
    if not videos:
        print(f"[SKIP] {video_dir} 下没有匹配 {VIDEO_GLOB} 的视频")
        return True

    threshold = float(selector_cfg["threshold"])
    bins = int(selector_cfg["bins_per_channel"])
    thresholds = sorted({threshold, *EXPERIMENT_THRESHOLDS})

    for video in videos:
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        for tau in thresholds:
            start = time.perf_counter()
            keyframes, indices = filter_video(
                str(video), threshold=tau, bins_per_channel=bins
            )
            elapsed = time.perf_counter() - start
            retention = len(indices) / total * 100 if total else 0.0
            print(f"  {video.name:12s} τ={tau:.2f}  总帧数≈{total:4d}  "
                  f"保留={len(keyframes):3d}  保留率={retention:5.1f}%  "
                  f"耗时={elapsed:.3f}s  indices={indices}")
    return True


def main() -> int:
    cfg = load_config()
    selector_cfg = cfg["selector"]
    threshold = float(selector_cfg["threshold"])
    bins = int(selector_cfg["bins_per_channel"])

    print("===== 合成用例 =====")
    ok = test_synthetic(threshold=threshold, bins=bins)

    print("===== 真实视频参数实验 =====")
    video_dir = (REPO_ROOT / cfg["video_source"]).parent
    ok &= run_video_experiment(selector_cfg, video_dir)

    print("===== 结果 =====")
    print("全部通过" if ok else "存在失败用例")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
