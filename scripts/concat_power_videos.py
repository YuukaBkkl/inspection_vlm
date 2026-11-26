"""拼接 InspecSafe-V1 电力巡检可见光视频，模拟场景连续变化的真实巡检流。

从 DATA_PATH 下各巡检点的 Other_modalities 目录均匀抽取 power 视频，
统一分辨率与输出帧率后顺序拼接（OpenCV VideoWriter，无需 ffmpeg）。

运行方式（仓库根目录）：
    python scripts/concat_power_videos.py
    python scripts/concat_power_videos.py --count 4 --fps 30
"""

import argparse
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SOURCE_ROOT = r"D:\Git\xidian\InspecSafe-V1\DATA_PATH"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "videos"
DEFAULT_COUNT = 4
DEFAULT_FPS = 30.0
VIDEO_PATTERN = "*/*/power*/*-visible.mp4"   # {split}/{Other_modalities}/power-*/xxx-visible.mp4
FOURCC = "mp4v"


def discover_videos(source_root: Path) -> list[Path]:
    """收集所有 power 可见光视频，按路径排序保证可复现。"""
    return sorted(source_root.glob(VIDEO_PATTERN))


def pick_evenly(paths: list[Path], count: int) -> list[Path]:
    """在有序列表中均匀抽取 count 个元素，覆盖尽可能分散的巡检点。"""
    if count <= 0:
        raise ValueError(f"count 应为正数，实际 {count}")
    if count >= len(paths):
        return paths
    if count == 1:
        return [paths[0]]

    step = (len(paths) - 1) / (count - 1)
    return [paths[int(round(i * step))] for i in range(count)]


def probe(path: Path) -> dict:
    """读取视频的分辨率、帧率与帧数。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"无法打开视频：{path}")

    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    if info["fps"] <= 0 or info["frames"] <= 0:
        raise RuntimeError(f"视频元数据异常：{path} {info}")
    return info


def concat_videos(videos: list[Path], output_path: Path, out_fps: float) -> dict:
    """顺序拼接视频：统一分辨率，并按时间轴重采样到固定输出帧率。"""
    first_info = probe(videos[0])
    target_size = (first_info["width"], first_info["height"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*FOURCC),
        out_fps,
        target_size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建输出视频：{output_path}")

    input_frames = 0
    output_frames = 0
    try:
        for video in videos:
            info = probe(video)
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise RuntimeError(f"无法打开视频：{video}")

            acc = 0.0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break

                    if (frame.shape[1], frame.shape[0]) != target_size:
                        frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)

                    # 时间轴重采样：25fps -> 30fps 时按比例补帧，保持总时长
                    acc += out_fps
                    while acc >= info["fps"]:
                        writer.write(frame)
                        output_frames += 1
                        acc -= info["fps"]
                    input_frames += 1
            finally:
                cap.release()

            print(f"  + {video.parent.name}  fps={info['fps']:.2f} "
                  f"frames={info['frames']} size={info['width']}x{info['height']}")
    finally:
        writer.release()

    if output_frames == 0:
        raise RuntimeError("拼接结果为空，请检查输入视频")

    return {
        "input_frames": input_frames,
        "output_frames": output_frames,
        "duration_sec": output_frames / out_fps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="拼接 InspecSafe-V1 电力巡检视频")
    parser.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT,
                        help="InspecSafe-V1 DATA_PATH 根目录")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help="抽取的视频段数")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS,
                        help="输出帧率")
    parser.add_argument("--output", default=None,
                        help="输出文件路径（默认 data/videos/power_concat_<count>.mp4）")
    args = parser.parse_args()

    source_root = Path(args.source_root)
    if not source_root.exists():
        print(f"[错误] 数据源目录不存在：{source_root}")
        return 1

    videos = discover_videos(source_root)
    if not videos:
        print(f"[错误] 未在 {source_root} 找到 power 可见光视频")
        return 1

    selected = pick_evenly(videos, args.count)
    output_path = (Path(args.output) if args.output
                   else DEFAULT_OUTPUT_DIR / f"power_concat_{len(selected)}.mp4")

    print(f"数据源  : {source_root}")
    print(f"候选视频: {len(videos)} 段，抽取 {len(selected)} 段")
    print(f"输出    : {output_path}  fps={args.fps}")

    stats = concat_videos(selected, output_path, args.fps)

    # 回读校验：输出视频可解码且帧数一致
    out_info = probe(output_path)
    if out_info["frames"] != stats["output_frames"]:
        print(f"[警告] 回读帧数 {out_info['frames']} 与写入帧数 {stats['output_frames']} 不一致")

    print(f"完成    : 输入帧 {stats['input_frames']} -> 输出帧 {stats['output_frames']}，"
          f"时长 {stats['duration_sec']:.1f}s，回读帧数 {out_info['frames']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
