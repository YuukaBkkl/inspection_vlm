"""阶段三验证脚本：本地视频 + selector 筛选 + 线程流水线 + 报告落盘 + 性能统计。

线程模型（2 线程 1 队列）：
- 采集线程：VideoFileSource.read() -> sampler(可选) -> selector(默认) -> frames_queue.put()
- 推理线程：frames_queue.get() -> engine.infer() -> ReportWriter.on_result()

验证目标：
- 采集与推理解耦：读帧节奏不再被推理耗时绑死；
- 模型只加载一次（worker 线程启动时 load）；
- selector 内容筛选按 config 开关；
- 队列满时丢最旧帧，保证处理最新画面；
- 优雅退出：EOF 自然结束 / Ctrl+C 停止；
- 结果落盘由 postprocess.ReportWriter 负责：每次运行独立目录，
  含 results.jsonl、report.md、evidence/ 证据帧；
- 性能指标汇总：Capture FPS / Keyframe FPS / Selector FPS / Inference Latency /
  Queue Wait / E2E Latency / Dropped Frames / GPU Memory。

运行方式（仓库根目录）：
    python scripts/video_pipeline_test.py [video_path]

不传参数时默认使用 configs/default.yaml 的 video_source。
输出目录：configs/default.yaml 的 output.runs_dir/<run_id>/
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from robot_inspection_vlm.capture.video import VideoFileSource        # noqa: E402
from robot_inspection_vlm.frame.frame_item import FrameItem            # noqa: E402
from robot_inspection_vlm.frame.sampler import IntervalSampler         # noqa: E402
from robot_inspection_vlm.frame.selector import (                       # noqa: E402
    DEFAULT_BINS_PER_CHANNEL,
    DEFAULT_THRESHOLD,
    HistogramSelector,
)
from robot_inspection_vlm.inference.smolvlm_engine import SmolVLMEngine  # noqa: E402
from robot_inspection_vlm.pipeline.queues import DropOldestQueue       # noqa: E402
from robot_inspection_vlm.pipeline.runner import PipelineRunner       # noqa: E402
from robot_inspection_vlm.postprocess.report import ReportWriter       # noqa: E402
from robot_inspection_vlm.utils.logger import get_logger               # noqa: E402
from robot_inspection_vlm.utils.stats import PipelineStats             # noqa: E402

logger = get_logger("robot_inspection_vlm.scripts.video_pipeline_test")

DEFAULT_PROMPT = "Describe this image."   # 英文 prompt：描述这张图片


def load_config() -> dict:
    cfg_path = REPO_ROOT / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_result_handler(writer: ReportWriter, counter: dict):
    """把 postprocess 落盘与终端进度打印组合成推理回调。"""
    def _handler(record: dict, frame: FrameItem) -> None:
        writer.on_result(record, frame)
        counter["keyframes"] += 1
        preview = record["text"][:80].replace("\n", " ")
        print(f"[keyframe {counter['keyframes']:3d}"
              f"  t={record['video_sec'] or record['wall_sec'] or 0:.1f}s"
              f"  infer={record['inference_latency_sec']:.2f}s] {preview}...")
    return _handler


def print_summary(summary: dict) -> None:
    """按重要性顺序打印性能指标汇总。"""
    logger.info("===== 性能指标 =====")
    logger.info("Capture Duration      : %.2fs", summary["capture_duration_sec"])
    logger.info("Capture FPS           : %.2f", summary["capture_fps"])
    logger.info("Keyframe FPS          : %.2f", summary["keyframe_fps"])
    logger.info("Keyframes             : %d", summary["selector_kept"])
    logger.info("Selector FPS          : %.1f", summary["selector_fps"])
    logger.info("Inference Count       : %d", summary["inference_count"])
    logger.info("Inference Latency     : %.3fs", summary["inference_latency_avg_sec"])
    logger.info("E2E Latency           : %.3fs", summary["e2e_latency_avg_sec"])
    logger.info("Queue Wait            : %.3fs", summary["queue_wait_avg_sec"])
    logger.info("Dropped Frames        : %d", summary["dropped_frames"])
    logger.info("GPU Memory            : %.3f GB", summary["gpu_mem_gb"])
    logger.info("GPU Memory Peak       : %.3f GB", summary["gpu_mem_peak_gb"])


def main() -> None:
    cfg = load_config()
    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / cfg["video_source"]
    video_path = video_path if video_path.is_absolute() else (REPO_ROOT / video_path)

    inf_cfg = cfg["inference"]
    engine = SmolVLMEngine(
        model_path=str(REPO_ROOT / inf_cfg["model_path"]),
        device=inf_cfg["device"],
        max_new_tokens=int(inf_cfg["max_new_tokens"]),
    )

    # 时间采样保留为可选能力，默认关闭；selector 默认启用
    sampler_cfg = cfg.get("sampler", {})
    sampler = (
        IntervalSampler(interval_sec=float(sampler_cfg["interval_sec"]))
        if sampler_cfg.get("enabled", False) else None
    )

    selector_cfg = cfg.get("selector", {})
    selector_enabled = bool(selector_cfg.get("enabled", False))
    selector_threshold = float(selector_cfg.get("threshold", DEFAULT_THRESHOLD))
    selector_bins = int(selector_cfg.get("bins_per_channel", DEFAULT_BINS_PER_CHANNEL))
    selector = (
        HistogramSelector(threshold=selector_threshold, bins_per_channel=selector_bins)
        if selector_enabled else None
    )

    source = VideoFileSource(str(video_path))
    frames_queue = DropOldestQueue(maxsize=int(cfg["queues"]["frames_maxsize"]), name="frames")

    meta = {
        "视频源": str(video_path),
        "启动时间": datetime.now().isoformat(timespec="seconds"),
        "prompt": DEFAULT_PROMPT,
        "模型": inf_cfg["model_path"],
        "设备": inf_cfg["device"],
        "selector": (
            f"τ={selector_threshold:.2f}, bins={selector_bins}"
            if selector_enabled else "关闭"
        ),
    }
    writer = ReportWriter(runs_dir=REPO_ROOT / cfg["output"]["runs_dir"], meta=meta)

    stats = PipelineStats()
    counter = {"keyframes": 0}
    handler = make_result_handler(writer, counter)

    runner = PipelineRunner(
        source=source, sampler=sampler, engine=engine,
        prompt=DEFAULT_PROMPT, result_handler=handler,
        frames_queue=frames_queue,
        pace_realtime=bool(cfg.get("capture", {}).get("pace_realtime", True)),
        stats=stats,
        selector=selector,
    )

    logger.info("===== 开始 =====")
    logger.info("视频       : %s", video_path)
    logger.info("内容筛选   : %s", meta["selector"])
    logger.info("队列容量   : %d", cfg["queues"]["frames_maxsize"])
    logger.info("运行目录   : %s", writer.run_dir)

    start_wall = time.perf_counter()
    runner.start()

    try:
        while runner.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("收到 Ctrl+C，正在优雅退出...")
        runner.stop()

    total_wall = time.perf_counter() - start_wall

    logger.info("===== 结束 =====")
    logger.info("关键帧数   : %d", counter["keyframes"])
    logger.info("墙钟总时长 : %.1fs", total_wall)

    summary = stats.summary(frames_queue.dropped)
    print_summary(summary)
    report_path = writer.finish(summary, meta)
    logger.info("JSONL      : %s", writer.results_path)
    logger.info("巡检报告   : %s", report_path)


if __name__ == "__main__":
    main()
