"""阶段三验证脚本：本地视频 + 采样 + 线程流水线 + JSONL 落盘 + 性能统计。

线程模型（2 线程 1 队列）：
- 采集线程：VideoFileSource.read() -> sampler -> frames_queue.put()
- 推理线程：frames_queue.get() -> engine.infer() -> result_handler(写 JSONL)

验证目标：
- 采集与推理解耦：读帧节奏不再被推理耗时绑死；
- 模型只加载一次（worker 线程启动时 load）；
- 队列满时丢最旧帧，保证处理最新画面；
- 优雅退出：EOF 自然结束 / Ctrl+C 停止；
- JSONL 完整落盘，每行含帧元数据 + 延迟指标 + 模型输出；
- 性能指标汇总：Capture FPS / Sampling FPS / Inference Latency /
  Queue Wait / E2E Latency / Dropped Frames / GPU Memory。

JSONL 字段分组（可读性设计）：
  身份 -> 时间戳 -> 延迟指标 -> 模型输出 -> 状态
  便于人工查看，也便于后续 parser 按字段名消费。

运行方式（仓库根目录）：
    python scripts/video_pipeline_test.py [video_path] [interval_sec]

不传参数时默认使用 configs/default.yaml 的 video_source / sampler.interval_sec。
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from robot_inspection_vlm.capture.video import VideoFileSource        # noqa: E402
from robot_inspection_vlm.frame.sampler import IntervalSampler         # noqa: E402
from robot_inspection_vlm.inference.smolvlm_engine import SmolVLMEngine  # noqa: E402
from robot_inspection_vlm.pipeline.queues import DropOldestQueue       # noqa: E402
from robot_inspection_vlm.pipeline.runner import PipelineRunner       # noqa: E402
from robot_inspection_vlm.utils.logger import get_logger               # noqa: E402
from robot_inspection_vlm.utils.stats import PipelineStats             # noqa: E402

logger = get_logger("robot_inspection_vlm.scripts.video_pipeline_test")

DEFAULT_PROMPT = "Describe this image."   # 英文 prompt：描述这张图片


def load_config() -> dict:
    cfg_path = REPO_ROOT / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def result_handler(jsonl_path: Path, counter: dict):
    """结果回调：写 JSONL + 更新计数器。"""
    def _handler(record: dict) -> None:
        write_jsonl(jsonl_path, record)
        counter["sampled"] += 1
        preview = record["text"][:80].replace("\n", " ")
        print(f"[sample {counter['sampled']:3d}  t={record['video_sec'] or record['wall_sec'] or 0:.1f}s"
              f"  infer={record['inference_latency_sec']:.2f}s"
              f"  wait={record['queue_wait_sec']:.2f}s] {preview}...")
    return _handler


def print_summary(stats: PipelineStats, dropped: int) -> dict:
    """打印性能指标汇总表，返回汇总字典供 JSONL 落盘。"""
    s = stats.summary(dropped)
    logger.info("===== 性能指标 =====")
    logger.info("Capture FPS           : %.2f", s["capture_fps"])
    logger.info("Sampling FPS          : %.2f", s["sampling_fps"])
    logger.info("Capture Duration      : %.2fs", s["capture_duration_sec"])
    logger.info("Inference Count       : %d", s["inference_count"])
    logger.info("Inference Latency     : %.3fs", s["inference_latency_avg_sec"])
    logger.info("Queue Wait            : %.3fs", s["queue_wait_avg_sec"])
    logger.info("E2E Latency           : %.3fs", s["e2e_latency_avg_sec"])
    logger.info("Dropped Frames        : %d", s["dropped_frames"])
    logger.info("GPU Memory            : %.3f GB", s["gpu_mem_gb"])
    logger.info("GPU Memory Peak       : %.3f GB", s["gpu_mem_peak_gb"])
    return s


def write_summary_to_jsonl(path: Path, summary: dict) -> None:
    """将性能汇总写入 JSONL 最后一行，以 type=summary 标记区分帧记录。"""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "summary", **summary}, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = load_config()
    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / cfg["video_source"]
    video_path = video_path if video_path.is_absolute() else (REPO_ROOT / video_path)
    interval_sec = float(sys.argv[2]) if len(sys.argv) > 2 else float(cfg["sampler"]["interval_sec"])

    inf_cfg = cfg["inference"]
    engine = SmolVLMEngine(
        model_path=str(REPO_ROOT / inf_cfg["model_path"]),
        device=inf_cfg["device"],
        max_new_tokens=int(inf_cfg["max_new_tokens"]),
    )

    sampler = IntervalSampler(interval_sec=interval_sec)
    source = VideoFileSource(str(video_path))
    frames_queue = DropOldestQueue(maxsize=int(cfg["queues"]["frames_maxsize"]), name="frames")

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = REPO_ROOT / cfg["output"]["results_dir"] / f"run_{ts_tag}.jsonl"

    stats = PipelineStats()
    counter = {"sampled": 0}
    handler = result_handler(jsonl_path, counter)

    runner = PipelineRunner(
        source=source, sampler=sampler, engine=engine,
        prompt=DEFAULT_PROMPT, result_handler=handler,
        frames_queue=frames_queue,
        pace_realtime=bool(cfg.get("capture", {}).get("pace_realtime", True)),
        stats=stats,
    )

    logger.info("===== 开始 =====")
    logger.info("视频       : %s", video_path)
    logger.info("采样间隔   : %.2fs", interval_sec)
    logger.info("队列容量   : %d", cfg["queues"]["frames_maxsize"])
    logger.info("JSONL 路径 : %s", jsonl_path)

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
    logger.info("采样数     : %d", counter["sampled"])
    logger.info("墙钟总时长 : %.1fs", total_wall)
    logger.info("JSONL      : %s", jsonl_path)
    summary = print_summary(stats, frames_queue.dropped)
    write_summary_to_jsonl(jsonl_path, summary)
    logger.info("Summary    已写入 JSONL 末行")


if __name__ == "__main__":
    main()
