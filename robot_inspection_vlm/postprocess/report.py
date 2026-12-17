"""巡检报告与证据帧落盘：流水线每次启动生成独立目录。

目录结构：
    outputs/runs/<run_id>/
        results.jsonl      # 逐帧结构化结果，末行为 type=summary 的总体指标
        report.md          # 中文巡检报告：运行信息 + 总体指标 + 关键帧 + 证据图
        evidence/          # 证据帧 JPEG

ReportWriter 作为 InferenceWorker 的 result_handler 注入：
- on_result(record, frame)：写 JSONL、保存证据帧、收集记录；
- finish(summary)：写 summary 行并生成 Markdown 报告。

语言策略落地处：模型侧英文输出在此与帧元数据一起组织为中文报告，
原始英文结果与结构化 JSON 一并留存，保证可回溯。
"""

import json
from datetime import datetime
from pathlib import Path

import cv2

from robot_inspection_vlm.frame.frame_item import FrameItem
from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)

RESULTS_FILENAME = "results.jsonl"
REPORT_FILENAME = "report.md"
EVIDENCE_DIRNAME = "evidence"
EVIDENCE_PREFIX = "frame_"
JPEG_QUALITY = 90
TEXT_PREVIEW_LEN = 80

# summary 键 -> 报告中的中文指标名；顺序不影响表格顺序（按 summary 插入顺序输出）
SUMMARY_LABELS = {
    "capture_duration_sec": "运行时长 (s)",
    "capture_fps": "采集 FPS",
    "keyframe_fps": "关键帧 FPS",
    "selector_fps": "selector 处理 FPS",
    "selector_kept": "关键帧数",
    "detector_latency_avg_ms": "YOLO-seg 平均耗时 (ms)",
    "insulator_frames": "检出绝缘子帧数",
    "roi_count": "检出 ROI 总数",
    "inference_count": "成功推理次数",
    "inference_latency_avg_sec": "平均推理耗时 (s)",
    "e2e_latency_avg_sec": "平均端到端延迟 (s)",
    "queue_wait_avg_sec": "平均队列等待 (s)",
    "dropped_frames": "队列丢帧数",
    "gpu_mem_gb": "GPU 显存 (GB)",
    "gpu_mem_peak_gb": "GPU 峰值显存 (GB)",
}


def _cell(value) -> str:
    """Markdown 表格单元格转义：避免竖线和换行破坏表格。"""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _preview(text: str, limit: int = TEXT_PREVIEW_LEN) -> str:
    """模型输出单行摘要。"""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


class ReportWriter:
    """流水线结果写入器：JSONL + 证据帧 + Markdown 巡检报告。"""

    def __init__(self, runs_dir: str | Path, meta: dict | None = None,
                 run_id: str | None = None) -> None:
        self._runs_dir = Path(runs_dir)
        self._run_id = run_id or self._new_run_id()
        self._run_dir = self._runs_dir / self._run_id
        self._evidence_dir = self._run_dir / EVIDENCE_DIRNAME
        self._results_path = self._run_dir / RESULTS_FILENAME
        self._report_path = self._run_dir / REPORT_FILENAME
        self._meta = dict(meta or {})
        self._records: list[dict] = []
        self._summary: dict | None = None

        self._evidence_dir.mkdir(parents=True, exist_ok=True)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def results_path(self) -> Path:
        return self._results_path

    def on_result(self, record: dict, frame: FrameItem) -> None:
        """推理回调：保存证据帧 -> 补证据路径 -> 追加 JSONL -> 收集记录。"""
        evidence_rel = self._save_evidence(frame, record)
        record["evidence_image"] = evidence_rel
        self._append(record)
        self._records.append(record)

    def finish(self, summary: dict, meta: dict | None = None) -> Path:
        """写入 summary 行并生成报告，返回报告路径。"""
        self._summary = dict(summary)
        if meta:
            self._meta.update(meta)
        self._append({"type": "summary", **self._summary})

        report = self._build_report()
        self._report_path.write_text(report, encoding="utf-8")
        logger.info("巡检报告：%s", self._report_path)
        return self._report_path

    # —— 内部：文件与报告 ——

    def _new_run_id(self) -> str:
        """按启动时间生成运行 ID；同秒重复启动时追加序号。"""
        base = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = base
        suffix = 1
        while (self._runs_dir / candidate).exists():
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    def _append(self, payload: dict) -> None:
        self._results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _save_evidence(self, frame: FrameItem, record: dict | None = None) -> str:
        """保存证据帧/ROI 为 JPEG，返回相对 run_dir 的路径；失败返回空串。"""
        roi_idx = record.get("roi_index") if record else None
        suffix = f"_roi_{roi_idx}" if roi_idx is not None else ""
        filename = f"{EVIDENCE_PREFIX}{frame.frame_id:06d}{suffix}.jpg"
        path = self._evidence_dir / filename
        ok = cv2.imwrite(
            str(path), frame.image,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        if not ok:
            logger.warning("证据帧写入失败：%s", path)
            return ""
        return f"{EVIDENCE_DIRNAME}/{filename}"

    def _build_report(self) -> str:
        """生成 Markdown 报告文本。"""
        lines = [f"# 巡检报告 {self._run_id}", ""]

        lines += ["## 运行信息", "", "| 项目 | 值 |", "| --- | --- |"]
        if self._meta:
            for key, value in self._meta.items():
                lines.append(f"| {_cell(key)} | {_cell(value)} |")
        else:
            lines.append("| - | - |")

        lines += ["", "## 总体指标", "", "| 指标 | 值 |", "| --- | --- |"]
        if self._summary:
            for key, value in self._summary.items():
                lines.append(f"| {_cell(SUMMARY_LABELS.get(key, key))} | {_cell(value)} |")
        else:
            lines.append("| - | - |")

        lines += ["", "## 关键帧", ""]
        if not self._records:
            lines.append("本次运行未保留关键帧。")
        else:
            lines += [
                "| # | 帧号 | 任务 | 视频时间 (s) | 推理耗时 (s) | 证据图 | 模型输出摘要 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for idx, record in enumerate(self._records, 1):
                evidence = record.get("evidence_image", "")
                evidence_link = (
                    f"[{Path(evidence).name}]({evidence})" if evidence else "-"
                )
                video_sec = record.get("video_sec")
                video_sec_text = (
                    f"{video_sec:.2f}" if isinstance(video_sec, (int, float)) else "-"
                )
                lines.append(
                    f"| {idx} | {record.get('frame_id', '-')} | "
                    f"{_cell(record.get('task', '-'))} | {video_sec_text} | "
                    f"{record.get('inference_latency_sec', '-')} | {evidence_link} | "
                    f"{_cell(_preview(record.get('text', '')))} |"
                )

            lines += ["", "## 证据帧", ""]
            for idx, record in enumerate(self._records, 1):
                video_sec = record.get("video_sec")
                title = f"frame {record.get('frame_id', '-')}"
                if isinstance(video_sec, (int, float)):
                    title += f" @ {video_sec:.2f}s"
                lines += [f"### {idx}. {title}", ""]
                evidence = record.get("evidence_image")
                if evidence:
                    lines += [f'<img src="{evidence}" width="480">', ""]
                lines += ["```text", str(record.get("text", "")), "```", ""]

        lines += ["## 原始记录", "", f"- [{RESULTS_FILENAME}]({RESULTS_FILENAME})", ""]
        return "\n".join(lines)
