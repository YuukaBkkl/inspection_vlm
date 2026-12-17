"""SmolVLM 推理引擎。

语言策略：prompt 与模型输出均为英文，保证输出质量；
中文报告由 postprocess 阶段映射生成，本模块不做任何翻译与清洗。

加载配置沿用官方示例的可用组合：bfloat16 + eager attention；
设备不可用时自动回退 CPU（float32）。

max_new_tokens 的默认值 50 用作兜底，实际运行请从 configs/default.yaml 读取，
通过构造参数传入覆盖——保持"config 配置而非魔法数"的项目规则。
"""

import copy
import math
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from robot_inspection_vlm.inference.base import InferenceEngine, InferenceResult
from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)


def estimate_tile_count(width: int, height: int, longest_edge: int, tile_size: int = 512) -> int:
    """估算 Idefics3ImageProcessor 在指定 longest_edge 下的切分 tile 总数。

    当切分网格大于 1x1 时，SmolVLM 会额外附加 1 个全局缩略图 tile。
    """
    if width <= 0 or height <= 0:
        return 1
    scale = longest_edge / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    cols = max(1, math.ceil(new_w / tile_size))
    rows = max(1, math.ceil(new_h / tile_size))
    grid = cols * rows
    return 1 if grid <= 1 else grid + 1


def select_adaptive_edge(
    width: int,
    height: int,
    min_edge: int = 512,
    max_edge: int = 2048,
    step: int = 512,
    tile_size: int = 512,
    reference_size: tuple[int, int] | None = None,
    full_default_edge: int = 2048,
) -> int:
    """4 档自适应选择 longest_edge（如 [512, 1024, 1536, 2048]），含防反超降档保护。

    1. 按 max(width, height) 向上对齐到 step 档位并夹紧在 [min_edge, max_edge]；
    2. 若传入整图尺寸 reference_size，则确保所选档位的 tile 数不超过整图在
       full_default_edge 下的 tile 数，否则逐档降档至 min_edge。
    """
    raw_edge = max(width, height)
    aligned = int(math.ceil(raw_edge / step) * step) if raw_edge > 0 else min_edge
    edge = max(min_edge, min(max_edge, aligned))

    if reference_size is not None:
        ref_w, ref_h = reference_size
        full_tiles = estimate_tile_count(ref_w, ref_h, full_default_edge, tile_size)
        while edge > min_edge and estimate_tile_count(width, height, edge, tile_size) > full_tiles:
            edge = max(min_edge, edge - step)

    return edge


class SmolVLMEngine(InferenceEngine):
    """基于 transformers 的 SmolVLM 引擎，模型对象常驻内存/显存。"""

    def __init__(self, model_path: str, device: str = "cuda",
                 max_new_tokens: int = 50,
                 adaptive_roi: bool = True,
                 roi_min_edge: int = 512,
                 roi_max_edge: int = 2048,
                 roi_step: int = 512,
                 roi_tile_size: int = 512,
                 roi_max_image_size_longest_edge: int | None = 512) -> None:
        self._model_path = model_path
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._adaptive_roi = adaptive_roi
        self._roi_min_edge = roi_min_edge
        self._roi_max_edge = roi_max_edge
        self._roi_step = roi_step
        self._roi_tile_size = roi_tile_size
        self._roi_max_image_size_longest_edge = roi_max_image_size_longest_edge
        self._processor = None
        self._roi_processors: dict[int, object] = {}
        self._default_edge = 2048
        self._model = None

    def load(self) -> None:
        """加载 processor 与模型，仅调用一次；重复调用视为编程错误。"""
        if self._model is not None:
            raise RuntimeError("模型已加载，load() 只允许调用一次")

        dtype = torch.bfloat16
        if self._device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA 不可用，回退到 CPU（float32）")
            self._device, dtype = "cpu", torch.float32
        elif not self._device.startswith("cuda"):
            dtype = torch.float32

        logger.info("加载模型 %s -> %s", self._model_path, self._device)
        self._processor = AutoProcessor.from_pretrained(self._model_path)
        self._default_edge = int(
            (self._processor.image_processor.size or {}).get("longest_edge", 2048)
        )
        self._roi_processors = self._build_roi_processors(self._processor)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self._model_path,
            dtype=dtype,
            _attn_implementation="eager",
        ).to(self._device)
        self._model.eval()

    def _build_roi_processors(self, base_processor) -> dict[int, object]:
        """预构建 4 档自适应 ROI processor 缓存，避免推理期重复 deepcopy。"""
        if not self._adaptive_roi:
            return {}
        procs: dict[int, object] = {}
        for edge in range(self._roi_min_edge, self._roi_max_edge + 1, self._roi_step):
            proc = copy.deepcopy(base_processor)
            proc.image_processor.size = {"longest_edge": edge}
            if self._roi_max_image_size_longest_edge is not None:
                proc.image_processor.max_image_size = {
                    "longest_edge": int(self._roi_max_image_size_longest_edge)
                }
            procs[edge] = proc
        logger.info(
            "已预构建自适应 ROI processor 档位: %s (max_image_size=%s)",
            sorted(procs.keys()),
            self._roi_max_image_size_longest_edge,
        )
        return procs

    def _select_processor(
        self,
        images: list[np.ndarray],
        mode: str,
        reference_size: tuple[int, int] | None,
    ) -> tuple[object, int]:
        """按模式与图像尺寸选择 processor，返回 (processor, longest_edge)。"""
        if mode != "roi" or not self._roi_processors:
            return self._processor, self._default_edge

        max_w = max(img.shape[1] for img in images)
        max_h = max(img.shape[0] for img in images)
        edge = select_adaptive_edge(
            width=max_w,
            height=max_h,
            min_edge=self._roi_min_edge,
            max_edge=self._roi_max_edge,
            step=self._roi_step,
            tile_size=self._roi_tile_size,
            reference_size=reference_size,
            full_default_edge=self._default_edge,
        )
        return self._roi_processors.get(edge, self._processor), edge

    def infer(
        self,
        images: list[np.ndarray],
        prompt: str,
        mode: str = "full",
        task: str | None = None,
        reference_size: tuple[int, int] | None = None,
    ) -> InferenceResult:
        """推理若干张图：BGR -> RGB -> PIL -> chat template -> generate。"""
        if self._model is None or self._processor is None:
            raise RuntimeError("模型尚未加载，请先调用 load()")

        processor, selected_edge = self._select_processor(images, mode, reference_size)

        # BGR -> RGB -> PIL（copy 消除负 stride，保证 PIL 可读）
        pil_images = [Image.fromarray(img[:, :, ::-1].copy()) for img in images]

        # chat template：按图片数展开 image 占位，末尾拼接文本指令
        content = [{"type": "image"} for _ in pil_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        prompt_text = processor.apply_chat_template(
            messages, add_generation_prompt=True
        )

        start = time.perf_counter()
        with torch.inference_mode():
            inputs = processor(
                text=prompt_text, images=pil_images, return_tensors="pt"
            ).to(self._device)
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )
        # 只取 prompt 之后新生成的 token，避免 decode 出 prompt 回显
        input_len = inputs["input_ids"].shape[-1]
        new_ids = generated_ids[:, input_len:]

        raw_text = processor.batch_decode(
            new_ids, skip_special_tokens=True
        )[0]
        elapsed = time.perf_counter() - start

        logger.info(
            "推理完成：%d 张图（mode=%s, edge=%d），耗时 %.2fs",
            len(pil_images), mode, selected_edge, elapsed,
        )
        return InferenceResult(
            text=raw_text.strip(), elapsed_sec=elapsed, num_images=len(pil_images)
        )
