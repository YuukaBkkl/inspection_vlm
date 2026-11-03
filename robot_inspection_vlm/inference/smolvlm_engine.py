"""SmolVLM 推理引擎。

语言策略：prompt 与模型输出均为英文，保证输出质量；
中文报告由 postprocess 阶段映射生成，本模块不做任何翻译与清洗。

加载配置沿用官方示例的可用组合：bfloat16 + eager attention；
设备不可用时自动回退 CPU（float32）。

max_new_tokens 的默认值 50 用作兜底，实际运行请从 configs/default.yaml 读取，
通过构造参数传入覆盖——保持"config 配置而非魔法数"的项目规则。
"""

import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from robot_inspection_vlm.inference.base import InferenceEngine, InferenceResult
from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)


class SmolVLMEngine(InferenceEngine):
    """基于 transformers 的 SmolVLM 引擎，模型对象常驻内存/显存。"""

    def __init__(self, model_path: str, device: str = "cuda",
                 max_new_tokens: int = 50) -> None:
        self._model_path = model_path
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._processor = None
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
        self._model = AutoModelForImageTextToText.from_pretrained(
            self._model_path,
            dtype=dtype,
            _attn_implementation="eager",
        ).to(self._device)
        self._model.eval()

    def infer(self, images: list[np.ndarray], prompt: str) -> InferenceResult:
        """推理若干张图：BGR -> RGB -> PIL -> chat template -> generate。"""
        if self._model is None or self._processor is None:
            raise RuntimeError("模型尚未加载，请先调用 load()")

        # BGR -> RGB -> PIL（copy 消除负 stride，保证 PIL 可读）
        pil_images = [Image.fromarray(img[:, :, ::-1].copy()) for img in images]

        # chat template：按图片数展开 image 占位，末尾拼接文本指令
        content = [{"type": "image"} for _ in pil_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        prompt_text = self._processor.apply_chat_template(
            messages, add_generation_prompt=True
        )

        start = time.perf_counter()
        with torch.inference_mode():
            inputs = self._processor(
                text=prompt_text, images=pil_images, return_tensors="pt"
            ).to(self._device)
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )
        # 只取 prompt 之后新生成的 token，避免 decode 出 prompt 回显
        input_len = inputs["input_ids"].shape[-1]
        new_ids = generated_ids[:, input_len:]

        raw_text = self._processor.batch_decode(
            new_ids, skip_special_tokens=True
        )[0]
        elapsed = time.perf_counter() - start

        logger.info("推理完成：%d 张图，耗时 %.2fs", len(pil_images), elapsed)
        return InferenceResult(
            text=raw_text.strip(), elapsed_sec=elapsed, num_images=len(pil_images)
        )
