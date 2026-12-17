"""推理引擎抽象基类：隔离具体模型实现，便于后续替换/对比模型。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class InferenceResult:
    """单次推理结果。

    text 为模型原始输出，可能含 prompt 回显前缀（如 "User: ... Assistant: ..."），
    清洗与结构化归 postprocess 层处理，本层不关心输出格式。
    """

    text: str               # 模型原始输出文本
    elapsed_sec: float      # 本次推理端到端耗时（秒）
    num_images: int         # 输入图片数量


class InferenceEngine(ABC):
    """VLM 推理引擎接口。

    约定：
    - load() 在程序启动时调用一次，模型常驻内存/显存，不随推理重复加载；
    - infer() 为串行调用，不要求线程安全；
    - 输入图像统一为 OpenCV BGR 格式的 numpy 数组（与采集层输出一致），
      BGR -> RGB -> PIL 的转换由引擎内部负责。
    """

    @abstractmethod
    def load(self) -> None:
        """加载模型与 processor，移动至目标设备，切换 eval 模式。"""
        raise NotImplementedError

    @abstractmethod
    def infer(
        self,
        images: list[np.ndarray],
        prompt: str,
        mode: str = "full",
        task: str | None = None,
        reference_size: tuple[int, int] | None = None,
    ) -> InferenceResult:
        """输入若干 BGR 图像与英文 prompt，返回带耗时的推理结果。

        mode: "full"（整图默认 processor）或 "roi"（裁剪 ROI 自适应 processor）；
        task: 任务标识（预留给后续 LoRA 路由）；
        reference_size: 原图 (width, height)，用于 ROI 模式防止分块数反超整图（降档保护）。
        """
        raise NotImplementedError
