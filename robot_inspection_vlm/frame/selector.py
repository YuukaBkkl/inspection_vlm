"""基于内容的帧筛选接口：首版不实现，仅约定扩展点。

规划中的实现为廉价 CPU 计算（帧差运动检测 / 清晰度评估），
禁止在此层调用任何模型——内容级"理解"由 SmolVLM 统一负责。
"""


class BaseSelector:
    """帧筛选器抽象接口。"""

    def select(self, frame) -> bool:
        """返回 True 表示该帧值得送入推理队列。

        frame: FrameItem，筛选结论可写入 frame.extra（如运动得分）。
        """
        raise NotImplementedError
