"""inference：模型推理层。

- smolvlm_engine  SmolVLM 模型加载与推理（模型仅加载一次，常驻）
- worker          推理线程主体（从 frames 队列取帧，串行推理，回调 result_handler）

约定：
- 输入为 OpenCV BGR 格式的 numpy 数组列表，支持一次推理多张图片；
- 推理结果为 InferenceResult（原始输出文本 + 端到端耗时 + 图片数）；
- prompt 统一英文，本层不做任何翻译与清洗。
"""
