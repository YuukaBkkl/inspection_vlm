"""robot_inspection_vlm：电场巡检端侧 VLM 流水线包。

模块划分：
- capture     视频源适配层（本地视频 / 摄像头 / RTSP，统一接口）
- frame       帧处理（采样 / 筛选 / 帧元数据）
- inference   模型推理层（SmolVLM 引擎 / 推理 worker）
- pipeline    流水线管理（有界队列 / 线程生命周期）
- postprocess 后处理（输出解析 / 中文报告封装 / 落盘）
- utils       通用工具
"""
