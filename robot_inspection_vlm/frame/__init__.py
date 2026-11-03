"""frame：视频帧处理层。

- worker      采集线程主体（CaptureWorker：读帧 -> 节拍对齐 -> 采样 -> 入队）
- sampler     固定时间间隔采样（首版唯一的筛选策略）
- selector    基于内容的帧筛选（首版仅保留接口，不实现）
- frame_item  全流水线统一的帧数据结构 FrameItem
"""
