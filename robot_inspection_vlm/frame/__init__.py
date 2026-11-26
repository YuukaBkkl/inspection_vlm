"""frame：视频帧处理层。

- worker      采集线程主体（CaptureWorker：读帧 -> 节拍对齐 -> 采样(可选) -> 内容筛选(可选) -> 入队）
- sampler     固定时间间隔采样（可选的时间限速闸门）
- selector    EVLM 直方图相关性筛选（HistogramSelector / filter_video，已接入采集线程）
- frame_item  全流水线统一的帧数据结构 FrameItem
"""
