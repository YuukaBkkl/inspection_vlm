"""固定时间间隔采样器：首版唯一的帧筛选策略。"""

from robot_inspection_vlm.frame.frame_item import FrameItem


class IntervalSampler:
    """按固定时间间隔抽取帧，其余帧直接丢弃。

    判断优先级：wall_sec（墙钟秒，对齐实时巡检语义）→ video_sec（视频内秒）→ 无时间戳则每帧都采样。
    与后续队列的丢帧策略互补：sampler 主动按间隔抽，队列满时再兜底丢最旧帧。
    """

    def __init__(self, interval_sec: float) -> None:
        self._interval_sec = interval_sec
        self._last_ts: float | None = None

    def should_sample(self, frame: FrameItem) -> bool:
        """判断当前帧是否到达采样点；到达则更新上次采样时刻。

        时间戳来源优先级：wall_sec > video_sec > 无时间戳时每帧都采（兜底）。
        """
        ts = frame.wall_sec
        if ts is None:
            ts = frame.video_sec
        if ts is None:
            # 无时间戳信息，保守放行
            return True

        if self._last_ts is None:
            self._last_ts = ts
            return True

        if ts - self._last_ts >= self._interval_sec:
            self._last_ts = ts
            return True
        return False

    def reset(self) -> None:
        """重置采样状态（视频源切换 / 跳转后调用）。"""
        self._last_ts = None
