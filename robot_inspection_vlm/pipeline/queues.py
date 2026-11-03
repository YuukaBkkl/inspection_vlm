"""有界队列封装：帧级调度的限流与丢帧在此落地。

- frames 队列：采集线程 -> 推理 worker

丢帧策略为 drop_oldest：队列满时丢弃队首最旧元素再入队，
保证系统始终偏向处理最新画面。results 队列本阶段不使用，
post-processing 由 worker 内联回调完成（见 inference/worker.py）。
"""

import queue
import threading


class DropOldestQueue:
    """满时丢弃最旧元素的有界队列（线程安全）。"""

    def __init__(self, maxsize: int, name: str = "queue") -> None:
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._name = name
        self._lock = threading.Lock()
        self.dropped = 0     # 累计丢帧数，用于日志与评估

    def put(self, item) -> None:
        """入队；队列已满时丢弃队首最旧元素再入队。"""
        with self._lock:
            if self._q.full():
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
            self._q.put_nowait(item)

    def get(self, timeout: float | None = None):
        """阻塞取队首元素；超时抛 queue.Empty。"""
        return self._q.get(timeout=timeout)

    def qsize(self) -> int:
        """当前积压数量。"""
        return self._q.qsize()

    def empty(self) -> bool:
        """队列是否为空。"""
        return self._q.empty()
