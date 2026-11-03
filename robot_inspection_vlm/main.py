"""程序入口：加载配置 -> 组装 PipelineRunner -> 启动流水线。

当前为框架搭建阶段，各模块均为占位签名，此入口暂不可运行。
"""

from robot_inspection_vlm.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """装配并启动巡检流水线。"""
    # TODO: 读取 configs/default.yaml + tasks.yaml
    # TODO: 按 video_source 类型选择 VideoSource 子类（video/camera/rtsp）
    # TODO: 组装 DropOldestQueue / IntervalSampler / InferenceWorker / 结果处理线程
    # TODO: PipelineRunner.start()，捕获 Ctrl+C 后 stop() 优雅退出
    raise NotImplementedError


if __name__ == "__main__":
    main()
