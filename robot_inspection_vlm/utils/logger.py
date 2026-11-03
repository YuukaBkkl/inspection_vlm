"""日志工具：三线程并发环境下的统一日志配置。

logging 模块本身线程安全；handler 只挂在包级父 logger 上，
各模块通过模块名区分日志来源（capture / inference / postprocess）。
"""

import logging
import sys

_PKG_LOGGER = "robot_inspection_vlm"


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """按模块名获取 logger，日志统一经包级父 logger 输出，不重复挂 handler。"""
    pkg_logger = logging.getLogger(_PKG_LOGGER)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
        pkg_logger.addHandler(handler)
    pkg_logger.setLevel(level.upper())
    return logging.getLogger(name)
