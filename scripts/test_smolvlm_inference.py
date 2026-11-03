"""阶段一验证脚本：SmolVLM 引擎初始化与重复推理（无线程）。

验证目标：
- 模型只加载一次；
- 引擎可多次调用，每次均返回结果；
- 支持单图与多图输入（test1 为两张图）；
- 每次推理记录并展示耗时。

运行方式（仓库根目录下）：
    python scripts/test_smolvlm_inference.py
"""

import sys
from pathlib import Path

import cv2
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from robot_inspection_vlm.inference.smolvlm_engine import SmolVLMEngine  # noqa: E402

MODEL_PATH = REPO_ROOT / "models" / "SmolVLM-256M-Instruct"

# 4 组测试输入：test1 为两张图，其余为单图
TEST_GROUPS = {
    "test1 (2 imgs)": ["test1-1.jpg", "test1-2.jpg"],
    "test2 (1 img)": ["test2.jpg"],
    "test3 (1 img)": ["test3.jpg"],
    "test4 (1 img)": ["test4.jpg"],
}

PROMPT = "Describe this image."   # 首阶段统一英文 prompt：描述这张图片


def load_group(filenames: list[str]) -> list:
    """用 OpenCV BGR 读图，模拟采集线程输出的帧格式。"""
    images = []
    for name in filenames:
        path = REPO_ROOT / "data" / "images" / name
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"测试图片缺失：{path}")
        images.append(img)
    return images


def main() -> None:
    engine = SmolVLMEngine(
        str(MODEL_PATH),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    engine.load()   # 模型仅此一次加载

    for name, filenames in TEST_GROUPS.items():
        result = engine.infer(load_group(filenames), PROMPT)
        print(f"\n===== {name} | images={result.num_images} "
              f"| elapsed={result.elapsed_sec:.2f}s =====")
        print(result.text)   # 打印原始输出，便于观察模型输出结构

    print("\n全部 4 组推理完成")


if __name__ == "__main__":
    main()
