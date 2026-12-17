"""
SmolVLM-256M LoRA 微调训练入口

用法:
    python main.py
    python main.py --config configs/training.yaml
"""

import argparse
import sys
from pathlib import Path

# 确保能导入 scripts 目录
sys.path.insert(0, str(Path(__file__).parent / "scripts"))

from train_lora import apply_smoke_test, load_config, resolve_path, train


def main():
    parser = argparse.ArgumentParser(
        description="SmolVLM-256M 电力巡检 LoRA 微调"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="快速验证模式：极小 batch 跑一轮，检查代码是否报错",
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    if not config_path.exists():
        print(f"[错误] 配置文件不存在: {config_path}")
        sys.exit(1)

    print(f"配置文件: {config_path}")
    config = load_config(str(config_path))

    if args.smoke_test:
        config = apply_smoke_test(config)
        print("=" * 50)
        print("SMOKE TEST 模式已启用")
        print("  batch_size=1, epochs=1, 无梯度累积")
        print("  仅用于验证代码链路，不产生可用模型")
        print("=" * 50)

    train(config)


if __name__ == "__main__":
    main()
