"""
数据集校验脚本：检查 JSONL 标注文件和图片的完整性。

用法:
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --target-root <path>
"""

import argparse
import json
import sys
from pathlib import Path


DEFAULT_TARGET_ROOT = r"D:\Git\xidian\inspection_vlm\LORA\data\inspecsafe_v1"


def load_jsonl(path: Path) -> list:
    """读取 JSONL 文件"""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  [错误] 第 {line_num} 行 JSON 解析失败: {e}")
                return None
    return records


def validate_record(record: dict, base_dir: Path) -> list:
    """校验单条记录，返回问题列表"""
    issues = []

    # 必填字段检查
    required_fields = ["id", "image", "instruction", "response"]
    for field in required_fields:
        if field not in record or not record[field]:
            issues.append(f"缺少字段: {field}")

    # 图片路径检查
    image_rel = record.get("image", "")
    if image_rel:
        image_path = base_dir / image_rel
        if not image_path.exists():
            issues.append(f"图片不存在: {image_rel}")
        elif image_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            issues.append(f"图片格式异常: {image_rel}")

    # response 长度检查
    response = record.get("response", "")
    if response and len(response) < 10:
        issues.append(f"response 过短: {response[:30]}...")

    return issues


def validate_split(split: str, annotations_dir: Path, images_dir: Path) -> dict:
    """校验单个 split"""
    print(f"\n{'='*50}")
    print(f"校验 {split} split")
    print(f"{'='*50}")

    jsonl_path = annotations_dir / f"{split}.jsonl"
    if not jsonl_path.exists():
        print(f"  [错误] 标注文件不存在: {jsonl_path}")
        return None

    records = load_jsonl(jsonl_path)
    if records is None:
        return None

    print(f"  标注文件: {jsonl_path}")
    print(f"  样本数: {len(records)}")

    # 校验每条记录
    total_issues = 0
    for i, record in enumerate(records):
        issues = validate_record(record, images_dir.parent.parent)
        if issues:
            total_issues += len(issues)
            if i < 5:  # 只显示前5个问题
                for issue in issues:
                    print(f"  [问题] 样本 {record.get('id', i)}: {issue}")

    if total_issues > 0:
        print(f"  [结果] 发现 {total_issues} 个问题")
    else:
        print(f"  [结果] 全部通过")

    # 统计信息
    from collections import Counter
    risk_dist = Counter(r.get("risk_level", "?") for r in records)
    type_dist = Counter(r.get("data_type", "?") for r in records)

    print(f"\n  风险等级分布:")
    for level, count in sorted(risk_dist.items()):
        print(f"    {level}: {count}")

    print(f"\n  数据类型分布:")
    for dtype, count in sorted(type_dist.items()):
        print(f"    {dtype}: {count}")

    return {
        "split": split,
        "total": len(records),
        "issues": total_issues,
        "risk_distribution": dict(risk_dist),
        "type_distribution": dict(type_dist),
    }


def main():
    parser = argparse.ArgumentParser(
        description="校验 InspecSafe-V1 电力巡检数据集"
    )
    parser.add_argument(
        "--target-root",
        type=str,
        default=DEFAULT_TARGET_ROOT,
        help="数据集根目录",
    )
    args = parser.parse_args()

    target_root = Path(args.target_root)
    annotations_dir = target_root / "annotations"
    images_dir = target_root / "images"

    print(f"校验目标: {target_root}")

    if not annotations_dir.exists():
        print(f"[错误] 标注目录不存在: {annotations_dir}")
        sys.exit(1)

    results = {}
    for split in ["train", "test"]:
        img_dir = images_dir / split
        if not img_dir.exists():
            print(f"  [跳过] {split} 图片目录不存在: {img_dir}")
            continue
        results[split] = validate_split(split, annotations_dir, img_dir)

    # 总结
    print(f"\n{'='*50}")
    print(f"校验总结")
    print(f"{'='*50}")
    if not results:
        print("  未校验任何 split")
        sys.exit(1)

    total_samples = sum(r["total"] for r in results.values())
    total_issues = sum(r["issues"] for r in results.values())

    for split, info in results.items():
        status = "✓ 通过" if info["issues"] == 0 else f"✗ {info['issues']} 个问题"
        print(f"  {split}: {info['total']} 条样本, {status}")

    print(f"\n  总计: {total_samples} 条样本, {total_issues} 个问题")

    if total_issues > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
