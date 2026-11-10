"""
数据集筛选脚本：从 InspecSafe-V1 中提取电力巡检场景的图片和标注，
构建 SmolVLM LoRA 微调所需的 JSONL 数据集。

用法:
    python scripts/filter_power_dataset.py
    python scripts/filter_power_dataset.py --source-root <path> --target-root <path>
"""

import argparse
import json
import shutil
import sys
from pathlib import Path


# 默认路径
DEFAULT_SOURCE_ROOT = r"D:\Git\xidian\InspecSafe-V1\DATA_PATH"
DEFAULT_TARGET_ROOT = r"D:\Git\xidian\inspection_vlm\LORA\data\inspecsafe_v1"

# 数据类别
DATA_TYPES = ["Normal_data", "Anomaly_data"]
SPLITS = ["train", "test"]

# 固定的指令 Prompt，用于 VLM 微调
INSTRUCTION_PROMPT = (
    "Describe this image and analyze the risk level."
)


def parse_risk_level(folder_name: str, data_type: str) -> str:
    """从文件夹名解析风险等级"""
    if data_type == "Normal_data":
        return "Normal"
    # Anomaly: 从 power-Level01-SuspendedRail-002393 中提取 Level01
    for token in folder_name.split("-"):
        if token.startswith("Level"):
            return token
    return "Unknown"


def clean_output(target_root: Path):
    """清空输出目录中的旧数据，防止越积越多"""
    dirs_to_clean = [
        target_root / "images" / "train",
        target_root / "images" / "test",
        target_root / "annotations",
        target_root / "metadata",
    ]
    for d in dirs_to_clean:
        if not d.exists():
            continue
        # 删除目录下所有文件（保留目录本身）
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
                print(f"  清理旧文件: {f.name}")
            elif f.is_dir():
                shutil.rmtree(f)
                print(f"  清理旧目录: {f.name}/")


def collect_power_folders(annotations_dir: Path, split: str) -> dict:
    """
    扫描指定 split 的 Annotations 目录，收集所有 power 文件夹。

    返回: { "Normal_data": [folder_paths], "Anomaly_data": [folder_paths] }
    """
    result = {}
    for data_type in DATA_TYPES:
        type_dir = annotations_dir / data_type
        if not type_dir.exists():
            print(f"  [警告] {split}/{data_type} 目录不存在，跳过")
            continue
        power_folders = sorted(
            [d for d in type_dir.iterdir()
             if d.is_dir() and d.name.lower().startswith("power")]
        )
        result[data_type] = power_folders
    return result


def process_folder(
    folder: Path,
    split: str,
    data_type: str,
    image_counter: list,
    target_root: Path,
) -> list:
    """
    处理单个巡检点文件夹：复制图片、读取标注、生成 JSONL 记录。

    image_counter 是单元素列表，用作可变计数器。
    """
    records = []

    # 按文件名排序，保证 -001, -002 ... 的顺序
    jpg_files = sorted(folder.glob("*.jpg"))

    for jpg_path in jpg_files:
        # 对应 .txt 标注文件
        txt_path = jpg_path.with_suffix(".txt")

        if not txt_path.exists():
            print(f"  [警告] 缺少标注文件: {txt_path.name}，跳过")
            continue

        # 递增编号
        image_counter[0] += 1
        new_filename = f"img_{image_counter[0]:06d}.jpg"

        # 复制图片
        dest_path = target_root / "images" / split / new_filename
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jpg_path, dest_path)

        # 读取 .txt 标注内容
        txt_content = txt_path.read_text(encoding="utf-8").strip()

        # 构建 JSONL 记录
        record = {
            "id": f"power_{split}_{image_counter[0]:06d}",
            "image": f"images/{split}/{new_filename}",
            "instruction": INSTRUCTION_PROMPT,
            "response": txt_content,
            "risk_level": parse_risk_level(folder.name, data_type),
            "source_point": folder.name,
            "data_type": data_type,
        }
        records.append(record)

    return records


def process_split(
    source_root: Path,
    target_root: Path,
    split: str,
) -> list:
    """处理单个 split（train 或 test）"""
    annotations_dir = source_root / split / "Annotations"
    if not annotations_dir.exists():
        print(f"[错误] {annotations_dir} 不存在")
        return []

    print(f"\n{'='*50}")
    print(f"处理 {split} split")
    print(f"{'='*50}")

    power_folders = collect_power_folders(annotations_dir, split)

    all_records = []
    image_counter = [0]  # 可变计数器

    for data_type in DATA_TYPES:
        folders = power_folders.get(data_type, [])
        if not folders:
            continue

        print(f"\n  [{data_type}] 找到 {len(folders)} 个 power 文件夹")

        for i, folder in enumerate(folders, 1):
            records = process_folder(
                folder, split, data_type,
                image_counter, target_root,
            )
            if records:
                all_records.extend(records)
            else:
                print(f"    [警告] {folder.name} 无有效数据")

            if i % 50 == 0:
                print(f"    ... 已处理 {i}/{len(folders)} 个文件夹")

    print(f"\n  {split} 完成: 共 {len(all_records)} 条样本")
    return all_records


def write_jsonl(records: list, output_path: Path):
    """将记录写入 JSONL 文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  JSONL 已写入: {output_path}")


def write_dataset_info(records: list, train_records: list, test_records: list, target_root: Path):
    """生成 dataset_info.json 统计信息"""
    from collections import Counter

    risk_counter = Counter(r["risk_level"] for r in records)
    type_counter = Counter(r["data_type"] for r in records)

    dataset_info = {
        "name": "inspecsafe_v1_power",
        "description": "电力巡检场景 VLM 微调数据集，从 InspecSafe-V1 筛选",
        "total_samples": len(records),
        "train_samples": len(train_records),
        "test_samples": len(test_records),
        "risk_level_distribution": dict(sorted(risk_counter.items())),
        "data_type_distribution": dict(type_counter),
        "image_size": "variable (SmolVLM processor handles resizing)",
        "format": "JSONL with image + text instruction-response pairs",
    }

    info_path = target_root / "metadata" / "dataset_info.json"
    info_path.parent.mkdir(parents=True, exist_ok=True)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
    print(f"  dataset_info.json 已写入: {info_path}")


def main():
    parser = argparse.ArgumentParser(
        description="从 InspecSafe-V1 筛选电力巡检数据集"
    )
    parser.add_argument(
        "--source-root",
        type=str,
        default=DEFAULT_SOURCE_ROOT,
        help="InspecSafe-V1 DATA_PATH 根目录",
    )
    parser.add_argument(
        "--target-root",
        type=str,
        default=DEFAULT_TARGET_ROOT,
        help="输出数据集根目录",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="不清空旧数据，直接覆盖写入（不推荐）",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root)
    target_root = Path(args.target_root)

    print(f"数据源: {source_root}")
    print(f"输出:   {target_root}")

    if not source_root.exists():
        print(f"[错误] 数据源目录不存在: {source_root}")
        sys.exit(1)

    # 清空旧数据（防止残留）
    if not args.no_clean:
        print("\n清空旧数据...")
        clean_output(target_root)

    # 确保输出目录存在
    for d in ["images", "annotations", "metadata"]:
        (target_root / d).mkdir(parents=True, exist_ok=True)

    all_records = []
    split_records = {}

    for split in SPLITS:
        records = process_split(source_root, target_root, split)
        if records:
            split_records[split] = records
            all_records.extend(records)

    # 写入 JSONL
    for split in SPLITS:
        if split in split_records:
            write_jsonl(
                split_records[split],
                target_root / "annotations" / f"{split}.jsonl",
            )

    # 写入统计信息
    if all_records:
        write_dataset_info(
            all_records,
            split_records.get("train", []),
            split_records.get("test", []),
            target_root,
        )

    print(f"\n{'='*50}")
    print(f"数据集筛选完成!")
    print(f"  总样本数: {len(all_records)}")
    for split in SPLITS:
        if split in split_records:
            print(f"  {split}: {len(split_records[split])} 条")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
