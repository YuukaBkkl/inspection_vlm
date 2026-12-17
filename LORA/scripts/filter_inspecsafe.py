"""
数据集筛选脚本：从 InspecSafe-V1 中提取电力巡检场景的图片和标注，
构建 SmolVLM LoRA 微调所需的 JSONL 数据集。

筛选与清洗逻辑：
1. 仅保留 `power*` 电力巡检点目录（涵盖 Normal_data 与 Anomaly_data）。
2. 对 `Normal_data` 在整个 split 内按 `原始文本` 全局去重，每条唯一描述最多保留
   `--max-normal-per-text` 帧（默认 2 帧，均匀抽取），缓解跨巡检点相似描述冗余
   及正负样本失衡（原始约 7:1）；`Anomaly_data` 全量保留。
3. 统一 `response` 输出格式为 `Scene: <描述> | Risk: <Normal/Level01/Level02/Level03>`：
   - 去除 Anomaly 文本末尾重复的 `"Therefore, the safety level is ..."`；
   - 为 Normal 样本显式补齐 `| Risk: Normal`，消除“仅异常写等级”的格式偏置。

用法:
    python scripts/filter_inspecsafe.py
    python scripts/filter_inspecsafe.py --max-normal-per-text 2
"""

import argparse
import collections
import json
import re
import shutil
import sys
from pathlib import Path


# 默认路径
DEFAULT_SOURCE_ROOT = r"D:\Git\xidian\InspecSafe-V1\DATA_PATH"
DEFAULT_TARGET_ROOT = r"D:\Git\xidian\inspection_vlm\LORA\data\inspecsafe_v1"

# 数据类别
DATA_TYPES = ["Normal_data", "Anomaly_data"]
SPLITS = ["train", "test"]

# 默认每个 (巡检点, 唯一描述) 最多保留的 Normal 帧数
DEFAULT_MAX_NORMAL_PER_TEXT = 2

# 固定的指令 Prompt，用于 VLM 微调（与半结构化 response 对齐）
INSTRUCTION_PROMPT = (
    "Describe the substation scene and state the risk level "
    "(Normal, Level01, Level02, or Level03)."
)

# 用于剥离 Anomaly 原文末尾自带的风险等级句，避免与统一格式重复
_LEVEL_SUFFIX_RE = re.compile(
    r"\s*Therefore,\s*the safety level is\s+[^.]+\.?\s*$",
    re.IGNORECASE,
)


def format_response(raw_text: str, risk_level: str) -> str:
    """将原始描述统一为 `Scene: <描述> | Risk: <等级>` 半结构化格式。"""
    cleaned = _LEVEL_SUFFIX_RE.sub("", raw_text.strip()).strip()
    if cleaned and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return f"Scene: {cleaned} | Risk: {risk_level}"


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


def collect_raw_items(folder: Path, data_type: str) -> list:
    """读取单个巡检点文件夹下的 (jpg_path, txt_content, folder_name, data_type)。"""
    items = []
    for jpg_path in sorted(folder.glob("*.jpg")):
        txt_path = jpg_path.with_suffix(".txt")
        if not txt_path.exists():
            print(f"  [警告] 缺少标注文件: {txt_path.name}，跳过")
            continue
        txt_content = txt_path.read_text(encoding="utf-8").strip()
        if not txt_content:
            continue
        items.append((jpg_path, txt_content, folder.name, data_type))
    return items


def deduplicate_by_text(items: list, max_per_text: int) -> list:
    """按原始文本全局去重，每条唯一文本均匀保留至多 max_per_text 个样本。"""
    if max_per_text <= 0:
        return items
    grouped = collections.defaultdict(list)
    for item in items:
        grouped[item[1]].append(item)

    selected = []
    for group in grouped.values():
        if len(group) <= max_per_text:
            selected.extend(group)
        else:
            step = len(group) / max_per_text
            for k in range(max_per_text):
                selected.append(group[int(k * step)])
    selected.sort(key=lambda x: (x[2], x[0].name))
    return selected


def process_split(
    source_root: Path,
    target_root: Path,
    split: str,
    max_normal_per_text: int = DEFAULT_MAX_NORMAL_PER_TEXT,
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
    image_counter = [0]

    for data_type in DATA_TYPES:
        folders = power_folders.get(data_type, [])
        if not folders:
            continue

        print(f"\n  [{data_type}] 找到 {len(folders)} 个 power 文件夹")
        raw_items = []
        for folder in folders:
            raw_items.extend(collect_raw_items(folder, data_type))

        if data_type == "Normal_data":
            selected_items = deduplicate_by_text(raw_items, max_normal_per_text)
            print(f"    Normal 全局文本去重: {len(raw_items)} -> {len(selected_items)} 条")
        else:
            selected_items = raw_items

        for jpg_path, txt_content, folder_name, dtype in selected_items:
            image_counter[0] += 1
            new_filename = f"img_{image_counter[0]:06d}.jpg"

            dest_path = target_root / "images" / split / new_filename
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(jpg_path, dest_path)

            risk_level = parse_risk_level(folder_name, dtype)
            all_records.append({
                "id": f"power_{split}_{image_counter[0]:06d}",
                "image": f"images/{split}/{new_filename}",
                "instruction": INSTRUCTION_PROMPT,
                "response": format_response(txt_content, risk_level),
                "risk_level": risk_level,
                "data_type": dtype,
            })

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
        "--max-normal-per-text",
        type=int,
        default=DEFAULT_MAX_NORMAL_PER_TEXT,
        help=f"每个巡检点相同文本最多保留的 Normal 帧数，0 表示不去重（默认 {DEFAULT_MAX_NORMAL_PER_TEXT}）",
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
        records = process_split(
            source_root, target_root, split,
            max_normal_per_text=args.max_normal_per_text,
        )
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
