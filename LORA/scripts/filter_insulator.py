"""从 power_grid_inspection_powerllava_multiturn 中筛选 D2 绝缘子数据到 LORA/data/insulator_defect/

用法：
    python filter_insulator.py                    # 基本筛选
    python filter_insulator.py --augment-normal   # 筛选 + 对正常样本做旋转增强（平衡数据集）

后续如需调整正常样本比例，修改 AUGMENT_NORMAL 或 TARGET_NORMAL_RATIO 即可。
"""

import argparse
import collections
import json
import shutil
from pathlib import Path

from PIL import Image

SRC = Path(r"D:\Git\xidian\power_grid_inspection_powerllava_multiturn")
DST = Path(r"d:\Git\xidian\inspection_vlm\LORA\data\insulator_defect")

# 数据增强配置（用于平衡正常样本）
AUGMENT_NORMAL = False       # 是否对正常样本做增强
TARGET_NORMAL_RATIO = 0.2    # 正常样本目标占比（0.2 = 20%）
AUGMENT_ANGLES = [90, 180, 270]  # 旋转角度列表

# 缺陷类别 ID（对应源数据集的 class_names）
DEFECT_CLASS_IDS = {7, 8}  # ls_broken, ls_flashed


def parse_args():
    parser = argparse.ArgumentParser(description="筛选绝缘子缺陷诊断数据")
    parser.add_argument("--augment-normal", action="store_true",
                        help="对正常样本做旋转增强，平衡数据集")
    parser.add_argument("--target-ratio", type=float, default=TARGET_NORMAL_RATIO,
                        help=f"正常样本目标占比（默认 {TARGET_NORMAL_RATIO}）")
    return parser.parse_args()


def extract_image_path(record):
    """从多轮问答中提取图片路径"""
    for m in record["messages"]:
        if m["role"] == "user":
            for c in m["content"]:
                if c["type"] == "image":
                    return c["image"]
    return None


def extract_answer(record):
    """提取 Turn1 回答"""
    for m in record["messages"]:
        if m["role"] == "assistant":
            return m["content"][0]["text"]
    return ""


def load_yolo_labels(label_path, classes):
    """读取 YOLO 标签，返回类别集合和 bbox 列表"""
    cids = set()
    bboxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cid = int(float(parts[0]))
            cids.add(cid)
            bboxes.append({
                "class_id": cid,
                "class_name": classes[cid],
                "bbox": [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])],
            })
    return cids, bboxes


def rotate_image_and_labels(img_path, label_path, angle, out_img_path, out_label_path):
    """旋转图片并同步调整 YOLO 标注"""
    im = Image.open(img_path)
    W, H = im.size

    if angle == 90:
        im = im.transpose(Image.ROTATE_90)
    elif angle == 180:
        im = im.transpose(Image.ROTATE_180)
    elif angle == 270:
        im = im.transpose(Image.ROTATE_270)
    else:
        raise ValueError(f"不支持的旋转角度: {angle}")

    im.save(out_img_path, quality=95)

    # 旋转 YOLO 标注（bbox 是归一化坐标）
    new_lines = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = parts[0]
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

        if angle == 90:
            # 逆时针 90 度：(x,y) -> (y, 1-x)，宽高互换
            new_cx, new_cy = cy, 1 - cx
            new_w, new_h = h, w
        elif angle == 180:
            new_cx, new_cy = 1 - cx, 1 - cy
            new_w, new_h = w, h
        elif angle == 270:
            # 顺时针 90 度：(x,y) -> (1-y, x)，宽高互换
            new_cx, new_cy = 1 - cy, cx
            new_w, new_h = h, w

        new_lines.append(f"{cid} {new_cx:.6f} {new_cy:.6f} {new_w:.6f} {new_h:.6f}")

    out_label_path.write_text("\n".join(new_lines), encoding="utf-8")


def main():
    args = parse_args()
    augment = args.augment_normal or AUGMENT_NORMAL
    target_ratio = args.target_ratio

    # 创建目录
    for split in ["train", "valid"]:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
    (DST / "annotations").mkdir(parents=True, exist_ok=True)
    (DST / "metadata").mkdir(parents=True, exist_ok=True)

    # 读取源数据
    data = json.loads((SRC / "dataset.json").read_text(encoding="utf-8"))
    classes = json.loads((SRC / "metadata.json").read_text(encoding="utf-8"))["class_names"]

    # 筛选 D2 绝缘子样本
    insulator_records = []
    for r in data:
        img = extract_image_path(r)
        if img and img.split("/")[-1].startswith("D2_"):
            insulator_records.append(r)

    print(f"D2 绝缘子样本总数: {len(insulator_records)}")

    # 处理每条记录
    stats = {
        "train": {"count": 0, "defect": 0, "normal": 0},
        "valid": {"count": 0, "defect": 0, "normal": 0},
    }
    class_stats = collections.Counter()
    defect_combos = collections.Counter()
    normal_samples = []  # 收集正常样本用于增强

    for split in ["train", "valid"]:
        jsonl_path = DST / "annotations" / f"{split}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in insulator_records:
                img_rel = extract_image_path(r)
                if not img_rel or not img_rel.startswith(f"images/{split}/"):
                    continue

                turn1_answer = extract_answer(r)
                judgment = ""
                if "综合判断：" in turn1_answer:
                    judgment = turn1_answer.split("综合判断：")[1].strip()

                # 读取 YOLO 标签
                stem = Path(img_rel).stem
                label_path = SRC / "labels" / split / (stem + ".txt")
                if not label_path.exists():
                    continue

                cids, bboxes = load_yolo_labels(label_path, classes)
                defect_types = sorted([cid for cid in cids if cid in DEFECT_CLASS_IDS])
                has_defect = len(defect_types) > 0

                # 复制图片和标签
                src_img = SRC / img_rel
                dst_img = DST / img_rel
                if not src_img.exists():
                    print(f"  图片不存在: {src_img}")
                    continue
                shutil.copy2(src_img, dst_img)
                shutil.copy2(label_path, DST / "labels" / split / (stem + ".txt"))

                # 生成 JSONL 记录
                instruction = ("请分析这张绝缘子串图片中各片绝缘子的状态，判断是否存在缺陷并给出处置建议。"
                               if has_defect else "请分析这张绝缘子串图片中各片绝缘子的状态。")
                record = {
                    "id": f"insulator_{split}_{stats[split]['count']+1:06d}",
                    "image": img_rel,
                    "instruction": instruction,
                    "response": judgment if judgment else turn1_answer,
                    "defect_types": [classes[cid] for cid in defect_types],
                    "has_defect": has_defect,
                    "bboxes": bboxes,
                    "source": stem,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                stats[split]["count"] += 1
                if has_defect:
                    stats[split]["defect"] += 1
                    combo = "+".join(classes[cid] for cid in defect_types)
                    defect_combos[combo] += 1
                else:
                    stats[split]["normal"] += 1
                    if split == "train":
                        normal_samples.append({
                            "img_path": src_img,
                            "label_path": label_path,
                            "stem": stem,
                            "record": record,
                        })
                for cid in cids:
                    class_stats[cid] += 1

    # 数据增强：对正常样本做旋转，平衡数据集
    if augment and normal_samples:
        current_normal = stats["train"]["normal"]
        current_defect = stats["train"]["defect"]
        target_normal = int(current_defect * target_ratio / (1 - target_ratio))
        need_augment = max(0, target_normal - current_normal)

        print(f"\n=== 数据增强 ===")
        print(f"当前正常样本: {current_normal}，目标: {target_normal}，需增强: {need_augment}")

        if need_augment > 0:
            augment_count = 0
            jsonl_path = DST / "annotations" / "train.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as f:
                for sample in normal_samples:
                    for angle in AUGMENT_ANGLES:
                        if augment_count >= need_augment:
                            break
                        stem = sample["stem"]
                        new_stem = f"{stem}_rot{angle}"
                        new_img_rel = f"images/train/{new_stem}.jpg"
                        new_img_path = DST / new_img_rel
                        new_label_path = DST / "labels" / "train" / (new_stem + ".txt")

                        rotate_image_and_labels(
                            sample["img_path"], sample["label_path"],
                            angle, new_img_path, new_label_path
                        )

                        # 追加 JSONL 记录
                        new_record = sample["record"].copy()
                        new_record["id"] = f"insulator_train_{stats['train']['count']+augment_count+1:06d}"
                        new_record["image"] = new_img_rel
                        new_record["source"] = new_stem
                        f.write(json.dumps(new_record, ensure_ascii=False) + "\n")
                        augment_count += 1
                    if augment_count >= need_augment:
                        break

            stats["train"]["normal"] += augment_count
            stats["train"]["count"] += augment_count
            print(f"增强完成，新增正常样本: {augment_count}")

    # 保存统计信息
    dataset_info = {
        "name": "insulator_defect",
        "source": "power_grid_inspection_powerllava_multiturn",
        "description": "输电线路绝缘子缺陷诊断数据集（D2系列）",
        "total_records": stats["train"]["count"] + stats["valid"]["count"],
        "train_records": stats["train"]["count"],
        "valid_records": stats["valid"]["count"],
        "class_names": ["Insulator", "ls_broken", "ls_flashed", "ls_good"],
        "class_stats": {classes[cid]: n for cid, n in sorted(class_stats.items())},
        "defect_combos": dict(defect_combos.most_common()),
        "train": stats["train"],
        "valid": stats["valid"],
        "augmented": augment,
    }

    info_path = DST / "metadata" / "dataset_info.json"
    info_path.write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== 筛选完成 ===")
    print(f"训练集: {stats['train']['count']} 条（缺陷 {stats['train']['defect']} / 正常 {stats['train']['normal']}）")
    print(f"验证集: {stats['valid']['count']} 条（缺陷 {stats['valid']['defect']} / 正常 {stats['valid']['normal']}）")
    print(f"\n类别分布:")
    for cid, n in sorted(class_stats.items()):
        print(f"  {classes[cid]}: {n}")
    print(f"\n缺陷组合:")
    for combo, n in defect_combos.most_common():
        print(f"  {combo}: {n}")
    print(f"\n输出目录: {DST}")


if __name__ == "__main__":
    main()
