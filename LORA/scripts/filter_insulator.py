"""从 power_grid_inspection_powerllava_multiturn 中筛选 D2 绝缘子数据到 LORA/data/insulator_defect/

筛选与处理逻辑：
1. 文本保留：保留 Turn 1 完整回答（视觉细节描述 + 综合判断），不再截断丢弃视觉描述，
   避免训练集退化为 4 条固定模板（保留 1009 条唯一描述，后续可直接批量英译）。
2. ROI 裁剪（默认开启，--no-crop-roi 可关）：按标注中的 `Insulator`（class_id=5）整串框
   外扩 `roi_padding`（默认 0.1，与推理流水线一致）裁剪局部绝缘子图，并同步换算 YOLO 坐标，
   消除“整图训练、ROI 推理”的尺度域偏移。
3. 验证集正常样本补齐与训练集平衡：原始 D2 验证集 normal=0，脚本按原始图干（去除 d/h 翻转后缀）
   将约 20% 的正常样本整组划入 valid 防止数据泄漏；随后默认对 train 正常样本做 90/180/270 度
   旋转增强（--no-augment-normal 可关），将训练集正常样本占比提升至目标比例（默认 0.2）。

用法：
    python scripts/filter_insulator.py
    python scripts/filter_insulator.py --no-crop-roi --no-augment-normal
"""

import argparse
import collections
import json
import re
import shutil
from pathlib import Path

from PIL import Image

SRC = Path(r"D:\Git\xidian\power_grid_inspection_powerllava_multiturn")
DST = Path(r"d:\Git\xidian\inspection_vlm\LORA\data\insulator_defect")

# 数据增强与 ROI 裁剪默认配置
AUGMENT_NORMAL = True
TARGET_NORMAL_RATIO = 0.2
VALID_NORMAL_STEM_RATIO = 0.2
AUGMENT_ANGLES = [90, 180, 270]
ROI_PADDING = 0.1

# 源数据集类别 ID（见 metadata.json）
INSULATOR_STRING_CLASS_ID = 5              # Insulator（整串框）
DEFECT_CLASS_IDS = {7, 8}                  # ls_broken, ls_flashed
INSULATOR_PART_IDS = {5, 7, 8, 9}          # Insulator + 破损/闪络/完好


def parse_args():
    parser = argparse.ArgumentParser(description="筛选绝缘子缺陷诊断数据")
    parser.add_argument(
        "--no-augment-normal",
        action="store_true",
        help="关闭训练集正常样本旋转增强",
    )
    parser.add_argument(
        "--target-ratio",
        type=float,
        default=TARGET_NORMAL_RATIO,
        help=f"训练集正常样本目标占比（默认 {TARGET_NORMAL_RATIO}）",
    )
    parser.add_argument(
        "--no-crop-roi",
        action="store_true",
        help="关闭按 Insulator 框裁剪 ROI，保留原始整图",
    )
    parser.add_argument(
        "--roi-padding",
        type=float,
        default=ROI_PADDING,
        help=f"ROI 裁剪外扩比例（默认 {ROI_PADDING}）",
    )
    return parser.parse_args()


def clean_output(dst_root: Path):
    """清空旧输出目录，防止残留文件干扰。"""
    for sub in ["images/train", "images/valid", "labels/train", "labels/valid", "annotations", "metadata"]:
        d = dst_root / sub
        if not d.exists():
            continue
        for f in d.iterdir():
            if f.is_file():
                f.unlink()
            elif f.is_dir():
                shutil.rmtree(f)


def extract_image_path(record) -> str | None:
    """从多轮问答中提取图片相对路径。"""
    for m in record["messages"]:
        if m["role"] == "user":
            for c in m["content"]:
                if c["type"] == "image":
                    return c["image"]
    return None


def extract_turn1_answer(record) -> str:
    """提取 Turn 1 完整回答（包含视觉描述与综合判断）。"""
    for m in record["messages"]:
        if m["role"] == "assistant":
            return m["content"][0]["text"].strip()
    return ""


def base_stem(stem: str) -> str:
    """剥离源数据集自带的 d/h 翻转后缀，用于按原始样本分组防泄漏。"""
    return re.sub(r"[dh]+$", "", stem)


def load_yolo_labels(label_path: Path, classes: list) -> tuple[set[int], list[dict]]:
    """读取 YOLO 标签，返回类别集合和 bbox 列表。"""
    cids = set()
    bboxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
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


def compute_crop_box(
    bboxes: list[dict],
    img_w: int,
    img_h: int,
    padding: float,
) -> tuple[int, int, int, int] | None:
    """优先依据 Insulator(5) 整串框计算外扩裁剪像素框 (x1, y1, x2, y2)。"""
    targets = [b for b in bboxes if b["class_id"] == INSULATOR_STRING_CLASS_ID]
    if not targets:
        targets = [b for b in bboxes if b["class_id"] in INSULATOR_PART_IDS]
    if not targets:
        return None

    # 多个绝缘子框时取面积最大者（与推理期 Top-1 聚焦主绝缘子对齐）
    best = max(targets, key=lambda b: b["bbox"][2] * b["bbox"][3])
    cx, cy, bw, bh = best["bbox"]
    x1 = (cx - bw / 2) * img_w
    y1 = (cy - bh / 2) * img_h
    x2 = (cx + bw / 2) * img_w
    y2 = (cy + bh / 2) * img_h

    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(img_w, int(round(x2 + pad_x)))
    cy2 = min(img_h, int(round(y2 + pad_y)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (cx1, cy1, cx2, cy2)


def crop_and_save(
    src_img: Path,
    bboxes: list[dict],
    dst_img: Path,
    dst_label: Path,
    crop_roi: bool,
    padding: float,
) -> list[dict]:
    """保存原图或裁剪后的 ROI 图，并同步转换 YOLO 标签坐标。"""
    with Image.open(src_img) as im:
        img_w, img_h = im.size
        crop_box = compute_crop_box(bboxes, img_w, img_h, padding) if crop_roi else None

        if crop_box is None:
            shutil.copy2(src_img, dst_img)
            new_bboxes = bboxes
        else:
            cx1, cy1, cx2, cy2 = crop_box
            crop_w = cx2 - cx1
            crop_h = cy2 - cy1
            cropped = im.crop((cx1, cy1, cx2, cy2))
            cropped.save(dst_img, quality=95)

            new_bboxes = []
            for b in bboxes:
                cx, cy, bw, bh = b["bbox"]
                ax1 = max(cx1, (cx - bw / 2) * img_w)
                ay1 = max(cy1, (cy - bh / 2) * img_h)
                ax2 = min(cx2, (cx + bw / 2) * img_w)
                ay2 = min(cy2, (cy + bh / 2) * img_h)
                if ax2 <= ax1 or ay2 <= ay1:
                    continue
                ncx = ((ax1 + ax2) / 2 - cx1) / crop_w
                ncy = ((ay1 + ay2) / 2 - cy1) / crop_h
                nbw = (ax2 - ax1) / crop_w
                nbh = (ay2 - ay1) / crop_h
                new_bboxes.append({
                    "class_id": b["class_id"],
                    "class_name": b["class_name"],
                    "bbox": [round(ncx, 6), round(ncy, 6), round(nbw, 6), round(nbh, 6)],
                })

    lines = [
        f"{b['class_id']} {b['bbox'][0]:.6f} {b['bbox'][1]:.6f} {b['bbox'][2]:.6f} {b['bbox'][3]:.6f}"
        for b in new_bboxes
    ]
    dst_label.write_text("\n".join(lines), encoding="utf-8")
    return new_bboxes


def rotate_image_and_labels(img_path: Path, label_path: Path, angle: int, out_img_path: Path, out_label_path: Path):
    """旋转图片并同步调整 YOLO 标注（输入输出均为已裁剪后的图片与标签）。"""
    with Image.open(img_path) as im:
        if angle == 90:
            rotated = im.transpose(Image.ROTATE_90)
        elif angle == 180:
            rotated = im.transpose(Image.ROTATE_180)
        elif angle == 270:
            rotated = im.transpose(Image.ROTATE_270)
        else:
            raise ValueError(f"不支持的旋转角度: {angle}")
        rotated.save(out_img_path, quality=95)

    new_lines = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = parts[0]
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        if angle == 90:
            new_cx, new_cy, new_w, new_h = cy, 1 - cx, h, w
        elif angle == 180:
            new_cx, new_cy, new_w, new_h = 1 - cx, 1 - cy, w, h
        elif angle == 270:
            new_cx, new_cy, new_w, new_h = 1 - cy, cx, h, w
        new_lines.append(f"{cid} {new_cx:.6f} {new_cy:.6f} {new_w:.6f} {new_h:.6f}")
    out_label_path.write_text("\n".join(new_lines), encoding="utf-8")


def main():
    args = parse_args()
    augment = not args.no_augment_normal
    crop_roi = not args.no_crop_roi
    target_ratio = args.target_ratio
    padding = args.roi_padding

    clean_output(DST)
    for split in ["train", "valid"]:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
    (DST / "annotations").mkdir(parents=True, exist_ok=True)
    (DST / "metadata").mkdir(parents=True, exist_ok=True)

    data = json.loads((SRC / "dataset.json").read_text(encoding="utf-8"))
    classes = json.loads((SRC / "metadata.json").read_text(encoding="utf-8"))["class_names"]

    # 1. 收集 D2 样本并解析标签
    items_by_split: dict[str, list[dict]] = {"train": [], "valid": []}
    for r in data:
        img_rel = extract_image_path(r)
        if not img_rel or not img_rel.split("/")[-1].startswith("D2_"):
            continue
        split = "train" if img_rel.startswith("images/train/") else (
            "valid" if img_rel.startswith("images/valid/") else None
        )
        if split is None:
            continue

        stem = Path(img_rel).stem
        src_img = SRC / img_rel
        label_path = SRC / "labels" / split / f"{stem}.txt"
        if not src_img.exists() or not label_path.exists():
            continue

        cids, bboxes = load_yolo_labels(label_path, classes)
        defect_types = sorted([cid for cid in cids if cid in DEFECT_CLASS_IDS])
        items_by_split[split].append({
            "src_img": src_img,
            "label_path": label_path,
            "stem": stem,
            "ext": src_img.suffix,
            "turn1_answer": extract_turn1_answer(r),
            "cids": cids,
            "bboxes": bboxes,
            "defect_types": defect_types,
            "has_defect": len(defect_types) > 0,
        })

    # 2. 若 valid 中无正常样本，按原始图干将 ~20% train 正常样本整组迁入 valid（防泄漏）
    valid_normals = [x for x in items_by_split["valid"] if not x["has_defect"]]
    if not valid_normals:
        train_normals = [x for x in items_by_split["train"] if not x["has_defect"]]
        normal_stems = sorted({base_stem(x["stem"]) for x in train_normals})
        move_count = max(1, int(round(len(normal_stems) * VALID_NORMAL_STEM_RATIO)))
        move_stems = set(normal_stems[-move_count:])
        kept_train = []
        moved = 0
        for item in items_by_split["train"]:
            if not item["has_defect"] and base_stem(item["stem"]) in move_stems:
                items_by_split["valid"].append(item)
                moved += 1
            else:
                kept_train.append(item)
        items_by_split["train"] = kept_train
        print(f"已从 train 迁移 {moved} 条正常样本（{len(move_stems)} 组原始图）至 valid")

    # 3. 写入图片、标签与 JSONL
    stats = {
        "train": {"count": 0, "defect": 0, "normal": 0},
        "valid": {"count": 0, "defect": 0, "normal": 0},
    }
    class_stats = collections.Counter()
    defect_combos = collections.Counter()
    train_normal_records = []

    for split in ["train", "valid"]:
        jsonl_path = DST / "annotations" / f"{split}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for item in items_by_split[split]:
                stem = item["stem"]
                out_img_rel = f"images/{split}/{stem}{item['ext']}"
                dst_img = DST / out_img_rel
                dst_label = DST / "labels" / split / f"{stem}.txt"

                new_bboxes = crop_and_save(
                    item["src_img"], item["bboxes"],
                    dst_img, dst_label,
                    crop_roi=crop_roi, padding=padding,
                )

                instruction = (
                    "请分析这张绝缘子串图片中各片绝缘子的状态，判断是否存在缺陷并给出处置建议。"
                    if item["has_defect"] else
                    "请分析这张绝缘子串图片中各片绝缘子的状态。"
                )
                record = {
                    "id": f"insulator_{split}_{stats[split]['count']+1:06d}",
                    "image": out_img_rel,
                    "instruction": instruction,
                    "response": item["turn1_answer"],
                    "defect_types": [classes[cid] for cid in item["defect_types"]],
                    "has_defect": item["has_defect"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                stats[split]["count"] += 1
                if item["has_defect"]:
                    stats[split]["defect"] += 1
                    combo = "+".join(classes[cid] for cid in item["defect_types"])
                    defect_combos[combo] += 1
                else:
                    stats[split]["normal"] += 1
                    if split == "train":
                        train_normal_records.append({
                            "img_path": dst_img,
                            "label_path": dst_label,
                            "stem": stem,
                            "ext": item["ext"],
                            "record": record,
                        })
                for cid in item["cids"]:
                    class_stats[cid] += 1

    # 4. 训练集正常样本旋转增强（基于已保存的 ROI/整图）
    if augment and train_normal_records:
        current_normal = stats["train"]["normal"]
        current_defect = stats["train"]["defect"]
        target_normal = int(current_defect * target_ratio / (1 - target_ratio))
        need_augment = max(0, target_normal - current_normal)

        print(f"\n=== 训练集数据增强 ===")
        print(f"当前正常样本: {current_normal}，目标: {target_normal}，需增强: {need_augment}")

        if need_augment > 0:
            augment_count = 0
            jsonl_path = DST / "annotations" / "train.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as f:
                while augment_count < need_augment:
                    added_in_round = 0
                    for sample in train_normal_records:
                        for angle in AUGMENT_ANGLES:
                            if augment_count >= need_augment:
                                break
                            new_stem = f"{sample['stem']}_rot{angle}"
                            new_img_rel = f"images/train/{new_stem}{sample['ext']}"
                            new_img_path = DST / new_img_rel
                            new_label_path = DST / "labels" / "train" / f"{new_stem}.txt"
                            if new_img_path.exists():
                                continue

                            rotate_image_and_labels(
                                sample["img_path"], sample["label_path"],
                                angle, new_img_path, new_label_path,
                            )
                            new_record = sample["record"].copy()
                            new_record["id"] = f"insulator_train_{stats['train']['count']+augment_count+1:06d}"
                            new_record["image"] = new_img_rel
                            f.write(json.dumps(new_record, ensure_ascii=False) + "\n")
                            augment_count += 1
                            added_in_round += 1
                        if augment_count >= need_augment:
                            break
                    if added_in_round == 0:
                        break

            stats["train"]["normal"] += augment_count
            stats["train"]["count"] += augment_count
            print(f"增强完成，新增正常样本: {augment_count}")

    dataset_info = {
        "name": "insulator_defect",
        "source": "power_grid_inspection_powerllava_multiturn",
        "description": "输电线路绝缘子缺陷诊断数据集（D2系列，Turn1 完整描述 + ROI 裁剪）",
        "total_records": stats["train"]["count"] + stats["valid"]["count"],
        "train_records": stats["train"]["count"],
        "valid_records": stats["valid"]["count"],
        "crop_roi": crop_roi,
        "roi_padding": padding,
        "augmented": augment,
        "class_stats": {classes[cid]: n for cid, n in sorted(class_stats.items())},
        "defect_combos": dict(defect_combos.most_common()),
        "train": stats["train"],
        "valid": stats["valid"],
    }
    (DST / "metadata" / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n=== 筛选完成 ===")
    print(f"ROI 裁剪: {crop_roi} (padding={padding})")
    print(f"训练集: {stats['train']['count']} 条（缺陷 {stats['train']['defect']} / 正常 {stats['train']['normal']}）")
    print(f"验证集: {stats['valid']['count']} 条（缺陷 {stats['valid']['defect']} / 正常 {stats['valid']['normal']}）")
    print(f"输出目录: {DST}")


if __name__ == "__main__":
    main()
