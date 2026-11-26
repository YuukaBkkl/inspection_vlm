# 绝缘子缺陷诊断数据集（LoRA2）

从 `power_grid_inspection_powerllava_multiturn` 中筛选的 D2 绝缘子系列数据。

## 数据规模

| 划分 | 总数 | 缺陷 | 正常 |
|------|------|------|------|
| train | 1280 | 1264 | 16 |
| valid | 320 | 320 | 0 |

**注意：正常样本极少（仅 16 条），模型可能偏向"总是报告缺陷"。**

## 目录结构

```
insulator_defect/
├── images/           # 原始图片（保留原始文件名）
│   ├── train/        # 1280 张
│   └── valid/        # 320 张
├── labels/           # YOLO 标注（供 CV 模型训练用）
│   ├── train/        # 1280 个 .txt
│   └── valid/        # 320 个 .txt
├── annotations/      # VLM 训练用 JSONL
│   ├── train.jsonl
│   └── valid.jsonl
├── metadata/
│   └── dataset_info.json
└── README.md
```

## 类别定义

| class_id | 类别名 | 说明 |
|----------|--------|------|
| 5 | Insulator | 整串绝缘子 |
| 7 | ls_broken | 绝缘子破损（伞裙掉瓷、缺边、断裂） |
| 8 | ls_flashed | 绝缘子闪络（发白、焦黄、污闪斑块） |
| 9 | ls_good | 绝缘子完好 |

## JSONL 格式

```json
{
  "id": "insulator_train_000001",
  "image": "images/train/D2_000000795.jpeg",
  "instruction": "请分析这张绝缘子串图片中各片绝缘子的状态，判断是否存在缺陷并给出处置建议。",
  "response": "图中存在绝缘子破损缺陷。绝缘子破损会缩短有效爬电距离并削弱机械可靠性，严重时可能诱发污闪或击穿。缺陷等级建议判定为严重缺陷，应记录在案，并尽快安排现场复核、补修或更换处理。",
  "defect_types": ["ls_broken"],
  "has_defect": true,
  "bboxes": [
    {"class_id": 5, "class_name": "Insulator", "bbox": [cx, cy, w, h]},
    {"class_id": 7, "class_name": "ls_broken", "bbox": [cx, cy, w, h]},
    ...
  ],
  "source": "D2_000000795"
}
```

## 缺陷组合分布

| 组合 | 数量 |
|------|------|
| 仅闪络 | 772 |
| 仅破损 | 760 |
| 破损+闪络 | 52 |
| 正常 | 16 |

## 使用建议

### CV 模型（YOLO-seg）
- 使用 `labels/` 中的 YOLO 标注训练分割模型
- 标注层级：整串（class 5）→ 单片状态（class 7/8/9）
- 推荐先训练整串检测，再分割单片

### VLM 模型（LoRA2）
- 使用 `annotations/` 中的 JSONL 训练
- `response` 字段是结构化的缺陷诊断结果
- `bboxes` 字段保留了完整的空间标注信息，可用于多模态对齐

### 流水线集成
```
视频帧 → 直方图筛帧 → YOLO-seg 检测绝缘子串
  ├─ 无绝缘子 → LoRA1（通用场景描述）
  └─ 有绝缘子 → 分割 ROI → 重配 processor → LoRA2（缺陷诊断）
```

## 数据来源

- 原始数据集：`D:\Git\xidian\power_grid_inspection_powerllava_multiturn`
- 筛选条件：文件名以 `D2_` 开头（绝缘子系列）
- 筛选时间：2026-11-23
