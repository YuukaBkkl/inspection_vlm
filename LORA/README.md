# LORA — SmolVLM-256M 电力巡检 LoRA 微调模块

## 概述

本模块负责 `SmolVLM-256M-Instruct` 在电力巡检场景下的 LoRA 微调，采用**双 LoRA 矩阵**按任务类型拆分训练：

- **LoRA1（全场景安全描述）**：对应数据集 `data/inspecsafe_v1/`（从 InspecSafe-V1 筛选的电力子集），训练场景描述与风险等级判断（`Normal` / `Level01` / `Level02` / `Level03`）。
- **LoRA2（绝缘子缺陷诊断）**：对应数据集 `data/insulator_defect/`（从 `power_grid_inspection_powerllava_multiturn` 筛选的 D2 绝缘子子集），训练绝缘子缺陷识别（破损 `ls_broken` / 闪络 `ls_flashed` / 正常 `ls_good`）与处置建议。

训练数据统一采用 **图片文件独立存储 + JSONL 标注 + PyTorch Dataset 动态读取** 的组织方式，图片与标注解耦。

## 目录结构

```text
LORA/
├── configs/
│   ├── training.yaml              # LoRA1（场景安全描述）训练配置
│   └── training_insulator.yaml    # LoRA2（绝缘子 ROI 缺陷诊断，含 4 档自适应 processor）训练配置
├── data/
│   ├── inspecsafe_v1/             # 场景安全描述数据集（train: 656 / test: 213）
│   │   ├── annotations/           # train.jsonl, test.jsonl
│   │   ├── images/                # train/, test/
│   │   └── metadata/              # dataset_info.json
│   └── insulator_defect/          # 绝缘子缺陷诊断数据集（train: 1280 / valid: 320）
│       ├── annotations/           # train.jsonl, valid.jsonl
│       ├── images/                # train/, valid/
│       ├── labels/                # train/, valid/（YOLO 格式检测标注）
│       └── metadata/              # dataset_info.json
├── outputs/                       # 训练输出（lora_train/, smoke_test/）
├── scripts/
│   ├── filter_inspecsafe.py       # 从 InspecSafe-V1 筛选电力巡检样本
│   ├── filter_insulator.py        # 从 POWER-LLaVA 多轮版筛选 D2 绝缘子样本（支持 ROI 裁剪与旋转增强）
│   ├── translate_and_compress.py  # 通用英译与短句结构化压缩工具（export / apply）
│   ├── validate_dataset.py        # JSONL 与图片完整性校验
│   └── train_lora.py              # PowerInspectionDataset、collate_fn 与 LoRA 训练主逻辑
└── main.py                        # 训练入口（支持 --config 与 --smoke-test）
```

## JSONL 样本格式

`annotations/*.jsonl` 每行一条独立 JSON 对象，训练脚本核心读取 `image`、`instruction`、`response` 三个字段，其余字段作为元信息保留：

- **`inspecsafe_v1` 示例**：
  ```json
  {
    "id": "power_train_000001",
    "image": "images/train/img_000001.jpg",
    "instruction": "Describe this image and analyze the risk level.",
    "response": "In the coal conveyor bridge scene...",
    "risk_level": "Normal",
    "source_point": "power-Level04-SuspendedRail-000901",
    "data_type": "Normal_data"
  }
  ```
- **`insulator_defect` 示例**：
  ```json
  {
    "id": "insulator_train_000001",
    "image": "images/train/D2_000000795.jpeg",
    "instruction": "请分析这张绝缘子串图片中各片绝缘子的状态，判断是否存在缺陷并给出处置建议。",
    "response": "图中存在绝缘子破损缺陷...",
    "defect_types": ["ls_broken"],
    "has_defect": true,
    "bboxes": [{"class_id": 7, "class_name": "ls_broken", "bbox": [0.51, 0.43, 0.09, 0.14]}],
    "source": "D2_000000795"
  }
  ```

## 数据集筛选逻辑

### 1. `inspecsafe_v1`（`scripts/filter_inspecsafe.py`）
- **场景过滤**：仅提取 `power*` 电力巡检点目录（覆盖 `Normal_data` 与 `Anomaly_data`）。
- **Normal 全局文本去重**：`Anomaly_data` 全量保留；`Normal_data` 在每个 split 内按原始文本全局去重，每条唯一描述均匀保留至多 `--max-normal-per-text`（默认 `2`）帧，缓解连续帧高度冗余及正负样本失衡（`train`: 305 条，Normal 224 / Anomaly 81；`test`: 110 条，Normal 89 / Anomaly 21）。
- **输出格式统一**：将所有样本的 `response` 规范为 `Scene: <场景描述> | Risk: <Normal/Level01/Level02/Level03>`（剥离 Anomaly 末尾重复的 `"Therefore, the safety level is ..."` 并为 Normal 补齐 `| Risk: Normal`）。

### 2. `insulator_defect`（`scripts/filter_insulator.py`）
- **保留 Turn 1 完整视觉描述**：不再截断丢弃 `"综合判断："` 之前的视觉细节，保留全部 Turn 1 描述（避免退化为固定模板，同时便于后续统一批处理英译）。
- **ROI 裁剪对齐（默认开启）**：依据标注中的 `Insulator`（`class_id=5`）整串框外扩 `roi_padding=0.1` 裁剪局部绝缘子图，并同步转换 YOLO 坐标（可用 `--no-crop-roi` 关闭），使训练输入尺度与推理流水线一致。
- **验证集补齐与训练集平衡**：按原始图干（剥离 `d/h` 翻转后缀）将约 20% 的正常样本整组迁入 `valid`（防泄漏且解决 `valid` 无正常样本问题），再对 `train` 正常样本做 `90/180/270` 度旋转增强（可用 `--no-augment-normal` 关闭）。

## Processor 自适应选档（与推理流水线对齐）

LoRA2 的输入是离线裁好的 ROI 图，尺寸随拍摄距离变化，因此训练侧同样按 4 档选档（`scripts/train_lora.py`，配置见 `configs/training_insulator.yaml` 的 `processor` 段）：

```text
L = clamp( 512 * ceil(max(W, H) / 512), 512, 2048 )   # 按数据集图片自身尺寸
每个样本使用 processor[L]（size = L, max_image_size = 512）
```

- 档位与推理侧完全一致：**512 / 1024 / 1536 / 2048**，`max_image_size` 恒 512（须等于视觉编码器输入边长）。
- 视觉 token 数：`tokens = tiles * 64`，`tiles` 为 512 网格切块数（网格 > 1×1 时 +1 张全局缩略图），2048 档最多 17 tiles ≈ 1088 token。
- **与推理侧的差异**：训练侧不做"防反超降档"——数据集是已裁好的 ROI，没有原帧参照；推理侧会额外保证 ROI 的 token 数不超过整图默认 2048 档。
- `max_seq_length` 设为 1536：覆盖 1088 视觉 token + instruction/response，避免截断后无有效监督 token。
- LoRA1（`configs/training.yaml`）不涉及裁剪，`processor: {}` 沿用模型默认 2048。

## 使用方法

在 `LORA/` 目录下执行：

```bash
# 1. 构建 / 重建数据集
python scripts/filter_inspecsafe.py
python scripts/filter_insulator.py

# 2. （可选）导出唯一文本清单交由外部 API 英译与短句结构化压缩，再回填
python scripts/translate_and_compress.py export --inputs data/insulator_defect/annotations/train.jsonl data/insulator_defect/annotations/valid.jsonl --preset insulator --output outputs/insulator_to_translate.jsonl
# （外部 API 填充 translated_text 后）
python scripts/translate_and_compress.py apply --inputs data/insulator_defect/annotations/train.jsonl data/insulator_defect/annotations/valid.jsonl --mapping outputs/insulator_translated.jsonl --preset insulator

# 3. 校验数据集完整性
python scripts/validate_dataset.py

# 4. 冒烟测试（验证代码链路）
python main.py --config configs/training.yaml --smoke-test
python main.py --config configs/training_insulator.yaml --smoke-test

# 5. 正式训练
python main.py --config configs/training.yaml              # LoRA1：场景安全描述
python main.py --config configs/training_insulator.yaml    # LoRA2：绝缘子缺陷诊断（ROI 模式）
```
