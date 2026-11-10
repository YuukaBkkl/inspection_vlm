# InspecSafe-V1 Power 电力巡检数据集

## 概述

从 [InspecSafe-V1](../InspecSafe-V1) 中筛选的电力巡检场景数据集，用于 SmolVLM-256M-Instruct 的 LoRA 微调。

## 数据来源

- 原始数据集: `d:\Git\xidian\InspecSafe-V1\DATA_PATH`
- 筛选条件: 文件夹名以 `power` 开头
- 包含场景: 变电站、配电柜等电力设施巡检

## 目录结构

```
inspecsafe_v1/
├── images/
│   ├── train/          ← 训练图片
│   └── test/           ← 测试图片
├── annotations/
│   ├── train.jsonl     ← 训练标注
│   └── test.jsonl      ← 测试标注
├── metadata/
│   └── dataset_info.json
└── README.md
```

## JSONL 格式

每行一条 JSON，字段如下：

| 字段 | 说明 |
|------|------|
| `id` | 唯一标识，如 `power_train_000001` |
| `image` | 图片相对路径，如 `images/train/img_000001.jpg` |
| `instruction` | 指令 Prompt，请求分析电力巡检安全状况 |
| `response` | 原始 .txt 标注内容（场景描述 + 安全等级评估） |
| `risk_level` | 风险等级: `Normal`, `Level01`, `Level02`, `Level03`, `Level04` |
| `source_point` | 原始巡检点文件夹名，如 `power-Level04-Wheeled-000382` |
| `data_type` | 数据类别: `Normal_data` 或 `Anomaly_data` |

## 风险等级说明

| 等级 | 含义 |
|------|------|
| `Normal` | 正常，无异常 |
| `Level01` | 一级安全风险（最严重） |
| `Level02` | 二级安全风险 |
| `Level03` | 三级安全风险 |
| `Level04` | 四级安全风险（最轻微） |

## 使用方式

### 筛选数据集

```bash
python scripts/filter_power_dataset.py
```

### 校验数据集

```bash
python scripts/validate_dataset.py
```

### 训练

```bash
python main.py --config configs/training.yaml
```
