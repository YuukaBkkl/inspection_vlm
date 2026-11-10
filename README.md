# robot_inspection_vlm

电场巡检场景下，在机器狗端侧部署 VLM（SmolVLM）完成视频巡检任务的流水线。

## 架构总览

双线程生产者-消费者模型，模型仅在线程启动时加载一次：

```
主线程（启动、停止、管理）
        │
  ┌─────┼──────────────┐
  ▼     ▼
线程A：采集        线程B：推理
CaptureWorker     InferenceWorker
VideoCapture      SmolVLM
  │                 ▲
  ▼                 │
采样(sampler)       │
  │                 │
  └─► frames 有界队列 ┘
     （队列满丢最旧帧）

后处理（JSONL 落盘）由 InferenceWorker 内联回调完成，暂不设独立线程/队列。
```

## 模块划分

| 包 | 职责 |
|---|---|
| `capture/` | 视频源适配层：本地视频 / 摄像头 / RTSP，统一基类对外提供相同接口 |
| `frame/` | 帧处理：`sampler` 固定间隔采样（首版）；`selector` 内容筛选留接口；`CaptureWorker` 采集线程主体；`FrameItem` 帧元数据 |
| `inference/` | 推理层：`SmolVLMEngine` 模型加载与推理；`InferenceWorker` 从队列取帧调用引擎 |
| `pipeline/` | 流水线管理：`queues` 有界队列定义；`runner` 双线程生命周期管理 |
| `postprocess/` | 后处理：模型文本输出解析为结构化 JSON、封装中文巡检报告、落盘存储 |
| `utils/` | 工具：线程安全日志等 |

## 已确认的设计决策
实时更新在 确定的方案.md 文件中

## 目录结构

```
robot_inspection_vlm/          # 仓库根
├── pyproject.toml
├── configs/                   # default.yaml 全局配置 / tasks.yaml 巡检任务定义
├── models/                    # 模型权重存放（不入库）
├── data/                      # 测试视频与图像
├── outputs/                   # 运行产物（结构化结果、报告）
├── scripts/                   # 辅助脚本
├── robot_inspection_vlm/      # Python 包（同名的源码包）
├── tests/
└── LORA/                      # SmolVLM LoRA 微调（数据集构建 + 训练）
```

## LoRA 微调

`LORA/` 是 SmolVLM-256M-Instruct 在电力巡检场景上的 LoRA 微调模块，包含从数据集构建到训练的完整链路：

- `data/inspecsafe_v1/`：从 InspecSafe-V1 筛选的电力巡检数据集（图片 + JSONL 标注）
- `scripts/filter_power_dataset.py`：从原始数据集筛选并生成训练用 JSONL
- `scripts/validate_dataset.py`：数据集完整性校验
- `scripts/train_lora.py`：LoRA 训练实现
- `configs/training.yaml`：训练配置（超参、LoRA 参数、目标模块）
- `main.py`：训练入口

详见 [LORA/README.md](LORA/README.md)。

## 使用

```bash
pip install -e .
python -m robot_inspection_vlm.main   # 框架搭建期，入口尚未接通

# LoRA 微调
cd LORA
python scripts/filter_power_dataset.py    # 构建数据集
python scripts/validate_dataset.py       # 校验数据集
python main.py --config configs/training.yaml   # 开始训练
```
