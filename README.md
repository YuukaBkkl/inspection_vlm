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

1. **语言策略**：模型侧英文 prompt + 英文输出，中文报告由后处理阶段映射生成。
2. **调度范围**：仅帧级调度（入队 / 限流 / 丢最旧帧），暂不做任务级（多 prompt）调度。
3. **帧筛选**：首版只实现 sampler，selector 留接口。
4. **队列**：1 个有界队列（frames），满时丢最旧帧；后处理由 worker 内联回调完成，暂不设独立队列。
5. **线程模型**：双线程生产者-消费者（采集 / 推理）；模型加载一次常驻显存。

详细推导见 [初步方案.md](初步方案.md)。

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
└── tests/
```

## 使用

```bash
pip install -e .
python -m robot_inspection_vlm.main   # 框架搭建期，入口尚未接通
```
