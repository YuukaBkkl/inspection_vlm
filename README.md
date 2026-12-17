# robot\_inspection\_vlm

论文题目：《基于视觉语言模型的四足机器人电力巡检系统》或《面向巡检场景的边缘设备视觉语言模型》或《基于视觉语言模型的边缘设备轻量化巡检方案研究》或《面向巡检的端侧视觉语言模型适配与推理调度方法研究》

目前暂时选定题目《基于视觉语言模型的边缘设备轻量化巡检方案研究》

电力巡检场景下，在机器狗端侧部署 VLM（SmolVLM）完成视频巡检任务的流水线。
该论文拟研究以下三个问题：

问题一：模型适配
在资源受限的边缘设备上，通用 VLM 如何适配巡检专业场景？

采用**双 LoRA 矩阵**方案，按任务类型拆分：
- **LoRA1（场景安全描述）**：InspecSafe-V1 电力子集，656 条训练样本，输出场景描述 + 风险等级（Normal/Level01/02），关注人员安全与设备外观。
- **LoRA2（绝缘子缺陷诊断）**：POWER-LLaVA 多轮版 D2 系列，1600 张图片（1280 train / 320 valid），输出缺陷类型（破损/闪络）+ 技术后果 + 处置建议，关注设备物理状态。

已确认：
- InspecSafe-V1 只有一条指令，656 条训练样本仅 170 条唯一回答，无天然多指令场景，多 LoRA 按**任务类型**而非"指令意图"拆分。
- LoRA2 不负责仪表识别/读数：MeasureBench 上 7B 级模型准确率仅 14.6%/10.9%，256M 级 SmolVLM 无可行性。
- 多 LoRA 的必要性需与"单 LoRA 多任务"对照实验验证。
- 绝缘子数据集正常样本极少（仅 16 条），需通过 `--augment-normal` 旋转增强平衡。

问题二：设备资源调度
资源受限条件下，如何实现视频流的高效感知与模型推理？

**确定流水线**：视频帧 → 直方图筛帧 → YOLO-seg 检测绝缘子串 → 有检测结果则分割 ROI 并按 ROI 尺寸选 4 档 processor（512 / 1024 / 1536 / 2048）→ VLM 推理（按任务路由 LoRA1/LoRA2）；无检测结果则整图走默认 2048。

已确认（RTX 4070 Laptop / SmolVLM-256M / bf16）：
- CV 裁 ROI + 按 ROI 重配 processor（`max_image_size` 恒 512）：512 档预处理 0.269s → 0.023s；短输出（12 token）总耗时 -42% ~ -60.5%，50 token 输出仅 -16% ~ -24%，收益随输出变长而收敛。
- 只裁 ROI 不重配 processor 反而更慢（ROI 被放大到 2048，tile 13 → 17，+10%），裁剪必须与 processor 配置联动。
- 单档 512 会把细长 ROI 的宽高比压成 1:1（AR 3.6 → 1.0），是引入 4 档的直接动因，算法见「ROI 自适应 processor 选档（4 档）」。
- YOLO26n-seg（COCO 预训练）可将绝缘子串误检为 "vase" 并准确分割轮廓，需用绝缘子 YOLO 标注微调类别。
- 待对照：大图分块 ROI 推理 vs 机器狗走近拍整图推理。简单巡检报告只需 ROI 级语义（是否正常、有无隐患），不必近拍看清刻度，符合边缘设备轻量化原则。

问题三：开放语义处理

VLM 尽管有指令微调，但VLM的输出仍是开放式的。

如何对开放式的结果进行评价，这既影响巡检输出的报告质量，也影响在问题1中对模型效果的评价

巡检任务组织、结构化风险信息提取、报告生成、结果管理与系统验证。

已确认：
- LoRA1 输出格式不统一（Normal 不写 safety level，Anomaly 才写），需先统一结构化输出 schema。
- LoRA2 输出为结构化缺陷诊断（缺陷类型 + 技术后果 + 处置建议），格式统一，便于自动化评价。

<br />

本项目参考过的所有论文在：”D:\学习啊\西电\毕业论文相关资料“  这个文件夹中

本项目的原始数据集1在：“D:\Git\xidian\InspecSafe-V1\”    这个文件夹中

还有另一个多模态电场数据集在:"D:\Git\xidian\power_grid_inspection_powerllava_multiturn" 已筛选绝缘子数据到 LORA/data/insulator_defect/

## 架构总览

双线程生产者-消费者模型，模型仅在线程启动时加载一次：

```
主线程（启动、停止、管理）
        │
  ┌─────┼──────────────┐
  ▼     ▼
线程A：采集        线程B：推理
CaptureWorker     InferenceWorker
VideoCapture      SmolVLM + YOLO-seg
  │                 ▲
  ▼                 │
采样 / 内容筛选        │
(sampler / selector)   │
  │                 │
  └─► frames 有界队列 ┘
     （队列满丢最旧帧）

后处理（JSONL 落盘）由 InferenceWorker 内联回调完成，暂不设独立线程/队列。
```

## 模块划分

| 包              | 职责                                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------------- |
| `capture/`     | 视频源适配层：本地视频 / 摄像头 / RTSP，统一基类对外提供相同接口                                                                |
| `frame/`       | 帧处理：`sampler` 固定间隔采样；`selector` EVLM 直方图相关性筛选（已接入采集线程，可配置开关）；`CaptureWorker` 采集线程主体；`FrameItem` 帧元数据 |
| `inference/`   | 推理层：`SmolVLMEngine` 模型加载、4 档自适应 processor 选档与推理；`InferenceWorker` 从队列取帧调用引擎；YOLO-seg 检测与 ROI 分割          |
| `pipeline/`    | 流水线管理：`queues` 有界队列定义；`runner` 双线程生命周期管理                                                             |
| `postprocess/` | 后处理：`ReportWriter` 负责每次运行独立落盘（JSONL、证据帧、中文 Markdown 报告）；`parser` 预留结构化解析                             |
| `utils/`       | 工具：线程安全日志等                                                                                           |

### 帧筛选实现说明

`frame/selector.py` 复现 EVLM（IEEE EDGE 2026）Algorithm 1 Phase 1 / Section V-E 的 RGB 直方图相关性筛选：

- 每帧计算 RGB 3D 直方图并做 L2 归一化，与"最近一次被保留的关键帧"直方图计算 Pearson 相关系数；
- `ρ < τ` 时保留当前帧并更新参考直方图，否则丢弃且参考直方图不变；首帧无条件保留；
- 默认 `τ = 0.95`、512 bins（每通道 8 bins），参数位于 `configs/default.yaml` 的 `selector` 段；
- 论文未明确的实现假设：512 bins 取 8×8×8；零方差时相关系数取 0.0；帧索引为 0 基。

接入采集线程后，`sampler.enabled` / `selector.enabled` 可独立开关（默认 selector-only）：
仅 selector 时逐帧做内容去重，入队速率由场景变化决定；两者同时开启时先按时间闸门过滤再内容去重。
性能汇总按重要性输出 `capture_fps`、`keyframe_fps`、`selector_fps`、`selector_kept`、
推理与延迟指标、丢帧与 GPU 指标；`keyframe_fps` 为关键帧入队速率，`selector_fps` 为纯处理耗时换算的算法吞吐。

### ROI 自适应 processor 选档（4 档）

![4 档自适应 ROI processor](docs/adaptive_roi_processor.png)

**动机**：Idefics3 processor 的 `size.longest_edge` 是"强制缩放目标"而不是上限——默认 2048 会把任意输入（含裁剪后的小 ROI）缩放到长边 2048 再按 512 切块，导致小 ROI 被放大、tile 数不降反升（13 → 17）。因此裁剪必须与 processor 配置联动。

**选档规则**（`inference/smolvlm_engine.py` → `select_adaptive_edge`）：

```text
L = clamp( 512 * ceil(max(W_roi, H_roi) / 512), 512, 2048 )
```

- `L` 即该 ROI 使用的 `size.longest_edge`；`max_image_size` 恒为 512（须等于视觉编码器输入边长，不可调）；
- 有效档位只有 **512 / 1024 / 1536 / 2048** 四档：切块网格是 512 的整数倍，中间取值等价于上一档（如 768 ≡ 1024）；
- **防反超保护**：调用方传入 `reference_size`（原帧 W×H），若 `tiles(ROI, L) > tiles(原帧, 2048)`，则逐档 `L -= 512`（最低 512），保证 ROI 的视觉 token 不超过整图默认档。

**视觉 token 计算**：

```text
tiles  = ceil(H'/512) * ceil(W'/512)    # H'/W' 为"宽高取整到 512 倍数"后的边长
tiles += 1                              # 网格 > 1×1 时额外附加 1 张全局缩略图
tokens = tiles * 64                     # 64 = (512 / 16 / 4)^2
```

| 档位 L | tile 数（随宽高比浮动） | 视觉 token |
| --- | --- | --- |
| 512 | 1 | 64 |
| 1024 | 3 ~ 5 | 192 ~ 320 |
| 1536 | 4 ~ 10 | 256 ~ 640 |
| 2048 | 5 ~ 17 | 320 ~ 1088 |

实测（2560×1440 原帧；整图默认 2048 档为 13 tiles / 832 token）：

| ROI | 选中档位 | tile / token | 相对整图默认档（832 token） |
| --- | --- | --- | --- |
| 800×600 | 1024 | 5 / 320 | −62% |
| 1200×900 | 1536 | 10 / 640 | −23% |
| 1400×1400 | 1536 | 10 / 640 | −23% |
| 1600×1200 | 2048 | 13 / 832 | 0%（取满档） |

**实现要点**：

- 4 份 processor 在 `load()` 时一次性 deepcopy 预构建（`_build_roi_processors`），推理期只做 `dict[L]` 查表，无重复拷贝开销；
- `InferenceWorker` 在 `mode="roi"` 时传入 `reference_size=(原帧 W, 原帧 H)`，`mode="full"` 时传 `None`（不启用降档保护）；
- 无检测时整图仍走默认 2048，保证 LoRA1 场景描述的分辨率不降；
- 参数位于 `configs/default.yaml` 的 `inference.roi_processor` 段（`enabled` / `min_longest_edge` / `max_longest_edge` / `step` / `tile_size` / `max_image_size_longest_edge`）。

**与 LoRA2 训练对齐**：`LORA/configs/training_insulator.yaml` 的 `processor.adaptive` 使用同一选档公式（按离线 ROI 图尺寸选档），但**不含防反超降档**——数据集图片是离线裁好的 ROI，没有原帧参照；`max_seq_length` 相应提高到 1536（17 tiles ≈ 1088 token + prompt）。

### 结果落盘与巡检报告

每次运行由 `postprocess.ReportWriter` 创建独立目录，不再由测试脚本直接写日志：

```
outputs/runs/<run_id>/
├── results.jsonl   # 逐帧结构化结果，末行 type=summary 保留总体指标
├── report.md       # 运行信息 + 总体指标 + 关键帧清单 + 证据帧（Markdown）
└── evidence/       # 关键帧 JPEG，文件名 frame_<frame_id>.jpg
```

JSONL 保持一行一条便于机器读取；人工阅读与排版看 `report.md`。

离线验证与参数实验（τ = 0.90 / 0.95 / 0.98）：`python scripts/frame_filter_test.py`。

拼接 InspecSafe-V1 电力巡检视频（默认 4 段，输出 `data/videos/power_concat_4.mp4`）：
`python scripts/concat_power_videos.py`。

## 已确认的设计决策

实时更新在 确定的方案.md 文件中

## 目录结构

```
robot_inspection_vlm/          # 仓库根
├── pyproject.toml
├── configs/                   # default.yaml 全局配置 / tasks.yaml 巡检任务定义
├── models/                    # 模型权重存放（不入库）
├── data/                      # 测试视频与图像
├── docs/                      # README 引用的示意图
├── outputs/                   # 运行产物（runs/<run_id>/：JSONL、报告、证据帧）
├── scripts/                   # 辅助脚本
├── robot_inspection_vlm/      # Python 包（同名的源码包）
├── tests/
└── LORA/                      # SmolVLM LoRA 微调（数据集构建 + 训练）
```

## LoRA 微调

`LORA/` 是 SmolVLM-256M-Instruct 在电力巡检场景上的 LoRA 微调模块，包含从数据集构建到训练的完整链路：

- `data/inspecsafe_v1/`：从 InspecSafe-V1 筛选的电力巡检数据集（图片 + JSONL 标注）
- `data/insulator_defect/`：从 POWER-LLaVA 多轮版筛选的绝缘子缺陷诊断数据集（图片 + YOLO 标注 + JSONL）
- `scripts/filter_inspecsafe.py`：从 InspecSafe-V1 筛选电力巡检数据
- `scripts/filter_insulator.py`：从 POWER-LLaVA 多轮版筛选绝缘子数据（支持 `--augment-normal` 平衡正常样本）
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
python scripts/filter_inspecsafe.py    # 构建 InspecSafe 数据集
python scripts/filter_insulator.py     # 构建绝缘子数据集（可加 --augment-normal 平衡正常样本）
python scripts/validate_dataset.py       # 校验数据集
python main.py --config configs/training.yaml   # 开始训练
```
