## 概述
此子文件夹负责的是对SmolVLM-256M-Instruct模型的LoRA微调

训练任务是：
$$
\text{问题}+\text{图片}\rightarrow\text{回答}
$$

建议采用：

**图片文件独立存储 + JSONL 保存样本和标注 + Python Dataset 动态读取。**

不建议把数据集写死在训练代码里。

这样组织的好处是：

- 图片和标注分离，方便检查和修改。
- 训练、测试集可以独立管理。
- 后续增加数据增强、LoRA 配置或评估任务时，不需要改变数据集格式。

##  推荐的目录结构

参考项目结构如下，你自作裁量：

```text
LORA/
│
├── data/
│   └── inspecsafe_v1/
│       │
│       ├── images/
│       │   ├── train/
│       │   │   ├── img_000001.jpg
│       │   │   ├── img_000002.jpg
│       │   │   └── ...
│       │   │
│       │   │
│       │   └── test/
│       │       ├── img_002001.jpg
│       │       └── ...
│       │
│       ├── annotations/
│       │   ├── train.jsonl
│       │   └── test.jsonl
│       │
│       ├── metadata/
│       │   ├── dataset_info.json
│       │   └── label_mapping.json
│       │
│       └── README.md
│
├── configs/
│   └── training.yaml
│
├── scripts/
│   ├── validate_dataset.py
│   └── train_lora.py
│
└── main.py//训练主文件
```

这里最重要的是 `annotations/*.jsonl`。

它们将作为训练程序的入口。

图片文件名只是一个 ID，不需要将类别、风险等级或问题内容全部编码到文件名中。

例如：

```text
img_000001.jpg
img_000002.jpg
img_000003.jpg
```

这些图片具体是什么，都由 JSONL 中的标注决定。

---

## JSONL 的样本格式

JSONL 是每行一个独立 JSON 对象。

我建议采用下面的格式，不一定要一样，仅作为你的参考

```json
{
  "id": "inspecsafe_000001",
  "image": "images/train/img_000001.jpg",
  "instruction": "Describe this photo",
  "response": "(根据原始数据集填充)",
  "risk_level": ""
  }
}
```

注意，上面是单条 JSON 的展示格式。

实际 `train.jsonl` 中，是在每个样本之间添加逗号还是每条 JSON 占一行，由你决定







