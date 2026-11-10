#这个文件输出了SmolVLM-256M-Instruct模型的所有线性层及其参数
import torch
import torch.nn as nn

from transformers import AutoModelForImageTextToText


MODEL_PATH = r"D:\Git\xidian\SmolVLM-256M-Instruct"

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    _attn_implementation="eager",
)

# 打印视觉分支中的线性层
print("\n========== VISION ==========")

for name, module in model.named_modules():
    if (
        "vision_model" in name
        and isinstance(module, nn.Linear)
    ):
        print(name, module.in_features, module.out_features)


# 打印语言分支中的线性层
print("\n========== LANGUAGE ==========")

for name, module in model.named_modules():
    if (
        "text_model" in name
        and isinstance(module, nn.Linear)
    ):
        print(name, module.in_features, module.out_features)