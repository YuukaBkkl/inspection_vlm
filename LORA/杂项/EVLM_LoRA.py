#这个文件复现了EVLM论文中的LoRA微调的设置

import torch
import torch.nn as nn

from transformers import AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model


MODEL_PATH = r"D:\Git\xidian\SmolVLM-256M-Instruct"


# ============================================================
# 1. 加载原始 SmolVLM-256M-Instruct
# ============================================================

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    _attn_implementation="eager",
)


# ============================================================
# 2. 定义 EVLM 论文中的目标模块
# ============================================================

LANGUAGE_TARGETS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}

VISION_TARGETS = {
    "out_proj",
    "fc1",
    "fc2",
}


# ============================================================
# 3. 根据模型真实结构查找目标模块
# ============================================================

language_module_names = []
vision_module_names = []

for name, module in model.named_modules():

    # 只选择 PyTorch Linear 层
    if not isinstance(module, nn.Linear):
        continue

    # 语言编码器
    if (
        "text_model" in name
        and name.split(".")[-1] in LANGUAGE_TARGETS
    ):
        language_module_names.append(name)

    # 视觉编码器
    elif (
        "vision_model" in name
        and name.split(".")[-1] in VISION_TARGETS
    ):
        vision_module_names.append(name)


# ============================================================
# 4. 检查目标是否存在
# ============================================================

if not language_module_names:
    raise RuntimeError(
        "没有匹配到语言分支的目标模块，请检查模型结构"
    )

if not vision_module_names:
    raise RuntimeError(
        "没有匹配到视觉分支的目标模块，请检查模型结构"
    )


print("\n========== LANGUAGE TARGETS ==========")

for name in language_module_names:
    print(name)


print("\n========== VISION TARGETS ==========")

for name in vision_module_names:
    print(name)


# ============================================================
# 5. 显式配置 LoRA
# ============================================================

all_target_names = (
    language_module_names
    + vision_module_names
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.15,
    target_modules=all_target_names,
    bias="none",
    init_lora_weights=True,
)


# ============================================================
# 6. 注入 LoRA
# ============================================================

model = get_peft_model(
    model,
    lora_config,
)


# ============================================================
# 7. 验证
# ============================================================

print("\n========== TRAINABLE PARAMETERS ==========")

model.print_trainable_parameters()


print("\n========== ACTUALLY ADAPTED MODULES ==========")

# for name in model.targeted_module_names:
#     print(name)
for name, param in model.named_parameters():
    if param.requires_grad:
        print(name, param.shape)