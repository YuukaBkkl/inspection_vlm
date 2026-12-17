"""
SmolVLM-256M LoRA 微调训练脚本

提供:
- PowerInspectionDataset: 基于 JSONL 的 VLM 数据集
- collate_fn: 批处理函数
- train(): 训练主函数
"""

import os

from datetime import datetime
from functools import partial
import copy
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

# 缓解显存碎片化，必须在 import torch 之前设置
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import yaml
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)

LORA_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_str: str) -> Path:
    """优先按当前工作目录解析路径，不存在时回退相对 LORA 根目录解析。"""
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    candidate = LORA_ROOT / p
    return candidate if candidate.exists() else p


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(resolve_path(config_path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class PowerInspectionDataset(Dataset):
    """
    电力巡检 VLM 数据集。

    从 JSONL 标注文件读取样本，每条包含图片路径和文本指令-响应对。
    """

    def __init__(
        self,
        annotations_path: str,
        image_root: str,
        processor,
        max_seq_length: int = 512,
        adaptive_processors: Optional[Dict[int, object]] = None,
        adaptive_cfg: Optional[dict] = None,
    ):
        self.processor = processor
        self.adaptive_processors = adaptive_processors or {}
        self.adaptive_cfg = adaptive_cfg or {}
        self.image_root = resolve_path(image_root)
        self.max_seq_length = max_seq_length

        # 加载 JSONL
        self.samples = []
        resolved_ann = resolve_path(annotations_path)
        with open(resolved_ann, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

        print(f"  数据集加载: {resolved_ann}")
        print(f"  样本数: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # 加载图片（用 with 管理句柄，避免长训练中句柄占用）
        image_path = self.image_root / sample["image"]
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        active_processor = self.processor
        if self.adaptive_processors:
            w, h = image.size
            min_e = int(self.adaptive_cfg.get("min_longest_edge", 512))
            max_e = int(self.adaptive_cfg.get("max_longest_edge", 2048))
            step = int(self.adaptive_cfg.get("step", 512))
            aligned = int(math.ceil(max(w, h) / step) * step)
            edge = max(min_e, min(max_e, aligned))
            active_processor = self.adaptive_processors.get(edge, self.processor)

        instruction = sample["instruction"]
        response = sample["response"]

        # 构建对话消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": response},
                ],
            },
        ]

        # 格式 Prompt（仅 user 消息 + generation prompt）
        prompt_text = active_processor.apply_chat_template(
            messages[:1],
            add_generation_prompt=True,
        )

        # 格式完整对话
        full_text = active_processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
        )

        # 处理 Prompt（含图片）
        prompt_inputs = active_processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt",
        )

        # 处理完整对话（含图片）
        full_inputs = active_processor(
            text=full_text,
            images=[image],
            return_tensors="pt",
        )

        # 构建 labels：仅 response 部分计算 loss
        labels = full_inputs["input_ids"].clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        labels[:, :prompt_len] = -100

        # 截断
        if labels.shape[1] > self.max_seq_length:
            labels = labels[:, : self.max_seq_length]
            full_inputs["input_ids"] = full_inputs["input_ids"][:, : self.max_seq_length]
            full_inputs["attention_mask"] = full_inputs["attention_mask"][:, : self.max_seq_length]
            if (labels != -100).sum().item() == 0:
                print(
                    f"  [警告] 样本 {sample.get('id', idx)} 截断后无有效监督 token，"
                    f"请调大 max_seq_length（当前 {self.max_seq_length}）或重配 processor"
                )

        item = {
            "input_ids": full_inputs["input_ids"][0],
            "attention_mask": full_inputs["attention_mask"][0],
            "labels": labels[0],
            "pixel_values": full_inputs["pixel_values"][0],
        }
        if "pixel_attention_mask" in full_inputs:
            item["pixel_attention_mask"] = full_inputs["pixel_attention_mask"][0]
        return item


def _pad_tiles(tensors: List[torch.Tensor], fill_value: int = 0) -> torch.Tensor:
    """将不同 tile 数量的图像张量按 max_tiles 补齐后堆叠。"""
    max_tiles = max(t.shape[0] for t in tensors)
    if all(t.shape[0] == max_tiles for t in tensors):
        return torch.stack(tensors)
    trailing_shape = tensors[0].shape[1:]
    out = torch.full(
        (len(tensors), max_tiles, *trailing_shape),
        fill_value,
        dtype=tensors[0].dtype,
    )
    for i, t in enumerate(tensors):
        out[i, : t.shape[0]] = t
    return out


def collate_fn(batch: List[dict], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
    """
    批处理函数：将数据集样本合并为批次张量。

    - input_ids / attention_mask / labels 右填充
    - pixel_values / pixel_attention_mask 按最大 tile 数补齐后堆叠，兼容混合分辨率
    """
    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]
    pixel_values = [item["pixel_values"] for item in batch]

    # 动态填充
    max_len = max(ids.shape[0] for ids in input_ids)

    def pad_tensor(tensors: List[torch.Tensor], fill_value: int) -> torch.Tensor:
        padded = torch.full(
            (len(tensors), max_len),
            fill_value,
            dtype=tensors[0].dtype,
        )
        for i, t in enumerate(tensors):
            padded[i, : t.shape[0]] = t
        return padded

    result = {
        "input_ids": pad_tensor(input_ids, pad_token_id),
        "attention_mask": pad_tensor(attention_masks, 0),
        "labels": pad_tensor(labels, -100),
        "pixel_values": _pad_tiles(pixel_values, 0),
    }
    if "pixel_attention_mask" in batch[0]:
        result["pixel_attention_mask"] = _pad_tiles(
            [item["pixel_attention_mask"] for item in batch], 0
        )
    return result


def setup_lora_model(config: dict, device: str) -> tuple:
    """加载模型并注入 LoRA"""
    model_config = config["model"]
    lora_config = config["lora"]

    model_path = str(resolve_path(model_config["model_path"]))
    # 加载模型
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=getattr(torch, model_config["dtype"]),
        _attn_implementation=model_config["attn_implementation"],
    ).to(device)

    # 加载处理器，并按需构建静态或 4 档自适应 processor
    processor = AutoProcessor.from_pretrained(model_path)
    proc_cfg = config.get("processor") or {}
    adaptive_processors: Dict[int, object] = {}
    if proc_cfg.get("adaptive"):
        min_e = int(proc_cfg.get("min_longest_edge", 512))
        max_e = int(proc_cfg.get("max_longest_edge", 2048))
        step = int(proc_cfg.get("step", 512))
        max_img_e = proc_cfg.get("max_image_size_longest_edge")
        for edge in range(min_e, max_e + 1, step):
            p = copy.deepcopy(processor)
            p.image_processor.size = {"longest_edge": edge}
            if max_img_e is not None:
                p.image_processor.max_image_size = {"longest_edge": int(max_img_e)}
            adaptive_processors[edge] = p
        print(
            f"  已启用 4 档自适应 processor: {sorted(adaptive_processors.keys())}, "
            f"max_image_size={max_img_e}"
        )
    else:
        if proc_cfg.get("size_longest_edge") is not None:
            processor.image_processor.size = {
                "longest_edge": int(proc_cfg["size_longest_edge"])
            }
        if proc_cfg.get("max_image_size_longest_edge") is not None:
            processor.image_processor.max_image_size = {
                "longest_edge": int(proc_cfg["max_image_size_longest_edge"])
            }
        if proc_cfg:
            print(
                f"  已重配 processor: size={processor.image_processor.size}, "
                f"max_image_size={processor.image_processor.max_image_size}"
            )

    # 确保有 pad token
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # 查找目标模块（允许 vision_targets 为空以消融冻结视觉编码器）
    language_targets = set(lora_config.get("language_targets") or [])
    vision_targets = set(lora_config.get("vision_targets") or [])

    target_names = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if "text_model" in name and leaf in language_targets:
            target_names.append(name)
        elif "vision_model" in name and leaf in vision_targets:
            target_names.append(name)

    if not target_names:
        raise RuntimeError("未匹配到任何 LoRA 目标模块")

    # 配置 LoRA
    lora_cfg = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        target_modules=target_names,
        bias=lora_config["bias"],
        init_lora_weights=lora_config["init_lora_weights"],
    )

    model = get_peft_model(model, lora_cfg)

    return model, processor, adaptive_processors


def evaluate(model, test_loader, device) -> float:
    """在测试集上计算平均 loss，用于训练过程中的验证。"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += outputs.loss.item()
            num_batches += 1
    model.train()
    return total_loss / max(num_batches, 1)


def train(config: dict):
    """训练主函数"""
    device_config = config["device"]
    device = (
        "cuda" if (device_config.get("auto") and torch.cuda.is_available())
        else "cpu"
    )
    print(f"训练设备: {device}")

    training_config = config["training"]
    data_config = config["data"]

    # 初始化模型和处理器
    print("\n初始化模型和 LoRA...")
    model, processor, adaptive_processors = setup_lora_model(config, device)
    model.print_trainable_parameters()

    proc_cfg = config.get("processor") or {}

    # 构建数据集
    print("\n构建数据集...")
    train_dataset = PowerInspectionDataset(
        annotations_path=data_config["train_annotations"],
        image_root=data_config["image_root"],
        processor=processor,
        max_seq_length=training_config["max_seq_length"],
        adaptive_processors=adaptive_processors,
        adaptive_cfg=proc_cfg,
    )

    eval_ann = data_config.get("test_annotations") or data_config.get("valid_annotations")
    test_dataset = PowerInspectionDataset(
        annotations_path=eval_ann,
        image_root=data_config["image_root"],
        processor=processor,
        max_seq_length=training_config["max_seq_length"],
        adaptive_processors=adaptive_processors,
        adaptive_cfg=proc_cfg,
    )

    # 构建 DataLoader
    pad_token_id = processor.tokenizer.pad_token_id

    num_workers = training_config.get("num_workers", 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        collate_fn=partial(collate_fn, pad_token_id=pad_token_id),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        collate_fn=partial(collate_fn, pad_token_id=pad_token_id),
    )

    # 优化器和调度器
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    # 按最大步数控制训练，去掉 epoch 概念
    max_steps = training_config["max_steps"]
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        training_config["warmup_steps"],
        max_steps,
    )

    # 训练循环（按 step 训练，去掉 epoch 概念）
    grad_accum = training_config["gradient_accumulation_steps"]
    logging_steps = training_config["logging_steps"]
    eval_steps = training_config["eval_steps"]
    save_steps = training_config["save_steps"]

    # 按日期时间建立独立子目录，避免每次训练覆盖同名文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(training_config["output_dir"])
    if not out_root.is_absolute():
        out_root = LORA_ROOT / out_root
    output_dir = out_root / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n开始训练: max_steps={max_steps}, 有效 batch={training_config['batch_size'] * grad_accum}")
    print(f"输出目录: {output_dir}")

    model.train()
    global_step = 0
    loss_sum = 0.0
    loss_count = 0
    best_eval_loss = float("inf")

    data_iter = iter(train_loader)

    while global_step < max_steps:
        # 每个 step 累积 grad_accum 个 batch
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                # 数据耗尽，重新迭代，循环使用训练样本
                data_iter = iter(train_loader)
                batch = next(data_iter)
            batch = {k: v.to(device) for k, v in batch.items()}

            # 前向传播
            outputs = model(**batch)
            loss = outputs.loss

            # 记录原始 loss（未缩放），用于日志统计
            raw_loss = loss.item()
            loss_sum += raw_loss
            loss_count += 1

            # 反向传播（loss 按累积步数缩放）
            (loss / grad_accum).backward()

        # 完成一次累积更新
        torch.nn.utils.clip_grad_norm_(
            trainable_params,
            training_config["max_grad_norm"],
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        global_step += 1

        # 日志（统计原始 loss 均值）
        if global_step % logging_steps == 0 or global_step == max_steps:
            avg_loss = loss_sum / max(loss_count, 1)
            lr = scheduler.get_last_lr()[0]
            print(
                f"  Step {global_step}/{max_steps} "
                f"Loss={avg_loss:.4f} LR={lr:.2e}"
            )
            loss_sum = 0.0
            loss_count = 0

        # 定期验证（并在刷新最优指标时保存 best 检查点）
        if global_step % eval_steps == 0:
            eval_loss = evaluate(model, test_loader, device)
            print(
                f"  Step {global_step}/{max_steps} "
                f"Eval Loss={eval_loss:.4f}"
            )
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                best_path = output_dir / "best"
                best_path.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_path)
                processor.save_pretrained(best_path)
                print(f"  更新最优检查点 (Eval Loss={best_eval_loss:.4f}): {best_path}")

        # 保存
        if global_step % save_steps == 0:
            save_path = output_dir / f"checkpoint-{global_step}"
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_path)
            processor.save_pretrained(save_path)
            print(f"  保存检查点: {save_path}")

    # 保存最终模型
    final_path = output_dir / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_path)
    processor.save_pretrained(final_path)
    print(f"\n训练完成! 模型已保存到: {final_path}")


def apply_smoke_test(config: dict) -> dict:
    """
    将训练配置临时缩小，用于快速验证代码链路是否通畅。

    覆盖以下参数：micro-batch=1、关闭梯度累积、max_steps=3，
    仅用于验证代码链路，不产生可用模型。
    """
    training = config["training"]
    training["batch_size"] = 1
    training["gradient_accumulation_steps"] = 1
    training["max_steps"] = 3
    training["warmup_steps"] = 0
    training["logging_steps"] = 1
    training["eval_steps"] = 1000  # 冒烟测试不触发验证，仅检查损失是否正常
    training["save_steps"] = 10000  # 不触发保存
    training["output_dir"] = "outputs/smoke_test"
    config.setdefault("_smoke_test", True)
    return config


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SmolVLM LoRA 训练")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="快速验证模式：极小 batch 跑一轮，检查代码是否报错",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.smoke_test:
        config = apply_smoke_test(config)
        print("=" * 50)
        print("SMOKE TEST 模式已启用")
        print("  batch_size=1, max_steps=3, 无梯度累积")
        print("  仅用于验证代码链路，不产生可用模型")
        print("=" * 50)
    train(config)
