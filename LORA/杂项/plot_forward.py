#这个文件可视化了SmolVLM-256M-Instruct模型的前向传播流程

# -*- coding: utf-8 -*-
"""
Idefics3 / SmolVLM-256M 前向传播流程图（含输入前处理）
- 依据: 模型结构.txt + HuggingFace blog "Visualizing How VLMs Work"
- 图像默认 512x512/split，切分为 N 个 split（示例 N=13）
- 输出: forward_flow.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_IN   = "#FDE7F3"   # 输入
C_PRE  = "#FEF3C7"   # 预处理
C_VI   = "#DBEAFE"   # 视觉分支
C_TX   = "#FEF3C7"   # 文本分支
C_CON  = "#DCFCE7"   # 连接/合并
C_LM   = "#E9D5FF"   # 解码器

fig, ax = plt.subplots(figsize=(12, 19))
ax.set_xlim(0, 100)
ax.set_ylim(0, 255)
ax.axis("off")

def box(cx, cy, w, h, title, sub, color, edge="#94a3b8"):
    ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
                 boxstyle="round,pad=0.6,rounding_size=1.2",
                 linewidth=1.3, edgecolor=edge, facecolor=color))
    ax.text(cx, cy + (1.7 if sub else 0), title, ha="center", va="center",
            fontsize=10.5, fontweight="bold")
    if sub:
        ax.text(cx, cy - (2.6 if sub else 0), sub, ha="center", va="center",
                fontsize=8.7, color="#1e293b")

def arrow(p1, p2, text=None, color="#334155", tx=0, ty=0, fs=8.4):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                 linewidth=1.4, color=color))
    if text:
        ax.text((p1[0]+p2[0])/2 + tx, (p1[1]+p2[1])/2 + ty, text, ha="center",
                va="center", fontsize=fs, color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

# ---------- 标题 ----------
ax.text(50, 250, "Idefics3 / SmolVLM-256M 前向传播流程图", ha="center",
        fontsize=15, fontweight="bold", color="#0f172a")
ax.text(50, 244.5, "预处理  →  视觉编码  →  Connector(pixel shuffle)  →  合并  →  Llama 解码  →  LM Head",
        ha="center", fontsize=9.5, color="#475569")

# ---------- 预处理 ----------
box(22, 230, 32, 6, "原始图像 Image", "(任意尺寸)", C_IN)
box(22, 214, 34, 8, "图像切分 Split", "切成 N 个 split，每个 [3,512,512]\n示例 N=13", C_PRE)
arrow((22, 227), (22, 218), color="#b45309")

box(78, 230, 32, 6, "Prompt 文本", "(原始文本)", C_IN)
box(78, 214, 38, 8, "Tokenizer + <image> 展开", "每个 <image> → N×64 占位 token\n示例 13×64=832 个", C_PRE)
arrow((78, 227), (78, 218), color="#b45309")

# ---------- 视觉分支 ----------
box(22, 192, 36, 8, "Conv2d patch_embedding", "3→768, kernel=16, stride=16", C_VI)
arrow((22, 210), (22, 196), "[N,3,512,512]", color="#1d4ed8", tx=-16, ty=-2)

box(22, 176, 32, 7, "+ position_embedding", "Embedding(1024, 768)", C_VI)
arrow((22, 188), (22, 179.5), "[N,768,32,32] → [N,1024,768]", color="#1d4ed8", tx=-20, ty=-2)

box(22, 154, 34, 10, "12 × Idefics3EncoderLayer", "self_attn(768→768)\nMLP 768→3072→768, GELU", C_VI)
arrow((22, 172.5), (22, 159.5))

box(22, 138, 32, 6, "post_layernorm", "LayerNorm(768)", C_VI)
arrow((22, 149), (22, 141))

# ---------- 文本分支 ----------
box(78, 192, 30, 7, "embed_tokens", "Embedding(49280, 576)", C_TX)
arrow((78, 210), (78, 195.5), "[T_text,576] (含 N×64 图像占位)", color="#b45309", tx=14, ty=-2)

# ---------- Connector ----------
box(50, 120, 34, 8, "pixel_shuffle (scale=4)", "[N,1024,768] → [N,64,12288]", C_CON)
# 视觉 → connector
arrow((22, 135), (22, 120), color="#1d4ed8")
arrow((22, 120), (33, 120), color="#1d4ed8")

box(50, 100, 34, 8, "modality_projection", "Linear(12288→576) → [N,64,576]", C_CON)
arrow((50, 116), (50, 104), "[N,64,12288]", color="#16a34a", tx=15, ty=-2)

# ---------- 合并 ----------
box(50, 80, 40, 8, "inputs_merger (masked_scatter)", "把 N×64 个图像占位 token 替换为视觉特征", C_CON)
arrow((50, 96), (50, 84), "[N×64,576]  flatten", color="#16a34a", tx=14, ty=-2)
# 文本 → merge
arrow((78, 188.5), (78, 80), color="#b45309")
arrow((78, 80), (63, 80), color="#b45309")

# ---------- 解码器 ----------
box(50, 58, 42, 11, "30 × LlamaDecoderLayer", "RMSNorm → self_attn(576) → RMSNorm\nMLP: 576→1536→576 (SiLU)  ·  RoPE", C_LM)
arrow((50, 76), (50, 63.5), "[T_merged,576]", color="#7c3aed", tx=14, ty=-2)

box(50, 41, 34, 6, "final norm", "LlamaRMSNorm(576)", C_LM)
arrow((50, 52.5), (50, 44))

# ---------- LM Head ----------
box(50, 26, 32, 7, "lm_head", "Linear(576→49280)", C_LM)
arrow((50, 38), (50, 29.5))

box(50, 12, 36, 6, "输出 logits", "[T_merged, 49280]", C_IN)
arrow((50, 22.5), (50, 15.5), "[T_merged,49280]")

# ---------- Data Prep 说明 ----------
ax.text(50, 3.5, "Data Prep: 目标序列右移一位用于预测下一个 token；图像占位 token 位置用 <pad> 掩码，不计入 loss。",
        ha="center", fontsize=8.8, color="#64748b", style="italic")

# ---------- 图例 ----------
for i, (t, c) in enumerate([("预处理", C_PRE), ("视觉分支", C_VI), ("文本分支", C_TX), ("连接/合并", C_CON), ("解码器", C_LM)]):
    ax.add_patch(FancyBboxPatch((80, 52-i*5), 1.8, 2.6, boxstyle="round,pad=0.2",
                 fc=c, ec="#94a3b8", lw=0.8))
    ax.text(82.8, 53.3-i*5, t, fontsize=9, va="center")

plt.tight_layout()
plt.savefig("forward_flow.png", dpi=160, bbox_inches="tight", facecolor="white")
print("saved -> forward_flow.png")
