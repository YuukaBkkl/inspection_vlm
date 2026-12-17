"""通用数据集英译与短句结构化压缩工具（规则与流程封装，具体翻译由外部模型 API 执行）。

设计目标：
1. 与具体数据集解耦：通过 PRESETS 支持 `insulator`、`safety`、`generic` 等多种任务格式，
   不仅服务于 `insulator_defect`，也可直接复用于其他巡检/VLM 数据集。
2. 与具体模型 API 解耦：采用两阶段离线工作流（export -> 外部 API 执行 -> apply），
   同时提供 `build_api_prompt()` 与 `validate_compressed_text()` 供外部 API 脚本直接导入调用。
3. 文本去重：先对原始文本按内容哈希去重，避免重复调用 API 浪费额度。

典型用法（在 LORA/ 目录下）：
    # 1. 导出待翻译/压缩的去重清单与 Prompt 模板
    python scripts/translate_and_compress.py export ^
        --inputs data/insulator_defect/annotations/train.jsonl data/insulator_defect/annotations/valid.jsonl ^
        --preset insulator ^
        --output outputs/insulator_to_translate.jsonl

    # 2. （由你的外部模型 API 脚本读取上述文件，生成带 translated_text 字段的 JSONL）

    # 3. 校验格式并将结果回填到数据集 JSONL（保留 response_raw 原文）
    python scripts/translate_and_compress.py apply ^
        --inputs data/insulator_defect/annotations/train.jsonl data/insulator_defect/annotations/valid.jsonl ^
        --mapping outputs/insulator_translated.jsonl ^
        --preset insulator ^
        --backup-field response_zh
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path

# 电力巡检专业术语英译词表（注入 API Prompt，防止直译偏差）
POWER_GLOSSARY: dict[str, str] = {
    "绝缘子串": "insulator string",
    "盘形绝缘子": "disc insulator",
    "伞裙": "shed",
    "金具": "hardware fitting",
    "釉层": "glaze",
    "瓷质": "porcelain core",
    "破损": "breakage / broken",
    "闪络": "flashover",
    "污闪": "pollution flashover",
    "击穿": "electrical breakdown",
    "爬电距离": "creepage distance",
    "机械可靠性": "mechanical reliability",
    "严重缺陷": "severe defect",
    "一般缺陷": "minor defect",
    "巡检": "inspection",
    "变电站": "substation",
    "输电线路": "transmission line",
}

_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass(frozen=True)
class CompressionPreset:
    """数据集英译与结构化压缩预设规则。"""

    name: str
    target_instruction: str
    output_format: str
    required_keys: tuple[str, ...]
    max_words: int
    extra_rules: tuple[str, ...]


PRESETS: dict[str, CompressionPreset] = {
    "insulator": CompressionPreset(
        name="insulator",
        target_instruction=(
            "Inspect the insulator in this image. State the defect type, "
            "brief visual evidence, and recommended action."
        ),
        output_format=(
            "Defect: <None | Breakage | Flashover | Breakage+Flashover> | "
            "Evidence: <1 concise sentence describing visible insulator condition> | "
            "Action: <1 concise sentence on technical consequence and action>"
        ),
        required_keys=("Defect:", "Evidence:", "Action:"),
        max_words=65,
        extra_rules=(
            "Omit generic background filler (e.g., blurred sky/ground) unless relevant to the defect.",
            "If no defect is present, set Defect to None and state intact sheds/surface in Evidence.",
            "Keep the entire output within 35-60 English words on a single line.",
        ),
    ),
    "insulator_strict": CompressionPreset(
        name="insulator_strict",
        target_instruction=(
            "Inspect the insulator in this image. State the defect type, "
            "the visible evidence, and the recommended action."
        ),
        output_format=(
            "Defect: <None | Breakage | Flashover | Breakage+Flashover> | "
            "Evidence: <<= 12 words on the damaged shed and its appearance> | "
            "Action: <<= 15 words on technical consequence and recommendation>"
        ),
        required_keys=("Defect:", "Evidence:", "Action:"),
        max_words=40,
        extra_rules=(
            "Do NOT describe camera distance, framing, background, sky, ground, weather, or overall composition.",
            "Do NOT restate that the image shows an insulator string; start directly from the defect.",
            "Omit intact parts of the string unless compared against the defect in <= 5 words.",
            "If no defect is present, set Defect to None and state intact sheds/surface in Evidence (<= 10 words).",
            "Keep the whole output within 20-35 English words on a single line.",
        ),
    ),
    "safety": CompressionPreset(
        name="safety",
        target_instruction=(
            "Describe the substation scene and state the risk level "
            "(Normal, Level01, Level02, or Level03)."
        ),
        output_format="Scene: <1-2 concise sentences of key equipment/personnel> | Risk: <Normal | Level01 | Level02 | Level03>",
        required_keys=("Scene:", "Risk:"),
        max_words=55,
        extra_rules=(
            "Preserve key personnel safety gear and equipment status details.",
            "Keep the entire output within 20-50 English words on a single line.",
        ),
    ),
    "generic": CompressionPreset(
        name="generic",
        target_instruction="Describe the key visual findings concisely.",
        output_format="Summary: <1-2 concise sentences>",
        required_keys=("Summary:",),
        max_words=60,
        extra_rules=(
            "Translate accurately into natural technical English and remove redundant phrasing.",
            "Keep the output within 20-55 English words on a single line.",
        ),
    ),
}


def compute_text_id(text: str) -> str:
    """为原始文本生成稳定短哈希 ID，用于去重与映射回填。"""
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:12]


def format_glossary_block(glossary: dict[str, str] | None = None) -> str:
    """将术语词表格式化为 Prompt 文本块。"""
    terms = glossary or POWER_GLOSSARY
    return "\n".join(f"- {zh} -> {en}" for zh, en in terms.items())


def build_api_prompt(
    source_text: str,
    preset_name: str = "insulator",
    meta: dict | None = None,
) -> dict[str, str]:
    """构建供外部大模型 API 调用的 system_prompt 与 user_prompt。

    外部 API 脚本可直接 import 本函数使用。
    """
    if preset_name not in PRESETS:
        raise ValueError(f"未知 preset: {preset_name}，可选: {list(PRESETS)}")
    preset = PRESETS[preset_name]

    rules_text = "\n".join(f"{i}. {rule}" for i, rule in enumerate(preset.extra_rules, 1))
    system_prompt = (
        "You are a power-grid inspection technical translator and data compressor "
        "for a lightweight edge Vision-Language Model (256M).\n"
        "Translate the input Chinese/English inspection annotation into concise, "
        "structured English strictly following the required output format.\n\n"
        f"Required Output Format:\n{preset.output_format}\n\n"
        f"Rules:\n{rules_text}\n"
        "Output ONLY the formatted single-line string without markdown, quotes, or extra explanation.\n\n"
        f"Domain Glossary:\n{format_glossary_block()}"
    )

    meta_hint = ""
    if meta:
        meta_hint = f"\nMetadata hint: {json.dumps(meta, ensure_ascii=False)}"
    user_prompt = f"Source annotation:\n{source_text.strip()}{meta_hint}"

    return {"system_prompt": system_prompt, "user_prompt": user_prompt}


def validate_compressed_text(
    text: str,
    preset_name: str = "insulator",
) -> list[str]:
    """校验 API 生成的英译压缩文本是否符合格式与长度约束，返回问题列表。"""
    if preset_name not in PRESETS:
        raise ValueError(f"未知 preset: {preset_name}")
    preset = PRESETS[preset_name]

    issues: list[str] = []
    cleaned = text.strip()
    if not cleaned:
        return ["输出为空"]

    if _CHINESE_CHAR_RE.search(cleaned):
        issues.append("仍包含中文字符")

    if "\n" in cleaned:
        issues.append("包含换行符（应为单行）")

    for key in preset.required_keys:
        if key not in cleaned:
            issues.append(f"缺少必需字段标识: {key}")

    word_count = len(cleaned.split())
    if word_count > preset.max_words:
        issues.append(f"词数过多: {word_count} > {preset.max_words}")

    return issues


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cmd_export(args: argparse.Namespace) -> None:
    """导出去重后的待翻译/压缩文本清单，附带完整 API Prompt。"""
    unique_items: dict[str, dict] = {}
    total_rows = 0

    for input_str in args.inputs:
        input_path = Path(input_str)
        rows = load_jsonl(input_path)
        total_rows += len(rows)
        for row in rows:
            src_text = str(row.get(args.field, "")).strip()
            if not src_text:
                continue
            tid = compute_text_id(src_text)
            if tid in unique_items:
                continue

            meta = {}
            for key in ("defect_types", "has_defect", "risk_level"):
                if key in row:
                    meta[key] = row[key]

            prompts = build_api_prompt(src_text, preset_name=args.preset, meta=meta or None)
            unique_items[tid] = {
                "text_id": tid,
                "preset": args.preset,
                "source_text": src_text,
                "meta": meta,
                "system_prompt": prompts["system_prompt"],
                "user_prompt": prompts["user_prompt"],
                "translated_text": "",   # 由外部 API 脚本填充
            }

    out_path = Path(args.output)
    write_jsonl(list(unique_items.values()), out_path)
    print(f"导出完成: 原始样本 {total_rows} 条 -> 去重唯一文本 {len(unique_items)} 条")
    print(f"输出清单: {out_path}")


def cmd_apply(args: argparse.Namespace) -> None:
    """校验 API 翻译结果并回填到目标 JSONL 数据集。"""
    preset = PRESETS[args.preset]
    mapping_rows = load_jsonl(Path(args.mapping))

    text_map: dict[str, str] = {}
    invalid_count = 0
    for item in mapping_rows:
        tid = item.get("text_id") or compute_text_id(item.get("source_text", ""))
        translated = str(item.get(args.translated_field, "")).strip()
        issues = validate_compressed_text(translated, preset_name=args.preset)
        if issues:
            invalid_count += 1
            if invalid_count <= 5:
                print(f"  [校验告警] text_id={tid}: {'; '.join(issues)}")
            if args.strict:
                continue
        text_map[tid] = translated

    if args.strict and invalid_count > 0:
        print(f"[严格模式] 共跳过 {invalid_count} 条校验未通过的翻译")

    target_instruction = args.target_instruction or preset.target_instruction

    for input_str in args.inputs:
        in_path = Path(input_str)
        rows = load_jsonl(in_path)
        updated = 0
        missing = 0

        for row in rows:
            src_text = str(row.get(args.field, "")).strip()
            tid = compute_text_id(src_text)
            if tid not in text_map:
                missing += 1
                continue
            if args.backup_field and args.backup_field not in row:
                row[args.backup_field] = src_text
            row[args.field] = text_map[tid]
            if not args.keep_instruction:
                row["instruction"] = target_instruction
            updated += 1

        out_path = (
            Path(args.output_dir) / in_path.name
            if args.output_dir else in_path
        )
        write_jsonl(rows, out_path)
        print(
            f"回填完成: {out_path} | 总计 {len(rows)} 条 | "
            f"已更新 {updated} 条 | 未匹配 {missing} 条"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="通用 VLM 数据集英译与短句结构化压缩工具（支持 export / apply）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="导出待翻译的去重文本清单与 API Prompt")
    p_exp.add_argument("--inputs", nargs="+", required=True, help="输入 JSONL 文件列表")
    p_exp.add_argument("--output", required=True, help="输出的待翻译 JSONL 路径")
    p_exp.add_argument("--preset", choices=list(PRESETS), default="insulator", help="压缩预设")
    p_exp.add_argument("--field", default="response", help="待处理字段名（默认 response）")
    p_exp.set_defaults(func=cmd_export)

    p_app = sub.add_parser("apply", help="校验并回填外部 API 翻译结果")
    p_app.add_argument("--inputs", nargs="+", required=True, help="待回填的数据集 JSONL 列表")
    p_app.add_argument("--mapping", required=True, help="API 输出的映射 JSONL 路径")
    p_app.add_argument("--preset", choices=list(PRESETS), default="insulator", help="校验预设")
    p_app.add_argument("--field", default="response", help="待替换字段名（默认 response）")
    p_app.add_argument("--translated-field", default="translated_text", help="映射文件中的译文字段名")
    p_app.add_argument("--backup-field", default="response_zh", help="原文备份字段名（空串表示不备份）")
    p_app.add_argument("--target-instruction", default="", help="覆盖 instruction 的英文指令（留空用预设）")
    p_app.add_argument("--keep-instruction", action="store_true", help="保持原 instruction 不变")
    p_app.add_argument("--output-dir", default="", help="输出目录（留空则原地覆盖输入 JSONL）")
    p_app.add_argument("--strict", action="store_true", help="严格模式：跳过校验不通过的译文")
    p_app.set_defaults(func=cmd_apply)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
