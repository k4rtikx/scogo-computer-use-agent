"""Merge the local 4B Holo grounding adapter on the CPU for vLLM or SGLang."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from openskydive.gateway.lora import load_checked_lora, local_lora


def export(model: Path, adapter: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    weights = local_lora(str(adapter))
    meta = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if (meta.get("base_model_name_or_path") != "Hcompany/Holo-3.1-4B"
            or config.get("model_type") != "qwen3_5" or config["text_config"]["hidden_size"] != 2560):
        raise ValueError("Expected Hcompany/Holo-3.1-4B and its matching grounding LoRA")
    assets = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json")
    if any(not (model / name).is_file() for name in assets):
        raise ValueError("Missing local Holo tokenizer, template or image processor")

    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    torch.set_num_threads(min(6, torch.get_num_threads()))
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model), dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False,
        use_safetensors=True,
    ).eval().requires_grad_(False)
    wrapped = load_checked_lora(base, str(adapter), weights)
    merged = wrapped.merge_and_unload(safe_merge=True)
    output.mkdir(parents=True, exist_ok=False)
    merged.save_pretrained(output, max_shard_size="3GB")
    for name in (*assets, "video_preprocessor_config.json", "vocab.json", "merges.txt", "generation_config.json"):
        if (model / name).is_file():
            shutil.copyfile(model / name, output / name)
    print(f"Exported merged Holo weights to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "adapter", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    export(args.model, args.adapter, args.output)
