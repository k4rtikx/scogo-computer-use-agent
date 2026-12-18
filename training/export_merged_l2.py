"""Merge an OpenSkydive L2 LoRA adapter into a thinker-only fp16 model for fast serving.

The trainer saves PEFT adapters on top of Qwen2.5-Omni. For low-latency serving
(vLLM / FastAPI) we merge the adapter into base weights once, cast to fp16 and
save a thinker-only checkpoint (architecture ``Qwen2_5OmniThinkerForConditionalGeneration``)
plus processor/tokenizer files. The result loads directly with vLLM
(``vllm serve <out> --served-model-name local-omni ...``) and removes PEFT's
per-token Python overhead (~2x decode speedup in our measurements).

    python training/export_merged_l2.py \
        --model training/cache/Qwen2.5-Omni-3B \
        --adapter training/outputs/qwen25-omni-3b-compact \
        --output training/outputs/qwen25-omni-3b-compact-thinker-fp16 \
        --dtype fp16

The public v4 1080p policy stacks a pinned compact-v2 LoRA and a pinned
v4 LoRA on the original Qwen Thinker. Supply --model for a local base.

    python training/export_merged_l2.py --preset v4-1080 --output ./v4-thinker
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_metadata import export_pixels  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from openskydive.omni_export import (  # noqa: E402
    COMPACT_V2_ADAPTER, COMPACT_V2_REVISION, V4_MAX_PIXELS, V4_OMNI_ADAPTER, V4_PRESET, V4_REVISION,
)


def _adapter_snapshot(repo_id: str, revision: str) -> str:
    from huggingface_hub import snapshot_download

    files = ["adapter_config.json", "adapter_model.safetensors"]
    directory = Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=files))
    # The Hub can return a partial cached snapshot when offline.
    for name in files:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Incomplete adapter {repo_id}@{revision} missing {name}")
    return str(directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Base model directory or Hub ID (v4-1080 defaults to Qwen/Qwen2.5-Omni-3B)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter")
    source.add_argument("--preset", choices=[V4_PRESET], help="Merge the public compact-v2 and v4 policy in order")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--init-adapter", help="Merge the same SFT adapter used to initialize GRPO first")
    init.add_argument("--model-includes-init-adapter", action="store_true", help="The base already includes SFT")
    parser.add_argument("--image-max-pixels", type=int, help="Override the local adapter's image budget (0 = base default)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    args = parser.parse_args(argv)
    if args.preset:
        if args.init_adapter is not None or args.model_includes_init_adapter or args.image_max_pixels is not None:
            parser.error("--preset fixes --init-adapter, --model-includes-init-adapter and --image-max-pixels")
        args.model = args.model or "Qwen/Qwen2.5-Omni-3B"
        if (Path(args.model) / "export_meta.json").is_file():
            parser.error("--preset requires the original, unmerged Omni base")
        output = Path(args.output)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error("--preset requires a new or empty output directory")
        args.init_adapter, args.adapter = COMPACT_V2_ADAPTER, V4_OMNI_ADAPTER
        pixels = V4_MAX_PIXELS
    else:
        args.model = args.model or "training/cache/Qwen2.5-Omni-3B"
        try:
            pixels = export_pixels(
                args.adapter, args.image_max_pixels, has_init_adapter=bool(args.init_adapter),
                model_includes_init_adapter=args.model_includes_init_adapter,
            )
        except ValueError as exc:
            parser.error(str(exc))

    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    from openskydive.omni_images import configure_image_pixels
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    try:
        from openskydive.gateway.local_omni import _load_peft_adapter as load_peft_adapter
    except Exception:  # noqa: BLE001 - gateway extras (aiohttp) may be absent in training venv
        if args.preset:
            raise
        from peft import PeftModel

        load_peft_adapter = PeftModel.from_pretrained

    init_adapter, adapter = args.init_adapter, args.adapter
    if args.preset:
        init_adapter = _adapter_snapshot(args.init_adapter, COMPACT_V2_REVISION)
        adapter = _adapter_snapshot(args.adapter, V4_REVISION)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = Qwen2_5OmniProcessor.from_pretrained(args.model)
    configure_image_pixels(proc, pixels)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    stages = [init_adapter, adapter] if init_adapter else [adapter]
    for path in stages:
        if args.preset:
            model = load_peft_adapter(model, path, strict=True).merge_and_unload(safe_merge=True)
        else:
            model = load_peft_adapter(model, path).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    proc.save_pretrained(out)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    meta = {
        "base_model": args.model,
        "adapter": args.adapter,
        "init_adapter": args.init_adapter,
        "model_includes_init_adapter": args.model_includes_init_adapter,
        "image_max_pixels": pixels,
        "dtype": args.dtype,
        "architectures": cfg.get("architectures"),
        "files": sorted(p.name for p in out.iterdir()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.preset:
        meta.update(preset=args.preset, init_adapter_revision=COMPACT_V2_REVISION, adapter_revision=V4_REVISION)
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
