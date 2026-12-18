"""Convert a merged OpenSkydive Qwen2.5-Omni Thinker checkpoint to native SGLang Qwen2.5-VL format.

SGLang 1.0 natively accelerates ``Qwen2_5_VLForConditionalGeneration`` with
FlashInfer, CUDA Graphs, RadixAttention, and XGrammar, while
``Qwen2_5OmniThinkerForConditionalGeneration`` shares the exact same vision
encoder and Qwen2.5 LLM weights (only with unfused visual ``q/k/v`` projections
and different special-token string aliases at the identical token IDs
151652/151653/151655/151656).

This lossless converter:
1. Drops ``audio_tower.*`` (saving ~1.4-2.0 GB VRAM on consumer GPUs).
2. Fuses ``visual.blocks.{i}.attn.{q,k,v}.{weight,bias}`` into
   ``visual.blocks.{i}.attn.qkv.{weight,bias}``.
3. Emits a native ``Qwen2_5_VLForConditionalGeneration`` ``config.json`` and
   ``preprocessor_config.json`` (``Qwen2VLImageProcessor`` with ``max_pixels``).
4. Maps special-token display aliases at the identical token IDs
   (``<|vision_bos|>`` -> ``<|vision_start|>``, ``<|vision_eos|>`` -> ``<|vision_end|>``,
   ``<|IMAGE|>`` -> ``<|image_pad|>``, ``<|VIDEO|>`` -> ``<|video_pad|>``) in
   ``tokenizer.json``, ``tokenizer_config.json``, and ``chat_template.jinja``.

Example:
    python training/convert_omni_to_sglang_vl.py \
        --src training/outputs/qwen25-omni-3b-compact-thinker-fp16 \
        --dst training/outputs/qwen25-omni-3b-compact-sglang-vl-fp16
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import shutil
import time
from typing import Any


TOKEN_ALIAS_MAP = {
    "<|vision_bos|>": "<|vision_start|>",
    "<|vision_eos|>": "<|vision_end|>",
    "<|IMAGE|>": "<|image_pad|>",
    "<|VIDEO|>": "<|video_pad|>",
}


def _remap_token_aliases(obj: Any) -> Any:
    if isinstance(obj, str):
        return TOKEN_ALIAS_MAP.get(obj, obj)
    if isinstance(obj, list):
        return [_remap_token_aliases(x) for x in obj]
    if isinstance(obj, dict):
        return {TOKEN_ALIAS_MAP.get(k, k): _remap_token_aliases(v) for k, v in obj.items()}
    return obj


def _build_qwen25_vl_config(omni_cfg: dict[str, Any]) -> dict[str, Any]:
    text = dict(omni_cfg.get("text_config") or {})
    vis = dict(omni_cfg.get("vision_config") or {})

    rope_params = text.get("rope_parameters") or {}
    mrope_section = rope_params.get("mrope_section") or [16, 24, 24]
    rope_theta = rope_params.get("rope_theta") or text.get("rope_theta") or 1000000.0

    vl_vision = {
        "depth": vis.get("depth", 32),
        "hidden_act": vis.get("hidden_act", "silu"),
        "hidden_size": vis.get("hidden_size", 1280),
        "intermediate_size": vis.get("intermediate_size", 3420),
        "num_heads": vis.get("num_heads", 16),
        "in_chans": vis.get("in_chans", vis.get("in_channels", 3)),
        "out_hidden_size": vis.get("out_hidden_size", text.get("hidden_size", 2048)),
        "patch_size": vis.get("patch_size", 14),
        "spatial_merge_size": vis.get("spatial_merge_size", 2),
        "spatial_patch_size": vis.get("spatial_patch_size", 14),
        "window_size": vis.get("window_size", 112),
        "fullatt_block_indexes": vis.get("fullatt_block_indexes", [7, 15, 23, 31]),
        "tokens_per_second": vis.get("tokens_per_second", 2),
        "temporal_patch_size": vis.get("temporal_patch_size", 2),
    }

    dtype_str = omni_cfg.get("dtype") or text.get("dtype") or "float16"
    return {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "attention_dropout": text.get("attention_dropout", 0.0),
        "bos_token_id": omni_cfg.get("bos_token_id", 151643),
        "eos_token_id": omni_cfg.get("eos_token_id", 151645),
        "vision_start_token_id": omni_cfg.get("vision_start_token_id", 151652),
        "vision_end_token_id": omni_cfg.get("vision_end_token_id", 151653),
        "vision_token_id": omni_cfg.get("vision_token_id", 151654),
        "image_token_id": omni_cfg.get("image_token_index", omni_cfg.get("image_token_id", 151655)),
        "video_token_id": omni_cfg.get("video_token_index", omni_cfg.get("video_token_id", 151656)),
        "hidden_act": text.get("hidden_act", "silu"),
        "hidden_size": text.get("hidden_size", 2048),
        "initializer_range": text.get("initializer_range", 0.02),
        "intermediate_size": text.get("intermediate_size", 11008),
        "max_position_embeddings": text.get("max_position_embeddings", 32768),
        "max_window_layers": text.get("max_window_layers", 70),
        "model_type": "qwen2_5_vl",
        "num_attention_heads": text.get("num_attention_heads", 16),
        "num_hidden_layers": text.get("num_hidden_layers", 36),
        "num_key_value_heads": text.get("num_key_value_heads", 2),
        "rms_norm_eps": text.get("rms_norm_eps", 1e-6),
        "rope_scaling": {
            "type": "mrope",
            "mrope_section": mrope_section,
        },
        "rope_theta": rope_theta,
        "sliding_window": text.get("sliding_window", 32768),
        "tie_word_embeddings": bool(omni_cfg.get("tie_word_embeddings", text.get("tie_word_embeddings", False))),
        "torch_dtype": dtype_str,
        "use_cache": True,
        "use_sliding_window": bool(text.get("use_sliding_window", False)),
        "vision_config": vl_vision,
        "vocab_size": text.get("vocab_size", 151936),
    }


def _build_preprocessor_config(max_pixels: int, min_pixels: int) -> dict[str, Any]:
    return {
        "min_pixels": int(min_pixels),
        "max_pixels": int(max_pixels),
        "size": {
            "shortest_edge": int(min_pixels),
            "longest_edge": int(max_pixels),
        },
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "image_processor_type": "Qwen2VLImageProcessor",
        "processor_class": "Qwen2_5_VLProcessor",
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "rescale_factor": 0.00392156862745098,
        "resample": 3,
    }


def convert(src_dir: Path, dst_dir: Path, *, max_pixels: int = 262144, min_pixels: int = 3136) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    dst_dir.mkdir(parents=True, exist_ok=True)

    omni_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    vl_cfg = _build_qwen25_vl_config(omni_cfg)
    (dst_dir / "config.json").write_text(json.dumps(vl_cfg, indent=2) + "\n", encoding="utf-8")

    # Write both preprocessor_config.json and processor_config.json for transformers 4.x/5.x + SGLang.
    preproc_cfg = _build_preprocessor_config(max_pixels=max_pixels, min_pixels=min_pixels)
    (dst_dir / "preprocessor_config.json").write_text(json.dumps(preproc_cfg, indent=2) + "\n", encoding="utf-8")
    (dst_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "Qwen2_5_VLProcessor",
                "image_processor": preproc_cfg,
                "chat_template": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Convert safetensors weights: drop audio_tower.*, fuse visual.blocks.N.attn.{q,k,v} -> qkv.
    shard_paths = sorted(glob.glob(str(src_dir / "*.safetensors")))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    tensors: dict[str, torch.Tensor] = {}
    qkv_buckets: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    dropped_audio = 0

    for sp in shard_paths:
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("audio_tower."):
                    dropped_audio += 1
                    continue
                if k.startswith("visual.blocks.") and ".attn." in k:
                    parts = k.split(".")
                    # visual.blocks.<idx>.attn.<q|k|v>.<weight|bias>
                    if len(parts) == 6 and parts[4] in {"q", "k", "v"}:
                        prefix = ".".join(parts[:4])  # visual.blocks.<idx>.attn
                        suffix = parts[5]  # weight or bias
                        qkv_buckets.setdefault((prefix, suffix), {})[parts[4]] = f.get_tensor(k)
                        continue
                tensors[k] = f.get_tensor(k)

    fused_qkv = 0
    for (prefix, suffix), qkv in sorted(qkv_buckets.items()):
        if set(qkv.keys()) != {"q", "k", "v"}:
            raise ValueError(f"Incomplete q/k/v bucket for {prefix}.{suffix}: {sorted(qkv.keys())}")
        tensors[f"{prefix}.qkv.{suffix}"] = torch.cat([qkv["q"], qkv["k"], qkv["v"]], dim=0).contiguous()
        fused_qkv += 1

    out_weights = dst_dir / "model.safetensors"
    save_file(tensors, str(out_weights), metadata={"format": "pt"})

    # Remap special token display aliases at identical token IDs in tokenizer files & chat template.
    if (src_dir / "tokenizer.json").exists():
        tok_json = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
        for entry in tok_json.get("added_tokens", []):
            if isinstance(entry, dict) and entry.get("content") in TOKEN_ALIAS_MAP:
                entry["content"] = TOKEN_ALIAS_MAP[entry["content"]]
        model_vocab = tok_json.get("model", {}).get("vocab")
        if isinstance(model_vocab, dict):
            for old_tok, new_tok in TOKEN_ALIAS_MAP.items():
                if old_tok in model_vocab and new_tok not in model_vocab:
                    model_vocab[new_tok] = model_vocab.pop(old_tok)
        (dst_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    if (src_dir / "tokenizer_config.json").exists():
        tcfg = _remap_token_aliases(json.loads((src_dir / "tokenizer_config.json").read_text(encoding="utf-8")))
        tcfg["processor_class"] = "Qwen2_5_VLProcessor"
        tcfg["image_token"] = "<|image_pad|>"
        tcfg["video_token"] = "<|video_pad|>"
        tcfg["vision_start_token"] = "<|vision_start|>"
        tcfg["vision_end_token"] = "<|vision_end|>"
        (dst_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if (src_dir / "chat_template.jinja").exists():
        tmpl = (src_dir / "chat_template.jinja").read_text(encoding="utf-8")
        for old_tok, new_tok in TOKEN_ALIAS_MAP.items():
            tmpl = tmpl.replace(old_tok, new_tok)
        (dst_dir / "chat_template.jinja").write_text(tmpl, encoding="utf-8")

    for extra in ("generation_config.json", "vocab.json", "merges.txt"):
        if (src_dir / extra).exists():
            shutil.copy2(src_dir / extra, dst_dir / extra)

    size_gb = out_weights.stat().st_size / (1024**3)
    meta = {
        "source": str(src_dir),
        "output": str(dst_dir),
        "architecture": "Qwen2_5_VLForConditionalGeneration",
        "tensors_saved": len(tensors),
        "fused_visual_qkv": fused_qkv,
        "dropped_audio_tensors": dropped_audio,
        "weights_size_gb": round(size_gb, 2),
        "max_pixels": max_pixels,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (dst_dir / "convert_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="Merged Qwen2.5-Omni Thinker directory")
    parser.add_argument("--dst", required=True, help="Output SGLang-native Qwen2.5-VL directory")
    parser.add_argument("--max-pixels", type=int, default=262144, help="Max vision encoder pixels (default 262144)")
    parser.add_argument("--min-pixels", type=int, default=3136, help="Min vision encoder pixels (default 3136)")
    args = parser.parse_args(argv)
    meta = convert(Path(args.src), Path(args.dst), max_pixels=args.max_pixels, min_pixels=args.min_pixels)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
