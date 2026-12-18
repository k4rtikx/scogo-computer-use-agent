"""Select Qwen Thinker LoRA projections before PEFT creates the adapters."""

from __future__ import annotations

import argparse
import re
from typing import Any

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_TOWERS = {"vision": r"visual\w*|vision\w*", "audio": "audio_tower"}
_ENABLED = {"none": (), "vision": ("vision",), "vision-attn": ("vision",), "both": ("vision", "audio")}
# Qwen2.5-Omni uses q/k/v or fused qkv and proj in the visual blocks.
# Matching bare suffixes such as "proj" also catches the patch embedding.
_VISION_ATTN = (
    rf"(?:.*\.)?(?:{_TOWERS['vision']})\.(?:.*\.)?(?:attn|self_attn|attention)\."
    r"(?:q|k|v|qkv|proj|q_proj|k_proj|v_proj|o_proj|out_proj)"
)


def add_tower_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tower-lora", choices=tuple(_ENABLED), default="none",
                       help="Add matching tower projections. vision-attn also includes Qwen visual attention "
                            "(default: language only)")
    group.add_argument("--keep-frozen-towers", action="store_const", dest="tower_lora", const="none",
                       help="Explicitly keep both towers frozen (same as --tower-lora none)")


def lora_targets(mode: str = "none") -> dict[str, Any]:
    # Freezing individual parameters after injection is insufficient. PEFT can
    # re-enable them when GRPO exits the reference policy's disable_adapter().
    excluded = [pattern for name, pattern in _TOWERS.items() if name not in _ENABLED[mode]]
    options: dict[str, Any] = {"target_modules": list(_PROJECTIONS)}
    if mode == "vision-attn":
        # PEFT full-matches a string target against each module's full name.
        standard = rf"(?:.*\.)?(?:{'|'.join(_PROJECTIONS)})"
        options["target_modules"] = rf"(?:{standard}|{_VISION_ATTN})"
    if excluded:
        options["exclude_modules"] = rf"(?:.*\.)?(?:{'|'.join(excluded)})\..*"
    return options


def vision_attention_params(model: Any) -> int:
    """Subset of the vision count, including only trainable attention adapters."""
    return sum(p.numel() for path, p in model.named_parameters()
               if p.requires_grad and re.match(rf"{_VISION_ATTN}\.lora_", path))


def trainable_by_branch(model: Any, mode: str = "none") -> dict[str, int]:
    """Check the requested adapter scope before building the optimizer."""
    counts = {"language": 0, "vision": 0, "audio": 0}
    for path, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        branch = next((name for name, pattern in _TOWERS.items()
                       if re.search(rf"(?:^|\.)(?:{pattern})\.", path)), "language")
        counts[branch] += parameter.numel()
    for name in _TOWERS:
        if bool(counts[name]) != (name in _ENABLED[mode]):
            raise ValueError(f"Unexpected {name} trainable parameter count for tower LoRA {mode}: {counts[name]}")
    if mode == "vision-attn" and not vision_attention_params(model):
        raise ValueError("No visual attention LoRA projections matched this model")
    return counts
