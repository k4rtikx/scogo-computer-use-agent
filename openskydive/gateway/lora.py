"""Load checked PEFT weights for an explicitly selected local policy."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


def validate_weights(expected: dict, actual: dict) -> None:
    missing = expected.keys() - actual.keys()
    unexpected = actual.keys() - expected.keys()
    incompatible = sum(actual[k].shape != expected[k].shape for k in actual.keys() & expected.keys())
    if not expected or missing or unexpected or incompatible:
        raise ValueError(
            f"Incompatible adapter tensors (expected={len(expected)}, missing={len(missing)}, "
            f"unexpected={len(unexpected)}, shape_mismatch={incompatible}). Check the base and adapter."
        )


def load_checked_lora(
    model: Any, adapter_id: str, weights_path: Path, *,
    expected_base: str = "",
    align: Callable[[dict, set[str]], tuple[dict, int]] | None = None,
) -> Any:
    """Reject incomplete weights before merging or exposing the model to a client."""
    from peft import PeftConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    config = PeftConfig.from_pretrained(adapter_id, local_files_only=Path(adapter_id).is_dir())
    if config.peft_type != "LORA":
        raise ValueError("This gateway requires a LoRA adapter")
    if expected_base and config.base_model_name_or_path != expected_base:
        raise ValueError(f"Expected a LoRA adapter for {expected_base}")
    config.inference_mode = True
    wrapped = get_peft_model(model, config)
    expected = get_peft_model_state_dict(wrapped)
    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        weights = load_file(str(weights_path), device="cpu")
    else:
        import torch

        weights = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    aligned, count = align(weights, set(expected)) if align else (weights, 0)
    validate_weights(expected, aligned)
    result = set_peft_model_state_dict(wrapped, aligned)
    if any("lora_" in k for k in result.missing_keys) or result.unexpected_keys:
        raise ValueError("PEFT did not install the complete adapter")
    logger.info("Loaded %d LoRA tensors (%d remapped)", len(aligned), count)
    return wrapped


def local_lora(directory: str) -> Path:
    path = Path(directory).expanduser()
    weights = path / "adapter_model.safetensors"
    if not weights.is_file() or not (path / "adapter_config.json").is_file():
        raise ValueError("Expected a local directory containing adapter_config.json and adapter_model.safetensors")
    return weights
