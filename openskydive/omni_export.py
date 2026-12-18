"""Shared metadata for the supervised Omni export and the local gateway."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

V4_PRESET = "v4-1080"
COMPACT_V2_ADAPTER = "rui232/openskydive-omni-3b-compact-v2-lora"
COMPACT_V2_REVISION = "678f78b32bec31a137b7d94a1d60f062022e109a"
V4_OMNI_ADAPTER = "rui232/openskydive-omni-3b-v4-1080-lora"
V4_REVISION = "8856ee56ab3f64870beb45eb20217ce9250c029c"
V4_MAX_PIXELS = 2_359_296


def export_metadata(model: str) -> dict[str, Any]:
    """Check the declared lineage before choosing the decoder or loading another adapter."""
    path = Path(model) / "export_meta.json"
    if not path.is_file():
        return {}
    try:
        info = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read Omni export metadata") from exc
    if not isinstance(info, dict):
        raise ValueError("Invalid Omni export metadata")
    if info.get("preset") == V4_PRESET:
        lineage = {
            "init_adapter": COMPACT_V2_ADAPTER,
            "init_adapter_revision": COMPACT_V2_REVISION,
            "adapter": V4_OMNI_ADAPTER,
            "adapter_revision": V4_REVISION,
        }
        # Accept the preset marker alone for compatibility. Check every supplied identifier.
        if any(key in info and info[key] != expected for key, expected in lineage.items()):
            raise ValueError("Unexpected adapter lineage in v4-1080 export")
    elif info.get("preset"):
        raise ValueError("Unsupported Omni export preset. Check the local model and gateway version.")
    return info
