"""Shared prompt/data helpers for omni-model distillation and evaluation."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.compact import SYSTEM_PROMPT_COMPACT, SYSTEM_PROMPT_COMPACT_MIN, encode_plan_compact  # noqa: E402

SYSTEM_PROMPT = """You are OpenSkydive, a real-time computer-use agent controlling a desktop.
You see the current desktop screenshot (and sometimes the previous screenshot for temporal context). You may also receive the user's instruction as a spoken audio clip instead of text.
Reply with exactly ONE JSON object and nothing else:
{"thought": "<short reasoning>", "message": "<optional user update>", "action": {...}}
Optional batched form when the next two steps are deterministic:
{"thought": "<short reasoning>", "message": "", "actions": [{...}, {...}]}

Action objects (pixel coordinates, origin top-left):
- {"type":"click","x":int,"y":int,"label":"<what you click>"}
- {"type":"double_click","x":int,"y":int,"label":"..."}
- {"type":"right_click","x":int,"y":int,"label":"..."}
- {"type":"move","x":int,"y":int}
- {"type":"drag","x":int,"y":int,"to_x":int,"to_y":int}
- {"type":"scroll","x":int,"y":int,"amount":int}
- {"type":"type","text":"..."}
- {"type":"key","keys":"ctrl+s"}
- {"type":"wait","duration_ms":int}
- {"type":"annotate","shape":"circle|arrow|rect|highlight|text","x":int,"y":int,"to_x":int,"to_y":int,"text":"..."}
- {"type":"ask","text":"..."}
- {"type":"done","text":"..."}

Rules:
- Reply with ONE JSON object per step (or the optional batched form when asked).
- Always include a descriptive label on clicks.
- Use screen pixel coordinates matching the screenshot's resolution (stated in the user message).
- Reply with JSON only — no markdown fences, no extra text."""


def screen_size_of(record: dict[str, Any]) -> tuple[int, int]:
    size = record.get("screen_size") or [1280, 800]
    try:
        return int(size[0]), int(size[1])
    except Exception:  # noqa: BLE001
        return 1280, 800


def user_text(
    record: dict[str, Any],
    *,
    task: str | None = None,
    history: list[str] | None = None,
    compact: bool = False,
) -> str:
    task_text = record["task"] if task is None else task
    hist = record.get("history", []) if history is None else history
    sw, sh = screen_size_of(record)
    lines: list[str] = []
    if record.get("prev_image"):
        lines.append("You see two screenshots in order: the previous observation, then the current observation.")
    if record.get("audio"):
        lines.append("Listen to the spoken instruction in the audio clip and act on the screenshot.")
    else:
        lines.append(f"Task: {task_text}")
    lines.append(f"Screen size: {sw}x{sh} pixels.")
    if hist:
        lines.append("Previous steps:")
        lines.extend(f"- {h}" for h in hist[-10:])
    if record.get("target_kind") == "chunk":
        if compact:
            lines.append("The next two actions are deterministic. Reply with two compact command lines in order.")
        else:
            lines.append("The next two actions are deterministic. Reply with the batched form {\"thought\":...,\"actions\":[action1,action2]}.")
    else:
        if compact:
            lines.append("What is the next action? Reply with one compact command line only.")
        else:
            lines.append("What is the next action? Reply with the JSON object only.")
    return "\n".join(lines)


_CLICK_TARGET_TYPES = {"click", "double_click", "right_click"}


def strip_click_labels(target: dict[str, Any]) -> dict[str, Any]:
    """Return a target copy with click labels removed (coordinate-focused grounding)."""
    out = copy.deepcopy(target) if isinstance(target, dict) else target
    if not isinstance(out, dict):
        return out
    if isinstance(out.get("action"), dict):
        action = out["action"]
        if str(action.get("type") or "").lower() in _CLICK_TARGET_TYPES:
            action.pop("label", None)
    if isinstance(out.get("actions"), list):
        for action in out["actions"]:
            if isinstance(action, dict) and str(action.get("type") or "").lower() in _CLICK_TARGET_TYPES:
                action.pop("label", None)
    return out


def canonical_grounding_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return pixel xyxy for model supervision and hit testing.

    Historical ScreenSpot-v2 imports stored xywh with no format tag. Identify
    them by source, never by comparing coordinates (both can look valid).
    """
    box = record.get("bbox")
    if box is None:
        return record
    fmt = record.get("bbox_format") or ("xywh" if record.get("source") == "screenspot_v2" else "xyxy")
    if fmt == "xyxy":
        return record
    if fmt != "xywh" or not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"invalid bounding box format for {record.get('id')!r}: {fmt!r}")
    x, y, w, h = map(float, box)
    if w <= 0 or h <= 0 or not all(math.isfinite(v) for v in (x, y, x + w, y + h)):
        raise ValueError("xywh boxes must be finite with positive area")
    return {**record, "bbox": [x, y, x + w, y + h], "bbox_format": "xyxy"}


def without_grounding_label(record: dict[str, Any]) -> dict[str, Any]:
    """Drop the answer label only for boxed, single-click training targets."""
    bbox = record.get("bbox")
    if record.get("target_kind", "single") != "single" or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return record
    target = record["target"]
    action = target.get("action") or {}
    if str(action.get("type") or "").lower() not in _CLICK_TARGET_TYPES or not action.get("label"):
        return record
    return {**record, "target": strip_click_labels(target)}


def build_messages(
    record: dict[str, Any],
    dataset_dir: str | Path,
    *,
    include_target: bool = True,
    task: str | None = None,
    history: list[str] | None = None,
    include_audio: bool | None = None,
    compact: bool = False,
    compact_thought: bool = False,
    compact_minimal: bool = False,
    drop_click_labels: bool = False,
) -> list[dict[str, Any]]:
    data_dir = Path(dataset_dir)
    content: list[dict[str, Any]] = []
    if record.get("prev_image"):
        content.append({"type": "image", "image": str((data_dir / record["prev_image"]).resolve())})
    image_path = str((data_dir / record["image"]).resolve())
    content.append({"type": "image", "image": image_path})
    use_audio = bool(record.get("audio")) if include_audio is None else bool(include_audio)
    if use_audio:
        audio_path = str((data_dir / record["audio"]).resolve())
        content.append({"type": "audio", "audio": audio_path})
    content.append({"type": "text", "text": user_text(record, task=task, history=history, compact=compact)})
    system_text = (SYSTEM_PROMPT_COMPACT_MIN if compact_minimal else SYSTEM_PROMPT_COMPACT) if compact else SYSTEM_PROMPT
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": content},
    ]
    if include_target:
        target = strip_click_labels(record["target"]) if drop_click_labels else record["target"]
        if compact:
            target_text = encode_plan_compact(target, include_thought=compact_thought)
        else:
            target_text = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
    return messages


def apply_hybrid_swa_config(config: Any, window: int, global_every: int = 6) -> dict[str, Any]:
    """Configure hybrid sliding-window attention on a Qwen2.5-Omni thinker config.

    Mirrors the MiMo-style periodic pattern: layer 0 and every (global_every+1)-th
    layer use full attention; the remaining layers use sliding-window attention
    with the given window size. ``global_every=6`` gives 6 SWA layers per global
    layer (5:1); ``global_every=8`` approximates MiMo-V2-Flash's 8 SWA : 1 global.
    """
    if not window or int(window) <= 0:
        return {}
    text_cfg = getattr(config, "text_config", config)
    layers = getattr(text_cfg, "layer_types", None)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or (len(layers) if layers else 0))
    if n_layers <= 0:
        return {}
    step = max(1, int(global_every) + 1)
    layer_types = ["full_attention" if i % step == 0 else "sliding_attention" for i in range(n_layers)]
    text_cfg.layer_types = layer_types
    text_cfg.sliding_window = int(window)
    text_cfg.use_sliding_window = True
    return {
        "window": int(window),
        "swa_global_every": int(global_every),
        "layers": n_layers,
        "sliding_layers": layer_types.count("sliding_attention"),
        "global_layers": layer_types.count("full_attention"),
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
