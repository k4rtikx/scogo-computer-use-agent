"""Convert public computer-use / GUI trajectory data into OpenSkydive JSONL.

Two input modes are supported:

1. Local JSONL with flexible field mapping::

    python training/import_public_dataset.py data.jsonl --out training/data/imported
        --task-field task --image-field image --action-field action
        --history-field history --split-field split --base-dir data_root
        --resize 1280 --limit 1000

2. A Hugging Face dataset (requires the optional ``datasets`` package)::

    python training/import_public_dataset.py --hf-dataset <name>
        --hf-config <config> --hf-split train,validation
        --out training/data/imported

The converter maps common action shapes (``{"action":"click",...}``,
``{"type":"CLICK","coords":[x,y]}``, text/key/drag/scroll/finish actions, ...)
through ``openskydive.actions.normalize_action``, copies and dedupes images as
max-1280px-wide JPEGs by default, writes ``train.jsonl`` / ``eval.jsonl`` and
``meta.json``, and validates the result with ``training/check_dataset.py``.

Use ``--self-test`` for an offline end-to-end smoke test in a temp directory.
Only import data whose license permits the intended use.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import re
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from openskydive.actions import Action, ActionError, TYPE_ALIASES, normalize_action  # noqa: E402
from check_dataset import check_dataset  # noqa: E402

DEFAULT_TASK_FIELDS = "task,instruction,query,prompt"
DEFAULT_IMAGE_FIELDS = "image,image_path,screenshot,screenshot_path,img,image_file"
DEFAULT_ACTION_FIELDS = "action,target,actions,action_type"
DEFAULT_HISTORY_FIELDS = "history,previous_steps,trajectory,action_history"
DEFAULT_SPLIT_FIELDS = "split,subset,partition"
DEFAULT_ID_FIELDS = "id,uid,sample_id,record_id,instance_id"
DEFAULT_TASK_ID_FIELDS = "task_id,trajectory_id,episode_id,conversation_id"
DEFAULT_CATEGORY_FIELDS = "category,task_type,domain,app,application"
DEFAULT_LANG_FIELDS = "lang,language"
DEFAULT_STEP_FIELDS = "step,step_index,turn,turn_index"

_EXTRA_TYPE_ALIASES = {
    "press_key": "key",
    "key_press": "key",
    "type_text": "type",
    "input_text": "type",
    "mouse_click": "click",
    "hot_key": "hotkey",
    "finish_task": "done",
    "task_complete": "done",
}
_ACTION_ALIASES = {**TYPE_ALIASES, **_EXTRA_TYPE_ALIASES}
_CLICK_TYPES = {"click", "double_click", "right_click"}
_COORD_PAIRS = (("x", "y"), ("to_x", "to_y"), ("end_x", "end_y"), ("x2", "y2"), ("target_x", "target_y"))
_POINT_KEYS = ("coords", "coordinates", "position", "point", "pos", "location", "touch_point", "xy", "coordinate")

_MISSING = object()


class RowSkipped(ValueError):
    """A single input row could not be converted (reported, not fatal)."""


class MissingDependencyError(RuntimeError):
    """An optional dependency is needed for the selected input mode."""


@dataclass
class StoredImage:
    ref: str
    size: tuple[int, int]
    orig_size: tuple[int, int]
    scale_x: float
    scale_y: float


# --------------------------------------------------------------------------- helpers
def _lower_keys(value: dict[str, Any]) -> dict[str, Any]:
    return {str(k).strip().lower(): v for k, v in value.items()}


def _get_path(row: Any, path: str) -> Any:
    current = row
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


def _as_candidates(value: str | Sequence[str] | None, default: str) -> list[str]:
    if value is None:
        value = default
    if isinstance(value, str):
        candidates = [part.strip() for part in value.split(",") if part.strip()]
    else:
        candidates = [str(part).strip() for part in value if str(part).strip()]
    return candidates or [default]


def _pick_field(row: dict[str, Any], candidates: Sequence[str]) -> tuple[Any, str | None]:
    for candidate in candidates:
        value = _get_path(row, candidate)
        if value is _MISSING or value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value, candidate
    return _MISSING, None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            return str(value)
    return str(value).strip()


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip()) or value == []


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _looks_unit(value: Any) -> bool:
    number = _num(value)
    if number is None or not (0.0 <= number <= 1.0):
        return False
    if isinstance(value, float):
        return True
    return isinstance(value, str) and "." in value


def _extract_point(value: Any) -> tuple[Any, Any] | None:
    if isinstance(value, dict):
        lowered = _lower_keys(value)
        if "x" in lowered and "y" in lowered:
            return lowered["x"], lowered["y"]
        for key in _POINT_KEYS:
            if key in lowered:
                point = _extract_point(lowered[key])
                if point is not None:
                    return point
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        if _num(value[0]) is not None and _num(value[1]) is not None:
            return value[0], value[1]
    return None


def _looks_like_type_name(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]*", value))


def _parse_action_payload(payload: Any, row: dict[str, Any] | None = None) -> Any:
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            raise ActionError("empty action payload")
        if text[0] in "[{":
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise ActionError(f"action string is not valid JSON: {exc}") from exc
        # Bare action name (e.g. "click") with x/y on the surrounding row.
        if row is not None and _looks_like_type_name(text):
            merged = {k: v for k, v in row.items() if not str(k).startswith("_")}
            merged["type"] = text
            return merged
        raise ActionError(f"unrecognized action string {text!r}")
    return payload


def _apply_coord_range(data: dict[str, Any], width: int | None, height: int | None, coord_range: str) -> None:
    if not width or not height:
        return
    for xk, yk in _COORD_PAIRS:
        if xk not in data or yk not in data:
            continue
        xv, yv = data.get(xk), data.get(yk)
        nx, ny = _num(xv), _num(yv)
        if nx is None or ny is None:
            continue
        if coord_range in {"0-1", "unit"}:
            data[xk] = nx * width
            data[yk] = ny * height
        elif coord_range in {"0-1000", "1000"}:
            data[xk] = nx * width / 1000.0
            data[yk] = ny * height / 1000.0
        elif 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0 and (_looks_unit(xv) or _looks_unit(yv)):
            # Auto-detect normalized floats/decimals in pixel mode.
            data[xk] = nx * width
            data[yk] = ny * height


def normalize_public_action(
    raw: Any,
    width: int | None = None,
    height: int | None = None,
    coord_range: str = "pixel",
) -> dict[str, Any]:
    """Convert a public-dataset action into a canonical OpenSkydive action dict."""
    raw = _parse_action_payload(raw)
    if isinstance(raw, list):
        raise ActionError("expected one action object, got a list")
    if not isinstance(raw, dict):
        raise ActionError("action must be a JSON object")
    data = _lower_keys(raw)

    # Unwrap {"action": {"type": ...}} style nesting.
    if isinstance(data.get("action"), dict) and not isinstance(data.get("type"), str) and not isinstance(data.get("action_type"), str):
        nested = _lower_keys(data["action"])
        for key, value in data.items():
            if key != "action" and key not in nested:
                nested[key] = value
        data = nested

    type_key = None
    type_val = None
    for key in ("type", "action_type", "action", "action_name"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            type_key, type_val = key, value
            break
    if type_key is None or type_val is None:
        raise ActionError("action missing 'type' or 'action' field")

    canonical = type_val.strip().lower().replace(" ", "_")
    canonical = _ACTION_ALIASES.get(canonical, canonical)
    data["type"] = canonical
    if type_key != "type":
        data.pop(type_key, None)

    # Mouse button / double click hints common in GUI datasets.
    button = data.get("mouse_button", data.get("button"))
    if canonical == "click" and isinstance(button, str) and button.strip().lower() in {"right", "secondary", "right_click"}:
        canonical = "right_click"
        data["type"] = canonical
    count = data.get("click_count", data.get("count"))
    if canonical == "click" and (data.get("double") is True or (_num(count) is not None and _num(count) == 2)):
        canonical = "double_click"
        data["type"] = canonical

    # Coordinates: drag start/end, coordinate aliases, normalised ranges.
    if canonical == "drag":
        for key in ("coords", "coordinates"):
            value = data.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 4 and all(_num(value[i]) is not None for i in range(4)):
                if _is_empty(data.get("x")):
                    data["x"] = value[0]
                if _is_empty(data.get("y")):
                    data["y"] = value[1]
                if _is_empty(data.get("to_x")):
                    data["to_x"] = value[2]
                if _is_empty(data.get("to_y")):
                    data["to_y"] = value[3]
                break
        start_val = data.get("start", data.get("from"))
        end_val = data.get("end", data.get("to"))
        if isinstance(start_val, (list, tuple, dict)):
            point = _extract_point(start_val)
            if point is not None:
                if _is_empty(data.get("x")):
                    data["x"] = point[0]
                if _is_empty(data.get("y")):
                    data["y"] = point[1]
        if isinstance(end_val, (list, tuple, dict)):
            point = _extract_point(end_val)
            if point is not None:
                if _is_empty(data.get("to_x")):
                    data["to_x"] = point[0]
                if _is_empty(data.get("to_y")):
                    data["to_y"] = point[1]
        for start_x, start_y in (("start_x", "start_y"), ("x1", "y1")):
            if start_x in data and start_y in data:
                if _is_empty(data.get("x")):
                    data["x"] = data[start_x]
                if _is_empty(data.get("y")):
                    data["y"] = data[start_y]

    if _is_empty(data.get("x")) or _is_empty(data.get("y")):
        for key in _POINT_KEYS:
            if key not in data:
                continue
            point = _extract_point(data[key])
            if point is None:
                continue
            if _is_empty(data.get("x")):
                data["x"] = point[0]
            if _is_empty(data.get("y")):
                data["y"] = point[1]
            break

    # Text/key/done/scroll field aliases.
    if canonical == "type":
        if _is_empty(data.get("text")) and _is_empty(data.get("content")):
            for key in ("value", "input", "string", "typed_text", "text_input", "query"):
                if not _is_empty(data.get(key)):
                    data["text"] = data[key]
                    break
    if canonical == "key":
        if _is_empty(data.get("keys")) and _is_empty(data.get("key")) and _is_empty(data.get("combo")):
            for key in ("key_combination", "keyname", "key_name", "shortcut"):
                if not _is_empty(data.get(key)):
                    data["keys"] = data[key]
                    break
    if canonical in {"done", "ask"}:
        if all(_is_empty(data.get(key)) for key in ("text", "message", "summary", "question")):
            for key in ("result", "answer", "description", "reason"):
                if not _is_empty(data.get(key)):
                    data["text"] = data[key]
                    break
    if canonical == "scroll":
        direction = data.get("direction")
        amount = data.get("amount")
        if isinstance(amount, str) and amount.strip().lower() in {"up", "down", "left", "right"}:
            direction = amount
            data.pop("amount", None)
        if isinstance(direction, str) and direction.strip().lower() in {"up", "down", "left", "right"}:
            if all(_is_empty(data.get(key)) for key in ("amount", "clicks", "delta")):
                magnitude = _num(data.get("magnitude", data.get("step", 3)))
                magnitude = 3 if magnitude is None else max(1, abs(int(round(magnitude))))
                data["amount"] = -magnitude if direction.strip().lower() in {"up", "left"} else magnitude

    # Normalize coordinates to pixels if requested / auto-detected.
    _apply_coord_range(data, width, height, coord_range)

    # Clicks need a descriptive label for OpenSkydive's safety layer and
    # check_dataset's schema validation.
    if canonical in _CLICK_TYPES and all(
        _is_empty(data.get(key)) for key in ("label", "target", "element", "description")
    ):
        for key in ("name", "text", "title", "identifier", "aria_label", "content", "element_name"):
            value = data.get(key)
            if not _is_empty(value) and isinstance(value, (str, int, float)):
                data["label"] = str(value).strip()
                break
        if _is_empty(data.get("label")):
            data["label"] = "ui element"

    try:
        action: Action = normalize_action(data, width=width, height=height)
    except ActionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ActionError(str(exc)) from exc
    return action.to_dict()


def normalize_public_target(
    payload: Any,
    row: dict[str, Any],
    width: int | None = None,
    height: int | None = None,
    coord_range: str = "pixel",
) -> tuple[str, dict[str, Any]]:
    """Return ``(target_kind, target)`` with OpenSkydive ``thought``/``message``."""
    payload = _parse_action_payload(payload, row)

    def pick_text(keys: Sequence[str]) -> str:
        sources: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            sources.append(_lower_keys(payload))
        if isinstance(row, dict):
            sources.append(_lower_keys(row))
        for source in sources:
            for key in keys:
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return str(value)
        return ""

    thought = pick_text(("thought", "reasoning", "explanation"))
    message = pick_text(("message", "say", "assistant_message"))

    chunk = False
    actions_raw: Any = None
    single_raw: Any = payload
    if isinstance(payload, list):
        chunk = True
        actions_raw = payload
    elif isinstance(payload, dict):
        lowered = _lower_keys(payload)
        if isinstance(lowered.get("actions"), list):
            chunk = True
            actions_raw = lowered["actions"]
        elif isinstance(lowered.get("action"), (dict, list)) and not any(
            isinstance(lowered.get(key), str) and lowered.get(key, "").strip() for key in ("type", "action_type", "action_name")
        ):
            inner = lowered["action"]
            if isinstance(inner, list):
                chunk = True
                actions_raw = inner
            else:
                single_raw = inner
        else:
            single_raw = payload
    else:
        raise ActionError("action payload must be an object or a list of objects")

    if chunk:
        if not isinstance(actions_raw, list) or not actions_raw:
            raise ActionError("actions list is empty")
        actions = [normalize_public_action(item, width, height, coord_range) for item in actions_raw]
        return "chunk", {"thought": thought, "message": message, "actions": actions}

    action = normalize_public_action(single_raw, width, height, coord_range)
    return "single", {"thought": thought, "message": message, "action": action}


def normalize_history(value: Any) -> list[str]:
    if value is _MISSING or value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, dict):
        lowered = _lower_keys(value)
        for key in ("history", "steps", "actions", "messages"):
            if isinstance(lowered.get(key), list):
                return normalize_history(lowered[key])
        for key in ("text", "description", "summary"):
            text = lowered.get(key)
            if isinstance(text, str) and text.strip():
                return [text.strip()]
        return [json.dumps(value, ensure_ascii=False)] if value else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, str):
                text = item.strip()
                if text:
                    out.append(text)
            elif isinstance(item, dict):
                lowered = _lower_keys(item)
                text = ""
                for key in ("text", "description", "action", "name", "summary", "message"):
                    candidate = lowered.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        text = candidate.strip()
                        break
                if not text:
                    text = json.dumps(item, ensure_ascii=False)
                out.append(text)
            else:
                text = str(item).strip()
                if text:
                    out.append(text)
        return out
    text = str(value).strip()
    return [text] if text else []


def normalize_split(value: Any, default: str = "train") -> str:
    text = _text(value).lower()
    if not text:
        return default
    if text in {"train", "training"}:
        return "train"
    if text in {"eval", "evaluation", "valid", "validation", "val", "dev", "test", "testing"}:
        return "eval"
    return default if default in {"train", "eval"} else "train"


def _parse_step(value: Any) -> int:
    if _is_empty(value):
        return 1
    number = _num(value)
    if number is None:
        return 1
    return max(1, int(round(number)))


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._").lower()
    return slug or "imported"


# --------------------------------------------------------------------------- images
def _select_image_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        for item in reversed(value):
            if item is not None and item != "":
                return _select_image_value(item)
        raise RowSkipped("empty image list")
    return value


def _resolve_image_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def process_image(
    source: Path | bytes | Image.Image,
    out_dir: Path,
    max_width: int,
    copy_images: bool,
) -> StoredImage:
    """Copy/resize/dedupe an image, or return the original path when not copying."""
    if isinstance(source, Path):
        if not source.exists():
            raise RowSkipped(f"missing image {source}")
        if not copy_images:
            try:
                with Image.open(source) as im:
                    orig_size = im.size
                    im.verify()
            except Exception as exc:  # noqa: BLE001
                raise RowSkipped(f"unreadable image {source}: {exc}") from exc
            return StoredImage(str(source.resolve()), orig_size, orig_size, 1.0, 1.0)
        try:
            with Image.open(source) as im:
                rgb = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise RowSkipped(f"unreadable image {source}: {exc}") from exc
    elif isinstance(source, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(bytes(source))) as im:
                rgb = im.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise RowSkipped(f"unreadable image bytes: {exc}") from exc
    elif isinstance(source, Image.Image):
        try:
            rgb = source.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise RowSkipped(f"unreadable PIL image: {exc}") from exc
    else:
        raise RowSkipped(f"unsupported image source {type(source).__name__}")

    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise RowSkipped("image has invalid dimensions")
    new_w, new_h = orig_w, orig_h
    if max_width and max_width > 0 and orig_w > max_width:
        new_w = int(max_width)
        new_h = max(1, int(round(orig_h * max_width / orig_w)))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=90)
    data = buffer.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:16]
    ref = f"images/{digest}.jpg"
    target = out_dir / ref
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    return StoredImage(ref, (new_w, new_h), (orig_w, orig_h), new_w / orig_w, new_h / orig_h)


def _scale_action_dict(action: dict[str, Any], sx: float, sy: float, width: int, height: int) -> dict[str, Any]:
    scaled = dict(action)
    for key in ("x", "to_x"):
        value = scaled.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            scaled[key] = int(round(value * sx))
    for key in ("y", "to_y"):
        value = scaled.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            scaled[key] = int(round(value * sy))
    return normalize_action(scaled, width=width, height=height).to_dict()


def scale_public_target(
    kind: str,
    target: dict[str, Any],
    sx: float,
    sy: float,
    width: int,
    height: int,
) -> dict[str, Any]:
    out = dict(target)
    if kind == "chunk" or isinstance(out.get("actions"), list):
        out["actions"] = [_scale_action_dict(a, sx, sy, width, height) for a in out.get("actions", [])]
    else:
        out["action"] = _scale_action_dict(out["action"], sx, sy, width, height)
    return out


# --------------------------------------------------------------------------- converter
class Converter:
    """Converts rows one at a time, collecting split records and stats."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        base_dir: str | Path | None = None,
        name: str = "imported",
        task_fields: str | Sequence[str] | None = None,
        image_fields: str | Sequence[str] | None = None,
        action_fields: str | Sequence[str] | None = None,
        history_fields: str | Sequence[str] | None = None,
        split_fields: str | Sequence[str] | None = None,
        id_fields: str | Sequence[str] | None = None,
        task_id_fields: str | Sequence[str] | None = None,
        category_fields: str | Sequence[str] | None = None,
        lang_fields: str | Sequence[str] | None = None,
        step_fields: str | Sequence[str] | None = None,
        resize: int = 1280,
        copy_images: bool = True,
        coord_range: str = "pixel",
        limit: int = 0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
        self.name = _slugify(name)
        self.task_fields = _as_candidates(task_fields, DEFAULT_TASK_FIELDS)
        self.image_fields = _as_candidates(image_fields, DEFAULT_IMAGE_FIELDS)
        self.action_fields = _as_candidates(action_fields, DEFAULT_ACTION_FIELDS)
        self.history_fields = _as_candidates(history_fields, DEFAULT_HISTORY_FIELDS)
        self.split_fields = _as_candidates(split_fields, DEFAULT_SPLIT_FIELDS)
        self.id_fields = _as_candidates(id_fields, DEFAULT_ID_FIELDS)
        self.task_id_fields = _as_candidates(task_id_fields, DEFAULT_TASK_ID_FIELDS)
        self.category_fields = _as_candidates(category_fields, DEFAULT_CATEGORY_FIELDS)
        self.lang_fields = _as_candidates(lang_fields, DEFAULT_LANG_FIELDS)
        self.step_fields = _as_candidates(step_fields, DEFAULT_STEP_FIELDS)
        self.resize = max(0, int(resize))
        self.copy_images = bool(copy_images)
        self.coord_range = coord_range
        self.limit = max(0, int(limit))

        self.records: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
        self.rows_seen = 0
        self.converted = 0
        self.skipped = 0
        self.skip_reasons: collections.Counter[str] = collections.Counter()
        self.skipped_examples: list[dict[str, Any]] = []
        self.target_kinds: collections.Counter[str] = collections.Counter()
        self.split_values: collections.Counter[str] = collections.Counter()
        self._used_ids: set[str] = set()
        self._image_cache: dict[Any, StoredImage] = {}
        self._image_refs: set[str] = set()

    # ------------------------------------------------------------------ rows
    def add_parse_error(self, index: int, reason: str) -> None:
        self.rows_seen += 1
        self._record_skip(index, reason)

    def add_row(self, raw_row: Any, index: int, default_split: str = "train") -> None:
        if self.limit and self.rows_seen >= self.limit:
            return
        self.rows_seen += 1
        if not isinstance(raw_row, dict):
            self._record_skip(index, f"row is not a JSON object (got {type(raw_row).__name__})")
            return
        try:
            record = self._build_record(raw_row, index, default_split)
        except RowSkipped as exc:
            self._record_skip(index, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - skip/report malformed rows
            self._record_skip(index, f"{type(exc).__name__}: {exc}")
            return
        self.records[record["split"]].append(record)
        self.converted += 1
        self.target_kinds[record["target_kind"]] += 1

    def _record_skip(self, index: int, reason: str) -> None:
        reason = reason.strip() or "unknown error"
        if len(reason) > 300:
            reason = reason[:297] + "..."
        self.skipped += 1
        self.skip_reasons[reason] += 1
        if len(self.skipped_examples) < 20:
            self.skipped_examples.append({"index": index, "reason": reason})

    def _unique_id(self, base: str) -> str:
        candidate = base.strip() or f"{self.name}-{self.rows_seen:05d}"
        suffix = 2
        while candidate in self._used_ids:
            candidate = f"{base}-{suffix}"
            suffix += 1
        self._used_ids.add(candidate)
        return candidate

    def _store_image(self, image_value: Any) -> StoredImage:
        value = _select_image_value(image_value)
        source: Path | bytes | Image.Image | None = None
        path: Path | None = None
        cache_key: Any = None

        if isinstance(value, dict):
            lowered = _lower_keys(value)
            path_candidate = lowered.get("path")
            bytes_candidate = lowered.get("bytes")
            if path_candidate:
                candidate_path = _resolve_image_path(str(path_candidate), self.base_dir)
                if candidate_path.exists():
                    path = candidate_path
                elif bytes_candidate:
                    source = bytes(bytes_candidate)
                else:
                    path = candidate_path
            elif bytes_candidate:
                source = bytes(bytes_candidate)
            else:
                raise RowSkipped("image object has neither path nor bytes")
        elif isinstance(value, Image.Image):
            source = value
        elif isinstance(value, (str, Path)):
            text = str(value).strip()
            if text.startswith(("http://", "https://")):
                raise RowSkipped("remote image URLs are not supported; download images locally first")
            path = _resolve_image_path(text, self.base_dir)
        else:
            raise RowSkipped(f"unsupported image value of type {type(value).__name__}")

        if path is not None:
            if not self.copy_images:
                cache_key = ("nocopy", str(path.resolve()))
            else:
                cache_key = ("path", str(path.resolve()), self.resize)
            if cache_key in self._image_cache:
                result = self._image_cache[cache_key]
                self._image_refs.add(result.ref)
                return result
            source = path
        elif source is not None:
            if isinstance(source, bytes):
                cache_key = ("bytes", hashlib.sha1(source).hexdigest(), self.resize)
            if cache_key is not None and cache_key in self._image_cache:
                result = self._image_cache[cache_key]
                self._image_refs.add(result.ref)
                return result

        assert source is not None
        result = process_image(source, self.out_dir, self.resize, self.copy_images)
        if cache_key is not None:
            self._image_cache[cache_key] = result
        self._image_refs.add(result.ref)
        return result

    def _build_record(self, row: dict[str, Any], index: int, default_split: str) -> dict[str, Any]:
        task_val, _ = _pick_field(row, self.task_fields)
        if task_val is _MISSING:
            raise RowSkipped(f"missing task field (tried {', '.join(self.task_fields)})")
        task = _text(task_val)
        if not task:
            raise RowSkipped("empty task text")

        action_val, action_field = _pick_field(row, self.action_fields)
        if action_val is _MISSING:
            raise RowSkipped(f"missing action field (tried {', '.join(self.action_fields)})")

        image_val, _ = _pick_field(row, self.image_fields)
        if image_val is _MISSING:
            raise RowSkipped(f"missing image field (tried {', '.join(self.image_fields)})")
        stored = self._store_image(image_val)

        try:
            target_kind, target = normalize_public_target(
                action_val,
                row,
                stored.orig_size[0],
                stored.orig_size[1],
                coord_range=self.coord_range,
            )
        except ActionError as exc:
            raise RowSkipped(f"invalid action ({action_field or 'action'}): {exc}") from exc
        if stored.scale_x != 1.0 or stored.scale_y != 1.0:
            target = scale_public_target(
                target_kind,
                target,
                stored.scale_x,
                stored.scale_y,
                stored.size[0],
                stored.size[1],
            )

        history_val, _ = _pick_field(row, self.history_fields)
        history = normalize_history(history_val)

        split_val, _ = _pick_field(row, self.split_fields)
        if split_val is _MISSING:
            split = normalize_split(default_split)
        else:
            self.split_values[_text(split_val)] += 1
            split = normalize_split(split_val, default=normalize_split(default_split))

        id_val, _ = _pick_field(row, self.id_fields)
        if id_val is _MISSING or not _text(id_val):
            base_id = f"{self.name}-{index:05d}"
        else:
            base_id = _text(id_val)
        record_id = self._unique_id(base_id)

        task_id_val, _ = _pick_field(row, self.task_id_fields)
        task_id = _text(task_id_val) if task_id_val is not _MISSING and _text(task_id_val) else record_id

        category_val, _ = _pick_field(row, self.category_fields)
        category = _text(category_val) or "unknown"
        lang_val, _ = _pick_field(row, self.lang_fields)
        lang = _text(lang_val) or "en"
        step_val, _ = _pick_field(row, self.step_fields)

        return {
            "id": record_id,
            "task_id": task_id,
            "split": split,
            "category": category,
            "lang": lang,
            "modality": "text",
            "task": task,
            "instruction": task,
            "image": stored.ref,
            "audio": None,
            "history": history,
            "target_kind": target_kind,
            "target": target,
            "step": _parse_step(step_val),
            "screen_size": [stored.size[0], stored.size[1]],
        }

    # ------------------------------------------------------------------ output
    def finish(self, source_meta: dict[str, Any]) -> dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.copy_images:
            (self.out_dir / "images").mkdir(parents=True, exist_ok=True)
        write_jsonl(self.out_dir / "train.jsonl", self.records["train"])
        write_jsonl(self.out_dir / "eval.jsonl", self.records["eval"])
        try:
            report, errors = check_dataset(self.out_dir)
        except Exception as exc:  # noqa: BLE001
            report = {"error": f"{type(exc).__name__}: {exc}"}
            errors = [f"validation failed: {type(exc).__name__}: {exc}"]
        meta = {
            "name": self.name,
            "source": source_meta,
            "options": {
                "resize": self.resize,
                "copy_images": self.copy_images,
                "coord_range": self.coord_range,
                "limit": self.limit,
                "base_dir": str(self.base_dir),
                "fields": {
                    "task": self.task_fields,
                    "image": self.image_fields,
                    "action": self.action_fields,
                    "history": self.history_fields,
                    "split": self.split_fields,
                    "id": self.id_fields,
                    "task_id": self.task_id_fields,
                    "category": self.category_fields,
                    "lang": self.lang_fields,
                    "step": self.step_fields,
                },
            },
            "rows_seen": self.rows_seen,
            "converted": self.converted,
            "skipped": self.skipped,
            "splits": {"train": len(self.records["train"]), "eval": len(self.records["eval"])},
            "split_values": dict(self.split_values),
            "target_kinds": dict(self.target_kinds),
            "skip_reasons": dict(self.skip_reasons),
            "skipped_examples": self.skipped_examples,
            "unique_images": len(self._image_refs),
            "validation": report,
            "validation_errors": errors[:100],
            "validation_error_count": len(errors),
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# --------------------------------------------------------------------------- input loaders
def load_hf_rows(
    dataset_name: str,
    *,
    config: str | None = None,
    splits: str | Sequence[str] = "train",
) -> Iterator[tuple[Any, str]]:
    """Lazily load rows from a Hugging Face dataset, yielding ``(row, split)``."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError(
            "Hugging Face dataset mode needs the optional 'datasets' package, which is not installed. "
            "Install it with `pip install datasets` (or export the dataset to JSONL and pass the file instead)."
        ) from exc

    if isinstance(splits, str):
        split_names = [part.strip() for part in splits.split(",") if part.strip()] or ["train"]
    else:
        split_names = [str(part).strip() for part in splits if str(part).strip()] or ["train"]

    for split_name in split_names:
        try:
            if config:
                dataset = load_dataset(dataset_name, config, split=split_name)
            else:
                dataset = load_dataset(dataset_name, split=split_name)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"failed to load Hugging Face dataset {dataset_name!r} "
                f"(config={config!r}, split={split_name!r}): {type(exc).__name__}: {exc}"
            ) from exc
        for row in dataset:
            yield row, split_name


def convert_jsonl(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    task_fields: str | Sequence[str] | None = None,
    image_fields: str | Sequence[str] | None = None,
    action_fields: str | Sequence[str] | None = None,
    history_fields: str | Sequence[str] | None = None,
    split_fields: str | Sequence[str] | None = None,
    id_fields: str | Sequence[str] | None = None,
    task_id_fields: str | Sequence[str] | None = None,
    category_fields: str | Sequence[str] | None = None,
    lang_fields: str | Sequence[str] | None = None,
    step_fields: str | Sequence[str] | None = None,
    resize: int = 1280,
    copy_images: bool = True,
    coord_range: str = "pixel",
    limit: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"input JSONL not found: {input_path}")
    if not input_path.is_file():
        raise ValueError(f"input path is not a JSONL file: {input_path}")
    conv = Converter(
        out_dir,
        base_dir=base_dir if base_dir is not None else input_path.parent,
        name=name or _slugify(input_path.stem),
        task_fields=task_fields,
        image_fields=image_fields,
        action_fields=action_fields,
        history_fields=history_fields,
        split_fields=split_fields,
        id_fields=id_fields,
        task_id_fields=task_id_fields,
        category_fields=category_fields,
        lang_fields=lang_fields,
        step_fields=step_fields,
        resize=resize,
        copy_images=copy_images,
        coord_range=coord_range,
        limit=limit,
    )
    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if conv.limit and conv.rows_seen >= conv.limit:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                conv.add_parse_error(f"line {line_no}", f"invalid JSON on line {line_no}: {exc.msg}")
                continue
            if not isinstance(row, dict):
                conv.add_parse_error(f"line {line_no}", "row is not a JSON object")
                continue
            conv.add_row(row, line_no, default_split="train")
    return conv.finish({"type": "jsonl", "path": str(input_path.resolve())})


def convert_hf(
    dataset_name: str,
    out_dir: str | Path,
    *,
    config: str | None = None,
    splits: str | Sequence[str] = "train",
    base_dir: str | Path | None = None,
    task_fields: str | Sequence[str] | None = None,
    image_fields: str | Sequence[str] | None = None,
    action_fields: str | Sequence[str] | None = None,
    history_fields: str | Sequence[str] | None = None,
    split_fields: str | Sequence[str] | None = None,
    id_fields: str | Sequence[str] | None = None,
    task_id_fields: str | Sequence[str] | None = None,
    category_fields: str | Sequence[str] | None = None,
    lang_fields: str | Sequence[str] | None = None,
    step_fields: str | Sequence[str] | None = None,
    resize: int = 1280,
    copy_images: bool = True,
    coord_range: str = "pixel",
    limit: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    conv = Converter(
        out_dir,
        base_dir=base_dir if base_dir is not None else Path.cwd(),
        name=name or _slugify(str(dataset_name).split("/")[-1]),
        task_fields=task_fields,
        image_fields=image_fields,
        action_fields=action_fields,
        history_fields=history_fields,
        split_fields=split_fields,
        id_fields=id_fields,
        task_id_fields=task_id_fields,
        category_fields=category_fields,
        lang_fields=lang_fields,
        step_fields=step_fields,
        resize=resize,
        copy_images=copy_images,
        coord_range=coord_range,
        limit=limit,
    )
    split_list = [part.strip() for part in str(splits).split(",") if part.strip()] or ["train"]
    for row, split_name in load_hf_rows(dataset_name, config=config, splits=split_list):
        if conv.limit and conv.rows_seen >= conv.limit:
            break
        conv.add_row(row, conv.rows_seen + 1, default_split=split_name)
    return conv.finish(
        {"type": "huggingface", "dataset": dataset_name, "config": config, "splits": split_list}
    )


# --------------------------------------------------------------------------- self-test
def self_test() -> int:
    """Create a synthetic dataset, convert it offline, and validate the output."""
    try:
        with tempfile.TemporaryDirectory(prefix="openskydive-import-") as tmp:
            root = Path(tmp)
            in_dir = root / "input"
            img_dir = in_dir / "img"
            img_dir.mkdir(parents=True)
            out_dir = root / "out"

            big = Image.new("RGB", (1600, 900), (245, 245, 245))
            big.save(img_dir / "big.png")
            small = Image.new("RGB", (640, 400), (210, 225, 240))
            small.save(img_dir / "small.jpg", quality=90)

            rows = [
                {
                    "id": "row-1",
                    "task_id": "task-1",
                    "task": "Click the Save button",
                    "image": "img/big.png",
                    "action": {"action": "click", "x": 800, "y": 450},
                    "history": ["opened editor"],
                    "split": "train",
                    "category": "desktop",
                },
                {
                    "id": "row-2",
                    "task_id": "task-2",
                    "task": "Click the input box",
                    "image": "img/small.jpg",
                    "action": {"type": "CLICK", "coords": [100, 50], "label": "Input box"},
                    "split": "train",
                },
                {
                    "id": "row-3",
                    "task_id": "task-3",
                    "task": "Enter a greeting",
                    "image": "img/small.jpg",
                    "action": {"action": "type", "text": "hello"},
                    "split": "eval",
                    "lang": "en",
                },
                {
                    "id": "row-4",
                    "task_id": "task-4",
                    "task": "Finish the workflow",
                    "image": "img/small.jpg",
                    "target": {
                        "thought": "All steps are complete.",
                        "message": "",
                        "action": {"type": "finish", "summary": "all done"},
                    },
                    "split": "validation",
                },
                {
                    "id": "row-5",
                    "task_id": "task-5",
                    "task": "Click and type",
                    "image": "img/small.jpg",
                    "action": [
                        {"type": "click", "x": 10, "y": 20, "label": "Field"},
                        {"type": "type", "text": "hi"},
                    ],
                    "split": "train",
                },
                {
                    "task": "Bad action row",
                    "image": "img/small.jpg",
                    "action": {"type": "teleport"},
                    "split": "train",
                },
                {
                    "task": "Missing image row",
                    "image": "img/does-not-exist.png",
                    "action": {"type": "click", "x": 1, "y": 1},
                    "split": "train",
                },
            ]
            input_path = in_dir / "synthetic.jsonl"
            input_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

            meta = convert_jsonl(input_path, out_dir, resize=1280, copy_images=True, name="selftest")
            assert meta["validation_error_count"] == 0, meta["validation_errors"]
            assert meta["splits"] == {"train": 3, "eval": 2}, meta["splits"]
            assert meta["skipped"] == 2, meta["skip_reasons"]
            assert meta["target_kinds"].get("chunk") == 1, meta["target_kinds"]

            train_rows = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            eval_rows = [
                json.loads(line)
                for line in (out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(train_rows) == 3 and len(eval_rows) == 2

            by_id = {r["id"]: r for r in train_rows + eval_rows}
            first = by_id["row-1"]
            assert first["screen_size"] == [1280, 720], first["screen_size"]
            assert (first["target"]["action"]["x"], first["target"]["action"]["y"]) == (640, 360), first["target"]
            assert first["target"]["action"]["label"] == "ui element", first["target"]
            assert first["history"] == ["opened editor"]
            assert by_id["row-2"]["target"]["action"] == {
                "type": "click",
                "x": 100,
                "y": 50,
                "label": "Input box",
            }, by_id["row-2"]["target"]
            assert by_id["row-3"]["target"]["action"] == {"type": "type", "text": "hello"}
            assert by_id["row-4"]["split"] == "eval"
            assert by_id["row-4"]["target"]["thought"] == "All steps are complete."
            assert by_id["row-4"]["target"]["action"] == {"type": "done", "text": "all done"}
            assert by_id["row-5"]["target_kind"] == "chunk"
            assert len(by_id["row-5"]["target"]["actions"]) == 2

            image_files = sorted((out_dir / "images").glob("*"))
            assert len(image_files) == 2, [p.name for p in image_files]
            with Image.open(image_files[0]) as im:
                assert im.format == "JPEG" and im.size[0] <= 1280
            meta_file = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            assert meta_file["converted"] == 5 and meta_file["skipped"] == 2
            print(
                "self-test OK: converted 5 rows (train=3, eval=2), skipped 2, "
                "2 deduped/resized JPEGs, validation errors=0"
            )
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"self-test FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", default=None, help="Input JSONL file (or use --input / --hf-dataset)")
    parser.add_argument("--input", dest="input_opt", default=None, help="Input JSONL file (alternative to positional)")
    parser.add_argument("--out", default=None, help="Output dataset directory (train.jsonl, eval.jsonl, meta.json, images/)")
    parser.add_argument("--task-field", default=DEFAULT_TASK_FIELDS, help=f"Field path(s), comma-separated (default: {DEFAULT_TASK_FIELDS})")
    parser.add_argument("--image-field", default=DEFAULT_IMAGE_FIELDS, help=f"Field path(s), comma-separated (default: {DEFAULT_IMAGE_FIELDS})")
    parser.add_argument("--action-field", default=DEFAULT_ACTION_FIELDS, help=f"Field path(s), comma-separated (default: {DEFAULT_ACTION_FIELDS})")
    parser.add_argument("--history-field", default=DEFAULT_HISTORY_FIELDS, help=f"Field path(s), comma-separated (default: {DEFAULT_HISTORY_FIELDS})")
    parser.add_argument("--split-field", default=DEFAULT_SPLIT_FIELDS, help=f"Field path(s), comma-separated (default: {DEFAULT_SPLIT_FIELDS})")
    parser.add_argument("--id-field", default=DEFAULT_ID_FIELDS, help=f"Record id field path(s) (default: {DEFAULT_ID_FIELDS})")
    parser.add_argument("--task-id-field", default=DEFAULT_TASK_ID_FIELDS, help=f"Task id field path(s) (default: {DEFAULT_TASK_ID_FIELDS})")
    parser.add_argument("--category-field", default=DEFAULT_CATEGORY_FIELDS, help=f"Category field path(s) (default: {DEFAULT_CATEGORY_FIELDS})")
    parser.add_argument("--lang-field", default=DEFAULT_LANG_FIELDS, help=f"Language field path(s) (default: {DEFAULT_LANG_FIELDS})")
    parser.add_argument("--step-field", default=DEFAULT_STEP_FIELDS, help=f"Step field path(s) (default: {DEFAULT_STEP_FIELDS})")
    parser.add_argument("--base-dir", default=None, help="Base directory for relative image paths (default: input JSONL directory)")
    parser.add_argument("--limit", type=int, default=0, help="Maximum input rows to read (0 = unlimited)")
    parser.add_argument(
        "--resize",
        nargs="?",
        const=1280,
        type=int,
        default=1280,
        help="Max copied image width in pixels (default: 1280; 0 disables downscaling; bare --resize uses 1280)",
    )
    parser.add_argument(
        "--copy-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy/dedupe/resize images into out/images (default: true; use --no-copy-images to reference originals)",
    )
    parser.add_argument(
        "--coord-range",
        choices=["pixel", "0-1", "0-1000"],
        default="pixel",
        help="Input coordinate scale (default: pixel; 0-1 and 0-1000 are multiplied to image dimensions)",
    )
    parser.add_argument("--name", default=None, help="Dataset slug used for generated ids / meta")
    parser.add_argument("--hf-dataset", default=None, help="Hugging Face dataset name (requires the optional datasets package)")
    parser.add_argument("--hf-config", default=None, help="Hugging Face dataset configuration name")
    parser.add_argument("--hf-split", default="train", help="Comma-separated Hugging Face splits to import (default: train)")
    parser.add_argument("--self-test", action="store_true", help="Run an offline synthetic conversion + validation test")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.out:
        parser.error("--out is required unless --self-test is used")
    if args.resize < 0:
        parser.error("--resize must be >= 0")
    if args.limit < 0:
        parser.error("--limit must be >= 0")

    input_path = args.input_opt or args.input
    if args.hf_dataset and input_path:
        parser.error("choose either a JSONL input or --hf-dataset, not both")
    if not args.hf_dataset and not input_path:
        parser.error("provide an input JSONL file, --hf-dataset NAME, or --self-test")

    common = dict(
        base_dir=args.base_dir,
        task_fields=args.task_field,
        image_fields=args.image_field,
        action_fields=args.action_field,
        history_fields=args.history_field,
        split_fields=args.split_field,
        id_fields=args.id_field,
        task_id_fields=args.task_id_field,
        category_fields=args.category_field,
        lang_fields=args.lang_field,
        step_fields=args.step_field,
        resize=args.resize,
        copy_images=args.copy_images,
        coord_range=args.coord_range,
        limit=args.limit,
        name=args.name,
    )
    try:
        if args.hf_dataset:
            meta = convert_hf(
                args.hf_dataset,
                args.out,
                config=args.hf_config,
                splits=args.hf_split,
                **common,
            )
        else:
            meta = convert_jsonl(input_path, args.out, **common)
    except (MissingDependencyError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "out": str(Path(args.out)),
        "rows_seen": meta["rows_seen"],
        "converted": meta["converted"],
        "skipped": meta["skipped"],
        "splits": meta["splits"],
        "unique_images": meta["unique_images"],
        "skip_reasons": meta["skip_reasons"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(meta["validation"], indent=2, ensure_ascii=False))
    if meta["skipped"]:
        print(f"skipped {meta['skipped']} row(s); examples:")
        for example in meta["skipped_examples"][:10]:
            print(f"  - {example['index']}: {example['reason']}")
    error_count = int(meta.get("validation_error_count", 0))
    if error_count:
        print(f"validation FAILED with {error_count} error(s):")
        for error in meta.get("validation_errors", [])[:20]:
            print(f"  - {error}")
        return 1
    if meta["converted"] == 0:
        print("error: no rows were converted; check field mapping and skip reasons in meta.json", file=sys.stderr)
        return 1
    print("validation: dataset valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
