"""Validate an OpenSkydive trajectory dataset directory (train.jsonl / eval.jsonl).

Checks schema, media existence/decodability, action targets (single and chunked),
coordinate bounds, label presence, task-id disjointness between splits, and
prints a compact quality report.

    python training/check_dataset.py training/data/virtual training/data/virtual_v2
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import wave
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.actions import Action, normalize_action  # noqa: E402
from training.omni_common import user_text  # noqa: E402


def file_digest(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        h = hashlib.sha1()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        cache[path] = h.hexdigest()
    return cache[path]


def input_fingerprint(row: dict[str, Any], data_dir: Path, cache: dict[Path, str]) -> str:
    """Match training inputs independently of filenames, IDs and teacher answers."""
    media = [
        file_digest(data_dir / str(row[k]), cache) if row.get(k) else None
        for k in ("prev_image", "image", "audio")
    ]
    return hashlib.sha256(json.dumps([media, user_text(row)], ensure_ascii=False).encode("utf-8")).hexdigest()


def exclude_eval_tasks(
    train: list[dict[str, Any]], evaluation: list[dict[str, Any]], data_dir: Path,
) -> list[dict[str, Any]]:
    """Hold out full training trajectories sharing an eval task ID or model input."""
    if not evaluation:
        return train

    def task_key(row: dict[str, Any]) -> str | None:
        value = row.get("task_id")
        if value is None or value == "":
            value = row.get("id")
        return str(value) if value is not None and value != "" else None

    # Only hash media for prompts present on both sides. Large SFT datasets
    # commonly have many distinct instructions and no overlapping inputs.
    blocked = {key for row in evaluation if (key := task_key(row)) is not None}
    prompts = {user_text(row) for row in evaluation}
    candidates = [i for i, row in enumerate(train) if task_key(row) not in blocked and user_text(row) in prompts]
    anonymous: set[int] = set()
    if candidates:
        common = {user_text(train[i]) for i in candidates}
        digests: dict[Path, str] = {}
        inputs = {input_fingerprint(row, data_dir, digests) for row in evaluation if user_text(row) in common}
        for i in candidates:
            if input_fingerprint(train[i], data_dir, digests) in inputs:
                key = task_key(train[i])
                if key is None:
                    anonymous.add(i)
                else:
                    blocked.add(key)
    return [row for i, row in enumerate(train) if i not in anonymous and task_key(row) not in blocked]


def geometry_error(action: Action, width: int, height: int) -> str | None:
    """Validate unmodified model-frame coordinates before any runtime clamping."""
    for field, extent in (("x", width), ("to_x", width), ("y", height), ("to_y", height)):
        value = getattr(action, field)
        if value is not None and not 0 <= value < extent:
            return f"coordinate_out_of_bounds:{action.type}.{field}={value}"
    for i, (x, y) in enumerate(action.path or []):
        if not (0 <= x < width and 0 <= y < height):
            return f"action_path_out_of_bounds:path[{i}]=({x},{y})"
    return None


def validate_target(target: Any, width: int, height: int, *, require_click_label: bool = True) -> list[str]:
    errs: list[str] = []
    if not isinstance(target, dict):
        return ["target is not an object"]
    actions: list[Any]
    if isinstance(target.get("actions"), list):
        actions = target["actions"]
        if not actions:
            errs.append("empty actions chunk")
    elif isinstance(target.get("action"), dict):
        actions = [target["action"]]
    else:
        return ["target has neither action nor actions"]
    for raw in actions:
        try:
            act = normalize_action(raw)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"invalid action {raw!r}: {exc}")
            continue
        if require_click_label and act.type in {"click", "double_click", "right_click"} and not (act.label or "").strip():
            errs.append(f"{act.type} missing label")
        error = geometry_error(act, width, height)
        if error:
            errs.append(error)
    return errs


def check_split(
    records: list[dict[str, Any]], data_dir: Path, *,
    require_click_label: bool = True, require_screen_matches_image: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    ids = set()
    kinds: collections.Counter = collections.Counter()
    categories: collections.Counter = collections.Counter()
    modalities: collections.Counter = collections.Counter()
    langs: collections.Counter = collections.Counter()
    actions: collections.Counter = collections.Counter()
    image_sizes: dict[Path, tuple[int, int] | str] = {}
    audio_errors: dict[Path, str | None] = {}
    for rec in records:
        rid = str(rec.get("id") or "")
        if not rid:
            errors.append("record missing id")
        elif rid in ids:
            errors.append(f"duplicate id {rid}")
        ids.add(rid)
        for key in ("task", "image", "target"):
            if key not in rec:
                errors.append(f"{rid}: missing {key}")
        if not isinstance(rec.get("history", []), list):
            errors.append(f"{rid}: history must be a list")
        kinds[str(rec.get("target_kind", "single"))] += 1
        categories[str(rec.get("category", "?"))] += 1
        modalities[str(rec.get("modality", "?"))] += 1
        langs[str(rec.get("lang", "?"))] += 1
        img = data_dir / str(rec.get("image", ""))
        for field in ("image", "prev_image"):
            rel = rec.get(field)
            if field == "prev_image" and not rel:
                continue
            path = data_dir / str(rel or "")
            if path not in image_sizes:
                try:
                    with Image.open(path) as im:
                        im.load()
                        image_sizes[path] = im.size
                except Exception as exc:  # noqa: BLE001
                    image_sizes[path] = str(exc)
            if isinstance(image_sizes[path], str):
                kind = "bad" if path.is_file() else "missing"
                errors.append(f"{rid}: {kind} {field}: {image_sizes[path]}")
        audio = rec.get("audio")
        if audio:
            ap = data_dir / str(audio)
            if ap not in audio_errors:
                try:
                    with wave.open(str(ap)) as wav:
                        if wav.getnframes() <= 0:
                            raise ValueError("empty audio")
                        wav.setpos(wav.getnframes() - 1)
                        if len(wav.readframes(1)) != wav.getsampwidth() * wav.getnchannels():
                            raise ValueError("truncated audio")
                    audio_errors[ap] = None
                except Exception as exc:  # noqa: BLE001
                    audio_errors[ap] = str(exc)
            if audio_errors[ap] is not None:
                kind = "bad wav" if ap.is_file() else "missing audio"
                errors.append(f"{rid}: {kind}: {ap}: {audio_errors[ap]}")
        actual = image_sizes.get(img)
        size = rec.get("screen_size", actual)
        if not isinstance(size, (tuple, list)) or len(size) != 2 or not all(type(n) is int and n > 0 for n in size):
            errors.append(f"{rid}: invalid screen_size")
            continue
        w, h = size
        if require_screen_matches_image and isinstance(actual, tuple) and (w, h) != actual:
            errors.append(f"{rid}: screen_size {w}x{h} differs from image {actual[0]}x{actual[1]}")
        target = rec.get("target")
        errors.extend(f"{rid}: {e}" for e in validate_target(target, w, h, require_click_label=require_click_label))
        if not isinstance(target, dict):
            continue
        acts = target.get("actions") if isinstance(target.get("actions"), list) else [target.get("action") or {}]
        for a in acts:
            if isinstance(a, dict):
                actions[str(a.get("type", "?"))] += 1
    report = {
        "records": len(records),
        "unique_ids": len(ids),
        "target_kinds": dict(kinds),
        "categories": dict(categories),
        "modalities": dict(modalities),
        "langs": dict(langs),
        "action_types": dict(actions),
        "with_prev_image": sum(1 for r in records if r.get("prev_image")),
        "with_audio": sum(1 for r in records if r.get("audio")),
    }
    return report, errors


def check_dataset(
    path: Path, *, require_click_label: bool = True, require_screen_matches_image: bool = True,
    strict_splits: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    out: dict[str, Any] = {"path": str(path)}
    task_sets: dict[str, set[str]] = {}
    input_sets: dict[str, set[str]] = {}
    digests: dict[Path, str] = {}
    for split in ("train", "eval"):
        f = path / f"{split}.jsonl"
        if not f.exists():
            errors.append(f"missing {f}")
            continue
        records = []
        with f.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{split}: line {line_no}: {exc}")
                    continue
                if not isinstance(row, dict):
                    errors.append(f"{split}: line {line_no}: expected a JSON object")
                    continue
                records.append(row)
        report, errs = check_split(
            records, path, require_click_label=require_click_label,
            require_screen_matches_image=require_screen_matches_image,
        )
        out[split] = report
        errors.extend(f"{split}: {e}" for e in errs)
        task_sets[split] = {str(r.get("task_id") or r.get("id") or "") for r in records}
        if not errs:
            input_sets[split] = {input_fingerprint(row, path, digests) for row in records}
    if "train" in task_sets and "eval" in task_sets:
        overlap = task_sets["train"] & task_sets["eval"]
        out["task_id_overlap"] = sorted(overlap)
        if overlap:
            errors.append(f"train/eval task_id overlap: {len(overlap)} task(s): {sorted(overlap)[:5]}")
    if "train" in input_sets and "eval" in input_sets:
        common = len(input_sets["train"] & input_sets["eval"])
        out["input_overlap"] = common
        if common and strict_splits:
            errors.append(f"train/eval input overlap: {common} identical model inputs")
    images = list((path / "images").glob("*")) if (path / "images").exists() else []
    audios = list((path / "audio").glob("*.wav")) if (path / "audio").exists() else []
    out["image_files"] = len(images)
    out["audio_files"] = len(audios)
    out["image_mb"] = round(sum(p.stat().st_size for p in images) / 1e6, 2)
    out["audio_mb"] = round(sum(p.stat().st_size for p in audios) / 1e6, 2)
    return out, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", help="Dataset directories")
    parser.add_argument("--strict-splits", action="store_true", help="Fail on identical model inputs in train and eval")
    args = parser.parse_args()
    ok = True
    for d in args.datasets:
        report, errors = check_dataset(Path(d), strict_splits=args.strict_splits)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if report.get("input_overlap") and not args.strict_splits:
            print(f"  Warning: {report['input_overlap']} model inputs occur in both train and eval")
        if errors:
            ok = False
            print(f"  ✗ {len(errors)} error(s):")
            for e in errors[:20]:
                print("   -", e)
        else:
            print("  ✓ dataset valid")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
