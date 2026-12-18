"""Import ServiceNow GroundCUA annotations as OpenSkydive grounding records.

GroundCUA (https://huggingface.co/datasets/ServiceNow/GroundCUA, MIT license,
arXiv:2511.07332) provides 3.56M+ human-verified desktop UI grounding
annotations over 56K screenshots from 87 applications. Each annotation file
``data/<Platform>/<hash>.json`` is a list of UI elements:

    [{"image_path": "<Platform>/<hash>.png", "bbox": [x1, y1, x2, y2],
      "text": "Save", "category": "Button", "id": "..."}]

This converter turns element annotations into OpenSkydive click targets:
one record per selected element with instruction ``Click the button labeled
"Save".`` and ``action = {"type": "click", "x": center_x, "y": center_y}``
(bbox center, scaled to the resized JPEG frame). Records use the standard
train.jsonl / eval.jsonl schema so ``train_lora.py`` / ``evaluate_omni.py`` and
``check_dataset.py`` work unchanged. Task-level splits keep every element of a
screenshot in one split.

Examples:
    python training/import_groundcua.py \
        --raw-dir training/data/groundcua_raw \
        --out training/data/groundcua_sample \
        --platforms Blender,GIMP,Inkscape --max-images 60 --max-elements-per-image 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cua_import_utils import clean_id, load_and_save, log, split_for, write_dataset  # noqa: E402


def _resolve_image(raw_dir: Path, image_path: str, platform: str, stem: str) -> Path | None:
    candidates = [
        raw_dir / "images" / image_path,
        raw_dir / image_path,
        raw_dir.parent / "images" / image_path,
        raw_dir / "images" / platform / Path(image_path).name,
        raw_dir / platform / Path(image_path).name,
    ]
    for c in candidates:
        if c.exists():
            return c
    # Fall back to any image with the same stem next to the annotation file.
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        c = raw_dir / "images" / platform / (stem + ext)
        if c.exists():
            return c
    return None


def _instruction_for(text: str, category: str) -> str:
    text = text.strip()
    category = category.strip()
    if text and category:
        return f'Click the {category.lower()} labeled "{text}".'
    if text:
        return f'Click "{text}".'
    if category:
        return f"Click the {category.lower()} on the screen."
    return "Click the UI element."


def _element_priority(entry: dict[str, Any]) -> tuple[int, str]:
    # Prefer labeled elements with a semantic category; deterministic tie-break.
    score = int(bool(str(entry.get("text") or "").strip())) + int(bool(str(entry.get("category") or "").strip()))
    tie = hashlib.sha1(str(entry.get("id") or entry.get("text") or "").encode("utf-8")).hexdigest()
    return (-score, tie)


def _near_eval_images(
    root: Path, train_images: set[str], eval_images: set[str], max_mae: float,
) -> set[str]:
    """Compare final JPEGs using mean absolute differences on grayscale thumbnails."""
    if not train_images or not eval_images:
        return set()
    size = (64, 36)
    pixels = math.prod(size)

    def thumbnail(name: str) -> Image.Image:
        with Image.open(root / name) as image:
            return image.convert("L").resize(size, Image.Resampling.BOX)

    # The absolute difference of pixel sums lower-bounds the sum of absolute
    # differences. Only materialize differences for plausible matches.
    refs = sorted((thumbnail(name) for name in eval_images), key=lambda im: sum(im.tobytes()))
    sums = [sum(im.tobytes()) for im in refs]
    radius = math.ceil(max_mae * pixels)
    matches = set()
    for name in train_images:
        image = thumbnail(name)
        total = sum(image.tobytes())
        start = bisect_left(sums, total - radius)
        stop = bisect_right(sums, total + radius)
        for i in range(start, stop):
            diff = ImageChops.difference(image, refs[i])
            if sum(diff.tobytes()) / pixels <= max_mae:
                matches.add(name)
                break
    return matches


def convert_groundcua(
    raw_dir: Path,
    out_dir: Path,
    *,
    platforms: set[str] | None = None,
    max_images: int = 0,
    max_elements_per_image: int = 12,
    max_width: int = 1280,
    eval_ratio: float = 0.15,
    seed: int = 0,
    unique_instructions: bool = False,
    allow_eval_overlap: bool = False,
    exclude_near_eval_mae: float | None = None,
) -> dict[str, Any]:
    if exclude_near_eval_mae is not None:
        if allow_eval_overlap:
            raise ValueError("Cannot combine near-image exclusion with allow_eval_overlap")
        if not 0 <= exclude_near_eval_mae <= 255:
            raise ValueError("exclude_near_eval_mae must be between 0 and 255")
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = raw_dir / "data" if (raw_dir / "data").is_dir() else raw_dir
    ann_files = sorted(p for p in data_root.rglob("*.json") if p.is_file())
    if platforms:
        wanted = {p.strip().lower() for p in platforms if str(p).strip()}
        ann_files = [p for p in ann_files if p.parent.name.lower() in wanted]

    train: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    img_cache: dict[str, str] = {}
    seen_images: dict[str, tuple[str, int, int, int, int]] = {}
    processed = 0
    skipped = 0
    skipped_no_image = 0
    ambiguous_rows = 0
    duplicate_rows = 0
    platforms_seen: dict[str, int] = {}
    seed_mix = f"{seed}:".encode("utf-8")

    for ann_path in ann_files:
        if max_images and processed >= max_images:
            break
        try:
            entries = json.loads(ann_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            skipped += 1
            continue
        if not isinstance(entries, list) or not entries:
            continue
        platform = ann_path.parent.name
        first = entries[0] if isinstance(entries[0], dict) else {}
        image_path = str(first.get("image_path") or f"{platform}/{ann_path.stem}.png")
        key = str(image_path)
        if key in seen_images:
            rel, out_w, out_h, orig_w, orig_h = seen_images[key]
        else:
            img_path = _resolve_image(raw_dir, image_path, platform, ann_path.stem)
            if img_path is None:
                skipped_no_image += 1
                continue
            try:
                with Image.open(img_path) as im:
                    orig_w, orig_h = im.size
            except Exception:  # noqa: BLE001
                skipped_no_image += 1
                continue
            saved = load_and_save(img_path, out_dir, img_cache, max_width=max_width)
            if saved is None:
                skipped_no_image += 1
                continue
            rel, out_w, out_h = saved
            seen_images[key] = (rel, out_w, out_h, orig_w, orig_h)

        valid: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            bbox = entry.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in bbox)
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                continue
            valid.append(entry)
        if not valid:
            continue

        # Deterministic selection with a seed-dependent tie break for reproducible subsets.
        def sort_key(e: dict[str, Any]) -> tuple[int, str]:
            neg, tie = _element_priority(e)
            return (neg, hashlib.sha1(seed_mix + tie.encode("ascii")).hexdigest())

        limit = max(1, int(max_elements_per_image))
        selected = sorted(valid, key=sort_key)
        # Keep the historical sample (including pre-resize truncation) by default.
        # In unique mode a conflicting label may occur beyond the sample limit.
        if not unique_instructions:
            selected = selected[:limit]
        task_id = f"groundcua_{clean_id(platform)}_{ann_path.stem[:16]}"
        split = split_for(task_id, eval_ratio)
        fx = out_w / float(max(1, orig_w))
        fy = out_h / float(max(1, orig_h))
        candidates = []
        boxes: dict[str, set[tuple[int, int, int, int]]] = defaultdict(set)
        for entry in selected:
            x1, y1, x2, y2 = (float(v) for v in entry["bbox"])
            sx1 = max(0, min(out_w - 1, int(round(x1 * fx))))
            sy1 = max(0, min(out_h - 1, int(round(y1 * fy))))
            sx2 = max(0, min(out_w - 1, int(round(x2 * fx))))
            sy2 = max(0, min(out_h - 1, int(round(y2 * fy))))
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            text = str(entry.get("text") or "").strip()
            category = str(entry.get("category") or "").strip()
            label = text or category or "ui element"
            instruction = _instruction_for(text, category)
            box = (sx1, sy1, sx2, sy2)
            candidates.append((instruction, box, label, category))
            if unique_instructions:
                boxes[instruction].add(box)

        seen: set[str] = set()
        # Index before filtering so the same ID still denotes the same element.
        for step, (instruction, box, label, category) in enumerate(candidates, 1):
            if unique_instructions:
                if len(boxes[instruction]) > 1:
                    ambiguous_rows += 1
                    continue
                if instruction in seen:
                    duplicate_rows += 1
                    continue
                seen.add(instruction)
                if len(seen) > limit:
                    continue
            sx1, sy1, sx2, sy2 = box
            cx = round((sx1 + sx2) / 2.0)
            cy = round((sy1 + sy2) / 2.0)
            rec: dict[str, Any] = {
                "id": f"{task_id}-e{step}",
                "task_id": task_id,
                "split": split,
                "category": "groundcua",
                "platform": platform,
                "lang": "en",
                "modality": "text",
                "task": instruction,
                "instruction": instruction,
                "image": rel,
                "audio": None,
                "history": [],
                "target_kind": "single",
                "target": {"thought": "", "message": "", "action": {"type": "click", "x": cx, "y": cy, "label": label}},
                "step": step,
                "screen_size": [out_w, out_h],
                "bbox": [sx1, sy1, sx2, sy2],
                "element_category": category,
                "source": "groundcua",
            }
            (train if split == "train" else eval_rows).append(rec)
        processed += 1
        platforms_seen[platform] = platforms_seen.get(platform, 0) + 1
        if processed % 25 == 0:
            log(f"groundcua: images={processed} train={len(train)} eval={len(eval_rows)}")

    # Different source IDs can become byte-identical after resizing and JPEG
    # encoding. load_and_save names each file by the encoded content digest.
    # Keep the held-out sample and its IDs stable, regardless of traversal order.
    eval_images = {row["image"] for row in eval_rows}
    shared = {row["image"] for row in train} & eval_images
    overlapping_rows = sum(row["image"] in shared for row in train)
    if shared and not allow_eval_overlap:
        train = [row for row in train if row["image"] not in shared]
    near_stats: dict[str, Any] = {}
    if exclude_near_eval_mae is not None:
        near = _near_eval_images(out_dir, {row["image"] for row in train}, eval_images, exclude_near_eval_mae)
        before = Counter(row["platform"] for row in train)
        train = [row for row in train if row["image"] not in near]
        after = Counter(row["platform"] for row in train)
        near_stats = {
            "near_eval_images_removed": len(near),
            "near_eval_train_rows_removed": sum(before.values()) - len(train),
            "near_eval_by_platform": {
                name: {"kept": after[name], "removed": count - after[name]}
                for name, count in sorted(before.items())
            },
        }
        for name in sorted(before.keys() - after.keys()):
            log(f"groundcua: near-eval filter removed all {before[name]} training rows for {name}")
    meta = {
        "source": "ServiceNow/GroundCUA",
        "license": "MIT",
        "citation": "arXiv:2511.07332 (Grounding Computer Use Agents on Human Demonstrations)",
        "format": "openskydive_grounding",
        "train": len(train),
        "eval": len(eval_rows),
        "images_processed": processed,
        "images_skipped": skipped,
        "images_missing_file": skipped_no_image,
        "ambiguous_annotations_skipped": ambiguous_rows,
        "duplicate_annotations_skipped": duplicate_rows,
        "overlapping_images_found": len(shared),
        "overlapping_train_rows_found": overlapping_rows,
        "overlapping_train_rows_removed": 0 if allow_eval_overlap else overlapping_rows,
        "platforms": platforms_seen,
        "config": {
            "max_images": max_images,
            "max_elements_per_image": max_elements_per_image,
            "max_width": max_width,
            "eval_ratio": eval_ratio,
            "seed": seed,
            "unique_instructions": unique_instructions,
            "allow_eval_overlap": allow_eval_overlap,
            "platforms": sorted(platforms) if platforms else [],
        },
    }
    if exclude_near_eval_mae is not None:
        meta["config"]["exclude_near_eval_mae"] = exclude_near_eval_mae
        meta.update(near_stats)
    write_dataset(out_dir, train, eval_rows, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="Extracted GroundCUA root containing data/ and images/")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "groundcua_sample"))
    parser.add_argument("--platforms", default="", help="Comma-separated platform folder names (e.g. Blender,GIMP); empty = all")
    parser.add_argument("--max-images", type=int, default=0, help="Max screenshots to process (0 = all)")
    parser.add_argument("--max-elements-per-image", type=int, default=12)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    overlap = parser.add_mutually_exclusive_group()
    overlap.add_argument(
        "--allow-eval-overlap", action="store_true",
        help="Reproduce historical splits that kept training screenshots identical to evaluation JPEGs.",
    )
    overlap.add_argument(
        "--exclude-near-eval-mae", type=float, metavar="MAX_MAE",
        help="Also exclude train screenshots within this mean absolute error of an eval thumbnail (64x36 grayscale, 0-255).",
    )
    parser.add_argument(
        "--unique-instructions", action="store_true",
        help="Before sampling, drop instructions with multiple resized boxes on a screenshot and deduplicate identical targets.",
    )
    args = parser.parse_args(argv)
    if args.exclude_near_eval_mae is not None and not 0 <= args.exclude_near_eval_mae <= 255:
        parser.error("--exclude-near-eval-mae must be between 0 and 255")
    platforms = {p.strip().lower() for p in args.platforms.split(",") if p.strip()} or None
    meta = convert_groundcua(
        Path(args.raw_dir),
        Path(args.out),
        platforms=platforms,
        max_images=args.max_images,
        max_elements_per_image=args.max_elements_per_image,
        max_width=args.max_width,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        unique_instructions=args.unique_instructions,
        allow_eval_overlap=args.allow_eval_overlap,
        exclude_near_eval_mae=args.exclude_near_eval_mae,
    )
    print(json.dumps({k: meta[k] for k in ("train", "eval", "images_processed", "images_skipped", "images_missing_file", "platforms")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
