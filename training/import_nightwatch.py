"""Import NightWatch-Data decision points and derive wait/continue/cancel labels.

NightWatch-Data (https://huggingface.co/datasets/nullptr04/NightWatch-Data,
Apache-2.0) powers the NightWatch-0.8B watcher (arXiv:2611.28947). Each example
is one decision point of a computer-use agent:

    {"id": ..., "split": "train"|"val", "task": ..., "domain": ...,
     "checkpoint": "reasoning"|"pre_exec"|"post_exec", "state": "...",
     "images": ["images/...jpg", ...],
     "questions": [[name, question], ...],
     "labels": {question: answer}, "soft": {question: [P(no), P(yes)]},
     "label_source": {...}, "meta": {...}}

Images live in tar shards under ``desktop/images-*.tar``; extract them inside
the folder to restore the relative paths (or pass ``--extract-images`` here).

This converter streams the JSONL, copies/resizes referenced images (optional),
maps each row to an OpenSkydive watcher record, and derives an explicit
``decision`` (wait / continue / cancel + intervention wait/wake/interrupt/void)
using the NightWatch-style policy in ``openskydive.streaming.watcher_decision``.
The output is ``train.jsonl`` / ``eval.jsonl`` / ``meta.json`` consumed by a
watcher model fine-tune (e.g. NightWatch-0.8B / 0.5-1B fast UI-check slot).

Examples:
    python training/import_nightwatch.py --extract-images \
        --raw-dir training/data/nightwatch_raw/desktop \
        --out training/data/nightwatch_sample --copy-images --max-train 200 --max-eval 80
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tarfile
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cua_import_utils import log, save_pil_jpeg, write_dataset  # noqa: E402
from openskydive.streaming import watcher_decision  # noqa: E402


def extract_image_tars(raw_dir: Path) -> int:
    """Safely extract images-*.tar shards inside raw_dir; returns files extracted."""
    count = 0
    for tar_path in sorted(raw_dir.glob("images-*.tar")):
        with tarfile.open(tar_path) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.replace("\\", "/")
                parts = Path(name).parts
                if name.startswith("/") or ".." in parts:
                    continue
                target = raw_dir / name
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as dst:
                    dst.write(src.read())
                count += 1
        log(f"extracted {tar_path.name} -> {count} files total")
    return count


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def convert_nightwatch(
    raw_dir: Path,
    out_dir: Path,
    *,
    jsonl: Path | None = None,
    copy_images: bool = False,
    max_train: int = 0,
    max_eval: int = 0,
    image_max_width: int = 1280,
    extract_images: bool = False,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if jsonl is None:
        # Accept either the split folder itself (desktop/) or the dataset root.
        for sub in (Path(""), Path("desktop"), Path("settledness"), Path("synthweb")):
            folder = raw_dir / sub
            for name in ("examples.jsonl", "examples_nosettled.jsonl"):
                cand = folder / name
                if cand.exists():
                    jsonl = cand
                    raw_dir = folder
                    break
            if jsonl is not None:
                break
    else:
        jsonl = Path(jsonl)
        if not jsonl.is_absolute():
            jsonl = raw_dir / jsonl if not jsonl.exists() else jsonl
        if jsonl.parent.exists() and (jsonl.parent / "images").exists():
            raw_dir = jsonl.parent
    if jsonl is None or not Path(jsonl).exists():
        raise FileNotFoundError(f"NightWatch examples.jsonl not found under {raw_dir}; pass --jsonl")
    jsonl = Path(jsonl)
    if extract_images:
        extract_image_tars(raw_dir)

    train: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    decisions: collections.Counter = collections.Counter()
    interventions: collections.Counter = collections.Counter()
    checkpoints: collections.Counter = collections.Counter()
    domains: collections.Counter = collections.Counter()
    img_cache: dict[str, str] = {}
    img_map: dict[str, tuple[str, int, int] | None] = {}
    missing_images = 0
    skipped_invalid = 0
    seen = 0

    for row in _iter_jsonl(jsonl):
        seen += 1
        raw_split = str(row.get("split") or "train").lower()
        split = "train" if raw_split == "train" else "eval"
        if split == "train" and max_train and len(train) >= max_train:
            continue
        if split == "eval" and max_eval and len(eval_rows) >= max_eval:
            continue
        soft = row.get("soft") if isinstance(row.get("soft"), dict) else {}
        labels = row.get("labels") if isinstance(row.get("labels"), dict) else {}
        probs = soft or labels
        if not probs:
            skipped_invalid += 1
            continue
        decision = watcher_decision(probs)
        decisions[decision["decision"]] += 1
        interventions[decision["intervention"]] += 1
        checkpoints[str(row.get("checkpoint") or "?")] += 1
        domains[str(row.get("domain") or "?")] += 1

        orig_images = [str(p) for p in (row.get("images") or []) if isinstance(p, str)]
        images_out: list[str] = []
        for rel in orig_images:
            if not copy_images:
                images_out.append(rel)
                continue
            if rel not in img_map:
                src = raw_dir / rel
                if not src.exists():
                    # examples occasionally use an absolute/relative path without the images/ prefix
                    alt = raw_dir / "images" / Path(rel).name
                    src = alt if alt.exists() else src
                result = None
                if src.exists():
                    try:
                        with Image.open(src) as im:
                            result = save_pil_jpeg(im, out_dir, img_cache, max_width=image_max_width)
                    except Exception:  # noqa: BLE001
                        result = None
                img_map[rel] = result
            result = img_map[rel]
            if result is None:
                missing_images += 1
                images_out.append(rel)
            else:
                images_out.append(result[0])
        if not images_out:
            skipped_invalid += 1
            continue

        rec: dict[str, Any] = {
            "id": str(row.get("id") or f"nightwatch_{seen}"),
            "task_id": str(row.get("task") or row.get("id") or f"nightwatch_{seen}"),
            "split": split,
            "original_split": raw_split,
            "category": "nightwatch",
            "platform": str(row.get("domain") or ""),
            "domain": str(row.get("domain") or ""),
            "lang": "en",
            "modality": "text",
            "checkpoint": str(row.get("checkpoint") or ""),
            "state": str(row.get("state") or ""),
            "task": str(row.get("state") or ""),
            "instruction": str(row.get("state") or ""),
            "image": images_out[0],
            "images": images_out,
            "questions": row.get("questions") or [],
            "labels": labels,
            "soft": soft,
            "label_source": row.get("label_source") or {},
            "meta": row.get("meta") or {},
            "history": [],
            "target_kind": "decision",
            "decision": decision,
            "source": "nightwatch",
        }
        (train if split == "train" else eval_rows).append(rec)

    meta = {
        "source": "nullptr04/NightWatch-Data",
        "license": "Apache-2.0",
        "citation": "NightWatch: Don't Sleep, Keep Watch: Proactive Perception for Computer-Use Agents (arXiv:2611.28947)",
        "format": "openskydive_watcher_decision",
        "jsonl": str(jsonl),
        "image_root": str(raw_dir),
        "images_copied": bool(copy_images),
        "train": len(train),
        "eval": len(eval_rows),
        "rows_seen": seen,
        "skipped": skipped_invalid,
        "missing_images": missing_images,
        "decisions": dict(decisions),
        "interventions": dict(interventions),
        "checkpoints": dict(checkpoints),
        "domains": dict(domains),
        "policy": "wait/continue/cancel via openskydive.streaming.watcher_decision",
    }
    write_dataset(out_dir, train, eval_rows, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="NightWatch desktop/ or settledness/ or synthweb/ folder")
    parser.add_argument("--jsonl", default=None, help="Override examples JSONL path")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "nightwatch_sample"))
    parser.add_argument("--extract-images", action="store_true", help="Safely extract images-*.tar shards inside --raw-dir")
    parser.add_argument("--copy-images", action="store_true", help="Copy/resize referenced images to out/images (JPEG)")
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-eval", type=int, default=0)
    parser.add_argument("--image-max-width", type=int, default=1280)
    args = parser.parse_args(argv)
    meta = convert_nightwatch(
        Path(args.raw_dir),
        Path(args.out),
        jsonl=Path(args.jsonl) if args.jsonl else None,
        copy_images=args.copy_images,
        max_train=args.max_train,
        max_eval=args.max_eval,
        image_max_width=args.image_max_width,
        extract_images=args.extract_images,
    )
    print(json.dumps({k: meta[k] for k in ("train", "eval", "rows_seen", "skipped", "missing_images", "decisions", "interventions")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
