"""Convert ScreenSpot v2 annotations (desktop/web/mobile) into click-grounding JSONL.

When given ScreenSpot v2 JSON files and the official image archive/directory, writes
an OpenSkydive dataset directory (``train.jsonl`` / ``eval.jsonl`` / ``images/`` /
``meta.json``) compatible with ``training/check_dataset.py`` and ``build_mix.py``:

    python training/import_screenspot.py \
      --annotations screenspot_desktop_v2.json screenspot_web_v2.json screenspot_mobile_v2.json \
      --images screenspotv2_image.zip \
      --out training/data/screenspot_sample --max-records 200

ScreenSpot v2 (OS-Copilot/ScreenSpot-v2, Apache-2.0) annotations are JSON lists of
``{"img_filename", "bbox": [x, y, w, h], "instruction", "data_type", "data_source"}``.
The output stores scaled pixel corners [left, top, right, bottom] (xyxy).
Images may live in a directory (searched by basename/relative path) or inside a zip.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.actions import normalize_action  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


class ImageSource:
    """Resolve image names from directories and/or zip archives."""

    def __init__(self, paths: Iterable[str]) -> None:
        self.dirs: list[Path] = []
        self.zips: list[zipfile.ZipFile] = []
        self._zip_index: dict[str, tuple[zipfile.ZipFile, str]] = {}
        for raw in paths:
            p = Path(raw)
            if p.is_dir():
                self.dirs.append(p)
            elif p.is_file() and p.suffix.lower() == ".zip":
                zf = zipfile.ZipFile(p)
                self.zips.append(zf)
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = info.filename.replace("\\", "/")
                    self._zip_index.setdefault(name, (zf, info.filename))
                    self._zip_index.setdefault(name.rsplit("/", 1)[-1], (zf, info.filename))
            elif p.is_file():
                raise SystemExit(f"--images path is neither a directory nor a zip: {p}")
            else:
                raise SystemExit(f"--images path not found: {p}")

    def close(self) -> None:
        for zf in self.zips:
            try:
                zf.close()
            except Exception:  # noqa: BLE001
                pass

    def read_bytes(self, filename: str) -> bytes | None:
        name = str(filename).replace("\\", "/").lstrip("/")
        for directory in self.dirs:
            for cand in (directory / name, directory / name.rsplit("/", 1)[-1]):
                if cand.is_file():
                    return cand.read_bytes()
        hit = self._zip_index.get(name) or self._zip_index.get(name.rsplit("/", 1)[-1])
        if hit is not None:
            zf, member = hit
            try:
                return zf.read(member)
            except Exception:  # noqa: BLE001
                return None
        return None


def _task_id(instruction: str, source: str) -> str:
    raw = f"{source}|{instruction}".encode("utf-8", errors="replace")
    return "screenspot_" + hashlib.sha1(raw).hexdigest()[:12]


def _split_for(task_id: str, eval_ratio: float) -> str:
    h = int(hashlib.sha1(task_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_ratio else "train"


def convert(
    annotations: list[str | Path],
    images: list[str],
    out_dir: str | Path,
    *,
    max_records: int = 0,
    max_width: int = 1280,
    eval_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    src = ImageSource(images)
    rows: list[dict[str, Any]] = []
    for ann_path in annotations:
        data = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("data") or data.get("annotations") or []
        if not isinstance(data, list):
            raise SystemExit(f"unexpected annotation format in {ann_path}")
        for item in data:
            if isinstance(item, dict):
                item = dict(item)
                item.setdefault("annotation_file", Path(ann_path).name)
                rows.append(item)
    if max_records:
        rows = rows[:max_records]

    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
    image_cache: dict[str, tuple[str, tuple[int, int]]] = {}
    skipped: collections.Counter = collections.Counter()
    skipped_examples: list[dict[str, Any]] = []
    processed = 0
    unique_images: set[str] = set()
    for idx, row in enumerate(rows):
        instruction = str(row.get("instruction") or row.get("task") or "").strip()
        filename = str(row.get("img_filename") or row.get("image") or row.get("image_path") or "").strip()
        bbox = row.get("bbox")
        if not instruction or not filename or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            skipped["invalid_row"] += 1
            if len(skipped_examples) < 8:
                skipped_examples.append({"index": idx, "reason": "invalid_row", "row": {k: row.get(k) for k in ("img_filename", "instruction")}})
            continue
        try:
            bx, by, bw, bh = (float(v) for v in bbox)
        except (TypeError, ValueError, OverflowError):
            skipped["bad_bbox"] += 1
            continue
        if bw <= 0 or bh <= 0 or not all(math.isfinite(v) for v in (bx, by, bx + bw, by + bh)):
            skipped["bad_bbox"] += 1
            continue
        raw = src.read_bytes(filename)
        if raw is None:
            skipped["missing_image"] += 1
            if len(skipped_examples) < 8:
                skipped_examples.append({"index": idx, "reason": "missing_image", "image": filename})
            continue
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                ow, oh = im.size
                if max_width and ow > max_width:
                    nh = max(1, int(round(oh * max_width / float(ow))))
                    im = im.resize((max_width, nh), Image.LANCZOS)
                out_w, out_h = im.size
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=88)
        except Exception:  # noqa: BLE001
            skipped["unreadable_image"] += 1
            continue
        jpeg = buf.getvalue()
        digest = hashlib.sha1(jpeg).hexdigest()[:16]
        rel = f"images/{digest}.jpg"
        if digest not in image_cache:
            (out / rel).write_bytes(jpeg)
            image_cache[digest] = (rel, (out_w, out_h))
        rel, (w, h) = image_cache[digest]
        unique_images.add(rel)
        # bbox is in original pixel coordinates; scale to the output image.
        sx, sy = w / float(ow), h / float(oh)
        x0, y0 = bx * sx, by * sy
        x1, y1 = (bx + bw) * sx, (by + bh) * sy
        x0, x1 = sorted((max(0.0, min(w - 1.0, x0)), max(0.0, min(w - 1.0, x1))))
        y0, y1 = sorted((max(0.0, min(h - 1.0, y0)), max(0.0, min(h - 1.0, y1))))
        corners = [round(v, 2) for v in (x0, y0, x1, y1)]
        if corners[2] <= corners[0] or corners[3] <= corners[1]:
            skipped["bad_bbox"] += 1
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        label = instruction if len(instruction) <= 90 else instruction[:87] + "..."
        try:
            action = normalize_action({"type": "click", "x": cx, "y": cy, "label": label}, width=w, height=h)
        except Exception:  # noqa: BLE001
            skipped["invalid_action"] += 1
            continue
        source = str(row.get("data_source") or "desktop")
        task_id = _task_id(instruction, source)
        split = _split_for(task_id, eval_ratio)
        rec = {
            "id": f"screenspot_{idx:05d}",
            "task_id": task_id,
            "split": split,
            "category": "grounding",
            "platform": source,
            "element_type": row.get("data_type"),
            "lang": "en",
            "modality": "text",
            "task": instruction,
            "instruction": instruction,
            "image": rel,
            "audio": None,
            "history": [],
            "target_kind": "single",
            "target": {"thought": "", "message": "", "action": action.to_dict()},
            "step": 1,
            "screen_size": [w, h],
            "bbox": corners,
            "bbox_format": "xyxy",
            "source": "screenspot_v2",
            "source_file": row.get("annotation_file"),
        }
        split_rows[split].append(rec)
        processed += 1
    for split, items in split_rows.items():
        (out / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in items) + ("\n" if items else ""), encoding="utf-8"
        )
    meta = {
        "name": "openskydive-screenspot-v2",
        "source": "OS-Copilot/ScreenSpot-v2 (Apache-2.0)",
        "bbox_format": "xyxy",
        "annotations": [str(p) for p in annotations],
        "images": list(images),
        "max_records": max_records,
        "max_width": max_width,
        "eval_ratio": eval_ratio,
        "seed": seed,
        "records": processed,
        "train_records": len(split_rows["train"]),
        "eval_records": len(split_rows["eval"]),
        "unique_images": len(unique_images),
        "skipped": dict(skipped),
        "skipped_examples": skipped_examples,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    src.close()
    log(json.dumps({k: meta[k] for k in ("records", "train_records", "eval_records", "unique_images", "skipped")}, ensure_ascii=False))
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", nargs="+", required=True, help="ScreenSpot v2 JSON annotation file(s)")
    parser.add_argument("--images", nargs="+", required=True, help="Directories and/or zip archives containing screenshots")
    parser.add_argument("--out", default=str(REPO_ROOT / "training" / "data" / "screenspot_sample"))
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    meta = convert(
        args.annotations,
        args.images,
        args.out,
        max_records=args.max_records,
        max_width=args.max_width,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    return 0 if meta["records"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
