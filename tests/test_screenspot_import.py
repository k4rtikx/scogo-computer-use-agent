"""Tests for the ScreenSpot v2 -> OpenSkydive grounding dataset importer."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import import_screenspot  # noqa: E402
from check_dataset import check_dataset  # noqa: E402
from training.eval_real_l2 import click_metrics  # noqa: E402
from training.omni_common import canonical_grounding_record  # noqa: E402


def test_convert_screenspot_annotations_dir_and_zip(tmp_path):
    img_dir = tmp_path / "raw"
    img_dir.mkdir()
    Image.new("RGB", (1600, 900), (30, 60, 90)).save(img_dir / "desk.png")
    Image.new("RGB", (800, 600), (90, 60, 30)).save(img_dir / "web.png")
    # Second image inside a zip archive
    zip_path = tmp_path / "imgs.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        buf = tmp_path / "mobile.png"
        Image.new("RGB", (600, 1200), (10, 120, 80)).save(buf)
        zf.write(buf, "mobile.png")
    annotations = [
        {"img_filename": "desk.png", "bbox": [800, 0, 40, 20], "instruction": "close this window", "data_type": "icon", "data_source": "windows"},
        {"img_filename": "desk.png", "bbox": [100, 200, 80, 40], "instruction": "open settings", "data_type": "text", "data_source": "windows"},
        {"img_filename": "web.png", "bbox": [50, 50, 100, 30], "instruction": "sign in to the site", "data_type": "text", "data_source": "web"},
        {"img_filename": "mobile.png", "bbox": [100, 300, 120, 60], "instruction": "open the menu", "data_type": "icon", "data_source": "android"},
        {"img_filename": "missing.png", "bbox": [0, 0, 10, 10], "instruction": "missing image", "data_type": "icon", "data_source": "windows"},
        {"img_filename": "desk.png", "bbox": [0, 0, -5, 10], "instruction": "bad bbox", "data_type": "icon", "data_source": "windows"},
        {"img_filename": "desk.png", "bbox": [10, 0, float("nan"), 10], "instruction": "not finite"},
        {"img_filename": "desk.png", "bbox": [1800, 20, 50, 10], "instruction": "fully clipped"},
    ]
    ann_path = tmp_path / "screenspot_test.json"
    ann_path.write_text(json.dumps(annotations), encoding="utf-8")
    out = tmp_path / "out"
    meta = import_screenspot.convert([ann_path], [str(img_dir), str(zip_path)], out, eval_ratio=0.0, max_width=1280)
    assert meta["records"] == 4
    assert meta["train_records"] == 4 and meta["eval_records"] == 0
    assert meta["skipped"].get("missing_image") == 1
    assert meta["skipped"].get("bad_bbox") == 3
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    first = rows[0]
    # Original 1600x900 resized to 1280x720: click center scales by 0.8 -> (656, 8)
    assert first["screen_size"] == [1280, 720]
    assert first["target"]["action"]["type"] == "click"
    assert abs(first["target"]["action"]["x"] - 656) <= 1
    assert abs(first["target"]["action"]["y"] - 8) <= 2
    assert first["target"]["action"]["label"] == "close this window"
    assert first["bbox"] == [640, 0, 672, 16]
    assert meta["bbox_format"] == "xyxy"
    for row in rows:
        assert row["bbox_format"] == "xyxy"
        assert canonical_grounding_record(row) is row
        action = row["target"]["action"]
        assert click_metrics(action, action, bbox=row["bbox"], bbox_margin=0)["bbox_hit"]
    assert all(r["source"] == "screenspot_v2" for r in rows)
    _, errors = check_dataset(out)
    assert errors == []


def test_screenspot_legacy_boxes_are_converted_exactly_once():
    # A box close to the origin also looks like a valid xyxy rectangle.
    old = {"source": "screenspot_v2", "bbox": [20, 10, 40, 20]}
    converted = canonical_grounding_record(old)
    assert converted["bbox"] == [20, 10, 60, 30]
    assert old["bbox"] == [20, 10, 40, 20]
    assert canonical_grounding_record(converted) is converted
    assert canonical_grounding_record({**old, "source": "groundcua"})["bbox"] == old["bbox"]
    assert canonical_grounding_record({**old, "bbox_format": "xyxy"})["bbox"] == old["bbox"]


def test_screenspot_split_disjoint_by_task_id(tmp_path):
    img = tmp_path / "raw"
    img.mkdir()
    Image.new("RGB", (1000, 700), (20, 30, 40)).save(img / "a.png")
    ann = [{"img_filename": "a.png", "bbox": [10 + i * 5, 20, 30, 25], "instruction": f"task {i % 7}", "data_type": "icon", "data_source": "windows"} for i in range(30)]
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")
    out = tmp_path / "out"
    meta = import_screenspot.convert([ann_path], [str(img)], out, eval_ratio=0.3)
    train_ids = {json.loads(l)["task_id"] for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    eval_ids = {json.loads(l)["task_id"] for l in (out / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert train_ids.isdisjoint(eval_ids)
    assert meta["records"] == 30
    _, errors = check_dataset(out)
    assert errors == []
