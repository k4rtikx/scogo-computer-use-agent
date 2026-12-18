"""Tests for the self-built synthetic multi-scenario UI dataset generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import generate_synthetic_ui_dataset as gen  # noqa: E402
from check_dataset import check_dataset  # noqa: E402


def test_synthetic_ui_generator_small_dataset(tmp_path):
    out = tmp_path / "syn"
    meta = gen.build_dataset(
        out,
        variants=2,
        langs=("en",),
        themes=["dark", "light"],
        resolutions=[(1280, 800), (1024, 768)],
        categories=["settings", "dialog", "maps"],
        with_chunks=True,
        with_prev_frame=True,
        seed=3,
    )
    assert meta["scenarios"] == ["settings", "dialog", "maps"]
    assert meta["train_records"] > 0 and meta["eval_records"] > 0
    report, errors = check_dataset(out)
    assert errors == [], errors
    assert report["task_id_overlap"] == []
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(r["target_kind"] == "chunk" for r in rows)
    assert any(r["step"] > 1 and r.get("prev_image") for r in rows)
    action_types = set()
    for rec in rows:
        if rec["target_kind"] == "chunk":
            actions = rec["target"]["actions"]
        else:
            actions = [rec["target"]["action"]]
        for action in actions:
            action_types.add(action.get("type"))
            if action.get("type") in {"click", "double_click", "right_click"}:
                assert action.get("label")
                assert 0 <= action["x"] < rec["screen_size"][0]
                assert 0 <= action["y"] < rec["screen_size"][1]
    assert "click" in action_types and "done" in action_types
    meta_file = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta_file["source"] == "synthetic_ui"
    assert meta_file["unique_images"] == report["image_files"]


def test_synthetic_ui_bilingual_and_resolution_variety(tmp_path):
    out = tmp_path / "syn2"
    meta = gen.build_dataset(
        out,
        variants=1,
        langs=("en", "zh"),
        themes=["ocean"],
        resolutions=[(1280, 720), (1600, 900)],
        categories=["browser", "terminal"],
        seed=11,
    )
    rows = []
    for split in ("train", "eval"):
        rows.extend(json.loads(l) for l in (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    assert {r["lang"] for r in rows} == {"en", "zh"}
    assert {(r["screen_size"][0], r["screen_size"][1]) for r in rows} >= {(1280, 720)}
    assert any((r["target"].get("action") or {}).get("type") == "type" for r in rows)
    _, errors = check_dataset(out)
    assert errors == []
