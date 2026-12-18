"""Tests for real/grounding evaluation metrics."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_real_l2  # noqa: E402


def test_click_metrics_tolerance_and_bbox():
    target = {"type": "click", "x": 100, "y": 100, "label": "Save"}
    inside = eval_real_l2.click_metrics({"type": "click", "x": 110, "y": 95}, target, bbox=[90, 85, 130, 120], tolerance_px=24)
    assert inside == {"click_parsed": True, "hit_tol": True, "bbox_hit": True}
    far = eval_real_l2.click_metrics({"type": "click", "x": 300, "y": 300}, target, bbox=[90, 85, 130, 120], tolerance_px=24)
    assert far["hit_tol"] is False and far["bbox_hit"] is False
    wrong_type = eval_real_l2.click_metrics({"type": "type", "text": "x"}, target, tolerance_px=24)
    assert wrong_type["click_parsed"] is False


def test_norm_action_comparison_ignores_label():
    assert eval_real_l2.norm({"type": "click", "x": 10.4, "y": 20, "label": "A"}) == eval_real_l2.norm(
        {"type": "click", "x": 10, "y": 20, "label": "B"}
    )


def test_exact_match_includes_drag_and_annotation_endpoints():
    for kind in ("drag", "annotate"):
        target = dict(type=kind, x=1, y=2, to_x=3, to_y=4)
        assert eval_real_l2.norm(target) != eval_real_l2.norm(dict(target, to_y=90))


@pytest.mark.parametrize("fmt,reply", [
    ("json", '{"action":{"type":"click","x":640,"y":400,"label":"Save"}}'),
    ("compact", "click 640 400 Save"),
])
def test_real_eval_counts_misses_and_maps_model_coordinates(tmp_path, fmt, reply):
    Image.new("RGB", (2560, 1600)).save(tmp_path / "frame.jpg")
    target = {"type": "click", "x": 1280, "y": 800, "label": "Save"}
    base = dict(image="frame.jpg", task="Click Save", bbox=[1270, 790, 1290, 810], target={"action": target})
    rows = [dict(base, id="valid"), dict(base, id="broken"),
            dict(base, id="outside", bbox=[2555, 0, 2559, 8], target={"action": dict(target, x=2559, y=0)}),
            dict(base, id="other", target={"action": {"type": "type", "text": "hello"}})]
    outside = "click 50000 0 Invalid" if fmt == "compact" else '{"action":{"type":"click","x":50000,"y":0}}'
    replies = iter([reply, "invalid", outside, "invalid"])

    class Provider:
        async def stream_raw(self, ctx):
            assert ctx.screen_size == (2560, 1600)
            yield next(replies)

    output = tmp_path / "metrics.json"
    args = SimpleNamespace(format=fmt, model="test", base_url="local", out=str(output),
                           tolerance_px=0, bbox_margin=0, max_samples=1, drop_prev_image=False)
    assert asyncio.run(eval_real_l2._evaluate(args, Provider(), tmp_path, rows)) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["records"] == 4 and result["parsed"] == 1 and result["exact"] == 1
    assert result["click_records"] == result["grounding_records"] == 3
    assert result["click_hit_rate"] == result["grounding_bbox_hit_rate"] == 0.3333
    assert result["nonclick_records"] == 1 and result["nonclick_exact_rate"] == 0
    assert len(result["samples"]) == 1 and result["samples"][0]["pred_action"] == target
    assert result["samples_truncated"]
    assert result["grounding_no_valid_click"] == 2 and result["grounding_click_outside_bbox"] == 0
    assert result["samples"][0]["model_frame_size"] == [1280, 800]
    assert result["samples"][0]["screen_size"] == [2560, 1600]
    assert result["click_error_p50_px"] == result["samples"][0]["click_error_px"] == 0


def test_click_diagnostics_include_unsaved_predictions(tmp_path):
    Image.new("RGB", (320, 200)).save(tmp_path / "frame.jpg")
    target = {"type": "click", "x": 100, "y": 100, "label": "Open"}
    base = dict(image="frame.jpg", task="Open", bbox=[90, 90, 110, 110], target={"action": target})
    responses = iter(["click 100 100 Open", "click 160 180 Open", "done", "invalid"])

    class Provider:
        async def stream_raw(self, ctx):
            yield next(responses)

    output = tmp_path / "metrics.json"
    args = SimpleNamespace(format="compact", model="test", base_url="local", out=str(output),
                           tolerance_px=24, bbox_margin=4, max_samples=0, drop_prev_image=False)
    rows = [dict(base, id=str(i)) for i in range(4)]
    asyncio.run(eval_real_l2._evaluate(args, Provider(), tmp_path, rows))
    result = json.loads(output.read_text(encoding="utf-8"))
    assert not result["samples"] and result["samples_truncated"]
    assert result["grounding_no_valid_click"] == 2
    assert result["grounding_click_outside_bbox"] == result["grounding_bbox_hit"] == 1
    assert result["click_error_p50_px"] == 50 and result["click_error_p95_px"] == 100
