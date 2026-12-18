from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from training import eval_holo


class FakeLocator:
    last_decoder = "graph"
    last_prefill_graph = True

    def __init__(self):
        self.targets = []
        self.points = iter([(0, 0), (915, 17), (915, 17), None])

    def locate(self, image, target):
        assert image.size == (1280, 675)
        self.targets.append(target)
        return next(self.points)


def sample(root: Path):
    Image.new("RGB", (1280, 675)).save(root / "ui.png")
    return {
        "id": "first", "source": "groundcua", "task": "Click the minimize button.",
        "target": {"action": {"label": "secret", "x": 0, "y": 0}},
        "bbox": [1162, 5, 1182, 15], "screen_size": [1280, 675], "image": "ui.png",
    }


@pytest.mark.parametrize("option", ["--offload-embeddings", "--prefill-graph"])
def test_graph_options_cannot_be_combined_with_generate(tmp_path, option):
    with pytest.raises(SystemExit) as exc:
        eval_holo.main([
            "--model", str(tmp_path), "--data", str(tmp_path), "--eval-file", "unused",
            "--no-graph", option,
        ])
    assert exc.value.code == 2


def test_holo_eval_replays_the_prompt_without_labels_and_keeps_misses(tmp_path, monkeypatch):
    rec = sample(tmp_path)
    # ScreenSpot-v2 used xywh before explicit bbox_format was introduced.
    second = dict(rec, id="second", source="screenspot_v2", task="Click me.", bbox=[1174, 7, 8, 10])
    third = dict(rec, id="third", bbox=[0, 0, 1279, 674])
    clock = iter([0, 3, 3, 3.25, 4, 4.125, 5, 6])
    monkeypatch.setattr(eval_holo.time, "perf_counter", lambda: next(clock))
    locator = FakeLocator()
    result = eval_holo.evaluate(locator, tmp_path, [rec, second, third], 250)
    assert locator.targets == ["the minimize button"] * 2 + ["Click me.", "the minimize button"]
    assert result["records"] == 3 and result["images"] == 1
    assert result["decoder_counts"] == {"graph": 3}
    assert result["prefill_graph_records"] == 3
    assert result["samples"][0]["prefill_graph"]
    assert result["valid_points"] == 2
    assert result["samples"][0]["pred_point_px"] == (1171, 11)
    assert result["samples"][1]["box_px"] == [1174, 7, 1182, 17]
    assert result["strict_bbox_hit"] == 1 and result["bbox_hit"] == 2
    assert result["strict_within_budget_rate"] == pytest.approx(1 / 3)
    assert result["cold_ms"] == 3000 and result["p50_ms"] == 250 and result["p95_ms"] == 1000


@pytest.mark.parametrize("invalid,reason", [
    ({"bbox": [0, 0, 1300, 950]}, "bounding box"),
    ({"bbox": [0, 0, float("nan"), 5]}, "bounding box"),
    ({"image": "../outside.png"}, "inside"),
    ({"task": ""}, "target"),
    ({"screen_size": [800, 600]}, "screen_size"),
])
def test_holo_eval_rejects_bad_data_before_loading(tmp_path, invalid, reason):
    locator = FakeLocator()
    with pytest.raises(ValueError, match=reason):
        eval_holo.evaluate(locator, tmp_path, [{**sample(tmp_path), **invalid}], 250)
    assert locator.targets == []


def test_holo_eval_prevents_duplicate_or_empty_evaluations_and_overwrites(tmp_path):
    rec = sample(tmp_path)
    for rows, budget in [([], 500), ([rec], float("nan")), ([rec, rec], 500)]:
        with pytest.raises(ValueError):
            eval_holo.evaluate(FakeLocator(), tmp_path, rows, budget)
    source = tmp_path / "eval.jsonl"
    source.write_text("unchanged")
    with pytest.raises(SystemExit):
        eval_holo.main(["--data", str(tmp_path), "--model", "test", "--eval-file", str(source), "--out", str(source)])
    assert source.read_text() == "unchanged"
