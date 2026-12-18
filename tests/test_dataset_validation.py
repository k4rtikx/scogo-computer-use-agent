"""Data quality checks must run before runtime coordinate clamping."""

import json
import sys
import wave

import pytest
from PIL import Image

from training.check_dataset import check_dataset, exclude_eval_tasks, validate_target


def test_eval_guard_holds_out_full_tasks_and_prefilters_before_reading_media(tmp_path):
    for name in ("eval.jpg", "copy.jpg"):
        (tmp_path / name).write_bytes(b"identical")
    (tmp_path / "other.jpg").write_bytes(b"another screen")
    row = dict(id="eval", task_id="held", task="Save", image="eval.jpg", target={"action": {"type": "done"}})
    shared = dict(row, id="dup", task_id="other", image="copy.jpg", target={"action": {"type": "wait"}})
    train = [
        dict(shared, id="earlier", image="unread.jpg", task="Go to File"),
        shared,
        dict(row, task="Different prompt", image="unread.jpg"),
        dict(shared, id="keep", task_id="different", image="other.jpg"),
        dict(shared, id="hist", task_id="history", history=["Opened Save as"]),
        dict(shared, id="chunk", task_id="chunk", target_kind="chunk"),
    ]
    assert exclude_eval_tasks(train, [row], tmp_path) == train[3:]
    assert exclude_eval_tasks(train, [], tmp_path) == train


def test_eval_guard_does_not_group_unrelated_rows_without_ids(tmp_path):
    (tmp_path / "a").write_bytes(b"image")
    row = dict(task="Save", image="a")
    other = dict(row, task="Close")
    zero = dict(other, id=0)
    assert exclude_eval_tasks([row, other, zero], [row, dict(zero, task="Go")], tmp_path) == [other]


def test_virtual_split_keeps_eval_ids_and_excludes_repeated_instructions():
    from training.generate_virtual_dataset import build_tasks

    legacy = build_tasks(allow_eval_overlap=True)
    current = build_tasks()
    held = [t for t in legacy if t["split"] == "eval"]
    assert [t for t in current if t["split"] == "eval"] == held
    held_out = {t["task"] for t in held}
    assert not held_out.intersection(t["task"] for t in current if t["split"] == "train")
    assert len(legacy) - len(current) == 4
    assert current == [t for t in legacy if t["split"] == "eval" or t["task"] not in held_out]


def test_virtual_generation_without_tts_keeps_unrelated_files(tmp_path, monkeypatch):
    from training import generate_virtual_dataset as gen

    marker = tmp_path / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    tasks = gen.build_tasks()[:2]
    assert any(t["modality"] == "audio" for t in tasks)
    monkeypatch.setattr(gen, "build_tasks", lambda **kw: tasks)
    monkeypatch.setattr(gen, "synthesize_speech", lambda jobs: False)
    monkeypatch.setattr(sys, "argv", ["generate_virtual_dataset", "--out", str(tmp_path)])
    assert gen.main() == 0
    assert marker.read_text(encoding="utf-8") == "keep"
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and all(r["modality"] == "text" and not r["audio"] for r in rows)


@pytest.mark.parametrize("bad", [
    {"type": "click", "x": 320, "y": 1, "label": "OK"},
    {"type": "double_click", "x": 2, "y": 3, "label": "  "},
    {"type": "right_click", "x": -1, "y": 20, "label": "File"},
    {"type": "scroll", "x": 1, "y": -3, "amount": 2},
    {"type": "drag", "x": 1, "y": 2, "end_x": 3, "end_y": 200},
    {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4, "path": [[1, 2], [320, 2]]},
    {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4, "path": [[1, 2], [3]]},
    {"type": "annotate", "shape": "arrow", "x": 1, "y": 2, "to_x": -1, "to_y": 4},
])
def test_dataset_rejects_bad_targets_in_single_and_batched_records(bad):
    valid = {"type": "click", "x": 319, "y": 199, "label": "OK"}
    assert not validate_target({"action": valid}, 320, 200)
    assert validate_target({"action": bad}, 320, 200)
    assert validate_target({"actions": [valid, bad]}, 320, 200)


def test_strict_check_detects_identical_inputs_even_with_different_ids_and_actions(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "one.jpg")
    (tmp_path / "two.jpg").write_bytes((tmp_path / "one.jpg").read_bytes())
    train = dict(id="a", task="Read", image="one.jpg", target={"action": {"type": "done"}})
    evaluation = dict(train, id="b", image="two.jpg", target={"action": {"type": "wait"}})
    (tmp_path / "train.jsonl").write_text(json.dumps(train), encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text(json.dumps(evaluation), encoding="utf-8")
    report, errors = check_dataset(tmp_path)
    assert not errors and report["input_overlap"] == 1
    assert "input overlap" in check_dataset(tmp_path, strict_splits=True)[1][0]
    evaluation["history"] = ["Different context"]
    (tmp_path / "eval.jsonl").write_text(json.dumps(evaluation), encoding="utf-8")
    assert not check_dataset(tmp_path, strict_splits=True)[1]


def test_dataset_checks_later_media_and_reports_bad_rows(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "ok.jpg")
    with wave.open(str(tmp_path / "ok.wav"), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(b"\x00\x00" * 16)
    (tmp_path / "bad.jpg").write_bytes(b"bad")
    (tmp_path / "bad.wav").write_bytes(b"bad")
    record = dict(id="ok", task="Finish", screen_size=[32, 24], image="ok.jpg",
                  audio="ok.wav", target={"action": {"type": "done"}})
    rows = [record, dict(record, id="later", image="bad.jpg", audio="bad.wav"),
            dict(record, id="prev", prev_image="bad.jpg"),
            dict(record, id="badsize", screen_size=[32]),
            dict(record, id="badtarget", target=["bad"])]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{bad\nnull\n", encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text("", encoding="utf-8")
    report, errors = check_dataset(tmp_path)
    assert report["train"]["records"] == len(rows)
    for reason in ("later: bad image", "later: bad wav", "prev: bad prev_image", "badsize: ", "badtarget: ", "line 6", "line 7"):
        assert any(reason in err for err in errors), errors
