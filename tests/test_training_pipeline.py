"""Lightweight offline tests for the dataset import + teacher distillation pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import distill_teacher  # noqa: E402
import import_public_dataset  # noqa: E402
from omni_common import build_messages, without_grounding_label  # noqa: E402
from openskydive.actions import ActionError  # noqa: E402

FAKE_TEACHER = r'''
import json, pathlib, re, sys

prompt = sys.argv[-1]
assert "Type hello" in prompt, prompt
assert "- clicked box" in prompt, prompt
match = re.search(r"Screenshot \(absolute path\): (.+)", prompt)
assert match, prompt
image = pathlib.Path(match.group(1).strip())
assert image.is_absolute() and image.exists(), image
print("teacher log: inspecting screenshot")
print(json.dumps({"status": "ok"}))
print(json.dumps({
    "thought": "fake teacher thought",
    "message": "",
    "action": {"type": "type", "text": "hello"},
}))
'''


def test_grounding_ablation_changes_only_boxed_compact_answers(tmp_path):
    click = dict(type="click", x=50, y=40, label="Save")
    row = dict(task="Click Save", image="screen.jpg", bbox=[40, 30, 60, 50], target={"action": click})
    before = build_messages(row, tmp_path, compact=True)
    after = build_messages(without_grounding_label(row), tmp_path, compact=True)
    assert before[:-1] == after[:-1]
    assert before[-1]["content"][0]["text"] == "click 50 40 Save"
    assert after[-1]["content"][0]["text"] == "click 50 40"
    assert row["target"]["action"]["label"] == "Save"
    for other in (dict(row, bbox=None), dict(row, target_kind="chunk", target={"actions": [click, click]}),
                  dict(row, target={"action": {"type": "type", "text": "Save"}})):
        assert without_grounding_label(other) is other


def test_import_public_dataset_self_test(capsys):
    assert import_public_dataset.self_test() == 0
    assert "self-test OK" in capsys.readouterr().out


def test_normalize_public_action_common_shapes():
    click = import_public_dataset.normalize_public_action({"action": "click", "x": 800, "y": 450}, 1600, 900)
    assert click["type"] == "click"
    assert (click["x"], click["y"]) == (800, 450)
    assert click["label"] == "ui element"

    coords = import_public_dataset.normalize_public_action(
        {"type": "CLICK", "coords": [100, 50], "label": "Button"}, 640, 400
    )
    assert coords == {"type": "click", "x": 100, "y": 50, "label": "Button"}

    text = import_public_dataset.normalize_public_action({"action": "text", "value": "hi"}, 640, 400)
    assert text == {"type": "type", "text": "hi"}

    done = import_public_dataset.normalize_public_action({"type": "finish", "summary": "all done"})
    assert done == {"type": "done", "text": "all done"}

    drag = import_public_dataset.normalize_public_action({"type": "drag", "coords": [1, 2, 3, 4]})
    assert drag == {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4}

    key = import_public_dataset.normalize_public_action({"type": "key", "keys": ["CTRL", "S"]})
    assert key == {"type": "key", "keys": "CTRL+S"}

    scroll = import_public_dataset.normalize_public_action({"action": "scroll", "direction": "up"})
    assert scroll == {"type": "scroll", "amount": -3}

    unit = import_public_dataset.normalize_public_action({"type": "click", "coords": [0.5, 0.25]}, 1000, 800)
    assert (unit["x"], unit["y"]) == (500, 200)

    with pytest.raises(ActionError):
        import_public_dataset.normalize_public_action({"type": "teleport"})


def test_convert_jsonl_custom_mapping_resize_and_limit(tmp_path):
    source_dir = tmp_path / "raw"
    source_dir.mkdir()
    Image.new("RGB", (100, 80), (230, 230, 230)).save(source_dir / "shot.png")
    rows = [
        {
            "uid": "x1",
            "episode_id": "ep1",
            "query_text": "Click go",
            "shot": "shot.png",
            "gui_action": {"action": "click", "coords": [10, 20]},
            "prev": ["opened page"],
            "partition": "test",
            "domain": "web",
        },
        {
            "uid": "x2",
            "episode_id": "ep2",
            "query_text": "Type hi",
            "shot": "shot.png",
            "gui_action": {"action": "type", "text": "hi"},
            "partition": "train",
        },
    ]
    input_path = source_dir / "raw.jsonl"
    input_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    meta = import_public_dataset.convert_jsonl(
        input_path,
        out_dir,
        task_fields="query_text",
        image_fields="shot",
        action_fields="gui_action",
        history_fields="prev",
        split_fields="partition",
        category_fields="domain",
        lang_fields="language",
        resize=64,
        copy_images=True,
        name="unit",
    )
    assert meta["validation_error_count"] == 0, meta["validation_errors"]
    assert meta["splits"] == {"train": 1, "eval": 1}

    eval_rows = [
        json.loads(line)
        for line in (out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows = [
        json.loads(line)
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(eval_rows) == 1 and len(train_rows) == 1
    record = eval_rows[0]
    assert record["task"] == record["instruction"] == "Click go"
    assert record["category"] == "web"
    assert record["history"] == ["opened page"]
    assert record["target_kind"] == "single"
    assert record["screen_size"] == [64, 51]
    assert record["target"]["action"]["x"] == 6
    assert record["target"]["action"]["y"] == 13
    assert record["image"].startswith("images/") and record["image"].endswith(".jpg")
    assert (out_dir / record["image"]).exists()
    with Image.open(out_dir / record["image"]) as im:
        assert im.format == "JPEG" and im.size == (64, 51)

    # --limit applies to input rows read.
    limited = import_public_dataset.convert_jsonl(
        input_path,
        tmp_path / "limited",
        task_fields="query_text",
        image_fields="shot",
        action_fields="gui_action",
        history_fields="prev",
        split_fields="partition",
        category_fields="domain",
        lang_fields="language",
        limit=1,
        name="unit",
    )
    assert limited["rows_seen"] == 1 and limited["converted"] == 1
    assert limited["splits"] == {"train": 0, "eval": 1}


def test_hf_loader_missing_dependency_hint(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "datasets", None)
    out_dir = tmp_path / "hf-out"
    with pytest.raises(import_public_dataset.MissingDependencyError) as exc:
        import_public_dataset.convert_hf("fake/dataset", out_dir, splits="train")
    assert "pip install datasets" in str(exc.value)


def test_extract_first_plan_from_noisy_command_output():
    noisy = (
        "some log line\n"
        '{"status": "ok"}\n'
        '{"thought": "go", "message": "", "action": {"type": "click", "x": 10, "y": 20, "label": "Go"}}\n'
    )
    plan = distill_teacher.extract_first_plan(noisy, 640, 400)
    assert plan.thought == "go"
    assert plan.action.type == "click"
    assert (plan.action.x, plan.action.y) == (10, 20)
    assert plan.action.label == "Go"

    fenced = 'prose\n```json\n{"type": "done", "text": "ok"}\n```\n'
    done = distill_teacher.extract_first_plan(fenced)
    assert done.action.type == "done" and done.action.text == "ok"

    with pytest.raises(ActionError):
        distill_teacher.extract_first_plan('{"status": "ok"}')
    with pytest.raises(ActionError):
        distill_teacher.extract_first_plan("   ")


def test_command_teacher_runs_fake_script_and_handles_errors(tmp_path):
    script = tmp_path / "fake_teacher.py"
    script.write_text(FAKE_TEACHER, encoding="utf-8")
    image = tmp_path / "shot.png"
    Image.new("RGB", (320, 200), (240, 240, 240)).save(image)
    template = f'"{sys.executable}" "{script}" {{prompt}}'

    plan = distill_teacher.run_command_teacher(
        template,
        task="Type hello",
        history=["clicked box"],
        step=2,
        image_path=str(image),
        width=320,
        height=200,
        timeout=20,
    )
    assert plan.action.type == "type" and plan.action.text == "hello"
    assert plan.thought == "fake teacher thought"

    bad_exit = f'"{sys.executable}" -c "import sys; sys.exit(3)" {{prompt}}'
    with pytest.raises(distill_teacher.CommandTeacherError, match="exited with code 3"):
        distill_teacher.run_command_teacher(
            bad_exit,
            task="Type hello",
            history=[],
            step=1,
            image_path=str(image),
            width=320,
            height=200,
            timeout=20,
        )

    slow = f'"{sys.executable}" -c "import time; time.sleep(10)" {{prompt}}'
    with pytest.raises(distill_teacher.CommandTeacherError, match="timed out"):
        distill_teacher.run_command_teacher(
            slow,
            task="Type hello",
            history=[],
            step=1,
            image_path=str(image),
            width=320,
            height=200,
            timeout=0.2,
        )


def test_distill_teacher_command_cli_end_to_end(tmp_path):
    script = tmp_path / "fake_teacher.py"
    script.write_text(FAKE_TEACHER, encoding="utf-8")
    Image.new("RGB", (320, 200), (240, 240, 240)).save(tmp_path / "shot.png")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps(
            {
                "id": "t1",
                "task": "Type hello",
                "image": "shot.png",
                "history": ["clicked box"],
                "split": "eval",
                "category": "test",
                "step": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    template = f'"{sys.executable}" "{script}" {{prompt}}'
    out_dir = tmp_path / "distilled"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINING_DIR / "distill_teacher.py"),
            "--teacher",
            "command",
            "--command",
            template,
            "--tasks",
            str(tasks),
            "--out",
            str(out_dir),
            "--timeout",
            "20",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    rows = [
        json.loads(line)
        for line in (out_dir / "distilled.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    record = rows[0]
    assert record["task"] == "Type hello"
    assert record["history"] == ["clicked box"]
    assert record["screen_size"] == [320, 200]
    assert record["target"]["thought"] == "fake teacher thought"
    assert record["target"]["action"] == {"type": "type", "text": "hello"}
    assert record["teacher"]["provider"] == "command"
    assert (out_dir / record["image"]).exists()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["teacher"] == "command" and meta["labelled"] == 1 and meta["failed"] == 0

    help_proc = subprocess.run(
        [sys.executable, str(TRAINING_DIR / "distill_teacher.py"), "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert help_proc.returncode == 0
    assert "command" in help_proc.stdout and "{prompt}" in help_proc.stdout
