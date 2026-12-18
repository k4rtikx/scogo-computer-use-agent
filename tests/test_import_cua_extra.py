import json
import sys
import tarfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from check_dataset import check_dataset  # noqa: E402
from cua_import_utils import parse_pyautogui_commands  # noqa: E402
from import_agent_trajectories import convert_agentnet, convert_procua  # noqa: E402
from import_groundcua import convert_groundcua, main as groundcua_main  # noqa: E402
from import_nightwatch import convert_nightwatch, extract_image_tars  # noqa: E402


def make_png(path: Path, size=(400, 300)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (30, 40, 50))
    ImageDraw.Draw(img).rectangle((20, 20, 180, 120), fill=(220, 220, 220))
    img.save(path)


def test_parse_pyautogui_commands_maps_all_common_calls():
    code = "\n".join(
        [
            "import pyautogui",
            "pyautogui.moveTo(0.25, 0.5)",
            "pyautogui.click()",
            "pyautogui.doubleClick(x=0.5, y=0.5)",
            "pyautogui.rightClick(x=100, y=50)",
            "pyautogui.dragTo(0.8, 0.8, duration=0.5)",
            "pyautogui.scroll(-300, x=0.5, y=0.5)",
            "pyautogui.write('hello')",
            "pyautogui.press('enter')",
            "pyautogui.hotkey('ctrl', 'shift', 's')",
            "pyautogui.sleep(0.5)",
        ]
    )
    actions = parse_pyautogui_commands(code, 1000, 500, 800, 400, coords="auto")
    assert [a["type"] for a in actions] == [
        "click",
        "double_click",
        "right_click",
        "drag",
        "scroll",
        "type",
        "key",
        "key",
        "wait",
    ]
    click = actions[0]
    assert (click["x"], click["y"]) == (200, 200)  # cursor moved by moveTo
    assert (actions[1]["x"], actions[1]["y"]) == (400, 200)
    assert (actions[2]["x"], actions[2]["y"]) == (80, 40)
    drag = actions[3]
    assert (drag["x"], drag["y"], drag["to_x"], drag["to_y"]) == (80, 40, 640, 320)
    assert actions[4]["amount"] == 300 and (actions[4]["x"], actions[4]["y"]) == (400, 200)
    assert actions[5]["text"] == "hello"
    assert actions[6]["keys"] == "enter"
    assert actions[7]["keys"] == "ctrl+shift+s"
    assert actions[8]["duration_ms"] == 500


def test_groundcua_importer_builds_click_grounding_dataset(tmp_path):
    raw = tmp_path / "groundcua"
    make_png(raw / "images" / "App" / "shot.png")
    ann_dir = raw / "data" / "App"
    ann_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        {"image_path": "App/shot.png", "bbox": [100, 50, 300, 150], "text": "Save", "category": "Button", "id": "a"},
        {"image_path": "App/shot.png", "bbox": [0, 0, 40, 20], "text": "", "category": "Menu", "id": "b"},
        {"image_path": "App/shot.png", "bbox": [0, 0, 0, 0], "text": "bad", "id": "c"},
    ]
    (ann_dir / "shot.json").write_text(json.dumps(entries), encoding="utf-8")
    out = tmp_path / "out"
    meta = convert_groundcua(raw, out, max_width=200, max_elements_per_image=2, eval_ratio=0.0)
    assert meta["train"] == 2 and meta["eval"] == 0
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    save_rec = next(r for r in rows if r["target"]["action"]["label"] == "Save")
    assert save_rec["task"] == 'Click the button labeled "Save".'
    assert save_rec["target"]["action"] == {"type": "click", "x": 100, "y": 50, "label": "Save"}
    assert save_rec["bbox"] == [50, 25, 150, 75]
    assert save_rec["screen_size"] == [200, 150]
    assert (out / save_rec["image"]).exists()
    _report, errors = check_dataset(out)
    assert not errors


def test_groundcua_keeps_eval_images_out_of_training_across_source_ids(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    ann = raw / "data" / "App"
    ann.mkdir(parents=True)
    # Same picture with different source names before and after the eval file.
    for name in ("aa", "bb", "cc", "dd"):
        make_png(raw / "images" / "App" / f"{name}.png", size=(500 if name == "dd" else 400, 300))
        (ann / f"{name}.json").write_text(json.dumps([
            {"bbox": [1, 2, 30, 40], "category": "Button", "text": name}
        ]), encoding="utf-8")
    monkeypatch.setattr("import_groundcua.split_for", lambda tid, ratio: "eval" if tid.endswith("_bb") else "train")
    out, old = tmp_path / "out", tmp_path / "legacy"
    meta = convert_groundcua(raw, out)
    legacy = convert_groundcua(raw, old, allow_eval_overlap=True)
    assert meta["overlapping_images_found"] == 1
    assert meta["overlapping_train_rows_removed"] == 2
    assert meta["train"] == meta["eval"] == 1
    assert legacy["train"] == 3 and legacy["overlapping_train_rows_removed"] == 0
    assert legacy["overlapping_train_rows_found"] == 2
    assert (out / "eval.jsonl").read_bytes() == (old / "eval.jsonl").read_bytes()
    train = json.loads((out / "train.jsonl").read_text(encoding="utf-8"))
    assert train["task_id"].endswith("_dd")


def test_groundcua_optional_near_eval_filter_preserves_eval_and_counts_disjoint_removals(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    ann, images = raw / "data" / "App", raw / "images" / "App"
    ann.mkdir(parents=True)
    images.mkdir(parents=True)
    # The mid-gray eval is bracketed by matches on both sides of the threshold.
    for name, value in [("aa", 95), ("bb", 100), ("cc", 105), ("dd", 100), ("ee", 106), ("ff", 100)]:
        image = Image.new("RGB", (128, 72), (value,) * 3)
        if name == "ff":
            # Mean brightness matches exactly but the pixel arrangement differs.
            image.paste((50,) * 3, (0, 0, 64, 72))
            image.paste((150,) * 3, (64, 0, 128, 72))
        image.save(images / f"{name}.png")
        (ann / f"{name}.json").write_text(json.dumps([
            {"bbox": [2, 3, 32, 20], "text": "Open"}, {"bbox": [4, 25, 30, 45], "text": "Close"},
        ]), encoding="utf-8")
    monkeypatch.setattr("import_groundcua.split_for", lambda tid, ratio: "eval" if tid.endswith("_bb") else "train")
    default, out = tmp_path / "exact", tmp_path / "near"
    assert convert_groundcua(raw, default)["train"] == 8
    assert groundcua_main(["--raw-dir", str(raw), "--out", str(out), "--exclude-near-eval-mae", "5"]) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["config"]["exclude_near_eval_mae"] == 5
    assert meta["overlapping_train_rows_removed"] == 2
    assert meta["near_eval_images_removed"] == 2
    assert meta["near_eval_train_rows_removed"] == 4
    assert meta["near_eval_by_platform"] == {"App": {"kept": 4, "removed": 4}}
    assert meta["train"] == 4
    assert (out / "eval.jsonl").read_bytes() == (default / "eval.jsonl").read_bytes()
    original = (default / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert (out / "train.jsonl").read_text(encoding="utf-8").splitlines() == original[-4:]
    assert convert_groundcua(raw, tmp_path / "zero", exclude_near_eval_mae=0)["train"] == 8
    all_near = convert_groundcua(raw, tmp_path / "all", exclude_near_eval_mae=255)
    assert all_near["near_eval_by_platform"] == {"App": {"kept": 0, "removed": 8}}
    monkeypatch.setattr("import_groundcua.split_for", lambda tid, ratio: "train")
    assert convert_groundcua(raw, tmp_path / "empty", exclude_near_eval_mae=255)["train"] == 12


def test_groundcua_rejects_invalid_or_conflicting_near_eval_settings(tmp_path):
    out = tmp_path / "unused"
    for mae in (-1, 256, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="between 0 and 255"):
            convert_groundcua(tmp_path, out, exclude_near_eval_mae=mae)
    with pytest.raises(ValueError, match="allow_eval_overlap"):
        convert_groundcua(tmp_path, out, exclude_near_eval_mae=0, allow_eval_overlap=True)
    with pytest.raises(SystemExit) as err:
        groundcua_main(["--raw-dir", str(tmp_path), "--out", str(out), "--exclude-near-eval-mae", "nan"])
    assert err.value.code == 2
    assert not out.exists()


def test_groundcua_unique_checks_unsampled_targets_and_preserves_ids(tmp_path):
    raw = tmp_path / "raw"
    make_png(raw / "images" / "App" / "shot.png")
    ann = raw / "data" / "App" / "shot.json"
    ann.parent.mkdir(parents=True)
    # Both buttons outrank the uncategorized entry, but only one fits the limit.
    entries = [
        {"bbox": [10, 10, 40, 40], "text": "Close", "category": "Button"},
        {"bbox": [110, 10, 140, 40], "text": " Close ", "category": "button"},
        {"bbox": [50, 60, 80, 90], "text": "Save"},
    ]
    ann.write_text(json.dumps(entries), encoding="utf-8")
    legacy, unique = tmp_path / "legacy", tmp_path / "unique"
    opts = dict(eval_ratio=1.0, max_elements_per_image=1)
    convert_groundcua(raw, legacy, **opts)
    first = json.loads((legacy / "eval.jsonl").read_text(encoding="utf-8"))
    assert first["target"]["action"]["label"] == "Close"
    meta = convert_groundcua(raw, unique, unique_instructions=True, **opts)
    row = json.loads((unique / "eval.jsonl").read_text(encoding="utf-8"))
    assert row["target"]["action"]["label"] == "Save"
    assert row["id"].endswith("-e3") and row["task_id"] == first["task_id"]
    assert meta["ambiguous_annotations_skipped"] == 2
    assert meta["config"]["unique_instructions"] is True
    assert meta["eval"] == 1 and not check_dataset(unique)[1]


def test_groundcua_unique_uses_resized_geometry_and_is_local_to_each_screen(tmp_path):
    raw = tmp_path / "raw"
    ann = raw / "data" / "App"
    ann.mkdir(parents=True)
    for name in ("first", "second"):
        make_png(raw / "images" / "App" / f"{name}.png")
        entries = [
            {"text": "Save", "bbox": [20, 20, 40, 40]},
            {"text": "Save", "bbox": [20.1, 20, 40, 40]},
            {"text": "Save", "bbox": [100, 100, 100.1, 101]},
            {"text": "Save", "bbox": [0, 0, float("inf"), 10]},
            {"text": "Save", "bbox": [0, 0, float("nan"), 10]},
            {"text": "Save", "category": "Button", "bbox": [110, 110, 150, 130]},
        ]
        (ann / f"{name}.json").write_text(json.dumps(entries), encoding="utf-8")
    out = tmp_path / "out"
    meta = convert_groundcua(raw, out, eval_ratio=0, max_width=200, unique_instructions=True)
    assert meta["train"] == 4 and meta["duplicate_annotations_skipped"] == 2
    assert meta["ambiguous_annotations_skipped"] == 0
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({(row["task_id"], row["task"]) for row in rows}) == 4
    assert {tuple(row["bbox"]) for row in rows} == {(10, 10, 20, 20), (55, 55, 75, 65)}
    assert not check_dataset(out)[1]


def test_nightwatch_importer_derives_decisions_and_extracts_safely(tmp_path):
    raw = tmp_path / "nightwatch" / "desktop"
    for name in ("a", "b", "c", "d"):
        make_png(raw / "images" / f"{name}.jpg", size=(64, 48))
    rows = [
        {"id": "nw1", "split": "train", "task": "t1", "domain": "chrome", "checkpoint": "post_exec", "state": "s1",
         "images": ["images/a.jpg"], "labels": {"settled": True}, "soft": {"settled": [0.05, 0.95]}},
        {"id": "nw2", "split": "val", "task": "t2", "domain": "chrome", "checkpoint": "post_exec", "state": "s2",
         "images": ["images/b.jpg"], "soft": {"loading": [0.05, 0.95], "settled": [0.9, 0.1]}},
        {"id": "nw3", "split": "train", "task": "t3", "domain": "libreoffice", "checkpoint": "pre_exec", "state": "s3",
         "images": ["images/c.jpg"], "soft": {"dialog": [0.02, 0.98]}},
        {"id": "nw4", "split": "holdout", "task": "t4", "domain": "files", "checkpoint": "pre_exec", "state": "s4",
         "images": ["images/d.jpg"], "soft": {"target_present": [0.9, 0.1]}},
    ]
    (raw / "examples.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "out"
    meta = convert_nightwatch(raw, out, copy_images=True, image_max_width=64)
    assert meta["train"] == 2 and meta["eval"] == 2
    assert meta["decisions"] == {"continue": 1, "wait": 1, "cancel": 2}
    assert meta["interventions"] == {"wake": 1, "wait": 1, "interrupt": 1, "void": 1}
    train = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r for r in train}
    assert by_id["nw1"]["decision"]["decision"] == "continue"
    assert by_id["nw1"]["decision"]["intervention"] == "wake"
    assert by_id["nw3"]["decision"]["decision"] == "cancel"
    assert by_id["nw3"]["decision"]["intervention"] == "interrupt"
    assert by_id["nw1"]["images"][0].startswith("images/") and (out / by_id["nw1"]["images"][0]).exists()

    # Safe tar extraction: normal member extracted, path-traversal member skipped.
    tar_path = raw / "images-0000.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(raw / "images" / "a.jpg", arcname="images/from_tar.jpg")
        payload = raw / "escape.txt"
        payload.write_text("x", encoding="utf-8")
        tf.add(payload, arcname="../escape.txt")
    count = extract_image_tars(raw)
    assert count >= 1
    assert (raw / "images" / "from_tar.jpg").exists()
    assert not (raw.parent / "escape.txt").exists()


def test_agentnet_importer_maps_steps_and_chunks(tmp_path):
    raw = tmp_path / "agentnet"
    make_png(raw / "img1.png")
    row = {
        "task_id": "task_abc",
        "instruction": "Click OK and save the file",
        "distance": 0,
        "alignment_score": 8,
        "task_completed": True,
        "traj": [
            {"index": 0, "image": "img1.png", "value": {"thought": "Click OK.", "action": "Click OK", "code": "pyautogui.click(x=0.5, y=0.5)"}},
            {"index": 1, "image": "img1.png", "value": {"thought": "Type hi.", "action": "Type hi", "code": "pyautogui.write('hi')"}},
            {"index": 2, "image": "img1.png", "value": {"thought": "Save.", "action": "Save", "code": "pyautogui.hotkey('ctrl', 's')"}},
        ],
    }
    jsonl = raw / "data.jsonl"
    jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    meta = convert_agentnet(jsonl, out, max_width=200, eval_ratio=0.0, with_chunks=True)
    assert meta["train"] == 5 and meta["eval"] == 0  # 3 single + 2 chunks
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    singles = [r for r in rows if r["target_kind"] == "single"]
    chunks = [r for r in rows if r["target_kind"] == "chunk"]
    assert len(singles) == 3 and len(chunks) == 2
    click = singles[0]["target"]["action"]
    assert click["type"] == "click" and (click["x"], click["y"]) == (100, 75)
    assert click["label"] == "Click OK"
    assert singles[1]["target"]["action"] == {"type": "type", "text": "hi"}
    assert singles[2]["target"]["action"] == {"type": "key", "keys": "ctrl+s"}
    assert singles[1].get("prev_image") == singles[0]["image"]
    assert chunks[0]["target"]["actions"][0]["type"] == "click" and "actions" in chunks[0]["target"]
    _report, errors = check_dataset(out)
    assert not errors


def test_procua_importer_reads_trajectory_json(tmp_path):
    raw = tmp_path / "procua"
    shot = raw / "part_1" / "run1" / "traj1" / "0-1.png"
    make_png(shot)
    traj_dir = shot.parent
    data = {
        "trajectory_id": "traj1",
        "goal": "Click OK then type done",
        "metadata": {"os": "linux"},
        "steps": [
            {
                "subgoal": "Click OK",
                "actions": [
                    {
                        "screenshot": "part_1/run1/traj1/0-1.png",
                        "pyautogui_command": "pyautogui.click(x=100, y=50)",
                        "action_generation": {"thought": "Click the OK button.", "action": "click"},
                    },
                    {
                        "screenshot": "part_1/run1/traj1/0-1.png",
                        "pyautogui_command": "pyautogui.write('done')",
                        "action_generation": {"thought": "Type done.", "action": "type"},
                    },
                ],
            }
        ],
    }
    (traj_dir / "trajectory.json").write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "out"
    meta = convert_procua(raw, out, max_width=200, eval_ratio=0.0)
    assert meta["train"] == 2 and meta["eval"] == 0
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    click = rows[0]["target"]["action"]
    assert click["type"] == "click" and (click["x"], click["y"]) == (50, 25)
    assert rows[0]["target"]["thought"] == "Click the OK button."
    assert rows[1]["target"]["action"] == {"type": "type", "text": "done"}
    assert rows[0]["task"] == "Click OK then type done"
    _report, errors = check_dataset(out)
    assert not errors
