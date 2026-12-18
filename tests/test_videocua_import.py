import json
import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from import_videocua import map_action_log, parse_hotkey  # noqa: E402


def sample_log():
    return [
        {"action_type": "MOVE_TO", "timestamp": 1.0, "action_params": {"x": 150, "y": 300}},
        {"action_type": "CLICK", "timestamp": 1.1, "action_params": {"x": 150, "y": 300, "text": "Left", "numClicks": 1}},
        {"action_type": "CLICK", "timestamp": 2.0, "action_params": {"x": 600, "y": 450, "text": "Left", "numClicks": 2}},
        {"action_type": "CLICK", "timestamp": 2.5, "action_params": {"x": 700, "y": 500, "text": "Right", "numClicks": 1}},
        {"action_type": "TYPING", "timestamp": 3.0, "action_params": {"text": "hello"}},
        {"action_type": "PRESS", "timestamp": 4.0, "action_params": {"text": "Enter"}},
        {"action_type": "HOTKEY", "timestamp": 5.0, "action_params": {"text": "Ctrl + D"}},
        {"action_type": "SCROLL", "timestamp": 6.0, "action_params": {"scrollY": 240}},
        {"action_type": "MOVE_TO", "timestamp": 7.0, "action_params": {"x": 300, "y": 400}},
        {"action_type": "MOUSE_DOWN", "timestamp": 7.1, "action_params": {"text": "Left"}},
        {"action_type": "DRAG_TO", "timestamp": 7.5, "action_params": {"x": 900, "y": 540}},
        {"action_type": "MOUSE_UP", "timestamp": 7.5, "action_params": {"text": "Left"}},
        {"action_type": "TERMINATE_SUCCESS", "timestamp": 8.0, "action_params": {}},
    ]


def test_map_action_log_maps_actions_and_scales_coordinates():
    events, w, h = map_action_log(sample_log(), 1920, 1080, target_width=1280)
    assert (w, h) == (1280, 720)
    actions = [e["action"] for e in events]
    types = [a["type"] for a in actions]
    assert types == ["click", "double_click", "right_click", "type", "key", "key", "scroll", "drag", "done"]
    click = actions[0]
    assert (click["x"], click["y"]) == (100, 200) and click["label"] == "ui element"
    assert actions[1]["x"] == 400 and actions[1]["y"] == 300
    assert actions[3] == {"type": "type", "text": "hello"}
    assert actions[4] == {"type": "key", "keys": "enter"}
    assert actions[5] == {"type": "key", "keys": "ctrl+d"}
    # pyautogui positive scrollY = scroll up -> OpenSkydive negative amount = up
    assert actions[6]["amount"] < 0
    # drag starts at the last cursor position after MOVE_TO (300,400)->(200,267) and ends at (900,540)->(600,360)
    drag = actions[7]
    assert drag["type"] == "drag" and (drag["to_x"], drag["to_y"]) == (600, 360)
    assert drag["x"] == 200 and abs(drag["y"] - 267) <= 1
    assert actions[-1]["type"] == "done"


def test_parse_hotkey_variants():
    assert parse_hotkey({"text": "Ctrl + Shift + S"}) == "ctrl+shift+s"
    assert parse_hotkey({"keys": ["Ctrl", "C"]}) == "ctrl+c"
    assert parse_hotkey({"key": "Return"}) == "enter"
    assert parse_hotkey({}) is None


def test_convert_task_with_synthetic_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    task_dir = tmp_path / "raw" / "DemoApp" / "1001"
    video_dir = task_dir / "video"
    video_dir.mkdir(parents=True)
    video_path = video_dir / "video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 200))
    try:
        for i in range(40):
            frame = np.full((200, 320, 3), (i * 5 % 255, 80, 160), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    log = {
        "task_id": 1001,
        "task_instruction": "Click the button and type hi",
        "platform": "DemoApp",
        "action_log": [
            {"action_type": "CLICK", "timestamp": 0.5, "action_params": {"x": 100, "y": 50, "text": "Left", "numClicks": 1}},
            {"action_type": "TYPING", "timestamp": 1.5, "action_params": {"text": "hi"}},
            {"action_type": "TERMINATE_SUCCESS", "timestamp": 3.0, "action_params": {}},
        ],
    }
    (task_dir / "action_log.json").write_text(json.dumps(log), encoding="utf-8")
    from import_videocua import convert_task

    out_dir = tmp_path / "out"
    cache = {}
    recs = convert_task(cv2, task_dir, out_dir, cache, max_width=320, with_prev_frame=True, with_chunks=True)
    # 3 actions + 2 chunks
    assert len(recs) == 5
    singles = [r for r in recs if r["target_kind"] == "single"]
    chunks = [r for r in recs if r["target_kind"] == "chunk"]
    assert [r["target"]["action"]["type"] for r in singles] == ["click", "type", "done"]
    assert len(chunks) == 2
    assert chunks[0]["target"]["actions"][0]["type"] == "click"
    assert singles[0]["screen_size"] == [320, 200]
    assert singles[0]["history"] == []
    assert "prev_image" in singles[1] and "prev_image" not in singles[0]
    for r in recs:
        assert (out_dir / r["image"]).exists()
    # unique frames deduped for identical frames
    assert len(cache) >= 1


def test_merge_datasets(tmp_path):
    from merge_datasets import merge

    def make_ds(name, rec_ids):
        d = tmp_path / name
        (d / "images").mkdir(parents=True)
        recs = []
        for i, rid in enumerate(rec_ids):
            (d / "images" / f"{rid}.jpg").write_bytes(b"\xff\xd8\xff" + rid.encode())
            recs.append(
                {
                    "id": rid,
                    "task_id": "t1",
                    "split": "train",
                    "task": "do something",
                    "image": f"images/{rid}.jpg",
                    "target": {"action": {"type": "done", "text": "ok"}},
                }
            )
        (d / "train.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        (d / "eval.jsonl").write_text("", encoding="utf-8")
        return d

    d1 = make_ds("a", ["r1"])
    d2 = make_ds("b", ["r2"])
    out = tmp_path / "merged"
    meta = merge([d1, d2], out)
    assert meta["train_records"] == 2
    assert meta["unique_task_ids"] == 2
    rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len({r["task_id"] for r in rows}) == 2
    for r in rows:
        assert (out / r["image"]).exists()
