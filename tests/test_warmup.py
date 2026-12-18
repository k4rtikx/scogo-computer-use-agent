"""Tests for the local vLLM vision/audio warmup script."""

import json
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import warmup_l2  # noqa: E402


def test_warmup_l2_sends_vision_then_audio_vision(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, payload: dict, timeout: float):
        calls.append((url, payload))
        return 200, json.dumps({"choices": [{"message": {"content": "done Ready."}}]}), 12.5

    monkeypatch.setattr(warmup_l2, "_post", fake_post)
    rc = warmup_l2.main(["--base-url", "http://127.0.0.1:8000/v1", "--model", "local-omni"])
    assert rc == 0
    assert len(calls) == 2
    assert calls[0][0] == "http://127.0.0.1:8000/v1/chat/completions"
    first_blocks = calls[0][1]["messages"][1]["content"]
    assert {b.get("type") for b in first_blocks} == {"image_url", "text"}
    second_blocks = calls[1][1]["messages"][1]["content"]
    types = [b.get("type") for b in second_blocks]
    assert "input_audio" in types and "image_url" in types
    # Training order: images -> audio -> text.
    assert types.index("image_url") < types.index("input_audio") < types.index("text")
    audio = next(b["input_audio"] for b in second_blocks if b.get("type") == "input_audio")
    assert audio["format"] == "wav"
    import base64

    raw = base64.b64decode(audio["data"])
    assert raw[:4] == b"RIFF"


def test_warmup_l2_reports_failure(monkeypatch):
    monkeypatch.setattr(warmup_l2, "_post", lambda url, payload, timeout: (500, "boom", 1.0))
    assert warmup_l2.main([]) == 1
