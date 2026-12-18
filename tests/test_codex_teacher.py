"""Offline tests for the Codex CLI teacher adapter (no model calls)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import codex_teacher  # noqa: E402


def test_extract_action_json_handles_logs_and_multiple_objects():
    text = (
        '{"status": "ok"}\n'
        'codex\n{"thought": "looking", "message": "", "action": {"type": "click", "x": 1, "y": 2, "label": "A"}}\n'
        'tokens used\n7,030'
    )
    parsed = json.loads(codex_teacher.extract_action_json(text))
    assert parsed["action"] == {"type": "click", "x": 1, "y": 2, "label": "A"}

    two = '{"action":{"type":"click","x":1,"y":2}} trailing {"action":{"type":"done","text":"ok"}}'
    assert json.loads(codex_teacher.extract_action_json(two))["action"]["type"] == "done"

    batched = '```json\n{"thought":"","actions":[{"type":"done","text":"ok"}]}\n```'
    assert json.loads(codex_teacher.extract_action_json(batched))["actions"] == [{"type": "done", "text": "ok"}]

    assert codex_teacher.extract_action_json("plain prose, no json") is None
    assert codex_teacher.extract_action_json('{"status": "ok"}') is None


def test_find_codex_explicit_and_env(tmp_path, monkeypatch):
    fake = tmp_path / ("codex.exe" if os.name == "nt" else "codex")
    fake.write_text("stub", encoding="utf-8")
    assert codex_teacher.find_codex(str(fake)) == str(fake)
    monkeypatch.setenv("CODEX_CLI_PATH", str(fake))
    assert codex_teacher.find_codex() == str(fake)
    monkeypatch.delenv("CODEX_CLI_PATH", raising=False)
    monkeypatch.setattr(codex_teacher.shutil, "which", lambda name: None)
    assert codex_teacher.find_codex(str(fake)) == str(fake)


def test_run_teacher_missing_image_returns_error(tmp_path):
    fake = tmp_path / ("codex.exe" if os.name == "nt" else "codex")
    fake.write_text("stub", encoding="utf-8")
    rc, out, err = codex_teacher.run_teacher(
        prompt="x", image_path=str(tmp_path / "does-not-exist.jpg"), codex_path=str(fake)
    )
    assert rc == 2
    assert out == ""
    assert "image not found" in err
