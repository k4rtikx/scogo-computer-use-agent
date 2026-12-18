"""Tests for the verifiable desktop RL environment."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import rl_env  # noqa: E402


def _targets(env):
    return env.desktop.layout_targets()


def test_generate_tasks_is_deterministic_and_diverse():
    a = rl_env.generate_tasks(12, seed=5, max_steps=7)
    b = rl_env.generate_tasks(12, seed=5, max_steps=7)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    assert len({t.task_id for t in a}) == 12
    assert {t.category for t in a} == set(rl_env.TASK_CATEGORIES)
    assert all(t.max_steps >= 6 for t in a)
    c = rl_env.generate_tasks(12, seed=6, max_steps=7)
    assert [t.instruction for t in a] != [t.instruction for t in c]


def test_generated_tasks_respect_budget_and_random_access():
    tasks = rl_env.generate_tasks(6, seed=11, max_steps=1)
    assert [t.max_steps for t in tasks] == [1] * 6
    assert rl_env.generate_tasks(0) == []

    async def scenario():
        env = rl_env.VerifiableDesktopEnv(max_steps=1)
        obs = await env.reset(seed=11, task_index=3)
        assert obs["task_id"] == tasks[3].task_id
        external = rl_env.generate_tasks(1, max_steps=6)[0]
        obs = await env.reset(external)
        assert obs["metadata"]["env"]["max_steps"] == 1 and external.max_steps == 6
        _, _, done, info = await env.step({"type": "invalid"})
        assert done and info["termination"] == "max_steps"
        for kind in ("done", "ask"):
            env = rl_env.VerifiableDesktopEnv()
            await env.reset(external)
            _, reward, done, info = await env.step({"type": kind, "text": "Finished?"})
            assert done and reward < 0 and not info["success"] and info["termination"] == kind
            _, reward, done, info = await env.step({"type": "type", "text": "too late"})
            assert done and reward == 0.0 and info["error"] == "already_done"

    asyncio.run(scenario())


def test_verifier_rejects_missing_targets_and_collateral_effects():
    desktop = rl_env.VirtualDesktop()
    task = rl_env.EnvTask("d", "Delete file", "delete", "file_deleted", {"file": "missing"})
    assert not rl_env.verify_desktop(task, desktop)[0]
    task.params["file"] = "notes.txt"
    desktop.files.remove("photo.png")
    desktop.files.remove("notes.txt")
    assert not rl_env.verify_desktop(task, desktop)[0]
    task = rl_env.EnvTask("n", "Write note", "notes", "notes_exact")
    assert not rl_env.verify_desktop(task, desktop)[0]
    task = rl_env.EnvTask("m", "Send message", "message", "message_exact", {"text": "ok"})
    desktop.messages = ["wrong", "ok"]
    assert not rl_env.verify_desktop(task, desktop)[0]
    with pytest.raises(ValueError, match="max_steps"):
        rl_env.VerifiableDesktopEnv(max_steps=0)


def test_env_notes_success_and_invalid_action_penalty():
    async def scenario():
        task = rl_env.EnvTask(
            task_id="t_notes",
            instruction="Write a note: rl success",
            category="notes",
            verifier="notes_exact",
            params={"text": "rl success"},
            max_steps=6,
        )
        env = rl_env.VerifiableDesktopEnv()
        obs = await env.reset(task)
        assert obs["screen"].size == (1280, 800)
        assert env.steps == 0

        obs, reward, done, info = await env.step({"type": "click", "x": "bad"})
        assert not done and reward < 0 and info["error"]
        assert env.steps == 1

        t = _targets(env)
        x, y = t["icon:notes"]
        obs, reward, done, info = await env.step({"type": "click", "x": x, "y": y, "label": "Notes app icon"})
        assert not done and env.desktop.active_app == "notes"
        obs, reward, done, info = await env.step({"type": "type", "text": "rl success"})
        assert done and info["success"] and reward > 1.0
        assert "matches task exactly" in info["detail"]

    asyncio.run(scenario())


def test_env_message_delete_star_annotate_open_app_success():
    async def scenario():
        env = rl_env.VerifiableDesktopEnv()

        # Message task.
        task = rl_env.EnvTask(
            task_id="t_msg",
            instruction="Send a message: hello team",
            category="message",
            verifier="message_exact",
            params={"text": "hello team"},
            max_steps=8,
        )
        obs = await env.reset(task)
        t = _targets(env)
        for action in [
            {"type": "click", "x": t["icon:messages"][0], "y": t["icon:messages"][1], "label": "Messages"},
            {"type": "click", "x": t["messages:compose"][0], "y": t["messages:compose"][1], "label": "Compose"},
            {"type": "type", "text": "hello team"},
            {"type": "click", "x": t["messages:send"][0], "y": t["messages:send"][1], "label": "Send"},
        ]:
            obs, reward, done, info = await env.step(action)
        assert done and info["success"] and env.desktop.messages == ["hello team"]

        # Delete task.
        task = rl_env.EnvTask(
            task_id="t_del",
            instruction="Delete roadmap.md",
            category="delete",
            verifier="file_deleted",
            params={"file": "roadmap.md"},
            max_steps=8,
        )
        obs = await env.reset(task)
        t = _targets(env)
        row = t["files:rows"]["roadmap.md"]
        for action in [
            {"type": "click", "x": t["icon:files"][0], "y": t["icon:files"][1], "label": "Files"},
            {"type": "click", "x": row[0], "y": row[1], "label": "roadmap.md"},
            {"type": "click", "x": t["files:delete"][0], "y": t["files:delete"][1], "label": "Delete button"},
        ]:
            obs, reward, done, info = await env.step(action)
        assert done and info["success"] and "roadmap.md" not in env.desktop.files

        # Star task.
        task = rl_env.EnvTask(
            task_id="t_star",
            instruction="Star wr-web/openskydive on GitHub",
            category="star",
            verifier="repo_starred",
            max_steps=6,
        )
        obs = await env.reset(task)
        t = _targets(env)
        for action in [
            {"type": "click", "x": t["icon:browser"][0], "y": t["icon:browser"][1], "label": "Browser"},
            {"type": "click", "x": t["github:star"][0], "y": t["github:star"][1], "label": "Star"},
        ]:
            obs, reward, done, info = await env.step(action)
        assert done and info["success"] and env.desktop.starred

        # Annotate task: circle around the sun.
        task = rl_env.EnvTask(
            task_id="t_ann",
            instruction="Circle the sun in the photo",
            category="annotate",
            verifier="photo_circle_sun",
            max_steps=6,
        )
        obs = await env.reset(task)
        t = _targets(env)
        obs, reward, done, info = await env.step(
            {"type": "click", "x": t["icon:photos"][0], "y": t["icon:photos"][1], "label": "Photos"}
        )
        sx, sy = t["photos:sun"]
        obs, reward, done, info = await env.step(
            {"type": "annotate", "shape": "circle", "x": sx, "y": sy, "label": "sun"}
        )
        assert done and info["success"]

        # Open-app task with randomized initial state.
        task = rl_env.EnvTask(
            task_id="t_open",
            instruction="Open Messages",
            category="open_app",
            verifier="app_open",
            params={"app": "messages"},
            max_steps=4,
            initial_state={"active_app": "files"},
        )
        obs = await env.reset(task)
        assert env.desktop.active_app == "files"
        t = _targets(env)
        obs, reward, done, info = await env.step(
            {"type": "click", "x": t["icon:messages"][0], "y": t["icon:messages"][1], "label": "Messages"}
        )
        assert done and info["success"] and env.desktop.active_app == "messages"

    asyncio.run(scenario())


def test_env_max_steps_and_reset_clear_state():
    async def scenario():
        task = rl_env.EnvTask(
            task_id="t_limit",
            instruction="Write a note: never",
            category="notes",
            verifier="notes_exact",
            params={"text": "never"},
            max_steps=2,
        )
        env = rl_env.VerifiableDesktopEnv()
        await env.reset(task)
        obs, r1, done, info = await env.step({"type": "wait", "duration_ms": 1})
        assert not done and r1 < 0
        obs, r2, done, info = await env.step({"type": "wait", "duration_ms": 1})
        assert done and not info["success"]
        assert info.get("termination") == "max_steps"
        # Repeated identical action gets a small extra penalty.
        assert r2 < r1

        # Resetting yields a clean desktop and fresh step counter.
        await env.reset(task)
        assert env.steps == 0 and env.desktop.notes_text == "" and not env.done
        assert env.desktop.active_app is None

    asyncio.run(scenario())


def test_export_tasks_jsonl_and_smoke_cli(tmp_path, capsys):
    path = tmp_path / "tasks.jsonl"
    meta = rl_env.export_tasks(path, n=12, seed=2, max_steps=7)
    assert meta["tasks"] == 12
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    assert all("instruction" in r and "verifier" in r and "params" in r for r in rows)

    out = tmp_path / "smoke.json"
    rc = rl_env.main(["--smoke", "--seed", "3", "--out", str(out)])
    captured = capsys.readouterr()
    assert rc == 0 and out.exists()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert len(result["episodes"]) >= 6
    assert all(e["success"] for e in result["episodes"])


def test_smoke_cli_reports_unsolved_tasks(monkeypatch):
    monkeypatch.setattr(rl_env.VirtualDesktop, "render", lambda self: rl_env.Image.new("RGB", (1, 1)))
    assert rl_env.main(["--smoke", "--max-steps", "1"]) == 1
