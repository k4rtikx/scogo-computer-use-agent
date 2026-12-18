"""Tests for adaptive GRPO task sampling, dense shaping and live monitoring."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import grpo_sampler  # noqa: E402
import rl_env  # noqa: E402
import train_monitor  # noqa: E402


def test_curriculum_tasks_balanced_and_exportable(tmp_path):
    tasks = rl_env.generate_curriculum_tasks(seed=7)
    assert len(tasks) == 40
    cats = {t.category for t in tasks}
    assert {"open_app", "compose", "draft_message", "select_file", "notes", "message", "delete", "annotate", "star"} <= cats
    assert len({t.task_id for t in tasks}) == len(tasks)
    path = tmp_path / "curriculum.jsonl"
    meta = rl_env.export_tasks(path, seed=7, curriculum=True)
    assert meta["tasks"] == 40 and meta["curriculum"] is True
    assert meta["categories"]["draft_message"] == 4
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 40


def test_subtask_verifiers_and_scripted_oracle():
    async def scenario():
        env = rl_env.VerifiableDesktopEnv()
        # compose subtask
        task = rl_env.EnvTask("c", "Open Messages and focus the message box", "compose", "messages_compose")
        await env.reset(task)
        t = env.desktop.layout_targets()
        await env.step({"type": "click", "x": t["icon:messages"][0], "y": t["icon:messages"][1], "label": "Messages"})
        assert not env.done
        _, reward, done, info = await env.step(
            {"type": "click", "x": t["messages:compose"][0], "y": t["messages:compose"][1], "label": "Compose"}
        )
        assert done and info["success"] and reward > 1.0

        # draft without sending subtask (must not send)
        task = rl_env.EnvTask("d", "Write this message in Messages without sending: hello world", "draft_message",
                              "message_draft_exact", {"text": "hello world"}, max_steps=4)
        await env.reset(task)
        t = env.desktop.layout_targets()
        await env.step({"type": "click", "x": t["icon:messages"][0], "y": t["icon:messages"][1], "label": "Messages"})
        await env.step({"type": "click", "x": t["messages:compose"][0], "y": t["messages:compose"][1], "label": "Compose"})
        await env.step({"type": "type", "text": "hello"})
        _, _, done, info = await env.step(
            {"type": "click", "x": t["messages:send"][0], "y": t["messages:send"][1], "label": "Send"}
        )
        assert done and not info["success"] and env.desktop.messages == ["hello"]

        task = rl_env.EnvTask("d2", "Write this message in Messages without sending: hello", "draft_message",
                              "message_draft_exact", {"text": "hello"})
        await env.reset(task)
        t = env.desktop.layout_targets()
        await env.step({"type": "click", "x": t["icon:messages"][0], "y": t["icon:messages"][1], "label": "Messages"})
        await env.step({"type": "click", "x": t["messages:compose"][0], "y": t["messages:compose"][1], "label": "Compose"})
        _, _, done, info = await env.step({"type": "type", "text": "hello"})
        assert done and info["success"] and not env.desktop.messages

        # select file subtask
        task = rl_env.EnvTask("s", "Open Files and select roadmap.md", "select_file", "file_selected", {"file": "roadmap.md"})
        await env.reset(task)
        t = env.desktop.layout_targets()
        await env.step({"type": "click", "x": t["icon:files"][0], "y": t["icon:files"][1], "label": "Files"})
        row = t["files:rows"]["roadmap.md"]
        _, _, done, info = await env.step({"type": "click", "x": row[0], "y": row[1], "label": "roadmap.md"})
        assert done and info["success"] and env.desktop.selected_file == "roadmap.md"

        # All curriculum subtasks are scriptable by the mock oracle.
        from openskydive.providers.base import PlanContext
        from openskydive.providers.mock import MockProvider

        planner = MockProvider()
        picked = [
            task
            for task in rl_env.generate_curriculum_tasks(seed=7)
            if task.category in {"open_app", "compose", "draft_message", "select_file"}
        ]
        assert len(picked) == 20
        for task in picked:
            env = rl_env.VerifiableDesktopEnv(max_steps=task.max_steps)
            obs = await env.reset(task)
            info = {}
            while not env.done:
                plan = planner._plan(
                    PlanContext(
                        task=task.instruction,
                        step=env.steps + 1,
                        screen=obs["screen"],
                        screen_size=env.screen_size,
                        history=list(env.history),
                        metadata=obs["metadata"],
                    )
                )
                obs, reward, done, info = await env.step(plan["action"])
            assert info.get("success"), (task.task_id, task.instruction, info)

    asyncio.run(scenario())


def test_dense_reward_shaping_distinguishes_failed_rollouts():
    async def scenario():
        task = rl_env.EnvTask("n", "Write a note: hi", "notes", "notes_exact", {"text": "hi"})
        env = rl_env.VerifiableDesktopEnv()
        await env.reset(task)
        t = env.desktop.layout_targets()
        nx, ny = t["icon:notes"]
        _, far_reward, done, far_info = await env.step({"type": "click", "x": 1100, "y": 700, "label": "far"})
        assert not done and far_info["closeness"] < 0.05
        await env.reset(task)
        _, near_reward, done, near_info = await env.step({"type": "click", "x": nx + 10, "y": ny + 5, "label": "near"})
        assert not done and near_info["closeness"] > 0.7
        assert near_reward > far_reward + 0.05

        # Annotation location shaping: closer circle receives higher progress/reward.
        ann_task = rl_env.EnvTask("a", "Circle the sun", "annotate", "photo_circle_sun")
        env = rl_env.VerifiableDesktopEnv()
        await env.reset(ann_task)
        t = env.desktop.layout_targets()
        await env.step({"type": "click", "x": t["icon:photos"][0], "y": t["icon:photos"][1], "label": "Photos"})
        sx, sy = t["photos:sun"]
        obs, r_close_progress, done, info = await env.step(
            {"type": "annotate", "shape": "circle", "x": sx + 500, "y": sy + 200, "label": "far"}
        )
        probs = [info["progress"]]
        env2 = rl_env.VerifiableDesktopEnv()
        await env2.reset(ann_task)
        t = env2.desktop.layout_targets()
        await env2.step({"type": "click", "x": t["icon:photos"][0], "y": t["icon:photos"][1], "label": "Photos"})
        obs, r_near, done2, info2 = await env2.step(
            {"type": "annotate", "shape": "circle", "x": sx + 220, "y": sy + 20, "label": "near"}
        )
        assert not done and not done2
        assert 0.0 < info["progress"] < info2["progress"] < 1.0

    asyncio.run(scenario())


def test_adaptive_sampler_prioritizes_learning_zone_and_balances_categories():
    tasks = [
        {"task_id": f"t{i}", "category": cat}
        for i, cat in enumerate(["a", "b", "c", "d", "a", "b"])
    ]
    sampler = grpo_sampler.AdaptiveTaskSampler(tasks, seed=3)
    # Unseen tasks are all explored and unique per batch.
    first = [t["task_id"] for _, t in sampler.select(3, iteration=0)]
    assert len(first) == 3 and len(set(first)) == 3
    # t0 mastered, t1 learning with variance, t2 stuck all-fail zero variance, t3 unseen.
    sampler.update("t0", [1.2, 1.2, 1.2, 1.2], [True] * 4)
    sampler.update("t1", [1.3, 0.0, 0.9, 0.1], [True, False, True, False])
    sampler.update("t2", [-0.03, -0.03, -0.03, -0.03], [False] * 4)
    assert sampler.status("t0") == "mastered"
    assert sampler.status("t1") == "learning"
    assert sampler.status("t2") == "stuck"
    assert sampler.status("t3") == "unseen"
    assert sampler.score("t1") > sampler.score("t0")
    assert sampler.score("t1") > sampler.score("t2")
    assert sampler.score("t1") > sampler.score("t3")  # learning-zone beats unseen
    assert sampler.score("t3") > sampler.score("t2")
    # All-fail task with dense reward variance is still in the learning zone.
    sampler.update("t4", [0.10, 0.04, 0.08, 0.02], [False] * 4)
    assert sampler.status("t4") == "learning"
    assert sampler.score("t4") > sampler.score("t2")
    sampler.set_focus("variance")
    assert sampler.score("t1") > sampler.score("t0")
    # Deterministic given seed.
    a = grpo_sampler.AdaptiveTaskSampler(tasks, seed=11)
    b = grpo_sampler.AdaptiveTaskSampler(tasks, seed=11)
    assert [i for i, _ in a.select(2, iteration=0)] == [i for i, _ in b.select(2, iteration=0)]
    # Round-robin covers categories.
    rr = grpo_sampler.AdaptiveTaskSampler(tasks, seed=1, strategy="round_robin")
    picked = [t["category"] for _, t in rr.select(6, iteration=0)]
    assert set(picked) == {"a", "b", "c", "d"}
    summary = sampler.summary()
    assert summary["status_counts"]["learning"] == 2 and len(summary["task_stats"]) == 6


def test_monitor_detects_low_signal_and_numerical_issues(tmp_path):
    healthy_row = {
        "iteration": 1,
        "success_rate": 0.5,
        "reward_std": 0.4,
        "mean_reward": 0.5,
        "max_vram_gb": 10.0,
        "grpo": {"updated": True, "parse_rate": 1.0, "kl": 0.01, "loss": 0.1},
    }
    res = train_monitor.evaluate_window([healthy_row])
    assert res["healthy"] and not res["alerts"] and res["control"]["temperature_boost"] == 0.0

    low1 = dict(healthy_row, iteration=1, reward_std=0.001, grpo={**healthy_row["grpo"], "updated": False})
    low2 = dict(low1, iteration=2)
    res = train_monitor.evaluate_window([low1, low2])
    codes = {a["code"] for a in res["alerts"]}
    assert "low_reward_variance" in codes and "no_optimizer_updates" in codes
    assert res["control"]["temperature_boost"] > 0.0
    assert res["control"]["sampler_focus"] == "variance"

    bad = {
        "iteration": 3,
        "reward_std": 0.3,
        "max_vram_gb": 15.5,
        "grpo": {
            "updated": False,
            "skip_reason": "nonfinite_gradients",
            "parse_rate": 0.5,
            "kl": 2.0,
            "loss": float("nan"),
        },
        "sampler": {"status_counts": {"stuck": 9, "learning": 0}},
    }
    res = train_monitor.evaluate_window([bad])
    codes = {a["code"] for a in res["alerts"]}
    assert {"parse_rate_drop", "kl_high", "numerical_instability", "vram_high", "curriculum_starved"} <= codes
    assert res["control"]["temperature_boost"] < 0.0
    assert res["control"].get("lr_scale") == 0.5


def test_monitor_replaces_complete_snapshots_and_preserves_previous_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "control.json"
    old = {"value": 1}
    new = {"value": 2, "message": "训练"}
    train_monitor._write_snapshot(path, old)
    original = Path.replace
    attempts = []

    def replace(src, destination):
        assert destination == path
        assert src.parent == path.parent
        assert json.loads(src.read_text(encoding="utf-8")) == new
        assert json.loads(path.read_text(encoding="utf-8")) == old
        attempts.append(src)
        if len(attempts) == 1:
            raise PermissionError("short-lived reader")
        return original(src, destination)

    monkeypatch.setattr(Path, "replace", replace)
    train_monitor._write_snapshot(path, new)
    assert len(attempts) == 2
    assert json.loads(path.read_text(encoding="utf-8")) == new

    def fail(src, destination):
        raise OSError("no space left")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="no space"):
        train_monitor._write_snapshot(path, old)
    assert json.loads(path.read_text(encoding="utf-8")) == new
    assert list(tmp_path.iterdir()) == [path]


def test_snapshot_reader_retries_only_sharing_errors(tmp_path, monkeypatch):
    path = tmp_path / "control.json"
    attempts = []

    def read(src, encoding):
        attempts.append(src)
        if len(attempts) == 1:
            raise PermissionError("destination busy")
        return '{"rate": 1}' if len(attempts) == 2 else "bad json"

    monkeypatch.setattr(Path, "read_text", read)
    assert train_monitor.read_monitor_snapshot(path) == {"rate": 1}
    with pytest.raises(json.JSONDecodeError):
        train_monitor.read_monitor_snapshot(path)
    assert attempts == [path] * 3


def test_aborted_training_never_publishes_a_finished_status(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    writes = []
    original = train_monitor._write_snapshot

    def record(path, value):
        if path == status:
            writes.append(value["status"])
        original(path, value)

    monkeypatch.setattr(train_monitor, "_write_snapshot", record)
    monitor = train_monitor.LiveTrainingMonitor(
        status_path=status, alerts_path=tmp_path / "alerts.jsonl", control_path=tmp_path / "control.json",
    )
    monitor.stop_without_finish(error="no optimizer updates")
    current = json.loads(status.read_text(encoding="utf-8"))
    assert current["status"] == "error" and not current["healthy"]
    assert current["error"] == "no optimizer updates" and writes == ["running", "error"]


def test_live_monitor_thread_writes_status_alerts_and_control(tmp_path):
    status = tmp_path / "status.json"
    alerts = tmp_path / "alerts.jsonl"
    control = tmp_path / "control.json"
    monitor = train_monitor.LiveTrainingMonitor(
        status_path=status, alerts_path=alerts, control_path=control, interval=0.05
    )
    monitor.start()
    try:
        row = {
            "iteration": 1,
            "success_rate": 0.0,
            "reward_std": 0.001,
            "mean_reward": -0.01,
            "max_vram_gb": 10.0,
            "grpo": {"updated": False, "parse_rate": 1.0, "kl": 0.0, "loss": 0.0},
        }
        monitor.publish(row)
        res = monitor.publish(dict(row, iteration=2))
        assert any(a["code"] == "low_reward_variance" for a in res["alerts"])
        assert monitor.control()["temperature_boost"] > 0
        deadline = time.time() + 2.0
        while time.time() < deadline and not alerts.exists():
            time.sleep(0.02)
        assert json.loads(control.read_text(encoding="utf-8"))["temperature_boost"] > 0
        lines = [json.loads(x) for x in alerts.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert any(x["code"] == "low_reward_variance" for x in lines)
        payload = json.loads(status.read_text(encoding="utf-8"))
        assert payload["iteration"] == 2 and payload["metrics"]["zero_std_streak"] == 2
    finally:
        monitor.stop_monitoring()
    final = json.loads(status.read_text(encoding="utf-8"))
    assert final["status"] == "finished"
    summary = monitor.summary()
    assert summary["iterations"] == 2 and summary["status"] == "finished"


def test_monitor_cli_once(tmp_path):
    log = tmp_path / "grpo_log.jsonl"
    log.write_text(
        json.dumps(
            {
                "iteration": 1,
                "reward_std": 0.001,
                "grpo": {"updated": False, "parse_rate": 1.0, "kl": 0.0},
            }
        ) + "\n",
        encoding="utf-8",
    )
    status = tmp_path / "s.json"
    alerts = tmp_path / "a.jsonl"
    control = tmp_path / "c.json"
    rc = train_monitor.main(
        [
            "--watch", str(log), "--status", str(status), "--alerts", str(alerts),
            "--control", str(control), "--once",
        ]
    )
    assert rc == 0
    assert status.exists() and control.exists()
    assert json.loads(status.read_text(encoding="utf-8"))["status"] == "finished"

def test_reward_hack_fix_direct_click_beats_moves_and_moves_are_not_rewarded():
    async def scenario():
        task = rl_env.EnvTask(
            task_id="hack_open",
            instruction="Open Notes",
            category="open_app",
            verifier="app_open",
            params={"app": "notes"},
            max_steps=6,
        )
        env = rl_env.VerifiableDesktopEnv()
        t = env.desktop.layout_targets()
        nx, ny = t["icon:notes"]

        await env.reset(task)
        _, direct_reward, done, info = await env.step(
            {"type": "click", "x": nx, "y": ny, "label": "Notes"}
        )
        assert done and info["success"]
        assert abs(direct_reward - 1.565) < 1e-6

        # Three free moves before the same click must not increase total reward.
        await env.reset(task)
        move_total = 0.0
        for dx, dy in ((-60, -80), (-30, -40), (-10, -10)):
            _, r, done, _ = await env.step(
                {"type": "move", "x": nx + dx, "y": ny + dy}
            )
            assert not done and r <= 0
            move_total += r
        _, click_reward, done, info = await env.step(
            {"type": "click", "x": nx, "y": ny, "label": "Notes"}
        )
        assert done and info["success"]
        assert move_total + click_reward < direct_reward

        # Four moves alone produce zero progress and negative reward.
        await env.reset(task)
        total = 0.0
        for i in range(4):
            _, r, done, info = await env.step(
                {"type": "move", "x": nx - 20 + i * 5, "y": ny - 20 + i * 5}
            )
            assert not done and info["progress"] == 0.0 if "progress" in info else True
            total += r
        assert total < 0.0
        assert not env.done and env.desktop.active_app is None

        # Repeated clicks approaching a target cannot stack closeness rewards.
        await env.reset(task)
        gains = []
        for x, y in ((10, 10), (30, 40), (50, 70)):
            _, r, done, info = await env.step(
                {"type": "click", "x": x, "y": y, "label": "approach"}
            )
            assert not done and info["closeness_gain"] >= 0.0
            gains.append(info["closeness_gain"])
        # Telescoping bound: total closeness gain can never exceed 1.0.
        assert sum(gains) <= 1.0 + 1e-9
        assert sum(gains) < 1.0  # direct click at target would get 1.0; approach is capped

    asyncio.run(scenario())


def test_dense_rewards_follow_the_pending_action_and_survive_app_cycles():
    async def scenario():
        env = rl_env.VerifiableDesktopEnv()
        task = rl_env.EnvTask("n", "Write a note: hi", "notes", "notes_exact", {"text": "hi"})
        await env.reset(task)
        t = env.desktop.layout_targets()

        async def click(target, action="click"):
            x, y = t[target]
            return await env.step({"type": action, "x": x, "y": y})

        for action in ["right_click", "move"]:
            _, reward, _, info = await click("icon:notes", action)
            assert reward < 0 and info["closeness_gain"] == 0
        assert (await click("icon:notes"))[1] > 0
        assert (await click("notes:editor"))[1] < 0  # already focused
        await click("icon:files")
        assert (await click("icon:notes"))[1] < 0  # same target already paid

        msg = rl_env.EnvTask("m", "Send a message: hi", "message", "message_exact", {"text": "hi"})
        for text in ("", "wrong", "hi"):
            await env.reset(msg)
            total = (await click("icon:messages"))[1] + (await click("messages:compose"))[1]
            if text:
                total += (await env.step({"type": "type", "text": text}))[1]
            _, reward, done, info = await click("messages:send")
            if not text:
                assert not done and reward < 0
            elif text == "wrong":
                assert done and total + reward < 0 and info["termination"] == "irreversible_error"
            else:
                assert done and reward > 1 and info["success"]

    asyncio.run(scenario())


def test_env_rejects_out_of_bounds_actions_instead_of_clamping():
    async def scenario():
        task = rl_env.EnvTask(
            task_id="oob", instruction="Open Notes", category="open_app",
            verifier="app_open", params={"app": "notes"}, max_steps=4,
        )
        env = rl_env.VerifiableDesktopEnv()
        await env.reset(task)
        _, reward, done, info = await env.step({"type": "click", "x": 5000, "y": 100, "label": "out"})
        assert not done and reward < 0
        assert "coordinate_out_of_bounds" in (info.get("error") or "")
        assert env.desktop.active_app is None
        _, reward, done, info = await env.step({"type": "click", "x": 10, "y": 800, "label": "edge"})
        assert "coordinate_out_of_bounds" in (info.get("error") or "")
        assert env.desktop.active_app is None

    asyncio.run(scenario())
