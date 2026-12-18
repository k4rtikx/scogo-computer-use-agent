"""Tests for verifiable rollout collection, SFT export and preference pairing."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import collect_rollouts  # noqa: E402
from check_dataset import check_dataset  # noqa: E402
from rl_env import EnvTask, VerifiableDesktopEnv, generate_tasks  # noqa: E402


def test_scripted_collection_and_sft_export(tmp_path):
    async def scenario():
        tasks = generate_tasks(6, seed=3, max_steps=8)
        policy = collect_rollouts.ScriptedPolicy()
        try:
            result = await collect_rollouts.collect_rollouts(
                tasks,
                policy,
                out_dir=tmp_path / "rollouts",
                group_size=1,
                seed=3,
                policy_name="scripted",
            )
        finally:
            await policy.aclose()
        meta = result["meta"]
        assert meta["rollouts"] == 6
        assert meta["successes"] == 6 and meta["success_rate"] == 1.0
        assert set(meta["categories"]) == set(rl_categories())
        rows = [json.loads(line) for line in (tmp_path / "rollouts" / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 6
        assert all(r["success"] and r["steps_count"] >= 1 for r in rows)
        assert all((tmp_path / "rollouts" / s["image"]).exists() for r in rows for s in r["steps"])

    asyncio.run(scenario())
    sft = collect_rollouts.export_sft_dataset(
        [json.loads(line) for line in (tmp_path / "rollouts" / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()],
        rollouts_dir=tmp_path / "rollouts",
        out_dir=tmp_path / "sft",
    )
    assert sft["train_records"] > 0
    report, errors = check_dataset(tmp_path / "sft")
    assert not errors, errors
    train_rows = [json.loads(line) for line in (tmp_path / "sft" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(isinstance(r["history"], list) and all(isinstance(x, str) for x in r["history"]) for r in train_rows)
    assert all(r["target"]["action"]["type"] in {"click", "type", "annotate", "key", "done"} for r in train_rows)


def rl_categories():
    from rl_env import TASK_CATEGORIES

    return TASK_CATEGORIES


def test_collection_respects_limits_and_does_not_substitute_a_missing_suite(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_rollouts.load_tasks(tmp_path / "missing", n_tasks=6, seed=0, max_steps=8)

    async def scenario():
        task = generate_tasks(1, max_steps=8)[0]
        result = await collect_rollouts.collect_rollouts(
            [task], collect_rollouts.ScriptedPolicy(), out_dir=tmp_path, max_steps=1,
        )
        row = result["rollouts"][0]
        assert row["steps_count"] == 1 and not row["success"]
        assert row["termination"] == "max_steps"

    asyncio.run(scenario())


def test_scripted_expert_keeps_payload_and_action_consistent(tmp_path):
    async def scenario():
        text = "Send at 10:30 and delete the old draft."
        tasks = [
            EnvTask("n", f"在笔记里写下：{text}", "notes", "notes_exact", {"text": text}),
            EnvTask("m", "Send a message: Star the repo", "message", "message_exact", {"text": "Star the repo"}),
            EnvTask("a", "Open Files", "open_app", "app_open", {"app": "files"}),
        ]
        result = await collect_rollouts.collect_rollouts(tasks, collect_rollouts.ScriptedPolicy(), out_dir=tmp_path)
        assert result["meta"]["successes"] == 3
        for row in result["rollouts"]:
            for step in row["steps"]:
                assert json.loads(step["raw_output"])["action"] == step["action"]

    asyncio.run(scenario())


def test_sft_skips_failed_actions_and_groups_repeated_instructions(tmp_path):
    Image.new("RGB", (32, 24)).save(tmp_path / "screen.jpg")
    bad = dict(step=1, image="screen.jpg", action_ok=False, action={"type": "invalid"})
    good = dict(step=2, image="screen.jpg", action_ok=True, action={"type": "type", "text": "hello"},
                history=[{"describe": "bad action", "ok": False}])
    rows = [dict(task="Write a note: hello", task_id=tid, rollout_id=tid + "-g0",
                 success=True, screen_size=[32, 24], steps=[bad, good]) for tid in ("a", "b", "c", "d")]
    out = tmp_path / "sft"
    meta = collect_rollouts.export_sft_dataset(rows, rollouts_dir=tmp_path, out_dir=out, eval_ratio=0.5)
    assert meta["skipped_failed_actions"] == 4
    assert sorted([meta["train_records"], meta["eval_records"]]) == [0, 4]
    assert not check_dataset(out, strict_splits=True)[1]
    for split in ("train", "eval"):
        for line in (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            assert record["step"] == 2 and "FAILED" in record["history"][0]


def test_extract_preference_pairs_from_same_state():
    base_step = {
        "step": 1,
        "image": "images/state.jpg",
        "prev_image": None,
        "history": [],
        "raw_output": "click 76 124 Notes app icon",
        "reward": 0.1,
    }
    better = {
        "rollout_id": "t1-g0",
        "task_id": "t1",
        "task": "Write a note: hi",
        "category": "notes",
        "total_reward": 1.25,
        "success": True,
        "screen_size": [1280, 800],
        "steps": [
            dict(
                base_step,
                action={"type": "click", "x": 76, "y": 124, "label": "Notes app icon"},
            )
        ],
    }
    worse = {
        "rollout_id": "t1-g1",
        "task_id": "t1",
        "task": "Write a note: hi",
        "category": "notes",
        "total_reward": -0.05,
        "success": False,
        "screen_size": [1280, 800],
        "steps": [
            dict(
                base_step,
                action={"type": "click", "x": 999, "y": 10, "label": "wrong"},
                raw_output="click 999 10 wrong",
                reward=-0.05,
            )
        ],
    }
    pairs = collect_rollouts.extract_preference_pairs([better, worse])
    assert len(pairs) == 1
    p = pairs[0]
    assert p["chosen"]["action"]["x"] == 76 and p["rejected"]["action"]["x"] == 999
    assert p["chosen_reward"] == 1.25 and p["rejected_reward"] == -0.05
    assert p["chosen"]["success"] is True and p["rejected"]["success"] is False
    assert p["history"] == []

    # Identical actions at the same state produce no preference pair.
    same = json.loads(json.dumps(worse))
    same["steps"][0]["action"] = better["steps"][0]["action"]
    assert collect_rollouts.extract_preference_pairs([better, same]) == []


def test_provider_policy_compact_parse_and_temperature():
    async def scenario():
        seen = []

        async def fake_vllm(request: web.Request) -> web.Response:
            body = await request.json()
            seen.append(body)
            return web.json_response(
                {"choices": [{"message": {"content": "click 76 124 Notes app icon\n"}}]}
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", fake_vllm)
        async with TestServer(app) as server:
            task = EnvTask(
                task_id="t_provider",
                instruction="Write a note: hello",
                category="notes",
                verifier="notes_exact",
                params={"text": "hello"},
                max_steps=4,
            )
            env = VerifiableDesktopEnv()
            obs = await env.reset(task)
            policy = collect_rollouts.ProviderPolicy(
                base_url=str(server.make_url("/v1")),
                model="local-omni",
                api_key="local",
                fmt="compact",
                temperature=0.7,
                max_tokens=48,
            )
            try:
                action, raw = await policy.act(obs, task)
                next_obs, _, _, _ = await env.step(action)
                next_obs["prev_screen"] = obs["screen"]
                await policy.act(next_obs, task)
            finally:
                await policy.aclose()
            assert action == {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"}
            assert "click 76 124" in raw
            body = seen[0]
            assert body["temperature"] == 0.7
            assert body["max_tokens"] == 48
            second_blocks = seen[1]["messages"][1]["content"]
            assert sum(b.get("type") == "image_url" for b in second_blocks) == 2
            assert "previous observation" in next(b["text"] for b in second_blocks if b.get("type") == "text")
            assert body["model"] == "local-omni"
            user_blocks = body["messages"][1]["content"]
            text = "".join(b.get("text", "") for b in user_blocks if b.get("type") == "text")
            assert "Write a note: hello" in text
            assert "Screen size: 1280x800 pixels." in text
            assert any(b.get("type") == "image_url" for b in user_blocks)

    asyncio.run(scenario())


def test_collect_rollouts_cli_scripted(tmp_path, capsys):
    out_dir = tmp_path / "rollouts"
    sft_dir = tmp_path / "sft"
    prefs = tmp_path / "prefs.jsonl"
    rc = collect_rollouts.main(
        [
            "--policy",
            "scripted",
            "--n-tasks",
            "1",
            "--seed",
            "0",
            "--out-dir",
            str(out_dir),
            "--sft-out",
            str(sft_dir),
            "--prefs-out",
            str(prefs),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.out
    assert (out_dir / "rollouts.jsonl").exists()
    assert (out_dir / "meta.json").exists()
    assert (sft_dir / "train.jsonl").exists()
    assert prefs.exists()
    summary = json.loads(captured.out[captured.out.find("{") :])
    assert summary["meta"]["rollouts"] == 1
