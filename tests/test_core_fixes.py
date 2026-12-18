import asyncio
import sqlite3

import pytest

from openskydive.actions import Action, ActionError, normalize_action, parse_plan
from openskydive.monitor import TwoTierSafety
from openskydive.config import Settings, load_settings, save_settings
from openskydive.safety import SafetyPolicy
from openskydive.store import Store


def test_normalize_rejects_non_finite_numbers():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ActionError):
            normalize_action({"type": "click", "x": bad, "y": 1})
    with pytest.raises(ActionError):
        parse_plan('{"action":{"type":"wait","duration_ms":NaN}}')


def test_trailing_comma_cleanup_preserves_commas_inside_strings():
    raw = '{"thought":"t","action":{"type":"type","text":"a,}"},}'
    plan = parse_plan(raw)
    assert plan.action.type == "type"
    assert plan.action.text == "a,}"


def test_extract_json_object_skips_non_json_code_fence():
    raw = 'Example:\n```python\nx = 1\n```\nAction:\n```json\n{"action":{"type":"done","text":"ok"}}\n```'
    plan = parse_plan(raw)
    assert plan.action.type == "done"
    assert plan.action.text == "ok"


def test_block_precedence_over_sensitive_app():
    for policy in ("balanced", "strict"):
        verdict = SafetyPolicy(policy).assess(
            Action(type="type", text="rm -rf /"),
            active_window="Windows Terminal",
        )
        assert verdict.decision == "block"
        assert verdict.category == "catastrophic"


def test_sensitive_app_short_tokens_use_word_boundaries():
    policy = SafetyPolicy("balanced")
    assert policy.assess(Action(type="click", x=1, y=1, label="Button"), active_window="Newsletter - Mail").decision == "allow"
    assert policy.assess(Action(type="click", x=1, y=1, label="Button"), active_window="Guacamole Client").decision == "allow"
    assert policy.assess(Action(type="click", x=1, y=1, label="Button"), active_window="WSL - Ubuntu").decision == "confirm"
    assert policy.assess(Action(type="click", x=1, y=1, label="Button"), active_window="UAC Settings").decision == "confirm"


def test_key_risk_aliases_and_rm_flag_variants():
    policy = SafetyPolicy("balanced")
    assert policy.assess(Action(type="key", keys="ctrl+alt+del")).decision == "confirm"
    assert policy.assess(Action(type="key", keys="control + alt + delete")).decision == "confirm"
    assert policy.assess(Action(type="key", keys="win+r")).decision == "confirm"
    assert policy.assess(Action(type="key", keys="ctrl+s")).decision == "allow"

    assert policy.assess(Action(type="type", text="rm -r -f /")).decision == "block"
    assert policy.assess(Action(type="type", text="rm -rf --no-preserve-root /")).decision == "block"
    blocked = policy.assess(Action(type="type", text="rm -rf /")).decision
    assert blocked == "block"
    confirm = policy.assess(Action(type="type", text="rm -v -r -f /tmp/build"))
    assert confirm.decision == "confirm" and confirm.category == "destructive"


def test_settings_normalizes_bad_numbers_and_whitespace_key_falls_back_to_env(monkeypatch):
    settings = Settings(fps="bad", max_steps="nope", cursor_speed="bad", budget_tokens="bad", annotate_ttl_ms="bad")
    assert settings.fps == 4
    assert settings.max_steps == 40
    assert settings.cursor_speed == 0
    assert settings.budget_tokens == 0
    assert settings.annotate_ttl_ms == 4000

    weird = Settings(
        provider=["bad"],
        policy=["bad"],
        monitor=["bad"],
        memory_enabled="false",
        stream_actions="0",
    )
    assert weird.provider == "openai"
    assert weird.policy == "balanced"
    assert weird.monitor == "auto"
    assert weird.memory_enabled is False
    assert weird.stream_actions is False

    monkeypatch.setenv("OPENSKYDIVE_TEST_KEY", "from-env")
    settings = Settings(provider="openai", api_key="   ", api_key_env="OPENSKYDIVE_TEST_KEY")
    assert settings.effective_api_key == "from-env"
    public = settings.public_dict()
    assert public["api_key"] == ""
    assert public["has_api_key"] is True
    assert public["api_key_source"] == "env:OPENSKYDIVE_TEST_KEY"


def test_save_settings_round_trip_leaves_no_temp_files(tmp_path):
    path = tmp_path / "config.json"
    original = Settings(provider="mock", fps=9, api_key="secret")
    save_settings(original, path)
    loaded = load_settings(path)
    assert loaded.provider == "mock"
    assert loaded.fps == 9
    assert loaded.api_key == "secret"
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_settings_update_preserves_masked_api_key():
    settings = Settings(provider="openai", api_key="secret")
    settings.update({"api_key": "••••••••", "policy": "strict"})
    assert settings.api_key == "secret"
    assert settings.policy == "strict"
    settings.update({"api_key": "********"})
    assert settings.api_key == "secret"
    settings.update({"api_key": ""})
    assert settings.api_key == ""


def test_store_sessions_usage_events_and_memories(tmp_path):
    store = Store(tmp_path / "core.db")
    try:
        store.create_session("s1", "task", mode="virtual", provider="mock", model="m", started_at=100.0)
        store.update_session("s1", input_tokens=4, output_tokens=6, step_count=2)
        store.add_event("s1", "action", {"n": 1}, ts=101.0)
        session = store.get_session("s1")
        assert session["input_tokens"] == 4 and session["output_tokens"] == 6
        assert store.total_usage() == {"input_tokens": 4, "output_tokens": 6}
        events = store.get_events("s1")
        assert len(events) == 1 and events[0]["data"] == {"n": 1}
        assert store.mark_stale_running() == 1
        assert store.get_session("s1")["status"] == "interrupted"
        mem = store.add_memory("  prefers dark mode  ")
        assert mem["text"] == "prefers dark mode"
        assert store.list_memories_text() == ["prefers dark mode"]
        assert store.delete_memory(mem["id"]) is True
        assert store.delete_memory(mem["id"]) is False
    finally:
        store.close()


def test_failed_progress_update_rolls_back_action(tmp_path):
    store = Store(tmp_path / "rollback.db")
    try:
        store.create_session("s1", "test", mode="virtual", provider="mock", model="m")
        store._conn.execute("""
            CREATE TRIGGER reject_progress BEFORE UPDATE ON sessions
            BEGIN SELECT RAISE(ABORT, 'update rejected'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="update rejected"):
            store.add_event("s1", "action", {"step": 1}, progress=(1, 2, 3))
        assert store.get_events("s1") == []
        assert store.get_session("s1")["step_count"] == 0
    finally:
        store.close()


def test_cli_default_command_accepts_serve_flags(monkeypatch):
    import openskydive.cli as cli

    captured = {}

    async def fake_run_server(args):
        captured["command"] = args.command
        captured["port"] = args.port
        captured["no_open"] = args.no_open
        return 0

    monkeypatch.setattr(cli, "_run_server", fake_run_server)
    assert cli.main(["--port", "9123", "--no-open"]) == 0
    assert captured == {"command": "serve", "port": 9123, "no_open": True}


def test_bench_run_one_cleans_up_temp_directory(monkeypatch, tmp_path):
    import openskydive.bench as bench

    work = tmp_path / "bench-work"

    def fake_mkdtemp(prefix=""):
        work.mkdir(parents=True, exist_ok=True)
        return str(work)

    monkeypatch.setattr(bench.tempfile, "mkdtemp", fake_mkdtemp)
    task = bench.BenchTask("note", "Write a note: bench cleanup", lambda d: d.notes_text == "bench cleanup")
    result = asyncio.run(bench.run_one(task))
    assert result["success"] is True
    assert not work.exists()


class _SlowMonitor:
    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        await asyncio.sleep(1)
        return '{"decision":"allow"}'


class _AllowMonitor:
    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        return '{"decision":"allow","category":"benign","reason":"fine"}'


def test_monitor_timeout_fails_safe_and_never_relaxes_block():
    policy = SafetyPolicy("balanced")
    action = Action(type="click", x=1, y=1, label="Send message to Skydive Team")
    verdict, trace = asyncio.run(
        TwoTierSafety(policy, monitor_provider=_SlowMonitor(), mode="auto", timeout=0.01).assess(action)
    )
    assert verdict.decision == "confirm"
    assert trace[1]["decision"] == "unavailable"

    blocked = Action(type="type", text="rm -rf /")
    verdict, _ = asyncio.run(
        TwoTierSafety(policy, monitor_provider=_AllowMonitor(), mode="auto").assess(blocked)
    )
    assert verdict.decision == "block"
