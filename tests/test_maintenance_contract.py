"""Offline checks for the maintained path, without devices, model downloads or network calls."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from openskydive.cli import build_parser
from openskydive.config import PROVIDER_DEFAULTS
from openskydive.protocol.actions_v2 import NORM_MAX, NORM_MIN

ROOT = Path(__file__).resolve().parents[1]
GUIDES = (
    "README.md",
    "QUICKSTART.md",
    "AGENTS.md",
    "CLAUDE.md",
    "desktop/README.md",
    "assets/README.md",
    "examples/tasks.md",
    "training/README.md",
    *(f"docs/{page.name}" for page in sorted((ROOT / "docs").glob("*.md"))),
)


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_agent_entry_points_share_development_guidelines():
    entry = read("CLAUDE.md")
    assert "@AGENTS.md" in entry.splitlines()
    policy = read("AGENTS.md")
    for guide in (policy, entry):
        assert guide.index("docs/ARCHITECTURE.md") < guide.index("docs/ROUTES.md") < guide.index("docs/ROADMAP.md")
    for contract in ("Turn-based inference", "Continuous sessions", "actions.v2", "vision_only", "English"):
        assert contract in policy


def test_maintenance_guide_links_and_index():
    for name in GUIDES:
        for url in re.findall(r"\]\(([^)\s]+)\)", read(name)):
            path = url.split("#", 1)[0]
            if not path or path.startswith(("https://", "http://", "mailto:")):
                continue
            target = ((ROOT / name).parent / path).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), f"{name} -> {url}"
    index = read("docs/README.md")
    for page in (ROOT / "docs").glob("*.md"):
        if page.name != "README.md":
            assert f"({page.name})" in index, f"Index the purpose and status of {page.name}"


def test_registered_providers_have_one_declared_maintenance_role():
    rows = re.findall(
        r"^\| `([^`]+)` \| (Baseline|Compatible|Experimental|Test) \|",
        read("docs/ROUTES.md"),
        flags=re.MULTILINE,
    )
    assert len(rows) == len(dict(rows)), "Provider classified twice"
    assert set(dict(rows)) == set(PROVIDER_DEFAULTS)
    assert [name for name, role in rows if role == "Baseline"] == ["sglang"]
    assert dict(rows)["mock"] == "Test"


def test_quickstart_uses_the_real_parser_and_isolates_model_trials(capsys):
    # Parse the commands directly so changed flags cannot leave a stale onboarding path.
    parser = build_parser()
    commands = [
        shlex.split(line)[3:]
        for line in read("QUICKSTART.md").splitlines()
        if line.startswith("python -m openskydive ")
    ]
    # argparse prints help and exits before returning a namespace.
    run_help = ["run", "--help"]
    assert run_help in commands
    with pytest.raises(SystemExit) as help_exit:
        parser.parse_args(run_help)
    assert help_exit.value.code == 0 and "--profile" in capsys.readouterr().out
    examples = [parser.parse_args(args) for args in commands if args != run_help]
    servers = [item for item in examples if item.command == "gateway"]
    assert len(servers) == 4 and all(s.host == "127.0.0.1" for s in servers)
    gateway, = [s for s in servers if s.provider == "sglang"]
    omni, = [s for s in servers if s.provider == "local-omni" and not s.compact]
    v4, = [s for s in servers if s.provider == "local-omni" and s.compact]
    speech, = [s for s in servers if s.stt_only]
    assert omni.no_stt and omni.preload and omni.adapter.endswith("lora-v2")
    assert omni.kv_mode == "prefix" and omni.image_max_pixels == 262144
    assert v4.kv_mode == "prefix" and v4.image_max_pixels == 2359296
    assert v4.model.endswith("compact-v2-thinker-fp16") and v4.adapter.endswith("v4-1080-lora")
    assert v4.no_stt and v4.preload and v4.port == omni.port
    assert speech.stt_backend == "sensevoice" and speech.preload
    assert (omni.port, speech.port) == (17880, 17881)
    assert gateway.host == "127.0.0.1"
    assert (gateway.provider, gateway.model) == ("sglang", "local-omni")
    assert gateway.sglang_format == "compact" and gateway.sglang_constrained
    assert gateway.sglang_coord_space == "norm1000" and (NORM_MIN, NORM_MAX) == (0, 999)
    assert gateway.kv_mode == "single" and gateway.stt_backend == "off"
    trials = [item for item in examples if item.command == "run" and not item.demo]
    for trial in trials:
        assert trial.virtual and trial.vision_only and trial.json and not trial.yes and not trial.realtime
        assert trial.max_steps and 0 < trial.max_steps <= 6
    step, = [trial for trial in trials if trial.profile == "step"]
    live, = [trial for trial in trials if trial.profile == "continuous"]
    assert live.gateway_url == f"{omni.host}:{omni.port}"
    assert step.profile == "step" and step.gateway_url == f"{gateway.host}:{gateway.port}"
    direct_trials = {trial.provider: trial for trial in trials if not trial.gateway_url}
    assert set(direct_trials) == {"deepseek", "codex"}
    direct, codex = direct_trials["deepseek"], direct_trials["codex"]
    assert not codex.model and not codex.codex_fast
    assert not codex.base_url and not codex.api_key and not codex.api_key_env
    assert (direct.provider, direct.model) == ("deepseek", "deepseek-flash")
    assert direct.base_url == "https://api.deepseek.com/chat/completions"
    assert direct.api_key_env == "DEEPSEEK_API_KEY" and not direct.api_key and not direct.profile
    scripts = json.loads(read("desktop/package.json"))["scripts"]
    assert "OPENSKYDIVE_MODE=virtual" in scripts["start:virtual"]
    assert "OPENSKYDIVE_VISION_ONLY=1" in scripts["start:virtual"]
    assert "OPENSKYDIVE_MODE=demo" in scripts["start:demo"]


def test_unverified_legacy_media_stay_out_of_product_guides():
    legacy = re.compile(r"(?:demo(?:-star)?\.(?:gif|mp4)|screenshot-(?:approval|demo)\.png)\b", re.I)
    for name in ("README.md", "QUICKSTART.md", "desktop/README.md"):
        assert not legacy.search(read(name)), name


def test_route_guide_and_structured_evidence_are_consistent():
    from statistics import median

    from openskydive.routing import VOICE_INPUTS

    guide = read("docs/ROUTES.md")
    assert all(f"`{voice}`" in guide for voice in VOICE_INPUTS)
    assert "python -m benchmarks.turn_smoke" in read("QUICKSTART.md")
    artifact = "benchmarks/2026-12-16-architecture-a.json"
    assert artifact in read("docs/EVALUATION.md")
    report = json.loads(read(artifact))
    for run in report["runs"]:
        for route, summary in run["summary"].items():
            trials = [t for t in run["samples"] if t["route"] == route]
            assert len(trials) == summary["count"] and sum(t["passed"] for t in trials) == summary["passes"]
            assert median(t["first_action_ms"] for t in trials) == summary["median_first_action_ms"]
            for trial in trials:
                assert trial["first_action_ms"] <= trial["done_ms"]
                assert not trial["passed"] or (
                    not trial["error_codes"] and not trial["human_requests"] and trial["status"] == "done"
                )


@pytest.mark.parametrize("revision", ["v4", "neutral"])
def test_continuous_media_evidence_distinguishes_packet_delivery_from_model_work(revision):
    from statistics import median

    from benchmarks.continuous_smoke import valid

    name = "benchmarks/2026-12-17-continuous.json"
    evaluation = read("docs/EVALUATION.md")
    assert name in evaluation and name in read("docs/README.md")
    report = json.loads(read(name))
    policy = report[revision]
    earlier = (report["v2"]["omni_e1"], report["holo4"]["e1"]) if revision == "v4" else ()
    for run in (policy["e1"], policy["full_hd"], *earlier):
        assert run["pcm_sha256"] == policy["e1"]["pcm_sha256"]
        assert len(run["trials"]) == 6 * len(run["summary"])
        for lane, both in run["summary"].items():
            for moving, label in enumerate(("static", "changing")):
                group = [r for r in run["trials"] if r["lane"] == lane and r["moving"] == bool(moving)]
                stats = both[label]
                assert len(group) == stats["count"] == stats["valid"] == 3
                assert sum(t["hit"] for t in group) == stats["hits"]
                assert median(t["proposal_after_endpoint_ms"] for t in group) == stats["median_ms"]
                for trial in group:
                    assert trial["valid"] and valid(trial, run["audio_samples"])
                    x, y = trial["point"]
                    x1, y1, x2, y2 = trial.get("target_xyxy", [650, 245, 880, 355])
                    assert trial["hit"] == (trial["action"] == "click" and x1 <= x <= x2 and y1 <= y <= y2)
    for key in ("e1", "full_hd"):
        run = policy[key]
        assert run["script_sha256"] == policy["source_sha256_lf"]["benchmarks/continuous_smoke.py"]
        for trial in run["trials"]:
            assert trial["screen_size"] == trial["wire_size"]
            if trial["lane"] == "native":
                prefixes = trial["prefilled_sample_counts_before_endpoint"]
                assert len(prefixes) >= 2 and prefixes == sorted(set(prefixes))
                assert all(t["point"] == trial["point"] for t in run["trials"]
                           if t["lane"] == "deferred" and t["moving"] == trial["moving"])
            if trial["moving"] and trial["lane"] != "clip":
                assert trial["new_frames_processed_during_request"] >= 1


@pytest.mark.parametrize("revision", ["v4", "neutral"])
def test_continuous_tasks_use_matched_fixtures_and_count_failed_completions(revision):
    from statistics import median

    report = json.loads(read("benchmarks/2026-12-17-continuous.json"))
    runs = report[revision]["e2"]
    keyboard, native, stream = (runs[name]["trials"] for name in ("keyboard", "native", "stream"))
    for key, raw, recognized in zip(keyboard, native, stream, strict=True):
        assert key["task"] == raw["task"] == recognized["task"]
        assert raw["pcm_sha256"] == recognized["pcm_sha256"]
        assert raw["voice"] == "native" and recognized["voice"] == "stream"
        assert "recognition_ms" not in raw and recognized["recognition_ms"] >= 0
    earlier = (report["v2"]["omni_e2"], report["holo4"]["keyboard"]) if revision == "v4" else ()
    for run in (*runs.values(), *earlier):
        trials = run["trials"]
        assert len(trials) == 10 and run["level"] == "E2"
        for name, group in (("base", trials[:6]), ("variants", trials[6:]), ("all", trials)):
            assert run[name] == {
                "count": len(group), "passes": sum(t["passed"] for t in group),
                "median_first_action_ms": median(
                    t["first_action_ms"] for t in group if t["first_action_ms"] is not None
                ),
            }
        for trial in trials:
            if trial["passed"]:
                assert trial["status"] == "done" and not trial["error_codes"] and not trial["human_requests"]
    assert any(not trial["passed"] and trial["status"] == "done" for trial in native)
    paired = report[revision]["observations"]["paired"]
    for lane in ("native", "stream"):
        cases = [r for r in paired["trials"] if r["lane"] == lane and r["request"] != "silence"]
        assert len(cases) == 8
        for case in cases:
            assert case["hit"] == (case["side"] == case["expected"])


def test_continuous_silence_is_rejected_at_both_boundaries():
    report = json.loads(read("benchmarks/2026-12-17-continuous.json"))
    guard = report["v4"]["observations"]["paired"]["after_guard"]
    assert {r["client_check"] for r in guard["silent"]} == {True, False}
    assert all(r["end_rejected"] and r["goal_rejected"] and not r["bind_count"] for r in guard["silent"])
    assert guard["reopened"]["hit"]


def test_neutral_prompt_replay_keeps_matched_inputs_and_scores_only_final_requests():
    from benchmarks.turn_smoke import on_icon

    report = json.loads(read("benchmarks/2026-12-17-continuous.json"))
    current = report["neutral"]
    a, b = current["a"], current["e2"]
    original = report["v4"]["e2"]["native"]["trials"]
    matched = a["matched_replay"]
    repeats = [matched[name][route] for name in ("first", "repeat") for route in ("step", "direct")]
    for i, task in enumerate(original):
        for records in (*a["keyboard"].values(), a["stream"], *repeats, *(run["trials"] for run in b.values())):
            assert len(records) == len(original) and records[i]["task"] == task["task"]
            if records[i].get("voice"):
                assert records[i]["pcm_sha256"] == task["pcm_sha256"]
            if records[i]["first_action_ms"] is None:
                assert not records[i]["actions"] and not records[i]["passed"]
        for records in repeats:
            assert records[i]["voice"] == "stream" and records[i]["recognition_ms"] >= 0

    scenes = current["observations"]
    bounds = scenes["paired"]["bounds"]
    for key in ("before", "after"):
        trials = scenes["persistent"][key]
        assert sum(bool(t["interrupted"]) for t in trials) == 3
        for trial in trials:
            side = "left" if trial["request"] in {"left", "red"} else "right"
            assert trial["marker"]["type"] == "annotate"
            assert trial["hit"] == on_icon(trial["marker"], bounds[side])


def test_omni_recheck_distinguishes_invalid_replies_from_outages():
    current = json.loads(read("benchmarks/2026-12-17-continuous.json"))["neutral"]
    trials = current["after_decode_guard"]["trials"]
    cases = {(lane, i) for lane in current["e2"] for i in range(1, 11)}
    reclassified = set()
    for t in trials:
        key = t["lane"], t["case"]
        cases.remove(key)
        original = current["e2"][t["lane"]]["trials"][t["case"] - 1]
        assert (t["first_action_ms"] is not None) == bool(original["actions"])
        if original["error_codes"] != t["error_codes"]:
            assert original["error_codes"] == ["model_unavailable"]
            assert t["error_codes"] == ["invalid_action"] and not original["passed"]
            reclassified.add(key)
    assert not cases and reclassified == {("native", 3), ("stream", 7)}
