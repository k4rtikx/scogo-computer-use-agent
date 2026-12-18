import asyncio
import json

from openskydive.actions import Action
from openskydive.monitor import TwoTierSafety
from openskydive.safety import SafetyPolicy


def test_pointer_labels_and_point_context():
    p = SafetyPolicy("balanced")
    assert p.assess(Action(type="click", x=1, y=1, label="Send message to Skydive Team")).decision == "confirm"
    assert p.assess(Action(type="click", x=1, y=1, label="Message compose box")).decision == "allow"
    assert p.assess(Action(type="click", x=1, y=1, label="Delete roadmap.md permanently")).decision == "confirm"
    assert p.assess(Action(type="click", x=1, y=1, label="Pay now")).decision == "confirm"
    v = p.assess(Action(type="click", x=1, y=1, label="Open"), point_context="Messages: Send button (sends a message)")
    assert v.decision == "confirm" and v.category == "external"
    star = p.assess(
        Action(type="click", x=1, y=1, label="Star wr-web/openskydive on GitHub"),
        point_context="GitHub: Star button for wr-web/openskydive (1,284 stars — stars the repository publicly)",
    )
    assert star.decision == "confirm" and star.category == "external"
    assert p.assess(Action(type="click", x=1, y=1, label="Start the app")).decision == "allow"
    assert p.assess(Action(type="move", x=1, y=1)).decision == "allow"
    assert p.assess(Action(type="scroll", amount=3)).decision == "allow"


def test_typed_commands_blocked_or_confirmed():
    p = SafetyPolicy("balanced")
    assert p.assess(Action(type="type", text="rm -rf /")).decision == "block"
    assert p.assess(Action(type="type", text="format c:")).decision == "block"
    assert p.assess(Action(type="type", text="):(){ :|:& };:")).decision == "block"
    assert p.assess(Action(type="type", text="rm -rf /tmp/build")).decision == "confirm"
    assert p.assess(Action(type="type", text="please send the report when ready")).decision == "allow"
    assert p.assess(Action(type="key", keys="ctrl+s")).decision == "allow"
    assert p.assess(Action(type="key", keys="alt+f4")).decision == "confirm"


def test_policy_strict_and_permissive():
    strict = SafetyPolicy("strict")
    assert strict.assess(Action(type="click", x=1, y=1, label="Notes app icon")).decision == "confirm"
    assert strict.assess(Action(type="type", text="hello")).decision == "confirm"
    assert strict.assess(Action(type="move", x=2, y=2)).decision == "allow"
    assert strict.assess(Action(type="type", text="rm -rf /")).decision == "block"

    perm = SafetyPolicy("permissive")
    assert perm.assess(Action(type="click", x=1, y=1, label="Send message")).decision == "allow"
    assert perm.assess(Action(type="click", x=1, y=1, label="Delete file")).decision == "confirm"
    assert perm.assess(Action(type="click", x=1, y=1, label="Pay invoice")).decision == "confirm"
    assert perm.assess(Action(type="type", text="rm -rf /")).decision == "block"


def test_sensitive_app_escalates():
    p = SafetyPolicy("balanced")
    v = p.assess(Action(type="click", x=1, y=1, label="Button"), active_window="1Password")
    assert v.decision == "confirm" and v.category == "sensitive_app"
    assert p.assess(Action(type="click", x=1, y=1, label="Button"), active_window="Notepad").decision == "allow"
    assert p.assess(Action(type="move", x=1, y=1), active_window="Terminal").decision == "allow"
    perm = SafetyPolicy("permissive")
    assert perm.assess(Action(type="click", x=1, y=1, label="Button"), active_window="1Password").decision == "allow"


class FakeMonitor:
    def __init__(self, response: str | Exception):
        self.response = response
        self.calls = 0

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_two_tier_escalation_and_fail_safe():
    action = Action(type="click", x=1, y=1, label="Send message to Skydive Team")
    policy = SafetyPolicy("balanced")

    blocked = FakeMonitor(json.dumps({"decision": "block", "category": "external", "reason": "Exfiltration risk."}))
    verdict, trace = asyncio.run(TwoTierSafety(policy, monitor_provider=blocked, mode="auto").assess(action, task="t", point_context="Send button"))
    assert verdict.decision == "block"
    assert len(trace) == 2 and trace[1]["tier"] == 2

    allowing = FakeMonitor(json.dumps({"decision": "allow", "category": "benign", "reason": "Seems fine."}))
    verdict, trace = asyncio.run(TwoTierSafety(policy, monitor_provider=allowing, mode="auto").assess(action))
    # Tier 2 can never relax a tier-1 confirmation.
    assert verdict.decision == "confirm"

    failing = FakeMonitor(RuntimeError("timeout"))
    verdict, trace = asyncio.run(TwoTierSafety(policy, monitor_provider=failing, mode="auto").assess(action))
    assert verdict.decision == "confirm"
    assert trace[1]["decision"] == "unavailable"

    benign = Action(type="click", x=1, y=1, label="Notes app icon")
    spy = FakeMonitor(json.dumps({"decision": "block"}))
    verdict, trace = asyncio.run(TwoTierSafety(policy, monitor_provider=spy, mode="auto").assess(benign))
    assert verdict.decision == "allow"
    assert spy.calls == 0  # fast path never calls the reasoning monitor

    off = FakeMonitor(json.dumps({"decision": "block"}))
    verdict, _ = asyncio.run(TwoTierSafety(policy, monitor_provider=off, mode="off").assess(action))
    assert verdict.decision == "confirm" and off.calls == 0
