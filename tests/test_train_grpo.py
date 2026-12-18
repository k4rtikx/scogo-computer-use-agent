"""Lightweight tests for the DeepSeek-style GRPO trainer helpers."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import train_grpo  # noqa: E402


def test_grpo_never_substitutes_a_missing_task_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_grpo.load_tasks(tmp_path / "missing", n_tasks=6, seed=0, max_episode_steps=6)


def test_grpo_equal_rewards_have_no_optimizer_step(tmp_path):
    stats = train_grpo.grpo_update(
        rollouts=[({"steps": [{"parse_ok": True}]}, 0.0)],
        model=None, processor=None, optimizer=None, scheduler=None, scaler=None,
        args=SimpleNamespace(smoke_force_update=False), work_dir=tmp_path, device=None, dtype=None,
    )
    assert not stats["updated"] and stats["valid_turns"] == 0
    assert stats["parse_rate"] == 1.0


def test_grpo_skips_nonfinite_updates_and_averages_only_valid_turns(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(train_grpo, "torch", torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = SimpleNamespace(smoke_force_update=False, compact=True, clip_eps=0.2, kl_coef=0.0)

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.zeros(2, device=device))

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(logits=self.scores.expand(1, input_ids.shape[1], 2))

    def prompt(*args, **kwargs):
        ids = torch.ones((1, 1), dtype=torch.long, device=device)
        return {"input_ids": ids, "attention_mask": ids}

    monkeypatch.setattr(train_grpo, "encode_prompt", prompt)
    model = TinyPolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    initial_epoch = scheduler.last_epoch
    good = {"record": {"task": "test"}, "parse_ok": True, "completion_ids": torch.tensor([[1]]),
            "old_logprobs": torch.tensor([[-math.log(2)]])}
    bad = dict(good, old_logprobs=torch.tensor([[float("nan")]]))

    def update(*steps):
        return train_grpo.grpo_update(
            rollouts=[({"steps": steps}, 1.0)], model=model, processor=None, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, args=args, work_dir=tmp_path, device=device, dtype=torch.float32,
        )

    skipped = update(bad)
    assert not skipped["updated"] and skipped["skip_reason"] == "no_finite_loss"
    assert skipped["nonfinite_turns"] == 1
    hook = model.scores.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    assert not update(good)["updated"]
    hook.remove()
    assert scheduler.last_epoch == initial_epoch and model.scores.tolist() == [0, 0]
    assert not model.training and model.scores.grad is None
    stats = update(bad, good)
    assert stats["nonfinite_turns"] == 1
    assert stats["updated"] and stats["valid_turns"] == 1 and stats["loss"] == -1.0
    assert scheduler.last_epoch == initial_epoch + 1
    assert stats["lr"] == pytest.approx(0.1)
    assert scheduler.get_last_lr()[0] == pytest.approx(0.01)
    assert model.scores.tolist() == pytest.approx([-0.05, 0.05])


def test_grpo_cleanup_owns_only_its_scratch_directory(tmp_path):
    original = tmp_path / "existing.txt"
    original.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="aborted"):
        with train_grpo.rollout_directory(str(tmp_path), keep=False) as work:
            assert work.parent == tmp_path
            (work / "scratch").write_bytes(b"generated")
            raise RuntimeError("aborted")
    assert not work.exists()
    assert original.read_text(encoding="utf-8") == "keep"
    with train_grpo.rollout_directory(str(tmp_path), keep=True) as kept:
        (kept / "saved").write_bytes(b"retained")
    assert (kept / "saved").read_bytes() == b"retained"
    assert original.read_text(encoding="utf-8") == "keep"


def test_group_advantages_are_zero_sum_and_normalized():
    adv = train_grpo.group_advantages([1.0, 2.0, 3.0])
    assert abs(sum(adv)) < 1e-9
    assert math.isclose(adv[0], -1.0 / (math.sqrt(2.0 / 3.0) + 1e-4), rel_tol=1e-6)
    assert math.isclose(adv[2], 1.0 / (math.sqrt(2.0 / 3.0) + 1e-4), rel_tol=1e-6)
    # Identical rewards (all-success or all-failure group) have no signal.
    assert train_grpo.group_advantages([1.25, 1.25, 1.25]) == [0.0, 0.0, 0.0]
    assert train_grpo.group_advantages([]) == []


def test_clipped_surrogate_matches_grpo_objective():
    # ratio inside clip range uses unclipped objective
    assert math.isclose(train_grpo.clipped_surrogate_scalar(1.1, 2.0, 0.2), 2.2)
    # positive advantage: clipping caps upside at 1.2
    assert math.isclose(train_grpo.clipped_surrogate_scalar(1.5, 2.0, 0.2), 2.4)
    # negative advantage: clipping caps downside / keeps pessimistic branch
    assert math.isclose(train_grpo.clipped_surrogate_scalar(0.5, -2.0, 0.2), -1.6)
    assert math.isclose(train_grpo.clipped_surrogate_scalar(0.5, 2.0, 0.2), 1.0)


def test_parse_model_action_compact_and_json():
    action = train_grpo.parse_model_action("click 76 124 Notes app icon\n", (1280, 800), compact=True)
    assert action == {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"}
    assert train_grpo.parse_model_action("not a command", (1280, 800), compact=True) is None
    # Out-of-frame coordinates must be rejected, never clamped, matching eval_real_l2.
    assert train_grpo.parse_model_action("click 1400 100 Notes", (1280, 800), compact=True) is None
    assert train_grpo.parse_model_action("click -1 100 Notes", (1280, 800), compact=True) is None
    assert train_grpo.parse_model_action("click 1280 799 Notes", (1280, 800), compact=True) is None
    assert train_grpo.parse_model_action("click 1279 799 Notes", (1280, 800), compact=True) is not None
    assert train_grpo.parse_model_action(
        '{"action":{"type":"click","x":1400,"y":100,"label":"Notes"}}', (1280, 800), compact=False
    ) is None
    json_action = train_grpo.parse_model_action(
        '{"thought":"t","action":{"type":"click","x":10,"y":20,"label":"Save"}}',
        (1280, 800),
        compact=False,
    )
    assert json_action["type"] == "click" and json_action["x"] == 10
    assert train_grpo.parse_model_action("", (1280, 800), compact=True) is None


def test_history_to_strings_and_cli_help():
    hist = [
        {"step": 1, "action": {"type": "click"}, "describe": "click Notes app icon", "ok": True, "detail": "Opened Notes."},
        "already a string",
    ]
    assert train_grpo.history_to_strings(hist) == ["click Notes app icon -> ok: Opened Notes.", "already a string"]
    proc = subprocess.run(
        [sys.executable, str(TRAINING_DIR / "train_grpo.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "--group-size" in proc.stdout and "--kl-coef" in proc.stdout

def test_distill_majority_vote_filter():
    import distill_teacher
    from openskydive.actions import Action, ParsedPlan

    good = ParsedPlan(action=Action(type="click", x=10, y=20, label="OK"))
    same = ParsedPlan(action=Action(type="click", x=10, y=20, label="OK"), thought="different thought")
    other = ParsedPlan(action=Action(type="click", x=90, y=80, label="Other"))
    chosen, agreement = distill_teacher.select_majority_plan([good, same, other], threshold=0.6)
    assert chosen is not None and abs(agreement - 2 / 3) < 1e-9
    assert chosen.action.x == 10
    none_plan, low = distill_teacher.select_majority_plan(
        [good, other, ParsedPlan(action=Action(type="done", text="x"))], threshold=0.6
    )
    assert none_plan is None and abs(low - 1 / 3) < 1e-9
    one, agree = distill_teacher.select_majority_plan([other], threshold=0.6)
    assert one is other and agree == 1.0

