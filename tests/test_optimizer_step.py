"""Scheduler and gradient-step edge cases (single-step LR must be nonzero)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from optimizer_step import apply_gradients, build_cosine_scheduler  # noqa: E402


def test_single_step_schedule_uses_nonzero_lr_and_changes_parameters():
    torch = pytest.importorskip("torch")
    param = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([param], lr=0.1)
    scheduler = build_cosine_scheduler(optimizer, total_steps=1)
    optimizer.zero_grad()
    (0.5 * param * param).backward()  # grad = 1.0 (inside clip norm 1.0)
    used_lr = float(optimizer.param_groups[0]["lr"])
    assert used_lr == pytest.approx(0.1)
    reason = apply_gradients(optimizer, scheduler, None, valid=1, divisor=1)
    assert reason is None
    assert param.item() == pytest.approx(0.9)
    # After the step the scheduler has moved on; the recorded used_lr is what mattered.
    assert scheduler.get_last_lr()[0] < used_lr


def test_cosine_schedule_never_uses_zero_lr_during_training():
    torch = pytest.importorskip("torch")
    for total in (2, 10, 100):
        param = torch.nn.Parameter(torch.tensor(0.5))
        optimizer = torch.optim.SGD([param], lr=0.1)
        scheduler = build_cosine_scheduler(optimizer, total_steps=total)
        lrs = []
        for _ in range(total):
            lrs.append(float(optimizer.param_groups[0]["lr"]))
            optimizer.step()
            scheduler.step()
        assert all(lr > 0.0 for lr in lrs), (total, lrs)
        assert lrs[0] > 0.0
