"""Shared gradient accumulation and scheduling for LoRA and GRPO."""

from __future__ import annotations

import math
from typing import Any


def build_cosine_scheduler(
    optimizer: Any,
    *,
    total_steps: int,
    warmup_fraction: float = 0.05,
    min_lr_ratio: float = 0.0,
) -> Any:
    """Cosine schedule whose very first optimizer step always has a nonzero LR.

    ``transformers.get_cosine_schedule_with_warmup(num_warmup_steps>=1)``
    starts at LR 0, so a single-step run (or the first step of any run) applies
    a zero learning rate while reporting an update. Here warmup starts at
    ``1/warmup_steps`` of the base LR and never schedules 0 on step 0; when
    ``total_steps == 1`` the full base LR is used.
    """
    import torch

    total_steps = max(1, int(total_steps))
    if total_steps <= 1:
        warmup_steps = 0
    else:
        warmup_steps = max(0, min(int(total_steps * float(warmup_fraction)), total_steps - 1))

    def lr_lambda(step: int) -> float:
        step = max(0, int(step))
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(float(min_lr_ratio), cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def apply_gradients(
    optimizer: Any, scheduler: Any, scaler: Any, *, valid: int, divisor: int,
) -> str | None:
    """Apply one mean gradient, returning a reason if the update was skipped.

    Each backward call divided its loss by divisor. Correct for skipped losses
    and short batches before clipping. Advance the schedule only with the model.
    """
    import torch

    try:
        if not valid:
            return "no_finite_loss"
        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if not params:
            return "no_gradients"
        if scaler is not None:
            scaler.unscale_(optimizer)
        if valid != divisor:
            for p in params:
                p.grad.mul_(divisor / valid)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            if scaler is not None:
                scaler.update()
            return "nonfinite_gradients"
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        return None
    finally:
        optimizer.zero_grad(set_to_none=True)
