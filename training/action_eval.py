"""Shared action parsing and scoring for training and offline evaluation."""

from __future__ import annotations

from typing import Any

from openskydive.actions import Action, ActionError, ParsedPlan, parse_plans, rescale_action_to_screen
from openskydive.compact import parse_compact_commands
from training.check_dataset import geometry_error

ACTION_KEYS = {
    "click": ("type", "x", "y"),
    "double_click": ("type", "x", "y"),
    "right_click": ("type", "x", "y"),
    "type": ("type", "text"),
    "open_app": ("type", "text"),
    "key": ("type", "keys"),
    "annotate": ("type", "shape", "x", "y", "to_x", "to_y", "text"),
    "drag": ("type", "x", "y", "to_x", "to_y", "path"),
    "done": ("type", "text"),
    "ask": ("type", "text"),
    "move": ("type", "x", "y"),
    "scroll": ("type", "x", "y", "amount"),
    "wait": ("type", "duration_ms"),
}


def norm(action: dict[str, Any]) -> dict[str, Any]:
    """Compare functional fields, ignoring optional click label wording."""
    t = action.get("type")
    out = {key: action.get(key) for key in ACTION_KEYS.get(t, ("type",))}
    if t in {"click", "double_click", "right_click"}:
        for axis in ("x", "y"):
            if isinstance(out[axis], (int, float)):
                out[axis] = int(round(out[axis]))
    return out


def parse_predictions(raw: str, frame: tuple[int, int], *, compact: bool) -> list[ParsedPlan]:
    """Validate the original model coordinates before scaling or runtime clipping."""
    if compact:
        plans = [ParsedPlan(action=a) for a in parse_compact_commands(raw, None, None)]
    else:
        plans = parse_plans(raw)
    if not plans:
        raise ActionError("empty action response")
    for plan in plans:
        error = geometry_error(plan.action, *frame)
        if error:
            raise ActionError(error)
    return plans


def first_action(
    raw: str, frame: tuple[int, int], *, compact: bool, screen: tuple[int, int] | None = None,
) -> Action:
    action = parse_predictions(raw, frame, compact=compact)[0].action
    return rescale_action_to_screen(action, frame, screen) if screen is not None else action
