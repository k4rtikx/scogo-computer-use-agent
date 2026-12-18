"""Memory options for private Qwen2.5-Omni training models."""

from __future__ import annotations

from typing import Any


def response_logits(model: Any, inputs: dict[str, Any], prompt_length: int) -> Any:
    """Project just the states predicting the completion, with the causal shift.

    Both supported Thinker layouts project *all* states in the generation
    wrapper. Keep its normal multimodal forward, PEFT and autograd. The last
    prompt state predicts the first response token. The final response state
    has no training target. Use only in the single-threaded training loop.
    """
    ids = inputs["input_ids"]
    n = ids.shape[1]
    if not 0 < prompt_length < n or "labels" in inputs:
        raise ValueError("expected a prompt plus a nonempty completion, without labels")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = getattr(base, "lm_head", None)
    if head is None:
        raise ValueError("response-only projection requires a Thinker lm_head")

    def select_states(_head: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        hidden = args[0]
        if hidden.ndim != 3 or hidden.shape[:2] != ids.shape:
            raise ValueError("unexpected Thinker lm_head input shape")
        return (hidden[:, prompt_length - 1 : -1, :], *args[1:])

    handle = head.register_forward_pre_hook(select_states)
    try:
        logits = model(**inputs).logits
    finally:
        handle.remove()
    if logits.ndim != 3 or logits.shape[:2] != (ids.shape[0], n - prompt_length):
        raise ValueError("unexpected response logit shape")
    return logits


def response_loss(model: Any, batch: dict[str, Any]) -> Any:
    """Same shifted, unweighted token cross-entropy as the Thinker SFT loss."""
    import torch.nn.functional as F

    inputs = dict(batch)
    labels = inputs.pop("labels")
    if labels.shape != inputs["input_ids"].shape or labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError("expected one labelled sequence")
    active = (labels[0] != -100).nonzero()
    if not len(active):
        raise ValueError("no supervised response tokens")
    start = int(active[0, 0])
    logits = response_logits(model, inputs, start)
    return F.cross_entropy(logits[0].float(), labels[0, start:].long(), ignore_index=-100)
