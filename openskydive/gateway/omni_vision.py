"""Batch independent local windows in the opt-in Qwen2.5-Omni CUDA path."""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any

logger = logging.getLogger(__name__)


def _groups(torch: Any, offsets: tuple[int, ...], device: Any) -> list:
    """Pack equal-length windows. Each token belongs to exactly one batch row."""
    if not offsets or offsets[0] != 0:
        raise ValueError("Expected vision offsets starting at zero")
    bins: dict[int, list[int]] = {}
    for start, stop in zip(offsets, offsets[1:]):
        if stop <= start:
            raise ValueError("Invalid vision window")
        bins.setdefault(stop - start, []).extend(range(start, stop))
    # A uniform grid can be reshaped without gathering or scattering.
    return [(size, None if len(bins) == 1 else torch.tensor(order, device=device)) for size, order in bins.items()]


def _attention(torch: Any, q: Any, k: Any, v: Any, groups: list, scale: float) -> Any:
    tokens, heads, dim = v.shape
    result = torch.empty_like(v) if len(groups) > 1 else None
    for size, index in groups:
        packed = [
            (t if index is None else t.index_select(0, index)).reshape(-1, size, heads, dim).transpose(1, 2)
            for t in (q, k, v)
        ]
        scores = torch.nn.functional.scaled_dot_product_attention(*packed, scale=scale, is_causal=False)
        values = scores.transpose(1, 2).reshape(-1, heads, dim)
        if index is None:
            return values.reshape(tokens, -1)
        result.index_copy_(0, index, values)
    return result.reshape(tokens, -1)


class _WindowBatch:
    """One plan per serialized model. Retain only integer indices between frames."""

    def __init__(self, torch: Any, rotary: Any):
        self.torch = torch
        self.rotary = rotary
        self.offsets: tuple[int, ...] = ()
        self.boundaries = None
        self.groups: list = []
        self.verified = False
        self.disabled = False

    def wrap(self, layer: Any):
        original = layer.forward

        @wraps(original)
        def forward(hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
            def ordinary():
                return original(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings,
                                max_seqlen=max_seqlen, **kwargs)

            if (self.disabled or layer.training or self.torch.is_grad_enabled() or kwargs
                    or position_embeddings is None or len(cu_seqlens) < 3):
                return ordinary()
            try:
                n = hidden_states.shape[0]
                # The encoder passes the same boundaries to all local blocks.
                if cu_seqlens is not self.boundaries:
                    offsets = tuple(cu_seqlens.tolist())
                    if offsets != self.offsets:
                        if offsets[-1] != n:
                            raise ValueError("Incomplete vision window layout")
                        self.groups = _groups(self.torch, offsets, hidden_states.device)
                        self.offsets, self.verified = offsets, False
                    self.boundaries = cu_seqlens
                q, k, v = [p(hidden_states).reshape(n, layer.num_heads, -1) for p in (layer.q, layer.k, layer.v)]
                q, k = self.rotary(q, k, *position_embeddings)
                result = layer.proj(_attention(self.torch, q, k, v, self.groups, layer.scaling))
            except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
                self.disabled = True
                logger.warning("Using original vision attention after %s", type(exc).__name__)
                return ordinary()
            if not self.verified:
                reference = ordinary()
                self.verified = self.torch.equal(result, reference)
                if not self.verified:
                    self.disabled = True
                    logger.warning("Vision window comparison failed. Using original attention.")
                else:
                    logger.info("Verified %d vision windows in %d batches", len(self.offsets) - 1, len(self.groups))
                return reference
            return result
        return forward


def batch_windows(torch: Any, thinker: Any) -> bool:
    """Install only on this model's known, local, noncausal SDPA layers."""
    from inspect import signature

    vision = getattr(thinker, "visual", None)
    if type(vision).__name__ != "Qwen2_5OmniVisionEncoder":
        return False
    try:
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import apply_rotary_pos_emb_vision
        layers = [b.attn for i, b in enumerate(vision.blocks) if i not in vision.fullatt_block_indexes]
        if not layers or any(
            type(layer).__name__ != "Qwen2_5OmniVisionAttention" or layer.config._attn_implementation != "sdpa"
            or layer.training or layer.is_causal or layer.attention_dropout or hasattr(layer, "_hf_hook")
            or not {"position_embeddings", "cu_seqlens", "max_seqlen"} <= signature(layer.forward).parameters.keys()
            for layer in layers
        ):
            return False
    except (ImportError, AttributeError, ValueError, TypeError):
        return False
    batch = _WindowBatch(torch, apply_rotary_pos_emb_vision)
    for layer in layers:
        layer.forward = batch.wrap(layer)
    return True
