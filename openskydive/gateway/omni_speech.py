"""Reuse verified, complete Qwen2.5-Omni attention windows in one utterance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpeechFeatures:
    inputs: dict[str, Any]
    mel: Any = None
    # Exclusive token indices, including BOS. EOS belongs to the final tail.
    boundaries: tuple[int, ...] = ()


def window_frames(base: Any, torch: Any) -> int:
    """Reject unknown attention layouts, including global or overlapping windows."""
    tower = getattr(base, "audio_tower", None)
    if (type(tower).__name__ != "Qwen2_5OmniAudioEncoder" or getattr(tower, "n_window", None) != 100
            or tower.training):
        return 0
    try:
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import get_audio_cu_seqlens

        boundaries = get_audio_cu_seqlens(torch.tensor([200, 200, 88])).tolist()
        return 200 if boundaries == [0, 100, 200, 244] else 0
    except (ImportError, TypeError, ValueError, RuntimeError):
        return 0


def common_frames(mel: Any, old: Any, window: int) -> int:
    """Log-mel normalization and the right edge can change earlier frames."""
    if not window or old is None or old.shape[:-1] != mel.shape[:-1]:
        return 0
    count = min(old.shape[-1], mel.shape[-1]) // window
    if not count:
        return 0
    length = count * window
    equal = (old[..., :length] == mel[..., :length]).reshape(-1, count, window)
    matching = equal.all(dim=(0, 2)).long().cumprod(0).sum()
    return int(matching.item()) * window


def encode_speech(base: Any, torch: Any, inp: dict[str, Any], window: int,
                  old: SpeechFeatures | None) -> tuple[SpeechFeatures, int]:
    """Return the current embeddings and the count of reused audio tokens.

    The processor has already seen the entire available waveform. Split its
    output only at an attention boundary with an even number of pooling pairs.
    Never concatenate independently processed waveforms.
    """
    if not all(callable(getattr(base, name, None)) for name in
               ("get_input_embeddings", "get_audio_features", "get_placeholder_mask")):
        return SpeechFeatures(inp), 0
    features = inp["input_features"]
    valid = inp["feature_attention_mask"]
    ids = inp["input_ids"]
    embeds = base.get_input_embeddings()(ids)
    _, _, mask = base.get_placeholder_mask(ids, inputs_embeds=embeds)
    count = int(mask.sum().item())
    mel = None
    keep = skip = 0
    frames = ()
    if (window and ids.shape == (1, count + 2) and valid.shape == (1, features.shape[-1])
            and bool(mask[:, 1:-1].all())):
        n = int(valid.sum().item())
        if n and count == (n + 1) // 4 and bool(valid[:, :n].all()):
            mel = features[..., :n].contiguous()
            skip = common_frames(mel, old.mel if old else None, window)
            frames = tuple(range(window, n + 1, window))
            if not old or not torch.equal(ids[:, :1 + skip // 4], old.inputs["input_ids"][:, :1 + skip // 4]):
                skip = 0
            keep = skip // 4

    pieces = []
    if keep and old:
        pieces.append(old.inputs["inputs_embeds"][0, 1:1 + keep])
    # A single larger batch can change NF4/BF16 rounding. Use identical
    # tensor shapes for each window, even on a completely cold request.
    end = mel.shape[-1] if mel is not None else features.shape[-1]
    for boundary in (*frames, end):
        if boundary <= skip or (mel is not None and boundary - skip < 3):
            continue
        output = base.get_audio_features(
            features[..., skip:boundary].contiguous(), valid[..., skip:boundary], return_dict=True,
        )
        skip = boundary
        encoded = getattr(output, "last_hidden_state", None)
        if encoded is None:
            return SpeechFeatures(inp), 0
        pieces.append(encoded.to(embeds))
    if not pieces or sum(part.shape[0] for part in pieces) != count:
        raise ValueError("Omni speech tokens and embeddings have different lengths")
    audio = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    inputs = {"input_ids": ids, "inputs_embeds": embeds.masked_scatter(mask, audio)}
    return SpeechFeatures(inputs, mel, tuple(1 + i // 4 for i in frames)), keep
