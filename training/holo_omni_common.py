"""Shared audio helpers for the Holo Omni audio-adapter experiments.

The adapter converts frozen Whisper audio features into embeddings that are
placed in the target slot of Holo's native localization prompt.  Vision and
Whisper stay frozen; only the projection MLP (and optional language LoRA in
the trainer) is learned.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class AudioProjector(nn.Module):
    """Map 768-d Whisper features into Holo's language hidden space."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def response_text(record: dict[str, Any]) -> str:
    """Normalized 0..1000 center point JSON used by Holo's point convention."""
    x1, y1, x2, y2 = (float(v) for v in record["bbox"])
    sw, sh = (float(v) for v in record["screen_size"])
    x = max(0, min(999, int(round((x1 + x2) / 2 / sw * 1000))))
    y = max(0, min(999, int(round((y1 + y2) / 2 / sh * 1000))))
    return json.dumps({"x": x, "y": y}, separators=(",", ":"))


def normalize_transcript(text: str) -> str:
    """Match TTS training phrases to Whisper ASR formatting (no quotes/punctuation)."""
    text = re.sub(r"^click\s+", "", str(text or "").strip(), flags=re.I).strip()
    if text.endswith("."):
        text = text[:-1].strip()
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_tts_map(tsv: str | Path) -> dict[str, str]:
    raw = Path(tsv).read_bytes()
    text = raw.decode("utf-16") if raw[:2] == b"\xff\xfe" else raw.decode("utf-8")
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "\t" in line:
            key, value = line.split("\t", 1)
            out[key.strip()] = value.strip()
    return out


def read_16k_mono(wav_path: str | Path) -> tuple[np.ndarray, float]:
    """Read an evaluation recording. Only non-16 kHz inputs need the resampler."""
    import soundfile as sf

    wav, sr = sf.read(str(wav_path), always_2d=False)
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav, len(wav) / 16000.0


def encode_audio_frames(whisper_encoder: Any, processor: Any, wav_path: str | Path,
                        device: torch.device) -> torch.Tensor:
    """Frozen Whisper encoder frame features, sliced to ~50 Hz by duration."""
    wav, duration = read_16k_mono(wav_path)
    feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(device=device, dtype=whisper_encoder.dtype)
    with torch.no_grad():
        out = whisper_encoder.encoder(feats).last_hidden_state
    n_tokens = max(1, min(out.size(1), int(math.ceil(duration * 50.0))))
    return out[0, :n_tokens].detach()


def decoder_ids_for(tokenizer: Any, text: str, *, max_text_tokens: int = 128) -> tuple[list[int], int] | None:
    text_ids = tokenizer(text, add_special_tokens=False).input_ids
    if not text_ids or len(text_ids) > max_text_tokens:
        return None
    prefix = tokenizer.convert_tokens_to_ids([
        "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"
    ])
    eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    ids = [int(x) for x in prefix] + list(text_ids) + [int(eot)]
    if len(ids) >= 448:  # Whisper's max target positions
        return None
    return ids, len(text_ids)


def encode_decoder_hidden(whisper_model: Any, processor: Any, wav_path: str | Path,
                          text: str, device: torch.device) -> torch.Tensor | None:
    """Frozen Whisper decoder hidden states for transcript text tokens (T, 768)."""
    text = normalize_transcript(text)
    encoded = decoder_ids_for(processor.tokenizer, text)
    if encoded is None:
        return None
    dec_ids, n_text = encoded
    wav, _ = read_16k_mono(wav_path)
    feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(device=device, dtype=whisper_model.dtype)
    dec = torch.tensor([dec_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = whisper_model(input_features=feats, decoder_input_ids=dec,
                            use_cache=False, output_hidden_states=True)
    return out.decoder_hidden_states[-1][0, 4:4 + n_text].detach().to(torch.bfloat16)


def resample_features(x: torch.Tensor, tokens: int) -> torch.Tensor:
    """Linearly resample a (T, D) feature sequence to (tokens, D)."""
    if tokens <= 0 or x.size(0) == tokens:
        return x
    if x.size(0) == 1:
        return x.expand(tokens, -1)
    return torch.nn.functional.interpolate(
        x.t().unsqueeze(0).float(), size=tokens, mode="linear", align_corners=True
    )[0].t()


def rope_core(model: Any) -> Any:
    """Find the Qwen3_5Model module exposing get_rope_index through Peft wrappers."""
    module = model
    for _ in range(8):
        if hasattr(module, "get_rope_index"):
            return module
        if hasattr(module, "model"):
            module = module.model
        elif hasattr(module, "base_model"):
            module = module.base_model
        else:
            break
    raise RuntimeError("cannot locate Qwen3_5Model for get_rope_index")


def make_cache_safe(cache: Any) -> Any:
    """Avoid in-place copy_ in cloned hybrid cache updates during autograd."""
    import types

    def _safe_update_conv(self, conv_states, state_idx=0, conv_kernel_size=None, **kwargs):
        k = self.conv_kernel_size[state_idx] if conv_kernel_size is None else conv_kernel_size
        if not self.is_conv_states_initialized[state_idx]:
            self.lazy_initialization(conv_states=conv_states, state_idx=state_idx, conv_kernel_size=k)
        old = self.conv_states[state_idx]
        full = torch.cat([old.to(conv_states.dtype), conv_states], dim=-1)
        self.conv_states[state_idx] = full[..., -k:].contiguous()
        self.has_previous_state[state_idx] = True
        if state_idx == 0:
            self.cumulative_length_linear.add_(conv_states.shape[-1])
        return full

    def _safe_update_recurrent(self, recurrent_states, state_idx=0, **kwargs):
        last = recurrent_states[-1] if isinstance(recurrent_states, (list, tuple)) else recurrent_states
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        self.recurrent_states[state_idx] = last
        self.is_recurrent_states_initialized[state_idx] = True
        return last

    for layer in getattr(cache, "layers", []):
        if hasattr(layer, "update_conv_state"):
            layer.update_conv_state = types.MethodType(_safe_update_conv, layer)
        if hasattr(layer, "update_recurrent_state"):
            layer.update_recurrent_state = types.MethodType(_safe_update_recurrent, layer)
    return cache
