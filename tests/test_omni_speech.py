"""Test audio window reuse without downloading or loading model weights."""

from types import SimpleNamespace

import pytest

from openskydive.gateway.omni_live import MediaPrefix
from openskydive.gateway.omni_speech import encode_speech, window_frames


class Tower:
    def __init__(self):
        self.lengths = []

    def get_input_embeddings(self):
        return lambda ids: ids.float().unsqueeze(-1).expand(-1, -1, 2).clone()

    def get_placeholder_mask(self, ids, **kwargs):
        return None, None, (ids == 9).unsqueeze(-1)

    def get_audio_features(self, features, valid, **kwargs):
        n = int(valid.sum())
        self.lengths.append(n)
        # Use whole blocks to make the provisional part noncausal.
        torch = pytest.importorskip("torch")
        rows = []
        for block in features[0, :, :n].split(200, dim=-1):
            rows.append(block.mean(-1).expand((block.shape[1] + 1) // 4, -1))
        return SimpleNamespace(last_hidden_state=torch.cat(rows))


def features(torch, n, *, change=None, start=3):
    x = torch.arange(2 * 800).reshape(1, 2, 800).float()
    if change is not None:
        x[0, 0, change] = -1000
    return {
        "input_ids": torch.tensor([[start] + [9] * ((n + 1) // 4) + [4]]),
        "input_features": x,
        "feature_attention_mask": (torch.arange(800) < n).unsqueeze(0).long(),
    }


def test_reuse_only_equal_closed_attention_windows():
    torch = pytest.importorskip("torch")
    tower = Tower()
    assert window_frames(tower, torch) == 0
    previous, _ = encode_speech(tower, torch, features(torch, 441), 200, None)
    for changes, keep in (({}, 100), ({"change": 1}, 0), ({"change": 201}, 50),
                          ({"change": 430}, 100), ({"start": 8}, 0)):
        data = features(torch, 573, **changes)
        tower.lengths.clear()
        result, count = encode_speech(tower, torch, data, 200, previous)
        assert count == keep and result.boundaries == (51, 101)
        assert tower.lengths == [200] * (2 - keep // 50) + [173]
        ref, reused = encode_speech(tower, torch, data, 200, None)
        assert not reused and tower.lengths[-3:] == [200, 200, 173]
        assert torch.equal(result.inputs["inputs_embeds"], ref.inputs["inputs_embeds"])
    # No tail features to process at an exact boundary.
    calls = len(tower.lengths)
    exact, count = encode_speech(tower, torch, features(torch, 400), 200, previous)
    assert count == 100 and len(tower.lengths) == calls
    assert exact.inputs["input_ids"].shape[-1] == 102


@pytest.mark.parametrize("n", [199, 200, 201, 202, 203, 399, 400, 401, 402, 403, 560])
def test_cold_and_extended_speech_match_near_window_and_pooling_edges(n):
    torch = pytest.importorskip("torch")
    tower = Tower()
    old, _ = encode_speech(tower, torch, features(torch, n - 1), 200, None)
    extended, _ = encode_speech(tower, torch, features(torch, n), 200, old)
    cold, _ = encode_speech(tower, torch, features(torch, n), 200, None)
    assert cold.boundaries == extended.boundaries
    assert torch.equal(cold.inputs["inputs_embeds"], extended.inputs["inputs_embeds"])
    assert max(tower.lengths) <= 200
    compatible, _ = encode_speech(tower, torch, features(torch, n), 0, old)
    assert compatible.boundaries == () and tower.lengths[-1] == n


def test_language_reuse_discards_provisional_tail_and_requires_same_visual_prefix(monkeypatch):
    torch = pytest.importorskip("torch")
    from openskydive.gateway import local_omni

    class Cache:
        def __init__(self, length):
            self.length = length

        def crop(self, amount):
            assert amount < 0
            self.length += amount

        def get_seq_length(self):
            return self.length

    def forward(input_ids, past_key_values, position_ids, attention_mask, **kwargs):
        size = input_ids.shape[-1]
        start = past_key_values.get_seq_length()
        assert position_ids[0, 0, 0] == start - 30
        past_key_values.length += size
        assert attention_mask.shape[-1] == past_key_values.length
        assert input_ids[0, -1] == (9 if start == 300 else 4)
        calls.append((start, size))

    monkeypatch.setattr(local_omni, "_clone_dynamic_cache", lambda cache: Cache(cache.length))
    runtime = local_omni._LocalOmniRuntime(model_id="unused", adapter_id=None)
    runtime._torch, runtime._device, runtime._model = torch, "cpu", forward
    tower = Tower()
    calls = []
    runtime._prepare_speech = lambda pcm, old: encode_speech(
        tower, torch, features(torch, len(pcm)), 200, old,
    )
    initial = MediaPrefix(Cache(300), 270, 100)
    first = runtime.prefill_media(None, b"image", bytes(247), visual=initial)
    second = runtime.prefill_media(None, b"image", bytes(352), visual=initial, prior=first)
    assert first.cache.length == 364 and initial.cache.length == 300
    assert second.encoder_tokens_reused == second.decoder_tokens_reused == 50
    assert second.cache.length == 390 and second.position == 360 and second.tokens == 190
    # Same dimensions and token count do not establish an identical image.
    other = MediaPrefix(Cache(300), 270, 100)
    moved = runtime.prefill_media(None, b"changed", bytes(352), visual=other, prior=first)
    assert moved.encoder_tokens_reused == 50 and moved.decoder_tokens_reused == 0
    assert calls == [(300, 51), (351, 13), (351, 39), (300, 51), (351, 39)]


def test_prefix_skips_logits_only_after_all_media_features_are_embedded():
    torch = pytest.importorskip("torch")
    from openskydive.gateway.local_omni import _LocalOmniRuntime

    runtime = _LocalOmniRuntime(model_id="unused", adapter_id=None)
    runtime._torch, runtime._device = torch, "cpu"
    calls = []

    def forward(*, past_key_values, attention_mask, position_ids, **kwargs):
        assert attention_mask.shape[1] == past_key_values.length + position_ids.shape[2]
        calls.append("thinker" if "input_ids" in kwargs else "language")
        past_key_values.length += position_ids.shape[2]

    runtime._model = runtime._prefix_language = forward
    cache = SimpleNamespace(length=5)
    cache.get_seq_length = lambda: cache.length
    base = MediaPrefix(cache, 4, 0)
    inp = {"input_ids": torch.zeros(1, 3), "inputs_embeds": torch.zeros(1, 3, 12)}
    for extra in ({}, {"input_features": torch.ones(1)}, {"pixel_values": torch.ones(1)}, {"inputs_embeds": None}):
        pos = torch.arange(base.position, base.position + 3).expand(3, 1, 3)
        base = runtime._forward_prefix({**inp, **extra}, pos, base, private=True)
    assert calls == ["language", "thinker", "thinker", "thinker"]
    assert cache.length == 17 and base.position == 16 and base.tokens == 12
