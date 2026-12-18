"""Regression tests for the local Omni vision cache and multimodal forward inputs."""

import io
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive.gateway.local_omni import _LocalOmniRuntime, _SessionKVState


def frame(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (value, value, value)).save(buf, format="PNG")
    return buf.getvalue()


def test_old_thinker_gets_pixels_and_audio_instead_of_an_unused_extra_kwarg(monkeypatch):
    rt = _LocalOmniRuntime()
    rt._base_model = object()
    pixels = SimpleNamespace(ndim=2)
    enc = {"input_ids": [1], "pixel_values": pixels, "image_grid_thw": [[1, 2, 2]],
           "input_features": [0.1], "feature_attention_mask": [1]}
    rt._processor = lambda **kw: enc
    monkeypatch.setattr(rt, "_to_device", lambda x: x)
    inp, hits = rt._prepare_multimodal("task", [frame(1)], [0.1], _SessionKVState())
    assert hits == 0
    assert rt._media_inputs(inp) == {k: v for k, v in enc.items() if k != "input_ids"}
    del enc["pixel_values"]
    with pytest.raises(ValueError, match="omitted"):
        rt._prepare_multimodal("task", [frame(2)], None, _SessionKVState())


@pytest.mark.parametrize("nested", [False, True])
def test_cache_inserts_frame_features_in_order_on_every_turn(nested):
    torch = pytest.importorskip("torch")
    calls = []
    batches = []

    def process(*, text, images, return_tensors, audio=None):
        batches.append(len(images))
        cols = [im.getpixel((0, 0))[0] for im in images]
        ids = [7] + [1] * len(cols) + [8]
        return {
            "input_ids": torch.tensor([ids]),
            "pixel_values": torch.tensor([[float(v)] for v in cols for _ in range(4)]),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(cols)),
            "input_features": torch.tensor([0.25]),
            "feature_attention_mask": torch.tensor([1]),
        }

    def image_features(pixels, grid, *, return_dict):
        assert grid.tolist() == [[1, 2, 2]]
        assert tuple(pixels.shape) == (4, 1)
        calls.append(pixels[0, 0].item())
        return SimpleNamespace(pooler_output=[pixels[:1].repeat(1, 2)])

    def mask(ids, *, inputs_embeds, image_features):
        assert int((ids == 1).sum()) == image_features.shape[0]
        return (ids == 1).unsqueeze(-1), None, None

    rt = _LocalOmniRuntime()
    rt._torch = torch
    rt._device, rt._dtype = torch.device("cpu"), torch.float32
    rt._processor = process
    rt._base_model = SimpleNamespace(
        get_input_embeddings=lambda: (lambda ids: ids.unsqueeze(-1).repeat(1, 1, 2).float()),
        get_placeholder_mask=mask, get_image_features=image_features,
    )
    if nested:
        rt._base_model = SimpleNamespace(model=rt._base_model)
    session = _SessionKVState()
    a, b = frame(22), frame(77)
    for images, expected, count in [
        ([a], [7, 22, 8], 0), ([a], [7, 22, 8], 1),
        ([a, b], [7, 22, 77, 8], 1), ([b, a], [7, 77, 22, 8], 2),
    ]:
        inp, hits = rt._prepare_multimodal("task", images, [0.25], session)
        assert hits == count
        assert "input_ids" in inp
        media = rt._media_inputs(inp)
        assert set(media) == {"inputs_embeds", "image_grid_thw", "input_features", "feature_attention_mask"}
        assert media["inputs_embeds"][0, :, 0].tolist() == expected
        assert media["inputs_embeds"][0, :, 1].tolist() == expected
    assert batches == [1, 1, 2, 2]
    assert calls == [22, 77]
    session.release()
    inp, hits = rt._prepare_multimodal("task", [a], None, session)
    assert hits == 0 and calls == [22, 77, 22]
    uncached, hits = rt._prepare_multimodal("task", [a], None, None)
    assert hits == 0 and "pixel_values" in uncached and "inputs_embeds" not in uncached
