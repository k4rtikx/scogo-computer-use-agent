"""Local vision attention checks using small isolated tensors."""

from types import SimpleNamespace

import pytest

from openskydive.gateway.omni_vision import _WindowBatch, _attention, _groups, batch_windows


@pytest.mark.parametrize("lengths", [(4, 4, 4), (4, 1, 4, 2, 2, 1), (1, 2, 3)])
def test_batches_match_independent_windows_and_preserve_order(lengths):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(493)
    vectors = [torch.randn(sum(lengths), 2, 8, generator=generator) for _ in range(3)]
    offsets = (0, *torch.tensor(lengths).cumsum(0).tolist())
    groups = _groups(torch, offsets, "cpu")
    actual = _attention(torch, *vectors, groups, 0.7)
    expected = []
    for start, end in zip(offsets, offsets[1:]):
        inputs = [x[start:end].transpose(0, 1).unsqueeze(0) for x in vectors]
        attended = torch.nn.functional.scaled_dot_product_attention(*inputs, scale=0.7)
        expected.append(attended[0].transpose(0, 1))
    torch.testing.assert_close(actual, torch.cat(expected).reshape(sum(lengths), -1))
    vectors[2][:lengths[0]].add_(1000)
    changed = _attention(torch, *vectors, groups, 0.7)
    assert torch.equal(actual[lengths[0]:], changed[lengths[0]:])


def test_invalid_or_unsupported_windows_are_not_installed():
    for offsets in [(2, 4), (0, 2, 2), (0, 3, 1)]:
        with pytest.raises(ValueError):
            _groups(None, offsets, "cpu")
    assert not batch_windows(None, SimpleNamespace(visual=None))


def test_recheck_geometry_and_disable_when_model_and_batch_disagree():
    torch = pytest.importorskip("torch")
    batch = _WindowBatch(torch, lambda q, k, *args: (q, k))
    references = []

    def original(x, **kwargs):
        references.append(kwargs)
        return x if len(references) < 2 else x + 1

    identity = torch.nn.Identity()
    layer = SimpleNamespace(forward=original, training=False, q=identity, k=identity, v=identity,
                            num_heads=2, scaling=0.5, proj=identity)
    forward = batch.wrap(layer)
    x = torch.zeros(6, 8)
    with torch.no_grad():
        for _ in range(2):
            assert torch.equal(forward(x, torch.tensor([0, 3, 6]), (None, None)), x)
        assert len(references) == 1 and batch.verified
        assert torch.equal(forward(x, torch.tensor([0, 2, 4, 6]), (None, None)), x + 1)
        assert batch.disabled
        assert torch.equal(forward(x, torch.tensor([0, 3, 6]), (None, None)), x + 1)
        assert len(references) == 3
