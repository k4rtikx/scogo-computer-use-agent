"""Check causal alignment, autograd and cleanup without requiring a checkpoint."""

from types import SimpleNamespace

import pytest

from openskydive.omni_images import omit_audio_tower
from training.omni_response import response_logits, response_loss


@pytest.mark.parametrize("nested", [False, True])
def test_audio_omission_is_confined_to_the_training_copy(nested):
    p = SimpleNamespace(numel=lambda: 128, element_size=lambda: 2)
    core = SimpleNamespace(audio_tower=SimpleNamespace(parameters=lambda: [p]), visual="unchanged")
    model = SimpleNamespace(model=core) if nested else core
    assert omit_audio_tower(model) == 256
    assert core.audio_tower is None and core.visual == "unchanged"
    with pytest.raises(ValueError, match="audio tower"):
        omit_audio_tower(model)


@pytest.mark.parametrize("nested", [False, True])
def test_grounding_backbone_only_omits_audio_for_text_prompts(nested):
    torch = pytest.importorskip("torch")
    from openskydive.grounding_head import prepare_grounding_backbone

    class Core(torch.nn.Module):
        def get_image_features(self):
            return self.visual

    for include in (False, True):
        core = Core()
        core.audio_tower = torch.nn.Linear(2, 2)
        core.visual = torch.nn.Linear(2, 2)
        tower = core.audio_tower
        wrapper = SimpleNamespace(model=core) if nested else core
        model = prepare_grounding_backbone(wrapper, include_audio=include)
        assert model is core and model.get_image_features() is core.visual
        assert model.audio_tower is (tower if include else None)


def _policy(torch):
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(10, 8)
            self.lm_head = torch.nn.Linear(8, 10, bias=False)
            self.bad = False

        def get_base_model(self):
            return self

        def forward(self, input_ids, attention_mask=None):
            states = self.embed(input_ids).cumsum(1)
            scores = self.lm_head(states)
            if self.bad:
                raise RuntimeError("failed after projection")
            return SimpleNamespace(logits=scores)

    return Policy()


@pytest.mark.parametrize("start", [1, 3, 5])
def test_sft_projects_only_predicted_states_with_equal_gradients(start):
    torch = pytest.importorskip("torch")
    model = _policy(torch)
    ids = torch.tensor([[8, 7, 1, 2, 3, 5]])
    labels = ids.clone()
    labels[:, :start] = -100
    if start == 1:
        labels[:, 3] = -100  # A masked gap also has zero gradient.
    batch = {"input_ids": ids, "labels": labels}
    logits = model(ids).logits[0, :-1]
    expected = torch.nn.functional.cross_entropy(logits, labels[0, 1:])
    expected.backward()
    gradients = [p.grad.detach().clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    shapes = []
    handle = model.lm_head.register_forward_hook(lambda _, __, out: shapes.append(out.shape))
    try:
        loss = response_loss(model, batch)
        loss.backward()
    finally:
        handle.remove()
    torch.testing.assert_close(expected, loss)
    assert shapes == [(1, ids.shape[1] - start, 10)]
    for ref, param in zip(gradients, model.parameters()):
        torch.testing.assert_close(ref, param.grad)
    assert batch["labels"] is labels and model(ids).logits.shape == (1, 6, 10)


def test_projection_hook_is_removed_on_failure():
    torch = pytest.importorskip("torch")
    model = _policy(torch)
    ids = torch.tensor([[1, 3, 5]])
    with pytest.raises(ValueError, match="no supervised"):
        response_loss(model, {"input_ids": ids, "labels": torch.full_like(ids, -100)})
    for length in [0, 3, 4]:
        with pytest.raises(ValueError, match="completion"):
            response_logits(model, {"input_ids": ids}, length)
    model.bad = True
    with pytest.raises(RuntimeError, match="after projection"):
        response_logits(model, {"input_ids": ids}, 1)
    model.bad = False
    assert model(ids).logits.shape == (1, 3, 10)


def test_grpo_response_only_logprobs_match_for_policy_and_reference(monkeypatch):
    torch = pytest.importorskip("torch")
    from training import train_grpo

    monkeypatch.setattr(train_grpo, "torch", torch)
    model = _policy(torch)
    prompt = torch.tensor([[3, 6, 1]])
    completion = torch.tensor([[2, 4]])
    inputs = {"input_ids": prompt, "attention_mask": torch.ones_like(prompt)}
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            full = train_grpo.forward_logprobs(model, inputs, completion)
            short = train_grpo.forward_logprobs(model, inputs, completion, response_only=True)
            assert short.requires_grad == grad
            assert short.shape == (1, 2)
            torch.testing.assert_close(short, full)
            if grad:
                for a, b in zip(torch.autograd.grad(full.sum(), tuple(model.parameters())),
                                torch.autograd.grad(short.sum(), tuple(model.parameters()))):
                    torch.testing.assert_close(a, b)
