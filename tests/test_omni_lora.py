"""Run scope checks without checkpoints, network access or a GPU."""

import argparse
import re
from types import SimpleNamespace

import pytest

from training.omni_lora import add_tower_options, lora_targets, trainable_by_branch, vision_attention_params


def test_explicit_freeze_matches_default_and_conflicts_with_opt_in():
    parser = argparse.ArgumentParser()
    add_tower_options(parser)
    assert parser.parse_args([]).tower_lora == "none"
    assert parser.parse_args(["--keep-frozen-towers"]).tower_lora == "none"
    assert parser.parse_args(["--tower-lora", "vision"]).tower_lora == "vision"
    assert parser.parse_args(["--tower-lora", "vision-attn"]).tower_lora == "vision-attn"
    with pytest.raises(SystemExit):
        parser.parse_args(["--keep-frozen-towers", "--tower-lora", "both"])


def test_omni_targets_exclude_only_the_frozen_branches():
    language = "model.language_model.layers.0.self_attn.q_proj"
    vision = "model.visual.blocks.0.mlp.down_proj"
    audio = "audio_tower.layers.0.self_attn.k_proj"
    for mode, excluded in (("none", {vision, audio}), ("vision", {audio}), ("both", set())):
        options = lora_targets(mode)
        names = [language, vision, audio]
        assert all(name.split(".")[-1] in options["target_modules"] for name in names)
        pattern = options.get("exclude_modules", "")
        assert {name for name in names if re.fullmatch(pattern, name)} == excluded


def test_visual_attention_scope_is_specific_and_supports_fused_and_split_layouts():
    opts = lora_targets("vision-attn")
    for name in ("q", "k", "v", "qkv", "proj", "q_proj", "out_proj"):
        assert re.fullmatch(opts["target_modules"], f"thinker.visual.blocks.0.attn.{name}")
    assert re.fullmatch(opts["target_modules"], "model.layers.0.self_attn.q_proj")
    assert re.fullmatch(opts["target_modules"], "visual.blocks.0.mlp.up_proj")
    assert re.fullmatch(opts["exclude_modules"], "model.audio_tower.layers.0.self_attn.q_proj")
    for path in ("visual.patch_embed.proj", "vision_model.merger.proj", "model.audio_tower.attn.proj",
                 "other.self_attn.q", "model.visual.blocks.0.mlp.proj"):
        assert not re.fullmatch(opts["target_modules"], path)


def test_unexpected_tower_gradients_or_missing_requested_vision_adapter_are_rejected():
    parameter = SimpleNamespace(requires_grad=True, numel=lambda: 12)
    model = SimpleNamespace(named_parameters=lambda: [("base_model.model.visual.blocks.0.up_proj.lora_A.weight", parameter)])
    with pytest.raises(ValueError, match="vision"):
        trainable_by_branch(model)
    with pytest.raises(ValueError, match="visual attention"):
        trainable_by_branch(model, "vision-attn")
    parameter.requires_grad = False
    with pytest.raises(ValueError, match="vision"):
        trainable_by_branch(model, "vision")


def test_peft_reference_context_preserves_trainable_scope():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    class TinyThinker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for branch in ("language_model", "visual", "audio_tower"):
                layer = torch.nn.Module()
                layer.up_proj = torch.nn.Linear(4, 8, bias=False)
                setattr(self, branch, layer)

        def forward(self, x):
            return self.language_model.up_proj(x) + self.visual.up_proj(x) + self.audio_tower.up_proj(x)

    for mode in ("none", "vision", "both"):
        model = peft.get_peft_model(TinyThinker(), peft.LoraConfig(r=2, **lora_targets(mode)))
        expected = {"language": 24, "vision": 0 if mode == "none" else 24, "audio": 24 if mode == "both" else 0}
        assert trainable_by_branch(model, mode) == expected
        with model.disable_adapter(), torch.no_grad():
            model(torch.ones(1, 4))
        assert trainable_by_branch(model, mode) == expected
        model(torch.ones(1, 4)).sum().backward()
        for name, p in model.named_parameters():
            assert (p.grad is not None) == p.requires_grad, name


def test_vision_attention_gradients_and_merge_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")

    class Miniature(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Module()
            self.visual.attn = torch.nn.Module()
            self.visual.attn.qkv = torch.nn.Linear(4, 4, bias=False)
            self.visual.attn.proj = torch.nn.Linear(4, 4, bias=False)
            self.visual.patch_embed = torch.nn.Module()
            self.visual.patch_embed.proj = torch.nn.Linear(4, 4, bias=False)
            self.audio_tower = torch.nn.Module()
            self.audio_tower.q_proj = torch.nn.Linear(4, 4, bias=False)
            self.up_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            vis = self.visual.attn.proj(self.visual.attn.qkv(self.visual.patch_embed.proj(x)))
            return self.up_proj(vis) + self.audio_tower.q_proj(x)

    from copy import deepcopy

    mode = "vision-attn"
    original = Miniature()
    model = peft.get_peft_model(deepcopy(original), peft.LoraConfig(r=2, **lora_targets(mode)))
    x = torch.ones(2, 4)
    with model.disable_adapter(), torch.no_grad():
        model(x)
    assert trainable_by_branch(model, mode) == {"language": 16, "vision": 32, "audio": 0}
    assert vision_attention_params(model) == 32
    model(x).sum().backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert "audio_tower" not in name and "patch_embed" not in name
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    model.save_pretrained(tmp_path)
    merged = peft.PeftModel.from_pretrained(original, tmp_path).merge_and_unload()
    torch.testing.assert_close(model(x), merged(x))
