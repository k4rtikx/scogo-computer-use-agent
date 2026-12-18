"""Test the optional local Holo LoRA without requiring torch or a GPU."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from openskydive.grounding import GroundingRefiner
from openskydive.holo_grounding import HoloLocator, _merge_holo_adapter


def test_holo_nf4_preloads_once_and_keeps_the_locator_on_cuda(monkeypatch, tmp_path):
    from contextlib import nullcontext

    monkeypatch.delenv("OPENSKYDIVE_HOLO_ADAPTER", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_HOLO_TIMEOUT_S", raising=False)
    monkeypatch.delenv("OPENSKYDIVE_HOLO_MAX_PIXELS", raising=False)
    monkeypatch.setenv("OPENSKYDIVE_HOLO_4BIT", "1")
    (tmp_path / "config.json").write_text("{}")
    torch = SimpleNamespace(cuda=Mock(), bfloat16="bf16", inference_mode=nullcontext)
    transformers = SimpleNamespace(
        AutoProcessor=Mock(), Qwen3_5ForConditionalGeneration=Mock(), BitsAndBytesConfig=Mock(),
    )
    loader = transformers.Qwen3_5ForConditionalGeneration.from_pretrained
    model = loader.return_value
    model.is_loaded_in_4bit = True
    model.parameters.return_value = [SimpleNamespace(device=SimpleNamespace(type="cuda"))]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr("openskydive.holo_grounding.configure_image_pixels", Mock())
    monkeypatch.setattr(HoloLocator, "_predict", lambda *args: (530, 420))
    remote = GroundingRefiner(base_url="http://example.invalid", model="remote")
    remote.preload()
    assert remote._holo is None and remote.timeout_s == 8 and not remote.holo_4bit
    ref = GroundingRefiner(base_url="local://holo", model=str(tmp_path))
    ref.preload()
    assert ref.timeout_s == 90 and ref.holo_max_pixels == 2_097_152
    assert ref._holo._model is model and not ref._holo.use_graph
    assert asyncio.run(ref._query_grounder(Image.new("RGB", (2, 2)), "Save")) == (530, 420)
    loader.assert_called_once()
    assert loader.call_args.kwargs["device_map"] == {"": 0}
    assert loader.call_args.kwargs["quantization_config"] is transformers.BitsAndBytesConfig.return_value
    transformers.BitsAndBytesConfig.assert_called_once_with(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="bf16",
    )
    model.to.assert_not_called()
    assert torch.cuda.empty_cache.call_count == 2
    model.is_loaded_in_4bit = False
    with pytest.raises(RuntimeError, match="NF4"):
        GroundingRefiner(base_url="local://holo", model=str(tmp_path)).preload()


@pytest.mark.parametrize("options", [
    {"adapter_dir": "adapter"}, {"offload_embeddings": True}, {"prefill_graph": True},
])
def test_holo_nf4_rejects_incompatible_options(options):
    with pytest.raises(ValueError, match="NF4"):
        HoloLocator("mock", load_in_4bit=True, **options)


def test_holo_adapter_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENSKYDIVE_HOLO_ADAPTER", raising=False)
    assert HoloLocator("base").adapter_dir is None
    monkeypatch.setenv("OPENSKYDIVE_HOLO_ADAPTER", str(tmp_path))
    assert HoloLocator("base").adapter_dir == tmp_path
    assert HoloLocator("base", adapter_dir="").adapter_dir is None
    other = tmp_path / "other"
    assert HoloLocator("base", adapter_dir=other).adapter_dir == other


def test_holo_adapter_rejects_pickle_only_directories(tmp_path):
    (tmp_path / "adapter_config.json").touch()
    (tmp_path / "adapter_model.bin").touch()
    with pytest.raises(ValueError, match="safetensors"):
        _merge_holo_adapter(None, tmp_path)


@pytest.mark.parametrize("adapter_dir, default", [("", 8), ("  ", 8), ("adapter", 90)])
def test_holo_timeout_defaults_and_overrides(monkeypatch, adapter_dir, default):
    monkeypatch.setenv("OPENSKYDIVE_HOLO_ADAPTER", adapter_dir)
    monkeypatch.delenv("OPENSKYDIVE_HOLO_TIMEOUT_S", raising=False)
    assert GroundingRefiner(base_url="local://holo/").timeout_s == default
    monkeypatch.setenv("OPENSKYDIVE_HOLO_TIMEOUT_S", "22.5")
    assert GroundingRefiner(base_url="local://holo").timeout_s == 22.5
    assert GroundingRefiner(base_url="local://holo", timeout_s=4).timeout_s == 4
    assert GroundingRefiner(base_url="https://example.org").timeout_s == 8
    assert GroundingRefiner().timeout_s == 8
    monkeypatch.setenv("OPENSKYDIVE_HOLO_TIMEOUT_S", "nan")
    assert GroundingRefiner(base_url="local://holo").timeout_s == default


def test_holo_timeout_gives_recovery_hint(monkeypatch, caplog):
    monkeypatch.setattr(HoloLocator, "locate", Mock(side_effect=asyncio.TimeoutError()))
    refiner = GroundingRefiner(base_url="local://holo", model="mock", timeout_s=5)
    assert asyncio.run(refiner._query_grounder(Image.new("RGB", (32, 32)), "Save")) is None
    assert "timed out after 5s" in caplog.text
    assert "OPENSKYDIVE_HOLO_TIMEOUT_S" in caplog.text


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").touch()
    (tmp_path / "adapter_model.safetensors").touch()
    base = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=2560)))
    wrapped = Mock()
    config = SimpleNamespace(peft_type="LORA", base_model_name_or_path="Hcompany/Holo-3.1-4B")
    state = {"x.lora_A.weight": SimpleNamespace(shape=(16, 2560)),
             "x.lora_B.weight": SimpleNamespace(shape=(2560, 16))}
    peft = Mock()
    peft.PeftConfig.from_pretrained.return_value = config
    peft.get_peft_model.return_value = wrapped
    peft.get_peft_model_state_dict.return_value = state.copy()
    peft.set_peft_model_state_dict.return_value = SimpleNamespace(unexpected_keys=[], missing_keys=["x.weight"])
    loader = Mock(return_value=state)
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=loader))
    return SimpleNamespace(base=base, config=config, peft=peft, wrapped=wrapped, loader=loader, state=state)


def test_holo_adapter_merges_only_checked_local_weights(adapter, tmp_path):
    merged = _merge_holo_adapter(adapter.base, tmp_path)
    adapter.peft.PeftConfig.from_pretrained.assert_called_once_with(str(tmp_path), local_files_only=True)
    adapter.loader.assert_called_once_with(str(tmp_path / "adapter_model.safetensors"), device="cpu")
    adapter.peft.set_peft_model_state_dict.assert_called_once_with(adapter.wrapped, adapter.state)
    adapter.wrapped.merge_and_unload.assert_called_once_with(safe_merge=True)
    assert merged is adapter.wrapped.merge_and_unload.return_value


@pytest.mark.parametrize("fault", ["small", "quantized", "wrong_base", "missing", "extra", "shape", "unloaded"])
def test_holo_adapter_never_merges_incompatible_or_partial_weights(adapter, tmp_path, fault):
    if fault == "small":
        adapter.base.config.text_config.hidden_size = 1024
    elif fault == "quantized":
        adapter.base.is_quantized = True
    elif fault == "wrong_base":
        adapter.config.base_model_name_or_path = "Qwen/Qwen2.5-Omni-3B"
    elif fault == "missing":
        adapter.state.pop("x.lora_A.weight")
    elif fault == "extra":
        adapter.state["other.weight"] = 3
    elif fault == "shape":
        adapter.state["x.lora_A.weight"] = SimpleNamespace(shape=(1, 1))
    else:
        adapter.peft.set_peft_model_state_dict.return_value.missing_keys.append("x.lora_B.default.weight")
    with pytest.raises(ValueError, match="LoRA|Incompatible adapter|complete adapter"):
        _merge_holo_adapter(adapter.base, tmp_path)
    adapter.wrapped.merge_and_unload.assert_not_called()
