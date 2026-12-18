"""Exercise the real export CLI without fetching weights or importing torch."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from training.export_merged_l2 import main


@pytest.fixture
def export(tmp_path, monkeypatch):
    def snapshot(*, repo_id, revision, allow_patterns):
        directory = tmp_path / revision
        directory.mkdir()
        for name in allow_patterns:
            (directory / name).touch()
        return str(directory)

    download = Mock(side_effect=snapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "torch", Mock())
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    proc = transformers.Qwen2_5OmniProcessor.from_pretrained.return_value
    proc.image_processor = SimpleNamespace(max_pixels=0)
    base = transformers.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained
    first, last = Mock(), Mock()
    merged = last.merge_and_unload.return_value
    merged.save_pretrained.side_effect = lambda path, **kw: (path / "config.json").write_text("{}", encoding="utf-8")
    loader = Mock(side_effect=[first, last])
    monkeypatch.setitem(sys.modules, "openskydive.gateway.local_omni", SimpleNamespace(_load_peft_adapter=loader))
    out = tmp_path / "out"
    return SimpleNamespace(
        argv=["--preset", "v4-1080", "--output", str(out)], meta=out / "export_meta.json",
        download=download, base=base, loader=loader, proc=proc, first=first, last=last,
    )


@pytest.mark.parametrize("local", [False, True])
def test_v4_pinned_export(export, tmp_path, local):
    model = str(tmp_path / "base") if local else "Qwen/Qwen2.5-Omni-3B"
    assert main(export.argv + (["--model", model] if local else [])) == 0
    meta = json.loads(export.meta.read_text(encoding="utf-8"))
    assert meta["base_model"] == export.base.call_args.args[0] == model
    assert meta["preset"] == "v4-1080"
    assert meta["image_max_pixels"] == export.proc.image_processor.max_pixels == 2_359_296
    assert meta["init_adapter"] == "rui232/openskydive-omni-3b-compact-v2-lora"
    assert meta["init_adapter_revision"] == "678f78b32bec31a137b7d94a1d60f062022e109a"
    assert meta["adapter"] == "rui232/openskydive-omni-3b-v4-1080-lora"
    assert meta["adapter_revision"] == "8856ee56ab3f64870beb45eb20217ce9250c029c"
    assert export.download.call_args_list == [
        call(repo_id=meta[key], revision=meta[key + "_revision"],
             allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
        for key in ("init_adapter", "adapter")
    ]
    assert export.loader.call_args_list == [
        call(export.base.return_value, str(tmp_path / meta["init_adapter_revision"]), strict=True),
        call(export.first.merge_and_unload.return_value, str(tmp_path / meta["adapter_revision"]), strict=True),
    ]
    for stage in (export.first, export.last):
        stage.merge_and_unload.assert_called_once_with(safe_merge=True)


@pytest.mark.parametrize("extra", [
    ["--adapter", "v1"], ["--init-adapter", "v2"], ["--model-includes-init-adapter"], ["--image-max-pixels", "0"],
])
def test_reject_custom_stages_with_preset(export, extra):
    with pytest.raises(SystemExit) as exc:
        main(export.argv + extra)
    assert exc.value.code == 2
    export.download.assert_not_called()


def test_v4_rejects_stacked_exports_and_existing_output_before_download(export, tmp_path):
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "export_meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        main([*export.argv, "--model", str(prior)])
    with pytest.raises(SystemExit):
        main(["--preset", "v4-1080", "--output", str(prior)])
    export.download.assert_not_called()
    export.base.assert_not_called()


def test_v4_reject_partial_cached_snapshot(export, tmp_path):
    (tmp_path / "adapter_config.json").touch()
    export.download.side_effect = None
    export.download.return_value = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        main(export.argv)
    export.base.assert_not_called()


def test_v4_requires_strict_loader(export, monkeypatch):
    monkeypatch.setitem(sys.modules, "openskydive.gateway.local_omni", None)
    fallback = Mock()
    monkeypatch.setitem(sys.modules, "peft", fallback)
    with pytest.raises(ImportError):
        main(export.argv)
    fallback.PeftModel.from_pretrained.assert_not_called()
    export.download.assert_not_called()


def test_local_export_preserves_adapter_metadata(export, tmp_path):
    (tmp_path / "openskydive_training.json").write_text('{"image_max_pixels": 1234}', encoding="utf-8")
    assert main(["--init-adapter", "sft", "--adapter", str(tmp_path), "--output", str(export.meta.parent)]) == 0
    meta = json.loads(export.meta.read_text(encoding="utf-8"))
    assert "preset" not in meta
    assert meta["image_max_pixels"] == 1234
    assert meta["base_model"] == "training/cache/Qwen2.5-Omni-3B"
    export.download.assert_not_called()
    assert export.loader.call_args_list == [
        call(export.base.return_value, "sft"),
        call(export.first.merge_and_unload.return_value, str(tmp_path)),
    ]
