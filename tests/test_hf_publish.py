"""Offline tests for Hugging Face adapter staging (no network access)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import push_to_hf  # noqa: E402


def _make_adapter(tmp_path: Path) -> tuple[Path, Path, Path]:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "training/cache/Qwen2.5-Omni-3B", "r": 16}),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    (adapter / "unrelated.bin").write_bytes(b"skip me")
    license_src = tmp_path / "LICENSE"
    license_src.write_text("Qwen Research License", encoding="utf-8")
    results = tmp_path / "results"
    results.mkdir()
    (results / "v2_lora_train_summary.json").write_text('{"status": "ok"}', encoding="utf-8")
    (results / "v2_local_eval_base.json").write_text("{}", encoding="utf-8")
    (results / "v2_local_eval_lora.json").write_text("{}", encoding="utf-8")
    (results / "v2_train_stdout.log").write_text("log", encoding="utf-8")
    return adapter, license_src, results


def test_build_staging_dir_rewrites_base_model_and_bundles_license(tmp_path):
    adapter, license_src, results = _make_adapter(tmp_path)
    stage = tmp_path / "stage"

    files = push_to_hf.build_staging_dir(
        adapter, stage, "user/openskydive-omni-3b-lora-v2", license_path=license_src, results_dir=results
    )

    rel = {f.relative_to(stage).as_posix() for f in files}
    assert {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "README.md", "LICENSE", "NOTICE"} <= rel
    assert "unrelated.bin" not in rel
    assert "results/v2_lora_train_summary.json" in rel
    assert "results/v2_train_stdout.log" not in rel

    config = json.loads((stage / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["base_model_name_or_path"] == "Qwen/Qwen2.5-Omni-3B"
    assert config["r"] == 16

    card = (stage / "README.md").read_text(encoding="utf-8")
    assert "user/openskydive-omni-3b-lora-v2" in card
    assert "Improved using Qwen" in card
    assert "{repo_id}" not in card
    assert (stage / "LICENSE").read_text(encoding="utf-8") == "Qwen Research License"
    notice = (stage / "NOTICE").read_text(encoding="utf-8")
    assert "Qwen RESEARCH LICENSE AGREEMENT" in notice
    assert "Improved using Qwen" in notice


def test_build_staging_dir_requires_adapter_files_and_license(tmp_path):
    adapter, license_src, results = _make_adapter(tmp_path)
    with pytest.raises(FileNotFoundError):
        push_to_hf.build_staging_dir(tmp_path / "missing", tmp_path / "stage", "user/x", license_path=license_src)
    with pytest.raises(FileNotFoundError):
        push_to_hf.build_staging_dir(
            adapter, tmp_path / "stage2", "user/x", license_path=tmp_path / "no-license", results_dir=results
        )
