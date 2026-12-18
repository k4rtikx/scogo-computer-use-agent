"""Stage a trained OpenSkydive LoRA adapter and publish it to the Hugging Face Hub.

The uploaded repository contains the PEFT adapter files, a model card
(``training/hf_model_card.md``), the Qwen Research License (required for
redistribution of derivatives of Qwen2.5-Omni), a NOTICE file, and the local
training/evaluation result JSONs.

Examples:
    # Inspect what would be uploaded (no network, no login needed)
    python training/push_to_hf.py --repo <hf-user>/openskydive-omni-3b-lora-v2 --dry-run

    # Log in once with `hf auth login`, then upload
    python training/push_to_hf.py --repo <hf-user>/openskydive-omni-3b-lora-v2
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

BASE_MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
DEFAULT_ADAPTER_DIR = TRAINING_DIR / "outputs" / "qwen25-omni-3b-lora-v2"
DEFAULT_TEMPLATE = TRAINING_DIR / "hf_model_card.md"
DEFAULT_LICENSE = TRAINING_DIR / "cache" / "Qwen2.5-Omni-3B" / "LICENSE"
DEFAULT_RESULTS_DIR = TRAINING_DIR / "results"

ADAPTER_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "train_log.jsonl",
]
RESULT_FILES = [
    "v2_lora_train_summary.json",
    "v2_local_eval_base.json",
    "v2_local_eval_lora.json",
]

NOTICE_TEMPLATE = """OpenSkydive {label}
Improved using Qwen.

Base model: {base_model}
Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

This repository contains a LoRA adapter trained by the OpenSkydive project
(https://github.com/wr-web/openskydive) on virtual-desktop and/or real desktop
demonstration trajectories. Modified files relative to the base model: the LoRA
adapter weights (adapter_model.safetensors) and adapter_config.json.
"""
NOTICE_TEXT = NOTICE_TEMPLATE.format(label="Omni-3B LoRA (v2)", base_model=BASE_MODEL_ID)


def build_staging_dir(
    adapter_dir: Path,
    stage_dir: Path,
    repo_id: str,
    *,
    base_model: str = BASE_MODEL_ID,
    template_path: Path | None = None,
    license_path: Path | None = None,
    results_dir: Path | None = None,
    result_files: list[str] | None = None,
) -> list[Path]:
    """Copy adapter + model card + license into *stage_dir* and return staged files."""
    adapter_dir = Path(adapter_dir)
    stage_dir = Path(stage_dir)
    config_src = adapter_dir / "adapter_config.json"
    weights_src = adapter_dir / "adapter_model.safetensors"
    missing = [p.name for p in (config_src, weights_src) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{adapter_dir} is missing adapter files: {', '.join(missing)}")

    template = Path(template_path) if template_path else DEFAULT_TEMPLATE
    if not template.is_file():
        raise FileNotFoundError(f"model card template not found: {template}")
    license_src = Path(license_path) if license_path else DEFAULT_LICENSE
    if not license_src.is_file():
        raise FileNotFoundError(
            f"base-model license not found: {license_src}; pass --license-file <path to Qwen Research LICENSE>"
        )

    stage_dir.mkdir(parents=True, exist_ok=True)
    for name in ADAPTER_FILES:
        src = adapter_dir / name
        if src.is_file():
            shutil.copy2(src, stage_dir / name)

    config = json.loads(config_src.read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = base_model
    (stage_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    card = template.read_text(encoding="utf-8").replace("{repo_id}", repo_id)
    (stage_dir / "README.md").write_text(card, encoding="utf-8")

    shutil.copy2(license_src, stage_dir / "LICENSE")
    label = repo_id.rstrip("/").split("/")[-1] or "LoRA adapter"
    (stage_dir / "NOTICE").write_text(NOTICE_TEMPLATE.format(label=label, base_model=base_model), encoding="utf-8")

    results_src = Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR
    if results_src.is_dir():
        out_results = stage_dir / "results"
        out_results.mkdir(exist_ok=True)
        for name in (result_files if result_files is not None else RESULT_FILES):
            src = results_src / name
            if src.is_file():
                shutil.copy2(src, out_results / name)

    return sorted(p for p in stage_dir.rglob("*") if p.is_file())


def upload_staging_dir(stage_dir: Path, repo_id: str, *, private: bool = False, commit_message: str = "Upload OpenSkydive Omni-3B LoRA v2") -> str:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "huggingface_hub is not installed; run `pip install huggingface_hub` "
            "(the training venv already includes it)."
        ) from exc
    api = HfApi()
    who = api.whoami()
    print(f"uploading as {who.get('name', '?')} -> {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER_DIR), help="Local adapter directory to upload")
    parser.add_argument("--repo", required=True, help="Hugging Face model repo id, e.g. <user>/openskydive-omni-3b-lora-v2")
    parser.add_argument("--base-model", default=BASE_MODEL_ID, help="Base model id written into adapter_config.json")
    parser.add_argument("--stage-dir", default=None, help="Keep the staged upload folder at this path")
    parser.add_argument("--license-file", default=None, help="Qwen Research License file (defaults to the local base-model cache)")
    parser.add_argument("--results-dir", default=None, help="Directory with v2 result JSONs to include (default: training/results)")
    parser.add_argument("--result-files", default=None, help="Comma-separated result JSON filenames to include (default: v2 set)")
    parser.add_argument("--card-template", default=None, help="Model card markdown template (default: training/hf_model_card.md)")
    parser.add_argument("--private", action="store_true", help="Create the repo as private")
    parser.add_argument("--commit-message", default="Upload OpenSkydive Omni-3B LoRA v2")
    parser.add_argument("--dry-run", action="store_true", help="Stage the files and print them without uploading")
    args = parser.parse_args(argv)
    if "/" not in args.repo.strip():
        parser.error("--repo must be in <owner>/<name> form")
    repo_id = args.repo.strip().strip("/")

    keep = args.stage_dir is not None
    stage = Path(args.stage_dir) if keep else Path(tempfile.mkdtemp(prefix="openskydive-hf-"))
    try:
        files = build_staging_dir(
            Path(args.adapter),
            stage,
            repo_id,
            base_model=args.base_model,
            template_path=Path(args.card_template) if args.card_template else None,
            license_path=Path(args.license_file) if args.license_file else None,
            results_dir=Path(args.results_dir) if args.results_dir else None,
            result_files=[x.strip() for x in args.result_files.split(",") if x.strip()] if args.result_files else None,
        )
        total = sum(f.stat().st_size for f in files)
        print(f"staged {len(files)} files ({total / 1e6:.1f} MB) in {stage}")
        for f in files:
            print(f"  {f.relative_to(stage).as_posix():<40} {f.stat().st_size:>12,d} bytes")
        if args.dry_run:
            print("dry run: nothing uploaded")
            return 0
        url = upload_staging_dir(stage, repo_id, private=args.private, commit_message=args.commit_message)
        print(f"uploaded: {url}")
        return 0
    finally:
        if not keep:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
