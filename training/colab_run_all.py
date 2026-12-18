"""Run OpenSkydive omni LoRA training + base/LoRA evaluation on a Colab GPU session."""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = "/content/openskydive"
os.chdir(ROOT)


def run(cmd: list[str], timeout: float | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, timeout=timeout)
    print(f"-> exit {proc.returncode} in {time.time() - t0:.0f}s", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "peft", "accelerate", "qwen-omni-utils", "soundfile"])
run([sys.executable, "-c", "import torch; print('GPU', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'GB')"])
run(
    [
        sys.executable,
        "training/train_lora.py",
        "--model",
        "Qwen/Qwen2.5-Omni-3B",
        "--data",
        "training/data/virtual",
        "--output",
        "training/outputs/qwen25-omni-3b-lora",
        "--results",
        "training/results/lora_train_summary.json",
        "--epochs",
        "3",
        "--grad-accum",
        "8",
        "--lr",
        "1e-4",
    ]
)
run(
    [
        sys.executable,
        "training/evaluate_omni.py",
        "--model",
        "Qwen/Qwen2.5-Omni-3B",
        "--data",
        "training/data/virtual",
        "--out",
        "training/results/eval_base.json",
    ]
)
run(
    [
        sys.executable,
        "training/evaluate_omni.py",
        "--model",
        "Qwen/Qwen2.5-Omni-3B",
        "--adapter",
        "training/outputs/qwen25-omni-3b-lora",
        "--data",
        "training/data/virtual",
        "--out",
        "training/results/eval_lora.json",
        "--audio-rollout",
    ]
)
print("ALL_DONE", flush=True)
