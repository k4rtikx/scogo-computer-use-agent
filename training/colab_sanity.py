"""Quick Colab sanity check: install deps, verify GPU, and test Omni processor encoding."""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = "/content/openskydive"
os.chdir(ROOT)
sys.path.insert(0, ROOT + "/training")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "peft", "accelerate", "qwen-omni-utils", "soundfile"])

import torch  # noqa: E402
import transformers  # noqa: E402

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-gpu", flush=True)
print("transformers", transformers.__version__, flush=True)
print("has thinker class:", hasattr(transformers, "Qwen2_5OmniThinkerForConditionalGeneration"), flush=True)
import qwen_omni_utils  # noqa: E402,F401

print("qwen_omni_utils ok", flush=True)

from omni_common import build_messages, load_jsonl  # noqa: E402
from transformers import Qwen2_5OmniProcessor  # noqa: E402

proc = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-3B")
data = ROOT + "/training/data/virtual"
recs = load_jsonl(data + "/eval.jsonl")
samples = [recs[0], next(r for r in recs if r.get("audio"))]
for r in samples:
    msgs = build_messages(r, data, include_target=False)
    enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    full_msgs = build_messages(r, data, include_target=True)
    full = proc.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
    plen = enc["input_ids"].shape[1]
    print(r["id"], r["modality"], {k: (tuple(v.shape), str(v.dtype)) for k, v in enc.items() if hasattr(v, "shape")}, flush=True)
    print("prompt_len", plen, "full_len", full["input_ids"].shape[1], "prefix_match", bool(torch.equal(full["input_ids"][:, :plen], enc["input_ids"])), flush=True)
print("SANITY_OK", flush=True)
