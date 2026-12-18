---
license: other
license_name: qwen-research
license_link: LICENSE
base_model: Qwen/Qwen2.5-Omni-3B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- en
- zh
tags:
- lora
- peft
- computer-use
- gui-agent
- qwen2.5-omni
- openskydive
---

# OpenSkydive Omni-3B LoRA (v2)

**Improved using Qwen.** This repository hosts a LoRA adapter for
[`Qwen/Qwen2.5-Omni-3B`](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) that
turns its thinker into a computer-use policy for the
[OpenSkydive](https://github.com/wr-web/openskydive) agent — an open-source
real-time desktop agent inspired by, and built from a static teardown of, OpenAI
Skydive.

- **Model repo:** [`{repo_id}`](https://huggingface.co/{repo_id})
- **Adapter:** LoRA (`r=16`, `alpha=32`, dropout `0.05`) on all thinker LM
  attention/MLP projections (`q, k, v, o, gate, up, down`); audio and vision
  towers frozen; 29.9 M trainable params (0.63% of 4.74 B).
- **Training code & data:** [wr-web/openskydive](https://github.com/wr-web/openskydive)
  (`training/`, Apache-2.0).

## What it does

Input: a 1280×800 desktop screenshot, optionally the previous screenshot
(temporal context) and/or a spoken instruction WAV (English or Chinese), plus a
short history of previous steps and the task.

Output: exactly one JSON object — either a single action (`click`,
`double_click`, `right_click`, `move`, `drag`, `scroll`, `type`, `key`, `wait`,
`annotate`, `ask`, `done`) or a batched two-action chunk:

```json
{"thought": "...", "message": "...", "action": {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"}}
```

```json
{"thought": "...", "message": "", "actions": [{"type": "click", "...": "..."}, {"type": "type", "text": "..."}]}
```

The prompt format (system prompt, image ordering, history, chunk instruction) is
defined in [`training/omni_common.py`](https://github.com/wr-web/openskydive/blob/main/training/omni_common.py).

## Evaluation

On-device greedy decoding, single NVIDIA RTX 5060 Ti 16 GB, bf16,
`--image-max-pixels 262144`, on the first 8 of the 13 held-out tasks in the v2
dataset (24 single-action eval records; rollout with `--rollout-steps 6
--max-tasks 8 --audio-rollout --prev-frame`):

| Model | Next-action exact | Parsed JSON | Avg latency | Closed-loop success |
| --- | --- | --- | --- | --- |
| Qwen2.5-Omni-3B base | 2/24 (8.3%) | 12/24 (50%) | 4.39 s | 0/8 (0%) |
| + this v2 LoRA adapter | **23/24 (95.8%)** | **24/24 (100%)** | 8.52 s | **7/8 (87.5%)** |

The single closed-loop miss (t009, audio instruction) typed “Meet the team at
9:30 in the morning.” instead of the requested “nine thirty” and stopped with
`done`. Full result JSONs are in [`results/`](results). Latency is unbatched
on-device generation with no inference server — not a real-time/latency claim.

## Training

- **Data:** OpenSkydive virtual-desktop expert dataset v2 — 227 train records
  (131 single actions + 96 two-action chunks; 157 with `prev_image`; 90 with
  synthesized English/Chinese audio instructions) generated deterministically
  on a rendered 1280×800 virtual desktop (Notes, Files, Messages, Photos apps).
  The eval split (85 records, 13 tasks) has disjoint task IDs. The dataset is
  in the GitHub repo (`training/data/virtual_v2`, Apache-2.0).
- **Hyperparameters:** 2 epochs, gradient accumulation 8, lr 1e-4 cosine, 56
  optimizer steps, bf16, gradient checkpointing, response-only loss masking,
  `--image-max-pixels 262144`, LoRA `r=16` / `alpha=32` / dropout `0.05`.
- **Compute / outcome:** 993 s on one RTX 5060 Ti 16 GB, peak 13.44 GB VRAM,
  training loss 1.224 → 0.068 (mean 0.331). Summary in
  [`results/v2_lora_train_summary.json`](results/v2_lora_train_summary.json).

## Usage

```python
import torch
from peft import PeftModel
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

base_id = "Qwen/Qwen2.5-Omni-3B"
model_id = "{repo_id}"

processor = Qwen2_5OmniProcessor.from_pretrained(base_id)
if hasattr(processor, "image_processor"):
    processor.image_processor.max_pixels = 262144  # match training

base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
)
model = PeftModel.from_pretrained(base, model_id).to("cuda").eval()
```

For end-to-end evaluation on the virtual desktop:

```bash
python training/evaluate_omni.py --data training/data/virtual_v2 \
  --model Qwen/Qwen2.5-Omni-3B --adapter <local_adapter_dir> \
  --prev-frame --rollout-steps 6 --max-tasks 8 --audio-rollout \
  --image-max-pixels 262144
```

## Limitations

- **Narrow domain:** trained only on the synthetic OpenSkydive virtual desktop
  (four apps, 1280×800, fixed layout) with 48 scripted tasks. It is not a
  general-purpose computer-use model and has not been evaluated on OSWorld or
  real desktops.
- **Small research artifact:** 3B-parameter base + LoRA adapter; no claim of
  parity with frontier computer-use models.
- **No safety training:** safety in OpenSkydive is enforced by the agent's
  deterministic tier-1 classifier and optional tier-2 monitor, not by this
  model. Do not deploy the raw policy without equivalent guardrails.
- **Batched chunks** are only trained for deterministic two-step patterns and
  are not guaranteed valid for arbitrary actions.
- **License:** non-commercial research/evaluation only (see below).

## License and attribution

**Improved using Qwen.** This adapter is a derivative work of
[Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), distributed
under the **Qwen Research License Agreement** (non-commercial research or
evaluation purposes only; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
Commercial use requires a separate license from Alibaba Cloud.
Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c)
Alibaba Cloud. All Rights Reserved.

OpenSkydive is an independent open-source project, not affiliated with or
endorsed by OpenAI or Alibaba Cloud. “Skydive” refers to the OpenAI product we
studied; OpenAI Skydive is not part of this repository.
