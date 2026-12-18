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
- low-latency
- compact-actions
- qwen2.5-omni
- openskydive
---

# OpenSkydive Omni-3B Compact L2 LoRA (low-latency)

**Improved using Qwen.** This repository hosts a LoRA adapter for
[`Qwen/Qwen2.5-Omni-3B`](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) trained for
OpenSkydive's **L2 local light-thinking action tier** in the three-tier
architecture (L1 streaming gate → L2 local action ≤500 ms target → L3 external
large model).

- **Model repo:** [`{repo_id}`](https://huggingface.co/{repo_id})
- **Adapter:** LoRA `r=16`, `alpha=32`, dropout `0.05` on thinker LM
  attention/MLP projections; audio/vision towers frozen; **29.93M trainable
  params** (0.631% of 4.74B thinker parameters).
- **Output format:** compact command DSL instead of verbose JSON — e.g.
  `click 76 124 Notes app icon`, `type hello world`, `key ctrl+s`,
  `done Saved the note.` (one command per line; optional `think:` line).
  Codec: `openskydive/compact.py` in the repo. This cuts target tokens ~3×
  on the virtual/VideoCUA eval sets (virtual_v2 mean 35.4 → 11.7 tokens;
  VideoCUA 26.7 → 8.3 tokens).

## Training

- **Data (`training/data/mixed_7b`):** balanced 256-record mixture (128
  virtual-desktop v2 + 128 real **VideoCUA** ServiceNow desktop demonstration
  records; 104 two-action chunks; 165 temporal `prev_image` records). VideoCUA
  is MIT-licensed (CUA-Suite, arXiv:2603.24440); cite it when publishing results.
- **Hyperparameters:** 1 epoch, gradient accumulation 8, lr 1e-4 cosine, 32
  optimizer steps, bf16, LoRA r=16/α=32, response-only loss masking,
  `--image-max-pixels 262144`, `--compact --include-chunks`.
- **Outcome:** loss 1.8541 → 0.7030 (mean 0.9996), 465.1 s on one NVIDIA
  RTX 5060 Ti 16 GB, peak VRAM 12.96 GB. Summary:
  [`results/3b_compact_train_summary.json`](results/3b_compact_train_summary.json).

## Serving / usage

The adapter expects the **compact prompt** (not the JSON prompt):

```python
from openskydive.providers.base import build_system_prompt, build_history_text
# compact=True asks for compact command lines; then wrap an OpenAI-compatible
# L2 endpoint with CompactAdapterProvider or parse with parse_compact_commands().
```

In OpenSkydive, point `l2_base_url` at any OpenAI-compatible server hosting
`Qwen/Qwen2.5-Omni-3B` + this adapter and set `tier_mode` to `auto`/`L2`/`L1`
with `tier_latency_budget_ms=500`; `OpenAICompatProvider(compact=True)` sends the
compact prompt and `CompactAdapterProvider` converts streamed lines into engine
JSON actions, with automatic fallback to L3 on timeout or parse error.

Direct evaluation with the repo harness:

```bash
python training/evaluate_omni.py --model Qwen/Qwen2.5-Omni-3B \
  --adapter <local_adapter_dir> --compact --max-new-tokens 40 \
  --data training/data/virtual_v2 --prev-frame --audio-rollout \
  --max-records 24 --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144
python training/evaluate_omni.py --model Qwen/Qwen2.5-Omni-3B \
  --adapter <local_adapter_dir> --compact --max-new-tokens 40 --no-rollout \
  --data training/data/videocua_sample --image-max-pixels 262144
```

## Evaluation

virtual_v2 held-out (24 single-action records / 8 closed-loop tasks) and
VideoCUA held-out (32 records), evaluated on the RTX 5060 Ti 16 GB:

| Eval | Next-action exact | Parsed | Rollout | Latency |
| --- | --- | --- | --- | --- |
| virtual_v2 (v1, no stop strings, 40 tokens) | 17/24 (70.8%) | 24/24 | 4/8 (50%) | 3.77 s (prep 28 ms, gen 3744 ms, 40 tok) |
| virtual_v2 (stop-fix, explicit EOS + stop strings) | 17/24 (70.8%) | 24/24 | 4/8 (50%) | **1.77 s** (prep ~30 ms, gen ~1.74 s, ~12 tok) |
| VideoCUA (v1) | 2/32 (6.2%) | 32/32 | — | 3.60 s |
| VideoCUA (stop-fix, explicit EOS + stop strings) | 2/32 (6.2%) | 32/32 | — | **1.42 s** (p50 1.49; prep 16 ms, gen 1406 ms, 8.8 tok) |
| Ablation: `--image-max-pixels 65536`, 8 rec | 7/8 (87.5%) | 8/8 | — | 1.57 s (p50 1.54) |
| Ablation: 4-bit load, 4 rec | 4/4 (100%) | 4/4 | — | 2.16 s |

The v1 latency was caused by the base checkpoints' missing `eos_token_id` /
stop handling: the model wrote a trailing hallucinated "Human:" turn until the
40-token cap. Explicit `eos_token_id` + compact stop strings in
`evaluate_omni.py` and the OpenAI-compatible L2 payload cut output to ~12 tokens
and latency to ~1.6–1.8 s. This is still above the 500 ms target with naive
`transformers.generate`; see
[docs/LATENCY_AND_TIERS.md](https://github.com/wr-web/openskydive/blob/main/docs/LATENCY_AND_TIERS.md)
for the bottleneck decomposition and serving roadmap.

## Latency note (honest)

`evaluate_omni.py` reports preprocess + generate latency, p50/p95, output token
count and decode tokens/s. On the local RTX 5060 Ti with naive unbatched
`transformers.generate`, a single compact action is ~1.4–1.8 s (12-token
output; prefill/vision + per-token decode dominate) — **not** yet the 500 ms
target. The 500 ms path requires serving optimisations described in
[docs/LATENCY_AND_TIERS.md](https://github.com/wr-web/openskydive/blob/main/docs/LATENCY_AND_TIERS.md):
reduced image-token budget, paged-attention serving (vLLM / TensorRT-LLM /
llama.cpp), cached/KV reuse across frames, and a hybrid-SWA/MTP backbone. The
exact measured numbers for this adapter are in `results/` and the repo docs.

## Limitations

- **Small research artifact:** 256 training records; VideoCUA subset is four
  apps; not a general-purpose computer-use model.
- **Compact parser scope:** single-step command lines; complex multi-object
  reasoning is better handled by L3.
- **No safety training:** OpenSkydive enforces tier-1/tier-2 safety outside the
  model. Do not deploy raw policies without equivalent guardrails.
- **License:** derivative of Qwen2.5-Omni-3B under the Qwen Research License
  Agreement (non-commercial research/evaluation only; see `LICENSE`/`NOTICE`).
  Commercial use requires a separate license from Alibaba Cloud.

OpenSkydive is an independent open-source project, not affiliated with or
endorsed by OpenAI or Alibaba Cloud.
