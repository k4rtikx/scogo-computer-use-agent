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

# OpenSkydive Omni-3B Compact L2 LoRA v2 (≤500 ms end-to-end)

**Improved using Qwen.** This repository hosts a LoRA adapter for
[`Qwen/Qwen2.5-Omni-3B`](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) trained for
OpenSkydive's **L2 local light-thinking action tier** in the three-tier
architecture (L1 streaming gate → L2 local action ≤500 ms target → L3 external
large model). v2 is trained on the fuller `mixed_omni_vla` mixture
(virtual_v2 + committed VideoCUA sample) and is served as a merged fp16 thinker
with vLLM.

- **Model repo:** [`{repo_id}`](https://huggingface.co/{repo_id})
- **Adapter:** LoRA `r=16`, `alpha=32`, dropout `0.05` on thinker LM
  attention/MLP projections; audio/vision towers frozen; **29.93M trainable
  params** (0.631% of 4.74B thinker parameters).
- **Output format:** compact command DSL — e.g. `click 76 124 Notes app icon`,
  `type hello world`, `key ctrl+s`, `done Saved the note.` (one command per
  line; optional `think:` line). Codec: `openskydive/compact.py`. Compact targets
  average ~3× fewer tokens than verbose JSON (virtual_v2 11.7 vs 35.4 tokens;
  VideoCUA 8.3 vs 26.7).

## Training

- **Data (`training/data/mixed_omni_vla`):** **472 training records** = full
  virtual-desktop v2 split (227) + committed **VideoCUA** ServiceNow desktop
  demonstration sample (245; MIT, CUA-Suite arXiv:2603.24440); 194 two-action
  chunks; 311 temporal `prev_image` records. Eval tasks are held-out.
- **Hyperparameters:** 1 epoch, gradient accumulation 8, lr 1e-4 cosine, **59
  optimizer steps**, bf16, LoRA r=16/α=32, response-only loss masking,
  `--image-max-pixels 262144`, `--compact --include-chunks`.
- **Outcome:** loss 1.4905 → 0.4657 (mean 1.0111), 882.9 s on one NVIDIA
  RTX 5060 Ti 16 GB, peak VRAM 12.96 GB. Summary:
  [`results/3b_compact_v2_train_summary.json`](results/3b_compact_v2_train_summary.json).

## Serving (≤ 500 ms)

For latency, **merge the adapter into the base**, export a thinker-only fp16
checkpoint (8.8 GB) and serve with **vLLM 0.35** (FlashAttention v2 +
torch.compile, `max_pixels=65536`, max 2 images, greedy temperature 0,
images-before-text training-aligned prompts):

```bash
python training/export_merged_l2.py --model Qwen/Qwen2.5-Omni-3B \
  --adapter <local_adapter_dir> --output <merged_fp16_dir> --dtype fp16
# inside WSL2/Linux: scheduling script in repo
training/serve_l2_vllm.sh <merged_fp16_dir>          # OpenAI-compatible :8000
# OpenSkydive settings: tier_mode=auto (or L1), l2_base_url=http://127.0.0.1:8000/v1,
# l2_model=local-omni, l2_format=compact, tier_latency_budget_ms=500
```

## Evaluation (RTX 5060 Ti 16 GB, vLLM, compact v2)

Real HTTP benchmark with OpenSkydive's `OpenAICompatProvider` (prompt build +
image data URLs + streamed response + compact parse):

| Bench | Exact / parsed | Latency | TTFT |
| --- | --- | --- | --- |
| virtual_v2 next-action (24 rec) | **18/24 (75.0%)**, parsed 24/24 | **avg 242.8 ms · p50 220.6 ms · p95 339.3 ms** | avg 133.0 / p50 120.2 / p95 180.8 ms |
| VideoCUA next-action (32 rec) | 2/32 (6.2%), parsed 32/32 | **avg 206.8 ms · p50 221.6 ms · p95 237.1 ms** | avg 168.2 / p50 173.3 ms |

Full OpenSkydive AgentEngine loop (VirtualRuntime capture → L1 gate → L2 vLLM →
compact parse → safety → execute), `training/eval_engine_l2.py`:

| Task | Success | Steps | Per-call latency | Wall |
| --- | --- | --- | --- | --- |
| Write a note (EN) | ✅ | 3 | 268.5 / 304.1 / 263.8 ms | 0.97 s |
| Take a note (EN) | ✅ | 3 | 221.6 / 233.3 / 242.6 ms | 0.79 s |
| Chinese note | ✅ | 3 | 218.1 / 233.4 / 239.9 ms | 0.79 s |
| Send a message (EN) | ❌ (accuracy: compact v2 misclick/action) | 3 | 221.5 / 201.5 / 240.5 ms | 0.78 s |

All successful-task steps are **218–304 ms**, well under the 500 ms target,
including capture (~3–13 ms), prompt build, HTTP streaming, parse, tier-1
safety and action execution. v1 (`rui232/openskydive-omni-3b-compact-lora`) was
17/24 exact; **v2 improves to 18/24** at the same ~220–240 ms latency. The
training-aligned JSON v2 adapter (`rui232/openskydive-omni-3b-lora-v2`,
95.8% exact) can be served through the same vLLM stack with
`l2_format="json"` for higher accuracy at somewhat higher latency.

Results JSONs: `results/3b_compact_v2_vllm_eval.json`,
`results/3b_compact_v2_vllm_videocua.json`,
`results/3b_compact_v2_engine_e2e.json`.

## Limitations

- **Accuracy:** virtual_v2 18/24 (75%) and 4/8 closed-loop rollout; VideoCUA
  held-out 2/32 (real-app generalization needs more data/epochs; the full
  VideoCUA 10K tasks + GroundCUA grounding data are the next data step).
- **Serving dependency:** ≤500 ms measured with vLLM on WSL2/Linux with GPU
  passthrough (no native Windows vLLM wheel); naive `transformers.generate`
  is ~1.4–1.8 s. Model weights exported/merged are 8.8 GB fp16.
- **No safety training:** safety is enforced outside the model by OpenSkydive's
  tiered classifier/monitor; do not deploy raw policies without guardrails.
- **License:** derivative of Qwen2.5-Omni-3B under the Qwen Research License
  Agreement (non-commercial research/evaluation only; see `LICENSE`/`NOTICE`).
  Commercial use requires a separate license from Alibaba Cloud.

OpenSkydive is an independent open-source project, not affiliated with or
endorsed by OpenAI or Alibaba Cloud.
