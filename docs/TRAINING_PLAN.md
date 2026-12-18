# OpenSkydive v3 staged training plan (high-accuracy + low-latency + generalization)

> Historical training plan. See the [roadmap](ROADMAP.md) for the current order of work.

This document is the end-to-end recipe for turning OpenSkydive from the small
472-record PoC adapter into a general, accurate and fast omni-VLA model. The
core diagnosis from earlier runs:

- The 256/472-record virtual-heavy adapters overfit the 1280x800 demo layout
  (repeating the Notes icon at `(77,123)` on a real desktop).
- Train/eval resolution started at `max_pixels=262144` while vLLM served
  `65536`, and real 4K screens were not mapped back into the model's 1280-wide
  coordinate frame (fixed by `actions.model_screen_size` +
  `rescale_action_to_screen`; regression tests in `tests/test_resolution.py`).

First real-data experiment results and negative findings are recorded in
[V3_EXPERIMENTS.md](V3_EXPERIMENTS.md).

The goal is **not** merely lower loss on the virtual demo. Every stage has
verifiable gates on real/open unseen data, real 4K/1080p/DPI screenshots and
closed-loop task success.

---

## 0. Data contract and quality gates

`training/build_mix.py` builds a self-contained dataset from a recipe JSON:

```bash
python training/build_mix.py --recipe training/mix_recipes/v3_l2_3b_pilot.json \
  --out training/data/mixed_v3_pilot
```

Quality gates enforced by the mixer:

- required `task`, `image`, valid `target` (single action or action chunk);
- image/screen-size agreement (`screen_size` must match the resized stored image);
- coordinates strictly inside the stored frame; clicks require a non-empty label;
- drop `noop` actions (configurable); missing `prev_image`/audio rejects the row;
- exact duplicate `(image hash, task, target)` records removed;
- `max_per_task` cap (default 20) with even temporal coverage;
- task-level train/eval isolation and source-namespaced IDs;
- weighted selection with capacity-aware rebalancing (no duplicated samples);
- deterministic seed and full `meta.json` provenance/filter statistics.

### Recommended v3 ratios (100K-step reference)

| Data bucket | Sources | Ratio | Role |
| --- | --- | ---: | --- |
| Open-source real trajectories | VideoCUA 18% + AgentNet 14% + ProCUA-SFT 8% | **40%** | real desktop apps, temporal actions, planning/CoT |
| Open-source real grounding | GroundCUA | **15%** | pixel-accurate click grounding and small elements |
| Real desktop self-collected | Windows/macOS 4K + 1080p + DPI scaling tasks | **15%** | target-domain layout/DPI distribution |
| Strong-teacher distillation | GPT-6.3 Astra / Gemini 4 / Claude on real screenshots + failure mining | **20%** | long-tail apps, recovery, verified labels |
| Synthetic | randomized virtual/synthetic UI | **10%** | DSL, audio, chunks, ask/safety, Chinese format coverage |

Recipes:

- `training/mix_recipes/v3_midtrain_3b.json` — Stage 0 grounding-heavy:
  GroundCUA 40%, VideoCUA 25%, AgentNet 10%, real_desktop 15%, distilled 10%.
- `training/mix_recipes/v3_l2_3b_pilot.json` — Stage 1 pilot 30K steps.
- `training/mix_recipes/v3_l2_3b_scale.json` — Stage 1 scale 100K steps.
- `training/mix_recipes/v3_7b_qlora.json` — 7B accuracy path 60K steps.

Output composition controls (enforced during sampling / training flags):
single-step outputs ~75–80%, 2-action chunks ~20–25%; temporal `prev_image`
~35–45%; audio instructions 5–10%; virtual synthetic capped at 10%.

### Teacher distillation protocol (high quality only)

```bash
# Example: Gemini 4 via local agy CLI, 3-vote self-consistency (majority >= 0.67).
python training/distill_teacher.py --teacher command \
  --command 'agy -p {prompt} --model gemini-4-carbon-high --mode plan' \
  --tasks training/data/real_desktop/train.jsonl --relabel \
  --votes 3 --vote-threshold 0.67 --timeout 180 \
  --out training/data/distilled_v3
```

Rules:
- use a teacher clearly stronger than the student, on **real** screenshots
  (4K/1080p/DPI variants, unseen apps, failure/recovery states);
- multi-vote self-consistency (`--votes`), keep only majority actions;
- verify click coordinates/labels with GroundCUA bboxes, GroundNext, or OCR
  when available; reject unverifiable labels;
- keep teacher share <= 25–30% so human/open real trajectories dominate;
- never include teacher outputs that fail `build_mix.py` coordinate/label gates.

---

## 1. Stage 0 — mid-training (visual/grounding foundation)

Purpose: adapt the Qwen2.5-Omni Thinker visual/language backbone to dense real
UI grounding before action-policy SFT. Use the grounding-heavy mixture, JSON
outputs (no compact restriction yet), lower LR, one epoch.

```bash
python training/build_mix.py \
  --recipe training/mix_recipes/v3_midtrain_3b.json \
  --out training/data/mixed_v3_midtrain

python training/train_lora.py \
  --model training/cache/Qwen2.5-Omni-3B \
  --data training/data/mixed_v3_midtrain \
  --stage midtrain --include-chunks \
  --image-max-pixels 65536 \
  --epochs 1 --grad-accum 16 --lr 5e-5 \
  --output training/outputs/qwen25-omni-3b-midtrain-v3 \
  --results training/results/3b_midtrain_v3_summary.json

# Merge into thinker-only base for Stage 1 SFT.
python training/export_merged_l2.py \
  --model training/cache/Qwen2.5-Omni-3B \
  --adapter training/outputs/qwen25-omni-3b-midtrain-v3 \
  --output training/outputs/qwen25-omni-3b-midtrain-v3-thinker-bf16 \
  --dtype bf16
```

Optionally run mid-training with the original non-LoRA backbone for longer
compute if a larger corpus is available; the LoRA path above is what fits the
16 GB RTX 5060 Ti and keeps the recipe reproducible.

**Stage-0 gate**: GroundCUA held-out click grounding / VideoCUA built-in
accuracy improves over base without degrading `virtual_v2` format validity.
If mid-training hurts action following, lower LR / epochs or skip to Stage 1.

---

## 2. Stage 1 — task SFT (compact L2 + 7B accuracy path)

### 2.1 3B compact L2 (≤500 ms path)

```bash
python training/build_mix.py \
  --recipe training/mix_recipes/v3_l2_3b_pilot.json \
  --out training/data/mixed_v3_pilot

python training/train_lora.py \
  --model training/outputs/qwen25-omni-3b-midtrain-v3-thinker-bf16 \
  --data training/data/mixed_v3_pilot \
  --stage sft --compact --include-chunks \
  --image-max-pixels 65536 \
  --epochs 2 --grad-accum 16 --lr 1e-4 \
  --output training/outputs/qwen25-omni-3b-compact-v3 \
  --results training/results/3b_compact_v3_pilot_summary.json

python training/export_merged_l2.py \
  --model training/outputs/qwen25-omni-3b-midtrain-v3-thinker-bf16 \
  --adapter training/outputs/qwen25-omni-3b-compact-v3 \
  --output training/outputs/qwen25-omni-3b-compact-v3-thinker-fp16 \
  --dtype fp16
```

Then scale to the 100K recipe (`v3_l2_3b_scale.json`) once the pilot passes
the real-domain gates. Keep `max_pixels=65536` identical across training,
evaluation and vLLM serving; if raising serving `max_pixels` for the accuracy
path, re-benchmark latency and keep train/eval/serve identical.

### 2.2 7B QLoRA accuracy path

```bash
python training/build_mix.py --recipe training/mix_recipes/v3_7b_qlora.json \
  --out training/data/mixed_v3_7b
python training/train_lora.py \
  --model training/cache/Qwen2.5-Omni-7B \
  --data training/data/mixed_v3_7b \
  --stage sft --include-chunks --load-in-4bit --dtype bf16 \
  --image-max-pixels 131072 --epochs 1 --grad-accum 16 --lr 1e-4 \
  --output training/outputs/qwen25-omni-7b-qlora-v3 \
  --results training/results/7b_qlora_v3_summary.json
```

7B can also use thought/CoT-rich open data; keep it as the accuracy/L3 or
high-accuracy L2 option rather than the ≤500 ms default.

### Serving and evaluation parity

```bash
training/serve_l2_vllm.sh training/outputs/qwen25-omni-3b-compact-v3-thinker-fp16
python training/eval_l2_server.py --base-url http://127.0.0.1:8000/v1 \
  --data training/data/virtual_v2 --max-records 24
python training/eval_engine_l2.py --base-url http://127.0.0.1:8000/v1
```

Mandatory evaluation suites:
1. `virtual_v2` — format/DSL/regression and latency.
2. Unseen VideoCUA apps — real screenshot next-action and grounding
   (`python training/eval_real_l2.py --data <dir> --eval-file <jsonl>`).
3. **Real desktop eval**: own/team Windows 4K + 1080p at 100/125/150/200% DPI,
   ≥20 apps, 200–500 steps; report click accuracy, next-action exact, closed-loop
   success and per-step latency after canonical coordinate rescaling.
4. Trace audit: no repeated stale coordinates across unrelated apps.

Pilot gates (proposed; re-baseline the real suite before training):
- v3 pilot: VideoCUA unseen next-action ≥ 25–30% (baseline 6.25%),
  real desktop click accuracy ≥ 50% (vs PoC near-zero),
  `virtual_v2` exact not below 70%,
  vLLM p95 HTTP step ≤ 500 ms, AgentEngine per-call p95 ≤ 500 ms.
- Scale stage must improve held-out real tasks without regressing latency gates;
  reject any checkpoint that only improves virtual demos.

---

## 3. Stage 2 — post-training with verifiable RL environment

### 3.1 Verifiable environment (`training/rl_env.py`)

`VerifiableDesktopEnv` resets a fresh 1280x800 virtual desktop and exposes
`async step(action) -> (obs, reward, done, info)` with programmatic verifiers
for notes, messages, file deletion, open app, photo circle-sun annotation and
GitHub starring. Rewards: +1 success, partial progress shaping, per-step cost,
invalid/duplicate-action penalties. Tasks are deterministic from a seed and
cover randomized phrases/app states.

```bash
python training/rl_env.py --export training/data/rl_tasks_v3.jsonl --n 256 --seed 7
python training/rl_env.py --smoke --seed 3     # scripted expert self-test
```

The environment is intentionally a safe, fast, fully verifiable target for the
first RL iterations. Extend task verifiers toward real desktop / browser /
OSWorld-style tasks as the real evaluation harness grows.

### 3.2 Rollout collection + rejection sampling + preferences

```bash
python training/collect_rollouts.py --policy provider \
  --base-url http://127.0.0.1:8000/v1 --model local-omni --format compact \
  --tasks training/data/rl_tasks_v3.jsonl --group-size 4 --temperature 0.8 \
  --out-dir training/data/rl_rollouts_v3 \
  --sft-out training/data/rl_sft_v3 \
  --prefs-out training/data/rl_prefs_v3/preferences.jsonl
```

- `rl_sft_v3`: only successful trajectories, standard JSONL format (compatible
  with `train_lora.py`), with per-record `rl_total_reward`.
- `preferences.jsonl` (optional `--prefs-out`): same-state chosen/rejected
  action pairs ranked by verifiable final reward, for offline analysis; online
  policy optimization uses DeepSeek GRPO below.

### 3.3 Reward-weighted rejection-sampling SFT (RFT)

```bash
python training/train_lora.py \
  --model training/outputs/qwen25-omni-3b-compact-v3-thinker-fp16 \
  --data training/data/rl_sft_v3 \
  --stage rft --reward-weighting --compact --include-chunks \
  --image-max-pixels 65536 --epochs 1 --grad-accum 8 --lr 5e-5 \
  --output training/outputs/qwen25-omni-3b-compact-v3-rft \
  --results training/results/3b_compact_v3_rft_summary.json
```

### 3.4 DeepSeek-style GRPO (online group-relative RL)

DPO was found to be unstable with multimodal gradient checkpointing on 16 GB,
so post-training uses **DeepSeek GRPO** (Group Relative Policy Optimization,
DeepSeekMath/R1): no learned critic/value model; sample a group of ``G``
rollouts per task, normalize verifier rewards within the group to obtain
advantages, and apply a PPO-style clipped surrogate plus a k3 KL penalty
against the adapter-disabled reference policy.

```bash
python training/train_grpo.py   --model training/cache/Qwen2.5-Omni-3B   --init-adapter training/outputs/qwen25-omni-3b-compact-v3   --compact --tasks training/data/rl_tasks_v3.jsonl   --group-size 4 --tasks-per-iter 4 --iterations 8   --temperature 0.8 --top-p 0.95 --max-new-tokens 16   --clip-eps 0.2 --kl-coef 0.04 --lr 1e-5   --image-max-pixels 65536   --output training/outputs/qwen25-omni-3b-compact-v3-grpo   --results training/results/3b_compact_v3_grpo_summary.json
```

Implementation notes (`training/train_grpo.py`):

- group advantage: `(r - mean(r_group)) / (std(r_group) + eps)`; a task group
  with identical rewards gives zero signal and is skipped;
- multi-step episodes use `VerifiableDesktopEnv`; every generated action turn is
  scored with its own prompt/screenshot/history;
- old/reference log-probs are computed in eval/no-grad mode (reference uses
  `model.disable_adapter()`; no second 3B model in VRAM);
- policy gradients are backpropagated one turn at a time (no retained
  multi-turn graph) to avoid the multimodal gradient-checkpointing instability
  seen in the DPO experiment;
- `--init-adapter` merges the SFT LoRA into base before attaching the GRPO
  LoRA; `--load-in-4bit` is supported for 7B (without `--init-adapter`).
- GPU smoke-tested on RTX 5060 Ti 16 GB: bf16 3B, 10.2 GB peak VRAM,
  `grpo iter 1/1 … turns=2 loss=0.0000 ratio=1.000 kl=0.0000` with a valid
  adapter save.
- **adaptive sampler** (`--sampler adaptive`, `training/grpo_sampler.py`):
  prioritizes tasks in the learning zone using sliding-window success rate and
  reward variance, downweights all-success/stuck tasks, balances categories;
  `--sampler round_robin|random` remain available.
- **dense staged rewards + subtasks** (`training/rl_env.py`): stage progress
  for opening the right app, focusing compose, draft prefix, file selection,
  annotation shape/location, plus a spatial closeness bonus (`0.12 *
  exp(-dist/220)`) so all-failure groups still have advantage variance;
  `generate_curriculum_tasks()` / `rl_env.py --export ... --curriculum` build
  a 40-task subtask+full-task pool (`messages_compose`,
  `message_draft_exact`, `file_selected` verifiers).
- **live monitor + automatic control** (`training/train_monitor.py`,
  `--monitor` default on): daemon thread writes `monitor_status.json`,
  `monitor_alerts.jsonl`, `monitor_control.json` every `--monitor-interval`
  seconds; detects low reward variance, skipped updates, parse drops, KL
  blow-ups, non-finite gradients, VRAM pressure, curriculum starvation and
  stale heartbeat. The trainer applies control recommendations next iteration
  (higher sampling temperature + variance-focused sampler on low signal; lower
  temperature on KL/parse issues). External watcher:
  `python training/train_monitor.py --watch out/grpo_log.jsonl --status ...`.
- **rollout speed**: checkpointing is disabled during generation so KV cache
  is used, and on-policy log-probs are computed directly in `grpo_update`
  (one optimizer step per batch); this cuts per-iteration rollout time.
- Example fixed RL run:

```bash
python training/rl_env.py --export training/data/rl_curriculum.jsonl --curriculum --seed 7
python training/train_grpo.py   --model training/outputs/qwen25-omni-3b-compact-v2-thinker-fp16   --compact --tasks training/data/rl_curriculum.jsonl   --group-size 4 --tasks-per-iter 2 --iterations 24 --max-episode-steps 4   --temperature 0.9 --top-p 0.95 --max-new-tokens 16   --clip-eps 0.2 --kl-coef 0.04 --lr 5e-5 --sampler adaptive --monitor   --image-max-pixels 65536 --save-every 8   --output training/outputs/qwen25-omni-3b-grpo-curriculum   --results training/results/grpo_curriculum_summary.json
```

Monitoring artifacts (`monitor_status.json`, `monitor_alerts.jsonl`,
`monitor_control.json`, `sampler_summary.json`) are written into the output
directory alongside `grpo_log.jsonl`; see `docs/V3_EXPERIMENTS.md` §7 for the
first two monitored iterations and evaluation results.

### 3.5 Post-train loop and gates

1. Collect G=4–8 rollouts per RL task with temperature 0.7–0.9; use
   `collect_rollouts.py` for offline rejection-sampling SFT / statistics.
2. Train RFT (`train_lora.py --stage rft --reward-weighting`) and/or online
   GRPO (`train_grpo.py`) on verifier rewards.
3. Merge the adapter, re-run RL rollouts and the real/VideoCUA/virtual eval
   suites.
4. Stop when held-out real closed-loop success improves without violating
   latency/format/safety gates; continuously mine failures back into the
   distilled/real_desktop data mix.

---

## 4. What is implemented now vs. remaining work

Implemented in this repo (and covered by tests):

- 4K/high-DPI canonical model-frame + coordinate rescaling across direct
  AgentEngine, gateway step/realtime adapters and local vLLM/LocalOmni paths;
- weighted quality-filtered v3 mixer + midtrain/pilot/scale/7B recipes;
- teacher distillation self-consistency voting (`--votes`, `--vote-threshold`);
- verifiable RL environment + scripted smoke + task export;
- rollout collector with verifier rewards and SFT export;
- reward-weighted RFT and DeepSeek-style online GRPO post-training scripts;
- staged recipes, parity/gates and commands in this document.

Still requires data downloads / GPU time (not faked here):

- import the full VideoCUA / GroundCUA / AgentNet / ProCUA-SFT corpora and
  collect the real desktop 4K/1080p/DPI dataset;
- run teacher distillation on real screenshots and verify labels with
  GroundNext/OCR;
- execute the 30K pilot → 100K scale / 7B runs and the RFT/GRPO loop;
- build a dedicated real-desktop evaluation harness with human/verifier
  scoring for final acceptance.
