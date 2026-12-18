# Omni / VLA-style model & data strategy

> Historical Omni training notes. Use these weights and processors only with their matching base models. See [deployment routes](ROUTES.md) for current options.

Skydive's speed and interruptibility come from a **real-time omni model** on the
server side: a continuous screen-video stream + microphone/system-audio stream
go in, and action commands stream back and are executed immediately. An
open-source rival therefore needs more than a prompt around a VLM — it needs
the right **data**, **action representation**, **temporal context**, and a
**streaming runtime**.

This document records the model/data architecture we are building in
OpenSkydive, what is implemented and measured, and the roadmap toward frontier
VLA/omni techniques.

---

## 1. What frontier VLA / omni / GUI-agent work teaches us

| Family | Representative work | Key ideas we borrow |
| --- | --- | --- |
| **VLA (Vision-Language-Action)** | RT-2, OpenVLA, Octo, π0 / π0.5, GR00T | Unified action tokens / discretized coordinate bins; action **chunking** (predict k future actions per observation); temporal observation context; large diverse trajectory datasets; closed-loop evaluation; flow-matching / diffusion action heads for continuous actions. |
| **Omni LLMs** | Qwen2.5-Omni / Qwen3-Omni, Gemini Live, GPT realtime | **Early-fusion** audio + vision encoders into one LM; duplex streaming (listen while acting); incremental token output; interruption events that cancel in-flight generation; low-latency chunked audio/video encoding. |
| **GUI / computer-use agents** | Skydive (GPT‑6.1 Terra harness), Claude computer use, UI-TARS, AguVis, OpenCUA, OSWorld agents | Screenshot + instruction → grounded click/type/key actions; coordinate grounding loss; accessibility tree/tool hybrid; trajectory SFT then RL with environment verifiers; memory/task state; always-on safety monitor. |

Design implications for OpenSkydive:

1. **Action space is part of the architecture.** Free-form pixel coordinates in
   JSON work but are sample-inefficient. Discretized/normalized coordinates,
   explicit action tokens, and **action chunks** materially change accuracy and
   latency.
2. **Temporal context matters.** A single screenshot cannot tell whether a click
   worked; a previous frame (or streaming video) can. Our dataset v2 and engine
   now support two-frame temporal input.
3. **Chunking reduces model calls.** Predicting two consecutive actions when
   deterministic (as Skydive does with batched `computer.commands`) halves the
   round-trips for routine steps while keeping safety checks per action.
4. **Data diversity & verifier-driven training.** Synthetic expert trajectories
   are cheap but narrow; teacher distillation + public datasets + closed-loop
   rejection sampling/RL are needed for robustness.
5. **Streaming runtime is the latency lever.** Token-streamed actions executed
   while generation continues (already implemented), audio+video input hooks
   (implemented at the WebSocket/engine boundary), and a duplex realtime model
   session (roadmap) are what make interruption feel instant.

---

## 2. OpenSkydive model architecture (current experiment)

- **Base model**: `Qwen/Qwen2.5-Omni-3B` (Thinker: Whisper-style audio encoder +
  SigLIP-style vision encoder + Qwen2.5 LM; ~12 GB bf16 checkpoint).
- **Adaptation**: LoRA (`r=16`, `alpha=32`, dropout 0.05) on the thinker LM
  attention/MLP projections (`q,k,v,o,gate,up,down`), audio/vision towers frozen,
  bf16, gradient checkpointing, response-only loss masking (prompt + media tokens
  masked with `-100`).
- **Inputs**: system prompt (action schema) + user turn:
  - current 1280×800 desktop screenshot;
  - optional previous screenshot (`prev_image`, temporal context) — v2 dataset;
  - optional spoken instruction WAV (English/Zira or Chinese/Huihui) — omni
    audio-conditioned records;
  - optional recent-history text.
- **Outputs**:
  - single action JSON: `{"thought":…, "message":…, "action":{…}}`;
  - batched action chunk (VLA-style): `{"thought":…, "message":"", "actions":[{…},{…}]}`
    — supported both by the training data/scripts and by the runtime
    (`actions.parse_plans` + `AgentEngine` execute each action sequentially with
    per-action safety checks);
  - **VLA action-token codec** (`openskydive/action_codec.py`): every action can
    be encoded as special tokens (`<|act_click|>`, `<|act_type|>`, …) with
    coordinates quantized into 0–999 bins (`<|x_076|>`) plus chunk framing
    (`<|chunk_bos|> … <|act_sep|> … <|chunk_eos|>`). Round-trip tested; provides
    the canonical vocabulary for future action-token / action-head training.
- **Runtime companions**:
  - token streaming + incremental JSON-object parsing (actions execute before the
    model finishes generating);
  - two-frame temporal context toggle in Settings (`temporal_context`);
  - PCM16 microphone streaming over WebSocket to an optional realtime session
    hook;
  - deterministic tier-1 safety + optional tier-2 reasoning monitor outside the
    model (so the learned policy never bypasses safety).
- **Scale-up to ~11B**: `Qwen/Qwen2.5-Omni-7B` (5.07B thinker + audio/vision
  towers ≈ 11B total, 22.4 GB bf16 checkpoint) trained with 4-bit NF4 QLoRA
  (`--load-in-4bit`, double quant, bf16 compute, `prepare_model_for_kbit_training`
  + gradient checkpointing) in `training/train_lora.py` / `evaluate_omni.py`.
  A smoke step on the RTX 5060 Ti 16 GB peaked at 12.9 GB VRAM with 40.4M
  trainable params.
- **Low-latency L2 variant**: `--compact` trains the compact command DSL
  (`openskydive/compact.py`; ~3× fewer target tokens than JSON) for a ≤500 ms
  end-to-end target; `--swa-window N --swa-global-every G` configures hybrid
  sliding-window attention layers MiMo-style (layer 0 + every G+1-th layer
  global, rest sliding). See [LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md) for
  the L1/L2/L3 routing and Xiaomi MiMo / DeepSeek MLA-DSA references.

### Streaming Video-to-Action architecture

The reference design splits realtime computer use into two visual models with
different latency budgets, fed by an always-on cheap screen-diff front-end:

```
Desktop Capture 30-60 FPS (server frame loop supports 1-30 FPS)
   -> screen diff / local-change + keyframe detection       [streaming.py: ScreenDiffDetector]
       -> fast visual model 0.5-1B: UI changed? button usable? page ready?
          [FastUICheckHook slot + deterministic UI state machine; heuristic fallback]
       -> streaming vision model 4-11B: understand task, history text memory,
          predict next actions                                  [Qwen2.5-Omni-3B / 7B + agent.py]
   -> action validation & scheduling (parse_plans -> TwoTierSafety -> confirm/execute)
   -> Mouse / Keyboard (VirtualRuntime / RealRuntime)
```

| Stage | Status in OpenSkydive |
| --- | --- |
| Desktop capture + diff / local-change / keyframes | Implemented: `openskydive/streaming.py`, wired into `server.frame_loop`; 64×40 grayscale signature, 16×10 tile grid, connected change regions, keyframe on first/large/periodic, bounded 3-keyframe memory ring; `/api/status` + frame payloads expose `streaming` and `perf.diff_ms`. |
| Fast UI check (0.5-1B) | Interface implemented: `apply_fast_ui_hook` lets a small VLM override `ui_ready` / `ui_state` / `reason`; the deterministic state machine (`initial → changing → settling → ready`, stability counter) is the always-on fallback. A dedicated 0.5–1B checkpoint is not trained yet. |
| Streaming vision-action policy (4-11B) | 3B LoRA (bf16) and 7B QLoRA (4-bit NF4) on `Qwen2.5-Omni`: streaming action JSON + 2-action chunks, two-frame temporal context, optional audio WAV instruction, recent text history + persistent memory in the system prompt. |
| Action validation & scheduling | Incremental JSON parser executes actions while tokens stream; per-action two-tier safety; `ask`/confirm/stop/budget/mouse-takeover interrupts. |
| Mouse / keyboard | VirtualDesktop demo runtime + Windows real runtime (SendInput, mss, overlay, Esc×2). |

---

## 3. Data engine

### 3.1 Virtual expert trajectories (deterministic, Apache-2.0)

`training/generate_virtual_dataset.py` drives the virtual desktop with the
scripted expert planner and records observations + targets:

| Dataset | Records | Contents | Size |
| --- | --- | --- | --- |
| `training/data/virtual` (v1) | 131 train / 49 eval | 48 tasks (EN/ZH), 39 unique 1280×800 JPEG frames, 16 synthesized WAVs (60 audio records) | ~5.5 MB |
| `training/data/virtual_v2` | 227 train / 85 eval | v1 + `prev_image` temporal pairs (157 train) + 2-action chunk records (96 train) | ~5.6 MB |
| `training/data/videocua_sample` | 245 train / 54 eval (incl. chunks; 179 single + 120 chunks) | 4 ServiceNow **VideoCUA** apps (59 tasks, 178 unique frames, ~13 MB; MIT) converted from real 30/60 fps recordings + cursor/keyboard logs | ~13 MB |

For new datasets, run the following commands. The archived virtual datasets
use the original split. The generator now excludes repeated evaluation
instructions while retaining the same evaluation tasks. See the
[split policy](../training/README.md#vla-style-v2-dataset-temporal-frames--action-chunks)
for reproduction options.

```bash
python training/generate_virtual_dataset.py                      # v1
python training/generate_virtual_dataset.py --out training/data/virtual_v2 --prev-frame --chunks
python training/import_videocua.py --raw-dir <extracted_videocua> --out training/data/videocua_sample \
  --max-actions-per-task 20 --chunks                              # or --fetch-apps "OnlyOffice Forms,GrassGIS,PDFedit,KDevelop"
python training/merge_datasets.py training/data/virtual_v2 training/data/videocua_sample --out training/data/mixed_omni_vla
```

The dataset JSONL schema is documented in [training/README.md](../training/README.md);
validate the committed datasets with:

```bash
python training/check_dataset.py training/data/virtual training/data/virtual_v2 training/data/videocua_sample
# all valid: disjoint train/eval task IDs, deduped frames, valid actions/coordinates/labels
```

### 3.2 Teacher distillation & open datasets

- `training/distill_teacher.py` labels additional tasks/frames with any
  OpenSkydive provider (OpenAI-compatible endpoint, Anthropic, Gemini) into the
  same schema, validating outputs with the action parser. If a local/remote
  GPT‑6.3 Astra endpoint is available, pass it via `TEACHER_BASE_URL` /
  `TEACHER_API_KEY` / `--model`; otherwise Gemini 4 / Claude 5.5 (via
  Antigravity) or open vision models can be used for teacher labels.
  (This machine has no script-callable GPT‑6.3 Astra endpoint configured; local
  `agy` exposes Gemini 4 / Claude 5.5, and ZCode exposes DeepSeek models.)
- **VideoCUA** (ServiceNow, Hugging Face `ServiceNow/VideoCUA`, MIT license,
  CUA-Suite / arXiv:2603.24440): ~10K human-demonstrated desktop tasks across 87
  professional apps, 30/60 fps screen recordings + `action_log.json`
  (CLICK / DRAG_TO / SCROLL / TYPING / PRESS / HOTKEY, GroundCUA element IDs,
  ~26 GB in 87 per-app ZIPs). `training/import_videocua.py` downloads selected
  app ZIPs on demand (`--fetch-apps`), samples the frame before each executable
  action with OpenCV, rescales coordinates to resized 1280-wide frames, skips
  hover/`MOVE_TO` noise, pairs mouse-down/drag, maps termination to `done`,
  adds `prev_image` + history + optional 2-action chunks and builds task-level
  train/eval splits. The committed 4-app sample has 59 tasks → 299 records
  (245 train / 54 eval) and validates with `check_dataset.py`.
  `training/merge_datasets.py` merges it with the virtual dataset (472 train /
  139 eval; balanced 256/48 subset for the 7B QLoRA run).
- **CUA-Suite / ecosystem datasets & models** (full catalog, licenses, importer
  commands and watcher policy: [DATASETS_AND_MODELS.md](DATASETS_AND_MODELS.md)):
  - **GroundCUA** (ServiceNow, MIT, arXiv:2511.07332): 3.56M+ human-verified
    element annotations over 56K screenshots and 87 apps — *where to click*.
    `training/import_groundcua.py` converts bbox annotations into click
    grounding records (center point + label + instruction templates, scaled bbox
    kept). Associated model: **GroundNext-7B-V0** (Qwen2.5-VL-7B, Apache-2.0;
    52.9% ScreenSpot-Pro, 67.7% OSWorld-G; GroundNext-3B in the paper).
  - **NightWatch-Data** (Apache-2.0, arXiv:2611.28947): 16,205 desktop decision
    points (+7,316 settledness, 50,040 SynthWeb) — *when to click / wait /
    cancel*. `training/import_nightwatch.py` exports decision records and derives
    `wait`/`continue`/`cancel` + `wait`/`wake`/`interrupt`/`void` via
    `openskydive.streaming.watcher_decision`. Associated model:
    **NightWatch-0.8B** (0.85B Decision 3.0 on Qwen3.5-0.8B, Apache-2.0) — fits
    the fast 0.5–1B watcher slot and returns question-bank probabilities via the
    `FastUICheckHook` `{"watcher": ...}` output.
  - **AgentNet** (xlangai, MIT, OpenCUA arXiv:2508.09123, 22.6K desktop tasks
    across Win/macOS/Ubuntu, avg 18.6 steps): multi-step planning with long CoT.
    `training/import_agent_trajectories.py --format agentnet` maps normalized
    PyAutoGUI commands to OpenSkydive actions. Associated models:
    **OpenCUA-7B/32B/72B**.
  - **ProCUA-SFT** (NVIDIA, CC BY 4.0, arXiv:2606.17321; 93,566 trajectories ≈
    3.1M step samples): large-scale synthetic SFT; UI-TARS-7B fine-tuned on it
    reports 45.0% OSWorld (+18.7 pp). Converted by
    `training/import_agent_trajectories.py --format procua`.
  - Recommended mixture: **VideoCUA (temporal interaction) + GroundCUA (click
    grounding) + NightWatch-Data (wait/continue/cancel decisions)**; AgentNet and
    ProCUA-SFT add multi-step planning and scale. NightWatch data supervises the
    watcher model rather than action SFT; GroundCUA/AgentNet/ProCUA trajectories
    join the omni-VLA action mixture.
- Other open datasets (via `training/import_public_dataset.py` with per-dataset
  field mapping): OSWorld/OSWorld 2.x, GUI-World, AITW, Mind2Web,
  ShowUI/OS-Atlas grounding data, ShareGPT‑4o/LLaVA‑OneVision instruction data.
  Respect each dataset's license and attribution (VideoCUA and GroundCUA are
  MIT; AgentNet MIT; NightWatch Apache-2.0; ProCUA-SFT CC BY 4.0).
- Planned data improvements: randomized layouts/window positions for grounding
  generalization, multi-app tasks, error-recovery/denial trajectories,
  anchor/no-op negatives, scaled audio variants, and teacher-labelled samples.

---

## 4. Experiments & results

Training/evaluation harness: `training/train_lora.py`,
`training/evaluate_omni.py`. Metrics:

- **next-action exact match** on held-out single-action eval records (greedy
  decoding; functional action fields compared, labels ignored for clicks);
- **closed-loop task success** on the 13 held-out tasks: fresh `VirtualDesktop`,
  up to 8 model calls per task, success = goal state reached (note text, sent
  message, deleted file, drawn annotation); `--audio-rollout` uses WAV
  instructions for tasks that have them;
- runtime benchmark (`python -m openskydive bench`): 5/5 tasks, p50 ≈ 170–210 ms
  / p95 ≈ 230–260 ms with the scripted planner (zero step delay; machine-load
  dependent; latest report in `benchmarks/latest.json`).

### Local v2 run (Qwen2.5-Omni-3B LoRA, temporal two-frame + action chunks)

Run on a single local NVIDIA RTX 5060 Ti 16 GB (torch 2.11 cu128, bf16).
`--image-max-pixels 262144` caps the vision encoder so bf16 + LoRA peaks at
~13.4 GB VRAM.

```bash
python training/train_lora.py --data training/data/virtual_v2 --include-chunks \
  --output training/outputs/qwen25-omni-3b-lora-v2 --epochs 2 --grad-accum 8 --lr 1e-4 \
  --image-max-pixels 262144
```

Training summary (`training/results/v2_lora_train_summary.json`): 227 train
records (96 chunk, 157 with `prev_image`), 56 optimizer steps in 993 s (16.5 min),
trainable params 29.9 M / 4.74 B (0.63%), loss 1.224 → 0.068 (mean 0.331), max
VRAM 13.44 GB.

Evaluation reproduces with `--audio-rollout --prev-frame --rollout-steps 6
--max-tasks 8 --image-max-pixels 262144`, evaluating the first 8 of the 13
held-out tasks (results in `training/results/v2_local_eval_base.json` and
`v2_local_eval_lora.json`):

```bash
python training/evaluate_omni.py --data training/data/virtual_v2 --prev-frame \
  --rollout-steps 6 --max-tasks 8 --audio-rollout --image-max-pixels 262144 \
  --out training/results/v2_local_eval_base.json
python training/evaluate_omni.py --data training/data/virtual_v2 --prev-frame \
  --rollout-steps 6 --max-tasks 8 --audio-rollout --image-max-pixels 262144 \
  --adapter training/outputs/qwen25-omni-3b-lora-v2 \
  --out training/results/v2_local_eval_lora.json
```

| Model | Next-action exact | Parsed JSON | Avg latency | Closed-loop success (8 tasks, ≤6 steps) |
| --- | --- | --- | --- | --- |
| Qwen2.5-Omni-3B base | 2/24 (8.3%) | 12/24 (50%) | 4.39 s | 0/8 (0%) |
| + v2 LoRA adapter | **23/24 (95.8%)** | **24/24 (100%)** | 8.52 s | **7/8 (87.5%)** |

The single closed-loop miss (t009, audio instruction) typed “Meet the team at
9:30 in the morning.” instead of the requested “nine thirty” and then stopped
with `done`; every other task finished in 3–5 model calls. Latency is on-device
bf16 generation with no batching or inference server (not a real-time claim).

The v2 adapter, model card, Qwen Research License and result JSONs are published
on Hugging Face as
[`rui232/openskydive-omni-3b-lora-v2`](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2)
(non-commercial research/evaluation only; upload with `training/push_to_hf.py`).

### 7B QLoRA run (Qwen2.5-Omni-7B, ~11B total, 4-bit NF4, mixed VideoCUA + virtual)

```bash
training/.venv-train/Scripts/python.exe training/train_lora.py   --model training/cache/Qwen2.5-Omni-7B --data training/data/mixed_7b --include-chunks   --load-in-4bit --dtype bf16 --image-max-pixels 262144 --epochs 1 --grad-accum 8   --lora-r 16 --lora-alpha 32 --lr 1e-4   --output training/outputs/qwen25-omni-7b-qlora   --results training/results/7b_qlora_train_summary.json
```

Training summary (`training/results/7b_qlora_train_summary.json`): 256 train
records (128 virtual_v2 + 128 VideoCUA sample; 104 chunks; 165 temporal
`prev_image`), 32 optimizer steps, 40.37M trainable params / 5.066B thinker
(0.797%; ≈11B total with audio/vision towers), loss 1.5803 → 0.3111 (mean
0.5156), 1000 s, peak VRAM 13.6 GB (NF4 QLoRA fits the 16 GB RTX 5060 Ti).

Evaluation (`training/results/7b_eval_base.json`, `7b_eval_lora.json`,
`7b_videocua_base.json`, `7b_videocua_lora.json`; explicit `eos_token_id` passed
so generation stops at `<|im_end|>`):

| Eval set | Model | Next-action exact | Parsed | Avg latency | Closed-loop |
| --- | --- | --- | --- | --- | --- |
| virtual_v2 (24 records / 8 tasks) | 7B base (4-bit) | 5/24 (20.8%) | 20/24 (83.3%) | 2.35 s (prep 28 ms, gen 2326 ms, 37.5 tok, 16.1 tok/s) | 0/8 (0%) |
| virtual_v2 | + 7B QLoRA (1 epoch) | 10/24 (41.7%) | 24/24 (100%) | 3.43 s (prep 27 ms, gen 3401 ms, 30.4 tok, 8.9 tok/s) | 1/8 (12.5%) |
| VideoCUA held-out (32 records) | 7B base (4-bit) | 1/32 (3.1%) | 27/32 (84.4%) | 2.69 s (prep 20 ms, gen 2672 ms, 46.0 tok, 17.2 tok/s) | — |
| VideoCUA held-out | + 7B QLoRA (1 epoch) | 2/32 (6.2%) | 32/32 (100%) | 3.19 s (prep 17 ms, gen 3168 ms, 28.3 tok, 8.9 tok/s) | — |

Interpretation: the 7B QLoRA adapter raises virtual_v2 exact match from 20.8% to
41.7% and makes parsing 100% (and improves VideoCUA 3.1% → 6.2%), but **1 epoch /
32 optimizer steps on the 256-record mixture is clearly undertrained** compared
with the 3B v2 adapter (2 epochs / 56 steps, loss 0.068, mean 0.331): errors are
mostly coordinate grounding (e.g. predicted click 48,64 vs target 76,124) and
real-app generalization (VideoCUA). PEFT 4-bit decode is also slower per token
(8.9 vs 16.1 tok/s base). Next run should use more epochs (3–6), larger rank
(r=32/64), and/or a virtual_v2-only stage before mixing VideoCUA. Published as
[`rui232/openskydive-omni-7b-qlora`](https://huggingface.co/rui232/openskydive-omni-7b-qlora).

### Compact L2 run (Qwen2.5-Omni-3B + compact command DSL, latency-focused)

```bash
training/.venv-train/Scripts/python.exe training/train_lora.py   --model training/cache/Qwen2.5-Omni-3B --data training/data/mixed_7b --include-chunks   --compact --epochs 1 --grad-accum 8 --lr 1e-4 --image-max-pixels 262144   --output training/outputs/qwen25-omni-3b-compact   --results training/results/3b_compact_train_summary.json
```

Training summary: 256 records (compact targets, 104 chunks, 165 `prev_image`),
29.93M trainable / 4.744B thinker (0.631%), 32 steps, loss 1.8541 → 0.7030 (mean
0.9996), 465 s, peak VRAM 12.96 GB. Target token count (Qwen tokenizer): virtual_v2
eval JSON mean 35.4 → compact 11.7 (**3.0× fewer**), VideoCUA 26.7 → 8.3 (**3.2×
fewer**); compact+optional-thought 18.6 / 8.3.

| Run | Format | Next-action exact | Parsed | Latency (prep + gen) | Closed-loop |
| --- | --- | --- | --- | --- | --- |
| virtual_v2, v1 (max_new_tokens 40, no EOS/stop) | compact | 17/24 (70.8%) | 24/24 | 3.77 s avg / p50 3.84 / p95 4.00 (prep 28 ms, gen 3744 ms, 40.0 tok, 10.7 tok/s) | 4/8 (50%) |
| VideoCUA, v1 | compact | 2/32 (6.2%) | 32/32 | 3.60 s (prep 22 ms, gen 3576 ms, 40.0 tok, 11.2 tok/s) | — |
| virtual_v2, stop-fix + max_new_tokens 12 (8 rec) | compact | 6/8 (75.0%) | 8/8 | 1.81 s avg / p50 1.78 (prep 40 ms, gen 1772 ms, 11.5 tok) | — |
| virtual_v2, stop-fix + `--image-max-pixels 65536` (8 rec) | compact | 7/8 (87.5%) | 8/8 | **1.57 s avg / p50 1.54** (prep 30 ms, gen 1541 ms, 12.0 tok) | — |
| virtual_v2, stop-fix + 4-bit load (4 rec) | compact | 4/4 (100%) | 4/4 | 2.16 s (prep 22 ms, gen 2138 ms, 12.0 tok) | — |
| virtual_v2, v2 full stop-fix | compact | 17/24 (70.8%) | 24/24 | **1.77 s avg / p50 1.62 / p95 2.52** (prep 70 ms, gen 1697 ms, 11.8 tok, 6.9 tok/s) | 4/8 (50%) |
| VideoCUA, v2 full stop-fix | compact | 2/32 (6.2%) | 32/32 | **1.42 s avg / p50 1.49 / p95 1.68** (prep 16 ms, gen 1406 ms, 8.8 tok, 6.3 tok/s) | — |

**v1 latency root cause**: `generation_config.json` for the base checkpoints does
not carry `eos_token_id`, and the model kept writing a hallucinated `Human: ...`
turn after the compact line until `max_new_tokens=40` (exactly 40 output tokens).
Passing `eos_token_id` explicitly plus compact stop strings
(`
Human:`, `
User:`, `
Assistant:`, `

`) cut output to ~12 tokens and
latency from 3.77 s to 1.77 s (virtual_v2 full eval; VideoCUA v1 3.60 s → v2
1.42 s) on naive `transformers.generate`. Rollout stayed 4/8: t009 audio typed
9:30 vs nine-thirty, t019/t023 clicked the Notes icon instead of Messages, t027
audio message hit max_steps. This is still above the 500 ms target; see [LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md) for the
measured budget, bottleneck decomposition (prefill/vision vs decode) and serving
roadmap (vLLM/llama.cpp, lower image tokens, hybrid SWA/MTP). The adapter is
published as
[`rui232/openskydive-omni-3b-compact-lora`](https://huggingface.co/rui232/openskydive-omni-3b-compact-lora).

### Achieving ≤ 500 ms with merged fp16 + vLLM

The naive `transformers.generate` path above was serving-bound: PEFT added
~40 ms/token, `generate(stop_strings=...)` added ~200 ms per step, and dynamic
attention overhead dominated. Full details and commands are in
[LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md) §5. Summary of the solved path:

- Merge the LoRA adapter into the base (`merge_and_unload`, exported to a
  thinker-only fp16 checkpoint via `training/export_merged_l2.py`, 8.8 GB),
  run `torch.inference_mode()`, rely on explicit `eos_token_id` (no
  `stop_strings`). Local merged-fp16 65536-px latency in isolation: TTFT
  80–95 ms, decode ~34–40 ms/token.
- Align the local L2 OpenAI-compatible request with training: images **before**
  text (max 2 images), exact compact system/user prompts, task + screen size +
  history, `temperature=0.0`, stop sequences
  (`openskydive/providers/base.py`, `openai_compat.py`).
- Serve with **vLLM 0.35** (WSL2 Debian + torch 2.14+cu130, online softmax via
  FlashAttention v2 + torch.compile; `training/serve_l2_vllm.sh`, model
  8.84 GiB, KV cache 3.65 GiB, `max_pixels=65536`, `limit-mm-per-prompt
  image=2`). Windows reaches `http://127.0.0.1:8000/v1`.
- Measured end-to-end (`training/eval_l2_server.py`,
  `training/eval_engine_l2.py`; JSONs in `training/results/`):

  | Bench | Accuracy | Latency |
  | --- | --- | --- |
  | virtual_v2 next-action (24 rec, HTTP stream + parse), compact v1 | 17/24 (70.8%), parsed 24/24 | avg 227.7 ms · p50 223.8 ms · p95 266.2 ms (TTFT p50 128.8 ms) |
  | VideoCUA next-action (32 rec), compact v1 | 2/32 (6.2%), parsed 32/32 | avg 209.9 ms · p50 221.1 ms · p95 250.7 ms |
  | **virtual_v2 next-action, compact v2** (full 472-record `mixed_omni_vla`) | **18/24 (75.0%)**, parsed 24/24 | **avg 242.8 ms · p50 220.6 ms · p95 339.3 ms** (TTFT p50 120.2 ms) |
  | **VideoCUA next-action, compact v2** | 2/32 (6.2%), parsed 32/32 | **avg 206.8 ms · p50 221.6 ms · p95 237.1 ms** |
  | OpenSkydive AgentEngine full loop, compact v1 | 3/4 tasks success (Send-message misclick) | per-call 230–261 ms on successful steps (first cold 480 ms); 3-step wall 0.83–1.18 s |
  | **OpenSkydive AgentEngine full loop, compact v2** | **3/4 tasks success** (Send-message accuracy fail) | **per-call 218–304 ms** (avg 221–279 ms); 3-step wall 0.78–0.97 s |
  | JSON v2 (`l2_format="json"`) at 65k px | 17/24 (70.8%), parsed 24/24 | avg 592.2 ms · p50 574.3 ms (not the ≤500 ms path; trained at 262k px) |

  This meets the **≤ 500 ms end-to-end** target on vLLM with compact v2
  ([`rui232/openskydive-omni-3b-compact-v2-lora`](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora);
  training: 472 records, 59 steps, 29.93M trainable, loss 1.4905→0.4657, 882.9 s,
  peak VRAM 12.96 GB). Accuracy (18/24 virtual, 4/8 rollout, 2/32 VideoCUA) is
  still below the 2-epoch JSON v2 LoRA (23/24, 7/8); note the JSON adapter served
  through vLLM at 65k px scored 17/24 at avg 592 ms because JSON output (~35
  tokens) exceeds the 500 ms budget and 65k px is below its 262k training
  resolution. Compact v2 is therefore the latency path; more epochs/full VideoCUA
  + GroundCUA data are the next accuracy step.

### Hybrid SWA configuration smoke test

`--swa-window 128 --swa-global-every 6` on the 36-layer 3B sets 30
`sliding_attention` layers and 6 `full_attention` layers (layer 0 + every 7th),
`sliding_window=128`, `use_sliding_window=True` (recorded in
`training/results/3b_swa_smoke.json`: `{"window":128,"layers":36,
"sliding_layers":30,"global_layers":6}`). The non-SWA-trained compact adapter
loads/runs under this config (2 records, 0/2 exact as expected from the attention
distribution shift). Analytical `training/swa_bench.py` shows attention-pair
reduction vs full attention of 1.88× at 512 tokens, 3.74× at 2K, 5.19× at 8K and
5.77× at 32K for this 36-layer 30-SWA/6-global pattern (window 128). Real speedups
require SWA-aware kernels and training; the local Qwen2.5-Omni default has
`layer_types` all full_attention with `sliding_window=32768`.

### Kaggle T4 experiment (fp16, r=32, 3 epochs) — completed

The same v2 omni-VLA recipe ran on Kaggle on a single Tesla T4 (16 GB; T4×2 is
two separate cards, not 32 GB):

- Kernel: private Kaggle T4 notebook (`openskydive-omni-v2-fp16-lora`) and
  dataset bundle (`openskydive-omni-bundle`).
- Config: `--dtype fp16 --lora-r 32 --lora-alpha 64 --epochs 3 --include-chunks
  --image-max-pixels 262144`, GradScaler enabled. Kaggle torch 2.11.0+cu130,
  transformers 5.20.2, peft 0.21.2; preinstalled `torchao` 0.10 was uninstalled
  because current PEFT requires ≥ 0.16 when torchao is present.
- Training: 227 records, 3 epochs, 85 optimizer steps, 59.87M trainable params
  (1.251%), loss 1.2347 → 0.0083 (mean 0.1591), 2855.5 s (47.6 min), max VRAM
  13.83 GB (`training/results/v2_kaggle_train_summary.json`).
- Evaluation (`training/results/v2_kaggle_eval_base.json` /
  `v2_kaggle_eval_lora.json`, same 24-record / 8-task subset):

  | Model (T4 fp16) | Next-action exact | Parsed JSON | Avg latency | Closed-loop (8 tasks, ≤6 steps) |
  | --- | --- | --- | --- | --- |
  | Qwen2.5-Omni-3B base | 1/24 (4.2%) | 12/24 (50%) | 5.63 s | 0/8 (0%) |
  | + v2 LoRA (r=32, 3 epochs) | **23/24 (95.8%)** | **24/24 (100%)** | 10.30 s | **7/8 (87.5%)** |

  This independently replicates the local RTX 5060 Ti result (23/24, 7/8) on
  T4/fp16. The 246 MB `v2_kaggle_lora_adapter.zip` output was downloaded and
  kept outside the repo; the JSON results are committed. GPU weekly quota before
  launch was 26.91 h remaining (T4 runtime ~57 min including eval).

### Colab note

An earlier Colab L4 session (`omni-lora-1215`) was started for the v1 baseline
(131 records, single frame) and passed environment/processor sanity checks
(L4 23 GB, torch 2.14.1+cu130, verified prompt/full token-prefix alignment),
but the ephemeral session was reclaimed before results could be retrieved
(~1.41 compute units consumed; no active session remained). Local v2 above
supersedes it; `training/colab_sanity.py` / `training/colab_run_all.py` remain
for reruns.

### Baseline v1 run (single frame + audio, 131 train records)

<!-- RESULTS:BASELINE -->
Not completed: the Colab L4 session ended before outputs were retrieved and the
local v2 run supersedes it, exercising the same base model and LoRA recipe with
the richer v2 supervision. Colab L4 bundle scripts remain in
`training/colab_*.py`.
<!-- /RESULTS:BASELINE -->

---

## 5. Toward VLA / frontier-level capability: roadmap

| Layer | Current (v0.1) | Next |
| --- | --- | --- |
| **Action representation** | JSON action tokens, pixel coordinates, optional 2-action chunks; `action_codec.py` implements special action tokens + 0–999 coordinate bins + chunk framing | Wire action tokens into the training targets and a dedicated action head / weighted action-token loss; optional flow-matching/diffusion head for continuous cursor trajectories |
| **Observation** | Model-free tile-diff/keyframe/UI-ready monitor (`streaming.py`) wired into the 1–30 fps server frame loop with a 0.5–1B fast-check hook; single frame or two-frame temporal context; audio WAV instructions | Train the 0.5–1B fast UI-check model on streamed frames; feed keyframe sequences + audio chunks through a duplex realtime adapter (Gemini Live / OpenAI Realtime / local omni server), visual-token compression, region-of-interest crops for high-res screens |
| **Policy learning** | Supervised LoRA SFT on deterministic expert + teacher distillation hooks | Rejection-sampling/RL from the virtual desktop verifier, DAgger-style recovery data, preference data for ask/refuse, co-training with open GUI/robot datasets |
| **Runtime** | Streaming token parse + immediate execution, per-action safety, Stop/Esc×2/takeover, budget stop | Speculative action chunks with per-action safety gates, server-side realtime session, WebRTC H.264/Opus transport, native Windows UIA/AX grounding |
| **Safety** | Deterministic tier‑1 + optional tier‑2 reasoning monitor, sensitive-app regex | Parallel safety probe on streaming tokens/actions, ML safety classifier trained on labelled trajectories, biometric approval |

### Hardware & compute notes

- Local GPU: NVIDIA RTX 5060 Ti 16 GB — the v2 LoRA train and base/LoRA
  evaluations above ran here (torch 2.11 cu128, bf16, `--image-max-pixels
  262144`, peak 13.44 GB VRAM).
- Cloud: Google Colab L4 24 GB (~2.73 CU/hr) and Kaggle T4×2 (16 GB each) are
  optional alternatives when a 16 GB card is unavailable; `training/colab_*.py`
  bundle the scripts for those hosts. Kaggle T4 uses `--dtype fp16`; local
  RTX 5060 Ti runs bf16.
- A 3B student is a feasibility/measurement vehicle, not a claim of parity with
  GPT‑6.1 Terra. Parity requires a larger base model (or frontier API),
  orders-of-magnitude more diverse trajectories, and closed-loop RL.
