# Three-tier latency architecture (L1 / L2 / L3) and the 500 ms target

> Historical tiering design. The former L1/L2/L3 tiers do not map directly to the current fast and slow model roles. See the [architecture](ARCHITECTURE.md).

OpenSkydive routes every step through three latency tiers so that most actions
are cheap and local, while hard or long-horizon tasks can still reach a frontier
model:

| Tier | Role | Where it runs | Latency budget | Model / mechanism |
| --- | --- | --- | --- | --- |
| **L1** | Fast reflex + streaming gate | Always on in the frame loop / engine | **< 50 ms** | Tile-diff + keyframes + UI-ready state (`streaming.py`), optional 0.5–1B watcher (NightWatch-0.8B-style) returning `wait` / `continue` / `cancel`; no autoregressive action decoding |
| **L2** | Light-thinking local action policy | Local GPU / local gateway (OpenAI-compatible) | **≤ 500 ms** end-to-end target | Omni-VLA (Qwen2.5-Omni-3B LoRA or 7B QLoRA) emitting the compact command DSL (`compact.py`), optional hybrid SWA / sparse attention, short action chunks |
| **L3** | External large-model computer use | OpenAI-compatible / Anthropic / Gemini endpoint | seconds (escalation only) | Frontier model with full reasoning; used for complex, long-horizon, low-confidence or safety-sensitive tasks |

The L1 monitor was measured at **~4 ms/frame** diff cost on a 1280×800 virtual
frame (`perf.diff_ms`), so L1 never blocks the stream. L2 is the tier that must
fit the 500 ms budget; L3 is an explicit escalation path, not the hot path.

---

## 1. Routing policy (`openskydive/tiers.py`)

`Settings` fields (also editable through `PUT /api/settings`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `tier_mode` | `"auto"` | `auto` (L2 for simple steps, L3 for complex/long), `L1` (local L2 with no external escalation), `L2` (local L2, L3 only on failures), `L3` (external large model only) |
| `tier_latency_budget_ms` | `500` | Deadline for the first nonblank L2 output. Only `auto` and `L2` allow fallback to L3. |
| `l2_base_url` | `""` | OpenAI-compatible local endpoint (e.g. `http://127.0.0.1:8000/v1`); empty = L2 unavailable |
| `l2_model` | `"local-omni"` | L2 model name served by that endpoint |
| `l2_api_key` / `l2_api_key_env` | `""` / `OPENSKYDIVE_L2_API_KEY` | Optional local key (localhost usually needs none); masked in public API |
| `l2_format` | `"compact"` | `compact` command DSL (fastest, ~12 tokens) or `json` training-aligned JSON omni-VLA (higher accuracy, ~35 tokens; needs `training_prompt` prompts + `temperature=0.0`) |

`TierPolicy` computes a deterministic complexity score from the task text
(length, multi-step and tool keywords in English/Chinese). In `auto` mode:

1. L1 always consumes the streaming monitor verdict first (wait while the UI is
   changing, cancel/interrupt on stale dialogs/errors, cancel/void when a pending
   target vanished, wake/continue when settled).
2. If the task is complex (`complexity >= 2`), the step exceeds `l2_max_steps`
   (12), or L2 failed twice → **L3**.
3. Otherwise the short simple step goes to **L2** if configured, else **L3**.

`TieredProvider` wraps the L2 and L3 providers behind the normal `Provider`
interface:

- Empty deltas and whitespace share the original L2 deadline. In `auto` and
  `L2` modes a timeout, empty stream or error before the first content falls
  back to L3 and records `fallback: true` with the reason in `last_decision`.
- `L1` keeps action requests on the configured L2 endpoint. An unavailable
  endpoint or failed local turn raises an error without forwarding the
  screenshot to L3. The offline demo can use its scripted local model.
- Once L2 starts streaming, its remaining chunks are allowed to finish (the
  engine's streaming parser can execute the action while tokens continue).
- The separate text safety monitor (`complete_text`) still uses L3 when
  enabled. L1 controls action routing only. An explicitly configured gateway
  also receives frames and applies its own server-side routing policy.
- The engine emits `tier` events with the planned route and `tier_result` when a
  fallback/actual tier differs; `/api/status` exposes `tiers` availability and
  `status.tier` shows the last decision.

The provider name stays compatible with single-provider setups (`mock` remains
`mock`, existing OpenAI/Anthropic/Gemini settings remain the L3 provider).
The local L2 request is sent with the compact system/user prompt
(`OpenAICompatProvider(compact=True)`) and wrapped by `CompactAdapterProvider`,
which converts each streamed compact line into a JSON action object for the
engine's streaming parser/executor; unparseable compact output raises before any
action and follows the selected fallback policy. Settings → Latency tier mode / L2 budget /
L2 URL / L2 model expose the same controls in the console UI.

Real desktop clicks wait for a newline or the end of the command stream so
the local safety review sees the entire button label. A token boundary can
occur in the middle of a word. The virtual desktop can still dispatch a click
early because the simulator identifies the control at the target coordinates.
Keep this difference in mind when comparing simulated and real click latency.

The engine, local vLLM gateway and `training/eval_l2_server.py` reuse HTTP
connections across turns on the same OpenAI-compatible provider. A server
that rejects `stream_options` with a 400 or 422 gets one retry with the same
encoded images, audio and prompt. After a successful retry, later turns omit
the unsupported option for that endpoint and model until the session closes.
After a streamed `done`, the engine allows up to 250 ms for final token
usage before checking the budget. Ordinary input actions have no such wait.
Late or missing usage can leave totals incomplete. Standalone callers
can opt in with `reuse_connections=True` and must await `provider.aclose()`
at teardown. Requests for the text safety monitor use separate connections.

---

## 2. Making L2 fit in ≤ 500 ms

### 2.1 Compact command DSL (`openskydive/compact.py`)

JSON + thought + label is 30–50 output tokens per click. Decode latency on a
local GPU is proportional to output tokens, so L2 uses a compact newline DSL:

```
think: open notes                # optional, ignored for execution
click 76 124 Notes app icon      # 5-7 tokens
type hello world
key ctrl+s
done Saved the note.
```

- `encode_plan_compact()` / `parse_compact_commands()` round-trip every action
  type, tolerate markdown fences, uppercase commands, `think:` lines, JSON
  mixed into the stream and semicolon-separated simple commands.
- Chunks become multiple command lines executed in order.
- `training/train_lora.py --compact` and `training/evaluate_omni.py --compact`
  train/evaluate the compact target (`--compact-thought` optionally prepends one
  short `think:` line for light reasoning).
- Less output also means fewer tokens to stream before the first action is
  executable, which compounds with OpenSkydive's streaming executor.

### 2.2 Output budget and serving

For a click the compact target is ~4–8 tokens. Combined with a screen-size prompt
that states the resolution once, the 500 ms budget breaks down roughly as:

| Stage | Budget | Notes |
| --- | --- | --- |
| Capture | 15–45 ms | virtual Pillow ~12 ms; real `mss` ~45 ms at 1080p |
| Image preprocess + prompt | 20–80 ms | cap `--image-max-pixels 262144` or lower; reuse image processor |
| Vision + text prefill | 100–250 ms | smaller image token budget is the main lever; KV/prefix caching for static histories |
| Decode 4–10 compact tokens | 80–150 ms | ~60–100 tok/s needed; greedy, `max_new_tokens <= 16` |
| Parse + tier-1 safety | < 5 ms | deterministic regex/classification |
| Action execution | 10–50 ms | OS input + wait for next observation |
| **Total** | **~230–580 ms** | target p50 ≤ 500 ms |

`evaluate_omni.py` reports `avg_latency_ms` / `p50_latency_ms` /
`p95_latency_ms` (preprocess + generate), `avg_prep_ms`, `avg_gen_ms`,
`avg_out_tokens` and `decode_tokens_per_s` so every change is measured rather
than assumed. Serving the same weights through a paged-attention runtime
(vLLM / TensorRT-LLM / llama.cpp) instead of naive `transformers.generate` is
part of the deployment target; the eval numbers are honest device-side numbers
for the current harness.

### 2.3 Hybrid SWA / sparse attention for L2 (Xiaomi MiMo & DeepSeek references)

A larger L2 model only helps latency if per-token attention and KV-cache costs
stay small. The relevant public architectures:

- **Xiaomi MiMo-V2-Flash** (arXiv:2601.02780) uses a **hybrid sliding-window
  attention** stack: most layers are SWA with a 128-token window (GQA 64 query /
  8 KV heads), interleaved with a few global-attention layers (GQA 64/4) — the
  paper describes 5:1 SWA:global, blocks of 8 SWA + 1 global, with the first
  block global and a learnable attention-sink bias; reported ~6× KV-cache and
  attention-compute reduction on long contexts. **MiMo-V2.5-Pro** (70 layers:
  10 full + 60 SWA, window 128) reports ~1/7 attention compute and KV cache, and
  MTP draft layers give up to ~2.6× decode speedup (technical reports
  arXiv:2607.13095).
- **DeepSeek**: **MLA** (Multi-head Latent Attention) compresses KV cache.
  **DeepSeek-V3.2 DSA** (arXiv:2512.02556) = **MLA (MQA mode) + Lightning
  Indexer + top-k token selection** (default `index_topk=2048`); it is a learned
  sparse attention, **not** a fixed sliding window. The earlier **NSA** paper
  (Native Sparse Attention) has compressed + selected + sliding-window branches.

Design adopted for OpenSkydive L2:

1. **Hybrid SWA backbone**: keep most layers sliding-window (local action/screen
   tokens) and a small number of global layers (task instructions, long history,
   memory) — MiMo-style periodicity, e.g. layer 0 + every 7th layer global
   (6:1 SWA:global) or 8 SWA : 1 global. This lets L2 be larger while keeping
   attention compute near-linear in streaming context length.
2. **KV compression** (MLA/GQA-style): share KV across query heads; cache screen
   frame tokens/KV for unchanged regions identified by the L1 diff monitor so
   consecutive frames reuse prefix KV instead of re-prefilling the whole screen.
3. **Learned sparsity for long histories** (DeepSeek DSA/NSA-style): keep a
   lightweight indexer to select the top-k relevant past screen/text tokens
   instead of attending to every past frame; global layers keep full task
   grounding.
4. **Multi-token prediction / draft action tokens**: a small MTP head proposes
   the next 3–8 compact command tokens; the main model verifies in one pass
   (speculative decoding), cutting action decode to essentially one verification
   forward.

Current implementation status in this repo:

- `training/omni_common.py::apply_hybrid_swa_config()` sets the Qwen2.5-Omni
  thinker text config's `layer_types` to `["full_attention" at layer 0 and every
  (swa_global_every+1)-th layer, "sliding_attention" otherwise]`,
  `sliding_window = --swa-window`, `use_sliding_window = True`.
- `training/train_lora.py` / `training/evaluate_omni.py` accept `--swa-window N`
  and `--swa-global-every G` (e.g. `--swa-window 128 --swa-global-every 6` for
  30 SWA / 6 global layers on Qwen2.5-Omni-3B's 36 layers; 24 SWA / 4 global on
  the 7B's 28 layers).
- **Honest scope**: the local Qwen2.5-Omni configs default to all
  `full_attention` with `sliding_window=32768`. For the short prompts used in
  current single-step evals (a few hundred tokens) a 128–512 window does not
  change compute unless the attention kernel actually exploits sparsity
  (FlashAttention on Linux/L4 or a custom kernel). The real gains come when the
  model is trained/streamed with long multi-frame history, or on backbones
  designed for hybrid SWA (MiMo-style) with SWA-aware kernels. MLA/DSA/NSA
  sparsity and MTP draft decoding are architecture targets for the next L2
  model, not claimed as implemented here.
- Available local checkpoints (`Qwen2.5-Omni-3B/7B`) are used as the training
  vehicle; a compact-target LoRA is the immediate latency experiment on this
  hardware before moving to a hybrid-SWA backbone.

---

## 3. Training and evaluation protocol for L2

```bash
# Compact target LoRA (fits 16 GB; JSON format remains default)
training/.venv-train/Scripts/python.exe training/train_lora.py \
  --model training/cache/Qwen2.5-Omni-3B \
  --data training/data/mixed_7b --include-chunks --compact \
  --epochs 1 --grad-accum 8 --lr 1e-4 --image-max-pixels 262144 \
  --output training/outputs/qwen25-omni-3b-compact --results training/results/3b_compact_train_summary.json

# Optional hybrid-SWA ablation on the same recipe
#   ... --swa-window 128 --swa-global-every 6

# Evaluate accuracy + latency (virtual desktop rollout and VideoCUA next-action)
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model training/cache/Qwen2.5-Omni-3B --compact --max-new-tokens 24 \
  --data training/data/virtual_v2 --prev-frame --audio-rollout \
  --max-records 24 --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144 \
  --out training/results/3b_compact_eval.json
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model training/cache/Qwen2.5-Omni-3B --compact --max-new-tokens 24 \
  --data training/data/videocua_sample --no-rollout --image-max-pixels 262144 \
  --out training/results/3b_compact_videocua.json
```

Target acceptance for the L2 path (to be checked against measured JSONs):

- next-action exact match on the 24-record virtual_v2 subset ≥ JSON LoRA baseline
  (or a documented trade-off);
- closed-loop virtual task success ≥ 7/8;
- p50 end-to-end action latency **≤ 500 ms** with compact output; if native
  `transformers` still exceeds it, the bottleneck (prefill vs decode) is
  reported with `avg_prep_ms` / `avg_gen_ms` / `decode_tokens_per_s` and the next
  levers are image-token reduction, paged-attention serving, and MTP/SWA kernels.

### Long-context SWA savings (theoretical, for design reference)

`training/swa_bench.py` computes the attention-pair ratio of full attention vs a
hybrid pattern for a given sequence length, window and periodic global layers —
useful when sizing the streaming history budget (e.g. 8K–64K tokens of past
screen/history). It does not need a GPU and does not claim kernel speedups.

---

## 4. Measured results (RTX 5060 Ti 16 GB) and 500 ms assessment

All numbers below are real measurements committed in `training/results/`
(`training/latency_report.py` summarizes accuracy + latency from the eval JSONs
and runs the L1 microbenchmark). L1 costs are microseconds-to-milliseconds; L2
latency is `prep + gen` from `evaluate_omni.py` with unbatched
`transformers.generate` (no vLLM / llama.cpp / TensorRT).

### L1 microbenchmark (1280×800 synthetic frame)

| Operation | Measured |
| --- | --- |
| `ScreenDiffDetector.analyze` (tile diff/regions/UI state) | p50 **1.78 ms**, p95 **1.91 ms** |
| `watcher_decision()` (NightWatch question probabilities → wait/continue/cancel) | **0.005 ms** |
| `parse_compact_commands()` (3-line compact response) | **0.015 ms** |
| `TierPolicy.choose_action_tier()` | **0.001 ms** |

L1 is comfortably inside its 50 ms budget; the 500 ms question is entirely L2.

### L2 compact DSL measurements

| Run | Next-action exact | Rollout | Avg / p50 / p95 latency | Prep | Gen | Output tokens | Tok/s (out/gen) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3B compact v1 (no EOS/stop) virtual_v2 | 17/24 (70.8%) | 4/8 | 3.77 / 3.84 / 4.00 s | 28 ms | 3744 ms | 40.0 | 10.7 |
| 3B compact v1 VideoCUA | 2/32 (6.2%) | — | 3.60 / 3.79 / 3.98 s | 22 ms | 3576 ms | 40.0 | 11.2 |
| stop-fix + max_new_tokens 12 (8 rec) | 6/8 | — | 1.81 / 1.78 / 2.57 s | 40 ms | 1772 ms | 11.5 | 6.5 |
| stop-fix + image-max-pixels 65536 (8 rec) | 7/8 | — | **1.57 / 1.54** / 2.51 s | 30 ms | 1541 ms | 12.0 | 7.8 |
| stop-fix + 4-bit load (4 rec) | 4/4 | — | 2.16 / 2.26 / 2.75 s | 22 ms | 2138 ms | 12.0 | 5.6 |
| **3B compact v2 full stop-fix** virtual_v2 | 17/24 (70.8%) | 4/8 | **1.77 / 1.62 / 2.52 s** | 70 ms | 1697 ms | 11.8 | 6.9 |
| **3B compact v2 full stop-fix** VideoCUA | 2/32 (6.2%) | — | **1.42 / 1.49 / 1.68 s** | 16 ms | 1406 ms | 8.8 | 6.3 |

JSON baselines for comparison (same 24-record virtual_v2 subset):
3B base 4.39 s (8.3% exact) → 3B v2 JSON LoRA 8.52 s (95.8% exact, 7/8 rollout);
7B base 2.35 s (20.8%, 0/8) → 7B QLoRA 3.43 s (41.7%, 1/8); T4 Kaggle v2 LoRA
10.30 s (95.8%, 7/8). Explicit `eos_token_id` also cut 7B base from 6.21 s
(before the fix) to 2.35 s.

**Root cause of the v1 compact latency**: `generation_config.json` has no
`eos_token_id`, so the model emitted the compact command and then continued with
a hallucinated `Human: ...` turn until `max_new_tokens=40` — exactly 40 output
tokens every step. Passing `eos_token_id` explicitly and adding compact stop
strings cut output to **~12 tokens** and latency from 3.77 s to **1.77 s
(virtual_v2 full eval, p50 1.62 s)**. Lowering `image-max-pixels` 262144 → 65536
saves another ~0.2 s; 4-bit loading is slower for 3B (2.16 s vs 1.57 s bf16).

### Progress toward ≤500 ms

- **What works**: L1 gate is <2 ms; compact output is now near the token floor
  (~12 tokens including 4–7-token click commands); accuracy is preserved
  (17/24, rollout 4/8; 7/8 at low-res on the 8-record ablation); stop sequences
  are also sent by the OpenAI-compatible L2 payload (`"stop"` field).
- **What is still missing**: on naive unbatched `transformers.generate`, **gen
  time (prefill of screenshot/vision tokens + 12-token decode) dominates (~1.5–2.6 s)**;
  prep is only ~30–70 ms. Decode/forward throughput is ~7–11 output tok/s
  including prefill on this stack — roughly **3–4× short of 500 ms**.
- **Levers to reach ≤500 ms** (in order of expected impact):
  1. **Serving runtime**: paged-attention/continuous-batching server (vLLM,
     TensorRT-LLM, or llama.cpp for the 3B/Qwen2.5-Omni vision model) and
     prefix/KV reuse for unchanged screens (L1 diff gives changed regions);
     target >50–100 tok/s with 1–2 image frames and <150 ms vision prefill.
  2. **Image token budget**: 65536 pixels already helps; crop to changed regions
     from L1 (local-change boxes) or 2×2 pooling of visual tokens for mostly
     static desktops.
  3. **Hybrid SWA backbone / MTP draft**: MiMo-style 6:1 SWA:global cuts long
     history attention pairs 5.8× at 32K (analytical, `training/swa_bench.py`);
     MTP/speculative decode of compact action tokens can turn 12-token decode
     into ~1 verification pass. Requires a hybrid-SWA-trained checkpoint and
     SWA-aware kernels (not available on this Windows HF stack yet).
  4. **Accuracy**: 3B compact was trained only 1 epoch / 32 steps (17/24 vs
     23/24 for the 2-epoch JSON 3B adapter); 2+ epochs and cleaner VideoCUA
     history formatting (models copied the previous click from history) are
     needed for a better accuracy–latency trade-off.

**Status on naive `transformers.generate`**: p50 484.6 ms on merged fp16 exported
model with early click stop (avg 516.7 ms, p95 700 ms) — close, but average/p95
still above 500 ms. **Target achieved with vLLM serving below.**

---

## 5. Achieving ≤ 500 ms end-to-end (merged fp16 + vLLM)

### 5.1 What made the difference

Profiling the 3B compact model on the RTX 5060 Ti exposed four stacked costs:

1. **PEFT wrapper per-token overhead**: decode 77 ms/tok with PEFT vs **34–40
   ms/tok after `merge_and_unload()`** (bf16: TTFT 145 ms → 94 ms; fp16 65k px:
   TTFT 80 ms, decode 34.3 ms/tok, 12-token click step **459 ms** in isolation).
2. **`generate(stop_strings=..., tokenizer=...)` per-token decode overhead**:
   eos-only 471–527 ms vs eos+stop_strings 681–1108 ms for the same 12 tokens
   (~200 ms wasted). Explicit `eos_token_id` alone already stops the compact
   adapter at `<|im_end|>`.
3. **`torch.no_grad()` → `torch.inference_mode()`**: ~50 ms saved on Windows.
4. **Prompt alignment + greedy decoding for the local L2 API**: compact L2 must
   receive images **before** text (training order), the exact compact system
   prompt, task + `Screen size: ...` + `History` lines, `temperature=0.0`
   (OpenAI default 1.0 caused random wrong clicks/actions under vLLM), and the
   `stop` list. Image budget 65536 px (max 2 images) keeps TTFT ~120 ms.

### 5.2 vLLM local serving (WSL2, RTX 5060 Ti 16 GB)

vLLM 0.35.0 is installed in a WSL2 Debian venv (Python 3.12, torch 2.14.0+cu130;
WSL sees the GPU through NVIDIA passthrough). No native Windows vLLM wheel, so
we export a merged thinker-only fp16 checkpoint (8.8 GB) and serve it from WSL;
port `8000` is reachable from Windows as `http://127.0.0.1:8000/v1`.

```bash
# One-time inside WSL2 (Debian/Ubuntu, ~8.8 GB venv, CUDA GPU passthrough):
wsl -d <distro> -- bash -lc 'uv venv $HOME/vllm-env --python 3.12 &&   uv pip install --python $HOME/vllm-env/bin/python vllm'
```

```bash
# 1) Merge adapter -> thinker-only fp16 model (once; ~23 s; 8.8 GB)
python training/export_merged_l2.py --model training/cache/Qwen2.5-Omni-3B   --adapter training/outputs/qwen25-omni-3b-compact   --output training/outputs/qwen25-omni-3b-compact-thinker-fp16 --dtype fp16

# 2) Serve with vLLM (inside WSL/Linux; see training/serve_l2_vllm.sh)
vllm serve <model_dir> --served-model-name local-omni --dtype float16   --max-model-len 2048 --gpu-memory-utilization 0.82 --max-num-seqs 2   --port 8000 --host 0.0.0.0 --disable-log-requests   --mm-processor-kwargs '{"max_pixels": 65536, "min_pixels": 4096}'   --limit-mm-per-prompt '{"image": 2, "audio": 1}'    # audio input needs: uv pip install 'vllm[audio]'

# 3) OpenSkydive settings (UI or PUT /api/settings)
#    tier_mode="auto" (or "L1"), l2_base_url="http://127.0.0.1:8000/v1",
#    l2_model="local-omni", tier_latency_budget_ms=500
```

Server facts: architecture `Qwen2_5OmniThinkerForConditionalGeneration`,
FlashAttention v2, torch.compile (~12.5 s first boot, cached), 8.84 GiB model,
3.65 GiB KV cache, max 2048 tokens. First load from the Windows 9P mount took
59 s; copying the checkpoint to WSL ext4 (or a Linux host) avoids that.

Serving-boundary optimization: `training/serve_l2_vllm.sh <model_dir>` launches
vLLM in the background, waits for `/v1/models`, runs
`training/warmup_l2.py` (one vision-only request and one vision+audio request in
training order) and cleans up with a trap. This removes the cold audio-encoder
penalty (~1.7 s on the first audio request) before real traffic; it requires
`uv pip install 'vllm[audio]'` and keeps the `{"image": 2, "audio": 1}`
multimodal limit. Task-scoped OpenAI-compatible L2/L3 providers already reuse
the HTTP connection pool across turns (see §1).
On the RTX 5060 Ti run the script logged vision 449 ms, first audio+vision
1209 ms during startup warm-up; a follow-up client run measured vision 239 ms
and audio+vision **177 ms** warm.

### 5.3 Measured end-to-end results (vLLM, compact v1 & v2)

| Bench | Exact / success | Latency | Notes |
| --- | --- | --- | --- |
| virtual_v2 next-action (24 rec, HTTP stream + parse), compact v1 | 17/24 (70.8%), parsed 24/24 | avg 227.7 ms · p50 223.8 ms · p95 266.2 ms | TTFT p50 128.8 / p95 180.3 ms (`3b_vllm_eval.json`) |
| VideoCUA next-action (32 rec), compact v1 | 2/32 (6.2%), parsed 32/32 | avg 209.9 ms · p50 221.1 ms · p95 250.7 ms | TTFT p50 173.6 ms (`3b_vllm_videocua.json`) |
| **virtual_v2 next-action (24 rec), compact v2** (full 472-record `mixed_omni_vla`) | **18/24 (75.0%)**, parsed 24/24 | **avg 242.8 ms · p50 220.6 ms · p95 339.3 ms** | TTFT avg 133.0 / p50 120.2 / p95 180.8 ms (`3b_compact_v2_vllm_eval.json`) |
| **VideoCUA next-action (32 rec), compact v2** | 2/32 (6.2%), parsed 32/32 | **avg 206.8 ms · p50 221.6 ms · p95 237.1 ms** | TTFT p50 173.3 ms (`3b_compact_v2_vllm_videocua.json`) |
| OpenSkydive AgentEngine full loop, compact v1 | 3/4 tasks success (Write/Take/Chinese notes; Send-message accuracy fail) | per-call 230–261 ms on successful steps (first cold 480 ms) | `3b_vllm_engine_e2e.json` |
| **OpenSkydive AgentEngine full loop, compact v2** | **3/4 tasks success** (Send-message accuracy fail; now 3 steps not max_steps) | **per-call 218–304 ms** (avg 221–279 ms); 3-step task wall 0.78–0.97 s | capture ~3–4 ms; tier plan/used = L2 (`3b_compact_v2_engine_e2e.json`) |
| JSON v2 (`l2_format="json"`) at 65k px, virtual_v2 24 rec | 17/24 (70.8%), parsed 24/24 | avg 592.2 ms · p50 574.3 ms · p95 762.4 ms | TTFT p50 111.0 ms, ~35 output tokens; trained at 262144 px; not the ≤500 ms path (`3b_json_v2_vllm_eval.json`) |

Each engine call includes OpenSkydive capture (~3–13 ms), compact prompt + HTTP
streaming request, compact parse (with early click streaming), tier-1 safety and
action execution; **every measured successful-task step is 218–304 ms**, well
under 500 ms, including p95 HTTP benchmark 339 ms (compact v2). The vLLM HTTP
path removes ~1.4 s vs naive `transformers.generate` (p50 1.62 s → 0.22 s).

### 5.4 Accuracy caveat and next model step

Compact v2 (full 472-record `mixed_omni_vla` = virtual_v2 + committed VideoCUA
sample, adapter [`rui232/openskydive-omni-3b-compact-v2-lora`](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora))
improves virtual_v2 exact match 17/24 → **18/24 (75.0%)** at the same
~220–240 ms latency; closed-loop rollout remains 4/8 and Send-message still
hits a wrong action in the engine benchmark (3 steps instead of max_steps).
Accuracy is decoupled from latency: the same merged-fp16 + vLLM stack can serve
the training-aligned JSON v2 adapter with `l2_format="json"`. In the naive
transformers eval that adapter reached 23/24 exact / 7/8 rollout; when served
with vLLM at **65536 px** (`3b_json_v2_vllm_eval.json`) it scored 17/24 with
**avg 592 ms / p50 574 ms** and engine 1/4 tasks success — JSON output (~35
tokens) exceeds the 500 ms budget and 65k px is below its 262144-px training
resolution. Treat compact v2 as the **≤500 ms L2 path**; JSON v2 remains the
accuracy-optimized option (would need a 262144-px server profile and/or output
trimming to approach 500 ms). Further accuracy gains need more data/epochs
(full VideoCUA 10K tasks + GroundCUA grounding + NightWatch decision data),
not more serving tuning.

---

## 6. Sources

- Xiaomi MiMo-V2-Flash Technical Report — arXiv:2601.02780 (hybrid SWA 5:1,
  128-token window, GQA, learnable attention sink, MTP draft ~2.6× decode).
- MiMo-V2.5 inference system report — arXiv:2607.13095 (70 layers: 10 full +
  60 SWA, ~1/7 attention compute and KV cache).
- DeepSeek-V3.2 Technical Report — arXiv:2512.02556 (MLA + Lightning Indexer +
  top-k token selection, `index_topk=2048`).
- DeepSeek Native Sparse Attention (NSA) — compressed + selected + sliding
  window branches, arXiv:2502.11089.
- NightWatch-Data / NightWatch-0.8B — fast watcher question bank, Apache-2.0,
  arXiv:2611.28947 (see [DATASETS_AND_MODELS.md](DATASETS_AND_MODELS.md)).
- GroundNext-7B-V0 — click grounding model, Apache-2.0, arXiv:2511.07332.
