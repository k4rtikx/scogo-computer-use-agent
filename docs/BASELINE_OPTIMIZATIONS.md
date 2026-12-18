# SGLang + Qwen3-VL + SenseVoice baseline optimizations

> Historical measurements. The launch parameters here reproduce older experiments. See the [evaluation protocol](EVALUATION.md) for current settings.

Target baseline: **SGLang + Qwen3-VL-4B-Instruct-FP8** with CPU
**sherpa-onnx SenseVoice-Small int8 + Silero VAD** (`openskydive gateway
--provider sglang ...`). No trained OpenSkydive adapter is required.

## What changed

### SGLang / Qwen3-VL inference path

- Explicit coordinate contract: `--sglang-coord-space {auto,norm1000,pixels}`
  (or `OPENSKYDIVE_SGLANG_COORD_SPACE`), `GET /get_model_info` results cached
  per `base_url`, resolved `coord_space/fmt/kv/max_tokens` logged per session
  and printed at gateway startup. Qwen3-VL deployments should pin `norm1000`.
- JSON output capped: `--sglang-max-tokens` (default **128**, down from 320;
  compact default 32) with XGrammar `json_schema` constrained decoding.
- JSON streams abort as soon as one complete action object is parsed
  (`early_abort_json`, default on): avoids waiting for trailing tokens and lets
  SGLang abort the rest of the generation.
- Optional UI element context: Windows UIA elements (when `uiautomation` is
  available) are sent as normalized center hints in JSON prompts.
- Optional L3 fallback candidate registered for `provider=sglang` when
  `OPENSKYDIVE_SGLANG_FALLBACK_BASE_URL` + `OPENSKYDIVE_SGLANG_FALLBACK_MODEL`
  (and optional `..._API_KEY` / `OPENAI_API_KEY`) are set; fallback happens
  only before any action is emitted on retryable errors.
- `gateway --preload` now warms SGLang too: `SGLangRealtimeAdapter.preload()`
  sends one tiny vision request to trigger the vision encoder, processor,
  grammar and CUDA kernels before real traffic.
- `training/serve_l2_sglang.sh` exposes env-gated tuning knobs:
  `SGLANG_TORCH_COMPILE=1`, `SGLANG_KV_CACHE_DTYPE`, `SGLANG_QUANTIZATION`,
  `SGLANG_MM_PROCESSOR_KWARGS`.
- Gateway outbound events use a per-session queue/writer so a slow client socket
  never blocks adapter streaming or action emission.
- Gateway mode can run a local tier-2 safety monitor: set
  `OPENSKYDIVE_MONITOR_BASE_URL` + `OPENSKYDIVE_MONITOR_MODEL` (optional
  `OPENSKYDIVE_MONITOR_API_KEY`, OpenAI-compatible `/v1/chat/completions`);
  without them behavior stays fail-safe tier-1 only.

### Grounding / accuracy (no training)

- Fixed gateway-mode zoom grounder: `_gateway_loop` now keeps the raw
  native-resolution frame for `GroundingRefiner` (previously `screen=None`
  silently disabled remote grounding in gateway mode).
- Grounder crops are sent as JPEG q85 with `max_tokens=24`; point parser accepts
  `[x, y]`, `(x, y)` and `<point>x y</point>` forms.
- Fuzzy UIA/OCR label anchor (`find_fuzzy_anchor`): unique best match near the
  coarse click point (`0.2 ms` lookup) snaps to element centers; exact anchors
  still take precedence.
- Optional Windows UIA extraction (`openskydive/ui_elements.py`, needs the
  optional `uiautomation` package; fails open to `[]`): supplies label anchors,
  safety `describe_point` context, and prompt hints.
- Real-desktop L1 gate after every mutating action: capture until UI is stable
  (2 frames / `ui_settle_timeout_ms`, default 400 ms), reuse the final stable
  frame as the next observation, emit a `ui_settle` event with
  `screen_changed`. Fixed `step_delay_ms` is skipped when this gate is active.
- Loop guard: if the previous action left the screen unchanged, an identical
  repeated pointer/key/typing action is blocked (`loop_guard` event) and the
  model is asked to re-plan.
- L0 supports the real-desktop macro `open <app> and type/write <text>` in
  English and Chinese when `local_macros=true`. The macro and window shortcuts
  (maximize, minimize, snap left or right, and show desktop) can run without
  a screenshot or a VLM. See the [command patterns](../openskydive/local_commands.py).

### Voice path

- HUD streaming-ASR mode no longer sends PCM to both `/ws/audio` and `/ws`
  (removes duplicate audio + 6 s pre-session buffer waste).
- SenseVoice VAD session now emits incremental `partial` events while speaking
  (default every 220 ms) and finalizes early on semantic endpoints
  (terminal punctuation or stop words after >=120 ms silence); default
  endpointing shortened from 720/500 ms to **450/330 ms** (env overrides
  `OPENSKYDIVE_STT_IDLE_SILENCE_MS`, `OPENSKYDIVE_STT_ACTIVE_SILENCE_MS`,
  `OPENSKYDIVE_STT_PARTIAL_INTERVAL_MS`, `OPENSKYDIVE_STT_SEMANTIC_ENDPOINT`).
- Gateway WebSocket/HTTP clients are reused across tasks; daemon audio proxy
  shares one upstream HTTP session instead of creating one per microphone
  toggle; Anthropic/Gemini/OpenAI monitor calls reuse persistent HTTP sessions
  (Anthropic system prompt uses `cache_control: ephemeral`).

### Server / client

- Daemon frame loop keeps the L1 streaming monitor alive while a task is active
  even with no preview subscribers (frameless HUD) and skips preview JPEG
  encoding when nobody subscribes.
- `WS /ws/audio` proxy reuses its `aiohttp.ClientSession`; gateway session
  reconnect/session-close handling keeps the transport pool warm.

## Benchmark

Run the offline microbenchmark suite (no GPU / SGLang server required):

```bash
python training/bench_baseline_optimizations.py --out benchmarks/baseline_optimizations.json
```

Latest results on the development machine (Windows, Python 3.12):

| Benchmark | Result |
| --- | --- |
| Grounder crop encoding (864x486 UI crop) | PNG 32.1 ms / 811 KB → **JPEG q85 2.3 ms / 141 KB** (14.1x faster, 82.6% smaller) |
| Fuzzy anchor lookup (81 UIA/OCR elements) | p50 **0.23 ms** (exact 0.16 ms) |
| JSON early abort (fake 600 ms trailing tokens) | 616.7 ms → **5.9 ms** (−611.3 ms) |
| GatewayClient reuse (8 tasks, localhost) | 1.85 ms → **0.29 ms** per session; avoids TCP/WS/TLS handshake per task |
| Gateway outbound queue (20 events, 50 ms send delay) | 1000 ms direct-await → **0.16 ms** enqueue (adapter never blocks on socket) |
| UI settle vs fixed delay + recapture (12 ms capture) | p50 70.8 ms → **51.8 ms** (−19.0 ms), reuses settled frame, waits for real UI readiness |
| L0 open+type/window macro lookup | p50 **0.007 ms** (zero screenshot/VLM) |
| SenseVoice endpoint silence defaults | idle 720 → **450 ms** (−270 ms), active 500 → **330 ms** (−170 ms), partials + semantic endpoint |
| SGLang JSON payload | `max_tokens` 320 → **128** (−60%), constrained, `coord_space=norm1000`, early abort on |
| L1 microbenchmark | diff p50 ~2.4 ms, watcher ~0.009 ms, compact parse ~0.028 ms |

Existing virtual benchmark (`python -m openskydive bench --out
benchmarks/virtual_bench.json`): **5/5 tasks (100%)**, task latency p50
**28.1 ms** / p95 55.2 ms.

Live GPU/SGLang accuracy + latency benchmark (run against your real Qwen3-VL
server, ScreenSpot/GroundCUA/VideoCUA-format dataset):

```bash
python training/bench_sglang_live.py \
  --base-url http://127.0.0.1:30000/v1 --model local-omni \
  --format json --coord-space norm1000 \
  --data training/data/screenspot_sample --max-records 50 \
  --out training/results/sglang_qwen3vl_baseline.json
```

It reports parse rate, exact-action rate, click hit rate (<=24 px), grounding
bbox hit rate, first-action latency and total latency, plus the resolved
`coord_space` / `format` from the adapter.

### Live Qwen3-VL-4B-Instruct-FP8 results (WSL2 SGLang 1.0.0, RTX 4070 12 GB)

Server: `MAX_PIXELS=... SGLANG_MEM_FRACTION=0.72 bash training/serve_l2_sglang.sh
~/models/Qwen3-VL-4B-Instruct-FP8` (`--dtype float16`, FP8 e4m3 checkpoint
auto-detected, context 4096, `--mm-process-config` image budget from
`MAX_PIXELS`). Full reports:
`training/results/sglang_qwen3vl_benchmark_summary.json` and per-run files in
`training/results/`.

**Critical finding: `MAX_PIXELS=65536` is far too small for Qwen3-VL.** The
1280x720 processor grid is `44x80 = 880` visual tokens by default, while
`max_pixels=65536` collapses it to `12x20 = 60` tokens (each token covers
~64x60 screen pixels), destroying small-icon grounding:

| Run (same prompts/adapter) | Dataset | Parse | Click hit <=24px | Grounding bbox | p50 / p95 latency |
| --- | --- | ---: | ---: | ---: | ---: |
| JSON, MAX_PIXELS=65536 | VideoCUA eval (32) | 100% | **0/27 (0.0%)** | — | 666 / 1149 ms |
| JSON, MAX_PIXELS=65536 | distilled Astra GroundCUA (3) | 100% | 1/3 (33%) | 0/3 | 567 / 633 ms |
| JSON, MAX_PIXELS=65536 | synthetic UI eval (34) | 97.1% | 7/17 (41.2%) | — | 648 / 1460 ms |
| JSON, MAX_PIXELS=65536 | virtual_v2 eval (49) | 93.9% | 7/25 (28.0%) | — | 2112 / 6261 ms |
| JSON, MAX_PIXELS=262144 | VideoCUA eval (32) | 100% | 7/27 (25.9%) | — | 658 / 880 ms |
| **JSON, MAX_PIXELS=1048576** | VideoCUA eval (32) | 100% | **16/27 (59.3%)** | — | 865 / 1106 ms |
| **JSON, MAX_PIXELS=1048576** | distilled Astra GroundCUA (3) | 100% | 2/3 (66.7%) | 2/3 | 733 / 770 ms |
| **Compact+regex, MAX_PIXELS=1048576** | VideoCUA eval (32) | 100% | **14/27 (51.9%)** | — | **452 / 651 ms** |
| **Compact+regex, MAX_PIXELS=1048576** | distilled Astra GroundCUA (3) | 100% | **3/3 (100%)** | **3/3** | **384 / 485 ms** |
| **Compact+regex, MAX_PIXELS=1048576** | synthetic UI eval (34) | 100% | **12/17 (70.6%)** | — | **467 / 638 ms** |
| **Compact+regex, MAX_PIXELS=1048576** | virtual_v2 eval (49) | 98.0% | **19/25 (76.0%)** | — | 641 / 2444 ms |

Additional serving findings from the same live run:

- `MAX_PIXELS` / `IMAGE_MAX_PIXELS` are now accepted by
  `training/serve_l2_sglang.sh` and mapped to SGLang 1.0
  `--mm-process-config '{"image":{"max_pixels":...,"min_pixels":...}}'`.
- **Compact stateful multi-turn bug for Qwen3-VL**: SGLang 1.0 did not reuse
  multimodal prefixes for appended old screenshots, so each turn re-prefilled
  all previous images (2.3k+ tokens/turn, 3-step task ≈6.0s). The adapter’s
  `kv_mode=auto` now resolves to `single` for `norm1000` + compact, keeping only
  the current image + text history; live gateway e2e tasks dropped to
  **0.79–1.04 s per 3-step task** (`sglang_qwen3vl_live_engine_e2e.json`,
  2/2 tasks verified).
- On the 12 GB WSL GPU, SGLang 1.0 radix cache degraded long sequential
  multi-task runs once the KV cache filled (~13.4k tokens at
  `SGLANG_MEM_FRACTION=0.72`). With `--disable-radix-cache` compact latency
  stayed stable: VideoCUA p50 **464 ms** / p95 **690 ms**, virtual_v2 p50
  **472 ms** / p95 **742 ms** (same accuracy).

Recommendation for Qwen3-VL-4B-Instruct-FP8 on this class of GPU:
use `MAX_PIXELS=1048576` (keeps full 1280x720 input ≈880 visual tokens) and
**compact DSL with `--sglang-constrained`** for the fast path (~384–490 ms p50,
~0.5× the JSON latency) or JSON when maximizing grounding recall on hard real
screens. Keep `SGLANG_MEM_FRACTION≈0.72` on 12 GB WSL cards; 0.88 left <0.6 GB
free and caused slow requests/kernel-load stalls. For long benchmark/multi-task
servers add `--disable-radix-cache` (or verify prefix-MM cache support in your
SGLang build).

Full test suite: `python -m pytest -q` (all tests pass; Windows desktop
typecheck + Vite build also pass).

## Recommended live deployment check

1. Start SGLang Qwen3-VL, then gateway with
   `--provider sglang --sglang-format json --sglang-coord-space norm1000 --sglang-max-tokens 128 --preload`.
2. Configure Settings `grounder_base_url=http://127.0.0.1:30000/v1`,
   `grounder_model=<served model name>`, `grounder_zoom_crop=true`.
3. Optional: `pip install uiautomation` on Windows for UIA label anchors and
   cursor context.
4. Send one screenshot/warmup request at startup (SGLang adapter has no
   `preload` model load hook).
