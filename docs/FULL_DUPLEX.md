# Full-duplex inference architecture

> Historical implementation notes. Endpoint and cache capabilities vary by adapter. See the [route inventory](ROUTES.md) for current support.

Short answer: **the client↔gateway transport is full-duplex WebSocket, but most
model backends are still request/streaming-SSE per turn.** The codebase now
supports three distinct levels:

| Level | Transport | Concurrency semantics | Status |
| --- | --- | --- | --- |
| **Client ↔ Gateway** (`openskydive.gateway.v1`) | Persistent WebSocket `/gateway/v1/ws` (subprotocol `openskydive.gateway.v1`) | Continuous uplink: `frame` (JPEG/WebP), `audio` (PCM16 16 kHz binary), `user.message`, `turn.request`, `turn.cancel`, `action.result`. Downlink: `action`, `thought`, `message`, `interrupted`, `turn.completed`, `route.changed`, `welcome.resume`. Socket resume with event replay; frames/audio accepted while a turn is generating. | **Implemented** (`gateway/server.py`, `protocol/`, `client/gateway_client.py`) |
| **Gateway ↔ Native duplex model** | Provider WebSocket sessions | Model-native duplex: continuous audio/image input while output text/tool events stream; server VAD / model interruption (`interrupted` → `turn_completed`). Adapters: Gemini Live `BidiGenerateContent` (`GeminiLiveSession`) and OpenAI Realtime `/v1/realtime` (`OpenAIRealtimeSession`) wrapped by `RealtimeProviderAdapter`. A `ws://` / `wss://` `base_url` overrides the vendor endpoint for local proxies or loopback test servers. | **Implemented & wired** for `provider=gemini/openai` with API key + `gateway_profile=realtime` (`native-gemini-realtime` / `native-openai-realtime`), experimental wire coverage + fake Gemini Live end-to-end test |
| **Gateway ↔ Local vLLM L2** | `LocalVllmRealtimeAdapter` session | Harness-level full-duplex: persistent realtime session, continuous frame/audio ingest in memory, **real WAV audio passed to Qwen2.5-Omni** via `input_audio`, latest-frame-wins, early compact click streaming, pre-emptive cancellation of the in-flight generation on user interruption, next turn uses latest frame + pending audio + guidance. | **Implemented** (`gateway/local_realtime.py`), exposed for `l2_base_url` deployments (profiles `realtime`, `local-realtime`, `low-latency`, `vllm`, `auto`) |
| **Gateway ↔ DeepSeek** | OpenAI-compatible SSE per turn | Simulated full-duplex (continuous frames/audio telemetry + cancellation/re-request; audio not sent to model). ADAPTER `DeepSeekRealtimeSimAdapter`. | Implemented (`gateway/deepseek_realtime.py`) |
| **Gateway ↔ Local vLLM model-native duplex** | — | vLLM serves Qwen2.5-Omni Thinker as a turn-based streaming text generator over HTTP/SSE; it has no native duplex decoder/audio-token loop. | **Not possible with vanilla vLLM Qwen2.5-Omni Thinker**; local path is harness-level full-duplex (above) |

## Why SSE is still underneath the local path

Our local model is **Qwen2.5-Omni-3B Thinker + compact v2 LoRA** (agent policy),
not a speech-to-speech duplex model. Its API shape in vLLM is: one multimodal
prompt (images + optional audio WAV + text) in → one streamed text response out.
The gateway therefore implements full-duplex at the **session/harness layer**:

```
client WS (always open, bidirectional)
  ├─ frame  ──────────────► Latest/prev frame ring (memory only, no disk)
  ├─ binary PCM16 audio ──► ring buffer → WAV → Qwen2.5-Omni input_audio
  ├─ user.message ────────► cancel in-flight generation (close HTTP stream,
  │                         vLLM aborts) → next turn uses newest frame + audio
  └─ turn.request ────────► LocalVllmRealtimeSession.infer(...)
                              ├─ compact prompt (images → audio → text)
                              ├─ early click/move tokens → norm1000 action event
                              └─ usage + turn.completed
  ◄─ action / thought / message / interrupted / turn.completed / usage
```

Measured latency remains well under 500 ms per compact step (HTTP p50 ~220 ms,
AgentEngine per-call ~218–304 ms; see [LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md)).
A true continuous input-token duplex decoder would require a duplex-trained
model or a native duplex provider (Gemini Live / OpenAI Realtime).

## Boundary optimizations

- **Automatic encoder warm-up** — `training/serve_l2_vllm.sh` backgrounds vLLM,
  waits for `/v1/models`, then runs `training/warmup_l2.py` (one vision request
  and one vision+audio request in training order) before serving traffic, so
  the first real audio turn does not pay the ~1.7 s cold audio-encoder cost.
  It locates the WSL venv binary (`$HOME/vllm-env/bin/vllm` fallback or
  `VLLM_BIN`), cleans up on exit via a trap, and keeps the
  `--limit-mm-per-prompt '{"image": 2, "audio": 1}'` audio limit.
- **Persistent HTTP connection pool** — task-scoped OpenAI-compatible L2/L3
  providers (including `LocalVllmRealtimeSession` and the tiered L2/L3
  providers) set `reuse_connections=True`, keeping one `aiohttp.ClientSession`
  and negotiated `stream_options` across turns; see
  [LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md) §1. Early stream close returns
  the socket to the pool after aborts/pre-emption.
- **Custom native duplex endpoint** — setting `base_url` to a `ws://` or
  `wss://` URL is passed to `GeminiLiveSession` / `OpenAIRealtimeSession`,
  enabling local proxies and deterministic loopback tests without touching the
  vendor default URLs.

## Routing / profiles

`build_default_registry(settings)` registers:

- `LocalVllmRealtimeAdapter` (`route=local-vllm-realtime`, priority 12, modes
  `step`/`realtime`, `audio=True`) when `settings.l2_base_url` is set.
  Profiles: `auto`, `realtime`, `low-latency`, `balanced`, `local-realtime`,
  `vllm`.
- `RealtimeProviderAdapter` (`route=native-<provider>-realtime`, priority 8,
  modes `step`/`realtime`, `audio=True`) when `provider=gemini|openai` and an
  API key is configured. Profiles: `realtime`, `native-realtime` (not `auto` so
  step/auto routing is unchanged).
- `StepProviderAdapter` (`route=primary-<provider>`, priority 20, `step` only)
  as the fallback/step path.
- `DeepSeekRealtimeSimAdapter` for `provider=deepseek` (priority 15, modes
  `step`/`realtime`, simulated duplex over SSE).

Example: use native duplex when available (Gemini/OpenAI key + `gateway_profile`
`realtime`); use the local vLLM duplex session with `gateway_profile`
`local-realtime` (or `realtime` when no native key is configured):

```bash
# Gateway with local compact v2 L2 backend (set l2_* in Settings/UI first)
python -m openskydive gateway --host 127.0.0.1 --port 8780
# Client daemon in realtime mode (continuous frame pump + binary PCM16 audio)
python -m openskydive daemon --gateway-url ws://127.0.0.1:8780/gateway/v1/ws \
  --profile local-realtime --realtime
```

## Audio path

- Client sends `audio.start` (`pcm_s16le`, 16000 Hz, mono) then binary PCM16
  chunks; gateway validates and forwards to the active session adapter.
- `LocalVllmRealtimeSession` buffers up to 6 s of new audio in memory. The next
  inference attaches `{"type": "input_audio", "input_audio": {"data": base64(wav),
  "format": "wav"}}` after the images and before the text, matching
  `training/omni_common.build_messages` message order. The text prompt switches
  to “Listen to the spoken instruction in the audio clip and act on the
  screenshot.” as in training audio records. Each turn consumes only complete
  PCM16 samples that have not yet been sent. Closing the adapter releases
  pending audio, frame references and the session's HTTP connections.
- `DeepSeekRealtimeSimAdapter` only reports audio byte/RMS telemetry (its model
  path is text/vision); native `RealtimeProviderAdapter` forwards PCM16 directly
  to Gemini Live / OpenAI Realtime.

## Interruption / pre-emption semantics

1. Client sends `user.message` (transcript or typed guidance) while a turn is
   active in `realtime` mode.
2. Gateway cancels the active turn task (`_cancel_active_turn`), emits
   `interrupted`; closing the streaming HTTP response aborts vLLM generation.
3. Next `turn.request` carries pending `user_messages`, the latest frame (ring
   buffer), and any pending audio WAV; gateway routes again (fallback candidates
   supported before any action is emitted).
4. Moves and virtual desktop clicks can stream before the full command is
   available. Real desktop clicks wait for the full label for safety review.
5. The local vLLM adapter emits `done` or `ask` immediately, ignores subsequent
   actions and waits up to 250 ms for trailing usage. A missing or late usage
   event may leave the token count incomplete. Cancellation still interrupts
   the request.

## Live verification (RTX 5060 Ti 16 GB, vLLM 0.35 + audio extras)

- **Audio support**: `uv pip install 'vllm[audio]'` inside the WSL venv and
  serve with `--limit-mm-per-prompt '{"image": 2, "audio": 1}'`. Without the
  extras vLLM returns `500 Please install vllm[audio] for audio support`; with
  them a real virtual-desktop audio record (`t009-s1`, WAV + image + compact
  prompt) returns `click 76 124 Notes app icon` (warm 215 ms; first request
  1.69 s for cold audio-encoder warmup).
- **Live full-duplex gateway** (`training/results/3b_vllm_duplex_live.json`,
  `gateway_profile=local-realtime`): both tasks complete with negotiated
  `mode=realtime`, `route=local-vllm-realtime`, `audio=true`:
  - `Write a note: duplex live ok` — `done`, 3 steps, wall 0.74 s, per-call
    238.0 / 162.9 / 240.9 ms (avg 213.9 ms), notes text verified.
  - `Take a note: Meet the team at nine thirty in the morning.` — `done`,
    3 steps, wall 0.68 s, per-call 200.3 / 219.4 / 229.1 ms (avg 216.3 ms).
- **Automatic warm-up verification** (`training/serve_l2_vllm.sh`): with the
  merged fp16 compact-v2 checkpoint, the script waited for `/v1/models`, then
  ran `warmup_l2.py`: first vision request 449 ms, first audio+vision request
  1209 ms (cold encoder/JIT). A subsequent client run from Windows measured
  vision 239 ms and audio+vision **177 ms** on the warmed server — the cold
  audio-encoder penalty is paid before traffic. Requires `vllm[audio]`.
- **Deterministic interruption + audio injection test**:
  `tests/test_gateway_local_realtime.py` runs a slow first turn while the client
  pumps frames and PCM16 audio, interrupts with `user.message`, and verifies the
  second request carries a valid WAV `input_audio` block + latest image +
  guidance, then executes compact `click/type/done` actions on the virtual
  desktop (`gateway_session(realtime) → interrupted → done`).

## Tests

- `tests/test_gateway_local_realtime.py` — registry wiring (local + native
  profiles, `audio=True`, step/auto not silently using native); full loopback
  gateway + fake vLLM SSE test (slow first turn, continuous frames, binary
  PCM16 audio, mid-turn guidance interruption, second turn receives
  `input_audio` (valid WAV) + image + guidance, compact `click/type/done`
  actions execute on `VirtualRuntime`, notes text verified, events
  `gateway_session(realtime) → interrupted → done`); audio clip consumption /
  session reuse; terminal drain; and a fake Gemini Live WebSocket server test
  proving native duplex end-to-end (continuous image + PCM16 audio uplink,
  streamed JSON action chunk downlink, gateway executes `click` / `type` /
  `done` on the virtual desktop, `route=native-gemini-realtime`,
  `mode=realtime`).
- `tests/test_providers.py` — `ws://` `base_url` propagation into native Gemini
  Live / OpenAI Realtime sessions.
- `tests/test_warmup.py` — warm-up request order (vision, then images → audio →
  text with a valid RIFF/WAV `input_audio` clip) and failure reporting.
- `tests/test_protocol_and_gateway.py` — DeepSeek simulated realtime test and
  protocol strictness.
- `tests/test_gateway_interrupts.py` — gateway guidance retirement on
  action/confirm/auto-overlay boundaries.
- `tests/test_realtime.py`, `tests/test_realtime_fixes.py` — native provider
  WebSocket session parsers.

## Remaining work for model-native local duplex

- A locally served duplex omni model (streaming audio-token input, incremental
  action/audio-token output, built-in VAD/interruption) or vLLM-Omni talker/
  thinker streaming integration; vLLM's `AsyncLLMEngine.abort` can be used by a
  custom duplex server if needed.
- WebRTC (H.264/HEVC + Opus) instead of WebSocket JPEG + raw PCM16 for
  remote/low-bandwidth use; current transport is WebSocket over localhost/LAN.
