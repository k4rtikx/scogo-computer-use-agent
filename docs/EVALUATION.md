# Evaluation, training, and deployment evidence

## Evidence levels

| Level | Setup | Supported claims | Unsupported claims |
| --- | --- | --- | --- |
| E0 | Mocks, scripts, synthetic timing | Installation, flow, protocol, failure reproduction | Model capability or real user latency |
| E1 | Real model with fixed images, audio replay, or supplied history | Component grounding, transcription, single-step timing | End-to-end task success |
| E2 | Real model on virtual tasks with independent state assertions | Closed-loop virtual results, extra actions, stopping | Validation in real applications |
| E3 | Real model on an isolated website or native test app | Actual effects on a specified app, version, and OS | General cross-platform support |
| E4 | Real applications, sustained multi-user load, fault injection | Stable capacity and service quality under stated conditions | Guarantees for untested hardware or users |

For published recordings, identify the evidence level, commit, system, hardware, app version, model and quantization, engine settings, permissions, speech source, scripts or human intervention, retries, and playback speed changes. Retain the original failure count and redacted reproduction instructions. Screenshots and animations cannot replace independent state checks. Publish only authorized material. [Historical assets](../assets/README.md) illustrate the earlier UI.

## Flash desktop comparison

Local regression tests use a synthetic desktop and a loopback HTTP stream. They check coordinate conversion, hint isolation, one-action validation, failure handling and result evidence at E0. A 4K crop retaining a 24-pixel target measures image detail only. No measured advantage over [DeepSeek Harness](https://api-docs.deepseek.com/guides/computer_use/) follows from these checks.

Use the same Flash release, Windows build, display scale, resettable application version, starting document, keyboard task, approval policy, network, timeout and independent verifier. Record differing permissions and available tools. Disable L0, extra memory and unrelated model calls for all comparable trials. Alternate order across tasks. Separate cold launches from warm runs. Include small icons, duplicate labels, menu transitions, stale targets, toggles, text entry and interrupted actions. Run paid or live tests only with authorization. Verify the first intended effect and final application state independently. Retain failures and record extra input and missed stops.

Compare `normalized` (A Direct normalized JSON), `dsh` (Harness Computer Use), `flash` (optimized A Direct) and `flash_holo` (same, with the ready local locator). For a component comparison keep control sharing, anchoring and native activation fixed across A arms. Measure UIA and image-only cohorts separately. Inspect `flash_turn` in local session events for image size, model ID when reported, reasoning setting, prompt cache counts, first token, first answer content, model, locator, review, confirmation, dispatch and settle timings. Model timings start at request submission. Turn timings start just before capture. Some stages overlap. These diagnostics cannot substitute for an independent verifier.

Run `python -m benchmarks.flash_compare trials.json` on an array containing one redacted row per arm, case, condition and trial. Use opaque case IDs. A single row has this shape.

```json
{"case":"c01","trial":1,"condition":"warm","arm":"normalized","outcome":"verified","first_effect_ms":850,"elapsed_ms":1700,"extra_inputs":0,"missed_stops":0}
```

Use `warm` or `cold`. Both clocks start at task submission. Use `null` for a missing first correct effect. Stop the elapsed clock at independently verified completion or the end of the unsuccessful attempt. Use `verified`, `wrong_target`, `no_effect`, `invalid`, `blocked`, `uncertain`, `false_done`, `handoff`, `timeout` or `other`. The [comparator](../benchmarks/flash_compare.py) rejects incomplete groups and duplicate arms. It reports nearest-rank p50/p95 for all attempts and for matched effects and completions against DSH. Read sample counts and failure rates alongside conditional timings. A small or biased matched subset cannot establish a speedup. [D063](DECISIONS.md#d063--2026-12-17--add-an-opt-in-flash-desktop-turn) keeps this experimental pending independent accuracy, safety and p95 evidence.

## Local trials of turn-based inference (A)

The [per-task record](../benchmarks/2026-12-16-architecture-a.json) covers uncommitted changes on top of upstream revision `b19c86d` and includes SHA-256 hashes of the measured source files. The client ran on Windows 11. SGLang served Qwen3-VL-4B-Instruct-FP8 under WSL2 on an RTX 4070 with 12 GB VRAM. Use the [quickstart](../QUICKSTART.md) to start the server.

One client ran both paths sequentially against a 1280×800 virtual desktop in vision-only mode. L0, memory, and additional model review were off. Each task had a six-step limit. Timing excludes server startup. Each cell shows passes and median time to the first action.

| Run order | Step gateway · Compact | Direct API · JSON Schema |
| --- | --- | --- |
| First six base tasks | 6/6, 370.5 ms | 6/6, 642 ms |
| Four alternate apps, targets, and text values | 4/4, 412 ms | 4/4, 627.5 ms |
| Repeat six base tasks | 6/6, 356.5 ms | 6/6, 622 ms |
| After fixes and server restart, six base tasks | 6/6, 370.5 ms | 6/6, 625.5 ms |
| After fixes, four alternate targets | 4/4, 421 ms | 4/4, 626.5 ms |

**Interpretation.** Timing starts at virtual task submission and ends at the client's first `action` event. The individual records distinguish annotations from dispatched inputs. The gateway made the first request to the ready service, taking 1692 ms. The last two groups followed fixes to annotation cancellation, legacy batching, and emergency-stop audio cleanup. The first task after restart took 2779 ms. Each version has its own source hashes. Direct trials ran after gateway trials and used a different output format. This comparison cannot isolate transport effects. It excludes human speech, real application response, and rendering. All samples share one UI layout and establish only these E2 regressions.

**Reproduction.** Run `python -m benchmarks.turn_smoke`. For the alternate targets, run `python -c "import asyncio,sys; from benchmarks.turn_smoke import main, VARIANTS; sys.exit(0 if asyncio.run(main(VARIANTS)) else 1)"`. The [verifier](../benchmarks/turn_smoke.py) reads virtual state after termination.

- Opening an app requires one click followed by termination.
- Selection requires two clicks followed by termination with the file intact.
- Typing allows one input and requires exact text equality.
- A single annotation must leave the app closed. The circle center must fall inside the icon, or the rectangle must have at least 0.5 intersection over union with it.
- Confirmation requests, clarification questions, and errors count as failures.

**Development failures.** Pixel JSON missed a target. Single-target requests repeatedly drew markers or reported empty completion. Compact emitted repeated spaces. The model entered Chinese text five times and requested high-risk clicks after selecting a file. The harness rejected both original confirmation requests. The last two cases passed after tightening single-entry and selection scope. Do not generalize these results to unrecognized wording, other languages, or arbitrary applications.

**Synthetic speech.** Four 16 kHz mono utterances synthesized on Windows were tested with local SenseVoice. Streaming “Open Notes” opened Notes. The [Chinese command for scrolling down](../benchmarks/2026-12-16-architecture-a.json#L222) matched L0 without calling the vision model. The scroll effect was not verified. A Chinese annotation request sent for file transcription displayed one marker. The English “Open Files” became “Open Fi.” and led to two clicks followed by a question. That trial failed. Streaming wall time includes real-time replay. The file path measures upload and processing only. These timings are not directly comparable. No real microphone input was collected or audio published.

**UI regressions.** The built settings page was checked for switching, saving, and reloading in 900×820 and 540×500 windows. HUD checks used headless Chromium, a virtual desktop daemon, synthetic Web Audio signals, simulated Electron events, and a transcription substitute. Closing the microphone manually populated the input. Emergency stop discarded a late transcript and a queued second utterance. Reopening worked. HTTP stop and switching to keyboard-only input released audio tracks. This test excludes system hotkeys, real devices, ASR accuracy, and real desktop focus.

## Ordered inputs and malformed replies

Run `python -m pytest tests/test_snapshot_turns.py -k "direction or envelope or literal_key"`. The loopback HTTP fixture exercises both transports with a scripted restart, a repeated proposal, a batch and a premature finish. Count the actual successful key receipts against the literal order, including duplicates. Check request counts and usage for discarded output. Repeat with a changed window, rejection, cancellation, an exhausted budget and a second malformed response. A successful dispatch sequence does not verify the restart or any score.

For open-ended tests, log each `ui_settle.screen_changed` result. This compares the settled frame with the observation before input. The `changed_fraction` field measures the last pair of settling frames, so it can be zero after a large change. Verify that a visible change breaks the stalled-input count and that five unchanged arrow keys request guidance. Test confirmations with a synthetic physical click, later movement, stale IDs, extra presses and a foreign window. A simulated approval cannot validate real HUD focus restoration.

## Windows control check

Use a disposable editor and a known initial document for a launch-and-type trial. Compare a cold start with an already focused editor. Count launch attempts, search queries and document writes separately. Record `reobserve` reasons `search_conflict` and `search_loading`, `editor_wait.ready`, wait duration and final `text_verification`. Separate focus errors, timeouts and mismatches. Compare the actual document with an independently prepared expected state. Include a pre-existing copy, typing in the middle of a line, a same-length wrong word and a changed field after approval.

When settling is enabled, a `type` action can produce `ui_settle.changed_tiles`. This counts 48-pixel tiles with a substantial local change between the pre-action and settled frames. A few characters on a large screen may change tiles while the coarse `screen_changed` flag stays false. Carets, overlays and unrelated animations can also affect this count. Missing evidence produces a null value. Only an independent range comparison can produce a text match. Never use a change count to authorize a retry.

For a single visible taskbar button, compare the first proposed point with the independently identified physical rectangle. Record the number of markers, questions, extra turns, match source and verified point. Repeat with a duplicate label, a changed foreground and an obscured button. A replay using historical proposals and the current shell verifies matching only. It cannot establish historical ground truth or end-to-end success.

For named editor entry, the 3840 × 2160 fixture replays proposals at `(2269, 2129)` and `(1881, 2122)` against a synthetic taskbar centered on the editor button at `(1834, 2112)`. The first horizontal offset is 435 pixels, above the ordinary 384-pixel bound. Require explicit agreement between user, proposal and shell. Test a different label, duplicates, incomplete observation, a disabled button and a point outside the taskbar. Count these as binding checks only.

Use synthetic titles and solid-color frames to test protected settings. In Direct and Step assert zero protected frames in requests, previous images and recordings. Check both a cached preview and a title change during capture in `tests/test_server_fixes.py`. After a confirmed document request simulate a tab change and a nonempty text range. Neither case may submit text. Never use real credentials as fixtures.

For the optional HD trial, disable control assistance and compare identical single-marker tasks at standard and HD settings. Use the same model and output mode. Log the actual input dimensions, encoded bytes, first-marker time, marker hits and total cost. Keep all raw screen data local unless explicitly authorized. See [D021](DECISIONS.md#d021--2026-12-16--test-higher-resolution-for-a-single-requested-marker).

Run `python -m benchmarks.windows_uia_smoke` with the client environment on an interactive Windows desktop. The [fixture](../benchmarks/windows_uia_smoke.py) creates a temporary Win32 window without taking focus. It pins the reader to its own process and window. It compares UI Automation control centers with Win32 physical rectangles, checks disabled state and password exclusion, changes its own checkbox and rejects the stale snapshot. It also constructs a test caret in a real multiline Edit range and checks English and Chinese insertions and a wrong word. It does not capture the screen or inject keyboard or pointer input. It cannot validate live focus or any particular editor's accessibility provider.

Use `python -m pytest tests/test_turn_outputs.py tests/test_windows_uia.py tests/test_snapshot_turns.py tests/test_real_runtime.py` for the offline cases. These include synthetic 4K images, direct and step transports, ambiguous names, policy review, stale targets and uncertain dispatch. Native pattern calls use test doubles. These checks do not measure model accuracy, mixed-DPI behavior or success in an external application. For authorized real trials, record the output mode, display size and scale, control status, original and refined points, and the independently observed result.

Run `python -m pytest tests/test_control_hints.py tests/test_connection_plan.py tests/test_continuous.py` for consent, isolation, coordinate conversion and continuous recovery. To test whether hints reduce wrong targets, compare the same non-sensitive foreground window, tasks, model, frame size and local verification settings in Guide with sharing off and on. Record `control_hint_count`, missing observations, independently checked marker hits, input tokens and latency. Do not retain control names in the report. Disable sharing if the gain does not justify the extra disclosure or cost.

## Earlier records and controls

The [CLI smoke run](../benchmarks/2026-12-16-virtual-cli.json) used runtime revision `b19c86d` to run `Open Notes` once with a real 4B model. It retains the command, negotiation, actions, receipts, and token counts with session IDs removed. Only the virtual application receipt is available. Exclude this run from E2 success rates because it lacks an independent state assertion.

The [local diagnostic snapshot](../benchmarks/2026-12-16-4070.json) used `7057dfb`, before `b19c86d`. It contains redacted summaries and selected samples from that version. The setup used Windows and WSL2, RTX 4070 12 GB, SGLang, Qwen3-VL-4B-Instruct-FP8, a 4096-token context, up to two running requests, and a 1,048,576-pixel image limit. No real desktop was operated.

| Level | Observation | Interpretation |
| --- | --- | --- |
| E0 | A scripted response saw a blue screen change to red during inference. The gateway received red but the in-memory executor still accepted the old click. | Regression case for frame identity, target changes, and dispatch boundaries. |
| E1 | For [seven fixed OpenSky controls](https://github.com/saadkamal/opensky/blob/dd3f6e28a15141ea49fd544255ef09bbaa83e0ed/scripts/pointing.js), providing the target name directly to the grounder yielded 7/7, P50 437 ms. Generic Compact and JSON each scored 6/7 after Guide. All 14 raw outputs were clicks. | Compare read-only intent with final markers. Timing excludes real capture and rendering. |
| E1 | Four synthetic English and Chinese scroll commands, 16 kHz PCM16, replayed at real speed 40 times. Direction matched 40/40. Idle English/Chinese P50 was 982/850 ms. Final decode took about 94/102 ms. | From the last 20 ms chunk with RMS > 380 to local command matching. Excludes microphone and screen feedback. |
| E2 | Four configurations × five tasks. Final state matched in 17/20, with `done` in 13/20. All four selection runs proposed deletion, which was blocked. Each of three Compact configurations typed the Chinese phrase five times. | Regression cases. The same five tasks were repeated across configurations. |

### Single-step inference and a shared GPU

Use [bench_sglang_live.py](../training/bench_sglang_live.py) with the [VideoCUA samples](../training/data/videocua_sample/). Assign 32 records per round to clients in round-robin index order. Score 27 click targets using Euclidean distance ≤24 px from the demonstrated point and check action type separately. Each sample includes supplied history. Measure adapter inference from start to finish including failures. Use round wall time for throughput, the median for P50, and nearest rank for P95.

**In this historical table, A and B label two server configurations.** Both used turn-based visual inference. They predate the current driver names.

| Configuration | Clients | P50 / P95 (ms) | Total requests/s | Click hits |
| --- | ---: | ---: | ---: | ---: |
| A compact | 1 | 857 / 2574 | 0.75 | 14/27 |
| A compact | 4 | 6659 / 9965 | 0.59 | 14/27 |
| B compact | 1 | 483 / 770 | 1.86 | 14/27 |
| B compact | 2 | 738 / 1311 | 2.48 | 14/27 |
| B compact | 4 | 1403 / 2213 | 2.58 | 13/27 |
| B compact repeat | 1 | 478 / 767 | 1.87 | 14/27 |
| B JSON | 1 | 1241 / 3213 | 0.60 | 14/27, one additional parse failure |

Configuration A ran after other workloads with static memory fraction 0.68 and an automatic KV budget of 10,208 tokens. B ran immediately after restart with fraction 0.63 and a 4,352-token total KV limit. Both disabled radix caching. Different initial loads and run order prevent isolating the effects of restart, memory, and caching. Start small-team experiments with configuration B. Throughput increased little between two and four clients. Open connections are a poor proxy for simultaneous active users.

Start the server with configuration B from the [quickstart](../QUICKSTART.md), then run this single-client check. Warmup and percentile calculations may differ from earlier runs. Retain the raw samples for comparison.

```bash
python training/bench_sglang_live.py --data training/data/videocua_sample --base-url http://127.0.0.1:30000/v1 --model local-omni --format compact --coord-space norm1000 --kv-mode single --constrained on --max-records 32 --max-samples 32 --jpeg-quality 72 --tolerance-px 24 --bbox-margin 0 --out .openskydive/bench-4070.json
```

## Local trials of continuous inference (B)

On Windows 11 with a 12 GB RTX 4070, the local v4 Omni policy passed **7 of 10 virtual tasks with keyboard input, 4 with external ASR and 3 with native speech** at `7d24b04`. The policy can locate a known button quickly and still fail to follow a complete instruction. Start with Guide and review the transcript before submitting. Real desktop success and live microphone latency remain unmeasured.

The [per-trial record](../benchmarks/2026-12-17-continuous.json) includes failures, source and PCM hashes, model revisions and settings. Use its `neutral` section for this run. The [local setup](../QUICKSTART.md#try-the-1080p-compact-policy) uses Qwen2.5-Omni-3B Thinker with the merged Compact v2 base, v4 LoRA, Compact output, NF4 vision and speech towers and a BF16 decoder. The wide path, CUDA graph and prefix cache were enabled. One client used preloaded loopback services. SenseVoice Small int8 and Silero ran on CPU in a separate process.

### Matched tasks after removing the prompt example (E2)

The inherited Compact prompt contained a worked click on the virtual Notes icon. In an unrelated two-button scene, the policy repeated the coordinates and label on a request for the right button. [D044](DECISIONS.md#d044--2026-12-17--remove-worked-desktop-answers-from-policy-prompts) removed concrete examples in Compact and normalized JSON. Earlier scores on this layout may have benefited from the examples. The intervention changes prompts, including those used to build new training examples. It leaves existing weights untouched.

Run the [same six tasks and four variants](../QUICKSTART.md#replay-the-virtual-tasks-with-speech) with one new 1280×800 virtual desktop per case. Both speech paths used identical numbered recordings synthesized with Windows Zira and Huihui. Neither sent the reference text to the policy. The client used balanced permissions, vision only, one image per proposal and up to six steps. No retries, shortcuts, memory, manual edits or model review were used.

| B input | Base | Variants | All | Median to first client action |
| --- | --- | --- | --- | --- |
| Keyboard | 4/6 | 3/4 | 7/10 | 818 ms |
| SenseVoice final transcript | 2/6 | 2/4 | 4/10 | 672 ms (9 actions observed) |
| Native PCM | 2/6 | 1/4 | 3/10 | 644 ms |

Keyboard timing starts at submission. Speech timing starts after the last PCM chunk, with visual preparation already in progress. It includes the ASR flush. Medians include incorrect first actions. A session without a first action still counts as a failed task. Timing excludes microphone capture, endpoint detection, human review and physical effects.

- Keyboard opened Notes and Files but attempted repeated clicks. Photos missed its target. All three stopped at the repeat guard.
- With external ASR both pointing tasks passed. One file selection reached the right file with an extra click and failed. One launch produced no action. Exact English case mattered for typing.
- Native speech passed only the three typing cases. Both pointing requests opened an app in the virtual desktop. Real raw speech requires approval for every input. Guide permits previews only.

**A control.** With the same tasks, SGLang served Qwen3-VL-4B-Instruct-FP8 under WSL2. The Step gateway with constrained Compact and the Direct API with JSON each passed 10/10 text tasks before and after the prompt change. A separate Step run sent 40 ms audio chunks through the daemon to the same recognizer and submitted its unedited final. It passed 6/10 before [D045](DECISIONS.md#d045--2026-12-17--narrow-text-dispatch-after-speech-recognition) and 8/10 on both repeats afterwards. Two Mandarin dictations dropped from five writes to one each. A truncated app name still led to unwanted clicks before the client blocked unrelated typing. Another task failed on capitalization. GPU memory pressure rose during the final A runs, so compare outcomes only.

The [matched A harness](../QUICKSTART.md#independent-streaming-asr-for-either-a-preset) also replayed the same numbered audio directly into the recognizer and sent the unedited final to each A preset. Step and Direct each passed 8/10 on two successive runs with runtime `8c1a12f`. Both missed the short Files launch and the exact English entry. Direct returned `done` without typing. See `neutral.a.matched_replay` for individual receipts. The nonzero process exit is expected when any case fails.

### What the model consumed (E1)

[Replay one synthetic Mandarin instruction](../QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu) asking to click the blue button on the right. The 3.53 s recording contains 56,480 mono PCM16 samples at 16 kHz. Each cell below is the median of three runs from the final replay chunk to the first **gateway proposal**. Changing scenes move a gray ticker at 4 Hz. Both buttons stay fixed.

| Input | 960×600 still | 960×600 changing | 1920×1080 still | 1920×1080 changing |
| --- | --- | --- | --- | --- |
| Whole clip and one image at endpoint | 1,361 ms | 1,324 ms | — | — |
| Live video, PCM withheld until endpoint | 944 ms | 1,211 ms | 1,043 ms | 1,890 ms |
| Live video and growing native PCM | 574 ms | 1,219 ms | 606 ms | 2,062 ms |
| Live video with independent ASR | 730 ms | 1,141 ms | 723 ms | 1,896 ms |

All 42 proposals hit this one target. At 1080p the native decoder processed five distinct prefixes before the endpoint on a still image and four with the ticker. On still images the last early prefix contained 49,920 samples and reused 50 speech encoder tokens and 50 decoder tokens. A changed image retained the audio features but invalidated visual language context. Smaller background images never replaced the full observation used for the proposal. The native and deferred paths returned identical points. External ASR bound zero PCM samples at the policy.

The client kept sending changing images during inference. Each moving continuous trial registered a new frame during the request. Actions waited for a complete goal and a fresh pinned observation. This establishes overlapping media ingestion and model work. Pre-endpoint pointing, simultaneous voice output, live microphone latency and real desktop success remain unmeasured.

**HUD check.** In hidden Electron windows, the HUD received an in-memory audio track with device access disabled. The scene omitted the gray ticker. After saving and reloading each route, Guide drew a native circle at (716, 268). The ASR draft stayed editable for 950 ms without triggering a task. After submission its circle was at (720, 268). Both centers were inside the target. The policy bound 53,248 samples for native speech and zero for external ASR. Neither session dispatched desktop input.

### Counterexamples and controls

- **Change the request and screen.** Each of four equal-length Mandarin commands requests left, right, red or blue. Test each in the still scene and again with only the fill colors swapped. Native and ASR hit 8/8 each. These cases also informed prompt selection. They are development probes.
- **Interrupt a turn.** One persistent Guide connection per input produced 8/8 correct native markers and 4/4 with ASR. Three native requests replaced a pending instruction after the model bound its media. The client stopped and began the new utterance within 48–103 ms, with no marker for the old goal. The interval excludes microphone onset detection and actuator latency.
- **Withdraw a request.** A spoken correction changed “click red” to “only mark blue.” All six raw proposals were annotations. Four met the target criterion. Both ASR circles missed by five pixels. Circle centers must be inside the target. Boxes need intersection over union of at least 0.5.
- **Check model errors.** Isolated replays reproduced invalid Compact replies in the native Notes pointing case and the ASR Photos launch. Both used commas between click coordinates. The gateway reported `model_unavailable` although the worker remained available. [D046](DECISIONS.md#d046--2026-12-17--reject-incomplete-local-omni-commands) changes the diagnostic to `invalid_action`. Replaying all 30 tasks with the restarted worker at `8c1a12f` reproduced the two refusals with the new code. All action sequences and independent outcomes matched. See `neutral.after_decode_guard` for the changed fields. No retries were counted toward task success.

### Earlier builds and limitations

Before D044, the v4 policy at `f8a4e9c` and speech harness at `255b95b` passed 7/10 keyboard, 5/10 ASR and 3/10 native tasks. The same single-target probes hit 42/42, but only one of six corrections met the location criterion. Native speech hit 7/8 in the color swap test and 6/8 on the persistent Guide connection. The earlier ASR HUD circle missed. See the `v4` records for historical timings. These small runs on one workstation do not isolate the effect of prompts or scheduling.

- **Test silence.** Two all-zero controls elicited clicks before [D043](DECISIONS.md#d043--2026-12-17--reject-digitally-silent-spoken-goals). At `d45ce40` both client and gateway independently rejected the silent endpoint. A fresh spoken request then succeeded. No actuator was attached.
- **Move the target.** A separate two-step 1080p replay moved the button after a simulated receipt. Latest-only followed the new position. With a previous image the second proposal used the old location. Increasing JPEG quality from 72 to 85 or 95 improved some single-step icon proposals but left keyboard success at 7/10.
- **Compare workers.** The earlier JSON v2 setup at `c868595` passed 3/10 keyboard cases and hit 9/24 fixed targets at 960×600. The [visual-only Holo 4B adapter](QWEN_STREAM.md#evaluate-the-holo-4b-adapter) rejected native audio, hit 6/6 fixed targets with streaming ASR and passed 2/10 keyboard tasks. Both passes were pointing tasks. Models, image budgets, formats and builds differ. These trials cannot isolate the effect of a single optimization.

## Holo 3.1 4B on vLLM

The [2026-12-17 run record](../benchmarks/2026-12-17-vllm.json) covers the [local deployment](VLLM.md) at `57e0a6f`. Windows ran the visual gateway and CPU SenseVoice. Ubuntu under WSL2 served a BF16 merge of Holo 3.1 4B and the 1080p grounding LoRA. vLLM 0.35.0 quantized supported layers to per-channel FP8. On a 12 GB RTX 4070, the engine reported 6.0 GiB for model loading and 1.62 GiB available for the KV cache. These figures exclude other GPU allocations.

**E1, one fixed target.** Each row summarizes three replays of the same synthetic utterance. The clock starts at the last PCM chunk. The proposal time includes recognition, transmission, action selection and localization. It ends when the client receives the proposal, before dispatch. An unrelated region changes in the moving condition. The target remains stationary.

| Wire image | Background | Median ASR final | Median proposal | Cached tokens in first foreground call | Hits |
| --- | --- | ---: | ---: | ---: | ---: |
| 960×600 | Static | 310 ms | 722 ms | 576 | 3/3 |
| 960×600 | Changing | 302 ms | 799 ms | 0 | 3/3 |
| 1920×1080 | Static | 290 ms | 699 ms | 1,728 | 3/3 |
| 1920×1080 | Changing | 285 ms | 1,280 ms | 0 | 3/3 |

All 12 trials returned a single proposal for the active request. At 1080p the model completed preparation for one distinct static frame or seven changed frames before the end of speech. The changed final frame had no reusable prefix. The engine was warm, with one client and a new cache salt per trial. No speech samples entered the visual policy. Native audio negotiation returned `unsupported_capability`. A separate cancellation after 60 ms emitted no action. A new goal in the same session then located the red button.

**E2, complete virtual tasks.** The [replay harness](../benchmarks/turn_smoke.py) used the same six base cases and four variants. Step used `run_case` with `profile="step"` against the same visual gateway. All runs disabled L0 and used the built-in virtual desktop, vision only and independent state checks.

| Driver and input | Base | Variants | Total |
| --- | ---: | ---: | ---: |
| A Step, keyboard | 6/6 | 4/4 | 10/10 |
| B Continuous, keyboard | 6/6 | 4/4 | 10/10 |
| B Continuous, separate ASR | 3/6 | 3/4 | 6/10 |

In the speech run, a truncated application name triggered clarification with zero actions. One English and two Chinese text entries differed from the exact references in case or punctuation. All three model completion claims failed the independent check. These are familiar development tasks. The earlier PyTorch experiment used a different action selector. Neither comparison isolates the engine's effect or establishes real desktop accuracy.

## Run records and proposed targets

Record code and model versions, quantization, GPU and driver, engine version, input dimensions, system load, data fingerprint, concurrency, warmup, sample size, failures, aborts, and timing boundaries. Measure monotonic durations per machine. Correlate machines by request ID without subtracting unrelated clock readings.

- **User experience.** Candidate targets for short English and Chinese commands are P50 ≤350 ms and P95 ≤600 ms from the final speech frame to the first correct change. Time previews, real input, application effects, and independent verification separately. For long commands measure mid-utterance response as described below. Use timing boundaries appropriate to the route.
- **Inference.** Measure capture, encoding, queueing, visual encoding, prefill, first valid action, and dispatch separately. Run concurrency 1, 2, and 4 for at least 30 minutes each. Alternate configurations and reverse run order. Candidate adapter P95 thresholds are ≤1 second for one client and ≤1.5 seconds for two. Track VRAM, cache hits, queues, and timeouts throughout.
- **Tasks.** Include failures, timeouts, and handoffs in the denominator. Report independently verified success, unverified outcomes, false completion, extra actions, out-of-scope proposals, blocks, and actual dispatches separately. Exclude human takeover from autonomous success. Require zero state-changing inputs on read-only tasks, stale dispatches, or inputs after cancellation in the fixed regression set.
- **Comparisons.** Use [OpenSky](https://github.com/saadkamal/opensky/blob/main/docs/latency.md) for short-command and pointing methods, [Freefall](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) for scheduling clocks, and [Skydive](https://openai.com/zh-Hans-CN/index/meet-skydive/) for information-to-action time, task success, and completion time. Keep hardware and measurement endpoints separate. Mock results cannot rank real models.

## Preset compatibility

Run `python -m pytest tests/test_gateway_voice_inputs.py tests/test_qwen_stream.py` and `node --experimental-strip-types desktop/tests/voice-input.test.mjs`. Local service substitutes and virtual desktops provide E0 evidence here. Check preset expansion and reload, independent and gateway ASR, vision-only models without audio support, native WebSocket receipt, cross-task cleanup, and rejection. Simulated completion events do not demonstrate correct model behavior.

Test each preset separately. For image and text APIs record recognition, capture, first request, correct effect, and call count per task. For Realtime also record connection time, initial buffering, first response, and input after interruption. Services without model clocks can be evaluated by observable behavior. Claims of native incremental model input need the engine evidence below. Keep recordings, frames, goals, and permissions consistent. Report media bytes and actual charges per endpoint.

## Native speech validation and training

**E0 counterexample.** Run `python -m pytest tests/test_gateway_local_realtime.py -k next_turn_for_audio` to reproduce the [legacy HTTP adapter behavior](../tests/test_gateway_local_realtime.py). After five 20 ms PCM chunks, the mock endpoint has received no request. The first request contains 100 ms of audio. Three chunks received during generation enter only the second turn's 60 ms WAV. These times measure audio duration. They do not measure inference latency.

**Hypothesis.** A fast model consuming incremental audio with synchronized screen frames can locate the correct target early and withdraw it promptly after a correction. Release inputs at their original pace. Feed only the audio prefix, frames, and transcript available at each instant. Never expose the expected answer to the model. Compare whole-utterance ASR + 4B, incremental ASR + 4B precomputation, and a native audiovisual model. Where possible, test the same native model with a complete clip to separate model differences from incremental scheduling.

| Question | Method and acceptance |
| --- | --- |
| How far has the model heard? | Use an utterance spanning multiple model steps. Log packet receipt, encoding completion, sample position included in decoder context, candidate emission, and frame used. The same context must advance at least twice before end-of-speech without repeatedly replaying the whole prefix. Without engine evidence, report progress as unknown. |
| Does the candidate depend on speech? | Hold the screen and prefix “please circle” fixed. Vary “the leftmost” and “the rightmost,” then append the same natural continuation. Include silence as a control. The model must avoid premature side selection and preview the correct side before the continuation ends. Disable transcripts and shortcuts. |
| Do both screen and speech matter? | Keep speech fixed and vary the frame at “this,” or move the object afterward. Separate the original referent from its current actionable location. Pause on disappearance or unresolved ambiguity. Never reuse stale coordinates. |
| Do interruptions and corrections work? | Inject “wait,” “use the right one,” missing audio chunks, delayed proposals, screen changes, and reconnects. Time from interruption onset to local freeze, preview withdrawal, and new target. Require zero stale actions, duplicate inputs, and read-only mutations. Test early dispatch only on virtual tasks with independent assertions. |

**Statistics.** Independently label the earliest point of sufficient information for each subcommand without seeing model output. Report P50/P95 from that point to first correct preview, client dispatch, and first correct visible effect. Also report correct pre-endpoint previews, premature errors, successful corrections, missed and false stops, timeouts, and missing data. Retain negative offsets relative to the last speech frame. Exclude preview-only runs from action success rates. Measure model step size, encoder lookahead, backlog, tokens added per second, KV usage, and peak VRAM. Keep changes experimental if latency improves by sacrificing quality or increasing accidental input or missed stops.

**Training examples from M1.** The [existing builder](../training/omni_common.py) assembles a screenshot, optional audio clip, and one answer per record. Sample several cutoffs from the same trajectory. At each cutoff expose only the available audio prefix, frames, and known action results. Supervise listening, candidate generation, withdrawal, one-step proposals, and handoff. The first three are internal states and require no action protocol changes. Keep all branches sharing a prefix in the same split to avoid leakage. Replay with production chunking and lookahead. Compare untuned, whole-clip, and time-specific supervision. If the audio encoder needs a full utterance to stabilize, address encoding and cache boundaries first. Training only final actions cannot validate streaming.

## Training and capacity decisions

The [earlier training script](../training/train_lora.py) targets Qwen2.5-Omni. Recovery training improved [strictly isolated virtual episodes](V3_EXPERIMENTS.md) from 1/24 to 14/24, but the same model scored 0/27 on VideoCUA clicks. A separate grounding head's [46/120 strict box hits](../training/results/v3_grounding_head_524_ensemble_live.json) cannot be attributed to the 4B baseline. Reuse eligible data and code. Revalidate weights, processors, and coordinate contracts for each base.

1. Define verifiable tasks in 2–3 frequently used applications. Split training and blind tests by app, template, trajectory, and user. Deduplicate similar screenshots. Record source, authorization, coordinate transforms, and failure causes. Never train on sessions without consent.
2. Compare the original model, controller-only changes, stopping and recovery SFT, hard grounding cases, and regression after merging and quantization. Start experiments with 5,000–10,000 records and 15%–20% handoff samples. Measure handoff precision, missed handoffs, and unnecessary handoffs on routine tasks before setting the ratio. Start GRPO only when rewards reliably reflect real state.
3. The proposed 256 visual tokens, 200–300 ms per step, and 85% autonomous completion remain hypotheses. [Resolution experiments](../training/results/sglang_qwen3vl_benchmark_summary.json) found small-control losses at low pixel counts. Compare full images, dynamic crops, and low-resolution previews. Verify the exact weights, dependencies, and data licenses for each model. The repository license does not cover those materials.
4. Team service requires authentication, session isolation, sticky routing, replacement of outdated frames, cancellation priority, and per-user queue budgets. Size capacity by active duty cycle. Hosted MoE, dedicated GPUs, and separate models are experiments. Avoid GPU count, pricing, or margin commitments without comparable load curves, rental quotes, and measured usage.

```text
Required GPUs = ceil(peak concurrent active sessions / measured sessions per GPU meeting latency and quality targets) + spare GPUs
Monthly cost per user = (GPU fees + gateway and bandwidth + operations and storage + planner and transcription calls) / monthly paying users
```

For each cost, record currency, region, billing period, and source. Estimate peak, average, and low utilization separately. Leave unknown values blank.
