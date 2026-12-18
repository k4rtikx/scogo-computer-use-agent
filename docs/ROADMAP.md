# Refactoring roadmap and acceptance criteria

Both A presets share one desktop task loop and have been tested on a virtual desktop. B remains experimental. The next priorities are reliable stopping and independently verifiable results before scaling training and deployment. See the [architecture](ARCHITECTURE.md).

## M1 — Architecture selection and input routing

- **Implemented.** [Desktop settings](../desktop/src/settings/SettingsApp.tsx) select A or B first and configure the chosen route in place. Presets have no independent persisted state. The CLI, daemon, and desktop share [connection cases](../tests/connection_cases.json). The web console shares connection settings. Use the HUD for streaming ASR and native speech. A accepts text and final transcripts. The step gateway can also accept a whole clip. Failure does not redirect speech to another model.
- **Verified.** The [run record](../benchmarks/2026-12-16-architecture-a.json) covers both A presets with a real local model. Additional tests cover [audio capability](../tests/test_turn_audio.py), [transcription](../tests/test_gateway_voice_inputs.py), [switching and saving](../tests/test_connection_plan.py), and [desktop routing](../desktop/tests/voice-input.test.mjs). Local whole-clip and continuous Omni have synthetic speech replays on a real GPU. These do not validate a live microphone or real desktop outcomes.
- **Open.** Short synthetic English commands exposed truncation and unwanted actions. Prioritize clarification for uncertain input and transcript review. Real devices, target systems, and external Realtime services need separate authorization and validation. To roll back, select keyboard-only input and keep the transcription settings.

## M2 — Shared observation, proposals, and execution

- **Implemented.** [AgentEngine](../openskydive/agent.py) schedules tasks. The [turn transport](../openskydive/client/turns.py) manages gateway connections. [Task scope](../openskydive/client/scope.py) restricts explicit read-only, selection-only, and single-entry commands. New presets observe again after each state-changing model action. Corrections and takeover invalidate old proposals. After confirmation, the client rechecks the target region. Model completion remains unverified.
- **Verified.** [Turn tests](../tests/test_snapshot_turns.py) cover stale frames, corrections, foreground replacement, changes during confirmation, repeated writes, and missing markers. [Output tests](../tests/test_turn_outputs.py) cover resized 4K images, tools, JSON, annotations, and coordinate bounds. Other suites exercise [interrupts](../tests/test_gateway_interrupts.py), [vision-only isolation](../tests/test_vision_only.py), and the [action protocol](../tests/test_protocol_and_gateway.py).
- **Windows controls.** [D060](DECISIONS.md#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) and [D061](DECISIONS.md#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch) cover optional model hints, local hit binding and a bounded fresh observation. Offline tests cover duplicate and stale controls, denied or uncertain dispatch and user alternatives in Direct, Step and Continuous.
- **Open.** Measure marker accuracy and latency with and without hints on authorized desktops. Validate dynamic changes outside confirmation, real multi-monitor focus, and dispatch suspension at speech onset. Migrate legacy realtime batching. On failure, pause or return to Guide with local checks intact.

## Independent experiment — B. Continuous sessions

- **Implemented.** Desktop and gateway negotiate a persistent media session before a task exists. Local Omni runs growing speech prefixes and changed images, with a single pinned proposal per observation. An independent streaming recognizer can supply final text while the visual session stays open. Both drivers use the same execution controller. Legacy task-bound Realtime connections remain available.
- **Verified.** [Contract tests](../tests/test_continuous.py) exercise interruption, duplicate and missing samples, silent inputs, stale actions, permission checks, target changes, interrupted shutdown and recognition without raw policy audio. [Local replays](EVALUATION.md#local-trials-of-continuous-inference-b) compare whole clips, delayed PCM, live speech and streaming ASR. On one 1080p stream the native worker consumed four or five prefixes before speech ended. Three interruptions in a separate Guide session produced no marker for the superseded request. Closed-loop failures include extra clicks, altered filenames and requests to point that opened apps.
- **Open.** Improve grounding, measure interruption-to-stop on target devices and test multiple simultaneous sessions. Investigate early localization, explicit preview withdrawal, context growth, asymmetric language coverage and GPU scheduling. Native prefix refresh still recomputes incomplete or changed attention windows. Real input requires a complete goal and all client checks. Roll back by selecting A.

## M3 — Independent verification and handoff

- **Implemented.** The [Windows range check](../openskydive/backends/windows_text.py) can verify one insertion in an accessible field. A matching insertion ends that request locally. The [Win32 fixture](EVALUATION.md#windows-control-check) uses real control ranges with a synthetic caret. Live focus in each supported editor remains unverified.
- **Open.** Extend independent checks to document identity, opening, selecting and checking a box. Use authorized local state or visible regions. Report uncertain results as unverified, check model `done` claims and never replay a write with an unknown effect.

Pause on dialogs, ambiguity, permission changes, or evidence that contradicts the goal. Reobserve when progress stalls. Initially hand off after at most two consecutive observations without meaningful progress. Do not issue another write just to reach that limit. Start with manual handoff. Before enabling an optional planner, test late results, cancellation, timeouts, and redaction.

**Acceptance.** In the [regression tasks](../QUICKSTART.md), selection produces no subsequent deletion proposal. English and Chinese text each appear once. A false `done` on a blank screen cannot pass. Rejection and stop leave no actions queued. Evaluate real models and scripted substitutes separately.

**Rollback.** Disable automatic planning and keep action checks and user takeover. Regression tests must show these safeguards still work.

## M4 — Responsiveness and cost

[Holo 4B on local vLLM](VLLM.md) now supports Step and Continuous with independent ASR. Measure the delay on changed frames separately from static-image prefix hits. Check ambiguous short transcripts before enabling hands-free dispatch. Multi-user capacity and a rolling cross-frame cache remain open.

The [A Direct Flash trial](ARCHITECTURE.md#flash-desktop-turns-on-a-direct) now supports a current view, per-observation control numbers, selective local refinement and per-turn timing. The real daemon can load and release a local Holo child independently of HUD startup. [Paired trials](EVALUATION.md#flash-desktop-comparison) against DeepSeek Harness on authorized, resettable applications remain open. Keep the output opt-in until accuracy, stop behavior and latency have independent evidence.

Use the same replay to compare whole-utterance ASR, early targeting with incremental transcripts, and incremental native audiovisual inference. Measure time from sufficient information to a correct preview and a visible effect, plus interruption-to-stop latency. Track premature guesses, silence errors, corrections, and truncation separately. Only test mid-speech execution of complete subcommands on the virtual desktop. Vary one factor per run. When models differ, report system-level differences only.

Repeat at concurrency 1, 2, and 4 on one GPU with fixed software, data, output constraints, and memory load. Record queue time, first proposal, dispatch, application change, and task success separately. See the [evaluation protocol](EVALUATION.md).

**Acceptance.** Publish reproducible failure details and cold, warm, and sustained-load comparisons. Reject changes that cause unauthorized actions, missed stops, or lower accuracy. **Rollback** to single-image `single` mode with text input.

## Later milestones

| Stage | Work and acceptance | Rollback |
| --- | --- | --- |
| M5 — Cross-platform controls | Extend the [Windows fixture](EVALUATION.md#windows-control-check) to real application trials with explicit permission. Check native activation, readback, denied access, mixed DPI, multiple monitors, focus changes and takeover. Cover AX and AT-SPI next. Test Wayland separately. | Disable native activation, then control assistance. Stay read-only without input permission. |
| M6 — Simpler configuration | Keep desktop target, service location, inputs, and permissions in the UI. Move advanced model settings to the server. Show changes before importing old settings and save a reversible copy after explicit approval. Validate each direct protocol's capability negotiation before retiring legacy routes. | Keep the previous client and settings backup. Never copy keys across endpoints. |
| M7 — Training and deployment | Use M1 and M4 results to decide whether to expand training. Compare authorized failure traces on the same base model. Retest audio, vision, stop, and execution after quantization. Validate session isolation, overload, network loss, permission, and cost locally, then on shared gateways. | Retain the last validated model, engine settings, protocol, and path without a planner. |
| M8 — Distribution | Validate installation, permissions, uninstall, and upgrade rollback per platform. Publish real application results and coverage gaps for the same commit. | Withdraw the faulty package and retain the previous stable build. |

## Reviewing external changes

Record the source revision, problem, affected decisions, minimal changes, regression results, and rollback point. When an incoming entry point conflicts with the architecture, document whether it supersedes the current design in the [decision log](DECISIONS.md).
