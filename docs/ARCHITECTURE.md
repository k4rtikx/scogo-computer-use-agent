# Architecture v1 — one desktop controller, two inference drivers

**A. Turn-based inference** is the default. The direct API and step gateway share a task loop with **B. Continuous sessions**, an opt-in local streaming experiment. The desktop resolves the preset and audio destination before connecting. The older task-bound Realtime connection remains available for compatibility. See the [capability matrix](ROUTES.md) and [decisions D032–D034](DECISIONS.md).

## 1. How the model consumes input

| | A. Turn-based inference | B. Continuous sessions |
| --- | --- | --- |
| Inference trigger | Request a turn after text or a complete recording is available. | Process incoming media immediately. Request one proposal only for a complete instruction and a fresh observation. |
| Speech | Keyboard and final transcripts share a text path. A step gateway can also receive a whole clip. | Select native PCM, streaming recognition on the policy gateway, a separate streaming recognizer, or keyboard only. |
| Shortcuts | L0 handles matching text. Other instructions go to the model. | L0 requires text. It cannot infer commands from raw PCM. |
| Frames | Observe on demand and again after acting. | Capture changes and heartbeats independently of the goal. Pin each proposal to one observation. |
| Status | Direct and step support independent transcription. Step adds gateway ASR and whole-clip Omni. | Experimental on local Omni, qwen-stream and [Holo on vLLM or SGLang](VLLM.md). Incremental audio prefill is available on local Omni. |

```mermaid
flowchart TB
  UI["Desktop settings, HUD, web console or CLI"] --> Plan["Resolve connection and audio destination"]
  Plan --> A["A. Turn-based inference"]
  Plan --> B["B. Continuous sessions · experimental"]
  A --> Text["Keyboard or final transcript"]
  A --> Clip["Explicit whole clip"]
  Text --> Command{"Allowed local command?"}
  Command -->|Yes| Proposal["One proposal"]
  Command -->|No| Frame["Observe and bind the instruction revision"]
  Clip --> Frame
  Frame -->|Direct text and image| HTTP["Vision API"]
  Frame -->|Gateway| Step["Step gateway and model adapter"]
  HTTP --> Proposal
  Step --> Proposal
  B --> Live["Frame stream plus negotiated speech or text"]
  Live --> Prefill["Bounded model prefill"]
  Prefill -->|Complete goal and pinned observation| Proposal
  Proposal --> Gate["Check scope, permissions, confirmation, takeover and target"]
  Gate -->|Read only| Preview["Annotate or answer"]
  Gate -->|Allowed| Runtime["Dispatch once through the platform runtime"]
  Gate -->|Rejected or interrupted| Stop["Stop, ask or observe again"]
  Runtime -->|Next turn in A| Frame
  UI -->|Correction or stop| Gate
```

Choose the model, engine, hosting location, speech recognizer, input protocol, action encoding, cache strategy, and observation permissions independently. The same Qwen-VL model can run directly or behind a gateway. vLLM, SGLang, Whisper, and tool calls all use the shared execution loop. The fast model proposes one step. An optional slower planner may decompose goals. For now, the controller returns ambiguous tasks to the user. Automated planning is part of [milestone M3](ROADMAP.md).

## 2. Turn-based implementation

| Stage | Implementation | Responsibility |
| --- | --- | --- |
| 1. Configure | [Settings](../desktop/src/settings/SettingsApp.tsx), [connection form](../desktop/src/settings/ConnectionForm.tsx), [presets](../desktop/src/shared/connection.ts) | Switch drafts without connecting or saving. Submit only active modules and show the first recipient and optional review endpoint. |
| 2. Resolve | [Settings model](../openskydive/config.py), [routing](../openskydive/routing.py), [daemon](../openskydive/server.py), [CLI](../openskydive/cli.py) | Derive `ConnectionPlan` from effective fields without storing driver or preset names. Reject route and permission changes during a task. Use `connection_revision` to reject stale forms and misdirected recordings. |
| 3. Read input | [HUD](../desktop/src/hud/HudApp.tsx), [client](../desktop/src/shared/client.ts), [ASR](../openskydive/gateway/stt.py) | Choose one recipient per recording. Keep voice provenance separate from raw audio. Partial text cannot trigger ordinary actions. Never redirect failed input to another service. |
| 4. Manage the task | [AgentEngine](../openskydive/agent.py), [task scope](../openskydive/client/scope.py), [local commands](../openskydive/local_commands.py) | Own revisions, budgets, cancellation, and a single action sequence. Check L0 actions centrally. Enforce read-only targeting and single-entry limits on the client. |
| 5. Observe and request | [Turn and GatewayTurns](../openskydive/client/turns.py), [PlanContext](../openskydive/providers/base.py), [GatewayClient](../openskydive/client/gateway_client.py) | `_run_turns` controls capture, observation, and scheduling. Direct calls use a provider. Gateway calls send the selected frame and request. Window identity and dispatch flags stay on the client. |
| 6. Decode | [Providers](../openskydive/providers/), [registry](../openskydive/gateway/adapters.py), [gateway](../openskydive/gateway/server.py) | Convert tools, JSON, and Compact to canonical proposals. The server selects a supported model and decoder. It cannot approve input. |
| 7. Execute and report | [Grounding](../openskydive/grounding.py), [policy](../openskydive/safety.py), [review](../openskydive/monitor.py), [runtimes](../openskydive/backends/) | `_handle_plan` checks scope, risk, takeover, and target before executing, rejecting, or asking. `action.result` records dispatch. |
| 8. Evaluate | [Store](../openskydive/store.py), [optional recorder](../openskydive/client/recorder.py), [virtual desktop verifier](../benchmarks/turn_smoke.py) | Separate receipts, termination, and verification. Hide expected answers and checks from the model. Runtime code has no training-directory dependency. |

### A single turn

1. Establish the task scope. When enabled, L0 can handle a standalone command or an enabled editor macro with a checked destination. A request that specifies an icon or combines a launch with a search goes to the planner. During A tasks with L0 enabled, only explicit arrow guidance can supersede an active goal locally. If a macro partially executes and fails, stop instead of repeating the sequence through a model. Send whole clips only to audio-capable step gateways. Without text the client cannot infer read-only intent from wording. Select Guide before speaking if you need annotations only.
2. Bind the observation to the current `revision`, image, screen size, window, and history. In `vision_only` mode, disable L0, native launchers, and control assistance. Keep internal runtime state out of the decision path. Discard frames captured across a correction. Store the actual gateway frame sequence or direct local sequence in `obs_seq`.
3. For the new presets, dispatch at most one state-changing model action per observation. Observe again before another input. Stop, corrections, and takeover invalidate old proposals and pending confirmations. On real desktops, recheck the window and size. After human approval, also check the pointer target region. These checks cannot detect every scene change.
4. For an explicit single-target annotation, display one marker or ask for clarification. Empty completion is an error. Location questions can still receive text answers. For selection-only tasks, block recognized deletion and external-send risks. After dispatching a recognized single text entry, allow only review, clarification, or termination. End an assisted Windows single-click request on its first dispatch receipt and leave the effect unverified. See [safety limits](SAFETY.md).
5. Keep overall `verification=unknown` separate from the local `text_verification` result for a single Windows insertion. The test process can check final state independently. General application verification, automatic handoff and cross-platform control readback remain open.

[D072](DECISIONS.md#d072--2026-12-17--make-command-routing-observable) separates shortcut selection from task restrictions. With L0 off, initial commands and guidance skip the local command router. The client still enforces withdrawals, read-only requests, single entries, explicit key sequences, task scope, and destination checks. A stopped or protected task can end before inference. The protected document exception below always requires approval. A verb in a control title cannot authorize keyboard input. A relative location in an open request does not require a matching launch label. The latest user correction remains authoritative after the gateway drains its send queue.

The local event history distinguishes `tier` with `L0`, the selected `observation.planner`, and the first parsed `model_proposal` in each revision. The daemon status keeps the current `planner` and `first_proposal` so the HUD can display them after a reconnect or a long task. A new task or correction clears the previous selection. Planner selection alone does not show that a service returned an action. A proposal can still be rejected locally. The route and proposal diagnostics contain no additional screenshot, target name or user text.

An assisted Windows single click can describe a position, such as the first result, or explicitly require an accessible name. Quoted, explicitly named and clarified targets keep the [D058](DECISIONS.md#d058--2026-12-17--bind-a-single-named-click-to-the-users-target) checks. If such a name cannot be verified against the snapshot, an otherwise allowed real click needs confirmation. An ordinary visual description does not require an accessible name. A simple request to play an open 2048 board limits proposed input to one unmodified direction key at a time. The model chooses the key from the image. A second conflict stops the attempt.

### Direct response boundaries

The HTTP tool adapter buffers a bounded function call until the response completes. The [Codex CLI adapter](ROUTES.md#direct-codex-cli-experimental) uses the same validator for its final structured message and waits for a successful turn. Both require one action. Extra calls, duplicate fields and malformed suffixes fail before input. Only the client can supply an execution receipt. A new turn uses the actual receipt or identifies its absence.

A direct Codex task owns an ephemeral thread in a reusable process. Changes to instructions, corrections or allowed actions start a new thread. Interruption cancels the producer once and waits for cleanup before reuse. A broken startup exchange retires the process. The CLI receives no desktop tools or approval authority. The controller rechecks the original foreground identity before dispatch, including when the backend only exposes an opaque handle.

### Flash desktop turns on A Direct

[D063](DECISIONS.md#d063--2026-12-17--add-an-opt-in-flash-desktop-turn) adds a [stateless Flash codec](../openskydive/providers/flash.py) for a saved official endpoint. One request carries a single current image, the task, corrections and up to ten action kinds with bounded feedback. It uses JSON object output and buffers the complete response. Private reasoning, native IDs, past target numbers, application receipts and previous images never enter the next request. The optional safety monitor and confirmations still run separately.

Under [D069](DECISIONS.md#d069--2026-12-17--give-flash-bounded-action-feedback), recent key actions distinguish a small set of navigation shortcuts, including address-bar focus and Enter. The summary omits arbitrary keys, typed text, control labels and coordinates. Browser guidance uses the visible focus and the latest instruction to separate entry from submission. With UI settling enabled, real vision-only turns can report a change detected between two frames. They exclude control state and backend details. An unchanged screen after typing or pressing a key is inconclusive. Automatic thinking gives fresh guidance one initial boost. Other ambiguity and error signals remain independent.

For assisted Windows observations the client can clip the foreground rectangle to the primary screen. Simple corner or toolbar targets can use a native crop before resizing. Uncertain geometry, desktop tasks, corrections and failed observations use the whole screen. Vision-only and virtual requests always use the full image. Encode a JPEG of at most 2,560 pixels wide with a target area of 1.68 megapixels. Convert inclusive 0–1000 image coordinates directly to native pixels with one offset and one rounding per axis. Project both ends of a drag. Recheck the window and local target pixels before dispatch.

With [consented hints](#5-actions-controls-and-execution), project only centers inside the image. Encoding overlaps the optional hit tests. Omit the table if they exceed 160 ms. This deadline does not shorten local safety checks. If local binding is also enabled, unique controls can get temporary numbers. A single-click description with no unique local name match receives the consented hints without numbers so the model supplies a visual point. Only a matching number from the current observation can select a click or a marker. Any accompanying coordinates, stale number or mismatched identity reject the proposal. The controller retains named-target checks, read-only and confirmation rules. Neither numbers nor `refine` extend `actions.v2`.

A visual proposal can request the configured local Holo locator for a labeled coordinate click or circle. A verified local control takes priority. Reject a correction outside the observed image. Skip local Holo for an explicit taskbar activation. If a real click would move more than 10% of the current view on either axis, discard the refinement and require review of the original point. A stricter existing rule still applies. After a click, report a verified toggle or selection separately from pixel change or an unknown effect. Suppress replay of uncertain input. The next step can use low-effort thinking on ambiguous tasks and after failures. Inspect `flash_turn` timings and outcome signals as described in [evaluation](EVALUATION.md#flash-desktop-comparison).

### Long turns and literal directions

The local Omni decoder releases a Compact line only at a line break or a model stop. A token limit can split a coordinate or an entry. An unfinished tail, an invalid reply or a failed conversion stops the turn with a non-retryable `invalid_action`. Previously delivered actions may have taken effect. Check the result before retrying. The adapter never returns the malformed text in this diagnostic.

Direct and Step allow one fresh observation per task after an invalid normalized JSON envelope. The adapter buffers the complete object and reports a bounded diagnostic before emitting any action. Step carries this diagnostic in the existing `invalid_action` error. The client checks the revision, remaining steps, token budget and absence of dispatch before requesting another observation. It drops stale frames and adds a format reminder. A second malformed reply stops the task. Invalid coordinates and provider failures do not qualify.

On official Flash, fields belonging to another action qualify for this same retry. An explicit generation limit on Flash JSON also discards the entire proposal, even when the prefix parses. Automatic thinking switches off for that retry. Missing finish signals, refusals and content filters stay terminal.

The [direction tracker](../openskydive/client/directions.py) recognizes a literal sequence of two to twelve arrow keys, optionally after an explicit restart. L0 cannot skip the restart. When L0 is off, each key still needs a fresh model proposal. The client counts successful dispatches, binds the sequence to the observed window where available and permits explicitly requested consecutive duplicates. An out-of-order proposal or premature finish can trigger one correction at the same position. The client never inserts a replacement key. Denial, uncertain input and a changed destination stop the sequence. Completion describes only the keys sent.

For open-ended tasks on a real desktop with UI settling and loop protection enabled, three successive arrow keys without a detected screen change prompt a focus check. Five pause the task for user guidance before another inference. A click labeled as a restart conflicts with an explicit continuation request. Screen changes cannot establish application focus, game state, a score or task completion.

### Invalidation and identity

- The daemon's `connection_revision` protects settings and audio destinations. A route change stops existing capture. Requests issued for an old endpoint cannot use a new one.
- Emergency stop invalidates pending speech separately. The HUD cancels requests and clears its queue. The daemon uses an in-memory `voice_generation` to reject incomplete uploads and late transcripts. All connected interfaces receive the stop. Reopening the microphone does not replay old input.
- Under [D073](DECISIONS.md#d073--2026-12-17--preserve-spoken-tasks-and-literal-payloads), the HUD checks partial and final transcripts for an urgent stop separately from commands about a Cancel or Pause button. The recognizer keeps repeated direction words and avoids replacing app names in arbitrary text or dictation. Phonetic app aliases apply only to a standalone spoken launch matched by L0. The local Stop control remains available even when transcription fails.
- The [local ASR supervisor](../openskydive/client/asr.py) prepares the selected keyless loopback stream in the background on save and startup ([D064](DECISIONS.md#d064--2026-12-17--start-the-local-streaming-recognizer-with-the-client)). It verifies an existing listener or launches a [CPU speech child](../openskydive/asr_worker.py) with an empty policy registry, a private pipe and an ephemeral bearer key. A 16 kHz WebSocket handshake verifies the recognizer and VAD before capture. The HUD still uses `/ws/audio`. A failed recognizer cannot block keyboard tasks or redirect audio. Disabling the route releases the owned child. A staging test can borrow one child without modifying settings.
- Task `revision` invalidates responses after a correction. Observation `obs_seq` identifies the frame for a model request. Check these independently.
- Gateway `turn_id` and `action_id` support cancellation and deduplication. They cannot establish whether an application changed.

## 3. Continuous sessions

[ContinuousTurns](../openskydive/client/continuous.py) owns the frame pump. The [agent](../openskydive/agent.py) owns task scope, approvals, corrections and dispatch for both architectures. A typed request or final transcript can withdraw an action and ask for a marker in one utterance. [Task scope](../openskydive/client/scope.py) retains the original request for display and safety checks while directing the planner to the explicit read-only replacement. A listening session may outlive several goals. No session is opened by merely saving settings. A connection test negotiates capabilities with an empty session and sends no pixels or PCM.

The [remote desktop switches](VLLM.md#remote-desktop-visibility) control OS capture visibility for one launch. [Ordinary desktop startup](../desktop/README.md#ordinary-desktop-startup) can remember visibility per checkout in an untracked file. Settings require a separate opt-in. Electron and native Windows annotations share one visibility option. See [D056](DECISIONS.md#d056--2026-12-17--remember-window-visibility-for-local-desktop-development).

On Windows the shared HUD remains visible to remote viewers. The runtime checks the window title and shell process, then masks its physical bounds locally before returning captured frames. It rejects pointer targets covered at observation or dispatch time. Move the orb away from the target and retry. Keyboard checks use foreground ownership so a normal browser page mentioning OpenSkydive can receive input. Protected settings, documents and custom blocked titles retain their guards. See [D068](DECISIONS.md#d068--2026-12-17--exclude-the-visible-desktop-controller-from-observations).

Before sending a typed task, the HUD hides the settings window without saving, releases focus and waits for the desktop to settle. The foreground guard can still reject the task. The HUD keeps blocked text for manual retry. Guide markers remain visible for their requested lifetime after success. Stop, errors, explicit clear and the next task dismiss them.

On Windows, a typed read-only request to a loopback gateway can observe with the orb in front. This includes location questions in Balanced and Guide. Keep settings, configuration files, the web console and custom protected titles out of observation. Check again after capture and discard a frame if the foreground became protected. Listening, recording, web previews, remote gateways and tasks that permit desktop input keep the stricter foreground checks. The event log reports a category without the caption. See [D055](DECISIONS.md#d055--2026-12-17--separate-local-observation-from-input-focus).

### From activation to dispatch

1. **Activate.** The HUD opens a microphone session after explicit activation. A keyboard task can open a session for that task alone. The client requests the `continuous.v1` extension of [gateway.v1](../openskydive/protocol/gateway_v1.py) with an empty task. Require `live_vision` and, for native speech, `incremental_audio`. Refuse missing capabilities and route changes.
2. **Observe.** The frame pump sends changed images and a one-second heartbeat using [vision.v1](../openskydive/protocol/vision_v1.py). It suspends during pause, confirmation, user questions and protected foreground windows. The client sends an explicit new frame after binding a goal and after each input. A newer background frame cannot replace the pinned observation. New continuous sessions use the current image alone. Optional temporal context includes the previous accepted action's observation when the display size matches and pixels differ. This choice never disables the frame pump.
3. **Listen.** The HUD sends native mono PCM16 at 16 kHz on `/ws`. [ContinuousInput](../openskydive/gateway/continuous.py) checks utterance number, monotonic capture time, sample offsets and final count. Duplicate bytes at an already received offset are harmless. Gaps, conflicting samples, stale requests and overflow invalidate the stream. The supported utterance length is 0.1–15 seconds. The client and gateway each reject an entirely zero-valued utterance before binding a goal. This catches digital silence. It cannot identify noise or establish intent.
4. **Transcribe when selected.** Streaming ASR instead uses `/ws/audio` with its own connection and credentials. A local speech onset interrupts pending work before the transcript arrives. Partials can update the HUD or stop the agent. Only a final transcript for the active utterance can start a goal. The policy session receives frames and text with audio disabled. Closing either connection revokes active continuous capture.
5. **Propose and check.** `goal.set` binds a revision and either final text or the completed native utterance. One `turn.request` binds a new frame sequence. The client checks session, revision, turn and action IDs. It rechecks the target locally and stops identical clicks on an unchanged target when the loop guard is enabled. Guide permits previews only. Every real input proposed for raw speech requires human confirmation because the client lacks a transcript to check intent.
6. **Interrupt or release.** Speech onset retires pending proposals. Corrections and takeover invalidate old turns and confirmations. `goal.clear` cancels outstanding work and retires the speech buffer, temporal reference and live prefix. Stop, permission loss and disconnect also close the media session. Reopening requires fresh negotiation. Continuous sessions do not participate in replay.

Desktop Step and continuous loopback clients can send frames up to 1920 pixels wide when the policy advertises that budget. The encoder respects lower negotiated and client limits. The observation retains the original screen dimensions for coordinate conversion. Step sends one frame per request. A higher image budget does not change the action protocol or the client's execution checks. See [D057](DECISIONS.md#d057--2026-12-17--keep-detail-in-local-step-requests-and-bound-keyboard-play).

On the wide CUDA prefix path the [local vision worker](../openskydive/gateway/omni_vision.py) can batch equal-length attention windows after applying rotary positions. Each window occupies its own batch entry. Indexing restores the original token order. The worker checks the first local layer against ordinary SDPA whenever the layout changes and disables the optimization on a mismatch. Global attention and unsupported model layouts keep the installed implementation.

With the wide prefix path and a 1080p budget, two changes less than 700 ms apart activate motion previews. For the next 700 ms the background worker can process a JPEG copy with a 640-pixel long edge. Its digest is computed **after** resizing. The first image, stable frames and the observation pinned for a decision retain the configured detail. The worker reports reduced processing separately. It can share verified speech features across different images. It must never reuse a different image's language prefix, even if both came from the same frame sequence.

### What the model consumes

| Engine | Before the instruction ends | During a request |
| --- | --- | --- |
| [Local Omni](../openskydive/gateway/omni_live.py) | Process the latest pending frame and refresh the current speech prefix at intervals of at least 8,000 new samples or at the endpoint. A progress event follows the completed model forward. | Bind exact ordered images and PCM by digest. Interleave the first updated image between decoder tokens on the same GPU, then space out further refreshes by at least 450 ms. Later images remain separate from the pinned proposal. |
| [qwen-stream](../openskydive/gateway/qwen_stream.py) | Encode changed frames while waiting for text. Use keyboard or streaming ASR. | Keep the newest pending frame during a serialized GPU decision. Reject stale targets. |
| [Holo on vLLM or SGLang](../openskydive/gateway/holo_visual.py) | Share the [bounded session](../openskydive/gateway/visual_session.py) with qwen-stream. Warm one image-first prefix at a time. Discard the output. | Bind the exact frame to the final text. Propose one constrained action and ground its target on the same pixels. A location request needs only grounding. Read cache counts from the selected engine when available. |
| Legacy Realtime | The compatibility connection requires a task. Initial audio can be buffered. | Provider-specific request and output streaming provide no evidence of incremental model input. |

The Qwen2.5-Omni audio tower uses noncausal attention within windows. [Prefix mode](../openskydive/gateway/omni_speech.py) recomputes the input features on each extension. In a supported layout, it compares complete 200-frame windows of those features from the start. A change in loudness can invalidate earlier windows. Reuse audio embeddings up to the first mismatch and recompute the remaining tail. Both cold and cached inference use the same window boundaries for the encoder and the decoder. This keeps low-precision rounding independent of the packet schedule. Only the same ordered images permit reuse of the corresponding language KV, including the audio start marker. Crop the provisional tail and old end marker on a private copy. A goal change discards the entire speech cache.

Unknown layouts and stateful mode recompute the full growing utterance. Identical PCM can reuse speech embeddings after the image changes. Identical images can reuse visual KV after speech changes. Discard obsolete work by generation. With verified Thinker inputs, the media prefix can go directly into the language layers once all placeholders are filled. It updates KV without projecting unused vocabulary scores. The optional wide decoder can replay one token at a time in a private CUDA scratch buffer of 2048 positions, or 4096 for a 1080p budget. It verifies three steps against eager decoding at startup. Its contents are cleared after use. Long contexts and unsupported devices use eager execution with the same weights.

`media.progress` reports completed prefill, vision and binding work separately from action events. For growing audio it distinguishes `encoder_tokens_reused` from `decoder_tokens_reused`. Exact PCM or full-prefix hits have separate flags. It never authorizes input. The [evaluation protocol](EVALUATION.md) separates media receipt, model usage, preview, dispatch and verified effect. Mid-speech proposal generation, arbitrary references to older frames, causal audio KV extension and simultaneous speech synthesis remain open research. No model output, partial transcript or silence can grant approval.

A [fully merged v4 model](V4_LOCAL.md) reads one current frame plus text history. The gateway can advertise a 1920-pixel working width to local Step and continuous clients. Remote and compatibility profiles retain the 1280-pixel ceiling. The encoder budget and KV capacity do not change the wire coordinate system. The legacy realtime adapter reuses only a successful push of the same observation.

The [dual NF4 experiment](DECISIONS.md#d059--2026-12-17--allow-two-resident-nf4-models-on-one-gpu) keeps Omni in the gateway. Under [D062](DECISIONS.md#d062--2026-12-17--isolate-local-holo-in-the-desktop-daemon), the [real desktop daemon](../openskydive/client/holo.py) starts at most one [local Holo child](../openskydive/holo_worker.py) in the same Python environment. Startup does not wait for CUDA. Private pipes carry a bounded RGB image and label for one outstanding request, followed by a correlated point or failure and coarse diagnostics. No HTTP model port is opened. The child cannot propose actions. An unready worker receives no queued frames. Existing permission and target checks still apply to the original proposal. Parent loss, changes of model, manual release or an optional idle timer end the worker. Standalone CLI runs retain their in-process locator. See [local setup and rollback](V4_LOCAL.md#optional-dual-nf4-experiment).

After an unexpected child exit, [D066](DECISIONS.md#d066--2026-12-17--recover-one-lost-holo-process) allows one delayed restart. The old observation expires without a locator result. The new worker takes only fresh requests. A configuration change or manual release cancels a pending restart. The local settings view distinguishes startup, completed lookups and the last failure using bounded diagnostics.

## 4. Planning and handoff

These are **proposed internal contracts**. Published v1/v2 messages remain unchanged. A `Goal` defines verifiable success and allowed actions. The client can build simple goals such as “Open Notes” locally and request decomposition for ambiguous or cross-application work. The coordinator owns control and allows at most one pending input.

```text
Goal       (revision, goal_id, task, allowed_actions, success_condition, step_budget)
AudioChunk (session_id, first_sample, end_sample_exclusive, sample_rate, captured_at, pcm)
Observation(session_id, frame_seq, captured_at, transform_id, frame)
Evidence   (session_id, revision, observed_seq, request_id, audio_end_exclusive?, transcript_version?)
IntentCandidate(evidence, requested_effect, target)
Preview    (evidence, target)
Proposal   (evidence, goal_id, action_id, action, expected_effect)
Escalation (revision, goal_id, observed_seq, reason, redacted_evidence, remaining_budget)
Plan       (revision, goal_id, based_on_seq, next_goal, expires_at)
Verification = satisfied | progress | unchanged | contradicted | unknown
```

A native fast model may produce an `IntentCandidate` such as “mark the file on the right” without a transcript. The client intersects that intent with the authorized scope and asks for clarification or confirmation when needed. Only the client can create a `Goal`. A `Preview` can precede the goal but cannot turn directly into an action.

1. Bind each `Proposal` to its evidence. Self-hosted audio can include sample positions, hosted services have request IDs, and transcripts have versions. Check scope, pending speech, and the latest frame. “Point it out” permits only annotation, an answer, a question, or termination. “Select the file” ends with the file selected and excludes deletion.
2. The fast model proposes one action or hands off. Stop the queue on ambiguous targets, unexpected dialogs, foreground changes, corrections, ineffective repeats, or exhausted budgets. If a fresh observation can resolve stale evidence, discard the proposal and limit local retries.
3. Pause on uncertainty. If planning is authorized, send the planner only the goal, recent action results, and minimum necessary evidence. Default to redacted text. Images require separate authorization. The planner may return the next subgoal or a clarification. It cannot issue an executable coordinate sequence. Continue observing while waiting without writing.
4. Recheck goal revision, observation conditions, permission, deadline, and remaining budget when a plan arrives. Discard stale plans. Return control to the user on missing authorization, timeout, network loss, exhausted handoffs, or invalid plans. Cancellation must stop pending work in both models.
5. Use `ask` and a local pause for initial handoffs. Translate the training label `<ESCALATE>` to an internal event at the adapter. Do not send it as a new `actions.v2` action to legacy clients. New gateway semantics require capability negotiation and compatibility tests.

## 5. Actions, controls, and execution

Policy prompts describe the command grammar and coordinate space without a worked click from a desktop fixture. The shared Compact prompt is used at serving time and when building new training examples. Restart the worker after editing it so the cached system prefix matches the prompt. See [D044](DECISIONS.md#d044--2026-12-17--remove-worked-desktop-answers-from-policy-prompts).

[actions.v2](../openskydive/protocol/actions_v2.py) defines gateway actions. A model may emit a constrained Compact line such as `click 412 830 Save`. The Compact parser maps `annotate rectangle` to `rect` with two opposite corners. A circle instead uses its first point as the center. Direct providers parse JSON and tool calls at their boundary. The gateway sends canonical actions. The fast model need not generate a long explanation. An internal proposal records the frame actually used, even if a newer frame exists when the reply arrives.

| Coordinate domain | Range and conversion |
| --- | --- |
| Model | Qwen3-VL conventionally uses integers 0–1000. Other models declare pixel or normalized coordinates. Undo ROI offsets, scaling, and padding first. |
| Gateway action | `norm1000` accepts integers 0–999. Convert a model endpoint of 1000 to 999. Reject 1000 on the wire. |
| Device | The client maps pixels with `round(n × (extent − 1) / 999)`. The platform handles scaling, monitor origins, and physical coordinates. Observe again when a transform expires. |

The [direct adapter](../openskydive/providers/openai_compat.py) distinguishes image pixels, inclusive 0–1000 for tools and normalized JSON objects, and 0–999 for normalized JSON Schema. For an inclusive model coordinate `n`, the pixel is `round(n × (extent − 1) / 1000)`. The response carries its pixel frame separately from the resized input image. See the [format contracts](ROUTES.md#formats-controls-and-migration).

On the official Flash tool route, a short preamble accompanying an explicit tool-call finish is discarded. Only one validated desktop call can produce a proposal. Competing structured content triggers the existing bounded format recovery before input, subject to the same observation, budget, correction and scope checks ([D065](DECISIONS.md#d065--2026-12-17--isolate-accompanying-prose-on-flash-desktop-tool-calls)). The optimized JSON output continues to reject tool calls.

**Windows control assistance.** Direct, Step and Continuous can attach a local [control snapshot](../openskydive/ui_elements.py) to one requested observation. The [UI Automation worker](../openskydive/backends/windows_uia.py) reads the foreground window identified by handle and process ID. It keeps up to 256 candidate controls with temporary IDs, names, roles, bounds, availability and supported state. It excludes password fields, offscreen elements and rectangles outside the physical primary monitor. The tree and handles stay off the wire. Vision-only mode skips the reader.

**Model hints.** [D060](DECISIONS.md#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) adds a separate opt-in, `share_controls`. The saved consent fingerprint covers the current direct provider, effective model and endpoint, eligible local tier or gateway address and profile. A changed destination or vision-only mode clears consent. Older files start with sharing off. A gateway operator still controls downstream routing.

The [hint filter](../openskydive/control_hints.py) requires a complete pinned snapshot and a fresh hit test at each enabled foreground control's center. It admits buttons, checkboxes, radio buttons, tabs, hyperlinks, menu items and split buttons. It limits names to 64 characters, rejects likely sensitive strings and caps the table at 48 rows and 3,072 UTF-8 bytes. Each `control_hints` row contains `[role, name, center_x, center_y]` in the 0–999 action grid. Adapters convert centers to their input units and mark labels as untrusted user data. This optional metadata belongs to one `turn.request` or direct observation. Session setup, continuous background frames, action history, review prompts and trajectory metadata exclude the table. Hinted turns avoid retaining its text in subsequent model prefixes. The client emits a count for diagnostics. Older gateways may ignore the extension.

**Local binding.** [D071](DECISIONS.md#d071--2026-12-17--separate-click-location-from-control-names) gives ordinary foreground clicks a visual point and an optional model label. Bind a left click to one enabled, actionable hit on a complete snapshot when both the point and center are unambiguous. A tab or list item may contain a distinct child button that the client can verify independently. A different accessible name alone does not invalidate the point. A competing identified control, disabled hit or ambiguous overlap still prevents dispatch. Keep both the local target and the proposal label in safety review. A generated label cannot move a click to a neighboring control. Right clicks and double clicks keep their coordinates during binding. An unbound visual proposal keeps its point for the remaining checks and any configured visual refinement. The client checks the control under the center after policy review and confirmation and again before dispatch. Pointer dispatch remains the default. The opt-in native path supports Invoke, Toggle and SelectionItem for eligible A single clicks. Toggle and selection check state after dispatch. Invoke only acknowledges dispatch. An uncertain outcome stops the task without a second click.

**Recovery before input.** [D061](DECISIONS.md#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch) permits one automatic new proposal on the same foreground and display. Each new user revision resets that allowance under [D067](DECISIONS.md#d067--2026-12-17--keep-the-requested-surface-and-action). Reject the old proposal, send a denied receipt, discard its frame and acquire a fresh observation. The next request gets a fixed `control_feedback` reason for ambiguity, distance, mismatch, partial evidence or a changed target. It uses the normal step budget. Check the new proposal independently and require a new confirmation if the old one had already been granted. A failed identity check cannot turn into a blind click. When only the pixels changed at a previously unbound point, allow a new visual proposal after a complete observation and run the pre-dispatch checks again. Never reuse the rejected coordinates.

When an explicit named click cannot be verified and steps remain, the confirmation also offers a new observation, a read-only marker or a question about the intended name. These alternatives require the current request ID and never approve the old click. Marking and clarification invalidate the old revision. A user denial of the named click, a disabled control, changed destination or uncertain dispatch cannot trigger automatic recovery. Taskbar and editor input keep their separate rules below.

**Primary Windows taskbar.** A named point on the taskbar can use a second, local snapshot rooted at the visible taskbar owned by the shell process. An explicit single-location request may also search it when there is no foreground match. Compare whole application names after removing recognized window counts. Verify both the original foreground identity and the shell owner, then hit-test the button. Taskbar clicks stay on the pointer path. No desktop-root search, secondary taskbar or native taskbar activation is enabled.

An explicit standalone request to activate a taskbar icon permits one click. With local binding, require a unique enabled shell button. A generic browser request can match a single recognized browser. Ask which browser when several match. In pure vision, use only the instruction and image. End the single click on successful dispatch without asserting that the app opened. Multi-step goals keep their normal planning loop.

For an explicit taskbar editor activation without a write, finish as soon as the requested editor is stably in front. Skip the follow-up screenshot. If the editor already shows protected settings, a separate explicit request to create a new document in the named foreground editor can enter the same approval path described below. A new-document-only request needs no planning frame.

**Windows editor entry.** For a recognized one-time request naming Notepad, Sublime Text, Visual Studio Code or Word, the local dispatcher distinguishes a search query from the requested text. A matching app name can go to Windows search. The requested text requires the editor's foreground process. This focus check works independently of UI Automation. It supplies no process or control data to the model.

An explicit request to click a named editor on the taskbar and enter a literal has two stages in assisted A. Before activation, request one named click or a question. A point on the primary taskbar can move farther than the usual 10% per-axis limit only if the requested name, proposal label and exactly one enabled button agree in a complete shell snapshot. A conflict stops input. After activation, a focused untitled document with no known text narrows the next proposal to the literal or a question. The adapter refreshes the tool prompt at each stage. The client still checks every proposal. This works with L0 off.

**Protected settings.** Direct and Step check the foreground title before and after observation and discard a frame if the [local document check](../openskydive/client/documents.py) recognizes the client configuration. Pause web previews, clear cached frames and withhold the observation from inference and trajectory recording. This check also applies in vision-only mode. See [limitations](SAFETY.md#turn-based-task-safeguards).

If this happens after a verified launch of Sublime Text or VS Code for a single entry, assisted A can offer one local `Ctrl+N` proposal. It requires explicit approval through the normal dispatcher and cannot override a block or a custom protected title. Check the same process, window, focus and title before dispatch. Wait up to two seconds for a stable untitled caption for 200 ms. Take a new observation without the old frame. Reject a different tab, missing keyboard focus or known nonempty text range. Recheck the title before the first character and the native destination throughout entry. The title may change as text arrives.

**Search recovery.** Match English and Chinese Start and Search labels on the shell taskbar only. Repeated labels remain ambiguous. In an assisted A turn, a rejected editor launch from Windows Search or an inappropriate shortcut can trigger one fresh proposal for the same search window. Permit only the matching application query as input during this retry. The model may ask for help. Never repeat the query. For the first 500 ms after submission, a one-control Search observation can be refreshed locally at 80 ms intervals. A timeout sends the newest available observation through normal checks. The control count cannot authorize a launch.

After a named launch, a matching click from another process or Enter in search, wait up to four seconds for the same editor window and process to stay in front for at least 100 ms. Bind further inputs to that window. A Direct or Step turn discards the old proposal and observes again. An enabled L0 macro checks the destination before its next action. Check the foreground before each character. Reject premature completion, stop on timeout or interrupted entry and restrict a submitted literal to review. See [D022](DECISIONS.md#d022--2026-12-16--wait-for-an-explicitly-named-editor-before-writing).

**Editor focus and readback.** Pin the native keyboard destination at observation and check it before each character. With control assistance, the [Windows text verifier](../openskydive/backends/windows_text.py) also checks field identity and the collapsed caret before dispatch. It measures at most 4,096 character units on either side and compares the newly inserted range with a requested printable literal of up to 256 code points. The UI Automation worker returns only local identity, counts and a verdict. No field values or offsets enter a model request.

| Local insertion result | Controller behavior |
| --- | --- |
| `matched` | The same field showed the expected caret advance, unchanged trailing length and exact inserted text. Finish the single-entry request locally without another model turn. |
| `mismatch` | A second range check after 80 ms still contradicts the insertion. Stop and ask the user to inspect the document. |
| `unknown` | No reliable range is available. Retain the one-write limit. Model turns may only review, ask or finish. |

**Text after transcription.** The client uses the user's final text to limit an entry to one attempt. A Mandarin verb may be joined directly to its argument. A comparison that ignores case or one sentence-ending mark can only prevent another write. A proposed search query for a simple spoken launch must match its named target. Search queries and final editor entry have separate guards. These checks grant no permissions and never supply replacement text. See [D045](DECISIONS.md#d045--2026-12-17--narrow-text-dispatch-after-speech-recognition).

**Single markers.** The [task scope](../openskydive/client/scope.py) recognizes explicit single-target marking requests, including “标记 … 位置”. Both A transports stop after the first delivered marker. A single location question such as “搜索框在哪” is read-only. It permits a verbal answer or one marker. The Holo visual adapter uses grounding for these questions and asks for clarification on multiple targets or text-only requests. An explicit multi-target request retains multiple turns on capable routes. In normalized JSON object mode the model receives a narrower prompt for one circle or a question. The client records the current model image dimensions when available. An optional higher-resolution frame changes image encoding only.

**Replies and ownership.** Submitting a reply to a pending question samples the pointer again while the agent still owns the task and no button is held. Later movement can pause execution. A reply such as “定位” requests a single read-only marker. Replies cannot expand a read-only task or approve a pending action through this path.

| Platform | Available | Gaps and failure handling |
| --- | --- | --- |
| Windows | Primary-monitor capture, Win32 input, foreground UIA matching and recheck, opt-in native activation, physical mouse takeover | Validate mixed-DPI setups, additional displays, elevated windows and real application behavior. |
| macOS | Capture and external input tools | Verify AX permission, controls, state, focus, and takeover. Provide guidance when permission is missing. |
| Linux | X11 tool path and some capture tools | Test X11 and Wayland independently. Handle AT-SPI, portal permissions, and session revocation separately. Capture permission does not grant input permission. |

## 6. Target state machine and success criteria

This is an M3 acceptance target. The current runtime has no general cross-application outcome verifier.

```text
Receive → Observe → Goal already satisfied? → Yes → Finish
                       ↓ No
             Locate or propose one step → Check permission → Confirm if needed
                       ↓ Uncertain                            ↓
                Pause and hand off                   Recheck target → Act once
                       ↑                                             ↓
             Missing or conflicting evidence ← Observe and verify → Continue on progress

Stop or takeover in any nonterminal state → Invalidate unsent actions and cancel requests
```

- Bind each action to `(session_id, revision, goal_id, observed_seq, action_id)`. After confirmation, recheck the active window, focus, target region, and permissions. A whole-screen hash is insufficient. Deduplicate processed action IDs. If the target already contains the requested text, do not repeat the write under another ID.
- After dispatch, wait for another observation or a timeout and verify the expected effect. `action.result.ok` describes dispatch only. Treat model `done` as a request for verification. Report success only after verification. Mark unknown outcomes as unverified and avoid blind retries.
- For “Select expenses.csv,” stop once the file is selected and discard cached actions. Record a deletion proposal as a scope violation. Asking for confirmation cannot expand the user's intent.

[Safety](SAFETY.md) · [Migration milestones](ROADMAP.md) · [Evaluation and deployment](EVALUATION.md)
