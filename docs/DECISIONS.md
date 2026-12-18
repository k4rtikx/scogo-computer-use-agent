# Architecture decision log

The initial design used revision `b19c86d` as its reference. Consult the [route inventory](ROUTES.md) and tests for implemented capabilities. Keep decision IDs stable. Append new decisions and link each superseded decision to its replacement.

## D001 — 2026-12-16 — Establish a visual execution baseline

**Accepted.** Target a single user on a 12 GB GPU and small teams sharing a service. The reference path is client → gateway → SGLang with Qwen3-VL-4B-Instruct-FP8, constrained Compact output, normalized model coordinates, and `kv_mode=single`. Start with text and make local SenseVoice optional. Personal and team deployments share the task contract. This baseline defines a regression target without changing defaults in existing settings.

- **Evidence.** The [4070 results](../training/results/sglang_qwen3vl_benchmark_summary.json) can be replayed. Lower resolution hurt accuracy. The 4B model's single-step latency makes it a useful starting point. Older 3B training runs do not establish performance in real software.
- **Trade-offs.** The first reproducible setup requires NVIDIA hardware and Linux or WSL2. Evaluate vLLM, qwen-stream, Omni, and llama.cpp with the same model or an explicit control. macOS, Linux, and Windows clients can share a remote service.
- **Migration and rollback.** Pin the [launch commands](../QUICKSTART.md) and preserve saved configurations. If a new preset misses acceptance criteria, restore the last validated parameters and adapter without changing the action protocol.

## D002 — 2026-12-16 — One executor and two independently testable model roles

**Design accepted, implementation pending.** The fast model proposes a step or requests handoff. An optional slower planner proposes subgoals under constraints. The planner can be disabled entirely. Return control to the user when permission, connectivity, or a timely response is unavailable. A language model can process authorized text summaries but cannot locate targets without evidence. Neither model controls the desktop directly.

- **Evidence.** Observed failures include poor localization, incorrect action intent, repeated input, and actions beyond a completed goal. Replacing a model or adding retries alone cannot address all four.
- **Trade-offs.** Handoff adds delay and data exposure. Start with local pauses and user clarification, then add asynchronous planning on demand. Defer concurrent model control and continuous video uploads.
- **Migration and rollback.** Keep a single client dispatch path. Disabling planning cancels pending plans while retaining authorized local steps, manual takeover, and all input checks.

## D003 — 2026-12-16 — Separate media, model, and action protocols

**Accepted for incremental migration.** Retain WebSocket gateway.v1, vision.v1, and actions.v2. Keep Compact, JSON, and UI-TARS in adapters. Represent voice provenance separately from native audio requirements. Maintain a vision-only control group. Native controls require explicit permission.

- **Evidence.** Transport, confirmation, and action conversion are already testable. Current costs include endpoint waits, incorrect actions, repeated vision computation, and tail latency. The evidence does not justify replacing the transport first.
- **Trade-offs.** JPEG can strain remote bandwidth. Measure bandwidth, packet loss, frame age, and P95 before starting WebRTC work. Each engine determines its own sliding-window, visual pre-encoding, and prefix caching capabilities.
- **Migration and rollback.** Introduce versioned task and handoff state internally first. Negotiate new wire fields. Pause if an older client cannot enforce safety semantics and retain a compatible rollback build.

## D004 — 2026-12-16 — Review changes and distinguish evidence

**Accepted for evidence reporting.** Label scripted tests, model runs on virtual desktops, real application trials, and performance estimates separately. Remove older demonstrations from product guides when they lack verifiable model traces. Preserve historical material and copyright information.

**Historical context.** Early development isolated experimental changes and reviewed fixes individually to avoid coupling UI, engine, and product decisions. This required manual review. That initial workflow does not prescribe how contributors organize repositories, review pull requests, or publish changes.

## D005 — 2026-12-16 — Investigate native audio streaming early

**Experiment pending validation.** D006 supersedes the original requirement to deliver native streaming first for every fast model. This experiment extends D001 and D003 and retains the 4B baseline and D002's single executor. Start an audiovisual session when the user enables and authorizes input. Test whether the fast model can consume audio and frames incrementally and propose or withdraw candidates before speech ends. The client separately controls dispatch. Validate models and sample formats before scaling fine-tuning.

- **Evidence.** The [public description of Skydive](https://openai.com/zh-Hans-CN/index/meet-skydive/) describes audio tokens entering the model directly and frames arriving during actions. Ordinary [HUD](../desktop/src/hud/HudApp.tsx) commands wait for final text. [Local vLLM](../openskydive/gateway/local_realtime.py) takes a WAV snapshot when a request starts. [Training samples](../training/omni_common.py) provide one complete target output. None demonstrates decisions during speech.
- **Trade-offs.** Continuous encoding consumes memory and compute. Interruptions, corrections, and old responses can race. Compare full transcription, incremental ASR precomputation, and native incremental audio prefill on one GPU. Transcription can improve short commands without proving direct audio consumption. Omni weights, shorter silence thresholds, or streamed output alone cannot establish that capability.
- **Migration and privacy.** Start with authorized playback at existing adapter boundaries. Keep the experiment off by default. Obtain separate permission for capture, transmission to a specified service, recording, and training. Negotiate new semantics. Legacy `audio` indicates only that audio is accepted. Preserve defaults, the training base, and `actions.v2`.
- **Acceptance and rollback.** Follow the [evaluation protocol](EVALUATION.md) to demonstrate multiple model updates, correct proposals, and corrections before the utterance ends. Measure mistakes, memory, and latency. Retain experimental status while any item is unverified. On shutdown, invalidate proposals and clear session caches. Let users explicitly choose text or authorized transcription without redirecting audio.

## D006 — 2026-12-16 — Deliver existing APIs and validate native streaming independently

**Design accepted for phased implementation.** This supersedes D005's requirement for native incremental audio prefill before the first release. The client owns the session. Turn requests and persistent subscriptions share input revisions, candidates, cancellation, goals, actions, and verification. Keep D001's local vision baseline. Support existing APIs without changing the default provider or requiring training or a paid service.

- **Evidence.** [OpenSky](https://github.com/saadkamal/opensky/blob/dd3f6e28a15141ea49fd544255ef09bbaa83e0ed/app/speech.js#L108-L126) can transcribe during pauses. [Freefall](https://github.com/walidboulanouar/freefall/blob/e369e3ecf6733df6e6de389d2050f487c8f361cf/README.md#live-mode-preview) describes continuous audiovisual input as a preview. OpenSkydive already supports file transcription, streaming recognition, vision HTTP, and realtime connections. Treating `source=voice` as a raw audio requirement previously blocked transcripts from using standard vision APIs.
- **Trade-offs.** Start with final transcripts and on-demand screenshots. Next validate incremental transcript previews, direct Realtime proposals, and on-demand grounding. If the service hides internal progress, mark it unknown and measure observable outputs. Apply D005 to self-hosted streaming. Share one task loop without forcing persistent connections to return full text first.
- **Migration and privacy.** Choose one recipient per utterance. During transcription the HUD must not also send PCM to a model. Legacy realtime settings enable native audio only when the gateway explicitly reports that transcription is off. D007 adds a separate native preset. Prompt for an explicit choice when automatic routing is ambiguous. Preserve the destination on failure, legacy turn messages, and `actions.v2`.
- **Acceptance and rollback.** Cover recording → transcript → vision request, transcript → image-and-text realtime session, raw audio, and rejection. Switching backends must never duplicate an action. With realtime disabled, retain explicit text or authorized transcription, local stop, and upload restrictions.

## D007 — 2026-12-16 — Compose presets from existing modules

**Accepted.** Offer Direct API, Step gateway, and Realtime presets. Keep other combinations in advanced settings. Expand a preset into connection fields and recognize it on load from the effective values. Avoid a second, conflicting preset name. Keep keyboard input available. D006's baseline and experiments remain independent.

- **Evidence and trade-offs.** Existing routes include `step` and `native-realtime`. The latter selects services that support the requested profile. Ordinary `realtime` can still select a turn-based model. Presets for every combination of model, format, and cache would duplicate configuration and tests.
- **Migration and privacy.** Display the first recipient and media types before saving. Realtime sends microphone input only through the selected gateway's native channel and bypasses stored transcription services. The operator discloses downstream providers. Preserve safety, automatic approval, recording, and independent STT preferences. Never carry a key to a changed address. Keep the saved profile unless `--profile` is explicit.
- **Acceptance and rollback.** Test switching, saving and reloading, single-recipient audio, missing capabilities, and legacy settings. Restore and save the previous configuration to roll back. Re-enter credentials when endpoints change. Assess initial native buffering and real-service support separately.

## D008 — 2026-12-16 — Deliver A first and validate B separately

**Accepted.** Refine D006 and D007 around a shared desktop controller. Both A paths share observations, budgets, corrections, L0, action review, and feedback. B selects the native realtime gateway. The compatibility implementation still starts per task. Test per-turn audio and incremental understanding independently. Retain D001's vision baseline.

- **Evidence and trade-offs.** Separate loops for direct and gateway requests applied corrections and takeover in different orders. Replace them with one scheduler and two transport adapters. Retain streaming output and legacy interfaces. Continuous sessions require independent input and event lifecycles. Earlier packet delivery alone is insufficient.
- **Configuration and privacy.** Choose A or B first. Configure the preset and available modules on one page. Derive architecture, preset, and effective audio path from active fields. A transcription URL alone cannot express disabled input, retained independent credentials while using gateway ASR, or whole-clip input. Add `voice_input` for A with `auto` for older settings. B shows that A's transcription path is bypassed. Switching drafts does not capture, test, or save. Isolate credentials by address. Stop on transcription or native audio rejection.
- **Actions and evidence.** Require fresh observations in vision-only mode. Bind each turn proposal to the instruction revision and observation number. Stop, correction, and takeover invalidate proposals. Guide allows only an annotation for pointer movement. Record termination and verified success separately. Retain gateway.v1, vision.v1, and actions.v2.
- **Migration and rollback.** Label legacy gateway profiles, preserve keyboard input, and check the first recipient and errors after reloading. Before downgrading, disable the microphone, restore compatible transcription settings, remove unused independent addresses and keys, and back up the local configuration privately. The step gateway supports a keyboard-only, vision-only Guide configuration.

## D009 — 2026-12-16 — Route console and desktop audio consistently

**Accepted.** Extends D008. The former console could start browser speech recognition and PCM uploads simultaneously. Saving the form could also reset native mode to auto. Both behaviors could change the approved destination.

- Read the active driver and recipient from the daemon. A calls the shared transcription or clip endpoint only when the user submits a recording. Discard input on cancellation, disconnect, or a configuration change. B retains configuration and keyboard control in the console. Test native speech in the desktop HUD. Remove browser-vendor recognition and its interim captions.
- Preserve legacy profiles. Choose the recipient explicitly for new settings, retain saved keys with their endpoints, and omit inactive fields. Test legacy reload, incorrect destinations, and mid-recording changes. If an endpoint is incompatible, close the microphone and type instead of redirecting the recording.

## D010 — 2026-12-16 — Protect targets and takeover during turns

**Accepted.** A compound local command may complete its first step before failing. Sending the complete command to a model could repeat the input. A button can also change within the same window while the user considers a confirmation.

- A failed initial L0 application lookup can use the selected vision path. Stop after a write or uncertain effect. Observe again after an explicit correction. A correction sent before takeover cannot restore control.
- Check instruction revision, screen size, available foreground window identity, and takeover state before dispatch. For pointer actions on a real desktop, recheck the target region locally after human approval. Discard the observation on material change. Keep this additional capture off the network and disk. Dynamic controls may cause false rejections. Return to read-only guidance on failure.
- Use connection revisions to reject stale forms and unfinished transcriptions. Block session-level permission and inference changes during tasks. Keep emergency stop available. Test on virtual desktops with delayed responses, window changes, and corrections. Stop the task and restore Guide before rollback.

## D011 — 2026-12-16 — Set read-only scope and model destinations before inference

**Accepted.** A request to point out a location could still cause a click under Balanced. Legacy automatic L2 routing could retry a self-hosted request on another model. Disabling control assistance could leave labels attached to observations.

- Restrict explicit requests for annotations, locations, or no action to read-only behavior. Corrections may tighten the active task. Inform the model before inference and downgrade unauthorized input to annotation at dispatch. Recognition covers explicit wording and may miss languages, paraphrases, or untranscribed speech. Choose Guide when read-only behavior is required. Withhold control lists when assistance is off. Vision-only mode restricts additional fields.
- Pin the first compatible service for standard step requests. Keep explicitly selected legacy routing with visible trade-offs. Show existing L2, grounding, and review services for direct connections. Allow the specified primary vision API to run alone. Keep B independent.
- Test read-only behavior, narrower corrections, disabled assistance, gateway rejection, and reload. End and restate a misclassified task. Restore legacy tiers explicitly through compatibility settings.

## D012 — 2026-12-16 — Define coordinates and structured output for direct vision APIs

**Accepted.** On a 1280×800 virtual desktop, Qwen3-VL-4B returned a point outside the Files icon in plain JSON. The next response failed to parse. The tool path could also scale already converted 4K coordinates a second time. One failure cannot identify a model's coordinate system.

- Preserve existing tools and pixel JSON. Offer an explicit single-action JSON Schema with integer coordinates 0–999 on supported endpoints. Do not infer support from model or service names. Older configurations retain pixel JSON. Stop on rejected or invalid structured output without guessing another unit. Map normalized results to the parser's expected dimensions first.
- Tool coordinates 0–1000 belong at the provider boundary. The gateway still accepts only 0–999 in actions.v2. Cover resized 4K images, bounds, invalid input and JSON, rejection, and real-model trials on a virtual desktop. Roll back to plain output or the step gateway.

## D013 — 2026-12-16 — End after delivering one requested annotation

**Accepted.** The local 4B model repeatedly drew the same marker until the virtual task exhausted its budget. For an explicit single-target request, end after displaying the first candidate and report that it was shown. Verify location independently. Preserve existing behavior for multiple targets, subsequent steps, and general Guide use. Users can repeat a missed location request. Keep read-only safeguards during rollback. Test marker counts, corrections, absence of input, and independent location checks.

## D014 — 2026-12-16 — Require a marker for an explicit single-target annotation

**Accepted.** Extends D013. The offline direct 4B model returned `done` without drawing the requested marker. Independent verification failed. Require one annotation or a question. If a compatible endpoint still reports empty completion, report the missing marker and stop. Narrow decoder choices on supporting endpoints. Exclude general location questions, multiple targets, and follow-up steps from the single-marker rule.

- **Trade-offs and rollback.** Natural-language detection can miss or misclassify requests. Keep Guide and local read-only protection. Retry with an explicit question if necessary. Retain the missing-marker check even if model-side constraints are removed. Test empty completion, ordinary questions, one marker, multiple targets, and corrections on both A paths.

## D015 — 2026-12-16 — Restrict one-time typing and selection-only requests

**Accepted.** With the same six-step budget, both routes typed a Chinese phrase five times. The gateway model also proposed two high-risk clicks after selecting the requested file. The test harness rejected both. An image change alone cannot justify another write.

- **Scope.** Extract termination conditions only from explicit single-entry commands. After dispatching matching text, permit only observation, termination, or clarification. Missing UI feedback does not authorize a repeat. Block recognized deletion, external sending, and other out-of-scope operations on selection-only tasks. Never request confirmation to expand that task. Coordinates, labels, and control information cannot independently establish success.
- **Trade-offs and rollback.** Exclude multi-target, batch, and follow-up instructions from single-entry recognition. Language coverage is incomplete. Stop and start a separate task on misclassification. Reuse existing protocol metadata. Model-side constraints can be removed independently of client safeguards. Verify actual completion separately. Retain tests for multi-step failures, rejection, corrections, empty completion, and rollback.

## D016 — 2026-12-16 — Cancel pending speech on stop

**Accepted.** A second utterance can queue while the first is being transcribed. Ignoring the first result alone could allow the queued command to execute after an emergency stop. A separate clip upload could also finish after a stop.

- **Scope.** Close capture on stop and discard queued recordings, unbound PCM, and late transcripts even without an active task. Notify all interfaces through voice state independently of settings revisions. Require explicit microphone reactivation. Normal microphone closure can still submit the last utterance. Independent Whisper uses its own credentials. Explicit sharing reuses the vision key. Preserve legacy same-address compatibility.
- **Trade-offs and rollback.** Reopening the microphone adds a manual step. Uploaded bytes and dispatched inputs cannot be recalled. Older clients cannot guarantee that local queues are cleared. Disable speech and use keyboard input before downgrading. Test delayed transcripts, interrupted uploads, stopping from another interface, microphone reopening, and independent credentials.

## D017 — 2026-12-16 — Make the coordinate contract explicit on every direct turn

Extended by [D063](#d063--2026-12-17--add-an-opt-in-flash-desktop-turn).

**Accepted.** A 4K desktop can produce a resized JPEG. A normalized tool response was rounded through the smaller image. JSON returned as tool message content could instead be interpreted as pixels. Those mistakes have different magnitudes. An action receipt alone cannot identify what the model meant.

- Keep pixel JSON, tools, and the existing 0–999 JSON Schema option. Add an explicit JSON object option for endpoints supporting [JSON output](https://api-docs.deepseek.com/guides/json_mode/) without JSON Schema. This option and tool calls use inclusive 0–1000 model coordinates. Convert them directly to the consumer's pixel frame. Never guess units from magnitudes. Reject malformed normalized positions. Keep actions.v2 unchanged.
- Disable thinking for tools and normalized JSON objects on the official DeepSeek Flash endpoint. This avoids storing or reconstructing private reasoning to satisfy its [tool history contract](https://api-docs.deepseek.com/guides/thinking_mode/). Other providers retain their request settings. Check raw JSON, tool arguments, retries, exact edges, and non-square frames. Existing configuration remains readable. Select pixel JSON before reverting to older clients.

## D018 — 2026-12-16 — Bind Windows control assistance to one foreground observation

Extended by [D060](#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) and [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch).

**Accepted.** The optional Windows reader was missing in the tested environment. It cached results by time across foreground changes, could walk the desktop root, and could not verify a target before dispatch. A title alone cannot distinguish two windows with identical text.

- Use Windows UI Automation through a Windows-only dependency. Limit reads to the observed foreground window in assisted mode. Keep the tree, runtime IDs and pattern handles local. Use visible, enabled controls with an unambiguous label, verify identity and bounds again before acting, and stop on conflicting evidence. A partial or unavailable tree cannot authorize native operations. Keep the existing safety review, confirmation, cancellation, and takeover guards.
- Control-assisted pointing and native activation have different effects. Existing assisted configurations keep pointer dispatch. A separate, default-off option allows a verified single left click to use a matching Invoke, Toggle, or SelectionItem pattern. Never repeat an uncertain native call with a mouse click. Read back supported state and report uncertainty separately from task completion. Guide, read-only requests and vision-only mode cannot use native activation.
- The Windows capture and execution target remains the physical primary monitor. Never treat a secondary display as the primary. Refresh dimensions after display changes. Test DPI, duplicate labels, changed targets, missing providers, and cancellation. For rollback disable native activation first, then switch off control assistance. Existing clients can continue to use the same action protocol.

## D019 — 2026-12-16 — Resolve Windows taskbar targets independently of the foreground

See [D067](#d067--2026-12-17--keep-the-requested-surface-and-action) for localized names and single-click scope.

See [D060](#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) for the separate foreground option. Taskbar lookup remains local.

**Accepted.** This extends D018's foreground-only limit. In a real Guide trial a single request to mark a location produced twelve different circles. With assistance enabled, the foreground exposed dozens of controls but no taskbar match. The primary Windows taskbar has its own window. Treat explicit single-marker wording as read-only and finish after the first delivered marker.

- On A, a named point proposal may use a targeted read of the visible primary shell taskbar when control assistance is enabled. Require the shell process, the same foreground, a unique matching application button and a fresh hit test. Never enumerate the desktop root. Keep names, window handles and control IDs local. Restrict taskbar correction to a point annotation or a nearby click. Taskbar controls never use native activation.
- This adds a bounded local lookup. Blindly snapping to the nearest icon can select another application. Keep duplicate, obscured and stale matches from dispatching. Vision-only mode and disabling control assistance disable the extra read. Preserve explicit multi-target requests and the existing action protocol.

## D020 — 2026-12-16 — Avoid duplicate unauthenticated model requests in auto mode

**Accepted.** Direct trials had an L2 URL and model identical to the selected authenticated API. The uncredentialed duplicate timed out or returned HTTP 401 before the same frame was sent again. Auto mode skips this duplicate and reports the reason. Never copy a credential between tiers. Keep explicit tier choices and independent endpoints intact. Set an independent L2 credential, change the L2 endpoint, or select a tier explicitly to override this behavior. Test conflicting and distinct configurations without network access.

## D021 — 2026-12-16 — Test higher resolution for a single requested marker

**Experimental, off by default.** A 48-pixel icon on a 3840-wide display spans just 16 pixels in a 1280-wide JPEG. Test whether retaining 24 pixels improves first-marker accuracy. For an explicit single-location request on a real desktop, an opt-in direct OpenAI-compatible client can send a current frame up to 1920 pixels wide with normalized coordinates. Keep the original frame for pixel JSON, ordinary operations, and virtual trials. No additional API call or endpoint is needed. The larger image can expose more detail and increase input cost and latency.

Compare first-marker hits, image bytes and time to first marker with the option off and on, using the same model, scale and task set in vision-only mode. Keep control-assisted results separate. Disable the option to roll back. Retire it if matched trials show no improvement, or if gains fail to justify the latency and cost. A larger image alone is no evidence of a more accurate model.

## D022 — 2026-12-16 — Wait for an explicitly named editor before writing

**Accepted.** A Windows launch trial reported stable pixels 120 ms after selecting a search result. A temporary foreground window then changed while the next proposal was being generated. The existing guard correctly rejected that proposal. Pixel stability alone does not establish the input destination.

- For unambiguous single-entry requests naming a supported editor, wait for the expected foreground process and a stable window identity after a launch proposal. Bound the wait, invalidate stale frames and take a fresh observation. Never repeat the launch, reuse an old approval, or send the requested literal to a search box. Only a matching application name can be used for Windows search. A timeout or uncertain write stops the task.
- Use the [Windows process image query](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-queryfullprocessimagenamew) for local safety checks. Keep executable paths, window handles and process IDs out of the planner and event log. An executable match cannot verify which document or field has focus. Keep review, takeover and confirmation checks. Do not claim verified text entry from a dispatch receipt.
- This adds a bounded wait for cold launches and can reject inaccessible processes. Test delayed transitions, misleading titles, wrong destinations, interrupted typing and duplicate proposals. If the destination is inaccessible, open and focus the editor manually and review a fresh request. Roll back by reverting this guard together with its parsing changes.

## D023 — 2026-12-16 — Distinguish a reply from a new mouse takeover

**Accepted.** Two Guide replies immediately entered a user-owned pause because pointer movement during a question was compared with the earlier screenshot. Treat an explicit reply to a pending question as a new observation boundary. Sample pointer state at submission, discard the previous turn and retain the read-only scope. New movement, held buttons, pending approvals and already paused sessions retain their guards. A single location reply requests exactly one marker. Test both A transports and preserve multiple-target guidance. Revert the reply handling if a later physical input can be ignored.

## D024 — 2026-12-16 — Recover from a rejected Windows Search proposal once

**Accepted.** Two Windows Search turns stopped on repeated application names. Another used a localized label for the taskbar search button and one proposed a document shortcut while search still owned focus.

- Normalize English and Chinese Start and Search labels only on the shell taskbar. Retain the owner, distance, display and hit tests. Do not choose the nearest of several controls or disable the ambiguity check.
- For a named, single-entry task in Windows Search, discard an ambiguous launch proposal or a premature document shortcut before dispatch. Give A one fresh turn to propose the application name in the visible search box or ask for help. Never synthesize a click or a key, replay a query or change providers. Stop if the retry is unsafe. This can cost one more request.
- Test both A transports, repeated rejection, handoff and stale proposals. Revert the bounded recovery and taskbar aliases to restore immediate conflict failure.

## D025 — 2026-12-16 — Verify a single editor insertion locally

**Accepted.** A small edit changed local pixels without changing the coarse frame flag. Neither pixel counts nor a model response can establish that the requested text reached the intended field.

- Pin the Windows keyboard focus for named single-entry requests. With control assistance, reject contradictory focus evidence and compare the focused control before and after confirmation. A custom editor may expose only a native focus handle. Keep its text outcome unknown.
- With control assistance, use the [focused element](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomation-getfocusedelement) and a single [insertion point](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomationtextpattern-getselection) in the requested editor. Compare bounded character counts on both sides. After dispatch read at most the expected inserted span with a [bounded range query](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomationtextrange-gettext). Never read a password, full document value or clipboard. Keep range text, focus IDs and positions inside the client. Vision-only mode skips UI Automation.
- Report the insertion separately from overall goal verification. Stop on a conflicting result. Missing evidence leaves review available without another write. Verification adds local work and some providers cannot supply reliable ranges. Disable control assistance to skip UI Automation, or revert the focus and readback changes together. Test timeouts, focus replacement, existing text, mismatched writes and data isolation.

## D026 — 2026-12-16 — Delay a sparse Windows Search observation within a fixed budget

**Accepted.** A recorded Start search still had a single control after the first settle. A model round proposing a wait took about four seconds including the wait itself. A later observation had 37 controls. This is evidence of delayed results in one run, not an expected speedup.

Give assisted A up to 500 ms from a successful search query, including the existing settling period, to observe a change from a one-control search surface. Only repeat local observations during that interval. Stop polling on a revision, takeover, timeout or changed surface. Deliver the latest observation normally when the budget expires. Do not infer that a larger tree proves a correct result. Compare time to the next proposal and model wait count on matched runs. Revert the delay if extra local captures outweigh the benefit.

## D027 — 2026-12-16 — Bind explicit taskbar editor requests to a named shell button

See [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch) for ordinary foreground hits. The named shell and editor checks still apply.

**Accepted.** Two single-entry commands explicitly named the editor on the taskbar. The parser lost the editor in both. One 4K proposal missed a previously observed center by about 435 pixels, beyond the 384-pixel horizontal correction limit.

- For an assisted A click, use a semantic taskbar target only when the user explicitly requested that editor on the taskbar, the model proposes the same editor there, and the primary shell exposes exactly one complete, enabled match. Use its physical center even for a distant point on that taskbar. Retain normal distance limits otherwise. No fuzzy matching or blind pixel fallback on this path.
- Use the existing per-turn metadata to request a click or question before activation and a literal or question for an eligible untitled document. Refresh the tool prompt when the stage changes. No control names or document contents are added to this field. Retain the existing coordinate conversions and protocol version.
- Keep the pointer path, control and owner rechecks, permission, cancellation and post-activation checks. A missing or ambiguous target fails closed. Test localized wording, application aliases, unrelated proposals and disabled assistance. Revert this exception independently of other taskbar behavior. This narrows the distance rule in D019.

## D028 — 2026-12-16 — Withhold visible client settings in A

**Accepted.** A recorded run switched to an editor showing the client configuration. The former title guard blocked a new-document shortcut only after a frame was already used for inference. The model tried another menu route. A filename cannot establish which settings were visible.

- Withhold recognized client configuration windows from A inference, trajectory capture and web preview. Discard pending and cached frames and omit sensitive titles from metadata and receipts. This is a foreground-title check. It cannot detect every editor layout, embedded view or background window.
- For a single entry after a verified activation of Sublime Text or VS Code, offer one explicit confirmation to request a new untitled document. Never send a replacement action automatically. The local proposal goes through normal dispatch and risk checks. Reject it in Guide, vision-only mode, without assistance, on an extra protected title, on denial or on target change. CLI automatic approval cannot grant it.
- Recheck the pinned window and require a stable untitled caption before fresh observation. Limit subsequent input to the requested literal in that destination. Custom [Sublime Text bindings](https://forum.sublimetext.com/t/default-language-for-new-blank-documents/51731) and [VS Code bindings](https://code.visualstudio.com/docs/reference/default-keybindings) can remap shortcuts. If evidence is missing, stop. Do not infer document contents from the caption.
- No persisted options change. Decline the prompt to stop. Test no model or recording exposure on protected turns, takeover, rejection and stale focus. Roll back the optional new-document proposal separately while retaining the privacy stop.

## D029 — 2026-12-17 — Recover one malformed normalized response in A

**Accepted.** Two long Direct runs stopped on a malformed single-action envelope after 12 and 23 proposals. The log did not contain the raw response. Never choose the first action from a batch or guess a missing field. Reject duplicate fields as well.

- Before any action from that observation, allow one fresh observation per task for an invalid normalized object. Charge the failed response to the reported usage and step budget. Repeat the single-object instruction without copying model output. Direct and Step use existing error and metadata contracts. Keep other provider errors, invalid coordinates, policy failures and a second malformed response terminal.
- This may cost one extra inference. Check interruption, budget, transport parity and no dispatch of malformed content. Remove the retry to restore immediate failure. No settings migration.

## D030 — 2026-12-17 — Track explicit direction keys in the client

**Accepted.** A model declared a six-key request complete after five successful keys in the wrong order. Never use model commentary or a screen-difference threshold as a counter for literal commands.

- For a bounded explicit list of arrow keys, count successful dispatches only. Keep any requested setup on the normal planning path. Once the sequence starts, allow only the next matching key or clarification. Permit intentional repetitions at their requested positions. Reject premature completion and stop on uncertain dispatch. Preserve a fresh observation per model input and normal policy checks. Do not infer a score, a successful restart or an in-app effect.
- In open-ended work, one run delivered ten arrow keys without a detected screen change. After three such inputs, advise the planner to check focus and ask if uncertain. After five, require clarification before more input. A request to continue does not authorize a labeled reset. The screen detector can miss small effects, so this guard is separate from literal key counts.
- The additional checks can stop ambiguous requests. Exercise duplicates, wrong order, prompt restrictions, target changes and cancellation. Removing the tracker restores planner-only progress. No new action or persisted option.

## D031 — 2026-12-17 — Recognize the approval gesture and explicit editor intent

**Accepted.** Three HUD approvals immediately paused for mouse takeover. Two explicit new-document commands stopped before a proposal. An activation-only task clicked the requested editor and then tried to observe its protected file.

- For an approved request with a matching ID, distinguish one trusted pointer click in the launching Electron shell from other mouse activity. Require a native physical event, no other button or wheel event during confirmation, no later movement and a released mouse. Preserve all foreground, control, approval and pixel checks. Fall back to the existing takeover behavior without evidence. Keyboard approval remains available.
- End a verified taskbar-only editor activation without reading its document. Extend D028 only for explicit new-document requests naming the foreground editor. Keep the document withheld, require separate approval and wait for a stable untitled tab. Never authorize text from a caption.
- Exercise spoofed or late approvals, unexpected input, custom protection, wrong app and denied or interrupted creation. Remove each exception independently to return to a conservative stop. No new user settings.

## D032 — 2026-12-17 — Separate streaming recognition from the policy endpoint

**Accepted.** A local replay of a single Mandarin command produced multiple Paraformer finals. SenseVoice relied on wall time, so queued audio could have different boundaries from live audio. The HUD could only open a streaming recognizer on the policy gateway.

- Measure speech boundaries in samples. Let Silero and trailing silence govern finalization while the recognizer supplies partial text. Reject truncation and malformed PCM. A partial result can update a caption or stop a task. It cannot authorize ordinary input.
- Add explicit independent OpenSkydive streaming recognition using the existing transcription URL and its own key. Support an ASR-only gateway without a planner. During recognition only the chosen ASR service receives PCM. The planner receives the final instruction. Keep file transcription and existing gateway settings available. Do not retry a failed stream against a different recipient.
- Running a separate service costs CPU and another connection. Check split packets, pauses, failure, reset, cancellation and credential isolation. Restore the previous voice selection and stop the local service to roll back. Existing defaults stay unchanged.
- [D064](#d064--2026-12-17--start-the-local-streaming-recognizer-with-the-client) adds lifecycle management at the desktop's keyless loopback address.

## D033 — 2026-12-17 — Negotiate continuous perception separately from execution

**Opt-in experiment under D005 and D006.** A stock task-bound gateway requires a goal at session creation. The local Omni adapter previously retained only six seconds of PCM and first processed it at a turn request. A whole-clip replay proved that the local v2 policy can read speech, without establishing its ability to use prefixes.

- Add an explicit continuous profile with a negotiated gateway.v1 extension. Leave legacy task-bound Realtime and Step contracts intact. Start media only after user activation and successful negotiation. Keep a single authenticated client session across speech and goal changes. Never resume this media after disconnection. Accept asynchronous progress without granting execution rights.
- Keep the video lane active for keyboard, native audio or selected streaming ASR. Require advertised visual processing and, for native audio, incremental audio processing. Sample indices, frame sequences and client capture time bind input. Cancel and invalidate on speech onset, gaps, takeover, stop and corrections. Use a complete goal, the shared observation checks and one client executor for actions. Retain only bounded session-local media and discard provisional state on changes.
- Without a transcript the client cannot independently classify a spoken goal as read-only. Require human confirmation for every real input proposed for native speech. Keep Guide and denials binding. Choosing streaming recognition restores text-based scope checks.
- Test whether encoding frames during speech and refreshing the multimodal prefix before the endpoint reduces post-utterance work compared with a whole-clip turn. Recomputing a growing noncausal prefix costs more GPU time than a single final pass. Measure model consumption, cache reuse, and latency separately. Require zero pre-goal or stale actions. Withhold native capability on unsupported engines. Disable the experiment by choosing Step. Existing settings require no migration.

## D034 — 2026-12-17 — Optional wide local decoder for a single GPU

**Experimental, off by default.** On a 12 GiB RTX 4070, the per-token overhead of 4-bit language projections dominated one local JSON decode. With the same wide language weights and a pinned audio and image prefix, an initial 33-token decode took 2.24 s in eager mode and 0.65 s with a captured CUDA graph. This measures decoder work on one synthetic case only.

- Test whether a BF16 language stack with merged language LoRA and 4-bit encoders reduces end-to-proposal latency at acceptable peak memory. Keep the fully quantized eager baseline for smaller GPUs. Requantizing the merged language weights would also change the policy.
- Set `OPENSKYDIVE_OMNI_WIDE_DECODER=1` before starting the local Omni gateway to opt in. On compatible full-attention CUDA models, check greedy token parity on the system prefix before enabling fixed-size scratch KV for continuous decode. Keep session and multimodal prefill caches separate. Clear scratch after each use. Longer sequences and unsupported graph layouts use the same weights with eager decoding.
- Compare both modes on the same virtual scenes. Disable by unsetting the variable and restarting. Do not enable by default without repeatable latency gains, acceptable peak memory and equivalent task quality across target GPUs. No migration or model download is required.

## D035 — 2026-12-17 — Reuse only verified audio windows in continuous prefix mode

**Limited to the opt-in continuous driver.** In the first single-GPU replay, a static frame reused visual KV, but all six growing speech prefixes required a new audio forward. The local Qwen2.5-Omni audio encoder attends within 200-frame windows. Appending speech can change earlier log-mel values, including an entire window when a later sound changes the normalization floor. PCM offsets alone cannot prove that embeddings remain valid.

- In prefix mode with the supported audio layout, compare complete windows of the processed features. Reuse a contiguous, equal prefix of audio tower output. Only reuse language KV when both ordered images also match. Remove the prior provisional tail and audio end marker before extending the sequence. Retain a single revision, with no cross-goal or cross-client reuse.
- Keep the full speech calculation on changed prefixes, unknown layouts or other KV modes. Replaying the remaining, noncausal window still costs compute. Reusing it by sample count could leave the final instruction conditioned on obsolete speech.
- Measure reused encoder and decoder token counts separately, compare proposals to full recomputation and exercise changes in loudness, frame and goal. Revert the optimization on a semantic regression. Select stateful KV for the whole-prefix continuous baseline or Step to disable continuous input. No settings migration or new data destination.

## D036 — 2026-12-17 — Honor a read-only correction within one instruction

**Client safety fix.** A synthetic instruction first requested a click and then explicitly changed to marking a different button. The speech service transcribed both clauses correctly. The old scope matcher only recognized the annotation at the start of the task. The local model still proposed a click on the first target. Waiting for a new transcript or relying on the model to infer the user's correction leaves this case unprotected.

- Recognize explicit English and Chinese corrections that end in a read-only request. Narrow the scope before any command can run. Retain the complete task for display and checks, and present a clear replacement location request to the planner without the withdrawn action. Do not elevate a prior read-only scope. Handle quoted text conservatively.
- This may withhold input on ambiguous phrasing. Keep Guide and the user's approval boundary. Without an independent transcript, continue requiring confirmation for real native speech actions. Test both A routes and the continuous driver with a model that keeps proposing the withdrawn click.
- No protocol, credential or configuration changes. If the correction parser needs to be disabled, keep affected requests read-only and ask for a standalone instruction. Do not restore the unsafe permission grant.

## D037 — 2026-12-17 — Make audio calculation boundaries independent of scheduling

**Refines D035.** On the RTX 4070 the mixed NF4 and BF16 model proposed different points for the same final moving frame and utterance when a speculative speech window was reused. A single full audio batch and a separate window calculation used different tensor sizes, with measurable rounding differences even for identical log-mel features. The resulting extra target hits cannot establish a quality improvement.

- On the verified window path, use a consistent sequence of audio tower and language prefill calls, whether previous work is available or a request starts from scratch. Process each complete window separately and keep the end marker in the provisional tail. Require matching endpoint inputs to produce the same result regardless of the speculative schedule.
- The cold path may take more time for long instructions. Check the real model with static and changing pixels and compare embeddings, KV and actions after skipping or retaining earlier work. Stateful mode remains the single-batch control. No user setting or wire change is required.

## D038 — 2026-12-17 — Respect the checkpoint lineage and opt-in image budget

Extended by [D057](#d057--2026-12-17--keep-detail-in-local-step-requests-and-bound-keyboard-play) for explicit loopback Step connections.

**Local continuous evaluation only.** The new Omni v4 adapter targets a Thinker with Compact v2 already merged, uses Compact output and was trained at a 1080p-class pixel budget. The Holo 4B update targets a different visual model. A 1280-pixel transport cap lost detail regardless of the selected processor budget. The existing visual worker also ignored an explicitly supplied adapter.

- Preserve existing defaults. For a local continuous session allow a maximum width of 1920 when the gateway operator selects at least 1920 × 1080 pixels. Keep the ordinary 1280 cap on remote connections and on the normal desktop Step path. Never enlarge the input. Respect any lower client or adapter cap. Continue to encode proposals in actions.v2 coordinates.
- Export the intermediate Compact v2 Thinker once and select the Omni v4 adapter and Compact output explicitly. Use the existing adapter option on the visual worker for a local safetensors LoRA. Validate the complete weight set before applying it. Holo supplies localization and still requires a separate instruction source. No automatic provider selection or audio migration.
- Higher resolutions cost memory, transfer time and decoder work. Compare real input dimensions, latency and verified hits. On memory pressure reduce the pixel budget and restart. To revert choose the original matching base, adapter and codec, or remove the visual adapter. Never substitute a different model on load failure.

## D039 — 2026-12-17 — Separate continuous video from previous-frame context

**New continuous connections only.** In a synthetic 1920 × 1080 relocation test, the v4 policy pointed at the earlier location when given both observations. On ten virtual tasks the same model completed six with history and seven with just the current image. This small comparison motivates a conservative starting point, without establishing a general accuracy advantage.

- Always keep the independent frame pump for B continuous sessions. Start new connections with one current observation per proposal. Allow users to include the preceding accepted frame if the negotiated policy supports two. The model may then track change at the cost of extra latency, memory and ambiguity about the current target.
- Reuse the saved temporal context field. Preserve existing continuous preferences on reload, keep the A and Realtime compatibility presets unchanged and never change voice routing or authorization. Re-enable the option to restore two-frame prompts. Check settings round trips, live frame delivery with history disabled, and shifted-target behavior with both settings.

## D040 — 2026-12-17 — Preserve Compact rectangle annotations

**Adapter correction.** A local v4 replay emitted `annotate rectangle` with opposite corners. The parser passed an unrecognized shape into the generic fallback. Both clients subsequently drew a circle centered at the first corner with a radius equal to the diagonal. This could highlight neighboring controls and distort marker scoring.

- Map the full word `rectangle` to the existing `rect` shape at the Compact boundary. Preserve both corners, label and read-only status. Continue validating the same canonical shapes on the wire. Do not reinterpret explicit circles, move annotations to expected answers or change the target criteria.
- Test a two-corner marker and round trip its canonical form. Compare the same correction with and without transcript scoping. If the adapter needs to be rolled back, reject the unsupported spelling before rendering rather than guessing at a geometry. No migration or protocol change.

## D041 — 2026-12-17 — Batch independent Omni vision windows on the local GPU

**Opt-in wide CUDA path only.** A 1080p Qwen2.5-Omni image produced 180 local attention windows on the test card. The installed SDPA implementation issued a separate attention call for each window in each local layer. Grouping equal lengths cut one measured visual preparation from 846 ms to about 650 ms. Image embeddings and all language KV tensors matched on single images and image pairs, including a pair with different sizes.

- Under the existing wide decoder opt-in with prefix KV, group windows of equal length into separate batch entries. Keep original rotary positions, projections and output ordering. Never mix attention across windows. Do not touch global attention layers or patch a process-wide class. Compare against the installed layer on each new layout. Disable the optimization if the check fails. Keep unknown layouts on their existing implementation.
- Index buffers increase transient memory and the first image incurs a comparison. Evaluate moving and static requests at both resolutions with the same model, pixels and speech. Reject drift in the pinned result. Disable the wide path and restart to roll back. There is no setting migration or change to the transmitted image or action semantics.

## D042 — 2026-12-17 — Schedule lower-resolution speculative updates during rapid changes

**Local wide prefix experiment.** With a 1080p input changing four times per second, a full image and speech prefill can be obsolete by the time it finishes. The first 3.53-second native replay with this budget completed only one speech prefix before the endpoint. Reducing the entire image budget would lose detail when deciding where to point.

- Keep the first frame, stable images and every observation bound to an action at the configured resolution. When consecutive changes are less than 700 ms apart, allow the wide prefix worker at a 1080p budget to prepare small copies for background inference. Limit those copies to a 640-pixel long edge. Apply the same rule to an optional reference frame. Tag reduced work in progress events. The transport, original ring and pinned observation stay intact.
- Use the digest of the actual processed bytes. Never reuse a thumbnail's visual or language prefix as a different full image. Audio features remain independently reusable. This trades extra encoding work and occasional cold prefill after motion stops for more frequent speech processing. Compare static and moving replays with the same final pixels and require identical pinned outputs. Disable the wide path or lower the gateway budget to opt out. Do not deploy a result that compromises target checks.

## D043 — 2026-12-17 — Reject digitally silent spoken goals

**Accepted for continuous native input.** A direct replay bypassed the HUD speech detector and declared 54,800 zero-valued samples to be an utterance. With no task text, the v4 policy proposed a click on both color layouts. The test had no actuator. A valid sample count alone does not prove that speech exists.

- Check for at least one nonzero PCM byte across the entire utterance before the client commits it. Check the assembled buffer again at the policy gateway for other clients. Allow silence before, during and after speech. Reject a zero-only endpoint, retire the media session and require fresh microphone activation. Do not retry as text or switch providers.
- Keep the existing error and acknowledgement paths. No settings migration, wire fields, new device access or model thresholds are needed. This narrow input check does not classify noise or prove intent. A second VAD would add latency and could reject quiet speakers. Keep the HUD detector and require confirmation for every real input from raw speech.
- Verify a silent utterance after valid speech and one with padding around a signal. Exercise the gateway directly and through the client. Switch to keyboard or separate ASR to disable native input.

## D044 — 2026-12-17 — Remove worked desktop answers from policy prompts

**Accepted.** The inherited Compact prompt contained a concrete click at the virtual Notes icon. On a blank two-button scene the policy repeated the exact coordinates and label for a spoken request to locate the right button. A fresh connection and a second turn both reproduced the error. The normalized JSON prompt also showed an app-specific click and typing sequence.

- Use the existing command grammar and describe the label requirement without an app, answer, literal target coordinates or typed payload. Apply the same rule to the shared Compact prompt, its normalized form and the gateway's DeepSeek response instructions. Preserve the action schema, model-specific coordinate conventions, client-side checks and execution policy.
- The Compact prompt is also used to build future training records. Existing checkpoints and recorded results stay unchanged. Report prior trials separately, including the risk that the worked example helped familiar tasks. A prompt change can affect outputs and requires new prefix KV. Restart affected policy workers. No saved settings change.
- Compare matched speech, image and keyboard tasks without giving a verifier to the model. Check A on SGLang and B on local Omni. Test the JSON contract without a paid provider. If prompting regresses, use an earlier pinned build for diagnosis and compare a neutral grammar. Keep test answers out of the product.

## D045 — 2026-12-17 — Narrow text dispatch after speech recognition

See [D073](#d073--2026-12-17--preserve-spoken-tasks-and-literal-payloads) for transcript handling.

**Accepted.** In a virtual A run with independent ASR, the recognizer omitted the separator after a Mandarin dictation verb and added a full stop. The first insertion left out that punctuation. The client then accepted four more writes. In another trial a truncated spoken launch request was followed by a proposal to type an unrelated filename.

- Recognize a single Mandarin entry after a direct verb or a named destination even without a colon. Keep explicit sequences outside this restriction. After dispatch, an entry matching apart from sentence punctuation or case can also lock further input. This comparison can only narrow the task. Never rewrite a transcript, infer missing words, authorize a mismatched editor destination, change a proposed text or claim verification from the comparison.
- For a simple transcribed open or launch request, block a proposed text entry unrelated to the requested name. Leave free-form and multi-step instructions to the existing checks. An alias can require a clearer request. A raw speech goal has no transcript and retains per-input confirmation.
- Apply both checks at the shared client boundary. No adapter or settings migration is needed. Test through both transports and replay the failed audio on a fresh virtual desktop. Review transcripts manually or return to Guide if recognition is uncertain.

## D046 — 2026-12-17 — Reject incomplete local Omni commands

**Accepted.** Two v4 virtual replays produced comma-separated click coordinates. The Compact grammar rejected them but the local adapter reported an unavailable model. One proposal also contradicted a pointing request. Separately, the shared decoder flushed its last line even when generation stopped in the middle of a command at the token limit. A partial number or entry can still parse.

- End a Compact line at a newline or a real model stop. At the budget boundary check the already computed next token for an end marker. Discard an unterminated tail and roll back a stateful generation. Preserve previously emitted complete lines. An earlier receipt still needs inspection before retrying.
- Report invalid and truncated proposals through the existing non-retryable `invalid_action` error without quoting model output. Keep service failures distinct. Do not guess coordinates, silently repair text or replay a turn. No settings, protocol or model migration is needed. The cost is that some long commands require a shorter request.
- Test early termination, exact-limit replies, multiline commands and malformed actions offline. Check the real worker with the failed replays. Switch to the Step gateway or Guide when reviewing a regression. Do not re-enable truncated writes.

## D047 — 2026-12-17 — Serve the Holo visual policy through local vLLM

See [D072](#d072--2026-12-17--make-command-routing-observable) for the scope of the named launch comparison.

**Opt-in experiment.** The existing vLLM L2 client sends prompts per turn and can attach audio. The Holo 3.1 4B grounding adapter expects an image and a target label. It has no audio encoder. The existing local visual worker and the same ten virtual tasks provide a baseline. Test whether preparing the image on vLLM before the ASR final reduces time to a correct marker at 1080p.

- Keep the current Step and Continuous client contracts. Run one explicitly selected visual gateway against a loopback vLLM service. Keep the separate recognizer as the only microphone destination. Reject native speech, unavailable models and incompatible settings. Do not forward saved provider credentials or select an alternative model on failure.
- Share the visual session, observation checks and client controls. Warm only image-dependent prompt prefixes with bounded requests. Ignore speculative output. A decision uses a fresh pinned image and the final instruction. Report observed cache use separately from completed requests. Holo localization supplies coordinates only. It cannot authorize a click or certify task completion.
- In the first speech replay a truncated launch name produced a click on an unrelated application. For a simple named launch, the Holo worker asks for clarification on a conflicting label before requesting a point. This can reject translated labels. Do not expand a fragment to the closest matching name. Keep other workers unchanged.
- Merge the checked visual LoRA offline before serving to avoid dependence on dynamic adapter coverage for hybrid attention. Account for disk space, quantization error and extra compute from unused frames. Compare cold and warm requests and test cancellation, changed targets and loss of the engine. Keep this opt-in until it improves representative tasks with no stale dispatches. To roll back, stop this service and restore the previous gateway and its compatible input. No saved settings or protocol migration.

## D048 — 2026-12-17 — Integrate the upstream desktop changes through the shared controller

**Accepted with changes.** The [upstream update](https://github.com/wr-web/openskydive/compare/b19c86d...8d673ee) adds direct Codex, streamed tool steps, policy updates, visual fixes, training tools and new model exports. The previous local revision is `e806fd8`. Its controller already reobserves after input and binds each proposal to a task revision. A streamed prefix can be followed by a malformed or conflicting suffix.

- Keep D007, D010–D012, D018, D030–D031 and D046. Validate one complete proposal before input. Reject conflicting, partial or duplicate envelopes. Continue to lock active permissions and destinations. Retain the narrowly verified HUD approval gesture. Report blocked input explicitly. This costs some latency compared with dispatching a streamed prefix.
- Route an explicit HTTP(S) target or a recognizable domain through the existing L0 launcher with the usual policy and focus checks. Do not infer a third-party website from a number or the title of an upstream demonstration. Unmatched or multi-part commands stay on the configured planning path.
- Apply the realtime duplicate-frame fix only to a matching successful push. Keep continuous media negotiation, cancellation and task identity independent. Preserve the 1280 default transport cap and D038's explicit local high-resolution path. Check 4K downscaling, stale focus, corrections and interrupted output with deterministic fixtures.
- Preserve the English product guides and scope external demos and training data as upstream evidence under D004. Record the reviewed changes and tests in the merge. No saved settings migration is required. Roll back the integration by reverting the merge against its first parent.

## D049 — 2026-12-17 — Add Codex as an opt-in A direct planner

**Experimental.** A user with an existing Codex login can choose that connection instead of configuring an HTTP provider. Use the standard direct controller and the current action contract. Keep Fast off by default because it requests priority service and can change usage. Never assume the selected account supports a model or service tier.

- Give the user a visible destination before connecting. No HTTP credentials, automatic L2, external grounder, monitor, embedded gateway or model discovery through Codex. Only independent ASR can supply speech. Reject native audio and incompatible settings. Do not contact a service while editing a draft.
- Use private stdio, an ephemeral thread per task and a restricted read-only environment. Deny tool and approval requests. Require a successful final response and validate normalized coordinates. Interrupt and release the old turn on correction, stop and transport failure. Avoid replay or alternative routes. Reusing a process can save startup cost but makes cleanup and thread isolation essential.
- Compare the route with existing direct adapters using simulated exchanges. Keep it opt-in until account compatibility and real desktop safety are verified with permission. Revert by selecting another provider and re-entering its credentials before switching to an older client.

## D050 — 2026-12-17 — Recognize merged v4 exports without changing existing model defaults

**Experimental.** Upstream exports the public supervised Compact v2 and v4 adapters in sequence. Loading the default JSON adapter on that export changes both the weights and expected output. Keep the existing D038 two-stage deployment and D047 visual service available.

- Recognize an explicitly selected v4 export, use its Compact decoder and bind only the current frame. Validate the adapter lineage before loading. Apply the larger image and KV budgets to that model family only, respecting explicit limits. A changed export can require more memory. Restore the earlier model, adapter and budgets to roll back.
- Offer optional local Holo 4B refinement through the existing observation module. Validate the local LoRA before CPU merge. This is independent of vLLM and does not grant execution permission. Check malformed weights, disabled modules, local-only loading and target names. Keep all training dependencies optional. No new training base or hosted default is selected.

## D051 — 2026-12-17 — Run the Holo visual policy on local SGLang

**Experimental.** The existing SGLang Compact, JSON and UI-TARS adapters lack the live image path required by B. The merged Holo 3.1 4B checkpoint uses a separate point prompt. The local SGLang API accepts a top-level regex for constrained selection, while vLLM takes structured outputs.

- Select Holo explicitly on the existing SGLang gateway. Reuse D047's visual session, action limits and controller. Preserve the existing engine defaults and ordinary SGLang formats. Do not advertise native audio or fall back to a different engine.
- Use a local merged checkpoint on loopback and send speech only to an independently selected recognizer. Test early visual processing, binding, interruption and shutdown with synthetic inputs. Prefix reuse and performance depend on the server. Compare with D047 before recommending a default change.
- Keep a separate desktop configuration for the trial. Stop the experimental gateway and engine before restarting the previous one. No saved configurations need migration.

## D052 — 2026-12-17 — Opt in to remote visibility for the Holo client

Partially superseded by D053 for explicitly shared settings and [D056](#d056--2026-12-17--remember-window-visibility-for-local-desktop-development) for ordinary desktop startup.

**Accepted.** The real Holo launcher used the capture-protected HUD even on remote desktops. A remote tester may see neither the input nor the result of a Guide request. Resetting the orb position cannot override window capture protection.

- For a real desktop only, allow an explicit `-Remote` launch to select the existing remote vision HUD and share Electron annotations. Keep settings protection, application permissions and model routes unchanged. Show a warning because capture can include tasks, transcripts and approval prompts.
- Check that the real, remote and virtual launch paths stay separate. Verify the Windows capture flags and service configuration without taking a screenshot. Receiver-side visibility depends on the remote desktop software.
- No setting is persisted. Quit the client and relaunch without `-Remote` to restore normal capture protection.

## D053 — 2026-12-17 — Allow remote settings adjustments for one launch

Extended by [D056](#d056--2026-12-17--remember-window-visibility-for-local-desktop-development) for local development.

**Accepted.** A tester using UU Remote can see the shared orb but cannot edit a capture-protected settings window. Sharing all windows by default would expose configuration details to other remote viewers.

- Require both `-Remote` and `-ShareSettings` on the real Holo launcher. Open settings with a visible sharing notice. Recording software, remote viewers and screen captures can see any visible fields. Keep credential masking and foreground safeguards. Hide settings before the HUD hands focus back to the desktop without saving edits.
- Keep inference routes, microphone activation and execution permissions unchanged. Verify protected and shared launches, blocked input and annotation lifetime. No migration is needed. Omit `-ShareSettings` on the next launch to restore settings protection, or omit both switches for protected local use.

## D054 — 2026-12-17 — Disambiguate foreground windows and location questions

Extended by [D068](#d068--2026-12-17--exclude-the-visible-desktop-controller-from-observations) for the input focus guard.

Partially superseded by D055 for local read-only tasks.

**Accepted.** Three typed Guide requests stopped before observation. The continuous capture guard treated any title containing the project name as settings. Ordinary Explorer and browser windows matched. A second issue appeared when replaying the task text. Holo only attempted grounding for explicit marker commands and could ask for clarification on a single location question.

- Use the launching Electron process identity on Windows and recognize the client UI, web console, configuration documents and user-protected titles locally. Keep the conservative name check when process identity is unavailable. Preserve input guards. Report the category of a block without recording the title. Disabling capture protection for Guide would expose sensitive frames.
- Classify short Chinese location questions as read-only. Let Holo answer a single location question with one proposed marker. Other adapters can still answer verbally. Never convert a question into a click. Withheld or multiple markers remain excluded from this shortcut.
- Test the real-mode guard on memory frames, including changes of foreground, and check both Holo engines. No settings or wire changes are required. To roll back, restore the conservative title match and require explicit marker commands for Holo.

## D055 — 2026-12-17 — Separate local observation from input focus

**Accepted.** The same typed location question stopped twice in Guide and once in Balanced. A client foreground check rejected all three before observation. Upstream `8d673ee` guards real input and uses OS window capture protection. This branch added the continuous preflight in `b130584`. A delay cannot establish whether input is needed.

- Let an active read-only keyboard task observe through the configured loopback gateway when the orb or a project window has focus. Use the controller's task scope. Keep the same input checks for all actions. Preserve pause, visible configuration and settings, inspector and custom window restrictions. Retain stricter checks while listening, recording, serving previews or using an external gateway.
- A loopback address identifies the first recipient only. Check the configured inference service before sharing private screens. Exercise both policies, genuine input tasks, configuration windows, remote destinations and a foreground change during capture. No new setting or protocol change is required. Restore D054's foreground check to roll back.

## D056 — 2026-12-17 — Remember window visibility for local desktop development

See [D068](#d068--2026-12-17--exclude-the-visible-desktop-controller-from-observations) for visible Windows HUD isolation.

Extended by [D059](#d059--2026-12-17--allow-two-resident-nf4-models-on-one-gpu) for explicit local Holo loading preferences.

**Accepted.** A remote tester could first see neither the orb nor annotations and then could see the orb but not Settings. Repeating a special launcher also forced vision-only mode again after every restart, disabling control assistance and keyboard shortcuts.

- Allow ordinary `npm start` to read the existing window capture switches and local Python, configuration directory and daemon port from an ignored checkout-local file. Use the same windows on the monitor and over remote desktop. Respect explicit environment choices. Keep demo, virtual and named launchers independent. An installation without an opt-in retains OS capture protection.
- Require HUD and Settings consent together for Settings visibility. The overlay switch covers both Electron and Windows native annotations. Capture can include task text, approvals, annotations and visible settings. Retain credential masking, foreground guards, input checks and the emergency stop. Reading the launch file cannot select a model or grant input permissions.
- Persisting these choices avoids a different launch command per desktop. Unconditional sharing would expose other users' windows. Keep inference and observation preferences in the existing settings file. No schema migration is needed.
- Test normal, explicit, protected and isolated launches, and save and reload the observation controls. To roll back, remove the local visibility entries and restart. Removing the entire file restores the previous Python and configuration lookup as well.

## D057 — 2026-12-17 — Keep detail in local Step requests and bound keyboard play

**Accepted.** Four actions during one open-ended keyboard game had generic click labels. A separate visual grounder needs a named target. A replay on a synthetic tile grid produced an unlabeled click at both 1280 and 1920 pixels. Explicitly requesting the arrow-key command format changed the proposal to a key. This measures the action type only.

- For explicit desktop Step connections to a loopback gateway, offer the same 1920-pixel width ceiling as local continuous sessions. Require the gateway to advertise the larger width. Retain lower limits, remote and compatibility defaults, native display coordinates and one observation per proposal. Extra pixels increase inference time and GPU memory use. Keep the v4 single-frame limit from D050 given the stale-target evidence in D039.
- Limit a plain request to play an already open 2048 board, or an explicit arrow-only instruction, to unmodified arrow keys. Ask the model to choose the next key from the current image. Reuse the client direction conflict check, the per-input safety checks and window binding. Never synthesize moves, treat dispatch as game progress or authorize a reset. A missing board or unusable proposal can leave the task incomplete. Other games, text entry and setup requests remain on their existing paths.
- The optional local Omni launch can use the existing explicit SenseVoice backend. Keep the normal separate ASR deployment unchanged. When the client selects gateway transcription, only the speech endpoint receives audio. No microphone is opened by startup and no native audio capability is requested for a transcript.
- Test high and low budgets, remote isolation, invalid actions, corrections, focus changes and final transcripts. Roll back by restoring D038's Step ceiling, removing the extra task restriction and restarting the service with transcription off. Existing settings and the wire protocol remain compatible.

## D058 — 2026-12-17 — Bind a single named click to the user's target

[D071](#d071--2026-12-17--separate-click-location-from-control-names) distinguishes a literal name from a visual description.

Extended by [D067](#d067--2026-12-17--keep-the-requested-surface-and-action) for explicit taskbar clicks.

Extended by [D060](#d060--2026-12-17--share-bounded-foreground-control-hints-by-consent) and [D061](#d061--2026-12-17--bind-unique-hits-and-recover-before-dispatch).

**Accepted.** A Compact policy often supplies only coordinates and a generic label. Windows control lookup previously matched the generated label, even when the user explicitly named one button. Pixel changes alone cannot prove that a click reached the requested control.

- Reuse the existing conservative single-click parser. On an assisted Windows observation prefer that explicit name for a first single click. Apply the existing exact match, ambiguity, distance, enabled state and pre-dispatch identity checks. Do not promote a user label into verification when the snapshot does not match. Ask for confirmation for an otherwise allowed real click with an unresolved explicit target and no independently matched control. Preserve stricter decisions.
- On assisted Windows observations, one named single-click instruction allows one dispatch. In two static form trials the policy proposed the same click again after a successful receipt. End that request at the first receipt, report the effect as unverified and stop on uncertainty. A model claiming completion before any click is insufficient. Preserve read-only requests, multi-step commands, corrections, editor workflows and ordinary visual follow-up outside this path. Keep control data local and disabled in pure vision.
- Test wrong, generic, absent, distant, duplicated and changing targets in memory. Verification can require an extra confirmation on custom-drawn controls. Restore the prior label source and retry policy to roll back. No protocol change.

## D059 — 2026-12-17 — Allow two resident NF4 models on one GPU

[D062](#d062--2026-12-17--isolate-local-holo-in-the-desktop-daemon) supersedes the blocking desktop startup rule.

**Local opt-in experiment.** A 12 GiB Windows GPU could hold the v4 Full Clean adapter and a merged Holo 4B locator in separate processes when both used NF4 for eligible linear layers. A short run on three synthetic 1080p forms left as little as 829 MiB free. This establishes feasibility for that workload only. The default wide Omni decoder and an unquantized Holo model exceed the same budget.

- Respect an explicit wide decoder override in the Windows gateway launcher. Enable NF4 Holo only for an explicitly configured local locator. Load the exported checkpoint directly with bitsandbytes and eager generation. Reject a second adapter and incompatible graph options. Keep the ordinary BF16 loader and the existing controller, capture rules, task scope and permissions.
- Preload the selected NF4 locator before the real client reports readiness. Do not open a microphone, capture a frame or connect to a new endpoint during model loading. Prefer existing verified Windows matches and L0. Only send a labeled visual query to the local locator when the normal refinement path needs it.
- Check fresh startup, synthetic imagery, low memory and failure behavior. A shared GPU can slow down both models. Clear the grounder URL and NF4 preference together, quit the client and restore the wide Omni setting before restarting the original service to roll back.

## D060 — 2026-12-17 — Share bounded foreground control hints by consent

Extended by [D063](#d063--2026-12-17--add-an-opt-in-flash-desktop-turn).

**Opt-in experiment.** The foreground reader supplied local checks after inference. A screenshot-only policy could propose the wrong button, and separate adapters interpreted legacy element metadata differently. Compare identical tasks with and without hints, measuring wrong targets, missing hints, token cost and latency. Disable sharing if privacy checks fail or the added cost provides no useful improvement.

- Keep local matching, native activation and sharing independent. Require explicit consent for the current action model connection. Existing configurations default to off. Reset on a changed action destination or pure vision. Show the destination and the possibility of sensitive text before saving. A new destination requires fresh consent.
- Only the pinned foreground observation may contribute hints. Use up to 48 enabled, hit-tested controls from a complete snapshot. Limit roles, filter sensitive names and bound the text size. Omit editor contents, values, paths, taskbar lookups, native identifiers, the tree and pattern state. Treat all labels as untrusted data. Filtering cannot guarantee that ordinary names are free of private information.
- Use optional per-turn metadata with role, name and center in the existing 0–999 grid. Direct, Step and Continuous render it in the current user observation. Exclude background frames, goal setup, independent transcription, secondary review and recordings of metadata. Older gateways can ignore the hints. Preserve the existing action schema. Element commands would require negotiation, fresh table identities and migration of older clients.
- Test route changes, save/reload, stale and partial snapshots, redaction, prompt isolation and vision-only bypass. Disable sharing to stop sending hints. Removing the new preference restores prior settings compatibility.

## D061 — 2026-12-17 — Bind unique hits and recover before dispatch

Updated by [D071](#d071--2026-12-17--separate-click-location-from-control-names) for coordinate proposals with a model label.

See [D067](#d067--2026-12-17--keep-the-requested-surface-and-action) for recovery after a user revision.

See [D070](#d070--2026-12-17--recognize-display-formatting-at-a-unique-hit) for presentation differences at a unique foreground hit.

**Accepted.** Coordinate-only proposals and generic labels could miss control identity checks. A transient ambiguity or a changed control could end the session before the model saw a fresh observation. Blindly retrying a dispatched input risks duplicate effects.

- For an ordinary click use one unambiguous enabled foreground hit on a complete snapshot when a useful model label is absent. Retain the explicit user name, taskbar, editor, distance, policy, takeover, confirmation and identity checks. Keep native activation opt-in and limited to eligible A clicks. No label, hint or hit authorizes input.
- Allow one automatic new proposal per task for a recoverable pre-dispatch conflict on the same foreground. Report a bounded reason, discard the old proposal, acquire a fresh observation, charge the normal budget and recheck every permission. No retry for user denial, a different destination, uncertain effects or a dispatched input. Preserve the independent, stricter editor and direction rules.
- For an unverified named click, let the user request a fresh look, a read-only marker or clarification instead of approving. Invalidate superseded approvals. Test Direct, Step and Continuous with fake controls, stale replies, ambiguity, cancellation and failed receipts. Disable local control assistance to roll back hit binding and control recovery. Disable sharing separately to withhold hints.

## D062 — 2026-12-17 — Isolate local Holo in the desktop daemon

**Accepted for the optional real desktop locator.** The NF4 preload in D059 delayed daemon health and HUD creation. A CUDA failure at startup could prevent use of unrelated models and local controls. Keep the selected checkpoint on this machine and use a child of the daemon. A separate HTTP server would add a listening socket and another credential and lifecycle to manage.

- Use private pipes and one bounded request for the current target and its image. The child can return a point or no result. It cannot capture, execute input, select a provider or bypass the controller. No GPU package is required by the daemon. Reap the child on shutdown or a change of model. End it on loss of the parent.
- Start the saved local NF4 configuration in the background. Retain on-demand loading for legacy full precision. While unavailable, keep the original proposal subject to all existing checks. Report load stage, capacity, allocator usage and failures without images, labels or secrets. Manual unload stays in effect until reload or restart. Optional idle eviction allows a later request to wake the worker. Loading never requires a real screen.
- Test crash, cancellation, stale settings, idle release and shutdown during loading. Measure the extra image copy and cold and warm behavior with synthetic inputs. Keep CLI and library compatibility. Unset the local grounder to disable it or revert the daemon and desktop together for the earlier lifecycle.
- [D066](#d066--2026-12-17--recover-one-lost-holo-process) refines recovery for unexpected child exit.

## D063 — 2026-12-17 — Add an opt-in Flash desktop turn

See [D069](#d069--2026-12-17--give-flash-bounded-action-feedback) for feedback and format recovery.

**Experiment on A Direct.** Encoding a synthetic 24-pixel target on a 3840×2160 desktop produced an 8-pixel target with the normalized JSON baseline and 9 pixels with tools. A native 1280×720 crop retained 24 pixels. These are image dimensions only. The [Flash release](https://api-docs.deepseek.com/updates/) reports task results on an offline subset. It does not establish real desktop accuracy here.

- Explicitly select the official Flash model and optimized JSON output. Keep other outputs and the gateway unchanged. Use one short action per observation. Use a fresh stateless request for optional low-effort thinking on difficult decisions. Keep tool history and private reasoning out of this route. No extra planning call, tool batch or new wire action.
- Use current window or local region images when justified, preserving full-screen context for uncertain areas. Clip and project the same observation's permitted hints with the image. Optional numbers refer only to that frame and require both sharing consent and local control checks. Resolve a number locally before policy and revalidate before dispatch. Keep native handles and the table out of history. Pure vision has no window, tree or control hints. Reject stale or invalid mappings.
- Retain local target binding. Reserve optional Holo work for uncertain visual points. Track target choice, pre-dispatch rejection, execution and post-action evidence separately. Pixel changes do not prove task completion. Never replay uncertain input. A decision to use stronger reasoning can cost latency and tokens. Cropping can hide context. Keep the full desktop and ordinary normalized JSON as the rollback.
- Compare normalized JSON, the official desktop client, optimized Flash and optimized Flash with Holo under the same conditions. Measure first correct effect and completion, p50/p95, timeouts and error classes. Require no loss of accuracy or safety and a 20% reduction in p95 versus the external client before considering promotion. Live paid tests, recordings and real input need separate authorization.

## D064 — 2026-12-17 — Start the local streaming recognizer with the client

**Accepted.** The local ASR shortcut filled in an address, but a clean start still required a second terminal. A separate client profile also hid already installed weights. Keep the independent streaming transport in D032. A dedicated CPU child isolates native failures and frees the model on exit at the cost of a process and a short cold start.

- Apply to an active independent stream at `http://127.0.0.1:17881` with no saved recognition key, including existing profiles. Reuse a compatible listener and leave it running. When the port is free, start a private SenseVoice and Silero speech-only child in the daemon's Python environment. A successful empty 16 kHz handshake establishes readiness. Never take over a conflicting port, follow redirects, start a microphone or retry on another service.
- Load in the background after save and on startup. Editing a draft has no effect. Explicit tests may temporarily start a recognizer. Prefer the configured model directory, then a complete user cache when a profile has its own home. Missing weights require a separate download action. Keep credentials out of the child and its ephemeral access key out of saved settings.
- Verify cold and concurrent startup, save and reload, cancellation, failure and recovery, release on route change and parent exit, and independent speech in A and B. Roll back by disabling speech, selecting another endpoint or starting a standalone recognizer before the client. No new persisted setting or wire action is required.

## D065 — 2026-12-17 — Isolate accompanying prose on Flash desktop tool calls

**Accepted for the official DeepSeek Flash tool route.** Three requests in one desktop trial ended at the mixed text and tool check. The previous adapter rejected the envelope before validating the tool. Switching all users to the experimental JSON route would change output and model context. Sending a second request for every preamble would add latency.

- Prompt for one tool call without narration. On a complete response explicitly finished as a tool call, accept only one fully validated desktop call. Discard short accompanying prose before it can reach the user, history or parser. Never treat it as a second action, success, permission or execution feedback. Keep refusals, truncated responses, batches, ambiguous IDs, out-of-range arguments and restricted actions blocked.
- For competing structured text or an ambiguous finish, discard the entire proposal. Reuse the bounded pre-dispatch format recovery with a fresh observation where permitted. Never replay a partial or dispatched action. Preserve the strict mixed-response rule elsewhere and retain the separate opt-in Flash JSON path from D063.
- Exercise streamed and buffered replies, cancellation, invalid calls, history, corrections and the single retry bound. No new setting, destination or protocol field is required. Revert the adapter exception to restore strict rejection.

## D066 — 2026-12-17 — Recover one lost Holo process

**Accepted for the optional desktop worker.** An unavailable locator exposed no failure stage after the child exited. The same local weights initialized both in isolation and alongside local ASR. An unconditional restart loop risks repeated GPU allocation and repeated inference on stale observations.

- Permit one delayed cold restart after an unexpected pipe loss or child exit in an automatically managed lifetime. Release the first process before starting the second. Resolve any outstanding request without a point. Never replay an image or user action. A second exit, explicit unload, manual loading, memory pressure, dependency problems, malformed replies and invalid model settings cannot trigger a restart.
- Expose coarse stages, process and OS result codes, current precision and completed localization counts to the local client. Keep all image data, labels, paths, credentials and tracebacks out of diagnostics. Distinguish a loaded model from an actual lookup. Local readiness does not prove correct action selection.
- Test cancellation, route changes, launch failures and recovery with synthetic observations. Use manual loading to disable recovery. No new protocol fields for policy inference, media destinations or saved settings.

## D067 — 2026-12-17 — Keep the requested surface and action

See [D072](#d072--2026-12-17--make-command-routing-observable) for the distinction between shortcuts and task restrictions.

**Accepted.** In a desktop speech trial, two requests to open a browser on the taskbar launched an application. A generic browser name failed to match a browser button, a correction inherited an exhausted retry, and a visual refinement moved a proposed taskbar click into the page. In a separate pure-vision turn, the model proposed a second click on the same taskbar button.

- Keep standalone launches and shortcuts. A specified desktop surface, an app switch, a question or a multi-step request needs the selected planner. The optional launch-and-type shortcut is limited to a recognized editor with a checked destination. Preserve explicit arrow guidance during a task. Other corrections belong to the current goal. Do not silently terminate it with an unrelated launch or chord.
- Treat a single explicit taskbar activation as one click. In assisted Windows mode require a fresh shell hit and unique enabled button. A generic browser request can resolve only to a unique recognized browser. Never guess among competing buttons or promote a model description to user authority. Keep the existing distance limit and editor exception. In pure vision use only the instruction and pixels, stop after the requested dispatch, and make no claim of activation.
- Preserve conflicting targets as a reason to stop. Allow a fresh pre-dispatch correction budget after the user revises the goal. Never retry a dispatched or uncertain input. Limit visual refinement of real desktop clicks to the proposed neighborhood. Discard shifts over 10% of the view on either axis and require review of the original click.
- Exercise typed and transcribed tasks, both A transports, duplicate targets, interrupted work, and visual isolation. Contextual commands can cost a model call. Disable L0 or the optional locator independently. Revert the routing and controller changes together to restore the prior behavior. No settings migration.

## D068 — 2026-12-17 — Exclude the visible desktop controller from observations

**Accepted for Windows.** A model treated the floating transcription as a completed search and targeted the microphone control. OS capture protection would also hide the controls from the person using a remote desktop.

- For an Electron-owned visible HUD shared with remote viewers, mask its physical bounds locally before using desktop frames. Keep the original dimensions and leave the user's display alone. Reject pointer input into the covered area, including after the window moves. Never make a visible controller click through to hidden content. Check the shell process identity so unrelated windows with similar titles are unaffected.
- The keyboard guard rejected three inputs in a browser showing this project's name. Reuse the local foreground owner and protected-caption checks from D054 for keyboard input. Keep the conservative fallback for unknown ownership and honor explicit user-protected keywords. A task mentioning a protected name cannot authorize input there.
- A masked region can hide an application target. Move the orb and observe again. Test motion, scaling, identity, changed observations, and activation with no real input. The existing capture switches can restore OS protection. No new endpoint, permission or saved preference.

## D069 — 2026-12-17 — Give Flash bounded action feedback

**Accepted on the experimental Direct route.** A browser search kept reopening the address bar after typing. The history showed only that a key had been sent. A tool response with extra fields and an incomplete or rejected generation each stopped a different task before input. The latter event did not distinguish truncation from refusal.

- Include a limited set of navigation chords in the existing recent action summary. Keep typed text, old coordinates, labels and element numbers out. Give the model the current instruction and require evidence from the application before completion. Reuse a single format retry for action-specific extra fields or an explicit Flash JSON generation limit. Only automatic mode drops reasoning after truncation. Keep the user's correction available without boosting every subsequent turn. Never dispatch partial JSON, accept batches or retry a refusal.
- Check model payloads, response validation, one retry, and cancellation without a paid call. A retry adds latency only on a rejected proposal. Revert the adapter changes or select the previous output mode. No new data recipient, action format or stored credential.
- On real vision-only Flash turns, pass the result of comparing two captured frames as changed or unchanged. Do not use private control state or backend receipts. A small focus or text change can be missed, so an unchanged frame after keyboard input alone does not enable reasoning. The next image remains necessary.

## D070 — 2026-12-17 — Recognize display formatting at a unique hit

Superseded for ordinary hits by [D071](#d071--2026-12-17--separate-click-location-from-control-names).

**Accepted for ordinary assisted clicks.** Several rejected proposals repeated the same visible link label with uneven spaces around a dash. The event log does not record the underlying control name, so the exact mismatch is unknown. Visible text can differ from an accessible name by separator spacing or a keyboard shortcut.

- Keep exact matching first. For an otherwise mismatched left click on one enabled foreground target, compare link or tab separator spacing and allow a trailing parenthesized keyboard shortcut on a button or menu item. Keep words, punctuation and substantive suffixes intact. Require a complete observation, one matching control, and no overlap at the original point or the center. These rules cannot select a neighboring control.
- Preserve strict user-named clicks, editors, taskbar binding, permission checks, target revalidation and pure vision. Do not send a control label to resolve a conflict. Test differences, duplicates, disabled controls and identity changes. Revert the local comparison to restore strict rejection. No migration.

## D071 — 2026-12-17 — Separate click location from control names

**Accepted.** Seven of twelve recent Flash tasks stopped on a label mismatch. The client had a complete foreground snapshot. The model received zero labels under the user's sharing preference. Requiring a generated visual description to equal an undisclosed accessible name made even a plus icon unreliable.

- For ordinary coordinate clicks, use a unique, enabled foreground hit. A model label may describe an icon, a website or a page title. Keep it for safety review. It may neither redirect the pointer to another control nor veto a hit just because the accessible name differs. A separately identified competing control, disabled target, unsafe overlap, partial evidence or identity change still requires rejection or a fresh check. An unbound visual point stays at its proposed coordinates. A pixel-only refresh cannot replace a previously bound control.
- Keep a single-click limit independent of label verification. Explicitly quoted, named, clarified or shell targets retain strict name checks. Plain descriptions such as a link's relative position do not claim an accessible name. Preserve exact local evidence for a real user-specified control. An unverified literal still requires review. Never use a missing label as permission. Contextual single clicks can take one visual action without a table match.
- Right and double clicks keep their proposed coordinates. A generated name cannot move either action onto a different control. Review the requested click description as well as the visual proposal and local target. Risky words such as Delete or Discard can still require confirmation on an unbound point with no generated label. Test the risk independently of the proposal label. Revert the risk vocabulary independently if it overmatches.
- Apply the same binding in both A transports and continuous sessions. Preserve permissions, native activation eligibility, read-only restrictions, risk checks, takeover and post-motion verification. Test visual symbols, translated and duplicate labels, competing and disabled targets, pixel-only points, user revisions and failure after dispatch. Disable control assistance or restore the previous binding and scope together. No new setting, data destination or wire format.

## D072 — 2026-12-17 — Make command routing observable

**Accepted.** All twelve sessions above reached Flash with L0 off. A separate phrase parser could nevertheless treat the whole object of a click as the exact control name, narrow the action list or inject that string into a locator. There was no clear distinction between sending a request and blocking a returned action.

- Preserve the user goal and corrections on active model paths. Limit literal constraints to clear requests. Keep the existing withdrawn-input, read-only, explicit direction, editor, confirmation and protected-screen boundaries. Do not use loose launch text as an exact comparison for a descriptive location or multi-step task.
- Show the selected action path, the point at which a proposal arrives, and a specific local failure when blocked. Never count opening a connection as successful inference or report dispatch as completion. Keep route diagnostics local and free of control names, credentials and screenshots. Check typed tasks, final transcripts, corrections and both gateway drivers. Revert the client and event display together. No protocol or configuration migration.

## D073 — 2026-12-17 — Preserve spoken tasks and literal payloads

**Accepted.** Stop detection treated a short instruction to click a Cancel or Pause button as a stop. Blanket phonetic replacements also changed app-like words inside dictation, searches and quoted text.

- Keep instant stop for direct stop phrases and urgent interjections. Distinguish explicit commands about a visible control from requests to stop the agent. Preserve a genuine withdrawal and the hardware and UI stop paths. Restrict recognition cleanup to its intended context. Do not rewrite ordinary requests or quoted payloads into a command. Validate partial and final transcripts without opening a microphone.
- An ambiguous utterance can still interrupt a task. Keep the stop path conservative and surface the reason locally. Test noise suppression, interruptions, punctuation and literal text. Roll back the transcript cleaner and desktop matcher independently. No changes to audio recipients or permissions.

## Decision template

```text
ID, date, status, author, and superseded IDs
Problem and reproducible evidence
Decision, alternatives, and trade-offs
Contract and privacy impact, migration, and disable mechanism
Acceptance criteria and rollback point
```
