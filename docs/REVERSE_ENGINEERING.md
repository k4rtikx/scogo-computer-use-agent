# OpenAI Skydive — capability teardown & architecture analysis

> Historical research includes hypotheses. Use the [decision log](DECISIONS.md) and reproducible measurements to guide project decisions.

> **How this document was produced.** This is a static, clean-room analysis of the
> public Skydive product: official documentation, the GPT‑6.1 Terra system-card
> appendix, and the publicly distributed ChatGPT macOS bundle that ships Skydive.
> No executable was run, no Swift source exists publicly, and no protected code
> was copied into OpenSkydive. Observations are labelled **[O]** (directly
> observed in a public artifact or document) or **[I]** (inferred). Strings quoted
> are short factual identifiers (endpoint names, UI labels, protocol keys) used to
> explain behaviour.

## 0. Artifact under analysis

| Item | Value |
| --- | --- |
| Official announcement | <https://openai.com/index/meet-skydive/> (14 Dec 2026) |
| System-card appendix | `deploymentsafety.openai.com/gpt-6-1-terra/skydive` (GPT‑6.1 Terra, Appendix A) |
| Help center / learn docs | `help.openai.com/articles/20001745`, `learn.chatgpt.com/docs/features/skydive` |
| Client bundle | `ChatGPT-darwin-arm64-26.1212.21740.zip`, 718,284,712 bytes, sha256 `ffde48e78773064dd022d03b3e2403a935cad306ffc6437ca4a39e9385e28103` (matches the Homebrew cask for ChatGPT 26.1212.21740) |
| Skydive helper app | `Contents/Resources/Skydive.app` — `com.openai.sky.dive`, build `26.1213.1002518`, `SkydiveCommitSHA=8669f6d1…`, min macOS 26.0, arm64 Mach-O (18.2 MB, symbols stripped) |
| Helper agent | `SkydiveHelper.app` — `com.openai.sky.dive.agent`, launch agent / Mach service `com.openai.sky.dive.agent` |
| Media library | `LiveKitWebRTC.framework` (12.4 MB, LiveKit-prefixed libwebrtc) |
| Host app | Electron `openai-codex-electron` 26.1212.21740 (`app.asar` 29.2 MB + `webview.asar`), embedding Skydive |
| Related but distinct | `cua_node/.../@oai/sky` 0.8.6 = **Codex Computer Use** (`com.openai.sky.CUAService`), not the Skydive realtime engine |

The bundle was checksum-verified, unpacked to an isolated directory using
Windows extended-length paths, and inspected with string/symbol/metadata
extraction and JS bundle analysis. That covers the client side; OpenAI's model
and safety backend are server-side and were analysed through the system card and
observable wire protocol only.

---

## 1. What Skydive is (confirmed product facts)

- A built-in **ChatGPT desktop app feature for macOS** (macOS 14+ host app;
  Skydive helper requires macOS 26) that turns voice or typed instructions into
  real-time desktop actions: it "sees" the screen and clicks, types, scrolls,
  navigates apps, edits files and rearranges windows.
- Powered by **GPT‑6.1 Terra**. OpenAI claims **17× faster response** on Default
  tier and **26× faster** on Fastest tier vs. its prior computer-use mode (same
  model), and on **OSWorld 2.1** ~2 minutes per task vs. ~11 minutes previously
  with similar accuracy (human median 1.6 h).
- **Perception is continuous, not turn-based**: instead of screenshot → model →
  action → screenshot, Skydive streams a **live video feed of the desktop** and
  streams the user's **voice as audio tokens** directly into the model. It can
  begin acting before the user finishes speaking and understands elapsed time.
- **Overlays**: text, simple drawings and annotations drawn on top of apps.
- **Control**: mid-task instructions and voice/text switching (⌘D), adjustable
  cursor/action speed, Default vs. Fastest model speed (Pro 500), custom
  instructions, memory reset, launch shortcut (default ⌃Space).
- **Interruption**: on-screen Stop, **Esc twice within 1 second**, moving the
  mouse / typing takes control back (user input overrides the agent), and the
  startup shortcut stops a task. Some actions may still complete after a pause.
- **Sensitive actions**: pauses for human review before sending messages or
  permanently deleting files, and uses an always-on real-time safety stack.
- **Privacy**: screen video and mic audio are not stored/retained or trained on;
  when a safety check flags a concern, OpenAI may retain prompt/voice
  transcripts, a text summary of the screen, and an action log.
- **Usage**: shares ChatGPT/Codex allowance; listening in the background counts;
  checks usage on connect and roughly once a minute; pauses at allowance
  thresholds, offers credits.
- **Availability**: Pro 100/200/500 outside EEA/UK/CH and Business Premium
  worldwide; Windows and remaining regions "coming soon".

### 1.1 Safety stack from the system card (Appendix A)

- A **two-tier synchronous** system: new fast **first-tier probes** run for every
  user and escalate flagged content/actions to a **second-tier reasoning system**
  operating at much lower latency than the previous monitor. Safeguards run at
  the speed of Skydive and intervene *before* a response or action proceeds.
- Monitors cover bio/cyber, severe misalignment, **auto-review**, and **risky
  computer-use actions**.
- Reported recall (Skydive safeguard vs. existing safeguard):

  | Tier | Category | Skydive | Existing |
  | --- | --- | --- | --- |
  | 1 | Biological | 90.3% | 94.6% |
  | 1 | Cybersecurity | 90.2% | 90.6% |
  | 1 | Misalignment | 82.1% | 80.7% |
  | 1 | Auto-review | 95.2% | n/a |
  | 2 | Biological | 95.3% | 80.0% |
  | 2 | Cybersecurity | 90.3% | 77.3% |
  | 2 | Misalignment | 99.6% | 99.5% |
  | 2 | Auto-review | 98.8% | n/a |

- Alignment evaluations were adapted to computer use (terminal window / Chromium);
  Skydive showed parity or improvement over the Codex harness, with small
  regressions noted (e.g. unauthorized external communication).
- Red teaming: ~130k A100-equivalent GPU hours of automated attacks (4,598
  candidate jailbreaks) and 18 human red-teamers over ~400 hours.

---

## 2. Core capability architecture (client-side teardown)

### 2.1 Component topology [O]

```
ChatGPT Electron host (openai-codex-electron)
  ├─ nightlyCompanionController (feature gate: Statsig "codex-app-skydive", macOS ≥ 26, network unrestricted)
  ├─ /tmp/codex-skydive-XXXXXX/settings.sock  (NDJSON + 32-byte hex token)
  ├─ stages Skydive.app to <codexHome>/skydive/Skydive.app, verifies cdhash/codesign (Team 2DC432GLL2)
  └─ launches / hands off to Skydive.app  (LaunchServices openNativeApp / spawnManagedNativeApp)

Skydive.app  (com.openai.sky.dive — Swift/AppKit/SwiftUI, statically linked modules)
  ├─ Skydive / SkyUI            composer, launcher, onboarding, settings, notes window, feedback
  ├─ DesktopCapture             ScreenCaptureKit → ScreenFrameRenderer → VideoToolbox H.264/HEVC/JPEG
  │                             mic + system audio → 48 kHz stereo PCM mix → Opus (ScreenAudioEncoder/Mixer)
  ├─ SkydiveTransceiver         LiveKitWebRTC: ExternalScreenEncoder, DirectAudioDevice, data channel,
  │                             signaling bootstrap, telemetry
  ├─ SkydiveProtocol            bootstrap/session/tasks/history/transceiver event models
  ├─ DesktopControl             command parser (newline DSL), pointer/keyboard/text injection, drawing/ink
  ├─ AccessibilitySupport       AX trees, window/element tracking, focus enforcement, virtual cursor
  ├─ ComputerUseCore            shared UI element / text / edit primitives
  ├─ SkyPermissions             TCC onboarding & guides (Accessibility, Screen Recording, Mic, Full Disk Access)
  ├─ RemoteDesktop              "Skydive RemoteScreen v2" remote control over NWConnection/TLS
  ├─ SkydiveAnalytics           protobuf analytics + Statsig
  └─ SQLite/SwiftProtobuf/TOML/MessagePack

SkydiveHelper.app (com.openai.sky.dive.agent)
  └─ launch agent + Mach XPC service; keeps global shortcut alive after quit, borrows symbolic hotkeys

LiveKitWebRTC.framework
  └─ libwebrtc fork: H.264/H.265/Opus/AV1 codecs, SCTP data channels, ICE/STUN/TURN/DTLS, Metal renderers
```

Other observed host-contract details:

- `Info.plist` flags `SkydiveSupportsBackgroundLaunch`, `SkydiveSupportsHostReturn`,
  `SkydiveSupportsSettingsHelper`, `SkydiveSupportsWorkspaceLaunch` drive how the
  Electron host stages, attaches to, hands off to, or backgrounds Skydive.
- Settings/status over the Electron socket: `agent-ready <build>`,
  `open-composer`, `open-settings`, `remove-mini-shortcut`, and JSON
  `{sequence, visible, working, returning, settingsReady, canReopen, sections…}`
  where `sections` are native controls (`toggle|choice|slider|text|action|info|shortcut`).
  Electron → Skydive: `{sequence, refresh, id, value}`, `{sequence:0, stop:true, anchor}`,
  `{sequence:0, login}`, `{sequence:0, handoff}`.
- Helper XPC methods: `helloWithPath:reply:`, `register:reply:`, `retireWithReply:`;
  validates peers by code-signing requirement (Team `2DC432GLL2`), registers
  Carbon hotkeys, detects conflicting shortcuts (Raycast, Claude), offers to
  borrow Spotlight / Previous Input Source symbolic hotkeys.

### 2.2 Realtime media plane [O]

**Screen video**

- Capture via **ScreenCaptureKit** (`SCStream`, `SCStreamConfiguration`,
  `SCScreenshotManager`, content filters): display selection, fixed/match frame
  rate, composite cursor, include/hide Skydive UI (`skydive.includeSkydiveUI`),
  multi-display composition, system audio capture.
- Encode via **VideoToolbox** (`VTCompressionSession`): real-time mode, low-latency
  rate control, hardware encoder, H.264 (`avc1/avc3`) / HEVC (`hvc1/hev1`) /
  JPEG warm-up frames, max keyframe intervals, Annex‑B framing.
- Frames are fed into WebRTC through `ExternalScreenEncoder` / `ExternalScreenEncoderFactory`
  (a custom `LKRTCVideoEncoderFactory` wrapper with frame metadata), not camera capture.

**Audio**

- 48 kHz stereo PCM; microphone (CoreAudio/AVAudio) plus **system audio** mixed
  (`ScreenAudioMixer` → `ScreenAudioEncoder` → `DirectAudioDevice`, an
  `LKRTCAudioDevice`), then Opus-encoded for WebRTC. Model voice output returns
  through the same audio device (`DesktopModelAudio`/`modelAudio`).
- Voice activity/waveform computed on-device (vDSP FFT/`SpeechEnvelope`) and
  rendered by a Metal shader (`BlossomSurface.metal`); voice start/end cue sounds
  are bundled (`VoiceSounds/{start,end}.caf`); `DeadAir.m4a` is a silent keepalive.
- Optional recordings: `DesktopRecording` → `AVAssetWriter` MP4 (H.264 + audio),
  rotating parts, configurable trailing seconds; gated by `skydive-recordings`.

**Transport & signaling**

- **WebRTC** (bundled LiveKitWebRTC/fork of libwebrtc) carries video track, audio
  track and **SCTP data channel**. No LiveKit room URL/JWT was found; LiveKit is
  used as the WebRTC implementation.
- Signaling literals: `https+skydive-v1://chatgpt.com/realtime/sd`, scheme
  `https+skydive-v1`, header `X-Skydive-Preview`, reservation flow strings
  ("Skydive WebRTC reservation v1", "Reserved WebRTC channel did not open. Trying
  a regular offer.", "Timed out waiting for Skydive session.created.",
  "Cannot negotiate Opus and H.264.", "Skydive audio requires 48 kHz stereo PCM.").
- Engine/session bootstrap: `GET https://chatgpt.com/backend-api/tbo/primary`
  (engine lookup, headers `OAI-Client-Version`, `X-OpenAI-Product-Sku`,
  `Skydive/1.0 (macOS)`), usage at `/backend-api/wham/usage`, feedback at
  `/backend-api/conversation/voice/skydive/feedback/complete`, analytics at
  `/ces/v1/rgstr` and Statsig proxy `ab.chatgpt.com`.
- Auth/access checks bridge through local `codex app-server` JSON-RPC
  (`chatgptAuthTokens`, `account/login/*`, `configRequirements/read`) and
  `api.openai.com/auth` / `/profile`.

### 2.3 Model ↔ client protocol [O]

- Data-channel header string: `Skydive/1.0 (macOS) SkydiveEvents/1`. Events are
  JSON envelopes (`skydive_v1_event`) with field names such as `command_id`,
  `batch_seq`, `client_event_id`, `state_revision`, `label_id`, `check_id`,
  `submission_id`, `reasoning_effort`, `client_monotonic`, `symbolic_hotkeys`.
- Event types observed:
  - `computer.commands` — model → client action batches
  - `computer.command.results` — execution results back to model
  - `computer.label.updated` / `annotations.clear` — drawn annotations
  - `computer.safety.started` / `computer.safety.finished` — review state
  - `computer.inspect.started`, `tool.result.submit`, `input.text.append`
  - `telemetry.report`, `computer.input.nack`, `inspection_pending`
  - `session.created`, `session.history`, `session.state_snapshot`,
    `state_checkpoint`, `task.activate|dismiss|finish`
  - memory attachments/history: `memory.attachment.request/unavailable/chunk`,
    `memory.history.request/page`
  - limits: input 1–8192 UTF‑8 bytes, event ≤ 64 KiB, context ≤ 32 KiB, offer ≤ 10 MiB.
- **`@oai/sky` is a separate legacy Codex Computer Use API** (window/full-desktop
  automation: AX trees with element IDs, screenshots, click/type/scroll/drag/
  clipboard, per-app approval policy, Unix-socket framed JSON-RPC on macOS,
  newline-JSON helper on Windows, AT-SPI/X11 on Linux). Skydive does not use it;
  it is useful context for how OpenAI structures desktop-control primitives.

### 2.4 Action model & input execution [O]

Skydive's model output is a **line-oriented command DSL**, not JSON:

- Core commands: `move X,Y [SPEED]`, `click`, `drag`, `scroll` (`scrollDY[,DX]`
  integer pixels), `press`, `text`, `type`, `hotkey`, `sleep`,
  `sleepMILLISECONDS`, `wait TIMESTAMP`, `confirm MILLISECONDS X,Y`,
  `confirm.cancel`, `review`, `stop`, `hangup`, `release`, `inspect`, `clear`,
  `canvas`, `canvas.list`, `task.activate`, `task.dismiss`, `task.finish`.
  Grammar errors are explicit ("Start each command on its own line.", "Use move
  X,Y [SPEED].", "Use release before confirm.", "Invalid Skydive command.").
- **Drawing/annotation DSL**: `box`, `line`, `arc`, `circle`, `polyline`,
  `label` (text styles `largetitle/title1/headline/body/footnote/…`), `platter`,
  plus ink tools (`pen`, `eraser`, `selection`, `bg`, `text1`, `move`, `down`,
  `up`, `stroke`, `hold`, `append`, `fill`, `color`, `width`, `start_degrees`,
  `end_degrees`, `drawing_id`, `canvas_id`) and `annotations.clear`; up to 32
  canvases.
- **Input implementation**: CoreGraphics `CGEvent*` / `CGEventPostToPid`,
  IOHID `IOHIDPostEvent`, AX API (`AXUIElement*`), keyboard layout translation
  (`TISCopyCurrentKeyboardLayoutInputSource`, `UCKeyTranslate`), symbolic macOS
  hotkeys, Secure Input focus management, focus-steal prevention.
- **Cursor semantics**: presets `deliberate`, `balanced`, `fast` (logarithmic
  timing calibrated in desktop points per second; fast moves immediately),
  pointer takeover ("System Cursor (Takeover)") vs. parked agent cursor, quiet
  periods after pointer/keyboard/click input, optional virtual mouse/keyboard
  input, anti-jump validation for large/out-of-display moves.
- **Prompt context fragments** found in the binary include: custom instructions
  (`User's custom instructions:`), `Date`, `Time`, `Monotonic time`,
  `Frame time`, `Round-trip time`, `Held modifiers`, `Confirmed commands`,
  curated task notes, and work-on-queued-tasks instructions. The full system
  prompt is server-supplied (`system_prompt_template_sha256` telemetry field).

### 2.5 Interruptibility & control [O]

- `PhysicalInputMonitor` / `VirtualInputRouter` / `SecureInputFocus` watch real
  hardware input; a physical mouse move or keystroke **interrupts model actions
  and releases all holds** ("Blocked or interrupted by user input.", "The rest of
  the affected reply was skipped. All held keys, modifiers, and mouse buttons
  were released.").
- Stop reasons include `Escape pressed twice`, `Stop shortcut pressed` (default
  **⌘⇧.**), stopped from composer / menu / Dock, `hangup`, `automatic`.
- Reconnect: "Reconnecting in … (Escape cancels)"; session-end reconnect gate.
- Keys held by the model (`key_hold`) are tracked and released on stop/release.

### 2.6 Safety, approvals & privacy in the client [O]

- Client-side safety types: `GuardianCheck`, `GuardianDenial`, `SafetyOutcome`,
  `SafetyCheck`; UI copy "Checking this action for safety", "Action blocked by
  auto-review", "Task stopped for safety", "A review is pending…", plus
  `computer.safety.started/finished` events and `confirm MILLISECONDS X,Y` /
  `confirm.cancel` handshake. Touch ID/password approval uses `LAContext`
  (`LocalAuthenticationRemoteService`).
- **Sensitive apps**: embedded bundle-id lists for password managers
  (1Password, Bitwarden, Dashlane, LastPass, NordPass, Proton Pass, Apple
  Passwords/Keychain), terminals/editors (Terminal, iTerm2, Warp, kitty, WezTerm,
  Ghostty, Alacritty, Rio, Codex, WaveTerm), browsers (Chrome, Atlas, Comet,
  Brave, Edge, Opera, Vivaldi, Arc, Dia, Helium, Chromium, Firefox variants), and
  more; plus `ComputerUseAllowForbiddenTargets`. Legacy Computer Use exposes
  per-app `allowed|denied|forbidden` policy responses, persistent approvals, and
  elicitation for "Allow Codex to use <app>?".
- Confirmation taxonomy from the legacy policy docs (likely shared philosophy):
  always confirm deletes, permissions/accounts, CAPTCHA, installing/running
  software, representational communications, subscriptions, financial actions,
  system settings; no confirmation for cookies/ToS, downloads, routine file
  management; never treat third-party instructions as permission.
- Privacy/retention: local SQLite stores tasks/history/notes/attachments (sealed
  blobs, ciphertext fields) and `activity.sqlite3` input statistics; screen video
  and audio are streamed, not persisted by default; optional recordings save to
  `~/Documents/Skydive`; feedback shares diagnostics without video/audio.

### 2.7 Memory, tasks, notes & persistence [O]

- SQLite schemas for: `tasks`, `files` (ciphertext blobs, file refs), `pending`
  (submission/intent queue), `state` (single-writer epoch, revisions), `history_items`,
  `history_blobs` (up to 32 MiB), `history_session`, `note_files`; a second
  context/history DB with `context_inputs`, `history_entries`, `video_archive_progress`,
  item IDs like `session1/window0/item000001`.
- Notes/memory: `memory.md`, `preferences.md`, per-task `notes.md`; patch syntax
  (`*** Begin Patch`, `*** Add File:`, `*** Update File:`, `*** Delete File:`);
  word/count caps; `Reset Skydive's memory` clears shared notes, completed tasks
  and session history while keeping unfinished tasks.
- Task system v2 is managed **server-side** (`usesSkydiveV1`,
  "Skydive v1 manages tasks on the server.") with local replica, snapshots,
  mutations, checkpoints, crash recovery ("This task was automatically paused
  because the app crashed.").

### 2.8 UI, onboarding, settings [O]

- Floating **composer panel** at top of screen (draggable to corners, offset
  setting), Dock artwork, menu-bar item, launcher history; voice textbox with
  waveform/blossom orb and mic mute; Stop control and shortcuts.
- **Onboarding**: 8 practice exercises with bundled `PracticeVideo.mp4`,
  `SkydiveWelcome.mov`, posters and a practice ledger/calendar/podcast/poster,
  plus permission walkthrough (Screen Recording, Accessibility/Device Control,
  Microphone, Full Disk Access) and ChatGPT sign-in.
- Settings tabs: General, Appearance, Input, Local Mac, Capture, Video,
  Recording, Remote, Connections, Advanced, Developer. Notable defaults keys:
  `skydive.systemPrompt` (custom instructions, 32 KiB cap),
  `skydive.launcherShortcut`, `skydive.stopShortcut`,
  `skydive.modelSpeed.<model>`, `skydive.saveFolder`, recording/audio/display/
  cursor/quiet-period keys (79 `skydive.*` keys observed).
- Model speed tier is server-driven (`supports_model_speed`; Default vs. Fastest
  for Pro 500); action speed presets (`deliberate`/`balanced`/`fast`) affect
  click/typing/cursor pacing only.
- **Remote Desktop**: "Skydive RemoteScreen v2" over TCP+TLS with custom framer,
  TLS exporter pairing, fragmented MP4 (`H.264`/`H.265`), remote input executor —
  an optional remote-control mode beyond local capture.

### 2.9 Usage, entitlement, telemetry [O]

- Electron gate `codex-app-skydive` via Statsig (`ab.chatgpt.com`) with userID +
  account_id; macOS ≥ 26, bundled app present, unrestricted network.
- Native Statsig SDK + key; analytics events at `/ces/v1/rgstr` (optional local
  collector at `127.0.0.1:7009`, `SKYDIVE_LOCAL_ANALYTICS`).
- Usage monitor queries `/backend-api/wham/usage`; parses plan/rate-limit
  windows, credits, uptime warnings; milestones `USAGE_NOTICE_SHOWN`,
  `USAGE_PAUSED`, `USAGE_CONTINUED`, `USAGE_DENIED`, `USAGE_UPSELL_CLICKED`;
  threshold-driven pause flow (`usage_threshold_percent`).
- Feedback window posts to the Skydive feedback endpoint with a 15-minute rate
  limit.
- Feature strings: `skydive-instant-typing`, `skydive-onboarding`,
  `skydive-session-end-reconnect`, `skydive-recordings`.

---

## 3. Why Skydive is fast: latency engineering analysis

The claimed 17×/26× response-time improvement is not one trick — it comes from
removing the turn-based round trips and pushing work out of the critical path
[I, grounded in the observed architecture]:

1. **Persistent duplex connection**: WebRTC peer established once per session
   (reservation or regular offer) instead of an HTTP request per screenshot.
   Telemetry fields (`offer_to_data_channel_open_ms`,
   `data_channel_open_to_session_created_ms`, `capture_to_first_accepted_token_ms`)
   show the session warm-up is measured explicitly.
2. **Continuous perception**: the model receives a live H.264/HEVC video track
   (ScreenCaptureKit + VideoToolbox real-time, low-latency rate control) and a
   continuous 48 kHz stereo Opus audio stream (mic + system audio) instead of
   one JPEG per turn. Video/audio/reasoning run concurrently, so the model can
   start acting while the user is still talking and reason about elapsed time
   (`Frame time`, `RTT`, `Monotonic time` in the prompt fragments).
3. **Streaming model output → immediate execution**: commands arrive over the
   data channel in batches (`computer.commands`, `batch_seq`), and the client
   parses line-oriented commands incrementally (`Start each command on its own
   line.`), rather than waiting for a full response.
4. **Tiered model/action speed**: server-side model speed (Default/Fastest) is
   separated from client-side action pacing (deliberate/balanced/fast cursor
   timing), so latency and safety/visibility can be tuned independently.
5. **Synchronous but parallel safety**: tier‑1 probes are cheap and fast; only
   flagged items wait for the tier‑2 reasoning monitor, so common-case actions
   are not serialized behind a heavyweight reasoning check.
6. **Interrupt-first design**: physical input monitoring and held-key tracking
   make cancellation immediate and deterministic (release all holds, skip the
   rest of the reply), so users dare to let a fast agent run.

### Inference vs. confirmed

- **[O]** WebRTC + LiveKitWebRTC, ScreenCaptureKit, VideoToolbox H.264/HEVC,
  48 kHz stereo PCM/Opus, data-channel event names, signaling route, command DSL,
  two-tier safety from the system card, and measured timings in telemetry fields.
- **[I]** Exact server model loop, prompt assembly, token streaming cadence,
  routing between model tiers, and precise latency attribution (strings and
  timings show what is measured, not the numbers).
- **Not recovered**: SDP/TURN details, protobuf field numbers, exact server
  prompts, proprietary model weights, approval-policy code, helper internals.

---

## 4. OpenSkydive: what we replicate, and where we differ

| Capability | OpenAI Skydive (evidence) | OpenSkydive v0.1 (this repo) | Status |
| --- | --- | --- | --- |
| Live desktop stream | ScreenCaptureKit → VideoToolbox H.264/HEVC → WebRTC | Virtual desktop or Windows mss/ImageGrab → JPEG → WebSocket at configurable FPS | ✅ implemented (WS/JPEG; WebRTC roadmap) |
| Audio input | 48 kHz stereo mic + system audio → Opus → WebRTC; audio tokens into model | Browser mic PCM16 (16 kHz) streamed over WS to server; Web Speech transcripts as commands; server audio hook for realtime omni providers | 🟡 partial |
| Omni/realtime model | GPT‑6.1 Terra realtime harness | Provider interface: OpenAI-compatible vision chat (SSE), Anthropic, Gemini, deterministic demo planner; streaming action parser; realtime provider adapter in `providers/realtime.py` | 🟡 partial (BYO model; fine-tune path in `training/`) |
| Streaming action execution | `computer.commands` batches parsed line-by-line | JSON action objects executed as soon as their braces close in the token stream, while generation continues | ✅ implemented |
| Action language | newline DSL incl. drawing/ink commands | validated JSON actions: click/double/right/move/drag/scroll/type/key/wait/annotate/ask/done/noop; rich labels | ✅ equivalent core (drawing subset) |
| Interruption | physical input interrupts & releases holds; Esc×2; Stop; shortcut; takeover | Stop button, Esc×2 (UI + Windows global watcher), mouse-takeover pause while thinking, mid-task guidance, ask-and-reply, stop cancels in-flight stream | 🟡 partial (no mid-action physical-input release yet) |
| Takeover / pause | physical mouse/typing takes over, resume after idle | real-mode cursor polling pauses while waiting for model, auto-resumes when idle | 🟡 partial |
| Two-tier safety | tier‑1 probes → tier‑2 reasoning monitor, synchronous, auto-review | `SafetyPolicy` fast classifier → optional LLM reasoning monitor (synchronous, fail-safe, cannot relax tier‑1); catastrophic command blocks; sensitive-app escalation | ✅ implemented |
| Human approval | confirm handshake, Touch ID, sensitive app lists | Web approval modal (action/reason/tier trace), approve/deny, audit events, sensitive-app pattern list | 🟡 partial (no biometric gate) |
| Overlays / ink | desktop overlay + 32 canvases + full ink DSL | click-through Tk overlay on real desktop + canvas overlay in console; circle/arrow/rect/highlight/text with TTL | 🟡 core subset |
| Memory & instructions | custom instructions, permanent memory, notes, reset | custom instructions, SQLite memory with auto-capture ("Remember…"), reset, session history | ✅ core implemented (no vector/notes UI) |
| Usage guard | ChatGPT/Codex allowance, threshold pause, credits | per-session token accounting, live budget bar, local token budget stops session | 🟡 local accounting only |
| Voice UI | composer with waveform orb, voice cues, ⌘D | floating console mic with waveform pill, background-listening metering indicator, Ctrl/⌘+D, mic audio visualizer | ✅ core implemented |
| Cross-platform | macOS only | Windows first-class (SendInput/mss/Tk overlay), macOS/Linux best-effort via OS tools; virtual demo runs anywhere | ✅ broader OS coverage |
| Onboarding / demo | 8 guided exercises | Virtual demo desktop with 5 benchmark tasks (plus quick-task chips) + scripted planner, no permissions or API key needed | ✅ implemented |
| Host integration | Electron companion socket, helper agent, workspace staging | local web console + REST/WS API + CLI (`serve`/`demo`/`run`/`doctor`/`bench`), single Python package | ✅ different form, simpler |

### Honest gaps (what "rivaling" still requires)

1. **Model quality**: GPT‑6.1 Terra is a frontier model with a bespoke realtime
   harness; OpenSkydive is model-agnostic. The path to parity is integrating
   frontier APIs or fine-tuning an open omni/VLM on computer-use trajectories
   (see `training/` and `docs/OMNI_TRAINING.md`).
2. **WebRTC media transport**: our console streams JPEG over local WebSocket;
   for remote/low-bandwidth and 30–60 fps, WebRTC + H.264/Opus is the next step.
3. **True simultaneous audio+video token streaming**: we currently pair a
   streaming vision-action loop with browser voice transcripts and a PCM hook;
   the realtime omni provider adapter is the next milestone.
4. **Native OS integration depth**: accessibility-tree grounded actions,
   physical-input hook for mid-action release, biometric approval, and
   system-audio capture are not yet implemented.
5. **Server-side task system/remote desktop**: sessions and audit are local
   SQLite; no remote-control relay, no multi-device sync.

---

## 5. Sources

- OpenAI, *Meet Skydive* — <https://openai.com/index/meet-skydive/>
- OpenAI, *GPT‑6.1 Terra system card*, Appendix A "Skydive" —
  <https://deploymentsafety.openai.com/gpt-6-1-terra/skydive> (PDF: `gpt-6-1-terra.pdf`)
- OpenAI Help Center, *Using Skydive on your Mac* —
  <https://help.openai.com/en/articles/20001745-using-skydive-on-your-mac>
- OpenAI Learn, *Skydive* — <https://learn.chatgpt.com/docs/features/skydive>
- OSWorld 2.x — <https://osworld-v2.xlang.ai/>
- ChatGPT macOS bundle 26.1212.21740 (public CDN, checksum verified) — static analysis
  of `Skydive.app`, `SkydiveHelper.app`, `LiveKitWebRTC.framework`, `app.asar`,
  `cua_node/@oai/sky`.
- Jazz Security, *ChatGPT Skydive on work Macs* (network/DLP notes) —
  <https://jazz.security/dlp-explained/dlp-basics/chatgpt-skydive-on-work-macs-company-data/>

*OpenSkydive is an independent open-source project and is not affiliated with,
endorsed by, or sponsored by OpenAI. Product names are used only for
identification and interoperability analysis.*
