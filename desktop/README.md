# Desktop HUD and local service

The [quickstart](../QUICKSTART.md) covers the reference deployment. This page lists the desktop launch modes and how to check an existing setup. Run commands from the repository root. Electron connects to a local Python daemon, which can call a compatible service directly or use an OpenSkydive gateway.

```bash
npm --prefix desktop ci
npm --prefix desktop run start:virtual
```

Use a Python environment with OpenSkydive installed. Activate that environment, use the repository's `.venv`, or set `OPENSKYDIVE_PYTHON`. Check `OPENSKYDIVE_GATEWAY_URL`, `OPENSKYDIVE_GATEWAY_TOKEN`, and saved settings before launch. The HUD can reuse a compatible running daemon. Environment variables only reach a newly started process. Fully quit the application from the tray before switching desktop targets.

| npm script | Desktop and intended use |
| --- | --- |
| `start:virtual` | Virtual desktop with vision-only input and the selected model or gateway. Start here for model tests. |
| `start:demo` | Virtual desktop with a built-in script. Checks the UI and action pipeline only. |
| `start:vision` | Real screen with vision-only input. Choose Guide or Strict before starting a task. |
| `start` | Real screen with saved settings and shortcut preferences. |
| `start:remote`, `start:remote:vision` | Real screen with the HUD visible to capture. The latter enables vision-only input. **Screen sharing and model screenshots may expose task text and confirmation prompts.** |

## Ordinary desktop startup

Run `npm start` from the repository root or the `desktop` directory. This opens the real desktop with your saved settings. The model gateway runs separately. Under Observation and execution, turn off Vision only to configure control assistance and L0 shortcuts independently. Continuous sessions can use controls for verification. Native Windows clicks require turn-based inference and a policy that allows input.

A standalone launch such as “open the browser” can use L0 when enabled. A request to click a taskbar icon or open a browser and search goes to the model. The optional launch-and-type macro requires a recognized editor. With L0 off, the local command matcher skips initial tasks and corrections, including arrow guidance. The client continues to enforce read-only, target and input restrictions.

Open the HUD history to check the selected planner and its first proposed action for each task or correction. A local shortcut shows L0. The next entries identify a rejected target, a request for approval or an attempted action. A proposal alone cannot establish that an application received input.

Windows control hints have a separate switch. Save the action connection first and check Data destinations before enabling sharing. Up to 48 filtered foreground names, roles and centers can accompany an action request. Changing the recipient or enabling Vision only clears consent. See the [Windows trial and recovery options](../QUICKSTART.md#windows-control-assistance).

For local development, plain `npm start` can read an untracked `desktop/.env.local`. To make the same windows visible locally and over remote desktop, use these entries only if you trust everyone who can see the screen:

```dotenv
OPENSKYDIVE_HUD_ALLOW_CAPTURE=1
OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE=1
OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE=1
```

Screen capture can now include task text, approvals, annotations and visible settings. Sharing settings also requires sharing the HUD. Remove these three entries and fully quit and restart to restore protection. The file also accepts `OPENSKYDIVE_HOME` and `OPENSKYDIVE_PYTHON` (paths relative to `desktop` or absolute), and `OPENSKYDIVE_DAEMON_PORT`. Environment variables take precedence. An explicit `OPENSKYDIVE_HOME` or a named launch script skips these local preferences entirely.

On Windows the local runtime masks the shared HUD in its own screenshots. Remote viewers still see the orb, task text and approval prompts. If the orb covers a target, move it before retrying. The HUD mask does not hide other windows or protect recordings made by other programs.

The ordinary `npm start` launches the Python daemon. To use local refinement, enable **Holo** in Settings, enter a local checkpoint directory and select precision and loading mode. Follow the [dual NF4 setup](../docs/V4_LOCAL.md#optional-dual-nf4-experiment) for merged 4-bit weights. The **Auto** precision option reads `OPENSKYDIVE_HOLO_4BIT=1` from the startup environment or the same preferences file. The daemon starts a separate local process in its Python environment. The HUD opens independently. The settings panel shows loading stages, memory use, last query time and controls to load, restart or release the model. Unloading suspends automatic loading for this run.

The expanded HUD shows Holo's current state and lookup count. Open the badge for Settings. After an unexpected process exit, automatic operation permits one fresh load. The failed request is discarded. Check the reported stage and numeric error codes if loading fails again. Manual mode leaves restart decisions to the user.

For an import failure, check the Python version and package shown in Settings against the interpreter on the terminal's `starting local daemon` line. The worker uses that same interpreter. A different shell's `python` or `pip` may use another environment. Select an existing GPU environment with `OPENSKYDIVE_PYTHON` in `desktop/.env.local` and fully exit the tray app before restarting. The [optional Omni dependencies](../pyproject.toml) include the required PyTorch and Transformers packages. The Qwen stage requires `Qwen3_5ForConditionalGeneration`. Windows error 1455 indicates a system commit limit. Free system memory before retrying. Reloading from Settings uses the current interpreter.

For the optional [DeepSeek Flash desktop route](../QUICKSTART.md#test-deepseek-flash-with-the-direct-api), select A Direct and the official DeepSeek endpoint. Choose the experimental Flash output, save, and reopen the diagnostics after a task. It shows timing and evidence for the last eight turns. A model list probe cannot verify localization quality.

## Configure the connection in one place

1. At the top of Settings, choose **A. Turn-based inference** or **B. Continuous sessions**. A offers Direct API and Step gateway. B offers Continuous stream and Realtime compatibility. In Continuous stream choose keyboard, native audio, streaming ASR at the gateway, or a separate streaming recognizer. Follow the [local setup](../QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu) for loopback addresses and the virtual test.
2. Use the [configuration matrix](../docs/ROUTES.md) to select the service and input. Start with keyboard-only input to check the vision path. Configure speech, narration, observation, and execution on the same page. Connection tests run on demand.
3. Review data destinations and choose the execution policy. Stop any active task before saving connection changes. Save and reopen the microphone after changing presets. If another client changed the settings, reopen the window and review the current configuration.

For CPU speech recognition under A Direct, A Step or B Continuous, choose **Use local ASR** next to Voice input and save. The daemon starts SenseVoice and Silero VAD with the client or reuses an existing streaming recognizer on port 17881. **Test streaming transcription** opens a session without microphone data. See [local ASR setup](../QUICKSTART.md#independent-streaming-asr-for-either-a-preset) for dependencies, model download and standalone operation.

In Continuous stream, enabling the microphone also authorizes screen updates between tasks. Stop the microphone to close the session. Independent ASR receives audio only. Its final text and the screen stream go to the policy gateway. A partial transcript can trigger a stop. It cannot authorize another action. Native speech bypasses transcription and requires confirmation for every real input.

The remote npm scripts share the HUD only. The [Holo launcher’s remote mode](../docs/VLLM.md#remote-desktop-visibility) also shares Electron annotations so Guide markers can appear on the remote screen. Settings keep their OS capture protection unless you add `-ShareSettings` to `-Remote`. This exposes visible configuration fields for the current launch.

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | Focus text input |
| `Ctrl/Cmd + Shift + V` | Toggle speech input |
| `Ctrl/Cmd + Shift + X` | Stop and discard pending speech |

## Development

Run `npm --prefix desktop run typecheck` and `npm --prefix desktop run build:web` after UI changes. For connection or audio routing changes, also run `node --experimental-strip-types desktop/tests/voice-input.test.mjs`.

Check launch arguments in the [main process](electron/main.cjs) and input and status handling in the [HUD](src/hud/HudApp.tsx). Keep provider inference and permission decisions in their respective Python modules.
