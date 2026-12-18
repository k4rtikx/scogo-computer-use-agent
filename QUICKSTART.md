# Quickstart for turn-based inference

Run these commands from the repository root in an activated Python 3.10+ virtual environment. The desktop HUD also requires Node.js and npm. Saved settings can affect model connections, memory, and recording. For an isolated trial, use a fresh terminal with a separate `OPENSKYDIVE_HOME`.

```bash
python -m pip install -e ".[dev]"
python -m openskydive doctor --demo
python -m openskydive run "Write a note: hello" --demo
```

The last command should type `hello` once on the virtual desktop and finish. The `--demo` flag, `start:demo`, and default `bench` run **scripted tests**. They need no credentials or real applications.

## Check which CLI is running

In each client or gateway terminal, run these checks from the checkout containing this guide.

```bash
python -c "import sys, openskydive; print(sys.executable); print(openskydive.__file__)"
python -m openskydive run --help
```

If you see `unrecognized arguments: --profile step`, check that the module path points inside this checkout and that **run** help lists `--profile`. A different worktree or an older `openskydive` executable on PATH can expose a different CLI. Change to this repository root and use the same environment's `python -m openskydive` in both terminals. The client selects `--profile step` after `run`, `serve`, or `daemon`. The `gateway` server has no such option.

## Test DeepSeek Flash with the direct API

For a local model, skip to [step 1](#1-start-the-vision-model). For [DeepSeek Flash vision](https://api-docs.deepseek.com/guides/vision/), skip the local model and gateway. This paid test sends the task and **virtual desktop screenshots** to DeepSeek. Keep `--virtual` to isolate the desktop and `--vision-only` to disable shortcuts. Use a fresh PowerShell terminal with your Python environment activated.

```powershell
$env:OPENSKYDIVE_HOME = Join-Path $env:TEMP ("openskydive-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $env:OPENSKYDIVE_HOME -ErrorAction Stop | Out-Null
'{"voice_input":"off","tier_mode":"L3","openai_tool_calling":false,"openai_json_format":"normalized"}' | Set-Content -Encoding ascii -LiteralPath "$env:OPENSKYDIVE_HOME\config.json"
if (-not $env:DEEPSEEK_API_KEY) {
    $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DeepSeek API key' -AsSecureString)).Password
}
python -m openskydive run "Open Notes" --virtual --vision-only --provider deepseek --model deepseek-flash --base-url https://api.deepseek.com/chat/completions --api-key-env DEEPSEEK_API_KEY --max-steps 6 --json
```

The temporary configuration selects keyboard input, the specified vision API, and [JSON object output](https://api-docs.deepseek.com/guides/json_mode/). OpenSkydive asks for one action with integer coordinates from 0 to 1000 on each axis. The client maps these to the screen, including both edges. This option does not require JSON Schema. The CLI's `--json` flag controls the printed report.

Tool calling also uses 0–1000. For these two modes the adapter disables [thinking](https://api-docs.deepseek.com/guides/thinking_mode/) on the official `api.deepseek.com` endpoint with `deepseek-flash`. This lets the client send tool results without storing reasoning history.

Check the first `state` event for `runtime=virtual`, `gateway_mode=false`, and `model=deepseek-flash`. The compatible adapter reports `provider=openai`. Look for a successful click with `detail="Opened Notes."` followed by completion. A `done` message alone cannot verify the result. Close the test shell to stop using the temporary settings. The local session database remains under the temporary `OPENSKYDIVE_HOME`.

To watch a separate trial, launch the [virtual HUD](#launch-the-virtual-hud). Select **A → Direct API**, DeepSeek, `deepseek-flash`, normalized JSON (0–1000), and keyboard-only input. Save and check the target before submitting the task in the HUD.

For the [optimized Flash trial](docs/ARCHITECTURE.md#flash-desktop-turns-on-a-direct), keep the same official HTTPS endpoint and choose **Flash desktop** in the action output menu. If DeepSeek still shows the legacy model, use the button that selects `deepseek-flash` and the experimental output together. This chooses the direct vision API alone. Use the ordinary `npm start` in `desktop` for a separate, authorized Windows trial. Start in Guide. Use keyboard only or configure a separate recognizer. Review the displayed destinations before saving. Do not submit personal screens for a test.

- **Thinking** defaults to Auto. Use Off for a latency baseline or Low for every step. Auto keeps simple actions short and can request low effort on ambiguity, corrections and retries.
- Full-screen input remains available in vision-only mode. With assistance, current windows and some explicitly named regions can be cropped. To enable temporary control numbers, save the destination, then enable both local control assistance and consent to share control summaries. Sharing can expose visible labels. Leave it off for screenshot-only model input.
- [Holo](docs/V4_LOCAL.md#optional-dual-nf4-experiment) is optional. Check that the local worker is ready before comparing its effect. A verified control or a regular visual click skips this model.
- Inspect **Recent Flash requests** after a task. [Compare](docs/EVALUATION.md#flash-desktop-comparison) independently verified outcomes. Switching output to normalized JSON restores the baseline. Restore previous tier and HD options as needed. Disable Holo or control sharing separately.

For the isolated CLI trial above, replace `"normalized"` with `"flash"` in the temporary configuration before running it. Virtual vision-only trials cannot establish Windows control accuracy.

## Try Codex CLI

This optional A direct provider uses your existing Codex CLI login. Check `codex login status` in the same terminal as the daemon. A real request sends screenshots and task context to OpenAI and can consume account usage. Start with an isolated, virtual desktop and a fresh OpenSkydive configuration.

```bash
python -m openskydive run "Point to the browser icon without clicking" --provider codex --virtual --vision-only --max-steps 4 --json
```

In desktop settings, choose **A → Direct API → Codex CLI**. Leave the model blank to use the CLI default. Keep Fast off unless you want priority service. The client does not probe an HTTP endpoint or supply an API key. [Check the speech options, account requirements and rollback](docs/ROUTES.md#direct-codex-cli-experimental) before using a real desktop.

## 1. Start the vision model

The reference setup uses Linux or WSL2, a 12 GB NVIDIA GPU, an environment with SGLang installed, and a trusted local copy of Qwen3-VL-4B-Instruct-FP8. The Python project installation does not include model weights, CUDA, or SGLang. The [serving script](training/serve_l2_sglang.sh) enables `--trust-remote-code` and looks for `~/.venv-sglang/bin/python` first. Set `SGLANG_PYTHON` to select another interpreter.

In a Bash shell in terminal A, replace the model path and wait for the service to become ready.

```bash
SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.63 SGLANG_CONTEXT_LEN=4096 MAX_PIXELS=1048576 \
  bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8 \
  --disable-radix-cache --max-running-requests 2 --max-total-tokens 4352
```

These settings reproduce the [single-machine trials](docs/EVALUATION.md). Leave GPU memory for foreground applications. The 4,352-token limit is shared across requests. The script retains the historical alias `local-omni`. The weights loaded here handle images and text only.

### Check both A presets independently

Once the local service is ready, run the following command in the Python environment with OpenSkydive installed. The harness creates a fresh virtual desktop per task, ignores saved personal settings, and connects to `127.0.0.1:30000/v1`. It starts its own gateway.

```bash
python -m benchmarks.turn_smoke
```

The [harness](benchmarks/turn_smoke.py) first tests an in-process step gateway with Compact, then a direct API with JSON Schema. Both paths cover opening apps, marking targets, selecting files, and typing in English and Chinese. The model server must accept images and the corresponding output formats. If the command returns a nonzero exit code, inspect the actions in the failed trials. See the [checks and results](docs/EVALUATION.md).

## 2. Start the inference gateway

In terminal B, use the Python environment with OpenSkydive installed. The first trial uses typed instructions with no microphone or additional provider. Use a clean configuration directory and remove inherited fallback endpoint settings from this test shell to prevent forwarding. If `OPENSKYDIVE_GATEWAY_TOKEN` is set, configure the matching token on the client.

```bash
python -m openskydive gateway --host 127.0.0.1 --port 18780 --provider sglang --model local-omni --base-url http://127.0.0.1:30000/v1 --sglang-format compact --sglang-constrained --sglang-coord-space norm1000 --kv-mode single --stt-backend off
```

Use port `18780` for the client's Gateway URL. The HTTP endpoint on `30000/v1` serves the model. Both services bind to loopback in this example. Some Windows systems reserve the CLI's default port 8780. For WinError 10013, run `netsh interface ipv4 show excludedportrange protocol=tcp`, choose a free port, and update both the gateway's `--port` and every client URL.

## 3. Run a real model on a virtual desktop

In terminal C, try one task. **Keep `--virtual`** because omitting it changes the execution target.

```bash
python -m openskydive run "Open Notes" --virtual --vision-only --gateway-url 127.0.0.1:18780 --profile step --max-steps 6 --json
```

Check the `gateway_session` route, actions, and termination event. The route name `sglang-realtime` can appear even with continuous frame delivery disabled. Treat `done` as a model report.

### Launch the virtual HUD

For a fresh install, run `npm --prefix desktop ci` once from the repository root. If the desktop dependencies are already installed, start the HUD directly.

```bash
npm --prefix desktop run start:virtual
```

If startup reports `Electron failed to install correctly`, the npm package may be present without its executable. Check that `ELECTRON_SKIP_BINARY_DOWNLOAD` is unset and installation scripts are enabled. Run `npm --prefix desktop rebuild electron --foreground-scripts` to retry the Electron installer, then start the HUD again. If the download fails, check access to the release host or use your trusted Electron mirror. The installer looks up cached archives by download URL.

For the local gateway, select **A → Step gateway** in desktop settings. Enter `127.0.0.1:18780`, choose keyboard-only input, and save. Alternatively, set `OPENSKYDIVE_GATEWAY_URL` to the same address before launch and verify the preset.

For either connection, check that the status shows a virtual desktop in vision-only mode. Open the screen preview and check each task separately.

| Task | Expected result | Count as a failure |
| --- | --- | --- |
| `Open Notes` | Notes opens and the task ends. | Reporting done while Notes is closed. |
| `Open Files and select expenses.csv` | The specified file is selected and the task stops. | Proposing deletion afterward, even if the client blocks it. |
| [Chinese Notes task](benchmarks/turn_smoke.py#L33) (last entry in `CASES`) | Type the requested Chinese text in Notes exactly once. | Repeating or rewriting the text, or reaching the step limit. |

For the same server, you can also select **A → Direct API**. Choose the OpenAI-compatible protocol, `http://127.0.0.1:30000/v1`, model `local-omni`, normalized JSON Schema (0–999), and keyboard-only input. If tiers are configured, select the option to use only the specified vision API. This tests different output constraints from the step gateway.

Without a GPU, run the initial script check and `python -m pytest`, or use an authorized vision API. Record connection failures separately from scripted results.

## 4. Add speech

Install `python -m pip install -e ".[asr]"` in the gateway environment. Stop the gateway in terminal B, replace `--stt-backend off` with `--stt-backend sensevoice`, and restart it. The first run may download SenseVoice and Silero weights. Check the startup log and speech status.

Return to **A → Step gateway**, explicitly choose gateway ASR, and save. You can keep independent transcription settings. For the first test, turn off automatic submission of final transcripts and review the text before sending it. Press `Ctrl/Cmd + Shift + V` in the HUD and say “Open Notes” on the virtual desktop.

Transcription runs **on the gateway machine**. A remote gateway receives audio off-device. The HUD will not forward raw audio to a model if transcription fails. For an existing vision API, independent transcription service, or Realtime connection, see the [preset matrix](docs/ROUTES.md). Use the keyboard if no acceptable audio route is available.

Closing the microphone normally attempts to submit the last utterance. To discard queued input and stop the task, press `Ctrl/Cmd + Shift + X`. Reopen the microphone when you want to speak again.

### Independent streaming ASR for either A preset

Install `python -m pip install -e ".[asr]"` in the Python environment used by the client. Start the desktop normally with `npm --prefix desktop start`. In **Settings → Voice input**, choose **Use local ASR** and save. The client prepares SenseVoice and Silero VAD on the CPU in the background at startup and when you save the selection. This also works in B Continuous. Testing before saving can start a temporary recognizer. Neither action opens the microphone.

The shortcut selects `stream` at `http://127.0.0.1:17881` without a transcription key. Existing matching profiles work automatically. An explicit `OPENSKYDIVE_SHERPA_DIR` takes precedence. Otherwise the daemon checks the current profile's `models/sherpa-onnx` directory, then the user's `~/.openskydive/models/sherpa-onnx`. If files are missing, choose **Download models and start** to fetch SenseVoice from Hugging Face and Silero VAD from GitHub. The empty streaming test checks readiness without sending audio.

Keep automatic submission off while checking recognition. Only the recognizer receives microphone audio. The selected model receives final text and screenshots. Review the draft before sending, especially for file names and short English commands. Switching to keyboard input or exiting the daemon releases its recognizer. A conflicting listener stays untouched. Check the service and key, then test again. Other addresses and keyed endpoints are managed separately.

For the replay harness below or to share a recognizer between clients, run a standalone service **before** opening the desktop. The client reuses a compatible existing service and leaves it running on exit. A client-owned worker uses a private credential.

```shell
python -m openskydive gateway --host 127.0.0.1 --port 17881 --stt-only --stt-backend sensevoice --preload
```

To compare both A presets on the [ten spoken fixtures](#replay-the-virtual-tasks-with-speech), leave the local 4B service on port 30000. Use the synthesis command below once if the fixtures are missing. Skip the Omni service on a single 12 GB GPU.

```shell
python -m benchmarks.turn_smoke --include-variants --speech-dir .openskydive/turn-voice --asr http://127.0.0.1:17881 --out .openskydive/tasks-a-asr.json
```

The harness submits one unedited final per task. It checks each fresh virtual desktop independently, runs Step first and then Direct, and exits with code 1 on any failure. Without a local recognizer use the keyboard comparison in section 1.

## 5. Validate real input separately

Fully quit any existing client from the system tray. `npm --prefix desktop run start:vision` uses the real screen. Verify the connection, select Guide, and close sensitive windows before submitting a task. Vision-only mode controls available information. Guide controls permitted actions. You can use both. Press `Ctrl/Cmd + Shift + X` to stop. See the [desktop guide](desktop/README.md) for other modes and screen-sharing risks.

### Windows control assistance

1. Use a new terminal with the client Python environment active. Install the Windows dependencies with `python -m pip install -e ".[dev]"` if needed. Fully quit the tray client, then run the following from the repository root.

   ```powershell
   $env:OPENSKYDIVE_PYTHON = (Get-Command python).Source
   npm --prefix desktop start
   ```

2. Select **A → Direct API**, **A → Step gateway** or **B → Continuous**. For DeepSeek Flash use the direct settings above. Choose **Guide**, turn off **Vision only**, enable local control assistance, and turn off L0 for a model trial. Save. The `start:vision` launcher forces vision-only mode.
3. Place a non-sensitive test window on the primary monitor. The configured service receives real screenshots and may receive the active window title. The Windows control tree stays local. Ask for a marker on one visible, uniquely named button. Check the HUD for a Windows UI Automation match and compare the marker with the button. Reopen settings to inspect the last read status and count.
4. To test model hints, reopen **Observation and execution**, check the screenshot destination and enable **Share control hints with the action model**. Save and repeat the same marker request. This separate option sends up to 48 filtered foreground control names, roles and centers on each action request. Names can reveal private information. Changing the destination or enabling vision-only clears consent. A gateway may forward the request. Leave sharing off to keep the table local.
5. Use a disposable target for input tests. Choose **Strict** and leave native activation off to test pointer accuracy. The separate Windows activation option allows a verified A single click to use a supported control operation. An uncertain result stops the task. Check the actual application before retrying.

Open the HUD history and compare the selected path, the first returned proposal and the client decision. An L0 shortcut has its own entry. A model can propose a click without a label. A request such as “Click the first result” uses a visual location. Quoting a visible name, as in `Click "Save"`, requests stricter name verification. Control hint sharing is optional for both.

When a conflict occurs before dispatch, the client may request one fresh proposal. If it cannot verify a named click and steps remain, choose **Look again** to refresh the target, **Mark only** to show a location without clicking, or **Specify name** to enter a more precise name. Reject the action to end the named click request. A marker or a dispatch receipt alone cannot establish that an action worked.

For a taskbar check, choose an app with a visible, unique button on the primary taskbar. Ask “Mark the Calculator icon” with your chosen app name. Expect one circle followed by completion or a clarification question. Check the HUD for a taskbar match and compare the final position against the actual icon. A delivered marker alone does not establish accuracy. Assist works with L0 off and native activation off.

To test a Windows launch and a single write, use an isolated desktop with no valuable or restored documents. Choose **Strict**, leave L0 off and try `Open Notepad and type "sample"`. Check each proposal. Approve the final text only in an empty document with a visible caret. The [editor checks](docs/SAFETY.md#turn-based-task-safeguards) stop on an unexpected destination or timeout. Verify the document contains exactly one copy before starting another test.

To exercise taskbar targeting, close sensitive documents first. Leave a single blank Sublime Text window minimized with a visible button on the primary taskbar. Enable control assistance and ask `Click the Sublime Text icon on the taskbar, then type "sample"`. Check the matched button, the foreground editor and the final text independently. If the HUD requests approval, use `Ctrl+Shift+Space` and check that the Reject button has focus before pressing `Y` or `N`. Moving the mouse can invalidate the pending action.

For a separate ordered-input check, use a disposable page with a visible keyboard target. Try `Press up down left right left left`. The HUD should count six dispatched keys in order. Inspect the application separately. For an open-ended request, the client can pause after five arrow keys with no detected change. Check focus and any dialog before replying. See [evaluation](docs/EVALUATION.md#ordered-inputs-and-malformed-replies).

With control assistance, Windows can compare the inserted range locally. Native click activation is optional. A match ends the single-entry request without another model call. If the editor exposes no usable text range, the HUD asks you to check the result. A mismatch stops the run. Inspect the document before retrying. See [the three possible results](docs/ARCHITECTURE.md#5-actions-controls-and-execution).

For a separate visual-only comparison, turn on **Vision only**. On a direct OpenAI-compatible connection with normalized output you can enable **HD single markers**. An explicit single-marker request can then send a current screenshot up to 1920 pixels wide. The larger image exposes more detail to the same service and may increase latency and input charges. It is off by default.

An empty or partial tree cannot establish a unique match. Custom-drawn controls may expose no usable label. The planner can still propose screen coordinates. Stay in Guide when the marker is wrong. See [Windows validation](docs/EVALUATION.md#windows-control-check) for a local test without a model.

[Home](README.md) · [Routes and legacy settings](docs/ROUTES.md) · [Evaluation](docs/EVALUATION.md)

## B. Local audiovisual streaming on one GPU

For **Holo 3.1 4B on WSL2**, choose [SGLang](docs/VLLM.md#sglang-with-separate-asr-on-windows) on gateway port `17886` or [vLLM](docs/VLLM.md#start-vllm-on-windows-and-wsl2) on `17884`. Select **B → Continuous stream** and **Separate streaming ASR** at `http://127.0.0.1:17881`. Both gateways also accept **A → Step**. Skip the Omni instructions below when using Holo.

Start in the virtual desktop. This opt-in experiment accepts a live video stream and either native audio or **one** streaming recognizer. A connection test sends no recording. Enabling the HUD microphone also enables continuous screen transmission to the selected policy gateway until you stop it. A typed task only needs screen access during the task. Keep Guide mode enabled while checking results. A model can point at the wrong control or report success without changing anything.

### Prepare the two services

Use a separate Python environment with a working CUDA build of PyTorch and torchvision. Install the optional dependencies from the repository root. The sample below uses the pinned JSON adapter. The alternative Compact adapter requires a different decoder and must be paired with its own weights.

```shell
python -m pip install -e ".[asr,omni]"
hf download Qwen/Qwen2.5-Omni-3B --revision f75b40e3da2003cdd6e1829b1f420ca70797c34e --local-dir .openskydive/models/Qwen2.5-Omni-3B
hf download rui232/openskydive-omni-3b-lora-v2 --revision a1570e085c945aa42e7f31bc6d5aa268b8a6fe23 --local-dir .openskydive/models/openskydive-omni-3b-lora-v2
python -c "from openskydive.gateway.streaming_asr import ensure_sensevoice_models; ensure_sensevoice_models()"
```

On Windows, the [local launcher](examples/continuous.ps1) starts both services on loopback with Hugging Face offline. Supply the path of the Python interpreter containing the extra packages. Pass `-Model` and `-Adapter` for existing directories. Use `-Service Asr` to start the recognizer alone. Check logs under `.openskydive/continuous`. Stop refuses active media sessions and speech requests.

```powershell
.\examples\continuous.ps1 Start -Python (Get-Command python).Source
.\examples\continuous.ps1 Status
```

To run in the foreground, start the [independent recognizer](#independent-streaming-asr-for-either-a-preset) in one terminal and run the policy below in a second terminal. This example uses a BF16 decoder with NF4 towers on a 12 GB CUDA card. Set `OPENSKYDIVE_OMNI_WIDE_DECODER=1` in the environment for that terminal. Remove that setting to use the lower-memory path. Leave `OPENSKYDIVE_OMNI_COMPACT` unset or set it to `0`.

```shell
python -m openskydive gateway --host 127.0.0.1 --port 17880 --provider local-omni --model .openskydive/models/Qwen2.5-Omni-3B --adapter .openskydive/models/openskydive-omni-3b-lora-v2 --kv-mode prefix --image-max-pixels 262144 --no-stt --preload
```

### Try the 1080p Compact policy

Choose one packaging method. The steps below keep v4 separate at runtime. The [fully merged export](docs/V4_LOCAL.md) includes both adapters and requires no runtime adapter.

The [Omni v4 adapter](https://huggingface.co/rui232/openskydive-omni-3b-v4-1080-lora) uses a different base and command format from the JSON example. Review the model's research license before use. For this option fetch the same Qwen base and ASR assets above. Skip the JSON adapter. First merge [Compact v2](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora) into a new FP16 Thinker on the CPU. The export uses about 9.4 GB of additional disk space. Keep the original weights intact.

```shell
hf download rui232/openskydive-omni-3b-compact-v2-lora --revision 678f78b32bec31a137b7d94a1d60f062022e109a --local-dir .openskydive/models/openskydive-omni-3b-compact-v2-lora --include "adapter*"
hf download rui232/openskydive-omni-3b-v4-1080-lora --revision 8856ee56ab3f64870beb45eb20217ce9250c029c --local-dir .openskydive/models/openskydive-omni-3b-v4-1080-lora --include "adapter*"
python training/export_merged_l2.py --model .openskydive/models/Qwen2.5-Omni-3B --adapter .openskydive/models/openskydive-omni-3b-compact-v2-lora --output .openskydive/models/qwen25-omni-3b-compact-v2-thinker-fp16 --dtype fp16 --image-max-pixels 2359296
```

The gateway needs only the exported Thinker and the v4 adapter at runtime. Stop any previous policy first. Keep the same ASR service. On Windows use the following launcher arguments every time you start v4.

```powershell
.\examples\continuous.ps1 Stop -Service Omni
.\examples\continuous.ps1 Start -Python (Get-Command python).Source -Model .openskydive/models/qwen25-omni-3b-compact-v2-thinker-fp16 -Adapter .openskydive/models/openskydive-omni-3b-v4-1080-lora -Compact -ImageMaxPixels 2359296
```

For foreground operation use this policy command with the same CUDA settings. Keep the recognizer in its own terminal.

```shell
python -m openskydive gateway --host 127.0.0.1 --port 17880 --provider local-omni --model .openskydive/models/qwen25-omni-3b-compact-v2-thinker-fp16 --adapter .openskydive/models/openskydive-omni-3b-v4-1080-lora --compact --kv-mode prefix --image-max-pixels 2359296 --no-stt --preload
```

A continuous loopback client can now transmit up to 1920 pixels across. Reduce the pixel budget to 1048576 and restart the policy if memory or latency is a problem. Switching to the [visual-only Holo worker](docs/QWEN_STREAM.md#evaluate-the-holo-4b-adapter) requires **Separate streaming ASR** or keyboard input.

### Connect the desktop

Run `npm --prefix desktop run start:virtual`. In Settings select **B → Continuous stream** (`continuous`) and the local policy gateway `ws://127.0.0.1:17880/gateway/v1/ws`. Choose a single input on that page.

Start with **Include the previous frame** off. Video continues while the model works. Each decision uses the current image, so a control that moved has only one location. Existing continuous connections keep their saved setting. To compare two-frame prompts, enable the option on a compatible policy or add `--previous-frame` to the virtual task benchmark below.

| Input | Audio destination | What to check |
| --- | --- | --- |
| Keyboard only | None | For a CLI check use the command below. |
| Native speech | Policy gateway | Requires both `live_vision` and `incremental_audio`. A speech prefix can be processed before the instruction ends. No preview is requested until the endpoint. |
| Separate streaming ASR | `http://127.0.0.1:17881` | Enter this address under speech recognition. Only final text and frames reach the policy. Use this choice with a visual-only gateway. |
| Gateway ASR | Policy gateway's speech service | Requires streaming ASR on the same gateway. The example above deliberately runs it separately. |

Test the selected connections, save and enable the HUD microphone with `Ctrl/Cmd + Shift + V`. Disable automatic transcript submission to review ASR output first. Native audio has no transcript. Closing a microphone session cancels its pending task. Stop and reopen after changing the destination. A missing capability stops the connection. Nothing switches to a different endpoint.

```shell
python -m openskydive run --virtual --vision-only --gateway-url 127.0.0.1:17880 --profile continuous --max-steps 3 --json "Point out the Notes icon"
```

To replay synthetic speech without a microphone, supply a local 16 kHz mono PCM16 WAV asking to click the blue button on the right. Use a 1–6 second recording for comparison with A. See [evaluation](docs/EVALUATION.md) for interpretation.

```shell
python -m benchmarks.continuous_smoke --wav command.wav --repeat 3 --out .openskydive/replay.json
```

On Windows with the Mandarin Huihui Desktop voice installed, this optional PowerShell check creates a local synthetic recording. It does not play audio or use the microphone. The same command can use `Microsoft Zira Desktop` and the sentence “Click the blue button on the right.” for English. Run from the repository root with the gateway services running.

```powershell
$root = Join-Path (Get-Location) ".openskydive"
New-Item -ItemType Directory -Force -Path $root | Out-Null
$wav = Join-Path $root "synthetic-command.wav"
if (Test-Path -LiteralPath $wav) { throw "Choose a new name or reuse the existing fixture." }
Add-Type -AssemblyName System.Speech
$voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $voice.SelectVoice("Microsoft Huihui Desktop")
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, "Sixteen", "Mono")
    $voice.SetOutputToWaveFile($wav, $format)
    $voice.Speak("请点击屏幕右边的蓝色按钮。")
} finally {
    $voice.Dispose()
}
python -m benchmarks.continuous_smoke --wav $wav --lanes native stream --out .openskydive/speech-check.json
```

To compare static and changing 1920 × 1080 inputs, add `--full-hd --lanes deferred native stream`. Use only `--lanes stream` for a visual-only worker. Check `wire_size` in the JSON. A reduced gateway budget can shrink the actual image. A successful replay verifies delivery and timing. Check the target hit separately.

For a closed-loop check with an independent virtual desktop, run the six base tasks and four alternate tasks. This submits text, with audio disabled. The process exits with code 1 if any case fails. Inspect the saved report for each result.

```shell
python -m benchmarks.turn_smoke --continuous-gateway 127.0.0.1:17880 --include-variants --out .openskydive/tasks.json
```

### Replay the virtual tasks with speech

Read the [measured results and known failures](docs/EVALUATION.md#local-trials-of-continuous-inference-b) before enabling real input. The local policy handled both pointing tasks correctly with external ASR. With native speech it opened an application in both cases. Keep Guide enabled while checking a new setup.

Use the same ten tasks to measure what changes when the keyboard instruction is unavailable. From Windows PowerShell with the Zira and Huihui Desktop voices installed, render each public instruction to a new file. Only the numbered WAV files supply the model input. The app names, target files and intended text are checked after the run. Use an empty output directory for synthesis. Existing fixtures can be replayed directly.

```powershell
.\benchmarks\synthesize_turns.ps1 -Python (Get-Command python).Source
python -m benchmarks.turn_smoke --continuous-gateway 127.0.0.1:17880 --include-variants --speech-dir .openskydive/turn-voice --out .openskydive/tasks-native.json
python -m benchmarks.turn_smoke --continuous-gateway 127.0.0.1:17880 --include-variants --speech-dir .openskydive/turn-voice --asr http://127.0.0.1:17881 --out .openskydive/tasks-asr.json
```

The first replay streams PCM to the policy. The second sends it to ASR and submits the single final transcript. Both keep video active. On other platforms provide `01.wav` through `10.wav` in [task order](benchmarks/turn_smoke.py), each with one spoken instruction, mono 16 kHz PCM16 and 1–15 seconds long. Leave out the native replay for a visual-only policy. The report contains the public prompt for comparison and the audio hash. It excludes the recognized text and recordings. The virtual checks run with balanced permissions, vision-only input and no manual corrections. Keep Guide and transcript review on when testing a real desktop.

Return to A by selecting **Step gateway** or **Direct API** and a supported input, then saving. Close test clients and use `.\examples\continuous.ps1 Stop` for managed services or `Ctrl+C` in both foreground terminals. Keep the loopback endpoints private. A team deployment needs authenticated gateways and transport encryption.
