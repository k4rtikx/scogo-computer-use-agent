# Holo 3.1 4B on local vLLM or SGLang

This optional visual gateway serves **A → Step** and **B → Continuous stream**. It uses the [Holo 3.1 4B checkpoint](https://huggingface.co/Hcompany/Holo-3.1-4B) and the [1080p grounding adapter](https://huggingface.co/rui232/openskydive-holo-3.1-4b-lora-1080). All three services listen on loopback. Use a trusted local account and keep the ports private.

| Process | Address | Receives |
| --- | --- | --- |
| Windows visual gateway for vLLM | `ws://127.0.0.1:17884/gateway/v1/ws` | Frames and task text. In B, changed frames can arrive before the instruction. |
| Ubuntu vLLM | `http://127.0.0.1:8000/v1` | One image per HTTP request, text and a per-session cache salt. |
| Windows visual gateway for SGLang | `ws://127.0.0.1:17886/gateway/v1/ws` | The same frame and task protocol. Select one visual gateway. |
| Ubuntu SGLang | `http://127.0.0.1:30000/v1` | An image-first request with a session cache salt. Action selection uses the SGLang regex field. |
| Windows SenseVoice on CPU | `http://127.0.0.1:17881` | Microphone PCM only when separate ASR is selected. The controller receives the transcript. |

Holo has no native audio input. Choose keyboard input or **Separate streaming ASR**. Choosing raw audio or a clip fails at session negotiation. The legacy `--l2-base-url` adapter has different input semantics. Keep model and speech endpoints separate from the desktop's policy URL.

## SGLang with separate ASR on Windows

Use the [merged checkpoint](#prepare-a-new-installation) in Ubuntu WSL2 and install the [desktop prerequisites](../QUICKSTART.md). The launcher expects `~/.venv-sglang/bin/python`. Stop other GPU workers first. To switch from the managed vLLM deployment, close its client and run `.\examples\holo.ps1 -Action Stop`. The shared recognizer stays available.

```powershell
.\examples\holo.ps1 -Engine Sglang -Action Start
.\examples\holo.ps1 -Engine Sglang -Action Status
.\examples\holo.ps1 -Engine Sglang -Action Virtual
```

Check a read-only request on the virtual desktop. Close it before switching to the real client. The following command also starts or reuses the services.

```powershell
.\examples\holo.ps1 -Engine Sglang -Action Real
```

The real client uses `.openskydive/real-client-holo-sglang` and daemon port 17890. The virtual client uses `.openskydive/test-client-holo-sglang` and port 17887. Both start with **B → Continuous stream**, Guide, vision only, four frames per second, separate streaming ASR and manual submission. Subsequent launches retain your settings. Check the policy and both destinations before opening the microphone.

For keyboard input, focus the target window and press `Ctrl+Shift+Space`. Type “Point out the Start button” and press Enter. With the microphone off, the screen streams to the local gateway only during the task. Guide displays the proposed position without clicking. Use Strict if you want to confirm actual input. Press `Ctrl+Shift+X` to stop.

For voice, press `Ctrl+Shift+V` to start or stop listening. While listening, the screen streams to the local gateway even between tasks. Speech goes to SenseVoice. Review the transcript, then press Enter.

### Remote desktop visibility

Windows can exclude the orb and Guide markers from remote capture. To see both over a remote connection such as UU, quit OpenSkydive from its tray menu and start the client with the opt-in switch. This reuses the local services and the same real desktop configuration.

```powershell
.\examples\holo.ps1 -Engine Sglang -Action Real -Remote
```

To adjust settings over UU, explicitly share the settings window for this launch. It opens automatically. Sending a task from the orb hides it without saving the draft. Save any changes you want to apply first.

```powershell
.\examples\holo.ps1 -Engine Sglang -Action Real -Remote -ShareSettings
```

The HUD and shared settings window show a sharing indicator. **Remote viewers, screen recordings and model screenshots may include task text, transcripts, approvals, annotations and visible configuration fields.** Keep sensitive information off screen. If the foreground window is protected, switch to the intended application and retry the retained text manually.

Quit from the tray and omit `-ShareSettings` to protect settings again. Omit both switches for local use. If the orb is hidden, press `Ctrl+Shift+Space` or use the tray menu to move it back to the lower-right corner of the primary display.

Exit the client from the tray before running `.\examples\holo.ps1 -Engine Sglang -Action Stop`. To switch back to vLLM, omit `-Engine Sglang` on the next Start. Stop the recognizer separately when unused.

For manual SGLang startup, run `bash examples/serve_holo.sh sglang` in Ubuntu, then use the following commands in separate Windows terminals.

```powershell
python -m openskydive gateway --host 127.0.0.1 --port 17886 --provider sglang --sglang-format holo --model holo-3.1-4b --base-url http://127.0.0.1:30000/v1 --no-stt --preload
.\examples\continuous.ps1 -Action Start -Service Asr
```

The SGLang settings target version 1.0.0 on Python 3.12 with an RTX 4070 12 GB. They use FP8, a static memory fraction of 0.69, one active request, a 4,096-token context and a decode graph for batch size one. Use the shared Holo export. The separate Omni conversion and Compact prompt do not apply.

## Start vLLM on Windows and WSL2

From the repository root in Windows PowerShell, close other GPU jobs first. The script expects the Ubuntu distribution and the paths below. Pass `-Python` to select a different Windows interpreter.

```powershell
.\examples\holo.ps1 -Action Start
.\examples\holo.ps1 -Action Status
.\examples\holo.ps1 -Action Virtual
```

Start checks for a managed engine, waits for the model alias, starts the visual gateway with a synthetic preflight, and starts or reuses the local recognizer. Status checks the managed processes and model listing. Cold CUDA initialization may take several minutes. Logs are under `.openskydive/continuous`. The default Windows interpreter is `.openskydive\b-venv\Scripts\python.exe`.

Virtual requires the [desktop prerequisites](../QUICKSTART.md). It uses a separate client directory at `.openskydive/test-client-holo` and daemon port 17885. The first launch selects B, Guide, vision only, four frames per second, separate ASR and manual transcript submission. It leaves later edits intact. To try A in the same client, select Step and keep the visual gateway on 17884. Always check the recognized text before sending.

```powershell
.\examples\holo.ps1 -Action Stop
.\examples\continuous.ps1 -Action Stop -Service Asr
```

Stop closes the managed visual gateway first and signals its WSL server. The second command is optional because other clients may share ASR. Close active sessions before stopping. To roll back, reopen the previous client and start its own policy after the GPU is free.

## Prepare a new installation

Use a Windows Python environment for the one-time CPU merge, gateway and recognizer. Existing pinned downloads from the [PyTorch comparison](QWEN_STREAM.md#evaluate-the-holo-4b-adapter) can be reused. Only setup needs the network. Use a fresh export directory. The export checks adapter keys and shapes and merges into BF16 before deployment.

```powershell
python -m pip install -e ".[asr,qwen-stream]"
python -c "from openskydive.gateway.streaming_asr import ensure_sensevoice_models; ensure_sensevoice_models()"
hf download Hcompany/Holo-3.1-4B --revision 8c88265a5a159bfd1492db9243733dd2e6e04a6e --local-dir .openskydive/models/Holo-3.1-4B
hf download rui232/openskydive-holo-3.1-4b-lora-1080 --revision 89150ddf49293226e744eec06d86a4cafef5dc4b --local-dir .openskydive/models/openskydive-holo-3.1-4b-lora-1080 --include "adapter*"
python -m examples.export_holo --model .openskydive/models/Holo-3.1-4B --adapter .openskydive/models/openskydive-holo-3.1-4b-lora-1080 --output .openskydive/models/Holo-3.1-4B-openskydive-1080
```

In Ubuntu, use a CUDA-enabled environment for the selected engine. The vLLM setup used vLLM 0.35.0 on Python 3.12 with an RTX 4070 12 GB. Keep the WSL engine environment separate from the Windows export environment. Run the following from the mounted repository root. Only the merged directory is required for inference. The safetensors occupy about 8.46 GiB.

```bash
mkdir -p ~/models
cp -a -n .openskydive/models/Holo-3.1-4B-openskydive-1080 ~/models/
diff -qr .openskydive/models/Holo-3.1-4B-openskydive-1080 ~/models/Holo-3.1-4B-openskydive-1080
```

Resolve any difference before starting. Never mix shards from different exports. The vLLM mode of the [server script](../examples/serve_holo.sh) reads from the Linux filesystem, disables Hub downloads, quantizes supported layers to per-channel FP8 at load, caps the context at 4,096 tokens and admits one sequence. It enables chunked prefill, prefix caching, cache counters and a single-size CUDA graph for decode. VRAM use depends on the driver and other applications. The memory fraction of 0.67 is specific to this deployment. Leave room for the display.

## Manual vLLM startup and checks

If managing services separately, run the engine in an Ubuntu terminal. Set `VLLM_BIN` for a different vLLM executable. An optional first argument selects a different merged directory.

```bash
bash examples/serve_holo_vllm.sh
```

In separate Windows terminals, run the gateway and optionally start the recognizer. Use this instead of the combined Start command. Stop a foreground gateway with Ctrl+C. The WSL script also accepts `--status` and `--stop`.

```powershell
python -m openskydive gateway --host 127.0.0.1 --port 17884 --provider vllm --base-url http://127.0.0.1:8000/v1 --model holo-3.1-4b --no-stt --preload
.\examples\continuous.ps1 -Action Start -Service Asr -Python (Get-Command python).Source
```

These tests use the built-in virtual desktop. No microphone is required.

```powershell
python -m openskydive run --virtual --vision-only --gateway-url 127.0.0.1:17884 --profile step --max-steps 3 --json "Point out the Notes icon"
python -m openskydive run --virtual --vision-only --gateway-url 127.0.0.1:17884 --profile continuous --max-steps 3 --json "Point out the Notes icon"
python -m benchmarks.turn_smoke --continuous-gateway 127.0.0.1:17884 --include-variants --out .openskydive/holo-tasks.json
```

For voice, prepare the [synthetic speech fixtures](../QUICKSTART.md#replay-the-virtual-tasks-with-speech). The fixed-target replay requires a 16 kHz mono PCM16 recording of the instruction to click the blue button on the right.

```powershell
python -m benchmarks.continuous_smoke --gateway http://127.0.0.1:17884 --asr http://127.0.0.1:17881 --wav .openskydive/zh.wav --lanes stream --full-hd --repeat 3 --out .openskydive/holo-hd.json
python -m benchmarks.turn_smoke --continuous-gateway 127.0.0.1:17884 --include-variants --speech-dir .openskydive/turn-voice --asr http://127.0.0.1:17881 --out .openskydive/holo-speech.json
```

## What the gateway measures

- **Step** waits for the instruction and pinned observation. **Continuous** keeps two recent observations, one preparation in flight and the newest pending frame. A changed frame can warm the image and fixed policy prefix with a one-token request. Its output is discarded. The first foreground request takes priority over obsolete speculative work.
- The model selects a target label, Type, Done or Ask. A separate Holo point request uses the same image for clicks. A single requested marker goes directly to grounding. Only an explicit user literal can supply typed text. Invalid points, partial outputs and incompatible models cannot trigger another policy. The client still checks scope and permission before dispatch.
- A vision progress event follows a completed warmup. The bind event reports `cached_tokens` from the first foreground response when the engine provides the count. Missing counts remain unknown. [Automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) can reuse full common token blocks. Changed pixels, eviction and block boundaries can cause misses. Image processor reuse, KV reuse and speech prefill are different measurements.
- No rolling cross-frame KV, incremental audio understanding, or in-flight editing of a model generation is claimed. See the [local evaluation](EVALUATION.md#holo-31-4b-on-vllm) for the observed trade-offs.
