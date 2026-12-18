# Experimental v4 Compact policy

The [two-stage setup](../QUICKSTART.md#try-the-1080p-compact-policy) loads a separate v4 adapter at runtime. Use this guide instead to merge both adapters once. The comparison is a packaging check against the same public weights. Keep the existing JSON model and configuration available until the exported policy loads and returns a valid action on a virtual screen.

The [public Omni v4 adapter](https://huggingface.co/rui232/openskydive-omni-3b-v4-1080-lora)
predicts the next desktop action from a screenshot. It was trained on the
Qwen2.5-Omni-3B Thinker with [compact-v2](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora)
already merged. The preset below exports that public supervised checkpoint.
The later RFT checkpoint described in [the training report](V4_1080P_RL.md)
has separate weights.

## Export once

Run from the repository root with a supported CUDA build of PyTorch and
matching torchvision. Allow space for the Hub cache, a 9.4 GB fp16 export
and enough host memory for merging. Set `HF_HOME` to the desired cache
directory before starting Python.

```bash
python -m pip install -e ".[local-omni]"
python training/export_merged_l2.py --preset v4-1080 --output ./training/outputs/v4-1080
```

Use a new or empty output directory. Pass `--model /path/to/Qwen2.5-Omni-3B` to reuse an unmodified local base.
The preset pins both adapters by Hub revision, checks their safetensors
against the target modules and records the sources in `export_meta.json`.
Keep this file beside the weights. Do not merge either adapter a second time.

## Start the gateway

```bash
python -m openskydive gateway --host 127.0.0.1 --port 17880 --provider local-omni --model ./training/outputs/v4-1080 --preload --no-stt
```

Clear any old `OPENSKYDIVE_OMNI_ADAPTER` setting before starting this gateway. Select **A → Step gateway** and use `127.0.0.1:17880` with voice off. Use a fresh configuration for this virtual trial in a second terminal.

```bash
python -m openskydive run "Point to the browser icon without clicking" --virtual --vision-only --gateway-url 127.0.0.1:17880 --profile step --max-steps 4 --json
```

The gateway recognizes the preset, skips the legacy JSON adapter and
uses compact commands with one current frame plus text history. By default
it reuses the system prefix KV cache and loads the merged weights in NF4.
`--no-4bit` requests the unquantized path. `--image-max-pixels` can lower the
2,359,296 pixel budget for large targets. Check fine text and small icons
before adopting a lower budget. The default KV limit for v4 is 8192 tokens.
An explicit desktop Step or continuous connection on loopback can send frames up to
1920 pixels wide with a matching capability reply. Remote and compatibility connections
retain the 1280-pixel cap. Native screen dimensions are preserved for coordinate mapping.
Step observes on demand. The gateway's frame rate ceiling does not establish a live stream.

For local gateway transcription, use `--stt-backend sensevoice` in place of `--no-stt`
with the CPU speech dependencies and weights installed. The Windows launcher accepts
`OPENSKYDIVE_GATEWAY_STT_BACKEND=sensevoice` for `-Service Omni`. Its default two-service
deployment remains separate. Select **A → Step gateway → Gateway ASR**, test the speech
connection, then open the microphone explicitly. The speech endpoint receives PCM.
Only final text reaches L0 or the action policy. The action session negotiates `audio=false`.

To roll back, stop this gateway and restart the previous model with its original adapter
and limits. Leave the exported directory intact until the original connection works.

## Optional click refinement

The [Holo 4B LoRA](https://huggingface.co/rui232/openskydive-holo-3.1-4b-lora-1080)
locates a named element. The client runs it separately from the policy.
Install the same dependencies on the client, and download the unquantized
[Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) base and adapter
to separate folders.

```bash
hf download Hcompany/Holo-3.1-4B --local-dir ./training/cache/holo4
hf download rui232/openskydive-holo-3.1-4b-lora-1080 --revision 89150ddf49293226e744eec06d86a4cafef5dc4b --include adapter_config.json adapter_model.safetensors --local-dir ./training/cache/holo4-v4
```

Set `OPENSKYDIVE_HOLO_ADAPTER` to the absolute path of the adapter directory
in the **client** environment. Set `grounder_base_url` to `local://holo`,
`grounder_model` to the absolute path of the base directory and
`grounder_zoom_crop` to `false` to search the entire screen when the
policy's initial coordinates can be far off. The standalone in-process
adapter allows 90 seconds including the first load. The real desktop daemon
loads its worker separately with a 180-second startup deadline and an
8-second query deadline. Override the latter with `OPENSKYDIVE_HOLO_TIMEOUT_S`.
The default BF16 image budget is 1,048,576 pixels. Set
`OPENSKYDIVE_HOLO_MAX_PIXELS=2097152` to reproduce the larger budget. When
the locator is unavailable, the original point still needs the usual
target and permission checks. Review clicks during evaluation.

Holo requires CUDA bfloat16. A single consumer GPU may lack enough free
memory for both models at once. In that case run the policy gateway on
another GPU or leave refinement disabled. The gateway alone does not
enable Holo, launch programs or perform browser navigation. This optional
refiner has a separate lifetime from [the vLLM visual worker](VLLM.md).
Compare the same targets with and without refinement before using it.
Disable it by clearing the client grounder URL and the adapter variable and restarting the client.

### Optional dual NF4 experiment

To test whether both models fit on a single CUDA GPU, compare the same
tasks with the [D059 setup](DECISIONS.md#d059--2026-12-17--allow-two-resident-nf4-models-on-one-gpu)
and with the grounder disabled. Record target misses, latency, and peak
memory. Keep the experiment disabled if either process runs out of memory
or the extra inference does not improve localization.

1. Start the Windows 4-bit Omni gateway with
   `OPENSKYDIVE_OMNI_WIDE_DECODER=0`. Check the startup banner for NF4
   enabled and the wide decoder disabled.
2. In the client, select `local://holo` and set `grounder_model` to a
   standalone safetensors checkpoint with any desired adapter already merged.
   Unset `OPENSKYDIVE_HOLO_ADAPTER`. Disable embedding offload and prefill graphs.
3. In **Settings → Holo**, choose NF4 and automatic background startup.
   Alternatively use Auto precision and `OPENSKYDIVE_HOLO_4BIT=1` in the
   client environment or [desktop preferences](../desktop/README.md).
   The worker requires bitsandbytes, uses bfloat16 compute and eager
   generation, and defaults to 2,097,152 image pixels. Use the same Python
   environment as the daemon. No separate locator server is required.

Use `npm start` from `desktop`. A healthy daemon can still have a loading or
failed locator. Check its state and memory in Settings before measuring.
Auto starts NF4 in the background and loads BF16 on first use. On-demand
or idle-evicted models start on a later localization request without
holding the current action or queuing its pixels. Select **Load** before
the first task to avoid an unrefined cold turn. Manual mode requires
**Load** even after idle eviction. The idle timer accepts 0–1440 minutes
with zero keeping the model resident. **Unload** releases memory and
suspends automatic loading until a manual load, a change of model or
loading mode, or daemon restart.

An unexpected exit during automatic operation gets one delayed restart.
Pending work is discarded. A second exit or a diagnosed model, memory,
permission, dependency or protocol failure requires explicit action.
Check the failed stage, OS error and process exit code in Settings.
Resolve the reported issue before selecting **Load**. If system memory
is low, check the available Windows commit limit as well as GPU memory.
Manual loading disables automatic recovery.

The expanded HUD shows readiness and completed lookups for this process.
Settings also counts returned candidate points. A ready worker may have
zero lookups after keyboard, launch or already bound control actions.
In the optimized Flash route only a requested visual refinement uses Holo.
A point is a candidate for validation and does not establish task success.

For rollback, disable Holo and save. Remove the NF4 flag if using Auto.
Remove the wide decoder override before restarting the gateway and client.
