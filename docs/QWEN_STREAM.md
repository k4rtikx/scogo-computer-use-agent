# Local visual action gateway

> Experimental adapter. This page preserves standalone reproduction commands. The [architecture](ARCHITECTURE.md) defines the shared observation and scheduling contracts.

`qwen-stream` is an experimental, screen-only adapter. It works with the
same client, permission checks, takeover and interruption flow as other
gateways. It receives rendered pixels, the user task, corrections and recent
actions. There is no DOM, page-specific parser, target list or reward signal.
The client can handle simple explicit commands locally. Use `--vision-only`
to disable those shortcuts, app launch APIs, UI labels and simulator metadata.

## Start

Use the [PyTorch installer](https://pytorch.org/get-started/locally/) to select
a CUDA build for your driver. This worker needs BF16 support. Install the
optional dependencies in that environment.

```bash
python -m pip install -e ".[qwen-stream]"
python -m openskydive gateway --provider qwen-stream --model /path/to/local/checkpoint --preload --no-stt
```

Supply a local Qwen3.5 multimodal directory with safetensors, processor,
tokenizer and chat template. Loading is local only, with remote code disabled.
Example checkpoints include [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
and [Holo-3.1-0.8B](https://huggingface.co/Hcompany/Holo-3.1-0.8B).
The smaller model fits tighter memory budgets. Short visual policies can
misread targets, repeat a key, declare completion too early or fail to stop.
Try an isolated page first.

The client is a separate process and needs no PyTorch installation.

For continuous video without native speech, select **B → Continuous stream** and choose the separate streaming recognizer in the [local setup](../QUICKSTART.md#b-local-audiovisual-streaming-on-one-gpu). Use this worker as the policy gateway instead of Omni. Set the port to match the selected policy URL. The adapter advertises `live_vision` with audio disabled. Choosing native audio fails negotiation. Test the visual and speech destinations independently. Replay that combination with `python -m benchmarks.continuous_smoke --wav command.wav --lanes stream`. The server encodes pending frames while waiting for speech and serializes its own encoding and decisions on one GPU.

```bash
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --vision-only --gateway-url 127.0.0.1:8780 --realtime --fps 16 --max-steps 12
```

Use a recent Edge, Chrome or Chromium. Start with **Guide** for annotations
or **Strict** to approve proposed inputs. For a shared server, leave the
worker on loopback behind a TLS reverse proxy with a WebSocket route, set
`OPENSKYDIVE_GATEWAY_TOKEN` on both sides and point the client at the WSS URL.
Serialized inference is suitable for evaluation and small workloads. Benchmark
queues and memory at your expected concurrency before sharing a single card.

## Evaluate the Holo 4B adapter

This section covers the PyTorch comparison. For the merged checkpoint, constrained action selection and measured vLLM prefix reuse, follow [Holo on vLLM](VLLM.md).

Use this optional worker as the only policy on port 17880. Stop the local Omni worker first. Leave the streaming recognizer running on 17881. The [Holo 4B adapter](https://huggingface.co/rui232/openskydive-holo-3.1-4b-lora-1080) was tuned for concise point localization. The worker still uses its own restricted action vocabulary and point decoder. Treat multi-step results as a test of that combination. Use Guide for preview and check the target yourself.

```shell
python -m pip install -e ".[qwen-stream]"
hf download Hcompany/Holo-3.1-4B --revision 8c88265a5a159bfd1492db9243733dd2e6e04a6e --local-dir .openskydive/models/Holo-3.1-4B
hf download rui232/openskydive-holo-3.1-4b-lora-1080 --revision 89150ddf49293226e744eec06d86a4cafef5dc4b --local-dir .openskydive/models/openskydive-holo-3.1-4b-lora-1080 --include "adapter*"
python -m openskydive gateway --host 127.0.0.1 --port 17880 --provider qwen-stream --model .openskydive/models/Holo-3.1-4B --adapter .openskydive/models/openskydive-holo-3.1-4b-lora-1080 --kv-mode prefix --image-max-pixels 2097152 --preload --no-stt
```

The gateway checks the local LoRA tensor names and shapes and merges the adapter into the base model on the host before GPU placement. This requires additional RAM during startup. Check the exact revision of both weights. Matching shapes alone cannot establish which base was used for training. Omit the adapter and clear `OPENSKYDIVE_QWEN_ADAPTER` to test the base alone. A budget of at least 2073600 pixels allows up to 1920 pixels across on the continuous loopback client. A smaller budget reduces memory use. The maximum for this worker is 2097152 pixels.

## What runs each frame

1. The client streams screenshots while the model or the executor is busy.
   It pins a specific observation sequence for each decision.
2. The worker holds a single pending frame and drops older pending frames.
   It keeps at most two encoded observations per session. Only byte-identical
   images can reuse an encoded result. A changed screenshot gets a full
   visual encoder pass.
3. Image embeddings replace the image slots in a Qwen3.5 prompt. The model
   uses its multimodal position IDs, including when a prefix is cached.
   A short output projection ranks a bounded set of commands. A click runs
   a second point prompt with the same image features and constrained integer
   coordinates. Vocabulary embeddings remain on the host.
4. The gateway validates proposals. Cancelled turns and stale pointer or text
   proposals are discarded. The client makes the final safety decision and
   sends input. A model never calls a host input API directly.

This is per-observation visual token injection. Encoding and decisions on the
same GPU are serialized. No in-flight transformer pass is modified when another
frame arrives. There is no native microphone or audio encoder in this adapter.

### Controls and limits

* `--allowed-actions "Left,Right,Up,Down"` limits proposals to navigation
  plus Wait, Ask and Done. Applicable to grids, slide viewers and other keyboard
  interfaces. After consecutive identical actions with no visible feedback,
  navigation-only mode temporarily excludes the ineffective choice. This is
  a controller rule. It is independent of page content.
* With no action restriction, the vocabulary also includes Tab, Enter,
  Escape, Space, Click, Type and Scroll. Type accepts one quoted, printable
  literal from the user. Choose a full API or SGLang planner for free-form
  writing, complex gestures or long multi-application planning.
* `--image-max-pixels` sets the vision budget (default 262144). Compare
  196608 for large controls with 524288 or 1048576 for denser interfaces.
* `--kv-mode auto` attempts CUDA Graph replay for a single stable vision grid
  and two bounded prompt windows. The guarded path was exercised on PyTorch
  2.14.0 with Transformers 5.17.0 and 5.24.1. Unsupported layouts run eagerly.
  The first use includes graph setup. Observation-specific KV is fresh.
* `stateless` runs an eager full prompt. `prefix` clones the stable system
  prompt KV and Gated DeltaNet convolution and recurrent states before appending
  each image and task. `stateful` also prepares the image portion ahead of the
  user suffix. It forks the exact frame's state, never another frame's.
  Extra cache copies and forward calls can cost more than they save.
  None of these modes approximates changed patches using a previous screen.

The general browser runtime only interacts with its isolated page. Desktop
mode is more powerful. Review which screens are sent to the configured
provider, keep credentials and sensitive windows out of view, and use a
small step limit while evaluating a new checkpoint.
