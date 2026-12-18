# OpenSkydive training & distillation

> Offline training and reproduction of earlier models. See the [evaluation protocol](../docs/EVALUATION.md) for the current baseline, data separation, and post-quantization checks. The historical models here do not define desktop defaults.

This folder turns Skydive-style computer-use capability into an open training
pipeline for **omni models** (screen frame + spoken instruction → next action).

## 1. Expert trajectory dataset (virtual desktop)

```bash
python training/generate_virtual_dataset.py --out training/data/virtual
```

- The checked-in snapshot has 48 instruction tasks over the virtual desktop (Notes, Messages, Files, Photos)
  in English and Chinese, split by task into **train (131 records)** and
  **eval (49 records)**; 39 deduplicated 1280×800 JPEG frames; 16 synthesized
  WAV instructions (60 audio-conditioned records) via Windows SAPI voices
  (`Microsoft Zira Desktop`, `Microsoft Huihui Desktop`).
- Record schema (JSONL):

  ```json
  {
    "id": "t000-s1", "task_id": "t000", "split": "train",
    "category": "notes", "lang": "en", "modality": "audio",
    "task": "Write a note: ...", "instruction": "Write a note: ...",
    "image": "images/630fc4b7d555f3a7.jpg", "audio": "audio/01e86e12cfb6.wav",
    "history": ["click Notes app icon -> ok: Opened Notes."],
    "target": {"thought": "...", "message": "", "action": {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"}},
    "step": 1, "screen_size": [1280, 800]
  }
  ```

Audio synthesis is optional; on non-Windows hosts the script emits text-only
records. The virtual expert uses the scripted `MockProvider` planner, so labels
are deterministic and cheap to scale. Run `python training/check_dataset.py
training/data/virtual training/data/virtual_v2` to validate schema, media,
coordinates, labels and train/eval task-ID disjointness.

### VLA-style v2 dataset (temporal frames + action chunks)

```bash
python training/generate_virtual_dataset.py --out training/data/virtual_v2 --prev-frame --chunks
```

Adds:

- `prev_image` — the observation before the current frame (temporal context;
  the model sees *previous frame → current frame*);
- `target_kind: "chunk"` records — 2-action chunks encoded as
  `{"thought": "...", "message": "", "actions": [action1, action2]}`, matching
  action-chunking used by VLA policies and the runtime's `parse_plans()`.

The checked-in v2 snapshot contains 227 train / 85 eval records (131 single + 96 chunk in train;
157 train records carry `prev_image`). Train with `--include-chunks` and
evaluate temporal rollouts with `--prev-frame`.

The original split repeats two photo instructions across train and eval.
New generations preserve the 13 evaluation tasks and exclude four training
tasks with matching instructions, including spoken variants. This leaves
44 tasks, 119 training rows in v1 and 207 in v2. Generation replaces the
dataset manifests and writes media. Pass `--clean` only to remove the entire
output directory first.

When `eval.jsonl` is present, `train_lora.py` also excludes entire training
tasks that share an evaluation task ID or an identical prompt and media
before applying record limits. Check `excluded_eval_overlap` in the training
summary for the number of rows removed. For historical reproduction only,
both scripts accept `--allow-eval-overlap`. Keep the checked-in data unchanged
for comparisons with existing checkpoints.

### Self-built synthetic multi-scenario UI dataset

`training/generate_synthetic_ui_dataset.py` builds a diverse synthetic SFT
dataset independent of the 5-app virtual demo: 13 desktop scenarios (settings,
dialog, file_dialog, table, code_editor, browser, calendar, mail, photo_editor,
media_player, terminal, wizard, maps) × 4 themes × 6 resolutions × EN/ZH, with
click/type/key/drag/done labels, optional `--chunks` and `--prev-frame`:

```bash
python training/generate_synthetic_ui_dataset.py \
  --out training/data/synthetic_ui --variants 2 --langs en,zh --chunks --prev-frame
python training/check_dataset.py training/data/synthetic_ui
```

Committed sample: `training/data/synthetic_ui_sample` (95 train / 55 eval, 5 MB);
local full v1: 450 train / 150 eval, 342 frames (23 MB). See
[docs/SYNTHETIC_UI_DATASET.md](../docs/SYNTHETIC_UI_DATASET.md).

## 2. Teacher distillation (optional)

Use a stronger vision model to label additional screenshots/tasks:

```bash
# OpenAI-compatible teacher (OpenAI, Gemini, OpenRouter, local vLLM...)
# Rows in eval.jsonl already carry expert targets, so pass --relabel to overwrite them.
export TEACHER_BASE_URL=https://api.openai.com/v1 TEACHER_API_KEY=sk-...
python training/distill_teacher.py --teacher openai --model gpt-6.3-astra \
    --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

# Gemini / Anthropic teachers use the same flags with --teacher gemini|anthropic
python training/distill_teacher.py --teacher gemini --model gemini-2.5-flash \
    --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

# Generic CLI teacher: runs the command template once per sample
python training/distill_teacher.py --teacher command \
  --command 'agy -p {prompt} --model gemini-4-carbon-high --mode plan' \
  --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled --timeout 180
```

Without `--relabel`, `distill_teacher.py` only labels targetless rows (e.g. a
`{"task","image"}` JSONL exported from an open dataset).

`distill_teacher.py` stores the teacher's action JSON alongside the prompt
record, filters malformed labels with `openskydive.actions.parse_plan`, and
writes the same JSONL schema so `train_lora.py` can mix teacher + expert data.

For `--teacher command`, the template is tokenized and executed without a shell
(quoted paths are supported). Placeholders `{prompt}`, `{task}`, `{history}`,
`{image}` / `{image_path}`, `{step}`, `{width}`, `{height}`, `{screen_size}` are
substituted per sample; `{prompt}` contains the task, history, screen size and
absolute screenshot path plus the action schema. If no placeholder is present
the prompt is appended as the final argument. The first valid OpenSkydive
action JSON object in stdout is parsed; non-zero exit, timeouts (`--timeout`,
default 120 s) and unparseable output are reported per row and counted in
`meta.json`. A tiny local wrapper script can be used as a deterministic fake
teacher without external API calls. Only use teachers in ways permitted by
their terms of service.

### Codex CLI teacher (GPT-6.3-Astra / max reasoning)

`training/codex_teacher.py` wraps the ChatGPT-authenticated Codex CLI so
frontier models can be used as a CLI teacher without a separate API key:

```bash
python training/distill_teacher.py --teacher command \
  --command 'python training/codex_teacher.py --model gpt-6.3-astra --effort max --image {image} --prompt {prompt}' \
  --tasks training/data/real_desktop/train.jsonl --out training/data/distilled_astra --timeout 300
```

It runs `codex exec` in an isolated temp directory with
`--ephemeral --ignore-user-config --skip-git-repo-check -s read-only`, attaches
the screenshot via `-i`, reads the last assistant message via `-o`, and prints
the extracted action JSON to stdout. `--effort` accepts the model's supported
reasoning levels (`low|medium|high|xhigh|max|ultra`); the wrapper locates
`codex` from `--codex`, `CODEX_CLI_PATH`, `PATH`, or the installed Windows app
package. Pass `--raw` to print the unmodified final message.

### Importing public datasets

`training/import_public_dataset.py` is a best-effort adapter that converts
public computer-use / GUI trajectory rows into OpenSkydive's JSONL schema
(`train.jsonl` / `eval.jsonl` + `meta.json`, images in `images/`):

```bash
# Local JSONL with flexible field mapping (field paths may be dotted / comma-separated)
python training/import_public_dataset.py raw.jsonl --out training/data/imported \
  --task-field task --image-field image --action-field action \
  --history-field history --split-field split --base-dir raw_assets \
  --resize 1280 --limit 1000

# Optional Hugging Face dataset (lazy import; requires `pip install datasets`)
python training/import_public_dataset.py --hf-dataset <owner/name> \
  --hf-config <config> --hf-split train,validation --out training/data/imported

# Offline smoke test in a temp directory
python training/import_public_dataset.py --self-test
```

- Common action shapes are normalized through `openskydive.actions`: e.g.
  `{"action":"click","x":..,"y":..}`, `{"type":"CLICK","coords":[x,y]}`,
  click/type/key/drag/scroll/finish aliases, chunks (`actions` lists), and
  optional `--coord-range 0-1` / `0-1000` for normalized coordinates. Pixel
  coordinates are assumed by default.
- Images are deduped and written as JPEGs (max width 1280 by default; `--resize 0`
  disables downscaling); target coordinates are scaled when images are
  resized. Use `--no-copy-images` to reference original absolute paths instead.
- Invalid rows are skipped and summarized in `meta.json` (`skipped`,
  `skip_reasons`, `skipped_examples`). Click labels are synthesized as
  `"ui element"` when the source has none. Imported records are text-only
  (`audio: null`).
- The converter finishes by running `training/check_dataset.py`'s
  `check_dataset()` and printing the report/errors; a non-zero exit means
  validation found schema/media/coordinate problems.

Open dataset sources to consider (schemas vary, so expect per-dataset field
mapping or preprocessing; HF links/licenses verified in
[docs/DATASETS_AND_MODELS.md](../docs/DATASETS_AND_MODELS.md)):

- **ScreenSpot-v2 / ScreenSpot-Pro / UI-Vision** desktop/web/mobile grounding data
  (`training/import_screenspot.py` converts ScreenSpot v2 JSON + image dir/zip)
- **OSWorld / OSWorld 2.x** desktop task definitions/trajectories and screenshots
- **GUI-Odyssey / OmniAct** cross-platform GUI instruction/action trajectories
- **AITW** (Android in the wild) mobile GUI trajectories
- **Mind2Web / WebUI-7k / WaveUI-25k** web-agent trajectories and UI elements
- **ShowUI / OS-Atlas** GUI grounding data (element coordinates)

Only download and use data under its own license and terms; check each
dataset's license before mixing it into training and respect attribution or
usage restrictions. The adapter does not grant any rights to third-party data.

### VideoCUA video demonstrations (ServiceNow, MIT)

[VideoCUA](https://huggingface.co/datasets/ServiceNow/VideoCUA) (part of
CUA-Suite, MIT license, arXiv:2603.24440) has ~10K human-demonstrated desktop
tasks across 87 professional applications: 30/60 fps screen recordings plus
`action_log.json` with timestamped CLICK / DRAG_TO / SCROLL / TYPING / PRESS /
HOTKEY actions and GroundCUA element IDs (~26 GB compressed, 87 per-app ZIPs in
`raw_data/`). `training/import_videocua.py` converts it to the OpenSkydive
schema:

```bash
# Download + convert a small subset straight from HF (zips fetched on demand)
python training/import_videocua.py \
  --fetch-apps "OnlyOffice Forms,GrassGIS,PDFedit,KDevelop" \
  --work-dir training/data/videocua_raw \
  --out training/data/videocua_sample --max-actions-per-task 20 --chunks

# Or convert already-extracted raw folders
python training/import_videocua.py --raw-dir /path/to/VideoCUA/raw_data \
  --out training/data/videocua --platforms "Blender,GIMP" --frame-width 1280 --chunks
```

- Samples the video frame just before each executable action (OpenCV), resizes
  frames to `--frame-width` (1280) JPEGs and rescales action coordinates to the
  resized frame; skips hover `MOVE_TO`, `KEY_DOWN/UP`, `MOUSE_UP` noise;
  pairs `MOUSE_DOWN`/`DRAG_TO` into drag actions; maps `TERMINATE_SUCCESS` to
  `done`. Adds `prev_image` temporal context, recent-action `history`, optional
  2-action chunks, and a task-level train/eval split.
- The committed 4-app sample (59 tasks, 299 records: 179 single + 120 chunks,
  178 unique frames, ~13 MB) lives in `training/data/videocua_sample` and
  validates with `training/check_dataset.py`.
- Merge it with the virtual dataset (balanced round-robin):

  ```bash
  python training/merge_datasets.py training/data/virtual_v2 training/data/videocua_sample \
    --out training/data/mixed_omni_vla                      # 472 train / 139 eval
  python training/merge_datasets.py training/data/virtual_v2 training/data/videocua_sample \
    --out training/data/mixed_7b --max-train 256 --max-eval 48   # 128+128 balanced
  ```

- Respect VideoCUA's MIT license and cite the CUA-Suite paper when publishing
  results trained on it.

### GroundCUA, NightWatch-Data, AgentNet, ProCUA-SFT

Full catalog, associated models (GroundNext-7B, NightWatch-0.8B, OpenCUA-7B/32B/72B),
licenses and the recommended **VideoCUA + GroundCUA + NightWatch-Data** recipe:
[docs/DATASETS_AND_MODELS.md](../docs/DATASETS_AND_MODELS.md).

```bash
# GroundCUA (MIT, 3.56M+ annotations) -> click grounding records
python training/import_groundcua.py --raw-dir training/data/groundcua_raw \
  --out training/data/groundcua_sample --platforms Blender,GIMP --max-images 40
python training/check_dataset.py training/data/groundcua_sample

# For a new single-target training set, exclude ambiguous click instructions.
python training/import_groundcua.py --raw-dir training/data/groundcua_raw \
  --out training/data/groundcua_unique --unique-instructions

# Optional stricter split for adjacent frames. Review the threshold on your data.
python training/import_groundcua.py --raw-dir training/data/groundcua_raw \
  --out training/data/groundcua_filtered --unique-instructions --exclude-near-eval-mae 5

# NightWatch-Data (Apache-2.0, 16,205 desktop decision points) -> wait/continue/cancel
python training/import_nightwatch.py --raw-dir training/data/nightwatch_raw/desktop \
  --out training/data/nightwatch_sample --copy-images --max-train 200 --max-eval 80

# AgentNet (MIT, 22.6K tasks, normalized PyAutoGUI coords) -> action trajectories
python training/import_agent_trajectories.py --format agentnet \
  --jsonl training/data/agentnet_raw/agentnet_win_mac_18k.jsonl \
  --image-dir training/data/agentnet_raw/win_mac_images \
  --out training/data/agentnet_sample --max-tasks 40 --chunks

# ProCUA-SFT (CC BY 4.0, 93,566 trajectories) -> action trajectories
python training/import_agent_trajectories.py --format procua \
  --raw-dir training/data/procua_raw --out training/data/procua_sample --max-tasks 40 --chunks
python training/check_dataset.py training/data/agentnet_sample training/data/procua_sample
```

### Local Holo point refinement

The optional `local://holo` backend accepts a local safetensors directory for
[Holo-3.1-0.8B](https://huggingface.co/Hcompany/Holo-3.1-0.8B) or
[Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) with processor
files. It requires a BF16-capable NVIDIA GPU, PyTorch, torchvision and
Transformers with Qwen3.5 support. Model downloads and remote code are disabled.
Set these fields in your existing OpenSkydive `config.json` and replace the
example directory with the local checkpoint path.

```json
{
  "grounder_base_url": "local://holo",
  "grounder_model": "/absolute/path/to/Holo-3.1-0.8B",
  "grounder_zoom_crop": false
}
```

Full-frame mode keeps the target visible when the planner's first point is far
away. Supply a descriptive action label. For a first click with a missing or
generic label, local Holo can also use a short explicit instruction such as
"Click the Save button" or its [Chinese equivalent](../tests/test_local_holo.py#L247).
This fallback only refines an existing click before normal safety review. It
is disabled for subsequent steps, user corrections and non-local backends.
Local anchors run first for descriptive action labels.
An unavailable model, timeout or invalid reply leaves the planner action unchanged.
Load the checkpoint before latency measurements to exclude cold start.

To locate a described element on a saved screenshot without executing clicks:

```python
from PIL import Image
from openskydive.holo_grounding import HoloLocator, location_pixels

locator = HoloLocator("/absolute/path/to/Holo-3.1-0.8B")
with Image.open("screen.png") as image:
    point = locator.locate(image, "the minimize button")
    if point is not None:
        print(location_pixels(point, image.size))
```

The fast path uses a 1,048,576 pixel budget and CUDA Graph replay for batch one
with torch 2.14.0 and either Transformers 5.17.0 or 5.24.1. It generates
normalized integer coordinates and discards out-of-frame endpoints. Other
compatible versions use regular generation. Pass `use_graph=False` to
`HoloLocator` to compare. BF16 decoding can differ by a few pixels or select
a different target. The locator supplies a single point and needs a separate
planner to choose the next action.

On GPUs with limited memory, set `"grounder_offload_embeddings": true`
in the same configuration, or pass `offload_embeddings=True` to `HoloLocator`.
This is off by default. The graph keeps the shared BF16 vocabulary on the CPU.
Each request copies only the input rows for that prompt and the coordinate
grammar. The output projection still uses the same 12 rows. This trades
host memory and a small transfer per prompt for lower GPU memory usage.
An unsupported model, long prompt or graph failure can require the full
vocabulary on the GPU for regular generation. After that fallback, reload
the locator to use embedding offload again.

For Holo-3.1-0.8B only, try `"grounder_prefill_graph": true` or
`--prefill-graph` in the evaluation command below. This option includes
the fixed opening of the coordinate JSON in the prompt. It reuses at most
three CUDA Graphs for the language model, with left-padded lengths of
768, 1024 and 1280 tokens. Vision features are recomputed for every frame.
Longer prompts use standard prefill. The first call for each new length
pays the capture cost and can raise peak memory. Check `prefill_graph_records`
to see how often it ran. It can be combined with embedding offload.

This option is off by default. Padding and the changed decoding order can
shift coordinates. Compare strict hits, warm latency and incorrect clicks
on your own screenshots before enabling it.

Validate that the requested control is present and enabled before acting on
a suggested point. The coordinate grammar has no way to express an absent
target. A match against a trusted, current control list can help with this.

#### Benchmark a local checkpoint

Run the same locator on boxed single-step GroundCUA or ScreenSpot JSONL records
from the importers. Only the screenshot and the task description reach Holo.
The command makes no desktop calls. The image dimensions must match the
recorded screen size.

```bash
python training/eval_holo.py \
  --model /absolute/path/to/Holo-3.1-0.8B \
  --data training/data/groundcua_sample \
  --eval-file training/data/groundcua_sample/eval.jsonl \
  --budget-ms 500 --out training/cache/holo.json
```

Use a new output filename for each run. For a quick check, add
`--max-records 10`. Repeat with `--no-graph` to measure regular generation.
Use `--offload-embeddings` in a separate graph run to measure the memory
tradeoff. Compare `peak_allocated_mib` (PyTorch allocations on the device)
and `embeddings_offloaded` (the active setting at the end of the run).
Check `decoder_counts` for automatic fallbacks. The first request loads the
model and warms up the decoder. Its time is reported as `cold_ms`, then the
first example is scored again. Warm timings include preprocessing and
decoding from an RGB image in memory. Disk reads and desktop actions are
excluded. `strict_bbox_hit` counts integer points in the original box,
`bbox_hit` allows a four-pixel margin, and `strict_within_budget_rate`
divides timely strict hits by **all** examples, including invalid responses.

### Frozen grounding head

Use the checkpoint saved by `train_grounding_head.py` to score a held-out
file without opening a training split or saving a new head.

```bash
python training/train_grounding_head.py --eval-only \
  --data training/data/groundcua_sample \
  --test-file training/data/groundcua_sample/eval.jsonl \
  --cache-dir training/cache/head_features \
  --output training/results/v3_grounding_head_v5_wide.pt \
  --results training/cache/head_metrics.json
```

In this mode `--output` identifies the input checkpoint. Model path and pixel
budget default to its metadata. Override `--model` for a local backbone copy.
The script extracts missing test features unless `--skip-extract` is set.
Use `--train-only` to omit the test split and `--extract-only` to build a cache.

Feature shards live in a separate directory per split and input fingerprint.
It covers the ordered prompts, labels, media bytes, model path, local model
file metadata and pixel budget. Pin the backbone to a local copy when possible.
Use a fresh cache after updating a remote model in place or changing the
processor implementation. Old unkeyed shards are left intact. Run extraction
once without `--skip-extract` to build a verified cache for them.

Rebuild older visual prefix shards after upgrading. The cache key now uses
`omni-last-v2-visual-prefix` because some Omni releases place a text-only
decoder under `.model`. The extractor uses the multimodal module and the
cache argument returned by that module. It only splits prompts when given
both a reusable state and an image key. The dedicated feature loader discards
the vocabulary projection, so keep the planner on a separate model instance.
The standalone `GroundingHeadProvider` also uses the checkpoint pixel budget
unless explicitly overridden. Older checkpoints without that field use 262144.

To locate one target on a saved screenshot, run this from the repository
root with the local Omni model and trained head. The command emits one JSON
object with `x`, `y`, and `screen_size` in original image pixels. It does
not control the mouse.

```bash
python -m training.predict_grounding_head \
  --model training/cache/Qwen2.5-Omni-3B \
  --head training/results/v3_grounding_head_v5_524_scale.pt \
  --image panel.png --task "Click the filter icon"
```

Use the repository provider with the published 524K weights. In Transformers
5.17.0 the example bundled with the initial upload can fail to resolve the
image token ID, and selecting the inner text decoder can skip vision. On
5.24.1 the inner model layout differs. The provider handles both layouts,
passes the actual frame size in the prompt and scales the prediction once.

For cached evaluation `bbox_hit` allows a four-pixel margin on each side.
`strict_bbox_hit` uses the original box. `predicted_cell_center_bbox_hit`
scores the center of the predicted cell. `grid_center_oracle_bbox_hit`
uses the cell containing the labeled box center. The latter is a geometry
diagnostic. Live evaluation also reports strict hits and times through the
transfer of the decoded point to the CPU.

### Public dataset conversion notes

- ScreenSpot-v2 input boxes use `[x, y, width, height]`. The importer writes
  `bbox_format="xyxy"` with scaled pixel corners. Both head scripts and
  `eval_real_l2.py` convert untagged legacy `source="screenspot_v2"` records
  once on read. Keep the tag when merging data. For benchmark-only desktop
  conversion pass `--eval-ratio 1` and only the desktop annotation file.
- GroundCUA preserves the evaluation rows and excludes training rows with
  byte-identical evaluation JPEGs, including duplicates under other source IDs.
  Convert both splits together so the importer can compare them. Check
  `overlapping_train_rows_removed` in `meta.json`. Use `--allow-eval-overlap`
  to reproduce a historical split. Visually similar frames can still occur.
- For a stricter split, `--exclude-near-eval-mae N` compares the final JPEGs
  as 64×36 grayscale thumbnails using BOX resampling. After exact exclusions,
  it removes all training rows for a screenshot if the mean absolute pixel
  difference from any evaluation thumbnail is at most N (0–255). Evaluation
  rows and IDs stay fixed. `meta.json` records `near_eval_images_removed` and
  `near_eval_train_rows_removed` separately. Check the kept and removed training
  counts in `near_eval_by_platform`. The importer logs any platform that loses
  all its remaining training examples. This option is off by default and
  incompatible with `--allow-eval-overlap`. Similar layouts may represent
  different tasks. Review exclusions and per-application coverage before
  training. Continue to hold out tasks or apps for generalization tests.
- GroundCUA's optional `--unique-instructions` checks every valid annotation
  on a screenshot before applying the element limit. It excludes instructions
  that identify several distinct resized boxes and keeps one copy of identical
  targets. `meta.json` counts both kinds of exclusions across all candidates.
  IDs retain their original ranks and can have gaps. Omit the flag to reproduce
  existing evaluations.
- GroundCUA records keep the scaled element `bbox`, `element_category` and click
  label for grounding-focused training; NightWatch records keep `questions`,
  `labels`, `soft` and a derived `decision` (`wait`/`continue`/`cancel` with
  `wait`/`wake`/`interrupt`/`void`) from `openskydive.streaming.watcher_decision`.
- AgentNet/ProCUA commands map via `training/cua_import_utils.py`
  (`click`/`rightClick`/`doubleClick`/`dragTo`/`scroll`/`write`/`press`/`hotkey`/
  `sleep`), with optional `prev_image` and 2-action chunks.
- These large datasets are not vendored in the repo; run importers on extracted
  data. Unit tests in `tests/test_import_cua_extra.py` cover all importers with
  synthetic fixtures.

## 3. LoRA / QLoRA fine-tuning (Qwen2.5‑Omni‑3B / 7B)

Requirements: a CUDA GPU with ≥16 GB VRAM (tested on RTX 5060 Ti 16 GB),
Python 3.12, PyTorch cu128, `transformers>=4.51`, `peft`, `accelerate`,
`qwen-omni-utils`, `soundfile`. Checkpoints download from Hugging Face.

```bash
cd training
uv venv .venv-train --python 3.12
uv pip install --python .venv-train/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python .venv-train/Scripts/python.exe "transformers>=4.51" peft accelerate qwen-omni-utils soundfile pillow
cd ..
training/.venv-train/Scripts/python.exe training/train_lora.py \
  --model Qwen/Qwen2.5-Omni-3B \
  --data training/data/virtual \
  --output training/outputs/qwen25-omni-3b-lora \
  --epochs 3 --grad-accum 8 --lr 1e-4
```

- By default, LoRA trains the thinker's language attention and MLP projections
  with response-only loss masking, bf16, gradient checkpointing and a cosine
  schedule. Frozen vision and audio towers receive no new adapters. GRPO also
  uses this language-only scope for its policy adapter.
- To reduce memory use on long visual prompts, add `--response-only-logits` to
  `train_lora.py` or `train_grpo.py`. The entire prompt still passes through
  the Thinker. The vocabulary head only projects the states predicting the
  answer, starting with the final prompt state. GRPO uses this for policy and
  reference scoring. Rollout generation is unchanged. This option assumes the
  standard Qwen2.5-Omni linear head and a private, single-threaded training
  model. Smaller matrix products can change low precision rounding.
- For image and text SFT without audio, `--omit-audio-tower` removes the
  unused encoder from the in-memory training copy before adapter creation and
  GPU transfer. Audio records, audio adapters and 4-bit loading are
  incompatible with this option. The original checkpoint remains intact.
  Load the resulting adapter on the complete base model for inference.
- For an SFT grounding comparison, use `--tower-lora vision` to include matching
  vision projections while keeping audio frozen. Check `trainable_by_branch`
  in the training summary. This requires PEFT with `exclude_modules` support
  and can increase memory use. Keep the data, seed and pixel budget fixed.
  `--keep-frozen-towers` now matches its help and the default. Older versions
  accidentally enabled both towers with this flag. Use `--tower-lora both`
  to reproduce that adapter scope.
- To include Qwen visual attention as well, use `--tower-lora vision-attn`.
  Some Transformers versions name these layers `q`, `k`, `v` or `qkv` and
  `proj`, so the standard projection suffixes only match the visual MLP.
  This SFT option keeps audio frozen, restricts extra targets to attention
  layers in the visual tower, and fails if none match. The summary's
  `vision_attention_params` is part of the vision count. Compare with
  `vision` and `none` under the same conditions before changing a deployment.
- Add `--include-chunks` to train on batched action-chunk records too;
  `build_messages()` automatically adds `prev_image` and the chunk prompt when
  the record carries them.
- Match `--image-max-pixels` across LoRA, GRPO and `evaluate_omni.py`. This
  limits the pixel area per image. For example, a 1280×800 frame processed by
  Qwen2-VL with a budget of 262144 pixels yields a 644×392 image and 322
  visual tokens. At 65536 it yields 308×196 and 77 tokens. The click labels
  remain in the 1280×800 frame. Training and local evaluation report
  `first_image_batch` with the observed patch grid, dimensions and token counts.
  Check these against the serving configuration before comparing resolutions.
- On T4 GPUs without fast bf16, pass `--dtype fp16` (GradScaler enabled); on
  Kaggle remove the preinstalled `torchao` 0.10 (`pip uninstall -y torchao`)
  because current PEFT requires torchao ≥ 0.16 if present.
- On Windows, `train_lora.py` sets `USE_HUB_KERNELS=NO` automatically because
  `triton`/liger-kernels are unavailable there.
- On Linux/macOS use `.venv-train/bin/python` instead.
- For Colab/Kaggle, mount Drive for the output directory and reuse this script;
  pick L4/A100 (24 GB+) if a 16 GB card runs out of memory with long audio.
- Add `--max-steps 5` for a quick smoke test before a full run.

Reference v2 run (RTX 5060 Ti 16 GB): 227 train records, 2 epochs, 56 optimizer
steps, LoRA r=16/α=32 (29.9M trainable params, 0.631%), bf16, loss 1.22 → 0.068,
16.5 min, 13.44 GB peak VRAM.

### Scaling to ~11B (Qwen2.5‑Omni‑7B) with 4‑bit QLoRA

`Qwen/Qwen2.5-Omni-7B` has a 22.4 GB bf16 checkpoint (~11B total parameters
incl. talker; thinker + vision/audio encoders). It does not fit bf16 LoRA on a
16 GB card, so `train_lora.py` / `evaluate_omni.py` support NF4 4‑bit loading
(tested with bitsandbytes 0.51, PyTorch 2.11 cu128, RTX 5060 Ti):

```bash
uv pip install --python training/.venv-train/Scripts/python.exe bitsandbytes

training/.venv-train/Scripts/python.exe training/train_lora.py \
  --model training/cache/Qwen2.5-Omni-7B \
  --data training/data/mixed_7b --include-chunks \
  --load-in-4bit --dtype bf16 --image-max-pixels 262144 \
  --epochs 1 --grad-accum 8 --lr 1e-4 \
  --output training/outputs/qwen25-omni-7b-qlora --results training/results/7b_qlora_train_summary.json

# 7B base vs QLoRA on the virtual desktop (next-action + closed-loop rollout)
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model training/cache/Qwen2.5-Omni-7B --load-in-4bit --dtype bf16 \
  --data training/data/virtual_v2 --prev-frame --audio-rollout \
  --max-new-tokens 96 --max-records 24 --max-tasks 8 --rollout-steps 6 \
  --image-max-pixels 262144 --out training/results/7b_eval_base.json
# same command + --adapter training/outputs/qwen25-omni-7b-qlora \
#   --out training/results/7b_eval_lora.json

# VideoCUA held-out next-action only (tasks are real recordings, not VirtualDesktop)
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model training/cache/Qwen2.5-Omni-7B --load-in-4bit --dtype bf16 \
  --data training/data/videocua_sample --no-rollout \
  --image-max-pixels 262144 --out training/results/7b_videocua_base.json
# same command + --adapter training/outputs/qwen25-omni-7b-qlora \
#   --out training/results/7b_videocua_lora.json
```

- `--load-in-4bit` uses `BitsAndBytesConfig(load_in_4bit, nf4, double_quant)` +
  `prepare_model_for_kbit_training`; LoRA adapters still train in ~bf16.
- On 16 GB GPUs use `--image-max-pixels 262144`; `evaluate_omni.py --no-rollout`
  skips VirtualDesktop rollout for next-action-only eval (needed for VideoCUA,
  whose tasks are not simulated by the virtual desktop).
- `mixed_7b`/`mixed_omni_vla` are training mixtures; evaluate held-out quality
  on each source (`virtual_v2` for rollout, `videocua_sample` for next-action)
  so rollout goals map to the right environment.

### Serving the L2 model at ≤ 500 ms (merged fp16 + vLLM)

Naive `transformers.generate` is serving-bound (PEFT per-token overhead, stop
strings, dynamic attention). The measured ≤500 ms path: merge the LoRA into the
base and export a thinker-only fp16 checkpoint, then serve with vLLM
(FlashAttention v2 + torch.compile, `max_pixels=65536`, greedy temperature 0,
training-aligned images-before-text prompts):

```bash
# 1) merge + export thinker-only fp16 model (~23 s, 8.8 GB)
python training/export_merged_l2.py --model training/cache/Qwen2.5-Omni-3B   --adapter training/outputs/qwen25-omni-3b-compact   --output training/outputs/qwen25-omni-3b-compact-thinker-fp16 --dtype fp16
# 2) serve inside WSL2/Linux (vLLM 0.35): training/serve_l2_vllm.sh <model_dir>
# 3) configure OpenSkydive: tier_mode=auto, l2_base_url=http://127.0.0.1:8000/v1,
#    l2_model=local-omni, l2_format=compact (or json), tier_latency_budget_ms=500
# 4) benchmark real HTTP / engine end-to-end:
python training/eval_l2_server.py --base-url http://127.0.0.1:8000/v1 --data training/data/virtual_v2 --max-records 24
python training/eval_engine_l2.py --base-url http://127.0.0.1:8000/v1
```

Measured on RTX 5060 Ti 16 GB: compact v2 (472-record `mixed_omni_vla`,
59 steps) virtual_v2 18/24 exact, **avg 242.8 ms / p50 220.6 ms / p95 339.3 ms**;
VideoCUA avg 206.8 ms / p50 221.6 ms; OpenSkydive AgentEngine full loop
**218–304 ms per successful step** (3/4 tasks; 3-step wall 0.78–0.97 s).
Adapter: [`rui232/openskydive-omni-3b-compact-v2-lora`](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora).
See [docs/LATENCY_AND_TIERS.md](../docs/LATENCY_AND_TIERS.md) §5 for profiling,
setup and JSON v2 / v1 comparisons.

## 3.5 v3 staged training: curated mixes, mid-training, RL post-training

The full staged plan is in [docs/TRAINING_PLAN.md](../docs/TRAINING_PLAN.md); measured
real-data results are in [docs/V3_EXPERIMENTS.md](../docs/V3_EXPERIMENTS.md).
Key entry points:

- `training/build_mix.py` — weighted, quality-filtered dataset mixer (dedup,
  coordinate/label/action gates, screen-size/image agreement, task caps,
  train/eval isolation) with recipes in `training/mix_recipes/`:
  `v3_midtrain_3b.json`, `v3_l2_3b_pilot.json` (30K), `v3_l2_3b_scale.json`
  (100K), `v3_7b_qlora.json` (60K).
- `training/train_lora.py --stage midtrain|sft|rft` — mid-training / SFT /
  reward-weighted rejection-sampling post-training (`--reward-weighting` uses
  `rl_total_reward` from rollouts). See the grounding options below for
  coordinate-focused training.
- `training/rl_env.py` — verifiable virtual-desktop RL environment
  (`reset/step`, task generators, programmatic rewards, `--export` tasks,
  `--smoke` scripted expert check).
- `training/collect_rollouts.py` — on-policy rollout collection (scripted or
  OpenAI-compatible provider/vLLM), verifier-reward statistics, SFT export of
  successful trajectories and optional same-state preference pairs.
- `training/train_grpo.py` — DeepSeek-style GRPO (group-relative verifier
  advantages, clipped surrogate, k3 KL vs adapter-disabled reference, one-turn
  gradient accumulation for 16 GB stability). DPO was dropped due to unstable
  multimodal gradient checkpointing.
- `training/eval_real_l2.py` — real-UI / grounding evaluator (click hit
  tolerance, GroundCUA bbox hit, exact/type accuracy, latency; supports
  `--eval-file` for stratified subsets).
- `training/distill_teacher.py --votes N --vote-threshold T` — teacher
  self-consistency filter for high-quality distillation labels.

Build a demo from the bundled data without downloading any external sources.
The checked-in sample yields 457 training records and 139 evaluation records.

```bash
python training/build_mix.py --recipe training/mix_recipes/v3_local_demo.json --out training/data/mixed_v3_demo
python training/check_dataset.py --strict-splits training/data/mixed_v3_demo
```

The checker reports `input_overlap` for identical training prompts plus identical
media bytes, including previous frames and audio. IDs, filenames and teacher
answers do not affect this comparison. Re-encoded and near-duplicate media
need a separate review. Use `--strict-splits` to fail on a match. The mixer
always runs this check and excludes the whole training task when it shares an
input with any source's evaluation set or an evaluation task ID in its own source.

The larger recipes specify targets. Check `shortfall`, each source's `missing`
and `achieved_ratio`, and `filtered.excluded_eval_overlap` in `meta.json` before
training. Missing sources redistribute their budget. An omitted weight defaults
to 1 and an explicit zero reserves the source for evaluation only. Rebuilds
validate a staged copy before replacing a generated mix. Use a dedicated
output directory. GRPO deletes only its temporary subdirectory under
`--work-dir` unless you request persistent images with `--keep-work-dir`.

```bash
python training/build_mix.py --recipe training/mix_recipes/v3_l2_3b_pilot.json   --out training/data/mixed_v3_pilot
python training/rl_env.py --export training/data/rl_tasks_v3.jsonl --n 256 --seed 7
python training/collect_rollouts.py --policy scripted --n-tasks 6 --seed 3   --out-dir training/data/rl_rollouts_demo --sft-out training/data/rl_sft_demo
python training/train_grpo.py --help
```

Both collectors load the requested `--tasks` JSONL file and fail on missing,
empty or duplicate task IDs. Omit the file to generate seeded tasks. The
smaller of the task budget and the command-line step limit applies. In the
unattended environment, a premature `done` or `ask` ends the episode without a
success reward. `rl_env.py --smoke` exits nonzero if any category fails.

Provider rollouts include the previous observation from step two onward.
Use `collect_rollouts.py --max-tokens N` to bound each provider response.
SFT export keeps failed actions in the history of later steps and skips them
as targets. With `--sft-eval-ratio`, identical instructions stay in one split,
including repeated tasks generated with different seeds.

To evaluate generalization, pass `--require-disjoint-from train_tasks.jsonl`
to `collect_rollouts.py`. It checks the selected evaluation rows for duplicates
and training overlap before starting inference. A task fingerprint includes
the instruction, verifier, parameters and initial active app. Different task
IDs, step budgets and seeds can still describe identical tasks. The summary
reports `unique_tasks`, `duplicate_tasks` and the ordered `task_fingerprints`.
For a regression suite, omit the flag to allow repeated trials. Fingerprints
do not detect paraphrases or shared layouts.

The GRPO summary counts actual `optimizer_steps` and `update_turns` separately
from requested iterations. Skipped iterations record `skip_reason` in the log
and leave the learning-rate schedule unchanged. Both trainers report
`status: no_updates` and exit with code 4 without saving an adapter if every
update was skipped. Always use a fresh output directory for a new experiment.
GRPO defaults to 16 new tokens in compact mode and 128 in JSON mode.

Compare `all_failed_groups`, `mixed_success_groups` and
`positive_advantages_in_all_failed_groups` with actual task successes.
Within-group reward variation can come entirely from partial credit.
The monitor checks within-group dispersion and numerical errors, including
skipped turns. Its learning-rate recommendation is advisory. Only exploration
and sampler focus change automatically. The default single-update path uses
detached log-probabilities, so a ratio of 1 and zero clipping are expected.
The virtual environment now credits spatial improvement once per target,
requires an appropriate action for that stage, and reverses shaping credit
after a wrong send or deletion. Re-evaluate both policies with the same
reward code before comparing mean rewards.

LoRA encodes records as they are used. A short `--max-steps` run can stop
without encoding the rest of the dataset. Multi-epoch runs cache up to 128
encoded samples in CPU memory by default. Set `--encoding-cache-size 0` to
disable the cache, or increase it for a small dataset that fits in memory.
Each epoch ends with a correctly averaged update for any remaining records.
The summary reports `samples_encoded`, `encoding_cache_hits`, `optimizer_steps`
and `skipped_updates`. `selected_by_source` counts the filtered training pool
before epoch shuffling. `applied_records` and `applied_by_source` count each
use in a successful optimizer step. `unique_applied_records` counts distinct
source lines. All three exclude non-finite losses and skipped updates.
To recover the exact order, match the SHA-256 of the original `train.jsonl`
bytes against `train_jsonl_sha256` in the summary. Each step in the adapter
directory's `train_log.jsonl` lists `train_jsonl_lines` in training order,
counting physical lines from 1, including blank lines in the numbering.
Keep the log and matching dataset with the run. The hash covers the JSONL
file only and does not track changes to referenced images or audio.

`loss_first` and `loss_last` both refer to the mean
loss of a successful update group. A mismatched prompt prefix or missing
answer aborts encoding to keep prompt tokens out of the training labels.

### Preserving a checkpoint through export

New SFT and GRPO adapters, including intermediate checkpoints, store
`openskydive_training.json`. When reading a local adapter, the exporter
restores its explicit image budget. For GRPO initialized via `--init-adapter`,
export with the same SFT stage, or use `--model-includes-init-adapter` when
`--model` already contains those weights. A premerged model used directly
for training needs no additional stage. For old or remote adapters, supply
the original settings explicitly.

```bash
python training/export_merged_l2.py --model "$BASE" --init-adapter "$SFT" \
  --adapter "$GRPO" --output "$MERGED" --image-max-pixels 262144
```

The vLLM launcher uses `IMAGE_MAX_PIXELS` if set, then the explicit budget
in `export_meta.json`, then 65536. Check the image grid and available
context length before increasing resolution or passing two screenshots.

In `eval_real_l2.py`, parse failures and out-of-frame predictions count as
misses. Click tolerance and bounding-box margin are measured in the target
screen's pixels after mapping predictions back from the provider frame.
Location hits are independent of left, right or double click. Check
`type_accuracy` and `exact_rate` for action correctness.

To investigate misses, set `--max-records 0 --max-samples 120` for a 120-row
evaluation file. Check `samples_truncated` before interpreting the saved
examples. Each sample stores the image, target and provider frame sizes and
the click error in target pixels. The summary separates missing or invalid
clicks from clicks outside the box. The P50 and P95 click errors use all valid
click predictions on click tasks, regardless of the sample limit.

### Grounding label ablation

Use `--drop-click-labels` to reproduce the full label-removal setting in
[the 262K experiment](../docs/V3_EXPERIMENTS.md). This removes labels from
all click targets, including unboxed examples and clicks inside chunks.
That run recorded 7/120 bounding-box hits and 221 ms mean latency, compared
with 8/120 and 259 ms for the 262K run with labels.

Use `--compact --drop-grounding-labels` for a controlled comparison with
standard compact SFT. For a single click with a bounding box, the assistant
target changes from `click 50 40 Save` to `click 50 40`. The instruction,
source files, unboxed clicks and action chunks stay unchanged. The training
summary includes `grounding_labels_dropped`. Choose separate output paths
for the two runs and keep the seed, dataset, training budget and evaluation
subset fixed.

In the 20 saved [GroundCUA focus examples](results/v3_eval_groundcua_focus_strat120.json),
19 predictions reproduced the target label exactly, while zero hit the
bounding box. The aggregate result on all 120 examples was 4 hits. These
examples motivate the narrower ablation. Its effect on latency and accuracy
still requires paired training and evaluation. Both options are off by default
and mutually exclusive.

---

## 4. Evaluation

```bash
# base model on the v2 held-out split (subset for fast iteration)
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model Qwen/Qwen2.5-Omni-3B --data training/data/virtual_v2 \
  --prev-frame --audio-rollout --max-new-tokens 96 --max-records 24 \
  --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144 --dtype bf16 \
  --out training/results/v2_local_eval_base.json

# fine-tuned v2 adapter on the same subset
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model Qwen/Qwen2.5-Omni-3B --data training/data/virtual_v2 \
  --prev-frame --audio-rollout --max-new-tokens 96 --max-records 24 \
  --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144 --dtype bf16 \
  --adapter training/outputs/qwen25-omni-3b-lora-v2 \
  --out training/results/v2_local_eval_lora.json
```

The v2 eval split has 49 single-action records (plus 36 chunk records) over 13
held-out tasks; omit `--max-records/--max-tasks` for the full split. Use
`--dtype fp16` on T4.

Metrics written to `training/results/eval_<tag>.json`:

- **next-action exact match** on held-out trajectory records (greedy decoding,
  normalized action equality);
- **closed-loop task success** on held-out tasks: the model observes rendered
  frames, acts on a fresh `VirtualDesktop` for up to 8 steps, and succeeds when
  the desktop state matches the task's goal (note text, sent message, deleted
  file, drawn annotation). Audio-conditioned tasks can be evaluated with
  `--audio-rollout`.

Results are summarised in [docs/OMNI_TRAINING.md](../docs/OMNI_TRAINING.md).

## 5. Publishing the adapter to Hugging Face

`training/push_to_hf.py` stages the LoRA adapter with a model card
(`training/hf_model_card.md`), the base-model license (`LICENSE`), `NOTICE`, and
the v2 result JSONs (`results/`), rewrites `base_model_name_or_path` to
`Qwen/Qwen2.5-Omni-3B`, then uploads the folder to the Hub.

```bash
# preview the staged upload folder (no login / no network)
python training/push_to_hf.py --repo <hf-user>/openskydive-omni-3b-lora-v2 --dry-run

# authenticate once (device flow), then upload
hf auth login
python training/push_to_hf.py --repo <hf-user>/openskydive-omni-3b-lora-v2
```

The base model `Qwen2.5-Omni-3B` is released under the **Qwen Research License**
(non-commercial research/evaluation only), so the adapter repository carries
that license plus the required “Improved using Qwen” attribution — do not
publish it as Apache-2.0.

Published v2 adapter:
[`rui232/openskydive-omni-3b-lora-v2`](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2).
